import numpy as np
import torch

from config.env_config import RunConfig
from envs.preprocessing import TemporalFrameStacker
from training.fixed_opponent import (
    FixedRandomOpponentCollector,
    frozen_model_copy,
    model_checksum,
)
from training.ppo import (MASKED_ACTIONS, PPOHyperparams, build_model,
                          mask_invalid_logits, ppo_update)
from training.shaping import (CombatRewardShaper, TANK_A_COLOR, TANK_B_COLOR,
                              combat_state_target, potential_shaping)
from training.train_fixed_random import explained_variance, should_finish_rollout
from training.recurrent_ppo import build_recurrent_model, recurrent_ppo_update
from training.behavior_clone_successes import credit_weights
from training.train_recurrent_random import atomic_save, training_checkpoint


def _frame(value):
    return np.full((256, 160, 3), value, dtype=np.uint8)


def test_temporal_max_skip_stack_matches_complete_supersuit_pipeline():
    import gymnasium as gym
    import supersuit as ss
    from pettingzoo.utils.env import ParallelEnv

    frames = [_frame(v) for v in (10, 20, 5, 80, 40, 30, 90, 60, 50)]

    class SequenceEnv(ParallelEnv):
        metadata = {"name": "temporal_sequence", "render_modes": []}
        possible_agents = ["first_0", "second_0"]

        def __init__(self):
            self.agents = list(self.possible_agents)
            self.t = 0
            self.np_random = np.random.default_rng(0)

        def observation_space(self, agent):
            return gym.spaces.Box(0, 255, frames[0].shape, dtype=np.uint8)

        def action_space(self, agent):
            return gym.spaces.Discrete(18)

        def reset(self, seed=None, options=None):
            self.agents = list(self.possible_agents)
            self.t = 0
            return ({a: frames[0] for a in self.agents},
                    {a: {} for a in self.agents})

        def step(self, actions):
            self.t += 1
            obs = {a: frames[self.t] for a in self.agents}
            return (obs, {a: 0.0 for a in self.agents},
                    {a: False for a in self.agents},
                    {a: False for a in self.agents}, {a: {} for a in self.agents})

    env = SequenceEnv()
    env = ss.max_observation_v0(env, 2)
    env = ss.frame_skip_v0(env, 4)
    env = ss.color_reduction_v0(env, mode="B")
    env = ss.resize_v1(env, x_size=84, y_size=84)
    env = ss.frame_stack_v1(env, 4)
    ss_obs, _ = env.reset()

    manual = TemporalFrameStacker(num_stack=4, size=(84, 84), max_observation_frames=2)
    manual_obs = manual.reset(frames[0])
    np.testing.assert_array_equal(ss_obs["first_0"].transpose(2, 0, 1), manual_obs)

    for start in (1, 5):
        ss_obs, *_ = env.step({"first_0": 0, "second_0": 0})
        for raw in frames[start:start + 4]:
            manual.observe_raw(raw)
        manual_obs = manual.finish_decision()
        np.testing.assert_array_equal(ss_obs["first_0"].transpose(2, 0, 1), manual_obs)
    env.close()


class _RecordingParallelEnv:
    possible_agents = ["first_0", "second_0"]

    def __init__(self):
        self.agents = list(self.possible_agents)
        self.actions = []
        self.t = 0

    def reset(self, seed=None, options=None):
        self.t = 0
        return ({a: _frame(10) for a in self.agents}, {a: {} for a in self.agents})

    def step(self, actions):
        self.actions.append(dict(actions))
        self.t += 1
        return ({a: _frame(10 + self.t) for a in self.agents},
                {"first_0": 1.0, "second_0": -1.0},
                {a: False for a in self.agents},
                {a: False for a in self.agents}, {a: {} for a in self.agents})

    def close(self):
        pass


def test_explicit_routing_and_live_side_only_batch(monkeypatch):
    made = []

    def factory(_kwargs):
        env = _RecordingParallelEnv()
        made.append(env)
        return env

    monkeypatch.setattr("training.fixed_opponent.make_raw_parallel_env", factory)
    cfg = RunConfig(num_vec_envs=2, num_cpus=1)
    collector = FixedRandomOpponentCollector(
        cfg, num_games=2, randomize_live_side=False,
        opponent_action_fn=lambda _i, _side, _obs: 5,
    )
    obs = collector.reset(seed=0)
    assert obs.shape == (2, *cfg.obs_shape)
    result = collector.step(np.asarray([3, 4]))
    assert result.observations.shape[0] == 2  # one transition per game, not both agents
    assert result.rewards.shape == result.dones.shape == (2,)
    assert result.live_sides == ("first_0", "first_0")
    assert all(a == {"first_0": 3, "second_0": 5} for a in made[0].actions)
    assert all(a == {"first_0": 4, "second_0": 5} for a in made[1].actions)
    assert len(made[0].actions) == cfg.wrapper_spec["frame_skip"]


def test_frozen_copy_is_storage_independent_and_unchanged_after_live_update():
    model = build_model()
    frozen = frozen_model_copy(model)
    before = model_checksum(frozen)
    assert not any(p.requires_grad for p in frozen.parameters())
    assert not frozen.training
    for live, fixed in zip(model.parameters(), frozen.parameters()):
        assert live.data_ptr() != fixed.data_ptr()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.randint(0, 256, (2, *RunConfig().obs_shape), dtype=torch.uint8)
    logits, values = model(obs)
    (logits.mean() + values.mean()).backward()
    optimizer.step()
    assert model_checksum(frozen) == before
    assert model_checksum(model) != before


def test_model_normalization_preserves_binary_agent_indicator():
    cfg = RunConfig()
    model = build_model(cfg)
    obs = torch.full((2, *cfg.obs_shape),
                     int(model.GRAYSCALE_BACKGROUND_VALUE),dtype=torch.uint8)
    obs[:, 4:] = 0
    obs[0, 4] = 1
    obs[1, 5] = 1

    normalized = model.normalize_input(obs)
    torch.testing.assert_close(normalized[:, :4], torch.zeros_like(normalized[:, :4]))
    assert normalized[0, 4, 0, 0].item() == 1.0
    assert normalized[0, 5, 0, 0].item() == 0.0
    assert normalized[1, 4, 0, 0].item() == 0.0
    assert normalized[1, 5, 0, 0].item() == 1.0


def test_swapping_indicator_changes_model_input_and_output():
    cfg = RunConfig()
    model = build_model(cfg).eval()
    obs = torch.full((2, *cfg.obs_shape), 102, dtype=torch.uint8)
    obs[:, 4:] = 0
    obs[0, 4] = 1
    obs[1, 5] = 1
    normalized = model.normalize_input(obs)
    assert not torch.equal(normalized[0], normalized[1])
    with torch.no_grad():
        logits, _ = model(obs)
    assert not torch.equal(logits[0], logits[1])


def test_masked_noop_actions_are_never_sampled_or_selected():
    model = build_model().eval()
    obs = torch.randint(0, 256, (128, *RunConfig().obs_shape), dtype=torch.uint8)
    with torch.no_grad():
        stochastic, _, _ = model.act(obs, deterministic=False)
        deterministic, _, _ = model.act(obs, deterministic=True)
        logits, _ = model(obs)
        masked = mask_invalid_logits(logits)
    assert not any(int(a) in MASKED_ACTIONS for a in stochastic)
    assert not any(int(a) in MASKED_ACTIONS for a in deterministic)
    assert torch.isfinite(masked[..., [a for a in range(18) if a not in MASKED_ACTIONS]]).all()


def test_potential_shaping_is_transition_based_not_a_standing_bonus():
    gamma = 0.99
    assert potential_shaping(0.0, 1.0, gamma) == gamma
    assert potential_shaping(1.0, 0.0, gamma) == -1.0
    assert potential_shaping(0.0, 0.0, gamma) == 0.0
    # Remaining in LOS has only the small discount correction, not +1/step.
    assert abs(potential_shaping(1.0, 1.0, gamma) + 0.01) < 1e-8


def test_pixel_combat_target_swaps_self_and_foe_by_live_side():
    frame = np.full((256, 160, 3), [94, 121, 26], dtype=np.uint8)
    frame[40:44, 20:24] = TANK_A_COLOR
    frame[180:184, 120:124] = TANK_B_COLOR
    first, valid_first = combat_state_target(frame, "first_0")
    second, valid_second = combat_state_target(frame, "second_0")
    assert valid_first == valid_second == 1.0
    np.testing.assert_allclose(first[:2], second[2:4])
    np.testing.assert_allclose(first[2:4], second[:2])
    assert first[4] == second[4] == 1.0


def test_environment_and_shaping_rewards_are_separate(monkeypatch):
    made = []
    monkeypatch.setattr("training.fixed_opponent.make_raw_parallel_env",
                        lambda _kwargs: made.append(_RecordingParallelEnv()) or made[-1])
    monkeypatch.setattr("training.fixed_opponent.direct_los_potential",
                        lambda frame: float(np.asarray(frame)[0, 0, 0] > 10))
    cfg = RunConfig(num_vec_envs=1, num_cpus=1)
    collector = FixedRandomOpponentCollector(
        cfg, 1, randomize_live_side=False,
        opponent_action_fn=lambda *_: 0).configure_shaping(scale=0.03, gamma=0.99)
    collector.reset(seed=0)  # pixel value 10 -> Phi=0
    result = collector.step(np.asarray([3]))  # latest value >10 -> Phi=1
    assert result.environment_rewards.tolist() == [1.0]
    assert abs(float(result.shaping_rewards[0]) - 0.03 * 0.99) < 1e-6
    assert abs(float(result.rewards[0]) - (1.0 + 0.03 * 0.99)) < 1e-6


def _reward_frame(own_x=24, foe_x=128, own_y=100, foe_y=100):
    frame = np.full((210, 160, 3), [94, 121, 26], dtype=np.uint8)
    frame[own_y:own_y+4, own_x:own_x+4] = TANK_A_COLOR
    frame[foe_y:foe_y+4, foe_x:foe_x+4] = TANK_B_COLOR
    return frame


def test_dense_reward_progress_is_transition_based_and_retreat_is_negative():
    shaper = CombatRewardShaper()
    shaper.reset(_reward_frame(24, 128), "first_0")
    closer = shaper.step(_reward_frame(32, 128), "first_0", 3, 0.0, False)
    farther = shaper.step(_reward_frame(24, 128), "first_0", 3, 0.0, False)
    assert closer["navigation"] > 0.0
    assert farther["navigation"] < 0.0


def test_dense_reward_penalizes_sustained_stuck_and_bad_blind_fire():
    frame = _reward_frame()
    # Put a wall across direct sight so FIRE is verifiably blind.
    from training.shaping import WALL_COLOR
    frame[:, 76:80] = WALL_COLOR
    shaper = CombatRewardShaper()
    shaper.reset(frame, "first_0")
    rows = [shaper.step(frame, "first_0", 11, 0.0, False) for _ in range(14)]
    assert rows[-1]["stuck"] < 0.0
    assert rows[-1]["bad_shot"] < 0.0
    assert sum(row["bad_shot"] for row in rows) >= -0.05 - 1e-8


def test_dense_reward_scoreless_terminal_penalty_and_scale():
    shaper = CombatRewardShaper(scale=0.5)
    frame = _reward_frame()
    shaper.reset(frame, "first_0")
    terminal = shaper.step(frame, "first_0", 0, 0.0, True)
    assert abs(terminal["scoreless"] + 0.01) < 1e-8


def test_reward_bearing_rollout_stopping_rule():
    # 8 games: 64 vector decisions = 512 transitions (minimum).
    assert not should_finish_rollout(63, 8, 1, 512, 4096, 1)
    assert not should_finish_rollout(64, 8, 0, 512, 4096, 1)
    assert should_finish_rollout(64, 8, 1, 512, 4096, 1)
    # Hard cap wins even if no reward ever arrives.
    assert not should_finish_rollout(511, 8, 0, 512, 4096, 1)
    assert should_finish_rollout(512, 8, 0, 512, 4096, 1)


def test_explained_variance_metric():
    target = torch.tensor([1.0, 2.0, 3.0])
    assert abs(explained_variance(target, target) - 1.0) < 1e-7
    constant_prediction = torch.zeros_like(target)
    assert abs(explained_variance(constant_prediction, target)) < 1e-7


def test_value_head_only_update_does_not_change_actor_or_trunk():
    torch.manual_seed(0)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    obs = torch.randint(0, 256, (16, *RunConfig().obs_shape), dtype=torch.uint8)
    with torch.no_grad():
        actions, old_logp, old_values = model.act(obs)
    actor_before = {name: value.detach().clone() for name, value in model.state_dict().items()
                    if not name.startswith("value_head.")}
    value_before = {name: value.detach().clone() for name, value in model.value_head.state_dict().items()}
    hp = PPOHyperparams(n_epochs=2, minibatch_size=8)
    metrics = ppo_update(model, optimizer, obs, actions, old_logp,
                         torch.zeros(16), torch.zeros(16), old_values,
                         hp, update_policy=False, update_trunk=False)
    for name, before in actor_before.items():
        torch.testing.assert_close(model.state_dict()[name], before, rtol=0, atol=0)
    assert any(not torch.equal(value_before[name], model.value_head.state_dict()[name])
               for name in value_before)
    assert metrics["update_policy"] is False
    assert metrics["trunk_grad_norm"] == 0.0
    assert metrics["policy_grad_norm"] == 0.0
    assert metrics["advantage_guard_triggered"] is True


def test_recurrent_sequence_resets_memory_after_done():
    torch.manual_seed(0)
    model = build_recurrent_model().eval()
    obs = torch.randint(0, 256, (3, 2, *RunConfig().obs_shape), dtype=torch.uint8)
    initial = model.initial_state(2, torch.device("cpu"))
    dones = torch.tensor([[False, True], [False, False], [False, False]])
    with torch.no_grad():
        logits, _, _ = model.sequence(obs, initial, dones)
        # Game 1 was reset after t=0, so its t=1 output must equal a fresh
        # one-step evaluation of the same observation.
        fresh_logits, _, _ = model.step(obs[1, 1:2], initial[1:2])
    torch.testing.assert_close(logits[1, 1], fresh_logits[0])


def test_recurrent_value_only_update_preserves_cnn_gru_and_actor():
    torch.manual_seed(0)
    model = build_recurrent_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    t, n = 4, 2
    obs = torch.randint(0, 256, (t, n, *RunConfig().obs_shape), dtype=torch.uint8)
    dones = torch.zeros(t, n, dtype=torch.bool)
    state = model.initial_state(n, torch.device("cpu"))
    with torch.no_grad():
        logits, values, _ = model.sequence(obs, state, dones)
        dist = torch.distributions.Categorical(logits=mask_invalid_logits(logits))
        actions = dist.sample(); old_logp = dist.log_prob(actions)
    protected = {k: v.clone() for k, v in model.state_dict().items()
                 if not k.startswith("value_head.")}
    value_before = {k: v.clone() for k, v in model.value_head.state_dict().items()}
    recurrent_ppo_update(model, optimizer, obs, actions, old_logp,
                         torch.zeros(t, n), torch.zeros(t, n), values,
                         state, dones, PPOHyperparams(n_epochs=2), False)
    for name, before in protected.items():
        torch.testing.assert_close(model.state_dict()[name], before, rtol=0, atol=0)
    assert any(not torch.equal(v, model.value_head.state_dict()[k])
               for k, v in value_before.items())


def test_success_credit_weights_only_actions_before_positive_events():
    weights = credit_weights([0, 0, 1, 0, -1, 0], horizon=2, decay=1.0)
    assert weights[0] == 0 and weights[3] == weights[4] == weights[5] == 0
    assert 0 < weights[1] < weights[2]


def test_recurrent_checkpoint_roundtrip_restores_model_optimizer_and_step(tmp_path):
    torch.manual_seed(5)
    model = build_recurrent_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    obs = torch.randint(0, 256, (2, *RunConfig().obs_shape), dtype=torch.uint8)
    state = model.initial_state(2, torch.device("cpu"))
    logits, value, _ = model.step(obs, state)
    (logits.mean() + value.mean()).backward()
    optimizer.step()
    path = tmp_path / "latest.pt"
    atomic_save(training_checkpoint(model, optimizer, 123456, 7, 0.4), str(path))
    payload = torch.load(path, weights_only=False)
    restored = build_recurrent_model()
    restored.load_state_dict(payload["policy_state_dict"])
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=1e-4)
    restored_optimizer.load_state_dict(payload["optimizer_state_dict"])
    assert payload["step"] == 123456 and payload["best_eval_score"] == 0.4
    for before, after in zip(model.state_dict().values(), restored.state_dict().values()):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    assert restored_optimizer.state_dict()["state"]
