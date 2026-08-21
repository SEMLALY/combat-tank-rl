import numpy as np
import torch

from config.env_config import RunConfig
from training.recurrent_ppo import build_recurrent_model
from training.recurrent_ppo_v3 import (compose_actions, split_actions,
                                       build_v3_model,
                                       transfer_v2_representation)
from training.train_v3 import BoundedAntiLoopReward, CURRICULUM
from submission.agent import Agent


def test_factorized_actions_round_trip_all_supported_actions():
    movement=torch.arange(7).repeat_interleave(2)
    fire=torch.tensor([0,1]*7)
    actions=compose_actions(movement,fire)
    restored_movement,restored_fire=split_actions(actions)
    assert torch.equal(restored_movement,movement)
    assert torch.equal(restored_fire,fire)
    assert len(actions.unique())==14


def test_factorized_deterministic_action_is_valid():
    model=build_v3_model(RunConfig())
    obs=torch.zeros(2,*RunConfig().obs_shape,dtype=torch.uint8)
    state=model.initial_state(2,"cpu")
    actions,logp,value,next_state=model.act(obs,state,deterministic=True)
    assert actions.shape==logp.shape==value.shape==(2,)
    assert next_state.shape==(2,256)
    split_actions(actions)


def test_anti_loop_penalty_is_delayed_capped_and_resets():
    reward=BoundedAntiLoopReward(1,cap=.003,repeat_after=2,penalty=.001)
    values=[]
    for _ in range(10): values.append(float(reward.step([11],[False])[0]))
    assert values[:2]==[0.,0.]
    assert np.isclose(sum(values),-.003)
    assert reward.step([11],[True])[0]==0
    assert reward.step([11],[False])[0]==0


def test_v2_transfer_keeps_new_factorized_heads(tmp_path):
    cfg=RunConfig();old=build_recurrent_model(cfg);new=build_v3_model(cfg)
    before=new.movement_head.weight.detach().clone()
    path=tmp_path/"old.pt"
    torch.save({"policy_state_dict":old.state_dict()},path)
    report=transfer_v2_representation(new,path)
    assert "gru.weight_ih" in report["loaded"]
    assert torch.equal(new.gru.weight_ih,old.gru.weight_ih)
    assert torch.equal(new.movement_head.weight,before)


def test_final_curriculum_stage_has_no_numeric_threshold():
    final=CURRICULUM[-1]
    assert final["opponent"]=="mixed"
    assert final["threshold"] is None
    competent=(final["threshold"] is not None and
               0.5>=final["threshold"])
    assert competent is False


def test_submission_loads_v3_and_resets_memory(tmp_path):
    cfg=RunConfig();model=build_v3_model(cfg);path=tmp_path/"v3.pt"
    torch.save({"model_type":"factorized_recurrent_gru_v3",
                "policy_state_dict":model.state_dict()},path)
    agent=Agent(checkpoint_path=str(path),cfg=cfg,device="cpu")
    obs=np.zeros(cfg.obs_shape,dtype=np.uint8)
    action=agent.act(obs)
    assert action in (0,1,3,4,6,7,8,9,11,12,14,15,16,17)
    assert agent._recurrent_state is not None
    agent.reset();assert agent._recurrent_state is None


def test_submission_accepts_official_hwc_observation(tmp_path):
    cfg=RunConfig();model=build_v3_model(cfg);path=tmp_path/"v3.pt"
    torch.save({"model_type":"factorized_recurrent_gru_v3",
                "policy_state_dict":model.state_dict()},path)
    agent=Agent(env=object(),checkpoint_path=str(path),cfg=cfg,device="cpu")
    state=np.zeros((84,84,6),dtype=np.uint8);state[:,:,4]=1
    assert isinstance(agent.get_action(state),int)
