"""Persistent multiprocessing collector for CPU-parallel Atari stepping."""
import multiprocessing as mp
import traceback

import numpy as np

from training.fixed_opponent import FixedOpponentStep, FixedRandomOpponentCollector
from training.opponents import opponent_action_fn
from training.model_opponent import make_opponent


def _worker(connection, cfg, seed, opponent, dense_shaping_scale):
    model_opponent=make_opponent(opponent,cfg,seed)
    opponent_fn=(model_opponent if model_opponent is not None else
                 (None if opponent == "random" else opponent_action_fn(opponent,seed)))
    collector = FixedRandomOpponentCollector(
        cfg, 1, seed=seed, randomize_live_side=True,
        opponent_action_fn=opponent_fn)
    if dense_shaping_scale is not None:
        collector.configure_dense_shaping(dense_shaping_scale)
    try:
        while True:
            command, payload = connection.recv()
            if command == "reset":
                connection.send(("ok", collector.reset(seed=payload)[0]))
            elif command == "step":
                result = collector.step(np.asarray([payload]))
                connection.send(("ok", (
                    result.observations[0], float(result.environment_rewards[0]),
                    float(result.shaping_rewards[0]), float(result.rewards[0]),
                    bool(result.dones[0]), result.live_sides[0],
                    {name: float(values[0])
                     for name, values in (result.shaping_components or {}).items()})))
            elif command == "shaping_scale":
                collector.set_dense_shaping_scale(float(payload))
                connection.send(("ok", None))
            elif command == "close":
                connection.send(("ok", None)); break
            else:
                raise ValueError(f"unknown collector command {command!r}")
    except BaseException:
        connection.send(("error", traceback.format_exc()))
    finally:
        collector.close(); connection.close()


class ParallelFixedRandomOpponentCollector:
    """Same public reset/step interface, one persistent process per game."""

    def __init__(self, cfg, num_games, seed=0, opponent="random",
                 dense_shaping_scale=None):
        self.num_games = num_games
        # spawn is CUDA-safe and avoids inheriting ALE/torch state through fork.
        self.context = mp.get_context("spawn")
        self.connections=[]; self.processes=[]
        for i in range(num_games):
            worker_opponent=(opponent[i%len(opponent)]
                             if isinstance(opponent,(list,tuple)) else opponent)
            parent, child = self.context.Pipe()
            process = self.context.Process(
                target=_worker, args=(child, cfg, seed+i, worker_opponent,
                                      dense_shaping_scale), daemon=True)
            process.start(); child.close()
            self.connections.append(parent); self.processes.append(process)

    @staticmethod
    def _receive(connection):
        status, payload = connection.recv()
        if status != "ok":
            raise RuntimeError(f"collector worker failed:\n{payload}")
        return payload

    def reset(self, seed=None):
        for i, connection in enumerate(self.connections):
            connection.send(("reset", None if seed is None else seed+i))
        return np.stack([self._receive(c) for c in self.connections])

    def step(self, live_actions):
        actions=np.asarray(live_actions)
        if actions.shape != (self.num_games,):
            raise ValueError(f"expected {self.num_games} actions, got {actions.shape}")
        for connection, action in zip(self.connections, actions):
            connection.send(("step", int(action)))
        rows=[self._receive(c) for c in self.connections]
        obs,env_reward,shaping,reward,done,side,components=zip(*rows)
        component_names=sorted({name for row in components for name in row})
        return FixedOpponentStep(
            observations=np.stack(obs),
            environment_rewards=np.asarray(env_reward,dtype=np.float32),
            shaping_rewards=np.asarray(shaping,dtype=np.float32),
            rewards=np.asarray(reward,dtype=np.float32),
            dones=np.asarray(done,dtype=bool),live_sides=tuple(side),
            shaping_components={name:np.asarray([row.get(name,0.0) for row in components],
                                                dtype=np.float32)
                                for name in component_names})

    def set_dense_shaping_scale(self, scale):
        for connection in self.connections:
            connection.send(("shaping_scale", float(scale)))
        for connection in self.connections:
            self._receive(connection)

    def close(self):
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try: connection.send(("close",None))
                except (BrokenPipeError,EOFError): pass
        for connection, process in zip(self.connections, self.processes):
            if process.is_alive():
                try:self._receive(connection)
                except (BrokenPipeError,EOFError,RuntimeError):pass
            process.join(timeout=5)
            if process.is_alive():process.terminate();process.join(timeout=2)
            connection.close()
