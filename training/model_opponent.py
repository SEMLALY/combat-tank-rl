"""Frozen recurrent checkpoint opponent for fixed-side collectors."""
import numpy as np
import torch

from envs.preprocessing import FrameStacker, append_agent_indicator
from training.recurrent_ppo import build_recurrent_model
from training.recurrent_ppo_v3 import build_v3_model


class FrozenCheckpointOpponent:
    def __init__(self,cfg,checkpoint,seed=0):
        self.cfg=cfg;self.device=torch.device("cpu")
        payload=torch.load(checkpoint,map_location="cpu",weights_only=False)
        self.model_type=payload.get("model_type","recurrent_gru")
        self.model=(build_v3_model(cfg) if self.model_type=="factorized_recurrent_gru_v3"
                    else build_recurrent_model(cfg))
        self.model.load_state_dict(payload["policy_state_dict"]);self.model.eval()
        self.steps={};self.stackers={};self.states={}
        self.seed=seed

    def reset_game(self,index,side,raw_observation):
        stacker=FrameStacker(num_stack=int(self.cfg.wrapper_spec.get("frame_stack",4)),
                             size=tuple(self.cfg.wrapper_spec.get("resize",(84,84))))
        self.stackers[index]=stacker
        self.states[index]=self.model.initial_state(1,self.device)
        self.steps[index]=0
        stacker.reset(raw_observation)

    @torch.no_grad()
    def __call__(self,index,side,raw_observation):
        if index not in self.stackers:
            self.reset_game(index,side,raw_observation)
            stacked=self.stackers[index].reset(raw_observation)
        else:
            stacked=self.stackers[index].push(raw_observation)
        if self.cfg.wrapper_spec.get("agent_indicator",False):
            stacked=append_agent_indicator(stacked,0 if side=="first_0" else 1)
        x=torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0)
        # Categorical.sample has no generator argument. fork_rng makes each
        # worker's frozen policy reproducible without affecting the trainer.
        with torch.random.fork_rng():
            torch.manual_seed(self.seed+10_007*index+self.steps[index])
            action,_,_,state=self.model.act(x,self.states[index],deterministic=False)
        self.steps[index]+=1
        self.states[index]=state
        return int(action.item())


def make_opponent(spec,cfg,seed):
    if isinstance(spec,dict) and spec.get("type")=="checkpoint":
        return FrozenCheckpointOpponent(cfg,spec["path"],seed)
    return None
