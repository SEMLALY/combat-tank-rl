"""Evaluate and finalize a V3 checkpoint after an interrupted final gate."""
import argparse
import json
import os

import numpy as np
import torch

from config.env_config import RunConfig
from training.recurrent_ppo_v3 import build_v3_model
from training.train_fixed_random import HELD_OUT_EVAL_SEEDS
from training.train_recurrent_random import atomic_save, evaluation_suite


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="training_v3/agent.pt.latest.pt")
    p.add_argument("--output",default="training_v3/agent.pt")
    p.add_argument("--episodes",type=int,default=20)
    a=p.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload=torch.load(a.checkpoint,map_location=device,weights_only=False)
    step=int(payload["step"]);seed=int(payload.get("seed",31))
    torch.manual_seed(seed+step);np.random.seed((seed+step)%(2**32-1))
    model=build_v3_model(RunConfig()).to(device)
    model.load_state_dict(payload["policy_state_dict"]);model.eval()
    suite=evaluation_suite(model,RunConfig(),device,
        HELD_OUT_EVAL_SEEDS[:a.episodes],("random","aggressive","passive","cyclic"))
    score=sum(v["stochastic"]["mean_return"] for v in suite.values())/len(suite)
    record={"event":"v3_milestone","step":step,"score":score,
            "eval_suite":suite,"recovered_final_evaluation":True}
    finalized=dict(payload);finalized["extra"]={"record":record,"total_steps":step}
    base=a.output
    atomic_save(finalized,f"{base}.step{step}.pt")
    previous=float(payload.get("best_eval_score",float("-inf")))
    if score>previous:
        finalized["best_eval_score"]=score
        atomic_save(finalized,base+".best.pt")
    else:
        finalized["best_eval_score"]=previous
    atomic_save(finalized,base);atomic_save(finalized,base+".latest.pt")
    print(json.dumps(record),flush=True)
    print(json.dumps({"event":"v3_complete","step":step,
                      "final_score":score,"best_score":max(score,previous),
                      "best_updated":score>previous}),flush=True)


if __name__=="__main__":main()
