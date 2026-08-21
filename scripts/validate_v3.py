"""Large-sample, batched evaluation of a factorized V3 checkpoint."""
import argparse
import json
import os

import torch

from config.env_config import RunConfig
from training.recurrent_ppo_v3 import build_v3_model
from training.train_recurrent_random import evaluate


def aggregate(parts):
    total=sum(x["episodes"] for x in parts)
    out={"episodes":total}
    for key in ("mean_return","win_rate","loss_rate","draw_rate","scoreless_rate"):
        out[key]=sum(x[key]*x["episodes"] for x in parts)/total
    histogram={}
    for part in parts:
        for action,count in part["action_histogram"].items():
            histogram[action]=histogram.get(action,0)+count
    out["action_histogram"]=histogram
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="training_v3/agent.pt.best.pt")
    p.add_argument("--episodes",type=int,default=100)
    p.add_argument("--deterministic-episodes",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=20)
    p.add_argument("--seed-start",type=int,default=1_100_000)
    p.add_argument("--output",default="training_v3/validation_100.json")
    a=p.parse_args()
    cfg=RunConfig();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload=torch.load(a.checkpoint,map_location=device,weights_only=False)
    model=build_v3_model(cfg).to(device);model.load_state_dict(payload["policy_state_dict"]);model.eval()
    seeds=list(range(a.seed_start,a.seed_start+a.episodes))
    partial_path=a.output+".partial"
    if os.path.exists(partial_path):
        with open(partial_path) as f:suite=json.load(f).get("suite",{})
    else:suite={}
    for opponent in ("random","aggressive","passive","cyclic"):
        suite.setdefault(opponent,{})
        for deterministic in (True,False):
            mode="deterministic" if deterministic else "stochastic"
            existing=suite[opponent].get(mode)
            completed=int(existing["episodes"]) if existing else 0
            mode_seeds=(seeds[:a.deterministic_episodes] if deterministic else seeds)
            for start in range(completed,len(mode_seeds),a.batch_size):
                part=evaluate(model,cfg,device,deterministic,
                              mode_seeds[start:start+a.batch_size],opponent)
                existing=aggregate([existing,part]) if existing else part
                suite[opponent][mode]=existing
                with open(partial_path,"w") as f:json.dump({"suite":suite},f)
                print(json.dumps({"event":"validation_progress","opponent":opponent,
                      "mode":mode,"episodes":existing["episodes"]}),flush=True)
    score=sum(x["stochastic"]["mean_return"] for x in suite.values())/len(suite)
    report={"event":"v3_validation","checkpoint":a.checkpoint,
            "stochastic_episodes_per_opponent":a.episodes,
            "deterministic_episodes_per_opponent":a.deterministic_episodes,
            "score":score,"suite":suite}
    with open(a.output,"w") as f:json.dump(report,f,indent=2)
    if os.path.exists(partial_path):os.remove(partial_path)
    print(json.dumps(report),flush=True)


if __name__=="__main__":main()
