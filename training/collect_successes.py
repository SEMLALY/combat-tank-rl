"""Collect compact, exactly replayable positive-scoring trajectories."""
import argparse, json, os, time
import numpy as np
import torch

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.recurrent_ppo import build_recurrent_model


@torch.no_grad()
def collect(checkpoint, episodes=100, batch_size=20, seed=1_200_000,
            output="experimental/demonstrations/successes.json"):
    cfg=RunConfig();device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload=torch.load(checkpoint,map_location=device,weights_only=False)
    model=build_recurrent_model(cfg).to(device)
    model.load_state_dict(payload.get("policy_state_dict",payload));model.eval()
    successes=[]; summaries=[];started=time.time()
    for batch_start in range(0,episodes,batch_size):
        n=min(batch_size,episodes-batch_start)
        collector_seed=seed+batch_start
        env_seeds=[seed+100_000+batch_start+i for i in range(n)]
        collector=FixedRandomOpponentCollector(cfg,n,seed=collector_seed,randomize_live_side=True)
        obs=np.stack([collector._reset_game(i,s) for i,s in enumerate(env_seeds)])
        state=model.initial_state(n,device);finished=np.zeros(n,bool)
        actions=[[] for _ in range(n)];rewards=[[] for _ in range(n)]
        try:
            while not finished.all():
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                action,_,_,next_state=model.act(x,state,deterministic=False)
                result=collector.step(action.cpu().numpy());done=result.dones.astype(bool)
                for i in range(n):
                    if not finished[i]:
                        actions[i].append(int(action[i]));rewards[i].append(float(result.environment_rewards[i]))
                finished |= done
                state=next_state*torch.from_numpy((~done).astype(np.float32)).to(device).unsqueeze(1)
                obs=result.observations
        finally:collector.close()
        for i in range(n):
            total=float(sum(rewards[i]));positive=sum(r>0 for r in rewards[i])
            summaries.append({"return":total,"positive_events":positive,"length":len(actions[i])})
            if positive:
                successes.append({"collector_seed":collector_seed+i,
                    "env_seed":env_seeds[i],"actions":actions[i],"rewards":rewards[i],
                    "return":total,"positive_events":positive})
        print(json.dumps({"event":"collection_progress","episodes":len(summaries),
            "positive_trajectories":len(successes),"elapsed_s":time.time()-started}),flush=True)
    report={"checkpoint":checkpoint,"episodes":episodes,"seed":seed,
            "positive_trajectories":len(successes),
            "win_rate":float(np.mean([x['return']>0 for x in summaries])),
            "positive_episode_rate":float(np.mean([x['positive_events']>0 for x in summaries])),
            "trajectories":successes}
    os.makedirs(os.path.dirname(output) or ".",exist_ok=True)
    with open(output,"w") as f:json.dump(report,f)
    print(json.dumps({k:v for k,v in report.items() if k!='trajectories'}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True)
    p.add_argument('--episodes',type=int,default=100);p.add_argument('--batch-size',type=int,default=20)
    p.add_argument('--seed',type=int,default=1_200_000)
    p.add_argument('--output',default='experimental/demonstrations/successes.json')
    a=p.parse_args();collect(a.checkpoint,a.episodes,a.batch_size,a.seed,a.output)
if __name__=='__main__':main()
