"""Train sequence-correct recurrent PPO against a stationary random opponent."""
import argparse
import json
import os
import random
import tempfile
import time

import numpy as np
import torch

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.parallel_collector import ParallelFixedRandomOpponentCollector
from training.opponents import opponent_action_fn
from training.ppo import PPOHyperparams, compute_gae
from training.recurrent_ppo import build_recurrent_model, recurrent_ppo_update
from training.train_fixed_random import HELD_OUT_EVAL_SEEDS, _bucket


@torch.no_grad()
def evaluate(model, cfg, device, deterministic, seeds=HELD_OUT_EVAL_SEEDS,
             opponent="random"):
    n = len(seeds)
    opponent_fn=None if opponent=="random" else opponent_action_fn(opponent,91_000)
    collector = FixedRandomOpponentCollector(cfg,n,seed=0,randomize_live_side=True,
                                              opponent_action_fn=opponent_fn)
    obs = np.stack([collector._reset_game(i, seed=s) for i, s in enumerate(seeds)])
    state = model.initial_state(n, device)
    totals = np.zeros(n, np.float32)
    scored = np.zeros(n, bool)
    finished = np.zeros(n, bool)
    action_counts = np.zeros(cfg.n_actions, np.int64)
    try:
        while not finished.all():
            x = torch.from_numpy(np.ascontiguousarray(obs)).to(device)
            actions, _, _, next_state = model.act(x, state, deterministic)
            action_counts += np.bincount(actions.cpu().numpy(), minlength=cfg.n_actions)
            result = collector.step(actions.cpu().numpy())
            active = ~finished
            reward = result.environment_rewards.astype(np.float32)
            totals[active] += reward[active]
            scored[active] |= reward[active] != 0
            done_mask = result.dones.astype(bool)
            just_done = done_mask & active
            finished |= just_done
            state = next_state * torch.from_numpy((~done_mask).astype(np.float32)).to(device).unsqueeze(1)
            obs = result.observations
    finally:
        collector.close()
    return dict(episodes=n, mean_return=float(totals.mean()),
                win_rate=float((totals > 0).mean()),
                loss_rate=float((totals < 0).mean()),
                draw_rate=float(((totals == 0) & scored).mean()),
                scoreless_rate=float(((totals == 0) & ~scored).mean()),
                action_histogram={str(i): int(v) for i, v in enumerate(action_counts) if v})


def dual_eval(model, cfg, device, seeds=HELD_OUT_EVAL_SEEDS, opponent="random"):
    return {"deterministic": evaluate(model,cfg,device,True,seeds,opponent),
            "stochastic": evaluate(model,cfg,device,False,seeds,opponent)}


def evaluation_suite(model,cfg,device,seeds,opponents):
    return {name:dual_eval(model,cfg,device,seeds,name) for name in opponents}


def atomic_save(payload, path):
    directory=os.path.dirname(path) or ".";os.makedirs(directory,exist_ok=True)
    fd,temporary=tempfile.mkstemp(dir=directory,prefix="tmp_training_");os.close(fd)
    try:
        torch.save(payload,temporary);os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.remove(temporary)


def training_checkpoint(model,optimizer,global_step,seed,best_score,extra=None):
    return {"model_type":"recurrent_gru","policy_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),"step":global_step,
            "seed":seed,"best_eval_score":best_score,
            "python_rng_state":random.getstate(),"numpy_rng_state":np.random.get_state(),
            "torch_rng_state":torch.get_rng_state(),
            "cuda_rng_state":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "extra":extra or {}}


def run(total_steps=200_000, num_games=8, rollout_steps=256, seed=0,
        output=None, checkpoint_steps=(50_000, 100_000, 200_000),
        opponent="random", init_checkpoint=None,
        ent_coef_start=0.02, ent_coef_end=0.001,
        lr_start=2.5e-4, lr_end=2.5e-5,
        parallel_envs=False, resume_checkpoint=None, save_every=100_000,
        eval_episodes=20, target_kl=0.02):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg = RunConfig(num_vec_envs=num_games, num_cpus=1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_recurrent_model(cfg).to(device)
    resume_payload=None
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        resume_payload=torch.load(resume_checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(resume_payload["policy_state_dict"])
    elif init_checkpoint:
        payload = torch.load(init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload.get("policy_state_dict", payload))
    hp = PPOHyperparams(n_epochs=4, minibatch_size=rollout_steps*num_games,
                        ent_coef=ent_coef_start, target_kl=target_kl, lr=lr_start)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)
    if resume_payload and "optimizer_state_dict" in resume_payload:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
    opponent_fn = None if opponent=="random" else opponent_action_fn(opponent,seed)
    collector = (ParallelFixedRandomOpponentCollector(cfg,num_games,seed,opponent)
                 if parallel_envs else FixedRandomOpponentCollector(
                     cfg,num_games,seed=seed,randomize_live_side=True,
                     opponent_action_fn=opponent_fn))
    obs = collector.reset(seed=seed)
    state = model.initial_state(num_games, device)
    episodes=[]; running=np.zeros(num_games); running_scored=np.zeros(num_games,bool)
    milestones=sorted(x for x in checkpoint_steps if x <= total_steps)
    global_step=int(resume_payload.get("step",0)) if resume_payload else 0
    best_score=float(resume_payload.get("best_eval_score",float("-inf"))) if resume_payload else float("-inf")
    next_milestone=sum(m <= global_step for m in milestones)
    next_save=((global_step//save_every)+1)*save_every if save_every else total_steps+1
    reports=[];actor_updates=0;value_updates=0
    if resume_payload:
        random.setstate(resume_payload["python_rng_state"])
        np.random.set_state(resume_payload["numpy_rng_state"])
        torch.set_rng_state(resume_payload["torch_rng_state"].cpu())
        if torch.cuda.is_available() and resume_payload.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([state.cpu() for state in resume_payload["cuda_rng_state"]])
    started=time.time()
    eval_seeds=HELD_OUT_EVAL_SEEDS[:eval_episodes]
    suite_opponents=("random","aggressive","passive","cyclic") if opponent=="mixed" else (opponent,)
    print(json.dumps({"event":"baseline", "eval_suite":evaluation_suite(
        model,cfg,device,eval_seeds,suite_opponents)}),flush=True)
    try:
        while global_step < total_steps:
            progress = min(global_step / max(total_steps, 1), 1.0)
            hp.ent_coef = ent_coef_start + progress * (ent_coef_end - ent_coef_start)
            current_lr = lr_start + progress * (lr_end - lr_start)
            for group in optimizer.param_groups:
                group["lr"] = current_lr
            start_state = state.detach().clone()
            ob=[]; ac=[]; lp=[]; rw=[]; dn=[]; va=[]; env_rw=[]
            decisions=min(rollout_steps, (total_steps-global_step+num_games-1)//num_games)
            for _ in range(decisions):
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                with torch.no_grad():
                    action, logp, value, next_state=model.act(x,state)
                result=collector.step(action.cpu().numpy())
                ob.append(x); ac.append(action); lp.append(logp); va.append(value)
                rw.append(torch.from_numpy(result.rewards).float().to(device))
                env_rw.append(torch.from_numpy(result.environment_rewards).float().to(device))
                done=torch.from_numpy(result.dones).bool().to(device); dn.append(done)
                global_step += num_games
                for i,r in enumerate(result.environment_rewards):
                    running[i]+=float(r); running_scored[i] |= r != 0
                    if result.dones[i]:
                        episodes.append((global_step,float(running[i]),bool(running_scored[i])))
                        running[i]=0.; running_scored[i]=False
                state=next_state*(~done).float().unsqueeze(1)
                obs=result.observations
            with torch.no_grad():
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                _,_,last_value,_=model.act(x,state)
            rewards=torch.stack(rw); dones=torch.stack(dn); values=torch.stack(va)
            advantages,returns=compute_gae(rewards,values,dones.float(),last_value,
                                           hp.gamma,hp.gae_lambda)
            environment_rewards=torch.stack(env_rw)
            signal=bool((environment_rewards != 0).any())
            metrics=recurrent_ppo_update(
                model,optimizer,torch.stack(ob),torch.stack(ac),torch.stack(lp),
                advantages,returns,values,start_state,dones,hp,signal)
            actor_updates += int(signal); value_updates += int(not signal)
            print(json.dumps({"event":"update","step":global_step,
                "reward_events":int((environment_rewards != 0).sum()),
                "update_kind":"actor_critic" if signal else "value_head_only",
                "actor_updates":actor_updates,"value_only_updates":value_updates,
                "entropy_coefficient":hp.ent_coef,"learning_rate":current_lr,
                **{k:v for k,v in metrics.items() if isinstance(v,(int,float,bool))}}),flush=True)
            if output and global_step >= next_save:
                latest=f"{output}.latest.pt"
                atomic_save(training_checkpoint(model,optimizer,global_step,seed,best_score,
                            {"total_steps":total_steps}),latest)
                while next_save <= global_step:next_save += save_every
            while next_milestone < len(milestones) and global_step >= milestones[next_milestone]:
                m=milestones[next_milestone]
                lo=milestones[next_milestone-1] if next_milestone else 0
                suite=evaluation_suite(model,cfg,device,eval_seeds,suite_opponents)
                record={"event":"milestone","step":m,"elapsed_s":time.time()-started,
                        "held_out_eval_suite":suite,
                        "interval_stats":_bucket(episodes,lo,m)}
                reports.append(record); print(json.dumps(record),flush=True)
                if output:
                    checkpoint=training_checkpoint(model,optimizer,global_step,seed,best_score,
                                                   {"record":record,"total_steps":total_steps})
                    atomic_save(checkpoint,f"{output}.step{m}.pt")
                    score=sum(modes["stochastic"]["mean_return"] for modes in suite.values())/len(suite)
                    if score > best_score:
                        best_score=score;checkpoint["best_eval_score"]=best_score
                        atomic_save(checkpoint,f"{output}.best.pt")
                    atomic_save(checkpoint,f"{output}.latest.pt")
                next_milestone += 1
    finally:
        collector.close()
    report={"event":"final_report","model_type":"recurrent_gru","seed":seed,
            "steps":global_step,"wall_clock_s":time.time()-started,
            "actor_updates":actor_updates,"value_only_updates":value_updates,
            "init_checkpoint":init_checkpoint,
            "ent_coef_start":ent_coef_start,"ent_coef_end":ent_coef_end,
            "lr_start":lr_start,"lr_end":lr_end,"parallel_envs":parallel_envs,
            "target_kl":target_kl,
            "best_eval_score":best_score,"resumed_from":resume_checkpoint,
            "final_eval_suite":evaluation_suite(model,cfg,device,eval_seeds,suite_opponents),
            "milestones":reports}
    if output:
        os.makedirs(os.path.dirname(output) or ".",exist_ok=True)
        final=training_checkpoint(model,optimizer,global_step,seed,best_score,{"report":report})
        atomic_save(final,output);atomic_save(final,f"{output}.latest.pt")
        with open(output+".report.json","w") as f: json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--total-steps',type=int,default=200_000)
    p.add_argument('--num-games',type=int,default=8)
    p.add_argument('--rollout-steps',type=int,default=256)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',default='experimental/recurrent/seed0.pt')
    p.add_argument('--checkpoint-steps',type=int,nargs='*',default=[50_000,100_000,200_000])
    p.add_argument('--opponent',choices=['random','noop','aggressive','passive','cyclic','mixed'],default='random')
    p.add_argument('--init-checkpoint',default=None)
    p.add_argument('--ent-coef-start',type=float,default=0.02)
    p.add_argument('--ent-coef-end',type=float,default=0.001)
    p.add_argument('--lr-start',type=float,default=2.5e-4)
    p.add_argument('--lr-end',type=float,default=2.5e-5)
    p.add_argument('--parallel-envs',action='store_true')
    p.add_argument('--resume-checkpoint',default=None)
    p.add_argument('--save-every',type=int,default=100_000)
    p.add_argument('--eval-episodes',type=int,default=20)
    p.add_argument('--target-kl',type=float,default=0.02)
    a=p.parse_args()
    run(a.total_steps,a.num_games,a.rollout_steps,a.seed,a.output,
        tuple(a.checkpoint_steps),a.opponent,a.init_checkpoint,
        a.ent_coef_start,a.ent_coef_end,a.lr_start,a.lr_end,
        a.parallel_envs,a.resume_checkpoint,a.save_every,a.eval_episodes,a.target_kl)


if __name__ == '__main__': main()
