"""Resumable V3 curriculum training for Combat Tank."""
import argparse
import glob
import json
import os
import random
import time

import numpy as np
import torch

from config.env_config import RunConfig
from training.parallel_collector import ParallelFixedRandomOpponentCollector
from training.ppo import PPOHyperparams, compute_gae
from training.recurrent_ppo_v3 import (build_v3_model, factorized_ppo_update,
                                       transfer_v2_representation)
from training.train_fixed_random import HELD_OUT_EVAL_SEEDS
from training.train_recurrent_random import (atomic_save, evaluate,
                                              evaluation_suite)


CURRICULUM = (
    # Advance early when competence is demonstrated, but never remain forever
    # on an easy opponent. Thresholds are mean stochastic environment return.
    {"opponent": "noop", "threshold": 0.20, "max_steps": 1_000_000},
    {"opponent": "passive", "threshold": 0.15, "max_steps": 1_000_000},
    {"opponent": "aggressive", "threshold": 0.05, "max_steps": 1_000_000},
    {"opponent": "mixed", "threshold": None, "max_steps": None},
)


class BoundedAntiLoopReward:
    """Tiny per-episode penalties that cannot outweigh a real hit."""

    def __init__(self, n, cap=0.10, repeat_after=24, penalty=0.0005):
        self.cap=float(cap);self.repeat_after=int(repeat_after);self.penalty=float(penalty)
        self.last=np.full(n,-1,np.int64);self.run=np.zeros(n,np.int64)
        self.spent=np.zeros(n,np.float32)

    def step(self, actions, dones):
        actions=np.asarray(actions);dones=np.asarray(dones,dtype=bool)
        same=actions==self.last
        self.run=np.where(same,self.run+1,1)
        requested=np.where(self.run>self.repeat_after,self.penalty,0.).astype(np.float32)
        actual=np.minimum(requested,np.maximum(0.,self.cap-self.spent))
        self.spent += actual; reward=-actual
        self.last=actions.copy()
        self.last[dones]=-1;self.run[dones]=0;self.spent[dones]=0.
        return reward

    def state_dict(self):
        return {"last":self.last,"run":self.run,"spent":self.spent}

    def load_state_dict(self,state):
        if not state:return
        self.last=np.asarray(state["last"]);self.run=np.asarray(state["run"])
        self.spent=np.asarray(state["spent"])


def checkpoint(model,optimizer,step,seed,best,stage,stage_started,penalties,extra=None):
    return {"model_type":"factorized_recurrent_gru_v3",
            "policy_state_dict":model.state_dict(),
            "optimizer_state_dict":optimizer.state_dict(),"step":step,"seed":seed,
            "best_eval_score":best,"curriculum_stage":stage,
            "stage_started":stage_started,"penalty_state":penalties.state_dict(),
            "python_rng_state":random.getstate(),"numpy_rng_state":np.random.get_state(),
            "torch_rng_state":torch.get_rng_state(),
            "cuda_rng_state":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "extra":extra or {}}


def run(total_steps=5_000_000,num_games=8,rollout_steps=1024,replay_steps=128,
        seed=31,output="training_v3/agent.pt",init_checkpoint=None,
        resume_checkpoint=None,save_every=50_000,gate_every=250_000,
        eval_episodes=20,lr_start=6e-5,lr_end=8e-6,
        ent_start=0.002,ent_end=0.0003,target_kl=0.01,
        selfplay_checkpoints=(),max_hours=None,reset_best_score=False,
        dense_shaping=False):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg=RunConfig(num_vec_envs=num_games,num_cpus=1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_v3_model(cfg).to(device);resume=None;transfer=None
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        resume=torch.load(resume_checkpoint,map_location=device,weights_only=False)
        model.load_state_dict(resume["policy_state_dict"])
    elif init_checkpoint:
        transfer=transfer_v2_representation(model,init_checkpoint)
    hp=PPOHyperparams(n_epochs=3,minibatch_size=replay_steps*num_games,
                      ent_coef=ent_start,target_kl=target_kl,lr=lr_start,
                      # gamma*lambda ~= .999 gives a ~1,000-decision credit
                      # horizon. The previous .977 product effectively saw
                      # only ~43 decisions despite collecting 1,024.
                      gamma=0.9995,gae_lambda=0.9995)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr_start,eps=1e-5)
    if resume and "optimizer_state_dict" in resume:
        optimizer.load_state_dict(resume["optimizer_state_dict"])
    step=int(resume.get("step",0)) if resume else 0
    run_started_step=step
    best=float(resume.get("best_eval_score",-float("inf"))) if resume else -float("inf")
    if reset_best_score:best=-float("inf")
    stage=int(resume.get("curriculum_stage",0)) if resume else 0
    stage_started=int(resume.get("stage_started",step)) if resume else step
    penalties=BoundedAntiLoopReward(num_games)
    if resume: penalties.load_state_dict(resume.get("penalty_state"))
    if resume:
        random.setstate(resume["python_rng_state"]);np.random.set_state(resume["numpy_rng_state"])
        torch.set_rng_state(resume["torch_rng_state"].cpu())
        if torch.cuda.is_available() and resume.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume["cuda_rng_state"]])
    selfplay_pool=list(selfplay_checkpoints)
    if output:
        selfplay_pool.extend(sorted(glob.glob(output+".opponents/step*.pt")))
        selfplay_pool=list(dict.fromkeys(selfplay_pool))
    def new_collector():
        opponent=CURRICULUM[stage]["opponent"]
        if stage==len(CURRICULUM)-1 and selfplay_pool:
            opponent=["random","aggressive","passive","cyclic"]+[
                {"type":"checkpoint","path":path} for path in selfplay_pool[-4:]]
        return ParallelFixedRandomOpponentCollector(
            cfg,num_games,seed+stage*100_000,opponent,
            dense_shaping_scale=1.0 if dense_shaping else None)
    collector=new_collector();obs=collector.reset(seed=seed+step)
    state=model.initial_state(num_games,device)
    next_save=((step//save_every)+1)*save_every
    next_gate=((step//gate_every)+1)*gate_every
    started=time.time();actor_updates=0
    eval_seeds=HELD_OUT_EVAL_SEEDS[:eval_episodes]
    print(json.dumps({"event":"v3_start","step":step,"device":str(device),
          "stage":stage,"opponent":CURRICULUM[stage]["opponent"],
          "rollout_steps":rollout_steps,"replay_steps":replay_steps,
          "transferred_tensors":len(transfer["loaded"]) if transfer else 0}),flush=True)
    try:
        while step < total_steps:
            if max_hours is not None and time.time()-started>=max_hours*3600:
                print(json.dumps({"event":"time_limit","step":step,
                                  "max_hours":max_hours}),flush=True)
                break
            progress=min(step/max(total_steps,1),1.)
            shaping_scale=(max(0.0, 1.0-(step-run_started_step)/
                               max(total_steps-run_started_step,1))
                           if dense_shaping else 0.0)
            if dense_shaping:
                collector.set_dense_shaping_scale(shaping_scale)
            hp.ent_coef=ent_start+progress*(ent_end-ent_start)
            lr=lr_start+progress*(lr_end-lr_start)
            for group in optimizer.param_groups:group["lr"]=lr
            ob=[];ac=[];lp=[];rw=[];dn=[];va=[];states=[];envrw=[];auxrw=[]
            shaping_components={}
            decisions=min(rollout_steps,(total_steps-step+num_games-1)//num_games)
            for _ in range(decisions):
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                states.append(state.detach().clone())
                with torch.no_grad():action,logp,value,next_state=model.act(x,state)
                result=collector.step(action.cpu().numpy())
                done=torch.from_numpy(result.dones.astype(bool)).to(device)
                auxiliary=(result.shaping_rewards if dense_shaping else
                           penalties.step(action.cpu().numpy(),result.dones))
                combined=np.clip(result.environment_rewards+auxiliary,-1.,1.)
                for name, values in (result.shaping_components or {}).items():
                    shaping_components[name]=shaping_components.get(name,0.0)+float(values.sum())
                ob.append(x);ac.append(action);lp.append(logp);va.append(value);dn.append(done)
                rw.append(torch.from_numpy(combined).to(device))
                envrw.append(torch.from_numpy(result.environment_rewards).to(device))
                auxrw.append(torch.from_numpy(auxiliary).to(device))
                state=next_state*(~done).float().unsqueeze(1);obs=result.observations
                step += num_games
            with torch.no_grad():
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                _,_,last_value,_=model.act(x,state)
            rewards=torch.stack(rw);dones=torch.stack(dn);values=torch.stack(va)
            advantages,returns=compute_gae(rewards,values,dones.float(),last_value,
                                           hp.gamma,hp.gae_lambda)
            update_policy=bool((torch.stack(envrw)!=0).any() or
                               (torch.stack(auxrw)!=0).any())
            metrics=factorized_ppo_update(
                model,optimizer,torch.stack(ob),torch.stack(ac),torch.stack(lp),
                advantages,returns,values,torch.stack(states),dones,hp,replay_steps,
                update_policy)
            actor_updates+=int(update_policy)
            er=torch.stack(envrw);ar=torch.stack(auxrw)
            print(json.dumps({"event":"v3_update","step":step,"stage":stage,
                  "opponent":CURRICULUM[stage]["opponent"],
                  "environment_events":int((er!=0).sum()),
                  "aux_penalty":float(ar.sum()),"shaping_scale":shaping_scale,
                  "shaping_components":shaping_components,
                  "lr":lr,"ent_coef":hp.ent_coef,
                  **{k:v for k,v in metrics.items() if isinstance(v,(int,float,bool))}}),flush=True)
            if step>=next_save:
                atomic_save(checkpoint(model,optimizer,step,seed,best,stage,
                    stage_started,penalties,{"total_steps":total_steps}),output+".latest.pt")
                while next_save<=step:next_save+=save_every
            if step>=next_gate:
                current=CURRICULUM[stage]
                gate=evaluate(model,cfg,device,False,eval_seeds,current["opponent"])
                record={"event":"curriculum_gate","step":step,"stage":stage,
                        "opponent":current["opponent"],"evaluation":gate}
                timed_out=(current["max_steps"] is not None and
                           step-stage_started>=current["max_steps"])
                # The final mixed stage has no promotion threshold because
                # there is no later stage. Do not compare its sentinel None
                # with a float (the old code crashed at the first mixed gate).
                competent=(current["threshold"] is not None and
                           gate["mean_return"]>=current["threshold"])
                # Never promote a completely scoreless policy. A timeout may
                # relax the return threshold, but only after demonstrated wins.
                advance=(stage<len(CURRICULUM)-1 and
                         (competent or (timed_out and gate["win_rate"]>0.0)))
                record["competent"]=competent;record["timed_out"]=timed_out
                record["advance"]=advance;print(json.dumps(record),flush=True)
                if advance:
                    collector.close();stage+=1;stage_started=step
                    collector=new_collector();obs=collector.reset(seed=seed+step)
                    state=model.initial_state(num_games,device)
                    penalties=BoundedAntiLoopReward(num_games)
                    print(json.dumps({"event":"curriculum_advance","step":step,
                          "stage":stage,"opponent":CURRICULUM[stage]["opponent"]}),flush=True)
                elif stage==len(CURRICULUM)-1 and selfplay_pool:
                    snapshot_dir=output+".opponents";os.makedirs(snapshot_dir,exist_ok=True)
                    snapshot=os.path.join(snapshot_dir,f"step{step}.pt")
                    atomic_save({"model_type":"factorized_recurrent_gru_v3",
                                 "policy_state_dict":model.state_dict(),"step":step},snapshot)
                    selfplay_pool.append(snapshot)
                    # Recreate workers so the next quarter-million-step block
                    # faces the four newest frozen historical policies.
                    collector.close();collector=new_collector()
                    obs=collector.reset(seed=seed+step)
                    state=model.initial_state(num_games,device)
                    penalties=BoundedAntiLoopReward(num_games)
                # Full suite is the stable selection metric at major 1M boundaries.
                if step%1_000_000 < num_games*rollout_steps:
                    suite=evaluation_suite(model,cfg,device,eval_seeds,
                                            ("random","aggressive","passive","cyclic"))
                    score=sum(v["stochastic"]["mean_return"] for v in suite.values())/4
                    report={"event":"v3_milestone","step":step,"score":score,
                            "eval_suite":suite};print(json.dumps(report),flush=True)
                    payload=checkpoint(model,optimizer,step,seed,best,stage,stage_started,
                                       penalties,{"record":report,"total_steps":total_steps})
                    atomic_save(payload,f"{output}.step{(step//1_000_000)*1_000_000}.pt")
                    if score>best:
                        best=score;payload["best_eval_score"]=best
                        atomic_save(payload,output+".best.pt")
                atomic_save(checkpoint(model,optimizer,step,seed,best,stage,
                    stage_started,penalties,{"total_steps":total_steps}),output+".latest.pt")
                while next_gate<=step:next_gate+=gate_every
    finally:
        collector.close()
    final=checkpoint(model,optimizer,step,seed,best,stage,stage_started,penalties,
                     {"total_steps":total_steps,"wall_clock_s":time.time()-started})
    atomic_save(final,output);atomic_save(final,output+".latest.pt")
    print(json.dumps({"event":"v3_complete","step":step,"best_score":best}),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--total-steps",type=int,default=5_000_000)
    p.add_argument("--num-games",type=int,default=8)
    p.add_argument("--rollout-steps",type=int,default=1024)
    p.add_argument("--replay-steps",type=int,default=128)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--output",default="training_v3/agent.pt")
    p.add_argument("--init-checkpoint",default=None)
    p.add_argument("--resume-checkpoint",default=None)
    p.add_argument("--save-every",type=int,default=50_000)
    p.add_argument("--gate-every",type=int,default=250_000)
    p.add_argument("--eval-episodes",type=int,default=20)
    p.add_argument("--selfplay-checkpoints",nargs="*",default=[])
    p.add_argument("--max-hours",type=float,default=None)
    p.add_argument("--lr-start",type=float,default=6e-5)
    p.add_argument("--lr-end",type=float,default=8e-6)
    p.add_argument("--ent-start",type=float,default=.002)
    p.add_argument("--ent-end",type=float,default=.0003)
    p.add_argument("--reset-best-score",action="store_true")
    p.add_argument("--dense-shaping",action="store_true")
    a=p.parse_args();run(a.total_steps,a.num_games,a.rollout_steps,a.replay_steps,
        a.seed,a.output,a.init_checkpoint,a.resume_checkpoint,a.save_every,
        a.gate_every,a.eval_episodes,a.lr_start,a.lr_end,a.ent_start,a.ent_end,
        .01,tuple(a.selfplay_checkpoints),a.max_hours,a.reset_best_score,
        a.dense_shaping)


if __name__=="__main__":main()
