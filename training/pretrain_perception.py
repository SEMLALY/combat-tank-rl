"""Pretrain the recurrent visual encoder on pixel-derived combat geometry."""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.ppo import MASKED_ACTIONS
from training.recurrent_ppo import build_recurrent_model


def auxiliary_loss(prediction, target, valid):
    valid = valid.unsqueeze(-1)
    denom = valid.sum().clamp_min(1.0)
    position = (((torch.sigmoid(prediction[..., :4]) - target[..., :4]) ** 2)
                * valid).sum() / (4.0 * denom)
    los = (F.binary_cross_entropy_with_logits(
        prediction[..., 4], target[..., 4], reduction="none")
        * valid.squeeze(-1)).sum() / denom
    return position + 0.25 * los, position, los


@torch.no_grad()
def validation_metrics(model, obs, targets, valid, initial_state, dones):
    state = initial_state
    predictions=[]
    for t in range(obs.shape[0]):
        _,_,state=model.step(obs[t],state)
        predictions.append(model.aux_head(state))
        state=state*(~dones[t]).float().unsqueeze(-1)
    pred=torch.stack(predictions)
    mask=valid.bool()
    xy_error=(torch.sigmoid(pred[...,:4])-targets[...,:4]).abs()[mask].mean().item()
    los_accuracy=((torch.sigmoid(pred[...,4])>=.5)==targets[...,4].bool())[mask].float().mean().item()
    return xy_error,los_accuracy


def run(total_steps=100_000, num_games=8, sequence_steps=64, seed=0,
        output="experimental/perception/pretrained.pt"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg=RunConfig(num_vec_envs=num_games,num_cpus=1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=build_recurrent_model(cfg).to(device)
    # Pretraining updates only representation + auxiliary head. Actor/critic
    # heads retain their neutral initialization for subsequent PPO.
    parameters=(list(model.conv.parameters())+list(model.trunk_fc.parameters())+
                list(model.gru.parameters())+list(model.aux_head.parameters()))
    optimizer=torch.optim.Adam(parameters,lr=3e-4,eps=1e-5)
    collector=FixedRandomOpponentCollector(cfg,num_games,seed=seed,randomize_live_side=True)
    obs=collector.reset(seed=seed); state=model.initial_state(num_games,device)
    valid_actions=np.asarray([i for i in range(cfg.n_actions) if i not in MASKED_ACTIONS])
    rng=np.random.default_rng(seed); step=0; started=time.time(); update=0
    try:
        while step < total_steps:
            start_state=state.detach().clone(); ob=[]; tg=[]; vm=[]; dn=[]
            decisions=min(sequence_steps,(total_steps-step+num_games-1)//num_games)
            for _ in range(decisions):
                target,valid=collector.state_targets()
                x=torch.from_numpy(np.ascontiguousarray(obs)).to(device)
                ob.append(x);tg.append(torch.from_numpy(target).to(device))
                vm.append(torch.from_numpy(valid).to(device))
                actions=rng.choice(valid_actions,size=num_games)
                result=collector.step(actions)
                done=torch.from_numpy(result.dones).bool().to(device);dn.append(done)
                # Carry recurrent state using the pre-update parameters. It is
                # detached at every optimization boundary (truncated BPTT).
                with torch.no_grad(): _,_,state=model.step(x,state)
                state=state*(~done).float().unsqueeze(-1)
                obs=result.observations;step+=num_games
            observations=torch.stack(ob);targets=torch.stack(tg)
            valid=torch.stack(vm);dones=torch.stack(dn)
            train_state=start_state;pred=[]
            for t in range(observations.shape[0]):
                _,_,train_state=model.step(observations[t],train_state)
                pred.append(model.aux_head(train_state))
                train_state=train_state*(~dones[t]).float().unsqueeze(-1)
            pred=torch.stack(pred)
            loss,pos_loss,los_loss=auxiliary_loss(pred,targets,valid)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.0);optimizer.step();update+=1
            if update % 10 == 0 or step >= total_steps:
                xy,los_acc=validation_metrics(model,observations,targets,valid,start_state,dones)
                print(json.dumps({"event":"pretrain_update","step":step,
                    "loss":loss.item(),"position_loss":pos_loss.item(),
                    "los_loss":los_loss.item(),"xy_mae":xy,
                    "los_accuracy":los_acc,"elapsed_s":time.time()-started}),flush=True)
    finally: collector.close()
    report={"model_type":"recurrent_gru","pretraining":"pixel_geometry",
            "steps":step,"wall_clock_s":time.time()-started,
            "final_xy_mae":xy,"final_los_accuracy":los_acc}
    os.makedirs(os.path.dirname(output) or ".",exist_ok=True)
    torch.save({"model_type":"recurrent_gru","policy_state_dict":model.state_dict(),
                "report":report},output)
    with open(output+".report.json","w") as f:json.dump(report,f,indent=2)
    print(json.dumps({"event":"final_report",**report}),flush=True)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--total-steps',type=int,default=100_000)
    p.add_argument('--num-games',type=int,default=8);p.add_argument('--sequence-steps',type=int,default=64)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--output',default='experimental/perception/pretrained.pt')
    a=p.parse_args();run(a.total_steps,a.num_games,a.sequence_steps,a.seed,a.output)


if __name__=='__main__':main()
