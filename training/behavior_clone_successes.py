"""Replay successful trajectories and clone actions preceding positive scores."""
import argparse, json, math, os, random, time
import numpy as np
import torch
import torch.nn.functional as F

from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.ppo import mask_invalid_logits
from training.recurrent_ppo import build_recurrent_model


def credit_weights(rewards, horizon=128, decay=32.0):
    weights=np.zeros(len(rewards),np.float32)
    for event in np.flatnonzero(np.asarray(rewards)>0):
        lo=max(0,event-horizon+1)
        distance=event-np.arange(lo,event+1)
        weights[lo:event+1]=np.maximum(weights[lo:event+1],np.exp(-distance/decay))
    return weights


def train(checkpoint,dataset,epochs=8,chunk_steps=64,seed=0,
          output='experimental/demonstrations/cloned.pt'):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    cfg=RunConfig();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    payload=torch.load(checkpoint,map_location=device,weights_only=False)
    model=build_recurrent_model(cfg).to(device)
    model.load_state_dict(payload.get('policy_state_dict',payload))
    # Preserve the proven visual representation. Learn temporal control and
    # action mapping without allowing a small demo set to erase perception.
    for p in list(model.conv.parameters())+list(model.trunk_fc.parameters()):p.requires_grad_(False)
    params=list(model.gru.parameters())+list(model.policy_head.parameters())
    optimizer=torch.optim.Adam(params,lr=1e-4,eps=1e-5)
    trajectories=json.load(open(dataset))['trajectories'];started=time.time()
    for epoch in range(epochs):
        random.shuffle(trajectories);loss_sum=0.;updates=0;matched=0;events=0
        for trajectory in trajectories:
            c=FixedRandomOpponentCollector(cfg,1,seed=trajectory['collector_seed'],randomize_live_side=True)
            obs=c.reset(seed=trajectory['env_seed']);state=model.initial_state(1,device)
            actions=trajectory['actions'];expected=trajectory['rewards']
            weights=credit_weights(expected);offset=0
            try:
                while offset<len(actions):
                    end=min(offset+chunk_steps,len(actions));obs_seq=[];act_seq=[];weight_seq=[];done_seq=[]
                    for t in range(offset,end):
                        obs_seq.append(torch.from_numpy(np.ascontiguousarray(obs)).to(device))
                        act_seq.append(actions[t]);weight_seq.append(weights[t])
                        result=c.step(np.asarray([actions[t]]));done=bool(result.dones[0]);done_seq.append(done)
                        if abs(float(result.environment_rewards[0])-float(expected[t]))<1e-6:matched+=1
                        events+=1;obs=result.observations
                    if max(weight_seq)>0:
                        h=state.detach();logits=[]
                        for x,d in zip(obs_seq,done_seq):
                            logit,_,h=model.step(x,h);logits.append(mask_invalid_logits(logit))
                            if d:h=torch.zeros_like(h)
                        logits=torch.cat(logits);target=torch.tensor(act_seq,device=device)
                        w=torch.tensor(weight_seq,device=device)
                        loss=(F.cross_entropy(logits,target,reduction='none')*w).sum()/w.sum().clamp_min(1e-6)
                        optimizer.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(params,1.0);optimizer.step()
                        state=h.detach();loss_sum+=loss.item();updates+=1
                    else:
                        with torch.no_grad():
                            for x,d in zip(obs_seq,done_seq):
                                _,_,state=model.step(x,state)
                                if d:state.zero_()
                    offset=end
            finally:c.close()
        print(json.dumps({'event':'bc_epoch','epoch':epoch+1,'loss':loss_sum/max(updates,1),
            'updates':updates,'replay_match_rate':matched/max(events,1),
            'elapsed_s':time.time()-started}),flush=True)
    report={'model_type':'recurrent_gru','behavior_cloning':'positive_event_windows',
            'source_checkpoint':checkpoint,'dataset':dataset,'epochs':epochs}
    os.makedirs(os.path.dirname(output) or '.',exist_ok=True)
    torch.save({'model_type':'recurrent_gru','policy_state_dict':model.state_dict(),'report':report},output)
    print(json.dumps({'event':'final_report',**report}),flush=True);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--epochs',type=int,default=8);p.add_argument('--chunk-steps',type=int,default=64)
    p.add_argument('--seed',type=int,default=0);p.add_argument('--output',default='experimental/demonstrations/cloned.pt')
    a=p.parse_args();train(a.checkpoint,a.dataset,a.epochs,a.chunk_steps,a.seed,a.output)
if __name__=='__main__':main()
