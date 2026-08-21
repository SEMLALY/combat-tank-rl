"""Correctness/throughput smoke benchmark for collector implementations."""
import argparse,time
import numpy as np
from config.env_config import RunConfig
from training.fixed_opponent import FixedRandomOpponentCollector
from training.parallel_collector import ParallelFixedRandomOpponentCollector

def measure(cls,n,decisions,parallel,opponent="random"):
    cfg=RunConfig(num_vec_envs=n,num_cpus=n)
    c=(cls(cfg,n,seed=123,opponent=opponent) if parallel else
       cls(cfg,n,seed=123,randomize_live_side=True))
    try:
        obs=c.reset(seed=456);assert obs.shape==(n,*cfg.obs_shape)
        started=time.perf_counter();events=0
        for t in range(decisions):
            result=c.step(np.asarray([(t+i)%18 for i in range(n)]))
            assert result.observations.shape==(n,*cfg.obs_shape)
            events+=int(np.count_nonzero(result.environment_rewards))
        elapsed=time.perf_counter()-started
        return n*decisions/elapsed,events
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=8)
    p.add_argument('--decisions',type=int,default=128)
    p.add_argument('--opponent',default='random')
    a=p.parse_args()
    seq,e1=measure(FixedRandomOpponentCollector,a.games,a.decisions,False)
    par,e2=measure(ParallelFixedRandomOpponentCollector,a.games,a.decisions,True,a.opponent)
    print({'sequential_steps_per_second':seq,'parallel_steps_per_second':par,
           'speedup':par/seq,'sequential_events':e1,'parallel_events':e2})
if __name__=='__main__':main()
