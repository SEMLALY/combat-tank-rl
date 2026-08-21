"""Stateful fixed opponents usable without privileged RAM access."""
import random


def opponent_action_fn(style, seed=0):
    """Return collector callback (game_index, side, raw_obs) -> ALE action."""
    rngs={};steps={}
    movement=(3,4,6,7,8,9)
    movement_fire=(11,12,14,15,16,17)

    def state(i):
        if i not in rngs:rngs[i]=random.Random(seed+10_007*i);steps[i]=0
        steps[i]+=1
        return rngs[i],steps[i]

    def act(i,_side,_obs):
        rng,t=state(i)
        selected=style
        if style=="mixed":
            # Stable diversity across workers/games; seed varies by worker in
            # the multiprocessing collector.
            selected=("random","aggressive","passive","cyclic")[(seed+i)%4]
        if selected=="noop":return 0
        if selected=="random":return rng.randrange(18)
        if selected=="aggressive":
            return rng.choice(movement_fire) if rng.random()<0.75 else rng.choice(movement)
        if selected=="passive":
            return 1 if t%40==0 else movement[(t//24+i)%len(movement)]
        if selected=="cyclic":
            cycle=(6,14,7,15,8,16,9,17,1)
            return cycle[(t//12+i)%len(cycle)]
        raise ValueError(f"unknown opponent style {selected!r}")
    return act
