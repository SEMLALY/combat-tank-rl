# Combat Tank RL

Reinforcement-learning agent for PettingZoo's `combat_tank_v2` environment.
The final tournament package uses a factorized CNN-GRU policy trained for
7 million environment steps.

## Final submission

The deployable submission is self-contained in `submission/`:

- `agent.py` implements the required `Agent(nn.Module)` interface.
- `model.pt` contains inference-only champion weights.

The agent expects the official SuperSuit pipeline: two-frame max observation,
frame skip 4, clipped rewards, blue-channel reduction, 84x84 resize, four-frame
stacking, and agent indicators.

## Verification

Run the test suite from the project environment:

```bash
.venv/bin/python -m pytest -q
```

At packaging time, all 32 tests pass and the submission also passes an isolated
100-step smoke test through the official environment pipeline.
