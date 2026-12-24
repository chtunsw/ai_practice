# AlphaZero - Connect Four

[A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://www.science.org/doi/10.1126/science.aar6404)

Reproduction of AlphaZero paper in Connect Four game.

## Evaluate AlphaZero vs MCTS

```bash
# Options: --checkpoint, --games, --az-searches, --mcts-searches, --seed, --device, --verbose

# Default: 200 games, AZ 5000 searches vs MCTS 5000 rollouts, seed 99
alpha_zero/.venv/bin/python alpha_zero/src/evaluation/az_vs_mcts.py

# Quick test
alpha_zero/.venv/bin/python alpha_zero/src/evaluation/az_vs_mcts.py --games 20
```
