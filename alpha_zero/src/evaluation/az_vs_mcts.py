"""Evaluate the trained AlphaZero agent against the MCTS baseline."""

import argparse
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyspiel
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
ALPHA_ZERO_ROOT = REPO_ROOT / "alpha_zero"
sys.path.insert(0, str(ALPHA_ZERO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "mcts" / "src"))

from alpha_zero.core import AlphaZeroMCTS, AlphaZeroNet
from mcts.core import MCTS


def wilson_interval(wins: float, games: int, z: float = 1.96) -> tuple[float, float]:
    p = wins / games
    denom = 1.0 + z * z / games
    center = (p + z * z / (2.0 * games)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * games)) / games) / denom
    return center - half, center + half


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play AlphaZero (5000 searches by default) against MCTS."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ALPHA_ZERO_ROOT / "alphazero_connect4.pt",
        help="Path to the AlphaZero state_dict checkpoint.",
    )
    parser.add_argument(
        "--games", type=int, default=200, help="Number of games (alternating P1/P2)."
    )
    parser.add_argument(
        "--az-searches", type=int, default=5000, help="MCTS simulations per AZ move."
    )
    parser.add_argument(
        "--mcts-searches",
        type=int,
        default=5000,
        help="Rollouts per baseline MCTS move.",
    )
    parser.add_argument("--seed", type=int, default=99, help="Random seed.")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for AlphaZero inference.",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print each finished game as it ends."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.games <= 0:
        raise SystemExit("--games must be positive")
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(args.device)
    game = pyspiel.load_game("connect_four")

    model = AlphaZeroNet().to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    az = AlphaZeroMCTS(model, device, num_searches=args.az_searches)
    mcts = MCTS(num_searches=args.mcts_searches)

    num_games = args.games
    states = [game.new_initial_state() for _ in range(num_games)]
    # Alternate colors: even-indexed games AZ is P1, odd-indexed games AZ is P2.
    az_players = [g % 2 for g in range(num_games)]
    active = list(range(num_games))

    results: dict[int, str] = {}
    last_progress = 0
    progress_step = max(1, num_games // 10)
    by_color = {
        0: {"W": 0, "D": 0, "L": 0},
        1: {"W": 0, "D": 0, "L": 0},
    }
    t0 = time.perf_counter()

    while active:
        az_turn = [i for i in active if states[i].current_player() == az_players[i]]
        mcts_turn = [i for i in active if states[i].current_player() != az_players[i]]

        actions: dict[int, int] = {}
        if az_turn:
            moves, _ = az.search_batch(
                [states[i] for i in az_turn], 0.0, add_noise=False
            )
            actions.update(zip(az_turn, moves))
        for i in mcts_turn:
            actions[i] = mcts.search(states[i])

        next_active = []
        for i in active:
            states[i].apply_action(actions[i])
            if states[i].is_terminal():
                r = states[i].player_return(az_players[i])
                result = "W" if r == 1.0 else ("L" if r == -1.0 else "D")
                results[i] = result
                by_color[az_players[i]][result] += 1
                if args.verbose:
                    print(
                        f"Game {i + 1:3d}/{num_games} (AZ as P{az_players[i] + 1}): "
                        f"{result} [{time.perf_counter() - t0:.0f}s]",
                        flush=True,
                    )
            else:
                next_active.append(i)
        active = next_active

        if not args.verbose and len(results) >= last_progress + progress_step:
            last_progress = len(results)
            w = sum(v == "W" for v in results.values())
            d = sum(v == "D" for v in results.values())
            losses = sum(v == "L" for v in results.values())
            print(
                f"Progress: {len(results):3d}/{num_games} games | "
                f"{w}W {d}D {losses}L [{time.perf_counter() - t0:.0f}s]",
                flush=True,
            )

    wins = sum(v == "W" for v in results.values())
    draws = sum(v == "D" for v in results.values())
    losses = sum(v == "L" for v in results.values())
    points = wins + 0.5 * draws
    score = points / num_games
    low, high = wilson_interval(points, num_games)
    elapsed = time.perf_counter() - t0

    print(
        f"\nRESULT AZ({args.az_searches}) vs MCTS({args.mcts_searches}): "
        f"{wins}W {draws}D {losses}L, score={score:.1%}, "
        f"95% CI={low:.1%}..{high:.1%}, time={elapsed:.1f}s"
    )
    for player in (0, 1):
        c = by_color[player]
        c_points = c["W"] + 0.5 * c["D"]
        c_games = c["W"] + c["D"] + c["L"]
        c_score = c_points / c_games if c_games else 0.0
        print(
            f"  AZ as P{player + 1}: {c['W']}W {c['D']}D {c['L']}L "
            f"({c_score:.1%} over {c_games} games)"
        )


if __name__ == "__main__":
    main()
