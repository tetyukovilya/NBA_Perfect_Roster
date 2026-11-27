"""Эволюционное обучение PlayerBrain (ES, без градиентов).

Идея: политика — маленькая MLP; обучение не через backprop, а эволюцией:
    1. Фитнес кандидата = средняя разница очков против эвристической
       политики на фиксированном наборе seed (зеркальный матч: те же
       игроки у обеих команд, поэтому разница — чистый эффект решений).
    2. Каждое поколение: population мутантов лучшей сети (гауссов шум
       с затухающей сигмой), лучший мутант лучше элиты — становится элитой.
    3. Лучшая сеть сохраняется в JSON (brain_weights.json).

Запуск:
    python -m nba_analysis.textgame.training --generations 10 --pop 8
"""
from __future__ import annotations

import argparse
import copy
import time

import torch

from ..config import AnalysisConfig
from ..pipeline import build_lineups, load_dataset
from .brain import DEFAULT_WEIGHTS, PlayerBrain
from .engine import simulate_game


def evaluate(brain: PlayerBrain, ctx, lineup, games: int, possessions: int,
             seeds: list[int]) -> float:
    """Средняя разница очков сети против эвристик на фиксированных seed."""
    diff = 0.0
    for g in range(games):
        sa, sb = simulate_game(
            lineup, lineup, ctx, possessions=possessions, seed=seeds[g],
            show_court_first=False, printer=lambda _s: None, brain_a=brain,
        )
        diff += sa - sb
    return diff / max(games, 1)


def mutate(brain: PlayerBrain, sigma: float) -> PlayerBrain:
    child = PlayerBrain()
    with torch.no_grad():
        state = {k: v + sigma * torch.randn_like(v)
                 for k, v in brain.state_dict().items()}
    child.load_state_dict(state)
    child.eval()
    return child


def train(generations: int, pop: int, games: int, possessions: int,
          base_seed: int, out_path, log=print) -> PlayerBrain:
    cfg = AnalysisConfig()
    data = load_dataset(cfg)
    lineup = build_lineups(cfg, data)[0]  # Overall — сильнейшая пятёрка
    log(f"Обучение на пятёрке «{lineup.name}»: "
        f"{', '.join(p.name for p in lineup)}")

    seeds = [base_seed + i * 7919 for i in range(games)]
    best = PlayerBrain()
    torch.manual_seed(base_seed)
    best_fit = evaluate(best, data.context, lineup, games, possessions, seeds)
    log(f"поколение 0: фитнес случайной сети = {best_fit:+.2f}")

    started = time.perf_counter()
    for gen in range(1, generations + 1):
        sigma = 0.35 * (0.85 ** gen)
        children = [mutate(best, sigma) for _ in range(pop)]
        fits = [evaluate(c, data.context, lineup, games, possessions, seeds)
                for c in children]
        top = max(range(pop), key=lambda i: fits[i])
        marker = ""
        if fits[top] > best_fit:
            best, best_fit = children[top], fits[top]
            marker = "  <- новая элита"
        log(f"поколение {gen:>3}: фитнес {best_fit:+.2f} "
            f"(лучший мутант {fits[top]:+.2f}, sigma={sigma:.3f}){marker}")

    best.save(out_path)
    log(f"Готово за {time.perf_counter() - started:.0f}с, "
        f"веса сохранены в {out_path}")
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nba-brain-train",
                                     description="Эволюционное обучение PlayerBrain")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--pop", type=int, default=8, help="мутантов в поколении")
    parser.add_argument("--games", type=int, default=6, help="игр на оценку фитнеса")
    parser.add_argument("--possessions", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args(argv)
    train(args.generations, args.pop, args.games, args.possessions,
          args.seed, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
