"""Эволюционное обучение PlayerBrain (ES, без градиентов).

Идея: политика — маленькая MLP; обучение не через backprop, а эволюцией:
    1. Фитнес кандидата = средняя разница очков против эвристической
       политики (зеркальный матч: те же игроки у обеих команд, поэтому
       разница — чистый эффект решений).
    2. Каждое поколение: population пар мутантов лучшей сети.

Улучшения относительно наивной версии:

- РОТАЦИЯ SEED (анти-переобучение). Каждое поколение оценивается на
  свежем наборе seed — сеть не может «выучить» конкретные матчи.
  Элита при смене набора перепроверяется на нём же, чтобы сравнение
  внутри поколения было честным. После обучения элита дополнительно
  оценивается на отложенном (held-out) наборе seed — это честная
  оценка обобщающей способности, в отбор она не участвует.

- ANTITHETIC SAMPLING (OpenAI-ES). Каждый мутант проверяется в паре:
  best + sigma*eps и best - sigma*eps. Шум оценки у пар скоррелирован
  (те же seed), поэтому знак направления виден намного чётче, чем у
  независимых мутантов, — стандартный приём снижения дисперсии ES.

- ПАРАЛЛЕЛЬНАЯ ОЦЕНКА. Кандидаты оцениваются пулом процессов
  (ProcessPoolExecutor); датасет загружается один раз на воркер
  (initializer), torch в воркерах ограничен одним потоком, чтобы
  не было oversubscription CPU.

- РАЗНЫЕ СОПЕРНИКИ (пункт 7). Фитнес — среднее по играм против
  НЕСКОЛЬКИХ пятёрок из датасета (Overall/Offense/Defense...), а не
  одного зеркала: сеть не может эксплуатировать особенности одного
  матчапа.

- SELF-PLAY / HALL OF FAME (пункт 8). Каждая новая элита попадает в
  архив (hall of fame, последние N). Часть игр кандидат играет против
  сетей из архива, а не против эвристик — соперник растёт вместе с
  политикой, и она не может «застрять» на одном приёме. Held-out
  оценка при этом остаётся против эвристик — для сравнимости с
  прошлыми запусками.

Запуск:
    python -m nba_analysis.textgame.training --generations 10 --pop 6 --games 12
"""
from __future__ import annotations

import argparse
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from ..config import AnalysisConfig
from ..pipeline import build_lineups, load_dataset
from .brain import DEFAULT_WEIGHTS, PlayerBrain
from .engine import simulate_game


def evaluate(brain: PlayerBrain, ctx, own_lineup, opp_lineups: list,
             hof: list, possessions: int, seeds: list[int]) -> float:
    """Средняя разница очков сети на заданных seed.

    Соперники чередуются: каждая третья игра — self-play против сети
    из hall of fame (если архив не пуст), остальные — против эвристик
    на разных пятёрках (opp_lineups по кругу).
    """
    diff = 0.0
    for i, seed in enumerate(seeds):
        if hof and i % 3 == 2:
            opp_lineup = own_lineup
            brain_b = hof[i % len(hof)]
        else:
            opp_lineup = opp_lineups[i % len(opp_lineups)]
            brain_b = None
        sa, sb = simulate_game(
            own_lineup, opp_lineup, ctx, possessions=possessions, seed=seed,
            show_court_first=False, printer=lambda _s: None,
            brain_a=brain, brain_b=brain_b,
        )
        diff += sa - sb
    return diff / max(len(seeds), 1)


def perturb(brain: PlayerBrain, noise: dict, sigma: float,
            sign: float) -> PlayerBrain:
    child = PlayerBrain()
    with torch.no_grad():
        state = {k: v + sign * sigma * noise[k]
                 for k, v in brain.state_dict().items()}
    child.load_state_dict(state)
    child.eval()
    return child


def draw_seeds(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1, 2 ** 31) for _ in range(n)]


# --- параллельная оценка: воркеры с собственной копией датасета -----------
_WORKER: dict = {}


def _init_worker() -> None:
    """Initializer пула: грузит датасет один раз на процесс-воркер."""
    torch.set_num_threads(1)
    cfg = AnalysisConfig()
    data = load_dataset(cfg)
    lineups = build_lineups(cfg, data)
    _WORKER["ctx"] = data.context
    _WORKER["own"] = lineups[0]           # за кого играет сеть
    _WORKER["opps"] = lineups             # пул соперников (по кругу)


def _brain_from_state(state) -> PlayerBrain:
    brain = PlayerBrain()
    brain.load_state_dict(state)
    brain.eval()
    return brain


def _eval_child(payload) -> float:
    """Оценка одного кандидата внутри воркера (state_dict пиклится)."""
    state, seeds, possessions, hof_states = payload
    brain = _brain_from_state(state)
    hof = [_brain_from_state(s) for s in hof_states]
    return evaluate(brain, _WORKER["ctx"], _WORKER["own"], _WORKER["opps"],
                    hof, possessions, seeds)


def train(generations: int, pop: int, games: int, possessions: int,
          base_seed: int, out_path, workers: int = 1,
          rotate: bool = True, hof_size: int = 4, log=print) -> PlayerBrain:
    cfg = AnalysisConfig()
    data = load_dataset(cfg)
    lineups = build_lineups(cfg, data)
    own_lineup, opp_lineups = lineups[0], lineups
    log(f"Обучение на пятёрке «{own_lineup.name}»: "
        f"{', '.join(p.name for p in own_lineup)}")
    log(f"Пул соперников (эвристики): "
        f"{', '.join(lu.name for lu in opp_lineups)}; "
        f"self-play против архива из {hof_size} элит")

    seed_rng = random.Random(base_seed)
    # Отложенный набор для честной финальной оценки (в отбор не идёт).
    holdout_seeds = draw_seeds(random.Random(base_seed + 999983), games)

    torch.manual_seed(base_seed)
    best = PlayerBrain()
    # Hall of fame: архив прошлых элит для self-play (state_dict'ы).
    hof: list[dict] = []

    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(max_workers=workers,
                                   initializer=_init_worker)
        log(f"Параллельная оценка: {workers} воркеров")
    else:
        _init_worker()  # кэш датасета в текущем процессе

    def eval_many(brains: list[PlayerBrain], seeds: list[int],
                  use_hof: bool = True) -> list[float]:
        hof_states = list(hof) if use_hof else []
        payloads = [(b.state_dict(), seeds, possessions, hof_states)
                    for b in brains]
        if pool is not None:
            return list(pool.map(_eval_child, payloads))
        return [_eval_child(p) for p in payloads]

    def join_hof(brain: PlayerBrain) -> None:
        hof.append({k: v.clone() for k, v in brain.state_dict().items()})
        if hof_size > 0:
            del hof[:-hof_size]
        else:
            hof.clear()

    started = time.perf_counter()
    seeds = draw_seeds(seed_rng, games)
    best_fit = eval_many([best], seeds)[0]
    log(f"поколение 0: фитнес случайной сети = {best_fit:+.2f} "
        f"(seed-набор 0, {games} игр)")
    join_hof(best)

    for gen in range(1, generations + 1):
        sigma = 0.35 * (0.85 ** gen)
        if rotate:
            seeds = draw_seeds(seed_rng, games)
            # Элита перепроверяется на новом наборе — сравнение честное.
            best_fit = eval_many([best], seeds)[0]

        # Antithetic: pop пар (+eps, -eps), шум общий внутри пары.
        noises = [{k: torch.randn_like(v)
                   for k, v in best.state_dict().items()}
                  for _ in range(pop)]
        children, pairs = [], []
        for eps in noises:
            children.append(perturb(best, eps, sigma, +1.0))
            children.append(perturb(best, eps, sigma, -1.0))
            pairs.append((len(children) - 2, len(children) - 1))

        fits = eval_many(children, seeds)
        top = max(range(len(children)), key=lambda i: fits[i])
        marker = ""
        if fits[top] > best_fit:
            best, best_fit = children[top], fits[top]
            join_hof(best)  # новая элита попадает в архив self-play
            marker = "  <- новая элита"
        # Диагностика antithetic: в скольких парах знак шума «сработал».
        agree = sum(1 for i, j in pairs
                    if (fits[i] - best_fit) * (fits[j] - best_fit) < 0)
        log(f"поколение {gen:>3}: фитнес {best_fit:+.2f} "
            f"(лучший мутант {fits[top]:+.2f}, sigma={sigma:.3f}, "
            f"пар с разнонаправленным эффектом {agree}/{pop}){marker}")

    # Честная оценка на отложенных seed против эвристик (без self-play —
    # для сравнимости с прошлыми запусками).
    holdout_fit = eval_many([best], holdout_seeds, use_hof=False)[0]
    best.save(out_path)
    log(f"Held-out фитнес (честная оценка, {games} новых игр): "
        f"{holdout_fit:+.2f}")
    log(f"Готово за {time.perf_counter() - started:.0f}с, "
        f"веса сохранены в {out_path}")
    if pool is not None:
        pool.shutdown()
    return best


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="nba-brain-train",
                                     description="Эволюционное обучение PlayerBrain")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--pop", type=int, default=6,
                        help="пар мутантов в поколении (оценок = 2×pop)")
    parser.add_argument("--games", type=int, default=12,
                        help="игр на оценку фитнеса (и размер held-out)")
    parser.add_argument("--possessions", type=int, default=24)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--workers", type=int,
                        default=max(1, min(8, (os.cpu_count() or 2) - 1)),
                        help="процессов для параллельной оценки (1 = без пула)")
    parser.add_argument("--no-rotate", action="store_true",
                        help="не менять seed-набор между поколениями")
    parser.add_argument("--hof", type=int, default=4,
                        help="размер архива элит для self-play (0 = выкл)")
    parser.add_argument("--out", default=str(DEFAULT_WEIGHTS))
    args = parser.parse_args(argv)
    train(args.generations, args.pop, args.games, args.possessions,
          args.seed, args.out, workers=args.workers,
          rotate=not args.no_rotate, hof_size=args.hof)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
