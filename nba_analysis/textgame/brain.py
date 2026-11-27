"""Нейросетевая «мозговая» политика игрока (PyTorch).

Одна маленькая сеть играет за каждого игрока команды: на каждом тике
владелец мяча подаёт свои признаки (зона, дистанция защитника, часы,
его личные показатели, партнёры) и получает логиты:
    - 7 действий (SHOOT/FAKE/CROSSOVER/SCREEN/DRIVE/MOVE/PASS)
    - 4 вероятности цели паса (по порядку списка партнёров)

ВАЖНО: сеть только ВЫБИРАЕТ действие. Вероятности исходов (p2/p3,
потери, фолы) по-прежнему считает движок из PlayerProfile — тем же
способом, что Monte-Carlo симуляция (архитектурное правило проекта).

Обучение — эволюционное (training.py): фитнес = разница очков против
эвристической политики на фиксированных seed, веса мутируются.
Веса сохраняются в JSON (без pickle), чтобы грузить без torch-пickle.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

# Порядок действий в выходе сети — совпадает с actors.Action.
ACTION_ORDER = ("SHOOT", "FAKE", "CROSSOVER", "SCREEN", "DRIVE", "MOVE", "PASS")

# Признаки: 6 зон + дистанция защитника + часы + 5 своих показателей
# + обыгран-флаг + есть-большой + 4 партнёра × (дист. защитника, x, y).
N_FEATURES = 6 + 1 + 1 + 5 + 1 + 1 + 4 * 3  # = 28
N_ACTIONS = len(ACTION_ORDER)                # 7
N_TEAMMATES = 4
HIDDEN = 32

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "brain_weights.json"


class PlayerBrain(nn.Module):
    """MLP: признаки -> логиты действий и целей паса."""

    def __init__(self, hidden: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATURES, hidden), nn.Tanh(),
            nn.Linear(hidden, N_ACTIONS + N_TEAMMATES),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        return out[:N_ACTIONS], out[N_ACTIONS:]

    # --- сериализация без pickle -------------------------------------------
    def save(self, path: str | Path = DEFAULT_WEIGHTS) -> None:
        payload = {"arch": {"hidden": HIDDEN, "features": N_FEATURES},
                   "weights": {k: v.tolist() for k, v in self.state_dict().items()}}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_WEIGHTS) -> "PlayerBrain":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        brain = cls()
        state = {k: torch.tensor(v) for k, v in payload["weights"].items()}
        brain.load_state_dict(state)
        brain.eval()
        return brain


def _norm(v: float, scale: float) -> float:
    return max(0.0, min(v / scale, 1.0))


def extract_features(
    zone_value: str,
    nearest_def_dist: float,
    tick: int,
    ticks_total: int,
    profile,
    beat_open: bool,
    teammates: list,
) -> list[float]:
    """Вектор признаков для одного решения владельца мяча.

    teammates — список партнёров (без владельца); для каждого добавляем
    дистанцию до его защитника нельзя посчитать здесь (нет схемы опеки),
    поэтому кладём позицию и дистанцию до владельца.
    """
    zones = ("restricted", "paint", "midrange", "corner_three", "arc_three", "backcourt")
    feats = [1.0 if zone_value == z else 0.0 for z in zones]
    feats.append(_norm(nearest_def_dist, 14.0))
    feats.append(tick / max(ticks_total, 1))
    feats.append(_norm(profile.three_rate, 1.0))
    feats.append(_norm(profile.tov_rate, 0.4))
    feats.append(_norm(profile.p2, 0.85))
    feats.append(_norm(profile.p3, 0.85))
    feats.append(_norm(profile.usage, 0.4))
    feats.append(1.0 if beat_open else 0.0)
    feats.append(1.0 if any(t.pos in ("PF", "C") for t in teammates) else 0.0)
    # Партнёры: их открытость мы не знаем, но сеть видит, куда их вести.
    for t in teammates[:N_TEAMMATES]:
        feats.extend((_norm(t.dist_to(0.0, 0.0), 16.0),  # близость к кольцу
                      _norm(abs(t.y) / 7.5, 1.0),        # ширина позиции
                      1.0 if t.pos in ("PF", "C") else 0.0))
    return feats


@torch.no_grad()
def decide(
    brain: PlayerBrain,
    feats: list[float],
    temperature: float = 0.0,
) -> tuple[int, int]:
    """(индекс действия, индекс партнёра для паса).

    temperature=0 — argmax (детерминированно); >0 — сэмплирование softmax.
    """
    x = torch.tensor(feats, dtype=torch.float32)
    logits_a, logits_t = brain(x)
    if temperature > 0:
        act = int(torch.multinomial(torch.softmax(logits_a / temperature, 0), 1))
        tgt = int(torch.multinomial(torch.softmax(logits_t, 0), 1))
    else:
        act = int(torch.argmax(logits_a))
        tgt = int(torch.argmax(logits_t))
    return act, min(tgt, N_TEAMMATES - 1)
