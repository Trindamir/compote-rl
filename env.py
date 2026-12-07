"""Среда «Бабушкин компот».

4 стакана, объём компота измеряется в дискретных порциях (1 порция = 25 мл).
Вместимость стакана CAPACITY порций, всего компота N_GLASSES * TARGET порций,
поэтому поровну разлить всегда можно (по TARGET порций в стакан).

Действие: (откуда, куда, сколько порций). Агент «держит» стакан, из которого
наливал последним. Если следующее действие — налить из того же стакана, это
продолжение того же поднятия (один стакан можно разлить в несколько других
за одно поднятие). Если источник другой, это новое поднятие: награда -1.

Награды:
    -1     за каждое новое поднятие стакана (главная цель — минимум поднятий);
    -0.01  за каждое переливание (чтобы не дробить переливание без нужды);
    эпизод заканчивается, когда во всех стаканах поровну.
"""
from __future__ import annotations

import itertools
import random

N_GLASSES = 4
CAPACITY = 8          # порций в полном стакане (200 мл)
TARGET = 4            # порций в каждом стакане в конце (100 мл)
TOTAL = N_GLASSES * TARGET
MAX_STEPS = 30        # ограничение длины эпизода

LIFT_PENALTY = -1.0
POUR_PENALTY = -0.01

# Все действия (src, dst, amount)
ACTIONS = [
    (s, d, a)
    for s in range(N_GLASSES)
    for d in range(N_GLASSES)
    if s != d
    for a in range(1, CAPACITY + 1)
]
N_ACTIONS = len(ACTIONS)

# Все допустимые распределения компота по стаканам
VOLUME_STATES = [
    v
    for v in itertools.product(range(CAPACITY + 1), repeat=N_GLASSES)
    if sum(v) == TOTAL
]
VOL_INDEX = {v: i for i, v in enumerate(VOLUME_STATES)}
GOAL = (TARGET,) * N_GLASSES
START_STATES = [v for v in VOLUME_STATES if v != GOAL]

# held: -1 (ничего не поднято) или 0..3 -> 5 вариантов
N_HELD = N_GLASSES + 1
N_STATES = len(VOLUME_STATES) * N_HELD


def state_id(volumes: tuple, held: int) -> int:
    return VOL_INDEX[volumes] * N_HELD + (held + 1)


def _valid_actions(v: tuple) -> list[int]:
    return [
        i
        for i, (s, d, a) in enumerate(ACTIONS)
        if a <= v[s] and v[d] + a <= CAPACITY
    ]


VALID = {v: _valid_actions(v) for v in VOLUME_STATES}


class CompoteEnv:
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)
        self.volumes: tuple = GOAL
        self.held = -1
        self.steps = 0
        self.lifts = 0

    def reset(self, volumes: tuple | None = None) -> int:
        self.volumes = tuple(volumes) if volumes else self.rng.choice(START_STATES)
        self.held = -1
        self.steps = 0
        self.lifts = 0
        return state_id(self.volumes, self.held)

    def valid_actions(self) -> list[int]:
        return VALID[self.volumes]

    def step(self, action: int):
        s, d, a = ACTIONS[action]
        v = list(self.volumes)
        assert a <= v[s] and v[d] + a <= CAPACITY, "недопустимое действие"
        reward = POUR_PENALTY
        if s != self.held:
            reward += LIFT_PENALTY
            self.lifts += 1
            self.held = s
        v[s] -= a
        v[d] += a
        self.volumes = tuple(v)
        self.steps += 1
        done = self.volumes == GOAL
        truncated = not done and self.steps >= MAX_STEPS
        return state_id(self.volumes, self.held), reward, done, truncated


def optimal_lifts(volumes: tuple) -> int:
    """Минимальное число поднятий.

    Каждый стакан, где компота больше нормы, обязан быть поднят хотя бы раз
    (иначе он не отдаст излишек). И этого достаточно: каждый такой стакан за
    одно поднятие разливает излишек по стаканам, где не хватает.
    Значит, минимум = число стаканов с излишком. Формула проверяется полным
    перебором в tests.py.
    """
    return sum(1 for x in volumes if x > TARGET)
