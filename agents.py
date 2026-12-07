"""Два табличных метода обучения: Q-learning (off-policy) и SARSA (on-policy).

Оба используют ε-жадную стратегию только по допустимым действиям
(нельзя налить больше, чем есть, и перелить через край).
"""
from __future__ import annotations

import random

import numpy as np

from env import N_ACTIONS, N_STATES


class TabularAgent:
    name = "base"

    def __init__(self, alpha=0.1, gamma=0.99, seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = 1.0
        self.rng = random.Random(seed)
        # Нулевая инициализация оптимистична (все награды отрицательные),
        # это само по себе подталкивает к исследованию.
        self.Q = np.zeros((N_STATES, N_ACTIONS))

    def greedy(self, s: int, valid: list[int]) -> int:
        q = self.Q[s, valid]
        best = np.flatnonzero(q == q.max())
        return valid[self.rng.choice(best)]

    def act(self, s: int, valid: list[int]) -> int:
        if self.rng.random() < self.epsilon:
            return self.rng.choice(valid)
        return self.greedy(s, valid)

    def max_q(self, s: int, valid: list[int]) -> float:
        return float(self.Q[s, valid].max())


class QLearningAgent(TabularAgent):
    """Q(s,a) += α [r + γ max_a' Q(s',a') − Q(s,a)]"""

    name = "Q-learning"

    def update(self, s, a, r, s2, valid2, done, a2=None):
        target = r if done else r + self.gamma * self.max_q(s2, valid2)
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])


class SarsaAgent(TabularAgent):
    """Q(s,a) += α [r + γ Q(s',a') − Q(s,a)], где a' — действие, которое
    агент действительно выберет следующим (с учётом ε)."""

    name = "SARSA"

    def update(self, s, a, r, s2, valid2, done, a2=None):
        target = r if done else r + self.gamma * self.Q[s2, a2]
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
