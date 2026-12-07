"""Проверка формулы оптимума полным перебором в ширину (BFS) по поднятиям.

Одно поднятие = взять стакан i и разлить из него любые количества
в любые другие стаканы (с учётом вместимости).
"""
import itertools
from collections import deque

from env import CAPACITY, GOAL, N_GLASSES, START_STATES, VOLUME_STATES, optimal_lifts


def one_lift_neighbors(v):
    for i in range(N_GLASSES):
        others = [j for j in range(N_GLASSES) if j != i]
        ranges = [range(CAPACITY - v[j] + 1) for j in others]
        for amounts in itertools.product(*ranges):
            if 0 < sum(amounts) <= v[i]:
                w = list(v)
                w[i] -= sum(amounts)
                for j, a in zip(others, amounts):
                    w[j] += a
                yield tuple(w)


def bfs_all():
    reverse = {v: set() for v in VOLUME_STATES}
    for v in VOLUME_STATES:
        for w in one_lift_neighbors(v):
            reverse[w].add(v)
    dist = {GOAL: 0}
    q = deque([GOAL])
    while q:
        w = q.popleft()
        for v in reverse[w]:
            if v not in dist:
                dist[v] = dist[w] + 1
                q.append(v)
    return dist


def test_optimal_formula():
    dist = bfs_all()
    bad = [v for v in START_STATES if dist[v] != optimal_lifts(v)]
    assert not bad, f"формула неверна для {bad[:5]}"
    print(f"OK: формула совпала с перебором на всех {len(START_STATES)} состояниях")


if __name__ == "__main__":
    test_optimal_formula()
