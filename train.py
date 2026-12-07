"""Обучение Q-learning и SARSA, кривые обучения и сравнение.

Запуск:  python train.py
Результаты: папка results/ (графики PNG и summary.md).
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agents import QLearningAgent, SarsaAgent
from env import ACTIONS, START_STATES, CompoteEnv, optimal_lifts

EPISODES = 150_000
SEEDS = [0, 1, 2, 3, 4]
EVAL_EVERY = 2500
ALPHA = 0.5          # среда детерминированная, можно учиться быстро
GAMMA = 0.99
EPS_START, EPS_END, EPS_DECAY_SHARE = 1.0, 0.02, 0.7
SMOOTH = 500

OUT = Path(__file__).parent / "results"
OPT = np.array([optimal_lifts(v) for v in START_STATES])
COLORS = {"Q-learning": "#1f77b4", "SARSA": "#d62728"}


def epsilon_at(ep: int) -> float:
    frac = min(1.0, ep / (EPISODES * EPS_DECAY_SHARE))
    return EPS_START + frac * (EPS_END - EPS_START)


def run_greedy(agent, env, volumes):
    """Жадный проход без исследования. Возвращает (успех, поднятия, ходы)."""
    s = env.reset(volumes)
    while True:
        a = agent.greedy(s, env.valid_actions())
        s, _, done, trunc = env.step(a)
        if done or trunc:
            return done, env.lifts, env.steps


def evaluate(agent, env):
    """Жадная политика на ВСЕХ возможных начальных состояниях."""
    lifts, success = [], []
    for v in START_STATES:
        ok, l, _ = run_greedy(agent, env, v)
        success.append(ok)
        lifts.append(l if ok else np.nan)
    lifts = np.array(lifts, dtype=float)
    success = np.array(success)
    return {
        "success": success.mean(),
        "optimal": np.mean(success & (lifts == OPT)),
        "mean_lifts": np.nanmean(lifts) if success.any() else np.nan,
    }


def train(agent_cls, seed):
    env = CompoteEnv(seed=seed)
    eval_env = CompoteEnv(seed=seed)
    agent = agent_cls(alpha=ALPHA, gamma=GAMMA, seed=seed)
    rewards = np.zeros(EPISODES)
    lifts = np.zeros(EPISODES)
    evals = []
    for ep in range(EPISODES):
        agent.epsilon = epsilon_at(ep)
        s = env.reset()
        valid = env.valid_actions()
        a = agent.act(s, valid)
        total = 0.0
        while True:
            s2, r, done, trunc = env.step(a)
            total += r
            valid2 = env.valid_actions()
            a2 = None if done else agent.act(s2, valid2)
            agent.update(s, a, r, s2, valid2, done, a2)
            if done or trunc:
                break
            s, a = s2, a2
        rewards[ep] = total
        lifts[ep] = env.lifts
        if (ep + 1) % EVAL_EVERY == 0:
            evals.append(evaluate(agent, eval_env))
    return agent, rewards, lifts, evals


def smooth(x, k=SMOOTH):
    return np.convolve(x, np.ones(k) / k, mode="valid")


def first_reach(curve, level):
    idx = np.flatnonzero(np.asarray(curve) >= level)
    return int((idx[0] + 1) * EVAL_EVERY) if idx.size else None


def describe_solution(agent, volumes):
    env = CompoteEnv()
    s = env.reset(volumes)
    lines = [f"Старт: {volumes}"]
    while True:
        a = agent.greedy(s, env.valid_actions())
        src, dst, amt = ACTIONS[a]
        new_lift = src != env.held
        s, _, done, trunc = env.step(a)
        mark = "поднять " if new_lift else "        "
        lines.append(f"  {mark}стакан {src + 1} -> стакан {dst + 1}: "
                     f"{amt * 25} мл   => {env.volumes}")
        if done or trunc:
            lines.append(f"Итого поднятий: {env.lifts} (оптимум {optimal_lifts(volumes)})")
            return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    results = {}
    for cls in (QLearningAgent, SarsaAgent):
        runs = []
        t0 = time.time()
        for seed in SEEDS:
            runs.append(train(cls, seed))
            print(f"{cls.name}: seed {seed} готов")
        results[cls.name] = {"runs": runs, "time": (time.time() - t0) / len(SEEDS)}

    x_eval = np.arange(1, EPISODES // EVAL_EVERY + 1) * EVAL_EVERY
    best_reward = -OPT.mean()  # средняя награда идеального агента (без учёта -0.01)

    # 1. Кривые обучения: награда за эпизод
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, res in results.items():
        curves = np.array([smooth(r[1]) for r in res["runs"]])
        m, sd = curves.mean(0), curves.std(0)
        x = np.arange(SMOOTH, EPISODES + 1)
        ax.plot(x, m, color=COLORS[name], label=f"{name} (среднее по {len(SEEDS)} запускам)")
        ax.fill_between(x, m - sd, m + sd, color=COLORS[name], alpha=0.2)
    ax.axhline(best_reward, ls="--", color="gray", label="оптимальный агент")
    ax.set_xlabel("Эпизод обучения")
    ax.set_ylabel(f"Награда за эпизод (скользящее среднее, {SMOOTH})")
    ax.set_title("Кривые обучения (награда при ε-жадном обучении)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=130)

    # 2. Жадная политика: число поднятий и доля оптимальных решений
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        ml = np.array([[e["mean_lifts"] for e in r[3]] for r in res["runs"]])
        op = np.array([[e["optimal"] for e in r[3]] for r in res["runs"]]) * 100
        axes[0].plot(x_eval, np.nanmean(ml, 0), color=COLORS[name], label=name, marker=".")
        axes[1].plot(x_eval, op.mean(0), color=COLORS[name], label=name, marker=".")
        axes[1].fill_between(x_eval, op.min(0), op.max(0), color=COLORS[name], alpha=0.2)
    axes[0].axhline(OPT.mean(), ls="--", color="gray", label="оптимум")
    axes[0].set_title("Среднее число поднятий (жадная политика,\nрешённые задачи)")
    axes[0].set_xlabel("Эпизод обучения")
    axes[0].set_ylabel("Поднятий")
    axes[1].set_title(f"Доля начальных состояний, решённых оптимально\n"
                      f"(все {len(START_STATES)} вариантов)")
    axes[1].set_xlabel("Эпизод обучения")
    axes[1].set_ylabel("%")
    axes[1].set_ylim(0, 101)
    for a in axes:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "greedy_evaluation.png", dpi=130)

    # 3. Таблица сравнения
    rows = []
    for name, res in results.items():
        finals = [r[3][-1] for r in res["runs"]]
        opt_curves = [[e["optimal"] for e in r[3]] for r in res["runs"]]
        reach = [first_reach(c, 0.95) for c in opt_curves]
        reach_txt = (f"{int(np.mean([x for x in reach if x]))}"
                     if all(reach) else f"{sum(map(bool, reach))}/{len(reach)} запусков")
        last_rew = np.mean([r[1][-5000:].mean() for r in res["runs"]])
        rows.append(
            f"| {name} | {np.mean([f['success'] for f in finals]) * 100:.1f}% "
            f"| {np.mean([f['optimal'] for f in finals]) * 100:.1f}% "
            f"| {np.mean([f['mean_lifts'] for f in finals]):.3f} "
            f"| {last_rew:.3f} | {reach_txt} | {res['time']:.1f} с |"
        )

    example = (8, 6, 2, 0)
    examples = "\n\n".join(
        f"**{name}**\n```\n{describe_solution(res['runs'][0][0], example)}\n```"
        for name, res in results.items()
    )
    summary = f"""# Результаты

Эпизодов обучения: {EPISODES}, запусков на метод: {len(SEEDS)} (seeds {SEEDS}).
Оценка — жадная политика на всех {len(START_STATES)} возможных начальных состояниях.
Оптимальное среднее число поднятий: **{OPT.mean():.3f}**.

| Метод | Решено задач | Решено оптимально | Ср. поднятий | Ср. награда (посл. 5000 эп.) | Эпизодов до 95% оптимальных | Время запуска |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

![Кривые обучения](learning_curves.png)

![Жадная политика](greedy_evaluation.png)

## Пример решения (стакан 1: 200 мл, 2: 150 мл, 3: 50 мл, 4: 0 мл)

{examples}
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
