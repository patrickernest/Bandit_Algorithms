"""Reproduce the regret plots in figures/.

    python run_experiments.py --horizon 5000 --runs 10
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bandits.algorithms import (EXP3, UCB1, EpsilonGreedy, ExploreThenCommit, LinUCB,
                                SuccessiveElimination, ThompsonSampling)
from bandits.environments import BernoulliBandit, LinearContextualBandit, SwitchingBandit
from bandits.simulate import compare

MEANS = [0.7, 0.55, 0.45, 0.35, 0.25]


def plot(results, title, path):
    plt.figure(figsize=(6.5, 4))
    for name, (mean, se) in results.items():
        x = range(len(mean))
        plt.plot(x, mean, label=name)
        plt.fill_between(x, mean - 2 * se, mean + 2 * se, alpha=0.15)
    plt.xlabel("round")
    plt.ylabel("cumulative pseudo-regret")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
    print("saved", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=10000)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    T, R = a.horizon, a.runs

    stochastic = [ExploreThenCommit(m=50), EpsilonGreedy(c=5), SuccessiveElimination(),
                  UCB1(), ThompsonSampling(), EXP3(horizon=T)]
    res = compare(stochastic, lambda s: BernoulliBandit(MEANS, seed=s), T, R)
    plot(res, "Stochastic Bernoulli bandit (K=5)", out / "regret_stochastic.png")

    switching = [UCB1(), ThompsonSampling(), EXP3(horizon=T)]
    res = compare(switching, lambda s: SwitchingBandit(MEANS, period=T // 5, seed=s), T, R)
    plot(res, "Switching (non-stationary) bandit", out / "regret_switching.png")

    dim = 8
    contextual = [LinUCB(dim, alpha=0.5), UCB1(), EpsilonGreedy(c=5)]
    res = compare(contextual, lambda s: LinearContextualBandit(5, dim, seed=s), T, R)
    plot(res, "Linear contextual bandit (d=8)", out / "regret_contextual.png")

    for name, (mean, _) in res.items():
        print(f"{name:>16}: final regret {mean[-1]:.1f}")


if __name__ == "__main__":
    main()
