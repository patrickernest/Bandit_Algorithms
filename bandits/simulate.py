"""Run policies against an environment and record pseudo-regret."""
from __future__ import annotations

import copy

import numpy as np


def run(policy, env, horizon: int) -> np.ndarray:
    """Return the cumulative pseudo-regret curve (expected best reward minus expected reward)."""
    policy.reset(env.n_arms)
    regret = np.empty(horizon)
    total = 0.0
    for t in range(horizon):
        x = env.context(t)
        arm = policy.select(t, x)
        reward = env.pull(arm, t)
        policy.update(arm, reward, x)
        total += env.best_mean(t, x) - env.mean(arm, t, x)
        regret[t] = total
    return regret


def compare(policies, make_env, horizon: int = 5000, runs: int = 10):
    """Average regret curves over independent runs. `make_env(seed)` builds a fresh environment."""
    results = {}
    for p in policies:
        curves = []
        for r in range(runs):
            pol = copy.deepcopy(p)
            pol.rng = np.random.default_rng(1000 + r)
            curves.append(run(pol, make_env(r), horizon))
        curves = np.array(curves)
        results[p.name] = (curves.mean(0), curves.std(0) / np.sqrt(runs))
    return results
