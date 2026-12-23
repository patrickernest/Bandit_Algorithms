"""Reward environments: stochastic Bernoulli, adversarial (switching), and linear contextual."""
from __future__ import annotations

import numpy as np


class BernoulliBandit:
    def __init__(self, means, seed: int | None = None):
        self.means = np.asarray(means, dtype=float)
        self.n_arms = len(self.means)
        self.rng = np.random.default_rng(seed)

    def context(self, t):
        return None

    def pull(self, arm: int, t: int) -> float:
        return float(self.rng.random() < self.means[arm])

    def best_mean(self, t, context=None) -> float:
        return float(self.means.max())

    def mean(self, arm, t, context=None) -> float:
        return float(self.means[arm])


class SwitchingBandit(BernoulliBandit):
    """The best arm changes every `period` steps: hard for UCB, fine for EXP3."""

    def __init__(self, means, period: int = 1000, seed=None):
        super().__init__(means, seed)
        self.period = period

    def _means_at(self, t):
        shift = (t // self.period) % self.n_arms
        return np.roll(self.means, shift)

    def pull(self, arm, t):
        return float(self.rng.random() < self._means_at(t)[arm])

    def best_mean(self, t, context=None):
        return float(self._means_at(t).max())

    def mean(self, arm, t, context=None):
        return float(self._means_at(t)[arm])


class LinearContextualBandit:
    """Reward = clip(theta_a . x + noise, 0, 1) with x drawn from the unit sphere."""

    def __init__(self, n_arms: int = 5, dim: int = 8, noise: float = 0.1, seed=None):
        self.rng = np.random.default_rng(seed)
        self.n_arms, self.dim, self.noise = n_arms, dim, noise
        theta = self.rng.normal(size=(n_arms, dim))
        self.theta = 0.5 * theta / np.linalg.norm(theta, axis=1, keepdims=True)

    def context(self, t):
        x = self.rng.normal(size=self.dim)
        self._x = x / np.linalg.norm(x)
        return self._x

    def _expected(self, x):
        return np.clip(0.5 + self.theta @ x, 0, 1)

    def pull(self, arm, t):
        r = self._expected(self._x)[arm] + self.noise * self.rng.normal()
        return float(np.clip(r, 0, 1))

    def best_mean(self, t, context=None):
        return float(self._expected(context).max())

    def mean(self, arm, t, context=None):
        return float(self._expected(context)[arm])
