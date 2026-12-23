"""Multi-armed bandit algorithms.

Every policy follows the same small interface so they can be swapped in experiments:

    policy.reset(n_arms)
    arm = policy.select(t, context=None)
    policy.update(arm, reward, context=None)

Rewards are assumed to lie in [0, 1].
"""
from __future__ import annotations

import numpy as np


class Policy:
    name = "policy"

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)

    def reset(self, n_arms: int) -> None:
        self.n_arms = n_arms
        self.counts = np.zeros(n_arms)
        self.means = np.zeros(n_arms)

    def select(self, t: int, context=None) -> int:
        raise NotImplementedError

    def update(self, arm: int, reward: float, context=None) -> None:
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]

    def _argmax(self, values: np.ndarray) -> int:
        """Argmax with random tie-breaking."""
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best))


class ExploreThenCommit(Policy):
    """Pull every arm `m` times, then commit to the best empirical arm."""

    def __init__(self, m: int = 20, seed=None):
        super().__init__(seed)
        self.m = m
        self.name = f"ETC(m={m})"

    def select(self, t, context=None):
        if t < self.m * self.n_arms:
            return t % self.n_arms
        return self._argmax(self.means)


class EpsilonGreedy(Policy):
    """Explore uniformly with probability eps_t = min(1, c * K / t)."""

    def __init__(self, c: float = 1.0, seed=None):
        super().__init__(seed)
        self.c = c
        self.name = f"eps-greedy(c={c})"

    def select(self, t, context=None):
        eps = min(1.0, self.c * self.n_arms / (t + 1))
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_arms))
        return self._argmax(self.means)


class SuccessiveElimination(Policy):
    """Round-robin over active arms; drop arms whose UCB falls below the best LCB."""

    name = "successive-elim"

    def __init__(self, delta: float = 0.01, seed=None):
        super().__init__(seed)
        self.delta = delta

    def reset(self, n_arms):
        super().reset(n_arms)
        self.active = list(range(n_arms))
        self._queue: list[int] = []

    def select(self, t, context=None):
        if not self._queue:
            self._eliminate()
            self._queue = list(self.active)
        return self._queue.pop(0)

    def _eliminate(self):
        if self.counts[self.active].min() == 0:
            return
        n = self.counts[self.active]
        radius = np.sqrt(np.log(2 * self.n_arms * n ** 2 / self.delta) / (2 * n))
        mu = self.means[self.active]
        best_lcb = (mu - radius).max()
        self.active = [a for a, u in zip(self.active, mu + radius) if u >= best_lcb]


class UCB1(Policy):
    name = "UCB1"

    def __init__(self, alpha: float = 2.0, seed=None):
        super().__init__(seed)
        self.alpha = alpha

    def select(self, t, context=None):
        untried = np.flatnonzero(self.counts == 0)
        if untried.size:
            return int(untried[0])
        bonus = np.sqrt(self.alpha * np.log(t + 1) / self.counts)
        return self._argmax(self.means + bonus)


class ThompsonSampling(Policy):
    """Beta-Bernoulli Thompson Sampling (rewards in [0,1] are binarized)."""

    name = "Thompson"

    def reset(self, n_arms):
        super().reset(n_arms)
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)

    def select(self, t, context=None):
        return self._argmax(self.rng.beta(self.alpha, self.beta))

    def update(self, arm, reward, context=None):
        super().update(arm, reward)
        r = float(self.rng.random() < reward)  # Bernoulli trick for [0,1] rewards
        self.alpha[arm] += r
        self.beta[arm] += 1 - r


class EXP3(Policy):
    """Exponential weights for adversarial bandits, with importance-weighted losses."""

    name = "EXP3"

    def __init__(self, eta: float | None = None, horizon: int = 10_000, seed=None):
        super().__init__(seed)
        self.eta = eta
        self.horizon = horizon

    def reset(self, n_arms):
        super().reset(n_arms)
        self.log_w = np.zeros(n_arms)
        if self.eta is None:
            self.eta = np.sqrt(2 * np.log(n_arms) / (self.horizon * n_arms))

    def _probs(self):
        z = self.log_w - self.log_w.max()
        p = np.exp(z)
        return p / p.sum()

    def select(self, t, context=None):
        self._p = self._probs()
        return int(self.rng.choice(self.n_arms, p=self._p))

    def update(self, arm, reward, context=None):
        super().update(arm, reward)
        loss_hat = (1.0 - reward) / self._p[arm]
        self.log_w[arm] -= self.eta * loss_hat


class LinUCB(Policy):
    """Disjoint LinUCB: one ridge-regression model per arm over a d-dim context."""

    def __init__(self, dim: int, alpha: float = 1.0, lam: float = 1.0, seed=None):
        super().__init__(seed)
        self.dim, self.alpha, self.lam = dim, alpha, lam
        self.name = f"LinUCB(a={alpha})"

    def reset(self, n_arms):
        super().reset(n_arms)
        self.A = np.stack([self.lam * np.eye(self.dim) for _ in range(n_arms)])
        self.b = np.zeros((n_arms, self.dim))

    def select(self, t, context=None):
        x = np.asarray(context)
        scores = np.empty(self.n_arms)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            scores[a] = theta @ x + self.alpha * np.sqrt(x @ A_inv @ x)
        return self._argmax(scores)

    def update(self, arm, reward, context=None):
        super().update(arm, reward)
        x = np.asarray(context)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
