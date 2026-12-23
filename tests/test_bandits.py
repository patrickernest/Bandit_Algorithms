import numpy as np

from bandits.algorithms import EXP3, UCB1, LinUCB, SuccessiveElimination, ThompsonSampling
from bandits.environments import BernoulliBandit, LinearContextualBandit
from bandits.simulate import run


def test_ucb_finds_best_arm():
    env = BernoulliBandit([0.2, 0.8, 0.3], seed=0)
    p = UCB1(seed=0)
    run(p, env, 3000)
    assert int(np.argmax(p.counts)) == 1


def test_regret_is_sublinear():
    env = BernoulliBandit([0.5, 0.4, 0.3], seed=1)
    for p in (UCB1(seed=1), ThompsonSampling(seed=1)):
        r = run(p, env, 4000)
        # average per-round regret in the second half is much smaller than in the first rounds
        assert (r[-1] - r[2000]) / 2000 < 0.5 * r[200] / 200


def test_successive_elimination_drops_bad_arms():
    p = SuccessiveElimination(seed=0)
    run(p, BernoulliBandit([0.9, 0.1, 0.1], seed=0), 3000)
    assert p.active == [0]


def test_exp3_probabilities_valid():
    p = EXP3(horizon=100, seed=0)
    p.reset(4)
    p.select(0)
    assert np.isclose(p._p.sum(), 1) and (p._p > 0).all()


def test_linucb_beats_ucb_on_contextual():
    T = 3000
    lin = run(LinUCB(8, alpha=0.5, seed=0), LinearContextualBandit(5, 8, seed=2), T)[-1]
    ucb = run(UCB1(seed=0), LinearContextualBandit(5, 8, seed=2), T)[-1]
    assert lin < ucb
