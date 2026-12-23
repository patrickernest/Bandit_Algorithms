# Bandit Algorithms for Online Decision-Making

Seven bandit algorithms behind one interface (`reset`, `select`, `update`), three environments
and a regret harness.

```
bandits/algorithms.py    ETC, epsilon-greedy, successive elimination, UCB1, Thompson, EXP3, LinUCB
bandits/environments.py  Bernoulli, switching (non-stationary), linear contextual
bandits/simulate.py      pseudo-regret curves averaged over seeds
run_experiments.py       reproduces the figures below
```

```bash
pip install -r requirements.txt
python run_experiments.py --horizon 10000 --runs 8
python -m pytest -q
```

![Stochastic regret](figures/regret_stochastic.png)
![Switching regret](figures/regret_switching.png)
![Contextual regret](figures/regret_contextual.png)

Thompson Sampling has the lowest regret on the stochastic problem; EXP3 holds up when the best
arm keeps changing; on the contextual problem LinUCB's regret is about 10x lower than
context-blind UCB1 (210 vs 2,030 after 10,000 rounds).

> This code is an independent implementation written for this portfolio. It is separate from my graded course submission: it uses its own synthetic or public data and its own design, and contains no course starter code, datasets or handouts.

## Background: the coursework version

I first built this as graded coursework in the UT Austin M.S. in Artificial Intelligence. Results in this section come from that version; its code stays private as the course requires.

Implemented and compared seven multi-armed bandit algorithms, the exploration-exploitation
methods behind A/B testing, recommendation and ad selection, by their regret.

| Algorithm | Setting |
| --- | --- |
| Explore-then-commit (ETC) | Stochastic |
| Epsilon-greedy | Stochastic |
| Successive elimination | Stochastic |
| Upper confidence bound (UCB) | Stochastic |
| EXP3 | Adversarial |
| LinUCB | Contextual / linear |
| Thompson Sampling | Bayesian |

### Tech

Python, NumPy, online learning, multi-armed and contextual bandits.

## License

MIT, see `LICENSE`.
