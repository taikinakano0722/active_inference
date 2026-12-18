"""oracle を回して、奥まで探索できるかを見る（使い捨て）。"""
import itertools
import time

import numpy as np

from active_inference.analytic.oracle.base import OracleSettings
from active_inference.analytic.oracle.combo_lock import CombinationLockOracle
from active_inference.analytic.oracle.deep_sea import DeepSeaOracle
from active_inference.envs.base import reset_action, split_logs
from active_inference.envs.combo_lock import CombinationLock
from active_inference.envs.deep_sea import DeepSea


def settings(w_state, w_param, horizon, gamma):
    return OracleSettings(w_prag=0.0, w_state=w_state, w_param=w_param, ambiguity=True, gamma=gamma,
                          horizon=horizon, learn=True, state_ig="marginal", prior_var=1.0, forget=0.0)


def truth(env):
    return env.position if isinstance(env, DeepSea) else env.state


def believed(o):
    return o.pos if isinstance(o, DeepSeaOracle) else o.state


def depth(env):
    return env.position[1] if isinstance(env, DeepSea) else env._good_depth


def run(env, oracle, n_ep):
    first_goal, cov, reads, total = None, [], 0, 0
    for ep in range(n_ep):
        obs = env.step(reset_action(env))
        while True:
            _, act, _ = oracle.policy(None, split_logs(obs)[0])
            reads += believed(oracle) == truth(env)
            total += 1
            obs = env.step({**act, "reset": np.bool_(False)})
            if obs["is_last"]:
                oracle.on_step(dict(obs))
                reads += believed(oracle) == truth(env)
                total += 1
                break
        if first_goal is None and depth(env) == env.max_steps:
            first_goal = ep
        cov.append(oracle.coverage())
    return first_goal, cov, reads / total


n_ep = 60
cases = [
    ("deep_sea N=8 slip=0.2", lambda s: DeepSea(size=8, slip_prob=0.2, seed=s), DeepSeaOracle, 7),
    ("combo H=6 K=3 var=0.1", lambda s: CombinationLock(horizon=6, n_actions=3, seed=s), CombinationLockOracle, 6),
    ("combo H=6 K=3 var=0.1", lambda s: CombinationLock(horizon=6, n_actions=3, seed=s), CombinationLockOracle, 3),
]
conds = {"param": (0.0, 1.0), "state": (1.0, 0.0), "random": (0.0, 0.0)}
for (name, make_env, cls, horizon), (cond, (ws, wp)) in itertools.product(cases, conds.items()):
    grid = [(1.0, 16.0)] if cond == "random" else [(1.0, 16.0), (1.0, 1000.0), (0.1, 16.0), (0.1, 1000.0)]
    for alpha, gamma in grid:
        t0 = time.time()
        res = []
        for seed in range(5):
            env = make_env(seed)
            oracle = cls(env, settings(ws, wp, horizon, gamma), seed=seed, prior_alpha=alpha)
            res.append(run(env, oracle, n_ep))
        fg = [r[0] if r[0] is not None else "-" for r in res]
        cov20 = np.mean([r[1][19] for r in res])
        cov60 = np.mean([r[1][-1] for r in res])
        acc = np.mean([r[2] for r in res])
        print(f"{name} h={horizon} {cond:6s} α={alpha:<4} γ={gamma:<6}: first_goal={fg} "
              f"cov@20={cov20:.2f} cov@60={cov60:.2f} read={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
