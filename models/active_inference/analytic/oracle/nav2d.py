"""Nav2D の oracle（実装したい環境.md の 3 章）。

遷移は既知で決定的、観測ノイズは格子の間隔より十分小さいので、位置は観測を丸めれば分かる。
したがって状態とパラメータの情報利得は 0。実用項だけで行動が決まる。

各歩の項（行動 a で p → p' のとき）
  実用項  E_o[log p̃(o)] = pref_sign · −(‖norm(p') − goal‖² + 2 σ_obs²) / (2 pref_std²)
  状態の情報利得  0。曖昧さ項を抜く条件では観測ノイズのエントロピー（定数なので行動は変わらない）
  パラメータの情報利得  0

value_iteration は、選好の対数を報酬にした割引なしの価値反復で、各位置からの最適な歩数を返す
（障害物がないので goal までのマンハッタン距離に一致する。log/optimal_len と同じ）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import gaussian as G
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.envs.nav2d import Nav2D


class Nav2DOracle(Oracle):
    def __init__(self, env: Nav2D, settings: OracleSettings, seed: int = 0):
        super().__init__(settings, seed)
        self.env = env
        self.episode_limit = int(env.max_steps)
        self.n_actions = 5
        self.p = (0, 0)

    def reset_belief(self) -> None:
        pass

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        o = np.asarray(obs["pos"], np.float64)
        grid = np.rint((o + 1.0) / 2.0 * (self.env.size - 1)).astype(int)
        grid = np.clip(grid, 0, self.env.size - 1)
        self.p = (int(grid[0]), int(grid[1]))

    def plan_belief(self):
        return self.p

    def step_terms(self, p, a: int):
        env = self.env
        q = env.move(p, a)
        d2 = float(np.sum(np.square(env.normalize(q) - env.normalize(env.goal))))
        prag = env.pref_sign * -(d2 + 2 * env.obs_std**2) / (2 * env.pref_std**2)
        state_ig = 0.0
        if not self.s.ambiguity and env.obs_std > 0:
            state_ig = float(2 * G.gaussian_entropy(env.obs_std))
        return {"prag": prag, "state_ig": state_ig, "param_ig": 0.0}, q, False


def value_iteration(env: Nav2D, iters: int = 200) -> np.ndarray:
    """goal に着くまでの最少歩数 (size, size)。決定的な遷移の価値反復（報酬は 1 歩 −1、goal は吸収）。"""
    n = env.size
    v = np.zeros((n, n))
    for _ in range(iters):
        new = np.zeros_like(v)
        for x in range(n):
            for y in range(n):
                if (x, y) == env.goal:
                    continue
                new[x, y] = max(-1.0 + v[env.move((x, y), a)] for a in range(5))
        if np.allclose(new, v):
            break
        v = new
    return -v
