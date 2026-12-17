"""ガウス多腕バンディットの oracle（実装したい環境.md の 2 章）。

腕ごとの平均 μ_k に事前 N(0, prior_var)、観測ノイズ σ_k は既知（環境の真の値）。共役更新する。
学習した事後はエピソードをまたいで持ち越す。forget > 0 なら毎回の更新の前に、すべての腕の
事後分散に forget × prior_var を足す（忘却。μ が入れ替わる非定常テストで探索が戻るか）。

各歩の項（腕 a を引くとき）
  実用項        linear: λ m_a。gauss: −((m_a − r*)² + σ_a² + v_a) / (2 σ_C²)（予測分布での期待値）
  状態の情報利得  隠れ状態がないので 0。曖昧さ項を抜く条件では予測エントロピー ½ log(2πe(σ_a² + v_a))
                 （高ノイズの腕に引き寄せられる。ノイズTV と同じ失敗）
  パラメータの情報利得  ½ log(1 + v_a/σ_a²)。計画の中では、同じ腕を引くたびに v を事後分散へ縮める
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import gaussian as G
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.envs.bandit import GaussianBandit


class BanditOracle(Oracle):
    def __init__(self, env: GaussianBandit, settings: OracleSettings, seed: int = 0):
        super().__init__(settings, seed)
        self.env = env
        self.episode_limit = int(env.length)
        self.n_actions = env.k
        self.m = np.zeros(env.k)
        self.v = np.full(env.k, settings.prior_var)

    def reset_belief(self) -> None:
        pass  # 学習した事後は持ち越す

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        if prev_action is None or obs["is_first"]:
            return
        if self.s.forget > 0:
            self.v = self.v + self.s.forget * self.s.prior_var
        r = float(np.asarray(obs["value"]).reshape(-1)[0])
        a = prev_action
        self.m[a], self.v[a] = G.posterior_update(self.m[a], self.v[a], r, float(self.env.stds[a]) ** 2)

    def plan_belief(self):
        return self.m.copy(), self.v.copy()

    def step_terms(self, belief, a: int):
        m, v = belief
        sd2 = float(self.env.stds[a]) ** 2
        if self.env.pref == "linear":
            prag = self.env.lam * m[a]
        else:
            prag = -((m[a] - self.env.pref_target) ** 2 + sd2 + v[a]) / (2.0 * self.env.pref_std**2)
        state_ig = 0.0 if self.s.ambiguity else float(G.gaussian_entropy(np.sqrt(sd2 + v[a])))
        param_ig = float(0.5 * np.log1p(v[a] / sd2))
        v2 = v.copy()
        v2[a] = float(G.posterior_var(v[a], sd2, 1))
        return {"prag": float(prag), "state_ig": state_ig, "param_ig": param_ig}, (m, v2), False
