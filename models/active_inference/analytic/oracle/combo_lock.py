"""Diabolical Combination Lock の oracle（envs/combo_lock.py）。

oracle が知っていること（生成モデルの構造）
  - 観測の作り方（Hadamard 行列とノイズの分散）。段は歩数で分かる。状態 (A, B, C) は、Hadamard の逆変換で
    戻したベクトルの尤度 N(v; e_k + e_h, σ² I) と、前の状態と行動からの予測分布 p̄ を掛けて最大のものを選ぶ
    （MAP）。論文どおりの分散 0.1 では、単純な argmax（env.decode）は 8% ほど読み違える（段の読み違いが大半）
  - 毎歩 1 段進み、次の段の A・B・C のどれかになること
  - 報酬の規則と、stop_on_bad のときは C に落ちたら終わること
oracle が学ぶこと（パラメータ）
  - 各 (段, 状態, 行動) での次の状態 (A, B, C) の確率 θ。Dir(prior_alpha, prior_alpha, prior_alpha) を置き、
    観測した遷移を数えて事後にする（analytic/dirichlet.py）。正解の行動も、C からは C にしか行かない
    ことも、この数え上げで学ぶ。学習はエピソードをまたいで続く（settings.learn は見ない。常に学習する）。

各歩の項（計画の中で、信念 b（今の段での A・B・C の分布）から行動 a を取ったとき）
  パラメータの情報利得  Σ_k b(k) · I(θ_{h,k,a}; 次の状態)
  状態の情報利得      Σ_k b(k) · H[p̄(次の状態 | h, k, a)]
                    観測から状態が分かるので I(s'; o') = H[s']（1 歩先の条件付きエントロピー。
                    deep_sea.py の説明と同じ）。正解の行動では A・B が半々なので、学習が進んでも ln 2 が残る。
                    つまり**この環境では状態の情報利得も「正しい道を進む」ことを好む**。パラメータの項だけの
                    効きを見るなら、状態の項はオフにすること。
  実用項            env.reward のとき、最後の段で良い状態にいる確率。そうでなければ 0
stop_on_bad のとき、C に落ちたあとは遷移がないので、C からの項は 0 とする。
計画は base.Oracle と同じ全列挙（K^ホライズン 列）。段は単調に増えるので、1 本の列の中で同じ
(段, 状態, 行動) を 2 回数えることはない。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import dirichlet as D
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.envs.combo_lock import BAD, CombinationLock

__all__ = ["CombinationLockOracle"]


class CombinationLockOracle(Oracle):
    def __init__(
        self, env: CombinationLock, settings: OracleSettings, seed: int = 0, prior_alpha: float = 1.0
    ):
        super().__init__(settings, seed)
        self.env = env
        self.H = env.horizon
        self.n_actions = env.n_actions
        self.episode_limit = int(env.max_steps)
        self.prior_alpha = float(prior_alpha)
        # 観測した遷移の回数 counts[段, 状態, 行動, 次の状態]
        self.counts = np.zeros((self.H, 3, self.n_actions, 3))
        self.pred = np.zeros_like(self.counts)
        self.ig = np.zeros(self.counts.shape[:3])
        self.cond_ent = np.zeros(self.counts.shape[:3])
        self._refresh(slice(None), slice(None), slice(None))
        self.state: tuple[int, int] | None = None

    # --- Dirichlet ---

    def alpha(self, h: Any, k: Any, action: Any) -> np.ndarray:
        return self.prior_alpha + self.counts[h, k, action]

    def _refresh(self, h: Any, k: Any, action: Any) -> None:
        a = self.alpha(h, k, action)
        self.pred[h, k, action] = D.mean(a)
        self.ig[h, k, action] = D.info_gain(a)
        self.cond_ent[h, k, action] = D.entropy(D.mean(a))
        if self.env.stop_on_bad:
            # C からは遷移しない（エピソードが終わる）ので、学ぶものはない
            self.pred[:, BAD] = np.array([0.0, 0.0, 1.0])
            self.ig[:, BAD] = 0.0
            self.cond_ent[:, BAD] = 0.0

    def learn(self, h: int, k: int, action: int, next_k: int) -> None:
        self.counts[h, k, action, next_k] += 1.0
        self._refresh(h, k, action)

    # --- Oracle の契約 ---

    def reset_belief(self) -> None:
        self.state = None

    def _read(self, x: np.ndarray, prior: np.ndarray) -> int:
        """状態 (A, B, C) の MAP。段は分かっているので、尤度の違いは v[k] / σ² だけで決まる。"""
        v = self.env.rich.decode(x)[:3]
        if self.env.noise_var <= 0:
            return int(np.argmax(np.where(prior > 0, v, -np.inf)))
        with np.errstate(divide="ignore"):
            return int(np.argmax(np.log(prior) + v / self.env.noise_var))

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        x = np.asarray(obs[self.env.obs_key])
        h = min(self._t, self.H)
        if prev_action is None or self.state is None:
            # 段 0 は A か B から等確率で始まる
            self.state = (h, self._read(x, np.array([0.5, 0.5, 0.0])))
            return
        ph, pk = self.state
        k = self._read(x, self.pred[ph, pk, int(prev_action)])
        self.learn(ph, pk, int(prev_action), k)
        self.state = (h, k)

    def plan_belief(self) -> tuple[int, np.ndarray]:
        assert self.state is not None
        b = np.zeros(3)
        b[self.state[1]] = 1.0
        return self.state[0], b

    def step_terms(self, belief: tuple[int, np.ndarray], action: int):
        h, b = belief
        if h >= self.H:
            return dict(prag=0.0, state_ig=0.0, param_ig=0.0), belief, True
        ks = np.nonzero(b)[0]
        w = b[ks]
        nb = w @ self.pred[h, ks, action]
        terms = {
            "param_ig": float(w @ self.ig[h, ks, action]),
            "state_ig": float(w @ self.cond_ent[h, ks, action]),
            "prag": float(nb[0] + nb[1]) if (self.env.reward and h + 1 == self.H) else 0.0,
        }
        done = h + 1 >= self.H or (self.env.stop_on_bad and nb[BAD] >= 1.0)
        return terms, (h + 1, nb), done

    # --- 記録・評価用 ---

    def coverage(self) -> float:
        """良い状態での (段, 状態, 行動) のうち、一度でも試したものの割合。"""
        tried = self.counts[:, :2].sum(-1) > 0
        return float(tried.mean())
