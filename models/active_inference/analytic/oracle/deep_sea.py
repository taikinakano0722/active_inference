"""Deep Sea の oracle（envs/deep_sea.py）。

oracle が知っていること（生成モデルの構造）
  - 観測の作り方。行は歩数で分かる。列は、観測（Hadamard なら逆変換で戻したもの）の尤度と、
    前の位置と行動からの予測分布 p̄ を掛けて最大のものを選ぶ（MAP）。ノイズが 0 なら argmax
    （env.decode と同じ）。ノイズが大きいと argmax は読み違える（hadamard・noise_std 0.3・N=8 で 18%）
  - 毎歩 1 行下に落ちること、列 c から行ける列の候補が {c−1, c, c+1}（端は切る）であること
  - 報酬の規則（env.reward のときだけ使う）
oracle が学ぶこと（パラメータ）
  - 各 (行, 列, 行動) での次の列の確率 θ。候補の列の上に Dirichlet 事前 Dir(prior_alpha, …) を置き、
    観測した遷移を数えて事後にする（analytic/dirichlet.py）。どの行動が「右」かも、失敗の確率も、
    この数え上げで学ぶ。学習はエピソードをまたいで続く（settings.learn は見ない。常に学習する）。

各歩の項（計画の中で、信念 b（今の行での列の分布）から行動 a を取ったとき）
  パラメータの情報利得  Σ_c b(c) · I(θ_{行,c,a}; 次の列)          （Dirichlet の閉形式）
  状態の情報利得      Σ_c b(c) · H[p̄(次の列 | 行, c, a)]
                    観測から位置が分かるので I(s'; o') = H[s']。前の歩の位置は（計画の中でも）
                    その歩の観測で分かっているとみなし、1 歩先の条件付きエントロピーを足す。
                    深層モデルの kl_mc が、想像の各歩で z をサンプルして 1 歩先の事前を使うのと同じ形。
                    曖昧さ項を抜く条件（efe_mode: entropy）では観測ノイズのエントロピー（定数）が
                    足されるだけなので、同じ値を使う。
  実用項            env.reward のとき、右下に着く確率。そうでなければ 0
計画は base.Oracle と同じ全列挙（2^ホライズン 列）。行は単調に増えるので、1 本の列の中で同じ
(行, 列, 行動) を 2 回数えることはない。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import dirichlet as D
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.envs.deep_sea import DeepSea

__all__ = ["DeepSeaOracle"]


class DeepSeaOracle(Oracle):
    def __init__(self, env: DeepSea, settings: OracleSettings, seed: int = 0, prior_alpha: float = 1.0):
        super().__init__(settings, seed)
        self.env = env
        n = env.size
        self.n = n
        self.n_actions = 2
        self.episode_limit = int(env.max_steps)
        self.prior_alpha = float(prior_alpha)
        # support[c, c']: 列 c から列 c' へ行けるか
        self.support = np.zeros((n, n), bool)
        for c in range(n):
            self.support[c, list(env.next_cols(c))] = True
        # 観測した遷移の回数 counts[行, 列, 行動, 次の列]
        self.counts = np.zeros((n, n, 2, n))
        # 計画で何度も使うので、予測分布と情報利得の表を持ち、数を足したところだけ作り直す
        self.pred = np.zeros((n, n, 2, n))
        self.ig = np.zeros((n, n, 2))
        self.cond_ent = np.zeros((n, n, 2))
        self._refresh(slice(None), slice(None), slice(None))
        self.pos: tuple[int, int] | None = None

    # --- Dirichlet ---

    def alpha(self, row: Any, col: Any, action: Any) -> np.ndarray:
        """事後の α。候補でない列は 0。"""
        mask = self.support[col] if not isinstance(col, slice) else self.support[None, :, None, :]
        return np.where(mask, self.prior_alpha + self.counts[row, col, action], 0.0)

    def _refresh(self, row: Any, col: Any, action: Any) -> None:
        a = self.alpha(row, col, action)
        self.pred[row, col, action] = D.mean(a)
        self.ig[row, col, action] = D.info_gain(a)
        self.cond_ent[row, col, action] = D.entropy(D.mean(a))

    def learn(self, row: int, col: int, action: int, next_col: int) -> None:
        if not self.support[col, next_col]:
            return  # 読み違い（観測ノイズ）。数えない
        self.counts[row, col, action, next_col] += 1.0
        self._refresh(row, col, action)

    # --- Oracle の契約 ---

    def reset_belief(self) -> None:
        self.pos = None

    def _read(self, x: np.ndarray, row: int, prior: np.ndarray) -> int:
        """行 row での列の MAP。尤度の違いは v[行 × N + 列] / σ² だけで決まる。"""
        v = self.env.rich.decode(x)[row * self.n : (row + 1) * self.n]
        var = self.env.rich.noise_std**2
        if var <= 0:
            return int(np.argmax(np.where(prior > 0, v, -np.inf)))
        with np.errstate(divide="ignore"):
            return int(np.argmax(np.log(prior) + v / var))

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        x = np.asarray(obs[self.env.obs_key])
        row = min(self._t, self.n - 1)
        if prev_action is None or self.pos is None:
            self.pos = (row, 0)  # 左上から始まる
            return
        pr, pc = self.pos
        col = self._read(x, row, self.pred[pr, pc, int(prev_action)])
        self.learn(pr, pc, int(prev_action), col)
        self.pos = (row, col)

    def plan_belief(self) -> tuple[int, np.ndarray]:
        assert self.pos is not None
        b = np.zeros(self.n)
        b[self.pos[1]] = 1.0
        return self.pos[0], b

    def step_terms(self, belief: tuple[int, np.ndarray], action: int):
        row, b = belief
        if row >= self.n - 1:
            return dict(prag=0.0, state_ig=0.0, param_ig=0.0), belief, True
        cols = np.nonzero(b)[0]
        w = b[cols]
        nb = w @ self.pred[row, cols, action]
        terms = {
            "param_ig": float(w @ self.ig[row, cols, action]),
            "state_ig": float(w @ self.cond_ent[row, cols, action]),
            "prag": float(nb[-1]) if (self.env.reward and row + 1 == self.n - 1) else 0.0,
        }
        return terms, (row + 1, nb), row + 1 >= self.n - 1

    # --- 記録・評価用 ---

    def coverage(self) -> float:
        """行ける (行, 列, 行動)（列 ≤ 行、最下行を除く）のうち、一度でも試したものの割合。"""
        tried = self.counts.sum(-1) > 0
        rows, cols = np.tril_indices(self.n - 1)
        return float(tried[rows, cols].mean())
