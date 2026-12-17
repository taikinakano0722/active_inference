"""T 迷路の oracle（実装したい環境.md の 1 章と 4 章）。

信念は文脈の確率 b = P(c = R)。観測 y で厳密にベイズ更新する。
各歩の項（位置 a へ動いたとき）
  実用項        左右の腕: 期待報酬（左は (1−b)·reward + b·punish、右はその逆）。ほかは 0
  状態の情報利得  I(c; y | a) = H[Σ_c q(c) p(y|c, a)] − Σ_c q(c) H[p(y|c, a)]（求積。analytic/gaussian.py）
                 曖昧さ項を抜く条件（efe_mode: entropy）では、第 1 項の予測エントロピーだけ
  パラメータの情報利得  学習するとき（oracle.learn）、手がかり・おとりの平均 μ_{a,c} について。
                 μ_{a,c} を学ぶには y と文脈 c の両方が要り、c は腕に入って報酬を見るまで分からない。
                 そこで、このエピソードで見た（または計画の中で見る）学習対象の y は「保留」にしておき、
                 腕に入る歩でまとめて数える:
                   Σ_a Σ_c q(c) · ½ log(1 + n_a v_{a,c}/σ_a²)   （n_a はその位置で見た y の数）
                 腕に入らない列では 0。こうしないと、手がかりとおとりの間を行き来して情報利得を稼ぎ続け、
                 腕に入らないので学習も進まない（実際にそうなった）。
左右の腕の y は無情報で、報酬そのものは状態の情報利得に数えない（深層モデルも報酬はエンコードしない）。

学習（oracle.learn）
  手がかり・おとりの μ_{a,c} に事前 N(0, prior_var) を置く。腕に入った結果（報酬の符号）で文脈が
  分かったら、そのエピソードで見た y で共役更新する。腕に入らずに終わったエピソードは更新しない。
  予測分布は point なら N(m, σ²)、marginal なら N(m, σ² + v)。
  学習しないとき（1 章）は、環境の真の分布（TMaze.y_params）をそのまま使う。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import gaussian as G
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.envs.tmaze import LEFT, RIGHT, TMaze


class TMazeOracle(Oracle):
    def __init__(self, env: TMaze, settings: OracleSettings, seed: int = 0):
        super().__init__(settings, seed)
        self.env = env
        self.episode_limit = int(env.max_steps)
        self.n_actions = env.n_pos
        self.learnable = [env.index[n] for n in ("cue", "decoy") if n in env.index] if settings.learn else []
        # μ_{a,c} の事後（学習するときだけ使う）
        self.m = np.zeros((env.n_pos, 2))
        self.v = np.full((env.n_pos, 2), settings.prior_var)
        self.b = 0.5
        self._seen: list[tuple[int, float]] = []

    def y_dist(self, pos: int, context: int) -> tuple[float, float]:
        """計画と信念更新に使う y の予測分布 (平均, 標準偏差)。"""
        true_mean, std = self.env.y_params(pos, context)
        if pos not in self.learnable:
            return true_mean, std
        m, v = self.m[pos, context], self.v[pos, context]
        if self.s.state_ig == "marginal":
            return m, float(np.sqrt(std**2 + v))
        return m, std

    def reset_belief(self) -> None:
        self.b = 0.5
        self._seen = []

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        pos = int(np.argmax(obs["position"]))
        y = float(np.asarray(obs["y"]).reshape(-1)[0])
        self._seen.append((pos, y))
        (m0, s0), (m1, s1) = self.y_dist(pos, 0), self.y_dist(pos, 1)
        l0 = np.log(1 - self.b + 1e-300) + G.gaussian_logpdf(y, m0, s0)
        l1 = np.log(self.b + 1e-300) + G.gaussian_logpdf(y, m1, s1)
        self.b = float(1.0 / (1.0 + np.exp(l0 - l1)))

    def end_episode(self, tran: dict[str, Any]) -> None:
        if not self.learnable:
            return
        pos = int(np.argmax(tran["position"]))
        r = float(tran["reward"])
        if pos not in (LEFT, RIGHT) or r == 0.0:
            return  # 文脈が分からないまま終わった
        context = 0 if (pos == LEFT) == (r > 0) else 1
        for p, y in self._seen:
            if p in self.learnable:
                std = self.env.y_params(p, context)[1]
                self.m[p, context], self.v[p, context] = G.posterior_update(
                    self.m[p, context], self.v[p, context], y, std**2
                )

    def plan_belief(self) -> tuple[float, tuple[int, ...]]:
        """(b, 保留中の観測の数を位置ごとに数えたもの)。"""
        n = [0] * self.n_actions
        for p, _ in self._seen:
            if p in self.learnable:
                n[p] += 1
        return self.b, tuple(n)

    def _labelled_ig(self, w: list[float], n: tuple[int, ...]) -> float:
        """保留中の観測に文脈のラベルが付いたときのパラメータの情報利得。"""
        total = 0.0
        for a in self.learnable:
            if n[a] == 0:
                continue
            std = self.env.y_params(a, 0)[1]
            total += sum(w[c] * 0.5 * np.log1p(n[a] * self.v[a, c] / std**2) for c in (0, 1))
        return float(total)

    def step_terms(self, belief: tuple[float, tuple[int, ...]], a: int):
        b, n = belief
        w = [1.0 - b, b]
        if a in (LEFT, RIGHT):
            good, bad = self.env.reward_value, self.env.punish
            p_correct = w[0] if a == LEFT else w[1]
            prag = p_correct * good + (1 - p_correct) * bad
            terms = {"prag": prag, "state_ig": 0.0, "param_ig": self._labelled_ig(w, n)}
            return terms, belief, True
        (m0, s0), (m1, s1) = self.y_dist(a, 0), self.y_dist(a, 1)
        if self.s.ambiguity:
            state_ig = G.mixture_mi(w, [m0, m1], [s0, s1])
        else:
            state_ig = G.mixture_entropy(w, [m0, m1], [s0, s1])
        if a in self.learnable:
            n = tuple(k + (i == a) for i, k in enumerate(n))
        return {"prag": 0.0, "state_ig": state_ig, "param_ig": 0.0}, (b, n), False
