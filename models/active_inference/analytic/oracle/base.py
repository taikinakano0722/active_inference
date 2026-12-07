"""oracle の共通部分。設定の読み方、行動列の評価と softmax、Driver への組み込み。

oracle は環境の生成モデルを（学習するもの以外は）正しく知っているベイズエージェント。
深層モデルの候補型と同じく、行動列を全列挙し、各歩の項の和 G で比べる（sophisticated ではない。
将来の観測による信念の更新は、計画の中では考えない）。行動は softmax(−γ G) から引く。

各項は「大きいほど良い」向きで、単位は nats（実用項は報酬 = 選好の対数）。
    G = −Σ_τ [ w_prag · prag_τ + w_state · state_ig_τ + w_param · param_ig_τ ]

Driver への組み込み
    policy(carry, obs)  信念を obs で更新してから計画する（is_last 以外の観測）
    on_step(tran)       is_last の観測で信念を更新し、エピソードの学習をする。
                        Driver は is_last で方策を呼ばないので、このコールバックが要る。
                        log/*（環境の正解）は読まない。
shadow（run.shadow_oracle）では、モデルの軌道を on_step だけで見て、モデルが選んだ行動の
項を oracle/*_first として tran に書き足す（後ろのコールバックが記録する）。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np

from active_inference.efe.names import resolve_state_ig

TERMS = ("prag", "state_ig", "param_ig")


@dataclass(frozen=True)
class OracleSettings:
    w_prag: float
    w_state: float
    w_param: float
    ambiguity: bool
    gamma: float
    horizon: int
    learn: bool
    state_ig: str
    prior_var: float
    forget: float

    @classmethod
    def from_config(cls, config: Any) -> "OracleSettings":
        kind = resolve_state_ig(config.efe_mode)
        o = config.oracle
        return cls(
            w_prag=float(config.pragmatic_weight),
            w_state=0.0 if kind == "none" else float(config.epistemic_weight),
            w_param=0.0 if config.efe.param_ig == "none" else float(config.efe.param_weight),
            # 事前エントロピー（entropy）は、曖昧さ（観測のノイズ）を引いていない量。
            ambiguity=kind != "prior_entropy",
            gamma=float(o.gamma),
            horizon=int(o.horizon) if int(o.horizon) > 0 else int(config.horizon),
            learn=bool(o.learn),
            state_ig=str(o.state_ig),
            prior_var=float(o.prior_var),
            forget=float(o.forget),
        )

    def g(self, terms: dict[str, float]) -> float:
        return -(self.w_prag * terms["prag"] + self.w_state * terms["state_ig"] + self.w_param * terms["param_ig"])


def one_hot(i: int, n: int) -> np.ndarray:
    a = np.zeros(n, np.float32)
    a[int(i)] = 1.0
    return a


def action_index(action: Any) -> int:
    a = np.asarray(action)
    return int(a) if a.ndim == 0 else int(np.argmax(a.reshape(-1)))


class Oracle:
    """派生クラスが書くもの:
      n_actions
      reset_belief()                     エピソードの最初に呼ぶ（学習したパラメータは残す）
      observe(obs, prev_action)          観測で信念を更新する（prev_action は直前の行動の番号か None）
      end_episode(tran)                  is_last の観測を見たあと（エピソードをまたぐ学習）
      step_terms(belief, action) -> (terms, next_belief, done)
                                         計画の 1 歩。belief は計画用の要約（派生クラスが決める）
      plan_belief()                      今の信念から計画用の要約を作る
    """

    n_actions: int
    # エピソードの歩数の上限（生成モデルの一部として oracle も知っている）。None なら無制限。
    # 計画の長さを残りの歩数で切る。切らないと、T 迷路で「あと 1 回見てから腕へ」を毎歩選び続け、
    # 腕に入る前に打ち切られる（先延ばし）。
    episode_limit: int | None = None

    def __init__(self, settings: OracleSettings, seed: int = 0):
        self.s = settings
        self.rng = np.random.default_rng(seed)
        self._prev_action: int | None = None
        self._t = 0  # このエピソードで進んだ歩数

    # --- 派生クラスが書く ---

    def reset_belief(self) -> None:
        raise NotImplementedError

    def observe(self, obs: dict[str, Any], prev_action: int | None) -> None:
        raise NotImplementedError

    def end_episode(self, tran: dict[str, Any]) -> None:
        pass

    def plan_belief(self) -> Any:
        raise NotImplementedError

    def step_terms(self, belief: Any, action: int) -> tuple[dict[str, float], Any, bool]:
        raise NotImplementedError

    # --- 計画 ---

    def sequence_terms(self, seq: tuple[int, ...]) -> tuple[dict[str, float], dict[str, float]]:
        """行動列の (各項の和, 先頭 1 歩の項)。

        エピソードが終わる歩のあとは「吸収状態に留まる」とみなし、終わった歩の実用項を残りの歩にも
        足す（pymdp の T 迷路と同じ。情報利得は 0）。こうしないと、正しい腕へ今すぐ入る列と、
        寄り道してから入る列の G が等しくなり、文脈が分かったあとに意味のない寄り道をする。
        """
        belief = self.plan_belief()
        total = dict.fromkeys(TERMS, 0.0)
        first = None
        for i, a in enumerate(seq):
            terms, belief, done = self.step_terms(belief, a)
            if first is None:
                first = terms
            for k in TERMS:
                total[k] += terms[k]
            if done:
                total["prag"] += terms["prag"] * (len(seq) - 1 - i)
                break
        assert first is not None
        return total, first

    def plan(self) -> tuple[int, dict[str, float]]:
        """全列挙して softmax(−γ G) から先頭の行動を引く。(行動の番号, 記録用の outs)。"""
        horizon = self.s.horizon
        if self.episode_limit is not None:
            horizon = max(1, min(horizon, self.episode_limit - self._t))
        seqs = list(itertools.product(range(self.n_actions), repeat=horizon))
        results = [self.sequence_terms(s) for s in seqs]
        g = np.array([self.s.g(t) for t, _ in results])
        logits = -self.s.gamma * (g - g.min())
        p = np.exp(logits - logits.max())
        p /= p.sum()
        i = int(self.rng.choice(len(seqs), p=p))
        total, first = results[i]
        outs = {f"oracle/{k}": np.float32(v) for k, v in total.items()}
        outs.update({f"oracle/{k}_first": np.float32(v) for k, v in first.items()})
        outs["oracle/g"] = np.float32(g[i])
        outs["oracle/g_first"] = np.float32(self.s.g(first))
        outs["oracle/p_action"] = np.float32(sum(p[j] for j, s in enumerate(seqs) if s[0] == seqs[i][0]))
        return seqs[i][0], outs

    # --- Driver への組み込み ---

    def _see(self, obs: dict[str, Any]) -> None:
        if obs["is_first"]:
            self.reset_belief()
            self._prev_action = None
            self._t = 0
        else:
            self._t += 1
        self.observe(obs, self._prev_action)

    def policy(self, carry: Any, obs: dict[str, Any]):
        self._see(obs)
        a, outs = self.plan()
        self._prev_action = a
        return carry, {"action": one_hot(a, self.n_actions)}, outs

    def on_step(self, tran: dict[str, Any]) -> None:
        """oracle が行動するとき。is_last の観測だけを見る（ほかは policy で見ている）。"""
        if tran["is_last"]:
            self._see(_agent_part(tran))
            self.end_episode(tran)

    def shadow_step(self, tran: dict[str, Any]) -> None:
        """モデルが行動するとき。すべての観測を見て、モデルが選んだ行動の項を tran に書き足す。"""
        self._see(_agent_part(tran))
        if tran["is_last"]:
            self.end_episode(tran)
            return
        a = action_index(tran["action"])
        terms, _, _ = self.step_terms(self.plan_belief(), a)
        for k, v in terms.items():
            tran[f"oracle/{k}_first"] = np.float32(v)
        tran["oracle/g_first"] = np.float32(self.s.g(terms))
        self._prev_action = a


def _agent_part(tran: dict[str, Any]) -> dict[str, Any]:
    """tran から、エージェントが見てよいもの（log/* と outs を除く）を取り出す。"""
    return {k: v for k, v in tran.items() if not k.startswith(("log/", "efe/", "oracle/"))}
