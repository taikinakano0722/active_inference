"""計器の外からパラメータの情報利得の材料を渡す「源」（efe.param_ig が oracle_count か laplace）。

train.py は次の 4 つを呼ぶ。どの源も同じ形で、要らないものは何もしない。
  on_step(tran)                         Driver のコールバック（ランダム収集の歩も含め毎歩）
  observe(agent, prev_state, prev_action, reward)
                                        方策が obs_t を見る直前（エピソードの先頭以外）。遷移
                                        (s_{t−1}, a_{t−1}) → r_t を 1 件足す
  refit(agent, buffer, key)             チャンクを入れて世界モデルを更新したあと
  aux(agent)                            方策が行動を選ぶたびに step_latent_and_action へ渡す値（JAX 配列の辞書）

- OracleParamTable（analytic/param_table.py）: on_step で腕の回数を数え、aux は {"table": (A,)}。
- CombinedParamSource: 上の 2 つを束ねる（oracle_count ＋ prag_source=laplace）。
- LaplaceParamSource: 報酬のベイズ線形回帰（components/laplace.py の BayesLinear）。
    refit でリプレイ全体から特徴 φ を作り直す（世界モデルと LaplaceHead の更新で特徴が変わるため）。
    observe で 1 件ずつ足す（oracle と同じく 1 歩ごとに縮む。s² と σ² は次の refit まで固定）。
    aux は {"cov", "mean", "noise"}。
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..components.laplace import BayesLinear, laplace_features
from ..spaces import action_dim
from .core import ensemble_input

# refit で 1 回の JIT に入れる区間の数。形を固定して再コンパイルを避ける。
_WINDOW_BATCH = 64


def make_param_source(env: Any, config: Any):
    """要る源を作る。どれも要らなければ None。

    efe.param_ig=oracle_count → OracleParamTable、param_ig=laplace か prag_source=laplace → LaplaceParamSource。
    両方要るとき（oracle_count ＋ prag_source=laplace）は CombinedParamSource で束ねる。
    """
    sources = []
    if config.efe.param_ig == "oracle_count":
        from ..analytic.param_table import OracleParamTable

        sources.append(OracleParamTable(env, config))
    if config.efe.param_ig == "laplace" or config.efe.prag_source == "laplace":
        sources.append(LaplaceParamSource(config))
    if not sources:
        return None
    return sources[0] if len(sources) == 1 else CombinedParamSource(sources)


class CombinedParamSource:
    """複数の源を束ねる。各メソッドを全部に回し、aux と stats は辞書をまとめる（キーは重ならない）。"""

    def __init__(self, sources):
        self.sources = list(sources)

    def on_step(self, tran: dict[str, Any]) -> None:
        for s in self.sources:
            s.on_step(tran)

    def observe(self, agent, prev_state: dict, prev_action: jnp.ndarray, reward: float) -> None:
        for s in self.sources:
            s.observe(agent, prev_state, prev_action, reward)

    def refit(self, agent, buffer, key: jax.Array) -> None:
        for s in self.sources:
            s.refit(agent, buffer, key)

    def aux(self, agent) -> dict:
        out: dict = {}
        for s in self.sources:
            out.update(s.aux(agent))
        return out

    def stats(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for s in self.sources:
            out.update(s.stats())
        return out


def _inputs(agent, config) -> str:
    head = getattr(agent, "laplace_head", None)
    return head.inputs if head is not None else str(config.laplace.inputs)


@eqx.filter_jit
def _step_phi(agent, state: dict, action: jnp.ndarray, inputs: str) -> jnp.ndarray:
    return laplace_features(agent.laplace_head, ensemble_input(agent.rssm, state, action, inputs))


@eqx.filter_jit
def _window_phi(agent, obs: dict, act: dict, reset: jnp.ndarray, key: jax.Array, inputs: str) -> jnp.ndarray:
    """(W, L) の区間 → 遷移 (s_{t−1}, act[t]) の特徴 (W, L−1, F)。学習（_aux_losses）と同じ並び。"""
    from ..agent import _actions_to_array, _batch_encode

    embeds = _batch_encode(agent.encoder, obs)
    actions = _actions_to_array(act, agent.act_space)
    w = actions.shape[0]
    init = jax.tree.map(lambda x: jnp.broadcast_to(x, (w,) + x.shape), agent.rssm.initial())
    keys = jax.random.split(key, w)
    _, outs = jax.vmap(agent.rssm.observe)(init, actions, embeds, reset, keys)
    prev = {"deter": outs["deter"][:, :-1], "stoch": outs["stoch"][:, :-1]}
    x = jax.vmap(jax.vmap(lambda st, a: ensemble_input(agent.rssm, st, a, inputs)))(prev, actions[:, 1:])
    return jax.vmap(jax.vmap(lambda xi: laplace_features(agent.laplace_head, xi)))(x)


def replay_features(agent, buffer, config, key: jax.Array) -> tuple[np.ndarray, np.ndarray]:
    """リプレイの全遷移の (φ (N, F), r (N,))。reset の時刻（前の状態が無い）と詰め物は除く。"""
    from ..replay_buffer import StreamReplayBuffer

    if not isinstance(buffer, StreamReplayBuffer):
        raise ValueError("efe.param_ig=laplace は replay_mode=stream のときだけ使えます。")
    win = buffer.windows(int(config.seq_len))
    n_win = win["rew"].shape[0]
    inputs = _inputs(agent, config)
    phis, rews = [], []
    for i, lo in enumerate(range(0, n_win, _WINDOW_BATCH)):
        sel = np.minimum(np.arange(lo, lo + _WINDOW_BATCH), n_win - 1)
        real = np.arange(lo, lo + _WINDOW_BATCH) < n_win
        obs = {k: jnp.asarray(v[sel]) for k, v in win["obs"].items()}
        act = {k: jnp.asarray(v[sel]) for k, v in win["act"].items()}
        reset = jnp.asarray(win["reset"][sel])
        phi = np.asarray(_window_phi(agent, obs, act, reset, jax.random.fold_in(key, i), inputs))
        valid = (~win["reset"][sel][:, 1:]) & win["mask"][sel][:, 1:] & real[:, None]
        phis.append(phi[valid])
        rews.append(win["rew"][sel][:, 1:][valid])
    return np.concatenate(phis), np.concatenate(rews)


class LaplaceParamSource:
    """報酬のベイズ線形回帰の事後を持ち、方策へ渡す（efe.param_ig=laplace）。"""

    def __init__(self, config: Any):
        self.config = config
        lap = config.laplace
        self.prior_var = float(lap.prior_var)
        self.noise = float(lap.noise)
        self.post: BayesLinear | None = None
        self.n_refit = 0
        # laplace.refit_every: 前回の refit からリプレイがこの歩数以上増えたときだけ作り直す（0 なら毎回）。
        self.refit_every = int(getattr(lap, "refit_every", 0))
        self._last_len = 0

    def _ensure(self, agent) -> BayesLinear:
        if self.post is None:
            rssm = agent.rssm
            zero_a = jnp.zeros((action_dim(agent.act_space),), jnp.float32)
            dim = int(_step_phi(agent, rssm.initial(), zero_a, _inputs(agent, self.config)).shape[-1])
            self.post = BayesLinear(dim, self.prior_var, self.noise)
        return self.post

    def on_step(self, tran: dict[str, Any]) -> None:
        return None

    def observe(self, agent, prev_state: dict, prev_action: jnp.ndarray, reward: float) -> None:
        post = self._ensure(agent)
        phi = _step_phi(agent, prev_state, prev_action, _inputs(agent, self.config))
        post.add(np.asarray(phi), float(reward))

    def refit(self, agent, buffer, key: jax.Array) -> None:
        if len(buffer) < 2:
            return
        if self.refit_every > 0 and self.n_refit > 0 and len(buffer) - self._last_len < self.refit_every:
            return
        self._last_len = len(buffer)
        post = self._ensure(agent)
        phi, r = replay_features(agent, buffer, self.config, key)
        post.refit(phi, r)
        self.n_refit += 1

    def aux(self, agent) -> dict:
        return self._ensure(agent).arrays()

    def stats(self) -> dict[str, float]:
        """記録用（laplace/*）。"""
        if self.post is None:
            return {}
        return {"laplace/noise": float(self.post.sigma2), "laplace/s2": float(self.post.s2), "laplace/n": float(self.post.n)}
