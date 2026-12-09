"""候補型の行動選択。行動列を作り、想像した EFE の和から列を選んで、その先頭を返す。

planner.select:
  argmin     EFE の和が最小の列（既定。今までの挙動）
  softmax    softmax(−γ G) から列を 1 本引き、その先頭を返す（γ = planner.gamma。oracle と同じ形）。
             CEM では最後の周回の候補（先頭は全周回の最良）から引く

planner.kind:
  candidate  離散で全列の数が candidate_count 以下なら全列挙、それ以外は一様ランダム（今までの挙動）
  cem        交差エントロピー法。cem_iters 回、上位 cem_elites 本に分布を寄せて引き直す
             （連続はガウス、離散は時刻ごとのカテゴリ分布）
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from ..efe.core import EFESettings, evaluate_sequences_terms
from ..spaces import Space, action_dim, agent_act_space


def sample_action_sequences(
    act_space: dict[str, Space],
    horizon: int,
    n_candidates: int,
    key: jax.Array,
) -> jnp.ndarray:
    """候補行動列を作る。返り値は (N, T, action_dim)。離散で全列の数が n_candidates 以下なら全列挙。"""
    act_space = agent_act_space(act_space)
    if len(act_space) != 1:
        raise NotImplementedError("行動キーは1つのみ対応です。")
    space = next(iter(act_space.values()))
    dim = action_dim(act_space)

    if space.discrete:
        assert space.n is not None
        n = int(space.n)
        total = n**horizon
        if total <= n_candidates:
            # 全列挙。最後の時刻が一番速く変わる。JIT の中でも同じ列になる。
            idx = jnp.arange(total)
            digits = []
            for t in range(horizon):
                power = n ** (horizon - 1 - t)
                digits.append((idx // power) % n)
            indices = jnp.stack(digits, axis=1)
            return jax.nn.one_hot(indices, n, dtype=jnp.float32)
        idx = jax.random.randint(key, (n_candidates, horizon), 0, n)
        return jax.nn.one_hot(idx, n, dtype=jnp.float32)

    low, high = _bounds(space)
    return jax.random.uniform(
        key, (n_candidates, horizon, dim), minval=low, maxval=high, dtype=jnp.float32
    )


def _bounds(space: Space) -> tuple[float, float]:
    low = -1.0 if space.low is None else float(space.low)
    high = 1.0 if space.high is None else float(space.high)
    return low, high


def _score(parts, state, seqs, settings, key):
    terms = evaluate_sequences_terms(parts, state, seqs, settings, key)
    g = jnp.sum(settings.g(terms), axis=-1)  # (N,)
    return g, terms


def _plan_candidate(parts, state, act_space, config, key):
    k_samp, k_eval = jax.random.split(key)
    seqs = sample_action_sequences(act_space, config.horizon, config.candidate_count, k_samp)
    g, terms = _score(parts, state, seqs, EFESettings.from_config(config), k_eval)
    return seqs, g, terms


def _plan_cem(parts, state, act_space, config, key):
    space = next(iter(act_space.values()))
    settings = EFESettings.from_config(config)
    horizon, n = int(config.horizon), int(config.candidate_count)
    iters = int(config.planner.cem_iters)
    elites = min(int(config.planner.cem_elites), n)
    smooth = float(config.planner.cem_smooth)
    dim = action_dim(act_space)

    if space.discrete:
        probs = jnp.full((horizon, dim), 1.0 / dim)

        def sample(params, k):
            idx = jax.random.categorical(k, jnp.log(params), axis=-1, shape=(n, horizon))
            return jax.nn.one_hot(idx, dim, dtype=jnp.float32)

        def refit(params, elite_seqs):
            freq = elite_seqs.mean(0)
            return (1.0 - smooth) * freq + smooth * params

        params = probs
    else:
        low, high = _bounds(space)
        mean = jnp.full((horizon, dim), 0.5 * (low + high))
        std = jnp.full((horizon, dim), 0.5 * (high - low))

        def sample(params, k):
            m, s = params
            x = m + s * jax.random.normal(k, (n, horizon, dim))
            return jnp.clip(x, low, high)

        def refit(params, elite_seqs):
            return (elite_seqs.mean(0), elite_seqs.std(0) + 1e-3)

        params = (mean, std)

    best_seq = jnp.zeros((horizon, dim))
    best_g = jnp.inf
    best_terms = None
    last = None
    for i in range(iters):
        key, k_s, k_e = jax.random.split(key, 3)
        seqs = sample(params, k_s)
        g, terms = _score(parts, state, seqs, settings, k_e)
        order = jnp.argsort(g)
        params = refit(params, seqs[order[:elites]])
        i_best = order[0]
        better = g[i_best] < best_g
        best_seq = jnp.where(better, seqs[i_best], best_seq)
        best_g = jnp.where(better, g[i_best], best_g)
        row = jax.tree.map(lambda v: v[i_best], terms)
        best_terms = row if best_terms is None else jax.tree.map(
            lambda new, old: jnp.where(better, new, old), row, best_terms
        )
        last = (seqs, g, terms)
    seqs, g, terms = last
    # 全周回での最良の列を先頭に置いて返す（呼び出し側は argmin を取る）
    seqs = seqs.at[0].set(best_seq)
    g = g.at[0].set(best_g)
    terms = jax.tree.map(lambda v, b: v.at[0].set(b), terms, best_terms)
    return seqs, g, terms


def select_sequence(g: jnp.ndarray, config: Any, key: jax.Array):
    """候補の EFE の和 g (N,) から列の番号を選ぶ。(番号, その列の確率)。

    argmin は key を使わない（今までと同じ結果）。softmax は key から fold_in した乱数で引く。
    """
    planner = getattr(config, "planner", None)
    if getattr(planner, "select", "argmin") == "softmax":
        logits = -float(planner.gamma) * (g - jnp.min(g))
        i = jax.random.categorical(jax.random.fold_in(key, 0x5E1EC7), logits)
        return i, jax.nn.softmax(logits)[i]
    return jnp.argmin(g), jnp.float32(1.0)


class CandidatePlanner:
    """候補モード。行動列を作り、EFE 最小の列の先頭を返す。"""

    def plan(self, parts, state, act_space: dict[str, Space], config: Any, key: jax.Array):
        kind = getattr(getattr(config, "planner", None), "kind", "candidate")
        if kind == "cem":
            seqs, g, terms = _plan_cem(parts, state, act_space, config, key)
        else:
            seqs, g, terms = _plan_candidate(parts, state, act_space, config, key)
        best, p = select_sequence(g, config, key)
        return seqs[best][0].astype(jnp.float32), {
            "best_efe": g[best],
            "mean_efe": jnp.mean(g),
            "n_candidates": seqs.shape[0],
            "best_terms": {k: jnp.sum(v[best]) for k, v in terms._asdict().items()},
            # 実行する先頭 1 歩の項。記録用（efe/*_first）。
            "first_terms": {k: v[best][0] for k, v in terms._asdict().items()},
            # 選んだ列の確率（argmin なら 1）
            "p_select": p,
        }
