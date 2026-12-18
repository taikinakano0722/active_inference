"""方策モード（action_mode: policy）の actor-critic。DreamerV3 の imag_loss / repl_loss と同じ作り。

元: reference_codes/dreamerv3/dreamerv3/agent.py の imag_loss・repl_loss・lambda_return、
embodied/jax/utils.py の Normalize・SlowModel。違うのは「報酬」だけで、想像の各歩の
期待自由エネルギーの符号反転 r_{k+1} = -G_k を使う。これでパラメータの情報利得のように
先へ行くほど効く項も、critic を通してホライズンの外まで届く。

部品（どれも configs.yaml の actor_critic で外せる）:
- 想像の開始状態: 実系列の末尾 imag_last 個の事後状態（0 なら全時刻）。ac_grads で勾配を通すか
- 継続ヘッド con（continuation）: 想像の各歩の継続確率。割引と損失の重み Π con に使う。
  contdisc なら教師に割引 disc を掛けておき、想像では割引 1
- λ-return（lam）、slowtar（ブートストラップに slow critic を使う）
- return / value / advantage の正規化（retnorm / valnorm / advnorm。impl は none | meanstd | perc）
- actor: REINFORCE。sg(重み) × -(logπ(a) sg(正規化した優勢度) + actent H[π])
- critic: λ-return への回帰 ＋ slow critic の予測への正則化（slow_reg）。critic_head は normal | twohot
- slow critic（slow_critic）: critic の重みの指数移動平均（slow_rate を slow_every 回に 1 回）
- repval: 実データの上でも critic を学ぶ。ブートストラップは想像のリターン、割引は固定の disc
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from ..efe.core import EFESettings, imagine_step
from ..efe.terms import EFETerms

sg = jax.lax.stop_gradient
f32 = jnp.float32

NORM_IMPLS = ("none", "meanstd", "perc")
NORM_NAMES = ("retnorm", "valnorm", "advnorm")


# ---------------------------------------------------------------------------
# DreamerV3 の数値の部品
# ---------------------------------------------------------------------------


def lambda_return(last, term, rew, val, boot, disc, lam):
    """(B, T) → (B, T-1)。DreamerV3 の lambda_return と同じ。

    G_t = r_{t+1} + γ_t ((1 - λ_t) V_{t+1} + λ_t G_{t+1})
    term（本当の終了）なら γ_t = 0、last（系列の区切り）なら λ_t = 0 で boot を全額使う。
    disc はスカラーでも (B, T-1) でもよい。
    """
    rets = [boot[:, -1]]
    live = (1 - jnp.asarray(term, f32))[:, 1:] * disc
    cont = (1 - jnp.asarray(last, f32))[:, 1:] * lam
    interm = rew[:, 1:] + (1 - cont) * live * boot[:, 1:]
    for t in reversed(range(live.shape[1])):
        rets.append(interm[:, t] + live[:, t] * cont[:, t] * rets[-1])
    return jnp.stack(list(reversed(rets))[:-1], 1)


def norm_init() -> jnp.ndarray:
    """正規化の統計 [a, b, corr]。perc は a=lo, b=hi、meanstd は a=平均, b=二乗平均。corr は偏り補正。"""
    return jnp.zeros((3,), f32)


def norm_update(state: jnp.ndarray, x: jnp.ndarray, cfg: Any) -> jnp.ndarray:
    """embodied/jax/utils.py の Normalize.update と同じ。指数移動平均で統計を進める。"""
    if cfg.impl == "none":
        return state
    x = sg(jnp.asarray(x, f32))
    if cfg.impl == "meanstd":
        a, b = x.mean(), jnp.square(x).mean()
    elif cfg.impl == "perc":
        a, b = jnp.percentile(x, float(cfg.perclo)), jnp.percentile(x, float(cfg.perchi))
    else:
        raise ValueError(f"未知の正規化: {cfg.impl}")
    r = float(cfg.rate)
    corr = (1 - r) * state[2] + r * 1.0 if cfg.debias else state[2]
    return jnp.stack([(1 - r) * state[0] + r * a, (1 - r) * state[1] + r * b, corr])


def norm_stats(state: jnp.ndarray, cfg: Any) -> tuple[jnp.ndarray, jnp.ndarray]:
    """(offset, scale)。Normalize.stats と同じ。impl が none なら (0, 1)。"""
    if cfg.impl == "none":
        return jnp.float32(0.0), jnp.float32(1.0)
    corr = 1.0 / jnp.maximum(float(cfg.rate), state[2]) if cfg.debias else 1.0
    if cfg.impl == "meanstd":
        mean = state[0] * corr
        std = jnp.sqrt(jax.nn.relu(state[1] * corr - mean**2))
        return mean, jnp.maximum(float(cfg.limit), std)
    lo, hi = state[0] * corr, state[1] * corr
    return sg(lo), sg(jnp.maximum(float(cfg.limit), hi - lo))


def init_stats() -> dict[str, jnp.ndarray]:
    """Agent.ac_stats の初期値。3 つの正規化の統計と、slow critic の更新回数。"""
    return {**{n: norm_init() for n in NORM_NAMES}, "slow_count": jnp.zeros((), jnp.int32)}


def update_slow_critic(agent, config: Any):
    """slow critic を critic へ寄せる（SlowModel.update と同じ）。slow_every 回に 1 回だけ slow_rate で混ぜる。"""
    if agent.slow_critic is None:
        return agent
    ac = config.actor_critic
    count = agent.ac_stats["slow_count"]
    mix = jnp.where(count % int(ac.slow_every) == 0, float(ac.slow_rate), 0.0)
    new_slow = jax.tree.map(
        lambda s, c: mix * c + (1 - mix) * s if eqx.is_inexact_array(s) else s,
        agent.slow_critic,
        agent.critic,
    )
    agent = eqx.tree_at(lambda a: a.slow_critic, agent, new_slow)
    stats = {**agent.ac_stats, "slow_count": count + 1}
    return eqx.tree_at(lambda a: a.ac_stats, agent, stats)


# ---------------------------------------------------------------------------
# 想像
# ---------------------------------------------------------------------------


def imagine_with_policy(agent, start_states: dict, settings: EFESettings, horizon: int, key: jax.Array):
    """開始状態 (N, ...) から方策で horizon 歩想像する。重みの勾配は呼び出し側で止めておく。

    返り値:
      states: 各値 (N, H, ...)  s_1 … s_H（開始状態は含まない）
      actions: (N, H, A)  a_0 … a_{H-1}（勾配は止める）
      terms: EFETerms 各 (N, H)  G_k の各項（s_k から a_k で s_{k+1} に進んだ歩）
    """
    N = start_states["deter"].shape[0]
    keys = jax.random.split(key, N)

    def one(state, k):
        def step(carry, _):
            st, kk = carry
            kk, k_act, k_img = jax.random.split(kk, 3)
            dist = agent.policy(agent.rssm.feature(st))
            action = sg(dist.sample(seed=k_act))
            st2, terms = imagine_step(agent, st, action, settings, k_img)
            return (st2, kk), (st2, action, terms)

        _, (sts, acts, terms) = jax.lax.scan(step, (state, k), None, length=horizon)
        return sts, acts, terms

    return jax.vmap(one)(start_states, keys)


# ---------------------------------------------------------------------------
# 損失
# ---------------------------------------------------------------------------


def _bmap(f):
    return jax.vmap(jax.vmap(f))


def _critic_pred(head, feats):
    return _bmap(lambda f: head(f).mean())(feats)


def _critic_nll(head, feats, target):
    return -_bmap(lambda f, t: head(f).log_prob(t))(feats, target)


def actor_critic_loss(agent, agent_sg, start_states: dict, config: Any, stats: dict, key: jax.Array):
    """imag_loss。想像した軌道の上で actor と critic の損失を作る。

    agent: 勾配を取る本体（policy と critic）。agent_sg: 世界モデル側の勾配を止めたコピー（想像に使う）。
    start_states: 各値 (N, ...)。ac_grads が偽なら呼び出し側で勾配を止めておく。
    stats: 正規化の統計（Agent.ac_stats）。

    返り値: (losses {"policy": (N, H), "value": (N, H)}, outs {"ret": (N, H)}, metrics, 新しい stats)
    """
    ac = config.actor_critic
    settings = EFESettings.from_config(config)
    H = int(config.horizon)
    sts, acts, terms = imagine_with_policy(agent_sg, start_states, settings, H, key)
    # s_0 … s_H。想像した状態は常に勾配を止める（DreamerV3 の sg(imgfeat)）。
    states = jax.tree.map(lambda s0, rest: jnp.concatenate([s0[:, None], sg(rest)], 1), start_states, sts)
    feats = _bmap(agent.rssm.feature)(states)  # (N, H+1, F)
    g = sg(settings.g(terms))  # (N, H)
    N = g.shape[0]
    # rew[:, k] は s_k に着いたときの報酬。rew[:, 0] は使われない。
    rew = jnp.concatenate([jnp.zeros((N, 1), f32), -g], 1)  # (N, H+1)

    if agent_sg.con_head is not None:
        con = sg(_bmap(agent_sg.con_head.prob)(feats))
        disc = 1.0 if ac.contdisc else float(ac.disc)
    else:
        con = jnp.ones_like(rew)
        disc = float(ac.disc)
    # 損失の重み。先の歩ほど「そこまで続く」確率が掛かる。先頭の重みが con_0 になるよう disc で割る。
    weight = jnp.cumprod(disc * con, 1) / disc
    last = jnp.zeros_like(con)
    term = 1 - con

    voffset, vscale = norm_stats(stats["valnorm"], ac.valnorm)
    val = _critic_pred(agent.critic, sg(feats)) * vscale + voffset
    if agent.slow_critic is not None:
        slowpred = sg(_critic_pred(agent.slow_critic, sg(feats)))
    else:
        slowpred = sg(_critic_pred(agent.critic, sg(feats)))
    slowval = slowpred * vscale + voffset
    tarval = sg(slowval if (ac.slowtar and agent.slow_critic is not None) else val)
    ret = lambda_return(last, term, rew, tarval, tarval, disc, float(ac.lam))  # (N, H)

    new = dict(stats)
    new["retnorm"] = norm_update(stats["retnorm"], ret, ac.retnorm)
    _roffset, rscale = norm_stats(new["retnorm"], ac.retnorm)
    adv = (ret - tarval[:, :-1]) / rscale
    new["advnorm"] = norm_update(stats["advnorm"], adv, ac.advnorm)
    aoffset, ascale = norm_stats(new["advnorm"], ac.advnorm)
    adv_normed = (adv - aoffset) / ascale

    def logp_ent(f, a):
        dist = agent.policy(f)
        return dist.log_prob(a), dist.entropy()

    logpi, ent = _bmap(logp_ent)(feats[:, :-1], acts)  # (N, H)
    policy_loss = sg(weight[:, :-1]) * -(logpi * sg(adv_normed) + float(ac.actent) * ent)

    new["valnorm"] = norm_update(stats["valnorm"], ret, ac.valnorm)
    voffset2, vscale2 = norm_stats(new["valnorm"], ac.valnorm)
    tar_normed = sg((ret - voffset2) / vscale2)
    value_loss = _critic_nll(agent.critic, sg(feats[:, :-1]), tar_normed)
    if agent.slow_critic is not None and float(ac.slow_reg):
        value_loss = value_loss + float(ac.slow_reg) * _critic_nll(agent.critic, sg(feats[:, :-1]), slowpred[:, :-1])
    value_loss = sg(weight[:, :-1]) * value_loss

    metrics = {
        "ac/adv": adv.mean(),
        "ac/adv_std": adv.std(),
        "ac/adv_mag": jnp.abs(adv).mean(),
        "ac/rew": rew[:, 1:].mean(),
        "ac/con": con.mean(),
        "ac/ret": ret.mean(),
        "ac/retscale": rscale,
        "ac/val": val.mean(),
        "ac/slowval": slowval.mean(),
        "ac/weight": weight.mean(),
        "ac/entropy": ent.mean(),
        "policy/efe": g.sum(-1).mean(),
        "efe/prag": terms.prag.mean(),
        "efe/state_ig": terms.state_ig.mean(),
        "efe/param_ig": terms.param_ig.mean(),
    }
    return {"policy": policy_loss, "value": value_loss}, {"ret": ret}, metrics, new


def replay_value_loss(agent, feats, last, term, rew, boot, config: Any, stats: dict):
    """repl_loss。実データの上で critic だけを学ぶ。

    feats: (B, K, F)  実系列の末尾 K 個の事後状態の特徴（repval_grad が偽なら呼び出し側で勾配を止める）
    last, term: (B, K)  is_last と is_terminal
    rew: (B, K)  その観測に着いたときの「報酬」 -G（replay_rewards が作る）
    boot: (B, K)  その状態から始めた想像のリターン（imag の ret[:, 0]）
    返り値: (損失 (B, K-1), metrics, 新しい stats)
    """
    ac = config.actor_critic
    voffset, vscale = norm_stats(stats["valnorm"], ac.valnorm)
    val = _critic_pred(agent.critic, feats) * vscale + voffset
    if agent.slow_critic is not None:
        slowpred = sg(_critic_pred(agent.slow_critic, feats))
    else:
        slowpred = sg(_critic_pred(agent.critic, feats))
    slowval = slowpred * vscale + voffset
    tarval = sg(slowval if (ac.slowtar and agent.slow_critic is not None) else val)
    weight = 1.0 - jnp.asarray(last, f32)
    ret = lambda_return(last, term, rew, tarval, sg(boot), float(ac.disc), float(ac.lam))  # (B, K-1)

    new = dict(stats)
    new["valnorm"] = norm_update(stats["valnorm"], ret, ac.valnorm)
    voffset2, vscale2 = norm_stats(new["valnorm"], ac.valnorm)
    tar_normed = sg((ret - voffset2) / vscale2)
    loss = _critic_nll(agent.critic, feats[:, :-1], tar_normed)
    if agent.slow_critic is not None and float(ac.slow_reg):
        loss = loss + float(ac.slow_reg) * _critic_nll(agent.critic, feats[:, :-1], slowpred[:, :-1])
    loss = weight[:, :-1] * loss
    metrics = {"repval/ret": ret.mean(), "repval/rew": rew[:, 1:].mean(), "repval/val": val.mean()}
    return loss, metrics, new


def replay_rewards(agent_sg, prev_states: dict, actions, real_rew, reset, config: Any, key: jax.Array):
    """実データの各観測に着いたときの「報酬」 -G。repval の教師に使う。

    時刻 t の値は、直前の事後状態 s_{t-1} から実際の行動 a_{t-1}（act[t]）で進んだ 1 歩の EFE の符号反転。
    情報利得の項は想像と同じ推定量で、その遷移の期待値として計算する。
    repval_reward が real なら実用項に実際の報酬 rew[t] を使う（DreamerV3 は実報酬）。model なら報酬ヘッドの予測。
    reset の時刻（直前の状態が無い）は 0。

    prev_states: 各値 (B, K, ...)  s_{t-1}。actions: (B, K, A)。real_rew, reset: (B, K)
    """
    settings = EFESettings.from_config(config)
    B, K = real_rew.shape
    keys = jax.random.split(key, B * K).reshape((B, K) + key.shape)

    def one(st, a, k):
        _, terms = imagine_step(agent_sg, st, a, settings, k)
        return terms

    terms = _bmap(one)(sg(prev_states), sg(actions), keys)
    if config.actor_critic.repval_reward == "real":
        terms = EFETerms(jnp.asarray(real_rew, f32), terms.state_ig, terms.param_ig)
    g = settings.g(terms)
    return sg(jnp.where(reset, 0.0, -g))


__all__ = [
    "NORM_IMPLS",
    "actor_critic_loss",
    "imagine_with_policy",
    "init_stats",
    "lambda_return",
    "norm_init",
    "norm_stats",
    "norm_update",
    "replay_rewards",
    "replay_value_loss",
    "update_slow_critic",
]
