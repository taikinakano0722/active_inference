"""actor_critic: 想像の中で λ-return を作り、方策（actor）と価値（critic）を学ぶ。

DreamerV3（dreamerv3/agent.py の imag_loss）の考え方を移したもの。報酬の代わりに
各時刻の EFE の符号反転 r_{t+1} = -G_t を使う。こうすると、パラメータの情報利得のように
「先へ行くほど効く」項も、critic を通してホライズンの外まで届く（方針.md 3 章 2）。

- lambda_return: DreamerV3 と同じ（golden テストで照合する）
- return 正規化: リターンの 5% と 95% の分位点を指数移動平均で追い、その差（下限 retnorm_limit）で割る
- actor: REINFORCE。logπ(a) × sg(正規化したアドバンテージ) ＋ エントロピー
- critic: λ-return を教師にした回帰（normal か twohot）と、slow critic への正則化
- slow critic: critic の重みの指数移動平均（毎更新 slow_rate だけ寄せる）
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp

from ..efe.core import EFESettings, imagine_step
from ..efe.terms import EFETerms


def lambda_return(last, term, rew, val, boot, disc, lam):
    """(B, T) → (B, T-1)。DreamerV3 の lambda_return と同じ。

    G_t = r_{t+1} + γ_t ((1 - λ_t) V_{t+1} + λ_t G_{t+1})
    term（本当の終了）なら γ_t = 0、last（系列の区切り）なら λ_t = 0 で boot を全額使う。
    """
    f32 = jnp.float32
    rets = [boot[:, -1]]
    live = (1 - jnp.asarray(term, f32))[:, 1:] * disc
    cont = (1 - jnp.asarray(last, f32))[:, 1:] * lam
    interm = rew[:, 1:] + (1 - cont) * live * boot[:, 1:]
    for t in reversed(range(live.shape[1])):
        rets.append(interm[:, t] + live[:, t] * cont[:, t] * rets[-1])
    return jnp.stack(list(reversed(rets))[:-1], 1)


def retnorm_update(stats: jnp.ndarray, ret: jnp.ndarray, rate: float) -> jnp.ndarray:
    """stats = [lo, hi]。リターンの 5% / 95% 分位点の指数移動平均。"""
    x = jax.lax.stop_gradient(ret.astype(jnp.float32))
    lo = jnp.percentile(x, 5.0)
    hi = jnp.percentile(x, 95.0)
    return (1 - rate) * stats + rate * jnp.stack([lo, hi])


def retnorm_scale(stats: jnp.ndarray, limit: float) -> jnp.ndarray:
    return jnp.maximum(limit, stats[1] - stats[0])


def imagine_with_policy(agent, start_states: dict, settings: EFESettings, horizon: int, key: jax.Array):
    """開始状態 (B, ...) から方策で horizon 歩想像する。

    返り値:
      states: 各値 (B, H+1, ...)  s_0 … s_H
      actions: (B, H, A)、logp と ent: (B, H)、terms: EFETerms 各 (B, H)
    """
    B = start_states["deter"].shape[0]
    keys = jax.random.split(key, B)

    def one(state, k):
        def step(carry, _):
            st, kk = carry
            kk, k_act, k_img = jax.random.split(kk, 3)
            dist = agent.policy(agent.rssm.feature(st))
            action = jax.lax.stop_gradient(dist.sample(seed=k_act))
            logp = dist.log_prob(action)
            ent = dist.entropy()
            st2, terms = imagine_step(agent, st, action, settings, k_img)
            return (st2, kk), (st, action, logp, ent, terms)

        (last, _), (sts, acts, logps, ents, terms) = jax.lax.scan(
            step, (state, k), None, length=horizon
        )
        states = jax.tree.map(lambda seq, x: jnp.concatenate([seq, x[None]], 0), sts, last)
        return states, acts, logps, ents, terms

    return jax.vmap(one)(start_states, keys)


def actor_critic_loss(agent, start_states: dict, config: Any, key: jax.Array):
    """方策と critic の損失。world model の勾配は呼び出し側で止めておく。

    返り値: (損失, (metrics, 新しい retnorm の統計))
    """
    ac = config.actor_critic
    settings = EFESettings.from_config(config)
    states, _acts, logps, ents, terms = imagine_with_policy(
        agent, start_states, settings, int(config.horizon), key
    )
    g = jax.lax.stop_gradient(settings.g(terms))  # (B, H)
    B, H = g.shape
    # rew[:, t] は s_t に着いたときの報酬。rew[:, 0] は使われない。
    rew = jnp.concatenate([jnp.zeros((B, 1)), -g], axis=1)  # (B, H+1)

    feats = jax.vmap(jax.vmap(agent.rssm.feature))(jax.lax.stop_gradient(states))  # (B, H+1, F)
    bmap = lambda f: jax.vmap(jax.vmap(f))  # noqa: E731
    val = bmap(lambda f: agent.critic(f).mean())(feats)  # (B, H+1)
    slowval = jax.lax.stop_gradient(bmap(lambda f: agent.slow_critic(f).mean())(feats))
    tarval = jax.lax.stop_gradient(val)
    zeros = jnp.zeros_like(rew)
    ret = lambda_return(zeros, zeros, rew, tarval, tarval, float(ac.disc), float(ac.lam))  # (B, H)

    new_stats = retnorm_update(agent.retnorm, ret, float(ac.retnorm_rate))
    scale = retnorm_scale(new_stats, float(ac.retnorm_limit))
    adv = jax.lax.stop_gradient((ret - tarval[:, :-1]) / scale)

    actor_loss = -(logps * adv).mean() - float(ac.actent) * ents.mean()
    # critic は s_0 … s_{H-1} で λ-return と slow critic の予測に寄せる。
    target = jax.lax.stop_gradient(jnp.concatenate([ret, tarval[:, -1:]], 1))
    critic_nll = -bmap(lambda f, t: agent.critic(f).log_prob(t))(feats, target)[:, :-1]
    critic_reg = -bmap(lambda f, t: agent.critic(f).log_prob(t))(feats, slowval)[:, :-1]
    critic_loss = (critic_nll + float(ac.slow_reg) * critic_reg).mean()
    loss = actor_loss + critic_loss
    metrics = {
        "policy/loss": loss,
        "policy/actor": actor_loss,
        "policy/critic": critic_loss,
        "policy/efe": g.sum(-1).mean(),
        "policy/ret": ret.mean(),
        "policy/retscale": scale,
        "policy/entropy": ents.mean(),
        "efe/prag": terms.prag.mean(),
        "efe/state_ig": terms.state_ig.mean(),
        "efe/param_ig": terms.param_ig.mean(),
    }
    return loss, (metrics, new_stats)


def update_slow_critic(agent, rate: float):
    """slow critic を critic へ rate だけ寄せ、新しい agent を返す。"""
    new_slow = jax.tree.map(
        lambda s, c: (1 - rate) * s + rate * c if eqx.is_inexact_array(s) else s,
        agent.slow_critic,
        agent.critic,
    )
    return eqx.tree_at(lambda a: a.slow_critic, agent, new_slow)


__all__ = [
    "EFETerms",
    "actor_critic_loss",
    "imagine_with_policy",
    "lambda_return",
    "retnorm_scale",
    "retnorm_update",
    "update_slow_critic",
]
