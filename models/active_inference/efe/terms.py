"""EFE の項と、その重み付きの和。

    G(π) = -[ w_prag · E[log p̃(o)] + w_state · I(z'; o') + w_param · I(θ; z') ]

EFETerms の 3 つはどれも「大きいほど良い」向きの量で、単位は nats（実用項は報酬を
選好の対数尤度とみなした値）。G は小さいほど良い。項ごとに記録できるよう、和は最後に取る。
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class EFETerms(NamedTuple):
    prag: jnp.ndarray       # 実用項 E[log p̃(o)]。今は予測報酬の平均
    state_ig: jnp.ndarray   # 状態の情報利得
    param_ig: jnp.ndarray   # パラメータ（遷移 B）の情報利得


def combine(terms: EFETerms, w_prag: float, w_state: float, w_param: float) -> jnp.ndarray:
    """項から G を作る。小さいほど良い。"""
    return -(w_prag * terms.prag + w_state * terms.state_ig + w_param * terms.param_ig)


def zeros_like(x: jnp.ndarray) -> EFETerms:
    z = jnp.zeros_like(x)
    return EFETerms(z, z, z)


def tree_sum(terms: EFETerms, axis: int = -1) -> EFETerms:
    return jax.tree.map(lambda v: jnp.sum(v, axis=axis), terms)
