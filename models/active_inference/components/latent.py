"""潜在の分布の部品。

unimix_logits は DreamerV3（embodied/jax/outs.py の Categorical）と同じ。
softmax の確率に一様分布を unimix だけ混ぜ、その対数を返す。確率が unimix / クラス数 を
下回らないので、KL・エントロピー・BALD の対数が発散しない。
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def unimix_logits(logits: jnp.ndarray, unimix: float) -> jnp.ndarray:
    """(..., C) → (..., C)。unimix=0 のときはロジットをそのまま返す（DreamerV3 と同じ）。"""
    logits = logits.astype(jnp.float32)
    if not unimix:
        return logits
    probs = jax.nn.softmax(logits, -1)
    uniform = jnp.ones_like(probs) / probs.shape[-1]
    probs = (1.0 - unimix) * probs + unimix * uniform
    return jnp.log(probs)
