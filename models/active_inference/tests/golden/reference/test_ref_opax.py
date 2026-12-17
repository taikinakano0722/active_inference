"""OPAX（Sukhija et al. 2023）の探索報酬。

元: reference_codes/opax/opax/models/active_learning_model.py
  - evaluate_for_exploration（関数を AST で原文のまま取り出して実行する）
  - 不確かさの計算（同ファイルの予測関数の 2 行。メソッドの中にあるので写す）:
        epistemic_uncertainty = jnp.std(mean, axis=0)
        aleatoric_uncertainty = jnp.sqrt(jnp.mean(jnp.square(std), axis=0))

opax パッケージは jax 0.4.8 前提で、今の jax では import できない。そのため関数だけを取り出す。
"""

from __future__ import annotations

import typing

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from .._io import record_or_compare  # noqa: E402
from ._ref import extract_functions, ref_path  # noqa: E402

SOURCE = ("opax", "opax", "models", "active_learning_model.py")
EXPECTED_LINES = [
    "epistemic_uncertainty = jnp.std(mean, axis=0)",
    "aleatoric_uncertainty = jnp.sqrt(jnp.mean(jnp.square(std), axis=0))",
]


class _ModelProperties:  # 既定値の評価にだけ使う代役
    pass


def _evaluate_for_exploration():
    ns = {
        "jax": jax,
        "jnp": jnp,
        "EPS": 1e-6,
        "Optional": typing.Optional,
        "Callable": typing.Callable,
        "ModelProperties": _ModelProperties,
    }
    fns = extract_functions(ref_path(*SOURCE), ["evaluate_for_exploration"], ns)
    return fns["evaluate_for_exploration"]


def _pred_fn_from_ensemble(mean, std):
    def pred_fn(parameters, obs, action, rng, model_props, sampling_idx):
        # 元の 2 行の写し
        epistemic_uncertainty = jnp.std(mean, axis=0)
        aleatoric_uncertainty = jnp.sqrt(jnp.mean(jnp.square(std), axis=0))
        return mean.mean(0), epistemic_uncertainty, aleatoric_uncertainty

    return pred_fn


def _cases():
    rng = np.random.default_rng(2)
    k, b, d = 5, 7, 3
    mean = rng.normal(size=(k, b, d)).astype(np.float32)
    std = np.exp(rng.normal(scale=0.3, size=(k, b, d))).astype(np.float32)
    mean[:, 0] = mean[0, 0]  # 全員が同じ平均 → 認識的な不確かさ 0
    return mean, std


def test_source_lines_unchanged():
    text = ref_path(*SOURCE).read_text(encoding="utf-8")
    stripped = [line.strip() for line in text.splitlines()]
    for line in EXPECTED_LINES:
        assert line in stripped, f"元のコードが変わった可能性: {line}"


@pytest.mark.parametrize("use_log", [True, False])
@pytest.mark.parametrize("use_al", [True, False])
def test_reward_golden(use_log, use_al):
    fn = _evaluate_for_exploration()
    mean, std = _cases()
    _, reward = fn(
        pred_fn=_pred_fn_from_ensemble(jnp.asarray(mean), jnp.asarray(std)),
        parameters=None,
        obs=None,
        action=None,
        rng=None,
        model_props=_ModelProperties(),
        use_log_uncertainties=use_log,
        use_al_uncertainties=use_al,
    )
    reward = np.asarray(reward)
    if use_log and use_al:
        # 全員が同じ平均なら log(1 + 0) = 0
        assert abs(reward[0]) < 1e-6
    record_or_compare(
        f"opax_reward_log{int(use_log)}_al{int(use_al)}",
        inputs={"mean": mean, "std": std},
        outputs={"reward": reward},
        meta={
            "layout": "mean, std: (K, B, D)。出力 (B,)",
            "use_log": use_log,
            "use_al": use_al,
        },
        rtol=1e-5,
        atol=1e-6,
    )
