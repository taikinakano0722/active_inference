"""MAX（Shyam et al. 2019）の Jensen–Rényi divergence。

元: reference_codes/MAX/utilities.py
  - JensenRenyiDivergenceUtilityMeasure.compute_utility（速い版。学習で使われる）
  - SlowJensenRenyiDivergenceUtilityMeasure.compute_utility（二重ループの版）

正規化器（normalizer）は恒等にし、分散の縮め（rescale_var）は decay=1 で無効にする。
こうすると、入力の平均・分散から JRD を計算する部分だけが残る。
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from .._io import record_or_compare  # noqa: E402
from ._ref import isolated_import, stub_module  # noqa: E402


def _load():
    # utilities.py は `from measures import Measure` をする。measures.py は同じフォルダにある。
    return isolated_import("MAX", "utilities", purge=("utilities", "measures"))


class _IdentityNormalizer:
    def renormalize_state_delta_means(self, x):
        return x

    def renormalize_state_delta_vars(self, x):
        return x


class _Model:
    normalizer = _IdentityNormalizer()
    min_log_var = -5.0
    max_log_var = 1.0


def _cases():
    rng = np.random.default_rng(0)
    n_act, es, d = 6, 5, 4
    mean = rng.normal(size=(n_act, es, d)).astype(np.float32)
    var = np.exp(rng.normal(scale=0.5, size=(n_act, es, d))).astype(np.float32)
    # 1 行目は全員同じ予測（JRD は 0 になるはず）
    mean[0] = mean[0, :1]
    var[0] = var[0, :1]
    # 2 行目は平均だけが大きく食い違う
    mean[1] = mean[1] * 10.0
    return mean, var


def _utility(utilities, cls_name, mean, var, **kw):
    cls = getattr(utilities, cls_name)
    measure = cls(**kw)
    states = torch.zeros(mean.shape[0], mean.shape[2])
    with torch.no_grad():
        out = measure.compute_utility(
            states, None, None, torch.from_numpy(mean), torch.from_numpy(var), _Model()
        )
    return out.numpy()


def test_jrd_golden():
    utilities = _load()
    mean, var = _cases()
    jrd = _utility(utilities, "JensenRenyiDivergenceUtilityMeasure", mean, var, decay=1.0)
    record_or_compare(
        "max_jrd",
        inputs={"mean": mean, "var": var},
        outputs={"jrd": jrd.astype(np.float32)},
        meta={"layout": "mean, var: (n_actors, K, D)。出力 (n_actors,)"},
        rtol=1e-5,
        atol=1e-6,
    )


def test_fast_equals_slow():
    utilities = _load()
    mean, var = _cases()
    fast = _utility(utilities, "JensenRenyiDivergenceUtilityMeasure", mean, var, decay=1.0)
    slow = _utility(utilities, "SlowJensenRenyiDivergenceUtilityMeasure", mean, var)
    np.testing.assert_allclose(fast, slow, rtol=1e-4, atol=1e-5)


def test_zero_when_members_agree_and_nonnegative():
    utilities = _load()
    mean, var = _cases()
    jrd = _utility(utilities, "JensenRenyiDivergenceUtilityMeasure", mean, var, decay=1.0)
    assert abs(jrd[0]) < 1e-5
    assert np.all(jrd > -1e-5)
    # 平均の食い違いを大きくした行は、ほかの行より大きい
    assert jrd[1] == jrd.max()
