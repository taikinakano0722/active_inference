"""正解のパラメータ情報利得を、行動ごとの表にして深層エージェントへ渡す（efe.param_ig=oracle_count）。

バンディット専用。腕 a をすでに n_a 回引いたとき、次に引いたときの情報利得は（oracle と同じ式）
    v_a = 1 / (1/prior_var + n_a/σ_a²)、 IG_a = ½ log(1 + v_a/σ_a²)
で、報酬の値には依らず回数だけで決まる。σ_a は環境の真の値、prior_var は oracle.prior_var。

使い方（train.py）: on_step を Driver のコールバックに入れ（ランダム収集の歩も数える）、方策が
行動を選ぶたびに aux() = {"table": table()} を step_latent_and_action に渡す（efe/param_source.py の形）。方策が obs_t を見る時点で、a_{t−1}
までの回数が入っている（on_step は前の歩で呼ばれ済み）。

深層モデルの世界モデル・プランナーはそのままで、パラメータの項だけを正解に差し替えることで、
「正しい情報利得を入れれば行動が良くなるか」（計器を改良する意味があるか）を確かめる。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.analytic import gaussian as G
from active_inference.analytic.oracle.base import action_index


class OracleParamTable:
    def __init__(self, env: Any, config: Any):
        from active_inference.envs.bandit import GaussianBandit

        if not isinstance(env, GaussianBandit):
            raise ValueError("efe.param_ig=oracle_count はバンディット（GaussianBandit）専用です。")
        self.env = env
        self.prior_var = float(config.oracle.prior_var)
        self.counts = np.zeros(env.k, dtype=np.int64)

    def on_step(self, tran: dict[str, Any]) -> None:
        """Driver のコールバック。is_last の遷移の行動は実行されないので数えない。"""
        if tran["is_last"]:
            return
        self.counts[action_index(tran["action"])] += 1

    def observe(self, agent, prev_state, prev_action, reward) -> None:
        return None

    def refit(self, agent, buffer, key) -> None:
        return None

    def aux(self, agent=None) -> dict:
        import jax.numpy as jnp

        return {"table": jnp.asarray(self.table())}

    def stats(self) -> dict[str, float]:
        return {}

    def table(self) -> np.ndarray:
        """(A,) の float32。腕ごとに、次に 1 回引いたときの情報利得。"""
        sd2 = self.env.stds.astype(np.float64) ** 2
        v = G.posterior_var(self.prior_var, sd2, self.counts)
        return (0.5 * np.log1p(v / sd2)).astype(np.float32)
