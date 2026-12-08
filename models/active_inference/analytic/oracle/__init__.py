"""環境ごとの厳密なベイズ EFE エージェント（oracle）。考え方は base.py の冒頭。

    oracle = make_oracle(env, config)           # 環境に合うクラスを作る（重みは config から）
    run_oracle(env, config, n, callbacks)       # oracle で n エピソード回す（学習はしない）

対応する環境: TMaze、GaussianBandit、Nav2D。Mountain Car と旧環境には oracle はない。
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax

from active_inference.analytic.oracle.bandit import BanditOracle
from active_inference.analytic.oracle.base import Oracle, OracleSettings
from active_inference.analytic.oracle.nav2d import Nav2DOracle, value_iteration
from active_inference.analytic.oracle.tmaze import TMazeOracle

__all__ = [
    "BanditOracle",
    "Nav2DOracle",
    "Oracle",
    "OracleSettings",
    "TMazeOracle",
    "make_oracle",
    "run_oracle",
    "value_iteration",
]


def make_oracle(env: Any, config: Any) -> Oracle:
    from active_inference.envs.bandit import GaussianBandit
    from active_inference.envs.nav2d import Nav2D
    from active_inference.envs.tmaze import TMaze

    settings = OracleSettings.from_config(config)
    seed = int(config.seed) + 12345
    if isinstance(env, TMaze):
        return TMazeOracle(env, settings, seed)
    if isinstance(env, GaussianBandit):
        return BanditOracle(env, settings, seed)
    if isinstance(env, Nav2D):
        return Nav2DOracle(env, settings, seed)
    raise ValueError(f"{type(env).__name__} には oracle がありません（TMaze・GaussianBandit・Nav2D のみ）。")


def run_oracle(
    env: Any,
    config: Any,
    n_episodes: int,
    callbacks: Sequence[Callable[[dict[str, Any]], None]] = (),
    oracle: Oracle | None = None,
) -> Oracle:
    """oracle で n_episodes 本回す。callbacks は記録用（logger.RunLogger.on_step など）。"""
    from active_inference.train import collect_episode

    oracle = oracle or make_oracle(env, config)
    key = jax.random.PRNGKey(config.seed)
    for _ in range(n_episodes):
        key, k_ep = jax.random.split(key)
        collect_episode(
            env, None, config, k_ep, policy=oracle.policy, callbacks=[oracle.on_step, *callbacks]
        )
    return oracle
