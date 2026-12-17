"""環境ごとの厳密なベイズ EFE エージェント（oracle）。考え方は base.py の冒頭。

    oracle = make_oracle(env, config)           # 環境に合うクラスを作る（重みは config から）
    run_oracle(env, config, n, callbacks)       # oracle で n エピソード回す（学習はしない）
    run_oracle_schedule(env, config, callbacks) # モデルと同じ周回・量で回す。run.pretrain が none 以外なら、
                                                # 1 周目はその方策で集め、oracle は見るだけ（shadow_step）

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
    "run_oracle_schedule",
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


def _run_amount(env, config, key, episodes: int, steps: int, policy, callbacks, random: bool = False):
    """episodes 本（0 なら steps 歩）を collect_episode で回す。train.train と同じ区切り方。"""
    from active_inference.train import collect_episode

    if episodes > 0:
        for _ in range(episodes):
            key, k_ep = jax.random.split(key)
            collect_episode(env, None, config, k_ep, random=random, policy=policy, callbacks=callbacks)
        return key
    remaining = steps
    while remaining > 0:
        key, k_ep = jax.random.split(key)
        ep, _, _ = collect_episode(
            env, None, config, k_ep, random=random, max_steps=remaining, policy=policy, callbacks=callbacks
        )
        taken = len(ep["rew"])
        if taken <= 0:
            raise RuntimeError("ステップを1つも集められませんでした。")
        remaining -= taken
    return key


def run_oracle_schedule(
    env: Any,
    config: Any,
    callbacks: Sequence[Callable[[dict[str, Any]], None]] = (),
) -> Oracle:
    """モデル（train.train）と同じ周回と量で oracle を回す。

    1 周目は run.pretrain に従う。none なら oracle が行動する。random / scripted / arms なら
    その方策で集め、oracle は shadow_step で観測だけを見て信念を更新する（モデルと同じ最初のデータ）。
    2 周目以降は oracle が行動する。量は random_* / collect_*（エピソード数か歩数）。
    """
    from active_inference.analytic.scripted import make_pretrain_policy
    from active_inference.train import collection_schedule

    oracle = make_oracle(env, config)
    key = jax.random.PRNGKey(config.seed)
    pretrain = str(config.run.pretrain)
    for round_i, (episodes, steps) in enumerate(collection_schedule(config)):
        if round_i == 0 and pretrain != "none":
            policy = make_pretrain_policy(env, config)
            key = _run_amount(
                env, config, key, episodes, steps, policy, [oracle.shadow_step, *callbacks],
                random=policy is None,
            )
        else:
            key = _run_amount(env, config, key, episodes, steps, oracle.policy, [oracle.on_step, *callbacks])
    return oracle
