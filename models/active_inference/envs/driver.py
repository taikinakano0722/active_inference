"""環境と方策をつなぐ Driver。DreamerV3 の embodied/core/driver.py を、単一環境・非並列に縮めたもの。

    driver = Driver(env)
    driver.on_step(callback)            # callback(tran) を毎ステップ呼ぶ
    driver.reset(carry)                 # 次の step で環境をやり直す
    driver(policy, steps=0, episodes=0)

policy(carry, obs) -> (carry, acts, outs)
  obs   log/* を除いた観測（reward / is_* は入っている）
  acts  行動辞書（reset は Driver が足す）
  outs  記録したい値の辞書（EFE の各項など）。キーは acts と重ならないこと

tran（コールバックに渡す 1 歩分の辞書）は {**obs, **acts, **outs, **logs}。
obs はその時刻の観測、acts はその観測を見て出した行動（DreamerV3 と同じ並び）。
reward は直前の行動の結果なので、遷移を組むときは 1 つずらす（train.EpisodeRecorder）。

DreamerV3 との違い:
- is_last の観測では方策を呼ばない（行動は零、outs は空）。DreamerV3 は呼んでから行動を捨てる。
  ここでは方策が乱数キーを消費するので、呼ばないほうが以前の収集ループと同じ乱数列になる。
- steps と episodes は「先に届いたほうで止める」（0 は上限なし）。DreamerV3 は両方に届くまで回す。
  steps は行動を出した回数（やり直しの観測は数えない）。上限に届いた観測でも方策は呼ばない。
  その観測は覚えておき、reset せずに次に呼ばれたら、まずその観測で方策を呼んでから進める
  （その観測のコールバックは 1 回目に済んでいるので、もう呼ばない）。
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from active_inference.envs.base import Env, split_logs
from active_inference.spaces import RESET_KEY, agent_act_space

Policy = Callable[[Any, dict[str, np.ndarray]], tuple[Any, dict[str, np.ndarray], dict[str, Any]]]


class Driver:
    def __init__(self, env: Env):
        self.env = env
        self.act_space = agent_act_space(env.act_space)
        self.callbacks: list[Callable[[dict[str, Any]], None]] = []
        self.carry: Any = None
        self.acts: dict[str, np.ndarray] = {}
        # 歩数の上限で止めたときの観測。次の呼び出しで、まずこれに方策を当てる。
        self._pending_obs: dict[str, np.ndarray] | None = None
        self.reset()

    def reset(self, carry: Any = None) -> None:
        """次の step で環境をやり直す。carry は方策の状態の初期値。"""
        self.acts = {k: v.zeros() for k, v in self.act_space.items()}
        self.acts[RESET_KEY] = np.bool_(True)
        self.carry = carry
        self._pending_obs = None

    def on_step(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self.callbacks.append(callback)

    def close(self) -> None:
        self.env.close()

    def __call__(self, policy: Policy, steps: int = 0, episodes: int = 0) -> tuple[int, int]:
        """steps 回行動するか、episodes 本のエピソードが終わるまで回す。(行動の回数, 終わった本数) を返す。"""
        if steps <= 0 and episodes <= 0:
            raise ValueError("steps か episodes のどちらかに 1 以上を指定してください。")
        n_steps, n_episodes = 0, 0
        if self._pending_obs is not None:
            obs, self._pending_obs = self._pending_obs, None
            self.carry, acts, _ = policy(self.carry, obs)
            acts = {k: np.asarray(v) for k, v in acts.items() if k != RESET_KEY}
            self.acts = {**acts, RESET_KEY: np.bool_(False)}
        while True:
            acted = not bool(self.acts.get(RESET_KEY, False))
            obs = self.env.step(self.acts)
            n_steps += int(acted)
            if obs["is_last"]:
                n_episodes += 1
            stop = (steps > 0 and n_steps >= steps) or (episodes > 0 and n_episodes >= episodes)
            self._after_env_step(policy, obs, call_policy=not stop)
            if stop:
                if not obs["is_last"]:
                    self._pending_obs = split_logs(obs)[0]
                return n_steps, n_episodes

    def _after_env_step(self, policy: Policy, obs: dict[str, np.ndarray], call_policy: bool) -> dict[str, Any]:
        obs, logs = split_logs(obs)
        if call_policy and not obs["is_last"]:
            self.carry, acts, outs = policy(self.carry, obs)
            acts = {k: np.asarray(v) for k, v in acts.items() if k != RESET_KEY}
            assert all(k not in acts for k in outs), (list(outs), list(acts))
        else:
            acts = {k: v.zeros() for k, v in self.act_space.items()}
            outs = {}
        self.acts = {**acts, RESET_KEY: np.bool_(obs["is_last"])}
        tran = {**obs, **acts, **outs, **logs}
        for fn in self.callbacks:
            fn(tran)
        return tran
