"""環境の契約。DreamerV3 の embodied.Env（reference_codes/dreamerv3/embodied/core/base.py）と同じ。

    obs = env.step(action)

- 行動は辞書。行動キー（今は "action"、離散なら one-hot）と "reset"（bool）を持つ。
- "reset" が真か、直前のエピソードが終わっていれば、環境をやり直して最初の観測を返す。
  このときの観測は is_first=True、reward=0。行動キーの値は使わない。
- 観測は辞書。観測キーに加え、必ず次の 4 つを持つ。
    reward       直前の行動の結果として得た報酬（float32 スカラー）
    is_first     やり直した直後の観測か
    is_last      エピソードの最後の観測か（終端でも打ち切りでも真）
    is_terminal  終端か（打ち切りなら偽）。価値の計算で使う
- "log/" で始まるキーは記録専用のスカラー。obs_space には入れず、エージェントにも渡さない。
  Driver が取り除いてからエージェントに渡し、コールバックにだけ見せる。
- 文字や組（tuple）など、スカラーにできない付帯情報は env.info に置く（DreamerV3 の FromGym と同じ）。

このプロジェクトでの違い:
- 空間は spaces.Space を使う。離散の行動は one-hot の float32。
- 一様な行動は env.sample_action()（環境の乱数）で引く。以前のループと同じ乱数列にするため。
- env.seed(s) は環境の乱数を設定し直す。次のやり直しから効く。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from active_inference.spaces import (
    LOG_PREFIX,
    RESERVED_OBS_KEYS,
    RESET_KEY,
    Space,
    agent_act_space,
)

__all__ = [
    "Env",
    "ResetStepEnv",
    "with_reserved_obs",
    "with_reset_act",
    "reset_action",
    "reset_env",
    "split_logs",
    "reset_obs",
    "step_obs",
]


def with_reserved_obs(spaces: dict[str, Space]) -> dict[str, Space]:
    """観測空間に reward / is_first / is_last / is_terminal を足す。"""
    return {
        **spaces,
        "reward": Space(np.float32, ()),
        "is_first": Space(np.bool_, ()),
        "is_last": Space(np.bool_, ()),
        "is_terminal": Space(np.bool_, ()),
    }


def with_reset_act(spaces: dict[str, Space]) -> dict[str, Space]:
    """行動空間に reset を足す。"""
    return {**spaces, RESET_KEY: Space(np.bool_, ())}


def reset_action(env: "Env") -> dict[str, np.ndarray]:
    """やり直しを指示する行動。行動キーの値は零（使われない）。"""
    acts = {k: v.zeros() for k, v in agent_act_space(env.act_space).items()}
    acts[RESET_KEY] = np.bool_(True)
    return acts


def reset_env(env: "Env", seed: int | None = None) -> dict[str, np.ndarray]:
    """seed を設定してから reset の行動を 1 回送り、最初の観測を返す。

    Driver を使わずに環境を直接動かすスクリプトと、テストのための近道。
    """
    if seed is not None:
        env.seed(seed)
    return env.step(reset_action(env))


def _agent_obs(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    from active_inference.spaces import is_agent_obs_key

    return {k: v for k, v in obs.items() if is_agent_obs_key(k)}


def reset_obs(env: "Env", seed: int | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """やり直して (エージェントが見る観測, env.info) を返す。Driver を使わないスクリプト用。"""
    obs = reset_env(env, seed)
    return _agent_obs(obs), env.info


def step_obs(env: "Env", action: Any) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
    """1 歩進めて (エージェントが見る観測, 報酬, is_last, env.info) を返す。Driver を使わないスクリプト用。

    action は行動辞書か、行動キーの値（配列や int）。reset は送らない。
    """
    if not isinstance(action, dict):
        action = {"action": action}
    obs = env.step({**action, RESET_KEY: np.bool_(False)})
    return _agent_obs(obs), float(obs["reward"]), bool(obs["is_last"]), env.info


def split_logs(obs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """観測を (log/ 以外, log/*) に分ける。"""
    logs = {k: v for k, v in obs.items() if k.startswith(LOG_PREFIX)}
    rest = {k: v for k, v in obs.items() if not k.startswith(LOG_PREFIX)}
    return rest, logs


class Env:
    """DreamerV3 の embodied.Env と同じ契約（このファイルの冒頭を参照）。"""

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"obs_space={self.obs_space}, "
            f"act_space={self.act_space})"
        )

    @property
    def obs_space(self) -> dict[str, Space]:
        # 観測キーと reward / is_first / is_last / is_terminal。log/* は入れない。
        raise NotImplementedError("Returns: dict of spaces")

    @property
    def act_space(self) -> dict[str, Space]:
        # 行動キーと reset。
        raise NotImplementedError("Returns: dict of spaces")

    def step(self, action: dict[str, Any]) -> dict[str, np.ndarray]:
        raise NotImplementedError("Returns: dict")

    @property
    def info(self) -> dict[str, Any]:
        """直前の step の付帯情報。スカラーにできないものもここに置く。"""
        return {}

    def seed(self, seed: int) -> None:
        pass

    def sample_action(self) -> dict[str, np.ndarray]:
        """一様な行動（reset を除く）。"""
        raise NotImplementedError

    def render(self) -> np.ndarray:
        """記録用の画像 (H, W, 3) uint8。"""
        raise NotImplementedError

    def close(self) -> None:
        pass


class ResetStepEnv(Env):
    """「やり直し」と「1 歩」を別々に書く環境の土台。step() の契約はこのクラスが守る。

    派生クラスが書くもの:
      _obs_spaces: dict[str, Space]   観測キーの空間（reward などは足さなくてよい）
      _act_spaces: dict[str, Space]   行動キーの空間（reset は足さなくてよい）
      _rng: np.random.Generator       sample_action と環境の乱数
      _reset() -> (obs, info)
      _step(action) -> (obs, reward, is_last, is_terminal, info)   action は reset を除いた辞書
      _logs(info) -> dict[str, float]  log/ を除いた名前で、スカラーの記録（省略可）
    """

    _obs_spaces: dict[str, Space]
    _act_spaces: dict[str, Space]
    _rng: np.random.Generator

    # エピソードが終わっている（または始まっていない）か。真なら次の step でやり直す。
    _done: bool = True
    _info: dict[str, Any] = {}

    @property
    def obs_space(self) -> dict[str, Space]:
        return with_reserved_obs(self._obs_spaces)

    @property
    def act_space(self) -> dict[str, Space]:
        return with_reset_act(self._act_spaces)

    @property
    def info(self) -> dict[str, Any]:
        return self._info

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def sample_action(self) -> dict[str, np.ndarray]:
        return {k: v.sample(self._rng) for k, v in self._act_spaces.items()}

    def step(self, action: dict[str, Any]) -> dict[str, np.ndarray]:
        reset = bool(np.asarray(action.get(RESET_KEY, False))) if isinstance(action, dict) else False
        if reset or self._done:
            obs, info = self._reset()
            self._done = False
            self._info = dict(info)
            return self._pack(obs, 0.0, True, False, False, self._info)
        if isinstance(action, dict):
            action = {k: v for k, v in action.items() if k != RESET_KEY}
        obs, reward, is_last, is_terminal, info = self._step(action)
        self._done = bool(is_last)
        self._info = dict(info)
        return self._pack(obs, reward, False, bool(is_last), bool(is_terminal), self._info)

    def _logs(self, info: dict[str, Any]) -> dict[str, float]:
        return {}

    def _pack(
        self,
        obs: dict[str, np.ndarray],
        reward: float,
        is_first: bool,
        is_last: bool,
        is_terminal: bool,
        info: dict[str, Any],
    ) -> dict[str, np.ndarray]:
        out = dict(obs)
        out["reward"] = np.float32(reward)
        out["is_first"] = np.bool_(is_first)
        out["is_last"] = np.bool_(is_last)
        out["is_terminal"] = np.bool_(is_terminal)
        for k, v in self._logs(info).items():
            out[LOG_PREFIX + k] = np.float32(v)
        return out
