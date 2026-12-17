"""リプレイバッファ。

ReplayBuffer は、環境をやり直してから終わるまでの系列を1件として保存する。
StreamReplayBuffer は、観測を1本の列につなぎ、古いものから捨てる。

sample_paths が返すバッチは、どちらも「観測にそろえた並び」である（DreamerV3 と同じ）。
長さ n_steps の区間は、観測 n_steps+1 個からなる。各時刻 t の値は次のとおり。
  obs[t]    時刻 t の観測。エピソード先頭の観測 o_0 も入る
  act[t]    obs[t] を生んだ直前の行動 a_{t-1}。エピソード先頭（is_first）では零
  rew[t]    act[t] の結果として obs[t] と一緒に届いた報酬 r_{t-1}。エピソード先頭では 0
  reset[t]  この時刻の前で潜在状態をゼロに戻すか。区間の先頭と、エピソード先頭で真
  last[t]   obs[t] がエピソードの最後の観測か（is_last。終端でも打ち切りでも真）
  term[t]   obs[t] が終端か（is_terminal。打ち切りなら偽）。継続ヘッドの教師と価値の計算に使う
  sid[t]    観測の通し番号（ブートストラップのマスク用）
環境で行動するときと同じく、エピソード先頭ではゼロ状態・零行動から o_0 をエンコードする。
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _zeros_like_tree(values: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: np.zeros_like(np.asarray(v, dtype=np.float32)) for k, v in values.items()}


class ReplayBuffer:
    """完了したエピソードを保存し、固定長シーケンスをサンプルする。"""

    def __init__(self, capacity: int = 1000):
        self.capacity = int(capacity)
        self._episodes: list[dict[str, Any]] = []
        # 各エピソードの先頭の観測の通し番号。容量で捨てても振り直さない（sid に使う）。
        self._sid0: list[int] = []
        self._next_sid = 0

    def __len__(self) -> int:
        return len(self._episodes)

    @property
    def n_episodes(self) -> int:
        return len(self._episodes)

    def can_sample(self, n_steps: int) -> bool:
        """行動 n_steps 回分（観測 n_steps+1 個）以上のエピソードが1本でもあれば真。"""
        return any(len(ep["rew"]) >= n_steps for ep in self._episodes)

    def add_episode(self, episode: dict[str, Any]) -> None:
        """
        episode は次のキーを持つ。
          obs: dict[str, list[np.ndarray]]  長さ T+1（reset の観測を含む）
          act: dict[str, list[np.ndarray]]  長さ T。act[t] は obs[t] を見て出した行動
          rew: list[float]                  長さ T。rew[t] は act[t] の結果
          done: list[bool]                  長さ T。obs[t+1] が is_last か
          term: list[bool]                  長さ T。obs[t+1] が is_terminal か（無ければ全部偽）
        """
        dones = list(episode["done"])
        # 1件の中にエピソードの境目は置かない。終わりは最後のステップだけ。
        if any(dones[:-1]):
            raise ValueError(
                "1件の記録の途中に done があります。"
                "終わりは最後のステップだけにしてください。"
            )
        self._episodes.append(episode)
        self._sid0.append(self._next_sid)
        # 観測の数（T+1）だけ番号を進める。
        self._next_sid += len(dones) + 1
        if len(self._episodes) > self.capacity:
            self._episodes = self._episodes[-self.capacity :]
            self._sid0 = self._sid0[-self.capacity :]

    def sample_paths(
        self,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """返り値の時間長は n_steps+1（観測の数）。形はこのファイルの冒頭。"""
        if not self._episodes:
            raise RuntimeError("リプレイが空です。")
        rng = rng or np.random.default_rng()
        valid_idx = [i for i, ep in enumerate(self._episodes) if len(ep["rew"]) >= n_steps]
        if not valid_idx:
            raise RuntimeError(
                f"長さ {n_steps} 以上のエピソードがありません。"
                f"保有エピソード数={len(self._episodes)}"
            )

        first = self._episodes[valid_idx[0]]
        obs_keys = list(first["obs"].keys())
        act_keys = list(first["act"].keys())
        zero_act = _zeros_like_tree({k: first["act"][k][0] for k in act_keys})
        batch_obs = {k: [] for k in obs_keys}
        batch_act = {k: [] for k in act_keys}
        batch_rew, batch_reset, batch_sid = [], [], []
        batch_last, batch_term = [], []

        for _ in range(n_paths):
            j = int(rng.integers(0, len(valid_idx)))
            ep = self._episodes[valid_idx[j]]
            # 観測の番号 e = start .. start+n_steps
            start = int(rng.integers(0, len(ep["rew"]) - n_steps + 1))
            idx = range(start, start + n_steps + 1)
            for k in obs_keys:
                batch_obs[k].append(np.stack([ep["obs"][k][e] for e in idx], axis=0))
            for k in act_keys:
                seq = [zero_act[k] if e == 0 else np.asarray(ep["act"][k][e - 1], np.float32) for e in idx]
                batch_act[k].append(np.stack(seq, axis=0))
            batch_rew.append(np.asarray([0.0 if e == 0 else ep["rew"][e - 1] for e in idx], np.float32))
            # エピソードの先頭（e == 0）と、切り出しの先頭で状態をゼロに戻す。
            resets = np.asarray([e == 0 for e in idx], dtype=bool)
            resets[0] = True
            batch_reset.append(resets)
            batch_sid.append(self._sid0[valid_idx[j]] + np.arange(start, start + n_steps + 1, dtype=np.int64))
            terms = ep.get("term")
            batch_last.append(np.asarray([e > 0 and bool(ep["done"][e - 1]) for e in idx], bool))
            batch_term.append(np.asarray([e > 0 and terms is not None and bool(terms[e - 1]) for e in idx], bool))

        return {
            "obs": {k: np.stack(v, axis=0) for k, v in batch_obs.items()},
            "act": {k: np.stack(v, axis=0) for k, v in batch_act.items()},
            "rew": np.stack(batch_rew, axis=0),
            "reset": np.stack(batch_reset, axis=0),
            "last": np.stack(batch_last, axis=0),
            "term": np.stack(batch_term, axis=0),
            "sid": np.stack(batch_sid, axis=0),
        }


def _copy_leaves(values: dict[str, Any]) -> dict[str, np.ndarray]:
    """後から元の配列が書き換わっても、保存した中身が変わらないようにする。"""
    return {k: np.array(v, copy=True) for k, v in values.items()}


class StreamReplayBuffer:
    """観測を1本の列として保存し、固定長の区間をサンプルする。

    列の要素は観測1個で、(観測, それを生んだ行動, 一緒に届いた報酬, is_first, is_last, is_terminal) を持つ。
    エピソードが終わったあとも列は区切らず、次のエピソードの最初の観測 o_0 を
    is_first=True で続ける。容量（観測の数）を超えた分は、一番古いものから捨てる。
    """

    def __init__(self, capacity: int = 100_000):
        self.capacity = int(capacity)
        self._obs: dict[str, list[np.ndarray]] = {}
        self._act: dict[str, list[np.ndarray]] = {}
        self._rew: list[float] = []
        self._is_first: list[bool] = []
        self._is_last: list[bool] = []
        self._is_term: list[bool] = []
        # 列の先頭の観測の通し番号。古いものを捨てるたびに進める（sid に使う）。
        self._first_sid = 0

    def __len__(self) -> int:
        """保存している観測の数。"""
        return len(self._rew)

    def can_sample(self, n_steps: int) -> bool:
        """観測が n_steps+1 個以上あれば真。"""
        return len(self._rew) >= n_steps + 1

    def _append(self, obs, act, rew: float, is_first: bool, is_last: bool = False, is_term: bool = False) -> None:
        if not self._rew:
            self._obs = {k: [] for k in obs}
            self._act = {k: [] for k in act}
        if set(obs) != set(self._obs):
            raise ValueError("観測のキーが、列に入っているものと違います。")
        if set(act) != set(self._act):
            raise ValueError("行動のキーが、列に入っているものと違います。")
        for k in self._obs:
            self._obs[k].append(obs[k])
        for k in self._act:
            self._act[k].append(act[k])
        self._rew.append(float(rew))
        self._is_first.append(bool(is_first))
        self._is_last.append(bool(is_last))
        self._is_term.append(bool(is_term))

    def add_step(
        self,
        obs: dict[str, Any],
        act: dict[str, Any],
        rew: float,
        done: bool,
        is_first: bool,
        next_obs: dict[str, Any],
        term: bool = False,
    ) -> None:
        """1ステップ（obs → act → next_obs, rew）を列に足す。

        is_first が真のとき（または列が空のとき）は、行動前の観測 obs を
        エピソードの先頭（零行動、報酬 0、is_first=True）として先に足す。
        それ以外では、obs は直前に足した next_obs と同じものとみなし、足さない。
        done と term は next_obs の is_last と is_terminal として持つ。
        """
        obs_c = _copy_leaves(obs)
        next_c = _copy_leaves(next_obs)
        act_c = _copy_leaves(act)
        if set(obs_c) != set(next_c):
            raise ValueError("行動前と行動後の観測で、キーが違います。")
        if is_first or not self._rew:
            zero = {k: np.zeros_like(np.asarray(v, dtype=np.float32)) for k, v in act_c.items()}
            self._append(obs_c, zero, 0.0, True)
        self._append(next_c, act_c, rew, False, done, term)
        overflow = len(self._rew) - self.capacity
        if overflow > 0:
            self._drop_oldest(overflow)

    def windows(self, n_steps: int) -> dict[str, Any]:
        """列の全体を、長さ n_steps+1 の区間に 1 観測ずつ重ねて先頭から切ったバッチ (W, n_steps+1, ...)。

        区間の開始は 0, n_steps, 2·n_steps, …。区間の中の遷移 (t−1 → t) は t = 開始+1 … 開始+n_steps なので、
        どの遷移（t = 1 … len−1）もちょうど 1 回入る。区間の先頭は reset（sample_paths と同じ）。
        末尾の区間の足りない分は最後の観測を繰り返して埋め、mask を偽にする。
        ベイズ線形回帰の計器をリプレイ全体から作り直すのに使う（efe/param_source.py）。
        """
        n = len(self._rew)
        if n < 2:
            raise RuntimeError(f"観測が 2 個以上ありません。保有数={n}")
        L = n_steps + 1
        starts = list(range(0, n - 1, n_steps))
        idx = np.minimum(np.asarray(starts)[:, None] + np.arange(L)[None, :], n - 1)  # (W, L)
        mask = (np.asarray(starts)[:, None] + np.arange(L)[None, :]) < n
        obs = {k: np.stack(v, axis=0)[idx] for k, v in self._obs.items()}
        act = {k: np.stack(v, axis=0)[idx] for k, v in self._act.items()}
        reset = np.asarray(self._is_first, dtype=bool)[idx].copy()
        reset[:, 0] = True
        return {
            "obs": obs,
            "act": act,
            "rew": np.asarray(self._rew, dtype=np.float32)[idx],
            "reset": reset,
            "mask": mask,
            "sid": self._first_sid + idx.astype(np.int64),
        }

    def _drop_oldest(self, n: int) -> None:
        """先頭から n 個の観測を捨てる。"""
        for k in self._obs:
            del self._obs[k][:n]
        for k in self._act:
            del self._act[k][:n]
        del self._rew[:n]
        del self._is_first[:n]
        del self._is_last[:n]
        del self._is_term[:n]
        self._first_sid += n

    def sample_paths(
        self,
        n_paths: int,
        n_steps: int,
        rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """返り値の時間長は n_steps+1（観測の数）。形はこのファイルの冒頭。"""
        if not self.can_sample(n_steps):
            raise RuntimeError(
                f"観測が {n_steps + 1} 個以上ありません。保有数={len(self._rew)}"
            )
        rng = rng or np.random.default_rng()
        L = n_steps + 1
        batch_obs = {k: [] for k in self._obs}
        batch_act = {k: [] for k in self._act}
        batch_rew, batch_reset, batch_sid = [], [], []
        batch_last, batch_term = [], []
        for _ in range(n_paths):
            start = int(rng.integers(0, len(self._rew) - L + 1))
            end = start + L
            for k in self._obs:
                batch_obs[k].append(np.stack(self._obs[k][start:end], axis=0))
            for k in self._act:
                batch_act[k].append(np.stack(self._act[k][start:end], axis=0))
            batch_rew.append(np.asarray(self._rew[start:end], dtype=np.float32))
            resets = np.asarray(self._is_first[start:end], dtype=bool).copy()
            resets[0] = True
            batch_reset.append(resets)
            batch_last.append(np.asarray(self._is_last[start:end], dtype=bool))
            batch_term.append(np.asarray(self._is_term[start:end], dtype=bool))
            batch_sid.append(self._first_sid + np.arange(start, end, dtype=np.int64))
        return {
            "obs": {k: np.stack(v, axis=0) for k, v in batch_obs.items()},
            "act": {k: np.stack(v, axis=0) for k, v in batch_act.items()},
            "rew": np.stack(batch_rew, axis=0),
            "reset": np.stack(batch_reset, axis=0),
            "last": np.stack(batch_last, axis=0),
            "term": np.stack(batch_term, axis=0),
            "sid": np.stack(batch_sid, axis=0),
        }
