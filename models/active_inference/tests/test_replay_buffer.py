"""リプレイの切り出し。episode は1件ずつ、stream は1本の列。

どちらも観測にそろえた並び（replay_buffer.py の冒頭）を返す。
エピソード先頭の観測 o_0 も入り、そこでは行動が零・報酬が 0・reset が真。
"""

from __future__ import annotations

import numpy as np

from active_inference.replay_buffer import ReplayBuffer, StreamReplayBuffer


def _episode(length: int, *, done_at: int | None = None) -> dict:
    """観測 0..length、行動 1..length、報酬 1..length の記録（行動 a_t と報酬 r_t は t+1）。"""
    obs = {"position": [np.float32(i) for i in range(length + 1)]}
    act = {"velocity": [np.float32(i + 1) for i in range(length)]}
    done = [False] * length
    if done_at is not None:
        done[done_at] = True
    return {"obs": obs, "act": act, "rew": [float(i + 1) for i in range(length)], "done": done}


def _add_stream_step(buffer, index, *, is_first, obs=None, next_obs=None):
    before = float(index if obs is None else obs)
    after = float(index + 10 if next_obs is None else next_obs)
    buffer.add_step(
        {"position": np.float32(before)},
        {"velocity": np.float32(index + 1)},
        float(index + 1),
        False,
        is_first,
        {"position": np.float32(after)},
    )


def test_episode_alignment_includes_first_observation():
    buffer = ReplayBuffer()
    buffer.add_episode(_episode(3))
    batch = buffer.sample_paths(1, 3, np.random.default_rng(0))
    # 観測 4 個。act[t] と rew[t] は obs[t] を生んだ行動と報酬。先頭は零。
    assert list(batch["obs"]["position"][0]) == [0.0, 1.0, 2.0, 3.0]
    assert list(batch["act"]["velocity"][0]) == [0.0, 1.0, 2.0, 3.0]
    assert list(batch["rew"][0]) == [0.0, 1.0, 2.0, 3.0]
    assert list(batch["reset"][0]) == [True, False, False, False]
    assert list(batch["sid"][0]) == [0, 1, 2, 3]


def test_episode_window_start_is_always_reset():
    buffer = ReplayBuffer()
    buffer.add_episode(_episode(8, done_at=7))
    batch = buffer.sample_paths(24, 3, np.random.default_rng(0))
    assert batch["reset"].shape == (24, 4)
    assert batch["rew"].shape == (24, 4)
    assert batch["reset"][:, 0].all()
    assert not batch["reset"][:, 1:].any()
    # 途中から切った区間（先頭の観測が o_0 でない）でも、先頭の reset は真。
    started_later = batch["obs"]["position"][:, 0] != 0
    assert started_later.any()
    # 途中から切ったときは、先頭の行動と報酬は記録どおり（RSSM が reset で行動を零にする）。
    np.testing.assert_array_equal(batch["act"]["velocity"][started_later, 0], batch["obs"]["position"][started_later, 0])


def test_episode_rejects_done_before_the_last_step():
    buffer = ReplayBuffer()
    try:
        buffer.add_episode(_episode(4, done_at=1))
    except ValueError as exc:
        assert "done" in str(exc)
    else:
        raise AssertionError("途中の done はエラーになるべき")
    buffer.add_episode(_episode(4, done_at=3))
    buffer.add_episode(_episode(4, done_at=None))
    assert len(buffer) == 2


def test_stream_drops_oldest_observations():
    buffer = StreamReplayBuffer(capacity=3)
    for i in range(5):
        _add_stream_step(buffer, i, is_first=(i == 0))
    # 観測は o_0 と行動後の 5 個で 6 個。容量 3 なので最後の 3 個が残る。
    assert len(buffer) == 3
    assert buffer.can_sample(2)
    assert not buffer.can_sample(3)
    batch = buffer.sample_paths(1, 2, np.random.default_rng(0))
    assert list(batch["rew"][0]) == [3.0, 4.0, 5.0]


def test_stream_includes_first_observation_of_each_episode():
    buffer = StreamReplayBuffer(capacity=20)
    _add_stream_step(buffer, 0, is_first=True, obs=0, next_obs=10)
    _add_stream_step(buffer, 1, is_first=False, obs=10, next_obs=11)
    _add_stream_step(buffer, 2, is_first=True, obs=100, next_obs=110)
    _add_stream_step(buffer, 3, is_first=False, obs=110, next_obs=111)
    assert len(buffer) == 6
    batch = buffer.sample_paths(1, 5, np.random.default_rng(0))
    assert list(batch["obs"]["position"][0]) == [0.0, 10.0, 11.0, 100.0, 110.0, 111.0]
    assert list(batch["reset"][0]) == [True, False, False, True, False, False]
    assert list(batch["act"]["velocity"][0]) == [0.0, 1.0, 2.0, 0.0, 3.0, 4.0]
    assert list(batch["rew"][0]) == [0.0, 1.0, 2.0, 0.0, 3.0, 4.0]


def test_stream_window_start_is_always_reset():
    buffer = StreamReplayBuffer(capacity=10)
    for i in range(6):
        _add_stream_step(buffer, i, is_first=(i == 0))
    batch = buffer.sample_paths(24, 3, np.random.default_rng(1))
    assert batch["reset"][:, 0].all()
    started_later = batch["rew"][:, 0] != 0
    assert started_later.any()
    assert not batch["reset"][:, 1:].any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("test_replay_buffer: ok")
