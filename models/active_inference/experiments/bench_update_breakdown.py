"""更新1回を区間に分けて測る。

Point1D の幅（deter 64、系列長 20、バッチ 16）。学習ループは変えない。
リプレイの切り出しと転送、世界モデルだけの更新（候補モード）、方策モードの更新
（make_joint_step。DreamerV3 と同じ 1 つの損失）を測る。
"""

from __future__ import annotations

import json
import time

import equinox as eqx
import jax
import numpy as np

from active_inference.agent import Agent, make_joint_step, make_wm_step
from active_inference.config import Config
from active_inference.replay_buffer import ReplayBuffer
from active_inference.spaces import Space
from active_inference.train import batch_to_jax


N_WARM = 5
N_ITER = 20
N_QUEUE = 20
SEQ_LEN = 20
BATCH = 16
EP_LEN = 40
N_EP = 8


def _stats(samples_s: list[float]) -> dict[str, float]:
    xs = np.asarray(samples_s, dtype=np.float64) * 1e3
    return {
        "median_ms": float(np.median(xs)),
        "mean_ms": float(xs.mean()),
        "std_ms": float(xs.std()),
        "min_ms": float(xs.min()),
        "p90_ms": float(np.percentile(xs, 90)),
    }


def _time_calls(fn, n_warm: int, n_iter: int) -> tuple[float, dict[str, float]]:
    t0 = time.perf_counter()
    jax.block_until_ready(fn())
    compile_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(n_warm):
        jax.block_until_ready(fn())
    samples = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        samples.append(time.perf_counter() - t0)
    return compile_ms, _stats(samples)


def _cpu_calls(fn, n_warm: int, n_iter: int) -> dict[str, float]:
    for _ in range(n_warm):
        fn()
    samples = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return _stats(samples)


def _episode(rng: np.random.Generator, image_size: int | None) -> dict:
    length = EP_LEN
    obs = {
        "position": [rng.normal(size=(1,)).astype(np.float32) for _ in range(length + 1)],
        "goal": [rng.normal(size=(1,)).astype(np.float32) for _ in range(length + 1)],
    }
    if image_size is not None:
        obs["image"] = [
            rng.integers(0, 256, size=(image_size, image_size, 1), dtype=np.uint8)
            for _ in range(length + 1)
        ]
    acts = []
    for _ in range(length):
        v = np.zeros((3,), dtype=np.float32)
        v[int(rng.integers(0, 3))] = 1.0
        acts.append(v)
    done = [False] * (length - 1) + [True]
    return {
        "obs": obs,
        "act": {"action": acts},
        "rew": [float(rng.random()) for _ in range(length)],
        "done": done,
    }


def _buffer(image_size: int | None) -> ReplayBuffer:
    rng = np.random.default_rng(0)
    buf = ReplayBuffer(capacity=N_EP)
    for _ in range(N_EP):
        buf.add_episode(_episode(rng, image_size))
    return buf


def _point_config() -> Config:
    config = Config(seed=0)
    config = config.update(deter_dim=64)
    config = config.update(stoch_dim=16)
    config = config.update(hidden_dim=64)
    config = config.update(vec_units=32)
    config = config.update(vec_layers=2)
    config = config.update(batch_size=BATCH)
    config = config.update(seq_len=SEQ_LEN)
    config = config.update(horizon=4)
    config = config.update(efe_mode="entropy")
    config = config.update(action_mode="policy")
    config = config.update(epistemic_weight=0.01)
    return config


def main() -> None:
    config = _point_config()
    obs_space = {
        "position": Space(np.float32, (1,)),
        "goal": Space(np.float32, (1,)),
    }
    act_space = {"action": Space(np.float32, (3,), discrete=True, n=3)}
    agent = Agent.create(obs_space, act_space, config, jax.random.PRNGKey(0))
    params = eqx.filter(agent, eqx.is_inexact_array)
    wm_opt, wm_step = make_wm_step(config)
    wm_state = wm_opt.init(params)

    vec_buf = _buffer(None)
    img32_buf = _buffer(32)
    img64_buf = _buffer(64)
    rng = np.random.default_rng(1)
    key = jax.random.PRNGKey(1)

    def next_key():
        nonlocal key
        key, k = jax.random.split(key)
        return k

    rows: list[dict] = []

    def add(name: str, stats: dict, note: str, compile_ms: float | None = None) -> None:
        row = {"name": name, "note": note, **stats}
        if compile_ms is not None:
            row["compile_ms"] = compile_ms
        rows.append(row)
        print(
            f"{name:28} median {stats['median_ms']:.3f} ms",
            flush=True,
        )

    print("リプレイと転送", flush=True)
    add(
        "sample_vector",
        _cpu_calls(lambda: vec_buf.sample_paths(BATCH, SEQ_LEN, rng), N_WARM, N_ITER),
        "位置と目標。np.stack だけ",
    )
    add(
        "sample_image32",
        _cpu_calls(lambda: img32_buf.sample_paths(BATCH, SEQ_LEN, rng), N_WARM, N_ITER),
        "32x32x1 を同じ切り方",
    )
    add(
        "sample_image64",
        _cpu_calls(lambda: img64_buf.sample_paths(BATCH, SEQ_LEN, rng), N_WARM, N_ITER),
        "64x64x1 を同じ切り方",
    )

    vec_np = vec_buf.sample_paths(BATCH, SEQ_LEN, rng)
    img32_np = img32_buf.sample_paths(BATCH, SEQ_LEN, rng)
    img64_np = img64_buf.sample_paths(BATCH, SEQ_LEN, rng)

    def h2d(batch):
        out = batch_to_jax(batch)
        jax.block_until_ready(out["rew"])
        return out["rew"]

    for name, batch, note in (
        ("h2d_vector", vec_np, "ベクトルバッチをデバイスへ"),
        ("h2d_image32", img32_np, "32x32 を含むバッチをデバイスへ"),
        ("h2d_image64", img64_np, "64x64 を含むバッチをデバイスへ"),
    ):
        compile_ms, stats = _time_calls(lambda b=batch: h2d(b), N_WARM, N_ITER)
        add(name, stats, note, compile_ms)

    batch = batch_to_jax(vec_np)
    # 以降のデバイス計測は、このベクトルバッチを使い回す。
    # オプティマイザ状態は計測のたびに更新される。時間の比較が目的。

    print("世界モデル", flush=True)

    def wm_wait_loss():
        nonlocal agent, wm_state
        agent, wm_state, loss, _metrics = wm_step(agent, wm_state, batch, next_key())
        jax.block_until_ready(loss)
        return loss

    compile_ms, stats = _time_calls(wm_wait_loss, N_WARM, N_ITER)
    add("wm_step_sync_loss", stats, "JIT 済み更新。loss の完了だけ待つ", compile_ms)

    def wm_float_metrics():
        nonlocal agent, wm_state
        agent, wm_state, loss, metrics = wm_step(agent, wm_state, batch, next_key())
        return {k: float(v) for k, v in metrics.items()}

    t0 = time.perf_counter()
    wm_float_metrics()
    compile_ms = (time.perf_counter() - t0) * 1e3
    for _ in range(1):
        wm_float_metrics()
    samples = []
    for _ in range(N_ITER):
        t0 = time.perf_counter()
        wm_float_metrics()
        samples.append(time.perf_counter() - t0)
    add("wm_step_float_metrics", _stats(samples), "今のループ。metrics を毎回 float にする", compile_ms)

    def wm_queued():
        nonlocal agent, wm_state
        loss = None
        for _ in range(N_QUEUE):
            agent, wm_state, loss, _metrics = wm_step(
                agent, wm_state, batch, next_key()
            )
        jax.block_until_ready(loss)
        return loss

    t0 = time.perf_counter()
    jax.block_until_ready(wm_queued())
    for _ in range(3):
        jax.block_until_ready(wm_queued())
    samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        jax.block_until_ready(wm_queued())
        samples.append((time.perf_counter() - t0) / N_QUEUE)
    add("wm_step_queued", _stats(samples), f"{N_QUEUE} 回積んで最後に1回待つ。1回あたり")

    print("方策モード（make_joint_step）", flush=True)
    for name, over, note in (
        ("joint_step_all_starts", {}, "想像の開始状態は全時刻（imag_last 0、DreamerV3 の既定）"),
        ("joint_step_last_start", {"actor_critic.imag_last": 1}, "開始状態は系列の末尾 1 個"),
        ("joint_step_repval", {"actor_critic.repval": True}, "repval あり"),
    ):
        cfg_j = config.update(over)
        agent_j = Agent.create(obs_space, act_space, cfg_j, jax.random.PRNGKey(0))
        params_j = eqx.filter(agent_j, eqx.is_inexact_array)
        wo, po, jstep = make_joint_step(cfg_j)
        state = {"agent": agent_j, "w": wo.init(params_j), "p": po.init(params_j)}

        def joint_wait(state=state, jstep=jstep):
            state["agent"], state["w"], state["p"], loss, _m = jstep(
                state["agent"], state["w"], state["p"], batch, next_key()
            )
            jax.block_until_ready(loss)
            return loss

        compile_ms, stats = _time_calls(joint_wait, N_WARM, N_ITER)
        add(name, stats, note, compile_ms)

    report = {
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "batch": BATCH,
        "seq_len": SEQ_LEN,
        "horizon": config.horizon,
        "rows": rows,
    }
    text = json.dumps(report, indent=2)
    print(text)
    out = "/workspace/models/active_inference/experiments/bench_update_breakdown.json"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
