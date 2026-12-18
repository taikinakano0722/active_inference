"""パラメータの項が効くかを確かめる設定（reports/2026-12-11_param_ig_explore）。

- run.pretrain=arms: 最初の収集で指定した腕だけを引く（analytic/scripted.make_subset_policy）。oracle にも同じ 1 周目を見せる
- bandit_one: 1 回で終わるバンディット（量は歩数）。laplace.refit_every
- efe.prag_source=laplace: param_ig と独立に、実用項をラプラスの事後平均にする（CombinedParamSource）
- run.log_steps（steps.csv）と run.log_arm_values（arm_values.csv）
"""

from __future__ import annotations

import csv
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, _PartsWithAux, arm_values
from active_inference.analytic.oracle import run_oracle_schedule
from active_inference.analytic.scripted import make_subset_policy, parse_arms
from active_inference.components.laplace import laplace_features, laplace_mean
from active_inference.config import make_config
from active_inference.efe import EFESettings
from active_inference.efe.core import ensemble_input, imagine_step
from active_inference.efe.param_source import CombinedParamSource, LaplaceParamSource, make_param_source
from active_inference.envs.bandit import GaussianBandit
from active_inference.train import collection_schedule, main, make_env, train

SMALL = {"env.bandit.length": 12, "n_rounds": 2, "random_episodes": 1, "collect_episodes": 1, "train_ratio": 8.0}
ONE = {  # 1 回で終わる版の小さな量
    "env.bandit.length": 1, "n_rounds": 2, "random_episodes": 0, "random_steps": 20,
    "collect_episodes": 0, "collect_steps": 12, "train_ratio": 8.0,
}


def _cfg(*presets, base=SMALL, **over):
    return make_config("bandit", "tiny", "terms_param", *presets, **{**base, **over})


# --- 最初に触れる腕の限定 ---------------------------------------------------------------------


def test_subset_policy_counts_and_reproducible():
    env = GaussianBandit(length=100, seed=0)
    arms = []
    for seed in (3, 3):
        pol = make_subset_policy(env, "1,3", seed)
        out = [int(np.argmax(pol(None, {})[1]["action"])) for _ in range(10)]
        arms.append(out)
    assert arms[0] == arms[1]
    assert Counter(arms[0]) == {1: 5, 3: 5}
    assert parse_arms("0, 2,12") == [0, 2, 12]


def test_subset_policy_validation():
    env = GaussianBandit(length=10, seed=0)
    with pytest.raises(ValueError, match="0〜4"):
        make_subset_policy(env, "0,7", 0)
    with pytest.raises(ValueError, match="pretrain_arms"):
        make_config("bandit", "tiny", **{"run.pretrain": "arms"})
    with pytest.raises(ValueError, match="バンディット専用"):
        make_config("tmaze", "tiny", **{"run.pretrain": "arms", "run.pretrain_arms": "0"})


def test_model_pretrain_uses_only_listed_arms():
    cfg = _cfg(**{"run.pretrain": "arms", "run.pretrain_arms": "0,2", "random_episodes": 0, "random_steps": 8})
    env = make_env(cfg)
    seen = []
    train(env, cfg, callbacks=[seen.append])
    acted = [t for t in seen if not t["is_last"] and np.any(t["action"])]
    first = [int(np.argmax(t["action"])) for t in acted[:8]]
    assert Counter(first) == {0: 4, 2: 4}
    assert all(not any(k.startswith("efe/") for k in t) for t in acted[:8])
    assert any(k.startswith("efe/") for k in acted[8])


def test_oracle_sees_pretrain_then_acts():
    """1 周目は指定の腕を見るだけ（回数が事後に入る）、2 周目以降は oracle が行動する。"""
    over = {"run.agent": "oracle", "run.pretrain": "arms", "run.pretrain_arms": "0,1",
            "random_episodes": 0, "random_steps": 6, "n_rounds": 1}
    cfg = _cfg(**over)
    env = make_env(cfg)
    oracle = run_oracle_schedule(env, cfg)
    sd2 = env.stds**2
    counts = sd2 * (1 / oracle.v - 1 / cfg.oracle.prior_var)
    np.testing.assert_allclose(counts, [3, 3, 0, 0, 0], atol=1e-6)

    cfg2 = _cfg(**{**over, "n_rounds": 2})
    env2 = make_env(cfg2)
    seen = []
    run_oracle_schedule(env2, cfg2, callbacks=[seen.append])
    acted = [t for t in seen if not t["is_last"] and np.any(t["action"])]
    assert all("oracle/g" not in t for t in acted[:6])
    assert all("oracle/g" in t for t in acted[6:]) and len(acted) > 6


def test_collection_schedule_matches_rounds():
    cfg = _cfg(base=ONE)
    assert collection_schedule(cfg) == [(0, 20), (0, 12)]


# --- 1 回で終わる版 ----------------------------------------------------------------------------


def test_bandit_one_laplace_counts_every_transition():
    cfg = _cfg("laplace", base=ONE, **{"laplace.noise": 0.25})
    env = make_env(cfg)
    src = make_param_source(env, cfg)
    seen = []
    train(env, cfg, callbacks=[seen.append], param_source=src)
    n_trans = sum(1 for t in seen if t["is_last"])  # 1 エピソード 1 遷移
    assert n_trans == 32
    # 最後の refit（リプレイ全体）のあとに、モデルが行動した歩を observe で足す。どちらも遷移を 1 回ずつ数える。
    assert 20 <= src.post.n <= n_trans
    assert src.n_refit > 0

    cfg_every = _cfg("laplace", base=ONE, **{"laplace.noise": 0.25, "laplace.refit_every": 10})
    src2 = make_param_source(make_env(cfg_every), cfg_every)
    train(make_env(cfg_every), cfg_every, param_source=src2)
    assert 0 < src2.n_refit < src.n_refit


def test_replay_features_one_per_transition():
    """1 回で終わる版のリプレイから、各遷移 (s0, a0) → r1 をちょうど 1 回拾う。"""
    from active_inference.efe.param_source import replay_features
    from active_inference.replay_buffer import StreamReplayBuffer

    cfg = _cfg("laplace", base=ONE, **{"laplace.noise": 0.25})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    buf = StreamReplayBuffer(capacity=1000)
    rews = []
    for i in range(7):
        r = float(i)
        rews.append(r)
        a = {"action": np.eye(env.k, dtype=np.float32)[i % env.k]}
        buf.add_step({"value": np.zeros(1, np.float32)}, a, r, True, True, {"value": np.array([r], np.float32)})
    phi, r = replay_features(agent, buf, cfg, jax.random.PRNGKey(0))
    assert phi.shape[0] == 7
    np.testing.assert_allclose(np.sort(r), np.sort(rews))


# --- 実用項にラプラスの事後平均（param_ig と独立） -----------------------------------------------


def test_prag_laplace_with_oracle_count():
    cfg = _cfg(**{"efe.param_ig": "oracle_count", "efe.prag_source": "laplace", "laplace.noise": 0.25})
    env = make_env(cfg)
    src = make_param_source(env, cfg)
    assert isinstance(src, CombinedParamSource)
    assert any(isinstance(s, LaplaceParamSource) for s in src.sources)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    aux = src.aux(agent)
    assert {"table", "cov", "mean", "noise"} <= set(aux)
    aux = {**aux, "mean": jnp.linspace(-1, 1, aux["mean"].shape[0])}
    state, action = agent.rssm.initial(), jax.nn.one_hot(1, env.k)
    _, terms = imagine_step(_PartsWithAux(agent, aux), state, action, EFESettings.from_config(cfg), jax.random.PRNGKey(1))
    phi = laplace_features(None, ensemble_input(agent.rssm, state, action, "feat"))
    np.testing.assert_allclose(float(terms.prag), float(laplace_mean(phi, aux)), rtol=1e-5)
    np.testing.assert_allclose(float(terms.param_ig), float(aux["table"][1]), rtol=1e-6)
    # 学習も回る
    train(env, cfg, param_source=src)


def test_prag_laplace_validation():
    with pytest.raises(ValueError, match="stream"):
        _cfg(**{"efe.prag_source": "laplace", "replay_mode": "episode"})
    cfg = _cfg(**{"efe.prag_source": "laplace", "efe.param_weight": 0.0})
    assert isinstance(make_param_source(make_env(cfg), cfg), LaplaceParamSource)


# --- 記録 ----------------------------------------------------------------------------------------


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_cli_writes_steps_and_arm_values(tmp_path):
    logdir = tmp_path / "run"
    main([
        "--configs", "bandit", "tiny", "terms_prag", "--logdir", str(logdir),
        "--env.bandit.length", "1", "--n_rounds", "2", "--random_episodes", "0", "--random_steps", "6",
        "--collect_episodes", "0", "--collect_steps", "5", "--train_ratio", "8",
        "--run.pretrain", "arms", "--run.pretrain_arms", "0,1",
        "--run.log_steps", "True", "--run.log_arm_values", "True",
    ])
    rows = _read_csv(logdir / "steps.csv")
    assert list(rows[0]) == ["step", "episode", "mode", "actor", "arm", "regret", "model_param_ig", "oracle_param_ig"]
    evals = [r for r in rows if r["mode"] == "eval"]  # tiny は評価のエピソードがある
    rows = [r for r in rows if r["mode"] == "train"]
    assert len(rows) == 11 and all(r["actor"] == "model" for r in evals)
    assert [r["actor"] for r in rows[:6]] == ["pre"] * 6 and all(r["actor"] == "model" for r in rows[6:])
    assert {r["arm"] for r in rows[:6]} == {"0", "1"}
    assert all(r["regret"] != "" for r in rows)
    vals = _read_csv(logdir / "arm_values.csv")
    assert len(vals) == 2 * 5  # 2 周 × 5 腕
    assert all(np.isfinite(float(v["prag"])) for v in vals)


def test_cli_oracle_with_pretrain_writes_steps(tmp_path):
    logdir = tmp_path / "oracle"
    main([
        "--configs", "bandit", "tiny", "terms_param", "--logdir", str(logdir), "--run.agent", "oracle",
        "--env.bandit.length", "1", "--n_rounds", "2", "--random_episodes", "0", "--random_steps", "6",
        "--collect_episodes", "0", "--collect_steps", "5",
        "--run.pretrain", "arms", "--run.pretrain_arms", "0,1", "--run.log_steps", "True",
    ])
    rows = [r for r in _read_csv(logdir / "steps.csv") if r["mode"] == "train"]
    assert len(rows) == 11
    assert [r["actor"] for r in rows] == ["pre"] * 6 + ["oracle"] * 5
    assert all(r["oracle_param_ig"] != "" for r in rows)


def test_arm_values_param_ig_is_oracle_table():
    cfg = _cfg(**{"efe.param_ig": "oracle_count"})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    src = make_param_source(env, cfg)
    for a in [0, 0, 0, 2]:
        src.on_step({"action": np.eye(env.k, dtype=np.float32)[a], "is_last": False})
    obs = {k: jnp.asarray(v.zeros()) for k, v in env.obs_space.items()}
    obs["is_first"] = jnp.asarray(True)
    vals = arm_values(agent, obs, env.k, cfg, jax.random.PRNGKey(0), src.aux(agent))
    assert vals["prag"].shape == (env.k,)
    np.testing.assert_allclose(np.asarray(vals["param_ig"]), src.table(), rtol=1e-5)
