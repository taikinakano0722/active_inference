"""方策モードの actor-critic（planners/actor_critic.py と agent.py の joint_loss / make_joint_step）。

DreamerV3 の imag_loss / repl_loss / Normalize / SlowModel と同じ式か、各部品を設定で外せるかを確かめる。
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, joint_loss, make_joint_step
from active_inference.config import make_config
from active_inference.envs.point1d import Point1DEnv
from active_inference.planners.actor_critic import (
    init_stats,
    lambda_return,
    norm_init,
    norm_stats,
    norm_update,
    update_slow_critic,
)
from active_inference.replay_buffer import ReplayBuffer, StreamReplayBuffer
from active_inference.train import batch_to_jax

B, T = 2, 5


def _setup(**over):
    cfg = make_config("tiny", action_mode="policy", horizon=3, **over)
    env = Point1DEnv(discrete=True, max_steps=8, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    return cfg, env, agent


def _batch(env, seed=0, term_at=None):
    rng = np.random.default_rng(seed)
    obs = {k: jnp.asarray(rng.normal(size=(B, T + 1) + sp.shape), jnp.float32)
           for k, sp in env.obs_space.items() if not k.startswith(("reward", "is_", "log/"))}
    A = 3
    idx = rng.integers(0, A, size=(B, T + 1))
    act = {k: jnp.asarray(np.eye(A)[idx], jnp.float32).at[:, 0].set(0.0) for k in ["action"]}
    term = np.zeros((B, T + 1), bool)
    last = np.zeros((B, T + 1), bool)
    if term_at is not None:
        term[:, term_at] = True
        last[:, term_at] = True
    return {
        "obs": obs,
        "act": act,
        "rew": jnp.asarray(rng.normal(size=(B, T + 1)), jnp.float32).at[:, 0].set(0.0),
        "reset": jnp.zeros((B, T + 1), bool).at[:, 0].set(True),
        "last": jnp.asarray(last),
        "term": jnp.asarray(term),
    }


def _norm(tree):
    leaves = [x for x in jax.tree.leaves(eqx.filter(tree, eqx.is_inexact_array)) if x is not None]
    return float(sum(jnp.sum(jnp.square(x)) for x in leaves))


def _grads(agent, batch, cfg):
    return eqx.filter_grad(lambda a: joint_loss(a, batch, cfg, jax.random.PRNGKey(3))[0])(agent)


# --- 正規化・slow critic（DreamerV3 の Normalize / SlowModel と同じ式） ---------------------


class _NormCfg:
    def __init__(self, impl, rate=0.01, limit=1.0, perclo=5.0, perchi=95.0, debias=False):
        self.impl, self.rate, self.limit, self.perclo, self.perchi, self.debias = impl, rate, limit, perclo, perchi, debias


def test_norm_perc_matches_dreamerv3():
    cfg = _NormCfg("perc", rate=0.1, limit=1.0)
    x = jnp.arange(100.0)
    st = norm_update(norm_init(), x, cfg)
    lo, hi = 0.1 * np.percentile(np.arange(100.0), 5), 0.1 * np.percentile(np.arange(100.0), 95)
    off, scale = norm_stats(st, cfg)
    np.testing.assert_allclose([off, scale], [lo, max(1.0, hi - lo)], rtol=1e-5)


def test_norm_meanstd_debias_and_none():
    cfg = _NormCfg("meanstd", rate=0.1, limit=1e-8, debias=True)
    x = jnp.asarray([1.0, 3.0])
    st = norm_update(norm_init(), x, cfg)
    # 1 回の更新で corr = rate。偏り補正で生の平均と標準偏差に戻る。
    off, scale = norm_stats(st, cfg)
    np.testing.assert_allclose([off, scale], [2.0, 1.0], rtol=1e-5)
    none = _NormCfg("none")
    assert norm_stats(norm_update(norm_init(), x, none), none) == (0.0, 1.0)


def test_slow_critic_mixes_every_n_updates():
    cfg, _, agent = _setup(**{"actor_critic.slow_rate": 0.25, "actor_critic.slow_every": 2})
    critic = jax.tree.map(lambda x: x + 1.0 if eqx.is_inexact_array(x) else x, agent.critic)
    agent = eqx.tree_at(lambda a: a.critic, agent, critic)
    w = lambda a: float(a.slow_critic.mlp.layers[0].bias[0])  # noqa: E731
    c = float(agent.critic.mlp.layers[0].bias[0])
    s0 = w(agent)
    a1 = update_slow_critic(agent, cfg)  # count 0: 混ぜる
    np.testing.assert_allclose(w(a1), 0.75 * s0 + 0.25 * c, rtol=1e-6)
    a2 = update_slow_critic(a1, cfg)  # count 1: 混ぜない
    np.testing.assert_allclose(w(a2), w(a1), rtol=1e-6)
    assert int(a2.ac_stats["slow_count"]) == 2


# --- 部品とスイッチ ---------------------------------------------------------------


def test_parts_follow_switches():
    _, _, agent = _setup()
    assert agent.critic is not None and agent.slow_critic is not None and agent.con_head is not None
    assert set(agent.ac_stats) == {"retnorm", "valnorm", "advnorm", "slow_count"}
    _, _, agent = _setup(**{"actor_critic.slow_critic": False, "actor_critic.continuation": False})
    assert agent.slow_critic is None and agent.con_head is None
    cfg = make_config("tiny", action_mode="candidate")
    env = Point1DEnv(discrete=True, max_steps=8, seed=0)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    assert agent.critic is None and agent.con_head is None and agent.ac_stats is None


@pytest.mark.parametrize("over", [
    {},
    {"actor_critic.repval": True},
    {"actor_critic.continuation": False},
    {"actor_critic.contdisc": False},
    {"actor_critic.slow_critic": False},
    {"actor_critic.slowtar": True},
    {"actor_critic.repval": True, "actor_critic.repval_grad": False},
    {"actor_critic.repval": True, "actor_critic.repval_reward": "model"},
    {"actor_critic.imag_last": 2},
    {"actor_critic.ac_grads": True},
    {"actor_critic.critic_head": "normal"},
    {"actor_critic.retnorm.impl": "none", "actor_critic.valnorm.impl": "meanstd",
     "actor_critic.advnorm.impl": "perc"},
])
def test_joint_step_runs_with_each_switch(over):
    cfg, env, agent = _setup(**over)
    wm_opt, pol_opt, step = make_joint_step(cfg)
    params = eqx.filter(agent, eqx.is_inexact_array)
    wst, pst = wm_opt.init(params), pol_opt.init(params)
    batch = _batch(env, term_at=3)
    for i in range(2):
        agent, wst, pst, loss, m = step(agent, wst, pst, batch, jax.random.PRNGKey(i))
    assert np.isfinite(float(loss))
    assert all(np.isfinite(float(v)) for v in m.values())
    assert ("loss/repval" in m) == bool(cfg.actor_critic.repval)
    assert ("loss/con" in m) == bool(cfg.actor_critic.continuation)


def test_policy_grads_do_not_reach_world_model_without_ac_grads_and_repval_grad():
    """ac_grads と repval_grad が偽なら、世界モデルの勾配は世界モデルの損失だけから来る。"""
    over = {"actor_critic.ac_grads": False, "actor_critic.repval_grad": False}
    cfg, env, agent = _setup(**over)
    batch = _batch(env)
    g_all = _grads(agent, batch, cfg)
    off = make_config("tiny", action_mode="policy", horizon=3,
                      **{**over, "actor_critic.policy_scale": 0.0, "actor_critic.value_scale": 0.0,
                         "actor_critic.repval": False})
    g_wm = _grads(agent, batch, off)
    for name in ("encoder", "rssm", "obs_decoder", "reward_decoder"):
        a = jax.tree.leaves(eqx.filter(getattr(g_all, name), eqx.is_inexact_array))
        b = jax.tree.leaves(eqx.filter(getattr(g_wm, name), eqx.is_inexact_array))
        for x, y in zip(a, b):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=1e-6)
    assert _norm(g_all.policy) > 0 and _norm(g_all.critic) > 0
    assert _norm(g_wm.policy) == 0


@pytest.mark.parametrize("flag", ["actor_critic.ac_grads", "actor_critic.repval_grad"])
def test_grad_switches_open_path_to_world_model(flag):
    # twohot は出力層が 0 で始まり、初期値では入力へ勾配が出ない。ここでは normal で見る。
    base = {"actor_critic.ac_grads": False, "actor_critic.repval_grad": False,
            "actor_critic.critic_head": "normal", "actor_critic.repval": True}
    cfg0, env, agent = _setup(**base)
    cfg1 = make_config("tiny", action_mode="policy", horizon=3, **{**base, flag: True})
    batch = _batch(env)
    e0 = jax.tree.leaves(eqx.filter(_grads(agent, batch, cfg0).encoder, eqx.is_inexact_array))
    e1 = jax.tree.leaves(eqx.filter(_grads(agent, batch, cfg1).encoder, eqx.is_inexact_array))
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(e0, e1)) > 1e-7


def test_imag_last_sets_number_of_starts():
    cfg, env, agent = _setup(**{"actor_critic.imag_last": 2, "actor_critic.repval": False})
    _, (m, _) = joint_loss(agent, _batch(env), cfg, jax.random.PRNGKey(0))
    assert np.isfinite(float(m["loss/policy"]))
    # 全時刻（0）と 2 個で、想像の平均値が変わる（開始状態の集合が違う）。
    cfg_all = make_config("tiny", action_mode="policy", horizon=3, **{"actor_critic.repval": False})
    _, (m_all, _) = joint_loss(agent, _batch(env), cfg_all, jax.random.PRNGKey(0))
    assert float(m["ac/ret"]) != float(m_all["ac/ret"])


def test_continuation_head_target_uses_terminal_and_disc():
    cfg, env, agent = _setup(**{"actor_critic.disc": 0.9})
    # 出力が 0（σ=0.5）になるよう最終層を 0 にする。損失は −[y log 0.5 + (1−y) log 0.5] = log 2 で y に依らない。
    # 代わりに logit を大きくして、y=0.9 と y=0 で損失が違うことを見る。
    last = agent.con_head.mlp.layers[-1]
    head = eqx.tree_at(lambda h: (h.mlp.layers[-1].weight, h.mlp.layers[-1].bias), agent.con_head,
                       (jnp.zeros_like(last.weight), jnp.full_like(last.bias, 5.0)))
    agent = eqx.tree_at(lambda a: a.con_head, agent, head)
    from active_inference.agent import world_model_loss
    b = _batch(env)
    _, m0 = world_model_loss(agent, b["obs"], b["act"], b["rew"], b["reset"], cfg, jax.random.PRNGKey(0),
                             term=jnp.zeros_like(b["reset"]))
    y = 0.9
    expect0 = -(y * jax.nn.log_sigmoid(5.0) + (1 - y) * jax.nn.log_sigmoid(-5.0))
    np.testing.assert_allclose(float(m0["loss/con"]), float(expect0), rtol=1e-5)
    _, m1 = world_model_loss(agent, b["obs"], b["act"], b["rew"], b["reset"], cfg, jax.random.PRNGKey(0),
                             term=jnp.ones_like(b["reset"]))
    np.testing.assert_allclose(float(m1["loss/con"]), float(-jax.nn.log_sigmoid(-5.0)), rtol=1e-5)


def test_weight_without_continuation_is_disc_power():
    """継続ヘッドが無いとき、損失の重みは disc^k（DreamerV3 の contdisc=False で con=1 のとき）。"""
    cfg, env, agent = _setup(**{"actor_critic.continuation": False, "actor_critic.disc": 0.5,
                                "actor_critic.repval": False})
    _, (m, _) = joint_loss(agent, _batch(env), cfg, jax.random.PRNGKey(0))
    H = cfg.horizon
    np.testing.assert_allclose(float(m["ac/weight"]), np.mean(0.5 ** np.arange(H + 1)), rtol=1e-5)
    np.testing.assert_allclose(float(m["ac/con"]), 1.0)


def test_lambda_return_terminal_cuts_bootstrap():
    rew = jnp.asarray([[0.0, 1.0, 2.0, 3.0]])
    val = jnp.asarray([[10.0, 10.0, 10.0, 10.0]])
    term = jnp.asarray([[0.0, 0.0, 1.0, 0.0]])
    ret = lambda_return(jnp.zeros_like(term), term, rew, val, val, 0.9, 1.0)
    # 時刻 1 から: r_2 = 2 で終端なので、その先は足さない。
    np.testing.assert_allclose(np.asarray(ret[0, 1]), 2.0, rtol=1e-6)


# --- リプレイの is_last / is_terminal ---------------------------------------------


def _episode(T_, term_last):
    return {
        "obs": {"x": [np.full((1,), float(t), np.float32) for t in range(T_ + 1)]},
        "act": {"action": [np.ones((2,), np.float32) for _ in range(T_)]},
        "rew": [1.0] * T_,
        "done": [False] * (T_ - 1) + [True],
        "term": [False] * (T_ - 1) + [term_last],
    }


def test_episode_buffer_returns_last_and_term():
    buf = ReplayBuffer(capacity=10)
    buf.add_episode(_episode(3, True))
    b = buf.sample_paths(1, 3, np.random.default_rng(0))
    np.testing.assert_array_equal(b["last"][0], [False, False, False, True])
    np.testing.assert_array_equal(b["term"][0], [False, False, False, True])
    assert set(batch_to_jax(b)) >= {"last", "term"}


def test_stream_buffer_returns_last_and_term():
    buf = StreamReplayBuffer(capacity=100)
    for ep_i, term_last in enumerate([True, False]):
        ep = _episode(2, term_last)
        for t in range(2):
            buf.add_step({"x": ep["obs"]["x"][t]}, {"action": ep["act"]["action"][t]}, 1.0,
                         ep["done"][t], t == 0, {"x": ep["obs"]["x"][t + 1]}, term=ep["term"][t])
    # 観測は 3 + 3 個。1 本目の最後は終端、2 本目の最後は打ち切り。
    b = buf.sample_paths(1, 5, np.random.default_rng(0))
    np.testing.assert_array_equal(b["last"][0], [False, False, True, False, False, True])
    np.testing.assert_array_equal(b["term"][0], [False, False, True, False, False, False])
    np.testing.assert_array_equal(b["reset"][0], [True, False, False, True, False, False])


def test_init_stats_shape():
    st = init_stats()
    assert all(st[k].shape == (3,) for k in ("retnorm", "valnorm", "advnorm"))
