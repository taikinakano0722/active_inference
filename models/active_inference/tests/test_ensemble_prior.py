"""計器のランダムな事前関数とブートストラップ（Osband et al. 2018）。

- 既定（prior_scale=0、bootstrap_keep=1）では今までと同じ計器になる。
- 事前関数 p_k は学習で変わらない。
- 学習した入力では予測がそろい、学習していない入力では食い違いが残る。
- ブートストラップのマスクは遷移ごとに固定される。
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from active_inference.agent import Agent
from active_inference.components.ensemble import EnsembleHead
from active_inference.config import make_config
from active_inference.efe.param_ig import param_ig_from_prediction
from active_inference.envs.info_grid import InfoGridEnv
from active_inference.spaces import action_dim
from active_inference.replay_buffer import ReplayBuffer, StreamReplayBuffer
from active_inference.train import train

S, C, IN = 3, 4, 4


def _head(latent, prior_scale, key=3, size=6):
    return EnsembleHead(
        in_dim=IN, stoch_dim=S, latent=latent, classes=C, size=size, units=32, layers=2,
        prior_scale=prior_scale, key=jax.random.PRNGKey(key),
    )


def _targets(latent, n):
    if latent == "categorical":
        t = jnp.log(jax.nn.one_hot(jnp.arange(S) % C, C) * 0.97 + 0.03 / C).reshape(-1)
        return jnp.broadcast_to(t, (n, S * C))
    return jnp.broadcast_to(jnp.concatenate([jnp.ones(S), jnp.full((S,), 0.1)]), (n, 2 * S))


def _train(head, xs, targets, steps=400):
    opt = optax.adam(3e-3)
    state = opt.init(eqx.filter(head, eqx.is_inexact_array))

    @eqx.filter_jit
    def step(head, state):
        loss_fn = lambda h: jax.vmap(h.loss)(xs, targets).mean()
        grads = eqx.filter_grad(loss_fn)(head)
        updates, state = opt.update(grads, state, eqx.filter(head, eqx.is_inexact_array))
        return eqx.apply_updates(head, updates), state

    for _ in range(steps):
        head, state = step(head, state)
    return head


def _ig(head, x, latent):
    kind = "bald_cat" if latent == "categorical" else "jrd"
    return float(param_ig_from_prediction(kind, head.predict(x), jax.random.PRNGKey(6)))


def _leaves_equal(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    return len(la) == len(lb) and all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, lb))


@pytest.mark.parametrize("latent", ["categorical", "gaussian"])
def test_default_is_unchanged(latent):
    """prior_scale=0 なら priors は None で、members と予測は引数なしのときと同じ。"""
    base = EnsembleHead(in_dim=IN, stoch_dim=S, latent=latent, classes=C, size=4, units=16, layers=2,
                        key=jax.random.PRNGKey(0))
    off = EnsembleHead(in_dim=IN, stoch_dim=S, latent=latent, classes=C, size=4, units=16, layers=2,
                       prior_scale=0.0, key=jax.random.PRNGKey(0))
    on = EnsembleHead(in_dim=IN, stoch_dim=S, latent=latent, classes=C, size=4, units=16, layers=2,
                      prior_scale=3.0, key=jax.random.PRNGKey(0))
    assert off.priors is None
    assert _leaves_equal(base, off)
    # 事前関数を足しても members の初期値は変わらない（キーの使い方を変えていない）
    assert _leaves_equal(base.members, on.members)
    x = jnp.linspace(-1, 1, IN)
    for k in base.predict(x):
        np.testing.assert_array_equal(base.predict(x)[k], off.predict(x)[k])


def test_gaussian_prior_only_shifts_mean():
    head = _head("gaussian", 3.0)
    x = jnp.linspace(-1, 1, IN)
    no_prior = eqx.tree_at(lambda h: h.priors, head, replace_fn=lambda p: jax.tree.map(jnp.zeros_like, p))
    np.testing.assert_allclose(head.predict(x)["std"], no_prior.predict(x)["std"], rtol=1e-6)
    assert not np.allclose(head.predict(x)["mean"], no_prior.predict(x)["mean"])


@pytest.mark.parametrize("latent", ["categorical", "gaussian"])
def test_prior_is_fixed_and_keeps_disagreement_on_untried_action(latent):
    """入力 = [特徴, 行動の one-hot]。最後の行動だけ学習に出さない（バンディットの未試行の腕と同じ形）。

    事前関数 p_k は学習で変わらない。学習した入力では予測がそろい、
    試していない行動では、β>0 のほうが食い違いが大きく残る。
    ガウスの JRD は β=0 でも大きく出る（外挿で平均がずれる）ので、β>0 で下がらないことだけを見る。
    """
    A, F = 4, 2
    rng = np.random.default_rng(0)
    feat = rng.normal(0, 0.3, size=(96, F)).astype(np.float32)
    acts = np.eye(A, dtype=np.float32)[rng.integers(0, A - 1, 96)]
    xs = jnp.asarray(np.concatenate([feat, acts], 1))
    targets = _targets(latent, 96)
    untried = jnp.concatenate([xs[0, :F], jnp.eye(A)[A - 1]])
    res = {}
    for beta in (0.0, 3.0):
        head0 = EnsembleHead(in_dim=F + A, stoch_dim=S, latent=latent, classes=C, size=6, units=32,
                             layers=2, prior_scale=beta, key=jax.random.PRNGKey(3))
        head = _train(head0, xs, targets)
        if beta > 0:
            assert _leaves_equal(head0.priors, head.priors), "事前関数が学習で変わった"
            assert not _leaves_equal(head0.members, head.members)
        res[beta] = (_ig(head, xs[0], latent), _ig(head, untried, latent))
    seen3, untried3 = res[3.0]
    assert seen3 < 0.1 * untried3, res
    if latent == "categorical":
        assert untried3 > 4.0 * res[0.0][1], res  # 実測は約 8 倍
    else:
        assert untried3 >= res[0.0][1], res


def test_replay_sid_is_stable_and_unique():
    buf = ReplayBuffer(capacity=2)
    for n in (5, 6, 7):
        buf.add_episode({
            "obs": {"x": [np.zeros(1, np.float32)] * (n + 1)},
            "act": {"a": [np.zeros(1, np.float32)] * n},
            "rew": [0.0] * n,
            "done": [False] * (n - 1) + [True],
        })
    b = buf.sample_paths(64, 3, np.random.default_rng(0))
    sid = b["sid"]
    assert sid.shape == (64, 4)
    # 観測の数で番号を振る（5 歩なら 6 個）。最初のエピソード（sid 0..5）は容量で捨てたので出てこない。残りは 6..20
    assert sid.min() >= 6 and sid.max() <= 20
    assert np.all(np.diff(sid, axis=1) == 1)

    sbuf = StreamReplayBuffer(capacity=10)
    for t in range(15):
        o = {"x": np.full(1, t, np.float32)}
        sbuf.add_step(o, {"a": np.zeros(1, np.float32)}, 0.0, False, t == 0, o)
    b = sbuf.sample_paths(32, 4, np.random.default_rng(0))
    # 観測は o_0 と行動後の 15 個で 16 個。o_0 以外の番号は観測に書いた t + 1（捨てても振り直さない）
    np.testing.assert_array_equal(b["sid"], b["obs"]["x"][:, :, 0].astype(np.int64) + 1)


def test_agent_training_with_rpf_boot():
    """世界モデルと一緒に学習しても事前関数は変わらず、マスクの割合は約 0.5。"""
    cfg = make_config("max_discrete", "tiny", "rpf_boot", n_rounds=2, random_episodes=3,
                      collect_episodes=1, seq_len=4, **{"ensemble.size": 4})
    env = InfoGridEnv(mode="reward", seed=0, max_steps=8)
    agent0 = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    assert agent0.ensemble.priors is not None
    logs = []
    agent = train(env, cfg, agent=agent0, logger=lambda step, m: logs.append(m))
    assert logs
    assert _leaves_equal(agent0.ensemble.priors, agent.ensemble.priors)
    assert not _leaves_equal(agent0.ensemble.members, agent.ensemble.members)
    fracs = [m["ensemble/mask_frac"] for m in logs if "ensemble/mask_frac" in m]
    assert fracs and all(0.2 < f < 0.8 for f in fracs), fracs
    for m in logs:
        for k, v in m.items():
            assert np.isfinite(v), (k, v)


def test_bootstrap_mask_is_fixed_per_sid():
    """同じ sid には、別の更新でも同じマスクが出る（損失が同じ値になる）。"""
    from active_inference.agent import _aux_losses

    cfg = make_config("max_discrete", "tiny", "boot", **{"ensemble.size": 4})
    env = InfoGridEnv(mode="reward", seed=0, max_steps=8)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    B, T = 2, 5
    rssm = agent.rssm
    init = rssm.initial()
    outs = {
        "deter": jnp.broadcast_to(init["deter"], (B, T) + init["deter"].shape) + 0.1,
        "stoch": jnp.broadcast_to(init["stoch"], (B, T) + init["stoch"].shape),
        "post_stats": jax.random.normal(jax.random.PRNGKey(1), (B, T, rssm.stoch_dim * rssm.stoch_classes)),
    }
    adim = agent.ensemble.members.layers[0].weight.shape[-1] - rssm.feature(init).shape[-1]
    actions = jax.random.normal(jax.random.PRNGKey(2), (B, T, adim))
    reset = jnp.zeros((B, T), bool)
    sid = jnp.arange(B * T, dtype=jnp.uint32).reshape(B, T)
    a, ma = _aux_losses(agent, outs, actions, None, reset, cfg, jax.random.PRNGKey(3), sid)
    b, mb = _aux_losses(agent, outs, actions, None, reset, cfg, jax.random.PRNGKey(4), sid)
    assert float(a) == float(b)
    c, _ = _aux_losses(agent, outs, actions, None, reset, cfg, jax.random.PRNGKey(3), sid + 1000)
    assert float(a) != float(c)
    with pytest.raises(ValueError):
        _aux_losses(agent, outs, actions, None, reset, cfg, jax.random.PRNGKey(3), None)


@pytest.mark.parametrize("over", [
    {"efe.param_ig": "mc_dropout", "ensemble.prior_scale": 1.0},
    {"efe.param_ig": "mc_dropout", "ensemble.bootstrap_keep": 0.5},
    {"ensemble.prior_scale": -1.0},
    {"ensemble.bootstrap_keep": 0.0},
    {"ensemble.inputs": "stoch"},
])
def test_config_validation(over):
    with pytest.raises(ValueError):
        make_config("max_discrete", "tiny", **over)


@pytest.mark.parametrize("param_ig", ["bald_cat", "mc_dropout"])
def test_deter_inputs_ignore_z(param_ig):
    """ensemble.inputs=deter では計器の入力が [h, a] になり、z を変えても予測も param_ig も変わらない。"""
    from active_inference.efe.core import EFESettings, ensemble_input, param_ig_step

    presets = ["ens_deter", "rpf"] if param_ig == "bald_cat" else ["ens_deter"]
    cfg = make_config("max_discrete", "tiny", *presets, **{"efe.param_ig": param_ig})
    env = InfoGridEnv(mode="reward", seed=0, max_steps=8)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    rssm = agent.rssm
    st = rssm.initial()
    st = {"deter": st["deter"] + 0.3, "stoch": st["stoch"]}
    st2 = {"deter": st["deter"], "stoch": jax.random.normal(jax.random.PRNGKey(5), st["stoch"].shape)}
    a = jnp.zeros(action_dim(agent.act_space)).at[0].set(1.0)
    x = ensemble_input(rssm, st, a, agent.ensemble.inputs)
    assert x.shape[-1] == rssm.deter_dim + a.shape[-1]
    assert jnp.array_equal(x, ensemble_input(rssm, st2, a, agent.ensemble.inputs))
    settings = EFESettings.from_config(cfg)
    k = jax.random.PRNGKey(7)
    assert float(param_ig_step(agent, st, a, settings, k)) == float(param_ig_step(agent, st2, a, settings, k))


def test_feat_inputs_default_uses_z():
    """既定（feat）では入力に z が入る（今までと同じ）。"""
    from active_inference.efe.core import ensemble_input

    cfg = make_config("max_discrete", "tiny")
    assert cfg.ensemble.inputs == "feat"
    env = InfoGridEnv(mode="reward", seed=0, max_steps=8)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    st = agent.rssm.initial()
    a = jnp.zeros(action_dim(agent.act_space)).at[0].set(1.0)
    assert ensemble_input(agent.rssm, st, a, agent.ensemble.inputs).shape[-1] == agent.rssm.feature(st).shape[-1] + a.shape[-1]
