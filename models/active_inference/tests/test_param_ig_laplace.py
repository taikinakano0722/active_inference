"""報酬を当てる計器（reports/2026-12-11_param_ig_laplace）。

- efe.param_ig=laplace: 報酬のベイズ線形回帰（最終層のラプラス近似）。components/laplace.py、efe/param_source.py
- ensemble.target=reward と efe.param_ig=gauss_ig: アンサンブル・MC Dropout の報酬版
- efe.prag_source=instrument: 実用項を計器の予測平均にする
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, _PartsWithAux
from active_inference.analytic.param_table import OracleParamTable
from active_inference.components.laplace import BayesLinear, laplace_features, laplace_mean
from active_inference.config import make_config
from active_inference.efe import EFESettings
from active_inference.efe.core import ensemble_input, imagine_step
from active_inference.efe.param_ig import gauss_ig, opax_reward
from active_inference.efe.param_source import LaplaceParamSource, make_param_source
from active_inference.envs.bandit import GaussianBandit
from active_inference.replay_buffer import StreamReplayBuffer
from active_inference.train import make_env, train

# --- BayesLinear ------------------------------------------------------------------------------


def test_onehot_features_match_oracle_table():
    """φ = 腕の one-hot、s² = prior_var、σ² が真の値なら、IG は oracle_count の表と一致する。"""
    k, sigma = 5, 0.5
    env = GaussianBandit(means=[0.0, 0.2, 0.4, 0.6, 0.8], stds=[sigma] * k, length=50, seed=0)
    cfg = make_config("bandit", "tiny", **{"oracle.prior_var": 1.0})
    table = OracleParamTable(env, cfg)
    rng = np.random.default_rng(0)
    arms = rng.integers(0, k, size=60)
    arms[:3] = 0  # 回数に偏りを作る
    for a in arms:
        table.on_step({"action": np.eye(k, dtype=np.float32)[a], "is_last": False})
    post = BayesLinear(k, prior_var=1.0, noise=sigma**2)
    post.refit(np.eye(k)[arms], rng.normal(size=len(arms)))
    np.testing.assert_allclose(post.ig(np.eye(k)), table.table(), rtol=1e-5)


def test_add_matches_refit():
    rng = np.random.default_rng(1)
    phi = rng.normal(size=(30, 6))
    phi /= np.linalg.norm(phi, axis=1, keepdims=True)  # ‖φ‖ を一定にして s² を同じにする
    r = rng.normal(size=30)
    a = BayesLinear(6, prior_var=2.0, noise=0.3)
    a.refit(phi[:20], r[:20])
    for p, y in zip(phi[20:], r[20:]):
        a.add(p, y)
    b = BayesLinear(6, prior_var=2.0, noise=0.3)
    b.refit(phi, r)
    np.testing.assert_allclose(a.cov, b.cov, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(a.mean, b.mean, rtol=1e-8, atol=1e-10)


def test_auto_noise_recovers_sigma():
    rng = np.random.default_rng(2)
    arms = rng.integers(0, 5, size=2000)
    mu = np.linspace(0, 1, 5)
    r = mu[arms] + rng.normal(scale=0.5, size=len(arms))
    post = BayesLinear(6, prior_var=1.0, noise=0.0)
    post.refit(np.concatenate([np.eye(5)[arms], np.ones((len(arms), 1))], 1), r)
    assert post.sigma2 == pytest.approx(0.25, rel=0.1)
    np.testing.assert_allclose(post.mean[:5] + post.mean[5], mu, atol=0.1)


# --- StreamReplayBuffer.windows ----------------------------------------------------------------


def test_windows_cover_each_transition_once():
    buf = StreamReplayBuffer()
    rng = np.random.default_rng(0)
    for ep in range(3):
        n = int(rng.integers(3, 9))
        for t in range(n):
            buf.add_step({"value": np.array([t], np.float32)}, {"arm": np.eye(2, dtype=np.float32)[t % 2]},
                         float(t), t == n - 1, t == 0, {"value": np.array([t + 1], np.float32)})
    win = buf.windows(4)
    assert win["reset"][:, 0].all()
    sids = win["sid"][:, 1:][win["mask"][:, 1:]]
    assert sorted(sids.tolist()) == list(range(1, len(buf)))  # 遷移 t = 1 … len−1 がちょうど 1 回
    # reset で除く時刻（エピソードの先頭 o_0）は is_first と一致する
    first = np.asarray(buf._is_first)
    keep = (~win["reset"][:, 1:]) & win["mask"][:, 1:]
    assert sorted(win["sid"][:, 1:][keep].tolist()) == [t for t in range(1, len(buf)) if not first[t]]


# --- gauss_ig と報酬版のアンサンブル ---------------------------------------------------------


def test_gauss_ig_closed_form_and_half_of_opax():
    rng = np.random.default_rng(3)
    mean = jnp.asarray(rng.normal(size=(5, 3)), jnp.float32)
    std = jnp.asarray(rng.uniform(0.3, 1.0, size=(5, 3)), jnp.float32)
    expect = 0.5 * np.sum(np.log1p(np.var(np.asarray(mean), 0) / np.mean(np.asarray(std) ** 2, 0)))
    np.testing.assert_allclose(float(gauss_ig(mean, std)), expect, rtol=1e-4)
    np.testing.assert_allclose(float(gauss_ig(mean, std)), 0.5 * float(opax_reward(mean, std)), rtol=1e-4)


def _bandit(*presets, **over):
    base = dict(n_rounds=2, random_episodes=1, collect_episodes=1, train_ratio=8.0)
    base.update(over)
    return make_config("bandit", "tiny", "terms_param", *presets, **{"env.bandit.length": 12}, **base)


def test_reward_ensemble_predicts_reward_and_nll():
    cfg = _bandit("ens_reward")
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    ens = agent.ensemble
    assert ens.target == "reward" and ens.latent == "gaussian" and ens.stoch_dim == 1
    x = ensemble_input(agent.rssm, agent.rssm.initial(), jax.nn.one_hot(1, env.k), ens.inputs)
    pred = ens.predict(x)
    assert pred["mean"].shape == (ens.size, 1)
    r = 0.7
    nll = -jax.scipy.stats.norm.logpdf(r, pred["mean"][:, 0], pred["std"][:, 0])
    np.testing.assert_allclose(np.asarray(ens.member_loss(x, jnp.asarray([r, 0.0]))), np.asarray(nll), rtol=1e-5)


def test_config_validation_for_reward_instruments():
    with pytest.raises(ValueError, match="カテゴリ"):
        _bandit(**{"ensemble.target": "reward"})  # terms_param は bald_cat
    with pytest.raises(ValueError, match="gauss_ig"):
        _bandit(**{"efe.param_ig": "gauss_ig"})  # カテゴリ潜在の z' 版
    with pytest.raises(ValueError, match="prag_source"):
        _bandit(**{"efe.prag_source": "instrument"})
    with pytest.raises(ValueError, match="stream"):
        _bandit("laplace", replay_mode="episode")


# --- prag_source=instrument --------------------------------------------------------------------


def test_prag_source_instrument_uses_posterior_mean():
    cfg = _bandit("laplace", **{"efe.prag_source": "instrument"})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    src = make_param_source(env, cfg)
    assert isinstance(src, LaplaceParamSource)
    aux = src.aux(agent)
    dim = aux["mean"].shape[0]
    aux = {**aux, "mean": jnp.linspace(-1, 1, dim)}
    parts = _PartsWithAux(agent, aux)
    settings = EFESettings.from_config(cfg)
    state, action = agent.rssm.initial(), jax.nn.one_hot(2, env.k)
    _, terms = imagine_step(parts, state, action, settings, jax.random.PRNGKey(1))
    phi = laplace_features(None, ensemble_input(agent.rssm, state, action, "feat"))
    np.testing.assert_allclose(float(terms.prag), float(laplace_mean(phi, aux)), rtol=1e-5)


def test_prag_source_instrument_ensemble_mean():
    cfg = _bandit("ens_reward", **{"efe.prag_source": "instrument"})
    env = make_env(cfg)
    agent = Agent.create(env.obs_space, env.act_space, cfg, jax.random.PRNGKey(0))
    state, action = agent.rssm.initial(), jax.nn.one_hot(0, env.k)
    _, terms = imagine_step(agent, state, action, EFESettings.from_config(cfg), jax.random.PRNGKey(1))
    pred = agent.ensemble.predict(ensemble_input(agent.rssm, state, action, agent.ensemble.inputs))
    np.testing.assert_allclose(float(terms.prag), float(jnp.mean(pred["mean"])), rtol=1e-5)


# --- 学習が 1 周回るか ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "presets,over",
    [
        (("laplace",), {}),
        (("laplace_head",), {}),
        (("laplace",), {"efe.prag_source": "instrument", "laplace.noise": 0.25}),
        (("ens_reward",), {}),
        (("ens_reward", "rpf_boot"), {"efe.prag_source": "instrument", "ensemble.prior_scale": 1.0}),
        (("drop_reward",), {}),
    ],
)
def test_training_with_reward_instruments(presets, over):
    cfg = _bandit(*presets, **over)
    env = make_env(cfg)
    seen, logs = [], []
    src = make_param_source(env, cfg)
    train(env, cfg, callbacks=[seen.append], logger=lambda step, m: logs.append(m), param_source=src)
    vals = [float(t["efe/param_ig_first"]) for t in seen if "efe/param_ig_first" in t and not t["is_first"]]
    assert vals and all(np.isfinite(v) and v >= 0 for v in vals)
    for m in logs:
        for k, v in m.items():
            assert np.isfinite(v), (k, v)
    if cfg.efe.param_ig == "laplace":
        assert src.n_refit > 0 and src.post.n > 0
        assert any("laplace/noise" in m for m in logs)
        if cfg.laplace.features == "head":
            assert any("loss/laplace_head" in m for m in logs)


def test_laplace_ig_shrinks_for_pulled_arm():
    """モデルの方策で集めると、同じ腕を引くたびに observe でその腕の IG が下がる。"""
    cfg = _bandit("laplace", **{"laplace.noise": 0.25})
    env = make_env(cfg)
    src = make_param_source(env, cfg)
    agent = train(env, cfg, param_source=src)
    state = agent.rssm.initial()
    a = jax.nn.one_hot(0, env.k)
    from active_inference.efe.param_source import _step_phi

    phi = np.asarray(_step_phi(agent, state, a, "feat"))
    before = float(src.post.ig(phi))
    for _ in range(5):
        src.observe(agent, state, a, 0.3)
    assert float(src.post.ig(phi)) < before
