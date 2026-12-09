"""観測・報酬ヘッドの選択肢と unimix。"""

from __future__ import annotations

import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from active_inference.agent import Agent, make_wm_step
from active_inference.components.heads import DistSpec, ScalarHead, twohot_bins
from active_inference.components.latent import unimix_logits
from active_inference.config import make_config
from active_inference.envs.point1d import Point1DEnv
from active_inference.envs.point1d_image import Point1DImageEnv
from active_inference.rssm import RSSM
from active_inference.tests._envutil import reset, step as env_step

VECTOR = ["fixed_gauss", "learned_gauss", "binned_cat", "symlog_mse", "bernoulli"]
IMAGE = ["fixed_gauss", "learned_gauss", "binned_cat", "bernoulli"]


@pytest.mark.parametrize("kind", VECTOR + ["categorical"])
def test_dist_spec_methods(kind):
    d = 6
    spec = DistSpec(kind, d, classes=3 if kind == "categorical" else 0, bins=8)
    raw = jax.random.normal(jax.random.PRNGKey(0), (d * spec.outputs_per_dim,))
    dist = spec.make(raw)
    x = jnp.asarray([1, 0, 0, 0, 1, 0], jnp.float32) if kind == "categorical" else jnp.linspace(0.0, 0.9, d)
    for v in (dist.log_prob(x), dist.loss(x), dist.entropy()):
        assert v.shape == () and np.isfinite(float(v))
    assert dist.mean().shape == (d,)
    assert dist.mode().shape == (d,)
    assert dist.sample(jax.random.PRNGKey(1)).shape == (d,)


def test_fixed_gauss_matches_previous_decoder():
    """既定の fixed_gauss は、今までの MultivariateNormalDiag(平均, 1) と同じ対数尤度。"""
    mean = jnp.asarray([0.1, -0.3, 2.0])
    x = jnp.asarray([0.0, 0.5, 1.0])
    ours = DistSpec("fixed_gauss", 3).make(mean).log_prob(x)
    ref = distrax.MultivariateNormalDiag(mean, jnp.ones(3)).log_prob(x)
    np.testing.assert_allclose(float(ours), float(ref), rtol=1e-6)


def test_learned_gauss_std_bounds_and_beta_nll():
    spec = DistSpec("learned_gauss", 4, min_std=0.05, max_std=1.0, beta_nll=0.0)
    raw = jnp.concatenate([jnp.zeros(4), jnp.asarray([-50.0, 0.0, 3.0, 50.0])])
    dist = spec.make(raw.reshape(2, 4).T.reshape(-1))
    std = dist._std
    assert float(std.min()) >= 0.05 - 1e-6 and float(std.max()) <= 1.0 + 1e-6
    # β=0 なら loss = -log_prob
    x = jnp.ones(4)
    np.testing.assert_allclose(float(dist.loss(x)), float(-dist.log_prob(x)), rtol=1e-6)


def test_binned_cat_learns_a_bimodal_target():
    """binned_cat は 2 つの山（±0.8）を同時に表せる。平均は 0 付近、山の確率が高い。"""
    spec = DistSpec("binned_cat", 1, bins=17, low=-1.0, high=1.0)
    logits = jnp.zeros((17,))

    def loss(lg, x):
        return spec.make(lg).loss(x)

    grad = jax.jit(jax.grad(lambda lg: loss(lg, jnp.asarray([0.8])) + loss(lg, jnp.asarray([-0.8]))))
    for _ in range(300):
        logits = logits - 0.5 * grad(logits)
    probs = jax.nn.softmax(logits)
    bins = np.linspace(-1, 1, 17)
    assert abs(float(spec.make(logits).mean()[0])) < 0.05
    # 0.8 は 0.75 と 0.875 の間なので、twohot の重みは 2 つの bin に分かれる
    near = np.argsort(abs(bins - 0.8))[:2]
    assert float(probs[near].sum()) > 0.45
    assert float(probs[np.argmin(abs(bins - 0.0))]) < 0.05


def test_unimix_floor_in_rssm():
    rssm = RSSM(action_dim=2, embed_dim=4, deter_dim=8, stoch_dim=3, hidden_dim=8,
                stoch_type="categorical", stoch_classes=5, unimix=0.1, key=jax.random.PRNGKey(0))
    dist = rssm.prior_from_deter(jnp.ones(8) * 100.0)
    probs = jnp.exp(dist.distribution.logits)
    assert float(probs.min()) >= 0.1 / 5 - 1e-6
    np.testing.assert_allclose(np.asarray(unimix_logits(jnp.zeros(4), 0.0)), 0.0)


def test_twohot_reward_head_starts_at_zero():
    head = ScalarHead(5, 8, 2, kind="twohot", bins=255, key=jax.random.PRNGKey(0))
    dist = head(jnp.ones(5))
    assert abs(float(dist.mean())) < 1e-4
    assert np.isfinite(float(dist.log_prob(jnp.float32(3.0))))
    assert twohot_bins(255).shape == (255,)


def _wm_runs(env, config):
    agent = Agent.create(env.obs_space, env.act_space, config, jax.random.PRNGKey(0))
    obs, _, _ = reset(env, seed=0)
    T = config.seq_len
    obs_seq = {k: [v] for k, v in obs.items()}
    acts, rews, resets = [], [], []
    for _ in range(T):
        a = env.sample_action()
        o, r, _d, _ = env_step(env, a)
        for k in obs_seq:
            obs_seq[k].append(o[k])
        acts.append(next(iter(a.values())))
        rews.append(r)
        resets.append(False)
    # 観測にそろえた並び（replay_buffer.py の冒頭）。先頭は o_0 で、行動は零・報酬は 0・reset は真。
    acts = [np.zeros_like(acts[0])] + acts
    rews = [0.0] + rews
    batch = {
        "obs": {k: jnp.asarray(np.stack(v))[None].repeat(2, 0) for k, v in obs_seq.items()},
        "act": {"action": jnp.asarray(np.stack(acts))[None].repeat(2, 0)},
        "rew": jnp.asarray(np.asarray(rews, np.float32))[None].repeat(2, 0),
        "reset": jnp.zeros((2, T + 1), bool).at[:, 0].set(True),
    }
    opt, step = make_wm_step(config)
    import equinox as eqx

    opt_state = opt.init(eqx.filter(agent, eqx.is_inexact_array))
    losses = []
    key = jax.random.PRNGKey(1)
    for _ in range(3):
        key, k = jax.random.split(key)
        agent, opt_state, loss, _m = step(agent, opt_state, batch, k)
        losses.append(float(loss))
    assert all(np.isfinite(losses)), losses
    return losses


@pytest.mark.parametrize("vector", VECTOR)
@pytest.mark.parametrize("reward", ["normal", "twohot"])
def test_world_model_step_with_vector_heads(vector, reward):
    env = Point1DEnv(discrete=True, max_steps=10, seed=0)
    config = make_config("tiny", **{"obs_head.vector": vector, "reward_head": reward, "seq_len": 5})
    _wm_runs(env, config)


@pytest.mark.parametrize("image", IMAGE)
def test_world_model_step_with_image_heads(image):
    env = Point1DImageEnv(image_size=16, discrete=True, max_steps=10, seed=0)
    config = make_config("tiny", **{"obs_head.image": image, "img_depths": [8, 16], "seq_len": 4})
    _wm_runs(env, config)
