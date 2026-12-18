"""観測デコーダと報酬デコーダ。

観測の分布はキーの種類ごとに選べる（configs.yaml の obs_head.vector / obs_head.image）。
分布の中身は components/heads.py。既定の fixed_gauss は今までと同じ（分散 1 固定のガウス、
画像は sigmoid の平均）。

値の空間: ベクトルは観測そのまま、画像は [0, 1]（観測の 0-255 を 255 で割ったもの）。
to_obs() でエンコーダが受け取る形（画像は 0-255）に戻す。
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from .components.heads import DistSpec, ScalarHead
from .networks import Conv2DDecoder, MLP
from .spaces import Space, is_agent_obs_key


def _vector_spec(space: Space, kind: str, options: dict) -> DistSpec:
    dim = int(jnp.prod(jnp.array(space.shape))) if space.shape else 1
    classes = int(space.shape[-1]) if (kind == "categorical" and space.shape) else 0
    return DistSpec(kind, dim, image=False, classes=classes, **options)


class ObsDecoder(eqx.Module):
    """潜在特徴 → 観測キーごとの分布。単一サンプル。"""

    vec_keys: tuple[str, ...] = eqx.field(static=True)
    img_keys: tuple[str, ...] = eqx.field(static=True)
    vec_shapes: dict[str, tuple[int, ...]] = eqx.field(static=True)
    img_shapes: dict[str, tuple[int, ...]] = eqx.field(static=True)
    vec_heads: dict[str, MLP]
    img_heads: dict[str, Conv2DDecoder]
    specs: dict[str, DistSpec]
    # obs_head.vector=shared_gauss のキーだけ持つ、特徴に依らない σ のパラメータ（スカラー）
    shared_std: dict[str, jnp.ndarray]

    def __init__(
        self,
        obs_space: dict[str, Space],
        feat_dim: int,
        vec_units: int = 128,
        vec_layers: int = 2,
        img_depths: tuple[int, ...] = (32, 64, 128, 256),
        img_kernel: int = 4,
        key: jax.Array | None = None,
        vector_head: str = "fixed_gauss",
        image_head: str = "fixed_gauss",
        head_options: dict | None = None,
    ):
        """head_options は DistSpec の bins, low, high, min_std, max_std, beta_nll。"""
        if key is None:
            key = jax.random.PRNGKey(0)
        options = dict(head_options or {})
        # 報酬・フラグ（reward / is_*）と記録専用の log/* は扱わない（spaces.is_agent_obs_key）。
        keys = sorted(k for k in obs_space if is_agent_obs_key(k))
        vec_keys = [k for k in keys if obs_space[k].is_vector]
        img_keys = [k for k in keys if obs_space[k].is_image]

        vec_heads: dict[str, MLP] = {}
        img_heads: dict[str, Conv2DDecoder] = {}
        vec_shapes: dict[str, tuple[int, ...]] = {}
        img_shapes: dict[str, tuple[int, ...]] = {}
        specs: dict[str, DistSpec] = {}
        keys_list = jax.random.split(key, max(len(vec_keys) + len(img_keys), 1))
        ki = 0
        for name in vec_keys:
            shape = tuple(int(x) for x in obs_space[name].shape)
            spec = _vector_spec(obs_space[name], vector_head, options)
            vec_heads[name] = MLP(
                feat_dim, spec.dim * spec.outputs_per_dim, vec_units, vec_layers, key=keys_list[ki]
            )
            vec_shapes[name] = shape
            specs[name] = spec
            ki += 1
        for name in img_keys:
            h, w, c = obs_space[name].shape
            spec = DistSpec(image_head, h * w * c, image=True, **options)
            img_heads[name] = Conv2DDecoder(
                in_dim=feat_dim,
                out_channels=c * spec.outputs_per_dim,
                img_hw=(h, w),
                depths=img_depths,
                kernel=img_kernel,
                key=keys_list[ki],
                final_act=spec.decoder_activation,
            )
            img_shapes[name] = (h, w, c)
            specs[name] = spec
            ki += 1

        self.shared_std = {
            name: jnp.zeros((), jnp.float32) for name in vec_keys if specs[name].kind == "shared_gauss"
        }
        self.vec_keys = tuple(vec_keys)
        self.img_keys = tuple(img_keys)
        self.vec_shapes = vec_shapes
        self.img_shapes = img_shapes
        self.vec_heads = vec_heads
        self.img_heads = img_heads
        self.specs = specs

    def __call__(self, feat: jnp.ndarray) -> dict:
        """キーごとの分布。値は平坦な (D,)。"""
        dists = {}
        for name in self.vec_keys:
            dists[name] = self.specs[name].make(self.vec_heads[name](feat), self.shared_std.get(name))
        for name in self.img_keys:
            raw = self.img_heads[name](feat)  # (H, W, C*m)
            dists[name] = self.specs[name].make(self.specs[name].split_image(raw))
        return dists

    def _target(self, name: str, obs: dict[str, jnp.ndarray]) -> jnp.ndarray:
        x = obs[name].astype(jnp.float32)
        if name in self.img_keys:
            x = x / 255.0
        return x.reshape(-1)

    def log_prob(self, feat: jnp.ndarray, obs: dict[str, jnp.ndarray]) -> jnp.ndarray:
        dists = self(feat)
        logp = jnp.float32(0.0)
        for name, dist in dists.items():
            logp = logp + dist.log_prob(self._target(name, obs))
        return logp

    def loss(self, feat: jnp.ndarray, obs: dict[str, jnp.ndarray]) -> jnp.ndarray:
        """再構成の損失。fixed_gauss などでは -log_prob、learned_gauss は β-NLL、binned_cat は twohot の交差エントロピー。"""
        dists = self(feat)
        total = jnp.float32(0.0)
        for name, dist in dists.items():
            total = total + dist.loss(self._target(name, obs))
        return total

    def to_obs(self, values: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        """モデルの空間の平坦な値 → エンコーダに渡せる観測辞書（画像は 0-255 に戻す）。"""
        obs = {}
        for name in self.vec_keys:
            obs[name] = values[name].reshape(self.vec_shapes[name])
        for name in self.img_keys:
            img = values[name].reshape(self.img_shapes[name])
            obs[name] = jnp.clip(img * 255.0, 0.0, 255.0)
        return obs


class RewardDecoder(ScalarHead):
    """潜在特徴 → 報酬分布。kind は normal（分散 1 固定のガウス）か twohot。"""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 200,
        layers: int = 2,
        key: jax.Array | None = None,
        kind: str = "normal",
        bins: int = 255,
    ):
        super().__init__(feat_dim, hidden_dim, layers, kind=kind, bins=bins, key=key)
