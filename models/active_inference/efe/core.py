"""想像の 1 歩の EFE の項と、行動列の評価。

想像の 1 歩（状態 s_t = (h_t, z_t) と行動 a_t から）:
  1. パラメータの情報利得: 計器（アンサンブル）に (feat(s_t), a_t) を入れ、K 個の z_{t+1} の予測から推定
  2. RSSM の prior で h_{t+1} と p(z_{t+1}|h_{t+1}) を作り、z_{t+1} を 1 つ引く
  3. 実用項: 報酬ヘッドの平均（報酬 = 選好の対数尤度とみなす）
  4. 状態の情報利得: efe/state_ig.py の推定器

部品は agent から属性で取る（rssm, encoder, obs_decoder, reward_decoder, ensemble,
embed_head, latent_kl_head, laplace_head）。使わない部品は None でよい。計器の外から渡す値
（oracle_count の表、laplace の事後）は parts.param_aux（agent._PartsWithAux）にある。

efe.prag_source=instrument のときは、実用項を (s_t, a_t) からの計器の予測平均にする
（laplace は事後平均 mᵀφ、報酬を当てるアンサンブルはメンバーの平均）。z' のサンプルを通らないので揺れない。
efe.prag_source=laplace のときは、param_ig が何でも、実用項をラプラスの事後平均にする
（実用項のためだけに事後を作る。例: param_ig=oracle_count と組んで「揺れない実用項 ＋ 正解の情報利得」）。
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp

from . import state_ig as sig
from ..components.laplace import laplace_features, laplace_ig, laplace_mean
from .names import resolve_state_ig
from .param_ig import param_ig_from_prediction
from .terms import EFETerms, combine


@dataclass(frozen=True)
class EFESettings:
    """EFE の計算が読む設定だけを持つ。ハッシュ可能で、JIT の static に使える。"""

    state_ig: str = "prior_entropy"
    param_ig: str = "none"
    w_prag: float = 1.0
    w_state: float = 1.0
    w_param: float = 1.0
    kl_samples: int = 8
    bald_samples: int = 64
    opax_log: bool = True
    opax_aleatoric: bool = True
    prag_samples: int = 1
    prag_source: str = "decoder"
    laplace_inputs: str = "feat"
    param_joint: bool = False

    @classmethod
    def from_config(cls, config: Any) -> "EFESettings":
        """Config（または efe_mode と重みを持つ旧い設定オブジェクト）から作る。"""
        if isinstance(config, EFESettings):
            return config
        efe = _get(config, "efe", None)
        return cls(
            state_ig=resolve_state_ig(config.efe_mode),
            param_ig=_get(efe, "param_ig", "none"),
            w_prag=float(config.pragmatic_weight),
            w_state=float(config.epistemic_weight),
            w_param=float(_get(efe, "param_weight", 1.0)),
            kl_samples=int(_get(efe, "kl_samples", 8)),
            bald_samples=int(_get(efe, "bald_samples", 64)),
            opax_log=bool(_get(efe, "opax_log", True)),
            opax_aleatoric=bool(_get(efe, "opax_aleatoric", True)),
            prag_samples=int(_get(efe, "prag_samples", 1)),
            prag_source=str(_get(efe, "prag_source", "decoder")),
            laplace_inputs=str(_get(_get(config, "laplace", None), "inputs", "feat")),
            param_joint=bool(_get(efe, "param_joint", False)),
        )

    def g(self, terms: EFETerms) -> jnp.ndarray:
        return combine(terms, self.w_prag, self.w_state, self.w_param)


def _get(obj, name, default):
    if obj is None:
        return default
    try:
        return getattr(obj, name)
    except (AttributeError, KeyError):
        return default


def _part(parts, name):
    return getattr(parts, name, None)


def _param_aux(parts, kind: str, need: str) -> dict:
    aux = _part(parts, "param_aux")
    if aux is None or need not in aux:
        raise ValueError(
            f"efe.param_ig={kind} には param_aux[{need!r}] が要ります"
            "（train.py が efe/param_source.py の aux() から渡します）。"
        )
    return aux


def _laplace_phi(parts, state: dict, action: jnp.ndarray, settings: EFESettings) -> jnp.ndarray:
    head = _part(parts, "laplace_head")
    inputs = head.inputs if head is not None else settings.laplace_inputs
    return laplace_features(head, ensemble_input(parts.rssm, state, action, inputs))


def _ig_kind(settings: EFESettings, ensemble) -> str:
    """MC Dropout は報酬を当てるときだけ gauss_ig（他の計器の報酬版と同じ単位）。stoch 版は今までどおり。"""
    if settings.param_ig == "mc_dropout" and getattr(ensemble, "target", "stoch") == "reward":
        return "gauss_ig"
    return settings.param_ig


def param_ig_step(parts, state: dict, action: jnp.ndarray, settings: EFESettings, key: jax.Array) -> jnp.ndarray:
    """遷移 (s_t, a_t) → z_{t+1}（報酬を当てる計器なら r_{t+1}）についての、パラメータの情報利得。"""
    if settings.param_ig == "none":
        return jnp.float32(0.0)
    if settings.param_ig == "oracle_count":
        # 行動ごとの正解の値の表 (A,)（analytic/param_table.py）。計画の中での縮みは入れない。
        table = _param_aux(parts, "oracle_count", "table")["table"]
        return jnp.dot(action.astype(jnp.float32).reshape(-1), table.astype(jnp.float32))
    if settings.param_ig == "laplace":
        # ベイズ線形回帰の事後（components/laplace.py）。計画の中での縮みは入れない。
        post = _param_aux(parts, "laplace", "cov")
        return laplace_ig(_laplace_phi(parts, state, action, settings), post)
    ensemble = _part(parts, "ensemble")
    if ensemble is None:
        raise ValueError(
            f"efe.param_ig={settings.param_ig} には ensemble が要ります（Agent.create が作ります）。"
        )
    k_pred, k_ig = jax.random.split(key)
    x = ensemble_input(parts.rssm, state, action, ensemble.inputs)
    pred = ensemble.predict(x, k_pred)
    return param_ig_from_prediction(
        _ig_kind(settings, ensemble),
        pred,
        k_ig,
        bald_samples=settings.bald_samples,
        opax_log=settings.opax_log,
        opax_aleatoric=settings.opax_aleatoric,
    )


def instrument_reward_mean(parts, state: dict, action: jnp.ndarray, settings: EFESettings, key: jax.Array) -> jnp.ndarray:
    """(s_t, a_t) からの計器の報酬の予測平均（efe.prag_source=instrument か laplace）。"""
    if settings.param_ig == "laplace" or settings.prag_source == "laplace":
        post = _param_aux(parts, "laplace", "mean")
        return laplace_mean(_laplace_phi(parts, state, action, settings), post)
    ensemble = _part(parts, "ensemble")
    if ensemble is None or getattr(ensemble, "target", "stoch") != "reward":
        raise ValueError("efe.prag_source=instrument には laplace か、報酬を当てる計器（ensemble.target=reward）が要ります。")
    pred = ensemble.predict(ensemble_input(parts.rssm, state, action, ensemble.inputs), key)
    return jnp.mean(pred["mean"][:, 0])


def ensemble_input(rssm, state: dict, action: jnp.ndarray, inputs: str = "feat") -> jnp.ndarray:
    """計器の入力。inputs が feat なら [h, z, a]、deter なら [h, a]（ensemble.inputs）。"""
    s = rssm.feature(state) if inputs == "feat" else state["deter"]
    return jnp.concatenate([s, action.astype(jnp.float32).reshape(-1)], axis=-1)


def state_ig_step(parts, next_state: dict, prior, settings: EFESettings, key: jax.Array) -> jnp.ndarray:
    """想像した h_{t+1} と p(z_{t+1}|h_{t+1}) についての、状態の情報利得。"""
    kind = settings.state_ig
    rssm = parts.rssm
    deter = next_state["deter"]
    if kind == "none":
        return jnp.float32(0.0)
    if kind == "prior_entropy":
        return prior.entropy()
    if kind == "kl_mean":
        return sig.kl_mean(rssm, parts.encoder, parts.obs_decoder, deter, next_state["stoch"], prior)
    if kind == "kl_mc":
        return sig.kl_mc(rssm, parts.encoder, parts.obs_decoder, deter, prior, key, settings.kl_samples)
    if kind in ("infonce", "loo"):
        nce, loo = sig.mi_bounds(rssm, parts.obs_decoder, deter, prior, key, settings.kl_samples)
        return nce if kind == "infonce" else loo
    if kind == "kl_mc_embed":
        head = _part(parts, "embed_head")
        if head is None:
            raise ValueError("efe_mode=kl_mc_embed には embed_head が要ります（Agent.create が作ります）。")
        return sig.kl_mc_embed(rssm, head, deter, prior, key, settings.kl_samples)
    if kind == "latent_kl":
        head = _part(parts, "latent_kl_head")
        if head is None:
            raise ValueError("efe_mode=latent_kl には latent_kl_head が要ります（Agent.create が作ります）。")
        return head(rssm.feature(next_state)).mean()
    raise ValueError(f"未知の状態の情報利得: {kind}")


def _extra_prag(parts, next_state: dict, prior, n: int, key: jax.Array) -> jnp.ndarray:
    """p(z_{t+1}|h_{t+1}) から z を n 個追加で引き、報酬の平均の和を返す（efe.prag_samples）。

    実用項 E_{q(z')}[r] を 1 サンプルではなく M サンプルの平均で評価するため。ロールアウトの
    続きは imagine_step の 1 個目のサンプルで進めるので、M = 1 なら今までと同じ乱数・結果になる。
    """
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.fold_in(key, 3), i))(jnp.arange(n))
    stochs = jax.vmap(lambda k: parts.rssm._sample(prior, k))(keys)

    def reward(stoch):
        return parts.reward_decoder(parts.rssm.feature({"deter": next_state["deter"], "stoch": stoch})).mean()

    return jnp.sum(jax.vmap(reward)(stochs))


def imagine_step(parts, state: dict, action: jnp.ndarray, settings: EFESettings, key: jax.Array, param=None):
    """想像の 1 歩。(次の状態, EFETerms) を返す。param を渡すと、パラメータの項はその値にする（efe.param_joint）。"""
    # 事前分布のサンプルには key をそのまま使う（旧 efe.py と同じ乱数になる）。
    k_prior = key
    k_param = jax.random.fold_in(key, 1)
    k_state = jax.random.fold_in(key, 2)
    if param is None:
        param = param_ig_step(parts, state, action, settings, k_param)
    next_state, prior = parts.rssm.prior(state, action, k_prior)
    feat = parts.rssm.feature(next_state)
    if settings.w_prag and settings.prag_source in ("instrument", "laplace"):
        prag = instrument_reward_mean(parts, state, action, settings, jax.random.fold_in(key, 4))
    elif settings.w_prag:
        prag = parts.reward_decoder(feat).mean()
        if settings.prag_samples > 1:
            prag = (prag + _extra_prag(parts, next_state, prior, settings.prag_samples - 1, key)) / settings.prag_samples
    else:
        prag = jnp.float32(0.0)
    state_ig = state_ig_step(parts, next_state, prior, settings, k_state)
    terms = EFETerms(
        jnp.asarray(prag, jnp.float32).reshape(()),
        jnp.asarray(state_ig, jnp.float32).reshape(()),
        jnp.asarray(param, jnp.float32).reshape(()),
    )
    return next_state, terms


JOINT_PARAM_IG = ("laplace", "oracle_count")


def joint_param_init(parts, settings: EFESettings):
    """efe.param_joint の、計画の中で縮めていく値の初期値。

    laplace       重みの事後共分散 Σ (F, F)
    oracle_count  腕ごとの ρ_a = v_a / σ_a²（表の IG_a = ½ log(1 + ρ_a) から ρ_a = exp(2 IG_a) − 1）
    """
    if settings.param_ig == "laplace":
        return _param_aux(parts, "laplace", "cov")["cov"].astype(jnp.float32)
    if settings.param_ig == "oracle_count":
        table = _param_aux(parts, "oracle_count", "table")["table"].astype(jnp.float32)
        return jnp.expm1(2.0 * table)
    raise ValueError(f"efe.param_joint は efe.param_ig が {JOINT_PARAM_IG} のときだけ使えます: {settings.param_ig}")


def joint_param_step(parts, state: dict, action: jnp.ndarray, settings: EFESettings, carry):
    """計画の中で 1 回観測したとして事後を縮めたうえでの、この歩の情報利得 (IG_t, 次の carry)。

    同じ列の歩の値の和は、列全体の同時の情報利得に厳密に一致する（相互情報量の連鎖律）。
      laplace       IG_t = ½ log1p(φᵀ Σ_t φ / σ²)、Σ_{t+1} = Σ_t − Σ_t φ φᵀ Σ_t / (σ² + φᵀ Σ_t φ)
                    和 = ½ log det(I + Φ Σ Φᵀ / σ²)
      oracle_count  IG_t = ½ log1p(ρ_a)、ρ_a ← ρ_a / (1 + ρ_a)（v ← 1/(1/v + 1/σ²) と同じ。oracle の step_terms）
    """
    if settings.param_ig == "laplace":
        post = _param_aux(parts, "laplace", "cov")
        noise = post["noise"]
        phi = _laplace_phi(parts, state, action, settings).astype(jnp.float32)
        cp = carry @ phi
        q = jnp.maximum(jnp.dot(phi, cp), 0.0)
        ig = 0.5 * jnp.log1p(q / noise)
        cov = carry - jnp.outer(cp, cp) / (noise + q)
        return ig, 0.5 * (cov + cov.T)
    a = action.astype(jnp.float32).reshape(-1)
    rho = jnp.dot(a, carry)
    ig = 0.5 * jnp.log1p(rho)
    return ig, carry + a * (rho / (1.0 + rho) - rho)


def rollout_terms(parts, init_state: dict, actions: jnp.ndarray, settings: EFESettings, key: jax.Array) -> EFETerms:
    """1 本の行動列 (T, A) の各時刻の項。各 (T,)。efe.param_joint なら、パラメータの項を列の中で縮める。"""
    if settings.param_joint:

        def step_joint(carry, action):
            state, key, pc = carry
            key, k_use = jax.random.split(key)
            param, pc = joint_param_step(parts, state, action, settings, pc)
            state, terms = imagine_step(parts, state, action, settings, k_use, param=param)
            return (state, key, pc), terms

        (_, _, _), terms = jax.lax.scan(step_joint, (init_state, key, joint_param_init(parts, settings)), actions)
        return terms

    def step(carry, action):
        state, key = carry
        key, k_use = jax.random.split(key)
        state, terms = imagine_step(parts, state, action, settings, k_use)
        return (state, key), terms

    (_, _), terms = jax.lax.scan(step, (init_state, key), actions)
    return terms


def evaluate_sequences_terms(parts, init_state: dict, action_seqs: jnp.ndarray, config: Any, key: jax.Array) -> EFETerms:
    """複数候補 (N, T, A) の各時刻の項。各 (N, T)。"""
    settings = EFESettings.from_config(config)
    keys = jax.random.split(key, action_seqs.shape[0])
    return jax.vmap(lambda a, k: rollout_terms(parts, init_state, a, settings, k))(action_seqs, keys)


# ---------------------------------------------------------------------------
# 旧 efe.py の関数（呼び出し側を変えないために残す）
# ---------------------------------------------------------------------------


def compute_efe_from_parts(
    reward_mean: jnp.ndarray,
    prior_entropy: jnp.ndarray,
    epistemic_kl: jnp.ndarray | None,
    config: Any,
) -> jnp.ndarray:
    """スカラーの EFE。小さいほど良い。efe_mode が entropy なら事前エントロピー、それ以外は epistemic_kl を使う。"""
    settings = EFESettings.from_config(config)
    if settings.state_ig == "prior_entropy":
        epistemic = prior_entropy
    elif settings.state_ig == "none":
        epistemic = jnp.zeros_like(prior_entropy)
    else:
        if epistemic_kl is None:
            raise ValueError(f"efe_mode={config.efe_mode} には epistemic_kl が必要です。")
        epistemic = epistemic_kl
    return combine(EFETerms(reward_mean, epistemic, jnp.zeros_like(reward_mean)), settings.w_prag, settings.w_state, 0.0)


def _parts(rssm, reward_decoder, encoder, obs_decoder, **extra):
    return SimpleNamespace(
        rssm=rssm,
        reward_decoder=reward_decoder,
        encoder=encoder,
        obs_decoder=obs_decoder,
        ensemble=extra.get("ensemble"),
        embed_head=extra.get("embed_head"),
        latent_kl_head=extra.get("latent_kl_head"),
    )


def evaluate_action_sequence(rssm, reward_decoder, encoder, obs_decoder, init_state, actions, config, key, **extra):
    """1 本の行動列 (T, action_dim) の EFE 和。"""
    settings = EFESettings.from_config(config)
    parts = _parts(rssm, reward_decoder, encoder, obs_decoder, **extra)
    terms = rollout_terms(parts, init_state, actions, settings, key)
    return jnp.sum(settings.g(terms))


def evaluate_action_sequences(rssm, reward_decoder, encoder, obs_decoder, init_state, action_seqs, config, key, **extra):
    """複数候補 (N, T, action_dim) の EFE 和。形は (N,)。"""
    settings = EFESettings.from_config(config)
    parts = _parts(rssm, reward_decoder, encoder, obs_decoder, **extra)
    terms = evaluate_sequences_terms(parts, init_state, action_seqs, settings, key)
    return jnp.sum(settings.g(terms), axis=-1)
