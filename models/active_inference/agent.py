"""世界モデルと方策をまとめるエージェント。

train.py が呼ぶ処理は、このファイルに関数として並んでいる。

- 学習（世界モデル）: world_model_loss を make_wm_step が1回更新する。
  実データの系列を事後状態にし、観測の再構成・報酬の予測・事前と事後の KL を足す。
- 学習（方策モード）: make_joint_step が、DreamerV3 と同じく 1 つの損失で世界モデル・継続ヘッド・
  方策（actor）・価値（critic）をまとめて 1 回更新する。actor-critic の損失は planners/actor_critic.py。
  事後状態から未来を想像し、各歩の EFE の符号反転 -G を報酬にした λ-return で学ぶ。
- 計器と補助の頭（ensemble、embed_head、latent_kl_head）は世界モデルの損失に足して一緒に学習する。
  入力と教師の勾配を止めるので、世界モデル本体の学習には影響しない。
- 環境との1ステップ: get_posterior_state で観測を状態に畳み、select_action で1手出す。
  候補モードと方策モードの分岐は select_action にある。
  収集ループは step_latent_and_action でこの2つを1つの JIT にする。毎ステップ
  グラフを組み直さないため。

ネットワークの中身（RSSM の prior / posterior、EFE の式）は rssm.py と efe/ にある。
ここはそれらをバッチと時間に広げ、損失と更新にまとめる場所である。
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from .components.ensemble import DropoutHead, EnsembleHead
from .components.heads import BinaryHead, ScalarHead
from .components.laplace import LaplaceHead
from .config import Config
from .decoder import ObsDecoder, RewardDecoder
from .efe.core import EFESettings, ensemble_input, imagine_step
from .efe.names import EXTERNAL_PARAM_IG
from .efe.terms import EFETerms
from .encoder import Encoder
from .networks import MLP
from .planners.actor_critic import (
    actor_critic_loss,
    init_stats,
    replay_rewards,
    replay_value_loss,
    update_slow_critic,
)
from .planners.candidate import CandidatePlanner
from .policy import PolicyNet
from .rssm import RSSM
from .spaces import Space, action_dim, agent_act_space, flatten_action


class Agent(eqx.Module):
    """1体のエージェント。学習する部品は次の5つ。

    encoder:        観測辞書 → 1本の埋め込み。報酬は入れない。
    rssm:           埋め込みと行動から潜在状態 {"deter", "stoch"} を進める。
    obs_decoder:    潜在状態 → 観測の分布。世界モデル損失の再構成項。
    reward_decoder: 潜在状態 → 報酬の分布。損失にも、行動選択の実用項にも使う。
    policy:         潜在状態 → 行動分布。方策モードのときだけ行動の出どころになる。

    設定によって、次の部品も作る（使わないときは None）。
    ensemble:       efe.param_ig が none・oracle_count・laplace 以外。(h, z, a) → 次の事後 z'
                    （ensemble.target=reward なら報酬）を当てる K 個の計器
    laplace_head:   efe.param_ig が laplace（か efe.prag_source が laplace）で laplace.features が head。(h, z, a) → 報酬の小さな MLP。
                    最後の隠れ層がベイズ線形回帰の特徴になる（components/laplace.py）
    embed_head:     efe_mode が kl_mc_embed。潜在 → エンコーダの埋め込みの予測
    latent_kl_head: efe_mode が latent_kl。潜在 → KL(事後‖事前) の予測（LBS）
    critic:         action_mode が policy。価値 V(s)（-G の割引和の予測）
    slow_critic:    critic の重みの指数移動平均（actor_critic.slow_critic）
    con_head:       継続確率の予測（actor_critic.continuation）。世界モデルの損失で学ぶ
    ac_stats:       正規化の統計（retnorm / valnorm / advnorm）と slow critic の更新回数。勾配では更新しない

    act_space と obs_space は配列ではないので static。勾配の対象に入らない。
    """

    encoder: Encoder
    rssm: RSSM
    obs_decoder: ObsDecoder
    reward_decoder: RewardDecoder
    policy: PolicyNet
    act_space: dict[str, Space] = eqx.field(static=True)
    obs_space: dict[str, Space] = eqx.field(static=True)
    ensemble: EnsembleHead | DropoutHead | None = None
    laplace_head: LaplaceHead | None = None
    embed_head: MLP | None = None
    latent_kl_head: ScalarHead | None = None
    critic: ScalarHead | None = None
    slow_critic: ScalarHead | None = None
    con_head: BinaryHead | None = None
    ac_stats: dict | None = None

    @classmethod
    def create(
        cls,
        obs_space: dict[str, Space],
        act_space: dict[str, Space],
        config: Config,
        key: jax.Array,
    ) -> "Agent":
        """空間の形と Config から、未学習のエージェントを組み立てる。

        次元の依存順に作る。Encoder の出力幅が RSSM の入力になり、
        RSSM の feature_dim（deter と stoch を結合した長さ）が
        両デコーダと方策ネットの入力になる。乱数キーは部品ごとに分ける。
        """
        # 環境の空間には reset と reward / is_* が入っている（DreamerV3 の契約）。エージェントには渡さない。
        act_space = agent_act_space(act_space)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        encoder = Encoder(
            obs_space,
            vec_units=config.vec_units,
            vec_layers=config.vec_layers,
            img_depths=config.img_depths,
            img_kernel=config.img_kernel,
            key=k1,
        )
        adim = action_dim(act_space)
        rssm = RSSM(
            action_dim=adim,
            embed_dim=encoder.embed_dim,
            deter_dim=config.deter_dim,
            stoch_dim=config.stoch_dim,
            hidden_dim=config.hidden_dim,
            stoch_type=config.stoch_type,
            stoch_classes=config.stoch_classes,
            key=k2,
            unimix=config.unimix,
        )
        feat_dim = rssm.feature_dim()
        oh = config.obs_head
        obs_decoder = ObsDecoder(
            obs_space,
            feat_dim=feat_dim,
            vec_units=config.vec_units,
            vec_layers=config.vec_layers,
            img_depths=config.img_depths,
            img_kernel=config.img_kernel,
            key=k3,
            vector_head=oh.vector,
            image_head=oh.image,
            head_options=dict(
                bins=oh.bins,
                low=oh.vec_low,
                high=oh.vec_high,
                min_std=oh.min_std,
                max_std=oh.max_std,
                beta_nll=oh.beta_nll,
            ),
        )
        reward_decoder = RewardDecoder(
            feat_dim,
            hidden_dim=config.hidden_dim,
            layers=2,
            key=k4,
            kind=config.reward_head,
            bins=config.reward_bins,
        )
        policy = PolicyNet(
            feat_dim,
            act_space,
            hidden_dim=config.hidden_dim,
            layers=3,
            min_std=config.policy_min_std,
            max_std=config.policy_max_std,
            unimix=config.policy_unimix,
            outscale=config.policy_outscale,
            key=k5,
        )
        # 追加の部品の乱数は fold_in で分ける。上の 5 つの初期値は今までと同じになる。
        extra = _create_extra_parts(config, rssm, encoder, feat_dim, adim, key)
        return cls(
            encoder=encoder,
            rssm=rssm,
            obs_decoder=obs_decoder,
            reward_decoder=reward_decoder,
            policy=policy,
            act_space=act_space,
            obs_space=obs_space,
            **extra,
        )


def _create_extra_parts(config, rssm: RSSM, encoder: Encoder, feat_dim: int, adim: int, key) -> dict:
    parts: dict[str, Any] = {}
    param_ig = config.efe.param_ig
    state_ig = config.state_ig_kind
    ens = config.ensemble
    # oracle_count と laplace はアンサンブルを使わない（値を外から渡す。efe/param_source.py）
    if param_ig != "none" and param_ig not in EXTERNAL_PARAM_IG:
        reward = ens.target == "reward"
        common = dict(
            in_dim=(feat_dim if ens.inputs == "feat" else rssm.deter_dim) + adim,
            inputs=ens.inputs,
            # 報酬を当てるときは 1 次元のガウス（平均と標準偏差）。
            stoch_dim=1 if reward else rssm.stoch_dim,
            latent="gaussian" if reward else rssm.stoch_type,
            classes=rssm.stoch_classes,
            target=ens.target,
            size=ens.size,
            units=ens.units,
            layers=ens.layers,
            min_std=rssm.min_std,
            unimix=max(rssm.unimix, 1e-3),
            key=jax.random.fold_in(key, 101),
        )
        if param_ig == "mc_dropout":
            parts["ensemble"] = DropoutHead(rate=ens.dropout, **common)
        else:
            parts["ensemble"] = EnsembleHead(
                prior_scale=ens.prior_scale,
                prior_units=ens.prior_units,
                prior_layers=ens.prior_layers,
                anchor=ens.anchor,
                **common,
            )
    lap = config.laplace
    if (param_ig == "laplace" or config.efe.prag_source == "laplace") and lap.features == "head":
        parts["laplace_head"] = LaplaceHead(
            (feat_dim if lap.inputs == "feat" else rssm.deter_dim) + adim,
            units=lap.units, layers=lap.layers, feat_dim=lap.feat_dim, inputs=lap.inputs,
            key=jax.random.fold_in(key, 107),
        )
    if state_ig == "kl_mc_embed":
        parts["embed_head"] = MLP(
            feat_dim, encoder.embed_dim, config.aux.units, config.aux.layers,
            key=jax.random.fold_in(key, 102),
        )
    if state_ig == "latent_kl":
        parts["latent_kl_head"] = ScalarHead(
            feat_dim, config.aux.units, config.aux.layers, key=jax.random.fold_in(key, 103)
        )
    if config.action_mode == "policy":
        ac = config.actor_critic
        critic = ScalarHead(
            feat_dim, config.hidden_dim, 3, kind=ac.critic_head,
            bins=config.reward_bins, key=jax.random.fold_in(key, 104),
        )
        parts["critic"] = critic
        if ac.slow_critic:
            # DreamerV3 の SlowModel と同じく、最初は critic と同じ重みから始める。
            parts["slow_critic"] = critic
        if ac.continuation:
            parts["con_head"] = BinaryHead(
                feat_dim, config.hidden_dim, 2, key=jax.random.fold_in(key, 106)
            )
        parts["ac_stats"] = init_stats()
    return parts


def _batch_encode(encoder: Encoder, obs: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """obs 各値は (B, T, ...)。返り値 (B, T, embed)。

    Encoder は観測1件用なので、バッチ B と時刻 T の両方に vmap を掛ける。
    時刻を先頭に移してから、外側を時間、内側をバッチにしてエンコードし、
    (B, T, E) に戻す。
    """
    # obs_t: 各キー (T, B, ...)
    obs_t = {k: jnp.swapaxes(v, 0, 1) for k, v in obs.items()}

    def encode_time(obs_b):
        # obs_b: 各キー (B, ...)
        return jax.vmap(encoder)(obs_b)

    encoded = jax.vmap(encode_time)(obs_t)  # (T, B, E)
    return jnp.swapaxes(encoded, 0, 1)


def _actions_to_array(
    act: dict[str, jnp.ndarray], act_space: dict[str, Space]
) -> jnp.ndarray:
    """(B, T, ...) の行動辞書 → (B, T, action_dim)。

    RSSM は行動を1本のベクトルとして受け取る。キーが複数でも、
    ソート順に平坦化して結合すれば、どの呼び出しでも同じ並びになる。
    離散行動は one-hot のまま連結する。
    """
    parts = []
    for key in sorted(act_space.keys()):
        a = act[key].astype(jnp.float32)
        # (B, T, *shape) → (B, T, flat)
        flat = a.reshape(a.shape[0], a.shape[1], -1)
        parts.append(flat)
    return jnp.concatenate(parts, axis=-1)


def _world_model_forward(
    agent: Agent,
    obs: dict[str, jnp.ndarray],
    act: dict[str, jnp.ndarray],
    rew: jnp.ndarray,
    reset: jnp.ndarray,
    config: Config,
    key: jax.Array,
    sid: jnp.ndarray | None = None,
    term: jnp.ndarray | None = None,
    n_data: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    """実系列を1回 observe し、損失と各時刻の outs を返す。

    n_data はリプレイの遷移の数（ensemble.anchor が none 以外のとき、計器の正則化の係数に使う）。

    バッチは観測にそろえた並び（replay_buffer.py の冒頭）。時刻 t では
    直前の状態 s_{t-1} と、obs[t] を生んだ行動 act[t] から h_t を作り、obs[t] で事後 s_t を出す。
    reset の時刻（エピソード先頭 o_0 と区間の先頭）はゼロ状態・零行動から始める。
    これは環境で行動するとき（get_posterior_state）と同じ処理である。

    損失は3項の和。
      recon: 事後状態 s_t から観測 obs[t] を再構成した対数尤度の符号反転。
      reward: 同じ状態から、obs[t] と一緒に届いた報酬 rew[t] を予測した対数尤度の符号反転。
      kl: 事前側（dyn）と事後側（rep）で勾配を分けた KL を、それぞれの係数で足したもの。
    継続ヘッド（con_head）があるときは con も足す。教師は 1 - is_terminal（term）で、
    actor_critic.contdisc なら割引 disc を掛ける（DreamerV3 と同じ）。term が無ければ全部 0 とみなす。
    outs は方策学習の想像の開始状態に使える。
    """
    B = rew.shape[0]
    embeds = _batch_encode(agent.encoder, obs)  # (B, L, E)
    actions = _actions_to_array(act, agent.act_space)  # (B, L, A)

    init = agent.rssm.initial()
    # バッチ分に拡張
    init_batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), init)
    keys = jax.random.split(key, B)

    def observe_one(init_state, actions_t, embeds_t, resets_t, k):
        # 時間軸先頭へ
        # observe が時刻順に posterior を進め、各時刻の deter / stoch / KL を返す。
        # reset が True の時刻は、その直前で潜在状態をゼロに戻す。
        return agent.rssm.observe(init_state, actions_t, embeds_t, resets_t, k)

    # observe は系列1本用。vmap で B 本を同時に進める。
    _finals, outs = jax.vmap(observe_one)(
        init_batch, actions, embeds, reset, keys
    )
    # outs: 各値 (B, L, ...)
    # kl_dyn は事後を止めた KL、kl_rep は事前を止めた KL。順伝播の値は同じ。
    # free_nats 未満の時刻は定数になり、その項から勾配は出ない。
    kl_dyn = jnp.maximum(outs["kl_dyn"], config.free_nats)
    kl_rep = jnp.maximum(outs["kl_rep"], config.free_nats)
    kl_loss = config.kl_scale * (
        config.dyn_scale * kl_dyn + config.rep_scale * kl_rep
    )

    def decode_loss_t(deter, stoch, obs_t, rew_t):
        # 1時刻分。潜在状態を1本の特徴にし、観測と報酬の損失を返す。
        # 観測の損失は分布ごと（fixed_gauss なら負の対数尤度、learned_gauss なら β-NLL）。
        state = {"deter": deter, "stoch": stoch}
        feat = agent.rssm.feature(state)
        recon = agent.obs_decoder.loss(feat, obs_t)
        rew_lp = -agent.reward_decoder(feat).log_prob(rew_t)
        return recon, rew_lp

    def decode_batch(deter_seq, stoch_seq, obs_seq, rew_seq):
        # 各配列は (L, ...)。vmap が時間を1時刻ずつ decode_loss_t に渡す。
        return jax.vmap(decode_loss_t)(deter_seq, stoch_seq, obs_seq, rew_seq)

    # outs deter/stoch と obs は (B, L, ...)。
    # 内側の vmap が時間、外側の vmap がバッチ。
    recon_losses, rew_losses = jax.vmap(decode_batch)(
        outs["deter"],
        outs["stoch"],
        obs,
        rew,
    )
    recon_loss = recon_losses.mean()
    rew_loss = rew_losses.mean()
    kl_mean = kl_loss.mean()
    wm_total = recon_loss + rew_loss + kl_mean
    con_metrics = {}
    if agent.con_head is not None:
        ac = config.actor_critic
        feats = jax.vmap(jax.vmap(agent.rssm.feature))({"deter": outs["deter"], "stoch": outs["stoch"]})
        if term is None:
            term = jnp.zeros_like(rew, dtype=bool)
        con_target = 1.0 - jnp.asarray(term, jnp.float32)
        if ac.contdisc:
            con_target = con_target * float(ac.disc)
        con_loss = jax.vmap(jax.vmap(agent.con_head.loss))(feats, con_target).mean()
        wm_total = wm_total + float(ac.con_scale) * con_loss
        con_metrics["loss/con"] = con_loss
    # 計器と補助の頭の損失も同じ勾配で学習する。loss/total は以前と比べられるよう世界モデルだけの値にする。
    aux_total, aux_metrics = _aux_losses(agent, outs, actions, embeds, reset, config, key, sid, n_data, rew=rew)
    total = wm_total + aux_total
    metrics = {
        "loss/total": wm_total,
        "loss/aux": aux_total,
        "loss/recon": recon_loss,
        "loss/reward": rew_loss,
        "loss/kl": kl_mean,
        "loss/dyn": (config.kl_scale * config.dyn_scale * kl_dyn).mean(),
        "loss/rep": (config.kl_scale * config.rep_scale * kl_rep).mean(),
        **con_metrics,
        "state/prior_entropy": outs["prior_entropy"].mean(),
        "state/post_entropy": outs["post_entropy"].mean(),
        **aux_metrics,
    }
    return total, metrics, outs


def _aux_losses(agent, outs, actions, embeds, reset, config, key, sid=None, n_data=None, rew=None):
    """計器と補助の頭の損失。入力と教師は勾配を止めるので、世界モデル本体には効かない。

    ensemble:       (s_{t-1}, a_{t-1}) → 事後 z_t（a_{t-1} は act[t]、obs[t] を生んだ行動）。
                    ensemble.target=reward なら教師は報酬 rew[t]（ガウスの負の対数尤度）。
                    reset の時刻は前の状態が無いので除く。
                    ensemble.bootstrap_keep < 1 のときは、遷移ごとに固定したマスクで
                    各メンバーが使うデータを変える（Osband 2018 の ensemble_buffer）。
                    マスクはリプレイの通し番号 sid から決めるので、同じ遷移には毎回同じマスクが出る。
                    ensemble.anchor が none 以外のときは、事前分布への引き戻し
                    anchor_scale / (keep · n_data) · mean_k penalty_k を足す（anchored ensemble）。
                    損失は遷移あたりの平均なので、「データ項 = n 個の和」と同じ比にするには
                    正則化を 1/n にする（Adam は損失全体の大きさを打ち消すため、こちらで比を作る）。
    embed_head:     事後の潜在 s_t → エンコーダの埋め込み e_t（二乗誤差）
    latent_kl_head: 事後の潜在 s_t → KL(事後‖事前)_t（LBS の内的報酬）
    laplace_head:   (s_{t-1}, a_{t-1}) → 報酬 rew[t] の二乗誤差（特徴を学ぶため。事後は別に作る）
    """
    sg = jax.lax.stop_gradient
    total = jnp.float32(0.0)
    metrics: dict[str, jnp.ndarray] = {}
    if agent.embed_head is not None or agent.latent_kl_head is not None:
        feats = jax.vmap(jax.vmap(agent.rssm.feature))(
            sg({"deter": outs["deter"], "stoch": outs["stoch"]})
        )  # (B, T, F)
    if agent.ensemble is not None and outs["deter"].shape[1] > 1:
        prev = sg({"deter": outs["deter"][:, :-1], "stoch": outs["stoch"][:, :-1]})
        x = jax.vmap(jax.vmap(lambda st, a: ensemble_input(agent.rssm, st, a, agent.ensemble.inputs)))(
            prev, sg(actions[:, 1:])
        )
        if getattr(agent.ensemble, "target", "stoch") == "reward":
            if rew is None:
                raise ValueError("ensemble.target=reward には、バッチの報酬 rew が必要です。")
            r = sg(jnp.asarray(rew, jnp.float32)[:, 1:, None])
            target = jnp.concatenate([r, jnp.zeros_like(r)], axis=-1)  # (平均, 標準偏差) = (r, 0)
        else:
            target = sg(outs["post_stats"][:, 1:])
        B, T1 = target.shape[:2]
        k_ens = jax.random.fold_in(key, 7)
        keys = jax.random.split(k_ens, B * T1).reshape((B, T1) + k_ens.shape)
        mask = 1.0 - reset[:, 1:].astype(jnp.float32)
        keep = float(config.ensemble.bootstrap_keep)
        if keep < 1.0:
            if sid is None:
                raise ValueError("ensemble.bootstrap_keep < 1 には、バッチの sid（リプレイの通し番号）が必要です。")
            boot_key = jax.random.fold_in(jax.random.PRNGKey(config.seed), 0xB007)
            K = agent.ensemble.size
            sids = sid[:, 1:].astype(jnp.uint32)
            boot = jax.vmap(jax.vmap(
                lambda i: jax.random.bernoulli(jax.random.fold_in(boot_key, i), keep, (K,))
            ))(sids).astype(jnp.float32)  # (B, T-1, K)
            ce = jax.vmap(jax.vmap(agent.ensemble.member_loss))(x, target)  # (B, T-1, K)
            w = boot * mask[..., None]
            ens_loss = (ce * w).sum() / jnp.maximum(w.sum(), 1.0)
            metrics["ensemble/mask_frac"] = w.sum() / jnp.maximum(mask.sum() * K, 1.0)
        else:
            per = jax.vmap(jax.vmap(agent.ensemble.loss))(x, target, keys)
            ens_loss = (per * mask).sum() / jnp.maximum(mask.sum(), 1.0)
        metrics["loss/ensemble"] = ens_loss
        if getattr(agent.ensemble, "anchor", None) is not None:
            if n_data is None:
                raise ValueError("ensemble.anchor には、バッチの n_data（リプレイの遷移の数）が必要です。")
            penalty = agent.ensemble.anchor_penalty().mean()
            coef = float(config.ensemble.anchor_scale) / (keep * jnp.maximum(jnp.asarray(n_data, jnp.float32), 1.0))
            ens_loss = ens_loss + coef * penalty
            metrics["ensemble/anchor_penalty"] = penalty
            metrics["ensemble/anchor_coef"] = coef
        total = total + config.ensemble.loss_scale * ens_loss
    if agent.laplace_head is not None and outs["deter"].shape[1] > 1:
        if rew is None:
            raise ValueError("laplace.features=head には、バッチの報酬 rew が必要です。")
        prev = sg({"deter": outs["deter"][:, :-1], "stoch": outs["stoch"][:, :-1]})
        x = jax.vmap(jax.vmap(lambda st, a: ensemble_input(agent.rssm, st, a, agent.laplace_head.inputs)))(
            prev, sg(actions[:, 1:])
        )
        pred = jax.vmap(jax.vmap(agent.laplace_head))(x)
        mask = 1.0 - reset[:, 1:].astype(jnp.float32)
        err = jnp.square(pred - sg(jnp.asarray(rew, jnp.float32)[:, 1:]))
        lap_loss = (err * mask).sum() / jnp.maximum(mask.sum(), 1.0)
        total = total + lap_loss
        metrics["loss/laplace_head"] = lap_loss
    if agent.embed_head is not None:
        pred = jax.vmap(jax.vmap(agent.embed_head))(feats)
        embed_loss = 0.5 * jnp.square(pred - sg(embeds)).sum(-1).mean()
        total = total + config.aux.embed_scale * embed_loss
        metrics["loss/embed_head"] = embed_loss
    if agent.latent_kl_head is not None:
        lp = jax.vmap(jax.vmap(lambda f, k: agent.latent_kl_head(f).log_prob(k)))(
            feats, sg(outs["kl"])
        )
        lkl_loss = -lp.mean()
        total = total + config.aux.latent_kl_scale * lkl_loss
        metrics["loss/latent_kl_head"] = lkl_loss
    return total, metrics


def world_model_loss(
    agent: Agent,
    obs: dict[str, jnp.ndarray],
    act: dict[str, jnp.ndarray],
    rew: jnp.ndarray,
    reset: jnp.ndarray,
    config: Config,
    key: jax.Array,
    sid: jnp.ndarray | None = None,
    term: jnp.ndarray | None = None,
    n_data: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """実データの系列に対する世界モデルの損失。小さいほどよい。

    obs: (B, L, ...)  エピソード先頭の観測 o_0 も含む
    act: (B, L, ...)  obs[t] を生んだ直前の行動（エピソード先頭では零）
    rew: (B, L)       obs[t] と一緒に届いた報酬（エピソード先頭では 0）
    reset: (B, L)     その時刻の前で状態をゼロに戻すか
    term: (B, L)      その観測が終端か（継続ヘッドの教師。無ければ None）
    L は seq_len + 1（replay_buffer.py の冒頭）。

    この和が、変分自由エネルギーに相当する学習目標である。
    """
    total, metrics, _outs = _world_model_forward(
        agent, obs, act, rew, reset, config, key, sid, term, n_data
    )
    return total, metrics


def make_wm_step(config: Config):
    """世界モデル用の最適化器と、1回分の更新関数を返す。

    更新関数 step(agent, opt_state, batch, key) は、world_model_loss の
    勾配をエージェントへ適用して新しい agent を返す。損失が使うのは
    エンコーダ、RSSM、二つのデコーダだけなので、方策ネットの勾配はゼロのまま残る。
    """
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adam(config.lr),
    )

    def loss_fn(agent, batch, key):
        return world_model_loss(
            agent,
            batch["obs"],
            batch["act"],
            batch["rew"],
            batch["reset"],
            config,
            key,
            batch.get("sid"),
            batch.get("term"),
            batch.get("n_data"),
        )

    @eqx.filter_jit
    def step(agent, opt_state, batch, key):
        # has_aux=True なので、勾配は total だけから作り、metrics は添えるだけ。
        (loss, metrics), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
            agent, batch, key
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, eqx.filter(agent, eqx.is_inexact_array)
        )
        agent = eqx.apply_updates(agent, updates)
        return agent, opt_state, loss, metrics

    return optimizer, step


_WORLD_MODEL_PARTS = (
    "encoder",
    "rssm",
    "obs_decoder",
    "reward_decoder",
    "ensemble",
    "laplace_head",
    "embed_head",
    "latent_kl_head",
    "con_head",
    "slow_critic",
    "ac_stats",
)
# 方策モードで policy_lr の最適化器が更新する部品。それ以外は世界モデルの最適化器が更新する。
_POLICY_PARTS = ("policy", "critic")


def _stop_world_model(agent: Agent) -> Agent:
    """想像用に、世界モデル側（計器と補助の頭を含む）の配列の勾配を止めたコピーを返す。"""
    names = [n for n in _WORLD_MODEL_PARTS if getattr(agent, n) is not None]
    return eqx.tree_at(
        lambda a: tuple(getattr(a, n) for n in names),
        agent,
        tuple(jax.tree.map(jax.lax.stop_gradient, getattr(agent, n)) for n in names),
    )


def _zero_parts(grads: Agent, names) -> Agent:
    """grads のうち names の部品の勾配を 0 にしたものを返す。"""
    names = [n for n in names if getattr(grads, n) is not None]
    if not names:
        return grads
    return eqx.tree_at(
        lambda g: tuple(getattr(g, n) for n in names),
        grads,
        tuple(jax.tree.map(jnp.zeros_like, getattr(grads, n)) for n in names),
    )


def joint_loss(agent: Agent, batch: dict[str, Any], config: Config, key: jax.Array):
    """方策モードの損失。DreamerV3 の Agent.loss と同じく、1 回の observe から次を足す。

      世界モデル（再構成・報酬・KL・継続）と計器・補助の頭
      + policy_scale · actor の損失 + value_scale · critic の損失（想像の上、imag_loss）
      + repval_scale · 実データの上の critic の損失（actor_critic.repval が真のとき、repl_loss）

    想像の開始状態は実系列の末尾 imag_last 個（0 なら全時刻）の事後状態。actor_critic.ac_grads が
    偽なら開始状態の勾配を止める。想像した状態と EFE の項はいつも勾配を止める。
    返り値: (損失, (metrics, 新しい ac_stats))
    """
    ac = config.actor_critic
    k_wm, k_ac, k_rep = jax.random.split(key, 3)
    obs, act, rew, reset = batch["obs"], batch["act"], batch["rew"], batch["reset"]
    term = batch.get("term")
    wm_total, metrics, outs = _world_model_forward(
        agent, obs, act, rew, reset, config, k_wm, batch.get("sid"), term, batch.get("n_data")
    )
    B, L = rew.shape
    K = min(int(ac.imag_last) or L, L)
    post = {"deter": outs["deter"], "stoch": outs["stoch"]}
    start_sg = (lambda x: x) if ac.ac_grads else jax.lax.stop_gradient
    starts = jax.tree.map(lambda x: start_sg(x[:, -K:]).reshape((B * K,) + x.shape[2:]), post)
    agent_sg = _stop_world_model(agent)
    stats = agent_sg.ac_stats
    losses, ac_outs, ac_metrics, stats = actor_critic_loss(agent, agent_sg, starts, config, stats, k_ac)
    pol_loss = losses["policy"].mean()
    val_loss = losses["value"].mean()
    total = wm_total + float(ac.policy_scale) * pol_loss + float(ac.value_scale) * val_loss
    metrics = {**metrics, **ac_metrics, "loss/policy": pol_loss, "loss/value": val_loss}
    if ac.repval:
        rep_sg = (lambda x: x) if ac.repval_grad else jax.lax.stop_gradient
        feats = jax.vmap(jax.vmap(agent.rssm.feature))(jax.tree.map(lambda x: rep_sg(x[:, -K:]), post))
        # 時刻 t の「報酬」は s_{t-1} から act[t] で進んだ歩の -G。先頭の前はゼロ状態で埋める（reset なので 0 になる）。
        init = jax.tree.map(lambda x: jnp.broadcast_to(x, (B, 1) + x.shape), agent.rssm.initial())
        prev = jax.tree.map(lambda i, x: jnp.concatenate([i, x[:, :-1]], 1)[:, -K:], init, post)
        actions = _actions_to_array(act, agent.act_space)[:, -K:]
        rep_rew = replay_rewards(agent_sg, prev, actions, rew[:, -K:], reset[:, -K:], config, k_rep)
        # 系列の区切り: is_last か、次の観測がやり直し（打ち切って次のエピソードを始めたとき）。
        last = batch.get("last")
        last = jnp.zeros_like(reset) if last is None else jnp.asarray(last, bool)
        next_reset = jnp.concatenate([reset[:, 1:], jnp.zeros_like(reset[:, :1])], 1)
        last = (last | next_reset)[:, -K:]
        term_k = (jnp.zeros_like(reset) if term is None else jnp.asarray(term, bool))[:, -K:]
        boot = ac_outs["ret"][:, 0].reshape(B, K)
        rep_loss, rep_metrics, stats = replay_value_loss(
            agent, feats, last, term_k, rep_rew, boot, config, stats
        )
        rep_loss = rep_loss.mean()
        total = total + float(ac.repval_scale) * rep_loss
        metrics = {**metrics, **rep_metrics, "loss/repval": rep_loss}
    metrics["policy/loss"] = total - wm_total
    return total, (metrics, stats)


def make_joint_step(config: Config):
    """方策モードの更新関数を返す。DreamerV3 の train 1 回にあたる。

    step(agent, wm_opt_state, pol_opt_state, batch, key) は 1 つの JIT で次を行う。
      1. joint_loss の勾配を 1 回だけ取る（世界モデルも方策も、更新前の同じ重みで計算する）。
      2. policy と critic の勾配は policy_lr の Adam、それ以外は lr の Adam で更新する。
      3. 正規化の統計を書き込み、slow critic を critic へ寄せる。
    """
    wm_optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adam(config.lr),
    )
    pol_optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adam(config.policy_lr),
    )
    @eqx.filter_jit
    def step(agent, wm_opt_state, pol_opt_state, batch, key):
        (loss, (metrics, stats)), grads = eqx.filter_value_and_grad(
            lambda a: joint_loss(a, batch, config, key), has_aux=True
        )(agent)
        wm_grads = _zero_parts(grads, _POLICY_PARTS)
        pol_grads = _zero_parts(grads, _WORLD_MODEL_PARTS)
        params = eqx.filter(agent, eqx.is_inexact_array)
        wm_updates, wm_opt_state = wm_optimizer.update(wm_grads, wm_opt_state, params)
        pol_updates, pol_opt_state = pol_optimizer.update(pol_grads, pol_opt_state, params)
        agent = eqx.apply_updates(agent, wm_updates)
        agent = eqx.apply_updates(agent, pol_updates)
        agent = eqx.tree_at(lambda a: a.ac_stats, agent, stats)
        agent = update_slow_critic(agent, config)
        metrics = {**metrics, "loss/joint": loss}
        return agent, wm_opt_state, pol_opt_state, loss, metrics

    return wm_optimizer, pol_optimizer, step


def get_posterior_state(
    agent: Agent,
    prev_state: dict[str, jnp.ndarray],
    action: jnp.ndarray,
    obs: dict[str, jnp.ndarray],
    key: jax.Array,
    is_first: bool | jnp.ndarray = False,
) -> dict[str, jnp.ndarray]:
    """環境ループの1ステップ分。直前の状態・行動・今の観測から事後状態を返す。

    学習時の observe は系列をまとめて進めるが、行動中は観測が1件ずつ届く。
    ここで posterior を1回だけ呼ぶ。is_first のときは渡された状態と行動を捨て、
    ゼロ状態と零行動から始める。エピソード先頭には履歴が無いため。

    is_first は bool か、スカラーの jnp.bool_。JIT の中では jnp.where で分岐し、
    先頭とそれ以外で別コンパイルにならないようにする。
    """
    is_first = jnp.asarray(is_first, dtype=bool)
    zero_state = agent.rssm.initial()
    prev_state = jax.tree.map(
        lambda s, z: jnp.where(is_first, z, s), prev_state, zero_state
    )
    action = jnp.where(is_first, jnp.zeros_like(action), action)
    embed = agent.encoder(obs)
    post, _, _ = agent.rssm.posterior(prev_state, action, embed, key)
    return post


def _action_vector(
    agent: Agent,
    state: dict[str, jnp.ndarray],
    config: Config,
    key: jax.Array,
) -> tuple[jnp.ndarray, dict[str, Any]]:
    """事後状態から行動ベクトルを1つ返す。numpy には変換しない。"""
    if config.action_mode == "candidate":
        planner = CandidatePlanner()
        action_vec, info = planner.plan(agent, state, agent.act_space, config, key)
        return action_vec.astype(jnp.float32), info

    # 方策モードは方策ネットから引く。
    feat = agent.rssm.feature(state)
    dist = agent.policy(feat)
    action = dist.sample(seed=key)
    return action.astype(jnp.float32), {"efe": None}


def select_action(
    agent: Agent,
    state: dict[str, jnp.ndarray],
    config: Config,
    key: jax.Array,
) -> tuple[dict[str, jnp.ndarray], dict[str, Any]]:
    """現在の事後状態から行動を1つ選ぶ。

    config.action_mode で出どころが分かれる。評価に使う EFE の関数は同じで、
    行動列を誰が作るかだけが違う。
    - "candidate": 行動空間から horizon 長の列を作り（planner.kind が cem なら CEM で絞り込み）、
      EFE の和が最小の列の先頭を返す。方策ネットの重みは見ない。
    - "policy": 方策ネットの分布から行動を1つサンプルする。想像はここでは回さない。
    返り値は環境が受け取る行動辞書。最初のモデルは行動キーが1つ。
    収集ループは、この関数ではなく step_latent_and_action を使う。
    """
    act_key = next(iter(agent.act_space.keys()))
    action_vec, info = _action_vector(agent, state, config, key)
    return {act_key: np_from_jax(action_vec)}, info


def _log_terms_enabled(config: Config) -> bool:
    try:
        return bool(config.run.log_terms)
    except (AttributeError, KeyError):
        return True


def _efe_outs(
    agent: Agent,
    state: dict[str, jnp.ndarray],
    action_vec: jnp.ndarray,
    info: dict[str, Any],
    config: Config,
    key: jax.Array,
) -> dict[str, jnp.ndarray]:
    """行動を選んだときの EFE の各項（記録用）。キーは efe/*。

    efe/prag, efe/state_ig, efe/param_ig, efe/g は、選んだ列のホライズン分の和（候補モード）。
    *_first はそのうち実行する先頭 1 歩の値。方策モードでは、引いた行動で想像を 1 歩進めた値で、
    和と先頭は同じ。run.log_terms が偽なら、方策モードでは計算しない（空の辞書）。
    """
    settings = EFESettings.from_config(config)
    if config.action_mode == "candidate":
        total, first = info["best_terms"], info["first_terms"]
    else:
        if not _log_terms_enabled(config):
            return {}
        _, terms = imagine_step(agent, state, action_vec, settings, key)
        total = first = terms._asdict()
    outs = {f"efe/{k}": jnp.asarray(v, jnp.float32) for k, v in total.items()}
    outs.update({f"efe/{k}_first": jnp.asarray(v, jnp.float32) for k, v in first.items()})
    outs["efe/g"] = settings.g(EFETerms(**total))
    outs["efe/g_first"] = settings.g(EFETerms(**first))
    if "p_select" in info:  # 候補モードで選んだ列の確率（planner.select が argmin なら 1）
        outs["efe/p_select"] = jnp.asarray(info["p_select"], jnp.float32)
    return outs


class _PartsWithAux:
    """Agent に、計器の外から渡す値 param_aux を添えた部品の束（efe/param_source.py）。

    oracle_count では {"table": (A,)}（行動ごとの正解の情報利得）、laplace では
    {"cov", "mean", "noise"}（ベイズ線形回帰の事後）。属性は Agent へ委ねる。値を Agent の pytree に
    入れないのは、オプティマイザの対象にしないため。JIT の中で作って使うだけの Python の入れ物。
    """

    def __init__(self, agent: Agent, param_aux: dict):
        self._agent = agent
        self.param_aux = param_aux

    def __getattr__(self, name):
        return getattr(self._agent, name)


@eqx.filter_jit
def step_latent_and_action(
    agent: Agent,
    prev_state: dict[str, jnp.ndarray],
    prev_action: jnp.ndarray,
    obs: dict[str, jnp.ndarray],
    key_post: jax.Array,
    key_act: jax.Array,
    is_first: jnp.ndarray,
    config: Config,
    param_aux: dict | None = None,
) -> tuple[dict[str, jnp.ndarray], dict[str, jnp.ndarray], dict[str, jnp.ndarray]]:
    """観測1件から (事後状態, 行動辞書, 記録用の値) を返す。収集ループの1手。

    config（ハッシュ可能な Config）はコンパイルのキーに入る。is_first はスカラーの
    jnp.bool_ で、jnp.where で分岐するため、先頭とそれ以外で別コンパイルに
    ならない。重みが変わったあとのエージェントは、同じコンパイル結果を使う。

    記録用の値は EFE の各項（_efe_outs）。方策モードで項を計算する乱数は key_act から
    fold_in で作るので、行動のサンプルと事後の乱数は以前と変わらない。

    param_aux は計器の外から渡す値（efe/param_source.py の aux()）。oracle_count と laplace で使う。
    """
    state = get_posterior_state(
        agent, prev_state, prev_action, obs, key_post, is_first=is_first
    )
    parts = agent if param_aux is None else _PartsWithAux(agent, param_aux)
    action_vec, info = _action_vector(parts, state, config, key_act)
    outs = _efe_outs(parts, state, action_vec, info, config, jax.random.fold_in(key_act, 7))
    act_key = next(iter(agent.act_space.keys()))
    return state, {act_key: action_vec}, outs


@eqx.filter_jit
def arm_values(
    agent: Agent,
    obs: dict[str, jnp.ndarray],
    n_actions: int,
    config: Config,
    key: jax.Array,
    param_aux: dict | None = None,
) -> dict[str, jnp.ndarray]:
    """エピソード先頭の状態（obs を is_first として観測）から、各行動 1 歩の実用項とパラメータの項。各 (n_actions,)。

    記録用（run.log_arm_values）。バンディットでは「モデルが各腕の報酬と情報利得をどう見ているか」になる。
    計画と同じ evaluate_sequences_terms を、horizon 1 の one-hot の列に当てる。
    """
    from active_inference.efe.core import evaluate_sequences_terms

    k_post, k_eval = jax.random.split(key)
    zero_a = jnp.zeros((n_actions,), jnp.float32)
    state = get_posterior_state(agent, agent.rssm.initial(), zero_a, obs, k_post, is_first=True)
    parts = agent if param_aux is None else _PartsWithAux(agent, param_aux)
    seqs = jnp.eye(n_actions, dtype=jnp.float32)[:, None, :]
    terms = evaluate_sequences_terms(parts, state, seqs, config, k_eval)
    return {"prag": terms.prag[:, 0], "param_ig": terms.param_ig[:, 0]}


def np_from_jax(x: jnp.ndarray):
    """JAX 配列を numpy にする。環境の step は numpy を受け取る。"""
    import numpy as np

    return np.asarray(x)
