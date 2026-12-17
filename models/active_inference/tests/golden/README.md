# golden テスト：参考実装と私たちの JAX 実装の照合

[パラメータ情報利得の方針.md](../../パラメータ情報利得の方針.md) で参考にする 7 つのモデルについて、元の実装の出力を正解（golden）として保存し、私たちの JAX 実装が同じ値を出すかを確かめる。**JAX 側のテストがすべて通ることを、その部品の実装が完了した基準にする。**

比べるのは**関数単位**である。分布のパラメータ（平均・分散・ロジット）を入力にした式の部分だけを比べ、ネットワークの重みは移さない。

## 構成

```
golden/
  README.md
  api.py                      # JAX 側の関数の場所の対応表（ここだけ直せばよい）
  _io.py                      # fixture（.npz）の読み書き
  fixtures/*.npz              # golden の値（git に入れる）
  test_jax_param_ig.py        # JRD・Plan2Explore・OPAX
  test_jax_bald_categorical.py# 離散潜在の BALD（元実装がないので総当たりの厳密値と比べる）
  test_jax_state_ig.py        # LBS・Fountas・DAIf
  test_jax_dreamerv3_parts.py # unimix・symlog・twohot・λ-return
  reference/
    requirements.txt          # golden を作る環境（aif_ref）
    _ref.py                   # 参考コードを改変せずに読み込む道具
    test_ref_*.py             # 元の実装を動かすテスト。golden を作る
```

## 2 種類のテスト

| | 元の実装のテスト（`reference/test_ref_*.py`） | JAX 側のテスト（`test_jax_*.py`） |
|---|---|---|
| 動かすもの | `reference_codes/` の元のコード | 私たちの JAX 実装（`api.py` の対応表） |
| 環境 | conda 環境 `aif_ref`（torch・jax・chex）。jax だけを使うテストはコンテナでも動く | コンテナ `nakano_infant_project` |
| 確かめること | 元の実装の性質（例: 全員が同じ予測なら JRD が 0）。出力が fixture と一致すること | fixture の入力から、fixture の出力と同じ値が出ること |
| 依存がないとき | torch がなければ skip。`reference_codes/` は git に入っていないので、なければ skip | 実装がない関数は skip。`GOLDEN_STRICT=1` なら失敗 |

## 実行のしかた

### JAX 側（実装の完了判定）

```bash
docker exec -it nakano_infant_project bash
cd /workspace/models
python -m pytest active_inference/tests/golden -q -rs                      # 未実装は skip
GOLDEN_STRICT=1 python -m pytest active_inference/tests/golden -q          # 未実装も失敗にする（完了判定）
python -m pytest active_inference/tests/golden/test_jax_param_ig.py -q     # 1 ファイルだけ
```

**完了の基準**: 実装した部品のテストが、コンテナ（GPU）で `GOLDEN_STRICT=1` のまま通ること。

### 元の実装（golden を作り直すとき）

```bash
# 環境を作る（初回だけ）
conda create -n aif_ref python=3.10 numpy pytest
conda activate aif_ref
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "jax[cpu]==0.4.33" "chex==0.1.90"

cd proposed_model/models
JAX_PLATFORMS=cpu python -m pytest active_inference/tests/golden/reference -q                 # fixture と照合
GOLDEN_WRITE=1 JAX_PLATFORMS=cpu python -m pytest active_inference/tests/golden/reference -q  # fixture を作り直す
```

fixture は CPU で作る。GPU では bins などの値が 1e-6 程度ずれるので、許容誤差はそれを見込んで決めてある。

### 試作を試すとき

`GOLDEN_API_MODULE=モジュール名` を付けると、対応表を使わず、そのモジュールから同じ名前の関数を取る。正式な場所に置く前の試作を確かめるのに使う。

```bash
PYTHONPATH=/path/to/proto GOLDEN_API_MODULE=golden_proto GOLDEN_STRICT=1 python -m pytest active_inference/tests/golden -q
```

テストを作るときに、使い捨ての試作で JAX 側の 27 件がすべて通ることを CPU と GPU で確かめてある（試作はリポジトリには入れていない）。

## 各モデルの元の実装と、golden の作り方

| モデル | 元のコード | 読み込み方 | fixture |
|---|---|---|---|
| MAX | `MAX/utilities.py` の `JensenRenyiDivergenceUtilityMeasure`（速い版） | import。正規化は恒等、`decay=1` で分散の縮めを無効化 | `max_jrd` |
| Plan2Explore | `plan2explore/.../training/utility.py` 601-602 行 | **TF1 は動かせないので 2 行を numpy に写す**。元のファイルにその行があることをテストで照合する | `p2e_disagreement` |
| OPAX | `opax/.../active_learning_model.py` の `evaluate_for_exploration` | AST で関数を原文のまま取り出す（opax は jax 0.4.8 前提で import できない）。不確かさの 2 行はメソッドの中なので写し、行を照合する | `opax_reward_log*_al*` |
| LBS | `lbs-exploration/.../lbs.py` の `LBS.curiosity` | 本物の `__init__` で作り、`forward` だけを差し替える。stable_baselines3 は代役 | `lbs_curiosity` |
| Fountas 2020 | `deep-active-inference-mc/src/torchmodel.py` の `calculate_G`、`check_reward` | 本物のモデルを作り、ネットワークの呼び出しを「決めた配列を呼ばれた順に返す代役」に差し替える | `fountas2020_terms`、`fountas2020_dsprites_log_pref` |
| DAIf | `DAIf-.../src/utils/loss.py` の `CalcFreeEnergy.likelihood_expected` | import。`src/utils/utils.py`（pytorch_lightning などに依存）は代役 | `daif_efe_*` |
| DreamerV3 | `embodied/jax/outs.py`、`nets.py`、`heads.py`、`dreamerv3/agent.py` | `outs.py` はファイルから読み込む。`symlog`・`lambda_return` は AST で取り出す。bins の作り方はメソッドの中なので写し、行を照合する | `dreamerv3_*` |

離散潜在の BALD（`bald_cat`）は、参考にした論文の元実装がない。そのため `test_jax_bald_categorical.py` は、小さな場合（K=4、S=3、C=3）を総当たりで数え上げた厳密な相互情報量を正解にする。

## JAX 側の関数の約束

アンサンブルの軸はすべて**先頭 K** にする（MAX の元は `(n_actors, K, D)` なので、テストの中で入れ替える）。カテゴリ分布は**ロジット**で受け取る（正規化していなくてよい）。

| 名前（`api.py` のキー） | 置き場所 | 引数 → 戻り値 |
|---|---|---|
| `jrd_gaussian` | `efe/param_ig.py` | `(mean, var)`: `(K, ..., D)` → `(...,)` |
| `p2e_disagreement` | `efe/param_ig.py` | `(mean)`: `(K, ..., D)` → `(...,)`。K での分散（ddof=0）の D 平均 |
| `opax_reward` | `efe/param_ig.py` | `(mean, std, use_log=True, use_aleatoric=True)`: `(K, ..., D)` → `(...,)` |
| `bald_categorical_factorized` | `efe/param_ig.py` | `(logits)`: `(K, ..., S, C)` → `(...,)` |
| `bald_categorical_mc` | `efe/param_ig.py` | `(logits, key, num_samples)`: `(K, ..., S, C)` → `(...,)`。`num_samples` は jit で static |
| `gaussian_kl` | `efe/state_ig.py` | `(post_mean, post_std, prior_mean, prior_std)`: `(..., D)` → `(...,)` |
| `categorical_kl` | `efe/state_ig.py` | `(post_logits, prior_logits)`: `(..., S, C)` → `(...,)` |
| `fountas2020_terms` | `efe/papers.py` | `(log_pref (S,B), ps1_logvar (S,B,D), qs1_logvar (S,B,D), po_theta (S,B,3,64,W), po_s (同))` → `{"G","term0","term1","term2"}`、各 `(B,)` |
| `fountas2020_dsprites_log_pref` | `efe/papers.py` | `(o)`: `(B, 3, 64, W)` → `(B,)` |
| `daif_efe_terms` | `efe/papers.py` | `(predicted_obs (N,A,C,H,W), preferred_obs (1,C,H,W), prior, posterior, pref_std, use_logprob)` → `{"extrinsic","epistemic","loss"}`、各 `(N, A)`。prior / posterior は `{"mean","std"}` か `{"logits"}` |
| `unimix_logits` | `components/latent.py` | `(logits, unimix)` → 一様分布を混ぜた確率の対数 |
| `symlog`、`symexp` | `components/heads.py` | 要素ごと |
| `twohot_bins` | `components/heads.py` | `(n)` → `(n,)`。DreamerV3 の `symexp_twohot` と同じ |
| `twohot_target` | `components/heads.py` | `(x (...,), bins)` → `(..., n)`。重みの和は 1 |
| `twohot_mean` | `components/heads.py` | `(logits (..., n), bins)` → `(...,)` |
| `lambda_return` | `planners/actor_critic.py` | DreamerV3 と同じ `(last, term, rew, val, boot, disc, lam)`: `(B, T)` → `(B, T-1)` |

置き場所を変えたら `api.py` の対応表を直す。上の置き場所はすべて実装済み（2026-12-06）。旧 `efe.py` の中身は `efe/core.py` に移し、`efe/__init__.py` から再輸出している。実装の説明は [実装まとめ_パラメータ情報利得.md](../../実装まとめ_パラメータ情報利得.md)。

JAX 側のテストはコンテナで実行する。`aif_ref` 環境には distrax と elements が無いので、JAX 側は動かない（元の実装側の `reference/` は動く）。

## 元の実装について分かったこと

- **Fountas の term1 の符号**: コードは `-(H[p(s)] + H[q(s|o)])` である。同じファイルの `calculate_G_mean` のコメントの式 E[log Q(s|π) − log Q(s|o,π)] は H[q] を引く形で、符号が逆である。golden はコードのとおりに作り、そのことを `test_term1_sign_matches_code_not_comment` で記録した。`fountas2020` プリセットで符号を直すなら、golden とは別のオプションにする。
- **Fountas の選好**: `log_bernoulli(o, target)` は、観測 o を**サンプル**、上半分が 1 の目標画像を**確率**として扱う。目標が 0 か 1 なので、値は log(1e-5) にほぼ支配される。
- **Fountas の term2**: θ（Dropout）も変えたときの個別エントロピーの平均と、s だけ変えたときの個別エントロピーの平均の差である。BALD の H[E_θ p] − E_θ H[p] ではない。
- **DreamerV3 の TwoHot の pred**: bins は最大 ±4.8×10⁸ なので、確率 × bins の和で桁落ちする。CPU と GPU の差は bins の最大値の 3×10⁻⁸ 程度。テストの許容誤差は bins の最大値 × 10⁻⁶ にした。

## 許容誤差

| 対象 | rtol | atol | 理由 |
|---|---|---|---|
| 多くの関数 | 1e-5〜1e-4 | 1e-5 | float32 の計算順の違い |
| Fountas の各項 | 1e-4 | 1e-3 | 画像（3×64×W）の和で値が数百になる |
| DAIf の各項 | 1e-4 | 1e-2 | 画像の二乗誤差 / pref_std² で値が 1 万程度になる |
| TwoHot の bins | 1e-5 | 0 | GPU の expm1 のずれ |
| TwoHot の pred | 1e-5 | bins の最大値 × 1e-6 | 桁落ち（上記） |
| BALD のモンテカルロ | — | 0.03 | 20000 サンプルでの推定誤差 |
