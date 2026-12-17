# 状態の情報利得の過大評価：原因の切り分けと対処（実験計画.md の A4-1・A4-2）

2026-12-18。ブランチ `feature/a_chapter`。

## 要約

- **問い**：T 迷路で、深層モデルの状態の情報利得（`kl_mc`）は手がかりで約 1.1（上限 ln2 = 0.69）、情報のないおとりでも 0.3〜0.5 になる。原因はエンコーダの過信か、z が観測ノイズを抱えていることか。
- **方法**：`kl_mc` と同じ標本から、エンコーダを通さない相互情報量の下界（InfoNCE）と上界（Leave-One-Out）を出した（Poole et al. 2019）。手がかり・おとり・ノイズTV を全部入れた T 迷路で、位置ごとに比べた。
- **結果 1：過大評価は 2 つの部分からなる**（5 seed）。
  - エンコーダの過信（`kl_mc` − 上下界）：手がかり +0.2、ノイズTV **+0.74**。
  - z が観測ノイズを抱える（上下界そのもの）：おとり 0.36、ノイズTV 0.9、中央 0.19。デコーダの σ も真の値より小さい（おとり 0.24 対 0.3）。
  - `kl_mc` ではノイズTV（1.65）が手がかり（0.94）より高い。
- **結果 2：KL とデコーダの設定では分けられない**（22 条件 × 5 seed）。
  - KL を強くすると、ノイズと一緒に手がかりの情報も消える（手がかり 0.03、デコーダの σ が文脈の混合の広がり 1.0 になる）。中間の設定は両方を同じ割合で減らすだけ。
  - デコーダの σ の上限 `max_std` 1.0 ではノイズTV の σ = 3 を表せない。上げても、KL が弱いままなら z がノイズを持つ。
  - 分散を全体で 1 つにするヘッド（σ-VAE）は悪化した（σ 0.1 と 3 を同時に表せない）。
- **結果 3：行動では、推定法を InfoNCE に替えるだけで大きく良くなる**（10 seed、活用項 ＋ 状態の項、自分で集めたデータ）。
  - `kl_mc`：成功 **0.08**、ノイズTV へ 0.96 のエピソードで行く。
  - InfoNCE：成功 **0.76**、手がかりへ 0.93。ノイズTV へは 0.42 に減る。
  - KL を強めた設定は、どちらの推定法でも悪い（0.03〜0.39）。
- **結論**：
  1. 状態の情報利得の推定法は `infonce` を基準にする（B 以降の既定の候補）。追加の学習は不要で、計算は M×M の尤度の行列だけ。
  2. z が抱えるノイズ（おとり 0.36、ノイズTV 0.9）は残る。KL の設定では分けられないので、未来の予測に効く情報だけを数える推定法（A4-3）が次の候補。
  3. 手がかりの再訪問の値は、どの設定でも手がかりの初回と同じだった。データ（中央 → 手がかり → 腕）に再訪問が無いので、モデルの外挿と考え、結論には使わない。

## 1. 推定法

`efe/state_ig.py` の `mi_bounds`。`kl_mc` と同じ乱数の分け方で (z_m, o_m) を M 組引き、L[i, j] = log p(o_i | h′, z_j) から

- InfoNCE = mean_i [L[i,i] − log((1/M) Σ_j exp L[i,j])]（下界。ln M を超えない）
- LOO = mean_i [L[i,i] − log((1/(M−1)) Σ_{j≠i} exp L[i,j])]（上界）

どちらもデコーダの尤度だけを使い、エンコーダを通らない。`efe_mode: infonce | loo` で行動にも使える。線形ガウスの解析解で「InfoNCE ≤ 正解 ≤ LOO」を確かめた（`tests/test_state_ig_bounds.py`）。M = 64 では両者の差は 0.03 前後で、正解をよく挟む。

## 2. 結果 1：切り分け（`experiments/state_ig_probe.py`、seed 0〜4）

学習は従来の T 迷路の設定（`tmaze terms_state`、`run.pretrain scripted`）に、おとりとノイズTV を足したもの。開始時（中央）から各位置へ動いたときの値。M = 64、5 seed の平均。

| 位置 | 正解 | kl_mc | InfoNCE | LOO | デコーダの σ_y（真の値） |
|---|---|---|---|---|---|
| 手がかり | 0.69 | 0.94 ± 0.08 | 0.73 | 0.76 | 0.41（0.3） |
| おとり | 0 | 0.42 ± 0.05 | 0.35 | 0.37 | 0.24（0.3） |
| ノイズTV | 0 | 1.65 ± 0.04 | 0.89 | 0.93 | 0.90（3.0） |
| 中央 | 0 | 0.12 ± 0.01 | 0.18 | 0.20 | 0.10（0.1） |
| 手がかりの再訪問 | 0 | 0.84 ± 0.13 | 0.66 | 0.69 | 0.39（0.3） |

- おとりの上下界 0.36 は、デコーダの σ が 0.3 から 0.24 に縮んだぶんの ln(0.3/0.24) ≈ 0.22 よりやや大きい。z が y のノイズの一部を持ち、デコーダはそのぶん σ を小さくしている。
- ノイズTV ではデコーダの σ が上限 1.0 近く（0.90）に張り付き、残りを z が持つ。

## 3. 結果 2：設定のスイープ（`experiments/state_ig_bias.py`、各 5 seed）

`summary_g1.csv`、`summary_g2.csv`（results/state_ig_bias/）。主な行だけ。値は kl_mc / InfoNCE（M = 64）。

| 設定 | 手がかり（0.69） | おとり（0） | ノイズTV（0） | 中央（0） |
|---|---|---|---|---|
| 今（min_std 0.05、max_std 1、free_nats 0.1、rep_scale 0.1、beta_nll 0.5） | 0.94 / 0.74 | 0.42 / 0.36 | 1.65 / 0.90 | 0.12 / 0.18 |
| max_std 5 だけ | 0.94 / 0.88 | 0.46 / 0.44 | 1.77 / 0.97（σ 0.89） | 0.16 / 0.24 |
| free_nats 0、rep_scale 0.3（max_std 5） | 0.48 / 0.40 | 0.08 / 0.11 | 0.91 / 0.50 | 0.02 / 0.08 |
| free_nats 0、rep_scale 1、beta_nll 0（max_std 5） | 0.04 / 0.02（σ 1.03） | 0.02 / 0.02 | 0.05 / 0.03（σ 3.07） | 0.02 / 0.01 |
| beta_nll 0、rep_scale 0.1 | 2.50 / 0.92 | 1.08 / 0.55 | 2.02 / 0.50 | 1.10 / 0.41 |
| σ を全体で 1 つ（shared_gauss、max_std 5） | 1.53 / 0.09 | 1.41 / 0.01 | 1.26 / 0.44 | 1.90 / 0.00 |

- 文脈を z に書く費用とノイズを z に書く費用は、KL では同じ nats である。違いは「未来の予測に役立つか」だけなので、KL の強さでは両者を分けられない。結果はその予想どおりで、手がかりとおとりは一緒に増減した。
- `beta_nll` 0（普通の NLL）では、σ が真の値より縮み（中央 0.05 対 0.1）、z がさらにノイズを抱えた。
- エンコーダの過信（kl_mc − InfoNCE）は設定によって大きく変わる（beta_nll 0 で 1.6、shared_gauss で 1.4）。InfoNCE はそれに左右されない。

## 4. 結果 3：行動（`state_ig_bias --behav`、各 10 seed）

活用項 ＋ 状態の項（`terms_state`）。最初のデータはランダム（`run.pretrain none`、tmaze の既定の random_episodes 300）で、そのあとは自分で集める。評価 50 エピソードの平均（± 標準誤差）。各位置は「そのエピソードで訪れたか」。

| 設定 | 推定法 | 成功 | 手がかり | おとり | ノイズTV |
|---|---|---|---|---|---|
| 今 | kl_mc | 0.08 ± 0.03 | 0.35 | 0.04 | 0.96 |
| 今 | **infonce** | **0.76 ± 0.06** | 0.93 | 0.08 | 0.42 |
| free_nats 0、rep_scale 0.3 | kl_mc | 0.03 ± 0.01 | 0.40 | 0.05 | 0.97 |
| free_nats 0、rep_scale 0.3 | infonce | 0.10 ± 0.02 | 0.75 | 0.13 | 0.90 |
| 強い KL | kl_mc | 0.37 ± 0.05 | 0.25 | 0.28 | 0.28 |
| 強い KL | infonce | 0.39 ± 0.03 | 0.31 | 0.31 | 0.40 |

- 今の推定法では、ノイズTV に引き寄せられて課題に失敗する（ノイズTV 問題がそのまま起きている）。
- InfoNCE にすると手がかりを優先し、成功が 0.76 になる。ノイズTV へも 4 割のエピソードで寄るのは、z が抱えるノイズのぶん（InfoNCE で 0.89）が残っているため。
- KL を強めると、z が文脈を持たなくなり、報酬の腕を選べない（成功 0.37 前後はほぼ偶然。max_steps 4 で腕に入らない打ち切りもある）。

## 5. 次にやること

- `efe_mode: infonce` を、T 迷路の深層モデルの基準にする（EFE検証実験.md の設定の更新）。B の CommunicationEnv でも、状態の項はこれを使う。
- z が抱えるノイズは、予測に効く情報だけを数える推定法（A4-3。次の歩の事前分布の変化で測る）で対処する。
- 手がかりの再訪問を含むデータで、再訪問の値が 0 に下がるかを確かめる（今はデータの外）。

## 再現

コンテナ `nakano_infant_project` の中で、`PYTHONPATH=<worktree>/models`。

```bash
# 結果 1（1 本）
CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.state_ig_probe --ms 16 64 \
    --configs tmaze terms_state --run.pretrain scripted --env.tmaze.decoy True --env.tmaze.noise_tv True --seed 0
# 結果 2
python -m active_inference.experiments.state_ig_bias --grid g1 --seeds 0 1 2 3 4 --gpus 1 2 3 --jobs 3
python -m active_inference.experiments.state_ig_bias --grid g2 --seeds 0 1 2 3 4 --gpus 1 2 3 --jobs 3
# 結果 3
python -m active_inference.experiments.state_ig_bias --behav --seeds $(seq 0 9) --gpus 1 2 3 --jobs 3
```

結果ファイルは `results/state_ig_bias/`（probe の JSON、summary_g1.csv、summary_g2.csv、summary_behav.csv、behav/ の各 run）。

## 変更したファイル

| ファイル | 内容 |
|---|---|
| `efe/state_ig.py` | `mi_bounds`（InfoNCE 下界と LOO 上界） |
| `efe/names.py`、`efe/core.py`、`config.py` | `efe_mode: infonce / loo` |
| `components/heads.py`、`decoder.py`、`config.py`、`configs.yaml` | `obs_head.vector: shared_gauss`（σ をキーごとに 1 つ学習） |
| `experiments/state_ig_probe.py` | 推定法の比較（`--ms`）とデコーダの σ |
| `experiments/state_ig_bias.py`（新規） | 設定のスイープ（g1、g2）と行動の比較（`--behav`） |
| `tests/test_state_ig_bounds.py`（新規） | 線形ガウスでの上下界、ln M の頭打ち、kl_mc との一致、shared_gauss |
