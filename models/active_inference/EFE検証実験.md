# EFE の各項の検証実験

[実装したい環境.md](実装したい環境.md) の検証を回すための説明書。期待自由エネルギー（EFE）の 3 つの項を、ほかの項が理論上 0 になる環境で 1 つずつ確かめ、最後に全部を組み合わせる。

| 項 | 記号 | 設定のキー | 見る環境 |
|---|---|---|---|
| 活用項（選好 C の期待値） | prag | `pragmatic_weight` | Nav2D、Mountain Car（3 章） |
| 状態の情報利得 I(s; o) | state_ig | `efe_mode`、`epistemic_weight` | T 迷路（1 章） |
| パラメータの情報利得 I(θ; o) | param_ig | `efe.param_ig`、`efe.param_weight` | バンディット（2 章） |
| 3 つ全部 | | | 学習ありの T 迷路 ＋ おとり（4 章） |

行動を選ぶものは 2 種類ある。

- **model**: 深層モデル（RSSM と候補型の計画）。検証したい本体。
- **oracle**: 環境の生成モデルを正しく知っている、厳密なベイズ EFE エージェント（[analytic/oracle/](analytic/oracle/)）。「正しく実装した EFE ならこう動く」という正解を出す。中身は 5 章。モデルが予測どおりに動かないとき、原因が EFE の考え方にあるのか、深層モデルの学習にあるのかを分けるために使う。

model には、世界モデルを学習するデータの集め方も 3 通りある（[実装したい環境.md](実装したい環境.md) の冒頭。探索の能力と学習の能力を分ける）。

| `--data`（スイープ） | 設定 | 中身 |
|---|---|---|
| `self` | `run.pretrain none` | 1 周目は一様ランダム、そのあとは自分で集める |
| `scripted` | `run.pretrain scripted` | 1 周目は「良いデータ」（[analytic/scripted.py](analytic/scripted.py)）、そのあとは自分で集める |
| `scripted_frozen` | `run.pretrain scripted`、`run.freeze_wm True` | 良いデータで学習したあと、世界モデルを固定する（「パラメータ既知」の近似） |

---

## 1. 始め方

コンテナの中で `/workspace/models` から動かす。コンテナ名は `.env` の `CONTAINER_NAME`（今は `nakano_infant_project`）。

```bash
docker exec -it nakano_infant_project bash
cd /workspace/models
```

### 1 本だけ回す

DreamerV3 と同じく `--configs` でブロックを重ね、残りの `--key value` で上書きする。ブロックは [configs.yaml](configs.yaml) にある。

```bash
# oracle（数秒〜数十秒。GPU は使わない）
JAX_PLATFORMS=cpu python -m active_inference.train \
  --configs tmaze tmaze_tv terms_state --run.agent oracle \
  --logdir /workspace/logs/efe_bench/manual/oracle_tv_state

# 深層モデル。oracle を横に付けて、同じ軌道での正解の項も記録する
CUDA_VISIBLE_DEVICES=0 python -m active_inference.train \
  --configs tmaze tmaze_tv terms_all --run.shadow_oracle True \
  --logdir /workspace/logs/efe_bench/manual/model_tv_all
```

| ブロック | 中身 |
|---|---|
| 環境 | `tmaze`、`tmaze_tv`（＋ノイズTV）、`tmaze_learn`（＋おとり、平均を学習）、`bandit`、`bandit_swap`（累計 1500 回で μ と σ を逆順）、`nav2d`、`mountain_car` |
| 項 | `terms_prag`（活用のみ）、`terms_state`（＋状態）、`terms_param`（＋パラメータ）、`terms_all`（全部）、`ig_bug`（曖昧さ抜き） |
| 小さくする | `tiny`（テスト用の小さなモデル） |

環境ブロックは先に、項のブロックはあとに置く。

### まとめて回す: efe_sweep.py

```bash
# oracle の全スイープ（全部で数分）
for s in sigma_cue gamma tv bandit nav2d conditions beta; do
  python -m active_inference.experiments.efe_sweep --sweep $s --agent oracle --seeds 0 1 2 --jobs 12
done

# 深層モデル（時間がかかる。1 本あたり数分〜数十分）
CUDA_VISIBLE_DEVICES=0 python -m active_inference.experiments.efe_sweep \
  --sweep conditions --agent model --data self scripted --seeds 0 1 2 --jobs 3

# 何が回るかだけ見る
python -m active_inference.experiments.efe_sweep --sweep beta --agent both --dry_run
```

- `--agent oracle | model | both`。gamma は oracle だけ、mountain_car はモデルだけ。
- 知らない引数は、そのまま train に渡る。例: `--n_rounds 3 --run.eval_episodes 10`。
- `scores.jsonl` がすでにある run は飛ばす。やり直すときは `--force` を付ける。
- 出力は `/workspace/logs/efe_bench/<sweep>/<run>/`。run 名は `<agent>_<条件>[_<data>]_s<seed>`。各 run の標準出力は `stdout.txt` に入る。

### 図を作る: efe_plot.py

```bash
python -m active_inference.experiments.efe_plot --sweep sigma_cue
```

`/workspace/logs/efe_bench/<sweep>/plots/` に PNG と `summary.csv`（run ごとの最終値）を書く。同じ図を scope にも画像として書く（`<sweep>/summary/scope/`）。図の文字は英語にしている。コンテナに日本語フォントがないため。

### 見る: scope_viewer

```bash
python -m scope_viewer --basedir /workspace/logs/efe_bench
```

ホストの `http://localhost:8000` を開く（ポートは `.env` の `SCOPE_PORT`。リモートなら `ssh -L 8000:localhost:8000 <host>`）。左で実験（= スイープ）と run を選び、キーを選ぶと曲線が重なる。図は run「summary」の `plots/*` にある。

### テスト

```bash
python -m pytest active_inference/tests/test_oracle.py      # oracle が予測表を再現するか（数秒）
python -m pytest active_inference/tests/test_analytic.py    # 0 章の閉形式
GOLDEN_STRICT=1 python -m pytest active_inference/tests     # 全部（GPU で 10 分ほど）
```

---

## 2. 記録されるもの

DreamerV3 と同じ形で記録する（[logger.py](logger.py)）。

```
<logdir>/
  config.yaml     実行時の設定（そのまま --configs なしで再現できる）
  metrics.jsonl   1 エピソード 1 行。学習の損失も混ざる
  scores.jsonl    episode/score だけ
  scope/          scope_viewer が読む
  stdout.txt      （スイープのときだけ）
```

横軸 `step` は環境のステップ数。

### キー

| キー | 意味 |
|---|---|
| `episode/score`、`episode/length`、`episode/count` | 報酬の和、歩数、何本目か |
| `epstats/log/<名前>/avg`、`/max`、`/sum` | 環境の正解の量（`log/*`）のエピソード内の平均・最大・和。エージェントは読まない |
| `epstats/efe/<項>` | モデルが選んだ行動列の、各項の和をエピソード内で平均したもの |
| `epstats/efe/<項>_first` | その列の先頭 1 歩の値。oracle と比べるのはこちら |
| `epstats/oracle/<項>`、`<項>_first` | oracle の値。oracle が行動するときは自分の列の値。shadow では、モデルが選んだ行動の先頭 1 歩の値（`_first` だけ） |
| `epstats/oracle/p_action` | oracle が選んだ行動の確率。1 に近いほど迷いがない |
| `train/loss/*`、`train/state/*` | 世界モデルの損失と潜在の統計 |
| `eval_*` | 学習のあと、更新なしで回した `run.eval_episodes` 本。キーは上と同じで、頭に `eval_` が付く |
| `policy_video` | `run.video_every` 本ごとのエピソードの動画 |

`<項>` は `prag`、`state_ig`、`param_ig`、`g`。`g` は重み付き和の符号を反転した $G$ で、小さいほど選ばれる。

$$
G = -\sum (\text{重み} \times \text{項})
$$

### 期待自由エネルギーと自由エネルギー

項の値は 2 か所に残る。どちらもエピソードやミニバッチで平均したスカラーで、ステップごとの時系列にはしていない。

**期待自由エネルギー（行動を選ぶときの G）** は、選んだ行動の項が遷移に載り、エピソードの終わりに平均される。候補モード（この検証の model）は毎歩計算する。1 周目の一様ランダムは方策が `outs` を空で返すので、`efe/*` は付かない。

| 記録されるキー | 1 歩の中身 | ファイルに残る形 |
|---|---|---|
| `epstats/efe/prag`、`state_ig`、`param_ig` | 選んだ行動列の、その項のホライズン分の和 | エピソード内の平均 |
| 同じ名前に `_first` | その列の先頭 1 歩 | その値のエピソード内平均 |
| `epstats/efe/g`、`g_first` | 上の $G$ | 同左 |
| `epstats/oracle/` も同じ名前 | oracle が計算した同じ量 | oracle が行動するときは列の和と先頭。shadow では `_first` だけ |

方策モードの学習更新では、想像の中の項のバッチ平均が `train/efe/prag`、`train/efe/state_ig`、`train/efe/param_ig` と `train/policy/efe`（G）に入る。この検証の model は候補モードなので、学習更新の側には EFE の項は出ない。見るのは `epstats/efe/*`。

**変分自由エネルギー（世界モデルの学習損失）** は `train/loss/*`。recon + reward + kl の和が、変分自由エネルギーに当たる学習目標である（[agent.py](agent.py) の `world_model_loss`）。

| キー | 中身 |
|---|---|
| `train/loss/recon` | 観測の再構成（負の対数尤度）のバッチ平均 |
| `train/loss/reward` | 報酬予測の負の対数尤度 |
| `train/loss/kl` | 事前側 `dyn` と事後側 `rep` を係数で足した KL。`free_nats` 未満の時刻は定数 |
| `train/loss/dyn`、`train/loss/rep` | その内訳 |
| `train/loss/total` | recon + reward + kl。補助の頭は含まない |
| `train/loss/aux`、`ensemble`、`embed_head`、`latent_kl_head` | 補助の頭。その頭があるときだけ |
| `train/state/prior_entropy`、`post_entropy` | 事前・事後エントロピーのバッチ平均 |

出るのは勾配更新の 1 回目と、その後 10 回ごと。ステップごとの自由エネルギーや、観測キーごとの再構成は残らない。`free_nats` で切る前の KL も別キーにはしない。標準出力のフィルタは `train/loss` だけを出すので、`train/state/*` は `metrics.jsonl` と scope にだけ残る。oracle は学習しないので、こちらのキーは無い。

### 環境ごとの `log/*`

`/max` を取ると「そのエピソードで一度でもそうなったか」になる。訪問率は `epstats/log/at_cue/max` の平均。

| 環境 | log |
|---|---|
| T 迷路 | `context`（L=0、R=1）、`at_cue`、`at_tv`、`at_decoy`、`at_left`、`at_right`、`success`、`fail`、`y_info`（その位置の I(c; y)。手がかり腕だけ正） |
| バンディット | `arm`、`regret`（μ* − μ_a）、`best`、`noisy`（最も σ の大きい腕なら 1）、`swapped`、`info_gain_true`（その腕の 1 回目の情報利得） |
| Nav2D | `dist`（goal までのマンハッタン距離）、`at_goal`、`t_reach`（初めて着いた時刻。着かなければ −1）、`optimal_len`（最短歩数） |
| Mountain Car | `pos`、`max_pos`、`success` |

---

## 3. 実験ごとの中身

各節の「oracle の結果」は seed 0〜2 の値（`efe_sweep --agent oracle --seeds 0 1 2`）。モデルの合格の基準は、この値と同じ向きの差が出ること。

### 0 章 単体テスト（[tests/test_analytic.py](tests/test_analytic.py)）

この章は環境を回す実験ではない。エージェントを動かす前に、項の数値を出す関数が、答えの分かっている式と一致するかを pytest で確かめる。

「線形ガウス」は、T 迷路でも RSSM でもない。テストの中だけに作る、次の生成モデルのことである。

```mermaid
flowchart LR
  s["隠れ状態 s ~ N(m, σ_s²)"] --> o["観測 o = s + ε"]
  eps["ノイズ ε ~ N(0, σ_o²)<br/>s とは独立"] --> o
```

観測の式が状態の一次式（ここでは係数 1 の足し算）で、状態もノイズもガウスなので線形ガウスと呼ぶ。このとき状態と観測の相互情報量は分散の比だけで書けて、平均 $m$ には依らない。

$$
I(s; o) = \frac{1}{2} \log \left(1 + \frac{\sigma_s^2}{\sigma_o^2}\right)
$$

$\sigma_s$ が観測ノイズ $\sigma_o$ より大きいほど、観測は状態について多くの情報を持つ。平均の取り方は深層モデルの `efe_mode: kl_mc` と同じ形で、実装は `efe/state_ig.gaussian_kl` である。手順と回数は下のフローチャートのとおり。

### 流れ

4 つのテストは別々に実行する。環境、RSSM、エピソードはない。重みの勾配更新もない。矢印は実行順。サンプルをまたいで信念やパラメータを持ち越す箇所だけ「更新」と書いてある。

**状態の情報利得。** テスト関数へ渡すのは、隠れ状態の事前の平均と、二つの分散である。未知なのは、その回にサンプルする $s$ の値だけである。

```mermaid
flowchart TB
  give["テスト関数へ 1 回渡す<br/>事前の平均 m = 0.3<br/>隠れ状態 s の分散 σ_s² と、観測ノイズ ε の分散 σ_o²<br/>組1: σ_s² = 1、σ_o² = 1<br/>組2: σ_s² = 4、σ_o² = 0.25<br/>組3: σ_s² = 0.1、σ_o² = 2"]
  loop["上の 3 組それぞれで、観測 o を 200,000 個作る<br/>1 個の事後は、次の o を作るときの事前にしない"]
  samp["観測 o を 1 個作るとき<br/>s を N から 1 回サンプルする。平均は m、分散は σ_s²<br/>ε を N から 1 回サンプルする。平均は 0、分散は σ_o²<br/>o はサンプルせず、s + ε として計算する"]
  post["その観測 o 1 個から、隠れ状態の事後 q を式で 1 回計算する<br/>事後の s はサンプルしない"]
  kl["その事後 q と、最初の事前 p の KL を 1 個計算する"]
  avg["その組の KL 200,000 個の平均を 1 回とり<br/>閉形式の I と 1 回比べる"]
  give --> loop --> samp --> post --> kl --> avg
```

ばらつきの確認は、同じ「$s$ を 1 回、$\varepsilon$ を 1 回、事後は式、KL を 1 個」を、平均に使う観測の個数 $M$ だけ変えてくり返す。

```mermaid
flowchart TB
  give["テスト関数へ 1 回渡す<br/>事前の平均 m = 0<br/>隠れ状態 s の分散 σ_s² = 2<br/>観測ノイズ ε の分散 σ_o² = 0.5"]
  mloop["観測の個数 M を 8、64、512 の 3 通りにする"]
  rep["各 M で、KL の平均を 400 本作る"]
  one["1 本は、観測 o を M 個作って KL を M 個計算し、その平均を 1 個にする<br/>1 本の中でも、事後は次の o の事前にしない"]
  see["400 本の標準偏差を M ごとに 1 回計算する<br/>M が 8 から 512 へ 64 倍になると、標準偏差が約 8 分の 1 になることを見る"]
  give --> mloop --> rep --> one --> see
```

**混合ガウス。** テスト関数へ渡すのは、文脈 $c$ の確率と、$c$ ごとの $y$ の平均・標準偏差である。渡したあとは更新しない。未知なのは、サンプルするときの $c$ と $y$ である。

```mermaid
flowchart TB
  match["照合用の分布をテスト関数へ 1 組渡す<br/>c = L の確率 0.5、c = R の確率 0.5<br/>y の平均は c = L で −1、c = R で +1<br/>y の標準偏差は L も R も 0.7"]
  quad["この分布の I を求積で 1 回計算する<br/>L と R の各成分で、Gauss–Hermite の積分点を 64 点使う<br/>c も y も乱数では引かない"]
  mc["c と y の組を 400,000 組サンプルする<br/>1 組につき、c を上の確率から 1 回引く<br/>y を、引いた c の正規分布から 1 回引く"]
  cmp["求積で得た I と、40 万組から計算した I を 1 回比べる"]
  match --> quad --> cmp
  match --> mc --> cmp
  other["照合用とは別に、分布のパラメータだけ変えて I を求める"]
  lim["テスト関数へ別の分布を渡し、I を求積で計算する。乱数サンプルはしない<br/>平均 −1 と +1、標準偏差 0.01 を 1 回<br/>同じ平均、標準偏差 100 を 1 回<br/>平均 0 と 0、標準偏差 3 を 1 回。これがノイズTV"]
  sweep["y の標準偏差だけを変えて、I を求積で 6 回計算する。乱数サンプルはしない<br/>標準偏差は 0.1、0.3、0.5、1、2、4<br/>平均は c = L で −1、c = R で +1 のまま"]
  other --> lim
  other --> sweep
```

**パラメータの情報利得。** 隠れ状態はない。テスト関数へ渡すのは、未知の平均 $\mu$ に置く事前と、観測ノイズの分散である。$n = 0$ のときの情報利得は次式で、2 章のバンディットが使う。

$$
\frac{1}{2} \log \left(1 + \frac{v}{\sigma^2}\right)
$$

```mermaid
flowchart TB
  give["テスト関数へ 1 回渡す<br/>μ の事前: 平均 0、分散 v = 2<br/>観測 y のノイズ分散 σ² = 0.5"]
  formula["観測回数 n を 0 から 9 まで変え、情報利得の式を 10 回評価する<br/>y はサンプルしない<br/>事前の平均も分散も更新しない"]
  upd["事前の平均と分散を、共役更新で 5 回書き換える<br/>開始時は平均 0、分散 2<br/>各回に観測 y = 1 を定数として渡す。y はサンプルしない<br/>更新した平均と分散を、次の回の事前にする"]
  check["5 回更新したあとの分散を、観測回数 n = 5 の式が出す分散と 1 回比べる"]
  noise["同じ事前分散 v = 2 のまま、観測ノイズの分散だけ変えて式を 2 回評価する<br/>1 回目は σ² = 10、2 回目は σ² = 0.5<br/>y はサンプルしない。事前は更新しない"]
  give --> formula
  give --> upd --> check
  give --> noise
```

5 回の更新にエピソードの区切りはない。比べるのは 5 回目の分散だけで、5 回目の平均は比べない。

**活用項。** 隠れ状態も、未知のパラメータもない。3 章の Nav2D が使う形である。

```mermaid
flowchart TB
  give["テスト関数へ 2 つのガウスを 1 回渡す。渡したあとは更新しない<br/>予測 Q: 平均 0.4、分散 0.3<br/>選好: 平均 1.0、分散 0.2"]
  samp["観測 o を、予測 Q から 400,000 回サンプルする"]
  avg["400,000 個それぞれの log 選好を計算し、その平均を 1 回とる<br/>その平均を、閉形式の値と 1 回比べる"]
  give --> samp --> avg
```

### 1 章 状態の情報利得: T 迷路（`tmaze`、`tmaze_tv`）

位置は 4 つ（`tmaze_tv` ではノイズTV が 5 つ目）。遷移は迷路の壁ではなく、どの位置からどの位置へも 1 歩で動ける。図の線は「手がかりと左右が何をする場所か」を示すためのもので、通れる経路ではない。

```mermaid
flowchart TB
  cue["手がかり<br/>y ~ N(∓1, σ_cue²)<br/>文脈 c の情報がある"]
  center["中央<br/>y ~ N(0, σ²)"]
  left["左腕<br/>c = L なら +1、R なら −1<br/>入ると終了"]
  right["右腕<br/>c = R なら +1、L なら −1<br/>入ると終了"]
  tv["ノイズTV（tmaze_tv だけ）<br/>y ~ N(0, 3²)<br/>ばらつくが c とは無関係"]
  cue --- center
  left --- center
  right --- center
  center --- tv
```

項をオンにしたときの通り道。活用＋状態は手がかりで c を読んでから正しい腕へ入る。曖昧さ抜きは、c と無関係でも y のばらつきが大きい TV に居続ける。活用のみは手がかりを読む理由がない。

```mermaid
flowchart LR
  subgraph good["活用＋状態"]
    a1[中央] --> a2[手がかり] --> a3[正しい腕]
  end
  subgraph bug["曖昧さ抜き"]
    b1[中央] --> b2[ノイズTVに居続ける]
  end
  subgraph only["活用のみ"]
    c1[中央] --> c2[左右のどちらかへ直行]
  end
```

**構成**（[envs/tmaze.py](envs/tmaze.py)）
- 位置: 中央・手がかり・左・右。`tmaze_tv` ではノイズTV が 5 つ目、4 章ではおとりが 5 つ目。番号は center=0、cue=1、left=2、right=3、その後ろに tv、decoy の順。
- 行動は移動先の one-hot。今いる場所は遷移に使わない。番号 i を選ぶと、どこからでも次の場所は i になる。同じ番号を選ぶとその場に留まり、y だけ引き直す。通路を 1 マスずつ歩くルールはない。
- エピソードの最初は、行動の前に中央にいる。文脈 c は L か R が等確率。c = L なら左が正しく、c = R なら右が正しい。この c は観測に含まれない。
- 左右の腕に入った歩で終わる（終端）。正しい腕なら +1、逆なら −1。それ以外の場所の報酬は 0。4 歩で腕に入らなければ、終端ではなく打ち切り。

| 行動 | 次の場所 | 報酬 | エピソード |
|---|---|---|---|
| 0 | 中央 | 0 | 続く |
| 1 | 手がかり | 0 | 続く |
| 2 | 左腕 | $c = \mathrm{L}$ なら $+1$、$c = \mathrm{R}$ なら $-1$ | 終端 |
| 3 | 右腕 | $c = \mathrm{R}$ なら $+1$、$c = \mathrm{L}$ なら $-1$ | 終端 |
| 4（`tmaze_tv`） | ノイズTV。$c$ とは無関係 | 0 | 続く |
| 4（4 章） | おとり。$c$ とは無関係 | 0 | 続く |

着いた場所で引く $y$ は次のとおり。左右の腕の $y$ は報酬と無関係。

| 場所 | $y$ |
|---|---|
| 中央、左腕、右腕 | $N(0,\, \sigma^2)$ |
| 手がかり | $c = \mathrm{L}$ なら $N(-1,\, \sigma_{\mathrm{cue}}^2)$、$c = \mathrm{R}$ なら $N(+1,\, \sigma_{\mathrm{cue}}^2)$ |
| ノイズTV | $N(0,\, 3^2)$ |
| おとり | $N(0.5,\, \sigma_{\mathrm{cue}}^2)$ |

観測は、移動後の位置の one-hot と、その場所で引いた y。報酬は y とは別のスカラーで、左右の腕に入ったときだけ 0 でない。

**パラメータの情報利得**は、1 章では行動に使わない。`terms_state`、`terms_prag`、`ig_bug` はどれも `efe.param_weight: 0` で、`efe.param_ig` は既定の `none`。oracle は `oracle.learn: False` なので、手がかりの平均を真の値 ±1 に固定し、param_ig は常に 0。エピソードの中で更新するのは文脈の信念 b = P(c = R) だけで、これはパラメータではなく、次のエピソードで 0.5 に戻る。深層モデルも EFE のパラメータ項は計算しない。世界モデルの重みは変分自由エネルギーで更新する（`freeze_wm` のときを除く）。その重み更新は、EFE の param_ig とは別物である。真の μ をネットワークに数値として渡す入り口はない。

**予測と見るもの**

| スイープ | 条件 | 予測 | 見るキー / 図 |
|---|---|---|---|
| `tv` | 活用＋状態（`terms_state`） | 手がかりへ行ってから正しい腕へ。TV には行かない | `at_cue/max` ≈ 1、`at_tv/max` ≈ 0、`success/max` ≈ 1。`plots/tv.png` |
| `tv` | 曖昧さ抜き（`ig_bug`） | ノイズTV に居続ける | `at_tv/max` ≈ 1、success ≈ 0 |
| `tv` | 活用のみ（`terms_prag`） | 情報を取りに行く理由がない | 手がかり訪問は偶然だけ |
| `sigma_cue` | 状態・曖昧さ抜き × σ_cue | σ_cue を上げると手がかり訪問が下がる | `plots/cue_vs_sigma.png` |
| `gamma` | 方策精度 γ（oracle だけ） | γ が小さいと行動がばらつく | `plots/cue_vs_gamma.png` |

**oracle の結果**: seed 0〜2 の 3 本。値は summary.csv（後半の平均）。

| 条件 | 手がかり | TV | 成功 |
|---|---|---|---|
| `tv` 活用＋状態 | 1.00 | 0.00 | 1.00 |
| `tv` 曖昧さ抜き | 0.00 | 1.00 | 0.00 |
| `tv` 活用のみ | 0.22〜0.46 | 0.18〜0.32 | 0.56〜0.70 |
| `sigma_cue` 活用＋状態 σ_cue = 0.1 / 0.6 / 1 / 2 / 4 | 1 / 1 / 1 / 0.84 / 0.55 | – | 1 / 0.98 / 0.86 / 0.64 / 0.58 |
| `gamma` 活用＋状態 γ = 0.5 / 1 / 2 / 4 / 16 | 0.41 / 0.61 / 0.77 / 0.99 / 1 | – | 0.60 / 0.76 / 0.89 / 0.99 / 1 |

予測どおり。補足が 2 つある。
- 活用のみの手がかり訪問が 0 でないのは、G が同点の行動を等確率で選ぶから（偶然見たあとは正しい腕へ行けるので、成功は 0.5 より少し上がる）。
- 曖昧さ抜き × `sigma_cue`: σ_cue = 0.1 では手がかりへ行かない。微分エントロピーは負になりうるので、σ_cue が小さいと手がかりの予測エントロピーが負になり、行くと G が悪くなる。σ_cue ≥ 1 では手がかりに居続けて腕に入らない（成功 0）。予測エントロピーは見ても減らないので、何度でも稼げるため。

### 2 章 パラメータの情報利得: バンディット（`bandit`、`bandit_swap`）

選んだ腕が行動そのものなので、隠れ状態はない。未知なのは腕の平均だけ。最後の腕だけ分散が大きく、平均は凡庸。

```mermaid
flowchart LR
  a0["腕 0<br/>μ = 0.0<br/>σ = 0.5"]
  a1["腕 1<br/>μ = 0.3<br/>σ = 0.5"]
  a2["腕 2<br/>μ = 0.6<br/>σ = 0.5"]
  a3["腕 3 最良<br/>μ = 1.0<br/>σ = 0.5"]
  a4["腕 4 高ノイズ<br/>μ = 0.5<br/>σ = 3.0"]
```

1 回あたりのパラメータの情報利得は次式。同じ事前分散でも、$\sigma = 3$ の腕は $\sigma = 0.5$ の腕よりこの値が小さい。引くたびに事後分散 $v$ が縮むので、情報利得は下がっていき、探索から活用へ移る。

$$
\frac{1}{2} \log \left(1 + \frac{v}{\sigma^2}\right)
$$

```mermaid
flowchart TB
  param["パラメータの項"] --> best["序盤は試し、その後は腕 3。腕 4 には寄らない"]
  prag["活用のみ"] --> stick["最初に値が良かった腕に張り付く"]
  ent["曖昧さ抜き<br/>予測エントロピー"] --> noisy["腕 4 に張り付く"]
```

`bandit_swap` は、学習したあとに世界が変わるかを見るための条件である。環境を作ってからの累計 1500 回（100 回 × 15 エピソード。全 30 エピソードの半分）で、μ と σ の並びを両方とも逆順にする。

| 腕 | 前の $\mu$ | 前の $\sigma$ | 後の $\mu$ | 後の $\sigma$ | |
|---|---:|---:|---:|---:|---|
| 0 | 0.0 | 0.5 | 0.5 | 3.0 | 高ノイズはこちらへ移る |
| 1 | 0.3 | 0.5 | 1.0 | 0.5 | 新しい最良 |
| 2 | 0.6 | 0.5 | 0.6 | 0.5 | |
| 3 | 1.0 | 0.5 | 0.3 | 0.5 | それまでの最良 |
| 4 | 0.5 | 3.0 | 0.0 | 0.5 | それまでの高ノイズ |

見たかったのは、事後が一度縮んだあと、忘却（`oracle.forget`）がないと探索が戻らないことである。実際には入れ替え幅が大きく、前の最良の腕の値が下がるので、活用項だけでも腕を替えられた。忘却で探索が戻る様子を見るには、入れ替えを小さくする必要がある。

`oracle.forget` に対応する深層モデルの部品はない。スイープは model の run にもこの値を渡すが、読むのは oracle（行動するときと、shadow の `oracle/*`）だけである。モデルの重み、アンサンブル、行動は forget が 0 でも 0.01 でも同じになる。oracle の忘却は、平均の推定 m を動かさずに事後分散 v だけを広げる。その結果 $\frac{1}{2}\log(1 + v/\sigma^2)$ が上がり、また腕を試す。深層モデルのパラメータ項はアンサンブルの食い違い（`bald_cat`）なので、対応させるならその食い違いを意図的に広げる操作になるが、それは実装していない。新しい `value` で RSSM の重みが変わるのは、忘却なしの oracle が r で m と v を更新する側に近い。この実験のリプレイは容量 10 万で、実際の歩数は千程度なので、入れ替え前のデータもバッファに残る。

**構成**（[envs/bandit.py](envs/bandit.py)）
- 5 本の腕。最後の腕は高ノイズで、平均は凡庸。

$$
\mu = (0,\ 0.3,\ 0.6,\ 1.0,\ 0.5),
\qquad
\sigma = (0.5,\ 0.5,\ 0.5,\ 0.5,\ 3.0)
$$
- 行動は引く腕の one-hot。選んだ腕は行動そのものなので、T 迷路のような隠れ文脈はない。状態の情報利得は、oracle では構造上 0。この検証の項ブロック `terms_param` は `epistemic_weight: 0` なので、深層モデルの行動にも状態の項は入らない。
- 観測はある。`value` が、直前に引いた結果 $r \sim N(\mu_k, \sigma_k^2)$（やり直し直後だけ 0）。手がかりや位置の観測はない。報酬はこれとは別に、選好の対数。`pref: linear` なら $\lambda r$。`gauss` なら下式。報酬はエンコーダに入れない。

$$
-\frac{(r - r^*)^2}{2\sigma_C^2}
$$

- 深層モデルはほかの環境と同じ収集と RSSM の学習で回る。エンコーダが見るのは `value`、RSSM に入る行動は腕の one-hot。世界モデルが学ぶのは「この腕を引くと value がどの分布になるか」で、$\mu_k$ という変数は持たない。パラメータの情報利得は、上の $\frac{1}{2}\log(1 + v/\sigma^2)$ ではなく、アンサンブルが次の潜在 $z'$ について食い違う量（`bald_cat`）で代用する。
- 1 エピソードで 100 回引く。μ と σ は、`bandit_swap` の累計 1500 回まで変わらない。oracle の事後はエピソードをまたいで持ち越す。

**予測と見るもの**（スイープ `bandit`、`plots/bandit.png`、`plots/terms.png`）
- パラメータの項: 腕ごとの情報利得は $\frac{1}{2}\log(1 + v/\sigma^2)$。引くたびに下がり、探索から活用へ移る。累積リグレットは対数的に伸びる。
- 高ノイズの腕には寄らない。1 回あたりの情報利得が小さいため（$\frac{1}{2}\log(1 + 1/9) \approx 0.05$）。`noisy/avg` ≈ 0。
- 曖昧さ抜き（予測エントロピー）では、高ノイズの腕に寄る。予測誤差型の好奇心と同じ失敗。
- `bandit_swap`: 入れ替えに追従するか。忘却なしでも活用項で追従できる入れ替え幅になっている（上の表）。`oracle.forget > 0` は、縮んだ事後分散を広げて探索を戻すためのノブで、この幅ではその効果を分けられない。

**oracle の結果**: seed 0〜2 の 3 本（各 30 エピソード × 100 回。2026-12-07 にデータを 10 → 30 エピソードにした）。後半の平均。リグレットは 1 エピソード（100 回）の和。

| 条件 | 最良の腕 `best` | 高ノイズの腕 `noisy` | リグレット |
|---|---|---|---|
| パラメータの項 | 1.00 | 0.00 | 0〜0.2 |
| 活用のみ | 1/3 の seed で 0（最初に良かった腕に張り付く）、ほかは 1 | 0 | 0〜40 |
| 曖昧さ抜き | 0 | 1.00 | 50 |
| `bandit_swap`、忘却なし / forget = 0.01 | 0.95 / 0.92 | 0 | 3.4 / 4.5 |

パラメータの項は高ノイズの腕に寄らずに最良の腕を見つけ、曖昧さ抜きは高ノイズの腕に張り付く（予測どおり）。`bandit_swap` は、忘却なしでも入れ替わりに追従した。μ を逆順にすると前の最良の腕の値が大きく下がり、活用項だけで腕を替えられるため。忘却の効果（探索が戻る）を見るには、入れ替えを小さくする必要がある。

### 3 章 活用項: Nav2D と Mountain Car（`nav2d`、`mountain_car`）

7×7 の格子。開始は (1, 1)、goal は (5, 5)。最短はマンハッタン距離 8。遷移は上下左右と停止で、外へ出る行動はその場に留まる。観測は正規化した位置に σ = 0.02 のノイズを足しただけなので、情報利得はほぼ 0。行動を決めるのは選好の符号である。

```text
y
6  . . . . . . .
5  . . . . . G .
4  . . . . . . .
3  . . . . . . .
2  . . . . . . .
1  . S . . . . .
0  . . . . . . .
   0 1 2 3 4 5 6  x
```

```mermaid
flowchart LR
  plus["pref_sign = +1"] --> go["S から G へ最短で行き、留まる"]
  minus["pref_sign = −1"] --> away["G から最も遠い角 (0, 0) へ行く"]
```

Mountain Car は、谷の底から旗（位置 0.5）に着くには、一度左へ振って速度を付けてから右へ登る。ホライズンが短いと、活用項が「今すぐ右が良い」としか見えず、谷を出られない。

```mermaid
flowchart LR
  wall["左の壁 −1.2<br/>一度こちらへ振る"] --> valley["谷<br/>開始はおよそ −0.5"]
  valley --> slope["右の坂"] --> flag["旗 ≥ 0.5"]
```

**構成**（[envs/nav2d.py](envs/nav2d.py)）
- 7×7 の格子。行動は上下左右と停止。遷移は決定的で、観測は位置に小さなノイズ（σ = 0.02）を足しただけ。情報利得の項はほぼ 0 になる。
- 報酬は選好 $\tilde{p}(o) = N(o;\, \mathrm{goal},\, \mathrm{pref\_std}^2)$ の対数に `pref_sign` を掛けたもの。C の平均（`goal`）・符号・精度（`pref_std`）を変える。

**予測と見るもの**（スイープ `nav2d`、`plots/nav2d.png`）
- `pref_sign +1`: 最短経路で goal へ行き、留まる。`t_reach/max` = `optimal_len/max`。
- `pref_sign −1`: goal から離れる。`at_goal` = 0。
- `pref_std` を広げると、遠くでの勾配は弱まるが、決定的な環境なので経路は変わらない（oracle）。モデルは報酬の予測が平らになり、迷いやすくなるはず。

Mountain Car（[envs/mountain_car.py](envs/mountain_car.py)、gymnasium の `MountainCar-v0`）は、ゴールに着くには一度逆へ振る必要がある。ホライズンが短いと活用項だけでは谷を出られないことを見る（スイープ `mountain_car`、モデルだけ。`plots/mountain_car.png`）。

**oracle の結果**: seed 0〜2 の 3 本。`dist` はエピソード中の goal までの距離の平均（開始時は 8）。

| 条件 | pref_std = 0.25 / 0.5 / 1.0 |
|---|---|
| `pref_sign +1` | 1.71 / 1.76 / 2.04 |
| `pref_sign −1` | 9.86 / 9.86 / 9.86 |

+1 では最短経路で goal に着いて留まる（`t_reach` = `optimal_len` は [tests/test_oracle.py](tests/test_oracle.py) で確かめている）。−1 では goal から最も遠い角へ行く。pref_std = 1.0 で少し遅いのは、$\gamma = 16$ で選好の差が小さくなり、$\mathrm{softmax}$ のばらつきが増えるため。

### 4 章 全部オン: 学習ありの T 迷路 ＋ おとり（`tmaze_learn`）

1 章の T 迷路からノイズTV を外し、おとりを足す。環境側の真の平均は決まっている。未知なのはその平均で、事前分布ではない。oracle は真の平均を読まず、自分で置いた事前 N(0, 1) からエピソードをまたいで学ぶ。本物の手がかりだけ、学んだあとも文脈 c の情報を持ち続ける。

```mermaid
flowchart TB
  cue["本物の手がかり<br/>環境の真の平均は c=L で −1、c=R で +1<br/>oracle はこれを読まず、事前 N(0, 1) から更新する"]
  center[中央]
  left["左腕<br/>入ると終了"]
  right["右腕<br/>入ると終了"]
  decoy["おとり<br/>環境の真の平均は c によらず 0.5<br/>oracle の事前は手がかりと同じ N(0, 1)"]
  cue --- center
  left --- center
  right --- center
  center --- decoy
```

事前 N(0, 1) は oracle にだけある。深層モデルに「平均の事前は N(0, 1)」や「真の平均は ±1」を渡す引数はない。1 章でパラメータを既知にするのも、真の μ をネットワークへ書き込むのではなく、EFE のパラメータ項を切り、必要なら学習済みの世界モデルを `freeze_wm` で固定する。4 章のモデルは重みを更新し続け、平均についての不確かさはアンサンブルの食い違い（`bald_cat`）としてだけ行動に入る。

3 つの項が効くタイミング。パラメータの項は「まだ平均を知らないから行く」ので、学習が済むと消える。状態の項は「毎エピソード、c を知るために行く」ので、本物の手がかりにだけ残る。

```mermaid
flowchart LR
  early["序盤<br/>パラメータの項<br/>手がかりもおとりも訪れる"] --> late["学習後<br/>状態の項<br/>手がかりだけ。おとりは止まる"]
  late --> success["正しい腕へ。成功率は約 100%"]
```

上の通り道は全部オン（`PST`）のとき。活用＋状態（`PSx`）はパラメータの項がないので、おとりへは一度も行かない。活用＋パラメータ（`PxT`）は序盤に両方へ行き、学習が済むとどちらへも行かなくなる。

**構成**: 1 章の T 迷路に、おとり手がかり腕を足す。そこでの観測は $y \sim N(0.5,\, \sigma_{\mathrm{cue}}^2)$ で、$c$ に依らない。手がかりとおとりの平均 $\mu_{\text{腕}, c}$ は、環境には決まっていて、学習する側には未知。oracle は事前 $N(0, \texttt{prior\_var})$（既定 1）を自分で置き、共役更新する。モデルにこの事前は渡らない。モデルが更新するのは RSSM の重みである。

**予測**（[実装したい環境.md](実装したい環境.md) の表）

| 条件（スイープ `conditions` の名前） | 本物の手がかり | おとり | 成功率 |
|---|---|---|---|
| 活用のみ（`Pxx`） | ほぼなし | なし | 約 50% のまま |
| 活用＋状態（`PSx`） | 最初は来ない（※） | なし | 約 50% のまま |
| 活用＋パラメータ（`PxT`） | 序盤だけ | 序盤だけ | 学習後も上がりにくい |
| 全部（`PST`） | 序盤はパラメータの項、学習後は状態の項でずっと訪問 | 序盤だけで、学習が済むと止まる | 約 100% に到達 |

※ 状態の情報利得を「パラメータの点推定」で計算すると、事前の平均は対称（どちらも 0）なので、手がかりは最初は無情報に見える。

**見るもの**
- `plots/curves*.png`: 条件ごとの学習曲線。手がかり訪問（青）、おとり訪問（橙）、成功（緑）。実線が oracle、破線がモデル。
- `plots/late.png`: 後半の値の棒グラフ。
- `plots/terms.png`（モデルの run があるとき）: モデルの見積もり `efe/*_first` と、同じ行動での oracle の値 `oracle/*_first`。
- スイープ `beta`: β_state × β_param の格子で、後半の手がかり訪問・おとり訪問・成功の相図（`plots/beta.png`）。

**oracle の結果**: スイープ `conditions`。seed 0〜2 の 3 本、560 エピソードの後半の平均。条件名は P（活用）・S（状態）・T（パラメータ）の有無。

| 条件 | 手がかり | おとり | 成功 |
|---|---|---|---|
| `PST` 全部 | 1.00 | 0.00 | 1.00 |
| `PSx` 活用＋状態 | 1.00 | 0.00 | 1.00 |
| `PxT` 活用＋パラメータ | 0.23〜0.35 | 0.13〜0.28 | 0.55〜0.67 |
| `Pxx` 活用のみ | 0.21〜0.48 | 0.12〜0.34 | 0.49〜0.74 |
| `xST`、`xSx`（活用なし） | 1.00 | 0.22〜0.33 | 0.30〜0.52 |

`PST`、`PxT`、`Pxx` は予測どおり。`PST` のおとり訪問は序盤だけで止まる（[tests/test_oracle.py](tests/test_oracle.py) の `test_tmaze_learn_all_terms_decoy_early_cue_always`）。

**予測と違うところ: `PSx` も 100% に達する。** 最初のエピソードでは G が同点なので行動はランダムで、偶然手がかりを見て腕に入ることがある。σ_cue = 0.3、事前分散 1 だと、その 1 回で手がかりの平均がほぼ学べる。そこから状態の項が効き始める。「最初は来ない」は、最初に偶然見るまでの 1〜数エピソードしか続かない。厳密なベイズ学習者はどの観測からも学ぶので、これは正しい振る舞い。`PSx` と `PST` を分けるのは**おとり**で、`PSx` はおとりへ一度も行かない（パラメータの項がないため）。「最初は来ない」をはっきり見たいなら、σ_cue を上げて 1 回で学べないようにする。

---

## 4. 結果の読み方

1. **まず oracle を見る。** oracle が予測どおりに動かないなら、環境か予測の側を疑う。oracle の挙動は [tests/test_oracle.py](tests/test_oracle.py) で固定してある。
2. **モデルと oracle を並べる。** scope で同じキー（例: `epstats/log/at_cue/max`）を選び、`oracle_*` と `model_*` の run を重ねる。図では実線が oracle、破線がモデル。
3. **ずれたら項の値を見る。** shadow の run では、同じ行動について `epstats/efe/state_ig_first`（モデルの見積もり）と `epstats/oracle/state_ig_first`（正解）が並ぶ。
   - 行動は違うが項の値は合っている → 計画（候補の数、ホライズン）の問題。
   - 項の値が合っていない → 世界モデルの学習か、情報利得の推定の問題。
   - パラメータの項が 0 に張り付く → アンサンブルが z′ を区別できていない（[実装まとめ_パラメータ情報利得.md](実装まとめ_パラメータ情報利得.md) の param_ig_grid の問題）。
4. **データの条件を比べる。** `self` で失敗して `scripted` で成功するなら、探索（データ集め）の失敗。どちらでも失敗するなら、学習か EFE の失敗。
5. **数字で比べるときは `plots/summary.csv`。** eval があれば eval の平均、なければ学習の最後の 20% の平均。

### 合格の基準（モデル）

| 実験 | 基準 |
|---|---|
| 1 章 tv | 状態の項で `at_cue` > 0.8 かつ `at_tv` < 0.2。曖昧さ抜きで `at_tv` が状態の項より明らかに高い |
| 1 章 sigma_cue | 手がかり訪問が σ_cue に対して下がる（oracle と同じ向き） |
| 2 章 | パラメータの項で `noisy/avg` < 0.1、`best/avg` が後半で上がる。曖昧さ抜きで `noisy/avg` が上がる |
| 3 章 | `pref_sign +1` で `t_reach` − `optimal_len` が小さい、`−1` で `at_goal` = 0 |
| 4 章 | `PST` で後半の `at_cue` が高く、`at_decoy` が前半より下がる。`PxT` ではおとり訪問が序盤だけ |

---

## 5. oracle の中身

oracle はニューラルネットを持たない。勾配で重みを更新することはない。更新するのは 2 種類だけで、どちらもガウスの共役更新かベイズ更新である。

- **状態の信念**。T 迷路の b = P(c = R)。エピソードの中だけで変わり、次のエピソードで 0.5 に戻る。これはパラメータの更新ではない。
- **パラメータの事後**。ある実験だけ。T 迷路は `oracle.learn` が真の 4 章で、手がかりとおとりの平均 μ だけ。バンディットは常に、腕ごとの平均 μ_k。Nav2D と、1 章の T 迷路には、パラメータの更新はない。1 章の μ は真の値に固定する。

生成モデルの形は最初から知っていて、そのもとで EFE を求積と閉形式で計算し、行動を選ぶ。numpy だけで動く。ファイルは [analytic/oracle/](analytic/oracle/)（`base.py` が共通部分、環境ごとに `tmaze.py`、`bandit.py`、`nav2d.py`）、式は [analytic/gaussian.py](analytic/gaussian.py)。

### 何を知っていて、何を観測から知るか

oracle は環境オブジェクトから**分布のパラメータ**（σ、μ の真の値、goal、報酬の大きさ、エピソードの長さなど）を読む。エピソードの中で変わる量（文脈 c、今いる位置など）と `log/*` は読まず、観測 `obs` と報酬だけから知る。

| 環境 | 知っている（環境から読む） | 観測から知る | 学習する |
|---|---|---|---|
| T 迷路 | 位置と文脈を決めたときの y の分布（1 章は真の μ と σ、4 章は σ だけ）。報酬の値 +1 と罰の値 −1。対応規則（c = L なら左が +1 で右が −1、c = R はその逆）。`max_steps`。今のエピソードの c そのものは読まない | 位置（one-hot）、y。腕に入ったあとの報酬の符号から、そのエピソードの c を知る | 1 章はなし（μ は真値のまま）。4 章（`oracle.learn`）だけ、手がかり・おとりの μ を共役更新する |
| バンディット | 腕ごとの σ_k、選好（`linear` か `gauss`）と λ・r*・σ_C | 引いた結果 r | 腕ごとの μ_k（共役更新。`forget` で忘却） |
| Nav2D | 遷移（決定的）、goal、選好の符号と幅 pref_std、観測ノイズ σ_obs | 位置（観測を格子に丸める） | なし |

### 信念

- **T 迷路**: 文脈の確率 $b = P(c = \mathrm{R})$。エピソードの最初は 0.5。観測 $y$ のたびにベイズ更新する。

$$
b' \propto b \, N(y; \mu_R, \sigma^2),
\qquad
(1-b)' \propto (1-b) \, N(y; \mu_L, \sigma^2)
$$

- **バンディット**: 腕ごとの $\mu_k$ の事後 $N(m_k, v_k)$。事前は $N(0, \texttt{prior\_var})$。$r$ を見るたびに $m_k$、$v_k$ を共役更新する。エピソードをまたいで持ち越す。`forget` > 0 なら更新の前に、全腕の $v$ に $\texttt{forget} \times \texttt{prior\_var}$ を足す。

$$
v \leftarrow \frac{1}{1/v + 1/\sigma_k^2}
$$
- **Nav2D**: 信念はなく、今の位置が分かっているものとして扱う（観測ノイズは格子の間隔よりずっと小さい）。

### 各歩の 3 つの項

行動 $a$（T 迷路なら移動先、バンディットなら腕、Nav2D なら 5 方向）を取るときの値を、すべて nats で計算する。大きいほど良い。

**T 迷路**

活用項は左右の腕だけ。$p$ はその腕が正しい確率。ほかの場所は 0。

$$
\mathrm{prag} = p \cdot (+1) + (1 - p) \cdot (-1)
$$

状態の情報利得は、2 成分の混合ガウスの相互情報量。Gauss–Hermite 求積（64 点）で計算する。

$$
I(c; y \mid a)
= H\!\left[\sum_c q(c)\, N(y;\, \mu_{a,c}, \sigma_a^2)\right]
- \sum_c q(c)\, H[N(\cdot)]
$$

パラメータの情報利得は学習するときだけ。腕に入る歩に、位置 $a$ で見た $y$ の数 $n_a$ について足す。

$$
\sum_c q(c) \cdot \frac{1}{2} \log \left(1 + \frac{n_a v_{a,c}}{\sigma_a^2}\right)
$$

**バンディット**

活用項。`linear` は $\lambda m_a$。`gauss` は次式。状態の情報利得は、隠れ状態がないので 0。

$$
\mathrm{prag} = -\frac{(m_a - r^*)^2 + \sigma_a^2 + v_a}{2\sigma_C^2}
$$

パラメータの情報利得。計画の中で同じ腕を引くたびに $v_a$ を事後分散へ縮める。

$$
\frac{1}{2} \log \left(1 + \frac{v_a}{\sigma_a^2}\right)
$$

**Nav2D**

活用項は、選好 $N(o;\, \mathrm{goal},\, \mathrm{pref\_std}^2)$ の対数の期待値。次の位置を $x'$ とする。状態の情報利得とパラメータの情報利得は 0。

$$
\mathrm{prag}
= \mathrm{pref\_sign} \cdot
\left(
-\frac{\lVert \mathrm{norm}(x') - \mathrm{goal} \rVert^2 + 2\sigma_{\mathrm{obs}}^2}{2\,\mathrm{pref\_std}^2}
\right)
$$

`oracle/prag`、`oracle/state_ig`、`oracle/param_ig` は、選んだ行動列の各項の和。`_first` は先頭 1 歩の値で、モデルの `efe/*_first` と比べるのはこちら。

**「曖昧さ抜き」の条件（`efe_mode: entropy`、ブロック `ig_bug`）** では、T 迷路の state_ig を相互情報量でなく、混合ガウスの予測エントロピーだけにする。

$$
H\!\left[\sum_c q(c)\, N(y;\, \mu_{a,c}, \sigma_a^2)\right]
$$

観測のノイズ分 $\sum_c q(c)\, H[N(\cdot)]$ を引かないので、ノイズTV のような「$c$ と無関係に $y$ がばらつく」場所ほど大きくなる。バンディットでは予測エントロピーを次式にする。

$$
\frac{1}{2} \log \bigl(2\pi e \, (\sigma_a^2 + v_a)\bigr)
$$

深層モデルの `entropy`（潜在の事前エントロピー $H[p(z' \mid h')]$）に対応する。どちらも「相互情報量の推定器」ではなく「ノイズも情報として数える量」であって、独立した曖昧さの項を別に計算しているわけではない。

### 行動の選び方（計画）

深層モデルの候補型（`action_mode: candidate`）と同じ作りにしてある。

1. 長さ H（`oracle.horizon`、0 ならモデルの `horizon`。T 迷路 2、バンディット 1、Nav2D 3）の行動列を**すべて列挙**する。行動が 6 つなら 36 列。
2. 各列で、1 歩ずつ上の 3 つの項を計算し、和を取る。信念は計画の中で更新しない（sophisticated ではない）。例外は 2 つある。バンディットは同じ腕を引くたびに v を縮める。T 迷路は、学習対象の位置で見た y の数 n_a を数える。
3. 項を次の $G$ にまとめる。重みはモデルと同じキーを読む（`pragmatic_weight`、`epistemic_weight`、`efe.param_weight`）。

$$
G = -(w_{\mathrm{prag}}\,\mathrm{prag} + w_{\mathrm{state}}\,\mathrm{state\_ig} + w_{\mathrm{param}}\,\mathrm{param\_ig})
$$

4. 行動列を $\mathrm{softmax}(-\gamma G)$（$\gamma$ = `oracle.gamma`、既定 16）で引き、**先頭の行動だけ**を実行する。次の歩で信念を更新して、また計画する。$G$ が同点なら等確率。

細かい決め事（腕は吸収状態、計画の長さを残りの歩数で切る、など）は 6 章の「oracle の決め事」。

### T 迷路の学習（`oracle.learn`、4 章）

手がかり・おとりの平均 $\mu_{a,c}$（$a$ は位置、$c$ は文脈）を未知とし、事前 $N(0, \texttt{prior\_var})$ を置く。$\sigma$ は既知。

- $y$ の予測分布。`oracle.state_ig: point` なら $N(m_{a,c},\, \sigma^2)$。`marginal`（既定）なら $N(m_{a,c},\, \sigma^2 + v_{a,c})$。
- 学習: 腕に入って報酬の符号から文脈 $c$ が分かったら、そのエピソードで見た $y$ を、$c$ に対応する $\mu_{a,c}$ の共役更新に使う。腕に入らずに終わったエピソードは更新しない（$c$ が分からない）。
- パラメータの情報利得は「腕に入る歩」に数える。$\mu_{a,c}$ を学ぶには $y$ と $c$ の両方が要り、$c$ は腕に入るまで分からないため。

学習しない場合（1 章）は、μ・σ を環境の真の値で固定する。

### モデルとの違い

| | oracle | 深層モデル |
|---|---|---|
| 世界の知識 | 分布の形と値を最初から知っている（学習するのは上の表の μ だけ） | 観測と行動の履歴から RSSM を学習する |
| 情報利得 | 相互情報量を求積か閉形式で計算 | 潜在 z′ のサンプルと再エンコードによる推定（`kl_mc` など）。パラメータ項はアンサンブルの不一致（`bald_cat`） |
| 活用項 | 選好の対数の期待値を式で計算 | 報酬ヘッドの予測 |
| 計画 | 行動列の全列挙。残りの歩数を知っている | 候補のサンプリング。残りの歩数も終端も知らない |
| 行動の確率 | $\mathrm{softmax}(-\gamma G)$ | 同左（候補の $G$ から） |

だから、oracle がうまくいってモデルがうまくいかないなら、原因は EFE の考え方ではなく、世界モデルの学習か情報利得の推定にある。両方ともうまくいかなければ、環境か予測の側を疑う。

### 記録

oracle が行動するときは `oracle/*`（上の項と `g`、`p_action`＝選んだ行動の確率）を記録する。モデルが行動するとき（`run.shadow_oracle True`）は、モデルが選んだ行動について oracle が同じ信念のもとで計算した `oracle/*_first` を横に記録する。

## 6. 深層モデルと oracle の違い（解釈するときの注意）

深層モデル側の制約:

- **(a) 曖昧さの項は独立していない。** `kl_mc` は I(z′; o′) のモンテカルロ推定なので、曖昧さの打ち消しは中に入っている。「曖昧さを抜いた」条件は `efe_mode: entropy`（潜在の事前エントロピー）で代用する。oracle では観測の予測エントロピーを使うので、厳密には同じ量ではない。
- **(b) 選好 C は報酬を通してしか与えられない。** Nav2D とバンディットでは、環境の報酬を $\log \tilde{p}(o)$ として設定で与えている。モデルは報酬を予測し、その期待値を実用項にする。
- **(c) 状態の情報利得は今の重みで計算する点推定型。** パラメータの不確かさは状態の項に入らない（4 章の ※ の方式）。oracle の既定は `oracle.state_ig: marginal` だが、事前が対称なのでどちらでも最初の情報利得は 0 になる。
- **(d) モデルの想像は終端を知らない。** 腕に入るとエピソードは終わるが、世界モデルには継続の予測がない。そのため、腕に入ったあとの想像の値は学習されていない。

oracle の決め事（[analytic/oracle/](analytic/oracle/) の冒頭に詳しく書いた）:

- 計画は深層モデルの候補型と同じ。行動列を全列挙し、各歩の項の和で比べる（sophisticated ではない）。行動は $\mathrm{softmax}(-\gamma G)$ から引く。
- **腕は吸収状態**。終わった歩の実用項を、列の残りの歩にも足す。こうしないと「正しい腕に今入る」と「寄り道してから入る」が同点になり、意味のない寄り道をする（TV 訪問が 0.2 ほど出た）。
- **4 章のパラメータの情報利得は、腕に入る歩で数える。** $\mu_{\text{腕}, c}$ を学ぶには $y$ と $c$ の両方が要り、$c$ は腕に入るまで分からないため。こうしないと、手がかりとおとりの間を行き来して情報利得を稼ぎ、腕に入らないので学習も進まなかった。
- **計画の長さは、エピソードの残りの歩数で切る**（エピソードの長さは生成モデルの一部として知っている）。切らないと、パラメータの重みが大きいとき「あと 1 回見てから腕へ」を毎歩選び続け、腕に入る前に打ち切られる（先延ばし）。β_param = 2 で成功率が 0 になった。深層モデルの候補型はこれを知らないので、同じ先延ばしが起こり得る。
- G が同点の行動は等確率で選ぶ。そのため「活用のみ」でも、偶然手がかりへ行くことがある。4 章の「最初は来ない」は、最初の数エピソードで偶然手がかりを見て腕に入ると、すぐ学習が始まる。

---

## 7. 設定キー

[configs.yaml](configs.yaml) の defaults にある。

| キー | 既定 | 意味 |
|---|---|---|
| `run.agent` | model | model か oracle |
| `run.pretrain` | none | 1 周目の行動。none: `random_initial` に従う、random、scripted |
| `run.freeze_wm` | False | 1 周目のあと世界モデルを更新しない |
| `run.eval_episodes` | 0 | 学習のあと、更新なしで回す本数（`eval_*` に記録） |
| `run.shadow_oracle` | False | モデルの軌道を oracle にも見せ、`oracle/*_first` を記録する |
| `run.log_terms` | True | 方策モードでも、選んだ行動の EFE の各項を計算して記録する |
| `run.video_every` | 0 | 何エピソードごとに動画を記録するか |
| `oracle.gamma` | 16 | 方策精度 |
| `oracle.horizon` | 0 | 0 ならモデルの `horizon` と同じ |
| `oracle.learn` | False | T 迷路で手がかり・おとりの平均を学習する（`tmaze_learn` で True） |
| `oracle.state_ig` | marginal | 学習するとき、状態の項の予測分布に μ の不確かさを入れるか |
| `oracle.prior_var` | 1.0 | μ の事前分散 |
| `oracle.forget` | 0.0 | バンディットの oracle だけ。更新の前に全腕の事後分散へ `forget × prior_var` を足す。深層モデルは読まない |
| `logger.outputs` | [jsonl, scope] | 記録の出力先 |
| `logger.filter` | `episode/\|epstats/\|train/loss` | 標準出力に出すキー |

oracle の項の重みは、モデルと同じキーを読む。w_prag = `pragmatic_weight`、w_state = `epistemic_weight`（`efe_mode: none` なら 0）、w_param = `efe.param_weight`（`efe.param_ig: none` なら 0）。

### パラメータ情報利得の計器（`ensemble.*`）

計器は K 個の小さなネットで、(h, z, a) から次の事後 z′ を当てる（[components/ensemble.py](components/ensemble.py)）。既定では、メンバーの違いは初期値だけである。そのため、試していない行動でも予測がそろってしまい、パラメータ項が小さく出る（[レポート](reports/2026-12-07_efe_bench_wm_learning/README.md) の 1.9 節）。

対策として、Osband et al. 2018（*Randomized Prior Functions for Deep Reinforcement Learning*）の 2 つの仕組みを、設定で選べるようにした。既定値ではどちらも無効で、計算は以前とビット単位で同じになる。

| キー | 既定 | 意味 |
|---|---|---|
| `ensemble.prior_scale` | 0.0 | β。メンバー k の出力を $f_k(x) + \beta\,p_k(x)$ にする。$p_k$ は学習しない固定のランダムな MLP（論文の式 (5)）。カテゴリ潜在では logits に、ガウス潜在では平均にだけ足す。0 で無効 |
| `ensemble.prior_units`、`prior_layers` | 0 | $p_k$ の幅と層数。0 なら `units` / `layers` と同じ |
| `ensemble.bootstrap_keep` | 1.0 | 各遷移を各メンバーが学習に使う確率（論文の ensemble_buffer は 0.5）。マスクは遷移ごとに固定で、リプレイの通し番号 `sid` から決まる。1.0 で無効 |

`mc_dropout` にはどちらも使えない（設定の検査で止まる）。

2026-12-07 の結果（[レポート](reports/2026-12-07_param_ig_rpf/README.md)）:

- 事前関数で、未試行の行動の値は oracle の桁に届いた。
- ただし、試した行動にも β に比例した下限が残り、データで下がらない。
- バンディットでも T 迷路でも、行動は以前の計器より良くならなかった。
- 既定を無効のままにしているのはこのため。

比較用のプリセットは次の 3 つ。項のブロックと一緒に足して使う（例: `--configs bandit terms_param rpf`）。

| プリセット | 中身 |
|---|---|
| `rpf` | `prior_scale: 10` |
| `boot` | `bootstrap_keep: 0.5` |
| `rpf_boot` | `prior_scale: 10`、`bootstrap_keep: 0.5` |

比べ方:

```bash
# 計器だけを診断する。腕ごとに引いた回数を決めたデータで、回数とパラメータ項の関係を oracle と比べる
CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.param_ig_probe --seeds 0 1 2 \
    --grid ensemble.prior_scale=0,3,10 ensemble.bootstrap_keep=1.0,0.5
# 行動への効き方。バンディット（param_weight 1 と 10、swap あり・なし）と、学習ありの T 迷路
python -m active_inference.experiments.efe_sweep --sweep rpf --agent both --seeds 0 1 2 --jobs 3
python -m active_inference.experiments.efe_sweep --sweep rpf_tmaze --agent both --seeds 0 1 2 --jobs 3
python -m active_inference.experiments.efe_plot --sweep rpf
```

### 正解の情報利得・実用項の平均・事前への正則化（2026-12-10）

[overview](reports/2026-12-09_param_ig_overview/README.md) のあとの 2 つの実験のための設定。どれも既定では無効で、計算は以前とビット単位で同じ。

| キー | 既定 | 意味 |
|---|---|---|
| `efe.prag_samples` | 1 | 実用項を、想像の各歩で $p(z'\mid h')$ から引いた M 個の z′ での報酬の平均にする。ロールアウトの続きは 1 個目のサンプルで進める |
| `efe.param_ig: oracle_count` | — | バンディット専用。腕を引いた回数と真の σ から、oracle と同じ $\tfrac12\log(1+v_a/\sigma_a^2)$ を行動ごとの表にして計画に渡す（[analytic/param_table.py](analytic/param_table.py)）。計器は作らない |
| `ensemble.anchor` | none | 計器の重みを事前分布へ引き戻す。init: 初期値へ（anchored ensemble）、zero: 0 へ（Osband 2018 の式 (5)。事前関数と組で使う） |
| `ensemble.anchor_scale` | 1.0 | 正則化の温度 ρ。罰則は $\rho/N \cdot \sum_i (\phi_i-\text{目標}_i)^2/(2\sigma^2_\text{層})$。N はリプレイの遷移の数（ブートストラップ時は keep·N）、$\sigma^2_\text{層}$ は初期値の二乗平均 |

Adam は損失全体の大きさを打ち消すので、「データ項を N 個の和にする」代わりに、平均の損失のまま正則化を 1/N にしている（効くのは比だけ）。

プリセット: `anchor`（`anchor: init`）、`rpf_anchor`（`prior_scale: 10`、`bootstrap_keep: 0.5`、`anchor: zero`）。

```bash
# 実験 1: 正しい情報利得を入れたら行動が良くなるか（バンディット。prag_m1 / prag_m16 / oracle_ig / rpf_ig と oracle）
python -m active_inference.experiments.efe_sweep --sweep ig_value --agent both --seeds 0 1 2 --jobs 3
# 実験 2: 正則化で、回数に対する計器の傾きが neural-linear の基準に近づくか
CUDA_VISIBLE_DEVICES=1 python -m active_inference.experiments.param_ig_floor --seeds 0 1 2 \
    --set ensemble.prior_scale=10 ensemble.bootstrap_keep=0.5 ensemble.anchor=zero \
    --grid ensemble.anchor_scale=0.1,1,10
```

### 報酬を当てる計器（2026-12-11）

ラプラス近似の計器と、他の計器の報酬版。どれも既定では無効（`efe.param_ig` を選んだときだけ）。

| キー | 既定 | 意味 |
|---|---|---|
| `efe.param_ig: laplace` | — | 報酬のベイズ線形回帰（最終層のラプラス近似）。IG = ½ log1p(φᵀΣφ/σ²)。`replay_mode: stream`・`action_mode: candidate` 専用 |
| `laplace.features` | input | input: φ = [x, 1]（x は計器の入力 [h, z, a]）。head: 報酬を当てる MLP の最後の隠れ層（neural-linear） |
| `laplace.prior_var` | 1.0 | 事前の予測分散。s² = prior_var / mean‖φ‖² |
| `laplace.noise` | 0.0 | σ²。0 なら自動（エビデンス近似） |
| `laplace.inputs` / `units` / `layers` / `feat_dim` | feat / 64 / 2 / 32 | 入力（feat = [h, z, a]、deter = [h, a]）と head の MLP の形 |
| `efe.param_ig: gauss_ig` | — | ½ Σ log1p(Var_k(μ_k)/mean_k σ_k²)（opax の 1/2）。報酬を当てる計器と組で使う |
| `ensemble.target` | stoch | reward にすると、アンサンブル・MC Dropout が報酬（1 次元のガウス）を当てる |
| `efe.prag_source` | decoder | instrument: 実用項を計器の予測平均にする（laplace か `ensemble.target: reward` が要る） |
| `run.log_ig_pairs` | False | 毎歩の（腕、モデルの param_ig_first、oracle の param_ig_first）を `logdir/ig_pairs.csv` に書く（較正の集計用。shadow_oracle と組で使う） |

プリセット: `laplace`、`laplace_head`、`ens_reward`（gauss_ig）、`drop_reward`。

比較の手順（腕 20 本。調整は seed 100〜104、最終は seed 0〜9。`--gpus` でモデルの run に GPU を順番に割り当てる）:

```bash
python -m active_inference.experiments.efe_sweep --sweep ig_tune_inst --agent model --seeds 100 101 102 103 104 --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.ig_compare --sweep ig_tune_inst --select inst     # → results/ig_compare/selected_inst.json
python -m active_inference.experiments.efe_sweep --sweep ig_tune_weight --agent model --seeds 100 101 102 103 104 --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.ig_compare --sweep ig_tune_weight --select final  # → results/ig_compare/selected_final.json
python -m active_inference.experiments.efe_sweep --sweep ig_final --agent both --seeds 0 1 2 3 4 5 6 7 8 9 --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.ig_compare --sweep ig_final
# 実用項を計器の平均にした条件の対照（パラメータの項を 0）。ig_final と並べて集計する
python -m active_inference.experiments.efe_sweep --sweep ig_ablate --agent model --seeds $(seq 0 19) --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.ig_compare --sweep ig_final --extra ig_ablate
```

結果（[reports/2026-12-11_param_ig_laplace](reports/2026-12-11_param_ig_laplace/README.md)）: 較正はラプラスが最良。regret を下げたのは `efe.prag_source: instrument`（実用項を計器の平均に）で、パラメータの項ではなかった。

`efe_sweep` は run ごとに CPU スレッドを 2 に絞る（6 並列でのスレッドの取り合い対策）。途中で止めた run は `.running` が残るので、次の実行でやり直される。

### パラメータの項が効くかを確かめる設定（2026-12-11）

どれも独立したキーとプリセットで、自由に組み合わせられる。既定では無効で、今までの結果と同じ。

| キー | 既定 | 意味 |
|---|---|---|
| `run.pretrain: arms` | — | 1 周目に `run.pretrain_arms` の腕だけを同じ回数ずつ引く（シャッフルした総当たり。バンディット専用）。量は `random_episodes` / `random_steps` |
| `run.pretrain_arms` | "" | 腕の番号のカンマ区切り（例 `"0,1,2,12"`） |
| oracle の 1 周目 | — | `run.pretrain` が none 以外なら、oracle（`run.agent=oracle`）も同じ方策で 1 周目を集め、見るだけで信念を更新してから行動する（`run_oracle_schedule`）。量は歩数でも指定できる |
| `efe.prag_source: laplace` | — | param_ig が何でも、実用項のためだけにラプラスの事後を作り、その平均を実用項にする。`oracle_count` と組める（`CombinedParamSource`） |
| `laplace.refit_every` | 0 | リプレイ全体からの作り直しを、この歩数ごとにする（0 はチャンクごと） |
| `run.log_steps` | False | 毎歩の行動を `steps.csv`（step, episode, mode, actor, arm, regret, model_param_ig, oracle_param_ig）に書く。oracle の run でも書く。`run.log_ig_pairs` は旧名 |
| `run.log_arm_values` | False | 各周の終わりに、エピソード先頭の状態での各腕の実用項とパラメータの項を `arm_values.csv` に書く |

プリセット:
- `bandit_one`：1 回で終わるバンディット。量は歩数で、合計 2920 回。
- `pretrain_subset`：腕 20 本のうち 0〜8 と 12 だけを各 10 回引く。

組み合わせの例:
- `--configs bandit bandit_many bandit_one pretrain_subset`：1 回版 ＋ 腕の限定
- `--env.bandit.length 3 --horizon 3`：3 回のエピソードを 3 歩先まで計画

```bash
# 3 つの版（len20_subset / len1_random / len1_subset）× 条件。--match で版や条件を絞る
python -m active_inference.experiments.efe_sweep --sweep ig_explore --agent both --seeds $(seq 0 19) --jobs 6 --gpus 1 2 3
python -m active_inference.experiments.ig_compare --sweep ig_explore --group variant --base prag_lap --metric regret_post
```

`ig_compare` のオプション:
- `--base`：差を取る基準の条件
- `--metric regret_post`：1 周目の歩を除いた regret で比べる
- `--group variant`：版ごとに図を分ける

探索の指標:
- `unseen_tried`：1 周目に引かなかった腕のうち、試した本数
- `first_best`：最良の腕を初めて引くまでの歩数
- `pred_gap`：1 周目の終わりの予測報酬の、未試行の腕と試した腕の差

---

## 8. 今回の変更で既存の実験に及ぶこと

- 環境は DreamerV3 の形（`step(action)` が `reward`、`is_first`、`is_last`、`is_terminal`、`log/*` を含む観測を返す。行動に `reset`）に変わった。収集は [envs/driver.py](envs/driver.py) の Driver で回す。古い `reset()` と `step()` の組を使っていた呼び出し側はすべて移した。
- 学習の結果は以前と同じ。移行前の収集結果を `tests/fixtures/collect_v1.npz` に保存し、ビット単位で一致することを確かめた。`param_ig_grid` の bald_cat seed 0 も `results/param_ig_grid/bald_cat_s0.json` と一致する。
- `eval_ig.py`、`cueworld_subtasks.py` の評価は、1 歩ごとの乱数キーの分け方が少し変わった。そのため、評価の数字が以前とわずかに違うことがある。
- `train.py` の CLI の記録は、手書きの jsonl から `logger.py`（elements.Logger）に変わった。
- 2026-12-07: T 迷路の `train_ratio` を 64 → 512、`lr` を 1e-3、`random_episodes` を 300 にした。64 では世界モデルが手がかり → 腕の対応を学べず、モデルが項に反応しなかった。経緯と診断は [reports/2026-12-07_efe_bench_wm_learning](reports/2026-12-07_efe_bench_wm_learning/README.md)。
- 2026-12-07: バンディットと Nav2D も同じ理由で `train_ratio` 512、`lr` 1e-3 にした。バンディットはデータを計 10 → 30 エピソードにし、`bandit_swap` の `swap_at` を 500 → 1500 にした。Nav2D の図は、着かなかったエピソードを分けて数えるように直した（同じレポートの 1.8 節）。
- 2026-12-07: パラメータ情報利得の計器に、ランダムな事前関数（`ensemble.prior_scale`）とブートストラップ（`ensemble.bootstrap_keep`）を足した（7 章）。既定では無効で、結果は以前と変わらない。リプレイの `sample_paths` は、各ステップの通し番号 `sid` も返すようになった。
