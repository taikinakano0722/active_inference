"""学習ループ。収集して世界モデルを更新し、方策モードなら方策も更新する。

このファイルが実行の入口である。環境との対話は collect_episode() だけが行う。
重みの更新そのものは agent.py の make_wm_step / make_joint_step に委譲する。

train() は環境と設定を受け取る繰り返しで、環境ごとの数値は持たない。

行動の中身は select_action と同じ2モード。収集では事後更新とまとめて
step_latent_and_action を JIT する。random_initial が真のときだけ、
1周目の行動を環境の一様サンプルにする。

更新回数は固定エポックではなく train_ratio で決める。新しい環境ステップに比例し、
チャンクをバッファへ入れた直後に行う。系列を切れる前は更新しない。
1回の更新は、方策モードなら世界モデルと方策を同じバッチ・1回の observe で進め、
候補モードなら世界モデルだけを進める。

1周目の量は random_episodes / random_steps、2周目以降は collect_episodes / collect_steps。
一般に1周目のほうが多い。episodes が 1 以上ならその本数、0 なら steps ステップ。
done が来たチャンクはそこで区切る。
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from active_inference.agent import (
    Agent,
    _actions_to_array,
    _batch_encode,
    make_joint_step,
    make_wm_step,
    step_latent_and_action,
)
from active_inference.config import Config
from active_inference.envs.driver import Driver
from active_inference.replay_buffer import ReplayBuffer, StreamReplayBuffer
from active_inference.spaces import (
    Space,
    action_dim,
    agent_act_space,
    flatten_action,
    is_agent_obs_key,
)


def _should_log_update(done: int) -> bool:
    """ログを出す更新番号か。ここでだけ metrics をホストへ戻す。"""
    return done == 1 or done % 10 == 0


# 表示する指標と、その短い名前。metrics に無いものは表示しない。
_LOG_KEYS = (
    ("loss/total", "total"),
    ("loss/recon", "recon"),
    ("loss/reward", "rew"),
    ("loss/kl", "kl"),
    ("loss/ensemble", "ens"),
    ("loss/embed_head", "embed"),
    ("loss/latent_kl_head", "lkl"),
    ("loss/con", "con"),
    ("policy/loss", "policy"),
    ("loss/policy", "actor"),
    ("loss/value", "critic"),
    ("loss/repval", "repval"),
    ("policy/efe", "efe"),
    ("efe/state_ig", "state_ig"),
    ("efe/param_ig", "param_ig"),
)


def _format_metrics(m: dict[str, float]) -> str:
    return " ".join(f"{short}={m[k]:.4f}" for k, short in _LOG_KEYS if k in m)


class Env(Protocol):
    """収集と学習が環境に求めるもの。DreamerV3 と同じ契約（envs/base.py）。

    obs = env.step({"action": ..., "reset": bool})。一様な行動は env.sample_action()。
    """

    obs_space: dict[str, Space]
    act_space: dict[str, Space]

    def step(self, action: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...

    def sample_action(self) -> dict[str, np.ndarray]: ...

    def seed(self, seed: int) -> None: ...


def _require_collection(
    episodes: int,
    steps: int,
    episodes_name: str,
    steps_name: str,
) -> tuple[int, int]:
    """episodes が 1 以上ならその本数。0 なら steps。

    戻り値は (使うエピソード数, 使うステップ数)。使わない側は 0。
    """
    if episodes < 0:
        raise ValueError(f"{episodes_name} は 0 以上にしてください。")
    if episodes == 0:
        if steps <= 0:
            raise ValueError(
                f"{episodes_name} が 0 のときは {steps_name} に"
                " 1 以上のステップ数を指定してください。"
            )
        return 0, int(steps)
    return int(episodes), 0


class TrainRatio:
    """集めた環境ステップから、勾配更新の回数を決める。

    DreamerV3 の train_ratio と同じ比である。
    更新 1 回は batch_steps（batch_size * seq_len）ステップをリプレイから使う。
    したがって新しいステップ n に対する更新回数は train_ratio * n / batch_steps。
    端数は切り捨て、余りは次の呼び出しへ持ち越す。
    """

    def __init__(self, train_ratio: float, batch_steps: int):
        if train_ratio < 0:
            raise ValueError("train_ratio は 0 以上にしてください。")
        if batch_steps < 1:
            raise ValueError("batch_steps は 1 以上にしてください。")
        self._rate = float(train_ratio) / float(batch_steps)
        self._step = 0

    def updates_for(self, new_steps: int) -> int:
        if new_steps < 0:
            raise ValueError("new_steps は 0 以上にしてください。")
        prev = self._step
        self._step += int(new_steps)
        return int(self._rate * self._step) - int(self._rate * prev)


def _validate_train_config(config: Config) -> None:
    """学習を始める前に、周回数と二つの収集量を確かめる。"""
    if config.n_rounds < 1:
        raise ValueError("n_rounds は 1 以上にしてください。")
    if config.train_ratio < 0:
        raise ValueError("train_ratio は 0 以上にしてください。")
    if config.batch_size < 1 or config.seq_len < 1:
        raise ValueError("batch_size と seq_len は 1 以上にしてください。")
    if config.action_mode not in ("policy", "candidate"):
        raise ValueError(
            "action_mode は 'policy'（actor-critic）か 'candidate' にしてください。"
            f" 受け取った値: {config.action_mode}"
        )
    if config.replay_mode not in ("episode", "stream"):
        raise ValueError(
            "replay_mode は 'episode' か 'stream' にしてください。"
            f" 受け取った値: {config.replay_mode}"
        )
    if config.replay_mode == "stream" and config.stream_capacity < 1:
        raise ValueError("stream_capacity は 1 以上にしてください。")
    # 方策の損失は想像中に旧方式の KL（平均の観測をエンコードし直す）を計算しない。
    if config.action_mode == "policy" and config.state_ig_kind == "kl_mean":
        raise ValueError(
            "方策の更新は想像中に旧方式の KL を計算しないため、efe_mode は 'kl' 以外（'entropy' や 'kl_mc' など）にしてください。"
        )
    _require_collection(
        config.random_episodes,
        config.random_steps,
        "random_episodes",
        "random_steps",
    )
    # 2周目があるのに収集量が無いと、1周目の学習が終わってから失敗する。
    if config.n_rounds > 1:
        _require_collection(
            config.collect_episodes,
            config.collect_steps,
            "collect_episodes",
            "collect_steps",
        )


class EpisodeRecorder:
    """Driver のコールバック。tran の列を、バッファに入れるエピソード辞書にする。

    tran は「時刻 t の観測」と「それを見て出した行動」の組（DreamerV3 の並び）。
    報酬 reward と is_last は、直前の行動の結果として次の観測に載ってくる。
    バッファの形は以前と同じで、
      obs: 観測キーごとのリスト。長さ T+1（やり直し直後の観測が先頭）
      act: 行動キーごとのリスト。長さ T
      rew / done / term: 長さ T。done は is_last（終端でも打ち切りでも真）、term は is_terminal
    観測キーは reward / is_* / log/* を除いたもの。
    """

    def __init__(self, obs_space: dict[str, Space], act_space: dict[str, Space]):
        self.obs_keys = [k for k in obs_space if is_agent_obs_key(k)]
        self.act_keys = list(agent_act_space(act_space))
        self.episode: dict[str, Any] | None = None
        self.total_reward = 0.0
        self._pending: dict[str, np.ndarray] | None = None

    def __call__(self, tran: dict[str, Any]) -> None:
        if tran["is_first"]:
            self.episode = {
                "obs": {k: [np.asarray(tran[k]).copy()] for k in self.obs_keys},
                "act": {k: [] for k in self.act_keys},
                "rew": [],
                "done": [],
                "term": [],
            }
            self.total_reward = 0.0
        else:
            assert self.episode is not None and self._pending is not None
            for k in self.act_keys:
                self.episode["act"][k].append(np.asarray(self._pending[k], dtype=np.float32))
            for k in self.obs_keys:
                self.episode["obs"][k].append(np.asarray(tran[k]).copy())
            self.episode["rew"].append(float(tran["reward"]))
            self.episode["done"].append(bool(tran["is_last"]))
            self.episode["term"].append(bool(tran.get("is_terminal", False)))
            self.total_reward += float(tran["reward"])
        self._pending = {k: tran[k] for k in self.act_keys}


def initial_carry(env: Env, agent: Agent | None, key: jax.Array) -> dict[str, Any]:
    """make_policy の方策が持ち回る状態の初期値。"""
    return {
        "key": key,
        # 潜在状態 {"deter", "stoch"}。ランダム収集ではエージェントを呼ばないので None。
        "state": agent.rssm.initial() if agent is not None else None,
        # 最初のステップには直前の行動が無い。事後の更新式は行動を受け取るので零ベクトルを置く。
        "prev_action": jnp.zeros((action_dim(env.act_space),), dtype=jnp.float32),
    }


def make_policy(env: Env, agent: Agent | None, config: Config, random: bool = False, param_source=None):
    """Driver に渡す方策 policy(carry, obs) -> (carry, acts, outs) を作る。

    行動の出どころは2通り。
    - random=True、または agent が None: 環境の一様サンプル（env.sample_action）。
    - それ以外: step_latent_and_action で事後状態と行動を1つの JIT から得る。
      config.action_mode が "candidate" なら候補列の比較、"policy" なら方策ネット（actor-critic で学ぶ）。
      outs には EFE の各項（efe/*）が入る。

    carry の乱数キーは、どちらの枝でも毎ステップ 3 つに割る（以前の収集ループと同じ乱数列）。
    k_act は行動のサンプル用、k_post は事後分布のサンプル用。

    param_source（efe/param_source.py。efe.param_ig が oracle_count か laplace）を渡すと、行動を選ぶたびに
    param_source.aux(agent) を step_latent_and_action に渡す。エピソードの先頭以外では、その前に
    直前の遷移 (s_{t−1}, a_{t−1}) → r_t を param_source.observe に渡す（laplace の事後を 1 件ずつ縮める）。
    """
    act_space = agent_act_space(env.act_space)

    def policy(carry: dict[str, Any], obs: dict[str, np.ndarray]):
        key, k_act, k_post = jax.random.split(carry["key"], 3)
        if random or agent is None:
            return {**carry, "key": key}, env.sample_action(), {}
        # is_first はスカラーの jnp.bool_ にして JIT 内で jnp.where 分岐する。Python の bool だと
        # 先頭とそれ以外で別コンパイルになる。先頭では渡した状態と行動を捨ててゼロから始める。
        is_first = jnp.bool_(bool(obs["is_first"]))
        agent_obs = {k: jnp.asarray(v) for k, v in obs.items() if is_agent_obs_key(k)}
        param_aux = None
        if param_source is not None:
            if not bool(obs["is_first"]):
                param_source.observe(agent, carry["state"], carry["prev_action"], float(obs["reward"]))
            param_aux = param_source.aux(agent)
        state, action_jax, outs = step_latent_and_action(
            agent,
            carry["state"],
            carry["prev_action"],
            agent_obs,
            k_post,
            k_act,
            is_first,
            config,
            param_aux,
        )
        # 環境の step は numpy を受け取る。状態はデバイスに残す。
        action = {k: np.asarray(v) for k, v in action_jax.items()}
        outs = {k: np.asarray(v) for k, v in outs.items()}
        # 次の事後更新に渡すため、行動辞書を1本のベクトルにする。
        prev_action = flatten_action(action_jax, act_space)
        return {"key": key, "state": state, "prev_action": prev_action}, action, outs

    return policy


def collect_episode(
    env: Env,
    agent: Agent | None,
    config: Config,
    key: jax.Array,
    random: bool = False,
    max_steps: int | None = None,
    callbacks: Sequence[Callable[[dict[str, Any]], None]] = (),
    policy=None,
    param_source=None,
) -> tuple[dict[str, Any], float, jax.Array]:
    """環境と1エピソード対話し、遷移の辞書と合計報酬を返す。

    学習の更新はこの関数の外（バッファからのミニバッチ）で行う。
    ここがやるのは「Driver で環境をやり直し、方策で行動を出し、EpisodeRecorder に積む」ことだけ。

    方策は make_policy（random と agent で決まる）。policy を渡したときはそれを使う
    （スクリプト収集や oracle。署名は make_policy と同じで、carry に "key" を持つこと）。
    callbacks は Driver の on_step に足すコールバック（記録用。logger.RunLogger.on_step など）。
    param_source は make_policy に渡す（efe/param_source.py。on_step は呼び出し側が callbacks に入れる）。

    max_steps が None のときは、環境が is_last を返すまで続ける。
    数を渡したときは、is_last より先でもその歩数で打ち切る。継続する環境では
    is_last が来ないので、歩数を渡さないとこの関数は戻らない。
    打ち切ったチャンクの末尾 done は False になり得る。

    episode["obs"] はやり直し直後の観測を先頭に含むので、長さは行動の数より1大きい。
    act / rew / done の長さはステップ数 T。後段の世界モデルは
    「行動前の観測 obs[t]」と「行動後の観測 obs[t+1]」を対にして使う。
    """
    driver = Driver(env)
    recorder = EpisodeRecorder(env.obs_space, env.act_space)
    driver.on_step(recorder)
    for fn in callbacks:
        driver.on_step(fn)
    if policy is None:
        policy = make_policy(env, agent, config, random=random, param_source=param_source)
    driver.reset(initial_carry(env, None if random else agent, key))
    driver(policy, steps=int(max_steps or 0), episodes=1)
    assert recorder.episode is not None
    return recorder.episode, recorder.total_reward, driver.carry["key"]


def collect_chunks(
    env: Env,
    agent: Agent | None,
    config: Config,
    key: jax.Array,
    *,
    episodes: int,
    steps: int,
    random: bool,
    episodes_name: str = "episodes",
    steps_name: str = "steps",
) -> tuple[list[dict[str, Any]], list[float], jax.Array]:
    """チャンクを集め、チャンクのリストと各チャンクの合計報酬を返す。

    episodes が 1 以上のときは、その本数だけエピソードが終わるまで集める。
    0 のときは steps ステップ集める。done が先に来たチャンクはそこで区切り、
    残りの歩数は新しいエピソードとして続ける。各チャンクは reset から始まる。

    random=True のときは一様な行動。False のときは step_latent_and_action。
    行動の中身は select_action と同じで、事後更新とまとめて JIT されている。
    戻り値の形は、どちらの集め方でも、どの環境でも同じ。
    """
    n_episodes, n_steps = _require_collection(
        episodes, steps, episodes_name, steps_name
    )
    if not random and agent is None:
        raise ValueError("モデルで集めるときは agent が必要です。")
    chunks: list[dict[str, Any]] = []
    returns: list[float] = []
    # random のときは agent に None を渡し、collect_episode は一様サンプルの枝だけを通る。
    actor = None if random else agent
    if n_episodes == 0:
        remaining = n_steps
        while remaining > 0:
            key, k_ep = jax.random.split(key)
            ep, ret, key = collect_episode(
                env, actor, config, k_ep, random=random, max_steps=remaining
            )
            taken = len(ep["rew"])
            if taken <= 0:
                raise RuntimeError("ステップを1つも集められませんでした。")
            chunks.append(ep)
            returns.append(ret)
            remaining -= taken
    else:
        for _ in range(n_episodes):
            key, k_ep = jax.random.split(key)
            ep, ret, key = collect_episode(
                env, actor, config, k_ep, random=random
            )
            chunks.append(ep)
            returns.append(ret)
    return chunks, returns, key


def collect_random(
    env: Env,
    config: Config,
    key: jax.Array,
) -> tuple[list[dict[str, Any]], list[float], jax.Array]:
    """ランダム行動のデータを集め、チャンクのリストと各チャンクの合計報酬を返す。

    random_episodes が 1 以上のときは、その本数だけエピソードが終わるまで集める。
    0 のときは random_steps ステップ集める。done が先に来たチャンクはそこで区切り、
    残りの歩数は新しいエピソードとして続ける。各チャンクは reset から始まる。
    """
    return collect_chunks(
        env,
        None,
        config,
        key,
        episodes=config.random_episodes,
        steps=config.random_steps,
        random=True,
        episodes_name="random_episodes",
        steps_name="random_steps",
    )


def batch_to_jax(batch: dict[str, Any]) -> dict[str, Any]:
    """リプレイバッファの numpy 配列を、損失関数が受け取る JAX 配列にする。

    sample_paths が保証する形は次のとおり（replay_buffer.py の冒頭）。B はバッチ本数、L = seq_len + 1。
      obs[key]: (B, L, ...)  観測。エピソード先頭の観測 o_0 も入る
      act[key]: (B, L, ...)  obs[t] を生んだ直前の行動（エピソード先頭では零）
      rew:      (B, L)       obs[t] と一緒に届いた報酬（エピソード先頭では 0）
      reset:    (B, L)       True の時刻の前で、RSSM は状態をゼロに戻す
      last, term: (B, L)     obs[t] が is_last / is_terminal か（方策モードの継続ヘッドと repval が使う）
    """
    out = {
        "obs": {k: jnp.asarray(v) for k, v in batch["obs"].items()},
        "act": {k: jnp.asarray(v) for k, v in batch["act"].items()},
        "rew": jnp.asarray(batch["rew"]),
        "reset": jnp.asarray(batch["reset"]),
    }
    for k in ("last", "term"):
        if k in batch:
            out[k] = jnp.asarray(batch[k], dtype=bool)
    if "sid" in batch:
        # ブートストラップのマスク用の通し番号。uint32 に収まる範囲で回す。
        out["sid"] = jnp.asarray(np.asarray(batch["sid"]) % (2**32), dtype=jnp.uint32)
    if "n_data" in batch:
        # 計器の正則化（ensemble.anchor）の係数に使う、リプレイの遷移の数。
        out["n_data"] = jnp.asarray(batch["n_data"], dtype=jnp.float32)
    return out


def n_transitions(buffer: ReplayBuffer | StreamReplayBuffer) -> int:
    """リプレイにある遷移（行動）の数。Stream は観測の数で近似する（エピソード先頭の分だけ多い）。"""
    if isinstance(buffer, StreamReplayBuffer):
        return len(buffer)
    return int(sum(len(ep["rew"]) for ep in buffer._episodes))


@eqx.filter_jit
def extract_start_states(agent: Agent, batch: dict[str, Any], key: jax.Array):
    """世界モデルの事後から方策学習の開始状態を取る。

    方策は「ある潜在状態から horizon 手先まで想像し、期待自由エネルギーが
    小さくなる行動」を学ぶ。開始点をゼロ状態にすると、バッファにある軌道と
    無関係な未来を想像してしまう。ここでは実データの系列を observe し、
    その末尾の事後状態（deter と stoch）を開始点にする。

    返した状態には stop_gradient を掛ける。方策の損失から世界モデルの
    重みへ勾配が流れないようにするためである。

    エンコードと observe は毎回同じ形なので JIT する。JIT しないと、呼び出しの
    たびにグラフを組み直し、Point1D の幅でも1回あたり約1秒かかる。
    """
    obs = batch["obs"]
    act = batch["act"]
    reset = batch["reset"]
    B = batch["rew"].shape[0]

    # 観測にそろえた並びなので、すべての観測をエンコードする（world_model_loss と同じ）。
    embeds = _batch_encode(agent.encoder, obs)
    actions = _actions_to_array(act, agent.act_space)
    init = agent.rssm.initial()
    # initial() はサンプル1個分。バッチ B 本へ同じゼロ状態を並べる。
    init_batch = jax.tree.map(lambda x: jnp.broadcast_to(x, (B,) + x.shape), init)
    keys = jax.random.split(key, B)

    def observe_one(init_state, actions_t, embeds_t, resets_t, k):
        return agent.rssm.observe(init_state, actions_t, embeds_t, resets_t, k)

    # observe は系列1本用。vmap でバッチ次元に広げる。
    _, outs = jax.vmap(observe_one)(init_batch, actions, embeds, reset, keys)
    # 末尾状態を開始点にする。
    start = {
        "deter": outs["deter"][:, -1],
        "stoch": outs["stoch"][:, -1],
    }
    return jax.tree.map(jax.lax.stop_gradient, start)


def _store_episode(buffer, episode: dict[str, Any], replay_mode: str) -> None:
    """集めた1本をバッファに入れる。stream では1ステップずつ列へ足す。

    collect_episode は毎回、環境をやり直した観測から始まる。
    そのため列に足すとき、その1本の最初のステップだけ is_first を真にする。
    """
    if replay_mode != "stream":
        buffer.add_episode(episode)
        return
    obs_keys = list(episode["obs"])
    act_keys = list(episode["act"])
    terms = episode.get("term") or [False] * len(episode["rew"])
    for t, (rew, done) in enumerate(zip(episode["rew"], episode["done"])):
        buffer.add_step(
            {k: episode["obs"][k][t] for k in obs_keys},
            {k: episode["act"][k][t] for k in act_keys},
            rew,
            done,
            t == 0,
            {k: episode["obs"][k][t + 1] for k in obs_keys},
            term=terms[t],
        )


def _train_on_chunk(
    agent: Agent,
    buffer: ReplayBuffer | StreamReplayBuffer,
    config: Config,
    taken: int,
    credit: TrainRatio,
    wm_step,
    wm_opt_state,
    joint_step,
    pol_opt_state,
    key: jax.Array,
    rng: np.random.Generator,
    done_updates: int,
    logger=None,
) -> tuple[Agent, Any, Any, jax.Array, int]:
    """チャンクを入れたあと、train_ratio が指定する回数だけ更新する。

    系列を切れるようになるまでは回数を進めない。そのステップは比に含めない。
    方策モードでは joint_step で、同じバッチ・1回の observe から世界モデルと
    方策をまとめて更新する。候補モードでは世界モデルだけを更新する。
    """
    if not buffer.can_sample(config.seq_len):
        return agent, wm_opt_state, pol_opt_state, key, done_updates
    n_updates = credit.updates_for(taken)
    if n_updates <= 0:
        return agent, wm_opt_state, pol_opt_state, key, done_updates
    for i in range(n_updates):
        batch = buffer.sample_paths(config.batch_size, config.seq_len, rng)
        if config.ensemble.anchor != "none":
            batch["n_data"] = np.float32(n_transitions(buffer))
        batch = batch_to_jax(batch)
        key, k_step = jax.random.split(key)
        done = done_updates + i + 1
        if config.action_mode == "policy":
            # DreamerV3 の train 1 回に対応する。observe は1回。
            agent, wm_opt_state, pol_opt_state, _loss, metrics = joint_step(
                agent, wm_opt_state, pol_opt_state, batch, k_step
            )
        else:
            agent, wm_opt_state, _loss, metrics = wm_step(
                agent, wm_opt_state, batch, k_step
            )
        if _should_log_update(done):
            m = {k: float(v) for k, v in metrics.items()}
            print(f"  update {done:03d} " + _format_metrics(m))
            if logger is not None:
                logger(done, m)
    return agent, wm_opt_state, pol_opt_state, key, done_updates + n_updates


def train(
    env: Env,
    config: Config | None = None,
    agent: Agent | None = None,
    logger=None,
    callbacks: Sequence[Callable[[dict[str, Any]], None]] = (),
    param_source=None,
) -> Agent:
    """環境と設定を受け取り、収集と更新を n_rounds 周繰り返す。

    行動は step_latent_and_action。中身は select_action と同じ2モードで、
    事後更新とまとめて JIT する。random_initial が真のときだけ、1周目を一様サンプルにする。
    チャンクをバッファに入れるたびに、train_ratio に従って更新する。
    方策モードでは、同じバッチ・1回の observe で世界モデルと方策を更新し、
    次のチャンクの行動選択に使う。

    1周目の行動は run.pretrain で変えられる（none: random_initial に従う、random: 一様、
    scripted: analytic/scripted.py の「良いデータ」）。run.freeze_wm が真なら、2周目以降は
    集めるだけで世界モデルを更新しない。

    agent を渡したときは Agent.create をせず、その重みから学習を続ける。
    logger を渡すと、ログを出す更新ごとに logger(更新番号, 指標の辞書) を呼ぶ。
    callbacks は収集の Driver に足すコールバック（callback(tran) を毎ステップ）。記録に使う。
    オプティマイザ状態は毎回作り直す（途中の momentum は捨てる）。

    1周目の量は random_episodes / random_steps、
    2周目以降の量は collect_episodes / collect_steps。
    環境ごとの次元や離散・連続の切り替えは、この関数には書かない。
    """
    config = config or Config()
    _validate_train_config(config)
    # efe.param_ig が oracle_count か laplace: 計器の外から情報利得の材料を方策へ渡す（efe/param_source.py）。
    # oracle_count は腕の回数を数え（ランダム収集の歩も数える）、laplace はチャンクごとに refit する。
    if param_source is None:
        param_source = make_param_source(env, config)
    if param_source is not None:
        callbacks = [param_source.on_step, *callbacks]

    # JAX の乱数はキーを split して配る。同じキーを二つの用途に使い回さない。
    key = jax.random.PRNGKey(config.seed)
    key, k_agent = jax.random.split(key)
    # 入出力の次元は環境が宣言する obs_space / act_space から決まる。
    # 評価用に段階を分けるときは、学習済みの agent を受け取り直す。
    if agent is None:
        agent = Agent.create(env.obs_space, env.act_space, config, k_agent)

    if config.replay_mode == "stream":
        buffer = StreamReplayBuffer(capacity=config.stream_capacity)
    else:
        buffer = ReplayBuffer(capacity=config.buffer_capacity)
    # Equinox のモジュールには配列でない設定値も入っている。勾配の対象は配列だけ。
    params = eqx.filter(agent, eqx.is_inexact_array)
    wm_step = None
    joint_step = None
    pol_opt_state = None
    if config.action_mode == "policy":
        # 方策モードは、世界モデルと方策を同じバッチ・1回の observe で更新する。
        wm_opt, pol_opt, joint_step = make_joint_step(config)
        wm_opt_state = wm_opt.init(params)
        pol_opt_state = pol_opt.init(params)
    else:
        # 候補モードは世界モデルだけを更新する。
        wm_opt, wm_step = make_wm_step(config)
        wm_opt_state = wm_opt.init(params)
    # ミニバッチを切り出す乱数は numpy。上の JAX キーとは別系統。
    rng = np.random.default_rng(config.seed)
    credit = TrainRatio(config.train_ratio, config.batch_size * config.seq_len)
    done_updates = 0

    # run.log_arm_values: 各周の終わりに、エピソード先頭の状態での各行動の実用項・パラメータの項を書く。
    arm_file = None
    if config.run.log_arm_values and config.logdir and config.action_mode == "candidate":
        from pathlib import Path

        arm_file = Path(config.logdir) / "arm_values.csv"
        arm_file.write_text("round,step,arm,prag,param_ig\n")

    pretrain = str(config.run.pretrain)
    for round_i in range(config.n_rounds):
        # 1周目と2周目以降で、集める本数（またはステップ数）を別に取る。
        # 1周目の行動は run.pretrain で決める（none なら random_initial に従う）。
        policy = None
        if round_i == 0:
            episodes = config.random_episodes
            steps = config.random_steps
            episodes_name = "random_episodes"
            steps_name = "random_steps"
            random = bool(config.random_initial) if pretrain == "none" else pretrain == "random"
            if pretrain in ("scripted", "arms"):
                from active_inference.analytic.scripted import make_pretrain_policy

                policy = make_pretrain_policy(env, config)
        else:
            episodes = config.collect_episodes
            steps = config.collect_steps
            episodes_name = "collect_episodes"
            steps_name = "collect_steps"
            random = False
        # run.freeze_wm: 1周目のあとは集めるだけで更新しない（「パラメータ既知」の近似）。
        frozen = round_i > 0 and bool(config.run.freeze_wm)
        if policy is not None:
            how = "指定した腕だけで" if pretrain == "arms" else "スクリプトで"
        elif random:
            how = "ランダムに"
        elif config.action_mode == "policy":
            how = "方策で"
        else:
            how = "候補で"
        n_episodes, n_steps = _require_collection(
            episodes, steps, episodes_name, steps_name
        )
        if n_episodes == 0:
            amount = f"{n_steps} ステップ"
        else:
            amount = f"{n_episodes} エピソード"
        frozen_note = "（世界モデルは固定）" if frozen else ""
        print(f"周回 {round_i + 1}/{config.n_rounds}: {how} {amount}集めます{frozen_note}...")

        returns: list[float] = []
        # collect_chunks と同じ区切り。学習をチャンクのあいだに挟むため、ここでは1本ずつ進める。
        if n_episodes == 0:
            remaining = n_steps
            while remaining > 0:
                key, k_ep = jax.random.split(key)
                actor = None if random else agent
                ep, ret, key = collect_episode(
                    env, actor, config, k_ep, random=random, max_steps=remaining,
                    callbacks=callbacks, policy=policy, param_source=param_source,
                )
                taken = len(ep["rew"])
                if taken <= 0:
                    raise RuntimeError("ステップを1つも集められませんでした。")
                _store_episode(buffer, ep, config.replay_mode)
                returns.append(ret)
                if frozen:
                    remaining -= taken
                    continue
                agent, wm_opt_state, pol_opt_state, key, done_updates = _train_on_chunk(
                    agent,
                    buffer,
                    config,
                    taken,
                    credit,
                    wm_step,
                    wm_opt_state,
                    joint_step,
                    pol_opt_state,
                    key,
                    rng,
                    done_updates,
                    logger,
                )
                if param_source is not None:
                    # 乱数は key を割らずに fold_in で作る（他の設定の乱数列を変えない）。
                    param_source.refit(agent, buffer, jax.random.fold_in(key, 0x1AF))
                    if logger is not None and param_source.stats():
                        logger(done_updates, param_source.stats())
                remaining -= taken
        else:
            for _ in range(n_episodes):
                key, k_ep = jax.random.split(key)
                actor = None if random else agent
                ep, ret, key = collect_episode(
                    env, actor, config, k_ep, random=random, callbacks=callbacks, policy=policy,
                    param_source=param_source,
                )
                taken = len(ep["rew"])
                if taken <= 0:
                    raise RuntimeError("ステップを1つも集められませんでした。")
                _store_episode(buffer, ep, config.replay_mode)
                returns.append(ret)
                if frozen:
                    continue
                agent, wm_opt_state, pol_opt_state, key, done_updates = _train_on_chunk(
                    agent,
                    buffer,
                    config,
                    taken,
                    credit,
                    wm_step,
                    wm_opt_state,
                    joint_step,
                    pol_opt_state,
                    key,
                    rng,
                    done_updates,
                    logger,
                )
                if param_source is not None:
                    # 乱数は key を割らずに fold_in で作る（他の設定の乱数列を変えない）。
                    param_source.refit(agent, buffer, jax.random.fold_in(key, 0x1AF))
                    if logger is not None and param_source.stats():
                        logger(done_updates, param_source.stats())
        print(f"  mean return: {float(np.mean(returns)):.3f}")
        print(f"  累計の更新: {done_updates} 回")
        if arm_file is not None:
            _write_arm_values(arm_file, env, agent, config, param_source, round_i, len(buffer), key)

    if config.train_ratio > 0 and not buffer.can_sample(config.seq_len):
        raise RuntimeError(
            f"長さ {config.seq_len} 以上のチャンクが無く、学習できません。"
        )
    return agent


def _write_arm_values(path, env, agent, config, param_source, round_i: int, step: int, key) -> None:
    from active_inference.agent import arm_values

    obs = {k: jnp.asarray(v.zeros()) for k, v in env.obs_space.items()}
    obs["is_first"] = jnp.asarray(True)
    n = action_dim(env.act_space)
    aux = param_source.aux(agent) if param_source is not None else None
    vals = arm_values(agent, obs, n, config, jax.random.fold_in(key, 0xA4), aux)
    prag, pig = np.asarray(vals["prag"]), np.asarray(vals["param_ig"])
    with open(path, "a") as f:
        for a in range(n):
            f.write(f"{round_i},{step},{a},{prag[a]:.6g},{pig[a]:.6g}\n")


def make_env(config: Config):
    """config.env から環境を作る。CLI（main）が使う。"""
    e = config.env
    max_steps = int(e.max_steps) if int(e.max_steps) > 0 else None
    if e.name == "point1d":
        from active_inference.envs.point1d import Point1DEnv

        kwargs = dict(discrete=bool(e.discrete), max_speed=float(e.max_speed), seed=config.seed)
        if max_steps is not None:
            kwargs["max_steps"] = max_steps
        return Point1DEnv(**kwargs)
    if e.name == "point1d_image":
        from active_inference.envs.point1d_image import Point1DImageEnv

        kwargs = dict(
            image_size=int(e.image_size),
            discrete=bool(e.discrete),
            max_speed=float(e.max_speed),
            seed=config.seed,
        )
        if max_steps is not None:
            kwargs["max_steps"] = max_steps
        return Point1DImageEnv(**kwargs)
    if e.name == "info_grid":
        from active_inference.envs.info_grid import InfoGridEnv

        return InfoGridEnv(mode=e.mode, seed=config.seed, max_steps=max_steps)
    extra = {} if max_steps is None else {"max_steps": max_steps}
    if e.name == "tmaze":
        from active_inference.envs.tmaze import TMaze

        return TMaze(**dict(e.tmaze), seed=config.seed, **extra)
    if e.name == "bandit":
        from active_inference.envs.bandit import GaussianBandit

        b = dict(e.bandit)
        b["means"], b["stds"] = list(b["means"]), list(b["stds"])
        return GaussianBandit(**b, seed=config.seed)
    if e.name == "nav2d":
        from active_inference.envs.nav2d import Nav2D

        n = dict(e.nav2d)
        start = None if n.pop("random_start") else tuple(n.pop("start"))
        n.pop("start", None)
        return Nav2D(**{**n, "goal": tuple(n["goal"]), "start": start}, seed=config.seed, **extra)
    if e.name == "mountain_car":
        from active_inference.envs.mountain_car import MountainCar

        return MountainCar(reward=e.mountain_car.reward, seed=config.seed, **extra)
    raise ValueError(f"未知の env.name: {e.name}")


def make_param_source(env: Env, config: Config):
    """efe.param_ig が oracle_count なら OracleParamTable、laplace なら LaplaceParamSource、それ以外は None。"""
    from active_inference.efe.param_source import make_param_source as _make

    return _make(env, config)


def evaluate(
    env: Env,
    agent: Agent,
    config: Config,
    n_episodes: int,
    key: jax.Array,
    callbacks: Sequence[Callable[[dict[str, Any]], None]] = (),
    param_source=None,
) -> list[float]:
    """更新せずに n_episodes 本回し、各エピソードの合計報酬を返す。行動は収集と同じ make_policy。

    param_source は train() に渡したものを続けて使う（回数を持ち越す）。None なら新しく作る。
    """
    if param_source is None:
        param_source = make_param_source(env, config)
    if param_source is not None:
        callbacks = [param_source.on_step, *callbacks]
    returns = []
    for _ in range(n_episodes):
        key, k_ep = jax.random.split(key)
        _, ret, _ = collect_episode(env, agent, config, k_ep, callbacks=callbacks, param_source=param_source)
        returns.append(ret)
    return returns


def main(argv=None) -> None:
    """DreamerV3 と同じ書き方で起動する。

        python -m active_inference.train --configs max_discrete info_grid --efe.param_ig bald_cat \
            --logdir /workspace/logs/efe_bench/xxx

    defaults に --configs のブロックを順に重ね、残りの --key value で上書きする（config.py）。
    logdir を指定すると、実行時の設定を logdir/config.yaml に書き、記録を logdir に出す
    （metrics.jsonl、scores.jsonl、scope/。logger.py を参照）。標準出力には logger.filter に合うキーを出す。
    run.eval_episodes が 1 以上なら、学習のあと更新なしでその本数を回し、eval_episode/ として記録する。

    run.agent が oracle なら、深層モデルの代わりに解析的な正解エージェント（analytic/oracle）を、
    モデルが集めるのと同じエピソード数（random_episodes + collect_episodes × (n_rounds − 1)）だけ回す。
    run.shadow_oracle が真なら、モデルの軌道を oracle にも見せ、oracle/*_first を並べて記録する。
    """
    from pathlib import Path

    from active_inference.config import parse_args
    from active_inference.logger import RunLogger, make_logger

    config = parse_args(argv)
    print(config)
    if config.logdir:
        logdir = Path(config.logdir)
        logdir.mkdir(parents=True, exist_ok=True)
        config.save(str(logdir / "config.yaml"))

    env = make_env(config)
    rec = RunLogger(make_logger(config), env, config)
    n_eval = int(config.run.eval_episodes)
    pair_file = None
    try:
        if config.run.agent == "oracle":
            from active_inference.analytic.oracle import run_oracle, run_oracle_schedule

            oracle_callbacks = [rec.on_step]
            if config.logdir and (config.run.log_steps or config.run.log_ig_pairs):
                pair_file = _StepLogger(Path(config.logdir) / "steps.csv", env)
                oracle_callbacks.append(pair_file)
            by_steps = int(config.random_steps) > 0 or int(config.collect_steps) > 0
            if str(config.run.pretrain) == "none" and not by_steps:
                # 今までどおり（乱数の使い方も同じ）。
                n_train = oracle_episode_budget(config)
                print(f"oracle で {n_train} エピソード回します...")
                oracle = run_oracle(env, config, n_train, callbacks=oracle_callbacks)
            else:
                print(f"oracle をモデルと同じ周回で回します（1 周目: {config.run.pretrain}）...")
                oracle = run_oracle_schedule(env, config, callbacks=oracle_callbacks)
            if n_eval > 0:
                rec.set_mode("eval")
                if pair_file is not None:
                    pair_file.mode = "eval"
                run_oracle(env, config.update(seed=config.seed + 1), n_eval, [rec.on_step], oracle)
            return
        callbacks = [rec.on_step]
        if config.run.shadow_oracle:
            from active_inference.analytic.oracle import make_oracle

            # oracle の書き足した oracle/*_first を rec が記録するよう、rec より前に置く。
            callbacks.insert(0, make_oracle(env, config).shadow_step)
        if config.logdir and (config.run.log_steps or config.run.log_ig_pairs):
            pair_file = _StepLogger(Path(config.logdir) / "steps.csv", env)
            callbacks.append(pair_file)
        param_source = make_param_source(env, config)
        agent = train(env, config, logger=rec.train_metrics, callbacks=callbacks, param_source=param_source)
        if n_eval > 0:
            rec.set_mode("eval")
            if pair_file is not None:
                pair_file.mode = "eval"
            evaluate(
                env, agent, config, n_eval, jax.random.PRNGKey(config.seed + 1), callbacks=callbacks,
                param_source=param_source,
            )
    finally:
        rec.close()
        if pair_file is not None:
            pair_file.close()


class _StepLogger:
    """毎歩の行動を logdir/steps.csv に書く（run.log_steps。旧名 run.log_ig_pairs も同じ）。

    列: step, episode, mode, actor, arm, regret, model_param_ig, oracle_param_ig
      mode             train（学習中の収集）| eval（run.eval_episodes の評価）
      actor            model（深層モデルが選んだ。efe/* がある）| oracle（oracle が選んだ）| pre（1 周目のランダム・スクリプト）
      regret           選んだ腕の期待報酬の差（バンディットのとき。環境の真の値）
      model_param_ig   モデルのパラメータの項（efe/param_ig_first。無ければ空）
      oracle_param_ig  同じ腕での oracle の値（shadow_oracle か oracle 自身。無ければ空）
    is_last の観測と、歩数の上限で止めた観測（どちらも行動を選ばない）は書かない。
    """

    COLUMNS = ("step", "episode", "mode", "actor", "arm", "regret", "model_param_ig", "oracle_param_ig")

    def __init__(self, path, env=None):
        from active_inference.envs.bandit import GaussianBandit

        self.f = open(path, "w")
        self.f.write(",".join(self.COLUMNS) + "\n")
        self.bandit = env if isinstance(env, GaussianBandit) else None
        self.step = 0
        self.episode = -1
        self.mode = "train"  # main が評価（run.eval_episodes）の前に eval にする

    def __call__(self, tran: dict[str, Any]) -> None:
        if tran.get("is_first", False):
            self.episode += 1
        if tran.get("is_last", False):
            return
        if any(k.startswith("efe/") for k in tran):
            actor = "model"
        elif "oracle/g" in tran:
            actor = "oracle"
        else:
            actor = "pre"
        act = np.asarray(tran["action"]).reshape(-1)
        if not np.any(act):
            return  # 歩数の上限で止めた歩（方策を呼ばず、行動は零）
        arm = int(np.argmax(act))
        regret = ""
        if self.bandit is not None:
            b = self.bandit
            regret = f"{b.expected_reward(b.best_arm) - b.expected_reward(arm):.6g}"

        def val(key):
            return f"{float(tran[key]):.6g}" if key in tran else ""

        self.f.write(
            f"{self.step},{self.episode},{self.mode},{actor},{arm},{regret},{val('efe/param_ig_first')},{val('oracle/param_ig_first')}\n"
        )
        self.step += 1

    def close(self) -> None:
        self.f.close()


def collection_schedule(config: Config) -> list[tuple[int, int]]:
    """周回ごとの (エピソード数, 歩数)。train.train と同じ（1 周目は random_*、2 周目以降は collect_*）。"""
    out = [_require_collection(config.random_episodes, config.random_steps, "random_episodes", "random_steps")]
    for _ in range(int(config.n_rounds) - 1):
        out.append(_require_collection(config.collect_episodes, config.collect_steps, "collect_episodes", "collect_steps"))
    return out


def oracle_episode_budget(config: Config) -> int:
    """oracle に回させるエピソード数。モデルが集めるのと同じ本数にする（エピソード数で指定したときだけ）。"""
    if int(config.random_steps) > 0 or int(config.collect_steps) > 0:
        raise ValueError("run.agent=oracle は random_episodes / collect_episodes で量を指定してください。")
    return int(config.random_episodes) + int(config.collect_episodes) * (int(config.n_rounds) - 1)


if __name__ == "__main__":
    main()
