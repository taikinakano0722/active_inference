"""記録。DreamerV3 の main.py の make_logger と、embodied/run/train.py の logfn にならう。

    logger = make_logger(config)          # elements.Logger（標準出力・JSONL・scope）
    rec = RunLogger(logger, env, config)  # 収集の Driver と学習の更新から値を受け取る
    train(env, config, logger=rec.train_metrics, callbacks=[rec.on_step])
    rec.close()

書き出すもの（logdir 直下。DreamerV3 と同じ）
  metrics.jsonl   すべてのスカラー。{"step": 環境ステップ数, キー: 値, ...} が 1 行
  scores.jsonl    episode/score だけ（学習曲線用）
  scope/          scope の形式。python -m scope_viewer --basedir <logdir の親> で見る

キー（step は環境ステップ数。やり直しの観測は数えない）
  episode/score, episode/length, episode/count     エピソードの終わりごと
  epstats/log/<名前>/{avg,max,sum}                  環境の log/* をエピソード内で集計
  epstats/efe/<項>, epstats/oracle/<項>              方策の outs（EFE の各項）のエピソード内平均
  train/loss/..., train/efe/..., train/updates      世界モデル・方策の更新（ログを出す更新ごと）
  policy_video                                      run.video_every エピソードごとの env.render() の列
評価（mode="eval"）のときは episode/ と epstats/ が eval_episode/ と eval_epstats/ になる。
歩数の上限で途中で切ったエピソード（is_last が来ないまま次のやり直しが来たもの）も、
そこで 1 本として記録する。
"""

from __future__ import annotations

from typing import Any

import elements
import numpy as np

from active_inference.spaces import LOG_PREFIX

# エピソード内で平均を取る、方策の outs の接頭辞。
OUT_PREFIXES = ("efe/", "oracle/")


def make_logger(config: Any) -> elements.Logger:
    """config.logdir と config.logger から elements.Logger を作る。logdir が空なら標準出力だけ。"""
    step = elements.Counter()
    logdir = str(config.logdir)
    outputs: list[Any] = [elements.logger.TerminalOutput(config.logger.filter, "Agent")]
    for output in config.logger.outputs:
        if not logdir:
            continue
        if output == "jsonl":
            outputs.append(elements.logger.JSONLOutput(logdir, "metrics.jsonl"))
            # エピソードスコアだけを別ファイルに抜き出す（学習曲線用）。
            outputs.append(elements.logger.JSONLOutput(logdir, "scores.jsonl", "episode/score"))
        elif output == "scope":
            outputs.append(elements.logger.ScopeOutput(elements.Path(logdir), fps=int(config.logger.fps)))
        else:
            raise NotImplementedError(output)
    return elements.Logger(step, outputs)


class RunLogger:
    """Driver のコールバックと、学習ループの logger(更新番号, 指標) を elements.Logger につなぐ。"""

    def __init__(self, logger: elements.Logger, env: Any = None, config: Any = None):
        self.logger = logger
        self.env = env
        self.video_every = int(config.run.video_every) if config is not None else 0
        self.mode = "train"
        self.n_episodes = 0
        self._episode = elements.Agg()
        self._open = False  # やり直しのあと、まだ記録していないエピソードがあるか
        self._frames: list[np.ndarray] | None = None

    @property
    def step(self) -> int:
        return int(self.logger.step)

    def set_mode(self, mode: str) -> None:
        """記録の接頭辞を切り替える（"train" か "eval"）。開いているエピソードは閉じ、本数を数え直す。"""
        if self._open:
            self._end_episode()
        self.mode = mode
        self.n_episodes = 0

    def _prefix(self, name: str) -> str:
        return name if self.mode == "train" else f"{self.mode}_{name}"

    def on_step(self, tran: dict[str, Any]) -> None:
        """Driver.on_step に渡すコールバック。DreamerV3 の logfn と同じ集計。"""
        if tran["is_first"]:
            if self._open:
                self._end_episode()
            self._open = True
            self._episode.result(reset=True)
            record = self.video_every > 0 and self.n_episodes % self.video_every == 0 and self.env is not None
            self._frames = [] if record else None
        else:
            self.logger.step.increment()
            self._episode.add("score", float(tran["reward"]), agg="sum")
            self._episode.add("length", 1, agg="sum")
        for key, value in tran.items():
            if key.startswith(LOG_PREFIX):
                value = np.asarray(value)
                assert value.ndim == 0, (key, value.shape)
                self._episode.add(key + "/avg", value, agg="avg")
                self._episode.add(key + "/max", value, agg="max")
                self._episode.add(key + "/sum", value, agg="sum")
            elif key.startswith(OUT_PREFIXES):
                value = np.asarray(value)
                if value.ndim == 0:
                    self._episode.add(key, value, agg="avg")
        if self._frames is not None:
            self._frames.append(np.asarray(self.env.render()))
        if tran["is_last"]:
            self._end_episode()

    def _end_episode(self) -> None:
        self._open = False
        result = self._episode.result(reset=True)
        score = result.pop("score", 0.0)
        length = result.pop("length", 0)
        self.n_episodes += 1
        self.logger.add(
            {"score": score, "length": length, "count": self.n_episodes}, prefix=self._prefix("episode")
        )
        if result:
            self.logger.add(result, prefix=self._prefix("epstats"))
        if self._frames:
            self.logger.add({self._prefix("policy_video"): np.stack(self._frames)})
        self._frames = None
        self.logger.write()

    def train_metrics(self, update: int, metrics: dict[str, float]) -> None:
        """train(..., logger=...) に渡す。ログを出す更新ごとに呼ばれる。"""
        self.logger.add({**metrics, "updates": update}, prefix="train")
        self.logger.write()

    def add(self, mapping: dict[str, Any], prefix: str | None = None) -> None:
        self.logger.add(mapping, prefix=prefix)
        self.logger.write()

    def close(self) -> None:
        if self._open:
            self._end_episode()
        self.logger.close()
