"""Deep Active Inference (Equinox + Optax + Distrax)。

Config は elements に依存するので、使うときに読み込む（golden の参照環境 aif_ref には elements が無い）。
"""

from .spaces import Space

__all__ = ["Config", "Space"]


def __getattr__(name):
    if name == "Config":
        from .config import Config

        return Config
    raise AttributeError(name)
