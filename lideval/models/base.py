"""The model interface. A model file defines one class (or a few configurations of one class) and registers them.

A model returns, for each text, its top prediction as (native code, probability or None), or None when it does not
decide. It declares the native codes it can output (`native_labels`), which define what it supports. Everything about
codes (parsing, macrolanguages, matching to a benchmark) is done by lideval.labels, never by the model.
"""
import re
from typing import Dict, List, Optional, Sequence, Tuple

Prediction = Optional[Tuple[str, Optional[float]]]
REGISTRY: Dict[str, "Model"] = {}


def register(model: "Model") -> "Model":
    if model.name in REGISTRY:
        raise ValueError(f"model {model.name} registered twice")
    REGISTRY[model.name] = model
    return model


_NON_WORD = None


def commonlid_normalize(text: str) -> str:
    """The CommonLID / OpenLID-v2 input cleaner: one line, lowercase, no punctuation or digits, single spaces."""
    global _NON_WORD
    if _NON_WORD is None:
        import regex

        _NON_WORD = regex.compile(r"[^\p{Word}\p{Zs}]|\d")
    t = text.strip().replace("\n", " ").lower()
    t = _NON_WORD.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


class Model:
    """Subclasses implement load(), native_labels() and predict_batch()."""

    name = ""
    description = ""
    normalize = "commonlid"  # input normalization, the same for every model in a run (set by the CLI's --normalize)
    batch_size = 1000
    requires = ""  # pip package(s) needed, shown in errors

    def load(self):
        pass

    def native_labels(self) -> Sequence[str]:
        raise NotImplementedError

    def predict_batch(self, texts: List[str]) -> List[Prediction]:
        raise NotImplementedError

    threads = 1  # models that can use several threads read this (set by the CLI's --threads)
    device = None  # models that can use a GPU read this (set by the CLI's --device); None = CPU

    def predict(self, texts: List[str]) -> List[Prediction]:
        """Predictions for `texts`. Loading happens before, and self.timing records the seconds spent normalizing
        and predicting, so speeds compare the models themselves."""
        import time

        self.load()
        out: List[Prediction] = []
        self.timing = {"normalize": 0.0, "predict": 0.0}
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            if self.normalize == "commonlid":
                t = time.perf_counter()
                chunk = [commonlid_normalize(x) for x in chunk]
                self.timing["normalize"] += time.perf_counter() - t
            t = time.perf_counter()
            out.extend(self.predict_batch(chunk))
            self.timing["predict"] += time.perf_counter() - t
        return out


def need(module: str, package: str):
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as e:
        raise SystemExit(f"this model needs `pip install {package}`") from e
