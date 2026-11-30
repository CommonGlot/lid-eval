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
    normalize = True  # apply commonlid_normalize before predicting (as CommonLID does)
    batch_size = 1000
    requires = ""  # pip package(s) needed, shown in errors

    def load(self):
        pass

    def native_labels(self) -> Sequence[str]:
        raise NotImplementedError

    def predict_batch(self, texts: List[str]) -> List[Prediction]:
        raise NotImplementedError

    def predict(self, texts: List[str]) -> List[Prediction]:
        self.load()
        out: List[Prediction] = []
        for i in range(0, len(texts), self.batch_size):
            chunk = texts[i:i + self.batch_size]
            if self.normalize:
                chunk = [commonlid_normalize(t) for t in chunk]
            out.extend(self.predict_batch(chunk))
        return out


def need(module: str, package: str):
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as e:
        raise SystemExit(f"this model needs `pip install {package}`") from e
