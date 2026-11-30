"""Compact Language Detector 2 (pip install pycld2). Native codes: ISO 639-1 / BCP-47 (`zh-Hant`)."""
from typing import List

from .base import Model, need, register


class CLD2(Model):
    name = "cld2"
    description = "Compact Language Detector 2 (pycld2)"
    requires = "pycld2"
    normalize = False

    def native_labels(self):
        cld2 = need("pycld2", "pycld2")
        return sorted({code for _, code in cld2.LANGUAGES if code and code not in ("un", "xx")})

    def predict_batch(self, texts: List[str]):
        cld2 = need("pycld2", "pycld2")
        out = []
        for t in texts:
            try:
                _, _, details = cld2.detect(t, bestEffort=True)
            except Exception:  # invalid UTF-8 and other input errors
                out.append(None)
                continue
            code, pct = details[0][1], details[0][2]
            out.append(None if code in ("un", "xx") else (code, pct / 100.0))
        return out


register(CLD2())
