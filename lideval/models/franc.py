"""franc (pip install pyfranc). Native codes: ISO 639-3. Trained on UDHR, so not scored there."""
from typing import List

from .base import Model, need, register


class Franc(Model):
    name = "pyfranc"
    description = "franc (pyfranc; trained on UDHR, so not scored there)"
    requires = "pyfranc"
    normalize = False

    def native_labels(self):
        franc = need("pyfranc.franc", "pyfranc")
        langs = set()
        for script_langs in franc.data.values():
            langs.update(script_langs.keys())
        return sorted(langs)

    def predict_batch(self, texts):
        franc = need("pyfranc.franc", "pyfranc")
        out = []
        for t in texts:
            r = franc.lang_detect(t)
            out.append(None if not r or r[0][0] == "und" else (r[0][0], float(r[0][1])))
        return out


register(Franc())
