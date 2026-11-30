"""langid.py (pip install py3langid), 142 classes in py3langid's current model. Native codes: ISO 639-1."""
import os
from typing import List

from .base import Model, need, register


class LangId(Model):
    name = "langid"
    description = "langid.py (py3langid, 142 classes in py3langid's current model)"
    requires = "py3langid"
    normalize = False

    def __init__(self):
        self.ident = None

    def load(self):
        if self.ident is None:
            m = need("py3langid.langid", "py3langid")
            self.ident = m.LanguageIdentifier.from_modelpath(os.path.join(m.MODEL_DIR, m.MODEL_FILE), norm_probs=True)

    def native_labels(self):
        self.load()
        return list(self.ident.nb_classes)

    def predict_batch(self, texts):
        return [tuple(self.ident.classify(t)) if t.strip() else None for t in texts]


register(LangId())
