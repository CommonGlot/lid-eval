"""Compact Language Detector 3 (pip install gcld3). Native codes: ISO 639-1 with `-Latn` romanized variants."""
from typing import List

from .base import Model, need, register


class CLD3(Model):
    name = "cld3"
    description = "Compact Language Detector 3 (gcld3)"
    requires = "gcld3"
    normalize = False
    # gcld3 has no API for its label set; these are the 107 outputs of its model (google/cld3 README)
    LABELS = ("af am ar bg bg-Latn bn bs ca ceb co cs cy da de el el-Latn en eo es et eu fa fi fil fr fy ga gd gl gu "
              "ha haw hi hi-Latn hmn hr ht hu hy id ig is it iw ja ja-Latn jv ka kk km kn ko ku ky la lb lo lt lv mg "
              "mi mk ml mn mr ms mt my ne nl no ny pa pl ps pt ro ru ru-Latn sd si sk sl sm sn so sq sr st su sv sw ta "
              "te tg th tr uk ur uz vi xh yi yo zh zh-Latn zu").split()

    def __init__(self):
        self.det = None

    def load(self):
        if self.det is None:
            g = need("gcld3", "gcld3")
            self.det = g.NNetLanguageIdentifier(min_num_bytes=0, max_num_bytes=1000)

    def native_labels(self):
        return list(self.LABELS)

    def predict_batch(self, texts):
        out = []
        for t in texts:
            r = self.det.FindLanguage(text=t)
            out.append(None if r.language in ("und", "") else (r.language, float(r.probability)))
        return out


register(CLD3())
