"""lingua (pip install lingua-language-detector), 75 languages. Native codes: ISO 639-3."""
from typing import List

from .base import Model, need, register


class Lingua(Model):
    name = "lingua"
    description = "lingua (75 languages, all loaded, high accuracy mode)"
    requires = "lingua-language-detector"
    normalize = False
    batch_size = 5000

    def __init__(self):
        self.det = None

    def load(self):
        if self.det is None:
            lingua = need("lingua", "lingua-language-detector")
            self.det = lingua.LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

    def native_labels(self):
        lingua = need("lingua", "lingua-language-detector")
        return [l.iso_code_639_3.name.lower() for l in lingua.Language.all()]

    def predict_batch(self, texts):
        out = []
        for conf in self.det.compute_language_confidence_values_in_parallel(texts):
            out.append((conf[0].language.iso_code_639_3.name.lower(), float(conf[0].value)) if conf else None)
        return out


register(Lingua())
