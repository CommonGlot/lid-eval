"""fastText-format models: GlotLID, OpenLID, NLLB's LID, fastText lid.176, and any local .bin/.ftz (`fasttext:PATH`).

Run with fastText-turbo (exact fastText predictions, faster). Labels are `__label__xxx_Xxxx` (or `__label__xx`).
"""
import os
from typing import List

from .base import Model, need, register


class FastTextModel(Model):
    requires = "fasttext-turbo"

    batch_size = 20000  # fastText-turbo scores a list in one call (threads share it)

    def __init__(self, name, repo=None, filename=None, url=None, path=None, description="", revision=None):
        self.name, self.repo, self.filename, self.url, self.path = name, repo, filename, url, path
        self.revision = revision
        self.description = description
        self.model = None

    def _file(self):
        if self.path:
            return self.path
        if self.repo:
            from huggingface_hub import hf_hub_download

            return hf_hub_download(self.repo, self.filename, revision=self.revision,
                                   token=os.environ.get("HF_TOKEN") or None)
        cache = os.path.join(os.path.expanduser("~/.cache/lideval/models"), os.path.basename(self.url))
        if not os.path.exists(cache):
            import urllib.request

            os.makedirs(os.path.dirname(cache), exist_ok=True)
            urllib.request.urlretrieve(self.url, cache + ".tmp")
            os.rename(cache + ".tmp", cache)
        return cache

    def load(self):
        if self.model is None:
            ft = need("fasttext", "fasttext-turbo")
            self.model = ft.load_model(self._file())

    def native_labels(self):
        self.load()
        return [l[len("__label__"):] for l in self.model.labels]

    def predict_batch(self, texts: List[str]):
        labels, probs = self.model.predict([t.replace("\n", " ") for t in texts], k=1, threads=self.threads)
        out = []
        for l, p in zip(labels, probs):
            out.append((l[0][len("__label__"):], float(p[0])) if l else None)
        return out


GLOTLID = "cis-lmu/glotlid"
GLOTLID_V4 = "bd7574ed2482e425aea09d7df709e7618b72f8d9"  # the v4 release of Dec 2026
GLOTLID_V4_FIRST = "v4-first"  # the first v4 release (Nov 2026)
for name, fname, rev, desc in (
        ("glotlid-v1", "model_v1.bin", None, "GlotLID v1"),
        ("glotlid-v2", "model_v2.bin", None, "GlotLID v2"),
        ("glotlid-v3", "model_v3.bin", None, "GlotLID v3"),
        ("glotlid-v4", "model_v4.bin", GLOTLID_V4, "GlotLID v4 (2,448 labels)"),
        ("glotlid-v4-small", "model_v4_small.bin", GLOTLID_V4, "GlotLID v4 small (hierarchical softmax, dim 16)"),
        ("glotlid-v4-first", "model_v4.bin", GLOTLID_V4_FIRST, "GlotLID v4, first release (2,060 labels)"),
        ("glotlid-v4-small-first", "model_v4_small.bin", GLOTLID_V4_FIRST, "GlotLID v4 small, first release")):
    register(FastTextModel(name, repo=GLOTLID, filename=fname, revision=rev, description=desc))
register(FastTextModel("openlid-v2", repo="laurievb/OpenLID-v2", filename="model.bin", description="OpenLID-v2 (200 labels)"))
register(FastTextModel("nllb-218", repo="facebook/fasttext-language-identification", filename="model.bin",
                       description="NLLB's LID model (218 labels)"))
register(FastTextModel("lid176", url="https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
                       description="fastText lid.176 (176 languages)"))


def from_path(path: str) -> FastTextModel:
    """`fasttext:PATH` on the command line: any local fastText model (e.g. one trained with lid-train). The name has the
    file's folder too (lid-train writes every run to RUN/model.bin), so two runs never share a name or cached predictions."""
    full = os.path.abspath(path)
    return FastTextModel(f"fasttext:{os.path.basename(os.path.dirname(full))}/{os.path.basename(full)}", path=path,
                         description=path)
