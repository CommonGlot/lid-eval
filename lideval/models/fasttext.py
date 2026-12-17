"""fastText-format models: GlotLID, OpenLID, NLLB's LID, fastText lid.176, and any local .bin/.ftz (`fasttext:PATH`).

Run with fastText-turbo (exact fastText predictions, faster). Labels are `__label__xxx_Xxxx` (or `__label__xx`).
"""
import os
from typing import List

from .base import Model, need, register


class FastTextModel(Model):
    requires = "fasttext-turbo"

    @property
    def batch_size(self):  # fastText-turbo scores a list in one call (threads share it; on a GPU it batches itself)
        return 500000 if self._devices() else 20000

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

    def _devices(self):
        """--device: None (CPU), "cuda", "cuda:1", "cuda:0,cuda:1" or "cuda:all" (every visible GPU)."""
        if not self.device:
            return None
        if self.device == "cuda:all":
            import torch

            return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or None
        return self.device.split(",")

    def predict_batch(self, texts: List[str]):
        texts = [t.replace("\n", " ") for t in texts]
        dev = self._devices()
        if dev and not self.model.is_quantized() and self.model.f.getArgs().loss.name == "softmax":
            labels, probs = self.model.predict(texts, k=1, threads=self.threads, device=dev)
        else:  # quantized and hierarchical-softmax models run on the CPU
            labels, probs = self.model.predict(texts, k=1, threads=self.threads)
        out = []
        for l, p in zip(labels, probs):
            out.append((l[0][len("__label__"):], float(p[0])) if l else None)
        return out


GLOTLID = "cis-lmu/glotlid"
GLOTLID_V4 = "3895306d5b941d8847d61ab162f68be3aac1964e"  # the v4 release of Dec 2026
for name, fname, rev, desc in (
        ("glotlid-v1", "model_v1.bin", None, "GlotLID v1"),
        ("glotlid-v2", "model_v2.bin", None, "GlotLID v2"),
        ("glotlid-v3", "model_v3.bin", None, "GlotLID v3"),
        ("glotlid-v4", "model_v4.bin", GLOTLID_V4, "GlotLID v4 (2,581 labels)"),
        ("glotlid-v4-small", "model_v4_small.bin", GLOTLID_V4, "GlotLID v4 small (hierarchical softmax, dim 16)")):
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
