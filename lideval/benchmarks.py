"""Benchmarks: pinned Hugging Face sources, a download into a local JSONL file, and the views that are scored.

A benchmark file has one JSON object per line: {"id", "text", "gold": [label, ...]}. Most lines have one gold label;
cleaned versions can give a text several (it is then correct if the prediction matches any). Views: "full", "words5"
(a random span of 5 words) and "chars20" (a random span of 20 characters), the span seeded by the text, so every
model sees the same input.

Gated sources (CommonLID, FLORES+, BOUQuET): accept their terms on Hugging Face and log in (`hf auth login`) or set
HF_TOKEN. Their terms allow evaluation only; the local files stay on the machine.
"""
import json
import os
import random
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List

from .labels import matches

CACHE = Path(os.environ.get("LIDEVAL_HOME", Path.home() / ".cache" / "lideval")) / "benchmarks"
VIEWS = ("full", "words5", "chars20")


def view(text: str, name: str) -> str:
    if name == "full":
        return text
    rng = random.Random(zlib.crc32(text.encode("utf-8")))
    if name == "words5":
        w = text.split()
        if len(w) <= 5:
            return text
        i = rng.randint(0, len(w) - 5)
        return " ".join(w[i:i + 5])
    if name == "chars20":
        if len(text) <= 20:
            return text
        i = rng.randint(0, len(text) - 20)
        return text[i:i + 20]
    raise ValueError(f"unknown view {name}")


def _load(repo, revision, **kw):
    from datasets import load_dataset

    return load_dataset(repo, revision=revision, token=os.environ.get("HF_TOKEN") or None, **kw)


class Benchmark:
    """Subclasses set `id`, `source`, `revision` and implement rows()."""

    id = ""
    source = ""
    revision = ""
    description = ""

    def rows(self) -> Iterator[dict]:
        raise NotImplementedError

    @property
    def path(self) -> Path:
        return CACHE / f"{self.id}.jsonl"

    def download(self, force: bool = False) -> Path:
        if self.path.exists() and not force:
            return self.path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        n = 0
        with open(tmp, "w", encoding="utf-8") as f:
            for r in self.rows():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        tmp.rename(self.path)
        meta = {"id": self.id, "source": self.source, "revision": self.revision, "lines": n}
        self.path.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
        return self.path

    def lines(self) -> List[dict]:
        self.download()
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(l) for l in f]

    @property
    def note(self) -> str:
        return matches().get("benchmark_notes", {}).get(self.id.replace("-cleaned", "").replace("-corrected", ""), "")


def merge_same_text(rows: Iterator[dict]) -> List[dict]:
    """One line per distinct text, with the gold labels of all its copies (a text given under two labels, e.g. the same
    sentence in the Bosnian and the Croatian translation, is then correct for either)."""
    by_text: Dict[str, dict] = {}
    for r in rows:
        k = " ".join(r["text"].split())
        if k in by_text:
            for g in r["gold"]:
                if g not in by_text[k]["gold"]:
                    by_text[k]["gold"].append(g)
        else:
            by_text[k] = dict(r, gold=list(r["gold"]))
    return list(by_text.values())


class UDHR(Benchmark):
    id = "udhr"
    source = "cis-lmu/udhr-lid"
    revision = "6908db2a27c296158da7e69782d15df911652184"  # the published version CommonLID uses
    description = "UDHR-LID: the Universal Declaration of Human Rights, sentence level"

    def rows(self):
        for r in _load(self.source, self.revision, split="test"):
            yield {"id": str(r["id"]), "text": r["sentence"], "gold": [f"{r['iso639-3']}_{r['iso15924']}"]}


class UDHRCorrected(UDHR):
    id = "udhr-corrected"
    revision = "194e2dbde053026a101a3b5b8bd7cacffc6c48ee"  # relabels with evidence, see the dataset card
    description = ("UDHR-LID with corrected labels (krl->olo, pcd->wln, nbl->nde, tzm->kab, oci Franco-Provencal lines, nba->mck, "
                   "nhn->nch, gnw->gui, kng->yom/ktu, as in GlotUDHR); "
                   "identical sentences of different translations merged with all their labels")

    def rows(self):
        return merge_same_text(super().rows())


class FloresDevtest(Benchmark):
    id = "flores-devtest"
    source = "openlanguagedata/flores_plus"
    revision = "6a4c3d50537cc73d24777cde59fa6040234c1906"  # as pinned by CommonLID
    description = "FLORES+ devtest (the dev split is in GlotLID's training data)"
    split = "devtest"

    def rows(self):
        for r in _load(self.source, self.revision, split=self.split):
            yield {"id": f"{r['iso_639_3']}_{r['iso_15924']}_{r.get('glottocode') or ''}_{r['id']}",
                   "text": r["text"], "gold": [f"{r['iso_639_3']}_{r['iso_15924']}"]}


class FloresDevtestCleaned(FloresDevtest):
    id = "flores-devtest-cleaned"
    description = "FLORES+ devtest, identical sentences of different translations merged with all their labels"

    def rows(self):
        return merge_same_text(super().rows())


class FloresDev(FloresDevtest):
    id = "flores-dev"
    split = "dev"
    description = "FLORES+ dev (CommonLID's FLORES benchmark; in GlotLID's training data)"


class CommonLID(Benchmark):
    id = "commonlid"
    source = "commoncrawl/CommonLID"
    revision = "1ab8feb9fa051f7ad60e80f8592fac0d973ead9b"  # the revision of the CommonLID paper and leaderboard
    description = "CommonLID: human-labelled web lines, 109 varieties (official, as published)"

    def raw(self):
        return _load(self.source, self.revision, split="test")

    def rows(self):
        for i, r in enumerate(self.raw()):
            yield {"id": str(r.get("line_id", i)), "text": r["text"], "gold": [r["tag"]]}


class CommonLIDCleaned(CommonLID):
    id = "commonlid-cleaned"
    description = ("CommonLID cleaned: letterless lines dropped, lin -> gkn (Gokana), each text once with all its gold "
                   "labels (correct if any matches)")

    def rows(self):
        relabel = {k: v["to"] for k, v in matches()["benchmark_relabels"]["commonlid-cleaned"].items() if k != "_about"}
        by_text: Dict[str, dict] = {}
        for i, r in enumerate(self.raw()):
            text = r["text"]
            if not any(unicodedata.category(c).startswith("L") for c in text):
                continue
            g = relabel.get(r["tag"], r["tag"])
            if text in by_text:
                if g not in by_text[text]["gold"]:
                    by_text[text]["gold"].append(g)
            else:
                by_text[text] = {"id": str(r.get("line_id", i)), "text": text, "gold": [g]}
        yield from by_text.values()


def relabel_code(tl: str, relabel: dict) -> str:
    """A cleaned benchmark's gold label: relabel by the full label first (SmolSent ber and ber-Latn are different
    files), then by the language code; a relabel without a script keeps the label's script (kon-Latn -> ktu_Latn)."""
    if tl in relabel:
        return relabel[tl]
    base, _, scr = tl.replace("-", "_").partition("_")
    if base in relabel:
        return relabel[base] + ("_" + scr if scr else "")
    return tl


class SmolSent(Benchmark):
    id = "smolsent"
    source = "google/smol"
    revision = "43939e46fd7a708726df6ed9a23a980ab9806545"  # "SmolSent frozen", as pinned by CommonLID
    description = "SmolSent (google/smol): short human-translated sentences, every target language, deduplicated"
    relabel_key = None

    def rows(self):
        from huggingface_hub import list_repo_files

        relabel = {}
        if self.relabel_key:
            relabel = {k: v["to"] for k, v in matches()["benchmark_relabels"][self.relabel_key].items() if k != "_about"}
        files = sorted(f for f in list_repo_files(self.source, repo_type="dataset", revision=self.revision)
                       if f.startswith("smolsent/") and f.endswith(".jsonl"))
        seen = set()
        for fname in files:
            ds = _load(self.source, self.revision, data_files=fname, split="train")
            for j, r in enumerate(ds):
                text, tl = r.get("trg"), r.get("tl")
                if not text or not tl or (text, tl) in seen:
                    continue
                seen.add((text, tl))
                code = relabel_code(tl, relabel)
                yield {"id": f"{fname}:{j}", "text": text, "gold": [code]}


class SmolSentCleaned(SmolSent):
    id = "smolsent-cleaned"
    description = "SmolSent with kon -> ktu (the kon text is Kituba) and ber -> kab (the ber files are Kabyle, Latin and Tifinagh)"
    relabel_key = "smolsent-cleaned"


class Bouquet(Benchmark):
    id = "bouquet"
    source = "facebook/bouquet"
    revision = "d94056ead369e36842c65bc44b14bd06f1e95e98"
    description = "BOUQuET test, sentence level: 279 varieties, human-translated; English added once per sentence"
    config = "sentence_level"

    def rows(self):
        eng = {}
        for r in _load(self.source, self.revision, name=self.config, split="test"):
            yield {"id": f"{r['src_lang']}:{r['uniq_id']}", "text": r["src_text"], "gold": [r["src_lang"]]}
            if r.get("tgt_text") and r["uniq_id"] not in eng:
                eng[r["uniq_id"]] = r["tgt_text"]
        for uid, text in eng.items():
            yield {"id": f"eng_Latn:{uid}", "text": text, "gold": ["eng_Latn"]}


class BouquetCleaned(Bouquet):
    id = "bouquet-cleaned"
    description = ("BOUQuET test, sentence level, identical sentences of different translations merged with all their "
                   "labels (e.g. 59 of the Bosnian and Croatian sentences are the same text); enl lines also accept enx "
                   "(the enl text is Enxet)")

    def rows(self):
        also = {k: v["add"] for k, v in matches().get("benchmark_also_correct", {}).get(self.id, {}).items() if k != "_about"}

        def with_also():
            for r in Bouquet.rows(self):
                for g in list(r["gold"]):
                    if g in also and also[g] not in r["gold"]:
                        r["gold"].append(also[g])
                yield r
        return merge_same_text(with_also())


class BouquetParagraph(Bouquet):
    id = "bouquet-paragraph"
    config = "paragraph_level"
    description = "BOUQuET test, paragraph level (3-6 sentences): longer inputs"


BENCHMARKS = {b.id: b for b in (UDHR(), UDHRCorrected(), FloresDevtest(), FloresDevtestCleaned(), FloresDev(),
                                CommonLID(), CommonLIDCleaned(), SmolSent(), SmolSentCleaned(), Bouquet(),
                                BouquetCleaned(), BouquetParagraph())}
DEFAULT = ["udhr", "udhr-corrected", "flores-devtest", "flores-devtest-cleaned", "commonlid", "commonlid-cleaned",
           "smolsent", "smolsent-cleaned", "bouquet", "bouquet-cleaned"]


def get(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise SystemExit(f"unknown benchmark {name!r}; known: {', '.join(BENCHMARKS)}")
    return BENCHMARKS[name]
