"""Benchmarks: pinned Hugging Face sources, a download into a local JSONL file, and the views that are scored.

A benchmark file has one JSON object per line: {"id", "text", "gold": [label, ...]}. Most lines have one gold label;
a text that several translations share is one line with all their labels (correct if the prediction matches any).
A line can also name its scoring class ("label"), when its gold labels are alternatives for one class (SmolSent ber).
Views: "full", "words5" (a random span of 5 words) and "chars20" (a random span of 20 characters), the span seeded by
the text, so every model sees the same input.

NTREX is read from GitHub at a pinned commit. Omnilingual: only the text columns of its parquet files are read.

Gated sources (CommonLID, FLORES+, BOUQuET): accept their terms on Hugging Face and log in (`hf auth login`) or set
HF_TOKEN. Their terms allow evaluation only; the local files stay on the machine.
"""
import json
import os
import random
import re
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List

from .labels import matches

CACHE = Path(os.environ.get("LIDEVAL_HOME", Path.home() / ".cache" / "lideval")) / "benchmarks"
VIEWS = ("full", "words5", "chars20")
CLEANING = 4  # bump when a benchmark's lines change, so cached benchmark files are rebuilt
URL = re.compile(r"(?:https?:?//|www\.)\S*|\b(?:[\w-]+\.)+[a-z]{2,6}/\S*", re.IGNORECASE)  # links, domain/path


def clean_web(rows) -> List[dict]:
    """For web text (CommonLID): URLs removed, lines left with no letters dropped (numbers, symbols)."""
    out = []
    for r in rows:
        text = " ".join(URL.sub(" ", r["text"]).split())
        if any(unicodedata.category(c).startswith("L") for c in text):
            out.append(dict(r, text=text))
    return out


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
        return CACHE / f"{self.id}.c{CLEANING}.jsonl"

    def download(self, force: bool = False) -> Path:
        meta_path = self.path.with_suffix(".json")
        if self.path.exists() and not force and meta_path.exists() \
                and json.loads(meta_path.read_text()).get("revision") == self.revision:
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
        return matches().get("benchmark_notes", {}).get(self.id, "")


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
    revision = "797b5d6fb28b5139fb3579cd2b90d5ae67b46b21"  # rebuilt from UDHR+, see the dataset card
    description = ("UDHR-LID: the Universal Declaration of Human Rights, sentence level, with labels corrected as in "
                   "UDHR+; identical sentences of different translations merged with all their labels")

    def rows(self):
        rows = ({"id": str(r["id"]), "text": r["sentence"], "gold": [f"{r['iso639-3']}_{r['iso15924']}"]}
                for r in _load(self.source, self.revision, split="test"))
        return merge_same_text(rows)


class FloresDevtest(Benchmark):
    id = "flores-devtest"
    source = "openlanguagedata/flores_plus"
    revision = "6a4c3d50537cc73d24777cde59fa6040234c1906"  # as pinned by CommonLID
    description = "FLORES+ devtest, identical sentences of different translations merged with all their labels"
    split = "devtest"

    def rows(self):
        rows = ({"id": f"{r['iso_639_3']}_{r['iso_15924']}_{r.get('glottocode') or ''}_{r['id']}",
                 "text": r["text"], "gold": [f"{r['iso_639_3']}_{r['iso_15924']}"]}
                for r in _load(self.source, self.revision, split=self.split))
        return merge_same_text(rows)


class CommonLID(Benchmark):
    id = "commonlid"
    source = "commoncrawl/CommonLID"
    revision = "1ab8feb9fa051f7ad60e80f8592fac0d973ead9b"  # the revision of the CommonLID paper and leaderboard
    description = ("CommonLID: human-labelled web lines; URLs removed, lines with no letters dropped, "
                   "lin -> gkn (Gokana), each text once with all its gold labels (correct if any "
                   "matches)")

    def rows(self):
        relabel = {k: v["to"] for k, v in matches()["benchmark_relabels"]["commonlid"].items() if k != "_about"}
        by_text: Dict[str, dict] = {}
        for i, r in enumerate(_load(self.source, self.revision, split="test")):
            text = r["text"]
            g = relabel.get(r["tag"], r["tag"])
            if text in by_text:
                if g not in by_text[text]["gold"]:
                    by_text[text]["gold"].append(g)
            else:
                by_text[text] = {"id": str(r.get("line_id", i)), "text": text, "gold": [g]}
        yield from clean_web(by_text.values())


def relabel_code(tl: str, relabel: dict) -> List[str]:
    """A benchmark's gold labels for a published label: relabel by the full label first (SmolSent ber and ber-Latn are
    different files), then by the language code; a relabel without a script keeps the label's script (kon-Latn ->
    ktu_Latn); a relabel can be a list (any of them is correct)."""
    base, _, scr = tl.replace("-", "_").partition("_")
    to = relabel.get(tl)
    if to is None and base in relabel:
        to = relabel[base]
        to = [t + ("_" + scr if scr else "") for t in (to if isinstance(to, list) else [to])]
    if to is None:
        return [tl]
    return list(to) if isinstance(to, list) else [to]


class SmolSent(Benchmark):
    id = "smolsent"
    source = "google/smol"
    revision = "43939e46fd7a708726df6ed9a23a980ab9806545"  # "SmolSent frozen", as pinned by CommonLID
    description = ("SmolSent (google/smol): short human-translated sentences, every target language, deduplicated; "
                   "kon -> ktu (the text is Kituba); ber and ber-Latn (Kabyle in Tifinagh and Latin) accept any "
                   "Berber language")

    def rows(self):
        from huggingface_hub import list_repo_files

        relabel = {k: v["to"] for k, v in matches()["benchmark_relabels"]["smolsent"].items() if k != "_about"}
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
                gold = relabel_code(tl, relabel)
                row = {"id": f"{fname}:{j}", "text": text, "gold": gold}
                if len(gold) > 1:  # alternatives (ber: any Berber language) are one class, named by the published label
                    base, _, scr = tl.replace("-", "_").partition("_")
                    row["label"] = f"{base}_{scr or gold[0].split('_')[1]}"
                yield row


class Bouquet(Benchmark):
    id = "bouquet"
    source = "facebook/bouquet"
    revision = "d94056ead369e36842c65bc44b14bd06f1e95e98"
    description = ("BOUQuET test, sentence level: 279 varieties, human-translated; English added once per sentence; "
                   "identical sentences of different translations merged with all their labels (e.g. 59 of the "
                   "Bosnian and Croatian sentences are the same text); enl lines also accept enx (the text is Enxet); "
                   "pbs lines also accept pmq (the text is Northern Pame)")
    config = "sentence_level"

    def published(self):
        eng = {}
        for r in _load(self.source, self.revision, name=self.config, split="test"):
            yield {"id": f"{r['src_lang']}:{r['uniq_id']}", "text": r["src_text"], "gold": [r["src_lang"]]}
            if r.get("tgt_text") and r["uniq_id"] not in eng:
                eng[r["uniq_id"]] = r["tgt_text"]
        for uid, text in eng.items():
            yield {"id": f"eng_Latn:{uid}", "text": text, "gold": ["eng_Latn"]}

    def rows(self):
        also = {k: v["add"] for k, v in matches().get("benchmark_also_correct", {}).get("bouquet", {}).items()
                if k != "_about"}

        def with_also():
            for r in self.published():
                for g in list(r["gold"]):
                    if g in also and also[g] not in r["gold"]:
                        r["gold"].append(also[g])
                yield r
        return merge_same_text(with_also())


class BouquetParagraph(Bouquet):
    id = "bouquet-paragraph"
    config = "paragraph_level"
    description = "BOUQuET test, paragraph level (3-6 sentences): longer inputs"


class NTREX(Benchmark):
    id = "ntrex"
    source = "MicrosoftTranslator/NTREX"  # GitHub, CC BY-SA 4.0
    revision = "468c6b69c7f6a75d31d4743d9daba2af566cc18d"
    description = ("NTREX-128: the 1,997 sentences of WMT19 newstest translated from English, 128 languages and 2 Swiss "
                   "German varieties; regional variants (eng-GB, fra-CA, por-BR, ...) scored as their language; "
                   "identical sentences of different translations merged with all their labels (text found in 10 or "
                   "more translations is untranslated source text and dropped); nso lines also accept sot (the text "
                   "is Southern Sotho)")
    # script of each NTREX code that is not written in Latin script
    SCRIPTS = {"amh": "Ethi", "arb": "Arab", "bak": "Cyrl", "bel": "Cyrl", "ben": "Beng", "bod": "Tibt", "bul": "Cyrl",
               "ckb": "Arab", "div": "Thaa", "dzo": "Tibt", "ell": "Grek", "fas": "Arab", "guj": "Gujr", "heb": "Hebr",
               "hin": "Deva", "hye": "Armn", "jpn": "Jpan", "kan": "Knda", "kat": "Geor", "kaz": "Cyrl", "khm": "Khmr",
               "kir": "Cyrl", "kor": "Hang", "lao": "Laoo", "mal": "Mlym", "mar": "Deva", "mey": "Arab", "mkd": "Cyrl",
               "mon": "Cyrl", "mya": "Mymr", "nep": "Deva", "pan": "Guru", "prs": "Arab", "pus": "Arab", "rus": "Cyrl",
               "shi": "Arab", "sin": "Sinh", "snd": "Arab", "tam": "Taml", "tat": "Cyrl", "tel": "Telu", "tgk": "Cyrl",
               "tha": "Thai", "tir": "Ethi", "uig": "Arab", "ukr": "Cyrl", "urd": "Arab", "yue": "Hant",
               "zho-CN": "Hans", "zho-TW": "Hant", "srp-Cyrl": "Cyrl"}

    def label(self, code: str) -> str:
        base = code.split("-")[0]
        scr = self.SCRIPTS.get(code) or self.SCRIPTS.get(base)
        if scr is None:
            part = code.split("-")[1] if "-" in code else ""
            scr = part if len(part) == 4 and part.istitle() else "Latn"
        return f"{base}_{scr}"

    def published(self):
        from urllib.request import urlopen

        raw = f"https://raw.githubusercontent.com/{self.source}/{self.revision}/"
        tree = json.load(urlopen(f"https://api.github.com/repos/{self.source}/git/trees/{self.revision}?recursive=1"))
        files = sorted(t["path"] for t in tree["tree"] if t["type"] == "blob" and t["path"].endswith(".txt")
                       and t["path"].split("/")[0] in ("NTREX-128", "NTREX-additional"))
        for path in files:
            code = path.rsplit("/", 1)[-1].split(".")[1]  # newstest2019-ref[-2].CODE.txt
            gold = self.label(code)
            text = urlopen(raw + path).read().decode("utf-8")
            for i, line in enumerate(text.split("\n")):
                if line.strip():
                    yield {"id": f"{code}:{path.rsplit('/', 1)[-1].split('.')[0]}:{i}", "text": line.strip(),
                           "gold": [gold]}

    def rows(self):
        also = {k: v["add"] for k, v in matches().get("benchmark_also_correct", {}).get(self.id, {}).items()
                if k != "_about"}

        def with_also():
            for r in self.published():
                for g in list(r["gold"]):
                    if g in also and also[g] not in r["gold"]:
                        r["gold"].append(also[g])
                yield r
        # a text in 10 or more translations is source text left untranslated (a French quote in 66 files)
        return [r for r in merge_same_text(with_also()) if len(r["gold"]) < 10]


class Omnilingual(Benchmark):
    id = "omnilingual"
    source = "facebook/omnilingual-asr-corpus"  # CC BY 4.0; only the text columns are read, no audio
    revision = "8648ba8946377697b427ae952076e49fc0e5e44d"
    description = ("Omnilingual ASR corpus, dev and test: transcribed speech (read prompts and spontaneous speech), "
                   "speakers not in train; <...> annotations removed, cut into sentences (lines of >= 4 words), as the "
                   "GlotLID corpus files from its train split; identical sentences of different labels merged with all their labels")
    splits = ("dev", "test")
    TAG = re.compile(r"<[^>]*>|<<|>>")
    CTRL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f-\x9f\u200b\ufeff]")
    SPLIT = re.compile(r"(?<=[.?!।॥؟።။。！？])\s+|\n+")
    NOSPACE = {"Hans", "Hant", "Hani", "Jpan", "Thai", "Laoo", "Khmr", "Mymr", "Tibt"}

    def published(self):
        import time
        from concurrent.futures import ThreadPoolExecutor

        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem, list_repo_files

        token = os.environ.get("HF_TOKEN") or None
        fs = HfFileSystem(token=token)
        files = sorted(f for f in list_repo_files(self.source, repo_type="dataset", revision=self.revision, token=token)
                       if f.endswith(".parquet") and f.rsplit("/", 1)[-1].split("-")[0] in self.splits)
        cols = ["iso_639_3", "iso_15924", "segment_id", "raw_text"]

        def read(f):
            for k in range(6):
                try:
                    with fs.open(f"datasets/{self.source}@{self.revision}/{f}", block_size=2 ** 20) as fh:
                        return f, pq.read_table(fh, columns=cols).to_pylist()
                except Exception:
                    if k == 5:
                        raise
                    time.sleep(10 * (k + 1))  # the Hub rate-limits many range reads

        with ThreadPoolExecutor(8) as ex:
            for f, rows in ex.map(read, files):
                split = f.rsplit("/", 1)[-1].split("-")[0]
                for i, r in enumerate(rows):
                    gold = f"{r['iso_639_3']}_{r['iso_15924']}"
                    for j, text in enumerate(self.sentences(r["raw_text"], r["iso_15924"])):
                        yield {"id": f"{gold}:{split}:{r.get('segment_id') or i}:{j}", "text": text, "gold": [gold]}

    def sentences(self, raw, script):
        """A recording's transcript cut at line breaks and sentence ends; runs of more than 50 words cut into 25-word
        pieces; kept with >= 4 words (>= 20 characters for scripts without spaces) and >= 60% letters."""
        text = self.CTRL.sub("", self.TAG.sub(" ", raw or ""))
        for sent in self.SPLIT.split(text):
            w = sent.split()
            for c in [w] if len(w) <= 50 else [w[i:i + 25] for i in range(0, len(w), 25)]:
                x = " ".join(c).strip(" -–—,;:")
                if (len(x.replace(" ", "")) < 20) if script in self.NOSPACE else (len(c) < 4):
                    continue
                letters = sum(ch.isalpha() or unicodedata.category(ch).startswith("M") for ch in x)
                if letters >= 0.6 * len(x.replace(" ", "")):
                    yield x

    def rows(self):
        return merge_same_text(self.published())


BENCHMARKS = {b.id: b for b in (UDHR(), FloresDevtest(),
                                CommonLID(), SmolSent(), Bouquet(), BouquetParagraph(), NTREX(),
                                Omnilingual())}
DEFAULT = ["udhr", "flores-devtest", "commonlid", "smolsent", "bouquet", "ntrex", "omnilingual"]


def get(name: str) -> Benchmark:
    if name not in BENCHMARKS:
        raise SystemExit(f"unknown benchmark {name!r}; known: {', '.join(BENCHMARKS)}")
    return BENCHMARKS[name]
