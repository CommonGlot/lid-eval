"""Language labels and how a prediction is matched to a benchmark's gold label.

Every code (a model's native output or a benchmark label) is parsed into a Label: an ISO 639-3 language code and,
if the code has one, an ISO 15924 script. Parsing accepts fastText labels (`__label__eng_Latn`), ISO 639-1/-2/-3
(`fa`, `per`, `pes`), BCP-47 (`zh-Hant-TW`), NLLB/FLORES style (`cmn_Hans`, `cat_Latn_vale1252`) and retired codes
(through SIL's retirement table, e.g. `ajp` -> `apc`). Benchmark and model codes go through the same tables.

One protocol. For a gold language g, the correct languages are:
  - g itself and every code rules.json lists with g in same_language (fil/tgl, dialects, retired codes);
  - the macrolanguage of any of these (gold cmn, prediction zho);
  - the members of any of these that is a macrolanguage (gold zho, prediction cmn; gold ara, prediction arb);
  - codes the benchmark accepts next to g (rules.json benchmarks.*.also_correct, added to the line's gold labels).
Sibling members of a macrolanguage are not correct for each other (gold arz, prediction arb: wrong). Scripts are
compared only when both the gold label and the model's labels carry scripts; script groups (Hani covers Hans and
Hant) apply. A gold label with no correct model label is unsupported by the model.
"""
import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Set

DATA = Path(__file__).parent / "data"
# codes that mean "no language decided" in some systems
UNDETERMINED = {"un", "und", "xx", "zxx", "zzp", "mul", "nan_lang", "unknown", ""}


@dataclass(frozen=True, order=True)
class Label:
    lang: str
    script: Optional[str] = None

    def __str__(self):
        return f"{self.lang}_{self.script}" if self.script else self.lang


class _Iso:
    def __init__(self):
        self.ids: Set[str] = set()
        self.alias: Dict[str, str] = {}  # 639-1 / 639-2B / 639-2T / retired -> 639-3
        self.macro_of: Dict[str, str] = {}
        self.members: Dict[str, Set[str]] = {}
        with open(DATA / "iso-639-3.tab", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                self.ids.add(r["Id"])
                for k in ("Part1", "Part2b", "Part2t"):
                    if r[k]:
                        self.alias.setdefault(r[k], r["Id"])
        with open(DATA / "iso-639-3_Retirements.tab", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["Change_To"] and r["Id"] not in self.ids:
                    self.alias.setdefault(r["Id"], r["Change_To"])
        with open(DATA / "iso-639-3-macrolanguages.tab", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                self.macro_of[r["I_Id"]] = r["M_Id"]
                self.members.setdefault(r["M_Id"], set()).add(r["I_Id"])


@lru_cache(maxsize=1)
def iso() -> _Iso:
    return _Iso()


@lru_cache(maxsize=1)
def rules() -> dict:
    return json.loads((DATA.parent / "rules.json").read_text(encoding="utf-8"))


def _is_script(part: str) -> bool:
    return len(part) == 4 and part.isalpha()


@lru_cache(maxsize=200000)
def parse(code: str) -> Optional[Label]:
    """A Label for any supported code format, or None for "undetermined" and unparseable codes."""
    if code is None:
        return None
    c = str(code).strip()
    if c.startswith("__label__"):
        c = c[len("__label__"):]
    if c.lower() in UNDETERMINED:
        return None
    parts = c.replace("-", "_").split("_")
    lang = parts[0].lower()
    script = None
    for p in parts[1:]:
        if _is_script(p):
            script = p.title()
            break
    if lang in UNDETERMINED or not lang.isalpha():
        return None if not script else Label("und", script)  # e.g. GlotLID's und_Xxxx script classes
    I = iso()
    fixed = rules().get("code_fixes", {}).get(lang)
    if fixed:
        lang = fixed
    if lang not in I.ids:
        lang = I.alias.get(lang, lang)
        lang = I.alias.get(lang, lang)  # retired -> retired chains
    if lang not in I.ids and lang not in ("und", "zxx"):
        return None
    return Label(lang, script)


@lru_cache(maxsize=1)
def _macro_members() -> Dict[str, Set[str]]:
    return {k: set(v["members"]) for k, v in rules().get("macro_members", {}).items() if k != "_about"}


def macro(lang: str) -> Optional[str]:
    m = iso().macro_of.get(lang)
    narrowed = _macro_members().get(m)
    return m if narrowed is None or lang in narrowed else None


def members(lang: str) -> Set[str]:
    narrowed = _macro_members().get(lang)
    return set(narrowed) if narrowed is not None else iso().members.get(lang, set())


@lru_cache(maxsize=1)
def _groups() -> Dict[str, Set[str]]:
    out: Dict[str, Set[str]] = {}
    for g in rules()["same_language"]["groups"]:
        codes = set(g["codes"])
        for c in codes:
            out.setdefault(c, set()).update(codes - {c})
    return out


def _script_set(script: Optional[str]) -> Set[Optional[str]]:
    if script is None:
        return {None}
    s = {script}
    for big, small in rules().get("script_groups", {}).items():
        if script == big:
            s.update(small)
        elif script in small:
            s.add(big)
    return s


def same(lang: str) -> Set[str]:
    """lang and the codes rules.json lists with it in same_language."""
    return {lang} | _groups().get(lang, set())


@lru_cache(maxsize=100000)
def correct_langs(lang: str) -> FrozenSet[str]:
    """Every language code that is correct for gold `lang`: itself, its same_language codes, their macrolanguages
    and, for macrolanguages, their members."""
    out = set(same(lang))
    for x in list(out):
        m = macro(x)
        if m:
            out.add(m)
        out |= members(x)
    return frozenset(out)


class Matcher:
    """Projects gold labels into one model's label space."""

    def __init__(self, model_labels: Iterable[Label]):
        self.labels: Set[Label] = {l for l in model_labels if l is not None and l.lang not in ("und", "zxx")}
        self.langs: Set[str] = {l.lang for l in self.labels}
        self.scripted = any(l.script for l in self.labels)
        self.by_lang: Dict[str, Set[Label]] = {}
        for l in self.labels:
            self.by_lang.setdefault(l.lang, set()).add(l)

    def _with_script(self, lang: str, script: Optional[str]) -> Set[Label]:
        have = self.by_lang.get(lang, set())
        if script is None or not self.scripted:
            return set(have)
        ok = _script_set(script)
        return {l for l in have if l.script in ok or l.script is None}

    @lru_cache(maxsize=100000)
    def project(self, gold: Label) -> FrozenSet[Label]:
        """The model labels that count as correct for this gold label (empty: unsupported)."""
        if gold is None:
            return frozenset()
        found = set()
        for lang in correct_langs(gold.lang):
            found |= self._with_script(lang, gold.script)
        return frozenset(found)

    def correct(self, pred: Optional[Label], gold: FrozenSet[Label]) -> bool:
        """Is pred correct for a line whose gold labels project to `gold` (union over the line's gold labels)?"""
        if pred is None:
            return False
        if pred in gold:
            return True
        # the model's own label without script information (e.g. a model that outputs bare codes)
        return pred.script is None and any(pred.lang == g.lang for g in gold)


def _keys(code: str):
    """Lookup keys of a benchmark code in rules.json: the code as written, its language part, its parsed language."""
    c = code.replace("_", "-")
    base = c.split("-")[0]
    keys = [code, c, base]
    lab = parse(code)
    if lab:
        keys.append(lab.lang)
    return keys, (c.split("-")[1] if "-" in c and len(c.split("-")[1]) == 4 else None)


def _expand(to, script):
    to = to if isinstance(to, list) else [to]
    return [t if "_" in t or not script else f"{t}_{script}" for t in to]


def apply_rules(bench: str, lines: List[dict]) -> List[dict]:
    """A benchmark's lines with the rules.json section of the benchmark applied: relabels replace a gold label (a list:
    the line is one class named by the published label, correct for any of them); also_correct codes are added to the
    gold labels, and the line keeps its published class. Applying twice changes nothing."""
    sec = rules()["benchmarks"].get(bench, {})
    sec = rules()["benchmarks"].get(sec.get("same_as"), sec) if "same_as" in sec else sec
    rel, also = sec.get("relabel", {}), sec.get("also_correct", {})
    if not rel and not also:
        return lines
    out = []
    for l in lines:
        gold, label = [], l.get("label")
        for g in l["gold"]:
            keys, script = _keys(g)
            r = next((rel[k] for k in keys if k in rel), None)
            new = _expand(r["to"], script) if r else [g]
            if r and len(new) > 1 and not label:
                label = f"{g.replace('-', '_').split('_')[0]}_{script or new[0].split('_')[1]}"
            a = next((also[k] for k in keys if k in also), None)
            if a:
                new = new + _expand(a["add"], script)
                if not label and set(l["gold"]) <= set(new):
                    label = new[0]
            gold.extend(x for x in new if x not in gold)
        row = dict(l, gold=gold)
        if label:
            row["label"] = label
        out.append(row)
    return out
