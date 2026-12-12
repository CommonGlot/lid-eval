"""Language labels and how a prediction is matched to a benchmark's gold label.

Every code (a model's native output or a benchmark label) is parsed into a Label: an ISO 639-3 language code and,
if the code has one, an ISO 15924 script. Parsing accepts fastText labels (`__label__eng_Latn`), ISO 639-1/-2/-3
(`fa`, `per`, `pes`), BCP-47 (`zh-Hant-TW`), NLLB/FLORES style (`cmn_Hans`, `cat_Latn_vale1252`) and retired codes
(through SIL's retirement table, e.g. `ajp` -> `apc`). ISO tables (SIL, bundled in lideval/data) give macrolanguage
membership.

Matching (the "matched" protocol). For one model, each gold label is projected into the model's label space:
  1. the model has the gold label itself                   -> only it is correct;
  2. the model has the gold label's macrolanguage          -> the macrolanguage is correct (gold pes, model fas);
  3. the gold label is a macrolanguage the model splits    -> any member the model has is correct (gold ara: arb, ary..);
  4. a group in matches.json links the gold label to labels the model has (corpus merges, renames, fil/tgl, ...)
                                                           -> those are correct;
  otherwise the gold language is unsupported by the model.
Scripts are compared only when both the gold label and the model's labels carry scripts (cmn_Hans vs cmn_Hant stay
apart for GlotLID but not for CLD2); script groups (Hani covers Hans and Hant) apply. The "official" protocol is
CommonLID's: plain equality of ISO 639-3 codes, scripts ignored.
"""
import csv
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, Optional, Set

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
def matches() -> dict:
    return json.loads((DATA.parent / "matches.json").read_text(encoding="utf-8"))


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
    fixed = matches().get("code_fixes", {}).get(lang)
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
    return {k: set(v["members"]) for k, v in matches().get("macro_members", {}).items() if k != "_about"}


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
    for g in matches().get("groups", []):
        codes = set(g["codes"])
        for c in codes:
            out.setdefault(c, set()).update(codes - {c})
    return out


def family(lang: str) -> Optional[str]:
    """The family code of a language for the group protocol (matches.json "families"), or None."""
    for fam, codes in matches().get("families", {}).items():
        if fam != "_about" and lang in codes:
            return fam
    return None


def _script_set(script: Optional[str]) -> Set[Optional[str]]:
    if script is None:
        return {None}
    s = {script}
    for big, small in matches().get("script_groups", {}).items():
        if script == big:
            s.update(small)
        elif script in small:
            s.add(big)
    return s


class Matcher:
    """Projects gold labels into one model's label space ("matched" protocol) or compares codes ("official")."""

    def __init__(self, model_labels: Iterable[Label], protocol: str = "matched"):
        if protocol not in ("matched", "official"):
            raise ValueError("protocol must be matched or official")
        self.protocol = protocol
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
        if self.protocol == "official":
            return frozenset(self.by_lang.get(gold.lang, set()))
        s = gold.script
        # a gold label and the codes matches.json groups with it are one language: all are correct (gold tzm with
        # model labels tzm_Arab and zgh_Tfng: both), so the first step is the code plus its group
        for step in (lambda: {gold.lang} | _groups().get(gold.lang, set()), lambda: {macro(gold.lang)} - {None},
                     lambda: members(gold.lang)):
            found = set()
            for lang in step():
                found |= self._with_script(lang, s)
            if found:
                return frozenset(found)
        return frozenset()

    def correct(self, pred: Optional[Label], gold: FrozenSet[Label]) -> bool:
        """Is pred correct for a line whose gold labels project to `gold` (union over the line's gold labels)?"""
        if pred is None:
            return False
        if pred in gold:
            return True
        if self.protocol == "official":
            return any(pred.lang == g.lang for g in gold)
        # the model's own label without script information (e.g. a model that outputs bare codes)
        return pred.script is None and any(pred.lang == g.lang for g in gold)
