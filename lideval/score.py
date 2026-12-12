"""Scores of one model on one benchmark view, and comparisons across models.

Per gold class c (a benchmark label), with P(c) = the model labels that count as correct for c (labels.Matcher):
  recall    = lines of c predicted in P(c) / lines of c
  precision = lines of c predicted in P(c) / all lines predicted in P(c)
  FPR       = lines of other classes predicted in P(c) / lines of other classes
A class the model does not support has P(c) empty: recall and F1 are 0.
Matched protocol: gold labels with the same P(c) are one class (`members` lists them). A model that predicts a macro
(msa) scores the benchmark's members (zsm, ind) as one class named by its label, and that group counts as one
language; a model label without script detail (cmn_Hani) does the same for cmn_Hans and cmn_Hant. A gold macro that
the model splits (SmolSent orm, model gaz and hae) stays one class, correct for any member. A benchmark with a
macro and its members (CommonLID msa, ind, zsm): a correct answer counts as a prediction of its own class only, so an
msa line answered ind is correct for msa and no false positive of ind; wrong answers count against every class whose
P(c) has the predicted label.

Summaries (each computed from its own lines, as in the CommonLID and GlotLID papers):
  all     every line; macro over every gold class (unsupported classes count as 0): CommonLID's main number
  cov     only the lines whose gold class the model supports; macro over those classes (the GlotLID papers' "cov")
  cov_commonlid  every line, macro over the supported classes only: CommonLID's leaderboard "cov" (text in
          unsupported languages still counts as false positives of the supported ones)
  shared  (shared()) only the lines whose gold class every compared model supports
  accuracy (all and cov lines), and calibration: ECE (15 bins of the top probability) over covered lines, overall and
  by input length (characters: 1-10, 11-20, 21-40, 41-80, 81-160, 161+).

Protocols: "matched" and "official" (labels.Matcher), and "group": the matched protocol after mapping every code of a
family in matches.json (e.g. bos/hrv/srp/cnr/hbs -> hbs) to the family, in the gold labels, the model's labels and its
predictions, so a Bosnian line answered Croatian counts as correct.
"""
from collections import defaultdict
from typing import Dict, Iterable, List, Optional

from .labels import Label, Matcher, family, parse


def _to_family(code: str) -> str:
    l = parse(code)
    if l is None:
        return code
    f = family(l.lang)
    if f is None:
        return code
    return f + ("_" + l.script if l.script else "")

LENGTH_BINS = (10, 20, 40, 80, 160, 1 << 30)


def ece(conf: List[float], ok: List[bool], bins: int = 15) -> Optional[float]:
    if not conf:
        return None
    tot, e = len(conf), 0.0
    buckets = defaultdict(list)
    for c, o in zip(conf, ok):
        buckets[min(bins - 1, int(c * bins))].append((c, o))
    for items in buckets.values():
        e += len(items) / tot * abs(sum(o for _, o in items) / len(items) - sum(c for c, _ in items) / len(items))
    return e


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def merge_classes(lines: List[dict], m: Matcher):
    """Gold labels whose model labels P(c) are the same set become one class: named by the model label when P(c) is
    one label (zsm and ind -> msa_Latn), else by the gold labels joined with '+'. Unsupported labels stay apart.
    Returns the lines with renamed gold labels and {class: [gold labels]} for the merged classes."""
    by_proj: Dict[frozenset, set] = defaultdict(set)
    for l in lines:
        for g in l["gold"]:
            lab = parse(g)
            proj = m.project(lab) if lab else frozenset()
            if proj:
                by_proj[proj].add(g)
    rename, merged = {}, {}
    for proj, golds in by_proj.items():
        if len(golds) < 2:
            continue
        langs = {g.split("_")[0] for g in golds}
        scripts = {l.script for l in proj}
        if len(proj) == 1:
            name = str(next(iter(proj)))
        elif len(langs) == 1 and len(scripts) == 1 and None not in scripts:  # zho_Hans + zho_Hant -> zho_Hani
            name = f"{langs.pop()}_{scripts.pop()}"
        else:
            name = "+".join(sorted(golds))
        merged[name] = sorted(golds)
        for g in golds:
            rename[g] = name
    if not rename:
        return lines, merged
    out = []
    for l in lines:
        gold = list(dict.fromkeys(rename.get(g, g) for g in l["gold"]))
        out.append(dict(l, gold=gold) if gold != l["gold"] else l)
    return out, merged


def score(lines: List[dict], preds: List[Optional[list]], model_labels: Iterable[str], protocol: str = "matched",
          texts: Optional[List[str]] = None, only: Optional[set] = None) -> dict:
    """lines: benchmark lines ({gold: [...]}); preds: [native_code, prob] or None per line; texts: the inputs scored
    (for length bins). Returns per-class metrics and the all/cov summaries. With `only` (a set of gold labels) only
    the lines with a gold label in it are scored (used for cov and shared)."""
    if protocol == "group":
        lines = [dict(l, gold=sorted({_to_family(g) for g in l["gold"]})) for l in lines]
        preds = [[_to_family(p[0]), *p[1:]] if p else p for p in preds]
        model_labels = sorted({_to_family(c) for c in model_labels})
        if only is not None:
            only = {_to_family(g) for g in only}
        r = score(lines, preds, model_labels, "matched", texts, only)
        r["protocol"] = "group"
        return r
    if only is not None:
        keep = [i for i, l in enumerate(lines) if l.get("label") in only or any(g in only for g in l["gold"])]
        lines = [lines[i] for i in keep]
        preds = [preds[i] for i in keep]
        texts = [texts[i] for i in keep] if texts else None
    m = Matcher([parse(l) for l in model_labels], protocol)
    if protocol == "matched":
        lines, merged = merge_classes(lines, m)
    else:
        merged = {}
    classes: Dict[str, dict] = {}
    proj_of: Dict[str, frozenset] = {}

    def cls(code):
        if code not in classes:
            g = parse(code)
            proj_of[code] = m.project(g) if g else frozenset()
            classes[code] = {"label": code, "members": merged.get(code, [code]), "gold": 0, "tp": 0, "pred": 0,
                             "supported": bool(proj_of[code])}
        return classes[code]

    rows = []
    for i, (line, pr) in enumerate(zip(lines, preds)):
        golds = line["gold"]
        for g in golds:
            cls(g)
        union = frozenset().union(*(proj_of[g] for g in golds))
        p = parse(pr[0]) if pr else None
        ok = m.correct(p, union)
        # the line belongs to the gold label it matched (several gold labels: correct if any matches), or to the class
        # the line names when its gold labels are alternatives for one class
        home = line.get("label")
        if home:
            if home not in classes:
                proj_of[home] = union
                classes[home] = {"label": home, "members": [home], "gold": 0, "tp": 0, "pred": 0,
                                 "supported": bool(union)}
        else:
            home = next((g for g in golds if m.correct(p, proj_of[g])), golds[0]) if ok else golds[0]
        rows.append((home, p, ok, pr[1] if pr and pr[1] is not None else None, bool(union),
                     len((texts[i] if texts else line["text"]))))
        classes[home]["gold"] += 1
        if ok:
            classes[home]["tp"] += 1
    # predictions per class: lines predicted in P(c), whatever their gold
    by_label = defaultdict(set)
    for code, proj in proj_of.items():
        for l in proj:
            by_label[l].add(code)
    by_lang = defaultdict(set)
    for code, proj in proj_of.items():
        for l in proj:
            by_lang[l.lang].add(code)
    for home, p, ok, prob, sup, n in rows:
        if p is None:
            continue
        if ok:  # a correct answer is a prediction of its own class only (CommonLID msa answered ind: not an ind FP)
            classes[home]["pred"] += 1
            continue
        targets = by_label.get(p, set())
        if p.script is None or protocol == "official":
            targets = targets | by_lang.get(p.lang, set())
        for code in targets:
            classes[code]["pred"] += 1
    total = len(rows)
    for c in classes.values():
        c["precision"] = c["tp"] / c["pred"] if c["pred"] else 0.0
        c["recall"] = c["tp"] / c["gold"] if c["gold"] else 0.0
        pr_, rc = c["precision"], c["recall"]
        c["f1"] = 2 * pr_ * rc / (pr_ + rc) if pr_ + rc else 0.0
        neg = total - c["gold"]
        c["fpr"] = (c["pred"] - c["tp"]) / neg if neg else 0.0
    gold_classes = [c for c in classes.values() if c["gold"] > 0]

    def summary(cs):
        return {"classes": len(cs), "macro_f1": _mean(c["f1"] for c in cs), "macro_precision": _mean(c["precision"] for c in cs),
                "macro_recall": _mean(c["recall"] for c in cs), "macro_fpr": _mean(c["fpr"] for c in cs)}

    cov_rows = [r for r in rows if r[4]]
    calib = [(r[3], r[2], r[5]) for r in cov_rows if r[3] is not None]
    by_len, lo = {}, 0
    for hi in LENGTH_BINS:
        sel = [(c, o) for c, o, n in calib if lo < n <= hi]
        if sel:
            by_len[f"{lo + 1}-{hi if hi < 1 << 29 else ''}"] = {"lines": len(sel), "ece": ece([c for c, _ in sel], [o for _, o in sel])}
        lo = hi
    result = {
        "protocol": protocol,
        "lines": total,
        "all": dict(summary(gold_classes), accuracy=_mean(r[2] for r in rows)),
        "unsupported": sorted(c["label"] for c in gold_classes if not c["supported"]),
        "ece": ece([c for c, _, _ in calib], [o for _, o, _ in calib]),
        "ece_by_length": by_len,
        "per_class": sorted(gold_classes, key=lambda c: c["label"]),
    }
    supported = {g for c in gold_classes if c["supported"] for g in [c["label"], *c["members"]]}
    if only is None:
        result["cov_commonlid"] = summary([c for c in gold_classes if c["supported"]])
        # cov: the same scores on only the lines whose gold class the model supports
        sub = score(lines, preds, model_labels, protocol, texts, only=supported) if supported else None
        result["cov"] = dict(sub["all"], lines=sub["lines"]) if sub else {"classes": 0, "macro_f1": None, "lines": 0}
        result["per_class_cov"] = sub["per_class"] if sub else []
        result["ece"] = sub["ece"] if sub else None
        result["ece_by_length"] = sub["ece_by_length"] if sub else {}
    return result


def shared(results: Dict[str, dict], data: Dict[str, tuple]) -> dict:
    """Scores of each model on only the lines whose gold class every model in `results` supports.
    results: name -> score(); data: name -> (lines, preds, model_labels, protocol, texts)."""
    common = None
    for r in results.values():
        sup = {g for c in r["per_class"] if c["supported"] for g in c.get("members", [c["label"]])}
        # (class names differ between models when one merges members, so models are compared on the gold labels)
        common = sup if common is None else common & sup
    out = {"classes": sorted(common or [])}
    for name in results:
        lines, preds, labels, protocol, texts = data[name]
        sub = score(lines, preds, labels, protocol, texts, only=common) if common else None
        out[name] = dict(sub["all"], lines=sub["lines"]) if sub else {"macro_f1": None}
    return out
