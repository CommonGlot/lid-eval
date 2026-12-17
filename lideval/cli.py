"""lid-eval: evaluate language identifiers on UDHR-LID, CommonLID, FLORES+, SmolSent and BOUQuET.

    lid-eval list                                              # models and benchmarks
    lid-eval download -b commonlid -b bouquet                  # fetch benchmarks (gated ones need `hf auth login`)
    lid-eval run -m glotlid-v4 -m cld2 -b udhr -b commonlid    # predict (cached) and score
    lid-eval run -m fasttext:runs/v5/model.bin -b flores-devtest --views full chars20

Predictions are cached per model, benchmark and view (OUT/preds/MODEL/BENCHMARK/VIEW.jsonl), so adding a model does not
redo the others. Scores go to OUT/scores/*.json and a markdown table to OUT/report.md.
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

from . import benchmarks as B
from . import models as M
from .labels import rules
from .score import score, shared


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def predictions(model, bench, view, out: Path, lines):
    path = out / "preds" / model.name.replace("/", "_").replace(":", "_") / bench.id / f"{view}.{model.normalize}.jsonl"
    texts = [B.view(l["text"], view) for l in lines]
    rev = getattr(model, "revision", None)  # a re-pinned model (new HF commit) is predicted again
    meta = path.with_suffix(".model.json")
    if path.exists() and (json.loads(meta.read_text()).get("revision") if meta.exists() else None) == rev:
        cached = [json.loads(x) for x in open(path, encoding="utf-8")]
        if len(cached) == len(lines) and all(c["id"] == l["id"] and c.get("h") == zlib.crc32(t.encode("utf-8"))
                                             for c, l, t in zip(cached, lines, texts)):
            return [c["pred"] for c in cached], texts
    log(f"predicting {model.name} on {bench.id} ({view}, {len(lines):,} lines, {model.threads} thread(s))")
    model.load()  # not timed
    preds = model.predict(texts)
    tm = getattr(model, "timing", {"normalize": 0.0, "predict": 0.0})
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for l, t, p in zip(lines, texts, preds):
            f.write(json.dumps({"id": l["id"], "h": zlib.crc32(t.encode("utf-8")), "pred": list(p) if p else None},
                               ensure_ascii=False) + "\n")
    if rev:
        meta.write_text(json.dumps({"revision": rev}) + "\n")
    elif meta.exists():
        meta.unlink()
    n = len(lines)
    # speed = the model's prediction only (no loading, no input normalization); preprocessing is recorded apart
    speed = {"lines": n, "threads": model.threads, "device": model.device, "predict_seconds": round(tm["predict"], 4),
             "lines_per_second": round(n / max(tm["predict"], 1e-9)),
             "preprocessing_seconds": round(tm["normalize"], 4)}
    path.with_suffix(".speed.json").write_text(json.dumps(speed) + "\n")
    log(f"  {speed['lines_per_second']:,} lines/s")
    return [list(p) if p else None for p in preds], texts


def run(a):
    out = Path(a.out)
    trained = {k: v for k, v in rules().get("trained_on", {}).items() if k != "_about"}
    models = [M.get(m) for m in a.model]
    names = [m.name for m in models]
    if len(set(names)) < len(names):
        raise SystemExit(f"two models have the same name ({', '.join(sorted({n for n in names if names.count(n) > 1}))}); "
                         "their cached predictions would mix. Rename or move one of the files.")
    for m in models:
        m.threads = a.threads
        m.device = a.device
        m.normalize = a.normalize  # the same input for every model
    benches = [B.get(b) for b in (a.benchmark or B.DEFAULT)]
    table = []
    for bench in benches:
        lines = bench.lines()
        for view in a.views:
            results, data = {}, {}
            for model in models:
                if bench.id in trained.get(model.name, []):
                    table.append((bench.id, view, model.name, None))
                    continue
                preds, texts = predictions(model, bench, view, out, lines)
                labels = model.native_labels()
                r = score(lines, preds, labels, texts)
                data[model.name] = (lines, preds, labels, texts)
                r.update(model=model.name, benchmark=bench.id, view=view, normalize=a.normalize)
                p = out / "scores" / f"{model.name.replace('/', '_').replace(':', '_')}__{bench.id}__{view}__{a.normalize}.json"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(r, indent=1, ensure_ascii=False) + "\n")
                results[model.name] = r
                table.append((bench.id, view, model.name, r))
            if len(results) > 1:
                s = shared(results, data)
                for name in results:
                    results[name]["shared"] = s[name]
                table.append((bench.id, view, "__shared__", s))
    report = (f"Input: {'CommonLID-normalized text' if a.normalize == 'commonlid' else 'raw text'} for every model; "
              f"{a.threads} thread(s).\n\n" + render(table))
    (out / "report.md").write_text(report)
    print(report)


def _pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def render(table) -> str:
    out = ["| benchmark | view | model | F1 cov | coverage | F1 cov (CommonLID) | F1 all | "
           "F1 shared | accuracy cov | ECE |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    shared_n = {}
    for bench, view, model, r in table:
        if model == "__shared__":
            shared_n[(bench, view)] = len(r["classes"])
    for bench, view, model, r in table:
        if model == "__shared__":
            continue
        if r is None:
            out.append(f"| {bench} | {view} | {model} | -- (trained on it) | | | | | | |")
            continue
        sh = r.get("shared", {}).get("macro_f1")
        n_sh = shared_n.get((bench, view))
        out.append(f"| {bench} | {view} | {model} | {_pct(r['cov']['macro_f1'])} | "
                   f"{r['coverage']['classes']}/{r['coverage']['labels']} | "
                   f"{_pct(r['cov_commonlid']['macro_f1'])} | {_pct(r['all']['macro_f1'])} | "
                   f"{_pct(sh) + (f' ({n_sh})' if n_sh else '') if sh is not None else ''} | "
                   f"{_pct(r['cov']['accuracy'])} | {'' if r['ece'] is None else format(r['ece'], '.3f')} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(prog="lid-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="models and benchmarks")
    d = sub.add_parser("download", help="download benchmarks")
    d.add_argument("-b", "--benchmark", action="append")
    d.add_argument("--force", action="store_true")
    r = sub.add_parser("run", help="predict and score")
    r.add_argument("-m", "--model", action="append", required=True, help="model name or fasttext:PATH (repeatable)")
    r.add_argument("-b", "--benchmark", action="append", help=f"benchmark (repeatable; default {' '.join(B.DEFAULT)})")
    r.add_argument("--views", nargs="+", default=["full"], choices=B.VIEWS)
    r.add_argument("--out", default="results")
    r.add_argument("--threads", type=int, default=1, help="threads for models that use them (fastText); default 1")
    r.add_argument("--device", default=None,
                   help="GPU for models that can use one (fastText softmax .bin): cuda, cuda:1, cuda:0,cuda:1 or cuda:all; "
                        "default CPU. Labels are the CPU's; speed files record the device")
    r.add_argument("--normalize", choices=["commonlid", "none"], default="commonlid",
                   help="input for every model: the CommonLID cleaner (lowercase, no punctuation/digits; default) or raw")
    a = p.parse_args(argv)
    if a.cmd == "list":
        print("models:")
        for name, m in sorted(M.REGISTRY.items()):
            print(f"  {name:18s} {m.description}")
        print("  fasttext:PATH      any local fastText model")
        print("benchmarks:")
        for name, b in B.BENCHMARKS.items():
            print(f"  {name:18s} {b.description}")
        return 0
    if a.cmd == "download":
        for name in a.benchmark or B.DEFAULT:
            b = B.get(name)
            log(f"downloading {name} ({b.source} @ {b.revision[:7]})")
            path = b.download(force=a.force)
            log(f"  {path} ({sum(1 for _ in open(path)):,} lines)")
        return 0
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
