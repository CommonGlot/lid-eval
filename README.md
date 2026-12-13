# lid-eval

Evaluate language identifiers on **UDHR-LID**, **CommonLID**, **FLORES+ devtest**, **SmolSent**, **BOUQuET**, **NTREX** and **Omnilingual** (ASR transcripts, dev + test), with
label matching that understands macrolanguages, scripts and code systems (GlotLID's `fas_Arab` is correct for
FLORES `pes_Arab`; CLD2's `zh` for `cmn_Hans`), and the official CommonLID rule next to it for comparability.

```bash
pip install "lid-eval[all] @ git+https://github.com/CommonGlot/lid-eval.git"
hf auth login                                     # CommonLID, FLORES+ and BOUQuET are gated: accept their terms first
lid-eval list
lid-eval run -m glotlid-v4 -m cld2 -m langid -b udhr -b commonlid --views full chars20
lid-eval run -m fasttext:runs/v5/model.bin -b flores-devtest        # any local fastText model, e.g. from lid-train
```

## Layout

| File | What |
|---|---|
| `lideval/labels.py` | parse any code into ISO 639-3 + script; macrolanguage tables (SIL, `lideval/data`); the Matcher |
| `lideval/matches.json` | every matching decision ISO does not make, with its reason: code fixes, groups (fil/tgl, corpus merges), script groups, models' training benchmarks, benchmark relabels and known problems |
| `lideval/benchmarks.py` | one class per benchmark: pinned Hugging Face revision, download to local JSONL, views |
| `lideval/models/` | `base.py` (the Model class) and one file per model family: `fasttext.py` (GlotLID v1–v4, v4 small, OpenLID-v2, NLLB-218, lid.176, any `.bin`), `cld2.py`, `cld3.py`, `langid.py`, `lingua.py`, `franc.py` |
| `lideval/score.py` | metrics |
| `lideval/cli.py` | `list`, `download`, `run` |

Adding a model: a file in `lideval/models/` with a `Model` subclass (`native_labels()`, `predict_batch()`) and a
`register(...)` call, imported in `models/__init__.py`. Adding a benchmark: a `Benchmark` subclass in
`benchmarks.py` with a pinned revision and `rows()`.

## Protocols

- **matched** (ours): for each model, every gold label is projected into the model's labels: the label itself; else
  its macrolanguage (gold `pes`, model `fas`); else the members the model has (gold `ara`: `arb`, `ary`, …); else a
  group in `matches.json`. Scripts count only when both sides have them; `Hani` covers `Hans`/`Hant`. A gold label
  with no projection is unsupported.
  - The model's granularity decides the classes: gold labels that project to the same model labels are one class and
    one language. A model with `fas_Arab` scores `pes` and `prs` as one class; GlotLID's `cmn_Hani` makes `cmn_Hans`
    and `cmn_Hant` one class.
  - A gold macro that the model splits stays one class, correct for any member (SmolSent `orm`: `gaz` or `hae`).
  - A benchmark with a macro and its members (CommonLID `ara`, `arb`): a correct answer is a prediction of its own
    class only, so an `ara` line answered `arb` is correct and no false positive of `arb`.
  - `msa` is Malaysian Malay (`zsm`, `zlm`), not Indonesian: every source with `msa` also has `ind` as its own label
    (`macro_members` in `matches.json`, with the evidence).
- **official**: CommonLID's rule, exact ISO 639-3 equality without scripts (but Danish is kept: CommonLID's code table
  turns `dan` into "undetermined").
- **group**: matched, after mapping each family in `matches.json` (`families`) to one code, in the gold labels, the
  model's labels and its predictions. Now one family: Bosnian, Croatian, Montenegrin, Serbian and `hbs` → `hbs`.
  Many single sentences of these standards cannot be told apart (on FLORES+ devtest 90% of the Bosnian lines carry no
  marker that rules out Croatian; native speakers disagree too, Miletić & Miletić 2024), so the strict per-language
  scores are read next to the group score.

## Scores

- **all**: every line; macro F1 over every gold class, unsupported ones count as 0 (CommonLID's headline).
- **cov**: only the lines whose gold class the model supports; macro over those classes.
- **cov (CommonLID)**: every line, macro over the supported classes only: CommonLID's leaderboard "cov", in which
  text of unsupported languages still counts as false positives of the supported ones.
- **shared**: only the lines whose gold class every compared model supports (printed when several models run).
- Also per-class precision, recall, F1 and FPR, accuracy, and ECE (15 bins) overall and by input length.
- Views: `full`, `words5`, `chars20` (random spans seeded by the text, the same for every model).
- Input: every model gets the same text. `--normalize commonlid` (default) applies the CommonLID / OpenLID-v2
  cleaner (one line, lowercase, no punctuation or digits) for all models, as CommonLID does for nearly all of them;
  `--normalize none` gives all models the raw text.
- Speed: each prediction run writes `.speed.json` with the lines per second of the model's prediction alone: loading
  (a one-time cost) and input normalization (the CommonLID cleaner some models get) are not part of it; the
  normalization time is recorded apart as `preprocessing_seconds`. `--threads N` for models that can use threads,
  default 1 so comparisons are fair. On UDHR-LID, one thread: GlotLID v4 small 139k lines/s, CLD2 143k, langid.py 24k.
- A model trained on a benchmark is shown as `--` there (`trained_on` in `matches.json`: pyFranc on UDHR, GlotLID on
  FLORES dev).

## Benchmarks

| Name | Source (pinned) | Notes |
|---|---|---|
| `udhr` | `cis-lmu/udhr-lid` @ 797b5d6 | built from UDHR+ with its corrected labels and texts (script in the dataset); a sentence that several translations share is one line with all their labels |
| `flores-devtest` | `openlanguagedata/flores_plus` @ 6a4c3d5 | a sentence that several translations share is one line with all their labels |
| `commonlid` | `commoncrawl/CommonLID` @ 1ab8feb | URLs removed, lines with no letters dropped, `lin`→`gkn` (the lines are Gokana), each text once with all its gold labels (correct if any matches) |
| `smolsent` | `google/smol` @ 43939e4 | every SmolSent target sentence; `kon`→`ktu` (Kituba); `ber` and `ber-Latn` (Kabyle in Tifinagh and Latin) accept any Berber language |
| `bouquet`, `bouquet-paragraph` | `facebook/bouquet` @ d94056e | test split; English added once per sentence; a sentence that several translations share is one line with all their labels (59 Bosnian and Croatian sentences are the same text); the enl lines (Enxet text) are also correct as enx, the pbs lines (Northern Pame text) as pmq |
| `ntrex` | GitHub `MicrosoftTranslator/NTREX` @ 468c6b6 | NTREX-128 and the two Swiss German files; regional variants scored as their language; a sentence that several translations share is one line with all their labels, text in 10 or more translations (untranslated source) dropped; the nso lines (Southern Sotho text) are also correct as sot |

Known problems of each benchmark are listed in `matches.json` (`benchmark_notes`), e.g. CommonLID's 1,721 texts
stored under several labels and its `crh` lines from Karakalpak and Tatar Wikipedia. Benchmark terms allow evaluation
only; files are cached in `~/.cache/lideval` (`LIDEVAL_HOME`).
