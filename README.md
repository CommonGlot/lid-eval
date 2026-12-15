# lid-eval

Evaluate language identifiers on **UDHR-LID**, **CommonLID**, **FLORES+ devtest**, **SmolSent**, **BOUQuET**, **NTREX**, **Omnilingual** (ASR transcripts, dev + test) and **BibleNLP** (Bible verses, test), with
one label matching rule that understands macrolanguages, scripts and code systems (GlotLID's `fas_Arab` is correct
for FLORES `pes_Arab`; CLD2's `zh` for `cmn_Hans`).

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
| `lideval/rules.json` | every matching rule ISO does not give, with its reason: code fixes, same-language codes, script groups, models' training benchmarks, and per benchmark: relabels, codes also accepted, known problems |
| `lideval/benchmarks.py` | one class per benchmark: pinned Hugging Face revision, download to local JSONL, views |
| `lideval/models/` | `base.py` (the Model class) and one file per model family: `fasttext.py` (GlotLID v1–v4, v4 small, OpenLID-v2, NLLB-218, lid.176, any `.bin`), `cld2.py`, `cld3.py`, `langid.py`, `lingua.py`, `franc.py` |
| `lideval/score.py` | metrics |
| `lideval/cli.py` | `list`, `download`, `run` |

Adding a model: a file in `lideval/models/` with a `Model` subclass (`native_labels()`, `predict_batch()`) and a
`register(...)` call, imported in `models/__init__.py`. Adding a benchmark: a `Benchmark` subclass in
`benchmarks.py` with a pinned revision and `rows()`.

## Matching

One rule for every model and benchmark. Benchmark and model codes go through the same tables (ISO 639-1/-2/-3,
retired codes, `code_fixes`). A prediction is correct if it is:

- the gold language;
- a language listed with it in `same_language` (`fil`/`tgl`, dialects such as `wol`/`wof`, retired codes);
- the gold's macrolanguage (gold `cmn`, prediction `zho`);
- a member of the gold macrolanguage (gold `zho`, prediction `cmn`; gold `ara`, prediction `arb`);
- a code the benchmark also accepts (`benchmarks` in `rules.json`, e.g. SmolSent `kg` also accepts `ktu`).

Notes:

- Sibling members of a macrolanguage are not correct for each other (gold `arz`, prediction `arb`: wrong).
- Scripts count only when both sides have them; `Hani` covers `Hans`/`Hant`.
- `msa` is Malaysian Malay (`zsm`, `zlm`), not Indonesian (`macro_members`, with the evidence).
- Corpus merges of a model count only if the codes are one language (`same_language`); merges of different languages
  are listed in `separate` and count as wrong.
- Bosnian, Croatian, Montenegrin and Serbian are scored apart.
- Gold labels that project to the same model labels are one class. A model that has only `zho` scores `cmn`, `hak`
  and `nan` as one class.

## Scores

- **all**: every line; macro F1 over every gold class, unsupported ones count as 0 (CommonLID's headline).
- **cov**: only the lines whose gold class the model supports; macro over those classes.
- **coverage**: supported classes / benchmark labels (a model with only `zho` covers 1 of 3 for `cmn`, `hak`, `nan`).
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
  normalization time is recorded apart as `preprocessing_seconds`. `--device cuda:all` (or `cuda`, `cuda:0,cuda:1`) runs fastText softmax `.bin` models on GPUs, same labels as the CPU; it pays off on large sets (CommonLID: 4 L40S 383k lines/s vs 44 CPU threads 145k). `--threads N` for models that can use threads,
  default 1 so comparisons are fair. On UDHR-LID, one thread: GlotLID v4 small 139k lines/s, CLD2 143k, langid.py 24k.
- A model trained on a benchmark is shown as `--` there (`trained_on` in `rules.json`: pyFranc on UDHR, GlotLID on
  FLORES dev).

## Benchmarks

| Name | Source (pinned) | Notes |
|---|---|---|
| `udhr` | `cis-lmu/udhr-lid` @ 797b5d6 | built from UDHR+ with its corrected labels and texts (script in the dataset); a sentence that several translations share is one line with all their labels |
| `flores-devtest` | `openlanguagedata/flores_plus` @ 6a4c3d5 | a sentence that several translations share is one line with all their labels |
| `commonlid` | `commoncrawl/CommonLID` @ 1ab8feb | URLs removed, lines with no letters dropped, `lin`→`gkn` (the lines are Gokana), each text once with all its gold labels (correct if any matches) |
| `smolsent` | `google/smol` @ 43939e4 | every SmolSent target sentence; `kg` also accepts `ktu` (the text is Kituba); `ber` and `ber-Latn` (Kabyle in Tifinagh and Latin) accept any Berber language |
| `bouquet`, `bouquet-paragraph` | `facebook/bouquet` @ d94056e | test split; English added once per sentence; a sentence that several translations share is one line with all their labels (59 Bosnian and Croatian sentences are the same text); the enl lines (Enxet text) are also correct as enx, the pbs lines (Northern Pame text) as pmq |
| `ntrex` | GitHub `MicrosoftTranslator/NTREX` @ 468c6b6 | NTREX-128 and the two Swiss German files; regional variants scored as their language; a sentence that several translations share is one line with all their labels, text in 10 or more translations (untranslated source) dropped; the nso lines (Southern Sotho text) are also correct as sot |
| `omnilingual` | `facebook/omnilingual-asr-corpus` @ 8648ba8 | dev and test transcripts (text only), cut into sentences; a text under several labels is one line with all of them |
| `biblenlp` | `mteb/biblenlp-corpus-mmteb` @ 604b12c | test split, 828 varieties: the non-English side and the English verses once; 8 files with a wrong code or script relabeled (`mhl` is a copy of `mlh`); `heb` also accepts `hbo` |

Known problems of each benchmark are listed in `rules.json` (`benchmarks`), e.g. CommonLID's 1,721 texts
stored under several labels and its `crh` lines from Karakalpak and Tatar Wikipedia. Benchmark terms allow evaluation
only; files are cached in `~/.cache/lideval` (`LIDEVAL_HOME`).
