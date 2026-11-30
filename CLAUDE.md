# lid-eval — notes for agents

Evaluation of language identifiers (see README.md for layout and protocols). Rules:
- Commit only as glot-builder <commonglot@gmail.com>, no AI attribution lines; `main` only; at most 50 files per commit.
- No tokens in files; gated benchmarks read HF_TOKEN or the `hf auth login` token.
- Every matching decision goes into `lideval/matches.json` with a reason; distinct languages are never merged.
- Headline numbers are over supported labels (cov); "all" is shown next to it. Official CommonLID numbers are always
  reported next to cleaned ones.
- Benchmark revisions are pinned; changing one is a separate, explained commit.
- Heavy CI only by hand (workflow_dispatch).
