# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track `opt-mistral`
- Model `mistralai/Mistral-Small-4-119B-2603`
- Optimization category `tokenization`
- Reference row `mistral-small-4-tokenization-cpu16`
- Team lead @RichardFeynmanEnthusiast
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Offline raw-text preparation splits documents among single-threaded Rust-tokenizer workers by text byte length.
Each worker filters rejected rows and writes token IDs and attention masks to Arrow. The parent memory-maps the
output in source order. A single local Parquet file loads directly into Arrow, and scratch maps skip persistent
cache key generation.

## Result

Reference measurements are pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The batched path covers offline raw text with an HF fast tokenizer and holds the tokenized split in RAM.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- @RichardFeynmanEnthusiast accepted the rules on 2026-12-04.
