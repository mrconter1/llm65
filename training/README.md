# training - a transformer that only executes

An experiment inside the experiment: instead of asking a generalist to be a
CPU, train the smallest possible model that *only* does this, and put its
score next to Claude's in the same harness.

## The two regimes

**A. Fixed ISA.** Train on canonical 6502 only; the instruction set ends up
in the weights. Baseline.

**B. Spec-conditioned.** The ISA table is part of the input and a fresh
opcode permutation is sampled per example, so memorising is impossible by
construction - the only way to reduce loss is to learn an interpreter that
looks the byte up and dispatches. This is llm65's memorisation experiment
turned into a training objective: a model that converges here provably reads
the manual. (Not yet implemented; regime A first.)

## Design

- **Position is address.** Memory is one token per byte with page and offset
  embeddings, so a dereference is positional rather than a content-similarity
  guess. That guess is exactly what we watched Opus get wrong.
- **Tied address embeddings.** The page/offset tables *are* the value table,
  so matching "pc holds 0x0642" to "the token at 0x0642" starts near-identity
  instead of being learned from scratch. Ablate with `--no-tie`.
- **No autoregression.** The step function is a function: an encoder plus 17
  classification heads, argmax out. Format failures are impossible; so is
  emitting two instructions.
- **No dataset.** The emulator is a perfect oracle at ~1300 examples/sec per
  core, so batches are fuzzed live: no epochs, no disk, no train-set
  memorisation. Mixture is 65% fuzz / 10% adversarial / 25% trace states.
  Programs in `programs/` are held out - they are the benchmark.

## Sizes

| tier | shape | params |
|---|---|---|
| 0 | 6L x d128 | 2.0M |
| 1 | 8L x d256 | 8.0M |
| 2 | 12L x d512 | 41.8M |

Depth is set by the longest dereference chain (`(zp),Y` needs ~5 hops), so
tier 0 should already be capable; go up only when a tier provably plateaus.

## Run it

```bash
python -m training.train --tier 0 --overfit 64      # pipeline sanity check
python -m training.train --tier 0 --steps 20000     # the real thing
python -m runner suite --backend local --checkpoint checkpoints/tier0.pt
```

`--overfit N` trains on N fixed examples: it must reach 1.000 train exact
match, or something is wrong with the encoding rather than the learning.

The metric is **exact match** - all 17 fields simultaneously right - which is
the same bar Claude is held to, so the numbers are directly comparable.
`metrics.jsonl` also records per-head accuracy, which localises failures the
way the per-instruction table does for the frontier models.
