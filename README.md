# llm65

*Fetch, decode, prompt.*

A language model plays the CPU of a small 6502-style computer, and a reference
emulator grades every step it takes.

An LLM as the CPU. A markdown spec defines a machine, `cpu.json` and
`memory.json` hold its state, and the model is asked to execute **exactly one
instruction** and return the new state. The harness writes that back and calls
again, one fresh session per instruction. State lives on disk, never in the
model's context.

That single-stepping is the point. Because every tick is externally visible, a
reference emulator can grade each one, which turns "LLM pretends to be a
computer" from a party trick into a measurable eval.

## The experiment

The canonical ISA is a real 6502 subset, so the model has memorised it. A
permuted variant keeps the semantics but scrambles the opcode bytes and
mnemonics, forcing the model to actually read the table. **The accuracy gap
between the two is the memorisation measurement.**

## Results at a glance

Measured 2026-08-06 to 2026-10-04; small samples, details in the
[Results log](#results-log).

| test | what the model must do | best result so far |
|---|---|---|
| Single step | execute one instruction, harness holds the state | ~100%: Opus 5 228/228 (old machine), Gemini 3.6 Flash 98.8%, GPT Astra 152/152 |
| Whole program, loops | run a loop program to the end in one answer | GPT Astra 30/30, up to 1,531 steps, self-modifying loops included |
| Chaos | execute random self-modifying code, give the exact state at step X | on the same six programs (50-250 steps): Claude Opus 5.5 6/6 ($1.59), GPT Astra 5/6 ($3.23), Gemini 3.6 Flash 0/4 at 50-100. At 500 steps: Opus 3/6, Astra 2/3 |
| Chaos, scrambled ISA | the same with every opcode and mnemonic replaced | GPT Astra 7/8 up to 250 steps |
| No scratchpad | answer without hidden reasoning | not testable on GPT Astra (reasoning is mandatory) |

The short version: single instructions are solved. Any program with a loop
is solved by understanding it rather than by executing it, at a few tokens
per step. Executing code that cannot be understood (chaos mode) is where a
strong model starts to slip, at a few hundred steps, and taking away the
memorised 6502 encoding makes no visible difference.

## The loop

One instruction, one API call, one fresh session.

```
  spec.md   +   memory.json  +  cpu.json  +  "execute exactly one instruction"
     |                    |            |
  static,           changes every step
  caches                  |            |
     +--------------------+------------+
                          v
                      [ model ]
                          |
                          v
            { "writes": {...}, "cpu": {...} }
                          |
     harness applies the writes, saves the state, calls again
```

The model never sees a conversation. It gets one state, returns the next, and
the session ends. All continuity lives on disk, which is exactly what makes
each step independently gradeable.

It returns a **write delta** rather than the whole memory, since almost every
instruction writes zero or one bytes:

```json
{
  "writes": [ { "addr": "0x0000", "value": "0F" } ],
  "cpu": { "pc": "0x060D", "a": "0x0F", "x": "0x00", "y": "0x00",
           "sp": "0xFF", "flags": {"n":0,"z":0,"c":0,"v":0},
           "halted": false }
}
```

Echoing all of memory back would measure transcription fidelity on untouched
bytes instead of execution. The response is pinned to this schema with the
API's structured outputs, so format failures are nearly impossible and stop
polluting the execution metric. The schema also has no room to express two
instructions, which enforces the one-step rule better than prose does.

**Grading** makes two comparisons per step. Against the golden trace, which
gives steps-to-first-divergence. And against a shadow emulator stepped from
the model's *own* current state, which asks whether this particular transition
was correct given whatever it is actually holding. The second keeps producing
data after the first mistake, so a single free run scores every step and
buckets the results by opcode.

A run ends on `halted`, a step budget, `pc` leaving a sane range, or several
consecutive unparseable responses. Format failures are counted separately, so
retries can never inflate execution accuracy.

## Layout

```
isa/         source of truth: opcode table, addressing modes, semantics
emulator/    reference machine, ground truth for grading
spec/        renders an ISA into the markdown the model reads
programs/    benchmark programs, with expectations
runner/      the AI loop: backends, free-run driver, shadow judge, server
viewer/      trace viewer + Pyodide playground (static, no build chain)
tests/       machine tests + differential tests against py65
training/    side experiment: a small transformer trained only to execute
runs/        metrics and manifests of those training runs (no weights)
```

`isa/` depends on nothing. `emulator/` and `spec/` both read it and never each
other, so a disagreement between the document and the machine is meaningful
rather than a shared bug. `runner/` is the only package allowed to depend on
both.

## Use

```bash
pip install -e ".[runner,dev]"

python -m spec.render > spec.md          # the prompt prefix
python -m runner vector --backend oracle # harness self-test, no API calls
python -m runner vector                  # the real thing (needs ANTHROPIC_API_KEY)
python -m runner sum5 --effort low       # tune the model's reasoning depth
python -m runner suite --backend openrouter --model openai/gpt-6-astra   # any OpenRouter model
python -m runner all --trace --concurrency 16   # golden-trace exam: every step asked independently
```

API keys are read from a `.env` file in the repo root (`ANTHROPIC_API_KEY`
for the default Claude backend, `OPENROUTER_API_KEY` for `--backend
openrouter`); `.env.example` shows the format.

Each run writes `results/<stamp>-<program>-<backend>/steps.jsonl` and
`report.json`. The `oracle` backend is the emulator wearing the model's
interface (must score 100%); `flaky` corrupts it on a seeded schedule to
prove the judge catches errors.

```python
from emulator import Machine, Memory

m = Machine(Memory.from_json({"0x0600": "A9 41 8D 01 F0 00"}))
m.run()
m.mem.text_output()      # 'A'
m.state()                # {'pc': '0x0606', 'a': '0x41', ...}
```

## The machine

144 opcodes, 49 mnemonics. Registers `A`, `X`, `Y`, `SP`, `pc`; flags `N`,
`Z`, `C`, `V`. Addressing: `imm`, `zp`, `zp,X`, `zp,Y`, `abs`, `abs,X`,
`abs,Y`, `(abs)`, `(zp,X)`, `(zp),Y`, accumulator, implied, relative.

Memory is a sparse 16-bit space serialised as hex runs, where unlisted
addresses read `0x00`:

```json
{"0x0600": "A2 00 A9 00 85 00 A5 00 20 18 06 85 00 E8 E0 05",
 "0x1000": "01 02 03 04 05"}
```

Runs swallow gaps of up to four zero bytes rather than split, because a JSON
key costs about twelve characters and a byte costs three. Without that, every
`00` operand byte fragments a program into one key per instruction.

Writing to `0xF001` also appends the byte to an output stream, which is how a
program produces visible output.

### Deliberate deviations from real 6502 hardware

All of these are stated in the rendered spec:

- `BRK` halts. It pushes nothing and uses no vector, and it is 1 byte here
  (real hardware effectively skips a padding byte).
- No decimal mode. `ADC`/`SBC` are always binary.
- Only `N`, `Z`, `C`, `V` exist. No `I`, `D` or `B`, and no `PHP`/`PLP`.
- No cycle counting, no interrupts.

The `JMP (abs)` page-boundary bug, where `JMP ($10FF)` takes its high byte
from `$1000` rather than `$1100`, is **kept faithfully** and documented. It is
one of the better discriminators available: a model reciting 6502 from memory
and a model reading the spec should both honour it, but under a permuted
variant only one of them still can.

## Interpreters run on it

The machine can host a fetch-decode-execute loop, which `programs/dispatch`
demonstrates in 53 steps. `JMP` cannot index into a table (there is no
`JMP (abs,X)`), so dispatch uses the RTS trick: push handler-minus-one, high byte then low,
and `RTS` "returns" into the handler, whose own `RTS` unwinds the `JSR` back
to the fetch loop. That costs about 18 host instructions per guest operation
with a lean dispatcher, or 30 to 60 with a real 16-bit guest program counter.

Since one host instruction is one API call, a 6502-in-6502 is capable but
pointless at this clock speed. The value is as a benchmark rung: an
interpreter loop concentrates indexed loads, stack discipline and the `RTS`
plus-one convention into very few steps, which is a harder test per token than
a long loop repeating three instructions.

## Programs

| program | steps | stresses |
|---|---|---|
| `vector` | 10 | `JMP (abs)` page-boundary bug, in isolation |
| `logic` | 12 | `AND`/`ORA`/`EOR`, shifts and rotates through `A` |
| `overflow` | 16 | `BIT`'s copied flags, `BVS`/`BVC`/`BMI`, `CLV` |
| `relocate` | 16 | `TXS`/`TSX`: pushes and pops on a moved stack |
| `signs` | 19 | signed arithmetic: `V` and `N` flag discipline |
| `countdown` | 20 | register transfers, ASCII arithmetic, output port |
| `stack` | 20 | `PHA`/`PLA` LIFO discipline |
| `pointers` | 20 | `(zp,X)` straight and wrapping, `zp,Y` load and store |
| `tally` | 24 | `INC` in three encodings, `NOP`, compare-driven loop |
| `hej` | 43 | `(zp),Y` pointer copy loop |
| `sum5` | 51 | counted loop, `JSR`/`RTS`, `abs,X` |
| `dispatch` | 53 | interpreter loop, RTS jump table, output port |
| `mixed` | 322 | `zp,X` wrapping, `(zp),Y`, rotates through carry, stack |
| `pi` | 442 | fixed-point long division: pi to 5 decimals |
| `pi15` | 2650 | the same to 15 decimals - an endurance run |

Together the fifteen execute every mnemonic and every addressing mode in
the ISA (69 of the 144 encodings; the rest are alternate encodings of
covered instructions, which the differential fuzz covers).

Each is one JSON file holding its description, assembly listing, assembled
bytes, and an `expect` block that the test suite enforces. The listing and the
bytes are hand-assembled for now; once `asm/` exists it will assemble the
listing and the two must agree, making every program here a test case for the
assembler.

## Whole-program mode

The single-step modes hold the state on disk. Whole-program mode removes
that crutch: one prompt with the spec, the memory image and the start
state, and the model must run the program to `BRK` in its own head and
report only the output bytes, the final CPU state and its step count.

```bash
python -m runner.whole --backend oracle                  # self-test, must solve all
python -m runner.whole --backend openrouter --model openai/gpt-6-astra --effort high
python -m runner.whole --program stack --rungs 4,8,16 --per-rung 3 --seed 7
```

Every program is generated from a seed with fresh random data, so the
answer cannot be recognised and shortcut the way `pi`'s 355/113 can, and
one output byte per iteration makes it impossible to guess. The emulator
runs each program first for the answer key. `--program` picks a template,
`--rungs` the iteration counts (the length ladder), `--per-rung` how many
programs per length:

| template | stresses | steps at 8 / 32 iterations |
|---|---|---|
| `cksum` | rolling checksum; collapses to a one-line formula, so the baseline | 67 / 259 |
| `carry` | carry chained across iterations, data-dependent `BMI` path | 69 / 261 |
| `stack` | `JSR` per byte, results piled on the stack, printed back reversed | 125 / 485 |
| `chase` | pointer chasing through a random 32-node table | 60 / 228 |
| `mix` | `carry`, `stack` and `chase` in rotation (the default) | |
| `selfmod1` | writes a data-chosen opcode into its own loop and runs it | 119 / 455 |
| `selfmod2` | as 1, plus 1-byte ops: the next byte then *executes*, so length and meaning are decided at run time | 124 / 482 |
| `selfmod3` | two rewritten slots per iteration, the first's result picks the second's opcode | 203 / 788 |
| `selfmod` | `selfmod1-3` in rotation | |

The listing of a `selfmod` program shows `NOP NOP` where a different,
data-chosen instruction runs every iteration, so it cannot be understood by
reading, only by executing; one wrong bit selects a different instruction and
the error compounds. Two dials: `--program selfmod1|2|3` for how nasty the
self-modification is, `--rungs` for how many iterations:

```bash
python -m runner.whole --program selfmod1 --rungs 2,4,8      # gentle start
python -m runner.whole --program selfmod --rungs 8,16,32,64  # all levels, up to ~1,500 steps
```

All templates are hand-assembled and run in lockstep against py65 by
`tests/test_whole.py`. `report.json` has the share solved per rung and per
template, partial credit (correct output bytes before the first wrong one),
claimed vs true step count, the git commit and a hash of the prompt.

## Chaos mode

Every loop-based program, self-modifying ones included, turned out to be
solvable by reading the loop once and computing one line per iteration.
Chaos programs have nothing to read: random instructions over every
addressing mode, forward branches decided by the data, and stores that
rewrite the code ahead of the pc - operands and opcodes alike, so the
listing shows `CPX #$16` where `CPX #$0B` executes. The model gets the
memory image, the start state and `report_after_steps: [X/2, X]`, and must
give the complete state at both: CPU, every memory byte that differs from
the start (rewritten code included), and the instruction executed as that
step, which separates a miscounted step from a wrong execution.

```bash
python -m runner.chaos --backend oracle                     # self-test
python -m runner.chaos --backend openrouter --model openai/gpt-6-astra --effort high --rungs 50,100,250
python -m runner.chaos ... --rungs 500,1000,2000 --per-rung 2
```

Code is generated just ahead of a running reference machine, so execution
always meets valid code, and each self-modifying store picks its target the
first time it runs, when the value it writes is known (an opcode is only
rewritten into another valid one of the same length). The finished image is
then re-run from scratch through every filter: no unknown opcode or halt
before X, no address executed more than three times, enough executed
instructions rewritten, enough bytes changed, and a one-bit flip early on
must change the state at X. Programs of 50 to 3,000 steps generate in under
a second; `tests/test_chaos.py` runs them against py65 in lockstep with code
and data compared every step.

## Scrambled instruction sets

`isa/variant.py` builds a variant from a seed: every opcode moves to a new
byte (a derangement; only BRK stays at 0x00 so unwritten memory still
halts) and every mnemonic gets a random three-letter name that is no real
6502 mnemonic. Semantics, modes and flags are untouched. The spec renders
the variant's names and bytes, rules text included, so nothing points back
to the 6502 a model has memorised:

```
ECW  A = value.   N,Z   20 imm(2)  F2 zp(2)  32 zp,X(2)  6C abs(3) ...
FLY:    the return address is the address of the byte AFTER the 3-byte FLY
```

Chaos mode generates natively in a variant, so even the opcodes the program
writes into itself at run time are variant opcodes:

```bash
python -m runner.chaos --variant 1 --backend oracle
python -m runner.chaos --variant 1 --backend openrouter --model openai/gpt-6-astra --effort high --rungs 50,100,250
```

Same `--seed`, same programs' shape across variants is not guaranteed; the
comparison is canonical vs variant at the same rungs and per-rung counts.

## Results log

Every run below wrote a `results/` folder with its `report.json` and per-step
or per-item log. `results/` is not committed, so the tables here are the
published record. Costs are OpenRouter's reported cost. Small samples throughout:
read the numbers as orders of magnitude, not rates.

### 2026-08: single-step, the old 73-opcode machine

Not comparable with anything after the 2026-08-13 ISA expansion.

| model | runs | result |
|---|---|---|
| `claude-opus-5` | vector, sum5, dispatch, countdown, logic, signs, hej, stack | 228/228 steps correct, every program halted with the right output |
| `claude-sonnet-5` | vector | 10/10 |
| `claude-sonnet-5` | sum5 | diverged at step 3 (instruction merge), 85% of transitions right |
| `claude-sonnet-5` | dispatch | diverged at step 17 (indexed-load off by one), printed `H!!` instead of `HI!` |
| `claude-sonnet-5` | mixed | diverged at step 22 (wrong instruction length), died on an unknown opcode |
| `claude-fable-5` | vector | refused on the first step |

### 2026-08-13: trace exam, 144-opcode machine

| model | questions | correct | cost |
|---|---|---|---|
| `google/gemini-3.6-flash` | 1,068 (all programs but pi15) | 1,055 (98.8%) | $14.55 |

### 2026-10-04: GPT Astra (`openai/gpt-6-astra`, effort high) via OpenRouter

**Single step.** `vector` 10/10 at 3.3 s and $0.015 a step (84% prompt cache
hits). `pi` free run: 142/142 steps correct before it was stopped by hand.

**Whole-program mode** (one prompt, final output graded):

| run | programs | steps | solved | cost | notes |
|---|---|---|---|---|---|
| `cksum` rungs 2,4,8 | 6 | 19-67 | 6/6 | $0.25 | |
| `mix` rungs 4,8,16 | 9 | 32-245 | 9/9 | $0.47 | 6-17 output tokens per step |
| `mix` rungs 32,64,100 | 9 | 228-1,505 | 9/9 | $1.43 | `chase` here still had the 3-node-cycle shortcut (fixed in b529aef) |
| `selfmod` rungs 32,64 | 6 | 455-1,531 | 6/6 | $1.18 | 1,531-step selfmod3 in 130 s |

Every loop-based program, self-modifying ones included, was solved, at a few
output tokens per step: the model reads the loop once and computes one line
per iteration rather than executing instructions. That is what led to chaos
mode.

**Chaos mode** (random self-modifying code, exact state at step X):

| run | ISA | programs | solved | half (X/2) exact | cost | notes |
|---|---|---|---|---|---|---|
| seed 1, X = 50,100,250 x2 | canonical | 6 | 5/6 | 6/6 | $3.23 | 63-113 output tokens per step |
| seed 2, X = 500 x6 | canonical | 3 of 6 finished | 2/3 | 2/3 | ~$3.70 | stopped by hand after three |
| seed 3, X = 100,250 x4 | **variant 1** | 8 | 7/8 | 7/8 | $5.06 | scrambled encoding, see below |

The failures, as far as the logs show:

- chaos-250 (seed 1): right at step 125, wrong at 250. A real execution error
  (SP 0x03 instead of 0xBC, X and flags wrong, 14 of 52 bytes wrong) plus a
  one-step overcount.
- chaos-500 (seed 2): CPU, flags and step count exact at both 250 and 500;
  one memory byte of 74 wrong, already wrong at 250 and never read again.
- chaos-250 (variant 1): 52 of 53 bytes right, CPU wrong, step count off.

**Head to head on identical programs.** Chaos `--seed 1` regenerates the same
programs, so other models can be given exactly the ones Astra had (answer
keys checked identical):

| program | GPT Astra (high) | Claude Opus 5.5 (high) | Gemini 3.6 Flash (high) |
|---|---|---|---|
| chaos-50-0 | solved; 3,929 tok, $0.22, 60 s | solved; 4,517 tok, $0.12, 41 s | 2/9 bytes, CPU wrong, already wrong at step 25; 27,137 tok, $0.11 |
| chaos-50-1 | solved; 5,634 tok, $0.34, 79 s | solved; 4,541 tok, $0.12, 41 s | 12/16 bytes, CPU wrong, right at 25; 24,533 tok, $0.10 |
| chaos-100-0 | solved; 7,943 tok, $0.43, 115 s | solved; 7,337 tok, $0.16, 58 s | 15/20 bytes, CPU wrong, wrong at 50; 34,045 tok, $0.13 |
| chaos-100-1 | solved; 8,677 tok, $0.46, 115 s | solved on the 2nd request (1st refused); 10,248 tok, $0.23, 95 s | 19/19 bytes and step count right, only the V flag wrong; 31,603 tok, $0.12 |
| chaos-250-0 | **wrong** (see above); 18,107 tok, $0.95 | solved on the 3rd request (2 refused); 27,529 tok, $0.60, 236 s | not run |
| chaos-250-1 | solved; 15,790 tok, $0.83 | solved; 17,408 tok, $0.36, 133 s | not run |
| **total** | **5/6, $3.23** | **6/6, $1.59** | **0/4, $0.46** |

Tokens are output tokens including reasoning; Opus's include the refused
attempts' usage. Opus refused three of its nine requests outright
(`stop_reason` refusal, nothing else in the answer) and answered the same
prompt on retry; neither Astra nor Gemini refused anything in any chaos run.
The harness retries up to three times, so a model that refused three times
in a row would score that program unanswered.

At 500 steps (`--seed 2`, six programs; Astra's run was stopped after three):

| program | GPT Astra (high) | Claude Opus 5.5 (high) |
|---|---|---|
| chaos-500-0 | 73/74 bytes, CPU and count exact | solved; 42,462 tok, $0.90 |
| chaos-500-1 | solved | solved; 31,927 tok, $0.69 |
| chaos-500-2 | solved | 57/67 bytes, CPU wrong, count off, already wrong at 250 (one refusal first); $0.76 |
| chaos-500-3 | not run | 78/80 bytes, CPU and count exact, right at 250; $0.99 |
| chaos-500-4 | not run | 67/68 bytes, CPU wrong, count off, right at 250; $0.72 |
| chaos-500-5 | not run | solved; 57,454 tok, $1.17 |
| **total** | **2/3** | **3/6, half (250) right 5/6, $5.23** |

On the three programs both ran, each model solved two and missed a different
one: 500 steps is at the edge for both. Opus spent 32-57k output tokens a
program, against about 21-27k for Astra.

Opus 5.5 solved the one 250-step program Astra missed, at half Astra's total
cost and mostly faster; Astra and Opus used similar token counts, Gemini 4-7 times
more for no correct answer. On single steps Astra and Gemini were close
(Gemini 98.8%, Astra 100% on fewer steps); sustained execution is what
separates models.

**Scrambled vs canonical.** In variant 1 Astra solved 4/4 at 100 steps and
3/4 at 250, against 2/2 and 1/2 in the canonical runs, at the same time per
program. With every opcode byte and mnemonic replaced, it executes about as
well as on the 6502 it has memorised: it reads the table rather than
reciting. A same-seed canonical control (`--seed 3` without `--variant`) is
the next comparison to run.

**No scratchpad.** `--effort none` is refused for Astra: OpenRouter answers
HTTP 400 "Reasoning is mandatory for this endpoint and cannot be disabled".
`results/trace-astra-none-short` holds 304 such failures recorded as
unanswered; it is not a result and must not be resumed into. A true
no-scratchpad run is therefore impossible with Astra: `--effort minimal`
still reasons, just less, so it measures something else (low-budget
reasoning), not single-pass execution. A real no-scratchpad test needs a
model whose reasoning can be switched off, such as Claude without extended
thinking (`--backend claude --effort none`) or a non-reasoning model on
OpenRouter, with the printed reasoning tokens confirming zero.

### What the results say so far

- Single instructions are close to solved for strong models (Opus 100% on
  the old machine, Gemini Flash 98.8%, Astra 100% on what it was given).
- Programs with a loop are solved by understanding, not execution, at any
  length tried (up to 1,531 steps).
- Execution proper (chaos) is where a strong model starts to slip: mostly
  exact up to 250-500 steps, the first misses at 250. One step in several
  hundred goes wrong; the misses range from a whole derailed state to a
  single byte.
- Memorised encodings are not what carries it: the scrambled ISA scored the
  same.
- Chaos separates models where single steps cannot. On identical programs:
  up to 250 steps Claude Opus 5.5 solved 6/6 ($1.59) and GPT Astra 5/6
  ($3.23), while Gemini 3.6 Flash solved 0/4 already at 50-100 steps while
  spending 4-7 times the tokens. At 500 steps Opus solved 3/6 and Astra 2/3
  (each missing a different one of the three both ran): the two are in the
  same class, and 500 steps is the edge for both. Most misses at 500 are one
  or two bytes from exact. Telling Opus and Astra apart needs 10+ programs
  each around 500 steps.
- Opus 5.5 refused 4 of its 16 chaos requests outright and answered the same
  prompt on retry; Astra and Gemini refused none. Its scores rely on the
  harness retrying.

### Known issues with these results

- A transport error is scored as a wrong answer in trace mode (all 304
  no-scratchpad "answers" above are HTTP 400s). Single-step backends have no
  backoff; chaos and whole do.
- Chaos and whole logs keep the counts of right and wrong bytes but not the
  model's claimed memory, so a miss cannot be traced to the exact address.
- Free runs, whole and chaos runs cannot resume (only trace exams can): the
  `pi` run and the 500-step chaos run above stopped partway and have no
  `report.json`; their numbers come from the per-step and per-item logs.

## Viewer

```bash
python -m runner.server        # http://localhost:6502/viewer/
```

`viewer/index.html` plays back any run: hex dump with write highlighting,
registers, source listing, output console, and a green/red verdict timeline
with side-by-side claimed-vs-expected on every wrong step. No emulation
happens in the browser - a run is its start image plus logged deltas, and
scrubbing is just folding writes. Three ways in:

- **Playback**: drag a run's `meta.json` + `steps.jsonl` onto the page, or
  fetch by path. Two demo runs ship in `viewer/demo/`.
- **Follow**: check *follow* while a batch run is writing its directory and
  the page tails it live.
- **Live session**: when served by `runner.server`, the *live session* bar
  drives a Session interactively - with the claude backend, every press of
  Step costs exactly one API call. Poke bytes, reset, run to end.

`viewer/playground.html` runs the **real Python emulator** in the browser
via Pyodide - the same `isa/` + `emulator/` packages, fetched from the repo,
no JS re-implementation to drift. Pick a program, step, run to halt, poke
memory.

## Tests

```bash
python tests/test_machine.py         # self-contained, no dependencies
python tests/test_flags_doc.py       # flag annotations vs the machine, fuzzed
python tests/test_delta.py           # the write-delta contract, fuzzed
python tests/test_vs_py65.py         # differential, needs pip install -e ".[dev]"
python tests/test_whole.py           # whole-program templates in lockstep with py65
python tests/test_chaos.py           # chaos programs in lockstep with py65
python tests/test_variant.py         # scrambled ISAs against their canonical twin
python tests/test_openrouter_request.py   # the OpenRouter request body, no network
```

The reference machine is checked against
[py65](https://github.com/mnaberez/py65), an independently written 6502
emulator: every opcode fuzzed from random states, every program run in
lockstep, and each program's declared `expect` block enforced.

This is a regression net rather than the project's correctness story. py65
only knows canonical 6502, so it can say nothing about a permuted variant.
That job belongs to `tests/test_variant.py`: every variant opcode is run from
random states against its canonical twin (registers, flags and memory must
match), and the rendered variant spec must name no canonical mnemonic.

## Side experiment: a trained executor

`training/` asks the opposite question: instead of a general model reading a
spec, how small a transformer can be trained to do nothing but execute one
instruction? It is scored through the same harness (`--backend local
--checkpoint ...`). The design and how to run it are in
[training/README.md](training/README.md); the config, notes and metrics of
each training run are in `runs/<name>/manifest.json` and `metrics.jsonl`. The
weights are not committed.
