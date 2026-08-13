"""Arm C: an ordinary GPT executing the 6502.

The encoder arms (A/B, tier0/1) are the wrong shape for comparing against
Claude - they are bidirectional, non-autoregressive, with structured address
embeddings. This is the honest comparison: a plain decoder-only causal
transformer that reads the machine state as a flat byte stream and *generates*
the delta one token at a time, exactly the shape Sonnet and Opus are.

Everything favourable the encoder got is removed:
  - causal mask (a token sees only what precedes it), not bidirectional
  - autoregressive generation of the answer, not 17 parallel argmax heads
  - flat token stream with position-only encoding, no page/offset embeddings

Input sequence:
    [11 register tokens] [pageid, 256 bytes] x5 [SEP] [17 output tokens]
Output (generated): pc_hi pc_lo a x y sp n z c v halted then two write
triples (hi, lo, val) with a NO_WRITE sentinel. Same 17 fields as the
encoder, so exact-match is directly comparable across all arms and Claude.

    python -m training.gpt --steps 50000 --compile --name gptC-8M
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from emulator import Machine
from isa import (ABSX, ABSY, CANONICAL, IMM, IND, INDX, INDY, REL, ZPX, ZPY,
                 effective_address)
from . import runs
from .encode import MAX_WRITES, PAGE_SIZE, pages_of
from . import gendata
from .gendata import one_pair, trace_pair

# -- vocabulary + layout ----------------------------------------------------

PAD = 256
SEP = 257
NO_WR = 258          # sentinel token for an absent write field
NONE = 259           # sentinel for a scratch slot this instruction does not use
VOCAB = 260

N_REGS = 11
N_PAGES = 5
OUT_LEN = 11 + 3 * MAX_WRITES        # 17 output tokens
#: Write each memory byte as (offset, value) instead of value alone.
#:
#: Without this, a byte's address is only its *position* in the sequence, so
#: to read mem[$37] the model must learn a 256-way correspondence between the
#: operand value $37 and a position - and measurably it never does (gptD:
#: LDA zp 0.00, LDA abs 0.016 away from the one address it memorised). With
#: the offset present as a token, the operand and the slot that holds its
#: byte share an embedding, so the lookup is content matching, which is what
#: attention is for. Claude gets this for free: its prompt shows addresses as
#: text next to values, so our position-only format was the odd one out.
#: With FULL_ADDR the label is (page, offset); with offset alone the bytes at
#: $0037, $0137 and $0637 are indistinguishable, and gptG measurably read the
#: right offset from the wrong page in 57% of its fetch failures.
ADDR_TOKENS = False
FULL_ADDR = False

#: Make the model write its working before the answer.
#:
#: Reading mem[operand] is a *two-hop* retrieval: fetch the operand byte at
#: pc+1, then use that byte's value to find another byte. Measured on gptF,
#: one hop is easy (LDA imm 0.97) and two hops never happen at all (LDA zp,
#: abs, abs,X, (zp),Y all 0.00). Emitting the fetched bytes and the resolved
#: address first turns the second hop into a fresh one-hop lookup from a
#: token the model has already written - the same reason chain-of-thought
#: rescues multi-hop questions. The emulator knows every intermediate, so
#: this is ordinary supervision, no RL needed, and the graded bar is
#: unchanged: exact match is still scored on the final 17 fields alone.
#: The trace spells out one hop per slot, in an order where every token is
#: derivable from the state plus the tokens already emitted - so the model
#: never has to chain two dependent lookups inside a single forward pass.
#: Unused slots carry NONE. Thirteen slots cover the worst instruction in the
#: ISA, LDA (zp),Y: opcode, operand, the two pointer bytes, the assembled
#: base, the index, the effective address, the byte read, then the ALU.
SCRATCH = False
SCRATCH_LEN = 13
SCRATCH_NAMES = ["opcode", "op_b1", "op_b2", "ptr_lo", "ptr_hi",
                 "base_hi", "base_lo", "index", "ea_hi", "ea_lo",
                 "fetched", "alu", "carry"]


def _slot_tokens() -> int:
    if not ADDR_TOKENS:
        return 1
    return 3 if FULL_ADDR else 2


def out_total() -> int:
    return (SCRATCH_LEN if SCRATCH else 0) + OUT_LEN


def configure(pages: int = 5, addr_tokens: bool = False,
              scratch: bool = False, full_addr: bool = False) -> None:
    """Set the memory window and encoding, recomputing the sequence layout."""
    global N_PAGES, ADDR_TOKENS, SCRATCH, FULL_ADDR, STATE_LEN, SEQ_LEN
    N_PAGES, ADDR_TOKENS, SCRATCH = pages, addr_tokens, scratch
    FULL_ADDR = full_addr
    STATE_LEN = N_REGS + N_PAGES * (1 + PAGE_SIZE * _slot_tokens()) + 1
    SEQ_LEN = STATE_LEN + out_total()


# regs + per-page (id + bytes) + SEP
STATE_LEN = N_REGS + N_PAGES * (1 + PAGE_SIZE) + 1
SEQ_LEN = STATE_LEN + OUT_LEN


def flat_state(machine: Machine) -> list[int]:
    """The machine state as a flat token list, ending in SEP."""
    pages = pages_of(machine)[:N_PAGES]
    toks = [machine.pc >> 8, machine.pc & 0xFF, machine.a, machine.x,
            machine.y, machine.sp, machine.n, machine.z, machine.c,
            machine.v, int(machine.halted)]
    for page in pages:
        if page < 0:
            toks.append(PAD)
            toks.extend([PAD] * PAGE_SIZE * _slot_tokens())
        else:
            toks.append(page)                       # page-id token
            base = page << 8
            for offset in range(PAGE_SIZE):
                if ADDR_TOKENS:
                    if FULL_ADDR:
                        toks.append(page)      # so ea_hi has something to match
                    toks.append(offset)
                toks.append(machine.mem.read(base + offset))
    toks.append(SEP)
    return toks


def flat_scratch(before: Machine) -> list[int]:
    """The instruction's working, one hop per slot.

    Mirrors what the emulator does while executing the step, in the order it
    does it, so every slot follows from the state plus the earlier slots:
    fetch the opcode, fetch its operand bytes, dereference a pointer if the
    mode has one, assemble the base, apply the index, read the byte at the
    resulting address, then the ALU result and its carry. Ground truth, not a
    hint - and it is trained but never graded.
    """
    slots = [NONE] * SCRATCH_LEN
    opcode = before.mem.read(before.pc)
    slots[0] = opcode
    mnemonic, mode = CANONICAL.table[opcode]
    count = mode.operand_bytes
    if count >= 1:
        slots[1] = before.mem.read(before.pc + 1)
    if count >= 2:
        slots[2] = before.mem.read(before.pc + 2)
    if count == 0 or mode is IMM or mode is REL:
        return slots

    operand = slots[1] if count == 1 else slots[1] | (slots[2] << 8)

    # the pointer hop, for the modes that have one
    if mode is INDY:
        slots[3] = before.mem.read(operand)
        slots[4] = before.mem.read((operand + 1) & 0xFF)
        base = (slots[4] << 8) | slots[3]
    elif mode is INDX:
        # X is applied before the hop, so the reads already include it
        pointer = (operand + before.x) & 0xFF
        slots[3] = before.mem.read(pointer)
        slots[4] = before.mem.read((pointer + 1) & 0xFF)
        base = (slots[4] << 8) | slots[3]
    elif mode is IND:
        slots[3] = before.mem.read(operand)
        slots[4] = before.mem.read((operand & 0xFF00) | ((operand + 1) & 0xFF))
        base = (slots[4] << 8) | slots[3]
    else:
        base = operand
    slots[5], slots[6] = base >> 8, base & 0xFF

    if mode in (ZPX, ABSX, INDX):
        slots[7] = before.x
    elif mode in (ZPY, ABSY, INDY):
        slots[7] = before.y

    try:
        address = effective_address(mode, operand, before) & 0xFFFF
    except Exception:
        return slots
    slots[8], slots[9] = address >> 8, address & 0xFF
    if mode is not IND:                       # JMP (abs) reads no data byte
        slots[10] = before.mem.read(address)

    # the ALU step, where the instruction computes on that byte
    value = slots[10]
    if value != NONE and mnemonic in ("ADC", "SBC"):
        carry = before.c if mnemonic == "ADC" else 1 - before.c
        total = (before.a + value + carry if mnemonic == "ADC"
                 else before.a - value - carry)
        slots[11], slots[12] = total & 0xFF, int(not 0 <= total <= 0xFF)
    elif value != NONE and mnemonic in ("AND", "ORA", "EOR"):
        slots[11] = {"AND": before.a & value, "ORA": before.a | value,
                     "EOR": before.a ^ value}[mnemonic]
    return slots


def flat_target(before: Machine, after: Machine) -> list[int]:
    """The 17 output tokens for one step."""
    out = [after.pc >> 8, after.pc & 0xFF, after.a, after.x, after.y,
           after.sp, after.n, after.z, after.c, after.v, int(after.halted)]
    old, new = before.mem.items(), after.mem.items()
    writes = sorted((a, v) for a, v in new.items() if old.get(a, 0) != v)
    for slot in range(MAX_WRITES):
        if slot < len(writes):
            addr, value = writes[slot]
            out += [addr >> 8, addr & 0xFF, value]
        else:
            out += [NO_WR, NO_WR, NO_WR]
    return out


def batch(size: int, rng: random.Random, mixture=(0.65, 0.10, 0.25)):
    """A GPT batch: (tokens [B,SEQ], target [B,OUT_LEN])."""
    fuzz_p, adv_p, _ = mixture
    tokens = np.full((size, SEQ_LEN), PAD, dtype=np.int16)
    targets = np.empty((size, out_total()), dtype=np.int16)
    for i in range(size):
        roll = rng.random()
        kind = ("fuzz" if roll < fuzz_p
                else "adversarial" if roll < fuzz_p + adv_p else "trace")
        pair = trace_pair(rng) if kind == "trace" else None
        before, after = pair if pair is not None else one_pair(
            rng, "fuzz" if kind == "trace" else kind)
        state = flat_state(before)
        target = ((flat_scratch(before) if SCRATCH else [])
                  + flat_target(before, after))
        tokens[i, :len(state)] = state
        tokens[i, STATE_LEN:STATE_LEN + len(target)] = target  # teacher forcing
        targets[i] = target
    return tokens, targets


# -- model ------------------------------------------------------------------

class CausalBlock(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()
        self.heads, self.d_head = heads, d_model // heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        b, t, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, t, 3, self.heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(b, t, -1))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, layers=8, d_model=256, heads=8):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d_model)
        self.pos = nn.Embedding(SEQ_LEN, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, heads)
                                     for _ in range(layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, VOCAB, bias=False)
        self.apply(self._init)
        # GPT-2 residual scaling: without it the residual stream grows with
        # depth and deep stacks train badly, which would confound a
        # depth-vs-width comparison with an init problem
        for block in self.blocks:
            for weight in (block.proj.weight, block.mlp[2].weight):
                nn.init.normal_(weight, std=0.02 / (2 * layers) ** 0.5)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tok(tokens) + self.pos(positions)[None]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def loss(self, tokens, target):
        """Teacher-forced next-token loss on the 17 output positions.

        The token that must predict output[k] sits at index STATE_LEN-1+k
        (SEP predicts output[0], output[0] predicts output[1], ...).
        """
        logits = self(tokens)
        total = out_total()
        start = STATE_LEN - 1
        pred = logits[:, start:start + total]            # B, total, VOCAB
        flat = pred.reshape(-1, VOCAB)
        loss = F.cross_entropy(flat, target.reshape(-1).long())
        hits = pred.argmax(-1) == target
        # the scratch is trained but never graded: exact match is the final
        # 17 fields, the same bar Claude is held to
        answer = hits[:, total - OUT_LEN:]
        exact = answer.all(dim=1).float().mean()
        return loss, exact, hits.float().mean(dim=0)

    @torch.no_grad()
    def generate(self, tokens):
        """Greedy autoregressive decode of the 17 output tokens."""
        total = out_total()
        seq = tokens.clone()
        for k in range(total):
            logits = self(seq)
            nxt = logits[:, STATE_LEN - 1 + k].argmax(-1)
            if k + 1 < total:
                seq[:, STATE_LEN + k] = nxt
            else:
                last = nxt
        out = seq[:, STATE_LEN:STATE_LEN + total].clone()
        out[:, total - 1] = last
        return out

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


# per-position labels, aligned with the encoder's head order for the dashboard
POS_NAMES = ["pc_hi", "pc_lo", "a", "x", "y", "sp", "n", "z", "c", "v",
             "halted", "w0_hi", "w0_lo", "w0_val", "w1_hi", "w1_lo", "w1_val"]


class Stream(IterableDataset):
    def __init__(self, batch_size, seed=0):
        self.batch_size, self.seed = batch_size, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 9973)
        while True:
            t, y = batch(self.batch_size, rng)
            yield (torch.from_numpy(t.astype(np.int64)),
                   torch.from_numpy(y.astype(np.int64)))


def evaluate(model, device, batches=16, batch_size=64, seed=1234):
    """Held-out exact match via true autoregressive decode (not teacher
    forced) - the honest test, matching how Claude is scored."""
    model.eval()
    rng = random.Random(seed)
    exact, per_pos, seen = 0.0, None, 0
    with torch.no_grad():
        for _ in range(batches):
            t, y = batch(batch_size, rng)
            tt = torch.from_numpy(t.astype(np.int64)).to(device)
            yy = torch.from_numpy(y.astype(np.int64)).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                gen = model.generate(tt)
            hits = gen == yy
            answer = hits[:, hits.shape[1] - OUT_LEN:]
            exact += answer.all(dim=1).float().mean().item()
            pp = hits.float().mean(dim=0)
            per_pos = pp if per_pos is None else per_pos + pp
            seen += 1
    model.train()
    return exact / seen, (per_pos / seen).tolist()


def main() -> int:
    p = argparse.ArgumentParser(prog="training.gpt")
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--name", default=None)
    p.add_argument("--notes", default="")
    p.add_argument("--device", default=None)
    p.add_argument("--addr-tokens", action="store_true",
                   help="write each memory byte as (offset, value) so a "
                        "lookup is content matching, not position arithmetic")
    p.add_argument("--compact", action="store_true",
                   help="fold code and data into page zero: two visible "
                        "pages hold everything an instruction can reach")
    p.add_argument("--full-addr", action="store_true",
                   help="label each byte (page, offset, value), not offset "
                        "alone - offsets repeat across pages")
    p.add_argument("--scratch", action="store_true",
                   help="emit the fetched bytes and resolved address before "
                        "the answer: turns a two-hop lookup into two one-hops")
    args = p.parse_args()

    if args.compact:
        gendata.use_compact_machine()
    configure(pages=3 if args.compact else 5, addr_tokens=args.addr_tokens,
              scratch=args.scratch, full_addr=args.full_addr)

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    model = GPT(args.layers, args.d_model, args.heads).to(device)
    print(f"GPT: {model.parameter_count()/1e6:.2f}M params on {device}, "
          f"{args.layers}L x d{args.d_model}, seq {SEQ_LEN}", flush=True)
    if args.compile:
        model = torch.compile(model, mode="max-autotune-no-cudagraphs")
        print("torch.compile: max-autotune-no-cudagraphs", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=0.01, betas=(0.9, 0.95),
                            fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) *
        (0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps)))))

    loader = iter(DataLoader(Stream(args.batch_size), batch_size=None,
                             num_workers=args.workers,
                             pin_memory=(device.type == "cuda"),
                             persistent_workers=args.workers > 0))

    if args.name:
        # reuse the run registry; store as a gpt-arch run
        class _Cfg:
            def __init__(s):
                s.__dict__ = {"layers": args.layers, "d_model": args.d_model,
                              "heads": args.heads, "arch": "gpt-causal",
                              "tie_addresses": False, "bit_features": False}
        out = runs.start(args.name, _Cfg(), args, model.parameter_count())
        man = runs.read_manifest(out)
        man["sequence_tokens"] = SEQ_LEN
        runs.write_manifest(out, man)
    else:
        out = Path("checkpoints")
    out.mkdir(parents=True, exist_ok=True)
    metrics = (out / "metrics.jsonl").open("a", encoding="utf-8")
    best, started = 0.0, time.perf_counter()

    for step in range(args.steps):
        t, y = next(loader)
        t, y = t.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            loss, exact, _ = model.loss(t, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0:
            el = time.perf_counter() - started
            print(f"step {step:6d}  loss {loss.item():7.3f}  "
                  f"tf_exact {exact.item():.3f}  "
                  f"{(step+1)*args.batch_size/el:7.0f} ex/s", flush=True)

        if step and step % args.eval_every == 0:
            ex, per_pos = evaluate(model, device)
            names = (SCRATCH_NAMES if SCRATCH else []) + POS_NAMES
            worst = sorted(zip(names, per_pos), key=lambda kv: kv[1])[:3]
            print(f"  eval exact_match {ex:.4f}  worst: " +
                  ", ".join(f"{n}={v:.3f}" for n, v in worst), flush=True)
            metrics.write(json.dumps({"step": step, "exact": ex,
                                      "per_head": per_pos}) + "\n")
            metrics.flush()
            if args.name and ex > best:
                best = ex
                torch.save({"config": {"layers": args.layers,
                                       "d_model": args.d_model,
                                       "heads": args.heads},
                            "model": model.state_dict(), "step": step,
                            "exact": ex}, out / "model.pt")
            if args.name:
                man = runs.read_manifest(out)
                man.update({"best_exact": max(best, ex), "steps_done": step})
                runs.write_manifest(out, man)

    if args.name:
        el = time.perf_counter() - started
        runs.finish(out, best, args.steps, args.steps * args.batch_size / el)
    print(f"\nbest held-out exact match: {best:.4f}")
    metrics.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
