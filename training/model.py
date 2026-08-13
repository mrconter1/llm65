"""The executor: an encoder that maps one machine state to one step's delta.

Not a language model. There is no autoregression and no sampling - the step
function is a function, the output is fixed-length, so this is an encoder
with N classification heads and an argmax. That deletes an entire failure
class by construction: the model cannot ramble, cannot emit two
instructions, and cannot produce unparseable output.

The one idea worth defending is **tied address embeddings**. A dereference
needs a query built from a byte *value* (say pc's low byte) to match the key
of the token sitting at that *address*. If the value table and the
page/offset tables are the same parameters, that match is near-identity from
initialisation instead of a 64k-entry correspondence the network has to
learn. This is the address bus the frontier models lack, and the cheapest
part of the whole design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encode import HEADS, N_HEADS, STATE_TOKENS, VOCAB


@dataclass
class Config:
    layers: int = 6
    d_model: int = 128
    heads: int = 4
    d_ff_mult: int = 4
    dropout: float = 0.0          # infinite data: regularisation is pointless
    tie_addresses: bool = True
    # Default False so pre-bit-feature checkpoints load; train.py turns it on
    # for new runs.
    bit_features: bool = False

    @staticmethod
    def tier(level: int) -> "Config":
        return {
            0: Config(layers=6, d_model=128, heads=4),
            1: Config(layers=8, d_model=256, heads=8),
            2: Config(layers=12, d_model=512, heads=8),
        }[level]


class ByteEmbedding(nn.Module):
    """Byte embedding with fixed bit-decomposition features added.

    Plain embeddings make 0x42 and 0x43 unrelated random vectors, so numeric
    relations - successor, carry, bitwise ops - must be learned separately
    for every register and context that needs them. Measured consequence at
    step 15k of the baseline: pc_lo (incremented in every example) reached
    0.77 while INX (the same +1, seen 72x less often) sat at exactly 0.00.

    The fix is a shared coordinate system: every byte token also carries its
    8 bits through a learned projection, so one adder or XOR circuit can
    serve pc, X, Y and the ALU alike. Special tokens carry zero bits; their
    identity stays in the lookup table.
    """

    def __init__(self, vocab: int, d_model: int):
        super().__init__()
        self.table = nn.Embedding(vocab, d_model)
        bits = torch.zeros(vocab, 8)
        values = torch.arange(256)
        for bit in range(8):
            bits[:256, bit] = (values >> bit) & 1
        self.register_buffer("bits", bits)
        self.bit_proj = nn.Linear(8, d_model, bias=False)

    @property
    def weight(self):
        return self.table.weight

    def forward(self, ids):
        return self.table(ids) + self.bit_proj(self.bits[ids])


class Block(nn.Module):
    """Pre-LN transformer block.

    Attention goes through F.scaled_dot_product_attention rather than
    nn.MultiheadAttention, which guarantees the fused FlashAttention kernel -
    attention is our dominant cost (the sequence is mostly memory tokens), so
    the fused path is a real win. The math is identical.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.d_head = cfg.d_model // cfg.heads
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_ff_mult * cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_ff_mult * cfg.d_model, cfg.d_model),
        )

    def forward(self, x):
        batch, length, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(batch, length, 3, self.heads, self.d_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each B,H,L,d_head
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        x = x + self.proj(attended)
        return x + self.mlp(self.norm2(x))


class Executor(nn.Module):
    def __init__(self, cfg: Config = Config()):
        super().__init__()
        self.cfg = cfg

        self.value_emb = (ByteEmbedding(VOCAB, cfg.d_model)
                          if cfg.bit_features
                          else nn.Embedding(VOCAB, cfg.d_model))
        if cfg.tie_addresses:
            # page/offset share the value table: address arithmetic and byte
            # values live in one space, so pointer matching starts easy
            self.page_emb = self.value_emb
            self.offset_emb = self.value_emb
        else:
            self.page_emb = nn.Embedding(VOCAB, cfg.d_model)
            self.offset_emb = nn.Embedding(VOCAB, cfg.d_model)
        self.kind_emb = nn.Embedding(VOCAB, cfg.d_model)
        self.pos_emb = nn.Embedding(STATE_TOKENS, cfg.d_model)

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.layers)])
        self.norm = nn.LayerNorm(cfg.d_model)

        # one learned query per output field, attending over the final states
        self.head_queries = nn.Parameter(
            torch.randn(N_HEADS, cfg.d_model) * 0.02)
        self.head_attn = nn.MultiheadAttention(cfg.d_model, cfg.heads,
                                               batch_first=True)
        self.heads = nn.ModuleList(
            [nn.Linear(cfg.d_model, size) for _, size in HEADS])

        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens, pages, offsets, kinds):
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device)

        x = (self.value_emb(tokens) + self.page_emb(pages)
             + self.offset_emb(offsets) + self.kind_emb(kinds)
             + self.pos_emb(positions)[None])

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        queries = self.head_queries[None].expand(batch, -1, -1)
        pooled = self.head_attn(queries, x, x, need_weights=False)[0]
        return [head(pooled[:, i]) for i, head in enumerate(self.heads)]

    def loss(self, logits, labels):
        """Summed cross-entropy over heads, plus per-head correctness."""
        total = 0.0
        correct = torch.ones(labels.shape[0], dtype=torch.bool,
                             device=labels.device)
        per_head = []
        for i, head_logits in enumerate(logits):
            target = labels[:, i].long()
            total = total + F.cross_entropy(head_logits, target)
            hit = head_logits.argmax(-1) == target
            per_head.append(hit.float().mean())
            correct &= hit
        return total, correct.float().mean(), torch.stack(per_head)

    @torch.no_grad()
    def predict(self, tokens, pages, offsets, kinds):
        logits = self(tokens, pages, offsets, kinds)
        return torch.stack([head.argmax(-1) for head in logits], dim=1)

    def parameter_count(self) -> int:
        seen, total = set(), 0
        for parameter in self.parameters():
            if id(parameter) not in seen:
                seen.add(id(parameter))
                total += parameter.numel()
        return total
