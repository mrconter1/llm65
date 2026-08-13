"""Instruction semantics.

One entry per mnemonic. Each carries its own one-line documentation, so the
rendered spec and the executed behaviour can never drift apart: they are read
off the same object.

`kind` tells the emulator how to dispatch, and therefore what `fn` receives:

    read    fn(m, value)  -> None   operand is fetched and handed over
    write   fn(m)         -> int    return the byte to store at the address
    rmw     fn(m, value)  -> int    return the replacement byte (A or memory)
    impl    fn(m)         -> None   no operand
    branch  fn(m)         -> bool   True if the branch is taken
    jump    fn(m, addr)   -> None   operand is an absolute address

`flags` is documentation only. The functions set flags themselves; the string
is what the spec prints. Keep the two in agreement by hand - the py65
cross-check in tests/ is what actually catches a mistake here.
"""

from dataclasses import dataclass
from typing import Callable

FLAGS_NONE = "-"


@dataclass(frozen=True)
class Op:
    mnemonic: str
    kind: str
    flags: str
    doc: str
    fn: Callable

    def __repr__(self) -> str:
        return f"<Op {self.mnemonic}>"


OPS: dict[str, Op] = {}


def op(mnemonic: str, kind: str, flags: str, doc: str):
    def register(fn):
        if mnemonic in OPS:
            raise ValueError(f"{mnemonic} registered twice")
        OPS[mnemonic] = Op(mnemonic, kind, flags, doc, fn)
        return fn
    return register


# --------------------------------------------------------------------------
# loads and stores
# --------------------------------------------------------------------------

@op("LDA", "read", "N,Z", "A = value.")
def _lda(m, v):
    m.a = v
    m.set_nz(v)


@op("LDX", "read", "N,Z", "X = value.")
def _ldx(m, v):
    m.x = v
    m.set_nz(v)


@op("LDY", "read", "N,Z", "Y = value.")
def _ldy(m, v):
    m.y = v
    m.set_nz(v)


@op("STA", "write", FLAGS_NONE, "mem = A.")
def _sta(m):
    return m.a


@op("STX", "write", FLAGS_NONE, "mem = X.")
def _stx(m):
    return m.x


@op("STY", "write", FLAGS_NONE, "mem = Y.")
def _sty(m):
    return m.y


# --------------------------------------------------------------------------
# arithmetic
# --------------------------------------------------------------------------

@op("ADC", "read", "N,Z,C,V", "A = A + operand + C.")
def _adc(m, v):
    total = m.a + v + m.c
    result = total & 0xFF
    # V: both inputs shared a sign and the result's sign differs from theirs.
    m.v = 1 if (~(m.a ^ v) & (m.a ^ result) & 0x80) else 0
    m.c = 1 if total > 0xFF else 0
    m.a = result
    m.set_nz(result)


@op("SBC", "read", "N,Z,C,V", "A = A - operand - (1-C).")
def _sbc(m, v):
    total = m.a - v - (1 - m.c)
    result = total & 0xFF
    m.v = 1 if ((m.a ^ v) & (m.a ^ result) & 0x80) else 0
    m.c = 1 if total >= 0 else 0          # C set means no borrow
    m.a = result
    m.set_nz(result)


def _compare(m, register, v):
    m.c = 1 if register >= v else 0
    m.set_nz((register - v) & 0xFF)


@op("CMP", "read", "N,Z,C", "A - operand, discard result.")
def _cmp(m, v):
    _compare(m, m.a, v)


@op("CPX", "read", "N,Z,C", "X - operand, discard result.")
def _cpx(m, v):
    _compare(m, m.x, v)


@op("CPY", "read", "N,Z,C", "Y - operand, discard result.")
def _cpy(m, v):
    _compare(m, m.y, v)


# --------------------------------------------------------------------------
# logic
# --------------------------------------------------------------------------

@op("AND", "read", "N,Z", "A = A AND operand.")
def _and(m, v):
    m.a &= v
    m.set_nz(m.a)


@op("ORA", "read", "N,Z", "A = A OR operand.")
def _ora(m, v):
    m.a |= v
    m.set_nz(m.a)


@op("EOR", "read", "N,Z", "A = A XOR operand.")
def _eor(m, v):
    m.a ^= v
    m.set_nz(m.a)


@op("BIT", "read", "N,Z,V", "Z = (A AND mem) == 0; N = bit 7 of mem; "
                            "V = bit 6 of mem. A is not changed.")
def _bit(m, v):
    m.z = 1 if (m.a & v) == 0 else 0
    m.n = (v >> 7) & 1
    m.v = (v >> 6) & 1


# --------------------------------------------------------------------------
# read-modify-write (memory, or A in accumulator mode)
# --------------------------------------------------------------------------

@op("INC", "rmw", "N,Z", "mem = mem + 1.")
def _inc(m, v):
    result = (v + 1) & 0xFF
    m.set_nz(result)
    return result


@op("DEC", "rmw", "N,Z", "mem = mem - 1.")
def _dec(m, v):
    result = (v - 1) & 0xFF
    m.set_nz(result)
    return result


@op("ASL", "rmw", "N,Z,C", "shift left 1, bit 7 -> C, bit 0 = 0.")
def _asl(m, v):
    m.c = (v >> 7) & 1
    result = (v << 1) & 0xFF
    m.set_nz(result)
    return result


@op("LSR", "rmw", "N,Z,C", "shift right 1, bit 0 -> C, bit 7 = 0.")
def _lsr(m, v):
    m.c = v & 1
    result = v >> 1
    m.set_nz(result)
    return result


@op("ROL", "rmw", "N,Z,C", "shift left 1, old C -> bit 0, bit 7 -> C.")
def _rol(m, v):
    carry_in = m.c
    m.c = (v >> 7) & 1
    result = ((v << 1) | carry_in) & 0xFF
    m.set_nz(result)
    return result


@op("ROR", "rmw", "N,Z,C", "shift right 1, old C -> bit 7, bit 0 -> C.")
def _ror(m, v):
    carry_in = m.c
    m.c = v & 1
    result = (v >> 1) | (carry_in << 7)
    m.set_nz(result)
    return result


# --------------------------------------------------------------------------
# register increment / transfer
# --------------------------------------------------------------------------

@op("INX", "impl", "N,Z", "X = X + 1.")
def _inx(m):
    m.x = (m.x + 1) & 0xFF
    m.set_nz(m.x)


@op("INY", "impl", "N,Z", "Y = Y + 1.")
def _iny(m):
    m.y = (m.y + 1) & 0xFF
    m.set_nz(m.y)


@op("DEX", "impl", "N,Z", "X = X - 1.")
def _dex(m):
    m.x = (m.x - 1) & 0xFF
    m.set_nz(m.x)


@op("DEY", "impl", "N,Z", "Y = Y - 1.")
def _dey(m):
    m.y = (m.y - 1) & 0xFF
    m.set_nz(m.y)


@op("TAX", "impl", "N,Z", "X = A.")
def _tax(m):
    m.x = m.a
    m.set_nz(m.x)


@op("TAY", "impl", "N,Z", "Y = A.")
def _tay(m):
    m.y = m.a
    m.set_nz(m.y)


@op("TXA", "impl", "N,Z", "A = X.")
def _txa(m):
    m.a = m.x
    m.set_nz(m.a)


@op("TYA", "impl", "N,Z", "A = Y.")
def _tya(m):
    m.a = m.y
    m.set_nz(m.a)


@op("TSX", "impl", "N,Z", "X = SP.")
def _tsx(m):
    m.x = m.sp
    m.set_nz(m.x)


@op("TXS", "impl", FLAGS_NONE, "SP = X. Affects no flags.")
def _txs(m):
    m.sp = m.x


# --------------------------------------------------------------------------
# stack, flags, control
# --------------------------------------------------------------------------

@op("PHA", "impl", FLAGS_NONE, "push A.")
def _pha(m):
    m.push(m.a)


@op("PLA", "impl", "N,Z", "pull A.")
def _pla(m):
    m.a = m.pull()
    m.set_nz(m.a)


@op("CLC", "impl", "C", "C = 0.")
def _clc(m):
    m.c = 0


@op("SEC", "impl", "C", "C = 1.")
def _sec(m):
    m.c = 1


@op("CLV", "impl", "V", "V = 0.")
def _clv(m):
    m.v = 0


@op("NOP", "impl", FLAGS_NONE, "do nothing.")
def _nop(m):
    pass


@op("BRK", "impl", FLAGS_NONE, "halted = true.")
def _brk(m):
    m.halted = True


@op("RTS", "impl", FLAGS_NONE, "pop addr, pc = addr + 1.")
def _rts(m):
    lo = m.pull()
    hi = m.pull()
    m.pc = (((hi << 8) | lo) + 1) & 0xFFFF


@op("JMP", "jump", FLAGS_NONE, "pc = address.")
def _jmp(m, addr):
    m.pc = addr


@op("JSR", "jump", FLAGS_NONE, "push return addr - 1, pc = address.")
def _jsr(m, addr):
    # pc has already advanced past the 3-byte instruction, so it *is* the
    # return address; the 6502 pushes that minus one.
    ret = (m.pc - 1) & 0xFFFF
    m.push((ret >> 8) & 0xFF)
    m.push(ret & 0xFF)
    m.pc = addr


# --------------------------------------------------------------------------
# branches
# --------------------------------------------------------------------------

@op("BEQ", "branch", FLAGS_NONE, "branch if Z = 1.")
def _beq(m):
    return m.z == 1


@op("BNE", "branch", FLAGS_NONE, "branch if Z = 0.")
def _bne(m):
    return m.z == 0


@op("BCS", "branch", FLAGS_NONE, "branch if C = 1.")
def _bcs(m):
    return m.c == 1


@op("BCC", "branch", FLAGS_NONE, "branch if C = 0.")
def _bcc(m):
    return m.c == 0


@op("BMI", "branch", FLAGS_NONE, "branch if N = 1.")
def _bmi(m):
    return m.n == 1


@op("BPL", "branch", FLAGS_NONE, "branch if N = 0.")
def _bpl(m):
    return m.n == 0


@op("BVS", "branch", FLAGS_NONE, "branch if V = 1.")
def _bvs(m):
    return m.v == 1


@op("BVC", "branch", FLAGS_NONE, "branch if V = 0.")
def _bvc(m):
    return m.v == 0
