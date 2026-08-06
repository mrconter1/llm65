"""Sparse 16-bit memory, plus the JSON form the model reads and writes.

Memory is stored as hex runs rather than one key per byte:

    {"0x0600": "A2 00 A9 00 85 00", "0x1000": "01 02 03 04 05"}

Full memory goes into every prompt, so this costs roughly a quarter of the
tokens of a byte-per-key mapping and reads like a hex dump. Any address not
listed is 0x00.
"""

from __future__ import annotations

#: Writing here also appends the byte to the output stream.
OUTPUT_PORT = 0xF001

STACK_PAGE = 0x0100

#: Runs are split on this boundary so the dump lines up like a hex dump.
RUN_WIDTH = 16

#: A run is allowed to swallow up to this many 0x00 bytes rather than split.
#: A new key costs about twelve characters and a byte costs three, so keeping
#: short gaps is both cheaper and far more readable - without it, every 0x00
#: operand byte would fragment a program into one key per instruction.
MAX_ZERO_GAP = 4


class Memory:
    def __init__(self, data: dict[int, int] | None = None):
        self._bytes: dict[int, int] = {}
        self.output = bytearray()
        for addr, value in (data or {}).items():
            self._bytes[addr & 0xFFFF] = value & 0xFF

    # -- access ------------------------------------------------------------

    def read(self, addr: int) -> int:
        return self._bytes.get(addr & 0xFFFF, 0x00)

    def write(self, addr: int, value: int) -> None:
        addr &= 0xFFFF
        value &= 0xFF
        self._bytes[addr] = value
        if addr == OUTPUT_PORT:
            self.output.append(value)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Memory):
            return NotImplemented
        return self.nonzero() == other.nonzero()

    def nonzero(self) -> dict[int, int]:
        """The addresses that actually hold something, for comparisons."""
        return {a: v for a, v in self._bytes.items() if v}

    def items(self) -> dict[int, int]:
        """Every explicitly set address, zeros included."""
        return dict(self._bytes)

    def copy(self) -> Memory:
        clone = Memory(self._bytes)
        clone.output = bytearray(self.output)
        return clone

    def text_output(self) -> str:
        return self.output.decode("latin-1")

    # -- JSON --------------------------------------------------------------

    @classmethod
    def from_json(cls, obj: dict[str, str]) -> Memory:
        data: dict[int, int] = {}
        for key, run in obj.items():
            base = int(key, 16)
            for offset, token in enumerate(run.split()):
                data[base + offset] = int(token, 16)
        return cls(data)

    def to_json(self) -> dict[str, str]:
        """Group memory into aligned hex runs.

        Nonzero bytes anchor the output; runs then span from the first to the
        last anchor of a region, emitting any interior zeros. Regions more
        than MAX_ZERO_GAP apart are split. Trailing and leading zeros are
        never emitted, since unlisted addresses already read as 0x00.
        """
        anchors = sorted(self.nonzero())
        if not anchors:
            return {}

        regions: list[tuple[int, int]] = []
        start = previous = anchors[0]
        for addr in anchors[1:]:
            if addr - previous - 1 > MAX_ZERO_GAP:
                regions.append((start, previous))
                start = addr
            previous = addr
        regions.append((start, previous))

        out: dict[str, str] = {}
        for low, high in regions:
            addr = low
            while addr <= high:
                # stop at the next RUN_WIDTH boundary so rows stay aligned
                end = min(high, (addr // RUN_WIDTH + 1) * RUN_WIDTH - 1)
                out[f"0x{addr:04X}"] = " ".join(
                    f"{self.read(a):02X}" for a in range(addr, end + 1))
                addr = end + 1
        return out
