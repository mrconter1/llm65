"""Runner backend for a trained executor.

    python -m runner suite --backend local --checkpoint checkpoints/tier0.pt

Lets the trained model be judged by the same judge, on the same programs, in
the same viewer as Claude - one leaderboard, three species: frontier
generalist, trained specialist, and the emulator itself. Inference on 2M
parameters is instant on CPU, so this runs on the laptop; only training needs
the GPU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from emulator import Machine

from .encode import decode_delta, encode_state
from .model import Config, Executor
from runner.backends import StepResult
from runner.schema import Cpu, StepDelta, Write


class LocalBackend:
    """A trained checkpoint wearing the backend interface."""

    def __init__(self, checkpoint: Path, device: str = "cpu"):
        blob = torch.load(checkpoint, map_location=device, weights_only=False)
        config = Config(**blob["config"])
        self.model = Executor(config).to(device).eval()
        state = {k.replace("_orig_mod.", ""): v
                 for k, v in blob["model"].items()}
        self.model.load_state_dict(state)
        self.device = device
        self.name = f"local-{Path(checkpoint).stem}"
        self.trained_steps = blob.get("step")
        self.trained_exact = blob.get("exact")

    def step(self, machine: Machine) -> StepResult:
        arrays = encode_state(machine)
        tensors = [torch.from_numpy(a.astype(np.int64))[None].to(self.device)
                   for a in arrays]
        labels = self.model.predict(*tensors)[0].cpu().numpy()

        cpu, writes = decode_delta(labels)
        delta = StepDelta(
            writes=[Write(addr=f"0x{addr:04X}", value=f"{value:02X}")
                    for addr, value in writes],
            cpu=Cpu(**cpu),
        )
        return StepResult(delta=delta, raw=delta.model_dump_json())
