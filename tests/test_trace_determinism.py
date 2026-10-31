"""`trace` reproduces across processes (hash seed, unseeded torch default seed) and leaves the caller's RNG alone."""
import json
import os
import subprocess
import sys

import torch
from torch import nn

from tensor_engine import trace


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)

    def forward(self, x):
        return x + self.down(torch.relu(self.up(x)))


class Model(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Linear(8, width)
        self.enc = nn.ModuleList(Block(width) for _ in range(depth))
        self.dec = nn.ModuleList(Block(width) for _ in range(depth))
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        x = self.embed(x)
        for block in self.enc:
            x = block(x)
        for block in self.dec:
            x = block(x)
        return self.head(x)


def traced_model():
    return trace(Model, lambda m: (torch.randn(2, 3, 8),), None, {"x": "BTF"},
                 axes={"width": (16, 32), "depth": (1, 2)})


def _in_process(hash_seed):
    code = ("import json; from tests.test_trace_determinism import traced_model; t = traced_model(); "
            "print(json.dumps({'base_init': t.base_init, 'stacks': list(t.stacks)}))")
    out = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": hash_seed},
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout.splitlines()[-1])


def test_trace_is_reproducible_across_processes():
    first, second = _in_process("0"), _in_process("2")
    assert first["stacks"] == second["stacks"]
    assert first["base_init"] == second["base_init"]


def test_trace_keeps_the_callers_rng():
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    traced_model()
    assert torch.equal(torch.rand(3), expected)
