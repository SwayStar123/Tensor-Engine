"""Shared access to the shipped normalised-stream GraphModel: its objective, stream states, one block and one step."""
from __future__ import annotations

import torch

D = torch.float64


def forward(model, x, *, record=False):
    """The objective -loss on ``x`` (its readout) and the forward's record."""
    (loss,), recorded = model(None, inputs={"x": x}, record=record)
    return -loss.squeeze(), recorded


def stream_states(recorded):
    """The stream states h_0..h_L of a recorded forward."""
    return [recorded["embed_norm"][0], *recorded["res"]]


def block_values(model, layer, value):
    """Every tensor of block ``layer`` by name, run on stream state ``value``."""
    block, = model.blocks.values()
    values = {block.stream: value}
    for op in block.ops:
        model._run(op, values, layer, None)
    return {tensor.name: result for tensor, result in values.items()}


def train_step(model, x, optimizer, *, record=False):
    """One optimizer step on the objective; returns the forward's record (taken before the step)."""
    objective, recorded = forward(model, x, record=record)
    optimizer.zero_grad()
    objective.backward()
    optimizer.step()
    return recorded
