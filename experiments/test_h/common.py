"""Test of hypothesis H (optimizer switch): the two models, their data and one training run on the shipped path
(`GraphModel`, `param_groups`, `EngineOptimizer`), float64, constant lr, no weight decay.

A run's hyperparameters are one multiplier per parameter class (`experiments.step_group_constants.classify`: vector /
lookup / readout / hidden, from `param_geometry` predicates) on the engine's rendered lr at base lr 1.
"""
from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.step_group_constants import Gpt, classify, corpus_bytes  # noqa: E402
from tensor_engine import ADAM, LION, MUON, SGD, derive_for, parameterize  # noqa: E402
from tensor_engine.assumptions import DataLaw  # noqa: E402
from tensor_engine.model_zoo.models import mlp  # noqa: E402
from tensor_engine.step_constants import step_constants  # noqa: E402
from tensor_engine.torch_model import GraphModel, Shape, param_groups  # noqa: E402
from tensor_engine.torch_optim import DEFAULT_BETAS, DEFAULT_EPS, EngineOptimizer  # noqa: E402
from tensor_engine.validate import _ratios_of, mean_loss  # noqa: E402

OPTIMIZERS = {"adam": ADAM, "lion": LION, "muon": MUON, "sgd": SGD}
CLASSES = ("vector", "lookup", "readout", "hidden")
HORIZONS = (1, 4, 16, 64, 256, 1024)
VOCAB, SEQ, BATCH, WIDTH = 256, 32, 16, 64
MLP_BASE = {"in": 32, "hidden": 128, "out": 16}
MLP_BATCH = 64
EVAL_SEQS = 512


class Mlp:
    """`model_zoo.models.mlp(2)` (relu, biases) on a fixed random tanh teacher's labels of Gaussian inputs."""

    def __init__(self, optimizer):
        self.optimizer, self.graph, self.base, self.seq = optimizer, mlp(depth=2), MLP_BASE, 1
        self.derivation = derive_for(self.graph, optimizer, init_independent_of=("depth",))
        self.rules = parameterize(self.derivation, optimizer)
        self.shape = Shape(self.base, _ratios_of({"width": 1.0}), {})
        self.groups = classify(self.graph)
        g = torch.Generator().manual_seed(12345)
        d = MLP_BASE["in"]
        self.teacher = (torch.randn(d, d, generator=g, dtype=torch.float64) / math.sqrt(d),
                        torch.randn(d, MLP_BASE["out"], generator=g, dtype=torch.float64) / math.sqrt(d))

    def model(self, seed: int) -> GraphModel:
        torch.manual_seed(seed)
        return GraphModel(self.graph, self.derivation, self.rules, self.shape).double()

    def predicted(self, batch, data=None):
        return step_constants(GraphModel(self.graph, self.derivation, self.rules, self.shape), self.optimizer,
                              batch=batch, seq_len=1, data=data, betas=DEFAULT_BETAS)

    def draw(self, batch: int, generator):
        x = torch.randn(batch, 1, MLP_BASE["in"], generator=generator, dtype=torch.float64)
        w1, w2 = self.teacher
        return {"x": x}, (torch.tanh(2.0 * x @ w1) @ w2).argmax(-1)

    def loss(self, model, inputs, targets, batch):
        logits, _ = model(None, inputs=inputs)
        return mean_loss(self.graph, logits, targets, batch)


class Lm(Gpt):
    """The engine-native two-block GPT (`experiments.step_group_constants.Gpt`) on the bytes of this repository's text:
    the last 5% of the stream is held out."""

    def __init__(self, optimizer):
        super().__init__(optimizer, VOCAB, SEQ, WIDTH, WIDTH)
        stream = corpus_bytes()
        cut = int(0.95 * len(stream))
        self.train, self.held = stream[:cut], stream[cut:]

    def windows(self, stream, batch, generator):
        starts = torch.randint(0, len(stream) - SEQ - 1, (batch,), generator=generator)
        ids = torch.stack([stream[s:s + SEQ + 1] for s in starts.tolist()])
        return self.inputs(ids[:, :-1]), ids[:, 1:]

    def draw(self, batch, generator, held=False):
        return self.windows(self.held if held else self.train, batch, generator)

    def data_law(self) -> DataLaw:
        """The byte unigram law of the training stream, for tokens and targets (a declared structural input)."""
        return DataLaw.from_counts(np.bincount(self.train.numpy(), minlength=VOCAB)[:VOCAB] + 1)


@lru_cache(maxsize=None)
def setup(model: str, optimizer: str):
    return (Lm if model == "lm" else Mlp)(OPTIMIZERS[optimizer])


@lru_cache(maxsize=None)
def eval_batch(model: str):
    s = setup(model, "adam")
    g = torch.Generator().manual_seed(999)
    return s.draw(EVAL_SEQS, g, held=True) if model == "lm" else s.draw(4096, g)


def batch_size(model: str) -> int:
    return BATCH if model == "lm" else MLP_BATCH


def run(model: str, optimizer: str, multipliers: dict[str, float], seed: int, steps: int) -> float:
    """Held-out loss after ``steps`` steps (inf once a training loss is not finite). ``seed`` fixes the init and the
    data order, so runs of one seed share both across multipliers and optimizers."""
    torch.set_num_threads(1)
    s = setup(model, optimizer)
    net = s.model(seed)
    groups = param_groups(net, 1.0, DEFAULT_EPS, optimizer=s.optimizer, base_betas=DEFAULT_BETAS)
    cls_of = {name: c for c, names in s.groups.items() for name in names}
    for g in groups:
        g["lr"] *= multipliers[cls_of[g["name"].rsplit("__", 1)[0]]]
    opt = EngineOptimizer(groups)
    data = torch.Generator().manual_seed(10_000 + seed)
    batch = batch_size(model)
    for _ in range(steps):
        inputs, targets = s.draw(batch, data)
        opt.zero_grad()
        loss = s.loss(net, inputs, targets, batch)
        if not torch.isfinite(loss):
            return math.inf
        loss.backward()
        opt.step()
    held_inputs, held_targets = eval_batch(model)
    with torch.no_grad():
        out = float(s.loss(net, held_inputs, held_targets, held_targets.shape[0]))
    return out if math.isfinite(out) else math.inf
