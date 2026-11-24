"""Exploration 2: where exp is accepted, whether a forward draw traces, and the loss forms with a bounded exp input."""
import traceback
from fractions import Fraction

import torch
from torch import nn

from tensor_engine import ADAM, TrainingScale, derive_for, format_table, parameterize, trace

import model as M

AXES = {"width": (32, 64), "depth": (1, 2)}
LAYOUT = {"x": "BF", "noise": "BF"}
BOUND = 4.0


class Small(nn.Module):
    def __init__(self, width, kind):
        super().__init__()
        self.kind = kind
        self.norm = nn.LayerNorm(width)
        self.a = nn.Linear(M.DATA_DIM, width)
        self.b = nn.Linear(width, M.LATENT_DIM)
        self.c = nn.Linear(M.LATENT_DIM, width)
        self.d = nn.Linear(width, M.DATA_DIM)

    def forward(self, x):
        if self.kind == "exp_of_linear_data":
            y = torch.exp(self.a(x))
        elif self.kind == "exp_of_linear_norm":
            y = torch.exp(self.b(self.norm(self.a(x))))
        elif self.kind == "exp_of_tanh":
            y = torch.exp(BOUND * torch.tanh(self.b(self.norm(self.a(x))) / BOUND))
        elif self.kind == "drawn":
            y = self.b(self.norm(self.a(x)))
            y = y + torch.randn_like(y)
        elif self.kind == "drawn_shape":
            y = self.b(self.norm(self.a(x)))
            y = y + torch.randn(y.shape)
        if y.shape[-1] == M.LATENT_DIM:
            y = self.c(y)
        return self.d(y)


class Bounded(M.VAE):
    def forward(self, x, noise):
        mu, raw = self.encoder(x)
        logvar = BOUND * torch.tanh(raw / BOUND)
        z = mu + torch.exp(0.5 * logvar) * noise
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean()
        kl = (-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)).mean()
        return reconstruction + M.KL_WEIGHT * kl


class BoundedPerSample(M.VAE):
    def forward(self, x, noise):
        mu, raw = self.encoder(x)
        logvar = BOUND * torch.tanh(raw / BOUND)
        z = mu + torch.exp(0.5 * logvar) * noise
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)
        return reconstruction + M.KL_WEIGHT * kl


class BoundedTuple(M.VAE):
    def forward(self, x, noise):
        mu, raw = self.encoder(x)
        logvar = BOUND * torch.tanh(raw / BOUND)
        z = mu + torch.exp(0.5 * logvar) * noise
        return self.decoder(z), mu, logvar


def example2(model):
    return torch.randn(8, M.DATA_DIM), torch.randn(8, M.LATENT_DIM)


def run(label, build, example, layouts, axes, full):
    print(f"===== {label}", flush=True)
    try:
        traced = trace(build, example, None, layouts, axes=axes)
        print("traced; loss inputs", [t.name for t in traced.graph.loss_inputs], flush=True)
        if full:
            derivation = derive_for(traced.graph, ADAM)
            rules = parameterize(derivation, ADAM,
                                 training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
            print(format_table(rules))
            print("factors", derivation.factors)
            print("stated", [a.name for a in derivation.stated])
    except Exception as error:
        print("ERROR", type(error).__name__, str(error)[:1500])
        traceback.print_exc(limit=3)


for kind in ("exp_of_linear_data", "exp_of_linear_norm", "exp_of_tanh", "drawn", "drawn_shape"):
    run(kind, lambda width, kind=kind: Small(width, kind), lambda m: (torch.randn(8, M.DATA_DIM),), {"x": "BF"},
        {"width": (32, 64)}, False)
for cls in (Bounded, BoundedPerSample, BoundedTuple):
    run(cls.__name__, lambda width, depth, cls=cls: cls(width=width, depth=depth), example2, LAYOUT, AXES, True)
