"""Exploration: which forms of the VAE's sampling and loss the frontend accepts."""
import traceback
from fractions import Fraction

import torch

from tensor_engine import ADAM, TrainingScale, derive_for, format_table, parameterize, trace

import model as M

AXES = {"width": (32, 64), "depth": (1, 2)}
LAYOUT = {"x": "BF", "noise": "BF"}


class DrawnNoise(M.VAE):
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean()
        kl = (-0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)).mean()
        return reconstruction + M.KL_WEIGHT * kl


class Tuple(M.VAE):
    def forward(self, x, noise):
        mu, logvar = self.encoder(x)
        z = mu + torch.exp(0.5 * logvar) * noise
        return self.decoder(z), mu, logvar


class PerSample(M.VAE):
    def forward(self, x, noise):
        mu, logvar = self.encoder(x)
        z = mu + torch.exp(0.5 * logvar) * noise
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)
        return reconstruction + M.KL_WEIGHT * kl


def example2(model):
    return torch.randn(8, M.DATA_DIM), torch.randn(8, M.LATENT_DIM)


VARIANTS = {
    "scalar_loss": (M.VAE, example2, LAYOUT),
    "drawn_noise": (DrawnNoise, lambda m: (torch.randn(8, M.DATA_DIM),), {"x": "BF"}),
    "tuple": (Tuple, example2, LAYOUT),
    "per_sample": (PerSample, example2, LAYOUT),
}

for name, (cls, example, layouts) in VARIANTS.items():
    print(f"===== {name}", flush=True)
    try:
        traced = trace(lambda width, depth: cls(width=width, depth=depth), example, None, layouts, axes=AXES)
        print("traced; params", len(traced.graph.params), "loss inputs", [t.name for t in traced.graph.loss_inputs])
        derivation = derive_for(traced.graph, ADAM)
        rules = parameterize(derivation, ADAM, training=TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2)))
        print(format_table(rules))
        print("factors", derivation.factors)
        print("stated", [a.name for a in derivation.stated])
    except Exception:
        traceback.print_exc()
