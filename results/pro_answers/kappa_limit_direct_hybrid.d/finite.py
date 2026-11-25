"""The real llama.py modules at width n under the trained proxy's init law at the engine's width rules (law.json):
draws N(0, (base std * (n / 256)^e)^2) with e the rule's init_std exponent, constants (norm gains, decay_bias) kept."""
import json
import math
from fractions import Fraction

import torch

from experiments.models.llama import LlamaBlock
from hybrid_ld import HERE

CONSTANT = ("norm.weight", "decay_bias")


def exponent(text):
    """'n^(-1/2)' / 'n^-1' / '1' -> the width exponent."""
    if text == "1":
        return Fraction(0)
    return Fraction(text.split("^")[1].strip("()"))


def block(variant, i, n, gen):
    raw = json.loads((HERE / "law.json").read_text())[variant]
    m = LlamaBlock(n, 64, True, raw["mixers"][i]).double()
    with torch.no_grad():
        for name, p in m.named_parameters():
            full = f"blocks.{i}.{name}"
            base = raw["base_init"][full]
            if name.endswith(CONSTANT):
                p.fill_(base)
            else:
                std = base * (n / 256) ** float(exponent(raw["init_width_exponent"][full]))
                p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float64) * std)
    return m


def exact_input(c, n, gen):
    """z (T, n) with z z^T / n = C exactly: sqrt(n) R Q^T, Q (n x T) orthonormal Haar, R a root of C."""
    lam, vec = torch.linalg.eigh(c)
    r = vec * lam.clamp_min(0).sqrt()
    q, _ = torch.linalg.qr(torch.randn(n, c.shape[0], generator=gen, dtype=torch.float64))
    return math.sqrt(n) * r @ q.T


def gram(x):
    """x (B, P, n) -> (T, T) Gram over the n coordinates."""
    f = x.reshape(-1, x.shape[-1])
    return f @ f.T / f.shape[-1]


def proxy_forward(variant, ids, n, gen, exact=False):
    """The readout input's Gram of the proxy at width n: embedding rows drawn per distinct id (the table's law, without
    materialising 50304 rows), blocks at the law, final RMSNorm with gain 1. ``exact``: the distinct ids' rows
    conditioned on their Gram being its limit tok_std^2 I (Haar orthogonal rows of norm tok_std sqrt(n))."""
    raw = json.loads((HERE / "law.json").read_text())[variant]
    uniq, inv = torch.unique(ids, return_inverse=True)
    if exact:
        table = exact_input(torch.eye(len(uniq), dtype=torch.float64), n, gen) * raw["base_init"]["tok.weight"]
    else:
        table = torch.randn(len(uniq), n, generator=gen, dtype=torch.float64) * raw["base_init"]["tok.weight"]
    x = table[inv]
    with torch.no_grad():
        for i in range(len(raw["mixers"])):
            x = block(variant, i, n, gen)(x)
        x = torch.nn.functional.rms_norm(x, (n,))
    return gram(x)
