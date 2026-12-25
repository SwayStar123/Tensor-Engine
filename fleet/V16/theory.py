"""Exact stationary mean of u = max_k beta2^k |g_{t-k}| / sigma for Gaussian g, by quadrature (no fit):
E u = integral_0^inf 1 - prod_k erf(x beta2^-k / sqrt 2) dx."""
import json
import math

import torch

from adamax_max import BETA2S, FROZEN


def exact(beta2):
    x = torch.linspace(1e-3, 12, 2400, dtype=torch.float64)
    log_cdf = torch.zeros_like(x)
    terms = math.ceil(math.log(1e5) / -math.log(beta2))     # beyond: x beta2^-k > 100, erf = 1 to double precision
    for start in range(0, terms, 20_000):
        k = torch.arange(start, min(terms, start + 20_000), dtype=torch.float64)
        arg = x[:, None] * torch.exp(-k * math.log(beta2))[None, :] / math.sqrt(2)
        log_cdf += torch.log(torch.special.erf(arg).clamp_min(1e-300)).sum(1)
    return float(torch.trapezoid(1 - torch.exp(log_cdf), x)) + 1e-3     # the integrand is 1 on [0, 1e-3]


if __name__ == "__main__":
    for beta2, frozen in zip(BETA2S, FROZEN):
        print(json.dumps({"beta2": beta2, "exact": exact(beta2), "frozen": frozen,
                          "rival": math.sqrt(2 * math.log(1 / (1 - beta2)))}), flush=True)
