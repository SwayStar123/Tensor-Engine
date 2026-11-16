"""Plant a law in the MLP's W_h1 (n x n), run `mean_susceptibility`, and read the truth independently: CRN central
differences under the PLANTED law along each seed's Lanczos witness, along the corner E_00 and along the smallest
probe direction family; and for n <= 8 the full sym J's least eigenvalue under the planted law.

usage: python planted.py LAW n [seeds] [extra kwargs as k=v]
LAW: cross | separable | rank2 | rank3 | quaternion | diagonal_log | iso"""
import math
import sys
import time

import torch

from common import (_cross, _drawn, _quaternion, crn_quotient, full_j, mean_susceptibility, model_step, summary)


def law(name, n, delta):
    gen = torch.Generator().manual_seed(11)
    if name == "cross":
        return torch.diag(_cross(n).flatten()), 0.0
    if name == "separable":
        d, kappa = n - 1, 0.0376
        a = torch.cat([torch.tensor([kappa]), torch.full((d,), 1 / d)]).double()
        c = torch.cat([torch.tensor([1.0]), torch.full((d,), 1 / (kappa * d))]).double()
        return torch.diag(torch.outer(a, c).sqrt().flatten()), 0.0
    if name == "diagonal_log":     # independent entries, sd log-spread over two decades (a positive-looking law)
        sd = torch.logspace(0, -2, n * n, dtype=torch.float64)[torch.randperm(n * n, generator=gen)]
        return torch.diag(sd), 0.0
    if name in ("rank2", "rank3"):
        k = int(name[-1])
        return torch.randn(n * n, k, generator=gen, dtype=torch.float64) / math.sqrt(k), delta
    if name == "quaternion":
        assert n == 4
        return _quaternion(), delta
    if name == "iso":
        return torch.eye(n * n, dtype=torch.float64), 0.0
    raise ValueError(name)


if __name__ == "__main__":
    name, n = sys.argv[1], int(sys.argv[2])
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    kw = dict(a.split("=") for a in sys.argv[4:])
    delta = float(kw.pop("delta", 0.0))
    kwargs = {k: (float(v) if "." in v or "e" in v else int(v)) for k, v in kw.items()}
    factor, delta = law(name, n, delta)
    model = _drawn(n, factor, delta)
    t0 = time.time()
    found = mean_susceptibility(model, seeds=seeds, **kwargs)
    print(name, n, f"delta={delta}", kwargs, summary(found), f"{time.time() - t0:.0f}s", flush=True)
    step, shape, _ = model_step(model)
    corner = torch.zeros(shape, dtype=torch.float64)
    corner[0, 0] = 1
    q, se = crn_quotient(step, shape, factor, delta, corner, 20000)
    print(f"truth corner q*rms = {q:.4f} +- {se:.4f}", flush=True)
    for i, s in enumerate(found.spectra.get("W_h1", ())):
        q, se = crn_quotient(step, shape, factor, delta, s.witness, 20000, seed=999 + i)
        print(f"seed {i}: check's witness least {s.least:.4f} under fitted '{s.law}'; truth along it under the planted "
              f"law {q:.4f} +- {se:.4f}", flush=True)
    if n <= 8:
        _, least, _ = full_j(step, shape, factor, delta, 20000)
        _, least2, _ = full_j(step, shape, factor, delta, 20000, seed=778)
        print(f"truth full sym J least eigenvalue*rms: {least:.4f} (independent replicate {least2:.4f})", flush=True)
