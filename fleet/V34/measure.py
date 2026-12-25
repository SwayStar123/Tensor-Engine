"""Executed measurements (engine `Rotated.execute`, `ADAMUON`); compares with the frozen predictions.json."""
import json
import math
import sys

import torch

from tensor_engine.calculus import SOAP
from tensor_engine.update_norms import ADAMUON

DT = {"float32": torch.float32, "float64": torch.float64}


def haar(n, gen, dtype):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).to(dtype)


def soap_grad(law, n, gen, dtype):
    if law == "flat":
        return (haar(n, gen, torch.float64) * torch.linspace(1, 2, n, dtype=torch.float64)) @ haar(n, gen, torch.float64).T
    u, v = torch.randn(n, 4, generator=gen, dtype=torch.float64), torch.randn(n, 4, generator=gen, dtype=torch.float64)
    signal = (u / u.norm(dim=0)) @ torch.diag(torch.tensor([6.0, 5, 4, 3], dtype=torch.float64)) @ (v / v.norm(dim=0)).T
    return signal + torch.randn(n, n, generator=gen, dtype=torch.float64) / math.sqrt(n)


def soap():
    out = {}
    for law in ("mp", "flat"):
        for dtype in ("float32", "float64"):
            for rel in (1e-6, 1e-4, 1e-2):
                for n in (128, 512, 2048):
                    ops = []
                    for seed in range(3):
                        gen = torch.Generator().manual_seed(5000 + seed)
                        g = soap_grad(law, n, gen, dtype)
                        eps = rel * g.norm().item() / math.sqrt(n)
                        step = SOAP.transform.execute(g.to(DT[dtype]), {}, 1, (0.95, 0.95), eps)
                        ops.append(torch.linalg.matrix_norm(step.double(), 2).item())
                    out[f"{law}|{dtype}|{rel:g}|{n}"] = ops
                    print(law, dtype, rel, n, ops, flush=True)
    return out


def ratio(x):
    x = x.double()
    return (torch.linalg.matrix_norm(x, 2) * math.sqrt(x.shape[0]) / x.norm()).item()


def adamuon():
    full_t, sign_t = ADAMUON.transform, ADAMUON.transform.inner.inner
    out = {"ns": {}, "full": {}}
    for law in ("rank1", "flat"):
        for n in (128, 256, 512, 1024, 2048, 4096):
            for seed in range(3):
                gen = torch.Generator().manual_seed(7000 + seed)
                s_full, s_sign = {}, {}
                for t in range(1, 6):
                    if law == "flat":
                        g = haar(n, gen, torch.float32)
                    else:
                        g = torch.randn(n, 1, generator=gen) @ torch.randn(1, n, generator=gen)
                    step = full_t.execute(g, s_full, t, (0.95, 0.95), 1e-8)
                    m = sign_t.filtered(g, s_sign, (0.95, 0.95))
                    if t in (2, 3, 5):
                        key = f"{'flat' if law == 'flat' else t}|{n}" if law == "rank1" else f"flat{t}|{n}"
                        out["ns"].setdefault(key, []).append(ratio(sign_t.orthogonalise(m, 1e-8)))
                        out["full"].setdefault(key, []).append(ratio(step))
                print(law, n, seed, flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    json.dump(soap() if sys.argv[1] == "soap" else adamuon(), open(f"fleet/V34/meas_{sys.argv[1]}.json", "w"), indent=1)
