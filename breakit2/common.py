"""Shared helpers: plant a law in the MLP's W_h1, run the check, and compute the truth independently (Stein / CRN
finite differences / full Jacobian average through the executed step built from the model's own group)."""
import math
import sys

import torch

sys.path.insert(0, __file__.rsplit("/breakit2", 1)[0])
from tests.test_mean_susceptibility import _drawn, _cross, _ray_law, _gaussian, _quaternion  # noqa: E402,F401
from tensor_engine.validate import Law, executed_step, mean_susceptibility  # noqa: E402,F401
from tensor_engine.torch_optim import EngineOptimizer, DEFAULT_EPS  # noqa: E402

torch.set_num_threads(1)


def summary(found, name="W_h1"):
    return {"confirmed": found.confirmed, "margins": found.margins.get(name), "refuted": name in found.refuted,
            "partial": found.partial.get(name), "unmeasured": found.unmeasured.get(name),
            "smallest": [(s.probe, round(s.q, 4), round(s.z, 2)) for s in found.smallest.get(name, ())],
            "spectra": [(s.law, round(s.least, 4), tuple(round(h, 4) for h in s.halves))
                        for s in found.spectra.get(name, ())],
            "participation": found.participation.get(name), "damping": found.damping.get(name),
            "entrywise": found.entrywise.get(name), "proved": found.proved.get(name)}


def model_step(model, group_name="W_h1__0", eps=DEFAULT_EPS):
    """The executed step of ``group_name`` as the check builds it (seed 0's groups), and its weight shape."""
    groups, _ = model.minibatch_gradients(0, 4, eps)
    opt = EngineOptimizer(groups)
    group = next(g for g in opt.param_groups if g["name"] == group_name)
    weight = group["params"][0].detach()
    return executed_step(opt, group, weight, Law(torch.eye(weight.numel(), dtype=weight.dtype))), weight.shape, group


def sample(factor, delta, count, gen):
    g = torch.randn(count, factor.shape[1], generator=gen, dtype=torch.float64) @ factor.T
    if delta:
        g = g + delta * torch.randn(count, factor.shape[0], generator=gen, dtype=torch.float64)
    return g


def rms(factor, delta):
    return math.sqrt(factor.square().sum().item() + delta ** 2 * factor.shape[0])


def crn_quotient(step, shape, factor, delta, direction, draws, seed=12345, chunk=500, t_rel=1e-6):
    """<J h, h> |h|^-2 times rms by central differences on fresh draws (independent of the check): mean and SE."""
    gen = torch.Generator().manual_seed(seed)
    h = direction.reshape(shape) / direction.norm()
    batched = torch.func.vmap(step)
    vals, done = [], 0
    while done < draws:
        n = min(chunk, draws - done)
        g = sample(factor, delta, n, gen).view(n, *shape)
        t = t_rel * g.flatten(1).norm(dim=1).view(n, 1, 1)
        vals.append(((batched(g + t * h) - batched(g - t * h)) * h).sum((1, 2)) / (2 * t.view(n)))
        done += n
    q = torch.cat(vals) * rms(factor, delta)
    return q.mean().item(), q.std().item() / math.sqrt(len(q))


def full_j(step, shape, factor, delta, draws, seed=777, chunk=50):
    """sym J (times rms) by averaging the full Jacobian over ``draws`` fresh draws (small shapes): the matrix, its
    least eigenvalue and vector."""
    gen = torch.Generator().manual_seed(seed)
    m = shape[0] * shape[1]
    total, done = torch.zeros(m, m, dtype=torch.float64), 0
    jac = torch.func.vmap(torch.func.jacfwd(step))
    while done < draws:
        n = min(chunk, draws - done)
        j = jac(sample(factor, delta, n, gen).view(n, *shape)).reshape(n, m, m)
        total += ((j + j.transpose(1, 2)) / 2).sum(0)
        done += n
    J = total / draws * rms(factor, delta)
    vals, vecs = torch.linalg.eigh(J)
    return J, vals[0].item(), vecs[:, 0]
