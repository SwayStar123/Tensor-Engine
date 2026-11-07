"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``UNIFORM``: i.i.d. U(-sqrt(3) std, sqrt(3) std), entry RMS std (PyTorch's default family).
``ORTHOGONAL`` (Modula's Linear / Conv init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols; a
vector is one column) is a Haar semi-orthogonal Q times std sqrt(max(rows, cols)): entry RMS std, operator norm exactly
std sqrt(max(rows, cols)). No derived exponent depends on the law; which constants do: findings 2026-10-23 "Orthogonal
init changes constants, not exponents". ``stated`` says what each law's limits cover.

A traced parameter's base init is classified from two seeded builds (`base_law`): drawn zero-mean ones are redrawn
from the init law, others (deterministic tables, detected means or dependence) are kept and rescaled as a whole
(`plan_stated`).
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from .assumptions import Choice, Stated

TILE = 64                   # nested draws: entries per seeded block, along the last dimension
ZERO_MEAN_ALPHA = 1e-9      # `base_law`'s per-parameter false-detection rate under i.i.d. zero-mean Gaussian entries


class InitLaw(Choice):
    GAUSSIAN = "gaussian"
    UNIFORM = "uniform"
    ORTHOGONAL = "orthogonal"


ENTRY_KURTOSIS = {InitLaw.GAUSSIAN: 3.0, InitLaw.UNIFORM: 1.8}     # E w^4 / (E w^2)^2 of an i.i.d. entry


def matrices(param, numel: Callable, transposed: bool = False) -> tuple[int, int]:
    """A stored parameter as (members, rows): storage flattens `Param.shape` (group + out + in) in order, so a member is
    numel(group) and its rows numel(out); stored transposed (in + out), the rows are its fan-in. ``numel`` sizes
    dims."""
    if not transposed:
        return numel(param.group_dims), numel(param.out_dims)
    if param.group_dims:
        raise NotImplementedError(f"{param.name}: orthogonal init of a stack of matrices stored transposed")
    return 1, numel(param.in_dims)


def orthogonal_(p, std: float, members: int, rows: int):
    """Fill ``p`` in place: ``members`` stacked (rows x numel / (members rows)) matrices, each ``ORTHOGONAL``, drawn at
    float32 or wider (torch's QR has no half-precision CPU kernel). `codegen._RUNTIME` repeats this loop."""
    import torch

    if p.numel() % (members * rows):
        raise ValueError(f"a tensor of shape {tuple(p.shape)} is not {members} matrices of {rows} rows")
    with torch.no_grad():
        for member in p.view(members, rows, -1):
            draw = torch.empty(member.shape, dtype=torch.promote_types(p.dtype, torch.float32), device=p.device)
            member.copy_(torch.nn.init.orthogonal_(draw, gain=std * max(member.shape) ** 0.5))
    return p


def uniform_(p, std: float):
    """Fill ``p`` in place, entries ``UNIFORM`` of RMS ``std``. `codegen._RUNTIME` repeats this bound."""
    bound = 3 ** 0.5 * std
    return p.uniform_(-bound, bound)


def _tile_rng(seed: int, key: str, tile: tuple[int, ...]):
    """A counter-based generator keyed by the full 128-bit digest of (seed, key, tile)."""
    digest = hashlib.blake2b(repr((int(seed), key, tile)).encode(), digest_size=16).digest()
    return np.random.Generator(np.random.Philox(key=int.from_bytes(digest, "little")))


def _nested(p, draw, seed: int, key: str):
    """Fill ``p`` with the leading block of an iid float64 master array keyed by (seed, key), cast to its dtype: entry
    (i_1..i_k) is position i_k % TILE of the TILE draws keyed by (i_1..i_{k-1}, i_k // TILE)."""
    import torch

    last = p.shape[-1] if p.ndim else 1
    rows = p.numel() // last if last else 0
    tiles = -(-last // TILE)
    lead = np.stack(np.unravel_index(np.arange(rows), p.shape[:-1]), axis=1).tolist() if p.ndim > 1 else [[]] * rows
    out = np.empty((rows, tiles * TILE))
    for r, index in enumerate(lead):
        for t in range(tiles):
            out[r, t * TILE:(t + 1) * TILE] = draw((TILE,), _tile_rng(seed, key, (*index, t)))
    with torch.no_grad():
        p.copy_(torch.from_numpy(out[:, :last].reshape(p.shape)))
    return p


def nested_normal_(p, std: float, seed: int, key: str):
    """`_nested` with N(0, std^2) entries (marginal as ``p.normal_(0, std)``)."""
    return _nested(p, lambda shape, rng: std * rng.standard_normal(shape), seed, key)


def nested_uniform_(p, std: float, seed: int, key: str):
    """`_nested` with `uniform_`'s entries (UNIFORM, RMS ``std``)."""
    bound = 3 ** 0.5 * std
    return _nested(p, lambda shape, rng: rng.uniform(-bound, bound, shape), seed, key)


def nested_stated(plan) -> Stated:
    """What a nested init (`nested_normal_`) couples across widths, and what it leaves to the module."""
    left = ", ".join(sorted(name for name, kind, _ in plan if kind == "rescaled"))
    return Stated("nested init coupling", "widths share the leading block of each parameter's storage layout (exact "
                  "marginals; a width stored as a product or interleaved is coupled only as that layout is)"
                  + (f"; {left} keep the module's own non-nested draw" if left else ""))


def vector_like(graph) -> list[str]:
    """The randomly initialised parameters with a fan that does not grow along any scaling axis (tables, readouts, input
    maps, random biases): the limit depends on their entry law (not universal, Golikov-Yang Principle 2)."""
    from .primitives import of

    return sorted({op.param.name for op in graph.ops
                   if op.param is not None and not of(op).constant_param and not op.param.zero_init
                   and not op.param.pretrained and not (op.param.fan_in.axes and op.param.fan_out.axes)})


def stated(law: InitLaw | str, graph) -> tuple[Stated, ...]:
    """What the infinite-width limits and the computed constants assume of ``law`` on ``graph`` (none for ``GAUSSIAN``,
    the law they are derived for)."""
    law = InitLaw(law)
    if law == InitLaw.GAUSSIAN:
        return ()
    vectors = vector_like(graph)
    if law == InitLaw.UNIFORM:
        cover = ("square hidden matrices (fan-in = fan-out, one width) have the Gaussian init's limit at tests of "
                 "every degree for any iid law of mean 0 and the rule's variance, in NETSOR⊤-form programs (linear "
                 "maps, pointwise nonlinearities): with transposed uses, smooth nonlinearities with polynomially "
                 "bounded derivatives if every moment is finite (`netsor_general_master_univ`; formalised for tanh "
                 "only, GELU / SiLU / sigmoid / softplus satisfy it on paper) and Lipschitz ones incl. relu if the "
                 "tails are sub-Gaussian (`netsor_general_master_univ_lip`); the forward pass at init for any "
                 "pseudo-Lipschitz nonlinearity if every moment is finite (`netsor_layered_univ`); the executed SGD "
                 "MLP's output law, smooth activation, input map and readout N(0, 1) (`uniform_` draws them uniform: "
                 "not covered) (`netsor_mlp_t_steps_network_law_univ`; a nonzero limit after training is not "
                 "proved); μ must not depend on the width (a low-precision copy of the draw is not covered); not "
                 "covered: rectangular hidden matrices (d -> 4d), softmax / attention / norm ops, relu backward "
                 "passes (relu' is not Lipschitz), Adam / Muon / norm training")
    else:
        cover = ("for square matrices, any pseudo-Lipschitz nonlinearity and tests of every degree the layered forward "
                 "pass at init has the Gaussian init's limit (`netsor_layered_haar`; layered = an acyclic matrix "
                 "read-graph); not covered: rectangular members (incl. stacked per-head d_head x d), softmax / "
                 "attention / norm ops, a matrix reused along a path; with transposed uses (training) the limit can "
                 "differ (a witness); outputs are read as "
                 "Gaussian and the Jacobians' anisotropy follows `haar_inv_width` (Haar moments, tested, not proved)")
    tail = (f"; vector-like parameters ({', '.join(vectors)}) are not universal: their limits depend on the entry "
            "law, so every limit read through them, the whole forward pass when they are the input map, holds for "
            "the Gaussian init only" if vectors else "")
    return (Stated("uniform init law" if law == InitLaw.UNIFORM else "orthogonal init law",
                   f"{cover}{tail}; no derived exponent depends on the law"),)


def rms(p) -> float:
    return float(p.detach().double().pow(2).mean().sqrt())


def base_law(p, r) -> tuple[str, float]:
    """``(kind, value)`` of a base init ``p`` given its draw ``r`` from an independently seeded build: "const" (all
    entries equal), "rescaled" (its RMS: not read as an i.i.d. zero-mean draw) or "normal" (its sample std). Two
    independent draws of a zero-mean law have E|p+r|^2 = E|p-r|^2; for i.i.d. Gaussian entries the ratio is F(N, N)."""
    import torch
    from scipy.stats import f

    flat = p.detach().flatten()
    if flat.numel() == 0 or torch.all(flat == flat[0]):
        return "const", float(flat[0]) if flat.numel() else 0.0
    if torch.equal(p, r):           # deterministic (and p - r = 0 would make the ratio 0/0)
        return "rescaled", rms(p)
    a, b = p.detach().double(), r.detach().double()
    ratio = float((a + b).pow(2).sum() / (a - b).pow(2).sum())
    if ratio > f.isf(ZERO_MEAN_ALPHA, flat.numel(), flat.numel()):
        return "rescaled", rms(p)
    return "normal", float(flat.std())


def plan_stated(plan) -> tuple[Stated, ...]:
    """What an init plan (`frontend.Traced.init_plan`) assumes of the module's own init, per kind of parameter."""
    def names(kinds):
        return ", ".join(sorted(name for name, kind, _ in plan if kind in kinds))

    kept, redrawn = names({"rescaled"}), names({"normal", "uniform", "orthogonal"})
    out = []
    if kept:
        out.append(Stated("module init kept", f"{kept}: the base init is not read as an i.i.d. zero-mean draw "
                          "(deterministic, a detected mean, or detected dependence): the module's own tensor is kept, "
                          "rescaled as a whole to the rule's RMS; only fixed fan-in parameters reach this (the engine's "
                          "init claims, zero-mean i.i.d. entries, do not cover it)"))
    if redrawn:
        out.append(Stated("module init redrawn", f"{redrawn}: read as zero-mean random draws by the two-seed test (F "
                          f"test at {ZERO_MEAN_ALPHA:g}, null: i.i.d. zero-mean Gaussian entries); redrawn from the "
                          "init law at the rule's std, so dependence between the module's entries (e.g. torch's "
                          "orthogonal_) is not kept"))
    return tuple(out)
