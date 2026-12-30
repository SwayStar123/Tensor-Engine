"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``UNIFORM``: i.i.d. U(-sqrt(3) std, sqrt(3) std), entry RMS std (PyTorch's default family).
``ORTHOGONAL`` (Modula's Linear / Conv init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols; a
vector is one column) is a Haar semi-orthogonal Q times std sqrt(max(rows, cols)): entry RMS std, operator norm exactly
std sqrt(max(rows, cols)). No derived exponent depends on the law; which constants do: the operator norm's (1 instead of
up to 2) and the first-step Jacobian anisotropy behind a map (`step_constants.haar_inv_width`). ``stated`` says what
each law's limits cover.

A traced parameter's base init is classified from two seeded builds (`base_law`): drawn zero-mean ones are redrawn
from the init law, others (deterministic tables, detected means or dependence) are kept and rescaled as a whole
(`plan_stated`).
"""
from __future__ import annotations

import functools
from typing import Callable

from .assumptions import Choice, Stated
from .errors import DerivationError

ZERO_MEAN_ALPHA = 1e-9      # `base_law`'s per-parameter false-detection rate under i.i.d. zero-mean Gaussian entries


class InitLaw(Choice):
    """The law `Traced.init_` draws random entries from (module docstring)."""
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
        raise DerivationError(f"{param.name}: orthogonal init of a stack of matrices stored transposed")
    return 1, numel(param.in_dims)


def vector_like(graph) -> list[str]:
    """The randomly initialised parameters with a fan that does not grow along any scaling axis (tables, readouts, input
    maps, random biases): the limit depends on their entry law (not universal, Golikov-Yang Principle 2)."""
    from .primitives.base import parameter_law

    return sorted({op.param.name for op in graph.ops
                   if op.param is not None and parameter_law(op) in ("normal", "rescaled")
                   and not (op.param.fan_in.axes and op.param.fan_out.axes)})


def stated(law: InitLaw | str, graph) -> tuple[Stated, ...]:
    """What the infinite-width limits and the computed constants assume of ``law`` on ``graph`` (none for ``GAUSSIAN``,
    the law they are derived for)."""
    law = InitLaw(law)
    if law == InitLaw.GAUSSIAN:
        return ()
    vectors = vector_like(graph)
    if law == InitLaw.UNIFORM:
        cover = ("Square hidden matrices (fan-in = fan-out, one width) have the Gaussian init's limit at tests of "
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
        cover = ("For square matrices, any pseudo-Lipschitz nonlinearity and tests of every degree the layered forward "
                 "pass at init has the Gaussian init's limit (`netsor_layered_haar`; layered = an acyclic matrix "
                 "read-graph); not covered: rectangular members (incl. stacked per-head d_head x d), softmax / "
                 "attention / norm ops, a matrix reused along a path; with transposed uses (training) the limit can "
                 "differ (a witness); outputs are read as "
                 "Gaussian and the Jacobians' anisotropy follows `haar_inv_width` (Haar moments, tested, not proved)")
    sites = _subgaussian_sites(graph) if law == InitLaw.ORTHOGONAL else []
    if sites:
        cover += ("; not covered either: the listed activations' sub-Gaussian inputs "
                  "(`assumptions.subgaussian_input`), derived for i.i.d. weight entries")
    tail = ("; the listed vector-like parameters are not universal: their limits depend on the entry law, so every "
            "limit read through them, the whole forward pass when they are the input map, holds for the Gaussian init "
            "only" if vectors else "")
    return (Stated("uniform init law" if law == InitLaw.UNIFORM else "orthogonal init law",
                   f"{cover}{tail}; no derived exponent depends on the law.", at=(*vectors, *sites),
                   reasons=(*(f"{name}: vector-like parameter" for name in vectors),
                            *(f"{name}: sub-Gaussian input" for name in sites))), *_uncertified(graph))


def _uncertified(graph) -> tuple[Stated, ...]:
    """The regimes read for Gaussian draws only (`backward_scale`'s backward ones, the propagation split's), restated
    where a random matrix reads, the Z-dot own term (claims.TRANSPOSE_REUSE_STEIN's Stein step) where a Z-dot site is,
    and a fresh read's selection laws (`selection.fresh_decided`) where one ranks a route."""
    from .assumptions import (RANDOM_BACKWARD_INDEPENDENCE, ROUTE_MARGIN_EXPONENT, SELECTION_EXPOSURE_AT_INIT,
                              SPLIT_DRAW_LAW, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, ZDOT_OWN_TERM)
    from .defn.selection import fresh_rows
    from .primitives import of
    from .provenance import init_provenance
    drawn = any(of(op).applies_matrix(op) and not op.param.zero_init for op in graph.ops if op.param is not None)
    regimes = (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, SPLIT_DRAW_LAW)
    zdot = (ZDOT_OWN_TERM,) if init_provenance(graph).zdot else ()
    fresh = any(fresh_rows(op, graph) for op in graph.ops)
    selected = (SELECTION_EXPOSURE_AT_INIT, ROUTE_MARGIN_EXPONENT) if fresh else ()
    return ((*regimes, *zdot) if drawn else ()) + selected


def _subgaussian_sites(graph) -> list[str]:
    """The activations read under `assumptions.subgaussian_input`, whose induction needs i.i.d. weight entries."""
    from .primitives.act import Act, subgaussian_read

    return [op.output.name for op in graph.ops if op.kind == Act.kind and subgaussian_read(op)]


def rms(p) -> float:
    return float(p.detach().double().pow(2).mean().sqrt())


@functools.cache
def _zero_mean_ratio_bound(count: int) -> float:
    from scipy.stats import f

    return float(f.isf(ZERO_MEAN_ALPHA, count, count))


def base_law(p, r) -> tuple[str, float]:
    """``(kind, value)`` of a base init ``p`` given its draw ``r`` from an independently seeded build: "const" (all
    entries equal), "rescaled" (its RMS: not read as an i.i.d. zero-mean draw) or "normal" (its sample std). Two
    independent draws of a zero-mean law have E|p+r|^2 = E|p-r|^2; for i.i.d. Gaussian entries the ratio is F(N, N)."""
    import torch

    flat = p.detach().flatten()
    if flat.numel() == 0 or torch.all(flat == flat[0]):
        return "const", float(flat[0]) if flat.numel() else 0.0
    if torch.equal(p, r):           # deterministic (and p - r = 0 would make the ratio 0/0)
        return "rescaled", rms(p)
    a, b = p.detach().double(), r.detach().double()
    ratio = float((a + b).pow(2).sum() / (a - b).pow(2).sum())
    if ratio > _zero_mean_ratio_bound(flat.numel()):
        return "rescaled", rms(p)
    return "normal", float(flat.std())


def plan_stated(plan) -> tuple[Stated, ...]:
    """What an init plan (`frontend.Traced.init_plan`) assumes of the module's own init, per kind of parameter."""
    def names(kinds):
        return tuple(sorted(name for name, kind, _ in plan if kind in kinds))

    kept, redrawn = names({"rescaled"}), names({"normal", "uniform", "orthogonal"})
    out = []
    if kept:
        out.append(Stated("module init kept", "The base init is not read as an i.i.d. zero-mean draw (deterministic, "
                          "a detected mean, or detected dependence): the module's own tensor is kept, rescaled as a "
                          "whole to the rule's RMS; only fixed fan-in parameters reach this (the engine's init claims, "
                          "zero-mean i.i.d. entries, do not cover it).", at=kept))
    if redrawn:
        out.append(Stated("module init redrawn", f"Read as zero-mean random draws by the two-seed test (F test at "
                          f"{ZERO_MEAN_ALPHA:g}, null: i.i.d. zero-mean Gaussian entries); redrawn from the init law "
                          "at the rule's std, so dependence between the module's entries (e.g. torch's orthogonal_) is "
                          "not kept.", at=redrawn))
    return tuple(out)
