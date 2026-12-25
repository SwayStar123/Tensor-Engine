"""Init laws: how a random parameter's entries are drawn at its rule's entry std.

``GAUSSIAN``: i.i.d. N(0, std^2), the law the engine's init claims are proved for.
``UNIFORM``: i.i.d. U(-sqrt(3) std, sqrt(3) std), entry RMS std (PyTorch's default family).
``ORTHOGONAL`` (Modula's Linear / Conv init, `docs/papers/modular_norm.md` 4.6): each member matrix (rows x cols; a
vector is one column) is a Haar semi-orthogonal Q times std sqrt(max(rows, cols)): entry RMS std, operator norm exactly
std sqrt(max(rows, cols)). No derived exponent depends on the law; which constants do: findings 2026-10-23 "Orthogonal
init changes constants, not exponents". ``stated`` says what each law's limits cover.

A traced parameter's base init is read from two seeded builds (`base_law`): a zero-mean draw is redrawn from the init
law, anything else (a deterministic table, a mean, exact zeros, unequal scales, too few entries to tell) is kept and
rescaled as a whole (`plan_stated`). Setup reads the target's own tensors the same way before it overwrites them
(`overwritten`) and before it renders groups for them (`off_plan`).
"""
from __future__ import annotations

import functools
from typing import Callable

from .assumptions import Choice, Stated
from .errors import DerivationError, FrontendError

ZERO_MEAN_ALPHA = 1e-9      # each test's false-detection rate under i.i.d. zero-mean Gaussian entries
MEAN_RESOLUTION = 4.0       # a draw is read only where a common mean of this many stds reaches the test's threshold
DRAWN = ("normal", "uniform", "orthogonal")     # the plan kinds that redraw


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
    where a random matrix reads."""
    from .assumptions import RANDOM_BACKWARD_INDEPENDENCE, SPLIT_DRAW_LAW, TRAINED_RANDOM_BACKWARD_INDEPENDENCE
    from .primitives import of
    drawn = any(of(op).applies_matrix(op) and not op.param.zero_init for op in graph.ops if op.param is not None)
    regimes = (RANDOM_BACKWARD_INDEPENDENCE, TRAINED_RANDOM_BACKWARD_INDEPENDENCE, SPLIT_DRAW_LAW)
    return regimes if drawn else ()


def _subgaussian_sites(graph) -> list[str]:
    """The activations read under `assumptions.subgaussian_input`, whose induction needs i.i.d. weight entries."""
    from .primitives.act import Act, subgaussian_read

    return [op.output.name for op in graph.ops if op.kind == Act.kind and subgaussian_read(op)]


def rms(p) -> float:
    return float(p.detach().double().pow(2).mean().sqrt())


class Law(tuple):
    """A base init's ``(kind, value)`` (`base_law`) with ``reason``: why it is kept, or what its reading as a draw
    cannot see."""

    def __new__(cls, kind: str, value: float, reason: str = ""):
        law = super().__new__(cls, (kind, value))
        law.reason = reason
        return law

    def __getnewargs__(self):
        return (*self, self.reason)


@functools.cache
def _zero_mean_ratio_bound(count: int) -> float:
    from scipy.stats import f

    return float(f.isf(ZERO_MEAN_ALPHA, count, count))


@functools.cache
def _mean_bound(count: int) -> float:
    """The two-sided t threshold of ``count`` pooled entries' mean over its standard error."""
    from scipy.stats import t

    return float(t.isf(ZERO_MEAN_ALPHA / 2, count - 1))


def mean_resolution(count: int) -> float:
    """The common mean, in stds, at which ``count`` pooled entries' t statistic sits at its threshold: the test sees
    larger ones (half the time there), not smaller."""
    return _mean_bound(count) / count ** 0.5


def structure(draws) -> str:
    """What independent draws of one tensor show that i.i.d. zero-mean Gaussian entries would not, "" if nothing. Each
    test's null is closed form and its level `ZERO_MEAN_ALPHA`: exact zeros (binomial at a float draw's atom, the
    dtype's eps), a common mean (t on the pooled entries), unequal scales along a storage dim (a slice's share of the
    sum of squares is Beta; Bonferroni over slices, tails and dims; a law of heavier tails than Gaussian fails it
    too)."""
    import torch
    from scipy.stats import beta, binom

    x = torch.stack([draw.detach().double() for draw in draws])
    count = x.numel()
    if count < 2:
        return ""
    zeros = int((x == 0).sum())
    if zeros > binom.isf(ZERO_MEAN_ALPHA, count, torch.finfo(draws[0].dtype).eps):
        return f"{zeros} of {count} entries exactly zero (a structured support)"
    std = float(x.std())
    if std == 0:
        return "every entry equal"
    mean = float(x.mean()) / std
    if abs(mean) * count ** 0.5 > _mean_bound(count):
        return f"a mean of {mean:.3g} std"
    squares = x.pow(2)
    total = float(squares.sum())
    for dim in range(1, x.dim()):
        sums = squares.sum([d for d in range(x.dim()) if d != dim]).numpy()
        dof = count // len(sums)
        tail = ZERO_MEAN_ALPHA / (2 * len(sums) * (x.dim() - 1))
        shares = sums[sums > 0] / total     # an exactly zero entry is the zero count's to judge
        low = beta.cdf(shares, dof / 2, (count - dof) / 2).min(initial=1.0)
        high = beta.sf(shares, dof / 2, (count - dof) / 2).min(initial=1.0)
        if len(sums) > 1 and min(low, high) < tail:
            spread = (shares.max() / shares.min()) ** 0.5
            return f"unequal scales along dim {dim - 1} (slice RMS up to {spread:.3g} times another's)"
    return ""


def base_law(p, r) -> Law:
    """The law of a base init ``p`` given its draw ``r`` from an independently seeded build: "const" (one value, the
    same in both), "rescaled" (its RMS: kept, for `Law.reason`) or "normal" (its sample std): a draw is read only
    where nothing speaks against one (`structure`, and the two-seed ratio: independent draws of a zero-mean law have
    E|p+r|^2 = E|p-r|^2, F(N, N) for i.i.d. Gaussian entries) and the entries are enough to tell (`MEAN_RESOLUTION`).
    One random value filling the tensor is refused: rescaling it to the base RMS would keep nothing of it."""
    import torch

    a, b = p.detach().double(), r.detach().double()
    if a.numel() == 0:
        return Law("const", 0.0)
    fixed = torch.equal(p, r)
    if torch.all(a == a.flatten()[0]):
        if not fixed:
            raise FrontendError(
                f"a parameter of shape {tuple(p.shape)} is a random constant fill ({float(a.flatten()[0]):.6g} under "
                f"one seed, {float(b.flatten()[0]):.6g} under another): one random value has no init law the two "
                "builds can show; initialise it to a fixed constant, or draw its entries independently")
        return Law("const", float(a.flatten()[0]))
    if fixed:
        return Law("rescaled", rms(p), "identical under both seeds (a deterministic or self-seeded build)")
    if float((a + b).pow(2).sum() / (a - b).pow(2).sum()) > _zero_mean_ratio_bound(a.numel()):
        return Law("rescaled", rms(p), "a mean (the two-seed ratio test)")
    if found := structure((p, r)):
        return Law("rescaled", rms(p), found)
    seen = mean_resolution(2 * a.numel())
    if seen > MEAN_RESOLUTION:
        return Law("rescaled", rms(p), f"too few entries ({a.numel()}) to tell a zero-mean draw from one with a mean "
                   f"below {seen:.3g} std")
    return Law("normal", float(p.detach().flatten().std()), f"a common mean below {seen:.2g} std is not seen")


def overwritten(p, kind: str) -> str:
    """What a build's own tensor ``p`` holds that its plan operation of ``kind`` would overwrite, "" if nothing: for
    a redraw what `structure` finds in it, for a fill any entry that differs."""
    if kind in DRAWN:
        return structure((p,))
    if kind == "const" and bool((p != p.flatten()[0]).any()):
        return "entries that differ, where the trace read a constant"
    return ""


def off_plan(p, kind: str, value) -> str:
    """How ``p`` differs from what its plan operation ``(kind, value)`` leaves, "" if it does not: a fill exactly, a
    kept tensor's RMS to rounding, a draw by `structure` and its mean square (chi-squared for Gaussian entries, a
    narrower law for the other init laws)."""
    import torch
    from scipy.stats import chi2

    if kind in ("zero", "const"):
        return "" if torch.equal(p, torch.full_like(p, value)) else f"is not the constant {value:g}"
    size = rms(p)
    if kind == "rescaled":
        return "" if abs(size - value) <= 4 * torch.finfo(p.dtype).eps * value else f"has RMS {size:.4g}, not {value:.4g}"
    std = value[0] if kind == "orthogonal" else value
    statistic = p.numel() * (size / std) ** 2
    if not chi2.ppf(ZERO_MEAN_ALPHA / 2, p.numel()) <= statistic <= chi2.isf(ZERO_MEAN_ALPHA / 2, p.numel()):
        return f"has RMS {size:.4g}, not a draw at std {std:.4g}"
    return structure((p,))


def plan_stated(plan, traced) -> tuple[Stated, ...]:
    """What an init plan (`frontend.Traced.init_plan`) assumes of the module's own init, per kind of parameter, each
    with ``traced``'s reading of it (`Law.reason`)."""
    def stated(name, statement, kinds):
        names = sorted(name for name, kind, _ in plan if kind in kinds)
        reasons = tuple(f"{name}: {traced.base_init[traced.engine_name(name)].reason}" for name in names)
        return (Stated(name, statement, at=tuple(names), reasons=reasons),) if names else ()

    return (*stated("module init kept", "The base init is not read as an i.i.d. zero-mean draw (each parameter's "
                    "reason is listed): the module's own tensor is kept, rescaled as a whole to the rule's RMS; only "
                    "fixed fan-in parameters reach this (the engine's init claims, zero-mean i.i.d. entries, do not "
                    "cover it).", {"rescaled"}),
            *stated("module init redrawn", "Read as zero-mean random draws: the two seeded base builds show no mean "
                    f"(two-seed F test and t test on the pooled entries, each at {ZERO_MEAN_ALPHA:g}, null: i.i.d. "
                    "zero-mean Gaussian entries; the common mean each parameter's entries could not show is listed), "
                    "no exact zeros and no unequal scales along a storage dim, and the build's own tensor shows none "
                    "either; redrawn from the init law at the rule's std, so dependence between the module's entries "
                    "(e.g. torch's orthogonal_) is not kept.", set(DRAWN)))
