"""The first step conditioned on its per-use latent (`step_constants`).

A normalisation whose statistic carries per-use factors (`Stat.gated`: gates weighing a fixed number of streams, copies
of a fixed-size value) does not concentrate, and its backward shares the factors' per-use draw (it carries 1 / G where
the factors' own backward carries A_j), so neither the at-mean reading nor the factors' law alone gives the step. The
factors are functions of the sources: fixed-size outputs of a parameter read from one growing input, Gaussian given
that input (`Stat.row`). Across uses a source is a part every use shares (the weight draw applied to the input's
shared component, its fraction rho the input's use correlation) plus an independent per-use part. Conditioned on one
draw the statistics concentrate again: each composition sets the sources to it (`Stat.value`), executes the ops on
values (their `run`, Jacobians by autograd) and composes the rest by the rules. Draws come in groups of `GROUP` sharing
the common part. Given it the uses' draws are i.i.d., so a step's K uses read conditional expectations given the
common draw: each reads every draw, weighted by its exact Gaussian density given that common draw (`conditional`;
a group's own draws alone where a source's shared part varies), and the gains integrate them over the common draws
(`mixed_law`).

The integrand at a draw is the whole composition, evaluated at points: no bound on its regularity is derived (no rule
has an interval evaluation), so no quadrature of it is certified. It is sampled by randomized QMC, its error a CLT
interval over independent scramblings (`LATENT_QUADRATURE`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import AbstractSet, Callable, Sequence

import numpy as np
from scipy.special import gammaincinv, ndtr, stdtrit

from . import lost
from .along import INDEPENDENT, Along, fluctuation, of_second, rounded
from .assumptions import Stated
from .errors import FirstStepRefused
from .graph import ONE_HOT, graph_inputs, law_fed
from .gaussian_quadrature import normal_stream
from .step_constants import (GAUSSIAN_ROWS, SCALED_ROWS, Column, GradientLaw, Refusal, Stat, StepContext, StepRule,
                             _unit_diagonal, dense_columns, gamma_ratio, scaled)
from .use_kernels import Block, Coherence, Template, Uses

LATENT_QUADRATURE = Stated(
    "latent first-step quadrature",
    "per-use factors are read conditioned on their Gaussian sources (`latent`) by randomized QMC over groups of "
    "per-use draws sharing a common draw; the composition at a draw has no derived regularity bound, so no quadrature "
    "of it is certified. Its error is a 95% t-interval (t_7) over 8 independent scramblings fresh after a pilot set "
    "the points (refused above `HALF_WIDTH`, a policy), valid as the scramblings' gains are near normal (not "
    "checked), centred on the replicas' mean, not on the pooled reading returned")
LATENT_JACKKNIFE = Stated(
    "latent conditional root",
    "a conditional reading is a weighted mean of draws, its variance q sigma^2 (q = sum w^2) exact for i.i.d. draws, "
    "approximate for balance-pooled ones; the root, nonlinear in the means, has its O(1 / n) bias removed by a "
    "weighted jackknife (n = 1 / q), its rest outside the interval (findings 2026-12-08)")
LATENT_NONCANCELLING = Stated(
    "latent noncancelling factors",
    "per-use factors one-signed and nonvanishing with at most exponential decay toward 0 (`Primitive.noncancelling`) "
    "keep the conditioned statistic's inverse moments finite (not proved)")
LATENT_SHARED_PART = Stated(
    "latent shared part",
    "a source's part shared by every use is its input's across-sequence use correlation; the within-sequence excess "
    "is read as per-use (not bounded)")
LATENT_TOKEN_ATOMS = Stated(
    "latent token atoms",
    "a source fed by one one-hot input (`graph.law_fed`) is read through its tokens: one Gaussian value per token, "
    "drawn once, which each use picks by the input's law (`torch_ops.id_law`; two uses coincide with its collision "
    "probability c); two tokens' values correlated alike, at (rho - c) / (1 - c) for the source's use correlation rho "
    "(exchangeable tokens, as `LATENT_EXCHANGEABLE` reads entries)")
LATENT_EXCHANGEABLE = Stated(
    "latent value use correlation",
    "a value's use correlation is m^2 + (1 - m^2) u for its entries' mean ratio m and fluctuation correlation u: exact "
    "for exchangeable entries, not bounded otherwise")
LATENT_DRAWN_MEANS = Stated(
    "latent draw-averaged columns",
    "one-hot columns are read at the draws' mean and the uses' coherence factors averaged over the draws weighted by "
    "their gradient energy (`ParamStep.drawn`), their covariance with the energies' mixing not carried (not bounded)")
BROADCAST_COHERENCE = Stated(
    "latent broadcast coherence",
    "broadcast parameter gradients contract the feature covariance within a use and keep the primitive's across-use "
    "coherence")
CONDITIONAL_ENERGY = Stated(
    "latent gradient energy",
    "given the common draw the uses' gradient energies are Gamma-matched (`_gamma_root`), the match's error not "
    "bounded")
MIXED_POPULATION = Stated(
    "latent population gradient",
    "given the common draw the uses' population means average independently (spread Var(E[m|c]) + E[Var(m|c)] / K), "
    "their mix read as Gaussian")
LATENT_ROUNDING = Stated(
    "latent zero gain rounding",
    "a use absent at some draws is read as zero where its gain at every draw holding it is at most sqrt(64 float64 "
    "eps) times that draw's total absolute gain, the amplitude resolution of composed second moments; the rounding "
    "depth 64 is a policy, not derived")
REPLICAS, POINTS, MAX_POINTS = 8, 8, 64      # scramblings, and the groups of each, doubled up to the most
GROUP = 8                   # per-use draws given one common draw
CONFIDENCE = 0.95           # of a gain's t-interval over the scramblings
# the largest relative standard error of a gain over the scramblings: a policy, not derived; its interval (t_7 2.36:
# 7.1%) is under half the 15% first-step model error sign gains are judged by (under a third of SGD's 25%)
STANDARD_ERROR = 0.03
HALF_WIDTH = STANDARD_ERROR * float(stdtrit(REPLICAS - 1, (1.0 + CONFIDENCE) / 2.0))
PILOT = 0.7                 # the pilot's target, of HALF_WIDTH: 8 scramblings estimate a spread to ~27%
NEGLIGIBLE = 1e-6           # a gain below this share of the total is judged against the total
PREDICTED_ZERO = math.sqrt(64 * np.finfo(float).eps)  # composed second moments' amplitude resolution, depth 64 a policy
ROUNDING = 1e-9             # a composed use correlation's rounding (as `use_kernels._variance` reads a structural 0)
RESOLVED = 1e-3             # the largest rounding of a fluctuation's use correlation that still reads it


@dataclass(frozen=True)
class Latent:
    """One draw of the latent: each source instance's offset into ``normals`` (its per-use part) and ``common`` (its
    part every use shares), and each input row's offset of its chi^2 scale in ``normals`` (``scales``; None: a probe
    recording which rows need one in ``wanted``); each source's shared fraction as this draw reads it (``shared``, its
    own record; None: it varies within the draw). A token-fed source (`LATENT_TOKEN_ATOMS`): its one-hot input and the
    offset of its tokens' values in ``common`` (``atoms``), the pick each one-hot input makes at this use from one
    normal (``picks``, its offset in ``normals``; None: a probe, which picks token 0)."""
    sources: dict[int, int]
    size: int
    scales: dict | None
    normals: np.ndarray
    common: np.ndarray
    wanted: AbstractSet = field(default_factory=set, compare=False)
    shared: dict = field(default_factory=dict, compare=False)
    atoms: dict = field(default_factory=dict, compare=False)
    picks: dict | None = None

    @staticmethod
    def executes(op, xs: Sequence[Stat]) -> bool:
        """Whether ``op`` acts on values only: every input conditioned, no growing dims in or out."""
        return bool(xs) and all(x.value is not None for x in xs) and not any(
            d.size.powers for t in (*op.inputs, op.output) for d in t.dims)

    @staticmethod
    def admit(op, xs: Sequence[Stat], sc: StepContext) -> None:
        """Refuse a value read by an op the rules compose (a per-use factor) unless its op's entries cannot cancel
        (`Primitive.noncancelling`): a factor that can vanish or change sign lets a normalisation's conditioned
        statistic reach 0, where its inverse moments may diverge (a read of copies by gates summing to 0)."""
        from .primitives import of
        from .primitives.base import UnsupportedFirstStepError
        for t, x in zip(op.inputs, xs):
            if x.value is None or any(d.size.powers for d in t.dims) or t.producer is None:
                continue
            if not of(t.producer).noncancelling(t.producer):
                raise UnsupportedFirstStepError(op.kind, op, f"{t.name}: a per-use factor not shown to stay away from "
                                                "0 (`Primitive.noncancelling`): a normalisation's statistic "
                                                "conditioned on it may reach 0")
            sc.state(LATENT_NONCANCELLING)

    def condition(self, iid: int, op, xs: Sequence[Stat], stat: Stat, sc: StepContext, origin) -> Stat:
        """The source's statistics ``stat`` set to this draw: mean plus a root of its covariance times the shared and
        per-use normals (weighted by its input's across-sequence use correlation and its complement), times its input
        row's chi^2 scale for `SCALED_ROWS` (``origin``: that row)."""
        from .primitives.base import UnsupportedFirstStepError
        if stat.along is None or stat.along.mean is None or stat.row not in (GAUSSIAN_ROWS, SCALED_ROWS):
            raise UnsupportedFirstStepError(op.kind, op, "a fixed-size source of per-use factors whose law given its "
                                            "input is not a derived Gaussian (`Stat.row`)")
        ((t, x),) = [(t, x) for t, x in zip(op.inputs, xs) if any(d.size.powers for d in t.dims)]
        scale = 1.0
        if stat.row == SCALED_ROWS and self.scales is None:
            self.wanted.add(origin)
        elif stat.row == SCALED_ROWS:   # its input row's mean square m ~ ms chi^2_k / k scales it
            k = sc.ctx.numel(t.dims)
            scale = math.sqrt(2.0 * gammaincinv(k / 2.0, ndtr(self.normals[self.scales[origin]])) / k)
        # the across-sequence correlation is the part every use shares; the within-sequence excess is read per use
        shared = x.rho if x.rho_across is None else x.rho_across
        if not -1e-12 <= shared <= 1.0 + 1e-12:
            raise UnsupportedFirstStepError(op.kind, op, f"a source whose input's use correlation {shared:.3g} across "
                                            "sequences is no shared part (negative or above 1)")
        shared = min(max(shared, 0.0), 1.0)
        size = sc.ctx.numel(op.output.dims)
        offset = self.sources[iid]
        if iid in self.atoms:
            if stat.row != GAUSSIAN_ROWS:
                raise UnsupportedFirstStepError(op.kind, op, "a token-fed source with row scales: each token's scale "
                                                "is its own, not a per-use draw")
            normals = self._token(iid, op, shared, size, sc)
            # given the common draw a use is its token's value: no Gaussian density to shift (`conditional`)
            self.shared[iid] = 1.0
        else:
            sc.state(LATENT_SHARED_PART)
            recorded = self.shared.setdefault(iid, shared)
            if recorded is not None and abs(recorded - shared) > ROUNDING:
                self.shared[iid] = None     # varies with its call site: no density given a common draw
            normals = (math.sqrt(shared) * self.common[offset:offset + size]
                       + math.sqrt(1.0 - shared) * self.normals[offset:offset + size])
        values, vectors = np.linalg.eigh(stat.along.fluctuation_cov(size))
        if values.min() < -1e-10 * np.abs(values).max():
            raise UnsupportedFirstStepError(op.kind, op, f"a source whose fluctuation covariance has eigenvalue "
                                            f"{values.min():.3g}: not a covariance")
        root = vectors * np.sqrt(np.clip(values, 0.0, None))      # its rounding below 0
        return valued(scale * stat.rms * (stat.along.mean + root @ normals), stat, sc, op.output.dims)

    def _token(self, iid: int, op, shared: float, size: int, sc: StepContext) -> np.ndarray:
        """A token-fed source's normals at this use (`LATENT_TOKEN_ATOMS`): its token, picked by its input's law from the
        use's normal, and that token's value from the common draw's V normals per entry Z, correlated alike at r =
        (rho - c) / (1 - c) across tokens: sqrt(1 - r) (Z_t - mean Z) + sqrt(1 + (V - 1) r) mean Z (covariance (1 - r) I
        + r J, positive semidefinite for r >= -1 / (V - 1))."""
        from .primitives.base import UnsupportedFirstStepError
        from .step_constants import _input_positions
        from .torch_ops import id_law
        tokens, start = self.atoms[iid]
        law = id_law(tokens, lambda d: sc.ctx.numel((d,)), sc.token_probs, _input_positions(tokens, sc)).double()
        law = (law / law.sum()).numpy()
        values = self.common[start:start + len(law) * size].reshape(len(law), size)
        pick = 0 if self.picks is None else int(np.searchsorted(np.cumsum(law),
                                                                ndtr(self.normals[self.picks[tokens.name]]), "right"))
        pick = min(pick, len(law) - 1)      # the cumulative law's rounding below 1
        sc.state(LATENT_TOKEN_ATOMS)
        if len(law) == 1:
            return values[0]
        collision = float((law ** 2).sum())
        r = (shared - collision) / (1.0 - collision)
        if not -1.0 / (len(law) - 1) <= r <= 1.0:
            raise UnsupportedFirstStepError(op.kind, op, f"a token-fed source whose use correlation {shared:.3g} "
                                            f"gives its {len(law)} tokens no common correlation (collision "
                                            f"probability {collision:.3g})")
        mean = values.mean(axis=0)
        return math.sqrt(1.0 - r) * (values[pick] - mean) + math.sqrt(1.0 + (len(law) - 1) * r) * mean

    def executed(self, op, xs: Sequence[Stat], factor: float, sc: StepContext) -> tuple[StepRule, Stat]:
        """The op run on its inputs' values (``factor``: its executed output scale), its output a value and its
        backward the cotangent's covariance through the Jacobian, J^T S J, Gaussian given the latent. An op with a
        regulariser eps (`ctx.numeric`) also runs at eps = 0: an entry that Jacobian annihilates is zero with eps only
        within rounding (`_vanishing`)."""
        import torch

        from .primitives import of
        from .index_maps import POSITION_WISE, position_map
        from .primitives.base import UnsupportedFirstStepError, unknown_value
        from .torch_model import initial_parameter, parameter_for_use
        ctx = sc.ctx
        primitive = of(op)
        w = None
        if op.param is not None:
            first = ctx.init_op(op) if ctx.init_op is not None else op
            if unknown := unknown_value(first):
                raise UnsupportedFirstStepError(op.kind, op, f"a parameter acting on the latent's values has a "
                                                f"{unknown} shared by every use, outside the conditioned latent")
            stored = initial_parameter(first, ctx).double()
            multiplier = ctx.multiplier(op)
            w = parameter_for_use(op, stored, multiplier)
        shapes = [tuple(ctx.size(d) for d in t.dims) for t in op.inputs]
        values = [torch.tensor(x.value, dtype=torch.float64).reshape(1, 1, *s) for x, s in zip(xs, shapes)]

        def run(inputs, at=ctx, weight=w):
            return primitive.run(op, inputs, weight, at).reshape(len(inputs[0]), -1)
        raw = run(values)[0].numpy()
        value = factor * raw
        cotangents = factor * torch.eye(len(value), dtype=torch.float64)

        def jacobians(at):
            found = []
            for k in range(len(xs)):        # one batch row per output entry, a unit cotangent on each
                batched = [v.expand(len(value), *v.shape[1:]).clone().requires_grad_(i == k)
                           for i, v in enumerate(values)]
                (grad,) = torch.autograd.grad(run(batched, at), batched[k], cotangents)
                found.append(grad.reshape(len(value), -1).numpy())
            return found
        regularised = "eps" in op.attrs and ctx.numeric(op, "eps") != 0
        free = replace(ctx, constant=lambda o, a: 0.0 if a == "eps" else ctx.numeric(o, a)) if regularised else None
        pairs = list(zip(jacobians(ctx), jacobians(free) if regularised else [None] * len(xs)))
        stat = valued(value, _fluctuating(op, xs), sc, op.output.dims)
        gradient = None
        energy_scale, negligible = primitive.first_step_fixed_energy(op, xs, sc)
        if op.param is not None and not op.attrs.get("parameter_detached"):
            y = float(np.sqrt(np.mean(raw ** 2))), stat.rho
            rule = primitive.first_step(op, xs, y, sc)
            gradient = rule.gradient
            if negligible is None and energy_scale is None:
                energy_scale, negligible = rule.energy_scale, rule.energy_norm_negligible
            if (gradient is not None and position_map(op) == POSITION_WISE and not op.param.is_matrix
                    and stored.numel() != len(value)):
                def output(weight):
                    return run(values, weight=parameter_for_use(op, weight, multiplier))[0]
                jacobian = torch.autograd.functional.jacobian(output, stored).reshape(len(value), -1).numpy()
                gradient = _broadcast_gradient(op, gradient, jacobian, value, sc)

        def backward(g: Stat) -> tuple[Stat, ...]:
            g = fixed_lost(op, g, value, sc)
            cotangent = _cotangent(op, g, len(value))
            return tuple(_through(g, cotangent, j, *_project_cotangent(op, cotangent, j, j0),
                                  shared_scale=g.shared_scale if g.shared_scale and t.dims == op.output.dims
                                  and np.count_nonzero(j) == np.count_nonzero(j.diagonal()) else ())
                         for t, (j, j0) in zip(op.inputs, pairs))
        return StepRule(backward, gradient=None if gradient is None else lambda g: gradient(scaled(g, factor)),
                        structured=True, fixed_directions=True, energy_norm_negligible=negligible,
                        energy_scale=None if energy_scale is None else factor ** 2 * energy_scale), stat


def fixed_lost(op, g: Stat, value: np.ndarray, sc: StepContext) -> Stat:
    """Use the realised row to express a whole-row coefficient in stored coordinates."""
    moments = g.lost
    if moments is None or moments.empty or moments.stored:
        return g
    from .primitives import of
    from .primitives.base import UnsupportedFirstStepError

    norm = np.linalg.norm(value)
    if (not moments.opaque and moments.psi.shape[1:] == (1, 1) and norm and not moments.own_only
            and lost.supported(len(value))):
        one = np.ones((1, 1))
        cross, square = lost.row_terms(moments, one)
        deficit = (2 * cross - square).item() / len(value)
        abs_cross, abs_square = lost.row_terms(moments, one, absolute=True)
        terms = (2 * abs_cross + abs_square).item() / len(value) + abs(moments.removed_ms)
        # two key contractions, the row division and the comparison (as `lost.directed_bound`)
        if rounded(abs(moments.removed_ms - deficit), terms, 2 * (1 + len(moments.keys)) + 3):
            unit = (value / norm)[:, None]
            lifted = lost.transformed(moments, lambda a: a * unit)
            return replace(g, lost=replace(lifted, deficit=deficit * len(value) * (unit @ unit.T), stored=True))
    reason = "a fixed cotangent whose lost directions are not derived in its stored coordinates"
    if of(op).first_step_requires_lost:
        raise UnsupportedFirstStepError(op.kind, op, reason)
    return sc.drop_lost(op, g, reason)


def _cotangent(op, g: Stat, size: int) -> np.ndarray:
    from .primitives.base import UnsupportedFirstStepError
    if g.along is None or g.along.mean != 0:
        raise UnsupportedFirstStepError(op.kind, op, "a cotangent on the latent's values whose covariance over "
                                        "their entries is not derived, or of nonzero mean")
    cotangent = g.stored_second(size)
    if g.profile is not None:
        scale = np.sqrt(g.profile)
        cotangent = scale[:, None] * cotangent * scale[None, :]
    return cotangent


def _broadcast_gradient(op, gradient, jacobian: np.ndarray, value: np.ndarray, sc: StepContext):
    """One cotangent per stored entry per use, summing the copies with their conditioned covariance."""
    from .primitives.base import UnsupportedFirstStepError

    def law(g: Stat) -> GradientLaw:
        sc.state(BROADCAST_COHERENCE)
        base = gradient(replace(g, profile=None))
        x = replace(base.x, abs_mean=base.x.rms, kurt=1.0)
        uses = sc.uses(op, x)
        # The executor's parameter Jacobian already includes the forward multiplier and the input.
        scale = abs(base.multiplier) * x.rms
        if not scale and np.any(jacobian):
            raise UnsupportedFirstStepError(op.kind, op, "a nonzero parameter Jacobian at a zero multiplier or input")
        j = jacobian / scale if scale else jacobian
        g = fixed_lost(op, g, value, sc)
        cotangent = _cotangent(op, g, len(j))
        delta = _through(g, cotangent, j, *_project_cotangent(op, cotangent, j, None))
        return replace(base, delta=delta, x=x, uses=uses, columns=dense_columns(1, uses, x), output_signal=False)
    return law


def _fluctuating(op, xs: Sequence[Stat]) -> Stat:
    """The values ``xs`` as `valued` reads its ``like``: their fluctuations' use correlation (`along.fluctuation` of
    their raw one, whose `ROUNDING` it divides by 1 - m^2), refused where two inputs' differ beyond both roundings. An
    input whose correlation that leaves unresolved (a rounding of `RESOLVED` or more, 1 - m^2 <= 1e-6) is read as
    constant: its raw correlation m^2 + (1 - m^2) u is within 2 (1 - m^2) of 1 whatever u. Read from the resolved input
    of the least rounding; ones where none is resolved."""
    from .primitives.base import UnsupportedFirstStepError

    def own(x):
        m = x.along.mean
        uses = None if x.uses is None else replace(x.uses, within=fluctuation(x.uses.within, m),
                                                   across=fluctuation(x.uses.across_matrix, m))
        return replace(x, rho=float(fluctuation(x.rho, m)), uses=uses,
                       rho_across=None if x.rho_across is None else float(fluctuation(x.rho_across, m)))

    def rounding(x):
        share = 1.0 - x.along.mean ** 2
        return ROUNDING / share if share > 0 else math.inf
    read = sorted(((rounding(x), own(x)) for x in xs if rounding(x) < RESOLVED), key=lambda r: r[0])
    if not read:
        return own(replace(xs[0], along=Along(1.0)))
    least, best = read[0]
    for tol, x in read[1:]:
        atol = least + tol
        if not (_close(x.rho, best.rho, atol) and _close(x.rho_across, best.rho_across, atol)
                and _close(None if x.uses is None else (x.uses.within, x.uses.across),
                           None if best.uses is None else (best.uses.within, best.uses.across), atol)):
            raise UnsupportedFirstStepError(op.kind, op, "values whose fluctuations' use correlations differ: their "
                                            "output's is not derived")
    return best


def _close(a, b, atol: float) -> bool:
    """Whether ``a`` and ``b`` (numbers, arrays or tuples of them; None: absent) agree to ``atol``."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, tuple) != isinstance(b, tuple) or isinstance(a, tuple) and len(a) != len(b):
        return False
    return all(np.shape(u) == np.shape(v) and (atol == math.inf or np.allclose(u, v, rtol=0.0, atol=atol))
               for u, v in (zip(a, b) if isinstance(a, tuple) else [(a, b)]))


def _project_cotangent(op, cotangent: np.ndarray, jacobian: np.ndarray,
                       unregularised: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """J^T S J and its zero coordinates from `along.rounded` against |J|^T |S| |J|.

    If the eps-free Jacobian is given, it must be finite and annihilate the same coordinates to rounding.
    """
    from .primitives.base import UnsupportedFirstStepError

    magnitude = np.abs(cotangent)

    def project(j):
        cov = j.T @ cotangent @ j
        absolute = np.abs(j)
        terms = np.einsum("ba,ab->b", absolute.T @ magnitude, absolute)
        return cov, rounded(cov.diagonal(), terms, 2 * len(cotangent))

    if unregularised is None:
        return project(jacobian)
    if not np.all(np.isfinite(unregularised)):
        raise UnsupportedFirstStepError(op.kind, op, "an op whose Jacobian at eps = 0 is not finite: whether its "
                                        "gradient is carried by eps is not decided")
    _, free = project(unregularised)
    cov, real = project(jacobian)
    if np.any(free != real):
        raise UnsupportedFirstStepError(op.kind, op, "a gradient carried by its eps alone (annihilated at eps = 0 "
                                        "and not at its eps, or the reverse): its law is not derived")
    return cov, free


def _through(g: Stat, cotangent: np.ndarray, jacobian: np.ndarray, covariance: np.ndarray, zero: np.ndarray,
             shared_scale=()) -> Stat:
    """``g`` (second moments ``cotangent`` over its entries, unit mean square) through a fixed Jacobian: J^T S J, its
    ``zero`` entries (`_project_cotangent`) exactly 0. Each entry's variance v_b is a scale on it, which E|.| and the
    kurtosis carry in place of the cotangent's own entries' spread u_a (as `Stat.abs` and `Stat.kurt` read a
    covariance's diagonal): E|.| by E sqrt(v) / E sqrt(u), the kurtosis by (E v^2 / (E v)^2) / E u^2."""
    cov = covariance * np.outer(~zero, ~zero)
    u, v = np.clip(np.diag(cotangent), 0.0, None), np.clip(np.diag(cov), 0.0, None)
    ms = float(v.mean())
    common = dict(profile=None, score_rows=None, key_uses=None, shared_scale=shared_scale)
    if ms <= 0.0:
        return replace(g, rms=0.0, abs_mean=0.0, along=INDEPENDENT, lost=lost.Lost(), **common)
    moments = g.lost
    along = Along(0.0, cov / ms) if len(v) > 1 else INDEPENDENT
    if moments is not None and not moments.empty:
        left = jacobian.T * (~zero)[:, None]
        if g.profile is not None:
            left *= np.sqrt(g.profile)
        moments = lost.mapped(moments, left, None)
        if moments is not None:
            _, along = of_second(left @ g.along.second(len(u)) @ left.T, 0.0)
    out = replace(g, rms=g.rms * math.sqrt(ms), abs_mean=g.abs * float(np.sqrt(v).mean() / np.sqrt(u).mean()),
                  kurt=g.kurt * float((v * v).mean()) / ms ** 2 / float((u * u).mean()), along=along, **common)
    return out.with_lost(moments, "the latent Jacobian does not transport these lost directions")


def valued(value: np.ndarray, like: Stat, sc: StepContext, dims) -> Stat:
    """The statistics of a value (`Stat.value`): its entries' moments; across uses its fluctuation about their mean
    correlated as ``like``'s use correlation (two uses hold draws of the latent correlated by its shared part), so its
    raw correlation is m^2 + (1 - m^2) rho for its mean ratio m (`LATENT_EXCHANGEABLE`)."""
    sc.state(LATENT_EXCHANGEABLE)
    value = np.asarray(value, dtype=float).reshape(-1)
    ms = float(np.mean(value ** 2))
    _, along = of_second(np.outer(value, value), float(value.mean()))
    square = along.mean ** 2

    def raw(u):
        return square + (1.0 - square) * u
    uses = None if like.uses is None else Uses(_unit_diagonal(raw(like.uses.within)), raw(like.uses.across_matrix))
    across = None if like.rho_across is None else raw(like.rho_across)
    return Stat(math.sqrt(ms), raw(like.rho), float(np.abs(value).mean()),
                float(np.mean(value ** 4)) / ms ** 2 if ms else 3.0, across, uses, positions=like.positions,
                along=along, row=frozenset(dims), value=value, random_gram=like.random_gram)


def row_origin(i, instances, stats, ctx):
    """The instance whose output row the input instance ``i`` (None: a graph input, ``t``) carries unchanged: up through
    single-input ops of equal size whose input and output rows are both `GAUSSIAN_ROWS` (a reshape of one row)."""
    while True:
        op, _, ins = instances[i]
        if not (len(ins) == 1 and ins[0] is not None and stats[i].row == GAUSSIAN_ROWS
                and stats[ins[0]].row == GAUSSIAN_ROWS and ctx.numel(op.output.dims) == ctx.numel(op.inputs[0].dims)):
            return i
        i = ins[0]


def sources(instances, ctx, gated) -> Latent:
    """The latent's sources (`Latent`, a probe without row scales): fixed-size outputs of a parameter read from one
    input with growing dims, upstream of an instance of an op in ``gated`` (a statistic of per-use factors), each
    parameter use once."""
    upstream, stack = set(), [i for i, (op, _, _) in enumerate(instances) if any(op is g for g in gated)]
    while stack:
        for j in instances[stack.pop()][2]:
            if j is not None and j not in upstream:
                upstream.add(j)
                stack.append(j)
    found, keys, offset, fed = {}, set(), 0, {}
    for iid, (op, layer, ins) in enumerate(instances):
        growing = [t for t in op.inputs if any(d.size.powers for d in t.dims)]
        if op.param is None or iid not in upstream or any(d.size.powers for d in op.output.dims) or not growing:
            continue
        if len(growing) > 1 or (op.param.name, layer) in keys:
            raise FirstStepRefused(f"{op.param.name}: a source of the per-use latent reading several growing inputs, "
                                   "or a parameter that is two sources")
        keys.add((op.param.name, layer))
        found[iid] = offset
        offset += ctx.numel(op.output.dims)
        if (law := law_fed(growing)) is not False:
            inputs = graph_inputs(growing)
            if law is None or len(inputs) > 1 or inputs[0].encoding != ONE_HOT:
                raise FirstStepRefused(f"{op.param.name}: a source of the per-use latent fed by "
                                       f"{', '.join(f'{t.name} ({t.encoding})' for t in inputs)}: only one one-hot "
                                       "input's token law is read (`LATENT_TOKEN_ATOMS`)")
            fed[iid] = inputs[0]
    atoms, common = {}, offset
    for iid, tokens in fed.items():
        atoms[iid] = (tokens, common)
        common += ctx.numel(tokens.dims) * ctx.numel(instances[iid][0].output.dims)
    return Latent(found, offset, None, np.zeros(offset), np.zeros(common), atoms=atoms)


def _probe(instances, ctx, compose: Callable, refused):
    """The sources upstream of every gated statistic and one composition on them: each statistic refused as gated
    (`GatedStatistic`) adds the sources upstream of its op."""
    from .primitives.base import GatedStatistic, UnsupportedFirstStepError
    gated, error = [], refused
    while True:
        if any(error.op is g for g in gated):
            raise UnsupportedFirstStepError(error.op.kind, None, "per-use factors that are not functions of the "
                                            f"latent's fixed-size Gaussian sources ({error})") from error
        gated.append(error.op)
        probe = sources(instances, ctx, gated)
        if not probe.sources:
            raise error
        try:
            return probe, compose(probe)
        except GatedStatistic as again:
            error = again


def _drawn(latent: Latent, seeds, compose: Callable):
    """Scramblings of the latent (one per seed) and ``extend(replicas, points)``, which draws each replica up to
    ``points`` groups of `GROUP` per-use draws sharing a common draw, each draw a (latent, composition) pair."""
    common, own = len(latent.common), latent.size + len(latent.scales) + len(latent.picks)
    streams = [normal_stream(common + GROUP * own, seed) for seed in seeds]

    def extend(replicas, points):
        for replica, draw in zip(replicas, streams):
            for z in draw(points - len(replica) // GROUP).numpy():
                for k in range(GROUP):
                    at = replace(latent, common=z[:common], normals=z[common + k * own:][:own], shared={})
                    replica.append((at, compose(at)))
        return [d for replica in replicas for d in replica]
    return [[] for _ in streams], extend


def conditional(latents: Sequence[Latent]) -> np.ndarray:
    """The weights (groups x draws, each row summing to 1) reading a conditional expectation given each group's common
    draw c_i from every draw (`GROUP` consecutive draws a group). Draw j's source normals sqrt(rho) c_g(j) + sqrt(1 -
    rho) u_j have density given c_i proportional to exp(-|u_j + kappa (c_g(j) - c_i)|^2 / 2), kappa = sqrt(rho / (1 -
    rho)) per source entry (rho = 1, a token-fed source's included: c_g(j) = c_i only); its chi^2 scales and token picks
    do not depend on c. Weighed by the balance
    heuristic p_i(j) / sum_l p_l(j), the draws of every group give an unbiased conditional expectation (Veach's
    multiple importance sampling), normalised per row exact on constants. rho = 0 pools every draw alike; rho = 1, or
    a rho differing between call sites (None in `Latent.shared`: no one shift of u_j reproduces every site's normals),
    reads each group's own, i.i.d. given c."""
    if len(latents) % GROUP:
        raise ValueError(f"{len(latents)} draws: not whole groups of {GROUP}")
    first = latents[0]
    kappa = np.zeros(first.size)
    starts = list(first.sources.values())
    for iid, start, end in zip(first.sources, starts, starts[1:] + [first.size]):
        rho = _agreed([d.shared.get(iid) for d in latents])
        kappa[start:end] = math.inf if rho is None or rho == 1 else math.sqrt(rho / (1.0 - rho))
    groups = len(latents) // GROUP
    common = np.array([latents[i * GROUP].common[:first.size] for i in range(groups)])   # its sources' shared parts
    own = np.array([d.normals[:first.size] for d in latents])
    finite = np.isfinite(kappa)
    shifted = own[:, finite] + kappa[finite] * np.repeat(common, GROUP, axis=0)[:, finite]
    centres = kappa[finite] * common[:, finite]
    # log p_i(j) less a term of j alone (it cancels in the balance heuristic)
    log = centres @ shifted.T - 0.5 * (centres ** 2).sum(1)[:, None]
    if not finite.all():
        log = np.where(np.arange(groups)[:, None] == np.arange(len(latents)) // GROUP, log, -np.inf)
    density = np.exp(log - log.max(0))
    balance = density / density.sum(0)
    return balance / balance.sum(1, keepdims=True)


def _agreed(records) -> float | None:
    """The shared fraction every draw records alike (within `ROUNDING`); None where one varies, or misses it."""
    first = records[0]
    return first if None not in records and all(abs(r - first) <= ROUNDING for r in records) else None


def conditioned(model, instances, compose: Callable, refused: Exception):
    """The composition conditioned on the latent, its laws mixed over every draw and each gain's relative interval
    half-width over the scramblings (`_quadrature`): (composition, laws, errors). ``compose(latent)``: one composition
    (`step_constants`). The points double on pilot scramblings until every error is within `PILOT` of `HALF_WIDTH`;
    the laws and errors are then read once on as many fresh ones (the stopping rule biases its own errors low), which
    decide: above `HALF_WIDTH` refused."""
    import torch
    threads = torch.get_num_threads()
    torch.set_num_threads(1)                # the executed ops are tiny: a thread pool only adds its overhead
    try:
        probe, first = _probe(instances, model.ctx, compose, refused)
        _unconfined([first])
        for key, entry in first.entries.items():
            if not entry.transform.entrywise:
                raise FirstStepRefused(f"{key[0]}: a step that is not entrywise ({entry.transform.name}) on a gradient "
                                       "law mixed over the latent's draws (its covariance along fixed axes not "
                                       "carried)")
        scales = {origin: probe.size + k for k, origin in enumerate(sorted(probe.wanted, key=str))}
        tokens = sorted({t.name for t, _ in probe.atoms.values()})
        latent = replace(probe, scales=scales, wanted=frozenset(probe.wanted),
                         picks={name: probe.size + len(scales) + k for k, name in enumerate(tokens)})
        replicas, extend = _drawn(latent, range(REPLICAS), compose)
        points = POINTS
        while True:
            extend(replicas, points)
            held, laws, errors = _quadrature(replicas)
            if _within(errors, PILOT * HALF_WIDTH) or points >= MAX_POINTS:
                break
            points *= 2
        if _within(errors):
            draws, held, laws, errors = _fresh(latent, REPLICAS, points, compose)
    finally:
        torch.set_num_threads(threads)
    if not _within(errors):
        worst = next(key for key, e in errors.items() if not e <= HALF_WIDTH)
        raise FirstStepRefused(f"{worst[0]}: the latent quadrature's {CONFIDENCE:.0%} interval half-width "
                               f"{errors[worst]:.3g} (relative) at {REPLICAS} x {points} draw groups exceeds "
                               f"{HALF_WIDTH}")
    first = draws[0]
    for c in draws:
        for assumption in c.sc.stated:
            first.sc.state(assumption)
        for reason, sites in c.sc.lost_drops.items():
            first.sc.lost_drops.setdefault(reason, set()).update(sites)
    first.sc.state(LATENT_QUADRATURE)
    first.sc.state(LATENT_DRAWN_MEANS)

    def mean(f) -> float:
        return float(np.mean([f(c) for c in draws]))

    # each use's step at every draw, weighted by its gradient energy there, for the function-space readings
    entries = {key: replace(samples[0], law=laws[key],
                            draws=tuple(zip(_energy_shares([e.law for e in samples]), samples)),
                            **{f: float(np.mean([getattr(e, f) for e in samples]))
                               for f in ("jacobian", "share", "logit_moment")})
               for key, samples in held.items()}
    def over_draws(f, read):        # a statistic refused at any draw (one reaching no use) stays refused
        values = [read(c) for c in draws]
        return next((v for v in values if isinstance(v, Refusal)), None) or f(values)
    forward = {name: [over_draws(mixed_stat, lambda c, n=name, i=i: c.forward[n][i]) for i in range(len(stats))]
               for name, stats in first.forward.items()}
    backward = {name: [over_draws(lambda v: float(np.mean(v)), lambda c, n=name, i=i: c.backward[n][i])
                       for i in range(len(values))]
                for name, values in first.backward.items()}
    composed = replace(first, forward=forward, backward=backward, entries=entries, loss_ms=mean(lambda c: c.loss_ms))
    return composed, laws, errors


def _fresh(latent, start: int, points: int, compose: Callable) -> tuple:
    """`REPLICAS` scramblings from seed ``start`` at ``points`` groups each: (draws, *`_quadrature`)."""
    replicas, extend = _drawn(latent, range(start, start + REPLICAS), compose)
    draws = [c for _, c in extend(replicas, points)]
    return (draws, *_quadrature(replicas))


def _unconfined(compositions) -> None:
    """Raise the first use refused in any of ``compositions``: a statistic's refusal is not confined under the latent,
    whose mixture reads every use at every draw (a transform's refusal, on the mixed law, stays its use's alone)."""
    if refused := next((error for c in compositions for error in c.refused.values()), None):
        raise refused


def _within(errors: dict, tolerance: float | None = None) -> bool:
    """Every error within ``tolerance`` (default `HALF_WIDTH`; a NaN is not)."""
    return all(e <= (HALF_WIDTH if tolerance is None else tolerance) for e in errors.values())


def _entries(draws) -> dict:
    """Keep uses present at every draw and resolve partial zeros at the composition's rounding scale; a use refused
    at any draw refuses (`_unconfined`)."""
    _unconfined(draws)
    keys = dict.fromkeys(key for c in draws for key in c.entries)
    partial = {key for key in keys if any(key not in c.entries for c in draws)}
    if partial:
        for c in draws:
            present = partial & c.entries.keys()
            if not present:
                continue
            gains = {key: abs(e.step(key, e.law, c.sc).gain) for key, e in c.entries.items()}
            if not all(math.isfinite(g) for g in gains.values()):
                raise FirstStepRefused(f"a gain over the latent's draws is not finite: {gains}")
            resolution = sum(PREDICTED_ZERO * g for g in gains.values())
            for key in present:
                if gains[key] > resolution:
                    raise FirstStepRefused(f"{key[0]}: a gradient that vanishes at some of the latent's draws only")
        draws[0].sc.state(LATENT_ROUNDING)
    entries = {}
    for key in keys:
        if key in partial:
            entry = next(c.entries[key] for c in draws if key in c.entries)
            law = entry.law
            cols = tuple(Column(c.count, 0.0, 0.0, 0.0) for c in law.columns)
            zero = GradientLaw(law.rows, cols, law.multiplier, Stat(0.0, along=INDEPENDENT), law.uses, law.matrix,
                               stored_rms=law.stored_rms)
            entries[key] = [replace(entry, law=zero, jacobian=0.0)] * len(draws)
        else:
            entries[key] = [c.entries[key] for c in draws]
    return entries


def _energy_shares(laws: Sequence[GradientLaw]) -> np.ndarray:
    """Each draw's share of the gradient energy E ||G||_F^2 (alike where every draw's is 0: nothing to weigh)."""
    energy = np.array([law.grad_f2() for law in laws])
    return energy / energy.sum() if energy.any() else np.full(len(laws), 1.0 / len(laws))


def _laws(held: dict, latents: Sequence[Latent], sc: StepContext) -> dict:
    """Each parameter use's law mixed over its draws ``held`` (`_entries`), given the ``latents``' common draws."""
    weights = conditional(latents)
    return {key: mixed_law([e.law for e in samples], weights, sc=sc) for key, samples in held.items()}


def _quadrature(replicas) -> tuple[dict, dict, dict]:
    """Each parameter use's draws (`_entries`, read once over every replica's draws) and law mixed over them, and the
    relative half-width of its gain's t-interval (`CONFIDENCE`, ``len(replicas) - 1`` degrees of freedom) over the
    replicas' own gains, independent scramblings (against the total gain for a gain below `NEGLIGIBLE` of it)."""
    draws = [d for replica in replicas for d in replica]
    latents = [at for at, _ in draws]
    sc = draws[0][1].sc
    held = _entries([c for _, c in draws])
    laws = _laws(held, latents, sc)

    def gain(key, mixed):
        return held[key][0].response(mixed, sc)[0].gain
    pooled = {key: gain(key, mixed) for key, mixed in laws.items()}
    if not all(math.isfinite(g) for g in pooled.values()):
        raise FirstStepRefused(f"a gain over the latent's draws is not finite: {pooled}")
    total = sum(abs(g) for g in pooled.values())
    width = stdtrit(len(replicas) - 1, (1.0 + CONFIDENCE) / 2.0) / math.sqrt(len(replicas))
    bounds = np.cumsum([0, *map(len, replicas)])
    own = [_laws({key: samples[a:b] for key, samples in held.items()}, latents[a:b], sc)
           for a, b in zip(bounds, bounds[1:])]
    errors = {}
    for key in laws:
        gains = [gain(key, replica[key]) for replica in own]
        scale = max(abs(pooled[key]), NEGLIGIBLE * total)
        errors[key] = width * float(np.std(gains, ddof=1)) / scale if scale > 0 else 0.0
    return held, laws, errors


def mixed_law(laws: Sequence[GradientLaw], weights: np.ndarray, *, sc: StepContext | None = None) -> GradientLaw:
    """One gradient law of K uses from its law at each draw; ``weights`` (common draws x draws, `conditional`) read a
    conditional expectation given each common draw c. A dense input's uses given c: i.i.d. energies of mean m, their
    coherent excess (K_eff - K at each draw) at the amplitude product E[s|c]^2 (`_amplitude_square`), so E ||G||_F^2
    carries K m + excess and E|G_ij| is sqrt(2/pi) E_c E[sqrt(S) | c] (`_root`, `CONDITIONAL_ENERGY`); one use or a
    lookup's columns, the draws' mean. The population mean's spread is Var(E[m|c]) + E[Var(m|c)] / K
    (`MIXED_POPULATION`). The coherence's ratios and the input correlation are the draws' weighted by their gradient
    energy (`_blend`, `_energy_shares`): exact for what reads them linearly; the function-space readings average over
    the draws themselves (`ParamStep.drawn`). ``sc`` records what the mix states."""
    first = laws[0]

    def structure(law):
        c = law.coherence
        return (law.rows, law.row_repeats, law.multiplier, law.uses, law.matrix, law.dense, law.stored_rms, c is None,
                None if c is None else c.batch, tuple(col.count for col in law.columns))
    if weights.shape[1] != len(laws) or any(
            structure(law) != structure(first) or not _same(law.delta.profile, first.delta.profile) for law in laws):
        raise FirstStepRefused("gradient laws over the latent's draw groups of different structure or signal profile")

    def mean(f) -> float:
        return float(np.mean([f(law) for law in laws]))
    deltas, xs = [law.delta for law in laws], [law.x for law in laws]
    signal_ms = mean(lambda law: law.delta.rms ** 2)
    base = np.array([law.delta_ms * sum(c.count * c.energy for c in law.columns) for law in laws])
    uses = np.array([law.effective_uses for law in laws])
    effective = float(np.sum(base * uses) / np.sum(base)) if base.any() else first.uses
    x, root = None, None
    if first.x is not None:
        x_ms = mean(lambda law: law.x.rms ** 2)
        x = replace(first.x, rms=math.sqrt(x_ms), abs_mean=mean(lambda law: law.x.abs),
                    kurt=mean(lambda law: law.x.rms ** 4 * law.x.kurt) / x_ms ** 2 if x_ms else 3.0,
                    along=_common(xs))
    if x is not None and first.uses > 1:
        k = first.uses
        spread = [_rows(law) for law in laws]
        rows = np.array([np.broadcast_to(r, max(map(len, spread))) for r in spread])
        energy = np.array([law.delta.rms ** 2 * law.x.rms ** 2 for law in laws])[:, None] * rows   # draws x rows
        # a row's w^2 over w's square: the input's kurtosis times the signal's beyond its rows' spread (Gaussian: 1)
        fourth = energy ** 2 * np.array([law.x.kurt * law.delta.kurt / 3.0 / np.mean(r ** 2)
                                         for law, r in zip(laws, rows)])[:, None]
        e1 = float(energy.mean())
        rms = math.sqrt(e1 / x.rms ** 2) if x.rms else 0.0
        if e1:          # in units of the mean energy (a vanishing one would underflow its square)
            if sc is not None:
                sc.state(CONDITIONAL_ENERGY)
                sc.state(LATENT_JACKKNIFE)
            energy, fourth = energy / e1, fourth / e1 / e1
            root = _root(weights, energy, fourth, uses - k, k)
            m = weights @ energy
            coherent = _coherent(m, weights @ ((uses - k)[:, None] * energy), weights @ np.sqrt(energy),
                                 (weights ** 2).sum(1, keepdims=True))
            # uses that cancel exactly at every draw (`GradientLaw.nonzero`) cancel in the mix too
            effective = 0.0 if not uses.any() else k + float(np.mean(coherent))
        delta = replace(first.delta, rms=rms,
                        abs_mean=mean(lambda law: law.delta.abs * law.x.rms) / x.rms if x.rms else 0.0,
                        kurt=3.0 * float(fourth.mean()) / x.kurt if e1 else 3.0, along=_common(deltas))
        roots = [math.sqrt(e1) * (root or 0.0) / rms if rms else 0.0] * len(first.columns)
    else:
        rms = math.sqrt(signal_ms)
        abs_mean = mean(lambda law: law.delta.abs)
        delta = replace(first.delta, rms=rms, abs_mean=abs_mean,
                        kurt=mean(lambda law: law.delta.rms ** 4 * law.delta.kurt) / signal_ms ** 2 if rms else 3.0,
                        along=_common(deltas))
        if x is None:
            roots = [mean(lambda law, c=c: law.delta.rms * law.columns[c].root) / rms if rms else 0.0
                     for c in range(len(first.columns))]
        else:
            roots = [mean(lambda law, c=c: law.delta.abs * law.columns[c].root) / abs_mean if abs_mean else 0.0
                     for c in range(len(first.columns))]
    columns = tuple(Column(col.count, mean(lambda law, c=c: law.delta.rms ** 2 * law.columns[c].energy) / rms ** 2
                           if rms else 0.0, root_c, mean(lambda law, c=c: law.columns[c].active))
                    for c, (col, root_c) in enumerate(zip(first.columns, roots)))
    # copies share a draw: across positions the population mean's variance is Var(E[m|c]) + E[Var(m|c)] / K
    populations = np.array([law.mean for law in laws])
    given = weights @ populations
    within = np.maximum(weights @ populations ** 2 - given ** 2, 0.0)
    population = float(given.mean())
    spread = float(given.var() + within.mean() / max(1.0, first.uses / first.copies))
    spread += mean(lambda law: law.mean_sd ** 2)
    if sc is not None and (population or spread):
        sc.state(MIXED_POPULATION)
    shares = _energy_shares(laws)
    coherence = None if first.coherence is None else Coherence(**{
        f.name: _blend([getattr(law.coherence, f.name) for law in laws], shares) for f in fields(Coherence)
        if f.name not in ("effective_uses", "batch", "rounded")}, effective_uses=effective / first.copies,
        batch=first.coherence.batch, rounded=any(law.coherence.rounded for law in laws))
    return replace(first, columns=columns, delta=delta, x=x, mean=population, mean_sd=math.sqrt(max(spread, 0.0)),
                   corr=_blend([law.corr for law in laws], shares), coherence=coherence, root=root)


def _blend(values: Sequence, weights: np.ndarray):
    """The draws' ``values`` (numbers, arrays, `Uses`, `Block`, `Template`) averaged with ``weights``, by field."""
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise FirstStepRefused("a use structure the latent's draws carry at some draws only")
    head = values[0]
    if isinstance(head, Uses):
        return Uses(*(_blend([getattr(v, f.name) for v in values], weights) for f in fields(Uses)))
    if isinstance(head, Template):      # its decided trace is linear in the weights: blended alike
        return Template(*(_blend([getattr(v, f.name) for v in values], weights) for f in fields(Template)))
    if isinstance(head, Block):
        return Block(_blend([v.e for v in values], weights), _blend([v.f for v in values], weights), head.batch)
    out = sum(w * np.asarray(v, dtype=float) for w, v in zip(weights, values))
    return float(out) if np.ndim(out) == 0 else out


def _amplitude_square(mean: np.ndarray, energy: np.ndarray, q: np.ndarray) -> np.ndarray:
    """E[s|c]^2 from the conditional means of the amplitude s and the energy s^2 under weights of square sum q: the
    mean's square less its variance q (energy - mean^2) / (1 - q), energy - mean^2 clipped at its rounding below 0
    (for equal weights the mean product of two distinct draws, unbiased); a reading of one draw (q = 1, a weight
    underflowing the others') has no per-use spread to read: its square."""
    spread = np.maximum(energy - mean ** 2, 0.0)
    return mean ** 2 - np.where(q < 1.0, q * spread / np.where(q < 1.0, 1.0 - q, 1.0), 0.0)


def _coherent(m: np.ndarray, excess: np.ndarray, amplitude: np.ndarray, q: np.ndarray) -> np.ndarray:
    """The coherent excess energy given c: the draws' K_eff - K weighted by their energy (``excess``: the conditional
    mean of (K_eff - K) s^2) at the amplitude product (`_amplitude_square`)."""
    ratio = np.where(m > 0, excess / np.where(m > 0, m, 1.0), 0.0)
    return ratio * _amplitude_square(amplitude, m, q)


def _gamma_root(k: float, m: np.ndarray, fourth: np.ndarray, coherent: np.ndarray) -> np.ndarray:
    """E[sqrt(S) | c] over the rows (last axis) from the conditional mean energy m, fourth moment and coherent excess:
    S's mean V = K m + coherent, Gamma-matched as `gamma_root_var` matches K_eff uses: V / m uses of energy m and
    relative variance nu, sqrt(m) gamma_root_var(V / m, nu)."""
    # an amplitude product read from finitely many draws can exceed m: an excess near -K then leaves V below 0
    variance = np.maximum(k * m + coherent, 0.0)
    live = m > 1e-100           # energies in units of their mean: a row below this has no energy to read
    # nu capped where a row's energy sits in one draw (nu -> inf): its shape then ~0, as is its root
    nu = np.clip(np.where(live, fourth / np.where(live, m, 1.0) ** 2 - 1.0, 0.0), 0.0, 1e12)
    # gamma_root_var(s nu, nu) / sqrt(s nu) = `gamma_ratio`(s), s = V / (m nu); 1 for nu = 0 (s capped where 1 - 1 /
    # (8 s) is 1 to rounding)
    shape = np.clip(variance / np.where(live, m, 1.0) / np.maximum(nu, 1e-300), 1e-300, 1e100)
    return np.mean(np.where(variance > 0, np.sqrt(variance) * gamma_ratio(shape), 0.0), axis=-1)


def _root(weights: np.ndarray, energy: np.ndarray, fourth: np.ndarray, excess: np.ndarray, k: float) -> float:
    """E_c E[sqrt(S) | c] from the draws' energies, fourth moments (draws x rows) and K_eff - K (``excess``): each
    common draw's `_gamma_root` of the ``weights``' conditional means, less its weighted jackknife bias sum_j c_j
    (theta_-j - theta) (theta_-j: draw j deleted, the others' weights renormalised). c_j = kappa (1 - w_j) cancels
    the linear term, and kappa = q / sum_j w_j^2 (1 - 2 w_j + q) / (1 - w_j) (q = sum_j w_j^2) matches the delta
    method's bias q theta'' var / 2 for i.i.d. draws, only approximately for balance-pooled draws of other groups;
    equal weights give the standard jackknife (c_j = (n - 1) / n)."""
    values = np.stack([energy, fourth, excess[:, None] * energy, np.sqrt(energy)])     # read x draws x rows

    def theta(sums, q):
        m, f, x, a = sums
        return _gamma_root(k, m, f, _coherent(m, x, a, q))
    total = 0.0
    for w in weights:
        sums = np.einsum("j,vjr->vr", w, values)
        q = float(w @ w)
        reading = float(theta(sums, q))
        live = (w > 0) & (w < 1)
        if q < 1.0 and live.any():
            wj = w[live][:, None]
            deleted = (sums[:, None] - wj * values[:, live]) / (1.0 - wj)        # read x deleted draws x rows
            spread = (q - wj ** 2) / (1.0 - wj) ** 2
            share = w[live] ** 2 * (1.0 - 2.0 * w[live] + q) / (1.0 - w[live])
            c = q / share.sum() * (1.0 - w[live])
            reading -= float(c @ (theta(deleted, spread) - reading))
        total += reading
    return total / len(weights)


def _rows(law: GradientLaw) -> np.ndarray:
    """The distinct fixed-axis signal rows' mean squares, with equal repetitions omitted."""
    along = law.delta.along
    if law.delta.rms == 0.0:        # no signal: its energy is 0 whatever its rows' spread
        return np.ones(1)
    if along is None or (along.cov is not None and along.mean is None):
        raise FirstStepRefused("a gradient law over the latent's draws whose signal's second moments along its rows "
                               "are not derived")
    if along.cov is None:
        return np.ones(1)
    size = len(along.cov)
    if size != 1 and size * law.row_repeats != law.rows:
        raise FirstStepRefused(f"a gradient law of {law.rows} rows whose signal's along covers {size}")
    spread = np.diag(law.delta.stored_second(size))
    if spread.min() < -1e-12 * np.abs(spread).max():
        raise FirstStepRefused(f"a signal's row mean square {spread.min():.3g} below 0 beyond rounding")
    return np.clip(spread, 0.0, None)       # mean squares: below 0 only by their rounding (refused beyond it above)


def _same(a, b) -> bool:
    return (a is None) == (b is None) and (a is None or np.array_equal(a, b))


def _common(stats: Sequence[Stat]) -> Along | None:
    """The stats' shared `Stat.along`; None where the draws' differ."""
    first = stats[0].along
    if first is None or any(s.along is None or s.along.mean != first.mean or not _same(s.along.cov, first.cov)
                            for s in stats):
        return None
    return first


def mixed_stat(stats: Sequence[Stat]) -> Stat:
    """A tensor's statistics over the latent's draws: its mean square, mean absolute value, fourth moment and second
    moments along fixed axes averaged (the latter where every draw derives them)."""
    first = stats[0]
    ms = float(np.mean([s.rms ** 2 for s in stats]))
    if ms == 0.0:
        return replace(first, value=None)
    along = None
    if all(s.along is not None and s.along.mean is not None for s in stats):
        size = max(1 if s.along.cov is None else len(s.along.cov) for s in stats)
        second = np.mean([s.rms ** 2 * s.along.second(size) for s in stats], axis=0)
        along = of_second(second, float(np.mean([s.rms * s.along.mean for s in stats])))[1]
    return replace(first, rms=math.sqrt(ms), abs_mean=float(np.mean([s.abs for s in stats])),
                   kurt=float(np.mean([s.rms ** 4 * s.kurt for s in stats])) / ms ** 2, along=along, value=None)
