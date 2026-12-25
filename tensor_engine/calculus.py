"""Optimizer calculus: an optimizer is a transform Q of the gradient; its rules follow from Q.

For a matrix with stored gradient entries of scale g (rank-one-like, G = delta x^T, as a step on
O(1) examples produces; Qiu et al. 2025, "Hyperparameter transfer enables consistent gains of
matrix-preconditioned optimizers"), each primitive says
  * ``entry``: the entry scale of Q(G) (one unit of lr), from which lr = (stored update size) - entry;
  * ``eps``: the scale of the quantity its damping is added to (damping must track it);
  * ``structure``: how Q(G) acts on inputs (`rules.update_gains`), which the derivation uses;
  * ``keeps_sign``: whether the first step on one sample's rank-one gradient has the sign of -G entry by entry (the
    readout-coherence sign argument, `provenance.coherent_readouts`).
Exponents throughout; ||G||_F = g + (fan_in + fan_out)/2, and Shampoo's eigenvalue lambda = ||G||_F^2.
Momentum and EMAs change no exponents.

A transform owns everything about its optimizer, so supporting an optimizer is one `Transform` subclass (or a
`Wrapper` of another): its exponents (above), its step and damping over its states (`grades`), and the declarations
and hooks `Transform` documents (assumptions, vector and per-geometry forms, execution, its steps' filter and
the Tensor Programs limit).

`Chain` turns a transform into an engine optimizer descriptor; SGD, ADAM, MUON, ... are chains. An
`Assignment` (data) gives parameters a chain and, optionally, a `Manifold` (a fixed-radius sphere) by predicates on
their geometry (`param_geometry`: fans' growth, input norm): the hypersphere optimizers (HyperP, nGPT; presets in
`geometry.py`). `Sphere(direction, edge, ...)` builds the common assignment.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import math
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from typing import TYPE_CHECKING, Callable
from .assumptions import (ATTAINED_STEP_MAGNITUDE, BALANCED_EXPOSURE, CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, Choice,
                          Deduplicated, EIGENBASIS_DIAGONAL_GRADIENT, ExactRank, FLAT_GRADIENT_SPECTRUM, FLAT_SPECTRUM,
                          Monotonicity, NONZERO_SIGN_ARGUMENTS, ROUTED_SELECTION, SPECTRUM_SIZED_EPS, Stated,
                          Structure)


from . import certified, core
from ._scalar import full_rank_rms_width
from .capture import Law
from .checks import Passed
from .crossover import BaseCount, Crossover
from .claims import (ADAM_DAMPING, ADAM_FIRST_STEP_PAIRING, ADAM_SDE_CENTRING, ADAM_SDE_CROSS_COVARIANCE,
                     ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE, ADAM_SDE_EMA_LINEAR_RESPONSE,
                     ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE, ADAM_SDE_EMA_NEG_MOMENT, ADAM_SDE_EXECUTED_TIE,
                     ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_LIMIT_CLASSES, ADAM_SDE_LIMIT_COLUMN_SUMS,
                     ADAM_SDE_LIMIT_DECAY, ADAM_SDE_LINEAR_RESPONSE, ADAM_SDE_LINEAR_RESPONSE_UNIFORM,
                     ADAM_SDE_NEG_MOMENT, ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SUSCEPTIBILITY,
                     ADAM_SDE_SUSCEPTIBILITY_BOUNDS, ADAM_SDE_VAR_M_LOWER, ADAM_STEP_BOUND, SHAMPOO_STEP_BOUND, FLAT_SINGULAR_VALUE,
                     GRAFT_NORM, GRAM_EIGENVALUE, KRONECKER_DAMPING, KRONECKER_RANK_ONE, KRONECKER_SINGULAR_MAP,
                     ORTHOGONAL_DAMPING, ORTHOGONAL_FULL_RANK_RMS, POWER_DIRECTION_BOUND,
                     ROTATED_DAMPING, SGD_MOMENTUM, SIGN_STEP, SPECTRAL_ENTRY_SCALE, STEP_BOUND, ENTRY_FROBENIUS,
                     WEIGHT_DECAY_EQUILIBRIUM)
from .claims.core import BetaHypothesis, Claim, claims_used
from .damped import consumed, reused
from .errors import DerivationError, FirstStepRefused, LimitRefusal, UnsupportedMeasurementError, reraise_prefixed
from .exponents import ONE, Mono, Scale, frac, is_mono, mono_min, ray_label, witness
from .grades import Expression, Formed, Grade, Homogeneity, Norm, State
from .gradient_spectrum import GAUSSIAN_GRADIENT, spread_exponent
from .intervals import INF, ONE as DECIMAL_ONE, I, exp, ln_bounds
from .lag_enclosure import LagLift, float_bound, meetings
from .linear_filter import Filter
from .newton_schulz import Orthogonaliser
from .param_geometry import (UNRECORDED, ParamGeometry, both_fans_grow, fixed_fan_in, is_matrix, is_vector,
                             use_terms)
from .symbolic_betas import Gaps
from .unit_ball import UnitBall
from .working_precision import working_dtype

if TYPE_CHECKING:
    from .solve import ParamResult
    from .step_constants import StepResponse


class Optimizer:
    """Maps a desired effective update size to a learning rate.

    ``stored_update`` is the entry scale of the change of the *stored* parameter,
    which must equal mu - alpha. ``stored_grad`` is the entry scale of the gradient
    w.r.t. the stored parameter: alpha + (gradient w.r.t. effective parameter).
    Per-parameter methods take the parameter's geometry (`param_geometry`; a `ParamResult` carries it as
    ``r.geometry``).
    """
    name = "optimizer"
    rests_on: tuple = ()        # what the descriptor itself rests on (`resting_on`), stated for every parameter

    def resting_on(self, *stated) -> Optimizer:
        """This optimizer resting on ``stated`` too (a step read from a torch optimizer: its reading's premise)."""
        out = copy.copy(self)
        out.rests_on = self.rests_on + stated
        return out

    def __eq__(self, other) -> bool:
        """The same descriptor: its type and settings (a copy is the optimizer it copies)."""
        return isinstance(other, Optimizer) and self._descriptor() == other._descriptor()

    def __hash__(self) -> int:
        return hash((type(self).__qualname__, self.name))

    def __repr__(self) -> str:
        """Its descriptor, so equal optimizers (a copy) print alike."""
        return f"{type(self).__qualname__}({', '.join(f'{k}={v!r}' for k, v in vars(self).items())})"

    def _descriptor(self) -> tuple:
        return type(self).__module__, type(self).__qualname__, vars(self)

    def transform_for(self, param, geometry: ParamGeometry) -> Transform:
        """The transform this parameter's updates run."""
        raise NotImplementedError

    def manifold_for(self, param, geometry: ParamGeometry) -> Constraint | None:
        """The manifold this parameter is kept on (None: unconstrained)."""
        return None

    def with_settings(self, moving: bool = False, **settings) -> Optimizer:
        """This optimizer with ``settings`` reaching every transform it runs (`calculus.with_settings`): e.g. a preset
        with ``rank="auto"``, its rank read off the declared counts (a conformance measurement's) instead of its
        default "full". A transform without such a field (no ``rank``: Adam) is left as it is."""
        raise NotImplementedError

    def with_settings_for(self, param, geometry: ParamGeometry, moving: bool = False, **settings) -> Optimizer:
        """Change only the branch selected for this parameter; other branches need not support the control."""
        raise NotImplementedError

    def first_steps(self) -> Optimizer:
        """This optimizer with every transform at the map its first steps run (`Transform.first_step_transform`):
        itself where each runs its steady one."""
        return self

    def first_step_probe(self) -> Optimizer:
        """This optimizer read at one measured first step (`bounds.rank_one_lifts`): a declared rank one is checked at
        the base counts only (`check_rank_one`), not along the axes its counts grow on."""
        raise NotImplementedError

    def structure_for(self, param, geometry: ParamGeometry) -> str:
        """Update structure of this parameter's updates (see `rules.update_gains`)."""
        raise NotImplementedError

    def rank_for(self, param, geometry: ParamGeometry) -> Mono | None:
        """Cap R on the rank of this parameter's "flat" updates (None: R >= every fan)."""
        return None

    def rank_reading(self, param, geometry: ParamGeometry) -> RankReading | None:
        """The rank reading this parameter's transform rests on (`Transform.rank_reading`; None: none)."""
        return None

    def first_step_reads_counts(self, param, geometry: ParamGeometry) -> bool:
        """Whether its first step's entry (`step_entry` with ``first``) reads the declared counts (`step_one_rank`)."""
        return False

    def noise_powers(self, param, geometry: ParamGeometry) -> tuple:
        """(e, p) for the batch/duration rules (`sde.schedule`): the update ~ g^e, and the damping is added
        to a quantity ~ g^p (None: no damping)."""
        raise NotImplementedError

    def sized_by_peak(self, param, geometry: ParamGeometry) -> bool:
        """Whether the step grows with the gradient (``noise_powers`` degree above 0, SGD), so the largest gradient of
        the run sizes it (`ParamResult.grad_peak`); a normalised one is sized at the training scale."""
        return self.noise_powers(param, geometry)[0] > 0

    def step_gradient(self, r) -> Scale:
        """The gradient entry scale ``r``'s step is sized by: its peak where `sized_by_peak` and one is derived
        (`onset.peak_gradients`, under `GradientScale.TRAINING`), else its gradient."""
        return r.grad_peak if r.grad_peak is not None and self.sized_by_peak(r.param, r.geometry) else r.grad

    def normalises_after_filter(self, param, geometry: ParamGeometry) -> bool:
        """Whether this parameter's transform normalises its momentum-filtered gradient."""
        return False

    def second_moment_sized(self, param, geometry: ParamGeometry) -> bool:
        """Whether a running second moment sets the step size."""
        return False

    def memory_class_for(self, param, geometry: ParamGeometry) -> MemoryClass:
        return self.transform_for(param, geometry).memory_class

    def memory_clocks_for(self, param, geometry: ParamGeometry) -> MemoryClocks | None:
        """Declared scaling of this update's moment clocks, or its memory-class default."""
        return None

    def gradient_coupled_l2_for(self, param, geometry: ParamGeometry) -> bool:
        """Whether L2 is added to the gradient before this update transform."""
        return False

    def second_moment_statistics_for(self, param, geometry: ParamGeometry) -> tuple[MomentStatistic, ...] | str:
        """Stored statistics of this parameter's transform input, including optimizer preprocessing."""
        statistics = self.transform_for(param, geometry).second_moment_statistics(geometry)
        if statistics and self.gradient_coupled_l2_for(param, geometry):
            return ("coupled-l2-statistic: moments read g + lambda W, whose joint entry scale, support and law "
                    "are not derived from the data gradient")
        if statistics and not isinstance(statistics, str) and geometry.gradient_support not in ("full", "columns"):
            return ("gradient-support-statistic: no primitive-declared full or column support; "
                    "the stored statistic's support and scale are not derived")
        return statistics

    def coupled_l2_decay(self, param, geometry: ParamGeometry) -> float | None:
        """The base L2 lambda coupled into this parameter's gradient, where the descriptor declares it (None: not
        declared, or no coupled L2)."""
        return None

    def steps_at_zero_gradient(self, param, geometry: ParamGeometry) -> bool:
        """Whether a nonzero parameter moves on an exactly zero gradient by a full step: a declared lambda > 0 coupled
        into the gradient of a step not linear in it, which normalises lambda W alone to an lr-sized step (`onset`'s
        ``stepping``). An undeclared lambda decides nothing: `ZERO_PRODUCTS` states the coupled case."""
        decay = self.coupled_l2_decay(param, geometry)
        return decay is not None and decay > 0 and not self.gradient_linear(param, geometry)

    def gradient_linear(self, param, geometry: ParamGeometry) -> bool:
        """Whether a gradient residue ~u moves the weight by O(u lr) (`Transform.linear`): through a raw sphere or
        Stiefel retraction linearly to first order, through a spectral ball's projection 1-Lipschitz (not linear: the
        ball's boundary is active from init; `seeded.coupling` rejects manifolds itself). A normalised step rescales it
        to lr * radius, whatever the gradient's size."""
        manifold = self.manifold_for(param, geometry)
        return self.transform_for(param, geometry).linear and (manifold is None or manifold.step == ManifoldStep.RAW)

    def homogeneity_for(self, param, geometry: ParamGeometry) -> Homogeneity | None:
        """How this parameter's executed step scales (`Transform.homogeneity`); None on a manifold (its radius is fixed)
        or under gradient-coupled L2 (the weight joins the gradient)."""
        if self.manifold_for(param, geometry) is not None or self.gradient_coupled_l2_for(param, geometry):
            return None
        return self.transform_for(param, geometry).homogeneity

    def records_for(self, param, geometry: ParamGeometry) -> tuple[Expression, tuple[Expression, ...] | None]:
        """This parameter's executed step per unit lr and the quantities its eps is added to (None: undamped), read off
        one resolved transform (`Transform.output`, ``damping``: the damped quantities are nodes of that step)."""
        transform = self.transform_for(param, geometry)
        return transform.output, transform.damping

    def rule_data_for(self, param, geometry: ParamGeometry) -> TransformRuleData:
        transform = self.transform_for(param, geometry)
        output, damping = self.records_for(param, geometry)
        return transform_rule_data(
            transform,
            memory_class=self.memory_class_for(param, geometry),
            output=output,
            damping=damping,
            second_moment_sized=self.second_moment_sized(param, geometry),
            memory_clocks=self.memory_clocks_for(param, geometry),
        )

    def below_damping_degree(self, param, geometry: ParamGeometry) -> int | None:
        raise NotImplementedError(f"{type(self).__name__} does not select a below-damping transform rule")

    def capture_kept(self, param, geometry: ParamGeometry) -> bool:
        """Whether this parameter's executed step is its transform's, which a certified capture describes (not where a
        constraint changes it, `Constraint.keeps_row_space`)."""
        return True

    def column_response(self, param, geometry: ParamGeometry) -> int | None:
        """c: the executed step's column j scales with its input's column j as x_j^c. 1: an entrywise step a positive
        multiple of its filtered gradient (SGD); 0: an entrywise step that is Sign(G) on a rank-one gradient (Adam,
        Lion: each entry normalised by its own history). Adam's 0 holds per column for a gradient of any rank (scale
        invariance), broken only by eps, so it is read at the attained magnitude (`ATTAINED_STEP_MAGNITUDE`). None: not declared (a
        spectral step whitens its input as far as its rank reaches; a constraint leaving the row space)."""
        transform = self.transform_for(param, geometry)
        if not (transform.entrywise and self.capture_kept(param, geometry)):
            return None
        return {OneUseDirection.GRADIENT: 1, OneUseDirection.SIGN: 0}.get(transform.one_use_direction)

    def matched_memory(self, param, geometry: ParamGeometry) -> bool:
        """Whether this parameter's transform has matched memory (`Transform.matched_memory`)."""
        return self.transform_for(param, geometry).matched_memory()

    def keeps_damping(self, param, geometry: ParamGeometry) -> bool:
        """Whether this parameter's executed step keeps its transform's damping (not where a constraint drops it,
        `Constraint.undamped`)."""
        return True

    def assumptions_for(self, param, geometry: ParamGeometry) -> tuple:
        """Assumptions of the complete update selected for this parameter."""
        transform = self.transform_for(param, geometry)
        assumptions = transform.assumes
        if not self.capture_kept(param, geometry):
            assumptions = uncertified_capture(assumptions)
        if transform.needs_attained_step and self.keeps_damping(param, geometry):
            assumptions += (ATTAINED_STEP_MAGNITUDE,)
        degree, damping = self.noise_powers(param, geometry)
        if degree < 0:      # largest at the smallest gradient: only its damping caps it
            if damping is None:
                raise DerivationError(f"optimizer {self.name}: an undamped step of gradient degree {degree} grows "
                                      "without bound as the gradient vanishes")
            assumptions += (FALLING_STEP,)
            if self.memory_class_for(param, geometry) is MemoryClass.HYBRID:
                assumptions += (HYBRID_FALLING_STEP,)
        if self.normalises_after_filter(param, geometry):
            assumptions += (POST_FILTER_NORMALISATION_MEMORY,)
        reading = self.rank_reading(param, geometry)
        if reading is not None and reading.rank == "one":     # read off the declared counts: stated by the reading
            assumptions = tuple(s for s in assumptions if s != RANK_ONE_GRADIENT)
        return tuple(dict.fromkeys(assumptions + self.rests_on))

    def step_entry(self, r: ParamResult, alpha: Mono, gradient: Scale, *, first: bool = False) -> Mono:
        """The stored step's entry scale per unit lr at the effective gradient entry ``gradient`` (an `sde.Undetermined`
        where it has none); ``first``: the executed first step's (its rank read with no lag lift, `step_one_rank`)."""
        raise NotImplementedError

    def lr(self, r: ParamResult, alpha: Mono) -> Mono:
        """lr = stored update - `step_entry` at the gradient the step is sized by (`step_gradient`), so that no step is
        larger than the update the rules ask for."""
        from .sde import Undetermined
        step = self.step_entry(r, alpha, self.step_gradient(r))
        return step if isinstance(step, Undetermined) else (r.mu - alpha) - step

    def eps(self, r: ParamResult, alpha: Mono) -> Mono | None:
        return None

    def has_eps(self, param, geometry: ParamGeometry) -> bool:
        """Whether the step has an eps (damping its size or, normalised, only its direction), read off its transform:
        `eps` reads the fans, which a lookup-only step may refuse ray by ray (`ParamGeometry.read_fan_in`)."""
        return False

    def eps_crossovers(self, param, geometry: ParamGeometry) -> tuple[Crossover, ...]:
        """Where the reading its eps is sized on holds only past a size (`Transform.eps_crossovers`): none."""
        return ()

    def weight_decay(self, r: ParamResult, lr: Mono, radius: str = "update") -> Mono | None:
        """PyTorch-coupled decay whose equilibrium weight norm is the weight's scale (claim
        `weight_decay_equilibrium`: wd = 2 ratio - lr, ratio = step / radius. Here step is the long-run step
        ``eta U sqrt(K_a)``, read at mu: K_a = Theta(1) is `DECAY_EQUILIBRIUM`, which `parameterize` states, or
        recorded decided at the use (`DECAY_EQUILIBRIUM_TANGENT`, `Rule.decided`) for an unweighted one-pole linear
        step on an exactly scale-invariant weight).

        ``radius`` says which scale the equilibrium holds (`DecayRadius`). The default "update" sets radius = step,
        so ratio = 1 and lr wd has no width or depth exponent: one decay horizon for every group (where a group's
        step is below its stored weight, `decay_reading` picks its reading). "init" holds the random-walk radius
        under incoherent steps; ratio is capped at 1, as a zero-init weight has no init radius and no decay holds a
        radius below the step (the claim's (a), (d))."""
        from .sde import Undetermined
        if isinstance(lr, Undetermined):       # (a weight-relative step without a weight scale, `Chain.lr`)
            return lr
        radius = DecayRadius(radius).value
        # the radius is the step's own scale (ratio 1) unless the init reading has an init at or above it to hold
        # ratio 1 is r*^2 = step^2 / (1 - a^2) at its limit a -> 0: the largest step / radius any decay holds
        ratio = (r.mu - r.sigma).min(ONE) if radius == "init" and r.sigma is not None else ONE
        return WEIGHT_DECAY_EQUILIBRIUM.exponent(ratio=ratio, lr=lr)[0]


H = Mono.of(batch=1, tokens=-1)     # the horizon B/D: a scaling moment clock's exponent


class DecayRadius(Choice):
    """Scale held by coupled decay: UPDATE sets radius = step; INIT uses init, falling back for zero init."""
    UPDATE = "update"
    INIT = "init"


class StepForm(Choice):
    """A closed form of the executed step that first-step readings take (`Transform.step_form`): the coefficient
    certificates' first update, the noise probe's fixed diagonal metric (`probes`). The innovation claims key on ADAM."""
    SGD = "sgd"         # the filtered gradient itself (a Euclidean metric)
    ADAM = "adam"       # per entry m / (sqrt(v) + eps): sign(G) at step 1 at small eps (a diagonal metric)
    MUON = "muon"       # Newton-Schulz of the filtered gradient


class OneUseDirection(Choice):
    """What a transform's first step is a positive multiple of on a rank-one gradient G = k delta x^T (one use, no
    population part), in the eps -> 0 limit (`Transform.one_use_direction`)."""
    GRADIENT = "gradient"   # G itself (SGD, Newton-Schulz, any U f(S) V^T with f > 0)
    SIGN = "sign"           # Sign(G) (the sign step, Newton-Schulz of Sign(G))


class StepMap(Choice):
    """The map a transform's first step applies to the whole gradient G at eps -> 0, up to a positive scalar (fixed, or
    a norm of the step over all its entries, `Transform.step_map`), which `action.action_ratio` evaluates."""
    LINEAR = "linear"   # c G
    SIGN = "sign"       # c Sign(G), entry by entry
    POLAR = "polar"     # c U V^T for G = U S V^T: every nonzero singular value of G to one


class RowBlocks(Choice):
    """How one step on a matrix shares itself among row blocks whose gradients differ in scale (a fused projection's
    slices, `parts.row_block_steps`; `Transform.row_blocks`, None: not declared, refused when they differ)."""
    OWN = "own"             # each row's step reads its own row's gradient (and the one eps): derived
    POOLED = "pooled"       # each entry over a statistic of its column pooled over every row: derived
    # Q_i = G_i f(G^T G), f set by the heaviest blocks D: block i between g_i / g_D and its own step (bracketed)
    SPANNED = "spanned"
    SPANNED_BAND = "spanned_band"   # own step with unit rows in the declared band, otherwise bracketed
    RATIO = "ratio"                 # each slice moves by its gradient ratio to the largest slice
    THRESHOLD = "threshold"         # rows a power below the mean row RMS take no step in the limit
    EQUAL = "equal"         # the step's input has unit entries whatever the gradient (Sign): the fused step's own scale


class MemoryClass(Choice):
    """How a transform's momentum memories scale with the training horizon."""
    SLOW = "slow"
    HYBRID = "hybrid"
    FIXED = "fixed"


class GapOrder(Choice):
    """The gap against 1/K, uniformly in the parameter's batch. The memory class stays declared."""
    FIXED = "fixed"
    FAST = "fast relative to the horizon"
    SLOW = "slow"
    BEYOND = "beyond the horizon"
    CROSSING = "crosses the horizon"
    BATCH = "moves with batch alone"


def scaled_l2(u, dim=None, *, mean: bool = False):
    """(u / n, n) for the l2 norm (``mean``: the RMS) n of u over ``dim`` (all dims; kept), found after dividing by the
    max-abs in at least float32; n = 0 gives (0, 0). Results use u's dtype (n may exceed its range)."""
    dims = tuple(range(u.ndim)) if dim is None else dim
    working = u.to(working_dtype(Formed.FLOAT32, u.dtype))
    top = working.abs().amax(dim=dims, keepdim=True)
    scaled = working / top.masked_fill(top == 0, 1)
    square = scaled.square()
    size = (square.mean(dim=dims, keepdim=True) if mean else square.sum(dim=dims, keepdim=True)).sqrt()
    return (scaled / size.masked_fill(size == 0, 1)).to(u.dtype), (top * size).to(u.dtype)


def gap_order(clock: Mono) -> GapOrder:
    kind, reading = core.clock_reading(clock)
    if kind in ("growing", "unavailable"):
        raise ValueError(f"memory_clocks: {reading}")
    return GapOrder[kind.upper()]


@dataclass(frozen=True)
class MemoryClocks:
    """Gaps in the parameter's units: B^b K^s with b,s ≤ 0, effective batch B ≥ 1 and K = D/B growing.
    A moving gap must shrink with K, not with batch alone. Horizon powers do not depend on B."""
    first: Mono
    second: Mono

    @property
    def orders(self) -> tuple[GapOrder, GapOrder]:
        return gap_order(self.first), gap_order(self.second)

    @staticmethod
    def default(memory: MemoryClass) -> MemoryClocks:
        """A memory class's own clocks, where none are declared: slow memory's first moment and every scaling second
        moment on the horizon `H`, a fixed one O(1)."""
        return MemoryClocks(H if memory is MemoryClass.SLOW else ONE, ONE if memory is MemoryClass.FIXED else H)


def _composed_memory_class(owner: str, *parts) -> MemoryClass:
    """The common memory class of the components whose EMA state determines an update."""
    classes = tuple(dict.fromkeys(
        part if isinstance(part, MemoryClass) else part.memory_class for part in parts
    ))
    if not classes:
        raise ValueError(f"transform {owner}: memory composition has no clock-owning component")
    if len(classes) != 1:
        names = ", ".join(memory.value for memory in classes)
        raise ValueError(f"transform {owner}: incompatible memory classes {names}")
    return classes[0]


def checked_memory_class(owner: str, memory, keeps_second_moment: bool = True) -> MemoryClass:
    """``memory`` as a class, refused if unknown or hybrid without a running second moment (the hybrid clock is the
    second moment's)."""
    try:
        memory = MemoryClass(memory)
    except ValueError:
        raise ValueError(f"transform {owner}: unknown memory class {memory!r}") from None
    if memory is MemoryClass.HYBRID and not keeps_second_moment:
        raise ValueError(f"transform {owner} cannot use hybrid memory: it has no running second moment")
    return memory


# ----- transforms ------------------------------------------------------------------------------------------

MOMENTUM = State("m", Grade(first=1))     # the filtered gradient (an EMA, heavy ball, Nesterov, Lion's argument)


def _bias_correction(state: dict, moment: str, beta: float) -> float:
    """Return 1 minus the product of this moment's betas through the current step."""
    product_key = f"{moment}_beta_product"
    constant_key = f"{moment}_constant_beta"
    step_key = f"{moment}_beta_steps"
    if product_key not in state:
        state[constant_key] = beta
        state[step_key] = 1
        state[product_key] = beta
    elif state[constant_key] is not None and beta == state[constant_key]:
        state[step_key] += 1
        state[product_key] = beta ** state[step_key]
    else:
        state[constant_key] = None
        state[product_key] *= beta
    return 1 - state[product_key]


_TRANSFORMS: list[type] = []      # every Transform subclass, in definition order (`executed_transforms`)


@dataclasses.dataclass(frozen=True)
class ResponseScope:
    """What a transform's ``response_claims`` prove and leave open, in the words `sde.schedule` states them in."""
    proved: str     # what the claims prove, with the hypotheses it holds under
    gaps: str       # what only papers prove, and what stays assumed
    window: str     # the condition on the betas under which they hold uniformly over the window
    window_why: str  # what the condition is for: the claim constant that needs it, and what does not
    window_holds: Callable[[tuple[float, float]], bool]


@dataclasses.dataclass(frozen=True)
class TransformRuleData:
    """The fully resolved transform and manifold data used by the duration rule."""
    transform: "Transform"
    memory_class: MemoryClass
    output: Expression
    damping: tuple[Expression, ...] | None
    second_moment_sized: bool
    keeps_second_moment: bool
    centred_response: bool
    entrywise: bool
    memory_clocks: MemoryClocks | None = None
    centring_claims: tuple = ()
    response_claims: tuple = ()
    response_scope: ResponseScope | None = None
    monotonicity: Monotonicity | None = None     # its step's map's (`Transform.monotonicity`); None: not the transform's

    def __post_init__(self):
        if self.damping is not None:
            self.output.without(self.damping)     # each damped quantity a node of this step: one object's records

    def momentum_filter(self, betas):
        return self.transform.momentum_filter(betas)

    def step_scale_filter(self, betas):
        return self.transform.step_scale_filter(betas)

    @property
    def bias_corrected(self) -> bool:
        return self.transform.bias_corrected

    @property
    def second_moment_bias_corrected(self) -> bool:
        return self.transform.second_moment_bias_corrected

    @property
    def uncorrected_damped_moment(self) -> bool:
        """The transform's, where the executed step keeps its damping (a tangent step drops it)."""
        return self.transform.uncorrected_damped_moment and self.damping is not None

    def __str__(self):
        return str(self.transform)


def transform_rule_data(transform: "Transform", *, memory_class=None, output=None, damping=...,
                        second_moment_sized=None, keeps_second_moment=None,
                        memory_clocks: MemoryClocks | None = None) -> TransformRuleData:
    """Resolve the duration-rule declaration for an executed transform."""
    return TransformRuleData(
        transform=transform,
        memory_class=MemoryClass(memory_class or transform.memory_class),
        output=transform.output if output is None else output,
        damping=transform.damping if damping is ... else damping,
        second_moment_sized=(transform.second_moment_sized if second_moment_sized is None else
                             second_moment_sized),
        keeps_second_moment=(transform.keeps_second_moment if keeps_second_moment is None else
                             keeps_second_moment),
        centred_response=transform.centred_response,
        entrywise=transform.entrywise,
        memory_clocks=memory_clocks,
        centring_claims=transform.centring_claims,
        response_claims=transform.response_claims,
        response_scope=transform.response_scope,
        monotonicity=transform.monotonicity,
    )


GRAM_STATISTICS = "its Gram statistics (G G^T, G^T G) sum gradient products over a fan"


@dataclass(frozen=True)
class MomentStatistic:
    """One stored running second-moment statistic (`Transform.second_moment_statistics`): each entry on its support (a
    ``support`` share of its entries; the rest read no square, a lookup's unread columns) adds ``terms`` squared
    gradient entries, ``read`` of them nonzero, summed or averaged (``mean``); ``counts``: (read, terms) at the base
    build (None: unknown); ``damped``: eps is added to each term (inside the moment), not to its root."""
    label: str
    read: Mono
    terms: Mono
    support: Mono
    counts: tuple[int, int] | None
    mean: bool = False
    damped: bool = False

    def scale(self, gradient: Mono, eps: Mono | None) -> Scale:
        """Its root's exponent on its support, of read g^2 (+ terms eps, damped; the max on every ray: an envelope
        where neither leads) over terms for a mean; ``eps`` in g^2's units."""
        root = gradient + self.read / 2
        if self.damped:
            root = root.max((eps + self.terms) / 2)
        return root - self.terms / 2 if self.mean else root


class Transform:
    """A gradient transform Q: one optimizer (see module docstring for what a subclass states)."""
    descriptor = "plain"    # the fields its update structure reads (`Core/Structure.lean`'s `Desc`): the core decides it
    executable = False      # whether `execute` runs this instance on torch tensors
    assumes: tuple = ()     # (Stated, ...): assumptions its rules rest on
    cap = None              # cap R on a "flat" update's rank (None: R >= every fan)
    input_law: Law | None = None  # the input law its rule needs, checked by `capture.require_input_laws` (None: any)
    uses = ()               # (ParamNorm, ...): the uses' norms a step in their max is taken in (`dual.Dual`)
    entrywise = False       # each entry's update depends on its own gradient history only (the duration rule)
    second_moment_entrywise = False     # its running second moment is one entry's EMA of squares (`check_betas`' reading)
    bias_corrected = False  # the executed first moment is divided by its filter's partial sum (`momentum_filter`)
    second_moment_bias_corrected = False    # every running second moment it keeps is divided by 1 - beta^t
    # the param group's lr, eps, betas and weight decay fix the step (SGD, Adam, Lion: `stock_class`); not one with
    # settings or state of its own (AdEMAMix, MARS, Muon, ...)
    plain_step = False
    # the `torch.optim` class whose step on the param group's lr, momentum or betas, eps and weight decay is this one's
    # (decay decoupled; `torch_bridge.param_groups`): SGD's heavy ball, Adam's per-entry step (AdamW); None: none is
    stock = None
    normalises_after_filter = False  # the direction is normalised after its momentum filter
    trust_ratio_of = None   # the transform whose step, rescaled per tensor to a fixed RMS, this is (`relative.Relative`)
    weight_relative = False # the step is a multiple of the weight's own RMS: ``entry`` is per unit of it (`Chain.lr`)
    # the premise that its clip of the step's RMS stays inactive (`update_norms.Clipped`), refused where the RMS grows
    # (`clip_binds`); None: no clip, or each step is divided by its own RMS (`UnitRMS` "actual", normalised `Relative`).
    # A composite exposes each part's whose clip reaches the step's size (`Wrapper`'s inner, `Grafted`'s norm)
    clip_premise: Stated | None = None
    # it fixes or clips its step's size, so `check_betas` owes no whole-run bound
    step_size_fixed = False
    keeps_second_moment = False     # executes a running second moment, whatever sizes the final step
    second_moment_sized = False     # a running second moment sets the step size
    # its real update formula is the homogeneous map its records grade (`homogeneity`): it compares no magnitude with
    # a fixed positive constant (including dtype.tiny) and picks no solver-dependent basis. False unless declared:
    # a wrapper whose own map is exactly homogeneous declares its inner's (not inherited, `Wrapper`)
    covariant = False
    memory_class = MemoryClass.SLOW
    linear = False          # the step is a linear map of the gradient history (homogeneity degree 1 is not enough)
    # the quantities its one eps is added to, nodes of its output (`grades`), each with where it and its eps are formed
    # in its execution (`grades.Formed`); None: undamped
    damped_quantities: tuple[tuple[Expression, Formed], ...] | None = None
    separate_damping = False    # a first-grade damping site may read another filter than step_scale_filter
    # claims its own executed step rests on beyond those its entry and eps read (`beta_domain`; a held transform
    # declares its own): SOAP's flat model reads none, yet its step is Adam in the rotated slots (`rotated_damping`)
    also_reads: tuple[Claim, ...] = ()
    # its fixed-memory response follows the stated centred law, of its output's gradient grade (`sde.schedule`)
    centred_response = False
    # whether its stateless direction map is monotone (`assumptions.Monotonicity`), which a positive semidefinite mean
    # response under noise needs (`sde.schedule` states a refutation where the fixed-memory response is underived);
    # None: not declared
    monotonicity = None
    # Claims proving the executed step has zero mean under independent sign-symmetric gradient innovations (centring),
    # and the pieces of its fixed-memory response under iid Gaussian ones with a frozen parameter: derivative,
    # remainder, covariance bounds and the tie to the executed op; `response_scope` says what they leave open. Empty:
    # not proved.
    centring_claims: tuple = ()
    response_claims: tuple = ()
    response_scope: ResponseScope | None = None
    # the executed update's rows stay in the row space of its filtered gradient (`capture.py`'s rules A and B need it)
    keeps_row_space = False
    step_form: StepForm | None = None    # its step's closed form, if it is one of `StepForm`'s
    # its first step on a rank-one gradient, if a positive multiple of G or Sign(G) (None: neither is declared). Declared,
    # not read off an execution at run time: `tests/step_constants_cases.py` checks each declaration against the executed
    # step, whereas detection selected closed forms by the proportionality of one draw
    one_use_direction: OneUseDirection | None = None
    row_blocks: RowBlocks | None = None     # its step on row blocks of unequal gradients (None: not declared)

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        _TRANSFORMS.append(cls)

    @property
    def structure(self) -> Structure:
        """How Q(G) acts on inputs (`rules.update_gains`): the verified core's decision of its `descriptor`."""
        return core.structure(self.descriptor)

    @property
    def keeps_sign(self) -> bool:
        """Its first step on one sample's (rank-one) gradient has, entry by entry, the sign of -G (zero where G is):
        a positive multiple of G or Sign(G) has; a positive diagonal or block rescaling of one also has (overrides)."""
        return self.one_use_direction is not None

    def sign_type(self, eps_vanishing: bool) -> bool:
        """Its step is invariant to the gradient's scale per entry or per small block, at a relative eps vanishing along
        width or not (``eps_vanishing``): not pseudo-Lipschitz in the gradient, and a CLT-scale gradient entry moves a
        full step (`kernel_regularity`). Every transform declares it."""
        raise NotImplementedError(f"transform {self}: sign type not declared")

    @property
    def output(self) -> Expression:
        """Its executed step per unit lr over its states (`grades`)."""
        raise NotImplementedError(f"transform {self}: no grade record")

    @property
    def shifted_quantities(self) -> tuple[Expression, ...]:
        """What its step adds eps to without that eps damping it (an eigendecomposition eps shifts but does not
        rotate): each use recorded (`damped.consumed`), none gated."""
        return ()

    @property
    def damping(self) -> tuple[Expression, ...] | None:
        """The quantities of `damped_quantities`."""
        return None if self.damped_quantities is None else tuple(q for q, _ in self.damped_quantities)

    @property
    def homogeneity(self) -> Homogeneity | None:
        """How its real update formula scales, read off its records (`grades.Homogeneity.of`); None where it is not
        `covariant` or does not execute (a nominal step: nothing to scale)."""
        return Homogeneity.of(self.output, self.damping) if self.covariant and self.executable else None

    @property
    def first_step_transform(self) -> Transform:
        """The transform whose map its first step executes (`Chain.step_entry` with ``first``): itself, unless its map
        changes with the step index (`filter_transforms.Rectified`)."""
        return self

    @property
    def step_clock(self) -> tuple[Fraction, Fraction]:
        """(p, q): at step t its step is t^p times its steady reading's, eps added to a quantity t^q its steady
        reading's (`filter_transforms.Accumulated`); the duration rule moves the base lr by K^-p, eps by K^q and decoupled
        decay by K^p (`sde.STEP_CLOCK_READING`)."""
        return Fraction(0), Fraction(0)

    @property
    def gradient_free_step(self) -> bool:
        """Its step size does not scale with the gradient: its output's gradient grade is 0 in every regime."""
        return {grade.gradient for grade in self.output.grades} == {0}

    @property
    def pins_flat_rank(self) -> bool:
        """Flat entry/attainment readings retain counted rank. Only a separate primitive operator bound can avoid
        that premise for an upper bound; entry exponents do not certify cached history (`with_rank_premise`)."""
        return self.structure == Structure.FLAT and self.cap != ONE

    @property
    def fixed_multiple(self) -> bool:
        """Its step is a fixed (gradient-free) multiple of its inner part's, so its coefficients rest on that part's
        rank exactly as the part's own do: it adds no counted-rank premise of its own (`with_rank_premise`). The
        shape-constant subset of `Wrapper.scalar_multiple`."""
        return False

    def operator_bound(self, fi: Mono, fo: Mono) -> Mono | None:
        """A rank-independent RMS operator upper-bound exponent per unit lr, for every input and history.
        None unless this primitive explicitly certifies it; wrappers must declare their own bound."""
        return None

    @property
    def needs_attained_step(self) -> bool:
        """Whether its derived step rests on `attained step magnitude`: it is damped (eps enters its step) or its size
        is gradient-free."""
        return self.damping is not None or self.gradient_free_step

    @classmethod
    def variants(cls) -> tuple:
        """Its executed instances (default settings), each with its own name."""
        return ()

    @property
    def name(self) -> str:
        raise NotImplementedError

    def entry(self, g: Mono, fi: Mono, fo: Mono) -> Mono:
        raise NotImplementedError

    def eps(self, g: Mono, fi: Mono, fo: Mono) -> Mono | None:
        return None

    def beta_domain(self) -> dict[str, tuple[BetaHypothesis, ...]]:
        """The beta hypotheses (`Claim.betas`) of every claim its entry and eps read at a unit gradient and unit fans,
        and of the `also_reads` of it and of every transform it holds, each bound (`at`) at the transform declaring
        it, by claim name. A claim its own entry or eps reads is bound at this transform."""
        probe = Mono.of(gradient=1)
        with claims_used() as read:
            self.entry(probe, ONE, ONE)
            self.eps(probe, ONE, ONE)
        domain: dict[str, dict] = {}
        for claim, owner in (*((claim, self) for claim in read), *self.owned_reads()):
            domain.setdefault(claim.name, {}).update(dict.fromkeys(h.at(owner) for h in claim.betas))
        return {name: tuple(hypotheses) for name, hypotheses in domain.items() if hypotheses}

    def owned_reads(self) -> tuple[tuple[Claim, Transform], ...]:
        """(claim, owner): the `also_reads` of this transform and of every transform it holds, with its declarer."""
        parts = (getattr(self, f.name) for f in dataclasses.fields(self))
        return (*((claim, self) for claim in self.also_reads),
                *(read for part in parts if isinstance(part, Transform) for read in part.owned_reads()))

    def eps_crossovers(self, tensor: str, geometry: ParamGeometry) -> tuple[Crossover, ...]:
        """Where the reading its eps is sized on (`eps`) holds only past a size, at parameter ``tensor``: none."""
        return ()

    def entry_crossovers(self, tensor: str, geometry: ParamGeometry) -> tuple[Crossover, ...]:
        """Where its step's entry exponent (`entry`) holds only past a size: none."""
        return ()

    def matched_memory(self) -> bool:
        """Whether its damped statistic carries every gradient its momentum does at every step, so a falling step stays
        within its cap (P452 onset Thm O10.1 (ii); beta2 = 0 < beta1 is refused by `check_betas`). False where no rule
        says so: the step then reads its window's largest gradient (Thm O10.1 (i), `TimeStep.lean` `stepOrder`)."""
        return False

    def below_damping_degree(self) -> int | None:
        """Gradient homogeneity where this transform's damping dominates; None when undamped."""
        raise NotImplementedError(f"transform {self}: below-damping degree is not specified")

    def vectors(self) -> Transform:
        """The transform vector parameters (biases, gains) run under this optimizer."""
        raise NotImplementedError

    def transposed(self) -> Transform:
        """This transform for the matrix stored transposed (rows = fan-in); the same unless it is sided."""
        return self

    def resolved(self, geometry: ParamGeometry) -> Transform:
        """This transform with the settings that are read off the parameter's geometry filled in (the same unless
        it has such settings: `Orthogonal(rank="auto")`)."""
        return self

    def at_rank(self, rank) -> Transform:
        """This transform with its ``rank`` set and any setting its rules tie to the rank moved with it (`with_settings`
        with ``moving``)."""
        return dataclasses.replace(self, rank=rank)

    @property
    def uncorrected_damped_moment(self) -> bool:
        """Whether an uncorrected running second moment sits in its damping (a zero-init V then mis-sizes eps)."""
        return self.keeps_second_moment and not self.second_moment_bias_corrected and self.damping is not None

    @property
    def unresolved_rank(self) -> bool:
        """Whether a rank "auto" is still to be read off a parameter's geometry (`resolved`)."""
        return getattr(self, "rank", None) == "auto"

    def rank_reading(self, geometry: ParamGeometry) -> RankReading | None:
        """The rank reading (`read_rank`) its exponents at this geometry rest on, lifted by `lifted_by`; None: none."""
        lifted_by = self.lifted_by(geometry)
        return None if lifted_by is None else read_rank(geometry, lifted_by)

    def lifted_by(self, geometry: ParamGeometry) -> Transform | None:
        """The transform whose `lag_lift` lifts R past step one where its exponents at this geometry rest on a rank
        reading: itself, if its ``rank`` is "auto"; None: they rest on none."""
        return self if self.unresolved_rank else None

    @property
    def lag_lift(self) -> LagLift | None:
        """Its step's lag lift on a history of fresh lags (`LAG_LIFT`); None: not derived."""
        return None

    def _read_rank(self, geometry: ParamGeometry):
        """Its rank with "auto" read off ``geometry`` (`rank_reading`)."""
        reading = self.rank_reading(geometry)
        return self.rank if reading is None else reading.rank

    def stored_rows(self, param, transposed: bool = False) -> int:
        """How many leading stored axes of the parameter (after a stack's members) are the rows of the (rows, cols)
        matrix it executes on (`torch_bridge`; ``transposed``: stored (in, out)): its out dims (in dims)."""
        return len(param.in_dims if transposed else param.out_dims)

    def second_moment_statistics(self, geometry: ParamGeometry) -> tuple[MomentStatistic, ...] | str:
        """Each running second-moment statistic it stores (`keeps_second_moment`); a str: why some statistic is not a
        sum of the gradient's squares. Model-gradient reports use `Optimizer.second_moment_statistics_for` to include
        preprocessing."""
        return "its running second moment's statistics are not declared" if self.keeps_second_moment else ()

    @classmethod
    def reads(cls, law):
        """Its reading (`step_law.Read`) of a traced optimizer step's ``law`` where that is this transform's executed
        step at some settings; None where it is not."""
        return None

    def execute(self, g, state: dict, t: int, betas, eps: float, *, weight=None):
        """The update direction per unit lr for the (rows, cols) torch gradient g at step t (1-based), updating
        ``state`` (`torch_optim`). ``betas``, ``eps``: the param group's; ``weight``: the stored (rows, cols)
        matrix the step updates (read by a weight-relative step, `relative.Relative`)."""
        raise UnsupportedMeasurementError(f"no torch execution for transform {self}")

    def unit_ball(self) -> UnitBall | None:
        """The ball whose maximiser of <u, A> (its LMO) this direction is, applied to the filtered gradient u
        (`filtered`): what a tangent step (`ManifoldStep.TANGENT`) maximises over. None: the direction is no LMO."""
        return None

    @property
    def rules_read_lmo(self) -> bool:
        """Whether its rank and entry rules read the exact LMO of its `unit_ball`, which a tangent step executes."""
        return False

    def filtered(self, g, state: dict, betas):
        """The momentum-filtered gradient its LMO acts on (a transform with a `unit_ball`), updating ``state``."""
        raise NotImplementedError(f"transform {self}: no filtered gradient (no unit ball)")

    def limit_rule(self):
        """Its update in the infinite-width limit (`tp.limits.LimitRule`)."""
        raise LimitRefusal(f"limit of transform {self}: no update rule in the limit")

    def step_map(self, law) -> StepMap | None:
        """The map its first step applies to the gradient of ``law`` (`StepMap`); None: none of them. A linear step is
        c G; an entrywise step whose rank-one step is Sign(G) is c Sign(G) on any gradient (each entry the sign of its
        own gradient)."""
        if self.linear:
            return StepMap.LINEAR
        if self.entrywise and self.one_use_direction is OneUseDirection.SIGN:
            return StepMap.SIGN
        return None

    def action_law(self, geometry: ParamGeometry, declared, **options):
        """The finite-width law of its first step's action on its own input (read by `finite_width`: its claim, the
        count it replaces, meeting, sides, drift) at the input the user ``declared`` for a read (a sign step's P_eff,
        `effective_positions`) and declared ``options``; None: no law derived for that input (its crossover keeps the
        hard count and `crossover.DIAGNOSTIC_CROSSOVER_CONSTANT`). A law's ``fixed_rms``: whether it fixes the step's
        RMS (`Wrapper.scalar_reads_step`)."""
        return None

    # whether the step is a function of the gradient's singular values on its own singular vectors, U f(S) V^T (Muon, Shampoo,
    # two-sided SOAP): its Gram T^T T then acts on the span of the inputs as a scalar, which fixes how the step's changes at
    # different uses add (`step_constants.ParamStep.coupling`)
    spectral = False

    def first_step(self, law, betas) -> "StepResponse":
        """Its first step on a gradient with the Gaussian law ``law`` (`step_constants.GradientLaw`), per unit lr: the gain
        E <G, T(G)> (the first-order loss decrease, claim `first_step_descent`) and the step's size E ||T(G)||_F, from
        the claims of area StepConstants; ``betas``: the param group's (an uncorrected EMA's first term reads them,
        `AdEMAMix`). A transform without a rule says so."""
        raise FirstStepRefused(
            f"first-step coefficients of transform {self}: it defines no first-step rule, so none exists for an "
            "optimizer containing it")

    def step_scale_filter(self, betas) -> Filter:
        """The filter of the first moment that sets the step's scale (`core.schedule`): its own by default."""
        return self.momentum_filter(betas)

    def momentum_filter(self, betas) -> Filter:
        """The executed step's linear filter on the gradient sequence (`linear_filter.Filter`)."""
        raise UnsupportedMeasurementError(f"no torch execution for transform {self}")

    def second_moment_filter(self, betas) -> Filter | None:
        """The linear filter its running second moment applies to the squares of the sequence its numerator filters;
        None: no running second moment sizes its step."""
        return None

    def step_bounds(self, betas) -> tuple[tuple[Filter, Filter], ...]:
        """(numerator, denominator) pairs, each on one sequence: a step dividing the first's output by the root of the
        second's on its squares, whose bound over the run the core decides (`check_betas`, claim `step_bound`)."""
        denominator = self.second_moment_filter(betas)
        return () if denominator is None else ((self.momentum_filter(betas), denominator),)

    def zero_state_term(self, betas) -> Filter | None:
        """e: run from a zero state, the executed filtered gradient is the stationary filter's output minus e_T G_0
        (`capture.MOMENTUM_LEDGER`). None: the two agree."""
        return None

    def unit_rows(self, geometry: ParamGeometry) -> bool:
        """Whether every row of its executed update has a norm fixed up to a constant band at this geometry."""
        return False

    def full_rank(self) -> Transform:
        """This transform for a gradient of full rank (R >= every fan); itself where the rank plays no role. Its
        entry rule is the "nominal" one a shape-based update-RMS normalisation divides by (`UnitRMS`)."""
        return self

    def full_rank_rms(self, rows: int, cols: int) -> float | None:
        """The RMS of the executed direction's entries for a full-rank gradient of this (rows, cols) shape, None where
        the shape does not fix it (Muon's, fixed: 1/sqrt(max(rows, cols))); what `UnitRMS(by="shape")` divides by. None
        at every shape or at none (`UnitRMS` probes one; tests/test_muon_rank.py checks every transform)."""
        return None

    def _executed(self) -> None:
        if not self.executable:
            raise UnsupportedMeasurementError(f"no torch execution for transform {self}")


def with_rank_premise(transform: Transform, assumptions: tuple, rank_source: tuple) -> tuple:
    """``assumptions`` plus the flat step's counted-rank premise, unless ``rank_source``
    (the assumptions of the part whose rank the step has) already premises that rank or the step is a fixed multiple
    of that part's (`Transform.fixed_multiple`)."""
    if transform.fixed_multiple:
        return assumptions
    premise = flat_rank_premise(transform.cap)
    sourced = any(s.counted_rank for s in rank_source)
    if premise is None or sourced or not transform.pins_flat_rank:
        return assumptions
    return (*assumptions, premise)


def deduplicated(assumptions) -> tuple[Deduplicated, ...]:
    """Each of ``assumptions`` (one use) another of them implies (`Stated.deduplicates`), with that parent and its
    claim. One step only: a parent itself implied there (a chain or cycle, which no registered claim forms) is refused."""
    unique = tuple(dict.fromkeys(assumptions))
    found = tuple(Deduplicated(child, parent, parent.entailment(child)) for child in unique for parent in unique
                  if parent is not child and parent.deduplicates(child))
    if chained := sorted({r.parent.name for r in found} & {r.child.name for r in found}):
        raise ValueError(f"entailments chain through {chained} at one use: deduplicated drops one step only")
    return found


def uncertified_capture(assumptions) -> tuple:
    """``assumptions`` of a step the certified capture does not describe: the uncertified capture in its place."""
    return tuple(dict.fromkeys(UNCERTIFIED_INPUT_CAPTURE if s is ORTHOGONAL_INPUT_CAPTURE else s for s in assumptions))


def _inner(name: str) -> property:
    """A wrapper's declaration read from its inner transform."""
    return property(lambda self: getattr(self.inner, name))


def _inner_hook(name: str) -> Callable:
    """A wrapper's hook answered by its inner transform."""
    return lambda self, *args, **kwargs: getattr(self.inner, name)(*args, **kwargs)


@dataclass(frozen=True)
class Wrapper(Transform):
    """A transform over ``inner``: declarations and hooks are the inner's unless overridden, the per-parameter forms
    wrap the inner's, ``own_assumptions`` add to its assumptions. The step is the wrapper's own (`execute`,
    `first_step`, `limit_rule`, `plain_step` keep `Transform`'s defaults; `_inner_step` runs the inner)."""
    inner: Transform
    own_assumptions = ()
    imposed_memory = ()     # memory classes its own EMA state imposes on the inner's (`relative.Relative`)
    # its executed step is the inner's map on the inner's own input (the gradient, or Corrected's linear filter of it)
    # times a positive scalar that is fixed wherever the inner's rows are (a shape constant, the inner step's own RMS,
    # RMS(W) under `RELATIVE_WEIGHT_SCALE`): the inner's rows in the row space of that input, which is this step's
    # filtered gradient, its unit rows, its one-use direction and its signs carry over (`keeps_row_space`, `unit_rows`,
    # `one_use_direction`, `keeps_sign`)
    scalar_multiple = False
    # its scalar reads the realised inner step (its RMS): it factors out of a first-step law's expectation only where
    # that RMS is fixed under the law (`action_law`); otherwise the scalar is fixed given the init (a shape constant,
    # RMS(W), Corrected's c_1 = g_1)
    scalar_reads_step = False
    covariant = False       # not the inner's: a wrapper whose own map is exactly homogeneous declares it

    executable = _inner("executable")
    entrywise = _inner("entrywise")
    second_moment_entrywise = _inner("second_moment_entrywise")
    bias_corrected = _inner("bias_corrected")
    second_moment_bias_corrected = _inner("second_moment_bias_corrected")
    normalises_after_filter = _inner("normalises_after_filter")
    weight_relative = _inner("weight_relative")
    keeps_second_moment = _inner("keeps_second_moment")
    second_moment_sized = _inner("second_moment_sized")
    output = _inner("output")
    damped_quantities = _inner("damped_quantities")
    separate_damping = _inner("separate_damping")
    shifted_quantities = _inner("shifted_quantities")
    centred_response = _inner("centred_response")
    descriptor = _inner("descriptor")
    cap = _inner("cap")
    clip_premise = _inner("clip_premise")
    step_size_fixed = _inner("step_size_fixed")
    unresolved_rank = _inner("unresolved_rank")
    spectral = _inner("spectral")
    input_law = _inner("input_law")
    step_clock = _inner("step_clock")

    @property
    def first_step_transform(self):
        """This wrapper over the inner's first-step transform."""
        first = self.inner.first_step_transform
        return self if first is self.inner else dataclasses.replace(self, inner=first)

    @property
    def uncorrected_damped_moment(self):
        # its own state's (a wrapper adding a V declares it) or the inner's, part by part
        return super().uncorrected_damped_moment or self.inner.uncorrected_damped_moment

    entry = _inner_hook("entry")
    eps = _inner_hook("eps")
    eps_crossovers = _inner_hook("eps_crossovers")
    below_damping_degree = _inner_hook("below_damping_degree")
    stored_rows = _inner_hook("stored_rows")
    second_moment_statistics = _inner_hook("second_moment_statistics")
    momentum_filter = _inner_hook("momentum_filter")
    step_bounds = _inner_hook("step_bounds")
    step_scale_filter = _inner_hook("step_scale_filter")
    zero_state_term = _inner_hook("zero_state_term")
    full_rank_rms = _inner_hook("full_rank_rms")
    sign_type = _inner_hook("sign_type")

    def step_map(self, law):
        return self.inner.step_map(law) if self.scalar_multiple else None

    def action_law(self, geometry, declared, **options):
        """The inner's where its step is a positive scalar times the inner's (`scalar_multiple`) that factors out of
        the law's expectation: fixed given the init, or reading the step's RMS where the law fixes it
        (`scalar_reads_step`); it scales both terms, so the law's meeting and slopes stay. Else none."""
        law = self.inner.action_law(geometry, declared, **options) if self.scalar_multiple else None
        return law if law is None or not self.scalar_reads_step or law.fixed_rms else None

    def lifted_by(self, geometry):
        """This wrapper over the inner's (its own `lag_lift`: none unless it declares one)."""
        inner = self.inner.lifted_by(geometry)
        return None if inner is None else dataclasses.replace(self, inner=inner)

    def __post_init__(self):
        self.memory_class       # raises at construction if the inner's class is not the one the wrapper imposes

    @property
    def memory_class(self):
        return _composed_memory_class(self.name, self.inner, *self.imposed_memory)

    @property
    def assumes(self):
        return tuple(dict.fromkeys(with_rank_premise(self, self.inner.assumes + tuple(self.own_assumptions),
                                                     self.inner.assumes)))

    @property
    def keeps_row_space(self):
        return self.scalar_multiple and self.inner.keeps_row_space

    def unit_rows(self, geometry):
        return self.scalar_multiple and self.inner.unit_rows(geometry)

    @property
    def one_use_direction(self):
        return self.inner.one_use_direction if self.scalar_multiple else None

    @property
    def keeps_sign(self):
        # a weight-relative scale vanishes with RMS(W), but a step from a zero init is undetermined (`_weight_scale`)
        return self.scalar_multiple and self.inner.keeps_sign

    @property
    def needs_attained_step(self):
        """The inner's need, or a gradient-free size the wrapper imposes (a normalisation)."""
        return self.inner.needs_attained_step or self.gradient_free_step

    def vectors(self):
        return dataclasses.replace(self, inner=self.inner.vectors())

    def transposed(self):
        return dataclasses.replace(self, inner=self.inner.transposed())

    def resolved(self, geometry):
        return dataclasses.replace(self, inner=self.inner.resolved(geometry))

    def full_rank(self):
        return dataclasses.replace(self, inner=self.inner.full_rank())

    def _inner_step(self, g, state, t, betas, eps, weight):
        self._executed()
        return self.inner.execute(g, state.setdefault("inner", {}), t, betas, eps, weight=weight)

    def filtered(self, g, state, betas):
        """The inner's, on the inner's state (`_inner_step`)."""
        return self.inner.filtered(g, state.setdefault("inner", {}), betas)


SHARED_DAMPING = Stated(
    "shared damping tracks the smallest quantity",
    "One eps (an optimizer group has one) added to quantities of different scales (a graft's parts', a post-moment's "
    "sqrt(V) and its inner's) tracks the smallest of them on every ray, so it exceeds none and the larger quantities' "
    "damping vanishes against them. The rules hold for the base constant at which the damping is a guard (a damped "
    "Newton-Schulz is linear, not orthogonalising).")


def falling_step_cap(degree: int, power: int, k: float) -> float:  # boundary: float — numeric cap constant
    """The largest x (x^p + eps)^((d - 1) / p) over gradients x at or below the training scale, over its value at x = 1
    (eps = k), for one gradient (a history adds `FALLING_STEP`'s C_m): the peak sits at x^p = k / -d, so the cap is 1
    where k >= -d and (k / -d)^(1/p) ((1 + k) (-d) / ((1 - d) k))^((1 - d) / p) below it ((1 + k) / (2 sqrt k) at
    d = -1, p = 2)."""
    if degree >= 0 or k <= 0:
        raise ValueError(f"falling step cap: degree {degree} < 0 and k {k} > 0 expected")
    if k >= -degree:
        return 1.0
    return (k / -degree) ** (1 / power) * ((1 + k) * -degree / ((1 - degree) * k)) ** ((1 - degree) / power)


FALLING_STEP = Stated(
    "step falling with the gradient",
    "An update of gradient degree d < 0 is sized by the training-scale gradient, but is largest at a smaller one. "
    "Where its damped statistic carries every gradient its momentum does (`Transform.matched_memory`), its damping "
    "caps it where that quantity (degree p) meets eps: |Q| <= C_m K(d, p) eps^(d / p) (a theorem from a referee "
    "report), at most C_m `falling_step_cap(d, p, k)` over the training-scale step for one damped like Shampoo's, k = "
    "eps over the damped quantity per direction there; C_m^2 = sum a_l^2 / b_l over the bias-corrected momentum and "
    "statistic filters (1 iff they match, O(1) at a fixed step for beta2 bounded below). Without matched memory (a "
    "root reused between refreshes, beta2 = 0 < beta1) only |Q| <= max |G| eps^((d - 1) / p) holds (the same theorem): "
    "the step is read at its window's largest gradient (`TimeStep.lean` `stepOrder`). A cap read is an upper reading "
    "unless the gradient sits at eps's size.")

HYBRID_FALLING_STEP = Stated(
    "falling step's memory constant under hybrid memory",
    "Under hybrid memory (1 - beta2 ~ 1/H, beta1 fixed) `FALLING_STEP`'s C_m grows to C_inf ~ H^(1/2) (C_inf^2 = (1 - "
    "beta1) / ((1 + beta1) (1 - beta2))), attained by a spike after a quiet stretch: the exponents along the horizon "
    "hold only up to that H^(1/2) factor (a theorem from a referee report).")


class Momentum(Choice):
    """How a momentum M <- mu M + c G feeds the step: Nesterov (G + mu M, c = 1), heavy ball (M, c = 1 - dampening;
    SGD's, which starts M_1 = G), an EMA (M, c = 1 - mu) or a Nesterov EMA (mu M + (1 - mu) G, c = 1 - mu;
    `update_norms.Balanced`). Only heavy ball reads ``dampening`` (torch.optim.SGD refuses it with Nesterov)."""
    NESTEROV = "nesterov"
    HEAVY_BALL = "heavy_ball"
    EMA = "ema"
    NESTEROV_EMA = "nesterov_ema"

    def filter(self, mu: float, dampening: float = 0.0) -> Filter:  # boundary: float — executed filter taps
        """The step's stationary linear filter on the gradient sequence (`start`: its first-step term)."""
        if self is Momentum.NESTEROV:
            return Filter.geometric(1 + mu, mu, mu)
        if self is Momentum.NESTEROV_EMA:
            # h_0 = 1 - mu^2 (both G terms), h_k = mu (1 - mu) mu^k (mu M_{t-1})
            return Filter.geometric(1 - mu * mu, mu * (1 - mu), mu)
        return Filter.ema(mu) if self is Momentum.EMA else Filter.geometric(1 - dampening, 1 - dampening, mu)

    def start(self, mu: float, dampening: float = 0.0) -> Filter | None:  # boundary: float — executed filter taps
        """`Transform.zero_state_term` of the executed recurrence: heavy ball's M_1 = G exceeds the stationary (1 -
        dampening) G_1 by dampening G_1, carried on as dampening mu^T G_1 (None: zero-initialised, no difference)."""
        return Filter.geometric(-dampening, -dampening, mu) if dampening else None

    def step(self, g, state: dict, mu: float, dampening: float = 0.0):  # boundary: float — executed momentum recurrence
        """The filtered gradient the step transforms, updating ``state`` (the returned tensor may be its own)."""
        import torch

        first = "m" not in state
        if first:
            state["m"] = torch.zeros_like(g)
        # torch.optim.SGD's first step copies the gradient (`start`)
        gain = 1 - mu if self in (Momentum.EMA, Momentum.NESTEROV_EMA) else 1.0 if first else 1 - dampening
        state["m"].mul_(mu).add_(g, alpha=gain)
        if self is Momentum.NESTEROV:
            return g + mu * state["m"]
        return state["m"] * mu + g * (1 - mu) if self is Momentum.NESTEROV_EMA else state["m"]


@dataclass(frozen=True)
class Identity(Transform):
    """SGD: Q(G) = G, executed through ``form`` momentum (`Momentum`; heavy ball by default, torch.optim.SGD's; None:
    no momentum buffer, no beta read) at ``dampening`` (heavy ball's, below 1). Every form is a fixed linear filter of
    the gradients, so the exponents do not read it. Vectors run SGD too."""
    memory_class: MemoryClass = MemoryClass.SLOW
    form: Momentum | None = Momentum.HEAVY_BALL
    dampening: float = 0.0  # boundary: float — executed momentum dampening
    executable = True
    entrywise = True
    linear = True               # every form is a fixed linear filter of the gradients
    plain_step = True
    keeps_row_space = True      # U = M
    one_use_direction = OneUseDirection.GRADIENT
    row_blocks = RowBlocks.OWN
    output = MOMENTUM
    centred_response = True
    covariant = True

    def sign_type(self, eps_vanishing):
        return False        # linear in the gradient

    def __post_init__(self):  # boundary: float — executed momentum dampening
        try:
            object.__setattr__(self, "form", None if self.form is None else Momentum(self.form))
        except ValueError:
            raise ValueError(f"transform sgd: unknown momentum form {self.form!r}") from None
        if self.dampening and (self.form is not Momentum.HEAVY_BALL or self.dampening >= 1):
            raise ValueError(f"transform sgd: dampening {self.dampening} with {self.form} momentum: a heavy-ball input "
                             "gain 1 - dampening > 0 only (at or past 1 no later gradient, or a reversed one, feeds in)")
        object.__setattr__(self, "dampening", float(self.dampening))
        object.__setattr__(self, "memory_class", checked_memory_class(self.name, self.memory_class, False))

    def __repr__(self):
        form = "" if self.form is Momentum.HEAVY_BALL else f", form={self.form!r}"     # defaults unprinted: goldens
        dampening = f", dampening={self.dampening!r}" if self.dampening else ""
        return f"{type(self).__qualname__}(memory_class={self.memory_class!r}{form}{dampening})"

    @property
    def name(self):
        if self.form is Momentum.HEAVY_BALL:
            return f"sgd_dampening{self.dampening}" if self.dampening else "sgd"
        return f"sgd_{'no_momentum' if self.form is None else self.form.value}"

    @property
    def _unit_first_step(self) -> bool:
        """Whether the first step is lr G: heavy ball's, and no momentum's."""
        return self.form in (None, Momentum.HEAVY_BALL)

    @property
    def stock(self):
        # `torch_bridge` renders no Nesterov and no dampening
        return "SGD" if self._unit_first_step and not self.dampening else None

    @property
    def step_form(self):
        # the first-step certificates read lr G; Nesterov's first step is lr (1 + mu) G (an EMA's lr (1 - mu) G)
        return StepForm.SGD if self._unit_first_step else None

    def entry(self, g, fi, fo):
        (out,) = SGD_MOMENTUM.exponent(grad=g)
        return out

    def below_damping_degree(self):
        return None

    @classmethod
    def variants(cls):
        return cls(), cls(form=Momentum.NESTEROV), cls(dampening=0.5)  # boundary: float — executed momentum dampening

    def vectors(self):
        return self

    def execute(self, g, state, t, betas, eps, *, weight=None):
        return (g if self.form is None else self.form.step(g, state, betas[0], self.dampening)).clone()

    @classmethod
    def reads(cls, law):
        """`Momentum.step`'s recurrences: no buffer; M <- mu M + c G from M_1 = G fed as M (heavy ball, c = 1 -
        dampening) or G + mu M (Nesterov, c = 1); a zero-started EMA fed as M or mu M + (1 - mu) G."""
        from .step_law import Read
        g, states = law.g, law.entries
        if not states:
            return Read(cls(memory_class=MemoryClass.FIXED, form=None)) if law.same(law.direction, g) else None
        if len(states) != 1 or (read := law.moment(states[0], 1, zero_start=False)) is None:
            return None
        (m,), (mu, gain) = states, read
        betas = (mu, mu)
        if law.same(m.first, g):
            if law.same(law.direction, m.new):
                return Read(cls(form=Momentum.HEAVY_BALL, dampening=law.value(1 - gain)), betas)
            if law.same(law.direction, g + mu * m.new) and law.same(gain, 1):
                return Read(cls(form=Momentum.NESTEROV), betas)
        if law.ema(m, 1) is not None:
            if law.same(law.direction, m.new):
                return Read(cls(form=Momentum.EMA), betas)
            if law.same(law.direction, mu * m.new + (1 - mu) * g):
                return Read(cls(form=Momentum.NESTEROV_EMA), betas)
        return None

    def limit_rule(self):
        from .tp.limits import LINEAR
        return LINEAR

    def first_step(self, law, betas):  # boundary: float — numeric first-step constants
        from .step_constants import StepResponse
        gain = law.grad_f2()                    # <G, G> = ||G||_F^2 (claims.STEP_FIRST_ORDER_GAIN, STEP_GAIN_GAUSSIAN)
        start = self.zero_state_term(betas)     # the first step is h_0 G less its zero-state term's e_0 G
        h0 = self.momentum_filter(betas)(0) - (0.0 if start is None else start(0))
        return StepResponse(h0 * gain, h0 * math.sqrt(gain))

    def momentum_filter(self, betas):
        return Filter((1,)) if self.form is None else self.form.filter(betas[0], self.dampening)

    def zero_state_term(self, betas):
        return None if self.form is None else self.form.start(betas[0], self.dampening)

FACTORED_SECOND_MOMENT = Stated(
    "factored second moment tracks g^2",
    "Adafactor's V = R C^T / sum R is G o G for a rank-one gradient (the step: Adam's sign outer product); for several "
    "uses the step D_r G D_c has O(1) entries unless a row or column holds a vanishing share of g^2 (a heuristic), and "
    "the uses dilute its action as a sign step's.")
BLOCK_SECOND_MOMENT = Stated(
    "second-moment blocks are dense",
    "Adam-mini's step m / sqrt(mean over the block of g^2) has O(1) entries when the gradient is dense on each block, "
    "as the derived partition makes a rank-one gradient's (rows; columns where a use reads its input by lookup). The "
    "paper's per-head query and key blocks are not derived (the geometry has no score contraction axis): constants "
    "only, for comparable signals within a head.")


class SecondMoment(Choice):
    """The estimator of the Adam family's second moment V (`Elementwise.moment`; entry, rows and columns also average a
    post-moment's blocks, `update_norms.PostSecondMoment`)."""
    ENTRY = "entry"            # one per entry (Adam)
    FACTORED = "factored"      # V = R C^T / sum R from the EMAs of g^2's row and column sums (Adafactor)
    ROWS = "rows"              # one per row, the EMA of its mean square (Adam-mini; NorMuon's neuron)
    COLUMNS = "columns"        # one per column (Adam-mini on a lookup: one per one-hot index)
    BLOCK = "block"            # Adam-mini's partition, read off the parameter (`resolved`)

    def estimate(self) -> Expression:
        """V over new states: an EMA of g^2, or the factored R C^T / sum R (R, C: EMAs of g^2's row and column sums)."""
        if self is not SecondMoment.FACTORED:
            return State("v", Grade(second=2))
        rows = State("r", Grade(second=2))
        return rows * State("c", Grade(second=2)) / Norm(rows, "sum r")

    def statistics(self, geometry: ParamGeometry, damped: bool) -> tuple[MomentStatistic, ...]:
        """`Transform.second_moment_statistics` of the executed (rows, cols) matrix (a vector: one row): one square, a
        row's or a column's mean, or the factored R and C, the sums over each row and each column; a lookup's unread
        columns hold none."""
        (rows, cols, read), (base_rows, base_cols, base_read) = (
            ((ONE, geometry.fan_out, geometry.fan_out), (1, geometry.base_fan_out, geometry.base_fan_out))
            if geometry.vector else ((geometry.fan_out, geometry.fan_in, geometry.read_fan_in),
                                     (geometry.base_fan_out, geometry.base_fan_in, geometry.base_read_fan_in)))
        read_columns = read - cols      # a statistic per column has entries only where a step reads the column

        def counts(*sizes):
            return None if None in sizes else sizes
        resolved = self.resolved(geometry)
        if resolved is SecondMoment.FACTORED:
            return (MomentStatistic("row sums", read, cols, ONE, counts(base_read, base_cols), damped=damped),
                    MomentStatistic("column sums", rows, rows, read_columns, counts(base_rows, base_rows),
                                    damped=damped))
        if resolved is SecondMoment.ENTRY:
            return (MomentStatistic("v", ONE, ONE, read_columns, (1, 1), damped=damped),)
        if resolved is SecondMoment.ROWS:
            return (MomentStatistic("v", read, cols, ONE, counts(base_read, base_cols), mean=True, damped=damped),)
        return (MomentStatistic("v", rows, rows, read_columns, counts(base_rows, base_rows), mean=True, damped=damped),)

    def mean(self, square):
        """The (rows, cols) torch ``square`` averaged over each block of an entry, rows or columns estimator."""
        if self is SecondMoment.ENTRY:
            return square
        return square.mean({SecondMoment.ROWS: 1, SecondMoment.COLUMNS: 0}[self], keepdim=True)

    @property
    def entrywise(self) -> bool:
        return self is SecondMoment.ENTRY

    @property
    def executable(self) -> bool:
        return self is not SecondMoment.BLOCK

    @property
    def squares_mean(self) -> bool:
        """Whether V is the EMA of a mean of squared gradients (one entry's, a row's or a column's), so one entry's step
        is Σ a g / (√(Σ c g²) + eps) over its block's window (the AdamSde claims' form; not the factored ratio)."""
        return self in (SecondMoment.ENTRY, SecondMoment.ROWS, SecondMoment.COLUMNS)

    @property
    def published_power(self) -> int:
        """Where its paper puts eps: on g^2 (2, Adafactor's eps1) or on sqrt(V) (1)."""
        return 2 if self is SecondMoment.FACTORED else 1

    @property
    def family(self) -> str:
        return {SecondMoment.ENTRY: "adam", SecondMoment.FACTORED: "adam_factored", SecondMoment.BLOCK: "adam_mini",
                SecondMoment.ROWS: "adam_mini_rows", SecondMoment.COLUMNS: "adam_mini_columns"}[self]

    @property
    def assumption(self) -> Stated | None:
        """Why its step's entries are O(1) and sign-like (per entry: `ADAM_STEP_BOUND` itself)."""
        if self is SecondMoment.ENTRY:
            return None
        return FACTORED_SECOND_MOMENT if self is SecondMoment.FACTORED else BLOCK_SECOND_MOMENT

    def resolved(self, geometry: ParamGeometry) -> SecondMoment:
        """Adam-mini's blocks: one per output coordinate (a row: every entry of it shares the backward signal), or one
        per input coordinate (a column) when a use reads the input by lookup, whose rows are sparse."""
        if self is not SecondMoment.BLOCK:
            return self
        lookup = not geometry.vector and geometry.input_norm == "ℓ1"
        return SecondMoment.COLUMNS if lookup else SecondMoment.ROWS

    def transposed(self) -> SecondMoment:
        """The same blocks of the matrix stored transposed."""
        return {SecondMoment.ROWS: SecondMoment.COLUMNS, SecondMoment.COLUMNS: SecondMoment.ROWS}.get(self, self)

    def new_state(self, g, state: dict) -> None:
        """Its zero-initialised statistics for a (rows, cols) torch gradient g."""
        import torch

        if self is SecondMoment.FACTORED:
            state["r"], state["c"] = g.new_zeros(g.shape[0]), g.new_zeros(g.shape[1])
        else:
            state["v"] = torch.zeros_like(self.mean(g))

    def update(self, g, state: dict, b2: float, eps: Callable | None):
        """Update the statistics with g (``eps``: given the operand it is added to, or a thunk for it, the eps added to
        g^2 first, else None); return the uncorrected V, broadcastable to g."""
        import torch

        if self is SecondMoment.ENTRY:
            state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
            # v + (1 - b2) eps is eps added to this step's g^2 before the average: eps is compared with g^2
            return state["v"] if eps is None else state["v"].add_(eps(lambda: g * g) * (1 - b2))
        square = g * g
        if eps is not None:
            square = square + eps(square)
        if self is SecondMoment.FACTORED:
            state["r"].mul_(b2).add_(square.sum(1), alpha=1 - b2)
            state["c"].mul_(b2).add_(square.sum(0), alpha=1 - b2)
            # normalising R first keeps the outer product in range; an all-zero R (g = 0, no eps on g^2) gives V = 0
            # with no floor on sum R, so V scales with g and eps at every size (`covariant`)
            total = state["r"].sum()
            return torch.outer(state["r"] / total.masked_fill(total == 0, 1), state["c"])
        return state["v"].mul_(b2).add_(self.mean(square), alpha=1 - b2)

    def sign_first_step(self, law) -> bool:
        """Whether its first step is the sign of the gradient (at eps = 0): per entry, factored on a rank-one gradient
        (one use, or a vector: its statistics are the unfactored ones), or a vector's column blocks."""
        if self is SecondMoment.ENTRY:
            return True
        if self is SecondMoment.COLUMNS:
            return not law.matrix
        return self is SecondMoment.FACTORED and (law.uses == 1 or not law.matrix)

    def whole_vector(self, law) -> bool:
        """A vector's row block is the whole vector: the first step is g / RMS(g) (at eps = 0)."""
        return self is SecondMoment.ROWS and not law.matrix

    def rank_one_blocks(self, law) -> bool:
        """A matrix's row or column blocks on one use's gradient k delta x^T (no population mean): a closed form
        (`step_constants.block_rank_one_step`)."""
        return (self in (SecondMoment.ROWS, SecondMoment.COLUMNS) and law.matrix and law.uses == 1
                and not (law.mean or law.mean_sd))


def _second_moment_memory_positive(betas) -> bool:
    return 0 < betas[1] < 1


ADAM_RESPONSE_SCOPE = ResponseScope(
    proved="centring, R'(0) = J with two-sided bounds, the r^2 remainder and the integrated covariance at r = 0 "
           "within two-sided bounds, and, for every memory class (any beta clocks with beta2 >= bmin > 0), the "
           "horizon increment's drift and diffusion of order sqrt(K) and K, so lr ~ (B/D)^(1/2), and decay ~ B/D for a "
           "fixed retention over the horizon (the trajectory-matching convention), with explicit bounds for K >= phi^2 "
           "(thresholds in docs/formalization.md; Theta only, no limit constants), all at a frozen parameter with "
           "the weak force f/s = phi/sqrt(K) of K executed steps and eps = e s co-scaled with the noise s",
    gaps="Paper proofs only (docs/research/adam_sde_theorem.md): the sharp (1 - beta2) log N regime (C5, and its "
         "block converse C6), the Var M_K asymptotics beyond Theta(K) (D3). Not derived: the beta-clock exponents (no "
         "claim derives 1 - beta ~ B/D; the frozen model is indifferent to the clocks, they come from the memory "
         "class), the moving-parameter SDE limit (Lean proves the frozen-parameter horizon increment, so the joint "
         "limit stays assumed), non-Gaussian innovations.",
    window="beta2 > 0",
    window_why="the horizon result uses adam_sde_ema_linear_response_efree from step 7 (steps 1-6 bounded "
               "pathwise, |u_t| <= sqrt(Lambda_t), Lambda^2 <= 6/bmin^5), uniform in t and K when beta2(K) >= bmin "
               "across scales (constant betas: automatic), with no condition on beta1",
    window_holds=_second_moment_memory_positive)


SIGN_MONOTONICITY = Monotonicity(True, Stated(
    "sign monotone",
    "Sign(A) is a subgradient of the l1 norm (|Sign(A)|_inf <= 1, <Sign(A), A> = |A|_1), so by the l1 / l-infinity "
    "duality |B|_1 >= <Sign(A), B> = |A|_1 + <Sign(A), B - A>; exchanging A and B and adding gives "
    "<Sign(A) - Sign(B), A - B> >= 0."))
RUN_MAX_SECOND_MOMENT = Stated(
    "run-max second moment tracks V",
    "AMSGrad divides by the root of the running max of V over the run, max_s V_s >= V_t, so its step is at most Adam's "
    "(the step bound holds) and degree 0; it reads that bound as attained, which needs max_s V_s = Theta(V_t): the "
    "gradient's entry scale at its run's peak and in training share one exponent. Where the gradient falls below its "
    "peak the step falls by g / g_peak, below the derived update (the run max never forgets, unlike an EMA on any "
    "clock); its step one is Adam's (max V_1 = V_1).")
LINE_MONOTONICITY = Monotonicity(True, Stated(
    "unit lines monotone",
    "Each line u / (|u| + eps) is the gradient of the convex phi(u) = |u| - eps log(1 + |u| / eps) (at eps = 0 a "
    "subgradient of the sum of line norms, the dual of the largest line norm), so a step of unit lines is the gradient "
    "of a convex function: monotone."))


@dataclass(frozen=True)
class Elementwise(Transform):
    """The Adam family: Q(G) = m_hat / (sqrt(V_hat) + eps), every entry normalised by a running second moment, so
    entries are O(1). ``moment`` (`SecondMoment`): V per entry (Adam), factored (Adafactor, Shazeer & Stern 2018,
    Alg. 4) or per block (Adam-mini, Zhang et al. 2025; "block" is read off the parameter, `resolved`, before it
    executes). ``amsgrad``: divide by the running max of the per-entry V (Reddi et al. 2018; `RUN_MAX_SECOND_MOMENT`).
    ``power``: where eps sits (1: sqrt(V) + eps; 2: Adafactor's eps1 on g^2). ``damped=False``: sign descent
    and Lion (executed as Lion). Vectors run the same transform as a (1, n) row.

    Every estimator keeps Adam's exponents: degree 0 (`ADAM_STEP_BOUND`'s scaling reading), eps tracking g^power, a
    sign-like step whose coherent part the uses dilute (`FACTORED_SECOND_MOMENT`, `BLOCK_SECOND_MOMENT` state why for
    the factored and block estimators). Only the per-entry estimator is entrywise, and only Adam and Lion are plain
    torch steps (eps on g^2 is not torch's)."""
    power: int = 1
    damped: bool = True
    memory_class: MemoryClass | None = None
    moment: SecondMoment = SecondMoment.ENTRY
    amsgrad: bool = False
    descriptor = "elementwise"
    keeps_sign = True           # g over a positive per-entry, factored or block denominator, or Sign(g)

    covariant = True

    def __repr__(self):
        shown = (f.name for f in dataclasses.fields(self) if f.name != "amsgrad" or self.amsgrad)  # default unprinted
        return f"{type(self).__qualname__}({', '.join(f'{name}={getattr(self, name)!r}' for name in shown)})"

    @property
    def bias_corrected(self) -> bool:
        return self.damped

    def __post_init__(self):
        try:
            object.__setattr__(self, "moment", SecondMoment(self.moment))
        except ValueError:
            raise ValueError(f"Elementwise moment {self.moment!r}: one of {[m.value for m in SecondMoment]}") from None
        memory = MemoryClass.SLOW if self.memory_class is None and self.damped else self.memory_class
        memory = checked_memory_class(self.name, MemoryClass.FIXED if memory is None else memory, self.damped)
        object.__setattr__(self, "memory_class", memory)
        if self.power not in (1, 2):
            raise ValueError(f"Elementwise power {self.power}: eps is added to sqrt(V) (1) or to g^2 (2)")
        if not self.damped and (not self.moment.entrywise or self.power != 1):
            raise ValueError("an undamped (sign) step has no second moment to shape and no damping to place")
        if self.amsgrad and not (self.damped and self.moment.entrywise and self.power == 1):
            raise ValueError("amsgrad keeps the running max of a per-entry V with eps on its root")

    @property
    def entrywise(self):
        return self.moment.entrywise

    second_moment_entrywise = entrywise

    def sign_type(self, eps_vanishing):
        # sign / Lion at every eps; m / (sqrt(V) + eps) once eps vanishes against sqrt(V) (P450 R2-A §7)
        return not self.damped or eps_vanishing

    @property
    def monotonicity(self):
        return None if self.damped else SIGN_MONOTONICITY     # the Adam family's is not declared

    @property
    def row_blocks(self):
        # per entry or per row; factored V_ij = r_i c_j / sum r is s_i^2 on a block of entry scale s_i (c, sum r: D's);
        # a column's estimator averages over every row's; Adam-mini's blocks are those it resolves to
        own = (SecondMoment.ENTRY, SecondMoment.ROWS, SecondMoment.FACTORED)
        return (RowBlocks.OWN if self.moment in own else RowBlocks.POOLED if self.moment is SecondMoment.COLUMNS
                else None)

    @functools.cached_property
    def _estimate(self) -> Expression:
        return self.moment.estimate()

    @functools.cached_property
    def divisor(self) -> Expression:
        """What its numerator is divided by: sqrt(V) (`moments`), or Lion's |argument| (its sign)."""
        if self.damped:
            return self._estimate ** Fraction(1, 2)
        return Norm(MOMENTUM, "|b1 m + (1 - b1) g|")

    @functools.cached_property
    def output(self):
        return MOMENTUM / self.divisor

    @property
    def damped_quantities(self):
        # eps on sqrt(V), or (power 2) on g^2 entering V's statistics, in the state's dtype
        if not self.damped:
            return None
        return ((self.divisor if self.power == 1 else self._estimate, Formed.STATE),)

    @property
    def keeps_second_moment(self):
        return self.damped

    def second_moment_statistics(self, geometry):
        return self.moment.statistics(geometry, damped=self.power == 2) if self.damped else ()

    @property
    def second_moment_sized(self):
        return self.damped

    @property
    def second_moment_bias_corrected(self):
        return self.damped

    @property
    def centred_response(self):
        return self.damped

    @property
    def centring_claims(self):
        # one coordinate's step Σ a g / (√(Σ c g²) + ε) over its window (whatever eps > 0): per entry, reaching the
        # executed op through the tie; a row or column block is the same form at zero mean, its other entries'
        # innovations in V with a = 0 and their own sign-symmetric laws (the centring claim takes independent,
        # not identical, laws; tests/test_adam_sde_variants.py ties the executed step); not factored, not eps on g²
        if self.step_form is StepForm.ADAM:
            return ADAM_SDE_EXECUTED_TIE, ADAM_SDE_CENTRING
        # amsgrad's run max is no window's EMA: not that form
        forms = self.damped and self.power == 1 and self.moment.squares_mean and not self.amsgrad
        return (ADAM_SDE_CENTRING,) if forms else ()

    @property
    def response_claims(self):
        # per entry only: a block's response to its entry's own mean shifts part of V (no directional claim yet)
        if self.step_form is not StepForm.ADAM:
            return ()
        return self.centring_claims + (
            ADAM_SDE_SCALE_INVARIANCE, ADAM_SDE_SUSCEPTIBILITY, ADAM_SDE_SUSCEPTIBILITY_BOUNDS,
            ADAM_SDE_LINEAR_RESPONSE, ADAM_SDE_NEG_MOMENT, ADAM_SDE_LINEAR_RESPONSE_UNIFORM,
            ADAM_SDE_EMA_LINEAR_RESPONSE, ADAM_SDE_INTEGRATED_COVARIANCE, ADAM_SDE_CROSS_COVARIANCE,
            ADAM_SDE_VAR_M_LOWER, ADAM_SDE_EMA_NEG_MOMENT, ADAM_SDE_EMA_LINEAR_RESPONSE_EFREE,
            ADAM_SDE_EMA_INTEGRATED_COVARIANCE_EFREE, ADAM_SDE_LIMIT_COLUMN_SUMS, ADAM_SDE_LIMIT_CLASSES,
            ADAM_SDE_LIMIT_DECAY)

    @property
    def response_scope(self):
        return ADAM_RESPONSE_SCOPE if self.response_claims else None

    @property
    def normalises_after_filter(self):
        return not self.damped

    @property
    def assumes(self):
        assumptions = (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE,) + (() if self.damped else (NONZERO_SIGN_ARGUMENTS,))
        if self.moment.assumption is not None:
            assumptions += (self.moment.assumption,)
        return assumptions + ((RUN_MAX_SECOND_MOMENT,) if self.amsgrad else ())

    @property
    def name(self):
        """By estimator, with the damping's place when it is not the published one (Adafactor: g^2; else sqrt(V))."""
        if not self.damped:
            return "lion"
        return (self.moment.family + ("" if self.power == self.moment.published_power else f"_power{self.power}")
                + ("_amsgrad" if self.amsgrad else ""))

    @property
    def executable(self):
        return self.moment.executable

    @property
    def plain_step(self):
        # torch's Adam (eps on sqrt(v)) or Lion; amsgrad is a setting beyond the group's lr, betas, eps and decay
        return self.entrywise and self.power == 1 and not self.amsgrad

    @property
    def stock(self):
        return "AdamW" if self.damped and self.plain_step else None     # torch has no Lion

    @property
    def step_form(self):
        return StepForm.ADAM if self.damped and self.plain_step else None

    @property
    def one_use_direction(self):
        # per entry or factored (V = G o G exactly for a rank-one G), and Lion: Sign(G); a row or column block: neither
        return OneUseDirection.SIGN if self.moment in (SecondMoment.ENTRY, SecondMoment.FACTORED) else None

    @classmethod
    def variants(cls):
        # Adafactor's estimator unclipped (`update_norms.ADAFACTOR` adds the clip)
        return (cls(), cls(damped=False), cls(power=2, moment="factored"), cls(moment="rows"), cls(moment="columns"),
                cls(amsgrad=True))

    def resolved(self, geometry: ParamGeometry) -> Transform:
        moment = self.moment.resolved(geometry)
        return self if moment is self.moment else dataclasses.replace(self, moment=moment)

    def transposed(self):
        self._resolved()
        return dataclasses.replace(self, moment=self.moment.transposed())

    def _resolved(self) -> None:
        if not self.moment.executable:
            raise ValueError(f"transform {self.name}: its blocks are read off a parameter; resolve it first (`resolved`)")

    def entry(self, g, fi, fo):
        # degree-0 homogeneous whatever the estimator (the claim's scaling reading; its O(1) bound is per entry, the
        # factored and block steps' O(1) is `FACTORED_SECOND_MOMENT` / `BLOCK_SECOND_MOMENT`)
        (out,) = (ADAM_STEP_BOUND if self.damped else SIGN_STEP).exponent(grad=g)
        return out

    def eps(self, g, fi, fo):
        if not self.damped:
            return None
        # the exponent of sqrt(V) (for a block: of the root mean square over it, a degree-1 sequence); eps1 tracks g^2
        (root,) = ADAM_DAMPING.exponent(grad=g)
        return root * self.power

    @property
    def also_reads(self):
        # a wrapper (`Relative`) scales this step without reading its entry; the certificates rest on the pairing
        return (ADAM_STEP_BOUND, ADAM_FIRST_STEP_PAIRING) if self.damped else ()

    def below_damping_degree(self):
        return 1 if self.damped else None

    def vectors(self):
        return self

    def _new_state(self, g, state: dict) -> None:
        import torch

        state["m"] = torch.zeros_like(g)
        self.moment.new_state(g, state)

    def moments(self, g, state: dict, betas, eps: float):
        """Adam's step on g as (m_hat, its divisor sqrt(V_hat) + eps, or sqrt(V_hat) with eps on g^2), updating
        ``state``: what `execute` divides, read by transforms that add to the numerator (`AdEMAMix`)."""
        import torch

        self._resolved()
        if not self.damped:
            raise ValueError(f"transform {self.name}: an undamped step has no second moment")
        b1, b2 = betas
        if "m" not in state:
            self._new_state(g, state)
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        on_square = (lambda operand: consumed(eps, self._estimate, operand, rows=True)) if self.power == 2 else None
        v = self.moment.update(g, state, b2, on_square)
        if self.amsgrad:
            state["v_max"] = v.clone() if "v_max" not in state else torch.maximum(state["v_max"], v)
            v = state["v_max"]
        m_correction = _bias_correction(state, "m", b1)
        v_correction = _bias_correction(state, "v", b2)
        root = (v / v_correction).sqrt()
        if self.power == 2:
            return state["m"] / m_correction, root
        return state["m"] / m_correction, root + consumed(eps, self.divisor, root, rows=True)

    def execute(self, g, state, t, betas, eps, *, weight=None):
        import torch

        if self.damped:
            numerator, divisor = self.moments(g, state, betas, eps)
            return numerator / divisor
        return torch.sign(self.filtered(g, state, betas))

    @classmethod
    def adam_moments(cls, law):
        """(m, v, divided V, beta1, beta2) of a law keeping Adam's two zero-started EMAs, V the second moment its
        step divides by: v, or (a third entry) its running maximum from v's first value or from zero, which agree
        as v >= 0. None: other state."""
        from .step_law import lift, maximum
        firsts = {s: law.ema(s, 1) for s in law.entries}
        seconds = {s: law.ema(s, 2) for s in law.entries}
        ms = [s for s in law.entries if firsts[s] is not None]
        vs = [s for s in law.entries if seconds[s] is not None]
        rest = [s for s in law.entries if s not in ms + vs]
        if len(ms) != 1 or len(vs) != 1 or len(rest) > 1 or law.t is None:
            return None
        (m,), (v,), divided = ms, vs, vs[0]
        if rest:
            (divided,) = rest
            if not law.same(divided.next, maximum(divided.old, v.next)) or not (
                    law.same(divided.first, v.first) or law.same(divided.first, maximum(lift(0), v.first))):
                return None
        return m, v, divided, firsts[m], seconds[v]

    @classmethod
    def reads(cls, law):
        """Adam's m_hat / (sqrt(V_hat) + eps) over its bias-corrected EMAs (`moments`), V the running max for
        amsgrad; Lion's sign(b1 m + (1 - b1) g) with m <- b2 m + (1 - b2) g (`filtered`)."""
        from .step_law import Read, fn, root
        if (read := cls.adam_moments(law)) is not None:
            m, v, divided, b1, b2 = read
            eps = law.bound(lambda eps: m.new / (1 - b1 ** law.t) / (root(divided.new / (1 - b2 ** law.t)) + eps))
            return None if eps is None else Read(cls(amsgrad=divided is not v), (b1, b2), eps)
        if len(law.entries) == 1 and (b2 := law.ema(law.entries[0], 1)) is not None:
            (m,) = law.entries

            def sign(b1):
                argument = b1 * m.old + (1 - b1) * law.g
                return fn("positive", argument) - fn("negative", argument)
            b1 = law.bound(sign)
            return None if b1 is None else Read(cls(damped=False), (b1, b2))
        return None

    def unit_ball(self):
        """Lion's sign is the ℓ∞ ball's LMO; the Adam family (per entry, factored, per block) divides by a running
        second moment: a preconditioner, not a norm."""
        return None if self.damped else UnitBall("entries")

    @property
    def rules_read_lmo(self):
        return not self.damped      # the sign is the ℓ∞ ball's LMO exactly

    def filtered(self, g, state, betas):
        """Lion's sign argument, b1 m + (1 - b1) g, then m <- b2 m + (1 - b2) g."""
        if self.damped:
            return super().filtered(g, state, betas)
        b1, b2 = betas
        if "m" not in state:
            self._new_state(g, state)
        argument = state["m"] * b1 + g * (1 - b1)
        state["m"].mul_(b2).add_(g, alpha=1 - b2)
        _bias_correction(state, "m", b2)
        return argument

    def limit_rule(self):
        if not (self.damped and self.plain_step):
            raise LimitRefusal(f"limit of transform {self}: only Adam's entrywise update is in the limit")
        from .tp.limits import ADAM_ENTRYWISE
        return ADAM_ENTRYWISE

    def first_step(self, law, betas):  # boundary: float — numeric first-step constants
        """The sign step's first step (`SecondMoment.sign_first_step`; Lion's always): the gain is ||G||_1 and the step
        has one unit entry per nonzero gradient entry (claims.STEP_FIRST_ORDER_GAIN); the gain's expectation is
        claims.STEP_GAIN_GAUSSIAN's. A damping that is not small against the gradient only lowers it
        (`positions_step_bound`). In the epsilon-dominant linearisation, `positions_linear_step` gives the same
        relative 1/P_eff coherent term, while the total second moment also carries w/eps^2. The engine makes that
        factor exponent zero only because `eps` tracks the gradient scale (`Elementwise.eps`). A vector in one block
        steps by g / RMS(g): the gain is sqrt(numel) ||g||_F, read as sqrt(numel E ||g||_F^2) (an upper bound by
        Jensen, exact as the entries' squares concentrate), the size sqrt(numel). Block steps on a matrix's one-use
        gradient have a closed form (`block_rank_one_step`); on several uses (g over its row's or column's RMS), and
        factored steps on several uses (g_ij sqrt(Sum R) / sqrt(R_i C_j), R and C the row and column sums of g^2), they
        have none over the law: they are read on its draw (`drawn_step`)."""
        from .step_constants import StepResponse, block_rank_one_step, drawn_step
        if self.moment.whole_vector(law):
            return StepResponse(math.sqrt(law.numel * law.grad_f2()), math.sqrt(law.numel))
        if self.moment.rank_one_blocks(law):
            return block_rank_one_step(law, rows=self.moment is SecondMoment.ROWS)
        if not self.moment.sign_first_step(law):
            return drawn_step(law, self, betas)
        return StepResponse(law.grad_l1(), math.sqrt(law.nonzero()))

    def step_map(self, law):
        """Sign(G) where its first step is the gradient's sign (`SecondMoment.sign_first_step`); a vector in one block
        steps by g / RMS(g), G over its norm; other row, column and factored steps: none."""
        if self.moment.sign_first_step(law):
            return StepMap.SIGN
        return StepMap.LINEAR if self.moment.whole_vector(law) else None

    def action_law(self, geometry, declared, damping: float | None = None):
        """The entrywise sign or first-step Adam step's at a declared P_eff (`finite_width.SignAction`: P300 (8), (10));
        the row, column, block and factored estimators have no derived finite law. A damped step needs ``damping``
        u = eps / sqrt(Var G) declared (0: the sign limit); u > 0 is (10)'s only for eps on sqrt(V) (power 1) of a
        bias-corrected V: refused elsewhere."""
        from .effective_positions import EffectivePositions
        from .finite_width import SignAction
        if not isinstance(declared, EffectivePositions) or self.moment.resolved(geometry) is not SecondMoment.ENTRY:
            return None
        if damping is None and self.damped:
            raise ValueError(f"{self.name}'s first step is damped by eps: declare damping=u, u = eps / sqrt(Var G) of "
                             "each row's gradient entries at init (0 declares the sign limit, eps negligible)")
        if damping and not (self.damped and self.power == 1 and self.second_moment_bias_corrected):
            raise ValueError(f"damping {damping} on {self.name}: its law is the first step of bias-corrected Adam "
                             "with eps on sqrt(V); a sign step has no eps, eps on g^2 or an uncorrected V another law")
        return SignAction(declared, damping or 0.0)

    def momentum_filter(self, betas):
        if self.damped:
            return Filter.ema(betas[0])
        return Filter.geometric(1 - betas[0], betas[0] * (1 - betas[1]) / betas[1], betas[1])   # Lion's sign argument

    def step_bounds(self, betas):  # boundary: float — executed filter taps
        # amsgrad: |m_hat| / sqrt(max_s V_s) <= max_s |g_s| / sqrt(V_s) (m_hat a convex combination of past g, each V_s
        # <= max V): the pair on g itself, bounded at every betas, where Adam's pair may grow
        if self.amsgrad:
            return ((Filter((1.0,)), self.second_moment_filter(betas)),)
        return super().step_bounds(betas)

    def second_moment_filter(self, betas):
        # per entry the step bound itself; a factored or block V is the entry EMA on a gradient even over the matrix or
        # block, so its refusal holds there too (its bound over other gradients is stated: `SecondMoment.assumption`)
        return Filter.ema(betas[1]) if self.damped else None

FULL_RANK_GRADIENT = Stated(
    "full_rank_gradient",
    "Each step's gradient has rank R >= every fan: uses per step at least both fans, inputs and backward signals "
    "spanning them (a fixed-size input set such as vocab < width caps R). Declared uses per step and distinct inputs "
    "set the rank instead (`declared_rank`, `full_rank_reading`); with neither it is stated.", gradient_rank=True,
    counted_rank=True)
CAPPED_RANK_GRADIENT = Stated(
    "capped_rank_gradient",
    "Each step's gradient reaches its counted rank min(R, b_in, b_out) (a declared `ExactRank`: r): a cap bounds it "
    "above only. Declared counts below the cap set the rank instead (`declared_rank`); otherwise it is stated.",
    gradient_rank=True, counted_rank=True)
RANK_ONE_GRADIENT = Stated(
    "rank_one_gradient",
    "Each step's gradient has rank one, as for a single outer-product term or terms sharing a one-dimensional span.",
    gradient_rank=True, counted_rank=True)


def flat_rank_premise(cap) -> Stated | None:
    """The premise of a flat step's counted rank: no cap, `FULL_RANK_GRADIENT`; a
    declared cap or rank, `CAPPED_RANK_GRADIENT`; none for rank one or a rank read off the graph (`RANK_READING`)."""
    if cap == ONE or (isinstance(cap, ExactRank) and cap.read):
        return None
    return FULL_RANK_GRADIENT if cap is None else CAPPED_RANK_GRADIENT


def _checked_rank(owner: str, rank, block=None):
    """A bare Mono ONE means "one"; an `ExactRank` gives the rank's exponent. Only read ranks may shrink, and blocks
    have no base fan sizes for "auto" or `ExactRank`."""
    if (rank == "auto" or isinstance(rank, ExactRank)) and block is not None:
        raise ValueError(f"{owner} rank {rank!r} with block {block}: a block's rank is min(R, b_in, b_out) over the "
                         "block's fans, which have no base size to read it at; give the rank")
    if isinstance(rank, ExactRank) and rank.read:      # a graph reading: may shrink to its crossing, an envelope
        return rank
    value = rank.r if isinstance(rank, ExactRank) else rank
    if is_mono(value):
        if not ONE.le(value):
            raise ValueError(f"{owner} rank {rank}: a rank cannot shrink along an axis (exponents >= 0)")
        return "one" if rank == ONE else rank
    if rank not in ("full", "one", "auto"):
        raise ValueError(f"{owner} rank {rank!r}: 'full', 'one', 'auto', a Mono or an ExactRank")
    return rank


RANK_READING = Stated(
    "rank reading",
    "rank='auto' reads the gradient's rank r = min(R, b_in, b_out) in the limit: R the parameter's outer-product terms "
    "per step summed over its uses (a routed member's: the share k / N selecting it), capped by the distinct inputs "
    "they read (a vocab smaller than the width), b_in, b_out its read fans. These counts bound the rank above, read as "
    "the rank only if the terms' inputs and backward signals span r directions. r is the min of the terms' scales on "
    "every ray (`ExactRank`, an envelope where different terms are the smallest along different axes); along each "
    "axis alone its exponent is that of the term smallest in the limit (equal exponents: the smaller at the base, R "
    "first): a fixed count is r in the limit even where a growing fan is below it at the trace sizes. Below a "
    "crossover (`Derivation.crossovers`) a term of larger exponent is still the smaller: the derived exponents hold "
    "above it, and finite sizes below it follow that term's regime; a shrinking R (a routed share) holds until it "
    "falls below one term per step (`ROUTED_SELECTION`). Read at step one (one lag); past it the momentum history "
    "lifts R (`LAG_LIFT`).", gradient_rank=True)

LAG_LIFT = Stated(
    "lag lift",
    "Past step one R is L R, L = sum_k a_k^2 / a_0(1)^2 over the outermost transform's per-lag amplitudes "
    "(`Transform.lag_lift`), within [min(1, inf_t L_t), sup_t L_t] of its partial counts; each side's crossing is the "
    "more conservative end's, from enclosures of every meeting on the whole ray, in real arithmetic for the filter's "
    "and the transform's coefficients as given float64 reals (not at the executed precision). Premise: the lags "
    "bring fresh directions while L R is below the term it meets. Without a lag lift L is undetermined and each "
    "crossing R could move is unknown.",
    gradient_rank=True)

LAG_LIFT_UNDAMPED = Stated(
    "lag lift undamped",
    "The history lift assumes negligible damping at step one and later. Its undamped enclosure does not bound the "
    "lift under damping; the damping-to-signal ratio is an undetermined base constant.",
    gradient_rank=True)

INPUT_SET_DRIFT = Stated(
    "input set drift",
    "Past step one a distinct-input cap V whose inputs depend on trained parameters is not a bound: their values drift "
    "across the momentum window, so the lags' inputs span more than V directions (measured on tanh(W_in E[tok]): "
    "||O||_F^2 up to x3 over the horizon at a large lr); where it is a term its crossings past step one are unknown, "
    "like an undetermined lift's. A cap on fixed inputs (a lookup through parameter-free ops) holds at every step.",
    gradient_rank=True)


@dataclass(frozen=True)
class RankCrossing:
    """Along ``axis`` the derived rank exponent ``derived`` holds only ``holds`` ("below" / "above") ``ratio`` times the
    base (None: unknown), a safe-side enclosure of a meeting of ``counts`` with a term of exponent ``other``."""
    axis: str
    holds: str
    derived: Fraction
    other: Fraction
    ratio: float | None
    counts: tuple[BaseCount, ...]
    uses_lift: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class RankReading:
    """`read_rank`'s or `full_rank_reading`'s result: ``rank`` "full", "one" or an `ExactRank`; ``size``: r's scale;
    ``base``: r at the base build (None: unknown); ``limits``: per axis, the term r is along it alone in the limit;
    ``crossings``: where its exponents start or stop holding at step one; ``premises``: what it rests on (`stated`);
    ``lifted_by``: the transform whose `lag_lift` lifts R past step one (`LAG_LIFT`; None: R declared); ``terms``:
    the min's terms (R first, if read); ``derived``: the rank exponent along each axis; ``drifting``: the input-set
    term's inputs depend on trained parameters."""
    rank: str | ExactRank
    size: Scale
    base: int | None
    limits: tuple[tuple[str, BaseCount], ...]
    crossings: tuple[RankCrossing, ...]
    premises: tuple[Stated, ...]
    lifted_by: Transform | None
    terms: tuple[BaseCount, ...]
    derived: tuple[tuple[str, Fraction], ...]
    drifting: bool = False

    def __str__(self) -> str:
        # the base count and the growth apart: a fixed count of 4 (`ExactRank(ONE)`) is not the rank-one regime "one"
        regime = f"'{self.rank}'" if isinstance(self.rank, str) else str(self.rank)
        return f"r = {self.base} at the base, growth {_growth(self.size)} (regime {regime})"

    @functools.cached_property
    def bounds(self) -> tuple[tuple[RankCrossing, float | None, str], ...]:
        """(crossing, constant, regime) per axis and side: step one's crossings (constant 1); past it the most
        conservative of those, the lifted ones from `lag_lift` (`_lifted_crossings`) and, for a term undetermined
        there (R without a lag lift over its range along that axis, a drifting input set), unknown ones
        (`_unknown_lift`); regime "any" where the two coincide. A declared R has no lift: step one's crossings hold
        at every step."""
        read = self.lifted_by is not None
        moved = {"input_set"} if self.drifting and read else set()
        out = []
        for axis, derived in self.derived:
            ones = [(c, 1.0) for c in self.crossings if c.axis == axis]  # boundary: float — step one's constant
            try:
                lifted = ([pair for end in (0, 1) for pair in
                           _lifted_crossings(axis, derived, self.terms, self.lifted_by, end)] if read else None)
            except _NoLagLift:
                lifted = None
            unknown_terms = moved | {self.terms[0].input} if read and lifted is None else moved
            # each moving term's crossings, the others held: every crossing both cause involves the unknown one's side
            later = self._unknown_lift(axis, derived, unknown_terms) + (lifted or [])
            for holds, pick, unknown in (("above", max, math.inf), ("below", min, -math.inf)):
                def ratio(pair):
                    return unknown if pair[0].ratio is None else pair[0].ratio
                one = pick((pair for pair in ones if pair[0].holds == holds), key=ratio, default=None)
                past = pick((pair for pair in later if pair[0].holds == holds), key=ratio, default=None)
                conditional = past is not None and past[0].uses_lift and self.lifted_by.damped_quantities is not None
                out += ([(*one, "any")] if one is not None and one == past and not conditional else
                        [(*pair, regime) for pair, regime in ((one, "step one"), (past, "past step one"))
                         if pair is not None])
        return tuple(out)

    def _unknown_lift(self, axis: str, derived: Fraction,
                      moved: set[str]) -> list[tuple[RankCrossing, float | None]]:
        """The crossings past step one with the terms ``moved`` scaled by unknown factors: step one's, and an unknown
        "above" where a moved term (any, if r's own moved) of larger exponent may undercut r (none has a smaller one:
        r is the limit's)."""
        chosen = dict(self.limits)[axis]
        others = [term for term in self.terms if term != chosen]
        reach = others if chosen.input in moved else [term for term in others if term.input in moved]
        larger = [term for term in reach if term.size.get(axis) > derived]
        out = [(c, 1.0) for c in self.crossings if c.axis == axis]  # boundary: float — step one's constant
        if larger:
            term = min(larger, key=lambda t: (t.base, t.size.get(axis)))
            out.append((RankCrossing(axis, "above", derived, term.size.get(axis), None, (term, chosen)), None))
        return out

    @property
    def stated(self) -> tuple[Stated, ...]:
        """Its premises, with `INPUT_SET_DRIFT` for a drifting input set and `ROUTED_SELECTION` where a regime ends at
        one term per step."""
        selected = any(_ONE_TERM in crossing.counts for crossing, _, _ in self.bounds)
        return self.premises + ((INPUT_SET_DRIFT,) if self.drifting else ()) + ((ROUTED_SELECTION,) if selected else ())

    def crossovers_at(self, tensor: str) -> tuple[Crossover, ...]:
        """The `bounds` as change crossovers of a min (`Claim.terms_kind` "alternatives"): the lifted ones from
        `LAG_LIFT`'s enclosures, step one's from `_crossings`."""
        stated = self.stated
        claim = (FULL_RANK_GRADIENT if FULL_RANK_GRADIENT in self.premises else RANK_READING).name
        damped = self.lifted_by is not None and self.lifted_by.damped_quantities is not None
        return tuple(Crossover(
            tensor, "delta", c.axis, claim, "alternatives", c.derived, c.other,
            c.counts, c.ratio, 1, None if constant is None else Fraction(constant), (), True,
            stated + ((LAG_LIFT_UNDAMPED,) if damped and c.uses_lift and regime == "past step one" else ()),
            c.holds, regime) for c, constant, regime in self.bounds)


_ONE_TERM = BaseCount("one", "one outer-product term per step", ONE, 1)     # where a shrinking R's reading ends


def _meets(a: BaseCount, b: BaseCount, axis: str) -> list[certified.Term]:
    """The ratio along ``axis`` where ``a`` meets ``b`` (their exponents differ), as `certified` factors."""
    return [(Fraction(b.base) / Fraction(a.base), 1 / (a.size.get(axis) - b.size.get(axis)))]


def _compare(p: list[certified.Term], q: list[certified.Term]) -> int:
    """The sign of P - Q for the products ``p`` and ``q``, decided exactly (`core.sign_of_product`)."""
    return core.sign_of_product([*p, *((x, -g) for x, g in q)])


def _meeting(a: BaseCount, b: BaseCount, axis: str, up: bool | None = None) -> float:
    """`_meets` rounded to nearest, or outward (``up``: an "above" crossing's, else a "below" one's)."""
    terms = _meets(a, b, axis)
    return certified.product(terms) if up is None else certified.bound(terms, up)


class _NoLagLift(Exception):
    """A crossover search reaches a count with no derived lag lift."""


def _scaled(base, ratios: I, exponent: Fraction) -> I:
    """base ratio^exponent over ``ratios`` (positive), enclosed outward: by directed floats (`certified.bound`) inside
    the normal float range, else through enclosed logs, which do not saturate."""
    if ratios.hi < INF:
        ends = [certified.bound([(Fraction(base), 1), (Fraction(end), exponent)], up) for end in ratios
                for up in (0, 1)]
        if sys.float_info.min <= min(ends) and max(ends) < sys.float_info.max:   # boundary: float — unsaturated
            return I(Decimal(min(ends)), Decimal(max(ends)))
    log_base = I.of(base)
    logs = [I(ln_bounds(log_base.lo).lo, ln_bounds(log_base.hi).hi) + I.of(exponent) * ln_bounds(end)
            for end in ratios]
    return exp(I(min(x.lo for x in logs), max(x.hi for x in logs)))


def _met(a: BaseCount, b: BaseCount, axis: str) -> I:
    """`_meeting` enclosed outward."""
    return I(Decimal(_meeting(a, b, axis, False)), Decimal(_meeting(a, b, axis, True)))


@functools.lru_cache(maxsize=1 << 10)
def _lifted_crossings(axis: str, derived: Fraction, terms: tuple[BaseCount, ...],
                      transform: Transform, which: int) -> tuple[tuple[RankCrossing, float | None], ...]:
    """Safe-side crossings of the min of ``terms`` with R lifted by the selected end of L. Refuse unresolved
    meetings, unenclosed lifts and out-of-range ratios; leave the constant unknown where R may tie another term."""
    if not all(math.isfinite(term.base) for term in terms):    # boundary: float — a float base count's finiteness
        raise DerivationError(f"lifted crossings along {axis}: a non-finite base count in {terms}")
    uses, lift = terms[0], transform.lag_lift
    exponents = [Fraction(term.size.get(axis)) for term in terms]
    e_r = exponents[0]
    if lift is None or uses.base < 1 or lift.single_direction and (e_r > 0 or uses.base != 1):
        raise _NoLagLift
    if e_r >= 0 and all(e == derived for e in exponents):
        return ()
    r_one = _met(uses, _ONE_TERM, axis) if e_r < 0 else None         # where R = 1
    found = [meeting for other, e in zip(terms[1:], exponents[1:]) if e != e_r  # a tie in exponent changes no exponent
             for meeting in meetings(lift, which == 1, uses.base, e_r, other.base, e, r_one)]
    boxes = [meeting.box for meeting in found]
    for i, (a, e_a) in enumerate(zip(terms[1:], exponents[1:])):
        for b, e_b in zip(terms[i + 2:], exponents[i + 2:]):
            if e_a != e_b and a.base != b.base:
                box = _met(a, b, axis)
                if box.hi >= 1 and (r_one is None or box.lo <= r_one.hi):
                    boxes.append(box)
    if any(box.hi > Decimal(sys.float_info.max) for box in boxes):     # boundary: float — no float ratio holds it
        raise DerivationError(f"lifted crossings along {axis} of {terms}: a meeting may lie past the float range")
    if unresolved := [meeting.box for meeting in found if not meeting.isolated]:
        raise DerivationError(f"lifted crossings along {axis} of {terms}: R L may meet a term zero, one or several "
                              f"times in the ratio box {unresolved[0]} (a double root or an unsplit near-tangency)")
    top = r_one.lo if r_one is not None else INF
    points = sorted({DECIMAL_ONE, *(p for box in boxes for p in box if DECIMAL_ONE <= p < top)}
                    | ({top} if r_one is not None else set()))

    def lifted(ratios: I) -> I:        # L over ``ratios``
        q = _scaled(Fraction(1) / Fraction(uses.base), ratios, -e_r)
        ends = lift.enclose(float_bound(q.lo, False), float_bound(q.hi, True))
        value = ends.high if which == 1 else ends.low
        return I(Decimal(value[0]), Decimal(value[1]))

    def least(ratios: I) -> list[tuple[BaseCount, Fraction]]:     # the terms that may be the min over ``ratios``
        values = [_scaled(term.base, ratios, e) * (lifted(ratios) if term is uses else I(DECIMAL_ONE, DECIMAL_ONE))
                  for term, e in zip(terms, exponents)]
        ceiling = min(value.hi for value in values)
        return [(term, e) for term, e, value in zip(terms, exponents, values) if value.lo <= ceiling]

    mins, holds = [], []
    for lo, hi in zip(points, points[1:] + ([] if r_one is not None else [INF])):
        uncertain = any(box.lo < hi and lo < box.hi for box in boxes)
        possible = least(I(lo, hi) if uncertain else (I.of((Fraction(lo) + Fraction(hi)) / 2) if hi < INF
                                                       else I.of(2 * lo)))
        holds.append(all(e == derived for _, e in possible))
        mins.append(next((term for term, e in possible if e != derived), possible[0][0]))
    if r_one is not None:
        mins.append(_ONE_TERM)
        holds.append(False)

    def crossing(i, side):      # at points[i], between the min terms of segments i - 1 and i
        counts, point = [mins[i - 1], mins[i]], points[i]
        mates = []      # the terms of R's class (of ``derived`` or not) that may be least over the meeting's box
        if _ONE_TERM not in counts:
            around = [box for box in boxes if box.lo <= point <= box.hi]
            meeting = I(min(b.lo for b in around), max(b.hi for b in around)) if around else I(point, point)
            mates = [term for term, e in least(meeting) if (e == derived) == (e_r == derived)]
            ours = 0 if (e_r == derived) == (side == "below") else 1        # the side of R's class
            if mates == [uses] or counts[ours] is uses and mates and uses not in mates:
                counts[ours] = mates[0]     # R surely is, or is not, the term of its class that meets
        other = Fraction(counts[side == "below"].size.get(axis))
        c = RankCrossing(axis, side, derived, other, float_bound(point, side == "above"), tuple(counts),
                         uses_lift=not lift.constant)
        if uses not in mates:
            return c, 1.0  # boundary: float — the crossing's lift constant (R = 1, or R not least there: unlifted)
        value = lifted(I(point, point))
        if mates != [uses]:         # R or a term of its class meets: L or 1
            return c, 1.0 if value.lo == value.hi == DECIMAL_ONE else None  # boundary: float — the lift exactly one
        return c, float_bound(value.hi, True) if which == 1 else float_bound(value.lo, False)

    if not any(holds):          # the lift moved the base's min off the derived term: it holds nowhere
        counts = tuple(dict.fromkeys((mins[0], uses)))
        value = lifted(I(DECIMAL_ONE, DECIMAL_ONE))
        base = 1.0  # boundary: float — the base's crossing ratio
        return ((RankCrossing(axis, "below", derived, Fraction(mins[0].size.get(axis)), base, counts,
                              uses_lift=not lift.constant),
                 float_bound(value.hi, True) if which == 1 else float_bound(value.lo, False)),)
    out = []
    first = holds.index(True)
    end = next((i for i in range(first, len(holds)) if not holds[i]), None)
    if end is not None:
        out.append(crossing(end, "below"))
    start = len(holds) - 1 - holds[::-1].index(True)
    while start > 0 and holds[start - 1]:
        start -= 1
    if start > 0:
        out.append(crossing(start, "above"))
    return tuple(out)


def read_rank(geometry: ParamGeometry, lifted_by: Transform | None) -> RankReading:
    """The gradient's rank r = min(R, b_in, b_out) in the limit (`RANK_READING`): R the use count and the distinct-input
    cap, b_in / b_out the read fans; ``lifted_by``: the transform whose `lag_lift` lifts R past step one
    (`LAG_LIFT`). r is the terms' min on every ray: "full" if it is the fans' min there and a fan is r along every
    axis alone (`_limit`), "one" if r is fixed at one and the lag lift cannot raise it, else an `ExactRank` of it.
    Along each axis alone it holds above the last meeting with a term of larger exponent smaller at the base
    (`_crossings`); a joint ray's meetings are its projection's (`Graph.along`)."""
    terms, premises = _rank_terms(geometry)
    axes = sorted({axis for count in terms for axis in count.size.axes})
    limits = tuple((axis, _limit(terms, axis)) for axis in axes)
    ends = [term for _, term in limits] or [_limit(terms, None)]
    size = mono_min(count.size for count in terms)
    fan = size == geometry.read_fan_in.min(geometry.fan_out) and all(term.input in ("fan_in", "fan_out")
                                                                       for term in ends)
    rank: str | ExactRank = "full" if fan else ExactRank.reading(size)
    if not fan and size == ONE and all(term.base == 1 for term in ends):
        if lifted_by is None or (lift := lifted_by.lag_lift) is not None and lift.constant:
            rank = "one"
    derived = tuple((axis, size.get(axis)) for axis in axes)
    crossings = tuple(c for axis, term in limits for c in _crossings(axis, term, terms))
    return RankReading(rank, size, min(count.base for count in terms), limits, crossings,
                       (*premises, LAG_LIFT), lifted_by, tuple(terms), derived,
                       geometry.input_set is not None and geometry.input_drifts)


def _limit(terms, axis: str | None) -> BaseCount:
    """The term of min(``terms``) smallest along ``axis`` alone in the limit (None: at the base, nothing growing): of
    smallest exponent, then base; of terms tied there, one at most every other on every ray (an R that grows only
    along another axis is never below the fixed fan it ties), else R and the distinct-input cap first."""
    def order(c):
        return (0 if axis is None else c.size.get(axis), c.base)
    least = min(map(order, terms))
    tied = [c for c in terms if order(c) == least]
    return min(tied, key=lambda c: (not all(c.size.le(o.size) for o in tied), c.input not in ("uses", "input_set")))


def _rank_terms(geometry: ParamGeometry) -> tuple[list[BaseCount], tuple[Stated, ...]]:
    """The terms of r = min(R, b_in, b_out) (`read_rank`; R first, then the distinct-input cap last) and what R rests
    on (`_outer_products`); refused where a base is unknown."""
    uses, premises = _outer_products(geometry)
    terms = [uses, BaseCount("fan_in", "read fan-in", geometry.read_fan_in, geometry.base_read_fan_in),
             BaseCount("fan_out", "fan-out", geometry.fan_out, geometry.base_fan_out)]
    if (input_set := geometry.input_set) is not None:
        terms.append(BaseCount("input_set", "distinct inputs per step (summed over its uses)", *input_set))
    unknown = [count.what for count in terms if count.base is None]
    if unknown:
        raise DerivationError(f"rank 'auto': unknown base {'; '.join(unknown)} (declare base sizes and base_uses, or "
                              "trace the model)")
    return terms, premises


def full_rank_reading(geometry: ParamGeometry) -> RankReading | None:
    """`FULL_RANK_GRADIENT` checked against the distinct-input cap V, a fact of the model, where the uses per step are
    not declared (where they are the rank is read, `counts_declared`): refused where V is below both fans in the limit
    along an axis or a ray (or at the base, with no axis); else r = min(fans) holds along each axis above where V last
    meets the fan that is smaller there (`_crossings`; past step one a drifting V only rises). None without V or a
    base: the premise is then only stated."""
    fans = (BaseCount("fan_in", "read fan-in", geometry.read_fan_in, geometry.base_read_fan_in),
            BaseCount("fan_out", "fan-out", geometry.fan_out, geometry.base_fan_out))
    if geometry.input_set is None or None in (geometry.input_set[1], *(fan.base for fan in fans)):
        return None
    cap = BaseCount("input_set", "distinct inputs per step (summed over its uses)", *geometry.input_set)
    terms = (*fans, cap)
    axes = sorted({axis for count in terms for axis in count.size.axes})

    def below(fan, axis):           # V strictly below ``fan`` along ``axis`` alone in the limit (None: at the base)
        return ((0, cap.base) < (0, fan.base) if axis is None else
                (cap.size.get(axis), cap.base) < (fan.size.get(axis), fan.base))
    for axis in axes or [None]:
        if all(below(fan, axis) for fan in fans):
            along = "at the base" if axis is None else f"in the limit along {axis}"
            raise DerivationError(f"rank 'full' ({FULL_RANK_GRADIENT.name}): the {cap.what} ({cap.base} at the base, "
                                  f"exponents {cap.size}) cap the gradient's rank below both fans {along}; give "
                                  "rank='auto' (read off the graph) or the rank")
    r = geometry.read_fan_in.min(geometry.fan_out)
    if (ray := witness(r, cap.size)) is not None:
        raise DerivationError(f"rank 'full' ({FULL_RANK_GRADIENT.name}): the {cap.what} (exponents {cap.size}) cap "
                              f"the gradient's rank below both fans in the limit on the ray {ray_label(ray)}; give "
                              "rank='auto' (read off the graph) or the rank")
    limits = tuple((axis, _limit(fans, axis)) for axis in axes)
    crossings = tuple(c for axis, fan in limits for c in _crossings(axis, fan, terms))
    return RankReading("full", r, min(count.base for count in terms), limits, crossings, (FULL_RANK_GRADIENT,), None,
                       terms, tuple((axis, r.get(axis)) for axis in axes), geometry.input_drifts)


def _growth(size: Scale) -> str:
    """A count's growth exponents, "none" for a fixed count (Scale ONE)."""
    return "none" if size == ONE else str(size)


def _cap_size(cap: Mono | ExactRank) -> Scale:
    return cap.r if isinstance(cap, ExactRank) else cap


def counts_declared(geometry: ParamGeometry) -> bool:
    """Whether the graph declares every count rank "auto" reads (`read_rank`): the uses per step (a trace's or a
    measurement's base_uses), the fans' and the distinct inputs' base sizes, a routed share. There a rank "full" that
    the rules rest on (`FULL_RANK_GRADIENT`) is read instead (`declared_rank`)."""
    bases = (geometry.base_uses, geometry.base_read_fan_in, geometry.base_fan_out,
             *(() if geometry.input_set is None else (geometry.input_set[1],)))
    return None not in bases and UNRECORDED not in geometry.routed


def declared_rank(assumes: tuple, geometry: ParamGeometry, transform: Transform) -> bool:
    """Whether rules resting on ``assumes`` read their rank "auto": they rest on a full or capped rank
    (`FULL_RANK_GRADIENT`, `CAPPED_RANK_GRADIENT`), the graph declares the counts that read it (`counts_declared`), and
    under ``transform``'s cap those counts bind below it (else the cap stays, its premise stated)."""
    if not {FULL_RANK_GRADIENT, CAPPED_RANK_GRADIENT} & set(assumes) or not counts_declared(geometry):
        return False
    return transform.cap is None or read_rank(geometry, transform).size.le(_cap_size(transform.cap))


def check_rank_one(transform: Transform, geometry: ParamGeometry, first_step: bool = False) -> None:
    """A declared rank one (`RANK_ONE_GRADIENT`) checked against the declared counts (`counts_declared`): refused where
    r (`read_rank`, whichever term it is: uses, a fan, distinct inputs) is above one at the base, or its limit term
    is above one at the base or grows along an axis. ``first_step``: a first-step probe at the measured counts
    (`Optimizer.first_step_probe`) checks the base only. Under-declared counts leave it stated; a pretrained weight is
    checked against this graph's counts."""
    if RANK_ONE_GRADIENT not in transform.assumes or not counts_declared(geometry):
        return
    reading = None if first_step else read_rank(geometry, transform)
    base = min(count.base for count in _rank_terms(geometry)[0]) if reading is None else reading.base
    ends = () if reading is None else {term for _, term in reading.limits}
    if base > 1 or not (reading is None or (reading.size.le(ONE) and all(term.base == 1 for term in ends))):
        where = "" if reading is None else " and, in the limit, " + ", ".join(
            f"its {term.what} (base {term.base}, growth {_growth(term.size)})" for term in sorted(ends, key=str))
        try:
            with_settings(transform, rank="auto").resolved(geometry)
            advice = "give rank='auto' (read off the graph) or the rank"
        except (ValueError, DerivationError) as error:
            advice = (f"rank='auto' is refused too ({error}), so no rank of this transform fits these counts: drop "
                      "the setting that needs rank one, or train where each step's gradient is one outer product")
        raise DerivationError(f"rank 'one' ({RANK_ONE_GRADIENT.name}): the declared counts read a gradient of rank "
                              f"{base} at the base{where}; {advice}")


def step_one_rank(geometry: ParamGeometry) -> RankReading | None:
    """The rank a first step executes: read off the declared counts (`counts_declared`) with no lag lift (`read_rank`);
    None where they are not declared."""
    return read_rank(geometry, None) if counts_declared(geometry) else None


def full_rank_premise(assumes: tuple, geometry: ParamGeometry) -> RankReading | None:
    """Where rules resting on ``assumes`` rest on `FULL_RANK_GRADIENT`, that premise checked (`full_rank_reading`)."""
    return full_rank_reading(geometry) if FULL_RANK_GRADIENT in assumes else None




def _outer_products(geometry: ParamGeometry) -> tuple[BaseCount, tuple[Stated, ...]]:
    """R before the input-set cap, the uses per step, and what reading it rests on: a routed member's share k / N of
    them rests on `BALANCED_EXPOSURE`; a share that shrinks along an axis holds until one term per step (`_crossings`,
    `RankReading.stated`)."""
    what = "uses per step (batch x positions, summed over its uses)"
    shares = set(geometry.routed) - {None}
    if not shares:
        return BaseCount("uses", what, geometry.uses, geometry.base_uses), (RANK_READING,)
    if len(shares) > 1 or None in geometry.routed:
        raise DerivationError(f"rank 'auto': the uses select it at different routed shares {geometry.routed}; give the rank")
    (share,) = shares
    if share == UNRECORDED:
        raise DerivationError("rank 'auto': a routed member's share k / N is not recorded (no route exposure); give the "
                              "rank")
    size, base = use_terms(geometry.uses, geometry.base_uses, share)
    return (BaseCount("uses", f"its routed share k / N of the {what}", size, base),
            (RANK_READING, BALANCED_EXPOSURE))


def _crossings(axis: str, last: BaseCount, terms) -> list[RankCrossing]:
    """Along ``axis`` alone r = min of ``terms`` is ``last`` (`_limit`) on the min's last stretch, from its last meeting
    with a term of larger exponent smaller at the base: an "above" crossing there (the min's exponents only fall along
    an axis, so the derived one holds on no earlier stretch); a "below" one where a shrinking ``last`` (R, a routed
    share) falls below one term per step (`_ONE_TERM`), and a "below" one at the base if that comes first (the derived
    regime is nowhere)."""
    derived = last.size.get(axis)
    meets = [c for c in terms if c.size.get(axis) > derived and c.base < last.base]
    out, before = [], None
    if meets:       # of terms meeting it together (exactly), the one of larger exponent is the smaller just before
        def order(c, d) -> int:
            return (_compare(_meets(c, last, axis), _meets(d, last, axis))
                    or (c.size.get(axis) > d.size.get(axis)) - (c.size.get(axis) < d.size.get(axis)))
        before = max(meets, key=functools.cmp_to_key(order))
        out.append(RankCrossing(axis, "above", derived, before.size.get(axis), _meeting(before, last, axis, True),
                                (before, last)))
    if derived < 0:
        end = _meeting(last, _ONE_TERM, axis, False)
        if before is not None and _compare(_meets(last, _ONE_TERM, axis), _meets(before, last, axis)) <= 0:
            first = min(terms, key=lambda c: (c.base, c.size.get(axis)))       # r's term at the base
            return [RankCrossing(axis, "below", derived, first.size.get(axis), 1.0, (first, last))]  # boundary: float — base crossing's ratio
        out.append(RankCrossing(axis, "below", derived, Fraction(0), end, (last, _ONE_TERM)))
    return out


def _rank_cap(rank) -> Mono | ExactRank | None:
    """R as an exponent, or the rank itself (an `ExactRank`); None for "full" (R >= every fan). An unresolved "auto"
    has none: it is read off a parameter's geometry first (`Transform.resolved`)."""
    if rank == "auto":
        raise ValueError("rank 'auto' is unresolved: it is read off a parameter's geometry (`Transform.resolved`)")
    return None if rank == "full" else ONE if rank == "one" else rank


def descriptor_cap(cap: Mono | ExactRank | None) -> str:
    """A rank cap as a descriptor token (`Core/Structure.lean`'s `Cap`): `_` none, `exact` an `ExactRank` (whose value
    the core does not read), else the cap's mono (`Fields.parseMono`'s syntax)."""
    from .rulecheck_fields import mono         # (imports the primitives, which import this module)
    return "_" if cap is None else "exact" if isinstance(cap, ExactRank) else mono(cap)


def counted_rank(cap: Mono | ExactRank | None, b_in: Mono, b_out: Mono) -> Scale:
    """r = min(R, b_in, b_out) as an exponent (``cap``: R; None: R >= every fan); an `ExactRank` is r itself."""
    if isinstance(cap, ExactRank):
        return cap.r
    return b_in.min(b_out) if cap is None else b_in.min(b_out).min(cap)

POST_FILTER_NORMALISATION_MEMORY = Stated(
    "post-filter normalisation memory class",
    "Updates normalised after their momentum filter use the transform's declared fixed or horizon memory. "
    "Their batch/duration factors require the transform's own centred stationary averaged response and "
    "integrated covariance, which are not derived here; Adam's centred-response condition does not transfer, "
    "and a sign update has zero susceptibility for Rademacher noise.")

DAMPING_ABOVE_ROUNDOFF = Stated(
    "damping_above_roundoff",
    "A rotated step (SOAP) normalises each rotated coordinate, so the eigh roundoff left off the gradient's own "
    "diagonal (u ||L|| over an eigenvalue gap) is made O(1) wherever it exceeds eps: it needs eps / ||G||_op >~ C u r, u "
    "the eigenbasis's working dtype's unit roundoff, r the counted rank, C a numerical constant set by the spectrum's "
    "gaps (tests/test_soap_premises.py). At a fixed eps base the floor grows with r, a width crossover the derivation "
    "reports undetermined, past which the operator gains up to sqrt(r) (findings 2026-10-02, 2026-11-19).",
    gradient_rank=True, rank_floor=True)

UNCERTIFIED_INPUT_CAPTURE = Stated(
    "uncertified input capture",
    "kappa_in = H_U / tr(C_in) = Theta(1) for the executed update U (scale divided out) and its input second moment "
    "C_in, stated without a certificate: the step is not the one Muon's certified capture describes (a graft's norm "
    "part, a manifold's retraction, the exact polar factor). kappa_in is scale-free: it does not include `attained "
    "step magnitude`.")
ORTHOGONAL_INPUT_CAPTURE = Stated(
    "orthogonal input-covariance capture",
    "The learning-rate width exponent assumes kappa_in = Theta(1) (`uncertified input capture`) for the executed "
    "damped Newton-Schulz update; kappa_in ~ n^-z corrects it by +z/2. kappa_in is scale-free: its derived value "
    "carries the damping only through `damped normalisation floor`, a premise of the obligations, so it does not imply "
    "`attained step magnitude`, which is stated beside it. Each parameter's own-input, population, persistence and "
    "depth obligations are derived or stated in `Derivation.capture` (`capture.py`).")

ORTHOGONAL_MOMENTUM = 0.95      # Muon's fixed Nesterov momentum


@dataclass(frozen=True)
class Orthogonal(Transform):
    """Muon: ``form`` momentum (`Momentum`, Nesterov by default), then fixed-K Newton-Schulz (`newton_schulz.py`) over r = min(R, fan_in, fan_out)
    directions, R the gradient's rank per step (at most its hard outer-product terms). Damping normalises G by
    ||G||_F + eps; vectors run Adam.
    ``rank``: "full" (default) has R >= every fan; "one" has r = 1; a Mono sets R's exponent; an `ExactRank` sets
    r's exponent; "auto" reads the graph (`read_rank`). Momentum lifts R by the lag count (`LAG_LIFT`).
    ``branch``: "polar" (default, `newton_schulz.orthogonal_saturated_branch`): unit singular values, entries
    sqrt(r / (fan_in fan_out)); "linear" (`newton_schulz.ORTHOGONAL_LINEAR_BRANCH`): a^K G / ||G||_F, entries
    1/sqrt(fan_in fan_out), on a diffuse input law only. A fixed counted rank is polar (a given fixed R refuses
    "linear").
    ``orthogonaliser`` (`newton_schulz.Orthogonaliser`): the shipped quintic (default; not monotone) or the exact
    polar factor (monotone); every hook reads its declarations (`newton_schulz.OrthogonaliserRules`): its spectrum
    statement, whether it needs a flat spectrum, and whether the claims about `Ops.orthogonalise` (capture
    certificate, first-step coefficients) are about it (`proved_op`; the exact polar factor's capture is uncertified)."""
    rank: str | Mono = "full"
    branch: str = "polar"
    momentum: float = ORTHOGONAL_MOMENTUM      # the executed mu on fixed memory; slow memory executes beta1
    memory_class: MemoryClass = MemoryClass.FIXED
    form: Momentum = Momentum.NESTEROV
    orthogonaliser: Orthogonaliser = Orthogonaliser.NEWTON_SCHULZ
    executable = True
    normalises_after_filter = True
    @property
    def keeps_row_space(self):
        # U V^T: the polar factor of M has M's row space (the damping only scales M); bfloat16 rounding, lifted by the
        # quintic's linear gain, leaves it (`newton_schulz.bfloat16_saturated_branch`)
        return self.orthogonaliser.rules.formed is not Formed.BFLOAT16
    one_use_direction = OneUseDirection.GRADIENT      # M_1 a positive multiple of G: p(s) u v^T
    covariant = True            # the exact polar's rank cut is relative to the top singular value

    def sign_type(self, eps_vanishing):
        return False        # normalised as a whole: the polar factor (P450: Muon reads no non-PL kernel)

    def __post_init__(self):
        object.__setattr__(self, "memory_class", checked_memory_class(self.name, self.memory_class, False))
        if self.memory_class is not MemoryClass.FIXED and self.momentum != ORTHOGONAL_MOMENTUM:
            raise ValueError(f"transform {self.name}: momentum {self.momentum} with {self.memory_class.value} memory: "
                             "it runs the emitted beta1; momentum applies to fixed memory only")
        try:
            object.__setattr__(self, "form", Momentum(self.form))
        except ValueError:
            raise ValueError(f"transform {self.name}: unknown momentum form {self.form!r}") from None
        try:
            object.__setattr__(self, "orthogonaliser", Orthogonaliser(self.orthogonaliser))
        except ValueError:
            raise ValueError(f"transform {self.name}: unknown orthogonaliser {self.orthogonaliser!r}") from None
        object.__setattr__(self, "rank", _checked_rank("Orthogonal", self.rank))
        if self.branch not in ("polar", "linear"):
            raise ValueError(f"Orthogonal branch {self.branch!r}: 'polar' or 'linear'")
        if self.branch == "linear" and not self.orthogonaliser.rules.linear_branch:
            raise ValueError(f"Orthogonal: the {self.orthogonaliser} orthogonaliser has no linear branch")
        if self.branch == "linear" and self.rank in ("one", ExactRank(ONE)):
            raise ValueError("Orthogonal: a fixed rank keeps its normalised singular values Theta(1), so only the "
                             "polar branch applies")

    spectral = True

    @property
    def row_blocks(self):
        if not self.orthogonaliser.rules.linear_branch:
            return RowBlocks.SPANNED
        return RowBlocks.RATIO if self.branch == "linear" else RowBlocks.SPANNED_BAND

    @property
    def orthogonalised(self) -> Expression:
        """What Newton-Schulz runs on (`filtered`)."""
        return MOMENTUM

    @functools.cached_property
    def _norm(self) -> Expression:
        return Norm(self.orthogonalised, "||M||_F")      # `orthogonalise` divides by ||M||_F + eps

    @property
    def damped_quantities(self):
        rules = self.orthogonaliser.rules
        return None if rules.eps_inert else ((self._norm, rules.formed),)

    @functools.cached_property
    def output(self):
        return self.orthogonaliser.rules.record(self.orthogonalised / self._norm)

    @property
    def name(self):
        return "muon"

    def counted(self, fi: Mono, fo: Mono) -> Mono:
        """r = min(R, fan_in, fan_out) as an exponent: the counted rank of a flat update."""
        return counted_rank(self.cap, fi, fo)

    @property
    def spectrum_assumption(self) -> Stated:
        """What its orthogonaliser's output spectrum rests on at its branch."""
        return self.orthogonaliser.rules.spectrum(self.branch)

    @property
    def capture_assumptions(self) -> tuple:
        """The certified capture where its claims are about the executed op, else the uncertified one with attainment."""
        if self.orthogonaliser.rules.proved_op:
            return (ORTHOGONAL_INPUT_CAPTURE,)
        return (UNCERTIFIED_INPUT_CAPTURE, ATTAINED_STEP_MAGNITUDE)

    @property
    def step_form(self):
        return StepForm.MUON if self.orthogonaliser.rules.proved_op else None

    @property
    def assumes(self):
        common = (self.spectrum_assumption, *self.capture_assumptions)
        if self.cap == ONE:
            return (RANK_ONE_GRADIENT, *common)
        # polar's unit singular values make its lr rank-free (entries ~ sqrt(r), as the flat action reads them); the
        # linear branch's entries are not, so its lr reads the counted rank
        full = (FULL_RANK_GRADIENT,) if self.cap is None and self.branch == "linear" else ()
        flat = (FLAT_SPECTRUM,) if self.orthogonaliser.rules.flat_spectrum else ()
        return (*full, *flat, *common)

    @property
    def input_law(self):
        return Law.DIFFUSE if self.branch == "linear" else None

    @classmethod
    def variants(cls):
        return (cls(),)

    def _at(self, rank, fixed: bool) -> Transform:
        # a fixed counted rank keeps its normalised singular values Theta(1): polar
        return dataclasses.replace(self, rank=rank, branch="polar" if fixed else self.branch)

    def at_rank(self, rank) -> Transform:
        return self._at(rank, _checked_rank("Orthogonal", rank) in ("one", ExactRank(ONE)))

    def resolved(self, geometry: ParamGeometry) -> Transform:
        rank = self._read_rank(geometry)
        return self._at(rank, counted_rank(_rank_cap(rank), geometry.read_fan_in, geometry.fan_out) == ONE)

    @property
    def cap(self) -> Mono | None:
        return _rank_cap(self.rank)

    @property
    def descriptor(self):
        return f"spectral {descriptor_cap(self.cap)}"

    def entry(self, g, fi, fo):
        # claims.SPECTRAL_ENTRY_SCALE over r directions; polar: unit singular values; linear: a^K times those of
        # G / ||G||_F, flat over r (claims.FLAT_SINGULAR_VALUE at unit Frobenius norm)
        rank = self.counted(fi, fo)
        if self.branch == "polar":
            return _spectral_entry(ONE, rank, fi, fo)
        (sing,) = FLAT_SINGULAR_VALUE.exponent(frob=ONE, rank=rank)
        return _spectral_entry(sing, rank, fi, fo)

    def operator_bound(self, fi, fo):
        # Only the square, nominal-full-rank polar rule: ||P(M)||_op <= 1 at every rank, including zero.
        if self.cap is None and fi == fo and self.branch == "polar" and self.orthogonaliser.rules.unit_operator_bound:
            return ONE
        return None

    def eps(self, g, fi, fo):
        if self.orthogonaliser.rules.eps_inert:
            return None
        (out,) = ORTHOGONAL_DAMPING.exponent(frob=_frobenius(g, fi, fo))
        return out

    def below_damping_degree(self):
        return None if self.orthogonaliser.rules.eps_inert else 1

    def vectors(self):
        return Elementwise(memory_class=self.memory_class)

    def execute(self, g, state, t, betas, eps, *, weight=None):
        return self.orthogonalise(self.filtered(g, state, betas), eps)

    @classmethod
    def reads(cls, law):
        """An orthogonaliser's executed step (`Orthogonaliser.rules.execute`, lowered as the law was) on the
        zero-started EMA M of the gradient or on Nesterov's mu M + (1 - mu) G, at the eps the law holds."""
        from .step_law import Read
        if len(law.entries) != 1 or (mu := law.ema(law.entries[0], 1)) is None:
            return None
        (m,) = law.entries
        filtered = {Momentum.EMA: m.new, Momentum.NESTEROV_EMA: mu * m.new + (1 - mu) * law.g}
        def of(orthogonaliser):
            return lambda x, e: orthogonaliser(x, eps=e)
        for orthogonaliser in Orthogonaliser:
            run = of(orthogonaliser)
            for form, argument in filtered.items():
                eps = law.bound(lambda eps: law.executed(run, argument, eps), fixed=True)
                if eps is not None:
                    return Read(cls(momentum=law.value(mu), form=form, orthogonaliser=orthogonaliser),
                                (mu, mu), eps)
        return None

    def orthogonalise(self, m, eps):
        """The orthogonaliser's step on the filtered ``m``, its eps consumed on ``_norm`` (`damped.consumed`)."""
        return self.orthogonaliser(m, eps=eps, quantity=self._norm)

    @property
    def monotonicity(self):
        return self.orthogonaliser.rules.monotonicity

    def unit_ball(self):
        """U V^T is the spectral ball's LMO (exactly; Newton-Schulz approximates it)."""
        return UnitBall("matrix")

    @property
    def rules_read_lmo(self):
        return self.branch == "polar"   # unit singular values: U V^T's; the linear branch's are not

    def _mu(self, betas) -> float:
        """The executed momentum: ``momentum`` on fixed memory, else the emitted beta1 (the slow clock)."""
        return self.momentum if self.memory_class is MemoryClass.FIXED else betas[0]

    def filtered(self, g, state, betas):
        return self.form.step(g, state, self._mu(betas))

    @property
    def lag_lift(self) -> LagLift | None:
        """Its orthogonaliser's spectral energy over the filter's lags; None unless the executed filter is fixed (slow
        memory runs the emitted beta1, not ``momentum``) or, past one lag, without a declared energy."""
        filt = self.form.filter(self.momentum)
        lift = LagLift(filt, self.orthogonaliser.rules.lag_energy)
        if self.memory_class is not MemoryClass.FIXED or lift.energy is None and not lift.constant:
            return None
        return lift

    def limit_rule(self):
        from .tp.limits import ORTHOGONAL
        if self.orthogonaliser.rules.formed is Formed.BFLOAT16:
            raise LimitRefusal(f"limit of transform {self}: its bfloat16 rounding, lifted by the quintic's linear gain, "
                               "leaves the span of the gradient's factors with Theta(1) singular values "
                               "(`newton_schulz.bfloat16_saturated_branch`), which the limit's D K X^T cannot hold")
        return ORTHOGONAL

    def first_step(self, law, betas):
        """Muon's first step orthogonalises (1 + mu) G, which Newton-Schulz normalises by ||G||_F: the singular values
        s_j / ||G||_F of the gradient go through the executed quintic (claims.STEP_FIRST_ORDER_GAIN: p^5(1) = 0.6964 for
        one use), so the gain is Sum s_j p(s_j / ||G||_F) and the step's size sqrt(Sum p(.)^2). The exact polar factor
        maps every nonzero s_j to 1: `spectral_response` at power 0."""
        if not law.matrix:
            raise FirstStepRefused("first-step coefficients of Muon on a vector: it orthogonalises matrices (give "
                                   "vector parameters another optimizer with an `Assignment`)")
        return self.orthogonaliser.rules.first_step(law)

    def step_map(self, law):
        """M_1 is a positive multiple of G, so its map is its orthogonaliser's: the polar factor where that sends every
        nonzero singular value to one (`OrthogonaliserRules.polar`); the quintic's p(s / ||G||_F) is none."""
        return StepMap.POLAR if self.orthogonaliser.rules.polar else None

    def momentum_filter(self, betas):
        return self.form.filter(self._mu(betas))

    def unit_rows(self, geometry):
        """Q Q^T = I up to the band its stated saturated branch keeps the counted singular values in, when the counted
        rank min(R, fan_in, fan_out) is literally fan_out. Exponents decide that only where fan_out grows strictly
        slower than fan_in and than R ("full": R >= every fan by definition); equal exponents (fixed sizes, d_ff against
        d) leave it to sizes the engine does not read: False. The linear branch's singular values are a^K r^-1/2: False."""
        resolved, fo = self.resolved(geometry), geometry.fan_out
        cap = resolved.cap
        if isinstance(cap, ExactRank):          # exponents do not decide an exact rank is literally fan_out
            return False
        return (resolved.branch == "polar" and fo.strictly_below(geometry.read_fan_in)
                and (cap is None or fo.strictly_below(cap)))

    def full_rank(self):
        return dataclasses.replace(self, rank="full")

    def full_rank_rms(self, rows, cols):
        if self.branch == "linear":     # executed polar below min(rows, cols) ~ a^(2K): no shape-fixed RMS
            return None
        width = full_rank_rms_width(rows, cols)
        per_rank = float(ORTHOGONAL_FULL_RANK_RMS.value("frobenius_per_rank"))  # boundary: float — executed step's RMS
        return math.sqrt(per_rank / width)  # boundary: float — executed step's RMS


def _frobenius(entry: Mono, fi: Mono, fo: Mono) -> Mono:
    """Exponent of ||G||_F for a block with entries of scale ``entry`` (claims.ENTRY_FROBENIUS)."""
    (out,) = ENTRY_FROBENIUS.exponent(entry=entry, fan_in=fi, fan_out=fo)
    return out


def _spectral_entry(sing: Mono, rank: Mono, fi: Mono, fo: Mono) -> Mono:
    """Entry scale of U diag(sing) V^T with ``rank`` orthonormal columns (claims.SPECTRAL_ENTRY_SCALE)."""
    (out,) = SPECTRAL_ENTRY_SCALE.exponent(sing=sing, rank=rank, fan_in=fi, fan_out=fo)
    return out


def _singular(g: Mono, b_in: Mono, b_out: Mono, rank) -> Mono:
    """Singular values of a gradient block: ||G||_F spread over its counted rank r = min(R, b_in, b_out)
    (claims.FLAT_SINGULAR_VALUE)."""
    (out,) = FLAT_SINGULAR_VALUE.exponent(frob=_frobenius(g, b_in, b_out), rank=rank)
    return out


def _blocks(block, fi, fo):
    """(b_in, b_out): the preconditioned block's fans (a whole matrix if no block is given)."""
    return (fi, fo) if block is None else block


def _swapped(block):
    return None if block is None else (block[1], block[0])


DECLARED_MOMENTUM_FILTER = Stated(
    "declared momentum filter",
    "A non-executed transform's first-moment filter is declared, not checked against an execution "
    "(`sde.schedule` reads it).")


@dataclass(frozen=True)
class Kronecker(Transform):
    """Shampoo: Q(G) = L^-e_left G R^-e_right with L = G G^T, R = G^T G. For a rank-one G both share the
    eigenvalue lambda = ||G||_F^2, so Q(G) = lambda^-(e_left + e_right) G; the damping is added to L and R
    (eigenvalue units). e_left = e_right = 1/4 is the original Shampoo (~ orthogonalisation).
    ``block=(b_in, b_out)``: blocked Shampoo; each block has its own eigenvalue g^2 b_in b_out, and the
    blocks' contributions to an output add coherently (Qiu et al. B.5), so the action stays aligned.
    ``rank``: R as `Orthogonal`'s. Vectors run Adam. Executed unblocked: EMA statistics, inverse roots every
    ``every`` steps."""
    e_left: Fraction = Fraction(1, 4)       # exact rationals (a Fraction, int or 'p/q'; a float is refused)
    e_right: Fraction = Fraction(1, 4)
    block: tuple[Mono, Mono] | None = None
    rank: str | Mono = "full"
    every: int = 10          # executed: steps between inverse roots
    memory_class: MemoryClass = MemoryClass.SLOW
    bias_corrected = True
    covariant = True        # eps enters L + eps I and its clamp alike: both the damped Grams' grade
    formed = Formed.FLOAT32     # where its damped Grams, their inverse roots and its step are formed (`execute`)

    spectral = True
    keeps_second_moment = True
    second_moment_sized = True
    second_moment_bias_corrected = True
    keeps_sign = True       # each block's G times its own (lambda + eps)^-(e_left + e_right) > 0

    @property
    def also_reads(self):
        # its momentum is Adam's: where the statistics keep only the current gradient (b2 = 0) it holds directions
        # the roots lack; a diagonal gradient's entry m^ / (v^ + eps)^e of degree 1 - 2e != 0 is bounded over the run
        # for b1 < b2^min(e, 1/2); at e = 1/2 (degree 0) `check_betas`' step bound decides it
        total = self.e_left + self.e_right
        return (SHAMPOO_STEP_BOUND, *((POWER_DIRECTION_BOUND,) if step_degree(self, None) != 0 else ())) if total > 0 else ()

    def second_moment_statistics(self, geometry):
        return GRAM_STATISTICS

    def sign_type(self, eps_vanishing):
        return self.block is not None and eps_vanishing     # a block normalised by its own norm + eps (unblocked: whole)

    def __post_init__(self):
        object.__setattr__(self, "memory_class", checked_memory_class(self.name, self.memory_class))
        object.__setattr__(self, "rank", _checked_rank("Kronecker", self.rank, self.block))
        for side in ("e_left", "e_right"):
            if isinstance(value := getattr(self, side), float):     # 0.3 + 0.2 is not 1/2: the spelling would decide
                raise TypeError(f"Kronecker {side} = {value!r}: an exact rational (a Fraction or 'p/q'), not a float")
            object.__setattr__(self, side, frac(value))

    @functools.cached_property
    def _grams(self) -> tuple[Expression, Expression]:
        return State("L", Grade(second=2)), State("R", Grade(second=2))

    @property
    def damped_quantities(self):
        return tuple((gram, self.formed) for gram in self._grams)      # (L + eps I), (R + eps I)

    @functools.cached_property
    def output(self):
        left, right = self._grams
        return left ** -self.e_left * MOMENTUM * right ** -self.e_right

    @property
    def name(self):
        return "shampoo"

    @property
    def assumes(self):
        if self.rank == "one":
            return (RANK_ONE_GRADIENT, EIGENBASIS_DIAGONAL_GRADIENT)
        # s -> s^(1 - 2 (e_left + e_right)): at power 0 (U V^T) only the eps reads the spectrum
        spectrum = SPECTRUM_SIZED_EPS if self._powers == Fraction(1, 2) else FLAT_GRADIENT_SPECTRUM
        flat = (spectrum, EIGENBASIS_DIAGONAL_GRADIENT)
        return (FULL_RANK_GRADIENT, *flat) if self.cap is None else flat

    @property
    def executable(self):
        return self.block is None

    @property
    def _powers(self) -> Fraction:
        return self.e_left + self.e_right

    @property
    def row_blocks(self):
        # (L + eps)^-e_l G (R + eps)^-e_r = G (R + eps)^-(e_l + e_r): a bracket's upper end (a block's own step) only
        # for an operator-monotone x^(e_l + e_r), e_l + e_r <= 1/2. Blocked: a block of rows may straddle two slices,
        # and straddling blocks are negligible only for growing slices, which one declaration cannot see
        return RowBlocks.SPANNED if self.block is None and self._powers <= Fraction(1, 2) else None

    @property
    def one_use_direction(self):
        # (lambda + eps)^-(e_left + e_right) G; a block's own lambda scales each block differently
        return OneUseDirection.GRADIENT if self.block is None else None

    @classmethod
    def variants(cls):
        return (cls(),)

    def resolved(self, geometry: ParamGeometry) -> Transform:
        return dataclasses.replace(self, rank=self._read_rank(geometry))

    @property
    def cap(self) -> Mono | None:
        return _rank_cap(self.rank)

    @property
    def descriptor(self):
        return f"spectral {descriptor_cap(self.cap)}"

    def _lam(self, g, fi, fo):
        """Eigenvalue of L and R: the squared singular value (claims.GRAM_EIGENVALUE); a rank-one block's
        only singular value is ||G||_F."""
        b_in, b_out = _blocks(self.block, fi, fo)
        if self.rank == "one":
            sing = _frobenius(g, b_in, b_out)
        else:
            sing = _singular(g, b_in, b_out, counted_rank(self.cap, b_in, b_out))
        (out,) = GRAM_EIGENVALUE.exponent(sing=sing)
        return out

    def entry(self, g, fi, fo):
        lam_power = self._lam(g, fi, fo) * self._powers
        if self.rank == "one":
            (out,) = KRONECKER_RANK_ONE.exponent(entry=g, lam_power=lam_power)
            return out
        # Q maps every singular value s to s^(1 - 2e) (claims.KRONECKER_SINGULAR_MAP); entries are that singular
        # value spread over r = min(R, b_in, b_out) directions (claims.SPECTRAL_ENTRY_SCALE)
        b_in, b_out = _blocks(self.block, fi, fo)
        rank = counted_rank(self.cap, b_in, b_out)
        (sing,) = KRONECKER_SINGULAR_MAP.exponent(sing=_singular(g, b_in, b_out, rank), lam_power=lam_power)
        return _spectral_entry(sing, rank, b_in, b_out)

    def eps(self, g, fi, fo):
        (out,) = KRONECKER_DAMPING.exponent(lam=self._lam(g, fi, fo))
        return out

    def below_damping_degree(self):
        return 1

    def matched_memory(self) -> Passed:
        """Refreshed every step (``every`` 1): a reused root misses the gradients momentum carries since."""
        return self.every == 1

    def vectors(self):
        return Elementwise(memory_class=self.memory_class)

    def transposed(self):
        return dataclasses.replace(self, e_left=self.e_right, e_right=self.e_left, block=_swapped(self.block))

    @staticmethod
    def inverse_root(stat, power: float, eps: float, quantity=None):
        """(stat + eps I)^-power, eps also the eigenvalues' floor: one use of eps on ``quantity``
        (`damped.consumed`)."""
        import torch

        eps = consumed(eps, quantity, stat, spectrum=True)
        eye = torch.eye(stat.shape[0], device=stat.device, dtype=stat.dtype)
        vals, vecs = torch.linalg.eigh(stat + eps * eye)
        return (vecs * vals.clamp_min(eps).pow(-power)) @ vecs.T

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        import torch

        b1, b2 = betas
        if "m" not in state:
            state["m"] = torch.zeros_like(g)
            state["L"] = torch.zeros(g.shape[0], g.shape[0], device=g.device, dtype=g.dtype)
            state["R"] = torch.zeros(g.shape[1], g.shape[1], device=g.device, dtype=g.dtype)
        state["L"].mul_(b2).add_(g @ g.T, alpha=1 - b2)
        state["R"].mul_(b2).add_(g.T @ g, alpha=1 - b2)
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        stat_correction = _bias_correction(state, "stat", b2)
        m_correction = _bias_correction(state, "m", b1)
        working = working_dtype(self.formed, g.dtype)
        left, right = self._grams
        if (t - 1) % self.every == 0:
            state["PL"] = self.inverse_root((state["L"] / stat_correction).to(working), float(self.e_left), eps,  # boundary: float — executed inverse roots
                                            left)
            state["PR"] = self.inverse_root((state["R"] / stat_correction).to(working), float(self.e_right), eps,  # boundary: float — executed inverse roots
                                            right)
        else:
            reused(left)
            reused(right)
        return (state["PL"] @ (state["m"] / m_correction).to(working) @ state["PR"]).to(g.dtype)

    def first_step(self, law, betas):
        """Shampoo's first step: L = G G^T and R = G^T G (bias-corrected, so the statistics are the first gradient's), so
        Q(G) = L^-e_left G R^-e_right maps every singular value s_j to s_j^(1 - 2 (e_left + e_right)) on the same singular
        vectors (claim `kronecker_singular_map`), and the gain and step size are the spectral response of that power
        (`step_constants.spectral_response`). Taken at eps = 0, an upper bound: the damping added to L and R only lowers
        the gain and size. `eps`'s exponents keep eps / s_j^2 = O(1) (sized at the run's smallest gradient,
        `solve.size_eps`); a step still eps-damped by a deficit (`EPS_DAMPED_ONSET`) is loose by deficit^(2 (e_left +
        e_right)) ((eps / s_j^2)^(e_left + e_right)). Unexecuted blocks have no such first step."""
        if self.block is not None:
            raise FirstStepRefused("first-step coefficients of blocked Shampoo: each block has its own gradient spectrum")
        from .step_constants import spectral_response
        return spectral_response(law, float(1 - 2 * self._powers))  # boundary: float — numeric first-step constants

    def step_map(self, law):
        """s_j to s_j^(1 - 2 (e_left + e_right)) (`first_step`): the polar factor at power 0, G at power 1."""
        power = 1 - 2 * self._powers
        if self.block is not None or power not in (0, 1):
            return None
        return StepMap.POLAR if power == 0 else StepMap.LINEAR

    def momentum_filter(self, betas):
        return Filter.ema(betas[0])     # a non-executed variant's is declared (`DECLARED_MOMENTUM_FILTER`)

    def second_moment_filter(self, betas):
        # L and R; on a gradient diagonal in their eigenbases (`EIGENBASIS_DIAGONAL_GRADIENT`) each eigenvalue is one
        # coordinate's EMA of g^2, the step that coordinate's m / lambda^(e_left + e_right)
        return Filter.ema(betas[1]) if self.e_left + self.e_right > 0 else None

DEGENERATE_EIGENBASIS = Stated(
    "degenerate eigenbasis",
    "eigh picks any orthonormal basis of a repeated eigenvalue's eigenspace (on rank-deficient statistics, as on every "
    "non-square first step, the null space) by roundoff, so a gradient reaching it is normalised per coordinate of an "
    "arbitrary basis and the step is no exact function of L, R, the gradient and eps (tests/test_grades.py). Another "
    "basis re-mixes O(1) entries within the space, which changes no exponent only while the damping sits above the "
    "roundoff the gradient leaves there (`DAMPING_ABOVE_ROUNDOFF`).", gradient_rank=True)
STABLE_EIGENBASES = Stated(
    "stable_eigenbases",
    "The statistics' eigenbases and their slot order carry over each refresh within the moments' memory. The first "
    "moment is kept in the original coordinates and the second moment per rotated slot, so a crossing of eigenvalues "
    "divides a direction's history by another direction's second moment: the step is then unbounded (`rotated_damping`'s "
    "bound holds before the first refresh, and past it only at beta1 = 0).", gradient_rank=True)

@dataclass(frozen=True)
class Rotated(Transform):
    """SOAP: Adam in the eigenbasis of L (``left``) and/or R (``right``). Rotating a rank-one G on a side
    collects that side's norm into one coordinate, so the rotated gradient's entries are g plus half
    the rotated fans; Adam makes them O(1), and rotating back spreads them over the rotated fans.

    ``spread``: with EMA statistics of full rank the rotated gradient is not one coordinate: its mass
    spreads over (rotated fan)^spread coordinates on a rotated side. Adam makes every one O(1) and the
    rotations keep the Frobenius norm, so entries are (1 - spread) of the way from the rank-one value
    to Adam's O(1): spread = 0 is the rank-one model (Qiu et al.), spread = 1 is Adam's rules (dense).
    One value for both sides, or (left, right): the output side (backward signals) spreads far more
    than the input side (measured ~0.75 vs ~0.2, `experiments/soap_spectrum.py`); the hidden lr is
    n^-(left + right)/2. The theory does not fix it; it is a structural input like P_eff.
    ``decay`` derives it instead: the eigenvalue decay exponent a (lam_i ~ i^-a, one value or (left, right)) of the
    gradient's covariance on each rotated side, from which the rotated energy's participation ratio grows like
    fan^clip(2 (1 - a), 0, 1) (`gradient_spectrum`, a random-matrix derivation under `GAUSSIAN_GRADIENT`). The decay is
    still a structural input (probe-measured), one level below the spread. Give ``spread`` or ``decay``, not both.
    ``spread`` is the exponent over scaling axes (asymptotic); a participation ratio measured over a narrow range of
    widths is a local slope, which for decays a >~ 0.7 is well above it (a = 1: ~0.33 over 128-512, asymptote 0;
    `gradient_spectrum.participation` gives the finite-width value).
    ``rank``: two-sided as `Kronecker`'s (spread / decay only at "one"); one-sided needs a declared rank one to
    collect the rotated side into one coordinate.
    Vectors run Adam. Executed two-sided and unblocked. No `lag_lift`: its second moment stays in the coordinates
    it was accumulated in, which a basis refresh reorders, so past the first refresh (at beta1 > 0) an older lag can be
    divided by ~eps."""
    left: bool = True
    right: bool = True
    block: tuple[Mono, Mono] | None = None       # (b_in, b_out): blocked SOAP rotates within blocks
    rank: str | Mono = "full"
    spread: Fraction | tuple[Fraction, Fraction] = Fraction(0)
    decay: Fraction | tuple[Fraction, Fraction] | None = None    # covariance spectrum decay a: spread from it
    every: int = 10          # executed: steps between eigenbasis refreshes
    memory_class: MemoryClass = MemoryClass.SLOW
    bias_corrected = True
    keeps_second_moment = True
    second_moment_sized = True
    # not covariant: its eps also enters eigh(L + eps I) at sqrt(v)'s grade, not L's, and a degenerate eigenspace's
    # basis is the solver's choice (`DEGENERATE_EIGENBASIS`), which a rescaled L need not repeat
    covariant = False
    second_moment_bias_corrected = True
    eigenbasis_formed = Formed.FLOAT32      # where it decomposes L + eps I and R + eps I (`execute`)

    def second_moment_statistics(self, geometry):
        return GRAM_STATISTICS

    def sign_type(self, eps_vanishing):
        return eps_vanishing        # Adam in the rotated basis

    def __post_init__(self):
        object.__setattr__(self, "memory_class", checked_memory_class(self.name, self.memory_class))
        if self.decay is not None and self.spread != 0:
            raise ValueError(f"Rotated: give the spread ({self.spread}) or the spectral decay ({self.decay}), not both")
        if not all(0 <= s <= 1 for s in self._spreads):
            raise ValueError(f"Rotated spread {self.spread}: each side's spread is in [0, 1]")
        object.__setattr__(self, "rank", _checked_rank("Rotated", self.rank, self.block))
        if self.rank != "auto" and (why := self._unmodelled(self.rank)):
            raise DerivationError(f"Rotated rank {repr(self.rank) if isinstance(self.rank, str) else self.rank}: {why}")

    def _unmodelled(self, rank) -> str | None:
        """Why it has no model at the resolved ``rank``; None: it has one."""
        if not (self.left and self.right) and rank != "one":
            return "one-sided SOAP has only the rank-one model (rank 'one')"
        if self.left and self.right and _rank_cap(rank) != ONE and (self.decay is not None or self.spread != 0):
            return "two-sided SOAP reads a spread or decay only in the rank-one regime 'one'"
        return None

    @property
    def spectral(self):
        return self.left and self.right and self.block is None

    @functools.cached_property
    def _root(self) -> Expression:
        return State("v", Grade(second=2)) ** Fraction(1, 2)

    @functools.cached_property
    def shifted_quantities(self):
        # L + eps I and R + eps I before eigh: eps shifts every eigenvalue alike, so it moves no eigenvector
        return State("L", Grade(second=2)), State("R", Grade(second=2))

    @property
    def damped_quantities(self):
        # sqrt(v) + eps in the state's dtype; the eps in eigh(L + eps I) shifts every eigenvalue alike, so it moves no
        # eigenvector
        return ((self._root, Formed.STATE),)

    @functools.cached_property
    def output(self):
        basis = State("Q", Grade())     # the eigenbases of L, R: grade 0 up to `DEGENERATE_EIGENBASIS`
        return basis * MOMENTUM / self._root * basis

    @property
    def also_reads(self):
        return (ROTATED_DAMPING,)       # its step bound, which the flat model does not read

    @property
    def name(self):
        return "soap"

    @property
    def assumes(self):
        # the gradient diagonal in its statistics' eigenbases: U V^T flat (any spectrum: only the eps reads it), one
        # coordinate at rank one; a spread reading already reads its rotated mass off the diagonal
        diagonal = (EIGENBASIS_DIAGONAL_GRADIENT, DAMPING_ABOVE_ROUNDOFF)
        if self._flat:
            flat = (SPECTRUM_SIZED_EPS, FLAT_SPECTRUM, *diagonal)
            regime = (FULL_RANK_GRADIENT, *flat) if self.cap is None else flat
        else:
            derived = () if self.decay is None else (GAUSSIAN_GRADIENT,)
            regime = (RANK_ONE_GRADIENT, *derived, *(diagonal if self._own_eigenbases else ()))
        return (*regime, DEGENERATE_EIGENBASIS, STABLE_EIGENBASES)

    def resolved(self, geometry: ParamGeometry) -> Transform:
        reading = self.rank_reading(geometry)
        if reading is not None and (why := self._unmodelled(reading.rank)):
            raise DerivationError(f"Rotated rank 'auto' read {reading}: {why}")
        return dataclasses.replace(self, rank=self.rank if reading is None else reading.rank)

    @property
    def cap(self) -> Mono | None:
        return _rank_cap(self.rank)

    @property
    def _flat(self) -> bool:
        """Two-sided at a rank other than one: Adam on the singular values, U V^T while the gradient stays diagonal in
        the statistics' eigenbases (`EIGENBASIS_DIAGONAL_GRADIENT`) above the roundoff (`DAMPING_ABOVE_ROUNDOFF`). The
        entry and eps model's split, not the structure (the core's, which reads the same fields)."""
        return self.left and self.right and self.cap != ONE

    @property
    def executable(self):
        return self.left and self.right and self.block is None

    @property
    def row_blocks(self):
        # U f(S) V^T = G h(G^T G) only while G is diagonal in its statistics' eigenbases: where its premises state
        # that (two-sided, unblocked; a spread's off-diagonal mass breaks it), else not derived
        return RowBlocks.SPANNED if self.spectral and EIGENBASIS_DIAGONAL_GRADIENT in self.assumes else None

    @property
    def one_use_direction(self):
        # two-sided: one rotated coordinate, made +-1 and rotated back, G / ||G||_F (`DAMPING_ABOVE_ROUNDOFF`); one side
        # or blocks: neither
        return OneUseDirection.GRADIENT if self.executable else None

    @classmethod
    def variants(cls):
        return (cls(),)

    @property
    def _spreads(self) -> tuple[Fraction, Fraction]:
        if self.decay is not None:                # derived: the participation ratio of a power-law spectrum
            a = self.decay if isinstance(self.decay, tuple) else (self.decay, self.decay)
            return spread_exponent(a[0]), spread_exponent(a[1])
        s = self.spread if isinstance(self.spread, tuple) else (self.spread, self.spread)
        return Fraction(s[0]), Fraction(s[1])

    @property
    def _own_eigenbases(self) -> bool:
        """Both sides rotated into the gradient's own eigenbases (spread 0): the eps's one rotated coordinate, blocked
        or not (the structure is the core's)."""
        return self.left and self.right and self._spreads == (0, 0)

    @property
    def descriptor(self):
        sides = " ".join(str(int(side)) for side in (self.left, self.right))
        return (f"rotated {sides} {' '.join(map(str, self._spreads))} {int(self.block is not None)} "
                f"{descriptor_cap(self.cap)}")

    def _sides(self, fi, fo) -> dict:
        """Fans each rotated side collects into one coordinate (spread s: fan^(1-s), an assumption; unrotated: 1)."""
        b_in, b_out = _blocks(self.block, fi, fo)
        s_left, s_right = self._spreads
        return dict(rotated_out=b_out * (1 - s_left) if self.left else ONE,
                    rotated_in=b_in * (1 - s_right) if self.right else ONE)

    def _rotated(self, fi, fo):
        """The norm a rotation collects into one coordinate (claims.ROTATED_DAMPING with grad = 1)."""
        (out,) = ROTATED_DAMPING.exponent(grad=ONE, **self._sides(fi, fo))
        return out

    def entry(self, g, fi, fo):
        if self._flat:          # = U V^T over r = min(R, b_in, b_out) directions
            b_in, b_out = _blocks(self.block, fi, fo)
            return _spectral_entry(ONE, counted_rank(self.cap, b_in, b_out), b_in, b_out)
        return -self._rotated(fi, fo)

    def eps(self, g, fi, fo):
        if self._flat:          # Adam on the singular values
            b_in, b_out = _blocks(self.block, fi, fo)
            return _singular(g, b_in, b_out, counted_rank(self.cap, b_in, b_out))
        (out,) = ROTATED_DAMPING.exponent(grad=g, **self._sides(fi, fo))     # claims.ROTATED_DAMPING
        return out

    def eps_crossovers(self, tensor, geometry):
        """Its eps reads the gradient diagonal in its statistics' eigenbases; past step one v also sums gradients that
        basis was not formed from, whose mass spreads over the rotated coordinates by an amount the theory does not fix
        (up to Adam's dense reading): undetermined there (regime "past step one")."""
        fi, fo = geometry.read_fan_in, geometry.fan_out
        own, dense = self.eps(ONE, fi, fo), self.vectors().eps(ONE, fi, fo)
        steps = BaseCount("accumulated_steps", "steps the rotated second moment sums", ONE, None)
        return tuple(Crossover(tensor, "damped", axis, ROTATED_DAMPING.name, "alternatives", own.get(axis),
                               dense.get(axis), (steps,), None, 1, None, (), True, (EIGENBASIS_DIAGONAL_GRADIENT,),
                               regime="past step one")
                     for axis in sorted(own.axes | dense.axes) if own.get(axis) != dense.get(axis))

    def below_damping_degree(self):
        return 1

    def vectors(self):
        return Elementwise(memory_class=self.memory_class)

    def transposed(self):
        spread = self.spread if not isinstance(self.spread, tuple) else self.spread[::-1]
        decay = self.decay if not isinstance(self.decay, tuple) else self.decay[::-1]
        return dataclasses.replace(self, left=self.right, right=self.left, block=_swapped(self.block), spread=spread,
                                   decay=decay)

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        import torch

        b1, b2 = betas
        if "m" not in state:
            state["m"] = torch.zeros_like(g)
            state["v"] = torch.zeros_like(g)
            state["L"] = torch.zeros(g.shape[0], g.shape[0], device=g.device, dtype=g.dtype)
            state["R"] = torch.zeros(g.shape[1], g.shape[1], device=g.device, dtype=g.dtype)
        state["L"].mul_(b2).add_(g @ g.T, alpha=1 - b2)
        state["R"].mul_(b2).add_(g.T @ g, alpha=1 - b2)
        state["m"].mul_(b1).add_(g, alpha=1 - b1)
        stat_correction = _bias_correction(state, "stat", b2)
        m_correction = _bias_correction(state, "m", b1)
        for side, key, gram in zip(("QL", "QR"), ("L", "R"), self.shifted_quantities):
            if (t - 1) % self.every:
                reused(gram)
                continue
            stat = (state[key] / stat_correction).to(working_dtype(self.eigenbasis_formed, g.dtype))
            eye = torch.eye(stat.shape[0], device=g.device, dtype=stat.dtype)
            state[side] = torch.linalg.eigh(stat + consumed(eps, gram, stat, spectrum=True) * eye)[1].to(g.dtype)
        ql, qr = state["QL"], state["QR"]
        rotated = ql.T @ g @ qr
        state["v"].mul_(b2).addcmul_(rotated, rotated, value=1 - b2)
        v_correction = _bias_correction(state, "v", b2)
        m_rotated = ql.T @ (state["m"] / m_correction) @ qr
        root = (state["v"] / v_correction).sqrt()
        return ql @ (m_rotated / (root + consumed(eps, self._root, root))) @ qr.T     # rotated: not the stored rows

    def first_step(self, law, betas):
        """SOAP's first step, two-sided: the rotated gradient Q_L^T G Q_R of the first statistics is diagonal (the singular
        values s_j, zero off the r = rank G diagonal entries; eigh's column signs cancel), and Adam's first step is its
        sign, so the step is U V^T for any spectrum: the gain is the nuclear norm Sum_j s_j and ||T(G)||_F = sqrt(r)
        (the rotations keep inner products and norms). Taken at eps = 0, an upper bound: a damping only lowers it
        (`DAMPING_ABOVE_ROUNDOFF` keeps roundoff from filling the off-diagonal entries). One-sided or blocked rotations
        are not executed: the rotated gradient is then S V^T with a random direction, not computed here."""
        if not (self.left and self.right) or self.block is not None:
            raise FirstStepRefused("first-step coefficients of one-sided or blocked SOAP (not executed)")
        from .step_constants import spectral_response
        return spectral_response(law, 0.0)  # boundary: float — numeric first-step constants

    def step_map(self, law):
        """Two-sided and unblocked, U V^T (`first_step`)."""
        return StepMap.POLAR if self.left and self.right and self.block is None else None

    def momentum_filter(self, betas):
        return Filter.ema(betas[0])     # a non-executed variant's is declared (`DECLARED_MOMENTUM_FILTER`)

    def second_moment_filter(self, betas):
        return Filter.ema(betas[1])     # each rotated slot's v (`STABLE_EIGENBASES`: the slot keeps its history)

@dataclass(frozen=True)
class Grafted(Transform):
    """Q1#Q2: the direction of Q2 with the Frobenius norm of Q1 (e.g. Adam#Shampoo): entries as Q1 (claim
    `graft_norm`), action on inputs as Q2's (its structure and rank cap: a positive multiple of Q2(G)), so the lr
    holds at any stable rank the cap reads, not only Qiu et al.'s Θ(1) one (B.4). Vectors follow Q1 (the norm's
    transform). If both components use damping, execution requires their exponents to agree because an optimizer
    group supplies only one damping scalar. Its rows are the direction's, so its capture is the direction's (the
    norm's shape is not executed); the lr from the norm rests on it."""
    norm: Transform
    direction: Transform

    @property
    def bias_corrected(self) -> bool:
        return self.norm.bias_corrected      # the step's scale is the norm's

    def step_scale_filter(self, betas):
        return self.norm.step_scale_filter(betas)

    @property
    def memory_class(self):
        return _composed_memory_class(self.name, self.norm, self.direction)

    @property
    def normalises_after_filter(self):
        return self.norm.normalises_after_filter

    @property
    def weight_relative(self):
        return self.norm.weight_relative

    @property
    def keeps_second_moment(self):
        return self.norm.keeps_second_moment or self.direction.keeps_second_moment

    @property
    def second_moment_sized(self):
        # the norm part's v sets the Frobenius size; the direction's sets each entry's share of it
        return self.norm.second_moment_sized or self.direction.second_moment_sized

    @property
    def second_moment_bias_corrected(self):
        return all(part.second_moment_bias_corrected for part in (self.norm, self.direction)
                   if part.keeps_second_moment)

    @property
    def uncorrected_damped_moment(self):
        # per part: one part's uncorrected V reaches only its own damping
        return self.norm.uncorrected_damped_moment or self.direction.uncorrected_damped_moment

    def second_moment_statistics(self, geometry):
        """Both parts', each kept in its own state ("norm", "direction")."""
        parts = {key: part.second_moment_statistics(geometry) for key, part in (("norm", self.norm),
                                                                                 ("direction", self.direction))}
        reason = next((found for found in parts.values() if isinstance(found, str)), None)
        return reason or tuple(dataclasses.replace(statistic, label=f"{key} {statistic.label}")
                               for key, found in parts.items() for statistic in found)

    @property
    def separate_damping(self):
        # The norm supplies the step scale. The direction's first moment need not have that filter or correction.
        direction_first = any(g.first for q in self.direction.damping or () for g in q.grades)
        return self.norm.separate_damping or (direction_first and not self.fixed_multiple)

    @property
    def damped_quantities(self):
        parts = tuple(q for part in (self.norm, self.direction) for q in part.damped_quantities or ())
        return parts or None

    @property
    def shifted_quantities(self):
        return self.norm.shifted_quantities + self.direction.shifted_quantities

    @property
    def clip_premise(self):
        return self.norm.clip_premise       # the step's Frobenius norm is the norm part's; the direction's is divided out

    @property
    def covariant(self):
        return self.norm.covariant and self.direction.covariant     # ||Q1|| Q2 / ||Q2||: both parts' states run

    def sign_type(self, eps_vanishing):
        return self.direction.sign_type(eps_vanishing)    # ||Q1|| Q2 / ||Q2||: Q2's entries up to one global scale

    @property
    def keeps_row_space(self):
        return self.direction.keeps_row_space       # the step is a positive multiple of the direction's

    @property
    def one_use_direction(self):
        return self.direction.one_use_direction

    def step_map(self, law):
        return self.direction.step_map(law)        # Q2(G) times ||Q1(G)||_F / ||Q2(G)||_F

    def unit_rows(self, geometry):
        """The direction's rows times ||Q1||_F / ||Q2||_F: fixed where both parts' rows are (Q1's norm is then fixed)."""
        return self.direction.unit_rows(geometry) and self.norm.unit_rows(geometry)

    @property
    def needs_attained_step(self):
        """Either part's: the norm sizes the step, the direction shapes it."""
        return self.norm.needs_attained_step or self.direction.needs_attained_step

    @property
    def executable(self):
        return self.norm.executable and self.direction.executable

    @functools.cached_property
    def output(self):
        """||Q1(G)||_F Q2(G) / ||Q2(G)||_F: Q1's grade."""
        direction = self.direction.output
        size = Norm(self.norm.output, "||Q1||_F", whole=True)
        return size * direction / Norm(direction, "||Q2||_F", whole=True)

    @property
    def linear(self):
        # ||Q1(G)|| Q2(G) / ||Q2(G)|| is Q1(G) only when the two are one linear transform
        return self.norm.linear and self.direction == self.norm

    @property
    def name(self):
        return f"{self.norm.name}#{self.direction.name}"

    @property
    def assumes(self):
        norm = uncertified_capture(self.norm.assumes)
        # the eps min (`eps`) is taken where the parts' eps exponents differ, read on a symbolic ray
        probe = (Mono.of(gradient=1), Mono.of(fan_in=1), Mono.of(fan_out=1))
        epses = {eps for part in (self.norm, self.direction) if (eps := part.eps(*probe)) is not None}
        shared = (SHARED_DAMPING,) if len(epses) == 2 else ()
        return tuple(dict.fromkeys(with_rank_premise(self, norm + self.direction.assumes + shared,
                                                     self.direction.assumes)))

    @property
    def descriptor(self):
        return self.direction.descriptor

    @property
    def keeps_sign(self):
        return self.direction.keeps_sign      # times the norm's positive scale

    @property
    def cap(self):
        return self.direction.cap

    @property
    def unresolved_rank(self):
        return self.norm.unresolved_rank or self.direction.unresolved_rank

    @property
    def input_law(self):
        laws = {self.norm.input_law, self.direction.input_law} - {None}
        if len(laws) > 1:
            raise DerivationError(f"graft {self.name}: its components need different input laws {sorted(laws)}")
        return next(iter(laws), None)

    def transposed(self):
        return Grafted(self.norm.transposed(), self.direction.transposed())

    @property
    def fixed_multiple(self) -> bool:
        return self.norm == self.direction        # equal parts execute the same step: the graft adds no scale

    def operator_bound(self, fi, fo):
        return self.direction.operator_bound(fi, fo) if self.fixed_multiple else None

    def resolved(self, geometry):
        return Grafted(self.norm.resolved(geometry), self.direction.resolved(geometry))

    def lifted_by(self, geometry):
        """Itself (no per-lag response: the norm part sets the step's Frobenius norm) where a part reads (both read the
        one shared reading)."""
        return self if any(part.rank_reading(geometry) is not None for part in (self.direction, self.norm)) else None

    def entry(self, g, fi, fo):
        (out,) = GRAFT_NORM.exponent(norm_entry=self.norm.entry(g, fi, fo))
        return out

    def full_rank(self):
        return Grafted(self.norm.full_rank(), self.direction.full_rank())

    def full_rank_rms(self, rows, cols):
        return self.norm.full_rank_rms(rows, cols)      # its Frobenius norm is the norm part's

    def eps(self, g, fi, fo):
        """Its parts' one eps: the smaller damped quantity's on every ray (`SHARED_DAMPING`)."""
        return mono_min(eps for part in (self.norm, self.direction) if (eps := part.eps(g, fi, fo)) is not None)

    def below_damping_degree(self):
        if self.norm.below_damping_degree() is None and self.direction.below_damping_degree() is None:
            return None         # neither part is damped
        probe = Mono.of(gradient=1)
        return (self.norm.entry(probe, ONE, ONE) + self.direction.entry(probe, ONE, ONE)).get("gradient")

    @property
    def spectral(self):
        return self.direction.spectral

    def vectors(self):
        return self.norm.vectors()

    def execute(self, g, state, t, betas, eps, *, weight=None):
        self._executed()
        norm = self.norm.execute(g, state.setdefault("norm", {}), t, betas, eps, weight=weight)
        direction = self.direction.execute(g, state.setdefault("direction", {}), t, betas, eps, weight=weight)
        requested_norm = scaled_l2(norm.to(working_dtype(Formed.FLOAT32, norm.dtype)))[1]
        unit, direction_norm = scaled_l2(direction.to(working_dtype(Formed.FLOAT32, direction.dtype)))
        if direction_norm == 0:
            if requested_norm == 0:
                return direction.clone()
            raise ValueError(f"graft {self.name}: zero direction with nonzero requested norm")
        return (unit * requested_norm.to(unit.dtype)).to(direction.dtype)

    def momentum_filter(self, betas):
        return self.direction.momentum_filter(betas)     # each step a positive multiple of the direction's

    def step_bounds(self, betas):
        return self.norm.step_bounds(betas)      # its size is the norm part's

    @property
    def step_size_fixed(self):
        return self.norm.step_size_fixed

    def zero_state_term(self, betas):
        return self.direction.zero_state_term(betas)

    def first_step(self, law, betas):
        """The direction of Q2 with the Frobenius norm of Q1: T(G) = ||Q1(G)||_F Q2(G) / ||Q2(G)||_F, so the step's size is
        Q1's and the gain is Q1's size times Q2's gain per unit step (both read on the same fixed draw of the gradient's
        spectrum, so the ratio is taken within one realisation, not of independent means)."""
        from .step_constants import StepResponse
        norm, direction = self.norm.first_step(law, betas), self.direction.first_step(law, betas)
        return StepResponse(norm.fro * direction.gain / direction.fro if direction.fro > 0 else 0.0, norm.fro)  # boundary: float — numeric first-step constants


# ----- executed transform registry -------------------------------------------------------------------------

def check_betas(transform: Transform, betas: tuple[float, float], name: str) -> None:
    """Refuse ``betas`` outside any interval of `Transform.beta_domain`, naming the claim and its hypothesis, and where
    the core proves a step of gradient degree 0 unbounded over the run (claim `step_bound` (e); for bias-corrected Adam
    on its executed step, `Core.Time.stepBound_adam_unbounded`), naming the witness."""
    for claim, hypotheses in transform.beta_domain().items():
        for r in hypotheses:
            if not r.holds(betas):
                raise ValueError(f"param group {name!r}: betas {tuple(betas)} are outside claim {claim}'s hypothesis "
                                 f"{r.describe(betas)} (a step reading {transform.name} rests on holds only there)")
    if not all(0 <= b < 1 for b in betas):
        return      # the range is the beta-domain claims' (above); the core decides at betas in [0, 1)
    bounds = () if transform.step_size_fixed else transform.step_bounds(Gaps.betas())
    if bounds and step_degree(transform, None) != 0:
        return      # a step of gradient degree d != 0 is bounded against the history's scale M^d: its beta domain carries it
    for numerator, denominator in bounds:
        bound = core.step_bound(tuple(betas), numerator, denominator)
        if bound.verdict == "unavailable":
            raise DerivationError(f"param group {name!r}: {core.UNAVAILABLE.name}: {transform.name}'s step bound "
                                  f"(claim {STEP_BOUND.name}) is decided {core.NOT_BUILT}")
        if bound.verdict == "unsupported":
            witness = f"its numerator weighs lag {bound.lag}, which its second moment does not (a large gradient there, a unit one at a supported lag)"
        elif bound.verdict == "growing":
            r, rho = bound.ratios
            witness = (f"a numerator ratio {float(r):.6g} with r^2 >= the second moment's {float(rho):.6g} (the "  # boundary: float — witness message text
                       "gradient a_k / b_k at lag k)")
        else:
            continue        # bounded, or undecided: the step's stated bound carries it
        reading = "" if transform.second_moment_entrywise else ", on a one-entry gradient, where its second moment is the entry's"
        factor = (f", times a positive factor (stated: {', '.join(a.name for a in transform.own_assumptions)})"
                  if isinstance(transform, Wrapper) and transform.scalar_multiple and transform.own_assumptions else "")
        proof = ", proved on its executed step by `Core.Time.stepBound_adam_unbounded`" if transform.stock == "AdamW" else ""
        raise ValueError(f"param group {name!r}: betas {tuple(betas)}: {transform.name}'s step is unbounded over the "
                         f"run (claim {STEP_BOUND.name} (e){reading}{factor}{proof}): {witness}")


def transform_classes() -> tuple[type[Transform], ...]:
    """Every transform class, in definition order."""
    return tuple(_TRANSFORMS)


def executed_transforms() -> tuple[Transform, ...]:
    """Every transform class's executed variants (`Transform.variants`), in definition order."""
    return tuple(t for cls in _TRANSFORMS for t in cls.variants())


def with_settings(transform: Transform, moving: bool = False, **settings) -> Transform:
    """``transform`` with those of ``settings`` that are its fields (and not None) replaced, e.g. Muon's momentum or
    Shampoo's exponents passed to an optimizer by keyword; the settings also reach the transforms it wraps (fields
    holding a transform, e.g. `UnitRMS`'s inner one). A no-op on a transform with none of the named fields.
    ``moving``: a rank goes through `Transform.at_rank`, moving the settings its rules tie to it (the rank-one control
    of `bounds.rank_one_lifts`); otherwise each setting is taken as given and the constructor refuses a contradiction."""
    fields = dataclasses.fields(transform)
    changed = {k: v for k, v in settings.items() if k in {f.name for f in fields} and v is not None}
    for f in fields:
        value = getattr(transform, f.name)
        if f.name not in changed and isinstance(value, Transform):
            inner = with_settings(value, moving, **settings)
            if inner != value:
                changed[f.name] = inner
    rank = changed.pop("rank", None) if moving else None
    out = dataclasses.replace(transform, **changed) if changed else transform
    return out if rank is None else out.at_rank(rank)


def step_degree(transform: Transform, manifold: Constraint | None) -> Fraction:
    """e: the executed step ~ g^e (`Optimizer.noise_powers`), from its update descriptor (`update_descriptor`)."""
    e = transform.entry(Mono.of(gradient=1), ONE, ONE).get("gradient")
    return e if manifold is None else manifold.noise_powers(e, None)[0]


def reads_rank(transform: Transform) -> bool:
    """Whether its entry reads the rank setting it or a transform it wraps carries: its entry at rank one differs from
    its entry at full rank (`with_settings`, moving), on symbolic gradient and fans."""
    probe = (Mono.of(gradient=1), Mono.of(fan_in=1), Mono.of(fan_out=1))
    one, full = (with_settings(transform, moving=True, rank=rank) for rank in ("one", "full"))
    return one is not transform and one.entry(*probe) != full.entry(*probe)


_NUMBER = r"(\d+(?:\.\d+)?(?:e[+-]?\d+)?)"     # a non-negative float as `repr` writes it


def _valued(name: str) -> Transform | None:
    """The executed variant given the number ``name`` carries after its own (``<variant>_<field><value>``), if that
    transform is called exactly ``name``."""
    for variant in executed_transforms():
        for field in dataclasses.fields(variant):
            found = re.fullmatch(re.escape(f"{variant.name}_{field.name}") + _NUMBER, name)
            if not found:
                continue
            value = float(found[1])     # boundary: float — a name's number sets a float setting
            transform = dataclasses.replace(variant, **{field.name: value})
            if transform.name == name:
                return transform
    return None


def transform_named(name: str, **settings) -> Transform:
    """The executed transform called ``name`` (`Transform.name`), with ``settings`` (`with_settings`). A name carrying
    a given number (RMSprop's alpha, NAdam's psi: ``..._beta0.9``, ``nadam_decay0.004``) is rebuilt at it."""
    transform = next((t for t in executed_transforms() if t.name == name), None) or _valued(name)
    if transform is None:
        known = ", ".join(t.name for t in executed_transforms())
        raise ValueError(f"unknown transform name {name!r} (known: {known})")
    return with_settings(transform, **settings)


def group_transform(group: dict) -> Transform:
    """A param group's transform: ``transform``, or by name (``direction``, with ``transform_args``). A group with
    both must agree; one with neither is an error (the engine's groups, `torch_bridge.param_groups` with an
    ``optimizer``, carry their transform)."""
    name = group.get("direction")
    if "transform" in group:
        transform = group["transform"]
        if name is not None and name != transform.name:
            raise ValueError(f"param group {group.get('name', '')!r}: direction {name!r} contradicts its transform "
                             f"{transform}")
        return transform
    if name is None:
        raise ValueError(f"param group {group.get('name', '')!r} names no transform: pass transform= (a "
                         f"calculus.Transform) or direction= (a transform name, with transform_args)")
    return transform_named(name, **group.get("transform_args", {}))


# ----- descriptors -----------------------------------------------------------------------------------------

def clip_binds(transform: Transform, rms) -> str | None:
    """Why ``transform``'s clip may bind at a step RMS ``rms`` (a Mono, or an `sde.Undetermined`), None where its
    uncapped rules hold: no clip, a gradient-free step (bounded: the clip meets its constant or not, stated) or an RMS
    growing along no axis."""
    premise = transform.clip_premise
    if premise is None:
        return None
    if not core.clip_binds(transform.gradient_free_step, rms if is_mono(rms) else None):
        return None
    if not is_mono(rms):
        why = f"its step RMS is not derived ({rms.reason})"
    else:
        grows = [axis for axis, power in rms.powers if power > 0]
        why = f"its step RMS grows like {rms} along {', '.join(grows)}"
    return f"transform {transform.name}: {why}, so its clip may bind (`{premise.name}`)"


def _weight_scale(r, alpha):
    """The stored weight's trained scale a weight-relative step (`Transform.weight_relative`) is a multiple of: its
    init's (``r.sigma - alpha``), or `Undetermined` where it has none the step can start from."""
    from .sde import Undetermined
    if r.sigma is None:
        # the clamp's floor is executed in units of RMS(W_1), which is 0 here: only an absolute floor could start it
        return Undetermined("weight-relative step from a zero init: not executable (it would need an absolute floor)")
    if not r.mu.le(r.sigma):
        # the step grows the weight geometrically, so it reaches its trained scale in a width-dependent number of steps
        return Undetermined(f"weight-relative step on a weight outgrowing its init (update {r.mu} > init {r.sigma})")
    return r.sigma - alpha


class Chain(Optimizer):
    """An engine optimizer descriptor from a transform: lr = (stored update size) - entry(stored grad),
    eps from the transform, update structure per parameter. Vectors (biases, gains) run the transform's
    vector rule (`Transform.vectors`)."""
    first_step = False      # `first_step_probe`

    def __init__(self, transform: Transform, name: str | None = None, *,
                 memory_clocks: MemoryClocks | None = None, gradient_coupled_l2: bool = False,
                 coupled_decay: float | None = None):
        """``coupled_decay``: the base L2 lambda coupled in (`coupled_l2_decay`), where declared; `param_groups` then
        requires its ``base_weight_decay`` to match."""
        if coupled_decay is not None and not gradient_coupled_l2:
            raise ValueError("a declared coupled_decay is the coupled L2 lambda: set gradient_coupled_l2")
        self.transform = transform
        self.vectors = transform.vectors()
        self.name = name or transform.name
        self.memory_clocks = memory_clocks
        self.gradient_coupled_l2 = gradient_coupled_l2
        self.coupled_decay = coupled_decay

    def _for(self, param, geometry: ParamGeometry) -> Transform:
        """The transform for matrices, its vector rule for vectors, with the settings the parameter's geometry
        decides (`Transform.resolved`: a derived Muon rank)."""
        try:
            return self._unresolved(param, geometry).resolved(geometry)
        except (ValueError, DerivationError) as error:
            reraise_prefixed(error, f"parameter {param.name}: ")

    def _unresolved(self, param, geometry: ParamGeometry) -> Transform:
        """Its transform for ``param`` with a full rank the graph's counts read (`declared_rank`), a rank one checked
        against them where it runs (`check_rank_one`; a fresh frozen weight never steps)."""
        transform = self.transform if param.is_matrix else self.vectors
        if transform.unresolved_rank:           # "auto": no assumes
            return transform
        if param.trainable or param.pretrained:
            check_rank_one(transform, geometry, self.first_step)
        if not declared_rank(transform.assumes, geometry, transform):
            return transform
        return with_settings(transform, rank="auto")

    def first_steps(self) -> Chain:
        first = self.transform.first_step_transform
        if first is self.transform and self.vectors.first_step_transform is self.vectors:
            return self
        out = copy.copy(self)
        out.transform, out.vectors = first, self.vectors.first_step_transform
        return out

    def first_step_probe(self) -> Chain:
        out = copy.copy(self)
        out.first_step = True
        return out

    def with_settings(self, moving: bool = False, **settings) -> Chain:
        out = copy.copy(self)
        out.transform = with_settings(self.transform, moving, **settings)
        out.vectors = out.transform.vectors()
        return out

    def with_settings_for(self, param, geometry, moving: bool = False, **settings) -> Chain:
        out = copy.copy(self)
        if param.is_matrix:
            out.transform = with_settings(self.transform, moving, **settings)
        else:
            out.vectors = with_settings(self.vectors, moving, **settings)
        return out

    def rank_reading(self, param, geometry: ParamGeometry) -> RankReading | None:
        """The transform's; else, where its rules rest on `FULL_RANK_GRADIENT`, that premise checked against the graph
        (`full_rank_reading`)."""
        try:
            unresolved = self._unresolved(param, geometry)
            return (unresolved.rank_reading(geometry)
                    or full_rank_premise(unresolved.resolved(geometry).assumes, geometry))
        except (ValueError, DerivationError) as error:
            reraise_prefixed(error, f"parameter {param.name}: ")

    def transform_for(self, param, geometry: ParamGeometry) -> Transform:
        return self._for(param, geometry)

    def first_step_reads_counts(self, param, geometry: ParamGeometry) -> bool:
        return param.is_matrix and reads_rank(self._for(param, geometry))

    def structure_for(self, param, geometry: ParamGeometry) -> str:
        return self._for(param, geometry).structure

    def rank_for(self, param, geometry: ParamGeometry) -> Mono | None:
        """The verified core's decision of the transform's `descriptor`; an exact rank's value is the transform's."""
        transform = self._for(param, geometry)
        rank = core.update_rank(transform.descriptor)
        return transform.cap if rank == core.EXACT else rank

    def noise_powers(self, param, geometry: ParamGeometry) -> tuple:
        transform = self._for(param, geometry)
        damping = transform.eps(Mono.of(gradient=1), ONE, ONE)
        return step_degree(transform, None), (None if damping is None else damping.get("gradient"))

    def below_damping_degree(self, param, geometry: ParamGeometry) -> int | None:
        return self._for(param, geometry).below_damping_degree()

    def normalises_after_filter(self, param, geometry: ParamGeometry) -> bool:
        return self._for(param, geometry).normalises_after_filter

    def second_moment_sized(self, param, geometry: ParamGeometry) -> bool:
        return self._for(param, geometry).second_moment_sized

    def memory_class_for(self, param, geometry: ParamGeometry) -> MemoryClass:
        return self._for(param, geometry).memory_class

    def memory_clocks_for(self, param, geometry: ParamGeometry) -> MemoryClocks | None:
        return self.memory_clocks

    def gradient_coupled_l2_for(self, param, geometry: ParamGeometry) -> bool:
        return self.gradient_coupled_l2

    def coupled_l2_decay(self, param, geometry: ParamGeometry) -> float | None:
        return self.coupled_decay

    @staticmethod
    def _stored(r, alpha, grad: Mono | None = None) -> tuple[Mono, Mono, Mono]:
        """(gradient entry, fan-in, fan-out) the transform sees: a lookup-only matrix's gradient is the selected
        columns only (`ParamGeometry.read_fan_in`). ``grad``: the gradient scale (default: the training scale)."""
        return alpha + (r.grad if grad is None else grad), r.geometry.read_fan_in, r.param.fan_out

    def step_entry(self, r, alpha, gradient, *, first=False):
        """A weight-relative step's is per unit of the stored weight's scale (`_weight_scale`); a first step's rank
        setting is the one its declared counts read (`step_one_rank`), undetermined where none are declared."""
        from .sde import Undetermined
        transform = self._for(r.param, r.geometry)
        if first:
            transform = transform.first_step_transform
        if first and self.first_step_reads_counts(r.param, r.geometry):
            if (one := step_one_rank(r.geometry)) is None:
                return Undetermined("its first step's rank is not read: the graph does not declare its counts")
            transform = with_settings(transform, moving=True, rank=one.rank)
        step = transform.entry(*self._stored(r, alpha, gradient))
        if (binds := clip_binds(transform, step)) is not None:
            raise DerivationError(f"{r.param.name}: {binds}")
        if not transform.weight_relative:
            return step
        scale = _weight_scale(r, alpha)
        return scale if isinstance(scale, Undetermined) else step + scale

    def eps(self, r, alpha):
        return self._for(r.param, r.geometry).eps(*self._stored(r, alpha, r.eps_gradient))

    def has_eps(self, param, geometry):
        return self._for(param, geometry).eps(ONE, param.fan_in, param.fan_out) is not None

    def eps_crossovers(self, param, geometry):
        return self._for(param, geometry).eps_crossovers(param.name, geometry)

    def weight_decay(self, r, lr, radius: str = "update"):
        """A weight-relative step shrinks with its weight, so no radius holds at the step's own scale: it takes the
        init reading, whose lr wd = lr^2 matches decay to the step's own growth of ||W||^2, whatever ``radius`` asks.
        Not an error: the radius is one setting for every group (an assignment mixes relative and absolute steps), and
        the override is a stated assumption of the derivation (`relative.RELATIVE_WEIGHT_SCALE`)."""
        weight_relative = self._for(r.param, r.geometry).weight_relative
        return super().weight_decay(r, lr, DecayRadius.INIT.value if weight_relative else radius)


SGD = Chain(Identity(), "sgd")
ADAM = Chain(Elementwise(), "adam")
LION = Chain(Elementwise(damped=False), "lion")       # also sign descent: same rules
ADAM_MINI = Chain(Elementwise(moment="block"), "adam_mini")
MUON = Chain(Orthogonal(), "muon")
SHAMPOO = Chain(Kronecker(Fraction(1, 4), Fraction(1, 4)), "shampoo")
SHAMPOO2 = Chain(Kronecker(Fraction(1, 2), Fraction(1, 2)), "shampoo2")
SOAP = Chain(Rotated(True, True), "soap")


# ----- manifolds -------------------------------------------------------------------------------------------

class ManifoldPer(StrEnum):
    """`Manifold.per`: one sphere per matrix or per row."""
    MATRIX = "matrix"
    ROW = "row"


class ManifoldStep(StrEnum):
    """`Manifold.step`: how a step on the sphere is sized."""
    NORMALIZED = "normalized"
    RAW = "raw"
    TANGENT = "tangent"


TANGENT_STEP = Stated(
    "tangent step: undamped, unit norm, the transform's step size",
    "The tangent step (`tangent`) is undamped by choice (eps None, noise powers (0, None)), so the gradient's tangent "
    "part is assumed to stay above two floors: the projection's rounding (`tangent.Normal.rounding`, modelled, not "
    "derived; below it the step is zero) and the gradient's own dtype rounding (not covered: below it the step is a "
    "unit step in its rounding's direction). It has norm <= 1 in the governing ball after `within_uses` and is optimal to the relative gap `tangent_gap` (in a "
    "max of uses' norms the governing use's, within max(1, C) / (1 - gap), `max_norm.within_uses`). The rules read its "
    "entry scale and per-use output change as the transform's LMO step's: the normal space removes a bounded fraction "
    "of its directions.")


def no_unit_ball(transform: Transform) -> str:
    """Why a tangent step refuses ``transform`` (`Assignment`, `torch_optim.EngineOptimizer`)."""
    return (f"a tangent step maximises over a norm ball, and {transform}'s direction is the LMO of no `UnitBall` "
            "(`Transform.unit_ball` says why)")


class Constraint:
    """What a constraint set changes in its inner optimizer's rules: by default nothing (each hook returns
    ``inner``)."""
    per = ManifoldPer.MATRIX
    step = ManifoldStep.RAW
    constraint = None           # `EngineOptimizer`'s group key: how the retraction goes beyond the sphere's
    fixed_radius = True         # the radius replaces weight decay; raw steps keep the inner step size
    caps_spectral_norm = False  # `Assignment.lr` checks the derived step fits under the init's spectral norm
    # its retraction is the Frobenius nearest point of a convex set holding the decayed W: ||P(x) - W||_F <= ||x - W||_F
    nonexpansive_retraction = False
    # the step leaves the transform's row space by a share no bound controls (docs/todo.md item 13): a retraction adds
    # -(<W, U> / r^2) W to first order (Stiefel: -W sym(W^T U) / s^2), a binding clip changes the singular values
    keeps_row_space = False
    undamped = False            # its step drops the transform's damping (eps None): nothing to attain
    assumes: tuple = ()         # what it rests on whatever the inner step (`stated_for` adds what depends on it)

    def rank_one_gain_from(self, transform: Transform) -> bool:
        """Whether ``transform``'s rank-dependent entry and action rules also describe this constrained step."""
        return False

    @staticmethod
    def holds(param) -> bool:
        """Whether the parameter can be kept on it: a matrix with a nonzero init."""
        return param.is_matrix and not param.zero_init

    def step_entry(self, r, alpha: Mono, inner: Callable[[], Mono]) -> Mono:
        """The constrained step's entry per unit lr (``inner``: the inner optimizer's, `Optimizer.step_entry`)."""
        return inner()

    def stated_for(self, structure: str, cap) -> tuple:
        """Its assumptions for an inner step of ``structure`` and rank cap ``cap`` (`Optimizer.rank_for`)."""
        return self.assumes

    def eps(self, inner: Callable[[], Mono | None]) -> Mono | None:
        return inner()

    def noise_powers(self, e, p) -> tuple:
        return e, p

    def normalises_after_filter(self, inner: bool) -> bool:
        return inner

    def below_damping_degree(self, inner: int | None) -> int | None:
        return inner

    def output(self, inner: Expression) -> Expression:
        """The executed step over the inner's states (`Transform.output`)."""
        return inner

    def damping(self, inner: tuple[Expression, ...] | None) -> tuple[Expression, ...] | None:
        return inner


@dataclass(frozen=True)
class Manifold(Constraint):
    """A matrix kept at a fixed radius (its init norm) and retracted after every step: the hypersphere.

    ``per``: "matrix" (Frobenius sphere, HyperP) or "row" (every row a sphere, engine nGPT interpretation); same
    exponents, only the retraction differs (`torch_optim.EngineOptimizer`). ``step``: "normalized" (rescaled to
    lr * ||W||: lr is a relative step, lr = mu - sigma, HyperP), "raw" (the transform's step: lr keeps its semantics, nGPT) or
    "tangent" (steepest descent on the tangent space in the transform's norm, `tangent`: raw's lr, undamped, stated
    `TANGENT_STEP`; only for a transform with a `Transform.unit_ball`; orders of magnitude over a raw step's cost, see
    `tangent`). A zero-initialised matrix has no radius and is not kept on it; weight decay only reparameterises
    the lr there; eps is the transform's (its damping tracks the stored gradient), none for a tangent step."""
    per: ManifoldPer = ManifoldPer.MATRIX
    step: ManifoldStep = ManifoldStep.NORMALIZED

    def __post_init__(self):
        try:
            object.__setattr__(self, "per", ManifoldPer(self.per))
            object.__setattr__(self, "step", ManifoldStep(self.step))
        except ValueError as error:
            raise ValueError(f"unknown sphere per={self.per!r} / step={self.step!r}") from error

    @property
    def description(self) -> str:
        return f"{self.per} sphere with {self.step} steps"

    @property
    def assumes(self) -> tuple:
        return (TANGENT_STEP,) if self.step == "tangent" else ()

    @property
    def undamped(self) -> bool:
        return self.step == "tangent"

    def rank_one_gain_from(self, transform):
        # a tangent step runs the exact LMO of the transform's unit ball on filtered(), not the transform
        return self.step != ManifoldStep.TANGENT or transform.rules_read_lmo

    def step_entry(self, r, alpha, inner):
        """A normalised step's is the stored radius (lr = mu - sigma, a relative step); raw and tangent steps keep the
        transform's (``inner``)."""
        if r.sigma is None:
            raise DerivationError(f"{r.param.name}: a zero-initialised matrix has no sphere to stay on")
        return r.sigma - alpha if self.step == "normalized" else inner()

    def stated_for(self, structure, cap):
        """A normalised step's lr is its update's entry scale, so a flat update's operator carries its actual rank:
        its counted rank is a premise (`flat_rank_premise`) unless it is one or read off the graph."""
        premise = flat_rank_premise(cap) if self.step == "normalized" and structure == Structure.FLAT else None
        return self.assumes + ((premise,) if premise is not None else ())

    def eps(self, inner):
        return None if self.undamped else inner()

    def noise_powers(self, e, p) -> tuple:
        """A normalised step's size no longer depends on the gradient; a tangent step is degree 0 and undamped."""
        return {"normalized": (0, p), "raw": (e, p), "tangent": (0, None)}[self.step]

    def normalises_after_filter(self, inner: bool) -> bool:
        return self.step != "raw" or inner

    def below_damping_degree(self, inner: int | None) -> int | None:
        # a normalized step has gradient degree 0: eps cannot shrink its size, only its direction (todo P0.10)
        return inner if self.step == "raw" else None

    def output(self, inner):
        """Raw: the inner's; normalized: lr ||W|| u / ||u|| (the radius's grade); tangent: a unit-ball LMO (grade 0)."""
        if self.step == "raw":
            return inner
        unit = inner / Norm(inner, "||u||", whole=self.per is ManifoldPer.MATRIX)    # a row's own, per row
        return State("||W||", Grade(weight=1)) * unit if self.step == "normalized" else unit

    def damping(self, inner):
        return None if self.undamped else inner


def _check_spectral_cap(r, rank: Mono | None) -> None:
    """A constraint at the init's spectral norm leaves the derived exponents alone only if one step's spectral norm
    cannot outgrow the init's. The init's is at least its singular values' RMS, ||W||_F spread over min(fans)
    (`_singular`, exact for a Stiefel matrix); the step's is at most its Frobenius norm (`_frobenius`), and for a flat
    update that spread over R = min(fans, ``rank`` cap) (claims.FLAT_SINGULAR_VALUE); other structures take the
    Frobenius bound."""
    if r.mu is None:
        return
    g = r.geometry
    update = _frobenius(r.mu, g.read_fan_in, g.fan_out)
    if r.structure == Structure.FLAT:
        spread = counted_rank(rank, g.read_fan_in, g.fan_out)
        (update,) = FLAT_SINGULAR_VALUE.exponent(frob=update, rank=spread)
    init = _singular(r.sigma, g.fan_in, g.fan_out, g.fan_in.min(g.fan_out))
    if not update.le(init):
        raise DerivationError(f"the constraint binds at scale: {r.param.name}'s step has spectral norm {update}, "
                              f"above its init's {init}")


@dataclass(frozen=True)
class Stiefel(Manifold):
    """A matrix whose singular values all equal s = ||W0||_F / sqrt(min(rows, cols)) from its init, retracted to
    s * polar(W) (U V^T of the SVD) after every step. A fixed-Frobenius-radius sphere further restricted, so rules
    are the per-matrix sphere's; the init is projected onto it when `EngineOptimizer` adds the group. A "tangent" step
    maximises over {A : W^T A + A^T W = 0} (wide: W A^T + A W^T = 0) in the transform's norm: Muon's is the spectral
    one (steepest descent on the manifold, then the polar retraction)."""
    per: ManifoldPer = field(init=False, default=ManifoldPer.MATRIX)
    constraint = "stiefel"
    caps_spectral_norm = True

    @property
    def description(self) -> str:
        return f"stiefel manifold with {self.step} steps"


@dataclass(frozen=True)
class SpectralBall(Constraint):
    """The ball ||W||_2 <= r of the matrix's init spectral norm, projected onto (singular values clipped at r) after
    every raw step. An inequality, not a radius: lr, noise powers, damping and weight decay are the inner optimizer's."""
    constraint = "spectral_ball"
    fixed_radius = False
    caps_spectral_norm = True
    nonexpansive_retraction = True      # clipping singular values at r is the Frobenius projection onto the ball
    description = "spectral-norm ball with raw steps"


class Assignment(Optimizer):
    """Which update each parameter gets, as data: an ordered list of (predicate on its `Param` and `ParamGeometry`, optimizer,
    manifold or None); the first match wins. The optimizer is an unconstrained descriptor (a `Chain`; its vector
    rule applies to vectors); a manifold keeps the parameter on a sphere where it can (`Constraint.holds`: a matrix
    with a nonzero init), and is ignored elsewhere. On the manifold the lr and noise powers are the manifold's, there
    is no weight decay, and eps is the optimizer's."""

    def __init__(self, rules: list[tuple[Callable[[object, ParamGeometry], bool], Optimizer, Constraint | None]],
                 name: str):
        self.rules, self.name = list(rules), name

    def _update(self, param, geometry: ParamGeometry) -> tuple[Optimizer, Constraint | None]:
        for applies, optimizer, manifold in self.rules:
            if applies(param, geometry):
                manifold = manifold if manifold is not None and manifold.holds(param) else None
                stated = self._manifold_stated(param, geometry, optimizer, manifold)
                if declared_rank(stated, geometry, optimizer.transform_for(param, geometry)):
                    optimizer = optimizer.with_settings(rank="auto")
                if manifold is not None and manifold.step == "tangent":
                    transform = optimizer.transform_for(param, geometry)
                    if transform.unit_ball() is None:
                        raise DerivationError(f"{param.name}: {no_unit_ball(transform)}")
                return optimizer, manifold
        raise DerivationError(f"assignment {self.name!r} has no rule for {param.name} ({geometry}): add a rule "
                              "that applies to it")

    def with_settings(self, moving: bool = False, **settings) -> Assignment:
        out = copy.copy(self)
        out.rules = [(applies, optimizer.with_settings(moving, **settings), manifold)
                     for applies, optimizer, manifold in self.rules]
        return out

    def first_steps(self) -> Assignment:
        views = [(applies, optimizer.first_steps(), manifold) for applies, optimizer, manifold in self.rules]
        if all(view[1] is rule[1] for view, rule in zip(views, self.rules)):
            return self
        out = copy.copy(self)
        out.rules = views
        return out

    def first_step_probe(self) -> Assignment:
        out = copy.copy(self)
        out.rules = [(applies, optimizer.first_step_probe(), manifold) for applies, optimizer, manifold in self.rules]
        return out

    def with_settings_for(self, param, geometry, moving: bool = False, **settings) -> Assignment:
        for i, (applies, optimizer, manifold) in enumerate(self.rules):
            if applies(param, geometry):
                out = copy.copy(self)
                out.rules = list(self.rules)
                out.rules[i] = (applies, optimizer.with_settings_for(param, geometry, moving, **settings), manifold)
                return out
        raise DerivationError(f"assignment {self.name!r} has no rule for {param.name} ({geometry}): add a rule "
                              "that applies to it")

    def transform_for(self, param, geometry):
        return self._update(param, geometry)[0].transform_for(param, geometry)

    def manifold_for(self, param, geometry):
        return self._update(param, geometry)[1]

    def capture_kept(self, param, geometry):
        manifold = self._update(param, geometry)[1]
        return manifold is None or manifold.keeps_row_space

    def keeps_damping(self, param, geometry):
        manifold = self._update(param, geometry)[1]
        return manifold is None or not manifold.undamped

    def structure_for(self, param, geometry):
        return self._update(param, geometry)[0].structure_for(param, geometry)

    def rank_for(self, param, geometry):
        return self._update(param, geometry)[0].rank_for(param, geometry)

    def first_step_reads_counts(self, param, geometry):
        return self._update(param, geometry)[0].first_step_reads_counts(param, geometry)

    def rank_reading(self, param, geometry):
        """The optimizer's; else, where the manifold's rules rest on `FULL_RANK_GRADIENT`, that premise checked
        (`full_rank_reading`)."""
        optimizer, manifold = self._update(param, geometry)
        if (reading := optimizer.rank_reading(param, geometry)) is not None:
            return reading
        try:
            return full_rank_premise(self._manifold_stated(param, geometry, optimizer, manifold), geometry)
        except (ValueError, DerivationError) as error:
            reraise_prefixed(error, f"parameter {param.name}: ")

    @staticmethod
    def _manifold_stated(param, geometry, optimizer, manifold) -> tuple:
        if manifold is None:
            return ()
        return manifold.stated_for(optimizer.structure_for(param, geometry), optimizer.rank_for(param, geometry))

    def step_entry(self, r, alpha, gradient, *, first=False):
        optimizer, manifold = self._update(r.param, r.geometry)
        if manifold is None:
            return optimizer.step_entry(r, alpha, gradient, first=first)
        return manifold.step_entry(r, alpha, lambda: optimizer.step_entry(r, alpha, gradient, first=first))

    def lr(self, r, alpha):
        # its `step_gradient` is the inner optimizer's wherever the inner step reads it: an unconstrained or raw step
        # keeps the inner noise powers, a normalised step reads none, a tangent step runs a degree-0 LMO (Lion, Muon)
        optimizer, manifold = self._update(r.param, r.geometry)
        if manifold is not None and manifold.caps_spectral_norm:
            _check_spectral_cap(r, optimizer.rank_for(r.param, r.geometry))
        return super().lr(r, alpha)

    def eps(self, r, alpha):
        optimizer, manifold = self._update(r.param, r.geometry)
        if manifold is None:
            return optimizer.eps(r, alpha)
        return manifold.eps(lambda: optimizer.eps(r, alpha))

    def has_eps(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        inner = optimizer.has_eps(param, geometry)
        return inner if manifold is None else manifold.eps(lambda: ONE if inner else None) is not None

    def eps_crossovers(self, param, geometry):
        return self._update(param, geometry)[0].eps_crossovers(param, geometry)

    def records_for(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        output, damping = optimizer.records_for(param, geometry)
        return (output, damping) if manifold is None else (manifold.output(output), manifold.damping(damping))

    def assumptions_for(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        own = super().assumptions_for(param, geometry)
        return tuple(dict.fromkeys(own + self._manifold_stated(param, geometry, optimizer, manifold)))

    def noise_powers(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        e, p = optimizer.noise_powers(param, geometry)
        return (e, p) if manifold is None else manifold.noise_powers(e, p)

    def normalises_after_filter(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        inner = optimizer.normalises_after_filter(param, geometry)
        return inner if manifold is None else manifold.normalises_after_filter(inner)

    def second_moment_sized(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        # Raw retractions keep the inner step; normalised and tangent steps set their own size.
        return (manifold is None or manifold.step == ManifoldStep.RAW) and optimizer.second_moment_sized(param, geometry)

    @staticmethod
    def _fixes_memory(manifold) -> bool:
        """Whether the manifold normalises the step after its filter, which fixes the memory."""
        return manifold is not None and manifold.normalises_after_filter(False)

    def memory_class_for(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        return MemoryClass.FIXED if self._fixes_memory(manifold) else optimizer.memory_class_for(param, geometry)

    def memory_clocks_for(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        clocks = optimizer.memory_clocks_for(param, geometry)
        if clocks is not None and self._fixes_memory(manifold) and clocks != MemoryClocks.default(MemoryClass.FIXED):
            raise ValueError(f"memory_clocks {clocks} declared for {param.name}, whose manifold normalises the step "
                             "after its filter: the normalisation fixes the memory (fixed), so no scaling clock "
                             "applies")
        return clocks

    def gradient_coupled_l2_for(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        # a manifold has no L2 (the radius replaces decay), and `parameterize` then runs no plain step
        return manifold is None and optimizer.gradient_coupled_l2_for(param, geometry)

    def coupled_l2_decay(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        return optimizer.coupled_l2_decay(param, geometry) if manifold is None else None

    def rule_data_for(self, param, geometry):
        data = super().rule_data_for(param, geometry)
        optimizer, manifold = self._update(param, geometry)
        if self._fixes_memory(manifold):
            return dataclasses.replace(data, centred_response=False, entrywise=False,
                                       centring_claims=(), response_claims=(), response_scope=None, monotonicity=None)
        return data

    def below_damping_degree(self, param, geometry):
        optimizer, manifold = self._update(param, geometry)
        inner = optimizer.below_damping_degree(param, geometry)
        return inner if manifold is None else manifold.below_damping_degree(inner)

    def weight_decay(self, r, lr, radius: str = "update"):
        """None on a fixed-radius manifold: the radius replaces weight decay (claim `weight_decay_equilibrium` (c): there
        coupled decay is a pure lr rescaling). A spectral ball is no radius: decay stays the optimizer's."""
        optimizer, manifold = self._update(r.param, r.geometry)
        return optimizer.weight_decay(r, lr, radius) if manifold is None or not manifold.fixed_radius else None


# the transforms a `torch.optim` class executes (`Transform.stock`)
STOCK_TRANSFORMS = (Identity(), Identity(memory_class=MemoryClass.FIXED, form=None), Elementwise())
STOCK_CLASSES = tuple(dict.fromkeys(transform.stock for transform in STOCK_TRANSFORMS))
STOCK_UPDATES = {cls: tuple(t.name for t in STOCK_TRANSFORMS if t.stock == cls)     # class -> its transforms' names
                 for cls in STOCK_CLASSES}


def stock_class(optimizer: Optimizer, param, geometry: ParamGeometry) -> str | None:
    """The `torch.optim` class executing ``optimizer``'s step of ``param`` from its group's scalars: its transform's
    `Transform.stock` where the step is plain (no manifold, no gradient-coupled L2); None otherwise. Fixed betas only:
    `EngineOptimizer` applies a beta schedule as the product of each step's betas, a torch class the current ones."""
    return stock_of((optimizer.transform_for(param, geometry), optimizer.manifold_for(param, geometry),
                     optimizer.gradient_coupled_l2_for(param, geometry), None))


def stock_of(update: tuple) -> str | None:
    """`stock_class` of one parameter's update data (`update_descriptor`)."""
    transform, manifold, coupled_l2, _ = update
    return transform.stock if transform.plain_step and manifold is None and not coupled_l2 else None


def update_identity(update: tuple) -> tuple[str, bool]:
    """What a rules file keeps of one parameter's update data (`update_descriptor`): its transform's name and whether
    it steps on a manifold."""
    return update[0].name, update[1] is not None


def update_descriptor(optimizer: Optimizer, param, geometry: ParamGeometry) -> tuple:
    """One parameter's resolved transform, manifold, coupled L2 and declared clocks (`Rule.update`: what `coverage`
    reads; `contract.update_contract` records it)."""
    return (optimizer.transform_for(param, geometry), optimizer.manifold_for(param, geometry),
            optimizer.gradient_coupled_l2_for(param, geometry), optimizer.memory_clocks_for(param, geometry))


def update_descriptors(optimizer: Optimizer, params: dict) -> dict:
    """Each stepped parameter's `update_descriptor`."""
    return {name: update_descriptor(optimizer, r.param, r.geometry)
            for name, r in params.items() if r.mu is not None}


class Sphere(Assignment):
    """The hypersphere assignment most presets use: matrices on one `Manifold` (HyperP, nGPT).

    ``direction``: optimizer of matrices whose fan-in and fan-out both grow (e.g. Muon for MuonH), and of vectors
    (its vector rule, unconstrained); ``edge``: that of the other matrices (default: the same; HyperP uses Adam).
    ``per``, ``step``: the manifold. ``exclude_input``: keep matrices with a fixed fan-in (one-hot embeddings, patch
    and stem projections) off the sphere, running ``edge`` (HyperP keeps the token embedding free).
    """
    def __init__(self, direction: Optimizer, edge: Optimizer | None = None, per: ManifoldPer = ManifoldPer.MATRIX,
                 step: ManifoldStep = ManifoldStep.NORMALIZED, exclude_input: bool = False):
        sphere = Manifold(per, step)
        name = f"sphere({direction.name}" + (f", edge {edge.name}" if edge else "") + \
            (", rows" if sphere.per is ManifoldPer.ROW else "") + \
            (f", {sphere.step}" if sphere.step is not ManifoldStep.NORMALIZED else "") + \
            (", input free" if exclude_input else "") + ")"
        edge = edge or direction
        rules = [(is_vector, direction, None)]
        if exclude_input:
            rules.append((fixed_fan_in, edge, None))
        super().__init__(rules + [(both_fans_grow, direction, sphere), (is_matrix, edge, sphere)], name)


# the transforms defined in their own modules register themselves (`Transform.__init_subclass__`) on import
# registration order: `executed_transforms`
from . import dual, relative, update_norms, filter_transforms  # noqa: E402,F401
