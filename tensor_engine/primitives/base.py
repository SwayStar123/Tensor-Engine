"""The primitive contract: everything the engine knows about one op kind, in one class.

A primitive is one small class (`Primitive` subclass, one module per op kind) registered in
`tensor_engine.primitives.PRIMITIVES`. Its builders (``builders``: static methods taking the graph first, e.g.
`Linear.linear`) are the `Graph` methods that add its ops; graph.py installs them and keeps only the IR's
infrastructure. Every part of the engine that needs to know what an op does asks its
primitive (`primitives.of(op)`), never the op's kind:

* theory (`rules.forward` / `delta` / `backward` / `param_activation` dispatch here): scale exponents of the
  output at init, of its change per step, of the gradients, and of a parameter's gradient activation, each
  computed from the claims the primitive declares in ``claims`` (claim names in `tensor_engine.claims`), written
  either as methods or once as a ``rule_set`` in the rule language (`rulelang`, also generated into Lean), under
  the fixed assumptions it states in ``assumes`` (reported with every derivation of a graph using it,
  `solve.Derivation.stated`);
* structure: its place in a residual stream (``stream_role``), which inputs' coordinates its output carries
  (`carried`), whether its parameter is a multiplier, how an init-coherent own component passes through it
  (`own_through`, `solve`), which inputs its own parameter scales (``parameter_scaled_inputs``) or multiplies
  (``parameter_multiplied_inputs``), and the scale of
  what a fixed epsilon is added to (`eps_moment`, `solve`), the derived scale of an executed numeric attribute
  (`numeric_scales`) and how a stream mixing acts on copies (`mixing_bound`, `copy_backward`; `copies`);
* analysis: structural zeros (`forward_zero`, `backward_zero`, `changes`, `eps_dominated`; `onset`), parities at
  init and training-time coherence (`init_parity`, `change_coherence`; `provenance`);
* execution (`torch_model.GraphModel`): `run`, the init-RMS prediction `predict`, its parameter's `init`, its base
  constants (`base_gain`, `base_factor`) and whether unit scaling divides its output by a constant
  (``unit_constant``). torch is imported inside these methods only, so a derivation never imports torch;
* the infinite-width limit (`tp.program.LimitModel`): which series operation it is (`limit`) and whether it
  carries an init fluctuation (`limit_fluctuation`).

Methods without a default must be defined by every primitive (the theory methods by a method or the rule set); the
defaults are the ones that hold for any op (e.g. a parameter-free op has no parameter gradient). Rule methods must
read claims and the shared helpers through module globals (``from ..claims import X``; ``rules.helper(...)``), rule
sets name claims and read them from the claims package at call time, so tests can patch them in every module.
"""
from __future__ import annotations


def forward_homogeneous(theorem: str):
    def decorate(rule):
        rule.forward_homogeneity_theorem = theorem
        return rule
    return decorate


def mapped_parameter(map_, value: float | None) -> tuple[float, float]:
    """A retained parameter map's value and derivative at the effective engine initialization."""
    import torch
    with torch.inference_mode(False), torch.enable_grad():
        source = torch.full(map_.source_shape, 0.0 if value is None else float(value),
                            dtype=torch.float64, requires_grad=True)
        mapped = map_.apply(source)
        representative = mapped.reshape(-1)[0]
        derivative, = torch.autograd.grad(representative, source)
        derivative = derivative.sum()
        _, slopes = torch.autograd.functional.jvp(map_.apply, source, torch.ones_like(source))
        if not (torch.isfinite(mapped).all() and torch.isfinite(slopes).all()
                and torch.allclose(mapped, representative.expand_as(mapped))
                and torch.allclose(slopes, derivative.expand_as(slopes))):
            raise ValueError("parameter map must have uniform finite values and derivatives at initialization")
        return float(representative.detach()), float(derivative.detach())

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

from ..rulelang import semantics
from ..assumptions import Stated
from ..capture import Law
from ..claims.core import PROBABILITY_WEIGHTS, Claim
from ..exponents import ONE, Mono, mono_max, mono_min
from ..netsor import Outside

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..graph import Dim, Op, Tensor
    from ..provenance import Parity

Moments = tuple[float, float]       # (RMS, cross-position correlation rho) of a tensor at init (`constants.py`)


@dataclass(frozen=True)
class RegimeRead:
    """A primitive operand read against an O(1) reference scale: an input, or (``input_index`` None) the op's own
    parameter, read at its init scale (its grown size if zero-init). With ``ratio_of`` set, the read is that tensor's
    init scale relative to its trained scale, reported apart from derivation failures if ``diagnostic``. ``divisor``
    marks a reciprocal read even when that rule's change term is inactive on the current graph."""
    input_index: int | None
    what: str
    saturates: bool = True
    gain: Mono = ONE
    assumes: tuple[Stated, ...] = ()
    ratio_of: Tensor | None = None
    diagnostic: bool = False
    divisor: bool = False


def _stored_transposed(op: Op) -> bool:
    """Whether ``op`` reads its parameter from raw storage holding the matrix as (in, out) (a parameter map transposing
    it: `nn.Embedding`'s table); any other raw layout of a matrix has no orthogonal draw."""
    parameter_map = op.attrs.get("parameter_map")
    if not op.attrs.get("raw_parameter_view") or parameter_map is None or not op.param.is_matrix:
        return False
    if tuple(parameter_map.axes) not in ((0, 1), (1, 0)) or op.param.group_dims:
        raise NotImplementedError(f"{op.param.name}: orthogonal init of a matrix stored in the raw layout "
                                  f"{parameter_map.storage_shape}")
    return tuple(parameter_map.axes) == (1, 0)


class UnsupportedFirstStepError(NotImplementedError):
    """A builder-reachable op variant whose first-step law is explicitly not implemented."""

    def __init__(self, kind: str, op, reason: str | None):
        attrs = "" if op is None else f" with attributes {op.attrs!r}"
        super().__init__(f"first-step coefficients of op kind {kind!r}{attrs}: {reason}")


# Transformations of a tensor the loss can be invariant to (`Primitive.invariance`, `onset.invariant_params`)
ANY = "any"                # every change: the loss does not depend on the tensor (contains all the others)
SCALE = "scale"            # a rescaling by a nonzero factor per position: a normalisation's input
POSITION = "position"      # adding a vector the same at every position (a bias)
KEYS = "keys"              # adding a value constant along the key axis of a (query, key) tensor: softmax's invariance
ALL = frozenset({ANY, SCALE, POSITION, KEYS})
SHIFTS = frozenset({POSITION, KEYS})


def passes(out: frozenset, kinds=()) -> frozenset:
    """The invariances an operand inherits from its output's ``out``: every one if the loss ignores the output, else those
    of ``kinds`` (transformations of the operand that are the same transformation of the output) that the output has."""
    return ALL if ANY in out else out & frozenset(kinds)


@dataclass(frozen=True)
class Averaging:
    """One input x of an op read as x_bar = sum_j p_j x_j over ``keys`` positions, p_j >= 0 summing to 1, one shared
    vector per entry of ``rows`` (dims; empty: one row). ``energy_claim`` bounds ms(x_bar) (under ``correlation``),
    ``gradient_claim`` gives the gradient at x_j as p_j times the output's; both carry `PROBABILITY_WEIGHTS`, which an
    op whose weights need not sum to 1 (a sink, a sigmoid, a per-coordinate weight) cannot claim. ``law`` is the
    centred Gaussian law of x_bar; ``weights`` and ``positions`` name p and j in reports."""
    producer: str
    keys: Mono
    rows: tuple
    gradient_claim: Claim
    energy_claim: Claim
    correlation: str
    law: str
    weights: str
    positions: str

    def __post_init__(self):
        for claim in (self.gradient_claim, self.energy_claim):
            if PROBABILITY_WEIGHTS not in claim.facts:
                raise ValueError(f"averaging of {self.producer}: claim {claim.name} is not stated for weights that sum "
                                 f"to 1 (fact {PROBABILITY_WEIGHTS!r})")


@dataclass(frozen=True)
class MixingBound:
    """An executed stream mixing's transport, column defect, and whether copy contraction is quantified."""
    stated: Stated
    defect: Mono | None


class Primitive:
    kind: str = ""                          # the `Op.kind` it handles
    claims: tuple[str, ...] = ()            # names of the claims its rules read (`primitives.CLAIMS_USED`)
    assumes: tuple[Stated, ...] = ()        # what its rules assume that is not a modelling choice
    builders: tuple[str, ...] = ()          # its static methods installed as `Graph` methods (`install`)
    built_gradient_order: int | None = 1  # generic operating point; None declares a structurally vanishing derivative
    rule_set = None                         # its theory rules written in the rule language (`rulelang.RuleSet`), if any
    layout_preserving: bool = False       # output has exactly the physical axes shared by every activation input
    tp_layout_transform: bool = False     # TP rule validates and converts a physical layout to its tape layout
    elementwise: bool = False             # each output entry reads only the inputs' entries at the same place

    def output_layout(self, op):
        """Verified physical output axes, or None when this primitive has not established them."""
        if self.layout_preserving:
            layouts = [tensor.physical_layout for tensor in op.inputs]
            if layouts and layouts[0] is not None and all(layout == layouts[0] for layout in layouts[1:]):
                return layouts[0]
        return None

    def local_along(self, op: Op, dim: Dim, index: int) -> bool | None:
        """Whether input ``index``'s entry at a coordinate of ``dim`` reaches only output entries at the same coordinate
        and at one position (or a fixed window of positions, which widens a routed count by O(1)), so a gradient
        supported on some (position, coordinate) pairs keeps that support (`route.carried_selections`); None: not
        determined."""
        return True if self.elementwise else None

    def declared_regime_reads(self, op) -> tuple[RegimeRead, ...]:
        """Operand reads of a hand-written forward, which `rules.forward` applies before it. A rule set declares
        its reads as `Regime` effects instead (applied when it is evaluated), never here as well."""
        return ()

    def regime_reads(self, op) -> tuple[RegimeRead, ...]:
        """Every operand read of this variant, declared or the rule set's (for introspection; `rules.forward` applies
        only the declared ones)."""
        return self.declared_regime_reads(op) + (
            () if self.rule_set is None else semantics.regime_reads(self.rule_set, op))

    def unattained_inputs(self, op, claim, graph) -> frozenset[int]:
        """The inputs whose results (their gradient, and the op's output) rest on ``claim`` (`Claim.unattained`) as an
        upper bound only, where the op uses it in ``graph``. Default: all of them; a primitive whose backward results
        differ in attainment returns fewer."""
        return frozenset(range(max(1, len(op.inputs))))

    def validate_shape(self, op, ctx) -> None:
        """Reject an op whose concrete feature dimensions violate its execution contract."""

    def stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        """The assumptions this op's rules make (reported by `Derivation.stated`): ``assumes``, or fewer or more when
        they depend on the op's attributes (a variant of the kind)."""
        return self.assumes

    def eps_moment(self, op: Op, ins: list[Mono]) -> Mono | None:
        """The scale of the quantity this op adds a fixed epsilon to, from its inputs' scales (None: no epsilon)."""
        return None

    def renormalises_output(self, op: Op) -> bool:
        """Whether its output at init is c x / sqrt(m + eps) for a fixed c != 0, m the mean square of the x it divides
        by (so mean square c^2 m / (m + eps)): at least c^2 / 2 only where m >= eps (`rms_norm_output_lower`). Every
        primitive with this property answers (the RMS norm, a residual that renormalises its sum);
        `attainment.InitStructure` also requires m not identically zero; m >= eps beyond that is the stated
        `norm eps dominance`."""
        return False

    def averaging(self, op: Op, i: int) -> Averaging | None:
        """How input i enters the output when the op weights and sums it over positions (None: it does not)."""
        return None

    def numeric_scales(self, op: Op, graph) -> dict[str, tuple[Mono, str]]:
        """Derived scales of numeric attributes, keyed by attribute name.

        This is the primitive-level hook for constants that are part of an executed op rather than parameters or
        forward multipliers.  The executor applies the returned scale to the attribute's base numeric value.
        """
        return {}

    def input_composition_depth(self, op: Op, input_index: int) -> Mono | None:
        """The repetition depth over which an input's executed effect composes, when declared by this primitive."""
        return None

    def param_stated(self, op: Op) -> tuple[Stated, ...]:
        """Assumptions used by parameters in the repeated block containing this op."""
        return ()

    def contraction_certificate(self, op: Op):
        """A certificate bounding this op's output in a named execution dtype."""
        return None

    def capture_write_scale(self, op: Op, scales: dict[str, Mono]) -> Mono:
        """Scale of this stream op's contribution to its stream fixed point."""
        return scales[op.output.name]

    def capture_write_law(self, op: Op, laws: list, scales: dict) -> Law:
        """Law of the quantity this stream op writes, before it is combined with the carried stream."""
        return self.capture_law(op, laws, scales)

    def capture_inputs(self, op: Op, laws: list, scales: dict) -> tuple[int, ...]:
        """Operands whose established laws are used to establish this op's capture law."""
        return tuple(range(len(laws)))

    def capture_write_inputs(self, op: Op, laws: list, scales: dict) -> tuple[int, ...]:
        """Operands whose established laws are used to establish this stream write's law."""
        return self.capture_inputs(op, laws, scales)

    def capture_stated(self, op: Op, laws: list, scales: dict) -> tuple[Stated, ...]:
        """Premises used by this op's capture-law result, apart from those carried by its inputs."""
        return ()

    def value_preserving_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs whose values this op returns unchanged, for following structural facts upstream."""
        return ()

    # ----- theory (`rules`): exponents are `Mono`, or `Affine` while the solver builds its linear program ----------
    def forward(self, op: Op, xs: list, p, ctx) -> list:
        """Terms (their max) of the output's scale at init, from the inputs' scales ``xs`` and the parameter's
        `rules.ParamScales` ``p`` (None without one); constraints and assumptions go through ``ctx``."""
        return semantics.forward(self._rules(), op, xs, p, ctx)

    def delta(self, op: Op, xs: list, dxs: list, p, ctx) -> list:
        """Terms of the output's change per step in the channel ``ctx.channel`` (`rules.delta`), from the inputs'
        scales and changes (``dxs[i]`` None: no change in this channel)."""
        return semantics.delta(self._rules(), op, xs, dxs, p, ctx)

    def backward(self, op: Op, xs: list, g, p, factor, a) -> list:
        """The gradient scale of each input, given the output's ``g``, the op's fused multiplier ``factor`` (None
        without one) and the `Assumptions` ``a``."""
        return semantics.backward(self._rules(), op, xs, g, p, factor, a)

    def param_activation(self, op: Op, xs: list, a, factor=ONE):
        """The parameter's gradient entries are the output gradient's times this (`rules.param_activation`); only
        ops with a parameter define it."""
        return semantics.param_activation(self._rules(), op, xs, a, factor)

    def _rules(self):
        if self.rule_set is None:
            raise NotImplementedError(self.kind)
        return self.rule_set

    def runs_rule_set(self, direction: str) -> bool:
        """Whether its rule for ``direction`` (one of `rulelang.DIRECTIONS`) is its rule set's (not a method of its own)."""
        return (getattr(type(self), direction) is getattr(Primitive, direction) and self.rule_set is not None
                and (direction != "param_activation" or self.rule_set.param_activation is not None))

    def defines(self, direction: str) -> bool:
        """Whether it has a rule for ``direction``: a method of its own or its rule set's."""
        return getattr(type(self), direction) is not getattr(Primitive, direction) or self.runs_rule_set(direction)

    # ----- structure ---------------------------------------------------------------------------------------------
    # "start": begins a residual stream; its output stands for the stream at a typical layer (`Graph.stream`).
    # "update": adds a block's branch into the stream that is its input 0, once per block (`Graph.residual`).
    # The solver gives every stream op's output the stream's single accumulated change.
    stream_role: str | None = None
    first_step_excluded: str | None = None   # why the primitive has no `first_step` rule
    joins_operands: bool = False            # concatenates its operands: no structure of its own in a role path
    sums_operands: bool = False             # adds its operands (possibly weighted): x + f(x) through it is a skip
    output_factor: bool = False             # its "factor" attr multiplies its whole output (a constant can fuse in)
    unit_constant: bool = False             # unit scaling divides its output by its predicted init RMS
    # its parameter is a weight matrix applied to its input (W x): a random source at init unless zero-initialised,
    # whose init-coherent reuse reads its own rows (claims.LINEAR_INIT_COHERENT), and a Gaussian matrix in the
    # infinite-width limit when both its sides grow
    applies_matrix: bool = False
    # its output is affine in its inputs at a fixed parameter: its input Jacobian reads the parameter only (`copies`)
    affine: bool = False
    # its parameter, unless zero-initialised, starts with equal entries (a gain's ones), not a random draw (`copies`)
    constant_param: bool = False
    # its output is a bilinear score of two activations (degree one in each, no parameter of its own), e.g. attention's
    # q . k: what a score clip bounds (`score_clip.ScoreClip`, QK-Clip)
    bilinear_score: bool = False

    def homogeneous(self, op: Op) -> tuple:
        """Where the output is positively homogeneous of degree one: the input indices i with f(..., c x_i, ...) =
        c f(...) and "param" if f(c W) = c f(W), for every c > 0 (the rest fixed). A score clip walks these from a
        score to the parameters that scale it (`score_clip.scaling_param`). Default: nowhere."""
        return ()

    def linear_inputs(self, op: Op) -> tuple:
        """Where the output is linear (additive and homogeneous), the rest fixed: input indices and "param", as in
        `homogeneous`; no second derivative there. Read by `seeded` (a pair's factors and path curvature). Default:
        nowhere."""
        return ()

    def coordinate_scale_input(self, op: Op, dims: set) -> int | None:
        """Input whose independent ``dims`` scales remain independent at the output; default: none."""
        return None

    def noise_channel(self, op: Op):
        """The noise channel (`rules.NOISE_CHANNELS`) the op injects a fresh-per-step perturbation into (e.g. a dropout
        mask), or None. Its delta rule gives the injected noise when called in that channel; `solve` sweeps the noise
        channels only for graphs with such a source, so other graphs are untouched."""
        return None

    def param_roles(self, op: Op) -> tuple[str, ...]:
        """How the op applies each stored axis of its parameter (`Param.shape` order), from which the parameter's norm
        is read (`param_geometry.ParamNorm`): "in" (summed against the op's input), "out" (indexes only what it writes:
        the output, or an internal quantity such as logits) or "diag" (indexes input and output alike: one independent
        map per index). Only ops with a parameter define it."""
        raise NotImplementedError(f"{self.kind} has no parameter")

    def param_transposed(self, op: Op) -> bool:
        """Whether the op uses its matrix parameter transposed (its input side is the parameter's out dims, e.g. a
        tied head): the fans a linear use reads (`primitives.linear.FAN_IN`), the stream sides of weights (`roles`)."""
        return False

    def deferred_inputs(self, op: Op) -> tuple[int, ...]:
        """For a stream-updating op: the inputs whose (block-local) parameters act only on what earlier blocks wrote
        into the stream, so the solver maximises them after this op's write (`solve._objective_order`), as the
        unrolled network orders them. E.g. a multi-stream residual's mixing and write vector."""
        return ()

    def parameter_scaled_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs whose contribution is multiplied by this op's parameter in the solver's imposed-scale sense
        (`solve`); default: none."""
        return ()

    def parameter_multiplied_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs multiplied elementwise by this op's own trainable parameter (a gate of the groups feeding them,
        `roles`); separate from `parameter_scaled_inputs`, which is the solver's imposed-scale meaning."""
        return ()

    def multiplicative_inputs(self, op: Op) -> tuple[tuple[int, int], ...]:
        """Operand-index pairs ``(value, trainable_factor)``: operand ``value`` is multiplied by operand ``factor``."""
        return ()

    def role_path(self, op: Op, input_index: int) -> str | None:
        """This operand's structural path contribution, or ``None`` when transparent."""
        variant = self.variant(op)
        # A variant-free unary op (linear, reshape, norm, gain), a sum or a concatenation adds no structure to the path
        # (a parameter's multiplication of the path is a gate, `parameter_multiplied_inputs`, not a path label).
        if (len(op.inputs) == 1 and variant is None) or self.sums_operands or self.joins_operands:
            return None
        label = f"{self.kind}[{input_index}]"
        return label + (f"={variant}" if variant else "")

    def stream_depth(self, op: Op):
        """For a stream-starting op (``stream_role`` "start"): how its number of blocks grows (a `Mono`)."""
        raise NotImplementedError(f"{self.kind} does not start a stream")

    def keeps_entries(self, op: Op) -> bool:
        """Whether each output entry is the input entry at the same place, up to constants (the frontend's walk to
        a fixed table added upstream)."""
        return False

    def exact_quantities(self, op: Op) -> tuple[str, ...]:
        """Which of forward / grad / delta of the output equal those of the node holding the input, entry for entry
        (a layout step the frontend measures through that node); default: none."""
        return ()

    def copy_axes(self, op: Op, repeated: bool = False) -> tuple[int, ...]:
        """Positions of the output's dims along which it is an exact copy of one vector (a broadcast into new axes),
        e.g. a residual stream copied into n streams, which then deviate from their mean only through what the
        blocks write (`primitives.hyper_residual`); with ``repeated``, also the input dims it repeats into larger ones
        (groups of equal slices, e.g. kv heads -> query heads). The op's backward sums the gradients of those copies:
        a common part adds coherently, an independent one as a CLT sum (claims.BROADCAST_BACKWARD_SUM;
        `provenance.copy_common` derives whether the common part exists)."""
        return ()

    def keeps_history(self, op: Op) -> bool:
        """For a stream-starting op: whether its stream keeps what every block writes as a separate entry that every
        later block reads (a depth stack), rather than one tensor each block adds into (a residual stream, read once
        per layer). An op of the block reading such a stream reads every earlier block's entry, so the gradient it
        sends to the stream sums over the later blocks (`solve._repeated_reads`)."""
        return False

    def added_table(self, op: Op) -> str | None:
        """The fixed table (a buffer's name) the op adds to its input, if any (`frontend`)."""
        return None

    def variant(self, op: Op) -> str | None:
        """Which of the primitive's variants the op is, where its claims differ by variant (an activation's
        ``fn``); `nondegeneracy` matches it against `claims.positivity.ATTAINS`."""
        return None

    def carried(self, op: Op) -> tuple:
        """The inputs whose feature coordinates the output carries (elementwise, per-coordinate and regrouping ops,
        sums, attention's mixing of values; a linear map or a contraction starts a new space). Read by `roles`."""
        raise NotImplementedError(f"{self.kind}: carried")

    def param_is_multiplier(self, op: Op) -> bool:
        """Whether the op's parameter acts as a multiplier rather than an init scale (`derive`'s
        ``init_independent_of`` then leaves it free)."""
        return False

    contracts_pairs: bool = False          # a pairwise contraction: its backward sums over the pairs read

    def pair_inputs(self, op: Op) -> tuple[int, ...]:
        """The inputs whose (query, key) pairs a read of the output reads entry by entry (`read_pairs`): every input of
        an elementwise or support-keeping op; none: the op reads them itself."""
        return tuple(range(len(op.inputs))) if self.elementwise or self.keeps_support(op, masked=False) else ()

    def keeps_support(self, op: Op, masked: bool) -> bool:
        """Whether each output entry is a function of the input entry at the same (query, key) place that keeps a hidden
        pair hidden: a masked score (-inf) masked (``masked``, `restriction`, its noted visibility too), else a zero
        weight zero (`weight_counts`)."""
        return False

    def pair_counts(self, op: Op) -> "PairCounts | None":
        """Which (query, key) pairs the op's pairwise output shows, as counts (a key mask, a softmax over keys, their
        concatenation along keys); None: the op says nothing about it. A softmax built on such a tensor
        and an attend reading its probabilities take it as their ``keys`` / ``queries`` when not given
        (`Graph.softmax`, `Graph.attend`)."""
        return None

    def own_through(self, op: Op, ins: list, fwd: dict, scales: dict, ctx) -> Any:
        """Scale of an own (source-row) component through the op (`solve._own_component_issues`), given the inputs'
        own components ``ins`` (None: absent) and forward scales ``fwd``; None: dropped. The default drops it (a
        random matrix, a contraction, softmax or attention mixes it with independent sources)."""
        return None

    # ----- structural zeros (`onset`) ----------------------------------------------------------------------------
    def forward_zero(self, op: Op, z: list[bool], pz: bool | None) -> bool:
        """Is the output identically zero? ``z``: the inputs' zero flags; ``pz``: the parameter's (None: none)."""
        raise NotImplementedError(f"onset: no forward-zero rule for op kind {self.kind!r}")

    # ----- index-level liveness (`liveness`, helpers in `dependence`) ------------------------------------------------
    def constants(self, op: Op, step):
        """The output's structural constants (a float64 tensor of its executed shape: an entry's constant value, NaN
        where it varies) given the inputs' (`dependence.Step`); None: every entry varies (conservative)."""
        return None

    def demand(self, op: Op, step, out) -> tuple[list, Any]:
        """Which entries of each input (bool tensors of their executed shapes) and of the parameter (of its stored
        shape; None without one) some demanded entry of the output (``out``, a bool tensor of its executed shape)
        depends on at a generic point (`dependence.Step`: shapes, attributes and the inputs' structural constants,
        never values)."""
        raise NotImplementedError(f"liveness: no demand rule for op kind {self.kind!r}")

    # ----- symmetries: identical copies and the loss's invariances (`onset.invariant_params`) ------------------------
    # whether the op treats every slice of each axis it does not mix alike (no axis is rolled, shifted or split), so slices
    # that are identical stay identical: `copy_flow`'s default
    equivariant: bool = False

    def fixed_sums(self, op: Op) -> frozenset[str]:
        """Axes whose sum is exactly input-independent in the executed output."""
        return frozenset()

    def mixing_bound(self, op: Op, source: str, composition_depth: Mono | None = None) -> MixingBound | None:
        """When ``source`` is the summed axis of a stream mixing: how the executed matrix acts (`MixingBound`); None:
        not a stream mixing."""
        return None

    def noncancelling(self, op: Op) -> bool:
        """Whether an axis-sum of the output has the entries' two-sided scale."""
        return False

    def coherence_sign(self, op: Op, own: bool) -> str | None:
        """Why this op can flip the sign of a change's terms along a readout's init weight, so that its coherence
        coefficient cancels at particular base constants (`assumptions.readout_coherence`); None: it keeps every
        term's sign at every constant. ``own``: a trained matrix other than the readout reads the output, so its own
        update reads x . x' (`provenance.coherent_readouts`)."""
        return f"{self.kind} has no sign rule"

    def equivariant_at(self, op: Op) -> bool:
        """`equivariant` for this op (a variant of the kind may not be)."""
        return self.equivariant

    def copy_flow(self, op: Op, copies: list[frozenset[str]]) -> frozenset[str]:
        """The dim names along which the output's slices are identical, given ``copies`` per input (the names along which
        its slices are). An equivariant op keeps an axis when every input is a copy along it or lacks it (the same for
        every slice) and no parameter is indexed by it (its slices would differ); another op keeps none."""
        if not self.equivariant_at(op):
            return frozenset()
        out = {d.name for d in op.output.dims}
        keep = set(out)
        for t, c in zip(op.inputs, copies):
            keep &= set(c) | (out - {d.name for d in t.dims})
        if op.param is not None and not self.constant_param:
            keep -= {d.name for d in op.param.shape}
        return frozenset(keep)

    def invariance(self, op: Op, out: frozenset, copies: list[frozenset[str]]) -> list[frozenset]:
        """The transformations of each operand (the inputs, then the parameter if any) the loss is invariant to, given those
        of the output (``out``, a set of `ANY`, `SCALE`, `POSITION`, `KEYS`) and the dims along which each input's slices
        are identical (``copies``): an operand whose every change is one of the output's invariances (or none at all, for
        the values the op is at) gets `ALL`, i.e. an identically zero gradient. Default: an ignored output's operands are
        ignored (`passes`), nothing else."""
        return [passes(out)] * (len(op.inputs) + (op.param is not None))

    def copy_backward(self, op: Op, xs: list, g, p, factor, a, numeric_scales, sym) -> tuple[list, list]:
        """The gradients of the inputs (`backward`) and their centered parts along the inputs' copy axes, given the
        copies' state ``sym`` (`copies.OpSymmetry`; a centered part None: copy-constant). An op whose backward
        annihilates the copy-constant part of an input's gradient returns that centered part as the gradient. The
        default reads `backward` and,
        for an affine op `copies.centered` (first order in the deviations of what the Jacobian reads: the parameter's);
        another op without its own rule bounds a centered part by the whole gradient (`copies.COPY_DEVIATION`)."""
        from .. import copies, rules
        grads = rules.backward(op, xs, g, p, factor, a)
        if not self.affine:
            return grads, [dict.fromkeys(axes, grad) for axes, grad in zip(sym.axes, grads)]
        return grads, copies.centered(self, op, xs, grads, p, factor, a, sym)

    def capture_law(self, op: Op, laws: list, scales: dict) -> Law:
        """The output's population `capture.Law` from the inputs' (``scales``: trained scales by tensor name), for the
        input capture of the updates that read it (`capture.input_laws`). Default: not determined."""
        return Law.UNKNOWN

    def backward_zero(self, op: Op, z: list[bool], pz: bool | None) -> tuple[list[bool], bool | None]:
        """For a nonzero output gradient: (is each input's gradient identically zero, is the parameter's; None
        without a parameter)."""
        raise NotImplementedError(f"onset: no backward-zero rule for op kind {self.kind!r}")

    def changes(self, op: Op, d: list[bool], z0: list[bool], z1: list[bool], dp: bool, pz0: bool | None) -> bool:
        """Does the output change over a step? ``d``: input changes; ``z0`` / ``z1``: input zero flags before /
        after; ``dp``: the parameter changes; ``pz0``: it is zero before. From the op's exact finite difference."""
        raise NotImplementedError(f"onset: no change rule for op kind {self.kind!r}")

    def eps_dominated(self, op: Op, z: list[bool]) -> bool:
        """Whether a zero input leaves the output set by a normaliser's eps (`onset.Onset.eps_dominated`)."""
        return False

    # ----- parities and coherence (`provenance`) -----------------------------------------------------------------
    def init_parity(self, op: Op, xs: list[Parity], sweep) -> Mapping:
        """Parity of the output at init from the inputs' (`provenance.init_provenance`); ``sweep`` holds the
        analysis state (its result, the vectors fed to each weight, the op's transpose history)."""
        raise NotImplementedError(f"provenance: no parity rule for op kind {self.kind!r}")

    def change_coherence(self, op: Op, trained: dict[str, bool], assumptions):
        """How a contraction over a growing dim acts on changes in training (`provenance.change_coherence`), or None
        for an op that sums over no growing dim."""
        return None

    # ----- execution (`torch_model.GraphModel`) ------------------------------------------------------------------
    @property
    def executed(self) -> bool:
        return type(self).run is not Primitive.run

    def run(self, op: Op, xs: list, w, ctx):
        """The output from the input values and the parameter as used (multiplier x stored; None without one)."""
        raise NotImplementedError(self.kind)

    def predict(self, op: Op, xs: list[Moments], ctx) -> Moments:
        """The output's `Moments` at init from the inputs'. An op may leave what a consumer needs beyond the
        consumer's inputs' moments in ``ctx.notes`` (keyed by its output tensor; one prediction pass), e.g. softmax
        records its scores' RMS and mask for the attend that averages with its probabilities."""
        raise NotImplementedError(self.kind)

    def init(self, op: Op, shape: list[int], scale: float, ctx):
        """The stored parameter at init, ``scale`` being its rule's init scale: entries of std = the base std (1 for
        unit scaling, else the op's base gain) x scale, drawn from ``ctx.init_law`` (`init_law`; each group member's
        out x in matrix is one orthogonal draw)."""
        import torch
        from ..init_law import InitLaw, matrices, orthogonal_, uniform_
        std = base_std(op, ctx) * scale
        if ctx.init_law == InitLaw.ORTHOGONAL:
            return orthogonal_(torch.empty(shape), std, *matrices(op.param, ctx.numel, _stored_transposed(op)))
        if ctx.init_law == InitLaw.UNIFORM:
            return uniform_(torch.empty(shape), std)
        return torch.randn(shape) * std

    def base_gain(self, op: Op, ctx) -> float:
        """The base constant that makes the output O(1) for O(1) weights (e.g. a CLT 1/sqrt(base fan-in)): the base
        std of a random init, and unit scaling's forward multiplier."""
        return 1.0

    def base_factor(self, op: Op, value: float, ctx) -> float:
        """A derived factor's value from its value relative to the base shape."""
        return value

    # ----- the infinite-width limit (`tp.program.LimitModel`) ----------------------------------------------------
    def limit(self, op: Op, model, xs: list, layer: int, name: str):
        """The output's tape node from the inputs' (which series operation the op is)."""
        raise NotImplementedError(f"limit of op kind {self.kind!r}")

    limit_masked: bool = False              # its `limit` reads the key mask of its inputs (`tp.tape.Node.mask`)

    def limit_fluctuation(self, op: Op, model, layer: int, exponent, coef) -> tuple | None:
        """(exponent, coefficient) of an init fluctuation carried from input 0 to a zero-limit output, or None if the
        op does not carry one (only ops linear in that input with a deterministic coefficient do)."""
        return None

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op: Op, xs: list, y: Moments, sc):
        """The op's `step_constants.StepRule` for the first optimizer step: its output's mean absolute value where it is not
        a Gaussian's, how a gradient's mean square passes back to each input, and the law of its parameter's summed
        gradient. ``xs``: the inputs' `step_constants.Stat`, ``y``: its output's `Moments` (from `predict`), ``sc``: the
        `step_constants.StepContext` (its ``ctx`` is the model's execution context at the shape). Each primitive states the
        exact identities it applies (claims `linear_backward_random`, `rms_norm_backward`, ...). A primitive without one
        states why in ``first_step_excluded``."""
        raise UnsupportedFirstStepError(self.kind, op, self.first_step_excluded)

    # ----- Lipschitz certificates (`lipschitz.certify`) -----------------------------------------------------------
    def lipschitz(self, op: Op, xs: list, weight, ctx):
        """The op's `lipschitz.OpBound` on the balls of its inputs' magnitude bounds, from the inputs'
        `lipschitz.Measured` ``xs`` and its parameter's norm symbol ``weight`` (a `lipschitz.Bound`, None without one;
        the norm `weight_norm` measures). ``ctx``: the execution context at the shape (with ``seq_len``). A variant
        without a finite bound returns `lipschitz.no_rule` with its reason."""
        raise NotImplementedError(f"{self.kind}: no Lipschitz rule")

    def weight_norm(self, op: Op, w, ctx) -> float:
        """The norm, in which `lipschitz` bounds the op, of its parameter ``w`` as used (torch, float64): the use's
        `param_geometry.ParamNorm`, the norm `calculus.Dual` steps in."""
        from ..param_geometry import norm_value, use_norm
        return norm_value(use_norm(op), len(op.param.group_dims), w)

    def normalised_rms(self, op: Op, xs: list, w, ctx):
        """For an op with a `lipschitz.normaliser`: the RMS of every group it normalises, from its inputs' values and its
        parameter as used (torch), what its premise symbol bounds from below (`lipschitz.measured_floors`)."""
        raise NotImplementedError(f"{self.kind} normalises nothing")

    def lipschitz_layouts(self, op: Op) -> bool:
        """Whether `lipschitz` holds whatever executed axes its tensors' features sit on (an entrywise op), or checks
        them itself (`lipschitz.feature_axes`); otherwise `lipschitz.certify` gives a non-trailing layout no bound."""
        return False

    # ----- the NETSOR view (`netsor`, `min_width`) ----------------------------------------------------------------
    def netsor(self, op: Op, ctx):
        """The op at init as a `netsor` instruction (``ctx``: the execution context at the shape), or `netsor.Outside`
        with the reason it is none (the default: only the ops a width theorem is stated for override it)."""
        return Outside(f"{self.kind} {op.output.name!r}: not a NETSOR instruction at init")

    # ----- the torch frontend (`frontend.trace`) -----------------------------------------------------------------
    def traced(self) -> tuple:
        """The torch-level functions that trace to this primitive: plain functions a model calls (defined with the
        primitive, torch imported inside them), which the frontend's tracer keeps as single graph nodes (fx
        autowrap) and hands to `trace`. Empty for the primitives the frontend reaches through torch's own ops."""
        return ()

    def trace(self, builder, node, args: list):
        """The frontend's `Value` for a traced call of one of ``traced()`` (``builder``: the frontend's graph
        builder, ``node``: the fx node in the base build, ``args``: its positional arguments' values; keyword
        arguments are read from ``node.kwargs``)."""
        raise NotImplementedError(f"{self.kind} traces no torch function")

    # ----- validation (`tests/test_conformance.py`) --------------------------------------------------------------
    def conformance_case(self):
        """A small graph using this primitive and how to measure it (`validate.ConformanceCase`), or None. The
        conformance test runs every primitive's case (a new primitive is measured automatically) and the
        positivity bookkeeping instruments its graph."""
        return None


# ----- shared execution helpers -------------------------------------------------------------------------------------

def base_std(op: Op, ctx) -> float:
    """Base std of the op's parameter: an override, 1 for unit scaling, else the base gain of the use it is
    initialised at (`Context.init_op`; a shared weight's later uses read the same entries)."""
    from . import of
    first = ctx.init_op(op) if ctx.init_op is not None else op
    return ctx.base_std.get(op.param.name, 1.0 if ctx.unit else of(first).base_gain(first, ctx))


def stored_std(op: Op, ctx) -> float:
    """Entry std of an op's stored parameter at init, from the rules (0: a zero init)."""
    scale = ctx.init_scale(op)
    return 0.0 if scale is None else base_std(op, ctx) * scale


def weight_std(op: Op, ctx) -> float:
    """Entry std of an op's effective weight (multiplier x stored) at init, from the rules."""
    return stored_std(op, ctx) * ctx.multiplier(op)


class PairCounts(NamedTuple):
    """How the keys each query sees (``keys``) and the queries that see each key (``queries``) grow; ``masked``: the
    hidden pairs are masked scores (-inf, a key restriction), not zero weights; ``given``: stated by the caller."""
    keys: Mono
    queries: Mono
    masked: bool = False
    given: tuple[bool, bool] = (False, False)   # keys, queries stated by the caller (a traced mask's), not derived


def pair_counts(t) -> PairCounts | None:
    """The pair counts of a pairwise tensor from its producer (`Primitive.pair_counts`), or None."""
    from . import of
    return None if t.producer is None else of(t.producer).pair_counts(t.producer)


def support_source(t, masked: bool) -> Op | None:
    """The op that sets ``t``'s support: its producer, through ops that keep it (`Primitive.keeps_support`; ``masked``:
    -inf scores, else zero weights); None: a graph input."""
    from . import of
    op = t.producer
    while op is not None and of(op).keeps_support(op, masked):
        op = op.inputs[0].producer
    return op


def restriction(scores) -> PairCounts | None:
    """The pair counts a key restriction gives ``scores`` (`pair_counts` of their `support_source`), or None. Fails
    closed on an op that reads masked scores but may unmask them (tanh(-inf) = -1, a negative scale, dropout)."""
    op = support_source(scores, masked=True)
    counts = None if op is None else pair_counts(op.output)
    if op is not None and counts is None and any(getattr(_own(x, True), "masked", False) for x in op.inputs):
        raise ValueError(f"{op.output.name}: a {op.kind} op reads masked scores but does not keep them masked "
                         "(`Primitive.keeps_support`), so the keys its softmax sees are not derivable")
    return counts


def weight_counts(weights) -> PairCounts | None:
    """The pair counts of attention ``weights``: their `support_source`'s; an elementwise op combining several weights
    that all have counts (p1 - c p2: 0 op 0 = 0) shows at most the union of their pairs (the largest counts). Fails
    closed on any other op that reads weights with counts, or masked scores as weights."""
    from . import of
    seen: dict = {}

    def combined(t, top):
        op = support_source(t, masked=False)
        if op is None or pair_counts(op.output) is not None:
            return None if op is None else pair_counts(op.output)
        if id(op) not in seen:
            elementwise = of(op).elementwise
            if not elementwise and not top:
                return None                 # not a combination of weights: refused where it reads them, if at all
            parts = [combined(x, False) if elementwise else _own(x, False) for x in op.inputs]
            seen[id(op)] = _union(op, parts, elementwise)
        return seen[id(op)]

    return combined(weights, True)


def _union(op, parts, elementwise) -> PairCounts | None:
    if not any(parts):
        return None
    if not elementwise or len(parts) < 2 or not all(parts) or any(part.masked for part in parts):
        raise ValueError(f"{op.output.name}: a {op.kind} op reads attention weights but does not keep zero weights "
                         "zero (`Primitive.keeps_support`), so the pairs its attend sums over are not derivable")
    union = PairCounts(mono_max([part.keys for part in parts]), mono_max([part.queries for part in parts]))
    if not isinstance(union.keys, Mono) or not isinstance(union.queries, Mono):
        raise ValueError(f"{op.output.name}: its weights' pair counts {parts} grow differently by direction")
    return union


def _reached(t, gradient: bool = True):
    """The contractions (`Primitive.contracts_pairs`) a read of ``t`` reaches, each with the pair counts the key masks
    on the way show (None: every pair; several: the fewest), back through the inputs ops pass pairs from
    (`Primitive.pair_inputs`; ``gradient``: only those they send a gradient to, `Primitive.backward_zero`)."""
    from . import of
    seen, stack = set(), [(t, None)]
    while stack:
        x, shown = stack.pop()
        op = x.producer
        if op is None or (id(op), shown) in seen:
            continue
        seen.add((id(op), shown))
        primitive = of(op)
        if primitive.contracts_pairs:
            yield op, shown
            continue
        passed = primitive.pair_inputs(op)
        stopped = _stopped(op) if gradient and passed else [False] * len(op.inputs)
        if len(passed) == 1 and primitive.pair_counts(op) is not None:     # a key mask; a join passes them on
            shown = _tighter(shown, primitive.pair_counts(op), op)
        stack.extend((op.inputs[i], shown) for i in passed if not stopped[i])


def _stopped(op) -> list[bool]:
    """Which of ``op``'s inputs it sends no gradient to (`Primitive.backward_zero`)."""
    from . import of
    return of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)[0]


def own_counts(op) -> PairCounts:
    """A contraction's own pair counts (before any read narrowed them)."""
    return op.own_pairs or PairCounts(op.attrs["keys"], op.attrs["queries"])


def unrestricted_pairs(graph, scores) -> PairCounts:
    """The pairs of unrestricted ``scores``: the largest of their contractions' own counts, else the graph's ``seq``."""
    own = [own_counts(op) for op, _ in _reached(scores, gradient=False)]
    return PairCounts(mono_max([p.keys for p in own] or [graph.seq]), mono_max([p.queries for p in own] or [graph.seq]))


def read_by(op) -> None:
    """Record ``op``'s reads of the contractions behind the inputs it sends a gradient to (`read_pairs`), unless it only
    passes their pairs on (`Primitive.pair_inputs`)."""
    from . import of
    if of(op).pair_inputs(op):
        return
    for x, stopped in zip(op.inputs, _stopped(op)):
        if not stopped:
            read_pairs(x)


def read_pairs(t) -> None:
    """Record a read of ``t``: each contraction behind it sums its gradient over the union of the pairs its reads see
    (the largest counts; through key masks their pairs, capped by the contraction's own, else all of them)."""
    for op, shown in _reached(t):
        shown = _capped(shown, own_counts(op), op)
        current = shown if op.own_pairs is None else PairCounts(mono_max([op.attrs["keys"], shown.keys]),
                                                                mono_max([op.attrs["queries"], shown.queries]))
        if not isinstance(current.keys, Mono) or not isinstance(current.queries, Mono):
            raise ValueError(f"{op.output.name}: its readers' pair counts {current} grow differently by direction")
        op.own_pairs = own_counts(op)
        op.attrs.update(keys=current.keys, queries=current.queries)


def _capped(shown: PairCounts | None, own: PairCounts, op) -> PairCounts:
    """A read's pairs capped by the contraction's ``own``, count by count; where a count and its cap grow along
    different axes, one the caller gave is kept and a derived one fails closed."""
    if shown is None:
        return own
    capped = []
    for count, bound, given in zip(shown[:2], own[:2], shown.given):
        least = mono_min([count, bound])
        if not isinstance(least, Mono) and not given:
            raise ValueError(f"{op.output.name}: a read's pair counts {shown} and its own {own} grow differently by "
                             "direction")
        capped.append(least if isinstance(least, Mono) else count)
    return PairCounts(*capped)


def _tighter(shown: PairCounts | None, counts: PairCounts, op) -> PairCounts:
    """The pairs both an outer restriction (``shown``) and a mask's ``counts`` show: the fewest."""
    if shown is None:
        return counts
    tighter = PairCounts(mono_min([shown.keys, counts.keys]), mono_min([shown.queries, counts.queries]), True,
                         (shown.given[0] and counts.given[0], shown.given[1] and counts.given[1]))
    if not isinstance(tighter.keys, Mono) or not isinstance(tighter.queries, Mono):
        raise ValueError(f"{op.output.name}: nested key masks show pair counts {shown}, {counts} that grow differently "
                         "by direction")
    return tighter


def _own(t, masked: bool) -> PairCounts | None:
    """``t``'s pair counts one op deep (its `support_source`'s), never failing closed."""
    op = support_source(t, masked)
    return None if op is None else pair_counts(op.output)


def note_through(op: Op, ctx) -> None:
    """Hand an op that keeps masked scores masked its input's noted key visibility (`keymask.Visibility`)."""
    from . import of
    from .keymask import Visibility
    if of(op).keeps_support(op, masked=True) and isinstance(ctx.notes.get(op.inputs[0]), Visibility):
        ctx.notes[op.output] = ctx.notes[op.inputs[0]]


def count_attrs(key_count) -> dict:
    """The op attribute of a finite key-position count expression (none: the keys are the queries' positions)."""
    return {} if key_count is None else {"position_count": key_count}


def finite_keys(op, ctx) -> int:
    """The number of key positions an attention op mixes over: its finite count at the context's shape."""
    return ctx.position_count(op.attrs.get("position_count"))


def first_step_keys(op, sc, source) -> int:
    """An attention op's key count (`finite_keys`), checked against its key-side operand's position extent (``source``, a
    `step_constants.Stat`)."""
    keys = finite_keys(op, sc.ctx)
    if sc.extent(source) != keys:
        raise UnsupportedFirstStepError(
            op.kind, op, f"its key-side operand has {sc.extent(source)} positions but the op counts {keys} keys")
    return keys


def mix(a: Moments, b: Moments) -> Moments:
    """Sum of two independent tensors: RMS and correlation combine by power."""
    (ra, pa), (rb, pb) = a, b
    power = ra * ra + rb * rb
    return math.sqrt(power), ((ra * ra * pa + rb * rb * pb) / power if power > 0 else 0.0)
