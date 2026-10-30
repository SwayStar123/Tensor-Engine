"""The primitive contract: everything the engine knows about one op kind, in one class.

A primitive is one small class (`Primitive` subclass, one module per op kind) registered in
`tensor_engine.primitives.PRIMITIVES`. Its builders (``builders``: static methods taking the graph first, e.g.
`Linear.linear`) are the `Graph` methods that add its ops; graph.py installs them and keeps only the IR's
infrastructure. Every part of the engine that needs to know what an op does asks its
primitive (`primitives.of(op)`), never the op's kind:

* theory (`rules.forward` / `delta` / `backward` / `param_activation` dispatch here): scale exponents of the
  output at init, of its change per step, of the gradients, and of a parameter's gradient activation, each
  computed from the claims the primitive declares in ``claims`` (claim names in `tensor_engine.claims`), under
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

Methods without a default must be defined by every primitive; the defaults are the ones that hold for any op
(e.g. a parameter-free op has no parameter gradient). Rules must read claims and the shared helpers through
module globals (``from ..claims import X``; ``rules.helper(...)``) so tests can patch them in every module.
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
from enum import Enum
from typing import TYPE_CHECKING, Any

from .. import rules
from ..assumptions import TRAINED_GAIN_READING, Coherence, GradientScale, Stated
from ..capture import Law
from ..exponents import ONE, Mono, Scale, mono_max

if TYPE_CHECKING:
    from ..graph import Dim, Op, Tensor
    from ..solve import Derivation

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


class UndeclaredSums(NotImplementedError):
    """A primitive's accumulations that are not declared yet (`Primitive.sums` names them)."""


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
class Accumulation:
    """A sum an op computes over ``length`` terms (K), whose result is ``gain`` larger than one term's RMS (exponents:
    K/2 for independent terms, K for aligned ones; `rules.sum_gains`). `precision.accumulation` reads its rounding
    error."""
    what: str
    length: Mono
    gain: Scale
    assumes: tuple[Stated, ...] = ()        # e.g. `TRAINED_GAIN_READING`


class Sums(Enum):
    """What a primitive's `accumulations` covers (a str in its place names the sums not declared yet)."""
    NONE = "none"           # no sum along a scaling axis
    DECLARED = "declared"   # its `sum_rule`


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
    layout_preserving: bool = False       # output has exactly the physical axes shared by every activation input
    tp_layout_transform: bool = False     # TP rule validates and converts a physical layout to its tape layout
    elementwise: bool = False             # each output entry reads only the inputs' entries at the same place
    sums: Sums | str | None = None        # stated by every primitive; a str names undeclared sums (they raise)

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

    def regime_reads(self, op) -> tuple[RegimeRead, ...]:
        """Operand reads declared by this primitive variant."""
        return ()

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
        raise NotImplementedError(self.kind)

    def delta(self, op: Op, xs: list, dxs: list, p, ctx) -> list:
        """Terms of the output's change per step in the channel ``ctx.channel`` (`rules.delta`), from the inputs'
        scales and changes (``dxs[i]`` None: no change in this channel)."""
        raise NotImplementedError(self.kind)

    def backward(self, op: Op, xs: list, g, p, factor, a) -> list:
        """The gradient scale of each input, given the output's ``g``, the op's fused multiplier ``factor`` (None
        without one) and the `Assumptions` ``a``."""
        raise NotImplementedError(self.kind)

    def param_activation(self, op: Op, xs: list, a, factor=ONE):
        """The parameter's gradient entries are the output gradient's times this (`rules.param_activation`); only
        ops with a parameter define it."""
        raise NotImplementedError(f"{self.kind} has no parameter")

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
        tied head): `Graph.fans`, the stream sides of weights (`roles`)."""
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

    def visible_keys(self, op: Op):
        """How the number of keys each query sees grows (a `Mono`), for an op whose output is a pairwise (query, key)
        tensor restricted to fewer keys than its key positions (a key mask, a softmax over them, their concatenation
        along keys); None: the op says nothing about it. A softmax built on such a tensor and an attend reading its
        probabilities take it as their ``keys`` when not given (`Graph.softmax`, `Graph.attend`)."""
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
    def init_parity(self, op: Op, xs: list[dict], sweep) -> dict:
        """Parity of the output at init from the inputs' (`provenance.init_provenance`); ``sweep`` holds the
        analysis state (its result, the vectors fed to each weight, the op's transpose history)."""
        raise NotImplementedError(f"provenance: no parity rule for op kind {self.kind!r}")

    def accumulations(self, op: Op, d: Derivation) -> tuple[Accumulation, ...]:
        """The sums the op computes (forward, backward, weight gradient), their gains read off the derivation ``d``
        (`precision.accumulation`)."""
        if isinstance(self.sums, str):
            undeclared(self.kind, self.sums)
        if self.sums is Sums.NONE:
            return ()
        if self.sums is Sums.DECLARED:
            return self.sum_rule(op, d)
        raise TypeError(f"accumulation: op kind {self.kind!r} states no `Sums` (an engine bug)")

    def sum_rule(self, op: Op, d: Derivation) -> tuple[Accumulation, ...]:
        """The declared sums (`Sums.DECLARED`)."""
        raise TypeError(f"accumulation: {self.kind} declares sums but has no sum rule (an engine bug)")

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
        from ..init_law import InitLaw, matrices, orthogonal_
        if ctx.init_law == InitLaw.ORTHOGONAL:
            return orthogonal_(torch.empty(shape), base_std(op, ctx) * scale,
                               *matrices(op.param, ctx.numel, _stored_transposed(op)))
        return torch.randn(shape) * base_std(op, ctx) * scale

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


def undeclared(kind: str, sums: str):
    """A primitive's accumulations that are not declared yet: refuse rather than report none."""
    raise UndeclaredSums(f"{kind}: accumulation of {sums} is not declared")


def sequence_uses(op: Op) -> Mono:
    """A use's hard count per example: its ``uses`` (positions x broadcast copies) without a batch factor."""
    uses = op.attrs.get("uses", ONE)
    if uses.get("batch") not in (0, 1):
        raise ValueError(f"{op.output.name}: uses {uses} scales with batch^{uses.get('batch')}, not as the batch")
    return uses - Mono.of(batch=uses.get("batch"))


def weight_gradient(op: Op, d: Derivation, effective: Mono, share: Mono = ONE, within: Mono = ONE) -> Accumulation:
    """A weight gradient's sum over its hard per-step count, the batch times `sequence_uses`, times ``share`` (<= 1:
    the fraction of those terms one entry's gradient reads nonzero, e.g. a routed member's k / N; the others add exact
    zeros), times ``within`` terms per use (e.g. the sources a query reads; a use's terms aligned in training). P_eff
    (``effective`` <= uses) sets only its coherence: independent over batch x P_eff in training (over all the terms
    when there are fewer), over every term at init (claims.EQUICORRELATED_SUM)."""
    if not effective.le(op.attrs.get("uses", ONE)):
        raise ValueError(f"{op.output.name}: P_eff {effective} exceeds the hard use count {op.attrs.get('uses', ONE)}; "
                         "declare the graph's uses (the per-step positions) as well as its positions")
    if not share.le(ONE):
        raise ValueError(f"{op.output.name}: a share {share} of the uses that grows")
    batch = Mono.of(batch=1)
    count, pooled = batch + sequence_uses(op) + share + within, batch + effective
    if d.assumptions.gradient_scale == GradientScale.INIT or count.le(pooled):
        independent = count
    elif pooled.le(count):
        independent = pooled
    else:
        raise ValueError(f"{op.output.name}: the weight gradient's {count} terms and batch x P_eff {pooled} are "
                         "incomparable; project the graph onto a scaling ray with Graph.along")
    trained = independent != count
    return Accumulation("weight gradient", count, mono_max(rules.effective_sum_gains(count, independent)),
                        (TRAINED_GAIN_READING,) if trained else ())


def backward_coherence(d: Derivation) -> tuple[Coherence, tuple[Stated, ...]]:
    """How a backward sum's terms add: coherently at the training gradient scale (training correlates them, an upper
    bound stated as `TRAINED_GAIN_READING`), independently at init (`GradientScale`)."""
    if d.assumptions.gradient_scale == GradientScale.TRAINING:
        return Coherence.ALIGNED, (TRAINED_GAIN_READING,)
    return Coherence.INDEPENDENT, ()


def backward_sum(what: str, length: Mono, d: Derivation) -> Accumulation:
    """A backward sum over ``length`` terms at `backward_coherence`."""
    how, stated = backward_coherence(d)
    return Accumulation(what, length, rules.aligned_gain(length, how), stated)


def product_sum(what: str, length: Mono, term: Scale, op: Op, d: Derivation,
                assumes: tuple[Stated, ...] = ()) -> Accumulation:
    """A forward sum of ``length`` products of trained scale ``term`` (factor included): its gain is the output's
    trained scale over a term's (as `Linear.sum_rule`), resting on the op's own readings ``assumes`` and, once the
    output changes in training, on `TRAINED_GAIN_READING`."""
    trained = (TRAINED_GAIN_READING,) if d.delta.get(op.output.name) is not None else ()
    return Accumulation(what, length, d.trained(op.output.name) - term, assumes + trained)


def gradient_formed(op: Op, d: Derivation, index: int) -> bool:
    """Whether the backward pass forms input ``index``'s gradient (a graph input's is not)."""
    x = op.inputs[index]
    return d.grad.get(op.output.name) is not None and x.producer is not None and d.grad.get(x.name) is not None


def stream_depth_sums(op: Op, d: Derivation, branch: str,
                      assumes: tuple[Stated, ...] = ()) -> tuple[Accumulation, ...]:
    """A stream update's sums over the depth (``op.attrs["depth"]`` blocks): one write of ``branch`` per block, its
    init, own and propagated parts adding as `rules.depth_coherence` reads them (resting on ``assumes``); backward,
    one branch gradient per block."""
    depth, tied = op.attrs["depth"], rules.stream_depth_tied(op, d.assumptions)
    parts = [(d.forward[branch], Coherence.ALIGNED if tied else Coherence.INDEPENDENT),
             (d.own.get(branch), rules.depth_coherence(rules.Channel.SHARED, tied)),
             (d.delta.get(branch), rules.depth_coherence(rules.Channel.PROP, tied))]
    present = [(scale, how) for scale, how in parts if scale is not None]
    gain = (mono_max([scale + rules.aligned_gain(depth, how) for scale, how in present])
            - mono_max([scale for scale, _ in present]))
    sums = (Accumulation("depth", depth, gain, assumes + ((TRAINED_GAIN_READING,) if len(present) > 1 else ())),)
    if d.grad.get(op.output.name) is None:
        return sums
    how, stated = backward_coherence(d)
    if how == Coherence.INDEPENDENT:
        how = rules.depth_coherence(rules.Channel.PROP, tied)     # untied blocks' Jacobians are independent
    return sums + (Accumulation("depth gradient", depth, rules.aligned_gain(depth, how), stated),)


def derived_factor(op: Op, d: Derivation) -> Mono:
    """The op's multiplier exponent: its fixed one, else the derivation's."""
    return op.factor if op.factor is not None else d.evaluated_factors[op.output.name]


# ----- shared execution helpers -------------------------------------------------------------------------------------

def base_std(op: Op, ctx) -> float:
    """Base std of the op's parameter: an override, 1 for unit scaling, else the base gain of the use it is
    initialised at (`Context.init_op`; a shared weight's later uses read the same entries)."""
    from . import of
    first = ctx.init_op(op) if ctx.init_op is not None else op
    return ctx.base_std.get(op.param.name, 1.0 if ctx.unit else of(first).base_gain(first, ctx))


def weight_std(op: Op, ctx) -> float:
    """Entry std of an op's effective weight (multiplier x stored) at init, from the rules."""
    scale = ctx.init_scale(op)
    if scale is None:
        return 0.0
    return base_std(op, ctx) * scale * ctx.multiplier(op)


def visible_keys(t) -> "Mono | None":
    """The visible-key count of a pairwise tensor from its producer (`Primitive.visible_keys`), or None."""
    from . import of
    return None if t.producer is None else of(t.producer).visible_keys(t.producer)


def count_attrs(key_count) -> dict:
    """The op attribute of a finite key-position count expression (none: the keys are the queries' positions)."""
    return {} if key_count is None else {"position_count": key_count}


def finite_keys(op, ctx) -> int:
    """The number of key positions an attention op mixes over: its finite count at the context's shape."""
    return ctx.position_count(op.attrs.get("position_count"))


def require_square_first_step(op, keys: int, seq_len: int) -> None:
    """Reject attention whose source axis has a different extent than its queries (unequal extents, windows, appended keys):
    no source-axis covariance is derived for it."""
    if keys != seq_len:
        raise UnsupportedFirstStepError(
            op.kind, op, f"unequal query/source extents ({seq_len} queries, {keys} keys) have no derived first-step constants")


def mix(a: Moments, b: Moments) -> Moments:
    """Sum of two independent tensors: RMS and correlation combine by power."""
    (ra, pa), (rb, pb) = a, b
    power = ra * ra + rb * rb
    return math.sqrt(power), ((ra * ra * pa + rb * rb * pb) / power if power > 0 else 0.0)
