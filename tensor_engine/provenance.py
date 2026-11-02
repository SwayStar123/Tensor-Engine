"""Tensor Programs bookkeeping over a Graph: where every vector came from, and what that implies.

Symbolic, no numbers. Every random init object is a *source*: a matrix whose two sides grow is a
Gaussian matrix W (products W x and W^T y), a matrix with a fixed side is a set of i.i.d. initial
vectors (its columns or rows); gains, biases and residual steps are deterministic at init. Flipping a
source's sign is a symmetry of the init distribution, so every tensor has a *parity* per source
(odd -1, mixed 0, even when absent): an inner product (moment) of two tensors whose product is odd
under some source is exactly zero in the infinite-width limit.

From that the module derives what the engine otherwise configures:

* `init_coherence`: for every contraction over a growing dim (a linear map summing over its growing
  side, or `contract` over a growing dim), whether it is coherent at init: E[w x] (or E[a b]) can be
  nonzero, a law-of-large-numbers sum (size n), or exactly zero, leaving a CLT fluctuation (size
  sqrt(n)). The engine reads this analysis (`rules.Assumptions.init_coherent` defaults to it, filled in
  by `solve.resolve_assumptions` as output tensors): the CLT case unless weight reuse makes a contraction coherent, as
  when a tied head acts on a stream that contains its own columns, or shared query/key projections
  give E[q k] = E[a a'] != 0 (``contract(a, a)`` is read as coherent whatever this says).
* `transpose_history`: for matrices with two growing sides, whether a product W x sees an input that
  passed through W^T (TP's Z-dot term): a coherent part of the init action. (Same order as the
  Gaussian part for a matrix whose sides grow alike, so no exponent changes.)
* `update_structures`: the structure of each matrix's update in the Tensor Programs limit (fixed
  batch x positions): SGD and Muon give finite-rank updates built from the uses' own inputs, Adam an
  entrywise function of them; all act coherently ("aligned") on the use's current input, because
  that input is correlated with its own past inputs. Compared with the optimizer's configured
  structure: a "flat" update of uncapped rank (e.g. Muon's) assumes rank ~ n (batch x positions >~ n),
  which the TP limit is not in.
* `first_steps`: exact-zero dataflow over steps: from which step each tensor changes and each
  parameter updates (e.g. a zero-init readout leaves the hidden layers' first update exactly zero).
* `built_parts` / `derive_propagation`: for every contraction (a linear use with fan_in > fan_out), the SIZE of the part
  of its input's change that was built through its own weight's transpose (the Z-dot term of a product W x), which
  gets the coherent gain while the rest gets the CLT gain (`rules.propagation_gain`, claims.PROPAGATION_SPLIT). It
  replaces the `delta_propagation` choice.

The numerical limit (`tensor_engine.tp`) uses the same parity algebra and checks these predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from collections.abc import Mapping
from fractions import Fraction

from .assumptions import INDEPENDENT_WEIGHTS, PER_AXIS_SHARES, BroadcastMean, Propagation, Stated, Structure
from .exponents import ONE, Mono, mono_max
from .bitmask import Registry
from .graph import Graph, Param, Tensor, along_scale

# ----- parity algebra (absent = even, -1 odd, 0 mixed) ------------------------------------------

OWN = "~"
_SOURCES = Registry(mark=lambda name: name.endswith(OWN))      # marked: the own-values keys (`without_own`)


class Parity(Mapping):
    """An immutable parity: source -> -1 (odd) or 0 (mixed), even where absent, held as two bit masks over the source
    names (`bitmask.Registry`). A deep network's tensors carry O(depth) sources each, so the algebra below is word
    arithmetic rather than a walk over them. Built from any such mapping by `of`; equal to any mapping of the same entries
    (safe for hashing: a dict is unhashable); pickled by its entries."""
    __slots__ = ("odd", "mixed")

    def __init__(self, odd: int = 0, mixed: int = 0):
        self.odd, self.mixed = odd, mixed

    @staticmethod
    def of(p: Mapping) -> "Parity":
        if isinstance(p, Parity):
            return p
        if any(not isinstance(s, str) or isinstance(v, bool) or v not in (-1, 0) for s, v in p.items()):
            raise ValueError(f"a parity maps source names to -1 (odd) or 0 (mixed), got {dict(p)}")
        return Parity(_SOURCES.mask(s for s, v in p.items() if v == -1), _SOURCES.mask(s for s, v in p.items() if v == 0))

    def __getitem__(self, s: str) -> int:
        if _SOURCES.has(self.odd, s):
            return -1
        if _SOURCES.has(self.mixed, s):
            return 0
        raise KeyError(s)

    def __iter__(self):
        return iter(_SOURCES.members(self.odd | self.mixed))

    def __len__(self) -> int:
        return (self.odd | self.mixed).bit_count()

    def __eq__(self, other) -> bool:
        if isinstance(other, Parity):
            return self.odd == other.odd and self.mixed == other.mixed
        return dict(self) == dict(other) if isinstance(other, Mapping) else NotImplemented

    def __hash__(self) -> int:
        return hash((self.odd, self.mixed))

    def __reduce__(self):
        return Parity.of, (dict(self),)

    def __repr__(self) -> str:
        return repr(dict(self))

    def without(self, mask: int) -> "Parity":
        """The parity with the sources of ``mask`` dropped."""
        return Parity(self.odd & ~mask, self.mixed & ~mask)


def par_mul(p: Mapping, q: Mapping) -> Parity:
    """Parity of a product (0 absorbs)."""
    p, q = Parity.of(p), Parity.of(q)
    mixed = p.mixed | q.mixed
    return Parity((p.odd ^ q.odd) & ~mixed, mixed)


def par_merge(p: Mapping, q: Mapping) -> Parity:
    """Parity of a sum: the common parity per source, else mixed."""
    p, q = Parity.of(p), Parity.of(q)
    mixed = p.mixed | q.mixed | (p.odd ^ q.odd)
    return Parity(p.odd & q.odd & ~mixed, mixed)


def par_generic(*ps: Mapping) -> Parity:
    """Parity of a general nonlinear function of the arguments: even only where all are even."""
    mixed = 0
    for p in map(Parity.of, ps):
        mixed |= p.odd | p.mixed
    return Parity(0, mixed)


def par_even(p: Mapping) -> Parity:
    """Parity of f'(x) for an odd function f: odd sources become even, mixed stay mixed."""
    return Parity(0, Parity.of(p).mixed)


def _odd_mask(p: Mapping, q: Mapping) -> int:
    p, q = Parity.of(p), Parity.of(q)
    return (p.odd ^ q.odd) & ~(p.mixed | q.mixed)


def odd_product(p: Mapping, q: Mapping) -> bool:
    """Whether a * b is odd under some source, so that E[a b] = 0 exactly."""
    return bool(_odd_mask(p, q))


def odd_sources(p: Mapping, q: Mapping) -> list[str]:
    return sorted(_SOURCES.members(_odd_mask(p, q)))


def shared_sources(p: Mapping, q: Mapping) -> list[str]:
    """Sources both depend on (non-even in both): what can make E[a b] nonzero."""
    p, q = Parity.of(p), Parity.of(q)
    return sorted(_SOURCES.members((p.odd | p.mixed) & (q.odd | q.mixed)))


def source_mask(names) -> int:
    """The bits of these source names (`Parity.without`)."""
    return _SOURCES.mask(names)


def grows(dims) -> bool:
    return any(d.size.get("width") > 0 for d in dims)


def kind_of(p: Param) -> str:
    """"nn": both sides grow (a Gaussian matrix); "nf" / "fn": one side grows (initial vectors); "ff";
    "vector": a gain / bias."""
    if not p.is_matrix:
        return "vector"
    return ("n" if grows(p.out_dims) else "f") + ("n" if grows(p.in_dims) else "f")


# ----- init parities and coherence --------------------------------------------------------------

@dataclass
class Contraction:
    """A sum over a growing dim at init: a linear use summing over its growing side, or a contract."""
    op: str                  # output tensor name
    kind: str                # the op kind ("linear", "contract")
    coherent: bool           # E[...] can be nonzero (LLN); False: exactly zero (CLT fluctuation)
    engine: bool             # what the engine's forward rule assumes by default: since round 2 the derived value
                             # (Assumptions.init_coherent defaults to this analysis), or contract(a, a)
    reason: str
    self_contraction: bool = False   # contract(a, a): the engine reads its diagonal whatever init_coherent says

    def __str__(self) -> str:
        tag = "coherent (LLN)" if self.coherent else "independent (CLT)"
        eng = "coherent" if self.engine else "independent"
        flag = "" if self.coherent == self.engine else "   <-- engine assumes " + eng
        return f"{self.op:14s} {self.kind:8s} {tag:18s} {self.reason}{flag}"


@dataclass
class InitProvenance:
    parity: dict[str, Parity] = field(default_factory=dict)          # tensor -> parity at init
    transposes: dict[str, set] = field(default_factory=dict)         # tensor -> W^T products it depends on
    contractions: list[Contraction] = field(default_factory=list)
    zdot: list[str] = field(default_factory=list)                    # W x products with a W^T input (TP's Z-dot)


@dataclass
class Sweep:
    """The state of `init_provenance` a primitive's `init_parity` reads and extends: the result so far, the parities
    of the vectors fed to each weight (by (parameter, transposed use)), and the current op's transpose history (the
    W^T products its inputs depend on; a rule adds its own use)."""
    out: InitProvenance
    fed: dict[tuple, Parity] = field(default_factory=dict)
    hist: set = field(default_factory=set)


def init_provenance(graph: Graph) -> InitProvenance:
    """Parities of every tensor at init, and the coherence of every growing contraction (each op's rule:
    `Primitive.init_parity`). A graph's representative block stands for L blocks with independent parameters,
    which only adds more independent sources: the analysis of one block holds for each."""
    from .primitives import of
    out = InitProvenance()
    par, trans = out.parity, out.transposes
    sweep = Sweep(out)
    for t in graph.tensors.values():
        if t.producer is None:
            par[t.name], trans[t.name] = Parity(), set()
    for op in graph.ops:
        xs = [par[t.name] for t in op.inputs]
        sweep.hist = set().union(*(trans[t.name] for t in op.inputs)) if op.inputs else set()
        par[op.output.name] = Parity.of(of(op).init_parity(op, xs, sweep))
        trans[op.output.name] = sweep.hist
    return out


def source(name: str) -> Parity:
    """Parity of a random init object: odd under flipping it (key ``name``: the exact symmetry, which propagates
    through everything computed from it) and under flipping its own values only (key ``name~``). In the
    infinite-width limit the Gaussian part Z-hat^{Wx} of a product with a two-sided growing W is a leaf of W's
    Gaussian family, whose joint law depends on its inputs only through deterministic Gram entries E[x x'] (not on
    x's coordinates; Z-hat^{Wx} need not be independent of x: for x = phi(Z-hat^{Wh}), Cov(Z-hat^{Wx}, Z-hat^{Wh}) =
    E[h x]). So the own-values flip of a source K != W fixes every W-leaf, and that of W negates all of them; both
    preserve the joint law, and the own-values flip does not pass through such products (`init_provenance`). Both
    keys are symmetries of the limit; a moment odd under either is exactly zero there."""
    return Parity(_SOURCES.mask((name, name + OWN)))


def without_own(p: Mapping) -> Parity:
    """The parity with its own-values keys dropped (what a Gaussian product W x keeps of x)."""
    return Parity.of(p).without(_SOURCES.marked)


def zdot_parity(fed: Mapping, x: Mapping, fed_leaf: Mapping) -> Parity:
    """Parity of a Z-dot term of W x (x passed through W^T): sum_f f E[dZ^x / dZ-hat^{W^T f}], a fed vector f times a
    coefficient that flips with x and with the Gaussian Z-hat^{W^T f} (parity ``fed_leaf``). Under an exact flip this is
    x's parity times W's (as the Gaussian part); under an own-values flip it is f's times x's, which the fed vector's
    parity alone would miss."""
    return par_mul(par_mul(fed, x), fed_leaf)


def init_coherence(graph: Graph) -> list[Contraction]:
    return init_provenance(graph).contractions


def coherence_disagreements(graph: Graph, init_coherent: tuple[Tensor, ...] | None = None) -> list[Contraction]:
    """Growing contractions whose derived init coherence differs from the engine's tensor override."""
    from .assumptions import Assumptions
    from .rules import init_coherent as selected_coherence

    assumptions = Assumptions(init_coherent=init_coherent)
    out = []
    for c in init_coherence(graph):
        op = graph.tensors[c.op].producer
        engine = c.engine if init_coherent is None else selected_coherence(op, assumptions) or c.self_contraction
        if c.coherent != engine:
            out.append(replace(c, engine=engine))
    return out


# ----- update structure ---------------------------------------------------------------------------

@dataclass
class UpdateStructure:
    param: str
    kind: str                # nn / nf / fn / ff / vector
    derived: str             # structure in the TP limit (fixed batch x positions)
    configured: str          # optimizer.structure_for(param, geometry)
    uses: list[str]          # its uses (output tensors) and how each is coherent
    note: str = ""

    @property
    def agrees(self) -> bool:
        """Same structure, or one with the same gains: sign = aligned at fixed P_eff; flat = aligned when a
        side is fixed (the rank is capped by it)."""
        if self.configured == self.derived:
            return True
        if self.configured == Structure.SIGN and self.derived == Structure.ALIGNED:
            return True
        return self.configured == Structure.FLAT and self.derived == Structure.ALIGNED and self.kind != "nn"

    def __str__(self) -> str:
        mark = "" if self.agrees else "   <-- differs"
        return f"{self.param:12s} {self.kind:6s} TP: {self.derived:8s} configured: {self.configured:8s}{mark}  {self.note}"


def update_structures(graph: Graph, optimizer, first: dict | None = None) -> list[UpdateStructure]:
    """Each matrix's update structure in the TP limit vs the optimizer's configured one.

    A use's update factors are its own inputs (out-side: its output gradients). Its current input is
    correlated with its past inputs (the same tensor at earlier steps: same parities), so Delta W acts
    coherently on it from the first step at which that use's gradient is nonzero, whatever the
    optimizer's entrywise or orthogonalising map: aligned. Uses whose inputs are independent of each
    other (odd product at init) only get coherence from their own factors."""
    from .param_geometry import param_geometry
    from .primitives import of
    prov = init_provenance(graph)
    first = first or first_steps(graph)
    geometry = param_geometry(graph)
    out = []
    for name, p in graph.params.items():
        if not p.is_matrix or not p.trainable:      # a frozen matrix has no update
            continue
        uses = [op for op in graph.ops if op.param is p]
        notes = []
        for op in uses:
            x = prov.parity[op.inputs[0].name]
            others = [o for o in uses if o is not op and of(o).param_transposed(o) == of(op).param_transposed(op)]
            cross = [o.output.name for o in others if odd_product(prov.parity[o.inputs[0].name], x)]
            step = first["grad"].get(op.output.name)
            note = f"{op.output.name}: own inputs" + (f" from step {step}" if step and step > 1 else "")
            if cross:
                note += f"; independent of {', '.join(cross)}'s inputs"
            notes.append(note)
        configured = optimizer.structure_for(p, geometry[name])
        msg = "; ".join(notes)
        if configured == Structure.FLAT and optimizer.rank_for(p, geometry[name]) is None and kind_of(p) == "nn":
            msg = "rank B*P, not min(n_in, n_out); " + msg
        out.append(UpdateStructure(name, kind_of(p), Structure.ALIGNED, configured, [o.output.name for o in uses], msg))
    return out


# ----- exact-zero dataflow over steps -------------------------------------------------------------

def first_steps(graph: Graph, steps: int = 4, orders=None) -> dict[str, dict[str, int]]:
    """Return first nonzero steps and, when supplied, first steady-order steps up to ``steps``."""
    from .onset import onset
    on = onset(graph, strict=False)

    def within(d):
        return {k: v for k, v in d.items() if v is not None and v <= steps}
    out = {"delta": within(on.change), "grad": within(on.grad), "update": within(on.update)}
    if orders is not None:
        for key, quantity in (("delta", "delta"), ("grad", "tensor_grad"), ("update", "update")):
            out[key + "_order"] = within({name: orders.first(quantity, name) for name in orders.steady[quantity]})
    return out


# ----- training-time coherence (activation_alignment; the propagation reading is `built_parts`) -------

@dataclass
class ChangeCoherence:
    """How a growing contraction acts on *changes* during training, derived vs the engine's assumption."""
    op: str
    assumption: str          # Assumptions field it corresponds to
    derived: str
    configured: str
    reason: str

    def __str__(self) -> str:
        mark = "" if self.derived == self.configured else "   <-- differs"
        return f"{self.op:14s} {self.assumption:22s} TP: {self.derived:11s} configured: {self.configured:11s}{mark}  {self.reason}"


def _trainable_upstream(graph: Graph) -> dict[str, bool]:
    """Whether each tensor depends on a trained parameter (so its change carries backpropagated signals)."""
    dep = {t.name: False for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        trained = op.param is not None and op.param.trainable
        dep[op.output.name] = trained or any(dep[t.name] for t in op.inputs)
    return dep


def change_coherence(graph: Graph, assumptions=None) -> list[ChangeCoherence]:
    """In training, a change dx reaching a fixed init weight W (or an operand b of a contraction) was
    produced by updates upstream, whose gradients passed through W^T (or contain b: dq = sum_k dS_qk k_k).
    So E[w dx] (E[dq b]) is generically nonzero: coherent, the "spectral" / "aligned" assumptions; it is
    "independent" (CLT) only if nothing upstream is trained. Matrices whose two sides grow alike act on a
    change with the same gain either way (Z-hat and Z-dot are both O(1)), so only contractions over a
    growing side are listed (`Primitive.change_coherence`)."""
    from .primitives import of
    from .rules import Assumptions
    a = assumptions or Assumptions()
    trained = _trainable_upstream(graph)
    out = []
    for op in graph.ops:
        c = of(op).change_coherence(op, trained, a)
        if c is not None:
            out.append(c)
    return out


# ----- the regimes backward readings rest on, given to the parameters whose gradients pass them --------------------

def backward_regimes(graph: Graph, assumptions, scales: dict) -> dict[str, tuple[Stated, ...]]:
    """The regimes each trained parameter's gradient rests on: an op's backward regimes (`claims.core.regimes_read`)
    whose input gradient the loss's gradient reaches, given to the trained parameters upstream of that input along the
    gradient's flow (stop_gradient and frozen parameters cut it; a repeated block is upstream of its own stream). A
    parameter's own gradient reading (`rules.param_activation`) must read only regimes its op's `Primitive.stated`
    gives the parameter (raises otherwise)."""
    from . import primitives, rules
    from .claims.core import ALL_INPUTS, claim_terms_used, claims_used, regimes_read
    from .roles import blocks
    flows = {}       # op -> (input, the regimes its gradient rests on) for each input the gradient reaches
    for op in graph.ops:                # at unit tensor scales: the regimes read and the flow do not depend on them
        p = scales[op.param.name] if op.param is not None else None
        with claims_used(), claim_terms_used(), regimes_read(len(op.inputs)) as regimes:   # out of any enclosing log
            grads = rules.backward(op, [ONE] * len(op.inputs), ONE, p, ONE if op.has_factor else None, assumptions)
        flows[op] = [(t.name, tuple(dict.fromkeys(r for index, r in regimes if index in (i, ALL_INPUTS))))
                     for i, (t, grad) in enumerate(zip(op.inputs, grads)) if grad is not None]
        if op.param is not None and op.param.trainable:
            with claims_used(), claim_terms_used(), regimes_read(1) as regimes:      # one gradient: the parameter's
                rules.param_activation(op, [ONE] * len(op.inputs), assumptions)
            stated = primitives.of(op).stated(op, assumptions)
            unstated = [r.name for _, r in regimes if r not in stated]
            if unstated:
                raise RuntimeError(f"{op.param.name}'s gradient reading at {op.output.name} rests on {unstated}, "
                                   f"which its {op.kind}'s stated lacks")
    repeated = blocks(graph).values()
    live, todo = set(), [t.name for t in graph.loss_inputs]
    while todo:                         # back from the loss along the flow; a block's output feeds its stream
        name = todo.pop()
        if name not in live:
            live.add(name)
            producer = graph.tensors[name].producer
            todo += ([t for t, _ in flows[producer]] if producer is not None else []) + [
                block.output.name for block in repeated if block.stream.name == name]
    entering: dict[str, frozenset[str]] = {}
    while True:                         # a block's parameters enter at its stream, to a fixed point
        upstream = {t.name: entering.get(t.name, frozenset()) for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            own = {op.param.name} if op.param is not None and op.param.trainable else set()
            upstream[op.output.name] = frozenset(own).union(entering.get(op.output.name, ()),
                                                            *(upstream[t] for t, _ in flows[op]))
        reached = {block.stream.name: upstream[block.output.name] for block in repeated}
        if reached == entering:
            break
        entering = reached
    out: dict[str, tuple[Stated, ...]] = {}
    for op in (op for op in graph.ops if op.output.name in live):
        for t, regimes in flows[op]:
            for name in sorted(upstream[t]) if regimes else ():
                out[name] = tuple(dict.fromkeys(out.get(name, ()) + regimes))
    return out


# ----- the built part of a change: how a fixed init weight acts on it (`Assumptions.propagation`) -------------------

@dataclass
class BuiltPart:
    """The part of one contraction's input change that was built through the weight's transpose."""
    use: str                 # the use (its output tensor's name)
    param: str
    input: str
    change: Mono | None      # the input's change per step (None: it does not change)
    built: Mono | None       # the exponent of its built part (None: no part is built through this weight)
    settled: bool = True     # the evaluations it was read off reached their fixed points

    @property
    def share(self) -> Mono | None:
        """The built part relative to the change: 0 (all of it, the operator-norm bound), negative (a vanishing part),
        None (no built part, or no change)."""
        if self.change is None or self.built is None:
            return None
        return (self.built - self.change).min(ONE)

    def __str__(self) -> str:
        share = "none" if self.share is None else str(self.share)
        return f"{self.use:14s} {self.param:12s} input {self.input:12s} change {self.change}  built share {share}"


def contractions(graph: Graph) -> list:
    """The linear uses whose weight has more fan-in than fan-out on some axis (readouts, tied heads, a shared K / V
    projection into fixed kv heads, LoRA's A, routers). Only they can act faster on a coherent (W^T-built) change than on
    an independent one: the coherent gain fan_in - fan_out/2 exceeds the CLT gain fan_in/2 exactly where fan_in >
    fan_out."""
    from .primitives import of
    from .primitives.linear import read_fans
    out = []
    for op in graph.ops:
        if op.param is not None and op.param.is_matrix and of(op).applies_matrix:
            fan_in, fan_out = read_fans(op)
            if not fan_in.le(fan_out):
                out.append(op)
    return out


def _size(channels: dict) -> Mono | None:
    return mono_max(v for v in channels.values() if v is not None)


def built_parts(d, structural: bool = False) -> list[BuiltPart]:
    """The built part of every contraction's input change, for the parameterization of a `solve.Derivation` ``d``.

    A change of the input x of a use u of weight W is the sum of the changes the upstream updates cause. An update of a
    parameter V is built from the gradient at V's output; the part of that gradient that came through u (u's own
    backward, the INIT matrix W0^T applied to the gradient of u's output, then carried back to V's output: the grown
    part of W is built from data and does not involve W0) depends on W0, so the change it causes does too (the Z-dot
    term of W x, claims.NETSOR_YANG_ZDOT; the rest of the gradient came by other paths and does not). Optimizers that
    act on a gradient by its direction (Adam, sign, Muon) and SGD alike respond to a part of a gradient in proportion
    to its relative size, so the size of V's update that is built through u is V's update scaled by s_V = (u's part of
    the gradient at V's output) - (the whole gradient there) (<= 0). The built part of x's change is the change of x
    with every update scaled by its s_V (a source with no u-part dropped): the same change rules, re-evaluated, so
    every primitive propagates it by its own delta rule (no primitive needs to know about it).

    Uses of the same weight in the same orientation all send W^T-built gradients (every one of them builds a change
    W acts on coherently), and a use in the opposite orientation builds one by its forward pass
    (`_built_through_opposite_uses`). On its way to x the built part meets every other weight's init part as a change
    independent of that weight (`_built_reading`, `INDEPENDENT_WEIGHTS`): with the CLT gain, not the coherent gain of
    that weight's own built share. A tensor with no growing (width) dim carries none of it (`fixed_size`: its entries
    are sums over the growing dims, deterministic in the Tensor Programs limit, where Z-dot sums coordinatewise
    functions of W^T y): its change, and the changes it causes downstream (a mixing of streams, a gate times a
    vector), carry other vectors' coordinates. One approximation, in the direction of the operator-norm reading: a built
    part that passes an inner product into a growing tensor or another weight's init part keeps its size here, though
    its dependence on W^T y through it vanishes in that limit too (another weight's product is a leaf of that weight's
    Gaussian family).

    ``structural``: only the built parts whose O(1) constant the structure fixes. Kept: a source whose whole gradient
    comes through the weight (`_only_through`), which W0 meets in a Gram form W0 J J^T W0^T g (J: V's output to x),
    coherent at a constant the network fixes. Dropped: a source whose gradient also comes by other paths (its built
    share's constant is a ratio of gradient parts) and the forward part W0 J W0^T z (a Gram form only for a positive J):
    exponents carry neither."""
    from . import rules, solve
    from .primitives import of
    graph, a, scales, factors = d.graph, d.assumptions, d.scales, d.evaluated_factors
    uses = contractions(graph)
    if not uses:
        return []
    fixed = d.fixed if isinstance(d, _Along) else fixed_size(graph)
    ctx, fwd, change, _ = solve._sweep(graph, scales, a, factors)
    acts = solve._activations(a, fwd, change)
    grad, _ = solve._backward(graph, acts, scales, ctx)
    settled = ctx.settled
    parts = []
    for use in uses:
        only = _only_through(graph, use) if structural else None
        x = use.inputs[0]
        whole = _size(change[x])
        if whole is None:
            parts.append(BuiltPart(use.output.name, use.param.name, x.name, None, None))
            continue
        seeds = {}
        for v in graph.ops:
            if v.param is use.param and of(v).param_transposed(v) == of(use).param_transposed(use) \
                    and grad[v.output] is not None:
                factor = ctx.factor(v) if v.has_factor else None
                init_part = replace(scales[v.param.name], grown=None)       # W0^T g: the grown part does not involve W0
                (gx, *_) = rules.backward(v, [acts[t] for t in v.inputs], grad[v.output], init_part, factor, a)
                if gx is not None:
                    seeds.setdefault(v.inputs[0], []).append(gx)
        ctx.settled = True
        through, _ = solve._backward(graph, acts, scales, ctx, seeds)
        scaled = {}
        for name, s in scales.items():
            sources = [o for o in graph.ops if o.param is graph.params[name]]
            built = mono_max((through[o.output] - grad[o.output]).min(ONE) for o in sources
                             if through[o.output] is not None and grad[o.output] is not None)
            if only is not None and any(o.output.name not in only for o in sources):
                built = None
            scaled[name] = s if s.mu is None else replace(s, mu=None if built is None else s.mu + built)
        built_ctx, _, built_change, _ = solve._sweep(graph, scaled, _built_reading(graph, a, use), factors,
                                                     cut=fixed)
        built = _size(built_change[x])
        forward, forward_settled = ((None, True) if structural
                                    else _built_through_opposite_uses(d, use, ctx, fwd, change, fixed))
        parts.append(BuiltPart(use.output.name, use.param.name, x.name, whole,
                               mono_max(v for v in (built, forward) if v is not None),
                               settled and ctx.settled and built_ctx.settled and forward_settled))
    return parts


def _built_through_opposite_uses(d, use, ctx, fwd, change, fixed) -> tuple[Mono | None, bool]:
    """The size of the change of ``use``'s input built by the forward pass through the weight's OTHER orientation, and
    whether that evaluation settled.

    A use v of the same weight in the opposite orientation (W^T z where ``use`` applies W) rotates every change of its
    input by the transposed matrix, and what it outputs then meets W in ``use``: W W^T z is the coherent sum, however the
    change z was made. So the random part of v acting on the whole change of its input is a built source (injected at v's
    output, with every update off), and the size it reaches ``use``'s input with is the forward built part. (The
    backward pass through such a v applies W, the same family as ``use``'s: it is no built source.)"""
    from . import solve
    from .primitives import of
    graph, a, scales, factors = d.graph, d.assumptions, d.scales, d.evaluated_factors
    injected = {}
    for v in graph.ops:
        if v.param is not use.param or of(v).param_transposed(v) == of(use).param_transposed(use):
            continue
        if all(m is None for m in change[v.inputs[0]].values()):
            continue
        random = replace(scales[v.param.name], mu=None, grown=None)
        local = solve._EvalContext(graph, a, factors)
        terms = solve._delta_terms(v, [fwd[t] for t in v.inputs], change, random, random, local)
        size = _size({c: m for c, ms in terms.items() for m in [mono_max(ms) if ms else None]})
        if size is not None:
            injected[v.output] = size
    if not injected:
        return None, True
    off = {name: replace(s, mu=None, grown=None) for name, s in scales.items()}
    swept, _, via_forward, _ = solve._sweep(graph, off, _built_reading(graph, a, use), factors, injected, cut=fixed)
    return _size(via_forward[use.inputs[0]]), swept.settled


def fixed_size(graph: Graph) -> frozenset[str]:
    """The computed tensors with no growing dim (`grows`), which carry no built part of a change (`built_parts`)."""
    return frozenset(t.name for t in graph.tensors.values() if t.producer is not None and not grows(t.dims))


def _only_through(graph: Graph, use) -> frozenset[str]:
    """The tensors whose every path to a loss input passes the input of a use of ``use``'s weight in its orientation:
    their whole gradient came through that weight's transpose (`built_parts`' structural reading)."""
    from .primitives import of
    side = of(use).param_transposed(use)
    cut = {v.output.name for v in graph.ops if v.param is use.param and of(v).param_transposed(v) == side}
    escapes = {t.name for t in graph.loss_inputs}
    for op in reversed(graph.ops):
        if op.output.name in escapes:
            escapes.update(t.name for i, t in enumerate(op.inputs) if i or op.output.name not in cut)
    return frozenset(graph.tensors) - escapes


def _built_reading(graph: Graph, a, use):
    """The assumptions a change built through ``use``'s weight transpose is propagated under (`built_parts`): every use
    of another weight meets it as independent of that weight (no share, `INDEPENDENT_WEIGHTS`); the weight's own uses
    keep the derivation's shares. (What passes such a use is in the use's output space, which reaches x again, if at
    all, through other weights or fixed-size tensors: no read of it is needed for x's built part, and the derivation's
    keeps the built change at most the whole one.)"""
    from . import rules
    own = tuple((v.output.name, rules.built_share(a, v)) for v in graph.ops if v.param is use.param)
    return replace(a, propagation=Propagation(own, default=None))


def derive_propagation(d, per_axis: frozenset[str] = frozenset(), structural: bool = False) -> Propagation:
    """The `Propagation` a derivation implies: the built share of every contraction's input change (`built_parts`, with
    ``structural``), the whole change built (0) for every use not listed. A share whose evaluation does not settle
    inside the cone (a fixed point that jumps, `solve._sweep`), or a use in ``per_axis`` (its share iteration has no
    joint fixed point, `solve._derived_propagation`), is read on each axis alone (`Graph.along`), where it is exact:
    their product is kept, stated (`PER_AXIS_SHARES`) and noted in ``d.joint_optimality_unchecked`` (if an axis does
    not settle either: the whole change built, or nothing built in the ``structural`` reading, each the bound on its
    side)."""
    parts = built_parts(d, structural)
    if parts:
        d.stated = tuple(dict.fromkeys(d.stated + (INDEPENDENT_WEIGHTS,)))
    shares = {p.use: p.share for p in parts if p.change is not None}
    unsettled = [p.use for p in parts if p.change is not None and (not p.settled or p.use in per_axis)]
    if unsettled:
        d.stated = tuple(dict.fromkeys(d.stated + (PER_AXIS_SHARES,)))
        axes = sorted({a for s in d.scales.values() for m in (s.sigma, s.mu, s.grown) if m is not None for a in m.axes})
        along = {axis: {p.use: p for p in built_parts(_along(d, axis), structural)} for axis in axes}
        for use in unsettled:
            on_axis = {axis: along[axis].get(use) for axis in axes}
            exact = all(q is None or q.settled and q.share is not None for q in on_axis.values())
            shares[use] = Mono.from_dict({axis: 0 if q is None else q.share.get("t")
                                          for axis, q in on_axis.items()}) if exact else None if structural else ONE
            why = ("its share iteration has no joint fixed point" if use in per_axis
                   else "its evaluation does not settle inside the cone")
            note = f"built share of {use}: {why}; the per-axis share {shares[use]} is kept, joint optimality is not checked"
            if note not in d.joint_optimality_unchecked:
                d.joint_optimality_unchecked.append(note)
    return Propagation(tuple((use, share) for use, share in shares.items() if share != ONE))


@dataclass(frozen=True)
class _Along:
    """A derivation's evaluated parameterization along one axis (`Graph.along`): what `built_parts` reads."""
    graph: Graph
    assumptions: object
    scales: dict
    evaluated_factors: dict
    fixed: frozenset          # the original graph's `fixed_size` tensors (along one axis, a width dim may not grow)


def _along(d, axis: str) -> _Along:
    from . import solve
    from .rules import ParamScales
    rates = {axis: Fraction(1)}
    graph = d.graph.along(rates)
    scales = {name: ParamScales(*(None if m is None else along_scale(m, rates) for m in (s.sigma, s.mu, s.grown)))
              for name, s in d.scales.items()}
    return _Along(graph, solve._along_assumptions(d.assumptions, rates, d.graph, graph), scales,
                  {name: along_scale(m, rates) for name, m in d.evaluated_factors.items()}, fixed_size(d.graph))


def damp_propagation(old: Propagation, new: Propagation, weight) -> Propagation:
    """``old`` moved the fraction ``weight`` of the way to ``new``, per use (exponents are averaged exactly; a use with no
    built part on either side takes ``new``)."""
    uses = [u for u, _ in old.shares] + [u for u, _ in new.shares if u not in dict(old.shares)]
    shares = []
    for use in uses:
        a, b = old.share(use), new.share(use)
        value = b if a is None or b is None else a + (b - a) * weight
        if value != ONE:
            shares.append((use, value))
    return Propagation(tuple(shares))


def extrapolate_propagation(trail: list[Propagation]) -> Propagation | None:
    """Aitken's extrapolation of three successive damped iterates to their limit, per use and per axis: exact when the
    shares move along one linear piece of the (piecewise linear) map, where the damped sequence is geometric. A use whose
    share is None in any of the three, or does not move, keeps its latest value. None if nothing moves."""
    a, b, c = trail[-3:]
    uses = sorted({u for p in (a, b, c) for u, _ in p.shares})
    shares = []
    for use in uses:
        x0, x1, x2 = a.share(use), b.share(use), c.share(use)
        if x0 is None or x1 is None or x2 is None:
            shares.append((use, x2))
            continue
        d1, d2 = x1 - x0, x2 - x1
        limit = {}
        for axis in x2.axes | d1.axes | d2.axes:
            e1, e2 = d1.get(axis), d2.get(axis)
            limit[axis] = x2.get(axis) if e1 == e2 else x2.get(axis) - e2 * e2 / (e2 - e1)
        shares.append((use, Mono.from_dict(limit).min(ONE)))
    out = Propagation(tuple((u, m) for u, m in shares if m != c.default), c.default)
    return None if out == c else out


# ----- sums over copies: is there a common part? (`Assumptions.copy_common`) ---------------------------------------------

def copy_common(graph: Graph) -> list[str]:
    """The output names of the sums over repeated copies in a backward pass (`Primitive.copy_axes`, e.g. ``expand``) whose
    copies' gradients have a COMMON part, which adds coherently (claims.BROADCAST_BACKWARD_SUM: K^2 m^2 + K s^2).

    A copy's gradient is its consumers' backward: the downstream gradient times operands that differ per copy (independent
    random weights: queries per head, a block of an output projection per head). At init each copy's gradient is odd in those
    independent factors, so the copies' mean is exactly zero up to the smooth dependence of the downstream gradient on the
    copy's own forward value (a Stein term, smaller by r^-1/2 for a sum over r copies): the sum is a CLT one (measured: the
    mean fraction of the shared K / V gradient over r copies is r^-1/2 at init, experiments/copy_gradient.py; the Tensor
    Programs limit's step-0 gradient is r^-1/2 against r^0 after one step). Training builds a common part: a trainable
    weight W on the copies' paths (an ancestor-or-self of a downstream op) that is not upstream of the shared value is
    updated by a gradient built from the copies' values, so the downstream gradient u acquires a part that is a function of
    the copies' own forward values (Delta W_out^T g ~ z |g|^2), and the Stein term E[W_c^T u] = E[u'] v is no longer
    suppressed: the same sign in every copy. With no trainable weight on or after the copies' consumers (all frozen) nothing
    of the kind is built and the sum stays a CLT one. Structure only: the part's SIZE relative to the copies' gradient is a
    constant of the update (0.7 for V after two Adam steps at lr 0.1, growing for K, against r^-1/2 at init), its exponent is
    that of the gradient."""
    from .primitives import of
    producers = {op.output: op for op in graph.ops}

    def upstream(op) -> set:
        seen, todo = set(), [op]
        while todo:
            o = todo.pop()
            if id(o) in seen:
                continue
            seen.add(id(o))
            todo.extend(producers[t] for t in o.inputs if t in producers)
        return seen

    out = []
    for op in graph.ops:
        if not of(op).copy_axes(op, repeated=True):
            continue
        shared = upstream(op)
        reach, down = {op.output}, []
        for o in graph.ops[graph.ops.index(op) + 1:]:
            if any(t in reach for t in o.inputs):
                reach.add(o.output)
                down.append(o)
        trainable = [v for v in graph.ops if v.param is not None and v.param.trainable and id(v) not in shared]
        feeds = [upstream(d) for d in down]
        if any(id(v) in ups for v in trainable for ups in feeds):
            out.append(op.output.name)
    return out


def broadcast_parameter_means(graph: Graph):
    """Return each broadcast-parameter use's structural zero or stated Theta(1) loss/data mean."""
    from .onset import invariances            # cycle: onset imports solve, which imports provenance

    null = invariances(graph)[2]
    out = []
    for op in graph.ops:
        p = op.param
        if p is None or p.is_matrix:
            continue
        if op.output.name in null:
            mean = BroadcastMean(None)
        elif not op.has_copies:
            mean = BroadcastMean(Mono(), training_only=True)
        else:
            axes = sorted(d.name for d in op.output.dims if d not in p.out_dims + p.in_dims)
            statistic = (f"training-time mean loss-gradient contribution over {', '.join(axes) or 'broadcast copies'} "
                         f"at {op.output.name}")
            mean = BroadcastMean(Mono(), statistic, training_only=True)
        out.append((op.output.name, mean))
    return out
