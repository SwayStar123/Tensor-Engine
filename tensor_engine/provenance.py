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
  sqrt(n)). The engine assumes the CLT case except for ``contract(a, a)``. Weight reuse breaks that:
  a tied head acts on a stream that contains its own columns; shared query/key projections give
  E[q k] = E[a a'] != 0.
* `transpose_history`: for matrices with two growing sides, whether a product W x sees an input that
  passed through W^T (TP's Z-dot term): a coherent part of the init action. (Same order as the
  Gaussian part for a matrix whose sides grow alike, so no exponent changes.)
* `update_structures`: the structure of each matrix's update in the Tensor Programs limit (fixed
  batch x positions): SGD and Muon give finite-rank updates built from the uses' own inputs, Adam an
  entrywise function of them; all act coherently ("aligned") on the use's current input, because
  that input is correlated with its own past inputs. Compared with the optimizer's configured
  structure: Muon's "flat" assumes rank ~ n (batch x positions >~ n), which the TP limit is not in.
* `first_steps`: exact-zero dataflow over steps: from which step each tensor changes and each
  parameter updates (e.g. a zero-init readout leaves the hidden layers' first update exactly zero).

The numerical limit (`tensor_engine.tp`) uses the same parity algebra and checks these predictions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .graph import Graph, Op, Param

# ----- parity algebra (absent = even, -1 odd, 0 mixed) ------------------------------------------


def par_mul(p: dict, q: dict) -> dict:
    """Parity of a product (0 absorbs)."""
    out = {}
    for s in p.keys() | q.keys():
        v = p.get(s, 1) * q.get(s, 1)
        if v != 1:
            out[s] = v
    return out


def par_merge(p: dict, q: dict) -> dict:
    """Parity of a sum: the common parity per source, else mixed."""
    out = {}
    for s in p.keys() | q.keys():
        a, b = p.get(s, 1), q.get(s, 1)
        v = a if a == b else 0
        if v != 1:
            out[s] = v
    return out


def par_generic(*ps: dict) -> dict:
    """Parity of a general nonlinear function of the arguments: even only where all are even."""
    out = {}
    for p in ps:
        for s, v in p.items():
            if v != 1:
                out[s] = 0
    return out


def par_even(p: dict) -> dict:
    """Parity of f'(x) for an odd function f: odd sources become even, mixed stay mixed."""
    return {s: v for s, v in p.items() if v == 0}


def odd_product(p: dict, q: dict) -> bool:
    """Whether a * b is odd under some source, so that E[a b] = 0 exactly."""
    return any(p.get(s, 1) * q.get(s, 1) == -1 for s in p.keys() | q.keys())


def odd_sources(p: dict, q: dict) -> list[str]:
    return sorted(s for s in p.keys() | q.keys() if p.get(s, 1) * q.get(s, 1) == -1)


def shared_sources(p: dict, q: dict) -> list[str]:
    """Sources both depend on (non-even in both): what can make E[a b] nonzero."""
    return sorted(s for s in p.keys() & q.keys())


ODD_ACTS = {"tanh", "identity"}
ZERO_AT_ZERO = {"relu", "tanh", "gelu", "silu", "identity"}


def _grows(dims) -> bool:
    return any(d.size.get("width") > 0 for d in dims)


def kind_of(p: Param) -> str:
    """"nn": both sides grow (a Gaussian matrix); "nf" / "fn": one side grows (initial vectors); "ff";
    "vector": a gain / bias."""
    if not p.is_matrix:
        return "vector"
    return ("n" if _grows(p.out_dims) else "f") + ("n" if _grows(p.in_dims) else "f")


def random_init(op: Op) -> bool:
    """Whether the op's parameter is a random source at init (matrices, unless zero-initialised)."""
    return op.kind == "linear" and op.param is not None and not op.param.zero_init


# ----- init parities and coherence --------------------------------------------------------------

@dataclass
class Contraction:
    """A sum over a growing dim at init: a linear use summing over its growing side, or a contract."""
    op: str                  # output tensor name
    kind: str                # "linear" or "contract"
    coherent: bool           # E[...] can be nonzero (LLN); False: exactly zero (CLT fluctuation)
    engine: bool             # what the engine's forward rule assumes (coherent only for contract(a, a))
    reason: str

    def __str__(self) -> str:
        tag = "coherent (LLN)" if self.coherent else "independent (CLT)"
        eng = "coherent" if self.engine else "independent"
        flag = "" if self.coherent == self.engine else "   <-- engine assumes " + eng
        return f"{self.op:14s} {self.kind:8s} {tag:18s} {self.reason}{flag}"


@dataclass
class InitProvenance:
    parity: dict[str, dict] = field(default_factory=dict)            # tensor -> parity at init
    transposes: dict[str, set] = field(default_factory=dict)         # tensor -> W^T products it depends on
    contractions: list[Contraction] = field(default_factory=list)
    zdot: list[str] = field(default_factory=list)                    # W x products with a W^T input (TP's Z-dot)


def _summed_side(op: Op) -> tuple:
    """The dims a linear use sums over (its input side as used)."""
    p = op.param
    return p.out_dims if op.attrs.get("transpose") else p.in_dims


def init_provenance(graph: Graph) -> InitProvenance:
    """Parities of every tensor at init, and the coherence of every growing contraction. A graph's
    representative block stands for L blocks with independent parameters, which only adds more
    independent sources: the analysis of one block holds for each."""
    out = InitProvenance()
    par, trans = out.parity, out.transposes
    fed: dict[tuple, dict] = {}            # (param, transposed use) -> parity of the vectors it was applied to
    for t in graph.tensors.values():
        if t.producer is None:
            par[t.name], trans[t.name] = {}, set()
    for op in graph.ops:
        xs = [par[t.name] for t in op.inputs]
        hist = set().union(*(trans[t.name] for t in op.inputs)) if op.inputs else set()
        name, k = op.output.name, op.kind
        if k == "linear":
            p, x = op.param, xs[0]
            src = {p.name: -1}
            kind = kind_of(p)
            if p.zero_init:
                y = {}
            elif kind == "nn":
                transpose = bool(op.attrs.get("transpose"))
                y = par_mul(x, src)
                if (p.name, not transpose) in hist:             # x passed through the other side: Z-dot term,
                    out.zdot.append(name)                       # a combination of the vectors fed to it
                    y = par_merge(y, fed[(p.name, not transpose)])
                fed[(p.name, transpose)] = par_merge(fed[(p.name, transpose)], x)                     if (p.name, transpose) in fed else dict(x)
                hist = hist | {(p.name, transpose)}
            elif _grows(_summed_side(op)):                      # a moment of the weight's vectors with x
                coherent = not odd_product(src, x)
                reason = (f"input shares source {p.name}" if coherent else f"input independent of {p.name}")
                out.contractions.append(Contraction(name, "linear", coherent, False, reason))
                y = {}                                          # an LLN limit is deterministic
            else:                                               # columns times fixed-size inputs
                y = par_mul(x, src)
        elif k in ("bias", "reshape", "rope", "scale", "stream", "expand", "concat"):
            y = xs[0] if k != "concat" else _merge_all(xs)
        elif k == "act":
            y = xs[0] if op.attrs["fn"] in ODD_ACTS else par_generic(xs[0])
        elif k == "norm":
            y = xs[0]                                           # x / rms(x) is odd; gains are deterministic
        elif k in ("add", "residual"):
            y = par_merge(xs[0], xs[1])
            if k == "residual" and op.attrs.get("normalized"):
                y = par_merge(y, xs[0])
        elif k == "offset":
            y = par_merge(xs[0], {})
        elif k == "lerp":
            y = par_merge(xs[0], xs[1])
        elif k in ("mul", "attend"):
            y = par_mul(xs[0], xs[1])
        elif k == "gain":
            y = xs[0]
        elif k == "softmax":
            y = par_generic(xs[0])
        elif k == "contract":
            a, b = op.inputs
            if _grows(op.attrs["over"]):
                coherent = not odd_product(xs[0], xs[1])
                if a is b:
                    reason = "an operand with itself"
                elif coherent:
                    shared = shared_sources(xs[0], xs[1])
                    reason = "operands share " + (", ".join(shared) if shared else "no random source (deterministic)")
                else:
                    reason = "odd under " + ", ".join(odd_sources(xs[0], xs[1]))
                out.contractions.append(Contraction(name, "contract", coherent, a is b, reason))
                y = {}
            else:
                y = par_mul(xs[0], xs[1])
        else:
            raise NotImplementedError(k)
        par[name], trans[name] = y, hist
    return out


def _merge_all(ps):
    out = ps[0]
    for p in ps[1:]:
        out = par_merge(out, p)
    return out


def init_coherence(graph: Graph) -> list[Contraction]:
    return init_provenance(graph).contractions


def coherence_disagreements(graph: Graph) -> list[Contraction]:
    """Growing contractions whose derived init coherence differs from the engine's assumption."""
    return [c for c in init_coherence(graph) if c.coherent != c.engine]


# ----- update structure ---------------------------------------------------------------------------

@dataclass
class UpdateStructure:
    param: str
    kind: str                # nn / nf / fn / ff / vector
    derived: str             # structure in the TP limit (fixed batch x positions)
    configured: str          # optimizer.structure_for(param)
    uses: list[str]          # its uses (output tensors) and how each is coherent
    note: str = ""

    @property
    def agrees(self) -> bool:
        """Same structure, or one with the same gains: sign = aligned at fixed P_eff; flat = aligned when a
        side is fixed (the rank is capped by it)."""
        if self.configured == self.derived:
            return True
        if self.configured == "sign" and self.derived == "aligned":
            return True
        return self.configured == "flat" and self.derived == "aligned" and self.kind != "nn"

    def __str__(self) -> str:
        mark = "" if self.agrees else "   <-- differs"
        return f"{self.param:12s} {self.kind:6s} TP: {self.derived:8s} configured: {self.configured:8s}{mark}  {self.note}"


def _direction(optimizer, param: Param) -> str:
    from .calculus import Chain, Elementwise, Identity, Orthogonal, Sphere
    if isinstance(optimizer, Sphere):
        return _direction(optimizer.direction_for(param), param)
    transform = getattr(optimizer, "transform", None)
    if not param.is_matrix and isinstance(optimizer, Chain):
        transform = optimizer.vectors
    if isinstance(transform, Identity):
        return "sgd"
    if isinstance(transform, Elementwise):
        return "adam"
    if isinstance(transform, Orthogonal):
        return "muon"
    return type(transform).__name__.lower()


def update_structures(graph: Graph, optimizer, first: dict | None = None) -> list[UpdateStructure]:
    """Each matrix's update structure in the TP limit vs the optimizer's configured one.

    A use's update factors are its own inputs (out-side: its output gradients). Its current input is
    correlated with its past inputs (the same tensor at earlier steps: same parities), so Delta W acts
    coherently on it from the first step at which that use's gradient is nonzero, whatever the
    optimizer's entrywise or orthogonalising map: aligned. Uses whose inputs are independent of each
    other (odd product at init) only get coherence from their own factors."""
    prov = init_provenance(graph)
    first = first or first_steps(graph)
    out = []
    for name, p in graph.params.items():
        if not p.is_matrix:
            continue
        uses = [op for op in graph.ops if op.param is p]
        notes = []
        for op in uses:
            x = prov.parity[op.inputs[0].name]
            others = [o for o in uses if o is not op and o.attrs.get("transpose") == op.attrs.get("transpose")]
            cross = [o.output.name for o in others if odd_product(prov.parity[o.inputs[0].name], x)]
            step = first["grad"].get(op.output.name)
            note = f"{op.output.name}: own inputs" + (f" from step {step}" if step and step > 1 else "")
            if cross:
                note += f"; independent of {', '.join(cross)}'s inputs"
            notes.append(note)
        direction = _direction(optimizer, p)
        derived = "aligned"
        msg = "; ".join(notes)
        if direction == "muon" and kind_of(p) == "nn":
            msg = "rank B*P, not min(n_in, n_out); " + msg
        out.append(UpdateStructure(name, kind_of(p), derived, optimizer.structure_for(p), [o.output.name for o in uses], msg))
    return out


# ----- exact-zero dataflow over steps -------------------------------------------------------------

def first_steps(graph: Graph, steps: int = 4) -> dict[str, dict[str, int | None]]:
    """From which step each tensor's change ("delta", 1-based updates), each tensor's loss gradient
    ("grad", 1-based: the gradient used by update t) and each parameter's update ("update") is not
    exactly zero. None: zero for the first ``steps`` steps."""
    nonzero_param = {n: (not p.zero_init) if p.is_matrix else _vector_nonzero(graph, n) for n, p in graph.params.items()}
    first: dict[str, dict] = {"delta": {}, "grad": {}, "update": {}}
    prev_updated: set[str] = set()
    for t in range(1, steps + 1):
        value = _forward_nonzero(graph, nonzero_param)
        grad = _backward_nonzero(graph, value, nonzero_param)
        updated = set()
        for op in graph.ops:
            if op.param is None or not grad.get(op.output.name):
                continue
            if op.kind == "linear" and not value[op.inputs[0].name]:
                continue
            if op.kind in ("gain", "norm") and not value[op.inputs[0].name]:
                continue
            updated.add(op.param.name)
        changed = _changed(graph, value, nonzero_param, prev_updated)
        for name in graph.tensors:
            if grad.get(name):
                first["grad"].setdefault(name, t)
            if t > 1 and changed.get(name):
                first["delta"].setdefault(name, t - 1)
        for n in updated:
            first["update"].setdefault(n, t)
        for n in updated:
            nonzero_param[n] = True
        prev_updated = updated
    value = _forward_nonzero(graph, nonzero_param)
    changed = _changed(graph, value, nonzero_param, prev_updated)
    for name in graph.tensors:
        if changed.get(name):
            first["delta"].setdefault(name, steps)
    return first


def _vector_nonzero(graph: Graph, name: str) -> bool:
    ops = [op for op in graph.ops if op.param is not None and op.param.name == name]
    return any(op.kind != "bias" for op in ops)     # gains / residual steps start nonzero, biases at zero


def _forward_nonzero(graph: Graph, w: dict) -> dict[str, bool]:
    v = {t.name: True for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        xs = [v[t.name] for t in op.inputs]
        k = op.kind
        if k == "linear":
            y = w[op.param.name] and xs[0]
        elif k == "bias":
            y = xs[0] or w[op.param.name]
        elif k == "act":
            y = xs[0] or op.attrs["fn"] not in ZERO_AT_ZERO
        elif k in ("mul", "contract"):
            y = xs[0] and xs[1]
        elif k == "attend":
            y = xs[1]
        elif k in ("add", "lerp", "concat"):
            y = any(xs)
        elif k in ("softmax", "offset"):
            y = True
        elif k == "gain":
            y = xs[0] and w[op.param.name]
        elif k == "residual":
            y = xs[0] or xs[1]
        else:
            y = xs[0]
        v[op.output.name] = y
    return v


def _backward_nonzero(graph: Graph, v: dict, w: dict) -> dict[str, bool]:
    g = {t.name: False for t in graph.tensors.values()}
    for t in graph.loss_inputs:
        g[t.name] = True
    for op in reversed(graph.ops):
        go = g[op.output.name]
        if not go:
            continue
        k, ins = op.kind, op.inputs
        if k == "linear":
            passes = [w[op.param.name]]
        elif k in ("mul", "contract"):
            passes = [v[ins[1].name], v[ins[0].name]]
        elif k == "attend":
            passes = [v[ins[1].name], True]
        elif k == "gain":
            passes = [w[op.param.name]]
        elif k == "act":
            passes = [v[ins[0].name] or op.attrs["fn"] != "relu"]
        elif k == "norm":
            passes = [v[ins[0].name]]
        elif k == "lerp":
            passes = [True, True]
        else:
            passes = [True] * len(ins)
        for t, ok in zip(ins, passes):
            if ok:
                g[t.name] = True
    return g


def _changed(graph: Graph, v: dict, w: dict, updated: set) -> dict[str, bool]:
    """Which tensors changed in the forward pass after the parameters in ``updated`` moved."""
    c = {t.name: False for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        xs = [c[t.name] for t in op.inputs]
        own = op.param is not None and op.param.name in updated
        k = op.kind
        if k == "linear":
            y = (own and v[op.inputs[0].name]) or (xs[0] and w[op.param.name])
        elif k in ("mul", "contract"):
            a, b = op.inputs
            y = (xs[0] and v[b.name]) or (xs[1] and v[a.name])
        elif k == "attend":
            y = xs[0] and v[op.inputs[1].name] or xs[1]
        elif k == "gain":
            y = own and v[op.inputs[0].name] or (xs[0] and w[op.param.name])
        else:
            y = own or any(xs)
        c[op.output.name] = y
    return c


# ----- training-time coherence (delta_propagation, activation_alignment) ----------------------------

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
        dep[op.output.name] = op.param is not None or any(dep[t.name] for t in op.inputs)
    return dep


def change_coherence(graph: Graph, assumptions=None) -> list[ChangeCoherence]:
    """In training, a change dx reaching a fixed init weight W (or an operand b of a contraction) was
    produced by updates upstream, whose gradients passed through W^T (or contain b: dq = sum_k dS_qk k_k).
    So E[w dx] (E[dq b]) is generically nonzero: coherent, the "spectral" / "aligned" assumptions; it is
    "independent" (CLT) only if nothing upstream is trained. Matrices whose two sides grow alike act on a
    change with the same gain either way (Z-hat and Z-dot are both O(1)), so only contractions over a
    growing side are listed."""
    from .rules import Assumptions
    a = assumptions or Assumptions()
    dep = _trainable_upstream(graph)
    out = []
    for op in graph.ops:
        if op.kind == "linear" and kind_of(op.param) != "nn" and _grows(_summed_side(op)) and not op.param.zero_init:
            x = op.inputs[0].name
            derived = "spectral" if dep[x] else "independent"
            out.append(ChangeCoherence(op.output.name, "delta_propagation", derived, a.delta_propagation,
                                       "input changes by updates whose gradient passed through W^T" if dep[x]
                                       else "input not trained"))
        if op.kind == "contract" and _grows(op.attrs["over"]):
            q, k = op.inputs
            derived = "aligned" if (dep[q.name] or dep[k.name]) else "independent"
            out.append(ChangeCoherence(op.output.name, "activation_alignment", derived, a.activation_alignment,
                                       "dq ~ sum_k dS k, dk ~ sum_q dS q" if derived == "aligned" else "operands not trained"))
    return out
