"""Structural roles read from a graph: residual streams, their repeated blocks, and the stream side of weights.

Roles are derived from the graph's structure (declared streams and residual ops, which inputs an op's output
carries the coordinates of: `Primitive.carried`), never from names. `GraphModel` repeats each stream's block;
`torch_bridge` uses the stream sides for per-row spheres. Importing it does not import torch.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .graph import Graph, Op, Tensor
from .param_geometry import LOOKUP_ENCODINGS, param_geometry
from .exponents import ONE, Mono
from .primitives import differs_at_init, of
from .primitives.base import MOVES_COORDINATES, PARAM, Passes, couples_slots, sign_symmetric_draw, unknown_value
from .rulelang import Flag, walk


# the key's leading ``field:value`` entries (`parameter_roles`); the stream writes, outputs or inputs follow
GEOMETRY_FIELDS = ("position", "side", "fan_in", "fan_out", "vector", "group")


@dataclass(frozen=True)
class ParamRole:
    """A parameter group's name-independent structural key and the groups that multiply its output."""

    role_key: tuple[str, ...]
    gates: tuple[str, ...] = ()

    @property
    def geometry(self) -> dict[str, str]:
        """The key's `GEOMETRY_FIELDS` by field."""
        return dict(entry.split(":", 1) for entry in self.role_key[:len(GEOMETRY_FIELDS)])

    @property
    def paths(self) -> tuple[str, ...]:
        """The stream writes and outputs it reaches with their paths, or its input encoding and streams started."""
        return self.role_key[len(GEOMETRY_FIELDS):]


def product_labels(graph: Graph) -> frozenset[str]:
    """The path labels (`Primitive.role_path`) of operands a product reads: a value or factor of
    `multiplicative_inputs`, or an input a trainable parameter multiplies (`parameter_multiplied_inputs`)."""
    found = set()
    for op in graph.ops:
        primitive = of(op)
        multiplied = {i for pair in primitive.multiplicative_inputs(op) for i in pair} - {PARAM}
        if op.param is not None and op.param.trainable:
            multiplied |= set(primitive.parameter_multiplied_inputs(op))
        found |= {label for i in multiplied if (label := primitive.role_path(op, i)) is not None}
    return frozenset(found)


@dataclass(frozen=True, order=True)
class Write:
    """A stream write or the outputs as a path's destination names it by structure: ``terminal`` (the stream, or
    "output") and ``structure``, the sorted primitive labels of everything feeding the write's branch (or the output),
    back to the streams and the graph's inputs (`_RoleStructure.structure`). Equal writes of one model are one value:
    per-block identity is not kept, so a group reaching several equal writes reads as reaching one, and the groups of
    identical blocks at different depths are told apart only by graph order (`cross_arch._paired`) or not at all."""
    terminal: str
    structure: tuple[str, ...]


def split_path(path: str) -> tuple[str, tuple[str, ...]]:
    """A `ParamRole.paths` entry as its destination (the stream write, with its stream and the structure feeding the
    last parameter op, or the output) and the primitive labels on the way; an input entry is its own, unlabelled."""
    if not path.startswith(("stream:", "output:")):
        return path, ()
    where, labels = path.rsplit(":", 1)
    return where, tuple(labels.split("/")) if labels else ()


def carried(op: Op) -> tuple:
    """The inputs whose feature coordinates ``op``'s output carries (`Primitive.carried`)."""
    return of(op).carried(op)


@dataclass
class Block:
    """A stream's representative block, repeated L times: its ops (those after the stream starts, up to its last
    residual op, that depend on the stream or feed one that does) and the tensor the next block reads as the
    stream. The ops may include another stream's updates (a write of theirs that feeds this stream's block);
    ``updates`` are the stream's own."""
    stream: Tensor          # the stream-start tensor
    ops: list[Op]
    updates: list[Op]       # the block's residual ops that update this stream

    @property
    def output(self) -> Tensor:
        """The output of the block's last residual op."""
        return self.updates[-1].output

    @property
    def residuals(self) -> int:
        """Residual ops per block."""
        return len(self.updates)


def blocks(graph: Graph) -> dict[str, Block]:
    """For each declared stream (by its stream tensor's name), its representative block: the ops between the stream's
    start and its last update that depend on the stream, and those between them that feed such an op (a per-layer
    computation that does not read the stream, e.g. a block's own projection of a conditioning vector or of an
    encoder's output computed before the stream: written inside the block, it is repeated with its own parameters).
    A tensor computed before the stream starts is computed once and read by every block."""
    out = {}
    for start in [op for op in graph.ops if of(op).stream_role == "start"]:
        name = start.output.name
        residuals = [op for op in graph.ops
                     if of(op).stream_role == "update" and graph.stream_of(op.output) is start.output]
        if not residuals:
            continue                    # a stream nothing updates has no repeated block
        own = {id(op) for op in residuals}
        first, last = graph.ops.index(start), graph.ops.index(residuals[-1])
        span = graph.ops[first + 1:last + 1]
        depends = {start.output}
        needed: set[int] = set()
        for op in span:
            if any(t in depends for t in op.inputs):
                depends.add(op.output)
                needed.add(id(op))
        produced = {id(op.output): op for op in span}
        for op in reversed(span):       # the span's ops feeding the stream's dependents
            if id(op) in needed:
                needed.update(id(produced[id(t)]) for t in op.inputs if id(t) in produced)
        ops = [op for op in span if id(op) in needed]
        out[name] = Block(start.output, ops, [o for o in ops if id(o) in own])
    return out


def containing(graph: Graph) -> dict[int, list[str]]:
    """Per op (by id) in some stream's repeated block: each such stream."""
    out: dict[int, list[str]] = {}
    for name, block in blocks(graph).items():
        for op in block.ops:
            out.setdefault(id(op), []).append(name)
    return out


def layer_varying(graph: Graph, stream: str) -> frozenset[int]:
    """Ids of the ops of ``stream``'s block that may meet a different input at each layer, at any step: an input
    depending on the stream, or on a block op with its own per-layer parameter copy (untied, `Graph.tie_depth`,
    whatever its init: equal copies at init get different updates), a per-layer buffer (`GraphModel.fixed_buffer`) or
    a fresh noise draw (`Primitive.noise_channel`). Every other block op reads the same input at every layer at every
    step: one computed before the block, through tied parameters and deterministic ops. Once per graph within a
    `provenance.memoized` scope."""
    from .provenance import cached      # cycle: provenance reads the roles
    return cached(("layer varying", stream), graph, lambda: _layer_varying(graph, blocks(graph)[stream]))


def _layer_varying(graph: Graph, block: Block) -> frozenset[int]:
    varies, out = {id(block.stream)}, set()
    for op in block.ops:
        reads = any(id(t) in varies for t in op.inputs)
        if reads:
            out.add(id(op))
        own = (op.param is not None and not op.param.depth_tied) or "buffer" in op.attrs
        if reads or own or of(op).noise_channel(op) is not None:
            varies.add(id(op.output))
    return frozenset(out)


def init_coincident(graph: Graph, stream: str) -> frozenset[int]:
    """The `layer_varying` ops of ``stream``'s block whose input is nonetheless the same in every layer at init (step
    one's): each varying source is a stream every update of which only adds writes zero at init (`summed_writes`,
    `onset`), or an untied parameter whose copies take one value (`primitives.differs_at_init`); a zero tensor is the
    same everywhere. Read only to tell an executed count's step-one shortfall from an over-declaration
    (`validate.measure`); the count itself reads every step."""
    from .provenance import cached      # cycle: provenance reads the roles
    block = blocks(graph)[stream]
    return cached(("init coincident", stream), graph,
                  lambda: layer_varying(graph, stream) - _differing_at_init(graph, block))


def _differing_at_init(graph: Graph, block: Block) -> frozenset[int]:
    from .onset import onset
    nonzero = onset(graph, strict=False).nonzero

    def zero(t: Tensor) -> bool:
        return t.name in nonzero and nonzero[t.name] != 0

    fixed = all((writes := summed_writes(op)) and set(writes) == set(range(1, len(op.inputs)))
                and all(zero(op.inputs[i]) for i in writes) for op in block.updates)
    differs, out = set() if fixed else {id(block.stream)}, set()
    for op in block.ops:
        reads = any(id(t) in differs for t in op.inputs)
        if reads:
            out.add(id(op))
        own = (op.param is not None and not op.param.depth_tied and differs_at_init(op)) or (
            "buffer" in op.attrs)
        if (reads or own or of(op).noise_channel(op) is not None) and not zero(op.output):
            differs.add(id(op.output))
    return frozenset(out)


def per_block_copy(graph: Graph, op: Op, stream_blocks: dict[str, Block]) -> str | None:
    """The stream whose blocks hold their own copy of the parameter ``op`` uses, ``op`` in its block (not shared across
    depth, its copies differing at init): each block's use reads other entries. None: one copy."""
    if op.param.depth_tied or not differs_at_init(op):
        return None
    return next((name for name, block in stream_blocks.items() if op in block.ops), None)


def depth_tied_streams(graph: Graph) -> list[str]:
    """The streams whose repeated block has the SAME weights at every layer: every parameter used in the block is shared
    across depth (`Graph.tie_depth`), and there is one. The layers' Jacobians then coincide, J_l = J, so what the blocks
    propagate of an upstream change adds coherently (L J v, not sqrt(L) of independent contributions); one weight
    that is independent per layer makes the cross terms <J_l v, J_l' v> vanish in expectation
    (claims.RESIDUAL_DEPTH_SUMS). A parameter read outside the block is one copy read by every layer, so it is the same
    at every layer by construction (not part of the block's ops)."""
    out = []
    for name, block in blocks(graph).items():
        params = [op.param for op in block.ops if op.param is not None]
        if params and all(p.depth_tied for p in params):
            out.append(name)
    return out


def depth_tied_residuals(graph: Graph) -> list[str]:
    """The output names of the stream updates whose L writes are read as one vector, so that their forward sum,
    propagated changes and tied weights' gradients are coherent over depth: those of every depth-tied stream
    (`depth_tied_streams`, near-identical inputs) and those whose writes are exactly the same in every block
    (`identical_writes`)."""
    tied, identical = depth_tied_streams(graph), set(identical_writes(graph))
    return [op.output.name for name, block in blocks(graph).items() for op in block.updates
            if name in tied or op.output.name in identical]


def _per_block(op: Op, graph: Graph, buffers_differ: bool) -> bool:
    """Whether ``op`` reads something that differs across blocks at init: a parameter not shared across depth
    (`Graph.tie_depth`) that differs across its copies (`primitives.differs_at_init`; a gain's ones or a zero bias are
    the same in every block), a per-layer fixed buffer where ``buffers_differ`` (`GraphModel.fixed_buffer`; the graph
    does not hold its values, which may coincide across blocks) or a fresh noise draw (`Primitive.noise_channel`)."""
    return (_per_block_param(op, graph) or ("buffer" in op.attrs and buffers_differ)
            or of(op).noise_channel(op) is not None)


def _per_block_param(op: Op, graph: Graph) -> bool:
    """Whether ``op``'s parameter is not shared across depth and differs across its copies at init."""
    return op.param is not None and not op.param.depth_tied and differs_at_init(op)


@dataclass(frozen=True)
class _Mean:
    """A block tensor's mean over the blocks (`_block_means`): whether it carries a part identical in every block
    (``carries``) and what the rest is: None nothing (the whole tensor is identical), MEAN_ZERO mean zero given the
    earlier blocks, else why that is not shown. ``adds``: the op adds a term identical in every block (a bias, a table)
    or keeps a mean not derived (a nonlinear map), read at its output's scale, an upper bound; ``bounds``: the adding
    ops upstream, carried along; ``kept``: the ops upstream with no exact linear own rule (a nonlinear map) whose mean
    it carries, not derived (an upper bound only)."""
    carries: bool
    rest: str | None
    adds: bool = False
    bounds: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()


MEAN_ZERO = "mean zero"
WHOLE, ZERO_MEAN = _Mean(True, None), _Mean(False, MEAN_ZERO)


def _worst(rests) -> str | None:
    """The rest of a sum: unproved if any part is, else mean zero if any part is."""
    rests = [r for r in rests if r is not None]
    return next((r for r in rests if r != MEAN_ZERO), MEAN_ZERO if rests else None)


def exact_own_gains(op: Op):
    """``op``'s own rule where it is exact and linear (`Primitive.own_gains`), else None."""
    rule = of(op).own_gains(op)
    return rule if rule is not None and rule.inexact in (None, MOVES_COORDINATES) else None


def _op_mean(op: Op, xs: list[_Mean], graph: Graph, draws: set[str], zero: frozenset, buffers_differ: bool) -> _Mean:
    """`_block_means` of one op, from its inputs' (``xs``); ``draws``: the block's own symmetric draws no other op
    reads, whose sign flip negates an output linear in them; ``zero``: the parameters zero at init. No parity through a
    nonlinear map is read (a primitive's may drop a dependence: todo "Mean-zero writes in the core")."""
    if of(op).stream_role is not None:
        return _Mean(False, f"{op.kind} {op.output.name} is a stream, which evolves with depth")
    per_block, param = _per_block(op, graph, buffers_differ), _per_block_param(op, graph)
    if all(x == WHOLE for x in xs) and not per_block:
        return WHOLE
    adds = not per_block and not of(op).forward_zero(op, [True] * len(xs), op.param and op.param.name in zero)
    if op.param is not None and "param" in of(op).linear_inputs(op) and (op.param.name in zero
                                                                         or op.param.name in draws):
        return ZERO_MEAN                # linear in its own symmetric draw (a zero parameter's product is zero)
    varying = [i for i, x in enumerate(xs) if x != WHOLE]
    if len(varying) == 1 and xs[varying[0]] == ZERO_MEAN and varying[0] in of(op).linear_inputs(op) and not adds:
        return ZERO_MEAN                # linear in its one varying input read as mean zero: read so too, stated
    differs = f"{op.kind} {op.output.name} reads {op.param.name}, whose value differs per block" if param else None
    rule = exact_own_gains(op)
    if rule is None:                    # a nonlinear map may keep a mean over the draws (relu's is positive): the bound
        kept = differs or f"{op.kind} {op.output.name} (no exact linear own rule)"
        return _Mean(True, None, True, tuple(dict.fromkeys(b for x in xs for b in x.bounds)),     # all of it bounded
                     tuple(dict.fromkeys(k for x in xs for k in x.kept)) + (kept,))
    algebra = Passes()
    gains = rule.gains([ONE] * len(xs), ONE, algebra)
    passed = [x for x, g in zip(xs, gains) if g is not None]
    rests = [x.rest for x in passed] + [f"{op.kind} {op.output.name} reads {t.name} other than linearly"
                                        for t, x, g in zip(op.inputs, xs, gains) if g is None and x != WHOLE]
    if param:                           # a symmetric draw added (a bias) is mean zero; a value multiplying is not known
        rests.append(MEAN_ZERO if op.param.name in draws and not algebra.read else differs)
    elif "buffer" in op.attrs and buffers_differ:
        rests.append(f"{op.kind} {op.output.name} reads a per-layer buffer")
    elif per_block:
        rests.append(MEAN_ZERO)         # a fresh noise draw, whose mean the exact rule passes
    bounds = tuple(dict.fromkeys(b for x in passed for b in x.bounds))
    if adds:
        bounds += (f"{op.kind} {op.output.name} adds a term identical in every block, read at its output's scale",)
    return _Mean(adds or any(x.carries for x in passed), _worst(rests), adds, bounds,
                 tuple(dict.fromkeys(k for x in passed for k in x.kept)))


def _block_means(graph: Graph, block: Block, buffers_differ: bool) -> dict[int, _Mean]:
    """By tensor id, every block op's output's mean over the blocks: the part identical in every block it carries
    (tensors computed outside the block, or from nothing that differs across blocks, carried linearly by exact own
    rules) and whether the rest is read as mean zero given the earlier blocks (linear in one of the block's own
    symmetric draws: a CLT sum over depth, stated by `unproved_writes`). The stream is not derived; a nonlinear map is
    read at its bound (`_Mean.kept`). Once per
    graph within a `provenance.memoized` scope, as `provenance.init_provenance`."""
    from .provenance import cached      # cycle: provenance reads the roles
    return cached(("block means", block.stream.name, buffers_differ), graph,
                  lambda: _computed_block_means(graph, block, buffers_differ))


def _local_draws(graph: Graph, block: Block) -> tuple[set[str], set[str]]:
    """The block's own sign-symmetric draws (a copy per layer, `provenance.local_sources`), and those no other op reads."""
    from .provenance import local_sources      # cycle: provenance reads the roles
    reads = Counter(op.param.name for op in graph.ops if op.param is not None)
    local = {op.param.name for op in block.ops if op.param is not None and sign_symmetric_draw(op)} & local_sources(
        graph, block)
    return local, {name for name in local if reads[name] == 1}


def _computed_block_means(graph: Graph, block: Block, buffers_differ: bool) -> dict[int, _Mean]:
    from .provenance import init_provenance      # cycle: provenance reads the roles
    found = init_provenance(graph)
    _, draws = _local_draws(graph, block)
    means = {id(block.stream): _Mean(False, "the stream evolves with depth")}
    for op in block.ops:
        xs = [means.get(id(t), WHOLE) for t in op.inputs]
        means[id(op.output)] = _op_mean(op, xs, graph, draws, found.zero, buffers_differ)
    return means


def summed_writes(op: Op) -> tuple[int, ...]:
    """The inputs a stream update sums over its depth (`Primitive.capture_write_inputs`), where its forward rule reads
    them as one vector or as a CLT sum (`Flag("depth_tied")`); none for one interpolating its stream (nGPT, its own
    stated reading) or stacking entries."""
    primitive = of(op)
    if primitive.stream_role != "update" or not any(
            isinstance(n, Flag) and n.name == "depth_tied" for n in walk(primitive.rule_set.forward)):
        return ()
    writes = primitive.capture_write_inputs(op, None, None)
    return () if 0 in writes else writes


def _update_means(graph: Graph):
    """Each stream update with summed writes, with its block, their `_block_means` and those of its other inputs
    besides the stream (e.g. a hyper-residual's write weights)."""
    for block in blocks(graph).values():
        means = _block_means(graph, block, False)
        for op in block.updates:
            if writes := summed_writes(op):
                others = [i for i in range(1, len(op.inputs)) if i not in writes]
                yield (block, op, [means.get(id(op.inputs[i]), WHOLE) for i in writes],
                       [means.get(id(op.inputs[i]), WHOLE) for i in others])


def write_means(graph: Graph, op: Op, buffers_differ: bool = False) -> dict[int, _Mean] | None:
    """`_block_means` of the block whose stream the update ``op`` sums its writes into (`summed_writes`; None: none),
    a per-layer buffer read as the same in every block unless ``buffers_differ``."""
    if not summed_writes(op):
        return None
    block = blocks(graph).get(Graph.stream_of(op.output).name)
    return None if block is None or op not in block.updates else _block_means(graph, block, buffers_differ)


def buffered_parts(graph: Graph) -> list[str]:
    """The stream updates with summed writes whose inputs besides the stream (the writes, and what weighs or mixes them)
    change their `write_means` when the per-layer buffers feeding them are read as differing across blocks: a part of
    the writes is read as identical in every block (a coherent sum, L) only because the buffers' values are read as
    coinciding; a sign-symmetric per-block draw gives sqrt L."""
    from .provenance import cached      # cycle: provenance reads the roles

    def compute():
        out = []
        for block in blocks(graph).values():
            same, differ = _block_means(graph, block, False), _block_means(graph, block, True)
            out += [op.output.name for op in block.updates if summed_writes(op)
                    and any(same.get(id(t), WHOLE) != differ.get(id(t), WHOLE) for t in op.inputs[1:])]
        return out
    return list(cached(("buffered parts",), graph, compute))


def tied_gradient_means(graph: Graph) -> dict[str, tuple[_Mean, frozenset[str]]]:
    """By use (output name) in a stream's block of a parameter shared across depth (`Graph.tie_depth`): the mean over
    the L layers of its gradient contribution c_l, linear in J_l^T g_l: g_l the stream's cotangent at layer l's write
    (read as sharing the part the identity path carries from the loss to every write), J_l the Jacobian from the use's
    output to that write (`_jacobian_mean`); the inputs the gradient reads (`_gradient_reads`) as `_block_means`
    reads them, per-layer buffers read as differing. WHOLE: c_l is the same in every layer (J and every read input
    identical); ZERO_MEAN: odd in a layer's own sign-symmetric draws, or zero at init, returned with what makes it so
    (J odd in a draw on the path, linear in the cotangent whatever the rule; or J identical and the gradient
    multilinear in the read inputs, exactly one mean zero, `_odd_input`); else not derived (``rest`` says why)."""
    from .provenance import cached, init_provenance      # cycle: provenance reads the roles

    def compute():
        out, found = {}, init_provenance(graph)
        for block in blocks(graph).values():
            means, (local, draws) = _block_means(graph, block, True), _local_draws(graph, block)
            for op in block.ops:
                if op.param is not None and op.param.depth_tied:
                    out[op.output.name] = _contribution_mean(graph, block, op, means, draws, local, found)
        return out
    return cached(("tied gradient means",), graph, compute)


def _gradient_reads(op: Op) -> list[int]:
    """The inputs ``op``'s parameter gradient reads: all but those the parameter is added to (`Rescaling` ties)."""
    ties = of(op).rescaling(op).ties
    return [i for i in range(len(op.inputs)) if not any(tie.get(PARAM) and tie.get(i) for tie in ties)]


def _contribution_mean(graph: Graph, block: Block, use: Op, means: dict[int, _Mean], draws: set[str],
                       local: set[str], found) -> tuple[_Mean, frozenset[str]]:
    """`tied_gradient_means` of one use: its Jacobian's mean at the writes it reaches, then its contribution's."""
    jac, at_writes = {id(use.output): (WHOLE, frozenset())}, []
    for op in block.ops[block.ops.index(use) + 1:]:
        path = [jac[id(t)] for t in op.inputs if id(t) in jac]
        if not path:
            continue
        if op in block.updates:
            writes = summed_writes(op)
            weighs = [t for i, t in enumerate(op.inputs[1:], 1) if i not in writes]
            summed = _same_in_every_block(op, graph) and all(
                id(t) not in jac and means.get(id(t), WHOLE) == WHOLE for t in weighs)
            at_writes += path if summed else [(_Mean(False, f"{op.kind} {op.output.name} does not sum the write it "
                                                            "reads with a weight identical in every block"), frozenset())]
        elif of(op).stream_role is not None:
            at_writes.append((_Mean(False, f"{op.kind} {op.output.name} is a stream, which evolves with depth"),
                              frozenset()))
        else:
            jac[id(op.output)] = _jacobian_mean(op, path, means, graph, draws)
    if not at_writes:
        return _Mean(False, f"{use.output.name} reaches no write of its block"), frozenset()
    j = _Mean(any(m.carries for m, _ in at_writes), _worst(m.rest for m, _ in at_writes))
    odd = frozenset().union(*(o for _, o in at_writes))
    reads = _gradient_reads(use)
    xs = [means.get(id(use.inputs[i]), WHOLE) for i in reads]
    if j == ZERO_MEAN or (j == WHOLE and all(x == WHOLE for x in xs)):
        return j, odd
    linear = of(use).linear_inputs(use)
    if j == WHOLE and "param" in linear and set(reads) <= set(linear) and sorted(
            xs, key=lambda x: x == WHOLE) == [ZERO_MEAN] + [WHOLE] * (len(xs) - 1):
        mean, sources = _odd_input(graph, block, next(use.inputs[i] for i, x in zip(reads, xs) if x == ZERO_MEAN),
                                   local, found)
        return mean, (sources | odd) if mean == ZERO_MEAN else sources
    whys = [m.rest for m in (j, *xs) if m.rest not in (None, MEAN_ZERO)]
    return _Mean(False, "; ".join(dict.fromkeys(whys)) or f"{use.kind} {use.output.name}: its gradient's mean over "
                 "the blocks is not derived from its Jacobian's and its read inputs'"), frozenset()


def _odd_input(graph: Graph, block: Block, x: Tensor, local: set[str], found) -> tuple[_Mean, frozenset[str]]:
    """A read input mean zero at init (`_block_means`), with what makes it so: the layer's odd draws, its zero-init
    parameters and every trainable parameter it is computed from (a common part once one of its own trains: an update
    built from the shared cotangent is even in the layer's draws; a depth-tied one's, `provenance.depth_copy_sums`);
    fresh noise alone (none: redrawn every step); else, zero only through frozen zero parameters, not derived."""
    upstream, todo = set(), [x]
    inside = {id(op.output): op for op in block.ops}
    while todo:
        op = inside.get(id(todo.pop()))
        if op is not None and id(op) not in upstream:
            upstream.add(id(op))
            todo += op.inputs
    ops = [op for op in block.ops if id(op) in upstream]
    odd = {k for k in local if found.parity[x.name].get(k) == -1}
    zeros = {op.param.name for op in ops if op.param is not None and op.param.name in found.zero
             and not op.param.depth_tied}
    trained = {op.param.name for op in ops if op.param is not None and graph.params[op.param.name].trainable}
    if odd or zeros & trained:
        return ZERO_MEAN, frozenset(odd | zeros | trained)
    if not zeros and any(of(op).noise_channel(op) is not None for op in ops):
        return ZERO_MEAN, frozenset()
    return _Mean(False, f"{x.name} is zero at init only through the frozen {', '.join(sorted(zeros)) or 'nothing'}: "
                 "not shown mean zero"), frozenset()


def _same_in_every_block(op: Op, graph: Graph) -> bool:
    """Whether ``op`` reads nothing of its own per block at any step: no per-layer buffer, noise draw or parameter
    copy that is trained or differs at init (a frozen constant is the same everywhere)."""
    p = op.param
    return not _per_block(op, graph, True) and (p is None or p.depth_tied
                                                or not (p.trainable or differs_at_init(op)))


def _jacobian_mean(op: Op, path: list[tuple[_Mean, frozenset[str]]], means: dict[int, _Mean], graph: Graph,
                   draws: set[str]) -> tuple[_Mean, frozenset[str]]:
    """The mean over the blocks of the Jacobian from a use's output to ``op``'s, from its inputs' on the path
    (``path``), with the draws it is odd in and the trained depth-tied factors on it: their sum carried by a factor
    identical in every block (an affine op whose factor reads nothing of its own per block, or one reading only
    identical operands); mean zero, odd in it too, where an affine op's factor is linear in a block's own
    sign-symmetric draw no other op reads (``draws``); else not derived."""
    mean = _Mean(any(m.carries for m, _ in path), _worst(m.rest for m, _ in path))
    odd = frozenset().union(*(o for _, o in path))
    p, fixed = op.param, "buffer" not in op.attrs and of(op).noise_channel(op) is None
    summand = p is not None and of(op).rescaling(op).param_summand
    # a trained depth-tied factor on the path is a source too, wherever it sits (`provenance.depth_copy_sums`)
    tracked = odd | ({p.name} if p is not None and p.trainable and not summand else set())
    if of(op).affine and fixed and (p is None or summand or _same_in_every_block(op, graph)):
        return mean, tracked
    if of(op).affine and fixed and p.name in draws:
        return ZERO_MEAN, odd | {p.name}
    if _same_in_every_block(op, graph) and all(means.get(id(t), WHOLE) == WHOLE for t in op.inputs):
        return mean, tracked
    return _Mean(False, f"{op.kind} {op.output.name}'s Jacobian reads values that differ per block"), frozenset()


def unproved_writes(graph: Graph) -> dict[str, str]:
    """By stream update, why a part of its summed writes is read as a CLT sum over depth without a certificate (none is
    certified outside the Lean core: todo "Mean-zero writes in the core"), is read coherently at an upper bound of its
    scale (`_block_means`), or is weighed by inputs that differ per block."""
    out = {}
    for block, op, means, others in _update_means(graph):
        whys = [m.rest for m in means if m.rest not in (None, MEAN_ZERO)] + [b for m in means for b in m.bounds]
        if any(m.rest == MEAN_ZERO for m in means):
            whys.append("its part read as mean zero given the earlier blocks (linear in the block's own symmetric "
                        "draws, zero parameters or fresh noise, or carried by a map linear in it) is not certified: "
                        "sign symmetry of the whole write given the earlier blocks is assumed")
        if any(m != WHOLE for m in others):
            whys.append(f"{op.kind} {op.output.name} weighs its writes by inputs that differ per block")
        buffers = [o.output.name for o in block.ops if "buffer" in o.attrs
                   and any(depends_on(t, o.output) for t in op.inputs[1:])]
        if buffers and any(m.rest == MEAN_ZERO for m in means):
            whys.append(f"its part read as mean zero (odd in the block's own draws) is computed from or weighed by the "
                        f"per-layer buffers {', '.join(buffers)}, whose values the graph does not hold: mean zero only "
                        "if they are independent of the block's draws")
        if whys:
            out[op.output.name] = "; ".join(dict.fromkeys(whys))
    return out


def kept_writes(graph: Graph) -> dict[str, str]:
    """By stream update, the nonlinear maps whose mean over the blocks its summed writes carry, not derived
    (`_Mean.kept`): read coherently over depth at their output's scale, an upper bound only."""
    return {op.output.name: ", ".join(kept) for _, op, means, _ in _update_means(graph)
            if (kept := tuple(dict.fromkeys(k for m in means for k in m.kept)))}


def mean_zero_writes(graph: Graph) -> list[str]:
    """The stream updates whose summed writes are all read as mean zero given the earlier blocks (`_block_means`): a
    CLT sum over depth whatever they carry, an assumption `unproved_writes` names."""
    return [op.output.name for _, op, means, _ in _update_means(graph) if all(m == ZERO_MEAN for m in means)]


def _identical(graph: Graph, block_map: dict[str, Block], buffers_differ: bool) -> list[str]:
    out = []
    for block in block_map.values():
        means = _block_means(graph, block, buffers_differ)
        out += [op.output.name for op in block.updates if not _per_block(op, graph, buffers_differ)
                and all(means.get(id(t), WHOLE) == WHOLE for t in op.inputs[1:])]
    return out


def identical_writes(graph: Graph) -> list[str]:
    """The output names of the stream updates whose write is the same vector in every block at init: the update and
    what it reads besides its stream (input 0) are computed from nothing that differs across blocks (not this stream, nor
    a stream start or update inside the block: another stream's updates evolve with depth, and even a parameter-free inner
    chain is read conservatively as varying; nothing `_per_block`; a tensor computed before the stream starts is read once
    by every block). The L writes then add coherently, L and not sqrt(L)
    (claims.RESIDUAL_DEPTH_SUMS (2), attained by identical blocks); their changes are read coherently too, the bound.
    A per-layer buffer, whose values the graph does not hold, is read as the same in every block: the coherent sum is
    the upper bound whatever its values (`buffered_writes`)."""
    return _identical(graph, blocks(graph), False)


def buffered_writes(graph: Graph) -> list[str]:
    """The `identical_writes` read so only because the per-layer buffers feeding them are read as coinciding across
    blocks: were their values a sign-symmetric per-block draw the writes would add as a CLT sum (sqrt L, not L)."""
    from .provenance import cached      # cycle: provenance reads the roles

    def compute():
        block_map = blocks(graph)
        read = set(_identical(graph, block_map, True))
        return [name for name in _identical(graph, block_map, False) if name not in read]
    return list(cached(("buffered writes",), graph, compute))


def tied_params(graph: Graph) -> dict[str, str]:
    """Parameter name -> its stream, for the weights used in the block of a depth-tied stream."""
    tied = depth_tied_streams(graph)
    return {op.param.name: name for name, block in blocks(graph).items() if name in tied for op in block.ops
            if op.param is not None}


def depends_on(t: Tensor, source: Tensor) -> bool:
    """Whether ``source`` is used to compute ``t``."""
    seen, todo = set(), [t]
    while todo:
        x = todo.pop()
        if x is source:
            return True
        if id(x) not in seen and x.producer is not None:
            seen.add(id(x))
            todo.extend(x.producer.inputs)
    return False


IDENTITY, NORMALISER = "identity", "normaliser"      # `maps_stream`: what a stream's map is


def maps_stream(graph: Graph, value: Tensor, stream: Tensor) -> str | None:
    """What ``value`` is as a map of ``stream`` in its own coordinates, applied in every block; None: no map
    `stream_map.TRANSPORT` is stated for.

    A chain of ops each reading only the stream so far and its own parameter (a second input would be written or
    multiplied in at every block, a noise draw added over depth: none summed by the rule), all the identity at init
    (`identity_at_init`: a bias at zero, a reshape keeping entries) but at most one, `NORMALISER`: a
    normaliser over exactly the stream's feature dims (`Primitive.floored`; no statistic pooled over batch, positions
    or feature groups) at an effective init gain g (`init_gain`) one value, positive and above its floor (g^2 > eps,
    g > eps for a clamp), without which the stream's radius falls to zero. Not a rectifier: relu after a LayerNorm
    fixes (1, 1, 0, 0), whose centred RMS is 1/2, and doubles (1, -1, 0, 0) there, 2^L over the blocks at a constant
    scale. Nor a stream whose axes are copies of one vector (`copied_axes`): the normaliser's statistic then reads
    the copies' deviations, which the blocks write."""
    if copied_axes(graph, value):
        return None
    found, t = IDENTITY, value
    while t is not stream:
        op = t.producer
        if op is None or len(op.inputs) != 1 or of(op).noise_channel(op) is not None or not of(op).carried(op):
            return None
        if not identity_at_init(op):
            normaliser = of(op).floored(op) is not None and _normalises_vectors(op, value) and _above_floor(graph, op)
            if not normaliser or found == NORMALISER:
                return None
            found = NORMALISER
        t = op.inputs[0]
    return found


def identity_at_init(op: Op) -> bool:
    """Whether the one-input ``op`` is the identity at init, forward and back: it returns that input's values
    (`Primitive.value_preserving_inputs`) and passes it its gradient (`Primitive.backward_zero`: no stop-gradient), or
    adds it a zero-init parameter (`Rescaling.param_summand`, as `solve.unstepped_graph` reads a zero parameter's
    identity; trained: `stream_map.TRANSPORT`'s stated half)."""
    primitive = of(op)
    if 0 in primitive.value_preserving_inputs(op):
        return not primitive.backward_zero(op, [False], None if op.param is None else op.param.zero_init)[0][0]
    return op.param is not None and op.param.zero_init and op.inputs[0].dims == op.output.dims \
        and primitive.rescaling(op).param_summand


def _normalises_vectors(op: Op, value: Tensor) -> bool:
    over = op.attrs["over"]
    return not couples_slots(op) and over.groups == 1 and over.axes is None and over.extents == value.dims


def init_gain(graph: Graph, op: Op) -> float | None:
    """The normaliser ``op``'s effective gain at init where every entry holds exactly one value: its constant factor
    times its parameter's init (a traced constant, `Graph.init_constants`; an untraced gain's ones) through its
    parameter map; None: entries differing after the map, a drawn, kept or pretrained init (`unknown_value`), or a
    constant law without its value."""
    from .errors import DerivationError
    from .primitives.base import mapped_parameter
    gain = op.attrs.get("constant_gain", 1.0)
    p = op.param
    if p is None:
        return gain
    if unknown_value(op) is not None:
        return None
    value = 0.0 if p.zero_init else graph.init_constants.get(p.name) if p.init_law == "const" else 1.0
    if value is None:
        return None
    if "parameter_map" in op.attrs:
        try:
            value, _ = mapped_parameter(op.attrs["parameter_map"], value, exact=True)
        except DerivationError:
            return None
    return gain * value


def _above_floor(graph: Graph, op: Op) -> bool:
    """`init_gain` above the norm's floor at the eps it executes with: a dtype's machine eps (`default_eps`) at the
    widest of the floating dtypes it may run in."""
    import torch
    from .primitives.norm import _eps
    eps = _eps(op)
    if op.attrs.get("default_eps"):
        eps = max(eps, *(torch.finfo(t).eps for t in (torch.float16, torch.bfloat16, torch.float32, torch.float64)))
    g = init_gain(graph, op)
    return g is not None and g > 0 and (g if op.attrs.get("clamp") else g * g) > eps


def copied_axes(graph: Graph, t: Tensor) -> frozenset[int]:
    """The axes along which ``t`` carries copies of one vector: an op's `Primitive.copy_axes`, followed to every output
    axis linked to one (`Primitive.axis_links`; a write added to copies deviates along them, as the blocks' do); a
    contraction ends one."""
    from .provenance import cached      # cycle: provenance reads the roles

    def compute() -> dict[int, frozenset[int]]:
        found: dict[int, frozenset[int]] = {}
        for op in graph.ops:
            ins = [found.get(id(x), frozenset()) for x in op.inputs]
            out = set(of(op).copy_axes(op))
            for group in of(op).axis_links(op) if any(ins) else ():
                if any(slot[0] == "in" and slot[2] in ins[slot[1]] for slot in group):
                    out.update(slot[1] for slot in group if slot[0] == "out")
            if out:
                found[id(op.output)] = frozenset(out)
        return found
    return cached(("copied axes",), graph, compute).get(id(t), frozenset())


def map_refusal(graph: Graph, op: Op, zero: frozenset[str]) -> str | None:
    """Why ``op``, a stream map (an update continuing its stream at another input's value,
    `Primitive.value_preserving_inputs`), is not derived where it sits: not one map between residual updates as the
    blocks repeat (`unmapped_composition`), or its normaliser's gain set to zero by the derivation's init (``zero``: the
    parameters it overrides to zero). None: admitted, or no map."""
    if of(op).stream_role != "update" or not any(of(op).value_preserving_inputs(op)):
        return None
    stream, value = op.inputs
    before = set(Graph.upstream_ops((stream,)))
    zeroed = sorted(o.param.name for o in Graph.upstream_ops((value,)) if o not in before
                    and o.param is not None and o.param.name in zero and of(o).floored(o) is not None)
    if zeroed:
        return f"the derivation's init sets its normaliser's gain {zeroed[0]} to zero"
    return unmapped_composition(graph, op)


def unmapped_composition(graph: Graph, op: Op) -> str | None:
    """Why the stream map ``op`` composes, as the blocks repeat its stream's block, to more than one map
    (`maps_stream`): another map with no residual update between, either way round the block (one block's last
    update before the next one's first; one map split over two calls), or no residual update in the block at all.
    None: it meets residual updates on both sides."""
    updates = blocks(graph)[graph.stream_of(op.output).name].updates
    k = updates.index(op)
    if all(of(u).kind == of(op).kind for u in updates):
        return "its stream's block has no residual update"
    for other in (updates[k - 1], updates[(k + 1) % len(updates)]):
        if other is not op and of(other).kind == of(op).kind:
            return f"it meets the map {other.output.name} with no residual update between"
    return None


def stream_maps(graph: Graph) -> dict[int, Mono]:
    """The ops of the streams' maps, by id, with their stream's depth: on the path from a stream to the value its
    update continues it at (an update whose output is another input's value, `Primitive.value_preserving_inputs`).
    Each is its stream seen inside the block: the L blocks' own changes of it add over that depth
    (`solve._own_budget`)."""
    from .provenance import cached      # cycle: provenance reads the roles

    def compute() -> dict[int, Mono]:
        out: dict[int, Mono] = {}
        for op in graph.ops:
            if of(op).stream_role != "update":
                continue
            stream = op.inputs[0]
            todo = [op.inputs[i] for i in of(op).value_preserving_inputs(op) if i]
            while todo:
                t = todo.pop()
                if t is not stream and t.producer is not None and id(t.producer) not in out and depends_on(t, stream):
                    out[id(t.producer)] = op.attrs["depth"]
                    todo.extend(t.producer.inputs)
        return out
    return cached(("stream maps",), graph, compute)


def keeps_stream(op: Op) -> bool:
    """Whether the stream update ``op`` outputs its stream plus its writes (x + c f(x)): its `Rescaling` has the stream
    (input 0) a summand, of degree one and tied equal to one write in each tie it is in, and it does not renormalise
    (`Primitive.renormalises_output`: nGPT's). A mixing (a hyper-connection's bilinear tie) or a map (no stream
    degree) is no summand."""
    primitive = of(op)
    rescaling = primitive.rescaling(op)
    ties = [t for t in rescaling.ties if t.get(0)]
    return rescaling.degrees.get(0) == 1 and bool(ties) and all(len(t) == 2 and sum(t.values()) == 0 for t in ties) \
        and not primitive.renormalises_output(op)


def identity_streams(graph: Graph) -> frozenset[Tensor]:
    """The stream starts every update of whose stream keeps it (`keeps_stream`): each view of the stream is its start
    plus the blocks' writes, with no map between."""
    updates = [op for op in graph.ops if of(op).stream_role == "update"]
    starts = [op.output for op in graph.ops if of(op).stream_role == "start"]
    return frozenset(start for start in starts
                     if all(keeps_stream(op) for op in updates if Graph.stream_of(op.output) is start))


def _skip_branch(op: Op) -> tuple[Tensor, Tensor] | None:
    """``(skip, branch)`` when ``op`` writes a branch into a stream: a declared update, or an op summing operands one
    of which is used to compute the other (the skip); else ``None``."""
    if of(op).stream_role == "update":
        return op.inputs[0], op.inputs[1]
    if of(op).sums_operands:
        a, b = op.inputs
        for skip, branch in ((a, b), (b, a)):
            if skip is not branch and depends_on(branch, skip):
                return skip, branch
    return None


def stream_tensors(graph: Graph) -> set[int]:
    """ids of the residual-stream tensors: the skip input and the output of every residual add, i.e. of
    a stream op (`Primitive.stream_role`), or of an op summing its operands (add, lerp: ``x + f(x)``) one of whose
    operands is used to compute the other (the skip; the other is the branch written into the stream)."""
    out: set[int] = set()
    for op in graph.ops:
        split = _skip_branch(op)
        if of(op).stream_role is not None:
            out |= {id(op.inputs[0]), id(op.output)}
        elif split is not None:
            out |= {id(split[0]), id(op.output)}
    return out


def stream_contacts(graph: Graph) -> dict[str, set[str]]:
    """For each weight matrix, the sides of it that touch the residual stream: "in" for a use that reads the stream
    (its input is a stream tensor, `stream_tensors`, carried through coordinate-preserving ops, `Primitive.carried`:
    norms, gains, reshapes, ...), "out" for one that writes it (its output is carried into a stream tensor). A
    transposed (tied) use swaps the sides. Empty: the weight does not touch the stream; both: it reads and writes it."""
    streams = stream_tensors(graph)
    consumers: dict[int, list[Op]] = {}
    for op in graph.ops:
        for x in carried(op):
            consumers.setdefault(id(x), []).append(op)

    def reaches_stream(t: Tensor, step) -> bool:
        seen, todo = set(), [t]
        while todo:
            x = todo.pop()
            if id(x) in streams:
                return True
            if id(x) not in seen:
                seen.add(id(x))
                todo.extend(step(x))
        return False

    def upstream(x: Tensor):
        return carried(x.producer) if x.producer is not None else ()

    def downstream(x: Tensor):
        return [op.output for op in consumers.get(id(x), ())]

    found: dict[str, set[str]] = {}
    for op in graph.ops:
        if op.param is None or not op.param.is_matrix:
            continue
        sides = found.setdefault(op.param.name, set())
        swap = of(op).param_transposed(op)
        if reaches_stream(op.inputs[0], upstream):
            sides.add("out" if swap else "in")
        if reaches_stream(op.output, downstream):
            sides.add("in" if swap else "out")
    return {name: found.get(name, set()) for name, p in graph.params.items() if p.is_matrix}


def stream_sides(graph: Graph) -> dict[str, str]:
    """For each weight matrix, which of its vectors run along the residual stream: "in" (fan-in vectors)
    for a weight that reads the stream, "out" (fan-out vectors) for one that writes it. The engine interprets nGPT
    embedding-axis normalization as normalising these (the fan-in of W_q / W_up / the head, the fan-out of W_o /
    W_down / the input embedding), so they are a per-row sphere's side.

    Read from the graph's structure, not from dim names (a traced d -> d weight has the same dim on both sides): the
    side its uses touch (`stream_contacts`). A weight touching neither side or both falls back to dims: "out" if
    its fan-out dims are dims of declared streams and its fan-in dims are not, else "in"."""
    contacts, stream_dims = stream_contacts(graph), _stream_dims(graph)
    return {name: _side(contacts[name], p.in_dims, p.out_dims, stream_dims) for name, p in graph.params.items()
            if p.is_matrix}


def chain_side(graph: Graph, chain: tuple[str, ...]) -> str:
    """A factor chain's (`factor_chains`) side, read as `stream_sides` reads one matrix: the composite reads the stream
    where its first factor does and writes it where its last does."""
    contacts = stream_contacts(graph)
    touched = (contacts[chain[0]] & {"in"}) | (contacts[chain[-1]] & {"out"})
    return _side(touched, graph.params[chain[0]].in_dims, graph.params[chain[-1]].out_dims, _stream_dims(graph))


def _stream_dims(graph: Graph) -> set:
    return {d for op in graph.ops if of(op).stream_role == "start" for d in op.output.dims}


def _side(contacts: set[str], in_dims, out_dims, stream_dims: set) -> str:
    """`stream_sides`' rule for a map with these stream contacts and dims."""
    if len(contacts) == 1:
        return next(iter(contacts))
    return "out" if set(out_dims) <= stream_dims and not set(in_dims) <= stream_dims else "in"


class _RoleStructure:
    """The stream writes, stream starts and consumers of a graph that role keys are read from."""

    def __init__(self, graph: Graph):
        self.graph = graph
        self.streams = stream_tensors(graph)
        self.writes = {id(op): split for op in graph.ops if (split := _skip_branch(op)) is not None}
        self.consumers: dict[int, list[tuple[Op, int]]] = {}
        for op in graph.ops:
            for index, value in enumerate(op.inputs):
                self.consumers.setdefault(id(value), []).append((op, index))
        self.starts = [op.output for op in graph.ops if of(op).stream_role == "start"]
        for op in graph.ops:
            if id(op) in self.writes and all(self.write_stream(op) is not item for item in self.starts):
                self.starts.append(self.write_stream(op))
        # what the graph returns and what its losses read (a hand-built graph returns nothing), each once
        self.outputs = list({id(value): value for value in (*graph.return_inputs, *graph.loss_inputs)}.values())
        self.returned = {id(value) for value in self.outputs}
        self.terminals = self.returned | {id(op.output) for op in graph.ops if id(op) in self.writes}
        self.tails: dict[int, str] = {}
        self.cones: dict[int, Counter] = {}
        self.identities: dict[int, str] = {}
        self.stream_axes = {axis for start in self.starts for dim in start.dims for axis in dim.size.axes}
        self.reaching = self._reaching_terminals()

    def powers(self, value) -> str:
        """A scaling monomial by exponent, the axes that scale a stream's dims marked ``s`` (the model width) and
        the others ``o``: spelling-free, but heads and experts are not told apart."""
        return ",".join(sorted(f"{'s' if axis in self.stream_axes else 'o'}^{power}"
                               for axis, power in value.powers)) or "const"

    def _reaching_terminals(self) -> set[int]:
        """ids of the tensors from which a stream write or a graph output is reachable (one reverse sweep)."""
        reaching = set(self.terminals)
        for op in reversed(self.graph.ops):         # Graph appends an op after its inputs: topological order
            if id(op.output) in reaching:
                reaching.update(id(value) for value in op.inputs)
        return reaching

    def write_stream(self, op: Op) -> Tensor:
        if of(op).stream_role == "update":
            return self.graph.stream_of(op.output)
        skip = self.writes[id(op)][0]
        if skip.producer is not None and id(skip.producer) in self.writes:
            return self.write_stream(skip.producer)
        return skip

    def stream_identity(self, stream: Tensor) -> str:
        """A stream's identity from its connectivity to other streams and whether any output (`outputs`) reads it
        (``outputs:1`` or ``0``): how many tensors a model returns or its losses read (heads, auxiliary losses) is its
        interface, not the stream's structure."""
        if id(stream) not in self.identities:
            ancestors = sorted(self.stream_identity(other) for other in self.starts
                               if other is not stream and depends_on(stream, other))
            outputs = int(any(depends_on(value, stream) for value in self.outputs))
            self.identities[id(stream)] = f"ancestors:{'|'.join(ancestors) or '-'};outputs:{outputs}"
        return self.identities[id(stream)]

    def tail(self, tensor: Tensor) -> str:
        """What produces ``tensor``, looking back through transparent ops (`Primitive.role_path`, parameter ops
        included) to the nearest structural primitive, a stream or an input (a sum lists its operands')."""
        if id(tensor) in self.streams:
            return "stream"
        op = tensor.producer
        if op is None:
            return f"input:{tensor.encoding}"
        if id(tensor) not in self.tails:
            label = of(op).role_path(op, 0)
            if label is None:
                label = "+".join(sorted({self.tail(value) for value in op.inputs}))
            self.tails[id(tensor)] = label
        return self.tails[id(tensor)]

    def structure(self, tensor: Tensor) -> Counter:
        """The primitive labels (`Primitive.role_path`) of every input of the ops computing ``tensor``, back to the
        streams and the graph's inputs: the whole structure feeding a write's branch or an output."""
        if id(tensor) not in self.cones:
            found: Counter = Counter()
            seen: set[int] = set()
            pending = [tensor]
            while pending:
                value = pending.pop()
                op = value.producer
                if op is None or id(value) in self.streams or id(op) in seen:
                    continue
                seen.add(id(op))
                found.update(label for index in range(len(op.inputs))
                             if (label := of(op).role_path(op, index)) is not None)
                pending.extend(op.inputs)
            self.cones[id(tensor)] = found
        return self.cones[id(tensor)]

    def destinations(self, op: Op) -> dict[str, set[Write]]:
        """The stream writes and graph outputs ``op``'s output reaches, each with the primitives passed on the way
        and, for a write, the structure feeding the last parameter op on the path; by path, the `Write`s reached."""
        found: dict[str, set[Write]] = {}
        completed: set[tuple[int, tuple[str, ...], int]] = set()

        def record(terminal: str, destination: str, fed: Tensor, path: tuple[str, ...]) -> None:
            write = Write(terminal, tuple(sorted(self.structure(fed).elements())))
            found.setdefault(f"{destination}:" + "/".join(path), set()).add(write)

        def visit(value: Tensor, path: tuple[str, ...], last: Op, active: frozenset[int]) -> None:
            state = (id(value), path, id(last))
            if state in completed:
                return
            if id(value) in active:
                producer = "input" if value.producer is None else value.producer.kind
                raise ValueError(f"structural role cycle at {producer} output {value.name!r}")
            active = active | {id(value)}
            if value.producer is not None and id(value.producer) in self.writes:
                terminal = f"stream:{self.stream_identity(self.write_stream(value.producer))}:write"
                record(terminal, f"{terminal}:{self.tail(last.inputs[0])}", self.writes[id(value.producer)][1], path)
            elif id(value) in self.returned:
                record("output", "output", value, path)
            else:
                for consumer, input_index in self.consumers.get(id(value), ()):
                    label = None if id(consumer) in self.writes else of(consumer).role_path(consumer, input_index)
                    visit(consumer.output, path if label is None else path + (label,),
                          consumer if consumer.param is not None else last, active)
            completed.add(state)

        visit(op.output, (), op, frozenset())
        return found

    def upstream_params(self, tensor: Tensor, *, nearest: bool, trainable_only: bool = False) -> set[str]:
        """Parameter groups feeding ``tensor`` without crossing a stream: every one, or the nearest on each path."""
        found: set[str] = set()
        seen: set[int] = set()
        pending = [tensor]
        while pending:
            value = pending.pop()
            if id(value) in seen or id(value) in self.streams or value.producer is None:
                seen.add(id(value))
                continue
            seen.add(id(value))
            op = value.producer
            if op.param is not None:
                if not trainable_only or op.param.trainable:
                    found.add(op.param.name)
                if nearest:
                    continue
            pending.extend(op.inputs)
        return found

    def gates(self) -> dict[str, set[str]]:
        gates: dict[str, set[str]] = {name: set() for name in self.graph.params}
        for op in self.graph.ops:
            if id(op.output) not in self.reaching:
                continue
            own = {op.param.name} if op.param is not None and op.param.trainable else set()
            pairs = [(self.upstream_params(op.inputs[value], nearest=False),
                      own if factor == PARAM else self.upstream_params(op.inputs[factor], nearest=True,
                                                                       trainable_only=True))
                     for value, factor in of(op).multiplicative_inputs(op)]
            if op.param is not None and op.param.trainable:       # the op's own parameter multiplies these inputs
                pairs += [(self.upstream_params(op.inputs[value], nearest=False), {op.param.name})
                          for value in of(op).parameter_multiplied_inputs(op)]
            for values, factors in pairs:
                for name in values:
                    gates[name] |= factors - {name}
        return gates


def parameter_roles(graph: Graph) -> dict[str, ParamRole]:
    """`role_writes`' roles."""
    return role_writes(graph)[0]


def role_writes(graph: Graph) -> tuple[dict[str, ParamRole], dict[str, dict[str, frozenset[Write]]]]:
    """Each group's role and, by its stream-write or output path, the `Write`s that path reaches.

    Derive transfer roles and gates from graph structure; names are never read, only reported as gates.

    A key is the group's geometry, stream side and either its input (encoding and stream started) or the stream
    writes and outputs (returned or read by a loss) it reaches, each with the primitives passed on the way and, for a
    write, the structure feeding the last parameter op before the stream (so attention's output projection differs
    from an MLP's; two writes ending in one primitive, a gated mixer and a SwiGLU, are told apart by their `Write`s).
    Scaling axes enter by exponent, a stream's axes apart from the others (`powers`), and outputs without index, so
    models match whatever their spelling; two non-stream axes (heads, experts) with equal exponents are not told apart.
    Gates: trainable groups feeding the factor operand of a multiplicative primitive (`multiplicative_inputs`), and
    the trainable parameter of an op that scales its own inputs (`parameter_multiplied_inputs`: a norm weight, a
    gain, a lerp weight, a normalised residual's step), for every group upstream of the scaled operand (nearest
    factor on each path) that reaches a stream write or output. A frozen factor is no gate; a plain linear / conv
    weight is a path, not a gate; a depth read's query weights stream tensors (the depth stack, the partial sum), which
    the upstream search does not cross, so it gates nothing.
    """
    structure = _RoleStructure(graph)
    geometry = param_geometry(graph)
    sides = stream_sides(graph)
    gates = structure.gates()
    uses: dict[str, list[Op]] = {name: [] for name in graph.params}
    for op in graph.ops:
        if op.param is not None:
            uses[op.param.name].append(op)
    result, reached_writes = {}, {}
    for name, param in graph.params.items():
        g = geometry[name]
        encodings = sorted({t.encoding for op in uses[name] for t in op.inputs
                            if t.producer is None and t.encoding in LOOKUP_ENCODINGS})
        if encodings:
            reached = [start for start in structure.starts
                       if any(depends_on(start, op.output) for op in uses[name])]
            started = sorted({structure.stream_identity(start) for start in reached
                              if not any(other is not start and depends_on(start, other) for other in reached)})
            where = (f"input:{','.join(encodings)}", f"starts:{'|'.join(started) or '-'}")
            reached_writes[name] = {}
        else:
            found: dict[str, set[Write]] = {}
            for op in uses[name]:
                for path, writes in structure.destinations(op).items():
                    found.setdefault(path, set()).update(writes)
            where = tuple(sorted(found))
            reached_writes[name] = {path: frozenset(writes) for path, writes in found.items()}
        position = "input" if encodings else "output" if where and all(p.startswith("output:") for p in where) \
            else "hidden"
        fields = (position, sides.get(name, "none"), structure.powers(g.read_fan_in), structure.powers(g.fan_out),
                  str(g.vector).lower(), structure.powers(param.group))
        key = tuple(f"{field}:{value}" for field, value in zip(GEOMETRY_FIELDS, fields)) + where
        result[name] = ParamRole(key, tuple(sorted(gates[name])))
    return result, reached_writes


def _pure_factors(op: Op) -> set[int | str]:
    """The operands that only multiply another (`Primitive.multiplicative_inputs`): a gate, a routing or mixing
    weight."""
    pairs = of(op).multiplicative_inputs(op)
    return {factor for _, factor in pairs} - {value for value, _ in pairs}


def _junction(op: Op) -> bool:
    """Whether ``op`` sums contributions into its output: a stream update, a sum of operands (`sums_operands`) or an
    op adding its parameter (`Rescaling.param_summand`, a bias)."""
    primitive = of(op)
    return primitive.stream_role == "update" or primitive.sums_operands or primitive.rescaling(op).param_summand


class _Writers:
    """By tensor, the trainable groups whose first-order change it carries (`shares`): ``inner`` read upstream without
    crossing a stream, ``whole`` across streams (a stream tensor carries every write accumulated in it so far); and the
    pairs of groups one of which multiplies the other's contribution, an operand a factor or parameter multiplies read
    whole."""

    def __init__(self, graph: Graph, streams: set[int]):
        self.streams = streams
        self.inner: dict[int, frozenset[str]] = {}         # by tensor id
        self.whole: dict[int, frozenset[str]] = {}
        self.excluded: set[frozenset[str]] = set()
        for op in graph.ops:                                # topological: inputs first
            self.inner[id(op.output)] = self._of(op, self.reach)
            self.whole[id(op.output)] = self._of(op, self.everything)

    def reach(self, tensor: Tensor) -> frozenset[str]:
        """What ``tensor`` carries, none if it is a stream (a mode of its own)."""
        return frozenset() if id(tensor) in self.streams else self.inner.get(id(tensor), frozenset())

    def everything(self, tensor: Tensor) -> frozenset[str]:
        """What ``tensor`` carries, read across streams (a stream tensor: every write accumulated in it so far)."""
        return self.whole.get(id(tensor), frozenset())

    def _of(self, op: Op, read) -> frozenset[str]:
        """A trainable parameter op writes its output, with what it adds its parameter to, multiplies by it (the
        parameter multiplying those groups) or gates (a multiplicative pair's value); any other op, or one whose
        parameter is a pure factor (`PARAM` in a pair: a pool's logit bias), passes its operands', a pure factor's
        aside; each multiplicative pair excludes its value's groups against its factor's."""
        primitive = of(op)
        pairs = primitive.multiplicative_inputs(op)
        trained = op.param is not None and op.param.trainable
        for value, factor in pairs:
            factors = ({op.param.name} if trained else frozenset()) if factor == PARAM else self.everything(
                op.inputs[factor])
            self._exclude(self.everything(op.inputs[value]), factors)
        if trained and PARAM not in _pure_factors(op):
            multiplied = [op.inputs[i] for i in primitive.parameter_multiplied_inputs(op)]
            self._exclude({op.param.name}, frozenset().union(*map(self.everything, multiplied)))
            added = op.inputs if primitive.rescaling(op).param_summand else ()
            values = [op.inputs[v] for v, _ in pairs]          # a gated value passes beside the parameter (a pool's)
            return frozenset({op.param.name}).union(*map(read, [*multiplied, *added, *values]))
        factors = _pure_factors(op)
        return frozenset().union(*(read(t) for i, t in enumerate(op.inputs) if i not in factors))

    def _exclude(self, values, factors) -> None:
        self.excluded |= {frozenset((a, b)) for a in values for b in factors if a != b}


def shares(graph: Graph) -> dict[str, tuple[str, ...]]:
    """For each trainable group, the trainable groups writing one of its output modes additively: to first order only
    the sum of their rates on the mode is identified (C1, C2 of `docs/research/cross_arch_constants.md`).

    A mode is the output of a sum: a residual stream, one mode for every write into it and what it starts from (the
    solver's one accumulated change per stream; depth-muP's 1/L per block is the flat split of its rate), or any other
    sum of operands (`sums_operands`) or op adding its parameter (`Rescaling.param_summand`). Its writers are the
    trainable groups upstream through parameter-free ops (a pure factor operand of `multiplicative_inputs` aside) and
    through parameter ops adding their parameter or multiplying their input by it, not crossing a stream; a frozen
    parameter op is a fixed map, passed. Two groups one of which multiplies the other's contribution on the way (the
    factor and value operands of a multiplicative op, a parameter and what it multiplies, a stream read as every write
    accumulated in it) are not shares: their split is a data statistic. A pure factor (routing or mixing weights) only
    weighs or reroutes what others wrote, so it writes no mode; each operand of a symmetric product (a mul) writes it.
    A loss on several outputs sums losses, not outputs: no mode."""
    structure = _RoleStructure(graph)
    found = _Writers(graph, structure.streams)
    modes: dict[int, set[str]] = {}
    for op in graph.ops:
        if not _junction(op):
            continue
        if id(op) in structure.writes:
            stream = structure.write_stream(op)
            if id(stream) not in modes:
                start = stream.producer is not None and of(stream.producer).stream_role == "start"
                origin = stream.producer.inputs[0] if start else stream     # a start's input is a stream tensor
                modes[id(stream)] = set(found.inner.get(id(origin), ()))
            mode = modes[id(stream)]
        else:
            mode = modes.setdefault(id(op.output), set())
        mode |= found.inner[id(op.output)]
    result: dict[str, set[str]] = {name: set() for name, p in graph.params.items() if p.trainable}
    for writers in modes.values():
        for name in writers:
            result[name] |= {other for other in writers
                             if other != name and frozenset((name, other)) not in found.excluded}
    return {name: tuple(sorted(others)) for name, others in result.items()}


def factor_chains(graph: Graph) -> list[tuple[str, ...]]:
    """The trainable matrix groups composed into one map, input side first. A factor (a trainable matrix used by one
    one-input op adding no structure to a role path, `Primitive.role_path` None) follows another when the latter's
    output reaches it through such ops carrying no trainable parameter but one multiplying their input (a norm weight,
    a gain: a gate of the map), not through a stream, and reaches nothing else: a factor feeding several maps (a
    latent read by several projections) ends its chains there, so chains share no member."""
    streams = stream_tensors(graph)
    uses = Counter(op.param.name for op in graph.ops if op.param is not None)
    consumers: dict[int, list[Op]] = {}
    for op in graph.ops:
        for value in op.inputs:
            consumers.setdefault(id(value), []).append(op)
    outputs = {id(value) for value in (*graph.return_inputs, *graph.loss_inputs)}

    def one_input(op: Op) -> bool:
        return len(op.inputs) == 1 and of(op).role_path(op, 0) is None and of(op).stream_role is None

    def factor(op: Op) -> bool:
        return op.param is not None and op.param.trainable and op.param.is_matrix and uses[op.param.name] == 1 \
            and one_input(op)

    def passes(op: Op) -> bool:
        trainable = op.param is not None and op.param.trainable
        return one_input(op) and not factor(op) and (not trainable or bool(of(op).parameter_multiplied_inputs(op)))

    def next_factors(op: Op) -> list[Op]:
        """The factors ``op``'s output reaches, or none if it reaches anything else."""
        found, pending = [], [op.output]
        while pending:
            value = pending.pop()
            if id(value) in streams or id(value) in outputs or not consumers.get(id(value)):
                return []
            for consumer in consumers[id(value)]:
                if factor(consumer):
                    found.append(consumer)
                elif passes(consumer):
                    pending.append(consumer.output)
                else:
                    return []
        return found

    previous = {id(nxt[0]): op for op in graph.ops if factor(op) and len(nxt := next_factors(op)) == 1}
    feeding = {id(op) for op in previous.values()}
    chains = []
    for op in graph.ops:
        if id(op) in previous and id(op) not in feeding:
            chain = [op]
            while id(chain[0]) in previous:
                chain.insert(0, previous[id(chain[0])])
            chains.append(tuple(member.param.name for member in chain))
    return chains
