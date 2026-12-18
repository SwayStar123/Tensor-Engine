"""Source coordinates read by a projection, a random shift or a row statistic."""
from .. import core, lineage, provenance
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import total_size
from ..primitives.base import fresh_use, sign_symmetric_draw
from . import init, laws, structure, term
from .memo import dependent
from .rules import _broadcast_parameter
from .scalar import _list


@dependent
def stored_axes(op):
    """Output axis per stored coordinate of an additive image (unlinked leading slots are gathered)."""
    from ..primitives import of
    p = structure.use(op)
    stored = (p.crop or p.weight).labels
    to = [None] * len(stored)
    for group in of(op).axis_links(op):
        outs = [s[1] for s in group if s[0] == "out"] or [s[2] for s in group if s[0] == "in"]
        for slot in group:
            if slot[0] in ("param", "attr") and len(outs) == 1:
                to[slot[2]] = outs[0]
    return tuple(l.dim for l in stored), tuple(to)


def _shift(op, read, sweep):
    if op.param.name in sweep.out.zero or not sign_symmetric_draw(op):
        return read
    stored, to = stored_axes(op)
    gathered = next((k for k, t in enumerate(to) if t is not None), len(to))
    along = to[gathered:]
    if None in along:
        raise DerivationError(f"{op.output.name!r}: stored axes {stored} added along output axes {to}: "
                              "the unlinked ones must lead (gathered rows)")
    block = op.attrs["param_slice"] if structure.use(op).crop is not None else lineage.WHOLE
    draw = lineage.source(op.param.name, op.output.dims, along=along, block=block, gathered=stored[:gathered])
    return lineage.merged([read, draw])


def _project(rule, op, p, source, sweep):
    x, dims, name = op.inputs[0], op.output.dims, op.param.name
    out = sweep.out
    if not core.available():
        # No separation of entries, uses or norm-only reads without a witness.
        return lineage.spread(lineage.merged([source, lineage.source(name, dims),
                                              *(out.lineage[v.name] for vs in sweep.fed.values() for v in vs)]), dims)
    links = [{end[0]: end[-1] for end in link} for link in rule.axis_links(op)]
    carried = {link["out"]: link["in"] for link in links if "out" in link and "param" not in link}
    parity = provenance.without_sources(out.parity[x.name], out.pretrained)
    summed = provenance.summed_parity(parity, out)
    fan = total_size(p.fans[0])

    def axis(k):
        if k not in carried:
            return "0 0 0"
        shared, = provenance.repeated_axes(out.lineage[x.name], x, (carried[k],))
        correlated = provenance.correlated(x, summed, shared, out)
        return f"1 {int(dims[k].size.le(fan))} {int(correlated)}"

    grows = provenance.grows(p.fans[0])
    axes = _list(axis(k) for k in range(len(dims)))
    norm, mask = init.ask(f"projection {int(p.lookup)} {int(grows)} {axes}").split(":")
    along = tuple(k for k, bit in enumerate(mask) if bit == "1")
    via = frozenset(parity.items()) if grows and name not in out.pretrained else None
    read = [lineage.source(name, dims, via, along)]
    if norm != "-":
        read.append(lineage.normed(lineage.norms(source) if norm == "nested" else source, dims))
    # After transpose reuse, W Wᵀ v reads v coordinate by coordinate (Z-dot).
    other = name, not p.transposed
    if other in out.transposes[x.name]:
        read.extend(lineage.onto(out.lineage[v.name], v.dims, dims) for v in sweep.fed[other])
    return lineage.merged(read)


@dependent
def _common_scale(op, r):
    """Within the output rows of a fresh map, the input norm is one common factor."""
    x = op.inputs[r.source.index]
    producer = x.producer
    p = init.dense(producer)
    return (p is not None and sign_symmetric_draw(producer) and fresh_use(producer)
            and all(x.dims.count(d) == 1 and d in p.fans[1] for d in r.dims))


def reads(rule, op, y, ins, sweep):
    if p := init.projection(y):
        return _project(rule, op, p, ins[0], sweep)
    carried = rule.carried(op)
    read = lineage.merged(lineage.onto(l, x.dims, op.output.dims) if x in carried
                          else lineage.spread(l, op.output.dims) for x, l in zip(op.inputs, ins))
    match y:
        case term.Co(fn="add", args=(term.Input(), w)) if _broadcast_parameter(w):
            return _shift(op, read, sweep)
    if r := laws.radial(y):
        if not core.available():
            return lineage.coupled(read, lineage.Coupling.CENTRED)
        features = None not in r.dims
        common = bool(lineage.norms(read)) and _common_scale(op, r)
        flags = (features, r.size == ONE, features and provenance.grows(r.dims), r.centred,
                 common, common and rule.floored(op) is False)
        action = init.ask("radial " + " ".join(str(int(x)) for x in flags))
        if action == "cancel":
            return lineage.unnormed(read)
        if action in ("centre", "scale"):
            return lineage.coupled(ins[r.source.index], lineage.Coupling.CENTRED if action == "centre"
                                   else lineage.Coupling.SCALED)
    return read
