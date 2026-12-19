"""Lineage witness encoders: stored slots, distinct slices, draw reuse and radial coupling."""
from dataclasses import replace

from .. import core, lineage, provenance
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import total_size
from ..primitives.base import sign_symmetric_draw
from . import init, laws, queries, structure
from .memo import dependent
from .scalar import _list
from .writes import bits, draw


@dependent
def stored_axes(op):
    """Output links per stored coordinate of an additive image (unlinked leading slots are gathered)."""
    from ..primitives import of
    p = structure.use(op)
    stored = (p.crop or p.weight).labels
    links = [[] for _ in stored]
    for group in of(op).axis_links(op):
        outs = [s[1] for s in group if s[0] == "out"] or [s[2] for s in group if s[0] == "in"]
        for slot in group:
            if slot[0] in ("param", "attr"):
                links[slot[2]].extend(outs)
    return tuple(l.dim for l in stored), links


def _shift(op, read, sweep):
    if op.param.name in sweep.out.zero or not sign_symmetric_draw(op):
        return read
    stored, links = stored_axes(op)
    if not core.available():
        return _opaque(op, [read], sweep)
    reply = init.ask("shift " + _list(map(_list, links)))
    if reply == "_":
        raise DerivationError(f"{op.output.name!r}: stored axes {stored} added along output axes {links}: "
                              "the unlinked ones must lead (gathered rows)")
    along = tuple(map(int, reply[1:].split()))
    block = op.attrs["param_slice"] if structure.use(op).crop is not None else lineage.WHOLE
    image = lineage.source(op.param.name, op.output.dims, along=along, block=block,
                           gathered=stored[:len(stored) - len(along)])
    return lineage.merged([read, image])


def _opaque(op, ins, sweep):
    """Failure to prove a moment law is not proof that the weight is absent."""
    dims, name = op.output.dims, op.param.name
    reads = [*ins, lineage.source(name, dims)]
    for orientation in (False, True):
        key = name, orientation
        if any(key in sweep.out.transposes[t.name] for t in op.inputs):
            reads.extend(sweep.out.lineage[t.name] for t in sweep.fed.get(key, ()))
    return lineage.spread(lineage.merged(reads), dims)


def _project(rule, op, p, source, sweep):
    x, dims, name = op.inputs[0], op.output.dims, op.param.name
    out = sweep.out
    links = [{end[0]: end[-1] for end in link} for link in rule.axis_links(op)]
    stored = [link["out"] for link in links if "out" in link and "param" in link]
    carried = {link["out"]: link["in"] for link in links if "out" in link and "in" in link}
    parity = provenance.without_sources(out.parity[x.name], out.pretrained)
    summed = provenance.summed_parity(parity, out)
    fan = total_size(p.fan)

    def axis(k):
        if k not in carried or k in stored:
            return f"{k} 0 1"
        shared, = provenance.repeated_axes(out.lineage[x.name], x, (carried[k],))
        correlated = provenance.correlated(x, summed, shared, out)
        return f"{k} {int(core.le(dims[k].size, fan))} {int(correlated)}"

    # Only the actual contracted input coordinates, never a kernel tap or a batch member.
    axes = range(len(x.dims) - len(p.fan), len(x.dims)) if not p.window else ()
    growing = [i for i in axes if provenance.count_grows(x.dims[i].size)]
    repeated = [i for i in growing if lineage.copied_along(out.lineage[x.name], i)]
    history = out.transposes[x.name]
    flags = bits(p.lookup, name in out.pretrained, p.transposed, (name, False) in history, (name, True) in history)
    labels = " ".join(map(_list, (growing, repeated, stored, carried)))
    norm, uses, mask = init.ask(f"projection {flags} {labels} {_list(axis(k) for k in range(len(dims)))}").split(":")
    along = tuple(k for k, bit in enumerate(mask) if bit == "1")
    via = frozenset(parity.items()) if uses[0] == "1" else None
    read = [lineage.source(name, dims, via, along)]
    # A proven zero projection keeps its update source, but reads no input norm at init.
    if norm != "-" and op.output.name not in out.zeros:
        read.append(lineage.normed(lineage.norms(source) if norm == "nested" else source, dims))
    if uses[1] == "1":
        read.extend(lineage.onto(out.lineage[v.name], v.dims, dims) for v in sweep.fed[name, not p.transposed])
    return lineage.merged(read)


def reads(rule, op, y, ins, sweep):
    if op.param is not None and op.param.is_matrix:
        p = laws.matrix(op, y)
        if p is None or not core.available():
            return _opaque(op, ins, sweep)
        return _project(rule, op, p, ins[0], sweep)
    carried = rule.carried(op)
    read = lineage.merged(lineage.onto(l, x.dims, op.output.dims) if x in carried
                          else lineage.spread(l, op.output.dims) for x, l in zip(op.inputs, ins))
    if queries.shift(y) is not None:
        return _shift(op, read, sweep)
    if r := laws.radial(y):
        if not core.available():
            return lineage.coupled(read, lineage.Coupling.CENTRED)
        features = None not in r.dims
        x = op.inputs[r.source.index]
        p = init.dense(x.producer)
        rows = [] if p is None else range(len(x.dims) - len(p.out), len(x.dims))
        # Ambiguous occurrences cannot witness one common factor.
        reduced = [x.dims.index(d) if x.dims.count(d) == 1 else len(x.dims) for d in r.dims]
        flags = bits(features, r.size == ONE, features and provenance.grows(r.dims), r.centred,
                     rule.floored(op) is False)
        wire = f"radial {flags} {draw(x.producer, sweep.out.zero)} {_list(reduced)} {_list(rows)}"
        mapping = [None if k == "_" else lineage.Coupling(int(k)) for k in init.ask(wire).split()]

        def apply(pieces):
            return frozenset(replace(p, coupled=k) for p in pieces if (k := mapping[p.coupled]) is not None)
        return {name: kept for name, pieces in read.items() if (kept := apply(pieces))}
    return read
