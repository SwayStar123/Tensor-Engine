"""One label per physical axis for operations addressing individual axes of a recorded layout."""
from dataclasses import replace

from ..exponents import ONE, is_mono
from . import term


def physical_labels(x):
    labels = term.laid_out(x, term.features(x.dims), split=True)
    return tuple(replace(lab, count=size if is_mono(size) else ONE) if lab.sort == term.POSITION else lab
                 for lab, size in zip(labels, x.physical_layout, strict=True))


def reduced_counts(out):
    """Output sums over positions and mixtures over entries. A scalar multiplier or singleton axis changes neither."""
    from ..graph import AVERAGED, SUMMED, Dim

    while isinstance(out, term.Co) and out.fn == "mul" and not out.args[1].labels:
        out = out.args[0]
    while isinstance(out, term.Move) and isinstance(out.ix, term.Bc):
        out = out.args[0]
    if isinstance(out, term.Red) and out.how in ("mean", "sum"):
        over = out.over
        args = out.arg.args if isinstance(out.arg, term.Co) and out.arg.fn == "mul" else (out.arg,)
    elif isinstance(out, term.Ein):
        over = {lab for a in out.args for lab in a.labels if lab not in out.labels}
        args = out.args
    else:
        return ()
    if over and all(lab.sort == term.POSITION for lab in over):
        return (Dim(SUMMED, sum((lab.terms for lab in over), ONE)),)
    if len(over) == 1 and next(iter(over)).sort == term.ENTRIES:
        for a in args:
            if isinstance(a, term.Co) and a.fn == "div":
                numerator, total = a.args
                if isinstance(total, term.Red) and total.how == "sum" and total.arg is numerator and set(
                        total.over) == set(over):
                    return (Dim(AVERAGED, total.over[0].terms),)
    return ()


def _block_layout(op, out):
    """A window whose stride and kernel coincide yields one position per complete block."""
    x = op.inputs[0]
    layout = x.physical_layout
    if layout is None or len(layout) != 2 + len(x.dims) or layout[0] != "batch" or layout[2:] != x.dims:
        return None
    if len(out.labels) != 2 + len(op.output.dims) or out.labels[0] != term.B or tuple(
            lab.dim for lab in out.labels[2:]) != op.output.dims:
        return None
    for node in term.walk(out):
        if not isinstance(node, term.Move) or not isinstance(node.ix, term.Aff):
            continue
        ix, source = node.ix, node.args[0]
        if (isinstance(source, term.Input) and source.index == 0 and source.labels[:2] == (term.B, ix.axis)
                and ix.axis.sort == term.POSITION and ix.window == out.labels[1] and ix.tap is not None
                and ix.stride == ix.kernel and ix.lo == ix.hi == 0 and ix.dilation == 1):
            return ("batch", ("floordiv", layout[1], ix.kernel), *op.output.dims)
    return None


def reduced_layout(op, out):
    """Physical axes retained, reduced away or replaced by a fixed number of rows."""
    if len(op.inputs) != 1:
        return _block_layout(op, out)
    x = op.inputs[0]
    nodes = term.walk(out)
    if not any(isinstance(t, (term.Ein, term.Red)) for t in nodes):
        return None
    if any(isinstance(t, term.Move) and not isinstance(t.ix, term.Bc) for t in nodes):
        return None
    labels = physical_labels(x)
    if not any(isinstance(t, term.Input) and t.labels == labels for t in nodes):
        return None
    sizes = dict(zip(labels, x.physical_layout))
    layout = []
    for lab in out.labels:
        if lab in sizes:
            layout.append(sizes[lab])
        elif isinstance(lab.extent, term.Label) and lab.extent in sizes:
            layout.append(sizes[lab.extent])
        elif isinstance(lab.extent, int):
            layout.append(lab.extent)
        else:
            return None
    return tuple(layout)
