"""One label per physical axis for operations addressing individual axes of a recorded layout."""
from dataclasses import replace

from ..exponents import ONE, is_mono
from . import term


def physical_labels(x):
    labels = term.laid_out(x, term.features(x.dims), split=True)
    return tuple(replace(lab, count=size if is_mono(size) else ONE) if lab.sort == term.POSITION else lab
                 for lab, size in zip(labels, x.physical_layout, strict=True))


def mixture_axis(out):
    """An axis contracted against weights normalised over it."""
    from .contractions import summed

    if isinstance(out, term.Red) and out.how in ("mean", "sum"):
        args = out.arg.args if isinstance(out.arg, term.Co) and out.arg.fn == "mul" else (out.arg,)
    elif isinstance(out, term.Ein):
        args = out.args
    else:
        return None
    over = summed(out)
    if len(over) == 1 and over[0].sort == term.ENTRIES:
        for a in args:
            if isinstance(a, term.Co) and a.fn == "div":
                numerator, total = a.args
                if (isinstance(total, term.Red) and total.how == "sum" and total.arg is numerator
                        and total.over == over):
                    return over[0]
    return None


def block_layout(op, out):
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
