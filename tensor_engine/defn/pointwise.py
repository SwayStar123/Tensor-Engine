"""Operands of coordinatewise maps in the input's executed layout."""
from ..graph import parameter_axes
from . import term


def inputs(op) -> tuple[term.Input, ...]:
    x = op.inputs[0]
    labels = term.laid_out(x, term.features(x.dims))
    if x.physical_layout is None and op.attrs.get("channel_axis") == 1:
        labels = (term.B, *term.features(x.dims), term.P)
    return tuple(term.Input(labels, i) for i in range(len(op.inputs)))


def weight(op) -> term.Param:
    """A learned multiplier or shift along the input axes it indexes, matching repeated dims from the right."""
    x = op.inputs[0]
    labels = term.features(x.dims)
    axes = parameter_axes(x.dims, op.param.out_dims, op.output.name)
    return term.Param(tuple(labels[k] for k in axes), tuple(("out_dims", j) for j in range(len(axes))))
