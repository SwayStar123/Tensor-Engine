"""Physical axes carried by terms that move entries."""
from . import term


def keeps_entries(out):
    """Row-major views and permutations move every entry once; selections and broadcasts need not."""
    while isinstance(out, term.Move) and isinstance(out.ix, term.Radix):
        out = out.args[0]
    return isinstance(out, term.Input)
