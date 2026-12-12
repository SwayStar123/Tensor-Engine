"""A diagonal channel action with an ordered causal tap contraction."""
from ..assumptions import ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT
from ..primitives.shortconv import TAP_INDEPENDENCE
from . import matrix, term
from .program import Reading, require
from .rules import Transfer, summary
from ..rulelang import (DX, G, NOTHING, X, Acting, And, Cat, Expr, If, Let, OnTestedInput, Ref, Str, Sum, Term, Under,
                        Var, claim, present_, str_eq)

SIGMA, GROWN = matrix.SIGMA, matrix.GROWN
MU, TAPS, SHARE = Var("mu"), Var("kernel_size"), Var("share")


def window(sigma: Expr, x: Expr, term: int, taps: Expr = Ref("taps")) -> Expr:
    """claims.SHORTCONV_WINDOW's coherent (0) or CLT (1) term, for the tap count bound by `with_taps`."""
    return Term(claim("SHORTCONV_WINDOW", sigma=sigma, taps=taps, x=x), term)


def tested(sigma: Expr, taps: Expr = Ref("taps")) -> Expr:
    """The coherent term of taps built by the parameter's updates acting on their window, its tested input."""
    return OnTestedInput(window(sigma, X, 0, taps), fan_in=taps)


def aligned_window(coherent: Expr, clt: Expr) -> Expr:
    """``coherent`` if the activations contract aligned, else ``clt`` (`ACTIVATION_ALIGNMENT`)."""
    return Under((ACTIVATION_ALIGNMENT,), If(str_eq(Str("activation_alignment"), "aligned"), coherent, clt),
                 over=Ref("taps"))


def with_taps(rule: Expr) -> Expr:
    """``rule`` with the tap count bound once (an op without a kernel fails in every rule)."""
    return Let("taps", TAPS, rule)


# zero init: the grown taps are built from past windows, aligned with the current one; random taps: CLT
FORWARD = If(present_(SIGMA), window(SIGMA, X, 1, TAPS), tested(GROWN, TAPS))
# random taps on a change of the window: the CLT term for the part independent of the taps, and for the part built by
# backprop through them (`Propagation`, relative size ``share``) Cauchy-Schwarz, as a matrix by its operator norm
INIT_ON_CHANGE = Cat(window(SIGMA, DX, 1), If(present_(SHARE), window(SIGMA, Sum(DX, SHARE), 0), NOTHING))
DELTA = with_taps(Acting(
    Cat(If(present_(MU), aligned_window(tested(MU), window(MU, X, 1)), NOTHING),   # the taps' update on the window
        If(And(present_(DX), present_(SIGMA)), INIT_ON_CHANGE, NOTHING),
        If(And(present_(DX), present_(GROWN)), aligned_window(window(GROWN, DX, 0), window(GROWN, DX, 1)), NOTHING)),
    init=(1,), grown=(2,), decorrelates=True))
# the transposed convolution with the random taps: CLT (tap independence); `matrix.GROWN_ACTS` (a grown part acts on
# the gradient in training or when it is the only part, backward alignment) is shared by linear, grouped and this rule
BACKWARD = with_taps(Cat(If(present_(SIGMA), Under((TAP_INDEPENDENCE,), window(SIGMA, G, 1), Ref("taps")), NOTHING),
                         If(matrix.GROWN_ACTS, Under((BACKWARD_ALIGNMENT,),
                                 window(GROWN, G, 0), Ref("taps")), NOTHING)))


def filtering(x):
    return Transfer(FORWARD, DELTA, lambda g: x.pull(BACKWARD), parameter=x.value)


def read(t, patches, w, visit):
    if not isinstance(patches, term.Move) or not isinstance(patches.ix, term.Aff) or not patches.ix.reverse:
        return None
    tap = patches.ix.tap
    x, = patches.args
    channels = tuple(l for l in x.labels if l.sort == term.FEATURE)
    require(tap is not None and tap.dim is not None and patches.labels == (*x.labels, tap)
            and w.labels == (*channels, tap) and t.labels == x.labels and x.labels[1:2] == (term.P,)
            and patches.ix == term.Aff(term.P, term.P, tap, lo=("add", tap.dim, -1), kernel=tap.dim, reverse=True),
            t, "a causal reversed window on independent retained channels")
    slots = tuple(("out_dims", i) for i in range(len(w.labels)))
    return Reading(t, (visit(x),), lambda g, n, k, a: g.shortconv(a, tap.dim, n), summary(filtering, 1), w,
                   domain=lambda op: (op.attrs["kernel"] == tap.dim and w.slots == slots
                                      and op.param.out_dims == tuple(l.dim for l in w.labels)))
