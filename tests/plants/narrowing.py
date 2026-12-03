"""Planted faults of the narrowing certificates' verifier and the tagged LP's refusals (`tensor_engine.narrowing`)."""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
from functools import cache

from tensor_engine.errors import DerivationError
from tensor_engine.exponents import Mono
from tensor_engine.narrowing import Deletion, Interval, TaggedLP, TaggedRow, release
from tensor_engine.parametric import (NarrowingCertificate, ParametricBranch, ParametricFamily, ParametricRow, Witness,
                                      WorldBounds)
from tensor_engine.parametric_verify import verify_narrowing
from tests.plants import Plant, guards
from tests.test_narrowing import COPIES, EMISSION, ONE, ZERO, stream, x_of

LPS = {"stream": lambda: stream(moving=False), "emission": lambda: EMISSION}


@cache
def _narrowed(lp: str):
    """The certificate for x_0 of the non-moving stream (three released block tags, a later stage s) or `EMISSION`."""
    return release(LPS[lp](), x_of())


def _verify(family=lambda f: f, box=lambda b: b, renderer=lambda r: r, certificate=lambda c: c, lp="stream"):
    narrowed = _narrowed(lp)
    return verify_narrowing(family(narrowed.family), box(narrowed.box), renderer(narrowed.renderer),
                            certificate(narrowed.certificate))


def _finds(fault, message: str, lp="stream") -> Plant:
    """A fault whose problems name ``message``; the clean case's are empty."""
    return Plant(fault, lambda: _verify(lp=lp), fired=lambda problems: any(message in p for p in problems),
                 silent=lambda problems: problems == [])


def _world_bounds(change):
    return lambda c: replace(c, bounds={world: change(bounds) for world, bounds in c.bounds.items()})


VERIFY = tuple(_finds(lambda change=change: _verify(**change), message) for change, message in (
    ({"family": lambda f: replace(f, failures=((99,),))}, "failure refers to an absent row"),
    ({"family": lambda f: replace(f, rows=(ParametricRow({0: ONE}, Mono()), *f.rows[1:]))}, "a bound is not an exact"),
    ({"renderer": lambda r: ({9: ONE}, r[1])}, "refers to an absent variable"),
    ({"box": lambda b: ((ONE, Fraction(2)), *b[1:])}, "not an interval around zero"),
    ({"family": lambda f: replace(f, rows=(ParametricRow({0: ONE}, (ONE,)), *f.rows[1:]))}, "a bound is not an exact"),
    ({"family": lambda f: replace(f, failures=((Fraction(0),),))}, "an index is not an int"),
    ({"renderer": lambda r: ({0: 1.0}, r[1])}, "the renderer or the box is not exact"),
    ({"certificate": lambda c: replace(c, value=float(c.value))}, "the certificate is not exact"),
    ({"certificate": lambda c: None}, "the certificate is not a NarrowingCertificate"),
    ({"certificate": _world_bounds(lambda b: replace(b, prefix=({0: True},)))}, "the certificate is not exact"),
    ({"certificate": lambda c: replace(c, bounds={5: c.bounds[((), ())]})}, "the certificate is not exact"),
    ({"certificate": lambda c: replace(c, values=c.values + (ONE, ONE))}, "more prefix values than stages"),
    ({"certificate": lambda c: replace(c, witnesses=(replace(c.witnesses[0], point=(Fraction(2),) * 5),
                                                     *c.witnesses[1:]))}, "is not a prefix point"),
    ({"certificate": lambda c: replace(c, witnesses=(replace(c.witnesses[0], point=list(c.witnesses[0].point)),
                                                     *c.witnesses[1:]))}, "the certificate is not exact"),
    ({"certificate": lambda c: replace(c, witnesses=c.witnesses[1:])}, "no union branch attains the prefix"),
    ({"certificate": lambda c: replace(c, bounds={})}, "its bounds are missing"),
    ({"certificate": _world_bounds(lambda b: replace(b, prefix=({},)))}, "stage 0 may exceed"),
    ({"certificate": _world_bounds(lambda b: replace(b, prefix=({0: ONE, 1: -ONE, 2: -ONE},)))},     # negative
     "stage 0 may exceed"),
    ({"certificate": _world_bounds(lambda b: replace(b, render=b.render[::-1]))}, "the rendered value may exceed"),
    ({"certificate": _world_bounds(lambda b: replace(b, render=({1: ONE, 2: ONE}, b.render[1])))},  # 0 <= 0: no proof
     "the rendered value may exceed"),
    ({"certificate": lambda c: replace(c, value=c.value + 1)}, "the rendered value may fall below"),
))



def _split(gap: Fraction):
    """x = 0 over u in [-1, 1] in a union of {u >= 0} and {u <= -gap}; witnesses: the first branch at u = 1, the
    second at u = -1 and, when it holds for every u (``gap`` 0, read as no row), at u = 1 too."""
    second = (ParametricRow({}, (-gap, (-ONE,))),) if gap else (ParametricRow({}, (ZERO, (ZERO,))),)
    family = ParametricFamily(
        ("x",), ("u",), (ParametricRow({0: ONE}, (ZERO, (ZERO,))), ParametricRow({0: -ONE}, (ZERO, (ZERO,)))), (),
        (0,), ((ParametricBranch((ParametricRow({}, (ZERO, (ONE,))),)), ParametricBranch(second)),))
    proofs = WorldBounds(({0: ONE},), ({0: ONE}, {1: ONE}), ())
    witnesses = [Witness(((), (0,)), (ONE,), (ZERO,)), Witness(((), (1,)), (-ONE,), (ZERO,))]
    witnesses += [] if gap else [Witness(((), (1,)), (ONE,), (ZERO,))]
    certificate = NarrowingCertificate((ZERO,), ZERO, tuple(witnesses), {((), (0,)): proofs, ((), (1,)): proofs})
    return verify_narrowing(family, ((-ONE, ONE),), x_of(), certificate)


PLANTS = {
    "tensor_engine.parametric_verify:verify_narrowing": (
        *VERIFY,
        Plant(lambda: _split(ONE / 2), lambda: _split(ZERO),   # u in (-1/2, 0) has no branch
              fired=lambda found: found == ["failures (): no union branch attains the prefix at every box vertex"],
              silent=lambda problems: problems == []),
        _finds(lambda: _verify(certificate=_world_bounds(lambda b: replace(b, later=({},))), lp="emission"),
               "later stage 1 is not bounded", "emission")),
    "tensor_engine.narrowing:TaggedLP.__post_init__": guards(
        TaggedLP, (("x",), (TaggedRow({0: ONE}, ONE, removes=("A",)),), (0,), {"A": Deletion()}),
        [(("x",), (TaggedRow({0: ONE}, ONE, shifts={"A": ONE}),), (0,), {"A": Deletion()}),
         (("x",), (TaggedRow({0: ONE}, ONE, removes=("A",)),), (0,), {"A": Interval(-ONE, ONE)}),
         (("x",), (), (0,), {"A": Interval(ONE, Fraction(2))}),
         (("x",), (), (0,), {"A": object()}),
         (("x",), (TaggedRow({0: ONE}, 1.0),), (0,)),
         (("x",), (), (0,), {"A": Interval(-0.5, ONE)}),
         (("x",), (), (0,), {}, {}, (((TaggedRow({0: ONE}, ONE, removes=("A",)),),),))]),
    "tensor_engine.narrowing:_release": guards(release, (COPIES, x_of()), [(TaggedLP(("x",), (), (0,)), x_of())],
                                               raises=DerivationError),
}
