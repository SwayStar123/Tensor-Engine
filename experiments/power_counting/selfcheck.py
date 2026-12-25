"""Regression for the calculus: one function spelled five ways gives one proved table, every model has one stable
table, and the checker refuses what is false (every plant below was once accepted)."""
from fractions import Fraction as Q

from balance import check, derive
from calculus import NEGATIVE, Env, single
from models import ACTS, CASES, OPTS, attention


def proved(report, term, at):
    """The grounds of the first proof of that term at that site, if there is one."""
    return next((grounds for why, name, _, _, grounds in report["sites"] if (why, name) == (at, term) and grounds), ())


for opt in OPTS:                                                    # spellings
    states = {}
    for act in ACTS:
        model, dims = CASES[act]
        state, _, free = derive(model, OPTS[opt], dims)
        report = check(model, OPTS[opt], dims, state)
        assert not free, (act, opt, free)
        for verdict in ("stable", "maximal"):
            assert report[verdict], (act, opt, verdict)
        for verdict in ("kept", "onset", "balanced"):
            assert all(report[verdict].values()), (act, opt, verdict, report[verdict])
        grounds = [site[-1] for site in report["sites"]]
        assert all(grounds) and not any("overlap" in g for g in grounds), (act, opt, report["sites"])
        named = {name for name, _ in report["premises"]}
        assert named == (set() if act == "relu" and opt != "adam as written" else {"delocalised"}), (act, opt, named)
        states[act] = state
    assert len({tuple(sorted(s.items())) for s in states.values()}) == 1, (opt, states)
    print(opt, "  ".join(f"{v}={x}" for v, x in sorted(states["relu"].items())))

reports = {}
for name, (model, dims) in CASES.items():                           # every model: one stable table, and steps
    for opt in ("sgd", "adam"):                                     # smaller than the table's are never proved
        state, _, free = derive(model, OPTS[opt], dims)
        reports[name, opt] = report = check(model, OPTS[opt], dims, state)
        assert not free and report["stable"] and all(report["kept"].values()), (name, opt, free, report["kept"])
        less = check(model, OPTS[opt], dims, {v: x - Q(v.startswith("lr:"), 2) for v, x in state.items()})
        for p in less["onset"]:
            assert not less["onset"][p] and not any(g for _, term, _, _, g in less["sites"] if term == p), (name, p)

E = Env({"n": 1, "m": 1, "d": 1, "s": 0, "t": 0}, {f"{kind}:{p}": Q(-1, 2) for kind in ("init", "d") for p in "wWM"},
        proving=True)
W, x = E.param("W", ("n", "d")), E.data(("d",))
u = E.mul(E.param("w", ("d",)), x, ("d",))                          # a scalar Gaussian
z = E.mul(W, x, ("d",))
grid = E.data(("s", "t", "d"), distinct=("s", "t"))                 # a token plus a position: not jointly distinct
masked = E.mul(E.hom(z, 1, "pos"), E.param("M", ("n", "m")), ("m",))    # relu(z) g with g a fresh Gaussian vector
flip = lambda t: E.hom(E.mul(t, E.one(tag=NEGATIVE)), 1, "pos")     # relu(-t)
PLANTS = {
    "the positive part of a fixed-size Gaussian (zero half of the time)": E.hom(u, 1, "pos"),
    "the same, repeated along a growing axis": E.sum(E.hom(E.mul(u, E.one(("n",))), 1, "pos"), ("n",)),
    "relu(z) relu(-z)": E.mul(E.hom(z, 1, "pos"), flip(z)),
    "a contraction over two spread axes at once": E.mul(grid, E.mul(E.data(("s",)), E.data(("t",))), ("s", "t")),
    "relu(z) g (relu(-z) + relu(-z)), the masks from two copies of z": E.mul(
        masked, E.add(flip(E.mul(W, x, ("d",))), flip(E.mul(W, x, ("d",))))),
    "the sum over the entries of relu(z) g relu(-z)": E.mul(masked, flip(z), ("n",)),
}
for claim, X in PLANTS.items():
    assert X.lo is None, claim
assert E.trans(E.mul(z, E.one(size=1)), "pos", "a large input").floor is None   # no floor for a sigmoid of it
assert E.trans(E.mul(z, E.one(size=1)), "odd", "a large input").lo.c == 0       # tanh of it: of order one
T = Env({"m": 2, "n": 1, "t": 1}, {f"{kind}:{p}": Q(-1, 2) for kind in ("init", "d") for p in "WGuv"}, proving=True)
W, G, u, v = T.param("W", ("m", "n")), T.param("G", ("n", "m")), T.param("u", ("m",)), T.param("v", ("n",))
z, z2 = (T.mul(W, T.data(("n",)), ("n",)) for _ in range(2))
back = lambda Y: T.mul(W, Y, ("m",))                                # W^T Y: more rows are summed than columns left
gain = lambda out, Y: single(out.up[None]).c - single(Y.up[None]).c
count = lambda A, B: gain(T.mul(A, B, ("m",)), B) - single(A.up[None]).c    # what the sum over m adds to A x B
masked = T.mul(T.hom(z, 0, "pos"), u)                               # relu'(W x) u: noise from u, which W never met
assert gain(back(masked), masked) == Q(1, 2)                        # central limit: half of m, and W's own scale
assert gain(T.sum(T.mul(back(masked), T.data(("n",))), ("n",)), back(masked)) == Q(1, 2)    # and still noise after
for Y in (z, T.mul(T.hom(z, 0, "pos"), z2)):                        # vectors aligned with W: the operator norm
    assert gain(back(Y), Y) == 1 and gain(T.sum(T.mul(back(Y), T.data(("n",))), ("n",)), back(Y)) == 1
folded, image = T.mul(T.hom(u, 0, "odd"), u), T.mul(G, v, ("n",))   # |u|: a factor that knows the draw; and G v
signs = T.hom(T.mul(G, T.data(("n",)), ("n",)), 0, "odd")           # sign(G d) knows G, one of the two draws of G v
for Y in (folded, T.mul(signs, image)):
    assert gain(T.sum(Y, ("m",)), Y) == 2
assert gain(T.mul(signs, image, ("m",)), image) == 2
few = back(T.mul(z, u))
assert few.lo is not None                                           # few images of W: a lower bound
assert T.add(few, T.mul(few, T.one(tag=NEGATIVE))).lo is None       # less itself: an image over the same side
project = T.mul(T.mul(W, T.mul(W, u, ("m",)), ("n",)), T.one(tag=NEGATIVE, size=-1))
assert T.add(u, project).lo is not None and back(T.add(u, project)).lo is None  # u less its part in W's range
batch = T.mul(W, T.data(("n", "t")), ("n",))                        # W X: as many images of W as it has columns;
project = T.mul(T.mul(batch, T.mul(batch, u, ("m",)), ("t",)), T.one(tag=NEGATIVE, size=-2))    # where X X^T = n,
assert T.add(u, project).lo is not None and back(T.add(u, project)).lo is None  # the same vector, built from W X
assert back(T.mul(z, u)).lo is not None                             # and an image a vector never met changes nothing
a = T.data(("m",))
both = T.add(u, z)                                                  # noise from two draws
assert count(both, a) == 1 and count(both, u) == 2 and count(both, z2) == 2     # a vector that knows one of them
small = lambda size: T.add(u, T.mul(a, T.one(size=size)))           # u plus a multiple of a, paired with a: noise
assert count(small(Q(-3, 2)), a) == 1 and count(small(-1), a) == 2  # while the multiple's norm is below u's entries
T.recording = True                                                  # on the forward pass the finder knows no sizes,
assert count(small(Q(-3, 2)), a) == 2                               # and the checker must not see more noise than it
T.recording = False
squares = T.mul(T.mul(u, W), W, ("m",))                             # sum_m u_m W_mn^2: along n its mean is not noise,
assert gain(T.mul(squares, T.data(("n",)), ("n",)), squares) == 1   # as the first factor knows W too
assert T.trans(back(z), "odd", "bounds apart").lo is None           # tanh of a large tensor that may be mostly zero
c = T.init(T.mul(v, T.data(("n", "t")), ("n",)))                    # a scale for each column, free of u
T.mul(T.mul(T.init(u), c), T.mul(a, c), ("m",), "columns")          # c_t^2 <u, a>: the columns' levels multiply, so
rows = T.mul(T.init(W), T.mul(T.init(u), T.init(v)), ("n",), "rows")    # the average needs "delocalised"; u_m (W v)_m
assert {why for _, why in T.premises} & {"columns", "rows"} == {"columns"}      # needs none, W being noise along m too;
assert count(rows, a) == 2                                          # but its rows' levels u_m differ: not noise along m
try:
    E.data(("s",), distinct=("s",))
except ValueError:
    pass
else:
    raise AssertionError("scalar slices were stated distinct")

assert not proved(reports["one unit", "sgd"], "init", "relu")       # the first plant, through the checker
head = reports["attention", "adam"]                                 # the softmax backward is proved at init, and the
assert all(head["onset"].values()) and proved(head, "Wq", "softmax")    # readout's small start hides it from the output
assert not proved(head, "Wq", "output")
whole = reports["block", "adam"]                                    # open in the block: lower bounds below the sum of
assert [p for p, ok in whole["onset"].items() if not ok] == ["E", "g1", "Wq", "Wk"]     # the skip and the MLP's paths
assert "signal" in proved(whole, "Wq", "exp")                       # there the loss signal's size is a premise
model, dims = attention(distinct=()), CASES["attention"][1]         # without distinct keys there is no such proof
state, _, _ = derive(model, OPTS["adam"], dims)
assert not check(model, OPTS["adam"], dims, state)["onset"]["Wk"]
print("selfcheck passed")
