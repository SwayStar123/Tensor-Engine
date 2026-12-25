"""Regression for the calculus: one function spelled five ways gives one proved table, every model has one stable
table, and the checker refuses what is false (every plant below was once accepted)."""
from fractions import Fraction as Q

from balance import check, derive
from calculus import NEGATIVE, Env
from models import ACTS, CASES, OPTS, attention


def proved(report, term, at):
    return any(grounds for why, name, _, _, grounds in report["sites"] if (why, name) == (at, term))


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
model, dims = attention(distinct=()), CASES["attention"][1]         # without distinct keys there is no such proof
state, _, _ = derive(model, OPTS["adam"], dims)
assert not check(model, OPTS["adam"], dims, state)["onset"]["Wk"]
print("selfcheck passed")
