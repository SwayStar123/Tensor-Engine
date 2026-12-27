"""Regression for the calculus: one function spelled five ways gives one proved table, every model has one stable
table, and the checker refuses what is false (every plant below was once accepted)."""
from fractions import Fraction as Q

import balance
from balance import OPEN, Conflict, best, check, derive, pinned, problem, settle, spans, within
from calculus import DEEP, NEGATIVE, SIGNAL, Env, Undecided, V, closes, single, where
from certificate import Unproved, climbs, gaps, inside
from lp import Form, Program, var
from measure import Real
from models import ACTS, CASES, OPTS, PROGRAMS, SLOW, attention, norm, ray


def rejected(proof, f, v, rows, groups, face=None):
    """Whether the checker of the search's proofs turns one down."""
    try:
        gaps(f, v, proof, rows, groups, face or {})
    except Unproved:
        return True
    return False


def stopped(owner, name, wrong, run):
    """Whether a search with a fault put in one of its tools is stopped by the check of its answer."""
    plain = getattr(owner, name)
    setattr(owner, name, wrong)
    try:
        run()
    except Unproved:
        return True
    finally:
        setattr(owner, name, plain)
    return False


def proved(report, term, at):
    """The grounds of the first proof of that term at that site, if there is one."""
    return next((grounds for why, name, _, _, grounds in report["sites"] if (why, name) == (at, term) and grounds), ())


def decayed(name):
    """The report of a model under AdamW."""
    model, dims = CASES[name]
    return check(model, PROGRAMS["adamw"], dims, derive(model, PROGRAMS["adamw"], dims)[0])


for opt in OPTS:                                                    # spellings
    states = {}
    for act in ACTS:
        model, dims = CASES[act]
        state, _, free = derive(model, OPTS[opt], dims)
        report = check(model, OPTS[opt], dims, state)
        assert not free, (act, opt, free)
        assert report["stable"], (act, opt)
        for verdict in ("kept", "onset", "balanced", "maximal"):
            assert all(report[verdict].values()), (act, opt, verdict, report[verdict])
        grounds = [site[-1] for site in report["sites"]]
        assert all(grounds) and not any("overlap" in g for g in grounds), (act, opt, report["sites"])
        named = {name for name, _ in report["premises"]}
        written = {"delocalised"} if opt == "adam as written" else set()
        assert named == written | {"relu": set(), "tanh": {"light"}}.get(act, {"delocalised"}), (act, opt, named)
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

E = Env({"n": 1, "m": 1, "d": 1, "s": 0, "t": 0},
        {f"{kind}:{p}": Q(-1, 2) for kind in ("init", "d") for p in "wWMNqc"}, proving=True)
W, x = E.param("W", ("n", "d")), E.data(("d",))
u = E.mul(E.param("w", ("d",)), x, ("d",))                          # a scalar Gaussian
every = E.mul(u, E.one(("n",)))                                     # the same one in every entry: clipped at its
assert E.add(every, E.mul(E.trans(every, "tanh", "clip"), E.one(tag=NEGATIVE))).lo is None    # size, none may be left
z = E.mul(W, x, ("d",))
grid = E.data(("s", "t", "d"), distinct=("s", "t"))                 # a token plus a position: not jointly distinct
M, tiny = E.param("M", ("n", "m")), E.one(size=-2)
masked = E.mul(E.hom(z, 1, "pos"), M, ("m",))                       # relu(z) g with g a fresh Gaussian vector
flip = lambda t: E.hom(E.mul(t, E.one(tag=NEGATIVE)), 1, "pos")     # relu(-t)
cols = E.mul(W, E.data(("s", "d")), ("d",))                         # a few columns: one of them may be the only one
rows, q = E.sum(E.hom(cols, 1, "pos"), ("s",)), E.param("q", ("d",))    # the row sums of relu(Z); a column mask's draw
image = lambda P, mask: E.mul(P, E.mul(E.data(("m", "d")), mask), ("m",))   # P's image of the masked columns
N, on = E.param("N", ("n", "m")), E.hom(q, 1, "pos")
either = E.add(image(M, on), image(N, flip(q)))                     # large where either mask is: a zone of its own
PLANTS = {
    "the positive part of a fixed-size Gaussian (zero half of the time)": E.hom(u, 1, "pos"),
    "the same, repeated along a growing axis": E.sum(E.hom(E.mul(u, E.one(("n",))), 1, "pos"), ("n",)),
    "relu(z) relu(-z)": E.mul(E.hom(z, 1, "pos"), flip(z)),
    "c relu(-z) times relu(z)": E.mul(E.mul(tiny, flip(z)), E.hom(z, 1, "pos")),
    "relu(-z) c times relu(z)": E.mul(E.mul(flip(z), tiny), E.hom(z, 1, "pos")),
    "the sum of a few columns of relu(Z), times relu(-Z)": E.mul(rows, flip(cols)),
    "the row sums of relu(Z) times the column sums of relu(-Z), times relu(Z)": E.mul(
        E.mul(rows, E.sum(flip(cols), ("n",))), E.hom(cols, 1, "pos")),
    "the sum of relu(Z) relu(q) over the columns and over q's axis at once, times relu(-Z)": E.mul(
        E.mul(E.hom(cols, 1, "pos"), on, ("s", "d")), flip(cols)),
    "(relu(z) + a change alone) relu(-z)": E.mul(
        E.add(E.hom(z, 1, "pos"), E.param("c", ("n",), init=False)), flip(z)),
    "the init part of relu(z), times relu(-z)": E.mul(E.init(E.hom(z, 1, "pos")), flip(z)),
    "relu(z)^2 relu(-z)": E.mul(E.hom(E.hom(z, 1, "pos"), 2), flip(z)),
    "tanh(relu(z)) relu(-z)": E.mul(E.trans(E.hom(z, 1, "pos"), "tanh"), flip(z)),
    "two images of columns masked by relu(q), times relu(-q)": E.mul(E.add(image(M, on), image(N, on)), flip(q)),
    "the row sums of relu(S), S large on a zone of its own, times relu(-S)": E.mul(
        E.sum(E.hom(either, 1, "pos"), ("d",)), flip(either)),
    "(relu(z) + relu(-z)) relu(z), times relu(-z)": E.mul(
        E.mul(E.add(E.hom(z, 1, "pos"), flip(z)), E.hom(z, 1, "pos")), flip(z)),
    "a contraction over two spread axes at once": E.mul(grid, E.mul(E.data(("s",)), E.data(("t",))), ("s", "t")),
    "relu(z) g (relu(-z) + relu(-z)), the masks from two copies of z": E.mul(
        masked, E.add(flip(E.mul(W, x, ("d",))), flip(E.mul(W, x, ("d",))))),
    "the sum over the entries of relu(z) g relu(-z)": E.mul(masked, flip(z), ("n",)),
}
for claim, X in PLANTS.items():
    assert X.lo is None, claim
less = lambda X: E.mul(X, E.one(size=-1))                           # a sum is large where the term that stands is:
lean = E.add(E.hom(z, 1, "pos"), tiny)                              # relu(z) + c where z is positive, and there alone
both = E.mul(lean, E.add(flip(z), less(E.hom(z, 1, "pos"))))        # it meets a factor, also one found by linearity
APART = {
    "(relu(z) + c) (relu(-z) + c) = c |z|": (E.mul(lean, E.add(flip(z), tiny)), -2),
    "(relu(z) + c) (relu(-z) + relu(z) / n)": (both, -1),
    "the same times relu(-z)": (E.mul(both, flip(z)), -2),
    "(relu(z) + c + relu(-z) / n) relu(-z)": (E.mul(E.add(lean, less(flip(z))), flip(z)), -1),
}
for claim, (X, size) in APART.items():
    assert X.lo.c == size, claim
full = E.mul(E.add(E.hom(z, 1), E.hom(z, 1, "pos")), flip(z))       # |z| + relu(z) is large wherever |z| is: it meets
assert full.lo.c == 0 and "linear" not in full.rests                # relu(-z) as it is written
for narrow, wide in ((frozenset({4, 1}), frozenset({4})), (frozenset({1, 2}), frozenset({1}))):
    assert where([narrow, wide]) == wide == where([wide, narrow])   # the widest of the marks, in either order
again = E.sum(E.mul(rows, E.one(("s",))), ("s",))                   # the row sums are large on the rows of their mask,
for X in (rows, again):                                             # also repeated along the summed axis and summed
    assert E.mul(X, E.hom(cols, 1, "pos")).lo is not None           # again: they meet the mask itself;
mask = E.hom(E.mul(M, E.data(("n",)), ("n",)), 1, "pos")            # summed over, a mark is none: the image of a masked
zoned = E.hom(E.add(E.hom(z, 1, "pos"), flip(z)), 2)                # vector, of one large on a zone of its own, or
for X in (E.hom(z, 1, "pos"), zoned, rows):                         # of a masked matrix's row sums,
    assert E.mul(E.mul(M, X, ("n",)), mask).lo is not None          # meets any mask
large = E.trans(E.mul(E.hom(z, 1), E.one(tag=NEGATIVE, size=1)), "sigmoid", "a large input")
assert large.floor is None and large.lo is None                     # a sigmoid of -n |z|: no floor, no lower bound
assert E.trans(E.mul(z, E.one(size=1)), "tanh", "a large input").lo.c == 0      # tanh of it: of order one
assert E.trans(E.init(z), "sigmoid").floor.c == 0 and ("light", "sigmoid") in E.premises   # of a Gaussian: a premise
wide = E.mul(E.trans(E.mul(E.init(z), E.one(size=Q(-1, 2))), "tanh", "clip"), E.one(size=Q(1, 2)))  # clipped at sqrt(n)
for unbounded in (E.mul(z, E.one(size=1)), E.mul(u, E.one(size=1)), E.init(z), wide):   # the exponential of a large
    try:                                                            # input, of fixed size too, or of entries with
        E.trans(unbounded, "exp")                                   # no bound of order one on each, is no bounded
    except Undecided:                                               # map
        continue
    raise AssertionError("the exponential of unbounded entries was bounded")
assert E.trans(E.data(("n",)), "exp").floor.c == 0                  # of bounded entries it is
T = Env({"m": 2, "n": 1, "t": 1}, {f"{kind}:{p}": Q(-1, 2) for kind in ("init", "d") for p in "WGuvg"}, proving=True)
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
lined = T.mul(T.mul(T.param("g", ("t",)), z), T.mul(W, T.data(("t",))), ("m", "t"))    # (g . c) W^T z: noise from g
assert gain(T.sum(T.mul(lined, T.data(("n",))), ("n",)), lined) == 1    # along t alone, so W's is none of its own
folded, image = T.mul(T.hom(u, 0, "odd"), u), T.mul(G, v, ("n",))   # |u|: a factor that knows the draw; and G v
signs = T.hom(T.mul(G, T.data(("n",)), ("n",)), 0, "odd")           # sign(G d) knows G, one of the two draws of G v
for Y in (folded, T.mul(signs, image)):
    assert gain(T.sum(Y, ("m",)), Y) == 2
assert gain(T.mul(signs, image, ("m",)), image) == Q(3, 2)          # written <v, G sign(G d)>, v is noise: half of n
turns = T.hom(T.mul(G, T.data(("n", "t")), ("n",)), 0, "odd")       # the same per column of a batch: that bound holds
T.mul(turns, T.mul(G, T.mul(v, T.data(("t",))), ("n",)), ("m",), "rewritten")   # on average over the batch, and the
assert ("delocalised", "rewritten") in T.premises                   # premise it names stays;
T.mul(turns, T.mul(G, T.mul(T.hom(v, 1), T.data(("t",))), ("n",)), ("m",), "unused")    # with |v|, no noise, it is no
assert ("delocalised", "unused") not in T.premises                  # smaller: a rewriting not used names nothing
clip = lambda X, size: T.mul(T.trans(T.mul(X, T.one(size=-size)), "tanh", "clip"), T.one(tag=NEGATIVE, size=size))
tail = T.add(u, clip(u, Q(-1, 2)))                                  # u less u clipped at its size: its tail is left,
assert "tail" in tail.rests and tail.marks                          # on entries of its own (zero where u is small);
assert T.add(u, clip(u, 0)).lo is None                              # clipped above its size, nothing need be;
assert not T.add(T.init(u), clip(u, Q(-1, 2))).src                  # and what is left is no Gaussian part of u
twice = T.add(u, T.mul(u, T.one()))                                 # u + u has u's signs: <sign(u + u), u> is a sum
assert T.mul(T.hom(twice, 0, "odd"), u, ("m",)).lo is not None      # of sizes
level = T.mul(T.init(z), T.one(size=Q(-1, 2)))                      # u + c W x - clip(u): W x is independent of u, the
for a, b, c in ((T.init(u), level, clip(u, Q(-1, 2))), (level, clip(u, Q(-1, 2)), T.init(u))):   # clip bounded; and a
    total = T.add(T.add(a, b), c)                                   # sum is its terms, however it is bracketed. No
    assert {"independent", "tail"} <= total.rests and not total.src # Gaussian part is kept: the clip knows u, and W x
assert {draw for draw, *_ in T.add(T.init(u), level).src} == {"u"}  # is one on the data premise, not on these grounds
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
more = T.mul(T.hom(a, 1, "pos"), T.one(size=1))                     # positive, of unknown size: twice it is positive;
assert not T.add(more, more).tag                                    # u plus it stands by independence, with neither's
assert T.add(u, more).tag not in (u.tag, more.tag)                  # signs
loud = T.add(z, more)                                               # W x plus more of unknown size: bounds apart, so it
assert "overlap" in T.mul(T.add(u, project), loud).rests            # may sit on the few directions that sum lacks;
square = T.mul(loud, loud, ("m",))                                  # times itself it is its square, which two
assert square.lo is not None and square.rests == T.sum(T.hom(loud, 2), ("m",)).rests    # functions of it are not
assert "overlap" in T.mul(T.hom(loud, 1), T.hom(loud, 2)).rests
ones = T.one(("m",))                                                # a + (1 + u) and (a + u) + 1 are one tensor: a
bracketed = [T.add(a, T.add(ones, u)), T.add(T.add(a, u), ones)]    # function of the same one, on the same grounds
products = [T.mul(X, T.hom(X, 1)) for X in bracketed]
assert products[0].lo is not None and products[0].rests == products[1].rests
tilted = T.add(a, T.mul(T.data(("m",)), T.one(size=Q(-1, 4))))      # a plus a little of other signs has not a's signs:
assert T.mul(tilted, T.mul(a, T.hom(loud, 1)), ("m",)).lo is None   # where a |loud| is largest it may be the little;
assert "linear" in T.mul(tilted, a, ("m",)).rests                   # against a alone the little is too small to matter
lesser = [T.mul(T.init(X), T.one(size=-1)) for X in (u, image)]     # two small uses and a large one, sent back in
sent = T.gather([lesser[0], z, lesser[1]]).noise                    # two orders: one sum's noise, where the large one
assert sent == T.gather([*lesser, z]).noise and (frozenset("Wu"), frozenset("m")) in sent   # stands with either small
both = T.add(u, z)                                                  # noise from two draws
assert count(both, a) == 1 and count(both, u) == 2 and count(both, z2) == 2     # a vector that knows one of them
small = lambda size: T.add(u, T.mul(a, T.one(size=size)))           # u plus a multiple of a, paired with a: noise
assert count(small(Q(-3, 2)), a) == 1 and count(small(-1), a) == 2  # while the multiple's norm is below u's entries
knows = T.mul(u, T.data(("m", "t")), ("m",))                        # scalars c_t that know u: u_m c_t is noise along
assert count(T.mul(u, knows), a) == 1                               # m in every slice t; summed with them over t,
assert not T.mul(T.mul(u, T.data(("t",))), knows, ("t",)).noise     # as written, that is not claimed
T.recording = True                                                  # on the forward pass the finder knows no sizes,
assert count(small(Q(-3, 2)), a) == 2                               # and the checker must not see more noise than it
T.recording = False
squares = T.mul(T.mul(u, W), W, ("m",))                             # sum_m u_m W_mn^2: along n its mean is not noise,
assert gain(T.mul(squares, T.data(("n",)), ("n",)), squares) == 1   # as the first factor knows W too
assert T.trans(back(z), "tanh", "bounds apart").lo is None           # tanh of a large tensor that may be mostly zero
c = T.init(T.mul(v, T.data(("n", "t")), ("n",)))                    # a scale for each column, free of u
T.depth = DEEP                                                      # as written, with no rewriting:
T.mul(T.mul(T.init(u), c), T.mul(a, c), ("m",), "columns")          # c_t^2 <u, a>: the columns' levels multiply, so
rows = T.mul(T.init(W), T.mul(T.init(u), T.init(v)), ("n",), "rows")    # the average needs "delocalised"; u_m (W v)_m
T.depth = 0
assert {why for _, why in T.premises} & {"columns", "rows"} == {"columns"}      # needs none, W being noise along m too;
assert count(rows, a) == 2                                          # but its rows' levels u_m differ: not noise along m
ghost = T.mul(u, v, ("n",))                                         # u_m sum_n v_n: no axis n is left to be noise
assert gain(T.mul(ghost, T.data(("n",)), ("n",)), ghost) == 1       # along, when a later tensor is summed over n
wide = T.add(W, T.mul(u, T.one(("n",))))                            # W_mn + u_m: along n only one operand is noise
assert gain(T.mul(wide, T.data(("n",)), ("n",)), wide) == 1
rowed = T.mul(W, T.mul(T.data(("n",)), a), ("n",))                  # a_m (W x)_m: an image whose rows differ in scale
assert T.mul(rowed, T.data(("m",)), ("m",)).lo is None              # summed against b: a_m b_m may vanish,
assert "overlap" in T.mul(rowed, T.data(("m",))).rests              # and entry by entry the two must overlap
tall = T.mul(G, T.mul(G, T.data(("n",)), ("n",)), ("m",))           # like W^T z, a Gaussian part less a few directions
assert "overlap" in T.mul(back(z), tall).rests                      # under bounds that are apart: each may sit there;
known = T.mul(T.init(v), T.trans(T.init(T.mul(v, T.data(("n",)), ("n",))), "sigmoid"))  # so may |tall| against
assert "overlap" in T.mul(known, T.hom(tall, 1, "abs")).rests       # v times a scalar that knows v: no longer exact
K = Env({"m": 1, "n": 1, "r": 1, "t": 0}, {"init:W": Q(-1, 2), "init:w": Q(-1, 2)}, proving=True)   # untrained draws
W3, w = K.param("W", ("m", "n", "r"), trained=False), K.param("w", ("n",), trained=False)
rowed = K.mul(W3, K.mul(K.data(("n",)), K.data(("m",))), ("n",))
assert "overlap" in K.mul(rowed, K.mul(K.data(("r",)), K.data(("m",))), ("r",)).rests   # a_m b_m (an image over n, r)
u = K.mul(w, K.data(("n",)), ("n",))                                # a scalar Gaussian: |u| is steady, a premise;
sign = K.mul(u, K.hom(K.hom(u, 1, "abs"), -1, why="1/|u|"))         # u / |u| is its sign, and sign(u) + 1 is zero
assert ("steady", "1/|u|") in K.premises and K.add(sign, K.one()).lo is None    # half of the time
g = K.mul(W3, K.mul(K.data(("n",)), K.data(("r",))), ("n", "r"))    # a Gaussian vector: along its growing axis relu(g)
for kind in ("pos", "abs"):                                         # is zero half of the time and |g| is near zero
    try:                                                            # somewhere
        K.hom(K.hom(g, 1, kind), -1)
    except Undecided:
        continue
    raise AssertionError(f"1/{kind}(g) was taken as steady")
assert K.mul(K.mul(g, K.one(("t",))), K.data(("m", "t")), ("m", "t")).lo is None    # g_m sum_t b_mt: zero where the
rows = K.data(("t", "n"), distinct=("t",))
some = K.mul(w, rows, ("n",))                                       # sums over t are. A few Gaussians: one combination
ratio = K.mul(K.mul(K.data(("t",)), some), K.hom(K.hom(some, 1), -2, why="1/g^2"))  # of them may be small, as with
assert K.mul(some, ratio, ("t",)).lo is None                        # b_t / g_t, where the sum is that of b;
shifted = [K.add(some, K.mul(some, K.data(("t",)), ("t",))) for _ in range(2)]  # g_t plus a combination of the g's
assert "varies" in shifted[0].rests and K.mul(*shifted).lo is None  # may be zero on a slice: two, each on its own;
signal = V(("t",), {None: (Form(0),)}, Form(0), rests=frozenset({"signal"}), deps=frozenset({(SIGNAL, None, None)}))
assert K.add(some, signal).lo is None                               # a signal of any direction may be their negative,
assert K.mul(w, K.mul(signal, rows, ("t",)), ("n",)).lo is None     # or lie across them; and what follows one may
led = V(("m",), {None: (Form(0),)}, Form(0), rests=frozenset({"signal"}), deps=signal.deps)     # be large only where
assert "overlap" in K.mul(g, led).rests                             # g is small, free of its draw as it is: a premise;
again = K.mul(K.mul(w, rows, ("n",)), K.one(tag=NEGATIVE))          # and less the same Gaussians, read again, nothing
assert K.add(some, again).lo is None                                # is left
lone = K.mul(w, K.one(("m",)), ("n", "m"))                          # one number, the sum of w m times over; added to
wide = K.add(K.data(("n", "m")), lone)                              # a tensor along n and summed over n, n copies of
assert single(K.mul(wide, K.one(("t",)), ("n", "t")).up[None]).c == 2   # it: no second sum of w over n, which is noise
for refused, call in (("scalar slices were stated distinct", lambda: E.data(("s",), distinct=("s",))),
                      ("an axis was summed twice", lambda: K.mul(w, K.data(("n",)), ("n", "n"))),
                      ("a slice outside a scan", lambda: K.slice(W3, "n"))):
    try:
        call()
    except ValueError:
        continue
    raise AssertionError(refused)


F = Env({"v": 1, "d": 1, "s": 0, "t": 0}, {f"init:{p}": Q(-1, 2) for p in "WNM"}, proving=True)
W, ones = F.param("W", ("d", "v"), trained=False), F.one(("s",))
tokens = lambda *more: F.data(("s", *more, "v"), distinct=("s",))


def reread(weights, vectors, summed=("s",), other=None, again=False):
    """<W^T c, the vectors> over v, where c is a function of W a (and of a second W a with ``again``), a being the
    vectors pooled over ``summed`` with the weights: given W a, W^T c is Gaussian only across a."""
    z = [F.mul(W, F.mul(weights, vectors, summed), ("v",)) for _ in range(1 + again)]
    c = F.trans(F.add(*z) if again else z[0], "sigmoid", "c")
    return F.mul(F.mul(W, c, ("d",)), other or vectors, ("v",))


mean = reread(ones, tokens())                                       # positive weights over distinct vectors: all but
assert "pooled" in mean.rests and "s" in mean.varies                # one combination of them lies across a; it
assert "t" in F.rename(mean, "s", "t").varies                       # varies as much by another name, or plus a
assert "dominant" in F.add(mean, F.mul(F.data(("s",)), F.one(size=-1))).varies["s"]         # smaller term
assert reread(F.data(("s",)), tokens()).lo is None                  # weights (1, -1): what is left is constant along s
assert reread(ones, F.hom(F.data(("s", "v")), 1)).lo is None        # vectors that may all be along a
assert reread(F.one(), F.data(("v",)), ()).lo is None               # a scalar multiplier: zero behind a normaliser
assert reread(ones, tokens(), again=True).lo is None                # W read at a second vector: two may span them all,
assert reread(ones, tokens("t")).lo is None                         # as may a vector for each t;
assert reread(ones, tokens("t"), ("s", "t")).lo is None             # pooled over t too, every vector may be along a
assert reread(F.hom(F.data(("s", "v")), 1), tokens()).lo is None    # weights for each entry: a is no combination
assert "s" not in reread(ones, tokens(), other=tokens()).varies     # other vectors: two may differ by a multiple of a

family = F.mul(F.mul(F.data(("d",)), ones), W, ("d",))             # W^T c, the same for each s: summed with vectors
assert "linear" in F.mul(family, tokens(), ("s",)).rests            # entry by entry, W's image of c summed with them
assert F.mul(family, F.data(("s", "v")), ("s",)).lo is None         # (vectors that may cancel)
pair = F.mul(W, F.one(("d", "s")), ("d",))                         # W's image of a positive family, summed with
assert "linear" in F.mul(pair, F.one(("s", "t")), ("s",)).rests     # another: W's image of the two summed,
assert F.mul(pair, F.one(("s", "d")), ("s",)).lo is None            # unless its d would be taken for the d inside
small = F.mul(F.hom(family, 1), F.one(size=-1))                     # small, and knows W through the image itself
both = F.add(family, small)
assert not both.src and "linear" in F.mul(both, tokens(), ("s",)).rests     # (P + Q) Y = P Y + Q Y
total = F.add(F.data(("v", "t")), F.mul(both, F.data(("s", "t"), distinct=("s",)), ("s",)))
assert {"linear", "independent"} <= total.rests                     # Y + P D + Q D: mixed by D, P is still Gaussian
seen = F.mul(W, tokens(), ("v",))                                   # W's image of distinct vectors: a row is a
signed = lambda Z, ax="s": F.mul(F.data((ax, "v")), Z, (ax,))       # Gaussian vector that takes every value, so its
assert "full support" in signed(F.hom(seen, 1, "pos")).rests        # relu, summed over s with any signs, is as large;
one_row = frozenset({("W", None, ("t",), True)})
sparse = V(("t", "s"), {None: (Form(0),)}, Form(0), src=one_row, spread={"s": frozenset()})
assert not F.hom(sparse, 1, "pos").spread                           # (of a few rows, each may be zero);
assert signed(F.hom(seen, 0)).lo is None                            # |x|^0 is one for each s, and
assert signed(F.hom(F.mul(W, tokens("t"), ("v",)), 1)).lo is None   # a vector for each t too may come in pairs x, -x,
assert signed(F.hom(F.mul(W, F.data(("s", "v")), ("v",)), 1, "pos")).lo is None     # as may ones not stated distinct;
assert signed(F.rename(seen, "s", "t"), "t").lo is not None         # an axis by another name is as spread
assert signed(F.add(seen, F.mul(W, F.data(("s", "v")), ("v",)))).lo is None     # plus W's image of -x for each x: zero
pair = F.add(F.hom(seen, 1, "pos"), F.hom(F.mul(W, tokens(), ("v",)), 1, "pos"))    # relu of W's image of other
assert signed(pair).lo is None                                      # vectors, maybe the same ones in another order;
other = F.mul(F.param("N", ("d", "v"), trained=False), F.data(("s", "v")), ("v",))  # a smaller term added leaves the
nudged = F.add(seen, F.mul(other, F.one(size=-1)))                  # sum as spread, but not Gaussian alone: its relu
assert "dominant" in nudged.spread["s"] and signed(F.hom(nudged, 1, "pos")).lo is None      # is not proved, that of a
image = F.hom(F.mul(F.param("M", ("v", "d"), trained=False), nudged, ("d",)), 1, "pos")     # fresh matrix's image is
assert {"dominant", "full support"} <= F.mul(F.data(("s", "d")), image, ("s",)).rests
G = Env({"a": 1, "d": 1, "s": 0}, {f"init:{p}": Q(-1, 2) for p in "KNM"}, proving=True)
K, N, M = (G.param(p, tuple(axes), trained=False) for p, axes in (("K", "ad"), ("N", "ads"), ("M", "as")))
image = G.mul(G.mul(K, G.hom(N, 1), ("d",)), G.hom(M, 1), ("a", "s"), "site")   # K's image of |N| |M|, which meet
assert "linear" in image.rests and ("delocalised", "site") in G.premises   # entry by entry: a premise, and it stays
G.mul(N, G.hom(G.mul(M, G.one(("a",)), ("a",)), 1), why="met along s")     # along a fixed-size axis alone the count
assert ("delocalised", "met along s") not in G.premises                    # holds entry by entry: no premise
known = G.mul(G.data(("s", "d"), distinct=("s",)), G.hom(G.mul(M, G.data(("a", "s")), ("a", "s")), 1))
assert not G.mul(M, known, ("s",)).src                              # mixed along the draw's own axis: no source left
assert G.mul(G.data(("a", "d"), distinct=("a",)), G.data(("a",)), ("a",)).lo is None    # nor along a growing axis
images = G.mul(K, G.data(("s", "d"), distinct=("s",)), ("d",))     # K's images of distinct vectors, combined by
assert not G.mul(images, G.data(("s",)), ("s",)).src                # weights: spread, but kept as no Gaussian part
H = Env({"n": 1, "d": 1, "s": 0}, {"init:W": Q(-1, 2), "d:W": Q(-1, 2), "d:Z": Q(-1, 2)}, proving=True)
family, H.recording = H.mul(H.mul(H.data(("n",)), H.one(("s",))), H.param("W", ("n", "d")), ("n",)), True
assert "linear" in H.mul(family, H.data(("s", "d"), distinct=("s",)), ("s",)).rests
assert len(H.sites) == 1 and not H.uses                             # a rewriting is no site or use of the program
zero = H.mul(H.param("Z", ("d",), init=False), H.one(("n",)))      # a tensor with no init part is no term of a sum:
assert H.add(H.data(("d",)), zero).lo is not None                   # the other's bound stands

assert not proved(reports["one unit", "sgd"], "init", "relu")       # the first plant, through the checker
head = reports["attention", "adam"]                                 # the softmax backward is proved at init, and the
assert all(head["onset"].values()) and proved(head, "Wq", "softmax")    # readout's small start hides it from the output
assert not proved(head, "Wq", "output")
whole = reports["block", "adam"]                                    # every first step in the block is proved: the
assert all(whole["onset"].values())                                 # embedding's and the first gain's by linearity
assert "pooled" in proved(whole, "Wq", "exp") and "signal" not in proved(whole, "Wq", "exp")
plain = decayed("relu")                                             # decoupled decay: at the first step a parameter
assert all(plain["onset"].values())                                 # is its init part, whose tail the bounded step
assert all(site[-1] for site in plain["sites"])                     # cannot cancel; <gradient, decay> is small, written
assert decayed("lora r fixed")["onset"] == {"A": False, "B": True}  # <cotangent, W x>; B, zero at init, does not decay
model, dims = attention(distinct=()), CASES["attention"][1]         # without distinct keys there is no such proof
state, _, _ = derive(model, OPTS["adam"], dims)
assert not check(model, OPTS["adam"], dims, state)["onset"]["Wk"]


def stream(block, c=-1, proving=True, readout=None, start=0, trained=False):
    """A scan along l (L = n) from x0 = U x with steps n^c ``block`` (of the env, the hypothesis, the slice of a
    Gaussian W, x0): (env, output, what the step last saw); ``readout(env, out)``, a loss, is differentiated;
    ``start`` is the hypothesis's init exponent."""
    at = {"init:W": Q(-1, 2), "init:U": 0, "init:w": Q(-1, 2), "d:w": -1, "d:W": -1, "s0:init": start, "s0:W": 0}
    at |= {} if c is None else {"c": c}                             # None: c is left an unknown
    R, seen = Env({"n": 1, "m": 1, "l": 1, "d": 0}, at, proving=proving), {}
    W, x0 = R.param("W", ("l", "n", "m"), trained=trained), R.mul(R.param("U", ("n", "d"), trained=False),
                                                                R.data(("d",)), ("d",))

    def step(E, S):
        mine = seen if E is R else {}                               # not the closure's own run of the step
        mine["S"] = S
        return E.mul(E.hp("c"), block(E, mine, E.slice(W, "l"), x0))

    out = R.scan(x0, step, "l")
    if readout:
        R.grad(R.forward(lambda E: readout(E, out)))
    return R, out, seen


def square(E, out):
    """The loss (w . out)^2 of a trained readout w."""
    return E.hom(E.mul(E.param("w", ("n",)), out, ("n",)), 2)


def seeing(name, block):
    """A block that keeps what it makes as ``name`` in what the step saw."""
    def kept(E, seen, W, x0):
        seen[name] = block(E, seen, W, x0)
        return seen[name]
    return kept


relu = lambda E, seen, W, x0: E.mul(W, E.rename(E.hom(seen["S"], 1, "pos"), "n", "m"), ("m",))
R, out, _ = stream(relu)                                            # linear in the slice drawn at its position, which
assert single(out.parts[1].up[None]).c == Q(-1, 2) and ("uniform", "scan") in R.premises   # the earlier slices are
for block in (lambda E, seen, W, x0: E.hom(relu(E, seen, W, x0), 1),    # free of: second moments add; |W u| is even,
              lambda E, seen, W, x0: E.mul(relu(E, seen, W, x0), E.mul(W, E.data(("m",)), ("m",)))):
    assert single(stream(block)[1].parts[1].up[None]).c == 0        # and a factor that knows the slice is not free
G = Env({"n": 1, "l": 1, "d": 0}, {"init:U": 0, "init:g": 0, "s0:init": 0}, proving=True)
gain, U = G.param("g", ("l", "n"), "one", False), G.param("U", ("n", "d"), trained=False)
x0 = G.mul(U, G.data(("d",)), ("d",))
lit = G.scan(x0, lambda E, S: E.mul(E.one(size=-1), E.mul(E.slice(gain, "l"), E.hom(S, 1, "pos"))), "l")
assert single(lit.parts[1].up[None]).c == 0                         # a slice of positive gains: no sign to flip
inner = seeing("x", lambda E, seen, W, x0: E.mul(W, E.rename(seen["S"], "n", "m"), ("m",)))
assert "fresh" in stream(inner)[2]["x"].rests                       # x0 dominates the earlier slices: S keeps its
cancel = lambda E, seen, W, x0: E.mul(E.one(tag=NEGATIVE), x0)      # lower bound; -x0 at each of L = n slices, of
assert stream(cancel)[2]["S"].lo is None                            # x0's size in all, cancels it at the last
for refused, block, c in (("a gain above one", relu, 0), ("a slope of two", lambda E, seen, W, x0: E.mul(
        relu(E, seen, W, x0), seen["S"]), -1)):
    try:                                                            # the hypothesis is refused where it does not
        stream(block, c)                                            # close or grows faster than linearly
    except Undecided:
        continue
    raise AssertionError(refused)
stream(relu, readout=square)                                        # the reverse pass closes at a gain of one and,
try:                                                                # at a gain of n^(1/2) a slice, does not (the
    stream(relu, 0, proving=False, readout=square)                  # forward closure is the prover's to check)
except Undecided:
    pass
else:
    raise AssertionError("a reverse pass of gain above one was closed")
z = out.parts[0]
assert R.rename(z, "n", "m").lo.c == z.lo.c                         # renamed, a tensor keeps its bounds but not its
assert R.mul(R.rename(z, "n", "m"), z, ("n", "m")).lo is None       # sign pattern: (sum z)^2 is no sum of squares
pair = R.mul(R.one(("n",)), R.hom(R.data(("m",)), 2))              # constant along n, not along m: renamed n to l
grown = R.mul(R.rename(R.rename(pair, "n", "l"), "m", "n"), R.one(("l",)), ("l",))  # and m to n, then summed over l
try:                                                                # along n it varies, so its inverse has no floor
    R.hom(grown, -1)
except Undecided:
    pass
else:
    raise AssertionError("a renamed axis kept the old one's constancy")
lone = R.rename(z.made[0], "n", "m")                                # a draw along m: summed with ones along n it is
assert single(R.mul(lone, R.one(("n",)), ("n",)).up[None]).c == 1   # n copies of itself, no noise along n
for refused, call in (("a rename of a missing axis", lambda: R.rename(z, "l", "m")),
                      ("a rename onto an existing axis", lambda: R.rename(R.mul(z, R.one(("m",))), "n", "m")),
                      ("a rename onto an axis of another size", lambda: R.rename(z, "n", "d"))):
    try:
        call()
    except ValueError:
        continue
    raise AssertionError(refused)
for refused, block in (("a slice along l of axes", lambda E, seen, W, x0: E.mul(E.slice(
        x0.made[0], "l"), E.data(("d",)), ("d",))),                 # U at every slice: its L copies add to n^0, no
                       ("a slice along n of axes", lambda E, seen, W, x0: E.mul(E.mul(seen["S"], E.sum(E.slice(
                           E.slices[("W", "l")], "n"), ("l", "m"))), E.one(size=-3))),   # martingale; S knows W
                       ("a tensor that is no parameter", lambda E, seen, W, x0: E.mul(W, E.slice(E.mul(
                           E.slices[("W", "l")], E.one(size=-1)), "l"), ("m",))),       # along n (no fresh draw);
                       ("a scan inside the step", lambda E, seen, W, x0: E.scan(seen["S"], lambda F, T: F.mul(
                           F.one(size=-2), T), "n"))):              # the inner hypothesis would be the outer's s0
    try:
        stream(block)
    except ValueError as error:                                     # each by the rule that states it
        assert refused in str(error), (refused, error)
    else:
        raise AssertionError(refused)
inverse = lambda E, seen, W, x0: E.mul(x0, E.hom(E.mul(seen["S"], seen["S"], ("n",)), -1))
R, out, _ = stream(inverse)                                         # x0 / |S|^2 needs S bounded below: a floor the
assert ("steady", "hom") in R.premises and single(out.parts[1].up[None]).c == -1    # step states, on a stream that
try:                                                                # starts as x0 and stays near it; at n^(1/2) a
    stream(inverse, Q(1, 2))                                        # slice the layers exceed x0 and S has no floor
except Undecided:
    pass
else:
    raise AssertionError("a floor on a stream its layers exceed")


def normed(E, seen, W, x0):
    """W_l relu(S / rms(S))."""
    mean = E.mul(E.sum(E.hom(seen["S"], 2), ("n",)), E.one(size=-1))
    return E.mul(W, E.rename(E.hom(E.mul(seen["S"], E.hom(mean, "-1/2")), 1, "pos"), "n", "m"), ("m",))


assert ("bounded", "scan") not in stream(normed)[0].premises        # a frozen W: no change of S, nothing to bound
R, _, _ = stream(normed, trained=True)                              # S's change moves x / rms(x) through products
names, forms = R.scans[0]                                           # of two changes: under "bounded" all but one
assert ("bounded", "scan") in R.premises                            # count at the init part's size, which leaves
assert {f.key() for f in forms["W"]} == {Form(0).key(), (var(names["W"]) - var(names[None])).key()}   # a gain of one
def floored(read):
    """The layer sum of a scan of c B_l norm(read(E, S, A_l)) along L = n^(1/2), c = n^(-1/2)."""
    G = Env({"n": 1, "m": 1, "l": Q(1, 2), "d": 0}, {"init:A": Q(-1, 2), "init:B": Q(-1, 2), "init:U": 0, "init:g": 0,
                                                    "s0:init": 0, "c": Q(-1, 2)}, proving=True)
    A, B, g = (G.param(name, axes, init, False) for name, axes, init in (
        ("A", ("l", "n", "m"), True), ("B", ("l", "n", "m"), True), ("g", ("l", "n"), "one")))
    step = lambda E, S: E.mul(E.hp("c"), E.mul(E.slice(B, "l"), E.rename(norm(
        E, read(E, S, E.slice(A, "l")), E.slice(g, "l"), "n", "read"), "n", "m"), ("m",)))
    return G.scan(G.mul(G.param("U", ("n", "d"), trained=False), G.data(("d",)), ("d",)), step, "l").parts[1]


branch = lambda E, S, A: E.add(S, E.mul(E.hp("c"), E.mul(A, E.data(("m",)), ("m",))))  # S plus an earlier sublayer
assert single(floored(branch).up[None]).c == Q(-1, 4)               # below it: the norm's floor is the form of the
try:                                                                # two largest at the state, the stream's; S + S^2
    floored(lambda E, S, A: E.add(E.hom(S, 1, "pos"), E.hom(E.hom(S, 1, "pos"), 2)))    # has two that tie there
except Undecided as error:
    assert "not one monomial" in str(error), error
else:
    raise AssertionError("a floor of two forms that tie")
try:                                                                # a hypothesis below x0, the stream's own start,
    stream(relu, start=-1)                                          # holds at no slice
except Undecided:
    pass
else:
    raise AssertionError("a hypothesis below its start")
images = lambda E, seen, W, x0: E.mul(W, E.mul(E.slices[("W", "l")], E.data(("m",)), ("m",)), ("n",))
try:                                                                # W's images at every slice, W_l's included: the
    stream(lambda E, seen, W, x0: E.mul(E.rename(E.sum(images(E, seen, W, x0), ("l",)), "m", "n"), E.one(size=-1)))
except Undecided as error:                                          # step would read the parameter it slices
    assert "knows a parameter the step slices" in str(error), error
else:
    raise AssertionError("a step that reads the parameter it slices")
mixed = lambda E, seen, W, x0: E.add(relu(E, seen, W, x0), E.hom(relu(E, seen, W, x0), 1))
assert single(stream(mixed)[1].parts[1].up[None]).c == 0           # W u + |W u| is not centred in W: no martingale
G = Env({"n": 1, "m": 1, "l": 1, "d": 0}, {f"init:{p}": Q(-1, 2) for p in "WA"} | {
    "init:U": 0, "s0:init": 0, "s1:init": 0, "s2:init": 0, "c": -1}, proving=True)
W, A, kept = G.param("W", ("l", "n", "m"), trained=False), G.param("A", ("l", "n", "m"), trained=False), {}
block = lambda P: lambda E, S: E.mul(E.hp("c"), E.mul(E.slice(P, "l"), E.rename(E.hom(S, 1, "pos"), "n", "m"), ("m",)))


def keeping(E, S):
    """c W_l relu(S), keeping the outer env's slice, stream and step."""
    kept.update({"W": E.slice(W, "l"), "S": S, "D": block(W)(E, S)} if E is G else {})
    return block(W)(E, S)


x0 = G.mul(G.param("U", ("n", "d"), trained=False), G.data(("d",)), ("d",))
first = G.scan(x0, keeping, "l")
reads = lambda P: lambda E, S: E.add(block(P)(E, S), E.mul(E.one(size=-2), first))     # a step that reads the first
again = G.scan(first, reads(A), "l")                                # scan's output: its own slices are another
G.grad(G.forward(lambda E: E.mul(E.mul(E.data(("n",)), again, ("n",)), E.one(size=-1))))     # parameter's
meets = lambda X: lambda E, S: E.mul(E.one(size=-1), E.mul(X, E.data(("m",)), ("m",)))
for refused, begun, left in (
        ("knows a parameter the step slices", first, block(W)),     # the start, then an input, knows the slices' W
        ("knows a parameter the step slices", x0, reads(W)),
        ("read outside that run", first, meets(kept["W"])),         # a kept slice, a kept stream, what a kept step
        ("read outside that run", first, lambda E, S: block(A)(E, kept["S"])),     # made, a kept slice's init part
        ("read outside that run", first, lambda E, S: E.mul(kept["D"], E.one(size=-1))),   # and whole: their
        ("read outside that run", first, lambda E, S: meets(E.init(kept["W"]))(E, S)),     # slices and "others"
        ("read outside that run", first, lambda E, S: meets(E.total(kept["W"]))(E, S)),    # are another run's
        ("that run of the step did not make", first, lambda E, S: kept["D"])):
    try:
        G.scan(begun, left, "l")
    except Undecided as error:
        assert refused in str(error), (refused, error)
    else:
        raise AssertionError(refused)
G = Env({"n": 1, "l": 0, "d": 0}, {"init:W": Q(-1, 2), "init:U": Q(-1, 2), "init:w": Q(-1, 2), "d:W": -1,
                                   "s0:init": Q(-1, 2), "s0:W": -1}, proving=True)
W, w, U = G.param("W", ("l", "n")), G.param("w", ("n",), trained=False), G.param("U", ("n", "d"), trained=False)
out = G.scan(G.mul(U, G.data(("d",)), ("d",)), lambda F, S: F.slice(W, "l"), "l")
assert single(G.grad(G.forward(lambda E: E.mul(w, out, ("n",))))["W"].up[None]).c == Q(-1, 2)   # a step that is its
assert single(G.mul(W, out, ("l", "n")).up[None]).c == 0            # slice: W's gradient is w; <W, out> holds |W|^2
G = Env({"n": 1, "a": 0, "l": 0, "d": 0}, {"init:U": Q(-1, 2), "init:W": Q(-1, 2), "init:v": 0, "d:v": -1} | {
    f"s{i}:{o}": c for i in (0, 1) for o, c in (("init", Q(-1, 2)), ("v", -1))}, proving=True)
U, W, v = G.param("U", ("n", "d"), trained=False), G.param("W", ("l", "n", "a"), trained=False), G.param("v", ("a",))
plain = lambda E, S: E.mul(E.slice(W, "l"), v, ("a",))
pooled = lambda E, step, gate: E.mul(E.one(("n",), size=-1), gate(E, E.scan(
    E.mul(U, E.data(("d",)), ("d",)), step, "l")), ("n",))
for step, gate in ((lambda E, S: E.add(plain(E, S), E.hom(S, 1, "pos")), lambda E, X: X),   # the later steps' gates,
                   (plain, lambda E, X: E.hom(X, 1, "pos"))):                                # then the loss's, saw
    assert single(G.grad(G.forward(lambda E: pooled(E, step, gate)))["v"].up[None]).c == Q(-1, 2)   # W_l v: the
try:                                                                # cotangent at slice l is not free of W_l
    closes({None: "a", "W": "b"}, {"W": (var("b") * 2 - var("a"),)})    # a floor's falling slope takes nothing off
except Undecided:                                                   # the rising ones: a gain of two
    pass
else:
    raise AssertionError("a closure of gain two")
linear = lambda E, out: E.mul(E.mul(E.data(("n",)), out, ("n",)), E.one(size=-1))     # a loss with no change term
even = lambda E, seen, W, x0: E.hom(relu(E, seen, W, x0), 1)
smooth = lambda E, seen, W, x0: E.mul(W, E.rename(E.trans(seen["S"], "tanh"), "n", "m"), ("m",))
R, out, _ = stream(even, readout=linear)                            # |W_l u| has Jacobians of nonzero mean: no near
assert R.cot[out.parts[0]].lo is None                               # identity, so x0's cotangent has no floor
R, out, _ = stream(smooth, readout=linear)                          # tanh's slope is at most one on any vector: a
assert R.cot[out.parts[0]].lo.c == -1 and ("light", "tanh") in R.premises    # near identity, its premises stated
rank = lambda E, seen, W, x0: E.mul(x0, E.mul(E.mul(W, E.one(("m",)), ("m",)), E.hom(seen["S"], 1, "pos"), ("n",)))
try:                                                                # x0 <W_l 1, relu S>: a gain of n^(1/2) on a
    stream(rank, readout=linear)                                    # vector that knows every draw, so no near
except Undecided:                                                   # identity (unproved, not found false)
    pass
else:
    raise AssertionError("a near identity of gain above one")
stream(relu, Q(-3, 4), proving=False, readout=linear)               # sizing an optimizer, a gain that is a number
thin = lambda E, seen, W, x0: E.mul(relu(E, seen, W, x0), E.one(size=-1))   # gives the near identity the prover has;
try:                                                                # one that is a form gives none, whatever its
    stream(thin, None, proving=False, readout=linear)               # constant
except Undecided:
    pass
else:
    raise AssertionError("a near identity from a form's constant")


def pooled(t, knows):
    """The noise of x0's cotangent where a readout w + u is pooled over n^t positions by data weights, after a scan
    of steps W_l relu(S) / n^(3/4): a near identity (times, if ``knows``, a scalar that knows u)."""
    G = Env({"n": 1, "m": 1, "l": 1, "d": 0, "t": t}, {"init:W": Q(-1, 2), "init:U": 0, "init:w": Q(-1, 2),
                                                        "init:u": Q(-1, 2), "s0:init": 0}, proving=True)
    W, w, u = (G.param(name, axes, trained=False) for name, axes in (("W", ("l", "n", "m")), ("w", ("n",)),
                                                                     ("u", ("n",))))
    x0 = G.mul(G.param("U", ("n", "d"), trained=False), G.data(("d", "t")), ("d",))
    tilt = G.mul(u, G.data(("n",)), ("n",)) if knows else G.one()
    out = G.scan(x0, lambda E, S: E.mul(E.mul(E.one(size=Q(-3, 4)), tilt), E.mul(
        E.slice(W, "l"), E.rename(E.hom(S, 1, "pos"), "n", "m"), ("m",))), "l")
    G.grad(G.forward(lambda E: E.hom(E.mul(E.mul(E.add(w, u), out, ("n",)), E.data(("t",)), ("t",)), 2)))
    return G.cot[x0].noise


kept = (frozenset({"w", "u"}), frozenset({"n"}))                    # the stream's cotangent is noise of the readout,
assert kept in pooled(0, False)                                     # position by position; the later steps keep it:
assert kept not in pooled(1, False)                                 # they know none of its draws. Not over growing
assert kept not in pooled(0, True)                                  # positions (one slice may gather every level),
R, out, _ = stream(even, readout=square)                            # nor steps that know one of the draws, nor with
assert not R.cot[out.parts[0]].noise                                # no near identity
assert "martingale" in (lambda R, out, _: R.cot[out.parts[0]].rests)(*stream(relu, readout=linear))  # as x0's does
R, out, _ = stream(lambda E, seen, W, x0: E.mul(x0.made[0], E.data(("d",)), ("d",)), 0, readout=square, start=1)
assert single(R.cot[out.parts[0].made[0]].up[None]).c == Q(3, 2)  # U read at every slice: its L cotangents add
R, out, _ = stream(relu, readout=square, trained=True)
assert single(out.parts[1].up["W"]).c == 0                          # W's first step at every slice is coherent
g, x = R.init(R.cot[R.params["W"]]), out.parts[0]
assert R.mul(g, R.rename(R.hom(R.mul(x, R.one(tag=NEGATIVE)), 1, "pos"), "n", "m")).lo is None    # the gradient
G = Env({"n": 1, "m": 1, "l": 1, "d": 0}, {"init:W": Q(-1, 2), "init:U": 0, "init:w": -2, "d:w": -2, "d:W": -1,
                                         "s0:init": 0, "s0:W": 0}, proving=True)
W, x0 = G.param("W", ("l", "n", "m")), G.mul(G.param("U", ("n", "d"), trained=False), G.data(("d",)), ("d",))
out = G.scan(x0, lambda E, S: E.mul(E.one(size=-1), E.mul(E.slice(W, "l"), E.rename(E.hom(S, 1, "pos"), "n", "m"),
                                                             ("m",))), "l")
G.grad(G.forward(lambda E: E.add(square(E, out), linear(E, out))))
assert single(G.cot[out].up["W"]).c == -3 and single(G.cot[x0].up["W"]).c == -1     # the steps' change of W turns
def centred(step):
    """The init exponent of the layer sum of a scan of ``step(env, P, S)``, P holding Gaussians A, B by l and V."""
    G = Env({"n": 1, "m": 1, "l": 1, "d": 0}, {"init:A": Q(-1, 2), "init:B": Q(-1, 2), "init:V": Q(-1, 2),
                                               "init:U": 0, "s0:init": 0}, proving=True)
    P = {name: G.param(name, ("l", "n", "m"), trained=False) for name in "AB"} | {
        "V": G.param("V", ("n", "m"), trained=False)}
    x0 = G.mul(G.param("U", ("n", "d"), trained=False), G.data(("d",)), ("d",))
    return single(G.scan(x0, lambda E, S: E.mul(E.one(size=-1), step(E, P, S)), "l").parts[1].up[None]).c


branch = lambda E, P, S: E.mul(E.slice(P, "l"), E.rename(E.hom(S, 1, "pos"), "n", "m"), ("m",))
ones = lambda E, X: E.mul(E.mul(X, E.one(("m",)), ("m",)), E.one(size=Q(-1, 2)))
assert centred(lambda E, P, S: E.add(branch(E, P["A"], S), branch(E, P["B"], S))) == Q(-1, 2)  # A_l u + B_l u: centred
assert centred(lambda E, P, S: E.mul(ones(E, E.slice(P["A"], "l")), ones(E, P["V"]))) == Q(-3, 2)  # (A_l 1) (V 1) too
tied = lambda E, P, S: E.mul(P["V"], E.rename(E.hom(S, 1, "pos"), "n", "m"), ("m",))     # the same V at every l
assert centred(lambda E, P, S: E.add(branch(E, P["A"], S), tied(E, P, S))) == 0            # adds coherently
mean = lambda E, P, S: ones(E, E.slice(P["A"], "l"))               # (A_l u) (A_l 1) has mean u.1 / n, not zero
assert centred(lambda E, P, S: E.mul(branch(E, P["A"], S), mean(E, P, S))) == Q(-1, 2)
assert centred(lambda E, P, S: E.mul(E.add(branch(E, P["A"], S), branch(E, P["B"], S)), mean(E, P, S))) == Q(-1, 2)
G = Env({"n": 1, "m": 1, "l": 1, "d": 0}, {"init:W": Q(-1, 2), "init:U": 0, "s0:init": 0}, proving=True)
W, z, seen = G.param("W", ("l", "n", "m"), trained=False), G.mul(G.param("U", ("n", "d"), trained=False),
                                                                 G.data(("d",)), ("d",)), {}
flip = G.hom(G.mul(z, G.one(tag=NEGATIVE)), 1, "pos")


def masked(E, S):
    if E is G:
        seen["S"], seen["step"] = E.mul(S, flip), E.hom(S, 0, "pos")
    return E.mul(E.one(size=-2), E.mul(E.slice(W, "l"), E.rename(E.hom(S, 1, "pos"), "n", "m"), ("m",)))


G.scan(G.hom(z, 1, "pos"), masked, "l")
assert seen["S"].lo is None                                         # S is relu(z) plus less: small where relu(-z) is
assert seen["step"].lo is None                                      # its step function is no Lipschitz image (unproved)
def block(E, seen, W, x0):
    seen["u"] = E.hom(seen["S"], 1, "pos")
    return E.mul(W, E.rename(seen["u"], "n", "m"), ("m",))


assert "martingale" in stream(block)[2]["u"].rests                  # relu(S)'s floor rests on the layers' martingale
NORMED = [("bounded", "scan"), ("delocalised", "gain block"), ("delocalised", "x^2 block"), ("steady", "1/rms block"),
          ("steady", "g")]
for name in (name for name in CASES if name.startswith("stack")):  # every first step in a stack is proved, on the
    for opt in ("sgd", "adam"):                                     # premise the scan states and, behind a norm,
        assert all(reports[name, opt]["maximal"].values()), (name, opt)     # the norm's and the bounded stream
        assert reports[name, opt]["premises"] == sorted(NORMED * ("norm" in name) + [("uniform", "scan")]), (name, opt)
assert reports["attention", "sgd"]["maximal"]["Wq"] is None         # proved at a site from a signal, but no onset
assert reports["wide then narrow", "adam"]["maximal"]["w"] is None  # an onset, but order one at a site by a bound
model, dims = CASES["relu"]
state = derive(model, OPTS["adam"], dims)[0]
for shift, verdict in (("d:", False), ("lr:", None)):               # changes below order one; an update below the
    smaller = check(model, OPTS["adam"], dims, {v: x - Q(v.startswith(shift), 2) for v, x in state.items()})
    assert all(m is verdict for m in smaller["maximal"].values()), (shift, smaller["maximal"])  # one the bounds use
weak = ("init:w", "d:w", "lr:w", "eps:W0", "eps:W1")               # a readout n^(-1/2) smaller: the hidden steps
smaller = check(model, OPTS["adam"], dims, {v: x - Q(v in weak, 2) for v, x in state.items()})    # are proved at
assert any(term == "W1" and v == 0 and proved for _, term, v, _, proved in smaller["sites"])    # order one inside,
assert not any(smaller["maximal"].values()), smaller["maximal"]    # and below it wherever order one is read
x, y, z, w, top = (var(name) for name in "xyzwW")                  # the finder's search, on sets drawn by hand
ends = [[y - 2, y * -1], [z * -1, z - 1]]                           # y is 2 or 0, z is 0 or 1
highest = lambda f, rows, ors: best(f, within(rows, ors)[:-1])       # with no point known to start from
slopes = [x - y - 1, x + y * 4 - Q(17, 2)]                          # x <= min(y + 1, 17/2 - 4 y) + min(z, 1 - z): the
rows = [f - bonus for f in slopes for bonus in (z, z * -1 + 1)]     # peak is nearer each group's worse end, and a
for ors in (ends, ends[::-1]):                                      # branch left on what its bound rested on must not
    assert highest(x, rows, ors)[0] == 1                            # skip the other end, whichever group splits first
rows = [x + z - y * Q(1, 4) - 2, y - z - Q(3, 2)]                   # with y = 2, z = 0 cannot hold: that too is why
assert highest(x, rows, ends)[0] == 2                               # the branch y = 2 ends below the best
rows = [x - y, x - w, y - 1, w - 1]                                 # x <= min(y, w) <= 1 with y or w zero: the best
assert highest(x, rows, [[y * -1, w * -1]])[0] == 0                 # point of the relaxation is not one of the set's
whole = [x - top, y - top]                                          # W = max(x, y): unbounded above in the relaxation
rows = [x - 1, y - 2, *whole]                                       # alone, and below in fact
assert highest(top, rows, [whole])[0] == 2 and highest(top * -1, rows, [whole]) == "unbounded"
assert highest(top, [(x - y) * 2, *rows], [whole])[0] == 2          # 2 x <= 2 y: W = y is the one kept (W = x: 1);
assert highest(top, [x - y - 1, y, *rows], [whole])[0] == 1         # x <= y + 1 drops neither (W = y: 0);
assert highest(top, [x - 1, x - top], [[x - top, x - 1 - top]])[0] == 1     # of W = x and W = x - 1, the first
A, B, C, D, half = x - 1, x * -1, y - x, y + x - 1, x * -1 + Q(1, 2)        # the checker of the search's proofs, on
table = {f.key(): f for f in (A, B, C, D, x - top, y - top)}        # 0 <= x <= 1, y <= min(x, 1 - x), W >= x, y
either = {0: {0: A, 1: B}, 1: {0: x - top, 1: y - top}, 2: {0: B, 1: A * -1}}       # where x is 1 or 0: y <= 0
by = lambda *pairs: ("bound", {f.key(): a for f, a in pairs})
ends = lambda one, nil: ("split", 0, {0: one, 1: nil})
one, nil = by((D, 1), (A, -1)), by((C, 1))                          # y is D - A, and A is zero where x = 1
assert gaps(y, 0, ends(one, nil), table, either, {}) == []
assert rejected(one, y, 0, table, either)                           # A weighted below zero where it is not zero
assert rejected(ends(by((D, Q(1, 2))), nil), y, 0, table, either)   # weights that do not add up to y
assert rejected(by((D, 1), (B, -1)), y, -1, table, either, {"x": Form(1)})  # -x weighted below zero where it is -1
assert rejected(ends(one, nil), y, Q(-1, 2), table, either)         # a value below what the branches show
assert rejected(("split", 0, {0: one}), y, 0, table, either)        # x = 0 left out,
assert rejected(ends(one, ("cut", by((B, 1))[1])), y, 0, table, either)     # or ruled out by x >= 0, which does not
assert gaps(y, 0, ends(one, ("cut", by((half, 1))[1])), table | {half.key(): half}, either, {}) == []   # x >= 1/2 does
at_one = {"x": Form(1)}                                             # where x = 1, -x is not zero: nothing to show
assert gaps(y, 0, ("split", 0, {0: by((D, 1))}), table, either, at_one) == []      # for it, but x - 1 is zero:
assert rejected(("split", 0, {}), y, 0, table, either, at_one)      # its branch is owed
(groups, face), = gaps(y, 0, ends(OPEN, nil), table, either, {})    # a part left open: the face x = 1, the group gone
assert set(groups) == {1, 2} and face["x"].key() == (1, ())         # (the branches after it are checked all the same)
assert rejected(ends(OPEN, by()), y, 0, table, either)
(groups, _), = gaps(y, 0, ("drop", 1, 1, 0, by((C, 1))[1], OPEN), table, either, {})       # y <= x: W = y only where
assert groups[1].keys() == {0}                                      # W = x; not the other way round, nor W = x
assert rejected(("drop", 1, 0, 1, by((C, -1))[1], OPEN), y, 0, table, either)       # where W = x; and x = 0 is not
assert rejected(("drop", 1, 0, 0, {}, OPEN), y, 0, table, either)   # dropped for 1 - x, which is above it but can
assert rejected(("drop", 2, 0, 1, {}, OPEN), y, 0, table, either)   # be above zero: not a row, even if a row has
assert rejected(("drop", 2, 0, 1, {}, OPEN), y, 0, table | {(A * -1).key(): B}, either)    # its name
assert rejected(by((half, 1)), half, 0, table, either)              # a row, a group or an alternative that the
made_up = ("split", 3, {}), ("drop", 1, 0, 2, {}, OPEN)             # proof makes up is none
assert all(rejected(proof, y, 0, table, either) for proof in made_up)
origin = dict.fromkeys("xyW", Q(0))
assert inside(origin, table, either) and not inside(origin | {"y": Q(1)}, table, either)    # y <= x fails,
halves = dict.fromkeys("xyW", Q(1, 2))
assert not inside(halves, table, either)                            # x is neither 1 nor 0
down = {"y": Q(-1)}                                                 # from the origin y falls for ever: -y has no
assert climbs(y * -1, origin, down, table, either)                  # maximum; x does not grow that way, nor does
assert not climbs(x, origin, down, table, either) and not climbs(y, origin, {"y": Q(1)}, table, either)     # y past
assert not climbs(top, origin, {"W": Q(1)}, table, either)          # y <= x, nor W off both x and y, nor anything
assert not any(climbs(y * -1, off, down, table, either) for off in (origin | {"y": Q(1)}, halves))  # from outside
rows = [f - bonus for f in slopes for bonus in (z, z * -1 + 1)]     # the search's answers go through it: a search
ors = [[y - 2, y * -1], [z * -1, z - 1]]                            # that leaves a branch for no reason
assert stopped(Program, "reason", lambda self: set(), lambda: highest(x, rows, ors))
rows = [x - y, x - w, y - 1, w - 1]                                 # one whose point is not at its value
assert stopped(Program, "keep", lambda self: None, lambda: highest(x, rows, [[y * -1, w * -1]]))
assert stopped(Program, "point", lambda self: {}, lambda: within([x * -1 + 1]))     # or not in the set (x >= 1),
start = within([x - 1, x * -1, y - 1, y * -1])                      # even when a point of it was known before
assert stopped(Program, "point", lambda self: {"x": Q(1), "y": Q(5)}, lambda: best(x, start))
ors = [[x - 1, y - 1]]                                              # x or y is 1, neither above it: not empty,
assert stopped(Program, "maximize", lambda self, f: Q(-1), lambda: within([], ors))        # whatever the search,
assert stopped(balance, "reduce", lambda f, solved: Form(1), lambda: within([], ors))      # the propagation


def lying(self, rows, plain=Program.__init__):
    plain(self, rows)
    self.empty = {}


assert stopped(Program, "__init__", lying, lambda: within([], ors))                 # or the linear program says;


def boundless(self, f, plain=Program.maximize):
    plain(self, f)
    return "unbounded"


assert stopped(Program, "maximize", boundless, lambda: highest(x, [x - 1], []))     # one that has no maximum where
assert within([x, x * -1 + Q(1, 2)]) is None                        # there is one; x <= 0 and x >= 1/2: no point
for rows, face in (([x - 1, x * -1], {}), ([x - 1, x * -1, y - 2], {"y": Form(2)})):
    loose = within(rows, [[x - y]])                                 # y = x in [0, 1]: a search whose face has lost
    groups, _, live = loose[2]                                      # that equation finds y without limit, one with
    try:                                                            # y = 2 for it finds 2: both are stopped, the
        best(y, (*loose[:2], (groups, face, live), *loose[3:]))     # point and the ray being checked on the set as
    except Unproved:                                                # given
        continue
    raise AssertionError(f"an answer on the face {face}")
rows = [x + y - 3, x - y * 4 - Q(1, 2), z - 1, z * -1 + 1]          # x <= min(3 - y, 1/2 + 4 y), y is 2 or 0, z is 1:
found = spans(rows, [[y - 2, y * -1]], "yxuz", nodes=1)             # the ends of y are found at once and those of x,
assert found == {"y": (0, 2), "x": (None, 1), "u": (None, None)}, found    # cut short, in a later round: y stays at
assert pinned(y, within(rows, [[y - 2]])) and not pinned(y, within(rows, [[y - 2, y * -1]]))    # neither, and z, of
knot = [[x * -1 - y * 2, x * -2], [x * -2, x + y - 2, y - x], [x - y * 2 - 1, y - x],       # one value, is not listed
        [x + y - 2, x - y * 2 - 1, x * -2]]
assert highest(x, [], knot)[0] == 0                                 # (a held variable set free again once gave 1)
try:                                                                # x and y can each be 1, not both: a trade-off
    balance.balance([x + y - 1, x - 1, y - 1], [("change", [("p", (x - 1,)), ("q", (y - 1,))])])
except Conflict:
    pass
else:
    raise AssertionError("a trade-off was resolved")
settled = settle([x + 3, x * -1 - 5, y - 1, y * -1 - 1], [], [(x,), (y,)])     # scales in [-5, -3] and [-1, 1] come as
point = within(*settled)[-1]                                        # near zero as they can: one to -3, then one to 0
assert (point["x"], point["y"]) == (-3, 0) and not spans(*settled, "xy"), point
bare = Env({})                                                      # a hypothesis is held at one of the forms that do
bare.scans.append(({None: "s"}, {None: (var("s"), Form(0))}))       # not hold it at itself: here at zero. With no such
assert [[a.key() for a in tie] for tie in problem(bare)[2]] == [[(var("s") * -1).key()]]    # form it is none
bare.scans[0] = {None: "s"}, {None: (var("s"),)}
try:
    problem(bare)
except Undecided:
    pass
else:
    raise AssertionError("a hypothesis held only at itself")


def over(swap):
    """A stack of matrices over the positions t, the step's product written either way round."""
    def model(E):
        x, y, c, m = E.data(("t", "d"), distinct=("t",)), E.data(), E.data(("t",)), E.hp("m")
        U, W, w = E.param("U", ("h", "d")), E.param("W", ("l", "h", "a")), E.param("w", ("h",))

        def block(E, S):
            pair = E.slice(W, "l"), E.rename(E.hom(S, 1, "pos", "relu"), "h", "a")
            return E.mul(m, E.mul(*pair[::-1 if swap else 1], ("a",), "W u"), why="m F")

        out = E.scan(E.mul(U, x, ("d",), "U x"), block, "l")
        f = E.own(E.mul(E.mul(w, out, ("h",), "readout"), c, ("t",), "pooled"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


ways = [derive(over(swap), OPTS["sgd"], ray("1/2") | {"t": 0}) for swap in (False, True)]   # a stream of two axes: its
assert ways[0] == ways[1] and not ways[0][2], ways                  # step may return them in either order, and the
real = [float(over(swap)(Real(ray("1/2") | {"t": 0}, ways[0][0], 4, 0, 0, {})).x) for swap in (False, True)]
assert real[0] == real[1], real                                     # network measured is the same one
stacked = Env(CASES["stack one L=n^1/2"][1])                        # the finder's set: along a scan the stream's init
stacked.forward(CASES["stack one L=n^1/2"][0])                      # part has gains of at most one, and can have one
held, _, ties = problem(stacked)
names, least = stacked.scans[0]
gains = [f - var(names[None]) for f in least[None] if f.t.get(names[None]) == 1]
assert gains and all(highest(gain, held, ties)[0] == 0 for gain in gains), gains
model, dims = SLOW["transformer L=n^1/2"]                           # a deep transformer: one point, shown to be the
state, _, free = derive(model, OPTS["adam"], dims)                  # only one in about a minute; the first steps of
report = check(model, OPTS["adam"], dims, state)                    # the attention and its gain are bounds, the others
assert not free and report["stable"] and all(report["kept"].values()), (free, report["kept"])       # are proved
assert {p for p, ok in report["maximal"].items() if ok} == {"E", "g2", "W1", "W2", "w"}, report["maximal"]
assert state["eps:Wq"] == state["eps:Wk"] == state["eps:Wv"] - Q(1, 2), state   # the queries' and keys' first
mean = check(SLOW["transformer mean L=n^1/2"][0], OPTS["adam"], dims, state)    # gradient is the readout's noise
firsts = {p for p, ok in mean["maximal"].items() if ok}             # against the values: half their count. Pooled by
assert firsts == {"E", "g1", "g2", "W1", "W2", "w", "Wv", "Wo"}, firsts     # equal weights, the values, their outputs
print("selfcheck passed")                                           # and the attention's gain are proved too
