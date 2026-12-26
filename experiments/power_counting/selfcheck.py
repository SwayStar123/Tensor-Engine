"""Regression for the calculus: one function spelled five ways gives one proved table, every model has one stable
table, and the checker refuses what is false (every plant below was once accepted)."""
from fractions import Fraction as Q

from balance import check, derive
from calculus import DEEP, NEGATIVE, SIGNAL, Env, Undecided, V, single, where
from lp import Form
from models import ACTS, CASES, OPTS, PROGRAMS, attention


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
        for verdict in ("stable", "maximal"):
            assert report[verdict], (act, opt, verdict)
        for verdict in ("kept", "onset", "balanced"):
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
                      ("an axis was summed twice", lambda: K.mul(w, K.data(("n",)), ("n", "n")))):
    try:
        call()
    except ValueError:
        continue
    raise AssertionError(refused)


F = Env({"v": 1, "d": 1, "s": 0, "t": 0}, {"init:W": Q(-1, 2)}, proving=True)
W, ones = F.param("W", ("d", "v"), trained=False), F.one(("s",))
tokens = lambda *more: F.data(("s", *more, "v"), distinct=("s",))


def reread(weights, vectors, summed=("s",), other=None, again=False):
    """<W^T c, the vectors> over v, where c is a function of W a (and of a second W a with ``again``), a being the
    vectors pooled over ``summed`` with the weights: given W a, W^T c is Gaussian only across a."""
    z = [F.mul(W, F.mul(weights, vectors, summed), ("v",)) for _ in range(1 + again)]
    c = F.trans(F.add(*z) if again else z[0], "sigmoid", "c")
    return F.mul(F.mul(W, c, ("d",)), other or vectors, ("v",))


mean = reread(ones, tokens())                                       # positive weights over distinct vectors: all but
assert "pooled" in mean.rests and "s" in mean.varies                # one combination of them lies across a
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
G = Env({"a": 1, "d": 1, "s": 0}, {f"init:{p}": Q(-1, 2) for p in "KNM"}, proving=True)
K, N, M = (G.param(p, tuple(axes), trained=False) for p, axes in (("K", "ad"), ("N", "ads"), ("M", "as")))
image = G.mul(G.mul(K, G.hom(N, 1), ("d",)), G.hom(M, 1), ("a", "s"), "site")   # K's image of |N| |M|, which meet
assert "linear" in image.rests and ("delocalised", "site") in G.premises   # entry by entry: a premise, and it stays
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
print("selfcheck passed")
