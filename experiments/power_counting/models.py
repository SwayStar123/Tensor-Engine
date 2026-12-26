"""Small models and optimizers written in the calculus (data for the demo and the tests)."""
from fractions import Fraction as Q

ACTS = {
    "relu": lambda E, z: E.hom(z, 1, "pos", "relu"),
    "z**2": lambda E, z: E.hom(z, 2, "abs", "square"),
    "z*z": lambda E, z: E.mul(z, z, why="z*z"),
    "|z|**2": lambda E, z: E.hom(E.hom(z, 1, "abs", "abs"), 2, "abs", "square"),
    "tanh": lambda E, z: E.trans(z, "tanh"),
    "softsign": lambda E, z: E.trans(z, "softsign"),
}


def mlp(act, readout=True):
    """A three-layer MLP with a square loss on one example; ``readout=False`` zero-initialises the readout."""
    def model(E):
        W0, W1, w = E.param("W0", ("h1", "d")), E.param("W1", ("h2", "h1")), E.param("w", ("h2",), init=readout)
        x, y = E.data(("d",)), E.data()
        h1 = E.mul(W0, x, ("d",), "W0 x")
        h2 = E.mul(W1, ACTS[act](E, h1), ("h1",), "W1 x1")
        f = E.own(E.mul(w, ACTS[act](E, h2), ("h2",), "w x2"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


def lora(E):
    """A frozen Gaussian W plus B A on a fixed input (A Gaussian, B zero), read by a frozen readout through tanh."""
    W, w = E.param("W", ("n", "m"), trained=False), E.param("w", ("n",), trained=False)
    A, B = E.param("A", ("r", "m")), E.param("B", ("n", "r"), init=False)
    x, y = E.data(("m",)), E.data()
    h = E.add(E.mul(W, x, ("m",), "W x"), E.mul(B, E.mul(A, x, ("m",), "A x"), ("r",), "B A x"), "W x + B A x")
    f = E.own(E.mul(w, E.trans(h, "tanh"), ("n",), "w tanh h"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def residual(E):
    """One residual block x1 + B relu(A x1) with a zero-initialised B, between a trained input layer and readout."""
    W0, w = E.param("W0", ("n", "d")), E.param("w", ("n",))
    A, B = E.param("A", ("k", "n")), E.param("B", ("n", "k"), init=False)
    x, y = E.data(("d",)), E.data()
    x1 = E.mul(W0, x, ("d",), "W0 x")
    branch = E.mul(B, E.hom(E.mul(A, x1, ("n",), "A x1"), 1, "pos", "relu"), ("k",), "B relu")
    f = E.own(E.mul(w, E.add(x1, branch, "x1 + branch"), ("n",), "w r"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def bilinear(E):
    """The inner product of two linear images of one input."""
    x, y = E.data(("d",)), E.data()
    left = E.mul(E.param("P", ("k", "d")), x, ("d",), "P x")
    f = E.own(E.mul(left, E.mul(E.param("Q", ("k", "d")), x, ("d",), "Q x"), ("k",), "dot"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def unit(E):
    """One hidden unit: the scalar w.x through relu, which is zero half of the time."""
    w, v = E.param("w", ("d",)), E.param("v", ())
    x, y = E.data(("d",)), E.data()
    f = E.own(E.mul(v, E.hom(E.mul(w, x, ("d",), "w x"), 1, "pos", "relu"), why="v relu"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def twice(E):
    """A readout of W x + V x + W x: a sum that meets one draw twice."""
    x, y = E.data(("d",)), E.data()
    a, b = E.mul(E.param("W", ("n", "d")), x, ("d",), "W x"), E.mul(E.param("V", ("n", "d")), x, ("d",), "V x")
    f = E.own(E.mul(E.param("w", ("n",)), E.add(E.add(a, b, "h"), a, "h + W x"), ("n",), "w h"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def attend(E, q, k, v):
    """The values v averaged over s by the softmax of scale q.k."""
    e = E.trans(E.mul(E.mul(q, k, ("k",), "q.k"), E.hp("scale"), why="logits"), "exp")
    p = E.mul(e, E.hom(E.sum(e, ("s",), "sum exp"), -1, why="1/sum"), why="softmax")
    return E.mul(p, v, ("s",), "p.v")


def attention(distinct=("s",)):
    """One attention head over s keys and a query, read by a linear readout; the keys are stated ``distinct``."""
    def model(E):
        xs, xq, y = E.data(("s", "d"), distinct=distinct), E.data(("d",)), E.data()
        q = E.mul(E.param("Wq", ("k", "d")), xq, ("d",), "Wq x")
        k = E.mul(E.param("Wk", ("k", "d")), xs, ("d",), "Wk xs")
        v = E.mul(E.param("Wv", ("v", "d")), xs, ("d",), "Wv xs")
        f = E.own(E.mul(E.param("w", ("v",)), attend(E, q, k, v), ("v",), "w o"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


def norm(E, x, gain, axis, why):
    """x / rms(x) over ``axis``, times a gain."""
    count = E.hom(E.sum(E.one((axis,)), (axis,), "count"), -1, why="1/count")
    mean = E.mul(E.sum(E.hom(x, 2, "abs", f"x^2 {why}"), (axis,), f"sum x^2 {why}"), count, why=f"mean {why}")
    return E.mul(E.mul(x, E.hom(mean, "-1/2", why=f"1/rms {why}"), why=f"x/rms {why}"), gain, why=f"gain {why}")


def block(E):
    """A pre-norm transformer block read at one query position: embedding, x + attention(norm x), x + MLP(norm x)."""
    xs, xq, y = E.data(("s", "i"), distinct=("s",)), E.data(("i",)), E.data()
    emb, g1, g2 = E.param("E", ("d", "i")), E.param("g1", ("d",), init="one"), E.param("g2", ("d",), init="one")
    x, keys = E.mul(emb, xq, ("i",), "E xq"), norm(E, E.mul(emb, xs, ("i",), "E xs"), g1, "d", "keys")
    q = E.mul(E.param("Wq", ("k", "d")), norm(E, x, g1, "d", "query"), ("d",), "Wq x")
    k = E.mul(E.param("Wk", ("k", "d")), keys, ("d",), "Wk xs")
    v = E.mul(E.param("Wv", ("v", "d")), keys, ("d",), "Wv xs")
    x = E.add(x, E.mul(E.param("Wo", ("d", "v")), attend(E, q, k, v), ("v",), "Wo a"), "x + attn")
    u = E.hom(E.mul(E.param("W1", ("h", "d")), norm(E, x, g2, "d", "mlp"), ("d",), "W1 x"), 1, "pos", "relu")
    x = E.add(x, E.mul(E.param("W2", ("d", "h")), u, ("h",), "W2 u"), "x + mlp")
    f = E.own(E.mul(E.param("w", ("d",)), x, ("d",), "readout"), "output")
    return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")


def stack(two, reordered=False, normed=False):
    """A residual stack x + m F_l(x) over the L slices along l, F_l(x) = W_l relu(x) (``two``: V_l relu(W_l x);
    ``normed``: of x / rms(x) times a gain g_l in place of x), between a trained input layer and readout;
    ``reordered`` declares the same model in another order."""
    decls = [("U", "hd", True), ("w", "h", True), ("W", "lbh" if two else "lha", True)]
    decls += [("V", "lhb", True)] * two + [("g", "lh", "one")] * normed

    def model(E):
        m, x, y = (E.hp("m"), E.data(("d",)), E.data()) if reordered else (None, None, None)
        made = {name: E.param(name, tuple(axes), init=init)
                for name, axes, init in (decls[::-1] if reordered else decls)}
        if not reordered:
            m, x, y = E.hp("m"), E.data(("d",)), E.data()

        def block(E, S):
            read = norm(E, S, E.slice(made["g"], "l"), "h", "block") if normed else S
            if two:
                u = E.hom(E.mul(E.slice(made["W"], "l"), read, ("h",), "W x"), 1, "pos", "relu")
                return E.mul(m, E.mul(E.slice(made["V"], "l"), u, ("b",), "V u"), why="m F")
            u = E.rename(E.hom(read, 1, "pos", "relu"), "h", "a")
            return E.mul(m, E.mul(E.slice(made["W"], "l"), u, ("a",), "W u"), why="m F")

        out = E.scan(E.mul(made["U"], x, ("d",), "U x"), block, "l")
        f = E.own(E.mul(made["w"], out, ("h",), "w x_L"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


def transformer(pool):
    """A pre-norm transformer over the positions t, its L layers one scan along l: each adds m attention(norm x),
    then m MLP(norm of that sum); the last stream is read out and pooled over the positions by the weights that
    ``pool`` makes."""
    def model(E):
        xs, c, y, m = E.data(("t", "i"), distinct=("t",)), pool(E), E.data(), E.hp("m")
        made = {name: E.param(name, tuple(axes), init=init) for name, axes, init in (
            ("E", "di", True), ("g1", "ld", "one"), ("g2", "ld", "one"), ("Wq", "lkd", True), ("Wk", "lkd", True),
            ("Wv", "lvd", True), ("Wo", "ldv", True), ("W1", "lhd", True), ("W2", "ldh", True), ("w", "d", True))}

        def layer(E, S):
            cut = lambda name: E.slice(made[name], "l")
            x = norm(E, S, cut("g1"), "d", "attn")
            q = E.mul(cut("Wq"), x, ("d",), "Wq x")
            k = E.rename(E.mul(cut("Wk"), x, ("d",), "Wk x"), "t", "s")
            v = E.rename(E.mul(cut("Wv"), x, ("d",), "Wv x"), "t", "s")
            attn = E.mul(m, E.mul(cut("Wo"), attend(E, q, k, v), ("v",), "Wo a"), why="m attn")
            u = E.mul(cut("W1"), norm(E, E.add(S, attn, "x + attn"), cut("g2"), "d", "mlp"), ("d",), "W1 x")
            return E.add(attn, E.mul(m, E.mul(cut("W2"), E.hom(u, 1, "pos", "relu"), ("h",), "W2 u"), why="m mlp"),
                         "attn + mlp")

        out = E.scan(E.mul(made["E"], xs, ("i",), "E x"), layer, "l")
        f = E.own(E.mul(E.mul(made["w"], out, ("d",), "readout"), c, ("t",), "pooled"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


def ray(rho):
    """Depth L = n^rho, every width n."""
    return {"h": 1, "a": 1, "b": 1, "d": 0, "l": Q(rho)}


MLP = {"h1": 1, "h2": 1, "d": 0}
CASES = {                                                           # every model with its sizes
    **{act: (mlp(act), MLP) for act in ACTS},
    "zero readout": (mlp("relu", readout=False), MLP),
    "lora r fixed": (lora, {"n": 1, "m": 1, "r": 0}),
    "lora r ~ n": (lora, {"n": 1, "m": 1, "r": 1}),
    "residual": (residual, {"n": 1, "k": 1, "d": 0}),
    "bilinear": (bilinear, {"k": 1, "d": 0}),
    "one unit": (unit, {"d": 1}),
    "one draw twice": (twice, {"n": 1, "d": 0}),
    "wide then narrow": (mlp("relu"), {"h1": 2, "h2": 1, "d": 0}),
    "narrow then wide": (mlp("relu"), {"h1": 1, "h2": 2, "d": 0}),
    "attention": (attention(), {"d": 1, "k": 1, "v": 1, "s": 0}),
    "block": (block, {"d": 1, "k": 1, "v": 1, "h": 1, "s": 0, "i": 0}),
    **{f"stack {kind} L=n^{rho}": (stack(kind != "one", normed=kind == "norm"), ray(rho))
       for kind in ("one", "two", "norm") for rho in ("1/2", "1")},      # "norm": two matrices behind a norm
}
REORDERED = {name: (stack("stack one" not in name, True, "norm" in name), dims) for name, (_, dims) in CASES.items()
             if "stack" in name}
POOLS = {"": lambda E: E.data(("t",)), " mean": lambda E: E.one(("t",))}       # weights of any signs, or equal ones
SLOW = {f"transformer{how} L=n^{rho}": (transformer(pool), dict.fromkeys("dkvh", 1) | dict.fromkeys("tsi", 0)
                                        | {"l": Q(rho)})
        for how, pool in POOLS.items() for rho in ("1/2", "1")}     # about a minute to derive each: run by name


def each(rule):
    """An optimizer that treats every parameter alone."""
    return lambda E, grads: {name: rule(E, name, g) for name, g in grads.items()}


def sgd(E, name, g):
    return E.mul(E.hp(f"lr:{name}"), g)


def adam(E, name, g):
    """Adam with its averages at their fixed point, lr g / (|g| + eps): a bounded odd map of g / eps."""
    return E.mul(E.hp(f"lr:{name}"), E.trans(E.mul(g, E.hom(E.hp(f"eps:{name}"), -1)), "softsign", f"eps:{name}"))


def adam_as_written(E, name, g):
    den = E.add(E.hom(E.hom(g, 2), "1/2"), E.hp(f"eps:{name}"), f"sqrt(v)+eps {name}")
    return E.mul(E.hp(f"lr:{name}"), E.mul(g, E.hom(den, -1)))


def adagrad(E, name, g):
    """Adagrad / RMSprop from the accumulator's initial value: lr g / sqrt(g^2 + acc0), a bounded odd map."""
    scaled = E.mul(g, E.hom(E.hp(f"acc0:{name}"), "-1/2"))
    return E.mul(E.hp(f"lr:{name}"), E.trans(scaled, "isru", f"acc0:{name}"))


def adadelta(E, name, g):
    """lr sqrt(acc + eps) g / sqrt(g^2 + eps), where acc is the running average of the squared step."""
    eps, acc = E.hp(f"eps:{name}"), E.hp(f"acc:{name}")
    size = E.hom(E.add(acc, eps, f"acc+eps {name}"), "1/2")
    step = E.mul(size, E.trans(E.mul(g, E.hom(eps, "-1/2")), "isru", f"eps:{name}"))
    E.add(acc, E.hom(step, 2), f"average {name}")                  # the average's fixed point balances its two terms
    return E.mul(E.hp(f"lr:{name}"), step)


def signsgd(E, name, g):
    return E.mul(E.hp(f"lr:{name}"), E.hom(g, 0, "odd"))


def adamw(E, name, g):
    """Adam with decoupled weight decay: decay and normalised gradient are summed, so they balance."""
    step = E.trans(E.mul(g, E.hom(E.hp(f"eps:{name}"), -1)), "softsign", f"eps:{name}")
    decay = E.mul(E.hp(f"wd:{name}"), E.total(E.params[name]))
    return E.mul(E.hp(f"lr:{name}"), E.add(step, decay, f"decay {name}"))


def clipped(rule):
    """``rule`` behind global-norm clipping: one threshold for all parameters."""
    def opt(E, grads):
        total = None
        for g in grads.values():
            square = E.mul(g, g, g.axes, "norm")
            total = square if total is None else E.add(total, square, "norm")
        clip = E.hp("clip")
        factor = E.mul(clip, E.hom(E.add(E.hom(total, "1/2"), clip, "norm+clip"), -1))
        return {name: rule(E, name, E.mul(g, factor)) for name, g in grads.items()}
    return opt


OPTS = {"sgd": each(sgd), "adam": each(adam), "adam as written": each(adam_as_written)}
PROGRAMS = {"adagrad": each(adagrad), "adadelta": each(adadelta), "signsgd": each(signsgd), "adamw": each(adamw),
            "clip-adam": clipped(adam), "clip-sgd": clipped(sgd)}
