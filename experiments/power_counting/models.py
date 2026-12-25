"""Small models and optimizers written in the calculus (data for the demo and the tests)."""

ACTS = {
    "relu": lambda E, z: E.hom(z, 1, "pos", "relu"),
    "z**2": lambda E, z: E.hom(z, 2, "abs", "square"),
    "z*z": lambda E, z: E.mul(z, z, why="z*z"),
    "|z|**2": lambda E, z: E.hom(E.hom(z, 1, "abs", "abs"), 2, "abs", "square"),
    "tanh": lambda E, z: E.trans(z, "odd", "tanh"),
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
    f = E.own(E.mul(w, E.trans(h, "odd", "tanh"), ("n",), "w tanh h"), "output")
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


def attention(scale=None):
    """One attention head over s keys and a query, read by a linear readout; ``scale`` fixes the logits' exponent."""
    def model(E):
        xs, xq, y = E.data(("s", "d"), distinct=("s",)), E.data(("d",)), E.data()
        q = E.mul(E.param("Wq", ("k", "d")), xq, ("d",), "Wq x")
        k = E.mul(E.param("Wk", ("k", "d")), xs, ("d",), "Wk xs")
        v = E.mul(E.param("Wv", ("v", "d")), xs, ("d",), "Wv xs")
        z = E.mul(E.mul(q, k, ("k",), "q.k"), E.hp("scale") if scale is None else E.one(size=scale), why="logits")
        e = E.trans(z, "pos", "exp")
        p = E.mul(e, E.hom(E.sum(e, ("s",), "sum exp"), -1, why="1/sum"), why="softmax")
        f = E.own(E.mul(E.param("w", ("v",)), E.mul(p, v, ("s",), "p.v"), ("v",), "w o"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


MLP = {"h1": 1, "h2": 1, "d": 0}
CASES = {                                                           # every model with its sizes
    **{act: (mlp(act), MLP) for act in ACTS},
    "zero readout": (mlp("relu", readout=False), MLP),
    "lora r fixed": (lora, {"n": 1, "m": 1, "r": 0}),
    "lora r ~ n": (lora, {"n": 1, "m": 1, "r": 1}),
    "residual": (residual, {"n": 1, "k": 1, "d": 0}),
    "attention": (attention(), {"d": 1, "k": 1, "v": 1, "s": 0}),
}


def each(rule):
    """An optimizer that treats every parameter alone."""
    return lambda E, grads: {name: rule(E, name, g) for name, g in grads.items()}


def sgd(E, name, g):
    return E.mul(E.hp(f"lr:{name}"), g)


def adam(E, name, g):
    """Adam with its averages at their fixed point, lr g / (|g| + eps): a bounded odd map of g / eps."""
    return E.mul(E.hp(f"lr:{name}"), E.trans(E.mul(g, E.hom(E.hp(f"eps:{name}"), -1)), "odd", f"eps:{name}"))


def adam_as_written(E, name, g):
    den = E.add(E.hom(E.hom(g, 2), "1/2"), E.hp(f"eps:{name}"), f"sqrt(v)+eps {name}")
    return E.mul(E.hp(f"lr:{name}"), E.mul(g, E.hom(den, -1)))


OPTS = {"sgd": each(sgd), "adam": each(adam), "adam as written": each(adam_as_written)}
