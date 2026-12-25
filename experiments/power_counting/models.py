"""Small models and optimizers written in the calculus (data for the demo and the tests)."""

ACTS = {
    "relu": lambda E, z: E.hom(z, 1, "pos", "relu"),
    "z**2": lambda E, z: E.hom(z, 2, "abs", "square"),
    "z*z": lambda E, z: E.mul(z, z, why="z*z"),
    "|z|**2": lambda E, z: E.hom(E.hom(z, 1, "abs", "abs"), 2, "abs", "square"),
    "tanh": lambda E, z: E.trans(z, "odd", "tanh"),
}


def mlp(act):
    """A three-layer MLP with a square loss on one example."""
    def model(E):
        W0, W1, w = E.param("W0", ("h1", "d")), E.param("W1", ("h2", "h1")), E.param("w", ("h2",))
        x, y = E.data(("d",)), E.data()
        h1 = E.mul(W0, x, ("d",), "W0 x")
        h2 = E.mul(W1, ACTS[act](E, h1), ("h1",), "W1 x1")
        f = E.own(E.mul(w, ACTS[act](E, h2), ("h2",), "w x2"), "output")
        return E.hom(E.add(f, y, "f + y"), 2, "abs", "square loss")
    return model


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
