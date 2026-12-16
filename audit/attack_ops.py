"""Divisor inputs whose exact scale may look decided but not be attained. Usage: attack_ops.py NAME..."""
import sys

from tensor_engine import Graph, Mono
from tensor_engine.objectives import CROSS_ENTROPY

sys.path.insert(0, "audit")
from attack_lib import fields, ops, run, whatif  # noqa: E402


def _start(heads=False):
    g = Graph(seq=Mono.of(seq=1))
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    x = g.linear(g.input("tokens", vocab), d, "wte")
    return g, vocab, d, x


def _end(g, y, vocab, name="ln"):
    g.loss(g.linear(g.norm(y, name, gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def add_same():
    """norm(h + h): one tensor twice (correlated addends)."""
    g, vocab, d, x = _start()
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    return _end(g, g.add(h, h, "twice"), vocab)


def mean_grown():
    """norm over heads of the mean over a grown head_dim of zero-mean entries: CLT n^-1/2, not the entries' scale."""
    g, vocab, d, x = _start()
    heads, hd = g.dim("heads", width=1), g.dim("head_dim", width=1)
    h = g.linear(g.norm(x, "ln0", gain=False), (heads, hd), "W")
    m = g.feature_reduce(h, (hd,), (heads,), "m", "mean", (-1,), False)
    y = g.linear(g.norm(m, "ln", gain=False), vocab, "head")
    g.loss(y, CROSS_ENTROPY)
    return g


def sum_grown():
    """norm of the sum over a grown head_dim of zero-mean entries."""
    g, vocab, d, x = _start()
    heads, hd = g.dim("heads", width=1), g.dim("head_dim", width=1)
    h = g.linear(g.norm(x, "ln0", gain=False), (heads, hd), "W")
    m = g.feature_reduce(h, (hd,), (heads,), "m", "sum", (-1,), False)
    g.loss(g.linear(g.norm(m, "ln", gain=False), vocab, "head"), CROSS_ENTROPY)
    return g


def mul_relu():
    """norm(relu(h) * relu(h)): a product of correlated inputs."""
    g, vocab, d, x = _start()
    h = g.act(g.linear(g.norm(x, "ln0", gain=False), d, "W"), "relu", name="r")
    return _end(g, g.mul(h, h, "sq"), vocab)


def mul_tanh_sin():
    """norm(tanh(h) * sin(h)): a product of two odd functions of one input (nonzero mean)."""
    g, vocab, d, x = _start()
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    return _end(g, g.mul(g.act(h, "tanh", name="t"), g.act(h, "sin", name="s"), "prod"), vocab)


def bias_nonzero():
    """norm(h + b) with b drawn (not zero-init)."""
    g, vocab, d, x = _start()
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    return _end(g, g.bias(h, "b", zero_init=False), vocab)


def zero_linear_res():
    """norm(x + W0 a) with W0 zero-init (a linear, not a bias: no `passes`)."""
    g, vocab, d, x = _start()
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W0", zero_init=True)
    return _end(g, g.add(x, h, "res"), vocab)


def double_bias():
    """norm((x + b1) + b2), both zero-init: passes twice."""
    g, vocab, d, x = _start()
    y = g.bias(g.bias(x, "b1"), "b2")
    return _end(g, y, vocab)


def shared_bias():
    """b zero-init shared by two uses, one of them inside the divisor."""
    g, vocab, d, x = _start()
    h = g.bias(g.linear(g.norm(x, "ln0", gain=False), d, "W"), "b1")
    y = g.bias(x, "b2", param_name="b1")
    return _end(g, g.add(y, h, "res"), vocab)


def dropout_in():
    """norm(dropout(h))."""
    g, vocab, d, x = _start()
    h = g.linear(g.norm(x, "ln0", gain=False), d, "W")
    return _end(g, g.dropout(h, 0.5, "drop"), vocab)


def relu_only():
    """norm(relu(W a))."""
    g, vocab, d, x = _start()
    h = g.act(g.linear(g.norm(x, "ln0", gain=False), d, "W"), "relu", name="r")
    return _end(g, h, vocab)


def tied_sub():
    """norm(W a + W a') via shared weight on the same input: identical addends."""
    g, vocab, d, x = _start()
    a = g.norm(x, "ln0", gain=False)
    return _end(g, g.add(g.linear(a, d, "W1"), g.linear(a, d, "W2", shared="W1"), "s"), vocab)


GRAPHS = {k: v for k, v in dict(globals()).items() if callable(v) and not k.startswith("_")
          and k not in ("run", "ops", "fields", "whatif", "Graph", "Mono")}
if __name__ == "__main__":
    for name in sys.argv[1:] or GRAPHS:
        try:
            g = GRAPHS[name]()
        except Exception as e:
            print(f"[{name}] BUILD FAILED {type(e).__name__}: {e}")
            continue
        ops(g)
        out = run(name, GRAPHS[name])
        if out:
            fields(out[1])
            whatif(name, out[1])
