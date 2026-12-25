from tensor_engine.defn import rules, term
from tensor_engine.primitives import of
from tensor_engine.graph import DENSE, Graph
from tensor_engine.errors import DerivationError
def rd(tag, t):
    try:
        r = rules.read(t)
        print("OK  ", tag, type(t).__name__, "transfer" if r.transfer is not None else "build")
    except Exception as e:
        print("FAIL", tag, type(e).__name__, str(e).replace("\n", " | ")[:260])
def conv(tag, spatial, grouped=None):
    g = Graph()
    cin, cout, k = g.dim("cin", width=1), g.dim("cout", width=1), g.dim("k")
    if grouped is None:
        x = g.input("x", cin, encoding=DENSE)
        y = g.conv(x, cout, k, "W")
    else:
        grp, inp, opg = g.dim("groups", width=1), g.dim("inp"), g.dim("opg")
        x = g.input("x", (grp, inp), encoding=DENSE)
        y = g.grouped_conv(x, grp, opg, inp, k, "W")
    op = y.producer
    if spatial:
        op.attrs["spatial"] = spatial
    try:
        rd(tag, of(op).defn(op).out)
    except Exception as e:
        print("FAIL(defn)", tag, type(e).__name__, str(e)[:200])
conv("conv graph-API (no geometry)", None)
conv("conv1d k3", {"kernel_size": (3,)})
conv("conv1d k3 s2 p1 d2", {"kernel_size": (3,), "stride": (2,), "padding": (1,), "dilation": (2,)})
conv("conv2d 3x3 same", {"kernel_size": (3, 3), "padding": "same"})
conv("conv2d 3x3 s2 p1", {"kernel_size": (3, 3), "stride": (2, 2), "padding": (1, 1)})
conv("conv2d reflect pad", {"kernel_size": (3, 3), "padding_mode": "reflect", "pre_padding": (1, 1, 1, 1)})
conv("conv2d circular pad", {"kernel_size": (3, 3), "padding_mode": "circular", "pre_padding": (1, 1, 1, 1)})
conv("conv3d 3x3x3 p1", {"kernel_size": (3, 3, 3), "padding": (1, 1, 1)})
conv("grouped conv2d", {"kernel_size": (3, 3), "padding": (1, 1)}, grouped=True)
conv("grouped conv graph-API", None, grouped=True)

# hand-built recurrences
B, P = term.B, term.P
f = term.Label("f", term.FEATURE)
def rec(tag, shapes, step, state=(B, f), out=(B, P, f)):
    args = tuple(term.Input((B, P, *s), i) for i, s in enumerate(shapes))
    try:
        rd(tag, term.recurrence(args, state, out, None, step, "memory"))
    except Exception as e:
        print("FAIL(build)", tag, type(e).__name__, str(e)[:200])
def cumsum(s, x):
    n = term.co("add", s, x)
    return n, n
def ema(s, a, x):     # associative affine scan h = a h + x
    n = term.co("add", term.co("mul", a, s), x)
    return n, n
def cumprod(s, x):
    n = term.co("mul", s, x)
    return n, n
def gru_like(s, z, c):   # h = (1 - z) h + z c
    n = term.co("add", term.co("sub", s, term.co("mul", z, s)), term.co("mul", z, c))
    return n, n
def lstm_like(s, fg, ig, c, og):   # c = f c + i g ; h = o tanh(c)
    n = term.co("add", term.co("mul", fg, s), term.co("mul", ig, c))
    return n, term.co("mul", og, term.co("tanh", n))
rec("Rec cumsum", [(f,)], cumsum)
rec("Rec affine scan (EMA / assoc.)", [(f,), (f,)], ema)
rec("Rec cumprod (state from 0)", [(f,)], cumprod)
rec("Rec GRU-like gated state", [(f,), (f,)], gru_like)
rec("Rec LSTM-like cell", [(f,)] * 4, lstm_like)
