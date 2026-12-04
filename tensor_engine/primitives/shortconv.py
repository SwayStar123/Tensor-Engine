"""shortconv: a short causal depthwise convolution over positions, y_t[c] = sum_{j<K} w[c, j] x_{t-j}[c] (zero padding).

Each channel mixes its own last K positions with its own K taps (Kimi Delta Attention's ShortConv on q, k, v with
K = 4; Mamba / Hyena / H3 short convolutions; RWKV's token shift is K = 2 with fixed taps). The parameter has dims
(*x.dims, kernel): a vector-like parameter (no input side) whose fan-in is the kernel K, so optimizers treat it as a
vector.

Theory (claims.SHORTCONV_WINDOW): a window sum over K taps. Random taps at init make it a CLT sum (sigma + K/2 + x,
whatever the inputs' correlation across positions); grown (aligned) taps a coherent one (sigma + K + x,
Cauchy-Schwarz). At a fixed K (every real kernel) both read sigma + x: the op passes its input's scale times its taps'.
Over a growing K each coherent reading of the taps' update or grown taps on the window (their tested input) states its
tested-use premise (`rules.tested_use_stated`, at the declared P_eff = 1), and each reading at `activation_alignment`
states `ACTIVATION_ALIGNMENT`. The input gradient is the transposed convolution, the same window sum over the next K
output gradients. The taps' gradient sums g_t x_{t-j} over positions; per position (the engine's convention,
`rules.param_activation`) its entries are g + x, like a gain's.
"""
from __future__ import annotations

import math
from fractions import Fraction

from ..objectives import CROSS_ENTROPY
from .. import certified, provenance, rulelang
from ..assumptions import ACTIVATION_ALIGNMENT, BACKWARD_ALIGNMENT, Stated
from ..capture import averaged
from ..crossover import BaseCount
from ..graph import DENSE, Dim, Graph, Tensor
from ..lipschitz import OpBound, least
from ..rulelang import (DX, G, NOTHING, X, Acting, And, Cat, Expr, If, Let, OnTestedInput, Ref, Str, Sum, Term, Under,
                        Var, claim, present_, str_eq)
from ..rulelang import semantics
from . import linear
from ..index_maps import IndexMap, Map
from .base import (first_order, PARAM, Dependence, OwnGains, Primitive, Sums, backward_sum, gradient_formed, product_sum, rescaled,
                   weight_gradient, weight_std, same_axes, use_positions)
from .base import ForwardSum

TAP_INDEPENDENCE = Stated(
    "tap independence",
    "a short convolution's random taps are independent of the windows they sum at init: exact for its input (the "
    "taps are drawn independently of the data and of earlier layers), and the gradient-independence approximation "
    "for the output gradients its backward sums (computed from a forward pass that used the taps)")

SIGMA, GROWN = linear.SIGMA, linear.GROWN
MU, TAPS, SHARE = Var("mu"), Var("kernel_size"), Var("share")


def window(sigma: Expr, x: Expr, term: int, taps: Expr = Ref("taps")) -> Expr:
    """claims.SHORTCONV_WINDOW's coherent (0) or CLT (1) term, for the tap count bound by `with_taps`."""
    return Term(claim("SHORTCONV_WINDOW", sigma=sigma, taps=taps, x=x), term)


def tested(sigma: Expr, taps: Expr = Ref("taps")) -> Expr:
    """The coherent term of taps built by the parameter's updates acting on their window, its tested input."""
    return OnTestedInput(window(sigma, X, 0, taps), fan_in=taps)


def aligned_window(coherent: Expr, clt: Expr) -> Expr:
    """``coherent`` if the activations contract aligned, else ``clt`` (`ACTIVATION_ALIGNMENT`)."""
    return Under((ACTIVATION_ALIGNMENT,), If(str_eq(Str("activation_alignment"), "aligned"), coherent, clt),
                 over=Ref("taps"))


def with_taps(rule: Expr) -> Expr:
    """``rule`` with the tap count bound once (an op without a kernel fails in every rule)."""
    return Let("taps", TAPS, rule)


# zero init: the grown taps are built from past windows, aligned with the current one; random taps: CLT
FORWARD = If(present_(SIGMA), window(SIGMA, X, 1, TAPS), tested(GROWN, TAPS))
# random taps on a change of the window: the CLT term for the part independent of the taps, and for the part built by
# backprop through them (`Propagation`, relative size ``share``) Cauchy-Schwarz, as a matrix by its operator norm
INIT_ON_CHANGE = Cat(window(SIGMA, DX, 1), If(present_(SHARE), window(SIGMA, Sum(DX, SHARE), 0), NOTHING))
DELTA = with_taps(Acting(
    Cat(If(present_(MU), aligned_window(tested(MU), window(MU, X, 1)), NOTHING),   # the taps' update on the window
        If(And(present_(DX), present_(SIGMA)), INIT_ON_CHANGE, NOTHING),
        If(And(present_(DX), present_(GROWN)), aligned_window(window(GROWN, DX, 0), window(GROWN, DX, 1)), NOTHING)),
    init=(1,), grown=(2,), decorrelates=True))
# the transposed convolution with the random taps: CLT (tap independence); `linear.GROWN_ACTS` (a grown part acts on
# the gradient in training or when it is the only part, backward alignment) is shared by linear, grouped and this rule
BACKWARD = with_taps(Cat(If(present_(SIGMA), Under((TAP_INDEPENDENCE,), window(SIGMA, G, 1), Ref("taps")), NOTHING),
                         If(linear.GROWN_ACTS, Under((BACKWARD_ALIGNMENT,), window(GROWN, G, 0), Ref("taps")), NOTHING)))


class ShortConv(Primitive):
    kind = "shortconv"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    affine = True

    def keeps_entries(self, op):
        return False

    def index_map(self, op):
        return IndexMap((Map("prefix"),), None)        # a causal window per position

    def vanishing_order(self, op, orders, n):
        """Per channel a tap-weighted sum over positions: at the first position its first tap times the input."""
        return None if op.param is None or op.param.zero_init else orders.of(op.inputs[0], n)

    def axis_links(self, op):
        rank = len(op.inputs[0].dims)                   # the weight (*x.dims, kernel)
        return same_axes(op, [0]) + [[("param", "out_dims", k), ("in", 0, k)] for k in range(rank)]

    builders = ("shortconv",)

    sums = Sums.DECLARED

    def forward_sums(self, op):
        return (ForwardSum("window", semantics.quantity(TAPS, op), False),)

    def sum_rule(self, op, d):
        """The window sum over the K taps (`product_sum`; claims.SHORTCONV_WINDOW: random taps CLT under
        `TAP_INDEPENDENCE`, zero-init taps grown, aligned) and its transpose over the next K output gradients
        (`backward_sum`); the taps' gradient over their uses (`weight_gradient`, P_eff the graph's positions)."""
        taps, term = semantics.quantity(TAPS, op), d.scales[op.param.name].trained + d.trained(op.inputs[0].name)
        assumes = () if op.param.zero_init else (TAP_INDEPENDENCE,)
        sums = (product_sum("window", term, op, d, assumes),)
        if gradient_formed(op, d, 0):
            sums += (backward_sum("window gradient", taps, d),)
        if op.param.trainable:
            sums += (weight_gradient(op, d, use_positions(op, d.graph)),)
        return sums

    def local_along(self, op, dim, index):
        return True                             # depthwise over a fixed window of positions

    @staticmethod
    def shortconv(graph: Graph, x: Tensor, kernel: Dim, name: str, zero_init: bool = False) -> Tensor:
        """Causal depthwise convolution of every channel of x over its last ``kernel`` positions (zero padding), with
        a parameter of dims (*x.dims, kernel)."""
        p = graph._param(name, x.dims + (kernel,), zero_init=zero_init)
        uses = graph._parameter_uses(x, x.dims, name=name)
        return graph._op(ShortConv.kind, (x,), x.dims, name, param=p, kernel=kernel, uses=uses)

    def capture_law(self, op, laws, scales):
        return averaged(laws[0])

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet("shortconv", forward=FORWARD, delta=DELTA, backward=(BACKWARD,),
                                param_activation=X)         # dw[c, j] = g_t[c] x_{t-j}[c] per position
    claims = rule_set.claims()

    def base_counts(self, op, graph):
        kernel = op.attrs["kernel"]
        return (BaseCount("taps", f"taps {kernel.name}", kernel.size, kernel.base_size),)

    def param_roles(self, op):
        return ("diag",) * (len(op.param.shape) - 1) + ("in",)      # per channel, its taps summed over the window

    def rescaling(self, op):
        return rescaled(op, {0: 1, PARAM: 1})  # a convolution: bilinear in x and the taps

    def carried(self, op):
        return op.inputs           # per channel

    def dependence(self, op):
        # random taps over a window: independent of it by TAP_INDEPENDENCE, whatever the window's dependence
        return Dependence()

    def own_gains(self, op):
        # the current position's tap carries its own component
        return OwnGains(lambda xs, y, a: (a.param(op),), "its other taps mix positions, which hold other tokens' rows")

    # ----- structural zeros: sum_j w_j x_{t-j} ---------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dw x1 + w0 dx

    def init_parity(self, op, xs, sweep):
        if op.param.name in sweep.out.zero:
            return xs[0]
        return provenance.par_mul(xs[0], provenance.source(op.param.name))   # odd in x and in the random taps

    def lipschitz(self, op, xs, weight, ctx):
        # R = max_c sqrt(K) ||w_c||_2 (the taps' rows norm): |y_t[c]| <= ||w_c|| ||x_{t-K+1..t}[c]|| <= R max |x|, and
        # sum_c y_t[c]^2 <= sum_c ||w_c||^2 sum_j x_{t-j}[c]^2 <= R^2 / K sum_j ||x_{t-j}||^2 <= R^2 C RMS(x)^2;
        # linear in w alike, with the taps' change
        x = xs[0]
        reach = least(x.size_in("rms"), x.size_in("max"))
        return OpBound(("rms",), (weight,), weight * reach, weight=reach, also={"max": weight * x.size_in("max")})

    def constants(self, op, step):
        from .dependence import zero_unless
        reached, nonzero = step.nonzero(0).clone(), step.nonzero(0)
        for j in range(1, step.w_shape[-1]):
            reached[:, j:] |= nonzero[:, :-j]
        return zero_unless(reached, step.out_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        return short_conv(xs[0], w)

    def predict(self, op, xs, ctx):
        """Random taps: E[y_t^2] = std^2 sum_{j <= min(t, K - 1)} E[x^2], averaged over positions; the correlation
        across positions is the input's (the same taps at every position)."""
        x, rho = xs[0]
        K, T = ctx.size(op.attrs["kernel"]), ctx.seq_len
        taps = sum(min(t + 1, K) for t in range(T)) / T
        return weight_std(op, ctx) * x * math.sqrt(taps), rho

    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import GradientLaw, StepRule, chi_mean, dense_columns, gaussian_read, sign_mean
        from .base import weight_std
        ctx, x = sc.ctx, xs[0]
        taps_max, T, batch = ctx.size(op.attrs["kernel"]), sc.seq_len, sc.batch
        # the window of position t holds c_t = min(t + 1, K) taps (zero padding); the input gradient's window (the
        # next K output gradients) holds the same counts mirrored. A position is one of the T windows
        counts = [min(t + 1, taps_max) for t in range(T)]
        taps = sum(counts) / T
        s = weight_std(op, ctx)
        # given a channel's taps (shared by all its positions) a Gaussian x gives a Gaussian output of variance
        # ||w||^2 ms_x at each position, ||w|| = s chi_c: E|y| = sqrt(2/pi) rms s mean_t E chi_{c_t}
        # (SHORTCONV_WINDOW at random taps)
        scale = s * math.sqrt(taps)
        abs_factor = sign_mean() * s * sum(chi_mean(c) for c in counts) / T

        def kurtosis(of):   # E y^4 = 3 s^4 ms^2 mean_t (c_t^2 + c_t (kurt - 1)): independent positions, Gaussian taps
            return 3.0 * sum(c * c + c * (of - 1.0) for c in counts) / T / taps ** 2

        def backward(g):    # the same window law read off a Gaussian g given the taps
            read = gaussian_read(sc, op.inputs[0], g)
            return (replace(read, rms=g.rms * scale, abs_mean=abs_factor * g.rms, kurt=kurtosis(3.0), share=0.0),)

        def gradient(g):
            # G[c, j] = Sum_{b, t >= j} delta_{t,c} x_{t-j,c}: tap j sums B (T - j) uses of the channel
            columns = tuple(dense_columns(1, batch * (T - j), x)[0] for j in range(taps_max) if T - j > 0)
            return GradientLaw(ctx.numel(op.output.dims), columns, ctx.multiplier(op), g, float(batch * T), False, x,
                               corr=sc.pair_correlation(x))
        # E|y| by x's law: a Gaussian's above; one magnitude's output is Gaussian over the taps, variance s^2 c_t
        # ms_x at position t; no other law's is derived (it needs the window's norm)
        known, atom = x.known_abs, x.atom or x.row_atom
        if math.isclose(x.kurt, 1.0):
            abs_mean = sign_mean() * s * sum(math.sqrt(c) for c in counts) / T * x.rms
        elif (math.isclose(x.kurt, 3.0) and atom is None and known is not None
              and math.isclose(known, sign_mean() * x.rms)):        # a Gaussian's kurtosis and E|x|, no atom
            abs_mean = abs_factor * x.rms
        else:
            abs_mean = None
        return StepRule(backward, abs_mean=abs_mean, gradient=gradient, kurt=kurtosis(x.kurt), inherit=True)

    def limit(self, op, model, xs, layer, name):
        """Bilinear in the input and the taps (a window sum over the fixed kernel, no growing dim summed)."""
        return model.tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output),
                                   name=name)

    def base_gain(self, op, ctx):
        """1/sqrt(base K): a window sum of unit inputs stays unit (CLT over the taps)."""
        return certified.product([(Fraction(ctx.base_size(op.attrs["kernel"])), Fraction(-1, 2))])

    # ----- the torch frontend --------------------------------------------------------------------------------------
    def traced(self):
        return (short_conv,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        x, w = args[0], args[1]
        if not isinstance(w, Value) or w.kind != "param":
            raise FrontendError(f"{node.name}: short_conv's weight must be a parameter used directly")
        if [a.role for a in x.axes[:2]] != ["batch", "pos"] or any(a.role != "feat" for a in x.axes[2:]):
            raise FrontendError(f"{node.name}: short_conv's input is a (batch, positions, *features) tensor")
        shapes = [tuple(params[w.param].shape) for params in builder.params]
        features = [tuple(r[node.args[0].name].shape[2:]) for r in builder.records]
        if any(s[:-1] != f for s, f in zip(shapes, features)):
            raise FrontendError(f"{node.name}: short_conv's weight {shapes[0]} is not (*features, kernel)")
        kernel = builder.dim(*(s[-1] for s in shapes))
        builder.record_param(w.param, builder.params[0][w.param])
        y = builder.g.shortconv(x.tensor, kernel, w.param, zero_init=builder.is_zero(w.param))
        feature_axes = tuple(i for i, axis in enumerate(x.axes) if axis.role == "feat")
        y.producer.attrs["uses"] = builder.parameter_uses(node.name, feature_axis=feature_axes)
        return Value(y, list(x.axes))

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase
        return ConformanceCase(
            conformance_graph, allowance=SMALL_SIZES, axes=("width",), optimizers=("adam", "muon"),
            kwargs=(("base", {"in": 16, "d": 64, "kernel": 4, "out": 16}), ("ratios", (1, 4, 16)), ("seq", 16),
                    ("batch", 1), ("seeds", 6)))


def conformance_graph() -> Graph:
    """A short convolution between two linear maps along width, as on KDA's q / k / v projections."""
    g = Graph()
    d_in, d, kernel, out = g.dim("in"), g.dim("d", width=1), g.dim("kernel"), g.dim("out")
    h = g.linear(g.input("x", d_in, encoding=DENSE), d, "W_in")
    y = g.act(g.shortconv(h, kernel, "conv"), "silu", "act")
    g.loss(g.linear(y, out, "W_out"), CROSS_ENTROPY)
    return g


# ----- the torch-level function (frontend: autowrapped where a model calls it; executor: `ShortConv.run`) ------------

def short_conv(x, weight):
    """y_t[c] = sum_{j<K} weight[c, j] x_{t-j}[c] with zero padding before the first position: x (B, T, *C), weight
    (*C, K) (tap j multiplies the input j positions back). Returns (B, T, *C)."""
    import torch
    import torch.nn.functional as F
    if torch.is_autocast_enabled(x.device.type) or x.dtype != weight.dtype:
        return _depthwise_conv1d(x, weight)     # autocast's conv1d dtype rule, and its dtype check
    # K shifted products in tap order: a depthwise conv1d runs one tiny convolution per channel (slow on CPU float64)
    T, taps = x.shape[1], weight.unbind(-1)
    y = x * taps[0]
    for j in range(1, min(len(taps), T)):
        y = y + F.pad(x[:, :T - j] * taps[j], (0, 0) * (x.dim() - 2) + (j, 0))
    return y


def _depthwise_conv1d(x, weight):
    """`short_conv` as a grouped conv1d (a cross-correlation over the left-padded input: its tap i reads
    x_{t - (K - 1 - i)})."""
    import torch.nn.functional as F
    B, T = x.shape[:2]
    channels, K = tuple(weight.shape[:-1]), weight.shape[-1]
    C = math.prod(channels)
    y = F.conv1d(F.pad(x.reshape(B, T, C).transpose(1, 2), (K - 1, 0)), weight.reshape(C, 1, K).flip(-1), groups=C)
    return y.transpose(1, 2).reshape(B, T, *channels)
