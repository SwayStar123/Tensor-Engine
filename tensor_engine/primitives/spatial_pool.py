"""Fixed-count spatial pooling: scale-preserving, with nonlinear max provenance."""
from .. import provenance, rules
from .base import passes
from .reshape import Reshape
from .position_mean import fixed_reduction_dims, reduction_shape


class SpatialPool(Reshape):
    kind = "spatial_pool"
    builders = ("spatial_pool",)

    claims = ()

    @staticmethod
    def spatial_pool(graph, x, name, config, input_shape=None, input_sizes=None):
        input_shape = reduction_shape(x, name, input_shape)
        reduced = fixed_reduction_dims(x, (2, 3), name, input_shape)
        if any(dim in x.dims for dim in reduced):
            raise ValueError(f"{name}: spatial_pool feature-axis reduction is not represented in output dimensions")
        if (len(input_shape) != 4 or input_shape[0] != "batch"
                or len(x.dims) != 1 or input_shape[1] != x.dims[0]):
            raise ValueError(f"{name}: spatial_pool unverified reduction layout for {x.name}; "
                             "requires canonical (batch, feature, height, width) axis roles")
        return graph._op(SpatialPool.kind, (x,), x.dims, name, spatial_pool=dict(config),
                         reduced_dims=reduced, input_shape=tuple(input_shape), input_sizes=tuple(input_sizes or ()))

    def keeps_entries(self, op):
        return False

    def forward(self, op, xs, p, ctx):
        return [xs[0]]

    def delta(self, op, xs, dxs, p, ctx):
        return rules._keep(dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return [g]

    def invariance(self, op, out, copies):
        return [passes(out)]

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0]) if "max" in op.attrs["spatial_pool"]["kind"] else xs[0]

    def run(self, op, xs, w, ctx):
        import torch.nn.functional as F

        config = dict(op.attrs["spatial_pool"])
        kind = config.pop("kind")
        functions = {"adaptive_avg": F.adaptive_avg_pool2d, "adaptive_max": F.adaptive_max_pool2d,
                     "avg": F.avg_pool2d, "max": F.max_pool2d}
        return functions[kind](xs[0], **config)

    def predict(self, op, xs, ctx):
        raise NotImplementedError(f"{op.output.name}: spatial pooling moment statistics are not implemented")

    def first_step(self, op, xs, y, sc):
        raise NotImplementedError(f"{op.output.name}: spatial pooling requires first-step gradient statistics")

    def limit(self, op, model, xs, layer, name):
        shape = op.attrs["input_shape"]
        if len(xs[0].axes) != 3 or xs[0].axes[:2] != ("B", "P"):
            raise NotImplementedError(f"{name}: spatial_pool requires canonical TP (batch, positions, features) layout")
        channel = shape[1]
        if channel != op.inputs[0].dims[0]:
            raise NotImplementedError(f"{name}: spatial_pool TP channel layout does not match its feature dimension")

        sizes = op.attrs["input_sizes"]
        if len(sizes) != 4:
            raise NotImplementedError(f"{name}: spatial_pool TP requires concrete physical input sizes")
        height, width = sizes[2:]

        def physical(value):
            batch, _, features = value.shape
            if height * width != value.shape[1]:
                raise ValueError(f"{name}: spatial_pool input has {value.shape[1]} positions, expected {height * width}")
            return value.transpose(1, 2).reshape(batch, features, height, width)

        def pool(value):
            pooled = self.run(op, [physical(value)], None, model.ctx)
            return pooled.flatten(2).transpose(1, 2)

        kind = op.attrs["spatial_pool"]["kind"]
        if "max" in kind and xs[0].value.lead is None:
            raise NotImplementedError(
                f"{name}: {kind} TP series requires a unique leading winner in every pooling window"
            )
        if "max" in kind:
            leading = xs[0].value.terms[xs[0].value.lead].coef
            leading_physical = physical(leading)
            config = dict(op.attrs["spatial_pool"])
            config.pop("kind")
            import torch
            import torch.nn.functional as F
            fn = F.adaptive_max_pool2d if kind == "adaptive_max" else F.max_pool2d
            maxima, indices = fn(leading_physical, return_indices=True, **config)
            for output_index in range(maxima.shape[2] * maxima.shape[3]):
                without_winner = leading_physical.flatten(2).clone()
                winner = indices.flatten(2)[:, :, output_index:output_index + 1]
                without_winner.scatter_(2, winner, -torch.inf)
                runner_up = fn(without_winner.reshape_as(leading_physical), **config).flatten(2)
                if bool((runner_up[:, :, output_index] == maxima.flatten(2)[:, :, output_index]).any()):
                    raise NotImplementedError(
                        f"{name}: {kind} TP series requires a unique leading winner in every pooling window"
                    )

        return model.smooth(pool, op, xs[0], model.act_axes(op.output.dims), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        raise NotImplementedError(
            f"{op.output.name}: spatial_pool fluctuation requires position covariance statistics"
        )

    def conformance_case(self):
        from ..validate import ConformanceCase
        return ConformanceCase(conformance_graph, kwargs=(("base", {"in": 16, "width": 32, "out": 8}),
                               ("seq", 4), ("batch", 2)))


def conformance_graph():
    from ..graph import Graph

    g = Graph()
    width = g.dim("width", width=1)
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), width, "W_in")
    spatial = g.reshape(h, h.dims, "spatial")
    spatial.producer.attrs.update(physical_shape=("batch", width, 2, 2), source_batch_axis=0)
    out = g.dim("out")
    for kind in ("avg", "max"):
        pooled = g.spatial_pool(spatial, kind + "_pool", {"kind": kind, "kernel_size": 2},
                                input_sizes=(2, 16, 2, 2))
        tokens = g.reshape(pooled, pooled.dims, kind + "_tokens")
        tokens.producer.attrs.update(physical_shape=("batch", 1, width), source_batch_axis=0)
        g.loss(g.linear(tokens, out, "W_" + kind))
    return g
