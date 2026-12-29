"""Cold hidden-diagonal differential: statistic and pooling layouts upstream of self scores."""
from dataclasses import replace
from types import SimpleNamespace

from tensor_engine import Graph, Mono
from tensor_engine.graph import Count, Reduction
from tensor_engine.primitives import norm


def reduction_sources(check, reject):
    """Call the same mask reader on labelled reductions and on deliberately inconsistent placements."""
    import torch

    g = Graph()
    d, e = g.dim("d", base_size=4), g.dim("e", base_size=8)
    block, one = g.dim("block", base_size=2), g.dim("one", base_size=1)
    pos, batch = Count(Mono(), 1), Count(g.batch, "batch")

    def mask(value):
        scores = g.contract(value, value, value.dims[-1], name="self_" + value.name)
        return scores, g.keymask(scores, "mask_" + value.name, "blocks", block=block)

    def norm_case(name, reduction, *, layout="default", placement=None, channel=None, kind="rms",
                  dim=d, invalid=None, bad_gain=None, **options):
        x = g.input("x_" + name, dim, encoding="dense")
        if invalid:
            y = g.norm(x, name, gain=bad_gain is not None)
            _, op = mask(y)
            if bad_gain is not None:
                y.producer.param = replace(y.producer.param, out_dims=(bad_gain,))
            y.producer.attrs.update(over=reduction, norm_kind=kind, channel_axis=channel)
        if layout != "default":
            x.layout = layout
        x.placement = placement
        if invalid:
            reject(op, invalid)
            return
        y = g.norm(x, name, gain=False, over=reduction, channel_axis=channel, kind=kind, **options)
        check(*mask(y), True)
        return y.producer

    v = g.input("values", e, encoding="dense")
    z = g.input("logits", e, encoding="dense")
    check(*mask(g.pool(v, z, block, "overlap", overlap=True, bias=False, out=d)), True)
    check(*mask(g.norm(v, "gain", kind="layer", channel_axis=2, over=Reduction((e,), (2,), rank=3))), True)
    normal = norm_case("default_eps", Reduction((d,), rank=2), default_eps=True)
    centred = norm_case("centred", Reduction((one,)), dim=one, kind="layer")
    # Compare the static operands with the shape- and dtype-dependent readings.
    assert norm.Norm().defn(centred).origins == ()
    assert norm.Norm().defn(normal).origins == (0,)
    # Runtime-only controls do not contribute to exponent branch coverage.
    assert norm._centred_single(centred, (2, 3, 1))
    assert not norm._centred_single(normal, (2, 4))
    assert norm._eps(normal, SimpleNamespace(dtype=torch.float32)) == torch.finfo(torch.float32).eps
    norm_case("clamped", Reduction((d,), rank=4), kind="l2", constant_gain=0.5, clamp=True)
    norm_case("many", Reduction((d,), rank=4), layout=("batch", Mono(), Mono(), d))
    norm_case("trailing", Reduction((d,)), layout=None, placement=("batch", d))
    norm_case("fixed", Reduction((d,), (1,), rank=2), layout=None, placement=("batch", d))
    norm_case("extra", Reduction((d,), (1,), rank=2), layout=None, placement=("batch", Mono(), d))
    norm_case("batch", Reduction((batch, pos, pos), (0, 1, 2), rank=4),
              layout=None, kind="layer", channel=3)
    norm_case("position", Reduction((pos,), (1,), rank=3), layout=None)
    norm_case("empty", Reduction(()), invalid="at least one")
    norm_case("bad_rank", Reduction((d,), rank=1), invalid="does not fit")
    norm_case("ambiguous", Reduction((d,)), layout=("batch", Mono(), Mono(), d), invalid="several runs")
    norm_case("bad_layout", Reduction((d,), (1,), rank=4), invalid="does not place")
    norm_case("no_batch", Reduction((d,), (0,), rank=2), layout=None, invalid="nothing places the batch")
    norm_case("missing", Reduction((d,), (1,), rank=2), layout=None, dim=(d, e), invalid="do not determine")
    norm_case("swap", Reduction((e,), (1,), rank=2), layout=None, invalid="in order")
    norm_case("wrong", Reduction((e,), (2,), rank=3), invalid="does not hold")
    norm_case("channel", Reduction((pos,), (1,), rank=3), layout=None, channel=2, invalid="unreduced channel")
    norm_case("gain_mismatch", Reduction((d,)), bad_gain=e, invalid="axes the gain")
