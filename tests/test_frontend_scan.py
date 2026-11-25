"""torch.roll, torch.cumsum and torch.cumprod through the frontend (`primitives.scan`, `primitives.spatial_transform`):
each traces with the graph-equals-model check and derives; a fixed permutation, and a scan over a fixed extent,
derive as the model without them; what has no rule is refused."""
import pytest
import torch
from torch import nn

from tensor_engine import ADAM, Graph, derive_for, format_table, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.graph import Dim
from tensor_engine.primitives import of
from tensor_engine.primitives.base import POSITION_WISE

TOKENS = lambda m: (torch.randint(0, 11, (2, 5)),)  # noqa: E731
IMAGES = lambda m: (torch.randn(2, 3, 8, 8),)  # noqa: E731


class _Tokens(nn.Module):
    """``body(h)`` of an embedding, added back and read out."""

    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.embedding = nn.Embedding(11, width)
        self.proj = nn.Linear(width, width)
        self.out = nn.Linear(width, 11)

    def forward(self, tokens):
        h = self.embedding(tokens)
        return self.out(h + self.proj(self.body(h)))


class _Patches(nn.Module):
    """Swin's shifted windows' cyclic shift on a (B, H, W, C) layout: ``body`` rolls the normalised patches and rolls
    the update back."""

    def __init__(self, width, body):
        super().__init__()
        self.body = body
        self.patch = nn.Conv2d(3, width, 2, stride=2)
        self.norm = nn.LayerNorm(width)
        self.fc = nn.Linear(width, width)
        self.head = nn.Linear(width, 4)

    def forward(self, x):
        h = self.patch(x).permute(0, 2, 3, 1)
        shifted = self.body(self.norm(h), -1)
        h = h + self.body(self.fc(shifted), 1)
        return self.head(h.mean((1, 2)))


def _rules(build, example, layouts, **options):
    traced = trace(build, example, (8, 16), layouts, check=True, **options)
    return traced, format_table(parameterize(derive_for(traced.graph, ADAM), ADAM))


def _tokens(body):
    return _rules(lambda width: _Tokens(width, body), TOKENS, {"tokens": "BT"})


IDENTITY = _tokens(lambda h: h)[1]


@pytest.mark.parametrize("body", [
    lambda h: torch.roll(h, 1, 1),
    lambda h: torch.roll(h, shifts=(-1,), dims=(-2,)),
    lambda h: h.roll(1, 1),
    lambda h: h.roll(3, dims=-1),
    lambda h: torch.roll(h, (1, -2), (1, 2)),
    lambda h: torch.roll(h, 1, (1,)),
    lambda h: torch.roll(h, (1,), 1),
], ids=["function", "keywords", "method", "features", "two_axes", "int_shift_tuple_dims", "tuple_shift_int_dim"])
def test_roll_derives_as_the_unrolled_model(body):
    """A roll permutes entries along position or feature axes exactly, so the derivation is the unrolled model's; one
    along the features alone keeps every position's row (position-wise)."""
    traced, rules = _tokens(body)
    (op,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    _, shifts, dims = op.attrs["transform"]
    assert op.attrs["transform"][0] == "roll" and len(shifts) == len(dims)
    assert (of(op).position_map(op) == POSITION_WISE) == all(isinstance(op.attrs["input_shape"][d], Dim) for d in dims)
    assert rules == IDENTITY


def test_roll_of_the_batch_axis_is_refused_by_the_builder():
    graph = Graph()
    x = graph.input("x", graph.dim("feature"), encoding="dense")
    with pytest.raises(ValueError, match="rolled: a roll needs its input's physical shape and must not roll the batch"):
        graph.spatial_transform(x, "rolled", ("roll", (1,), (0,)), input_shape=("batch", 5, x.dims[0]))


def test_roll_on_a_channels_last_image():
    """Swin's cyclic shift: (B, H, W, C) rolled along H and W derives as the unshifted block."""
    traced, rules = _rules(lambda width: _Patches(width, lambda s, k: torch.roll(s, (k, k), (1, 2))), IMAGES,
                           {"x": "BCHW"})
    assert [op.attrs["transform"] for op in traced.graph.ops if op.kind == "spatial_transform"] == [
        ("roll", (-1, -1), (1, 2)), ("roll", (1, 1), (1, 2))]
    assert rules == _rules(lambda width: _Patches(width, lambda s, k: s), IMAGES, {"x": "BCHW"})[1]


@pytest.mark.parametrize(("body", "fn"), [
    (lambda h: torch.cumsum(h, dim=1), "sum"),
    (lambda h: h.cumsum(-2), "sum"),
    (lambda h: torch.cumprod(torch.sigmoid(h), 1), "prod"),
    (lambda h: torch.sigmoid(h).cumprod(dim=-2), "prod"),
], ids=["cumsum", "cumsum_method", "cumprod", "cumprod_method"])
def test_scan_over_fixed_positions_derives_as_the_unscanned_model(body, fn):
    """Over the fixed sequence a prefix sum (product of bounded factors) is a fixed linear (smooth) map: the
    derivation is the model's without it. The positions do not scale here, so this checks the scan reads no width (a
    scan read along the width, or a rule with a width gain, would change proj's and the embedding's rules) and that the
    frontend reads the scanned axis as the positions (tests/test_scan.py checks the rules against executed scans)."""
    traced, rules = _tokens(body)
    (op,) = [op for op in traced.graph.ops if op.kind == "scan"]
    assert (op.attrs["fn"], op.attrs["axis"], op.attrs["over"]) == (fn, 1, None)
    unscanned = _tokens(lambda h: torch.sigmoid(h) if fn == "prod" else h)[1]
    assert rules == unscanned


class _Bottleneck(nn.Module):
    """A projection to 4 fixed features, ``body`` applied to them, and back."""

    def __init__(self, width, body):
        super().__init__()
        self.width, self.body = width, body
        self.down = nn.Linear(width, 4)
        self.up = nn.Linear(4, width)

    def forward(self, x):
        return self.up(self.body(self.down(x)))


def test_cumsum_over_a_fixed_feature_dim_derives_as_the_unscanned_model():
    """A fixed feature dim (4 features beside the growing width) scanned: a fixed linear map of those features."""
    def derive(body):
        return _rules(lambda width: _Bottleneck(width, body), lambda m: (torch.randn(2, 5, m.width),), {"x": "BTF"},
                      objective=CROSS_ENTROPY)

    traced, rules = derive(lambda h: h.cumsum(-1))
    (op,) = [op for op in traced.graph.ops if op.kind == "scan"]
    assert op.attrs["over"].base_size == 4 and not op.attrs["over"].size.powers
    assert of(op).position_map(op) == POSITION_WISE
    assert rules == derive(lambda h: h)[1]


class _Ids(nn.Module):
    """The embedding of ``ids(tokens)``, read out."""

    def __init__(self, width, ids):
        super().__init__()
        self.ids = ids
        self.embedding = nn.Embedding(11, width)
        self.out = nn.Linear(width, 11)

    def forward(self, tokens):
        return self.out(self.embedding(self.ids(tokens)))


def test_rolled_token_ids_derive_as_the_unrolled_model():
    """Shifted token ids (multi-token prediction's targets) keep their per-position law."""
    rolled = _rules(lambda width: _Ids(width, lambda t: torch.roll(t, -1, 1)), TOKENS, {"tokens": "BT"})[1]
    assert rolled == _rules(lambda width: _Ids(width, lambda t: t), TOKENS, {"tokens": "BT"})[1]


class _Pair(nn.Module):
    """Two lookups of the same tokens, one of them rolled, multiplied: rolled and unrolled ids meet."""

    def __init__(self, width, ids=lambda t: torch.roll(t, -1, 1)):
        super().__init__()
        self.ids = ids
        self.e = nn.Embedding(11, width)
        self.f = nn.Embedding(11, width)
        self.out = nn.Linear(width, 11)

    def forward(self, tokens):
        return self.out(self.e(self.ids(tokens)) * self.f(tokens))


def test_rolled_ids_beside_their_unrolled_use_roll_the_lookup():
    """Both lookups read the same token ids; the rolled one's rows are rolled in the graph (not its ids input
    rebound to the rolled ids), so a roll the graph dropped would fail the check."""
    traced, rules = _rules(_Pair, TOKENS, {"tokens": "BT"})
    assert set(traced.integer_inputs.values()) == {"tokens"}
    (op,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    assert op.attrs["transform"] == ("roll", (-1,), (1,))
    assert op.inputs[0].producer.inputs[0].producer.param.name == "e.weight"


def test_twice_rolled_ids_compose():
    traced = _rules(lambda width: _Pair(width, lambda t: torch.roll(torch.roll(t, 1, 1), 2, 1)), TOKENS,
                    {"tokens": "BT"})[0]
    assert [op.attrs["transform"] for op in traced.graph.ops if op.kind == "spatial_transform"] == [
        ("roll", (1,), (1,)), ("roll", (2,), (1,))]


def test_rolled_ids_read_by_another_op_are_refused():
    with pytest.raises(FrontendError, match="rolled token ids are read only by an embedding lookup"):
        _rules(lambda width: _Pair(width, lambda t: torch.roll(t, -1, 1) + 0), TOKENS, {"tokens": "BT"})


@pytest.mark.parametrize(("body", "match"), [
    (lambda h: torch.roll(h, 1), "roll without dims rolls the flattened tensor"),
    (lambda h: torch.roll(h, 1, 0), "roll along the batch axis"),
    (lambda h: h.cumsum(-1), "cumsum along the growing feature dim .*: a readout's own init map"),
], ids=["no_dims", "batch", "growing_features"])
def test_refused(body, match):
    with pytest.raises(FrontendError, match=match):
        _tokens(body)


class _Rows(nn.Module):
    """A scan along a growing position axis (the rows of a (B, rows, F) input)."""

    def __init__(self, rows, body):
        super().__init__()
        self.rows, self.body = rows, body
        self.proj = nn.Linear(3, 3, bias=False)

    def forward(self, x):
        return self.body(self, x).mean(1).sum(1)


GROWING_SUM = "cumsum along positions growing like .*: its rows are maximally correlated"


@pytest.mark.parametrize(("body", "match"), [
    (lambda self, x: torch.sigmoid(x).cumprod(1), "cumprod along positions growing like .*: a product of a growing"),
    (lambda self, x: x.cumsum(1), GROWING_SUM),
    (lambda self, x: self.proj(x).cumsum(1), GROWING_SUM),
], ids=["cumprod", "cumsum", "cumsum_after_parameter"])
def test_growing_positions_refused(body, match):
    with pytest.raises(FrontendError, match=match):
        trace(lambda rows: _Rows(rows, body), lambda m: (torch.randn(2, m.rows, 3),), widths=None,
              layouts={"x": "BTF"}, axes={"rows": (4, 8)}, check=True)
