"""torch.roll, torch.cumsum and torch.cumprod through the frontend (`primitives.scan`, `primitives.spatial_transform`):
each traces with the graph-equals-model check and derives; a fixed permutation, and a scan over a fixed extent,
derive as the model without them; what has no rule is refused."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive_for, format_table, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace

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
], ids=["function", "keywords", "method", "features", "two_axes"])
def test_roll_derives_as_the_unrolled_model(body):
    """A roll permutes entries along position or feature axes exactly, so the derivation is the unrolled model's."""
    traced, rules = _tokens(body)
    (op,) = [op for op in traced.graph.ops if op.kind == "spatial_transform"]
    assert op.attrs["transform"][0] == "roll"
    assert rules == IDENTITY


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
    derivation is the model's without it."""
    traced, rules = _tokens(body)
    (op,) = [op for op in traced.graph.ops if op.kind == "scan"]
    assert (op.attrs["fn"], op.attrs["axis"], op.attrs["over"], op.attrs["size"].powers) == (fn, 1, None, ())
    unscanned = _tokens(lambda h: torch.sigmoid(h) if fn == "prod" else h)[1]
    assert rules == unscanned


def test_cumsum_over_a_fixed_feature_dim():
    """A fixed feature dim (a projection to 4 features) scanned: a fixed linear map of those features."""
    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.down = nn.Linear(width, 4)
            self.up = nn.Linear(4, width)

        def forward(self, x):
            return self.up(self.down(x).cumsum(-1))

    traced, _ = _rules(Model, lambda m: (torch.randn(2, 5, m.width),), {"x": "BTF"})
    (op,) = [op for op in traced.graph.ops if op.kind == "scan"]
    assert op.attrs["over"].base_size == 4 and not op.attrs["size"].powers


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


@pytest.mark.parametrize(("body", "match"), [
    (lambda self, x: torch.sigmoid(x).cumprod(1), "cumprod along an axis growing like .*: a product of a growing"),
    (lambda self, x: self.proj(x).cumsum(1), "prefix sum over a growing position count has reachable upstream "
                                             "trainable parameters proj.weight"),
], ids=["cumprod", "cumsum_after_parameter"])
def test_growing_positions_refused(body, match):
    with pytest.raises(FrontendError, match=match):
        trace(lambda rows: _Rows(rows, body), lambda m: (torch.randn(2, m.rows, 3),), widths=None,
              layouts={"x": "BTF"}, axes={"rows": (4, 8)}, check=True)
