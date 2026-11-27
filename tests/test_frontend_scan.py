"""torch.roll, torch.cumsum and torch.cumprod through the frontend (`primitives.scan`, `primitives.spatial_transform`),
and token ids shifted or hashed over a fixed window: each traces with the graph-equals-model check and derives; a fixed
permutation, a scan over a fixed extent and a lookup of window ids derive as the model without them; what has no rule
is refused."""
import math
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, SGD, Graph, derive_for, format_table, parameterize
from tensor_engine.assumptions import WINDOW_IDS
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.graph import Dim
from tensor_engine.index_maps import POSITION_WISE, position_map
from tensor_engine.torch_model import Shape
from tensor_engine.tp.kappa import _sizes
from tensor_engine.tp.reference import limit_data
from tensor_engine.validate import _inputs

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
    assert (position_map(op) == POSITION_WISE) == all(isinstance(op.attrs["input_shape"][d], Dim) for d in dims)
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
    assert position_map(op) == POSITION_WISE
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


# ids computed from the tokens at a fixed window of positions: a shift (pad and slice) and n-gram hashes into the
# 11-row table (multiply-add, XOR of products), as Qwen3.8-Flash-Next's n-gram embedding
WINDOWS = {
    "shift": lambda t: F.pad(t, (1, 0))[:, :-1],
    "bigram": lambda t: (t * 7 + F.pad(t, (1, 0))[:, :-1] * 13) % 11,
    "trigram": lambda t: (t * 3 ^ F.pad(t, (1, 0), value=1)[:, :-1] * 5 ^ F.pad(t, (2, 0), value=1)[:, :-2] * 7) % 11,
}


@pytest.mark.parametrize("window", WINDOWS.values(), ids=WINDOWS)
def test_ids_from_a_window_of_tokens_derive_as_the_token_lookup(window):
    """The lookup reads the computed ids as fresh one-hot ids over its table (`WINDOW_IDS`): its input is the computed
    ids' node, its rules the token lookup's."""
    traced, rules = _rules(lambda width: _Ids(width, window), TOKENS, {"tokens": "BT"})
    assert WINDOW_IDS in traced.graph.stated
    assert list(traced.integer_inputs.values()) != ["tokens"]
    assert rules == _rules(lambda width: _Ids(width, lambda t: t), TOKENS, {"tokens": "BT"})[1]


class _Hashed(nn.Module):
    """A bigram hash with its multipliers in a buffer, read by ``lookup``."""

    def __init__(self, width, lookup):
        super().__init__()
        self.lookup = lookup
        self.register_buffer("multipliers", torch.tensor([7, 13]))
        self.embedding = nn.Embedding(11, width)
        self.out = nn.Linear(width, 11)

    def forward(self, tokens):
        shifted = F.pad(tokens, (1, 0))[:, :-1]
        return self.out(self.lookup(self, (tokens * self.multipliers[0] + shifted * self.multipliers[1]) % 11))


@pytest.mark.parametrize("lookup", [
    lambda self, ids: self.embedding(ids),
    lambda self, ids: F.embedding(ids, self.embedding.weight),
    lambda self, ids: self.embedding.weight[ids],
], ids=["module", "functional", "indexed"])
def test_every_lookup_form_reads_window_ids(lookup):
    traced, rules = _rules(lambda width: _Hashed(width, lookup), TOKENS, {"tokens": "BT"})
    assert WINDOW_IDS in traced.graph.stated
    assert rules == _rules(lambda width: _Ids(width, lambda t: t), TOKENS, {"tokens": "BT"})[1]


@pytest.mark.parametrize(("ids", "computed"), [
    (lambda t: 10 - t, False), (lambda t: -(t - 10), False),           # injective: distinct ids stay distinct
    (lambda t: torch.sub(t, 5, alpha=0), False), (lambda t: torch.fmod(t, 4), True),
    (lambda t: (t * 3 + 1) % 11, False), (lambda t: t & 6, True),          # 3 t + 1 permutes the 11 rows
    (lambda t: F.pad(t, (1, 0))[:, :-1].clamp(0, 8), True),                # a clamp keeps the shift's window
    (lambda t: t.clamp(0, 8), True), (lambda t: t.clamp_min(0), False),    # 11 ids onto 9; every id kept
], ids=["reversed", "negated", "alpha_zero", "fmod", "remainder", "mask", "clamped_shift", "clamp", "clamp_kept"])
def test_only_an_injective_relabelling_of_each_positions_own_id_is_the_token_law(ids, computed):
    traced = trace(lambda width: _Ids(width, ids), TOKENS, (8, 16), {"tokens": "BT"})
    assert (WINDOW_IDS in traced.graph.stated) == computed


class _Filled(_Ids):
    """`_Ids` with a fixed zero and an all-true mask in buffers, for fills of the ids."""

    def __init__(self, width, ids):
        super().__init__(width, ids)
        self.register_buffer("zero", torch.tensor(0))
        self.register_buffer("everywhere", torch.ones(1, 5, dtype=torch.bool))

    def forward(self, tokens):
        return self.out(self.embedding(self.ids(self, tokens)))


@pytest.mark.parametrize("ids", [lambda t: t * 0, lambda t: (t & 4) * 0 + 3, lambda t: t % 1, lambda t: t - t,
                                 lambda t: torch.rsub(t, 3, alpha=0), lambda t: (t * 2) % 2, lambda t: t.clamp(3, 3),
                                 lambda t: t.clamp(0, 0), lambda t: (t & 6).clamp_max(0), lambda t: (t % 4) // 4],
                         ids=["times_zero", "constant", "remainder_one", "difference_with_itself", "rsub_alpha_zero",
                              "even_remainder", "clamp_to_one", "clamp_to_zero", "masked_clamp", "remainder_divided"])
def test_ids_of_one_value_are_a_fixed_index_not_a_token_lookup(ids):
    """Every lookup reads one row (the map executed on every token id): a fixed index, not the uniform token law."""
    with pytest.raises(FrontendError, match="ids computed from token ids take one value: a lookup at a fixed index"):
        trace(lambda width: _Ids(width, ids), TOKENS, (8, 16), {"tokens": "BT"})


@pytest.mark.parametrize(("ids", "one"), [
    (lambda self, t: t.masked_fill(t >= self.zero, 3), True),
    (lambda self, t: t.masked_fill(self.everywhere, 3), True),
    (lambda self, t: torch.where(self.everywhere, t, 3), False),
    (lambda self, t: torch.where(t < self.zero, 3, t), False),
    (lambda self, t: t.where(t >= self.zero, 3), False)], ids=["at_every_id", "everywhere", "kept", "never", "method"])
def test_a_fill_taken_at_every_id_is_a_fixed_index_and_one_never_taken_the_ids(ids, one):
    """A fill whose condition (a fixed mask, or ids compared with a fixed integer) holds at every token id: one row; one
    that never holds: the token ids themselves."""
    build = lambda width: _Filled(width, ids)  # noqa: E731
    if one:
        with pytest.raises(FrontendError, match="ids computed from token ids take one value"):
            trace(build, TOKENS, (8, 16), {"tokens": "BT"})
    else:
        assert WINDOW_IDS not in trace(build, TOKENS, (8, 16), {"tokens": "BT"}).graph.stated


class _Growing(nn.Module):
    """The lookup of ``ids(self, tokens)`` in a table of ``table(rows)`` rows (default ``rows``), read by ``rows``
    positions; ``self.root`` holds isqrt(rows)."""

    def __init__(self, rows, ids, table=None):
        super().__init__()
        self.rows, self.ids = rows, ids
        self.register_buffer("root", torch.tensor(math.isqrt(rows)))
        self.embedding = nn.Embedding(table(rows) if table else rows, 8)
        self.out = nn.Linear(8, 11)

    def forward(self, tokens):
        return self.out(self.embedding(self.ids(self, tokens)))


def _growing_rules(ids, table, optimizer, rows=(16, 64)):
    """The rules of a `_Growing` lookup (its shape column dropped) traced at ``rows``, tokens below the least table."""
    least = table(rows[0]) if table else rows[0]
    traced = trace(lambda rows: _Growing(rows, ids, table), lambda m: (torch.randint(0, least, (2, m.rows)),), None,
                   {"tokens": "BT"}, axes={"rows": rows}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    return {name: replace(rule, shape=None) for name, rule in rules.items()}


PLAIN = lambda self, t: t  # noqa: E731


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("ids", [lambda self, t: t & 6, lambda self, t: t % 4, lambda self, t: t.clamp(0, 3)],
                         ids=["mask", "remainder", "clamp"])
def test_ids_of_a_fixed_support_read_a_growing_table_as_a_fixed_one(ids, optimizer):
    """With the table and its uses both growing, ids reaching a fixed set of rows (a mask, remainder or clamp) give
    every reached row a fixed share of the uses: the table's rules are the same lookup's of a fixed 11-row table, not
    the token ids' of the growing table (a 1 / rows share)."""
    fixed = lambda rows: 11  # noqa: E731
    assert _growing_rules(ids, None, optimizer) == _growing_rules(ids, fixed, optimizer)
    assert _growing_rules(PLAIN, None, optimizer) != _growing_rules(PLAIN, fixed, optimizer)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize(("ids", "reached"), [
    (lambda self, t: t % (self.rows // 2), lambda rows: rows // 2),       # a literal modulus differing between builds
    (lambda self, t: t % self.root, math.isqrt),                           # a buffer modulus sqrt(rows)
    (lambda self, t: t // 2, lambda rows: rows // 2)], ids=["literal", "buffer", "floor_division"])
def test_reached_rows_growing_with_the_builds_read_as_a_table_of_that_many(ids, reached, optimizer):
    """Ids reaching a number of rows read in each build (their exact count, e.g. a modulus growing with the table)
    derive as the token ids of a table of that many rows."""
    assert _growing_rules(ids, None, optimizer) == _growing_rules(PLAIN, reached, optimizer)


def test_equal_clamp_bounds_moving_with_the_builds_are_a_fixed_index():
    """clamp(rows // 8, rows // 8): one row at every build, though a different one."""
    with pytest.raises(FrontendError, match="ids computed from token ids take one value"):
        _growing_rules(lambda self, t: t.clamp(self.rows // 8, self.rows // 8), None, ADAM)


class _Sourced(nn.Module):
    """``ids(tokens)`` looked up in an 11-row table, beside a 3-row table looking the tokens up directly."""

    def __init__(self, width, ids):
        super().__init__()
        self.ids = ids
        self.direct, self.embedding, self.out = nn.Embedding(3, width), nn.Embedding(11, width), nn.Linear(width, 11)

    def forward(self, tokens):
        return self.out(self.direct(tokens) + self.embedding(self.ids(tokens)))


@pytest.mark.parametrize(("build", "ids", "tokens"), [
    (_Sourced, lambda t: t % 8, 3),                                        # the tokens' range is the 3-row table's
    (_Ids, lambda t: t & 6, 11),
    (_Ids, lambda t: F.pad(2 * t + 1, (1, 0))[:, :-1] & 1, 11)], ids=["sourced", "mask", "padded"])
def test_reached_rows_are_the_executed_map_on_the_token_range(build, ids, tokens):
    """The rows a lookup of computed ids reaches are its map executed on every token id (the pad id included), and
    the executor draws only those."""
    traced = trace(lambda width: build(width, ids), lambda m: (torch.randint(0, tokens, (2, 5)),), (8, 16),
                   {"tokens": "BT"})
    (computed,) = [t for t in traced.graph.tensors.values() if t.producer is None and t.rows is not None]
    executed = tuple(torch.unique(ids(torch.arange(tokens).reshape(-1, 1).expand(-1, 5))).tolist())
    assert {rows for _, rows in computed.rows.builds} == {executed}
    shape = Shape(traced.base_sizes, traced.ratios({"width": 8}), {})
    assert _inputs(traced.graph, shape, 64, 5)[computed.name].argmax(-1).unique().tolist() == list(executed)
    base = {d.name: d.base_size for d in traced.graph.dims.values()}
    assert int(limit_data(traced.graph, base)[0].max()) < len(executed) == _sizes(traced.graph, base)[0]


@pytest.mark.parametrize(("ids", "match"), [
    (lambda t: F.pad(t, (t.shape[1] // 2, 0))[:, :t.shape[1]], "a pad of token ids by amounts computed from runtime"),
    (lambda t: F.pad(t, (1, 0))[:, -5:], "a slice of window ids other than"),
    (lambda t: F.pad(t, (1, 0))[:, :5], "a slice of window ids other than"),
    (lambda t: F.pad(t, (1, 0)), "these ids' extents differ from the tokens'"),
    (lambda t: (t + torch.arange(t.shape[1])) % 11, "ids depending on the absolute position"),
    (lambda t: t.cumsum(1) % 11, "cumsum of a ids value is not supported"),
], ids=["runtime_pad", "start_from_the_end", "fixed_stop", "unaligned", "absolute_position", "prefix"])
def test_ids_from_a_growing_or_moving_window_are_refused(ids, match):
    """A window that grows or moves with the sequence extent, or ids not aligned with the tokens' positions."""
    with pytest.raises(FrontendError, match=match):
        trace(lambda width: _Ids(width, ids), TOKENS, (8, 16), {"tokens": "BT"})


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
