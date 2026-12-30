"""torch.roll, torch.cumsum and torch.cumprod through the frontend (`primitives.scan`, `primitives.spatial_transform`),
and token ids shifted or hashed over a fixed window: each traces with the graph-equals-model check and derives; a fixed
permutation, a scan over a fixed extent and a lookup of window ids derive as the model without them; what has no rule
is refused."""
import collections
import math
from fractions import Fraction
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, SGD, Graph, Mono, derive_for, format_table, parameterize
from tensor_engine.assumptions import SPREAD_IDS, WINDOW_IDS
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import FrontendError
from tensor_engine import frontend
from tensor_engine.frontend import trace
from tensor_engine.graph import Dim
from tensor_engine.index_maps import POSITION_WISE, position_map
from tensor_engine.torch_model import Shape
from tensor_engine.torch_ops import id_law, id_reads
from tensor_engine.tp.reference import limit_data
from tensor_engine.validate import _inputs
from tests.cached import cache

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


@cache
def _unscanned(sigmoid=False):
    """Solve the unrolled control once on its test worker, never during collection."""
    return _tokens(lambda h: torch.sigmoid(h) if sigmoid else h)[1]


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
    assert rules == _unscanned()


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
    assert rules == _unscanned(sigmoid=fn == "prod")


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
    # without a position label (the last position's features): the same fixed map
    assert derive(lambda h: h[:, -1].cumsum(-1)[:, None])[1] == derive(lambda h: h[:, -1][:, None])[1]


class _Ids(nn.Module):
    """The embedding of ``ids(tokens)``, beside the tokens' own (their 11 ids) unless ``direct`` is False, read out."""

    def __init__(self, width, ids, direct=True):
        super().__init__()
        self.ids = ids
        self.direct = nn.Embedding(11, width) if direct else None
        self.embedding, self.out = nn.Embedding(11, width), nn.Linear(width, 11)

    def forward(self, tokens):
        looked = self.embedding(self.ids(tokens))
        return self.out(looked if self.direct is None else looked + self.direct(tokens))


@cache
def _plain_lookup(direct=True):
    return _rules(lambda width: _Ids(width, lambda t: t, direct=direct), TOKENS, {"tokens": "BT"})[1]


def test_rolled_token_ids_derive_as_the_unrolled_model():
    """Shifted token ids (multi-token prediction's targets) keep their per-position law."""
    rolled = _rules(lambda width: _Ids(width, lambda t: torch.roll(t, -1, 1)), TOKENS, {"tokens": "BT"})[1]
    assert rolled == _plain_lookup()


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
    assert rules == _plain_lookup()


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
    assert rules == _plain_lookup(direct=False)


@pytest.mark.parametrize(("ids", "every"), [
    (lambda t: 10 - t, True), (lambda t: -(t - 10), True),             # injective: distinct ids stay distinct
    (lambda t: torch.sub(t, 5, alpha=0), True), (lambda t: torch.fmod(t, 4), False),
    (lambda t: (t * 3 + 1) % 11, True), (lambda t: t & 6, False),          # 3 t + 1 permutes the 11 rows
    (lambda t: F.pad(t, (1, 0))[:, :-1].clamp(0, 8), False),               # a clamp keeps the shift's window
    (lambda t: t.clamp(0, 8), False), (lambda t: t.clamp_min(0), True),    # 11 ids onto 9; every id kept
], ids=["reversed", "negated", "alpha_zero", "fmod", "remainder", "mask", "clamped_shift", "clamp", "clamp_kept"])
def test_only_an_injective_relabelling_of_each_positions_own_id_reaches_every_row(ids, every):
    """Computed ids state `WINDOW_IDS` (a bijection at the traced builds need not be one elsewhere); an injective map
    of each position's own id reaches every row, a many-to-one one fewer."""
    traced = trace(lambda width: _Ids(width, ids), TOKENS, (8, 16), {"tokens": "BT"})
    assert WINDOW_IDS in traced.graph.stated and (_computed(traced).ids.rows == 11) == every


class _Filled(_Ids):
    """`_Ids` with a fixed zero and an all-true mask in buffers, for fills of the ids."""

    def __init__(self, width, ids):
        super().__init__(width, ids)
        self.register_buffer("zero", torch.tensor(0))
        self.register_buffer("everywhere", torch.ones(1, 5, dtype=torch.bool))

    def forward(self, tokens):
        return self.out(self.direct(tokens) + self.embedding(self.ids(self, tokens)))


@pytest.mark.parametrize("ids", [lambda t: t * 0, lambda t: (t & 4) * 0 + 3, lambda t: t % 1, lambda t: t - t,
                                 lambda t: torch.rsub(t, 3, alpha=0), lambda t: (t * 2) % 2, lambda t: t.clamp(3, 3),
                                 lambda t: t.clamp(0, 0), lambda t: (t & 6).clamp_max(0), lambda t: (t % 4) // 4],
                         ids=["times_zero", "constant", "remainder_one", "difference_with_itself", "rsub_alpha_zero",
                              "even_remainder", "clamp_to_one", "clamp_to_zero", "masked_clamp", "remainder_divided"])
def test_ids_of_one_value_are_a_fixed_index_not_a_token_lookup(ids):
    """Every lookup reads one row (the map executed on every token id): a fixed index, not the uniform token law."""
    with pytest.raises(FrontendError, match="ids computed from token ids take one value: a lookup at a fixed index"):
        trace(lambda width: _Ids(width, ids), TOKENS, (8, 16), {"tokens": "BT"})


def test_a_fill_taken_at_every_id_is_a_fixed_index():
    """A fill whose condition (ids compared with a fixed integer) holds at every token id: one row."""
    with pytest.raises(FrontendError, match="ids computed from token ids take one value"):
        trace(lambda width: _Filled(width, lambda self, t: t.masked_fill(t >= self.zero, 3)), TOKENS, (8, 16),
              {"tokens": "BT"})


@pytest.mark.parametrize("ids", [lambda self, t: torch.where(t < self.zero, 3, t),
                                 lambda self, t: t.where(t >= self.zero, 3)], ids=["never", "method"])
def test_a_fill_never_taken_reads_every_row_under_its_buffer_premise(ids):
    """A fill whose condition never holds reaches every token row, read through the buffer it compares with: the
    token law's rows, `WINDOW_IDS` stated (the buffer held fixed)."""
    traced = trace(lambda width: _Filled(width, ids), TOKENS, (8, 16), {"tokens": "BT"})
    (computed,) = [t for t in traced.graph.tensors.values() if t.producer is None and t.ids is not None]
    assert computed.ids.count == computed.size and WINDOW_IDS in traced.graph.stated


class _Growing(nn.Module):
    """The lookup of ``ids(self, tokens)`` in a table of ``table(rows)`` rows (default ``rows``) beside the tokens' own
    (``rows`` ids), read by ``rows`` positions; ``self.root`` holds isqrt(rows)."""

    def __init__(self, rows, ids, table=None):
        super().__init__()
        self.rows, self.ids = rows, ids
        self.register_buffer("root", torch.tensor(math.isqrt(rows)))
        self.direct, self.embedding = nn.Embedding(rows, 8), nn.Embedding(table(rows) if table else rows, 8)
        self.out = nn.Linear(8, 11)

    def forward(self, tokens):
        return self.out(self.direct(tokens) + self.embedding(self.ids(self, tokens)))


def _growing_rules(ids, table, optimizer, rows=(16, 64)):
    """The rules of a `_Growing` lookup (its shape column dropped) traced at ``rows``, tokens below the least table."""
    least = min(rows[0], table(rows[0])) if table else rows[0]
    traced = trace(lambda rows: _Growing(rows, ids, table), lambda m: (torch.randint(0, least, (2, m.rows)),), None,
                   {"tokens": "BT"}, axes={"rows": rows}, objective=CROSS_ENTROPY)
    rules = parameterize(derive_for(traced.graph, optimizer), optimizer)
    return {name: replace(rule, shape=None) for name, rule in rules.items()}


PLAIN = lambda self, t: t  # noqa: E731
FIXED = lambda rows: 11  # noqa: E731


@cache
def _plain_rules(optimizer, table=None):
    return _growing_rules(PLAIN, table, optimizer)


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
@pytest.mark.parametrize("ids", [lambda self, t: t & 6, lambda self, t: t % 4, lambda self, t: t.clamp(0, 3)],
                         ids=["mask", "remainder", "clamp"])
def test_ids_of_a_fixed_support_read_a_growing_table_as_a_fixed_one(ids, optimizer):
    """With the table and its uses both growing, ids reaching a fixed set of rows (a mask, remainder or clamp) give
    every reached row a fixed share of the uses: the table's rules are the same lookup's of a fixed 11-row table, not
    the token ids' of the growing table (a 1 / rows share)."""
    assert _growing_rules(ids, None, optimizer) == _growing_rules(ids, FIXED, optimizer)
    assert _plain_rules(optimizer) != _plain_rules(optimizer, FIXED)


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
    """A lookup of computed ids reads the map executed on every token id: its law is the executed ids' frequencies
    over the traced positions (the pad id included), the executors draw them, and the shared token draws cover the
    tokens' own range."""
    traced = trace(lambda width: build(width, ids), lambda m: (torch.randint(0, tokens, (2, 5)),), (8, 16),
                   {"tokens": "BT"})
    (computed,) = [t for t in traced.graph.tensors.values() if t.producer is None and t.ids is not None]
    shape = Shape(traced.base_sizes, traced.ratios({"width": 8}), {})
    executed = ids(torch.arange(tokens).reshape(-1, 1).expand(-1, 5))
    rows = computed.dims[0].base_size
    law = torch.bincount(executed.flatten(), minlength=rows).double() / executed.numel()
    assert torch.allclose(id_law(computed, lambda d: shape.size(traced.graph, d.name)), law)
    drawn = _inputs(traced.graph, shape, 256, 5)[computed.name].argmax(-1)
    assert drawn.unique().tolist() == executed.unique().tolist()
    base = {d.name: d.base_size for d in traced.graph.dims.values()}
    assert int(limit_data(traced.graph, base)[0].max()) < tokens


def _computed(traced):
    (computed,) = [t for t in traced.graph.tensors.values() if t.producer is None and t.ids is not None]
    return computed


def test_first_step_reads_a_computed_lookup_through_its_map():
    """The first step's collision and columns of a lookup at t & 6 (11 token ids) are the executed map's: 4 rows at
    their frequencies, 7 inactive."""
    from tensor_engine.step_constants import Stat, StepContext, _input_stat
    from tensor_engine.torch_ops import Context
    from tensor_engine.use_kernels import Uses
    computed = _computed(trace(lambda width: _Ids(width, lambda t: t & 6), TOKENS, (8, 16), {"tokens": "BT"}))
    context = Context(size=lambda d: d.base_size, base_size=None, factor=lambda op: 1.0, init_scale=None,
                      multiplier=None, base_residuals=None, base_std={}, seq_len=5, position_extents={})
    sc = StepContext(context, batch=2, seq_len=5, tracked=frozenset())
    executed = torch.bincount(torch.arange(11) & 6, minlength=11).double() / 11
    assert _input_stat(computed, sc).rho_across == pytest.approx(float((executed ** 2).sum()))
    columns = sc.lookup_columns(computed, uses=10, delta=Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5))
    groups = collections.Counter(float(p) for p in executed if p > 0)       # one column per row law
    assert [c.count for c in columns] == [*groups.values(), int((executed == 0).sum())]
    assert [c.energy for c in columns[:-1]] == pytest.approx([10 * p for p in groups]) and columns[-1].energy == 0.0


def test_first_step_columns_group_rows_of_one_law():
    """A bijection's 11 rows share one law: one column group, as the token ids' own; a shift's pad row, read at the
    first position of each sequence whatever the tokens, is a group of its own with those reads fixed."""
    from tensor_engine.step_constants import Stat, StepContext
    from tensor_engine.torch_ops import Context
    from tensor_engine.use_kernels import Uses
    context = Context(size=lambda d: d.base_size, base_size=None, factor=lambda op: 1.0, init_scale=None,
                      multiplier=None, base_residuals=None, base_std={}, seq_len=5, position_extents={})
    sc = StepContext(context, batch=2, seq_len=5, tracked=frozenset())
    delta = Stat(1.0, uses=Uses(np.eye(5), 0.0), positions=5)
    reversed_ids = _computed(trace(lambda width: _Ids(width, lambda t: 10 - t), TOKENS, (8, 16), {"tokens": "BT"}))
    assert [c.count for c in sc.lookup_columns(reversed_ids, uses=10, delta=delta)] == [11, 0]
    padded = _computed(_mapped(lambda self, t: F.pad(t, (1, 0), value=11)[:, :-1], table=12))
    pad = sc.lookup_columns(padded, uses=10, delta=delta)
    assert [c.count for c in pad] == [11, 1, 0] and pad[1].energy == pytest.approx(2) and pad[1].active == 1.0


class _Mapped(nn.Module):
    """``ids(self, tokens)`` looked up in a ``table``-row table beside a ``direct``-row table looking up the tokens
    through ``view`` (0: none); ``self.big`` an int64 (1, 1) multiplier."""

    def __init__(self, width, ids, table=11, direct=11, view=lambda t: t):
        super().__init__()
        self.ids, self.view = ids, view
        self.register_buffer("big", torch.tensor([[3_000_000_007]]))
        self.register_buffer("five", torch.tensor(5))
        self.register_buffer("everywhere", torch.ones(1, 5, dtype=torch.bool))
        self.direct = nn.Embedding(direct, width) if direct else None
        self.embedding, self.out = nn.Embedding(table, width), nn.Linear(width, 11)

    def forward(self, tokens):
        looked = self.embedding(self.ids(self, tokens))
        return self.out(looked if self.direct is None else looked + self.direct(self.view(tokens)))


def _mapped(ids, tokens=11, **parts):
    return trace(lambda width: _Mapped(width, ids, **parts), lambda m: (torch.randint(0, tokens, (2, 5)),), (8, 16),
                 {"tokens": "BT"})


@pytest.mark.parametrize("ids", [
    lambda self, t: t.masked_fill(self.everywhere, 3),                    # a position-shaped mask: not a fixed scalar
    lambda self, t: (t * 7 + F.pad(t, (1, 0))[:, :-1] * 13) % 11,          # a bigram hash reaching every row
    lambda self, t: torch.where(F.pad(t, (1, 0))[:, :-1] < self.five, t, 0),   # a condition on the previous token
], ids=["position_mask", "hash", "predicate"])
def test_ids_not_enumerated_rest_on_the_spread_premise(ids):
    """Computed ids that are no map of one position's id and fixed scalars are read spread over the table, stated."""
    traced = _mapped(ids)
    assert SPREAD_IDS in traced.graph.stated
    assert not [t for t in traced.graph.tensors.values() if t.producer is None and t.ids is not None]


class _Dropped(nn.Module):
    """Labels looked up directly and, after a label drop drawn in the forward, in a table with a null class."""

    def __init__(self, width):
        super().__init__()
        self.labels, self.dropped = nn.Embedding(11, width), nn.Embedding(12, width)
        self.inp, self.out = nn.Linear(4, width), nn.Linear(width, 4)

    def forward(self, x, y):
        dropped = torch.where(torch.rand_like(y, dtype=torch.float) < 0.1, 11, y)
        return self.out(torch.relu(self.inp(x) + self.labels(y) + self.dropped(dropped)))


def test_ids_drawn_afresh_rest_on_the_spread_premise():
    """A label drop drawn in the forward is no map of the label: not enumerated, the premise stated."""
    traced = trace(_Dropped, lambda m: (torch.randn(2, 4), torch.randint(0, 11, (2,))), (8, 16), {"x": "BF", "y": "B"})
    assert SPREAD_IDS in traced.graph.stated and not any(t.ids for t in traced.graph.tensors.values())


def test_ids_of_tokens_no_table_reads_rest_on_the_spread_premise():
    """With only an 8-row table at tokens // 2 the tokens' range is not derived: no enumeration, the premise stated."""
    traced = _mapped(lambda self, t: t // 2, tokens=16, table=8, direct=0)
    assert SPREAD_IDS in traced.graph.stated and not any(t.ids for t in traced.graph.tensors.values())


def test_the_tokens_range_is_read_through_a_copy_of_them():
    """A 3-row table at tokens.clone() bounds the tokens: t % 8 reaches 3 rows."""
    computed = _computed(_mapped(lambda self, t: t % 8, tokens=3, direct=3, view=lambda t: t.clone()))
    assert computed.ids.rows == 3


def test_a_hash_capped_below_its_growing_table_is_refused():
    """(t + the previous t) % 2 reaches 2 rows over every pair of token ids of a growing table: the spread fails."""
    with pytest.raises(FrontendError, match="growing slower than the table's"):
        _growing_rules(lambda self, t: (t + F.pad(t, (1, 0))[:, :-1]) % 2, None, ADAM)


@pytest.mark.parametrize(("ids", "table"), [
    (lambda self, t: (t * 7 + F.pad(t, (1, 0))[:, :-1] * 13) % self.rows, None),
    (lambda self, t: t * self.rows + F.pad(t, (0, 1))[:, 1:], lambda rows: rows * rows)], ids=["hash", "lookahead"])
def test_a_hash_of_every_pair_spreads_over_its_growing_table(ids, table):
    """A bigram hash over the table's ids reaches Theta(table) rows, though a few may be missed; N t + the next token
    reaches all N^2 rows (offsets on both sides of the position): the premise holds."""
    assert SPREAD_IDS in trace(lambda rows: _Growing(rows, ids, table), lambda m: (torch.randint(0, 8, (2, m.rows)),),
                               None, {"tokens": "BT"}, axes={"rows": (8, 16)}, objective=CROSS_ENTROPY).graph.stated


def test_a_pad_row_is_counted_and_read_at_its_share_of_the_positions():
    """A pad id 11 past the 11 token rows, at the first of 5 positions: 12 rows reached, row 11 a fifth of the law."""
    computed = _computed(_mapped(lambda self, t: F.pad(t, (1, 0), value=11)[:, :-1], table=12))
    assert computed.ids.rows == 12
    assert float(id_law(computed, lambda d: d.base_size)[11]) == pytest.approx(1 / 5)


class _Directs(nn.Module):
    """Tokens looked up directly in tables of ``a`` and ``b`` rows."""

    def __init__(self, width, a, b):
        super().__init__()
        self.first, self.second, self.out = nn.Embedding(a, width), nn.Embedding(b, width), nn.Linear(width, 4)

    def forward(self, tokens):
        return self.out(self.first(tokens) + self.second(tokens))


@pytest.mark.parametrize(("a", "b", "even"), [(12, 4, True), (11, 4, False)], ids=["dividing", "uneven"])
def test_probe_tokens_fold_evenly_to_every_input_or_are_refused(a, b, even):
    """Direct tables of 12 and 4 rows read one draw over 12 ids (`limit_data`'s tokens reach past the small table's 4),
    folded evenly; of 11 and 4 the fold is uneven, so the TP probe refuses it."""
    traced = trace(lambda width: _Directs(width, a, b), lambda m: (torch.randint(0, b, (2, 5)),), (8, 16),
                   {"tokens": "BT"})
    base = {d.name: d.base_size for d in traced.graph.dims.values()}
    if even:
        assert b <= int(limit_data(traced.graph, base)[0].max()) < a
    else:
        with pytest.raises(ValueError, match="folds unevenly"):
            limit_data(traced.graph, base)


def test_reads_follow_the_executed_length():
    """A two-position shift padded with 11: at 5 positions two pad reads and the tokens' rows; at one position the pad
    alone, no token read (none subtracted below zero)."""
    computed = _computed(_mapped(lambda self, t: F.pad(t, (2, 0), value=11)[:, :-2], table=12))
    law, pads = id_reads(computed, lambda d: d.base_size)
    assert pads == {11: 2} and float(law.sum()) == pytest.approx(1.0)
    law, pads = id_reads(computed, lambda d: d.base_size, positions=1)
    assert pads == {11: 1} and float(law.sum()) == 0.0


class _TimeFirst(nn.Module):
    """``ids(tokens)`` of (positions, batch) token ids into an N^2-row table beside the tokens' own N rows."""

    def __init__(self, rows, ids):
        super().__init__()
        self.rows, self.ids = rows, ids
        self.direct, self.embedding = nn.Embedding(rows, 8), nn.Embedding(rows * rows, 8)
        self.out = nn.Linear(8, 11)

    def forward(self, tokens):
        return self.out(self.direct(tokens) + self.embedding(self.ids(self, tokens)))


def _builds(*axes, targets=()):
    """A builder's view of its builds (`frontend._Builder`): ``axes`` (name, base, pair, third), then ``targets``."""
    base = {name: b for name, b, *_ in axes}
    builds = SimpleNamespace(
        current_node="lookup", axes={name: (b, p, t) for name, b, p, t in axes},
        probe_points=[base, *({**base, name: p} for name, _, p, _ in axes),
                      *({**base, name: t} for name, _, p, t in axes if t != p)],
        third_builds={name: 1 + len(axes) + k if t != p else 1 + k for k, (name, _, p, t) in enumerate(axes)},
        targets=[(f"target {k}", point) for k, point in enumerate(targets)])
    builds.count_law = lambda counts: frontend._Builder.count_law(builds, counts)
    return builds


def test_a_reach_falling_behind_at_a_target_build_is_refused():
    """(N t + prev) % 1024 into N^2 rows: 64, 256, 1024 at N = 8, 16, 32 grow as the table, 1024 of 4096 at the checked
    target N = 64 do not."""
    builds = _builds(("rows", 8, 16, 32), targets=[{"rows": 64}])
    assert not frontend._Builder.grows_as(builds, [64, 256, 1024, 1024], [64, 256, 1024, 4096])


def test_a_reach_saturating_just_below_the_table_at_a_target_build_is_refused():
    """(N t + prev) % 3840 into N^2 rows: 3840 of 4096 rows at N = 64 is no N^2 law, though its log exponent rounds
    to 2."""
    builds = _builds(("rows", 8, 16, 32), targets=[{"rows": 64}])
    assert not frontend._Builder.grows_as(builds, [64, 256, 1024, 3840], [64, 256, 1024, 4096])


@pytest.mark.parametrize(("axes", "targets", "counts", "law"), [
    ((("rows", 12, 18, 27),), (), [9, 6, 4], None),                           # t % (108 // N): a decay to nothing
    ((("rows", 16, 32, 64), ("depth", 8, 8, 8)), (), [12, 10, 12, 9], (Mono(), 8)),     # a stationary axis
    ((("rows", 96, 128, 171),), (), [95, 127, 170], (Mono.of(rows=1), -1)),
    ((("rows", 2, 4, 8),), (), [32, 1024, 32768], (Mono.of(rows=5), 0)),
    ((("a", 4, 16, 64), ("b", 4, 16, 64)), ({"a": 8, "b": 8}, {"a": 16, "b": 16}), [4, 8, 8, 16, 16, 8, 16],
     (Mono.of(a=Fraction(1, 2), b=Fraction(1, 2)), 0))],
    ids=["pure_decay", "stationary", "offset", "fifth_power", "irrational_factors"])
def test_counts_are_fit_in_exact_arithmetic(axes, targets, counts, law):
    """b + a N^e in rationals at every build: a pure decay is refused, a stationary axis reads no growth, N - 1 is N's
    growth with b = -1, N^5 is past the offset search's exponents, sqrt(a b) is rational at (8, 8) and (16, 16) though
    each axis's factor is not."""
    builds = _builds(*axes, targets=targets)
    if law is None:
        with pytest.raises(FrontendError, match="no b \\+ a N\\^e exact"):
            frontend._Builder.exact_count(builds, counts)
    else:
        assert frontend._Builder.exact_count(builds, counts) == law


def test_a_lookahead_hash_of_time_first_tokens_spreads_over_its_table():
    """N t + the next token along positions held first: every pair, all N^2 rows (the trace's reading; the graph check
    is not this test's)."""
    traced = trace(lambda rows: _TimeFirst(rows, lambda self, t: self.rows * t + F.pad(t, (0, 0, 0, 1))[1:]),
                   lambda m: (torch.randint(0, 8, (6, 2)),), None, {"tokens": "TB"}, axes={"rows": (8, 16)},
                   objective=CROSS_ENTROPY, check=False)
    assert SPREAD_IDS in traced.graph.stated


def test_a_reach_saturating_at_the_third_build_is_refused():
    """(N t + the previous token) % 256 into N^2 rows reaches 64, 256, 256 at N = 8, 16, 32: not the table's growth."""
    with pytest.raises(FrontendError, match="growing slower than the table's"):
        _growing_rules(lambda self, t: (self.rows * t + F.pad(t, (1, 0))[:, :-1]) % 256, lambda rows: rows * rows,
                       ADAM, rows=(8, 16))


@pytest.mark.parametrize(("ids", "rows", "fixed"), [
    (lambda self, t: t % (8 + 64 // self.rows), (16, 32), True),           # 12, 10, 9 rows: Theta(1)
    (lambda self, t: t.clamp_min(1), (96, 128), False)], ids=["decaying_term", "rounded_third"])
def test_a_count_is_fit_at_the_builds_actual_sizes(ids, rows, fixed):
    """8 + 64 / N rows is Theta(1) (its term vanishes above 8); N - 1 at N = 96, 128, 171 (the third build rounded) is
    N's growth."""
    computed = _computed(trace(lambda rows: _Growing(rows, ids), lambda m: (torch.randint(0, 8, (2, 6)),), None,
                               {"tokens": "BT"}, axes={"rows": rows}, objective=CROSS_ENTROPY))
    assert computed.ids.count == (Mono() if fixed else computed.size)


@pytest.mark.parametrize("big", [torch.tensor([[3_000_000_007]]), torch.tensor(1_000_000_007, dtype=torch.int32)],
                         ids=["int64_buffer", "int32_wrap"])
def test_the_map_keeps_its_buffers_and_tokens_dtype(big):
    """int32 tokens times an int64 (1, 1) buffer promote to int64; times an int32 one they wrap: the law (the replay
    in the tokens' dtype) is the executed map's."""
    ids = lambda self, t: (t * self.big) % 11  # noqa: E731

    def build(width):
        model = _Mapped(width, ids)
        model.big = big
        return model
    traced = trace(build, lambda m: (torch.randint(0, 11, (2, 5), dtype=torch.int32),), (8, 16), {"tokens": "BT"})
    executed = ((torch.arange(11, dtype=torch.int32)[:, None] * big) % 11).reshape(11, -1)
    law = torch.bincount(executed[:, 0], minlength=11).double() / 11
    assert torch.allclose(id_law(_computed(traced), lambda d: d.base_size), law)


def test_reached_rows_at_an_untraced_size_replay_the_map():
    """t % 4 reaches its 4 rows at an untraced 64 (its law's); t % 32 reaches every row of tables of 8, 16, 32 rows,
    a linear law, and 32 of 64 at 64: refused there."""
    def computed(ids):
        return _computed(trace(lambda rows: _Growing(rows, ids), lambda m: (torch.randint(0, 8, (2, m.rows)),), None,
                               {"tokens": "BT"}, axes={"rows": (8, 16)}, objective=CROSS_ENTROPY))
    assert int((id_law(computed(lambda self, t: t % 4), lambda d: 64) > 0).sum()) == 4
    with pytest.raises(ValueError, match="its map reaches 32 rows at 64 token ids, off its count's law"):
        id_law(computed(lambda self, t: t % 32), lambda d: 64)
    kept = computed(lambda self, t: t.clamp(min=1))             # N - 1 rows: an offset law, replayed at 32 and 64
    assert [int((id_law(kept, lambda d: n) > 0).sum()) for n in (32, 64)] == [31, 63]


def test_a_hash_too_wide_to_enumerate_is_bounded_from_above():
    """A trigram hash over 256 to 4096 token ids: its D^3 bound grows faster than its table, the premise holds."""
    ids = lambda self, t: (t * 7 + F.pad(t, (1, 0))[:, :-1] * 13 + F.pad(t, (2, 0))[:, :-2] * 17) % self.rows  # noqa
    traced = trace(lambda rows: _Growing(rows, ids), lambda m: (torch.randint(0, 256, (2, 8)),), None,
                   {"tokens": "BT"}, axes={"rows": (256, 1024)}, objective=CROSS_ENTROPY)
    assert SPREAD_IDS in traced.graph.stated


def test_a_reached_row_count_projects_with_its_graph():
    """`Graph.along` maps the count's law with the dims': t // 2's rows grow as its table's."""
    traced = trace(lambda rows: _Growing(rows, lambda self, t: t // 2), lambda m: (torch.randint(0, 8, (2, m.rows)),),
                   None, {"tokens": "BT"}, axes={"rows": (8, 16)}, objective=CROSS_ENTROPY)
    computed = _computed(SimpleNamespace(graph=traced.graph.along({"rows": 1})))
    assert computed.ids.count == computed.size == Mono.of(t=1)


@pytest.mark.parametrize("ids", [lambda self, t: t % (self.rows // 2 + 1), lambda self, t: 1 + t % (self.rows - 1)],
                         ids=["half_and_one", "padding_row_kept"])
def test_a_count_off_its_power_law_by_a_fixed_offset_reads_its_power(ids):
    """N / 2 + 1 and N - 1 reached rows (N = 16, 64, 256): an exact a N^e + b at every build, read as N's growth."""
    assert _growing_rules(ids, None, ADAM) == _plain_rules(ADAM)


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception,
                   reason="limit: a count is read exactly at the traced builds only; 2^floor(log2 N) equals N at "
                          "dyadic probes (`_Builder.exact_count`)")
def test_a_count_differing_from_its_law_between_the_traced_builds_is_refused():
    with pytest.raises(FrontendError):
        _growing_rules(lambda self, t: t & ((1 << (self.rows.bit_length() - 1)) - 1), None, ADAM)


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
        trace(lambda width: _Ids(width, ids, direct=False), TOKENS, (8, 16), {"tokens": "BT"})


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
