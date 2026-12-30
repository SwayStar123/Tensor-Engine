"""Growing one-hot lookup dimensions preserve lookup scaling."""
from dataclasses import replace
from fractions import Fraction

import pytest

from tensor_engine import Mono, derive_for, parameterize
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine.errors import DerivationError
from tensor_engine.assumptions import DISTINCT_POSITIONS, FIXED_ID_LAW, UNIFORM_GROWTH
from tensor_engine.capture import Law
from tensor_engine.graph import POSITION_INDEX, Graph
from tensor_engine.calculus import ADAM, MUON, SGD
from tensor_engine.geometry import HYPERP
from tensor_engine.param_geometry import fixed_fan_in, param_geometry
from tensor_engine.bounds import LOWER, UPPER, Bound
from tensor_engine.validate import (Deviation, at_measurement, conformance, expect,
                                    expected_quantities, measured, fired, off, stale)

from tensor_engine.model_zoo.models import lookup_mlp
from tests.known_misses import listed
from tests.test_primitives import OVER_CARRIES, assert_carriers

n, ONE = Mono.of(width=1), Mono()
BASE = {"vocab": 64, "hidden": 32, "out": 32, "ctx": 16}
# Finite-size allowance (`validate.off`): hidden widths 32-512 around a lookup, the lookup's subleading terms; and the
# seeds giving every check k se within it (`validate.off`'s power rule)
LOOKUP_SIZES, LOOKUP_SEEDS = 0.15, 8
# the stored matrix's gradient RMS includes the unused rows: the used fraction falls like n^-1, its RMS n^-1/2 below the
# engine's per-row gradient (offsets by table: tests/known_misses.py); and how far from that offset the measured slope
# may sit (the band accepted before)
SPARSE_SIZES = 0.1
SPARSE = tuple(Deviation("param", name, UPPER, "the stored matrix's gradient RMS includes the vocabulary's unused rows",
                         offset=offset) for name, offset in listed("lookup growth sparse offsets").items())
# the embedding's per-step learning rate and eps, by optimizer (exponents in the width n): SGD moves the selected column
# by lr * (its gradient entry n^-1), Adam by lr, Muon's unit column has entries n^-1/2
EMBED = {"sgd": (n, None), "adam": (ONE, Mono.of(width=-1)), "muon": (Mono.of(width="1/2"), Mono.of(width="-1/2"))}


def sum_change_readings(d, name: str) -> set[str]:
    """The stated readings of op ``name``'s change rows (`positivity.READINGS`), which a change crossing it reads."""
    from tensor_engine.claims.positivity import READINGS
    kind = d.graph.tensors[name].producer.kind
    readings = {r.name for key, rs in READINGS.items() if key[:2] == (kind, "delta") for r in rs}
    return readings & {s.name for s in d.stated}


def _rules(graph, opt):
    d = derive_for(graph, opt)
    assert d.unresolved == []
    return d, parameterize(d, opt)


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_growing_one_hot_dim_derives_like_a_fixed_one(opt):
    """Fixed and growing vocabularies have equal coefficients; they rest on `FIXED_ID_LAW` and `UNIFORM_GROWTH`
    respectively, and only Muon capture laws differ."""
    d_fixed, fixed = _rules(lookup_mlp(vocab_grows=False), opt)
    d_grows, grows = _rules(lookup_mlp(vocab_grows=True), opt)
    def coefficients(rules):    # the capture, its deduplicated records and the stated id law differ by law
        return {k: replace(r, capture=None, deduplicated=(), assumes=()) for k, r in rules.items()}
    assert coefficients(grows) == coefficients(fixed)
    swap = {FIXED_ID_LAW: UNIFORM_GROWTH}
    assert {k: {swap.get(a, a) for a in r.assumes} for k, r in fixed.items()} == \
        {k: set(r.assumes) for k, r in grows.items()}
    assert FIXED_ID_LAW in fixed["embed"].assumes and UNIFORM_GROWTH in grows["embed"].assumes
    if opt is MUON:
        assert {r.capture.law for r in fixed.values()} == {Law.FRAME}
        assert {r.capture.law for r in grows.values()} == {Law.UNKNOWN}
    else:
        assert all(grows[k].capture == r.capture and grows[k].deduplicated == r.deduplicated for k, r in fixed.items())
    assert d_grows.forward == d_fixed.forward and d_grows.delta == d_fixed.delta
    lr, eps = EMBED[opt.name]
    assert grows["embed"].init_std == ONE and grows["embed"].lr == lr and grows["embed"].eps == eps
    assert d_grows.forward["embed"] == d_grows.delta["embed"] == ONE


@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_growing_position_table_and_tied_head(opt):
    """A zero-init position-index table over a growing dim reads as one entry too (no n^-1/2 anywhere); a tied head
    makes the matrix a dense use as well, but the lookup's own init is still Theta(1). The embedding's rule carries the
    premises of the sum's change row its change crosses (`sum_change_readings`: the signed sum's noncancellation, which
    the plain embedding, adding nothing, does not state), and over-carries W_h's forward ones, the kink flag (no law
    crosses the zero-init summand: `onset._singular_kinks`) and the sum's init separation (its summand is zero there)."""
    d, positions = _rules(lookup_mlp(positions=True), opt)
    _, plain = _rules(lookup_mlp(), opt)
    assert replace(positions["embed"], assumes=()) == replace(plain["embed"], assumes=())
    assert set(plain["embed"].assumes) <= set(positions["embed"].assumes)
    carried, plain_carried = ({s.name for s in r["embed"].assumes} for r in (positions, plain))
    readings = sum_change_readings(d, "embed+pos")
    flag = set().union(*(OVER_CARRIES[("position table", "embed", why)][0] for why in ("kink", "init sum")))
    assert flag <= carried - plain_carried
    # the sum's change row rests on SUM_SEPARATION since 06cdb37 (signed sums' lower bound, `noncancel_correlated`):
    # the sum's own premise, which the embedding's change crosses and the plain embedding has no sum to state
    assert readings == {"signed sum separation"} and not readings & plain_carried
    assert_carriers(carried - plain_carried - flag, readings, ("position table", "embed"))
    assert positions["pos_embed"].init_std is None
    assert positions["pos_embed"].lr == plain["embed"].lr
    assert d.forward["pos_embed"] == d.delta["pos_embed"] == ONE
    d, tied = _rules(lookup_mlp(tied=True), opt)
    assert tied["embed"].init_std == ONE and d.forward["embed"] == ONE


def test_lookup_only_geometry_reads_one_column():
    """A matrix all of whose uses are column lookups has fan-in 1 as an operator whatever the one-hot dim: HyperP keeps
    it off the sphere like a fixed-vocabulary embedding; a tied (also dense) use makes it an ordinary matrix."""
    for grows in (True, False):
        geo = param_geometry(lookup_mlp(vocab_grows=grows, positions=True))
        for name in ("embed", "pos_embed"):
            assert geo[name].lookup_only and geo[name].read_fan_in == ONE and fixed_fan_in(None, geo[name])
            assert geo[name].fan_in == (n if grows or name == "pos_embed" else ONE)
        graph = lookup_mlp(vocab_grows=grows)
        assert HYPERP.manifold_for(graph.params["embed"], param_geometry(graph)["embed"]) is None
        assert HYPERP.transform_for(graph.params["embed"], param_geometry(graph)["embed"]) == ADAM.transform
    tied = param_geometry(lookup_mlp(tied=True))["embed"]
    assert tied.input_norm == "ℓ1" and not tied.lookup_only and tied.read_fan_in == n
    assert not param_geometry(lookup_mlp())["W_h"].lookup_only


def _token_table_over_seq():
    """A token table (vocab growing like width) read once per position, the positions growing like seq."""
    g = Graph(uses=Mono.of(batch=1, seq=1))
    vocab, d = g.dim("vocab", width=1, base_size=256), g.dim("d", width=1, base_size=64)
    x = g.norm(g.linear(g.input("tokens", vocab), d, "embed"), "ln")
    g.loss(g.linear(g.act(g.linear(x, d, "W"), "relu", name="h"), g.dim("out", base_size=8), "head"))
    return g


@pytest.mark.parametrize("rates", [{"width": 1}, {"seq": 1}, {"width": 1, "seq": 2}, {"width": 2, "seq": 1}],
                         ids=str)
def test_rows_read_growing_by_ray_are_refused_and_derived_ray_by_ray(rates):
    """The rows a step reads, min(vocab, seq), differ by scaling ray: refused (a stated limitation,
    `ParamGeometry._lookup_rows`); on each ray they are the min there and the graph derives."""
    graph = _token_table_over_seq()
    with pytest.raises(DerivationError, match="differ by scaling ray; project the graph onto one with Graph.along"):
        derive_for(graph, MUON)
    rates = {axis: Fraction(r) for axis, r in rates.items()}
    along = graph.along(rates)
    ids, uses = param_geometry(graph)["embed"].fan_in, param_geometry(graph)["embed"].uses_per_example
    assert param_geometry(along)["embed"].read_fan_in == Mono.of(t=min(ids.at(rates), uses.at(rates)))
    _rules(along, MUON)


def _position_table(rows: Mono, uses: Mono = Mono.of(seq=1), encoding: str = POSITION_INDEX) -> Graph:
    """A lookup table over ``rows`` read at ``uses`` positions per example."""
    g = Graph(seq=uses, uses=uses)
    d = g.dim("d", width=1)
    table = g.linear(g.input("ids", g.dim("ctx", base_size=8, **dict(rows.powers)), encoding=encoding), d, "table")
    g.loss(g.linear(g.act(table, "relu", name="h"), g.dim("out", base_size=8), "head"), CROSS_ENTROPY)
    return g


def _measured_share(rows: int, uses: int):
    """The largest row's mean-loss table gradient over one use's output gradient, all equal (`LINEAR_LOOKUP_ROWS`), the
    ids spread cyclically over the rows (the most even layout: any other's largest share is at least it)."""
    import torch
    table = torch.zeros(rows, 4, requires_grad=True)
    g = torch.randn(4)
    (torch.nn.functional.embedding(torch.arange(uses) % rows, table) @ g).mean().backward()
    return float(table.grad.norm(dim=1).max() / g.norm())


def test_a_position_tables_row_share_is_theta_one_unless_rows_and_uses_grow():
    """A row's share of an example's uses is at least 1 / rows (the counts sum to the uses): a fixed table read at a
    growing number of positions keeps a Theta(1) share, measured on torch's table gradient (not 1 / uses), and derives
    the rule of a fixed token table there, with no premise. A table growing with the positions reads 1 / uses on
    `DISTINCT_POSITIONS`; uses outgrowing growing rows are refused."""
    from tensor_engine.rulelang.vocabulary import read_share
    use = lambda g: next(op for op in g.ops if op.param is not None and op.param.name == "table")
    assert [_measured_share(8, u) for u in (16, 32, 64, 128)] == pytest.approx([1 / 8] * 4)
    assert read_share(use(_position_table(ONE))) == ONE
    plain = lambda r: replace(r, role=None, assumes=(), capture=None, deduplicated=())
    positions, tokens = (_rules(_position_table(ONE, encoding=e), SGD)[1]["table"] for e in (POSITION_INDEX, "one_hot"))
    assert plain(positions) == plain(tokens) and DISTINCT_POSITIONS not in positions.assumes
    growing = _position_table(Mono.of(seq=1))
    assert read_share(use(growing)) == Mono.of(seq=-1)
    assert DISTINCT_POSITIONS in _rules(growing, SGD)[1]["table"].assumes
    with pytest.raises(DerivationError, match="not within its n rows: positions repeat"):
        read_share(use(_position_table(Mono.of(width=1))))


def _summed_attention(rows: Mono) -> Graph:
    """Token and position embeddings summed, normed and read by one attention, every axis on the width: the vocabulary,
    the uses per example and the keys grow; the position table has ``rows``."""
    g = Graph(seq=n, uses=n)
    vocab, d = g.dim("vocab", width=1), g.dim("d", width=1)
    heads, head = g.dim("heads", width=1), g.dim("head", base_size=8)
    positions = g.input("positions", g.dim("ctx", base_size=8, **dict(rows.powers)), encoding=POSITION_INDEX)
    h = g.add(g.linear(g.input("tokens", vocab), d, "wte"), g.linear(positions, d, "wpe"), "embed")
    a = g.norm(h, "ln")
    q, k, v = (g.linear(a, (heads, head), f"W_{c}") for c in "qkv")
    scores = g.contract(q, k, over=head, name="scores", scale=None, free_axes=("width",))
    o = g.reshape(g.attend(g.softmax(scores, "probs"), v, "attn"), (d,), "merge")
    g.loss(g.linear(g.norm(g.add(h, g.linear(o, d, "W_o"), "res"), "ln_f"), vocab, "head"), CROSS_ENTROPY)
    return g


def test_attention_over_a_fixed_position_table_reads_its_repeated_rows():
    """Uses outgrowing a fixed position table repeat its rows (`LookupLaw.collision` Theta(1), no premise): the core
    reads the summed lookups' Gram as Theta(1) (P36), not the tokens' 1 / vocabulary. A table growing with the uses
    never collides on `DISTINCT_POSITIONS`, which the read of max(1 / vocabulary, 1 / width) rests on with the tokens'
    `UNIFORM_GROWTH`; the derivation states both at the average."""
    from tensor_engine.overlap import decide, premises
    fixed, grown = _summed_attention(ONE), _summed_attention(n)
    assert decide(fixed, frozenset())["attn"] == (ONE, ONE) and premises(fixed, frozenset()) == {}
    assert decide(grown, frozenset())["attn"] == (Mono.of(width="-1/2"), -n)
    assert set(premises(grown, frozenset())["attn"]) == {DISTINCT_POSITIONS, UNIFORM_GROWTH}
    d = derive_for(grown, ADAM)
    assert d.assumptions.across_overlaps == (("attn", Mono.of(width="-1/2")),)
    assert {s.name for s in d.stated if s.at == ("attn",)} >= {DISTINCT_POSITIONS.name, UNIFORM_GROWTH.name}


@pytest.mark.usefixtures("one_thread")
@pytest.mark.parametrize("opt", [SGD, ADAM, MUON], ids=lambda o: o.name)
def test_executed_lookup_matches_the_derivation_as_vocab_grows(opt):
    """Executed lookup slopes match the derivation; stored-matrix gradient RMS includes vocabulary sparsity. Rows
    whose rule crossover is unplaced (the token table's `linear_lookup_rows`) are undetermined, not compared."""
    checks = conformance(lookup_mlp(positions=True), opt, "width", ratios=(1, 2, 4, 8, 16), base=BASE, batch=2, seq=4,
                         seeds=LOOKUP_SEEDS)
    assert measured(checks) == expected_quantities(lookup_mlp(positions=True), first_step=True)
    by = {(c.quantity, c.name): c for c in checks}
    assert ("forward", "embed") in by and ("delta", "embed") in by and ("delta", "pos_embed") in by
    unplaced = {key for key, found in derive_for(lookup_mlp(positions=True), opt).crossovers.items()
                if key[0] == "param" and any(c.axis == "width" and c.crossover is None for c in found)}
    # the first-step rows' own grounds (`_update_checks`): a lookup whose read share moves along width, a step reading
    # an unplaced gradient
    d = derive_for(at_measurement(lookup_mlp(positions=True), BASE, {}, batch=2, seq=4), opt,
                   init_independent_of=("depth",))
    moving = {("update", n) for n, r in d.params.items() if r.mu is not None and r.geometry.lookup_only
              and r.geometry.read_fan_in.get("width") != r.geometry.fan_in.get("width")}
    reading = {("update", n) for _, n in unplaced if opt.noise_powers(d.params[n].param, d.params[n].geometry)[0]}
    assert {key for key, c in by.items() if c.undetermined is not None} == unplaced | moving | reading
    sparse = tuple(dev for dev in SPARSE if ("param", dev.name) not in unplaced)
    checks = expect([c for c in checks if c.undetermined is None], sparse, "width")
    assert [c.name for c in checks if c.expected is not None] == [dev.name for dev in sparse] != []
    assert off([c for c in checks if c.expected is not None], SPARSE_SIZES) == []
    assert off(checks, LOOKUP_SIZES) == [] and stale([checks], sparse, LOOKUP_SIZES) == []


@pytest.mark.usefixtures("one_thread")
def test_conformance_sees_the_dense_reading(monkeypatch):
    """The check can fire: reading the lookup as a dense sum over its fan-in (the old rule) puts the embedding's forward
    scale below the engine's in the executed network by the init the dense fan-in takes off (n^-1/2), less the
    allowance."""
    lookup = _rules(lookup_mlp(), ADAM)[1]["embed"].init_std
    from tensor_engine.rulelang import vocabulary
    from tensor_engine.primitives import linear
    monkeypatch.setattr(linear, "selects_rows", lambda op: False)              # the executor's init
    monkeypatch.setitem(vocabulary.FLAGS, "selects", lambda env: False)      # the rules' fan-in
    checks = conformance(lookup_mlp(), ADAM, "width", ratios=(1, 2, 4, 8, 16), base=BASE, batch=2, seq=4,
                         seeds=LOOKUP_SEEDS)
    assert measured(checks) == expected_quantities(lookup_mlp(), first_step=True)
    gap = float((lookup - _rules(lookup_mlp(), ADAM)[1]["embed"].init_std).get("width"))
    assert gap == 0.5
    # below the engine by more than the gap less the allowance, plus its margin: gated from below only
    miss = Bound(LOWER, "the dense reading misses below")
    below = [replace(c, bound=miss) if (c.quantity, c.name) == ("forward", "embed") else c for c in checks]
    assert any(f.startswith(f"forward {'embed':16s} ") for f in fired(below, gap - LOOKUP_SIZES))


def test_the_lookup_encodings_are_one_list():
    """The executor executes every graph input encoding; the column lookups among them are the torch-free table's."""
    from tensor_engine.graph import INPUT_ENCODINGS
    from tensor_engine.param_geometry import LOOKUP_ENCODINGS
    from tensor_engine.torch_ops import ENCODINGS
    assert set(ENCODINGS) == set(INPUT_ENCODINGS)
    assert set(LOOKUP_ENCODINGS) < set(INPUT_ENCODINGS)


def test_every_encoding_the_executor_builds_as_one_hot_rows_is_a_lookup_encoding():
    """An executed input whose every use is a standard-basis row selects a table row: it must be a lookup encoding."""
    import torch
    from tensor_engine.param_geometry import LOOKUP_ENCODINGS
    from tensor_engine.torch_ops import ENCODINGS
    tokens, size = torch.tensor([[3, 1, 3, 0], [2, 2, 5, 7]]), 8
    basis = torch.eye(size)
    for name, encoding in ENCODINGS.items():
        if encoding.build is None:
            assert name not in LOOKUP_ENCODINGS, name
            continue
        uses = encoding.build(tokens, size).reshape(-1, size)
        selects = all(any(torch.equal(use, row) for row in basis) for use in uses)
        assert selects == (name in LOOKUP_ENCODINGS), name


def test_lookup_role_key_ignores_vocabulary_growth_but_not_a_dense_read():
    """A lookup reads one column (read fan-in ONE), so growing or fixed vocab share a role key; a dense read of the
    same shape does not."""
    from tensor_engine import Graph
    from tensor_engine.roles import parameter_roles

    grows = parameter_roles(lookup_mlp(vocab_grows=True))["embed"]
    fixed = parameter_roles(lookup_mlp(vocab_grows=False))["embed"]
    assert grows.role_key == fixed.role_key

    g = Graph()
    vocab, n = g.dim("vocab", width=1), g.dim("hidden", width=1)
    g.loss(g.linear(g.input("x", vocab, encoding="dense"), n, "embed"), CROSS_ENTROPY)
    dense = parameter_roles(g)["embed"]
    assert dense.role_key != grows.role_key
