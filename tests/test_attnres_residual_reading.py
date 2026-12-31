"""A depth stack read at a zero query is its state (start + entries, a residual stream) over n: one-layer Block AttnRes
derives the coefficients of the pre-norm network it equals up to the reads' 1/n, whose norms then read fading inputs."""
from dataclasses import replace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, Mono, MultiplierFree, derive_for, format_stated, format_table, parameterize, trace
from tensor_engine.codegen import generate
from tensor_engine.parameterization import coefficient_premises, factor_branches
from tensor_engine.verification import summary
from tensor_engine.claims.depthmix import DEPTHMIX_UNIFORM_WEIGHTS
from tensor_engine.crossover import BaseCount
from tensor_engine.primitives.depth_push import depth_push
from tensor_engine.primitives.depth_read import depth_read
from tensor_engine.primitives.depth_stack import depth_stack, stack_depth
from tests.cached import cache

VOCAB, SEQ, BATCH = 64, 8, 2


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w1, self.w2 = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, z):
        return self.w2(F.silu(self.w1(z)))


class Block(nn.Module):
    def __init__(self, d, attnres):
        super().__init__()
        self.attnres, self.norm, self.mlp = attnres, nn.RMSNorm(d), MLP(d)
        self.query = nn.Parameter(torch.zeros(d)) if attnres else None

    def forward(self, x):
        if self.attnres:
            return depth_push(x, self.mlp(self.norm(depth_read(x, self.query))))
        return x + self.mlp(self.norm(x))


class Net(nn.Module):
    """Pre-norm MLP blocks on a residual stream, or the same blocks on a depth stack read at zero queries."""

    def __init__(self, width, depth, attnres):
        super().__init__()
        self.attnres = attnres
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(Block(width, attnres) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width)) if attnres else None
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        x = self.embed(idx)
        x = depth_stack(x) if self.attnres else x
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(depth_read(x, self.query) if self.attnres else x))


class PartialBlock(nn.Module):
    """Two sublayers on a depth stack, the second reading it with the block's partial sum (Kimi K3's `AttnResLayer`)."""

    def __init__(self, d):
        super().__init__()
        self.norm1, self.mlp1, self.norm2, self.mlp2 = nn.RMSNorm(d), MLP(d), nn.RMSNorm(d), MLP(d)
        self.q1, self.q2 = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.zeros(d))

    def forward(self, stack):
        partial = self.mlp1(self.norm1(depth_read(stack, self.q1)))
        partial = partial + self.mlp2(self.norm2(depth_read(stack=stack, query=self.q2, partial=partial)))
        return depth_push(stack=stack, entry=partial)


class PartialNet(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(PartialBlock(width) for _ in range(depth))
        self.query = nn.Parameter(torch.zeros(width))
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        stack = depth_stack(self.embed(idx))
        for block in self.blocks:
            stack = block(stack)
        return self.head(self.norm(depth_read(stack, self.query)))


def _traced(attnres, build=None):
    torch.manual_seed(0)
    return trace(build or (lambda width, depth: Net(width, depth, attnres)),
                 lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
                 axes={"width": (32, 64), "depth": (1, 2)})


@cache
def _derived(attnres, build=None):
    return derive_for(_traced(attnres, build).graph, ADAM)


def test_attnres_derives_the_coefficients_of_its_prenorm_twin():
    """Every parameter the two networks share (all but the zero-init queries) gets the same init and lr, the branch
    outputs' depth factor included: what the reads' 1/n changes is removed by the norms after them."""
    stack, stream = (parameterize(_derived(a), ADAM, MultiplierFree()) for a in (True, False))
    shared = sorted(stream.keys() & stack.keys())
    assert len(shared) == len(stream), sorted(stream.keys() - stack.keys())
    for name in shared:
        assert (stack[name].init_std, stack[name].lr) == (stream[name].init_std, stream[name].lr), name


def test_the_reads_fade_along_depth_and_their_norms_report_it():
    """At a fixed embedding the reads are the state over n, L^-1: each norm after one reads a fading input, reported
    degenerate along depth (`regimes`: a norm's eps is its only O(1) scale), with its eps crossover stated; the
    pre-norm twin's stream does not fade."""
    stack, stream = _derived(True), _derived(False)
    reads = {op.output.name: op for op in stack.graph.ops if op.kind == "depth_read"}
    for name, op in reads.items():      # the state over n
        (weight,) = DEPTHMIX_UNIFORM_WEIGHTS.exponent(sources=stack_depth(op.inputs[0]))
        assert stack.forward[name] == stack.forward[op.inputs[0].name] + weight, name
    norms = {op.output.name for op in stack.graph.ops if op.kind == "norm" and op.inputs[0].name in reads}
    faded = {r.op for r, ray in stack.regimes().items() if ray == {"depth": 1}}
    assert faded == norms and norms <= {op for op, axis in stack.eps_crossovers() if axis == "depth"}
    assert stack.unresolved == stack.degenerate_issues() and len(stack.unresolved) == len(norms)
    assert not stream.unresolved


def _reads(d) -> list:
    return [op for op in d.graph.ops if op.kind == "depth_read" and op.param is not None]


def _singleton(op) -> bool:
    """A read of the stack's start alone: its first copy mixes one source (the embedding)."""
    return len(op.inputs) == 1 and op.inputs[0].producer.kind == "depth_stack"


def test_a_read_of_one_source_has_an_exactly_zero_query_gradient():
    """The first block's read mixes the embedding alone: its softmax over one source has a zero Jacobian, so its
    pseudo-query's gradient is exactly zero at init, while a read of two or more sources gets a nonzero one."""
    torch.manual_seed(0)
    net = Net(32, 2, True)
    F.cross_entropy(net(torch.randint(0, VOCAB, (BATCH, SEQ))).flatten(0, 1),
                    torch.randint(0, VOCAB, (BATCH * SEQ,))).backward()
    assert torch.equal(net.blocks[0].query.grad, torch.zeros_like(net.blocks[0].query))
    for query in (net.blocks[1].query, net.query):
        assert query.grad.abs().max() > 0


def _step_one(declared, row: str, read) -> list:
    """``read``'s step-one sign-coherence crossovers along width on the row ``row``."""
    return [c for c in declared.crossovers[("delta", row)] if c.tensor == read.output.name
            and c.claim == "sign_update_coherence" and c.axis == "width" and c.regime == "step one"]


@pytest.mark.parametrize("blocks", [1, 2, 4])
def test_a_pseudo_querys_p_eff_is_bracketed_by_the_sources_its_last_copy_mixes(blocks):
    """A read's query has 1 <= P_eff <= uses x (sources - 1) (`effective_positions.mixture`) at the sources its copy
    in the last block mixes at the build: a block's first read the start and the blocks - 1 entries before it, the
    final read every entry. One source (the only block's read) has no gradient: no law, its meeting undeclared."""
    from tensor_engine import finite_width
    from tensor_engine.effective_positions import mixture
    d = _derived(True)
    inside, final = _reads(d)
    uses = BATCH * SEQ
    assert all(d.graph.base_uses[op.output.name] == uses for op in (inside, final))
    counted, built = finite_width.counted(d, {"depth": blocks}), (("depth", float(blocks)),)
    assert counted[final.output.name] == mixture(uses, blocks + 1, built)
    assert counted.get(inside.output.name) == (mixture(uses, blocks, built) if blocks > 1 else None)
    declared = finite_width.declare(d, ADAM, counted, damping=0.0)
    steps = _step_one(declared, inside.output.name, inside)
    assert steps and all(bool(finite_width.unlocated(c, declared)) == (blocks == 1) for c in steps)


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_a_reads_sources_are_the_ones_its_last_copy_executes(blocks):
    """`most_sources` on a stack of two pushes per block (a read inside the block behind one of them, the final read
    behind both) is the source count the read's last copy mixes in the executed module (the shipped `depth_read`'s
    stack, spied)."""
    from tensor_engine.primitives.depth_read import most_sources
    from tests import depth_read_coherence as D
    torch.manual_seed(0)
    traced = trace(lambda width, depth: D.Net(width, depth, D.CLEAN), lambda m: (torch.randint(0, D.VOCAB, (2, 8)),),
                   None, {"idx": "BT"}, axes={"width": (16, 32), "depth": (1, 2)})
    reads = [op for op in traced.graph.ops if op.kind == "depth_read"]
    seen = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(D, "depth_read", lambda stack, query, *rest: seen.append(stack.shape[2]) or depth_read(
            stack, query, *rest))
        D.Net(D.BASE_WIDTH, blocks, D.CLEAN)(torch.randint(0, D.VOCAB, (D.BATCH, D.SEQ)))
    per_block = len(reads) - 1      # the block's reads, then the final one
    last = seen[-1 - per_block:]
    assert [most_sources(op, traced.graph, {"depth": blocks}) for op in reads] == last
    assert last == [2 * blocks - 1, 2 * blocks, 2 * blocks + 1]


def test_a_build_no_axis_or_block_count_realises_is_refused():
    from tensor_engine import finite_width
    from tensor_engine.errors import DerivationError
    d = _derived(True)
    with pytest.raises(DerivationError, match="no scaling axis"):
        finite_width.counted(d, {"deph": 2})
    with pytest.raises(DerivationError, match="no positive whole count"):
        finite_width.counted(d, {"depth": 1.5})


def test_a_pseudo_querys_meeting_is_placed_behind_its_normaliser_and_never_before():
    """The rows behind a read's normaliser get its meeting's span, from fan-in pi / 2 - 1 (P_eff 1) to
    pi U (S - 1) / 2 - 1 over the features; the read's own row, which keeps the part of its change along its output,
    stays undetermined, stated. No build is called before the meeting: after from its upper end, else undetermined."""
    import math
    from tensor_engine import finite_width
    d = _derived(True)
    inside, final = _reads(d)
    uses, features = BATCH * SEQ, d.graph.dims[final.output.dims[-1].name].base_size
    counted = finite_width.counted(d, {"depth": 2})
    declared = finite_width.declare(d, ADAM, counted, damping=0.0)
    for read, sources in ((inside, 2), (final, 3)):
        (own,) = _step_one(declared, read.output.name, read)
        assert own.span == (0.0, math.inf) and not finite_width.unlocated(own, declared)
        (norm,) = (op for op in d.graph.ops if read.output in op.inputs)
        (behind,) = _step_one(declared, norm.output.name, read)
        assert behind.span == pytest.approx(((math.pi / 2 - 1) / features,
                                             (math.pi * uses * (sources - 1) / 2 - 1) / features), rel=1e-12)
    (record,) = (s for s in declared.stated if s.name == "undetermined finite-width reads")
    assert all(f"{op.output.name}: its own row's crossover is undetermined" in "; ".join(record.reasons)
               for op in (inside, final))
    ratios = (1, 2, 4, 8)
    found = {read.tensor: read for read in finite_width.report(d, ADAM, counted, "width", ratios, damping=0.0)}
    for op in (inside, final):
        read = found[op.output.name]
        assert "its own row undetermined" in str(read)
        assert [w.side for w in read.widths] == [
            finite_width.AFTER if ratio >= read.crossover[1] else finite_width.UNDETERMINED_SIDE for ratio in ratios]
    assert {w.side for w in found[final.output.name].widths} == {finite_width.AFTER, finite_width.UNDETERMINED_SIDE}


@pytest.mark.parametrize("through", ["head", "linear", "two"])
def test_a_pseudo_query_not_read_by_one_normaliser_has_no_law(through):
    """The mixture's bracket counts the action one normaliser reading the read passes: read by the head, by a linear
    map before the normaliser (whose row keeps the dropped part) or by two normalisers (two Jacobians: no one action),
    its crossover is undetermined, saying so."""
    from tensor_engine import finite_width

    class Bare(Net):
        def __init__(self, width, depth):
            super().__init__(width, depth, True)
            self.proj = nn.Linear(width, width, bias=False) if through == "linear" else None
            self.second = nn.RMSNorm(width) if through == "two" else None

        def forward(self, idx):
            x = depth_stack(self.embed(idx))
            for block in self.blocks:
                x = block(x)
            read = depth_read(x, self.query)
            if through == "two":
                return self.head(self.norm(read) + self.second(read))
            return self.head(read if through == "head" else self.norm(self.proj(read)))
    torch.manual_seed(0)
    traced = trace(Bare, lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),), None, {"idx": "BT"},
                   axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    final = _reads(d)[-1]
    counted = finite_width.counted(d, {"depth": 2})
    (read,) = (r for r in finite_width.report(d, ADAM, counted, "width", (1, 2), damping=0.0)
               if r.tensor == final.output.name)
    why = read.undetermined
    assert f"{final.output.name} is read by " in why and "not by one normaliser alone" in why


def test_a_reads_bound_is_its_builds_and_unknown_at_another():
    """The bound moves with the stack's depth, so its law records the build it was read at
    (`EffectivePositions.built`), its crossovers carry it and `report` says it. One rule reads it at the measured
    builds (`validate._held_located`): held at the law's depth the location is kept, though its count moves along the
    held depth (the law read it there; a base count's would be unknown); held at another depth it is unknown."""
    from tensor_engine import finite_width
    from tensor_engine.validate import Executed, _evidenced, _held_located
    d = _derived(True)
    final = _reads(d)[-1]
    counted = finite_width.counted(d, {"depth": 2})
    assert counted[final.output.name].built == (("depth", 2.0),)
    (read,) = (r for r in finite_width.report(d, ADAM, counted, "width", (1, 2), damping=0.0)
               if r.tensor == final.output.name)
    assert ", at depth x2" in str(read)
    declared = finite_width.declare(d, ADAM, counted, damping=0.0)
    (norm,) = (op for op in d.graph.ops if final.output in op.inputs)
    (behind,) = _step_one(declared, norm.output.name, final)
    assert behind.held == (("depth", 2.0),)
    for held, located in (({"depth": 2.0}, True), ({"depth": 4.0}, False), ({}, False)):
        (found,) = _step_one(_evidenced(declared, Executed((0.0,), None, True, held=held)), norm.output.name, final)
        assert (found.crossover == behind.crossover) if located else found.crossover is None, held
    along = replace(behind, base=tuple(replace(b, size=b.size + Mono.of(depth=1)) for b in behind.base))
    assert _held_located(along, {"depth": 2.0}) is along                            # its law read the count there
    assert _held_located(replace(along, held=()), {"depth": 2.0}).crossover is None     # a base count's: unknown
    # the other counts its location reads (`Crossover.others`) are base values: one moving along an axis held off
    # base that the law does not name is unknown, and a law whose build would move one is not read at all
    other = BaseCount("fan_in", "another count", Mono.of(experts=1), 4)
    beside = replace(behind, others=(*behind.others, other))
    assert _held_located(beside, {"depth": 2.0}) is beside
    assert _held_located(beside, {"depth": 2.0, "experts": 2.0}).crossover is None
    hard = next(c for c in d.crossovers[("delta", norm.output.name)] if c.tensor == final.output.name
                and finite_width._hard(c, finite_width.SignAction))
    deep = replace(hard, others=(*hard.others, replace(other, size=Mono.of(depth=1))))
    assert "another count its location reads moves along depth" in finite_width._unread(
        deep, finite_width.SignAction(counted[final.output.name]), None)


def test_a_reads_undetermined_own_row_does_not_hide_its_meeting_from_the_second_sweep():
    """The second sweep is planned past the read's located meeting (the rows behind its normaliser) although its own
    row's is unknown, and its rows still name that row as crossed (`validate._past_sweep`, `_unplaced`)."""
    import math
    from tensor_engine import finite_width
    from tensor_engine.validate import DEFAULT_RATIOS, SMALL_SIZES, Check, _past_sweep, _unplaced
    d = _derived(True)
    final = _reads(d)[-1]
    declared = finite_width.declare(d, ADAM, finite_width.counted(d, {"depth": 4}), damping=0.0)

    def rows(ratios) -> list:
        crossed = {c for cs in declared.crossovers.values() for c in cs if c.tensor == final.output.name
                   and c.claim == "sign_update_coherence" and c.axis == "width" and c.applies(1)
                   and c.crossed_by(min(ratios), max(ratios), SMALL_SIZES)}
        return [Check("delta", c.tensor, math.nan, math.nan, undetermined="crossed", crossings=(c,)) for c in crossed]
    first = rows(DEFAULT_RATIOS)
    ends = {c.crossover for check in first for c in check.crossings}
    (located,) = ends - {None}
    assert None in ends and DEFAULT_RATIOS[0] < located < DEFAULT_RATIOS[-1]
    sweep = _past_sweep(first, "width", DEFAULT_RATIOS, d.graph.dims[final.output.dims[-1].name].base_size, {}, None)
    assert sweep.ratios[0] >= located > sweep.ratios[0] / 2
    assert _unplaced(rows(sweep.ratios)) == (f"sign_update_coherence of {final.output.name} along width at an "
                                             "unknown ratio")


@pytest.mark.parametrize("blocks", [1, 2, 3])
def test_a_partial_sums_read_counts_it_as_one_more_source(blocks):
    """A block's second read mixes the stack and the block's partial sum: one source more than its first read, as
    many as the final read (`most_sources`), so its bound is the final read's."""
    from tensor_engine import finite_width
    from tensor_engine.effective_positions import mixture
    d = _derived(True, PartialNet)
    first, second, final = _reads(d)
    assert (len(first.inputs), len(second.inputs), len(final.inputs)) == (1, 2, 1)
    counted, built = finite_width.counted(d, {"depth": blocks}), (("depth", float(blocks)),)
    assert counted[second.output.name] == counted[final.output.name] == mixture(BATCH * SEQ, blocks + 1, built)
    assert counted.get(first.output.name) == (mixture(BATCH * SEQ, blocks, built) if blocks > 1 else None)


def test_a_depth_tied_querys_meeting_is_undetermined():
    """One query used in every block has a gradient summed over its copies: no copy's bracket is its law."""
    from tensor_engine import finite_width
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, True), lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    inside = next(op for op in traced.graph.ops if op.kind == "depth_read")
    traced.graph.tie_depth(inside.param.name)
    d = derive_for(traced.graph, ADAM)
    counted = finite_width.counted(d, {"depth": 2})
    (read,) = (r for r in finite_width.report(d, ADAM, counted, "width", (1, 2), damping=0.0)
               if r.tensor == inside.output.name)
    assert "a use in every block (depth-tied)" in read.undetermined
    steps = _step_one(finite_width.declare(d, ADAM, counted, damping=0.0), inside.output.name, inside)
    assert steps and all(c.crossover is None for c in steps)


def test_a_read_without_a_sign_crossover_gets_no_law():
    """Under SGD no read carries a sign-coherence crossover: `counted` gives the depth reads none (their primitive's
    law is asked only for sign reads), and its mapping declares, changing nothing."""
    from tensor_engine import SGD, finite_width
    torch.manual_seed(0)
    traced = trace(lambda width, depth: Net(width, depth, True), lambda m: (torch.randint(0, VOCAB, (BATCH, SEQ)),),
                   None, {"idx": "BT"}, axes={"width": (32, 64), "depth": (1, 2)})
    d = derive_for(traced.graph, SGD)
    reads = {op.output.name for op in _reads(d)}
    assert len(reads) == 2 and not reads & {c.tensor for cs in d.crossovers.values() for c in cs
                                            if c.claim == "sign_update_coherence"}
    counted = finite_width.counted(d, {"depth": 2})
    assert not reads & counted.keys()
    assert finite_width.declare(d, SGD, counted).crossovers == d.crossovers


@pytest.mark.parametrize("partial", [False, True])
def test_a_declared_p_eff_places_a_pseudo_querys_meeting_from_its_features(partial):
    """Under an explicit law (a user's declared P_eff) the query's update fan-in is its features
    (`defn.bases.update_fan_in`): in the sign limit its step-one meeting sits where the features reach pi P_eff / 2 - 1,
    at (pi P_eff / 2 - 1) / N_base along width, for a read of the stack and one adding the block's partial sum. Its
    past-step-one copy keeps the hard count, unknown here: the positions, not the fan-in, is what it lacks. A read of
    one source is left out: its query's gradient is zero."""
    import math
    from tensor_engine import finite_width
    from tensor_engine.effective_positions import declared
    d = _derived(True, PartialNet if partial else None)
    p_eff = 256.0
    reads = [op for op in _reads(d) if not _singleton(op)]
    assert any(len(op.inputs) == 1 for op in reads)
    assert any(len(op.inputs) == 2 for op in reads) == partial
    found = finite_width.declare(d, ADAM, {op.output.name: declared(p_eff, "a test's law") for op in reads},
                                 damping=0.0)
    for op in reads:
        features = d.graph.dims[op.output.dims[-1].name].base_size
        assert finite_width.fan_in(op, d.graph).base == features
        signs = {c.regime: c for c in found.crossovers[("delta", op.output.name)]
                 if c.tensor == op.output.name and c.claim == "sign_update_coherence" and c.axis == "width"}
        assert signs["step one"].crossover == pytest.approx((math.pi * p_eff / 2 - 1) / features, rel=1e-9)
        later = signs["past step one"]
        assert later.crossover is None and [(b.input, b.base) for b in later.base] == [("positions", None)]


def test_the_unresolved_issues_reach_the_table_the_summary_the_stated_lines_and_the_generated_file():
    """Audit 2026-12-30 user path #4: the stack's unresolved issues (its fading norms) reached the user only as the
    level name 'stated'. Each output that shows the coefficients shows their text."""
    traced = _traced(True)
    d = derive_for(traced.graph, ADAM)
    rules, issues = parameterize(d, ADAM), [str(issue) for issue in d.unresolved]
    assert issues and all(v.issues == tuple(issues) for rule in rules.values() for v in rule.verification.values())
    assert [line for line in format_table(rules).splitlines() if line.startswith("?")] == [
        f"? unresolved: {issue} (Verification.issues)" for issue in issues]
    unresolved = [f"unresolved: {issue}" for issue in issues]
    assert summary(rules).splitlines()[-len(issues):] == unresolved
    assert format_stated(d.stated, d.unresolved).splitlines()[-len(issues):] == unresolved
    code = generate(traced, Net(32, 1, True), rules, {"width": 32, "depth": 1}, 1e-3, 1e-8, factors=d.factors,
                    branches=factor_branches(d), derivation=d, premises=coefficient_premises(d),
                    base_betas=(0.9, 0.99), reference=traced.bases)
    assert code.load()["ISSUES"] == issues
