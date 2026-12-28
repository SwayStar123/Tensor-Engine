"""`derive_for` reads a graph's structure, not the order its ops were added in nor the order of a commutative op's
operands: every topological order of the ops, and each operand order, gives the same rules, issues and statements,
exactly. The lexicographic objective follows `Graph.canonical_ops`; where only its operand walk ranks a tie class, the
derivation takes the orders' mean if they differ by an exact rescaling of the loss, else the symmetric point if an
automorphism of the graph exchanges the tied parameters (`solve._order_choices`); only a tie neither relates is a
selection, stated on the rules it decides (that graph is not spelling-symmetric). Covered: a tied embedding / head (each
order of its uses, the head owning the weight), a weight used in both orientations, a fused q / k / v projection (with
and without its exchange), delta-rule scans with an unnormalised erasing key (one deeper than v), depth-scaled stacks (a
residual stream, multi-stream mixing with deferred parameters), a scale read twice at the depth of a sibling it trades
with, swapped operands of a contraction, attention scores, a product and a sum."""
from tensor_engine.objectives import CROSS_ENTROPY
import copy
from dataclasses import replace
from fractions import Fraction

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import ADAM, LION, SGD, Assumptions, derive_for, parameterize, trace
from tensor_engine.claims import CLAIMS
from tensor_engine.assumptions import INIT_KINK_DENSITY, NORM_EPS_NEGLIGIBLE, RANK_STABLE_LIMIT, non_lazy_tensor
from tensor_engine.claims.positivity import ATTAINS, READINGS
from tensor_engine.exponents import ONE, Mono
from tensor_engine.graph import Graph
from tensor_engine.kernel_regularity import two_sided_hidden
from tensor_engine.param_geometry import param_geometry
from tensor_engine.model_zoo import models
from tensor_engine.primitives import of
from tensor_engine.rescaling import Rescalings
from tensor_engine.solve import EXCHANGE_MIDPOINT, ORDER_SELECTION, ORDER_UNCHECKED, SYMMETRIC_POINT, upstream_params
from tests import delta_lm as delta
from tests import test_fused_slices as fused
from tests.test_primitives import assert_carriers
from tests.test_tied_head_gauge import TwoReads, V, T


class HeadFirst(nn.Module):
    """`TwoReads` with the head owning the tied weight and its dense use traced before the embedding."""

    def __init__(self, width):
        super().__init__()
        self.lm = nn.Linear(width, V, bias=False)
        self.fx, self.nx, self.ne = nn.Linear(4, width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.emb = nn.Embedding(V, width)
        self.emb.weight = self.lm.weight

    def forward(self, tokens, x):
        dense = self.lm(self.nx(self.fx(x)))
        return dense + self.lm(self.ne(self.emb(tokens)))


def two_reads(build=TwoReads):
    return trace(build, lambda _m: (torch.randint(0, V, (8, T)), torch.randn(8, T, 4)), (8, 16),
                 {"tokens": "BT", "x": "BTF"}).graph


def fused_qkv(out_proj=True):
    return trace(lambda w: fused.Attention(w, out_proj=out_proj), fused.example, (8, 16), {"tokens": "BT"}).graph


def delta_rule(deep_key=False):
    return trace(lambda w: delta.LM(w, normalize=False, deep_key=deep_key), delta.example,
                 (delta.BASE, 2 * delta.BASE), delta.LAYOUTS).graph


def carried(g, x, ops, name):
    """``x`` through single-input ``ops``: "scale" (multiplier 1), "relu", "tanh", "stop" (a stop-gradient)."""
    for i, kind in enumerate(ops):
        x = (g.scale(x, ONE, name=f"{name}{i}") if kind == "scale" else
             g.stop_gradient(x, f"{name}{i}") if kind == "stop" else g.act(x, kind, name=f"{name}{i}"))
    return x


def equal_depth(swap=False, normed=True, tied=True, on_u=(), on_w=()):
    """U and W project h and trade in their score s; W's scale is also read by a second branch at the same depth (a
    tied use, or W's own output read twice), through a norm if ``normed``; ``swap``: the loss adds the branches the
    other way round; ``on_u``, ``on_w``: carrying ops (`carried`) between U and s, and on the second branch."""
    g = Graph()
    d, k = g.dim("d", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    w = g.linear(h, (k, d), "W")
    s = g.contract(carried(g, g.linear(h, (k, d), "U"), on_u, "u"), w, over=d, name="s")
    second = carried(g, g.linear(h, (k, d), "W2", shared="W") if tied else w, on_w, "w")
    r = g.linear(g.norm(second, "n") if normed else second, k, "R")
    g.loss(g.add(r, s, "y") if swap else g.add(s, r, "y"))
    return g


def pair(combine, swap=False, coupled=False, relu=False, *, separate=False):
    """U and W project h at one depth and meet in ``combine`` (a contraction over d, or a product, sum, feature concat
    or lerp read by R), its operands swapped if ``swap``; ``coupled``: their sum (or, "concat", their concatenation)
    also feeds a readout (no rescaling exchanges them), added to the score unless ``separate`` gives it its own
    loss; ``relu``: W's output through a relu (a carrier: the tie stays,
    the automorphism exchanging U and W goes)."""
    g = Graph()
    d, k = g.dim("d", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    u, w = g.linear(h, (k, d), "U"), g.linear(h, (k, d), "W")
    if relu:
        w = g.act(w, "relu", name="r")
    a, b = (w, u) if swap else (u, w)

    def joined(name):
        return g.concat([a, b], (k, g.dim(f"{name}_d", width=1)), name)

    y = g.contract(a, b, over=d, name="s") if combine == "contract" else g.linear(
        {"mul": lambda: g.mul(a, b, "m"), "add": lambda: g.add(a, b, "m"), "concat": lambda: joined("m"),
         "lerp": lambda: g.lerp(a, b, "m", "t")}[combine](), k, "R")
    if coupled:
        other = g.linear(joined("sum") if coupled == "concat" else g.add(a, b, "sum"), k, "S")
        if not separate:
            y = g.add(y, other, "y")
        else:
            # Positive controls need separate losses: only the score transposes under the exchange.
            g.loss(other, CROSS_ENTROPY)
    g.loss(y, CROSS_ENTROPY)
    return g


class Scores(fused.Attention):
    """`fused.Attention` with separate projections; ``swap``: the scores read k . q."""

    def __init__(self, width, swap=False):
        super().__init__(width, "separate")
        self.swap = swap

    def forward(self, tokens):
        x = self.emb(tokens)
        h = self.norm1(x)
        q, k = (self.k(h), self.q(h)) if self.swap else (self.q(h), self.k(h))
        q, k, v = (t.view(x.shape[0], fused.T, fused.HEADS, -1).transpose(1, 2) for t in (q, k, self.v(h)))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape[0], fused.T, -1)
        return self.head(self.norm2(x + self.o(a)))


def scores(swap=False):
    return trace(lambda w: Scores(w, swap), fused.example, (8, 16), {"tokens": "BT"}).graph


GRAPHS = {"two_reads": two_reads, "head_first": lambda: two_reads(HeadFirst), "tied_roundtrip": models.tied_roundtrip,
          "equal_depth": equal_depth, "fused_qkv": fused_qkv, "fused_no_out": lambda: fused_qkv(False),
          "delta_rule": delta_rule, "deep_key": lambda: delta_rule(True), "deep_transformer": models.deep_transformer,
          "multi_stream": models.multi_stream}
WITH_ISSUES = {"fused_no_out", "multi_stream", "delta_rule", "deep_key"}     # delta: an uncertified sigmoid decay


def reordered(graph, latest, backward):
    """A copy of ``graph`` with its ops in a topological order: Kahn's, taking the earliest- or latest-listed ready op,
    producers first or (``backward``) consumers first, then reversed."""
    g = copy.deepcopy(graph)
    place = {id(op): i for i, op in enumerate(g.ops)}
    needs = {id(op): set() for op in g.ops}
    for op in g.ops:
        for t in op.inputs:
            if t.producer is not None:
                before, after = (op, t.producer) if backward else (t.producer, op)
                needs[id(after)].add(id(before))
    order, placed = [], set()
    while len(order) < len(g.ops):
        ready = [op for op in g.ops if id(op) not in placed and needs[id(op)] <= placed]
        op = (max if latest else min)(ready, key=lambda o: place[id(o)])
        order.append(op)
        placed.add(id(op))
    g.ops[:] = order[::-1] if backward else order
    return g


def rules(graph, optimizer, texts=True):
    """The derived rules, the derivation's issues and statements, independent of listing order; ``texts``: a rule's
    statements whole, else by name (their texts list the tensors they cover)."""
    d = derive_for(graph, optimizer)
    found = {name: (*(getattr(r, f) for f in ("multiplier", "init_std", "lr", "eps", "weight_decay",
                                                "one_minus_beta1", "one_minus_beta2")),
                    sorted(map(repr if texts else (lambda s: s.name), r.assumes)))
             for name, r in parameterize(d, optimizer).items()}
    return found, d.factors, sorted(d.issues), sorted(map(repr, d.stated))


@pytest.mark.parametrize("name", [n for n in GRAPHS if n != "head_first"])     # equals two_reads, below
def test_every_topological_order_derives_the_same_rules(name):
    """The listed order (earliest-ready first) and the two extremes: latest-ready first, and consumers-first reversed."""
    graph = GRAPHS[name]()
    expected = rules(graph, ADAM)
    assert bool(expected[2]) == (name in WITH_ISSUES)
    solved = [[op.output.name for op in graph.ops]]
    for latest, backward in ((True, False), (False, True)):
        other = reordered(graph, latest, backward)
        order = [op.output.name for op in other.ops]
        if order not in solved:     # an identical listing is the same derivation
            solved.append(order)
            assert rules(other, ADAM) == expected, (latest, backward)
    assert len(solved) > 1, "no second order"


def test_a_tied_weight_is_derived_at_its_most_upstream_use():
    """The dense head's ops moved before the embedding (as the head-owning trace has them) change nothing: the tied
    weight keeps the embedding's scale and the token norm reads it Theta(1) (no degenerate issue)."""
    graph = two_reads()
    reordered = copy.deepcopy(graph)
    dense = [i for i, op in enumerate(reordered.ops) if op.output.name in ("fx.weight", "lm")]
    reordered.ops[:] = reordered.ops[dense[0]:dense[1] + 1] + reordered.ops[:dense[0]] + reordered.ops[dense[1] + 1:]
    expected = rules(graph, ADAM)
    assert not expected[2]
    assert rules(reordered, ADAM) == expected
    # (the traces name the head's dense output and the parameter differently: statements compared by name)
    owned, named = rules(two_reads(HeadFirst), ADAM, False), rules(graph, ADAM, False)
    assert owned[0].pop("lm.weight") == named[0].pop("emb.weight") and owned[:3] == named[:3]


@pytest.mark.parametrize("tied, normed, optimizer", [(True, True, ADAM), (True, True, SGD), (True, False, ADAM),
                                                     (False, True, ADAM)],
                         ids=["tied_norm", "tied_norm_sgd", "tied_plain", "read_twice_norm"])
def test_a_scale_read_twice_wins_an_equal_depth_tie(tied, normed, optimizer):
    """W and U sit at one depth and trade in their score; W is read again by another branch. Swapping the loss's
    commutative sum changes nothing: W, whose scale a norm or a second read needs, is maximised first (U takes the
    trade), so the second branch's norm reads W Theta(1) (no degenerate issue). The read-count tie-break selects within
    a rescaling orbit: maximising U first gives a rescaled point, exactly without a norm (no selection is stated),
    through the floored norm only under `norm eps negligible` (`Rescalings.exact` refuses it: a stated selection
    naming the premise)."""
    expected = rules(equal_depth(False, normed, tied), optimizer)
    assert rules(equal_depth(True, normed, tied), optimizer) == expected
    selections = [s for s in derive_for(equal_depth(False, normed, tied), optimizer).stated
                  if s.name == ORDER_SELECTION]
    assert not expected[2] and len(selections) == normed
    assert all(s.at == ("U", "W") and f"one exact only under {NORM_EPS_NEGLIGIBLE.name} does" in s.statement
               for s in selections)
    init = {name: rule[1] for name, rule in expected[0].items()}
    assert init["W"].get("width") > init["U"].get("width")


@pytest.mark.parametrize("on_u, on_w, tied", [(("scale", "scale"), (), True), (("scale", "relu", "scale"), (), False),
                                              ((), ("scale", "relu"), True)],
                         ids=["scales_u", "relu_u_read_twice", "relu_w_tied"])
def test_ops_that_only_carry_a_scale_do_not_move_the_tie(on_u, on_w, tied):
    """Multipliers of 1 and relus between U and its score, or on W's second branch, are no reads: the coefficients,
    factors and issues are the bare graph's, in both sum orders. The rules' statements (by name: 'attained change not
    cancelled' also lists the carriers' outputs) are the bare graph's plus the premises a relu brings: its backward's
    pairing, on the rules its gradient passes, a kinked program's rank stability, on its two-sided hidden matrices
    (`kernel_regularity`), the density of a kink whose input is not one Gaussian map's (#670, ec0afb0a), on the rules
    reading that input, and every carrier's output as a non-lazy member (each learning tensor is one,
    `non_lazy_tensor`), on the rules the non_lazy family binds."""
    expected = rules(equal_depth(tied=tied), ADAM, texts=False)
    bare = {s.name for s in derive_for(equal_depth(tied=tied), ADAM).stated}
    for swap in (False, True):
        graph = equal_depth(swap, tied=tied, on_u=on_u, on_w=on_w)
        d = derive_for(graph, ADAM)
        stated = {s.name: s for s in d.stated}
        found, brought = rules(graph, ADAM, texts=False), stated.keys() - bare
        members = {non_lazy_tensor(f"{side}{i}").name for side, ops in (("u", on_u), ("w", on_w))
                   for i in range(len(ops))}
        assert {s for s in brought if stated[s].family == "non-lazy tensor"} == members
        assert found[1:3] == expected[1:3] and bool(brought - members) == ("relu" in on_u + on_w)
        assert found[0].keys() == expected[0].keys()
        for name, rule in found[0].items():
            assert rule[:-1] == expected[0][name][:-1] and set(rule[-1]) - brought == set(expected[0][name][-1]), name
        for premise in brought:
            carriers = {name for name, rule in found[0].items() if premise in rule[-1]}
            if premise == RANK_STABLE_LIMIT.name:
                assert carriers == two_sided_hidden(graph, param_geometry(graph))
                continue
            if stated[premise].family == "non-lazy tensor":      # 098d3409 attaches members to the non_lazy-bound rules
                assert carriers == set(d.bound.get("non_lazy", ())), premise
                continue
            where = "u" if "relu" in on_u else "w"
            if premise == INIT_KINK_DENSITY.name:      # every kink counts: a relu's input is U's or W's output (a
                # product of A's and its weight, not one Gaussian tensor's affine map) or a relu's output
                read = upstream_params([op.inputs[0] for op in graph.ops if of(op).scalar_function(op)])
                key = ("carried relu", "kink", where)
            else:
                resting = {name for name, claim in CLAIMS.items() if stated[premise] in claim.rests}
                kinds = {key[0] for key, readings in READINGS.items() if stated[premise] in readings} | {
                    key[0] for key in ATTAINS if key[2] in resting}     # its entries' op kinds
                read = upstream_params([op.inputs[0] for op in graph.ops if op.kind in kinds])
                key = ("carried relu", where)
            assert_carriers(carriers, read, key)


@pytest.mark.parametrize("kind, regime", [("tanh", True), ("stop", False)])
def test_an_op_that_does_not_carry_a_scale_is_its_read(kind, regime):
    """A tanh (bounded: its rule set reads its input against O(1)) and a stop-gradient (pinned by its rescaling) after
    U end U's reads there, carrying ops before them do not; the derivation stays order-free."""
    graph = equal_depth(on_u=("relu", kind, "scale"))
    end = next(op for op in graph.ops if op.output.name == "u1")
    u = next(op for op in graph.ops if op.output.name == "U")
    assert graph._scale_reads()[id(u.output)] == {(id(end), 0, regime)}
    assert rules(equal_depth(True, on_u=("relu", kind, "scale")), ADAM)[:3] == rules(graph, ADAM)[:3]


def named(graph, optimizer, name):
    """The parameters each ``name`` statement of the derivation is stated at."""
    return [", ".join(s.at) for s in derive_for(graph, optimizer).stated if s.name == name]


def certified(graph, optimizer):
    """The parameters of each exchange the derivation certifies (`exchange.certify`), its statement dropped."""
    d = derive_for(graph, optimizer)
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    return [c.params for c in d.exchange_certificates]


@pytest.mark.parametrize("combine, optimizer", [("contract", ADAM), ("mul", ADAM), ("add", ADAM), ("mul", SGD),
                                                ("add", SGD)], ids=["contract", "mul", "add", "mul_sgd", "add_sgd"])
def test_swapped_operands_derive_the_same_rules(combine, optimizer):
    """A commutative op's operand order is a spelling: swapping it changes no rule, issue or statement. Through a
    contraction U and W trade exactly (U c, W / c), and only the walk would rank them: the derivation splits the
    exchange equally (one rule for both), a gauge choice the exchange certificate shows trains as each order's point;
    a product or a sum bounds each alone."""
    expected = rules(pair(combine), optimizer)
    assert rules(pair(combine, swap=True), optimizer) == expected
    assert expected[0]["U"] == expected[0]["W"]
    assert certified(pair(combine), optimizer) == ([("U", "W")] if combine == "contract" else [])


@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_swapped_attention_scores_derive_the_same_rules(optimizer):
    """Scores k . q for q . k: the same rules. W_q c, W_k / c is exact, so q and k share the exchange's midpoint: the
    init the fused projection's one rule gives both."""
    expected = rules(scores(), optimizer)
    assert rules(scores(swap=True), optimizer) == expected
    assert expected[0]["q.weight"] == expected[0]["k.weight"]
    assert certified(scores(), optimizer) == [("k.weight", "q.weight")]
    fused = parameterize(derive_for(fused_qkv(), optimizer), optimizer)["qkv.weight"]
    assert expected[0]["q.weight"][1] == fused.init_std


def test_an_automorphic_tie_no_rescaling_relates_takes_its_symmetric_point():
    """U and W's sum also feeds a readout: the sum ties their scales, so U c, W / c no longer leaves the loss invariant
    (as it does without it); but exchanging U and W maps the graph onto itself, so both spellings derive the symmetric
    point: equal rules for U and W, stated on the derivation and on both rules."""
    exchange = {"U": Mono.of(width=1), "W": Mono.of(width=-1)}
    assert Rescalings.of(pair("contract")).exact(exchange)
    assert not Rescalings.of(pair("contract", coupled=True, separate=True)).exact(exchange)
    assert pair("contract", coupled=True, separate=True).automorphism({"U": "W", "W": "U"}) is not None
    for optimizer in (ADAM, SGD):
        expected = rules(pair("contract", coupled=True, separate=True), optimizer)
        assert rules(pair("contract", True, coupled=True, separate=True), optimizer) == expected
        assert expected[0]["U"] == expected[0]["W"]
        assert named(pair("contract", coupled=True, separate=True), optimizer, SYMMETRIC_POINT) == ["U, W"]
        assert all(SYMMETRIC_POINT in {s.name for s in rule.assumes}
                   for name, rule in parameterize(derive_for(pair("contract", coupled=True, separate=True), optimizer),
                                                  optimizer).items() if name in ("U", "W"))


def test_a_tie_neither_a_rescaling_nor_an_automorphism_relates_is_a_stated_selection():
    """With W's output through a relu no automorphism exchanges U and W either: the walk's order is a selection, stated
    on the derivation and on each of the two rules (and so in `parameterize(...).assumes`)."""
    graph = pair("contract", coupled=True, separate=True, relu=True)
    assert graph.automorphism({"U": "W", "W": "U"}) is None
    assert named(graph, ADAM, ORDER_SELECTION) == ["U, W"]
    found = parameterize(derive_for(graph, ADAM), ADAM)
    assert all(ORDER_SELECTION in {s.name for s in found[name].assumes} for name in ("U", "W"))
    assert ORDER_SELECTION not in {s.name for s in found["A"].assumes}


def walk_rules(monkeypatch, graph):
    """The rules at the operand walk's point: derived with no order choice checked."""
    from tensor_engine import solve
    with monkeypatch.context() as patch:
        patch.setattr(solve, "_order_choices", lambda *args, **kwargs: solve._Choices())
        return {name: (r.init_std, r.lr) for name, r in parameterize(derive_for(graph, ADAM), ADAM).items()}


def test_a_probe_out_of_case_split_budget_concludes_nothing(monkeypatch):
    """A probe whose case split runs out of budget neither splits nor selects: the tie is stated unchecked, on its
    rules, and the walk's point stays."""
    from tensor_engine import solve
    from tensor_engine.errors import CaseSplitLimitError
    real = solve._solve_axis

    def budgeted(*args, **kwargs):
        if solve.probing.get():
            raise CaseSplitLimitError("the case split over the desiderata's alternatives is too large")
        return real(*args, **kwargs)

    walk = walk_rules(monkeypatch, pair("contract"))
    monkeypatch.setattr(solve, "_solve_axis", budgeted)
    d = derive_for(pair("contract"), ADAM)
    assert not [s for s in d.stated if s.name in (EXCHANGE_MIDPOINT, SYMMETRIC_POINT, ORDER_SELECTION)]
    (unchecked,) = [s for s in d.stated if s.name == ORDER_UNCHECKED]
    assert unchecked.at == ("U", "W") and any("case split" in why for why in unchecked.reasons)
    found = parameterize(d, ADAM)
    assert all(unchecked in found[name].assumes for name in ("U", "W"))
    assert {name: (r.init_std, r.lr) for name, r in found.items()} == walk


def test_a_group_with_more_orders_than_the_cap_is_unchecked(monkeypatch):
    """Beyond `MAX_ORDERS` the orders are not solved: stated unchecked, not split."""
    from tensor_engine import solve
    walk = walk_rules(monkeypatch, pair("contract"))
    monkeypatch.setattr(solve, "MAX_ORDERS", 0)
    d = derive_for(pair("contract"), ADAM)
    assert named(pair("contract"), ADAM, ORDER_UNCHECKED) == ["U, W"]
    assert not [s for s in d.stated if s.name == EXCHANGE_MIDPOINT]
    assert {name: (r.init_std, r.lr) for name, r in parameterize(d, ADAM).items()} == walk


def test_an_automorphism_the_optimizer_breaks_is_no_symmetry():
    """U on Adam and W on SGD: the graph's automorphism exchanging them does not carry over to the derivation (the
    optimizer's data differ), so the tie is a stated selection, not a symmetric point."""
    from tensor_engine.calculus import Assignment
    mixed = Assignment([(lambda p, g: p.name == "W", SGD, None), (lambda p, g: True, ADAM, None)], "adam_sgd")
    graph = pair("contract", coupled=True, separate=True)
    assert graph.automorphism({"U": "W", "W": "U"}) is not None
    assert named(graph, mixed, ORDER_SELECTION) == ["U, W"]
    assert not named(graph, mixed, SYMMETRIC_POINT)


def test_an_automorphism_a_given_init_breaks_is_no_symmetry():
    """A given init on U alone (a derive input the graph does not carry) breaks the exchange too."""
    d = derive_for(pair("contract", coupled=True, separate=True), ADAM, init={"U": Mono.of(width=-1)})
    assert not [s for s in d.stated if s.name == SYMMETRIC_POINT]
    assert [", ".join(s.at) for s in d.stated if s.name == ORDER_SELECTION] == ["U, W"]


def test_a_feature_concat_reads_its_parts_alike():
    """U and W meet in a contraction and their concatenation feeds a readout: no rescaling relates the orders, but the
    automorphism does (a feature concat's equal parts are exchangeable), so both spellings derive one symmetric
    point."""
    expected = rules(pair("contract", coupled="concat", separate=True), ADAM)
    assert rules(pair("contract", True, coupled="concat", separate=True), ADAM) == expected
    assert expected[0]["U"] == expected[0]["W"]
    (point,) = [s for s in derive_for(pair("contract", coupled="concat", separate=True), ADAM).stated if s.name == SYMMETRIC_POINT]
    assert point.at == ("U", "W") and point.reasons == (
        "U: init n^-1 (over the orders n^(-3/2) to n^(-1/2)), update n^(-3/2) (over the orders n^-2 to n^-1)",
        "W: init n^-1 (over the orders n^(-3/2) to n^(-1/2)), update n^(-3/2) (over the orders n^-2 to n^-1)")


@pytest.mark.parametrize("combine", ["add", "mul", "contract", "concat", "lerp"])
def test_exchangeable_inputs_match_the_rules(combine):
    """A primitive declares two operands exchangeable (`Primitive.exchangeable_inputs`) exactly where its rules read
    them alike: the engine's evaluation of the graph at U's scales made unlike W's (and the op's own parameter's moved)
    gives the same output, change and parameter gradients with the operands swapped. A lerp's operands are read alike
    only while its weight is O(1) (its start's gradient dy (1 - w), its end's g + sigma): not exchangeable."""
    from tensor_engine.primitives import of
    from tensor_engine.solve import evaluate
    graph = pair(combine)
    (op,) = [op for op in graph.ops if op.output.name in ("s", "m")]
    d = derive_for(graph, ADAM)
    lowered = Mono.of(width=Fraction(-1, 3))
    scales = {**d.scales, "U": replace(d.scales["U"], sigma=d.scales["U"].sigma + lowered,
                                       mu=d.scales["U"].mu + lowered, grown=d.scales["U"].mu + lowered)}
    if op.param is not None:
        scales[op.param.name] = replace(scales[op.param.name], sigma=scales[op.param.name].sigma + lowered)

    def read(g):
        e = evaluate(g, scales, d.assumptions, d.evaluated_factors)
        return e.forward[op.output.name], e.delta[op.output.name], e.params["U"].grad, e.params["W"].grad

    alike = read(graph) == read(pair(combine, swap=True))
    assert alike == (of(op).exchangeable_inputs(op) == (0, 1)), (combine, alike)


def two_streams():
    """U and W meet in a contraction and each starts a pre-norm residual stream read through a final norm."""
    g = Graph()
    d, d_ff, k = g.dim("d", width=1), g.dim("d_ff", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    u, w = g.linear(h, (k, d), "U"), g.linear(h, (k, d), "W")
    outs = []
    for name, x in (("u", u), ("w", w)):
        s = g.stream(x, f"s{name}", depth=Mono.of(depth=1))
        a = g.act(g.linear(g.norm(s, f"ln{name}"), (k, d_ff), f"Wa{name}"), "relu", name=f"act{name}")
        s = g.residual(s, g.linear(a, (k, d), f"Wb{name}"), f"res{name}")
        outs.append(g.linear(g.norm(s, f"lnf{name}"), k, f"R{name}"))
    g.loss(g.add(g.contract(u, w, over=d, name="c"), g.add(*outs, "o"), "y"))
    return g


def test_moves_stream_tells_the_stream_directions_apart():
    """`Rescalings.moves_stream` is true exactly on the directions `gauges` labels `STREAM`, each spanned (exact only
    under the floored norms' statement). (On this graph the walk's
    alternative for U and W is no exact rescaling, the block weights staying put, so the order is a stated selection,
    not an exchange that moves the streams.)"""
    from tensor_engine.rescaling import STREAM, gauges
    graph = two_streams()
    rescaled = Rescalings.of(graph)
    directions = [(v, scope) for g in gauges(graph, ADAM) for v, scope in zip(g.basis, g.scopes)]
    assert {scope for _, scope in directions} >= {STREAM, None}
    for vector, scope in directions:
        moved = {p: Mono.of(width=x) for p, x in vector.items()}
        assert rescaled.spanned(moved) and rescaled.moves_stream(moved) == (scope == STREAM), (vector, scope)
    assert named(graph, ADAM, ORDER_SELECTION) == ["U, W"]


def test_an_unbounded_probe_concludes_nothing(monkeypatch):
    """A probe whose maximum is unbounded concludes nothing either: the tie is stated unchecked."""
    from tensor_engine import solve
    real = solve._solve_axis

    def unbounded(*args, **kwargs):
        if solve.probing.get():
            raise solve.Unbounded("a probe's objective is unbounded")
        return real(*args, **kwargs)

    monkeypatch.setattr(solve, "_solve_axis", unbounded)
    assert named(pair("contract"), ADAM, ORDER_UNCHECKED) == ["U, W"]
    assert not named(pair("contract"), ADAM, EXCHANGE_MIDPOINT)


def test_a_symmetry_the_optimizer_names_but_the_solve_does_not_see_holds():
    """U on Adam, W on Lion: the step structures `_for` hands the solve agree (sign-like, no rank cap), so
    the solve's problem is symmetric: both entry points (`derive_for`, and `derive` with `_for`'s assumptions) derive
    the symmetric point, identically."""
    from tensor_engine.calculus import Assignment
    from tensor_engine.solve import _for, derive
    mixed = Assignment([(lambda p, g: p.name == "W", LION, None), (lambda p, g: True, ADAM, None)], "mixed")
    graph = pair("contract", coupled=True, separate=True)
    for_ = derive_for(graph, mixed)
    direct = derive(graph, _for(graph, mixed, Assumptions()))
    for d in (for_, direct):
        assert [", ".join(s.at) for s in d.stated if s.name == SYMMETRIC_POINT] == ["U, W"]
    scales = [{n: (r.sigma, r.mu) for n, r in d.params.items()} for d in (for_, direct)]
    assert scales[0] == scales[1] and scales[0]["U"] == scales[0]["W"]


def test_a_restated_default_breaks_no_symmetry():
    """`structures` naming U at the update alignment it would take anyway (the default restated) changes nothing the
    solve reads: still the symmetric point."""
    restated = Assumptions(structures=(("U", Assumptions().update_alignment),))
    d = derive_for(pair("contract", coupled=True, separate=True), ADAM, restated)
    assert [", ".join(s.at) for s in d.stated if s.name == SYMMETRIC_POINT] == ["U, W"]


def exchangeable(build):
    """The declared exchangeable operands of the one op ``build`` makes from two (k, d) activations a and b."""
    from tensor_engine.primitives import of
    g = Graph()
    d, k = g.dim("d", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    out = build(g, g.linear(h, (k, d), "U"), g.linear(h, (k, d), "W"), d, k)
    return of(out.producer).exchangeable_inputs(out.producer)


def test_exchangeability_is_refused_where_operands_are_read_differently():
    """A contraction counting keys and queries differently (by its declared counts, or a finite key count), a concat
    along positions (their order is read downstream), and a concat of unequal parts declare no exchangeable
    operands; a three-part feature concat of equal parts declares all three."""
    assert exchangeable(lambda g, a, b, d, k: g.contract(a, b, over=d, name="s")) == (0, 1)
    assert exchangeable(lambda g, a, b, d, k: g.contract(a, b, over=d, name="s", queries=Mono.of(seq=1))) == ()
    assert exchangeable(lambda g, a, b, d, k: g.contract(a, b, over=d, name="s", key_count=4)) == ()
    assert exchangeable(lambda g, a, b, d, k: g.concat([a, b], (k, d), "c", along="positions")) == ()
    assert exchangeable(lambda g, a, b, d, k: g.concat(
        [a, g.linear(b, (k, g.dim("e", width=2)), "E")], (k, g.dim("de", width=2)), "c")) == ()
    assert exchangeable(lambda g, a, b, d, k: g.concat([a, b, a], (k, g.dim("d3", width=1)), "c")) == (0, 1, 2)


def test_coordinate_sensitive_readers_block_a_local_multiset_symmetry():
    permutation = {"U": "W", "W": "U"}
    scores = pair("contract")
    scores.keymask(scores.tensors["s"], "past", "window", count=2)
    assert scores.automorphism(permutation) is None
    joined = pair("concat")
    joined.spatial_transform(joined.tensors["m"], "crop", ("pad", (0, -1), 0.))
    assert joined.automorphism(permutation) is None


def test_a_contraction_whose_own_pairs_differ_keeps_its_operands_apart():
    """Keys growing with the sequence, queries fixed, then a window mask whose read narrows both counts alike: the
    contraction's attributes now agree, but its own pairs (`own_pairs`, what a swap transposes) still differ by
    direction, so its operands are not exchangeable."""
    from tensor_engine.primitives import of
    g = Graph(seq=Mono.of(seq=1))
    d, k = g.dim("d", width=1), g.dim("k")
    h = g.linear(g.input("x", g.dim("in"), encoding="dense"), (k, d), "A")
    s = g.contract(g.linear(h, (k, d), "U"), g.linear(h, (k, d), "W"), over=d, name="s", keys=Mono.of(seq=1),
                   queries=ONE)
    g.softmax(g.keymask(s, "m", "window", count=4), "p", mask="none")
    op = s.producer
    assert op.attrs["keys"] == op.attrs["queries"] and op.own_pairs.keys != op.own_pairs.queries
    assert of(op).exchangeable_inputs(op) == ()


def test_held_for_reads_every_field_its_classes_declare(monkeypatch):
    """`Assumptions.held_for` reads the fields `name_fields` declares: dropping `broadcast_means` from them makes two
    names that differ only there alike."""
    from tensor_engine import assumptions as declared
    from tensor_engine.assumptions import BroadcastMean
    held = Assumptions(broadcast_means=(("U", BroadcastMean(statistic="its mean", exponent=Mono.of(width=-1))),))
    assert held.held_for("U") != held.held_for("W")
    every = declared.name_fields()
    monkeypatch.setattr(declared, "name_fields", lambda: tuple(n for n in every if n.path != ("broadcast_means",)))
    assert held.held_for("U") == held.held_for("W")


def test_a_tensor_named_as_another_parameter_is_no_automorphism():
    """The graph's input renamed "W" while W's own output is renamed: exchanging U and W would map the name "W" to "U"
    as a parameter and keep it as a tensor (an input is fixed), so no one map of names exists."""
    graph = pair("contract")
    assert graph.automorphism({"U": "W", "W": "U"}) is not None
    for old, new in (("W", "W_out"), ("x", "W")):
        t = graph.tensors.pop(old)
        t.name = new
        graph.tensors[new] = t
    assert graph.automorphism({"U": "W", "W": "U"}) is None


@pytest.mark.parametrize("swapped", [False, True])
def test_an_automorphism_maps_each_tied_weights_initialising_use(swapped):
    """P and Q are each read by one-hot ids (base gain 1) and a dense input (1/8), P drawn at its ids read. Q drawn at
    its ids read too, an exchange of P and Q is an automorphism; drawn at its dense read (``swapped``), the exchange
    sends P's initialising use to a use of Q its entries are not drawn at (`Param.init_use`), so it is none. Outputs
    are renamed off the parameter names, as a traced graph's are, so only the initialising uses tell the two apart."""
    g = Graph()
    a, b = g.dim("a", base_size=64, width=1), g.dim("b", base_size=8)
    ids, x = g.input("ids", a), g.input("x", a, encoding="dense")
    p_ids, p_x = g.linear(ids, b, "P"), g.linear(x, b, "P_x", shared="P")
    q_x, q_ids = ((g.linear(x, b, "Q"), g.linear(ids, b, "Q_ids", shared="Q")) if swapped else
                  reversed((g.linear(ids, b, "Q"), g.linear(x, b, "Q_x", shared="Q"))))
    g.loss(g.add(g.add(p_ids, q_ids, "s_ids"), g.add(p_x, q_x, "s_x"), "logits"), CROSS_ENTROPY)
    for name in ("P", "Q"):
        t = g.tensors.pop(name)
        t.name = f"{name}_read"
        g.tensors[t.name] = t
    assert g.params["P"].init_use.inputs[0] is ids and (g.params["Q"].init_use.inputs[0] is x) is swapped
    assert (g.automorphism({"P": "Q", "Q": "P"}) is None) is swapped


def test_transpose_does_not_commute_with_an_untransposed_summand():
    graph = pair("contract", coupled=True)
    q, k = torch.tensor([1, 2]), torch.tensor([3, 5])
    bias = torch.tensor([0, 20])
    score = torch.outer(q, k)
    assert (score + bias).flatten().sort().values.tolist() == [3, 6, 25, 30]
    assert (score.T + bias).flatten().sort().values.tolist() == [3, 5, 26, 30]
    assert graph.automorphism({"U": "W", "W": "U"}) is None


def test_joined_axis_must_be_the_one_the_readout_contracts():
    g = Graph()
    d, k = g.dim("half", width=1), g.dim("joined", width=1)
    x = g.input("x", g.dim("in"), encoding="dense")
    u, w = (g.linear(x, (d, k), name) for name in ("U", "W"))
    joined = g.concat([u, w], (k, k), "joined")
    z = g.linear(joined, g.dim("out"), "read", over=(k,))
    g.loss(g.slice(z, (d, z.dims[-1]), "left", select={0: (0, 0.5)}))
    assert g.automorphism({"U": "W", "W": "U"}) is None
