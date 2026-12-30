"""Nondegeneracy: structural onset ("Theta(1) from step k"), exact-saddle rejection, and witness paths (preferred
LP duals) that verify as exact dual certificates."""
import dataclasses
from fractions import Fraction

import pytest

from tensor_engine.errors import CoreUnavailableWarning, DerivationError
from tensor_engine.objectives import CROSS_ENTROPY
from tensor_engine import (ADAM, MUON, SGD, Graph, Mono, copies, core, derive, derive_for, parameterize, primitives,
                           rule_memo, rules, solve)
from tensor_engine import nondegeneracy as nd
from tensor_engine.exponents import Affine, Var, mono_max
from tensor_engine.activations import ACTIVATIONS, at_zero
from tensor_engine.claims import attainment
from tensor_engine.assumptions import (ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, GROWN_MAP_ATTAINMENT,
                                       LOSS_INVARIANT_PARAMETER, NORM_EPS_NEGLIGIBLE)
from tensor_engine.onset import MOVED_VALUES, DegenerateInit, NoLimit, changed_alone, loss_ignored, orders, zero_at_init
from tensor_engine.claims import solver_certificates as sc
from tensor_engine.lp import verify
from tests.cached import cache
from tests.solver_corpus import NEGATIVE_DELTA, perturbed

from tensor_engine.primitives.base import EXACT, Base
from tensor_engine.primitives.depth_read import attnres_graph
from tensor_engine.model_zoo.models import (attention_block, deep_transformer, dropout_attention, dropout_mlp,
                                           dropout_stack, mlp, prenorm_mlp_stack)



# ----- onset -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_mup_zero_readout_features_move_from_step_2(act):
    on = nd.onset(mlp(act=act), zero=["W_out"])
    assert on.update == {"W_out": 1, "b_out": 1, "W_in": 2, "b_in": 2, "W_h1": 2, "b_h1": 2}
    assert on.change["h0"] == on.change["h1"] == 2          # features change from step 2
    assert on.change["W_out"] == 1                          # the logits from step 1
    assert on.nonzero["W_out"] == 1 and on.nonzero["h1"] == 0
    assert on.never == []


def test_random_init_everything_moves_at_step_1():
    for g in (mlp(), deep_transformer(), deep_transformer(stream="normalized"), deep_transformer(tied=True)):
        on = nd.onset(g)
        assert set(on.update.values()) == {1}
        assert all(k == 1 for t, k in on.change.items() if g.tensors[t].producer is not None)


def test_deep_transformer_zero_output_projections():
    on = nd.onset(deep_transformer(), zero=["W_o", "W_down", "unembed"])
    assert on.update["unembed"] == 1
    assert {p for p, k in on.update.items() if k == 2} == {"embed", "W_o", "W_down", "ln_f"}
    assert {p for p, k in on.update.items() if k == 3} == {"ln_attn", "W_q", "W_k", "W_v", "q_norm", "k_norm",
                                                          "ln_mlp", "W_up"}
    # the stream moves at step 2 (embedding and branch outputs), so every block tensor does too
    assert on.change["stream"] == on.change["scores"] == on.change["act"] == 2
    assert on.change["unembed"] == 1


def _double_zero(biases: bool) -> Graph:
    """x -> W1 -> [b1] -> relu -> W2 -> [b2] -> loss with W1, W2 zero-initialised (and zero biases)."""
    g = Graph()
    h = g.linear(g.input("x", g.dim("in")), g.dim("hidden", width=1), "W1", zero_init=True)
    if biases:
        h = g.bias(h, "b1")
    h = g.linear(g.act(h, "relu", "h"), g.dim("out"), "W2", zero_init=True)
    if biases:
        h = g.bias(h, "b2")
    g.loss(h)
    return g


@pytest.mark.parametrize("biases", [False, True])
def test_two_consecutive_zero_matrices_are_rejected(biases):
    with pytest.raises(DegenerateInit, match="exact saddle"):
        nd.onset(_double_zero(biases))
    on = nd.onset(_double_zero(biases), strict=False)
    assert on.never == ["W1", "W2"] + (["b1"] if biases else [])
    assert on.update.get("b2") == (1 if biases else None)
    assert issubclass(DegenerateInit, solve.DerivationError)


def test_zero_matrices_with_live_bias_or_sigmoid_are_not_saddles():
    # a nonzero bias (or sigmoid(0) = 1/2) between the zero matrices feeds the readout from step 1
    on = nd.onset(mlp(zero_bias=False), zero=["W_h1", "W_out"])
    assert (on.update["W_out"], on.update["W_h1"], on.update["W_in"]) == (1, 2, 3)
    on = nd.onset(mlp(act="sigmoid"), zero=["W_h1", "W_out"])
    assert (on.update["W_out"], on.update["W_h1"], on.update["W_in"]) == (1, 2, 3)
    with pytest.raises(DegenerateInit):                 # relu(0) = 0 and zero biases: dead
        nd.onset(mlp(), zero=["W_h1", "W_out"])


def test_a_zero_input_to_a_norm_passes_gradients_but_is_flagged():
    """Zero embedding: every norm sees 0, whose executed Jacobian is gain / sqrt(eps) (nonzero), so the embedding
    still updates at step 1; the eps-dominated norms are listed (their unit-output lower bound fails)."""
    on = nd.onset(deep_transformer(), zero=["embed"])
    assert on.update["embed"] == 1 and on.never == []
    assert on.eps_dominated == ["ln_attn", "q_norm", "k_norm", "ln_mlp", "ln_f"]
    assert nd.onset(deep_transformer()).eps_dominated == []


def test_a_fixed_norm_eps_outgrowing_its_moment_is_reported():
    """The attention output `attn_norm` normalises starts at seq^-1/2 (an average over the keys of values of dense
    features of their own), so its fixed eps outgrows the second moment along seq; over values of the queries' tokens,
    a vocabulary growing like the width, the read is max(seq^-1/2, width^-1/2) (`overlap.decide`), each term
    constant along the other's axis, so no single-axis crossover; deep_transformer's norms read order-one inputs."""
    d = derive_for(attention_block(output="norm", unit=True, own_values=True, value_encoding="dense"), ADAM)
    assert d.issues == [] and d.eps_crossovers() == {("attn_norm", "seq")}
    shared = derive_for(attention_block(output="norm", unit=True, vocab=Mono.of(width=1)), ADAM)
    assert shared.forward["attn"] - shared.forward["W_v"] == mono_max([Mono.of(seq="-1/2"), Mono.of(width="-1/2")])
    assert shared.issues == [] and shared.eps_crossovers() == set()
    assert derive_for(deep_transformer(), ADAM).eps_crossovers() == set()


@pytest.mark.parametrize("kind, clamp, grows, moment, eps", [
    ("rms", False, True, "n^-1", 1e-3), ("l2", False, True, "1", 1e-3 / 8), ("l2", False, False, "n^-1", 1e-3 / 8),
    ("l2", True, False, "n^-1", 1e-6 / 8)])
def test_a_norm_adds_eps_to_the_mean_or_the_sum_of_squares(kind, clamp, grows, moment, eps):
    """RMS adds eps to the mean square, L2 to the sum over the normalised dims (eps per base entry), a clamp weighs eps^2
    against it: over a growing dim the sum keeps an n^-1/2 input's moment at order one."""
    g = Graph()
    over = g.dim("d", width=int(grows), base_size=8)
    op = g.norm(g.input("x", over, encoding="dense"), "y", gain=False, kind=kind, eps=1e-3, clamp=clamp).producer
    found, ratio, side = primitives.of(op).eps_moment(op, [Mono.of(width="-1/2")], [Base(1.0, EXACT)])
    assert str(found) == moment and ratio == pytest.approx(eps, rel=1e-12) and side == EXACT
    assert primitives.of(op).eps_moment(op, [Mono.of(width="-1/2")], [Base(1e-2, EXACT)])[1] == pytest.approx(eps * 1e4, rel=1e-12)
    assert primitives.of(op).eps_moment(op, [Mono.of(width="-1/2")], [None])[1:] == (pytest.approx(eps), "unit")


def test_renormalising_ops_add_eps_to_their_sources_moments():
    """nGPT's normalised residual renormalises the stream; a depth read's keys normalise each source (the smallest moment
    decides); a plain residual and a norm with eps = 0 add no eps."""
    small, unit = Mono.of(width="-1/2"), Mono()
    normalized = next(op for op in deep_transformer(stream="normalized").ops if op.kind == "residual")
    plain = next(op for op in deep_transformer().ops if op.kind == "residual")
    read = next(op for op in attnres_graph().ops if op.kind == "depth_read" and len(op.inputs) == 2)
    g = Graph()
    exact = g.norm(g.input("x", g.dim("d", width=1), encoding="dense"), "y", gain=False, eps=0).producer
    assert str(primitives.of(normalized).eps_moment(normalized, [small, unit], [1.0, 1.0])[0]) == "n^-1"
    assert str(primitives.of(read).eps_moment(read, [unit, small], [1.0, 1.0])[0]) == "n^-1"
    assert primitives.of(plain).eps_moment(plain, [small, unit], [1.0, 1.0]) is None
    assert primitives.of(exact).eps_moment(exact, [small], [1.0]) is None


def test_unknown_zero_parameter():
    with pytest.raises(ValueError):
        nd.onset(mlp(), zero=["nope"])


def test_a_concat_gradient_slice_is_exact_given_representative_selection_and_its_training_term_upper_only():
    table = nd.attains_table()      # an exchangeable rule set numbers every input as input 0
    assert table[("concat", "backward", "select_forward", 0, "in0: g")] == ("exact", "given representative selection")
    status, reason = table[("concat", "backward", "select_forward", 0, "in0: g+x0-x1")]
    assert status == "upper_only" and reason.startswith("training term"), reason


# ----- witness paths -----------------------------------------------------------------------------------------

RUNS = {
    "MlpSgd": lambda: derive_for(mlp(), SGD),
    "MlpAdam": lambda: derive_for(mlp(), ADAM),
    "MlpMuon": lambda: derive_for(mlp(), MUON),
    "DeepTransformerAdam": lambda: derive_for(deep_transformer(), ADAM, init_independent_of=("depth",)),
}


@pytest.fixture(scope="module")
def results():
    return {name: nd.witnesses(run) for name, run in RUNS.items()}


@pytest.mark.parametrize("name", list(RUNS))
def test_witnesses_are_valid_dual_certificates(results, name):
    derivation, sets = results[name]
    assert sets
    for ws in sets:
        assert verify(ws.certificate, piece=True) == []
        assert verify(perturbed(ws.certificate, NEGATIVE_DELTA), piece=True) != []
        assert set(ws.witnesses) == {ws.certificate.names[t] for t in ws.certificate.order}
        for w in ws.witnesses.values():
            assert w.preferred and w.rows and all(y > 0 for y in w.dual.values())
            # every path ends in a bound: a stability row or a rule's own requirement
            assert any(ws.rows[r].cls in ("stability", "requirement") for r in w.rows)


@pytest.mark.parametrize("name", list(RUNS))
def test_preferred_duals_are_no_harder_than_highs(results, name):
    """The re-solve picks, on the same optimal dual face, a dual of least penalty (HiGHS's is also on it)."""
    _, sets = results[name]
    for ws in sets:
        weights = [nd.PENALTY[r.cls] for r in ws.rows]
        for w in ws.witnesses.values():
            mine = sum(weights[r] * y for r, y in w.dual.items())
            highs = sum(weights[r] * y for r, y in w.highs.items())
            assert 0 < mine <= highs * Fraction(1000001, 1000000)


# the attained-change variables: a weight's own update is attained only where its update action is (Adam's sign
# coherence; W_in's one-hot lookup, x^T x = 1, under every optimizer, so W_in, b_in and h0 change wholly attained).
# SGD's / Muon's update action on W_h1's and W_out's dense inputs is upper-only, so their rows compare their attained
# terms alone (`Build.attained_compared`): the same variables as Adam's, without Adam's two grown rows
ATTAINED = {"MlpSgd": (64, ("W_h1", "W_out", "b_h1", "b_out", "h1")),
            "MlpAdam": (66, ("W_h1", "W_out", "b_h1", "b_out", "h1")),
            "MlpMuon": (64, ("W_h1", "W_out", "b_h1", "b_out", "h1"))}


def test_preferred_supports_are_short(results):
    """The plan's prototype: 22 / 52 rows (MLPs; 64 / 66 with the attained-change variables and their bounds,
    `solve._build_rows`' ``partial``, relu changes among them: attained by claims.ACT_RELU_CHANGE; Adam's two grown
    rows below) and 38 / 198 (deep transformer, depth solve)."""
    for name, (rows, attained) in ATTAINED.items():
        _, (ws,) = results[name]
        used = {r for w in ws.witnesses.values() for r in w.rows}
        assert sorted(n for n in ws.certificate.names if n.startswith("A")) == [f"Ashared[{p}]" for p in attained]
        assert len([r for r in ws.rows if r.cls != "desideratum"]) == rows and len(used) <= 24
    _, sets = results["DeepTransformerAdam"]
    depth = next(ws for ws in sets if ws.axis == "depth")
    assert len({r for w in depth.witnesses.values() for r in w.rows}) <= 40


def test_adams_grown_rows_rest_on_their_stated_premise(results):
    """Adam's extra rows: W_h1's and W_out's update acting on their input's change, attained (sign coherence) given
    `ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR`, which the derivation states; SGD's update action is upper-only."""
    for name, owners in (("MlpAdam", ["W_h1", "W_out"]), ("MlpSgd", [])):
        _, (ws,) = results[name]
        grown = [r for r in ws.rows if r.cls == "grown" and r.why.startswith("term of Ashared[W")]
        assert [(r.why, r.owner) for r in grown] == [(f"term of Ashared[{w}]", w) for w in owners]
        assert all([(c.source, c.index) for c in r.cited] == [("sign_update_coherence", 0)] for r in grown)
    assert ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR.name in {s.name for s in results["MlpAdam"][0].stated}


def _path(ws, target):
    return [ws.rows[r] for r in ws.witnesses[target].rows]


def test_mup_readout_witnesses(results):
    _, (ws,) = results["MlpAdam"]
    mu = _path(ws, "mu[W_out]")
    # init-forward rows up to the readout's input, its own update, its stability row
    assert [r.cls for r in mu] == ["init"] * 6 + ["update", "stability"]
    assert mu[-2].why == "term of Dshared[W_out]"
    assert [(c.source, c.index) for c in mu[-2].cited] == [("sign_update_coherence", 0)]
    sigma = _path(ws, "sigma[W_out]")
    # sigma = -1 binds through W_out's random part acting on a feature change built through W_out^T (the propagation
    # split's coherent term: a readout's input change is all built through its own transpose)
    local = [r for r in sigma if r.cls == "local"]
    assert [r.why for r in local] == ["term of Dlocal[W_out]"]
    assert [(c.source, c.index) for c in local[0].cited] == [("propagation_split", 0)]


@pytest.mark.parametrize("name, claim", [("MlpSgd", "aligned_update_action"), ("MlpMuon", "flat_update_action")])
def test_own_update_rows_cite_the_update_action(results, name, claim):
    _, (ws,) = results[name]
    row = next(r for r in _path(ws, "mu[W_h1]") if r.cls == "update")
    assert [(c.source, c.index) for c in row.cited] == [(claim, 0)]


def test_residual_multiplier_binds_through_depth_coherence(results):
    derivation, sets = results["DeepTransformerAdam"]
    depth = next(ws for ws in sets if ws.axis == "depth")
    for name in ("res_attn", "res_mlp"):
        rows = _path(depth, f"alpha[{name}]")
        stream = [r for r in rows if r.cls == "stream"]
        assert len(stream) == 1 and stream[0].assumption == GROWN_MAP_ATTAINMENT.name
        assert nd.row_status(stream[0], {})[0] == "assumption"


def test_grown_propagation_rows_retain_delta_claim_and_input_role():
    graph = prenorm_mlp_stack(Mono.of(depth="-1/2"))
    _, sets = nd.witnesses(
        lambda: derive_for(graph, SGD, init_independent_of=("depth",), init={"W_b": "zero"})
    )
    depth = next(ws for ws in sets if ws.axis == "depth")
    row = next(
        row for row in depth.rows
        if row.why == "term of Dprop_grown[act]"
    )

    assert row.cls == "prop"
    assert row.symbols == (("dx0", Fraction(1)),)
    assert [(ref.source, ref.index) for ref in row.cited] == [("act_relu_change", 0)]
    assert [key.role for key in row.cited] == ["relu: dx0"]


def test_capture_does_not_change_the_derivation(results):
    derivation, _ = results["MlpAdam"]
    plain = derive_for(mlp(), ADAM)
    assert {n: (r.sigma, r.mu) for n, r in derivation.params.items()} == \
        {n: (r.sigma, r.mu) for n, r in plain.params.items()}
    assert rules.forward.__module__ == "tensor_engine.rules"      # patches removed
    captured, _ = nd._capture(lambda: derive_for(mlp(), ADAM))
    assert [[(str(expr), str(why)) for expr, why in call.rows] for call in captured] == \
        [[(str(expr), str(why)) for expr, why in call.rows] for call in sc.capture(lambda: derive_for(mlp(), ADAM))]


# ----- report ------------------------------------------------------------------------------------------------

def test_row_status_reads_the_attains_table(results):
    _, (ws,) = results["MlpAdam"]
    mu = _path(ws, "mu[W_out]")
    values = {("linear", "forward", "linear_init_forward", 0): ("exact", ""),
              ("act", "forward", "act_relu_forward", 0): ("lower", "some_lower_claim"),
              ("linear", "delta", "sign_update_coherence", 0): ("upper_only", "P_eff assumption")}
    table = {key: values[key[:4]] for r in mu for key in r.cited if key[:4] in values}
    status = {r.why: nd.row_status(r, table) for r in mu}
    assert status["term of F[W_h1]"] == ("attained", ["linear_init_forward"])
    assert status["term of F[h1]"] == ("attained", ["some_lower_claim"])
    assert status["term of Dshared[W_out]"] == ("upper_only", ["sign_update_coherence#0: P_eff assumption"])
    assert status["W_out changes by O(1) per step"] == ("target", [])
    bias = next(r for r in mu if r.why == "term of F[b_h1]")       # a key the table lacks: flagged, by name
    assert nd.row_status(bias, table) == ("uncited", [str(tuple(key)) for key in bias.cited])
    # a norm gain's own update enters its change as is: the pseudo-source of the table
    _, sets = results["DeepTransformerAdam"]
    row = next(r for r in _path(sets[0], "mu[ln_attn]") if r.cls == "update")
    assert [(c.source, c.index) for c in row.cited] == [("passthrough", 0)]


def test_every_witness_row_is_in_the_positivity_table(results):
    """Integration with `claims.positivity.ATTAINS`: every key a witness path relies on is the row's own op kind and
    direction and has an entry."""
    table = attainment.attains_table()
    assert table
    upper_at_init = set()
    for name, (derivation, sets) in results.items():
        for ws in sets:
            for w in ws.witnesses.values():
                for r in w.rows:
                    row = ws.rows[r]
                    status, _ = nd.row_status(row, table)
                    assert status != "uncited", (name, row.why, row.cited)
                    if row.cls in ("stability", "requirement"):
                        continue
                    direction = "forward" if row.init else "delta"
                    assert row.cited and all(key[:2] == (row.op_kind, direction) and key in table
                                             for key in row.cited), (name, row.why, row.cited)
                    # a factor's alternatives are terms of one value of one claim (a helper gain equal to several of
                    # its terms); distinct claims are separate factors, all needed
                    assert all(len({key.source for key in factor}) == 1 for form in row.cites for reading in form
                               for factor in reading.factors), (name, row.why, row.cites)
                    # what a row's status implies of its readings (`test_readings_..._claim_reading` the cases)
                    good = [[all(any(attainment.gated(key, table[key], lambda: row.holds)[0] in ("exact", "lower")
                                     for key in factor) for factor in reading.factors) for reading in form]
                            for form in row.cites]
                    if status == "attained":
                        assert all(any(form) for form in good), (name, row.why, row.cites)
                    if all(all(form) for form in good):
                        assert status == "attained", (name, row.why, row.cites)
                    if row.cls == "init" and status != "attained":
                        upper_at_init.add((row.op_kind, row.fn, row.why))
    # every init row is attained (GELU's too since exact GELU is formalized: act_gelu_lower)
    assert upper_at_init == set()


def test_readings_are_alternatives_only_through_a_shared_claim_reading():
    """Two rule terms of a row's value are alternatives (one attained attains the row) only as terms of one claim
    reading (summands of its nonnegative identity): readings of unrelated claims, two reads of one claim, and a chain
    A, (A, C), C (C attained) each leave a reading uncovered."""
    key = lambda claim, term: attainment.Key("op", "delta", claim, term, "dx0")
    table = {key("a", 0): ("upper_only", "an assumption"), key("a", 1): ("exact", ""),
             key("c", 0): ("exact", ""), key("p", 0): ("exact", "")}

    def status(*readings):
        form = tuple(attainment.Reading(tuple((key(*k),) for k in keys), frozenset(instances))
                     for keys, instances in readings)
        return nd.row_status(nd.RowInfo(0, "term of Dshared[x]", "update", "Dshared", "x", "x", "op", False,
                                        cites=(form,)), table)[0]
    assert status(((("a", 0),), {"r1"}), ((("a", 1),), {"r1"})) == "attained"          # one reading's summands
    assert status(((("a", 0),), {"r1"}), ((("a", 1),), {"r2"})) == "upper_only"        # two reads of one claim
    assert status(((("a", 0),), {"r1"}), ((("p", 0),), {"r3"})) == "upper_only"        # unrelated claims
    assert status(((("a", 0),), {"r1"}), ((("a", 0), ("c", 0)), {"r1", "r4"}), ((("c", 0),), {"r4"})) == "upper_only"
    assert status(((("a", 1),), {"r1"}), ((("a", 1), ("c", 0)), {"r1", "r4"}), ((("c", 0),), {"r4"})) == "attained"


def test_report_joins_exponents_onset_and_witnesses():
    derivation, on, sets, reports = nd.nondegeneracy(lambda: derive_for(mlp(), ADAM, init={"W_out": "zero"}))
    by_name = {r.name: r for r in reports}
    assert by_name["W_out"].sigma is None and by_name["W_out"].onset == 1
    assert by_name["W_h1"].onset == 2
    rows = by_name["W_h1"].witness["mu[W_h1] @ width"]
    update = next(w for w in rows if w.row.cls == "update")
    assert update.onset == 2 and update.multiplier == Fraction(1)
    assert all(w.onset == 0 for w in rows if w.row.cls == "init")
    text = nd.format_report(reports)
    assert "W_h1: sigma = n^(-1/2), mu = n^-1, update from step 2" in text


def test_report_flags_assumption_rows(results):
    derivation, sets = results["DeepTransformerAdam"]
    reports = {r.name: r for r in nd.report(derivation, sets)}
    assert reports["res_attn"].kind == "factor"
    assert any("grown-map change of stream stream: assumption" == f for f in reports["res_attn"].flags)


def test_derive_rejects_a_saddle_init():
    with pytest.raises(DegenerateInit, match="exact saddle"):
        derive_for(mlp(), SGD, init={"W_h1": "zero", "W_out": "zero"})
    derive_for(mlp(zero_bias=False), SGD, init={"W_h1": "zero", "W_out": "zero"})   # live biases: not a saddle


def test_activation_zero_facts_come_from_the_executed_table():
    facts = {fn: at_zero(fn) for fn in ("identity", "relu", "tanh", "gelu", "silu", "sigmoid")}
    assert facts == {"identity": (True, False), "relu": (True, True), "tanh": (True, False),
                     "gelu": (True, False), "silu": (True, False), "sigmoid": (False, False)}
    with pytest.raises(DerivationError):
        at_zero("cos")


def test_traced_biases_keep_their_actual_init():
    """A traced bias is zero-initialised only if PyTorch initialised it to zero: default nn.Linear biases are not,
    so zeroing fc2.weight and head.weight is no saddle (fc2.bias feeds the head from step 1)."""
    import torch
    from torch import nn

    from tensor_engine.frontend import trace

    class M(nn.Module):
        def __init__(self, w, zero_biases=False):
            super().__init__()
            self.fc1, self.fc2, self.head = nn.Linear(16, w), nn.Linear(w, w), nn.Linear(w, 8)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.head.weight)
            if zero_biases:
                for layer in (self.fc1, self.fc2, self.head):
                    nn.init.zeros_(layer.bias)

        def forward(self, x):
            return self.head(torch.relu(self.fc2(torch.relu(self.fc1(x)))))

    t = trace(M, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"})
    assert not t.graph.params["fc2.bias"].zero_init and t.graph.params["head.weight"].zero_init
    on = nd.onset(t.graph)
    assert (on.update["head.weight"], on.update["fc2.weight"], on.update["fc1.weight"]) == (1, 2, 3)
    derive(t.graph)
    zeroed = trace(lambda w: M(w, zero_biases=True), lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"})
    assert zeroed.graph.params["fc2.bias"].zero_init
    with pytest.raises(DegenerateInit):
        derive(zeroed.graph)


# ----- dropout graphs: the noise channels' rows -------------------------------------------------------------------------

@cache
def _dropout_witnesses(build):
    g = build()
    return g, nd.nondegeneracy(lambda: derive_for(g, ADAM, init_independent_of=("depth",)))[2]


@pytest.mark.parametrize("graph", [dropout_mlp, lambda: dropout_stack(Fraction(1)), dropout_attention],
                         ids=["mlp", "stack", "attention"])
def test_noise_rows_of_dropout_graphs_are_classified_and_cite_their_claims(graph):
    """A graph with a mask source gets the noise channels' rows ("noise <= 1" at every tensor the noise reaches): each is
    a "noise" row of its own channel citing the claims its op's noise rule used (the mask's own injection cites
    claims.DROPOUT_NOISE, attained exactly), and the report still verifies as exact dual certificates."""
    g, sets = _dropout_witnesses(graph)
    rows = [r for s in sets for r in s.rows if r.channel is not None and r.channel.startswith("N")]
    assert rows and {r.cls for r in rows} == {"noise"}
    injected = [r for r in rows if any(key.source == "dropout_noise" for key in r.cited)]
    assert injected and all(nd.row_status(r)[0] == "attained" for r in injected)
    sources = {r.owner for r in injected}
    assert sources == {op.output.name for op in g.ops if op.kind == "dropout"}
    for s in sets:
        assert verify(s.certificate, piece=True) == []


# ----- invariances: a loss shift-invariant parameter never moves -------------------------------------------------------
def test_a_key_bias_is_invariant_through_the_softmax():
    """A bias on the keys adds q . b0 to every score of a query: softmax shift invariance, so its gradient is exactly zero
    (the executed graph agrees) and it is not stepped, zero at init its op dropped (`onset.untrained`,
    `Derivation.unstepped`); the query and value biases are not invariant, and neither is a key bias that is rotated (rope) or normalised after the
    bias."""
    import torch

    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.model_zoo.models import gpt

    graph = gpt(2)
    assert nd.onset(graph).unused == ["b_k0", "b_k1"]
    d = derive_for(graph, ADAM)
    held = parameterize(d, ADAM)
    for name in ("b_k0", "b_k1"):
        assert name not in d.params and d.unstepped[name][0] is LOSS_INVARIANT_PARAMETER and held[name].lr is None
    assert all(held[name].lr is not None for name in ("b_q0", "b_v0", "b_q1", "b_v1"))
    base = {"vocab": 16, "ctx": 8, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32}
    torch.manual_seed(0)
    model = GraphModel(graph, d, parameterize(d, ADAM), Shape(base, {"width": 1.0}, {})).double()
    ids = torch.randint(0, 16, (3, 8))
    from tensor_engine.torch_ops import ENCODINGS
    inputs = {"tokens": ENCODINGS["one_hot"].build(ids, 16).double(),
              "positions": ENCODINGS["position_index"].build(torch.zeros(3, 8, dtype=torch.long), 8).double()}
    (logits,), _ = model(None, inputs=inputs)
    torch.nn.functional.cross_entropy(logits.reshape(-1, 16), torch.randint(0, 16, (24,))).backward()
    norms = {key.split("__")[0]: p.grad.norm().item() for key, p in model.params.items() if p.grad is not None}
    assert norms["b_k0"] < 1e-12 and norms["b_k1"] < 1e-12
    assert min(norms[n] for n in ("b_q0", "b_v0", "b_q1", "b_v1")) > 1e-6


def _gain_before_norm(where, eps=0.0):
    """tokens -> embed -> a gain ``s`` placed by ``where(graph, h, s_dims) -> norm input`` -> RMSNorm (default eps 0, so
    the invariance is exact up to rounding) -> head."""
    def build(dims):
        g = Graph()
        vocab, d = g.dim("vocab"), g.dim("d", width=1)
        h = g.linear(g.input("tokens", vocab), d, "embed")
        g.loss(g.linear(g.norm(where(g, h, dims(d)), "ln", eps=eps), vocab, "head"))
        return g
    return build


GAIN_PLACEMENTS = {
    "direct": lambda g, h, dims: g.gain(h, "s", dims),                                     # the fuzzer's norm(gain(x))
    "through_relu_linear": lambda g, h, dims: g.linear(g.act(g.gain(h, "s", dims), "relu", name="a"), h.dims[-1], "W"),
    "one_summand": lambda g, h, dims: g.add(g.gain(h, "s", dims), g.linear(h, h.dims[-1], "W"), "sum"),
}


@pytest.mark.parametrize("placement, scalar, invariant", [
    ("direct", True, True), ("through_relu_linear", True, True),
    ("direct", False, False), ("through_relu_linear", False, False), ("one_summand", True, False)])
def test_a_gain_rescaling_a_norms_whole_input_gets_no_optimizer_coefficients(placement, scalar, invariant):
    """A one-entry gain whose every path to the loss rescales a norm's whole input (through position-wise homogeneous
    ops) has an identically zero gradient wherever it is nonzero (the executed graph agrees): the derivation does not
    step it (no update) and its rule has no lr, eps or weight decay, stated. A per-feature gain, or one on one summand
    of a sum, is not invariant and keeps its rule."""
    import torch

    from tensor_engine.torch_bridge import param_groups
    from tensor_engine.torch_model import GraphModel, Shape

    graph = _gain_before_norm(GAIN_PLACEMENTS[placement])(lambda d: () if scalar else (d,))
    assert ("s" in nd.onset(graph).unused) is invariant
    d = derive_for(graph, ADAM)
    assert (d.params["s"].mu is None and set(d.unstepped) == {"s"}) is invariant
    rules = parameterize(d, ADAM)
    s = rules["s"]
    coefficients = (s.lr, s.eps, s.weight_decay, s.one_minus_beta1, s.one_minus_beta2)
    assert (coefficients == (None,) * 5 and s.assumes == (LOSS_INVARIANT_PARAMETER,)) is invariant
    assert all(c is not None for c in coefficients) is not invariant
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape({"vocab": 8, "d": 16}, {"width": 1.0}, {})).double()
    with torch.no_grad():
        model.params["s__0"].fill_(1.7)                 # away from its init: zero gradient at every nonzero value
    (logits,), _ = model(None, inputs={"tokens": torch.eye(8, dtype=torch.float64)})
    torch.nn.functional.cross_entropy(logits, torch.arange(8)).backward()
    grads = {key.split("__")[0]: p.grad.norm().item() for key, p in model.params.items()}
    assert (grads["s"] < 1e-12 * grads["embed"]) is invariant
    groups = param_groups(model.params, rules, {"width": 1.0}, 1e-3, 1e-8, engine_name=lambda k: k.rsplit("__", 1)[0],
                          base_betas=(0.9, 0.99), base_weight_decay=0.1, stock=True)
    assert ("s__0" in [g["name"] for g in groups]) is not invariant


def test_a_zero_init_scalar_gain_before_a_norm_is_not_invariant():
    """At zero the norm's input is zero, its eps sets the output and the gain's gradient is not zero: no invariance
    (onset only: the gain's rules need a random init, so a zero-init gain is not derived). An eps-free norm of a zero
    input is 0 / 0, set by no eps (`tests/test_divisor_zeros.py`)."""
    graph = _gain_before_norm(GAIN_PLACEMENTS["direct"], eps=1e-5)(lambda d: ())
    assert "s" in nd.onset(graph).unused and "s" not in nd.onset(graph, zero=["s"]).unused


def test_a_scalar_gain_before_an_eps_dominated_norm_is_trained():
    """A zero-init matrix before the gain makes the norm's input zero at init, so its eps sets the output and its scale
    invariance does not hold: the gain's gradient is not zero (the executed graph agrees, the matrix small) and it
    keeps its rule."""
    import torch

    from tensor_engine.torch_model import GraphModel, Shape

    g = Graph()
    vocab, d = g.dim("vocab"), g.dim("d", width=1)
    w = g.linear(g.linear(g.input("tokens", vocab), d, "embed"), d, "W", zero_init=True)
    g.loss(g.linear(g.norm(g.gain(w, "s", ()), "ln", eps=1e-5), vocab, "head"))
    on = nd.onset(g)
    assert on.eps_dominated == ["ln"] and "s" not in on.unused
    derivation = derive_for(g, ADAM)
    rules = parameterize(derivation, ADAM)
    assert derivation.unstepped == {} and rules["s"].lr is not None and rules["s"].weight_decay is not None
    torch.manual_seed(0)
    model = GraphModel(g, derivation, rules, Shape({"vocab": 8, "d": 16}, {"width": 1.0}, {})).double()
    with torch.no_grad():
        model.params["W__0"].normal_(0.0, 1e-4)
    (logits,), _ = model(None, inputs={"tokens": torch.eye(8, dtype=torch.float64)})
    torch.nn.functional.cross_entropy(logits, torch.arange(8)).backward()
    assert model.params["s__0"].grad.norm() > 1e-6 * model.params["embed__0"].grad.norm()


def _attention(keys):
    """One attention layer whose key path is built by ``keys(graph, k) -> tensor`` from the projected keys."""
    g = Graph()
    vocab, d, heads, hd = g.dim("vocab"), g.dim("d_model", width=1), g.dim("heads", width=1), g.dim("head_dim")
    h = g.linear(g.input("tokens", vocab), d, "embed")
    q = g.bias(g.linear(h, (heads, hd), "W_q"), "b_q")
    k = keys(g, g.bias(g.linear(h, (heads, hd), "W_k"), "b_k"))
    o = g.attend(g.softmax(g.contract(q, k, over=hd, name="scores", scale=None, free_axes=("width",)), "probs"),
                 g.linear(h, (heads, hd), "W_v"), "att")
    g.loss(g.linear(g.reshape(o, (d,), "merge"), vocab, "unembed"))
    return g


@pytest.mark.parametrize("keys, null", [(lambda g, k: k, True),
                                        (lambda g, k: g.rope(k, "rope", over=k.dims[-1]), False),
                                        (lambda g, k: g.norm(k, "qk_norm", over=(k.dims[-1],)), False)])
def test_only_a_position_wide_key_shift_is_invariant(keys, null):
    assert (nd.onset(_attention(keys)).unused == ["b_k"]) is null


# ----- copy symmetry: identical streams at the first block ---------------------------------------------------

def read_graph(distinct: bool, normalised: bool = True) -> Graph:
    """tokens -> n streams (copies of one embedding, or distinct per-stream embeddings) -> a gated read of the streams
    (weights from a learned projection) -> optionally a normalisation -> head."""
    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    tokens = g.input("tokens", vocab)
    start = (g.linear(tokens, (n, d), "embed") if distinct
             else g.expand(g.linear(tokens, d, "embed"), (n, d), "copies", new=(0,)))
    streams = g.stream(start, "stream", depth=Mono.of(depth=1))
    xh = g.norm(streams, "xh", over=(n, d))
    weights = g.act(g.linear(xh, (n,), "W_gate"), "sigmoid", name="A")
    read = g.mix(weights, streams, n, "read")
    out = g.norm(read, "ln") if normalised else read
    g.loss(g.linear(out, vocab, "head"))
    return g


def test_loss_read_is_not_invariant_despite_a_normalising_consumer():
    import torch

    from tensor_engine.torch_model import GraphModel, Shape
    from tensor_engine.onset import block_null
    from tensor_engine.parameterization import parameterize

    graph = read_graph(distinct=False)
    graph.loss(graph.tensors["read"], CROSS_ENTROPY)
    assert block_null(graph) == frozenset()
    torch.manual_seed(0)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 8, "d": 8, "n": 3}, {"width": 1, "depth": 1}, {})).double()
    outputs, _ = model(None, inputs={"tokens": torch.eye(8, dtype=torch.float64)})
    torch.nn.functional.cross_entropy(outputs[-1], torch.arange(8)).backward()
    assert model.params["W_gate__0"].grad.norm().item() > 1e-6


def test_identical_stream_copies_make_the_read_gates_invisible_to_a_normaliser():
    """A weighted read of identical copies is (the weights' sum) x; a normalising consumer ignores that scalar, so the gate's
    gradient is identically zero in the first block (`nd.block_null`, `Primitive.invariance`). Not so for streams that
    differ, for a reader that is not scale-invariant, nor for the parameters that other consumers also use."""
    assert nd.onset(read_graph(distinct=False)).block_null == {"W_gate", "xh"}  # and the gain only feeding the gate
    assert nd.onset(read_graph(distinct=True)).block_null == frozenset()           # the symmetry-broken control
    assert nd.onset(read_graph(distinct=False, normalised=False)).block_null == frozenset()
    assert nd.onset(mlp()).block_null == frozenset()                                # no copies at all


@pytest.mark.parametrize("random_biases", [False, True])
@pytest.mark.parametrize("eps", [0.0, 1e-6])
def test_the_mhc_first_block_gates_are_null_and_the_mixing_gates_with_them(random_biases, eps):
    """mHC: the read gate (A) of the first block is null whatever the static biases (they differ between the streams,
    the copies do not); the mixing gate (Sinkhorn input) with it only for exact column sums (eps = 0): the mixing of
    identical streams is (sum_j M_jk) x, which a positive eps makes depend on the mixing. The write gate, the head's
    collapse and the later blocks are live."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    on = nd.onset(conformance_graph(random_biases=random_biases, eps=eps))
    assert on.block_null == {"W_pre", "S_pre"} | ({"W_res", "S_res"} if eps == 0 else set())
    assert on.never == [] and all(on.update[p] == 1 for p in ("W_post", "S_post", "W_head_pre", "S_head_pre"))


def test_a_gain_frozen_before_a_norm_states_the_norms_eps_negligible():
    """The freeze is exact without an eps; with one the gain's gradient is the share eps / (m + eps) of the norm's
    input's (nonzero): the frozen gain's rule then states that share negligible, from the norm's `Rescaling.stated`.
    An eps above the base moment (the floor-bound branch: a share near 1) freezes nothing."""

    for eps, stated in ((0.0, ()), (1e-6, (NORM_EPS_NEGLIGIBLE,))):
        d = derive_for(_gain_before_norm(GAIN_PLACEMENTS["direct"], eps)(lambda dim: ()), ADAM)
        assert parameterize(d, ADAM)["s"].assumes == (LOSS_INVARIANT_PARAMETER,) + stated
    bound = derive_for(_gain_before_norm(GAIN_PLACEMENTS["direct"], 100.0)(lambda dim: ()), ADAM)
    assert not bound.unstepped and LOSS_INVARIANT_PARAMETER not in parameterize(bound, ADAM)["s"].assumes


def distinct_start_mhc(consensus: bool) -> Graph:
    """The mHC conformance graph with distinct per-stream embeddings, a zero-initialised write gate (equal across the
    streams) and, for ``consensus``, a zero-initialised mixing gate (a constant Sinkhorn matrix)."""
    g = Graph()
    vocab, d, n, d_ff = g.dim("vocab"), g.dim("d", width=1), g.dim("n"), g.dim("d_ff", width=1)
    X = g.stream(g.linear(g.input("tokens", vocab), (n, d), "embed"), "stream", depth=Mono.of(depth=1))
    xh = g.norm(X, "xh", gain=False)

    def gate(dims, name, zero):
        return g.bias(g.linear(xh, dims, "W_" + name, zero_init=zero), "S_" + name, zero_init=zero)

    A = g.act(gate((n,), "pre", False), "sigmoid", name="A")
    C = g.act(gate((n,), "post", True), "sigmoid", name="C")
    B = g.sinkhorn(gate((n, n), "res", consensus), n, n, "B", eps=0.0)
    h = g.norm(g.mix(A, X, n, "read"), "ln")
    branch = g.linear(g.act(g.linear(h, d_ff, "W_up"), "relu", name="act"), d, "W_down")
    X = g.hyper_residual(X, B, C, branch, "res")
    pre = g.act(gate((n,), "head_pre", False), "sigmoid", name="head_pre")
    g.loss(g.linear(g.norm(g.mix(pre, X, n, "collapse"), "ln_f"), vocab, "head"))
    return g


@pytest.mark.parametrize("consensus", [True, False])
def test_a_later_block_can_be_copy_null_when_the_first_is_not(consensus):
    """Distinct embeddings make the first block's streams differ, so its read gate W_pre is live. A constant mixing
    (zero Sinkhorn logits) and a write equal across the streams (zero-init W_post: C = sigmoid(0)) make the second
    block's start identical copies, so W_pre's gradient there is zero (a normaliser ignores the read's scalar), as are
    the mixing gate's there and the head's collapse gate's after it; a first-block-only analysis misses them. Random
    mixing logits reach no consensus: nothing is null. Checked on the executed two-block model (a cancellation leaves a
    rounding residue, ~1e-11 relative in float64)."""
    import torch

    from tensor_engine import copies
    from tensor_engine.parameterization import parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    graph = distinct_start_mhc(consensus)
    assert 0 not in copies.exact_axes(graph)["stream"]
    gates = {"W_pre", "S_pre", "W_res", "S_res", "W_head_pre", "S_head_pre"}
    assert nd.onset(graph).block_null == (gates if consensus else frozenset())

    torch.manual_seed(0)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 8, "d": 8, "n": 2, "d_ff": 8}, {"width": 1, "depth": 1}, {"stream": 2})).double()
    outputs, _ = model(None, inputs={"tokens": torch.eye(8, dtype=torch.float64)})
    torch.nn.functional.cross_entropy(outputs[-1], torch.arange(8)).backward()
    grad = {name: p.grad.norm().item() for name, p in model.params.items()}
    for live, null in (("W_pre__0", "W_pre__1"), ("W_pre__0", "W_res__1"), ("W_pre__0", "W_head_pre__0")):
        assert grad[live] > 1e-6
        assert (grad[null] < 1e-9 * grad[live]) if consensus else (grad[null] > 1e-6)


def test_an_invariance_at_a_zero_tensor_is_a_zero_product_not_a_cancellation():
    """A gated read of zero-initialised values into a normaliser: the gate's gradient <g, V> is zero because V is
    (exactly, no rounding residue), so it is no cancellation and no exact-cancellation statement is made."""
    from tensor_engine.onset import cancelled

    g = Graph()
    vocab, d, n = g.dim("vocab"), g.dim("d", width=1), g.dim("n")
    x = g.linear(g.input("tokens", vocab), d, "embed")
    weights = g.act(g.linear(x, (n,), "W_gate"), "sigmoid", name="A")
    read = g.mix(weights, g.linear(x, (n, d), "W_v", zero_init=True), n, "read")
    g.loss(g.linear(g.norm(read, "ln"), vocab, "head"))
    assert cancelled(g) == frozenset()
    assert not any(s.name == "exact cancellation" for s in derive_for(g, ADAM).param_stated["W_gate"])


def test_trained_scale_rows_are_definitions_and_noise_rows_read_their_inputs():
    """A row bounding a tensor's trained scale T (the max of its own init and change scales) is a definition, never an
    attainment row borrowing a passthrough entry; noise rows read their inputs' trained scale and noise as x / dx (their
    roles; a role ATTAINS lacks leaves the row uncited, GA2-L-2b)."""
    _, sets = _dropout_witnesses(dropout_attention)
    rows = [r for s in sets for r in s.rows]
    trained = [r for r in rows if r.why.startswith("term of T[")]
    assert trained and all(nd.row_status(r) == ("definition", [r.why]) for r in trained)
    noise = [r for r in rows if r.cls == "noise" and r.why.startswith("term of ")]
    assert noise and not any(name.startswith("?") for r in noise for name, _ in r.symbols)


def test_a_fully_deviating_tensors_trained_deviation_rows_are_definitions():
    """A flow tensor no equivariant op derives deviates fully: the rows of its trained deviation Vt are its own changes,
    definitions (`solve._deviation_var`, source "own"); a derived tensor's rows cite its deviation runs' terms. Planted:
    a derived row whose attribution is lost is uncited, the same own-change term from a rule run (source "term") is no
    definition, and neither is a rule's change row mistagged "own"."""
    g = Graph()
    one, n = g.dim("one", base_size=1), g.dim("n", width=1)
    x = g.input("x", one, encoding="dense")
    q, k = (g.expand(g.linear(x, n, f"W_{m}"), (n, n), m, new=(1,)) for m in "qk")
    g.loss(g.contract(q, k, over=(n,), name="scores"), CROSS_ENTROPY)
    (flow,) = copies.flows(g)
    _, sets = nd.witnesses(lambda: derive_for(g, ADAM))
    rows = [r for s in sets for r in s.rows if r.channel == "Vt"]
    full = {f"{t}@{flow.axis}" for t in flow.tensors - flow.derived}
    own = [r for r in rows if r.owner in full]
    derived = [r for r in rows if r.owner not in full]
    assert own and derived
    assert all(nd.row_status(r) == ("definition", [r.why]) for r in own)
    assert all(r.cls != "definition" and r.cited and nd.row_status(r)[0] != "uncited" for r in derived)
    assert all(nd.row_status(dataclasses.replace(r, cites=()))[0] == "uncited" for r in derived)
    for r in own:
        change = Affine.var(Var("Dshared", r.owner.rpartition("@")[0]))
        assert nd._classify(solve.RowSource("term", Var("Vt", r.owner)), change, None)[0] != "definition"
        assert nd._classify(solve.RowSource("own", change.coeffs[0][0]), change, None)[0] != "definition"


def test_a_grown_map_on_the_local_change_is_the_local_calls_own_term(results):
    """W_out's grown part acting on the local input change (dx0 + mu) is not an emitted term: it reads its ATTAINS role
    (a sign update's coherence), not none."""
    _, sets = results["MlpAdam"]
    rows = [r for s in sets for r in s.rows if r.why == "term of Dlocal[W_out]" and dict(r.symbols).get("mu")]
    assert rows and all(r.cited and not any(key.role.startswith("emit") for key in r.cited) for r in rows)
    assert {key.source for r in rows for key in r.cited} >= {"sign_update_coherence"}
    assert {nd.row_status(r)[0] for r in rows} == {"upper_only"}


def test_an_uncited_row_is_flagged():
    row = nd.RowInfo(0, "term of Dshared[x]", "update", "Dshared", "x", "x", "norm", False)
    report = nd.ParamReport("W", "param", None, None, None, {"mu[W] @ width": [nd.WitnessRow(row, Fraction(1),
                                                                                           "uncited", [], None)]})
    assert report.flags == ["term of Dshared[x]: uncited"]


def _normed_activation_block(fn: str) -> Graph:
    """Two pre-norm residual blocks whose activation's output a norm reads (its divisor needs the act's lower bound)."""
    g = Graph()
    vocab, d, d_ff = g.dim("vocab"), g.dim("d_model", width=1), g.dim("d_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    for l in range(2):
        u = g.act(g.linear(g.norm(h, f"ln{l}"), d_ff, f"W_up{l}"), fn, name=f"act{l}")
        h = g.add(h, g.linear(g.norm(u, f"pn{l}"), d, f"W_down{l}"), f"res{l}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"))
    return g


_BOUNDED_CLAIMS = ("ACT_BOUNDED_FORWARD", "ACT_HARDSIGMOID_FORWARD")


@pytest.mark.parametrize("fn", sorted(fn for fn, a in ACTIVATIONS.items() if a.forward_claim in _BOUNDED_CLAIMS))
def test_a_normed_activation_derives_and_its_init_rows_read_its_own_lower_claim(fn):
    """Each activation the act rule routes to a bounded forward claim derives under a reading norm (relu6, hardswish,
    hardsigmoid raised "0 matching positivity classifications" while ATTAINS had no row for them), and its init rows
    are attained by its own ATTAINS entry."""
    claim = ACTIVATIONS[fn].forward_claim.lower()
    table = attainment.attains_table()
    (own,) = [detail for key, (how, detail) in table.items()
              if key[:4] == ("act", "forward", claim, 0) and key[4].startswith(f"{fn}: ") and how == "lower"]
    _, sets = nd.witnesses(lambda: derive_for(_normed_activation_block(fn), ADAM))
    rows = [r for s in sets for r in s.rows if r.op_kind == "act" and r.init and r.why.startswith("term of ")]
    assert rows and all(nd.row_status(r, table) == ("attained", [own]) for r in rows)


def test_a_sign_resolved_rerun_term_flips_back_only_its_changes_powers():
    """`_symbolic`'s 1/dx re-run: `_resigned` flips each change's (dx) power back, in a plain and an envelope term, and
    leaves the inputs' and parameters' powers."""
    from tensor_engine.exponents import Envelope
    dx, x, sigma = (attainment.sym(name) for name in ("dx0", "x0", "sigma"))
    plain = -dx + x + sigma
    envelope = Envelope(((plain,), (x - dx,)))
    found = attainment.Attributed("", "role", plain, envelope, (), frozenset(), True)
    resigned = nd._resigned(found, {})
    assert resigned.term == dx + x + sigma
    assert resigned.returned == Envelope(((dx + x + sigma,), (x + dx,)))
    term_only = nd._resigned(attainment.Attributed("", "role", plain, plain, (), frozenset(), True), {})
    assert term_only.returned is term_only.term


def test_a_rerun_max_keeps_its_pieces_together_and_read_whole():
    """`_merged`: the 1/dx re-run's two pieces of one returned envelope, one of them also in the dx run, are both kept
    and share one re-signed returned value, so `_cites`, grouping by it, reads the max whole (every piece's factors):
    an upper-only piece keeps the whole upper-only though the other piece is attained."""
    from tensor_engine.exponents import Envelope
    dx, x = attainment.sym("dx0"), attainment.sym("x0")
    envelope = Envelope(((x - dx,), (-dx,)))
    key = {name: attainment.Key("linear", "delta", name, 0, "role") for name in ("lower", "upper")}
    pieces = [attainment.Attributed("", "role", term, envelope, (((name, 0),),), frozenset({"c"}), True)
              for name, term in (("lower", x - dx), ("upper", -dx))]
    merged = nd._merged([pieces[0]], pieces)
    flipped = merged[1:]
    assert len(flipped) == 2 and flipped[0].returned is flipped[1].returned
    assert nd._merged(pieces, pieces) == pieces         # nothing new: no group re-added
    whole = attainment.whole([attainment.Reading(((key[f.factors[0][0][0]],),), f.instances) for f in flipped])
    found = {key["lower"]: ("lower", ""), key["upper"]: ("upper_only", "")}
    assert not attainment.attained(((whole,),), found)


def _cancelling(readout: str) -> Graph:
    """x -> zero-init W -> h; a = h + 1; q = a * a - 1 (identically 0 at init); loss reads q * q or q * Vx."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    a = g.offset(g.linear(x, d, "W", zero_init=True), "a", value=1.0)
    q = g.offset(g.mul(a, a, "b"), "q", value=-1.0)
    g.loss(g.mul(q, q if readout == "square" else g.linear(x, d, "V"), "out"))
    return g


def test_an_exact_cancellation_of_offsets_is_zero_at_init():
    """q = (h + 1)^2 - 1 is exactly zero at h = 0, so q * q is an exact saddle and V gets no step-1 gradient."""
    assert zero_at_init(_cancelling("square"))[1]["q"]
    with pytest.raises(DegenerateInit, match="exact saddle"):
        nd.onset(_cancelling("square"))
    on = nd.onset(_cancelling("linear"))                    # clean: q * Vx moves W at step 1, V once q is nonzero
    assert on.nonzero["q"] == on.nonzero["out"] == 1
    assert (on.update["W"], on.update["V"]) == (1, 2)
    assert zero_at_init(_cancelling("linear"))[1]["b"] is False


def test_an_exact_cancellation_through_a_scaled_sum_is_zero_at_init():
    """a = h + 1 is 1 at init, so a + (-1) * a is exactly zero and a + (-2) * a is not."""
    for factor, zero in ((-1.0, True), (-2.0, False)):
        g = Graph()
        x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
        a = g.offset(g.linear(x, d, "W", zero_init=True), "a", value=1.0)
        g.loss(g.add(a, g.scale(a, Mono(), "minus", base_factor=factor), "q"))
        assert zero_at_init(g)[1]["q"] is zero
    g = Graph()                     # a size-dependent factor cancels only at the base: refused, not read
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    a = g.offset(g.linear(x, d, "W", zero_init=True), "a", value=1.0)
    g.loss(g.add(a, g.scale(a, Mono.of(width="-1/2"), "minus", base_factor=-1.0), "q"))
    with pytest.raises(DerivationError, match="constants at init .* is not derived"):
        zero_at_init(g)


@pytest.mark.parametrize("through", ["reshape", "bias", "gain", "act", "dropout"])
def test_an_unevaluated_constant_meeting_arithmetic_is_not_read_as_nonzero(through):
    """b = op(h + 1) is a constant at init the engine does not evaluate (p = 0 dropout draws nothing), so b * b - 1 may
    cancel: refused, not nonzero."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    a = g.offset(g.linear(x, d, "W", zero_init=True), "a", value=1.0)
    b = {"reshape": lambda: g.reshape(a, (d,), "b"), "bias": lambda: g.bias(a, "b"),
         "gain": lambda: g.gain(a, "b", (d,)), "act": lambda: g.act(a, "relu", "b"),
         "dropout": lambda: g.dropout(a, 0.0, "b")}[through]()
    g.loss(g.mul(g.offset(g.mul(b, b, "m"), "q", value=-1.0), g.linear(x, d, "V"), "out"))
    with pytest.raises(DerivationError, match="constants at init .* is not derived"):
        nd.onset(g)


@pytest.mark.parametrize("op, meets", [("layer_norm", "linear"), ("layer_norm", "mul"), ("keymask", "mul")])
def test_an_uncertified_constant_meeting_a_random_operand_is_refused(op, meets):
    """LayerNorm(h + 1) centres a constant to an exact 0, which U b or b * W x keeps; a window mask of h = 0 is 0 if
    its window holds every key, which no term rule decides: no certificate that b is nonzero, refused."""
    g = Graph()
    x, d = g.input("x", g.dim("positions")), g.dim("d", width=1)
    h = g.linear(x, d, "Z", zero_init=True)
    b = (g.norm(g.offset(h, "a", value=1.0), "b", gain=False, kind="layer") if op == "layer_norm" else
         g.keymask(g.contract(g.linear(x, d, "Q"), h, over=d, name="s"), "b", "window", count=2))
    random = g.linear(x, d, "W") if op == "layer_norm" else g.contract(g.linear(x, d, "K"), g.linear(x, d, "R"),
                                                                        over=d, name="r")
    out = g.linear(b, d, "U") if meets == "linear" else g.mul(b, random, "out")
    g.loss(out if op == "keymask" else g.linear(out, g.dim("out"), "V"))
    with pytest.raises(DerivationError, match="b: computed from constants at init"):
        nd.onset(g)


@pytest.mark.parametrize("through", ["sigmoid", "softmax", "dropout"])
def test_an_unevaluated_constant_meeting_a_random_operand_derives(through):
    """A zero-init sigmoid gate or softmax, or a p = 0.1 dropout of h + 1, meets only random operands: no cancellation
    to refuse."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    h = g.linear(x, d, "G", zero_init=True)
    b = {"sigmoid": lambda: g.mul(g.act(h, "sigmoid", "s"), g.linear(x, d, "W"), "b"),
         "softmax": lambda: g.softmax(h, "b"),
         "dropout": lambda: g.dropout(g.offset(h, "a", value=1.0), 0.1, "b")}[through]()
    g.loss(g.linear(b, g.dim("out"), "V"))
    derive_for(g, ADAM)


def test_a_reading_cached_under_a_deferred_refusal_is_not_served_after_it():
    """Onset defers its refusal of b * b - 1 to after its degeneracies, computing `loss_ignored` meanwhile: within one
    derivation's memo a later call recomputes it, and refuses, instead of replaying the unrefused reading."""
    g = Graph()
    x, d = g.input("x", g.dim("in")), g.dim("d", width=1)
    b = g.act(g.offset(g.linear(x, d, "Z", zero_init=True), "a", value=1.0), "sigmoid", "b")
    g.loss(g.mul(g.offset(g.mul(b, b, "m"), "q", value=-1.0), g.linear(x, d, "W"), "out"))
    with rule_memo.scope():
        with pytest.raises(DerivationError, match="q: computed from constants at init"):
            nd.onset(g)
        with pytest.raises(DerivationError, match="q: computed from constants at init"):
            loss_ignored(g, ("Z",))


@pytest.mark.parametrize("initial, frozen", [(1., False), (2., False), (1., True)])
def test_onset_does_not_use_a_moved_gains_initial_sign(initial, frozen, monkeypatch):
    """h waits for b's first step. At theta_1 only a frozen gain is still a known nonzero multiplier
    of b: the product of two updates needs a joint support law, not the gain's initial positivity."""
    import torch
    from torch import nn
    from tensor_engine.frontend import trace

    class Model(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.z = nn.Linear(3, width, bias=False)
            nn.init.zeros_(self.z.weight)
            self.g = nn.Parameter(torch.full((width,) if initial == 1 else (), initial), requires_grad=not frozen)
            self.b = nn.Parameter(torch.zeros(width))
            self.out = nn.Linear(width, 2, bias=False)

        def features(self, x):
            h = self.z(x)
            a = (h.detach() + 1) * self.g
            return a, a * (h.detach() + self.b), h

        def forward(self, x):
            a, product, h = self.features(x)
            return self.out(a + product * (h + 1))

    torch.manual_seed(4)
    model = Model(4)
    x = torch.randn(2, 3)
    a, product, _ = model.features(x)
    assert (a == initial).all() and not product.any()
    nn.functional.cross_entropy(model(x), torch.ones(2, dtype=torch.long)).backward()
    torch.optim.SGD(model.parameters(), lr=10.).step()
    after, product, h = model.features(x)
    assert not h.any() and product.any()
    assert not (a - initial).any() and bool((after - initial).any()) is not frozen
    if not frozen:
        assert (after < 0).any()

    graph = trace(Model, lambda m: (x,), (4, 8), {"x": "BF"}, objective=CROSS_ENTROPY).graph
    # Observe the certificate consumed by the shipped sweep, without changing its inputs or result.
    from tensor_engine import onset
    signs = {}
    read = onset._op_signs

    def observe(op, *args):
        result = read(op, *args)
        if op.param is not None:
            signs.setdefault(op.param.name, []).append(result)
        return result

    monkeypatch.setattr(onset, "_op_signs", observe)
    assert zero_at_init(graph)[1]["mul_1"] and onset.POS in signs["g"][0]
    if frozen:
        nd.onset(graph)
    else:
        with pytest.raises(DerivationError, match="mul_1: .*step 1.*noncancelling variation"):
            nd.onset(graph)
    assert all(onset.POS in s for s in signs["g"]) is frozen, (after.detach(), signs["g"])
    if frozen:
        d = derive_for(graph, SGD)
        on = nd.onset_of(d)
        assert MOVED_VALUES in d.stated and MOVED_VALUES in d.param_stated["z.weight"]
        assert MOVED_VALUES in orders(d, SGD).stated
        assert on.moved["g"] is None and on.nonzero["mul_1"] == 1 and on.update["z.weight"] == 2
    else:
        with pytest.raises(DerivationError, match="mul_1: .*step 1.*noncancelling variation"):
            derive_for(graph, SGD)

    # The value reader certifies the gain's initial sign, not its magnitude: a*a is nonzero,
    # while the gain-dependent cancellation a - initial is honestly undecided at init.
    gain = graph.tensors["mul"]
    graph.mul(gain, gain, "square")
    assert not zero_at_init(graph)[1]["square"]
    if not frozen:
        assert "square" in changed_alone(graph, "g")
    with monkeypatch.context() as m:
        m.setattr(core, "_LIB", None)
        assert core.UNAVAILABLE in nd.onset(graph).stated
        if not frozen:
            assert "square" in changed_alone(graph, "g")
    graph.offset(gain, "difference", value=-initial)
    with pytest.raises(DerivationError, match="difference: computed from constants at init"):
        zero_at_init(graph)


def test_a_moved_zero_override_does_not_recover_the_declared_gain(monkeypatch):
    """q = (g * (1 + Zx) - 1) + 1: the declared start is ones, but g and Z start at zero.
    At step one only g has moved; the offsets preserve its variation."""
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", g.dim("in")), d, "Z")
    a = g.gain(g.offset(h, "one", value=1.), "gain", (d,))
    q = g.offset(g.offset(a, "minus", value=-1.), "q", value=1.)
    g.loss(g.linear(q, g.dim("out"), "V"))
    on = nd.onset(g, zero=["Z", "gain"])
    assert on.nonzero["q"] == 1 and on.update["Z"] == on.update["V"] == 2
    assert MOVED_VALUES in on.stated
    # The scale rule still requires an initial scale: a zero override must refuse, not leak KeyError.
    with pytest.raises(DerivationError, match="gain: .*sigma"):
        derive_for(g, ADAM, init={"Z": "zero", "gain": "zero"})
    monkeypatch.setattr(core, "_LIB", None)
    fallback = nd.onset(g, zero=["Z", "gain"])
    assert core.UNAVAILABLE in fallback.stated and MOVED_VALUES not in fallback.stated


def test_a_moved_draw_needs_preserved_variation_at_known_inputs(monkeypatch):
    g = Graph()
    d = g.dim("d", width=1)
    h = g.zero(g.input("x", d, encoding="dense"), "zeros")
    g.loss(g.bias(h, "b", zero_init=False))
    on = nd.onset(g)
    assert on.moved["b"] == 1 and MOVED_VALUES in on.stated
    with monkeypatch.context() as m:
        m.setattr(core, "_LIB", None)
        assert core.UNAVAILABLE in nd.onset(g).stated
    g.freeze("b")
    assert MOVED_VALUES not in nd.onset(g).stated


def test_a_gain_moved_before_its_first_live_gradient_changes_the_derivation(monkeypatch):
    """Only coupled decay moves the gain while Z is still zero: it meets unknown data one step earlier."""
    from tensor_engine.calculus import Assignment, Chain, Elementwise
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", g.dim("in"))
    h = g.linear(x, d, "Z", zero_init=True)
    a = g.gain(g.offset(h, "one", value=1.), "gain", (d,))
    g.loss(g.linear(g.add(a, g.linear(x, d, "W"), "sum"), g.dim("out"), "V", zero_init=True), CROSS_ENTROPY)
    with pytest.raises(DerivationError, match="sum: .*step 2"):
        nd.onset(g)
    decay = Chain(Elementwise(), "adam", gradient_coupled_l2=True, coupled_decay=.1)
    opt = Assignment([(lambda p, geom: p.zero_init, ADAM, None), (lambda p, geom: True, decay, None)], "l2")
    with pytest.raises(DerivationError, match="sum: .*step 1.*joint support at mixed inputs"):
        derive_for(g, opt)
    monkeypatch.setattr(core, "_LIB", None)
    with pytest.warns(CoreUnavailableWarning), rule_memo.scope(fresh=True):
        fallback = derive_for(g, opt)
    assert core.UNAVAILABLE in fallback.stated
    # The unverified may-live flags cannot justify a finite forward at the vanishing zero starts.
    with pytest.raises(NoLimit, match="forward vanishes"):
        orders(fallback, opt)


def _moved_sum(tied: bool) -> Graph:
    """The negative of a moved bias plus itself (exact cancellation), or plus a separate bias."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    b = g.bias(g.zero(x, "zeros"), "b")
    diff = g.bias(g.scale(b, Mono(), "minus", base_factor=-1.), "diff", param_name="b" if tied else "c")
    g.loss(diff)
    g.loss(g.scale(b, Mono(), "extra", base_factor=3.))
    return g


def _moved_action(fixed: bool) -> Graph:
    """A moved matrix on fixed ones, or on a second moved operand whose support is not known."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.zero(x, "zeros")
    b = g.bias(h, "b")
    a = g.offset(h if fixed else b, "a", value=1.)
    g.loss(g.linear(a, d, "W", zero_init=True))
    g.loss(b)
    return g


def test_only_qualified_variation_supports_a_moved_sum_or_contraction(monkeypatch):
    """The plants' clean readings require motion. Neither a cancellation nor a missing support
    certificate can be cleared by a fallback pretending to have verified the same onset."""
    for clean, fault, name in ((_moved_sum(False), _moved_sum(True), "diff"),
                               (_moved_action(True), _moved_action(False), "W")):
        on = nd.onset(clean)
        assert on.nonzero[name] == 1 and MOVED_VALUES in on.stated
        with pytest.raises(DerivationError, match=f"{name}: .*step 1"):
            nd.onset(fault)
        with monkeypatch.context() as m:
            m.setattr(core, "_LIB", None)
            for graph in (clean, fault):
                assert nd.onset(graph).stated == (core.UNAVAILABLE,)


@pytest.mark.parametrize("contraction", [False, True])
def test_moved_action_does_not_clear_a_cancellation_through_unknown_data(contraction, monkeypatch):
    """a = W @ ones varies, but u + (-x)*a is identically zero even when u = x*a moves W."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    one = g.offset(g.zero(x, "zeros"), "one", value=1.)
    if contraction:
        a = g.linear(one, d, "W", zero_init=True)
    else:
        y = g.gain(one, "W", (d,))
        a = g.offset(g.offset(y, "minus_one", value=-1.), "a", value=1.)
    u = g.mul(x, a, "u")
    v = g.mul(g.scale(x, Mono(), "minus", base_factor=-1.), a, "v")
    g.loss(g.add(u, g.add(u, v, "q"), "out"))
    with pytest.raises(DerivationError, match="u: .*step 1"):
        nd.onset(g, zero=["W"])
    monkeypatch.setattr(core, "_LIB", None)
    assert nd.onset(g, zero=["W"]).stated == (core.UNAVAILABLE,)


def _mixed_stream(moving: bool) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    b = g.bias(g.zero(x, "zeros"), "b")
    if not moving:
        g.freeze("b")
    s = g.stream(g.act(b, "sigmoid", "positive"), "s", depth=Mono.of(depth=1))
    g.loss(g.residual(s, x, "res"))
    return g


def test_a_moved_stream_start_cannot_disappear_into_an_unknown_residual(monkeypatch):
    from tensor_engine import onset
    graph, clean = _mixed_stream(True), _mixed_stream(False)
    with pytest.raises(DerivationError, match="res: .*step 1"):
        nd.onset(graph)
    # Inspect the deferred diagnostics: both the residual and the next block's start read the mix.
    token = onset._UNDECIDED.set(errors := [])
    try:
        nd.onset(graph)
    finally:
        onset._UNDECIDED.reset(token)
    assert any("s: " in e and "stream mixing" in e and "noncancellation across stream writes" in e
               for e in errors)
    monkeypatch.setattr(core, "_LIB", None)
    for g in (graph, clean):
        assert core.UNAVAILABLE in nd.onset(g).stated


def _delayed_input(cancel: bool) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "Z", zero_init=True)
    a = g.linear(g.offset(h, "one", value=1.), d, "W", zero_init=True)
    g.loss(a)
    if cancel:
        u = g.mul(h, a, "u")
        v = g.mul(g.scale(h, Mono(), "neg", base_factor=-1.), a, "v")
        g.loss(g.add(u, v, "q"))
    return g


def _draw_on_motion(tied: bool) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    b = g.bias(g.zero(x, "zeros"), "b")
    g.loss(g.linear(b, d, "R"))
    if tied:
        g.loss(g.linear(x, d, "again", shared="R"))
    g.freeze("R")
    return g


def test_a_moved_read_keeps_its_condition_at_later_steps_and_through_draws(monkeypatch):
    from tensor_engine.onset import DRAW_ON_MOTION, PERSISTENT_SUPPORT
    g = _delayed_input(False)
    a, h = g.tensors["W"], g.tensors["Z"]
    b = g.zero(h, "b")
    g.loss(g.mul(g.mul(b, a, "ba"), h, "bah"))
    delayed = nd.onset(g)
    assert delayed.nonzero["W"] == 1 and delayed.nonzero["Z"] == 2
    assert delayed.grad["b"] == 3 and PERSISTENT_SUPPORT in delayed.stated
    with pytest.raises(DerivationError, match="u: .*step 2"):
        nd.onset(_delayed_input(True))
    drawn = nd.onset(_draw_on_motion(False))
    assert drawn.nonzero["R"] == 1 and DRAW_ON_MOTION in drawn.stated
    with pytest.raises(DerivationError, match="R: .*step 1.*conditional support of a repeated draw"):
        nd.onset(_draw_on_motion(True))
    monkeypatch.setattr(core, "_LIB", None)
    for build in (_delayed_input, _draw_on_motion):
        for fault in (False, True):
            assert nd.onset(build(fault)).stated == (core.UNAVAILABLE,)


def _simultaneous_motion(cancel: bool) -> Graph:
    """The gain and the input to it first move together: no intervening state with only one change."""
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    ones = g.offset(g.zero(x, "zeros"), "ones", value=1.)
    g.loss(g.linear(ones, d, "W", zero_init=True))
    h = g.stop_gradient(g.linear(x, d, "h", shared="W"), "stop")
    a = g.gain(g.offset(h, "one", value=1.), "gain", (d,))
    g.loss(a)
    if cancel:
        u = g.mul(h, a, "u")
        v = g.mul(g.scale(h, Mono(), "neg", base_factor=-1.), a, "v")
        g.loss(g.add(u, g.add(u, v, "q"), "out"))
    return g


def test_a_gain_moving_with_its_operand_keeps_its_motion_dependency(monkeypatch):
    from tensor_engine.onset import PERSISTENT_SUPPORT
    clean, fault = _simultaneous_motion(False), _simultaneous_motion(True)
    on = nd.onset(clean)
    assert on.moved["gain"] == on.moved["W"] == 1 and PERSISTENT_SUPPORT in on.stated
    with pytest.raises(DerivationError, match="u: .*step 1"):
        nd.onset(fault)
    monkeypatch.setattr(core, "_LIB", None)
    for graph in (clean, fault):
        assert core.UNAVAILABLE in nd.onset(graph).stated


def test_change_of_positive_summands_requires_joint_noncancellation(monkeypatch):
    """Both sigmoid(a) + sigmoid(-a) and sigmoid(a) + sigmoid(a) are positive. Only the second
    changes: the common structural change date requires the joint change premise, false for the first."""
    from tensor_engine.onset import JOINT_MOTION
    g = Graph()
    d = g.dim("d", width=1)
    zeros = g.zero(g.input("x", d, encoding="dense"), "zeros")
    a = g.gain(g.offset(zeros, "ones", value=1.), "W", (d,))
    pos = g.act(a, "sigmoid", "pos")
    neg = g.act(g.mul(a, g.offset(zeros, "minus", value=-1.), "opposite"), "sigmoid", "neg")
    g.loss(a)
    g.loss(g.add(pos, neg, "constant"))
    g.loss(g.add(pos, pos, "varying"))
    on = nd.onset(g)
    assert on.nonzero["constant"] == on.nonzero["varying"] == 0
    assert on.change["varying"] == 1
    assert (on.change["constant"], on.possible_only) == (1, True) and JOINT_MOTION in on.stated
    monkeypatch.setattr(core, "_LIB", None)
    assert core.UNAVAILABLE in nd.onset(g).stated


def _zero_to_mixed(cancel: bool) -> Graph:
    g = Graph()
    d = g.dim("d", width=1)
    h = g.linear(g.input("x", d, encoding="dense"), d, "Z", zero_init=True)
    a = g.gain(h, "scaled", (d,), param_name="gain")
    g.loss(a)
    if cancel:
        g.loss(g.add(a, g.scale(a, Mono(), "negative", base_factor=-1.), "q"))
    return g


def test_a_moved_gain_leaving_a_zero_input_needs_support_not_persistence(monkeypatch):
    from tensor_engine.onset import JOINT_MOTION, PERSISTENT_SUPPORT
    clean, fault = _zero_to_mixed(False), _zero_to_mixed(True)
    on = nd.onset(clean, stepping=("gain",))
    assert (on.nonzero["gain"], on.nonzero["scaled"]) == (0, 1) and on.possible_only
    assert JOINT_MOTION in on.stated and PERSISTENT_SUPPORT not in on.stated
    # q cancels identically, violating JOINT_MOTION. No candidate date is unconditional.
    cancelled = nd.onset(fault, stepping=("gain",))
    assert (cancelled.nonzero["q"], cancelled.possible_only) == (1, True) and JOINT_MOTION in cancelled.stated
    monkeypatch.setattr(core, "_LIB", None)
    for graph in (clean, fault):
        assert core.UNAVAILABLE in nd.onset(graph, stepping=("gain",)).stated


def test_forward_zero_does_not_hide_a_moved_gain_from_a_late_gradient(monkeypatch):
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    b = g.zero(x, "b")
    a = g.gain(b, "scaled", (d,), param_name="gain")
    h = g.linear(x, d, "Z", zero_init=True)
    g.loss(h)
    g.loss(g.mul(a, h, "out"))
    for stepping in ((), ("gain",)):
        on = nd.onset(g, strict=False, stepping=stepping)
        assert on.nonzero["scaled"] is None and on.grad["b"] == 2
        assert (MOVED_VALUES in on.stated) == bool(stepping)
    monkeypatch.setattr(core, "_LIB", None)
    assert core.UNAVAILABLE in nd.onset(g, strict=False, stepping=("gain",)).stated


def test_an_input_lost_before_first_motion_still_requires_support(monkeypatch):
    """Only Z moves at step 1; when the gain and B move at step 2 their joint support is unknown.
    The two paths in q cancel, so the premise on the candidate dates matters."""
    from tensor_engine.onset import JOINT_MOTION
    g = Graph()
    d = g.dim("d", width=1)
    x = g.input("x", d, encoding="dense")
    h = g.linear(x, d, "Z", zero_init=True)
    b = g.linear(x, d, "B", zero_init=True)
    a = g.gain(g.offset(h, "one", value=1.), "gain", (d,))
    u = g.mul(a, b, "u")
    g.loss(g.mul(h, a, "first"))
    g.loss(g.mul(h, u, "second"))
    clean = nd.onset(g)
    assert clean.moved["gain"] == clean.moved["B"] == clean.nonzero["u"] == 2
    assert clean.possible_only and JOINT_MOTION in clean.stated
    v = g.mul(a, g.scale(b, Mono(), "negative", base_factor=-1.), "v")
    g.loss(g.mul(h, g.add(u, v, "q"), "third"))
    fault = nd.onset(g)
    assert (fault.nonzero["q"], fault.possible_only) == (2, True) and JOINT_MOTION in fault.stated
    monkeypatch.setattr(core, "_LIB", None)
    assert core.UNAVAILABLE in nd.onset(g).stated
