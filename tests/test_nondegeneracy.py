"""Nondegeneracy: structural onset ("Theta(1) from step k"), exact-saddle rejection, and witness paths (preferred
LP duals) that verify as exact dual certificates."""
from fractions import Fraction

import pytest

from tensor_engine import ADAM, MUON, SGD, Graph, Mono, derive, derive_for, rules, solve
from tensor_engine import nondegeneracy as nd
from tensor_engine.claims import solver_certificates as sc

from tests.models import deep_transformer, dropout_attention, dropout_mlp, dropout_stack, mlp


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
    with pytest.raises(nd.DegenerateInit, match="exact saddle"):
        nd.onset(_double_zero(biases))
    on = nd.onset(_double_zero(biases), strict=False)
    assert on.never == ["W1", "W2"] + (["b1"] if biases else [])
    assert on.update.get("b2") == (1 if biases else None)
    assert issubclass(nd.DegenerateInit, solve.DerivationError)


def test_zero_matrices_with_live_bias_or_sigmoid_are_not_saddles():
    # a nonzero bias (or sigmoid(0) = 1/2) between the zero matrices feeds the readout from step 1
    on = nd.onset(mlp(zero_bias=False), zero=["W_h1", "W_out"])
    assert (on.update["W_out"], on.update["W_h1"], on.update["W_in"]) == (1, 2, 3)
    on = nd.onset(mlp(act="sigmoid"), zero=["W_h1", "W_out"])
    assert (on.update["W_out"], on.update["W_h1"], on.update["W_in"]) == (1, 2, 3)
    with pytest.raises(nd.DegenerateInit):                 # relu(0) = 0 and zero biases: dead
        nd.onset(mlp(), zero=["W_h1", "W_out"])


def test_a_zero_input_to_a_norm_passes_gradients_but_is_flagged():
    """Zero embedding: every norm sees 0, whose executed Jacobian is gain / sqrt(eps) (nonzero), so the embedding
    still updates at step 1; the eps-dominated norms are listed (their unit-output lower bound fails)."""
    on = nd.onset(deep_transformer(), zero=["embed"])
    assert on.update["embed"] == 1 and on.never == []
    assert on.eps_dominated == ["ln_attn", "q_norm", "k_norm", "ln_mlp", "ln_f"]
    assert nd.onset(deep_transformer()).eps_dominated == []


def test_unknown_zero_parameter():
    with pytest.raises(ValueError):
        nd.onset(mlp(), zero=["nope"])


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
        assert sc.verify(ws.certificate) == []
        assert sc.verify(sc.perturbed(ws.certificate, sc.NEGATIVE_DELTA)) != []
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


def test_preferred_supports_are_short(results):
    """The plan's prototype: at most 24 / 58 rows (MLPs) and 38 / 198 (deep transformer, depth solve)."""
    for name in ("MlpSgd", "MlpAdam", "MlpMuon"):
        _, (ws,) = results[name]
        used = {r for w in ws.witnesses.values() for r in w.rows}
        assert len([r for r in ws.rows if r.cls != "desideratum"]) == 58 and len(used) <= 24
    _, sets = results["DeepTransformerAdam"]
    depth = next(ws for ws in sets if ws.axis == "depth")
    assert len({r for w in depth.witnesses.values() for r in w.rows}) <= 40


def _path(ws, target):
    return [ws.rows[r] for r in ws.witnesses[target].rows]


def test_mup_readout_witnesses(results):
    _, (ws,) = results["MlpAdam"]
    mu = _path(ws, "mu[W_out]")
    # init-forward rows up to the readout's input, its own update, its stability row
    assert [r.cls for r in mu] == ["init"] * 6 + ["update", "stability"]
    assert mu[-2].why == "term of Dshared[W_out]"
    assert [(c.claim, c.term) for c in mu[-2].cited] == [("sign_update_coherence", 0)]
    sigma = _path(ws, "sigma[W_out]")
    # sigma = -1 binds through W_out's random part acting on a feature change built through W_out^T (the propagation
    # split's coherent term: a readout's input change is all built through its own transpose)
    local = [r for r in sigma if r.cls == "local"]
    assert [r.why for r in local] == ["term of Dlocal[W_out]"]
    assert [(c.claim, c.term) for c in local[0].cited] == [("propagation_split", 0)]


@pytest.mark.parametrize("name, claim", [("MlpSgd", "aligned_update_action"), ("MlpMuon", "flat_update_action")])
def test_own_update_rows_cite_the_update_action(results, name, claim):
    _, (ws,) = results[name]
    row = next(r for r in _path(ws, "mu[W_h1]") if r.cls == "update")
    assert [(c.claim, c.term) for c in row.cited] == [(claim, 0)]


def test_residual_multiplier_binds_through_depth_coherence(results):
    derivation, sets = results["DeepTransformerAdam"]
    depth = next(ws for ws in sets if ws.axis == "depth")
    for name in ("res_attn", "res_mlp"):
        rows = _path(depth, f"alpha[{name}]")
        stream = [r for r in rows if r.cls == "stream"]
        assert len(stream) == 1 and stream[0].assumption == "depth_alignment"
        assert nd.row_status(stream[0], {})[0] == "assumption"


def test_capture_does_not_change_the_derivation(results):
    derivation, _ = results["MlpAdam"]
    plain = derive_for(mlp(), ADAM)
    assert {n: (r.sigma, r.mu) for n, r in derivation.params.items()} == \
        {n: (r.sigma, r.mu) for n, r in plain.params.items()}
    assert rules.forward.__module__ == "tensor_engine.rules"      # patches removed


# ----- report ------------------------------------------------------------------------------------------------

def test_row_status_reads_the_attains_table(results):
    _, (ws,) = results["MlpAdam"]
    mu = _path(ws, "mu[W_out]")
    table = {("linear", "forward", "linear_init_forward", 0): ("exact", ""),
             ("act", "forward", "act_relu_forward", 0): ("lower", "some_lower_claim"),
             ("linear", "delta", "sign_update_coherence", 0): ("upper_only", "P_eff assumption")}
    status = {r.why: nd.row_status(r, table) for r in mu}
    assert status["term of F[W_h1]"] == ("attained", ["linear_init_forward"])
    assert status["term of F[h1]"] == ("attained", ["some_lower_claim"])
    assert status["term of Dshared[W_out]"] == ("upper_only", ["sign_update_coherence#0: P_eff assumption"])
    assert status["W_out changes by O(1) per step"] == ("target", [])
    assert status["term of F[b_h1]"] == ("uncited", [])
    # a norm gain's own update enters its change as is: the pseudo-source of the table
    _, sets = results["DeepTransformerAdam"]
    row = next(r for r in _path(sets[0], "mu[ln_attn]") if r.cls == "update")
    assert [(c.claim, c.term) for c in row.cited] == [("passthrough", 0)]


def test_every_witness_row_is_in_the_positivity_table(results):
    """Integration with `claims.positivity.ATTAINS`: every claim term a witness path relies on has an entry, and the
    row's term picks exactly one role of it (its dependence on the op's inputs)."""
    table = nd.attains_table()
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
                    for ref in row.cited:
                        roles = [k[4] for k in table if k[:4] == (row.op_kind, direction, ref.claim, ref.term)]
                        assert len([x for x in roles if nd.role_matches(row, x)]) == 1, (name, row.why, roles)
                    if row.cls == "init" and status != "attained":
                        upper_at_init.add((row.op_kind, row.fn, row.why))
    # every init row is attained (GELU's too since exact GELU is formalized: act_gelu_lower)
    assert upper_at_init == set()


def test_role_matching():
    row = nd.RowInfo(0, "term of Dshared[W]", "update", "Dshared", "W", "W", "linear", False,
                     symbols=(("mu", 1), ("x0", 1)))
    assert nd.role_matches(row, "factor+gain+mu+x0")
    assert not nd.role_matches(row, "dx0+factor+gain+grown")
    assert not nd.role_matches(row, "emit local: dx0+factor+gain+sigma")
    norm = nd.RowInfo(0, "term of Dshared[n]", "update", "Dshared", "n", "n", "norm", False,
                      symbols=(("dx0", 1), ("sigma", 1)))
    assert nd.role_matches(norm, "dx0+sigma-x0")             # the exactly known input scale is a constant in the LP
    act = nd.RowInfo(0, "term of F[h]", "init", "F", "h", "h", "act", True, symbols=(("x0", 1),), fn="relu")
    assert nd.role_matches(act, "relu: x0") and not nd.role_matches(act, "tanh: x0")
    assert not nd.role_matches(act, "relu: in0: g")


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
    assert any("change of stream stream: assumption" == f for f in reports["res_attn"].flags)


def test_derive_rejects_a_saddle_init():
    with pytest.raises(nd.DegenerateInit, match="exact saddle"):
        derive_for(mlp(), SGD, init={"W_h1": "zero", "W_out": "zero"})
    derive_for(mlp(zero_bias=False), SGD, init={"W_h1": "zero", "W_out": "zero"})   # live biases: not a saddle


def test_activation_zero_facts_come_from_the_executed_table():
    facts = {fn: nd.activation_at_zero(fn) for fn in ("identity", "relu", "tanh", "gelu", "silu", "sigmoid")}
    assert facts == {"identity": (True, False), "relu": (True, True), "tanh": (True, False),
                     "gelu": (True, False), "silu": (True, False), "sigmoid": (False, False)}
    with pytest.raises(NotImplementedError):
        nd.activation_at_zero("cos")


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
    with pytest.raises(nd.DegenerateInit):
        derive(zeroed.graph)


# ----- dropout graphs: the noise channels' rows -------------------------------------------------------------------------

@pytest.mark.parametrize("graph", [dropout_mlp, lambda: dropout_stack(Fraction(1)), dropout_attention],
                         ids=["mlp", "stack", "attention"])
def test_noise_rows_of_dropout_graphs_are_classified_and_cite_their_claims(graph):
    """A graph with a mask source gets the noise channels' rows ("noise <= 1" at every tensor the noise reaches): each is
    a "noise" row of its own channel citing the claims its op's noise rule used (the mask's own injection cites
    claims.DROPOUT_NOISE, attained exactly), and the report still verifies as exact dual certificates."""
    g = graph()
    derivation, on, sets, reports = nd.nondegeneracy(lambda: derive_for(g, ADAM, init_independent_of=("depth",)))
    rows = [r for s in sets for r in s.rows if r.channel is not None and r.channel.startswith("N")]
    assert rows and {r.cls for r in rows} == {"noise"}
    injected = [r for r in rows if any(c.claim == "dropout_noise" and c.how == "term" for c in r.claims)]
    assert injected and all(nd.row_status(r)[0] == "attained" for r in injected)
    sources = {r.owner for r in injected}
    assert sources == {op.output.name for op in g.ops if op.kind == "dropout"}
    for s in sets:
        assert sc.verify(s.certificate) == []


# ----- invariances: a loss shift-invariant parameter never moves -------------------------------------------------------
def test_a_key_bias_is_invariant_through_the_softmax():
    """A bias on the keys adds q . b0 to every score of a query: softmax shift invariance, so its gradient is exactly zero
    (the executed graph agrees); the query and value biases are not invariant, and neither is a key bias that is rotated
    (rope) or normalised after the bias."""
    import torch
    from tensor_engine.parameterize import parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    from tests.models import gpt

    graph = gpt(2)
    assert nd.onset(graph).unused == ["b_k0", "b_k1"]
    d = derive_for(graph, ADAM)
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
    start = g.linear(tokens, (n, d), "embed") if distinct else g.expand(g.linear(tokens, d, "embed"), (n, d), "copies")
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
    from tensor_engine.onset import first_block_null
    from tensor_engine.parameterize import parameterize

    graph = read_graph(distinct=False)
    graph.loss(graph.tensors["read"])
    assert first_block_null(graph) == frozenset()
    torch.manual_seed(0)
    d = derive_for(graph, ADAM)
    model = GraphModel(graph, d, parameterize(d, ADAM),
                       Shape({"vocab": 8, "d": 8, "n": 3}, {"width": 1, "depth": 1}, {})).double()
    outputs, _ = model(None, inputs={"tokens": torch.eye(8, dtype=torch.float64)})
    torch.nn.functional.cross_entropy(outputs[-1], torch.arange(8)).backward()
    assert model.params["W_gate__0"].grad.norm().item() > 1e-6


def test_identical_stream_copies_make_the_read_gates_invisible_to_a_normaliser():
    """A weighted read of identical copies is (the weights' sum) x; a normalising consumer ignores that scalar, so the gate's
    gradient is identically zero in the first block (`nd.first_block_null`, `Primitive.invariance`). Not so for streams that
    differ, for a reader that is not scale-invariant, nor for the parameters that other consumers also use."""
    assert nd.onset(read_graph(distinct=False)).first_block_null == {"W_gate", "xh"}      # and the norm gain that only feeds the gate
    assert nd.onset(read_graph(distinct=True)).first_block_null == frozenset()           # the symmetry-broken control
    assert nd.onset(read_graph(distinct=False, normalised=False)).first_block_null == frozenset()
    assert nd.onset(mlp()).first_block_null == frozenset()                                # no copies at all


@pytest.mark.parametrize("random_biases", [False, True])
def test_the_mhc_first_block_gates_are_null_and_the_mixing_gates_with_them(random_biases):
    """mHC: the read gate (A) and the mixing gate (Sinkhorn input) of the first block, whatever the static biases (they
    differ between the streams, the copies do not): doubly-stochastic mixing of identical streams does not depend on the
    mixing. The write gate, the head's collapse and the later blocks are live."""
    from tensor_engine.primitives.hyper_residual import conformance_graph
    on = nd.onset(conformance_graph(random_biases=random_biases))
    assert on.first_block_null == {"W_pre", "S_pre", "W_res", "S_res"}
    assert on.never == [] and all(on.update[p] == 1 for p in ("W_post", "S_post", "W_head_pre", "S_head_pre"))


def test_mse_computed_target_receives_gradient_and_updates():
    import torch
    from tensor_engine.parameterize import parameterize
    from tensor_engine.torch_model import GraphModel, Shape

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.gain(x, "prediction", (d,))
    target = graph.gain(graph.act(x, "tanh", "target_input"), "target", (d,))
    graph.loss(prediction, kind="mse", target=target)

    result = nd.onset(graph)

    assert result.grad[prediction.name] == 1
    assert result.grad[target.name] == 1
    assert result.update["prediction"] == 1
    assert result.update["target"] == 1

    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), Shape({"d": 2}, {}, {})).double()
    with torch.no_grad():
        model.params["prediction__0"].fill_(1.0)
        model.params["target__0"].fill_(2.0)
    before = {name: value.detach().clone() for name, value in model.params.items()}
    outputs, _ = model(None, inputs={"x": torch.ones(1, 1, 2, dtype=torch.float64)})
    model.objective(outputs, torch.empty(())).backward()
    for name, value in model.params.items():
        assert torch.isfinite(value.grad).all()
        assert value.grad.norm() > 0
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert all(not torch.equal(value, before[name]) for name, value in model.params.items())


def test_mse_rejects_distinct_computed_operands_known_equal_at_initialization():
    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.gain(x, "p", (d,))
    target = graph.gain(x, "t", (d,))

    with pytest.raises(ValueError, match="p.*t.*exactly equal at initialization"):
        graph.loss(prediction, kind="mse", target=target)


def test_mse_accepts_gain_operands_with_different_mapped_initial_values():
    from tensor_engine.frontend import ParameterMap
    from tensor_engine.parameterize import parameterize
    from tensor_engine.primitives import of
    from tensor_engine.torch_model import GraphModel, Shape
    import torch

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.gain(x, "p", (d,))
    target = graph.gain(x, "t", (d,))
    prediction.producer.attrs["parameter_map"] = ParameterMap(2.0, 1.0, lambda value: value)
    target.producer.attrs["parameter_map"] = ParameterMap(2.0, 2.0, lambda value: 2 * value)

    graph.loss(prediction, kind="mse", target=target)

    assert prediction.loss.inputs == (prediction, target)
    derivation = derive_for(graph, SGD)
    model = GraphModel(graph, derivation, parameterize(derivation, SGD), Shape({"d": 2}, {}, {}))
    assert of(prediction.producer).equal_at_init(prediction.producer, target.producer, model.ctx) is False
    outputs, _ = model(None, inputs={"x": torch.ones(1, 1, 2)})
    assert outputs[0].tolist() == [[[1.0, 1.0]]]
    assert model.objective(outputs, torch.empty(())).item() == pytest.approx(1.0)


def test_mse_distinct_computed_operands_state_noncancellation():
    graph = Graph()
    d = graph.dim("d")
    prediction = graph.input("prediction", d, encoding="dense")
    target = graph.input("target", d, encoding="dense")
    graph.loss(prediction, kind="mse", target=target)

    derivation = derive_for(graph, SGD)
    assert any(s.name == "MSE operand noncancellation" for s in derivation.stated)


def test_mse_identical_operands_are_an_exact_zero_but_distinct_operands_are_live():
    import torch
    from tensor_engine.primitives import of

    graph = Graph()
    d = graph.dim("d")
    x = graph.input("x", d, encoding="dense")
    prediction = graph.gain(x, "p", (d,))
    graph.loss(prediction, kind="mse", target=prediction)

    result = nd.onset(graph, strict=False)

    assert result.grad[prediction.name] is None
    assert result.update["p"] is None
    value = torch.tensor([1.0, 2.0], dtype=torch.float64, requires_grad=True)
    loss = of(graph.losses[prediction]).objective(graph.losses[prediction], value, value)
    loss.backward()
    assert loss.item() == 0
    torch.testing.assert_close(value.grad, torch.zeros(2, dtype=torch.float64))

    other = Graph()
    d = other.dim("d")
    x = other.input("x", d, encoding="dense")
    prediction = other.gain(x, "prediction", (d,))
    target = other.gain(other.act(x, "tanh", "target_input"), "target", (d,))
    other.loss(prediction, kind="mse", target=target)

    result = nd.onset(other)
    assert result.grad[prediction.name] == 1
    assert result.grad[target.name] == 1
