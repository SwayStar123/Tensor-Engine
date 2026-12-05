"""Gate 1a.1's probe designs (`coord.probes`, PROTOCOL change log 2026-12-05): the registered arm's model and
coefficients run one step on a probe's own batch, its rows read off its own trace, gated where the probe says, its
premises stated on each row."""
import argparse

import pytest
import torch

from experiments.release import coord, design
from tensor_engine import onset
from tests.plants.experiments import _probe_model
from tests.release_coord import _run_coord

WIDTHS = list(coord.WIDTHS["llama"])


def _probe_args(probe):
    return argparse.Namespace(arch="llama", log2_lr=coord.LOG2_LR["engine"], steps=probe.steps, seeds=1,
                              device="cpu")


@pytest.fixture(scope="module")
def traced_probes():
    """{probe: (its arms' `design.trace_arms`)} on Llama at the registered widths."""
    return {name: design.trace_arms(_probe_args(probe), "llama", WIDTHS, probe.layout, name)
            for name, probe in coord.probes("llama").items()}


SCORES = "scaled_dot_product_attention_scores"
REGISTERED = ("blocks.stream", "out.weight")
# Llama's own reads (`coord.own_reads`): the embedding, the gains' norms, the projections before the residual adds, v
# as its view, q and k after the qk-norm
SCORED_READS = ("rms_norm", "rms_norm_1")
OTHER_READS = ("tok.weight", "blocks.0.attn_norm.weight", "view_2", "blocks.0.mixer.wo.weight",
               "blocks.0.mlp_norm.weight", "blocks.0.mlp.w1.weight", "blocks.0.mlp.w3.weight",
               "blocks.0.mlp.w2.weight", "norm.weight")


def test_the_probes_are_llamas_one_and_two_position_steps():
    probes = coord.probes("llama")
    vocab = design.DESIGN["llama"].vocab
    assert {name: (p.layout, p.steps, p.distinct) for name, p in probes.items()} == {
        "T1": (design.Design(1, 1, vocab), 1, False), "T2": (design.Design(1, 2, vocab), 1, True)}
    assert {s.name for s in probes["T1"].stated} == {"norm floor", "scalar gains", "untied weights",
                                                     "W_2 preactivation variance"}
    assert {s.name for s in probes["T2"].stated} == {"norm floor", "scalar gains", "untied weights", "distinct ids"}
    assert coord.probes("deepseek") == {}


def test_each_parameters_own_read_is_gated_once_where_it_gets_a_gradient(traced_probes):
    """`coord.own_reads` follows each parameter's reading op through reshapes and parameter-free norms only; the reads
    reaching the loss only through a score (q, k) go to T2, the rest to T1 beside the registered tensors' change; the
    registered design gates both quantities of its tensors."""
    graph = traced_probes["T1"]["engine"][0].graph
    assert coord.own_reads(graph) == (*OTHER_READS[:2], *SCORED_READS, *OTHER_READS[2:], "out.weight")
    assert coord.attention_scores(graph) == (SCORES,)
    assert {*SCORED_READS, *OTHER_READS} & coord.through_scores(graph) == set(SCORED_READS)
    assert coord.design_gates("llama", "T1", traced_probes["T1"]["engine"][0]) == dict.fromkeys(
        [*REGISTERED, *OTHER_READS], ("delta",))
    assert coord.design_gates("llama", "T2", traced_probes["T2"]["engine"][0]) == {
        SCORES: coord.QUANTITIES, **dict.fromkeys(SCORED_READS, ("delta",))}
    assert coord.design_gates("llama", coord.REGISTERED, traced_probes["T1"]["engine"][0]) == dict.fromkeys(
        REGISTERED, coord.QUANTITIES)


def test_the_qk_norm_makes_the_forward_invariant_to_w_q_and_w_k_multipliers(traced_probes):
    """`onset.loss_scale_invariant` derives which parameters' reading ops the loss ignores a rescaling of: W_q and W_k
    before the qk-norm, on which the power test's "not exercised" for their multipliers rests (PROTOCOL 1a.1)."""
    graph = traced_probes["T2"]["engine"][0].graph
    readers = {op.output.name for op in graph.ops if op.param is not None}
    assert onset.loss_scale_invariant(graph) & readers == {"blocks.0.mixer.wq.weight", "blocks.0.mixer.wk.weight"}


def test_a_probe_keeps_the_rows_it_gates_and_states_its_premises_on_each(traced_probes):
    """`design_rows` drops a probe's rows outside its gates and adds its premises to each kept row's ``stated``;
    `gated_keys` lists the gated rows."""
    traced = traced_probes["T2"]["engine"][0]
    tensors = [*REGISTERED, SCORES, *SCORED_READS]
    rows = [{"quantity": q, "tensor": t, "stated": ["x"]} for q in coord.QUANTITIES for t in tensors]
    kept = coord.design_rows("llama", "T2", traced, rows)
    expected = [(q, t) for q in coord.QUANTITIES for t in tensors if q in coord.design_gates("llama", "T2", traced)
                .get(t, ())]
    assert [(r["quantity"], r["tensor"]) for r in kept] == expected
    assert all(r["stated"] == ["x", *(s.name for s in coord.probes("llama")["T2"].stated)] for r in kept)
    assert sorted(coord.gated_keys("llama", "T2", traced)) == sorted(("T2", *key) for key in expected)
    assert coord.design_rows("llama", coord.REGISTERED, traced, rows) == [r for r in rows if r["tensor"] in REGISTERED]


def test_a_probes_tokens_follow_its_layout_and_are_distinct_where_it_says():
    cfg = coord._config(_probe_args(coord.probes("llama")["T1"]), "llama", "engine", 128, 7, WIDTHS)
    for probe in coord.probes("llama").values():
        tokens = coord.probe_tokens(cfg, probe, "cpu")
        assert tokens.shape == (probe.layout.sequences, probe.layout.positions + 1)
        assert torch.equal(tokens, coord.probe_tokens(cfg, probe, "cpu"))        # the seed's
        if probe.distinct:
            assert all(len(set(row.tolist())) == len(row) for row in tokens)


@pytest.mark.parametrize("fault, premise", [({"tied": True}, "untied weights"), ({"varying": True}, "scalar gains")])
def test_a_probe_refuses_a_model_breaking_its_checkable_premises(monkeypatch, fault, premise):
    """`run_sample` on a probe refuses a built model whose parameters are tied or whose vector parameters vary."""
    probe = coord.probes("llama")["T1"]
    cfg = coord._config(_probe_args(probe), "llama", "engine", 128, 1, WIDTHS)
    monkeypatch.setattr(coord, "build", lambda *args, **kwargs: (_probe_model(**fault), [], None))
    with pytest.raises(coord.UnsupportedMeasurementError, match=premise):
        coord.run_sample(_probe_args(probe), cfg, None, {}, probe)


def test_the_probes_certify_and_derive_the_registered_coefficients(traced_probes):
    """Each probe's design certifies (`design.refusal`) and its trace derives the registered executed coefficients;
    at one use per step no crossover reaches a gated change but the logits' (the head's vocabulary split: lowers)."""
    for name, derived in traced_probes.items():
        assert design.refusal(derived, WIDTHS, coord.probes("llama")[name].steps) is None, name
    registered = argparse.Namespace(**{**vars(_probe_args(coord.probes("llama")["T1"])), "steps": coord.STEPS})
    assert coord.probe_rules_refusal(registered, WIDTHS) is None        # as `coord.main` calls it
    reach = {name: derived["engine"][1].crossover_reach("width") for name, derived in traced_probes.items()}
    for name, derived in traced_probes.items():
        for tensor, quantities in coord.design_gates("llama", name, derived["engine"][0]).items():
            for quantity in quantities:
                found = {r.direction for r in reach[name].get((quantity, tensor), ())}
                assert found == ({"lowers"} if (name, tensor) == ("T1", "out.weight") else set()), (name, tensor)


def test_coord_measures_and_gates_the_probe_rows_beside_the_registered_ones(tmp_path):
    """A diagnostic on Llama with the probes: every gated probe row is measured (none missing), tagged with its
    design, and carries its premises."""
    code, result = _run_coord(tmp_path, "128,256,512", 1, seeds=2, skip_conformance=True, probes=coord.probes)
    rows = {(r["arm"], r["design"], r["quantity"], r["tensor"]): r for r in result["criteria"]}
    for arm in coord.ARMS:
        for name, probe in coord.probes("llama").items():
            gated = {key for key in map(tuple, result["gated"][arm]) if key[0] == name}
            assert gated and gated == {key[1:] for key in rows if key[0] == arm and key[1] == name}
            assert all({s.name for s in probe.stated} <= set(rows[arm, *key]["stated"]) for key in gated)
    assert not result["missing"]
