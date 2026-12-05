"""Gate 1a.1's probe designs (`coord.probes`, PROTOCOL change log 2026-12-05): the registered arm's model and
coefficients run one step on a probe's own batch, its rows read off its own trace, gated where the probe says, its
premises stated on each row."""
import argparse

import pytest
import torch

from experiments.release import coord, design
from tests.plants.experiments import _probe_model
from tests.release_coord import _run_coord

WIDTHS = list(coord.WIDTHS["llama"])


def _probe_args(probe):
    return argparse.Namespace(arch="llama", log2_lr=coord.LOG2_LR["engine"], steps=probe.steps, seeds=1,
                              device="cpu")


@pytest.fixture(scope="module")
def traced_probes():
    """{probe: (its arms' `design.trace_arms`)} on Llama at the registered widths."""
    return {name: design.trace_arms(_probe_args(probe), "llama", WIDTHS, probe.layout, probe.extra)
            for name, probe in coord.probes("llama").items()}


def test_the_probes_are_llamas_one_and_two_position_steps():
    probes = coord.probes("llama")
    vocab = design.DESIGN["llama"].vocab
    assert {name: (p.layout, p.steps, p.distinct, p.extra, p.quantities) for name, p in probes.items()} == {
        "T1": (design.Design(1, 1, vocab), 1, False, (), ("delta",)),
        "T2": (design.Design(1, 2, vocab), 1, True, (coord.SCORES,), coord.QUANTITIES)}
    assert {s.name for s in probes["T1"].stated} == {"norm floor", "scalar gains", "untied weights",
                                                     "W_2 preactivation variance"}
    assert {s.name for s in probes["T2"].stated} == {"norm floor", "scalar gains", "untied weights", "distinct ids"}
    assert coord.probes("deepseek") == {}


def test_a_probe_gates_its_own_rows_and_states_its_premises_on_each():
    """T1 gates the change rows of the registered gated tensors, T2 both quantities of the attention scores; a probe's
    rows outside them are dropped and its premises join each kept row's ``stated``."""
    positions = ["blocks.stream", "out.weight", coord.SCORES]
    assert coord.gated_keys("llama", "T1", positions[:2]) == [("T1", "delta", "blocks.stream"),
                                                               ("T1", "delta", "out.weight")]
    assert coord.gated_keys("llama", "T2", positions) == [("T2", q, coord.SCORES) for q in coord.QUANTITIES]
    assert coord.gated_keys("llama", coord.REGISTERED, positions[:2]) == [
        (coord.REGISTERED, q, t) for q in coord.QUANTITIES for t in positions[:2]]
    rows = [{"arch": "llama", "quantity": q, "tensor": t, "stated": ["x"]} for q in coord.QUANTITIES for t in positions]
    kept = coord.design_rows("llama", "T2", rows)
    assert [(r["quantity"], r["tensor"]) for r in kept] == [(q, coord.SCORES) for q in coord.QUANTITIES]
    assert all(r["stated"] == ["x", *(s.name for s in coord.probes("llama")["T2"].stated)] for r in kept)
    assert coord.design_rows("llama", coord.REGISTERED, rows) == rows


def test_a_probes_tokens_follow_its_layout_and_are_distinct_where_it_says():
    cfg = coord._config(_probe_args(coord.probes("llama")["T1"]), "llama", "engine", 128, 7, WIDTHS)
    for probe in coord.probes("llama").values():
        tokens = coord.probe_tokens(cfg, probe, "cpu")
        assert tokens.shape == (probe.layout.sequences, probe.layout.positions + 1)
        assert torch.equal(tokens, coord.probe_tokens(cfg, probe, "cpu"))        # the seed's
        if probe.distinct:
            assert all(len(set(row.tolist())) == len(row) for row in tokens)


def test_a_probe_refuses_a_model_breaking_its_checkable_premises(monkeypatch):
    """`run_sample` on a probe refuses a built model whose parameters are tied or whose vector parameters vary."""
    probe = coord.probes("llama")["T1"]
    cfg = coord._config(_probe_args(probe), "llama", "engine", 128, 1, WIDTHS)
    monkeypatch.setattr(coord, "build", lambda *args, **kwargs: (_probe_model(tied=True), [], None))
    with pytest.raises(coord.UnsupportedMeasurementError, match="untied weights"):
        coord.run_sample(_probe_args(probe), cfg, None, {}, probe)


def test_the_probes_certify_and_derive_the_registered_coefficients(traced_probes):
    """Each probe's design certifies (`design.refusal`) and its trace derives the registered executed coefficients;
    at one use per step no crossover reaches the stream's change (two-sided), the logits' change keeps only the head's
    vocabulary split (lowers), and none reaches the scores at T2."""
    for name, derived in traced_probes.items():
        assert design.refusal(derived, WIDTHS, coord.probes("llama")[name].steps) is None, name
    assert coord.probe_rules_refusal(_probe_args(coord.probes("llama")["T1"]), WIDTHS) is None
    reach = {name: derived["engine"][1].crossover_reach("width") for name, derived in traced_probes.items()}
    assert not reach["T1"].get(("delta", "blocks.stream"))
    assert {r.direction for r in reach["T1"][("delta", "out.weight")]} == {"lowers"}
    assert all(not reach["T2"].get((q, coord.SCORES)) for q in coord.QUANTITIES)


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
