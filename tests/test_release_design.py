"""Gate 1a.1's measurement design and its data-free certificate (`experiments.release.design`)."""

import argparse
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from experiments.release import arms, coord, design
from tensor_engine import crossover

WIDTHS = list(coord.WIDTHS["llama"])
ARGS = argparse.Namespace(steps=coord.STEPS)


@pytest.fixture(scope="module")
def registered():
    return design.trace_arms(ARGS, "llama", WIDTHS)


@pytest.fixture(scope="module")
def pilot():
    """The search's first candidate: 8 x 128 positions, vocabulary 320."""
    return design.trace_arms(ARGS, "llama", WIDTHS, design.START)


def _failures(records):
    return [r for r in records if r["reasons"]]


def test_the_registered_llama_design_certifies_and_is_what_the_search_returns(registered):
    records = design.certificate(registered, WIDTHS, coord.STEPS)
    assert records and not _failures(records) and design.refusal(registered, WIDTHS, coord.STEPS) is None
    found, _, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.START, report=lambda line: None)
    assert found == design.DESIGN["llama"] and tried[-1] == (found, None)
    assert [layout for layout, _ in tried][0] == design.START and design.START != found


def test_the_pilot_design_is_refused_with_its_crossovers_and_proposes_the_registered_design(pilot):
    records = design.certificate(pilot, WIDTHS, coord.STEPS)
    assert len(_failures(records)) == len(records) > 0
    assert all("crossovers at or above the smallest width" in r["reasons"][0] for r in records)
    reason = design.refusal(pilot, WIDTHS, coord.STEPS)
    assert "sign_update_coherence" in reason and "x12.57" in reason and "width 1608" in reason
    layout, why = design.proposal(design.START, pilot, WIDTHS, coord.STEPS)
    assert why is None and layout == design.DESIGN["llama"]


def test_the_certificate_reads_the_crossovers_the_runs_trace_reaches(registered, pilot):
    """The derivation's counts are the design's: uses per step (batch x positions) and the head's fan-out."""
    for derived, layout in ((registered, design.DESIGN["llama"]), (pilot, design.START)):
        counts = {(r.crossover.claim, r.crossover.base[0].base)
                  for _, derivation, _ in derived.values()
                  for found in derivation.crossover_reach("width").values() for r in found}
        assert counts == {("sign_update_coherence", layout.uses), ("propagation_split", layout.vocab)}


def test_a_mixed_rows_separation_is_certified_by_both_polar_bounds(registered):
    mixed = [r for r in design.certificate(registered, WIDTHS, coord.STEPS) if r["law"] == "mixed"]
    assert mixed
    for r in mixed:
        assert r["largest"] < 1 and r["gaps"] == 1
        (k_low, k_high), (d_low, d_high) = r["k"], r["decayed"]
        assert k_high < d_low or d_high < k_low      # disjoint cross-sections
        k_bound, decayed_bound = r["bounds"]
        assert k_bound <= 0 and decayed_bound < 0    # K ⊂ {c·y ≤ 0}, d ⊙ K \ {0} ⊂ {c·y > 0}


def test_a_mixed_row_whose_sections_overlap_does_not_certify(pilot):
    (record,) = [r for r in design.certificate(pilot, WIDTHS, coord.STEPS)
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "blocks.stream", "delta")]
    assert record["bounds"] is None and "the sections overlap" in record["reasons"][-1]
    k, decayed = record["k"], record["decayed"]
    assert k[0] <= decayed[1] and decayed[0] <= k[1]


def test_a_mixed_row_with_disjoint_sections_but_a_crossover_in_the_window_fails_on_the_crossover_alone(pilot):
    (record,) = [r for r in design.certificate(pilot, WIDTHS, coord.STEPS)
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "out.weight", "delta")]
    assert record["bounds"][0] <= 0 and record["bounds"][1] < 0
    assert len(record["reasons"]) == 1 and "at or above the smallest width" in record["reasons"][0]


def test_the_unmixed_rule_certifies_exactly_disjoint_exponents_at_enough_widths():
    ratios = [2.0 ** k for k in range(6)]
    power, e = Fraction(2), Fraction(0)
    assert design._linear(power, e, [Fraction(1)], ratios) is None
    assert "meet the decayed ones" in design._linear(power, e, [Fraction(3, 10)], ratios)     # 0 - 0.6 = -0.6 + 0
    assert "widths for" in design._linear(power, e, [Fraction(1), Fraction(2)], ratios[:5])
    assert design._linear(power, e, [Fraction(1), Fraction(2)], ratios) is None
    for drops in ([Fraction(1)], [Fraction(1), Fraction(2)]):    # the rule's claim: X and d ⊙ X are independent
        exps = [power * e, *(power * (e - d) for d in drops)]
        columns = [float(x) for x in (*exps, *(x - power * Fraction(3, 10) for x in exps))]
        matrix = np.stack([np.array(ratios) ** x for x in columns], axis=1)
        assert np.linalg.matrix_rank(matrix) == len(columns)


def test_a_family_of_astronomically_many_atoms_is_not_enumerated():
    def reach(ratio):
        found = crossover.Crossover("hc.fn", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    ratio, 2, None, (), True)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1), cycle=True)

    reached = tuple(reach(0.5) for _ in range(28))
    record = design._row("engine", None, ("delta", "dec.stream"), reached, WIDTHS, {})    # a hang or a crash fails
    assert record["law"] == "mixed" and (record["reaches"], record["gaps"]) == (28, 1)
    assert record["k"] is None and "3^28 atoms" in record["reasons"][0]


def test_the_search_grid_rounds_down_strictly():
    assert [design.below(x) for x in (81.5, 128, 129, 2.5, 1.5, 1)] == [64, 64, 128, 2, 1, None]
    assert design.grid(32, 64) == design.Design(1, 32, 64) and design.grid(256, 64) == design.Design(2, 128, 64)


def test_a_cpu_run_at_a_failing_design_refuses_before_measuring(monkeypatch, capsys, tmp_path):
    def measured(*args, **kwargs):
        raise AssertionError("a seed ran")

    monkeypatch.setitem(design.DESIGN, "llama", design.START)
    monkeypatch.setattr(coord, "run_sample", measured)
    monkeypatch.setattr("sys.argv", ["coord", "--arch", "llama", "--seeds", "2", "--skip-conformance", "--out",
                                     str(tmp_path / "coord.json"), "--device", "cpu"])
    with pytest.raises(SystemExit) as exit_info:
        coord.main()
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "the measurement design is refused" in err and "crossovers at or above the smallest width" in err


def test_the_runs_config_reads_the_design(monkeypatch):
    layout = design.Design(2, 16, 64)
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=10), "llama", "engine", 128, 1, WIDTHS, layout)
    assert (cfg.batch_seqs, cfg.seq, cfg.vocab, cfg.tokens, cfg.micro_seqs) == (2, 16, 64, 2 * 16 * 10, 2)
    assert cfg.reference == {"batch_seqs": 2, "tokens": 2 * 16 * 10, "trace_seqs": 2}
    assert arms._engine_key(cfg)[-1] == 2
    other = replace(cfg, reference={"batch_seqs": 256, "tokens": 10 ** 6})    # any other stage: the trace's own batch
    assert arms._engine_key(other)[-1] == arms.TRACE_BATCH
