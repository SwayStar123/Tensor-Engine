"""Gate 1a.1's measurement design and its data-free certificate (`experiments.release.design`)."""

import argparse
import math
import re
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from experiments.release import arms, coord, design
from tensor_engine import crossover, solve

WIDTHS = list(coord.WIDTHS["llama"])
ARGS = argparse.Namespace(steps=coord.STEPS)


def _hard(layout=None):
    """`design.trace_arms` without the step-one law (`finite_width.declare`): the hard count's crossovers alone, on
    which the certificate's law machinery is tested apart from that law's gate."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(coord.finite_width, "declare", lambda d, *args, **kwargs: d)
        return design.trace_arms(ARGS, "llama", WIDTHS, layout)


@pytest.fixture(scope="module")
def registered():
    return _hard()


@pytest.fixture(scope="module")
def pilot():
    """The search's first candidate: 8 x 128 positions, vocabulary 320."""
    return _hard(design.START)


@pytest.fixture(scope="module")
def registered_certificate(registered):
    return design.certificate(registered, WIDTHS, coord.STEPS)


@pytest.fixture(scope="module")
def pilot_certificate(pilot):
    return design.certificate(pilot, WIDTHS, coord.STEPS)


def _failures(records):
    return [r for r in records if r["reasons"]]


def test_the_registered_llama_designs_law_certifies_and_is_what_its_search_returns(registered, registered_certificate,
                                                                                   monkeypatch):
    """On the hard count's crossovers the search steps from START past its window crossovers to 1 x 64, whose stream
    row's open decay bound has no power on K (`design._bounded`), then halves that row's crossovers' count to the
    registered 1 x 32."""
    records = registered_certificate
    assert records and not _failures(records) and design.refusal(registered, WIDTHS, coord.STEPS) is None
    monkeypatch.setattr(coord.finite_width, "declare", lambda d, *args, **kwargs: d)
    found, _, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.START, report=lambda line: None)
    assert found == design.DESIGN["llama"] and tried[-1] == (found, None)
    assert [layout for layout, _ in tried] == [design.START, design.Design(1, 64, 64), found]
    assert "the open decay bound has no power on K" in tried[1][1]


def test_no_llama_design_certifies_while_its_sign_reads_step_one_law_is_undetermined():
    """A change through the registered steps includes step one, whose sign reads' P_eff nothing declares (`trace_arms`:
    `finite_width.counted`, then `declare`): each gated row is refused, its law undetermined, before any crossover's
    value, and the search proposes no count from START."""
    undetermined = "law undetermined: a step-one crossover's interval has no upper end"
    records = design.certificate(design.trace_arms(ARGS, "llama", WIDTHS), WIDTHS, coord.STEPS)
    assert records and all(r["reasons"][0].startswith(undetermined) for r in records)
    found, _, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.START, report=lambda line: None)
    assert found is None and [layout for layout, _ in tried] == [design.START, None]
    assert tried[0][1].startswith(undetermined) and tried[1][1].startswith("undetermined: crossovers without an upper")


def test_a_gram_concentration_declared_through_the_design_is_refused_by_structure_on_every_llama_read(registered):
    """`--concentrated` declares the dense reads' Gram concentration (`design.declared`), which `trace_arms` carries to
    each sign read's step-one law; on Llama structure refuses it on every read in every arm (their inputs' shared mean
    undecided, `effective_positions.refused`) and each read's input is past a norm or activation
    (`effective_positions._curved`), so every row stays undetermined until #556 derives P_eff."""
    from tensor_engine import finite_width
    held = registered["sp"][1]
    dense = tuple(name for name, law in finite_width.counted(held).items()
                  if "Gram concentration not declared" in law.stated[0].statement)
    parser = argparse.ArgumentParser()
    design.declaring(parser)
    data = design.declared(parser.parse_args(["--concentrated", *dense]))
    assert dense and data.concentrated == dense and design.declared(parser.parse_args([])) is None
    for arm, held, _ in design._derivations(registered):
        found = finite_width.counted(held, data)
        assert all("its declared Gram concentration refused by structure" in found[name].stated[0].statement
                   for name in dense), arm
    derived = design.trace_arms(ARGS, "llama", WIDTHS, data=data)
    for arm, derivation, _ in design._derivations(derived):
        (record,) = (s for s in derivation.stated if s.name == "undetermined finite-width reads")
        past = "its input (past .* is not Gaussian at init|is Gaussian only in the width limit past)"
        assert all(re.search(f"{re.escape(name)}: crossover undetermined: {past}", record.statement)
                   for name in dense), arm
    records = design.certificate(derived, WIDTHS, coord.STEPS)
    assert records and all(r["reasons"][0].startswith("law undetermined: a step-one crossover's interval has no "
                                                      "upper end") for r in records)


def test_the_design_traces_block_zero_qkv_read_the_shared_stream_so_distinct_ids_do_not_reach_them(registered):
    """Block 0's Q / K / V in every arm's design trace: with i.i.d. ids (the registered sampler) or distinct ones
    (`DataLaw.distinct`), P_eff >= 1 only, as they read `blocks.stream`, which carries every block's writes, not a
    lookup of the ids (`effective_positions._lookup`), and past its norm only as the width limit: Gate 1a.1 needs a
    distinct-id sampler, a trace whose block 0 reads the embedding through its norm and declared white cotangents
    before their bracket (`effective_positions._spherical`) applies."""
    from tensor_engine import finite_width
    from tensor_engine.assumptions import DataLaw
    laws = (DataLaw(tokens=(1 / 64,) * 64, tokens_of="tok_ids"), DataLaw(tokens_of="tok_ids", distinct=True))
    for arm, held, _ in design._derivations(registered):
        for law in laws:
            found = finite_width.counted(held, law)
            for name in (f"blocks.0.mixer.w{k}.weight" for k in "qkv"):
                assert found[name].limit and found[name].bracket == (0.0, 1.0), (arm, name)     # past its norm
                assert "no collision law: blocks.stream is a residual stream's" in found[name].stated[0].statement


def test_the_pilot_design_is_refused_with_its_crossovers_and_proposes_one_past_its_window(pilot, pilot_certificate):
    records = pilot_certificate
    assert len(_failures(records)) == len(records) > 0
    assert all("crossovers at or above the smallest width" in r["reasons"][0] for r in records)
    reason = design.refusal(pilot, WIDTHS, coord.STEPS)
    assert "sign_update_coherence" in reason and "x12.57" in reason and "width 1608" in reason
    layout, why = design.proposal(design.START, pilot, WIDTHS, coord.STEPS,
                                  {(r["arm"], r["quantity"], r["tensor"]) for r in records})
    assert why is None and layout == design.Design(1, 64, 64)


def test_the_certificate_reads_the_crossovers_the_runs_trace_reaches(registered, pilot):
    """The derivation's counts are the design's: uses per step (batch x positions) and the head's fan-out."""
    for derived, layout in ((registered, design.DESIGN["llama"]), (pilot, design.START)):
        counts = {(r.crossover.claim, r.crossover.base[0].base)
                  for _, derivation, _ in derived.values()
                  for found in derivation.crossover_reach("width").values() for r in found}
        assert counts == {("sign_update_coherence", layout.uses), ("propagation_split", layout.vocab)}


def test_a_mixed_rows_separation_is_certified_by_both_polar_bounds(registered_certificate):
    mixed = [r for r in registered_certificate if r["law"] == "mixed"]
    assert mixed
    for r in mixed:
        assert r["largest"] < 1 and r["gaps"] == 1
        (k_low, k_high), (d_low, d_high) = r["k"], r["decayed"]
        assert k_high < d_low or d_high < k_low      # disjoint cross-sections
        k_bound, decayed_bound = r["bounds"]
        assert k_bound <= 0 and decayed_bound < 0    # K ⊂ {c·y ≤ 0}, d ⊙ K \ {0} ⊂ {c·y > 0}


def test_a_mixed_row_whose_sections_overlap_does_not_certify(pilot_certificate):
    """The pilot's crossovers sit at 12.57 x the base width, so the family also reaches end ratios far past the decay
    bounds' constants: their refusals (`design._bounded`, both sides) follow the overlap's."""
    (record,) = [r for r in pilot_certificate
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "blocks.stream", "delta")]
    overlap, *unpowered = record["reasons"][-3:]
    assert record["bounds"] is None and "the sections overlap" in overlap
    assert [why.split(":")[0] for why in unpowered] == [f"the {side} decay bound has no power on K"
                                                         for side in coord.SIDES]
    k, decayed = record["k"], record["decayed"]
    assert k[0] <= decayed[1] and decayed[0] <= k[1]


def test_a_mixed_row_with_disjoint_sections_but_a_crossover_in_the_window_fails_on_the_crossover_not_the_separation(
        pilot_certificate):
    """Its sections are disjoint, so d ⊙ K is separated; the crossover at 12.57 x the base width fails it, and with it
    both decay bounds' power (a law at that crossover weight ends within each bound's constant)."""
    (record,) = [r for r in pilot_certificate
                 if (r["arm"], r["tensor"], r["quantity"]) == ("engine", "out.weight", "delta")]
    assert record["bounds"][0] <= 0 and record["bounds"][1] < 0
    window, *unpowered = record["reasons"]
    assert "at or above the smallest width" in window
    assert [why.split(":")[0] for why in unpowered] == [f"the {side} decay bound has no power on K"
                                                         for side in coord.SIDES]


TIE = {"rate": "1", "atoms": [[], [["1/2", 4.0]], [["1", 4.0]]]}    # a tie's family: 1, √(1 + β / r), 1 + β / r
TIE_DROPS = [Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2)]    # its law to fourth order at six widths


@pytest.mark.parametrize("shift", [-coord.DECAY, coord.DECAY])
def test_a_mixed_rows_certificate_reads_the_decay_tests_own_coordinates(shift):
    """The decay test (`coord.decay_exclusion`) reads the decayed fit's Z' = M'ᵀy (`coord.low_side` at e + shift, M' =
    diag(1/d) M), with null M'ᵀ(d⊙K) = MᵀK; a truth in K has its mean in M'ᵀK. The certificate's sections are those
    two cones' in the decayed fit's own map, on the side `coord.decay_shift` gives (lowering −DECAY, raising +DECAY)."""
    ratios = [2.0 ** k for k in range(6)]
    seeds = np.sqrt(1 + 2 / np.asarray(ratios)) * np.exp(0.01 * np.random.default_rng(0).standard_normal((12, 6)))
    fit, decayed = (coord.low_side(e, 2, TIE_DROPS, ratios, seeds, TIE) for e in (Fraction(0), shift))
    mapping = np.asarray(decayed["map"])
    k, d, bounds, failed = design._mixed(Fraction(2), Fraction(0), shift, TIE_DROPS, TIE, ratios)
    assert k == coord.cross_section(coord.cone_generators(fit, mapping))
    assert d == coord.cross_section(coord.cone_generators(decayed, mapping))
    assert np.allclose(d, coord.cross_section(coord.cone_generators(fit, np.asarray(fit["map"]))), rtol=1e-9, atol=1e-12)
    assert failed is None and bounds[0] <= 0 and bounds[1] < 0


def test_a_raising_rows_certificate_shifts_to_growth():
    """`coord.decay_shift`: the decay alternative lies on the side the one-sided slope check leaves open."""
    assert coord.decay_shift(crossover.LOWERS) == -coord.DECAY and coord.decay_shift(crossover.RAISES) == coord.DECAY
    up, down = (design._mixed(Fraction(2), Fraction(0), s, TIE_DROPS, TIE, [2.0 ** k for k in range(6)])
                for s in (coord.DECAY, -coord.DECAY))
    assert up[:2] != down[:2]


def test_the_search_does_not_certify_while_an_arm_is_not_derived(registered, monkeypatch):
    """An arm whose evaluation does not settle (`solve.Unsettled`) makes `coord.main` refuse (`design.refusal`), so the
    search reports no certified design, though every derived row certifies."""
    refused = solve.Unsettled(("the arm's evaluation does not settle",))
    derived = {**registered, "sp": (registered["sp"][0], refused, registered["sp"][2])}
    monkeypatch.setattr(design, "trace_arms", lambda *args, **kwargs: derived)
    found, records, tried = design.search(ARGS, "llama", WIDTHS, coord.STEPS, design.DESIGN["llama"],
                                          report=lambda line: None)
    assert found is None and design.refusal(derived, WIDTHS, coord.STEPS).startswith("sp - -: not derived")
    assert tried[0] == (design.DESIGN["llama"], "not derived: the arm's evaluation does not settle")
    assert not [r for r in records if r["derived"] and r["reasons"]]
    assert design.refusal(derived, WIDTHS, coord.STEPS, refused_arms=False) is None      # a diagnostic's reading


def _reach(ratio, power=2, leading=Fraction(1), dropped=Fraction(1, 2)):
    """An unmixed lowering reach of crossover ``ratio``: its law term β r^-rate, rate = power (leading − dropped)."""
    return crossover.Reach(crossover.Crossover("x", "delta", "width", "claim", "identity", leading, dropped, (), ratio,
                                               power, None, (), True), crossover.LOWERS, Fraction(1))


def test_the_decay_bounds_power_is_certified_on_the_whole_family():
    """`design._bounded`: a decay bound has power where every law of the row's family keeps its end ratio past the
    bound's constant. An unmixed row RMS^2 = a (1 + β / r), 0 ≤ β ≤ ratio, at Llama's widths: its end ratios lie in
    [m, 1], m = (1 + β̄ / 32) / (1 + β̄) at the box's corner (1 / 32 along an unknown ratio's unbounded β). The open
    side needs m > 32^-0.6 ≈ 0.125, the closed side's c = 8 m (`coord.family_end_ratio`) needs 1 < 8 m: the same
    condition, certified at ratio 0.5 (0.677) and 4 (0.225), not at 16 (0.088) or an unknown ratio. A mix: certified
    for the registered design's rows; a tie whose crossover sits far above the base width is not, on either side."""
    ratios = [2.0 ** k for k in range(6)]
    for ratio, certified in ((0.5, True), (4.0, True), (16.0, False), (None, False)):
        found = [design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (_reach(ratio),), None, ratios, side)
                 for side in coord.SIDES]
        assert [why is None for why in found] == [certified, certified], (ratio, found)
    for side in coord.SIDES:
        two, three = (design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (_reach(4.0),) * count, None, ratios,
                                      side) for count in (2, 3))
        assert two is None and three is not None      # the corners: (1 + 8 / 32) / 9 = 0.139, (1 + 12 / 32) / 13 = 0.106
    far = {"rate": "1", "atoms": [[], [["1", 64.0]]]}
    assert not any(design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (), far, ratios, side) is None
                   for side in coord.SIDES)
    near = {"rate": "1", "atoms": [[], [["1", 0.5]]]}
    assert all(design._bounded(crossover.LOWERS, Fraction(2), Fraction(0), (), near, ratios, side) is None
               for side in coord.SIDES)


def test_the_registered_llama_rows_decay_bounds_have_power(registered):
    for arm, derivation, positions in design._derivations(registered):
        for name in positions:
            for quantity in coord.QUANTITIES:
                reached = design._reaches(derivation, (quantity, name), coord.STEPS)
                if not reached:
                    continue
                direction = coord.row_law(reached)[0]
                why, power, _, _, mix = coord.law_terms(reached, len(WIDTHS))
                assert why is None
                exponent = (derivation.forward if quantity == "forward" else derivation.delta)[name]
                ratios = tuple(width / WIDTHS[0] for width in WIDTHS)
                for side in coord.SIDES:
                    assert design._bounded(direction, power, exponent.at({"width": Fraction(1)}), reached, mix,
                                           ratios, side) is None, (arm, quantity, name, side)


def test_the_unmixed_rule_certifies_exactly_disjoint_exponents_at_enough_widths():
    ratios = [2.0 ** k for k in range(6)]
    power, e = Fraction(2), Fraction(0)
    shift = -coord.DECAY
    assert design._linear(power, e, shift, [Fraction(1)], ratios) is None
    assert "meet the decayed ones" in design._linear(power, e, shift, [Fraction(3, 10)], ratios)     # 0 - 0.6 = -0.6 + 0
    assert "widths for" in design._linear(power, e, shift, [Fraction(1), Fraction(2)], ratios[:5])
    assert design._linear(power, e, shift, [Fraction(1), Fraction(2)], ratios) is None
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
    record = design._row("engine", None, ("delta", "dec.stream"), reached, WIDTHS, {}, 1)  # a hang or a crash fails
    assert record["law"] == "mixed" and (record["reaches"], record["gaps"]) == (28, 1)
    assert record["k"] is None and record["reasons"] == [f"law undetermined: {coord.mix_atoms(reached)}"]
    assert "its path mix reads 28 crossovers" in record["reasons"][0]     # `coord.mix_atoms`' own limit, MAX_FACTORS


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
    assert "the measurement design is refused" in err and "a step-one crossover's interval has no upper end" in err


def test_the_runs_config_reads_the_design(monkeypatch):
    layout = design.Design(2, 16, 64)
    cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=10), "llama", "engine", 128, 1, WIDTHS, layout)
    assert (cfg.batch_seqs, cfg.seq, cfg.vocab, cfg.tokens, cfg.micro_seqs) == (2, 16, 64, 2 * 16 * 10, 2)
    assert cfg.reference == {"width": WIDTHS[0], "depth": 1, "batch_seqs": 2, "tokens": 2 * 16 * 10, "trace_seqs": 2}
    assert arms._engine_key(cfg)[-1] == 2
    other = replace(cfg, reference={"batch_seqs": 256, "tokens": 10 ** 6})    # any other stage: the trace's own batch
    assert arms._engine_key(other)[-1] == arms.TRACE_BATCH


def test_a_rows_record_keeps_its_declared_step_one_interval_and_premises():
    """A row reached by a declared step-one crossover (`finite_width.declare`) records its interval and the premises it
    rests on beside the scalar cap; an interval without an upper end (a premise undeclared) refuses the row, its law
    undetermined, before any reading of the crossover's value, and proposes no count."""
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.assumptions import Stated
    premise = Stated("declared cotangent law", "a test's")

    def reach(span):
        found = crossover.Crossover("w", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    span[1], 2, Fraction(1), (), True, (premise,), regime="step one", span=span)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1))

    for span in ((0.25, 0.5), (0.25, math.inf)):
        derivation = SimpleNamespace(delta={"dec.stream": Mono.of()})
        record = design._row("engine", derivation, ("delta", "dec.stream"), (reach(span),), WIDTHS, {}, 1)
        assert record["span"] == span and record["premises"] == [premise.name] and record["largest"] == (
            None if span[1] == math.inf else span[1])
        unbounded = span[1] == math.inf
        undetermined = ("law undetermined: a step-one crossover's interval has no upper end (a premise undeclared; it "
                        "rests on declared cotangent law)")
        assert record["reasons"][:1] == ([undetermined] if unbounded else [])
        derived = {"engine": (None, SimpleNamespace(crossover_reach=lambda axis, r=reach(span): {
            ("delta", "dec.stream"): (r,)}), ["dec.stream"])}
        proposed, why = design.proposal(design.START, derived, WIDTHS, 1, set())
        assert (proposed is None and why.startswith("undetermined: crossovers without an upper end")) == unbounded


def test_a_saturated_crossover_refuses_its_row_and_proposes_no_count():
    """A crossover with no declared interval, certified past the largest float (inf, `Crossover.crossover`), has no
    finite ratio, above or below (none printed): its row is refused as saturated, not as at or above a width, and it
    proposes no count (no division by inf); beside an interval without an upper end (a premise undeclared) the row's
    first reason is that one, undetermined."""
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.assumptions import Stated

    def reach(holds, value=math.inf, span=None, under=()):
        found = crossover.Crossover("w", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (),
                                    value, 2, None if value is None else Fraction(1), (), True, under,
                                    regime="step one", span=span, holds=holds)
        return crossover.Reach(found, crossover.LOWERS, Fraction(1))

    def row(*reached):
        return design._row("engine", SimpleNamespace(delta={"dec.stream": Mono.of()}), ("delta", "dec.stream"),
                           reached, WIDTHS, {}, 1)["reasons"]

    def proposed(r):
        derived = {"engine": (None, SimpleNamespace(crossover_reach=lambda axis: {("delta", "dec.stream"): (r,)}),
                              ["dec.stream"])}
        return design.proposal(design.START, derived, WIDTHS, 1, set())

    for holds in ("above", "below"):
        assert row(reach(holds)) == ["1 of 1 crossovers saturated (past the float range, no ratio), first claim at w"]
        record = design._row("engine", SimpleNamespace(delta={"dec.stream": Mono.of()}), ("delta", "dec.stream"),
                             (reach(holds),), WIDTHS, {}, 1)
        assert record["largest"] is None and "max ratio       ?" in design.table([record])[0]
        found, why = proposed(reach(holds))
        assert found is None and why.startswith("saturated crossovers (past the float range")
    unbounded = reach("above", None, (0.0, math.inf), (Stated("declared cotangent law", "a test's"),))
    assert row(reach("above"), unbounded) == ["law undetermined: a step-one crossover's interval has no upper end (a "
                                              "premise undeclared; it rests on declared cotangent law)"]


def test_a_changes_row_is_refused_where_its_step_one_law_meets_past_the_smallest_width():
    """A change through ten steps includes step one: a read whose past-step-one (hard count) crossover sits at 1 / 4 of
    the smallest width while its declared step-one law meets at 2.5 x it (P_eff above the routed count under
    non-isotropic cotangents: two fixed heads, P_eff 5, fan 5 pi / 2 - 1 against pi) is reached by both
    (`design._reaches`) and refused on the later one, the law reading the past-step-one one alone."""
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.assumptions import Stated

    def found(regime, value, span=None, under=()):
        return crossover.Crossover("w", "delta", "width", "claim", "identity", Fraction(1), Fraction(1, 2), (), value,
                                   2, Fraction(1), (), True, under, regime=regime, span=span)

    first = found("step one", 2.5, (0.5, 2.5), (Stated("declared cotangent law", "a test's"),))
    reached = tuple(crossover.Reach(c, crossover.LOWERS, Fraction(1)) for c in (found("past step one", 0.25), first))
    derivation = SimpleNamespace(delta={"dec.stream": Mono.of()},
                                 crossover_reach=lambda axis: {("delta", "dec.stream"): reached})
    assert design._reaches(derivation, ("delta", "dec.stream"), coord.STEPS) == reached
    record = design._row("engine", derivation, ("delta", "dec.stream"), reached, WIDTHS, {}, coord.STEPS)
    assert record["reaches"] == 2 and record["largest"] == 2.5 and record["span"] == (0.5, 2.5)
    assert record["reasons"][0] == ("1 of 2 crossovers at or above the smallest width 128, largest claim at w (x2.5 = "
                                    "width 320)")
