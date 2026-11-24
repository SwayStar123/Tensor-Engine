"""Typed assumptions: strings are coerced to enums / fractions, unknown values raise, and every coerced field
equals and serialises as the string it replaces."""
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from tensor_engine import (Assumptions, Beta, BroadcastMean, Coherence, GradientScale, JointLaw, Mono, Propagation,
                           Structure, TrainingScale)
from tensor_engine import rules
from tensor_engine.assumptions import (GAUSSIAN_SCORE_MOMENT_REGIME, HEAD_AVERAGED_SCORES, SPREAD_ATTENTION_BEYOND_SAMPLE,
                                       Check, DataLaw, Rung, Stated)
from tensor_engine.solve import CHANNELS

STRING_FIELDS = ("update_alignment", "activation_alignment", "gradient_scale", "value_independence",
                 "capture_joint_law")


def test_rules_still_exports_assumptions():
    assert rules.Assumptions is Assumptions


def test_strings_are_coerced_to_enums():
    a = Assumptions(update_alignment="flat", activation_alignment="independent",
                    gradient_scale="init", structures=(("W", "sign"),))
    assert a.update_alignment is Structure.FLAT
    assert a.activation_alignment is Coherence.INDEPENDENT
    assert a.gradient_scale is GradientScale.INIT
    assert a.structures == (("W", Structure.SIGN),) and a.structures[0][1] is Structure.SIGN
    assert Assumptions() == Assumptions(update_alignment="aligned", gradient_scale="training", value_independence="1")


@pytest.mark.parametrize("value, text", [("1", "1"), ("1/2", "1/2"), ("13/20", "13/20"), ("0", "0"),
                                         (Fraction(1, 2), "1/2"), (1, "1"), (0, "0")])
def test_fractions_keep_their_string_form(value, text):
    a = Assumptions(value_independence=value, update_alignment=value)
    for name in ("value_independence", "update_alignment"):
        field = getattr(a, name)
        assert isinstance(field, Beta) and field == text and str(field) == text and f"{field}" == text
        assert field.fraction == Fraction(text)


@pytest.mark.parametrize("field", STRING_FIELDS)
def test_fields_format_as_the_old_strings(field):
    """str(), f-strings, format specs, hashing and equality of every coerced field match the plain string."""
    values = {"update_alignment": ["aligned", "flat", "sign", "independent", "1/2"],
              "activation_alignment": ["aligned", "independent"],
              "gradient_scale": ["init", "training"],
              "value_independence": ["1", "1/2", "13/20"],
              "capture_joint_law": ["unknown", "independent"]}[field]
    for text in values:
        value = getattr(Assumptions(**{field: text}), field)
        assert value == text and hash(value) == hash(text)
        assert str(value) == text and repr(value) == repr(text) and f"{value}" == text and f"{value:12s}" == f"{text:12s}" and "%s" % value == text
        assert {text: 1}[value] == 1


@pytest.mark.parametrize("kwargs", [{"update_alignment": "algned"}, {"update_alignment": "diluted"},
                                    {"propagation": "spectral"}, {"activation_alignment": "diluted"},
                                    {"activation_alignment": "1/2"}, {"gradient_scale": "train"},
                                    {"activation_alignment": "diluted"},
                                    {"value_independence": "independent"}, {"value_independence": "3/2"},
                                    {"value_independence": "-1/2"},
                                    {"structures": (("W", "flt"),)}, {"value_independence": 0.5},
                                    {"gradient_scale": None}, {"capture_joint_law": "marginal"}])
def test_unknown_values_raise(kwargs):
    with pytest.raises(ValueError):
        Assumptions(**kwargs)


def test_duplicate_broadcast_means_raise():
    with pytest.raises(ValueError, match="duplicate broadcast_means outputs.*use"):
        Assumptions(broadcast_means=(("use", BroadcastMean(Mono())),
                                     ("use", BroadcastMean(Mono.of(width=-1)))))


def test_duplicate_across_overlaps_raise():
    """Two overlaps for one average would read differently in Python (the last) and Lean (`find?`: the first)."""
    with pytest.raises(ValueError, match=r"duplicate across_overlaps outputs \['attn'\]"):
        Assumptions(across_overlaps=(("attn", Mono.of(width="-1/2")), ("attn", Mono())))


def test_helpers_accept_strings_and_members():
    K, P = Mono.of(width=1), Mono.of(positions=1)
    assert rules.sum_gains(K, "aligned") == rules.sum_gains(K, Coherence.ALIGNED) == [K]
    assert rules.sum_gains(K, "1/2") == rules.sum_gains(K, Beta("1/2")) == rules.sum_gains(K, Fraction(1, 2))
    assert rules.update_gains(K, K, "flat") == rules.update_gains(K, K, Structure.FLAT)
    assert rules.update_gains(K, K, "1/2", P) == rules.sum_gains(K, "1/2")
    with pytest.raises(ValueError):
        rules.sum_gains(K, "diluted")
    with pytest.raises(ValueError):
        rules.sum_gains(K, "algned")
    with pytest.raises(ValueError):
        rules.update_gains(K, K, "flatt")


def test_change_channels_have_stable_serialized_names():
    assert CHANNELS == ("shared", "local", "prop", "prop_grown")
    assert [f"D{c}" for c in CHANNELS] == ["Dshared", "Dlocal", "Dprop", "Dprop_grown"]


def test_training_scale_dominance():
    scale = TrainingScale(axis_ranges=(("batch", 1, 2),))
    assert scale.axis_ranges == (("batch", 1, 2),)

def test_stated_assumptions_are_named_and_empty_by_default():
    from dataclasses import fields

    from tensor_engine.solve import Derivation
    s = Stated("spread_attention", "softmax weights spread over K_eff ~ K keys", unverifiable="idealised")
    assert (s.name, s.statement) == ("spread_attention", "softmax weights spread over K_eff ~ K keys")
    assert {f.name: f.default for f in fields(Derivation)}["stated"] == ()


def test_propagation_shares_default_to_the_whole_change_built():
    """`Assumptions.propagation` is derived (None) unless given; a `Propagation` lists the built share of each use (an
    exponent <= 0 relative to the change, None: nothing is built) and reads the whole change built for the others."""
    assert Assumptions().propagation is None
    p = Propagation((("head", Mono.of(width="-1/2")), ("indexer", None)))
    assert p.share("head") == Mono.of(width="-1/2") and p.share("indexer") is None
    assert p.share("other") == Mono() and Propagation(default=None).share("other") is None
    assert Assumptions(propagation=p).propagation is p
    assert hash(p) == hash(Propagation((("head", Mono.of(width="-1/2")), ("indexer", None))))
    assert Propagation((("b", Mono()), ("a", None))) == Propagation((("a", None), ("b", Mono())))
    assert Propagation((("a", Mono()), ("a", None))).share("a") is None            # the last entry of a use wins
    with pytest.raises(ValueError):
        Assumptions(propagation="independent")


def _held(value):
    """The `Stated`s ``value`` holds: itself, or the members of a tuple of them."""
    return [value] if isinstance(value, Stated) else \
        [v for v in value if isinstance(v, Stated)] if isinstance(value, tuple) else []


def _held_stateds():
    """Every `Stated` a module constant or a class attribute holds (alone or in a tuple)."""
    import importlib
    import inspect
    import pkgutil

    import tensor_engine
    modules = [importlib.import_module(info.name) for info in pkgutil.walk_packages(tensor_engine.__path__,
                                                                                     "tensor_engine.")]
    found = [s for module in modules for value in vars(module).values() for s in _held(value)]
    found += [s for module in modules for cls in vars(module).values() if inspect.isclass(cls)
              for value in vars(cls).values() for s in _held(value)]
    return list(dict.fromkeys(found))


def _inventory_stateds():
    """The held `Stated`s and the instances the small grid derivations and their rules state; a dynamic family (built
    by a function) only where those reach it."""
    from tensor_engine import derive_for, parameterize
    from tests.derivation_grid import ASSUMPTIONS, GRAPHS, OPTIMIZERS

    found = _held_stateds()
    for graph in ("mlp2_relu", "attn_plain"):
        for optimizer in OPTIMIZERS.values():
            d = derive_for(GRAPHS[graph](), optimizer, ASSUMPTIONS["default"])
            found += d.stated
            found += (s for rule in parameterize(d, optimizer).values() for s in rule.assumes)
    return list(dict.fromkeys(found))


def _expected_rung(s: Stated) -> Rung:
    """The rung ``s``'s evidence earns, read off its fields: each referenced claim registered and declaring the
    discharge, a check one `premise_checks` function runs."""
    from tensor_engine.claims import CLAIMS
    if s.references:
        assert all(name in CLAIMS and s.name in CLAIMS[name].discharges for name in s.references), s.name
        return Rung.REFERENCED
    if s.check:
        from tensor_engine.premise_checks import CHECKS
        assert s.check in CHECKS, s.name
        return Rung.CHECKABLE
    return Rung.IRREDUCIBLE if s.irreducible else Rung.STATED


def test_every_inventory_assumption_reads_the_rung_its_evidence_earns():
    """Each inventory statement's rung is the one its evidence gives (the held-only "bounded radial share" among them).
    A per-use proof is no rung but a derived record at the use, under its guard: `schedule`'s Adam clock bound
    (`adam_clock_bound`, its statement absent there) and the decay coherence on a scale-invariant weight
    (`decay_tangent_momentum`, decided-only); the stated forms, and the representable second moment, stay stated."""
    from tensor_engine.assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, MOVING_BETA_STEP_BOUND,
                                           REPRESENTABLE_SECOND_MOMENT, Decision)
    from tensor_engine.calculus import Elementwise
    from tensor_engine.primitives.norm import Norm
    from tensor_engine.sde import schedule
    stateds = _inventory_stateds()
    assert set(Norm.assumes) <= set(stateds)
    scheduled = schedule(Elementwise(), TrainingScale(Mono.of(tokens=-1)), betas=(0.9, 0.95), eps=1e-8)
    rungs = {s: s.rung for s in stateds + list(scheduled.assumes)}
    assert all(rung is _expected_rung(s) for s, rung in rungs.items())
    assert {rungs[s] for s in (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, MOVING_BETA_STEP_BOUND,
                               REPRESENTABLE_SECOND_MOMENT)} == {Rung.STATED}
    assert MOVING_BETA_STEP_BOUND not in scheduled.assumes and REPRESENTABLE_SECOND_MOMENT in scheduled.assumes
    assert [(o.name, o.outcome) for o in scheduled.decided] == [(MOVING_BETA_STEP_BOUND.name, Decision.DERIVED)]


def test_the_check_registry_binds_every_check_to_one_function():
    """`premise_checks.CHECKS`, built by `premise_checks.checks`, holds exactly the `Check`s the engine's statements
    and check constants carry, each bound to the one function named for it; binding a check twice, or to a function
    named for another, raises."""
    import importlib
    import pkgutil

    import tensor_engine
    from tensor_engine.assumptions import NORM_EPS_DOMINANCE
    from tensor_engine.premise_checks import CHECKS, checks
    held = {value for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine.")
            for value in vars(importlib.import_module(info.name)).values() if isinstance(value, Check)}
    carried = {s.check for s in _held_stateds() + _inventory_stateds() if s.check}
    assert set(CHECKS) == held | carried
    assert all(f.check == c and f.__name__ == c.name for c, f in CHECKS.items())
    with pytest.raises(ValueError, match="bound twice"):
        checks(NORM_EPS_DOMINANCE.check)(lambda model: None)

    def misnamed(model):
        return None
    with pytest.raises(ValueError, match="named for another"):
        checks(Check("unbound_check"))(misnamed)
    assert Check("unbound_check") not in CHECKS


def test_every_stated_rung_reads_without_torch():
    """`Stated.rung` validates its evidence with torch unavailable: every module-level `Stated` of a module that
    imports without torch reads the rung it reads with torch, and `schedule` decides the Adam clock bound at its use.
    A module that fails to import must fail on torch alone."""
    import importlib
    import json
    import subprocess
    import sys

    code = """
import importlib, json, pkgutil, sys
sys.modules["torch"] = None
import tensor_engine
from tensor_engine.assumptions import Stated
read, blocked = [], []
for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine.", onerror=lambda name: blocked.append([name, str(sys.exc_info()[1])])):
    try:
        module = importlib.import_module(info.name)
    except ImportError as error:
        blocked.append([info.name, str(error)])
        continue
    read += [[info.name, attr, value.rung.value] for attr, value in vars(module).items() if isinstance(value, Stated)]
from tensor_engine.calculus import Elementwise
from tensor_engine.exponents import Mono
from tensor_engine.sde import TrainingScale, schedule
scheduled = [o.outcome.value for o in schedule(Elementwise(), TrainingScale(Mono.of(tokens=-1)), betas=(0.9, 0.95),
                                               eps=1e-8).decided if o.name == "moving-beta step bound"]
assert sys.modules["torch"] is None
print(json.dumps({"read": read, "blocked": blocked, "scheduled": scheduled}))
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout)
    assert all("torch" in error for _, error in result["blocked"]), result["blocked"]
    assert result["read"] and result["scheduled"] == ["derived"]
    for module, attr, rung in result["read"]:
        assert getattr(importlib.import_module(module), attr).rung.value == rung, (module, attr)
    assert ["tensor_engine.assumptions", "DECAY_EQUILIBRIUM_TANGENT", "stated"] in result["read"]


def test_no_held_assumption_carries_an_irreducible_mark():
    held = _held_stateds()
    assert held
    assert [s.name for s in held if s.irreducible is not None] == []     # set only at a use (`Stated.supplied`)


@pytest.mark.parametrize("evidence", [{"references": ("a",)}, {"check": Check("conformance"), "unverifiable": None}])
def test_an_irreducible_assumption_is_neither_referenced_nor_checked(evidence):
    marked = DataLaw(tokens=(1.0,), targets=(1.0,)).statements()[0]
    with pytest.raises(ValueError, match="one kind of evidence"):
        replace(marked, **evidence)


def test_the_data_law_reports_its_declared_laws_apart_from_the_independence_it_models():
    from tensor_engine.assumptions import INDEPENDENT_TOKENS, DataLaw, Rung

    laws, independence = DataLaw.from_counts(tokens=(3, 1), targets=(3, 1)).statements()
    assert laws.rung is Rung.IRREDUCIBLE and "collision probability" in laws.statement
    assert independence is INDEPENDENT_TOKENS and independence.rung is Rung.STATED
    default, _ = DataLaw().statements()
    assert default.rung is Rung.STATED and "uniform" in default.statement     # the engine's reading, not declared


def test_a_target_law_filled_in_from_the_token_counts_is_not_declared():
    from tensor_engine.assumptions import DataLaw, Rung
    law = DataLaw.from_counts(tokens=(3, 1))
    assert law.targets == law.tokens                    # filled in, not given
    assert law.statements()[0].rung is not Rung.IRREDUCIBLE


def test_negative_control_an_undeclared_target_law_is_stated():
    from tensor_engine.assumptions import DataLaw, Rung
    assert DataLaw(tokens=(0.75, 0.25)).statements()[0].rung is Rung.STATED
    assert DataLaw.from_counts(tokens=(3, 1), targets=(1, 1)).statements()[0].rung is Rung.IRREDUCIBLE


FINDINGS_LOG = Path(__file__).resolve().parents[1] / "docs" / "findings_log.md"
# P42 open §1 (external derivation P42): the hypotheses and quantifiers of the sharp first-step threshold
SPREAD_THRESHOLD_SCOPE = ("beta > 0", "T = 1", "uniformly over realizable normalised Grams", "|l'(0)| <= 1",
                          "a common Lipschitz constant L on l'", "the boundary excluded", "not for each model",
                          "beta <= 0 is not covered", "e_2 = 146")
# P49 (external derivation P49 (30), (58), (76)): the comparison theorem's bound and scope, the counterexample's family
SPREAD_ALL_T_SCOPE = ("theta = eta keys^(2/3)", "zeta_2 = 15", "common L", "gamma >= 3 / (4 T)", "beta = 2/3",
                      "equicorrelated tokens", "rho = 1/2", "eta = 1/100",
                      "K_eff / keys -> 0", "rank <= width", "|l'(0)| <= 1 and a common Lipschitz constant L on l'",
                      "squared targets equal to 1", "0 < delta <= 1", "deterministic limit", "in probability")
# the hypotheses SPREAD_ATTENTION_BEYOND_SAMPLE's readings and its trained persistence rest on (P42 open, P49)
SPREAD_HYPOTHESES = ("every weight in [a/keys, b/keys]", "a score range bounded independently of the scaling axes",
                     "noncancelling", "realizable normalised Grams (PSD, unit diagonal, rank <= width)",
                     "|l'(0)| <= 1 and a common Lipschitz constant L on l'", "converged scores need not spread",
                     "eps > 0 fixed independently of the scaling axes", "sharpness learned through q.k is not covered",
                     "ordinary attention", "frozen tokens", "simultaneous plain SGD", "fixed rate exponent", "fixed T",
                     "are sufficient", "not necessary: identical tokens")
# P42 open §3: the per-entry derivative reading's premise, and the aggregate one K_eff gives (test_spread_attention.py
# executes the counterexample)
DERIVATIVE_PREMISE = ("K_eff = Theta(keys)", "supports only the aggregate reading", "every weight in [a/keys, b/keys]",
                      "p_1 = keys^-1/2, the rest uniform")
# P43 (external derivation P43, items 4, 8, 1, 4): the smallest weight's regimes and scope
SMALLEST_WEIGHT_REGIMES = ("at init, H^(-beta_p + o_P(1))", "(p + 1)^-1 exp(-O_P(ln^k_t H))",
                           "Theta_P(ln^3 H) at t = 1", "Theta_P(ln^5 H) at t = 2", "fixed positions S, d and T",
                           "frozen tokens", "canonical-rate SGD")


def _findings_entry(title_start):
    entries = [entry for entry in FINDINGS_LOG.read_text(encoding="utf-8").split("\n## ") if entry.startswith(title_start)]
    assert len(entries) == 1, title_start
    return " ".join(entries[0].split())


@pytest.mark.parametrize("stated, entry, scope", [
    (None, "2026-11-10 — Spread attention's derivative", SPREAD_THRESHOLD_SCOPE),
    (None, "2026-11-10 — Trained attention at the critical keys rate", SPREAD_ALL_T_SCOPE),
    (None, "2026-11-10 — Spread attention's derivative", DERIVATIVE_PREMISE),
    (HEAD_AVERAGED_SCORES, "2026-11-10 — Uniform head scores are refuted", SMALLEST_WEIGHT_REGIMES)])
def test_pro_results_keep_their_source_scope(stated, entry, scope):
    """The findings entry (and the assumption, where it quotes the result) name each hypothesis and regime of the
    source result. It guards against dropped hypotheses, not wrong values, which the source-anchored lists and the
    review cover."""
    found = _findings_entry(entry)
    assert [s for s in scope if s not in found] == []
    if stated is not None:
        assert [s for s in scope if s not in " ".join(stated.statement.split())] == []


def test_spread_attention_states_its_operative_hypotheses():
    """The premise names the hypotheses a use rests on and cites, by title, the findings that hold the results."""
    text = " ".join(SPREAD_ATTENTION_BEYOND_SAMPLE.statement.split())
    assert [s for s in SPREAD_HYPOTHESES if s not in text] == []
    for title in ("Spread attention's derivative", "Trained attention at the critical keys rate"):
        assert f'"{title}' in text
        _findings_entry(f"2026-11-10 — {title}")


def test_attention_prose_keeps_the_gaussian_head_bound_and_collision_and_calibration_scope():
    """Guard the corrected mathematical scope against reverting to the earlier unconditional prose."""
    from tensor_engine.claims import ATTENTION_SCORE_SCALE_MOMENT
    entry = _findings_entry("2026-11-12 — Gaussian attention moments need a head bound")
    for text in (entry, GAUSSIAN_SCORE_MOMENT_REGIME.statement, ATTENTION_SCORE_SCALE_MOMENT.statement):
        assert "lambda <= s_0" in text and "head_dim > 32 s_0 eventually" in text
    assert "bounded-score Lean theorem does not prove the Gaussian case" in entry
    assert "m ≍ π, P ≍ max(π, 1/d)" in entry
    assert "q_v / T base-point bound remains an explicit assumption" in entry
    assert "No coefficient agreement or separation is claimed" in entry
    claim = ATTENTION_SCORE_SCALE_MOMENT.statement
    assert "exactly E[o_j^2] = sigma_v^2 (m + lambda A)" in claim
    assert "not m + lambda P" in claim and "for every draw" in claim


def test_a_statement_carries_a_check_or_an_unverifiable_label_exactly_one():
    from tensor_engine.assumptions import Unverifiable
    with pytest.raises(ValueError, match="a check or an unverifiable label"):
        Stated("bare", "s")
    with pytest.raises(ValueError, match="a check or an unverifiable label"):
        Stated("both", "s", check=Check("norm_eps_dominance"), unverifiable="limit")
    with pytest.raises(TypeError, match="check is a `Check`"):
        Stated("named", "s", check="norm_eps_dominance")
    with pytest.raises(ValueError, match="unknown unverifiable"):
        Stated("typo", "s", unverifiable="limits")
    assert Stated("label", "s", unverifiable="limit").unverifiable is Unverifiable.LIMIT


def _stated_calls():
    """Every ``Stated(...)`` call in tensor_engine, as (site, its keyword names)."""
    import ast
    package = Path(__file__).resolve().parents[1] / "tensor_engine"
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Stated":
                yield f"{path.relative_to(package)}:{node.lineno}", {k.arg for k in node.keywords}


def test_every_stated_has_a_checker_or_is_labelled_unverifiable():
    """The meta-test: every statement the engine builds carries a check a `premise_checks` function runs, or why no
    finite check establishes it. Statically over every ``Stated(...)`` call (each passes ``check`` or
    ``unverifiable``; the rules loader passes both from the record), and on every statement the inventory derivations
    and rules state."""
    import importlib
    import pkgutil

    import tensor_engine
    from tensor_engine.assumptions import Unverifiable
    from tensor_engine.premise_checks import CHECKS
    calls = dict(_stated_calls())
    source = (Path(__file__).resolve().parents[1] / "tensor_engine" / "assumptions.py").read_text().split("\n")
    known = [f"assumptions.py:{i + 1}" for i, line in enumerate(source)
             if line.startswith("NORM_EPS_DOMINANCE = Stated(") or "return Stated(f\"traced power laws" in line]
    assert len(known) == 2 and set(known) <= set(calls)     # a constant's and a factory's call are both scanned
    assert [site for site, keywords in calls.items() if not keywords & {"check", "unverifiable"}] == []
    held = [value for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine.")
            for value in vars(importlib.import_module(info.name)).values() if isinstance(value, Stated)]
    for s in held + _inventory_stateds():
        if s.check:
            assert s.check in CHECKS, s.name
        else:
            assert isinstance(s.unverifiable, Unverifiable), s.name
