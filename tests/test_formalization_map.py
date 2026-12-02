"""The formalization map's generator (`tools/formalization_map.py`): the parts that need no Lean run. The roots cover
every claim, a line counts for the best bridge of the roots that use it, and every Lean file of the project is
attributed to an area. Nothing here reads `docs/formalization_map.md`: an integration train writes it (`--write`), and
the release checks it current (`--check`)."""
from tensor_engine import claim_readers
from tensor_engine.claims import AREAS
from tensor_engine.claims.core import Bounds
from tests.lean_runner import failure, lake, requires_lean
from tools import formalization_map as fm
from tools.coefficient_certificates import CERTIFIED as COEFFICIENTS
from tools.solver_certificates import CERTIFIED
import pytest

NO_TOTAL = frozenset()


def _flagged_assumption_names():
    """Collect flags independently of the generator's disposition table."""
    import importlib
    import pkgutil
    import tensor_engine
    from tensor_engine.assumptions import Stated

    names = set()
    for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if info.name.startswith("tensor_engine.claims"):
            continue
        module = importlib.import_module(info.name)
        for value in vars(module).values():
            if isinstance(value, Stated):
                names.add(value.name)
            if isinstance(value, type) and value.__module__ == info.name:
                declared = vars(value).get("assumes", ())
                if isinstance(declared, (tuple, list)):
                    names.update(item.name for item in declared if isinstance(item, Stated))
    return names


def test_roots_cover_every_claim_theorem_and_the_differential_modules():
    roots = fm.roots(NO_TOTAL)
    names = {r for r, _, _ in roots}
    for module in AREAS.values():
        for claim in module.CLAIMS:
            assert all(f"TensorEngine.{t}" in names for t in claim.theorems()), claim.name
    assert {f"module:{m}" for m in fm.DIFFERENTIAL_MODULES} <= names
    assert {c for _, c, _ in roots} <= set(fm.ORDER)
    demoted = fm.demoted_roots(NO_TOTAL)
    assert demoted["TensorEngine.rule_model_mlp2_real_identity_holds"] == fm.CONDITIONAL
    assert demoted["TensorEngine.rule_model_forward_graph_from_claims_identity_holds"] == fm.ONE_SIDED
    assert [r for r, c, _ in roots if r in demoted and c in fm.ENGINE] == []


def test_declared_certificate_bridges_exist_and_cover_every_certified_name():
    assert fm.uncovered_certificates() == []
    expected = {f"TensorEngine.Proofs.{area}.{name}" for area, names in (("Solver", CERTIFIED), ("Coefficients", COEFFICIENTS))
                for name in names}
    assert fm.certificate_modules() == expected


def test_a_renamed_or_missing_declared_test_is_reported():
    node = fm.CERTIFICATE_BRIDGES[0][1][0]
    problems = fm.uncovered_certificates(fm.CERTIFICATE_BRIDGES[:1], {node + "_renamed": set(CERTIFIED)})
    assert {p.split(":")[1].split()[0] for p in problems} == set(CERTIFIED)


def test_a_certified_name_without_a_declared_test_is_reported(monkeypatch):
    import tools.solver_certificates as generator
    monkeypatch.setattr(generator, "CERTIFIED", (*CERTIFIED, "Uncovered"))
    collected = {fm.CERTIFICATE_BRIDGES[0][1][0]: set(CERTIFIED)}
    problems = fm.uncovered_certificates(fm.CERTIFICATE_BRIDGES[:1], collected)
    assert [p for p in problems if "has no declared test" in p] == [
        f"tools.solver_certificates: Uncovered has no declared test among {fm.CERTIFICATE_BRIDGES[0][1]}"]


def test_claims_read_by_rules_are_rule_bridged():
    from dataclasses import replace
    readers = claim_readers.readers()
    from tensor_engine.claims import GRADIENT_NOISE_SCALE, LINEAR_INIT_FORWARD, SDE_GRADIENT_NOISE
    exact = replace(LINEAR_INIT_FORWARD, name="unconditional_linear", per_use=())
    assert fm.claim_category(exact, "Linear", readers[LINEAR_INIT_FORWARD.name], total=NO_TOTAL) == "rule"
    noise = readers.get(GRADIENT_NOISE_SCALE.name, ())
    assert fm.claim_category(GRADIENT_NOISE_SCALE, "Schedules", noise, total=NO_TOTAL) == "research"
    # no code reads this claim: `used_by` only names `sde.schedule`, which takes the exponent from the arithmetic claims
    assert fm.claim_category(SDE_GRADIENT_NOISE, "Schedules", readers.get(SDE_GRADIENT_NOISE.name, set()),
                             total=NO_TOTAL) == "cited"


def test_a_claim_only_listed_or_guarded_is_not_rule_bridged():
    """SINKHORN_COLUMN_SENSITIVITY: listed in Sinkhorn's `claims`, and the copy rule checks its fact and raises
    without it; ATTENTION_AVERAGE_ENERGY: listed in Attend's `claims` and handed to an `Averaging` that checks a fact.
    Both are mentions, not readings."""
    from tensor_engine.claims import ATTENTION_AVERAGE_ENERGY, SINKHORN_COLUMN_SENSITIVITY
    readers, mentions = claim_readers.readers(), claim_readers.mentions()
    for claim, area in ((SINKHORN_COLUMN_SENSITIVITY, "SinkhornSensitivity"), (ATTENTION_AVERAGE_ENERGY, "AttnBall")):
        assert fm.claim_category(claim, area, readers.get(claim.name, ()), mentions.get(claim.name, ()),
                                 total=NO_TOTAL) == "named"


def test_a_conditional_or_one_sided_claim_never_takes_an_engine_bridge():
    """Resting on hypotheses no use discharges or witnessed by a zero or draw-independent history: conditional;
    otherwise concluding one side only: one-sided. Demoted from every engine bridge (read by a rule, about the rule
    model, credited via use)."""
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_INIT_FORWARD, RULE_MODEL_MLP2_REAL as claim
    from tensor_engine.claims.core import GRADIENT_INDEPENDENCE, Bounds, History
    read = claim_readers.readers()[LINEAR_INIT_FORWARD.name]
    assert fm.claim_category(replace(LINEAR_INIT_FORWARD, name="unconditional_linear", per_use=(), bounds=Bounds.UPPER),
                             "Linear", read, total=NO_TOTAL) == "one-sided"
    # a reading declared one-sided (terms_kind) on the side its conclusion proves keeps its bridge
    from tensor_engine.claims import NORMALIZED_UPDATE_OPERATOR as floor
    assert (floor.terms_kind, floor.bounds) == ("lower", Bounds.LOWER)
    assert fm.claim_category(replace(floor, name="unconditional_floor"), "GrownMap", ("rules.grown_operator",),
                             total=NO_TOTAL) == "rule"
    about_model = {f"TensorEngine.{t}" for t in claim.theorems()}
    exact = replace(claim, bounds=Bounds.EXACT, conditional_on=(), witness=None)
    assert fm.claim_bridge(claim, "RuleCheck", (), about_model, total=NO_TOTAL) == ("conditional", False)
    assert fm.claim_bridge(exact, "RuleCheck", (), about_model, total=NO_TOTAL) == ("rule model", False)
    for change, bridge in (({"bounds": Bounds.LOWER}, "one-sided"), ({"bounds": Bounds.UPPER}, "one-sided"),
                           ({"conditional_on": (GRADIENT_INDEPENDENCE,)}, "conditional"),
                           ({"witness": History.ZERO}, "conditional"),
                           ({"witness": History.DRAW_INDEPENDENT}, "conditional")):
        assert fm.claim_bridge(replace(exact, **change), "RuleCheck", (), about_model,
                               total=NO_TOTAL) == (bridge, False)
    assert fm.claim_bridge(replace(exact, witness=History.GRADIENT), "RuleCheck", (), about_model, total=NO_TOTAL) == \
        ("rule model", False)
    uses = fm.Uses({f"TensorEngine.{t}": ("P", 1, ["rule"]) for t in claim.theorems()}, {}, {"P": "RuleCheck"})
    assert fm.claim_bridge(claim, "RuleCheck", (), set(), uses, total=NO_TOTAL) == ("conditional", True)
    assert fm.claim_bridge(replace(exact, bounds=Bounds.UPPER), "RuleCheck", (), set(), uses,
                           total=NO_TOTAL) == ("one-sided", True)
    assert fm.claim_bridge(exact, "RuleCheck", (), set(), uses, total=NO_TOTAL) == ("rule", True)

    # a proof serving only demoted roots (AdamPositions under an undeclared root) serves demoted, whatever the claim
    demoted = fm.Uses({f"TensorEngine.{t}": ("P", 1, ["undeclared", "research"]) for t in claim.theorems()}, {},
                      {"P": "RuleCheck"})
    assert fm.claim_bridge(exact, "RuleCheck", (), set(), demoted, total=NO_TOTAL) == ("serves demoted", True)
    assert fm.claim_bridge(claim, "RuleCheck", (), set(), demoted, total=NO_TOTAL) == ("serves demoted", True)


@pytest.fixture
def probe(monkeypatch):
    """A conditions-free copy of `linear_lookup_rows` (two terms, read by a rule) whose only ATTAINS entries are the
    given ones (term -> how), and a reading of its bridge with ``exact_terms`` declared (None: undeclared)."""
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_LOOKUP_ROWS
    from tensor_engine.claims.attainment import Table
    base = replace(LINEAR_LOOKUP_ROWS, name="rows_probe", exact_terms=None)
    read = claim_readers.readers()[LINEAR_LOOKUP_ROWS.name]

    def bridge(entries: dict[int, str], terms: tuple[int, ...] | None) -> str:
        table = Table({("linear", "param_activation", base.name, term, "factor+x0"): (how, "a reason")
                       for term, how in entries.items()})
        monkeypatch.setattr(fm, "attains_table", lambda: table)
        fm._table_terms.cache_clear()
        facts = {**base.facts, **{f"exact_term_{i}": "True" for i in terms or ()}}
        return fm.claim_category(replace(base, exact_terms=terms, facts=facts), "Linear", read, total=NO_TOTAL)

    assert not fm.conditions(base)
    yield bridge
    fm._table_terms.cache_clear()


@pytest.mark.parametrize("how", ["exact", "lower", "conditional"])
def test_an_upper_claim_keeps_its_bridge_only_when_its_declared_exact_terms_cover_every_attained_read(probe, how):
    """`Claim.exact_terms` against the attainment tables (`_sides_proved`): an exact, lower or conditional entry reads
    its term attained, so the claim is credited only when every such term is declared exact; undeclared (None), it
    keeps the per-claim rule (one-sided)."""
    assert probe({0: "upper_only", 1: how}, (1,)) == "rule"
    assert probe({0: "upper_only", 1: how}, (0, 1)) == "rule"
    assert probe({0: "upper_only", 1: how}, ()) == fm.ONE_SIDED
    assert probe({0: "upper_only", 1: how}, None) == fm.ONE_SIDED
    assert probe({0: how, 1: "exact"}, (1,)) == fm.ONE_SIDED
    assert probe({}, (1,)) == fm.ONE_SIDED           # no table lists a term: nothing read per term
    assert probe({0: "upper_only", 1: "upper_only"}, ()) == "rule"
    assert probe({0: "upper_only", 1: "upper_only"}, None) == fm.ONE_SIDED


def test_per_term_credit_is_opt_in():
    """The UPPER claims whose every ATTAINS entry reads upper_only, read as exact and not conditional: one-sided while
    they declare no `exact_terms`, credited by the tables once they declare ``()``."""
    from dataclasses import replace
    from tensor_engine.claims.attainment import attains_table
    listed, attained = set(), set()
    for key, (how, _) in attains_table().items():
        (attained if how != "upper_only" else listed).add(key[2])
    candidates = sorted(name for name in listed - attained if (c := fm.CLAIMS.get(name)) is not None
                        and c.bounds is Bounds.UPPER and c.exact_terms is None
                        and fm.TERMS_BOUNDS.get(c.terms_kind) is not c.bounds and not fm.conditions(c))
    assert "act_softplus_backward" in candidates
    for name in candidates:
        claim = fm.CLAIMS[name]
        assert fm._demoted(claim, "rule", NO_TOTAL) == fm.ONE_SIDED == fm.credit.BRIDGES[name], name
        assert fm._sides_proved(replace(claim, exact_terms=())), name


def test_a_declared_exact_term_must_conclude_exactly(tmp_path, monkeypatch):
    """The map's check of an `exact_terms` fact against Lean's statement (`check_sides`, which `report` runs): it must
    conclude an equation or equivalence, and a dump without it is stale."""
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_LOOKUP_ROWS
    claim = replace(LINEAR_LOOKUP_ROWS, exact_terms=(1,), facts={"exact_term_1": "True"})
    root = f"TensorEngine.{claim.name}_exact_term_1_holds"
    monkeypatch.setattr(fm, "CLAIMS", {claim.name: claim})
    dump = tmp_path / "deps.txt"
    dump.write_text(f"requested-root {root}\nhypothesis {root} input c = 1\nconclusion {root} Eq\n", encoding="utf-8")
    fm.check_sides(dump)
    dump.write_text(f"requested-root {root}\nconclusion {root} LE.le\n", encoding="utf-8")
    with pytest.raises(SystemExit, match=claim.name):
        fm.check_sides(dump)
    with pytest.raises(SystemExit, match="exact_terms facts"):
        fm.report(dump)
    dump.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="stale dump"):
        fm.check_sides(dump)


@pytest.mark.parametrize("change,message", [
    ({"bounds": None}, "needs bounds=UPPER"), ({"exact_terms": (0, 0)}, "repeats a term"),
    ({"exact_terms": (2,), "facts": {"exact_term_2": "True"}}, "are no terms"), ({"facts": {}}, "have no fact")])
def test_a_declaration_of_exact_terms_is_validated(change, message):
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_LOOKUP_ROWS
    declared = {"exact_terms": (0,), "facts": {"exact_term_0": "True"}}
    replace(LINEAR_LOOKUP_ROWS, **declared)
    with pytest.raises(ValueError, match=message):
        replace(LINEAR_LOOKUP_ROWS, **{**declared, **change})


def test_use_credit_prefers_engine_roots_then_applied_lemmas_then_demoted_roots():
    """A theorem a demoted root uses still takes the rule credit of the area lemma its proof applies; a claim mixing
    an engine-credited and a demoted-only theorem takes the worse (serves demoted); a TP claim keeps TP."""
    from tensor_engine.claims import SUM_OF_MEAN_PLUS_NOISE as claim
    identity, scaling = (f"TensorEngine.{t}" for t in claim.theorems())
    lemma = "TensorEngine.Sums.lemma"

    def bridge(groups, applies=None, category="research"):
        uses = fm.Uses({identity: ("P", 1, groups[0]), scaling: ("P", 2, groups[1]), lemma: ("P", 3, ["rule"])},
                       applies or {}, {"P": "Sums"})
        return fm.use_category(claim, "Sums", category, uses)

    assert bridge((["undeclared"], ["rule"]), {identity: {lemma}}) == "rule"
    assert bridge((["undeclared"], ["rule"])) == fm.SERVES_DEMOTED
    assert bridge((["rule"], ["rule"])) == "rule"
    assert bridge((["undeclared"], ["conditional"])) == fm.SERVES_DEMOTED
    assert bridge((["undeclared"], ["research"])) is None
    assert bridge((["undeclared"], ["undeclared"]), category="TP") is None


@pytest.mark.parametrize("bounds", [None, Bounds.EXACT, Bounds.UPPER])
def test_a_claim_lean_finds_one_sided_must_declare_it(tmp_path, monkeypatch, bounds):
    """The map's cross-check of `Claim.bounds` against Lean's `one-sided-root` verdict."""
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_INIT_FORWARD, RULE_MODEL_GRAPH_SOUND
    claim = replace(LINEAR_INIT_FORWARD, bounds=bounds)
    monkeypatch.setattr(fm, "CLAIMS", {c.name: c for c in (claim, RULE_MODEL_GRAPH_SOUND)})
    dump = tmp_path / "deps.txt"
    dump.write_text("".join(f"one-sided-root TensorEngine.{c.theorems()[0]}\n"
                            for c in (LINEAR_INIT_FORWARD, RULE_MODEL_GRAPH_SOUND)), encoding="utf-8")
    assert fm.sidedness_mismatches(fm.read_one_sided_roots(dump)) == ([] if bounds is Bounds.UPPER else [claim.name])


@pytest.mark.parametrize("python_name,area,premise,bounds", [
    ("CONTRACT_INIT_FORWARD", "Attention", "contraction forward product law", Bounds.EXACT),
    ("CONTRACT_INIT_FORWARD", "Attention", "contraction forward moments", Bounds.EXACT),
    ("GAIN_FORWARD", "Elementwise", "multiplier scale bounds", Bounds.EXACT),
    ("GAIN_BACKWARD", "Elementwise", "multiplier scale bounds", Bounds.EXACT),
    ("LINEAR_INIT_COHERENT", "Linear", "own-row readout", Bounds.EXACT),
    ("ADAM_STEP_BOUND", "Calculus", "attained step magnitude", Bounds.EXACT),
    ("WEIGHTED_SUM_COHERENT", "StreamMix", "coherent averages", Bounds.UPPER),
])
def test_attainment_premises_block_exact_engine_credit(python_name, area, premise, bounds):
    from tensor_engine import claims
    claim = getattr(claims, python_name)
    assert claim.bounds is bounds
    assert premise in fm.conditions(claim)
    assert premise in fm.ASSUMPTION_DISPOSITIONS
    assert claim.name in fm.stated_sites()[0][premise]["consequence"]
    readers = claim_readers.readers()[claim.name]
    assert fm.claim_category(claim, area, readers, total=NO_TOTAL) == fm.CONDITIONAL
    model_roots = {f"TensorEngine.{t}" for t in claim.theorems()}
    uses = fm.Uses({t: ("P", 1, ["rule"]) for t in model_roots}, {}, {"P": area})
    assert fm.claim_bridge(claim, area, (), model_roots, uses, total=NO_TOTAL)[0] == fm.CONDITIONAL
    assert fm.claim_bridge(claim, area, (), set(), uses, total=NO_TOTAL) == (fm.CONDITIONAL, True)
    assert all(fm.demoted_roots(NO_TOTAL)[t] == fm.CONDITIONAL for t in model_roots)


@pytest.mark.parametrize("premise", ["random forward independence", "vanishing Z-dot"])
def test_per_use_premises_take_the_per_use_bridge(premise):
    """A claim whose only conditions are its per-use premises takes the per-use bridge (credited per derivation,
    `verification.credited`); another condition keeps it conditional, a one-sided or undeclared one stays so."""
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_INIT_FORWARD as claim
    assert premise in fm.conditions(claim) and premise in {s.name for s in claim.per_use}
    assert claim.name in fm.stated_sites()[0][premise]["consequence"]
    assert fm.claim_category(claim, "Linear", claim_readers.readers()[claim.name], total=NO_TOTAL) == fm.PER_USE
    model_roots = {f"TensorEngine.{t}" for t in claim.theorems()}
    uses = fm.Uses({t: ("P", 1, ["rule"]) for t in model_roots}, {}, {"P": "Linear"})
    assert fm.claim_bridge(claim, "Linear", (), model_roots, uses, total=NO_TOTAL)[0] == fm.PER_USE
    assert fm._demoted(replace(claim, conditional_on=("another hypothesis",)), "rule", NO_TOTAL) == fm.CONDITIONAL
    assert fm._demoted(replace(claim, bounds=Bounds.UPPER), "rule", NO_TOTAL) == fm.ONE_SIDED
    assert fm._demoted(replace(claim, bounds=None), "rule", NO_TOTAL) == fm.UNDECLARED


def test_a_special_case_equality_does_not_make_a_coherent_bound_exact():
    from dataclasses import replace
    from tensor_engine.claims import WEIGHTED_SUM_COHERENT
    # Even without its attainment premise, the unconditional statement is only an upper bound.
    bound = replace(WEIGHTED_SUM_COHERENT, name="unconditional_coherent_bound")
    assert fm.claim_category(bound, "StreamMix", ("primitives.mix.forward",), total=NO_TOTAL) == fm.ONE_SIDED


def test_undeclared_bounds_take_no_engine_bridge_unless_lean_finds_the_claim_total(monkeypatch):
    from dataclasses import replace
    from tensor_engine.claims import LINEAR_INIT_FORWARD
    claim = replace(LINEAR_INIT_FORWARD, bounds=None, per_use=())      # its premises stated, not per use
    assert claim.bounds is None and not claim.one_sided
    for bridge in fm.ENGINE:
        assert fm._demoted(claim, bridge, NO_TOTAL) == fm.UNDECLARED
    for readers in (("rules.forward",), ("torch_optim.step",)):
        assert fm.claim_category(claim, "Linear", readers, total=NO_TOTAL) == fm.UNDECLARED
    model_roots = {f"TensorEngine.{t}" for t in claim.theorems()}
    uses = fm.Uses({t: ("P", 1, ["rule"]) for t in model_roots}, {}, {"P": "Linear"})
    assert fm.claim_bridge(claim, "Linear", (), model_roots, total=NO_TOTAL) == (fm.UNDECLARED, False)
    assert fm.claim_bridge(claim, "Linear", (), set(), uses, total=NO_TOTAL) == (fm.UNDECLARED, True)
    assert fm.UNDECLARED in fm.ORDER and fm.UNDECLARED not in fm.ENGINE
    # total: read as exact, so it takes the bridge, unless it is conditional as a declared-exact claim would be
    total = frozenset({claim.name})
    assert fm.conditions(claim) and fm._demoted(claim, "rule", total) == fm.CONDITIONAL
    monkeypatch.setattr(fm, "CLAIMS", {claim.name: claim})
    assert fm.demoted_roots(NO_TOTAL) == dict.fromkeys(model_roots, fm.UNDECLARED)
    assert fm.demoted_roots(total) == dict.fromkeys(model_roots, fm.CONDITIONAL)
    monkeypatch.setattr(fm, "conditions", lambda claim: ())
    for bridge in fm.ENGINE:
        assert fm._demoted(claim, bridge, total) == bridge
    assert fm.claim_category(claim, "Linear", ("rules.forward",), total=total) == "rule"
    assert fm.claim_bridge(claim, "Linear", (), model_roots, total=total) == (fm.MODEL_BRIDGE, False)
    assert fm.claim_bridge(claim, "Linear", (), set(), uses, total=total) == ("rule", True)
    assert fm.demoted_roots(total) == {}
    assert fm._demoted(replace(claim, bounds=Bounds.UPPER), "rule", total) == fm.ONE_SIDED


_STATEMENTS = {     # theorem -> its `hypothesis` (kind, text) and `conclusion` (head) lines
    "plain": ([], ["Eq", "Iff", "HasDerivAt"]),
    "scaled_scaling_holds": ([("base", "0 < N")], ["Eq"]),
    "identity_identity_holds": ([("base", "0 < N")], ["Eq"]),
    "restricted_scaling_holds": ([("base", "0 < N"), ("input", "ξ ≤ 0")], ["Eq"]),
    "bundled": ([("bundle", "Setup")], ["Eq"]),
    "bounded": ([], ["Eq", "LE.le"]),
    "opaque": ([], ["-"]),
    "empty": ([], []),
}


def _statement_claim(name, *theorems, bounds=None):
    from types import SimpleNamespace
    return SimpleNamespace(name=name, bounds=bounds, theorems=lambda: list(theorems),
                           scaling_theorem=f"{name}_scaling_holds")


def _total_as(name, shape, role):
    """Whether a theorem of this shape, as the claim's ``role`` theorem (`identity` or `scaling`), shows it total."""
    claim = _statement_claim(name, f"{name}_{role}_holds")
    return fm.not_total(claim, {f"TensorEngine.{name}_{role}_holds": shape}) is None


def test_a_claim_is_total_when_no_theorem_restricts_an_input_and_each_concludes_exactly(tmp_path, monkeypatch):
    dump = tmp_path / "deps.txt"
    dump.write_text("".join(
        f"requested-root TensorEngine.{name}\n" + "".join(f"hypothesis TensorEngine.{name} {kind} {text}\n"
                                                         for kind, text in hypotheses)
        + "".join(f"conclusion TensorEngine.{name} {head}\n" for head in conclusions)
        for name, (hypotheses, conclusions) in _STATEMENTS.items()), encoding="utf-8")
    statements = fm.read_statements(dump)
    assert statements == {f"TensorEngine.{name}": shape for name, shape in _STATEMENTS.items()}
    assert fm.read_deps(dump) == []
    hidden = "a conclusion that is no equation, equivalence or derivative"
    expected = {      # claim name -> (its theorems, why it is not total or None)
        "p": (("plain",), None),
        "scaled": (("plain", "scaled_scaling_holds"), None),        # a lower bound on the scale's base is no input
        "identity": (("plain", "identity_identity_holds"), (fm.HYPOTHESIS_TEXT["base"], "0 < N")),   # no scale there
        "restricted": (("plain", "restricted_scaling_holds"), (fm.HYPOTHESIS_TEXT["input"], "ξ ≤ 0")),
        "bundled": (("bundled",), (fm.HYPOTHESIS_TEXT["bundle"], "Setup")),
        "bounded": (("plain", "bounded"), (hidden, "LE.le")),
        "opaque": (("opaque",), (hidden, "-")),
    }
    claims = {name: _statement_claim(name, *theorems) for name, (theorems, _) in expected.items()}
    for name, (_, reason) in expected.items():
        assert fm.not_total(claims[name], statements) == reason, name
    for stale in ("empty", "absent"):                               # a root with no conclusion line, or not in the dump
        with pytest.raises(ValueError, match="stale dump"):
            fm.not_total(_statement_claim(stale, stale), statements)
    declared = _statement_claim("declared", "plain", bounds=Bounds.UPPER)      # a declaration is never overridden
    monkeypatch.setattr(fm, "CLAIMS", claims | {"declared": declared})
    assert fm.total_claims(statements) == {"p", "scaled"}


def test_a_claim_resting_on_a_stated_is_conditional():
    """`stated_conditions` from the `Stated` calls: no evidence discharges; claims it ``references`` (not checked to
    cover the use), ``irreducible`` or a ``check`` leave the claims they name (and a regime) conditional."""
    import ast
    from dataclasses import replace
    from types import SimpleNamespace
    from tensor_engine.assumptions import Stated
    from tensor_engine.claims import FORCED_RESPONSE_NEAR_IDENTITY, LINEAR_BACKWARD_RANDOM, WEIGHT_DECAY_EQUILIBRIUM
    visitor = fm._StatedCalls("m", {})
    visitor.visit(ast.parse('''
A = Stated("referenced", "s", consequence=("c_referenced",), references=("p",))
B = Stated("irreducible", "s", consequence=("c_irreducible",), irreducible=supplied(source, x))
D = Stated("checked", "s", consequence=("c_checked",), check="validate.x")
'''))
    fakes = [SimpleNamespace(name=n, regime=None, identity_under=None)
             for n in ("c_referenced", "c_irreducible", "c_checked")]
    fakes += [SimpleNamespace(name="r_open", regime=Stated("open regime", "s"), identity_under=None),
              SimpleNamespace(name="r_referenced", regime=Stated("referenced regime", "s", references=("p",)),
                              identity_under=None)]
    assert fm._stated_conditions(fm._sites(visitor.calls), fakes) == {
        "c_referenced": ("referenced",), "c_irreducible": ("irreducible",), "c_checked": ("checked",),
        "r_open": ("open regime",), "r_referenced": ("referenced regime",)}
    # in the engine: named by a Stated's consequence (decay equilibrium, grown-map near identity); by a regime
    for claim in (WEIGHT_DECAY_EQUILIBRIUM, FORCED_RESPONSE_NEAR_IDENTITY, LINEAR_BACKWARD_RANDOM):
        assert fm.conditions(claim), claim.name
        assert fm._demoted(replace(claim, bounds=Bounds.EXACT), "rule", NO_TOTAL) == fm.CONDITIONAL, claim.name


def test_only_generated_modules_take_the_certificate_category():
    deps = [("Gen", 1, 2, ["certificate"]), ("Hand", 1, 2, ["certificate", "research"]), ("Only", 1, 1, ["certificate"])]
    lines = fm.line_categories(deps, generated=lambda module: module == "Gen")
    assert (lines["Gen"][1], lines["Hand"][1], lines["Only"][1]) == ("certificate", "research", "unreached")


def test_a_line_counts_for_the_best_bridge_that_uses_it():
    deps = [("M", 1, 3, ["research", "rule"]), ("M", 3, 4, ["TP"]),
            ("M", 5, 6, ["research", "certificate"]), ("M", 10, 10, [])]
    lines = fm.line_categories(deps, generated=lambda module: True)["M"]
    assert [lines[i] for i in (1, 2, 3, 4, 5, 6, 10)] == [
        "rule", "rule", "rule", "TP", "certificate", "certificate", "unreached"]


def test_every_lean_file_has_an_area():
    areas = fm.file_areas()
    assert [m for m, a in areas.items() if a == "-" and m.startswith("TensorEngine.Proofs.")] == []
    # a non-default library's proof root (`Claim.library`) attributes what it imports to its area
    assert areas["TensorEngine.Proofs.LearningRateTransfer.Instance.TwoStep.Check.Final"] == "LrTransfer"
    assert areas["TensorEngine.Axioms.LrTransferTwoStepCert"] == "LrTransfer"
    # FilterKernels (P47) imports Proofs.Schedules, so the schedule proofs are shared between the two areas
    assert areas["TensorEngine.Proofs.SchedulesNoise"] == "shared: FilterKernels, Schedules"
    assert areas["TensorEngine.Rules.Model"] == "RuleModel" and areas["TensorEngine.Ops.Norm"] == "Ops"


def test_a_claim_whose_theorem_statement_is_about_the_rule_model_is_rule_model_bridged():
    from dataclasses import replace
    from tensor_engine.claims import SDE_GRADIENT_NOISE
    claim = replace(SDE_GRADIENT_NOISE, bounds=Bounds.EXACT)
    assert fm.claim_bridge(claim, "Schedules", set(), set(), total=NO_TOTAL) == ("cited", False)
    about_model = {f"TensorEngine.{t}" for t in claim.theorems()[:1]}
    assert fm.claim_bridge(claim, "Schedules", set(), about_model, total=NO_TOTAL) == ("rule model", False)
    # evidence never downgrades a better bridge
    from tensor_engine.claims import LINEAR_INIT_FORWARD
    readers = claim_readers.readers()[LINEAR_INIT_FORWARD.name]
    exact = replace(LINEAR_INIT_FORWARD, name="unconditional_linear", per_use=())
    all_roots = {f"TensorEngine.{t}" for t in exact.theorems()}
    assert fm.claim_bridge(exact, "Linear", readers, all_roots, total=NO_TOTAL) == ("rule", False)


def test_a_claim_is_credited_via_use_only_when_better_roots_use_all_its_proof():
    from types import SimpleNamespace
    claim = SimpleNamespace(name="fake", used_by="nothing", theorems=lambda: ["A.t", "A.s"],   # research
                            conditional_on=(), witness=None, bounds=Bounds.EXACT, one_sided=False, per_use=())
    areas = {"P": "A", "Q": "A", "C": "Common"}

    def credit(theorems, applies=None):
        located = {f"TensorEngine.{n}": (module, 1, groups) for n, (module, groups) in theorems.items()}
        uses = fm.Uses(located, {f"TensorEngine.{n}": {f"TensorEngine.{c}" for c in cs}
                                 for n, cs in (applies or {}).items()}, areas)
        return fm.claim_bridge(claim, "A", set(), set(), uses, total=NO_TOTAL)
    base = {"A.t": ("P", []), "A.s": ("P", [])}
    assert credit(base) == ("research", False)                                           # nothing uses it
    assert credit(base | {"A.t": ("P", ["rule"])}) == ("research", False)               # one theorem only
    assert credit({"A.t": ("P", ["rule"]), "A.s": ("Q", ["rule model", "TP"])}) == ("rule model", True)
    lemmas = base | {"L": ("P", ["rule", "research"]), "W": ("Q", ["research"]), "M": ("Q", ["rule model"])}
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"], "W": ["M"]}) == ("rule model", True)   # through a wrapper
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"], "W": ["M", "A.t"]}) == ("rule model", True)
    assert credit(lemmas, {"A.t": ["L"], "A.s": ["W"]}) == ("research", False)          # W's proof used by nothing
    assert credit(lemmas, {"A.t": ["L", "W"], "A.s": ["L"]}) == ("research", False)     # every applied theorem
    other = base | {"L": ("P", ["rule"]), "S": ("C", ["rule"]), "T": ("P", ["TP"]), "G": ("P", ["certificate"])}
    assert credit(other, {"A.t": ["L"], "A.s": ["L", "S"]}) == ("rule", True)           # shared infrastructure:
    assert credit(other, {"A.t": ["L"], "A.s": ["S"]}) == ("research", False)           # neither credit nor debt
    assert credit(other, {"A.t": ["L"], "A.s": ["T"]}) == ("research", False)           # not an engine bridge
    assert credit(other, {"A.t": ["L"], "A.s": ["G"]}) == ("research", False)           # certificate: generated only
    assert credit(other | {"A.s": ("P", ["rule"])}, {"A.s": ["T"]}) == ("research", False)   # A.t unused
    assert credit(other | {"A.t": ("P", ["executor"]), "A.s": ("P", ["rule"])}) == ("executor", True)


def test_the_dump_is_read_by_line_kind(tmp_path):
    dump = tmp_path / "deps.txt"
    dump.write_text("TensorEngine.Rules.Model 1 5 rule_model\nmodel-root TensorEngine.Proofs.A.t\n"
                    "requested-root TensorEngine.Proofs.A.t\n"
                    "theorem TensorEngine.Proofs.A.t TensorEngine.Proofs.A 7\n"
                    "theorem TensorEngine.Proofs.A.l TensorEngine.Proofs.B 3 rule rule_model\n"
                    "apply TensorEngine.Proofs.A.t TensorEngine.Proofs.A.l\n"
                    "hypothesis TensorEngine.Proofs.A.t input ∀ (j : Fin n), 0 ≤ x j\n"
                    "conclusion TensorEngine.Proofs.A.t Eq\n", encoding="utf-8")
    assert fm.read_statements(dump) == {"TensorEngine.Proofs.A.t": ([("input", "∀ (j : Fin n), 0 ≤ x j")], ["Eq"])}
    assert fm.read_model_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_requested_roots(dump) == {"TensorEngine.Proofs.A.t"}
    assert fm.read_uses(dump, {"M": "A"}) == fm.Uses(
        {"TensorEngine.Proofs.A.t": ("TensorEngine.Proofs.A", 7, []),
         "TensorEngine.Proofs.A.l": ("TensorEngine.Proofs.B", 3, ["rule", "rule model"])},
        {"TensorEngine.Proofs.A.t": {"TensorEngine.Proofs.A.l"}}, {"M": "A"})
    assert fm.read_deps(dump) == [("TensorEngine.Rules.Model", 1, 5, ["rule model"])]


def test_every_intentionally_unconnected_flag_has_a_reason():
    """Every rule gap and every `Stated` has its audited disposition, and the generator publishes each."""
    published = "\n".join(fm.flags(lambda area, claim: "research" if area in fm.RESEARCH_AREA_REASONS else "rule"))
    gaps = fm.rule_gaps()
    assert set(gaps) == set(fm.INTENTIONAL_RULE_GAPS)
    for key, label in gaps.items():
        assert f"- {label} — {fm.INTENTIONAL_RULE_GAPS[key]}" in published
    for area in fm.RESEARCH_AREA_REASONS:
        assert f"- **{area}** (" in published and fm.RESEARCH_AREA_REASONS[area] in published
    sites, _ = fm.stated_sites()
    assert _flagged_assumption_names() <= set(sites)
    assert set(fm.ASSUMPTION_DISPOSITIONS) == set(sites)
    assert fm.OUTSIDE_THE_DERIVATION <= set(sites)
    for name in sites:
        assert f"- {name} — {fm.ASSUMPTION_DISPOSITIONS[name]}" in published


def test_feature_reduction_init_mean_has_an_audited_generated_flag():
    """The coherent init reading's assumption is published in group (a): its audited disposition, the rule claim proving
    its consequence (with its bridge: undeclared, no declared bounds) and the constant that states it."""
    from tensor_engine.primitives.feature_reduce import ALIGNED_CHANGES, INIT_MEAN_READING

    flags = "\n".join(fm.flags(lambda *_: fm.UNDECLARED))     # the Sums area's bridge, as the map reads it
    published = flags.split("*(a) Explicit assumption, its consequence proved")[1]
    group_a = published.split("*(b) Explicit assumption, only a special case proved*")[0]
    (line,) = [line for line in group_a.splitlines() if line.startswith(f"- {ALIGNED_CHANGES.name} — ")]
    assert line == (f"- {ALIGNED_CHANGES.name} — {fm.ASSUMPTION_DISPOSITIONS[ALIGNED_CHANGES.name]}; consequence "
                    "proved: `Sums.equicorrelated_sum` (undeclared). At `primitives.feature_reduce.ALIGNED_CHANGES`, "
                    "`primitives.feature_reduce.FeatureReduce.assumes`")
    (line,) = [line for line in group_a.splitlines() if line.startswith(f"- {INIT_MEAN_READING.name} — ")]
    assert line == (f"- {INIT_MEAN_READING.name} — {fm.ASSUMPTION_DISPOSITIONS[INIT_MEAN_READING.name]}; consequence "
                    "proved: `Sums.equicorrelated_sum` (undeclared). At `primitives.feature_reduce.INIT_MEAN_READING`")


def test_demoted_areas_report_the_missing_certification_without_name_exceptions():
    for category in (fm.UNDECLARED, fm.CONDITIONAL, fm.ONE_SIDED):
        reason = fm.uncredited_area_reason("example", [category, "research"])
        assert f"{category}: {fm.BRIDGE_TEXT[category]}" in reason
    with pytest.raises(ValueError, match="no audited reason"):
        fm.uncredited_area_reason("example", ["research"])


def test_published_retraction_disposition_includes_raw_spheres():
    name = "grown update operator: retraction"
    reason = fm.ASSUMPTION_DISPOSITIONS[name]
    assert "raw spheres lack a certified invariant radius" in reason
    assert "raw Stiefel iterates can lose equal singular values under post-step coordinate scaling" in reason
    generated = next(line for line in fm.flags(lambda *_: "rule") if line.startswith(f"- {name} — "))
    assert generated.startswith(f"- {name} — {reason}. At ")


def test_only_the_serialised_assumption_loader_builds_a_computed_name():
    _, computed = fm.stated_sites()
    assert set(computed) == {"rules_data._load_stated"}


def test_exchange_execution_arithmetic_has_its_published_disposition():
    """Publishing the real-arithmetic certificate must also publish its numerical limitation."""
    from tensor_engine.assumptions import EXCHANGE_EXECUTION_ARITHMETIC

    name = EXCHANGE_EXECUTION_ARITHMETIC.name
    published = "\n".join(fm.flags(lambda *_: "rule")).split("### Flags: proved, nothing relies on it", 1)[0]
    row = next(line for line in published.splitlines() if line.startswith(f"- {name} — "))
    assert row.startswith(f"- {name} — {fm.ASSUMPTION_DISPOSITIONS[name]}. At ")


def test_the_static_scan_reads_inline_conditional_constant_and_prefixed_names():
    import ast
    source = '''
PREFIX = "mean at "
TOP = Stated("top", "s", consequence=("c1",))
ANNOTATED: Stated = Stated("annotated", "s")
REFERENCED = Stated("referenced", "s", consequence=("c3",), references=("c4",))
class P:
    assumes = (Stated("held", "s", special_cases=("c2",)),)
    def rule(self, op, flag):
        a = Stated("inline", "s")
        b = Stated("x" if flag else "y", "s")
        c = Stated(f"{PREFIX}{op.name}", "s")
        d = Stated(f"{op.name} at", "s")
        e = Stated(PREFIX, "s")
        return Stated(op.name, "s")
'''
    visitor = fm._StatedCalls("m", {"PREFIX": "mean at "})
    visitor.visit(ast.parse(source))
    assert visitor.calls == [(["top"], "m.TOP", ("c1",), ()), (["annotated"], "m.ANNOTATED", (), ()),
                             (["referenced"], "m.REFERENCED", ("c3",), ()),
                             (["held"], "m.P.assumes", (), ("c2",)),
                             (["inline"], "m.P.rule", (), ()), (["x", "y"], "m.P.rule", (), ()),
                             (["mean at " + fm.PREFIX_MARK], "m.P.rule", (), ()),
                             (["mean at "], "m.P.rule", (), ())]
    assert visitor.computed == ["m.P.rule", "m.P.rule"]


def test_stated_links_name_claims():
    from tensor_engine.claims import CLAIMS
    sites, _ = fm.stated_sites()
    linked = {n for info in sites.values() for n in info["consequence"] + info["special_cases"]}
    assert linked and linked <= set(CLAIMS), linked - set(CLAIMS)


def test_every_symbol_a_disposition_names_exists():
    import re
    named = {s for text in fm.ASSUMPTION_DISPOSITIONS.values() for s in re.findall(r"`([^`]+)`", text)}
    assert named and [s for s in named if not claim_readers.resolves(s)] == []


_NAME = "TensorEngine.Rules.{}".format
_FIXTURES = "TensorEngine.Proofs.RuleCheck.ClassifierFixtures"
_ABOUT_MODEL = {"backward_linear_sound", "classifier_effectiveCount_via_predicate", "classifier_pure_model_function"}
_NOT_ABOUT_MODEL = {"classifier_ruleM_data_only", "classifier_claim_data_only", "classifier_claim_constant_only",
                    "run_bind_ok'", "classifier_exponent_literal_only", "classifier_exponent_algebra_only",
                    "classifier_value_type_only", "classifier_literal_table"}
_USED, _USER, _READER = (_NAME(n) for n in ("classifier_literal_table", "classifier_applies_literal_table",
                                            "classifier_reads_bundle"))
_CREDIT_ROOTS = (("research", "classifier_holds_used"), ("research", "classifier_holds_unused"),
                 ("rule_model", "classifier_uses_step"), ("rule_model", "classifier_uses_lemma"))
_DEMOTED, _KEPT = _NAME("classifier_pure_model_function"), _NAME("classifier_effectiveCount_via_predicate")  # exact
_SHAPES = {      # fixture theorem -> (its hypotheses' kinds, its conclusions' heads)
    "shape_total": ([], ["Eq"]),
    "shape_base_bound": (["base"], ["Eq"]),                      # 0 < N, N only the base of real powers
    "shape_exponent_bound": (["base", "input"], ["Eq"]),         # ξ ≤ 0 restricts an exponent
    "shape_base_upper_bound": (["input"], ["Eq"]),               # N ≤ 1: no large width satisfies it
    "shape_base_elsewhere": (["input"], ["Eq"]),                 # N is also a factor, so 0 < N restricts an input
    "shape_guarded_holds": (["input", "input"], ["Eq", "Eq"]),   # through the definition: x is the scale, not N
    "shape_index": ([], ["Eq"]),                                 # i : Fin n, used: a statement per index
    "shape_index_function": ([], ["Eq"]),                        # a function out of Fin n does not
    "shape_bundle": (["bundle"], ["Eq"]),                        # a project structure with a proof field
    "shape_nested": (["bundle"], ["Eq"]),                        # a structure holding one that has a proof field
    "shape_bundle_proved": ([], ["Eq"]),                         # the same structure, its field proved
    "shape_subtype": (["bundle"], ["Eq"]),
    "shape_nnreal": (["bundle"], ["Eq"]),                        # ℝ≥0 unfolds to a Subtype: x ≥ 0
    "shape_interval": (["bundle"], ["Eq"]),                      # ↥(Set.Ioi 0): N > 0
    "shape_invertible": (["bundle"], ["Eq"]),                    # [Invertible x]: x ≠ 0
    "shape_fintype": ([], ["Eq"]),                               # a class on a type is a domain
    "shape_base_in_domain": (["input"], ["Eq", "Eq"]),           # N also sizes a binder's domain
    "shape_restricted_equation": ([], ["Eq@restricted"]),        # equal only on x > 0
    "shape_propositional_equation": ([], ["Eq@restricted"]),     # an equation of propositions hides 1 ≤ N
    "shape_inequality": ([], ["LE.le"]),
    "shape_equivalence": ([], ["Iff"]),
    "shape_existence": ([], ["Exists"]),                         # an existence pins nothing
    "shape_list_real": ([], ["Eq"]),                             # library containers of proof-free types are domains
    "shape_matrix": ([], ["Eq"]),
    "shape_units": (["bundle"], ["Eq"]),                         # ℝˣ: u ≠ 0
    "shape_invertible_explicit": (["bundle"], ["Eq"]),           # an explicit Invertible binder, not an instance
    "shape_invertible_sum": (["bundle"], ["Eq"]),                # on a compound term
    "shape_nnreal_list": (["bundle"], ["Eq"]),                   # a container of ℝ≥0
    "shape_nnreal_matrix": (["bundle"], ["Eq"]),
    "shape_hidden_equivalence": ([], ["Iff@restricted"]),        # an equivalence of propositions hides 1 ≤ N
    "shape_base_not_first": (["input"], ["Eq"]),                 # 0 < x on a variable that is not the scale
    "shape_base_in_conjunct": (["input"], ["Eq", "Eq"]),         # nor the first binder of a later conjunct
    "shape_hidden_inequality": ([], ["Iff@restricted"]),         # an equivalence's side concluding an inequality
    "shape_hidden_existence": ([], ["Iff@restricted"]),          # or an existence
    "shape_hidden_units": ([], ["Iff@restricted"]),              # or restricting a binder
    "shape_predicate_equation": ([], ["Eq@restricted"]),         # an equation of predicates
    "shape_set_equation": ([], ["Eq@restricted"]),               # of sets
    "shape_subtype_class": (["bundle"], ["Eq"]),                 # a class on a term holding a Subtype
    "shape_parent_class": (["bundle"], ["Eq"]),                  # or extending a class with a proof
    "shape_type_variable_binder": ([], ["Eq"]),                  # i : ι, used
    "shape_unused_index": (["bundle"], ["Eq"]),                  # i : Fin n, unused: only assumes 0 < n
    "shape_nullary_class": (["bundle"], ["Eq"]),                 # a project class holding a proof, no argument
    "shape_class_on_type": (["bundle"], ["Eq"]),                 # a project class on a type holding one
    "shape_index_conjunct": (["bundle"], ["Eq", "Eq"]),          # i used in one conjunct only
    "shape_hidden_index": ([], ["Iff@restricted"]),              # an unused index inside an equivalence's side
    "shape_units_function_equation": ([], ["Eq@restricted"]),    # a function out of ℝˣ
    "shape_alias_equation": ([], ["Eq@restricted"]),             # predicates behind a type alias
    "shape_unused_element": (["bundle"], ["Eq"]),                # an unused element: only assumes ι nonempty
}
_NEGATIVE_CONTROLS = (      # each was classified total by an earlier version of the classifier
    "shape_unused_index", "shape_unused_element", "shape_units", "shape_invertible_explicit",
    "shape_invertible_sum", "shape_nnreal_list", "shape_nnreal_matrix", "shape_hidden_equivalence", "shape_base_not_first", "shape_base_in_conjunct",
    "shape_hidden_inequality", "shape_hidden_existence", "shape_hidden_units", "shape_predicate_equation",
    "shape_set_equation", "shape_subtype_class", "shape_parent_class", "shape_nullary_class", "shape_class_on_type",
    "shape_index_conjunct", "shape_hidden_index", "shape_units_function_equation", "shape_alias_equation")
_SIDED = {_NAME("upper_count"): True, _NAME("lower_count"): True,
          _NAME("backward_linear_sound"): True,                                  # ∃ m, ... ∧ Upper
          _NAME("classifier_literal_table"): False, _KEPT: False}


@pytest.fixture(scope="module")
def fixture_dump(tmp_path_factory):
    """One `lean_decl_deps.lean` run over the classifier fixtures (loading the environment dominates its cost)."""
    import os
    import subprocess
    tmp = tmp_path_factory.mktemp("fixture_dump")
    roots, areas, dump, demote = tmp / "roots.txt", tmp / "areas.txt", tmp / "deps.txt", tmp / "demote.txt"
    probes = {_NAME(n) for n in _ABOUT_MODEL | _NOT_ABOUT_MODEL | set(_SHAPES)} | set(_SIDED)
    roots.write_text("".join(f"probe {n} {'Fixtures' if n == _USED else '-'}\n" for n in sorted(probes))
                     + f"user {_USER} Fixtures\nuser {_READER} Fixtures\n"
                     + "".join(f"{group} {_NAME(n)} Fixtures\n" for group, n in _CREDIT_ROOTS), encoding="utf-8")
    areas.write_text(f"{_FIXTURES} Fixtures\n", encoding="utf-8")
    demote.write_text(f"{_DEMOTED} {fm.CONDITIONAL}\n", encoding="utf-8")
    build = lake("build", "TensorEngine")
    assert build.returncode == 0, failure(build)
    subprocess.run(["lake", "env", "lean", str(fm.ROOT / "tools/lean_decl_deps.lean")], cwd=fm.FORMAL, check=True,
                   capture_output=True, text=True, env=os.environ | {
                       "TE_ROOTS": str(roots), "TE_OUT": str(dump), "TE_AREAS": str(areas),
                       "TE_MODEL_ENTRY": " ".join(fm.MODEL_EVALUATOR), "TE_MODEL_ALGEBRA": fm.MODEL_ALGEBRA,
                       "TE_MODEL_GROUP": fm.MODEL_BRIDGE.replace(" ", "_"), "TE_DEMOTE": str(demote),
                       "TE_UPPER": " ".join(fm.UPPER_PREDICATES), "TE_LOWER": " ".join(fm.LOWER_PREDICATES),
                       "TE_ONE_SIDED_GROUP": fm.ONE_SIDED, "TE_EXACT": " ".join(fm.EXACT_HEADS)})
    return dump, probes


@requires_lean
def test_lean_dump_credits_a_demoted_model_root_to_the_conditional_group(fixture_dump):
    """A root `TE_DEMOTE` names stays a model root, but what it uses counts for the conditional group only."""
    dump = fixture_dump[0]
    uses = fm.read_uses(dump, {})
    groups = {(module, start): found for module, start, _, found in fm.read_deps(dump)}
    demoted, kept = (groups[uses.theorems[name][:2]] for name in (_DEMOTED, _KEPT))
    assert {_DEMOTED, _KEPT} <= fm.read_model_roots(dump)
    assert fm.CONDITIONAL in demoted and fm.MODEL_BRIDGE not in demoted
    assert fm.MODEL_BRIDGE in kept and fm.CONDITIONAL not in kept


@requires_lean
def test_lean_dump_finds_one_sided_conclusions(fixture_dump):
    """`upper_count` concludes `Upper`, `lower_count` `Lower`, `backward_linear_sound` `∃ m, ... ∧ Upper ...`; the
    others an equation; a one-sided root about the model counts for the one-sided group, not the rule model's."""
    dump = fixture_dump[0]
    one_sided = fm.read_one_sided_roots(dump)
    assert {root for root, sided in _SIDED.items() if sided} <= one_sided
    assert not {root for root, sided in _SIDED.items() if not sided} & one_sided
    groups = {(module, start): found for module, start, _, found in fm.read_deps(dump)}
    uses = fm.read_uses(dump, {})
    about_model = one_sided & fm.read_model_roots(dump)
    assert _NAME("backward_linear_sound") in about_model
    for root in about_model:
        found = groups[uses.theorems[root][:2]]
        assert fm.ONE_SIDED in found and fm.MODEL_BRIDGE not in found, root


@requires_lean
def test_lean_dump_reads_hypotheses_and_conclusions_from_the_statement(fixture_dump):
    statements = fm.read_statements(fixture_dump[0])
    found = {name: ([kind for kind, _ in statements[_NAME(name)][0]], statements[_NAME(name)][1]) for name in _SHAPES}
    assert found == _SHAPES
    assert statements[_NAME("shape_exponent_bound")][0] == [("base", "0 < N"), ("input", "ξ ≤ 0")]
    reads, concludes = statements[_READER]                                      # a Prop structure is a hypothesis
    assert [kind for kind, _ in reads] == ["input"] and concludes == ["Eq"]
    total = {name for name in _SHAPES if _total_as(name, statements[_NAME(name)], "scaling")}
    assert total == {"shape_total", "shape_base_bound", "shape_index", "shape_index_function", "shape_bundle_proved",
                     "shape_fintype", "shape_equivalence", "shape_list_real", "shape_matrix",
                     "shape_type_variable_binder"}
    assert set(_NEGATIVE_CONTROLS) <= set(_SHAPES) and not total & set(_NEGATIVE_CONTROLS)
    assert not _total_as("shape_base_bound", statements[_NAME("shape_base_bound")], "identity")


@requires_lean
def test_lean_dump_classifies_statements_and_credits_theorems_from_their_users(fixture_dump):
    dump, probes = fixture_dump
    assert fm.read_requested_roots(dump) == probes | {_USER, _READER} | {_NAME(n) for _, n in _CREDIT_ROOTS}
    assert fm.read_model_roots(dump) == {_NAME(n) for n in _ABOUT_MODEL}
    uses = fm.read_uses(dump, {})
    # a root counts for the groups of the roots that use it, not its own
    assert uses.theorems[_USED][2] == ["user"] and uses.theorems[_USER][2] == []
    assert uses.applies[_USER] == {_USED}
    assert _READER in uses.theorems and _READER not in uses.applies     # reading a hypothesis field applies nothing


@requires_lean
def test_lean_dump_credits_a_claim_only_when_the_lemmas_its_definitions_apply_are_used(fixture_dump):
    from types import SimpleNamespace
    uses = fm.read_uses(fixture_dump[0], {_FIXTURES: "Fixtures"})
    # the walk sees through the area's definitions to the theorems their values apply
    unused = {_NAME("classifier_lemma_unused"), _NAME("classifier_step")}
    assert uses.applies[_NAME("classifier_holds_unused")] == unused
    assert uses.applies[_NAME("classifier_uses_lemma")] == {_NAME("classifier_lemma_used")}
    assert _NAME("classifier_build_unused") not in uses.theorems

    def bridge(holds):
        claim = SimpleNamespace(name="fake", used_by="nothing", theorems=lambda: [f"Rules.{holds}"],
                                conditional_on=(), witness=None, bounds=Bounds.EXACT, one_sided=False, per_use=())
        return fm.claim_bridge(claim, "Fixtures", set(), set(), uses, total=NO_TOTAL)
    assert bridge("classifier_holds_used") == ("rule model", True)
    assert bridge("classifier_holds_unused") == ("research", False)      # the shared step alone does not credit it


_DECIDED_ONLY = {"gradient-linear step onset", "route crossing", "expert contrast",
                 "crossed-fan inits held"}


def test_names_only_a_decision_records_are_decided_only_and_not_explicit_assumptions():
    assert _DECIDED_ONLY <= fm.decided_only()
    sites, _ = fm.stated_sites()
    assert fm.decided_only() <= set(sites)
    published = fm.flags(lambda area, claim: next(iter(fm.ENGINE)))
    text = "\n".join(published)
    stated_block = text.split("*(c) ")[1].split("*(d) ")[0]
    decided_block = text.split("*(e) ")[1].split("`Stated(...)` calls whose name")[0]
    for name in fm.decided_only():
        assert f"- {name} — " in decided_block
        assert f"- {name} — " not in stated_block
    assert "*(e) Not an assumption" in text
    assert not any(f"- {name} — " in decided_block for name in set(sites) - fm.decided_only())


def test_a_name_stated_anywhere_is_never_decided_only():
    import ast
    source = '''
ONLY = Stated("only decided", "s")
LISTED = Stated("listed", "s")
ALSO = Stated("also inline", "s")
UNUSED = Stated("unused", "s")
def rule(ds):
    ds.append(Decided(ONLY.name, 1, "r"))
    decide(ds, LISTED, 1, "r")
    ds += [Decided(s.name, 1, "r") for s in (ALSO,)]
    return (LISTED,)
class P:
    assumes = (Stated("also inline", "s"),)
'''
    tree = ast.parse(source)
    sites = {}
    visitor = fm._StatedCalls("m", {})
    visitor.visit(tree)
    for names, site, _, _ in visitor.calls:
        for name in names:
            sites.setdefault(name, {"sites": []})["sites"].append(site)
    assert fm.decided_only_in([tree], sites) == {"only decided"}


def test_release_rules_render_every_release_model():
    """`release_rules` traces, derives and renders every release model as the engine arm does (the replica's
    objective declared, which #441's batch rules read): one rule set per model, every stepped rule verified."""
    from tests.known_misses import RELEASE_MODELS
    found = fm.release_rules()
    assert set(found) == set(RELEASE_MODELS)
    for model, rules in found.items():
        stepped = [rule for rule in rules.values() if rule.lr is not None]
        assert stepped and all(rule.verification for rule in stepped), model
