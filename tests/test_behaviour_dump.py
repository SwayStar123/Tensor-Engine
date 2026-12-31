"""Golden behaviour dumps (`tools/behaviour_dump.py`): refactors must reproduce them byte for byte.

A mismatch is either a bug or an intended change. After an intended change, regenerate and commit
the golden with the change (and a docs/findings.md entry if it changes behaviour):

    python tools/behaviour_dump.py derivation --update [--only SHARD ...]   # rules changed
    python tools/behaviour_dump.py execution --update     # the torch side changed
"""
import difflib
import re
from functools import partial

import pytest

from tests.derivation_grid import GRAPHS
from tools import behaviour_dump


def assert_matches_golden(path, dump):
    update = "execution --update" if path.parent == behaviour_dump.GOLDEN else f"derivation --update --only {path.stem}"
    golden = path.read_text(encoding="utf-8") if path.exists() else ""
    now = dump()
    assert not re.findall(r"^.*\bERROR\b.*$", now, re.M), f"{path.name} dump records a failure"
    if now != golden:
        diff = list(difflib.unified_diff(golden.splitlines(), now.splitlines(), "golden", "now", lineterm="", n=1))
        changed = sum(1 for line in diff if line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
        pytest.fail(f"{path.name} dump differs from its golden ({changed} lines); regenerate with "
                    f"`python tools/behaviour_dump.py {update}` if intended:\n"
                    + "\n".join(line[:300] for line in diff[:80]))


DERIVATION = behaviour_dump.golden_files("derivation")


@pytest.mark.parametrize("path", DERIVATION, ids=lambda path: path.stem)
def test_derivation_behaviour_matches_golden(path, default_derivation_case):
    dump = DERIVATION[path]
    if path.stem in GRAPHS:     # the CLI's dump, its default-assumption cases from the run's clean shared build
        dump = partial(dump, default_case=lambda graph, optimizer: default_derivation_case(graph, optimizer).text)
    assert_matches_golden(path, dump)


def _golden_field(text: str, parameter: str, field: str) -> str:
    """A parameter's ``field`` in a derivation golden: ``struct`` from its param line, else its first table's column."""
    if field == "struct":
        (line,) = re.findall(rf"^  param {re.escape(parameter)}: .*$", text, re.M)[:1]
        return line.rsplit("struct=", 1)[1]
    header = next(line for line in text.splitlines() if line.startswith("param "))
    starts = [m.start() for m in re.finditer(r"(?<!\S)\S+(?: \S+)*", header)]
    names = [header[a:b].strip() for a, b in zip(starts, [*starts[1:], None])]
    column = names.index(field)
    row = next(line for line in text.splitlines() if re.match(rf"{re.escape(parameter)}[*+^]* ", line))
    return row[starts[column]:(starts[column + 1] if column + 1 < len(starts) else None)].strip()


def test_recorded_replica_departures_are_the_goldens():
    """Each replica departure `tests/references.py` records shows as recorded in its frozen derivation golden."""
    from tests.references import REPLICA_DEPARTURES
    for key, (_, (golden, parameter, field, value)) in REPLICA_DEPARTURES.items():
        text = (behaviour_dump.DERIVATION / golden).read_text(encoding="utf-8")
        assert _golden_field(text, parameter, field) == value, key


def test_every_derivation_golden_file_is_a_shard():
    assert set(behaviour_dump.DERIVATION.glob("*.txt")) == set(DERIVATION)


@pytest.mark.parametrize("graph, provided", [("mlp2_relu", False), ("deep", True)])
def test_derivation_failure_propagates(monkeypatch, graph, provided):
    """On the CLI's path and on the golden test's (default cases provided, the others derived)."""
    import tensor_engine

    real, calls = tensor_engine.derive_for, []

    def fail_first(*args, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("unexpected")
        return real(*args, **kw)

    monkeypatch.setattr(tensor_engine, "derive_for", fail_first)
    provider = {"default_case": lambda graph, optimizer: ""} if provided else {}
    with pytest.raises(RuntimeError, match="unexpected"):
        behaviour_dump.derivation_shards()[graph](**provider)


def test_freeze_failure_propagates(monkeypatch, tmp_path):
    def boom():
        raise RuntimeError("unexpected")

    monkeypatch.setattr(behaviour_dump, "FROZEN_RULES", tmp_path / "rules.json")
    monkeypatch.setattr(behaviour_dump, "_model_cases", lambda: {"m": (boom, None, None)})
    monkeypatch.setattr(behaviour_dump, "_optimizers", lambda: {"opt": None})
    with pytest.raises(RuntimeError, match="unexpected"):
        behaviour_dump.freeze_rules()


def test_certified_exchange_golden_keeps_the_execution_arithmetic_premise(default_derivation_case):
    """The published certified example must disclose its unchecked finite-precision premise."""
    import ast
    from tensor_engine.assumptions import EXCHANGE_EXECUTION_ARITHMETIC

    graph = "deep_normalized_alpha_half"
    label = f"{graph} / sgd / default"
    derived = default_derivation_case(graph, "sgd")
    assert derived.has_exchange_certificates
    assert derived.stated.count(EXCHANGE_EXECUTION_ARITHMETIC) == 1

    golden = (behaviour_dump.DERIVATION / f"{graph}.txt").read_text(encoding="utf-8")
    example = golden.split(f"=== {label}\n", 1)[1].split("\n=== ", 1)[0]
    stated = ast.literal_eval(next(line.removeprefix("  stated=") for line in example.splitlines()
                                  if line.startswith("  stated=")))
    assert stated.count(EXCHANGE_EXECUTION_ARITHMETIC.name) == 1
    assert stated == sorted(assumption.name for assumption in derived.stated)


@pytest.mark.parametrize("stock", [None, "SGD", "AdamW"])
def test_frozen_rules_round_trip(monkeypatch, tmp_path, stock):
    from types import SimpleNamespace
    from tensor_engine import Mono
    from tensor_engine.assumptions import Decided, Stated
    from tensor_engine.parameterization import Rule, Status
    from tensor_engine.sde import Undetermined
    from tensor_engine.solve import RayLimit
    from tensor_engine.verification import Level, Verification
    import tensor_engine

    from tensor_engine.model_zoo.models import mlp
    from tensor_engine.roles import parameter_roles

    role = parameter_roles(mlp(2))["W_h1"]
    limits = (RayLimit("o", Mono.of(width=1, depth=-1), "grows"),)
    rule = Rule("w", "n", Mono(), Mono(), Mono(), None, role=role, stock=stock, status=Status.STEPPED,
                ray_limits=limits, refused=("why",), decided=(Decided("obligation", "bounded", "a bound", "n"),),
                verification={"lr": Verification(Level.STATED, stated=("unrecorded",))},
                assumes=(Stated("premise", "what it says"),), memory_class="slow")
    monkeypatch.setattr(behaviour_dump, "GOLDEN", tmp_path)
    monkeypatch.setattr(behaviour_dump, "FROZEN_RULES", tmp_path / "rules.json")
    monkeypatch.setattr(behaviour_dump, "_model_cases", lambda: {"model": (lambda: None, None, None)})
    monkeypatch.setattr(behaviour_dump, "_optimizers", lambda: {"opt": None})
    derivation = SimpleNamespace(factors={"f": Mono.of(width=-1)}, numeric_scales={("op", "a"): (Mono(), "r")},
                                 copy_sites=(frozenset({"s", "t"}), frozenset({"t"})), ray_limits=limits,
                                 outside_domain=Undetermined("refused"))
    monkeypatch.setattr(tensor_engine, "derive_for", lambda *args, **kw: derivation)
    monkeypatch.setattr(tensor_engine, "parameterize", lambda *args, **kw: {"w": rule})
    behaviour_dump.freeze_rules()
    loaded = behaviour_dump._load_frozen()
    assert loaded["model/opt/mup"][1]["w"] == rule
    assert loaded["model/opt/unit"][1]["w"] == rule
    assert loaded["model/opt/mup"][1]["w"].verification == {"lr": Verification(Level.STATED)}    # levels only
    assert {f: getattr(loaded["model/opt/mup"][0], f) for f in behaviour_dump.DERIVATION_RECORD} == vars(derivation)


def test_the_frozen_record_holds_every_field_the_model_section_reads(monkeypatch):
    """On these runs, the model section on live derivations reads only what the frozen record holds: a derivation field
    it lacks would fail the frozen run, a rule field would read its default. Unseen: reads through a class's own methods
    (none on `Rule`, `Verification`), ``vars`` / ``__dict__``, and private names."""
    import dataclasses
    import sys
    from tensor_engine.parameterization import Rule
    from tensor_engine.solve import Derivation
    from tensor_engine.verification import Verification

    # the small cases under every optimizer, the deep ones under a sphere (Muon inside, Adam edges); the unit gauge as
    # the dump runs it, but not on gated activations: certifying their correlation maps takes minutes
    optimizers, cases = behaviour_dump._optimizers(), behaviour_dump._model_cases()
    unit_gauge, gated = behaviour_dump.UNIT_GAUGE_OPTIMIZERS, ("deep_modern", "deep_normalized")
    runs = [(case, oname, oname in unit_gauge) for case in ("mlp", "attn_unit") for oname in optimizers]
    runs += [(case, "hyperp", case not in gated) for case in cases if case not in ("mlp", "attn_unit")]
    live = {f"{case}/{oname}/{gauge}": derived for case, oname, _ in runs
            for gauge, derived in behaviour_dump.derived_cases(cases[case][0], optimizers[oname]).items()}
    reads = {Derivation: set(), Rule: set(), Verification: set()}

    def recording(cls):
        real, fields = cls.__getattribute__, {f.name for f in dataclasses.fields(cls)}
        own = {code for member in vars(cls).values() for f in (member, getattr(member, "fget", None))
               if (code := getattr(f, "__code__", None)) is not None}

        def tracked(name):      # a derivation is frozen as a namespace: every public name it is read by
            return not name.startswith("_") if cls is Derivation else name in fields

        def get(self, name):
            if tracked(name):
                caller = sys._getframe(1).f_code
                copying = caller.co_filename == dataclasses.__file__ and caller.co_name in ("replace", "_replace")
                if not copying and caller not in own:
                    reads[cls].add(name)
            return real(self, name)
        return get

    for cls in reads:
        monkeypatch.setattr(cls, "__getattribute__", recording(cls))
    for case, oname, unit in runs:
        monkeypatch.setattr(behaviour_dump, "_model_cases", lambda case=case: {case: cases[case]})
        monkeypatch.setattr(behaviour_dump, "_optimizers", lambda oname=oname: {oname: optimizers[oname]})
        monkeypatch.setattr(behaviour_dump, "UNIT_GAUGE_OPTIMIZERS", (oname,) if unit else ())
        behaviour_dump.model_section(live)
    frozen = next(iter(behaviour_dump._load_frozen().values()))[0]
    recorded = {Derivation: {*vars(frozen), "assumptions"},     # the model section sets the assumptions, a rule's
                Rule: {*behaviour_dump.RULE_RECORD, "param", "contract"},       # contract (and its name is its key)
                Verification: {"level"}}        # `RULE_RECORD` freezes a rule's verification levels
    assert all(reads.values())
    assert {cls.__name__: sorted(reads[cls] - recorded[cls]) for cls in reads} == {cls.__name__: [] for cls in reads}


def test_model_builds_from_the_frozen_derivation():
    from tensor_engine.torch_model import GraphModel, Shape

    make, base, base_depth = behaviour_dump._model_cases()["mlp"]
    graph = make()
    derivation, rules = behaviour_dump._load_frozen()["mlp/adam/mup"]
    model = GraphModel(graph, derivation, rules, Shape(base, behaviour_dump.model_ratios(), base_depth))
    assert (model.coherent_copies, model.bounded_copies) == derivation.copy_sites


def test_param_groups_read_axes_the_model_cases_leave_at_base():
    from tensor_engine import ADAM, derive_for, parameterize
    from tensor_engine.torch_model import GraphModel, Shape, param_groups

    make, base, base_depth = behaviour_dump._model_cases()["attn_unit"]
    graph = make()
    derivation = derive_for(graph, ADAM, init_independent_of=("depth",))
    rules = parameterize(derivation, ADAM)
    assert "seq" in {axis for r in rules.values() if r.eps is not None for axis in r.eps.axes}
    model = GraphModel(graph, derivation, rules, Shape(base, behaviour_dump.model_ratios(), base_depth))
    assert param_groups(model, 0.01, 1e-8, optimizer=ADAM, base_betas=(0.9, 0.99))


def test_table_dump_distinguishes_executed_contents():
    from tensor_engine import Graph

    graph = Graph()
    x = graph.input("x", graph.dim("features"), encoding="dense")
    y = graph.offset(x, "shift", table="fixed")
    y.producer.attrs.update(table_value=[[1.0, 2.0]], table_dtype="float32")
    first = behaviour_dump.graph_lines(graph)
    assert first == behaviour_dump.graph_lines(graph)
    assert "(1, 2):torch.float32:" in "\n".join(first)
    y.producer.attrs["table_value"] = [[1.0, 3.0]]
    assert first != behaviour_dump.graph_lines(graph)


def test_graph_dump_uses_only_live_axis_attributes():
    from tensor_engine import Graph

    assert behaviour_dump.graph_lines(Graph())[0] == "  axes seq=1 positions=1"
