"""Audit executable reachability and parametric compositions in elaborated Lean terms."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib

import filelock
import pytest
import torch

from tests.lean_runner import ALLOWED_AXIOMS, LAKE, check, failure, floats, requires_lean, runner


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
OPS = "TensorEngine.Ops."


def _reachable(declarations, roots, *, proofs=False):
    """Runtime references, or with `proofs` every reference; proof dependencies never earn coverage."""
    seen, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        declaration = declarations.get(name)
        if declaration and (proofs or declaration["kind"] == "definition"):
            pending.extend(set(declaration["proofBody" if proofs else "body"]) - seen)
    return seen


def _certificate_refusal(theorem, covered):
    equation = theorem["statement"]["equation"]
    if equation["refusal"]:
        return equation["refusal"]
    axioms = set(theorem["axioms"])
    if "sorryAx" in axioms:
        return "unfinished_proof"
    if axioms - ALLOWED_AXIOMS:
        return f"nonstandard_axioms:{sorted(axioms - ALLOWED_AXIOMS)}"
    missing = set(equation["rhs"]) - covered
    if missing:
        return f"uncovered_rhs:{sorted(missing)}"
    return None


def _coverage(dumps):
    ops, covered = set(), set()
    environments = []
    for dump in dumps:
        local_ops = set(dump["ops"])
        assert local_ops and all(name.startswith(OPS) for name in local_ops)
        ops.update(local_ops)
        declarations = {d["name"]: d for d in dump["declarations"]}
        assert len(declarations) == len(dump["declarations"]), "duplicate Lean declaration"
        assert {"main", "run"} <= declarations.keys(), "missing primcheck entry points"
        reached = _reachable(declarations, {"main"})
        assert "run" in reached, "primcheck main does not reference its dispatch"
        observations = dump["observations"]
        for witness in observations["witnesses"]:
            assert [witness["query"], witness["baseline"]] in observations["baselines"]
            assert witness["baseline"] != witness["mutated"]
            assert all(answer and all(word.isdecimal() for word in answer.split())
                       for answer in (witness["baseline"], witness["mutated"]))
            assert witness["op"] in reached & local_ops
            covered.add(witness["op"])
        environments.append(declarations)

    while True:
        additions = set()
        for declarations in environments:
            for theorem in declarations.values():
                statement = theorem.get("statement")
                if theorem["kind"] != "theorem" or not statement:
                    continue
                equation = statement["equation"]
                if not equation or equation["lhs"] not in ops - covered:
                    continue
                # Preserve all RHS dependencies; unknown operations must block certification.
                if _certificate_refusal(theorem, covered) is None:
                    additions.add(equation["lhs"])
        if not additions:
            return ops, covered
        covered.update(additions)


def _ops_modules(formal=FORMAL):
    """Inventory sources, including modules no current executable imports."""
    sources = [formal / "TensorEngine/Ops.lean", *sorted((formal / "TensorEngine/Ops").rglob("*.lean"))]
    assert all(path.is_file() for path in sources)
    return [".".join(path.relative_to(formal).with_suffix("").parts) for path in sources]


def _probe_source(modules, source, *, control=False):
    extractor = (ROOT / "tools/lean_decl_deps.lean").read_text(encoding="utf-8")
    imports, implementation = extractor.split("\nopen Lean Meta\n", 1)
    if control:
        imports = (
            "import TensorEngine.OpsReal.ElementwiseVjp\n"
            "import Mathlib.Tactic.NormNum\n"
            # The shared extractor's map mode names Complex and Matrix.
            "import Mathlib.Analysis.Complex.ExponentialBounds\n"
            "import Mathlib.LinearAlgebra.Matrix.Trace\n"
            "import PrimCheck.Parse\n"
            "import Lean\n"
        )
    return "".join(f"import {module}\n" for module in modules) + imports + "\n" + source + (
        "\nopen Lean Meta\n" + implementation)


@pytest.fixture(scope="module")
def coverage_build():
    """Standalone invocations build every imported artifact before elaborating probes."""
    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = [exe for exe in config["lean_exe"] if exe["name"].startswith("primcheck")]
    assert exes, "no primcheck executables registered in lakefile.toml"
    modules = _ops_modules()
    (FORMAL / ".lake").mkdir(exist_ok=True)
    with filelock.FileLock(FORMAL / ".lake/build.lock"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools/lean_cache.py"), "build", "TensorEngine",
             *[exe["name"] for exe in exes], *modules], cwd=ROOT,
            capture_output=True, text=True, encoding="utf-8", timeout=3600)
    assert proc.returncode == 0, failure(proc)
    return exes, modules


def _export(tmp_path, modules, source="", cases=None, *, control=False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    probe, output = tmp_path / "probe.lean", tmp_path / "dump.json"
    probe.write_text(_probe_source(modules, source, control=control), encoding="utf-8")
    queries = tmp_path / "queries.txt"
    queries.write_text("\n".join(case["query"] for case in cases) + "\n" if cases else "probe\n",
                       encoding="utf-8")
    proc = subprocess.run([LAKE, "env", "lean", str(probe)], cwd=FORMAL,
                          env=os.environ | {"TE_PRIMCHECK_OUT": str(output), "TE_PRIMCHECK_CASES": str(queries)},
                          capture_output=True, text=True, encoding="utf-8", timeout=600)
    assert proc.returncode == 0, failure(proc)
    dump = json.loads(output.read_text(encoding="utf-8"))
    expected = {module for module in modules if module == "TensorEngine.Ops" or module.startswith(OPS)}
    assert expected <= set(dump["opsModules"]), "Ops source modules missing from Lean inventory"
    if cases:
        assert dump["observations"]["baselines"] == [[case["query"], case["answer"]] for case in cases], (
            "Replay must reproduce the compiled primcheck outputs bit for bit")
    return dump


def _declaration(dump, name):
    return next(d for d in dump["declarations"] if d["name"] == name)


def _fixture_export(tmp_path, coverage_build, source):
    _, modules = coverage_build
    return _export(tmp_path, modules, "open TensorEngine.Ops PrimCheck\n" + source +
                   "\ndef main : IO Unit := mainWith run\n", control=True)


@requires_lean
def test_every_executable_op_has_primcheck_coverage(tmp_path, coverage_build):
    exes, modules = coverage_build
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    differential = sorted(ROOT.glob("tests/test_lean_differential*.py"))
    assert differential
    # These suite items use Lean #eval and record no checked primcheck queries.
    eval_only = (
        "tests/test_lean_differential_order_one.py::test_dyadic_and_elementary_ops_match_python",
        "tests/test_lean_differential_order_one.py::test_programs_and_their_evaluation_match_python",
        "tests/test_lean_differential_order_one.py::test_cell_enclosures_match_python",
        "tests/test_lean_differential_two_step.py::test_split_programs_jets_and_cells_match_python",
    )
    driver = f"""
import sys
import pytest

class CheckCollection:
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        missing = set({eval_only!r}) - {{item.nodeid for item in items}}
        if missing:
            raise pytest.UsageError(f"Stale --deselect node ids: {{sorted(missing)}}")
        return (yield)

sys.exit(pytest.main(sys.argv[1:], plugins=[CheckCollection()]))
"""
    proc = subprocess.run(
        [sys.executable, "-c", driver, "-q", "-n", "0", f"--basetemp={tmp_path / 'differential'}",
         *(f"--deselect={nodeid}" for nodeid in eval_only),
         *map(str, differential)], cwd=ROOT,
        env=os.environ | {"TE_PRIMCHECK_CASES_DIR": str(recorded)},
        capture_output=True, text=True, encoding="utf-8", timeout=3600)
    assert proc.returncode == 0, failure(proc)
    dumps = []
    for exe in exes:
        path = recorded / f"{exe['name']}.jsonl"
        assert path.is_file(), f"no checked differential queries for {exe['name']}"
        lines = dict.fromkeys(path.read_text(encoding="utf-8").splitlines())
        cases = [json.loads(line) for line in lines]
        dumps.append(_export(tmp_path / exe["name"], [exe["root"], *modules], cases=cases))
    ops, covered = _coverage(dumps)
    missing = sorted(ops - covered)
    refusals = []
    for dump in dumps:
        declarations = {d["name"]: d for d in dump["declarations"]}
        for declaration in declarations.values():
            statement = declaration.get("statement")
            equation = statement and statement["equation"]
            if equation and equation["lhs"] in missing:
                reason = _certificate_refusal(declaration, covered)
                refusals.append(f"{declaration['name']}: {reason}")
    runtime_refusals = [str(refusal) for dump in dumps for refusal in dump["observations"]["refusals"]
                       if refusal["op"] in missing]
    assert not missing, ("Executable ops without an observable primcheck witness or parametric composition:\n"
                         + "\n".join(missing) + "\nReplay refusals:\n" + "\n".join(runtime_refusals)
                         + "\nCertificate refusals:\n" + "\n".join(sorted(set(refusals))))


@requires_lean
def test_real_formula_cannot_replace_primcheck_call(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, "def run (_ : String) : Parser (List Float) := pure []")
    equation = _declaration(dump, OPS + "sqrtAct_real")["statement"]["equation"]
    assert equation["refusal"] == "specialized_parameter"
    assert OPS + "sqrtAct" not in _coverage([dump])[1]


@requires_lean
def test_unknown_rhs_operation_blocks_composition(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
def unknown {α : Type} [Mul α] (u v : α) : α := gainMul u v
theorem certificate {α : Type} [Mul α] (u v : α) : gainVjpX u v = unknown u v := rfl
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "certificate")["statement"]["equation"]["refusal"] == "unsupported_rhs_operation:unknown"
    covered = _coverage([dump])[1]
    assert OPS + "gainMul" in covered
    assert OPS + "gainVjpX" not in covered


@requires_lean
def test_bundled_hypothesis_cannot_certify_coverage(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus (h : {u : Unit // False}) (dy w : ℝ) :
    gainVjpX dy w = biasAdd dy w := False.elim h.property
example : gainVjpX (2 : ℝ) 3 ≠ biasAdd 2 3 := by norm_num [gainVjpX, biasAdd]
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"]
    covered = _coverage([dump])[1]
    assert OPS + "biasAdd" in covered
    assert OPS + "gainVjpX" not in covered


@requires_lean
def test_constructed_arithmetic_instances_cannot_certify_coverage(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus (u v : ℝ) :
    @gainVjpX ℝ ⟨fun _ _ => (0 : ℝ)⟩ u v =
    @biasAdd ℝ ⟨fun _ _ => (0 : ℝ)⟩ u v := rfl
example : gainVjpX (2 : ℝ) 3 ≠ biasAdd 2 3 := by norm_num [gainVjpX, biasAdd]
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "specialized_parameter"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_constructed_instances_are_refused_with_an_abstract_scalar(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus {α : Type} (u v : α) :
    @gainVjpX α ⟨fun _ _ => u⟩ u v = @biasAdd α ⟨fun _ _ => u⟩ u v := rfl
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "specialized_parameter"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_constructed_rhs_instances_are_not_erased(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem certificate {α : Type} [Mul α] (u v : α) :
    gainVjpX u v = @gainMul α ⟨fun x y => x * y⟩ u v := rfl
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "certificate")["statement"]["equation"]["refusal"] == "unsupported_rhs_operation:Mul.mk"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source", [
    """
def helper (_ : gainVjpX (2 : Float) 3 = gainVjpX 2 3) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := helper rfl
""",
    """
def helper (_ : Type) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := helper {x : Float // gainVjpX x 3 = x}
""",
    """
def run (_ : String) : Parser (List Float) :=
  let h : gainVjpX (2 : Float) 3 = gainVjpX 2 3 := rfl
  let helper (_ : gainVjpX (2 : Float) 3 = gainVjpX 2 3) : Parser (List Float) := pure []
  helper h
""",
], ids=["proof-argument", "type-argument", "local-proof"])
def test_erased_arguments_do_not_earn_executable_coverage(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    declarations = {d["name"]: d for d in dump["declarations"]}
    assert OPS + "gainVjpX" in _reachable(declarations, {"run"}, proofs=True)
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source", [
    """
def ignore (_ : Float → Float) : Parser (List Float) := pure []
def run (_ : String) : Parser (List Float) := ignore (fun x => gainVjpX x 3)
""",
    """
@[noinline] def discard (_ : Float) : Float := 5
def run (_ : String) : Parser (List Float) := pure [discard (gainVjpX 2 3)]
""",
    """
def run (op : String) : Parser (List Float) :=
  pure [if op == "unqueried" then gainVjpX 2 3 else 5]
""",
    """
def run (_ : String) : Parser (List Float) :=
  let y := gainVjpX 2 3
  pure [y - y]
""",
], ids=["uncalled-lambda", "discarded-result", "unqueried-branch", "cancelled-result"])
def test_references_without_observable_execution_do_not_earn_coverage(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    assert OPS + "gainVjpX" in _declaration(dump, "run")["body"]
    assert OPS + "gainVjpX" not in _coverage([dump])[1]
    refusal = next(item for item in dump["observations"]["refusals"] if item["op"] == OPS + "gainVjpX")
    assert refusal["reason"] == "no_observable_mutation"


@requires_lean
def test_invoked_lambda_has_an_observable_witness(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
def invoke (f : Float → Float) : Parser (List Float) := pure [f 2]
def run (_ : String) : Parser (List Float) := invoke (fun x => gainVjpX x 3)
""")
    witness = next(item for item in dump["observations"]["witnesses"] if item["op"] == OPS + "gainVjpX")
    assert witness["query"] == "probe"
    assert witness["baseline"] != witness["mutated"]
    assert OPS + "gainVjpX" in _coverage([dump])[1]
    dump["observations"]["witnesses"] = []
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_uncalled_main_dispatch_is_refused(tmp_path, coverage_build):
    _, modules = coverage_build
    with pytest.raises(AssertionError, match="unsupported_primcheck_main"):
        _export(tmp_path, modules, """
open TensorEngine.Ops PrimCheck
def run (_ : String) : Parser (List Float) := pure [gainVjpX 2 3]
def ignore (_ : IO Unit) : IO Unit := pure ()
def main : IO Unit := ignore (mainWith run)
""", control=True)


@requires_lean
def test_polymorphic_decoy_theorem_cannot_certify_shipped_namesake(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
namespace Decoy
def gainVjpX {α : Type} [Add α] (u v : α) : α := biasAdd u v
theorem certificate {α : Type} [Add α] (u v : α) : gainVjpX u v = biasAdd u v := rfl
end Decoy
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    equation = _declaration(dump, "Decoy.certificate")["statement"]["equation"]
    assert equation["lhs"] == "Decoy.gainVjpX"
    assert equation["refusal"] == "unsupported_lhs_operation:Decoy.gainVjpX"
    assert OPS + "biasAdd" in _coverage([dump])[1]
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("source", [
    """
namespace Decoy
def gainVjpX (x y : Float) := x + y
open TensorEngine.Ops
def dispatch (_ : String) : Parser (List Float) := pure [gainVjpX 2 3]
end Decoy
def run := Decoy.dispatch
""",
    """
namespace Decoy.Ops
def gainVjpX (x y : Float) := x + y
end Decoy.Ops
open Decoy
def run (_ : String) : Parser (List Float) := pure [Ops.gainVjpX 2 3]
""",
    "def run (_ : String) : Parser (List Float) := do\n  let gainVjpX ← float\n  pure [gainVjpX]",
    "def shadow (gainVjpX : Float) : Parser (List Float) := pure [gainVjpX]\ndef run (_ : String) := shadow 2",
    "def unused : Float := gainVjpX 2 3\ndef run (_ : String) : Parser (List Float) := pure []",
    "structure Box where\n  get : Float\ndef run (_ : String) : Parser (List Float) := pure [(Box.mk 2).get]",
    "def run (_ : String) : Parser (List Float) := pure [(some (2.0 : Float)).get (by decide)]",
], ids=["namespace", "opened-namespace", "local-let", "local-binder", "unused", "projection", "receiver"])
def test_rejects_decoys_and_local_shadowing(tmp_path, coverage_build, source):
    dump = _fixture_export(tmp_path, coverage_build, source)
    covered = _coverage([dump])[1]
    assert OPS + "gainVjpX" not in covered
    assert OPS + "Stored.get" not in covered


@requires_lean
@pytest.mark.parametrize("scope,ends", [("section", "end"), ("namespace Ambient", "end Ambient"),
                                        ("namespace Ambient\nsection", "end\nend Ambient")])
def test_rejects_elaborated_ambient_hypotheses(tmp_path, coverage_build, scope, ends):
    dump = _fixture_export(tmp_path, coverage_build, f"""
{scope}
variable (h : False)
include h
theorem bogus (dy w : ℝ) : gainVjpX dy w = biasAdd dy w := False.elim h
{ends}
def run (_ : String) : Parser (List Float) := pure [biasAdd 2 3]
""")
    name = "Ambient.bogus" if "namespace" in scope else "bogus"
    assert _declaration(dump, name)["statement"]["equation"]["refusal"] == "prop_premise"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_additional_polymorphic_context_is_refused(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem bogus {α : Type} [Mul α] (h : {u : Unit // False}) (dy w : α) :
    gainVjpX dy w = gainMul w dy := False.elim h.property
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    assert _declaration(dump, "bogus")["statement"]["equation"]["refusal"] == "additional_context"
    assert OPS + "gainVjpX" not in _coverage([dump])[1]


@requires_lean
def test_unconditional_composition_closure_is_independent_of_binder_spelling(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
theorem renamed {α : Type} [Mul α] (u v : α) : gainVjpX u v = scaleBy u v := rfl
theorem regrouped {β : Type} [Mul β] (dy : β) (w : β) : scaleBy dy w = gainMul dy w := rfl
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    for name in ("renamed", "regrouped"):
        assert _declaration(dump, name)["statement"]["equation"]["refusal"] is None
    assert {OPS + name for name in ("gainVjpX", "scaleBy", "gainMul")} <= _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("pointwise", [False, True], ids=["whole-function", "coordinate"])
def test_function_valued_compositions_are_parametric(tmp_path, coverage_build, pointwise):
    coordinate = "(i : Fin n)" if pointwise else ""
    suffix = " i" if pointwise else ""
    dump = _fixture_export(tmp_path, coverage_build, f"""
theorem composition {{α : Type}} [Zero α] [Add α] {{n K : Nat}}
    (dy : Fin n → Fin K → α) {coordinate} :
    expandVjp dy{suffix} = biasVjpB (nsTranspose dy){suffix} := rfl
def run (_ : String) : Parser (List Float) :=
  let dy : Fin 2 → Fin 3 → Float := fun i j => Float.ofNat (i.val * 3 + j.val + 1)
  pure (values (biasVjpB (nsTranspose dy)))
""")
    equation = _declaration(dump, "composition")["statement"]["equation"]
    assert equation["refusal"] is None
    assert set(equation["rhs"]) == {OPS + "biasVjpB", OPS + "nsTranspose"}
    assert OPS + "expandVjp" not in {w["op"] for w in dump["observations"]["witnesses"]}
    assert {OPS + name for name in ("expandVjp", "biasVjpB", "nsTranspose")} <= _coverage([dump])[1]


@requires_lean
@pytest.mark.parametrize("lhs,rhs,proof,refusal", [
    ("gainVjpX (id u) w", "gainMul u w", "rfl", "specialized_parameter"),
    ("gainVjpX u u", "gainMul u u", "rfl", "repeated_parameter"),
    ("gainVjpX u w", "gainVjpX u w", "rfl", f"uncovered_rhs:['{OPS}gainVjpX']"),
    ("gainVjpX u w", "gainMul u w", "sorry", "unfinished_proof"),
])
def test_specialized_circular_and_unfinished_certificates_are_refused(
        tmp_path, coverage_build, lhs, rhs, proof, refusal):
    dump = _fixture_export(tmp_path, coverage_build, f"""
theorem bogus {{α : Type}} [Mul α] (u w : α) : {lhs} = {rhs} := by {proof}
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    covered = _coverage([dump])[1]
    assert OPS + "gainVjpX" not in covered
    declarations = {d["name"]: d for d in dump["declarations"]}
    assert _certificate_refusal(declarations["bogus"], covered) == refusal


@requires_lean
@pytest.mark.parametrize("source,axiom", [
    ("axiom bad {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u u\n"
     "theorem bogus {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u u := bad u w", r"bad"),
    ("theorem bogus {α : Type} [Mul α] (u w : α) : gainVjpX u w = gainMul u w :=\n"
     "  have _h : (2 : Nat) + 2 = 4 := by native_decide\n  rfl", r"bogus\._native\.native_decide\.\w+"),
], ids=["declared-axiom", "native-decide"])
def test_nonstandard_axioms_are_refused(tmp_path, coverage_build, source, axiom):
    """The certificate's shape is accepted; only its axiom closure refuses it."""
    dump = _fixture_export(tmp_path, coverage_build, source + """
def run (_ : String) : Parser (List Float) := pure [gainMul 2 3]
""")
    bogus = _declaration(dump, "bogus")
    assert bogus["statement"]["equation"]["refusal"] is None
    extra = set(bogus["axioms"]) - ALLOWED_AXIOMS
    assert extra and all(re.fullmatch(axiom, name) for name in extra), extra
    covered = _coverage([dump])[1]
    assert OPS + "gainMul" in covered
    assert OPS + "gainVjpX" not in covered
    assert _certificate_refusal(bogus, covered).startswith("nonstandard_axioms:")


@requires_lean
def test_witnesses_come_only_from_checked_queries(tmp_path, coverage_build, monkeypatch):
    """A query whose answer `check` never compared is not recorded, so its op earns no witness from it."""
    exes, modules = coverage_build
    exe = next(e for e in exes if e["name"] == "primcheck_elementwise")
    monkeypatch.setenv("TE_PRIMCHECK_CASES_DIR", str(tmp_path))
    x, w = torch.tensor([2.0], dtype=torch.float64), torch.tensor([3.0], dtype=torch.float64)
    gain, gain_vjp = runner(exe["name"])([["gain", "1", *floats(x), *floats(w)],
                                           ["gain_vjp_x", "1", *floats(x), *floats(w)]])
    check([gain], [x * w], "gain")
    lines = (tmp_path / f"{exe['name']}.jsonl").read_text(encoding="utf-8").splitlines()
    checked = [json.loads(line) for line in lines]
    assert [case["query"] for case in checked] == [gain.primcheck_case[1]]
    _, query, answer = gain_vjp.primcheck_case
    witnessed = {}
    for name, cases in (("checked", checked), ("all", [*checked, {"query": query, "answer": answer}])):
        dump = _export(tmp_path / name, [exe["root"], *modules], cases=cases)
        witnessed[name] = {witness["op"] for witness in dump["observations"]["witnesses"]}
    assert OPS + "gainMul" in witnessed["checked"]
    assert OPS + "gainVjpX" not in witnessed["checked"]
    assert OPS + "gainVjpX" in witnessed["all"]


@requires_lean
def test_runtime_helpers_and_receiver_calls_earn_coverage(tmp_path, coverage_build):
    dump = _fixture_export(tmp_path, coverage_build, """
def helper (x : Stored Float 1 1) : Float := x.get ⟨0, by decide⟩ ⟨0, by decide⟩
def run (_ : String) : Parser (List Float) :=
  pure [gainVjpX 2 3, helper (Stored.ofFn (fun _ _ => 2))]
""")
    assert {OPS + "gainVjpX", OPS + "Stored.get"} <= _coverage([dump])[1]


def test_inventory_imports_ops_modules_without_existing_importers(tmp_path):
    ops_dir = tmp_path / "TensorEngine/Ops/Nested"
    ops_dir.mkdir(parents=True)
    (tmp_path / "TensorEngine/Ops.lean").write_text("namespace TensorEngine.Ops\nend TensorEngine.Ops\n")
    (ops_dir / "Unimported.lean").write_text("def TensorEngine.Ops.unimported : Nat := 1\n")
    modules = _ops_modules(tmp_path)
    assert modules == ["TensorEngine.Ops", "TensorEngine.Ops.Nested.Unimported"]
    assert "import TensorEngine.Ops.Nested.Unimported\n" in _probe_source(modules, "")
