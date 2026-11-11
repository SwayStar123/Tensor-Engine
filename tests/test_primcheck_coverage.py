"""Audit primcheck coverage using resolved constants and elaborated theorem types."""

import json
import os
from pathlib import Path
import subprocess
import tomllib

import pytest

from tests.lean_runner import LAKE, failure, requires_lean


ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
OPS = "TensorEngine.Ops."


def _reachable(declarations, roots, *, proofs=False):
    """Walk values only; signatures and unused declarations cannot earn coverage."""
    seen, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        declaration = declarations.get(name)
        if declaration and (proofs or declaration["kind"] == "definition"):
            pending.extend(set(declaration["body"]) - seen)
    return seen


def _coverage(dumps):
    """Pure decision over the exporter's constant sets and structured elaborated types."""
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
        covered.update(reached & local_ops)
        environments.append(declarations)

    while True:
        additions = set()
        for declarations in environments:
            for theorem in declarations.values():
                statement = theorem.get("statement")
                if theorem["kind"] != "theorem" or not statement or statement["premises"]:
                    continue
                equation = statement["equation"]
                if not equation or not equation["general"] or equation["lhs"] not in ops - covered:
                    continue
                if "sorryAx" in _reachable(declarations, {theorem["name"]}, proofs=True):
                    continue
                # Inspect the RHS alone: the LHS and proof constants cannot certify dependencies.
                dependencies = _reachable(declarations, equation["rhs"]) & ops
                if dependencies <= covered:
                    additions.add(equation["lhs"])
        if not additions:
            return ops, covered
        covered.update(additions)


@pytest.mark.lean
@requires_lean
def test_every_executable_op_has_primcheck_coverage(tmp_path):
    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = [exe for exe in config["lean_exe"] if exe["name"].startswith("primcheck")]
    assert exes, "no primcheck executables registered in lakefile.toml"
    extractor = (ROOT / "tools/lean_decl_deps.lean").read_text(encoding="utf-8")
    dumps = []
    for exe in exes:
        # Each executable defines `main` and `run` at the root; elaborate separate environments.
        probe = tmp_path / f"{exe['name']}.lean"
        output = tmp_path / f"{exe['name']}.json"
        probe.write_text(f"import {exe['root']}\n" + extractor, encoding="utf-8")
        proc = subprocess.run([LAKE, "env", "lean", str(probe)], cwd=FORMAL,
                              env=os.environ | {"TE_PRIMCHECK_OUT": str(output)},
                              capture_output=True, text=True, encoding="utf-8", timeout=600)
        assert proc.returncode == 0, failure(proc)
        dumps.append(json.loads(output.read_text(encoding="utf-8")))
    ops, covered = _coverage(dumps)
    missing = sorted(ops - covered)
    assert not missing, "Executable ops without a primcheck path or checked composition proof:\n" + "\n".join(missing)


def _definition(name, body=(), type_constants=()):
    return {"name": name, "kind": "definition", "body": list(body),
            "typeConstants": list(type_constants)}


def _theorem(name, lhs, rhs, *, premises=False, general=True, body=()):
    return {"name": name, "kind": "theorem", "body": list(body),
            "statement": {"premises": premises,
                          "equation": {"lhs": lhs, "rhs": list(rhs), "general": general}}}


def _dump(*declarations, calls=(), ops=("outer", "inner")):
    return {"ops": [OPS + name for name in ops],
            "declarations": [_definition("main", {"run"}), _definition("run", calls), *declarations]}


# These are hand-written extracts, not inputs to a second source recognizer. The snippets document
# the Lean resolution each fixture represents; all decisions consume only the extracted data.
@pytest.mark.parametrize("snippet,body,extra", [
    ("namespace Decoy\ndef gainVjpX (x y : Float) := x + y\n"
     "open TensorEngine.Ops\ndef run := gainVjpX 2 3\nend Decoy",
     {"Decoy.gainVjpX"}, [_definition("Decoy.gainVjpX", {"HAdd.hAdd"})]),
    ("namespace Decoy\nnamespace Ops\ndef gainVjpX (x y : Float) := x + y\n"
     "end Ops\nend Decoy\nopen Decoy\ndef run := Ops.gainVjpX 2 3",
     {"Decoy.Ops.gainVjpX"}, [_definition("Decoy.Ops.gainVjpX", {"HAdd.hAdd"})]),
    ("def run := do\n  let gainVjpX ← float\n  pure [gainVjpX]",
     {"PrimCheck.float", "Pure.pure"}, []),
    ("def run (gainVjpX : Float) := gainVjpX", set(), []),
    ("def unused := TensorEngine.Ops.gainVjpX 2 3\ndef run := pure []",
     {"Pure.pure"}, [_definition("unused", {OPS + "gainVjpX"})]),
    ("def run (h : TensorEngine.Ops.gainVjpX 2 3 = 6) := pure []",
     {"Pure.pure"}, []),
    ("structure Box where\n  get : Float\ndef run (x : Box) := x.get",
     {"Box.get"}, [_definition("Box.get")]),
    ("def run (x : Array Float) := x.get 0",
     {"Array.get"}, []),
])
def test_rejects_decoys_and_local_shadowing(snippet, body, extra):
    ops, covered = _coverage([_dump(*extra, calls=body, ops=("gainVjpX", "Stored.get"))])
    assert covered == set(), snippet
    assert ops == {OPS + "gainVjpX", OPS + "Stored.get"}


def test_type_references_do_not_count_as_body_references():
    dump = _dump(calls={"helper"})
    dump["declarations"].append(_definition("helper", type_constants={OPS + "outer"}))
    assert _coverage([dump])[1] == set()


def test_actual_receiver_constant_and_reachable_helpers_count():
    dump = _dump(_definition("helper", {OPS + "Stored.get"}),
                 calls={"helper", OPS + "gainVjpX"}, ops=("gainVjpX", "Stored.get"))
    assert _coverage([dump])[1] == {OPS + "gainVjpX", OPS + "Stored.get"}


@pytest.mark.parametrize("scope", ["file", "namespace", "nested section"])
@pytest.mark.parametrize("context", ["variable (h : False)\ninclude h", "variable (h : False)"])
def test_rejects_elaborated_ambient_hypotheses(scope, context):
    # Regardless of where h was introduced or whether include was needed, Lean exports
    # ∀ (dy w : Real) (h : False), Ops.gainVjpX dy w = Ops.biasAdd dy w.
    bogus = _theorem("bogus", OPS + "gainVjpX", {OPS + "biasAdd"}, premises=True)
    dump = _dump(bogus, calls={OPS + "biasAdd"}, ops=("gainVjpX", "biasAdd"))
    assert _coverage([dump])[1] == {OPS + "biasAdd"}, (scope, context)


@pytest.mark.parametrize("premise", ["False", "True", "x = 0", "∀ y, p y", "Nonempty α"])
def test_rejects_all_prop_premises(premise):
    theorem = _theorem("conditional", OPS + "outer", {OPS + "inner"}, premises=True)
    assert _coverage([_dump(theorem, calls={OPS + "inner"})])[1] == {OPS + "inner"}, premise


def test_compositions_use_the_equation_head_and_rhs_only():
    for theorem in (
        _theorem("decoy", "Decoy.outer", {OPS + "inner"}),
        _theorem("conditional", OPS + "outer", {OPS + "inner"}, premises=True),
        _theorem("specialized", OPS + "outer", {OPS + "inner"}, general=False),
        _theorem("circular", OPS + "outer", {OPS + "outer"}),
        _theorem("unfinished", OPS + "outer", {OPS + "inner"}, body={"sorryAx"}),
        _theorem("indirect_unfinished", OPS + "outer", {OPS + "inner"}, body={"bad_proof"}),
        _theorem("hidden", OPS + "outer", {"helper"}),
    ):
        dump = _dump(theorem, _definition("helper", {OPS + "outer"}),
                     _theorem("bad_proof", None, (), body={"sorryAx"}), calls={OPS + "inner"})
        assert _coverage([dump])[1] == {OPS + "inner"}, theorem["name"]


def test_unconditional_composition_closure_is_independent_of_binder_spelling():
    # ∀ u v : Real, Ops.outer u v = Ops.middle u v, and the separately grouped
    # ∀ (dy : Real) (w : Real), Ops.middle dy w = Ops.inner dy w have the same summary.
    dump = _dump(_theorem("renamed", OPS + "outer", {OPS + "middle"}),
                 _theorem("regrouped", OPS + "middle", {OPS + "inner"}),
                 calls={OPS + "inner"}, ops=("outer", "middle", "inner"))
    ops, covered = _coverage([dump])
    assert covered == ops


def test_composition_cannot_credit_an_ops_implementation_dependency():
    dump = _dump(_theorem("composed", OPS + "outer", {OPS + "inner"}),
                 _definition(OPS + "outer", {OPS + "hidden"}),
                 calls={OPS + "inner"}, ops=("outer", "inner", "hidden"))
    assert _coverage([dump])[1] == {OPS + "outer", OPS + "inner"}
