"""Controls for observable execution and parametric composition witnesses."""

import json

import pytest
import torch

from tests.lean_runner import check, floats, requires_lean, runner
from tests.primcheck_audit import _coverage, _declaration, _fixture_export, coverage_build
from tests.primcheck_replay import OPS, _export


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
