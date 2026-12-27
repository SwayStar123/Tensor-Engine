"""`Derivation.undetermined` returns its report on the modules it raised on (`tests/frontend_cases_undet.py`)."""
import pytest

from tensor_engine import ADAM, MUON, derive_for, trace
from tests.solver_corpus import solve_verdict
from tensor_engine.parts import sliced
from tests.cached import cache
from tests.frontend_cases import AXES, Mamba, NeoX, mamba_example, neox_example
from tests.frontend_cases_undet import (Attention, FiLM, ZeroAdaLN, adaln_example, attention_example, film_example)

CASES = {
    "zero_adaln": (ZeroAdaLN, adaln_example, {"x": "BTF", "c": "BF"}, {"width": (32, 64)}, ADAM),
    "film": (FiLM, film_example, {"x": "BCHW", "c": "BF"}, {"width": (8, 16), "depth": (1, 2)}, ADAM),
    "fused_qkv": (Attention, attention_example, {"x": "BTF"}, {"width": (32, 64)}, MUON),
    "fused_qkv_adam": (Attention, attention_example, {"x": "BTF"}, {"width": (32, 64)}, ADAM),
    "separate_qkv": (lambda width: Attention(width, fused=False), attention_example, {"x": "BTF"},
                     {"width": (32, 64)}, MUON),
}
MAMBA = {"mamba": (Mamba, mamba_example, {"tokens": "BT"}, AXES, ADAM),       # a chunked in_proj
         "mamba_broadcast": (lambda width, depth: Mamba(width, depth, drive="broadcast"), mamba_example,
                             {"tokens": "BT"}, AXES, ADAM)}
SLICED = [name for name in CASES if name != "separate_qkv"] + ["mamba"]


@cache
def _graph(build, example, layouts, axes):
    """The two fused-QKV optimizers see one identical lowering."""
    return trace(build, example, None, dict(layouts), axes=dict(axes)).graph


@cache
def reported(name):
    """The case's derivation and its uniqueness report."""
    build, example, layouts, axes, optimizer = (CASES | MAMBA)[name]
    d = derive_for(_graph(build, example, tuple(layouts.items()), tuple(axes.items())), optimizer)
    return d, d.uniqueness()


def checked(report):
    """The report's choices, each solve's certificate and each choice's witness checked."""
    for s in report.solves:
        assert solve_verdict(s).startswith("ok")
        for t in s.tradeoffs:
            assert t.alternative[t.objective] < t.engine == s.call.solution[t.objective]
            assert t.alternative[t.partner] > s.call.solution[t.partner]
            assert t.gain is None or (not t.gain_unchecked and t.gain >= t.alternative[t.partner])
    return report.undetermined()


@pytest.mark.parametrize("name", SLICED)
def test_the_report_of_a_graph_with_a_sliced_parameter_reads_the_solve_that_returned_its_rules(name):
    """The parts check solves a copy of the graph split by the slices after the final solve returned: its solves, on
    the copies' variables, were taken for the final solve's (`capture` raised on the variables they lack). Every
    analysed solve is over the derivation's own parameters, none over a slice's copy."""
    d, report = reported(name)
    assert [s.param for s in sliced(d.graph) if s.reason is None] and report.solves
    for s in report.solves:
        ruled = {v for v in s.call.variables if v.kind in ("sigma", "mu")}
        assert {v.owner for v in ruled} == set(d.graph.params)
        assert all(s.call.solution[v] == getattr(d.scales[v.owner], v.kind).get(s.call.axis)
                   for v in ruled if isinstance(s.call.axis, str) and v in s.call.solution)
    named = {v for t in d.undetermined() for v in (t.objective, t.partner, *t.competitors, *t.comoving)}
    assert {v.owner for v in named} <= set(d.graph.params) | {op.output.name for op in d.graph.free_scales}


def test_the_report_of_mambas_chunked_in_proj_names_only_its_final_solve_and_both_forms_of_its_product_agree():
    """Mamba's choices (`Derivation.undetermined` raised on the parts check's variables) name only the final solve's
    variables, and the case's two equivalent forms of its product report the same choices."""
    d, report = reported("mamba")
    final = {v for s in report.solves for v in s.call.variables}
    found = d.undetermined()
    named = {v for t in found for v in (t.objective, t.partner, *t.competitors, *t.comoving)}
    assert found and named <= final
    assert sorted(map(str, found)) == sorted(map(str, reported("mamba_broadcast")[0].undetermined()))


ATTENTION = {"fused_qkv": {"qkv"}, "fused_qkv_adam": {"qkv"}, "separate_qkv": {"q", "k", "v"}}     # its projections


@pytest.mark.parametrize("name", ATTENTION)
def test_the_attention_choice_at_the_input_projection_is_reported(name):
    """Lowering the input projection's init is a choice (todo P0.10.3, wave 7 U) whose move reaches the attention
    projections."""
    _, report = reported(name)
    found = report.undetermined()
    at_input = [t for t in found if str(t.objective) == "sigma[inp.weight]"]
    moved = {v.owner.split(".")[0] for t in at_input for v in (t.partner, *t.competitors, *t.comoving)}
    assert at_input and moved & ATTENTION[name], [str(t) for t in found]


@pytest.mark.parametrize("name", ["film", *ATTENTION])
def test_what_the_report_calls_a_choice_is_one_by_its_certificate_and_says_when_its_witness_is_provisional(name):
    """Each solve's uniqueness certificate passes the exact checker, and each reported choice has a witness that
    lowers its pivot below the solve's point and raises its partner above it; the rendered choice says it is
    provisional exactly when that witness is not shown exact (`exact_at`)."""
    _, report = reported(name)
    found = checked(report)
    assert found
    assert [str(t) for t in found if ("provisional" in str(t)) != (t.exact is not True)] == []


INEXACT = pytest.mark.xfail(strict=True, raises=AssertionError, reason="the witness is a point of S, not exact: any "
                            "step along it leaves the softmax probs lazy (todo P0.10.3, wave 7 U)")


# film: the upper-typed rows it lost leave sigma[blocks.0.emb.weight] a choice whose witness is provisional
FILM_INEXACT = pytest.mark.xfail(strict=True, raises=AssertionError, reason="the emb / conv choice's witness is a point "
                                 "of S, not exact, since the bound types dropped the rows that fixed it (docs/todo.md: "
                                 "Film's emb / conv choice)")


@pytest.mark.parametrize("name", [pytest.param("film", marks=FILM_INEXACT),
                                  *(pytest.param(name, marks=INEXACT) for name in ATTENTION)])
def test_each_reported_choice_has_an_exact_witness(name):
    """Each reported choice's witness is exact and moves something, evaluated exactly (`exact_at`, `effects_at`: not
    the LP). An empty report fails outright (`pytest.fail`, not the xfail's AssertionError)."""
    _, report = reported(name)
    found = report.undetermined()
    if not found:
        pytest.fail("no choice is reported")
    assert [str(t) for t in found if t.exact is not True or not t.effects] == []


def test_a_parameter_no_gradient_reaches_has_no_gradient_effect():
    """A softmax's key bias has no gradient (`ParamResult.grad` None), at the solve's point and at a witness: the
    effects of a choice (`effects_at` raised on it) list the gradients that exist and move."""
    d, report = reported("separate_qkv")
    dead = {name for name, p in d.params.items() if p.grad is None}
    assert dead == {"k.bias"}
    found = report.undetermined()
    assert found
    for t in found:
        moved = {key[5:-1] for key in t.effects if key.startswith("grad[")}
        assert moved and not moved & dead


def test_the_report_of_neox_returns():
    """Its witnesses took a depth-first search over every alternative of 90 disjunctions (over 40 minutes, unfinished):
    a witness lies on the alternatives its float point already holds."""
    d = derive_for(trace(lambda width, depth: NeoX(width, depth, "separate"), neox_example, None, {"idx": "BT"},
                         axes=AXES).graph, ADAM)
    assert checked(d.uniqueness())
