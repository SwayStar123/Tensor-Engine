"""Cases of the suite's own harness, of the Lean-credit map's tooling and of the recorders' guards."""
from __future__ import annotations

import ast
import contextlib
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

from tensor_engine.claims import CLAIMS
from tensor_engine.tp import finite
from tensor_engine.torch_optim import EngineOptimizer
from tests import conftest
from tests.branch_coverage import BranchRecorder
from tests.plants import Plant, Refusal, raiser, refusals
from tests.tp_checks import record_muon
from tools import formalization_map as fm


def _configure(options: dict, platform: str = sys.platform):
    with mock.patch.object(sys, "platform", platform):
        conftest.pytest_configure(SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)))


def _collection(corpus: bool):
    item = SimpleNamespace(get_closest_marker=lambda name: corpus or None)
    with mock.patch.object(conftest, "missing_corpus_packages", lambda: ["absent"]), \
            mock.patch.object(conftest, "lean_required", lambda: True), mock.patch.object(conftest, "LAKE", None), \
            mock.patch.object(conftest, "needs_lean", lambda item: True):
        conftest.pytest_collection_finish(SimpleNamespace(items=[item]))


def _descendants():
    with mock.patch.object(conftest, "SMAPS", SimpleNamespace(exists=lambda: False)):
        return conftest.descendants_gib()


def _failed_watch():
    peak = object.__new__(conftest.TreePeak)
    peak.done, peak.thread, peak.failed = mock.Mock(), mock.Mock(), RuntimeError("the sampler died")
    return peak.stop()


def _stated() -> fm._StatedCalls:
    return fm._StatedCalls("module", {})


def _expression(text: str) -> ast.expr:
    return ast.parse(text, mode="eval").body


def _grid_without_uncredited_lines():
    golden = mock.MagicMock()
    golden.__truediv__.return_value.read_text.return_value = ""
    with mock.patch("tools.behaviour_dump.DERIVATION", golden), mock.patch("tests.derivation_grid.GRAPHS", ("g",)):
        return fm.grid_shares()


def _stale(published: str, credit: str):
    """``main --check`` against a fresh report "report" and credit text "credit"."""
    with mock.patch.object(sys, "argv", ["formalization_map", "--check"]), \
            mock.patch.object(fm, "report", lambda deps: ("report", frozenset())), \
            mock.patch.object(fm, "published", lambda: published), \
            mock.patch.object(fm, "credit_text", lambda total: "credit"), \
            mock.patch.object(fm, "CREDIT", mock.Mock(read_text=lambda **kwargs: credit)):
        fm.main()


EQUATION = fm.Conclusion(0, "Eq", "exact")


def _not_total(statements: dict):
    return fm.not_total(SimpleNamespace(theorems=lambda: ["T"]), statements)


def _unstamped():
    block = f"{fm.BEGIN}\nhand-written\n{fm.END}"
    with mock.patch.object(fm, "DOC", mock.Mock(read_text=lambda **kwargs: block)):
        return fm.published()


def _tree(status: str):
    with mock.patch.object(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=status)):
        fm.require_clean()


def _release_without_models():
    with mock.patch("experiments.demos.plan.VARIANTS", ()), mock.patch("tests.coverage_replica.MODELS", ()):
        return fm.release_rules()


def _report(one_sided=(), research=(), demoted: str = "rule"):
    """``report`` of one claim of area "a" bridged by a rule, its Lean dump's readers replaced."""
    claim = SimpleNamespace(name="claim")
    replaced = {"read_statements": {}, "total_claims": frozenset(), "roots": [], "read_deps": [],
                "read_model_roots": set(), "read_one_sided_roots": set(), "sidedness_mismatches": list(one_sided),
                "line_categories": {"TensorEngine.M": {1: "rule"}}, "file_areas": {}, "claim_reads": {}, "read_uses": None,
                "claim_bridge": ("rule", False), "_demoted": demoted,
                "totality_section": [], "model_statement_section": [], "flags": []}
    with mock.patch.multiple(fm, **{name: mock.Mock(return_value=value) for name, value in replaced.items()},
                             AREAS={"a": SimpleNamespace(CLAIMS=[claim])},
                             RESEARCH_AREA_REASONS=dict.fromkeys(research, "why")), \
            mock.patch.object(fm.claim_readers, "mentions", dict):
        return fm.report("deps")


def _lean(lake: str | None, returncode: int = 1):
    """``run_lean`` with ``lake`` found and Lean exiting ``returncode``, the dump being a file that exists."""
    ran = SimpleNamespace(returncode=returncode, stdout="", stderr="")
    with mock.patch.object(fm.shutil, "which", lambda name: lake), \
            mock.patch.object(subprocess, "run", lambda *args, **kwargs: ran), \
            mock.patch.object(fm, "file_areas", dict):
        fm.run_lean([], fm.ROOT / "pyproject.toml", None)


def _recorder(taken: bool):
    recorder = BranchRecorder([])
    with mock.patch.object(sys.monitoring, "use_tool_id", raiser(ValueError("in use"))) if taken else \
            contextlib.nullcontext():
        recorder.__enter__()
    recorder.__exit__()


def _trace(ratios: dict):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(finite, "finite_trace", lambda *args, **kwargs: {})
        record_muon(patch)
        return finite.finite_trace(None, None, None, None, {}, ratios)


def _direction(inside: bool):
    """A recorded `EngineOptimizer` step, taken inside a (replaced) finite trace or outside any."""
    def step(*args):
        return EngineOptimizer._direction(None, {"name": "w__0"}, {"t": 1}, None, None)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(EngineOptimizer, "_direction", lambda *args: None)
        patch.setattr(finite, "finite_trace", step)
        record_muon(patch)
        return finite.finite_trace(None, None, None, None, {}, {"width": 2}) if inside else step()


CASES = {
    "tools.formalization_map:use_category": Refusal(  # a claim theorem the dump does not locate
        lambda: fm.use_category(next(iter(CLAIMS.values())), "a", "c", SimpleNamespace(theorems={})), SystemExit),
    "tests.conftest:pytest_configure": (
        Refusal(lambda: _configure({"memory_budget": -1.0}), pytest.UsageError),
        Refusal(lambda: _configure({"dist": "loadfile"}, "darwin"), pytest.UsageError)),
    "tests.conftest:pytest_collection_finish": refusals(_collection, [(True,), (False,)], pytest.UsageError),
    "tests.conftest:descendants_gib": Refusal(_descendants, RuntimeError),
    "tests.conftest:TreePeak.stop": Refusal(_failed_watch, RuntimeError),
    "tools.formalization_map:_StatedCalls._special_cases":
        Refusal(lambda: _stated()._special_cases(_expression("names")), ValueError),
    "tools.formalization_map:_StatedCalls._entailment_claims": Plant(
        lambda: _stated()._entailment_claims(_expression("pairs")),
        lambda: _stated()._entailment_claims(_expression("((child, 'claim'),)")), raises=ValueError),
    "tools.formalization_map:_StatedCalls.visit_Call": Plant(
        lambda: _stated().visit_Call(_expression("per_op(family)")),
        lambda: _stated().visit_Call(_expression("per_op('family')")), raises=ValueError),
    "tools.formalization_map:grid_shares": Refusal(_grid_without_uncredited_lines, SystemExit),
    "tools.formalization_map:main": tuple(
        Plant(lambda a=a: _stale(*a), lambda: _stale("report", "credit"), raises=SystemExit)
        for a in (("other", "credit"), ("report", "other"))),
    "tools.formalization_map:not_total": (
        *(Plant(lambda a=a: _not_total(a), lambda: _not_total({"TensorEngine.T": ([], [EQUATION])}), raises=ValueError)
          for a in ({}, {"TensorEngine.T": ([], [])})),
        *(Plant(lambda a=a: _not_total({"TensorEngine.T": a}),
                lambda: _not_total({"TensorEngine.T": ([], [EQUATION])}), fired=lambda found: found is not None,
                silent=lambda found: found is None)
          for a in (([fm.Hypothesis("input", "h", (0,), "0 < x")], [EQUATION]),
                    ([], [fm.Conclusion(0, "LE.le", "upper")])))),
    "tools.formalization_map:published": Refusal(_unstamped, SystemExit),
    "tools.formalization_map:release_rules": Refusal(_release_without_models, SystemExit),
    "tools.formalization_map:report": tuple(
        Plant(lambda a=a: _report(**a), _report, raises=SystemExit)
        for a in ({"one_sided": ["claim"]}, {"research": ["a"]}, {"demoted": "conditional"})),
    "tools.formalization_map:require_clean":
        Plant(lambda: _tree(" M file\n"), lambda: _tree(""), raises=SystemExit),
    "tools.formalization_map:run_lean": tuple(
        Plant(lambda a=a: _lean(*a), lambda: _lean("lake", 0), raises=SystemExit) for a in ((None,), ("lake",))),
    "tools.formalization_map:uncredited_area_reason": Refusal(lambda: fm.uncredited_area_reason("none", []), ValueError),
    "tests.branch_coverage:BranchRecorder.__enter__":
        Plant(lambda: _recorder(True), lambda: _recorder(False), raises=RuntimeError),
    "tests.tp_checks:record_muon.<locals>.spied_trace":
        Plant(lambda: _trace({"depth": 2}), lambda: _trace({"width": 2}), raises=ValueError),
    "tests.tp_checks:record_muon.<locals>.spied_direction":
        Plant(lambda: _direction(False), lambda: _direction(True), raises=RuntimeError),
}
