"""Every check has a planted fault it fires on and a clean case it stays silent on (`tests/plants`).

A check is a function, method or property of `CHECK_MODULES` that returns a verdict (`VERDICT`; a bool verdict names
its polarity, `tensor_engine.checks`), takes `validate.Check`s to judge, or is named ``check...``; in `RENDERERS` also
every public function that raises (a rendering guard). Both runs must enter the check's own code (`sys.monitoring`), so
a plant that never reaches it fails; a fired reading must be a real bool (a NaN or a None is no fire); and the faults
of a check together leave it from every `raise` and `assert` of its own body. A module of `tensor_engine` or
`experiments` outside `CHECK_MODULES` defining a check must say why (`UNSCANNED`)."""
from __future__ import annotations

import __future__
import ast
import importlib
import inspect
import pathlib
import pkgutil
import re
import sys
import textwrap
from contextlib import contextmanager

import pytest

import tests.plants
from experiments.fuzz.mutants import Recovery
from tensor_engine.validate import CheckReading
from tests.plants import Plant, merged

CHECK_MODULES = (
    "tensor_engine.validate", "tensor_engine.verification", "tensor_engine.frontend", "tensor_engine.parameterization",
    "tensor_engine.codegen", "tensor_engine.torch_bridge", "tensor_engine.rules_data", "experiments.verdicts",
    "experiments.fuzz.gate", "experiments.fuzz.understate", "experiments.fuzz.mutants", "experiments.fuzz.controls",
    "experiments.fuzz.clocks", "experiments.release.coord", "experiments.release.collect", "tests.branch_coverage",
    "tests.primcheck_audit",
)
RENDERERS = ("tensor_engine.codegen", "tensor_engine.torch_bridge", "tensor_engine.rules_data",
             "tensor_engine.parameterization")
VERDICT = re.compile(r"\b(Fired|Passed|CheckReading|Check|ModuleConformance|Recovery|Finding|Verdict|Verification)\b"
                     r"|^(str|Exception) \| None$")
NAMED = re.compile(r"^_?check")
GUARDS = (ast.Raise, ast.Assert)
# modules defining checks this registry does not reach: why
DERIVATION_GUARD = "the engine refusing its own derivation, tested where it derives; not registered yet (todo)"
ADVICE = "lint findings: advice to the user, not a check"
NAME = "its str | None is a name, not a failure"
SCRIPT = "an experiment script's own preflight or report; not yet registered (todo)"
UNSCANNED: dict[str, str] = {
    **dict.fromkeys(("tensor_engine.along", "tensor_engine.backward_scale", "tensor_engine.calculus",
                     "tensor_engine.compounding", "tensor_engine.fixpoint", "tensor_engine.onset",
                     "tensor_engine.parts",
                     "tensor_engine.primitives.__init__", "tensor_engine.primitives.base",
                     "tensor_engine.primitives.position_reduce", "tensor_engine.provenance", "tensor_engine.roles",
                     "tensor_engine.solve", "tensor_engine.structural", "tensor_engine.tangent",
                     "tensor_engine.tp.compare", "tensor_engine.tp.program", "tensor_engine.tp.tape"),
                    DERIVATION_GUARD),
    **dict.fromkeys(("tensor_engine.linting", "tensor_engine.precision.lint"), ADVICE),
    **dict.fromkeys(("tensor_engine.fused_reference", "tensor_engine.fx_ops"), NAME),
    **dict.fromkeys(("experiments.coord_check_axes", "experiments.coupled_optimum", "experiments.coupled_widths",
                     "experiments.demos.kappa_check", "experiments.frontier_check", "experiments.frontier_mhc_depth",
                     "experiments.fuzz.graphs", "experiments.fuzz.optimum", "experiments.fuzz.run",
                     "experiments.hdit_jupiter.pin", "experiments.hdit_jupiter.stage", "experiments.hdit_transfer",
                     "experiments.hf_pergroup", "experiments.hf_transfer", "experiments.p37_checks",
                     "experiments.precision_lint", "experiments.precision_stagnation", "experiments.tp_engine_check",
                     "experiments.xarch_coord_check"), SCRIPT),
}

# found by the rules above but deciding nothing: why
NOT_CHECKS: dict[str, str] = {
    "tensor_engine.frontend:stack_block": "the stack block a path belongs to, or None",
    "tensor_engine.frontend:_Builder.stack_of": "the stack a node belongs to, or None",
    "tensor_engine.frontend:_Builder.shared_source": "the layout tensor whose gradient several consumers sum, or None",
    "tensor_engine.frontend:_Builder.added_table": "the fixed table added on the way to a tensor, or None",
    "tensor_engine.parameterization:Gauge.multiplier": "abstract: its only raise is NotImplementedError",
    "tensor_engine.validate:n_tests": "counts a gate's tests",
    "tensor_engine.validate:measured": "the measured (quantity, name) pairs; `ConformanceCase.measure` decides",
    "tensor_engine.validate:Check.side": "the side a gate is open on, a label of the check",
    "tensor_engine.validate:ShippedModel.surrogate": "None by construction: a shipped model's loss is the user's",
}

PLANTS: dict[str, Plant] = merged(*(importlib.import_module(f"tests.plants.{info.name}").PLANTS
                                    for info in pkgutil.iter_modules(tests.plants.__path__)))


def _annotation(f, name: str | None = None) -> str:
    signature = inspect.signature(f)
    found = signature.return_annotation if name is None else signature.parameters[name].annotation
    return found if isinstance(found, str) else getattr(found, "__name__", "")


def _raises(f) -> bool:
    return any(isinstance(node, GUARDS) for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f)))))


def _is_check(module: str, qualname: str, f) -> bool:
    name = qualname.rpartition(".")[2]
    if NAMED.match(name):
        return True
    if name.startswith("_"):
        return False
    return (bool(VERDICT.search(_annotation(f))) or any(re.search(r"\bCheck\b", _annotation(f, p))
                                                         for p in inspect.signature(f).parameters)
            or module in RENDERERS and _raises(f))


def _members(module: str):
    """(qualname, function) of every function and method defined in ``module``."""
    for name, obj in vars(importlib.import_module(module)).items():
        if getattr(obj, "__module__", None) != module:
            continue
        if inspect.isclass(obj):
            yield from ((f"{name}.{attr}", f) for attr, member in vars(obj).items()
                        if inspect.isfunction(f := inspect.unwrap(getattr(member, "fget", None)
                                                                  or getattr(member, "__func__", member))))
        elif inspect.isfunction(inspect.unwrap(obj)):
            yield name, inspect.unwrap(obj)


def discovered() -> dict[str, object]:
    return {f"{module}:{qualname}": f for module in CHECK_MODULES for qualname, f in _members(module)
            if _is_check(module, qualname, f)}


def reading(verdict, annotation: str) -> bool:
    """Whether ``verdict``, returned under ``annotation``, is a fire, by its type."""
    if annotation in ("Fired", "Passed"):
        if type(verdict) is not bool:
            raise TypeError(f"a {annotation} verdict is a {type(verdict).__name__}, not a bool")
        return verdict is (annotation == "Fired")
    match verdict:
        case CheckReading():
            return bool(verdict.refuted)
        case Recovery():
            return verdict.outcome == "recovered"
        case None:
            return False
        case str() if verdict:
            return True
        case BaseException():
            return True
        case list() | tuple() if all(isinstance(item, str) for item in verdict):
            return bool(verdict)
    raise TypeError(f"no reading for a {type(verdict).__name__} verdict: give its plant a `fired`")


@contextmanager
def entered(code):
    """A list that gains an entry each time ``code`` starts running."""
    mon, calls = sys.monitoring, []
    tool = next(t for t in range(6) if mon.get_tool(t) is None)
    mon.use_tool_id(tool, "plants")
    try:
        mon.register_callback(tool, mon.events.PY_START, lambda c, offset: calls.append(offset) if c is code else None)
        mon.set_local_events(tool, code, mon.events.PY_START)
        yield calls
    finally:
        mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.free_tool_id(tool)


def raise_sites(check) -> dict[int, int]:
    """Every source line of a `raise` or `assert` in ``check``'s own body: the line it starts on."""
    lines, first = inspect.getsourcelines(check)
    return {line: node.lineno + first - 1 for node in ast.walk(ast.parse(textwrap.dedent("".join(lines))))
            if isinstance(node, GUARDS) for line in range(node.lineno + first - 1, node.end_lineno + first)}


def _site(check, error: BaseException) -> int | None:
    """The raise of ``check``'s own that ``error`` left it from (None: from a callee)."""
    tb, line = error.__traceback__, None
    while tb is not None:
        if tb.tb_frame.f_code is check.__code__:
            line = tb.tb_lineno
        tb = tb.tb_next
    return raise_sites(check).get(line)


def _run(check, case) -> tuple[object, BaseException | None]:
    with entered(check.__code__) as calls:
        try:
            verdict, error = case(), None
        except BaseException as exc:   # judged by `problems`
            verdict, error = None, exc
    if not calls:
        raise AssertionError(f"{case.__name__} never entered the check")
    return verdict, error


def problems(check, plant: Plant) -> tuple[list[str], int | None]:
    """What is wrong with ``plant`` as ``check``'s plant (empty when its fault fires and its clean case is silent), and
    the raise of ``check``'s own its fault left from."""
    found, site = [], None
    for case, fire in ((plant.fault, True), (plant.clean, False)):
        try:
            verdict, error = _run(check, case)
        except AssertionError as exc:
            found.append(str(exc))
            continue
        if plant.raises is not None:
            if fire and not isinstance(error, plant.raises):
                found.append(f"fault did not raise {plant.raises.__name__} (raised {error!r})")
            elif fire:
                site = _site(check, error)
            if not fire and error is not None:
                found.append(f"clean case raised {error!r}")
            continue
        if error is not None:
            found.append(f"{'fault' if fire else 'clean case'} raised {error!r}")
            continue
        fired = plant.fired(verdict) if plant.fired else reading(verdict, _annotation(check))
        if type(fired) is not bool:
            found.append(f"fired reading is a {type(fired).__name__}, not a bool")
        elif fired is not fire:
            found.append(f"{'fault stayed silent' if fire else 'clean case fired'}: {verdict!r}"[:500])
        elif not fire and isinstance(verdict, CheckReading) and not verdict.confirmed:
            found.append(f"clean reading not confirmed: {verdict!r}"[:500])
    return found, site


def plants_of(key: str) -> tuple[Plant, ...]:
    return PLANTS[key] if isinstance(PLANTS[key], tuple) else (PLANTS[key],)


def check_problems(check, plants: tuple[Plant, ...]) -> list[str]:
    """Every plant's problems, and the raises and asserts of ``check``'s own body no fault leaves it from."""
    found, reached = [], set()
    for plant in plants:
        wrong, site = problems(check, plant)
        found += wrong
        reached.add(site)
    if unplanted := sorted(set(raise_sites(check).values()) - reached):
        found.append(f"raises and asserts at lines {unplanted} of {inspect.getsourcefile(check)} have no planted fault")
    return found


def test_every_check_has_a_plant_and_every_plant_a_check():
    checks = discovered().keys() - NOT_CHECKS.keys()
    assert not (missing := sorted(checks - PLANTS.keys())), f"{len(missing)} checks without a plant: {missing}"
    assert not (stale := sorted(PLANTS.keys() - checks)), f"plants of no check: {stale}"


def test_every_exclusion_is_a_found_check_without_a_plant():
    assert NOT_CHECKS.keys() <= discovered().keys() and not NOT_CHECKS.keys() & PLANTS.keys()


def test_every_check_module_has_a_check_and_reads_annotations_as_written():
    """A module without postponed annotations reads `Fired` as bool, and its bool verdicts would escape."""
    assert {key.partition(":")[0] for key in discovered()} == set(CHECK_MODULES)
    assert all(importlib.import_module(module).annotations is __future__.annotations for module in CHECK_MODULES)


def _defines_a_check(path) -> bool:
    """Whether the module source at ``path`` defines, at module or class level, a function `_is_check` would find."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    defs = [node for top in tree.body for node in (top.body if isinstance(top, ast.ClassDef) else [top])
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def judges(node) -> bool:
        return any(arg.annotation is not None and re.search(r"\bCheck\b", ast.unparse(arg.annotation))
                   for arg in node.args.args + node.args.kwonlyargs)
    return any(NAMED.match(node.name) or not node.name.startswith("_") and (
        node.returns is not None and VERDICT.search(ast.unparse(node.returns)) or judges(node)) for node in defs)


def test_every_module_defining_a_check_is_scanned_or_says_why():
    root = pathlib.Path(__file__).resolve().parents[1]
    found = {".".join(path.relative_to(root).with_suffix("").parts) for package in ("tensor_engine", "experiments")
             for path in (root / package).rglob("*.py") if _defines_a_check(path)}
    assert not (unlisted := sorted(found - set(CHECK_MODULES) - UNSCANNED.keys())), unlisted
    assert UNSCANNED.keys() <= found - set(CHECK_MODULES)


@pytest.mark.parametrize("key", [pytest.param(key, marks=[pytest.mark.slow] * any(p.slow for p in plants_of(key)))
                                 for key in sorted(PLANTS)])
def test_the_plants_fire_and_the_clean_cases_are_silent(key):
    assert not (found := check_problems(discovered()[key], plants_of(key))), found


def _sign(x: float) -> str | None:
    return "negative" if not x >= 0 else None


def _guard(x: float) -> None:
    if x < 0:
        raise ValueError("negative")
    if x > 1:
        raise ValueError("above one")


def test_the_harness_fails_a_plant_that_never_reaches_its_check_or_never_fires():
    """Negative controls of `check_problems`: each broken plant is reported, a working one is not."""
    assert check_problems(_sign, (Plant(lambda: _sign(-1.0), lambda: _sign(1.0)),)) == []
    assert check_problems(_sign, (Plant(lambda: _sign(float("nan")), lambda: _sign(0.0)),)) == []
    for broken in (Plant(lambda: "negative", lambda: _sign(1.0)),        # never reaches the check
                   Plant(lambda: _sign(1.0), lambda: _sign(1.0)),         # fault silent
                   Plant(lambda: _sign(-1.0), lambda: _sign(-1.0)),       # clean case fires
                   Plant(lambda: _sign(-1.0), lambda: _sign(1.0), fired=lambda v: float("nan")),
                   Plant(lambda: _sign(-1.0), lambda: _sign(1.0), raises=ValueError)):
        assert check_problems(_sign, (broken,)), broken


def test_the_harness_fails_a_guard_whose_faults_miss_one_of_its_raises():
    below, above = (Plant(lambda x=x: _guard(x), lambda: _guard(0.5), raises=ValueError) for x in (-1.0, 2.0))
    assert check_problems(_guard, (below, above)) == []
    assert "have no planted fault" in check_problems(_guard, (below,))[0]
