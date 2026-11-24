"""Every check has a planted fault it fires on and a clean case it stays silent on (`tests/plants`).

A check is a function or method of `CHECK_MODULES` that returns a verdict (`VERDICT`; a bool verdict names its
polarity, `tensor_engine.checks`), takes `validate.Check`s to judge, or is named ``check...``; in `RENDERERS` also every
public function that raises (a rendering guard). Both runs
must enter the check's own code (`sys.monitoring`), so a plant that never reaches it fails, and a fired reading must be
a real bool (a NaN or a None is no fire)."""
from __future__ import annotations

import ast
import importlib
import inspect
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

# found by the rules above but deciding nothing: why
NOT_CHECKS: dict[str, str] = {
    "tensor_engine.frontend:stack_block": "the stack block a path belongs to, or None",
    "tensor_engine.frontend:_Builder.stack_of": "the stack a node belongs to, or None",
    "tensor_engine.frontend:_Builder.shared_source": "the layout tensor whose gradient several consumers sum, or None",
    "tensor_engine.frontend:_Builder.added_table": "the fixed table added on the way to a tensor, or None",
    "tensor_engine.parameterization:Gauge.multiplier": "abstract: its only raise is NotImplementedError",
    "tensor_engine.validate:n_tests": "counts a gate's tests",
    "tensor_engine.validate:measured": "the measured (quantity, name) pairs; `ConformanceCase.measure` decides",
    "tensor_engine.validate:ShippedModel.surrogate": "None by construction: a shipped model's loss is the user's",
}

PLANTS: dict[str, Plant] = merged(*(importlib.import_module(f"tests.plants.{info.name}").PLANTS
                                    for info in pkgutil.iter_modules(tests.plants.__path__)))


def _annotation(f, name: str | None = None) -> str:
    signature = inspect.signature(f)
    found = signature.return_annotation if name is None else signature.parameters[name].annotation
    return found if isinstance(found, str) else getattr(found, "__name__", "")


def _raises(f) -> bool:
    return any(isinstance(node, ast.Raise) for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f)))))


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
            yield from ((f"{name}.{attr}", inspect.unwrap(f)) for attr, f in vars(obj).items()
                        if inspect.isfunction(inspect.unwrap(f)))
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
        case str() | BaseException():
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
    """Every source line of a `raise` in ``check``'s own body: the line its raise starts on."""
    lines, first = inspect.getsourcelines(check)
    return {line: node.lineno + first - 1 for node in ast.walk(ast.parse(textwrap.dedent("".join(lines))))
            if isinstance(node, ast.Raise) for line in range(node.lineno + first - 1, node.end_lineno + first)}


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
    """Every plant's problems; a guard's faults (``raises``) must also reach every raise of its own body."""
    found, reached = [], set()
    for plant in plants:
        wrong, site = problems(check, plant)
        found += wrong
        reached.add(site)
    if any(plant.raises for plant in plants) and (unplanted := sorted(set(raise_sites(check).values()) - reached)):
        found.append(f"raises at lines {unplanted} of {inspect.getsourcefile(check)} have no planted fault")
    return found


def test_every_check_has_a_plant_and_every_plant_a_check():
    checks = discovered().keys() - NOT_CHECKS.keys()
    assert not (missing := sorted(checks - PLANTS.keys())), f"{len(missing)} checks without a plant: {missing}"
    assert not (stale := sorted(PLANTS.keys() - checks)), f"plants of no check: {stale}"


def test_every_exclusion_is_a_found_check_without_a_plant():
    assert NOT_CHECKS.keys() <= discovered().keys() and not NOT_CHECKS.keys() & PLANTS.keys()


def test_every_check_module_has_a_check():
    assert {key.partition(":")[0] for key in discovered()} == set(CHECK_MODULES)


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
