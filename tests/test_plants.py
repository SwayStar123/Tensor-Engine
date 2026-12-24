"""Every def that decides is a soundness guard with planted faults and clean cases, unless it is marked a refusal
(`checks.refusal`, saying why its silence cannot let through a wrong coefficient, baked extent or verification level):
then a test driving it suffices (`tests/plants`). A missing mark keeps a def a guard, so it cannot drop protection.

The deciding defs are found in the source of every module of `SOURCES` (`ast`, at any depth, private ones included): a
def whose own body raises a refusal (`Found.refusal_sites`: any raised value but a programming error) or, in the
engine, asserts (a test-side assert is its test failing, not a silence); a def
whose return annotation names a verdict (`VERDICT`; a bool verdict names its polarity and a record is `Record`) or that
takes `validate.Check`s to judge; in `LAYER`, where every def states its return type, every def returning ``bool``; a
def or lambda named check / checked / verify... (a helper deciding through its return, a None or a violation list
included); and every def nested in a deciding one whose own body raises or asserts (its guards are the outer one's,
and so is its mark), except direct replies with registered guarantees (`proved`). A helper whose return is the whole
condition of a caller's refusal is planted through that caller: its every raise needs a fault.

A case passes only through the watched call: its verdict is what the def's outermost call returned, read from a copy
taken as it returned, and its exception what unwound from that call; a raise or assert is credited only to the call
whose own frame raised it there. A guard's clean reading must be silent (a `CheckReading` confirmed) and a fired
reading a real bool; a verdict guard needs a fault that fires by its verdict, and its faults together must leave it
from every raise and assert of its own body. A refusal's drivers must each refuse (raise their refusal from its call,
or return a fired verdict) and together leave it from every refusal raise of its own body: the gate executes them, so
every such raise is executed by a test asserting it."""
from __future__ import annotations

import ast
import copy
import dis
import importlib
import inspect
import pkgutil
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pytest

import tests.plants
from tensor_engine import core
from tensor_engine.checks import Record, refusal
from tensor_engine.validate import CheckReading
from tests.plants import Plant, Refusal, merged

ROOT = Path(__file__).resolve().parents[1]
# the shipped engine, and the test-side audits that guard it
SOURCES = ("tensor_engine", "tests/conftest.py", "tests/branch_coverage.py", "tests/primcheck_audit.py",
           "tests/tp_checks.py", "tests/copy_deviation_audit.py", "tests/scan_gaps.py",
           "tests/ray_restriction_audit.py", "tests/premise_audit.py", "tools/formalization_map.py")
LAYER = ("tensor_engine.validate", "tensor_engine.verification", "tests.branch_coverage", "tests.primcheck_audit")
NAMED = re.compile(r"(^|_)(checks?|checked|verify\w*)(_|$)")
VERDICT = re.compile(r"\b(Fired|Passed|Record|CheckReading|Check|ModuleConformance|Finding|Verdict|"
                     r"Verification)\b"
                     r"|^((str|Exception) \| None|None \| (str|Exception)|Optional\[(str|Exception)\])$")
# builtins a raise of which signals a programming error, not a refusal; every other raised value refuses
PROGRAMMING_ERRORS = frozenset({"NotImplementedError", "TypeError", "KeyError", "AttributeError", "IndexError",
                                "StopIteration", "AssertionError", "NameError", "ImportError", "ModuleNotFoundError",
                                "OSError", "FileNotFoundError", "RecursionError", "LookupError"})
GUARDS = (ast.Raise, ast.Assert)

# found defs needing no case of their own: why (an area module adds its own `NOT_CHECKS`)
NOT_CHECKS: dict[str, str] = {
    "tensor_engine.claims.lean_credit:side": "the side a claim's Lean conclusion pins, or None (undeclared)",
    "tensor_engine.frontend:stack_block": "the stack block a path belongs to, or None",
    "tensor_engine.frontend:_Builder.stack_of": "the stack a node belongs to, or None",
    "tensor_engine.frontend:_Builder.shared_source": "the layout tensor whose gradient several consumers sum, or None",
    "tensor_engine.frontend:_Builder.added_table": "the fixed table added on the way to a tensor, or None",
    "tensor_engine.validate:n_tests": "counts a gate's tests",
    "tensor_engine.validate:measured": "the measured (quantity, name) pairs; `ConformanceCase.measure` decides",
    "tensor_engine.validate:Check.side": "the side a gate is open on, a label of the check",
    "tensor_engine.validate:ShippedModel.surrogate": "None by construction: a shipped model's loss is the user's",
}

AREAS = [importlib.import_module(f"tests.plants.{info.name}") for info in pkgutil.iter_modules(tests.plants.__path__)]
CASES: dict[str, tuple[Plant | Refusal, ...]] = merged(*(area.CASES for area in AREAS))
PLANTS: dict[str, tuple[Plant, ...]] = {key: cases for key, cases in CASES.items() if isinstance(cases[0], Plant)}
REFUSALS: dict[str, tuple[Refusal, ...]] = {key: cases for key, cases in CASES.items() if isinstance(cases[0], Refusal)}
NOT_CHECKS |= {key: why for area in AREAS for key, why in getattr(area, "NOT_CHECKS", {}).items()}


@dataclass(frozen=True)
class Found:
    """A def or lambda in ``module``'s source: ``qualname`` as its key reads it, ``code_name`` its code object's
    qualname, ``first`` its code's first line (a decorator's, if any)."""
    module: str
    path: Path
    qualname: str
    code_name: str
    first: int
    node: ast.AST = field(compare=False)

    @property
    def key(self) -> str:
        return f"{self.module}:{self.qualname}"

    @property
    def annotation(self) -> str:
        returns = getattr(self.node, "returns", None)
        return "" if returns is None else ast.unparse(returns)

    def own(self) -> Iterator[ast.AST]:
        """The nodes of its own body (nested defs are their own)."""
        def walk(node):
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                    yield child
                    yield from walk(child)
        return walk(self.node)

    def sites(self) -> dict[int, int]:
        """Every line of a raise or assert of its own body: the line it starts on."""
        return {line: node.lineno for node in self.own() if isinstance(node, GUARDS)
                for line in range(node.lineno, node.end_lineno + 1)}

    def refusal_sites(self) -> dict[int, int]:
        """Every line of a raise of a refusal of its own body (any raised value but a programming error,
        `PROGRAMMING_ERRORS`, so an error built by a helper or held in a variable counts): the line it starts on."""
        return {line: node.lineno for node in self.own() if isinstance(node, ast.Raise) and node.exc is not None
                and _raised_name(node.exc) not in PROGRAMMING_ERRORS for line in range(node.lineno, node.end_lineno + 1)}

    def raised(self) -> frozenset[str]:
        """The names its own body raises."""
        return frozenset(_raised_name(node.exc) for node in self.own() if isinstance(node, ast.Raise) and node.exc)

    def caught_outside(self) -> frozenset[str]:
        """The exceptions an enclosing def's own body catches by name (none for a def not nested in one)."""
        outer, _, _ = self.qualname.rpartition(".<locals>.")
        if (enclosing := keyed().get(f"{self.module}:{outer}")) is None:
            return frozenset()
        return frozenset(_raised_name(node.type) for node in enclosing.own()
                         if isinstance(node, ast.ExceptHandler) and node.type is not None)

    def judges(self) -> bool:
        """Whether a parameter takes `validate.Check`s."""
        args = getattr(self.node, "args", None)
        return args is not None and any(arg.annotation is not None and re.search(r"\bCheck\b", ast.unparse(
            arg.annotation)) for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                                    if arg is not None)

    def decides(self) -> bool:
        name = self.qualname.rpartition(".")[2]
        asserts = self.module.split(".")[0] == "tensor_engine" and any(isinstance(n, ast.Assert) for n in self.own())
        return bool(self.refusal_sites() or asserts
                    or NAMED.search(name) or VERDICT.search(self.annotation) or self.judges()
                    or self.module in LAYER and self.annotation == "bool")

    def why_harmless(self) -> str | None:
        """Its `checks.refusal` mark's reason (None: unmarked, a guard)."""
        for decorator in getattr(self.node, "decorator_list", ()):
            match decorator:
                case ast.Call(func=ast.Name(id="refusal") | ast.Attribute(attr="refusal"),
                              args=[ast.Constant(value=str() as why)]) if why.strip():
                    return why
        return None


def _module(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _defs(path: Path) -> Iterator[Found]:
    """Every def of ``path``, and every lambda assigned to a ``check...`` name, at any depth."""
    module = _module(path)

    def walk(node, prefix: str):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from walk(child, f"{prefix}{child.name}.")
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = child.decorator_list[0].lineno if child.decorator_list else child.lineno
                yield Found(module, path, prefix + child.name, prefix + child.name, first, child)
                yield from walk(child, f"{prefix}{child.name}.<locals>.")
            elif isinstance(child, (ast.Assign, ast.AnnAssign)) and isinstance(child.value, ast.Lambda):
                targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                for name in (t.id for t in targets if isinstance(t, ast.Name) and NAMED.search(t.id)):
                    yield Found(module, path, prefix + name, prefix + "<lambda>", child.value.lineno, child.value)
            else:
                yield from walk(child, prefix)
    yield from walk(ast.parse(path.read_text(encoding="utf-8")), "")


def _paths() -> list[Path]:
    return sorted(path for source in SOURCES
                  for path in ((ROOT / source).rglob("*.py") if (ROOT / source).is_dir() else [ROOT / source]))


def _raised_name(exc) -> str | None:
    exc = exc.func if isinstance(exc, ast.Call) else exc
    return exc.id if isinstance(exc, ast.Name) else getattr(exc, "attr", None)


@cache
def defs() -> tuple[Found, ...]:
    return tuple(found for path in _paths() for found in _defs(path))


@cache
def keyed() -> dict[str, Found]:
    return {found.key: found for found in defs()}


def _inside(found: Found, outer: Found) -> bool:
    return found.module == outer.module and found.qualname.startswith(f"{outer.qualname}.<locals>.")


@cache
def discovered() -> dict[str, Found]:
    """The deciding defs, and every def nested in one whose own body raises or asserts."""
    deciding = [found for found in defs() if found.decides()]
    return {found.key: found for found in deciding} | {found.key: found for found in defs() if found.sites() and any(
        _inside(found, outer) for outer in deciding)}


def harmless(found: Found) -> str | None:
    """Why ``found`` is a refusal: its own mark, else (not deciding on its own) its innermost enclosing def's."""
    if found.why_harmless() or found.decides():
        return found.why_harmless()
    outer, _, _ = found.qualname.rpartition(".<locals>.")
    return harmless(keyed()[f"{found.module}:{outer}"]) if outer else None


@cache
def guards() -> dict[str, Found]:
    """The deciding defs not marked refusals."""
    return {key: found for key, found in discovered().items() if harmless(found) is None}


@cache
def refusals() -> dict[str, Found]:
    """The deciding defs marked refusals (`checks.refusal`)."""
    return {key: found for key, found in discovered().items() if harmless(found) is not None}


def _op(text: ast.AST) -> str | None:
    """The op a request's text names by a literal: a whole ``" ".join`` item or string, else a literal's first word
    that whitespace in that literal ends (a string, an f-string's first part, a sum's left side)."""
    match text:
        case ast.Call(func=ast.Attribute(value=ast.Constant(value=" "), attr="join"),
                      args=[ast.List(elts=[first, *_])]):
            return first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else _op(first)
        case ast.Constant(value=str() as value) if not value[:1].isspace() and len(value.split(maxsplit=1)) == 1:
            return value
        case ast.BinOp(op=ast.Add(), left=left):
            text = left
    match text:
        case ast.Constant(value=str() as value) | ast.JoinedStr(values=[ast.Constant(value=str() as value), *_]):
            op = (value.split(maxsplit=1) or [""])[0]
            return op if op and value.startswith(op) and value[len(op):len(op) + 1].isspace() else None
    return None


def _asks(node: ast.AST, module: str) -> bool:
    """Whether ``node`` is a call of `core.ask` (``core.ask(...)``; in `tensor_engine.core`, ``ask(...)``)."""
    return isinstance(node, ast.Call) and bool(node.args) and (
        isinstance(node.func, ast.Attribute) and node.func.attr == "ask" and getattr(node.func.value, "id", "") ==
        "core" or getattr(node.func, "id", "") == "ask" and module == "tensor_engine.core")


def requested(found: Found) -> frozenset[str] | None:
    """The ops of the core requests its own body makes (`core.ask`); None where a request's op is not a literal."""
    nodes = list(found.own())
    bound = [(target.id, node) for node in nodes if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign))
             for target in getattr(node, "targets", [getattr(node, "target", None)]) if isinstance(target, ast.Name)]
    once = {name: node.value for name, node in bound if isinstance(node, ast.Assign)
            and [n for n, _ in bound].count(name) == 1}       # a name bound twice is not read
    texts = [node.args[0] for node in nodes if _asks(node, found.module)]
    ops = [_op(once.get(text.id) if isinstance(text, ast.Name) else text) for text in texts]
    return None if None in ops else frozenset(ops)


DECODERS = frozenset({"_truth", "_ray", "decode"})     # `core`'s readers of a reply, nothing else


def _the_reply(value: ast.AST | None, module: str) -> bool:
    """Whether a returned value is a core reply as it came: the request itself or a `core` decoder of it alone."""
    decoded = isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in DECODERS \
        and getattr(value.func.value, "id", "") == "core" and len(value.args) == 1 and not value.keywords
    return _asks(value, module) or decoded and _asks(value.args[0], module)


def proved(found: Found) -> bool:
    """A direct reply with no local judgment is exempt if the op has registered guarantees.
    Only the properties stated by the theorems in `core.proved` are proved."""
    ops, returns = requested(found), [node for node in found.own() if isinstance(node, ast.Return)]
    body = getattr(found.node, "body", None)
    ends = isinstance(body, list) and isinstance(body[-1], ast.Return)      # no path falls off its end
    return bool(ops) and ops <= core.proved().keys() and not found.sites() and ends and all(
        _the_reply(node.value, found.module) for node in returns)


def _codes(obj, seen: set) -> Iterator:
    """Every code object reachable from ``obj`` (a module, class, function or code), nested ones included."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if inspect.iscode(obj):
        yield obj
        for const in obj.co_consts:
            yield from _codes(const, seen)
    elif inspect.ismodule(obj) or inspect.isclass(obj):
        for value in vars(obj).values():
            if not inspect.ismodule(value):
                yield from _codes(value, seen)
    else:
        for name in ("__wrapped__", "__func__", "fget", "fset", "func", "__code__"):
            if (inner := getattr(obj, name, None)) is not None and not inspect.ismodule(inner):
                yield from _codes(inner, seen)


def code_of(found: Found):
    """The code object ``found`` compiles to in its imported module."""
    for code in _codes(importlib.import_module(found.module), set()):
        if (code.co_qualname, code.co_firstlineno) == (found.code_name, found.first) \
                and Path(code.co_filename).resolve() == found.path.resolve():
            return code
    raise LookupError(f"{found.key}: no code object at line {found.first}")


class Uncopyable:
    """A return `copy.deepcopy` refused: its reading cannot be taken at return time."""

    def __init__(self, error: Exception):
        self.error = error


@dataclass
class Outcome:
    """One outermost call: "return" or "unwind", the value it returned or the exception it left with, a deep copy of a
    returned value taken as it returned, and the raise instructions its code ran during it (recursive calls included):
    (exception, line)."""
    kind: str
    value: object
    snapshot: object
    raised: list


class Watch:
    """The outermost calls of one code object, each one's `Outcome`."""

    def __init__(self, code):
        self.code, self.depth, self.outcomes, self.raised = code, 0, [], []
        self.lines = {i.offset: (i.opname, i.positions.lineno) for i in dis.get_instructions(code)}

    def start(self, code, offset):
        if code is self.code:
            self.depth += 1
            if self.depth == 1:
                self.raised = []

    def end(self, kind: str):
        def ended(code, offset, value):
            if code is self.code:
                self.depth -= 1
                if self.depth == 0:
                    self.outcomes.append(Outcome(kind, value, _snapshot(value) if kind == "return" else value,
                                                 self.raised))
        return ended

    def raised_at(self, code, offset, exception):
        if code is self.code and self.depth and self.lines.get(offset, ("",))[0] == "RAISE_VARARGS":
            self.raised.append((exception, self.lines[offset][1]))


def _snapshot(value):
    try:
        return copy.deepcopy(value)
    except Exception as exc:    # judged by `problems`
        return Uncopyable(exc)


def _site(outcome: Outcome) -> int | None:
    """The line of the call's own raise instruction its exception left from first (None: from a callee)."""
    return next((line for raised, line in outcome.raised if raised is outcome.value), None)


@contextmanager
def watched(code) -> Iterator[Watch]:
    mon, watch = sys.monitoring, Watch(code)
    events = mon.events
    tool = next((t for t in range(6) if mon.get_tool(t) is None), None)
    if tool is None:
        raise RuntimeError("every sys.monitoring tool id is in use: the plants cannot watch a call")
    callbacks = {events.PY_START: watch.start, events.PY_RETURN: watch.end("return"),
                 events.PY_UNWIND: watch.end("unwind"), events.RAISE: watch.raised_at,
                 events.RERAISE: watch.raised_at}
    mon.use_tool_id(tool, "plants")
    try:
        for event, callback in callbacks.items():
            mon.register_callback(tool, event, callback)
        mon.set_local_events(tool, code, events.PY_START | events.PY_RETURN)
        mon.set_events(tool, events.PY_UNWIND | events.RAISE | events.RERAISE)
        yield watch
    finally:
        mon.set_events(tool, 0)
        mon.set_local_events(tool, code, 0)
        for event in callbacks:
            mon.register_callback(tool, event, None)
        mon.free_tool_id(tool)


def reading(verdict, annotation: str) -> bool:
    """Whether ``verdict``, returned under ``annotation``, is a fire, by its type."""
    if annotation in ("Fired", "Passed"):
        if type(verdict) is not bool:
            raise TypeError(f"a {annotation} verdict is a {type(verdict).__name__}, not a bool")
        return verdict is (annotation == "Fired")
    if annotation == "bool":
        raise TypeError("a bool verdict names its polarity: annotate it Fired or Passed")
    match verdict:
        case CheckReading():
            return bool(verdict.refuted)
        case None:
            return False
        case str() if verdict:
            return True
        case BaseException():
            return True
        case list() | tuple() if all(isinstance(item, str) for item in verdict):
            return bool(verdict)
    raise TypeError(f"no reading for a {type(verdict).__name__} verdict: give its plant a `fired`")


def _read(plant: Plant, verdict, annotation: str, fire: bool) -> bool:
    """The fault's reading is whether it fired; the clean case's whether it is silent. A plant's reader only adds to
    the type's rules: a bool still names its polarity, a clean `CheckReading` is still confirmed."""
    if annotation == "bool":
        reading(verdict, annotation)
    if fire:
        return plant.fired(verdict) if plant.fired else reading(verdict, annotation)
    if isinstance(verdict, CheckReading) and not verdict.confirmed:
        return False
    if plant.silent:
        return plant.silent(verdict)
    if isinstance(verdict, CheckReading):
        return True
    fired = plant.fired(verdict) if plant.fired else reading(verdict, annotation)
    return fired if type(fired) is not bool else not fired


def _called(code, case) -> tuple[Outcome | None, object, Exception | None]:
    """``case()`` watched: the last outermost call of ``code`` (None: never called), its return and its exception."""
    with watched(code) as watch:
        try:
            verdict, error = case(), None
        except (Exception, SystemExit) as exc:   # judged by the caller (a tool refuses by SystemExit)
            verdict, error = None, exc
    return (watch.outcomes[-1] if watch.outcomes else None), verdict, error


def problems(found: Found, code, plant: Plant) -> tuple[list[str], int | None]:
    """What is wrong with ``plant`` (empty when its fault fires and its clean case is silent, both through the watched
    call), and the raise or assert of the check's own body its fault left from."""
    wrong, site = [], None
    for case, fire in ((plant.fault, True), (plant.clean, False)):
        role = "fault" if fire else "clean case"
        outcome, verdict, error = _called(code, case)
        if outcome is None:
            wrong.append(f"{role} never called the check")
            continue
        kind, value = outcome.kind, outcome.value
        if error is not None:
            if kind != "unwind" or value is not error:
                wrong.append(f"{role} raised {error!r}, which did not unwind from the check's last call")
            elif not (fire and plant.raises):
                wrong.append(f"{role} raised {error!r}")
            elif not isinstance(error, plant.raises):
                wrong.append(f"fault raised {error!r}, not {plant.raises.__name__}")
            else:
                site = _site(outcome)
            continue
        if kind != "return":
            wrong.append(f"{role} swallowed the check's exception {value!r}")
        elif fire and plant.raises:
            wrong.append(f"fault did not raise {plant.raises.__name__}")
        elif plant.raises is None and value is not verdict:
            wrong.append(f"{role}'s verdict {verdict!r} is not the check's return {value!r}"[:500])
        elif plant.raises is None and isinstance(outcome.snapshot, Uncopyable):
            wrong.append(f"{role}: the check's return cannot be copied as it returns ({outcome.snapshot.error!r})")
        elif plant.raises is None:
            try:
                good = _read(plant, outcome.snapshot, found.annotation, fire)
            except TypeError as exc:
                wrong.append(f"{role}: {exc}")
                continue
            if type(good) is not bool:
                wrong.append(f"{role}'s reading is a {type(good).__name__}, not a bool")
            elif not good:
                wrong.append(f"{'fault stayed silent' if fire else 'clean case is not silent'}: {verdict!r}"[:500])
    return wrong, site


def check_problems(found: Found, plants: tuple[Plant, ...]) -> list[str]:
    """Every plant's problems; a verdict check without a fault that fires by its verdict; the raises and asserts of the
    check's own body no fault left from."""
    code, wrong, reached = code_of(found), [], set()
    for plant in plants:
        plant_wrong, site = problems(found, code, plant)
        wrong += plant_wrong
        reached.add(site)
    if VERDICT.search(found.annotation) and all(plant.raises for plant in plants):
        wrong.append("a verdict check without a fault that fires by its verdict")
    sites = found.sites()
    if unplanted := sorted(set(sites.values()) - {sites.get(line) for line in reached}):
        wrong.append(f"raises and asserts at lines {unplanted} of {found.path} have no planted fault")
    return wrong


def refusal_problems(found: Found, code, refusal: Refusal) -> tuple[list[str], int | None]:
    """What is wrong with ``refusal`` (empty when its drive refuses through the watched call), and the raise of the
    def's own body it left from."""
    outcome, verdict, error = _called(code, refusal.drive)
    if outcome is None:
        return ["drive never called the refusal"], None
    if error is not None:
        if outcome.kind != "unwind" or outcome.value is not error:
            return [f"drive raised {error!r}, which did not unwind from the refusal's last call"], None
        if refusal.raises is None or not isinstance(error, refusal.raises):
            return [f"drive raised {error!r}, not {getattr(refusal.raises, '__name__', 'a verdict')}"], None
        return [], _site(outcome)
    if outcome.kind != "return":
        return [f"drive swallowed the refusal's exception {outcome.value!r}"], None
    if refusal.raises:
        return [f"drive did not raise {refusal.raises.__name__}"], None
    if outcome.value is not verdict:
        return [f"drive's verdict {verdict!r} is not the refusal's return {outcome.value!r}"[:500]], None
    if isinstance(outcome.snapshot, Uncopyable):
        return [f"the refusal's return cannot be copied as it returns ({outcome.snapshot.error!r})"], None
    try:
        fired = refusal.fired(outcome.snapshot) if refusal.fired else reading(outcome.snapshot, found.annotation)
    except TypeError as exc:
        return [f"drive: {exc}"], None
    if fired is not True:
        return [f"drive did not refuse: {verdict!r}"[:500]], None
    return [], None


def refusal_test_problems(found: Found, drives: tuple[Refusal, ...]) -> list[str]:
    """Every drive's problems, and the refusal raises of the def's own body no drive left from."""
    code, wrong, reached = code_of(found), [], set()
    for refusal in drives:
        drive_wrong, site = refusal_problems(found, code, refusal)
        wrong += drive_wrong
        reached.add(site)
    sites = found.refusal_sites()
    if undriven := sorted(set(sites.values()) - {sites.get(line) for line in reached}):
        wrong.append(f"refusals at lines {undriven} of {found.path} have no test driving them")
    return wrong


def test_a_def_s_cases_are_all_plants_or_all_refusal_tests():
    assert not (mixed := sorted(key for key, cases in CASES.items() if len({type(case) for case in cases}) > 1)), mixed


def test_every_guard_has_a_plant_and_every_plant_a_guard():
    needed = {key for key, found in guards().items() if not proved(found)} - NOT_CHECKS.keys()
    assert not (missing := sorted(needed - PLANTS.keys())), f"{len(missing)} guards without a plant: {missing}"
    assert not (stale := sorted(PLANTS.keys() - needed)), f"plants of no guard: {stale}"


def test_every_refusal_has_a_test_and_every_test_a_refusal():
    found = {key for key, f in refusals().items() if not proved(f)} - NOT_CHECKS.keys()
    assert not (missing := sorted(found - REFUSALS.keys())), f"{len(missing)} refusals without a test: {missing}"
    assert not (stale := sorted(REFUSALS.keys() - found)), f"tests of no refusal: {stale}"


def test_every_refusal_mark_is_on_a_deciding_def():
    """A mark elsewhere would claim a harmless silence nothing decides."""
    stray = sorted(found.key for found in defs() if found.why_harmless() and found.key not in discovered())
    assert not stray, stray


def test_every_exclusion_is_a_found_def_without_a_case_raising_only_what_its_enclosing_def_catches():
    """A raised refusal is excluded only as a closure's sentinel: no test can see it leave the enclosing def."""
    found = discovered()

    def excludable(key: str) -> bool:
        if key not in found or key in CASES:
            return False
        return not found[key].refusal_sites() or found[key].raised() <= found[key].caught_outside()
    assert not (wrong := sorted(key for key in NOT_CHECKS if not excludable(key))), wrong


REGISTRIES = ("from tensor_engine import primitives; from tensor_engine.calculus import executed_transforms; "
              "print(sorted(primitives.PRIMITIVES), [t.name for t in executed_transforms()])")


def test_importing_the_plants_leaves_the_engine_s_registries_as_they_were():
    """Every test file's worker imports the plants at collection: a plant defined at import must not register in
    the engine (a transform subclass would join every later `executed_transforms`)."""
    def registries(prelude: str) -> str:
        return subprocess.run([sys.executable, "-c", prelude + REGISTRIES], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout
    assert registries("import tests.test_plants; ") == registries("")


def test_every_def_of_the_layer_states_its_return_type():
    """There a decision cannot hide in an unannotated bool or record."""
    bare = sorted(found.key for found in defs() if found.module in LAYER and isinstance(found.node, ast.FunctionDef)
                  and found.node.returns is None and found.qualname.rpartition(".")[2] != "__init__")
    assert not bare, f"{len(bare)} defs without a return annotation: {bare}"


NO_CORE = pytest.mark.skipif(not core.available(), reason="the verified core is not built (tools/build_core.py)")


@pytest.mark.parametrize("key", [pytest.param(key, marks=[NO_CORE] * any(p.core for p in plants))
                                 for key, plants in sorted(PLANTS.items())])
def test_the_plants_fire_and_the_clean_cases_are_silent(key):
    assert not (found := check_problems(guards()[key], PLANTS[key])), found


@pytest.mark.parametrize("key", [pytest.param(key, marks=[NO_CORE] * any(r.core for r in drives))
                                 for key, drives in sorted(REFUSALS.items())])
def test_the_refusal_tests_refuse(key):
    assert not (found := refusal_test_problems(refusals()[key], REFUSALS[key])), found


# negative controls of the harness, on checks by the rules above
def _sign(x: float) -> str | None:
    return "negative" if not x >= 0 else None


def _boom() -> str:
    raise KeyError("a callee's")


def _guard(x: float) -> None:
    if x < 0:
        raise ValueError("negative")
    if x > 1:
        raise ValueError(f"above one {_boom() if x > 2 else ''}")


def _here(function) -> Found:
    return next(found for found in _defs(Path(__file__)) if found.qualname == function.__name__)


def _guard_plant(x: float, raises=ValueError) -> Plant:
    return Plant(lambda: _guard(x), lambda: _guard(0.5), raises=raises)


def _raised_elsewhere():
    _guard(0.5)
    raise ValueError("raised by the plant, not the guard")


def test_the_harness_fails_a_plant_whose_verdict_is_not_the_check_s():
    sign = _here(_sign)
    assert check_problems(sign, (Plant(lambda: _sign(-1.0), lambda: _sign(1.0)),)) == []
    assert check_problems(sign, (Plant(lambda: _sign(float("nan")), lambda: _sign(0.0)),)) == []
    for broken in (Plant(lambda: "negative", lambda: _sign(1.0)),                     # never calls the check
                   Plant(lambda: (_sign(1.0), "negative")[1], lambda: _sign(1.0)),     # a fabricated verdict
                   Plant(lambda: _sign(1.0), lambda: _sign(1.0)),                     # fault silent
                   Plant(lambda: _sign(-1.0), lambda: _sign(-1.0)),                   # clean case fires
                   Plant(lambda: _sign(-1.0), lambda: _sign(1.0), fired=lambda v: float("nan")),
                   Plant(lambda: _sign(-1.0), lambda: _sign(1.0), raises=ValueError)):
        assert check_problems(sign, (broken,)), broken


def test_the_harness_credits_only_the_guard_s_own_raise_instruction():
    guard = _here(_guard)
    assert check_problems(guard, (_guard_plant(-1.0), _guard_plant(2.0))) == []
    assert "have no planted fault" in check_problems(guard, (_guard_plant(-1.0),))[0]
    callee = check_problems(guard, (_guard_plant(-1.0), _guard_plant(3.0, raises=KeyError)))   # the message's callee
    assert len(callee) == 1 and "have no planted fault" in callee[0], callee
    elsewhere = Plant(_raised_elsewhere, lambda: _guard(0.5), raises=ValueError)
    found = check_problems(guard, (elsewhere, _guard_plant(-1.0), _guard_plant(2.0)))
    assert len(found) == 1 and "did not unwind from the check" in found[0], found


def _record(x: float) -> Record:
    return {"passed": x > 0}


_SHARED = ValueError("one exception object")


def _twice(x: float) -> None:
    if x < 0:
        raise _SHARED
    if x > 1:
        raise _SHARED


def _failed(found: dict) -> bool:
    return found["passed"] is False


def _descend(n: int) -> None:
    if n == 0:
        raise ValueError("raised by a recursive call only")
    if n > 0:
        _descend(n - 1)


def _flipped() -> dict:
    found = _record(1.0)
    found["passed"] = False      # after the check returned
    return found


def _first_swallowed() -> None:
    try:
        _twice(-1.0)
    except ValueError:
        pass
    _twice(2.0)


def test_the_harness_reads_a_verdict_as_it_returned_and_a_site_by_its_own_call():
    record = _here(_record)
    assert check_problems(record, (Plant(lambda: _record(-1.0), lambda: _record(1.0), fired=_failed),)) == []
    assert "fault stayed silent" in check_problems(record, (Plant(_flipped, lambda: _record(1.0), fired=_failed),))[0]
    twice = _here(_twice)
    both = (Plant(lambda: _twice(-1.0), lambda: _twice(0.5), raises=ValueError),
            Plant(lambda: _twice(2.0), lambda: _twice(0.5), raises=ValueError))
    assert check_problems(twice, both) == []
    found = check_problems(twice, (Plant(_first_swallowed, lambda: _twice(0.5), raises=ValueError),))
    first = min(twice.sites().values())     # the swallowed call's raise: its credit is not the second call's
    assert found == [f"raises and asserts at lines [{first}] of {twice.path} have no planted fault"], found
    descend = _here(_descend)
    assert check_problems(descend, (Plant(lambda: _descend(2), lambda: _descend(-1), raises=ValueError),)) == []



def test_the_harness_fails_a_refusal_test_that_does_not_refuse_or_misses_a_raise():
    guard = _here(_guard)
    both = (Refusal(lambda: _guard(-1.0), ValueError), Refusal(lambda: _guard(2.0), ValueError))
    assert refusal_test_problems(guard, both) == []
    assert "have no test driving them" in refusal_test_problems(guard, both[:1])[0]
    for broken in (Refusal(lambda: _guard(0.5), ValueError),             # does not refuse
                   Refusal(lambda: _guard(-1.0), KeyError),              # another refusal than it states
                   Refusal(_raised_elsewhere, ValueError)):              # raised by the drive, not the refusal
        assert refusal_problems(guard, code_of(guard), broken)[0], broken
    sign = _here(_sign)
    assert refusal_test_problems(sign, (Refusal(lambda: _sign(-1.0)),)) == []
    assert refusal_test_problems(sign, (Refusal(lambda: _sign(1.0)),))       # a silent verdict


@refusal("a negative control of the harness")
def _marked(x: float) -> None:
    if x < 0:
        raise ValueError("negative")


def _unmarked(x: float) -> list[str]:
    return [] if x >= 0 else ["negative"]


def test_the_harness_keeps_an_unmarked_deciding_def_a_guard():
    """A raise or a check's name makes a def deciding; only the mark makes it a refusal."""
    assert harmless(_here(_marked)) == "a negative control of the harness"
    guard = _here(_guard)
    assert guard.decides() and harmless(guard) is None
    named = Found(guard.module, guard.path, "check_unmarked", "check_unmarked", 1, _here(_unmarked).node)
    assert named.decides() and named.why_harmless() is None
