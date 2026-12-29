"""Every check has a planted fault it fires on and a clean case it stays silent on (`tests/plants`).

The checks are found in the source of every module of `SOURCES` (`ast`, at any depth, private ones included): a def
or a lambda named check / checked / verify...; a def whose return annotation names a verdict (`VERDICT`; a bool
verdict names its polarity and a record is `Record`, `tensor_engine.checks`) or that takes `validate.Check`s to
judge; in `LAYER`, where every def states its return type, every def returning ``bool``; in `RENDERERS`, every
public function that raises; in `tensor_engine`, every def whose own body raises a refusal (`Found.refuses`); and
every nested def in a check that raises or asserts, except direct replies with registered guarantees (`proved`). A
case passes only through the watched call: its verdict is what the check's outermost call returned, read from a copy
taken as it returned, and its exception what unwound from that call; a raise or assert is credited only to the call
whose own frame raised it there. A clean reading must be silent (a `CheckReading` confirmed) and a fired reading a
real bool; a verdict check needs a fault that fires by its verdict, and its faults together must leave it from every
raise and assert of its own body. A refusal a callee raised passes only if the plant's `via` names the shipped def
whose own raise instruction raised it. A clean case must run a line of the fault's decision (`decision`), read from
the check's own syntax and the lines its call ran. Every return of a check read by its verdict is some case's exit,
but a literal one its plants read as silent whose decision a fault ran (`_passed`)."""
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
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

import pytest

import tests.plants
from tensor_engine import core
from tensor_engine.validate import CheckReading
from tensor_engine.checks import Record
from tests.plants import Plant, merged, raiser

ROOT = Path(__file__).resolve().parents[1]
# the shipped engine, and the test-side audits that guard it
SOURCES = ("tensor_engine", "tests/conftest.py", "tests/branch_coverage.py", "tests/primcheck_audit.py",
           "tests/tp_checks.py", "tests/copy_deviation_audit.py", "tests/scan_gaps.py",
           "tests/ray_restriction_audit.py", "tests/premise_audit.py", "tools/formalization_map.py")
LAYER = ("tensor_engine.validate", "tensor_engine.verification", "tests.branch_coverage", "tests.primcheck_audit")
RENDERERS = ("tensor_engine.codegen", "tensor_engine.torch_bridge", "tensor_engine.rules_data",
             "tensor_engine.parameterization")
VERDICT = re.compile(r"\b(Fired|Passed|Record|CheckReading|Check|ModuleConformance|Finding|Verdict|"
                     r"Verification)\b"
                     r"|^((str|Exception) \| None|None \| (str|Exception)|Optional\[(str|Exception)\])$")
# builtins a raise of which signals a programming error, not a refusal; every other raised value refuses
NOT_REFUSALS = frozenset({"NotImplementedError", "TypeError", "KeyError", "AttributeError", "IndexError",
                          "StopIteration", "AssertionError", "NameError", "ImportError", "ModuleNotFoundError",
                          "OSError", "FileNotFoundError", "RecursionError", "LookupError"})
NAMED = re.compile(r"(^|_)(checks?|checked|verify\w*)(_|$)")
GUARDS = (ast.Raise, ast.Assert)
BRANCHES = (ast.If, ast.While, ast.For, ast.AsyncFor, ast.match_case, ast.ExceptHandler)
LEAVES = (ast.Return, ast.Raise)
PRECEDING = (ast.If, ast.While, ast.For, ast.AsyncFor, ast.Match, ast.ExceptHandler, *LEAVES)

# found by the rules above but deciding nothing: why (an area module adds its own `NOT_CHECKS`)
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
PLANTS: dict[str, tuple[Plant, ...]] = merged(*(area.PLANTS for area in AREAS))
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

    def judges(self) -> bool:
        """Whether a parameter takes `validate.Check`s."""
        args = getattr(self.node, "args", None)
        return args is not None and any(arg.annotation is not None and re.search(r"\bCheck\b", ast.unparse(
            arg.annotation)) for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                                    if arg is not None)

    def own(self) -> Iterator[ast.AST]:
        """The nodes of its own body (nested defs are their own)."""
        return _own(self.node)

    def sites(self) -> dict[int, int]:
        """Every line of a raise or assert of its own body: the line it starts on."""
        return {line: node.lineno for node in self.own() if isinstance(node, GUARDS)
                for line in range(node.lineno, node.end_lineno + 1)}

    def parents(self) -> dict[ast.AST, ast.AST]:
        return {child: node for node in (self.node, *self.own()) for child in ast.iter_child_nodes(node)}

    def refuses(self) -> bool:
        """Whether its own body raises a refusal: any raised value but a programming error (`NOT_REFUSALS`), so an
        error built by a helper or held in a variable counts."""
        return any(isinstance(node, ast.Raise) and node.exc is not None and _raised_name(node.exc) not in NOT_REFUSALS
                   for node in self.own())


def _own(node: ast.AST) -> Iterator[ast.AST]:
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            yield child
            yield from _own(child)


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


def _is_check(found: Found) -> bool:
    name = found.qualname.rpartition(".")[2]
    return bool(NAMED.search(name) or VERDICT.search(found.annotation) or found.judges()
                or found.module in LAYER and found.annotation == "bool"
                or found.module.split(".")[0] == "tensor_engine" and found.refuses()
                or found.module in RENDERERS and "." not in found.qualname and not name.startswith("_")
                and any(isinstance(node, GUARDS) for node in ast.walk(found.node)))


@cache
def defs() -> tuple[Found, ...]:
    return tuple(found for path in _paths() for found in _defs(path))


@cache
def shipped(key: str) -> tuple[Found, ...]:
    return tuple(found for found in defs() if found.key == key)


@cache
def discovered() -> dict[str, Found]:
    """The checks, and every def nested in one whose own body raises or asserts (its guards are the check's)."""
    checks = {found.key: found for found in defs() if _is_check(found)}
    return checks | {found.key: found for found in defs() if found.sites() and any(
        found.module == check.module and found.qualname.startswith(f"{check.qualname}.<locals>.")
        for check in checks.values())}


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
    returned value taken as it returned, and what its code did during it (recursive calls included): the raise
    instructions it ran and the callees' exceptions that entered it, each (exception, line), the lines it ran, each
    (depth, line), and the position of the instruction it ended at."""
    kind: str
    value: object
    snapshot: object
    at: dis.Positions
    raised: list
    entered: list
    lines: list


@cache
def _instructions(code) -> dict[int, tuple[str, dis.Positions]]:
    return {i.offset: (i.opname, i.positions) for i in dis.get_instructions(code)}


class Watch:
    """The outermost calls of one code object, each one's `Outcome`."""

    def __init__(self, code):
        self.code, self.depth, self.outcomes = code, 0, []
        self.raised, self.entered, self.lines = [], [], []

    def start(self, code, offset):
        if code is self.code:
            self.depth += 1
            if self.depth == 1:
                self.raised, self.entered, self.lines = [], [], []

    def end(self, kind: str):
        def ended(code, offset, value):
            if code is self.code:
                self.depth -= 1
                if self.depth == 0:
                    self.outcomes.append(Outcome(kind, value, _snapshot(value) if kind == "return" else value,
                                                 _instructions(code).get(offset, ("", None))[1], self.raised,
                                                 self.entered, self.lines))
        return ended

    def line(self, code, line):
        self.lines.append((self.depth, line))

    def raised_at(self, code, offset, exception):
        if code is self.code and self.depth:
            opname, at = _instructions(code).get(offset, ("", None))
            if opname == "RAISE_VARARGS":
                self.raised.append((exception, at.lineno))
            else:       # a callee's: the offset is not the call's, the frame's running line is
                self.entered.append((exception, _last(self.lines, self.depth)))


def _last(lines: list, depth: int) -> int | None:
    """The line a frame at ``depth`` ran last."""
    return next((line for at, line in reversed(lines) if at == depth), None)


def _snapshot(value):
    try:
        return copy.deepcopy(value)
    except Exception as exc:    # judged by `problems`
        return Uncopyable(exc)


def _site(outcome: Outcome) -> int | None:
    """The line of the call's own raise instruction its exception left from first (None: from a callee)."""
    return next((line for raised, line in outcome.raised if raised is outcome.value), None)


def _span(node: ast.AST) -> range:
    return range(node.lineno, node.end_lineno + 1)


def _returned(found: Found, outcome: Outcome) -> ast.Return | None:
    """The return statement an outermost call left by (None: off the end): the one its last instruction lies in; from
    a `with` or a `finally`, whose line that instruction carries, the one holding the last line its frame ran before
    their headers and bodies."""
    own, at = list(found.own()), outcome.at
    returns = [node for node in own if isinstance(node, ast.Return)]
    for node in returns:
        if (node.lineno, node.col_offset) <= (at.lineno, at.col_offset) \
                and (at.end_lineno, at.end_col_offset) <= (node.end_lineno, node.end_col_offset):
            return node
    cleanup = {line for node in own for line in (
        range(node.lineno, node.body[0].lineno) if isinstance(node, (ast.With, ast.AsyncWith)) else
        (line for part in getattr(node, "finalbody", ()) for line in _span(part)))}
    for line in (line for depth, line in reversed(outcome.lines) if depth == 1):
        if line not in cleanup:
            return next((node for node in returns if line in _span(node)), None) if at.lineno in cleanup else None
    return None


def decision(found: Found, exit: ast.AST | int | None, lines: list[int]) -> set[int]:
    """The lines that decide a call leaves by ``exit`` (a raise, assert or return of the check's own body, None for
    falling off its end, or the line a callee's refusal entered at), ``lines`` being what that call ran: the header
    of the innermost branch around it (an `if`, loop, or a handler's `try`, every way through which, with what follows
    it, raises is itself the exit, `_always`); outside any, a computed return's own lines, else the header of the last
    branch before it that returns or raises, not every way (a return or raise in no branch: its lines). Empty:
    unconditional."""
    if isinstance(exit, int):
        return {exit}
    if isinstance(exit, ast.Assert):
        return set(_span(exit.test))
    parents = found.parents()
    branch = next((node for node in _above(exit, parents) if isinstance(node, BRANCHES)), None)
    while (whole := _always(branch, parents)) is not None:
        exit, branch = whole, next((node for node in _above(whole, parents) if isinstance(node, BRANCHES)), None)
    if branch is None:
        if isinstance(exit, ast.Return) and exit.value is not None and not _fixed(exit.value):
            return set(_span(exit))
        end = found.node.end_lineno + 1 if exit is None else exit.lineno
        before = sorted((node for node in found.own() if isinstance(node, PRECEDING) and node.end_lineno < end
                         and any(isinstance(inner, LEAVES) for inner in (node, *_own(node)))
                         and not any(isinstance(outer, BRANCHES) for outer in _above(node, parents))
                         and _always(node, parents) is None),     # a refusal's tail chooses only which refusal
                        key=lambda node: node.end_lineno, reverse=True)     # stable: an outer statement first
        return next(filter(None, (_header(node, parents, lines) for node in before)), set())
    return _header(branch, parents, lines)


def _above(node: ast.AST, parents: dict) -> Iterator[ast.AST]:
    while (node := parents.get(node)) is not None:
        yield node


def _always(branch: ast.AST | None, parents: dict) -> ast.stmt | None:
    """The `if` or loop of ``branch``, or the `try` of its handler, when every way through it, and on, raises:
    it chooses only which refusal, so the branch around it decides."""
    if isinstance(branch, ast.If) and _raises(branch.body) and (_raises(branch.orelse) or not _leaves(
            branch.orelse) and _onward(branch, parents)):
        return branch
    if isinstance(branch, ast.ExceptHandler) and (tried := parents[branch]) and _try_raises(tried) is not False \
            and (_try_raises(tried) or not _leaves(tried.body + tried.orelse) and _onward(tried, parents)):
        return tried
    if isinstance(branch, (ast.While, ast.For)) and _loop_raises(branch, parents):
        return branch
    return None


def _onward(statement: ast.stmt, parents: dict) -> bool:
    """Whether every way on from the end of ``statement`` raises: the rest of its block, or, in a loop's body, the
    loop's next turn and its way out."""
    if _raises(_rest(statement, parents)):
        return True
    loop = parents[statement]
    return isinstance(loop, (ast.While, ast.For)) and any(item is statement for item in loop.body) \
        and _loop_raises(loop, parents)


def _loop_raises(loop: ast.While | ast.For, parents: dict) -> bool:
    """Whether every way out of ``loop`` raises: its body never returns or breaks, and its else and what follows
    raise."""
    return not _leaves(loop.body, (ast.Return, ast.Break)) and (_raises(loop.orelse) or _onward(loop, parents)
                                                                 and not _leaves(loop.orelse))


def _leaves(block: list, kinds=(ast.Return, ast.Break, ast.Continue)) -> bool:
    return any(isinstance(node, kinds) for part in block for node in (part, *_own(part)))


def _try_raises(statement: ast.Try) -> bool | None:
    """Whether every way through ``statement`` raises; None where only its normal completion may not (every handler
    raises), False where a handler or its finally may complete or leave otherwise."""
    if not all(_raises(handler.body) for handler in statement.handlers) or _leaves(statement.finalbody):
        return False
    return True if _raises(statement.body + statement.orelse) else None


def _raises(block: list) -> bool:
    """Whether every way through the statements ``block`` ends in a raise of their own."""
    for statement in block:
        if isinstance(statement, ast.Raise) or isinstance(statement, ast.If) and _raises(statement.body) \
                and _raises(statement.orelse) or isinstance(statement, ast.Try) and _try_raises(statement):
            return True
        if _leaves([statement]):
            return False
    return False


def _rest(statement: ast.stmt, parents: dict) -> list:
    """The statements after ``statement`` in its block."""
    block = next(block for _, block in ast.iter_fields(parents[statement])
                 if isinstance(block, list) and any(item is statement for item in block))
    return block[next(i for i, item in enumerate(block) if item is statement) + 1:]


def _text(value: ast.AST) -> bool:
    """Whether ``value`` is a nonempty string by its form: a literal, an f-string, or one added to anything."""
    match value:
        case ast.Constant(value=str() as text):
            return bool(text)
        case ast.JoinedStr():
            return True
        case ast.BinOp(op=ast.Add()):
            return _text(value.left) or _text(value.right)
    return False


def _fixed(value: ast.AST) -> bool:
    """Whether a returned ``value``'s reading is fixed by its form, so the statements before it decide: a literal, a
    nonempty string by its form, a tuple or list display led by one (a message and its detail), none starred."""
    return isinstance(value, ast.Constant) or _text(value) or isinstance(value, (ast.Tuple, ast.List)) \
        and bool(value.elts) and _text(value.elts[0]) and not any(isinstance(e, ast.Starred) for e in value.elts)


def _header(branch: ast.AST, parents: dict, lines: list[int]) -> set[int]:
    """The lines deciding ``branch`` is entered; a handler's: the line of its try body the call ran last before it
    (never entered: last of all; none where the call ran no line of that body)."""
    match branch:
        case ast.If() | ast.While():
            return set(_span(branch.test))
        case ast.For() | ast.AsyncFor():
            return set(range(branch.target.lineno, branch.iter.end_lineno + 1))
        case ast.match_case() if branch.guard is None and _irrefutable(branch.pattern) \
                and (cases := parents[branch].cases)[0] is not branch:     # entered when the case before fails
            before = cases[next(i for i, case in enumerate(cases) if case is branch) - 1]
            return set(_span(before.pattern)) | (set(_span(before.guard)) if before.guard else set())
        case ast.match_case():
            return set(_span(branch.pattern))
        case ast.Return() | ast.Raise():
            return set(_span(branch))
        case ast.ExceptHandler():
            body = parents[branch].body
            tried, before, entered = range(body[0].lineno, body[-1].end_lineno + 1), None, None
            for line in lines:
                if line in tried:
                    before = line
                elif line in _span(branch):
                    entered = before
            return {entered or before} - {None}
    return {branch.lineno}


def _irrefutable(pattern: ast.pattern) -> bool:
    return isinstance(pattern, ast.MatchAs) and pattern.pattern is None \
        or isinstance(pattern, ast.MatchOr) and any(map(_irrefutable, pattern.patterns))


def _refusal_call(found: Found, line: int, error: BaseException, code, via: Found) -> ast.Expr | None:
    """The bare call statement at ``line`` by which the check called ``via`` directly, when ``via`` raises on every
    way through its body: that call refuses as a raise at its place would (None: the call line decides)."""
    tb, codes = error.__traceback__, []
    while tb is not None:
        codes.append(tb.tb_frame.f_code)
        tb = tb.tb_next
    if len(codes) < 2 or codes[-2] is not code or not isinstance(via.node.body, list) or not _raises(via.node.body):
        return None
    return next((node for node in found.own() if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                 and line in _span(node)), None)


def _last_entry(error: BaseException):
    tb = error.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb


def _origin(error: BaseException):
    """The code of the def whose frame raised ``error`` first: its traceback's last entry."""
    return _last_entry(error).tb_frame.f_code


def _callee_problem(plant: Plant, error: BaseException, named) -> str | None:
    """Why ``error``, not raised by the check's own raise instruction, does not count: only the own raise of the def
    ``plant.via`` names does (``named``: the defs of a key). Its first raise is its traceback's last entry."""
    code, offset = _origin(error), _last_entry(error).tb_lasti
    where = f"{code.co_qualname} ({Path(code.co_filename).name})"
    if plant.via is None:
        return (f"fault's {error!r} was raised in {where}, not by the check's own raise: name it with via=<key> or "
                f"drop the fault")
    if _instructions(code).get(offset, ("",))[0] != "RAISE_VARARGS" \
            or not any(code_of(via) is code for via in named(plant.via)):
        return f"via {plant.via!r} is not the def that raised {error!r} ({where})"
    return None


@contextmanager
def watched(code) -> Iterator[Watch]:
    mon, watch = sys.monitoring, Watch(code)
    events = mon.events
    tool = next((t for t in range(6) if mon.get_tool(t) is None), None)
    if tool is None:
        raise RuntimeError("every sys.monitoring tool id is in use: the plants cannot watch a call")
    callbacks = {events.PY_START: watch.start, events.PY_RETURN: watch.end("return"),
                 events.PY_UNWIND: watch.end("unwind"), events.RAISE: watch.raised_at,
                 events.RERAISE: watch.raised_at, events.LINE: watch.line}
    mon.use_tool_id(tool, "plants")
    try:
        for event, callback in callbacks.items():
            mon.register_callback(tool, event, callback)
        mon.set_local_events(tool, code, events.PY_START | events.PY_RETURN | events.LINE)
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


def problems(found: Found, code, plant: Plant, named) -> tuple[list[str], int | None, set[int], list[int]]:
    """What is wrong with ``plant`` (empty when its fault fires, its clean case is silent, both through the watched
    call, and the clean case reaches the fault's decision), the raise or assert of the check's own body its fault left
    from, the lines of the returns its cases left by, and the lines its fault ran."""
    wrong, site, returned, fault, clean, callee, ran = [], None, set(), None, None, False, []
    for case, fire in ((plant.fault, True), (plant.clean, False)):
        role = "fault" if fire else "clean case"
        with watched(code) as watch:
            try:
                verdict, error = case(), None
            except Exception as exc:   # judged below
                verdict, error = None, exc
        if not watch.outcomes:
            wrong.append(f"{role} never called the check")
            continue
        outcome = watch.outcomes[-1]
        kind, value = outcome.kind, outcome.value
        ran = [line for _, line in outcome.lines] if fire else ran
        if error is not None:
            if kind != "unwind" or value is not error:
                wrong.append(f"{role} raised {error!r}, which did not unwind from the check's last call")
            elif not (fire and plant.raises):
                wrong.append(f"{role} raised {error!r}")
            elif not isinstance(error, plant.raises):
                wrong.append(f"fault raised {error!r}, not {plant.raises.__name__}")
            elif (site := _site(outcome)) is not None:
                start = found.sites()[site]     # an assert raises at its test's line
                fault = (next(node for node in found.own() if isinstance(node, GUARDS) and node.lineno == start),
                         outcome.lines)
            else:
                callee = True
                if problem := _callee_problem(plant, error, named):
                    wrong.append(problem)
                if (entry := next((line for raised, line in outcome.entered if raised is error), None)) is not None:
                    via = None if problem else next(via for via in named(plant.via) if code_of(via) is _origin(error))
                    fault = (via and _refusal_call(found, entry, error, code, via) or entry, outcome.lines)
            continue
        if kind == "return":
            left = _returned(found, outcome)
            returned |= {left.lineno} if left else set()
            if not fire:
                clean = outcome.lines
            elif not plant.raises:
                fault = (left, outcome.lines)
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
    if plant.via and not callee:
        wrong.append(f"via {plant.via!r} is unused: no callee's refusal passed through the check")
    if fault and clean is not None and (lines := decision(found, fault[0], [line for _, line in fault[1]])) \
            and not lines & {line for _, line in clean}:
        wrong.append(f"clean case never reached the fault's decision at lines {sorted(lines)} of {found.path} "
                     f"(it left at line {_last(clean, 1)})")
    return wrong, site, returned, ran


def _passed(found: Found, node: ast.Return, plants: tuple[Plant, ...], ran: list[list[int]]) -> bool:
    """Whether ``node`` returns a literal every verdict plant reads as silent (by its `silent`, else as no fire) from a
    branch, not a handler, whose decision some fault ran: no case need leave by it (only a clean case could, by
    leaving at that decision), as the faults that went past check it is not taken too broadly, and taking it too
    narrowly only refuses more. A handler's silent return swallows an error: some case must take it."""
    if any(isinstance(outer, ast.ExceptHandler) for outer in _above(node, found.parents())):
        return False
    try:
        value = None if node.value is None else ast.literal_eval(node.value)
    except (ValueError, TypeError, SyntaxError):
        return False

    def silent(plant: Plant) -> bool:
        try:
            return plant.silent(value) if plant.silent else not (
                plant.fired(value) if plant.fired else reading(value, found.annotation))
        except Exception:      # no reading: not known silent
            return False
    return all(silent(plant) for plant in plants if plant.raises is None) \
        and any(decision(found, node, lines) & set(lines) for lines in ran)


def check_problems(found: Found, plants: tuple[Plant, ...], named=shipped) -> list[str]:
    """Every plant's problems (``named``: the def a `via` key names); a verdict check without a fault that fires by its
    verdict; the raises and asserts of the check's own body no fault left from; where a plant reads a verdict, the
    returns no case left by."""
    code, wrong, reached, returned, ran = code_of(found), [], set(), set(), []
    for plant in plants:
        plant_wrong, site, left, fault = problems(found, code, plant, named)
        wrong += plant_wrong
        reached.add(site)
        returned |= left
        ran.append(fault)
    if VERDICT.search(found.annotation) and all(plant.raises for plant in plants):
        wrong.append("a verdict check without a fault that fires by its verdict")
    sites = found.sites()
    if unplanted := sorted(set(sites.values()) - {sites.get(line) for line in reached}):
        wrong.append(f"raises and asserts at lines {unplanted} of {found.path} have no planted fault")
    returns = {node.lineno for node in found.own()
               if isinstance(node, ast.Return) and not _passed(found, node, plants, ran)}
    if any(plant.raises is None for plant in plants) and (unreached := sorted(returns - returned)):
        wrong.append(f"returns at lines {unreached} of {found.path} are no case's exit")
    return wrong


def test_every_check_has_a_plant_and_every_plant_a_check():
    checks = {key for key, found in discovered().items() if not proved(found)} - NOT_CHECKS.keys()
    assert not (missing := sorted(checks - PLANTS.keys())), f"{len(missing)} checks without a plant: {missing}"
    assert not (stale := sorted(PLANTS.keys() - checks)), f"plants of no check: {stale}"


def test_every_exclusion_is_a_found_check_without_a_plant():
    assert NOT_CHECKS.keys() <= discovered().keys() and not NOT_CHECKS.keys() & PLANTS.keys()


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
    assert not (found := check_problems(discovered()[key], PLANTS[key])), found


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


def _named_here(key: str) -> list[Found]:
    return [found for found in _defs(Path(__file__)) if found.key == key]


def _guard_plant(x: float, raises=ValueError, via: str | None = None) -> Plant:
    return Plant(lambda: _guard(x), lambda: _guard(0.5), raises=raises, via=via)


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
    own = "not by the check's own raise: name it with via=<key> or drop the fault"
    callee = check_problems(guard, (_guard_plant(-1.0), _guard_plant(3.0, raises=KeyError)))   # the message's callee
    assert len(callee) == 3 and own in callee[0] and "have no planted fault" in callee[2], callee
    named = (_guard_plant(-1.0), _guard_plant(3.0, raises=KeyError, via="tests.test_plants:_boom"))
    credited = check_problems(guard, named, _named_here)     # named: no site credited, the clean case not at its line
    assert len(credited) == 2 and "never reached the fault's decision" in credited[0] \
        and "have no planted fault" in credited[1], credited
    for via in ("tests.test_plants:_sign", "tests.test_plants:_boom"):      # another def; no def of the shipped sources
        other = check_problems(guard, (_guard_plant(-1.0), _guard_plant(2.0), _guard_plant(
            3.0, raises=KeyError, via=via)), _named_here if via.endswith("_sign") else shipped)
        assert len(other) == 2 and f"via {via!r} is not the def that raised" in other[0], other
    unused = check_problems(guard, (_guard_plant(-1.0), _guard_plant(2.0, via="tests.test_plants:_boom")), _named_here)
    assert len(unused) == 1 and "is unused" in unused[0], unused
    mock = Plant(lambda: _calls(raiser(ValueError("a mock's"))), lambda: _calls(_sign), raises=ValueError)
    assert own in check_problems(_here(_calls), (mock,))[0]
    mock = Plant(mock.fault, mock.clean, raises=ValueError, via="tests.plants:raiser.<locals>.raising")
    assert "is not the def that raised" in check_problems(_here(_calls), (mock,))[0]
    divides = Plant(lambda: _calls(_inverse), lambda: _calls(_sign), raises=ZeroDivisionError,
                    via="tests.test_plants:_inverse")       # the named def's, but no raise instruction of its own
    assert "is not the def that raised" in check_problems(_here(_calls), (divides,), _named_here)[0]
    elsewhere = Plant(_raised_elsewhere, lambda: _guard(0.5), raises=ValueError)
    found = check_problems(guard, (elsewhere, _guard_plant(-1.0), _guard_plant(2.0)))
    assert len(found) == 1 and "did not unwind from the check" in found[0], found


def _calls(function) -> None:
    function(1.0)


def _inverse(x: float) -> float:
    return 1 / (x - 1.0)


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


def _early(x: float, empty: bool = False, hop: bool = False) -> str | None:
    if empty:
        return None
    if hop:
        return _early(x)
    if x < 0:
        return "negative"
    return None


def _early_guard(x: float, empty: bool = False) -> None:
    if empty:
        return
    if x < 0:
        raise ValueError("negative")


def _passes(x: float, skip: bool = False) -> None:
    if not skip:
        _early_guard(x)


def _handled(text: str) -> str | None:
    try:
        if text:
            float(text)
    except ValueError:
        return "not a number"
    return None


def _literal(x: float, ok: bool) -> str | None:
    if x < 0:
        return "negative"
    if ok:
        return None
    return "fired"


def _asserted(x: float, skip: bool = False) -> None:
    if skip:
        return
    assert (
        x >= 0
    ), "negative"


def _skipped(text: str, skip: bool = False) -> str | None:
    if skip:
        return None
    if not text:
        return "empty"
    try:
        float(text)
    except ValueError:
        pass
    else:
        try:
            float(text[1:] or "x")
        except ValueError:
            return "a tail not a number"
    return "fired"


def _computed(x: float, skip: bool = False) -> str | None:
    if skip:
        return None
    return "negative" if x < 0 else None


def _branches(x: list, kind: str) -> str | None:
    if kind == "skip":
        return None
    for _ in x if kind == "for" else ():
        return "an item"
    match x if kind == "match" else None:
        case [_, *_]:
            return "a sequence"
    return None


def _waits(x: float, skip: bool = False) -> str | None:
    if skip:
        return None
    while x > 0:
        return "positive"
    return None


def _tried(text: str, skip: bool = False) -> str | None:
    if skip:
        return None
    try:
        return f"{1 / float(text)}"[:0] or None
    except ValueError:
        pass
    return "not a number"


def _cleaned(x: float) -> str | None:
    with nullcontext():
        if x < 0:
            return "negative"
    try:
        if x > 1:
            return "above one"
    finally:
        pass
    return None


def _one_line(x: float) -> str | None:
    if x < 0: return "negative"


def _range(x: float | None, share: float | None, holds: bool = True) -> str | None:
    if x is None:
        return "no value"
    if x >= 1:
        return "x >= 1"
    if share is None:
        return "no share" if x else None
    if holds:
        return None
    return "outside its range"


def _decides(found: Found, fault, cleans: dict, **reader) -> None:
    """``fault``'s plant fails by its decision alone with each clean case mapped to True, and passes with the rest."""
    for clean, early in cleans.items():
        wrong = [problem for problem in check_problems(found, (Plant(fault, clean, **reader),), _named_here)
                 if "are no case's exit" not in problem and "have no planted fault" not in problem]
        assert len(wrong) == early and all("never reached the fault's decision" in problem for problem in wrong), wrong


def test_the_harness_fails_a_clean_case_that_leaves_before_the_fault_s_decision():
    _decides(_here(_early), lambda: _early(-1.0), {lambda: _early(1.0): False, lambda: _early(1.0, empty=True): True,
                                                  lambda: _early(1.0, hop=True): False})    # reached one call deeper
    _decides(_here(_asserted), lambda: _asserted(-1.0), {
        lambda: _asserted(1.0): False, lambda: _asserted(1.0, skip=True): True}, raises=AssertionError)
    _decides(_here(_computed), lambda: _computed(-1.0), {
        lambda: _computed(1.0): False, lambda: _computed(1.0, skip=True): True})
    _decides(_here(_waits), lambda: _waits(1.0), {lambda: _waits(-1.0): False, lambda: _waits(1.0, skip=True): True})
    for kind in ("for", "match"):
        _decides(_here(_branches), lambda: _branches([1], kind), {
            lambda: _branches([], kind): False, lambda: _branches([], "skip"): True})
    _decides(_here(_tried), lambda: _tried("x"), {lambda: _tried("1"): False, lambda: _tried("1", skip=True): True})
    _decides(_here(_early_guard), lambda: _early_guard(-1.0), {
        lambda: _early_guard(1.0): False, lambda: _early_guard(1.0, empty=True): True}, raises=ValueError)
    _decides(_here(_handled), lambda: _handled("x"), {lambda: _handled("1"): False, lambda: _handled(""): True})
    _decides(_here(_literal), lambda: _literal(1.0, False), {
        lambda: _literal(1.0, True): False, lambda: _literal(-1.0, True): True}, silent=lambda v: v != "fired")
    _decides(_here(_passes), lambda: _passes(-1.0), {lambda: _passes(1.0): False, lambda: _passes(1.0, skip=True): True},
             raises=ValueError, via="tests.test_plants:_early_guard")
    _decides(_here(_skipped), lambda: _skipped("x"), {     # a handler of a try the fault never ran decides nothing
        lambda: _skipped(""): False, lambda: _skipped("x", skip=True): True}, silent=lambda v: v != "fired")


def _refuse(why: str) -> None:
    raise ValueError(why)


def _maybe(x: float) -> None:
    if x > 2:
        raise ValueError("above two")


def _relay(why: str) -> None:
    _refuse(why)


def _refuses(x: float) -> None:
    if x > 1:
        _refuse("above one")
    if x < 0:
        _maybe(-x)
    if x == 0.25:
        _relay("a quarter")


def _built(x: float) -> str | None:
    if x >= 0:
        return None
    return "negative: " + str(x)


def _paired(x: float) -> tuple[str, str] | None:
    if x >= 0:
        return None
    return "negative", f"{x}"


def _detailed(x: float) -> tuple[str, str | None] | None:
    if x >= 0:
        return None
    return f"negative: {x}", "far" if x < -1 else None


def _natural(x: object) -> str | None:
    match x:
        case None:
            return None
        case int() if x >= 0:
            return None
        case wrong:
            return f"not a natural: {wrong!r}"


def _either(x: float) -> None:
    if x > 0:
        return
    elif x < -1:
        raise ValueError("below minus one")
    else:
        raise ValueError("between")


def _parsed(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        if not text:
            raise ValueError("empty")
        raise


def _unbounded(x: float) -> float:
    if x > 0:
        try:
            y = 1 / (x - 1.0)
        except ZeroDivisionError:
            raise ValueError("at one")
        raise ValueError(f"positive: {y}")
    return x


def _tail(x: float) -> str:
    if x > 1:
        return "above one"
    if x < 0:
        raise ValueError("negative")
    raise ValueError("at most one")


def _grouped(sizes: list[float]) -> float:
    if sizes:
        for size in sizes:
            if size < 0:
                raise ValueError("a negative size")
            size += 1.0
        raise ValueError("sizes given")
    return 0.0


def test_the_harness_takes_the_decision_an_exit_s_own_line_cannot_make():
    via = {"raises": ValueError, "via": "tests.test_plants:_refuse"}
    _decides(_here(_refuses), lambda: _refuses(2.0), {lambda: _refuses(0.5): False}, **via)   # an always-raising call
    _decides(_here(_refuses), lambda: _refuses(0.25), {lambda: _refuses(0.5): True}, **via)   # called through another
    _decides(_here(_refuses), lambda: _refuses(-3.0), {     # a callee that decides: its call line
        lambda: _refuses(-1.0): False, lambda: _refuses(0.5): True}, raises=ValueError, via="tests.test_plants:_maybe")
    for fixed in (_built, _paired):      # a return that fires by its form: the branch before it decides
        _decides(_here(fixed), lambda: fixed(-1.0), {lambda: fixed(1.0): False})
    _decides(_here(_natural), lambda: _natural(-1), {      # an irrefutable case: the case before it decides
        lambda: _natural(1): False, lambda: _natural(None): True})
    _decides(_here(_either), lambda: _either(-2.0), {lambda: _either(1.0): False}, raises=ValueError)  # both arms raise
    _decides(_here(_parsed), lambda: _parsed(""), {lambda: _parsed("1"): False}, raises=ValueError)    # then a raise
    _decides(_here(_unbounded), lambda: _unbounded(1.0), {lambda: _unbounded(-1.0): False}, raises=ValueError)  # a try
    _decides(_here(_tail), lambda: _tail(0.5), {lambda: _tail(2.0): False}, raises=ValueError)   # after a raising if
    _decides(_here(_grouped), lambda: _grouped([-1.0]), {lambda: _grouped([]): False}, raises=ValueError)  # out a loop


def _elif(x: float, guarded: bool = True) -> float:
    if guarded:
        if x < 0:
            raise ValueError("negative")
        elif x == 0:
            return 0.0
        raise ValueError("positive")
    return x


def _returning(t: str, guarded: bool = True) -> float:
    if guarded:
        try:
            if t == "1":
                return 1.0
            float(t)
        except ValueError:
            raise ValueError("unparsed")
        raise ValueError("parsed")
    return 0.0


def _scanned(xs: list[float], guarded: bool = True) -> float:
    if guarded:
        for x in xs:
            if x < 0:
                raise ValueError("negative")
            if x == 0:
                return 0.0
        raise ValueError("scanned")
    return 1.0


def _finally(t: str, guarded: bool = True) -> float:
    if guarded:
        try:
            float(t)
        except ValueError:
            raise ValueError("unparsed")
        finally:
            if not t:
                return 0.0      # noqa: B012 -- swallows the raise
        raise ValueError("parsed")
    return 1.0


def _listed(xs: list[float], empty: bool = False) -> list[float]:
    if empty:
        return []
    return [*xs]


def _ranked(x: float) -> tuple[bool, str] | None:
    if x >= 0:
        return None
    return x < -1, "negative"


def test_the_harness_takes_no_branch_with_a_way_out_for_an_always_raising_one():
    for check, fault, unguarded in ((_elif, lambda: _elif(-1.0), lambda: _elif(1.0, False)),  # an elif returns
                                    (_returning, lambda: _returning("x"), lambda: _returning("x", False)),  # the try
                                    (_scanned, lambda: _scanned([-1.0]), lambda: _scanned([], False)),  # the loop
                                    (_finally, lambda: _finally("x"), lambda: _finally("x", False))):  # its finally
        _decides(_here(check), fault, {unguarded: True}, raises=ValueError)
    _decides(_here(_listed), lambda: _listed([1.0]), {lambda: _listed([], True): True},     # a starred display
             fired=bool, silent=lambda found: not found)
    _decides(_here(_detailed), lambda: _detailed(-2.0), {lambda: _detailed(1.0): False},   # a message, its detail
             fired=lambda found: found is not None, silent=lambda found: found is None)
    _decides(_here(_ranked), lambda: _ranked(-2.0), {lambda: _ranked(1.0): True},          # led by a computed value
             fired=lambda found: found is not None and found[0], silent=lambda found: found is None)


def _swallowed(t: str) -> str | None:
    try:
        value = float(t)
    except ValueError:
        return None
    return "negative" if value < 0 else ""


def _notes(x: float, empty: bool = False) -> dict[str, str]:
    if empty:
        return {}
    return {"x": "negative" if x < 0 else "fine"}


def test_the_harness_fails_a_verdict_check_with_a_return_no_case_leaves_by():
    swallowed = _here(_swallowed)       # a handler's silent return swallows an error: some case must take it
    handler = next(node.lineno for node in swallowed.own() if isinstance(node, ast.Return) and isinstance(
        node.value, ast.Constant))
    assert check_problems(swallowed, (Plant(lambda: _swallowed("-1"), lambda: _swallowed("1"), fired=bool,
                                            silent=lambda found: not found),)) == [
        f"returns at lines [{handler}] of {swallowed.path} are no case's exit"]
    found = _here(_range)
    guards = tuple(Plant(fault, lambda: _range(0.0, None)) for fault in (
        lambda: _range(None, None), lambda: _range(2.0, None), lambda: _range(0.5, None)))
    last = max(node.lineno for node in found.own() if isinstance(node, ast.Return))
    assert check_problems(found, guards) == [f"returns at lines [{last - 1}, {last}] of {found.path} are no case's exit"]
    guard = Plant(lambda: _early_guard(-1.0), lambda: _early_guard(1.0), raises=ValueError)
    assert check_problems(_here(_early_guard), (guard,)) == []      # no verdict read: its returns need no case
    assert check_problems(found, (*guards, Plant(lambda: _range(0.5, 1.0, False), lambda: _range(0.5, 1.0)))) == []
    early = _here(_early)       # its silent literal `if empty` return, which the fault went past, needs no case
    hop = next(node.lineno for node in early.own() if isinstance(node, ast.Return) and isinstance(node.value, ast.Call))
    assert check_problems(early, (Plant(lambda: _early(-1.0), lambda: _early(1.0)),)) == [
        f"returns at lines [{hop}] of {early.path} are no case's exit"]
    notes = _here(_notes)      # silent or a fire by the plant's own reader, not by type
    empty = next(node.lineno for node in notes.own() if isinstance(node, ast.Return) and isinstance(
        node.value, ast.Dict) and not node.value.keys)
    for silent, uncovered in ((lambda v: "negative" not in v.values(), []), (lambda v: v == {"x": "fine"}, [empty])):
        plant = Plant(lambda: _notes(-1.0), lambda: _notes(1.0), fired=lambda v: "negative" in v.values(), silent=silent)
        assert check_problems(notes, (plant,)) == [
            f"returns at lines {uncovered} of {notes.path} are no case's exit"] * bool(uncovered)
    cleaned = (Plant(lambda: _cleaned(-1.0), lambda: _cleaned(0.5)), Plant(lambda: _cleaned(2.0), lambda: _cleaned(0.5)))
    assert check_problems(_here(_cleaned), cleaned) == []       # a return's way out through a `with` and a `finally`
    one = _here(_one_line)      # falling off the end on a return's line is not that return
    assert check_problems(one, (Plant(lambda: _one_line(-1.0), lambda: _one_line(1.0)),)) == []
    assert check_problems(one, (Plant(lambda: _one_line(1.0), lambda: _one_line(2.0), fired=lambda v: v is None,
                                      silent=lambda v: v is None),)) == [
        f"returns at lines [{one.node.end_lineno}] of {one.path} are no case's exit"]
