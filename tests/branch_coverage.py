"""Branch coverage of selected functions, for the rule model's coverage gate (`tests/test_rulecheck.py`).

What the gate needs: which branches of the engine's rules (`tensor_engine/rules.py` and the modelled primitives'
`forward` / `delta` / `backward` / `param_activation`) ran while the differential test's queries were evaluated.
`coverage.py` is not a dependency, so this module records it with `sys.monitoring` (Python 3.12+).

A *branch* is an arm of a statement-level or expression-level conditional, found in the source (`ast`), not in the
bytecode, so it is stable across Python versions and a reviewed exception names it by its source text:

* ``if`` / ``elif`` / ``else``: the arm ``true`` (the body ran) and the arm ``false`` (the condition failed: the
  ``else`` body, or the code after the ``if``);
* a conditional expression ``a if c else b``: the same two arms;
* an ``except`` handler: the arm ``except <type>``.

Not tracked (stated, not hidden): the short-circuit operands of ``and`` / ``or`` inside one condition (the ``if`` as a
whole is tracked), the ``if`` filters of comprehensions, ``for`` / ``while`` loops (entered or not) and dictionary
dispatch. A branch is *taken* if some conditional jump whose source lies in the condition's source span lands inside
the body (``true``) or outside body and condition (``false``), as `sys.monitoring`'s BRANCH events report it, while
the recorder is ``on``.

Which functions count: the ones named as ``rule_functions`` (so a rule method that never ran is reported), plus every
function of the watched files that was entered while the recorder was ``on`` (the helpers the rules call).
"""
from __future__ import annotations

import ast
import contextlib
import functools
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

HAVE_MONITORING = hasattr(sys, "monitoring")

Span = tuple[int, int, int, int]       # (line, col, end line, end col), columns in UTF-8 bytes as `ast` and `co_positions`


@dataclass(frozen=True)
class Arm:
    """One branch: ``arm`` of the conditional ``test`` (its source text) in ``function`` of ``file``."""
    file: str
    function: str
    kind: str          # "if", "ifexp" or "except"
    test: str
    arm: str           # "true", "false", or "except <type>"
    line: int          # first line of the conditional (a hint for a human, not part of the key)

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        """(file, function, kind, condition's source text, arm): what a reviewed exception names. The text is the source's
        own (whitespace collapsed), not `ast.unparse`'s, which differs between Python versions; a condition repeated
        in one function gets ``#2``, ``#3`` ... after its text."""
        return (self.file, self.function, self.kind, self.test, self.arm)

    def __str__(self) -> str:
        return f"{self.file}:{self.line} {self.function}: {self.kind} `{self.test}` -> {self.arm}"


def _span(node: ast.AST) -> Span:
    return (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)


def _body_span(stmts: list[ast.stmt]) -> Span:
    return (stmts[0].lineno, stmts[0].col_offset, stmts[-1].end_lineno, stmts[-1].end_col_offset)


def _inside(pos: tuple, span: Span) -> bool:
    """Whether the instruction position (line, end line, col, end col from `co_positions`) lies in ``span``."""
    line, end_line, col, end_col = pos
    if line is None or col is None or end_line is None or end_col is None:
        return False
    return (line, col) >= (span[0], span[1]) and (end_line, end_col) <= (span[2], span[3])


@dataclass
class _Cond:
    arm_true: Arm
    arm_false: Arm
    test: Span
    body: Span


@dataclass
class _Handler:
    arm: Arm
    body: Span


class _Collector(ast.NodeVisitor):
    """The conditionals of one file, grouped by the function that lexically contains them."""

    def __init__(self, file: str, source: str):
        self.file = file
        self.source = source
        self.seen: dict[tuple[str, str, str], int] = {}
        self.stack: list[str] = []
        self.conds: dict[str, list[_Cond]] = {}
        self.handlers: dict[str, list[_Handler]] = {}
        self.functions: set[str] = set()

    def _owner(self) -> str:
        """The enclosing function's (or class body's) qualified name, without `<locals>` markers."""
        return ".".join(self.stack) if self.stack else "<module>"

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.stack.append(node.name)
        self.functions.add(self._owner())
        self.generic_visit(node)
        self.stack.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def _text(self, node, kind: str) -> str:
        """The source text of a condition, whitespace collapsed; ``#n`` for its n-th occurrence in the function."""
        text = " ".join((ast.get_source_segment(self.source, node) or ast.unparse(node)).split())
        key = (self._owner(), kind, text)
        self.seen[key] = self.seen.get(key, 0) + 1
        return text if self.seen[key] == 1 else f"{text} #{self.seen[key]}"

    def _cond(self, node, kind: str, then: Span) -> None:
        text = self._text(node.test, kind)
        mk = lambda arm: Arm(self.file, self._owner(), kind, text, arm, node.lineno)      # noqa: E731
        self.conds.setdefault(self._owner(), []).append(_Cond(mk("true"), mk("false"), _span(node.test), then))

    def visit_If(self, node: ast.If) -> None:
        self._cond(node, "if", _body_span(node.body))
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self._cond(node, "ifexp", _span(node.body))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        typ = self._text(node.type, "except") if node.type is not None else "BaseException"
        arm = Arm(self.file, self._owner(), "except", typ, f"except {typ}", node.lineno)
        self.handlers.setdefault(self._owner(), []).append(_Handler(arm, _span(node)))
        self.generic_visit(node)


@functools.cache
def _collected(file: str, source: str) -> _Collector:
    """The conditionals of ``source`` (named ``file``), parsed once per process for every recorder: a visited
    collector is only read."""
    collector = _Collector(file, source)
    collector.visit(ast.parse(source))
    return collector


def _code_objects(module: types.ModuleType) -> list[types.CodeType]:
    """The code objects of the functions the module defines (module level and class bodies, nested functions,
    lambdas and comprehensions through `co_consts`, decorated functions through ``__wrapped__``)."""
    filename = module.__file__
    found: list[types.CodeType] = []

    def add_code(code: types.CodeType) -> None:
        if code.co_filename != filename:
            return
        found.append(code)
        for const in code.co_consts:
            if isinstance(const, types.CodeType):
                add_code(const)

    def add_object(obj) -> None:
        obj = getattr(obj, "__func__", obj)
        obj = getattr(obj, "fget", obj)
        if callable(obj) and not isinstance(obj, type) and hasattr(obj, "__wrapped__"):
            add_object(obj.__wrapped__)     # a decorated function (`functools.wraps`, a cache): its own body too
        if isinstance(obj, types.FunctionType):
            add_code(obj.__code__)
        elif isinstance(obj, type) and obj.__module__ == module.__name__:
            for member in vars(obj).values():
                add_object(member)

    for value in vars(module).values():
        add_object(value)
    return found


class BranchRecorder:
    """Records the branches taken in the functions of ``modules`` while ``on``. Use as a context manager (it installs
    and removes the monitoring); `window()` marks the stretches whose branches count."""

    def __init__(self, modules: list[types.ModuleType], rule_functions: set[tuple[str, str]] = frozenset(),
                 root: Path | None = None):
        """``modules``: the watched modules. ``rule_functions``: (file relative to ``root``, qualified name) of the
        functions that always count, run or not (e.g. ``("tensor_engine/primitives/linear.py", "Linear.forward")``)."""
        assert HAVE_MONITORING, "branch recording needs sys.monitoring (Python 3.12+)"
        self.modules = modules
        self.root = (root or Path(__file__).resolve().parent.parent).resolve()
        self.rule_functions = set(rule_functions)
        self.files = {m.__file__: self._relative(m.__file__) for m in modules}
        self.collectors: dict[str, _Collector] = {}
        for module in modules:
            source = Path(module.__file__).read_text(encoding="utf-8")
            self.collectors[module.__file__] = _collected(self.files[module.__file__], source)
        self._depth = 0
        self._branches: set[tuple[types.CodeType, int, int]] = set()
        self._handled: set[tuple[types.CodeType, int]] = set()
        self._entered: set[tuple[str, str]] = set()
        self._positions: dict[types.CodeType, list] = {}
        self._entries: dict[tuple, int | None] = {}
        self._tool: int | None = None

    def _relative(self, filename: str) -> str:
        try:
            return Path(filename).resolve().relative_to(self.root).as_posix()
        except ValueError:
            return Path(filename).as_posix()

    # ----- recording ----------------------------------------------------------------------------------------------
    def __enter__(self) -> "BranchRecorder":
        mon = sys.monitoring
        for tool in (3, 4, 2):
            try:
                mon.use_tool_id(tool, "branch_coverage")
            except ValueError:
                continue
            self._tool = tool
            break
        else:
            raise RuntimeError("no free sys.monitoring tool id")
        events = mon.events
        branch = [getattr(events, name) for name in ("BRANCH_LEFT", "BRANCH_RIGHT") if hasattr(events, name)]
        branch = branch or [events.BRANCH]
        for event in branch:
            mon.register_callback(self._tool, event, self._on_branch)
        mon.register_callback(self._tool, events.PY_START, self._on_start)
        mon.register_callback(self._tool, events.EXCEPTION_HANDLED, self._on_handled)
        local = events.PY_START
        for event in branch:
            local |= event
        self._watched = {}
        for module in self.modules:
            for code in _code_objects(module):
                mon.set_local_events(self._tool, code, local)
                self._watched[code] = module.__file__
        mon.set_events(self._tool, events.EXCEPTION_HANDLED)
        global _current
        self._previous, _current = _current, self
        return self

    def __exit__(self, *exc) -> None:
        global _current
        _current = self._previous
        mon = sys.monitoring
        for code in self._watched:
            mon.set_local_events(self._tool, code, 0)
        mon.set_events(self._tool, 0)
        for event in (*(getattr(mon.events, n) for n in ("BRANCH_LEFT", "BRANCH_RIGHT", "BRANCH") if hasattr(mon.events, n)),
                      mon.events.PY_START, mon.events.EXCEPTION_HANDLED):
            mon.register_callback(self._tool, event, None)
        mon.free_tool_id(self._tool)

    def _on_branch(self, code, offset, destination) -> None:
        if self._depth:
            self._branches.add((code, offset, destination))

    def _on_start(self, code, offset) -> None:
        if self._depth:
            self._entered.add((code.co_filename, code.co_qualname))

    def _on_handled(self, code, offset, exception) -> None:
        if self._depth and code in self._watched:
            self._handled.add((code, offset))

    @contextlib.contextmanager
    def window(self) -> Iterator[None]:
        """Branches (and entered functions) count while inside."""
        self._depth += 1
        try:
            yield
        finally:
            self._depth -= 1

    @contextlib.contextmanager
    def outside(self) -> Iterator[None]:
        """Branches (and entered functions) do not count while inside, even within a window."""
        saved, self._depth = self._depth, 0
        try:
            yield
        finally:
            self._depth = saved

    # ----- reporting ----------------------------------------------------------------------------------------------
    def _position(self, code: types.CodeType, offset: int) -> tuple:
        table = self._positions.get(code)
        if table is None:
            table = self._positions[code] = list(code.co_positions())
        line, end_line, col, end_col = table[offset // 2] if offset // 2 < len(table) else (None,) * 4
        return (line, end_line, col, end_col)

    def _first_position(self, code: types.CodeType, offset: int) -> tuple:
        """The position of the first instruction at or after ``offset`` that has one (a handler starts with a
        `PUSH_EXC_INFO` that has none)."""
        self._position(code, 0)
        for pos in self._positions[code][offset // 2:]:
            line, end_line, col, end_col = pos
            if line is not None and col is not None:
                return (line, end_line, col, end_col)
        return (None,) * 4

    def _entry(self, code: types.CodeType, span: Span) -> int | None:
        """The offset of the first instruction of ``code`` whose position lies in ``span``."""
        key = (code, span)
        if key not in self._entries:
            self._position(code, 0)
            self._entries[key] = next((2 * i for i, (line, end_line, col, end_col) in enumerate(self._positions[code])
                                       if _inside((line, end_line, col, end_col), span)), None)
        return self._entries[key]

    def _operand(self, code: types.CodeType, offset: int, test: Span) -> bool:
        """Whether the instruction at ``offset`` lies strictly inside the condition's span (an operand of it)."""
        pos = self._position(code, offset)
        return _inside(pos, test) and (pos[0], pos[2], pos[1], pos[3]) != test

    def arms(self) -> list[tuple[Arm, bool]]:
        """Every branch of every counted function, with whether it was taken."""
        by_file: dict[str, list[tuple]] = {}
        for code, src, dst in self._branches:
            by_file.setdefault(self._watched[code], []).append((code, self._position(code, src), dst))
        handled_by_file: dict[str, list[tuple]] = {}
        for code, offset in self._handled:
            handled_by_file.setdefault(self._watched[code], []).append(self._first_position(code, offset))
        out = []
        for filename, collector in self.collectors.items():
            rel = self.files[filename]
            counted = {name for (f, name) in self.rule_functions if f == rel}
            counted |= {self._qual(name) for (f, name) in self._entered if f == filename}
            jumps = by_file.get(filename, [])
            for owner, conds in collector.conds.items():
                if owner not in counted:
                    continue
                for cond in conds:
                    inside = [(c, d) for c, s, d in jumps if _inside(s, cond.test)]
                    # The body is entered at its first instruction. Any other landing is the other arm, except one
                    # on an operand inside the condition itself (`a and b`: the jump after `a` lands on `b`); an
                    # implicit return at the end of a function can carry the position of the whole condition.
                    true = any(d == self._entry(c, cond.body) for c, d in inside)
                    false = any(d != self._entry(c, cond.body) and not self._operand(c, d, cond.test)
                                for c, d in inside)
                    out.append((cond.arm_true, true))
                    out.append((cond.arm_false, false))
            for owner, handlers in collector.handlers.items():
                if owner not in counted:
                    continue
                for handler in handlers:
                    taken = any(_inside(p, handler.body) for p in handled_by_file.get(filename, []))
                    out.append((handler.arm, taken))
        return out

    @staticmethod
    def _qual(name: str) -> str:
        """A function's name without its ``<locals>`` markers (the AST owner and `co_qualname` agree on the rest)."""
        return name.replace(".<locals>", "")


def unreviewed(arms: list[tuple[Arm, bool]], reviewed) -> str | None:
    """The coverage gate's failure: each arm of ``arms`` (`BranchRecorder.arms`) not taken and whose key is not in
    ``reviewed``, with its key; None when every arm ran or is reviewed."""
    missing = sorted((arm for arm, taken in arms if not taken and arm.key not in reviewed), key=lambda arm: arm.key)
    return "\n".join(f"  {arm}\n    key = {arm.key}" for arm in missing) or None


_current: BranchRecorder | None = None


@contextlib.contextmanager
def window() -> Iterator[None]:
    """The branches run inside count for the active recorder (`BranchRecorder` as a context manager); nothing if none."""
    if _current is None:
        yield
    else:
        with _current.window():
            yield


@contextlib.contextmanager
def outside() -> Iterator[None]:
    """The branches run inside do not count for the active recorder (`BranchRecorder.outside`); nothing if none."""
    if _current is None:
        yield
    else:
        with _current.outside():
            yield


@contextlib.contextmanager
def compared():
    """Publish a call's observations only after its query and comparison value both exist."""
    recorder = _current
    if recorder is None:
        yield
        return
    branches, entered, handled = recorder._branches, recorder._entered, recorder._handled
    recorder._branches, recorder._entered, recorder._handled = set(), set(), set()
    try:
        yield
        branches.update(recorder._branches)
        entered.update(recorder._entered)
        handled.update(recorder._handled)
    finally:
        recorder._branches, recorder._entered, recorder._handled = branches, entered, handled
