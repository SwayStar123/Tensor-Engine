"""Static source checker: CLAUDE.md's rules and the review history's recurring bug classes as AST invariants.

Each rule yields `Violation`s keyed by (rule, path, scope); `tools/code_check_allow.py` lists the tolerated ones with a
reason and only shrinks: `tests/test_code_check.py` fails on a new violation and on a stale entry.
`python -m tools.code_check [--rule R] [--list]` prints counts per rule, or every site.
A function whose ``def`` line carries ``# boundary: float — <why>`` is an explicit float output boundary of the exact
layer: float-in-exact skips its body and its overrides in the same file; the comment on a line of its own at column 0
marks the whole module.
"""
from __future__ import annotations

import ast
import builtins
import functools
import importlib.util
import io
import json
import re
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE, TESTS = "tensor_engine", "tests"
# the exact-rational layer (CLAUDE.md, "Where things are": the LP is exact rational)
EXACT = ("tensor_engine/solve.py", "tensor_engine/exponents.py", "tensor_engine/calculus.py", "tensor_engine/sde.py",
         "tensor_engine/parameterization.py", "tensor_engine/rulelang/", "tensor_engine/claims/")
# the one place names may become structure: the frontend's module-type mapping
NAME_MAPPERS = ("tensor_engine/frontend.py", "tensor_engine/fx_ops.py", "tensor_engine/fx_rewrites.py")
NUMERIC_ROOTS = {"torch", "numpy", "scipy"}       # execution / measurement libraries
EXECUTION_MODULES = re.compile(r"tensor_engine\.(torch_\w+|validate|probes|fused_reference)$")
MEASURING = re.compile(r"(^|\.)(autograd|func|randn\w*|rand|randint|normal_|manual_seed|backward)(\.|$)")
MATH_EXACT = {"gcd", "lcm", "comb", "perm", "isqrt", "factorial", "prod", "floor", "ceil", "inf"}
ROLE = re.compile(r"(attn|attention|embed\w*|wte|wpe|lm_head|head|heads|norm|ln_?\w?|layernorm|mlp|ffn|fc|proj|"
                  r"[qkvo]_proj|qkv|query|key|value|router|gate|experts?|up|down|readout|unembed|bias|weight|"
                  r"c_attn|c_proj|c_fc)\d*")         # one dotted component of a parameter or module name
BOUNDARY = re.compile(r"#\s*boundary:\s*(float)\b")
TIGHT = 1e-4                                      # tolerances at or below this are round-off bands, not statistical
TOL_KEYS = {"rel", "abs", "rtol", "atol", "rel_tol", "abs_tol"}
DUP_MIN_NODES = 40                                # near-duplicate functions: at least this many AST nodes


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    scope: str
    line: int
    message: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.rule, self.path, self.scope


@dataclass(frozen=True)
class Rule:
    name: str
    why: str


RULES = {r.name: r for r in (
    Rule("bare-except", "CLAUDE.md 'no silent fallbacks': a bare except also swallows KeyboardInterrupt and bugs"),
    Rule("broad-except", "an `except Exception` that does not re-raise turns an engine bug into a silent fallback"),
    Rule("swallow-except", "a handler turning a built-in error (a bug's signature) into a constant hides the bug"),
    Rule("getattr-default", "a getattr default on a rule-facing object silently fills in a missing hook or attr"),
    Rule("attrs-default", "an `op.attrs.get(k, default)` fills a missing op attribute instead of refusing (#28)"),
    Rule("float-in-exact", "the exact layer computes in Fraction: a float, math or numpy value there is inexact"),
    Rule("float-equality", "== / != against a float literal tests round-off, not the quantity"),
    Rule("numeric-in-derivation", "theory-only engine: derivation may not execute numerics (#442 N1 used autograd)"),
    Rule("derivation-imports-execution", "the derivation layer must import without torch or the executors"),
    Rule("role-from-name", "CLAUDE.md: roles are derived from graph structure, never from names"),
    Rule("constant-hook", "a Primitive hook with a constant default is a per-family special case (CLAUDE.md)"),
    Rule("handwritten-exponent", "tests compare against the derivation, never hand-written exponents (CLAUDE.md)"),
    Rule("count-only-test", "a test asserting only counts does not test what it claims (CLAUDE.md)"),
    Rule("unconditional-skip", "an unconditional skip is a silent opt-out (CLAUDE.md)"),
    Rule("xfail-not-strict", "a non-strict xfail passes silently once the bug is fixed or changes"),
    Rule("bare-tolerance", "a loose tolerance literal names no calibrated band (CLAUDE.md, 'Experiment protocol')"),
    Rule("semicolon", "CLAUDE.md: no `;`-chained lines"),
    Rule("dead-code", "CLAUDE.md: no dead code (a def no file names)"),
    Rule("duplicate-function", "CLAUDE.md: no duplication (functions equal up to renaming)"),
    # the off-the-shelf layer: ruff, pinned in pyproject's dev extra, with the codes selected in [tool.ruff.lint]
    Rule("ruff-F401", "CLAUDE.md 'no dead code': an unused import"),
    Rule("ruff-F841", "CLAUDE.md 'no dead code': a local assigned and never read (often a forgotten check)"),
)}


# ----- the walk ------------------------------------------------------------------------------------------------------
class Source:
    """One parsed file: its tree, parents, enclosing scope per node and boundary-marked functions."""

    def __init__(self, path: str, text: str):
        self.path, self.text = path, text
        self.module, self.package = module_name(path), path.endswith("__init__.py")
        self.lines = text.splitlines()
        self.tree = ast.parse(text)
        self.parent: dict[ast.AST, ast.AST] = {}
        self.scope: dict[ast.AST, str] = {}
        self.boundary: dict[ast.AST, frozenset[str]] = {}
        self.nodes: list[ast.AST] = []
        self.marked = {(c.name, f.name): self._mark(f) for c in self.tree.body if isinstance(c, ast.ClassDef)
                       for f in c.body if isinstance(f, ast.FunctionDef) and self._mark(f)}
        module = {m.group(1) for line in self.lines if (m := BOUNDARY.match(line))}
        self.outer: dict[ast.AST, ast.FunctionDef] = {}         # the outermost function a node sits in
        self.inside: dict[ast.FunctionDef, list[ast.AST]] = defaultdict(list)    # every node under each function
        self._index(self.tree, "<module>", frozenset(module), ())

    def _mark(self, node) -> frozenset[str]:
        found = BOUNDARY.search(self.lines[node.lineno - 1])
        return frozenset({found.group(1)}) if found else frozenset()

    def _inherited(self, cls: ast.ClassDef, name: str) -> frozenset[str]:
        """The marks of the method ``name`` on ``cls``'s bases in this file (an override keeps its base's boundary)."""
        return frozenset().union(*(self.marked.get((dotted(b), name), frozenset()) for b in cls.bases))

    def _index(self, node, scope, marks, functions):
        for child in ast.iter_child_nodes(node):
            for fn in functions:
                self.inside[fn].append(child)
            if functions:
                self.outer[child] = functions[0]
            self.parent[child] = node
            inner, inner_marks = scope, marks
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner = child.name if scope == "<module>" else f"{scope}.{child.name}"
                inner_marks = marks | self._mark(child)
                if isinstance(node, ast.ClassDef) and not isinstance(child, ast.ClassDef):
                    inner_marks |= self._inherited(node, child.name)
            self.scope[child] = inner
            self.boundary[child] = inner_marks
            self.nodes.append(child)
            self._index(child, inner, inner_marks, functions + (child,) * isinstance(child, ast.FunctionDef))

    def imports(self, node) -> list[str]:
        """The modules an import names, and each ``module.name`` it takes (a submodule or an attribute)."""
        if isinstance(node, ast.Import):
            return [a.name for a in node.names]
        if not isinstance(node, ast.ImportFrom):
            return []
        if node.level:
            parts = self.module.split(".")[:len(self.module.split(".")) - node.level + self.package]
            stem = ".".join(parts + ([node.module] if node.module else []))
        else:
            stem = node.module
        return [stem] + [f"{stem}.{a.name}" for a in node.names]

    @functools.cached_property
    def commented(self) -> set[int]:
        """Lines carrying a comment."""
        return {t.start[0] for t in tokenize.generate_tokens(io.StringIO(self.text).readline)
                if t.type == tokenize.COMMENT}

    def module_level_imports(self):
        """Imports that run when the module loads (outside functions and ``if TYPE_CHECKING:``)."""
        return [n for n in self.nodes if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in self.outer
                and not any(dotted(i.test).endswith("TYPE_CHECKING") for i in self.ancestors(n, ast.If))]

    def ancestors(self, node, kinds):
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, kinds):
                yield node

    def at(self, rule, node, message) -> Violation:
        return Violation(rule, self.path, self.scope.get(node, "<module>"), node.lineno, message)

    def segment(self, node) -> str:
        return ast.get_source_segment(self.text, node) or ""

    def enclosing(self, node, kinds):
        return next(self.ancestors(node, kinds), None)


def dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return dotted(node.func) + "()"
    return ""


def in_exact(path: str) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in EXACT)


def is_float_literal(node) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, float)


# ----- rule 1: no silent fallbacks -----------------------------------------------------------------------------------
RULE_HIERARCHIES = ("tensor_engine/primitives/", "tensor_engine/calculus.py")   # CLAUDE.md: where knowledge lives
BUILTIN_ERRORS = {n for n in dir(builtins) if n.endswith("Error") or n == "StopIteration"}


def attr_key(node) -> str | None:
    """``k`` of ``<x>.attrs.get("k", ...)`` / ``<x>.attrs["k"]`` / ``"k" in <x>.attrs``."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
        target, key = node.func.value, node.args[0] if node.args else None
    elif isinstance(node, ast.Subscript):
        target, key = node.value, node.slice
    elif isinstance(node, ast.Compare) and isinstance(node.ops[0], (ast.In, ast.NotIn)):
        target, key = node.comparators[0], node.left
    else:
        return None
    ok = dotted(target).endswith("attrs") and isinstance(key, ast.Constant) and isinstance(key.value, str)
    return key.value if ok else None


def attr_usage(sources) -> set[str]:
    """Op attributes the engine treats as always set: read by subscript somewhere, never tested for presence."""
    read, tested = set(), set()
    for src in sources:
        for node in src.nodes:
            key = attr_key(node)
            if key and isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                read.add(key)
            elif key and isinstance(node, ast.Compare):
                tested.add(key)
    return read - tested


def silent_fallbacks(src: Source, required: set[str]):
    for node in src.nodes:
        if isinstance(node, ast.ExceptHandler):
            names = {dotted(t) for t in (node.type.elts if isinstance(node.type, ast.Tuple) else [node.type])} \
                if node.type else set()
            if node.type is None:
                yield src.at("bare-except", node, "bare except")
            elif any(isinstance(n, ast.Raise) for n in ast.walk(node)):
                continue
            elif names & {"Exception", "BaseException"}:
                yield src.at("broad-except", node, f"except {', '.join(sorted(names))} without re-raise")
            elif names & BUILTIN_ERRORS and swallows(node) and not handled(src, node, names):
                yield src.at("swallow-except", node, f"except {', '.join(sorted(names))}: {src.segment(node.body[0])}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and len(node.args) == 3 and constant(node.args[2]) and not dunder(node.args[1]) \
                and rule_facing(src, node.args[0]):
            yield src.at("getattr-default", node, src.segment(node))
        elif isinstance(node, ast.Call) and len(node.args) == 2 and attr_key(node) in required:
            yield src.at("attrs-default", node, src.segment(node))


def rule_facing(src: Source, node) -> bool:
    """An op, a primitive (``of(op)``), or ``self`` inside the two rule hierarchies (per-primitive, per-transform)."""
    if isinstance(node, ast.Name):
        return node.id in ("op", "producer") or node.id == "self" and src.path.startswith(RULE_HIERARCHIES)
    return call_name_of(node) == "of"


def dunder(node) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("__")


def call_name_of(node) -> str:
    return call_name(node) if isinstance(node, ast.Call) else ""


def constant(node) -> bool:
    """A literal, or a container (or empty builtin call) of literals only."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(constant(x) for x in node.elts)
    if isinstance(node, ast.Dict):
        return all(constant(x) for x in [*node.keys, *node.values] if x is not None)
    return isinstance(node, ast.Call) and dotted(node.func) in ("frozenset", "tuple", "dict", "set") and not node.args


def handled(src: Source, handler: ast.ExceptHandler, names: set[str]) -> bool:
    """The handler's silence is a decision the code states: a comment on its ``except`` line, a raise right after it
    or in the ``try``'s ``else``, a signal the same function raises itself, or a ``__contains__``."""
    if handler.lineno in src.commented:
        return True
    trial = src.parent.get(handler)
    if isinstance(trial, ast.Try) and any(isinstance(n, ast.Raise) for s in trial.orelse for n in ast.walk(s)):
        return True
    block = src.parent.get(trial)
    body = next((getattr(block, f) for f in ("body", "orelse", "finalbody")
                 if trial in getattr(block, f, ())), [])
    after = body[body.index(trial) + 1:body.index(trial) + 2] if trial in body else []
    if after and isinstance(after[0], ast.Raise):
        return True
    fn = src.enclosing(handler, (ast.FunctionDef,))
    raised = {dotted(n.exc.func if isinstance(n.exc, ast.Call) else n.exc) for n in ast.walk(fn or src.tree)
              if isinstance(n, ast.Raise) and n.exc is not None}
    return bool(names) and names <= raised or (fn is not None and fn.name in ("__contains__", "__bool__"))


def swallows(handler: ast.ExceptHandler) -> bool:
    body = [s for s in handler.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return not body or all(isinstance(s, (ast.Pass, ast.Continue)) or (isinstance(s, (ast.Return, ast.Assign)) and (
        s.value is None or constant(s.value))) for s in body)


# ----- rule 2: exactness ---------------------------------------------------------------------------------------------
def exactness(src: Source):
    exact = in_exact(src.path)
    aliases = {a.asname or a.name: a.name for n in src.nodes if isinstance(n, ast.Import) for a in n.names}
    for node in src.nodes:
        if isinstance(node, ast.Compare) and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in node.ops) \
                and any(is_float_literal(x) for x in [node.left, *node.comparators]) and not exact_scalar_test(node):
            yield src.at("float-equality", node, src.segment(node))
        if not exact or "float" in src.boundary.get(node, ()) or src.enclosing(node, (ast.FormattedValue,)):
            continue
        if is_float_literal(node) and not isinstance(src.parent.get(node), ast.UnaryOp) \
                and not dyadic_ordering(src, node):
            yield src.at("float-in-exact", node, f"float literal {src.segment(node)}")
        elif isinstance(node, ast.Call) and dotted(node.func) == "float":
            yield src.at("float-in-exact", node, src.segment(node))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (
                aliases.get(node.value.id) == "numpy" or (aliases.get(node.value.id) == "math"
                                                          and node.attr not in MATH_EXACT)):
            yield src.at("float-in-exact", node, src.segment(node))
        elif isinstance(node, ast.ImportFrom) and node.module == "math" \
                and {a.name for a in node.names} - MATH_EXACT:
            yield src.at("float-in-exact", node, src.segment(node))


def exact_scalar_test(node: ast.Compare) -> bool:
    """An executed scalar against a literal (``x.item() == 0.0``: the executed value is the subject), or a value
    against its own absence default (``d.get(k, 1.0) == 1.0``): the literal is the exact case tested."""
    sides = [node.left, *node.comparators]
    literals = {ast.dump(x) for x in sides if is_float_literal(x)}
    return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and (
        x.func.attr == "item" or (x.func.attr == "get" and len(x.args) == 2 and ast.dump(x.args[1]) in literals))
        for x in sides)


def dyadic_ordering(src: Source, node) -> bool:
    """A float literal in an ordering (``<``, ``<=``, ...) whose decimal is its binary value: it compares exactly."""
    parent = src.parent.get(node)
    value = node.operand.value if isinstance(node, ast.UnaryOp) else node.value
    return isinstance(parent, ast.Compare) and all(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in
                                                    parent.ops) and Fraction(repr(value)) == Fraction(value)


# ----- rule 3: layering ----------------------------------------------------------------------------------------------
def numeric_modules(sources: dict[str, Source]) -> set[str]:
    """Engine modules that import a numeric library anywhere (they execute or measure)."""
    return {src.module for src in sources.values() if any(
        t.split(".")[0] in NUMERIC_ROOTS for n in src.nodes for t in src.imports(n))}


def module_name(path: str) -> str:
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def theory_methods(base: Source, numeric: set[str], known: set[str]) -> set[str]:
    """`Primitive`'s rule methods: those above its first section header and in sections whose header names
    (`` `module` ``) only modules that run no numerics; the other sections serve execution and measurement."""
    cls = next(n for n in base.tree.body if isinstance(n, ast.ClassDef) and n.name == "Primitive")
    sections = [(i, re.findall(r"`([\w.]+)", line)) for i, line in enumerate(base.lines, 1)
                if cls.lineno < i <= cls.end_lineno and line.strip().startswith("# -----")]

    def resolves(name: str) -> str | None:     # `tp.program.LimitModel` -> the longest module prefix it names
        parts = name.split(".")
        candidates = [f"{pkg}.{'.'.join(parts[:k])}" for k in range(len(parts), 0, -1)
                      for pkg in ("tensor_engine", "tensor_engine.primitives")]
        return next((c for c in candidates if c in numeric or c in known), None)

    def theory(line: int) -> bool:
        named = [names for start, names in sections if start < line][-1:]
        return not named or not any(resolves(m) in numeric for m in named[0])
    return {n.name for n in cls.body if isinstance(n, ast.FunctionDef) and theory(n.lineno)}


def rule_method(src: Source, node, theory: set[str]) -> ast.FunctionDef | None:
    """The `Primitive` rule method (one named in ``theory``) that ``node`` sits in, if any."""
    method = src.enclosing(node, (ast.FunctionDef,))
    while method is not None and not isinstance(src.parent.get(method), ast.ClassDef):
        method = src.enclosing(method, (ast.FunctionDef,))
    return method if method is not None and method.name in theory else None


def rule_references(sources, theory: set[str]) -> set[tuple[str, str]]:
    """(module, function) pairs a primitive's rule method reads by a free name: the helpers a derivation reaches."""
    out = set()
    for src in sources:
        origin = {a.asname or a.name: src.imports(n)[0] for n in src.tree.body
                  if isinstance(n, ast.ImportFrom) and n.module for a in n.names}
        for node in src.nodes:
            method = rule_method(src, node, theory) if isinstance(node, ast.Name) else None
            if method and node.id not in bound_names(src, method):
                out.add((origin.get(node.id, src.module), node.id))
    return out


def bound_names(src: Source, fn: ast.FunctionDef) -> set[str]:
    """The function's parameters and the names it assigns."""
    return {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)} | {
        n.id for n in src.inside[fn] if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}


def layering(src: Source, derivation: set[str], theory: set[str], reached: set[str]):
    if src.module in derivation:
        for node in src.module_level_imports():
            loaded = [t for t in src.imports(node) if t.split(".")[0] == "torch" or EXECUTION_MODULES.match(t)]
            if loaded:
                yield src.at("derivation-imports-execution", node, f"module-level import of {loaded[0]}")
    if not src.path.startswith("tensor_engine/primitives/"):
        return
    for node in src.nodes:
        method = rule_method(src, node, theory)
        if isinstance(node, (ast.Attribute, ast.Name)) and dotted(node).split(".")[0] == "torch" \
                and MEASURING.search(dotted(node)) and not isinstance(src.parent.get(node), ast.Attribute):
            helper = src.outer.get(node)        # a module-level function, not a method
            if method:
                yield src.at("numeric-in-derivation", node, f"{dotted(node)} in rule method {method.name}")
            elif helper is not None and src.parent[helper] is src.tree and (src.module, helper.name) in reached:
                yield src.at("numeric-in-derivation", node, f"{dotted(node)} in {helper.name}, read by a rule method")
        elif method and isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                t.split(".")[0] in NUMERIC_ROOTS for t in src.imports(node)):
            yield src.at("numeric-in-derivation", node, f"{src.segment(node)} in rule method {method.name}")


def derivation_closure(sources: dict[str, Source]) -> set[str]:
    """Modules `tensor_engine.solve` (the derivation) imports at module level, transitively."""
    modules = {s.module: s for s in sources.values()}
    seen, stack = set(), ["tensor_engine.solve"]
    while stack:
        name = stack.pop()
        if name in seen or name not in modules:
            continue
        seen.add(name)
        stack += [".".join(t.split(".")[:k]) for node in modules[name].module_level_imports()
                  for t in modules[name].imports(node) for k in range(1, t.count(".") + 2)]
    return seen


# ----- rule 4: no roles from names -----------------------------------------------------------------------------------
def names_a_name(node) -> bool:
    text = dotted(node).lower()
    return bool(text) and re.search(r"(^|[._])(\w*name\w*|target|qualname|key|path|prefix)$", text) is not None


def roles_from_names(src: Source):
    if src.path in NAME_MAPPERS:
        return
    for node in src.nodes:
        literals, subjects = [], []
        if isinstance(node, ast.Compare):
            for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)):
                    for side in (left, right):
                        items = side.elts if isinstance(side, (ast.Tuple, ast.List, ast.Set)) else [side]
                        literals += [x for x in items if isinstance(x, ast.Constant) and isinstance(x.value, str)]
                        subjects += [side] if not isinstance(side, (ast.Constant, ast.Tuple, ast.List, ast.Set)) else []
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("startswith", "endswith") and node.args:
            arg = node.args[0]
            literals = [x for x in (arg.elts if isinstance(arg, ast.Tuple) else [arg])
                        if isinstance(x, ast.Constant) and isinstance(x.value, str)]
            subjects = [node.func.value]
        roles = [x for x in literals if any(ROLE.fullmatch(c) for c in x.value.lower().split(".") if c)]
        if roles and any(names_a_name(s) for s in subjects):
            yield src.at("role-from-name", node, src.segment(node))


# ----- rule 5: no constant-default hooks -----------------------------------------------------------------------------
def constant_hooks(src: Source):
    if src.path != "tensor_engine/primitives/base.py":
        return
    cls = next(n for n in src.tree.body if isinstance(n, ast.ClassDef) and n.name == "Primitive")
    for fn in cls.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_") or len(fn.args.args) < 2:
            continue                # private, or class metadata taking only self
        body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        if len(body) == 1 and (isinstance(body[0], ast.Pass) or isinstance(body[0], ast.Return) and (
                body[0].value is None or constant(body[0].value))):
            yield Violation("constant-hook", src.path, f"Primitive.{fn.name}", fn.lineno, src.segment(body[0]))


# ----- rule 6: test honesty ------------------------------------------------------------------------------------------
DERIVE = re.compile(r"^(derive(_\w+)?|parameterize)$")       # the engine's derivation entry points
RANDOM = re.compile(r"^(randn\w*|rand|randint|randperm|normal|standard_normal|gauss|multivariate_normal|uniform)$")
CHECKS = re.compile(r"(^|\.)(assert_\w+|fail|raises|approx)$")    # assertion calls that are not counts


def call_name(node: ast.Call) -> str:
    return dotted(node.func).rsplit(".", 1)[-1]


def functions(src: Source) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in src.nodes if isinstance(n, ast.FunctionDef)}


def closure(src: Source, direct) -> set[str]:
    """Names of this file's functions that satisfy ``direct`` or call one that does (a fixpoint over the file)."""
    defs = functions(src)
    calls = {name: {call_name(c) for c in src.inside[fn] if isinstance(c, ast.Call)} for name, fn in defs.items()}
    found = {name for name, fn in defs.items() if direct(src.inside[fn])}
    while grown := {n for n, called in calls.items() if n not in found and called & found}:
        found |= grown
    return found


def fraction_literal(node) -> bool:
    return isinstance(node, ast.Call) and dotted(node.func) in ("Fraction", "F") and bool(node.args) and all(
        isinstance(a, ast.Constant) or (isinstance(a, ast.UnaryOp) and isinstance(a.operand, ast.Constant))
        for a in node.args)


def literal_exponents(node) -> bool:
    """A Fraction literal, or a container of Fraction and number literals holding at least one Fraction."""
    if fraction_literal(node):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
        leaves = node.values if isinstance(node, ast.Dict) else node.elts
        return any(literal_exponents(x) for x in leaves) and all(
            literal_exponents(x) or isinstance(x, ast.Constant)
            or (isinstance(x, ast.UnaryOp) and isinstance(x.operand, ast.Constant)) for x in leaves)
    return False


def root(node) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def consumed_derivations(nodes: list[ast.AST], deriving: set[str]) -> set[str]:
    """Names bound from a derivation (a `DERIVE` call, or a file helper making one) that the test also hands to
    another call: the derivation is an input to the test's subject, so its exponents are not the subject."""
    def derives(value):
        return any(isinstance(c, ast.Call) and (DERIVE.match(call_name(c)) or call_name(c) in deriving)
                   for c in ast.walk(value))
    bound = set()
    for node in nodes:
        if isinstance(node, ast.Assign) and derives(node.value):
            bound |= {n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    handed = {n.id for c in nodes if isinstance(c, ast.Call) and not DERIVE.match(call_name(c))
              for a in [*c.args, *(k.value for k in c.keywords)] for n in [a] if isinstance(n, ast.Name)}
    return bound & handed


def strict_by_hand(src: Source, node) -> bool:
    """An imperative xfail in a function that also fails or asserts on its other branch."""
    fn = src.enclosing(node, (ast.FunctionDef,))
    return fn is not None and any(isinstance(n, ast.Assert) or (isinstance(n, ast.Call) and dotted(n.func) in (
        "pytest.fail", "fail")) for n in ast.walk(fn))


def is_count(node) -> bool:
    """``len(x) <op> literal`` or ``len(x)``; ``len(set(...))`` is a distinctness check, not a count."""
    if isinstance(node, ast.Compare):
        return is_count(node.left) and all(isinstance(c, ast.Constant) for c in node.comparators)
    return isinstance(node, ast.Call) and dotted(node.func) == "len" and not (
        node.args and isinstance(node.args[0], ast.Call) and dotted(node.args[0].func) in ("set", "frozenset"))


def rounding_of(call: ast.Call, tol: float) -> bool:
    """The tolerance is the rounding of a decimal literal the call compares against (``approx(1.0156, abs=1e-3)``)."""
    for arg in call.args:
        if is_float_literal(arg):
            text = repr(abs(arg.operand.value if isinstance(arg, ast.UnaryOp) else arg.value))
            k = len(text.split(".")[1]) if "." in text and "e" not in text else 0
            if k and 0.5 * 10 ** -k <= tol <= 10 ** (1 - k):
                return True
    return False


def test_honesty(src: Source):
    if src.path == "tests/references.py":
        return
    deriving = closure(src, lambda nodes: any(isinstance(c, ast.Call) and DERIVE.match(call_name(c)) for c in nodes))
    random = closure(src, lambda nodes: any(isinstance(c, ast.Call) and RANDOM.match(call_name(c)) for c in nodes))
    consumed = {fn: consumed_derivations(src.inside[fn], deriving) for fn in test_functions(src)}
    for node in src.nodes:
        fn = src.outer.get(node)
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and fn in consumed \
                and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in node.test.ops):
            sides = [node.test.left, *node.test.comparators]
            if any(literal_exponents(x) for x in sides) and any(root(x) in consumed[fn] for x in sides):
                yield src.at("handwritten-exponent", node, src.segment(node.test)[:120])
        elif isinstance(node, ast.Call):
            name = dotted(node.func)
            kwargs = {k.arg: k.value for k in node.keywords}
            if name in ("pytest.skip", "skip") and not src.enclosing(
                    node, (ast.If, ast.IfExp, ast.Try, ast.With, ast.ExceptHandler)):
                yield src.at("unconditional-skip", node, src.segment(node)[:120])
            elif name == "pytest.mark.skip" and not src.enclosing(node, (ast.If, ast.IfExp)):
                yield src.at("unconditional-skip", node, src.segment(node)[:120])
            elif name == "pytest.mark.xfail" and not (
                    isinstance(kwargs.get("strict"), ast.Constant) and kwargs["strict"].value is True):
                yield src.at("xfail-not-strict", node, src.segment(node)[:120])
            elif name == "pytest.xfail" and not strict_by_hand(src, node):
                yield src.at("xfail-not-strict", node, src.segment(node)[:120])
            outer = src.enclosing(node, (ast.FunctionDef,))
            negated = isinstance(src.parent.get(node), ast.UnaryOp) and isinstance(src.parent[node].op, ast.Not)
            if outer is None or negated or not ({outer.name, fn.name} & random):
                continue                # a sampled statistic only; `not allclose(...)` asserts a difference
            for key in sorted(TOL_KEYS & kwargs.keys()):
                value = kwargs[key]
                if isinstance(value, ast.Constant) and isinstance(value.value, (int, float)) \
                        and not isinstance(value.value, bool) and value.value > TIGHT \
                        and not rounding_of(node, value.value):
                    yield src.at("bare-tolerance", value, f"{name}({key}={src.segment(value)})")
        elif isinstance(node, ast.Attribute) and dotted(node) in ("pytest.mark.xfail", "pytest.mark.skip") \
                and not isinstance(src.parent.get(node), ast.Call) and not src.enclosing(node, (ast.If, ast.IfExp)):
            rule = "xfail-not-strict" if node.attr == "xfail" else "unconditional-skip"
            yield src.at(rule, node, dotted(node))
    for fn in consumed:
        asserts = [n.test for n in src.inside[fn] if isinstance(n, ast.Assert)]
        checks = [c for c in src.inside[fn] if isinstance(c, ast.Call) and CHECKS.search(dotted(c.func))]
        if asserts and all(is_count(a) for a in asserts) and not checks:
            yield src.at("count-only-test", fn, f"{fn.name}: only len() asserts")


def test_functions(src: Source):
    return [n for n in src.tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")] + [
        f for c in src.tree.body if isinstance(c, ast.ClassDef) for f in c.body
        if isinstance(f, ast.FunctionDef) and f.name.startswith("test")]


# ----- rule 7: hygiene -----------------------------------------------------------------------------------------------
def semicolons(src: Source):
    if ";" not in src.text:
        return
    for tok in tokenize.generate_tokens(io.StringIO(src.text).readline):
        if tok.type == tokenize.OP and tok.string == ";":
            line = tok.start[0]
            yield Violation("semicolon", src.path, scope_at(src, line), line, src.lines[line - 1].strip())


def scope_at(src: Source, line: int) -> str:
    """The innermost def or class holding ``line``."""
    holding = [n for n in src.nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
               and n.lineno <= line <= n.end_lineno]
    return src.scope[max(holding, key=lambda n: n.lineno)] if holding else "<module>"


def references(trees) -> Counter:
    """Names the code reads: identifiers, attributes, imported names, keywords and identifier strings (``getattr``,
    ``__all__``); docstrings and comments do not count."""
    found = Counter()
    for tree in trees:
        docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                found[node.id] += 1
            elif isinstance(node, ast.Attribute):
                found[node.attr] += 1
            elif isinstance(node, ast.alias):
                found.update(node.name.split("."))
            elif isinstance(node, ast.keyword) and node.arg:
                found[node.arg] += 1
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs \
                    and re.fullmatch(r"[\w.]+", node.value):
                found.update(node.value.split("."))
    return found


def dead_code(sources: dict[str, Source], used: Counter):
    for src in sources.values():
        for node in src.nodes:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            name = node.name
            if name.startswith("__") or name.startswith("test") or any(
                    dotted(d).split("(")[0].endswith(("fixture", "setter", "register", "overload")) for d in
                    node.decorator_list):
                continue
            if not used[name]:
                yield src.at("dead-code", node, f"{name} is read nowhere")


def fingerprint(fn: ast.FunctionDef) -> str:
    """The function dumped with its parameters and locals renamed in order of appearance (free names kept: a call to
    a different helper is a different function) and docstrings dropped."""
    local = {a.arg for a in ast.walk(fn.args) if isinstance(a, ast.arg)} | {
        n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    names: dict[str, str] = {}

    def walk(node) -> str:
        if isinstance(node, ast.Name):
            return names.setdefault(node.id, f"v{len(names)}") if node.id in local else node.id
        if isinstance(node, ast.arg):
            return names.setdefault(node.arg, f"v{len(names)}")
        if isinstance(node, ast.AST):
            return type(node).__name__ + "(" + ",".join(walk(v) for k, v in ast.iter_fields(node)
                                                         if k not in ("ctx", "type_comment")) + ")"
        if isinstance(node, list):
            return "[" + ",".join(walk(x) for x in node) + "]"
        return repr(node)

    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return walk(fn.args) + walk(body)


def in_package(src: Source) -> bool:
    """The module imports from the package: standalone files (the model zoo's user models) are not engine code."""
    return any(isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith(ENGINE)) for n in src.nodes)


def duplicates(sources: dict[str, Source]):
    groups = defaultdict(list)
    for src in filter(in_package, sources.values()):
        for node in src.nodes:
            if isinstance(node, ast.FunctionDef) and sum(1 for _ in ast.walk(node)) >= DUP_MIN_NODES:
                groups[fingerprint(node)].append((src, node))
    for group in groups.values():
        if len(group) > 1:
            names = ", ".join(f"{s.path}:{n.name}" for s, n in group)
            for src, node in group:
                yield src.at("duplicate-function", node, f"equal up to renaming: {names}")


# ----- driver --------------------------------------------------------------------------------------------------------
def load(root: Path, dirs=(ENGINE, TESTS)) -> dict[str, Source]:
    out = {}
    for d in dirs:
        for path in sorted((root / d).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            out[rel] = Source(rel, path.read_text(encoding="utf-8"))
    return out


def check(sources: dict[str, Source], extra=()) -> list[Violation]:
    engine = {p: s for p, s in sources.items() if p.startswith(ENGINE + "/")}
    tests = {p: s for p, s in sources.items() if p.startswith(TESTS + "/")}
    base = engine.get("tensor_engine/primitives/base.py")
    derivation = derivation_closure(engine)
    required = attr_usage(engine.values())
    theory = theory_methods(base, numeric_modules(engine), {module_name(p) for p in engine}) if base else set()
    reached = rule_references([s for p, s in engine.items() if p.startswith("tensor_engine/primitives/")], theory)
    out: list[Violation] = []
    for src in engine.values():
        for rule in (exactness, roles_from_names, constant_hooks):
            out += rule(src)
        out += silent_fallbacks(src, required)
        out += layering(src, derivation, theory, reached)
    for src in tests.values():
        out += test_honesty(src)
    for src in sources.values():
        out += semicolons(src)
    out += dead_code(engine, references([s.tree for s in sources.values()] + list(extra)))
    out += duplicates(engine)
    return sorted(out, key=lambda v: (v.rule, v.path, v.line))


def ruff(sources: dict[str, Source]) -> list[Violation]:
    """The ruff codes `RULES` names, run on the checked trees with the repo's [tool.ruff] settings."""
    if importlib.util.find_spec("ruff") is None:
        raise RuntimeError("ruff is not installed: `pip install -e .[dev]` (pyproject pins it)")
    found = subprocess.run([sys.executable, "-m", "ruff", "check", "--output-format", "json", "--exit-zero", ENGINE,
                            TESTS], cwd=ROOT, capture_output=True, text=True, check=True)
    out = []
    for item in json.loads(found.stdout):
        path = Path(item["filename"]).resolve().relative_to(ROOT).as_posix()
        line = item["location"]["row"]
        out.append(Violation(f"ruff-{item['code']}", path, scope_at(sources[path], line), line, item["message"]))
    return out


def repo_violations() -> list[Violation]:
    extra = [ast.parse(p.read_text(encoding="utf-8")) for d in ("tools", "experiments")
             for p in (ROOT / d).rglob("*.py") if p.name != "code_check_allow.py"]    # entries name dead defs
    sources = load(ROOT)
    return sorted(check(sources, extra) + ruff(sources), key=lambda v: (v.rule, v.path, v.line))


def main(argv):
    only = argv[argv.index("--rule") + 1] if "--rule" in argv else None
    found = [v for v in repo_violations() if only in (None, v.rule)]
    if "--list" in argv:
        for v in found:
            print(f"{v.path}:{v.line}: {v.rule} [{v.scope}] {v.message}")
    for rule, n in sorted(Counter(v.rule for v in found).items()):
        print(f"{rule:30} {n:5}  {RULES[rule].why}")


if __name__ == "__main__":
    main(sys.argv[1:])
