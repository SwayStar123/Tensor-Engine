"""Static source checker: CONTRIBUTING.md's rules and the review history's recurring bug classes as AST invariants.

Every rule reads one shared layer: `Source` (tree, parents, statements, comments, lexical scopes and their bindings)
and `Project` (LEGB resolution, qualified names, constant folding, aliases, reachability). A violation's site is
(rule, path, scope, anchor), the anchor being the flagged node's normalised source; `tools/code_check_allow.py` lists
the tolerated sites with counts and only shrinks. `python -m tools.code_check [--rule R] [--list]` prints counts per
rule, or every site.
The one exemption is a comment `# boundary: float — <three words or more>`: on a statement it exempts that statement
from float-in-exact; on a `def` header it exempts the declaration, which mixed-boundary checks is numeric throughout.
Limits: values are followed through names, aliases, element-wise unpacking and class attributes, not through
containers, calls or data flow; reflection beyond `getattr` / `__import__` / `importlib` / eval / exec is unseen; a
receiver with no resolvable binding (a parameter, a call's result) is judged by the rule's structural fallback, or not
at all; `super()` takes the first base defining the name, not the C3 MRO (a diamond resolves wrong); a TYPE_CHECKING
guard in a nested class body resolves through the enclosing class's scope, which Python skips for the module global.
bare-tolerance reads a tolerance's own arithmetic in ``abs(..) < tol`` and tolerance keywords: a number hidden in a
call's result, a standard error under a name not like ``se``, or a bound written without ``abs`` is unseen.
"""
from __future__ import annotations

import ast
import builtins
import functools
import importlib.util
import io
import json
import math
import operator
import re
import subprocess
import sys
import tokenize
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE, TESTS = "tensor_engine", "tests"
READERS = ("tools", "experiments")                # code whose references keep engine defs alive
# the exact-rational layer (CONTRIBUTING.md: the LP is exact rational)
EXACT = ("tensor_engine/solve.py", "tensor_engine/exponents.py", "tensor_engine/calculus.py", "tensor_engine/sde.py",
         "tensor_engine/parameterization.py", "tensor_engine/rulelang/", "tensor_engine/claims/")
EXACT_APIS = ("tensor_engine.exponents", "tensor_engine.solve", "tensor_engine.lp")    # their defs are exact values
# frontend builder code: the one place names may become structure, and the code that reads the user's module
FRONTEND = re.compile(r"tensor_engine/(frontend\w*|fx_\w+)\.py")
ACCESSOR = "tensor_engine/read_log.py"   # the per-build read log builder code reads through (#443: Reads.view / .wrap)
NUMERIC_ROOTS = {"torch", "numpy", "scipy"}       # execution / measurement libraries
INEXACT_ROOTS = {"numpy", "scipy", "random", "statistics", "cmath"}    # float-valued libraries besides `math`
DYNAMIC_TARGETS = NUMERIC_ROOTS | INEXACT_ROOTS | {"math", "builtins", "importlib"}
EXECUTION_MODULES = re.compile(r"tensor_engine\.(torch_\w+|validate|probes|fused_reference)(\.|$)")
MEASURING = re.compile(r"(^|\.)(autograd|func|distributions|rand\w*|bernoulli|multinomial|normal_?|poisson|Generator|"
                       r"manual_seed|seed|backward|uniform_|exponential_|geometric_|cauchy_|log_normal_)(\.|$)")
MATH_EXACT = {"gcd", "lcm", "comb", "perm", "isqrt", "factorial", "prod", "floor", "ceil"}
MATH_CONSTANTS = {"math.pi", "math.e", "math.tau", "math.inf", "math.nan"}
ROLE = re.compile(r"(attn|attention|embed\w*|wte|wpe|lm_head|head|heads|norm|ln_?\w?|layernorm|mlp|ffn|fc|proj|"
                  r"[qkvo]_proj|qkv|query|key|value|router|gate|experts?|up|down|readout|unembed|bias|weight|"
                  r"c_attn|c_proj|c_fc)\d*")         # one dotted component of a parameter or module name
BUDGET = re.compile(r"#\s*budget:.*\bfindings (\d{4}-\d{2}-\d{2})\b")  # a stated approximation budget: its finding
FINDINGS = "docs/findings_log.md"                # the dated entries a budget cites
BOUNDARY = re.compile(r"#\s*boundary:\s*float(?:\s*—|\s+-)\s+(.+)")
NAMED_ITERS = {"named_parameters", "named_modules", "named_children", "named_buffers"}
READ_LOG_FORMS = {"__dict__", "_args", "_kwargs", "raw_modules"}     # attributes that reach around the read log
# (path, method, form) -> why it may reach around the read log (agreed with #443's lead on #449)
READ_LOG_EXCEPTIONS = {
    ("tensor_engine/frontend.py", "_Builder.activation_module", "vars() keys"):
        "reads its module's setting names (and a default module's); each value it uses goes through the view",
    ("tensor_engine/frontend.py", "_Builder.__init__", "raw_modules"): "builds the views from the builds' own modules",
    ("tensor_engine/frontend.py", "_Builder.check_reads", "raw_modules"):
        "reads each build's own value back to compare it",
}
TIGHT = 1e-4                                      # tolerances at or below this are round-off bands, not statistical
BANDS = "tests.bands."                            # the calibrated bands a statistical tolerance comes from
BANDED = "banded"                                 # the operator of a factor of a band product (`hand_picked`)
QUANTILES = {"ppf", "isf", "inv_cdf", "quantile"}  # calls a fractional level is given to
DECLARED_LEVELS = {"tests.slope_null.LEVEL", "tests.bands.LEVEL"}   # the one level a band may be at
SPREADS = {"sqrt", "std", "hypot", "sem"}          # calls a standard error comes from
SPREAD = re.compile(r"(^|_)(se|sd|sem|std|sigma|error|spread)s?\d*($|_)", re.I)
TOL_KEYS = {"rel", "abs", "rtol", "atol", "rel_tol", "abs_tol"}
TOL_POSITIONS = {"approx": {1: "rel", 2: "abs"}, "allclose": {2: "rtol", 3: "atol"}, "isclose": {2: "rtol", 3: "atol"},
                 "assert_allclose": {2: "rtol", 3: "atol"}}
DUP_MIN_NODES = 40                                # near-duplicate functions: at least this many AST nodes
UNKNOWN = object()                                # a value constant folding cannot decide
DEFS = (ast.FunctionDef, ast.AsyncFunctionDef)
WALLS = (*DEFS, ast.Lambda, ast.ClassDef)
SCOPES = {ast.FunctionDef: "function", ast.AsyncFunctionDef: "function", ast.Lambda: "lambda", ast.ClassDef: "class",
          ast.ListComp: "comprehension", ast.SetComp: "comprehension", ast.DictComp: "comprehension",
          ast.GeneratorExp: "comprehension"}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.BitOr: operator.or_,
             ast.BitAnd: operator.and_, ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
             ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_,
             ast.IsNot: operator.is_not, ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b,
             ast.Not: operator.not_, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}
FOLDABLE_CALLS = {"builtins.float": float, "builtins.int": int, "builtins.abs": abs, "builtins.pow": pow,
                  "builtins.min": min, "builtins.max": max, "builtins.bool": bool, "builtins.tuple": tuple,
                  "builtins.frozenset": frozenset, "builtins.set": set, "builtins.dict": dict, "builtins.list": list}


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    scope: str
    anchor: str
    line: int
    message: str

    @property
    def key(self) -> tuple[str, str, str, str]:
        return self.rule, self.path, self.scope, self.anchor


@dataclass(frozen=True)
class Rule:
    name: str
    why: str


RULES = {r.name: r for r in (
    Rule("bare-except", "CONTRIBUTING.md 'no silent fallbacks': a bare except also swallows KeyboardInterrupt and bugs"),
    Rule("broad-except", "an `except Exception` that does not re-raise turns an engine bug into a silent fallback"),
    Rule("swallow-except", "a handler turning a built-in error (a bug's signature) into a constant hides the bug"),
    Rule("getattr-default", "a getattr default on a rule-facing object silently fills in a missing hook or attr"),
    Rule("attrs-default", "an `op.attrs.get(k, default)` fills a missing op attribute instead of refusing (#28)"),
    Rule("float-in-exact", "the exact layer computes in Fraction: a float, math or numpy value there is inexact"),
    Rule("mixed-boundary", "a `# boundary: float` def must be numeric throughout: an exact value inside it is mixed"),
    Rule("float-equality", "== / != against a float constant tests round-off, not the quantity"),
    Rule("numeric-in-derivation", "theory-only engine: derivation may not execute numerics (#442 N1 used autograd)"),
    Rule("derivation-imports-execution", "the derivation layer must import without torch or the executors"),
    Rule("star-import", "a star import binds names the resolver cannot see, so every rule reading them goes blind"),
    Rule("dynamic-import", "`__import__`, `importlib`, eval / exec and getattr on a library module hide what the code "
                           "reads"),
    Rule("role-from-name", "CONTRIBUTING.md: roles are derived from graph structure, never from names"),
    Rule("frontend-direct-read", f"builder code reads module state and fx node arguments only through {ACCESSOR}, "
                                 "so the target replay sees every value it consumes (#443)"),
    Rule("constant-hook", "a Primitive hook with a constant default is a per-family special case (CONTRIBUTING.md), unless "
                          "its docstring says why the constant is the lattice top for every op (`Top:`) or names the "
                          "soundness probe refuting it wherever false (`Probed:`, tests/test_soundness.py)"),
    Rule("handwritten-exponent", "tests compare against the derivation, never hand-written exponents (CONTRIBUTING.md)"),
    Rule("count-only-test", "a test asserting only counts does not test what it claims (CONTRIBUTING.md)"),
    Rule("unconditional-skip", "an unconditional skip is a silent opt-out (CONTRIBUTING.md)"),
    Rule("xfail-not-strict", "a non-strict xfail passes silently once the bug is fixed or changes"),
    Rule("bare-tolerance", "a sampled statistic's tolerance is no calibrated band (CONTRIBUTING.md, 'Experiment protocol')"),
    Rule("semicolon", "CONTRIBUTING.md: no `;`-chained lines"),
    Rule("dead-code", "CONTRIBUTING.md: no dead code (a def no live resolved reference reaches)"),
    Rule("duplicate-function", "CONTRIBUTING.md: no duplication (functions equal up to renaming)"),
    # the off-the-shelf layer: ruff, pinned in pyproject's dev extra, with the codes selected in [tool.ruff.lint]
    Rule("runtime-imports", "setup_runtime is copied verbatim into generated files that import torch only"),
    Rule("ratio-default", "a `.get(axis, d)` on a ratio / scale / reference mapping reads a missing axis as d, not a "
                          "refusal (PastCrossover read an omitted axis as ratio 1)"),
    Rule("mro-unreversed", "a dict built over `__mro__` subclass-first lets base entries overwrite the subclass's "
                           "overrides (the forward-state digest missed `Sub.GAIN`)"),
    Rule("user-vars-index", "`vars(m)[k]` on a user module misses a setting its class holds and raises a raw KeyError "
                            "(read_log)"),
    Rule("ruff-F401", "CLAUDE.md 'no dead code': an unused import"),
    Rule("ruff-F841", "CLAUDE.md 'no dead code': a local assigned and never read (often a forgotten check)"),
    Rule("ruff-F811", "a def or import rebound before any read: the first is dead, and its callers silently get the "
                      "second (a second `solve._derive` made `derive` drop its optimizer)"),
)}


# ----- the shared layer: sources, scopes, bindings -------------------------------------------------------------------
@dataclass(eq=False)
class Scope:
    src: Source
    node: ast.AST
    kind: str                                     # module, class, function, lambda, comprehension
    parent: Scope | None
    qual: str                                     # the enclosing def / class names, as violations report them
    bindings: dict[str, list[Binding]] = field(default_factory=lambda: defaultdict(list))
    declared: dict[str, str] = field(default_factory=dict)          # global / nonlocal declarations


@dataclass(eq=False)
class Binding:
    scope: Scope
    node: ast.AST                                 # the Name, arg, alias or def that binds the name
    kind: str                                     # import, assign, param, def, class, other
    value: ast.AST | None = None                  # the expression an assignment binds, element-wise
    target: str | None = None                     # an import's fully-qualified name


class Source:
    """One parsed file: tree, parents, statements, comments (one tokenize pass), scopes and bindings."""

    def __init__(self, path: str, text: str):
        self.path, self.text = path, text
        self.module, self.package = module_name(path), path.endswith("__init__.py")
        self.lines = text.splitlines()
        self.tree = ast.parse(text)
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        self.comments = {t.start[0]: t.string for t in tokens if t.type == tokenize.COMMENT}
        self.semicolons = [t.start[0] for t in tokens if t.type == tokenize.OP and t.string == ";"]
        self.parent: dict[ast.AST, ast.AST] = {}
        self.scope_of: dict[ast.AST, Scope] = {}
        self.own: dict[ast.AST, Scope] = {}           # the scope each def, class, lambda or comprehension opens
        self.statement: dict[ast.AST, ast.stmt | None] = {}
        self.owned: dict[ast.AST, list[ast.AST]] = defaultdict(list)     # nodes whose innermost def is the key
        self.owner: dict[ast.AST, ast.AST] = {}
        self.typing_only: set[ast.AST] = set()                    # nodes under `if TYPE_CHECKING:`
        self.nodes: list[ast.AST] = []
        self.root = Scope(self, self.tree, "module", None, "<module>")
        for child in self.tree.body:
            self._visit(child, self.tree, self.root, None, None, True)

    def _visit(self, node, parent, scope, fn, stmt, runtime):
        stmt = node if isinstance(node, ast.stmt) else stmt
        self._record(node, parent, scope, fn, stmt)
        if not runtime:
            self.typing_only.add(node)
        kind = SCOPES.get(type(node))
        if kind:
            return self._scoped(node, scope, kind, fn, stmt, runtime)
        self._binds(node, parent, scope, runtime)
        typing_test = isinstance(node, ast.If) and self.type_checking(node.test, scope)
        for name, value in ast.iter_fields(node):
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, ast.AST):
                    inert = typing_test and name == ("orelse" if typing_test == "not" else "body")
                    self._visit(child, node, scope, fn, stmt, runtime and not inert)

    def _scoped(self, node, scope, kind, fn, stmt, runtime):
        visit = functools.partial(self._visit, stmt=stmt, runtime=runtime)
        named = getattr(node, "name", None)
        if named:
            self.bind(scope, runtime, named, node, "class" if kind == "class" else "def")
        inner = Scope(self, node, kind, scope, scope.qual if not named else named if scope.qual == "<module>"
                      else f"{scope.qual}.{named}")
        self.own[node] = inner
        body_fn = node if isinstance(node, DEFS) else fn
        for part in [*getattr(node, "decorator_list", ()), *getattr(node, "bases", ()), *getattr(node, "keywords", ()),
                     *filter(None, [getattr(node, "returns", None)])]:
            visit(part, node, scope, fn)
        if kind in ("function", "lambda"):
            args = node.args
            self._record(args, node, inner, body_fn, stmt)
            for default in [*args.defaults, *filter(None, args.kw_defaults)]:
                visit(default, args, scope, fn)
            for arg in all_args(args):
                self._record(arg, args, inner, body_fn, stmt)
                self.bind(inner, runtime, arg.arg, arg, "param")
                if arg.annotation:
                    visit(arg.annotation, arg, scope, fn)
        if kind == "comprehension":
            for i, gen in enumerate(node.generators):
                self._record(gen, node, inner, fn, stmt)
                visit(gen.iter, gen, scope if i == 0 else inner, fn)
                visit(gen.target, gen, inner, fn)
                for cond in gen.ifs:
                    visit(cond, gen, inner, fn)
        body = node.body if isinstance(getattr(node, "body", None), list) else [getattr(node, "body", None)]
        for part in [*body, getattr(node, "elt", None), getattr(node, "key", None), getattr(node, "value", None)]:
            if isinstance(part, ast.AST) and part not in self.parent:
                visit(part, node, inner, body_fn)

    def _record(self, node, parent, scope, fn, stmt):
        self.parent[node], self.scope_of[node], self.statement[node] = parent, scope, stmt
        if fn is not None:
            self.owner[node] = fn
            self.owned[fn].append(node)
        self.nodes.append(node)

    def _binds(self, node, parent, scope, runtime):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if isinstance(parent, ast.NamedExpr):
                while scope.kind == "comprehension":
                    scope = scope.parent
            if isinstance(parent, ast.AnnAssign) and parent.value is None:
                return                            # `x: int` binds nothing
            values = self.paired(node)
            for value in values or [None]:
                self.bind(scope, runtime, node.id, node, "assign" if value is not None else "other", value)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.Import):
                    local, target = (alias.asname, alias.name) if alias.asname else (alias.name.split(".")[0],) * 2
                    self.bind(scope, runtime, local, alias, "import", target=target)
                elif alias.name != "*":
                    self.bind(scope, runtime, alias.asname or alias.name, alias, "import",
                              target=f"{self.stem(node)}.{alias.name}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            scope.declared.update(dict.fromkeys(node.names, "global" if isinstance(node, ast.Global) else "nonlocal"))
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            self.bind(scope, runtime, node.name, node, "other")
        elif isinstance(node, ast.MatchMapping) and node.rest:
            self.bind(scope, runtime, node.rest, node, "other")

    def paired(self, name: ast.Name) -> list[ast.AST] | None:
        """The expressions a stored name takes, element-wise: ``a, b = x, y``, ``(a := x)``, ``for a in (x, y)``."""
        path, target = [], name
        while isinstance(self.parent.get(target), (ast.Tuple, ast.List)):
            container = self.parent[target]
            if any(isinstance(e, ast.Starred) for e in container.elts):
                return None
            path.append(next(i for i, e in enumerate(container.elts) if e is target))
            target = container
        owner = self.parent.get(target)
        if isinstance(owner, ast.Assign) and len(owner.targets) == 1 and owner.targets[0] is target \
                or isinstance(owner, (ast.AnnAssign, ast.NamedExpr)) and owner.target is target:
            roots = [owner.value]
        elif isinstance(owner, (ast.For, ast.AsyncFor, ast.comprehension)) and owner.target is target \
                and isinstance(owner.iter, (ast.Tuple, ast.List, ast.Set)):
            roots = list(owner.iter.elts)
        else:
            return None
        out = []
        for value in roots:
            for i in reversed(path):
                if not isinstance(value, (ast.Tuple, ast.List)) or len(value.elts) <= i or any(
                        isinstance(e, ast.Starred) for e in value.elts):
                    return None
                value = value.elts[i]
            out.append(value)
        return out

    def bind(self, scope, runtime, name, node, kind, value=None, target=None):
        if not runtime:
            return                                # `if TYPE_CHECKING:` binds nothing at runtime
        declared = scope.declared.get(name)
        if declared == "global":
            scope = self.root
        elif declared == "nonlocal":
            scope = next(s for s in parents(scope.parent) if s.kind == "function")
        scope.bindings[name].append(Binding(scope, node, kind, value, target))

    def type_checking(self, test, scope) -> str | None:
        """``"if"`` for ``if TYPE_CHECKING:``, ``"not"`` for ``if not TYPE_CHECKING:``, the guard resolved."""
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return "not" if self.guard(test.operand, scope) else None
        return "if" if self.guard(test, scope) else None

    def guard(self, node, scope, depth=0) -> bool:
        """``node`` is `typing.TYPE_CHECKING` (by import, ``typing.`` attribute, or a name bound to one), as bound
        so far: a rebinding before the test makes it ambiguous, so not a guard."""
        if isinstance(node, ast.Attribute):
            return node.attr == "TYPE_CHECKING" and self.bound(node.value, scope) in (
                {"import": "typing"}, {"import": "typing_extensions"})
        b = self.bound(node, scope) if depth < 8 else None
        return b in ({"import": "typing.TYPE_CHECKING"}, {"import": "typing_extensions.TYPE_CHECKING"}) or (
            b is not None and "assign" in b and self.guard(b["assign"], scope, depth + 1))

    def bound(self, node, scope) -> dict | None:
        """The one binding a name has so far in ``scope`` or its parents: ``{"import": target}`` or
        ``{"assign": value}``."""
        if not isinstance(node, ast.Name):
            return None
        found = next((s.bindings[node.id] for s in parents(scope) if node.id in s.bindings), [])
        if len(found) != 1 or found[0].kind not in ("import", "assign"):
            return None
        return {"import": found[0].target} if found[0].kind == "import" else {"assign": found[0].value}

    def stem(self, node: ast.ImportFrom) -> str:
        """The module an import-from reads, relative imports resolved against the package."""
        if not node.level:
            return node.module
        parts = self.module.split(".")
        parts = parts[:len(parts) - node.level + self.package]
        return ".".join(parts + ([node.module] if node.module else []))

    def imports(self, node) -> list[str]:
        """The modules an import names, and each ``module.name`` it takes (a submodule or an attribute)."""
        if isinstance(node, ast.Import):
            return [a.name for a in node.names]
        if isinstance(node, ast.ImportFrom):
            return [self.stem(node)] + [f"{self.stem(node)}.{a.name}" for a in node.names]
        return []

    def module_level_imports(self):
        """Imports that run when the module loads (outside functions and ``if TYPE_CHECKING:`` bodies)."""
        return [n for n in self.nodes if isinstance(n, (ast.Import, ast.ImportFrom)) and n not in self.owner
                and n not in self.typing_only]

    def ancestors(self, node, kinds=ast.AST):
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, kinds):
                yield node

    def enclosing(self, node, kinds):
        return next(self.ancestors(node, kinds), None)

    def outermost_def(self, node):
        fn = self.owner.get(node)
        while fn in self.owner:
            fn = self.owner[fn]
        return fn

    def header(self, stmt) -> range:
        """A statement's lines: all of a simple one, the header of a compound one (comment-only lines after it cut)."""
        body = getattr(stmt, "body", None)
        if not isinstance(body, list):
            return range(stmt.lineno, stmt.end_lineno + 1)
        end = max(stmt.lineno, body[0].lineno - 1)
        while end > stmt.lineno and self.lines[end - 1].strip()[:1] in ("#", ""):
            end -= 1
        return range(stmt.lineno, end + 1)

    def marked(self, stmt) -> bool:
        """The statement carries a `# boundary: float — <reason>` mark."""
        return stmt is not None and any(boundary_mark(self.comments.get(line, "")) for line in self.header(stmt))

    def exempt(self, node) -> bool:
        """float-in-exact's one exemption: a marked statement, or a marked enclosing def."""
        return self.marked(self.statement[node]) or any(self.marked(fn) for fn in self.ancestors(node, DEFS))

    def at(self, rule, node, message, anchor=None) -> Violation:
        scope = (self.own.get(node) if isinstance(node, WALLS) else None) or self.scope_of.get(node, self.root)
        return Violation(rule, self.path, scope.qual, anchor or normalised(node), node.lineno, message)

    def scope_at(self, line: int) -> str:
        """The innermost def or class holding ``line``."""
        holding = [n for n in self.own if isinstance(n, (*DEFS, ast.ClassDef)) and n.lineno <= line <= n.end_lineno]
        return self.own[max(holding, key=lambda n: n.lineno)].qual if holding else "<module>"

    def in_annotation(self, node) -> bool:
        child = node
        for parent in self.ancestors(node):
            if isinstance(parent, (ast.arg, ast.AnnAssign)) and parent.annotation is child \
                    or isinstance(parent, DEFS) and parent.returns is child:
                return True
            if isinstance(parent, ast.stmt):
                return False
            child = parent
        return False


def boundary_mark(comment: str) -> bool:
    """A comment that is a boundary mark with a reason of three distinct words of three letters or more."""
    found = BOUNDARY.match(comment)
    return bool(found) and len({w.lower() for w in re.findall(r"[A-Za-z]{3,}", found.group(1))}) >= 3


def parents(scope):
    while scope is not None:
        yield scope
        scope = scope.parent


def all_args(args: ast.arguments) -> list[ast.arg]:
    return [*args.posonlyargs, *args.args, *filter(None, [args.vararg]), *args.kwonlyargs, *filter(None, [args.kwarg])]


def module_name(path: str) -> str:
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return dotted(node.func) + "()"
    return ""


def normalised(node) -> str:
    text = f"def {node.name}" if isinstance(node, WALLS) and hasattr(node, "name") else ast.unparse(node)
    return " ".join(text.split())[:80]


def call_name(node: ast.Call) -> str:
    return dotted(node.func).rsplit(".", 1)[-1]


def is_float_literal(node) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return isinstance(node, ast.Constant) and isinstance(node.value, float)


def outermost(src: Source, node) -> bool:
    """``node`` is not the receiver of a longer attribute chain."""
    parent = src.parent.get(node)
    return not (isinstance(parent, ast.Attribute) and parent.value is node)


def frontend(path: str) -> bool:
    return bool(FRONTEND.fullmatch(path))


class Project:
    """Resolution over every source: LEGB lookup, qualified names, constants, aliases and the call graph."""

    def __init__(self, sources: dict[str, Source]):
        self.sources = sources
        self.modules = {s.module: s for s in sources.values()}
        self.home = {fn: s for s in sources.values() for fn in s.own if isinstance(fn, (*DEFS, ast.ClassDef))}
        self._edges: dict[ast.AST, frozenset] = {}

    @functools.cached_property
    def primitive_methods(self) -> dict[str, list]:
        """Every primitive class's methods by name: what ``of(op).name`` may call."""
        out = defaultdict(list)
        for src in self.sources.values():
            if src.path.startswith("tensor_engine/primitives/"):
                for cls in (n for n in src.own if isinstance(n, ast.ClassDef)):
                    for fn in cls.body:
                        if isinstance(fn, DEFS):
                            out[fn.name].append(fn)
        return out

    def lookup(self, src: Source, node: ast.Name) -> list[Binding]:
        """The bindings Python's LEGB rule finds for a name (a class scope is invisible to its methods)."""
        scope, first = src.scope_of[node], True
        while scope is not None:
            declared = scope.declared.get(node.id)
            if declared == "global":
                scope, first = src.root, True
                continue
            if declared is None and (first or scope.kind != "class") and node.id in scope.bindings:
                return scope.bindings[node.id]
            scope, first = scope.parent, False
        return []

    def unique(self, src, node) -> Binding | None:
        found = self.lookup(src, node) if isinstance(node, ast.Name) else []
        return found[0] if len(found) == 1 else None

    def candidates(self, src: Source, node, depth=0) -> set[str]:
        """Every fully-qualified name a Name / Attribute chain may denote, through imports, aliases (element-wise
        unpacking included) and class attributes; ``"?"`` stands for a binding the resolver cannot name."""
        if depth > 8:
            return {"?"}
        if isinstance(node, ast.Attribute):
            out = set()
            for base in self.candidates(src, node.value, depth + 1):
                hit = self.follow(f"{base}.{node.attr}") if base != "?" else None
                if hit and hit[1].kind == "assign" and isinstance(hit[1].value, (ast.Name, ast.Attribute)):
                    out |= self.candidates(hit[0], hit[1].value, depth + 1)
                else:
                    out.add("?" if base == "?" else self.reexported(f"{base}.{node.attr}"))
            return out
        if isinstance(node, ast.NamedExpr):
            return self.candidates(src, node.value, depth + 1)
        if not isinstance(node, ast.Name):
            return {"?"}
        found = self.lookup(src, node)
        if not found:
            return {"builtins"} if node.id == "__builtins__" else {
                f"builtins.{node.id}" if hasattr(builtins, node.id) else "?"}
        out = set()
        for b in found:
            if b.kind == "import":
                hit = self.follow(b.target)
                aliased = hit and hit[1].kind == "assign" and isinstance(hit[1].value, (ast.Name, ast.Attribute))
                out |= self.candidates(hit[0], hit[1].value, depth + 1) if aliased else {self.reexported(b.target)}
            elif b.kind in ("def", "class") and b.scope.kind == "module":
                out.add(f"{src.module}.{node.id}")
            elif b.kind == "assign" and isinstance(b.value, (ast.Name, ast.Attribute)):
                out |= self.candidates(b.scope.src, b.value, depth + 1)
            else:
                out.add("?")
        return out

    def qualified(self, src: Source, node) -> str | None:
        """The one fully-qualified name a chain denotes: ``th.autograd.grad`` -> ``torch.autograd.grad``."""
        found = self.candidates(src, node)
        return next(iter(found)) if len(found) == 1 and "?" not in found else None

    def reexported(self, qual: str, depth=0) -> str:
        """``qual`` with re-exports followed to the module that binds it, outside the project too:
        ``helpers.grad`` after ``from torch.func import grad`` in helpers -> ``torch.func.grad``."""
        parts = qual.split(".")
        k = next((k for k in range(len(parts) - 1, 0, -1) if ".".join(parts[:k]) in self.modules), None)
        found = self.modules[".".join(parts[:k])].root.bindings.get(parts[k], []) if k else []
        if depth > 8 or len(found) != 1 or found[0].kind != "import":
            return qual
        return self.reexported(".".join([found[0].target, *parts[k + 1:]]), depth + 1)

    def follow(self, qual: str, depth=0) -> tuple[Source, Binding] | None:
        """The module-level (or class-member) binding a fully-qualified name reaches, through re-exports."""
        parts = qual.split(".")
        k = next((k for k in range(len(parts) - 1, 0, -1) if ".".join(parts[:k]) in self.modules), None)
        if k is None or depth > 8:
            return None
        src = self.modules[".".join(parts[:k])]
        found = src.root.bindings.get(parts[k], [])
        if len(found) != 1:
            return None
        b, rest = found[0], parts[k + 1:]
        if b.kind == "import":
            return self.follow(".".join([b.target, *rest]), depth + 1)
        if not rest:
            return src, b
        if b.kind == "assign" and isinstance(b.value, (ast.Name, ast.Attribute)):
            q = self.qualified(src, b.value)
            return self.follow(".".join([q, *rest]), depth + 1) if q else None
        members = src.own[b.node].bindings.get(rest[0], []) if b.kind == "class" and len(rest) == 1 else []
        return (src, members[0]) if len(members) == 1 else None

    def resolve(self, src, node) -> tuple[Source, Binding] | None:
        """A name's unique binding, imports followed to the binding they import."""
        b = self.unique(src, node)
        if b is None or b.kind != "import":
            return (src, b) if b else None
        return self.follow(b.target)

    def definition(self, src, node, depth=0) -> ast.AST | None:
        """The def or class a name or attribute chain names, through aliases."""
        if isinstance(node, ast.Name):
            found = self.resolve(src, node)
        else:
            q = self.qualified(src, node) if isinstance(node, ast.Attribute) else None
            found = self.follow(q) if q else None
        if found and found[1].kind == "assign" and isinstance(found[1].value, (ast.Name, ast.Attribute)) and depth < 8:
            return self.definition(found[0], found[1].value, depth + 1)
        return found[1].node if found and found[1].kind in ("def", "class") else None

    def fold(self, src, node, depth=0):
        """The value a constant expression evaluates to (names bound to constants followed), else `UNKNOWN`."""
        if depth > 8:
            return UNKNOWN
        fold = functools.partial(self.fold, src, depth=depth + 1)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.Name, ast.Attribute)):
            q = self.qualified(src, node)
            if q in MATH_CONSTANTS:
                return getattr(math, q.split(".")[1])
            found = self.resolve(src, node) if isinstance(node, ast.Name) else None
            return self.fold(found[0], found[1].value, depth + 1) if found and found[1].kind == "assign" else UNKNOWN
        try:
            if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
                values = [fold(e) for e in node.elts]
                return UNKNOWN if any(v is UNKNOWN for v in values) else \
                    {ast.Tuple: tuple, ast.List: list, ast.Set: frozenset}[type(node)](values)
            if isinstance(node, ast.Dict):
                pairs = [(fold(k), fold(v)) for k, v in zip(node.keys, node.values)]
                return UNKNOWN if None in node.keys or any(UNKNOWN in (k, v) for k, v in pairs) else dict(pairs)
            if isinstance(node, ast.UnaryOp):
                value = fold(node.operand)
                return UNKNOWN if value is UNKNOWN else OPERATORS[type(node.op)](value)
            if isinstance(node, ast.BoolOp):
                for value in map(fold, node.values):
                    if value is UNKNOWN or (not value if isinstance(node.op, ast.And) else value):
                        return value
                return value
            if isinstance(node, ast.BinOp):
                left, right = fold(node.left), fold(node.right)
                if UNKNOWN in (left, right) or type(node.op) not in OPERATORS or isinstance(node.op, ast.Pow) and (
                        not isinstance(right, (int, float)) or abs(right) > 64):
                    return UNKNOWN
                return OPERATORS[type(node.op)](left, right)
            if isinstance(node, ast.Compare):
                values = [fold(x) for x in [node.left, *node.comparators]]
                if any(v is UNKNOWN for v in values):
                    return UNKNOWN
                return all(OPERATORS[type(o)](a, b) for o, a, b in zip(node.ops, values, values[1:]))
            if isinstance(node, ast.IfExp):
                test = fold(node.test)
                return UNKNOWN if test is UNKNOWN else fold(node.body if test else node.orelse)
            if isinstance(node, ast.Subscript):
                value, key = fold(node.value), fold(node.slice)
                return UNKNOWN if UNKNOWN in (value, key) else value[key]
            if isinstance(node, ast.Call) and not node.keywords and self.qualified(src, node.func) in FOLDABLE_CALLS:
                values = [fold(a) for a in node.args]
                return UNKNOWN if any(v is UNKNOWN for v in values) else \
                    FOLDABLE_CALLS[self.qualified(src, node.func)](*values)
        except (ArithmeticError, TypeError, ValueError, KeyError, IndexError):
            return UNKNOWN
        return UNKNOWN

    def constant(self, src, node) -> bool:
        return self.fold(src, node) is not UNKNOWN

    def float_valued(self, src, node) -> bool:
        return type(self.fold(src, node)) is float

    def origin(self, src, node):
        """The expression a chain of single-name aliases (``o = op``) comes from."""
        for _ in range(8):
            b = self.unique(src, node)
            if b is None or b.kind != "assign":
                break
            node = b.value
        return node

    def edges(self, fn) -> frozenset:
        """The defs ``fn`` may call: names (a class: all its methods), imports, ``mod.name``, ``self.name`` /
        ``type(self).name`` / ``super().name`` in its class and bases, ``C.name`` / ``C().name``, ``of(op).name``."""
        if fn not in self._edges:
            src, out = self.home[fn], set()
            cls = src.parent.get(fn)
            cls = cls if isinstance(cls, ast.ClassDef) else None
            this = all_args(fn.args)[0].arg if cls and all_args(fn.args) else None
            for node in src.owned[fn]:
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    out.add(self.definition(src, node))
                elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
                    out |= self.attribute_targets(src, node, cls, this)
            out |= {m for c in list(out) if isinstance(c, ast.ClassDef) for m in c.body if isinstance(m, DEFS)}
            self._edges[fn] = frozenset(d for d in out if isinstance(d, DEFS))
        return self._edges[fn]

    def attribute_targets(self, src, node: ast.Attribute, cls, this) -> set:
        receiver = node.value
        if isinstance(receiver, ast.Call) and call_name(receiver) == "super" and cls is not None:
            return {self.inherited(src, cls, node.attr)}
        own = isinstance(receiver, ast.Name) and receiver.id == this or isinstance(receiver, ast.Call) and (
            call_name(receiver) == "type" and receiver.args and isinstance(receiver.args[0], ast.Name)
            and receiver.args[0].id == this)
        if own and cls is not None:
            return {self.method(src, cls, node.attr)}
        if isinstance(receiver, ast.Call) and call_name(receiver) == "of":
            return set(self.primitive_methods.get(node.attr, ()))
        owner = self.definition(src, receiver.func if isinstance(receiver, ast.Call) else receiver)
        if isinstance(owner, ast.ClassDef):
            return {self.method(self.home[owner], owner, node.attr)}
        return {self.definition(src, node)} if self.qualified(src, receiver) in self.modules else set()

    def method(self, src, cls: ast.ClassDef, name: str, depth=0):
        """``name`` on ``cls`` or the first of its bases (resolved) that defines it."""
        found = src.own[cls].bindings.get(name, [])
        if found and found[0].kind == "def":
            return found[0].node
        return self.inherited(src, cls, name, depth)

    def inherited(self, src, cls: ast.ClassDef, name: str, depth=0):
        """``name`` on the first of ``cls``'s bases (resolved) that defines it: what ``super().name`` calls."""
        for base in cls.bases if depth < 8 else ():
            hit = self.definition(src, base)
            if isinstance(hit, ast.ClassDef):
                inherited = self.method(self.home[hit], hit, name, depth + 1)
                if inherited is not None:
                    return inherited
        return None

    def reach(self, starts) -> dict:
        """Every def reachable from ``starts``, mapped to the def it was reached from (None for a start)."""
        came = dict.fromkeys(starts)
        frontier = list(starts)
        while frontier:
            fn = frontier.pop(0)
            for callee in self.edges(fn):
                if callee not in came:
                    came[callee] = fn
                    frontier.append(callee)
        return came

    def reaching(self, universe, direct: set) -> set:
        """The defs of ``universe`` in ``direct`` or referencing one that is (a fixpoint)."""
        found = set(direct)
        while grown := {fn for fn in universe if fn not in found and self.edges(fn) & found}:
            found |= grown
        return found

    def label(self, fn) -> str:
        src = self.home[fn]
        return f"{src.module.removeprefix(ENGINE + '.')}.{src.own[fn].qual}"

    def exceptions(self, src, node) -> set[str]:
        """The qualified exception classes a handler type names (tuples and names bound to them followed)."""
        node = self.origin(src, node)
        if isinstance(node, (ast.Tuple, ast.List)):
            return set().union(*(self.exceptions(src, e) for e in node.elts))
        found = self.candidates(src, node) - {"?"}
        return found or {dotted(node)}


def in_exact(path: str) -> bool:
    return any(path == p or (p.endswith("/") and path.startswith(p)) for p in EXACT)


# ----- rule 1: no silent fallbacks -----------------------------------------------------------------------------------
RULE_HIERARCHIES = ("tensor_engine/primitives/", "tensor_engine/calculus.py")   # CONTRIBUTING.md: where knowledge lives
BUILTIN_ERRORS = {f"builtins.{n}" for n in dir(builtins) if n.endswith("Error") or n == "StopIteration"}
BROAD = {"builtins.Exception", "builtins.BaseException"}


def live_raises(project: Project, src: Source, nodes) -> list[ast.Raise]:
    """The raises that can leave ``nodes``: not in nested defs, constant-false branches, empty loops, or a nested
    try whose handlers catch them."""
    out = []
    for node in nodes:
        if isinstance(node, WALLS):
            continue
        if isinstance(node, ast.Raise):
            out.append(node)
        elif isinstance(node, (ast.If, ast.While)):
            test = project.fold(src, node.test)
            branches = [node.body, node.orelse] if test is UNKNOWN else [node.body if test else node.orelse]
            out += live_raises(project, src, [s for b in branches for s in b])
        elif isinstance(node, (ast.For, ast.AsyncFor)) and project.fold(src, node.iter) in ((), [], "", frozenset()):
            out += live_raises(project, src, node.orelse)
        elif isinstance(node, ast.Try):
            caught = set().union(*(project.exceptions(src, h.type) if h.type else BROAD for h in node.handlers))
            out += [r for r in live_raises(project, src, node.body) if not (caught & BROAD or r.exc is not None and (
                project.exceptions(src, r.exc.func if isinstance(r.exc, ast.Call) else r.exc) & caught))]
            out += live_raises(project, src, [*node.handlers, *node.orelse, *node.finalbody])
        else:
            out += live_raises(project, src, ast.iter_child_nodes(node))
    return out


def attrs_receiver(project: Project, src: Source, node) -> bool:
    """``<x>.attrs`` itself, or a copy holding it: ``dict(<x>.attrs)``, ``dict(**<x>.attrs)``, ``{**a, **<x>.attrs}``,
    ``<x>.attrs | {...}`` / ``{...} | <x>.attrs``."""
    node = project.origin(src, node)
    if isinstance(node, ast.Call) and project.qualified(src, node.func) == "builtins.dict":
        return any(attrs_receiver(project, src, a) for a in [*node.args, *(k.value for k in node.keywords
                                                                            if k.arg is None)])
    if isinstance(node, ast.Dict):
        return any(attrs_receiver(project, src, v) for k, v in zip(node.keys, node.values) if k is None)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return attrs_receiver(project, src, node.left) or attrs_receiver(project, src, node.right)
    return dotted(node).endswith("attrs")


def attr_key(project: Project, src: Source, node) -> str | None:
    """``k`` of ``<x>.attrs.get("k", ...)`` / ``.setdefault`` / ``<x>.attrs["k"]``, the receiver's aliases followed."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
            "get", "setdefault") and node.args:
        target, key = node.func.value, node.args[0]
    elif isinstance(node, ast.Subscript):
        target, key = node.value, node.slice
    else:
        return None
    key = project.fold(src, key)
    return key if isinstance(key, str) and attrs_receiver(project, src, target) else None


def required_attrs(project: Project, sources) -> set[str]:
    """Op attributes the engine reads by subscript somewhere: every reader may assume them set."""
    return {attr_key(project, src, n) for src in sources for n in src.nodes
            if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load)} - {None}


def defaulted(project: Project, src: Source, node) -> bool:
    """``<attrs>.get(k, d)``, ``<attrs>.setdefault(k, d)`` or ``<attrs>.get(k) or d``."""
    if not isinstance(node, ast.Call):
        return False
    parent = src.parent.get(node)
    return len(node.args) == 2 or len(node.args) == 1 and isinstance(parent, ast.BoolOp) and isinstance(
        parent.op, ast.Or) and parent.values[0] is node


def silent_fallbacks(project: Project, src: Source, required: set[str]):
    for node in src.nodes:
        if isinstance(node, ast.ExceptHandler):
            names = project.exceptions(src, node.type) if node.type else set()
            short = ", ".join(sorted(n.removeprefix("builtins.") for n in names))
            if node.type is None:
                yield src.at("bare-except", node, "bare except", "except:")
            elif live_raises(project, src, node.body):
                continue
            elif names & BROAD:
                yield src.at("broad-except", node, f"except {short} without re-raise",
                             f"except {ast.unparse(node.type)}")
            elif names & BUILTIN_ERRORS and swallows(project, src, node) and not handled(project, src, node, names):
                yield src.at("swallow-except", node, f"except {short}: {normalised(node.body[0])}",
                             f"except {ast.unparse(node.type)}: {normalised(node.body[0])}")
        elif not isinstance(node, ast.Call):
            continue
        elif project.qualified(src, node.func) == "contextlib.suppress" and set().union(
                *(project.exceptions(src, a) for a in node.args)) & BROAD:
            yield src.at("broad-except", node, "contextlib.suppress of Exception")
        elif "builtins.getattr" in project.candidates(src, node.func) and len(node.args) == 3 \
                and project.constant(src, node.args[2]) and not dunder(project.fold(src, node.args[1])) \
                and rule_facing(project, src, node.args[0]):
            yield src.at("getattr-default", node, normalised(node))
        elif defaulted(project, src, node) and attr_key(project, src, node) in required:
            yield src.at("attrs-default", node, normalised(node))


def rule_facing(project: Project, src: Source, node) -> bool:
    """An op, a primitive (``of(op)``), ``<x>.op``, or ``self`` inside the two rule hierarchies, through aliases."""
    node = project.origin(src, node)
    if isinstance(node, ast.Name):
        return node.id in ("op", "producer") or node.id == "self" and src.path.startswith(RULE_HIERARCHIES)
    if isinstance(node, ast.Attribute):
        return node.attr in ("op", "producer")
    return isinstance(node, ast.Call) and call_name(node) == "of"


def dunder(value) -> bool:
    return isinstance(value, str) and len(value) > 4 and value.startswith("__") and value.endswith("__")


def handled(project: Project, src: Source, handler: ast.ExceptHandler, names: set[str]) -> bool:
    """The handler's silence is a decision the code states: a raise right after the ``try`` or in its ``else``, the
    guarded body raising the caught class itself (its signal), or a ``__contains__`` / ``__bool__``."""
    trial = src.parent.get(handler)
    if live_raises(project, src, trial.orelse):
        return True
    block = src.parent.get(trial)
    body = next((getattr(block, f) for f in ("body", "orelse", "finalbody") if trial in getattr(block, f, ())), [])
    after = body[body.index(trial) + 1:body.index(trial) + 2] if trial in body else []
    if after and isinstance(after[0], ast.Raise):
        return True
    raised = set().union(*(project.exceptions(src, r.exc.func if isinstance(r.exc, ast.Call) else r.exc)
                           for r in live_raises(project, src, trial.body) if r.exc is not None))
    fn = src.enclosing(handler, DEFS)
    return names <= raised or (fn is not None and fn.name in ("__contains__", "__bool__"))


def swallows(project: Project, src: Source, handler: ast.ExceptHandler) -> bool:
    """The handler ends in a constant (``return None``, ``pass``, ``x = 0``), any calls before it aside."""
    body = [s for s in handler.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    core = [s for s in body if not isinstance(s, ast.Expr)]
    def constant(value):        # a constant, or a choice between constants (``[] if x else {}``)
        return project.constant(src, value) or isinstance(value, ast.IfExp) and constant(value.body) and constant(
            value.orelse)
    return not body or bool(core) and all(isinstance(s, (ast.Pass, ast.Continue)) or (
        isinstance(s, (ast.Return, ast.Assign)) and (s.value is None or constant(s.value))) for s in core)


# ----- rule 2: exactness ---------------------------------------------------------------------------------------------
def float_equality(project: Project, src: Source):
    for node in src.nodes:
        if not isinstance(node, ast.Compare) or absence_default(node):
            continue
        sides = [node.left, *node.comparators]
        pairs = list(zip(sides, node.ops, sides[1:]))
        if any(isinstance(o, (ast.Eq, ast.NotEq)) and (project.float_valued(src, a) or project.float_valued(src, b))
               or isinstance(o, (ast.In, ast.NotIn)) and holds_float(project.fold(src, b)) for a, o, b in pairs):
            yield src.at("float-equality", node, normalised(node))


def holds_float(value) -> bool:
    return isinstance(value, (tuple, list, frozenset)) and any(type(v) is float for v in value)


def absence_default(node: ast.Compare) -> bool:
    """``d.get(k, 1.0) == 1.0``: one comparison of a value against its own absence default, both written here."""
    sides = [node.left, *node.comparators]
    return len(node.ops) == 1 and is_float_literal(sides[1]) and isinstance(sides[0], ast.Call) and isinstance(
        sides[0].func, ast.Attribute) and sides[0].func.attr == "get" and len(sides[0].args) == 2 \
        and ast.dump(sides[0].args[1]) == ast.dump(sides[1])


def float_in_exact(project: Project, src: Source):
    if not in_exact(src.path):
        return
    for node in src.nodes:
        found = inexact(project, src, node)
        if found and not src.exempt(node) and not formatted_name(src, node):
            parent = src.parent.get(node)
            site = parent if isinstance(parent, ast.Call) and parent.func is node else node
            yield src.at("float-in-exact", site, found)


def formatted_name(src: Source, node) -> bool:
    """``node`` is (in) a bare name or attribute an f-string formats: a message, not arithmetic."""
    value = src.enclosing(node, ast.FormattedValue)
    return value is not None and isinstance(value.value, (ast.Name, ast.Attribute)) and (
        value.value is node or node in set(ast.walk(value.value)))


def inexact(project: Project, src: Source, node) -> str | None:
    """What makes ``node`` a float in the exact layer, if anything."""
    if is_float_literal(node) and not isinstance(src.parent.get(node), ast.UnaryOp):
        return None if dyadic_ordering(src, node) else f"float literal {ast.unparse(node)}"
    parent = src.parent.get(node)
    if isinstance(node, (ast.BinOp, ast.Call)) and project.float_valued(src, node) and not any(
            is_float_literal(n) or isinstance(n, ast.Call) and n is not node for n in ast.walk(node)) \
            and not (isinstance(node, ast.Call) and project.qualified(src, node.func) == "builtins.float") \
            and not (isinstance(parent, (ast.BinOp, ast.UnaryOp)) and project.float_valued(src, parent)):
        return f"{ast.unparse(node)}: integers made a float"
    if not (isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load) and outermost(src, node)):
        return None
    for q in project.candidates(src, node) - {"?"}:
        root, _, member = q.partition(".")
        if q == "builtins.float" or q.startswith("builtins.float."):
            typed = isinstance(parent, (ast.Call, ast.Tuple)) and node is not getattr(parent, "func", None) and any(
                isinstance(a, ast.Call) and project.qualified(src, a.func) in ("builtins.isinstance",
                                                                                "builtins.issubclass")
                for a in [parent, src.parent.get(parent)])
            if not typed and not src.in_annotation(node):
                return q
        elif root in INEXACT_ROOTS or root == "math" and member.split(".")[0] not in MATH_EXACT:
            return q
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    if found and found[0] is not src and found[1].kind == "assign" and project.float_valued(found[0], found[1].value):
        return f"{node.id}: a float constant of {found[0].path}"
    return None


def dyadic_ordering(src: Source, node) -> bool:
    """A float literal in an ordering (``<``, ``<=``, ...) whose decimal is its binary value: it compares exactly."""
    parent = src.parent.get(node)
    value = node.operand.value if isinstance(node, ast.UnaryOp) else node.value
    return isinstance(parent, ast.Compare) and all(isinstance(o, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for o in
                                                    parent.ops) and Fraction(repr(value)) == Fraction(value)


def mixed_boundaries(project: Project, src: Source):
    """A marked def must hold no exact-layer value (Fraction, or a def of the exact APIs not itself marked)."""
    for fn in (n for n in src.own if isinstance(n, DEFS) and src.marked(n)):
        for node in ast.walk(fn):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load) and outermost(src, node):
                exact = sorted(q for q in project.candidates(src, node) if exact_value(project, q))
                if exact:
                    yield src.at("mixed-boundary", node, f"{exact[0]} in boundary def {fn.name}")


def exact_value(project: Project, q: str) -> bool:
    """``q`` is Fraction or reads a def of the exact APIs that is not itself a marked boundary."""
    if q.split(".")[:2] == ["fractions", "Fraction"]:
        return True
    module = next((m for m in EXACT_APIS if q.startswith(m + ".")), None)
    hit = project.follow(f"{module}.{q[len(module) + 1:].split('.')[0]}") if module else None
    return bool(hit) and hit[1].kind in ("def", "class") and not hit[0].marked(hit[1].node)


# ----- rule 3: layering ----------------------------------------------------------------------------------------------
def numeric_modules(sources) -> set[str]:
    """Engine modules that import a numeric library anywhere (they execute or measure)."""
    return {src.module for src in sources if any(
        t.split(".")[0] in NUMERIC_ROOTS for n in src.nodes for t in src.imports(n))}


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


def rule_methods(sources, theory: set[str]) -> list:
    """The primitives' rule methods: methods of their classes named like a `Primitive` theory method."""
    return [fn for src in sources if src.path.startswith("tensor_engine/primitives/") for cls in src.tree.body
            if isinstance(cls, ast.ClassDef) for fn in cls.body if isinstance(fn, DEFS) and fn.name in theory]


def measuring(q: str) -> bool:
    """Autograd, a random draw or a seed: torch's, ``numpy.random``'s, a ``scipy.stats`` sampler's."""
    return q.split(".")[0] == "torch" and bool(MEASURING.search(q)) or q.startswith("numpy.random") \
        or q.startswith("scipy.stats.") and q.endswith(".rvs")


def measured(project: Project, fn):
    """The measuring references in ``fn``'s own body, and ``.backward()`` / ``.grad()`` calls on any receiver that
    does not resolve to an engine def (the engine's own ``backward`` rules)."""
    src, found = project.home[fn], {}
    cls = src.parent.get(fn) if isinstance(src.parent.get(fn), ast.ClassDef) else None
    this = all_args(fn.args)[0].arg if cls and all_args(fn.args) else None
    for node in src.owned[fn]:
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load) and outermost(src, node):
            hits = sorted(q for q in project.candidates(src, node) if measuring(q))
            if hits:
                found[node] = hits[0]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                "backward", "grad") and not project.attribute_targets(src, node.func, cls, this) - {None}:
            found.setdefault(node.func, f".{node.func.attr}()")
    return found.items()


def numeric_in_derivation(project: Project, starts: list):
    came = project.reach(starts)
    for fn, parent in came.items():
        src = project.home[fn]
        path = [fn]
        while came[path[-1]] is not None:
            path.append(came[path[-1]])
        via = " -> ".join(project.label(f) for f in reversed(path))
        for node, q in measured(project, fn):
            yield src.at("numeric-in-derivation", node, f"{q} reached by {via}")
        if parent is None:
            for node in src.owned[fn]:
                if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                        t.split(".")[0] in NUMERIC_ROOTS for t in src.imports(node)):
                    yield src.at("numeric-in-derivation", node, f"numeric import in rule method {via}")


def layering(src: Source, derivation: set[str]):
    if src.module in derivation:
        for node in src.module_level_imports():
            loaded = [t for t in src.imports(node) if t.split(".")[0] == "torch" or EXECUTION_MODULES.match(t)]
            if loaded:
                yield src.at("derivation-imports-execution", node, f"module-level import of {loaded[0]}")


def derivation_closure(sources) -> set[str]:
    """Modules `tensor_engine.solve` (the derivation) imports at module level, transitively."""
    modules = {s.module: s for s in sources}
    seen, stack = set(), ["tensor_engine.solve"]
    while stack:
        name = stack.pop()
        if name in seen or name not in modules:
            continue
        seen.add(name)
        stack += [".".join(t.split(".")[:k]) for node in modules[name].module_level_imports()
                  for t in modules[name].imports(node) for k in range(1, t.count(".") + 2)]
    return seen


def hidden_reads(project: Project, src: Source):
    """Star imports; dynamic imports, eval / exec, or getattr on a library module."""
    for node in src.nodes:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            yield src.at("star-import", node, f"from {src.stem(node)} import *")
        elif isinstance(node, ast.Call):
            called = project.candidates(src, node.func)
            if called & {"builtins.__import__", "importlib.import_module", "importlib.__import__", "builtins.eval",
                          "builtins.exec"} or (
                    "builtins.getattr" in called and node.args and {q.split(".")[0] for q in project.candidates(
                        src, node.args[0])} & DYNAMIC_TARGETS):
                yield src.at("dynamic-import", node, normalised(node))


# ----- rule 4: no roles from names; the frontend reads through its accessor ------------------------------------------
def loop_slot(project: Project, src: Source, node):
    """``(position, iterated call)`` when ``node`` is a name a for-loop unpacks from a call: ``for n, p in
    m.named_parameters()`` gives ``n`` position 0 of ``named_parameters``."""
    b = project.unique(src, node)
    if b is None or b.kind != "other" or not isinstance(b.node, ast.Name):
        return None
    container, position = src.parent.get(b.node), None
    if isinstance(container, ast.Tuple):
        position = next(i for i, e in enumerate(container.elts) if e is b.node)
        loop, last = src.parent.get(container), position == len(container.elts) - 1
    else:
        loop, last = container, True
    if isinstance(loop, (ast.For, ast.AsyncFor, ast.comprehension)) and isinstance(loop.iter, ast.Call):
        return ("last" if last else position), call_name(loop.iter)
    return None


def names_a_name(project: Project, src: Source, node) -> bool:
    text = dotted(node).lower()
    if text and re.search(r"(^|[._])(\w*name\w*|target|qualname|key|path|prefix)$", text):
        return True
    slot = loop_slot(project, src, node) if isinstance(node, ast.Name) else None
    return slot is not None and slot[0] == 0 and slot[1] in NAMED_ITERS


def subject(project: Project, src: Source, node):
    """The name a compared value is made from: through aliases, method calls (``n.lower()``), subscripts
    (``n.split('.')[-1]``) and ``str(n)``."""
    for _ in range(8):
        node = project.origin(src, node)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            node = node.func.value
        elif isinstance(node, ast.Subscript):
            node = node.value
        elif isinstance(node, ast.Call) and node.args and project.qualified(src, node.func) in (
                "builtins.str", "builtins.repr", "builtins.list", "builtins.set", "builtins.tuple", "builtins.sorted"):
            node = node.args[0]
        else:
            return node
    return node


def role_literal(text) -> bool:
    return isinstance(text, str) and any(ROLE.fullmatch(c) for c in re.split(r"[^a-z0-9_]+", text.lower()) if c)


def strings(value) -> list:
    return list(value) if isinstance(value, (tuple, list, frozenset, set)) else [value]


def roles_from_names(project: Project, src: Source):
    if frontend(src.path):
        return
    for node in src.nodes:
        sides = []
        if isinstance(node, ast.Compare):
            sides = [s for left, op, right in zip([node.left, *node.comparators], node.ops, node.comparators)
                     if isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for s in (left, right)]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("startswith", "endswith") and node.args:
            sides = [node.args[0], node.func.value]
        elif isinstance(node, ast.Call) and len(node.args) >= 2 and project.qualified(src, node.func) in (
                "re.search", "re.match", "re.fullmatch"):
            sides = node.args[:2]
        elif isinstance(node, ast.Match):
            sides = [node.subject, *(p.value for case in node.cases for p in ast.walk(case.pattern)
                                     if isinstance(p, ast.MatchValue))]
        items = [x for s in sides for x in (s.elts if isinstance(s, (ast.Tuple, ast.List, ast.Set)) else [s])]
        literals = [v for x in items for v in strings(project.fold(src, x)) if isinstance(v, str)]
        subjects = [subject(project, src, x) for x in items if not project.constant(src, x)]
        if any(map(role_literal, literals)) and any(names_a_name(project, src, s) for s in subjects):
            yield src.at("role-from-name", node, normalised(node))


def read_log_reaches(project: Project, src: Source):
    """``(violation, form)`` for each way builder code reaches around the read log: `vars()`, `.__dict__`,
    `object.__getattribute__`, a node's `._args` / `._kwargs`, the builds' unwrapped `.raw_modules` (also through
    getattr with that name). Builder code: `frontend._Builder` and every primitive module but the registry."""
    in_builder = src.path == "tensor_engine/frontend.py"
    if not (in_builder or src.path.startswith("tensor_engine/primitives/") and not src.package):
        return
    for node in src.nodes:
        form = None
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if node.attr in READ_LOG_FORMS:
                form = node.attr
            elif node.attr == "__getattribute__" and project.qualified(src, node.value) == "builtins.object":
                form = "object.__getattribute__"
        elif isinstance(node, ast.Call):
            called = project.candidates(src, node.func)
            if "builtins.vars" in called:
                form = "vars() keys" if keys_only(project, src, node) else "vars()"
            elif "builtins.getattr" in called and len(node.args) > 1 \
                    and project.fold(src, node.args[1]) in READ_LOG_FORMS:
                form = project.fold(src, node.args[1])
        if form is not None:
            v = src.at("frontend-direct-read", node, f"{form} reaches around the read log ({ACCESSOR})")
            if not in_builder or v.scope.startswith("_Builder."):
                yield v, form


def keys_only(project: Project, src: Source, call: ast.Call) -> bool:
    """The `vars()` result is used only for its names: iterated, ``.keys()``, an ``in`` test, or wrapped whole in
    ``sorted`` / ``set`` / ``list`` / ``tuple`` / ``frozenset`` / ``len``; never indexed, ``.get``, ``.values()``,
    ``.items()`` or bound to a name."""
    parent = src.parent.get(call)
    if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)):
        return parent.iter is call
    if isinstance(parent, ast.Attribute):
        return parent.attr == "keys" and isinstance(src.parent.get(parent), ast.Call)
    if isinstance(parent, ast.Compare):
        return call in parent.comparators and all(
            isinstance(o, (ast.In, ast.NotIn)) for c, o in zip(parent.comparators, parent.ops) if c is call)
    return isinstance(parent, ast.Call) and parent.args == [call] and not parent.keywords and project.qualified(
        src, parent.func) in ("builtins.sorted", "builtins.set", "builtins.list", "builtins.tuple",
                              "builtins.frozenset", "builtins.len")


def frontend_direct_reads(project: Project, src: Source):
    for v, form in read_log_reaches(project, src):
        method = ".".join(v.scope.split(".")[:2])          # nested defs share their method's exception
        if (v.path, method, form) not in READ_LOG_EXCEPTIONS:
            yield v


# ----- setup-path guards: the runtime's imports, axis defaults, MRO order, user module dicts -------------------------
RUNTIME = "tensor_engine/setup_runtime.py"
AXIS_READERS = ("tensor_engine/parameterization.py", "tensor_engine/torch_bridge.py", "tensor_engine/codegen.py",
                "tensor_engine/setup_plan.py")
AXIS_MAPPING = re.compile(r"(^|_)(ratios|references?|tuned|bases|point|scale)$")       # keyed by scaling axis
AXIS_KEY = re.compile(r"(^|_)ax(is|es)$")


def _reversed(node) -> bool:
    """``reversed(...)`` or ``x[::-1]``."""
    if isinstance(node, ast.Call):
        return call_name(node) == "reversed"
    return isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice) and \
        ast.unparse(node.slice.step or ast.Constant(None)) == "-1"


def _guarded(src: Source, node, receiver: str, key: str) -> bool:
    """``node`` runs only where ``key in vars(receiver)`` holds: an ``if``'s or conditional's true branch, or a
    comprehension filtered by it, the test being that comparison or an ``and`` with it among its operands."""
    def tests(test) -> bool:
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return any(tests(value) for value in test.values)
        return isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.In) \
            and ast.unparse(test.left) == key and ast.unparse(test.comparators[0]) == f"vars({receiver})"
    child, parent = node, src.parent.get(node)
    while parent is not None:
        if (isinstance(parent, ast.If) and child in parent.body or isinstance(parent, ast.IfExp)
                and child is parent.body) and tests(parent.test):
            return True
        if isinstance(parent, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(
                tests(condition) for generator in parent.generators for condition in generator.ifs):
            return True
        child, parent = parent, src.parent.get(parent)
    return False


def _a_class(src: Source, node) -> bool:
    """``node`` names a class: ``type(...)``, or the target of an enclosing comprehension or loop over ``__mro__`` that
    nothing in that comprehension or loop binds again."""
    if isinstance(node, ast.Call):
        return call_name(node) == "type"
    if not isinstance(node, ast.Name):
        return False
    child, parent = node, src.parent.get(node)
    while parent is not None:
        bindings = parent.generators if isinstance(parent, (ast.ListComp, ast.SetComp, ast.DictComp,
                                                              ast.GeneratorExp)) else \
            [parent] if isinstance(parent, ast.For) and child in parent.body else []
        for binding in bindings:
            if isinstance(binding.target, ast.Name) and binding.target.id == node.id:
                return "__mro__" in ast.unparse(binding.iter) and not any(
                    isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id == node.id
                    and n is not binding.target for n in ast.walk(parent))
        child, parent = parent, src.parent.get(parent)
    return False


def setup_guards(project: Project, src: Source):
    for node in src.nodes:
        if src.path == RUNTIME and isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            if getattr(node, "level", 0) or any(name.split(".")[0] != "torch" for name in names):
                yield src.at("runtime-imports", node, f"{normalised(node)}: the runtime imports torch only")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get" \
                and (src.path in AXIS_READERS or FRONTEND.fullmatch(src.path)) and defaulted(project, src, node) \
                and AXIS_MAPPING.search(dotted(node.func.value).rsplit(".", 1)[-1]) \
                and AXIS_KEY.search(dotted(node.args[0]).rsplit(".", 1)[-1]) \
                and not (len(node.args) == 2 and project.fold(src, node.args[1]) is None):    # None: then refused
            yield src.at("ratio-default", node, normalised(node))
        elif isinstance(node, ast.DictComp) and "__mro__" in ast.unparse(first := node.generators[0].iter) \
                and not _reversed(first) and ast.unparse(node.key) != ast.unparse(node.generators[0].target):
            yield src.at("mro-unreversed", node, normalised(node))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Call) \
                and "builtins.vars" in project.candidates(src, node.value.func) and node.value.args \
                and not _a_class(src, node.value.args[0]) \
                and not _guarded(src, node, ast.unparse(node.value.args[0]), ast.unparse(node.slice)):
            yield src.at("user-vars-index", node, normalised(node))


# ----- rule 5: no constant-default hooks -----------------------------------------------------------------------------
# a docstring line (an attribute's comment) saying why the constant is top, or naming the probe refuting it
# (tests/test_soundness.py checks the probe)
JUSTIFIED = re.compile(r"^(Top: \S|Probed: `soundness\.check_(\w+)`)", re.M)


def _defaulted(fn) -> dict:
    """``fn``'s parameters with a default, by name: their default expressions."""
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    return {a.arg: d for a, d in [*zip(positional[len(positional) - len(args.defaults):], args.defaults),
                                  *zip(args.kwonlyargs, args.kw_defaults)] if d is not None}


def _constant_body(project: Project, src: Source, fn) -> ast.AST | None:
    """The statement making ``fn`` (a def or lambda) return a constant: a constant, nothing, or a parameter's constant
    default; None where it computes something."""
    if isinstance(fn, ast.Lambda):
        body, value = fn.body, fn.body
    else:
        stmts = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
        if len(stmts) != 1 or not isinstance(stmts[0], (ast.Pass, ast.Return)):
            return None
        body, value = stmts[0], getattr(stmts[0], "value", None)
    if value is None:
        return body
    if isinstance(value, ast.Name) and value.id in (defaults := _defaulted(fn)):
        value = defaults[value.id]
    return body if project.constant(src, value) else None


def _properties(src: Source) -> set[str]:
    """The names ``property`` and ``functools.cached_property`` go by in ``src``: their own, an import's alias, a
    module-level rebinding."""
    names = {"property", "cached_property"}
    for node in src.tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "functools":
            names |= {a.asname for a in node.names if a.name == "cached_property" and a.asname}
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Name) and node.value.id in names:
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def constant_hooks(project: Project, src: Source):
    """A constant default of `Primitive`: a hook's constant body (a parameter's constant default returned bare
    included), a property's, a lambda's, a class attribute's. Not caught (strict-xfail plants in
    tests/test_code_check.py): a constant computed from a default argument (``order + 1``), which the fold does not
    trace, and a property bound another way (``from builtins import property as p``, ``c = functools.cached_property``)."""
    if src.path != "tensor_engine/primitives/base.py":
        return
    cls = next(n for n in src.tree.body if isinstance(n, ast.ClassDef) and n.name == "Primitive")
    properties = _properties(src)
    for node in cls.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            reason = " ".join(src.comments.get(k, "").lstrip("# ") for k in range(node.lineno, node.end_lineno + 1))
            value = node.value
            if isinstance(value, ast.Call) and dotted(value.func).rpartition(".")[2] in properties and value.args:
                value = value.args[0]           # property(getter)
            constant = project.constant(src, value) if not isinstance(value, ast.Lambda) else \
                _constant_body(project, src, value) is not None
            if constant and not JUSTIFIED.search(reason):
                yield src.at("constant-hook", node, normalised(node), normalised(node))
            continue
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        property_ = any(dotted(d).rpartition(".")[2] in properties for d in node.decorator_list)
        if len(all_args(node.args)) < 2 and not property_:
            continue                # class metadata taking only self
        if JUSTIFIED.search(ast.get_docstring(node) or ""):
            continue                # the constant claims nothing (a reason stated), or a probe refutes it
        if (body := _constant_body(project, src, node)) is not None:
            yield src.at("constant-hook", node, normalised(body), normalised(body))


# ----- rule 6: test honesty ------------------------------------------------------------------------------------------
DERIVE = re.compile(r"^(derive(_\w+)?|parameterize)$")       # the engine's derivation entry points
RANDOM = re.compile(r"^(rand\w*|normal_?|standard_normal|gauss|multivariate_normal|uniform_?|bernoulli|multinomial|"
                    r"poisson|choice|integers|random|permutation|shuffle|default_rng|Generator|manual_seed|rvs)$")
SKIPS = {"pytest.skip", "pytest.mark.skip", "unittest.skip"}
SKIP_RAISES = {"pytest.skip.Exception", "unittest.SkipTest"}


def calling(project: Project, pattern, universe) -> set:
    """The defs of ``universe`` calling a ``pattern``-named function, or reaching one that does."""
    direct = {fn for fn in universe for c in project.home[fn].owned[fn]
              if isinstance(c, ast.Call) and pattern.match(call_name(c))}
    return project.reaching(universe, direct)


def live(src: Source, fn) -> list[ast.AST]:
    """The nodes that run when ``fn`` runs: nested defs and lambdas only when ``fn`` calls or hands them on."""
    loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    out, stack = [], list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        out.append(node)
        parent = src.parent.get(node)
        handed = isinstance(parent, (ast.Call, ast.keyword)) or isinstance(parent, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in loaded for t in parent.targets)
        if not (isinstance(node, DEFS) and node.name not in loaded or isinstance(node, ast.Lambda) and not handed
                or isinstance(node, ast.ClassDef)):
            stack.extend(ast.iter_child_nodes(node))
    return out


def fraction_literal(node) -> bool:
    return isinstance(node, ast.Call) and dotted(node.func) in ("Fraction", "F") and bool(node.args) and all(
        isinstance(a, ast.Constant) or (isinstance(a, ast.UnaryOp) and isinstance(a.operand, ast.Constant))
        for a in node.args)


def literal_exponents(project: Project, src: Source, node) -> bool:
    """A Fraction literal, or a container of Fraction and number literals holding at least one (names followed)."""
    node = project.origin(src, node)
    if fraction_literal(node):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
        leaves = node.values if isinstance(node, ast.Dict) else node.elts
        return any(literal_exponents(project, src, x) for x in leaves) and all(
            literal_exponents(project, src, x) or project.constant(src, x) for x in leaves)
    return False


def root(node) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def consumed_derivations(project: Project, src: Source, fn, deriving: set) -> set[str]:
    """Names bound from a derivation (a `DERIVE` call, or a test helper making one) that the test also hands to
    another call: the derivation is an input to the test's subject, so its exponents are not the subject."""
    def derives(value):
        return any(isinstance(c, ast.Call) and (DERIVE.match(call_name(c)) or project.definition(src, c.func)
                                                in deriving) for c in ast.walk(value))
    nodes = list(ast.walk(fn))
    bound = {n.id for node in nodes if isinstance(node, ast.Assign) and derives(node.value)
             for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)}
    handed = {a.id for c in nodes if isinstance(c, ast.Call) and not DERIVE.match(call_name(c))
              for a in [*c.args, *(k.value for k in c.keywords)] if isinstance(a, ast.Name)}
    return bound & handed


def counting(project: Project, src: Source, node) -> bool:
    """``len(x)`` (not ``len(set(...))``, a distinctness check) or ``sum(1 for ...)``."""
    if not isinstance(node, ast.Call) or not node.args:
        return False
    name = project.qualified(src, node.func)
    first = node.args[0]
    if name == "builtins.len":
        return not (isinstance(first, ast.Call) and project.qualified(src, first.func) in (
            "builtins.set", "builtins.frozenset"))
    return name == "builtins.sum" and isinstance(first, ast.GeneratorExp) and project.constant(src, first.elt)


def is_count(project: Project, src: Source, node) -> bool:
    """A count against constants or other counts (either side), a bare or negated count, or a constant assert."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return is_count(project, src, node.operand)
    if isinstance(node, ast.BoolOp):
        return all(is_count(project, src, v) for v in node.values)
    if isinstance(node, ast.Compare):
        sides = [node.left, *node.comparators]
        return any(counting(project, src, s) for s in sides) and all(
            counting(project, src, s) or project.constant(src, s) for s in sides)
    return counting(project, src, node) or project.constant(src, node)


def is_check(project: Project, src: Source, call: ast.Call) -> bool:
    """A real assertion call: `pytest.raises` / `warns` as a context or call, `pytest.fail`, `pytest.approx` inside
    an assert, ``numpy.testing`` / ``torch.testing`` asserts, unittest's ``self.assert*``."""
    q = project.qualified(src, call.func) or ""
    if q in ("pytest.raises", "pytest.warns"):
        return isinstance(src.parent.get(call), (ast.withitem, ast.Expr))
    if q == "pytest.approx":
        return src.enclosing(call, ast.Assert) is not None
    return q == "pytest.fail" or q.startswith(("numpy.testing.assert_", "torch.testing.assert_")) \
        or dotted(call.func).startswith("self.assert")


def conditional(project: Project, src: Source, node) -> bool:
    """Something decides whether ``node`` runs: a non-constant ``if`` / ``while`` test, or an except handler."""
    return any(isinstance(a, ast.ExceptHandler) or isinstance(a, (ast.If, ast.IfExp, ast.While))
               and not project.constant(src, a.test) for a in src.ancestors(node))


def tolerance(project: Project, src: Source, node):
    """A tolerance's constant value: folded, or a parameter's constant default."""
    value = project.fold(src, node)
    b = project.unique(src, node) if value is UNKNOWN else None
    if b is not None and b.kind == "param":
        args = src.parent[b.node]
        positional = [*args.posonlyargs, *args.args]
        defaults = dict(zip(positional[len(positional) - len(args.defaults):], args.defaults)) | {
            a: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None}
        value = project.fold(src, defaults[b.node]) if b.node in defaults else UNKNOWN
    return value


def test_honesty(project: Project, src: Source, deriving: set, random: set):
    if src.path == "tests/references.py":
        return
    tests = test_functions(src)
    consumed = {fn: consumed_derivations(project, src, fn, deriving) for fn in tests}
    for node in src.nodes:
        fn = src.outermost_def(node)
        if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare) and fn in consumed \
                and any(isinstance(o, (ast.Eq, ast.NotEq)) for o in node.test.ops):
            sides = [node.test.left, *node.test.comparators]
            if any(literal_exponents(project, src, x) for x in sides) and any(root(x) in consumed[fn] for x in sides):
                yield src.at("handwritten-exponent", node, normalised(node.test))
        elif isinstance(node, ast.Assert) and fn is not None and random & {fn, src.owner.get(node)}:
            yield from bare_comparison(project, src, node)
        elif isinstance(node, ast.Call):
            yield from test_call(project, src, node, fn, random)
        elif isinstance(node, ast.Raise) and node.exc is not None and project.qualified(
                src, node.exc.func if isinstance(node.exc, ast.Call) else node.exc) in SKIP_RAISES \
                and not conditional(project, src, node):
            yield src.at("unconditional-skip", node, normalised(node))
        elif isinstance(node, ast.Attribute) and outermost(src, node) \
                and not isinstance(src.parent.get(node), ast.Call):
            q = project.qualified(src, node)
            if q == "pytest.mark.xfail":
                yield src.at("xfail-not-strict", node, dotted(node))
            elif q == "pytest.mark.skip" and not conditional(project, src, node):
                yield src.at("unconditional-skip", node, dotted(node))
    for fn in tests:
        run = live(src, fn) + [n for g in helpers(project, src, fn) for n in live(src, g)]
        asserts = [n.test for n in run if isinstance(n, ast.Assert)]
        checks = [c for c in run if isinstance(c, ast.Call) and is_check(project, src, c)]
        if asserts and all(is_count(project, src, a) for a in asserts) and not checks:
            yield src.at("count-only-test", fn, f"{fn.name}: only len() asserts")


def helpers(project: Project, src: Source, fn) -> set:
    """The defs of ``fn``'s file it reaches."""
    seen, frontier = {fn}, [fn]
    while frontier:
        for g in project.edges(frontier.pop()):
            if g not in seen and project.home[g] is src:
                seen.add(g)
                frontier.append(g)
    return seen - {fn}


def bare_comparison(project: Project, src: Source, node: ast.Assert):
    """``assert abs(x - y) < 0.05`` (or ``0.05 > abs(x - y)``, alone or joined by ``and``) on a sampled statistic."""
    tests = node.test.values if isinstance(node.test, ast.BoolOp) and isinstance(node.test.op, ast.And) else [node.test]
    for test in tests:
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1):
            continue
        small, large = (test.left, test.comparators[0]) if isinstance(test.ops[0], (ast.Lt, ast.LtE)) else \
            (test.comparators[0], test.left) if isinstance(test.ops[0], (ast.Gt, ast.GtE)) else (None, None)
        if isinstance(small, ast.Call) and project.qualified(src, small.func) == "builtins.abs" \
                and bare(project, src, large, []):
            yield src.at("bare-tolerance", node, normalised(test))


def test_call(project: Project, src: Source, node: ast.Call, fn, random: set):
    name = project.qualified(src, node.func)
    kwargs = {k.arg: k.value for k in node.keywords if k.arg}
    for k in node.keywords:
        if k.arg is None and isinstance(k.value, ast.Dict):
            kwargs |= {project.fold(src, key): v for key, v in zip(k.value.keys, k.value.values)}
    strict = project.fold(src, kwargs["strict"]) if "strict" in kwargs else None
    condition = node.args[0] if node.args else kwargs.get("condition")
    if name in SKIPS and not conditional(project, src, node) or name == "pytest.mark.skipif" and (
            condition is not None and project.fold(src, condition) not in (UNKNOWN, False, 0, None, "")):
        yield src.at("unconditional-skip", node, normalised(node))
    elif name == "pytest.mark.xfail" and strict is not True or name == "pytest.xfail":
        yield src.at("xfail-not-strict", node, normalised(node))
    outer = src.enclosing(node, DEFS)
    negated = isinstance(src.parent.get(node), ast.UnaryOp) and isinstance(src.parent[node].op, ast.Not)
    if outer is None or negated or not ({outer, fn} & random):
        return                      # a sampled statistic only; `not allclose(...)` asserts a difference
    positions = TOL_POSITIONS.get(call_name(node), {})
    given = {key: v for key, v in kwargs.items() if key in TOL_KEYS} | {
        key: node.args[i] for i, key in positions.items() if i < len(node.args)}
    compared = [a for i, a in enumerate(node.args) if i not in positions]
    for key in sorted(given):
        if bare(project, src, given[key], compared):
            value = tolerance(project, src, given[key])
            shown = ast.unparse(given[key])[:40] if value is UNKNOWN else repr(value)
            yield src.at("bare-tolerance", node, f"{dotted(node.func)}({key}={shown})")


def bare(project: Project, src: Source, node, compared: list) -> bool:
    """A tolerance not derived: a constant above TIGHT (not the rounding of a compared literal, nor a cited
    `# budget:`), or an expression whose own arithmetic sets a number by hand (`hand_picked`)."""
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    if found and found[1].kind == "assign" and BUDGET.match(found[0].comments.get(found[1].node.lineno, "")) \
            and parameter(project, found[0], found[1], set()):
        return False
    value = tolerance(project, src, node)
    if value is UNKNOWN:
        return hand_picked(project, src, node)
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > TIGHT \
        and not rounding_of(compared, value)


def hand_picked(project: Project, src: Source, node) -> bool:
    """A non-constant tolerance whose own arithmetic sets a number by hand: a fractional literal above TIGHT as a term,
    factor, divisor or exponent other than 1/2; a written factor of a band other than 1/2 (a root); an integer of 2 or
    more times a standard error (a hand-set z) beside no round-off scale (one at or below TIGHT, finfo); a fractional
    level given to a quantile; or a band at a level other than the declared one. Engine-stated allowances, a test's own parameters (constants it also
    computes with) and `# budget:` constants citing their finding are operands, not hand-set numbers."""
    terms = list(arithmetic(project, src, node, None, True, set(ast.walk(node))))
    roundoff = any(isinstance(leaf, ast.Attribute) and leaf.attr in ("eps", "epsilon")
                   or isinstance(value, (int, float)) and 0 < abs(value) <= TIGHT for _, leaf, value, _, _ in terms)
    return hand_z(project, src, node) and not roundoff or any(
        isinstance(value, (int, float)) and not isinstance(value, bool) and literal(project, s, leaf) and (
            op is BANDED and value != 0.5 and not roundoff or op is ast.Div and value != int(value)
            or op not in (ast.Pow, ast.Div, BANDED) and abs(value) > TIGHT and value != int(value))
        or isinstance(leaf, ast.Call) and call_name(leaf) in QUANTILES
        and any(fractional(a) for a in [*leaf.args, *(k.value for k in leaf.keywords)])
        or isinstance(leaf, ast.Call) and hand_level(project, s, leaf)
        for s, leaf, value, op, _ in terms)


def hand_level(project: Project, src: Source, call: ast.Call) -> bool:
    """A `tests.bands` call given a level other than the declared `LEVEL` (by keyword or position)."""
    q = project.qualified(src, call.func) or ""
    found = project.follow(q) if q.startswith(BANDS) else None
    if not found or found[1].kind != "def":
        return False
    names = [a.arg for a in found[1].node.args.args]
    given = [k.value for k in call.keywords if k.arg == "level"] + [
        a for i, a in enumerate(call.args) if i < len(names) and names[i] == "level"]
    return any(project.qualified(src, g) not in DECLARED_LEVELS for g in given)


def hand_z(project: Project, src: Source, node, depth=0) -> bool:
    """A top-level product of a standard error (a band, a sqrt, std or hypot call, or a name like ``se``) and a written
    integer of 2 or more: a hand-set z. Followed through sums and names bound by assignment."""
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    if depth < 8 and found and found[1].kind == "assign" and not project.constant(src, node):
        return hand_z(project, found[0], found[1].value, depth + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        return hand_z(project, src, node.left, depth) or hand_z(project, src, node.right, depth)
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div))):
        return False
    factors = list(product_factors(project, src, node))
    written = any(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 2 and v == int(v)
                  for _, _, v in factors)
    return written and any(isinstance(f, ast.Name) and SPREAD.search(f.id) or isinstance(f, ast.Call) and (
        call_name(f) in SPREADS or (project.qualified(s, f.func) or "").startswith(BANDS)) for s, f, _ in factors)


def product_factors(project: Project, src: Source, node, depth=0):
    """(source, factor, folded value or UNKNOWN) of a product, names bound to products followed."""
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
        yield from product_factors(project, src, node.left, depth)
        if isinstance(node.op, ast.Mult):
            yield from product_factors(project, src, node.right, depth)
    elif depth < 8 and found and found[1].kind == "assign" and isinstance(found[1].value, ast.BinOp) \
            and not project.constant(src, node):
        yield from product_factors(project, found[0], found[1].value, depth + 1)
    else:
        yield src, node, project.fold(src, node) if literal(project, src, node) else UNKNOWN


def literal(project: Project, src: Source, node) -> bool:
    """A number written in the source: a literal, or a name bound to one."""
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    value = found[1].value if found and found[1].kind == "assign" else node
    return isinstance(value, ast.Constant) or isinstance(value, ast.UnaryOp) and isinstance(value.operand, ast.Constant)


def parameter(project: Project, src: Source, b: Binding, tolerance: set) -> bool:
    """A constant the test also computes with (read outside the tolerance), or a `# budget:` constant: a stated
    approximation budget whose cited findings entry names it."""
    cited = BUDGET.match(src.comments.get(b.node.lineno, ""))
    if cited and isinstance(b.node, ast.Name) and re.search(rf"\b{b.node.id}\b", findings().get(cited.group(1), "")):
        return True
    return any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n not in tolerance and n.id == b.node.id
               and computed_with(project, src, n) and b in project.lookup(src, n) for n in src.nodes)


@functools.cache
def findings() -> dict[str, str]:
    """{date: the text of that date's entries} of the findings log."""
    out: dict[str, str] = defaultdict(str)
    date = ""
    for line in (ROOT / FINDINGS).read_text(encoding="utf-8").splitlines():
        date = line[3:13] if line.startswith("## ") else date
        out[date] += line + "\n"
    return dict(out)


def computed_with(project: Project, src: Source, node) -> bool:
    """``node`` is an argument of a call (at any depth: a computation's input, or the compared value itself), not under
    a tolerance keyword."""
    child = node
    for a in src.ancestors(node):
        if isinstance(a, ast.keyword) and a.arg in TOL_KEYS or isinstance(a, ast.Assert) and child is a.msg:
            return False
        if isinstance(a, ast.Call) and child is not a.func:
            return True
        child = a
    return False


def arithmetic(project: Project, src: Source, node, op, top: bool, tolerance: set, depth=0):
    """(source, operand, folded value or UNKNOWN, enclosing operator, in the top-level product) for the operands of
    ``node``'s arithmetic, names followed through their assignments (`parameter`s and engine-stated allowances are
    operands); a call, attribute or subscript is one operand. A factor of a band product has the operator BANDED."""
    found = project.resolve(src, node) if isinstance(node, ast.Name) else None
    stated = isinstance(node, (ast.Name, ast.Attribute)) \
        and (project.qualified(src, node) or "").startswith(ENGINE + ".")
    if stated or found and found[1].kind == "assign" and parameter(project, found[0], found[1], tolerance):
        value = project.fold(src, node)
        small = isinstance(value, (int, float)) and 0 < abs(value) <= TIGHT
        yield src, node, value if small else UNKNOWN, op, top                # a round-off parameter stays a scale
        return
    value = project.fold(src, node)
    if depth < 8 and found and found[1].kind == "assign" and value is UNKNOWN:
        yield from arithmetic(project, found[0], found[1].value, op, top, tolerance, depth + 1)
    elif isinstance(node, ast.BinOp):                                # operands, even of a foldable product
        product = isinstance(node.op, ast.Mult) and (op is BANDED or banded(project, src, node))
        kind = BANDED if product else type(node.op)
        inner = top and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult))
        yield from arithmetic(project, src, node.left, kind, inner or top and isinstance(node.op, ast.Div), tolerance,
                              depth)
        exponent = project.fold(src, node.right) if isinstance(node.op, ast.Pow) else UNKNOWN
        if isinstance(exponent, int) and 2.0 ** exponent <= TIGHT:   # a unit roundoff (``mpf(2) ** -53``, base >= 2)
            yield src, node, 2.0 ** exponent, op, top
        elif not isinstance(node.op, ast.Pow):
            yield from arithmetic(project, src, node.right, kind, inner, tolerance, depth)
        elif isinstance(exponent, float) and exponent != int(exponent) and exponent != 0.5:
            yield src, node.right, exponent, None, top                 # an exponent other than a root is a term
    elif isinstance(node, ast.UnaryOp) or value is UNKNOWN and isinstance(node, (ast.IfExp, ast.BoolOp)):
        for child in [node.operand] if isinstance(node, ast.UnaryOp) else \
                [node.body, node.orelse] if isinstance(node, ast.IfExp) else node.values:
            yield from arithmetic(project, src, child, op, top, tolerance, depth)
    else:
        yield src, node, value, op, top


def banded(project: Project, src: Source, node) -> bool:
    """A product with a `tests.bands` call or a round-off scale (a constant at or below TIGHT) among its factors."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return banded(project, src, node.left) or banded(project, src, node.right)
    value = project.fold(src, node)
    return isinstance(node, ast.Call) and (project.qualified(src, node.func) or "").startswith(BANDS) \
        or isinstance(value, (int, float)) and 0 < abs(value) <= TIGHT


def fractional(node) -> bool:
    """A fractional float literal above TIGHT anywhere in ``node`` (names not followed)."""
    return any(isinstance(n, ast.Constant) and type(n.value) is float and abs(n.value) > TIGHT
               and n.value != int(n.value) for n in ast.walk(node))


def rounding_of(compared: list, tol: float) -> bool:
    """The tolerance is the rounding of a decimal literal the call compares against (``approx(1.0156, abs=1e-3)``)."""
    for arg in compared:
        if is_float_literal(arg):
            text = repr(abs(arg.operand.value if isinstance(arg, ast.UnaryOp) else arg.value))
            k = len(text.split(".")[1]) if "." in text and "e" not in text else 0
            if k and 0.5 * 10 ** -k <= tol <= 10 ** (1 - k):
                return True
    return False


def test_functions(src: Source):
    """Module-level ``test*`` defs (async too) and ``test*`` methods of classes at any nesting."""
    out, stack = [], list(src.tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, DEFS) and node.name.startswith("test"):
            out.append(node)
        elif isinstance(node, ast.ClassDef):
            stack += node.body
    return sorted(out, key=lambda n: n.lineno)


# ----- rule 7: hygiene -----------------------------------------------------------------------------------------------
def semicolons(src: Source):
    for line in src.semicolons:
        text = src.lines[line - 1].strip()
        yield Violation("semicolon", src.path, src.scope_at(line), " ".join(text.split())[:80], line, text)


def references(project: Project, src: Source, node) -> set:
    """The defs and classes a node names: a resolved name (not from inside the def itself), an import-from, or a
    module attribute ``mod.name``."""
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
        out = {b.node for b in project.lookup(src, node) if b.kind in ("def", "class")
               and not b.node.lineno <= node.lineno <= b.node.end_lineno}
        return out | {project.definition(src, node)}
    if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) \
            and project.qualified(src, node.value) in project.modules:
        return {project.definition(src, node)}
    if isinstance(node, ast.alias) and isinstance(src.parent[node], ast.ImportFrom):
        hit = project.follow(f"{src.stem(src.parent[node])}.{node.name}")
        return {hit[1].node} if hit and hit[1].kind in ("def", "class") else set()
    return set()


def named_strings(project: Project, src: Source, node) -> set[str]:
    """Identifier strings that name a def: a getattr / hasattr / setattr name, an ``__all__`` entry."""
    if isinstance(node, ast.Call) and len(node.args) > 1 and project.qualified(src, node.func) in (
            "builtins.getattr", "builtins.hasattr", "builtins.setattr"):
        value = project.fold(src, node.args[1])
        return {value} if isinstance(value, str) else set()
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
        return {v for v in strings(project.fold(src, node.value)) if isinstance(v, str)}
    return set()


def exempt_decorator(project: Project, src: Source, decorator) -> bool:
    """A decorator through which something else calls the def: a fixture, an overload, a property accessor, a
    singledispatch registration."""
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if project.qualified(src, target) in ("pytest.fixture", "typing.overload"):
        return True
    if isinstance(target, ast.Attribute) and target.attr in ("setter", "getter", "deleter"):
        return True
    owner = project.definition(src, target.value) if isinstance(target, ast.Attribute) else None
    return target.attr == "register" and isinstance(owner, DEFS) and any(
        project.qualified(project.home[owner], d) in ("functools.singledispatch", "functools.singledispatchmethod")
        for d in owner.decorator_list) if owner is not None else False


def alive(project: Project) -> set:
    """Defs reached from live code: everything outside the engine, the engine's module and class bodies, and defs
    called from elsewhere (dunders, tests, exempt decorators); a reference from a dead def keeps nothing alive.
    A class member is reached by any ``x.name``; any def by a getattr / hasattr / ``__all__`` string naming it, or an
    import-from of a name the package's module `__getattr__` serves."""
    refs, members, names = defaultdict(set), defaultdict(set), defaultdict(set)
    by_name, member_defs = defaultdict(set), defaultdict(set)
    for src in project.sources.values():
        engine = src.path.startswith(ENGINE + "/")
        for node in src.nodes:
            key = src.owner.get(node) if engine else None
            refs[key] |= references(project, src, node)
            if isinstance(node, ast.alias) and isinstance(src.parent[node], ast.ImportFrom) and not project.follow(
                    f"{src.stem(src.parent[node])}.{node.name}"):
                names[key].add(node.name)       # a lazy re-export (a module `__getattr__`): matched by name
            names[key] |= named_strings(project, src, node)
            if isinstance(node, ast.Attribute):
                members[key].add(node.attr)
            if isinstance(node, (*DEFS, ast.ClassDef)):
                by_name[node.name].add(node)
                if isinstance(src.parent[node], ast.ClassDef):
                    member_defs[node.name].add(node)
    starts = [None] + [fn for src in project.sources.values() for fn in src.own if isinstance(fn, (*DEFS, ast.ClassDef))
                       and (dunder(fn.name) or fn.name.startswith("test") or any(
                           exempt_decorator(project, src, d) for d in fn.decorator_list))]
    found, frontier = set(starts), list(starts)
    while frontier:
        key = frontier.pop()
        reached = refs[key] | {d for m in members[key] for d in member_defs[m]} | {
            d for n in names[key] for d in by_name[n]}
        for d in reached - found:
            if d is not None:
                found.add(d)
                frontier.append(d)
    return found


def dead_code(project: Project, engine):
    reached = alive(project)
    for src in engine:
        for node in src.own:
            if isinstance(node, (*DEFS, ast.ClassDef)) and node not in reached:
                yield src.at("dead-code", node, f"{node.name} is reached from no live code")


def fingerprint(fn) -> str:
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
    return type(fn).__name__ + walk(fn.args) + walk(body)


def duplicates(sources):
    groups = defaultdict(list)
    for src in sources:
        for node in src.own:
            if isinstance(node, DEFS) and sum(1 for _ in ast.walk(node)) >= DUP_MIN_NODES:
                groups[fingerprint(node)].append((src, node))
    for group in groups.values():
        if len(group) > 1:
            names = ", ".join(f"{s.path}:{n.name}" for s, n in group)
            for src, node in group:
                yield src.at("duplicate-function", node, f"equal up to renaming: {names}")


# ----- driver --------------------------------------------------------------------------------------------------------
def load(root: Path, dirs=(ENGINE, TESTS, *READERS)) -> dict[str, Source]:
    out = {}
    for d in dirs:
        for path in sorted((root / d).rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            if rel != "tools/code_check_allow.py":            # its anchors and scopes name the flagged code
                out[rel] = Source(rel, path.read_text(encoding="utf-8"))
    return out


def check(sources: dict[str, Source]) -> list[Violation]:
    project = Project(sources)
    engine = [s for p, s in sources.items() if p.startswith(ENGINE + "/")]
    tests = [s for p, s in sources.items() if p.startswith(TESTS + "/")]
    base = sources.get("tensor_engine/primitives/base.py")
    theory = theory_methods(base, numeric_modules(engine), {s.module for s in engine}) if base else set()
    derivation = derivation_closure(engine)
    required = required_attrs(project, engine)
    test_defs = [fn for s in tests for fn in s.own if isinstance(fn, DEFS)]
    deriving = calling(project, DERIVE, test_defs)
    random = calling(project, RANDOM, test_defs + [fn for s in engine for fn in s.own if isinstance(fn, DEFS)])
    out: list[Violation] = []
    for src in engine:
        for rule in (float_equality, float_in_exact, mixed_boundaries, roles_from_names, frontend_direct_reads,
                     constant_hooks, hidden_reads, setup_guards):
            out += rule(project, src)
        out += silent_fallbacks(project, src, required)
        out += layering(src, derivation)
    out += numeric_in_derivation(project, rule_methods(engine, theory))
    for src in tests:
        out += test_honesty(project, src, deriving, random)
    for src in engine + tests:
        out += semicolons(src)
    out += dead_code(project, engine)
    out += duplicates(engine + tests)
    return sorted(out, key=lambda v: (v.rule, v.path, v.line))


def ruff(sources: dict[str, Source], root: Path = ROOT) -> list[Violation]:
    """The ruff codes `RULES` names, run with ``root``'s [tool.ruff] settings and no ``noqa``, less the imports and the
    fixture requests pytest reads by name, plus the imports a test module's ``__all__`` alone keeps."""
    if importlib.util.find_spec("ruff") is None:
        raise RuntimeError("ruff is not installed: `pip install -e .[dev]` (pyproject pins it)")
    found = subprocess.run([sys.executable, "-m", "ruff", "check", "--output-format", "json", "--exit-zero",
                            "--no-cache", "--ignore-noqa", ENGINE, TESTS], cwd=root, capture_output=True, text=True,
                           check=True)
    project, out = Project(sources), []
    for item in json.loads(found.stdout):
        src = sources[Path(item["filename"]).resolve().relative_to(root.resolve()).as_posix()]
        line, column = item["location"]["row"], item["location"]["column"] - 1
        if item["code"] == "F401" and (alias := node_at(src, ast.alias, line, column)) is not None \
                and read_by_pytest(project, src, alias):
            continue
        if item["code"] == "F811" and fixture_request(project, src, line, column):
            continue
        out.append(Violation(f"ruff-{item['code']}", src.path, src.scope_at(line), item["message"][:80], line,
                             item["message"]))
    for src in (s for p, s in sources.items() if p.startswith(TESTS + "/")):
        out += exported_only(project, src)
    return out


def exported_only(project: Project, src: Source):
    """Imports of a test module read by nothing but its ``__all__`` (ruff counts that as a use)."""
    listed = set().union(*(named_strings(project, src, n) for n in src.tree.body if isinstance(n, ast.Assign)))
    read = {b.node for n in src.nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            for b in project.lookup(src, n)}
    for name in sorted(listed):
        for b in src.root.bindings.get(name, []):
            if b.kind == "import" and b.node not in read and not read_by_pytest(project, src, b.node):
                message = f"`{b.target}` imported but unused"
                yield Violation("ruff-F401", src.path, "<module>", message[:80], b.node.lineno, message)


def read_by_pytest(project: Project, src: Source, alias: ast.alias) -> bool:
    """A module-level imported fixture a collected request names, or a test module's imported `test_*` def."""
    hit = _imported_def(project, src, alias)
    if hit is None or src.parent[alias] in src.owner:
        return False
    if hit[1].node.name.startswith("test") and hit[0].path.startswith(TESTS + "/") \
            and src.path.startswith(TESTS + "/") and Path(src.path).name.startswith("test_"):
        return True
    name = registered(project, hit, alias.asname or alias.name)
    return name is not None and any(
        name in {a.arg for a in all_args(fn.args)}
        for fn in src.own if isinstance(fn, DEFS) and requests(project, src, fn))


def fixture_request(project: Project, src: Source, line: int, column: int) -> bool:
    """A collected request's parameter at (``line``, ``column``) naming a fixture its same-named import registers."""
    arg = node_at(src, ast.arg, line, column)
    args = src.parent[arg] if arg else None
    fn = src.parent[args] if isinstance(args, ast.arguments) else None
    if not isinstance(fn, DEFS) or not requests(project, src, fn):
        return False
    return any(b.kind == "import" and (hit := _imported_def(project, src, b.node)) is not None
               and registered(project, hit, arg.arg) == arg.arg for b in src.root.bindings.get(arg.arg, []))


def node_at(src: Source, kind: type, line: int, column: int):
    """The ``kind`` node whose bound name starts at (``line``, ``column``), where ruff reports it."""
    def start(node):
        if isinstance(node, ast.alias) and node.asname:
            return node.end_lineno, node.end_col_offset - len(node.asname)
        return node.lineno, node.col_offset
    return next((n for n in src.nodes if isinstance(n, kind) and start(n) == (line, column)), None)


def _imported_def(project: Project, src: Source, alias: ast.alias):
    """The def a ``from`` import names, read from its source module's tree, else None."""
    statement = src.parent[alias]
    hit = project.follow(f"{src.stem(statement)}.{alias.name}") if isinstance(statement, ast.ImportFrom) else None
    return hit if hit and hit[1].kind == "def" else None


def registered(project: Project, hit, binding: str) -> str | None:
    """The name pytest registers the imported def ``hit`` under; None if no fixture or the name is unresolved."""
    decorator = next((d for d in hit[1].node.decorator_list if fixture(project, hit[0], d)), None)
    return None if decorator is None else _fixture_name(project, hit[0], decorator, binding)


def _fixture_name(project: Project, src: Source, decorator, binding: str, seen: frozenset = frozenset()) -> str | None:
    """The name ``decorator`` registers, from the `pytest.fixture` call it makes (through wrappers)."""
    name = project.qualified(src, decorator.func if isinstance(decorator, ast.Call) else decorator)
    if name != "pytest.fixture":    # a wrapper: its own keywords reach pytest only through the call it returns
        hit = project.follow(name) if name and name not in seen else None
        names = {_fixture_name(project, hit[0], call.func, binding, seen | {name})
                 for call in _wrapping_returns(hit[1].node) if fixture(project, hit[0], call.func)} if hit else set()
        return names.pop() if len(names) == 1 else None
    keys = [k for k in getattr(decorator, "keywords", ()) if k.arg in (None, "name")]
    if not keys:
        return binding
    # `**kw`, a computed `name=` or `name=None` is unresolved: the request fires
    value = keys[0].value
    return value.value if len(keys) == 1 and keys[0].arg and isinstance(value, ast.Constant) \
        and isinstance(value.value, str) else None


def requests(project: Project, src: Source, fn) -> bool:
    """Whether pytest collects ``fn`` (module level, or in a module-level `Test*` class) as a test or a fixture."""
    owner = src.parent[fn]
    return (owner is src.tree or isinstance(owner, ast.ClassDef) and owner.name.startswith("Test")
            and src.parent[owner] is src.tree) and (
        fn.name.startswith("test") or any(fixture(project, src, d) for d in fn.decorator_list))


def fixture(project: Project, src: Source, decorator, seen: frozenset = frozenset()) -> bool:
    """``@pytest.fixture`` (called or not), or a project decorator whose def (itself or one it holds) returns
    ``pytest.fixture(...)(f)`` of its own parameter ``f`` (`tests.prebuild.shared_build`)."""
    name = project.qualified(src, decorator.func if isinstance(decorator, ast.Call) else decorator)
    if name == "pytest.fixture":
        return True
    hit = project.follow(name) if name and name not in seen else None
    if hit is None or hit[1].kind != "def":
        return False
    return any(fixture(project, hit[0], call.func, seen | {name}) for call in _wrapping_returns(hit[1].node))


def _wrapping_returns(node: ast.AST):
    """The calls a def in ``node`` returns applied to one of its own parameters (``return wrap(...)(f)``)."""
    for fn in (n for n in ast.walk(node) if isinstance(n, DEFS)):
        params = {a.arg for a in all_args(fn.args)}
        for ret in ast.walk(fn):
            call = ret.value if isinstance(ret, ast.Return) else None
            if isinstance(call, ast.Call) and any(isinstance(a, ast.Name) and a.id in params for a in call.args):
                yield call


def repo_violations() -> list[Violation]:
    sources = load(ROOT)
    return sorted(check(sources) + ruff(sources), key=lambda v: (v.rule, v.path, v.line))


def main(argv):
    only = argv[argv.index("--rule") + 1] if "--rule" in argv else None
    found = [v for v in repo_violations() if only in (None, v.rule)]
    if "--list" in argv:
        for v in found:
            print(f"{v.path}:{v.line}: {v.rule} [{v.scope}] {v.anchor} | {v.message}")
    for rule, n in sorted(Counter(v.rule for v in found).items()):
        print(f"{rule:30} {n:5}  {RULES[rule].why}")


if __name__ == "__main__":
    main(sys.argv[1:])
