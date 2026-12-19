"""Structural readers must not select a primitive, a claim spelling or a fixed operand."""
import ast
from collections import Counter
from pathlib import Path

from tensor_engine import claims
from tensor_engine.claims.core import Claim
from tensor_engine.primitives import KINDS, PRIMITIVES
from tensor_engine.primitives.base import Primitive

ROOT = Path(__file__).resolve().parents[1] / "tensor_engine"
MODULES = {type(p).__module__.split(".")[-1] for p in PRIMITIVES.values()}
CLASSES = {type(p).__name__ for p in PRIMITIVES.values()}
CLAIMS = {k for k, v in vars(claims).items() if isinstance(v, Claim)}
SPELLINGS = KINDS | CLAIMS | {getattr(claims, k).name for k in CLAIMS}


def name(expr):
    return getattr(expr, "id", getattr(expr, "attr", None))


class Sites(ast.NodeVisitor):
    def __init__(self, path):
        self.path = path
        self.scope = []
        self.aliases = {}
        self.found = Counter()

    def hit(self, node):
        self.found[f"{self.path}:{'.'.join(self.scope)}: {ast.unparse(node)}"] += 1

    def visit_FunctionDef(self, node):
        outer = self.aliases
        self.aliases = outer.copy()
        for arg in (*node.args.args, *node.args.kwonlyargs):
            if name(arg.annotation) in ("Op", "Primitive", "Claim"):
                self.aliases[arg.arg] = "owner"
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()
        self.aliases = outer

    def visit_ImportFrom(self, node):
        module = (node.module or "").split(".")
        if "primitives" in module or self.path.startswith("primitives/") and node.level == 1:
            for a in node.names:
                if module[-1] in MODULES:
                    self.aliases[a.asname or a.name] = "helper"
                elif a.name in MODULES:
                    self.aliases[a.asname or a.name] = "module"

    def visit_Import(self, node):
        for a in node.names:
            if "primitives" in a.name.split(".") and a.name.split(".")[-1] in MODULES:
                self.aliases[a.asname or a.name] = "module"

    def role(self, expr):
        key = name(expr)
        if isinstance(expr, ast.Name) and self.aliases.get(key):
            return self.aliases[key]
        if key in ("claim_name", "op_name", "op_kind") or isinstance(expr, ast.Attribute) and key == "claim":
            return "selector"
        if key in ("op", "producer", "primitive", "claim") or key in CLAIMS or key in CLASSES:
            return "owner"
        if key == "inputs":
            return "inputs"
        if isinstance(expr, ast.Attribute):
            if key == "__name__" or key in ("kind", "name") and (
                    self.role(expr.value) == "owner" or name(expr.value) == "self" and self.path.startswith("primitives/")):
                return "selector"
            if (key == "name" and isinstance(expr.value, ast.Attribute) and expr.value.attr == "output"
                    and self.role(expr.value.value) == "owner"):
                return "output"
            if self.role(expr.value) == "module":
                return "helper"
            if key in MODULES and name(expr.value) == "primitives":
                return "module"
        if isinstance(expr, ast.Call):
            if name(expr.func) == "of" or name(expr.func) in CLASSES:
                return "owner"
            if name(expr.func) == "type" and expr.args and self.role(expr.args[0]) == "owner":
                return "selector"
        if isinstance(expr, ast.Subscript) and name(expr.value) == "PRIMITIVES":
            return "owner"
        if isinstance(expr, ast.Constant) and expr.value in SPELLINGS:
            return "selector"

    def selector(self, expr):
        return any(self.role(x) == "selector" for x in ast.walk(expr))

    def bind(self, target, expr):
        if isinstance(target, (ast.List, ast.Tuple)) and isinstance(expr, (ast.List, ast.Tuple)):
            for t, e in zip(target.elts, expr.elts):
                self.bind(t, e)
        elif isinstance(target, ast.Name):
            role = self.role(expr)
            if role is None and isinstance(expr, (ast.List, ast.Set, ast.Tuple, ast.Dict)) and self.selector(expr):
                role = "selector"
            self.aliases[target.id] = role

    def visit_Assign(self, node):
        for t in node.targets:
            self.bind(t, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        self.bind(node.target, node.value)
        self.generic_visit(node)

    visit_NamedExpr = visit_AnnAssign

    def visit_Compare(self, node):
        if self.selector(node) or any(self.role(x) == "output" for x in (node.left, *node.comparators)):
            self.hit(node)
        self.generic_visit(node)

    def visit_Match(self, node):
        if self.selector(node.subject) or self.role(node.subject) == "output":
            self.hit(node.subject)
        else:
            for case in node.cases:
                if isinstance(case.pattern, (ast.MatchValue, ast.MatchOr)) and self.selector(case.pattern):
                    self.hit(case.pattern)
        self.generic_visit(node)

    def visit_Call(self, node):
        f = node.func
        private = (isinstance(f, ast.Attribute) and f.attr.startswith("_") and not f.attr.startswith("__")
                   and not hasattr(Primitive, f.attr) and self.role(f.value) == "owner")
        if private or self.role(f) == "helper":
            self.hit(node)
        self.generic_visit(node)

    def visit_Subscript(self, node):
        index = node.slice
        parts = (index.lower, index.upper) if isinstance(index, ast.Slice) else (index,)
        literals = (i.operand if isinstance(i, ast.UnaryOp) else i for i in parts)
        if self.role(node.value) == "inputs" and any(isinstance(i, ast.Constant) and isinstance(i.value, int)
                                                     for i in literals):
            self.hit(node)
        self.generic_visit(node)


def sites(path, source):
    scan = Sites(path)
    scan.visit(ast.parse(source))
    return scan.found


def differences(found, ledger):
    allowed = Counter()
    for line in ledger.splitlines():
        if line and not line.startswith("#"):
            key, _, reason = line.partition("  # ")
            assert reason.strip(), f"missing reason: {line}"
            allowed[key] += 1
    return [f"new: {s}" for s in (found - allowed).elements()] + [
        f"remove from ledger: {s}" for s in (allowed - found).elements()]


def current():
    result = Counter()
    for path in [*sorted((ROOT / "defn").rglob("*.py")), ROOT / "primitives/base.py"]:
        result.update(sites(path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf8")))
    return result
