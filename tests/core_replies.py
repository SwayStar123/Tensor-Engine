"""Audit named reply fields, not wire tokens or the semantics of the Lean statements."""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "tensor_engine"
QUERIES = ROOT / "formal/TensorEngine/Core/Queries.lean"


def covered(source, proved):
    """Field labels live with proved, and only count against a theorem the native registry actually exports."""
    entries = source.split("def proved :", 1)[1].split("\ndef ", 1)[0]
    for query, theorem, record, fields in re.findall(r"-- covers (\S+) (\S+) (\S+) (.+)", entries):
        if any(t.endswith("." + theorem) for t in proved.get(query, ())):
            for field in fields.split():
                yield f"{record}.{field}"


def boundary(source):
    """Discover record constructors and the APIs returning them (including unions)."""
    tree = ast.parse(source)
    records = {c.name for c in tree.body if isinstance(c, ast.ClassDef)
               and any(isinstance(n, ast.AnnAssign) for n in c.body)}
    api = {}
    for f in tree.body:
        if not isinstance(f, ast.FunctionDef):
            continue
        names = set(re.findall(r"\w+", ast.unparse(f.returns))) if f.returns else set()
        names.update(n.value.func.id for n in ast.walk(f) if isinstance(n, ast.Return)
                     and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name))
        if replies := records & names:
            # Never silently pick one arm of a new union of record types.
            api[f.name], = replies
    return api | {c: c for c in api.values()}


class Reads(ast.NodeVisitor):
    """Follow core calls, their local aliases and annotated arguments within lexical scopes."""
    def __init__(self, api, internal=False):
        self.api = api
        self.names = {}
        self.symbols = dict(api) if internal else {}
        self.modules = {"core"}
        self.found = set()

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if (node.module or "").split(".")[-1] == "core" and alias.name in self.api:
                self.symbols[alias.asname or alias.name] = self.api[alias.name]
            elif alias.name == "core":
                self.modules.add(alias.asname or alias.name)

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "tensor_engine.core":
                self.modules.add(alias.asname or alias.name)

    def symbol(self, node):
        if isinstance(node, ast.Name):
            return self.symbols.get(node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self.symbol(node.left) or self.symbol(node.right)
        if isinstance(node, ast.Attribute) and node.attr in self.api and ast.unparse(node.value) in self.modules:
            return self.api[node.attr]

    def record(self, node):
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Call):
            return self.symbol(node.func)
        if isinstance(node, ast.NamedExpr):
            return self.record(node.value)

    def visit_FunctionDef(self, node):
        outer = self.names, self.symbols
        self.names, self.symbols = self.names.copy(), self.symbols.copy()
        for arg in (*node.args.args, *node.args.kwonlyargs):
            if record := self.symbol(arg.annotation):
                self.names[arg.arg] = record
        self.generic_visit(node)
        self.names, self.symbols = outer

    def bind(self, target, value):
        if isinstance(target, (ast.List, ast.Tuple)) and isinstance(value, (ast.List, ast.Tuple)):
            for t, v in zip(target.elts, value.elts):
                self.bind(t, v)
        elif isinstance(target, ast.Name) and (record := self.record(value)):
            self.names[target.id] = record
        elif isinstance(target, ast.Name) and (api := self.symbol(value)):
            self.symbols[target.id] = api

    def visit_Assign(self, node):
        for t in node.targets:
            self.bind(t, node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and (record := self.record(node.value) or self.symbol(node.annotation)):
            self.names[node.target.id] = record
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        self.bind(node.target, node.value)
        self.generic_visit(node)

    def visit_Call(self, node):
        # Methods of the string alternative of a refusal are not reply fields.
        if isinstance(node.func, ast.Attribute) and hasattr(str, node.func.attr):
            self.visit(node.func.value)
            for arg in (*node.args, *node.keywords):
                self.visit(arg)
        else:
            self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load) and (record := self.record(node.value)):
            self.found.add(f"{record}.{node.attr}")
        self.generic_visit(node)


def consumed(source, api, internal=False):
    scan = Reads(api, internal)
    scan.visit(ast.parse(source))
    return scan.found


def decoded(tree, module):
    """Defn's local codecs decode core.ask strings themselves. Charge their entire record on construction."""
    records = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    calls = {f.name: {ast.unparse(c.func) for c in ast.walk(f) if isinstance(c, ast.Call)}
             for f in tree.body if isinstance(f, ast.FunctionDef)}
    decoders = {"core.ask"} | {f for f, used in calls.items() if "core.ask" in used}
    for used in calls.values():
        if used & decoders:
            for record in used & records.keys():
                for field in records[record].body:
                    if isinstance(field, ast.AnnAssign):
                        yield f"{module}.{record}.{field.target.id}"


def reads():
    path = ENGINE / "core.py"
    api = boundary(path.read_text(encoding="utf8"))
    fields = set()
    for file in ENGINE.rglob("*.py"):
        source = file.read_text(encoding="utf8")
        if "core" in source:
            fields.update(consumed(source, api, file == path))
            if "core.ask(" in source and "defn" in file.parts:
                fields.update(decoded(ast.parse(source), file.stem))
    return fields
