"""The trace's builder reads module state and FX node arguments only through `read_log`'s views and logging containers,
so `Traced.check_forward` replays every value it consumes (the rule moves into `tools/code_check.py` with it)."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tensor_engine"
# (file, function) -> why it may reach around the read log
ALLOWED = {("frontend.py", "activation_module"): "reads its module's setting names (and a default module's); each "
                                                 "value it uses through the view"}


def violations(source: str, scope) -> list[tuple[str, str]]:
    """(function, what) for each way around the read log in the functions ``scope`` picks of ``source``: ``vars()``,
    ``__dict__``, ``object.__getattribute__``, a node's ``_args``/``_kwargs``, or the copies of a node's arguments C
    code takes without the containers' methods (``list(node.args)``, ``node.args + ...``)."""
    found = []

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if function is not None:
            what = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars":
                what = "vars()"
            elif isinstance(node, ast.Attribute) and node.attr in ("__dict__", "_args", "_kwargs"):
                what = node.attr
            elif isinstance(node, ast.Attribute) and node.attr == "__getattribute__" \
                    and isinstance(node.value, ast.Name) and node.value.id == "object":
                what = "object.__getattribute__"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "list" \
                    and node.args and isinstance(node.args[0], ast.Attribute) and node.args[0].attr in ("args",
                                                                                                          "kwargs"):
                what = "list(node arguments)"
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and any(
                    isinstance(side, ast.Attribute) and side.attr == "args" for side in (node.left, node.right)):
                what = "node.args +"
            if what is not None:
                found.append((function, what))
        for child in ast.iter_child_nodes(node):
            visit(child, function)

    for top in scope(ast.parse(source)):
        visit(top, None)
    return found


def _builder(tree):
    return [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_Builder"]


def _everything(tree):
    return tree.body


def test_builder_code_reads_module_state_and_node_arguments_only_through_the_read_log():
    found = {("frontend.py", function, what)
             for function, what in violations((ROOT / "frontend.py").read_text(), _builder)}
    for path in sorted((ROOT / "primitives").glob("*.py")):
        if path.name != "__init__.py":         # the registry's install, no rule code
            found |= {(path.name, function, what) for function, what in violations(path.read_text(), _everything)}
    assert {(file, function) for file, function, _ in found} - set(ALLOWED) == set(), sorted(found)
    assert set(ALLOWED) <= {(file, function) for file, function, _ in found}, "stale entries in ALLOWED"


def test_the_rule_flags_a_planted_bypass_and_not_a_logged_read():
    planted = "def rule(self, n, mod):\n    return vars(mod)['eps'], list(n.args), n._kwargs\n"
    logged = "def rule(self, n, mod):\n    return mod.eps, n.args[1], n.kwargs.get('dim')\n"
    assert [what for _, what in violations(planted, _everything)] == ["vars()", "list(node arguments)", "_kwargs"]
    assert violations(logged, _everything) == []
