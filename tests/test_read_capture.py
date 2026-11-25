"""The trace's builder reads module settings and FX node arguments only through `read_log`'s views and logging
containers, so `Traced.check_forward` replays every value it consumes (the rule moves into `tools/code_check.py` with
it)."""
import ast
import copy
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.fx.interpreter

from tensor_engine.read_log import Reads, _Args, _Kwargs, _List, _read_all

ROOT = Path(__file__).resolve().parents[1] / "tensor_engine"
# (file, function) -> why it may reach around the read log
ALLOWED = {("frontend.py", "activation_module"): "reads its module's setting names (and a default module's); each "
                                                 "value it uses through the view",
           ("frontend.py", "__init__"): "builds the views from the builds' own modules (`raw_modules`)",
           ("frontend.py", "check_reads"): "reads each build's own value back to compare it (`raw_modules`)"}


def violations(source: str, scope) -> list[tuple[str, str]]:
    """(function, what) for each way around the read log in the functions ``scope`` picks of ``source``: ``vars()``,
    ``__dict__``, ``object.__getattribute__``, a node's ``_args``/``_kwargs``, the builds' unwrapped modules
    (``raw_modules``)."""
    found = []

    def visit(node, function):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            function = node.name
        if function is not None:
            what = None
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "vars":
                what = "vars()"
            elif isinstance(node, ast.Attribute) and node.attr in ("__dict__", "_args", "_kwargs", "raw_modules"):
                what = node.attr
            elif isinstance(node, ast.Attribute) and node.attr == "__getattribute__" \
                    and isinstance(node.value, ast.Name) and node.value.id == "object":
                what = "object.__getattribute__"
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
    planted = "def rule(self, n, mod):\n    return vars(mod)['eps'], n._kwargs, self.raw_modules\n"
    logged = "def rule(self, n, mod):\n    return mod.eps, n.args[1], n.kwargs.get('dim')\n"
    assert [what for _, what in violations(planted, _everything)] == ["vars()", "_kwargs", "raw_modules"]
    assert violations(logged, _everything) == []


SEQUENCE_READS = {"index": lambda a, plain: a.index(2.5), "count": lambda a, plain: a.count(1),
                  "add": lambda a, plain: a + plain((3,)), "radd": lambda a, plain: plain((0,)) + a,
                  "mul": lambda a, plain: a * 2, "hash": lambda a, plain: hash(a), "repr": lambda a, plain: repr(a),
                  "str": lambda a, plain: str(a), "list": lambda a, plain: list(a), "tuple": lambda a, plain: tuple(a),
                  "equal": lambda a, plain: a == plain((1, 2.5)), "in": lambda a, plain: 1 in a,
                  "star": lambda a, plain: (lambda *x: x)(*a), "slice": lambda a, plain: a[1:],
                  "unpack": lambda a, plain: [first for first, _ in [a]], "less": lambda a, plain: a < plain((5,)),
                  "reversed": lambda a, plain: list(reversed(a)), "copy": lambda a, plain: copy.copy(a),
                  "map_arg": lambda a, plain: _walked(a)}
MAPPING_READS = {"get": lambda k: k.get("a"), "item": lambda k: k["a"], "items": lambda k: list(k.items()),
                 "values": lambda k: list(k.values()), "star": lambda k: (lambda **x: x)(**k), "dict": dict,
                 "pop": lambda k: k.pop("a"), "setdefault": lambda k: k.setdefault("a", 0),
                 "popitem": lambda k: k.popitem(), "copy": lambda k: k.copy(), "repr": repr, "equal": lambda k: k == {},
                 "deepcopy": copy.deepcopy, "map_arg": lambda k: _walked(k)}
WALKS = {"fx.map_arg": lambda: fx.map_arg, "fx.node.map_aggregate": lambda: fx.node.map_aggregate,
         "fx.graph": lambda: torch.fx.graph.map_arg, "fx.interpreter": lambda: torch.fx.interpreter.map_arg}


def _walked(value, walk="fx.map_arg"):
    """fx's C walk over ``value``, as a module bound it, inside a capture (`Reads.capturing` logs what it walks)."""
    with Reads().capturing([]):
        return WALKS[walk]()(value, lambda node: node)


@pytest.mark.parametrize("walk", sorted(WALKS))
def test_every_binding_of_fx_walks_logs_inside_a_capture(walk):
    seen = []
    _walked(_Args((1, _Kwargs({"k": 2.5}, seen.append)), seen.append), walk)
    assert {repr(read) for read in seen} == {repr(range(0, 2)), repr(["k"])}     # a walk through a walk logs twice


@pytest.mark.parametrize("kind, plain, read", [(kind, plain, read) for kind, plain in ((_Args, tuple), (_List, list))
                                               for read in sorted(SEQUENCE_READS) if plain is tuple or read != "hash"])
def test_every_read_of_a_sequence_of_arguments_is_logged(kind, plain, read):
    """(A list is not hashable.)"""
    seen = []
    SEQUENCE_READS[read](kind((1, 2.5), seen.append), plain)
    assert seen


@pytest.mark.parametrize("read", sorted(MAPPING_READS))
def test_every_read_of_keyword_arguments_is_logged(read):
    seen = []
    MAPPING_READS[read](_Kwargs({"a": 1}, seen.append))
    assert seen


def _graph():
    graph = fx.Graph()
    x = graph.placeholder("x")
    graph.output(graph.call_function(torch.add, (x, 1.5), {"alpha": 2}))
    return fx.GraphModule(torch.nn.Module(), graph)


def _state(gm):
    return [(node._args, node._kwargs, type(node._args), type(node._kwargs)) for node in gm.graph.nodes], \
        {name: walk() for name, walk in WALKS.items()}


def test_a_capture_restores_the_nodes_and_walks_after_an_error_and_refuses_to_nest():
    gm = _graph()
    before = _state(gm)
    with pytest.raises(ZeroDivisionError):
        with Reads().capturing([gm]):
            assert all(isinstance(node._args, _Args) for node in gm.graph.nodes)
            assert WALKS["fx.map_arg"]() is not before[1]["fx.map_arg"]
            1 / 0
    assert _state(gm) == before
    with Reads().capturing([gm]):
        with pytest.raises(RuntimeError, match="does not nest"):
            with Reads().capturing([gm]):
                pass
    assert _state(gm) == before


def test_reading_a_cyclic_argument_logs_it_once_and_stops():
    seen = []
    items = _List([1], seen.append)
    list.append(items, items)
    assert _read_all(items) is items
    assert len(seen) == 1
