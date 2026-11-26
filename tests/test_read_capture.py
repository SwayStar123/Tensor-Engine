"""`read_log`'s logging containers log every read of a node's arguments (`tools/code_check.py`'s frontend-direct-read
rule keeps builder code from reaching around them)."""
import copy

import pytest
import torch
import torch.fx as fx
import torch.fx.interpreter

from tensor_engine.read_log import Reads, _Args, _Kwargs, _List, _read_all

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
    """Each read logs the entries it reads: a slice its own, any other read both. (A list is not hashable.)"""
    seen = []
    SEQUENCE_READS[read](kind((1, 2.5), seen.append), plain)
    assert _entries(seen) == ({1} if read == "slice" else {0, 1})


@pytest.mark.parametrize("read", sorted(MAPPING_READS))
def test_every_read_of_keyword_arguments_is_logged(read):
    seen = []
    MAPPING_READS[read](_Kwargs({"a": 1}, seen.append))
    assert _entries(seen) == {"a"}


def _entries(seen: list) -> set:
    """The entries the logged readings name (an index or key, or a range or list of them)."""
    return {entry for reading in seen for entry in (reading if isinstance(reading, (range, list)) else [reading])}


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
