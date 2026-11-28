"""The optimizer contract (`tensor_engine.contract`): equal for equal declared state, unequal for each declared field,
refused for state outside the engine that declares no identity, compared by a declared ``contract_key``, and stable
under hash randomisation."""
import copy
import dataclasses
import json
import os
import subprocess
import sys
import types
from enum import Enum
from fractions import Fraction
from unittest import mock

import pytest

from tensor_engine import ADAM, MUON, Mono, Sphere, calculus, derive_for, parameterize
from tensor_engine.calculus import Assignment, Chain, Elementwise, Manifold, MemoryClass, MemoryClocks
from tensor_engine.contract import UndeclaredContract, describe, update_contract
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import both_fans_grow, is_matrix, is_vector, param_geometry
from tensor_engine.sde import H

GRAPH = mlp()
GEOMETRY = param_geometry(GRAPH)
DECLARE = 'declare its identity with contract_key = "<name>@<version>", a class attribute of its own class'


def _contracts(optimizer) -> dict[str, tuple[str, ...]]:
    """Every parameter's contract update under ``optimizer``."""
    return {name: update_contract(optimizer, p, GEOMETRY[name]).update for name, p in GRAPH.params.items()}


def _always(param, geometry):
    return True


@pytest.mark.parametrize("equal", [
    copy.deepcopy(ADAM), Chain(ADAM.transform, "renamed"),
    Chain(ADAM.transform, "clocked", memory_clocks=MemoryClocks.default(MemoryClass.SLOW))],
    ids=["copy", "renamed", "declared_default_clocks"])
def test_equal_declared_state_is_one_contract(equal):
    assert _contracts(equal) == _contracts(ADAM)


def test_a_hand_built_assignment_is_the_sphere_it_equals():
    """`Sphere` only builds an `Assignment`: one written out rule by rule (its predicates are not recorded) is it."""
    sphere = Manifold()
    hand = Assignment([(is_vector, ADAM, None), (both_fans_grow, ADAM, sphere), (is_matrix, ADAM, sphere)], "hand")
    assert _contracts(hand) == _contracts(Sphere(ADAM))


def _alternate(value):
    """The values a declared field could take instead of ``value``."""
    if isinstance(value, Enum):
        return [member for member in type(value) if member is not value]
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int | Fraction):
        return [value + 1]
    if isinstance(value, float):
        return [value / 2]
    return {"full": ["one"], "polar": ["linear"]}[value]


def _changed(build, owner, name):
    """``build`` of ``owner`` with its field ``name`` changed to the first alternate the descriptor accepts."""
    for value in _alternate(getattr(owner, name)):
        try:
            changed = build(dataclasses.replace(owner, **{name: value}))
            return _contracts(changed)
        except ValueError:
            continue
    raise AssertionError(f"no alternate of {type(owner).__name__}.{name} builds a descriptor")


FIELDS = [(build, owner, f.name) for build, owner in (
    (Chain, MUON.transform), (Chain, Elementwise(memory_class=MemoryClass.SLOW)),
    (lambda manifold: Assignment([(_always, ADAM, manifold)], "sphere"), Manifold()))
    for f in dataclasses.fields(owner)]


@pytest.mark.parametrize("build, owner, name", FIELDS, ids=[f"{type(o).__name__}.{n}" for _, o, n in FIELDS])
def test_each_declared_field_is_part_of_the_contract(build, owner, name):
    assert _changed(build, owner, name) != _contracts(build(owner))


@pytest.mark.parametrize("changed", [
    Chain(ADAM.transform, gradient_coupled_l2=True), Chain(ADAM.transform, gradient_coupled_l2=True, coupled_decay=0.1),
    Chain(ADAM.transform, memory_clocks=MemoryClocks(H, Mono.of(batch=1)))],
    ids=["coupled_l2", "coupled_decay", "clocks"])
def test_each_declared_descriptor_setting_is_part_of_the_contract(changed):
    assert _contracts(changed)["W_h1"] != _contracts(ADAM)["W_h1"]


class UserChain(calculus.Chain):
    def lr(self, r, alpha):
        return super().lr(r, alpha) - Mono.of(width=1)


def _user_transform():
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):    # registered for this test only
        @dataclasses.dataclass(frozen=True)
        class UserElementwise(calculus.Elementwise):
            def entry(self, g, fi, fo):
                return super().entry(g, fi, fo) + Mono.of(width=1)
    return Chain(UserElementwise(), "user_transform")


@dataclasses.dataclass(frozen=True)
class UserSphere(calculus.Manifold):
    def step_entry(self, r, alpha, inner):
        return super().step_entry(r, alpha, inner) - Mono.of(width=1)


def _overridden():
    out = copy.deepcopy(ADAM)
    out.lr = types.MethodType(lambda self, r, alpha: calculus.Optimizer.lr(self, r, alpha), out)
    return out


def _holding(extra):
    out = copy.deepcopy(ADAM)
    out.extra = extra
    return out


class Shift(int):
    """A user number."""


@pytest.mark.parametrize("build", [
    lambda: UserChain(ADAM.transform, "user"), _user_transform, lambda: Assignment([(_always, ADAM, UserSphere())], "s"),
    _overridden, lambda: _holding(lambda: 1), lambda: _holding(Shift(1))],
    ids=["descriptor", "transform", "manifold", "instance_method", "lambda_field", "number_subclass"])
def test_state_outside_the_engine_without_a_declared_identity_is_refused(build):
    with pytest.raises(UndeclaredContract, match=f"cannot record a .*{DECLARE}"):
        derive_for(GRAPH, build())


def test_a_value_containing_itself_is_refused_by_name():
    """A cycle (a keyed object holding itself, a dict holding itself) is refused as undeclared state, not by recursion."""
    keyed = type("Keyed", (UserChain,), {"contract_key": "k@1"})(ADAM.transform, "keyed")
    keyed.me = keyed
    loop = {}
    loop["loop"] = loop
    for value in (keyed, loop):
        with pytest.raises(UndeclaredContract, match="contains itself"):
            describe(value)


def _keyed(key, read):
    """A user descriptor declaring ``key``, holding a callable ``read`` the key stands for."""
    keyed = type("Keyed", (UserChain,), {"contract_key": key})(ADAM.transform, "keyed")
    keyed.read = read
    return keyed


def test_a_declared_identity_is_compared_by_its_key():
    d = derive_for(GRAPH, _keyed("mine@1", lambda: 0))
    assert parameterize(d, _keyed("mine@1", lambda: 1)) == parameterize(d, _keyed("mine@1", lambda: 0))
    with pytest.raises(ValueError, match="whose descriptor: .*mine@1.* is keyed's descriptor: .*mine@2"):
        parameterize(d, _keyed("mine@2", lambda: 0))


def test_describe_orders_sets_by_their_description():
    assert describe(frozenset({"b", "a", 2})) == describe(frozenset({2, "a", "b"})) == "{'a', 'b', 2}"


SCRIPT = """
import json, sys
import tensor_engine.geometry
from tensor_engine import calculus
from tensor_engine.contract import update_contract
from tensor_engine.model_zoo.models import mlp
from tensor_engine.param_geometry import param_geometry
class Keyed(calculus.Chain):
    contract_key = "keyed@1"
keyed = Keyed(calculus.ADAM.transform, "keyed")
keyed.names = frozenset("abcdefghij")
presets = {v.name: v for n, m in sorted(sys.modules.items()) if n.startswith("tensor_engine")
           for v in vars(m).values() if isinstance(v, calculus.Optimizer)}
graph = mlp()
geometry = param_geometry(graph)
print(json.dumps({o.name: {n: update_contract(o, p, geometry[n]).update for n, p in graph.params.items()}
                  for o in [*presets.values(), keyed]}))
"""


def test_contract_text_is_stable_under_hash_randomisation():
    """Every engine preset's contract (and a keyed descriptor's frozenset field) prints alike under two hash seeds."""
    runs = [json.loads(subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True,
                                      env={**os.environ, "PYTHONHASHSEED": seed}).stdout) for seed in ("1", "2")]
    assert runs[0] == runs[1] and {"adam", "muon", "hyperp", "keyed"} <= runs[0].keys()
