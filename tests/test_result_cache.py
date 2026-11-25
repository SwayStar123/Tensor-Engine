"""`tests.result_cache`: entries keyed on the arguments, sources and settings, read as fresh copies, computed once
across processes, and never read or written while anything patches what the computation runs. (This module must not
name the standard library's patching module: `result_cache.patches` would mark every test here as patching.)"""
import os
import pickle
import random
import subprocess
import sys
import time
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, solve
from tensor_engine.claims.core import claims_computed
from tests import disk_cache, result_cache
from tests.child_process import REPO, child_env
from tests.result_cache import cached, derived
from tests.tp_kappa_helpers import mlp

CALLS = []          # the arguments `doubled` computed on
FACTOR = {"k": 2}


class Scale:
    def apply(self, x):
        return FACTOR["k"] * x


class Doubler(Scale):
    pass


def _scale(x):
    return Doubler().apply(x)


@cached
def doubled(x):
    CALLS.append(x)
    return {"value": _scale(x)}


@cached
def drawn():
    return torch.rand(2).tolist(), np.random.rand(2).tolist(), random.random()


@cached
def warned():
    warnings.warn("computed", UserWarning)
    return 1


@cached
def slow(log):
    with open(log, "a") as file:
        file.write("computed\n")
    time.sleep(1)
    return 42


@pytest.fixture
def root(tmp_path):
    """An empty cache root for the test, `CALLS` emptied."""
    CALLS.clear()
    outer, disk_cache.ROOT = disk_cache.ROOT, tmp_path
    yield tmp_path
    disk_cache.ROOT = outer


def _entries(root):
    return sorted((root / "result_cache").glob("*.pkl"))


def test_a_hit_is_a_fresh_copy_of_the_computed_value(root):
    first, second = doubled(3), doubled(x=3)
    assert CALLS == [3] and first == second == {"value": 6} and first is not second
    first["value"] = 0
    assert doubled(3) == {"value": 6} and CALLS == [3] and len(_entries(root)) == 1


def _assign(holder, name, value):
    original = getattr(holder, name)
    setattr(holder, name, value)
    return lambda: setattr(holder, name, original)


def _delete(holder, name, value):
    setattr(holder, name, value)
    return lambda: delattr(holder, name)


@pytest.mark.parametrize("patch", [
    lambda patcher: patcher.setitem(FACTOR, "k", 3),
    lambda patcher: _assign(sys.modules[__name__], "_scale", lambda x: 3 * x),
    lambda patcher: _assign(Scale, "apply", lambda self, x: 3 * x),
    lambda patcher: _delete(Doubler, "apply", lambda self, x: 3 * x)],
    ids=["MonkeyPatch item", "module function rebound", "method rebound", "subclass gains a method"])
def test_a_patched_repository_attribute_is_computed_not_read_or_written(root, patch):
    assert doubled(3) == {"value": 6}
    with pytest.MonkeyPatch.context() as patcher:
        undo = patch(patcher)
        try:
            assert doubled(3) == {"value": 9}
        finally:
            if undo:
                undo()
    assert doubled(3) == {"value": 6} and CALLS == [3, 3] and len(_entries(root)) == 1


def test_a_patched_engine_derives_afresh(root):
    graph, derivation = derived(mlp(), ADAM)
    seen = []
    undo = _assign(solve, "_settled", lambda d, unsettled: seen.append(d) or d)
    try:
        _, patched = derived(graph, ADAM)
    finally:
        undo()
    assert seen and patched.params == derivation.params and len(_entries(root)) == 1


def test_an_engine_context_variable_set_derives_afresh(root):
    graph, _ = derived(mlp(), ADAM)
    with claims_computed() as computed:
        derived(graph, ADAM)
    assert computed and len(_entries(root)) == 1


Item = namedtuple("Item", "fixturenames path")


def test_a_test_requesting_monkeypatch_or_naming_the_patching_module_runs_uncached(root, tmp_path):
    named = tmp_path / "test_named.py"
    named.write_text("from unittest import " + "mo" + "ck\n")      # spelled apart (module docstring)
    doubled(3)
    for item, patching in ((Item(("monkeypatch",), Path(__file__)), True), (Item((), named), True),
                           (Item((), Path(__file__)), False)):
        with result_cache.testing(item):
            assert result_cache.patching is patching
            doubled(3)
    assert CALLS == [3, 3, 3] and not result_cache.patching and len(_entries(root)) == 1


@pytest.mark.parametrize("argument", [lambda: 1, type("Local", (), {})()], ids=["lambda", "unimportable class"])
def test_an_argument_without_a_canonical_pickle_is_refused(root, argument):
    with pytest.raises(TypeError, match="no canonical pickle"):
        doubled(argument)
    assert not CALLS and not _entries(root)


def test_a_set_pickles_canonically_under_any_hash_seed():
    script = ("import pickle, sys\nfrom tests.result_cache import canonical\n"
              "names = {f'name{i}' for i in range(32)}\n"
              "sys.stdout.write(canonical(names).hex() + ' ' + pickle.dumps(names).hex())")
    runs = [subprocess.run([sys.executable, "-c", script], cwd=REPO, check=True, capture_output=True, text=True,
                           env=child_env(PYTHONHASHSEED=seed)).stdout.split() for seed in ("1", "2")]
    assert runs[0][0] == runs[1][0] and runs[0][1] != runs[1][1]
    assert pickle.loads(bytes.fromhex(runs[0][0])) == {f"name{i}" for i in range(32)}


def test_the_key_covers_every_loaded_repository_module_the_source_key_and_the_torch_threads(root):
    disk_cache.check_keyed(None, result_cache._keyed())
    doubled(3)
    threads, key = torch.get_num_threads(), os.environ.get("RESULT_CACHE_SOURCE_KEY")
    try:
        torch.set_num_threads(threads + 1)
        doubled(3)
        torch.set_num_threads(threads)
        os.environ["RESULT_CACHE_SOURCE_KEY"] = "another source"
        result_cache.source_key.cache_clear()
        doubled(3)
    finally:
        torch.set_num_threads(threads)
        os.environ.pop("RESULT_CACHE_SOURCE_KEY")
        if key is not None:
            os.environ["RESULT_CACHE_SOURCE_KEY"] = key
        result_cache.source_key.cache_clear()
    assert CALLS == [3, 3, 3] and len(_entries(root)) == 3


def test_global_generators_are_seeded_inside_and_left_as_they_were(root):
    def states():
        return torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()
    found = []
    for seed in (1, 2):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        before = states()
        found.append(drawn())
        after = states()
        assert torch.equal(before[0], after[0]) and (before[1] == after[1]).all() and before[2] == after[2]
    with result_cache.testing(Item(("monkeypatch",), Path(__file__))):
        found.append(drawn())
    assert found[0] == found[1] == found[2] and len(_entries(root)) == 1


def test_warnings_are_replayed_on_every_call(root):
    for _ in range(2):
        with pytest.warns(UserWarning, match="computed"):
            assert warned() == 1
    assert len(_entries(root)) == 1


def test_two_processes_compute_one_key_once(root):
    script = ("import pathlib, sys\nfrom tests import disk_cache, result_cache\n"
              "from tests.test_result_cache import slow\n"
              "disk_cache.ROOT = pathlib.Path(sys.argv[1])\nresult_cache.snapshot()\nprint(slow(sys.argv[2]))")
    log = root / "log"
    children = [subprocess.Popen([sys.executable, "-c", script, str(root), str(log)], cwd=REPO, env=child_env(),
                                 stdout=subprocess.PIPE, text=True) for _ in range(2)]
    assert [child.communicate()[0] for child in children] == ["42\n", "42\n"]
    assert log.read_text() == "computed\n" and len(_entries(root)) == 1


class _Stepped(torch.optim.SGD):
    def step(self, closure=None):
        return super().step(closure)


def test_torch_wrapping_an_optimizer_step_on_its_first_instance_is_no_patch():
    result_cache.snapshot()
    _Stepped([torch.zeros(1, requires_grad=True)], lr=1.0)
    assert getattr(_Stepped.step, "hooked", False) and result_cache.intact()
