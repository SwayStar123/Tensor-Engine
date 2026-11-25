"""`tests.result_cache`: entries keyed on the arguments, sources and settings, computed on and read as copies, computed
once across processes, and never read or written while anything patches what the computation runs."""
import os
import pickle
import random
import subprocess
import sys
import time
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import mpmath
import numpy as np
import pytest
import torch

from tensor_engine import ADAM, exponents, solve
from tensor_engine.claims.core import claims_computed
from tests import disk_cache, result_cache
from tests.child_process import REPO, child_env
from tests.result_cache import cached, derived
from tests.tp_kappa_helpers import mlp

CALLS = deque()     # what the computations here ran on (no built-in container: `intact` reads none of it)
FACTOR = OrderedDict(k=2)
OFFSET = 0
LOG = []


@dataclass
class Knob:
    shift: int = 0


KNOB = Knob()


class Scale:
    def apply(self, x):
        return FACTOR["k"] * x + OFFSET + KNOB.shift


class Doubler(Scale):
    pass


def _scale(x):
    return Doubler().apply(x)


@cached
def doubled(x):
    CALLS.append(x)
    return {"value": _scale(x)}


@cached
def appended(items):
    items.append(len(items))
    return items


@cached
def drawn():
    return torch.rand(2).tolist(), np.random.rand(2).tolist(), random.random()


@cached
def warned(tag):
    CALLS.append("warned")
    warnings.warn("computed", UserWarning)
    return tag


@cached
def logged():
    LOG.append(len(LOG))
    return list(LOG)


@cached
def searched():
    exponents._spend(5)
    return 1


@cached
def head(path):
    return Path(path).read_text(encoding="utf-8")[:16]


@cached
def slow(log, barrier):
    with open(log, "a") as file:
        file.write("computed\n")
    while not os.path.exists(barrier):
        time.sleep(0.05)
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
    assert list(CALLS) == [3] and first == second == {"value": 6} and first is not second
    first["value"] = 0
    assert doubled(3) == {"value": 6} and list(CALLS) == [3] and len(_entries(root)) == 1


@pytest.mark.parametrize("cache", [True, False], ids=["cached", "uncached"])
def test_a_call_computes_on_and_returns_copies_cached_or_not(root, cache):
    disk_cache.ROOT = root if cache else None
    items = [0]
    first, second = appended(items), appended(items)
    assert items == [0] and first == second == [0, 1] and first is not second and first is not items
    assert len(_entries(root)) == cache


def _assign(holder, name, value):
    original = getattr(holder, name)
    setattr(holder, name, value)
    return lambda: setattr(holder, name, original)


def _delete(holder, name, value):
    setattr(holder, name, value)
    return lambda: delattr(holder, name)


def _edit(mapping, key, value):
    original = mapping[key]
    mapping[key] = value
    return lambda: mapping.__setitem__(key, original)


def _started(patcher):
    patcher.start()
    return patcher.stop


@pytest.mark.parametrize("patch", [
    lambda patcher: patcher.setitem(FACTOR, "k", 3),
    lambda patcher: _assign(sys.modules[__name__], "_scale", lambda x: 3 * x),
    lambda patcher: _assign(sys.modules[__name__], "OFFSET", 3),
    lambda patcher: _assign(sys.modules[__name__], "OFFSET", 0.0),
    lambda patcher: _assign(KNOB, "shift", 3),
    lambda patcher: _edit(FACTOR, "k", 3),
    lambda patcher: _assign(Scale, "apply", lambda self, x: 3 * x),
    lambda patcher: _delete(Doubler, "apply", lambda self, x: 3 * x),
    lambda patcher: _started(mock.patch.object(sys.modules[__name__], "_scale", lambda x: 3 * x)),
    lambda patcher: _started(mock.patch.dict(os.environ, {"RESULT_CACHE_PROBE": "1"})),
    lambda patcher: patcher.chdir(REPO / "tests"),
    lambda patcher: patcher.syspath_prepend(str(REPO / "tests")),
    lambda patcher: _edit(sys.path, 0, str(REPO / "tests"))],
    ids=["MonkeyPatch item", "module function rebound", "module constant rebound", "module constant made an equal float",
         "repository dataclass field set", "module dict edited",
         "method rebound", "subclass gains a method", "mock patch started", "mock dict patch started",
         "MonkeyPatch chdir", "MonkeyPatch sys.path", "sys.path edited"])
def test_a_patched_computation_is_computed_not_read_or_written(root, patch):
    """Any patch held while a call runs (a third-party target's too: it bypasses, at the cost of a computation)."""
    assert doubled(3) == {"value": 6}
    with pytest.MonkeyPatch.context() as patcher:
        undo = patch(patcher)
        try:
            doubled(3)
        finally:
            if undo:
                undo()
    assert doubled(3) == {"value": 6} and list(CALLS) == [3, 3] and len(_entries(root)) == 1


def test_a_patched_engine_derives_afresh(root):
    graph, derivation = derived(mlp(), ADAM)
    seen = []
    undo = _assign(solve, "_settled", lambda d, unsettled: seen.append(d) or d)
    try:
        _, patched = derived(graph, ADAM)
    finally:
        undo()
    assert seen and repr(patched.params) == repr(derivation.params) and len(_entries(root)) == 1


def test_an_engine_context_variable_set_derives_afresh(root):
    graph, _ = derived(mlp(), ADAM)
    with claims_computed() as computed:
        derived(graph, ADAM)
    assert computed and len(_entries(root)) == 1


def test_a_module_first_seen_while_patched_is_baselined_only_once_nothing_is():
    name = __name__
    held = result_cache._baselines.pop(name)
    try:
        with mock.patch.dict(os.environ, {"RESULT_CACHE_PROBE": "1"}):
            result_cache.snapshot()
            assert name not in result_cache._baselines
        assert not result_cache.intact()
        result_cache.snapshot()
        assert result_cache.intact()
    finally:
        result_cache._baselines[name] = held


def test_growth_is_absorbed_at_a_snapshot_but_not_within_a_test(root):
    doubled(3)
    FACTOR["grown"] = 1
    try:
        doubled(3)
        result_cache.snapshot()
        doubled(3)
    finally:
        del FACTOR["grown"]
        result_cache.snapshot(rebase=True)
    assert list(CALLS) == [3, 3] and len(_entries(root)) == 1


@pytest.mark.parametrize("argument", [lambda: 1, type("Local", (), {})()], ids=["lambda", "unimportable class"])
@pytest.mark.parametrize("cache", [True, False], ids=["cached", "uncached"])
def test_an_argument_without_a_canonical_pickle_is_refused(root, argument, cache):
    disk_cache.ROOT = root if cache else None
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


def test_every_loaded_repository_module_is_keyed():
    disk_cache.check_keyed(None, result_cache._keyed())


SETTINGS = {
    "torch threads": (torch.get_num_threads, torch.set_num_threads, lambda threads: threads + 1),
    "default dtype": (torch.get_default_dtype, torch.set_default_dtype, lambda _: torch.float64),
    "determinism": (torch.are_deterministic_algorithms_enabled, torch.use_deterministic_algorithms, lambda on: not on),
    "grad mode": (torch.is_grad_enabled, torch.set_grad_enabled, lambda on: not on),
    "matmul precision": (torch.get_float32_matmul_precision, torch.set_float32_matmul_precision,
                         lambda _: "medium"),
    "numpy errors": (np.geterr, lambda errors: np.seterr(**errors), lambda _: {"all": "raise"}),
    "mpmath precision": (lambda: mpmath.mp.prec, lambda prec: setattr(mpmath.mp, "prec", prec), lambda prec: prec + 1),
    "source key": (lambda: os.environ.get("RESULT_CACHE_SOURCE_KEY"), lambda key: _source_key(key),
                   lambda _: "another source")}


def _source_key(key):
    os.environ.pop("RESULT_CACHE_SOURCE_KEY", None)
    if key is not None:
        os.environ["RESULT_CACHE_SOURCE_KEY"] = key
    disk_cache.source_key.cache_clear()


@pytest.mark.parametrize("setting", SETTINGS)
def test_the_key_varies_with_each_setting_and_the_source_key(root, setting):
    read, write, other = SETTINGS[setting]
    doubled(3)
    held = read()
    try:
        write(other(held))
        doubled(3)
    finally:
        write(held)
    doubled(3)
    assert list(CALLS) == [3, 3] and len(_entries(root)) == 2


def test_a_computation_reading_a_repository_file_outside_the_key_is_an_error(root):
    assert head(str(REPO / "tests" / "conftest.py")) and len(_entries(root)) == 1
    with pytest.raises(RuntimeError, match="does not cover"):
        head(str(REPO / "pyproject.toml"))
    assert len(_entries(root)) == 1


def test_a_call_drawing_from_the_global_generators_computes_from_the_callers_state_each_time(root):
    def run(read, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        return read(), torch.random.get_rng_state(), np.random.get_state()[1].copy(), random.getstate()
    for seed in (1, 2, 1):
        found, plain = run(drawn, seed), run(drawn.__wrapped__, seed)
        assert found[0] == plain[0] and torch.equal(found[1], plain[1]) and (found[2] == plain[2]).all()
        assert found[3] == plain[3]
    assert run(drawn, 1)[0] != run(drawn, 2)[0] and len(_entries(root)) == 1


def test_a_call_that_warns_warns_under_the_callers_filters_each_time(root):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="computed"):
            warned(1)       # (the build's warning emitted again)
    for _ in range(2):
        with pytest.warns(UserWarning, match="computed"):
            assert warned(1) == 1
    with pytest.warns(UserWarning, match="computed"):
        assert warned(2) == 2       # (a build returning its own result)
    assert list(CALLS) == ["warned"] * 4 and len(_entries(root)) == 2


def test_a_call_that_changes_repository_state_computes_once_each_time(root):
    try:
        assert [logged(), logged()] == [[0], [0, 1]] and len(_entries(root)) == 1
    finally:
        LOG.clear()
        result_cache.snapshot(rebase=True)


def test_a_hit_charges_the_search_steps_the_computation_took(root):
    def taken(read):
        before = exponents._steps()
        read()
        return exponents._steps() - before
    assert taken(searched) == taken(searched) == 5 and len(_entries(root)) == 1


def test_two_processes_compute_one_key_once(root):
    """The second process waits on the entry's lock while the first holds its build at a barrier, then reads it."""
    script = ("import pathlib, sys\nfrom tests import disk_cache, result_cache\n"
              "from tests.test_result_cache import slow\n"
              "disk_cache.ROOT = pathlib.Path(sys.argv[1])\nresult_cache.snapshot()\nprint(slow(*sys.argv[2:]))")
    log, barrier = root / "log", root / "barrier"
    children = [subprocess.Popen([sys.executable, "-c", script, str(root), str(log), str(barrier)], cwd=REPO,
                                 env=child_env(), stdout=subprocess.PIPE, text=True) for _ in range(2)]
    deadline = time.monotonic() + 120
    while not log.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    time.sleep(2)       # time for the second process to reach the lock (and, unserialised, to compute too)
    assert log.read_text() == "computed\n" and all(child.poll() is None for child in children)
    barrier.touch()
    assert [child.communicate()[0] for child in children] == ["42\n", "42\n"]
    assert log.read_text() == "computed\n" and len(_entries(root)) == 1


class _Stepped(torch.optim.SGD):
    def step(self, closure=None):
        return super().step(closure)


def test_torch_wrapping_an_optimizer_step_on_its_first_instance_is_no_patch():
    result_cache.snapshot()
    _Stepped([torch.zeros(1, requires_grad=True)], lr=1.0)
    assert getattr(_Stepped.step, "hooked", False) and result_cache.intact()
