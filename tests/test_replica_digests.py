"""`tools/replica_digests.py`: a split release tier passes only on one measurement of every replica recorded by each of
its machines; the replica tests record the digest they read, per model."""
from types import SimpleNamespace

import pytest

from tests import test_conformance_coverage_replica as replica
from tests.coverage_replica import DIGEST
from tools import replica_digests
from tools.replica_digests import main


def _junit(tmp_path, name, *values):
    """A JUnit file recording ``values``: a digest of model "m", or (model, digest)."""
    pairs = [value if isinstance(value, tuple) else ("m", value) for value in values]
    properties = "".join(f'<property name="{DIGEST} {model}"{"" if value is None else f" value={value!r}"}/>'
                         for model, value in pairs)
    path = tmp_path / f"{name}.xml"
    path.write_text(f'<testsuites><testsuite><testcase name="t"><properties>{properties}</properties></testcase>'
                    '</testsuite></testsuites>')
    return str(path)


@pytest.mark.parametrize("machines,expected,code", [
    ([("a", ("k", "b")), ("a", ("k", "b"))], 2, 0),     # both models, each measured alike on every VM reading it
    ([("a", ("k", "b")), ("a",)], 2, 0),                # a VM's shard held no reader of k
    ([("a",), ("b", ("k", "c"))], 2, 1),                # m measured differently
    ([("a", "b", ("k", "c"))], 1, 1),                   # one VM's tests read two measurements of m
    ([("a", ("k", "b"))], 2, 1),                        # a VM's JUnit left out
    ([(None, ("k", "b"))], 1, 1),                       # no value recorded
    ([("a",), ("a",)], 2, 1),                           # k read nowhere
    ([("a", ("k", "b")), ()], 2, 1),                    # a VM that ran a reader recorded no digest
], ids=["alike", "shard_without_k", "differ", "within", "omitted", "valueless", "model_unread", "empty_vm"])
def test_one_measurement_per_model_on_every_machine(tmp_path, monkeypatch, machines, expected, code):
    monkeypatch.setattr(replica_digests, "MODELS", ("m", "k"))
    files = [_junit(tmp_path, f"vm{i}", *values) for i, values in enumerate(machines)]
    assert main(["--machines", str(expected), *files]) == code


def test_a_junit_passed_twice_counts_once(tmp_path):
    vm = _junit(tmp_path, "vm", "a")
    assert main(["--machines", "2", vm, vm]) == 1


def test_a_replica_test_records_the_digest_it_read(monkeypatch):
    recorded = []
    monkeypatch.setattr(replica, "measured", lambda model: (SimpleNamespace(past={}), f"d {model}"))
    monkeypatch.setattr(replica, "derived", lambda model: (None, "derivation", {"p": "rule"}))
    monkeypatch.setattr(replica, "declared", lambda model: "declared")
    monkeypatch.setattr(replica, "coverage", lambda d, rules, result, axes: {name: {} for name in rules})
    replica.test_a_parameter_fails_along_width_only_its_listed_cells("m", 0, None, lambda *a: recorded.append(a))
    assert recorded == [(f"{DIGEST} m", "d m")]


@pytest.mark.parametrize("declared, widest", [(None, 16.0), ("16", 16.0), ("63", 16.0), ("64", None), ("256", None)])
def test_the_runners_declared_memory_caps_the_second_sweep(monkeypatch, declared, widest):
    """The train VM (16 GB, the default) builds ratios to 16, where both replicas peaked at 12.7 GB; 64 GB any."""
    from tests import coverage_replica
    monkeypatch.setattr(coverage_replica, "memory_gb", lambda: 1000.0)
    if declared is None:
        monkeypatch.delenv(coverage_replica.MEMORY_GB, raising=False)
    else:
        monkeypatch.setenv(coverage_replica.MEMORY_GB, declared)
    assert coverage_replica.past_widest() == widest


def test_a_runner_below_every_size_or_its_sweeps_need_is_refused(monkeypatch):
    from tests import coverage_replica
    monkeypatch.setattr(coverage_replica, "memory_gb", lambda: 17.2)      # a 16 GiB container on a larger host
    for declared, why in (("8", "below every runner"), ("64", "needs 50 GB, this process may use 17.2")):
        monkeypatch.setenv(coverage_replica.MEMORY_GB, declared)
        with pytest.raises(ValueError, match=why):
            coverage_replica.past_widest()


@pytest.mark.parametrize("membership, files", [
    ("0::/box/job\n", {"box/memory.max": 16 * 2 ** 30, "box/job/memory.max": "max"}),                 # v2, a parent's
    ("0::/box\n", {"unified/box/memory.max": 16 * 2 ** 30}),                                          # hybrid v2
    ("4:memory:/box/job\n1:cpu:/\n", {"memory/box/job/memory.limit_in_bytes": 16 * 2 ** 30,
                                         "memory/memory.limit_in_bytes": 2 ** 63 - 4096})])           # v1
def test_the_usable_memory_is_the_tightest_cgroup_limit_not_the_host(monkeypatch, tmp_path, membership, files):
    """On a 128 GiB host a 16 GiB cgroup limit on the process's path, or an ancestor's, is what it may use."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)  # 128 GiB
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text(membership)
    for path, limit in files.items():
        (tmp_path / "sys/fs/cgroup" / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "sys/fs/cgroup" / path).write_text(f"{limit}\n")
    assert coverage_replica.memory_gb(tmp_path) == pytest.approx(16 * 2 ** 30 / 1e9)
    (tmp_path / "proc/self/cgroup").unlink()
    assert coverage_replica.memory_gb(tmp_path) == pytest.approx(128 * 2 ** 30 / 1e9)
