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


def _mount(root: str, point: str, fstype: str, options: str = "rw") -> str:
    """A `/proc/self/mountinfo` line of a cgroup mount of hierarchy path ``root`` at ``point``."""
    return f"40 23 0:32 {root} {point} rw,relatime - {fstype} {fstype} {options}\n"


V1 = _mount("/", "/sys/fs/cgroup/memory", "cgroup", "rw,memory")


def _cgroups(tmp_path, membership: str, mounts: str, files: dict):
    """A root under ``tmp_path`` with the process's cgroup ``membership``, ``mounts`` and limit ``files`` (paths under
    it, each a limit or the text of the file), on a 128 GiB host."""
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text(membership)
    (tmp_path / "proc/self/mountinfo").write_text(mounts)
    for path, limit in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(f"{limit}\n")
    return tmp_path


@pytest.mark.parametrize("membership, mounts, files", [
    ("0::/box/job\n", _mount("/", "/sys/fs/cgroup", "cgroup2"),                                      # v2, a parent's
     {"sys/fs/cgroup/box/memory.max": 16 * 2 ** 30, "sys/fs/cgroup/box/job/memory.max": "max"}),
    ("0::/box\n", _mount("/", "/sys/fs/cgroup/unified", "cgroup2"),                                  # hybrid v2
     {"sys/fs/cgroup/unified/box/memory.max": 16 * 2 ** 30}),
    ("0::/box/job\n", _mount("/box", "/sys/fs/cgroup", "cgroup2"),            # a subtree mount: /box at the mount point
     {"sys/fs/cgroup/job/memory.max": 16 * 2 ** 30, "sys/fs/cgroup/memory.max": 32 * 2 ** 30,
      "sys/fs/cgroup/box/job/memory.max": 64 * 2 ** 30}),                      # not /box/job: a decoy path
    ("4:memory:/box/job\n1:cpu:/\n", V1, {"sys/fs/cgroup/memory/box/job/memory.limit_in_bytes": 16 * 2 ** 30,  # v1
                                          "sys/fs/cgroup/memory/memory.limit_in_bytes": 2 ** 63 - 4096}),
    ("0::/box\n", "40 23 0:32 / /sys/fs/cgroup/my\\040cg rw,relatime shared:5 master:1 - cgroup2 none rw\n",
     {"sys/fs/cgroup/my cg/box/memory.max": 16 * 2 ** 30})],          # optional fields, an escaped space
    ids=["v2", "hybrid", "subtree", "v1", "escaped"])
def test_the_usable_memory_is_the_tightest_cgroup_limit_not_the_host(monkeypatch, tmp_path, membership, mounts, files):
    """On a 128 GiB host a 16 GiB cgroup limit on the process's path, or an ancestor's, is what it may use, found
    under the mount that shows its group (a subtree mount's point is its root's group, not the hierarchy's root)."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)  # 128 GiB
    root = _cgroups(tmp_path, membership, mounts, files)
    assert coverage_replica.memory_gb(root) == pytest.approx(16 * 2 ** 30 / 1e9)
    (root / "proc/self/cgroup").unlink()
    assert coverage_replica.memory_gb(root) == pytest.approx(128 * 2 ** 30 / 1e9)


VIEWS = (_mount("/box/job", "/sys/fs/cgroup/job", "cgroup2"), _mount("/", "/sys/fs/cgroup/full", "cgroup2"))


@pytest.mark.parametrize("mounts", [VIEWS, VIEWS[::-1]], ids=["subtree first", "full first"])
def test_every_mount_showing_the_group_is_read_whatever_their_order(monkeypatch, tmp_path, mounts):
    """A subtree mount showing only the group (unlimited there) and a full one showing its parent's 16 GiB limit: the
    usable memory is the least over both views, in either mount order."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)
    root = _cgroups(tmp_path, "0::/box/job\n", "".join(mounts),
                    {"sys/fs/cgroup/job/memory.max": "max", "sys/fs/cgroup/full/box/job/memory.max": "max",
                     "sys/fs/cgroup/full/box/memory.max": 16 * 2 ** 30})
    assert coverage_replica.memory_gb(root) == pytest.approx(16 * 2 ** 30 / 1e9)


@pytest.mark.parametrize("membership, mounts, files", [
    ("4:memory:/box\n0::/box\n", V1 + _mount("/", "/sys/fs/cgroup/unified", "cgroup2"),              # memory on v1
     {"sys/fs/cgroup/memory/box/memory.limit_in_bytes": 16 * 2 ** 30,
      "sys/fs/cgroup/unified/box/cgroup.controllers": "pids"}),
    ("2:cpu:/box\n0::/box\n", _mount("/", "/sys/fs/cgroup/cpu", "cgroup", "rw,cpu")                  # memory on v2
     + _mount("/", "/sys/fs/cgroup/unified", "cgroup2"),
     {"sys/fs/cgroup/cpu/box/cpu.shares": 1024, "sys/fs/cgroup/unified/box/memory.max": 16 * 2 ** 30,
      "sys/fs/cgroup/unified/box/cgroup.controllers": "io memory"}),
    ("4:memory:/box\n0::/box\n", V1, {"sys/fs/cgroup/memory/box/memory.limit_in_bytes": 16 * 2 ** 30})],  # no cgroup2
    ids=["memory on v1", "memory on v2", "memory on v1, v2 unmounted"])
def test_a_hybrid_host_reads_memory_from_the_hierarchy_that_holds_it(monkeypatch, tmp_path, membership, mounts, files):
    """On a hybrid host the memory controller is in one hierarchy: v1 (v2's group lists no memory, or no cgroup2 is
    mounted at all, as in Docker on a v1 host) or v2 (another controller on v1); its limit is read either way."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)
    root = _cgroups(tmp_path, membership, mounts, files)
    assert coverage_replica.memory_gb(root) == pytest.approx(16 * 2 ** 30 / 1e9)


@pytest.mark.parametrize("membership, mounts, files, why", [
    ("4:memory:/box\n", V1, {"sys/fs/cgroup/memory/box/tasks": ""}, "no memory.limit_in_bytes is readable"),
    ("0::/box\n", _mount("/", "/sys/fs/cgroup", "cgroup2"), {"sys/fs/cgroup/box/cgroup.controllers": "cpu memory"},
     "no memory.max is readable"),
    ("4:memory:/box\n", _mount("/other", "/sys/fs/cgroup/memory", "cgroup", "rw,memory"), {},
     "is on no mount"),
    ("4:memory:/box\n", "", {}, "is on no mount")], ids=["v1 no limit", "v2 no limit", "other subtree", "unmounted"])
def test_a_memory_cgroup_whose_limit_is_not_read_is_refused(monkeypatch, tmp_path, membership, mounts, files, why):
    """Failing closed: a memory-carrying cgroup on no mount that shows it, or with no limit file readable on its
    path, refuses the measurement rather than reading the host's memory."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)
    with pytest.raises(ValueError, match=why):
        coverage_replica.memory_gb(_cgroups(tmp_path, membership, mounts, files))


def test_a_v2_group_without_the_memory_controller_reads_no_limit(monkeypatch, tmp_path):
    """A hybrid's v2 group with memory left to v1 (its controllers list no memory) has no memory.max to read."""
    import os
    from tests import coverage_replica
    monkeypatch.setattr(os, "sysconf", {"SC_PAGE_SIZE": 2 ** 12, "SC_PHYS_PAGES": 2 ** 25}.__getitem__)
    root = _cgroups(tmp_path, "0::/box\n", _mount("/", "/sys/fs/cgroup/unified", "cgroup2"),
                    {"sys/fs/cgroup/unified/box/cgroup.controllers": "hugetlb"})
    assert coverage_replica.memory_gb(root) == pytest.approx(128 * 2 ** 30 / 1e9)
