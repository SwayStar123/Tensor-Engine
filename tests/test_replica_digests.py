"""`tools/replica_digests.py`: a split release tier passes only on one replica measurement recorded by each of its
machines; the replica tests record the digest they read."""
import pytest

from tests import test_conformance_coverage_replica as replica
from tests.coverage_replica import DIGEST
from tools.replica_digests import main


def _junit(tmp_path, name, *values):
    properties = "".join(f'<property name="{DIGEST}"{"" if value is None else f" value={value!r}"}/>'
                         for value in values)
    path = tmp_path / f"{name}.xml"
    path.write_text(f'<testsuites><testsuite><testcase name="t"><properties>{properties}</properties></testcase>'
                    '</testsuite></testsuites>')
    return str(path)


@pytest.mark.parametrize("machines,expected,code", [
    ([("a",), ("a",), ("a",)], 3, 0),
    ([("a",), ("b",)], 2, 1),           # two VMs measured differently
    ([("a",), ()], 2, 1),               # a VM recorded none
    ([("a", "b")], 1, 1),               # one VM's tests read two measurements
    ([("a",), ("a",)], 3, 1),           # a VM's JUnit left out
    ([(None,), (None,)], 2, 1),         # no value recorded
], ids=["one", "differ", "missing", "within", "omitted", "valueless"])
def test_one_measurement_on_every_machine(tmp_path, machines, expected, code):
    files = [_junit(tmp_path, f"vm{i}", *values) for i, values in enumerate(machines)]
    assert main(["--machines", str(expected), *files]) == code


def test_a_junit_passed_twice_counts_once(tmp_path):
    vm = _junit(tmp_path, "vm", "a")
    assert main(["--machines", "2", vm, vm]) == 1


def test_a_replica_test_records_the_digest_it_read(monkeypatch):
    recorded = []
    monkeypatch.setattr(replica, "conformance", lambda: "result")
    monkeypatch.setattr(replica, "derived", lambda: (None, "derivation", {"p": "rule"}))
    monkeypatch.setattr(replica, "coverage", lambda d, rules, result, axes: {name: {} for name in rules})
    monkeypatch.setattr(replica, "digest", lambda: "d")
    replica.test_a_parameter_fails_along_width_only_its_listed_cells(0, None, lambda *a: recorded.append(a))
    assert recorded == [(DIGEST, "d")]
