"""`tools/replica_digests.py`: a split release tier passes only on one measurement of every replica recorded by each of
its machines; the replica tests record the digest they read, per model."""
import pytest

from tests import test_conformance_coverage_replica as replica
from tests.coverage_replica import DIGEST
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
    ([("a",), ("a",), ("a",)], 3, 0),
    ([("a",), ("b",)], 2, 1),           # two VMs measured differently
    ([("a",), ()], 2, 1),               # a VM recorded none
    ([("a", "b")], 1, 1),               # one VM's tests read two measurements
    ([("a",), ("a",)], 3, 1),           # a VM's JUnit left out
    ([(None,), (None,)], 2, 1),         # no value recorded
    ([("a", ("k", "b")), ("a", ("k", "b"))], 2, 0),     # two models, each measured once alike
    ([("a", ("k", "b")), ("a", ("k", "c"))], 2, 1),     # the second model measured differently
    ([("a", ("k", "b")), ("a",)], 2, 1),                # a VM recorded one model only
], ids=["one", "differ", "missing", "within", "omitted", "valueless", "models", "model_differs", "model_missing"])
def test_one_measurement_on_every_machine(tmp_path, machines, expected, code):
    files = [_junit(tmp_path, f"vm{i}", *values) for i, values in enumerate(machines)]
    assert main(["--machines", str(expected), *files]) == code


def test_a_junit_passed_twice_counts_once(tmp_path):
    vm = _junit(tmp_path, "vm", "a")
    assert main(["--machines", "2", vm, vm]) == 1


def test_a_replica_test_records_the_digest_it_read(monkeypatch):
    recorded = []
    monkeypatch.setattr(replica, "conformance", lambda model: "result")
    monkeypatch.setattr(replica, "derived", lambda model: (None, "derivation", {"p": "rule"}))
    monkeypatch.setattr(replica, "declared", lambda model: "declared")
    monkeypatch.setattr(replica, "coverage", lambda d, rules, result, axes: {name: {} for name in rules})
    monkeypatch.setattr(replica, "open_lrs", lambda model: ())
    monkeypatch.setattr(replica, "digest", lambda model: f"d {model}")
    replica.test_a_parameter_fails_along_width_only_its_listed_cells("m", 0, None, lambda *a: recorded.append(a))
    assert recorded == [(f"{DIGEST} m", "d m")]
