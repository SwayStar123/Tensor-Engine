"""`tests/verdicts.py`: a killed run resumes from its verdicts without rerunning a finished unit, refuses a file of
another tree or core, records each unit's own reads, and carries to another tree only the verdicts of passed units that
read nothing the trees differ in."""
import json
import os
import subprocess
import sys

import pytest

from tests import verdicts as module
from tests.schedule import ROOT
from tests.verdicts import CHILD, Record

CONFTEST = """
from tests import conftest as suite, verdicts
from tests.conftest import pytest_runtest_protocol, pytest_runtest_teardown


def pytest_addoption(parser):
    verdicts.addoption(parser)


def pytest_configure(config):
    config.stash[suite.FREEZING] = False
    verdicts.configure(config)


def pytest_collection_modifyitems(config, items):
    verdicts.deselect(config, items)
"""
# each test notes its run; test_c's first run kills the session (the box stopping)
TEST = """
import os


def test_{name}():
    with open(os.environ["RUNS"], "a") as log:
        log.write("{name}\\n")
    if "{name}" == "c" and not os.path.exists(os.environ["RUNS"] + ".killed"):
        open(os.environ["RUNS"] + ".killed", "w").close()
        os._exit(9)
"""
READS = """
import os

from tests.child_process import cores


def test_a():
    cores()
    open(os.environ["README"]).read()
    os.listdir(os.path.join(os.path.dirname(os.environ["README"]), "docs"))
"""


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True,
                   capture_output=True)


def suite(tmp_path, files):
    root = tmp_path / "suite"
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\n")
    (root / "conftest.py").write_text(CONFTEST)
    for name, text in files.items():
        (root / name).write_text(text)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "suite")
    return root


def pytest_run(root, tmp_path, *options):
    env = os.environ | {"PYTHONPATH": str(ROOT), "RUNS": str(tmp_path / "runs.log"),
                        "README": str(ROOT / "README.md")}
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *options], cwd=root,
                          env=env, capture_output=True, text=True, timeout=600)


@pytest.mark.parametrize("fault", [None, "tree", "core"])
def test_a_killed_run_resumes_from_its_verdicts_and_refuses_another_tree_or_core(tmp_path, fault):
    root = suite(tmp_path, {f"test_{name}.py": TEST.replace("{name}", name) for name in "abcd"})
    verdicts = tmp_path / "verdicts.jsonl"
    killed = pytest_run(root, tmp_path, f"--verdicts={verdicts}")
    assert killed.returncode == 9, killed.stdout + killed.stderr
    assert sorted(Record(verdicts).verdicts) == ["test_a.py", "test_b.py"]
    with open(verdicts, "a") as torn:
        torn.write('{"unit": "test_c.py", "fail')      # a write cut short by the kill
    if fault == "tree":
        (root / "test_a.py").write_text(TEST.replace("{name}", "e"))
        git(root, "commit", "-q", "-am", "edit")
    elif fault == "core":
        lines = verdicts.read_text().splitlines(keepends=True)
        lines[0] = json.dumps({**json.loads(lines[0]), "core": "0" * 64}) + "\n"
        verdicts.write_text("".join(lines))
    (tmp_path / "runs.log").unlink()
    resumed = pytest_run(root, tmp_path, f"--verdicts={verdicts}", f"--resume-from={verdicts}")
    if fault:
        assert resumed.returncode == pytest.ExitCode.USAGE_ERROR and f"{fault} differ" in resumed.stderr
        return
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert (tmp_path / "runs.log").read_text().split() == ["c", "d"]
    record = Record(verdicts)
    assert not record.missing and sorted(record.verdicts) == ["test_a.py", "test_b.py", "test_c.py", "test_d.py"]


def test_a_unit_records_the_files_it_executes_and_opens_and_not_an_earlier_units(tmp_path):
    """test_a's unit calls `tests/child_process.py`, reads README.md and lists docs/; test_b's, run after it in the same
    process, does none of it (a watch not reset per unit would charge them to it); the first unit also gets what the
    collection read (test_b's module imports `tools/regen.py`)."""
    root = suite(tmp_path, {"test_a.py": READS, "test_b.py": "import tools.regen\n\n\ndef test_b():\n    pass\n"})
    verdicts = tmp_path / "verdicts.jsonl"
    done = pytest_run(root, tmp_path, f"--verdicts={verdicts}", "--record-reads")
    assert done.returncode == 0, done.stdout + done.stderr
    reads = {unit: set(line["reads"]) for unit, line in Record(verdicts).verdicts.items()}
    assert {"README.md", "tests/child_process.py", "docs/", "tools/regen.py"} <= reads["test_a.py"]
    assert "/" not in reads["test_a.py"]       # collection's listing of the root
    assert not {"README.md", "tests/child_process.py", "docs/", "tools/regen.py"} & reads["test_b.py"]


@pytest.mark.parametrize("core", ["same", "rebuilt"])
def test_only_passed_units_reading_nothing_changed_carry_to_another_tree(tmp_path, monkeypatch, core):
    """a.txt changes and tests/test_gone.py goes. Rerun: the unit reading a.txt, one listing the root, a failed one, one
    starting a process, one without recorded reads, one run after the a.txt reader on its worker (it may have used
    what the reader cached) and the gone module's reader; carried: the one reading only b.txt and one run after the
    gone module's reader (an importer of a gone module fails to collect), unless the core changed."""
    root = suite(tmp_path, {f"test_{name}.py": "" for name in "abcdefghx"} | {"a.txt": "a", "b.txt": "b"})
    (root / "tests").mkdir()
    (root / "tests/test_gone.py").write_text("")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "gone")
    header = {"tree": module.tree(root), "core": "same", "selection": ["."], "partial": [], "workers": 2, "cores": 4}
    reads = {"a": ("gw0", ["a.txt"]), "b": ("gw1", ["b.txt"]), "c": ("gw2", ["b.txt"]),
             "d": ("gw3", ["b.txt", CHILD]), "e": ("gw4", None), "f": ("gw0", ["b.txt"]), "g": ("gw5", ["/"]),
             "x": ("gw6", ["tests/test_gone.py"]), "h": ("gw6", ["b.txt"])}
    units = [{"unit": f"test_{name}.py", "worker": worker, "items": 1, "seconds": 1.0, "passed": [],
              "failed": [f"test_{name}.py::test"] if name == "c" else [], "settled": True, "memory": None,
              "start_gib": None, "reads": read, "at": 1.0} for name, (worker, read) in reads.items()]
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    old.write_text("".join(json.dumps(line) + "\n" for line in [header, {"segment": 0.0}, *units]))
    (root / "a.txt").write_text("changed")
    (root / "tests/test_gone.py").unlink()
    git(root, "commit", "-q", "-am", "change a, remove test_gone")
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "core_digest", lambda: core)
    rerun = module.carry(old, new)
    record = Record(new)
    carried = ["test_b.py", "test_h.py"] if core == "same" else []
    assert sorted(record.verdicts) == carried and rerun == sorted({f"test_{name}.py" for name in reads} - {*carried})
    assert record.header == {**header, "tree": module.tree(root), "core": core} and record.carried == header["tree"]
