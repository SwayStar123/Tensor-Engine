"""`tools/lean_check.py` on a tiny throwaway Lake project (two modules, no Mathlib), run with the real Lean."""
import shutil
import subprocess

import pytest

from tests.lean_runner import FORMAL, requires_lean
from tools import lean_check

pytestmark = requires_lean
GOOD_B = "import A\n\ntheorem t : a = 1 := rfl\n\ntheorem u : a + 1 = 2 := rfl\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copy(FORMAL / "lean-toolchain", tmp_path / "lean-toolchain")
    (tmp_path / "lakefile.toml").write_text('name = "Toy"\n[[lean_lib]]\nname = "A"\n[[lean_lib]]\nname = "B"\n')
    (tmp_path / "A.lean").write_text("def a : Nat := 1\n")
    (tmp_path / "B.lean").write_text(GOOD_B)
    subprocess.run(["lake", "build", "A"], cwd=tmp_path, check=True)
    monkeypatch.setattr(lean_check, "FORMAL", tmp_path)
    monkeypatch.setattr(lean_check, "INCR", tmp_path / ".lake" / "incr")
    return tmp_path


def check(project, capsys, *flags):
    code = lean_check.main([str(project / "B.lean"), *flags])
    return code, capsys.readouterr().out


def test_first_run_saves_then_loads(project, capsys):
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_edit_is_rechecked_through_the_load_path(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B.replace("a + 1 = 2", "a + 1 = 3"))
    code, out = check(project, capsys)
    assert (code, out) == (1, "lean_check: loaded\n")
    (project / "B.lean").write_text(GOOD_B)
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def rebuild_a(project, text):
    (project / "A.lean").write_text(text)
    subprocess.run(["lake", "build", "A"], cwd=project, check=True)


def raw_load(project):
    snap = project / ".lake" / "incr" / "B.snap"
    return subprocess.run(["lake", "env", "lean", f"--incr-load={snap}", "B.lean"], cwd=project).returncode


def test_rebuilt_dependency_makes_snapshot_stale(project, capsys):
    check(project, capsys)
    rebuild_a(project, "def a : Nat := 2\n")
    assert raw_load(project) == 0      # Lean alone maps the new olean and answers wrongly
    assert check(project, capsys) == (1, "lean_check: stale-resaved\n")
    rebuild_a(project, "def a : Nat := 1\n")
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_deleted_dependency_makes_snapshot_stale(project, capsys):
    check(project, capsys)
    (project / ".lake" / "build" / "lib" / "lean" / "A.olean").unlink()
    subprocess.run(["lake", "build", "A"], cwd=project, check=True)
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


def test_missing_fingerprint_saves(project, capsys):
    check(project, capsys)
    (project / ".lake" / "incr" / "B.snap.fingerprint").unlink()
    assert check(project, capsys) == (0, "lean_check: saved\n")


def test_failed_save_keeps_old_snapshot(project, capsys):
    check(project, capsys)
    incr = project / ".lake" / "incr"
    before = {p.name: p.read_bytes() for p in incr.iterdir()}
    (project / "B.lean").write_text("import Nope\n")
    rebuild_a(project, "def a : Nat := 1\n\ndef b : Nat := 2\n")
    assert check(project, capsys) == (1, "lean_check: stale-resaved\n")
    assert {p.name: p.read_bytes() for p in incr.iterdir()} == before


def test_outside_formal_is_rejected(project, tmp_path_factory):
    with pytest.raises(SystemExit):
        lean_check.main([str(tmp_path_factory.mktemp("elsewhere") / "C.lean")])


@pytest.mark.parametrize("flags, present, expected", [
    ((), False, ["--incr-save"]),
    ((), True, ["--incr-load"]),
    (("--save",), True, ["--incr-save", "--incr-load"]),
])
def test_flags_passed_to_lean(project, monkeypatch, capsys, flags, present, expected):
    if present:
        check(project, capsys)
    seen = []
    monkeypatch.setattr(lean_check, "lean", lambda source, *f: seen.append([x.split("=")[0] for x in f]) or 0)
    monkeypatch.setattr(lean_check, "save", lambda source, snap, load: seen.append(["--incr-save"] + ["--incr-load"] * load) or 0)
    check(project, capsys, *flags)
    assert seen == [expected]


def test_save_rolls_forward(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B + "\ntheorem v : a = 1 := t\n")
    assert check(project, capsys, "--save") == (0, "lean_check: saved (rolled forward)\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")
