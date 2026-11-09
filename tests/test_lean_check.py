"""`tools/lean_check.py` on a tiny throwaway Lake project (two modules, no Mathlib), run with the real Lean."""
import subprocess

import pytest

from tests.lean_runner import requires_lean
from tools import lean_check

pytestmark = requires_lean
GOOD_B = "import A\n\ntheorem t : a = 1 := rfl\n\ntheorem u : a + 1 = 2 := rfl\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    (tmp_path / "lean-toolchain").write_text("leanprover/lean4:v4.34.1\n")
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


def test_rebuilt_dependency_makes_snapshot_stale(project, capsys):
    check(project, capsys)
    (project / "A.lean").write_text("def a : Nat := 1\n\ndef b : Nat := 2\n")
    subprocess.run(["lake", "build", "A"], cwd=project, check=True)
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_save_rolls_forward(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B + "\ntheorem v : a = 1 := t\n")
    assert check(project, capsys, "--save") == (0, "lean_check: saved (rolled forward)\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")
