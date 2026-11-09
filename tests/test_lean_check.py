"""`tools/lean_check.py` on a tiny throwaway Lake project (two modules, no Mathlib), run with the real Lean."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.lean_runner import FORMAL, requires_lean
from tools import lean_check

pytestmark = requires_lean
MANIFEST = {"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "name": "Toy", "lakeDir": ".lake"}
GOOD_B = "import A\n\ntheorem t : a = 1 := rfl\n\ntheorem u : a + 1 = 2 := rfl\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    shutil.copy(FORMAL / "lean-toolchain", tmp_path / "lean-toolchain")
    (tmp_path / "lakefile.toml").write_text('name = "Toy"\n[[lean_lib]]\nname = "A"\n[[lean_lib]]\nname = "B"\n')
    (tmp_path / "lake-manifest.json").write_text(json.dumps(MANIFEST))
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


def incr_state(project):
    return {p.name: p.read_bytes() for p in (project / ".lake" / "incr").iterdir()}


def test_deleted_dependency_makes_snapshot_stale(project, capsys):
    check(project, capsys)
    before = incr_state(project)
    (project / ".lake" / "build" / "lib" / "lean" / "A.olean").unlink()
    code, out = check(project, capsys)
    assert code == 1
    assert out.startswith("lean_check: stale-resaved\n")
    assert incr_state(project) == before


def edit_toolchain_file(project, monkeypatch):
    with (project / "lean-toolchain").open("a") as file:
        file.write("\n")


def set_elan_toolchain(project, monkeypatch):
    monkeypatch.setenv("ELAN_TOOLCHAIN", (project / "lean-toolchain").read_text().strip())


def set_lake_variable(project, monkeypatch):
    monkeypatch.setenv("LAKE_SOMETHING", "1")


def edit_lakefile(project, monkeypatch):
    with (project / "lakefile.toml").open("a") as file:
        file.write("# changed\n")


def reformat_manifest(project, monkeypatch):
    (project / "lake-manifest.json").write_text(json.dumps(MANIFEST, indent=2))


def other_lake_version(project, monkeypatch):
    """A `lake` earlier on PATH that forwards to the real one but reports another version."""
    bin_dir = project / "fake-bin"
    bin_dir.mkdir()
    script = bin_dir / "lake"
    script.write_text(f'#!/bin/sh\n[ "$1" = --version ] && echo "fake lake"\nexec {shutil.which("lake")} "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize("change", [edit_toolchain_file, set_elan_toolchain, set_lake_variable, edit_lakefile,
                                    reformat_manifest, other_lake_version])
def test_changed_config_makes_snapshot_stale(project, capsys, monkeypatch, change):
    check(project, capsys)
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    change(project, monkeypatch)
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_another_lake_binary_identity_makes_snapshot_stale(project, capsys, monkeypatch):
    check(project, capsys)
    real = lean_check.config_identity()
    monkeypatch.setattr(lean_check, "config_identity", lambda: [*real[:3], [*real[3][:2], real[3][2] + 1]])
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_missing_fingerprint_saves(project, capsys):
    check(project, capsys)
    (project / ".lake" / "incr" / "B.snap.fingerprint").unlink()
    assert check(project, capsys) == (0, "lean_check: saved\n")


def test_failed_save_keeps_old_snapshot(project, capsys):
    check(project, capsys)
    before = incr_state(project)
    (project / "B.lean").write_text("import Nope\n")
    rebuild_a(project, "def a : Nat := 1\n\ndef b : Nat := 2\n")
    assert check(project, capsys) == (1, "lean_check: stale-resaved\nlean_check: lean left no snapshot, old one kept\n")
    assert incr_state(project) == before


def test_import_edit_is_handled_through_the_load_path(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B.replace("import A", "import A\nimport Init"))
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    (project / "B.lean").write_text(GOOD_B.replace("import A", "import Nope"))
    assert check(project, capsys)[0] == 1


def test_outside_formal_is_rejected(project, tmp_path_factory):
    with pytest.raises(SystemExit) as exit_:
        lean_check.main([str(tmp_path_factory.mktemp("elsewhere") / "C.lean")])
    assert exit_.value.code == 2


def fake_lean(monkeypatch, code, files):
    """Replace `lean` by a recorder that exits `code` after writing the `files` suffixes of the --incr-save target."""
    seen = []

    def fake(source, *flags):
        seen.append([flag.split("=")[0] for flag in flags])
        target = next(flag.split("=")[1] for flag in flags if flag.startswith("--incr-save"))
        for suffix in files:
            Path(target + suffix).write_text("[]" if suffix else "new")
        return code

    monkeypatch.setattr(lean_check, "lean", fake)
    return seen


@pytest.mark.parametrize("flags, expected", [((), ["--incr-save"]), (("--save",), ["--incr-save", "--incr-load"])])
def test_save_flags(project, monkeypatch, capsys, flags, expected):
    check(project, capsys)
    if not flags:
        (project / ".lake" / "incr" / "B.snap.fingerprint").unlink()
    seen = fake_lean(monkeypatch, 0, ("", ".deps"))
    check(project, capsys, *flags)
    assert seen == [expected]


def test_load_flag(project, monkeypatch, capsys):
    check(project, capsys)
    seen = []
    monkeypatch.setattr(lean_check, "lean", lambda source, *flags: seen.append([f.split("=")[0] for f in flags]) or 0)
    check(project, capsys)
    assert seen == [["--incr-load"]]


@pytest.mark.parametrize("code, files", [(2, ("", ".deps")), (0, ("",)), (0, (".deps",))])
def test_unusable_run_keeps_old_snapshot(project, monkeypatch, capsys, code, files):
    check(project, capsys)
    before = incr_state(project)
    fake_lean(monkeypatch, code, files)
    assert check(project, capsys, "--save")[0] == (code or 1)
    assert incr_state(project) == before


def test_dependency_changed_during_run_is_not_fingerprinted(project, monkeypatch, capsys):
    monkeypatch.setattr(lean_check.time, "time_ns", lambda: 0)
    code, out = check(project, capsys)
    assert code == 0
    assert "snapshot not kept fresh" in out
    assert not (project / ".lake" / "incr" / "B.snap.fingerprint").exists()


def test_save_rolls_forward(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B + "\ntheorem v : a = 1 := t\n")
    snap = project / ".lake" / "incr" / "B.snap"
    before = snap.read_bytes()
    assert check(project, capsys, "--save") == (0, "lean_check: saved (rolled forward)\n")
    assert snap.read_bytes() != before
    assert check(project, capsys) == (0, "lean_check: loaded\n")
