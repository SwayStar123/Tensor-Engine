"""`tools/lean_check.py` on a tiny throwaway Lake project (two modules, no Mathlib), run with the real Lean."""
import json
import os
import re
import threading
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.lean_runner import FORMAL, requires_lean
from tools import lean_cache, lean_check, lean_identity

pytestmark = requires_lean
MANIFEST = {"version": "1.1.0", "packagesDir": ".lake/packages", "packages": [], "name": "Toy", "lakeDir": ".lake"}
RACE_MESSAGE = "lean_check: inputs changed during the check; result discarded\n"
GOOD_B = "import A\n\ntheorem t : a = 1 := rfl\n\ntheorem u : a + 1 = 2 := rfl\n"


@pytest.fixture(scope="session")
def toolchain_digests():
    """Digests of the immutable toolchain's files, shared by every test (each would re-hash ~1 GB otherwise), whether
    or not the stat memo is usable."""
    return {}


@pytest.fixture(params=[True, False], ids=["stat-memo", "no-stat-memo"])
def memo_mode(request, monkeypatch):
    """Both ways `lean_identity` digests files (Windows has no sound stat key); used by the tests that depend on it."""
    monkeypatch.setattr(lean_identity, "STAT_KEY_SOUND", request.param)
    return request.param


@pytest.fixture
def project(tmp_path, monkeypatch, toolchain_digests):
    real = lean_identity.file_digest
    toolchains = Path(os.environ.get("ELAN_HOME") or Path.home() / ".elan") / "toolchains"

    def digest(path, memo):
        if Path(path).is_relative_to(toolchains):
            if str(path) not in toolchain_digests:
                toolchain_digests[str(path)] = real(path, memo)
            return toolchain_digests[str(path)]
        return real(path, memo)

    monkeypatch.setattr(lean_identity, "file_digest", digest)
    shutil.copy(FORMAL / "lean-toolchain", tmp_path / "lean-toolchain")
    (tmp_path / ".lake").mkdir()
    (tmp_path / "lakefile.toml").write_text('name = "Toy"\n[[lean_lib]]\nname = "A"\n[[lean_lib]]\nname = "B"\n[[lean_lib]]\nname = "C"\n')
    (tmp_path / "lake-manifest.json").write_text(json.dumps(MANIFEST))
    (tmp_path / "A.lean").write_text("def a : Nat := 1\n")
    (tmp_path / "B.lean").write_text(GOOD_B)
    (tmp_path / "C.lean").write_text("def c : Nat := 5\n")
    for module in (lean_check, lean_cache):
        monkeypatch.setattr(module, "FORMAL", tmp_path)
    monkeypatch.setattr(lean_check, "INCR", tmp_path / ".lake" / "incr")
    monkeypatch.setattr(lean_cache, "BUILD", tmp_path / ".lake" / "build")
    lean_cache.guard_toolchain()        # records the compiler before the first build, as `lean_cache.py build` does
    subprocess.run([lean_identity.lake_path(), "build", "A"], cwd=tmp_path, check=True)
    return tmp_path


def record_compiler(project):
    """Record the compiler as the patched `compiler_files` now names it, as a `lean_cache.py build` with it would."""
    _, name, digest = lean_cache.identity()
    (project / ".lake" / "compiler.json").write_text(json.dumps({"toolchain": name, "compiler": digest}))


def check(project, capsys, *flags):
    code = lean_check.main([str(project / "B.lean"), *flags])
    return code, capsys.readouterr().out


def test_first_run_saves_then_loads(project, capsys, memo_mode):
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    assert (project / ".lake" / "digests.json").exists() == memo_mode


def test_edit_is_rechecked_through_the_load_path(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B.replace("a + 1 = 2", "a + 1 = 3"))
    code, out = check(project, capsys)
    assert (code, out) == (1, "lean_check: loaded\n")
    (project / "B.lean").write_text(GOOD_B)
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def rebuild_a(project, text):
    (project / "A.lean").write_text(text)
    subprocess.run([lean_identity.lake_path(), "build", "A"], cwd=project, check=True)


def raw_load(project):
    snap = incr_file(project)
    return subprocess.run([lean_identity.lake_path(), "env", "lean", f"--incr-load={snap}", "B.lean"], cwd=project).returncode


def test_rebuilt_dependency_makes_snapshot_stale(project, capsys):
    check(project, capsys)
    rebuild_a(project, "def a : Nat := 2\n")
    assert raw_load(project) == 0      # Lean alone maps the new olean and answers wrongly
    assert check(project, capsys) == (1, "lean_check: stale-resaved\n")
    rebuild_a(project, "def a : Nat := 1\n")
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def incr_file(project, suffix=""):
    """B's snapshot file (or its `suffix` companion), whatever the naming scheme."""
    found = list((project / ".lake" / "incr").glob(f"B*.snap{suffix}"))
    assert len(found) == 1
    return found[0]


def incr_state(project):
    """The snapshot files of B (not its lock)."""
    return {p.name: p.read_bytes() for p in (project / ".lake" / "incr").glob("B*.snap*") if p.suffix != ".lock"}


def test_deleted_dependency_is_rebuilt_before_the_snapshot_is_judged(project, capsys):
    check(project, capsys)
    (project / ".lake" / "build" / "lib" / "lean" / "A.olean").unlink()
    assert check(project, capsys) == (0, "lean_check: loaded\n")      # rebuilt to the same content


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


@pytest.mark.parametrize("change", [edit_toolchain_file, set_elan_toolchain, set_lake_variable, edit_lakefile,
                                    reformat_manifest])
def test_changed_config_makes_snapshot_stale(project, capsys, monkeypatch, change):
    check(project, capsys)
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    change(project, monkeypatch)
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_missing_fingerprint_saves(project, capsys):
    check(project, capsys)
    incr_file(project, ".fingerprint").unlink()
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


def fake_lean(monkeypatch, code, files, deps_text="[]"):
    """Replace `lean` by a recorder that exits `code` after writing the `files` suffixes of the --incr-save target."""
    seen = []

    def fake(source, *flags):
        seen.append([flag.split("=")[0] for flag in flags])
        target = next(flag.split("=")[1] for flag in flags if flag.startswith("--incr-save"))
        for suffix in files:
            Path(target + suffix).write_text(deps_text if suffix else "new")
        return code

    monkeypatch.setattr(lean_check, "lean", fake)
    return seen


@pytest.mark.parametrize("flags, expected", [((), ["--incr-save"]), (("--save",), ["--incr-save", "--incr-load"])])
def test_save_flags(project, monkeypatch, capsys, flags, expected):
    check(project, capsys)
    if not flags:
        incr_file(project, ".fingerprint").unlink()
    seen = fake_lean(monkeypatch, 0, ("", ".deps"))
    check(project, capsys, *flags)
    assert seen == [expected]


def test_save_records_the_real_dependencies(project, monkeypatch, capsys):
    real, seen = lean_check.lean, []
    monkeypatch.setattr(lean_check, "lean", lambda source, *flags: seen.append(flags) or real(source, *flags))
    check(project, capsys)
    deps = json.loads(Path(f"{incr_file(project)}.deps").read_text())
    fingerprint = json.loads(incr_file(project, ".fingerprint").read_text())
    paths = {p for entry in deps for p in entry.values()}
    assert str(project / ".lake" / "build" / "lib" / "lean" / "A.olean") in paths
    assert any("Init" in p for p in paths)
    assert set(fingerprint["deps"]) == paths
    assert len(seen) == 1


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


def test_save_rolls_forward(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B + "\ntheorem v : a = 1 := t\n")
    snap = incr_file(project)
    before = snap.read_bytes()
    assert check(project, capsys, "--save") == (0, "lean_check: saved (rolled forward)\n")
    assert snap.read_bytes() != before
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def racing_lean(project, text):
    """The real `lean`, preceded by a rebuild of A: a dependency changes between validation and the run."""
    real = lean_check.lean

    def racing(source, *flags):
        rebuild_a(project, text)
        return real(source, *flags)

    return racing


def test_dependency_rebuilt_before_load_discards_the_result(project, monkeypatch, capsys):
    check(project, capsys)
    monkeypatch.setattr(lean_check, "lean", racing_lean(project, "def a : Nat := 2\n"))
    assert check(project, capsys) == (3, "lean_check: loaded\n" + RACE_MESSAGE)
    assert raw_load(project) == 0       # the stale load itself answers 0


def test_dependency_rebuilt_during_save_publishes_nothing(project, monkeypatch, capsys):
    check(project, capsys)
    before = incr_state(project)
    monkeypatch.setattr(lean_check, "lean", racing_lean(project, "def a : Nat := 2\n"))
    assert check(project, capsys, "--save") == (3, "lean_check: saved (rolled forward)\n" + RACE_MESSAGE)
    assert incr_state(project) == before


def test_dependency_rebuilt_during_the_first_save_publishes_nothing(project, monkeypatch, capsys):
    monkeypatch.setattr(lean_check, "lean", racing_lean(project, "def a : Nat := 2\n"))
    assert check(project, capsys) == (3, "lean_check: saved\n" + RACE_MESSAGE)
    assert incr_state(project) == {}


def keep_creation_time(monkeypatch, path):
    """Windows semantics for ``path``: st_ctime is the creation time, which an in-place rewrite leaves alone."""
    real, ctime = os.stat, os.stat(path).st_ctime_ns

    def stat(target, *args, **kwargs):
        result = real(target, *args, **kwargs)
        if Path(target) != path:
            return result
        return SimpleNamespace(st_ino=result.st_ino, st_size=result.st_size, st_mtime_ns=result.st_mtime_ns,
                               st_ctime_ns=ctime)

    monkeypatch.setattr(os, "stat", stat)


def test_same_size_rewrite_of_a_dependency_olean_makes_snapshot_stale(project, capsys, monkeypatch, memo_mode):
    olean = project / ".lake" / "build" / "lib" / "lean" / "A.olean"
    rebuild_a(project, "def a : Nat := 3\n")
    other = olean.read_bytes()
    rebuild_a(project, "def a : Nat := 2\n")
    assert len(other) == olean.stat().st_size
    check(project, capsys)
    keep_creation_time(monkeypatch, olean)
    time.sleep(0.02)
    with open(olean, "r+b") as file:
        file.write(other)
    assert check(project, capsys) == (1, "lean_check: stale-resaved\n")


def test_compiler_content_is_part_of_the_identity(project, capsys, monkeypatch):
    compiler = project / "compiler.bin"
    compiler.write_text("one")
    real = lean_identity.compiler_files
    monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: [*real(formal), compiler])
    record_compiler(project)
    check(project, capsys)
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    compiler.write_text("two")
    monkeypatch.setattr(lean_cache, "guard_toolchain", lambda clear: lean_cache.identity())      # its in-place refusal has its own test
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_lean_does_not_see_the_store_credentials(project, capfd, monkeypatch):
    monkeypatch.setenv("R2_PROBE_SECRET", "hunter2-probe")
    monkeypatch.setattr(lean_check, "READERS", re.compile("(?!)"))      # the refusal would stop this probe: test the environment itself
    (project / "B.lean").write_text('#eval IO.getEnv "R2_PROBE_SECRET"\n')
    code = lean_check.main([str(project / "B.lean")])
    out = capfd.readouterr().out
    assert (code, "none" in out, "hunter2-probe" in out) == (0, True, False)


def set_lean_options(project):
    (project / "lakefile.toml").write_text('name = "Toy"\n[leanOptions]\nautoImplicit = false\n'
                                           '[[lean_lib]]\nname = "A"\n[[lean_lib]]\nname = "B"\n')


IMPLICIT = "\nexample : α → α := fun x => x\n"


def test_lakefile_options_apply_on_the_save_path(project, capsys):
    set_lean_options(project)
    (project / "B.lean").write_text(GOOD_B + IMPLICIT)
    assert check(project, capsys)[0] == 1


def test_lakefile_options_apply_on_the_load_path(project, capsys):
    set_lean_options(project)
    assert check(project, capsys) == (0, "lean_check: saved\n")
    (project / "B.lean").write_text(GOOD_B + IMPLICIT)
    assert check(project, capsys) == (1, "lean_check: loaded\n")


@pytest.mark.parametrize("lakefile", ['name = "Toy"\nmoreLeanArgs = ["-DmaxRecDepth=9"]\n[[lean_lib]]\nname = "B"\n',
                                      'name = "Toy"\n[[lean_lib]]\nname = "B"\nweakLeanArgs = ["-DmaxRecDepth=9"]\n'])
def test_unreproducible_lean_args_are_refused(project, capsys, lakefile):
    (project / "lakefile.toml").write_text(lakefile)
    with pytest.raises(SystemExit, match="can't reproduce"):
        check(project, capsys)


def test_lakefile_lean_is_refused(project, capsys):
    (project / "lakefile.lean").write_text("")
    with pytest.raises(SystemExit, match="lakefile.lean"):
        check(project, capsys)


@pytest.mark.parametrize("text", ["[]", "not json", '{"inputs": 1, "args": []}', '{"inputs": []}', "{}", '"x"'])
def test_unusable_fingerprint_counts_as_no_snapshot(project, capsys, text):
    check(project, capsys)
    incr_file(project, ".fingerprint").write_text(text)
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_undecodable_fingerprint_counts_as_no_snapshot(project, capsys):
    check(project, capsys)
    incr_file(project, ".fingerprint").write_bytes(b"\xff\xfe")
    assert check(project, capsys) == (0, "lean_check: saved\n")


@pytest.fixture
def cached(project):
    """The toy with Lake's artifact cache (like formal/): oleans in the build folder are links into the cache."""
    (project / "lakefile.toml").write_text('name = "Toy"\nenableArtifactCache = true\n[[lean_lib]]\nname = "A"\n'
                                           '[[lean_lib]]\nname = "B"\n[[lean_lib]]\nname = "C"\n')
    shutil.rmtree(project / ".lake")
    lean_cache.guard_toolchain()
    (project / "B.lean").write_text(GOOD_B.replace("a = 1", "a = a").replace("a + 1 = 2", "a = a"))
    rebuild_a(project, f"def a : Nat := {time.time_ns()}\n")       # new content: A is built here (cache hit: its own test)
    return project


def test_artifact_cache_project_saves_and_loads(cached, capsys):
    assert check(cached, capsys) == (0, "lean_check: saved\n")
    assert check(cached, capsys) == (0, "lean_check: loaded\n")


def test_dependency_rebuilt_during_a_save_with_the_artifact_cache_publishes_nothing(cached, monkeypatch, capsys):
    monkeypatch.setattr(lean_check, "lean", racing_lean(cached, f"def a : Nat := {time.time_ns()}\n"))
    assert check(cached, capsys) == (3, "lean_check: saved\n" + RACE_MESSAGE)
    assert incr_state(cached) == {}


def test_import_edited_but_not_rebuilt_is_rebuilt_and_judged(project, capsys):
    check(project, capsys)
    (project / "A.lean").write_text("def a : Nat := 2\n")
    assert check(project, capsys) == (1, "lean_check: stale-resaved\n")      # as `lake build B` fails


def test_import_added_by_a_header_edit_takes_the_save_path(project, capsys):
    check(project, capsys)
    (project / "B.lean").write_text(GOOD_B.replace("import A", "import A\nimport C") + "\ntheorem w : c = 5 := rfl\n")
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_import_failing_to_build_fails_like_lake_build(project, capsys):
    check(project, capsys)
    (project / "A.lean").write_text("def a : Nat := oops\n")
    assert check(project, capsys) == (1, "")


def test_plugin_and_dynlib_content_is_part_of_the_identity(project, monkeypatch, capsys):
    library = project / "plugin.so"
    library.write_text("one")
    real = lean_check.lake_setup
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), "plugins": [str(library)]})
    real_lean = lean_check.lean
    monkeypatch.setattr(lean_check, "lean", lambda source, *flags: real_lean(
        source, *(f for f in flags if not f.startswith("--plugin"))))
    check(project, capsys)
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    library.write_text("two")
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


def test_setup_flags_are_part_of_the_identity(project, monkeypatch, capsys):
    check(project, capsys)
    real = lean_check.lake_setup
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), "options": {"maxRecDepth": 600}})
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


def rewrite_in_place(path, change):
    """``path`` with ``change`` applied to its bytes at the same size, inode and mtime."""
    stat = path.stat()
    data = bytearray(path.read_bytes())
    change(data)
    with open(path, "r+b") as file:
        file.write(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns) == (stat.st_ino, stat.st_size, stat.st_mtime_ns)


def flip_last_byte(data):
    data[-1] ^= 1


def test_same_size_rewrite_of_the_snapshot_keeping_its_mtime_is_rejected(project, capsys, memo_mode):
    check(project, capsys)
    rewrite_in_place(incr_file(project), flip_last_byte)
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def test_same_size_rewrite_of_the_deps_keeping_its_mtime_is_rejected(project, capsys):
    check(project, capsys)
    rewrite_in_place(Path(f"{incr_file(project)}.deps"), lambda data: data.__setitem__(slice(3, 4), b"X"))
    assert json.loads(Path(f"{incr_file(project)}.deps").read_bytes())      # still a valid manifest
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


def other_snapshot(project):
    """A valid snapshot of B (another content, same flags and imports) that Lean can load."""
    text = (project / "B.lean").read_text()
    (project / "B.lean").write_text(text + "\ntheorem w : a = 1 := t\n")
    other = project / "other.snap"
    subprocess.run([lean_identity.lake_path(), "env", "lean", f"--incr-save={other}", "B.lean"], cwd=project, check=True)
    (project / "B.lean").write_text(text)
    return other


def test_snapshot_swapped_for_a_valid_one_during_a_load_discards_the_result(project, monkeypatch, capsys):
    check(project, capsys)
    other = other_snapshot(project)
    monkeypatch.setattr(lean_check, "lean", changing_lean(lambda: shutil.copy(other, incr_file(project))))
    assert check(project, capsys) == (3, "lean_check: loaded\n" + RACE_MESSAGE)


def test_snapshot_swapped_for_a_valid_one_during_a_rolled_save_publishes_nothing(project, monkeypatch, capsys):
    check(project, capsys)
    other = other_snapshot(project)
    before = incr_state(project)
    monkeypatch.setattr(lean_check, "lean", changing_lean(lambda: shutil.copy(other, incr_file(project))))
    assert check(project, capsys, "--save") == (3, "lean_check: saved (rolled forward)\n" + RACE_MESSAGE)
    assert {k: v for k, v in incr_state(project).items() if not k.endswith(".snap")} == {
        k: v for k, v in before.items() if not k.endswith(".snap")}
    assert incr_file(project).read_bytes() == other.read_bytes()      # the swapped file is left, never fingerprinted


def test_snapshots_of_foo_slash_bar_and_foo_dot_bar_differ():
    assert lean_check.snapshot_path(Path("Foo/Bar.lean")) != lean_check.snapshot_path(Path("Foo.Bar.lean"))


def test_missing_deps_file_with_a_valid_fingerprint_saves(project, capsys):
    check(project, capsys)
    Path(f"{incr_file(project)}.deps").unlink()
    assert check(project, capsys) == (0, "lean_check: saved\n")


def changing_lean(change):
    """The real `lean`, preceded by ``change()``: something other than a dependency moves during the run."""
    real = lean_check.lean

    def changing(source, *flags):
        change()
        return real(source, *flags)

    return changing


def test_lakefile_changed_during_a_run_discards_the_result(project, monkeypatch, capsys):
    check(project, capsys)
    with (project / "lakefile.toml").open("a") as file:
        file.write("# before\n")
    monkeypatch.setattr(lean_check, "lean", changing_lean(lambda: (project / "lakefile.toml").open("a").write("# during\n")))
    assert check(project, capsys) == (3, "lean_check: stale-resaved\n" + RACE_MESSAGE)


def test_compiler_changed_during_a_run_discards_the_result(project, monkeypatch, capsys):
    compiler = project / "compiler.bin"
    compiler.write_text("one")
    real = lean_identity.compiler_files
    monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: [*real(formal), compiler])
    record_compiler(project)
    check(project, capsys)
    monkeypatch.setattr(lean_check, "lean", changing_lean(lambda: compiler.write_text("two")))
    assert check(project, capsys, "--save") == (3, "lean_check: saved (rolled forward)\n" + RACE_MESSAGE)


@pytest.mark.parametrize("lakefile", ['name = "Toy"\n[[lean_exe]]\nname = "x"\nmoreLeanArgs = ["-Dfoo=1"]\n',
                                      'name = "Toy"\n[leanOptions]\nbad = [1]\n',
                                      'name = "Toy"\n[[lean_lib]]\nname = "B"\nleanOptions = { bad = { x = 1 } }\n',
                                      'name = ', 'name = "Toy"\nleanOptions = 3\n'])
def test_unreproducible_or_invalid_lakefile_is_refused_with_a_message(project, capsys, lakefile):
    (project / "lakefile.toml").write_text(lakefile)
    with pytest.raises(SystemExit) as refused:
        check(project, capsys)
    assert str(refused.value).startswith("lean_check: ")


@pytest.mark.parametrize("garbage", ["", "[{", '{"a": 1}', '[{"olean": 1}]', "[1]"])
def test_unreadable_deps_file_with_a_valid_fingerprint_saves(project, capsys, garbage):
    check(project, capsys)
    Path(f"{incr_file(project)}.deps").write_text(garbage)
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


@pytest.mark.parametrize("garbage", ["[{", '{"a": 1}'])
def test_partial_deps_after_a_killed_save_keeps_the_old_snapshot(project, monkeypatch, capsys, garbage):
    check(project, capsys)
    before = incr_state(project)
    fake_lean(monkeypatch, 0, ("", ".deps"), garbage)
    assert check(project, capsys, "--save") == (1, "lean_check: saved (rolled forward)\nlean_check: lean left no snapshot, old one kept\n")
    assert incr_state(project) == before


def test_plugin_rewritten_during_a_run_discards_the_result(project, monkeypatch, capsys):
    library = project / "plugin.so"
    library.write_text("one")
    real = lean_check.lake_setup
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), "plugins": [str(library)]})
    real_lean = lean_check.lean

    def rewriting(source, *flags):
        library.write_text("two")
        return real_lean(source, *(f for f in flags if not f.startswith("--plugin")))

    monkeypatch.setattr(lean_check, "lean", rewriting)
    assert check(project, capsys) == (3, "lean_check: saved\n" + RACE_MESSAGE)
    assert incr_state(project) == {}


def test_an_import_restored_from_the_artifact_cache_is_found(project, monkeypatch, capsys):
    """A cache hit restores only `.ilean` into the build folder unless Lake is asked to restore every artifact."""
    monkeypatch.setenv("LAKE_CACHE_DIR", str(project / "lake-cache"))
    (project / "lakefile.toml").write_text('name = "Toy"\nenableArtifactCache = true\n[[lean_lib]]\nname = "A"\n'
                                           '[[lean_lib]]\nname = "B"\n[[lean_lib]]\nname = "C"\n')
    rebuild_a(project, f"def a : Nat := 1 -- {time.time_ns()}\n")
    shutil.rmtree(project / ".lake" / "build")          # another checkout: the cache holds A, the build folder doesn't
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")


def lean_without_libraries(monkeypatch, during=lambda: None):
    """The real `lean`, minus the fake plugin and dynlib flags; ``during()`` runs first. Returns the flags seen."""
    real, seen = lean_check.lean, []

    def run(source, *flags):
        seen.append(flags)
        during()
        return real(source, *(f for f in flags if not f.startswith(("--plugin", "--load-dynlib"))))

    monkeypatch.setattr(lean_check, "lean", run)
    return seen


def test_plugins_in_lakes_object_form_keep_their_initializer(project, monkeypatch, capsys):
    plain, named = project / "plain.so", project / "named.so"
    plain.write_text("one")
    named.write_text("two")
    real = lean_check.lake_setup
    plugins = [{"path": str(plain), "initFn": None}, {"path": str(named), "initFn": "initNamed"}]
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), "plugins": plugins})
    seen = lean_without_libraries(monkeypatch)
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert f"--plugin={plain}" in seen[0] and f"--plugin={named}=initNamed" in seen[0]
    named.write_text("changed")
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")
    plugins[1] = {**plugins[1], "initFn": "initOther"}            # the same library, another initializer
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


def test_a_dynlib_replaced_during_a_load_discards_the_result(project, monkeypatch, capsys):
    library = project / "lib.so"
    library.write_text("one")
    real = lean_check.lake_setup
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), "dynlibs": [str(library)]})
    lean_without_libraries(monkeypatch)
    check(project, capsys)
    lean_without_libraries(monkeypatch, lambda: library.write_text("two"))
    assert check(project, capsys) == (3, "lean_check: loaded\n" + RACE_MESSAGE)


def test_a_non_elan_toolchain_is_refused_before_lean_runs(project, monkeypatch, capsys):
    def refuse(files):
        raise lean_identity.ToolchainError("not elan's")

    monkeypatch.setattr(lean_identity, "elan_sysroot", refuse)
    seen = fake_lean(monkeypatch, 0, ("", ".deps"))
    setups = fail_on_setup_file(monkeypatch)
    with pytest.raises(SystemExit) as refused:
        check(project, capsys)
    assert "not elan's" in str(refused.value)
    assert (seen, setups, incr_state(project)) == ([], [], {})


def test_a_toolchain_file_rewritten_during_a_rolled_save_publishes_nothing(project, monkeypatch, capsys, tmp_path):
    check(project, capsys)
    stub = tmp_path / "toolchain" / "bin" / "lean"
    library = stub.parent.parent / "lib" / "Init.olean"
    library.parent.mkdir(parents=True)
    stub.parent.mkdir()
    stub.write_text("lean")
    library.write_text("one")
    real = lean_identity.compiler_files
    monkeypatch.setattr(lean_identity, "compiler_files", lambda formal: [stub, *real(formal)[1:]])
    monkeypatch.setattr(lean_identity, "elan_sysroot", lambda files: files[0].parent.parent)
    record_compiler(project)
    deps = Path(f"{incr_file(project)}.deps")
    deps.write_text(json.dumps([{"olean": str(library)}]))      # the old snapshot named it, so it must not change
    before = incr_state(project)

    def rewriting(source, *flags):
        library.write_text("two")
        target = next(flag.split("=")[1] for flag in flags if flag.startswith("--incr-save"))
        Path(target).write_text("new")
        Path(target + ".deps").write_text(deps.read_text())
        return 0

    monkeypatch.setattr(lean_check, "lean", rewriting)
    assert check(project, capsys) == (3, "lean_check: stale-resaved\n" + RACE_MESSAGE)
    assert incr_state(project) == before


def test_an_unchanged_dependency_that_is_no_import_artifact_nor_in_the_toolchain_is_rejected(project, monkeypatch,
                                                                                              capsys, tmp_path):
    check(project, capsys)
    stray = tmp_path / "stray.olean"
    stray.write_text("one")
    deps = Path(f"{incr_file(project)}.deps")
    deps.write_text(json.dumps([{"olean": str(stray)}]))
    before = incr_state(project)
    fake_lean(monkeypatch, 0, ("", ".deps"), deps.read_text())
    assert check(project, capsys) == (3, "lean_check: stale-resaved\n" + RACE_MESSAGE)
    assert incr_state(project) == before


def fail_on_setup_file(monkeypatch):
    seen = []
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: seen.append(source))
    return seen


@pytest.mark.parametrize("flags", [(), ("--save",)])
def test_a_compiler_changed_in_place_is_refused_before_lake_setup_file(project, monkeypatch, capsys, flags):
    record = project / ".lake" / "compiler.json"
    recorded = json.loads(record.read_text())
    record.write_text(json.dumps({**recorded, "compiler": "0" * 64}))      # same toolchain directory, other compiler
    seen = fail_on_setup_file(monkeypatch)
    with pytest.raises(SystemExit) as refused:
        check(project, capsys, *flags)
    assert "changed since the last build" in str(refused.value)
    assert (seen, incr_state(project)) == ([], {})


def test_a_build_without_a_compiler_record_is_refused_and_kept(project, monkeypatch, capsys):
    (project / ".lake" / "compiler.json").unlink()
    seen = fail_on_setup_file(monkeypatch)
    before = sorted(p for p in (project / ".lake" / "build").rglob("*"))
    with pytest.raises(SystemExit) as refused:
        check(project, capsys)
    assert "no compiler record" in str(refused.value)
    assert (seen, sorted((project / ".lake" / "build").rglob("*"))) == ([], before)
    assert before


def test_a_switched_toolchain_is_refused_and_kept(project, monkeypatch, capsys):
    record = project / ".lake" / "compiler.json"
    record.write_text(json.dumps({**json.loads(record.read_text()), "toolchain": "other"}))
    with pytest.raises(SystemExit) as refused:
        check(project, capsys)
    assert "toolchain changed" in str(refused.value)
    assert (project / ".lake" / "build").exists()


def test_the_normal_path_keeps_the_compiler_record(project, capsys):
    record = project / ".lake" / "compiler.json"
    before = record.read_text()
    assert check(project, capsys) == (0, "lean_check: saved\n")
    assert check(project, capsys) == (0, "lean_check: loaded\n")
    assert record.read_text() == before


def test_a_compiler_that_differs_from_the_guarded_one_is_refused_before_lake_setup_file(project, monkeypatch, capsys):
    real = lean_cache.guard_toolchain
    monkeypatch.setattr(lean_cache, "guard_toolchain", lambda clear: (*real(clear)[:2], "0" * 64))
    seen = fail_on_setup_file(monkeypatch)
    with pytest.raises(SystemExit, match="compiler changed"):
        check(project, capsys)
    assert (seen, incr_state(project)) == ([], {})


def test_import_source_edited_while_lean_runs_publishes_nothing(project, monkeypatch, capsys):
    monkeypatch.setattr(lean_check, "lean", changing_lean(lambda: (project / "A.lean").write_text("def a : Nat := 1 -- x\n")))
    assert check(project, capsys) == (3, "lean_check: saved\n" + RACE_MESSAGE)
    assert incr_state(project) == {}


def test_import_source_edited_between_checks_is_not_loaded(project, capsys):
    check(project, capsys)
    (project / "A.lean").write_text("def a : Nat := 1 -- x\n")      # same olean, other source
    assert check(project, capsys) == (0, "lean_check: stale-resaved\n")


@pytest.mark.parametrize("text", [
    "#eval IO.FS.readFile \"x\"", "def s := \"/-\"\n#eval IO.FS.readFile \"x\"",
    "#eval (do let t := \"--\"; IO.FS.readFile \"x\" : IO String)", "open IO in\n#eval FS.readBinFile \"x\"",
    "open System in\n#eval FilePath.readDir \"x\"", "#eval «IO».«FS».readFile \"x\"", "def s := include_str \"x\"",
    "run_cmd pure ()", "initialize r : Nat ← pure 0", "elab \"t\" : term => pure default",
    "@[implemented_by f] opaque g : Nat", "-- IO.FS.readFile in a comment is refused too",
])
@pytest.mark.parametrize("where", ["B.lean", "A.lean"])
def test_files_that_can_run_code_or_read_inputs_are_refused(project, monkeypatch, capsys, text, where):
    (project / where).write_text((project / where).read_text() + f"\n{text}\n")
    seen = fail_on_setup_file(monkeypatch)
    with pytest.raises(SystemExit, match=f"{where} names"):
        check(project, capsys)
    assert (seen, incr_state(project)) == ([], {})


def test_two_checks_of_one_file_run_one_at_a_time(project, capsys):
    check(project, capsys)
    snap = incr_file(project)
    done = []
    with lean_check.filelock.FileLock(snap.with_name(snap.name + ".lock")):
        waiting = threading.Thread(target=lambda: done.append(lean_check.main([str(project / "B.lean")])))
        waiting.start()
        waiting.join(3)
        assert done == []
    waiting.join()
    assert done == [0]


def test_leftovers_of_a_crashed_save_are_never_published(project, monkeypatch, capsys):
    check(project, capsys)
    before = incr_state(project)
    snap = incr_file(project)
    stale_dir = snap.with_name(f"{snap.name}.tmpold")
    stale_dir.mkdir()
    leftovers = [stale_dir / "snap", stale_dir / "snap.deps"]
    for path, text in zip(leftovers, ("new", "[]")):
        path.write_text(text)
    fake_lean(monkeypatch, 0, ())
    assert check(project, capsys, "--save") == (1, "lean_check: saved (rolled forward)\nlean_check: lean left no snapshot, old one kept\n")
    assert incr_state(project) == before
    assert not any(path.exists() for path in [*leftovers, stale_dir])


def test_a_symlinked_target_is_refused(project, monkeypatch, capsys):
    (project / "L.lean").symlink_to(project / "B.lean")
    seen = fail_on_setup_file(monkeypatch)
    with pytest.raises(SystemExit, match="symlink"):
        lean_check.main([str(project / "L.lean")])
    assert seen == []


@pytest.mark.parametrize("field, value", [("name", "Other"), ("package", "Other")])
def test_setup_naming_another_module_or_package_is_refused(project, monkeypatch, capsys, field, value):
    real = lean_check.lake_setup
    monkeypatch.setattr(lean_check, "lake_setup", lambda source: {**real(source), field: value})
    with pytest.raises(SystemExit, match=field):
        check(project, capsys)
    assert incr_state(project) == {}


def test_a_source_directory_is_refused(project, capsys):
    (project / "lakefile.toml").write_text('name = "Toy"\n[[lean_lib]]\nname = "B"\nsrcDir = "src"\n')
    with pytest.raises(SystemExit, match="srcDir"):
        check(project, capsys)
