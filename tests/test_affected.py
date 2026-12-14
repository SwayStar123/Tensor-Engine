"""`tools/affected.py`, the documented pre-merge selection: the test files whose dependencies (module-level imports,
the edges a full run recorded with `--record-reads`, and the full static edges of what changed since the record)
intersect a diff, plus `tests/test_behaviour_dump.py`; every test when the record is missing and a changed file's
readers cannot be found. The recording tests run pytest on small recorded repositories."""
import json
import os
import subprocess
import sys

import pytest

from tests import read_stamp
from tools.affected import ALWAYS, RECORD, ROOT, blob, selected

DYNAMIC_INIT = "import importlib\n\ndef load(name):\n    return importlib.import_module(name)\n"
CONFTEST = """
import sys
from pathlib import Path

sys.path.insert(0, {root!r})
from tests import read_stamp

read_stamp.install(Path(__file__).parent)


def pytest_addoption(parser):
    read_stamp.addoption(parser)


def pytest_configure(config):
    read_stamp.configure(config)
"""
OTHER = {"tests/test_other.py": "def test():\n    pass\n"}


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def commit(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "base")


def repo(root, files, edges=None, unrun=()):
    """A committed repository of ``files``; with ``edges`` ({file: [reads]}) a second commit adds the record of a run
    that read them (`unrun`: test files it did not run whole)."""
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    commit(root, {".gitignore": "__pycache__/\n", **files})
    if edges is not None:
        blobs = {path: blob((root / path).read_bytes()) for path in git(root, "ls-files").split()}
        (root / RECORD).write_text(json.dumps({"blobs": blobs, "unrun": list(unrun), "session": [], "runs": {}, "edges": edges}))
        git(root, "add", "-A")
        git(root, "commit", "-qm", "record")
    return root


def recorded(root, files, env=None, conftest="", check=True):
    """A repository whose tests ran under `--record-reads` (with ``env`` added to the environment, ``conftest`` to its
    conftest; ``check``: every test passed), the record committed."""
    repo(root, {"conftest.py": CONFTEST.format(root=str(ROOT)) + conftest, **files})
    run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads",
                          str(root / RECORD), "-q", "tests"],
                         cwd=root, capture_output=True, text=True, env={**os.environ, **(env or {})})
    assert run.returncode == 0 if check else (root / RECORD).exists(), run.stdout + run.stderr
    git(root, "add", RECORD)
    git(root, "commit", "-qm", "record")
    return root


def change(root, name, text):
    (root / name).parent.mkdir(parents=True, exist_ok=True)
    (root / name).write_text(text)


def only(*tests):
    return sorted([*tests, ALWAYS])


def test_a_module_level_import_selects_its_importer_transitively(tmp_path):
    root = repo(tmp_path, {"tensor_engine/a.py": "X = 1\n", "tensor_engine/b.py": "from tensor_engine import a\n",
                           "tests/test_b.py": "import tensor_engine.b\n", **OTHER}, {})
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_b.py")


def test_a_recorded_read_selects_the_reader(tmp_path):
    root = repo(tmp_path, {"tensor_engine/table.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["tensor_engine/table.json"]})
    change(root, "tensor_engine/table.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_recorded_listing_selects_its_reader_when_a_file_is_added_or_removed_below_it(tmp_path):
    root = repo(tmp_path, {"data/one.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["data/"]})
    change(root, "data/one.json", "[]")
    assert selected("HEAD", None, root) == [ALWAYS]       # a listing does not read the file
    git(root, "checkout", "data/one.json")
    change(root, "data/sub/two.json", "{}")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_recorded_whole_tree_read_selects_its_reader_for_every_file_under_it(tmp_path):
    root = repo(tmp_path, {"data/deep/one.json": "{}", "tests/test_reader.py": "", **OTHER},
                {"tests/test_reader.py": ["data/**"]})
    change(root, "data/deep/one.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_reader.py")


def test_a_function_local_import_in_an_unchanged_file_counts_only_when_recorded(tmp_path):
    files = {"tensor_engine/a.py": "X = 1\n", "tests/test_local.py": "def test():\n    import tensor_engine.a\n",
             **OTHER}
    root = repo(tmp_path / "unrecorded", files, {})
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == [ALWAYS]
    root = repo(tmp_path / "recorded", files, {"tests/test_local.py": ["tensor_engine/a.py"]})
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_local.py")


def test_what_a_stale_file_reaches_contributes_its_full_static_edges_too(tmp_path):
    files = {"pkg/__init__.py": "", "pkg/n.py": "X = 1\n",
             "tests/test_t.py": "from pkg import c\n\ndef test():\n    c.run()\n",
             "pkg/m.py": "def f(flag):\n    if flag:\n        from pkg import n\n        return n.X\n    return 1\n",
             "pkg/c.py": "from pkg import m\n\ndef run():\n    return m.f(False)\n", **OTHER}
    root = repo(tmp_path, files, {"pkg/c.py": ["pkg/m.py"], "tests/test_t.py": ["pkg/c.py"]})
    change(root, "pkg/c.py", "from pkg import m\n\ndef run():\n    return m.f(True)\n")
    git(root, "commit", "-qam", "activate the branch")
    change(root, "pkg/n.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_t.py")


def test_a_file_whose_blob_differs_from_the_record_contributes_its_full_static_edges(tmp_path):
    root = repo(tmp_path, {"tensor_engine/a.py": "X = 1\n", "tests/test_new.py": "", **OTHER}, {})
    change(root, "tests/test_new.py", "def test():\n    import tensor_engine.a\n")
    git(root, "commit", "-qam", "new")
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_new.py")


def test_a_test_file_with_an_item_the_record_did_not_run_keeps_its_full_static_edges(tmp_path):
    files = {"tensor_engine/a.py": "X = 1\n", "tests/test_skipped.py": "def test():\n    import tensor_engine.a\n"}
    root = repo(tmp_path, {**files, **OTHER}, {}, unrun=["tests/test_skipped.py"])
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_skipped.py")


def test_a_data_file_no_complete_record_reads_selects_only_the_behaviour_dump(tmp_path):
    root = repo(tmp_path, {"tensor_engine/table.json": "{}", "docs/notes.md": "a", **OTHER}, {})
    change(root, "tensor_engine/table.json", "[]")
    change(root, "docs/notes.md", "b")
    assert selected("HEAD", None, root) == [ALWAYS]


def test_without_a_record_a_data_file_nothing_names_selects_every_test(tmp_path):
    root = repo(tmp_path, {"tensor_engine/table.json": "{}", "tests/test_named.py": "NAME = 'table.json'\n", **OTHER})
    change(root, "docs.md", "b")
    assert selected("HEAD", None, root) == ["tests"]
    (root / "docs.md").unlink()
    change(root, "tensor_engine/table.json", "[]")
    assert selected("HEAD", None, root) == only("tests/test_named.py")


@pytest.mark.parametrize(
    "name", ["pyproject.toml", "setup.py", "pytest.ini", "setup.cfg", "tox.ini", "sub/conftest.py"])
def test_what_pytest_and_setuptools_read_before_recording_starts_selects_every_test(tmp_path, name):
    root = repo(tmp_path, {"tests/test_one.py": "", **OTHER}, {})
    change(root, name, "x = 1\n")
    assert selected("HEAD", None, root) == ["tests"]


def test_a_selection_of_every_test_file_is_the_single_line_tests(tmp_path):
    root = repo(tmp_path, {"tensor_engine/a.py": "X = 1\n", "tests/test_b.py": "import tensor_engine.a\n"}, {})
    change(root, "tensor_engine/a.py", "X = 2\n")
    assert selected("HEAD", None, root) == ["tests"]


def test_a_dynamic_import_in_a_file_changed_since_the_record_reaches_its_whole_package(tmp_path):
    root = repo(tmp_path, {"tensor_engine/__init__.py": "", "tensor_engine/x.py": "X = 1\n",
                           "tests/test_user.py": "import tensor_engine\n", **OTHER}, {})
    change(root, "tensor_engine/__init__.py", DYNAMIC_INIT)
    git(root, "commit", "-qam", "dynamic")
    change(root, "tensor_engine/x.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_user.py")


def test_a_deleted_module_selects_the_tests_that_imported_it_in_the_base(tmp_path):
    root = repo(tmp_path, {"tensor_engine/gone.py": "X = 1\n", "tests/test_user.py": "import tensor_engine.gone\n",
                           **OTHER}, {})
    (root / "tensor_engine/gone.py").unlink()
    assert selected("HEAD", None, root) == only("tests/test_user.py")


def test_a_change_in_the_core_sources_selects_the_tests_depending_on_its_library(tmp_path):
    root = repo(tmp_path, {"tensor_engine/core.py": "X = 1\n", "formal/core/Op.lean": "", "tools/build_core.py": "",
                           "formal/TensorEngine/Core/Api.lean": "import TensorEngine.Core.Dep\n",
                           "formal/TensorEngine/Core/Dep.lean": "", "formal/lean-toolchain": "v1\n",
                           "tests/test_core.py": "import tensor_engine.core\n", **OTHER}, {})
    for path in ("formal/core/Op.lean", "tools/build_core.py", "formal/TensorEngine/Core/Dep.lean",
                 "formal/lean-toolchain"):
        change(root, path, "changed\n")
        assert selected("HEAD", None, root) == only("tests/test_core.py")
        git(root, "checkout", path)
    assert "formal/TensorEngine/Core/Protocol.lean" in __import__("tools.build_core").build_core.inputs()


def test_a_run_charges_a_read_to_the_test_file_running_it_alone(tmp_path):
    shared = "from pathlib import Path\n\ndef read():\n    return (Path(__file__).parents[1] / 'data' / 'x.txt').read_text()\n"
    calls = "from pkg import shared\n\ndef test():\n    assert shared.read() == 'x'\n"
    imports = "from pkg import shared\n\ndef test():\n    assert shared.read\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/shared.py": shared, "data/x.txt": "x",
                               "tests/test_calls.py": calls, "tests/test_imports.py": imports})
    change(root, "data/x.txt", "y")
    assert selected("HEAD", None, root) == only("tests/test_calls.py")


def test_a_run_charges_what_a_module_reads_on_import_to_every_test_file_importing_it(tmp_path):
    loads = "from pathlib import Path\n\nX = (Path(__file__).parents[1] / 'data' / 'y.txt').read_text()\n"
    uses = "from pkg import loads\n\ndef test():\n    assert loads.X == 'y'\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/loads.py": loads, "data/y.txt": "y",
                               "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER})
    change(root, "data/y.txt", "z")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_a_run_charges_a_session_fixture_s_reads_to_every_test_file_using_it(tmp_path):
    fixture = ("\nimport pytest\n\n@pytest.fixture(scope='session')\ndef z():\n"
               "    return (Path(__file__).parent / 'data' / 'z.txt').read_text()\n")
    uses = "def test(z):\n    assert z == 'z'\n"
    root = recorded(tmp_path, {"data/z.txt": "z", "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER},
                    conftest=fixture)
    change(root, "data/z.txt", "w")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_a_run_charges_a_value_cached_in_memory_to_every_test_file_using_it(tmp_path):
    loads = ("import functools\nfrom pathlib import Path\n\n@functools.cache\ndef y():\n"
             "    return (Path(__file__).parents[1] / 'data' / 'y.txt').read_text()\n")
    uses = "from pkg import loads\n\ndef test():\n    assert loads.y() == 'y'\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/loads.py": loads, "data/y.txt": "y",
                               "tests/test_first.py": uses, "tests/test_second.py": uses, **OTHER})
    change(root, "data/y.txt", "z")
    assert selected("HEAD", None, root) == only("tests/test_first.py", "tests/test_second.py")


def test_an_import_two_module_bodies_make_through_one_call_site_is_charged_to_both(tmp_path):
    helper = "import importlib\n\ndef load():\n    return importlib.import_module('pkg.leaf')\n"
    body = "from pkg import helper\n\nLEAF = helper.load()\n"
    both = "import pkg.m\nimport pkg.n\n\ndef test():\n    pass\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/helper.py": helper, "pkg/leaf.py": "X = 1\n",
                               "pkg/m.py": body, "pkg/n.py": body, "tests/test_both.py": both})
    files = json.loads((root / RECORD).read_text())["edges"]
    assert "pkg/leaf.py" in files["pkg/m.py"] and "pkg/leaf.py" in files["pkg/n.py"]


def test_a_stale_caller_reaches_what_an_unchanged_helper_s_code_read_in_any_test(tmp_path):
    shared = ("from pathlib import Path\n\ndef load(name):\n"
              "    return (Path(__file__).parents[1] / 'data' / (name + '.json')).read_text()\n")
    calls = "from pkg import shared\n\ndef test():\n    assert shared.load('a')\n"
    imports = "from pkg import shared\n\ndef test():\n    assert shared.load\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/shared.py": shared, "data/a.json": "1",
                               "tests/test_calls.py": calls, "tests/test_imports.py": imports, **OTHER})
    commit(root, {"tests/test_imports.py": imports.replace("shared.load\n", "shared.load(''.join('a'))\n")})
    change(root, "data/a.json", "2")
    assert selected("HEAD", None, root) == only("tests/test_calls.py", "tests/test_imports.py")


def test_a_run_leaves_a_test_file_whose_process_crashed_to_its_static_edges(tmp_path):
    crash = "import os\n\ndef test():\n    os.abort()\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/k.py": "X = 1\n", "tests/test_crash.py": crash, **OTHER},
                    check=False)
    assert json.loads((root / RECORD).read_text())["unrun"] == ["tests/test_crash.py"]


def test_a_run_charges_a_child_process_s_imports_to_the_file_that_started_it(tmp_path):
    child = ("import subprocess, sys\n\ndef test():\n"
             "    assert subprocess.run([sys.executable, '-c', {code!r}]).returncode == 0\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", **OTHER,
                               "tests/test_sub.py": child.format(code="import pkg.mod; assert pkg.mod.X == 1")})
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_sub.py")


def test_a_run_charges_a_program_that_is_not_python_with_the_whole_tree_under_its_directory(tmp_path):
    shell = "import subprocess\n\ndef test():\n    subprocess.run(['sh', '-c', 'cat data/x.txt'], check=True)\n"
    root = recorded(tmp_path, {"data/x.txt": "x\n", "other/y.txt": "y\n", "tests/test_shell.py": shell, **OTHER})
    change(root, "other/y.txt", "z\n")
    assert selected("HEAD", None, root) == only("tests/test_shell.py")


def test_a_run_charges_a_module_loaded_from_a_path_to_its_loader(tmp_path):
    load = ("import importlib.util\nfrom pathlib import Path\n\ndef test():\n"
            "    path = Path(__file__).parents[1] / 'tools' / "
            "('helper' + '.private.py')\n    spec = importlib.util.spec_from_file_location('h', path)\n"
            "    module = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(module)\n"
            "    assert module.X == 1\n")
    root = recorded(tmp_path, {"tools/helper.private.py": "X = 1\n", "tests/test_spec.py": load, **OTHER})
    change(root, "tools/helper.private.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_spec.py")


def test_a_run_charges_an_import_executed_from_a_string_to_the_innermost_repository_file(tmp_path):
    run = "def test():\n    exec('import pkg.mod\\nassert pkg.mod.X == 1', {})\n"
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", "tests/test_exec.py": run, **OTHER})
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_exec.py")


def test_a_run_charges_forked_spawned_and_isolated_children_for_what_they_import(tmp_path):
    pool = ("import multiprocessing\nfrom concurrent.futures import ProcessPoolExecutor\nfrom pkg import work\n\n"
            "def test():\n"
            "    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context({method!r})) as pool:\n"
            "        assert list(pool.map(work.{function}, [0])) == [1]\n")
    isolated = ("import subprocess, sys\n\ndef test():\n    subprocess.run([sys.executable, '-I', '-c', "
                "'import sys; sys.path.insert(0, \".\"); import pkg.c'], check=True)\n")
    files = {"pkg/__init__.py": "", "pkg/a.py": "X = 1\n", "pkg/b.py": "X = 1\n", "pkg/c.py": "X = 1\n",
             "pkg/work.py": ("def fa(_):\n    import pkg.a\n    return pkg.a.X\n\n"
                             "def fb(_):\n    import pkg.b\n    return pkg.b.X\n"),
             "tests/test_fork.py": pool.format(method="fork", function="fa"),
             "tests/test_spawn.py": pool.format(method="spawn", function="fb"),
             "tests/test_isolated.py": isolated, **OTHER}
    root = recorded(tmp_path, files)
    for name, test in (("a", "fork"), ("b", "spawn"), ("c", "isolated")):
        change(root, f"pkg/{name}.py", "X = 1  # edit\n")
        assert f"tests/test_{test}.py" in selected("HEAD", None, root)
        git(root, "checkout", f"pkg/{name}.py")


def test_a_run_charges_a_fork_child_killed_past_its_exit_handlers_for_what_it_imported(tmp_path):
    killed = ("import os, signal\n\ndef test():\n    child = os.fork()\n    if child == 0:\n"
              "        import pkg.k\n        os.kill(os.getpid(), signal.SIGKILL)\n"
              "    assert os.waitpid(child, 0)[1] == signal.SIGKILL\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/k.py": "X = 1\n", "tests/test_killed.py": killed, **OTHER})
    change(root, "pkg/k.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_killed.py")


def test_a_run_charges_children_by_ancestry_and_a_child_nothing_answers_the_whole_repository(tmp_path):
    same = ("import subprocess, sys\nfrom pathlib import Path\nS = 'import sys; exec(sys.stdin.read())'\n\n"
            "def test():\n"
            "    subprocess.run([sys.executable, '-c', S], input={code!r}, text=True, "
            "cwd=Path(__file__).parents[1], check=True)\n")
    isolated = ("import subprocess, sys\nfrom pathlib import Path\n\ndef test(tmp_path):\n"
                "    script = Path(__file__).parents[1] / 'pkg' / 'c.py'\n"
                "    subprocess.run([sys.executable, '-I', str(script)], cwd=tmp_path, check=True)\n")
    wrapped = ("import os, subprocess, sys\nfrom pathlib import Path\n\ndef test(tmp_path):\n"
               "    wrapper = tmp_path / 'python'\n"
               "    wrapper.write_text('#!/bin/sh\\n\"' + sys.executable + '\" \"$@\"\\n')\n"
               "    wrapper.chmod(0o755)\n"
               "    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.environ['PYTHONPATH'], "
               "str(Path(__file__).parents[1])]))\n"
               "    subprocess.run([str(wrapper), '-c', 'import pkg.d'], cwd=tmp_path, env=env, "
               "check=True)\n")
    files = {"pkg/__init__.py": "", "pkg/c.py": "X = 1\n", "pkg/d.py": "X = 1\n", "pkg/e.py": "X = 1\n",
             "pkg/f.py": "X = 1\n",
             "tests/test_isolated.py": isolated, "tests/test_wrapped.py": wrapped,
             "tests/test_same_a.py": same.format(code="import pkg.e"),
             "tests/test_same_b.py": same.format(code="import pkg.f"),
             **OTHER}
    root = recorded(tmp_path, files)
    for name, expected, unselected in (("c", "isolated", ()), ("d", "wrapped", ()), ("e", "same_a", ("same_b",)),
                                       ("f", "same_b", ("same_a",))):
        change(root, f"pkg/{name}.py", "X = 1  # edit\n")
        assert f"tests/test_{expected}.py" in selected("HEAD", None, root)
        assert not {f"tests/test_{test}.py" for test in unselected} & set(selected("HEAD", None, root))
        git(root, "checkout", f"pkg/{name}.py")


def test_a_run_started_by_its_own_option_inside_another_recording_is_its_own_controller(tmp_path):
    outer = tmp_path / "outer" / RECORD
    site = outer.with_name(outer.name + ".parts") / "site"      # the enclosing run's, on the inherited path
    site.mkdir(parents=True)
    (site / "sitecustomize.py").write_text(read_stamp.SITECUSTOMIZE.format(
        option=read_stamp.OPTION, path=read_stamp.__file__, root=str(outer.parent)))
    grandchild = ("import subprocess, sys\nimport pkg.mod\n\ndef test():\n"
                  "    run = subprocess.run([sys.executable, '-c', 'import pkg.mod'], capture_output=True, text=True)\n"
                  "    assert pkg.mod.X == 1 and run.returncode == 0 and not run.stderr, run.stderr\n")
    root = recorded(tmp_path / "inner", {"pkg/__init__.py": "", "pkg/mod.py": "X = 1\n", **OTHER,
                                         "tests/test_imports.py": grandchild},
                    env={"TE_RECORD_READS": str(outer), "TE_RECORD_ANCESTOR": "1", "PYTHONPATH": str(site)})
    change(root, "pkg/mod.py", "X = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_imports.py") and not outer.exists()


def test_a_run_records_a_listing_so_that_a_file_added_in_a_new_subdirectory_selects_its_reader(tmp_path):
    glob = ("from pathlib import Path\n\ndef test():\n"
            "    assert len(list((Path(__file__).parents[1] / 'data').rglob('*.json'))) == 1\n")
    root = recorded(tmp_path, {"data/a/one.json": "{}", "tests/test_glob.py": glob, **OTHER})
    change(root, "data/b/two.json", "{}")
    assert selected("HEAD", None, root) == only("tests/test_glob.py")


def test_a_run_treats_a_test_file_with_a_skipped_item_as_not_covered_by_its_record(tmp_path):
    skip = ("import pytest\n\n@pytest.mark.skipif(True, reason='platform')\ndef test():\n    import pkg.two\n")
    root = recorded(tmp_path, {"pkg/__init__.py": "", "pkg/two.py": "Y = 1\n", "tests/test_skip.py": skip, **OTHER})
    change(root, "pkg/two.py", "Y = 2\n")
    assert selected("HEAD", None, root) == only("tests/test_skip.py")


def test_a_run_is_not_recorded_unless_it_ran_the_whole_suite_from_a_clean_tree(tmp_path):
    repo(tmp_path, {"conftest.py": CONFTEST.format(root=str(ROOT)), "tests/test_a.py": "def test():\n    pass\n",
                    "tests/test_b.py": "def test():\n    pass\n"})
    out = tmp_path / RECORD

    def run(*args):
        return subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--record-reads", str(out),
                               "-q", *args], cwd=tmp_path, capture_output=True, text=True)
    assert "needs the whole suite" in (partial := run("tests/test_a.py")).stdout + partial.stderr and not out.exists()
    change(tmp_path, "tests/test_a.py", "def test():\n    assert True\n")
    assert "clean working tree" in (dirty := run("tests")).stdout + dirty.stderr and not out.exists()
    assert not list(tmp_path.glob("**/*.parts"))
    git(tmp_path, "commit", "-qam", "edit")
    assert run("tests").returncode == 0 and out.exists() and not list(tmp_path.glob("**/*.parts"))
