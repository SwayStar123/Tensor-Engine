"""`tools/affected.py`, the documented pre-merge selection: the test files whose static import closure reaches a changed
module, plus `tests/test_behaviour_dump.py`; every test for a change the import graph does not decide."""
import subprocess

import pytest

from tools.affected import ALWAYS, selected

PASS = "def test():\n    pass\n"
BASE = {
    "tensor_engine/__init__.py": "",
    "tensor_engine/leaf.py": "X = 1\n",
    "tensor_engine/mid.py": "from tensor_engine import leaf\n",
    "tensor_engine/lazy.py": "def f():\n    from tensor_engine import leaf\n",
    "tensor_engine/plugins/__init__.py": "",
    "tensor_engine/plugins/one.py": "",
    "tensor_engine/loader.py": "import importlib\n\ndef load(n):\n"
                            "    return importlib.import_module(f'tensor_engine.plugins.{n}')\n",
    "tests/test_deep.py": "from tensor_engine import mid\n" + PASS,
    "tests/test_lazy.py": "from tensor_engine import lazy\n" + PASS,
    "tests/test_loader.py": "from tensor_engine import loader\n" + PASS,
    "tests/test_alone.py": PASS,
    "tests/conftest.py": "",
    "tests/__init__.py": "",
    "data.json": "{}\n",
    "setup.py": "",
    "experiments/run.py": "",
}


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(root), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    commit(tmp_path, BASE)
    return tmp_path


def commit(root, files):
    """Commit ``files`` ({path: text}; None deletes)."""
    for name, text in files.items():
        if text is None:
            (root / name).unlink()
        else:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "change")


def select(root, files):
    commit(root, files)
    return selected("HEAD~1", "HEAD", root)


def test_a_module_selects_the_tests_importing_it_through_other_modules(repo):
    assert select(repo, {"tensor_engine/leaf.py": "X = 2\n"}) == [ALWAYS, "tests/test_deep.py", "tests/test_lazy.py"]


def test_a_function_local_import_selects_its_importer(repo):
    commit(repo, {"tensor_engine/local.py": "def f():\n    from tensor_engine import hidden\n",
                  "tensor_engine/hidden.py": "", "tests/test_local.py": "from tensor_engine import local\n" + PASS})
    assert select(repo, {"tensor_engine/hidden.py": "X = 1\n"}) == [ALWAYS, "tests/test_local.py"]


def test_a_nested_test_file_is_part_of_the_suite(repo):
    commit(repo, {"tests/sub/test_nested.py": "from tensor_engine import leaf\n" + PASS})
    assert select(repo, {"tensor_engine/leaf.py": "X = 2\n"}) == [
        "tests/sub/test_nested.py", ALWAYS, "tests/test_deep.py", "tests/test_lazy.py"]


def test_a_relative_import_resolves_by_its_level(repo):
    commit(repo, {"tensor_engine/sub/__init__.py": "", "tensor_engine/sub/rel.py": "from .. import target\n",
                  "tensor_engine/sub/target.py": "", "tensor_engine/target.py": "",
                  "tests/test_rel.py": "from tensor_engine.sub import rel\n" + PASS})
    assert select(repo, {"tensor_engine/target.py": "X = 1\n"}) == [ALWAYS, "tests/test_rel.py"]
    assert select(repo, {"tensor_engine/sub/target.py": "X = 1\n"}) == [ALWAYS]


def test_a_literal_dynamic_import_is_an_edge_to_its_module(repo):
    load = "import importlib\nM = importlib.import_module('.target', 'tensor_engine.sub')\n"
    commit(repo, {"tensor_engine/sub/__init__.py": "", "tensor_engine/sub/target.py": "", "tensor_engine/lit.py": load,
                  "tests/test_lit.py": "from tensor_engine import lit\n" + PASS})
    assert select(repo, {"tensor_engine/sub/target.py": "X = 1\n"}) == [ALWAYS, "tests/test_lit.py"]


@pytest.mark.parametrize("call", [
    "import_module(f'.{n}', 'tensor_engine.sub')", "import_module(f'.{n}', package='tensor_engine.sub')",
    "import_module(name=f'.{n}', package='tensor_engine.sub')"])
def test_a_relative_dynamic_import_reaches_its_package(repo, call):
    commit(repo, {"tensor_engine/sub/__init__.py": "", "tensor_engine/sub/target.py": "", "tensor_engine/target.py": "",
                  "tensor_engine/rel.py": f"from importlib import import_module\n\ndef load(n):\n    return {call}\n",
                  "tests/test_rel.py": "from tensor_engine import rel\n" + PASS})
    assert select(repo, {"tensor_engine/sub/target.py": "X = 1\n"}) == [ALWAYS, "tests/test_rel.py"]
    assert select(repo, {"tensor_engine/target.py": "X = 1\n"}) == [ALWAYS]


def test_a_relative_dynamic_import_against_name_reaches_its_own_package(repo):
    load = "from importlib import import_module\n\ndef load(n):\n    return import_module(f'.{n}', __name__)\n"
    commit(repo, {"tensor_engine/sub/__init__.py": load, "tensor_engine/sub/target.py": "",
                  "tensor_engine/target.py": "", "tests/test_rel.py": "from tensor_engine import sub\n" + PASS})
    assert select(repo, {"tensor_engine/sub/target.py": "X = 1\n"}) == [ALWAYS, "tests/test_rel.py"]
    assert select(repo, {"tensor_engine/target.py": "X = 1\n"}) == [ALWAYS]


def test_a_dynamic_import_with_a_fromlist_reaches_the_submodules_named(repo):
    commit(repo, {"tensor_engine/fl.py": "M = __import__('tensor_engine', fromlist=['named'])\n",
                  "tensor_engine/named.py": "", "tests/test_fl.py": "from tensor_engine import fl\n" + PASS})
    assert select(repo, {"tensor_engine/named.py": "X = 1\n"}) == [ALWAYS, "tests/test_fl.py"]


@pytest.mark.parametrize("body", [
    "import importlib\ndef f(n):\n    return importlib.import_module(n)\n",
    "import importlib\ndef f(n):\n    return importlib.import_module(n.lower())\n",
    "def f(n):\n    return __import__(n)\n",
    "from importlib import import_module as im\ndef f(n):\n    return im(n)\n",
    "import importlib as il\ndef f(n):\n    return il.import_module(n)\n",
    "import runpy\ndef f(n):\n    return runpy.run_path(n)\n",
    "import importlib.util\ndef f(n):\n    return importlib.util.spec_from_file_location('m', n)\n",
    "from importlib.util import spec_from_loader as sl\ndef f(n):\n    return sl('m', n)\n",
    "import pkgutil\ndef f(p):\n    return list(pkgutil.walk_packages(p))\n"])
def test_a_dynamic_import_of_a_computed_target_reaches_every_file(repo, body):
    commit(repo, {"tensor_engine/any.py": body, "tools/helper.py": "",
                  "tests/test_any.py": "from tensor_engine import any\n" + PASS})
    assert select(repo, {"tools/helper.py": "X = 1\n"}) == ["tests/test_any.py", ALWAYS]


def test_a_directory_without_an_init_is_a_package(repo):
    dynamic = "import importlib\n\ndef f(n):\n    return importlib.import_module(f'tools.{n}')\n"
    commit(repo, {"tools/helper.py": "", "tests/test_ns.py": "from tools import helper\n" + PASS,
                  "tests/test_nsdyn.py": dynamic + PASS})
    assert select(repo, {"tools/helper.py": "X = 1\n"}) == [ALWAYS, "tests/test_ns.py", "tests/test_nsdyn.py"]


@pytest.mark.parametrize("exported, changed, expected", [
    ("__all__ = ['a']\n", "a", [ALWAYS, "tests/test_star.py"]),
    ("__all__ = ('a',)\n", "b", [ALWAYS]),
    ("__all__ = names()\n", "b", [ALWAYS, "tests/test_star.py"]),
    ("", "b", [ALWAYS, "tests/test_star.py"])])
def test_a_star_import_reaches_the_submodules_in_all(repo, exported, changed, expected):
    commit(repo, {"tensor_engine/stars/__init__.py": exported, "tensor_engine/stars/a.py": "",
                  "tensor_engine/stars/b.py": "", "tests/test_star.py": "from tensor_engine.stars import *\n" + PASS})
    assert select(repo, {f"tensor_engine/stars/{changed}.py": "X = 1\n"}) == expected


@pytest.mark.parametrize("argument", ['"tools/script.py"', '"/abs/checkout/tools/script.py"',
                                      'ROOT / "tools" / "script.py"', '"-m", "tools.script"'])
def test_a_script_named_by_a_string_is_an_edge_to_it(repo, argument):
    spawn = f"import subprocess\nsubprocess.run([{argument}])\n"
    commit(repo, {"tools/script.py": "", "tests/test_spawn.py": spawn + PASS})
    assert select(repo, {"tools/script.py": "X = 1\n"}) == [ALWAYS, "tests/test_spawn.py"]


@pytest.mark.parametrize("loaded", ["tests/conftest.py", "tests/__init__.py"])
def test_a_change_reaching_a_file_every_test_process_loads_selects_every_test(repo, loaded):
    commit(repo, {loaded: "from tensor_engine import boot\n", "tensor_engine/boot.py": ""})
    assert select(repo, {"tensor_engine/boot.py": "X = 1\n"}) == ["tests"]


def test_a_dynamic_import_selects_the_package_it_can_reach(repo):
    assert select(repo, {"tensor_engine/plugins/one.py": "Y = 1\n"}) == [ALWAYS, "tests/test_loader.py"]


def test_a_deleted_module_selects_its_old_importers(repo):
    assert select(repo, {"tensor_engine/leaf.py": None}) == [ALWAYS, "tests/test_deep.py", "tests/test_lazy.py"]


def test_an_added_module_nobody_imports_selects_only_the_dump(repo):
    assert select(repo, {"tensor_engine/new.py": "Z = 1\n"}) == [ALWAYS]


def test_a_changed_test_file_selects_itself(repo):
    assert select(repo, {"tests/test_alone.py": PASS + "\n\n" + PASS.replace("test", "test_two")}) == [
        "tests/test_alone.py", ALWAYS]


def test_untracked_files_are_changes_in_the_working_tree(repo):
    (repo / "tests" / "test_new.py").write_text(PASS)
    assert selected("HEAD", None, repo) == [ALWAYS, "tests/test_new.py"]


@pytest.mark.parametrize("name", ["data.json", "tests/conftest.py", "tests/__init__.py", "setup.py",
                                  "experiments/run.py"])
def test_a_change_the_import_graph_does_not_decide_selects_every_test(repo, name):
    assert select(repo, {name: "changed\n"}) == ["tests"]
