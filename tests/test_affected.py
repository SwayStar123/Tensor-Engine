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
    assert select(repo, {"tensor_engine/lazy.py": "def f():\n    from tensor_engine import leaf\n    return 1\n"}) == [
        ALWAYS, "tests/test_lazy.py"]


def test_a_dynamic_import_selects_the_package_it_can_reach(repo):
    assert select(repo, {"tensor_engine/plugins/one.py": "Y = 1\n"}) == [ALWAYS, "tests/test_loader.py"]


def test_a_deleted_module_selects_its_old_importers(repo):
    assert select(repo, {"tensor_engine/leaf.py": None}) == [ALWAYS, "tests/test_deep.py", "tests/test_lazy.py"]


def test_an_added_module_nobody_imports_selects_only_the_dump(repo):
    assert select(repo, {"tensor_engine/new.py": "Z = 1\n"}) == [ALWAYS]


def test_a_changed_test_file_selects_itself(repo):
    assert select(repo, {"tests/test_alone.py": PASS + "\n\n" + PASS.replace("test", "test_two")}) == [
        "tests/test_alone.py", ALWAYS]


@pytest.mark.parametrize("name", ["data.json", "tests/conftest.py", "tests/__init__.py", "setup.py",
                                  "experiments/run.py"])
def test_a_change_the_import_graph_does_not_decide_selects_every_test(repo, name):
    assert select(repo, {name: "changed\n"}) == ["tests"]
