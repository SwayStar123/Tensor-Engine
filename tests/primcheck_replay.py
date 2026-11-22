"""Run and replay one group's checked differential queries in fresh processes."""
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

from tests.child_process import REPO as ROOT

OPS = "TensorEngine.Ops."


def _probe_source(modules, source):
    extractor = (ROOT / "tools/lean_decl_deps.lean").read_text(encoding="utf-8")
    imports, implementation = extractor.split("\nopen Lean Meta\n", 1)
    return "".join(f"import {module}\n" for module in modules) + imports + "\n" + source + (
        "\nopen Lean Meta\n" + implementation)


def _export(tmp_path, modules, source="", cases=None):
    from tests.lean_runner import FORMAL, LAKE, failure

    tmp_path.mkdir(parents=True, exist_ok=True)
    probe, output = tmp_path / "probe.lean", tmp_path / "dump.json"
    probe.write_text(_probe_source(modules, source), encoding="utf-8")
    queries = tmp_path / "queries.txt"
    queries.write_text("\n".join(case["query"] for case in cases) + "\n" if cases else "probe\n",
                       encoding="utf-8")
    proc = subprocess.run([LAKE, "env", "lean", str(probe)], cwd=FORMAL,
                          env=os.environ | {"TE_PRIMCHECK_OUT": str(output), "TE_PRIMCHECK_CASES": str(queries)},
                          capture_output=True, text=True, encoding="utf-8", timeout=600)
    if proc.returncode:
        raise AssertionError(failure(proc))
    dump = json.loads(output.read_text(encoding="utf-8"))
    expected = {module for module in modules if module == "TensorEngine.Ops" or module.startswith(OPS)}
    if expected - set(dump["opsModules"]):
        raise AssertionError("Ops source modules missing from Lean inventory")
    if cases and dump["observations"]["baselines"] != [[case["query"], case["answer"]] for case in cases]:
        raise AssertionError("Replay must reproduce the compiled primcheck outputs bit for bit")
    return dump


def build_replays(scratch, exes, modules, differential, eval_only):
    tmp_path = Path(tempfile.mkdtemp(dir=scratch))
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    driver = f"""
import sys
import pytest

class CheckCollection:
    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_collection_modifyitems(self, items):
        missing = set({eval_only!r}) - {{item.nodeid for item in items}}
        if missing:
            raise pytest.UsageError(f"Stale --deselect node ids: {{sorted(missing)}}")
        return (yield)

status = pytest.main(sys.argv[1:], plugins=[CheckCollection()])
if status == 0:
    from tests.disk_cache import check_keyed
    check_keyed()
sys.exit(status)
"""
    proc = subprocess.run(  # test-select: the caller supplies the differential files collected by pytest
        [sys.executable, "-c", driver, "-q", "-n", "0", f"--basetemp={tmp_path / 'differential'}",
         *(f"--deselect={nodeid}" for nodeid in eval_only),
         *differential], cwd=ROOT,
        env=os.environ | {"TE_PRIMCHECK_CASES_DIR": str(recorded)},
        capture_output=True, text=True, encoding="utf-8", timeout=3600)
    if proc.returncode:
        from tests.lean_runner import failure
        raise AssertionError(failure(proc))
    expected = {exe["name"] for exe in exes}
    recorded_names = {path.stem for path in recorded.glob("*.jsonl")}
    if recorded_names != expected:
        raise AssertionError(f"expected checked streams {sorted(expected)}, got {sorted(recorded_names)}")
    dumps = []
    for exe in exes:
        path = recorded / f"{exe['name']}.jsonl"
        lines = dict.fromkeys(path.read_text(encoding="utf-8").splitlines())
        cases = [json.loads(line) for line in lines]
        if not cases:
            raise AssertionError(f"no checked differential queries for {exe['name']}")
        dumps.append(_export(tmp_path / exe["name"], [exe["root"], *modules], cases=cases))
    return pickle.dumps(dumps)
