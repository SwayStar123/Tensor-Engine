"""Audit checked primcheck replays and inline controls."""
from __future__ import annotations

import importlib
import pickle
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import filelock
import pytest

from tests import disk_cache
from tests.lean_runner import ALLOWED_AXIOMS, FORMAL, failure, requires_lean
from tests.prebuild import RUN_NONCE, run_root
from tests.primcheck_replay import OPS, ROOT, _export, lean_build_fingerprint

GROUPS = 4
# These suite items use Lean #eval and record no checked primcheck queries.
EVAL_ONLY = (
    "tests/test_lean_differential_order_one.py::test_dyadic_and_elementary_ops_match_python",
    "tests/test_lean_differential_order_one.py::test_programs_and_their_evaluation_match_python",
    "tests/test_lean_differential_order_one.py::test_cell_enclosures_match_python",
    "tests/test_lean_differential_two_step.py::test_split_programs_jets_and_cells_match_python",
)


def _declaration(dump, name) -> dict:
    return next(d for d in dump["declarations"] if d["name"] == name)


def _fixture_export(tmp_path, coverage_build, source) -> dict:
    _, modules = coverage_build
    return _export(tmp_path, modules, "open TensorEngine.Ops PrimCheck\n" + source +
                   "\ndef main : IO Unit := mainWith run\n")


def _reachable(declarations, roots, *, proofs=False) -> set[str]:
    """Runtime references, or with `proofs` every reference; proof dependencies never earn coverage."""
    seen, pending = set(), list(roots)
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        declaration = declarations.get(name)
        if declaration and (proofs or declaration["kind"] == "definition"):
            pending.extend(set(declaration["proofBody" if proofs else "body"]) - seen)
    return seen


def checked_witnesses(dump) -> tuple[set[str], set[str], dict]:
    local_ops = set(dump["ops"])
    assert local_ops and all(name.startswith(OPS) for name in local_ops)
    declarations = {d["name"]: d for d in dump["declarations"]}
    assert len(declarations) == len(dump["declarations"]), "duplicate Lean declaration"
    assert {"main", "run"} <= declarations.keys(), "missing primcheck entry points"
    reached = _reachable(declarations, {"main"})
    assert "run" in reached, "primcheck main does not reference its dispatch"
    observations = dump["observations"]
    covered = set()
    for witness in observations["witnesses"]:
        assert [witness["query"], witness["baseline"]] in observations["baselines"]
        assert witness["baseline"] != witness["mutated"]
        assert all(answer and all(word.isdecimal() for word in answer.split())
                   for answer in (witness["baseline"], witness["mutated"]))
        assert witness["op"] in reached & local_ops
        covered.add(witness["op"])
    return local_ops, covered, declarations


def certificate_refusal(theorem, covered) -> str | None:
    equation = theorem["statement"]["equation"]
    if equation["refusal"]:
        return equation["refusal"]
    axioms = set(theorem["axioms"])
    if "sorryAx" in axioms:
        return "unfinished_proof"
    if axioms - ALLOWED_AXIOMS:
        return f"nonstandard_axioms:{sorted(axioms - ALLOWED_AXIOMS)}"
    missing = set(equation["rhs"]) - covered
    if missing:
        return f"uncovered_rhs:{sorted(missing)}"
    return None


def _coverage(dumps) -> tuple[set[str], set[str]]:
    ops, covered = set(), set()
    environments = []
    for dump in dumps:
        local_ops, witnessed, declarations = checked_witnesses(dump)
        ops.update(local_ops)
        covered.update(witnessed)
        environments.append(declarations)

    while True:
        additions = set()
        for declarations in environments:
            for theorem in declarations.values():
                statement = theorem.get("statement")
                if theorem["kind"] != "theorem" or not statement:
                    continue
                equation = statement["equation"]
                if not equation or equation["lhs"] not in ops - covered:
                    continue
                # Preserve all RHS dependencies; unknown operations must block certification.
                if certificate_refusal(theorem, covered) is None:
                    additions.add(equation["lhs"])
        if not additions:
            return ops, covered
        covered.update(additions)


def coverage_failure(dumps) -> str | None:
    """The coverage gate's failure: the executable ops of ``dumps`` without an observable witness or a certified
    composition (`_coverage`), with the replay and certificate refusals of each; None when every op is covered."""
    ops, covered = _coverage(dumps)
    missing = sorted(ops - covered)
    if not missing:
        return None
    refusals = {f"{d['name']}: {certificate_refusal(d, covered)}" for dump in dumps for d in dump["declarations"]
                if (statement := d.get("statement")) and statement["equation"]
                and statement["equation"]["lhs"] in missing}
    runtime = [str(refusal) for dump in dumps for refusal in dump["observations"]["refusals"]
               if refusal["op"] in missing]
    return ("Executable ops without an observable primcheck witness or parametric composition:\n" + "\n".join(missing)
            + "\nReplay refusals:\n" + "\n".join(runtime) + "\nCertificate refusals:\n" + "\n".join(sorted(refusals)))


def _ops_modules(formal=FORMAL) -> list[str]:
    """Inventory sources, including modules no current executable imports."""
    sources = [formal / "TensorEngine/Ops.lean", *sorted((formal / "TensorEngine/Ops").rglob("*.lean"))]
    assert all(path.is_file() for path in sources)
    return [".".join(path.relative_to(formal).with_suffix("").parts) for path in sources]


def _run_dir(config) -> Path:
    return run_root(config) / f"primcheck-{config.stash[RUN_NONCE]}"


def _build_marker(run_dir) -> Path | None:
    markers = list(run_dir.glob("built-*"))
    assert len(markers) <= 1, f"multiple primcheck build markers: {markers}"
    return markers[0] if markers else None


def _coverage_inputs() -> tuple[list[dict], list[str]]:
    config = tomllib.loads((FORMAL / "lakefile.toml").read_text(encoding="utf-8"))
    exes = [exe for exe in config["lean_exe"] if exe["name"].startswith("primcheck")]
    assert exes, "no primcheck executables registered in lakefile.toml"
    return exes, _ops_modules()


@pytest.fixture(scope="module")
def coverage_build(pytestconfig) -> tuple[list[dict], list[str]]:
    """Standalone invocations build every imported artifact before elaborating probes."""
    run_dir = _run_dir(pytestconfig)
    marker = _build_marker(run_dir)
    if marker is None:
        (FORMAL / ".lake").mkdir(exist_ok=True)
        with filelock.FileLock(FORMAL / ".lake/build.lock"):
            marker = _build_marker(run_dir)
            if marker is None:
                digest = lean_build_fingerprint()
                exes, modules = _coverage_inputs()
                proc = subprocess.run(
                    [sys.executable, str(ROOT / "tools/lean_cache.py"), "build", "TensorEngine",
                     *[exe["name"] for exe in exes], *modules], cwd=ROOT,
                    capture_output=True, text=True, encoding="utf-8", timeout=3600)
                assert proc.returncode == 0, failure(proc)
                lean_build_fingerprint(digest)
                (run_dir / f"built-{digest}").mkdir(parents=True)
                return exes, modules
    exes, modules = _coverage_inputs()
    lean_build_fingerprint(marker.name.removeprefix("built-"))
    return exes, modules


@pytest.fixture(scope="module")
def replay_group(coverage_build, primcheck_replays, pytestconfig) -> Callable[[int], list[dict]]:
    exes, modules = coverage_build
    files = sorted(ROOT.glob("tests/test_lean_differential*.py"))
    assert files
    owners = {}
    registered = {exe["name"] for exe in exes}
    for path in files:
        module = importlib.import_module(f"tests.{path.stem}")
        owner = getattr(module, "PRIMCHECK", None)
        assert owner is None or owner in registered, f"{path.name} uses unregistered executable {owner}"
        owners[path.relative_to(ROOT).as_posix()] = owner
    missing = {nodeid.partition("::")[0] for nodeid in EVAL_ONLY} - owners.keys()
    assert not missing, f"stale deselection files: {sorted(missing)}"
    # The scratch argument keys replay evidence on both the invocation and the build inputs.
    (scratch,) = _run_dir(pytestconfig).glob("built-*")
    digest = scratch.name.removeprefix("built-")
    sources = [*disk_cache.default_sources(), *files, ROOT / "tests/conftest.py", ROOT / "tools/lean_decl_deps.lean",
               *(ROOT / "tools").rglob("*.py")]

    def read(group) -> list[dict]:
        selected = exes[group::GROUPS]
        if not selected:
            return []
        names = {exe["name"] for exe in selected}
        if group == 0:
            names.add(None)  # Collect files without a runner too, including the #eval deselections.
        paths = [path for path, owner in owners.items() if owner in names]
        assert paths, f"no differential files for {selected}"
        deselect = [nodeid for nodeid in EVAL_ONLY if nodeid.partition("::")[0] in paths]
        dumps = pickle.loads(primcheck_replays((str(scratch), selected, modules, paths, deselect), sources))
        current = lean_build_fingerprint(digest)
        for dump in dumps:
            assert dump["build_fingerprint"] == current, (
                f"group {group} replay fingerprint {dump['build_fingerprint']} differs from current {current}")
        return dumps
    return read


def replay_test(group) -> Callable:
    @requires_lean
    @pytest.mark.slow
    def test_checked_replays(replay_group) -> None:
        for dump in replay_group(group):
            checked_witnesses(dump)
    return test_checked_replays
