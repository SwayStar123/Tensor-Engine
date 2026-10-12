"""Record repository files used by each pytest test file (Python 3.12+)."""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Iterator

import pytest


_ENV = "TENSOR_ENGINE_DEPENDENCY_MAP"
_MONITORING_ID = 5
_recorder: "DependencyRecorder | None" = None
_finished = False
_original_import = builtins.__import__
_original_import_module = importlib.import_module


class DependencyRecorder:
    def __init__(self, config: pytest.Config, destination: Path) -> None:
        self.root = Path.cwd().resolve()
        self.destination = destination.resolve()
        self.worker = getattr(config, "workerinput", {}).get("workerid") or os.environ.get(
            "PYTEST_XDIST_WORKER"
        )
        self.distributed = bool(getattr(config.option, "numprocesses", 0))
        self.dependencies: dict[str, set[str]] = {}
        self.suite_dependencies: set[str] = set()
        self.collected: set[str] = set()
        self.selected_items: set[str] = set()
        self.run_items: set[str] = set()
        self.unselectable_tests: set[str] = set()
        self.suite_unselectable = False
        self.suite_active = False
        self.incomplete_reasons = self._active_filters(config)
        self.active: str | None = None
        self.tracked = set(
            subprocess.check_output(
                ["git", "ls-files", "-z"], cwd=self.root
            ).decode().rstrip("\0").split("\0")
        )
        self.revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.root, text=True
        ).strip()
        if self._tracked_tree_dirty():
            self.incomplete_reasons.add("tracked files were dirty when recording started")

    def _tracked_tree_dirty(self) -> bool:
        return bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=self.root,
                text=True,
            ).strip()
        )

    @staticmethod
    def _active_filters(config: pytest.Config) -> set[str]:
        options = config.option
        reasons = set()
        for name, label in (
            ("keyword", "-k"),
            ("markexpr", "-m"),
            ("deselect", "--deselect"),
            ("lf", "--lf"),
            ("collectonly", "--collect-only"),
        ):
            if getattr(options, name, None):
                reasons.add(f"{label} was active")
        return reasons

    def relative(self, value: object) -> str | None:
        if not isinstance(value, (str, bytes, os.PathLike)):
            return None
        try:
            path = Path(os.path.abspath(os.fsdecode(value)))
            relative = path.relative_to(self.root).as_posix()
        except (OSError, ValueError):
            return None
        return relative

    def add(self, value: object, test_file: str | None = None) -> None:
        test_file = test_file or self.active
        relative = self.relative(value)
        if relative not in self.tracked:
            return
        if test_file is None:
            self.suite_dependencies.add(relative)
        else:
            self.dependencies.setdefault(test_file, set()).add(relative)

    def test_file(self, path: object) -> str | None:
        relative = self.relative(path)
        if relative is None or not Path(relative).name.startswith("test_"):
            return None
        return relative

    def part_path(self) -> Path:
        if self.worker is None:
            return self.destination
        return self.destination.with_name(f"{self.destination.name}.{self.worker}.part")

    def add_module_closures(self) -> None:
        modules = [module for module in sys.modules.values() if isinstance(module, ModuleType)]
        by_name = {module.__name__: module for module in modules}
        by_file = {
            relative: module
            for module in modules
            if (relative := self.relative(getattr(module, "__file__", None))) is not None
        }
        graph: dict[ModuleType, set[ModuleType]] = {}
        for module in by_file.values():
            references: set[ModuleType] = set()
            for value in vars(module).values():
                if isinstance(value, ModuleType):
                    references.add(value)
                owner = getattr(value, "__module__", None)
                if owner in by_name:
                    references.add(by_name[owner])
            graph[module] = references

        for test_file in self.collected:
            test_path = Path(test_file)
            conftests = {
                path.as_posix()
                for parent in (test_path.parent, *test_path.parents)
                if (path := parent / "conftest.py").as_posix() in by_file
            }
            pending = [by_file[path] for path in {test_file, *conftests} if path in by_file]
            seen: set[ModuleType] = set()
            while pending:
                module = pending.pop()
                if module in seen:
                    continue
                seen.add(module)
                self.add(getattr(module, "__file__", None), test_file)
                pending.extend(graph.get(module, set()) - seen)

    def payload(self, exitstatus: int, check_runs: bool = True) -> dict[str, object]:
        reasons = set(self.incomplete_reasons)
        if self._tracked_tree_dirty():
            reasons.add("tracked files were dirty when recording finished")
        if check_runs and self.selected_items - self.run_items:
            reasons.add("not every selected test item ran")
        if exitstatus == pytest.ExitCode.INTERRUPTED:
            reasons.add("test run was interrupted")
        return {
            "revision": self.revision,
            "exit_status": exitstatus,
            "incomplete_reasons": sorted(reasons),
            "selected_items": sorted(self.selected_items),
            "run_items": sorted(self.run_items),
            "unselectable_tests": sorted(self.unselectable_tests),
            "collected_tests": sorted(self.collected),
            "dependencies": {
                key: sorted(values | self.suite_dependencies)
                for key, values in sorted(self.dependencies.items())
            },
        }

    def write(self, exitstatus: int, check_runs: bool = True) -> None:
        path = self.part_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(self.payload(exitstatus, check_runs), indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def merge_parts(self, exitstatus: int) -> None:
        pattern = f"{self.destination.name}.*.part"
        for path in self.destination.parent.glob(pattern):
            contents = json.loads(path.read_text(encoding="utf-8"))
            self.collected.update(contents["collected_tests"])
            self.selected_items.update(contents["selected_items"])
            self.run_items.update(contents["run_items"])
            self.unselectable_tests.update(contents["unselectable_tests"])
            self.incomplete_reasons.update(contents["incomplete_reasons"])
            for test_file, dependencies in contents["dependencies"].items():
                self.dependencies.setdefault(test_file, set()).update(dependencies)
            exitstatus = exitstatus or contents["exit_status"]
            path.unlink()
        self.write(exitstatus)


def _audit(event: str, args: tuple[object, ...]) -> None:
    if _recorder is None:
        return
    if event in {
        "os.exec",
        "os.fork",
        "os.forkpty",
        "os.posix_spawn",
        "os.system",
        "pty.spawn",
        "subprocess.Popen",
    }:
        if _recorder.active is not None:
            _recorder.unselectable_tests.add(_recorder.active)
        elif _recorder.suite_active:
            _recorder.suite_unselectable = True
    if not args:
        return
    if event == "open":
        _recorder.add(args[0])
    elif event == "import" and isinstance(args[0], str):
        module = sys.modules.get(args[0])
        _recorder.add(getattr(module, "__file__", None))


def _python_start(code: object, instruction_offset: int) -> None:
    if _recorder is not None:
        _recorder.add(getattr(code, "co_filename", None))


def _monitor(enabled: bool) -> None:
    if not hasattr(sys, "monitoring"):
        raise RuntimeError("dependency recording requires sys.monitoring")
    events = sys.monitoring.events.PY_START if enabled else 0
    sys.monitoring.set_events(_MONITORING_ID, events)


def _import(
    name: str,
    globals: dict[str, object] | None = None,
    locals: dict[str, object] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> object:
    result = _original_import(name, globals, locals, fromlist, level)
    if _recorder is not None:
        module = sys.modules.get(name)
        _recorder.add(getattr(module, "__file__", None))
    return result


def _import_module(name: str, package: str | None = None) -> ModuleType:
    result = _original_import_module(name, package)
    if _recorder is not None:
        absolute = importlib.util.resolve_name(name, package) if name.startswith(".") else name
        module = sys.modules.get(absolute, result)
        _recorder.add(getattr(module, "__file__", None))
    return result


def _start(config: pytest.Config) -> None:
    global _recorder
    if not os.environ.get(_ENV):
        return
    if _recorder is not None:
        if _finished:
            raise pytest.UsageError(
                "dependency recording cannot run twice in one Python process"
            )
        return
    if not hasattr(sys, "monitoring"):
        raise pytest.UsageError("dependency recording requires Python 3.12 or newer")
    value = os.environ[_ENV]
    _recorder = DependencyRecorder(config, Path(value))
    builtins.__import__ = _import
    importlib.import_module = _import_module
    sys.addaudithook(_audit)
    sys.monitoring.use_tool_id(_MONITORING_ID, "tensor-engine dependencies")
    sys.monitoring.register_callback(
        _MONITORING_ID, sys.monitoring.events.PY_START, _python_start
    )
    if _recorder.worker is None:
        pattern = f"{_recorder.destination.name}.*.part"
        for path in _recorder.destination.parent.glob(pattern):
            path.unlink()
        _recorder.destination.unlink(missing_ok=True)


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    _start(early_config)


def pytest_configure(config: pytest.Config) -> None:
    _start(config)
    if _recorder is not None:
        _recorder.worker = getattr(config, "workerinput", {}).get(
            "workerid", _recorder.worker
        )
        _recorder.distributed = bool(getattr(config.option, "numprocesses", 0))
        _recorder.incomplete_reasons.update(_recorder._active_filters(config))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    if _recorder is None:
        yield
        return
    test_file = _recorder.test_file(item.path)
    previous = _recorder.active
    _recorder.run_items.add(item.nodeid)
    _recorder.active = test_file
    _monitor(True)
    try:
        yield
    finally:
        _monitor(False)
        if test_file is not None:
            _recorder.collected.add(test_file)
            _recorder.add(item.path, test_file)
        _recorder.active = previous


def pytest_collection_finish(session: pytest.Session) -> None:
    if _recorder is not None:
        _recorder.selected_items.update(item.nodeid for item in session.items)


def pytest_deselected(items: list[pytest.Item]) -> None:
    if _recorder is not None and items:
        _recorder.incomplete_reasons.add("pytest deselected test items")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _recorder is None:
        return
    if _recorder.worker is not None:
        _recorder.add_module_closures()
        if _recorder.suite_unselectable:
            _recorder.unselectable_tests.update(_recorder.collected)
        _recorder.write(exitstatus, check_runs=False)
        return
    if _recorder.distributed:
        _recorder.merge_parts(exitstatus)
    else:
        _recorder.add_module_closures()
        if _recorder.suite_unselectable:
            _recorder.unselectable_tests.update(_recorder.collected)
        _recorder.write(exitstatus)


def pytest_unconfigure(config: pytest.Config) -> None:
    global _finished
    if _recorder is not None and hasattr(sys, "monitoring"):
        sys.monitoring.free_tool_id(_MONITORING_ID)
        builtins.__import__ = _original_import
        importlib.import_module = _original_import_module
        _finished = True


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(
    fixturedef: pytest.FixtureDef, request: pytest.FixtureRequest
) -> Iterator[None]:
    if _recorder is None or fixturedef.scope == "function":
        yield
        return
    previous = _recorder.active
    previous_suite = _recorder.suite_active
    _recorder.active = None
    _recorder.suite_active = True
    try:
        yield
    finally:
        _recorder.active = previous
        _recorder.suite_active = previous_suite


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[None]:
    if _recorder is None:
        yield
        return
    test_file = _recorder.test_file(getattr(collector, "path", None))
    if test_file is None:
        yield
        return
    previous = _recorder.active
    _recorder.active = test_file
    _monitor(True)
    try:
        yield
    finally:
        _monitor(False)
        _recorder.collected.add(test_file)
        _recorder.add(collector.path, test_file)
        _recorder.active = previous
