"""Record repository files used by each pytest test file."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Iterator

import pytest


_ENV = "TENSOR_ENGINE_DEPENDENCY_MAP"
_recorder: "DependencyRecorder | None" = None


class DependencyRecorder:
    def __init__(self, config: pytest.Config, destination: Path) -> None:
        self.root = Path.cwd().resolve()
        self.destination = destination.resolve()
        self.worker = getattr(config, "workerinput", {}).get("workerid")
        self.distributed = bool(getattr(config.option, "numprocesses", 0))
        self.dependencies: dict[str, set[str]] = {}
        self.active: str | None = None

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
        if test_file is not None and relative is not None:
            self.dependencies.setdefault(test_file, set()).add(relative)

    def imported_since(self, before: set[str], test_file: str) -> None:
        for name in sys.modules.keys() - before:
            module = sys.modules.get(name)
            self.add(getattr(module, "__file__", None), test_file)

    def test_file(self, path: object) -> str | None:
        relative = self.relative(path)
        if relative is None or not Path(relative).name.startswith("test_"):
            return None
        return relative

    def part_path(self) -> Path:
        if self.worker is None:
            return self.destination
        return self.destination.with_name(f"{self.destination.name}.{self.worker}.part")

    def write(self) -> None:
        path = self.part_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {key: sorted(values) for key, values in sorted(self.dependencies.items())}
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)

    def merge_parts(self) -> None:
        merged: dict[str, set[str]] = {}
        pattern = f"{self.destination.name}.*.part"
        for path in self.destination.parent.glob(pattern):
            contents = json.loads(path.read_text(encoding="utf-8"))
            for test_file, dependencies in contents.items():
                merged.setdefault(test_file, set()).update(dependencies)
            path.unlink()
        self.dependencies = merged
        self.write()


def _audit(event: str, args: tuple[object, ...]) -> None:
    if event == "open" and _recorder is not None and _recorder.active is not None and args:
        _recorder.add(args[0])


def pytest_configure(config: pytest.Config) -> None:
    global _recorder
    value = os.environ.get(_ENV)
    if not value:
        return
    _recorder = DependencyRecorder(config, Path(value))
    sys.addaudithook(_audit)
    if _recorder.worker is None:
        pattern = f"{_recorder.destination.name}.*.part"
        for path in _recorder.destination.parent.glob(pattern):
            path.unlink()
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Iterator[None]:
    if _recorder is None:
        yield
        return
    test_file = _recorder.test_file(item.path)
    before = set(sys.modules)
    previous = _recorder.active
    _recorder.active = test_file
    try:
        yield
    finally:
        if test_file is not None:
            _recorder.add(item.path, test_file)
            _recorder.imported_since(before, test_file)
        _recorder.active = previous


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    if _recorder is None:
        return
    if _recorder.worker is not None:
        _recorder.write()
        return
    # With xdist, workers finish and write their unique parts before the controller.
    if _recorder.distributed:
        _recorder.merge_parts()
    else:
        _recorder.write()


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector: pytest.Collector) -> Iterator[None]:
    if _recorder is None:
        yield
        return
    test_file = _recorder.test_file(getattr(collector, "path", None))
    if test_file is None:
        yield
        return
    before = set(sys.modules)
    previous = _recorder.active
    _recorder.active = test_file
    try:
        yield
    finally:
        _recorder.add(collector.path, test_file)
        _recorder.imported_since(before, test_file)
        _recorder.active = previous
