"""Throwaway measurement plugin (branch cl-speed-probe, never merged): `-p tests.timing_probe` writes PROBE_TIMES.json
with the seconds per file and time class (as conftest's FileTimes sums them), which classes ran, the failures, the
per-test seconds of files above 300 s and the wall time, whatever the run's outcome."""
import json
import time
from pathlib import Path

import pytest

from tests.prebuild import file_of

OUT = Path(__file__).parent.parent / "PROBE_TIMES.json"


def time_class(keywords):
    return "lean" if "lean" in keywords else "slow" if "slow" in keywords else "fast"


class Probe:
    def __init__(self):
        self.start = time.time()
        self.seconds, self.tests, self.ran, self.failed, self.files = {}, {}, set(), [], set()
        self.collected, self.torn = set(), set()

    @pytest.hookimpl(optionalhook=True)
    def pytest_xdist_node_collection_finished(self, node, ids):
        self.files.update(file_of(nodeid) for nodeid in ids)
        self.collected.update(ids)

    def pytest_collection_finish(self, session):
        self.files.update(file_of(item.nodeid) for item in session.items)
        self.collected.update(item.nodeid for item in session.items)

    def pytest_runtest_logreport(self, report):
        file, kind = file_of(report.nodeid), time_class(report.keywords)
        classes = self.seconds.setdefault(file, {})
        classes[kind] = classes.get(kind, 0.0) + report.duration
        self.tests[report.nodeid] = self.tests.get(report.nodeid, 0.0) + report.duration
        if report.when == "call" and (report.outcome != "skipped" or hasattr(report, "wasxfail")):
            self.ran.add(f"{file}|{kind}")
        if report.failed:
            self.failed.append([report.nodeid, report.when])
        if report.when == "teardown":
            self.torn.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        big = {file for file, classes in self.seconds.items() if sum(classes.values()) > 300}
        OUT.write_text(json.dumps({
            "exitstatus": int(exitstatus), "wall_s": round(time.time() - self.start, 1),
            "selected_files": sorted(self.files),
            "seconds": {file: {k: round(v, 2) for k, v in c.items()} for file, c in sorted(self.seconds.items())},
            "ran": sorted(self.ran), "failed": self.failed,
            "complete_files": sorted(self.files - {file_of(nodeid) for nodeid in self.collected - self.torn}),
            "tests": {nodeid: round(s, 2) for nodeid, s in sorted(self.tests.items()) if file_of(nodeid) in big},
        }, indent=0) + "\n")


def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(Probe(), "timing probe")
