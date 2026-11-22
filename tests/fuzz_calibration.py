"""The two fuzz calibrations read different slope fits of the same seeded measurements."""
import os
import pickle
from pathlib import Path

from experiments.fuzz import gate, run
from tests import disk_cache


def _measure_kind(kind):
    trusted, samples = {}, {}
    for case in gate.case_runs([kind]):
        blocks = gate.RunSamples(case.sample_settings())
        trusted[case.name] = case.trusted_slopes(samples=blocks)
        samples[case.name] = blocks
    disk_cache.check_keyed()
    return kind, trusted, samples


def build():
    trusted, samples = {}, {}
    workers = min(2, int(os.environ.get("CORPUS_BUILD_WORKERS", "2")))
    for kind, stats, blocks in run._map(_measure_kind, gate.split()[0], workers):
        trusted.update(stats)
        samples[kind] = blocks
    return pickle.dumps({"slopes": trusted, "samples": samples})


def payload(root=None):
    experiments = (disk_cache.REPO / "experiments").rglob("*.py")  # test-select: source key only
    return disk_cache.payload("fuzz-calibration", "tests.fuzz_calibration:build",
                              sources=[*disk_cache.default_sources(), *experiments],
                              root=Path(os.environ["PREBUILD_RUN_ROOT"]) if root is None else root)


def read(root, part):
    return pickle.loads(payload(root))[part]
