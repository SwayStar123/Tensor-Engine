"""Shared inputs and helpers for the release coordinate checks."""

import argparse
import json
import pytest
from experiments.release import coord
from tensor_engine.validate import Check


_CHECKS = {"width": [Check("forward", "ok", 0.0, 0.0, 0.0002, 2)]}    # one powered check within the band


def _coord_args(**changes):
    values = dict(arch="llama", log2_lr=-8, steps=2, seeds=1, device="cpu", out=None)
    return argparse.Namespace(**{**values, **changes})


def _invoke_coord(tmp_path, widths, steps, seeding, **patches):
    """coord.main on llama (CPU) with ``patches`` on coord and the ``seeding`` flags; (exit code, output path)."""
    out = tmp_path / "coord.json"
    args = ["--arch", "llama", "--widths", widths, "--steps", str(steps), "--out", str(out), "--device", "cpu",
            *seeding]
    with pytest.MonkeyPatch.context() as patch:
        for name, value in {"LOOKS_PENDING": (), **patches}.items():    # looks registered unless a test says otherwise
            patch.setattr(coord, name, value)
        # Allow the tests' own widths and seeds.
        patch.setattr(coord.design, "refusal", lambda *refused, **options: None)
        patch.setattr("sys.argv", ["coord", *args])
        return coord.main(), out


def _run_coord(tmp_path, widths, steps, seeds=1, selector=False, gate=False, skip_conformance=False, **patches):
    """Run the selector, gate or diagnostic with the requested seeding, with
    module_conformance skipped if ``skip_conformance``; (exit code, JSON)."""
    seeding = ["--selector"] if selector else ["--gate"] if gate else ["--seeds", str(seeds)]
    seeding += ["--skip-conformance"] * skip_conformance
    code, out = _invoke_coord(tmp_path, widths, steps, seeding, **patches)
    return code, json.loads(out.read_text(encoding="utf-8"))


def _seeds(value, rng):
    """Three seeds of ``value`` with 1% multiplicative noise (the measured seed spread is 0.2-2%)."""
    return [value * (1 + 0.01 * rng.standard_normal()) for _ in range(3)]
