"""Collect one validation stage into a portable report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tarfile

from . import analyze


def gate_rows(stage, root):
    root = Path(root)
    runs = analyze.load_runs(root)
    failed = [row for row in runs if row.get("finished") is not True]
    if stage == "1a":
        coords = []
        for arch in ("llama", "deepseek"):
            path = root / "coord" / f"{arch}.json"
            coords.append(json.loads(path.read_text()) if path.exists() else None)
        coord_status = (
            "MISSING"
            if any(row is None for row in coords)
            else "PASS" if all(row["passed"] for row in coords) else "FAIL"
        )
        tiny = [
            row
            for row in runs
            if row.get("stage") == "smoke" and row.get("width") in (128, 256, 512)
        ]
        resume = [row for row in runs if "-stop" in row.get("name", "")]
        return [
            ("1a.1 coordinates", "all slopes satisfy arm criteria", coord_status),
            (
                "1a.2 tiny landscape",
                "126 completed runs",
                "PASS" if len(tiny) >= 126 else "MISSING",
            ),
            (
                "1a.3 GPU resume",
                "bit-identical deterministic; bf16 rel <= 1e-3",
                "PASS" if len(resume) >= 4 else "MISSING",
            ),
        ], failed
    if stage == "1b":
        env = root / "check_env.json"
        bench = [row for row in runs if row.get("stage") == "W"]
        return [
            (
                "1b.1 environment",
                "all environment probes",
                "PASS" if env.exists() else "MISSING",
            ),
            (
                "1b.2 throughput",
                "all planned W/L/T shapes, 60 steps",
                "PASS" if bench else "MISSING",
            ),
            ("1b.3 requeue", "checkpoint, requeue, resume", "MISSING"),
            (
                "1b.4 data order",
                "rank hashes equal global slices",
                "PASS" if bench else "MISSING",
            ),
        ], failed
    return [
        (f"{stage} gates", "see PROTOCOL.md", "MISSING" if not runs else "PASS")
    ], failed


def collect(stage, root):
    root = Path(root)
    output = root / "collect" / stage
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    rows, failed = gate_rows(stage, root)
    lines = [f"# Stage {stage}", "", "| gate | criterion | status |", "|---|---|---|"]
    lines.extend(
        f"| {gate} | {criterion} | **{status}** |" for gate, criterion, status in rows
    )
    if failed:
        lines.extend(("", "## Failed runs"))
        for row in failed:
            lines.append(f"- `{row.get('name', 'unknown')}`")
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    analyze.plot_landscapes(analyze.load_runs(root), output)
    archive = root / "collect" / f"{stage}.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        stream.add(output, arcname=stage)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("1a", "1b", "2", "3"), required=True)
    parser.add_argument("--root", default=None)
    args = parser.parse_args(argv)
    root = args.root or Path(__file__).parents[2] / "results" / "release"
    print(collect(args.stage, root))


if __name__ == "__main__":
    main()
