"""Line coverage of `tensor_engine/` per test file, to show a test-suite change loses no line.

On each checkout (same machine, same PATH, so the Lean tests skip alike), from the repo root:

    python -m tools.coverage_lines collect <out_dir> [-j 4] [--glob 'test_*.py'] [pytest args]   # lines.json
    python -m tools.coverage_lines diff <master/lines.json> <branch/lines.json>

`collect` runs every `tests/<glob>` file in its own process (coverage data of an OOM-killed or xdist run is not
reliable), merges the data and writes `{source file: executed lines}`; `diff` prints each file's lost and gained lines
and exits 1 if any file lost one.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_file(test_file: Path, out_dir: Path, pytest_args: list[str]) -> int:
    data = out_dir / "parts" / f".coverage.{test_file.stem}"
    command = [sys.executable, "-m", "coverage", "run", f"--data-file={data}", "--source=tensor_engine", "-m", "pytest",
               str(test_file.relative_to(ROOT)), "-q", "-p", "no:cacheprovider", *pytest_args]
    log = out_dir / "logs" / f"{test_file.stem}.log"
    with log.open("w", encoding="utf-8") as stream:
        return subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode


def collect(out_dir: Path, jobs: int, glob: str, pytest_args: list[str]) -> None:
    for sub in ("parts", "logs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    files = sorted((ROOT / "tests").glob(glob))
    with ThreadPoolExecutor(jobs) as pool:
        codes = list(pool.map(lambda f: run_file(f, out_dir, pytest_args), files))
    failed = [f.name for f, code in zip(files, codes) if code not in (0, 5)]
    print(f"{len(files)} files, failing (see {out_dir / 'logs'}): {failed}")
    merged = out_dir / ".coverage"
    subprocess.run([sys.executable, "-m", "coverage", "combine", f"--data-file={merged}", "--keep",
                    *map(str, sorted((out_dir / "parts").glob(".coverage.*")))], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "coverage", "json", f"--data-file={merged}", "-o", str(out_dir / "raw.json")],
                   cwd=ROOT, check=True)
    raw = json.loads((out_dir / "raw.json").read_text())["files"]
    lines = {name: sorted(entry["executed_lines"]) for name, entry in sorted(raw.items())}
    (out_dir / "lines.json").write_text(json.dumps(lines, indent=0))
    print(f"{sum(map(len, lines.values()))} executed lines in {len(lines)} files")


def diff(before: Path, after: Path) -> int:
    old, new = (json.loads(path.read_text()) for path in (before, after))
    lost = False
    for name in sorted(old.keys() | new.keys()):
        gone = sorted(set(old.get(name, ())) - set(new.get(name, ())))
        added = sorted(set(new.get(name, ())) - set(old.get(name, ())))
        if gone or added:
            print(f"{name}: lost {gone}, gained {added}")
        lost |= bool(gone)
    print(f"{sum(map(len, old.values()))} -> {sum(map(len, new.values()))} executed lines;",
          "a file lost lines" if lost else "no file lost a line")
    return int(lost)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    collector = sub.add_parser("collect")
    collector.add_argument("out_dir", type=Path)
    collector.add_argument("-j", "--jobs", type=int, default=1)
    collector.add_argument("--glob", default="test_*.py")
    comparer = sub.add_parser("diff")
    comparer.add_argument("before", type=Path)
    comparer.add_argument("after", type=Path)
    args, pytest_args = parser.parse_known_args()
    if args.command == "diff":
        return diff(args.before, args.after)
    collect(args.out_dir, args.jobs, args.glob, pytest_args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
