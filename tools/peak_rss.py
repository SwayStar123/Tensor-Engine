"""Peak resident memory and wall time of test files, each run alone in its own pytest process.

    python tools/peak_rss.py OUT.jsonl [-m MARKEXPR] [--shard I/N] [tests/test_a.py ...]

One JSON line per file: file, seconds, peak_gb (the process tree's peak resident set, polled every 0.1 s), the pytest exit
code and its summary line. Files already in OUT are skipped, so a killed run resumes. Without files: every
tests/test_*.py, or with ``--shard I/N`` the I-th of N sets balanced by tests/file_times.json."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # this checkout, for tests.conftest


def _children():
    """pid -> child pids, from /proc."""
    tree = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                ppid = int((entry / "stat").read_text().rpartition(")")[2].split()[1])
            except OSError:
                continue
            tree.setdefault(ppid, []).append(int(entry.name))
    return tree


def tree_rss(pid):
    """The process tree's resident bytes: the sum of each process's high-water mark (VmHWM on Linux, the peak working set
    elsewhere, via psutil), so no spike between polls is missed."""
    if sys.platform != "linux":
        import psutil
        try:
            procs = [psutil.Process(pid)]
            procs += procs[0].children(recursive=True)
        except psutil.Error:        # it exited since the last poll
            return 0
        total = 0
        for proc in procs:
            try:
                info = proc.memory_info()
                total += getattr(info, "peak_wset", info.rss)
            except psutil.Error:
                pass
        return total
    tree, pending, total = _children(), [pid], 0
    while pending:
        current = pending.pop()
        pending += tree.get(current, [])
        try:
            status = Path(f"/proc/{current}/status").read_text()
        except OSError:
            continue
        total += next((int(line.split()[1]) * 1024 for line in status.splitlines() if line.startswith("VmHWM:")), 0)
    return total


def measure(file, marks, basetemp):
    cmd = [sys.executable, "-m", "pytest", "-p", "no:xdist", "-p", "no:cacheprovider", "-q", "-rfE",
           f"--basetemp={basetemp}", file]
    if marks:
        cmd[3:3] = ["-m", marks]
    start, peak = time.monotonic(), 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as run:
        lines = []
        reader = threading.Thread(target=lambda: lines.extend(run.stdout))
        reader.start()
        while run.poll() is None:
            peak = max(peak, tree_rss(run.pid))
            time.sleep(0.1)
        reader.join()
    summary = next((line.strip() for line in reversed(lines) if line.strip()), "")
    return {"file": file, "seconds": round(time.monotonic() - start, 1), "peak_gb": round(peak / 2**30, 2),
            "exit": run.returncode, "summary": summary, "tail": [line.rstrip() for line in lines[-40:]]
            if run.returncode not in (0, 5) else []}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("-m", dest="marks", default="")
    parser.add_argument("--basetemp", default=str(Path.cwd() / ".peak_rss_tmp"))
    parser.add_argument("--shard")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    if not args.files:
        args.files = sorted(p.as_posix() for p in Path("tests").glob("test_*.py"))
    if args.shard:
        index, count = map(int, args.shard.split("/"))
        from tests.conftest import class_seconds
        times = json.loads(Path("tests/file_times.json").read_text())

        def seconds(file):
            return sum(map(class_seconds, times.get(file, {"": 10.0}).values()))
        load, mine = [0.0] * count, []
        for file in sorted(args.files, key=lambda f: -seconds(f)):
            k = load.index(min(load))
            load[k] += seconds(file)
            if k == index - 1:
                mine.append(file)
        args.files = mine
    out = Path(args.out)
    done = {json.loads(line)["file"] for line in out.read_text().splitlines()} if out.exists() else set()
    for file in args.files:
        if file in done:
            continue
        row = measure(file, args.marks, args.basetemp)
        with out.open("a") as sink:
            sink.write(json.dumps(row) + "\n")
        print(f"{row['peak_gb']:6.2f} GB {row['seconds']:8.1f} s  {file}  {row['summary']}", flush=True)


if __name__ == "__main__":
    main()
