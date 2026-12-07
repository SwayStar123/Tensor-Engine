"""Scratch (never merged): derive every derivation-golden shard under cProfile in a process pool; per-shard wall,
byte-identity with the golden, merged hot spots. Writes results-cloud/out/."""
import cProfile
import io
import os
import pstats
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results-cloud" / "out"
sys.path.insert(0, str(REPO))


def run(name):
    from tools import behaviour_dump
    dump = behaviour_dump.derivation_shards()[name]
    prof = cProfile.Profile()
    t = time.perf_counter()
    prof.enable()
    text = dump()
    prof.disable()
    wall = time.perf_counter() - t
    prof.dump_stats(OUT / f"{name}.prof")
    golden = (behaviour_dump.DERIVATION / f"{name}.txt").read_text(encoding="utf-8")
    return name, wall, text == golden


def top(stats_files, key, n):
    s = io.StringIO()
    st = pstats.Stats(*map(str, stats_files), stream=s)
    st.sort_stats(key).print_stats(n)
    return s.getvalue()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from tools import behaviour_dump
    names = sys.argv[1:] or list(behaviour_dump.derivation_shards())
    t0 = time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get("PROF_WORKERS", os.cpu_count()))) as pool:
        rows = sorted(pool.map(run, names), key=lambda r: -r[1])
    lines = [f"cpus={os.cpu_count()} total_wall={time.perf_counter() - t0:.1f}s sum_shard={sum(r[1] for r in rows):.1f}s"]
    lines += [f"{w:8.1f}s {'SAME' if same else 'DIFF'} {n}" for n, w, same in rows]
    (OUT / "shards.txt").write_text("\n".join(lines) + "\n")
    profs = [OUT / f"{n}.prof" for n, _, _ in rows]
    (OUT / "all_tottime.txt").write_text(top(profs, "tottime", 120))
    (OUT / "all_cumtime.txt").write_text(top(profs, "cumulative", 200))
    for n, _, _ in rows[:4]:
        (OUT / f"{n}_cumtime.txt").write_text(top([OUT / f"{n}.prof"], "cumulative", 120))
    for p in profs:
        p.unlink()


if __name__ == "__main__":
    main()
