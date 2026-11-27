"""One or more single runs from config files, through the CPU sweep's `train` and run-file writer.

    python -m experiments.hdit_jupiter.run CONFIG [CONFIG ...] [--threads N]

A stage driver's task line is one GPU slot: its configs run one after the other and a run whose file exists is
skipped. Runs are not checkpointed. After SIGUSR1 (Slurm's warning, 600 s before the limit) no further run starts:
the exit code is `REQUEUE` (3, pack.sbatch's requeue code) if runs remain, and the requeued element resumes at run
granularity. A run killed by the limit leaves no file; the next round schedules it again.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import NamedTuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # this checkout, not the editable install

from experiments import hdit_transfer as ht
from experiments.hdit_jupiter import pin
from experiments.hdit_jupiter.config import RunConfig

REQUEUE = 3
EXECUTIONS, STOPS = "executions.jsonl", "stops.jsonl"      # per-results-directory logs the smoke gates read


class Slot(NamedTuple):
    out: Path
    protocol: ht.Protocol
    tree: str                   # the pinned engine tree, carried by every job
    derived: ht.Derived


def open_slot(configs: list[RunConfig]) -> Slot:
    """Check the configs share one results directory, protocol and data, that this checkout is the pinned tree and
    that the directory's protocol.json, engine.txt and refused.json equal this process's (the derivation runs here
    too)."""
    first = configs[0]
    if any((c.out, c.protocol, c.data) != (first.out, first.protocol, first.data) for c in configs):
        raise ValueError("the configs of one slot must share their results directory, protocol and data")
    out, p = Path(first.out), first.run_protocol
    tree = pin.check(out)
    ht.write_once(out / "protocol.json", json.dumps(asdict(p), indent=1))
    derived = ht.derive_engine(p) if any(c.arm == "engine" for c in configs) else ht.Derived({}, {}, {}, "")
    if derived.report:
        ht.write_once(out / "engine.txt", derived.report)
        ht.write_once(out / "refused.json", ht.refused_text(derived.refused))
    return Slot(out, p, tree, derived)


def log(out: Path, name: str, entry: dict) -> None:
    with (out / name).open("a") as f:
        f.write(json.dumps(entry) + "\n")


def execute(configs: list[RunConfig], stopped=lambda: False) -> int:
    """Run the configs; 0 when all are done, `REQUEUE` when stopped with runs left."""
    out, p, tree, derived = open_slot(configs)
    cuda = p.device.startswith("cuda")
    for i, config in enumerate(configs):
        if ht.run_path(out, config.point).exists():
            continue
        if stopped():
            log(out, STOPS, {"remaining": sum(not ht.run_path(out, c.point).exists() for c in configs[i:])})
            return REQUEUE
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        start = time.time()
        _, record = ht.execute_job((p, config.data, derived.rules, derived.factors, derived.branches, str(out), config.point, tree))
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None
        log(out, EXECUTIONS, {"name": config.name, "seconds": time.time() - start, "peak_gib": peak})
        print(f"{config.name}: val={record['val']} test={record['test']} ({record['seconds']:.0f} s, "
              f"peak GiB {peak})", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--threads", type=int, default=8, help="CPU threads of this process (batch generation)")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    flag = []
    signal.signal(signal.SIGUSR1, lambda *_: flag.append(1))
    return execute([RunConfig.load(path) for path in args.configs], lambda: bool(flag))


if __name__ == "__main__":
    sys.exit(main())
