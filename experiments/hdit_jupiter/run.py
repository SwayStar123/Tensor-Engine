"""One or more single runs from config files, through the CPU sweep's `train` and run-file writer.

    python -m experiments.hdit_jupiter.run CONFIG [CONFIG ...] [--threads N]

A stage driver's task line is one GPU slot: its configs run one after the other, a run whose file exists is skipped,
and after SIGUSR1 (Slurm's warning before the time limit) no further run starts: the exit code is `REQUEUE` (3,
pack.sbatch's requeue code) if runs remain. A run killed by the limit leaves no file; the next round schedules it
again.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

import torch

from experiments import hdit_transfer as ht
from experiments.hdit_jupiter.config import RunConfig
from experiments.hdit_jupiter.stage import check_pin

REQUEUE = 3


def check_file(path: Path, text: str) -> None:
    """Refuse a results file that is missing or differs (written once by `stage init`; slots only read it, since
    concurrent rewrites of one file race)."""
    if not path.exists():
        raise ValueError(f"{path} is missing: run `stage init` first")
    if path.read_text() != text:
        raise ValueError(f"{path} differs from this run's:\n{text}")


def execute(configs: list[RunConfig], stopped=lambda: False) -> int:
    """Run the configs (one results directory and protocol); 0 when all are done, `REQUEUE` when stopped first."""
    first = configs[0]
    out, p = Path(first.out), first.run_protocol
    if any((c.out, c.protocol, c.data) != (first.out, first.protocol, first.data) for c in configs):
        raise ValueError("the configs of one slot must share their results directory, protocol and data")
    tree = check_pin(out)
    check_file(out / "protocol.json", json.dumps(first.protocol, indent=1))
    derived = ht.derive_engine(p) if any(c.arm == "engine" for c in configs) else ht.Derived({}, {}, "")
    if derived.report:
        check_file(out / "engine.txt", derived.report)
    for config in configs:
        if ht.run_path(out, config.point).exists():
            continue
        if stopped():
            return REQUEUE
        if p.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        _, record = ht._execute((p, config.data, derived.rules, derived.factors, str(out), config.point, tree))
        peak = f", peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB" if p.device.startswith("cuda") else ""
        print(f"{config.name}: val={record['val']} test={record['test']} ({record['seconds']:.0f} s{peak})", flush=True)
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
