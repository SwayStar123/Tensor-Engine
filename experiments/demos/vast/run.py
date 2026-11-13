"""The demos' vast.ai entry point: one single-node torchrun whose ranks are job workers, one GPU each.

    torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run PHASE

Rank 0 first restores from R2 the finished runs ROOT ($RELEASE_ROOT) lacks, uploads those R2 lacks, and writes the
phase's job list (`plan.write_jobs`). Then every rank repeatedly takes a listed job that has no final record and that no
live worker holds (an flock, released when its holder dies), trains it on its own GPU (`experiments.release.train`,
which resumes from the run's checkpoint), and uploads its config, log and final record to R2 under demos/runs/NAME/.
A job whose trainer fails is marked in ROOT/failed/ (every rank still exits 0); an upload error is printed and left to the
next launch's synchronisation. R2 is reached through R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and
R2_SECRET_ACCESS_KEY (`tools.lean_cache.Store`), set on the instance; the trainer's environment never holds them.
"""
from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # this checkout, not the editable install
from experiments.demos import plan
from tools.lean_cache import CacheError, Store

PREFIX = "demos/runs/"
RECORDS = ("config.json", "log.jsonl", "final.json")    # final.json last: a run counts as finished once it is in
REQUEUED = 3    # the trainer's exit when it stopped early and resumes from its checkpoint
SETUP_TIMEOUT = timedelta(hours=4)    # rank 0's restore from R2 and job list, which the other ranks wait for
TORCHRUN = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "GROUP_WORLD_SIZE", "ROLE_RANK",
            "ROLE_WORLD_SIZE", "ROLE_NAME", "MASTER_ADDR", "MASTER_PORT")


def upload(store, root, name):
    for record in RECORDS:
        store.put(f"{PREFIX}{name}/{record}", (root / "runs" / name / record).read_bytes())


def synchronise(store, root):
    """Restore every run R2 holds finished and ROOT does not; upload every run ROOT holds finished and R2 does not."""
    remote = {key[len(PREFIX):].partition("/")[0] for key, *_ in store.list(PREFIX) if key.endswith("/final.json")}
    local = {path.parent.name for path in (root / "runs").glob("*/final.json")}
    for name in sorted(remote - local):
        run = root / "runs" / name
        run.mkdir(parents=True, exist_ok=True)
        for record in RECORDS:
            (run / record).write_bytes(store.get(f"{PREFIX}{name}/{record}").data)
    for name in sorted(local - remote):
        upload(store, root, name)


def trainer_env(local_rank):
    """This rank's GPU alone, without torchrun's rendezvous (each job trains single-process) or the R2 credentials."""
    env = {key: value for key, value in os.environ.items()
           if key not in TORCHRUN and not key.startswith(("TORCHELASTIC_", "R2_"))}
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    env["CUDA_VISIBLE_DEVICES"] = visible.split(",")[local_rank] if visible else str(local_rank)
    return env


def work(store, root, jobs, env):
    """Train every listed job no other worker holds; the names of those whose trainer failed."""
    import fcntl    # Linux only, as the instance; the module's other functions import anywhere
    failed = []
    (root / "locks").mkdir(exist_ok=True)
    for line in jobs.read_text().splitlines():
        config = Path(line)
        name = config.stem
        final = root / "runs" / name / "final.json"
        with (root / "locks" / f"{name}.lock").open("w") as lock:
            if final.exists():
                continue
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if final.exists():    # finished by a worker that held the lock a moment ago
                continue
            code = REQUEUED
            while code == REQUEUED:
                code = subprocess.run([sys.executable, "-m", "experiments.release.train", str(config)],
                                      env=env).returncode
            if final.exists():
                (root / "failed" / name).unlink(missing_ok=True)
                try:
                    upload(store, root, name)
                except CacheError as error:    # names the object and the status only, never a credential
                    print(f"{name}: upload failed ({error}); the next launch uploads it", flush=True)
            else:
                (root / "failed").mkdir(exist_ok=True)
                (root / "failed" / name).write_text(f"trainer exit code {code}\n")
                failed.append(name)
    return failed


def main(phase):
    root = Path(os.environ["RELEASE_ROOT"])
    store = Store()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    dist.init_process_group("gloo", timeout=SETUP_TIMEOUT)
    if rank == 0:
        (root / "runs").mkdir(parents=True, exist_ok=True)
        synchronise(store, root)
        jobs, count, notes = plan.write_jobs(root, phase)
        print("\n".join([*notes, f"{jobs}: {count} runs"]), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    failed = work(store, root, root / "jobs" / f"{phase}.txt", trainer_env(local_rank))
    if failed:
        print(f"rank {rank}: trainer failed on {', '.join(failed)} (ROOT/failed, the run's log.jsonl)", flush=True)
    return 0    # a nonzero exit would make torchrun stop the other ranks' trainings: ROOT/failed decides


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in plan.PHASES:
        raise SystemExit(f"usage: torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run "
                         f"{{{','.join(plan.PHASES)}}}")
    raise SystemExit(main(sys.argv[1]))
