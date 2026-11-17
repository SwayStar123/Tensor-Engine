"""The demos' vast.ai entry point: one single-node torchrun whose ranks are job workers, one GPU each.

    torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run PHASE

Rank 0 first refuses every run unless the registered predictions are committed and equal the engine's derivation at the
training sequence (`predictions.registered`, once per commit; their SHA-256 goes to ROOT/launches.jsonl and stdout),
then restores from R2 the finished runs ROOT ($RELEASE_ROOT) lacks, uploads those R2 lacks, and writes the phase's job
list (`plan.write_jobs`). An extending phase (`plan.EXTENDING`) is relisted after each round until it lists no run this
launch has not tried. Then every rank repeatedly takes a listed job that has no final record and that no
live worker holds (an flock, released when its holder dies), trains it on its own GPU (`experiments.release.train`,
which resumes from the run's checkpoint), and uploads its config, log and final record to R2 under demos/runs/NAME/.
A job whose trainer fails is marked in ROOT/failed/ (every rank still exits 0); an upload error of any kind is printed and
left to the next launch's synchronisation. R2 is reached through R2_ENDPOINT, R2_BUCKET, R2_ACCESS_KEY_ID and
R2_SECRET_ACCESS_KEY (`tools.lean_cache.Store`), set on the instance; the trainer's environment never holds them.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # this checkout, not the editable install
from experiments import verdicts
from experiments.demos import plan, predictions
from tools.lean_cache import Store

PREFIX = "demos/runs/"
RECORDS = ("config.json", "log.jsonl", "final.json")    # final.json last: a run counts as finished once it is in
REQUEUED = 3    # the trainer's exit when it stopped early and resumes from its checkpoint
TIMEOUT = timedelta(days=7)    # a barrier waits for rank 0's setup (registration, restore) and for a round's last job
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
                except Exception as error:    # the store's errors name the object and status, never a credential
                    print(f"{name}: upload failed ({type(error).__name__}: {error}); the next launch uploads it",
                          flush=True)
            else:
                (root / "failed").mkdir(exist_ok=True)
                (root / "failed" / name).write_text(f"trainer exit code {code}\n")
                failed.append(name)
    return failed


def register(root, phase):
    """`predictions.registered` at this commit (checked once per commit: ROOT/registered/COMMIT holds its SHA-256), the
    launch logged to ROOT/launches.jsonl; `predictions.Unregistered` refuses the launch."""
    commit = subprocess.run(["git", "-C", str(predictions.HERE), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    marker = root / "registered" / commit
    predictions.clean()    # the marker stands for this commit's code only
    digest = hashlib.sha256(predictions.JSON.read_bytes()).hexdigest() if predictions.JSON.exists() else None
    if not marker.exists() or marker.read_text() != digest:
        digest = predictions.registered()
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(digest)
    record = {"time": datetime.now(timezone.utc).isoformat(), "phase": phase, "commit": commit,
              "predictions_sha256": digest}
    with (root / "launches.jsonl").open("a") as log:
        log.write(json.dumps(record) + "\n")
    print(f"registered predictions sha256 {digest} at {commit}", flush=True)


def setup(store, root, phase, tried):
    """Rank 0's round: the phase's job list (ROOT/jobs/PHASE.txt) less the jobs this launch already tried."""
    jobs, count, notes = plan.write_jobs(root, phase)
    listed = [line for line in jobs.read_text().splitlines() if line not in tried]
    jobs.write_text("".join(f"{line}\n" for line in listed))
    print("\n".join([*notes, f"{jobs}: {len(listed)} runs"]), flush=True)
    return listed


def main(phase):
    root = Path(os.environ["RELEASE_ROOT"])
    store = Store()
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    dist.init_process_group("gloo", timeout=TIMEOUT)
    status = [None]
    if rank == 0:
        (root / "runs").mkdir(parents=True, exist_ok=True)
        try:
            register(root, phase)
        except predictions.Unregistered as refused:
            status = [f"no run starts: {refused}"]
        else:
            synchronise(store, root)
    dist.broadcast_object_list(status)
    if status[0] is not None:
        print(f"rank {rank}: {status[0]}", flush=True)
        dist.destroy_process_group()
        return 1
    tried, failed = set(), []
    while True:
        listed = [None]
        if rank == 0:
            try:
                listed = [setup(store, root, phase, tried)]
            except verdicts.Pending as wait:
                listed = [f"the phase waits for runs: {wait}"]
        dist.broadcast_object_list(listed)
        if isinstance(listed[0], str):
            print(f"rank {rank}: {listed[0]}", flush=True)
            dist.destroy_process_group()
            return 1
        if not listed[0]:
            break
        tried.update(listed[0])
        failed += work(store, root, root / "jobs" / f"{phase}.txt", trainer_env(local_rank))
        if phase not in plan.EXTENDING:
            break
        dist.barrier()    # every rank's round is in before rank 0 lists the next
    dist.destroy_process_group()
    if failed:
        print(f"rank {rank}: trainer failed on {', '.join(failed)} (ROOT/failed, the run's log.jsonl)", flush=True)
    return 0    # a nonzero exit would make torchrun stop the other ranks' trainings: ROOT/failed decides


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in plan.PHASES:
        raise SystemExit(f"usage: torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run "
                         f"{{{','.join(plan.PHASES)}}}")
    raise SystemExit(main(sys.argv[1]))
