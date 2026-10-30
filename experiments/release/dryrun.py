"""End-to-end CPU dry run of the JUPITER pipeline through its real entry points at tiny sizes, offline after download.

``python -m experiments.release.dryrun --root DIR`` (DIR is new, empty, or an earlier dry-run root, which is cleared) writes ``DIR/dryrun.json`` and exits 1 when a
stage does not behave as the protocol requires. The gpt2 tokenizer cannot be fetched offline, so `preprocess
tokenize --tokenizer gpt2` runs on a byte-level BPE stand-in trained on the synthetic corpus; the runs train on the
`bytes` tokenization that the smoke configs name (``data/bytes``).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest import mock
import uuid

import numpy as np

from . import advance, collect, preprocess, sweep, train

REPO = Path(__file__).parents[2]
FILES = 2    # `download --files`: the hub tree below also holds a third 100BT file and a 10BT one that must be skipped
DOCUMENTS = {"train": 80, "val": 12, "test": 12}    # ~360 bytes each, over the selected files
STEPS = 12    # DeepSeek takes ~1 s per smoke step on one CPU thread; the smoke phase plans 60
KILL_AFTER = 11    # a logged step; the hard-kill run checkpoints on its timer every step, so step 10 is on disk
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)    # Windows has no SIGKILL; os.kill terminates with any signal
KILLED = -KILL if os.name == "posix" else KILL    # the killed child's exit code
TINY_LRS = 3    # the central learning rates of one tiny-landscape curve per architecture (the full matrix is 126 runs)


@contextmanager
def offline():
    """Refuse every internet connection; local sockets stay usable (multiprocessing may need them)."""
    originals = {name: getattr(socket.socket, name) for name in ("connect", "connect_ex")}

    def guard(name):
        def refuse(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                raise ConnectionRefusedError(f"dry run is offline: refused {name} to {address}")
            return originals[name](sock, address)
        return refuse

    with mock.patch.dict(os.environ, HF_HUB_OFFLINE="1"):
        for name in originals:
            setattr(socket.socket, name, guard(name))
        try:
            yield
        finally:
            for name, method in originals.items():
                setattr(socket.socket, name, method)


class _Hub:
    """The huggingface_hub calls of `preprocess download`, served from ``remote/<repo>/<file>``."""

    def __init__(self, remote):
        self.remote = remote

    def get_paths_info(self, repo, paths, repo_type=None):
        files = [self.remote / repo / path for path in paths]
        return [SimpleNamespace(path=path, size=file.stat().st_size, lfs=SimpleNamespace(sha256=preprocess._sha256(file)))
                for path, file in zip(paths, files)]

    def list_repo_files(self, repo, repo_type=None):
        base = self.remote / repo
        return sorted(path.relative_to(base).as_posix() for path in base.rglob("*") if path.is_file())

    def download(self, repo, filename, repo_type=None, local_dir=None):
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.remote / repo / filename, target)
        return str(target)


def _documents(rng, counts):
    """FineWeb-Edu-shaped rows whose ids land in each split ``counts[split]`` times."""
    words = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), rng.integers(2, 9))) for _ in range(300)]
    rows, left, index = [], dict(counts), 0
    while any(left.values()):
        ident = f"<urn:uuid:{uuid.UUID(int=index, version=4)}>"
        index += 1
        split = preprocess._split(ident)
        if not left[split]:
            continue
        left[split] -= 1
        text = " ".join(rng.choice(words, 60)) + "."
        rows.append({
            "text": text, "id": ident, "dump": "CC-MAIN-2024-10", "url": f"https://example.org/{index}",
            "file_path": "s3://commoncrawl/synthetic.warc.gz", "language": "en", "language_score": 0.95,
            "token_count": len(text) // 4, "score": 3.5, "int_score": 4,
        })
    return rows


def _write_hub(remote):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    rng = np.random.default_rng(0)
    dataset = remote / preprocess.DATASET
    texts = []
    for name in ("sample/100BT/000_00000", "sample/100BT/001_00000", "sample/100BT/002_00000", "sample/10BT/000_00000"):
        rows = _documents(rng, {split: count // FILES for split, count in DOCUMENTS.items()})
        texts += [row["text"] for row in rows]
        path = dataset / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.train_from_iterator(
        texts, trainers.BpeTrainer(vocab_size=512, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    )
    (remote / "openai-community/gpt2").mkdir(parents=True)
    tokenizer.save(str(remote / "openai-community/gpt2/tokenizer.json"))
    (remote / "openai-community/gpt2/model.safetensors").write_bytes(b"reference checkpoint stand-in")


def prepare(root):
    """Download from a local hub, then tokenize and verify offline; returns {tokenizer: verified}."""
    _write_hub(root / "hub")
    hub = _Hub(root / "hub")
    with mock.patch.multiple("huggingface_hub", HfApi=lambda: hub, hf_hub_download=hub.download):
        preprocess.main(["download", "--out", str(root / "source"), "--files", str(FILES)])
    verified = {}
    with offline():
        for tokenizer in ("bytes", "gpt2"):
            data = root / "data" / tokenizer
            preprocess.main([
                "tokenize", "--src", str(root / "source"), "--out", str(data), "--tokenizer", tokenizer,
                "--workers", "2", "--shard-tokens", "16384", "--batch-documents", "16",
            ])
            verified[tokenizer] = preprocess.main(["verify", "--data", str(data)]) == 0
    return verified


def _generated(root, phase):
    """The configs `sweep` writes for one Stage 1a phase, as `stage1a.sh` generates them."""
    sweep.main(["--variant", "small", "--stage", "smoke", "--phase", phase])
    lists = sorted((root / "configs" / "small").glob(f"smoke-{phase}-n*.list"))
    return [json.loads(Path(path).read_text()) for listed in lists for path in listed.read_text().split()]


def _shrunk(config, smoke, keep):
    """``config`` at the smallest smoke shape of its arm and architecture and ``STEPS`` steps, keeping its fields
    ``keep``."""
    base = min((c for c in smoke if c["arch"] == config["arch"] and c["arm"] == config["arm"]), key=lambda c: c["width"])
    return {**base, **{key: config[key] for key in keep}, "tokens": STEPS * base["batch_seqs"] * base["seq"]}


def _write(root, config):
    path = root / "configs" / "dryrun" / f"{config['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    return path


def _killed_trainer(path, step):
    """Child process: the real trainer, SIGKILLed right after it logs the train record of ``step``."""
    log = train._log

    def log_then_die(target, record):
        log(target, record)
        if record["kind"] == "train" and record["step"] == step:
            os.kill(os.getpid(), KILL)

    train._log = log_then_die
    train.main(path)


def _subprocess(root, *command):
    env = {**os.environ, "RELEASE_ROOT": str(root), "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, *command], cwd=REPO, env=env).returncode


def records(root, name):
    """The records gate 1a.3 compares: train and eval events restricted to `collect.RESUME_KEYS`."""
    return collect._resume_records({"path": root / "runs" / name})


def hard_kill(root, config):
    """SIGKILL ``config`` after a timer checkpoint, requeue it through the CLI; returns the two exit codes."""
    path = _write(root, config)
    code = f"import sys; from experiments.release.dryrun import _killed_trainer; _killed_trainer(sys.argv[1], {KILL_AFTER})"
    killed = _subprocess(root, "-c", code, str(path))
    return killed, _subprocess(root, "-m", "experiments.release.train", str(path))


def _gates(output):
    rows = (output / "summary.md").read_text().splitlines()
    return {row.split(" | ")[0].removeprefix("| "): row.split("**")[1] for row in rows if "**" in row}


MARKER = ".dryrun-root"


def _fresh_root(root):
    """Create ``root`` empty; a non-empty one is cleared only when an earlier dry run marked it as its own."""
    if root.exists() and any(root.iterdir()):
        if not (root / MARKER).is_file():
            raise ValueError(f"dry-run root {root} is not empty and was not created by a dry run: "
                             "pass a new or empty directory (nothing is deleted from it)")
        for child in root.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).touch()


def run(root):
    root = Path(root)
    _fresh_root(root)
    os.environ["RELEASE_ROOT"] = str(root)
    started = time.monotonic()
    report = {"data": prepare(root)}
    with offline():
        smoke = _generated(root, "smoke")
        tiny = _generated(root, "tiny")
        resume = _generated(root, "gpuresume")
        exits = {}
        smallest = min(config["width"] for config in smoke)
        runs = [_shrunk(config, smoke, ("name",)) for config in smoke if config["width"] == smallest]
        narrowest = min(config["width"] for config in tiny)
        for arch in ("llama", "deepseek"):
            curve = [c for c in tiny if c["arch"] == arch and c["arm"] == "engine" and c["width"] == narrowest]
            middle = len(curve) // 2
            for config in curve[middle - TINY_LRS // 2 : middle + TINY_LRS // 2 + 1]:
                runs.append(_shrunk(config, smoke, ("name", "width", "depth", "log2_lr")))
        resume = [
            {**_shrunk(config, smoke, ("name", "deterministic")), "stop_at_step": STEPS // 2 if config["stop_at_step"] else None}
            for config in resume
        ]
        for config in runs + resume:
            path = _write(root, config)
            exits[config["name"]] = [train.main(path) for _ in range(2 if config["stop_at_step"] else 1)]
        # the SP arm: resuming is arm-independent, and the child processes skip the engine derivation (minutes for
        # DeepSeek on CPU); gate 1a.3's stop pairs resume the engine arm
        report["resume"] = {}
        for full in (config for config in runs if config["arm"] == "sp"):
            killed = {**full, "name": f"dryrun-kill-{full['arch']}", "ckpt_minutes": 1e-9}    # a timer checkpoint each step
            exits[killed["name"]] = list(hard_kill(root, killed))
            report["resume"][full["arch"]] = records(root, killed["name"]) == records(root, full["name"])
        report["exits"] = exits
        plan = io.StringIO()
        with redirect_stdout(plan):
            advance.main(["--variant", "small", "--root", str(root)])
        report["advance"] = json.loads(plan.getvalue())
        report["gates"] = {stage: _gates(collect.collect(stage, root)) for stage in ("1a", "1b", "2")}
    report["seconds"] = time.monotonic() - started
    (root / "dryrun.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def passed(report):
    """Everything a dry run can show on CPU: verified data, the expected exit codes, exact resumes, a plan."""
    expected = {
        name: [KILLED, 0] if name.startswith("dryrun-kill-") else [3, 0] if name.endswith("-stop") else [0]
        for name in report["exits"]
    }
    return (
        all(report["data"].values())
        and report["exits"] == expected
        and all(report["resume"].values())
        and report["gates"]["1a"]["1a.3 GPU resume"] == "PASS"
        and report["advance"]["state"] == "submit"
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    import torch

    torch.set_num_threads(1)    # tiny models: one intra-op thread, and no oversubscription on a shared machine
    report = run(args.root)
    print(json.dumps({key: report[key] for key in ("data", "resume", "advance", "gates", "seconds")}, indent=2))
    return 0 if passed(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
