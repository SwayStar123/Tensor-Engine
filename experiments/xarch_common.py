"""Cross-architecture validation: tasks, data, and every optimizer arm, shared by
`xarch_transfer` (lr transfer across width / depth) and the experiments built on it.

Tasks (models in experiments/models, traced by the frontend, never hand-built engine graphs):
  vit     ViT on CIFAR-10 from scratch (patch 4, mean pool), flip + crop augmentation;
  resnet  pre-activation ResNet on CIFAR-10 from scratch;
  lora    LoRA (rank 8, on c_attn / c_proj / c_fc / c_out) of the small GPT, base pretrained on
          TinyStories bytes (`xarch_pretrain`), fine-tuned on Python source bytes (the local
          interpreter's standard library: a domain shift, held out by file);
  gpt     the plain GPT on TinyStories bytes (used to pretrain the LoRA bases).
Data splits: train / val / test. Every constant (an lr) is selected on val; test is only
reported. CIFAR-10: val = the last 5000 training images, test = the test set.

Arms (`make_arm`). Every arm takes ``lr`` and runs 5% linear warmup then cosine to 0:
  sp       PyTorch default init, AdamW, one lr (standard parameterization);
  mup      engine rules for Adam (preset "mup"): init, per-group lr / eps (base values at the arm's ``reference``
           build); AdamW;
  hyperp   engine rules for HyperP (MuonH hidden, AdamH head, free input layers),
           `torch_optim.EngineOptimizer`; ``lr`` is the base relative step.
"""
from __future__ import annotations

import functools
import glob
import json
import math
import os
import pickle
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tensor_engine import derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.objectives import CROSS_ENTROPY, Objective
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_optim import EngineOptimizer
from experiments.models import ResNet, ViT
from experiments.models.lora import load_base, lora_gpt
from tensor_engine.model_zoo.torch_models import GPT

ROOT = Path(__file__).resolve().parents[1]

def data_root() -> Path:
    return Path(os.environ.get("TE_DATA", ROOT / "data")).expanduser()

def bases_root() -> Path:
    return Path(os.environ.get("TE_BASES", ROOT / "results" / "xarch_bases")).expanduser()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASES = bases_root()      # pretrained GPT bases for the LoRA task
PRETRAINING = "mup"                           # the preset the bases are pretrained with (`xarch_pretrain`)
TUNED = ("sp", "mup", "hyperp", "hyperp_spectral")
WARMUP = 0.05
SPHERE_EPS = 1e-12                           # base eps of the engine sphere arms (as every engine experiment)
ADAM_EPS = 1e-8                              # base eps of the Adam arms (PyTorch's default)

if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


# ----- data -----------------------------------------------------------------------------------------

class Images:
    """CIFAR-10 on the device, uint8. Splits: train (45000), val (5000, from the training set), test."""

    def __init__(self, root=None, limit: int | None = None):
        root = data_root() if root is None else root
        folder = Path(root) / "cifar-10-batches-py"
        load = lambda f: pickle.load(open(folder / f, "rb"), encoding="bytes")  # noqa: E731
        parts = [load(f"data_batch_{i}") for i in range(1, 6)]
        x = torch.tensor(np.concatenate([p[b"data"] for p in parts])).view(-1, 3, 32, 32)
        y = torch.tensor(np.concatenate([p[b"labels"] for p in parts]))
        test = load("test_batch")
        xt, yt = torch.tensor(test[b"data"]).view(-1, 3, 32, 32), torch.tensor(test[b"labels"])
        self.splits = {"train": (x[:45000], y[:45000]), "val": (x[45000:], y[45000:]), "test": (xt, yt)}
        if limit is not None:
            self.splits = {k: (a[:limit], b[:limit]) for k, (a, b) in self.splits.items()}
        self.splits = {k: (a.to(DEVICE), b.to(DEVICE)) for k, (a, b) in self.splits.items()}

    @staticmethod
    def normalise(x):
        return x.float() / 127.5 - 1

    def batch(self, gen: torch.Generator, n: int, augment: bool = True):
        x, y = self.splits["train"]
        idx = torch.randint(0, len(x), (n,), generator=gen).to(DEVICE)
        x, y = x[idx], y[idx]
        if augment:   # random crop (pad 4) and horizontal flip
            offsets = torch.randint(0, 9, (n, 2), generator=gen).to(DEVICE)
            flip = (torch.rand(n, generator=gen) < 0.5).to(DEVICE)
            padded = F.pad(x, (4, 4, 4, 4))
            ar = torch.arange(32, device=DEVICE)
            rows = (offsets[:, 0:1] + ar)[:, None, :, None]
            cols = offsets[:, 1:2] + ar
            cols = torch.where(flip[:, None], cols.flip(1), cols)[:, None, None, :]
            x = padded[torch.arange(n, device=DEVICE)[:, None, None, None], torch.arange(3, device=DEVICE)[None, :, None, None],
                       rows, cols]
        return (self.normalise(x),), y

    def eval_batches(self, split: str, size: int = 1000):
        x, y = self.splits[split]
        for i in range(0, len(x), size):
            yield (self.normalise(x[i:i + size]),), y[i:i + size]


class Text:
    """Byte-level text; train / val / test arrays. Training windows at random offsets; evaluation on
    ``eval_windows`` fixed windows per split."""

    def __init__(self, splits: dict[str, np.ndarray], seq: int = 128, eval_windows: int = 2048):
        self.seq = seq
        self.splits = {k: torch.from_numpy(np.array(v)).to(DEVICE) for k, v in splits.items()}
        self.eval_windows = eval_windows

    def windows(self, split, starts):
        data = self.splits[split]
        idx = starts.to(DEVICE)[:, None] + torch.arange(self.seq + 1, device=DEVICE)
        return data[idx].long()

    def batch(self, gen: torch.Generator, n: int, augment: bool = True):
        data = self.splits["train"]
        s = self.windows("train", torch.randint(0, len(data) - self.seq - 1, (n,), generator=gen))
        return (s[:, :-1],), s[:, 1:]

    def eval_batches(self, split: str, size: int = 128):
        gen = torch.Generator().manual_seed({"val": 456, "test": 123}[split])
        n = len(self.splits[split]) - self.seq - 1
        starts = torch.randint(0, n, (self.eval_windows,), generator=gen)
        for i in range(0, self.eval_windows, size):
            s = self.windows(split, starts[i:i + size])
            yield (s[:, :-1],), s[:, 1:]


def stories() -> Text:
    """TinyStories (the GPT4 valid file, as every GPT experiment here): 90 / 5 / 5 contiguous split."""
    from experiments.tinystories import splits
    return Text(splits((("train", 0.9), ("val", 0.95), ("test", 1.0))))


def python_source() -> Text:
    """The interpreter's standard-library .py files (no site-packages), split by file: crc32(path) % 20
    == 0 test, == 1 val, else train."""
    lib = Path(os.__file__).parent
    parts = {"train": [], "val": [], "test": []}
    for path in sorted(lib.rglob("*.py")):  # test-select: the standard library's sources, read as data
        rel = path.relative_to(lib).as_posix()
        if rel.startswith("site-packages"):
            continue
        h = zlib.crc32(rel.encode()) % 20
        parts["test" if h == 0 else "val" if h == 1 else "train"].append(path.read_bytes() + b"\n\n")
    return Text({k: np.frombuffer(b"".join(v), dtype=np.uint8) for k, v in parts.items()})


@functools.cache
def dataset(name: str):
    return {"cifar": Images, "stories": stories, "code": python_source}[name]()


# ----- tasks ----------------------------------------------------------------------------------------

def lm_loss(logits, target):
    return F.cross_entropy(logits.flatten(0, 1), target.flatten())


@dataclass
class Task:
    name: str
    build: Callable[[int, int], nn.Module]           # (width, depth) -> model
    trace_widths: tuple[int, int]
    example: Callable[[nn.Module], tuple]
    layouts: dict
    stacks: dict
    data: str
    objective: Objective                              # ``loss``'s law and reductions at the output (`Graph.loss`)
    loss: Callable = F.cross_entropy
    classification: bool = True
    batch_size: int = 128
    pretrained: bool = False                          # load a pretrained base (LoRA)
    check: bool = True                                # False only for a documented GraphModel executor limit
    centre: dict = field(default_factory=dict)        # log2 lr to centre each tuned arm's first sweep


IMAGE = lambda m: (torch.randn(2, 3, 32, 32),)       # noqa: E731
LORA_RANK = 8
GPT_SEQ = 128
GPT_HEAD = 32

TASKS = {
    "vit": Task("vit", lambda w, d: ViT(w, n_layer=d, head_dim=32), (64, 128), IMAGE, {"x": "BCHW"},
                {"blocks": "depth"}, "cifar", CROSS_ENTROPY,
                centre={"sp": -10.0, "mup": -8.0, "hyperp": -5.0}),
    "resnet": Task("resnet", lambda w, d: ResNet(w, n_layer=d), (16, 32), IMAGE, {"x": "BCHW"},
                   {"blocks": "depth"}, "cifar", CROSS_ENTROPY,
                   centre={"sp": -9.0, "mup": -7.0, "hyperp": -5.0}),
    "lora": Task("lora", lambda w, d: lora_gpt(w, LORA_RANK, n_layer=d, block_size=GPT_SEQ, head_dim=GPT_HEAD),
                 (64, 128), lambda m: (torch.randint(0, 256, (2, GPT_SEQ)),), {"idx": "BT"}, {"h": "depth"}, "code",
                 CROSS_ENTROPY, loss=lm_loss, classification=False, batch_size=32, pretrained=True,
                 centre={"sp": -9.0, "mup": -7.0, "hyperp": -6.0}),
    "gpt": Task("gpt", lambda w, d: GPT(w, n_layer=d, vocab=256, block_size=GPT_SEQ, head_dim=GPT_HEAD), (64, 128),
                lambda m: (torch.randint(0, 256, (2, GPT_SEQ)),), {"idx": "BT"}, {"h": "depth"}, "stories",
                CROSS_ENTROPY,
                loss=lm_loss, classification=False, batch_size=32,
                centre={"sp": -9.0, "mup": -7.0, "hyperp": -6.0}),
}


TRACE_DEPTH = 1     # one block per stack: the depth every task is traced at


@functools.cache
def trace_task(task_name: str, pretrained=None):
    task = TASKS[task_name]
    torch.manual_seed(0)
    return trace(lambda w: task.build(w, TRACE_DEPTH), task.example, task.trace_widths, task.layouts, stacks=task.stacks,
                 pretrained=pretrained, check=task.check, objective=task.objective)


@functools.cache
def engine(task_name: str, preset: str):
    """Trace the task's model (one block per stack, two widths) and derive the preset's rules. A pretrained task's
    frozen base is declared pretrained with the optimizer of the preset that pretrained it (`PRETRAINING`), so its
    init and grown part are the plain model's under that optimizer (`Graph.freeze(pretrained=...)`)."""
    task = TASKS[task_name]
    geometry = PRESETS[preset]
    traced = trace_task(task_name, PRESETS[PRETRAINING].optimizer if task.pretrained else None)
    d = derive_for(traced.graph, geometry.optimizer)
    if d.unresolved:
        raise RuntimeError(f"{task_name} / {preset}: derivation issues {d.unresolved}")
    return traced, parameterize(d, geometry.optimizer, geometry.gauge), geometry


def scale_of(task: Task, width: int, depth: int) -> dict:
    """The engine scale of ``task``'s model at ``width`` and ``depth`` (every stack ``depth`` blocks)."""
    return {"width": width, **{axis: depth for axis in set(task.stacks.values())}}


def trace_base(task: Task) -> tuple[int, int]:
    """The traced (width, depth): the reference of an lr whose tuning build nothing states."""
    return task.trace_widths[0], TRACE_DEPTH


def base_path(width: int, depth: int) -> Path:
    return BASES / f"gpt_w{width}_d{depth}.pt"


def load_pretrained(model: nn.Module, width: int, depth: int, allow_random: bool = False) -> None:
    path = base_path(width, depth)
    if not path.exists():
        if allow_random:
            return
        raise FileNotFoundError(f"{path}: pretrain the LoRA base first (python -m experiments.xarch_pretrain)")
    load_base(model, torch.load(path, map_location="cpu"))


# ----- arms -----------------------------------------------------------------------------------------

def cosine(t: int, steps: int, warmup: float = WARMUP) -> float:
    """Linear warmup over ``warmup`` of the run, then cosine to 0 (factor for step t, 0-based)."""
    w = max(1, int(round(warmup * steps))) if warmup > 0 else 0
    if t < w:
        return (t + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w)))


@dataclass
class Arm:
    """One optimizer arm on one model: ``schedule(t, steps)`` before every step."""
    model: nn.Module
    opt: torch.optim.Optimizer
    schedule: Callable[[int, int], None]


class SpectralSphereOptimizer(EngineOptimizer):
    """Normalize matrix-sphere directions to radius / sqrt(min_fan) operator norm."""

    def _direction(self, group, state, gradient, weight):
        if not (group["sphere"] and group["step"] == "normalized"):
            return super()._direction(group, state, gradient, weight)
        if group["per"] != "matrix":
            raise ValueError(f"{group.get('name', '')}: spectral counterfactual requires a matrix sphere")
        rows = gradient.shape[0]
        # eps None: an undamped or tangent group (checked at construction)
        direction = group["transform"].execute(
            gradient.reshape(rows, -1), state, state["t"], group["betas"], group.get("eps"), weight=weight.reshape(rows, -1)
        )
        target = state["radius"] / math.sqrt(min(direction.shape))
        return direction * target / torch.linalg.matrix_norm(direction, ord=2).clamp_min(1e-12)


def trainable(groups: list[dict]) -> list[dict]:
    return [g for g in groups if g["params"][0].requires_grad]


def scaled_schedule(opt, factor_fn):
    base = [g["lr"] for g in opt.param_groups]

    def schedule(t, steps):
        f = factor_fn(t, steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
    return schedule


def make_arm(task: Task, method: str, width: int, depth: int, seed: int, lr: float, reference: tuple[int, int],
             wd: float = 0.0, allow_random_base: bool = False, model_hook=None, groups_hook=None) -> Arm:
    """``lr`` (and the engine arms' eps) are base values at ``reference``, the (width, depth) they are tuned at."""
    if method not in TUNED:
        raise ValueError(f"unknown method {method!r}: arms are {TUNED}")
    torch.manual_seed(seed)
    model = task.build(width, depth)
    scale, tuned = scale_of(task, width, depth), scale_of(task, *reference)
    preset = {"mup": "mup", "sp": None}.get(method, "hyperp")
    if preset is not None:
        traced, rules, geometry = engine(task.name, preset)
        traced.init_(model, rules, scale)
    if task.pretrained:
        load_pretrained(model, width, depth, allow_random_base)   # after init_: the base is the pretrained one
    if model_hook is not None:
        model_hook(model)
    model = model.to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]

    if method == "sp":
        opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.99), eps=ADAM_EPS, weight_decay=wd)
        return Arm(model, opt, scaled_schedule(opt, cosine))
    if method == "mup":
        groups = trainable(traced.param_groups(model, rules, scale, lr, ADAM_EPS, optimizer=geometry.optimizer,
                                               base_weight_decay=wd, base_betas=(0.9, 0.99), reference=tuned))
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
        return Arm(model, opt, scaled_schedule(opt, cosine))

    # engine sphere arms (HyperP geometry)
    groups = trainable(traced.param_groups(model, rules, scale, lr, SPHERE_EPS, optimizer=geometry.optimizer,
                                           base_betas=(0.9, 0.99), reference=tuned))
    if groups_hook is not None:
        groups_hook(groups, model)
    opt = (SpectralSphereOptimizer if method == "hyperp_spectral" else EngineOptimizer)(groups)
    return Arm(model, opt, scaled_schedule(opt, cosine))


# ----- training and evaluation ----------------------------------------------------------------------

@torch.no_grad()
def evaluate(task: Task, model, data, split: str) -> dict:
    model.eval()
    total, correct, count = 0.0, 0, 0
    for inputs, target in data.eval_batches(split):
        out = model(*inputs)
        n = target.numel()
        total += task.loss(out, target).item() * n
        if task.classification:
            correct += (out.argmax(-1) == target).sum().item()
        count += n
    model.train()
    out = {"loss": total / count}
    if task.classification:
        out["acc"] = correct / count
    return out


def run(task_name: str, method: str, width: int, depth: int, seed: int, steps: int, lr: float,
        reference: tuple[int, int], wd: float = 0.0, batch_size: int | None = None, allow_random_base: bool = False,
        data=None, keep: list | None = None, step_callback=None) -> dict:
    """Train one arm and evaluate it on val and test. Returns a JSON-able record (``keep``: a list the
    trained model is appended to). ``step_callback`` receives start, before-step, and after-step events."""
    task = TASKS[task_name]
    data = data or dataset(task.data)
    t_start = time.time()
    arm = make_arm(task, method, width, depth, seed, lr, reference, wd, allow_random_base)
    model, opt = arm.model, arm.opt
    gen = torch.Generator().manual_seed(1000 + seed)
    bs = batch_size or task.batch_size
    record = dict(task=task_name, method=method, width=width, depth=depth, seed=seed, steps=steps, lr=lr,
                  reference=list(reference), wd=wd, batch_size=bs, device=DEVICE)
    model.train()
    if step_callback is not None:
        step_callback("start", 0, arm, None)
    train_loss = []
    for t in range(steps):
        arm.schedule(t, steps)
        inputs, target = data.batch(gen, bs)
        loss = task.loss(model(*inputs), target)
        if not torch.isfinite(loss):
            record.update(diverged=t, val_loss=float("inf"), test_loss=float("inf"), seconds=time.time() - t_start)
            return record
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step_callback is not None:
            step_callback("before_step", t + 1, arm, inputs)
        opt.step()
        if step_callback is not None:
            step_callback("after_step", t + 1, arm, inputs)
        if t >= steps - max(1, steps // 20):
            train_loss.append(loss.item())
    record["train_loss"] = float(np.mean(train_loss))
    evals = {split: evaluate(task, model, data, split) for split in ("val", "test")}
    finite = all(math.isfinite(evals[split]["loss"]) for split in evals)
    record.update(seconds=time.time() - t_start, diverged=None if finite else steps,
                  **{f"{split}_{m}": v for split in evals for m, v in evals[split].items()})
    if keep is not None:
        keep.append(model)
    return record


# ----- result files ---------------------------------------------------------------------------------

def key(r: dict) -> tuple:
    return (r["task"], r["method"], r["width"], r["depth"], r["seed"], r["steps"],
            r.get("lr"), tuple(r["reference"]), r.get("wd", 0.0))


def load(paths) -> list[dict]:
    """Records of one JSON-lines file, or of several (comma-separated, glob patterns allowed)."""
    out = []
    for pattern in str(paths).split(","):
        for path in sorted(glob.glob(pattern)) or [pattern]:  # test-select: the caller's data files, read as JSON
            path = Path(path)
            if path.exists():
                out += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def append(path, record: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=float) + "\n")


def cached_run(path, **kwargs) -> dict:
    """`run`, unless a record with the same key is already in the JSON-lines file ``path`` (resumable)."""
    probe = dict(kwargs)
    probe.setdefault("wd", 0.0)
    want = key({**probe, "task": kwargs["task_name"]})
    for r in load(path):
        if key(r) == want:
            return r
    r = run(**kwargs)
    append(path, r)
    return r
