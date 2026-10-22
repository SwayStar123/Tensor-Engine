"""Cross-architecture validation: tasks, data, and every optimizer arm, shared by
`xarch_transfer` (lr transfer across width / depth) and `xarch_lrfree` (lr-free vs tuned baselines).

Tasks (models in experiments/models, traced by the frontend, never hand-built engine graphs):
  vit     ViT on CIFAR-10 from scratch (patch 4, mean pool), flip + crop augmentation;
  resnet  pre-activation ResNet on CIFAR-10 from scratch;
  lora    LoRA (rank 8, on c_attn / c_proj / c_fc / c_out) of the small GPT, base pretrained on
          TinyStories bytes (`xarch_pretrain`), fine-tuned on Python source bytes (the local
          interpreter's standard library: a domain shift, held out by file);
  gpt     the plain GPT on TinyStories bytes (used to pretrain the LoRA bases).
Data splits: train / val / test. Every constant (an lr, the anytime averaging power) is selected on
val; test is only reported. CIFAR-10: val = the last 5000 training images, test = the test set.

Arms (`make_arm`). Tuned ones take ``lr`` and run 5% linear warmup then cosine to 0:
  sp       PyTorch default init, AdamW, one lr (standard parameterization);
  mup      engine rules for Adam (preset "mup"): init, per-group lr / eps (base values at the trace's
           base width and depth 1); AdamW;
  hyperp   engine rules for HyperP (MuonH hidden, AdamH head, free input layers),
           `torch_optim.EngineOptimizer`; ``lr`` is the base step angle.
lr-free ones take no lr:
  anytime      EngineOptimizer(lr_free=True, anytime=True) on HyperP (no horizon either); evaluated at the
               last iterate and at every polynomial average r, r chosen on val per run;
  dog          EngineOptimizer(lr_free=True): angle-DoG, constant angle, last iterate;
  dog-cos      angle-DoG with every group's ratio multiplied by cosine-to-0 (knows the horizon, as
               Prodigy + cosine does);
  prodigy      reference Prodigy (references/prodigy), lr = 1, PyTorch default init, constant;
  prodigy-cos  the same with cosine annealing to 0 (the README's recommendation);
  eprodigy-cos `experiments.prodigy.ScaledProdigy`: one d, each group scaled by its engine mup lr ratio,
               engine mup init, cosine;
  adamg-cos    AdamG (from the paper's Algorithm 2; experiments/xarch_adamg.py), eta_k cosine from 1 to 0
               as in the paper's experiments; PyTorch default init;
  adamg        AdamG with eta_k = 1.
"""
from __future__ import annotations

import contextlib
import functools
import glob
import json
import math
import os
import pickle
import sys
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
from tensor_engine.geometry import PRESETS
from experiments.prodigy import ScaledProdigy
from tensor_engine.torch_optim import EngineOptimizer
from experiments.models import ResNet, ViT
from experiments.models.lora import load_base, lora_gpt
from experiments.xarch_adamg import AdamG
from tensor_engine.model_zoo.torch_models import GPT

ROOT = Path(__file__).resolve().parents[1]

def data_root() -> Path:
    return Path(os.environ.get("TE_DATA", ROOT / "data")).expanduser()

def hf_hub_root() -> Path:
    home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
    return home / "hub"

def bases_root() -> Path:
    return Path(os.environ.get("TE_BASES", ROOT / "results" / "xarch_bases")).expanduser()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASES = bases_root()      # pretrained GPT bases for the LoRA task
PRETRAINING = "mup"                           # the preset the bases are pretrained with (`xarch_pretrain`)
TUNED = ("sp", "mup", "hyperp", "hyperp_spectral")
LR_FREE = ("anytime", "dog", "dog-cos", "prodigy", "prodigy-cos", "eprodigy-cos", "adamg-cos", "adamg")
POWERS = (2.0, 4.0, 8.0, 16.0)               # anytime averaging powers (r chosen on val)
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
    path = glob.glob(str(hf_hub_root() / "datasets--roneneldan--TinyStories/snapshots/*/TinyStoriesV2-GPT4-valid.txt"))[0]
    raw = np.frombuffer(open(path, "rb").read(), dtype=np.uint8)
    a, b = int(len(raw) * 0.9), int(len(raw) * 0.95)
    return Text({"train": raw[:a], "val": raw[a:b], "test": raw[b:]})


def python_source() -> Text:
    """The interpreter's standard-library .py files (no site-packages), split by file: crc32(path) % 20
    == 0 test, == 1 val, else train."""
    lib = Path(os.__file__).parent
    parts = {"train": [], "val": [], "test": []}
    for path in sorted(lib.rglob("*.py")):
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
    loss: Callable = F.cross_entropy
    classification: bool = True
    batch_size: int = 128
    width: int = 128                                  # defaults for the lr-free comparison
    depth: int = 4
    pretrained: bool = False                          # load a pretrained base (LoRA)
    check: bool = True                                # False only for a documented GraphModel executor limit
    centre: dict = field(default_factory=dict)        # log2 lr to centre each tuned arm's first sweep


IMAGE = lambda m: (torch.randn(2, 3, 32, 32),)       # noqa: E731
LORA_RANK = 8
GPT_SEQ = 128
GPT_HEAD = 32

TASKS = {
    "vit": Task("vit", lambda w, d: ViT(w, n_layer=d, head_dim=32), (64, 128), IMAGE, {"x": "BCHW"},
                {"blocks": "depth"}, "cifar", width=128, depth=6,
                centre={"sp": -10.0, "mup": -8.0, "hyperp": -5.0}, check=False),  # spatial patch convolution
    "resnet": Task("resnet", lambda w, d: ResNet(w, n_layer=d), (16, 32), IMAGE, {"x": "BCHW"},
                   {"blocks": "depth"}, "cifar", width=64, depth=8,
                   centre={"sp": -9.0, "mup": -7.0, "hyperp": -5.0}),
    "lora": Task("lora", lambda w, d: lora_gpt(w, LORA_RANK, n_layer=d, block_size=GPT_SEQ, head_dim=GPT_HEAD),
                 (64, 128), lambda m: (torch.randint(0, 256, (2, GPT_SEQ)),), {"idx": "BT"}, {"h": "depth"}, "code",
                 loss=lm_loss, classification=False, batch_size=32, width=256, depth=4, pretrained=True,
                 centre={"sp": -9.0, "mup": -7.0, "hyperp": -6.0}),
    "gpt": Task("gpt", lambda w, d: GPT(w, n_layer=d, vocab=256, block_size=GPT_SEQ, head_dim=GPT_HEAD), (64, 128),
                lambda m: (torch.randint(0, 256, (2, GPT_SEQ)),), {"idx": "BT"}, {"h": "depth"}, "stories",
                loss=lm_loss, classification=False, batch_size=32, width=256, depth=4,
                centre={"sp": -9.0, "mup": -7.0, "hyperp": -6.0}),
}


@functools.cache
def trace_task(task_name: str, pretrained=None):
    """Trace one task independently of an optimizer derivation."""
    task = TASKS[task_name]
    torch.manual_seed(0)
    return trace(lambda w: task.build(w, 1), task.example, task.trace_widths, task.layouts, stacks=task.stacks,
                 pretrained=pretrained, check=task.check)


@functools.cache
def engine(task_name: str, preset: str):
    """Trace the task's model (one block per stack, two widths) and derive the preset's rules. A pretrained task's
    frozen base is declared pretrained with the optimizer of the preset that pretrained it (`PRETRAINING`), so its
    init and grown part are the plain model's under that optimizer (`Graph.freeze(pretrained=...)`)."""
    task = TASKS[task_name]
    geometry = PRESETS[preset]
    traced = trace_task(task_name, PRESETS[PRETRAINING].optimizer if task.pretrained else None)
    d = derive_for(traced.graph, geometry.optimizer)
    if d.issues:
        raise RuntimeError(f"{task_name} / {preset}: derivation issues {d.issues}")
    return traced, parameterize(d, geometry.optimizer, geometry.gauge), geometry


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
    """One optimizer arm on one model: ``schedule(t, steps)`` before every step, ``evaluations()`` yields
    (label, context) for the points evaluated at the end."""
    model: nn.Module
    opt: torch.optim.Optimizer
    schedule: Callable[[int, int], None]
    averages: tuple = ()               # anytime polynomial averages (labels "r=...")

    def evaluations(self):
        yield "last", contextlib.nullcontext()
        for r in self.averages:
            yield f"r={r:g}", self.opt.use_average(r)

    def stats(self) -> dict:
        o = self.opt
        out = {}
        if isinstance(o, EngineOptimizer) and o.lr_free:
            out.update(angle=o.angle, t0=getattr(o, "t0", None), eta0=getattr(o, "eta0", None))
        if o.__class__.__module__.split(".")[0] == "prodigyopt":
            out["d"] = o.param_groups[0]["d"]
        if isinstance(o, ScaledProdigy):
            out["d"] = o.d
        return out


class SpectralSphereOptimizer(EngineOptimizer):
    """Normalize matrix-sphere directions to radius / sqrt(min_fan) operator norm."""

    def _direction(self, group, state, gradient):
        if not (group["sphere"] and group["step"] == "normalized"):
            return super()._direction(group, state, gradient)
        if group["per"] != "matrix":
            raise ValueError(f"{group.get('name', '')}: spectral counterfactual requires a matrix sphere")
        rows = gradient.shape[0]
        direction = group["transform"].execute(
            gradient.reshape(rows, -1), state, state["t"], group["betas"], group["eps"]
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


def make_arm(task: Task, method: str, width: int, depth: int, seed: int, lr: float | None = None,
             wd: float = 0.0, allow_random_base: bool = False, model_hook=None, groups_hook=None) -> Arm:
    if (method in TUNED) != (lr is not None):
        raise ValueError(f"{method}: tuned arms ({TUNED}) take an lr, lr-free arms do not")
    torch.manual_seed(seed)
    model = task.build(width, depth)
    depths = {a: depth for a in set(task.stacks.values())}
    preset = {"mup": "mup", "eprodigy-cos": "mup", "sp": None, "prodigy": None, "prodigy-cos": None,
              "adamg": None, "adamg-cos": None}.get(method, "hyperp")
    if preset is not None:
        traced, rules, geometry = engine(task.name, preset)
        traced.init_(model, rules, width, depths)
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
        groups = trainable(traced.param_groups(model, rules, width, lr, ADAM_EPS, depths, base_weight_decay=wd))
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.99))
        return Arm(model, opt, scaled_schedule(opt, cosine))
    if method == "eprodigy-cos":
        groups = trainable(traced.param_groups(model, rules, width, 1.0, ADAM_EPS, depths))
        groups = [{"params": g["params"], "scale": g["lr"], "eps": ADAM_EPS} for g in groups]
        opt = ScaledProdigy(groups, lr=1.0)
        return Arm(model, opt, scaled_schedule(opt, lambda t, s: cosine(t, s, warmup=0)))
    if method in ("prodigy", "prodigy-cos"):
        reference = ROOT / "references" / "prodigy"
        if str(reference) not in sys.path:
            sys.path.insert(0, str(reference))
        try:
            from prodigyopt import Prodigy
        except ImportError as error:
            raise ImportError(f"{method} requires references/prodigy (prodigyopt)") from error
        opt = Prodigy(params, lr=1.0, weight_decay=wd)
        factor = (lambda t, s: cosine(t, s, warmup=0)) if method == "prodigy-cos" else (lambda t, s: 1.0)
        return Arm(model, opt, scaled_schedule(opt, factor))
    if method in ("adamg", "adamg-cos"):
        opt = AdamG(params, lr=1.0)
        factor = (lambda t, s: cosine(t, s, warmup=0)) if method == "adamg-cos" else (lambda t, s: 1.0)
        return Arm(model, opt, scaled_schedule(opt, factor))

    # engine sphere arms (HyperP geometry)
    base_lr = lr if method in ("hyperp", "hyperp_spectral") else 1.0
    groups = trainable(traced.param_groups(model, rules, width, base_lr, SPHERE_EPS, depths,
                                           optimizer=geometry.optimizer))
    if groups_hook is not None:
        groups_hook(groups, model, method == "anytime")
    if method in ("hyperp", "hyperp_spectral"):
        cls = SpectralSphereOptimizer if method == "hyperp_spectral" else EngineOptimizer
        opt = cls(groups)
        return Arm(model, opt, scaled_schedule(opt, cosine))
    if method == "anytime":
        opt = EngineOptimizer(groups, lr_free=True, anytime=True, average_power=POWERS)
        return Arm(model, opt, lambda t, s: None, averages=POWERS)
    if method == "dog":
        opt = EngineOptimizer(groups, lr_free=True)
        return Arm(model, opt, lambda t, s: None)
    if method == "dog-cos":
        opt = EngineOptimizer(groups, lr_free=True)
        ratios = list(opt.ratios)

        def schedule(t, steps):
            f = cosine(t, steps, warmup=0)
            opt.ratios = [r * f for r in ratios]
        return Arm(model, opt, schedule)
    raise ValueError(f"unknown method {method!r}")


# ----- training and evaluation ----------------------------------------------------------------------

def has_batchnorm(model) -> bool:
    return any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())


@torch.no_grad()
def refresh_batchnorm(model, data, gen, batches: int = 20, batch_size: int = 256) -> None:
    """Recompute BatchNorm running statistics for the current weights (e.g. a weight average, whose
    statistics the training run never saw), as SWA's update_bn."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in norms]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for _ in range(batches):
        inputs, _ = data.batch(gen, batch_size)
        model(*inputs)
    for m, mom in zip(norms, saved):
        m.momentum = mom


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


def run(task_name: str, method: str, width: int, depth: int, seed: int, steps: int, lr: float | None = None,
        wd: float = 0.0, batch_size: int | None = None, allow_random_base: bool = False, data=None,
        keep: list | None = None, step_callback=None) -> dict:
    """Train one arm and evaluate it on val and test. Returns a JSON-able record (``keep``: a list the
    trained model is appended to). ``step_callback`` receives start, before-step, and after-step events."""
    task = TASKS[task_name]
    data = data or dataset(task.data)
    t_start = time.time()
    arm = make_arm(task, method, width, depth, seed, lr, wd, allow_random_base)
    model, opt = arm.model, arm.opt
    gen = torch.Generator().manual_seed(1000 + seed)
    bs = batch_size or task.batch_size
    record = dict(task=task_name, method=method, width=width, depth=depth, seed=seed, steps=steps, lr=lr, wd=wd,
                  batch_size=bs, device=DEVICE)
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
    evals = {}
    for label, context in arm.evaluations():
        with context:
            if label != "last" and has_batchnorm(model):
                refresh_batchnorm(model, data, torch.Generator().manual_seed(7))
            evals[label] = {split: evaluate(task, model, data, split) for split in ("val", "test")}
    # the reported point: the last iterate, or (anytime) the average with the best val loss
    label = min(evals, key=lambda k: evals[k]["val"]["loss"]) if arm.averages else "last"
    finite = all(math.isfinite(evals[k]["val"]["loss"]) for k in evals)
    record.update(choice=label, evals=evals, seconds=time.time() - t_start, diverged=None if finite else steps,
                  **{f"{s}_{m}": v for s in ("val", "test") for m, v in evals[label][s].items()}, **arm.stats())
    if keep is not None:
        keep.append(model)
    return record


# ----- result files ---------------------------------------------------------------------------------

def key(r: dict) -> tuple:
    return (r["task"], r["method"], r["width"], r["depth"], r["seed"], r["steps"],
            None if r.get("lr") is None else round(math.log2(r["lr"]), 3), r.get("wd", 0.0))


def load(paths) -> list[dict]:
    """Records of one JSON-lines file, or of several (comma-separated, glob patterns allowed)."""
    out = []
    for pattern in str(paths).split(","):
        for path in sorted(glob.glob(pattern)) or [pattern]:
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
    probe.setdefault("lr", None)
    probe.setdefault("wd", 0.0)
    want = key({**probe, "task": kwargs["task_name"]})
    for r in load(path):
        if key(r) == want:
            return r
    r = run(**kwargs)
    append(path, r)
    return r
