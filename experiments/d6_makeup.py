"""Is d6's trained stream makeup depth-free on a pre-norm Adam GPT? (P142 §4, powered; `d6_makeup_preregistration.md`)

The shipped user-module path: `model_zoo.torch_models.GPT` traced through `frontend.trace` (blocks stacked along depth),
`Traced.init_` and `Traced.param_groups` with the engine's Adam rules (default coherence: the rho = 1 end) at base depth
L0 = 4, torch Adam. The branch factor knob is the gauge of P134c: every branch-output parameter (c_proj, c_out: weight
and bias) has its init, lr and eps multiplied by 2^k. Byte-level Python source: train on the files whose path crc32 % 20
>= 2, validate on the others. Probes on a fixed validation batch at the horizon, in the stream metric before ln_f:
the embedding E (wte + wpe), each block's whole write W_l (block output - input, both sublayers), and
s = ||sum W|| / ||E||, rho_T = (Q / D - 1) / (L - 1) (Q = ||sum W||^2, D = sum ||W||^2), dt = sqrt(D / L) / ||E||,
also after step one (keys step1_). --traj DIR: `Trajectory` (row keys traj_, Grams in DIR/*.npz). Every row carries
the bitwise fingerprints state_sha, loss_sha.

    python -m experiments.d6_makeup run OUT.jsonl --depths 4,32 --ks=-1,0 --seeds 0:16 --steps 300 --log2-lr=-6
    python -m experiments.d6_makeup analyze OUT.jsonl --pair 4:1.5:2,32:0:0.5

The corpus is the library directory's `.py` files, installed packages included; `run` refuses any corpus but `PINNED`,
which `corpus-build ROOT` rebuilds from `d6_corpus/lock.txt` (run with --corpus ROOT).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, depth_factors, derive_for, parameterize  # noqa: E402
from tensor_engine.frontend import trace  # noqa: E402
from tensor_engine.model_zoo.torch_models import GPT  # noqa: E402

WIDTH, HEAD, SEQ, BATCH, PROBE = 64, 16, 64, 16, 32  # WIDTH: the base the lr is tuned at
L0, EPS, BETAS, WARMUP = 4, 1e-8, (0.9, 0.99), 0.05
FLOOR_QUANTILES = ("0.001", "0.01", "0.1")    # of the held-out tokens' ln_f input RMS, over its median
VAL_BATCHES = 16                    # validation: VAL_BATCHES x BATCH fixed windows of the held-out files
BRANCH = ("c_proj", "c_out")        # the branch-output modules of each block
PINNED = "b92220c0111bc31b"          # the corpus the rows were run on
LOCK = Path(__file__).with_name("d6_corpus")
FINDER = "__editable___tensor_engine_0_1_0_finder.py"   # the image's editable install, part of the pinned corpus


def library() -> Path:
    """The corpus root: $D6_CORPUS (a `build_corpus` tree) or this Python's library directory."""
    return Path(os.environ.get("D6_CORPUS") or Path(os.__file__).parent)


def build_corpus(root: Path) -> None:
    """This Python's standard library plus the locked packages (pip --target) and the image's editable finder."""
    lib = Path(os.__file__).parent
    shutil.copytree(lib, root, symlinks=True, ignore=lambda d, names: [
        n for n in names if n == "__pycache__" or (Path(d) == lib and n in ("dist-packages", "site-packages"))])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--no-compile", "--target",
                    str(root / "dist-packages"), "-r", str(LOCK / "lock.txt"),
                    "--extra-index-url", "https://download.pytorch.org/whl/cpu"], check=True)
    shutil.rmtree(root / "dist-packages" / "bin")    # scripts: the image installs them outside the library
    shutil.copy(LOCK / "editable_finder.txt", root / "dist-packages" / FINDER)


class CodeBytes:
    """Byte windows of `library`, split by file: train (crc32 % 20 >= 2) or val (the others). It holds the installed
    third-party packages (dist-packages), so the data depend on the environment: `corpus`."""

    def __init__(self, split: str):
        lib = library()
        parts = [p.read_bytes() + b"\n\n" for p in sorted(lib.rglob("*.py"))
                 if not p.relative_to(lib).as_posix().startswith("site-packages")
                 and (zlib.crc32(p.relative_to(lib).as_posix().encode()) % 20 >= 2) == (split == "train")]
        self.data = torch.from_numpy(np.frombuffer(b"".join(parts), dtype=np.uint8).copy())

    def batch(self, gen: torch.Generator, n: int):
        starts = torch.randint(0, len(self.data) - SEQ - 1, (n,), generator=gen)
        s = self.data[starts[:, None] + torch.arange(SEQ + 1)].long()
        return s[:, :-1], s[:, 1:]


@functools.cache
def corpus() -> str:
    """The digest of the train and val bytes, recorded in each row: rows are comparable only at one digest."""
    return hashlib.sha256(b"".join(CodeBytes(split).data.numpy().tobytes() for split in ("train", "val"))).hexdigest()[:16]


def build(width: int, depth: int) -> GPT:
    return GPT(width, n_layer=depth, vocab=256, block_size=SEQ, head_dim=HEAD)


@functools.cache
def engine():
    traced = trace(lambda w: build(w, 1), lambda m: (torch.randint(0, 256, (2, SEQ)),), (64, 128), {"idx": "BT"},
                   stacks={"h": "depth"})
    derivation = derive_for(traced.graph, ADAM)
    assert not derivation.unresolved, derivation.unresolved
    return traced, derivation, parameterize(derivation, ADAM)


def is_branch(name: str) -> bool:
    return name.split(".")[-2] in BRANCH


def model_and_optimizer(depth: int, k: float, seed: int, log2_lr: float, width: int = WIDTH):
    """The engine-built GPT at ``depth`` with the branch factor 2^k on top of the engine's, and its Adam."""
    traced, _, rules = engine()
    scale = {"width": width, "depth": depth}
    torch.manual_seed(seed)
    model = build(width, depth)
    traced.init_(model, rules, scale)
    groups = traced.param_groups(model, rules, scale, 2.0 ** log2_lr, EPS, base_betas=BETAS, stock=True,
                                 reference={"width": WIDTH, "depth": L0})
    names = {id(p): n for n, p in model.named_parameters()}
    with torch.no_grad():
        for g in groups:
            if any(is_branch(names[id(p)]) for p in g["params"]):
                assert all(is_branch(names[id(p)]) for p in g["params"])
                g["lr"] *= 2.0 ** k
                g["eps"] *= 2.0 ** k
                for p in g["params"]:
                    p.mul_(2.0 ** k)
    for g in groups:
        g["base_lr"] = g["lr"]
    return model, torch.optim.Adam(groups)


def schedule(t: int, steps: int) -> float:
    warm = max(1, round(WARMUP * steps))
    return (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / (steps - warm)))


def centred(x: torch.Tensor) -> torch.Tensor:
    """x with each token's feature mean removed: the part of the stream a LayerNorm reads."""
    return x - x.mean(-1, keepdim=True)


def parts(e: torch.Tensor, W: torch.Tensor) -> dict:
    """s, rho_T, dt of embedding ``e`` and writes ``W`` (rows), flattened; ``lag``: per lag t the mean of
    <W_l, W_(l+t)> over the mean diagonal D / L, so rho_T = sum_t 2 (L - t) lag_t / (L (L - 1))."""
    G = W @ W.T
    D, Q, L = float(G.trace()), float(G.sum()), W.shape[0]
    return {"s": math.sqrt(Q) / float(e.norm()), "rho": ratio(G),
            "dt": math.sqrt(D / L) / float(e.norm()), "e": float(e.norm()),
            "lag": [float(torch.diagonal(G, t).mean()) * L / D for t in range(1, L)]}


def writes(model: GPT, idx: torch.Tensor, params: dict | None = None) -> tuple[torch.Tensor, ...]:
    """The embedding E, the blocks' writes W (stacked) and the logits on ``idx`` (E, W in double): before ln_f, raw;
    with ``params``, of the functional model at them."""
    flows = []
    hooks = [b.register_forward_hook(lambda m, a, out: flows.append(out.double() - a[0].double()))
             for b in model.h]
    logits = model(idx) if params is None else functional_call(model, params, (idx,))
    for h in hooks:
        h.remove()
    p = params or dict(model.named_parameters())
    return (p["wte.weight"][idx] + p["wpe.weight"][:idx.shape[1]]).double(), torch.stack(flows), logits


@torch.no_grad()
def makeup(model: GPT, idx: torch.Tensor) -> dict:
    """`parts` on the probe batch before ln_f, in the centred metric ln_f reads, and raw (keys prefixed raw_)."""
    e, W, _ = writes(model, idx)
    raw = parts(e.flatten(), W.flatten(1))
    return parts(centred(e).flatten(), centred(W).flatten(1)) | {"raw_" + key: v for key, v in raw.items()}


def checkpoints(steps: int, n: int = 16) -> list[int]:
    """The states (steps completed) probed along training: n log-spaced over [1, steps] and n evenly over [0, steps]."""
    return sorted({round(float(x)) for x in np.concatenate([np.geomspace(1, steps, n), np.linspace(0, steps, n)])})


def ratio(G: torch.Tensor) -> float:
    """The Gram ratio (Q / D - 1) / (L - 1) of the rows a Gram ``G`` comes from (nan when D = 0 or L = 1)."""
    D, Q, L = float(G.trace()), float(G.sum()), G.shape[0]
    return (Q / D - 1) / (L - 1) if D > 0 and L > 1 else math.nan


TRIANGLE = ("G_W", "G_D0", "G_Dp", "G_U")     # symmetric Grams, stored as their upper triangles (np.triu_indices)
STEP = ("loss", "grad_total", "grad_block", "grad_branch", "G_U", "C_UW",   # of step t; nan where no step t ran
        "align_block", "u_sq_block")                                      # <g(t + 1), u(t)>, |u(t)|^2 per block


class Trajectory:
    """Probes at the `checkpoints` t (the state after t steps; centred, before ln_f) and of the run's own step t:
    Grams of W(t), W(t) - W(0), W(t) - W(previous checkpoint), U(t) = W(t + 1) - W(t), `STEP`'s gradient norms^2 and
    the alignment of step t + 1's gradient with step t's parameter update u(t), and P_ln, the token mean of
    |P_perp(h) sum_l (W_l(t) - W_l(0))|^2 / |h|^2 (h the stream into ln_f); with a `Tangent`, its probes. The run is
    unchanged (no-grad probes on their own batch, gradients only read): `tests/test_d6_trajectory.py`."""

    def __init__(self, model: GPT, probe: tuple[torch.Tensor, torch.Tensor], steps: int, tangent: Tangent | None = None):
        self.model, self.probe, self.at, self.tangent = model, probe, set(checkpoints(steps)), tangent
        self.first = self.prev = self.active = self.before_step = self.u = None
        self.data, self.step, self.secs = {}, {}, 0.0

    def _blocks(self, values: dict) -> list[float]:
        return [sum(v for n, v in values.items() if n.startswith(f"h.{i}.")) for i in range(len(self.model.h))]

    @torch.no_grad()
    def _probe(self) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Centred E (flat), centred W (one row per block) and the probe batch's loss; keeps the logits."""
        e, W, self.logits = writes(self.model, self.probe[0])
        loss = F.cross_entropy(self.logits.flatten(0, 1), self.probe[1].flatten()).item()
        return centred(e).flatten(), centred(W).flatten(1), loss

    def before(self, t: int, lam: float) -> None:
        """At the state after t steps, before step t (t = steps: the final state)."""
        self.active = None
        if t not in self.at:
            return
        start = time.time()
        e, W, probe_loss = self._probe()
        first = W if self.first is None else self.first
        prev = W if self.prev is None else self.prev
        width = self.model.wte.weight.shape[1]
        delta, h = (W - first).sum(0).view(-1, width), (e + W.sum(0)).view(-1, width)
        h2 = h.pow(2).sum(1)
        p_ln = float(((delta.pow(2).sum(1) - (delta * h).sum(1) ** 2 / h2) / h2).mean())
        for key, value in (("t", t), ("lam", lam), ("probe_loss", probe_loss), ("e2", float(e @ e)),
                           ("EW", (W @ e).tolist()), ("G_W", W @ W.T), ("G_D0", (W - first) @ (W - first).T),
                           ("G_Dp", (W - prev) @ (W - prev).T), ("P_ln", p_ln)):
            self.data.setdefault(key, []).append(value)
        if math.isnan(lam):
            self.data["z"], self.data["y"] = [self.logits], [self.probe[1]]
        if self.tangent:
            for key, value in self.tangent.probe(self.probe, W, final=math.isnan(lam)).items():
                self.data.setdefault(key, []).append(value)
        self.first, self.prev, self.active = first, W, t
        self.before_step = {n: q.detach().clone() for n, q in self.model.named_parameters()}
        self.secs += time.time() - start

    def grads(self, loss: float) -> None:
        """After step t's backward (every step: the alignment of the previous checkpoint's update is read here)."""
        named = dict(self.model.named_parameters())
        if self.u is not None:
            t, u = self.u
            self.step[t] |= {"align_block": self._blocks({n: float(named[n].grad.double().flatten() @ v.double().flatten())
                                                          for n, v in u.items()}),
                             "u_sq_block": self._blocks({n: float(v.double().pow(2).sum()) for n, v in u.items()})}
            self.u = None
        if self.active is None:
            return
        sq = {n: float(p.grad.double().pow(2).sum()) for n, p in named.items()}
        self.step[self.active] = {"loss": loss, "grad_total": sum(sq.values()), "grad_block": self._blocks(sq),
                                  "grad_branch": self._blocks({n: v for n, v in sq.items() if is_branch(n)})}

    def after(self) -> None:
        """After step t's optimizer step."""
        if self.active is None:
            return
        start = time.time()
        U = self._probe()[1] - self.prev
        self.step[self.active] |= {"G_U": U @ U.T, "C_UW": U @ self.prev.T}
        self.u = self.active, {n: q.detach() - self.before_step[n] for n, q in self.model.named_parameters()}
        self.secs += time.time() - start

    def save(self, path: Path, losses: list[float]) -> dict:
        """Write the npz (float64; one entry per checkpoint; per-step losses) and return the row's scalar trajectories."""
        L = len(self.model.h)
        iu = np.triu_indices(L)
        nan = {"loss": math.nan, "grad_total": math.nan, "G_U": torch.full((L, L), math.nan),
               "C_UW": torch.full((L, L), math.nan)} | {key: [math.nan] * L for key in STEP if key.endswith("_block")
                                                         or key == "grad_branch"}
        d = self.data | {key: [{**nan, **self.step.get(t, {})}[key] for t in self.data["t"]] for key in STEP}
        arrays = {key: np.array([np.asarray(g)[iu] if key in TRIANGLE else np.asarray(g) for g in d[key]], np.float64)
                  for key in d if key not in FINAL}
        arrays |= {key: np.asarray(d[key][-1], {"z": np.float32, "dz": np.float32, "y": np.int64}.get(key, np.float64))
                   for key in FINAL if key in d}
        arrays["losses"] = np.array(losses, np.float64)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
        e = np.sqrt(arrays["e2"])
        DW = np.array([float(g.trace()) for g in d["G_W"]])
        QW = np.array([float(g.sum()) for g in d["G_W"]])
        block = arrays["grad_block"]
        return {"traj_file": path.name, "traj_sha": hashlib.sha256(path.read_bytes()).hexdigest()[:16],
                "traj_secs": round(self.secs, 1), "traj_t": d["t"], "traj_lam": d["lam"],
                "traj_probe_loss": d["probe_loss"], "traj_loss": d["loss"],
                "traj_s": (np.sqrt(QW) / e).tolist(), "traj_dt": (np.sqrt(DW / L) / e).tolist(),
                **{f"traj_rho_{key[2:]}": [ratio(g) for g in d[key]] for key in TRIANGLE},
                "traj_grad_block_share": (block.sum(1) / arrays["grad_total"]).tolist(),
                "traj_grad_branch_share": (arrays["grad_branch"].sum(1) / block.sum(1)).tolist(),
                "traj_P_ln": d["P_ln"]}


FINAL = ("z", "y", "dz", "R")    # at the last state only: probe logits, targets; `Tangent`: dz, response Grams
TANGENTS = ("k", "log2_lr")      # the branch factor and the global log2 lr, each at the run's own value


class Tangent:
    """Forward-mode tangents of the run in `TANGENTS`, carried beside the unchanged primal through the functional GPT
    and Adam (torch.func jvp over grad, the two tangents vmapped; SDPA's math kernel; ``threads`` threads)."""

    def __init__(self, model: GPT, opt: torch.optim.Optimizer, threads: int):
        self.model, self.opt, self.threads = model, opt, threads
        self.params = dict(model.named_parameters())
        self.group = {n: g for g in opt.param_groups for n, q in self.params.items() if any(q is r for r in g["params"])}
        ln2 = math.log(2)
        self.dtheta = {n: torch.stack([ln2 * q.detach() if is_branch(n) else torch.zeros_like(q), torch.zeros_like(q)])
                       for n, q in self.params.items()}
        self.dm = {n: torch.zeros_like(v) for n, v in self.dtheta.items()}
        self.dv = {n: torch.zeros_like(v) for n, v in self.dtheta.items()}
        self.secs = 0.0

    def _transform(self, f, *tangents):
        """vmap over the two tangents of jvp(f) at the current parameters, in the tangent's thread and kernel setting."""
        start = time.time()
        torch.set_num_threads(self.threads)
        with sdpa_kernel(SDPBackend.MATH):
            out = vmap(lambda *dt: jvp(f, self.primals, dt)[1])(*tangents)
        torch.set_num_threads(1)
        self.secs += time.time() - start
        return out

    def step(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """Step t's tangent update: after its backward, before its optimizer step (Adam's state is still step t's)."""
        theta = {n: q.detach() for n, q in self.params.items()}
        state = {n: self.opt.state.get(q, {}) for n, q in self.params.items()}
        m = {n: s["exp_avg"] if s else torch.zeros_like(theta[n]) for n, s in state.items()}
        v = {n: s["exp_avg_sq"] if s else torch.zeros_like(theta[n]) for n, s in state.items()}
        first = next(iter(state.values()))
        count = int(first["step"]) + 1 if first else 1
        lr = {n: torch.tensor(self.group[n]["lr"]) for n in theta}
        eps = {n: torch.tensor(self.group[n]["eps"]) for n in theta}
        ln2 = math.log(2)
        dlr = {n: torch.stack([ln2 * lr[n] * is_branch(n), ln2 * lr[n]]) for n in theta}
        deps = {n: torch.stack([ln2 * eps[n] * is_branch(n), 0 * eps[n]]) for n in theta}
        betas = {n: self.group[n]["betas"] for n in theta}

        def loss(params):
            return F.cross_entropy(functional_call(self.model, params, (x,)).flatten(0, 1), y.flatten())

        def adam(theta, m, v, lr, eps):
            g = grad(loss)(theta)
            m2 = {n: betas[n][0] * m[n] + (1 - betas[n][0]) * g[n] for n in theta}
            v2 = {n: betas[n][1] * v[n] + (1 - betas[n][1]) * g[n] * g[n] for n in theta}
            root = {n: torch.where(v2[n] > 0, torch.where(v2[n] > 0, v2[n], 1.0).sqrt(), 0.0) for n in theta}
            return ({n: theta[n] - lr[n] / (1 - betas[n][0] ** count) * m2[n]
                     / (root[n] / math.sqrt(1 - betas[n][1] ** count) + eps[n]) for n in theta}, m2, v2)
        self.primals = theta, m, v, lr, eps
        self.dtheta, self.dm, self.dv = self._transform(adam, self.dtheta, self.dm, self.dv, dlr, deps)

    def probe(self, probe: tuple[torch.Tensor, torch.Tensor], W: torch.Tensor, final: bool) -> dict:
        """At a checkpoint (W: the centred writes): per tangent the Gram of the centred write tangents (T_G), their
        cross with W (T_C), |dE|^2, the probe loss's derivative and the parameter tangent's |.|^2 per block and in
        all; at the last state also dz and the Gram R of its parts at the final stream: the readout parameters'
        (ln_f, lm_head) response, then those of dE and each dW_l through the readout (they sum to dz)."""
        idx, target = probe
        self.primals = ({n: q.detach() for n, q in self.params.items()},)

        def f(params):
            e, Wr, logits = writes(self.model, idx, params)
            return e, Wr, logits, F.cross_entropy(logits.flatten(0, 1), target.flatten())
        de, dW, dz, dloss = self._transform(f, self.dtheta)
        dWc, dec = centred(dW).flatten(2), centred(de).flatten(1)
        sq = {n: v.double().pow(2).flatten(1).sum(1) for n, v in self.dtheta.items()}
        out = {"T_G": dWc @ dWc.transpose(1, 2), "T_C": dWc @ W.T, "T_e2": dec.pow(2).sum(1), "T_probe_loss": dloss,
               "T_theta_block": torch.stack([torch.stack([sum(v[j] for n, v in sq.items() if n.startswith(f"h.{i}."))
                                                         for i in range(len(self.model.h))]) for j in range(2)]),
               "T_theta_total": sum(sq.values())}
        if final:
            with torch.no_grad():
                e, Wr, _ = writes(self.model, idx)
            h = (e + Wr.sum(0)).to(self.model.lm_head.weight.dtype)
            names = ("ln_f.weight", "ln_f.bias", "lm_head.weight")
            head = tuple(self.params[n].detach() for n in names)

            def readout(u, w, b, out):
                return F.linear(F.layer_norm(u, (u.shape[-1],), w, b, self.model.ln_f.eps), out)
            grams = []
            for j in range(2):
                zero = tuple(torch.zeros_like(q) for q in head)
                r = torch.stack([jvp(readout, (h, *head), (torch.zeros_like(h), *(self.dtheta[n][j] for n in names)))[1]]
                                + [jvp(readout, (h, *head), (u.to(h.dtype), *zero))[1]
                                   for u in torch.cat([de[j][None], dW[j]])]).flatten(1)
                grams.append(r.double() @ r.double().T)
            out |= {"dz": dz.detach(), "R": torch.stack(grams).detach()}
        return out

    def val(self, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> list[float]:
        """d/d tangent of the mean validation loss over ``batches``."""
        self.primals = ({n: q.detach() for n, q in self.params.items()},)

        def f(params):
            return torch.stack([F.cross_entropy(functional_call(self.model, params, (x,)).flatten(0, 1), y.flatten())
                                for x, y in batches]).mean()
        return self._transform(f, self.dtheta).tolist()


def digest(*arrays) -> str:
    """sha256 (16 hex) of the arrays' bytes in order: the bitwise-identity fingerprint."""
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(x.detach().numpy() if torch.is_tensor(x) else np.asarray(x)).tobytes())
    return h.hexdigest()[:16]


def state_digest(model: GPT, opt: torch.optim.Optimizer) -> str:
    """`digest` of every parameter and every optimizer state tensor (Adam's step, exp_avg, exp_avg_sq)."""
    return digest(*model.state_dict().values(), *(v for st in opt.state_dict()["state"].values() for v in st.values()))


def run(depth: int, k: float, seed: int, steps: int, log2_lr: float, width: int = WIDTH,
        traj: Path | None = None, tangent_threads: int = 0) -> dict:
    """One training run; with ``traj`` (a directory) also its `Trajectory`, saved there, and with ``tangent_threads``
    its `Tangent` (row key dval: the validation loss's tangents)."""
    torch.set_num_threads(1)
    train, val = CodeBytes("train"), CodeBytes("val")
    model, opt = model_and_optimizer(depth, k, seed, log2_lr, width)
    gen = torch.Generator().manual_seed(10_000 + seed)        # the batches: one stream per seed, shared across (L, k)
    probe = val.batch(torch.Generator().manual_seed(4242), PROBE)
    tangent = Tangent(model, opt, tangent_threads) if tangent_threads else None
    tracker = Trajectory(model, probe, steps, tangent) if traj else None
    start, status, first, losses = time.time(), "complete", {}, []
    for t in range(steps):
        lam = schedule(t, steps)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lam
        x, y = train.batch(gen, BATCH)
        if tracker:
            tracker.before(t, lam)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        losses.append(loss.item())
        if not torch.isfinite(loss):
            status = "diverged"
            break
        opt.zero_grad()
        loss.backward()
        if tracker:
            tracker.grads(losses[-1])
        if tangent:
            tangent.step(x, y)
        opt.step()
        if tracker:
            tracker.after()
        if t == 0:
            first = makeup(model, probe[0])
    else:
        if tracker:
            tracker.before(steps, math.nan)
    fingerprint = {"state_sha": state_digest(model, opt), "loss_sha": digest(np.array(losses, np.float64))}
    vgen = torch.Generator().manual_seed(999)
    floors = []                         # (H): the RMS of each held-out token's centred input to ln_f
    hook = model.ln_f.register_forward_pre_hook(lambda m, a: floors.append(centred(a[0]).pow(2).mean(-1).sqrt()))
    batches = [val.batch(vgen, BATCH) for _ in range(VAL_BATCHES)]
    with torch.no_grad():
        losses_val = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item() for x, y in batches]
    hook.remove()
    floor = torch.cat([f.flatten() for f in floors]).double()
    median = float(floor.median())
    floor = floor / median
    row = {"depth": depth, "k": k, "seed": seed, "steps": steps, "log2_lr": log2_lr, "width": width, "corpus": corpus(),
           "status": status,
           "val": float(np.mean(losses_val)) if status == "complete" else None,
           "floor": {q: float(floor.quantile(float(q))) for q in FLOOR_QUANTILES} | {"min": float(floor.min()), "median": median},
           "secs": round(time.time() - start, 1), **fingerprint, **makeup(model, probe[0]),
           **{"step1_" + key: v for key, v in first.items()}}
    if tangent and status == "complete":
        row |= {"dval": dict(zip(TANGENTS, tangent.val(batches))), "tangent_secs": round(tangent.secs, 1)}
    if tracker:
        row |= tracker.save(traj / f"L{depth}_k{k:+g}_s{seed}_T{steps}_lr{log2_lr:+g}_n{width}.npz", losses)
    return row


UNIFORM = math.log(256)          # a diverged run's val: the uniform prediction's loss


def cells(rows: list[dict]) -> tuple[list[int], dict]:
    """The seeds every cell has, and (depth, k) -> key -> per-seed array over them; a diverged run's val is `UNIFORM`
    and its makeup statistics nan. Refuses two rows of one (depth, k, seed)."""
    by = {}
    for r in rows:
        if r["status"] != "complete":
            r = {**r, **{k: math.nan for k, v in r.items() if isinstance(v, float)}, "val": UNIFORM}
        if r["seed"] in by.setdefault((r["depth"], r["k"]), {}):
            raise ValueError(f"two runs at depth {r['depth']}, k {r['k']}, seed {r['seed']}")
        by[r["depth"], r["k"]][r["seed"]] = r
    seeds = sorted(set.intersection(*(set(c) for c in by.values())))
    return seeds, {cell: {key: np.array([float(c[s][key]) for s in seeds]) for key in c[seeds[0]]
                          if isinstance(c[seeds[0]][key], (int, float))} for cell, c in by.items()}


def vertex(ks: np.ndarray, losses: np.ndarray) -> tuple[float, str]:
    """The vertex of the quadratic through the three grid points around the minimum of ``losses``, clamped to them,
    and how it was found: "interior", "clamped" (past those points), "edge" (the minimum on the grid's edge) or
    "concave" (no vertex: the minimum's grid point)."""
    m = int(np.argmin(losses))
    i = int(np.clip(m, 1, len(ks) - 2))
    a, b, _ = np.polyfit(ks[i - 1:i + 2], losses[i - 1:i + 2], 2)
    if a <= 0:
        return float(ks[m]), "concave"
    k = -b / (2 * a)
    return (float(np.clip(k, ks[i - 1], ks[i + 1])),
            "edge" if m != i else "clamped" if not ks[i - 1] <= k <= ks[i + 1] else "interior")


@functools.cache
def branch_exponents() -> tuple[Fraction, Fraction]:
    """(e_ind, e_coh): the engine's depth exponents of the branch outputs' init and lr, one pair for all of them."""
    _, derivation, _ = engine()
    law = depth_factors(derivation, ADAM, L0, 2 * L0)
    pairs = {(f.independent, f.coherent) for (name, field), f in law.factors.items()
             if is_branch(name) and name.endswith("weight") and field in ("init_std", "lr")}
    assert len(pairs) == 1, pairs
    return pairs.pop()


def log2_m(depth: int, k: float, s: np.ndarray, dt: np.ndarray) -> np.ndarray:
    """log2 m = log2 (s / d), d = dt / c, c = 2^k (L / L0)^e_coh: the makeup ratio m = c H^1/2 (up to a constant)."""
    return np.log2(s / dt) + k + float(branch_exponents()[1]) * math.log2(depth / L0)


def predicted_shift(depth: int, rho: float, rho0: float) -> dict:
    """k*(L) - k*(L0) under d6 at the measured rho_T (rho0 at L0) and at its ends (k counts over the coherent end)."""
    e_ind, e_coh = map(float, branch_exponents())
    r = math.log2(depth / L0)
    d6 = (e_ind * r + (e_coh - e_ind) * math.log2((1 + (depth - 1) * rho) / (1 + (L0 - 1) * rho0)))
    return {"d6": d6 - e_coh * r, "rho=0 end": (e_ind - e_coh) * r, "rho=1 end": 0.0}


def analyze(rows: list[dict], pair: tuple[tuple[int, float, float], tuple[int, float, float]], draws: int = 2000,
            alpha: float = 0.05) -> dict:
    """Per depth the seed-mean val curve's vertex k*, and there (linear in k) log2 m, log2 s, rho_T; the slope of
    log2 m* on log2 L (G1: 0) and k*(L) - k*(L0) against d6 at the measured rho_T and its ends; P142 §4's three signs
    for ``pair`` = ((L_a, u, u + h), (L_b, v - h, v)): F_a(u + h) < F_a(u), F_b(v - h) < F_b(v), log s_a(u) >
    log s_b(v), each at a one-sided alpha / 3 bound (simultaneous). Uncertainty: whole seeds resampled."""
    seeds, c = cells(rows)
    boots = np.random.default_rng(0).integers(0, len(seeds), (draws, len(seeds)))
    depths = sorted({d for d, _ in c})
    grid = {d: np.array(sorted(k for e, k in c if e == d)) for d in depths}
    for (d, k), cell in c.items():
        cell["log2 m"], cell["log2 s"] = log2_m(d, k, cell["s"], cell["dt"]), np.log2(cell["s"])

    def at_vertex(idx):
        out = {}
        for d in depths:
            ks = grid[d]
            k, how = vertex(ks, np.array([c[d, x]["val"][idx].mean() for x in ks]))
            out[d] = {"k*": k, "how": how, **{key: float(np.interp(k, ks, [np.nanmean(c[d, x][key][idx]) for x in ks]))
                                  for key in ("log2 m", "log2 s", "rho")}}
        return out
    point, sampled = at_vertex(np.arange(len(seeds))), [at_vertex(b) for b in boots]
    x = np.log2(depths)

    def summary(values):
        return {"point": values[0], "se": float(np.std(values[1:])),
                "ci95": [float(np.quantile(values[1:], 0.025)), float(np.quantile(values[1:], 0.975))]}
    out = {"seeds": len(seeds), "per_depth": {}}
    for d in depths:
        out["per_depth"][d] = {key: summary([f[d][key] for f in [point] + sampled])
                               for key in ("k*", "log2 m", "log2 s", "rho")}
        out["per_depth"][d]["cells"] = {f"{k:+g}": {key: float(np.nanmean(c[d, k][key])) for key in
                                                    ("val", "s", "rho", "dt", "step1_rho", "log2 m") if key in c[d, k]}
                                        for k in grid[d]}
        shifts = summary([f[d]["k*"] - f[L0]["k*"] for f in [point] + sampled])
        predicted = predicted_shift(d, point[d]["rho"], point[L0]["rho"])
        out["per_depth"][d]["vertex"] = {"point": point[d]["how"], **{
            how: float(np.mean([f[d]["how"] == how for f in sampled])) for how in ("clamped", "edge", "concave")}}
        out["per_depth"][d]["k* - k*(L0)"] = shifts
        out["per_depth"][d]["predicted k* - k*(L0) (deviation in SE)"] = {
            name: [value, (shifts["point"] - value) / shifts["se"] if shifts["se"] else None]
            for name, value in predicted.items()}
    floors = {}
    for d in depths:                    # at the grid point nearest k*: the lag-resolved Gram and (H)'s floor
        near = float(grid[d][np.argmin(abs(grid[d] - point[d]["k*"]))])
        at = {r["seed"]: r for r in rows if (r["depth"], r["k"]) == (d, near) and r["seed"] in seeds}
        if all("lag" in r for r in at.values()):
            lags = np.array([at[s]["lag"] for s in seeds]).mean(0)
            out["per_depth"][d][f"lag Gram at k={near:+g}"] = [round(float(x), 4) for x in lags]
        if all("floor" in r for r in at.values()):
            floors[d] = np.log2([at[s]["floor"]["0.001"] for s in seeds])
            out["per_depth"][d]["(H) at k*"] = {q: float(np.mean([at[s]["floor"][q] for s in seeds]))
                                                for q in (*FLOOR_QUANTILES, "min", "median")}
    if len(floors) == len(depths):
        out["slope log2 floor(0.001) on log2 L"] = summary(
            [float(np.polyfit(x, [floors[d][idx].mean() for d in depths], 1)[0])
             for idx in [np.arange(len(seeds)), *boots]])
    out["coherence models"] = coherence_models(depths, [point[d]["rho"] for d in depths], (64, 128))
    for key in ("log2 m", "log2 s", "k*"):
        out[f"slope {key} on log2 L"] = summary([float(np.polyfit(x, [f[d][key] for d in depths], 1)[0])
                                                 for f in [point] + sampled])
    # G1: log2 m* - k* is the same known function of L and rho_T* under every hypothesis, so each one's m*-slope is its
    # k*-shift slope plus that of k* - log2 m* ... equivalently d6's m*-slope is 0 and an end's is its k*-slope minus d6's
    predicted = {name: float(np.polyfit(x, [predicted_shift(d, point[d]["rho"], point[L0]["rho"])[name] for d in depths],
                                        1)[0]) for name in ("d6", "rho=0 end", "rho=1 end")}
    delta = min(abs(predicted[end] - predicted["d6"]) for end in ("rho=0 end", "rho=1 end")) / 2
    lo, hi = out["slope log2 m on log2 L"]["ci95"]
    out["G1"] = {"predicted m*-slopes": {name: value - predicted["d6"] for name, value in predicted.items()},
                 "delta": delta, "verdict": "rejected" if lo > 0 or hi < 0 else
                 "supported" if -delta < lo and hi < delta else "inconclusive"}
    (la, u, uh), (lb, vh, v) = pair
    signs = {"F_a(u+h) < F_a(u)": c[la, u]["val"] - c[la, uh]["val"],
             "F_b(v-h) < F_b(v)": c[lb, v]["val"] - c[lb, vh]["val"],
             "s_a(u) > s_b(v)": c[la, u]["log2 s"] - c[lb, v]["log2 s"]}
    out["three signs"] = {name: {"mean": float(np.nanmean(y)), "lower": float(np.quantile(
        np.nanmean(y[boots], 1), alpha / len(signs)))} for name, y in signs.items()}
    out["three signs reject flat makeup"] = all(v["lower"] > 0 for v in out["three signs"].values())
    out["makeup change"] = {f"L={la} log2 s(u+h) - log2 s(u)": float(np.nanmean(c[la, uh]["log2 s"] - c[la, u]["log2 s"])),
                            f"L={lb} log2 s(v) - log2 s(v-h)": float(np.nanmean(c[lb, v]["log2 s"] - c[lb, vh]["log2 s"]))}
    return out


COHERENCE_MODELS = {                # rho_T(L) (P151's regular regimes and the shipped drift): the model, its p0
    "plateau": (lambda L, a, b: a + b / L, (0.1, 0.0)),
    "power g": (lambda L, a, g: a * (L / L0) ** -g, (0.1, 0.1)),
    "alpha=1/2 (1/L)": (lambda L, a: a / L, (1.0,)),
}


def coherence_models(depths: list[int], rhos: list[float], at: tuple[int, ...]) -> dict:
    """Each `COHERENCE_MODELS` member fitted to rho_T(depths) by least squares, and its rho_T at ``at``."""
    from scipy.optimize import curve_fit
    out = {}
    for name, (f, p0) in COHERENCE_MODELS.items():
        fit, _ = curve_fit(f, np.array(depths, float), np.array(rhos), p0=p0)
        out[name] = {"fit": [float(x) for x in fit], **{f"rho_T({L})": float(f(L, *fit)) for L in at}}
    return out


def hypergradient(rows: list[dict]) -> dict:
    """Per depth with two factors k - delta, k + delta: the seed-paired through-training validation hypergradient
    (F(k + delta) - F(k - delta)) / (2 delta) per unit log2 factor, its t 95 % interval over seeds, and rho_T."""
    from scipy.stats import t as student
    seeds, c = cells(rows)
    out = {}
    for d in sorted({d for d, _ in c}):
        lo, hi = sorted(k for e, k in c if e == d)
        g = (c[d, hi]["val"] - c[d, lo]["val"]) / (hi - lo)
        half = student.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
        out[d] = {"k": (lo + hi) / 2, "R'": float(g.mean()), "ci95": [float(g.mean() - half), float(g.mean() + half)],
                  "rho_T": float(np.mean([c[d, k]["rho"].mean() for k in (lo, hi)]))}
    return out


def width_test(rows: list[dict], draws: int = 2000, by: str = "width") -> dict:
    """The width check of G1's L = 32 rejection (``by`` = "steps": the horizon check): per group, k*(L) at L = 4 and
    32 (as `analyze`'s vertex), the shift k*(32) - k*(4) against d6's at that group's rho_T*, and the shift's slope on
    log2 of the group's value; seeds resampled whole, paired across groups."""
    by_width = {}
    for r in rows:
        by_width.setdefault(r.get(by, WIDTH), []).append(r)
    widths = sorted(by_width)
    data = {n: cells(by_width[n]) for n in widths}
    seeds = sorted(set.intersection(*(set(s) for s, _ in data.values())))
    boots = np.random.default_rng(0).integers(0, len(seeds), (draws, len(seeds)))

    def at(n, idx):
        own, c = data[n]
        pick = np.array([own.index(s) for s in seeds])[idx]
        out = {}
        for d in (L0, 32):
            ks = np.array(sorted(k for e, k in c if e == d))
            k, how = vertex(ks, np.array([c[d, x]["val"][pick].mean() for x in ks]))
            out[d] = (k, how, float(np.interp(k, ks, [c[d, x]["rho"][pick].mean() for x in ks])))
        return out
    point = {n: at(n, np.arange(len(seeds))) for n in widths}
    sampled = [{n: at(n, b) for n in widths} for b in boots]
    shift = {n: [f[n][32][0] - f[n][L0][0] for f in [point] + sampled] for n in widths}
    x = np.log2(widths)
    slopes = [float(np.polyfit(x, [shift[n][i] for n in widths], 1)[0]) for i in range(len(sampled) + 1)]
    out = {"seeds": len(seeds), f"per {by}": {}}
    for n in widths:
        d6 = predicted_shift(32, point[n][32][2], point[n][L0][2])["d6"]
        se = float(np.std(shift[n][1:]))
        out[f"per {by}"][n] = {"k*(4)": point[n][L0][0], "k*(32)": point[n][32][0],
                               "vertices": [point[n][L0][1], point[n][32][1]], "shift": shift[n][0], "shift se": se,
                               "shift ci95": [float(np.quantile(shift[n][1:], q)) for q in (0.025, 0.975)],
                               "d6 shift": d6, "deviation in SE": (shift[n][0] - d6) / se if se else None}
    out[f"slope of shift on log2 {by}"] = {"point": slopes[0], "ci95": [float(np.quantile(slopes[1:], 0.025)),
                                                                        float(np.quantile(slopes[1:], 0.975))]}
    top = out[f"per {by}"][widths[-1]]
    lo = out[f"slope of shift on log2 {by}"]["ci95"][0]
    out["verdict"] = (f"{by} explains it" if lo > 0 and abs(top["deviation in SE"]) <= 2 else
                      f"{by} explains part of it" if lo > 0 else f"{by} does not explain it")
    return out


def vertex_loss(ks: np.ndarray, losses: np.ndarray, k: float) -> float:
    """The quadratic of `vertex` (through the three grid points around the minimum) at ``k``: the optimum's loss."""
    i = int(np.clip(np.argmin(losses), 1, len(ks) - 2))
    return float(np.polyval(np.polyfit(ks[i - 1:i + 2], losses[i - 1:i + 2], 2), k))


def uniform(rows: list[dict], keys: tuple[str, ...]) -> None:
    """Refuses rows that mix any of ``keys`` or are not at the pinned corpus."""
    for key in keys:
        if len({r.get(key) for r in rows}) != 1:
            raise ValueError(f"rows mix {key}: {sorted({str(r.get(key)) for r in rows})}")
    if rows[0].get("corpus") != PINNED:
        raise ValueError(f"rows are at corpus {rows[0].get('corpus')}, not {PINNED}")


def separation(rows: list[dict], draws: int = 2000, se_plan: dict[tuple[int, int], float] | None = None,
               rho_k: float | None = None, alpha: float = 0.05, n_final: int | None = None,
               z_final: float | None = None) -> dict:
    """Per horizon and depth L > L0: the shift k*(L) - k*(L0) against the rho = 0 end (and whether it excludes 0, the
    rho = 1 end), its residual from d6 at each draw's rho, and F*(L) - F*(L0) (the optimum's loss: does depth help?).
    rho: rho_T at the draw's vertex, or with ``rho_k`` the draw's seed mean at k = ``rho_k``. Each depth's seeds are
    resampled on their own (unpaired). Verdicts read the point vertices; both intervals holding their value is
    "undetermined (underpowered)" when the shift's SE exceeds ``se_plan[steps, L]``. A value is held by the 95 %
    interval and excluded by the 1 - ``alpha`` one (a group-sequential look's spent level); between the two the look is
    "unresolved". With ``n_final`` (that look's deep seed count at the final), stage 1's futility: the d6 / rho = 0 gap
    over the shift SE projected to ``n_final`` below ``z_final``."""
    if (n_final is None) != (z_final is None):
        raise ValueError("n_final and z_final go together (stage 1's futility)")
    uniform(rows, ("corpus", "width", "log2_lr"))
    deep = {(r["steps"], r["depth"]) for r in rows if r["depth"] != L0}
    if se_plan is not None and deep - se_plan.keys():
        raise ValueError(f"no planned SE for (steps, depth) {sorted(deep - se_plan.keys())}")
    rng = np.random.default_rng(0)
    out = {}
    for steps in sorted({r["steps"] for r in rows}):
        depths = sorted({r["depth"] for r in rows if r["steps"] == steps})
        draws_at = {}
        for d in depths:
            seeds, c = cells([r for r in rows if (r["steps"], r["depth"]) == (steps, d)])
            ks = np.array(sorted(k for _, k in c))
            if rho_k is not None and rho_k not in ks:
                raise ValueError(f"T={steps} L={d}: no rows at k = {rho_k} to read rho from")

            def at(idx):
                curve = np.array([c[d, x]["val"][idx].mean() for x in ks])
                k, how = vertex(ks, curve)
                rho = float(np.interp(k, ks, [np.nanmean(c[d, x]["rho"][idx]) for x in ks])) if rho_k is None \
                    else float(np.nanmean(c[d, rho_k]["rho"][idx]))
                return k, how, rho, vertex_loss(ks, curve, k)
            draws_at[d] = len(seeds), [at(np.arange(len(seeds)))] + [
                at(rng.integers(0, len(seeds), len(seeds))) for _ in range(draws)]
        if L0 not in draws_at:
            raise ValueError(f"no L0 = {L0} rows at {steps} steps")
        base = draws_at[L0][1]
        for d in (d for d in depths if d != L0):
            n, own = draws_at[d]
            shift = np.array([a[0] - b[0] for a, b in zip(own, base)])
            resid = shift - [predicted_shift(d, a[2], b[2])["d6"] for a, b in zip(own, base)]
            helps = np.array([a[3] - b[3] for a, b in zip(own, base)])
            rho0 = predicted_shift(d, 0.0, 0.0)["rho=0 end"]
            ci = {name: [float(np.quantile(x[1:], q)) for q in (0.025, 0.975)]
                  for name, x in (("shift", shift), ("resid", resid), ("helps", helps))}
            cx = {name: [float(np.quantile(x[1:], q)) for q in (alpha / 2, 1 - alpha / 2)]
                  for name, x in (("shift", shift), ("resid", resid))}
            holds = lambda c, v: c[0] <= v <= c[1]
            d6_ok, d6_out = holds(ci["resid"], 0), not holds(cx["resid"], 0)
            rho0_ok, excludes = holds(ci["shift"], rho0), not holds(cx["shift"], rho0)
            edge = "edge" in (own[0][1], base[0][1])
            finite = all(np.isfinite(v).all() for v in [*ci.values(), *cx.values()])
            se = float(np.std(shift[1:]))
            out[f"T={steps} L={d}"] = {
                "seeds (L0, L)": [draws_at[L0][0], n], "vertices": [base[0][1], own[0][1]],
                "k* se (L0, L)": [float(np.std([f[0] for f in x[1:]])) for x in (base, own)],
                "k*(L0), k*(L)": [base[0][0], own[0][0]], "rho (L0, L)": [base[0][2], own[0][2]],
                "rho read at": "vertex" if rho_k is None else f"k={rho_k:g}",
                "shift": float(shift[0]), "shift se": se, "shift ci95": ci["shift"],
                **({f"shift ci{1 - alpha:.4g}": cx["shift"], f"shift - d6 ci{1 - alpha:.4g}": cx["resid"]}
                   if alpha != 0.05 else {}),
                "rho=1 end excluded": not ci["shift"][0] <= 0 <= ci["shift"][1],
                "d6 shift": float(shift[0] - resid[0]), "rho=0 end": rho0,
                "shift - d6": float(resid[0]), "shift - d6 se": float(np.std(resid[1:])), "shift - d6 ci95": ci["resid"],
                "F*(L) - F*(L0)": float(helps[0]), "F* ci95": ci["helps"],
                "depth helps": "yes" if ci["helps"][1] < 0 else "no" if ci["helps"][0] > 0 else "unresolved",
                "draws edge / concave (L0, L)": [[float(np.mean([f[1] == how for f in x[1:]])) for how in ("edge", "concave")]
                                                 for x in (base, own)],
                "verdict": "undetermined (non-finite interval)" if not finite else
                           "undetermined (edge vertex)" if edge else
                           "d6 separated from rho=0" if d6_ok and excludes else
                           ("undetermined (underpowered)" if se_plan is not None and se > se_plan[steps, d] else
                            "not separated") if d6_ok and rho0_ok else
                           "not separated (d6 rejected, rho=0 end not)" if d6_out and rho0_ok else
                           "undetermined (d6 and rho=0 end both rejected)" if d6_out and excludes else
                           "unresolved at this look"}
            if n_final is not None:
                gap = abs(rho0 - float(shift[0] - resid[0]))
                z_proj = gap / (se * math.sqrt(n / n_final))
                out[f"T={steps} L={d}"]["futility"] = {"projected z": z_proj, "futile": z_proj < z_final}
    return out


SLOPE_VERDICTS = {("0", "+"): "d6", ("-", "0"): "rho0", ("+", "+"): "neither", ("-", "-"): "neither",
                  ("-", "+"): "neither (between the points)"}     # (S_d6, S_rho0) signs; p_d6 < p_rho0


def slope_verdict(signs: tuple[str, str], curved: bool) -> str:
    """Test 12's verdict on the signs of (S_d6, S_rho0): "0", "+", "-" or "?" (between 1.96 and the look's boundary)."""
    if not curved:
        return "undetermined (no curvature)"
    if signs in SLOPE_VERDICTS:
        return SLOPE_VERDICTS[signs]
    return "not separated" if "?" in signs or signs == ("0", "0") else \
        "not separated (inconsistent with positive curvature)"


def local_slope(rows: list[dict], p4: float, p_d6: float, p_rho0: float, z: float, draws: int = 2000,
                n_final: int | None = None, z_final: float | None = None) -> dict:
    """Test 12: seed-paired secant slopes R_d(p) = (F(p + d) - F(p - d)) / 2d at L = 64 (d = 1 at p_d6, p_rho0; d = 2 at
    their midpoint) and at L0 (d = 1, 2 at p4). The cubic term b = (R_2 - R_1) / 3 is removed and the curvatures c are
    F'' of the seed-mean cubic through each depth's points; S_H = (R_1(p_H) - b) - c_L / c_L0 (R_1(p4) - b_L0) is 0
    under H. Depths resampled on their own. Each S is "0" (|z| <= 1.96), "+" / "-" (beyond ``z``) or "?"; with
    ``n_final``, stage 1's futility: c_L <= 0, or c_L (p_rho0 - p_d6) / (max SE sqrt(n / n_final)) < ``z_final``."""
    if (n_final is None) != (z_final is None):
        raise ValueError("n_final and z_final go together (stage 1's futility)")
    mid = (p_d6 + p_rho0) / 2
    need = {L0: [p4 + d for d in (-2, -1, 1, 2)], 64: [p_d6 - 1, p_d6 + 1, p_rho0 - 1, p_rho0 + 1, mid - 2, mid + 2]}
    if len({(r["steps"], r["corpus"], r["width"], r["log2_lr"]) for r in rows}) != 1 or rows[0]["corpus"] != PINNED:
        raise ValueError("rows mix steps, corpus, width or log2_lr, or are not at the pinned corpus")
    val = {}
    for L, ks in need.items():
        seeds, c = cells([{**r, "k": round(r["k"], 6)} for r in rows if r["depth"] == L])
        missing = [k for k in ks if (L, round(k, 6)) not in c]
        if missing:
            raise ValueError(f"L = {L}: no rows at k = {missing}")
        val[L] = len(seeds), np.stack([c[L, round(k, 6)]["val"] for k in ks])
    rng = np.random.default_rng(0)

    def stats(i64, i4, corrected=True):
        m, m4 = val[64][1][:, i64].mean(1), val[L0][1][:, i4].mean(1)
        r_d, r_r, r_2 = (m[1] - m[0]) / 2, (m[3] - m[2]) / 2, (m[5] - m[4]) / 4
        q_1, q_2 = (m4[2] - m4[1]) / 2, (m4[3] - m4[0]) / 4
        b, b0 = ((r_2 - (r_d + r_r) / 2) / 3, (q_2 - q_1) / 3) if corrected else (0.0, 0.0)
        c = np.polyval(np.polyder(np.polyfit(need[64], m, 3), 2), mid)
        c0 = np.polyval(np.polyder(np.polyfit(need[L0], m4, 3), 2), p4)
        return {"S_d6": r_d - b - c / c0 * (q_1 - b0), "S_rho0": r_r - b - c / c0 * (q_1 - b0),
                "shift": mid - ((r_d + r_r) / 2 - b) / c - p4 + (q_1 - b0) / c0, "b_L": b, "b_L0": b0, "c_L": c, "c_L0": c0}
    n, n0 = val[64][0], val[L0][0]
    out = {"seeds (L0, L)": [n0, n], "points": {"p4": p4, "p_d6": p_d6, "p_rho0": p_rho0, "mid": mid}}
    boots = [(rng.integers(0, n, n), rng.integers(0, n0, n0)) for _ in range(draws)]
    for corrected in (True, False):
        point = stats(np.arange(n), np.arange(n0), corrected)
        drawn = [stats(a, b, corrected) for a, b in boots]
        res = {key: {"point": float(v), "se": float(np.std([d[key] for d in drawn])),
                     "ci95": [float(np.quantile([d[key] for d in drawn], q)) for q in (0.025, 0.975)]}
               for key, v in point.items()}
        sign = {}
        for key in ("S_d6", "S_rho0"):
            t = res[key]["point"] / res[key]["se"]
            sign[key] = "0" if abs(t) <= 1.96 else "+" if t > z else "-" if t < -z else "?"
            res[key]["z"] = float(t)
        res["signs (d6, rho0)"] = pair = (sign["S_d6"], sign["S_rho0"])
        res["verdict"] = slope_verdict(pair, min(point["c_L"], point["c_L0"]) > 0)
        out["corrected" if corrected else "uncorrected"] = res
    if n_final is not None:
        cor = out["corrected"]
        se = max(cor["S_d6"]["se"], cor["S_rho0"]["se"]) * math.sqrt(n / n_final)
        z_proj = cor["c_L"]["point"] * (p_rho0 - p_d6) / se
        out["futility"] = {"projected z": float(z_proj), "futile": bool(cor["c_L"]["point"] <= 0 or z_proj < z_final)}
    return out


def regret(rows: list[dict], draws: int = 2000) -> dict:
    """Per horizon and depth L > L0, the loss each candidate factor transfers to, over L's best grid point: the
    candidate k = k*(L0) + shift (shift: the rho = 1 end, d6 at the seeds' rho at k = 0, the rho = 0 end), F_L read off
    the seed-mean curve by linear interpolation; depths resampled on their own. Validates; sets no rule."""
    uniform(rows, ("corpus", "width", "log2_lr"))
    rng = np.random.default_rng(0)
    out = {}
    for steps in sorted({r["steps"] for r in rows}):
        curves = {}
        for d in sorted({r["depth"] for r in rows if r["steps"] == steps}):
            seeds, c = cells([r for r in rows if (r["steps"], r["depth"]) == (steps, d)])
            ks = np.array(sorted(k for _, k in c))
            if 0 not in ks:
                raise ValueError(f"T={steps} L={d}: no k = 0 rows for rho")
            curves[d] = ks, np.stack([c[d, k]["val"] for k in ks]), c[d, 0.0]["rho"]
        if L0 not in curves:
            raise ValueError(f"no L0 = {L0} rows at {steps} steps")
        ks0, f0, rho0 = curves[L0]
        for d, (ks, f, rho) in curves.items():
            if d == L0:
                continue

            def at(i0, i):
                k4 = vertex(ks0, f0[:, i0].mean(1))[0]
                curve = f[:, i].mean(1)
                ends = predicted_shift(d, float(np.nanmean(rho[i])), float(np.nanmean(rho0[i0])))
                return {name: (float(np.interp(k4 + shift, ks, curve) - curve.min()), ks[0] <= k4 + shift <= ks[-1])
                        for name, shift in (("rho=1 end", ends["rho=1 end"]), ("d6 at k=0", ends["d6"]),
                                            ("rho=0 end", ends["rho=0 end"]))}
            n0, n = f0.shape[1], f.shape[1]
            point = at(np.arange(n0), np.arange(n))
            drawn = [at(rng.integers(0, n0, n0), rng.integers(0, n, n)) for _ in range(draws)]
            out[f"T={steps} L={d}"] = {"seeds (L0, L)": [n0, n], "grid": [float(ks[0]), float(ks[-1])], **{
                name: {"regret": v, "ci95": [float(np.quantile([x[name][0] for x in drawn], q)) for q in (0.025, 0.975)],
                       "inside grid": inside} for name, (v, inside) in point.items()}}
    return out


def lr_tune(rows: list[dict], draws: int = 2000) -> dict:
    """Test 14's joint vertex at L0: per base log2 lr the seed-mean curve's k vertex and its loss (`vertex_loss`), then
    the vertex in log2 lr of those losses (`vertex`), and k* there (linear between the lrs' vertices). Seeds common to
    every (lr, k) cell, resampled whole."""
    uniform(rows, ("corpus", "width"))
    lrs = np.array(sorted({r["log2_lr"] for r in rows}))
    if len({r["depth"] for r in rows} | {L0}) != 1 or len({r["steps"] for r in rows}) != 1 or len(lrs) < 3:
        raise ValueError("lr_tune reads one horizon's L0 rows at three or more base lrs")
    per = {lr: cells([r for r in rows if r["log2_lr"] == lr]) for lr in lrs}
    seeds = sorted(set.intersection(*(set(s) for s, _ in per.values())))
    vals = {lr: (np.array(sorted(k for _, k in c)), [s.index(x) for x in seeds], c) for lr, (s, c) in per.items()}

    def at(idx):
        ks_v, fs_v, hows = [], [], []
        for lr in lrs:
            ks, pos, c = vals[lr]
            curve = np.array([c[L0, k]["val"][pos][idx].mean() for k in ks])
            k, how = vertex(ks, curve)
            ks_v.append(k)
            fs_v.append(vertex_loss(ks, curve, k))
            hows.append(how)
        lr_star, how = vertex(lrs, np.array(fs_v))
        return lr_star, how, float(np.interp(lr_star, lrs, ks_v)), ks_v, fs_v, hows
    rng = np.random.default_rng(0)
    point = at(np.arange(len(seeds)))
    drawn = [at(rng.integers(0, len(seeds), len(seeds))) for _ in range(draws)]
    ci = lambda i: [float(np.quantile([d[i] for d in drawn], q)) for q in (0.025, 0.975)]
    return {"seeds": len(seeds), "log2 lr": lrs.tolist(), "k* per lr": point[3], "k* how per lr": point[5],
            "F* per lr": point[4],
            "lr*": point[0], "lr* how": point[1], "lr* ci95": ci(0), "k*(L0) at lr*": point[2], "k* ci95": ci(2)}


def full(tri: np.ndarray) -> np.ndarray:
    """The symmetric matrices whose upper triangles (np.triu_indices) are the rows of ``tri``."""
    L = round((math.sqrt(8 * tri.shape[-1] + 1) - 1) / 2)
    out = np.zeros((*tri.shape[:-1], L, L))
    iu = np.triu_indices(L)
    out[..., iu[0], iu[1]] = tri
    out[..., iu[1], iu[0]] = tri
    return out


def synthetic(z: np.ndarray, dz: np.ndarray, y: np.ndarray, ks: np.ndarray) -> np.ndarray:
    """Per seed (leading axis) and factor k, the probe tokens' mean CE(z + (2^k - 1) / ln 2 dz, y)."""
    out = np.empty((len(z), len(ks)))
    for i, k in enumerate(ks):
        logits = torch.from_numpy(z + (2.0 ** k - 1) / math.log(2) * dz)
        out[:, i] = F.cross_entropy(logits.flatten(1, 2).transpose(1, 2), torch.from_numpy(y).flatten(1),
                                    reduction="none").mean(1).numpy()
    return out


def d6g(grid: list[dict], k0: list[dict], fd: list[dict], fdlr: list[dict], npz: dict[str, Path],
        draws: int = 2000) -> dict:
    """D6g (`d6_makeup_preregistration.md`): per horizon and L > L0 the predicted shifts k*(L) - k*(L0), primary
    (the affine synthetic CE from dz/dk: jvp and the +-1/4 central difference), secondary (P, P_ln) and comparators
    (d6 at rho_W(T) and at the schedule-weighted one-step Gram), scored against `separation` on the fresh ``grid``.
    ``k0``: the complete k = 0 rows (with or without a tangent); ``fd`` / ``fdlr``: complete rows at k = +-1/4 / at
    log2 lr = -7 +- 1/4 (paired seeds); ``npz``: traj_sha -> path. The jvp curve is reported only where every seed's
    dz_T is finite."""
    measured = separation(grid, draws)
    load = functools.cache(lambda sha: dict(np.load(npz[sha])))
    cells = {}
    for r in k0:
        assert r["k"] == 0 and r["status"] == "complete", r["traj_file"]
        cells.setdefault((r["steps"], r["depth"]), []).append(r)
    pairs = {(r["steps"], r["depth"], r["seed"], r["k"]): r for r in fd}
    lr_pairs = {(r["steps"], r["depth"], r["seed"], r["log2_lr"]): r for r in fdlr}
    rng = np.random.default_rng(0)
    est = {}
    for (T, L), rs in sorted(cells.items()):
        rs = sorted(rs, key=lambda r: r["seed"])
        ks = np.array(sorted({r["k"] for r in grid if (r["steps"], r["depth"]) == (T, L)}))
        data = [load(r["traj_sha"]) for r in rs]
        z, y = np.stack([d["z"] for d in data]).astype(np.float64), np.stack([d["y"] for d in data])
        jvp_ok = all("dz" in d and np.isfinite(d["dz"]).all() for d in data)
        curves = {"jvp": synthetic(z, np.stack([d["dz"][0] for d in data]).astype(np.float64), y, ks)} if jvp_ok else {}

        def central(table, key, shift):
            missing = [(r["seed"], s) for r in rs for s in (key + shift, key - shift) if (T, L, r["seed"], s) not in table]
            if missing:
                raise ValueError(f"T={T} L={L}: no paired rows for (seed, value) {missing}")
            zs = [load(table[T, L, r["seed"], s]["traj_sha"])["z"].astype(np.float64)
                  for r in rs for s in (key + shift, key - shift)]
            return np.stack([(a - b) / (2 * shift) for a, b in zip(zs[::2], zs[1::2])])
        curves["fd"] = synthetic(z, central(pairs, 0.0, 0.25), y, ks)
        boot = [np.arange(len(rs))] + [rng.integers(0, len(rs), len(rs)) for _ in range(draws)]
        us = np.arange(-2, 2.01, 0.5)
        lr_curve = synthetic(z, central(lr_pairs, rs[0]["log2_lr"], 0.25), y, us)
        heff = sum(sum(w * g for w, g in zip(weights(d), full(d["G_U"])[:-1])) for d in data)
        est[T, L] = {"seeds": [r["seed"] for r in rs], "ks": ks,
                     **{f"k*({how})": [vertex(ks, c[b].mean(0)) for b in boot] for how, c in curves.items()},
                     "u*": vertex(us, lr_curve.mean(0)),
                     "P": float(np.mean([full(d["G_D0"][-1]).sum() for d in data])),
                     "P_ln": float(np.mean([d["P_ln"][-1] for d in data])),
                     "rho_W": float(np.mean([r["traj_rho_W"][-1] for r in rs])), "rho_eff": ratio(torch.from_numpy(heff)),
                     "jvp": "finite" if jvp_ok else "dz_T absent or non-finite"}
    out = {}
    for (T, L), e in est.items():
        if L == L0 or (T, L0) not in est:
            continue
        b, half = est[T, L0], 0.5 * math.log2(L / L0)
        m = measured[f"T={T} L={L}"]
        predicted = {how: [a[0] - c[0] for a, c in zip(e[f"k*({how})"], b[f"k*({how})"])] for how in ("jvp", "fd")
                     if f"k*({how})" in e and f"k*({how})" in b}
        point = {f"primary ({how})": v[0] for how, v in predicted.items()} | {
            "secondary P": 0.5 * math.log2(b["P"] / e["P"]), "secondary P_ln": 0.5 * math.log2(b["P_ln"] / e["P_ln"]),
            "d6 at rho_W(k=0)": predicted_shift(L, e["rho_W"], b["rho_W"])["d6"],
            "d6 at H_eff": predicted_shift(L, e["rho_eff"], b["rho_eff"])["d6"]}
        sign = lambda v: int(np.sign(v - half))
        out[f"T={T} L={L}"] = {
            "measured shift": m["shift"], "measured ci95": m["shift ci95"], "measured vertices": m["vertices"],
            "rho=0 end": half, "measured sign vs rho=0 end": sign(m["shift"]),
            "predictions": {name: {"shift": v, "in measured ci95": m["shift ci95"][0] <= v <= m["shift ci95"][1],
                                   "sign vs rho=0 end": sign(v), "sign agrees": sign(v) == sign(m["shift"])}
                            for name, v in point.items()},
            "primary se": {how: float(np.std(v[1:])) for how, v in predicted.items()},
            "primary vertices (L0, L)": {how: [b[f"k*({how})"][0][1], e[f"k*({how})"][0][1]] for how in predicted},
            "lr diagnostic u* (L0, L)": [b["u*"], e["u*"]],
            "rho_W, rho_eff (L0, L)": [[b["rho_W"], e["rho_W"]], [b["rho_eff"], e["rho_eff"]]],
            "jvp (L0, L)": [b["jvp"], e["jvp"]]}
    return out


def weights(d: dict) -> np.ndarray:
    """H_eff's checkpoint weights: the schedule value times the trapezoid width in steps, over the states a step left."""
    t = d["t"][:-1]
    width = np.diff(t, prepend=t[0], append=t[-1])
    return d["lam"][:-1] * (width[:-1] + width[1:]) / 2


def gate(rows: list[dict]) -> dict:
    """Per (L, T, tangent, delta): the seed-paired central difference (F(+delta) - F(-delta)) / (2 delta) of the
    validation loss at k = 0, log2 lr = -7 against the k = 0 rows' jvp `dval`."""
    base = {(r["depth"], r["steps"], r["seed"]): r for r in rows if "dval" in r and r["k"] == 0}
    plain = {(r["depth"], r["steps"], r["seed"], r["k"], r["log2_lr"]): r["val"] for r in rows
             if "dval" not in r and r["status"] == "complete"}
    out = {}
    for (L, T, seed), r in sorted(base.items()):
        for name, at in (("k", lambda d: (d, r["log2_lr"])), ("log2_lr", lambda d: (0.0, r["log2_lr"] + d))):
            for delta in (0.25, 0.0625):
                up, dn = plain.get((L, T, seed, *at(delta))), plain.get((L, T, seed, *at(-delta)))
                if up is not None and dn is not None:
                    out.setdefault(f"L={L} T={T} {name} delta={delta}", []).append(
                        ((up - dn) / (2 * delta), r["dval"][name]))
    return {cell: {"seeds": len(v), "fd mean": float(np.mean([a for a, _ in v])),
                   "jvp mean": float(np.mean([b for _, b in v])),
                   "paired diff se": float(np.std([a - b for a, b in v], ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None,
                   "per seed (fd, jvp)": v} for cell, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "analyze", "hypergradient", "width", "separation", "interim", "corpus",
                                    "corpus-build", "d6g", "gate", "slope", "regret", "lrtune"))
    ap.add_argument("out")
    ap.add_argument("--depths")
    ap.add_argument("--ks")
    ap.add_argument("--seeds")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--log2-lr", type=float)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--width", type=int, default=WIDTH)
    ap.add_argument("--by", choices=("width", "steps"), default="width", help="the width command's grouping")
    ap.add_argument("--pair", help="L_a:u:u+h,L_b:v-h:v")
    ap.add_argument("--se-plan", help="T:L:SE,...: separation's planned shift SE per cell")
    ap.add_argument("--rho-k", type=float, help="separation: read d6's rho at this k (seed mean), not at the vertex")
    ap.add_argument("--alpha", type=float, default=0.05, help="separation: the exclusion level (a look's spent alpha)")
    ap.add_argument("--points", help="slope: p4:p_d6:p_rho0")
    ap.add_argument("--z", type=float, help="slope: this look's boundary")
    ap.add_argument("--n-final", type=int, help="slope / separation, stage 1: the final deep seed count (futility)")
    ap.add_argument("--z-final", type=float, help="slope / separation, stage 1: the final boundary (futility)")
    ap.add_argument("--corpus", help="a corpus-build root (default: this Python's library directory)")
    ap.add_argument("--traj", type=Path, help="run: record each run's `Trajectory` into this directory")
    ap.add_argument("--tangent-threads", type=int, default=0, help="run (with --traj): carry the `Tangent` on N threads")
    a = ap.parse_args()
    if a.corpus:
        os.environ["D6_CORPUS"] = a.corpus
    if a.cmd == "corpus-build":
        build_corpus(Path(a.out))
        os.environ["D6_CORPUS"] = a.out
        print(corpus())
        if corpus() != PINNED:
            sys.exit(f"built corpus is not the pinned {PINNED}")
        return
    if a.cmd == "corpus":
        print(corpus())
        return
    if a.cmd == "width":
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())
                if r["depth"] in (L0, 32) and r["seed"] < 8]
        print(json.dumps(width_test(rows, by=a.by), indent=1))
        return
    if a.cmd in ("d6g", "gate"):   # OUT: comma-separated row files (role from the name: tan*, fdlr*, fd*, else grid)
        files = {path: [json.loads(line) for line in Path(path).read_text().splitlines()] for path in a.out.split(",")}
        if a.cmd == "gate":
            print(json.dumps(gate([r for rows in files.values() for r in rows]), indent=1))
            return
        if a.traj is None:
            sys.exit("d6g needs --traj ROOT (the npz files, found by traj_sha)")
        npz = {hashlib.sha256(f.read_bytes()).hexdigest()[:16]: f for f in a.traj.rglob("*.npz")}
        role = {path: next((name for name in ("tan", "fdlr", "fd") if Path(path).name.startswith(name)), "grid")
                for path in files}
        pick = {name: [r for path, rows in files.items() if role[path] == name for r in rows]
                for name in ("tan", "fdlr", "fd", "grid")}
        dropped = {(r["depth"], r["steps"], r["seed"]) for name in ("tan", "fdlr", "fd") for r in pick[name]
                   if r["status"] != "complete"}       # a diverged k = 0 or paired seed leaves its cell's estimators
        keep = {name: [r for r in pick[name] if (r["depth"], r["steps"], r["seed"]) not in dropped]
                for name in ("tan", "fdlr", "fd")}
        out = d6g(pick["grid"], keep["tan"], keep["fd"], keep["fdlr"], npz)
        print(json.dumps({"dropped (L, T, seed)": sorted(dropped), **out}, indent=1, default=lambda x: x.tolist()))
        return
    if a.cmd == "lrtune":
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())]
        print(json.dumps(lr_tune(rows), indent=1))
        return
    if a.cmd == "regret":
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())]
        print(json.dumps(regret(rows), indent=1))
        return
    if a.cmd == "slope":
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())]
        print(json.dumps(local_slope(rows, *map(float, a.points.split(":")), a.z, n_final=a.n_final, z_final=a.z_final),
                         indent=1))
        return
    if a.cmd in ("separation", "interim"):
        rows = [r for path in a.out.split(",") for r in map(json.loads, Path(path).read_text().splitlines())]
        plan = {(int(t), int(d)): float(se) for t, d, se in (p.split(":") for p in a.se_plan.split(","))} \
            if a.se_plan else None
        out = separation(rows, se_plan=plan, rho_k=a.rho_k, alpha=a.alpha, n_final=a.n_final, z_final=a.z_final)
        if a.cmd == "interim":           # the blinded look: seeds and standard errors only
            keys = ("seeds (L0, L)", "k* se (L0, L)", "shift se")
            out = {cell: {key: v[key] for key in keys} for cell, v in out.items()}
        print(json.dumps(out, indent=1))
        return
    if a.cmd == "hypergradient":
        print(json.dumps(hypergradient([json.loads(line) for line in Path(a.out).read_text().splitlines()]),
                         indent=1))
        return
    if a.cmd == "analyze":
        pair = tuple((int(d), float(x), float(y)) for d, x, y in (p.split(":") for p in a.pair.split(",")))
        rows = [r for r in map(json.loads, Path(a.out).read_text().splitlines()) if r.get("width", WIDTH) == a.width]
        print(json.dumps(analyze(rows, pair), indent=1, default=str))
        return
    if corpus() != PINNED:
        sys.exit(f"corpus {corpus()} is not the pinned {PINNED}: run corpus-build ROOT and pass --corpus ROOT")
    seeds = [int(s) for r in a.seeds.split(",") for s in (range(*map(int, r.split(":"))) if ":" in r else [r])]
    jobs = [(int(d), float(k), s) for d in a.depths.split(",") for k in a.ks.split(",") for s in seeds]
    out = Path(a.out)
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    done = {(r["depth"], r["k"], r["seed"], r["steps"], r["log2_lr"], r.get("width", WIDTH)) for r in rows}
    if a.traj and any("traj_file" not in r for r in rows) or a.tangent_threads and any("dval" not in r for r in rows):
        sys.exit(f"{out} holds rows without the requested trajectory or tangent: use a fresh OUT")
    if a.tangent_threads and not a.traj:
        sys.exit("--tangent-threads needs --traj")
    todo = sorted((j for j in jobs if j + (a.steps, a.log2_lr, a.width) not in done), key=lambda j: -j[0])
    engine()
    out.parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn" if a.tangent_threads else "fork")   # threads after fork hang
    with ProcessPoolExecutor(a.workers, mp_context=context) as pool, out.open("a") as f:
        n = len(todo)
        for row in pool.map(run, *zip(*todo), [a.steps] * n, [a.log2_lr] * n, [a.width] * n, [a.traj] * n,
                            [a.tangent_threads] * n) if todo else ():
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(json.dumps({"rows": len(rows) + len(todo)}))


if __name__ == "__main__":
    main()
