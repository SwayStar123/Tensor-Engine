"""Gradient noise scale B_noise(t) along the shipped lr-free runs (todo P1.9a), without perturbing them.

Trains `EngineOptimizer(lr_free=True, anytime=True)` (``--method dog``: constant-angle DoG) on the HyperP geometry
with the shipped code path of two tasks:

* ``gpt``: the `experiments.anytime_eval` transformer (`setup`, TinyStories bytes, batch 16 x 128, width = multiplier
  of d_model 64, depth multiplier of the 2-block stream);
* ``vit``: `experiments.xarch_common` ViT on CIFAR-10 via `make_arm` (width = d_model, depth = blocks, batch 128).

At scheduled steps (every 10 up to 300, every 50 up to 2000, every 200 after, and at the step the confinement
detector fires, when ``opt.t0`` first becomes non-None) it measures, at the current parameters, per-parameter
gradients of K = ``--micro`` micro-batches of the training batch size B with a SEPARATE generator (the training
batch stream is untouched; `torch.autograd.grad`, so no ``.grad`` is written; BatchNorm statistics are restored;
Dropout is refused). McCandlish et al. App. A with B_small = B, B_big = K B:

    |G|^2   = (K |G_big|^2 - mean_i |G_i|^2) / (K - 1)
    tr(Sigma) = B K (mean_i |G_i|^2 - |G_big|^2) / (K - 1)         B_simple = tr(Sigma) / |G|^2   (examples)

in four metrics |x|_P^2 = x^T P x. Raw terms S = mean_i |G_i|_P^2 and Bg = |G_big|_P^2 are logged, so analyses can
pool probes as a ratio of sums:

* ``euclid``: P = I;
* ``adam``: diagonal P = 1 / (sqrt(v_hat) + eps) with v the PROBE'S OWN proxy: an EMA (beta2 0.99, bias-corrected) of
  the squared training gradient, updated after backward, before ``opt.step()`` (the optimizer's state is not touched;
  eps is the parameter group's eps). Unavailable at step 0;
* ``spectral``: for matrices (as the optimizer views them: ``out_ndim`` leading dims are rows, stacks of
  ``group_ndim`` members are batched) P from the big-batch gradient, |X|_P^2 = tr(X^T (G G^T + delta I)^(-1/2) X),
  delta = 1e-6 x the mean eigenvalue. Deviation: for tall matrices (rows > cols) the Gram of the SMALLER side is used
  (P on the right, tr(X (G^T G + delta I)^(-1/2) X^T)), since G G^T is rank deficient there and delta^(-1/2) would
  weight the null space (where the noise lives) by ~1e3. Vectors (and matrices with a unit side) use ``adam``.
  CAVEAT: P comes from G_big, which also enters |G_big|_P^2 and (as their mean) the G_i: the estimator's unbiasedness
  needs P independent of the measured gradients, so ``spectral`` is biased (|G_big|_P^2 contains the noise's nuclear
  norm). It is the spec'd metric, logged as is;
* ``spectral_cf``: the cross-fitted version (``--no-crossfit`` disables it): the K micro-batches split in two halves A,
  B; the half B gradients are measured in P built from half A's mean and vice versa (vectors: ``adam``), so P is
  independent of what it measures. Same estimator with K_eff = K // 2 per fold (the logged ``k``). Costs a second
  eigendecomposition per matrix and needs K >= 4.

Reported overall (summed over parameters), per parameter-group name with block indices stripped (``W_q__3`` ->
``W_q``, ``blocks.3.fc1.weight`` -> ``blocks.*.fc1.weight``), and per coarse category inferred from the group's
transform / sphere flags and the tensor's shape, not from names: ``vector`` (not a matrix), ``hidden`` (matrix whose
transform's update structure is "flat": Muon-like), ``head`` (other matrix on a sphere), ``embedding`` (other matrix,
free). The names are used only as labels. Negative |G|^2 estimates are not clipped: the raw terms are logged, the
estimate is null (``bn``) when |G|^2 <= 0, a negative ``bn`` (tr < 0) is logged as is, and the report counts both.

Also logged per probe: the EMA of the training loss (``loss_ema``), the mean loss of the probe's micro-batches
(``probe_loss``, same parameters as the estimate), ``opt.angle``, ``t0``, ``eta0``, DoG's ``r_max`` and the walk.
GPT val loss every ``--eval-every`` steps (default 500). One json line per probe / eval, one summary line per run
(resumable: finished runs are skipped).

``--bnoise-schedule`` (candidate, off by default): after the switch drive the angle by
eta = eta0 sqrt((1 + Bn(t0) / B) / (1 + Bn(t) / B)), Bn the metric's estimate from EMAs (``--bnoise-decay``) of the
raw terms over probes (held between probes; held at the last valid value when the EMA's |G|^2 <= 0), by resetting
``opt.eta0`` before each step so that ``opt.angle`` is the desired value (angle = eta0 * sde.anytime(...)["lr"]).

    python -m experiments.noise_probe --task gpt --widths 1,2,4,8 --depth 1 --seeds 0,1,2 --steps 8000 --out results/noise_probe.jsonl
    python -m experiments.noise_probe --task vit --widths 64,128,256,512 --seeds 0,1,2 --steps 8000 --out results/noise_probe.jsonl
    python -m experiments.noise_probe --task gpt --widths 1 --seeds 0 --steps 20 --no-probe --out ...    # identity check
    python -m experiments.noise_probe --report --out results/noise_probe.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

METRICS = ("euclid", "adam", "spectral", "spectral_cf")
ADAM_BETA2 = 0.99
LOSS_DECAY = 0.98
GPT_STEPS = (1000, 2000, 4000, 8000, 16000)


# ----- the estimator ----------------------------------------------------------------------------------------------

def estimate(S: float, G: float, K: float, B: float):
    """(|G|^2, tr Sigma, B_simple) from S = mean_i |G_i|^2 (batch B) and G = |G_big|^2 (batch K B). B_simple is None when
    the |G|^2 estimate is not positive; it is negative when tr Sigma < 0 (both are logged, never clipped)."""
    sig = (K * G - S) / (K - 1)
    tr = B * K * (S - G) / (K - 1)
    return sig, tr, (tr / sig if sig > 0 else None)


def scheduled(step: int, every: int | None = None) -> bool:
    if every:
        return step % every == 0
    if step <= 300:
        return step % 10 == 0
    return step % (50 if step <= 2000 else 200) == 0


# ----- metrics (P) ------------------------------------------------------------------------------------------------

def sq(x: torch.Tensor, weight: torch.Tensor | None = None) -> float:
    x = x.float()
    return float((x * x if weight is None else x * x * weight).sum(dtype=torch.float64))


class Whitener:
    """|X|_P^2 = tr(X^T (G G^T + delta I)^(-1/2) X) for the rows x cols matrices of a (members, rows, cols) view of G
    (the smaller side's Gram, see the module docstring); delta = delta_rel x the mean eigenvalue."""

    def __init__(self, g: torch.Tensor, members: int, rows: int, delta_rel: float):
        self.members, self.rows = members, rows
        m = g.reshape(members, rows, -1).double()
        self.left = m.shape[1] <= m.shape[2]
        gram = m @ m.transpose(1, 2) if self.left else m.transpose(1, 2) @ m
        lam, self.Q = torch.linalg.eigh(gram)
        lam = lam.clamp_min(0)
        delta = (delta_rel * lam.mean(dim=1, keepdim=True)).clamp_min(1e-30)
        self.scale = (lam + delta).pow(-0.25)

    def __call__(self, x: torch.Tensor) -> float:
        m = x.reshape(self.members, self.rows, -1).double()
        y = (self.Q.transpose(1, 2) @ m) * self.scale[:, :, None] if self.left else (m @ self.Q) * self.scale[:, None, :]
        return float(y.pow(2).sum())


class AdamProxy:
    """The probe's own proxy of Adam's second moment: EMA (beta2) of the squared training gradient, bias-corrected."""

    def __init__(self, params, beta2: float = ADAM_BETA2):
        self.params, self.beta2, self.n = params, beta2, 0
        self.v = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def update(self) -> None:
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.params]
        torch._foreach_mul_(self.v, self.beta2)
        torch._foreach_addcmul_(self.v, grads, grads, value=1 - self.beta2)
        self.n += 1

    def weight(self, j: int, eps: float) -> torch.Tensor:
        return 1 / ((self.v[j] / (1 - self.beta2 ** self.n)).sqrt() + eps)


def strip(name: str) -> str:
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "*", re.sub(r"__\d+$", "", name))


def structure_of(group) -> str:
    s = group["transform"].structure
    return str(getattr(s, "value", s))


# ----- tasks ------------------------------------------------------------------------------------------------------

def windows(data: np.ndarray, B: int, T: int, rng, device) -> torch.Tensor:
    """`experiments.position_correlation.windows` for any device (same draws from ``rng``)."""
    starts = rng.integers(0, len(data) - T - 1, B)
    return torch.tensor(np.stack([data[s:s + T + 1] for s in starts]), dtype=torch.long, device=device)


class GptHarness:
    """The anytime_eval transformer: its `setup` (on a GPU) or the same construction on the CPU (smoke tests)."""
    task = "gpt"

    def __init__(self, width, depth, seed, method, device):
        from experiments import anytime_eval as A
        from experiments.geometry_presets import BASE, BASE_DEPTH, BATCH, SEQ, data
        from tensor_engine import derive_for, parameterize
        from tensor_engine.geometry import PRESETS
        from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
        from tensor_engine.torch_optim import EngineOptimizer
        self.loss_fn, self.device, self.seq, self.B, self.seed = loss_fn, device, SEQ, BATCH, seed
        if device == "cuda":
            self.model, groups = A.setup(width, depth, seed)
        else:
            geometry = PRESETS["hyperp"]
            graph = A.deep_transformer_modern()
            d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
            rules = parameterize(d, geometry.optimizer, geometry.gauge)
            torch.manual_seed(seed)
            self.model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": depth}, BASE_DEPTH)).to(device)
            groups = param_groups(self.model, 1.0, 1e-12, optimizer=geometry.optimizer)
        self.powers = A.POWERS
        self.opt = EngineOptimizer(groups, lr_free=True, anytime=method == "anytime", average_power=A.POWERS)
        self.split, self.rng, self.d_model = data(), np.random.default_rng(seed), int(BASE["d_model"] * width)

    def before_step(self, t, steps):
        pass

    def make(self, rng):
        s = windows(self.split[False], self.B, self.seq, rng, self.device)
        return (s[:, :-1],), s[:, 1:]

    def train_batch(self):
        return self.make(self.rng)

    def probe_rng(self, step):
        return np.random.default_rng([self.seed, 99991, step])

    def loss(self, batch):
        (x,), y = batch
        return self.loss_fn(self.model(x)[0], y)

    def evaluate(self, which: str) -> dict:
        rng = np.random.default_rng({"val": 456, "test": 123}[which])
        losses = []
        with torch.no_grad():
            for _ in range(8):
                s = windows(self.split[True], 32, self.seq, rng, self.device)
                losses.append(self.loss_fn(self.model(s[:, :-1])[0], s[:, 1:]).item())
        return {"loss": float(np.mean(losses))}

    def evaluations(self):
        yield "last", contextlib.nullcontext()
        if self.opt.anytime:
            for r in self.powers:
                yield f"r={r:g}", self.opt.use_average(r)


class VitHarness:
    """xarch_common's vit task: `make_arm(TASKS['vit'], method, ...)`, `dataset('cifar')`, the generator of `run`."""
    task = "vit"

    def __init__(self, width, depth, seed, method, device):
        from experiments import xarch_common as X
        self.X, self.seed = X, seed
        self.spec, self.data = X.TASKS["vit"], X.dataset("cifar")
        self.arm = X.make_arm(self.spec, method, int(width), int(depth), seed)
        self.model, self.opt, self.B, self.d_model = self.arm.model, self.arm.opt, self.spec.batch_size, int(width)
        self.gen = torch.Generator().manual_seed(1000 + seed)
        self.model.train()

    def before_step(self, t, steps):
        self.arm.schedule(t, steps)

    def make(self, gen):
        return self.data.batch(gen, self.B)

    def train_batch(self):
        return self.make(self.gen)

    def probe_rng(self, step):
        return torch.Generator().manual_seed(7_000_000 + self.seed * 1_000_003 + step)

    def loss(self, batch):
        inputs, target = batch
        return self.spec.loss(self.model(*inputs), target)

    def evaluate(self, which: str) -> dict:
        return self.X.evaluate(self.spec, self.model, self.data, which)

    def evaluations(self):
        return self.arm.evaluations()


HARNESSES = {"gpt": GptHarness, "vit": VitHarness}


# ----- the probe --------------------------------------------------------------------------------------------------

class Prober:
    def __init__(self, harness, K: int, delta_rel: float = 1e-6, crossfit: bool = True):
        if K < 2:
            raise ValueError("--micro must be >= 2")
        self.h, self.K, self.delta_rel = harness, K, delta_rel
        self.crossfit = crossfit and K >= 4
        model, opt = harness.model, harness.opt
        if any(isinstance(m, nn.modules.dropout._DropoutNd) and m.p > 0 for m in model.modules()):
            raise ValueError("the probe assumes no dropout (a probe would consume or perturb RNG state)")
        self.batchnorms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self.params, self.meta = [], []
        for i, group in enumerate(opt.param_groups):
            for p in group["params"]:
                members, rows = opt._members(group, p)
                cols = p.numel() // (members * rows)
                matrix = p.dim() >= 2 and rows >= 2 and cols >= 2
                cat = ("vector" if not matrix else "hidden" if structure_of(group) == "flat"
                       else "head" if group["sphere"] else "embedding")
                self.params.append(p)
                self.meta.append(dict(name=strip(str(group.get("name", f"group{i}"))), cat=cat, matrix=matrix,
                                      members=members, rows=rows, eps=group["eps"], numel=p.numel()))
        self.proxy = AdamProxy(self.params)

    def gradients(self, step: int):
        rng = self.h.probe_rng(step)
        saved = [[b.clone() for b in m.buffers()] for m in self.batchnorms]
        grads, losses = [], []
        for _ in range(self.K):
            loss = self.h.loss(self.h.make(rng))
            g = torch.autograd.grad(loss, self.params, allow_unused=True)
            grads.append([torch.zeros_like(p) if x is None else x.detach() for p, x in zip(self.params, g)])
            losses.append(loss.detach())
        with torch.no_grad():
            for m, bufs in zip(self.batchnorms, saved):
                for b, s in zip(m.buffers(), bufs):
                    b.copy_(s)
        return grads, torch.stack(losses).tolist()

    @staticmethod
    def mean(gs):
        out = gs[0].clone()
        for g in gs[1:]:
            out += g
        return out / len(gs)

    def fold_terms(self, gs: list, folds: list) -> tuple[float, float]:
        """(S, Bg) for ``folds`` = [(indices of micro-batches, norm function)]: S the mean over every micro-batch of its
        squared norm in its fold's metric, Bg the mean over folds of the squared norm of the fold's mean gradient."""
        count = sum(len(idx) for idx, _ in folds)
        S = sum(f(gs[i]) for idx, f in folds for i in idx) / count
        Bg = sum(f(self.mean([gs[i] for i in idx])) for idx, f in folds) / len(folds)
        return S, Bg

    def param_terms(self, j: int, gs: list) -> dict:
        """{metric: (S, Bg)} for parameter j, gs its K micro-batch gradients."""
        meta, K = self.meta[j], self.K
        everyone = list(range(K))
        out = {"euclid": self.fold_terms(gs, [(everyone, sq)])}
        if self.proxy.n == 0:
            return out
        weight = self.proxy.weight(j, meta["eps"])
        diag = lambda x: sq(x, weight)  # noqa: E731
        out["adam"] = self.fold_terms(gs, [(everyone, diag)])
        shape = (meta["members"], meta["rows"], self.delta_rel)
        out["spectral"] = (self.fold_terms(gs, [(everyone, Whitener(self.mean(gs), *shape))])
                           if meta["matrix"] else out["adam"])
        if self.crossfit:
            a, b = list(range(K // 2)), list(range(K // 2, 2 * (K // 2)))
            if meta["matrix"]:
                wa, wb = (Whitener(self.mean([gs[i] for i in half]), *shape) for half in (a, b))
                out["spectral_cf"] = self.fold_terms(gs, [(a, wb), (b, wa)])
            else:
                out["spectral_cf"] = self.fold_terms(gs, [(a, diag), (b, diag)])
        return out

    def measure(self, step: int) -> dict:
        grads, losses = self.gradients(step)
        k = {m: self.K for m in METRICS}
        k["spectral_cf"] = self.K // 2
        overall, cats, groups = {}, {}, {}
        for j, meta in enumerate(self.meta):
            terms = self.param_terms(j, [g[j] for g in grads])
            group = groups.setdefault(meta["name"], {"n": 0, "cat": meta["cat"]})
            group["n"] += meta["numel"]
            for metric, (S, G) in terms.items():
                for acc, key in ((overall, None), (cats, meta["cat"])):
                    slot = acc if key is None else acc.setdefault(key, {})
                    cur = slot.get(metric, [0.0, 0.0])
                    slot[metric] = [cur[0] + S, cur[1] + G]
                cur = group.get(metric, [0.0, 0.0])
                group[metric] = [cur[0] + S, cur[1] + G]
        out = {}
        for metric, (S, G) in overall.items():
            sig, tr, bn = estimate(S, G, k[metric], self.h.B)
            out[metric] = {"S": S, "Bg": G, "sig": sig, "tr": tr, "bn": bn}
        return {"k": k, "overall": out, "cats": cats, "groups": groups, "probe_loss": float(np.mean(losses))}


class BnoiseSchedule:
    """eta(t) = eta0 sqrt((1 + Bn(t0) / B) / (1 + Bn(t) / B)) after the switch (see the module docstring)."""

    def __init__(self, metric: str, B: int, decay: float):
        self.metric, self.B, self.decay = metric, B, decay
        self.S = self.G = self.bn = self.bn0 = self.eta_dog = None
        self.invalid = 0

    def observe(self, rec: dict, switched: bool) -> None:
        m = rec["overall"].get(self.metric)
        if m is None:
            return
        S, G, K = m["S"], m["Bg"], rec["k"][self.metric]
        self.S, self.G = (S, G) if self.S is None else tuple(self.decay * a + (1 - self.decay) * b
                                                             for a, b in ((self.S, S), (self.G, G)))
        sig, tr, bn = estimate(self.S, self.G, K, self.B)
        if bn is None or bn < 0:
            self.invalid += 1
        else:
            self.bn = bn
        if switched and self.bn0 is None:
            self.bn0 = self.bn

    def set_angle(self, opt) -> None:
        from tensor_engine.sde import anytime
        ratio = 1.0 if self.bn0 is None or self.bn is None else math.sqrt((1 + self.bn0 / self.B) / (1 + self.bn / self.B))
        opt.eta0 = self.eta_dog * ratio / anytime(opt.duration_rules, opt.t + 1, opt.t0)["lr"]


# ----- one run ----------------------------------------------------------------------------------------------------

def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def write(path, rec):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def run_key(r: dict) -> tuple:
    return (r["task"], r["method"], r["width"], r["depth"], r["seed"], r["steps"], r["schedule"], r["probe"])


def load_lines(path) -> list[dict]:
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def run_one(args, task, method, width, depth, seed, probing, schedule_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = dict(run_id=f"{time.time():.3f}", task=task, method=method, width=width, depth=depth, seed=seed,
                steps=args.steps, schedule=schedule_name, probe=probing)
    h = HARNESSES[task](width, depth, seed, method, device)
    opt = h.opt
    prober = Prober(h, args.micro, args.delta, not args.no_crossfit) if probing else None
    ctrl = BnoiseSchedule(args.bnoise_metric, h.B, args.bnoise_decay) if schedule_name != "none" else None
    eval_every = args.eval_every if args.eval_every is not None else (500 if task == "gpt" else 0)
    pending, train_losses, ema, diverged = [], [], None, None
    t_train, t_probe, n_probes, neg = time.time(), 0.0, 0, defaultdict(lambda: [0, 0, 0])
    fired = getattr(opt, "t0", None) is not None

    def flush():
        nonlocal ema, diverged
        if pending:
            for x in torch.stack(pending).tolist():
                train_losses.append(x)
                ema = x if ema is None else LOSS_DECAY * ema + (1 - LOSS_DECAY) * x
                if not math.isfinite(x) and diverged is None:
                    diverged = len(train_losses)
            pending.clear()

    def probe(step, fire):
        nonlocal t_probe, n_probes
        flush()
        sync(device)
        start = time.time()
        rec = prober.measure(step)
        sync(device)
        t_probe += time.time() - start
        n_probes += 1
        for metric, m in rec["overall"].items():
            slot = neg[metric]
            slot[0] += 1
            slot[1] += m["bn"] is None
            slot[2] += m["bn"] is not None and m["bn"] < 0
        try:
            walk = opt.walk(opt.t)
        except Exception:  # noqa: BLE001
            walk = None
        rec.update(base, kind="probe", step=step, B=h.B, K=args.micro, fire=fire, loss_ema=ema, angle=opt.angle,
                   t0=getattr(opt, "t0", None), eta0=getattr(opt, "eta0", None) if ctrl is None else ctrl.eta_dog,
                   r_max=getattr(opt, "r_max", None), walk=walk)
        if ctrl is not None:
            ctrl.observe(rec, fired)
            rec.update(bn_smooth=ctrl.bn, bn0=ctrl.bn0)
        write(args.out, rec)

    if probing and scheduled(0, args.probe_every):
        probe(0, False)
    for t in range(args.steps):
        h.before_step(t, args.steps)
        if ctrl is not None and fired:
            ctrl.set_angle(opt)
        loss = h.loss(h.train_batch())
        pending.append(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if probing:
            prober.proxy.update()
        opt.step()
        step = t + 1
        just_fired = not fired and getattr(opt, "t0", None) is not None
        if just_fired:
            fired = True
            if ctrl is not None:
                ctrl.eta_dog = opt.eta0
        if len(pending) >= 25:
            flush()
        if diverged is not None:
            break
        if probing and (scheduled(step, args.probe_every) or just_fired):
            probe(step, just_fired)
        if eval_every and step % eval_every == 0:
            flush()
            write(args.out, dict(base, kind="eval", step=step, val=h.evaluate("val")["loss"], loss_ema=ema))
    flush()
    sync(device)
    seconds = time.time() - t_train
    final = {}
    for label, ctx in h.evaluations():
        with ctx:
            final[label] = {s: h.evaluate(s) for s in ("val", "test")}
    choice = min(final, key=lambda k: final[k]["val"]["loss"]) if len(final) > 1 else "last"
    summary = dict(base, kind="summary", micro=args.micro if probing else None, d_model=h.d_model,
                   t0=getattr(opt, "t0", None), eta0=ctrl.eta_dog if ctrl and ctrl.eta_dog else getattr(opt, "eta0", None),
                   r_max=getattr(opt, "r_max", None), final=final, choice=choice,
                   val=final[choice]["val"]["loss"], test=final[choice]["test"]["loss"],
                   last_val=final["last"]["val"]["loss"], last_test=final["last"]["test"]["loss"],
                   train_losses=train_losses[:args.log_losses], loss_ema=ema, diverged=diverged,
                   n_probes=n_probes, probe_seconds=t_probe, seconds=seconds,
                   estimates={m: dict(zip(("probes", "bn_null", "bn_negative"), v)) for m, v in neg.items()},
                   bnoise_invalid=ctrl.invalid if ctrl else None, bn0=ctrl.bn0 if ctrl else None)
    write(args.out, summary)
    return summary


def parse_list(text, cast):
    return [cast(x) for x in text.split(",") if x]


def train(args):
    task = args.task
    widths = parse_list(args.widths or {"gpt": "1,2,4,8", "vit": "64,128,256,512"}[task], float)
    widths = [int(w) if task == "vit" else w for w in widths]
    depth = args.depth if args.depth is not None else {"gpt": 1, "vit": 6}[task]
    depth = int(depth) if task == "vit" else float(depth)
    if args.bnoise_schedule and (args.method != "anytime" or args.no_probe):
        raise ValueError("--bnoise-schedule needs --method anytime and probes")
    schedule_name = f"bnoise-{args.bnoise_metric}" if args.bnoise_schedule else "none"
    done = {run_key(r) for r in load_lines(args.out) if r.get("kind") == "summary"}
    for seed in parse_list(args.seeds, int):
        for width in widths:
            probing = not args.no_probe
            key = (task, args.method, width, depth, seed, args.steps, schedule_name, probing)
            if key in done:
                print(f"skip {key}")
                continue
            s = run_one(args, task, args.method, width, depth, seed, probing, schedule_name)
            print(f"{task} {args.method} width {width} depth {depth} seed {seed}: t0 {s['t0']} eta0 {s['eta0']} "
                  f"val {s['val']:.4f} test {s['test']:.4f} ({s['choice']}); {s['n_probes']} probes "
                  f"{s['probe_seconds']:.0f}s of {s['seconds']:.0f}s; estimates {s['estimates']}", flush=True)


# ----- report -----------------------------------------------------------------------------------------------------

def load_runs(path, task, method, schedule):
    lines = load_lines(path)
    summaries = {r["run_id"]: r for r in lines if r["kind"] == "summary" and r["probe"] and r["task"] == task
                 and r["method"] == method and r["schedule"] == schedule}
    runs = []
    for run_id, s in summaries.items():
        probes = sorted((r for r in lines if r["kind"] == "probe" and r["run_id"] == run_id), key=lambda r: r["step"])
        evals = sorted((r for r in lines if r["kind"] == "eval" and r["run_id"] == run_id), key=lambda r: r["step"])
        if probes:
            runs.append(dict(s=s, probes=probes, evals=evals))
    return sorted(runs, key=lambda r: (r["s"]["width"], r["s"]["seed"]))


def term(rec, metric, cat=None):
    """[S, Bg] of a probe record for a metric, overall or for one category (None if absent)."""
    if cat is not None:
        return rec["cats"].get(cat, {}).get(metric)
    m = rec["overall"].get(metric)
    return None if m is None else [m["S"], m["Bg"]]


def pooled(probes, i, w, metric, cat=None):
    """(|G|^2, tr Sigma, B_simple) pooled over probes i-w..i+w as a ratio of sums (mean terms)."""
    terms = [t for r in probes[max(0, i - w):i + w + 1] if (t := term(r, metric, cat)) is not None]
    k = probes[i]["k"][metric]
    if not terms or metric not in probes[i]["overall"]:
        return None
    return estimate(sum(t[0] for t in terms) / len(terms), sum(t[1] for t in terms) / len(terms), k, probes[i]["B"])


def nearest(probes, step):
    i = min(range(len(probes)), key=lambda j: abs(probes[j]["step"] - step))
    return i if abs(probes[i]["step"] - step) <= max(10, 0.15 * step) else None


def fmt(x, spec="7.1f"):
    return format(x, spec) if x is not None and math.isfinite(x) else "    n/a"


def gmean(xs):
    xs = [x for x in xs if x is not None and x > 0 and math.isfinite(x)]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def report(args):
    schedule = f"bnoise-{args.bnoise_metric}" if args.bnoise_schedule else "none"
    runs = load_runs(args.out, args.task, args.method, schedule)
    if not runs:
        print("no finished probed runs for this task / method / schedule")
        return
    w = args.window
    B = runs[0]["probes"][0]["B"]
    widths = sorted({r["s"]["width"] for r in runs})
    metrics = [m for m in METRICS if m in runs[0]["probes"][-1]["overall"]]
    print(f"== {args.task} / {args.method} / schedule {schedule}: {len(runs)} runs, B = {B}, K = {runs[0]['probes'][0]['K']}, "
          f"pooling +-{w} probes, loss axis {args.loss_key}")

    print("\n-- 1. the step where pooled B_noise first exceeds B, next to t0 (probe resolution) "
          "[negative / null estimates: 'bn<0' / 'null' counts in brackets]")
    print("width seed   t0   " + "  ".join(f"{m:>12s}" for m in metrics) + "   B_noise(t0) per metric")
    for r in runs:
        row = []
        for m in metrics:
            cross = next((p["step"] for i, p in enumerate(r["probes"]) if (e := pooled(r["probes"], i, w, m)) and e[2] and e[2] > B), None)
            row.append(f"{cross if cross is not None else '-':>12}")
        t0 = r["s"]["t0"]
        i0 = nearest(r["probes"], t0) if t0 else None
        at0 = "  ".join(fmt(pooled(r["probes"], i0, w, m)[2] if i0 is not None and pooled(r["probes"], i0, w, m) else None, "7.1f") for m in metrics)
        est = r["s"]["estimates"]
        counts = " ".join(f"{m[:3]}[{est[m]['bn_negative']}/{est[m]['bn_null']}]" for m in metrics if m in est)
        print(f"{r['s']['width']:>5} {r['s']['seed']:>4} {str(t0):>5}   " + "  ".join(row) + f"   {at0}   {counts}")

    print("\n-- 2. B_noise vs loss per width (geometric mean over seeds of pooled B_noise, interpolated at common losses)")
    for m in metrics:
        curves = {}
        for r in runs:
            pts = []
            for i, p in enumerate(r["probes"]):
                e = pooled(r["probes"], i, w, m)
                x = p.get(args.loss_key)
                if e and e[2] and e[2] > 0 and x is not None:
                    pts.append((x, math.log(e[2])))
            if len(pts) >= 3:
                curves.setdefault(r["s"]["width"], []).append(sorted(pts))
        if len(curves) < 1:
            continue
        lo = max(min(x for c in cs for x, _ in c) for cs in curves.values())
        hi = min(max(x for c in cs for x, _ in c) for cs in curves.values())
        if hi <= lo:
            print(f"[{m}] no common loss range")
            continue
        grid = np.linspace(hi, lo, 8)
        print(f"[{m}] loss   " + " ".join(f"w={wd:<7g}" for wd in widths) + "  max/min")
        for x in grid:
            vals = []
            for wd in widths:
                ys = [math.exp(float(np.interp(x, [a for a, _ in c], [b for _, b in c]))) for c in curves.get(wd, [])
                      if c[0][0] <= x <= c[-1][0]]
                vals.append(gmean(ys))
            good = [v for v in vals if v]
            print(f"      {x:6.3f} " + " ".join(f"{fmt(v, '9.1f')}" for v in vals)
                  + (f"  {max(good) / min(good):5.2f}" if len(good) > 1 else ""))

    print("\n-- 3. per-category B_noise / overall B_noise (median over seeds), at t0, step 1000, last probe")
    for m in metrics:
        print(f"[{m}]")
        cats = sorted({c for r in runs for p in r["probes"] for c in p["cats"]})
        for wd in widths:
            cells = []
            for cat in cats:
                parts = []
                for label in ("t0", 1000, "end"):
                    vals = []
                    for r in (r for r in runs if r["s"]["width"] == wd):
                        i = (len(r["probes"]) - 1 if label == "end" else
                             nearest(r["probes"], r["s"]["t0"] if label == "t0" and r["s"]["t0"] else 1000 if label != "t0" else -1))
                        if i is None:
                            continue
                        a, b = pooled(r["probes"], i, w, m, cat), pooled(r["probes"], i, w, m)
                        if a and b and a[2] and b[2] and a[2] > 0 and b[2] > 0:
                            vals.append(a[2] / b[2])
                    parts.append(fmt(statistics.median(vals) if vals else None, "6.2f"))
                cells.append(f"{cat} " + "/".join(parts))
            print(f"  w={wd:<6g} " + "   ".join(cells))

    print("\n-- 4. B_noise(t) ~ t^slope after t0 (log-log fit of the pooled estimate; mean +- sd over seeds)")
    for m in metrics:
        row = []
        for wd in widths:
            slopes = []
            for r in (r for r in runs if r["s"]["width"] == wd):
                start = r["s"]["t0"] or 300
                pts = [(math.log(p["step"]), math.log(e[2])) for i, p in enumerate(r["probes"])
                       if p["step"] >= start and (e := pooled(r["probes"], i, w, m)) and e[2] and e[2] > 0]
                if len(pts) >= 4:
                    slopes.append(float(np.polyfit(*zip(*pts), 1)[0]))
            if slopes:
                sd = statistics.stdev(slopes) if len(slopes) > 1 else 0.0
                row.append(f"w={wd:g}: {statistics.mean(slopes):5.2f}+-{sd:4.2f}")
        print(f"[{m}] " + "   ".join(row))

    if args.task == "gpt":
        print("\n-- 5. width 2 (d_model 128): predicted post-switch angle eta_pred(T) / eta0 = sqrt((1 + Bn(t0)/B) / (1 + Bn(T)/B)) "
              "vs the anytime schedule sqrt(t0 / T)")
        sel = [r for r in runs if r["s"]["width"] == 2.0 and r["s"]["t0"]]
        for m in metrics:
            for T in GPT_STEPS:
                preds, scheds = [], []
                for r in sel:
                    i0, iT = nearest(r["probes"], r["s"]["t0"]), nearest(r["probes"], T)
                    if iT is None or r["probes"][-1]["step"] < T:
                        continue
                    a, b = pooled(r["probes"], i0, w, m), pooled(r["probes"], iT, w, m)
                    if a and b and a[2] is not None and b[2] is not None and 1 + a[2] / B > 0 and 1 + b[2] / B > 0:
                        preds.append(math.sqrt((1 + a[2] / B) / (1 + b[2] / B)))
                        scheds.append(math.sqrt(r["s"]["t0"] / T))
                if preds:
                    print(f"[{m:11s}] T={T:5d}: eta_pred {statistics.mean(preds):.3f} "
                          f"(seeds {', '.join(f'{x:.3f}' for x in preds)})   anytime (t0/T)^1/2 {statistics.mean(scheds):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="gpt", choices=("gpt", "vit"))
    ap.add_argument("--method", default="anytime", choices=("anytime", "dog"))
    ap.add_argument("--widths", default=None, help="gpt: multipliers of d_model 64 (default 1,2,4,8); vit: d_model (64,...,512)")
    ap.add_argument("--depth", type=float, default=None, help="gpt: depth multiplier (default 1); vit: blocks (default 6)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--micro", type=int, default=8, help="K: micro-batches of the training batch size per probe")
    ap.add_argument("--probe-every", type=int, default=None, help="constant interval instead of the 10 / 50 / 200 schedule")
    ap.add_argument("--no-probe", action="store_true", help="train only (identity check): summary line with train_losses")
    ap.add_argument("--delta", type=float, default=1e-6, help="spectral metric's delta, relative to the mean eigenvalue")
    ap.add_argument("--no-crossfit", action="store_true", help="skip the spectral_cf metric")
    ap.add_argument("--eval-every", type=int, default=None, help="val loss every N steps (default: gpt 500, vit never)")
    ap.add_argument("--log-losses", type=int, default=50, help="training losses kept in the summary line")
    ap.add_argument("--bnoise-schedule", action="store_true", help="candidate arm: drive the angle by B_noise(t) after the switch")
    ap.add_argument("--bnoise-metric", default="adam", choices=("euclid", "adam"))
    ap.add_argument("--bnoise-decay", type=float, default=0.5, help="EMA decay of the raw terms over probes")
    ap.add_argument("--out", default="results/noise_probe.jsonl")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--window", type=int, default=2, help="report: pool +-N probes")
    ap.add_argument("--loss-key", default="probe_loss", choices=("probe_loss", "loss_ema"))
    args = ap.parse_args()
    if args.report:
        report(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
