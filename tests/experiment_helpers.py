"""Test helpers shared by the experiment test modules (synthetic landscapes, pools, toy data, the `toy` and
`toy_engine` fixtures)."""
from __future__ import annotations

import concurrent.futures
import math
import pickle
from pathlib import Path

import numpy as np
import pytest

import experiments.hdit_transfer as ht
from experiments import hf_transfer as hf

P = ht.Protocol()
PROXY = P.proxy
TOY = ht.Protocol(steps=2, batch=2, val_images=10, test_images=10, radius=1, max_extensions=0, max_shifts=0)
TOY_AXES = ("width_outer", "width_mid")           # the toy engine traces the two width axes only (faster to derive)


def bowl(x0, curvature=0.1, seed_shift=0.0):
    """Loss over the grid index k: a parabola with minimum at log2 lr = x0 (seed s shifts it by (s-2)*seed_shift)."""
    def loss(k, s):
        return 1 + curvature * (k * hf.LOG2_STEP - x0 - (s - 2) * seed_shift) ** 2
    return loss


class InlinePool:
    """Executor running jobs in this process, so a patched `train` reaches them."""

    def submit(self, fn, *args):
        future = concurrent.futures.Future()
        future.set_result(fn(*args))
        return future


def toy_bases(p):
    return {axis: v for axis, v in zip(ht.AXES, p.proxy) if axis in TOY_AXES}


@pytest.fixture
def toy_engine(monkeypatch):
    """The HDiT experiments' engine traces the two width axes only (faster to derive than the registered four)."""
    monkeypatch.setattr(ht, "engine_bases", toy_bases)


@pytest.fixture(scope="module")
def toy():
    """A real derivation of HDiT's two width axes at the toy protocol (about 15 s; the four-axis one, about 90 s, is
    slow-marked)."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ht, "engine_bases", toy_bases)
        return ht.derive_engine(TOY)


def octaves(cond):
    return [math.log2(v / b) for v, b in zip(cond, PROXY)]


def landscape_train(test_shift=0.0, diverge=(), sp_flat_below=False, engine_width=0.0, engine_depth=0.0, mup_width=0.0,
                    seed_shift=None, engine_seed_width=(0.0, 0.0, 0.0), seconds=1.0, order=None):
    """A noise-free `train`: SP's val optimum falls 0.5 octave per width doubling and 0.25 per depth doubling, muP's
    drifts by `mup_width` and Engine's by `engine_width` / `engine_depth` per doubling (seed s adds
    `engine_seed_width[s - 1]` per width doubling to Engine's, later seeds nothing); the test optimum is the val optimum + `test_shift`;
    `seed_shift[arm]` moves seed s's optimum by (s-2) * shift."""
    seed_shift = seed_shift or {}

    def train(p, point, root, rules, factors):
        wo, wm, lo, lm = octaves(point.cond)
        width, depth = max(wo, wm, key=abs), max(lo, lm, key=abs)
        if sp_flat_below and width < 0:
            width = 0.0
        seed_width = dict(enumerate(engine_seed_width, 1)).get(point.seed, 0.0)
        x0 = {"sp": -9 - 0.5 * width - 0.25 * depth, "mup": -9 + mup_width * width,
              "engine": -9 + (engine_width + seed_width) * width
              + engine_depth * depth}[point.arm]
        shift = seed_shift.get(point.arm, 0.0)
        val = bowl(x0, seed_shift=shift)(point.k, point.seed)
        test = bowl(x0 + test_shift, seed_shift=shift)(point.k, point.seed) + 0.5
        lost = point.arm in diverge
        if order is not None:
            order.append(point)
        return {"arm": point.arm, "condition": list(point.cond), "log2_lr": point.k * hf.LOG2_STEP, "seed": point.seed,
                "steps": p.steps, "val": None if lost else val, "test": None if lost else test, "diverged": lost,
                "seconds": seconds, "code": {"commit": "c" * 40, "dirty": False, "tree": ht.tree_hash()}}
    return train


def anchor_noise(train, amount=0.01):
    """`train` with the Engine's proxy val loss at log2 lr -9 (the landscape's optimum) moved by +amount on even seeds
    and -amount on odd ones from 2: each seed's κ draw is κ ∓ 8·amount, so a look's bound is positive and precise only
    from the third look (4, 8, 16 seeds) on, and the seed means of the even looks are unchanged."""
    def noisy(p, point, root, rules, factors):
        record = train(p, point, root, rules, factors)
        if (point.arm, point.cond, point.k * hf.LOG2_STEP) == ("engine", p.proxy, -9.0) and point.seed >= 2:
            record["val"] += amount * (-1) ** point.seed
        return record
    return noisy


SYNTHETIC = ht.Derived({}, {}, "synthetic engine report\n")


def synthetic_cifar(root):
    folder = Path(root) / "cifar"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for name in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
        batch = {b"data": rng.integers(0, 256, (10, 3072), dtype=np.uint8), b"labels": list(rng.integers(0, 10, 10))}
        (folder / name).write_bytes(pickle.dumps(batch))
    return str(folder)
