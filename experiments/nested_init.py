"""Nested (coupled-width) init for experiments: every normal / uniform init tensor is the leading block of one
seed-and-name-keyed master array of iid draws, at the independent draw's exact marginals. Widths share randomness only
as far as the storage layout's leading blocks are the same features (not for product or interleaved width dims);
"rescaled" plan entries keep the module's own draw."""
import hashlib
import threading

import numpy as np
import torch

from experiments.release import arms
from tensor_engine.frontend import original_parameter_name

TILE = 64       # entries per seeded block, along the last dimension
_FRESH = np.random.Philox(key=0).state    # a new Philox's counter, buffer and flags
# one Philox per thread, re-keyed per tile: `Philox(key=...)` gathers OS entropy it never uses
_LOCAL = threading.local()


def _tile_draw(seed: int, key: str, tile: tuple[int, ...], draw):
    """``draw((TILE,), rng)`` on a counter-based generator keyed by the full 128-bit digest of (seed, key, tile), as
    `Philox(key=digest)` (little endian). Every call re-keys this thread's Philox, so the generator never leaves the
    call."""
    if not hasattr(_LOCAL, "bits"):
        _LOCAL.bits = np.random.Philox(key=0)
    digest = hashlib.blake2b(repr((int(seed), key, tile)).encode(), digest_size=16).digest()
    key_state = {"counter": _FRESH["state"]["counter"], "key": np.frombuffer(digest, "<u8")}
    _LOCAL.bits.state = {**_FRESH, "state": key_state}
    return draw((TILE,), np.random.Generator(_LOCAL.bits))


def _nested(p, draw, seed: int, key: str):
    """Fill ``p`` with the leading block of an iid float64 master array keyed by (seed, key), cast to its dtype: entry
    (i_1..i_k) is position i_k % TILE of the TILE draws keyed by (i_1..i_{k-1}, i_k // TILE)."""
    last = p.shape[-1] if p.ndim else 1
    rows = p.numel() // last if last else 0
    tiles = -(-last // TILE)
    lead = np.stack(np.unravel_index(np.arange(rows), p.shape[:-1]), axis=1).tolist() if p.ndim > 1 else [[]] * rows
    out = np.empty((rows, tiles * TILE))
    for r, index in enumerate(lead):
        for t in range(tiles):
            out[r, t * TILE:(t + 1) * TILE] = _tile_draw(seed, key, (*index, t), draw)
    with torch.no_grad():
        p.copy_(torch.from_numpy(out[:, :last].reshape(p.shape)))
    return p


def nested_normal_(p, std: float, seed: int, key: str):
    """`_nested` with N(0, std^2) entries (marginal as ``p.normal_(0, std)``)."""
    return _nested(p, lambda shape, rng: std * rng.standard_normal(shape), seed, key)


def nested_uniform_(p, std: float, seed: int, key: str):
    """`_nested` with `init_law.uniform_`'s entries (RMS ``std``)."""
    bound = 3 ** 0.5 * std
    return _nested(p, lambda shape, rng: rng.uniform(-bound, bound, shape), seed, key)


def engine_draws(plan):
    """The (name, kind, std) entries of an engine init plan that are random draws. Orthogonal ones have no nested draw
    with exact marginals and are refused."""
    if any(kind == "orthogonal" for _, kind, _ in plan):
        raise ValueError("nested init has no orthogonal draw with exact marginals")
    return [entry for entry in plan if entry[1] in ("normal", "uniform")]


@torch.no_grad()
def redraw_(model, draws, seed: int):
    """Redraw the parameters named (original names) by ``draws`` nested."""
    params = {original_parameter_name(name): p for name, p in model.named_parameters()}
    for name, kind, std in draws:
        (nested_normal_ if kind == "normal" else nested_uniform_)(params[name], std, seed, name)


def nest_(cfg, model, info):
    """Redraw the random init of ``model`` (initialised by `arms.initialize`) nested: the engine's plan entries with the
    plan's std, SP / μP's `arms.ordinary_init_std`."""
    if cfg.arm in {"sp", "mup"}:
        stds = ((original_parameter_name(name), arms.ordinary_init_std(cfg, info["mup_shapes"], original_parameter_name(name), p))
                for name, p in model.named_parameters())
        draws = [(name, "normal", std) for name, std in stds if std is not None]
    else:
        draws = engine_draws(info["traced"].init_plan(model, info["rules"], arms.target_scale(cfg),
                                                             tuned_at=arms.tuned_at(info["traced"])))
    redraw_(model, draws, cfg.seed)
