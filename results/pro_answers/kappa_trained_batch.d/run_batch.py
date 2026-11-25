"""a, b of out.weight and norm.weight on batches drawn from the engine's data law (ids and targets i.i.d. from the
measured FineWeb-Edu unigram law, `DataLaw.from_counts`): B step rows and H held rows of P positions, one limit Gram
(`gram.Recursion`) per batch, per held token its a, b and its stratum (the count of its id among the step ids).

    python run_batch.py --batches 4 --seed 0 --rows 256 --held 32 --samples 64 --out runs/b256
"""
import argparse
import json
import math
import resource
import time
from pathlib import Path

import numpy as np
import torch

import functionals as fn
from gram import Recursion, law_from_base

HERE = Path(__file__).parent
WIDTH, DEPTH, HIDDEN = 256, 4, 704


def setup(base_file: str, vocab: int, top: int | None):
    """(token law over ``vocab`` ids, base init, rule constants)."""
    counts = np.load(HERE / "data" / "counts.npy").astype(np.float64)
    if top is not None:                       # validation vocabularies: the ``vocab`` most frequent ids, renamed
        counts = np.sort(counts)[::-1][:vocab]
    law = torch.tensor(counts / counts.sum())
    base = json.loads((HERE / base_file).read_text())
    return law, base


def constants(base: dict) -> dict:
    sw = base["base"]["out.weight"]
    return {"lam_lr": float(WIDTH),                 # out.weight: lr n = n^-1 (ratio) x n (base 1)
            "eta": WIDTH * sw, "sigma_w": sw, "vn": sw * sw * WIDTH,
            "lam_decay": base["weight_decay"],      # norm.weight: lr wd at base (lr 1)
            "eps": base["eps"]}


def coincidences(ids_step, y_step, ids_held, y_held, k: int) -> dict:
    """Per held position the counts of: its input id among the step inputs (n_in); with its own target (real text),
    its target among the step targets (n_tgt), its target among the step inputs (n_ti), its input among the step
    targets (n_it) and its (input, target) bigram among the step positions' (n_bg)."""
    i_s, t_s, i_h = ids_step.reshape(-1), y_step.reshape(-1), ids_held.reshape(-1)
    of_in, of_t = torch.bincount(i_s, minlength=k), torch.bincount(t_s, minlength=k)
    out = {"n_in": of_in[i_h]}
    if y_held is not None:
        t_h = y_held.reshape(-1)
        pairs, n = torch.unique(i_s * k + t_s, return_counts=True)
        key = i_h * k + t_h
        pos = torch.searchsorted(pairs, key).clamp_max(len(pairs) - 1)
        out.update(n_tgt=of_t[t_h], n_ti=of_in[t_h], n_it=of_t[i_h], n_bg=torch.where(pairs[pos] == key, n[pos], 0))
    return out


def evaluate(ids_step, y_step, ids_held, law, recursion, const, gen, norm_samples=4000, y_held=None):
    """Per held token: a_out, b_out, a_norm, b_norm_coh, b_perp; and diagnostics."""
    k = len(law)
    t0 = time.time()
    gram, info = recursion(ids_step, ids_held, gen)
    info["gram_s"] = time.time() - t0
    n_step = ids_step.numel()
    con = fn.contractions(gram, y_step.reshape(-1))
    held = None if y_held is None else y_held.reshape(-1)
    a_o, b_o, d_o = fn.out_weight(con, k, n_step, law, const["lam_lr"], const["eps"], held)
    kt_aa = gram["hh_diag"]
    a_n, b_c, b_p, d_n = fn.norm_weight(con, k, n_step, law, const["eta"], const["sigma_w"], const["vn"],
                                        const["lam_decay"], const["eps"], kt_aa, norm_samples, gen, held)
    integrated = {f"{name}_integrated": d.pop("a_integrated") for name, d in (("a_out", d_o), ("a_norm", d_n))}
    integrated = {name: v for name, v in integrated.items() if v is not None}    # real text: held target over pi
    info.update(out=d_o, norm=d_n, total_s=time.time() - t0,
                maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    pos = torch.arange(ids_held.shape[1]).repeat(ids_held.shape[0])
    strata = coincidences(ids_step, y_step, ids_held, y_held, k)
    count = strata.pop("n_in")
    return {**strata, **integrated, "a_out": a_o, "b_out": b_o, "a_norm": a_n, "b_norm_coh": b_c, "b_perp": b_p,
            "count": count, "pos": pos}, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("--held", type=int, default=32)
    p.add_argument("--pos", type=int, default=32)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--base", default="base_50304.json")
    p.add_argument("--vocab", type=int, default=50304)
    p.add_argument("--variant", default="dense", choices=("dense", "gdn", "kda"))
    p.add_argument("--rep", type=int, default=0, help="recursion replicate: its own Monte Carlo seed, same batch")
    p.add_argument("--text", action="store_true", help="real text windows (targets the next tokens), not i.i.d. draws")
    p.add_argument("--top", action="store_true", help="law of the vocab most frequent ids (validation)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    law, base = setup(a.base, a.vocab, a.vocab if a.top else None)
    const = constants(base)
    if a.variant == "dense":
        recursion = Recursion(law_from_base(base["base"], ["attention"] * DEPTH), a.samples)
    else:       # the hybrids' base init (`architecture_part.graph_model(cfg).base_init`, law_hybrid.json)
        hybrid = json.loads((HERE / "law_hybrid.json").read_text())[a.variant]
        base = {**base, "base": hybrid["base_init"]}
        const = constants(base)
        recursion = Recursion(law_from_base(base["base"], hybrid["mixers"]), a.samples)
    stream = torch.from_numpy(np.load(HERE / "data" / "stream.npy").astype(np.int64)) if a.text else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(a.batches):
        seed = a.seed + i
        gen = torch.Generator().manual_seed(seed)
        y_held = None
        if a.text:          # random windows of the measured stream: ids, and the next tokens as targets
            starts = torch.randint(0, len(stream) - a.pos - 1, (a.rows + a.held,), generator=gen)
            win = torch.stack([stream[s:s + a.pos + 1] for s in starts.tolist()])
            ids_step, y_step, ids_held, y_held = win[:a.rows, :-1], win[:a.rows, 1:], win[a.rows:, :-1], win[a.rows:, 1:]
        else:
            draw = lambda rows: torch.multinomial(law, rows * a.pos, True, generator=gen).reshape(rows, a.pos)
            ids_step, y_step, ids_held = draw(a.rows), draw(a.rows), draw(a.held)
        res, info = evaluate(ids_step, y_step, ids_held, law, recursion, const,
                             gen if a.rep == 0 else torch.Generator().manual_seed(10 ** 6 * a.rep + seed), y_held=y_held)
        np.savez(out / f"batch_{seed}.npz", perp_fixed=np.array(2), **{k: v.numpy() for k, v in res.items()})
        (out / f"batch_{seed}.json").write_text(json.dumps(info, indent=1))
        m = {k: float(v.double().mean()) for k, v in res.items()
             if k not in ("count", "pos") and not k.startswith("n_") and "integrated" not in k}
        print(f"seed {seed}: " + " ".join(f"{k} {v:.6g}" for k, v in m.items()) + f"  ({info['total_s']:.0f} s)",
              flush=True)


if __name__ == "__main__":
    main()
