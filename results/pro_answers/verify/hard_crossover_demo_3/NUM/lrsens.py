"""Task A: per-class lr sensitivity of the Engine arm at the round-2 CPU shape.
Run (width, seed, e, cls, a): base log2 lr = -8 + e through plan.config (shipped path), then every engine group of
class `cls` gets lr *= 2**a (the same multiplication arms.apply_group_lr does). Within a seed: same init, same data order.
Centre runs (e=0, a=0) also log the per-class aligned gain sum_t -<grad_g, dtheta_g>.
Rows appended to A.jsonl; finished rows are skipped (resumable).

    python lrsens.py WIDTH "SEEDS" "SPECS"     SPECS = "e:cls:a ..." e.g. "0:-:0 0.5:Q0:0.5"
"""
import json, os, sys, time
from num_common import *
from num_common import cfg2, data_fn, _schedule, _ema_update, _swap, evaluate, windows, arms, SEQ

STEPS, BATCH, HEAD_DIM, EMA_HL, VAL = 128, 8, 16, 8, 256
OUT = os.environ.get("OUT", "A.jsonl")
CLASSES = ("E", "Q0", "M0", "R", "H", "G")


def cls_of(name):
    if name == "tok.weight":
        return "E"
    if name == "out.weight":
        return "H"
    if name.endswith("norm.weight"):
        return "G"
    if name.startswith("blocks.0.mixer.w") and name.split(".")[3] in ("wq", "wk", "wv"):
        return "Q0"
    if name.startswith("blocks.0.mlp.w") and name.split(".")[3] in ("w1", "w3"):
        return "M0"
    return "R"


def done():
    if not os.path.exists(OUT):
        return set()
    return {(r["width"], r["seed"], r["e"], r["cls"], r["a"]) for r in map(json.loads, open(OUT))}


def run(width, seed, e, cls, a, val, data):
    t0 = time.time()
    cfg = cfg2(width, -8.0 + e, seed, BATCH, STEPS, HEAD_DIM, ema_halflife=EMA_HL)
    model, groups, info = arms.build(cfg, fast=True)
    names = {id(p): n for n, p in model.named_parameters()}
    gcls = []
    for g in groups:
        cs = {cls_of(names[id(p)]) for p in g["params"]}
        assert len(cs) == 1, cs
        gcls.append(cs.pop())
        if gcls[-1] == cls:
            g["lr"] *= 2.0 ** a
    opt = torch.optim.AdamW(groups)
    init_lrs = [g["lr"] for g in opt.param_groups]
    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    ema = {n: p.detach().float().clone() for n, p in params.items()}
    decay = 2 ** (-1 / cfg.ema_halflife)
    rng = np.random.default_rng(seed)
    centre = e == 0 and a == 0
    gain = {c: 0.0 for c in CLASSES}
    gain_t = []
    losses = []
    for step in range(STEPS):
        s = _schedule(step, STEPS, cfg.warmup_frac, cfg.final_lr_frac)
        for g, l0 in zip(opt.param_groups, init_lrs):
            g["lr"] = l0 * s
        opt.zero_grad(set_to_none=True)
        x, y = data(rng, cfg.batch_seqs)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            losses.append(float("nan"))
            break
        loss.backward()
        if centre:
            before = [[p.detach().clone() for p in g["params"]] for g in opt.param_groups]
        opt.step()
        if centre:
            row_t = {c: 0.0 for c in CLASSES}
            for g, c, bs in zip(opt.param_groups, gcls, before):
                for p, b in zip(g["params"], bs):
                    row_t[c] += -float((p.grad.double() * (p.detach().double() - b.double())).sum())
            for c in CLASSES:
                gain[c] += row_t[c]
            gain_t.append(row_t)
        _ema_update(ema, params, decay)
        losses.append(float(loss))
    ok = np.isfinite(losses[-1])
    raw = evaluate(model, val) if ok else float("nan")
    if ok:
        _swap(params, ema)
        ema_l = evaluate(model, val)
        _swap(params, ema)
    else:
        ema_l = float("nan")
    row = {"width": width, "seed": seed, "e": e, "cls": cls, "a": a, "log2_lr": -8.0 + e, "steps": STEPS,
           "batch": BATCH, "seq": SEQ, "head_dim": HEAD_DIM, "ema_halflife": EMA_HL, "val_windows": VAL,
           "ema_val_loss": ema_l, "raw_val_loss": raw, "train_last8": float(np.mean(losses[-8:])),
           "wall_s": time.time() - t0}
    if centre:
        row["gain"] = gain
        row["gain_t"] = gain_t
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print({k: v for k, v in row.items() if k != "gain_t"}, flush=True)


if __name__ == "__main__":
    width = int(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2].split()]
    specs = [(float(e), c, float(a)) for e, c, a in (s.split(":") for s in sys.argv[3].split())]
    val = windows(np.random.default_rng(4242), VAL, val=True)
    data = data_fn("real")
    for seed in seeds:
        for e, c, a in specs:
            if (width, seed, e, c, a) not in done():
                run(width, seed, e, c, a, val, data)
