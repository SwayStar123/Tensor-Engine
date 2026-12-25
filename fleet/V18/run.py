"""F200-V18: depth coherence at T steps against one init Gram pass (see PREREG.md).

``python fleet/V18/run.py predict`` then ``python fleet/V18/run.py measure`` then ``... report``.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import experiments.depth_coherence as dc  # noqa: E402

T, LR, DEPTHS, SEEDS, ARMS, DRAWS = 20, 1e-3, (4, 32), (0, 1, 2), ("default", "zero", "same_init"), 2000


def gram_ratio(X: torch.Tensor) -> float:
    G = X @ X.T
    diag = G.diagonal().sum()
    return ((G.sum() - diag) / ((len(X) - 1) * diag)).item()


def energy(X: torch.Tensor) -> float:
    return X.pow(2).sum().item()


def setup(arm: str, depth: int, seed: int):
    model, optimizer = dc.build("transformer", "A", "adam", depth, seed)
    us = dc.units(model)
    with torch.no_grad():
        for u in us:
            for prefix in ("", dc.OLD):
                if arm == "zero":
                    model.params[prefix + model._key(u.linear, u.layer)].zero_()
                if arm == "same_init":
                    for name in u.params:
                        model.params[prefix + model.key(name, u.layer)].copy_(model.params[prefix + model.key(name, 0)])
    return model, optimizer, us, dc.make_batch("transformer", 8, 1000 + seed)


def layer_writes(model, batch, us, trained) -> torch.Tensor:
    """Per-layer writes (L, dim) of a forward reading trained weights where ``trained(name, layer)``, else init."""
    rec = dc.read(model, batch, lambda name, layer: None if trained(name, layer) else layer)
    out = torch.zeros(max(u.layer for u in us) + 1, rec[us[0].residual.inputs[1].name][0].numel(), dtype=dc.D)
    for u in us:
        out[u.layer] += (model.factor(u.residual) * rec[u.residual.inputs[1].name][u.layer]).flatten()
    return out


def own(model, batch, us, base: torch.Tensor, one_trained: bool) -> torch.Tensor:
    """Row l: layer l's write with only its weights trained (``one_trained``) or only its weights at init."""
    names = frozenset().union(*(u.params for u in us))
    rows = []
    for i in range(len(base)):
        mine = lambda name, layer, i=i: name in names and layer == i
        rows.append(layer_writes(model, batch, us, mine if one_trained else lambda n, l: not mine(n, l))[i])
    return torch.stack(rows)


@torch.no_grad()
def replay(model, theta0, delta, k):
    for key, d in delta.items():
        model.params[key].copy_(theta0[key] + k * d)


def predict(arm, depth, seed) -> dict:
    model, optimizer, us, batch = setup(arm, depth, seed)
    live = [k for k in model.params if not k.startswith(dc.OLD)]
    theta0 = {k: model.params[k].detach().clone() for k in live}
    dc.stepper(model, optimizer, LR)(batch)
    delta = {k: model.params[k].detach() - theta0[k] for k in live}
    with torch.no_grad():
        I0 = layer_writes(model, batch, us, lambda n, l: False)
        replay(model, theta0, delta, 1)
        D = own(model, batch, us, I0, True) - I0
        replay(model, theta0, delta, T)
        R = own(model, batch, us, I0, True) - I0
    row = {"rho_V_pred": gram_ratio(R), "rho_T_pred": gram_ratio(I0 + R), "step1_energy": energy(D),
           "chi": energy(R) / (T * T * energy(D)), "kappa_C": gram_ratio(D), "init_energy": energy(I0)}
    if energy(I0) > 0:
        beta = energy(R) / energy(I0)
        row |= {"Z1": energy(D) / energy(I0), "beta_pred": beta, "rho_init": gram_ratio(I0),
                "law_pred": row["rho_V_pred"] * beta / (1 + beta)}
    return row


def measure(arm, depth, seed) -> dict:
    model, optimizer, us, batch = setup(arm, depth, seed)
    step = dc.stepper(model, optimizer, LR)
    loss0 = dc.loss_fn(dc.forward(model, batch)[0], batch.targets).item()
    for _ in range(T):
        step(batch)
    gen = torch.Generator().manual_seed(7 + seed)
    with torch.no_grad():
        U = layer_writes(model, batch, us, lambda n, l: True)
        V = U - own(model, batch, us, U, False)
        signs = torch.randint(0, 2, (DRAWS, len(V)), generator=gen).double() * 2 - 1
        null = {}
        for name, X in (("T", U), ("V", V)):
            G = X @ X.T
            diag = G.diagonal().sum()
            draws = (torch.einsum("ri,ij,rj->r", signs, G, signs) - diag) / ((len(X) - 1) * diag)
            null[name] = (draws.mean().item(), draws.std().item())
        Q = torch.linalg.qr(V.T).Q.T * V.norm(dim=1, keepdim=True)
    row = {"loss0": loss0, "lossT": dc.loss_fn(dc.forward(model, batch)[0], batch.targets).item(),
           "rho_T": gram_ratio(U), "rho_V": gram_ratio(V), "V_energy": energy(V), "I_energy": energy(U - V),
           "control_copies": gram_ratio(V[:1].expand(len(V), -1)), "control_orthogonal": gram_ratio(Q),
           "null_T": null["T"], "null_V": null["V"]}
    row["z_T"] = (row["rho_T"] - null["T"][0]) / null["T"][1]
    row["z_V"] = (row["rho_V"] - null["V"][0]) / null["V"][1]
    if row["I_energy"] > 1e-20:
        row["beta"] = row["V_energy"] / row["I_energy"]
    return row


def run(stage):
    out = {}
    for arm in ARMS:
        for depth in DEPTHS:
            for seed in SEEDS:
                out[f"{arm}/L{depth}/s{seed}"] = (predict if stage == "predict" else measure)(arm, depth, seed)
                print(arm, depth, seed, flush=True)
    (HERE / ("predictions.json" if stage == "predict" else "measured.json")).write_text(json.dumps(out, indent=1))


def report():
    pred, meas = (json.loads((HERE / f).read_text()) for f in ("predictions.json", "measured.json"))
    lines, ok = ["| cell | rho_T pred | rho_T | rho_V pred | rho_V | beta pred | beta | chi | z_T | z_V | pass |", "|" + "---|" * 11], {}
    for cell, m in meas.items():
        p, arm = pred[cell], cell.split("/")[0]
        target = p["kappa_C"] if arm == "zero" else p["rho_T_pred"]
        good = abs(m["rho_T"] - target) <= 0.10
        if arm != "zero":
            good = good and abs(m["rho_V"] - p["rho_V_pred"]) <= 0.15 and 0.5 <= m["beta"] / p["beta_pred"] <= 2
        control = abs(m["control_copies"] - 1) <= 1e-9 and abs(m["control_orthogonal"]) <= 1e-9
        ok.setdefault(arm, []).append(good)
        ok.setdefault("controls", []).append(control)
        beta = ("%.3g | %.3g" % (p["beta_pred"], m["beta"])) if "beta" in m else "- | -"
        lines.append(f"| {cell} | {target:.3f} | {m['rho_T']:.3f} | {p['rho_V_pred']:.3f} | {m['rho_V']:.3f} | {beta} | "
                     f"{p['chi']:.3f} | {m['z_T']:.1f} | {m['z_V']:.1f} | {'yes' if good else 'NO'} |")
    lines += ["", *(f"{k}: {sum(v)}/{len(v)}" for k, v in ok.items())]
    for name, value in (("rho at init", None), ("0", 0.0), ("1", 1.0)):
        hits = {arm: sum(abs(m["rho_T"] - (pred[c].get("rho_init", 0.0) if value is None else value)) <= 0.10
                         for c, m in meas.items() if c.startswith(arm)) for arm in ARMS}
        lines.append(f"trivial predictor {name} within 0.10 of rho_T: {hits}")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1])
