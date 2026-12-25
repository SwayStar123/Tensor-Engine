"""F200-V18b: the trained-model decomposition of depth coherence, per last map (see PREREG.md).

``python fleet/V18b/run.py measure [--smoke]`` writes ``raw/*.npz``; ``python fleet/V18b/run.py report`` reads them.
"""
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
sys.path.insert(0, str(HERE.parents[1]))
import experiments.depth_coherence as dc  # noqa: E402
from tensor_engine.primitives import of  # noqa: E402

SNAPSHOTS, LRS, DEPTHS, SEEDS, REDRAWS = (20, 100), (1e-3, 1e-4), (4, 32), (0, 1, 2), 4
FAMILIES = ("I", "F", "C", "D")


def energy(X: torch.Tensor) -> torch.Tensor:
    return X.pow(2).sum(1)


def writes(model, batch, us) -> torch.Tensor:
    rec = dc.read(model, batch, None)
    return torch.stack([(model.factor(u.residual) * rec[u.residual.inputs[1].name][u.layer]).flatten() for u in us])


def redraw(W: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    Z = torch.randn(W.shape, generator=gen, dtype=W.dtype)
    return Z * (W.norm() / Z.norm())


@torch.no_grad()
def snapshot(model, batch, us, gen) -> dict:
    """I, F, C per write (module docstring of PREREG.md), the redraw null of F and the share estimator's controls."""
    new = dc.read(model, batch, None)
    rows = {k: [] for k in ("I", "F", "C", "null", "clean", "clean_null", "plant", "plant_null", "linear_err",
                            "fan_in", "fan_out")}
    for u in us:
        name, feat, i, s = u.residual.inputs[1].name, u.linear.inputs[0].name, u.layer, model.factor(u.residual)
        last = u.linear.param.name
        own = dc.read(model, batch, lambda n, layer: i if n in u.params and layer == i else None)
        replay = dc.read(model, batch, lambda n, layer: i if n == last and layer == i else None)
        U, I, M = (s * r[name][i] for r in (new, own, replay))
        W0 = model.params[dc.OLD + model._key(u.linear, i)] * model.use_multiplier(u.linear)
        dx = new[feat][i] - own[feat][i]

        def image(x, W):
            return (s * of(u.linear).run(u.linear, [x], W, model.ctx)).flatten()

        def null(x):
            return torch.stack([image(x, redraw(W0, gen)).pow(2).sum() for _ in range(REDRAWS)]).mean()

        F = (M - I).flatten()
        clean = image(dx, redraw(W0, gen))
        g = torch.randn(U.shape, generator=gen, dtype=U.dtype)
        planted_dx = torch.autograd.functional.vjp(lambda x: of(u.linear).run(u.linear, [x], W0, model.ctx), dx, g)[1]
        for key, value in (("I", I.flatten()), ("F", F), ("C", (U - M).flatten()), ("null", null(dx)),
                           ("clean", clean.pow(2).sum()), ("clean_null", null(dx)),
                           ("plant", image(planted_dx, W0).pow(2).sum()), ("plant_null", null(planted_dx)),
                           ("linear_err", (image(dx, W0) - F).norm() / F.norm()),
                           ("fan_in", torch.tensor(float(dx.shape[-1]))), ("fan_out", torch.tensor(float(U.shape[-1])))):
            rows[key].append(value)
    return {k: torch.stack(v) for k, v in rows.items()}


def cell(args) -> str:
    depth, lr, seed, smoke = args
    model, optimizer = dc.build("transformer", "A", "adam", depth, seed)
    us, batch = dc.units(model), dc.make_batch("transformer", 8, 1000 + seed)
    step, gen = dc.stepper(model, optimizer, lr), torch.Generator().manual_seed(7 + seed)

    def loss() -> float:
        with torch.no_grad():
            return dc.loss_fn(dc.forward(model, batch)[0], batch.targets).item()

    with torch.no_grad():
        U0 = writes(model, batch, us)
    loss0 = loss()
    step(batch)
    with torch.no_grad():
        start = torch.cat([U0, writes(model, batch, us) - U0])
    done = 1
    for T in (2,) if smoke else SNAPSHOTS:
        for _ in range(T - done):
            step(batch)
        snap, loss_T = snapshot(model, batch, us, gen), loss()
        with torch.no_grad():
            U = writes(model, batch, us)
        step(batch)
        done = T + 1
        with torch.no_grad():
            stack = torch.cat([snap["I"], snap["F"], snap["C"], writes(model, batch, us) - U])
        tag = f"L{depth}_lr{lr:g}_s{seed}_T{T}" + ("_smoke" if smoke else "")
        np.savez_compressed(
            RAW / f"{tag}.npz", gram=(stack @ stack.T).numpy(), gram_start=(start @ start.T).numpy(),
            cross_start=(start @ stack[:3 * len(us)].T).numpy(), sum_U2=energy(U).sum().item(),
            layer=np.array([u.layer for u in us]), last_map=np.array([u.linear.param.name for u in us]),
            closure=(snap["I"] + snap["F"] + snap["C"] - U).abs().max().item(), loss0=loss0, loss_T=loss_T,
            **{k: snap[k].numpy() for k in snap if k not in "IFC"})
    return f"L{depth} lr{lr:g} s{seed}"


def measure(smoke: bool):
    RAW.mkdir(exist_ok=True)
    jobs = [(2, 1e-3, 0, True)] if smoke else sorted(((d, lr, s, False) for d in DEPTHS for lr in LRS for s in SEEDS),
                                                      reverse=True)
    with Pool(4) as pool:
        for name in pool.imap_unordered(cell, jobs):
            print(name, flush=True)


# ----- report -----------------------------------------------------------------------------------------------------------
def off(G: np.ndarray) -> float:
    return G.sum() - np.trace(G)


def null_sd(G: np.ndarray, same: bool) -> float:
    """sd of the off-diagonal sum under random write signs (independent per family across families)."""
    return math.sqrt((2 if same else 1) * (off(G * G)))


def profile(G: np.ndarray, layer: np.ndarray) -> list[float]:
    P = np.eye(layer.max() + 1)[layer]
    GL = P.T @ G @ P
    cos = GL / np.sqrt(np.outer(np.diag(GL), np.diag(GL)))
    return [float(np.mean(np.diag(cos, k))) for k in range(1, len(cos))]


def analyse(z) -> dict:
    n = len(z["layer"])
    G = z["gram"]
    B = {(a, b): G[i * n:(i + 1) * n, j * n:(j + 1) * n] for i, a in enumerate(FAMILIES) for j, b in enumerate(FAMILIES)}
    GU = sum(B[a, b] for a in "IFC" for b in "IFC")
    GV = sum(B[a, b] for a in "FC" for b in "FC")
    sum_U2, e = np.trace(GU), {a: np.trace(B[a, a]) for a in FAMILIES}
    norm = (n - 1) * sum_U2
    kappa = {a: off(B[a, a]) / ((n - 1) * e[a]) for a in "IFC"}
    rho_T, rho_V = off(GU) / norm, off(GV) / ((n - 1) * np.trace(GV))
    chi = {"II": off(B["I", "I"]) / norm, "FF": off(B["F", "F"]) / norm, "2IF": 2 * off(B["I", "F"]) / norm,
           "2IC": 2 * off(B["I", "C"]) / norm, "2FC": 2 * off(B["F", "C"]) / norm}
    sd = {"II": null_sd(B["I", "I"], True) / norm, "FF": null_sd(B["F", "F"], True) / norm,
          "2IF": 2 * null_sd(B["I", "F"], False) / norm, "2IC": 2 * null_sd(B["I", "C"], False) / norm,
          "2FC": 2 * null_sd(B["F", "C"], False) / norm}
    S_C = e["C"] / sum_U2
    chi_total = rho_T - kappa["C"] * S_C
    by_layer = [float(sum((GU - B["C", "C"])[u, v] for u in range(n) for v in range(n)
                          if u != v and z["layer"][u] == l) / norm) for l in range(z["layer"].max() + 1)]
    kinds = sorted(set(z["last_map"].tolist()))
    share, controls = {}, {}
    for kind in kinds:
        m = z["last_map"] == kind
        r = float(z["fan_in"][m][0] / z["fan_out"][m][0])
        share[kind] = {"r": r, "measured": float(1 - z["null"][m].sum() / np.diag(B["F", "F"])[m].sum()),
                       "sign": (r / math.pi) / (1 + r / math.pi), "linear": r / (2 + r),
                       "F_energy_share": float(np.diag(B["F", "F"])[m].sum() / e["F"])}
        controls[kind] = {"clean": float(1 - z["clean_null"][m].sum() / z["clean"][m].sum()),
                          "plant": float(1 - z["plant_null"][m].sum() / z["plant"][m].sum()), "plant_pred": r / (1 + r)}
    rho_V_pred = kappa["C"] * e["C"] / (e["C"] + e["F"])
    S = z["gram_start"]
    D0, X = np.trace(S[n:, n:]), z["cross_start"]
    cos_D0_V = (np.trace(X[n:, n:2 * n]) + np.trace(X[n:, 2 * n:])) / math.sqrt(D0 * np.trace(GV))
    T = int(z["T"])
    beta = np.trace(GV) / e["I"]
    g0 = (float(z["closure"]) <= 1e-9 and abs(sum(chi.values()) - chi_total) <= 1e-9 and z["linear_err"].max() <= 1e-6
          and all(abs(c["clean"]) <= 0.05 and abs(c["plant"] - c["plant_pred"]) <= 0.05 for c in controls.values()))
    chi_I = chi["II"] + chi["2IF"] + chi["2IC"]
    return {"n": n, "loss0": float(z["loss0"]), "loss_T": float(z["loss_T"]), "sum_U2": float(sum_U2),
            "rho_T": rho_T, "rho_V": rho_V, "kappa": kappa, "S_C": S_C, "e": e, "chi": chi_total, "chi_blocks": chi,
            "chi_null_sd": sd, "chi_I": chi_I, "chi_by_layer": by_layer, "rho_V_pred": rho_V_pred, "share": share,
            "controls": controls, "linear_err": float(z["linear_err"].max()), "closure": float(z["closure"]),
            "cross_FC_diag": float(2 * np.trace(B["F", "C"]) / np.trace(GV)),
            "Z1_0": float(D0 / np.trace(S[:n, :n])), "Z1_T": float(e["D"] / e["I"]), "beta": float(beta),
            "retention": float(np.trace(GV) / (T * T * D0)), "cos_D0_V": float(cos_D0_V),
            "F1_law": float(rho_V * beta / (1 + beta)),
            "profile": {"U": profile(GU, z["layer"]), "V": profile(GV, z["layer"]),
                        **{a: profile(B[a, a], z["layer"]) for a in "CFI"}},
            "G0": bool(g0), "G1": bool(abs(chi_I) <= 0.05), "G2": bool(abs(rho_V - rho_V_pred) <= 0.05),
            "G3": bool(all(abs(s["measured"] - s["sign"]) <= 0.10 for s in share.values()))}


def report():
    out = {}
    for path in sorted(RAW.glob("L*.npz")):
        if "smoke" not in path.stem:
            z = dict(np.load(path))
            z["T"] = path.stem.split("_T")[1]
            out[path.stem] = analyse(z)
    (HERE / "measured.json").write_text(json.dumps(out, indent=1, default=float))
    head = ("cell", "loss", "rho_T", "kC", "S_C", "chi", "chi_I", "chi_FF", "2chi_FC", "rho_V", "rho_V pred", "kF",
            "share mlp", "share attn", "Z1_0", "Z1_T", "beta", "retention", "cos D0,V", "G0 G1 G2 G3")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, a in out.items():
        shares = sorted(a["share"].values(), key=lambda s: -s["r"])
        lines.append("| " + " | ".join([name, f"{a['loss_T']:.2f}"] + [f"{v:.3f}" for v in (
            a["rho_T"], a["kappa"]["C"], a["S_C"], a["chi"], a["chi_I"], a["chi_blocks"]["FF"], a["chi_blocks"]["2FC"],
            a["rho_V"], a["rho_V_pred"], a["kappa"]["F"], shares[0]["measured"], shares[1]["measured"])] + [f"{v:.3g}" for v in (
                a["Z1_0"], a["Z1_T"], a["beta"], a["retention"], a["cos_D0_V"])] + [
            " ".join("y" if a[g] else "N" for g in ("G0", "G1", "G2", "G3"))]) + " |")
    lines += ["", *(f"{g}: {sum(a[g] for a in out.values())}/{len(out)}" for g in ("G0", "G1", "G2", "G3"))]
    for label, value in (("kappa_C", lambda a: a["kappa"]["C"]), ("0", lambda a: 0.0)):
        lines.append(f"trivial rho_V = {label} within 0.05: {sum(abs(a['rho_V'] - value(a)) <= 0.05 for a in out.values())}/{len(out)}")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else measure("--smoke" in sys.argv)
