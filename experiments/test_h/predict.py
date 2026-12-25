"""The frozen predictions of hypothesis H for the optimizer switch, from the engine's first-step constants alone.

    python -m experiments.test_h.predict raw --model lm --optimizer muon --out DIR    # one `step_constants` call
    python -m experiments.test_h.predict freeze --out DIR                            # DIR/raw_*.json -> predictions

Per model, optimizer and parameter class, `StepConstants.function_space` at the training batch gives the class's
first-step numbers per unit of its multiplier (``gain``, ``rms``, ``greedy``), and the transforms' responses its
parameter-space step ``fro``. A predictor maps Adam's per-class optimum to another optimizer's: multiplier ratios

  gain     gain_adam / gain_O      equal first-order loss decrease (`StepConstants.group_constants`'s reading): H itself
  rms      rms_adam / rms_O        equal function-space step size
  greedy   greedy_O / greedy_adam  the one-step quadratic optimum of the class alone
  fro      fro_adam / fro_O        equal parameter-space step size (Moonlight's matching, read at step one)

``stat_gain`` / ``stat_rms`` multiply ``gain`` / ``rms`` by the transforms' stationary filter factors: with per-entry
gradient g_t = s + sigma xi_t, |s| << sigma, i.i.d. over steps, a filter with lag weights w (sum S1, square sum S2) has
signal-to-noise S1 / sqrt(S2) times one gradient's. A sign or orthogonal step is linear in that ratio at unit size, so
its aligned step grows by S1 / sqrt(S2); Adam's m_hat / sqrt(v_hat) has mean s / sigma against the first step's
sqrt(2 / pi) s / sigma, and size sqrt(S2). No measured number enters; Lion's and Muon's weights are read off the
executed filters, Adam's are its first moment's.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from experiments.test_h import common
from tensor_engine.torch_optim import DEFAULT_BETAS

PREDICTORS = ("gain", "rms", "greedy", "fro", "stat_gain", "stat_rms")
LAGS = 2000


def lag_weights(optimizer: str) -> list[float]:
    """The executed filter's weight on each of the last ``LAGS`` gradients, read off impulses through the transform's
    own ``filtered`` (a linear entrywise recursion); the identity transform has one weight."""
    transform = common.OPTIMIZERS[optimizer].transform
    if optimizer == "sgd":
        return [1.0]
    if optimizer == "adam":         # its bias-corrected first moment's weights at stationarity (no `filtered` hook)
        return [(1 - DEFAULT_BETAS[0]) * DEFAULT_BETAS[0] ** k for k in range(LAGS)]
    state, betas, out = {}, DEFAULT_BETAS, None
    for t in range(LAGS):
        g = torch.zeros(1, LAGS, dtype=torch.float64)
        g[0, t] = 1.0
        out = transform.filtered(g, state, betas)
    return out[0].flip(0).tolist()


def filter_factors(optimizer: str) -> dict[str, float]:
    """(aligned, size) of the stationary step over the first step's, in the noise-dominated limit (module docstring)."""
    w = lag_weights(optimizer)
    s1, s2 = sum(w), sum(x * x for x in w)
    if optimizer == "adam":
        return {"aligned": math.sqrt(math.pi / 2) * s1, "size": math.sqrt(s2), "s1": s1, "s2": s2}
    if optimizer == "sgd":
        return {"aligned": 1.0, "size": 1.0, "s1": s1, "s2": s2}
    return {"aligned": s1 / math.sqrt(s2), "size": 1.0, "s1": s1, "s2": s2}


def raw(model: str, optimizer: str) -> dict:
    s = common.setup(model, optimizer)
    data = s.data_law() if model == "lm" else None
    constants = s.predicted(common.batch_size(model), data)
    out = {"classes": {}, "stated": [st.name for st in constants.stated]}
    for cls, names in s.groups.items():
        f = constants.function_space(set(names))
        steps = [p for key, p in constants.params.items() if key[0] in names]
        out["classes"][cls] = dict(f, fro=math.sqrt(sum(p.response.fro ** 2 * p.lr ** 2 for p in steps)),
                                   transforms=sorted({p.transform for p in steps}), params=len(steps))
    return out


def freeze(out: Path) -> dict:
    frozen = {"filters": {o: filter_factors(o) for o in common.OPTIMIZERS}, "models": {}}
    for model in ("lm", "mlp"):
        paths = {o: out / f"raw_{model}_{o}.json" for o in common.OPTIMIZERS}
        if not all(p.exists() for p in paths.values()):
            continue
        rows = {o: json.loads(p.read_text()) for o, p in paths.items()}
        adam, ratios = rows["adam"]["classes"], {}
        for o in common.OPTIMIZERS:
            if o == "adam":
                continue
            ratios[o] = {}
            for cls in common.CLASSES:
                a, b = adam[cls], rows[o]["classes"][cls]
                (executed,) = b["transforms"]           # a class's own transform: Muon's vectors run Adam
                fa, fo = frozen["filters"]["adam"], frozen["filters"][executed]
                r = {"gain": a["gain"] / b["gain"], "rms": a["rms"] / b["rms"], "greedy": b["greedy"] / a["greedy"],
                     "fro": a["fro"] / b["fro"]}
                r["stat_gain"] = r["gain"] * fa["aligned"] / fo["aligned"]
                r["stat_rms"] = r["rms"] * fa["size"] / fo["size"]
                ratios[o][cls] = r
        frozen["models"][model] = {"first_step": rows, "ratios": ratios}
    return frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["raw", "freeze"])
    ap.add_argument("--model")
    ap.add_argument("--optimizer")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "raw":
        (out / f"raw_{args.model}_{args.optimizer}.json").write_text(json.dumps(raw(args.model, args.optimizer), indent=1))
    else:
        frozen = freeze(out)
        (out / "predictions.json").write_text(json.dumps(frozen, indent=1))
        for model, rec in frozen["models"].items():
            for o, by_cls in rec["ratios"].items():
                for cls, r in by_cls.items():
                    print(model, o, cls, " ".join(f"{k} {math.log2(v):+.2f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
