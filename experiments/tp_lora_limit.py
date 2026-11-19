"""LoRA adapters in the Tensor Programs limit: which A init is maximal? (validation only, never an input to a rule)

`tensor_engine.tp` now represents the CLT fluctuation of a fixed-dimension output (here A x, rank fixed) as a random
variable, so the adapters of a zero-init B A on a frozen pretrained base move in the limit (before, A x's LLN limit was
0 and no adapter ever moved). The graph is `tp_frozen_order.adapters` (a residual stack, repeated blocks of
tanh(W_up + B A) -> W_down + B A between a frozen embedding and unembedding), Adam with eps -> 0 (sign-like; the engine's
eps at the trained gradient scale would dominate the first step's B gradient, see the draft).

Arms: the solver's rules with A's init (and the learning rates of A and B) replaced by hand. For each arm the limit's
leading order of every tensor's per-step change is compared with the engine's own claims for that parameterization
(`Derivation.delta`, `Derivation.issues`); the arm is *maximal* if the logits change by Theta(1) from step 2 on and
nothing exceeds its claim, *unstable* if some tensor grows beyond the engine's claim, *lazy* if the logits change by
less than Theta(1).

    python -m experiments.tp_lora_limit --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import functools
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.tp_frozen_order import OUT, adapters, hand, pretraining_rules
from tensor_engine import ADAM, SGD, Mono, derive_for, parameterize
from tensor_engine.tp.compare import conventions, engine_orders, particle_noise, tp_orders, verdicts
from tensor_engine.tp.program import LimitModel
from tensor_engine.tp.series import Saturated

n = Mono.of
OPTS = {"adam": ADAM, "sgd": SGD}
LR = {"adam": 0.02, "sgd": 0.5}
ADAPTERS = ("W_up", "W_down")


def arms(opt) -> dict:
    """{label: derivation}: A's init exponent s (n^-s), A's and B's update exponents a, b (mu = n^-a, n^-b)."""
    engine = derive_for(adapters(pretrained=True), opt)

    def arm(s, a=None, b=None):
        sig = {f"{w}_A": n(width=-Fraction(s)) for w in ADAPTERS}
        mus = {}
        if a is not None:
            mus.update({f"{w}_A": n(width=-Fraction(a)) for w in ADAPTERS})
        if b is not None:
            mus.update({f"{w}_B": n(width=-Fraction(b)) for w in ADAPTERS})
        return hand(engine, sig, mus)

    return {
        "engine (A n^-1, lr_B 1)": engine,
        "A n^-1/2, lr_B n^-1/2 (upstream-first)": arm("1/2", b="1/2"),
        "A n^-1/2, lr_B 1 (LoRA+ rates)": arm("1/2", b=0),
        "A n^-3/4, lr_B n^-1/4": arm("3/4", b="1/4"),
        "A n^-3/4, lr_B 1": arm("3/4", b=0),
        "A n^-3/2, lr_B 1": arm("3/2", b=0),
        "A n^-1, lr_B n^-1/2": arm(1, b="1/2"),
        "A n^-1, lr_A n^-1/2": arm(1, a="1/2", b=0),
    }


def limit_model(d, opt, seed: int, tokens, targets, pre_targets, base, base_depth, lr, pre_steps, virtual: int,
                sample: int):
    """The fine-tuning graph's limit: the pretrained base is trained first (its pretraining rules, adapters held),
    then frozen (`experiments.tp_frozen_order.limit_model` with eps -> 0)."""
    rules = parameterize(d, opt)
    pretrained, pre, d_pre, rules_pre = pretraining_rules(d, opt)
    merged = {name: rules_pre[name] if name in pretrained else rules[name] for name in d.graph.params}
    model = LimitModel(pre, d_pre, merged, opt.with_base(eps=0.0), base, base_depth, base_lr=lr, seed=seed,
                       virtual=virtual, sample=sample)
    held = {name: model.hyper[name] for name in d.graph.params if name not in pretrained}
    for name in held:
        model.hyper[name] = replace(model.hyper[name], transform=None)
    model.train(tokens, pre_targets, pre_steps)
    for name in pretrained:
        model.hyper[name] = replace(model.hyper[name], transform=None, lr=None, eps=None)
    model.hyper.update(held)
    return model


def trace_orders(d, opt, opt_name, steps, pre_steps, seed, fewer: int = 1) -> list:
    """`tp_orders` of the fine-tuning limit at `LimitModel`'s default particle counts over ``fewer``."""
    tokens, targets = torch.tensor([[0], [3], [5], [6]]), torch.tensor([[1], [2], [4], [7]])
    pre_targets = torch.tensor([[5], [6], [0], [3]])
    base, base_depth = {"vocab": 8, "d_model": 16, "rank": 2}, {"stream": 2}
    model = limit_model(d, opt, seed, tokens, targets, pre_targets, base, base_depth, LR[opt_name], pre_steps,
                        LimitModel.VIRTUAL // fewer, LimitModel.SAMPLE // fewer)
    trace = model.train(tokens, targets, steps)
    if trace.saturated is not None:      # `LimitModel.train` stops there and reports it
        raise Saturated(trace.saturation)
    if trace.refusals:
        raise RuntimeError(f"the limit refused: {trace.refusals}")
    return tp_orders(trace, steps)


def run(opt_name: str, seed: int, steps: int, pre_steps: int, pairs: int) -> dict:
    """Per arm, the verdict rows of the limit, each row larger than the engine's marked unresolved where ``pairs``
    full-count replica seeds flag the particle error as dominating it (`compare.particle_noise`): the Z-dot estimates of
    the frozen base's Gaussian matrices leave an O(1) Monte Carlo term, which hides a real r^-1/2 change (a lazy
    arm's)."""
    opt = OPTS[opt_name]
    out = {}
    for label, d in arms(opt).items():
        info = {"issues": [str(i) for i in d.issues], "lazy": {k: str(v) for k, v in d.lazy().items()},
                "params": {k: (str(r.sigma), str(r.mu)) for k, r in d.params.items() if r.mu is not None}}
        is_convention = conventions(d)
        try:
            replica = functools.partial(trace_orders, d, opt, opt_name, steps, pre_steps)
            traced = replica(seed)
            family = {(r.quantity, r.name, r.step) for r in verdicts(traced, engine_orders(d))
                      if r.verdict.startswith(("TP LARGER", "TP larger")) and not is_convention(r)}
            noise = particle_noise(traced, replica, seed, pairs, family)
        except (Saturated, RuntimeError) as e:     # a tensor outgrows what the limit can hold (a bounded map, the logits)
            out[label] = {**info, "rows": [], "blew_up": str(e)}
            continue
        rows = [r for r in verdicts(traced, engine_orders(d), noise) if not is_convention(r)
                and r.name != "stream"]
        out[label] = {**info, "rows": [(r.quantity, r.name, r.step, None if r.engine is None else str(r.engine),
                                        None if r.tp is None else str(r.tp), r.coef, r.verdict) for r in rows]}
    return out


def classify(r: dict, steps: int) -> str:
    """maximal / lazy / unstable from the rows after the degenerate first steps (step >= 3). A row is evidence only if
    it is not noise (`run`: only rows larger than the engine's are tested; the lazy count is of all such rows); a
    lazy arm's (engine: some tensors change by r^-1/2) real changes are under the limit's noise floor, so it is reported
    as lazy as claimed, not confirmed."""
    if "blew_up" in r:
        return "unstable (the limit's own check: " + r["blew_up"] + ")"
    late = [row for row in r["rows"] if row[2] >= 3 and row[0] in ("delta", "update")]
    larger = [row for row in late if row[6].startswith("TP LARGER") or row[6].startswith("TP larger")]
    if larger:
        return "unstable (TP above the claim: " + ", ".join(sorted({row[1] for row in larger})[:4]) + ")"
    unresolved = [row for row in late if row[6].startswith("unresolved")]
    if r["lazy"]:
        return "lazy as claimed (r^-1/2 changes sit under the particle noise: %d unresolved rows)" % len(unresolved)
    if any(row[6].startswith("TP smaller") for row in late):
        return "below the claim: " + ", ".join(sorted({row[1] for row in late if row[6].startswith("TP smaller")})[:4])
    return "maximal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opts", nargs="+", default=["adam"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pairs", type=int, default=16, help="full-count replica seeds of the particle-noise test")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--pre-steps", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    for opt_name in args.opts:
        results = {seed: run(opt_name, seed, args.steps, args.pre_steps, args.pairs) for seed in args.seeds}
        (OUT / f"lora_limit_{opt_name}.json").write_text(json.dumps(results, indent=1))
        print(f"\n=== {opt_name}")
        for label in results[args.seeds[0]]:
            r0 = results[args.seeds[0]][label]
            verdict = [classify(results[s][label], args.steps) for s in args.seeds]
            print(f"  {label:42s} engine issues: {len(r0['issues'])}, lazy: {len(r0['lazy'])}; limit per seed: {verdict}")


if __name__ == "__main__":
    main()
