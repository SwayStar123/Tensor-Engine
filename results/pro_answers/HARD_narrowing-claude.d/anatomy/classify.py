import json, re
from collections import Counter, defaultdict
A = "<scratchpad>/nar/anatomy"
J = json.load(open(A + "/stated_inventory.json"))
CLASSES = {
 "R1": "rule reading, other branch written in the rule (Under inside/over an If / pick / Choice input)",
 "R2": "rule reading, single-branch Under(S, e, over=K): CLT sum; LLN form is the premise-free alternative on upper rows",
 "R3": "rule reading without a written alternative (single-branch Under without over, read_under / sum_rule / backward in Python)",
 "OP": "op-level premise (Primitive.assumes / own_stated / upstream_stated): validity of the op's claim readings; no row link",
 "OPT": "optimizer-descriptor premise (Transform/Constraint assumes, rank/spectrum readings): step model; per parameter",
 "GS": "graph/structure-derived fact or reading (provenance, copies, liveness, tied/depth structure)",
 "IN": "user-declared input or trace fact (irreducible when supplied)",
 "SOL": "solver policy: order/exchange/symmetric choice, desiderata, fixed point, held/sampled joint rays, pruned checks",
 "GD": "Python guard or post-solve reading of solved values (eps onset, peak/init sizing, onset recurrence, crossovers, grown maps)",
 "SDE": "schedule premise (sde.schedule): row-free; fields lr/eps/wd/clocks only",
 "REN": "renderer premise (parameterize: decay, gauge, transfer): row-free; named fields only",
 "CAP": "capture certificate premise (capture.certificates -> Rule.capture): beside the coefficients",
 "OUT": "outside derive_for/parameterize coefficients (precision, first-step constants, tp, compounding, init law, seeded, cross-arch, claims-only)",
 "TXT": "text-only remainder of a checkable statement ('beyond the sample')",
}
OVERRIDE = {  # read at the cited site
 "activation alignment": ("R1", "rulelang/__init__.py:465 Under(.., SumGains(size, activation_alignment), over=size); shortconv.py Under(S, If(coherent|clt))"),
 "trained memory alignment": ("R1", "delta_rule.py _memory_gain Under inside If(how == aligned)"),
 "backward alignment": ("R2", "linear.py:83 Under((BACKWARD_ALIGNMENT,), gains, fan_out)"),
 "per-block grown action": ("R2", "linear.py:74 Under(.., Sub(blocks, active))"),
 "tap independence": ("R2", "shortconv.py Under(.., over)"),
 "polar router rows": ("R3", "linear.py:62 Under without over, inside If(flat & routed)"),
 "coefficient-gradient independence": ("R3", "attend.py / mix.py / route.py / hyper_residual.py Under without over"),
 "values-gradient independence": ("R3", "attend.py / mix.py Under without over"),
 "stream-gradient independence": ("R3", "hyper_residual.py Under without over"),
 "scan gradient independence": ("R3", "delta_rule.py _gradient Under"),
 "uncorrelated copy gradients": ("R1", "pick/broadcast_pick: If(INIT_COHERENT|trained, Term 0, Under(stated, Term 1, over))"),
 "tested-use noncancellation": ("R3", "rules.tested_use_stated via OnTestedInput -> read_under (semantics.py:451)"),
 "routed sign coherence": ("R3", "rules.tested_use_stated"),
 "update-input alignment": ("R3", "rules.tested_use_stated"),
 "random backward independence": ("R3", "claim regime of LINEAR_BACKWARD_RANDOM (Claim.regime, backward); .trained/.summed variants"),
 "trained random backward independence": ("R3", "Stated.trained of the above at GradientScale.TRAINING"),
 "summed backward noncancellation": ("R3", "Stated.summed: stated with a backward regime upstream (provenance._gradient_flow)"),
 "product scale coefficient": ("R3", "backward_scale.reading replaces a certified use's regime"),
 "non-lazy tensors": ("SOL", "assumptions.DESIDERATA: all-or-nothing desideratum family"),
 "nondegenerate reads": ("SOL", "desideratum family"),
 "previous-solve fixed point": ("SOL", "solve.py:4339 _check_previous_solve: Frozen rows read the previous solve"),
 "canonical built part": ("SOL", "propagation share fixed point (derive_propagation)"),
 "nested built share": ("SOL", "propagation share"),
 "unsettled built shares": ("SOL", "onset/propagation fixed point"),
 "built shares bounded": ("SOL", "Checked verdict"), "coupled rules sampled": ("SOL", "Checked verdict: sampled envelope"),
 "per-axis product kept": ("SOL", "Checked verdict"), "crossed-fan inits held": ("SOL", "Checked/held"),
 "inits held on joint rays": ("SOL", "_held_inits"), "order selection": ("SOL", "_order_choices.fix"),
 "exchange midpoint": ("SOL", "_order_choices.fix"), "symmetric point": ("SOL", "_solve_rows"),
 "order choice unchecked": ("SOL", "_order_choices.unchecked"), "slice maximality unchecked": ("SOL", "parts.check"),
 "row-block step unchecked": ("SOL", "parts.row_block_steps"), "attained divisors": ("SOL", "_unattained_divisors: lower-bound read"),
 "attained change not cancelled": ("SOL", "_state_uncancelled (non-lazy)"),
 "one-sided gradient coefficients": ("GD", "_state_one_sided_gradients"),
 "uniform ids": ("GS", "param_geometry / rulelang vocabulary read_share: row constant of lookup rows AND sde exposure; checkable"),
 "declared P_eff": ("IN", "assumptions.declared_positions"), "traced power laws along …": ("IN", "trace"),
 "decay equilibrium": ("REN", "parameterization.py:303"), "decay step stationarity": ("REN", "parameterization.py:303"),
 "decay equilibrium on a scale-invariant weight": ("REN", "decided at the use"),
 "unit base ratios": ("REN", "gauge.unit"), "per-token positions": ("REN", "parameterization.py:232"),
 "uniform terminal-risk transfer": ("REN", "OPTIMUM_TRANSFER"), "onset eps under the batch law": ("REN", "ONSET_EPS_SCHEDULE: guard r.grad.le(r.eps_gradient)"),
 "exchange execution arithmetic": ("REN", "exchange certificates"), "unreached parameter": ("REN", "status"),
 "eps-damped onset": ("GD", "size_eps"), "eps below the trained gradient": ("GD", "derive_uncertified guard"),
 "step sized at the init gradient": ("GD", "derive_uncertified"), "sgd sized by its largest gradient": ("GD", "_peak_sized_steps"),
 "gradient-linear step onset": ("GD", "_peak_onset"), "readout coherence": ("GD", "provenance.coherent_readouts"),
 "readout coherence, generic constants": ("GD", "provenance.coherent_readouts"),
 "norm eps dominance": ("OP", "norm.py Norm.assumes; checkable; eps crossover"), "spread attention": ("OP", "softmax/attend assumes; checkable"),
 "bounded radial share": ("OP", "norm own_stated; checkable"), "dense gradient support": ("OPT", "param_geometry.support_premises; checkable"),
 "use-sum noncancellation": ("GS", "solve._use_sum_stated per parameter; checkable"),
 "use positions": ("GS", "solve._use_positions_stated"),
 "depth coherence policy": ("R1", "Assumptions.depth_coherence Choice -> rules.depth_coherence"),
 "trained depth coherence": ("R1", "Choice input"), "asserted depth coherence": ("IN", "depth_law input"),
 "coherent averages": ("R1", "Assumptions.init_coherent / average_coherence Choice; derived default (provenance)"),
 "value-change coherence": ("R1", "rules.value_change_stated: Coherence Choice"),
 "route margin": ("OP", "route own_stated; route_margin_exponent scales a Change (normal-changing)"),
 "trained gain reading": ("R3", "base.py weight_gradient / product_sum etc."),
}

OVERRIDE.update({
 "common part of copy sum at …": ("GS", "solve._copy_stated: a copy-sum site read by a rule (P353: listed whether or not an exponent depends on it)"),
 "coherent copies at …": ("GS", "provenance.coherent_copies_stated"), "broadcast gradient mean at …": ("GS", "solve._broadcast_param_stated"),
 "depth-tied blocks": ("GS", "solve._tied_stated"), "per-layer buffers coincide": ("GS", "solve._buffers_coincide"),
 "per-layer buffers differ": ("GS", "solve._tied_stated"), "writes mean zero over depth": ("GS", "solve._tied_stated"),
 "exact cancellation": ("GD", "onset block_null, derive_uncertified"), "exact zero products": ("GD", "onset update>1, derive_uncertified"),
 "loss-invariant parameter": ("GS", "onset.invariant_params / unstepped_graph"), "gradient-cut parameter": ("GS", "unstepped_graph"),
 "shift-invariant loss": ("GS", "onset.invariances"), "random reader before a zero gate": ("GS", "solve._gated_reads"),
 "built read coherence": ("GS", "solve._built_repeated_reads"), "grown-map attainment": ("GD", "solve._stated on change"),
 "grown-map near identity": ("GD", "solve._grown_maps"), "grown update operator: decay": ("GD", "_descriptor_operators"),
 "grown response unchecked": ("GD", "_grown_response_unchecked"), "auxiliary selector objective": ("GS", "_auxiliary_loss_premises"),
 "streams read at their start's change": ("SOL", "grown_starts fixed point (_derive_with)"),
 "streams not read at their start's change": ("SOL", "grown_starts switched off"),
})
def auto(name, v):
    mods = {d["module"] for d in v["defs"]} | {s.split(":")[0].replace(".", "/") + ".py" for s in v["sites"]}
    sites = " ".join(v["sites"])
    refs = v["refs"]
    ctx = Counter(r[3] for r in refs)
    rmods = Counter(r[0] for r in refs)
    fns = Counter(r[2] for r in refs)
    if "beyond the sample" in name: return "TXT", "remainder"
    live = [r for r in refs if not r[0].startswith(("claims/", "tp/", "precision/", "validate", "probes", "linting", "torch_"))]
    lm = Counter(r[0] for r in live)
    if any(m.startswith("precision/") for m in mods) or set(lm) <= {"compounding.py", "seeded.py", "cross_arch.py", "step_constants.py", "step_damping.py", "latent.py", "init_law.py", "tp/kappa.py"} and (lm or any(m.split("/")[0] in ("step_constants.py", "init_law.py", "latent.py") for m in mods)) :
        return "OUT", "module"
    if any(s.startswith(("step_constants", "init_law", "tp.", "latent", "frontend")) for s in v["sites"]) and not lm:
        return ("IN" if "frontend" in sites else "OUT"), "site"
    if not live and refs: return "OUT", "claims-only"
    if ctx["Under"] or ctx["read_under"] or ctx["pick"]: return "R3", "Under/read_under"
    if any(s.startswith("sde") for s in v["sites"]) or (lm and set(lm) <= {"sde.py", "parameterization.py", "torch_bridge.py"}): return "SDE", "sde"
    if any(s.startswith("capture") for s in v["sites"]) or (lm and set(lm) <= {"capture.py", "calculus.py"} and "capture.py" in lm): return "CAP", "capture"
    if any(m in ("calculus.py", "update_norms.py", "filter_transforms.py", "newton_schulz.py", "gradient_spectrum.py", "relative.py", "score_clip.py") for m in lm) or any(s.split(".")[0] in ("calculus", "update_norms", "filter_transforms", "newton_schulz", "gradient_spectrum", "relative", "parts") for s in v["sites"]):
        return "OPT", "descriptor"
    if any(s.split(".")[0] in ("provenance", "copies", "liveness", "own_rows", "scalar_maps", "channel_law") for s in v["sites"]) or (lm and set(lm) <= {"provenance.py", "copies.py", "assumptions.py", "primitives/base.py", "linting.py", "onset.py"} and "provenance.py" in lm):
        return "GS", "structure"
    if any(s.split(".")[0] in ("crossover", "onset", "norm_ball") for s in v["sites"]): return "GD", "post-solve"
    if any(f in ("sum_rule", "backward", "_read_sum", "_forward_gains", "weight_gradient") for f in fns) and any(m.startswith("primitives/") for m in lm): return "R3", "python rule"
    if any(m.startswith("primitives/") for m in lm) or any(s.startswith("primitives") for s in v["sites"]): return "OP", "primitive"
    if any(s.startswith("solve") for s in v["sites"]) or "solve.py" in lm: return "GD" if ctx["decide"] else "SOL", "solve"
    if any(s.startswith("depth_law") for s in v["sites"]): return "IN", "depth_law"
    if "assumptions." in sites and not lm: return "IN", "builder in assumptions (input/declaration)"
    if "rules.py" in lm: return "R1", "rules.py Choice"
    return "OUT", "unmatched"
rows = []
for name, v in J["names"].items():
    if name in OVERRIDE:
        c, why = OVERRIDE[name]; how = "READ"
    else:
        c, why = auto(name, v); how = "AUTO"
    rows.append((name, c, how, why, ";".join(v["sites"])[:140]))
cnt = Counter(r[1] for r in rows)
print({k: cnt[k] for k in CLASSES}, sum(cnt.values()))
print("READ", sum(r[2] == "READ" for r in rows))
with open(A + "/stated_classes.tsv", "w") as f:
    f.write("name\tclass\thow\twhy\tsites\n")
    for r in sorted(rows, key=lambda r: (list(CLASSES).index(r[1]), r[0])):
        f.write("\t".join(r) + "\n")
json.dump({"classes": CLASSES, "counts": dict(cnt), "rows": rows}, open(A + "/stated_classes.json", "w"), indent=1)
for k in CLASSES:
    print(k, cnt[k], "|", "; ".join(r[0] for r in rows if r[1] == k)[:1500])
