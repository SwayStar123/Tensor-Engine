# P217 — Early delta-rule rows 1-3 and gated / atomic gradients: the GDN / KDA first-step and kappa refusals

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R7: the GDN / KDA hybrids' first-step and κ refusals)
The release hybrids' first-step constants and arm (d)'s κ (`experiments/demos/arm_d.py`, PROTOCOL arm (d)) are refused for a
delta layer's q / k / β / per-channel decay and everything feeding them: the stream gradient through W_qᵀ reads E‖Jᵀg‖² ~ ε^-½
at order 1 (`docs/todo.md:40-45`). Inventory: `results/sweeps/P200a_refusal_inventory.md` clusters 3 and 5 (`norm.py:684,860,866`,
`base.py:1186`, `delta_rule.py:436`, `norm.py:517`; ≈ 15 GDN / 24 KDA immediate groups, 27 / 30 first-step groups),
`results/sweeps/P200b_refusal_inventory.md` rank 8 (`latent.py`, `step_constants.py:499,1156,1218,1265,1696,1872`: missing
first-step law on gated / atomic gradients; the inverse-moment failure at :499 has a divergent moment),
`results/sweeps/P200c_refusal_inventory.md` ("missing low-tail normaliser response in backward", `program.py:627`,
`tape.py:564`).

## Givens (refereed; do not re-derive)
- P79, P85 (`results/pro_answers/verify/row0.md`, `row0_r2.md`, `p85.md`, `p79.md`): position 0 by 1-D quadrature over s at the
  actual ε (breakpoints √(ε/U), R_ε), un-refusing W_q / W_k and upstream under Adam / sign at d_v ≥ 2 and SGD without
  coincidence (`ROW0_REGULAR_JOINT`, `ROW0_BACKGROUND`, `ROW0_COEFF_ANTICONC`). **Rows 1–3 (orders 2–4) are not covered by P79's
  rule and stay refused** — that is the target here.
- P151 (`verify/P151.md`: fixed-ε regularised limit; option B DECIDED: `_floor == 0` gate + `FIXED_EPS_PARTICLES` premise),
  P141, `verify/deltakernel.md`, `verify/delta2.md`, `verify/attnkernel.md`, `verify/normstat.md`.
- A delta layer's v and per-head decay are radial (`DeltaRule.radial_inputs`): only q / k / β / a per-channel decay stay refused.

## Targets
1. **Rows 1–3.** Extend P79's position-0 law to positions 1–3 (orders 2–4 of the delta recurrence's early rows): the joint law
   of the L2-normalised key / query at early positions (few accumulated terms, so the inverse normaliser has a heavy low tail),
   its ε-regularised inverse moments at the actual ε (closed form or certified 1-D / 2-D quadrature, no Monte Carlo on the
   coefficient path, todo O17), and the first-step change and gradient moments they feed. Say from which position on the
   generic (concentrated) law applies, with a certified error.
2. **Gated / atomic gradients.** For the gate-conditioned gradients (`latent.py` sites, `step_constants.py:499`): where the
   undamped inverse moment diverges, give the damped (ε or Adam-ε) moment that the executed step actually reads, and the
   first-step law with zero atoms (Adam's sign at zero gradient), so these become derived rather than refused.
3. **Engine rule.** File:line changes; which GDN / KDA groups' first-step constants and κ become derived (counts on the P157
   GDN / KDA renderings' groups); an executed check against the shipped first-step path at toy size with a negative control
   (ε → 0 where the refusal must stay, the moment genuinely divergent).
4. **Lean.** The early-position inverse-moment bound, reusing the P79 / row-0 statements in `formal/TensorEngine/`.
