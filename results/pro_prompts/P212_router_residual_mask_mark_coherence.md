# P212 — Muon router with a residual-dependent top-k mask: the mark-coherence parameter κ and the WEIGHTS upper reading

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine (small torch CPU probes ≤ 1024 wide, ≤ 1 min, if indispensable). Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R2b: the router half of V4.1's Muon refusal)
DeepSeek-V4.1 and Kimi K3 under Muon refuse their routes' coefficients (`route.py:205-235` `_unsplit_router`;
`results/pro_answers/P156-engine-9ca8e43e5.txt` `unresolved:`). P169 made the router's own part conditional on a per-route
`RouterSources` declaration, but only for marks coherent by source (the top-k mask independent of the residual). Real routers
select on x = μ_τ + ξ, so selection and marks decorrelate from the source. Partition: P211 (running) = the other flat
parameters upstream of the scores; **P212 (this one)** = the router's own update with a residual-dependent mask.

## Givens (refereed; quote, do not re-derive)
`results/pro_answers/verify/P169.md` in full (verdict tables, probe tables, "Routed output: why the declaration suffices",
work item 3 `RouterSources` with fields `coherent` ρ, `marks_coherent`, `sources` V_eff + exponent, `tag` fresh/current, and
its "Next" paragraph), and `results/pro_answers/P169-astra.txt` (5) exact floor + self-action identity, (6) polar two-sided
bound, (7) E q_f ∈ [ρ²r/V, ρr/V], (8) count rule; `P169-sol.txt` (1)–(2) law-free decomposition, (4) frequency inequalities,
(6) fresh mode law. `verify/P163.md` (no structural law without declarations). Release shape V4.1-Flash n = 5120, N = 384,
k = 6 (`docs/research/frontier_deepseek_v41_flash.md:32,99`). Probe scripts: the scratchpad `ref6/P169/` directory named in
verify/P169.md (`toy_V.py`, `block_law.py`, `replica_fresh.py`).

## Targets
1. **κ.** Extend (5)/(8) to a residual-dependent mask (top-k on x = μ_τ + ξ). Define the mark-coherence parameter κ (share of
   mark energy predictable from the source) and give the two-sided bound for the fresh-token router action A² in terms of
   (ρ, κ, V_eff, n, N, k, M, NS5 vs polar). Decide whether κ is **computable from the declared law** (ρ, router init scale, k,
   N, the score distribution: e.g. a Gaussian orthant / order-statistic quadrature for the probability that a source's
   selection survives its residual) or must itself be declared. If computable, give the closed form or a certified
   quadrature (no sampling on the coefficient path, todo O17).
2. **Acceptance.** Reproduce the toy at ρ = .5, M = 4096, V = 16: fresh 5.25 / 8.97 at E = 4 / 64 (`toy_V_rho05.out`), and the
   replica's fresh V = 256 values 3.44 → 8.16, inside the bound's interval. Say which regime V4.1-Flash sits in at
   V_eff ∈ {ρ·3.3·10⁵ crossover, N(1−1/k) = 320 cap}.
3. **WEIGHTS upper reading.** Prove the routed weights' change reading (P169 item 3(d)(iv)) under the certified Δz: the aligned
   sum over selected members is an upper bound, and the off-g part rests only on `uncorrelated members' own changes`; or
   give the counterexample.
4. **Engine rule.** Extend P169 item 3's `RouterSources` (κ field or its computation), `ROUTER_SOURCE_ACTION` terms and
   crossovers; refusal conditions (what stays refused without a declaration); file:line changes; predicted change on V4.1 and
   `tests/golden/derivation/moe.txt`; an executed test of the routed output with a negative control (marks independent of
   the source, κ = 0, where the coherent rule must not apply).
5. **Lean.** The statement of the κ bound, reusing `orthogonalise_quad_ge` (`Capture.lean:88`) and the routing proofs.
