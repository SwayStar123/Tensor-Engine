# P154 — Lean-friendly proofs that discharge PNInitHolder (P137 (4) and (7)) for the Gaussian pre-norm stack

You are a research mathematician and Lean 4 + Mathlib expert with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, lake or training. Tiny numpy/sympy checks are fine.
- Write the complete answer in your reply.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- The deliverable is proofs a Lean lead can formalise with the least machinery: give each lemma as a Lean 4 statement (Mathlib names where they exist, e.g. `MeasureTheory`, `ProbabilityTheory.IndepFun`, `gaussianReal`, `integral_prod`, `MemLp`), its proof in steps small enough to formalise one at a time, and which Mathlib lemmas each step uses. Prefer elementary arguments (polynomial moments, Fubini, Hölder, finite sums, Jensen) over heat flow, Itô calculus, Gaussian processes or entropy methods that Mathlib lacks.

## Givens (refereed)
- `results/pro_answers/P137-astra.txt` + `verify/P137.md`: HS1 is false, but HDEPTH holds for the gain-free pre-norm ReLU MLP at α = ½ via the additive form, sewing (5), the channel identity (8), and the moment / Hölder bounds (4), (6), (7).
- Branch `cl-hdepth-gauss` (read with `git show origin/cl-hdepth-gauss:<path>`), Lean under `formal/TensorEngine/`. It already proves the additive `PNHDepth`, `Sewing.sewing` (P137 (5)), `PNNet.kres_sum_db_two` (8), `hdepth_of_flow` (κ = 0), and `prenorm_trained_half_flow`, all with 0 sorry and standard axioms. The one remaining hypothesis is `PNInitHolder`: (7) for the init maps on E, with E(1+K)^12 = O(1) uniformly in N. Find its exact Lean statement on the branch.
- The lead's decomposition, in dependency order:
  - B0: a joint-law def. The blocks' (Za_l, Zb_l), l < L, are jointly independent, independent of the embedding and readout, with bounded aspect ratio m/n.
  - B1: P137 (4), isotropic case. For g with iid N(0,1) coordinates in ℝ^n, fixed z, σ ≥ 0 and p ≥ 2: (E‖z+σg‖^p)^{2/p} ≤ ‖z‖² + σ²(n+p−2).
  - B2: the one-layer conditional step. For X measurable in σ(blocks < l) and the fresh (A_l, B_l) independent of it: ‖|X + cB_lφ(A_l N(X))|_n‖_p² ≤ ‖|X|_n‖_p² + c²(1+(p−2)/n)C, plus the difference version.
  - B3: P137 (6), iterating B2 over a dyadic interval.
  - B4: the chaining (7) from B3 at p = 33n. It needs meshes, a finite max, the sum over dyadic levels, continuity extension, measurability of K as a countable sup, and E(1+K)^12 ≤ C. This is the hardest piece.

## Targets
1. **B1.** An elementary, Mathlib-friendly proof of (E‖z+σg‖^p)^{2/p} ≤ ‖z‖² + σ²(n+p−2) for real p ≥ 2, or for even integer p if that is much cheaper. If you restrict p, say what B3/B4 then need, and whether even p = 2k suffices downstream (B4 uses p = 33n). Candidates: rotate z onto e₁ to reduce to a 1-D noncentral moment plus an independent χ²; a binomial expansion for even p; a hypercontractivity-free induction on p. Check the constant numerically.
2. **B4 restated.** Replace the net argument with a deterministic Garsia–Rodemich–Rumsey or Kolmogorov-type lemma: a continuous map on a finite-dimensional ball whose increments are controlled in an integral (Besov-type) sense is Hölder, with an explicit constant. Then take moments. Give the exact statement in the form `PNInitHolder` needs, with dimension n appearing only where unavoidable. Say whether the uniform-in-N bound survives the dimension factor at p = 33n, and give a counterexample if it does not, with the strongest true replacement.
3. **B2's conditional integration.** The cheapest Mathlib route for "integrate the fresh independent block first" (`IndepFun` + `integral_prod` / `condExp` on a product space). Say whether modelling the law as an explicit product measure (B0 as a definition, not a hypothesis) removes most of the cost.
4. **Total plan.** Order, estimated Lean size per lemma, and which existing `formal/TensorEngine/` declarations each reuses, so that two Lean leads can work in parallel (B0+B2+B3, and B4) without overlap.
