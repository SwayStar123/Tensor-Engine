# P271 — Depth-law affinity in beta: a parametric-LP certificate from the solver's exact output, replacing the sampled check

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
The finite-depth law lives in `tensor_engine/depth_law.py`, on `origin/cl-train-v42` @ 0efc54ed6. It is not yet on master, so read it with `git show`; file:line below is on that branch.
- **What the law computes.** It turns two exponent solutions into each coefficient's depth factor L^e_ind (1 + (L − 1) ρ)^(e_coh − e_ind) (`:161-166`). β = 0 is the aligned depth sum; β = 1 is the independent one.
- **What it rests on.** Every depth exponent must be affine in β on [0, 1] (docstring `:9-12`).
- **How that is checked today.** By sampling only: `INTERIOR = (1/4, 1/2, 3/4)` (`:26`), checked at `:154-158`, at the cost of five full `derive` calls (`:145-146`). Both P162 answers and the referee show this cannot prove affinity.
- **What inherits the gap.** Every `DepthFactor` ratio and bound, on the branch's test cases (`deep_transformer` ADAM / SGD and `attnres_graph`, `tests/test_depth_law.py:20-21`) and on any release model transferred along depth (Llama renders depth 1→2, `results/pro_answers/P157-llama-engine.txt:3`).

Target: **a theorem and a certificate, read from the solver's exact output at β = 0 and 1, that prove every reported depth exponent affine on all of [0, 1], or refuse while naming the stage, leaf or build decision that bends, replacing `depth_law.py:154-158`.**

Out of scope:
- P166's two-sided narrowing, supports, corner test and cell prototype (routed: verify/P166.md items 1-4).
- P162's non-identifiability of ρ_T and of the makeup (routed).
- Finite-depth corrections beyond the exponent.
- Other round-9 scopes: none parametrises the LP in β.

## Givens (refereed; take as given; do not re-derive)
- **`verify/P162.md` §5 and Next.** Three interior samples cannot prove affinity: a piecewise-linear bump in (1/16, 3/16) passes all three and both ends (`P162-sol.txt:138`, `P162-astra.txt:176`). No coefficient has been shown to bend.
- **`verify/P166.md`:**
  - (b) The fallback breaks nesting. Desiderata are all-or-nothing (master `assumptions.py:1890-1895`). With stability 0 ≤ x ≤ 2, desideratum x ≥ z and objective max −x, both corners give 0 but z = 1 gives −1.
  - Item 6. Endpoints miss a field change: lex-max (x, y) under x ≤ t, y ≤ x, y ≤ 2 − x gives y = min(t, 2 − t).
  - Item 9. The cell certificate (witness, stage duals carrying earlier values, coverage) is sound by stage induction (`LexMaxS`).
  - (c) Stored lex duals are RHS-independent, so yᵀb(θ) re-evaluates at zero LP cost, but the choice of dual matters.
  - Item 11. mp-LP enumeration is exponential.
  - Scripts: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P166/{p166.py,toys.py}`.
- **Existing parametric machinery** (P166-astra §3):
  - `parametric.py:13-48`: `ParametricFamily`, whose matrix is fixed and whose bounds are affine.
  - `parametric_verify.py:329` `verify_region`, and `:391` `verify_atlas`, which covers the nonnegative orthant.
  - `parametric_explore.py:431` `explore`.
  - `solve.py:5577` `_cone_family`, which builds such a family for joint rays.

## Code to tie to
- **The law:** `depth_law.py:110-124` (`_solution`: a full `derive` with `depth_coherence` replaced) and `:136-174`.
- **Where β enters:**
  - `assumptions.py:2107`, `:2141-2142`: Beta 0 / 1 are normalised to ALIGNED / INDEPENDENT.
  - `rules.py:273-283` `depth_coherence`.
  - `rules.py:239-250` `sum_gains`: max(K − K_eff/2, K/2). Its `:249` reads "the c of a beta is assumed".
  - `rules.py:259-270`: K_eff = size·β (`exponents.py:354`).
  - `rules.py:297` `_prune`.
  - `primitives/base.py:1383-1405` (`mono_max` differences).
  - `primitives/residual.py:56-57`, used at `:146`, and `hyper_residual.py:76`: branches taken only when `depth_how == "aligned"`, i.e. exactly at β = 0.
- **The LP:**
  - `solve.py:2806` `_lexicographic_solve`: one LP per ordered variable, an exact dual per stage (`SolveCertificate.steps`).
  - `:2533` `_certify_branches`: the desiderata leaf tree, with Farkas leaves.
  - `:2318` `SolveLog`.
  - `:1949` `_order_choices`.
  - Row constants are read at the axis weights (`exponents.py:327,467`).
- **Lean:**
  - `Proofs/Solver/Check.lean`: `:21-60` `Row` / `Step` / `Certificate` / `Feasible`, `:206` `SearchCertificate`, `:511` `LexMaxS`.
  - `Proofs/Solver.lean`: `:213` `disjOk_sound`, `:522` `lexMaxS_of_lexOk`.
  - `Proofs/Solver/Pruning.lean`: `:66` `evalR_fixed`, `:89` `combine_le`.
  - The generated `Proofs/Solver/DeepTransformerAdam/`.

## Targets
1. **The parametric lex theorem.** The family is A x ≤ b0 + β b1, with A fixed, pins affine in β, and β ∈ [0, 1].
   - Prove or refute: if the earlier stages are affine, stage k's value V_k is concave. Its graph is a polyhedron and its recession cone does not depend on β.
   - Prove or refute: one stage dual valid at both ends forces V_k = yᵀb(β) on all of [0, 1].
   - Prove or refute: chord agreement at one interior β already forces affinity.
   - If these hold, say exactly what the sampled check misses: it samples coefficients rather than stages, and it ignores unions, build decisions and differences of several stages.
   - Give the dual form, which needs no basis, and the basis form (the same lexicographic basis sequence). Handle degeneracy, ties, non-unique duals, and variables outside the order.
2. **Unions and the fallback.** The engine's value is the lex max over the leaves of the desiderata tree.
   - The certificate: the same winning leaf at both ends; each loser's affine dual bound below the winner at both ends (lexicographically, ties included); Farkas certificates for infeasible leaves; a constant fallback outcome.
   - Prove it sufficient, and give a counterexample for each clause.
   - Certify the readout as well: exponents are linear maps of LP values through `parameterize` (`parameterization.py:112`), some of them `Envelope`s.
3. **β-uniformity of the build.**
   - From the code, list every decision that can change with β: `_prune`, `mono_max`, `saturate` / `minimum` / `_proved`, the aligned-only `If`, `_order_choices`, eps / peak re-derivations and `derive` retries.
   - Give the condition under which the β = 0 and β = 1 builds are one parametric family: rows matched by `RowLog` provenance, equal coefficients, affine constants.
   - Decide whether `residual.py:56` makes the β = 0 end differ from its limit at 0+, and what e_coh should then be.
   - Evaluate one reading: K_eff = L^β is the row constant at weights (1 − β, β) on two formal copies of the depth axis. Then `_cone_family`, `explore`, `verify_atlas` and `swept` (`exponents.py:61`) would certify β exactly. Is this sound, what does it cost, and does it beat the endpoint certificate?
4. **Minimal export and the rule.**
   - What the law must read per `AxisSolve`: the β = 0 stage duals (already exported), the β = 1 values, the matched rows and the leaf tree.
   - Is a basis id per stage needed at all? What is the cost against five derives?
   - The rule's output: certified-affine, or a refusal naming its cause. Any new or removed `Stated`.
   - What the three branch cases and Llama's depth axis report, read from `derive`, never hand-written.
5. **Tests through `depth_factors`.** The certificate accepts the three branch cases with factors unchanged. Three planted controls must fire, in exact rationals:
   - a two-leaf union whose winner switches strictly between samples (it passes `INTERIOR`);
   - a monkeypatched rule decision flipping inside (1/4, 1/2);
   - P166's fallback.
6. **Lean.** For every β ∈ [0, 1], `LexMaxS` holds at the convex combination of the endpoint points, given bounds b0 + β b1 and endpoint certificates sharing stage duals. Also state the `SearchCertificate` union version. Name the lemmas, reusing `combine_le`, `evalR_fixed`, `lexMaxS_of_lexOk` and `disjOk_sound`. Give a generated instance built from `DeepTransformerAdam` at β = 0 and the β = 1 derive.

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
