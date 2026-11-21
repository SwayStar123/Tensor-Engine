# P218 — Muon-family updates inside the TP limit program at fixed rank, and growing rank

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R8: the TP reference withheld for every Muon-family release rendering)
The TP limit calculator (`tensor_engine/tp/`) refuses any optimizer transform outside its program (`tp/program.py:107,365`,
`tp/reference.py:93`; `calculus.py:744,1499`, `update_norms.py:525`) and width-growing rank against its fixed-count training
(`tp/compare.py:639`, `tp/reference.py:101`). On the Muon / Moonlight renderings of Llama / GDN / KDA
(`results/pro_answers/P157-*-engine.txt`) and V4.1's default (`P156-engine-9ca8e43e5.txt`: `muon_rms` and `balanced`
assignments) that withholds the whole TP comparison: ≈ 119 transform-gap and ≤ 100 rank-gap group rows
(`results/sweeps/P200c_refusal_inventory.md`, clusters 2-3). The TP limit is the engine's reference for its own exponents
(todo "The TP limit as the reference", P0.5).

## Givens (refereed)
- Muon's update in the TP / mean-field literature: check every attribution against `docs/papers/` (never from memory).
- P159 / P160 (`results/pro_answers/verify/P159.md`, `P160.md`): flat-spectrum / capture laws, product-Wishart after the filter,
  NS5 Marchenko–Pastur gain. P82, P91–P94 (NS susceptibility, not monotone). `findings_log` 2026-11-12 ("exact polar has a
  rank-independent operator bound"), 2026-11-04 (rank crossover).
- The engine's `derive_in_limit_regime` already rederives at fixed counts.

## Targets
1. **Muon in a Tensor Program.** At fixed rank R (fixed number of positions per step, the TP's fixed-count regime), the polar
   factor of a sum of R outer products g_p x_pᵀ is (G Gᵀ)^{-1/2} G with G Gᵀ an R × R Gram of TP scalars: prove the update is a
   Netsor⊤-expressible map of finitely many vectors with coefficients that are (continuous, polynomially bounded) functions of
   their limiting Gram (the inverse square root of a positive-definite R × R matrix), and that NS5 (5 fixed polynomial steps
   on the Frobenius-normalised input) is too; give the limit update rule the calculator should execute, including
   `muon_rms`'s RMS rescaling and `Balanced`'s alternating normalisations (row / column norms are TP scalars? or not: they are
   per-coordinate, say exactly what is and is not expressible).
2. **Growing rank.** When the counted rank grows with width (full-rank Muon on many positions), the update is not a
   finite-R TP object: give the limit that is (e.g. the R → ∞ limit after n → ∞, or a joint regime), and what the engine
   should report — a comparison at fixed R (which R makes it the right reference for the rendered exponents), or a refusal
   that is forced (prove the TP limit at growing rank does not exist in the program class).
3. **Engine rule.** File:line changes in `tp/program.py` / `tp/updates.py` (a transform rule for `orthogonal` / `muon_rms` /
   `balanced` at fixed R); which release comparisons then run (counts from the renderings); an executed check: the calculator's
   limit update against a direct finite-width Muon step at widths 64–1024 on a 2-layer MLP, the error falling like n^-½, with a
   negative control (a transform the rule does not cover, still refused).
4. **Lean.** The statement that the fixed-R polar update is a composition of program ops with a continuous Gram function,
   reusing the Netsor / master-theorem declarations in `formal/TensorEngine/`.
