# P266 — Fixed-count TP reference for flat Muon updates whose growing fan is below its counted uses at base

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
Under Muon the TP reference (`tensor_engine/tp/reference.py:137-169` `limit_reference`) runs only on a derivation read at the limit's counts: `derive_in_limit_regime` (`reference.py:106-111`) calls `at_measurement` at `BATCH, POSITIONS = 2, 4` (`:28`) and then sets `rank="auto"`. The preflight `rank_regime_mismatches` (`tp/compare.py:238-249`, raised at `:637-640`) refuses any flat parameter whose counted rank min(R, fan_in, fan_out) grows. `read_rank` (`calculus.py:1815-1857`) picks the term smallest **at the base**.

The GDN and KDA gates `b_proj`/`a_proj` are n4 × n256 (heads = width/64, `experiments/models/llama.py:68-78`; `results/pro_answers/P157-gdn-engine.txt:16-17,32-33,48-49`, `P157-kda-engine.txt:16,33,50`). Their base fan is 4 < B·P = 8, so the fan is chosen, the rank reads "full" and grows, and the preflight refuses (GDN 6 groups, KDA 3). The TP limit (n → ∞ at fixed counts) sits in the eventual branch, where R = 8 binds past ratio 2. So neither hybrid has a fixed-count TP reference at the release base. Llama/Moonlight alone clears the preflight (by code reading), once P218's `UnitRMS` limit rule lands. Target: **a theorem saying exactly when a fixed-count TP limit is a valid reference for a derivation whose base-read rank term differs from its eventual term. Build the engine rule on it: compare at the eventual branch with the crossover reported, or choose the smallest TP counts and base sizes that put the base in that branch without changing the model. Add a negative control that must still refuse.**

Out of scope:
- P218 work items 1-3 (`UnitRMS`/`Rescaled` TP rule, exact-polar rank guard, `Balanced`), routed; assume item 1 landed.
- P275, P272, P267/P261.
- V4.1: its route coefficients are undetermined (`P156-engine-9ca8e43e5.txt:176`).

## Givens (refereed; take as given, do not re-derive)
- `results/pro_answers/verify/P218.md` (whole); `P218-astra.txt` §1 and :136-138; `P218-sol.txt` :97.
  - Row 2: the factorisation P(DKXᵀ) = D A^{†/2} P(A^{1/2}KB^{1/2}) B^{†/2} Xᵀ with R×R Grams.
  - Rows 4 and 6: polar is continuous only at stable product rank; NS5 needs a positive limit of ‖G‖_F or ε.
  - Row 14: growing rank against the original tables is FORCED for the fixed-list `FiniteRank` class.
  - Row 15: joint and iterated limits differ. ‖P(M)y‖²/‖y‖² → R/n; at n = 1024 this is 0.2523 at R = n/4 and 0.0028 at R = 4.
  - Row 17: GDN/KDA stay refused at B·P = 8.
  - Astra :138: the reference uses the eventual binding term.
- Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P218/`.
  - `mlp_check.py/.out`: limit vs finite Muon, n^-1/2 error with PD Grams; a leading-degenerate control stalls at 0.21.
  - `side_checks.py/.out`.
- `verify/P159.md`:
  - row 1: monomial min/max bands and the least onset n*;
  - row 4: transfer is certified to every larger width iff the base is in the band, else a permanent error;
  - rows 8 and 17: the executed Muon lag lifts 6.98 / 186.9 / 71.4 / 127.0 / 30.6 from `Orthogonal.lag_response`.
- `verify/P160.md` rows 2, 16, 21: fixed-m capture, r = fan_out read by `rank="auto"`, leverage 1.882B at step 5. Do not redo capture.

## Code
- `calculus.py`: `read_rank` (1815-1857), `_crossings` / `_meeting` (1990-2001, 1734-1736), `RankReading.bounds` (1667-1693), `LAG_LIFT` (1621-1627), `RANK_READING` (1610-1619), `counted_rank` (2011-2015), `RANK_ONE_GRADIENT` (1579-1582).
- `tp/compare.py:238-249, 637-640`; `tp/reference.py:28, 97-111, 137-169`; `validate.py:536-558` (`at_measurement`).
- `tp/limits.py:88-183` (`Orthogonal.grown_step`); `tp/updates.py:264-282` (`muon_core`, which scales the Grams to the base fans at :270-271).
- `tests/test_tp_reference.py`:
  - :166-171, `W_grid`: base fan_in 4 < 8, the same gap in a toy;
  - :219-233, full vs limit regime.

## Targets
1. **Soundness.** Take t steps, counts (B, P), and a flat fixed-memory Nesterov Muon matrix (NS5 and exact polar) whose counted terms are monomials on a ray. Prove or refute that the TP exponent of every row (`forward`, `delta`, `grad`, `update`), for it and everything downstream, equals the derivation's exponent read at the **eventual** term of min(R_t, fan_in, fan_out). Here R_t is the lifted count (`LAG_LIFT`). Treat the base-scaled Grams explicitly. Does a base on the wrong side of the crossover change only coefficients (P159 row 4's persistent error) or also exponents? If the claim is false, give a counterexample and the strongest true replacement, e.g. a condition on the crossover ratio against the step-t lift.
2. **Smallest matching counts.** Give the exact smallest (BATCH, POSITIONS, steps), and base heads if needed (`check_regroups`, `tp/tape.py:70-79`, must pass), for which `read_rank` picks the eventual term on every flat Muon parameter of GDN and KDA. Account for the lag lift at steps ≥ 2. Does steps = 1 alone suffice? Give the TP cost (`virtual`, `sample`) and say which of targets 1 and 2 the engine should use.
3. **Engine rule.**
   - The change, one of three:
     - an eventual-branch reading in `read_rank` for `derive_in_limit_regime`;
     - `rank_regime_mismatches` judging the eventual exponent;
     - target 2's counts.
   - The report field: the crossover ratio and the base's side.
   - Which refusals remain, and new or removed `Stated` (does `RANK_READING`'s "the derived ones do not transfer" change?).
   - Whether the `W_grid` test flips.
   - The negative control that must still refuse. Candidates:
     - an eventual term that still grows (positions or a vocab cap on the ray);
     - a base tie (`calculus.py:1836-1839`);
     - the original "full" derivation.
4. **Release reach.** Which GDN, KDA and Llama/Moonlight parameters reach the comparison. For the Llama/Moonlight fixed-count `limit_reference`, give:
   - each group's rank term (R = 8 against `wk`/`wv` n64 and MLP n704) and its transform;
   - the engine exponents per row, read from `derive_in_limit_regime`'s derivation (name the code path, never hand-write them);
   - the remaining blockers.
   Acceptance (executed): `limit_reference` agrees on Llama/Moonlight and on GDN under the rule, and the negative control raises `LimitRefusal` naming the parameter.
5. **Lean.** State target 1's exponent identity for a min of monomials. Reuse:
   - `Exp.val_mono` and `val_le_maxList` (`formal/TensorEngine/Proofs/RuleCheck/Exp.lean:211,216`);
   - `MuonBatch.muon_exec_limit_full` (`Proofs/MuonBatch/FinalLimit.lean:91`);
   - `orthogonalise_frobenius_le` (`Proofs/MuonBatch/RankCap.lean:169`).

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
