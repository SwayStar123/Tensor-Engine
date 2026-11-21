# P210 — Fixed-memory batch / duration rules: Muon's quintic response exponents and the fixed-memory iso-horizon refusal

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R1: the largest refusal in the engine)
The derivation goldens hold 6 168 undetermined batch / duration cells (lr, eps, wd along `batch` and `tokens`), all from two
reasons in `tensor_engine/sde.py`:
- 4 664 + 232: "transform muon (adam inside HyperP) fixed-beta stationary response and integrated covariance are underived"
  (`sde.py:1132`), every Muon / HyperP param under a `TrainingScale` with `stationary_response=None`;
- 1 272: "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
  (`sde.py:107` `NO_JOINT_DRIFT_DIFFUSION_SCALING`, `_has_joint_scaling` at `:446`), the vector (Adam-like) parameters of the
  same Muon / HyperP optimizers, whose clocks are fixed.
Tally: `results/sweeps/und_tally.txt` (`results/sweeps/und_tally.py`). todo O10 (`docs/todo.md:138`).
Release reach: DeepSeek-V4.1's default optimizer runs Muon at `memory_class='fixed'`, momentum 0.95, Nesterov
(`results/pro_answers/P156-engine-9ca8e43e5.txt:4-88`); the Llama / GDN / KDA Moonlight variants likewise
(`results/pro_answers/P157-*-engine.txt`, MUON sections). Any user who declares batch or duration axes with fixed betas, which
is how almost everyone trains, gets every Muon coefficient along batch / duration refused.

## Givens (refereed; do not re-derive)
- Fixed-memory Adam / sign / Lion / `Dual` / exact-polar Muon derive under stated certificates; only the quintic remains
  (`docs/findings.md:73-81`, `:111-121`). Adam's batch / duration exponents under Gaussian innovations in all three memory
  classes equal `sde.schedule`'s (`docs/findings.md:111-118`, Lean Θ only).
- The shipped quintic NS (3.4445, −4.7750, 2.0315; 5 steps) is not monotone; the exact polar factor is
  (`docs/findings_log.md:2424-2440`).
- Mean susceptibility positivity is FALSE in general: generic rank-2 laws indefinite; independent-entry 513×513 and separable
  1001×1001 (κ = 37.6 per side) counterexamples; Gaussian F of rank ≥ 4 positive in all tested draws; damping moves the sign
  change from κ ≈ 846 to κ ≈ 20–25 (`results/pro_answers/verify/p82.md`, `verify/p91_p93.md`). Sampling certificates (P93) are
  infeasible at realistic sizes.
- Under a β = 0.95 momentum filter the measured duration slope is a linear lag / startup term plus a nonlinear excess ≈ +0.07
  that does not decay with K (`verify/p94.md`).
- Fixed-memory and fast-state limits carry a nonzero Poisson-corrector drift (`docs/findings_log.md:1244-1251`); the slow /
  hybrid limits (`:1266-1272`).
- Engine: `sde.py:1095-1170` (the gating), `:796` `_readout_response`, `:817` `_readout_certificate` (monotone + unit-ball LMO
  route), `:137` `FIXED_MEMORY_RESPONSE`, `:146` `DECLARED_RESPONSE`, `TrainingScale` `:292`; `calculus.py:328` `MemoryClass`;
  `Transform.monotonicity`.

## Targets
1. **Exponents without positivity.** The engine needs the batch / duration *exponents* of the stationary mean response m and
   integrated covariance Γ of fixed-β quintic Muon, not the sign of the susceptibility J. Using the 0-homogeneity of the
   normalised NS map and fixed memory (O(1) filter horizon), prove or refute: m and Γ scale exactly as for the exact polar
   factor (or as `_readout_response` computes), with the quintic's J entering only through an O(1) constant whose *sign and
   nondegeneracy in the direction of the mean gradient F* are the only extra premise. State that premise precisely
   (e.g. ⟨F, J F⟩ ≥ c‖F‖² for the realised noise law at the base point, or its matrix analogue) and prove it suffices for
   the drift to stay a descent drift of the right exponent and the diffusion of the right exponent.
2. **A checkable condition.** Turn the premise of 1 into something the engine can decide without sampling or fitting:
   (a) a closed-form sufficient condition on the quintic's scalar map and the declared spectral law (where `q + t q′ > 0` on
   the occupied singular-value band, the monotone band; `verify/p91_p93.md` shows h′ < 0 on 11 intervals), with the band read
   from what the engine already declares (`Orthogonal` rank / `flat_spectrum` / `full_rank_gradient`, damping ε); or (b) a
   quadrature with a certified error over the declared law (Marchenko–Pastur for a Gaussian full-rank F); or (c) prove no
   structural condition exists and the refusal is forced (counterexample family that realistic laws reach). Say what the
   engine reports at V4.1's shapes (read `experiments/models/deepseek.py`).
3. **The 1 272 vector cells.** For an elementwise transform with fixed clocks inside a Muon / HyperP optimizer, decide whether
   `NO_JOINT_DRIFT_DIFFUSION_SCALING` is forced (no iso-horizon family exists: prove it, and say what the engine should then
   report — the family it can offer, e.g. the batch / duration ray on which a fixed β is consistent) or an engine artefact
   (the joint scaling exists under another reading of m, Γ: give it).
4. **Engine rule.** Inputs (descriptor fields, declared law), the exponents per column, stated premises (new `Stated` or
   checks), refusal conditions; file:line changes; predicted change on the goldens (which of the 6 168 cells become derived,
   with what monomial) and on V4.1 / Moonlight; an executed conformance test through the shipped `EngineOptimizer` whose
   predicted slopes come from the derivation, with a negative control (a law where the premise fails and the refusal must stay).
5. **Lean.** The statement of the homogeneity-exponent lemma of target 1, naming `formal/TensorEngine/` declarations to reuse
   (the Adam batch / duration Θ theorems behind `docs/findings.md:111`).
