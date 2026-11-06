# Optimizer calculus: open work (todo P0.13)

Follow-ups of task 24 (`docs/done.md` "More optimizers in the calculus (2026-10-29, task 24)"), each with its
reason.

## P0.13 Open work
- Adafactor's beta2_t = 1 - t^-c (c < 1) is a self-scaling clock between FIXED and SLOW: no memory class expresses it.
- Adam-mini's per-head Q/K blocks need the score's contraction axes in `ParamGeometry` (rows are used: constants only).
- A weight-relative step from a zero init is not executable (its floor is in units of RMS(W_1) = 0; it would need
  an absolute floor); LARS's original pre-filter ratio and LAMB's in-direction decay are not executed.
- AdaMuon: its rank crosses over near n ~ 1e3 (flat below, capped at ~424 lifted modes above, `SIGN_FULL_RANK`):
  the engine emits the flat rule at every width. Derive a rule across the crossover, and the shared-input action
  (`SIGN_SHARED_INPUT`; relu MLPs deviate at step 4).
- AdEMAMix's mixed memory (fixed fast EMA, slow EMA on the horizon) is not a memory class; MARS's exact form and
  global clip are not per-tensor steps.
- `drawn_step` (Adam-mini's blocks, Adafactor and the row / column post-step moments on several uses, Sign
  Newton-Schulz, Sinkhorn) draws Gaussian entries, blind to heavy-tailed signals (post-step moments on one use
  are closed forms in the law, an entry moment reads its E ||G||_1); a Gamma-matched draw of the signals' tails
  would remove that bias. Relative's first step on a vector needs the law to carry the stored init RMS.
- A drawn first step is refused above `DRAWN_ENTRIES` (2^24 entries), so those steps on a realistic vocab x d
  embedding or head (50k x 1k) have no first-step prediction until a closed form or a draw that does not
  materialise the matrix replaces them.
- The capture ledger constant is read at the fixed `capture.BETAS` (0.9, 0.99): exact for Muon / MARS-Muon (own
  momentum), not for a filter built from the group's beta1 (beta / (1 - beta) ranges 9 to 99); the group's betas
  would need to reach capture.
- Lean: no claims yet. Candidates: the trust-ratio norm identity, the rank-one exactness of the factored second
  moment, the AdEMAMix per-step bound, the MARS-approx kernel identity.
- Capture on a manifold is uncertified (`Constraint.keeps_row_space`): the retraction's radial term
  -(<W, U>/r^2) W (Stiefel's -W sym(W^T U)/s^2, a binding ball clip) leaves U's row space, and no bound on its
  share of the executed change exists. With one, a per-row sphere's normalised step on its out side (U D, column
  norms) still leaves it: the stream side (`roles.stream_sides`) would then have to reach the derivation.
- NorMuon's rows moment is a deterministic guard only at literal full row rank (`UNIT_ROW_MOMENT`), read off
  exponents only where fan_out grows strictly slower than fan_in and the rank cap; equal exponents (a fixed head
  against a fixed R, d_ff against d) rest on attainment, as does every case short of a bound on Q's row leverages.

## The upgrade from p9 / p15 (roadmap, 2026-11-05)

From the gpt-6-pro answers P9–P15 (`origin/pro-answers`, unverified until formalised). P9–P13 all refute their targets:
scalar exponents and invariants don't compose; the exact objects are the tangent law (optimizers) and joint-law
summaries (architectures). The formulation-first follow-ups P14 (architectures) and P15 (optimizers) don't overlap.
The upgrade, with the fuzzer's optimizer side as the check:
- per-state-variable grades instead of `output_homogeneity` (done: `grades.py`, task 79);
- the accumulated-covariance exponent α, so the lr exponent is r = (1+α)/2 − u (K^-1 for sign after a slow EMA,
  measured −1.00);
- β-clock transfer β_K' = β_K^((K/K')^a), with the memory class from the gap order;
- fixed-β averaging certificates (Poisson / contraction, rates K^-1/2 and K^-1/3), which would derive the fixed-memory
  Muon / Lion rules the engine refuses today;
- a monotone orthogonaliser (exact polar or a monotone NS polynomial): the exact polar factor is monotone (response
  PSD, PD under Gaussian noise), so Muon's response is PD there; the sign change recorded for fixed-memory Muon belongs
  to the executed quintic Newton–Schulz, which isn't monotone;
- typed claims (exact / bounded / conditional / UNKNOWN).

Other engine-relevant P9–P13 claims to triage and formalise: γ = 1 − 1/(p+v) in the frozen-linear class; η* ∝
B^((d+1)/2) below the noise scale; λ_T = −log r / T, with log-parametrised decays needing no T power in their lr;
Laurent-polynomial exactness for polynomial programs.
