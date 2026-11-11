Task 114a, P39. Source of truth: `pro_answers_compare/P39.md` (branch `pro-answers`).

## Corrections (refuted as stated)
- **`random backward independence`** (`assumptions.py`, `claims/linear.py`): a transposed use of W0 is not its CLT size, even in the wide limit.
  - Ordered uses (forward before transpose): within [1, 1+ρ]× the CLT reading.
  - Unordered uses: within [(1−√ρ)₊², (1+√ρ)²], and can cancel.
- **`bounded radial share`** (`primitives/norm.py`, `claims/norm.py`, `claims/positivity.py`, `coefficient_certificates.py`): a norm's output gradient at init *can* have a Θ(1) radial share.
  - Under ordered reuse the sharp bound is 1−∏_w(1+ρ_w)⁻¹.
  - This holds under the Gaussian Tensor Program hypotheses: E G²·E Y² > 0, a fixed finite program, fixed consumers and aspect ratios.
  - A backward built from the forward output need not have one: the cubic loss's h² has every relevant covariance E[ξ³] = 0.
- **Non-Gaussianity**: a nonzero Ż does not make the limit non-Gaussian; it is "in general not jointly Gaussian".
- **The norm backward's attainment at init**: master read every RMS/L2 norm-backward term as `lower`. That rested on the refuted radial share.
  - RMS/L2 terms now read `conditional` on the stated `bounded radial share`; centred norm terms read `conditional` on `bounded centred share` and require at least three entries per statistic.
  - No certificate replaces it. Parity read from the provenance sweep is not an exact flip symmetry through contractions (`linear` drops the parity of untouched dims).
  - Three successive per-use guards were each broken, so none ships.

## Assumption accounting
- **Removals:** none. This PR states more, it does not remove anything.
- **Provenance and attainment changes:** drawn bias sharing is now tracked along broadcast axes, including growing axes with reference size one. An unproved feature-reduction mean remains `upper_only`, with `feature-reduction init mean` stated. The shared draw-law predicate had also broadened residual certification to constant-param uses without exact flip rules; the review fix restores their exclusion, including normally initialized uses. There is no blanket claim of unchanged certification.
- **declared:**
  - `bounded radial share` governs RMS/L2 norm-backward terms (`conditional`); `bounded centred share` governs centred norm-backward terms (`conditional` where the structural dimension check holds);
  - `random backward independence` stays stated with the corrected text.
- **failed:** none by measurement. The refuted readings are corrected above.

Optimizer coefficient formulas are unchanged. Derivation output can change through the corrected lineage, stated assumptions and attainment statuses; regenerate and inspect the derivation golden in the cloud.

## Validation
- **Regressions through the reader and shipped autograd:**
  - The reviewer's parallel-gradient witness (x = c·w, u = n⁻²·w, RMS/L2/LayerNorm) reads `conditional` on its stated share, which the witness violates. Its L2 kept fraction equals (ε/(S+ε))², inside a Laurent–Massart χ² band, falling as n⁻²; the RMS/LayerNorm variants check their corresponding exact ε-suppressed fractions. This test failed on the prior head.
  - Executed counterexamples for the corrected texts:
    - ordered sandwich: exact law χ² with mean 1+ρ−1/n, Laurent–Massart band at 2e⁻²⁰;
    - unordered and radial product: exact Wick moments with Chebyshev bands at 1e-3;
    - cubic loss: Bernstein band.
  - `param_parity` was reverted: a drawn gain adds no parameter parity. `test_a_drawn_gain_sum_keeps_its_unproved_mean_reading_upper_only` checks the bound classification and named assumption for scalar, partially broadcast and coordinate gains.
  - `test_a_shared_shortconv_gain_draw_cannot_certify_a_normalized_residual` checks that the shared ShortConv/Gain draw is excluded as a flip source and the attainment reader returns no lower certificate, with `orthogonal inputs` missing. Shipped primitive execution checks the even branch, nonzero cross moment and collapse at the allowed half step. Written locally; cloud execution is pending.
- **Historical Lean results (`TransposeBounds`, before the current review edits):** the ordered sandwich, the unordered bounds, the radial product bound, and realisable witnesses. These are algebraic cores tied as `special_cases`.
  - full build: `Build completed successfully (6145 jobs).`
  - `TwoStepCert`: `Build completed successfully (3499 jobs).`
  - All 7 theorems: `depends on axioms: [propext, Classical.choice, Quot.sound]`.
  - No `sorryAx`; `lean_imports` is clean.
- **Historical tests at f8bb40c** (master merged; these do not verify the current review edits):
  - fast tier: `frontier replicas: reduced (--replicas)` / `17607 passed, 27 skipped, 29 xfailed, 110 warnings in 4124.68s (1:08:44)`
  - touched files (positivity, provenance, transpose_bounds): `frontier replicas: reduced (--replicas)` / `1159 passed, 1 warning in 325.53s (0:05:25)`
- Latest review edits are edit-only and unverified at runtime locally. `NOTES_CX.md` lists every cloud generator and verification command. Regenerate `Generated/Positivity.lean`, `docs/formalization_map.md` and recheck the derivation golden. Execution goldens were not regenerated; no execution formula changed.

## Open
- The coefficient certificates and the first-step constant still read the uncorrelated kept fraction 1 − r(2 − r)/n.
- A sound `lower` certificate for the norm backward needs an exact-parity analysis: every primitive declaring its exact flip effect, and contractions keeping the parity of their uncontracted dims. That is future work.
- No per-use discharge of `random backward independence`. It needs the Lean cores tied to the limit row map (`GenX.zG`) and a graph decision of per-matrix use order.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01PBa7UJUW7EbZkTjAkeGgsg
