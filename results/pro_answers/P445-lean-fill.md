All four `sorry`s in [TransposeExponent.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean) have been replaced with complete proofs (plus four private Gaussian helper lemmas and four Mathlib imports; no theorem statement, name, binder, or hypothesis was modified, and no compiler was run).

---

### 1. `spikeDegree_le` ([TransposeExponent.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean#L111-L148))
- **Status**: Fully proved.
- **Verified Mathlib lemmas**:
  - `Nat.strong_induction_on`, `Nat.one_le_pow'` — `Mathlib/Data/Nat/Init.lean`
  - `max_le` — `Mathlib/Order/Defs/LinearOrder.lean`
  - `Finset.sup_le` — `Mathlib/Data/Finset/Lattice/Fold.lean`
  - `pow_succ'` — `Mathlib/Algebra/Group/Monoid.lean`
  - Core/Batteries `Nat` & order lemmas (`le_trans`, `eq_or_lt_of_le`, `Nat.sub_self`, `Nat.zero_le`, `Nat.succ_pos`, `Nat.pow_le_pow_right`, `Nat.mul_le_mul_left`) — usage verified in `Batteries/Data/Nat/Lemmas.lean`, `Mathlib/Analysis/MeanInequalitiesPow.lean`, and [Borel.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/Borel.lean#L108)
- **Steps with any compilation uncertainty**:
  - Low risk: `omega` on integer division by `2` in `hdiv` and `hexp` (lines 131, 140, 142) — standard for Lean 4's `omega` with constant divisor `2`, though `Nat.div_le_div_right (by omega)` would be an immediate fallback if needed.

---

### 2. `aat_row_eq` ([TransposeExponent.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean#L152-L169))
- **Status**: Fully proved.
- **Verified Mathlib lemmas**:
  - `Matrix.mulVec_apply_eq_sum`, `Matrix.mul_apply` — `Mathlib/Data/Matrix/Mul.lean`
  - `Matrix.transpose_apply` — `Mathlib/LinearAlgebra/Matrix/Defs.lean`
  - `Finset.sum_mul`, `Finset.mul_sum` — `Mathlib/Algebra/BigOperators/Ring/Finset.lean`
  - `Finset.sum_comm` — `Mathlib/Algebra/BigOperators/Group/Finset/Sigma.lean`
  - `Finset.add_sum_erase`, `Finset.sum_add_distrib`, `Finset.sum_congr` — `Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean`
  - `Finset.mem_univ` — `Mathlib/Data/Fintype/Basic.lean`
- **Steps with any compilation uncertainty**:
  - None; every rewrite matches the exact syntactic form produced by the previous step.

---

### 3. `reflection_half` ([TransposeExponent.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean#L173-L232))
- **Status**: Fully proved.
- **Verified Mathlib lemmas**:
  - `Finset.measurable_sum`, `Measurable.mul`, `Measurable.pow_const`, `measurable_neg`, `Pi.measurableNeg` — `Mathlib/MeasureTheory/Group/Arithmetic.lean`
  - `measurable_fst`, `measurable_snd`, `Measurable.prodMk`, `measurable_pi_apply` — `Mathlib/MeasureTheory/MeasurableSpace/Constructions.lean`
  - `Measurable.comp`, `measurable_id`, `measurable_const`, `MeasurableSet.inter` — `Mathlib/MeasureTheory/MeasurableSpace/Defs.lean`
  - `measurableSet_le` — `Mathlib/MeasureTheory/Constructions/BorelSpace/Order.lean`
  - `IndepFun.comp`, `IndepFun.map_prod_eq_prod_map_map` — `Mathlib/Probability/Independence/Basic.lean`
  - `Measure.map_apply` — `Mathlib/MeasureTheory/Measure/Map.lean`
  - `Finset.sum_neg_distrib` — `Mathlib/Algebra/BigOperators/Group/Finset/Defs.lean`
  - `Finset.sum_congr` — `Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean`
  - `neg_nonneg` — `Mathlib/Algebra/Order/Group/Unbundled/Basic.lean`
  - `le_total` — `Mathlib/Order/Defs/LinearOrder.lean`
  - `measure_mono`, `measure_union_le` — `Mathlib/MeasureTheory/OuterMeasure/Basic.lean`
  - `two_mul` — `Mathlib/Algebra/Ring/Defs.lean`
- **Steps with any compilation uncertainty**:
  - Line 195 (`have hS : MeasurableSet S := hS1.inter (hS2.inter hS3)`) and line 205 (`rfl` for `hpre_pos`): relies on definitional equality between `{p | P ∧ Q ∧ R}` and `{p | P} ∩ ({p | Q} ∩ {p | R})` (right-associative `∧` and `Set.inter`/`Set.preimage` transparency). If `set` transparency ever interferes, `ext` + `change` would close them immediately.
  - Line 184–186: relies on `(f * g)` being definitionally `fun p => f p * g p` in `Finset.measurable_sum` (`Measurable.fun_mul` is the alternative if the elaborator doesn't unfold `Pi.instMul`).

---

### 4. `gaussian_sqnorm_half` ([TransposeExponent.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean#L236-L310)) and private helpers ([L20-L105](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean#L20-L105))
- **Status**: Fully proved.
- **Verified Mathlib lemmas**:
  - **Gaussian & MGF**: `mgf_fun_id_gaussianReal`, `integrableExpSet_fun_id_gaussianReal`, `integral_id_gaussianReal`, `variance_fun_id_gaussianReal`, `memLp_id_gaussianReal'` — `Mathlib/Probability/Distributions/Gaussian/Real.lean`; `iteratedDeriv_mgf_zero` — `Mathlib/Probability/Moments/MGFAnalytic.lean`; `interior_univ` — `Mathlib/Topology/Closure.lean`
  - **Derivatives**: `iteratedDeriv_succ'`, `iteratedDeriv_one` — `Mathlib/Analysis/Calculus/IteratedDeriv/Defs.lean`; `hasDerivAt_id'`, `HasDerivAt.deriv`, `HasDerivAt.congr_deriv` — `Mathlib/Analysis/Calculus/Deriv/Basic.lean`; `hasDerivAt_pow` — `Mathlib/Analysis/Calculus/Deriv/Pow.lean`; `HasDerivAt.const_mul`, `HasDerivAt.div_const`, `HasDerivAt.fun_mul` — `Mathlib/Analysis/Calculus/Deriv/Mul.lean`; `HasDerivAt.add`, `HasDerivAt.const_add` — `Mathlib/Analysis/Calculus/Deriv/Add.lean`; `HasDerivAt.exp` — `Mathlib/Analysis/SpecialFunctions/ExpDeriv.lean`
  - **$L^p$, product measure & variance**: `MemLp.mul` — `Mathlib/MeasureTheory/Function/LpSeminorm/CompareExp.lean`; `ENNReal.HolderTriple` — `Mathlib/Basic/ENNReal/Holder.lean`; `MemLp.comp_measurePreserving` — `Mathlib/MeasureTheory/Function/LpSeminorm/Basic.lean`; `memLp_finsetSum'` — `Mathlib/MeasureTheory/Function/LpSeminorm/TriangleInequality.lean`; `MemLp.integrable` — `Mathlib/MeasureTheory/Function/L1Space/Integrable.lean`; `measurePreserving_eval` — `Mathlib/MeasureTheory/Constructions/Pi.lean`; `integral_comp_eval` — `Mathlib/MeasureTheory/Integral/Pi.lean`; `integral_finsetSum` — `Mathlib/MeasureTheory/Integral/Bochner/Basic.lean`; `variance_eq_integral`, `variance_eq_sub`, `variance_sum_pi`, `meas_ge_le_variance_div_sq` — `Mathlib/Probability/Moments/Variance.lean`; `prob_add_prob_compl` — `Mathlib/MeasureTheory/Measure/Typeclasses/Probability.lean`
  - **NNReal / ENNReal / Algebra / Finset**: `NNReal.coe_div`, `NNReal.coe_one`, `NNReal.coe_natCast` — `Mathlib/Basic/NNReal/Defs.lean`; `ENNReal.one_ne_top`, `ENNReal.ofNat_ne_top`, `ENNReal.ofReal_one`, `ENNReal.ofReal_ofNat` — `Mathlib/Basic/ENNReal/Basic.lean`; `ENNReal.ofReal_le_ofReal` — `Mathlib/Basic/ENNReal/Real.lean`; `ENNReal.le_of_add_le_add_right` — `Mathlib/Basic/ENNReal/Operations.lean`; `ENNReal.mul_inv`, `ENNReal.mul_inv_cancel`, `ENNReal.div_ne_top`, `ENNReal.add_halves`, `ENNReal.ofReal_div_of_pos` — `Mathlib/Basic/ENNReal/Inv.lean`; `two_ne_zero` — `Mathlib/Algebra/NeZero.lean`; `one_le_two` — `Mathlib/Algebra/Order/Monoid/NatCast.lean`; `two_add_two_eq_four`, `Nat.cast_two`, `Nat.cast_three` — `Mathlib/Data/Nat/Cast/Defs.lean`; `two_mul`, `nsmul_eq_mul` — `Mathlib/Algebra/Ring/Defs.lean`; `zero_pow`, `zero_div` — `Mathlib/Algebra/GroupWithZero/Basic.lean`; `div_le_iff₀` — `Mathlib/Algebra/Order/GroupWithZero/Basic.lean`; `add_le_add_right` — `Mathlib/Algebra/Order/Monoid/Unbundled/Basic.lean`; `neg_le_abs` — `Mathlib/Algebra/Order/Group/Unbundled/Abs.lean`; `not_le` — `Mathlib/Order/Defs/LinearOrder.lean`; `Finset.sum_apply` — `Mathlib/Algebra/BigOperators/Pi.lean`; `Finset.sum_const` — `Mathlib/Algebra/BigOperators/Group/Finset/Basic.lean`; `Finset.card_univ`, `Fintype.card_fin` — `Mathlib/Data/Fintype/Card.lean`; `measure_mono` — `Mathlib/MeasureTheory/OuterMeasure/Basic.lean`; `measurableSet_le` — `Mathlib/MeasureTheory/Constructions/BorelSpace/Order.lean`; `Finset.measurable_sum`, `Measurable.pow_const` — `Mathlib/MeasureTheory/Group/Arithmetic.lean`; `measurable_pi_apply` — `Mathlib/MeasureTheory/MeasurableSpace/Constructions.lean`; `measurable_id'`, `measurable_const` — `Mathlib/MeasureTheory/MeasurableSpace/Defs.lean`
- **Steps with any compilation uncertainty**:
  - `memLp_sq_gaussianReal_zero` line 82 (`h4.mul h4 (r := 2) (hpqr := hht)`): the named parameters `r` and `hpqr` were verified directly in `Mathlib/MeasureTheory/Function/LpSeminorm/CompareExp.lean`, and `semiOutParam` unification is bypassed by passing both explicitly; if dot-notation interacts oddly with named implicit arguments, `@MemLp.mul _ _ _ _ _ _ _ 2 _ _ h4 h4 hht` or `haveI := hht; h4.mul h4` is a drop-in alternative.
  - `gaussian_sqnorm_half` lines 254–279: `set μ` and `set S` rely on Lean's typeclass search synthesizing `IsProbabilityMeasure μ` / `IsFiniteMeasure μ` through the local `let`-binding (same pattern as [Limits/Gaussian.lean](file:///C:/Users/ASUS/.ccpool/worktrees/a1f67a95/formal/TensorEngine/Proofs/Limits/Gaussian.lean#L164-L188)) and on `rw [hS_mean, hS_var] at h` matching `μ[S]` in `meas_ge_le_variance_div_sq`.
  - `integral_pow_four_gaussianReal_zero` line 39 (`h.exp.congr_deriv (mul_comm (E t) (w * t))`) and line 62 (`((hasDerivAt_id' 0).const_mul (3 * w ^ 2)).add ...`): rely on definitional equality between `E` / `fun t => Real.exp (w * t ^ 2 / 2)` and between `(f + g)` / `fun t => f t + g t`.
