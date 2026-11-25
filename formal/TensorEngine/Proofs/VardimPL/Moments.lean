/- P71 Proposition 9 (p7c Theorem 1 with moment feedback) on the shipped evaluator, for programs with no initial
   arrays (the first input reads no vectors): if every input `σ_k φ_k` and moment map `ψ_b` is jointly
   pseudo-Lipschitz in (moments, history row), every executed vector has width-uniform empirical class-averaged
   moments of every natural order, and every scalar moment uniform absolute moments, over every balanced profile;
   no rank hypothesis. ClipMom supplies the vector table for the whole family. Jensen's bound (4.23) gives
   the scalar table, and dropping the unread moment maps gives the moment-free theorem. -/
import TensorEngine.Proofs.Programs.ClipMom.FeedbackMoments
import TensorEngine.Proofs.Programs.Univ.Markov
import TensorEngine.Proofs.VardimPL.Witness

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-- For `K ≥ 1`, `1 + L (1 + 2K)^p ≤ (1 + L) 3^p K^p`. -/
theorem one_add_clipLip_le {L : ℝ} (hL : 0 ≤ L) (p : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    1 + L * (1 + 2 * K) ^ p ≤ (1 + L) * 3 ^ p * K ^ p := by
  have h3 : (1 + 2 * K) ^ p ≤ 3 ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith) (by linarith) p
  have h1 : 1 ≤ 3 ^ p * K ^ p :=
    one_le_mul_of_one_le_of_one_le (one_le_pow₀ (by norm_num)) (one_le_pow₀ hK)
  nlinarith [mul_le_mul_of_nonneg_left h3 hL]

variable {C : Type} [DecidableEq C] {T : ℕ} {L B R : ℝ} {p : ℕ}

/-- P71 Proposition 9 (1.1)–(1.2) for TP3 [A:366-379], uniformly over programs with common PL and bias bounds. -/
theorem uniform_moments_family (J : ℕ) :
    ∃ Mv Ms : ℕ → ℕ → ℝ, ∀ S' : Spec C, S'.M = J → FeedbackPLProgram S' T L p →
      (∀ k < T, |S'.σ k * S'.φ k 0 0| ≤ B ∧ |S'.ψ k 0 0| ≤ B) → ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν →
      ∀ k < T, ∀ q : ℕ,
        (Integrable (fun W => empMoment S' N W k q) (law S' N) ∧ ∫ W, empMoment S' N W k q ∂law S' N ≤ Mv k q) ∧
        Integrable (fun W => |outMoment S' N W k| ^ q) (law S' N) ∧
          ∫ W, |outMoment S' N W k| ^ q ∂law S' N ≤ Ms k q := by
  obtain ⟨Mv, Ms, hM⟩ := Programs.ClipMom.FeedbackCase.moment_tables
    (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  refine ⟨fun k q => max (Mv k q) 0, fun k q => max (Ms k q) 0, fun S' hJ P hb N ν hB k hk q => ?_⟩
  obtain ⟨hv, hs⟩ := hM ⟨S', N, ν, hB, hJ.le, P, hb⟩ k hk q
  exact ⟨integrable_integral_le (measurable_empMoment_of N (fun _ hj => P.continuous_input hj)
      (fun _ hb => P.continuous_moment hb) hk q) (fun W => empMoment_nonneg N W k q) (le_max_right _ _)
      (hv.trans (ENNReal.ofReal_le_ofReal (le_max_left _ _))),
    integrable_integral_le ((continuous_outMoment_of N (fun _ hj => P.continuous_input hj)
      (fun _ hb => P.continuous_moment hb) hk).abs.pow q).measurable (fun W => by positivity) (le_max_right _ _)
      (hs.trans (ENNReal.ofReal_le_ofReal (le_max_left _ _)))⟩

omit [DecidableEq C] in
/-- The biases `|σ_k φ_k(0, 0)|`, `|ψ_k(0, 0)|`, `k < T`, are at most their sum. -/
theorem bias_le (S : Spec C) (T : ℕ) : ∀ k < T,
    |S.σ k * S.φ k 0 0| ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) ∧
      |S.ψ k 0 0| ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) := fun k hk => by
  have h := single_le_sum (f := fun j => |S.σ j * S.φ j 0 0| + |S.ψ j 0 0|)
    (fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)) (mem_range.2 hk)
  exact ⟨le_trans (le_add_of_nonneg_right (abs_nonneg _)) h, le_trans (le_add_of_nonneg_left (abs_nonneg _)) h⟩

/-- P71 Proposition 9 (1.1) gives the balanced-profile vector moment estimate for TP3 [A:366-379]. -/
theorem uniform_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q := by
  obtain ⟨Mv, _, hM⟩ := uniform_moments_family (C := C) (T := T) (L := L) (B := _) (R := R) (p := p) S.M
  exact ⟨Mv, fun N ν hB k hk q => (hM S rfl P (bias_le S T) N ν hB k hk q).1⟩

/-- P71 Proposition 9 (1.2) gives the balanced-profile scalar moment estimate for TP3 [A:366-379]. -/
theorem uniform_scalar_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ b < T, ∀ q : ℕ,
      Integrable (fun W => |outMoment S N W b| ^ q) (law S N) ∧
        ∫ W, |outMoment S N W b| ^ q ∂law S N ≤ M b q := by
  obtain ⟨_, Ms, hM⟩ := uniform_moments_family (C := C) (T := T) (L := L) (B := _) (R := R) (p := p) S.M
  exact ⟨Ms, fun N ν hB b hb q => (hM S rfl P (bias_le S T) N ν hB b hb q).2⟩

/-- Relabelling the seed within each class relabels every executed vector within its class. -/
theorem outVec_permute {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ} (π : CoordinatePerm N)
    (W : WIdx S N → ℝ) (k : ℕ) (i : Fin (N (S.outputClass k))) :
    outVec S N (permuteWeights S π W) k i = outVec S N W k (π (S.outputClass k) i) := by
  rw [outVec_apply S _ (Nat.lt_succ_self k), outVec_apply S _ (Nat.lt_succ_self k), execute_permute]
  simp [permuteHistory, coordinateMap]

/-- `|x|^q ≤ 1 + |x|^⌈q⌉` for real `q ≥ 0`. -/
private theorem abs_rpow_le_one_add_pow (x : ℝ) {q : ℝ} (hq : 0 ≤ q) : |x| ^ q ≤ 1 + |x| ^ ⌈q⌉₊ := by
  rcases le_total |x| 1 with h | h
  · linarith [Real.rpow_le_one (abs_nonneg x) h hq, pow_nonneg (abs_nonneg x) ⌈q⌉₊]
  · rw [← Real.rpow_natCast]
    linarith [Real.rpow_le_rpow_of_exponent_le h (Nat.le_ceil q)]

private theorem abs_moment_of_ceil {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : Measurable f) {q B : ℝ} (hq : 0 ≤ q) (hi : Integrable (fun W => |f W| ^ ⌈q⌉₊) μ)
    (hle : ∫ W, |f W| ^ ⌈q⌉₊ ∂μ ≤ B) :
    Integrable (fun W => |f W| ^ q) μ ∧ ∫ W, |f W| ^ q ∂μ ≤ 1 + B := by
  have hpt := fun W => abs_rpow_le_one_add_pow (f W) hq
  have hdom : Integrable (fun W => 1 + |f W| ^ ⌈q⌉₊) μ := (integrable_const 1).add hi
  have hqi : Integrable (fun W => |f W| ^ q) μ :=
    hdom.mono' (hf.abs.pow_const q).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (Real.rpow_nonneg (abs_nonneg _) _)]
      exact hpt W)
  refine ⟨hqi, (integral_mono hqi hdom hpt).trans ?_⟩
  rw [integral_add (integrable_const 1) hi, integral_const, probReal_univ, one_smul]
  exact add_le_add le_rfl hle

/-- P71 Proposition 9 per coordinate and for real orders: every executed coordinate has `E|h_i^k|^q` bounded
    uniformly over all balanced profiles, `q ≥ 0` real; a class's coordinates are exchangeable, so each one's
    moment is the expected class average. -/
theorem uniform_coord_moments_feedback {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : FeedbackPLProgram S T L p) :
    ∃ M : ℕ → ℝ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℝ, 0 ≤ q →
      ∀ i : Fin (N (S.outputClass k)), Integrable (fun W => |outVec S N W k i| ^ q) (law S N) ∧
        ∫ W, |outVec S N W k i| ^ q ∂law S N ≤ M k q := by
  obtain ⟨M, hM⟩ := uniform_moments_feedback S P
  refine ⟨fun k q => 1 + M k ⌈q⌉₊, fun N ν hB k hk q hq i => ?_⟩
  obtain ⟨hI, hle⟩ := hM N ν hB k hk ⌈q⌉₊
  have hc : ∀ j, Continuous fun W => outVec S N W k j := fun j =>
    continuous_outVec_of N (fun _ hj => P.continuous_input hj) (fun _ hb => P.continuous_moment hb) hk j
  have hn : (0 : ℝ) < N (S.outputClass k) := by exact_mod_cast hB.pos _
  have hint : ∀ j, Integrable (fun W => |outVec S N W k j| ^ ⌈q⌉₊) (law S N) := fun j =>
    (hI.const_mul (N (S.outputClass k))).mono' ((hc j).abs.pow _).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), empMoment, mul_div_cancel₀ _ hn.ne']
      exact single_le_sum (f := fun j => |outVec S N W k j| ^ ⌈q⌉₊) (fun _ _ => by positivity) (mem_univ j))
  have heq : ∀ j, ∫ W, |outVec S N W k j| ^ ⌈q⌉₊ ∂law S N = ∫ W, |outVec S N W k i| ^ ⌈q⌉₊ ∂law S N := fun j => by
    have hmp := permuteWeights_measurePreserving S (Function.update (fun _ => 1) (S.outputClass k) (Equiv.swap i j))
    conv_rhs => rw [← hmp.map_eq]
    rw [integral_map (f := fun W => |outVec S N W k i| ^ ⌈q⌉₊) hmp.measurable.aemeasurable
      ((hc i).abs.pow _).aestronglyMeasurable]
    simp [outVec_permute]
  have hi : ∫ W, |outVec S N W k i| ^ ⌈q⌉₊ ∂law S N ≤ M k ⌈q⌉₊ := by
    refine le_of_eq_of_le ?_ hle
    simp only [empMoment]
    rw [integral_div, integral_finsetSum _ fun j _ => hint j]
    simp only [heq, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  exact abs_moment_of_ceil (hc i).measurable hq (hint i) hi

/-- p7c Theorem 1 for vector-only, moment-free programs with no initial arrays (the first input is the constant
    f₀·1): the feedback theorem without the unread moment maps. -/
theorem uniform_moments_pl {C : Type} [DecidableEq C] (S : Spec C) {T : ℕ} {L R : ℝ} {p : ℕ}
    (P : PLProgram S T L p) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : C → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < T, ∀ q : ℕ,
      Integrable (fun W => empMoment S N W k q) (law S N) ∧ ∫ W, empMoment S N W k q ∂law S N ≤ M k q := by
  obtain ⟨M, hM⟩ := uniform_moments_feedback (R := R) S.dropMoments P.dropMoments
  refine ⟨M, fun N ν hB k hk q => ?_⟩
  have e : (fun W => empMoment S.dropMoments N W k q) = fun W => empMoment S N W k q :=
    funext fun W => empMoment_dropMoments S P.momentFree N W hk q
  obtain ⟨h1, h2⟩ := hM N ν hB k hk q
  rw [e] at h1 h2
  exact ⟨h1, h2⟩

/-- Theorem 1 for the SwiGLU-type witness (pseudo-Lipschitz of degree 1). -/
theorem swiglu_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Bool → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 5, ∀ q : ℕ,
      Integrable (fun W => empMoment swigluSpec N W k q) (law swigluSpec N) ∧
        ∫ W, empMoment swigluSpec N W k q ∂law swigluSpec N ≤ M k q :=
  uniform_moments_pl swigluSpec swigluSpec_pl

/-- Theorem 1 for the transpose-reusing `Aᵀ ReLU(A·1)` witness. -/
theorem reluGram_uniform_moments (R : ℝ) :
    ∃ M : ℕ → ℕ → ℝ, ∀ (N : Unit → ℕ) (ν : ℝ), Balanced N R ν → ∀ k < 2, ∀ q : ℕ,
      Integrable (fun W => empMoment reluGramSpec N W k q) (law reluGramSpec N) ∧
        ∫ W, empMoment reluGramSpec N W k q ∂law reluGramSpec N ≤ M k q :=
  uniform_moments_pl reluGramSpec reluGramSpec_pl

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.uniform_moments_family
#print axioms TensorEngine.VardimReal.uniform_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_scalar_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_coord_moments_feedback
#print axioms TensorEngine.VardimReal.uniform_moments_pl
#print axioms TensorEngine.VardimReal.swiglu_uniform_moments
#print axioms TensorEngine.VardimReal.reluGram_uniform_moments
