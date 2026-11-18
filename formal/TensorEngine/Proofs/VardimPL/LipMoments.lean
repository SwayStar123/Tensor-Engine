/- p7c §3, Lemma `lipschitz_program_uniform_moments` for the shipped evaluator with moment feedback (no initial
   arrays, so `e ≡ 1` and the swap term vanishes): width-uniform `L^{2a}` bounds on every executed coordinate and on
   the empirical `2a`-th moment, an explicit constant times `(1+Λ)^k`, `Λ = max(L, √R Lm)` (`Λ = L` without moment
   feedback, `Lm = 0`). -/
import TensorEngine.Proofs.VardimPL.Bridge
import TensorEngine.Proofs.VardimPL.Energy
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-- The lemma's constant without `(1+Λ)^k`: mean, fluctuation and complement parts at `K_* = Kstar R J`. -/
def lipMoment (R J B : ℝ) (a k : ℕ) : ℝ :=
  Real.sqrt R * B * (1 + Kstar R J) ^ (k + 1) +
    (a + Real.sqrt 2) * ((k + 1) * Real.sqrt R * B * (1 + Kstar R J) ^ k) +
    Real.sqrt (R * a) * B * (1 + Kstar R J + 2 * Real.sqrt (4 * (k + 1) * a)) ^ (k + 1)

/-- A pointwise bound `c` is an `L^p` bound under a probability measure. -/
private theorem eLpNorm_le_of_forall_le {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
    {g : Ω → ℝ} {c : ℝ} (p : ℝ≥0∞) (hg : Measurable g) (h : ∀ ω, ‖g ω‖ ≤ c) :
    eLpNorm g p P ≤ ENNReal.ofReal c := by
  simpa using eLpNorm_le_of_ae_bound (μ := P) (p := p) hg.aestronglyMeasurable (Filter.Eventually.of_forall h)

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ} {T : ℕ} {L Lm B R ν J : ℝ}

/-- p7c (3.4)–(3.5): every executed coordinate has `L^{2a}` norm at most `lipMoment R J B a k · (1+Λ)^k`,
uniformly in the widths. -/
theorem eLpNorm_outVec_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a)
    (i : Fin (N (S.outputClass k))) :
    eLpNorm (fun W => outVec S N W k i) (2 * a : ℕ) (law S N) ≤
      ENNReal.ofReal (lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k) := by
  have := law_isProbabilityMeasure S N
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk).1
  have hK := Kstar_nonneg R J
  set K := Kstar R J
  set A := operatorEvent S N K
  set f : (WIdx S N → ℝ) → ℝ := fun W => execute S N W T ⟨k, hk⟩ i
  set μ := eventMean S N K f
  have hfo : (fun W => outVec S N W k i) = f := funext fun W => outVec_apply S W hk i
  rw [hfo]
  have hAm : MeasurableSet A := measurableSet_operatorEvent S N K
  have hf : Measurable f := (continuous_execute_feedback S N (fun _ hj => P.continuous_input hj)
    (fun _ hb => P.continuous_moment hb) T le_rfl ⟨k, hk⟩ i).measurable
  have hp : (1 : ℝ≥0∞) ≤ (2 * a : ℕ) := by exact_mod_cast (show 1 ≤ 2 * a by omega)
  have hsplit : f = A.indicator (fun W => f W - μ) + A.indicator (fun _ => μ) + Aᶜ.indicator f := by
    funext W
    by_cases hW : W ∈ A <;> simp [hW]
  have h1 := eLpNorm_event_centered_le S hB hJ hJ1 (f := f) (D := lipD R B (max L (Real.sqrt R * Lm)) K k)
    (by unfold lipD; positivity) (fun W hW W' hW' => by
      simp only [f, ← outVec_apply S _ hk i]
      calc |outVec S N W k i - outVec S N W' k i| = ‖(outVec S N W k - outVec S N W' k) i‖ := rfl
        _ ≤ ‖outVec S N W k - outVec S N W' k‖ := PiLp.norm_apply_le _ i
        _ ≤ _ := outVec_sub_norm_le S P hb hB hK hW hW' hk) a ha
  have h2 : eLpNorm (A.indicator fun _ => μ) (2 * a : ℕ) (law S N) ≤
      ENNReal.ofReal (Real.sqrt R * (B * (1 + max L (Real.sqrt R * Lm)) ^ k) * (1 + K) ^ (k + 1)) := by
    have hμ := eventMean_execute_abs_le S P hb hB hK (operatorEvent_Kstar_pos S N hB hJ hJ1) ⟨k, hk⟩ i
    refine eLpNorm_le_of_forall_le _ (measurable_const.indicator hAm) fun W => ?_
    by_cases hW : W ∈ A
    · simpa [hW] using hμ
    · simpa [hW] using (abs_nonneg _).trans hμ
  have h3 := eLpNorm_complement_le (P := law S N) (measurable_opNormMax S N) measurable_const hf
    (opNormMax_nonneg S N) (fun _ => zero_le_one) (indepFun_const_right _ 1) (R := R) (ν := ν) (K := K)
    (Ecoef := B * (1 + max L (Real.sqrt R * Lm)) ^ k) (Ip := 1) (d := k + 1) (by linarith [hB.R_one_le])
    (by linarith [hB.one_le])
    ha (by omega) (by positivity) zero_le_one (by positivity) (opNormMax_tail_Kstar_zero S N hB hJ hJ1)
    (fun W => by
      rw [mul_one]
      exact (abs_execute_le S W ⟨k, hk⟩ i).trans (outVec_norm_le_opNormMax S P hb hB W hk))
    (eLpNorm_add_opNormMax_le S N hB hJ hJ1 (Nat.mul_pos k.succ_pos (by omega)) zero_le_one)
    (eLpNorm_le_of_forall_le _ measurable_const fun _ => by simp)
  rw [← compl_operatorEvent_eq S N hK] at h3
  have e1 : Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) = Real.sqrt (R * a) := by
    congr 1
    push_cast
    ring
  have e2 : Real.sqrt (2 * (((k + 1) * (2 * a) : ℕ) : ℝ)) = Real.sqrt (4 * (k + 1) * a) := by
    congr 1
    push_cast
    ring
  rw [e1, e2] at h3
  have hsum : eLpNorm f (2 * a : ℕ) (law S N) ≤
      eLpNorm (A.indicator fun W => f W - μ) (2 * a : ℕ) (law S N) +
        eLpNorm (A.indicator fun _ => μ) (2 * a : ℕ) (law S N) +
        eLpNorm (Aᶜ.indicator f) (2 * a : ℕ) (law S N) := by
    conv_lhs => rw [hsplit]
    exact (eLpNorm_add_le hp).trans (add_le_add (eLpNorm_add_le hp) le_rfl)
  refine hsum.trans ((add_le_add (add_le_add h1 h2) h3).trans_eq ?_)
  unfold lipD
  rw [← ENNReal.ofReal_add, ← ENNReal.ofReal_add]
  · congr 1
    unfold lipMoment
    rw [mul_pow]
    ring
  all_goals positivity

/-- p7c (3.4)–(3.5), empirical form: `E[(1/n) Σ_i |h_i^k|^{2a}] ≤ (lipMoment R J B a k · (1+Λ)^k)^{2a}`. -/
theorem lintegral_empMoment_le (P : FeedbackLipProgram S T L Lm)
    (hb : ∀ k < T, |S.σ k * S.φ k 0 0| ≤ B ∧ |S.ψ k 0 0| ≤ B)
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a) :
    ∫⁻ W, ENNReal.ofReal (empMoment S N W k (2 * a)) ∂law S N ≤
      ENNReal.ofReal ((lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k) ^ (2 * a)) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hb k hk).1
  have hK := Kstar_nonneg R J
  have hM0 : 0 ≤ lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k := by
    unfold lipMoment
    positivity
  set n := N (S.outputClass k)
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hB.pos (S.outputClass k)
  have hn : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn0.ne'
  have hm : ∀ i : Fin n, Measurable fun W => outVec S N W k i := fun i => by
    simpa only [← outVec_apply S _ hk i] using
      (continuous_execute_feedback S N (fun _ hj => P.continuous_input hj)
    (fun _ hb => P.continuous_moment hb) T le_rfl ⟨k, hk⟩ i).measurable
  have hpt : ∀ W, ENNReal.ofReal (empMoment S N W k (2 * a)) =
      (∑ i, ‖outVec S N W k i‖ₑ ^ (2 * a)) * (n : ℝ≥0∞)⁻¹ := fun W => by
    rw [empMoment, div_eq_mul_inv, ENNReal.ofReal_mul (sum_nonneg fun i _ => by positivity),
      ENNReal.ofReal_sum_of_nonneg (fun i _ => by positivity), ENNReal.ofReal_inv_of_pos hn0,
      ENNReal.ofReal_natCast]
    simp_rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_pow (abs_nonneg _)]
  simp_rw [hpt]
  rw [lintegral_mul_const' _ _ (ENNReal.inv_ne_top.2 hn),
    lintegral_finsetSum _ fun i _ => (hm i).enorm.pow_const _]
  calc (∑ i, ∫⁻ W, ‖outVec S N W k i‖ₑ ^ (2 * a) ∂law S N) * (n : ℝ≥0∞)⁻¹
      ≤ (∑ _i : Fin n, ENNReal.ofReal (lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k) ^ (2 * a)) *
          (n : ℝ≥0∞)⁻¹ := by
        gcongr with i _
        exact lintegral_enorm_pow_le (hm i) (by omega) (eLpNorm_outVec_le S P hb hB hJ hJ1 hk ha i)
    _ = ENNReal.ofReal ((lipMoment R J B a k * (1 + max L (Real.sqrt R * Lm)) ^ k) ^ (2 * a)) := by
        rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm, ← mul_assoc,
          ENNReal.inv_mul_cancel hn (ENNReal.natCast_ne_top n), one_mul, ENNReal.ofReal_pow hM0]

#print axioms eLpNorm_outVec_le
#print axioms lintegral_empMoment_le

end TensorEngine.VardimReal
