import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.PathRegularity
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.VelocityDual
import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Frame

open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

lemma sqrt_card_entries (M n : ℕ) : Real.sqrt (Fintype.card (Idx M n)) = Real.sqrt M * n := by
  rw [show Fintype.card (Idx M n) = M*(n*n) by simp [Idx], Nat.cast_mul, Nat.cast_mul,
    Real.sqrt_mul (Nat.cast_nonneg M), ← pow_two, Real.sqrt_sq_eq_abs, abs_of_nonneg (Nat.cast_nonneg n)]

lemma raw_velocity_lp (P : PrimitiveProgram M V d) (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) {p ε : ℝ} (hp : 2 ≤ p) (hε : 0 < ε) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ n in atTop, ∀ θ : ℝ,
      eLpNorm (fun z : MixDraw M V n =>
        deriv (fun t => euclideanRows (matMulOutputs P K c (mixDraw t z))) θ)
          (ENNReal.ofReal p) (mixLaw E V n) ≤ ENNReal.ofReal (C * (n : ℝ)^(1+ε)) := by
  have hp₂ : 1 ≤ 2*p := by linarith
  obtain ⟨C_T, hT₀, hT⟩ := entry_lp E hp₂
  obtain ⟨C_G, hG₀, hG⟩ := entry_lp (gaussianEntries M) hp₂
  obtain ⟨B, D, hB, hframe⟩ := transcript_fibre_frame P hs c
  obtain ⟨C_f, hF⟩ := uniform_frameSize P hs c E D hp₂ hε
  let C := B * max C_f 0 * (Real.sqrt M * (C_T+C_G))
  have hC : 0 ≤ C := by
    unfold C
    exact mul_nonneg (mul_nonneg hB (le_max_right _ _))
      (mul_nonneg (Real.sqrt_nonneg _) (add_nonneg hT₀ hG₀))
  refine ⟨C, hC, ?_⟩
  filter_upwards [hF, eventually_ge_atTop (1 : ℕ)] with n hn hn₁ θ
  have hn₀ : (0 : ℝ) < n := by exact_mod_cast zero_lt_one.trans_le hn₁
  obtain ⟨A, hAm, hAf⟩ := hframe n (zero_lt_one.trans_le hn₁)
  let μ := mixLaw E V n
  let Y := mixDraw (M := M) (V := V) (n := n) θ
  let g := fun z => (frameSize P K c (Y z))^D
  let w := fun (e : Idx M n) (z : MixDraw M V n) => Real.cos θ * z.1.2 e - Real.sin θ * z.2 e
  let col := fun (e : Idx M n) z => A (Y z) 0 e
  have hY : Measurable Y := (mixDraw_law E (fun _ => θ) V n).measurable
  have hg : Measurable g := (((measurable_Lambda P K c n).add measurable_fst.norm).comp hY).pow_const D
  have hTm (e : Idx M n) : MeasurePreserving (fun z : MixDraw M V n => z.1.2 e) μ (E.law n e) :=
    (measurePreserving_eval (E.law n) e).comp (measurePreserving_snd.comp measurePreserving_fst)
  have hGm (e : Idx M n) : MeasurePreserving (fun z : MixDraw M V n => z.2 e) μ
      ((gaussianEntries M).law n e) :=
    (measurePreserving_eval (fun _ : Idx M n => gaussianReal 0 1) e).comp measurePreserving_snd
  have hwm (e : Idx M n) : Measurable (w e) :=
    (((hTm e).measurable).const_mul _).sub (((hGm e).measurable).const_mul _)
  have hw (e : Idx M n) : eLpNorm (w e) (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal (C_T+C_G) := by
    rw [show w e = Real.cos θ • (fun z : MixDraw M V n => z.1.2 e) +
        (-Real.sin θ) • (fun z : MixDraw M V n => z.2 e) by
      funext z
      simp only [w, Pi.add_apply, Pi.smul_apply, smul_eq_mul, neg_mul, sub_eq_add_neg]]
    refine (eLpNorm_add_le (ENNReal.one_le_ofReal.2 hp₂)).trans ?_
    rw [eLpNorm_const_smul, eLpNorm_const_smul, Real.enorm_eq_ofReal_abs, Real.enorm_eq_ofReal_abs, abs_neg]
    change ENNReal.ofReal |Real.cos θ| * eLpNorm (id ∘ (fun z : MixDraw M V n => z.1.2 e)) _ μ +
      ENNReal.ofReal |Real.sin θ| * eLpNorm (id ∘ (fun z : MixDraw M V n => z.2 e)) _ μ ≤ _
    rw [eLpNorm_comp_measurePreserving aestronglyMeasurable_id (hTm e),
      eLpNorm_comp_measurePreserving aestronglyMeasurable_id (hGm e), ENNReal.ofReal_add hT₀ hG₀]
    have hc : ENNReal.ofReal |Real.cos θ| ≤ 1 := by simpa using ENNReal.ofReal_le_ofReal (Real.abs_cos_le_one θ)
    have ha : ENNReal.ofReal |Real.sin θ| ≤ 1 := by simpa using ENNReal.ofReal_le_ofReal (Real.abs_sin_le_one θ)
    simpa only [one_mul] using add_le_add (mul_le_mul' hc (hT n e)) (mul_le_mul' ha (hG n e))
  have hf : eLpNorm g (ENNReal.ofReal (2*p)) μ ≤ ENNReal.ofReal (max C_f 0 * (n : ℝ)^ε) :=
    (hn θ).trans (ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity)))
  have he (z : MixDraw M V n) (e : Idx M n) :
      transcriptTangent P K c (Y z) e = col e z := by
    have hh := (hAf (Y z)).1 0 e
    rw [show shiftedDraw P K c (Y z) e 0 = Y z by simp [shiftedDraw]] at hh
    rw [Finset.sum_eq_single (0 : Fin (K+1))] at hh
    · simpa only [Fin.val_zero, pow_zero, one_smul] using hh
    · intro j _ hj
      simp [zero_pow (fun h => hj (Fin.ext h))]
    · simp
  have hsynth (z : MixDraw M V n) : ‖∑ i, w i z • col i z‖ ≤
      B * (g z * Real.sqrt (∑ i, (w i z)^2)) := by
    have h := ((hAf (Y z)).2 0).1 (fun i => w i z)
    simp only [Fin.val_zero, Nat.cast_zero, neg_zero, zero_div, Real.rpow_zero, mul_one,
      dotProduct, pow_two] at h ⊢
    simpa only [g, col, mul_assoc] using h
  rw [show (fun z : MixDraw M V n =>
      deriv (fun t => euclideanRows (matMulOutputs P K c (mixDraw t z))) θ) =
      (fun z => ∑ e, w e z • col e z) by
    funext z
    rw [stoppedProgramVelocity_coordinate_sum P hs c θ z]
    exact Finset.sum_congr rfl fun e _ => by rw [he]]
  refine (eLpNorm_frame_synthesis_le μ (by linarith : 1 ≤ p) hwm (fun i => (hAm 0 i).comp hY) hg hB
    (by positivity) (add_nonneg hT₀ hG₀) hsynth hf hw).trans_eq ?_
  rw [sqrt_card_entries]
  congr 1
  unfold C
  rw [Real.rpow_add hn₀, Real.rpow_one]
  ring

lemma eLpNorm_indicator_half_order {Ω H : Type*} [MeasurableSpace Ω]
    [NormedAddCommGroup H] [NormedSpace ℝ H] {μ : Measure Ω}
    {p : ℝ} (hp : 0 < p) {v : Ω → H} (hv : AEStronglyMeasurable v μ)
    {S : Set Ω} (hS : MeasurableSet S) :
    eLpNorm (S.indicator v) (ENNReal.ofReal p) μ ≤
      eLpNorm v (ENNReal.ofReal (2*p)) μ * μ S^(1/(2*p)) := by
  let q := ENNReal.ofReal p
  let r := ENNReal.ofReal (2*p)
  let f : Ω → ℝ := S.indicator (fun _ => 1)
  have hr : 0 < 2*p := by positivity
  have hrq : r = 2*q := by
    unfold r q
    rw [ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_ofNat]
  haveI : ENNReal.HolderTriple r r q := ⟨by
    rw [hrq, ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top),
      ← add_mul, ENNReal.inv_two_add_inv_two, one_mul]⟩
  have hf : AEStronglyMeasurable f μ :=
    (show AEStronglyMeasurable (fun _ : Ω => (1 : ℝ)) μ from aestronglyMeasurable_const).indicator hS
  have hfv : S.indicator v = f • v := by
    funext x
    by_cases hx : x ∈ S <;> simp [f, Set.indicator, hx]
  rw [hfv]
  refine (eLpNorm_smul_le_mul_eLpNorm (p := r) (q := r) (r := q) hf hv).trans_eq ?_
  have hf_eq : eLpNorm f r μ = μ S^(1/(2*p)) := by
    rw [eLpNorm_eq_lintegral_rpow_enorm_toReal (ENNReal.ofReal_pos.2 hr).ne' ENNReal.ofReal_ne_top hf,
      ENNReal.toReal_ofReal hr.le]
    have hm (z : Ω) : ‖f z‖ₑ^(2*p) = S.indicator (fun _ => 1) z := by
      by_cases hz : z ∈ S <;> simp [f, hz, ENNReal.zero_rpow_of_pos hr]
    simp_rw [hm]
    rw [lintegral_indicator hS, lintegral_const, Measure.restrict_apply MeasurableSet.univ,
      Set.univ_inter, one_mul]
  rw [hf_eq, mul_comm]

end TensorEngine.Programs.OuterNG.Transcript
