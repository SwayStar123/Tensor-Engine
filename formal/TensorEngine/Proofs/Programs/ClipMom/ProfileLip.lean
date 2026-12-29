/- Coordinate moment estimates for bounded Lipschitz runs under the rectangular Gaussian law. -/
import TensorEngine.Proofs.Programs.ClipMom.Profile
import TensorEngine.Proofs.VardimPL.LipMoments

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

/-- The centered, conditional-mean and complement contributions at operator cutoff H. -/
def lipMAt (H ℓ β : ℝ) (k a : ℕ) : ℝ :=
  (a + Real.sqrt 2) * (β * (1 + H * ℓ) ^ k) + H * β +
    Real.sqrt a * β * (1 + H + 2 * Real.sqrt (2 * (1 * (2 * a) : ℕ)))

/-- Scaling both input bounds costs at most one factor of s per instruction. -/
theorem lipMAt_mul_le {H ℓ β s : ℝ} (hH : 0 ≤ H) (hℓ : 0 ≤ ℓ) (hβ : 0 ≤ β)
    (hs : 1 ≤ s) (k a : ℕ) :
    lipMAt H (ℓ * s) (β * s) k a ≤ lipMAt H ℓ β k a * s ^ (k + 1) := by
  have hs₀ : 0 ≤ s := zero_le_one.trans hs
  have hbase : 1 + H * (ℓ * s) ≤ (1 + H * ℓ) * s := by
    calc 1 + H * (ℓ * s) ≤ s + H * (ℓ * s) := add_le_add hs le_rfl
      _ = _ := by ring
  have hp := pow_le_pow_left₀ (by positivity) hbase k
  rw [mul_pow] at hp
  have h₁ : β * s * (1 + H * (ℓ * s)) ^ k ≤ β * (1 + H * ℓ) ^ k * s ^ (k + 1) := by
    calc β * s * (1 + H * (ℓ * s)) ^ k ≤ β * s * ((1 + H * ℓ) ^ k * s ^ k) :=
          mul_le_mul_of_nonneg_left hp (mul_nonneg hβ hs₀)
      _ = _ := by
        rw [pow_succ]
        ring
  have hs' : s ≤ s ^ (k + 1) := by
    simpa only [pow_one] using pow_le_pow_right₀ hs (show 1 ≤ k + 1 by omega)
  have h₂ := mul_le_mul_of_nonneg_left hs' hβ
  let U := 1 + H + 2 * Real.sqrt (2 * (1 * (2 * a) : ℕ))
  have hU : 0 ≤ U := by
    dsimp [U]
    positivity
  have hc := mul_le_mul_of_nonneg_left h₁ (by positivity : (0 : ℝ) ≤ a + Real.sqrt 2)
  have hm := mul_le_mul_of_nonneg_left h₂ hH
  have ht := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h₂ (Real.sqrt_nonneg a)) hU
  unfold lipMAt
  refine (add_le_add (add_le_add hc hm) ht).trans_eq ?_
  dsimp only [U]
  ring

/-- Clipped coordinate norm at a balanced profile, with the amplitude and history sensitivity kept separate. -/
theorem ProfileRun.BoundedLip.clipped_coordinate_norm_le {C : Type} {S : Spec C} {N : C → ℕ}
    {F : ProfileRun S N} {T J k a : ℕ} {ℓ β R ν : ℝ} (h : F.BoundedLip T ℓ β)
    (hB : Balanced N R ν) (hJ : S.M ≤ J) (hk : k < T) (ha : 1 ≤ a) (i : Fin (N (S.outputClass k))) :
    eLpNorm (fun W => F.col W k i) (2 * a : ℕ) (law S N) ≤
      ENNReal.ofReal (lipMAt (Kstar R (J + 1)) ℓ (Real.sqrt R * β) k a) := by
  have hJ' : (S.M : ℝ) ≤ (J : ℝ) + 1 := by
    exact (show (S.M : ℝ) ≤ (J : ℝ) by exact_mod_cast hJ).trans (by linarith)
  have hJ₁ : (1 : ℝ) ≤ J + 1 := by linarith [Nat.cast_nonneg (α := ℝ) J]
  let H := Kstar R (J + 1)
  let E := operatorEvent S N H
  let f := fun W => F.col W k i
  let μ := eventMean S N H f
  have hH : 0 ≤ H := Kstar_nonneg _ _
  have hℓ := h.nonneg
  have hβ := h.β_nonneg
  have hR := zero_le_one.trans hB.R_one_le
  have hν := zero_le_one.trans hB.one_le
  have hE : MeasurableSet E := measurableSet_operatorEvent S N H
  have hf : Measurable f := h.meas k hk i
  have hp : (1 : ℝ≥0∞) ≤ (2 * a : ℕ) := by exact_mod_cast (show 1 ≤ 2 * a by omega)
  have hsplit : f = E.indicator (fun W => f W - μ) + E.indicator (fun _ => μ) + Eᶜ.indicator f := by
    funext W
    by_cases hW : W ∈ E <;> simp [hW]
  have h₁ := eLpNorm_event_centered_le S hB hJ' hJ₁ (f := f)
    (D := Real.sqrt R * β * (1 + H * ℓ) ^ k) (by positivity) (fun W hW W' _ => by
      refine (abs_le_vn (F.col W k - F.col W' k) i).trans ?_
      refine (h.col_seed_lipschitz hB hk hH ((mem_operatorEvent_iff S N hH).1 hW)).trans_eq ?_
      ring) a ha
  have hμ := h.eventMean_col hB hk hH i
  have h₂ : eLpNorm (E.indicator fun _ => μ) (2 * a : ℕ) (law S N) ≤
      ENNReal.ofReal (Real.sqrt R * H * β) := by
    refine eLpNorm_le_of_forall_le _ (measurable_const.indicator hE) fun W => ?_
    by_cases hW : W ∈ E
    · simpa [hW] using hμ
    · simpa [hW] using (show 0 ≤ Real.sqrt R * H * β by positivity)
  have h₃ := eLpNorm_complement_le (P := law S N) (measurable_opNormMax S N) measurable_const hf
    (opNormMax_nonneg S N) (fun _ => zero_le_one) (indepFun_const_right _ 1) (R := R) (ν := ν) (K := H)
    (Ecoef := β) (Ip := 1) (d := 1) hR hν ha le_rfl hβ zero_le_one (by positivity)
    (opNormMax_tail_Kstar_zero S N hB hJ' hJ₁)
    (fun W => by
      rw [mul_one, pow_one]
      refine (abs_le_vn _ i).trans ((h.col_energy hB hk W).trans ?_)
      calc opNormMax S N W * (β * Real.sqrt (R * ν)) = Real.sqrt (R * ν) * β * opNormMax S N W := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith : opNormMax S N W ≤ 1 + opNormMax S N W)
          (mul_nonneg (Real.sqrt_nonneg _) hβ))
    (eLpNorm_add_opNormMax_le S N hB hJ' hJ₁ (a := 1 * (2 * a)) (by omega) zero_le_one)
    (eLpNorm_le_of_forall_le _ measurable_const fun _ => by simp)
  rw [← compl_operatorEvent_eq S N hH] at h₃
  have e : Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) = Real.sqrt R * Real.sqrt a := by
    rw [← Real.sqrt_mul hR]
    congr 1
    push_cast
    ring
  rw [e] at h₃
  have hsum : eLpNorm f (2 * a : ℕ) (law S N) ≤
      eLpNorm (E.indicator fun W => f W - μ) (2 * a : ℕ) (law S N) +
        eLpNorm (E.indicator fun _ => μ) (2 * a : ℕ) (law S N) +
        eLpNorm (Eᶜ.indicator f) (2 * a : ℕ) (law S N) := by
    conv_lhs => rw [hsplit]
    exact (eLpNorm_add_le hp).trans (add_le_add (eLpNorm_add_le hp) le_rfl)
  refine hsum.trans ((add_le_add (add_le_add h₁ h₂) h₃).trans_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  unfold lipMAt
  dsimp only [H]
  ring

end TensorEngine.Programs.ClipMom
