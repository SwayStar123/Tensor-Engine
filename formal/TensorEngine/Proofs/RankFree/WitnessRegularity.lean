import TensorEngine.Proofs.RankFree.SpikeReplay
import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.PLClamp

open MeasureTheory Filter Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

lemma abs_eg_le_norm {k : ℕ} (a : Row k) (i : ℕ) : |eg a i| ≤ ‖a‖ := by
  by_cases hi : i < k
  · simpa only [eg, dite_eq_left hi, ← Real.norm_eq_abs] using norm_le_pi_norm a ⟨i, hi⟩
  · simp only [eg, dite_eq_right hi, abs_zero, norm_nonneg]

lemma abs_eg_sub_le_norm {k : ℕ} (a b : Row k) (i : ℕ) : |eg a i - eg b i| ≤ ‖a - b‖ := by
  by_cases hi : i < k
  · simpa only [eg, dite_eq_left hi, ← Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (a - b) ⟨i, hi⟩
  · simp only [eg, dite_eq_right hi, sub_self, abs_zero, norm_nonneg]

lemma localPL_const {k l p : ℕ} (c : ℝ) (θ₀ : Row l) :
    LocalPL p (fun _ : Row k × Row l => c) θ₀ :=
  ⟨measurable_const, 1, zero_lt_one, 0, le_rfl, fun _ _ _ _ _ _ => by simp⟩

lemma localPL_add_eg {k l p : ℕ} (c : ℝ) (j : ℕ) (θ₀ : Row l) (scalar : Bool) :
    LocalPL p (fun w : Row k × Row l => c + if scalar then eg w.2 j else eg w.1 j) θ₀ := by
  have hm : Measurable (fun w : Row k × Row l => if scalar then eg w.2 j else eg w.1 j) := by
    cases scalar
    · exact (Measurable.measurable_eg _ _).comp measurable_fst
    · exact (Measurable.measurable_eg _ _).comp measurable_snd
  refine ⟨measurable_const.add hm, 1, zero_lt_one, 1, zero_le_one, fun u v a b _ _ => ?_⟩
  rw [add_sub_add_left_eq_sub, one_mul]
  have hh : 1 ≤ 1 + ‖u‖ ^ p + ‖v‖ ^ p := by
    linarith only [pow_nonneg (norm_nonneg u) p, pow_nonneg (norm_nonneg v) p]
  apply le_trans _ (le_mul_of_one_le_right (by positivity) hh)
  cases scalar
  · exact (abs_eg_sub_le_norm u v j).trans (le_add_of_nonneg_right (norm_nonneg _))
  · exact (abs_eg_sub_le_norm a b j).trans (le_add_of_nonneg_left (norm_nonneg _))

lemma localPL_mul_eg {k l : ℕ} (c : ℝ) (j s : ℕ) (θ₀ : Row l) :
    LocalPL 1 (fun w : Row k × Row l => c + eg w.2 s * eg w.1 j) θ₀ := by
  let D := |eg θ₀ s| + 1
  have hD : 1 ≤ D := le_add_of_nonneg_left (abs_nonneg _)
  refine ⟨measurable_const.add
    (((Measurable.measurable_eg _ _).comp measurable_snd).mul ((Measurable.measurable_eg _ _).comp measurable_fst)),
    1, zero_lt_one, D, zero_le_one.trans hD, fun u v a b ha _ => ?_⟩
  have h0 : |eg a s| ≤ D := by
    have h₁ := (abs_eg_sub_le_norm a θ₀ s).trans ha
    have h₂ := abs_add_le (eg a s - eg θ₀ s) (eg θ₀ s)
    rw [sub_add_cancel] at h₂
    dsimp [D]
    linarith only [h₁, h₂]
  rw [add_sub_add_left_eq_sub, pow_one, pow_one, show eg a s * eg u j - eg b s * eg v j =
    eg a s * (eg u j - eg v j) + (eg a s - eg b s) * eg v j by ring]
  calc
    _ ≤ |eg a s| * |eg u j - eg v j| + |eg a s - eg b s| * |eg v j| := by
      simpa only [abs_mul] using abs_add_le (eg a s * (eg u j - eg v j)) ((eg a s - eg b s) * eg v j)
    _ ≤ D * ‖u - v‖ + ‖a - b‖ * ‖v‖ :=
      add_le_add (mul_le_mul h0 (abs_eg_sub_le_norm u v j) (abs_nonneg _) (zero_le_one.trans hD))
        (mul_le_mul (abs_eg_sub_le_norm a b s) (abs_eg_le_norm v j) (abs_nonneg _) (norm_nonneg _))
    _ ≤ D * (‖u - v‖ + ‖a - b‖) * (1 + ‖u‖ + ‖v‖) := by
      have hb : 0 ≤ D * (‖u - v‖ + ‖a - b‖) := by positivity
      have h₁ : 0 ≤ (D - 1) * (‖a - b‖ * ‖v‖) := mul_nonneg (sub_nonneg.mpr hD) (by positivity)
      have h₂ : 0 ≤ D * ‖u - v‖ * ‖v‖ := by positivity
      have h₃ : 0 ≤ D * ‖a - b‖ := by positivity
      have h₄ : 0 ≤ D * (‖u - v‖ + ‖a - b‖) * ‖u‖ := mul_nonneg hb (norm_nonneg _)
      nlinarith only [h₁, h₂, h₃, h₄]

lemma localPL_sq_eg {k l : ℕ} (j : ℕ) (θ₀ : Row l) :
    LocalPL 1 (fun w : Row k × Row l => (eg w.1 j) ^ 2) θ₀ := by
  refine ⟨((Measurable.measurable_eg _ _).comp measurable_fst).pow_const 2,
    1, zero_lt_one, 1, zero_le_one, fun u v a b _ _ => ?_⟩
  rw [show eg u j ^ 2 - eg v j ^ 2 = (eg u j - eg v j) * (eg u j + eg v j) by ring,
    abs_mul, one_mul, pow_one, pow_one]
  refine mul_le_mul ((abs_eg_sub_le_norm u v j).trans (le_add_of_nonneg_right (norm_nonneg _)))
    ((abs_add_le _ _).trans ?_) (abs_nonneg _) (by positivity)
  linarith only [abs_eg_le_norm u j, abs_eg_le_norm v j]

lemma HCont.mono_degree {k l p q : ℕ} {f : Kernel k l} {μ : Measure (Row k)} {θ : Row l}
    (h : HCont p f μ θ) (hpq : p ≤ q) : HCont q f μ θ := by
  obtain ⟨hm, ⟨ρ, hρ, A, hA, hg⟩, ⟨δ, hδ, B, hB, D, hD, ht, he⟩⟩ := h
  have hb (u : Row k) : (1 + ‖u‖) ^ p ≤ (1 + ‖u‖) ^ q :=
    pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg _)) hpq
  exact ⟨hm, ⟨ρ, hρ, A, hA, fun u a ha => (hg u a ha).trans (mul_le_mul_of_nonneg_left (hb u) hA)⟩,
    δ, hδ, B, hB, D, (fun r hr => ⟨(hD r hr).1, fun u =>
      ⟨((hD r hr).2 u).1, ((hD r hr).2 u).2.trans (mul_le_mul_of_nonneg_left (hb u) hB)⟩⟩), ht, he⟩

/-- A uniform vanishing modulus times a polynomial envelope verifies joint oscillation. -/
lemma oscillation_of_modulus {k l p : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (w : ℝ → ℝ) (hw : ∀ r ∈ Set.Ioc 0 1, 0 ≤ w r ∧ w r ≤ 2)
    (ht : ContinuousAt w 0) (h0 : w 0 = 0)
    (h : ∀ u r, r ∈ Set.Ioc 0 1 → ∀ v a, ‖v - u‖ ≤ r → ‖a - θ‖ ≤ r →
      |f (v, a) - f (u, θ)| ≤ w r * (1 + ‖u‖) ^ p) :
    Oscillation p f ν θ := by
  let D (r : ℝ) (u : Row k) := w r * (1 + ‖u‖) ^ p
  refine ⟨1, zero_lt_one, 2, by norm_num, D, ?_, ?_, Filter.Eventually.of_forall h⟩
  · intro r hr
    refine ⟨?_, fun u => ⟨mul_nonneg (hw r hr).1 (by positivity), ?_⟩⟩
    · dsimp [D]
      fun_prop
    · exact mul_le_mul_of_nonneg_right (hw r hr).2 (by positivity)
  · have he (r : ℝ) : ∫ u, D r u ∂ν = w r * ∫ u, (1 + ‖u‖) ^ p ∂ν := integral_const_mul _ _
    simp only [he]
    let C := ∫ u, (1 + ‖u‖) ^ p ∂ν
    have ht' : Tendsto (fun r : ℝ => w r * C) (𝓝 (0 : ℝ)) (𝓝 (w 0 * C)) :=
      ht.tendsto.mul tendsto_const_nhds
    simpa only [C, h0, zero_mul] using ht'.mono_left nhdsWithin_le_nhds

/-- A constant unit first input gives a flat direction at every width. -/
lemma dirFlat_zero_of_ones {M K L : ℕ} (P : Program M K L)
    (h : ∀ n (W : Draw M n), GenX.xin P.input (P.rows K n W) 0 = fun _ => 1) : P.dirFlat 0 := by
  intro r hr
  refine ⟨1, Rate.FastRate.mono (fun n hn => ?_) Rate.rateClosed_fastRate.zero⟩
  have he : {W : Draw M n | 1 < StableDeg.mom (2 * r) (gsDir (cls P.mat P.tr)
      (GenX.xin P.input (P.rows K n W)) 0)} = ∅ := by
    apply Set.eq_empty_iff_forall_notMem.mpr
    intro W hW
    let x := GenX.xin P.input (P.rows K n W)
    have hx : x 0 = fun _ => 1 := h n W
    have hd := (replay_dir_zero (cls P.mat P.tr) x (by omega : n ≠ 0) hx).2
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (show n ≠ 0 by omega)
    change 1 < StableDeg.mom (2 * r) (gsDir (cls P.mat P.tr) x 0) at hW
    rw [hd] at hW
    simp [StableDeg.mom, nsmul_eq_mul, hn'] at hW
  change matsLaw M n {W : Draw M n | 1 < StableDeg.mom (2 * r) (gsDir (cls P.mat P.tr)
    (GenX.xin P.input (P.rows K n W)) 0)} ≤ 0
  rw [he, measure_empty]

end TensorEngine.Programs.RankFree
