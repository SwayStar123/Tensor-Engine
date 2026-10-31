/- The last hidden activation's change from the readout's coherence: `|coh| ≤ rms(Z_out) rms(Δφ_{k-1})` (Cauchy-
   Schwarz), so Coherence k gives `rms Δφ_{k-1} ≳ 1`; at k = 2 this is `ChangeLower 2`. -/
import TensorEngine.Soundness.Blocks

open MeasureTheory Filter

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight)

variable {k d : ℕ}

/-- The readout's coherence is bounded by the product of the RMS of its draw and of the last activation's change. -/
lemma coh_le {n : ℕ} (S : Setup k d) (p : Coord k → ℝ) (z : Par k d n → ℝ) :
    |S.coh p z| ≤ (rms fun j => z (.inr (.inr j))) *
      rms fun i => S.φ (S.hStep p z (k - 1) i) - S.φ (S.hInit p z (k - 1) i) := by
  set a : Fin n → ℝ := fun j => z (.inr (.inr j))
  set b : Fin n → ℝ := fun i => S.φ (S.hStep p z (k - 1) i) - S.φ (S.hInit p z (k - 1) i)
  have hcoh : S.coh p z = (∑ j, a j * b j) / n := rfl
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [hcoh, rms]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hcs : |∑ j, a j * b j| ≤ Real.sqrt (∑ j, a j ^ 2) * Real.sqrt (∑ j, b j ^ 2) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    have := Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun j => |a j|) fun j => |b j|
    simpa [abs_mul, sq_abs] using this
  have hrms : (rms a) * rms b = Real.sqrt (∑ j, a j ^ 2) * Real.sqrt (∑ j, b j ^ 2) / n := by
    have h2 : Real.sqrt n ^ 2 = n := Real.sq_sqrt hn'.le
    simp only [rms]
    rw [Real.sqrt_div (by positivity), Real.sqrt_div (by positivity)]
    field_simp
    rw [h2]
    ring
  rw [hcoh, abs_div, abs_of_pos hn', hrms]
  exact div_le_div_of_nonneg_right hcs hn'.le

/-- `Coherence k` bounds the last hidden activation's change below. -/
lemma changeLast_of_coherence (k : ℕ) (hC : Coherence k) : ∀ d (S : Setup k d), Hyp S →
    AboveP (law k d) (fun _ z => rms fun i => S.φ (S.hStep (xstar k) z (k - 1) i) -
      S.φ (S.hInit (xstar k) z (k - 1) i)) fun _ _ => 1 := by
  intro d S hS δ hδ
  have hδ2 : 0 < δ / 2 := ENNReal.half_pos hδ.ne'
  obtain ⟨b, hb, hB⟩ := hC d S hS (δ / 2) hδ2
  obtain ⟨B, hB'⟩ := tight_of_cvP (cvP_rms_out (k := k) (d := d)) (δ / 2) hδ2
  refine ⟨b / (|B| + 1), by positivity, ?_⟩
  filter_upwards [hB, hB'] with n h1 h2
  refine (measure_mono (t := {z | |S.coh (xstar k) z| < b * 1} ∪
    {z | B < rms fun j => z (.inr (.inr j))}) fun z hz => ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  by_contra hc
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, mul_one] at hc hz
  have hA0 : 0 ≤ rms fun j => z (.inr (.inr j)) := Real.sqrt_nonneg _
  have hD0 : 0 ≤ rms fun i => S.φ (S.hStep (xstar k) z (k - 1) i) - S.φ (S.hInit (xstar k) z (k - 1) i) :=
    Real.sqrt_nonneg _
  have h3 := hc.1.trans (coh_le S (xstar k) z)
  have h4 := mul_le_mul_of_nonneg_right hc.2 hD0
  have h5 : (|B| + 1) * (b / (|B| + 1)) = b := by field_simp
  nlinarith [le_abs_self B]

/-- `ChangeLower` at depth 2: the only hidden activation after the first is the last. -/
lemma changeLower_two (hC : Coherence 2) : ChangeLower 2 := by
  intro d S hS m hm
  have hm1 : m.val = 1 := by omega
  have := changeLast_of_coherence 2 hC d S hS
  simpa [hm1] using this

end TensorEngine.Soundness
