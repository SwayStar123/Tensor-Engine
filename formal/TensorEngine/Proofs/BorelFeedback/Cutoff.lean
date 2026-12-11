-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments)

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- Explicit cutoff envelope of Lemma 1.3. -/
def cutoff {d e : ℕ} (A : Row d →L[ℝ] Row e) (C : ℝ) (p : ℕ) (D : ℝ → Row d → ℝ)
    (δ : ℝ) (u : Row d) : ℝ :=
  D (Real.sqrt δ) u +
    if (Real.sqrt δ)⁻¹ < ‖u‖ then 2 * C * (2 + ‖A‖) ^ p * (1 + ‖u‖) ^ p else 0

/-- The moving tail cutoff contributes a uniformly dominated term of vanishing mean. -/
lemma cutoff_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) := by
  sorry

/-- On the small-row set apply oscillation; on its complement use the joint growth bound. -/
lemma cutoff_pointwise {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) :
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u := by
  intro δ hδ hδm u huN B hB t ht
  have hs : 0 < Real.sqrt δ := Real.sqrt_pos.mpr hδ
  have hs₀ : Real.sqrt δ ≤ r₀ := by
    simpa only [Real.sqrt_sq h.envelope.positive.le] using
      Real.sqrt_le_sqrt (hδm.trans (min_le_left _ _))
  have hδ₁ := hδm.trans (min_le_right (r₀ ^ 2) 1)
  have hs₁ : Real.sqrt δ ≤ 1 := by simpa using Real.sqrt_le_sqrt hδ₁
  have hδs : δ ≤ Real.sqrt δ := by
    calc
      δ = Real.sqrt δ * Real.sqrt δ := (Real.mul_self_sqrt hδ.le).symm
      _ ≤ Real.sqrt δ := mul_le_of_le_one_right hs.le hs₁
  have htr : ‖t - θ‖ ≤ r₀ := ht.trans (hδs.trans hs₀)
  by_cases htail : (Real.sqrt δ)⁻¹ < ‖u‖
  · have hC : 0 ≤ C := by
      have hh := h.growth 0 0 θ (by simpa using h.envelope.positive.le)
      simp only [norm_zero, add_zero, one_pow, mul_one] at hh
      exact (abs_nonneg _).trans hh
    have hBn : ‖B‖ ≤ ‖A‖ + 1 := by
      calc
        ‖B‖ = ‖(B - A) + A‖ := by rw [sub_add_cancel]
        _ ≤ ‖B - A‖ + ‖A‖ := norm_add_le _ _
        _ ≤ ‖A‖ + 1 := by linarith [hB.trans hδ₁]
    have hBu : ‖B u‖ ≤ (‖A‖ + 1) * ‖u‖ :=
      (B.le_opNorm u).trans (mul_le_mul_of_nonneg_right hBn (norm_nonneg _))
    have hAu : ‖A u‖ ≤ (‖A‖ + 1) * ‖u‖ :=
      (A.le_opNorm u).trans (mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _))
    let R := (2 + ‖A‖) * (1 + ‖u‖)
    have hg (v : Row e) (hv : ‖v‖ ≤ (‖A‖ + 1) * ‖u‖) :
        (1 + ‖u‖ + ‖v‖) ^ p ≤ R ^ p := by
      apply pow_le_pow_left₀ (by positivity)
      dsimp [R]
      nlinarith [norm_nonneg A]
    have h1 := (h.growth u (B u) t htr).trans (mul_le_mul_of_nonneg_left (hg _ hBu) hC)
    have h2 := (h.growth u (A u) θ (by simpa using h.envelope.positive.le)).trans
      (mul_le_mul_of_nonneg_left (hg _ hAu) hC)
    obtain ⟨C', p', hb⟩ := h.envelope.bound
    have hD : 0 ≤ D (Real.sqrt δ) u := ((hb _ hs hs₀).2 u).1
    simp only [cutoff, htail, ite_true]
    calc
      |F ((u,B u),t) - F ((u,A u),θ)| ≤ |F ((u,B u),t)| + |F ((u,A u),θ)| := abs_sub _ _
      _ ≤ C * R^p + C * R^p := add_le_add h1 h2
      _ = 2 * C * (2 + ‖A‖)^p * (1 + ‖u‖)^p := by
        dsimp [R]
        rw [mul_pow]
        ring
      _ ≤ _ := le_add_of_nonneg_left hD
  · have hin : ‖u‖ ≤ (Real.sqrt δ)⁻¹ := le_of_not_gt htail
    have hdiff : ‖B u - A u‖ ≤ Real.sqrt δ := by
      calc
        ‖B u - A u‖ = ‖(B - A) u‖ := rfl
        _ ≤ ‖B - A‖ * ‖u‖ := (B - A).le_opNorm u
        _ ≤ δ * (Real.sqrt δ)⁻¹ :=
          mul_le_mul hB hin (norm_nonneg _) hδ.le
        _ = (Real.sqrt δ * Real.sqrt δ) * (Real.sqrt δ)⁻¹ :=
          congrArg (fun x : ℝ => x * (Real.sqrt δ)⁻¹) (Real.mul_self_sqrt hδ.le).symm
        _ = Real.sqrt δ := by rw [mul_assoc, mul_inv_cancel₀ hs.ne', mul_one]
    simp only [cutoff, htail, ite_false, add_zero]
    exact h.osc _ hs hs₀ u huN (B u) t hdiff (ht.trans hδs)

lemma cutoff_bound {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u :=
  ⟨cutoff_envelope hm h, cutoff_pointwise h⟩

lemma cutoff_comp_growth {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hc : ContinuousAt B θ) :
    LocalPoly (fun x => F ((x.1,B x.2 x.1),x.2)) θ := by
  sorry

lemma cutoff_comp_envelope {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hc : ContinuousAt B θ) (heq : B θ = A) :
    ∃ r₁ D', Envelope ν r₁ D' ∧ MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₁ → ∀ u ∉ N, ∀ t, ‖t - θ‖ ≤ r →
        |F ((u,B t u),t) - F ((u,A u),θ)| ≤ D' r u := by
  sorry

lemma h1_of_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hm : PolyMoments ν)
    (B : Row l → (Row d →L[ℝ] Row e)) (hB : Measurable B) (hcont : ContinuousAt B θ) (heq : B θ = A) :
    H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) := by
  refine ⟨cutoff_comp_growth h B hB hcont, ?_⟩
  obtain ⟨r, D', he, hN, h0, hbound⟩ := cutoff_comp_envelope h hm B hcont heq
  exact ⟨r, D', he, N, hN, h0, by simpa only [heq] using hbound⟩

/-- Lemma 1.3: corrected cutoff radius; part (2) also requires Borel dependence of the linear map. -/
theorem borel_feedback_cutoff {A : Row d →L[ℝ] Row e} {F : (Row d × Row e) × Row l → ℝ}
    {r₀ C : ℝ} {p : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (hm : PolyMoments ν) (h : Oscillation ν A θ F r₀ C p N D) :
    (Envelope ν (min (r₀ ^ 2) 1) (cutoff A C p D) ∧
    ∀ δ, 0 < δ → δ ≤ min (r₀ ^ 2) 1 → ∀ u ∉ N, ∀ B : Row d →L[ℝ] Row e,
      ‖B - A‖ ≤ δ → ∀ t, ‖t - θ‖ ≤ δ → |F ((u,B u),t) - F ((u,A u),θ)| ≤ cutoff A C p D δ u) ∧
    ∀ B : Row l → (Row d →L[ℝ] Row e), Measurable B → ContinuousAt B θ → B θ = A →
      H1 ν θ (fun x => F ((x.1,B x.2 x.1),x.2)) :=
  ⟨cutoff_bound hm h, h1_of_cutoff h hm⟩

end TensorEngine.BorelFeedback
