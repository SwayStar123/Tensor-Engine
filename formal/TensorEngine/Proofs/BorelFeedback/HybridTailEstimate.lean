-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Envelope

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

variable {d e l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- A Young inequality with explicit positive tolerance. -/
lemma mul_le_young {a b δ : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hδ : 0 < δ) :
    a*b ≤ δ*a^2+b^2/δ := by
  have h := sq_nonneg (δ*a-b)
  have h₀ := mul_nonneg (mul_nonneg hδ.le ha) hb
  have hp : (a*b)*δ ≤ δ^2*a^2+b^2 := by nlinarith
  exact ((le_div_iff₀ hδ).2 hp).trans_eq (by field_simp <;> ring)

/-- Joint growth bounds an observables' difference by the live polynomial and the dead error. -/
private lemma abs_dead_difference_coarse {A : Row d →L[ℝ] Row e} {r C : ℝ} {p : ℕ}
    {F : (Row d × Row e) × Row l → ℝ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r C p N D) (hC : 0 ≤ C)
    (u : Row d) (v : Row e) (t : Row l) (ht : ‖t-θ‖ ≤ r) :
    |F ((u,v),t)-F ((u,A u),θ)| ≤ (2*C*(2*(1+‖A‖))^p)*
      ((1+‖u‖)^p+‖v-A u‖^p) := by
  let W := 1+‖u‖
  let Q := 1+‖A‖
  let E := ‖v-A u‖
  have hW : 0 ≤ W := by dsimp [W]; positivity
  have hQ : 1 ≤ Q := le_add_of_nonneg_right (norm_nonneg _)
  have hv : ‖v‖ ≤ ‖A‖*‖u‖+E := by
    have hg := norm_add_le (A u) (v-A u)
    rw [show A u+(v-A u)=v by abel] at hg
    exact hg.trans (add_le_add (A.le_opNorm u) le_rfl)
  have h₁ : 1+‖u‖+‖v‖ ≤ Q*W+E := by dsimp [Q,W]; nlinarith [norm_nonneg A]
  have h₂ : 1+‖u‖+‖A u‖ ≤ Q*W+E := by
    dsimp [Q,W]
    nlinarith [A.le_opNorm u,norm_nonneg A,norm_nonneg (v-A u)]
  have h₃ : (Q*W+E)^p ≤ (2*Q)^p*(W^p+E^p) := by
    have hh := add_pow_le (show 0 ≤ Q*W by positivity) (norm_nonneg (v-A u)) p
    have hpow : (2:ℝ)^(p-1) ≤ 2^p := pow_le_pow_right₀ (by norm_num) (Nat.sub_le _ _)
    have hQp : 1 ≤ Q^p := one_le_pow₀ hQ
    refine hh.trans ((mul_le_mul_of_nonneg_right hpow (by positivity)).trans ?_)
    rw [mul_pow Q, mul_pow (2:ℝ)]
    exact (mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (le_mul_of_one_le_left (pow_nonneg (norm_nonneg _) _) hQp))
      (by positivity)).trans_eq (by ring)
  have h₄ := h.growth u v t ht
  have h₅ := h.growth u (A u) θ (by simpa using h.envelope.positive.le)
  refine (abs_sub _ _).trans ((add_le_add h₄ h₅).trans ?_)
  have h₆ := mul_le_mul_of_nonneg_left ((pow_le_pow_left₀ (by positivity) h₁ p).trans h₃) hC
  have h₇ := mul_le_mul_of_nonneg_left ((pow_le_pow_left₀ (by positivity) h₂ p).trans h₃) hC
  exact (add_le_add h₆ h₇).trans_eq (by ring)

/-- A small multiple of a fixed old-row polynomial plus a finite dead-error power
    controls the contribution of rows outside the oscillation radius. -/
lemma hybrid_tail_oscillation {A : Row d →L[ℝ] Row e} {r₀ C : ℝ} {p : ℕ}
    {F : (Row d × Row e) × Row l → ℝ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation ν A θ F r₀ C p N D) (hC : 0 ≤ C)
    {r η : ℝ} (hr : 0 < r) (hr₀ : r ≤ r₀) (hη : 0 < η)
    (u : Row d) (hu : u ∉ N) (v : Row e) (t : Row l) (ht : ‖t-θ‖ ≤ r) :
    let B := 2*C*(2*(1+‖A‖))^p
    let m := p+1
    let K := B*(1+(r^(2*m))⁻¹+(r^(2*m)*η)⁻¹)
    |F ((u,v),t)-F ((u,A u),θ)| ≤
      D r u + B*η*(1+‖u‖)^(2*p) + K*‖v-A u‖^(2*m) := by
  intro B m K
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hK : 0 ≤ K := by dsimp [K]; positivity
  obtain ⟨_,_,hDb⟩ := h.envelope.bound
  have hD₀ := ((hDb r hr hr₀).2 u).1
  let W := 1+‖u‖
  let E := ‖v-A u‖
  have hW : 0 ≤ W := by dsimp [W]; positivity
  have hE : 0 ≤ E := by dsimp [E]; positivity
  by_cases hne : E ≤ r
  · refine (h.osc r hr hr₀ u hu v t hne ht).trans ?_
    linarith [mul_nonneg (mul_nonneg hB hη.le) (pow_nonneg hW (2*p)),
      mul_nonneg hK (pow_nonneg hE (2*m))]
  · have he : 1 ≤ E/r := (one_le_div hr).2 (le_of_not_ge hne)
    have hd : (1:ℝ) ≤ E^(2*m)*(r^(2*m))⁻¹ := by
      simpa only [div_pow,div_eq_mul_inv,mul_pow,inv_pow] using one_le_pow₀ (n := 2*m) he
    have hp' : E^p ≤ 1+E^(2*m) := by
      by_cases hh : E ≤ 1
      · exact (by simpa using pow_le_pow_left₀ hE hh p :
          E^p ≤ 1).trans (le_add_of_nonneg_right (pow_nonneg hE _))
      · exact (pow_le_pow_right₀ (le_of_not_ge hh) (by dsimp [m]; omega)).trans
          (le_add_of_nonneg_left zero_le_one)
    have hy : W^p ≤ η*W^(2*p)+E^(2*m)*(r^(2*m)*η)⁻¹ := by
      have h₁ := le_mul_of_one_le_right (pow_nonneg hW p) (one_le_pow₀ (n := m) he)
      have h₂ := mul_le_young (pow_nonneg hW p) (pow_nonneg (div_nonneg hE hr.le) m) hη
      refine h₁.trans (h₂.trans_eq ?_)
      rw [← pow_mul, ← pow_mul, div_pow]
      rw [show p*2=2*p by omega, show m*2=2*m by omega]
      field_simp [hr.ne', hη.ne'] <;> ring
    have h := abs_dead_difference_coarse h hC u v t (ht.trans hr₀)
    have heP : E^p ≤ (1+(r^(2*m))⁻¹)*E^(2*m) := by
      exact hp'.trans (by linarith)
    refine h.trans ?_
    have h' := mul_le_mul_of_nonneg_left (add_le_add hy heP) hB
    dsimp [K,W,E] at *
    nlinarith

end TensorEngine.BorelFeedback
