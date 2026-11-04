/- p8 Lemma 4: the corrected momentum of a slowly decreasing positive residual, and the age of its history. -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs

open Finset

noncomputable section

namespace TensorEngine.UniformInTime.Adam

variable {β : ℝ} {t s : ℕ}

private lemma sum_reflect (f : ℕ → ℝ) (t : ℕ) :
    ∑ s ∈ range (t + 1), f (t - s) = ∑ j ∈ range (t + 1), f j := by
  simpa using sum_range_reflect f (t + 1)

private lemma geom_ge_one (hβ : 0 ≤ β) : 1 ≤ ∑ j ∈ range (t + 1), β ^ j := by
  simpa using single_le_sum (f := fun j => β ^ j) (fun j _ => pow_nonneg hβ j) (mem_range.2 (Nat.succ_pos t))

lemma piW_nonneg (hβ : 0 ≤ β) : 0 ≤ piW β t s := by
  unfold piW
  exact div_nonneg (pow_nonneg hβ _) (zero_le_one.trans (geom_ge_one hβ))

lemma sum_piW (hβ : 0 ≤ β) : ∑ s ∈ range (t + 1), piW β t s = 1 := by
  unfold piW
  rw [← sum_div, sum_reflect (fun j => β ^ j) t]
  exact div_self (zero_lt_one.trans_le (geom_ge_one hβ)).ne'

/-- Weighted-age bound for a sequence whose terms decay at rate γ. -/
private lemma age_le {w : ℕ → ℝ} {γ : ℝ} (hγ : 0 ≤ γ) (n : ℕ) (hw : ∀ j ≤ n, 0 ≤ w j)
    (hrec : ∀ j < n, w (j + 1) ≤ γ * w j) :
    (1 - γ) * ∑ j ∈ range (n + 1), (j : ℝ) * w j ≤ γ * ∑ j ∈ range (n + 1), w j := by
  have h1 : ∑ j ∈ range (n + 1), (j : ℝ) * w j = ∑ j ∈ range n, ((j : ℝ) + 1) * w (j + 1) := by
    rw [sum_range_succ']
    simp
  have h2 : ∑ j ∈ range n, ((j : ℝ) + 1) * w (j + 1) ≤
      γ * (∑ j ∈ range n, (j : ℝ) * w j + ∑ j ∈ range n, w j) := by
    rw [← sum_add_distrib, mul_sum]
    refine sum_le_sum fun j hj => ?_
    have := hrec j (mem_range.1 hj)
    nlinarith [Nat.cast_nonneg (α := ℝ) j]
  have h4 : ∑ j ∈ range n, (j : ℝ) * w j ≤ ∑ j ∈ range (n + 1), (j : ℝ) * w j := by
    rw [sum_range_succ]
    exact le_add_of_nonneg_right (mul_nonneg (Nat.cast_nonneg _) (hw n le_rfl))
  have h5 : ∑ j ∈ range n, w j ≤ ∑ j ∈ range (n + 1), w j := by
    rw [sum_range_succ]
    exact le_add_of_nonneg_right (hw n le_rfl)
  nlinarith [mul_le_mul_of_nonneg_left (add_le_add h4 h5) hγ]

/-- Σ γ^j ≤ 4/3 Σ β^j for β ≤ γ = β/q, q = 1 − (1 − β)/4. -/
private lemma geom_le {β : ℝ} (h0 : 0 ≤ β) (h1 : β < 1) (n : ℕ) :
    ∑ j ∈ range n, (β / (1 - (1 - β) / 4)) ^ j ≤ 4 / 3 * ∑ j ∈ range n, β ^ j := by
  have hb : 0 < 1 - β := by linarith
  have hq : 0 < 1 - (1 - β) / 4 := by linarith
  have hγ0 : 0 ≤ β / (1 - (1 - β) / 4) := div_nonneg h0 hq.le
  have hγ1 : β / (1 - (1 - β) / 4) ≤ 1 := (div_le_one hq).2 (by linarith)
  have hcl : 3 * (1 - β) / 4 ≤ 1 - β / (1 - (1 - β) / 4) := by
    have : (1 - (1 - β) / 4) * (1 - β / (1 - (1 - β) / 4)) = 3 * (1 - β) / 4 := by
      rw [mul_sub, mul_one, mul_comm, div_mul_cancel₀ _ hq.ne']
      ring
    nlinarith [sub_nonneg.2 hγ1]
  have hβγ : β ^ n ≤ (β / (1 - (1 - β) / 4)) ^ n :=
    pow_le_pow_left₀ h0 ((le_div_iff₀ hq).2 (by nlinarith)) n
  have hG := geom_sum_mul_neg (β / (1 - (1 - β) / 4)) n
  have hZ := geom_sum_mul_neg β n
  have hGn : 0 ≤ ∑ j ∈ range n, (β / (1 - (1 - β) / 4)) ^ j := sum_nonneg fun j _ => pow_nonneg hγ0 j
  by_contra hcon
  push Not at hcon
  nlinarith [mul_pos (sub_pos.2 hcon) hb, mul_le_mul_of_nonneg_left hcl hGn]

/-- p8 (4.4) and (4.6): R_t ≤ H_t ≤ min(R̄, 4/3 R_t), and the residual-weighted history age is at most 2/(1 −
    β₁). -/
theorem momentum_bounds {β₁ Rb : ℝ} (h0 : 0 ≤ β₁) (h1 : β₁ < 1) {R : ℕ → ℝ} {t : ℕ}
    (hpos : ∀ s ≤ t, 0 < R s) (hle : ∀ s ≤ t, R s ≤ Rb)
    (hratio : ∀ s < t, (1 - (1 - β₁) / 4) * R s ≤ R (s + 1) ∧ R (s + 1) ≤ R s) :
    R t ≤ Hm β₁ R t ∧ Hm β₁ R t ≤ Rb ∧ Hm β₁ R t ≤ 4 / 3 * R t ∧
      ∑ s ∈ range (t + 1), piW β₁ t s * R s / Hm β₁ R t * ((t - s : ℕ) : ℝ) ≤ 2 / (1 - β₁) := by
  have hb : 0 < 1 - β₁ := by linarith
  have hq : 0 < 1 - (1 - β₁) / 4 := by linarith
  set γ := β₁ / (1 - (1 - β₁) / 4) with hγdef
  have hγ0 : 0 ≤ γ := div_nonneg h0 hq.le
  have hγ1 : γ ≤ 1 := (div_le_one hq).2 (by linarith)
  have hcl : 3 * (1 - β₁) / 4 ≤ 1 - γ := by
    have : (1 - (1 - β₁) / 4) * (1 - γ) = 3 * (1 - β₁) / 4 := by
      rw [hγdef, mul_sub, mul_one, mul_comm, div_mul_cancel₀ _ hq.ne']
      ring
    nlinarith [sub_nonneg.2 hγ1]
  set w : ℕ → ℝ := fun j => β₁ ^ j * R (t - j) with hw
  set Z := ∑ j ∈ range (t + 1), β₁ ^ j with hZ
  set W := ∑ j ∈ range (t + 1), w j with hW
  have hZ1 : 1 ≤ Z := geom_ge_one h0
  have hwpos : ∀ j ≤ t, 0 ≤ w j := fun j hj =>
    mul_nonneg (pow_nonneg h0 j) (hpos _ (Nat.sub_le _ _)).le
  have hanti : ∀ j ≤ t, R t ≤ R (t - j) := by
    intro j
    induction j with
    | zero => simp
    | succ j ih =>
      intro hj
      refine (ih (by omega)).trans ?_
      have := (hratio (t - (j + 1)) (by omega)).2
      rwa [show t - (j + 1) + 1 = t - j by omega] at this
  have hrec : ∀ j < t, w (j + 1) ≤ γ * w j := by
    intro j hj
    have hr := (hratio (t - (j + 1)) (by omega)).1
    rw [show t - (j + 1) + 1 = t - j by omega] at hr
    have hRs : R (t - (j + 1)) ≤ R (t - j) / (1 - (1 - β₁) / 4) := by
      rw [le_div_iff₀ hq]
      linarith
    have hβj := pow_nonneg h0 j
    calc w (j + 1) = β₁ * β₁ ^ j * R (t - (j + 1)) := by
          simp only [hw, pow_succ]
          ring
      _ ≤ β₁ * β₁ ^ j * (R (t - j) / (1 - (1 - β₁) / 4)) := by gcongr
      _ = γ * w j := by
          simp only [hw, hγdef]
          ring
  have hwle : ∀ j ≤ t, w j ≤ γ ^ j * R t := by
    intro j
    induction j with
    | zero => simp [hw]
    | succ j ih =>
      intro hj
      calc w (j + 1) ≤ γ * w j := hrec j (by omega)
        _ ≤ γ * (γ ^ j * R t) := by
          gcongr
          exact ih (by omega)
        _ = γ ^ (j + 1) * R t := by ring
  have hRt := hpos t le_rfl
  have hWlow : Z * R t ≤ W := by
    rw [hZ, sum_mul]
    exact sum_le_sum fun j hj => mul_le_mul_of_nonneg_left
      (hanti j (by simpa [Nat.lt_succ_iff] using hj)) (pow_nonneg h0 j)
  have hWpos : 0 < W := by nlinarith
  have hH : Hm β₁ R t = W / Z := by
    unfold Hm piW
    simp_rw [div_mul_eq_mul_div]
    rw [← sum_div, ← hZ]
    congr 1
    calc ∑ s ∈ range (t + 1), β₁ ^ (t - s) * R s = ∑ s ∈ range (t + 1), w (t - s) :=
          sum_congr rfl fun s hs => by
            simp only [hw]
            rw [Nat.sub_sub_self (by simpa [Nat.lt_succ_iff] using hs)]
      _ = W := sum_reflect w t
  have hZpos : 0 < Z := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [hH, le_div_iff₀ hZpos]
    linarith
  · rw [hH, div_le_iff₀ hZpos, hW, hZ, mul_sum]
    exact sum_le_sum fun j hj => by
      have := hle (t - j) (Nat.sub_le _ _)
      simp only [hw]
      nlinarith [pow_nonneg h0 j]
  · rw [hH, div_le_iff₀ hZpos]
    have hG := geom_le h0 h1 (t + 1)
    have : W ≤ (∑ j ∈ range (t + 1), γ ^ j) * R t := by
      rw [sum_mul]
      exact sum_le_sum fun j hj => hwle j (by simpa [Nat.lt_succ_iff] using hj)
    nlinarith
  · have hT := age_le hγ0 t hwpos hrec
    have hterm : ∀ s ∈ range (t + 1), piW β₁ t s * R s / Hm β₁ R t * ((t - s : ℕ) : ℝ) =
        (fun j : ℕ => w j / W * (j : ℝ)) (t - s) := by
      intro s hs
      have hst : s ≤ t := by simpa [Nat.lt_succ_iff] using hs
      simp only [hw, hH, piW, Nat.sub_sub_self hst]
      rw [← hZ]
      field_simp
    have hsum : ∑ j ∈ range (t + 1), w j / W * (j : ℝ) = (∑ j ∈ range (t + 1), (j : ℝ) * w j) / W := by
      rw [sum_div]
      exact sum_congr rfl fun j _ => by ring
    have hTnn : 0 ≤ ∑ j ∈ range (t + 1), (j : ℝ) * w j :=
      sum_nonneg fun j hj => mul_nonneg (Nat.cast_nonneg _) (hwpos j (by simpa [Nat.lt_succ_iff] using hj))
    rw [sum_congr rfl hterm, sum_reflect (fun j : ℕ => w j / W * (j : ℝ)) t, hsum, div_le_iff₀ hWpos,
      div_mul_eq_mul_div, le_div_iff₀ hb]
    nlinarith [mul_le_mul_of_nonneg_right hcl hTnn, mul_le_mul_of_nonneg_right hγ1 hWpos.le]

end TensorEngine.UniformInTime.Adam
