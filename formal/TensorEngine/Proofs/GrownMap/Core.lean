import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import TensorEngine.Proofs.HDepth.ForcedResponse

/-! Grown-map operator norms: deterministic bounds of a normalised matrix, the block Jacobian bound with the
activation-derivative change, and the conditional depth certificate for the forced response. -/

open Finset

namespace TensorEngine.GrownMap

section Normalized
variable {m n : ℕ}

/-- Row-wise Cauchy-Schwarz: `‖U u‖² ≤ ‖U‖_F² ‖u‖²`. -/
theorem action_le (U : Fin m → Fin n → ℝ) (u : Fin n → ℝ) :
    ∑ i, (∑ j, U i j * u j) ^ 2 ≤ (∑ i, ∑ j, U i j ^ 2) * ∑ j, u j ^ 2 := by
  rw [sum_mul]
  exact sum_le_sum fun i _ => sum_mul_sq_le_sq_mul_sq univ (U i) u

/-- Some column carries at least the average `‖U‖_F² / n`: a unit coordinate vector attains it. -/
theorem exists_column (U : Fin m → Fin n → ℝ) (hn : 0 < n) :
    ∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧
      (∑ i, ∑ j, U i j ^ 2) / n ≤ ∑ i, (∑ j, U i j * u j) ^ 2 := by
  have : Nonempty (Fin n) := ⟨⟨0, hn⟩⟩
  obtain ⟨j0, -, hj0⟩ := exists_max_image univ (fun j => ∑ i, U i j ^ 2) univ_nonempty
  refine ⟨fun j => if j = j0 then 1 else 0, by simp, ?_⟩
  have hcol : ∀ i, ∑ j, U i j * (if j = j0 then (1 : ℝ) else 0) = U i j0 := fun i => by simp
  simp only [hcol]
  rw [div_le_iff₀ (by exact_mod_cast hn), sum_comm]
  calc ∑ j, ∑ i, U i j ^ 2 ≤ ∑ _j : Fin n, ∑ i, U i j0 ^ 2 := sum_le_sum fun j _ => hj0 j (mem_univ _)
    _ = (∑ i, U i j0 ^ 2) * n := by simp [mul_comm]

/-- Some row carries at least the average `‖U‖_F² / m`: its own direction attains it. -/
theorem exists_row (U : Fin m → Fin n → ℝ) (hm : 0 < m) (hF : 0 < ∑ i, ∑ j, U i j ^ 2) :
    ∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧
      (∑ i, ∑ j, U i j ^ 2) / m ≤ ∑ i, (∑ j, U i j * u j) ^ 2 := by
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  obtain ⟨i0, -, hi0⟩ := exists_max_image univ (fun i => ∑ j, U i j ^ 2) univ_nonempty
  set s := ∑ j, U i0 j ^ 2 with hs
  have havg : (∑ i, ∑ j, U i j ^ 2) / m ≤ s := by
    rw [div_le_iff₀ (by exact_mod_cast hm)]
    calc ∑ i, ∑ j, U i j ^ 2 ≤ ∑ _i : Fin m, s := sum_le_sum fun i _ => hi0 i (mem_univ _)
      _ = s * m := by simp [mul_comm]
  have hs0 : 0 < s := lt_of_lt_of_le (div_pos hF (by exact_mod_cast hm)) havg
  refine ⟨fun j => U i0 j / Real.sqrt s, ?_, ?_⟩
  · simp_rw [div_pow, Real.sq_sqrt hs0.le, ← sum_div, ← hs, div_self hs0.ne']
  · refine havg.trans ?_
    have hrow : ∑ j, U i0 j * (U i0 j / Real.sqrt s) = Real.sqrt s := by
      simp_rw [mul_div_assoc', ← sq, ← sum_div, ← hs]
      field_simp
      rw [Real.sq_sqrt hs0.le]
    calc s = (∑ j, U i0 j * (U i0 j / Real.sqrt s)) ^ 2 := by rw [hrow, Real.sq_sqrt hs0.le]
      _ ≤ ∑ i, (∑ j, U i j * (U i0 j / Real.sqrt s)) ^ 2 :=
        single_le_sum (f := fun i => (∑ j, U i j * (U i0 j / Real.sqrt s)) ^ 2)
          (fun i _ => sq_nonneg _) (mem_univ i0)

/-- For `n > 0`, a unit vector attains `‖U u‖² = ‖U‖_F²` iff `U` is an outer product (rank at most one). -/
theorem attains_iff_outer (U : Fin m → Fin n → ℝ) (hn : 0 < n) :
    (∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ ∑ i, (∑ j, U i j * u j) ^ 2 = ∑ i, ∑ j, U i j ^ 2) ↔
      ∃ (a : Fin m → ℝ) (b : Fin n → ℝ), ∀ i j, U i j = a i * b j := by
  constructor
  · rintro ⟨u, hu, he⟩
    refine ⟨fun i => ∑ j, U i j * u j, u, ?_⟩
    -- the residual rows sum to ‖U‖_F² - ‖U u‖² = 0
    have hres : ∀ i, ∑ j, (U i j - (∑ j', U i j' * u j') * u j) ^ 2
        = ∑ j, U i j ^ 2 - (∑ j, U i j * u j) ^ 2 := fun i => by
      simp_rw [sub_sq, sum_add_distrib, sum_sub_distrib, mul_pow, ← mul_sum, hu]
      have : ∑ j, 2 * U i j * ((∑ j', U i j' * u j') * u j)
          = 2 * (∑ j', U i j' * u j') * ∑ j, U i j * u j := by
        rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
      rw [this]; ring
    have htot : ∑ i, ∑ j, (U i j - (∑ j', U i j' * u j') * u j) ^ 2 = 0 := by
      simp_rw [hres, sum_sub_distrib, he, sub_self]
    have hzero := (sum_eq_zero_iff_of_nonneg fun i _ => sum_nonneg fun j _ => sq_nonneg
      (U i j - (∑ j', U i j' * u j') * u j)).1 htot
    intro i j
    have := (sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg
      (U i j - (∑ j', U i j' * u j') * u j)).1 (hzero i (mem_univ _)) j (mem_univ _)
    exact sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)
  · rintro ⟨a, b, hab⟩
    set s := ∑ j, b j ^ 2 with hs
    by_cases hs0 : s = 0
    · have hb : ∀ j, b j = 0 := fun j =>
        pow_eq_zero_iff two_ne_zero |>.1 ((sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (b j)).1 hs0 j
          (mem_univ _))
      refine ⟨fun j => if j = ⟨0, hn⟩ then 1 else 0, by simp, ?_⟩
      simp [hab, hb]
    have hpos : 0 < s := lt_of_le_of_ne (sum_nonneg fun j _ => sq_nonneg _) (Ne.symm hs0)
    refine ⟨fun j => b j / Real.sqrt s, ?_, ?_⟩
    · simp_rw [div_pow, Real.sq_sqrt hpos.le, ← sum_div, ← hs, div_self hpos.ne']
    · have hrow : ∀ i, ∑ j, U i j * (b j / Real.sqrt s) = a i * Real.sqrt s := fun i => by
        calc ∑ j, U i j * (b j / Real.sqrt s) = a i * (∑ j, b j ^ 2) / Real.sqrt s := by
              simp_rw [hab]; rw [mul_sum, sum_div]; exact sum_congr rfl fun j _ => by ring
          _ = a i * Real.sqrt s := by rw [← hs, mul_div_assoc, Real.div_sqrt]
      simp_rw [hrow, hab, mul_pow, Real.sq_sqrt hpos.le, ← mul_sum, ← hs]

end Normalized

section Block
variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The change of a two-matrix branch's Jacobian `W₂ D W₁` from its init `W₂⁰ D₀ W₁⁰`, with `Wᵢ = Wᵢ⁰ + ηᵢ Uᵢ`. -/
noncomputable def jacChange (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) (η1 η2 : ℝ) :
    E →L[ℝ] E :=
  (W2 + η2 • U2).comp (D.comp (W1 + η1 • U1)) - W2.comp (D0.comp W1)

/-- The block bound: the three update terms through `‖D‖ ≤ β`, plus the gate change `‖W₂⁰‖ ‖W₁⁰‖ ‖D - D₀‖`. -/
theorem jacChange_le (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) (η1 η2 β : ℝ)
    (hD : ‖D‖ ≤ β) :
    ‖jacChange W1 U1 W2 U2 D D0 η1 η2‖ ≤
      β * (|η2| * ‖U2‖ * ‖W1‖ + |η1| * ‖W2‖ * ‖U1‖ + |η1 * η2| * ‖U1‖ * ‖U2‖) + ‖W2‖ * ‖W1‖ * ‖D - D0‖ := by
  have e : jacChange W1 U1 W2 U2 D D0 η1 η2 =
      (η2 • U2).comp (D.comp W1) + W2.comp (D.comp (η1 • U1)) + (η2 • U2).comp (D.comp (η1 • U1)) +
        W2.comp ((D - D0).comp W1) := by
    ext x; simp [jacChange]; abel
  have hβ : 0 ≤ β := (norm_nonneg _).trans hD
  have b1 : ‖(η2 • U2).comp (D.comp W1)‖ ≤ β * (|η2| * ‖U2‖ * ‖W1‖) := by
    calc _ ≤ ‖η2 • U2‖ * (‖D‖ * ‖W1‖) :=
          (ContinuousLinearMap.opNorm_comp_le _ _).trans (by gcongr; exact ContinuousLinearMap.opNorm_comp_le _ _)
      _ ≤ |η2| * ‖U2‖ * (β * ‖W1‖) := by rw [norm_smul, Real.norm_eq_abs]; gcongr
      _ = _ := by ring
  have b2 : ‖W2.comp (D.comp (η1 • U1))‖ ≤ β * (|η1| * ‖W2‖ * ‖U1‖) := by
    calc _ ≤ ‖W2‖ * (‖D‖ * ‖η1 • U1‖) :=
          (ContinuousLinearMap.opNorm_comp_le _ _).trans (by gcongr; exact ContinuousLinearMap.opNorm_comp_le _ _)
      _ ≤ ‖W2‖ * (β * (|η1| * ‖U1‖)) := by rw [norm_smul, Real.norm_eq_abs]; gcongr
      _ = _ := by ring
  have b3 : ‖(η2 • U2).comp (D.comp (η1 • U1))‖ ≤ β * (|η1 * η2| * ‖U1‖ * ‖U2‖) := by
    calc _ ≤ ‖η2 • U2‖ * (‖D‖ * ‖η1 • U1‖) :=
          (ContinuousLinearMap.opNorm_comp_le _ _).trans (by gcongr; exact ContinuousLinearMap.opNorm_comp_le _ _)
      _ ≤ |η2| * ‖U2‖ * (β * (|η1| * ‖U1‖)) := by simp only [norm_smul, Real.norm_eq_abs]; gcongr
      _ = _ := by rw [abs_mul]; ring
  have b4 : ‖W2.comp ((D - D0).comp W1)‖ ≤ ‖W2‖ * ‖W1‖ * ‖D - D0‖ := by
    calc _ ≤ ‖W2‖ * (‖D - D0‖ * ‖W1‖) :=
          (ContinuousLinearMap.opNorm_comp_le _ _).trans (by gcongr; exact ContinuousLinearMap.opNorm_comp_le _ _)
      _ = _ := by ring
  rw [e]
  calc _ ≤ ‖(η2 • U2).comp (D.comp W1)‖ + ‖W2.comp (D.comp (η1 • U1))‖ +
        ‖(η2 • U2).comp (D.comp (η1 • U1))‖ + ‖W2.comp ((D - D0).comp W1)‖ := norm_add₄_le
    _ ≤ _ := by linarith

/-- The step-size certificate: first-layer update operator `≤ 1/(L s)` (`s = √h`), second `≤ 1/L`, init operators
`≤ G`, `|κ| ≤ κ₀` and a gate change `≤ M s α₁ R` give `‖κ J_full‖ ≤ κ₀ (β (2G + 1) + G² M R) / L`. -/
theorem step_certificate (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F)
    {η1 η2 κ κ0 β G M R s L : ℝ} (hL : 1 ≤ L) (hs : 1 ≤ s) (hβ : 0 ≤ β) (hM : 0 ≤ M) (hR : 0 ≤ R)
    (hD : ‖D‖ ≤ β) (hG1 : ‖W1‖ ≤ G) (hG2 : ‖W2‖ ≤ G) (hκ : |κ| ≤ κ0)
    (h1 : |η1| * ‖U1‖ ≤ 1 / (L * s)) (h2 : |η2| * ‖U2‖ ≤ 1 / L)
    (hρ : ‖D - D0‖ ≤ M * s * (|η1| * ‖U1‖) * R) :
    ‖κ • jacChange W1 U1 W2 U2 D D0 η1 η2‖ ≤ κ0 * (β * (2 * G + 1) + G ^ 2 * M * R) / L := by
  have hL0 : 0 < L := by linarith
  have hG : 0 ≤ G := (norm_nonneg _).trans hG1
  have ha1 : 0 ≤ |η1| * ‖U1‖ := by positivity
  have ha2 : 0 ≤ |η2| * ‖U2‖ := by positivity
  have h1' : |η1| * ‖U1‖ ≤ 1 / L := h1.trans (one_div_le_one_div_of_le hL0 (by nlinarith))
  have h1s : s * (|η1| * ‖U1‖) ≤ 1 / L := by
    rw [le_div_iff₀ hL0]; rw [le_div_iff₀ (by positivity)] at h1; nlinarith
  have hJ := jacChange_le W1 U1 W2 U2 D D0 η1 η2 β hD
  have hprod : |η1 * η2| * ‖U1‖ * ‖U2‖ ≤ 1 / L := by
    rw [abs_mul]
    calc |η1| * |η2| * ‖U1‖ * ‖U2‖ = (|η1| * ‖U1‖) * (|η2| * ‖U2‖) := by ring
      _ ≤ (1 / L) * 1 := mul_le_mul h1' (h2.trans (by rw [div_le_one hL0]; exact hL)) ha2 (by positivity)
      _ = 1 / L := by ring
  have hblock : β * (|η2| * ‖U2‖ * ‖W1‖ + |η1| * ‖W2‖ * ‖U1‖ + |η1 * η2| * ‖U1‖ * ‖U2‖) ≤ β * (2 * G + 1) / L := by
    have e1 : |η2| * ‖U2‖ * ‖W1‖ ≤ G / L := by
      calc _ ≤ (1 / L) * G := mul_le_mul h2 hG1 (norm_nonneg _) (by positivity)
        _ = G / L := by ring
    have e2 : |η1| * ‖W2‖ * ‖U1‖ ≤ G / L := by
      calc _ = (|η1| * ‖U1‖) * ‖W2‖ := by ring
        _ ≤ (1 / L) * G := mul_le_mul h1' hG2 (norm_nonneg _) (by positivity)
        _ = G / L := by ring
    have : β * (|η2| * ‖U2‖ * ‖W1‖ + |η1| * ‖W2‖ * ‖U1‖ + |η1 * η2| * ‖U1‖ * ‖U2‖) ≤ β * (G / L + G / L + 1 / L) :=
      mul_le_mul_of_nonneg_left (by linarith) hβ
    calc _ ≤ β * (G / L + G / L + 1 / L) := this
      _ = β * (2 * G + 1) / L := by field_simp; ring
  have hgate : ‖W2‖ * ‖W1‖ * ‖D - D0‖ ≤ G ^ 2 * M * R / L := by
    have hρ' : ‖D - D0‖ ≤ M * R / L := by
      calc _ ≤ M * R * (s * (|η1| * ‖U1‖)) := by linarith [hρ]
        _ ≤ M * R * (1 / L) := mul_le_mul_of_nonneg_left h1s (by positivity)
        _ = M * R / L := by ring
    calc _ ≤ G * G * (M * R / L) :=
          mul_le_mul (mul_le_mul hG2 hG1 (norm_nonneg _) hG) hρ' (norm_nonneg _) (by positivity)
      _ = G ^ 2 * M * R / L := by ring
  rw [norm_smul, Real.norm_eq_abs]
  calc |κ| * ‖jacChange W1 U1 W2 U2 D D0 η1 η2‖
      ≤ κ0 * (β * (2 * G + 1) / L + G ^ 2 * M * R / L) :=
        mul_le_mul hκ (hJ.trans (by linarith)) (norm_nonneg _) ((abs_nonneg _).trans hκ)
    _ = κ0 * (β * (2 * G + 1) + G ^ 2 * M * R) / L := by field_simp

/-- Necessity of the sandwiched gate budget: the full change splits as the displayed `J` plus `W₂⁰ (D - D₀) W₁⁰`, so a
`K / L` full bound and a `B / L` bound on `κ J` force `‖κ W₂⁰ (D - D₀) W₁⁰‖ ≤ (K + B) / L`. -/
theorem gate_budget_necessary (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) {η1 η2 κ K B L : ℝ}
    (hfull : ‖κ • jacChange W1 U1 W2 U2 D D0 η1 η2‖ ≤ K / L)
    (hJ : ‖κ • (jacChange W1 U1 W2 U2 D D0 η1 η2 - W2.comp ((D - D0).comp W1))‖ ≤ B / L) :
    ‖κ • W2.comp ((D - D0).comp W1)‖ ≤ (K + B) / L := by
  have e : κ • W2.comp ((D - D0).comp W1) = κ • jacChange W1 U1 W2 U2 D D0 η1 η2 -
      κ • (jacChange W1 U1 W2 U2 D D0 η1 η2 - W2.comp ((D - D0).comp W1)) := by
    rw [smul_sub, sub_sub_cancel]
  rw [e, add_div]
  exact (norm_sub_le _ _).trans (add_le_add hfull hJ)

end Block

/-- A diagonal gate change `d - d₀` with `|d_k - d₀_k| ≤ M |z_k - z₀_k|` and `|z_k - z₀_k| ≤ s` has operator norm at
most `M s` (sum form). -/
theorem gate_change_le {h : ℕ} (d d0 z z0 : Fin h → ℝ) {M s : ℝ} (hM : 0 ≤ M)
    (hd : ∀ k, |d k - d0 k| ≤ M * |z k - z0 k|) (hz : ∀ k, |z k - z0 k| ≤ s) (v : Fin h → ℝ) :
    ∑ k, ((d k - d0 k) * v k) ^ 2 ≤ (M * s) ^ 2 * ∑ k, v k ^ 2 := by
  rw [mul_sum]
  refine sum_le_sum fun k _ => ?_
  have h1 : |d k - d0 k| ≤ M * s := (hd k).trans (mul_le_mul_of_nonneg_left (hz k) hM)
  rw [mul_pow, ← sq_abs (d k - d0 k)]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (abs_nonneg _) h1 2) (sq_nonneg _)

/-- The gate change is first order: for `φ = sin` (`φ' = cos`) on the scalar branch `w₂ sin(w₁ x)` at `x = 1`, the
omitted term `w₂ (cos(w₁ + ε) - cos w₁) w₁` has derivative `-w₂ w₁ sin w₁` at `ε = 0`. -/
theorem gate_change_first_order (w1 w2 : ℝ) :
    HasDerivAt (fun ε => w2 * (Real.cos (w1 + ε) - Real.cos w1) * w1) (-(w2 * w1 * Real.sin w1)) 0 := by
  have h := ((Real.hasDerivAt_cos (w1 + 0)).comp (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_add w1)).sub_const
    (Real.cos w1)
  have h2 := (h.const_mul w2).mul_const w1
  simp only [add_zero, mul_one] at h2
  convert h2 using 1
  · ext ε; simp [Function.comp]
  · ring

section Depth
variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- The conditional depth certificate: block maps `A L l = 1 + κ (W₂ D W₁ - W₂⁰ D₀ W₁⁰)` whose block bound times
`|κ|` is at most `K / L` for every depth and block (one `K`) give the forced response `≤ √2 e^K √forcing`. -/
theorem depth_certificate (W1 U1 : ℕ → ℕ → E →L[ℝ] F) (W2 U2 : ℕ → ℕ → F →L[ℝ] E) (D D0 : ℕ → ℕ → F →L[ℝ] F)
    (κ η1 η2 β : ℕ → ℕ → ℝ) {K : ℝ} (hK : 0 ≤ K)
    (hD : ∀ L, 1 ≤ L → ∀ l < L, ‖D L l‖ ≤ β L l)
    (hB : ∀ L, 1 ≤ L → ∀ l < L, |κ L l| * (β L l * (|η2 L l| * ‖U2 L l‖ * ‖W1 L l‖ +
        |η1 L l| * ‖W2 L l‖ * ‖U1 L l‖ + |η1 L l * η2 L l| * ‖U1 L l‖ * ‖U2 L l‖) +
        ‖W2 L l‖ * ‖W1 L l‖ * ‖D L l - D0 L l‖) ≤ K / L)
    (A : ℕ → ℕ → E →L[ℝ] E)
    (hA : ∀ L l, A L l = 1 + κ L l • jacChange (W1 L l) (U1 L l) (W2 L l) (U2 L l) (D L l) (D0 L l) (η1 L l) (η2 L l))
    {L : ℕ} (hL : 1 ≤ L) (d u : ℕ → E) (hu : ∀ l < L, u (l + 1) = A L l (u l) + d l) {m : ℕ} (hm : m ≤ L) :
    ‖u m‖ ≤ Real.sqrt 2 * Real.exp K * Real.sqrt (HDepth.forcingSq L (u 0) d) := by
  obtain ⟨C, hC, h⟩ := HDepth.forced_response_power_uniform A hK (le_refl (-1 : ℝ)) (fun L hL l hl => by
    have hL0 : (0 : ℝ) < L := by exact_mod_cast hL
    rw [hA, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, Real.rpow_neg_one, ← div_eq_mul_inv]
    exact (mul_le_mul_of_nonneg_left (jacChange_le _ _ _ _ _ _ _ _ _ (hD L hL l hl)) (abs_nonneg _)).trans
      (hB L hL l hl))
  rw [← hC]
  exact h hL d u hu hm

end Depth

end TensorEngine.GrownMap
