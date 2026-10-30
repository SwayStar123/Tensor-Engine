/- Closed-form lemmas for the attained-step-magnitude assumption (`ATTAINED_STEP_MAGNITUDE`,
   `docs/research/gain_cotangent_nondegeneracy.md` §4) about Adam sequences (u = m̂/(√v̂ + ε)): step-1 magnitude of the
   shipped first step `adamDir` (`adam_first_step_magnitude`), `v̂ ≤ G²` and the resulting floor on the shipped update
   `adamUpd` (`adam_second_moment_le`). The rest (bias-corrected momentum as a convex step, `adam_momentum_hat_step` and
   its weights; the later-step pairing under the cone and persistence conditions, `adam_late_pairing`; Lemma S) are
   about abstract sequences: they support the paper argument of the gain note §4 and are not bridged to the executed
   update. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Matrix.PosDef
import TensorEngine.Proofs.Programs.Training.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.Training

/-- Pointwise: |g|/(|g|+ε) ≥ ½ min(|g|/ε, 1). -/
lemma adam_ratio_ge_half_min (g ε : ℝ) (hε : 0 < ε) : (1 / 2) * min (|g| / ε) 1 ≤ |g| / (|g| + ε) := by
  have h0 := abs_nonneg g
  rw [le_div_iff₀ (by positivity)]
  rcases le_total (|g| / ε) 1 with h | h
  · rw [min_eq_left h, div_le_one hε] at *
    have : |g| / ε * ε = |g| := div_mul_cancel₀ _ hε.ne'
    nlinarith [mul_nonneg (div_nonneg h0 hε.le) h0, div_nonneg h0 hε.le]
  · rw [min_eq_right h]
    rw [one_le_div hε] at h
    linarith

/-- Step 1 attains a fixed fraction of its sign size, weighted by w with ∑ w = 1: the shipped first Adam step is
    `adamDir ε g = g/(|g| + ε)` (`adamFirst_eq`, any β₁, β₂ ≠ 1). -/
theorem adam_first_step_magnitude {n : ℕ} (w g : Fin n → ℝ) (ε : ℝ) (hε : 0 < ε) (hw : ∀ j, 0 ≤ w j)
    (hw1 : ∑ j, w j = 1) :
    (1 / 4) * (∑ j, w j * min (|g j| / ε) 1) ^ 2 ≤ ∑ j, w j * adamDir ε (g j) ^ 2 := by
  unfold adamDir
  set m : Fin n → ℝ := fun j => min (|g j| / ε) 1 with hm
  have hpt : ∀ j, (1 / 4) * m j ^ 2 ≤ (g j / (|g j| + ε)) ^ 2 := by
    intro j
    have h := adam_ratio_ge_half_min (g j) ε hε
    have hm0 : 0 ≤ m j := le_min (div_nonneg (abs_nonneg _) hε.le) zero_le_one
    have : (g j / (|g j| + ε)) ^ 2 = (|g j| / (|g j| + ε)) ^ 2 := by rw [div_pow, div_pow, sq_abs]
    rw [this]
    nlinarith [mul_nonneg hm0 hm0, mul_self_le_mul_self (by positivity) h]
  have hjensen : (∑ j, w j * m j) ^ 2 ≤ ∑ j, w j * m j ^ 2 := by
    simpa only [smul_eq_mul] using
      even_two.convexOn_pow.map_sum_le (fun j _ => hw j) hw1 fun j _ => Set.mem_univ (m j)
  calc (1 / 4) * (∑ j, w j * m j) ^ 2 ≤ (1 / 4) * ∑ j, w j * m j ^ 2 := by linarith
    _ = ∑ j, w j * ((1 / 4) * m j ^ 2) := by rw [mul_sum]; exact sum_congr rfl fun j _ => by ring
    _ ≤ _ := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hpt j) (hw j)

/-- For any bound G on |g_s|, s ≤ t, the bias-corrected second moment is at most G², v̂ = V/(1-β₂^(t+1)) ≤ G², so
    the shipped update `adamUpd` at step t + 1 from any first moment m is at least |m̂|/(G + ε), m̂ = m/(1-β₁^(t+1)). -/
theorem adam_second_moment_le (β₁ β₂ ε : ℝ) (h0 : 0 < β₂) (h1 : β₂ < 1) (hε : 0 < ε) (V g : ℕ → ℝ) (G m : ℝ)
    (t : ℕ) (hV0 : V 0 = 0) (hV : ∀ s, V (s + 1) = β₂ * V s + (1 - β₂) * g s ^ 2) (hG : ∀ s ≤ t, |g s| ≤ G) :
    Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) ≤ G ∧
      |m / (1 - β₁ ^ (t + 1))| / (G + ε) ≤ |adamUpd β₁ β₂ ε (t + 1) m (V (t + 1))| := by
  have hind : ∀ k ≤ t + 1, V k ≤ (1 - β₂ ^ k) * G ^ 2 := by
    intro k
    induction k with
    | zero => intro _; simp [hV0]
    | succ k ih =>
      intro hk
      have hgk : g k ^ 2 ≤ G ^ 2 := sq_le_sq' (by linarith [hG k (by omega), neg_abs_le (g k), abs_nonneg (g k)])
          (le_trans (le_abs_self _) (hG k (by omega)))
      rw [hV k, pow_succ β₂ k]
      have := ih (by omega)
      nlinarith [mul_le_mul_of_nonneg_left this h0.le, mul_le_mul_of_nonneg_left hgk (sub_nonneg.2 h1.le)]
  have hpos : 0 < 1 - β₂ ^ (t + 1) := sub_pos.2 (pow_lt_one₀ h0.le h1 (by omega))
  have hG0 : 0 ≤ G := le_trans (abs_nonneg _) (hG 0 (Nat.zero_le _))
  have hv : Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) ≤ G :=
    calc Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) ≤ Real.sqrt (G ^ 2) := by
          apply Real.sqrt_le_sqrt
          rw [div_le_iff₀ hpos]
          linarith [hind (t + 1) le_rfl]
      _ = G := Real.sqrt_sq hG0
  refine ⟨hv, ?_⟩
  have hD : 0 < Real.sqrt (V (t + 1) / (1 - β₂ ^ (t + 1))) + ε := by positivity
  rw [adamUpd, abs_div _ (_ + ε), abs_of_pos hD]
  exact div_le_div_of_nonneg_left (abs_nonneg _) hD (by linarith)

/-- Later-step pairing: under the cone condition (cone slack `slack`) and persistence (a fraction ρ of `∑|g|` on
coordinates with `|g| ≥ κ (G + ε)`), the step pairs with g at least slack κ ρ a ∑|g|. -/
theorem adam_late_pairing {n : ℕ} (g mprev G D : Fin n → ℝ) (ε a b slack κ ρ : ℝ) (hD : ∀ j, 0 < D j)
    (hDG : ∀ j, D j ≤ G j + ε) (ha : 0 ≤ a) (hslack : 0 ≤ slack) (hκ : 0 ≤ κ)
    (hcone : -(1 - slack) * a * ∑ j, g j ^ 2 / D j ≤ b * ∑ j, g j * mprev j / D j)
    (hpers : ρ * ∑ j, |g j| ≤ ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j|) :
    slack * κ * ρ * a * ∑ j, |g j| ≤ ∑ j, g j * ((a * g j + b * mprev j) / D j) := by
  have hid : ∑ j, g j * ((a * g j + b * mprev j) / D j)
      = a * ∑ j, g j ^ 2 / D j + b * ∑ j, g j * mprev j / D j := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun j _ => by ring
  have hfilt : κ * ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j| ≤ ∑ j, g j ^ 2 / D j := by
    rw [mul_sum]
    calc ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), κ * |g j|
        ≤ ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), g j ^ 2 / D j := by
          apply sum_le_sum
          intro j hj
          have hj' := (mem_filter.1 hj).2
          rw [le_div_iff₀ (hD j), ← sq_abs (g j), sq]
          nlinarith [abs_nonneg (g j),
            mul_le_mul_of_nonneg_left (hj'.trans' (mul_le_mul_of_nonneg_left (hDG j) hκ)) (abs_nonneg (g j))]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (filter_subset _ _)
          (fun j _ _ => div_nonneg (sq_nonneg _) (hD j).le)
  have hS : 0 ≤ ∑ j, g j ^ 2 / D j := sum_nonneg fun j _ => div_nonneg (sq_nonneg _) (hD j).le
  rw [hid]
  have h1 : slack * a * ∑ j, g j ^ 2 / D j ≤ a * ∑ j, g j ^ 2 / D j + b * ∑ j, g j * mprev j / D j := by
    nlinarith
  have h2 : slack * a * (κ * (ρ * ∑ j, |g j|)) ≤ slack * a * ∑ j, g j ^ 2 / D j := by
    apply mul_le_mul_of_nonneg_left _ (mul_nonneg hslack ha)
    calc κ * (ρ * ∑ j, |g j|) ≤ κ * ∑ j ∈ univ.filter (fun j => κ * (G j + ε) ≤ |g j|), |g j| :=
          mul_le_mul_of_nonneg_left hpers hκ
      _ ≤ _ := hfilt
  nlinarith

/-- Bias-corrected momentum is the step `m̂ₖ₊₁ = a gₖ + b m̂ₖ` with the explicit weights `a`, `b`. -/
theorem adam_momentum_hat_step (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (m g : ℕ → ℝ) (hm0 : m 0 = 0)
    (hm : ∀ s, m (s + 1) = β₁ * m s + (1 - β₁) * g s) (k : ℕ) :
    m (k + 1) / (1 - β₁ ^ (k + 1)) = (1 - β₁) / (1 - β₁ ^ (k + 1)) * g k +
      β₁ * (1 - β₁ ^ k) / (1 - β₁ ^ (k + 1)) * (m k / (1 - β₁ ^ k)) := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp only [hm0, hm, zero_add, pow_zero, sub_self, mul_zero, zero_div, pow_one, mul_zero]
    ring
  · have hq : 1 - β₁ ^ k ≠ 0 := (sub_pos.2 (pow_lt_one₀ h0 h1 hk.ne')).ne'
    rw [hm k]
    field_simp
    ring

/-- The two weights of `adam_momentum_hat_step` sum to 1. -/
theorem adam_momentum_hat_weights_sum (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (k : ℕ) :
    (1 - β₁) / (1 - β₁ ^ (k + 1)) + β₁ * (1 - β₁ ^ k) / (1 - β₁ ^ (k + 1)) = 1 := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  field_simp
  ring

/-- The weight of the new gradient in `adam_momentum_hat_step` is at least `1 - β₁`. -/
theorem adam_momentum_hat_weight_ge (β₁ : ℝ) (h0 : 0 ≤ β₁) (h1 : β₁ < 1) (k : ℕ) :
    1 - β₁ ≤ (1 - β₁) / (1 - β₁ ^ (k + 1)) := by
  have hp : 0 < 1 - β₁ ^ (k + 1) := sub_pos.2 (pow_lt_one₀ h0 h1 (by omega))
  have hp' : 0 ≤ β₁ ^ (k + 1) := pow_nonneg h0 _
  rw [le_div_iff₀ hp]
  nlinarith [sub_pos.2 h1]

/-- Spectral core of Lemma S: with weights `lam ≥ 0`, `c √(∑ lam) ≤ ∑ⱼ √(∑ₖ lam k · f k j²)` whenever
`c ≤ ∑ⱼ |f k j|` for each `k` with `lam k ≠ 0`. -/
theorem sum_sqrt_quad_ge_spread {d n : ℕ} (lam : Fin d → ℝ) (f : Fin d → Fin n → ℝ) (c : ℝ)
    (hlam : ∀ k, 0 ≤ lam k) (hspread : ∀ k, lam k ≠ 0 → c ≤ ∑ j, |f k j|) :
    c * Real.sqrt (∑ k, lam k) ≤ ∑ j, Real.sqrt (∑ k, lam k * f k j ^ 2) := by
  set S := ∑ k, lam k with hS
  have hS0 : 0 ≤ S := sum_nonneg fun k _ => hlam k
  have hR0 : 0 ≤ ∑ j, Real.sqrt (∑ k, lam k * f k j ^ 2) := sum_nonneg fun _ _ => Real.sqrt_nonneg _
  rcases hS0.eq_or_lt with h0 | hpos
  · rw [← h0, Real.sqrt_zero, mul_zero]
    exact hR0
  have hsq : 0 < Real.sqrt S := Real.sqrt_pos.2 hpos
  -- per column: ∑ₖ lam k |f k j| ≤ √S √(∑ₖ lam k f k j²)
  have hcol : ∀ j, ∑ k, lam k * |f k j| ≤ Real.sqrt S * Real.sqrt (∑ k, lam k * f k j ^ 2) := by
    intro j
    rw [← Real.sqrt_mul hS0]
    apply Real.le_sqrt_of_sq_le
    have := sum_mul_sq_le_sq_mul_sq univ (fun k => Real.sqrt (lam k)) (fun k => Real.sqrt (lam k) * |f k j|)
    have e1 : ∑ k, Real.sqrt (lam k) * (Real.sqrt (lam k) * |f k j|) = ∑ k, lam k * |f k j| :=
      sum_congr rfl fun k _ => by rw [← mul_assoc, Real.mul_self_sqrt (hlam k)]
    have e2 : ∑ k, Real.sqrt (lam k) ^ 2 = S := sum_congr rfl fun k _ => Real.sq_sqrt (hlam k)
    have e3 : ∑ k, (Real.sqrt (lam k) * |f k j|) ^ 2 = ∑ k, lam k * f k j ^ 2 :=
      sum_congr rfl fun k _ => by rw [mul_pow, Real.sq_sqrt (hlam k), sq_abs]
    rwa [e1, e2, e3] at this
  have hsum : c * S ≤ ∑ j, ∑ k, lam k * |f k j| := by
    calc c * S = ∑ k, c * lam k := by rw [hS, mul_sum]
      _ ≤ ∑ k, ∑ j, lam k * |f k j| := by
        refine sum_le_sum fun k _ => ?_
        rw [← mul_sum]
        rcases (hlam k).eq_or_lt with h | h
        · simp [← h]
        · nlinarith [hspread k h.ne']
      _ = _ := sum_comm
  have h2 : c * S ≤ Real.sqrt S * ∑ j, Real.sqrt (∑ k, lam k * f k j ^ 2) := by
    calc c * S ≤ _ := hsum
      _ ≤ ∑ j, Real.sqrt S * Real.sqrt (∑ k, lam k * f k j ^ 2) := sum_le_sum fun j _ => hcol j
      _ = _ := (mul_sum ..).symm
  have : Real.sqrt S * (c * Real.sqrt S) ≤ Real.sqrt S * ∑ j, Real.sqrt (∑ k, lam k * f k j ^ 2) := by
    calc _ = c * (Real.sqrt S * Real.sqrt S) := by ring
      _ = c * S := by rw [Real.mul_self_sqrt hS0]
      _ ≤ _ := h2
  exact le_of_mul_le_mul_left this hsq

open Matrix in
/-- Lemma S of `docs/research/gain_cotangent_nondegeneracy.md` §2, the deterministic reduction in the batch
alignment theorem (Thm 2B) behind `attained step magnitude` (`ATTAINED_STEP_MAGNITUDE`): if every vector `x` in the
row space of `M` satisfies `ψ √n ‖x‖₂ ≤ ∑ⱼ |xⱼ|`, then `ψ √n ‖M‖_F ≤ ∑ⱼ ‖M eⱼ‖₂` (sum of column norms).
No probabilistic content. -/
theorem col_norm_sum_ge_spread {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (ψ : ℝ)
    (hspread : ∀ y : Fin m → ℝ, ψ * Real.sqrt n * Real.sqrt (∑ j, (Mᵀ *ᵥ y) j ^ 2) ≤ ∑ j, |(Mᵀ *ᵥ y) j|) :
    ψ * Real.sqrt n * Real.sqrt (∑ i, ∑ j, M i j ^ 2) ≤ ∑ j, Real.sqrt (∑ i, M i j ^ 2) := by
  classical
  set A : Matrix (Fin n) (Fin n) ℝ := Mᴴ * M with hA
  have hAt : Mᵀ * M = A := by simp [hA]
  have hH : A.IsHermitian := Matrix.isHermitian_conjTranspose_mul_self M
  set f : Fin n → Fin n → ℝ := fun k => ⇑(hH.eigenvectorBasis k) with hf
  set lam := hH.eigenvalues with hlam
  have hlam0 : ∀ k, 0 ≤ lam k := Matrix.eigenvalues_conjTranspose_mul_self_nonneg M
  have hnorm : ∀ k, ∑ j, f k j ^ 2 = 1 := fun k => by
    have := hH.eigenvectorBasis.orthonormal.1 k
    rw [EuclideanSpace.norm_eq, Real.sqrt_eq_one] at this
    simpa [hf, sq_abs] using this
  -- column norms of M are the diagonal of MᵀM = ∑ₖ λₖ fₖ fₖᵀ
  have hdiag : ∀ j, ∑ i, M i j ^ 2 = ∑ k, lam k * f k j ^ 2 := by
    intro j
    have h := congrFun (congrFun hH.spectral_theorem j) j
    simp only [Unitary.conjStarAlgAut_apply, Matrix.mul_apply, Matrix.diagonal_apply] at h
    simp only [mul_ite, mul_zero, sum_ite_eq', mem_univ, ite_true, Matrix.star_apply, Function.comp_apply,
      RCLike.ofReal_real_eq_id, id_eq, star_trivial, Matrix.IsHermitian.eigenvectorUnitary_apply] at h
    have hjj : A j j = ∑ i, M i j ^ 2 := by simp [hA, Matrix.mul_apply, sq]
    rw [← hjj, h]
    exact sum_congr rfl fun k _ => by rw [hf, hlam]; ring
  have htr : ∑ i, ∑ j, M i j ^ 2 = ∑ k, lam k := by
    have h1 : A.trace = ∑ i, ∑ j, M i j ^ 2 := by
      simp only [Matrix.trace, Matrix.diag_apply, hA, Matrix.mul_apply, Matrix.conjTranspose_apply, star_trivial, sq]
      exact sum_comm
    have h2 := hH.trace_eq_sum_eigenvalues (𝕜 := ℝ)
    simp only [RCLike.ofReal_real_eq_id, id_eq] at h2
    rw [← h1, h2]
  -- eigenvectors with λ ≠ 0 lie in the row space: f = Mᵀ (λ⁻¹ M f)
  have hrow : ∀ k, lam k ≠ 0 → ψ * Real.sqrt n ≤ ∑ j, |f k j| := by
    intro k hk
    have hmv : A *ᵥ f k = lam k • f k := hH.mulVec_eigenvectorBasis k
    have hx : Mᵀ *ᵥ ((lam k)⁻¹ • (M *ᵥ f k)) = f k := by
      rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, hAt, hmv, smul_smul, inv_mul_cancel₀ hk, one_smul]
    have := hspread ((lam k)⁻¹ • (M *ᵥ f k))
    rwa [hx, hnorm k, Real.sqrt_one, mul_one] at this
  rw [htr]
  simp_rw [hdiag]
  exact sum_sqrt_quad_ge_spread lam f _ hlam0 hrow
