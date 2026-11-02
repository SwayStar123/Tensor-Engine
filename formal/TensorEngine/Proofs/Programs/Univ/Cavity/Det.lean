/- Cavity coordinate moments (task 41, C1), the deterministic estimates. Fix matrices with every effective matrix of
   operator norm ≤ Θ (Θ ≥ 1) and Lipschitz nonlinearities. Then
   * `sum_sq_xv_le`: the summed squared inputs of instruction k are ≤ n c Θ^(2k);
   * `abs_gv_sub_cavA_le`: the k-th G-var of row γ differs from its cavity part `cavA` (the same linear form with the
     row-γ entries multiplied into the CAVITY program's input) by at most C Θ^(k+1) (1 + Σ_(s<k) |g^s_γ|). The
     proof tracks the l2 distance between the program and its cavity program: row γ and column γ of the matrices
     are the only entries that differ, so the distance of the k-th instruction is controlled by the l2 distances of
     the earlier ones and the earlier G-vars of row γ. -/
import TensorEngine.Proofs.Programs.Univ.Cavity.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs.Univ

variable {M n : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {L : ℕ → ℝ}

/-- Every effective matrix of the family has operator norm at most Θ. -/
def EffBd (mat : ℕ → Fin M) (tr : ℕ → Bool) (W : Idx M n → ℝ) (Θ : ℝ) : Prop :=
  ∀ s, Stab.OpNormLe (eff mat tr s W) Θ

lemma EffBd.of_blocks {W : Idx M n → ℝ} {Θ : ℝ}
    (h : ∀ m, Stab.OpNormLe (fun i j => blk W m i j / Real.sqrt n) Θ) : EffBd mat tr W Θ :=
  opNormLe_eff h

lemma EffBd.cav {W : Idx M n → ℝ} {Θ : ℝ} (h : EffBd mat tr W Θ) (γ : Fin n) : EffBd mat tr (cav γ W) Θ :=
  opNormLe_eff_cav γ h

/-- The G-vars of an instruction have mean square at most σ² Θ² times that of its input. -/
lemma sum_sq_gv_le {W : Idx M n → ℝ} {Θ : ℝ} (h : EffBd mat tr W Θ) (s : ℕ) :
    ∑ α, gv mat tr σ φ s W α ^ 2 ≤ σ s ^ 2 * Θ ^ 2 * ∑ β, xv mat tr σ φ s W β ^ 2 := by
  simp only [gv_eq_eff]
  exact sum_sq_mulVec_le (h s) (σ s) (xv mat tr σ φ s W)

/-! ### The inputs of an instruction -/

theorem sum_sq_xv_le (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (k : ℕ) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ (n : ℕ) (W : Idx M n → ℝ) (Θ : ℝ), 1 ≤ Θ → EffBd mat tr W Θ →
      ∑ β, xv mat tr σ φ k W β ^ 2 ≤ n * (c * Θ ^ (2 * k)) := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    choose! c hc0 hc using ih
    refine ⟨2 * φ k 0 ^ 2 + 2 * L k ^ 2 * ∑ s ∈ range k, σ s ^ 2 * c s, ?_, fun n W Θ hΘ hB => ?_⟩
    · have : 0 ≤ ∑ s ∈ range k, σ s ^ 2 * c s :=
        sum_nonneg fun s hs => mul_nonneg (sq_nonneg _) (hc0 s (mem_range.1 hs))
      positivity
    have hP : 1 ≤ Θ ^ (2 * k) := one_le_pow₀ hΘ
    have hs : ∀ s ∈ range k, ∑ β, gv mat tr σ φ s W β ^ 2 ≤ n * (σ s ^ 2 * c s * Θ ^ (2 * k)) := by
      intro s hs
      have hsk := mem_range.1 hs
      have h1 := (sum_sq_gv_le (σ := σ) (φ := φ) hB s).trans
        (mul_le_mul_of_nonneg_left (hc s hsk n W Θ hΘ hB) (by positivity))
      have h2 : Θ ^ (2 * s + 2) ≤ Θ ^ (2 * k) := pow_le_pow_right₀ hΘ (by omega)
      have h3 := mul_le_mul_of_nonneg_left h2 (mul_nonneg (sq_nonneg (σ s)) (hc0 s hsk))
      calc _ ≤ _ := h1
        _ = n * (σ s ^ 2 * c s * Θ ^ (2 * s + 2)) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg n)
    calc ∑ β, xv mat tr σ φ k W β ^ 2
        ≤ ∑ β, (2 * φ k 0 ^ 2 + 2 * L k ^ 2 * ∑ s ∈ range k, gv mat tr σ φ s W β ^ 2) :=
          sum_le_sum fun β _ => sq_xv_le (hL k) W β
      _ = n * (2 * φ k 0 ^ 2) + 2 * L k ^ 2 * ∑ s ∈ range k, ∑ β, gv mat tr σ φ s W β ^ 2 := by
          rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_sum, sum_comm]
      _ ≤ n * (2 * φ k 0 ^ 2) + 2 * L k ^ 2 * ∑ s ∈ range k, n * (σ s ^ 2 * c s * Θ ^ (2 * k)) := by
          gcongr with s hs'
          exact hs s hs'
      _ = n * (2 * φ k 0 ^ 2 + 2 * L k ^ 2 * ∑ s ∈ range k, σ s ^ 2 * c s * Θ ^ (2 * k)) := by
          rw [← mul_sum]
          ring
      _ ≤ _ := by
          refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg n)
          rw [← sum_mul, ← mul_assoc]
          have : 0 ≤ 2 * L k ^ 2 * ∑ s ∈ range k, σ s ^ 2 * c s :=
            mul_nonneg (by positivity) (sum_nonneg fun s hs => mul_nonneg (sq_nonneg _) (hc0 s (mem_range.1 hs)))
          nlinarith [mul_le_mul_of_nonneg_left hP (show 0 ≤ 2 * φ k 0 ^ 2 by positivity)]

/-! ### The distance to the cavity program -/

variable (mat tr σ φ) in
/-- The summed squares of the earlier G-vars of row γ. -/
def Tsum (k : ℕ) (W : Idx M n → ℝ) (γ : Fin n) : ℝ := ∑ s ∈ range k, gv mat tr σ φ s W γ ^ 2

variable (mat tr σ φ) in
/-- The summed squared l2 distances between the earlier G-vars of the program and of its cavity program. -/
def Vsum (k : ℕ) (γ : Fin n) (W : Idx M n → ℝ) : ℝ :=
  ∑ s ∈ range k, ∑ α, (gv mat tr σ φ s W α - gv mat tr σ φ s (cav γ W) α) ^ 2

/-- One instruction: the l2 distance of its G-vars to the cavity's is controlled by the l2 distance of the inputs
    and by the row-γ quantities (only row γ and column γ of the matrices differ). -/
lemma sum_sq_gv_cav_le {W : Idx M n → ℝ} {Θ : ℝ} (γ : Fin n) (h : EffBd mat tr W Θ) (k : ℕ) :
    ∑ α, (gv mat tr σ φ k W α - gv mat tr σ φ k (cav γ W) α) ^ 2
      ≤ 2 * σ k ^ 2 * Θ ^ 2 * ∑ β, (xv mat tr σ φ k W β - xv mat tr σ φ k (cav γ W) β) ^ 2
        + 2 * gv mat tr σ φ k W γ ^ 2 + 2 * σ k ^ 2 * Θ ^ 2 * xv mat tr σ φ k W γ ^ 2 := by
  set E := eff mat tr k W with hE
  set E' := eff mat tr k (cav γ W) with hE'
  set x := xv mat tr σ φ k W with hx
  set x' := xv mat tr σ φ k (cav γ W) with hx'
  have hE'' : ∀ α β, E' α β = if α = γ ∨ β = γ then 0 else E α β := fun α β => eff_cav k γ W α β
  set u : Fin n → ℝ := fun α => σ k * ∑ β, E' α β * (x β - x' β) with hu
  set w : Fin n → ℝ := fun α => σ k * ∑ β, (E α β - E' α β) * x β with hw
  have hd : ∀ α, gv mat tr σ φ k W α - gv mat tr σ φ k (cav γ W) α = u α + w α := by
    intro α
    simp only [gv_eq_eff, hu, hw]
    rw [← mul_add, ← mul_sub]
    congr 1
    rw [← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun β _ => by ring
  have hu2 : ∑ α, u α ^ 2 ≤ σ k ^ 2 * Θ ^ 2 * ∑ β, (x β - x' β) ^ 2 :=
    sum_sq_mulVec_le (h.cav γ k) (σ k) (fun β => x β - x' β)
  have hwγ : w γ = gv mat tr σ φ k W γ := by
    rw [gv_eq_eff]
    simp only [hw, hE'', true_or, ite_true, sub_zero]
    rfl
  have hwα : ∀ α, α ≠ γ → w α = σ k * (E α γ * x γ) := by
    intro α hα
    simp only [hw, hE'', hα, false_or]
    congr 1
    rw [sum_eq_single γ]
    · simp
    · intro β _ hβ
      simp [hβ]
    · simp
  have hw2 : ∑ α, w α ^ 2 ≤ gv mat tr σ φ k W γ ^ 2 + σ k ^ 2 * Θ ^ 2 * x γ ^ 2 := by
    have hpt : ∀ α, w α ^ 2 ≤ (if α = γ then gv mat tr σ φ k W γ ^ 2 else 0) + σ k ^ 2 * x γ ^ 2 * E α γ ^ 2 := by
      intro α
      by_cases hα : α = γ
      · subst hα
        simp only [hwγ, ite_true]
        nlinarith [sq_nonneg (σ k * x α * E α α)]
      · simp only [hα, ite_false, zero_add, hwα α hα]
        exact le_of_eq (by ring)
    calc ∑ α, w α ^ 2 ≤ ∑ α, ((if α = γ then gv mat tr σ φ k W γ ^ 2 else 0) + σ k ^ 2 * x γ ^ 2 * E α γ ^ 2) :=
          sum_le_sum fun α _ => hpt α
      _ = gv mat tr σ φ k W γ ^ 2 + σ k ^ 2 * x γ ^ 2 * ∑ α, E α γ ^ 2 := by
          rw [sum_add_distrib, ← mul_sum]
          simp
      _ ≤ gv mat tr σ φ k W γ ^ 2 + σ k ^ 2 * x γ ^ 2 * Θ ^ 2 := by
          gcongr
          exact sum_sq_col_le (h k) γ
      _ = _ := by ring
  calc ∑ α, (gv mat tr σ φ k W α - gv mat tr σ φ k (cav γ W) α) ^ 2
      = ∑ α, (u α + w α) ^ 2 := sum_congr rfl fun α _ => by rw [hd α]
    _ ≤ ∑ α, (2 * u α ^ 2 + 2 * w α ^ 2) := sum_le_sum fun α _ => by nlinarith [sq_nonneg (u α - w α)]
    _ = 2 * ∑ α, u α ^ 2 + 2 * ∑ α, w α ^ 2 := by rw [sum_add_distrib, ← mul_sum, ← mul_sum]
    _ ≤ 2 * (σ k ^ 2 * Θ ^ 2 * ∑ β, (x β - x' β) ^ 2)
          + 2 * (gv mat tr σ φ k W γ ^ 2 + σ k ^ 2 * Θ ^ 2 * x γ ^ 2) := by gcongr
    _ = _ := by ring

/-- The l2 distance of the inputs of instruction k to the cavity's is controlled by that of the earlier G-vars. -/
lemma sum_sq_xv_cav_le (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (k : ℕ) (γ : Fin n) (W : Idx M n → ℝ) :
    ∑ β, (xv mat tr σ φ k W β - xv mat tr σ φ k (cav γ W) β) ^ 2 ≤ L k ^ 2 * Vsum mat tr σ φ k γ W := by
  calc _ ≤ ∑ β, L k ^ 2 * ∑ s ∈ range k, (gv mat tr σ φ s W β - gv mat tr σ φ s (cav γ W) β) ^ 2 :=
        sum_le_sum fun β _ => sq_xv_sub_le (hL k) W (cav γ W) β
    _ = _ := by
        rw [← mul_sum, Vsum, sum_comm]

/-- The real-number step of the induction of `Vsum_le`. -/
private lemma step_alg {V T a2 P Q c s2 L2 f2 : ℝ} (hc : 0 ≤ c) (hs : 0 ≤ s2) (hL : 0 ≤ L2) (hf : 0 ≤ f2)
    (hP : 1 ≤ P) (hQ : 1 ≤ Q) (ha : 0 ≤ a2) (hT : 0 ≤ T) (hV : V ≤ c * P * (1 + T)) :
    V + (2 * s2 * Q * (L2 * V) + 2 * a2 + 2 * s2 * Q * (2 * f2 + 2 * L2 * T))
      ≤ ((1 + 2 * s2 * L2) * c + 2 + 4 * s2 * (f2 + L2)) * (P * Q) * (1 + (T + a2)) := by
  have hX : 0 ≤ 1 + (T + a2) := by linarith
  have hPQ : 1 ≤ P * Q := one_le_mul_of_one_le_of_one_le hP hQ
  have hk : 0 ≤ 2 * s2 * L2 := by positivity
  have h1 : V + 2 * s2 * Q * (L2 * V) ≤ (1 + 2 * s2 * L2) * c * (P * Q) * (1 + (T + a2)) := by
    have e : V + 2 * s2 * Q * (L2 * V) = (1 + 2 * s2 * L2 * Q) * V := by ring
    rw [e]
    have h2 : (1 + 2 * s2 * L2 * Q) * V ≤ (1 + 2 * s2 * L2 * Q) * (c * P * (1 + T)) :=
      mul_le_mul_of_nonneg_left hV (by positivity)
    have h3 : (1 + 2 * s2 * L2 * Q) ≤ (1 + 2 * s2 * L2) * Q := by nlinarith
    have h4 : c * P * (1 + T) ≤ c * P * (1 + (T + a2)) :=
      mul_le_mul_of_nonneg_left (by linarith) (by positivity)
    calc _ ≤ _ := h2
      _ ≤ (1 + 2 * s2 * L2) * Q * (c * P * (1 + (T + a2))) :=
          mul_le_mul h3 h4 (by positivity) (by positivity)
      _ = _ := by ring
  have h5 : 2 * a2 ≤ 2 * (P * Q) * (1 + (T + a2)) := by nlinarith
  have h6 : 2 * s2 * Q * (2 * f2 + 2 * L2 * T) ≤ 4 * s2 * (f2 + L2) * (P * Q) * (1 + (T + a2)) := by
    have h7 : 2 * f2 + 2 * L2 * T ≤ 2 * (f2 + L2) * (1 + (T + a2)) := by nlinarith
    have h8 : 2 * s2 * Q * (2 * f2 + 2 * L2 * T) ≤ 2 * s2 * Q * (2 * (f2 + L2) * (1 + (T + a2))) :=
      mul_le_mul_of_nonneg_left h7 (by positivity)
    have hQP : Q ≤ P * Q := by nlinarith
    have h9 : 2 * s2 * Q * (2 * (f2 + L2) * (1 + (T + a2)))
        ≤ 2 * s2 * (P * Q) * (2 * (f2 + L2) * (1 + (T + a2))) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hQP (by positivity)) (by positivity)
    nlinarith
  nlinarith

/-- **The distance to the cavity program** is polynomial in Θ times (1 + the squares of the earlier G-vars of row γ). -/
theorem Vsum_le (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (k : ℕ) :
    ∃ c : ℝ, 0 ≤ c ∧ ∀ (n : ℕ) (γ : Fin n) (W : Idx M n → ℝ) (Θ : ℝ), 1 ≤ Θ → EffBd mat tr W Θ →
      Vsum mat tr σ φ k γ W ≤ c * Θ ^ (2 * k) * (1 + Tsum mat tr σ φ k W γ) := by
  induction k with
  | zero =>
    exact ⟨0, le_rfl, fun n γ W Θ _ _ => by simp [Vsum]⟩
  | succ k ih =>
    obtain ⟨c, hc0, hc⟩ := ih
    refine ⟨(1 + 2 * σ k ^ 2 * L k ^ 2) * c + 2 + 4 * σ k ^ 2 * (φ k 0 ^ 2 + L k ^ 2), by positivity,
      fun n γ W Θ hΘ hB => ?_⟩
    have hV := hc n γ W Θ hΘ hB
    have hQ : 1 ≤ Θ ^ 2 := one_le_pow₀ hΘ
    have hP : 1 ≤ Θ ^ (2 * k) := one_le_pow₀ hΘ
    have hT : 0 ≤ Tsum mat tr σ φ k W γ := sum_nonneg fun s _ => sq_nonneg _
    have hD := sum_sq_xv_cav_le (σ := σ) (φ := φ) (mat := mat) (tr := tr) hL k γ W
    have hxγ : xv mat tr σ φ k W γ ^ 2 ≤ 2 * φ k 0 ^ 2 + 2 * L k ^ 2 * Tsum mat tr σ φ k W γ :=
      sq_xv_le (σ := σ) (mat := mat) (tr := tr) (hL k) W γ
    have he := sum_sq_gv_cav_le (σ := σ) (φ := φ) γ hB k
    have hsum : Vsum mat tr σ φ (k + 1) γ W = Vsum mat tr σ φ k γ W
        + ∑ α, (gv mat tr σ φ k W α - gv mat tr σ φ k (cav γ W) α) ^ 2 := sum_range_succ _ _
    have hTs : Tsum mat tr σ φ (k + 1) W γ = Tsum mat tr σ φ k W γ + gv mat tr σ φ k W γ ^ 2 :=
      sum_range_succ _ _
    have hσ : 0 ≤ 2 * σ k ^ 2 * Θ ^ 2 := by positivity
    have h1 := mul_le_mul_of_nonneg_left hD hσ
    have h2 := mul_le_mul_of_nonneg_left hxγ hσ
    have hfin := step_alg (V := Vsum mat tr σ φ k γ W) (T := Tsum mat tr σ φ k W γ)
      (a2 := gv mat tr σ φ k W γ ^ 2) (P := Θ ^ (2 * k)) (Q := Θ ^ 2) (c := c) (s2 := σ k ^ 2) (L2 := L k ^ 2)
      (f2 := φ k 0 ^ 2) hc0 (sq_nonneg _) (sq_nonneg _) (sq_nonneg _) hP hQ (sq_nonneg _) hT hV
    have hexp : Θ ^ (2 * (k + 1)) = Θ ^ (2 * k) * Θ ^ 2 := by ring
    rw [hsum, hTs, hexp]
    calc _ ≤ Vsum mat tr σ φ k γ W + (2 * σ k ^ 2 * Θ ^ 2 * (L k ^ 2 * Vsum mat tr σ φ k γ W)
          + 2 * gv mat tr σ φ k W γ ^ 2
          + 2 * σ k ^ 2 * Θ ^ 2 * (2 * φ k 0 ^ 2 + 2 * L k ^ 2 * Tsum mat tr σ φ k W γ)) := by
          linarith
      _ ≤ _ := hfin

variable (mat tr σ φ) in
/-- The part of the k-th G-var of row γ driven by the cavity program's input: the row-γ entries times the input of the
    cavity program, which does not see the entries of row γ and column γ. -/
def cavA (k : ℕ) (γ : Fin n) (W : Idx M n → ℝ) : ℝ :=
  σ k * ∑ β, eff mat tr k W γ β * xv mat tr σ φ k (cav γ W) β

/-- **The k-th G-var of row γ is its cavity part up to Θ^(k+1) (1 + the earlier G-vars of row γ).** -/
theorem abs_gv_sub_cavA_le (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (k : ℕ) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (n : ℕ) (γ : Fin n) (W : Idx M n → ℝ) (Θ : ℝ), 1 ≤ Θ → EffBd mat tr W Θ →
      |gv mat tr σ φ k W γ - cavA mat tr σ φ k γ W|
        ≤ C * Θ ^ (k + 1) * (1 + ∑ s ∈ range k, |gv mat tr σ φ s W γ|) := by
  obtain ⟨c, hc0, hc⟩ := Vsum_le (mat := mat) (tr := tr) (σ := σ) (φ := φ) hL k
  refine ⟨|σ k * L k| * Real.sqrt c, by positivity, fun n γ W Θ hΘ hB => ?_⟩
  set S := ∑ s ∈ range k, |gv mat tr σ φ s W γ| with hS
  have hS0 : 0 ≤ S := sum_nonneg fun _ _ => abs_nonneg _
  have hT : Tsum mat tr σ φ k W γ ≤ S ^ 2 := by
    refine (sum_le_sum fun s _ => (sq_abs _).ge).trans ?_
    exact sum_sq_le_sq_sum_of_nonneg fun _ _ => abs_nonneg _
  have hΘ0 : 0 ≤ Θ := by linarith
  set R := gv mat tr σ φ k W γ - cavA mat tr σ φ k γ W with hR
  set Δ : Fin n → ℝ := fun β => xv mat tr σ φ k W β - xv mat tr σ φ k (cav γ W) β with hΔ
  have hRe : R = σ k * ∑ β, eff mat tr k W γ β * Δ β := by
    simp only [hR, cavA, gv_eq_eff, hΔ, mul_sub, sum_sub_distrib]
  have hcs := sum_mul_sq_le_sq_mul_sq univ (eff mat tr k W γ) Δ
  have hrow := sum_sq_row_le (hB k) γ
  have hD := sum_sq_xv_cav_le (σ := σ) (φ := φ) (mat := mat) (tr := tr) hL k γ W
  have hV := hc n γ W Θ hΘ hB
  have hΔ2 : ∑ β, Δ β ^ 2 ≤ L k ^ 2 * (c * Θ ^ (2 * k) * (1 + S ^ 2)) :=
    hD.trans (mul_le_mul_of_nonneg_left (hV.trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity)))
      (sq_nonneg _))
  have hR2 : R ^ 2 ≤ (|σ k * L k| * Real.sqrt c * Θ ^ (k + 1) * (1 + S)) ^ 2 := by
    have h1 : R ^ 2 ≤ σ k ^ 2 * (Θ ^ 2 * (L k ^ 2 * (c * Θ ^ (2 * k) * (1 + S ^ 2)))) := by
      rw [hRe, mul_pow]
      refine mul_le_mul_of_nonneg_left (hcs.trans ?_) (sq_nonneg _)
      exact mul_le_mul hrow hΔ2 (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)
    have h2 : (|σ k * L k| * Real.sqrt c * Θ ^ (k + 1) * (1 + S)) ^ 2
        = σ k ^ 2 * L k ^ 2 * c * Θ ^ 2 * Θ ^ (2 * k) * (1 + S) ^ 2 := by
      rw [mul_pow, mul_pow, mul_pow, sq_abs, Real.sq_sqrt hc0, mul_pow, ← pow_mul]
      ring_nf
    rw [h2]
    refine h1.trans ?_
    have : 1 + S ^ 2 ≤ (1 + S) ^ 2 := by nlinarith
    calc _ = σ k ^ 2 * L k ^ 2 * c * Θ ^ 2 * Θ ^ (2 * k) * (1 + S ^ 2) := by ring
      _ ≤ _ := by gcongr
  exact abs_le_of_sq_le_sq hR2 (by positivity)

end TensorEngine.Programs.Univ
