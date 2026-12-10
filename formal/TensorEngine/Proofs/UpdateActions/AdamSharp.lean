/- A sharper bound on Adam's step than `adamBound` (claims.ADAM_STEP_BOUND), for a fixed step count t: the
   bias-corrected moments are weighted averages, m̂ = Σ w_k g_k and v̂ = Σ u_k g_k² (weights summing to 1), so by
   Cauchy-Schwarz |m̂| ≤ sqrt(Σ w_k²/u_k) sqrt(v̂), hence |step| ≤ S_t = sqrt(Σ_k w_k²/u_k) for every gradient
   sequence and every eps ≥ 0. S_t = 1 when β₁ = β₂, S_1 = 1 always, and S_t stays O(1) when 1 - β₁, 1 - β₂ → 0 together
   at a fixed t, where the uniform `adamBound` grows like (1 - β)^(-1/2) (it uses the ℓ¹ sum Σ (β₁/√β₂)^k where the
   Cauchy-Schwarz estimate has the ℓ² sum Σ (β₁²/β₂)^k). Both are upper bounds; `actions_of_adam_cs` instantiates the
   actions with any bound `cB` on the steps 1 ≤ s ≤ t, in particular Σ_s S_s. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.Field.GeomSum
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.UpdateActions.Adam

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Actions

open Exp

variable {A : Finset String} {r : String → ℝ}
variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

theorem mom1_eq (b : ℝ) (g : ℕ → ℝ) (t : ℕ) : mom1 b g t = ∑ k ∈ Finset.range t, (1 - b) * b ^ (t - 1 - k) * g k := by
  induction t with
  | zero => simp [mom1]
  | succ s ih =>
    rw [mom1, ih, Finset.sum_range_succ, Finset.mul_sum]
    simp only [Nat.sub_self, Nat.sub_zero, pow_zero, mul_one, Nat.add_sub_cancel]
    congr 1
    · refine Finset.sum_congr rfl fun k hk => ?_
      have : s - k = (s - 1 - k) + 1 := by
        have := Finset.mem_range.1 hk
        omega
      rw [this, pow_succ]; ring

theorem mom2_eq (b : ℝ) (g : ℕ → ℝ) (t : ℕ) :
    mom2 b g t = ∑ k ∈ Finset.range t, (1 - b) * b ^ (t - 1 - k) * g k ^ 2 := by
  induction t with
  | zero => simp [mom2]
  | succ s ih =>
    rw [mom2, ih, Finset.sum_range_succ, Finset.mul_sum]
    simp only [Nat.sub_self, Nat.sub_zero, pow_zero, mul_one, Nat.add_sub_cancel]
    congr 1
    · refine Finset.sum_congr rfl fun k hk => ?_
      have : s - k = (s - 1 - k) + 1 := by
        have := Finset.mem_range.1 hk
        omega
      rw [this, pow_succ]; ring

/-- The weights of the bias-corrected first moment, w_k = (1 - β₁) β₁^(t-1-k) / (1 - β₁^t), and of the second,
    u_k = (1 - β₂) β₂^(t-1-k) / (1 - β₂^t) (each summing to 1). -/
noncomputable def adamW (b : ℝ) (t k : ℕ) : ℝ := (1 - b) * b ^ (t - 1 - k) / (1 - b ^ t)

/-- The Cauchy-Schwarz bound of Adam's step at count t: S_t = sqrt(Σ_{k<t} w_k² / u_k). -/
noncomputable def adamCS (b1 b2 : ℝ) (t : ℕ) : ℝ :=
  Real.sqrt (∑ k ∈ Finset.range t, adamW b1 t k ^ 2 / adamW b2 t k)

/-- Maximum of `adamCS` through step `t`. -/
noncomputable def adamCSMax (b1 b2 : ℝ) (t : ℕ) : ℝ :=
  ((Finset.range (t + 1)).image (adamCS b1 b2)).max' (by simp)

theorem adamCS_le_adamCSMax {b1 b2 : ℝ} {s t : ℕ} (hst : s ≤ t) :
    adamCS b1 b2 s ≤ adamCSMax b1 b2 t := by
  exact Finset.le_max' _ _ (Finset.mem_image.2 ⟨s, Finset.mem_range.2 (Nat.lt_succ_of_le hst), rfl⟩)

/-- **Adam's step is at most `adamCS` at every step count t ≥ 1 and for every gradient sequence** (0 ≤ β₁ < 1,
    0 < β₂ < 1, ε ≥ 0). -/
theorem abs_adamDir_le_cs {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε)
    (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) : |adamDir b1 b2 ε g t| ≤ adamCS b1 b2 t := by
  have hp1 : 0 < 1 - b1 ^ t := sub_pos.2 (pow_lt_one₀ hb1 hb1' (by omega))
  have hp2 : 0 < 1 - b2 ^ t := sub_pos.2 (pow_lt_one₀ hb2.le hb2' (by omega))
  have hu : ∀ k, 0 < adamW b2 t k := fun k => div_pos (mul_pos (sub_pos.2 hb2') (pow_pos hb2 _)) hp2
  have hw : ∀ k, 0 ≤ adamW b1 t k := fun k =>
    div_nonneg (mul_nonneg (sub_pos.2 hb1').le (pow_nonneg hb1 _)) hp1.le
  set S2 : ℝ := ∑ k ∈ Finset.range t, adamW b1 t k ^ 2 / adamW b2 t k with hS2
  have hS2nn : 0 ≤ S2 := Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (hu k).le
  -- m̂ = Σ w_k g_k and v̂ = Σ u_k g_k²
  have hm : mom1 b1 g t / (1 - b1 ^ t) = ∑ k ∈ Finset.range t, adamW b1 t k * g k := by
    rw [mom1_eq, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by unfold adamW; ring
  have hv : mom2 b2 g t / (1 - b2 ^ t) = ∑ k ∈ Finset.range t, adamW b2 t k * g k ^ 2 := by
    rw [mom2_eq, Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by unfold adamW; ring
  set V : ℝ := ∑ k ∈ Finset.range t, adamW b2 t k * g k ^ 2 with hV
  have hV0 : 0 ≤ V := Finset.sum_nonneg fun k _ => mul_nonneg (hu k).le (sq_nonneg _)
  -- |m̂|² ≤ S2 · V (Cauchy-Schwarz)
  have hcs : (∑ k ∈ Finset.range t, adamW b1 t k * |g k|) ^ 2 ≤ S2 * V := by
    have := Finset.sum_mul_sq_le_sq_mul_sq (Finset.range t) (fun k => adamW b1 t k / Real.sqrt (adamW b2 t k))
      (fun k => Real.sqrt (adamW b2 t k) * |g k|)
    have e1 : ∀ k, adamW b1 t k / Real.sqrt (adamW b2 t k) * (Real.sqrt (adamW b2 t k) * |g k|)
        = adamW b1 t k * |g k| := fun k => by
      have : Real.sqrt (adamW b2 t k) ≠ 0 := (Real.sqrt_pos.2 (hu k)).ne'
      field_simp
    have e2 : ∀ k, (adamW b1 t k / Real.sqrt (adamW b2 t k)) ^ 2 = adamW b1 t k ^ 2 / adamW b2 t k := fun k => by
      rw [div_pow, Real.sq_sqrt (hu k).le]
    have e3 : ∀ k, (Real.sqrt (adamW b2 t k) * |g k|) ^ 2 = adamW b2 t k * g k ^ 2 := fun k => by
      rw [mul_pow, Real.sq_sqrt (hu k).le, sq_abs]
    simp only [e1, e2, e3] at this
    exact this
  have hmabs : |mom1 b1 g t / (1 - b1 ^ t)| ≤ Real.sqrt S2 * Real.sqrt V := by
    rw [hm, ← Real.sqrt_mul hS2nn]
    refine Real.abs_le_sqrt ?_
    calc (∑ k ∈ Finset.range t, adamW b1 t k * g k) ^ 2
        = |∑ k ∈ Finset.range t, adamW b1 t k * g k| ^ 2 := (sq_abs _).symm
      _ ≤ (∑ k ∈ Finset.range t, |adamW b1 t k * g k|) ^ 2 :=
          pow_le_pow_left₀ (abs_nonneg _) (Finset.abs_sum_le_sum_abs _ _) 2
      _ = (∑ k ∈ Finset.range t, adamW b1 t k * |g k|) ^ 2 := by
          congr 1
          exact Finset.sum_congr rfl fun k _ => by rw [abs_mul, abs_of_nonneg (hw k)]
      _ ≤ S2 * V := hcs
  unfold adamDir adamCS
  rw [← hS2, hv]
  by_cases hd : Real.sqrt V + ε = 0
  · rw [hd, div_zero, abs_zero]; exact Real.sqrt_nonneg _
  · have hd0 : 0 < Real.sqrt V + ε := lt_of_le_of_ne (add_nonneg (Real.sqrt_nonneg _) hε) (Ne.symm hd)
    rw [abs_div, abs_of_pos hd0, div_le_iff₀ hd0]
    calc |mom1 b1 g t / (1 - b1 ^ t)| ≤ Real.sqrt S2 * Real.sqrt V := hmabs
      _ ≤ Real.sqrt S2 * (Real.sqrt V + ε) := by nlinarith [mul_nonneg (Real.sqrt_nonneg S2) hε]

/-- The weights of the first moment sum to one. -/
theorem sum_adamW {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) :
    ∑ k ∈ Finset.range t, adamW b t k = 1 := by
  have hp : 0 < 1 - b ^ t := sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega))
  unfold adamW
  rw [← Finset.sum_div, ← Finset.mul_sum]
  have hrefl : ∑ k ∈ Finset.range t, b ^ (t - 1 - k) = ∑ k ∈ Finset.range t, b ^ k :=
    Finset.sum_range_reflect (fun k => b ^ k) t
  rw [hrefl, geom_sum_eq hb1.ne]
  have h1 : b - 1 ≠ 0 := by linarith
  field_simp
  ring

/-- With β₁ = β₂ the Cauchy-Schwarz constant is exactly 1: Σ w²/w = Σ w = 1. -/
theorem adamCS_self {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) : adamCS b b t = 1 := by
  have hp : 0 < 1 - b ^ t := sub_pos.2 (pow_lt_one₀ hb0.le hb1 (by omega))
  have hw : ∀ k, 0 < adamW b t k := fun k => div_pos (mul_pos (sub_pos.2 hb1) (pow_pos hb0 _)) hp
  unfold adamCS
  have : ∀ k, adamW b t k ^ 2 / adamW b t k = adamW b t k := fun k => by
    have := (hw k).ne'
    field_simp
  simp only [this, sum_adamW hb0 hb1 ht, Real.sqrt_one]

/-- **Adam with β₁ = β₂ never steps more than 1 per entry** (every gradient sequence, ε ≥ 0, every step count). -/
theorem abs_adamDir_le_one_of_eq {b ε : ℝ} (hb0 : 0 < b) (hb1 : b < 1) (hε : 0 ≤ ε) (g : ℕ → ℝ) {t : ℕ}
    (ht : 1 ≤ t) : |adamDir b b ε g t| ≤ 1 := by
  have := abs_adamDir_le_cs hb0.le hb1 hb0 hb1 hε g ht
  rwa [adamCS_self hb0 hb1 ht] at this

/-- At β₁ = β₂ = 0 the step is g / (|g| + ε) of the latest gradient. -/
theorem adamDir_zero_zero (ε : ℝ) (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) :
    adamDir 0 0 ε g t = g (t - 1) / (|g (t - 1)| + ε) := by
  obtain ⟨s, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
  simp [adamDir, mom1, mom2, Real.sqrt_sq_eq_abs]

/-- … so it is at most 1 (also at t = 0, where Lean reads 0 / 0 as 0). -/
theorem abs_adamDir_zero_le_one {ε : ℝ} (hε : 0 ≤ ε) (g : ℕ → ℝ) (t : ℕ) : |adamDir 0 0 ε g t| ≤ 1 := by
  rcases Nat.eq_zero_or_pos t with rfl | ht
  · simp [adamDir, mom1]
  · rw [adamDir_zero_zero ε g ht, abs_div, abs_of_nonneg (add_nonneg (abs_nonneg _) hε)]
    exact div_le_one_of_le₀ (le_add_of_nonneg_right hε) (add_nonneg (abs_nonneg _) hε)

/-- `adamCS` is 1 at β₁ = β₂ = 0. -/
theorem adamCS_zero_zero {t : ℕ} (ht : 1 ≤ t) : adamCS 0 0 t = 1 := by
  obtain ⟨s, rfl⟩ : ∃ s, t = s + 1 := ⟨t - 1, by omega⟩
  unfold adamCS adamW
  rw [Finset.sum_range_succ, Finset.sum_eq_zero]
  · simp
  · intro k hk
    have : s - k ≠ 0 := by have := Finset.mem_range.1 hk; omega
    simp [this]

/-- **The actions for any bound `cB` on Adam's steps 1 ≤ s ≤ t** (`actions_of_adam` with the constant a parameter:
    `adamBound`, the sharper `adamCS` per step, 1 for β₁ = β₂, or any other bound). -/
theorem actions_of_adam_const {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    {b1 b2 ε : ℝ} (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * adamDir b1 b2 ε (g N ω i j) t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * adamDir b1 b2 ε (g N ω i j) s)
    (cB : ℝ) (hcB : ∀ N ω i j s, 1 ≤ s → s ≤ t → |adamDir b1 b2 ε (g N ω i j) s| ≤ cB)
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs := by
  classical
  let u : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ := fun N ω i j s =>
    if 1 ≤ s ∧ s ≤ t then adamDir b1 b2 ε (g N ω i j) s else 0
  refine actions_of_directions L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm u (max cB 0) (fun N ω i j s => ?_) t η ηm hη
    (fun N ω i j => ?_) (fun N ω i j => ?_) ht hmu hgr hgs
  · by_cases h : 1 ≤ s ∧ s ≤ t
    · simp only [u, if_pos h]
      exact (hcB N ω i j s h.1 h.2).trans (le_max_left _ _)
    · simp only [u, if_neg h, abs_zero]
      exact le_max_right _ _
  · rw [hΔ N ω i j]
    simp only [u, if_pos (And.intro ht le_rfl)]
  · rw [hG N ω i j]
    congr 1
    refine Finset.sum_congr rfl fun s hs => ?_
    obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
    simp only [u, if_pos (And.intro h1 h2.le)]

/-- **Adam's actions with the Cauchy-Schwarz constant**: cB = Σ_{1 ≤ s ≤ t} S_s (`adamCS`), for 0 ≤ β₁ < 1, 0 < β₂ < 1,
    ε ≥ 0 (no relation between β₁ and β₂). -/
theorem actions_of_adam_cs {m nn : ℝ → ℕ} (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ)
    (DX : Fin 4 → ∀ N, Ω N → Fin (nn N) → ℝ) {μ gr : Exp} {gs : List Exp}
    (hm : ∀ N, 0 < m N) (hn : ∀ N, 0 < nn N)
    (hX2 : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD2 : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hW2 : ∀ N i j, MemLp (L.W0 N i j) 2)
    (hindD : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => DX c N ω j))
    (hΔm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume)
    (hGm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume)
    {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1) (hε : 0 ≤ ε)
    (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = -(η t N) * adamDir b1 b2 ε (g N ω i j) t)
    (hG : ∀ N ω i j, L.G N ω i j = -∑ s ∈ Finset.Ico 1 t, η s N * adamDir b1 b2 ε (g N ω i j) s)
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr)
    (hgs : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs) :
    ActionsField L A r X DX μ gr gs :=
  actions_of_adam_const L X DX hm hn hX2 hD2 hW2 hindD hΔm hGm g t ht η ηm hη hΔ hG
    (∑ s ∈ Finset.Icc 1 t, adamCS b1 b2 s) (fun N ω i j s h1 h2 =>
      (abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ h1).trans
        (Finset.single_le_sum (f := fun s => adamCS b1 b2 s) (fun s _ => Real.sqrt_nonneg _)
          (Finset.mem_Icc.2 ⟨h1, h2⟩))) hmu hgr hgs

end TensorEngine.Rules.Actions
