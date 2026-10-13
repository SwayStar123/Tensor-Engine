/- The per-op bounds of the trained attention block for one realisation (`Inst`), each local to its op: given bounds on
   the op's inputs (base-point mean squares, channel changes, per-head squared norms), a bound on its output in the
   shape of the model's per-op claim (`LinearInitClaims`, `NormClaims`, `ContractClaims`, `SoftmaxClaims`,
   `AttendClaims`, `ReshapeClaims`, `AddClaims` of Proofs/RuleCheck/ConcreteAttn.lean). Deterministic: no
   independence, no probability; the init matrices enter only through their operator norms (`OpB`). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.Net

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Ops

/-! ### linear ops -/

/-- `W` (m × n) has squared operator norm at most `C (m + n)` (= `Rules.Trained.OpBound`). -/
def OpB (m nn : ℕ) (C : ℝ) (W : Fin m → Fin nn → ℝ) : Prop :=
  ∀ w : Fin nn → ℝ, ∑ i, (∑ j, W i j * w j) ^ 2 ≤ C * ((m : ℝ) + nn) * ∑ j, w j ^ 2

/-- The operator norm acting on any vector: ms(k W u) ≤ k² C (n + n²/m) ms(u). -/
theorem ms_linear_opB {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k C : ℝ) (W : Fin m → Fin nn → ℝ)
    (hW : OpB m nn C W) (u : Fin nn → ℝ) :
    meanSquare m (linear k W u) ≤ k ^ 2 * C * ((nn : ℝ) + (nn : ℝ) ^ 2 / m) * meanSquare nn u := by
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hnR : (0 : ℝ) < nn := by exact_mod_cast hnn
  rw [meanSquare_eq, meanSquare_eq]
  have h1 : ∑ i, (linear k W u i) ^ 2 = k ^ 2 * ∑ i, (∑ j, W i j * u j) ^ 2 := by
    simp only [linear_apply, mul_pow, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h1, div_le_iff₀ hmR]
  have h2 := hW u
  have h3 : k ^ 2 * C * ((nn : ℝ) + (nn : ℝ) ^ 2 / m) * ((∑ j, u j ^ 2) / nn) * m
      = k ^ 2 * (C * ((m : ℝ) + nn) * ∑ j, u j ^ 2) := by
    field_simp
  rw [h3]
  exact mul_le_mul_of_nonneg_left h2 (sq_nonneg k)

/-- The spectral gain of an m × n init matrix with OpB constant 64 s²: 64 s² (n + n²/m). -/
noncomputable def spec (s : ℝ) (m nn : ℕ) : ℝ := 64 * s ^ 2 * ((nn : ℝ) + (nn : ℝ) ^ 2 / m)

theorem spec_nonneg (s : ℝ) (m nn : ℕ) : 0 ≤ spec s m nn := by unfold spec; positivity

/-- **A trained linear op, locally**: the init part through its operator norm, the step and the grown part through
    their entry bounds (a, g), for ANY input and changes. The three channel bounds are the shapes of the model's
    linear delta (K = 3). -/
theorem linear_local {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k s a g : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ)
    (hW0 : OpB m nn (64 * s ^ 2) W0) (hΔ : ∀ i j, |ΔW i j| ≤ a) (hG : ∀ i j, |G i j| ≤ g)
    (x : Fin nn → ℝ) (dx : Fin 3 → Fin nn → ℝ) (X : ℝ) (B : Fin 3 → ℝ) (hX : meanSquare nn x ≤ X)
    (hB : ∀ c, meanSquare nn (dx c) ≤ B c) :
    meanSquare m (linear k W0 x) ≤ k ^ 2 * spec s m nn * X ∧
    meanSquare m (lchg k W0 G ΔW x dx 0) ≤ 3 * ((nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * X
      + (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 0) ∧
    meanSquare m (lchg k W0 G ΔW x dx 1) ≤ 3 * (k ^ 2 * spec s m nn * B 1
      + (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 1 + k ^ 2 * spec s m nn * B 0) ∧
    meanSquare m (lchg k W0 G ΔW x dx 2) ≤ 3 * (k ^ 2 * spec s m nn * B 2
      + (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 2) := by
  have hk2 := sq_nonneg k
  have hsp := spec_nonneg s m nn
  have hn2 : (0 : ℝ) ≤ (nn : ℝ) ^ 2 := sq_nonneg _
  have hag : a ^ 2 ≤ a ^ 2 + g ^ 2 := by nlinarith [sq_nonneg g]
  have hga : g ^ 2 ≤ a ^ 2 + g ^ 2 := by nlinarith [sq_nonneg a]
  have hP : ∀ u, meanSquare m (linear k W0 u) ≤ k ^ 2 * spec s m nn * meanSquare nn u := fun u => by
    have := ms_linear_opB hm hnn k (64 * s ^ 2) W0 hW0 u
    unfold spec; linarith [this]
  have hU : ∀ u, meanSquare m (linear k ΔW u) ≤ (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * meanSquare nn u := fun u => by
    have := ms_linear_entry k a ΔW hΔ u; linarith
  have hGa : ∀ u, meanSquare m (linear k G u) ≤ (nn : ℝ) ^ 2 * k ^ 2 * g ^ 2 * meanSquare nn u := fun u => by
    have := ms_linear_entry k g G hG u; linarith
  have hm0 : ∀ u : Fin nn → ℝ, 0 ≤ meanSquare nn u := meanSquare_nonneg nn
  refine ⟨(hP x).trans (mul_le_mul_of_nonneg_left hX (by positivity)), ?_, ?_, ?_⟩
  · have h3 := ms_add3 m (linear k ΔW x) (linear k ΔW (dx 0)) (linear k G (dx 0))
    have e1 := hU x
    have e2 := hU (dx 0)
    have e3 := hGa (dx 0)
    have b0 := hB 0
    have c1 : (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * meanSquare nn x ≤ (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * X :=
      mul_le_mul_of_nonneg_left hX (by positivity)
    have c2 : (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * meanSquare nn (dx 0) + (nn : ℝ) ^ 2 * k ^ 2 * g ^ 2 * meanSquare nn (dx 0)
        ≤ (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 0 := by
      have : (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * meanSquare nn (dx 0) + (nn : ℝ) ^ 2 * k ^ 2 * g ^ 2 * meanSquare nn (dx 0)
          = (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * meanSquare nn (dx 0) := by ring
      rw [this]; exact mul_le_mul_of_nonneg_left b0 (by positivity)
    show meanSquare m (fun i => linear k ΔW x i + linear k ΔW (dx 0) i + linear k G (dx 0) i) ≤ _
    linarith
  · have h3 := ms_add3 m (linear k W0 (dx 1)) (linear k G (dx 1)) (linear k W0 (dx 0))
    have e1 := hP (dx 1)
    have e2 := hGa (dx 1)
    have e3 := hP (dx 0)
    have c1 : k ^ 2 * spec s m nn * meanSquare nn (dx 1) ≤ k ^ 2 * spec s m nn * B 1 :=
      mul_le_mul_of_nonneg_left (hB 1) (by positivity)
    have c2 : (nn : ℝ) ^ 2 * k ^ 2 * g ^ 2 * meanSquare nn (dx 1) ≤ (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 1 :=
      mul_le_mul (mul_le_mul_of_nonneg_left hga (by positivity)) (hB 1) (hm0 _) (by positivity)
    have c3 : k ^ 2 * spec s m nn * meanSquare nn (dx 0) ≤ k ^ 2 * spec s m nn * B 0 :=
      mul_le_mul_of_nonneg_left (hB 0) (by positivity)
    show meanSquare m (fun i => linear k W0 (dx 1) i + linear k G (dx 1) i + linear k W0 (dx 0) i) ≤ _
    linarith
  · have h2 := ms_add2 m (linear k W0 (dx 2)) (linear k G (dx 2))
    have e1 := hP (dx 2)
    have e2 := hGa (dx 2)
    have c1 : k ^ 2 * spec s m nn * meanSquare nn (dx 2) ≤ k ^ 2 * spec s m nn * B 2 :=
      mul_le_mul_of_nonneg_left (hB 2) (by positivity)
    have c2 : (nn : ℝ) ^ 2 * k ^ 2 * g ^ 2 * meanSquare nn (dx 2) ≤ (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 2 :=
      mul_le_mul (mul_le_mul_of_nonneg_left hga (by positivity)) (hB 2) (hm0 _) (by positivity)
    have hB2 : 0 ≤ B 2 := le_trans (hm0 _) (hB 2)
    have c4 : 0 ≤ k ^ 2 * spec s m nn * B 2 := by positivity
    have c5 : 0 ≤ (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 2 := by positivity
    show meanSquare m (fun i => linear k W0 (dx 2) i + linear k G (dx 2) i) ≤ _
    linarith

/-! ### norms -/

theorem norm_local {n : ℕ} (eps : ℝ) (heps : 0 ≤ eps) (G dG x : Fin n → ℝ) (dx : Fin 3 → Fin n → ℝ)
    (γ a xl : ℝ) (hG : ∀ i, |G i| ≤ γ) (hdG : ∀ i, |dG i| ≤ a) (hxl : 0 < xl) (hx : xl ≤ meanSquare n x)
    (B : Fin 3 → ℝ) (hB : ∀ c, meanSquare n (dx c) ≤ B c) :
    meanSquare n (rmsnormGain eps G x) ≤ γ ^ 2 ∧
    ∀ c, meanSquare n (nchg eps G dG x dx c)
      ≤ 2 * γ ^ 2 * min (4 * B c / xl) 4 + (if c = 0 then 2 * a ^ 2 else 0) := by
  refine ⟨ms_rmsnormGain_le n eps heps G x γ hG, fun c => ?_⟩
  have hd : ∀ i, |(if c = 0 then dG i else 0)| ≤ (if c = 0 then a else 0) := fun i => by
    split_ifs
    · exact hdG i
    · simp
  have h := norm_change_le n eps heps G (fun j => if c = 0 then dG j else 0) x (dx c) γ (if c = 0 then a else 0) xl
    hG hd hxl hx
  have hmin : min (4 * meanSquare n (dx c) / xl) 4 ≤ min (4 * B c / xl) 4 :=
    min_le_min_right _ (div_le_div_of_nonneg_right (by linarith [hB c]) hxl.le)
  have hg2 := sq_nonneg γ
  unfold nchg
  refine h.trans ?_
  have : (if c = 0 then a else 0) ^ 2 * 2 = (if c = 0 then 2 * a ^ 2 else 0) := by split_ifs <;> ring
  nlinarith [mul_le_mul_of_nonneg_left hmin hg2]

end TensorEngine.Rules.TrainedAttn
