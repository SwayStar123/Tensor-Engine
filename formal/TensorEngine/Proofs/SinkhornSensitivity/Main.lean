/- Column-sum sensitivity of the executed Sinkhorn iteration. -/
import TensorEngine.Proofs.SinkhornSensitivity.FirstColumn
import TensorEngine.Proofs.SinkhornSensitivity.Taylor
import TensorEngine.Proofs.SinkhornSensitivity.HessianUniform
import TensorEngine.Proofs.SinkhornSensitivity.LineChoice
import TensorEngine.Proofs.SinkhornSensitivity.Iterates2

namespace TensorEngine.SinkhornSensitivity

open scoped BigOperators

/-- The second-derivative constant used in the column sensitivity estimate. -/
noncomputable def sinkM (ε H : ℝ) : ℝ :=
  sinkV ε (H + 1) + 2 * sinkSecondForce ε (H + 1)

/-- The prefactor in the column sensitivity estimate. -/
noncomputable def sinkC1 (ε H : ℝ) : ℝ :=
  max (2 * sinkR H) ((2 * sinkD ε (H + 1) + sinkM ε H / 2) /
    ((sinkFloor ε H + ε) * (1 - sinkGap ε (H + 1) / 2)))

/-- Column sums have exponentially decaying directional sensitivity. -/
theorem sinkhorn_column_sensitivity {n : ℕ} {ε H : ℝ}
    {Z E : Fin n → Fin n → ℝ} (hn : 1 ≤ n) (hε0 : 0 < ε) (hε1 : ε < 1)
    (hH : 0 ≤ H) (hZ : ∀ a b, |Z a b| ≤ H) (hE : ∀ a b, |E a b| ≤ 1)
    (K : ℕ) (hK : 1 ≤ K) (j : Fin n) :
    ∃ d, HasDerivAt (fun s => ∑ i, Ops.sinkhorn K ε
      (fun a b => Z a b + s * E a b) i j) d 0 ∧
      |d| ≤ ε * sinkC1 ε H * (1 - sinkGap ε (H + 1) / 2) ^ (K - 1) := by
  classical
  by_cases hK1 : K = 1
  · subst K
    obtain ⟨d, hd, hb⟩ := sinkhorn_one_column_sensitivity hn hε0 hε1 hZ hE j
    refine ⟨d, hd, ?_⟩
    simp only [Nat.reduceSub, pow_zero, mul_one]
    calc
      |d| ≤ 2 * ε * sinkR H := hb
      _ = ε * (2 * sinkR H) := by ring
      _ ≤ ε * sinkC1 ε H := mul_le_mul_of_nonneg_left (le_max_left _ _) hε0.le
  · obtain ⟨k, rfl⟩ : ∃ k, K = k + 2 := by
      use K - 2
      omega
    obtain ⟨B1, B2, hB⟩ := logInput_line_choice ε hε0.le Z E hE
    let Bs := fun t => logInput ε (fun a b => Z a b + t * E a b)
    have hsec : ∀ t ∈ Set.Icc (0 : ℝ) 1, ∃ v v' : ℝ,
        HasDerivAt (fun r => (potDeriv ε Bs B1 k r).2 j) v t ∧
        HasDerivAt (fun r => (potDeriv ε Bs B1 (k + 1) r).2 j) v' t ∧
        |v' - v| ≤ sinkM ε H := by
      intro t ht
      letI : Nonempty (Fin n) := Fin.pos_iff_nonempty.mp hn
      have hzt : ∀ i j, |Z i j + t * E i j| ≤ H + 1 := by
        intro i j
        calc
          |Z i j + t * E i j| ≤ |Z i j| + |t| * |E i j| := by
            simpa [abs_mul] using abs_add_le (Z i j) (t * E i j)
          _ ≤ H + 1 := by
            rw [abs_of_nonneg ht.1]
            have hm : t * |E i j| ≤ 1 := calc
              t * |E i j| ≤ 1 * |E i j| :=
                mul_le_mul_of_nonneg_right ht.2 (abs_nonneg _)
              _ ≤ 1 := by simpa using hE i j
            linarith [hZ i j]
      obtain ⟨v, v', _, hv, _, hv', _, hb⟩ :=
        potDeriv_second_uniform ε (H + 1) hε0 hε1 Z E hE B1
          (fun t i j => (hB t i j).1) (fun t i j => (hB t i j).2.2.1)
          (B2 t) t (fun i j => (hB t i j).2.1)
          (fun i j => (hB t i j).2.2.2) hzt k
      exact ⟨v.2 j, v'.2 j, by simpa [Bs] using hv j,
        by simpa [Bs] using hv' j, by simpa [sinkM] using hb j⟩
    obtain ⟨d, hd, hb⟩ := column_sensitivity_taylor hn hε0 hε1 hH hZ hE Bs B1
      rfl (fun t i j => (hB t i j).2.2.1) (fun t i j => (hB t i j).1) j k hsec
    refine ⟨d, hd, ?_⟩
    let ρ := 1 - sinkGap ε (H + 1) / 2
    have hg := sinkGap_general hε0 hε1 (by linarith : 0 ≤ H + 1)
    have hρ : 0 < ρ := by dsimp [ρ]; linarith
    have hsqrt : Real.sqrt (sinkQ ε (H + 1)) ≤ ρ := by
      rw [sinkQ]
      exact sqrt_one_sub_le _ hg.1.le hg.2
    have hpow : Real.sqrt (sinkQ ε (H + 1)) ^ k ≤ ρ ^ k :=
      pow_le_pow_left₀ (Real.sqrt_nonneg _) hsqrt k
    have hcoef : 0 ≤ ε / (sinkFloor ε H + ε) *
        (2 * sinkD ε (H + 1) + sinkM ε H / 2) := by
      have hf := sinkFloor_general hε0 hε1 hH
      have hd := sinkD_general hε0 hε1 (by linarith : 0 ≤ H + 1)
      have hm := sinkV_nonneg ε (H + 1)
        (sinkGap_general hε0 hε1 (by linarith : 0 ≤ H + 1)).1
      have hM : 0 ≤ sinkM ε H := by
        dsimp [sinkM]
        linarith [hm.1, hm.2]
      have hn : 0 ≤ 2 * sinkD ε (H + 1) + sinkM ε H / 2 := by positivity
      exact mul_nonneg (div_nonneg hε0.le (add_pos hf.1 hε0).le) hn
    calc
      |d| ≤ ε / (sinkFloor ε H + ε) *
          (2 * sinkD ε (H + 1) + sinkM ε H / 2) *
          Real.sqrt (sinkQ ε (H + 1)) ^ k := hb
      _ ≤ ε / (sinkFloor ε H + ε) *
          (2 * sinkD ε (H + 1) + sinkM ε H / 2) * ρ ^ k :=
        mul_le_mul_of_nonneg_left hpow hcoef
      _ = ε * ((2 * sinkD ε (H + 1) + sinkM ε H / 2) /
          ((sinkFloor ε H + ε) * ρ)) * ρ ^ (k + 1) := by
        field_simp [ne_of_gt hρ, ne_of_gt (add_pos (sinkFloor_general hε0 hε1 hH).1 hε0)]; ring
      _ ≤ ε * sinkC1 ε H * ρ ^ (k + 1) := by
        exact mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left (le_max_right _ _) hε0.le) (pow_nonneg hρ.le _)
      _ = ε * sinkC1 ε H * (1 - sinkGap ε (H + 1) / 2) ^ (k + 2 - 1) := by
        simp [ρ]

#print axioms sinkhorn_column_sensitivity

end TensorEngine.SinkhornSensitivity
