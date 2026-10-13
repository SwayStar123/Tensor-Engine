/- Lipschitz bounds of the frozen Adam row map in the initial row (area TrainingNoAtom). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.AdamFrozen

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- **Lipschitz constants of the frozen Adam row map** (sup norm), for weight vectors with ‖W_s‖₁ ≤ R:
    z_s − z_0 is a_s-Lipschitz in the initial row, and m_s is μ_s-Lipschitz and N_s is ν_s-Lipschitz, `lipSeq R η β₁ β₂ ε s = (a_s, μ_s, ν_s)`. -/
theorem fz_lip {β₁ β₂ ε η : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
    (W : ℕ → Fin d → ℝ) {R : ℝ} (hR : 0 ≤ R) (hW : ∀ s, ∑ j, |W s j| ≤ R) (x y : Fin (d + 1) → ℝ) :
    ∀ (s : ℕ) (i : Fin (d + 1)),
      |((fz β₁ β₂ ε η W s (fz0 x)).z i - x i) - ((fz β₁ β₂ ε η W s (fz0 y)).z i - y i)|
          ≤ (lipSeq R η β₁ β₂ ε s).1 * ‖x - y‖ ∧
      |(fz β₁ β₂ ε η W s (fz0 x)).m i - (fz β₁ β₂ ε η W s (fz0 y)).m i| ≤ (lipSeq R η β₁ β₂ ε s).2.1 * ‖x - y‖ ∧
      |(fz β₁ β₂ ε η W s (fz0 x)).N i - (fz β₁ β₂ ε η W s (fz0 y)).N i| ≤ (lipSeq R η β₁ β₂ ε s).2.2 * ‖x - y‖
  | 0 => fun i => by simp [fz, fz0, lipSeq]
  | s + 1 => fun i => by
      have IH := fun i => fz_lip (η := η) hβ₁ hβ₁' hβ₂ hβ₂' hε W hR hW x y s i
      obtain ⟨ha, hμ0, hν0⟩ := lipSeq_nonneg (η := η) (β₂ := β₂) hR hβ₁ hβ₁' hε s
      set a := (lipSeq R η β₁ β₂ ε s).1 with ha_def
      set μ := (lipSeq R η β₁ β₂ ε s).2.1 with hμ_def
      set ν := (lipSeq R η β₁ β₂ ε s).2.2 with hν_def
      set Δ := ‖x - y‖ with hΔ
      have hΔ0 : 0 ≤ Δ := norm_nonneg _
      set Yx := fz β₁ β₂ ε η W s (fz0 x)
      set Yy := fz β₁ β₂ ε η W s (fz0 y)
      -- the parameters move by at most (1 + a) Δ
      have hz : ‖Yx.z - Yy.z‖ ≤ (1 + a) * Δ := by
        refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun k => ?_
        have h1 : |x k - y k| ≤ Δ := by
          simpa [Real.norm_eq_abs] using norm_le_pi_norm (x - y) k
        have h2 := (IH k).1
        rw [Pi.sub_apply, Real.norm_eq_abs]
        calc |Yx.z k - Yy.z k| = |(x k - y k) + ((Yx.z k - x k) - (Yy.z k - y k))| := by congr 1; ring
          _ ≤ |x k - y k| + |(Yx.z k - x k) - (Yy.z k - y k)| := abs_add_le _ _
          _ ≤ (1 + a) * Δ := by linarith
      -- the gradients move by at most R (1 + a) Δ
      have hg : ∀ k, |Kw (W s) Yx.z k - Kw (W s) Yy.z k| ≤ R * (1 + a) * Δ := by
        intro k
        have h1 : |Kw (W s) Yx.z k - Kw (W s) Yy.z k| ≤ ‖Kw (W s) (Yx.z - Yy.z)‖ := by
          rw [← Kw_sub]
          simpa [Real.norm_eq_abs] using norm_le_pi_norm (Kw (W s) Yx.z - Kw (W s) Yy.z) k
        refine h1.trans ((Kw_norm_le _ _).trans ?_)
        calc (∑ j, |W s j|) * ‖Yx.z - Yy.z‖ ≤ R * ((1 + a) * Δ) :=
              mul_le_mul (hW s) hz (norm_nonneg _) hR
          _ = _ := by ring
      have hγ : 0 ≤ R * (1 + a) * Δ := by positivity
      -- moments
      have hm' : |(β₁ * Yx.m i + (1 - β₁) * Kw (W s) Yx.z i) - (β₁ * Yy.m i + (1 - β₁) * Kw (W s) Yy.z i)|
          ≤ (β₁ * μ + (1 - β₁) * (R * (1 + a))) * Δ := by
        have h1b : 0 ≤ 1 - β₁ := by linarith
        calc _ = |β₁ * (Yx.m i - Yy.m i) + (1 - β₁) * (Kw (W s) Yx.z i - Kw (W s) Yy.z i)| := by congr 1; ring
          _ ≤ β₁ * |Yx.m i - Yy.m i| + (1 - β₁) * |Kw (W s) Yx.z i - Kw (W s) Yy.z i| := by
              refine (abs_add_le _ _).trans (le_of_eq ?_)
              rw [abs_mul, abs_mul, abs_of_nonneg hβ₁, abs_of_nonneg h1b]
          _ ≤ β₁ * (μ * Δ) + (1 - β₁) * (R * (1 + a) * Δ) := by
              gcongr
              · exact (IH i).2.1
              · exact hg i
          _ = (β₁ * μ + (1 - β₁) * (R * (1 + a))) * Δ := by ring
      have hN' : |Real.sqrt (β₂ * Yx.N i ^ 2 + (1 - β₂) * Kw (W s) Yx.z i ^ 2)
          - Real.sqrt (β₂ * Yy.N i ^ 2 + (1 - β₂) * Kw (W s) Yy.z i ^ 2)|
          ≤ (Real.sqrt β₂ * ν + Real.sqrt (1 - β₂) * (R * (1 + a))) * Δ := by
        refine (emaN_lip_sharp hβ₂.le hβ₂'.le _ _ _ _).trans ?_
        have h1 := (IH i).2.2
        have h2 := hg i
        have hs1 := Real.sqrt_nonneg β₂
        have hs2 := Real.sqrt_nonneg (1 - β₂)
        calc _ ≤ Real.sqrt β₂ * (ν * Δ) + Real.sqrt (1 - β₂) * (R * (1 + a) * Δ) := by gcongr
          _ = _ := by ring
      -- the update
      obtain ⟨hNx, hmx⟩ := fz_region (ε := ε) (η := η) hβ₁ hβ₁' hβ₂ hβ₂' W x (s + 1) i
      obtain ⟨hNy, hmy⟩ := fz_region (ε := ε) (η := η) hβ₁ hβ₁' hβ₂ hβ₂' W y (s + 1) i
      have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le (s + 1)
      have hcoord := adamCoord_lip (m := (fz β₁ β₂ ε η W (s + 1) (fz0 x)).m i) hβ₁ hβ₁' hβ₂ hβ₂' hε s hK hNx hNy hmy
      have hc1 : 0 < 1 - β₁ ^ (s + 1) := by
        have : β₁ ^ (s + 1) < 1 := pow_lt_one₀ hβ₁ hβ₁' (Nat.succ_ne_zero s)
        linarith
      have hden : 0 < (1 - β₁ ^ (s + 1)) * ε := mul_pos hc1 hε
      refine ⟨?_, ?_, ?_⟩
      · simp only [fz, fzStep]
        have hac : |adamCoord β₁ β₂ ε s (β₁ * Yx.m i + (1 - β₁) * Kw (W s) Yx.z i)
              (Real.sqrt (β₂ * Yx.N i ^ 2 + (1 - β₂) * Kw (W s) Yx.z i ^ 2))
            - adamCoord β₁ β₂ ε s (β₁ * Yy.m i + (1 - β₁) * Kw (W s) Yy.z i)
              (Real.sqrt (β₂ * Yy.N i ^ 2 + (1 - β₂) * Kw (W s) Yy.z i ^ 2))|
            ≤ ((β₁ * μ + (1 - β₁) * (R * (1 + a))) + momK β₁ β₂ (s + 1)
                * (Real.sqrt β₂ * ν + Real.sqrt (1 - β₂) * (R * (1 + a)))) * Δ
              / ((1 - β₁ ^ (s + 1)) * ε) := by
          refine hcoord.trans ?_
          rw [div_le_div_iff_of_pos_right hden]
          have h1 : |(fz β₁ β₂ ε η W (s + 1) (fz0 x)).m i - (fz β₁ β₂ ε η W (s + 1) (fz0 y)).m i|
              ≤ (β₁ * μ + (1 - β₁) * (R * (1 + a))) * Δ := hm'
          have h2 : |(fz β₁ β₂ ε η W (s + 1) (fz0 x)).N i - (fz β₁ β₂ ε η W (s + 1) (fz0 y)).N i|
              ≤ (Real.sqrt β₂ * ν + Real.sqrt (1 - β₂) * (R * (1 + a))) * Δ := hN'
          have := mul_le_mul_of_nonneg_left h2 hK
          nlinarith
        calc _ = |((Yx.z i - x i) - (Yy.z i - y i)) - η * (adamCoord β₁ β₂ ε s
              (β₁ * Yx.m i + (1 - β₁) * Kw (W s) Yx.z i)
              (Real.sqrt (β₂ * Yx.N i ^ 2 + (1 - β₂) * Kw (W s) Yx.z i ^ 2))
              - adamCoord β₁ β₂ ε s (β₁ * Yy.m i + (1 - β₁) * Kw (W s) Yy.z i)
              (Real.sqrt (β₂ * Yy.N i ^ 2 + (1 - β₂) * Kw (W s) Yy.z i ^ 2)))| := by congr 1; ring
          _ ≤ |(Yx.z i - x i) - (Yy.z i - y i)| + |η| * |adamCoord β₁ β₂ ε s
              (β₁ * Yx.m i + (1 - β₁) * Kw (W s) Yx.z i)
              (Real.sqrt (β₂ * Yx.N i ^ 2 + (1 - β₂) * Kw (W s) Yx.z i ^ 2))
              - adamCoord β₁ β₂ ε s (β₁ * Yy.m i + (1 - β₁) * Kw (W s) Yy.z i)
              (Real.sqrt (β₂ * Yy.N i ^ 2 + (1 - β₂) * Kw (W s) Yy.z i ^ 2))| := by
              refine (abs_sub _ _).trans (le_of_eq ?_)
              rw [abs_mul]
          _ ≤ a * Δ + |η| * (((β₁ * μ + (1 - β₁) * (R * (1 + a))) + momK β₁ β₂ (s + 1)
                * (Real.sqrt β₂ * ν + Real.sqrt (1 - β₂) * (R * (1 + a)))) * Δ
                / ((1 - β₁ ^ (s + 1)) * ε)) :=
              add_le_add (IH i).1 (mul_le_mul_of_nonneg_left hac (abs_nonneg _))
          _ = _ := by
              simp only [lipSeq]
              ring
      · simp only [fz, fzStep, lipSeq]
        exact hm'
      · simp only [fz, fzStep, lipSeq]
        exact hN'

end TensorEngine.Programs.TrainNoAtom
