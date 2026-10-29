/- The hypotheses of `structRel_corner` are satisfiable at a moment vector (not shown at the limit moments), and
   `StructRel` is strictly wider than `PerpRel` pointwise (`corner_witness`).

   `cornerCfg` is `wit2Cfg` without momentum. At the moment vector with zero scores (uniform causal attention),
   f_00 = 0 and f_10 = 1: k_0 = (−½, ½) and k_1 = (½, ½) are orthogonal, ⟨x_0, k_0⟩ = −½, and w = w_2,1 − x_0 =
   (−½, ½) ⊥ k_1, so `structRel_corner` gives `StructRel c 2 1 m`; the step-2 determinant is −¼, so `PerpRel c 2 1 m`
   fails (`not_perpRel_det`). -/
import TensorEngine.Proofs.AttentionAdam.PivotTwo
import TensorEngine.Proofs.AttentionAdam.WitnessTwo

open Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open Ops

/-- `wit2Cfg` with β₁ = 0. -/
def cornerCfg : Cfg 2 2 := { wit2Cfg with adam := { witAdam with β₁ := 0 } }

lemma cornerCfg_reg : Reg cornerCfg :=
  ⟨wit2_reg.dl, by norm_num [cornerCfg, witAdam], by norm_num [cornerCfg, witAdam], by norm_num [cornerCfg, witAdam]⟩

/-- Zero scores, f_10 = 1 and every other moment 0. -/
def cornerMom (i : ℕ) : ℝ := if i = idx (.fm 1 0 : Slot 2 2) then 1 else 0

lemma cornerMom_P (t : ℕ) : attnW (S := 2) (d := 2) cornerMom t 1 1 = 1 / 2 := by
  have hs : (fun k => cornerMom (idx (.sc t 1 k : Slot 2 2))) = fun _ => 0 := funext fun k => by
    simp only [cornerMom, ite_eq_right_iff, one_ne_zero, imp_false]
    exact fun h => by simpa using idx_inj h
  rw [attnW, hs, causalSoftmaxRow_const]
  norm_num

lemma cornerMom_k (r : ℕ) (hr : r ≤ 1) : kTok cornerCfg (kapW cornerCfg cornerMom r) = ![(r : ℝ) - 1 / 2, 1 / 2] := by
  have hf : cornerMom (idx (.fm r 0 : Slot 2 2)) = r := by
    interval_cases r
    · simp only [cornerMom, ite_eq_right_iff, one_ne_zero, imp_false, Nat.cast_zero]
      exact fun h => by simpa using idx_inj h
    · simp [cornerMom]
  rw [show kTok cornerCfg (kapW cornerCfg cornerMom r) = kTok wit2Cfg (kapW wit2Cfg cornerMom r) from rfl, wit2_kap,
    hf, cornerMom_P]

/-- **The corner hypotheses hold at a moment vector, where `StructRel` holds and `PerpRel` fails.** -/
theorem corner_witness : ∃ (c : Cfg 2 2) (m : ℕ → ℝ), Reg c ∧ c.adam.β₁ = 0 ∧
    ∑ b, kTok c (kapW c m 0) b * kTok c (kapW c m 1) b = 0 ∧ ∑ b, c.x 0 b * kTok c (kapW c m 0) b ≠ 0 ∧
    (∃ γ : Fin 2 → ℝ, (∀ p', 1 ≤ p' → γ p' = 0) ∧
      ∑ b, (kTok c (attnW (d := 2) m 2 1) b - ∑ p', γ p' * kTok c (attnW (d := 2) m 2 p') b)
        * kTok c (kapW c m 1) b = 0) ∧
    StructRel c 2 1 m ∧ ¬ PerpRel c 2 1 m := by
  have h0 := cornerMom_k 0 (by norm_num)
  have h1 := cornerMom_k 1 le_rfl
  have hP : ∀ t, attnW (S := 2) (d := 2) cornerMom t 1 0 = 1 / 2 := fun t => by
    rw [attnW_1, cornerMom_P]
    norm_num
  have hw1 : kTok cornerCfg (attnW (d := 2) cornerMom 2 1) = ![1 / 2, 1 / 2] := by
    funext b
    fin_cases b <;> simp [kTok, cornerCfg, wit2Cfg, hP, cornerMom_P, Pi.single_apply]
  have hw0 : kTok cornerCfg (attnW (d := 2) cornerMom 2 0) = cornerCfg.x 0 := kTok_attnW_zero _ rfl _ _
  have h01 : ∑ b, kTok cornerCfg (kapW cornerCfg cornerMom 0) b * kTok cornerCfg (kapW cornerCfg cornerMom 1) b = 0 := by
    rw [h0, h1]
    simp [Fin.sum_univ_two]
    norm_num
  have hk : ∑ b, cornerCfg.x 0 b * kTok cornerCfg (kapW cornerCfg cornerMom 0) b ≠ 0 := by
    rw [h0]
    simp [cornerCfg, wit2Cfg, Pi.single_apply]
  set γ : Fin 2 → ℝ := ![1, 0]
  have hγ0 : ∀ p', 1 ≤ p' → γ p' = 0 := fun p' hp' => by
    fin_cases p'
    · exact absurd hp' (by decide)
    · rfl
  have hw : ∑ b, (kTok cornerCfg (attnW (d := 2) cornerMom 2 1) b
      - ∑ p', γ p' * kTok cornerCfg (attnW (d := 2) cornerMom 2 p') b) * kTok cornerCfg (kapW cornerCfg cornerMom 1) b
      = 0 := by
    simp only [Fin.sum_univ_two, γ, hw0, hw1, h1]
    simp [cornerCfg, wit2Cfg]
    norm_num
  have hdet : detTwo cornerCfg (by norm_num) cornerMom ≠ 0 := by
    rw [show detTwo cornerCfg (by norm_num) cornerMom = detTwo wit2Cfg (by norm_num) cornerMom from rfl, wit2_det,
      cornerMom_P, cornerMom_P, cornerMom_P]
    have hne : idx (.fm 0 0 : Slot 2 2) ≠ idx (.fm 1 0 : Slot 2 2) := fun h => by simpa using idx_inj h
    simp [cornerMom, hne]
  exact ⟨cornerCfg, cornerMom, cornerCfg_reg, rfl, h01, hk, ⟨γ, hγ0, hw⟩,
    structRel_corner cornerCfg_reg rfl h01 hk γ hγ0 hw, not_perpRel_det hdet⟩

end TensorEngine.Programs.AttentionAdam.Prog
