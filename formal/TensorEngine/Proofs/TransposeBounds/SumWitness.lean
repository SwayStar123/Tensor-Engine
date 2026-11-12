/- A two-source witness for the executed sum bound, with moment feedback in both transposed inputs.
   All hypotheses of `transpose_sum_program` are discharged at explicit rectangular dimensions. -/
import TensorEngine.Proofs.TransposeBounds.Sum

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-- Equal forward inputs, followed by two supported inputs with moment feedback. -/
def sumWitX : InMap := fun {_} a G i =>
  if a = 0 ∨ a = 1 then (if (i : ℕ) < 2 ^ 19 then 1 else 0)
  else if a = 2 then
    (if (i : ℕ) < 2 ^ 15 then wcol G 0 i * wipn (wcol G 0) (wcol G 0) else 0)
  else if a = 3 then
    (if (i : ℕ) < 2 ^ 15 then Real.sin (wcol G 1 i) * wipn (wcol G 2) (wcol G 2) else 0)
  else 0

lemma measSumWitX : Meas sumWitX := by
  intro n a
  have hc := meas_wcol n a
  refine Measurable.of_eval fun i => ?_
  have hci : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wcol G b i :=
    fun b => (measurable_pi_apply i).comp (hc b)
  have hip : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wipn (wcol G b) (wcol G b) := fun b => by
    unfold wipn
    exact (Finset.measurable_sum _ fun j _ =>
      (((measurable_pi_apply j).comp (hc b)).mul ((measurable_pi_apply j).comp (hc b)))).div_const _
  simp only [sumWitX]
  split_ifs
  all_goals first
    | exact measurable_const
    | exact (hci _).mul (hip _)
    | exact (Real.measurable_sin.comp (hci _)).mul (hip _)

def sumWitMat : ℕ → Fin 2 := fun t => if t = 1 ∨ t = 3 then 1 else 0

def sumWitTr : ℕ → Bool := fun t => decide (t = 2 ∨ t = 3)

/-- Two certified sources, one forward and one transposed use each, and one site summing the transposed uses.
    Here N = 2^20, m = 2^15, d = 2^19, R = 1/8, cap = 1, capS = J = 2, u = 7, ε = δ = 1/2. -/
theorem sum_program_witness :
    matsLaw 2 (2 ^ 20) {W | ∃ _v : Fin 1, ¬ (
      (1 - (1 / 2 : ℝ)) *
          siteIn sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) ({2, 3} : Finset (Fin 4)) W
        ≤ ∑ j, siteGrad sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) (2 ^ 19)
          ({2, 3} : Finset (Fin 4)) W j ^ 2 ∧
      (∑ j, siteGrad sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) (2 ^ 19)
          ({2, 3} : Finset (Fin 4)) W j ^ 2)
        ≤ (1 + (1 / 8 : ℝ) + 1 / 2) *
          siteIn sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) ({2, 3} : Finset (Fin 4)) W ∧
      (∑ j, topV (2 ^ 19) (xin sumWitX (gvarsT sumWitMat sumWitTr sumWitX (2 ^ 20) 4 W) 0) j *
          siteGrad sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) (2 ^ 19)
            ({2, 3} : Finset (Fin 4)) W j) ^ 2
        ≤ (1 - (1 - (1 / 2 : ℝ)) / (1 + 1 / 8)) *
          (∑ j, topV (2 ^ 19) (xin sumWitX (gvarsT sumWitMat sumWitTr sumWitX (2 ^ 20) 4 W) 0) j ^ 2) *
          ∑ j, siteGrad sumWitMat sumWitTr sumWitX (fun _ => 2 ^ 15) (2 ^ 19)
            ({2, 3} : Finset (Fin 4)) W j ^ 2)}
      ≤ ENNReal.ofReal (1 / 2) := by
  have hRho : siteRho sumWitMat (fun _ => 2 ^ 15) (2 ^ 19) ({2, 3} : Finset (Fin 4)) = (1 / 8 : ℝ) := by
    norm_num [siteRho]
  have h := transpose_sum_program (M := 2) (N := 2 ^ 20) (K := 4)
    sumWitMat sumWitTr sumWitX measSumWitX univ (fun _ => 2 ^ 15) (fun _ => 2 ^ 19)
    (fun w hw G t ht hmt htt i hi => by
      simp only [sumWitTr, decide_eq_false_iff_not] at htt
      have h01 : t = 0 ∨ t = 1 := by omega
      have hi' : ¬ ((i : ℕ) < 2 ^ 19) := not_lt.2 hi
      norm_num at hi'
      rcases h01 with rfl | rfl
      · simp [xin, sumWitX, hi']
      · simp [xin, sumWitX, hi'])
    (fun w hw G t ht hmt htt i hi => by
      simp only [sumWitTr, decide_eq_true_eq] at htt
      have hi' : ¬ ((i : ℕ) < 2 ^ 15) := not_lt.2 hi
      norm_num at hi'
      rcases htt with rfl | rfl
      · simp [xin, sumWitX, hi']
      · simp [xin, sumWitX, hi'])
    1 (by decide) (V := 1) (fun _ => ({2, 3} : Finset (Fin 4))) (fun _ => 2 ^ 19) (fun _ => 0)
    (fun _ => by norm_num)
    (fun _ => by decide)
    (fun _ => by decide)
    (fun v s t hs ht hms hmt hts htt => by
      simp only [sumWitTr, decide_eq_false_iff_not] at hts
      simp only [sumWitTr, decide_eq_true_eq] at htt
      omega)
    (fun v G k hk => by
      have hk' : k = (2 : Fin 4) ∨ k = (3 : Fin 4) := by
        simpa only [mem_insert, mem_singleton] using hk
      rcases hk' with rfl | rfl
      · exact ⟨0, mem_image.2 ⟨2, by decide, by decide⟩, by decide, rfl⟩
      · refine ⟨1, mem_image.2 ⟨3, by decide, by decide⟩, by decide, ?_⟩
        funext i
        simp [xin, sumWitX])
    2 2 (fun _ => by decide) (fun _ => by decide) (by norm_num)
    (u := 7) (ε := 1 / 2) (δ := 1 / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_ ?_
  · simpa only [hRho] using h
  · have he : (1000 : ℝ) ≤ Real.exp 7 := by
      have h1 := Real.exp_one_gt_d9
      have h4 : Real.exp 7 = Real.exp 1 ^ 7 := by
        rw [← Real.exp_nat_mul]
        norm_num
      have h27 : (2.7 : ℝ) ^ 7 ≤ Real.exp 1 ^ 7 := pow_le_pow_left₀ (by norm_num) (by linarith) 7
      rw [h4]
      norm_num at h27
      linarith
    -- The union-bound coefficient is 2 * (4 * 9) + 1 * (4 * 81) = 396.
    have hcount : ((univ : Finset (Fin 2)).card : ℝ) * (4 * 9 ^ (1 : ℕ)) +
        (1 : ℕ) * (4 * 9 ^ (2 : ℕ)) = (396 : ℝ) := by norm_num
    rw [hcount, Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos 7)]
    nlinarith
  · intro v
    rw [hRho]
    norm_num

end TensorEngine.TransposeBounds
