/- A fully instantiated `transpose_sum_program`: a residual-shaped program with moment feedback (M = 4 sources,
   N = 2^22, every source certified with m = 2^17 rows and d = 2^21 columns), two sites. -/
import TensorEngine.Proofs.TransposeBounds.SumProgram

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-- Inputs: x0 (data), the residual stream h = x0 + pad (W0 x0), x0 twice, then the cotangents (site 0's δ5 is sin
    of instruction 4's output: residual-shaped, not the exact residual backward). -/
noncomputable def witX' : InMap := fun {_} a G i =>
  if a = 0 then (if (i : ℕ) < 2 ^ 21 then 1 else 0)
  else if a = 1 then (if (i : ℕ) < 2 ^ 21 then 1 else 0) +
    (if (i : ℕ) < 2 ^ 17 then wcol G 0 i * wipn (wcol G 0) (wcol G 0) else 0)
  else if a = 2 then (if (i : ℕ) < 2 ^ 21 then 1 else 0)
  else if a = 3 then (if (i : ℕ) < 2 ^ 21 then 1 else 0)
  else if a = 4 then (if (i : ℕ) < 2 ^ 17 then wcol G 1 i * wipn (wcol G 1) (wcol G 1) else 0)
  else if a = 5 then (if (i : ℕ) < 2 ^ 17 then Real.sin (wcol G 4 i) else 0)
  else if a = 6 then (if (i : ℕ) < 2 ^ 17 then wcol G 2 i else 0)
  else if a = 7 then (if (i : ℕ) < 2 ^ 17 then wcol G 3 i * wipn (wcol G 3) (wcol G 3) else 0)
  else 0

/-- `witX'` is measurable. -/
lemma measWitX' : Meas witX' := by
  intro n a
  have hc := meas_wcol n a
  refine Measurable.of_eval fun i => ?_
  have hci : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wcol G b i := fun b => (measurable_pi_apply i).comp (hc b)
  have hip : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wipn (wcol G b) (wcol G b) := fun b => by
    unfold wipn
    exact (Finset.measurable_sum _ fun j _ =>
      (((measurable_pi_apply j).comp (hc b)).mul ((measurable_pi_apply j).comp (hc b)))).div_const _
  simp only [witX']
  split_ifs
  all_goals first
    | exact measurable_const
    | exact hci _
    | exact (hci _).mul (hip _)
    | exact (measurable_const.add ((hci _).mul (hip _)))
    | exact Real.measurable_sin.comp (hci _)

/-- Source of each instruction: forward 0–3 on sources 0–3, transposed 4–7 on sources 1, 0, 2, 3. -/
def witMat' : ℕ → Fin 4 := fun t =>
  if t = 1 ∨ t = 4 then 1 else if t = 2 ∨ t = 6 then 2 else if t = 3 ∨ t = 7 then 3 else 0

/-- Instructions 4–7 are transposed. -/
def witTr' : ℕ → Bool := fun t => decide (4 ≤ t)

/-- Site 0 = the residual-shaped pair {4, 5} (transposed uses of W1, W0); site 1 = the two readers of x0 {6, 7}. -/
def witSite : Fin 2 → Finset (Fin 8) := fun v => if v = 0 then {4, 5} else {6, 7}

/-- `transpose_sum_program` instantiated (all hypotheses discharged): M = 4 certified sources (m = 2^17, d = 2^21,
    ρ = 1/16), K = 8 instructions with moment feedback, a residual-shaped site and a shared-reader site,
    cap = 1, capS = 2, J = 2, u = 8, ε = 1/5, δ = 1/2. -/
theorem sum_witness :
    matsLaw 4 (2 ^ 22) {W | ∃ v : Fin 2, ¬ (
      (1 - (1 / 5 : ℝ)) * siteIn witMat' witTr' witX' (fun _ => 2 ^ 17) (witSite v) W
        ≤ ∑ j, siteGrad witMat' witTr' witX' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v) W j ^ 2 ∧
      ∑ j, siteGrad witMat' witTr' witX' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v) W j ^ 2
        ≤ (1 + siteRho witMat' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v) + 1 / 5)
          * siteIn witMat' witTr' witX' (fun _ => 2 ^ 17) (witSite v) W ∧
      ∀ a : ℕ, (∀ G : Fin (2 ^ 22) → Fin 8 → ℝ, ∀ k ∈ witSite v, ∃ f < 8, witMat' f = witMat' k ∧
          witTr' f = false ∧ xin witX' G f = xin witX' G a) →
        (∑ j, topV (2 ^ 21) (xin witX' (gvarsT witMat' witTr' witX' (2 ^ 22) 8 W) a) j
            * siteGrad witMat' witTr' witX' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v) W j) ^ 2
          ≤ (1 - (1 - (1 / 5 : ℝ)) / (1 + siteRho witMat' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v)))
            * (∑ j, topV (2 ^ 21) (xin witX' (gvarsT witMat' witTr' witX' (2 ^ 22) 8 W) a) j ^ 2)
            * ∑ j, siteGrad witMat' witTr' witX' (fun _ => 2 ^ 17) (2 ^ 21) (witSite v) W j ^ 2)}
      ≤ ENNReal.ofReal (1 / 2) := by
  have h := transpose_sum_program (M := 4) (N := 2 ^ 22) (K := 8) witMat' witTr' witX' measWitX'
    Finset.univ (fun _ => 2 ^ 17) (fun _ => 2 ^ 21) (fun _ _ => by norm_num)
    (fun w hw G t ht hmt htt i hi => by
      have hi' : ¬ ((i : ℕ) < 2 ^ 21) := not_lt.2 hi
      norm_num at hi'
      have h21 : ¬ ((i : ℕ) < 2097152) := by omega
      have h17 : ¬ ((i : ℕ) < 131072) := by omega
      simp only [witTr', decide_eq_false_iff_not] at htt
      interval_cases t
      all_goals simp [xin, witX', h21, h17])
    (fun w hw G t ht hmt htt i hi => by
      have hi' : ¬ ((i : ℕ) < 2 ^ 17) := not_lt.2 hi
      norm_num at hi'
      simp only [witTr', decide_eq_true_eq] at htt
      interval_cases t
      all_goals simp [xin, witX', hi'])
    1 (fun w _ => by
      revert w
      decide)
    (V := 2) witSite (fun _ => 2 ^ 21) (fun _ => by norm_num)
    (fun v k hk => by
      fin_cases v
      all_goals simp only [witSite] at hk
      all_goals simp at hk
      all_goals rcases hk with rfl | rfl
      all_goals simp [witMat', witTr'])
    (fun v => by
      fin_cases v
      all_goals simp only [witSite]
      all_goals simp [Set.InjOn, witMat'])
    (fun v s t hs ht hms hmt hts htt => by
      fin_cases v
      all_goals interval_cases s
      all_goals interval_cases t
      all_goals simp_all [consumers, witSite, witMat', witTr'])
    2 2 (fun v => by
      revert v
      decide)
    (fun v => by
      revert v
      decide)
    (by norm_num)
    (u := 8) (ε := 1 / 5) (δ := 1 / 2)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) ?_ ?_
  · exact h
  · have he : (2900 : ℝ) ≤ Real.exp 8 := by
      have h1 := Real.exp_one_gt_d9
      have h4 : Real.exp 8 = Real.exp 1 ^ 8 := by
        rw [← Real.exp_nat_mul]
        norm_num
      have h27 : (2.718 : ℝ) ^ 8 ≤ Real.exp 1 ^ 8 := pow_le_pow_left₀ (by norm_num) (by linarith) 8
      rw [h4]
      norm_num at h27
      linarith
    rw [Real.exp_neg, card_univ, Fintype.card_fin]
    norm_num
    rw [← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos 8)]
    nlinarith
  · intro v
    fin_cases v
    all_goals simp [siteRho, witSite]
    all_goals norm_num

/-- The radial hypothesis holds on site 1 at a = 0: both consumers' forward inputs (x2, x3) equal x0 as functions,
    so the radial conclusion is not vacuous. -/
theorem sum_witness_reads :
    ∀ G : Fin (2 ^ 22) → Fin 8 → ℝ, ∀ k ∈ witSite 1, ∃ f < 8, witMat' f = witMat' k ∧
      witTr' f = false ∧ xin witX' G f = xin witX' G 0 := by
  intro G k hk
  simp [witSite] at hk
  rcases hk with rfl | rfl
  · refine ⟨2, by norm_num, by simp [witMat'], by simp [witTr'], ?_⟩
    funext i
    simp [xin, witX']
  · refine ⟨3, by norm_num, by simp [witMat'], by simp [witTr'], ?_⟩
    funext i
    simp [xin, witX']

end TensorEngine.TransposeBounds
