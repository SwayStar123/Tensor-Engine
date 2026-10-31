/- Non-vacuity of `netsor_mlp_t_steps_rate`: for one step (T = 1) of the linear MLP every limit pivot is at least
   lam = min(1, |y|, |η y|), every entry of θ* is bounded by Θ, and the limit output is f*_1 = 3 η y (the hypothesis and
   limit conjuncts of `netsor_mlp_t_steps_rate_witness`, from the closed forms of `TrainWitnessRows`). -/
import TensorEngine.Proofs.RatesGeneral.Defs
import TensorEngine.Proofs.RatesGeneral.TrainWitnessRows

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.RatesGen

open Programs.GenX
open Programs (cls oppClass cholRec eg sg stdPi)

/-! ### The bounds and the witness -/

section Witness

variable {y η : ℝ} {u : ℕ} {θ : ParG u}

lemma pg_fin {k : ℕ} (θ : ParG k) (q : Fin 5) (s t : Fin k) : pg θ q s t = θ s t q := by
  simp [pg]

/-- The stated bound on the entries of the limit parameters. -/
def thetaV (y η : ℝ) : ℝ := max 1 (max |y| (max |y|⁻¹ (max (3 * |η * y|) (y ^ 2 * |1 - 3 * η|))))

/-- Every entry of the limit parameters is bounded by the stated Θ. -/
lemma entry_bound (G : Good y η u θ) (q : Fin 5) {s t : ℕ} (hs : s < u) (ht : t < u) :
    |pg θ q s t| ≤ thetaV y η := by
  have h1 : 1 ≤ thetaV y η := le_max_left _ _
  have h2 : |y| ≤ thetaV y η := (le_max_left _ _).trans (le_max_right _ _)
  have h3 : |y|⁻¹ ≤ thetaV y η := (le_max_left _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
  have h4 : 3 * |η * y| ≤ thetaV y η :=
    (le_max_left _ _).trans ((le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _)))
  have h5 : y ^ 2 * |1 - 3 * η| ≤ thetaV y η :=
    (le_max_right _ _).trans ((le_max_right _ _).trans ((le_max_right _ _).trans (le_max_right _ _)))
  have h6 : |η * y| ≤ thetaV y η := (by linarith [abs_nonneg (η * y)] : |η * y| ≤ 3 * |η * y|).trans h4
  have h0 : (0 : ℝ) ≤ thetaV y η := by linarith
  fin_cases q
  · show |pg θ 0 s t| ≤ _
    rw [G.L s t hs ht]
    unfold lL pivV
    split_ifs <;> simp only [abs_abs, abs_one, abs_zero] <;> assumption
  · show |pg θ 1 s t| ≤ _
    rw [G.h s t hs ht, abs_zero]
    exact h0
  · show |pg θ 2 s t| ≤ _
    rw [G.c s t hs ht]
    unfold lC
    split_ifs
    · rw [abs_neg, abs_mul, abs_abs, ← abs_mul]
      exact h6
    · simpa using h0
  · show |pg θ 3 s t| ≤ _
    rw [G.lam s t hs ht]
    unfold lD lamV
    split_ifs <;> simp only [abs_inv, abs_abs, abs_one, abs_zero] <;> assumption
  · show |pg θ 4 s t| ≤ _
    rw [G.mom s t hs ht]
    unfold lM momV
    split_ifs
    · simpa using h1
    · rw [mul_assoc, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3)]
      exact h4
    · rw [abs_mul, abs_of_nonneg (sq_nonneg y)]
      exact h5
    all_goals simpa using h0

end Witness

/-- Non-vacuity of `netsor_mlp_t_steps_rate`: one step of the linear MLP has every limit pivot at least lam, every
    entry of θ* bounded by Θ, and the limit output f*_1 = 3 η y (the pivot and limit conjuncts of the claim). -/
theorem netsor_mlp_t_steps_rate_witness_hyps : ∀ (y η : ℝ), y ≠ 0 → η ≠ 0 →
    let act : ℝ → ℝ := fun x => x
    let dact : ℝ → ℝ := fun _ => 1
    let dl : ℝ → ℝ := fun f => f - y
    let T : ℕ := 1
    let lam : ℝ := min 1 (min |y| |η * y|)
    (∀ u < Programs.GenX.tK T, lam ≤ Programs.cholRec (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
        (Programs.GenX.gramG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) u
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) u)) u u) ∧
    (∀ s t q, |Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
        (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
        (Programs.GenX.tK T) s t q| ≤ max 1 (max |y| (max |y|⁻¹ (max (3 * |η * y|) (y ^ 2 * |1 - 3 * η|))))) ∧
    (let t : ℕ := 1
     ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
            (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg (Programs.GenX.thetaStarG
              (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T)
              (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) (Programs.GenX.outIdx T t)) 4 c c)
            (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
              (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t)
              (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
                (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
                (Programs.GenX.outIdx T t)) ξ)
          ∂(Programs.stdPi (Programs.GenX.outIdx T t)) = 3 * η * y) := by
  intro y η hy _ act dact dl T lam
  refine ⟨fun u hu => ?_, fun s t q => ?_, ?_⟩
  · have hu12 : u < 12 := hu
    have key : min 1 (min |y| |η * y|) ≤ pivV y η u := by
      unfold pivV
      split_ifs
      · exact (min_le_right _ _).trans (min_le_left _ _)
      · exact (min_le_right _ _).trans (min_le_right _ _)
      · exact min_le_left _ _
    exact key.trans_eq (pivot_val (good_th hy u hu12.le) hu12).symm
  · have h := entry_bound (good_th (η := η) hy 12 le_rfl) q s.isLt t.isLt
    rw [pg_fin (Th y η 12) q s t] at h
    exact h
  · have h := mom_val hy (good_th (η := η) hy 9 (by norm_num)) (by norm_num)
    have e : momV y η 9 = 3 * η * y := by simp [momV]
    exact h.trans e

/-- The witness's pivots in the `PivotOK` form of the training claim (hypothesis (ii) of `netsor_mlp_t_steps_rate`). -/
theorem netsor_mlp_t_steps_rate_witness_pivotOK : ∀ (y η : ℝ), y ≠ 0 → η ≠ 0 →
    let act : ℝ → ℝ := fun x => x
    let dact : ℝ → ℝ := fun _ => 1
    let dl : ℝ → ℝ := fun f => f - y
    let T : ℕ := 1
    let lam : ℝ := min 1 (min |y| |η * y|)
    ∀ u < Programs.GenX.tK T, PivotOK lam
      (Programs.cholRec (Programs.cls (Programs.GenX.tMat T) (Programs.GenX.tTr T))
        (Programs.GenX.gramG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
          (Programs.GenX.tPhi act dact dl η T) u
          (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) u)) u u)
      (Programs.usedLater (Programs.GenX.tMat T) (Programs.GenX.tK T) u) := by
  intro y η hy hη act dact dl T lam u hu
  have h := (netsor_mlp_t_steps_rate_witness_hyps y η hy hη).1 u hu
  exact ⟨fun _ => h, Or.inr h⟩

end TensorEngine.RatesGen
