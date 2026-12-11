-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeExecution
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessNormalization
import TensorEngine.Proofs.VardimReal.RealRecursionLaw

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A square witness uses the same class for inputs and outputs at all widths and ratios. -/
theorem square_stage_ratios (c : C) (S : Spec C)
    (hsource : ∀ m, S.source m = c) (htarget : ∀ m, S.target m = c)
    (ρ : C → ℝ) (hρ : ρ c ≠ 0) (k : ℕ) :
    S.stage ρ k = S.stage (fun _ => 1) k := by
  have hI (t : ℕ) : S.inputClass t = c := by cases h : S.tr t <;> simp [Spec.inputClass,h,hsource,htarget]
  have hO (t : ℕ) : S.outputClass t = c := by cases h : S.tr t <;> simp [Spec.outputClass,h,hsource,htarget]
  have hA (t : ℕ) : S.aspect ρ t = 1 := by simp [Spec.aspect,hI,hO,hρ]
  have hH (t : ℕ) : S.hatScale ρ t = 1 := by simp [Spec.hatScale,hI,hsource,hρ]
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [Spec.stage, ih, Stage.step, Stage.coefVec, hA, hH,
      show ∀ t, S.hatScale (fun _ => 1) t = 1 from fun t => one_div_one,
      show ∀ t, S.aspect (fun _ => 1) t = 1 from fun t => one_div_one]

/-- A square witness's empirical test is its coordinate average or a scalar test of that average. -/
theorem square_average_readout (c : C) (D : ℕ) (key : ℕ → ℕ) (tr : ℕ → Bool)
    (reads : ℕ → Finset ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (j : ℕ) (hj : j < D)
    (f : ℝ → ℝ) (terminal : Bool) (test : ℝ → ℝ) (n : C → ℕ)
    (hn : 0 < n c) (W : WIdx (square c D key tr reads φ j f terminal test).spec n → ℝ) :
    let P := square c D key tr reads φ j f terminal test
    let S := P.spec
    let mean := (∑ i : Fin (n c), f (execute S n W D ⟨j,hj⟩ i))/n c
    P.average n W = if terminal then test mean else mean := by
  let P := square c D key tr reads φ j f terminal test
  let S := P.spec
  let G := execute S n W D
  let H (i : Fin (n c)) := f (G ⟨j,hj⟩ i)
  change P.average n W = if terminal then test ((∑ i,H i)/n c) else (∑ i,H i)/n c
  cases ht : terminal
  · simp only [Bool.false_eq_true,if_false]
    unfold Program.average ProgramsModes.classAverage
    change (∑ i : Fin (n c), P.test (ProgramsModes.classRows S (D+1) c n W i))/n c = _
    congr 1
    refine sum_congr rfl fun i _ => ?_
    have hj' : j < D+1 := hj.trans (Nat.lt_succ_self _)
    simp only [ProgramsModes.classRows,P,square,ht,Bool.false_eq_true,if_false,readAt,
      dif_pos hj',Fin.append_right,history]
    have ho : S.outputClass j = c := by unfold Spec.outputClass; split <;> rfl
    rw [if_pos ho]
    simp only [H,G,execute_at]
  · simp only [if_true]
    have ho : S.outputClass j = c := by unfold Spec.outputClass; split <;> rfl
    have hM : outMoment S n W D = (∑ i,H i)/n c := by
      rw [outMoment_eq]
      congr 1
      refine sum_congr rfl fun i _ => ?_
      simp only [S,P,square,ht,Bool.true_and,decide_true,if_true,readAt,dif_pos hj,history,
        if_pos ho,H,G]
      simp [Spec.outputClass]
    unfold Program.average ProgramsModes.classAverage
    change (∑ i : Fin (n c), P.test (ProgramsModes.classRows S (D+1) c n W i))/n c = _
    have hn₀ : (n c : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    simp only [P,square,ht,if_true,ProgramsModes.classRows,Fin.append_left,Fin.val_last,hM,
      sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,mul_div_cancel_left₀ _ hn₀]

/-- A row test that reads a prefix has exactly the corresponding prefix expectation. -/
theorem square_realLimit_prefix (S : Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}
    (hS : PLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (c : C) {k : ℕ} (hk : k ≤ T)
    (f : ℝ → ℝ) (hf : Continuous f) (i : Fin k) :
    S.realLimit ρ c (fun u => f (u (Fin.castLE hk i))) =
      S.realLimit ρ c (fun u => f (u i)) := by
  let H (h : ℕ → ℝ) := f (if S.outputClass i = c then S.row (S.stage ρ k).coef h k i else 0)
  obtain ⟨K,e,hPL⟩ := S.exists_prefixPL_row hS (S.stage ρ k).coef hk i
  have hH (h h' : ℕ → ℝ) (hh : ∀ j < k, h j = h' j) : H h = H h' := by
    unfold H
    rw [S.row_congr (a' := (S.stage ρ k).coef) (h' := h') (fun _ _ _ => rfl) hh]
  have hHm : AEStronglyMeasurable (fun h : EuclideanSpace ℝ (Fin k) => H (padHats h))
      (multivariateGaussian 0 ((S.stage ρ k).hatCov k)) := by
    unfold H
    split
    · exact (hf.comp (hPL.continuous k)).aestronglyMeasurable
    · exact aestronglyMeasurable_const
  have he := S.expect_stage_of_le ρ hS hρ hk H hH hHm
  change _ = (S.stage ρ k).expect k H
  rw [← he]
  unfold Spec.realLimit Stage.expect
  refine integral_congr_ae (ae_of_all _ fun h => ?_)
  unfold H Spec.realRow
  simp only [Fin.val_castLE,S.row_castLE _ _ hk]
  rw [S.row_congr (a' := (S.stage ρ k).coef) (h' := padHats h)
    (fun j hj i => S.stage_coef_of_le ρ hk hj i) (fun _ _ => rfl)]

end TensorEngine.VardimReal.BetaStar
