import TensorEngine.Proofs.VardimEpsFree.Projection
import TensorEngine.Proofs.VardimPL.FrozenGap

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] {T : ℕ}

/-- Append the nonlinear inputs in this class to its masked matrix-output row. -/
def stackedRow (S : Spec C) (c : C) (μ : ℕ → ℝ) (u : Fin T → ℝ) : Fin (T + T) → ℝ :=
  Fin.append u fun k : Fin T => if S.inputClass k = c then (S.freeze μ).rowInput u k else 0

/-- Each executed input uses the empirical scalar prefix shared by all rows. -/
def stackedAverage (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (c : C)
    (ψ : (Fin (T + T) → ℝ) → ℝ) : ℝ :=
  empiricalAverage S N (execute S N W T) c (fun u => ψ (stackedRow S c (outMoment S N W) u))

theorem stackedAverage_output_meanSq (S : Spec C) (N : C → ℕ) (W : WIdx S N → ℝ) (k : Fin T) :
    stackedAverage S N W (S.outputClass k) (fun u => u (Fin.castAdd T k) * u (Fin.castAdd T k)) =
      empMoment S N W k 2 := by
  unfold stackedAverage empiricalAverage empMoment
  refine congrArg (fun a : ℝ => a / N (S.outputClass k)) (Finset.sum_congr rfl fun i _ => ?_)
  -- The output coordinate survives the class mask.
  simp only [stackedRow, Fin.append_left, history, ite_true]
  rw [sq_abs, pow_two, outVec_apply S W k.isLt i]

private theorem stackedRow_congr (S : Spec C) (c : C) (u : Fin T → ℝ) {μ ν : ℕ → ℝ}
    (h : ∀ b < T, μ b = ν b) : stackedRow S c μ u = stackedRow S c ν u := by
  unfold stackedRow
  refine congrArg (Fin.append u) (funext fun k => ?_)
  -- Instruction k reads only scalar indices b < k < T.
  have hprefix : (fun b : Fin (k : ℕ) => μ b) = (fun b : Fin (k : ℕ) => ν b) :=
    funext fun b => h b (b.isLt.trans k.isLt)
  -- Both frozen programs read this same masked history from u.
  let row (t : Fin (k : ℕ)) : ℝ :=
    if ht : t.val < T then (if S.outputClass t = S.inputClass k then u ⟨t, ht⟩ else 0) else 0
  exact congrArg (fun v : Fin (k : ℕ) → ℝ =>
    if S.inputClass k = c then S.σ k * S.φ k v row else 0) hprefix

theorem stackedRow_projectMoments (S : Spec C) (a β γ : ℕ → ℝ) (r : ℝ)
    (h : ∀ b < T, projectMoment (a b) r (β b) = γ b) (c : C) (u : Fin T → ℝ) :
    stackedRow (S.projectMoments a r) c β u = stackedRow S c γ u := by
  -- Freezing the projected program at β feeds its projected values to S.φ.
  change stackedRow S c (fun b => projectMoment (a b) r (β b)) u = stackedRow S c γ u
  exact stackedRow_congr S c u h

variable [Fintype C] {S : Spec C} {L : ℝ} {p : ℕ}

/-- Joint PL regularity is preserved when a PL test reads the input coordinates as well. -/
private theorem stackedRow_test_pl (P : FeedbackPLProgram S T L p) (c : C)
    {ψ : (Fin (T + T) → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∃ (A : ℝ) (d : ℕ), 0 ≤ A ∧ Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      ψ (stackedRow S c
        (fun b => if hb : b < T then v (Fin.castAdd T ⟨b, hb⟩) else 0)
        (fun j => v (Fin.natAdd T j)))) A d := by
  let μ (v : Fin (T + T) → ℝ) := eg (fun b : Fin T => v (Fin.castAdd T b))
  let row (v : Fin (T + T) → ℝ) := stackedRow S c (μ v) (fun j : Fin T => v (Fin.natAdd T j))
  have hrow (j : Fin (T + T)) : LocPL (fun (_ : ℝ) v => row v j) 0 := by
    refine Fin.addCases (fun b => ?_) (fun k => ?_) j
    · simp only [row, stackedRow, Fin.append_left]
      exact LocPL.of_pl (pseudoLipschitz_coord _)
    · simp only [row, stackedRow, Fin.append_right]
      -- Keep the same horizon guard and class mask as rowInput.
      let past (v : Fin (T + T) → ℝ) (t : Fin k.val) : ℝ :=
        if ht : t.val < T then
          if S.outputClass t = S.inputClass k then v (Fin.natAdd T ⟨t.val, ht⟩) else 0
        else 0
      let args (v : Fin (T + T) → ℝ) : Fin (k.val + k.val) → ℝ :=
        Fin.append (fun b : Fin k.val => μ v b) (past v)
      have hargs (a : Fin (k.val + k.val)) : LocPL (fun (_ : ℝ) v => args v a) 0 := by
        refine Fin.addCases (fun b => ?_) (fun t => ?_) a
        · simp only [args, Fin.append_left]
          exact GenX.plx_eg_left (a := T) b
        · simp only [args, Fin.append_right, past, dif_pos (t.isLt.trans k.isLt)]
          exact LocPL.ite_const _ (LocPL.of_pl (pseudoLipschitz_coord _))
      -- Freezing supplies the left half of args and rowInput reads its right half.
      have hin : LocPL (fun (_ : ℝ) (v : Fin (T + T) → ℝ) =>
          (S.freeze (μ v)).rowInput (fun j : Fin T => v (Fin.natAdd T j)) k) 0 := by
        change LocPL (fun (_ : ℝ) v => S.σ k * S.φ k (fun b => μ v b) (past v)) 0
        simpa only [args, Fin.append_left, Fin.append_right] using
          (LocPL.comp_pl (P.input_pl k k.isLt) (F := fun a (_ : ℝ) v => args v a) hargs)
      exact LocPL.ite_const (S.inputClass k = c) hin
  -- Compose the test with the full stack and choose a nonnegative constant.
  obtain ⟨A, d, h⟩ := (LocPL.comp_pl hψ (F := fun j (_ : ℝ) v => row v j) hrow).pl_at
  exact ⟨|A|, d, abs_nonneg A, h.abs_const⟩

/-- Stacked class averages converge for the joint PL extension used in the localization argument. -/
theorem stackedAverage_cvp (P : FeedbackPLProgram S T L p) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (c : C) {ψ : (Fin (T + T) → ℝ) → ℝ} {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => stackedAverage S (n m) W c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c (fun u => ψ (stackedRow S c (S.alpha ρ) u))) := by
  let α := S.alpha ρ
  let f (μ u : Fin T → ℝ) : ℝ := ψ (stackedRow S c (Programs.eg μ) u)
  obtain ⟨A, d, hA, hf⟩ := stackedRow_test_pl P c hψ
  have hpl : Limits.PseudoLipschitz (fun v : Fin (T + T) → ℝ =>
      f (fun b => v (Fin.castAdd T b)) (fun j => v (Fin.natAdd T j))) A d := hf
  -- Zero padding cannot alter any of the scalar coordinates read by the stack.
  have hread (μ : ℕ → ℝ) (u : Fin T → ℝ) :
      f (fun b : Fin T => μ b) u = ψ (stackedRow S c μ u) := by
    unfold f
    refine congrArg ψ (stackedRow_congr S c u ?_)
    intro b hb
    rw [Programs.eg, dif_pos hb]
  let Y (N : C → ℕ) (W : WIdx S N → ℝ) :=
    empiricalAverage S N (execute (S.freeze α) N W T) c (f (fun b : Fin T => α b))
  obtain ⟨hgap, hmom⟩ := executed_frozen_gap_tendsto P ρ hρ hn
  -- The gap between the averages is bounded by the average row gap on every seed.
  have hd : CvP (fun m => law S (n m))
      (fun m W => stackedAverage (T := T) S (n m) W c ψ - Y (n m) W) 0 := by
    have hz : CvP (fun m => law S (n m)) (fun m W => rowGap S (n m) W α T c f 1) 0 :=
      rowGap_cvp P ρ hρ hn (j := T) le_rfl hgap hmom (f := f) hpl c (q := 1) le_rfl
    refine cvp_zero_of_le_on (G := fun _ => Set.univ) hz ?_ (Eventually.of_forall fun m W _ => ?_)
    · simp only [Set.compl_univ, measure_empty]
      exact tendsto_const_nhds
    · have htest : (fun u : Fin T → ℝ => ψ (stackedRow S c (outMoment S (n m) W) u)) =
          f (fun b : Fin T => outMoment S (n m) W b) :=
        (funext (hread (outMoment S (n m) W))).symm
      unfold stackedAverage Y
      rw [htest]
      unfold empiricalAverage rowGap
      simp only [pow_one]
      exact abs_avg_sub_le (fun _ => le_rfl)
  -- The frozen program supplies the limit of the comparison average.
  have hF : CvP (fun m => law S (n m)) (fun m W => Y (n m) W)
      ((S.freeze α).realLimit ρ c (f (fun b : Fin T => α b))) :=
    (netsor_master_vardim_real_pl (S.freeze α) (P.freeze_pl α) c (f (fun b : Fin T => α b))
      (pseudoLipschitz_freeze (f := f) hpl hA (fun b : Fin T => α b)) ρ hρ n hn).1
  refine ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim ?_
  rw [zero_add]
  exact congrArg (fun g => (S.freeze α).realLimit ρ c g) (funext (hread α))

end TensorEngine.VardimReal
