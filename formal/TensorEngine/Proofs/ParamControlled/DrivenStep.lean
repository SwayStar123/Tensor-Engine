-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- The empty prefix, with a parameter-only initial moment. -/
lemma driven_stage_zero (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) :
    DrivenStage e W Θ S 0 := by
  sorry

/-- Pathwise propagation by the same matrix and orientation, valid without resampling. -/
lemma propagate_driven_input {a : ℕ} (ha : a < e.K)
    (hx : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
        ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
        xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
          (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0) :
    CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0 := by
  sorry


/-- Mean-square discrepancy of the two executed inputs on the shared width draw. -/
abbrev DrivenInputClose (a : ℕ) :=
  CvI ProbRate (fun _ => P) (fun n ω =>
    (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
      ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
      xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
        (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0

/-- The input mean-square error differs from the scalar map error by σ². -/
lemma scale_driven_input {a : ℕ} (ha : a < e.K)
    (h : CvI ProbRate (fun _ => P) (fun n ω => (∑ i,
      readError 2 (e.φ a) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center)
        (drivenRows e W Θ a) (drivenFrozen e W a) n ω i) / n) 0) :
    DrivenInputClose e W Θ a := by
  sorry

lemma driven_input_close (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {S : Set ℕ} {a : ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hi : Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)) :
    DrivenInputClose e W Θ a :=
  scale_driven_input e W Θ ha (driven_raw_input_close e W Θ he hΘ ha h hi)

/-- Combine old-prefix and last-coordinate estimates using the finite sup norm. -/
lemma driven_grow_close {a : ℕ} {S : Set ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hlast : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0) :
    RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)) := by
  sorry

/-- Exact resampling of the parameter-free selected prefix supplies the new tight coordinate. -/
lemma driven_grow_tight (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hf : PrefixFree e S) (hS : DrivenOpp e W Θ S) (hx : DrivenInputClose e W Θ a) :
    MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)) := by
  sorry

/-- Use the enlarged prefix in the mixed-growth split for the next moment. -/
lemma driven_grow_moments (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hc : RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)))
    (ht : MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)))
    (hm : Admissible S 1 (e.ψ (a+1)) ((fun c => e.limit.mstar c), e.center) (e.limit.row (a+1))) :
    ∀ b ≤ a+1, CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment (a+1) b n (W.weights n ω)) (e.limit.mstar b) := by
  sorry

/-- One mixed stage: input L² via the split, controlled-coordinate moments via the needed directions. -/
lemma driven_stage_succ (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b))
    {a : ℕ} (ha : a < e.K) (hstage : DrivenStage e W Θ S a) : DrivenStage e W Θ S (a+1) := by
  have hx := driven_input_close e W Θ he hΘ ha hstage (hi a ha)
  have hc := driven_grow_close e W Θ ha hstage (propagate_driven_input e W Θ ha hx)
  have ht := driven_grow_tight e W Θ he hΘ ha hstage hf hS hx
  exact ⟨driven_grow_moments e W Θ he hΘ ha hstage hc ht (hm (a+1) ha), hc, ht⟩

end TensorEngine.Programs.GenX.ParamControlled
