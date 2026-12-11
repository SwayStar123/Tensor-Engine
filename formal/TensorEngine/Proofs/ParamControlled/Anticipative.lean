import TensorEngine.Proofs.ParamControlled.ExternalDefs
import TensorEngine.Proofs.ParamControlled.NoRank

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- The executed input map, including any upstream moment reads, is Θ-free before the selected use. -/
def PrefixFree (S : Set ℕ) : Prop :=
  ∀ c < e.K, c ∈ S → ∀ a ≤ c, ∀ θ n (G : Fin n → Fin a → ℝ) i,
    xin (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) G a i =
      xin (xM e.σ e.limit.φ e.limit.ψ) G a i

/-- The R3 pivot condition applies to the driven program, only for needed opposite classes. -/
def DrivenOpp (S : Set ℕ) : Prop :=
  ∀ c < e.K, c ∈ S → ∀ t < c, cls e.mat e.tr t = oppClass e.mat e.tr c →
    (e.limit.pivotStar t ≠ 0 ∨ ProbRate
      (fun n => P {ω | (e.atParam (Θ n ω)).pivot n t (W.weights n ω) ≠ 0})) ∧
    PureGrowth (e.φ t) ((fun b => e.limit.mstar b), e.center) S

/-- Degree cap for local growth in a parameter neighbourhood. -/
def DegreeAtMost {A : Type*} [NormedAddCommGroup A] {k : ℕ}
    (d : ℕ) (f : A → (Fin k → ℝ) → ℝ) (a₀ : A) : Prop :=
  ∃ δ > 0, ∃ C ≥ (0 : ℝ), ∀ a u, ‖a - a₀‖ ≤ δ → |f a u| ≤ C * (1 + ‖u‖)^d

lemma empty_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A] {k q d : ℕ}
    {f : A → (Fin k → ℝ) → ℝ} {a₀ : A} {z : (Fin k → ℝ) → Fin k → ℝ}
    (hr : LocalRegAt f a₀ z) (hg : DegreeAtMost d f a₀) (hq : q = 1 ∨ q = 2) (hd : q*d = 2) :
    Admissible ∅ q f a₀ z := by
  sorry

/-- Executed and frozen row discrepancies plus tightness on the selected prefix coordinates. -/
def DrivenStage (S : Set ℕ) (a : ℕ) : Prop :=
  (∀ b ≤ a, CvI ProbRate (fun _ => P)
    (fun n ω => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)) (e.limit.mstar b)) ∧
  RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))
    (fun n ω => e.limit.frozenRows a n (W.weights n ω)) ∧
  MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows a n (W.weights n ω))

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

/-- One mixed stage: input L² via the split, controlled-coordinate moments via the needed directions. -/
lemma driven_stage_succ (he : ExtLocal e) (hΘm : ∀ n, Measurable (Θ n)) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S ∨ ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b))
    {a : ℕ} (ha : a < e.K) (hstage : DrivenStage e W Θ S a) : DrivenStage e W Θ S (a+1) := by
  sorry

lemma driven_stage (he : ExtLocal e) (hΘm : ∀ n, Measurable (Θ n)) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S ∨ ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b)) :
    ∀ a ≤ e.K, DrivenStage e W Θ S a := by
  intro a ha
  induction a with
  | zero => exact driven_stage_zero e W Θ he hΘ S
  | succ a ih =>
    exact driven_stage_succ e W Θ he hΘm hΘ S hS hf hi hm ha (ih (Nat.le_of_succ_le ha))

lemma driven_test_readout (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (h : DrivenStage e W Θ S e.K) (f : e.Test)
    (hf : Admissible S 1 f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K)) :
    CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  sorry

/-- P447b R3, F7(a)–(b): anticipative Θ only for a Θ-free executed prefix; rank only in condition (ii). -/
theorem driven_mixed_master (he : ExtLocal e) (hΘm : ∀ n, Measurable (Θ n))
    (hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S ∨ ∀ n, IndepFun (Θ n) (W.weights n) P)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b)) :
    DrivenStage e W Θ S e.K ∧ ∀ f : e.Test,
      Admissible S 1 f ((fun b => e.limit.mstar b), e.center) (e.limit.row e.K) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) :=
  let h := driven_stage e W Θ he hΘm hΘ S hS hf hi hm e.K le_rfl
  ⟨h, driven_test_readout e W Θ he hΘ S h⟩

/-- P447b standalone empty-S R3 (also Prop 1.9(3)); no independence or rank assumption. -/
theorem linQuad_master (he : ExtLocal e) (hΘm : ∀ n, Measurable (Θ n))
    (hΘ : ParamCvI ProbRate P Θ e.center)
    (hi : ∀ a < e.K, DegreeAtMost 1 (e.φ a) ((fun b => e.limit.mstar b), e.center))
    (hm : ∀ b ≤ e.K, DegreeAtMost 2 (e.ψ b) ((fun c => e.limit.mstar c), e.center)) :
    DrivenStage e W Θ ∅ e.K ∧ ∀ f : e.Test, e.LocalTest f →
      DegreeAtMost 2 f ((fun b => e.limit.mstar b), e.center) →
      CvI ProbRate (fun _ => P) (fun n ω => e.average f (Θ n ω) n (W.weights n ω)) (e.expect f) := by
  have h := driven_mixed_master e W Θ he hΘm hΘ ∅
    (fun _ _ hc => False.elim hc) (Or.inl (fun _ _ hc => False.elim hc))
    (fun a ha => empty_admissible (he.inputs a ha) (hi a ha) (Or.inr rfl) rfl)
    (fun b hb => empty_admissible (he.moments b hb) (hm b hb) (Or.inl rfl) rfl)
  exact ⟨h.1, fun f hf hd => h.2 f (empty_admissible hf hd (Or.inl rfl) rfl)⟩

#print axioms linQuad_master
#print axioms driven_mixed_master

end TensorEngine.Programs.GenX.ParamControlled
