/- The natural form of the trained theorems: the network M is ANY network whose layers' steps and grown parts are the
   executed Adam (or Muon) directions of arbitrary gradient (momentum) sequences, with Gaussian init matrices; the
   event E (the operator-norm event) is measurable; the truncation `mlp2Trunc E M` preserves "the step is Adam's /
   Muon's" (the truncated step is the same direction of the zero sequence off E, which is zero), so the hypotheses on
   the truncated network follow from those on M. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.AdamMlp
import TensorEngine.Proofs.TrainedRules.Gauss
import TensorEngine.Proofs.TrainedRules.MuonMlpBasic
import TensorEngine.Proofs.TrainedRules.Trunc

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-! ### the operator-norm event is measurable -/

section Meas

variable {m nn : ℝ → ℕ}

theorem measurableSet_gaussEv (Z : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ) (hZ : ∀ N i j, Measurable (Z N i j))
    (N : ℝ) : MeasurableSet (GaussEv Z N) := by
  let C : Set (Fin (m N) → Fin (nn N) → ℝ) :=
    {M | ∀ u : Fin (nn N) → ℝ, ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((nn N : ℝ) + m N) * ∑ j, u j ^ 2}
  have hC : IsClosed C := by
    have : C = ⋂ u : Fin (nn N) → ℝ, {M | ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((nn N : ℝ) + m N) * ∑ j, u j ^ 2} := by
      ext M; simp [C]
    rw [this]
    refine isClosed_iInter fun u => isClosed_le ?_ continuous_const
    fun_prop
  have hmeas : Measurable fun ω : Ω N => fun i j => Z N i j ω :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hZ N i j
  exact hC.measurableSet.preimage hmeas

end Meas

/-! ### the executed step directions of the zero sequence / matrix are zero -/

theorem mom1_zero (b : ℝ) (t : ℕ) : Actions.mom1 b (fun _ => 0) t = 0 := by
  induction t with
  | zero => rfl
  | succ t ih => simp [Actions.mom1, ih]

theorem mom2_zero (b : ℝ) (t : ℕ) : Actions.mom2 b (fun _ => 0) t = 0 := by
  induction t with
  | zero => rfl
  | succ t ih => simp [Actions.mom2, ih]

theorem adamDir_zero (b1 b2 ε : ℝ) (t : ℕ) : Actions.adamDir b1 b2 ε (fun _ => 0) t = 0 := by
  simp [Actions.adamDir, mom1_zero]

theorem orthogonalise_zero {m n : ℕ} (ks : ℕ) (eps : ℝ) :
    Ops.orthogonalise ks eps (fun (_ : Fin m) (_ : Fin n) => (0 : ℝ)) = fun _ _ => 0 := by
  have h := Ops.orthogonalise_eq ks eps (fun (_ : Fin m) (_ : Fin n) => (0 : ℝ))
  have hfix : ∀ {p q : ℕ} (k : ℕ),
      (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] (0 : Matrix (Fin p) (Fin q) ℝ) = 0 := fun k =>
    Function.iterate_fixed (by simp [Ops.nsStepMatrix]) k
  have h0 : (Matrix.of fun (_ : Fin m) (_ : Fin n) => (0 : ℝ)) = 0 := rfl
  simp only [h0, smul_zero] at h
  funext i j
  have h2 := congrFun (congrFun h i) j
  split_ifs at h2 with hlt
  · rw [Matrix.transpose_zero, hfix, Matrix.transpose_zero] at h2
    simpa using h2
  · rw [hfix] at h2
    simpa using h2

/-! ### truncation preserves the optimizers' step form -/

section Trunc

variable {m nn : ℝ → ℕ}

open Classical in
theorem trLayer_ΔW_apply (E : ∀ N, Set (Ω N)) (L : LinLayer Ω m nn) (N : ℝ) (ω : Ω N) :
    (trLayer E L).ΔW N ω = fun i j => if ω ∈ E N then L.ΔW N ω i j else 0 := rfl

open Classical in
theorem trLayer_G_apply (E : ∀ N, Set (Ω N)) (L : LinLayer Ω m nn) (N : ℝ) (ω : Ω N) :
    (trLayer E L).G N ω = fun i j => if ω ∈ E N then L.G N ω i j else 0 := rfl

open Classical in
theorem aesm_trunc (E : ∀ N, Set (Ω N)) (N : ℝ) (hE : MeasurableSet (E N)) {F : Ω N → ℝ}
    (hF : AEStronglyMeasurable F volume) :
    AEStronglyMeasurable (fun ω => if ω ∈ E N then F ω else 0) volume := by
  have := hF.indicator hE
  refine this.congr (Filter.Eventually.of_forall fun ω => ?_)
  simp [Set.indicator_apply]

/-- Truncating a layer whose step is Adam's keeps it Adam's (the zero gradient sequence off E). -/
theorem adamLayer_trLayer (E : ∀ N, Set (Ω N)) (hE : ∀ N, MeasurableSet (E N)) {L : LinLayer Ω m nn} {μ gr : Exp}
    (h : AdamLayer L A r μ gr) : AdamLayer (trLayer E L) A r μ gr := by
  classical
  obtain ⟨b1, b2, ε, g, t, η, ηm, hb1, hb12, hb2, hε, ht, hη, hΔ, hG, hΔm, hGm, hmu, hgr⟩ := h
  refine ⟨b1, b2, ε, fun N ω i j s => if ω ∈ E N then g N ω i j s else 0, t, η, ηm, hb1, hb12, hb2, hε, ht, hη,
    fun N ω i j => ?_, fun N ω i j => ?_, fun N i j => ?_, fun N i j => ?_, hmu, hgr⟩
  · by_cases hω : ω ∈ E N
    · simp [trLayer, hω, hΔ N ω i j]
    · have : (fun s => if ω ∈ E N then g N ω i j s else 0) = fun _ => 0 := by funext s; simp [hω]
      simp [trLayer, hω, this, adamDir_zero]
  · by_cases hω : ω ∈ E N
    · simp [trLayer, hω, hG N ω i j]
    · have : (fun s => if ω ∈ E N then g N ω i j s else 0) = fun _ => 0 := by funext s; simp [hω]
      simp [trLayer, hω, this, adamDir_zero]
  · exact aesm_trunc E N (hE N) (hΔm N i j)
  · exact aesm_trunc E N (hE N) (hGm N i j)

/-- Truncating a layer whose step is Muon's keeps it Muon's (the zero matrix off E, whose orthogonalisation is 0). -/
theorem muonLayer_trLayer (E : ∀ N, Set (Ω N)) (hE : ∀ N, MeasurableSet (E N)) {L : LinLayer Ω m nn} {μ gr : Exp}
    (h : MuonLayer L A r μ gr) : MuonLayer (trLayer E L) A r μ gr := by
  classical
  obtain ⟨ks, eps, d, t, η, ηm, heps, ht, hη, hΔ, hG, hΔm, hGm, hmu, hgr⟩ := h
  refine ⟨ks, eps, fun N ω s => if ω ∈ E N then d N ω s else fun _ _ => 0, t, η, ηm, heps, ht, hη,
    fun N ω i j => ?_, fun N ω i j => ?_, fun N i j => ?_, fun N i j => ?_, hmu, hgr⟩
  · by_cases hω : ω ∈ E N
    · simp [trLayer, hω, hΔ N ω i j]
    · simp [trLayer, hω, orthogonalise_zero]
  · by_cases hω : ω ∈ E N
    · simp [trLayer, hω, hG N ω i j]
    · simp [trLayer, hω, orthogonalise_zero]
  · exact aesm_trunc E N (hE N) (hΔm N i j)
  · exact aesm_trunc E N (hE N) (hGm N i j)

end Trunc

end TensorEngine.Rules.Trained
