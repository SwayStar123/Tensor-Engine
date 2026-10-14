/- Non-vacuity witness, part 2: a concrete network on a growing ray. Width axis "width" with rate 1; sizes
   d0 = 1, n1 = n2 = ⌈N⌉ + 1, n3 = 1 (so Θ(N) hidden widths); independent standard Gaussian init matrices
   (W0_1 = Z1, W0_2 = N^(-1/2) Z2, W0_3 = N^(-1) Z3, the engine's init scales), input 1, biases at their initial value 0,
   and a trivial training history (every grown part and step is zero: the update is Adam's with learning rate 0).
   `witness_natural` discharges every hypothesis of `mlp2_relu_adam_trained_natural`, so the theorem has instances
   (non-degenerate Gaussian init, widths growing like N), though with a trivial training history. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.Theta
import TensorEngine.Proofs.TrainedRules.WitnessSpace
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp TensorEngine.Rules

/-! ### sizes, ray -/

def d0 : ℝ → ℕ := fun _ => 1
noncomputable def n1 : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
noncomputable def n2 : ℝ → ℕ := n1
def n3 : ℝ → ℕ := fun _ => 1

/-- The ray: one axis, "width", growing like N. -/
def A : Finset String := {"width"}
def r : String → ℝ := fun _ => 1

theorem val_width (q : ℚ) : val A r (Mlp2.width q) = q := by
  simp [val, A, r, Mlp2.width, Exp.get]

theorem theta_n1 : ThetaSize A r n1 (Mlp2.width 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_width]
  simp only [Rat.cast_one, Real.rpow_one, n1, Nat.cast_add, Nat.cast_one, one_mul]
  refine ⟨?_, ?_⟩
  · linarith [Nat.le_ceil N]
  · linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]

theorem theta_d0 : ThetaSize A r d0 Exp.one :=
  ⟨1, 1, one_pos, one_pos, fun N hN => by simp [d0, val_one]⟩

theorem theta_n3 : ThetaSize A r n3 Exp.one :=
  ⟨1, 1, one_pos, one_pos, fun N hN => by simp [n3, val_one]⟩

/-! ### the probability spaces -/

abbrev Idx (N : ℝ) : Type := (Fin (n1 N) × Fin (d0 N)) ⊕ (Fin (n2 N) × Fin (n1 N)) ⊕ (Fin (n3 N) × Fin (n2 N))

/-- Independent standard Gaussians, one per entry of the three init matrices. -/
def Om (N : ℝ) : Type := Idx N → ℝ

instance (N : ℝ) : MeasurableSpace (Om N) := inferInstanceAs (MeasurableSpace (Idx N → ℝ))

noncomputable instance (N : ℝ) : MeasureSpace (Om N) := ⟨gaussPi (Idx N)⟩

instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om N)) :=
  inferInstanceAs (IsProbabilityMeasure (gaussPi (Idx N)))

def Z1 (N : ℝ) (i : Fin (n1 N)) (j : Fin (d0 N)) (ω : Om N) : ℝ := ω (Sum.inl (i, j))
def Z2 (N : ℝ) (i : Fin (n2 N)) (j : Fin (n1 N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inl (i, j)))
def Z3 (N : ℝ) (i : Fin (n3 N)) (j : Fin (n2 N)) (ω : Om N) : ℝ := ω (Sum.inr (Sum.inr (i, j)))

theorem measurable_Z1 (N : ℝ) (i j) : Measurable (Z1 N i j) := measurable_pi_apply _
theorem measurable_Z2 (N : ℝ) (i j) : Measurable (Z2 N i j) := measurable_pi_apply _
theorem measurable_Z3 (N : ℝ) (i j) : Measurable (Z3 N i j) := measurable_pi_apply _

theorem hasLaw_Z1 (N : ℝ) (i j) : HasLaw (Z1 N i j) (gaussianReal 0 1) :=
  hasLaw_coord (ι := Idx N) (Sum.inl (i, j))
theorem hasLaw_Z2 (N : ℝ) (i j) : HasLaw (Z2 N i j) (gaussianReal 0 1) :=
  hasLaw_coord (ι := Idx N) (Sum.inr (Sum.inl (i, j)))
theorem hasLaw_Z3 (N : ℝ) (i j) : HasLaw (Z3 N i j) (gaussianReal 0 1) :=
  hasLaw_coord (ι := Idx N) (Sum.inr (Sum.inr (i, j)))

theorem indep_Z1 (N : ℝ) : iIndepFun (fun q : Fin (n1 N) × Fin (d0 N) => Z1 N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (n1 N) × Fin (d0 N) => (Sum.inl q : Idx N)) (fun _ _ h => Sum.inl.inj h)
    (iIndep_coord (ι := Idx N))
theorem indep_Z2 (N : ℝ) : iIndepFun (fun q : Fin (n2 N) × Fin (n1 N) => Z2 N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (n2 N) × Fin (n1 N) => (Sum.inr (Sum.inl q) : Idx N))
    (fun _ _ h => Sum.inl.inj (Sum.inr.inj h)) (iIndep_coord (ι := Idx N))
theorem indep_Z3 (N : ℝ) : iIndepFun (fun q : Fin (n3 N) × Fin (n2 N) => Z3 N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin (n3 N) × Fin (n2 N) => (Sum.inr (Sum.inr q) : Idx N))
    (fun _ _ h => Sum.inr.inj (Sum.inr.inj h)) (iIndep_coord (ι := Idx N))

end TensorEngine.Rules.Trained.Witness
