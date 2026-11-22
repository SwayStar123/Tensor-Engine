import TensorEngine.Proofs.TP4Class.Analytic.Trajectory
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Soundness.Defs
import Mathlib.Probability.ProductMeasure

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open MeasureTheory Filter Programs
open scoped Topology

variable {k d : ℕ}

def drawLaw (k d n : ℕ) : Measure (Draw k d n) :=
  (Limits.weightLaw n (d + 1)).prod (matsLaw k n)

instance (k d n : ℕ) : IsProbabilityMeasure (drawLaw k d n) := by
  unfold drawLaw Limits.weightLaw matsLaw
  infer_instance

abbrev Samples (k d : ℕ) := (n : ℕ) → Draw k d n

def widthLaw (k d : ℕ) : Measure (Samples k d) := Measure.infinitePi (drawLaw k d)

abbrev Statistic (k d : ℕ) := (n : ℕ) → Draw k d n → ℝ

/-- The eventual width can depend on the whole realization [MP:20–22]. -/
def AtLimit (s : Statistic k d) (a : ℝ) : Prop :=
  ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => s n (z n)) atTop (𝓝 a)

def Upper (s : Statistic k d) (e : ℝ := 0) : Prop :=
  ∃ B : ℝ, 0 < B ∧ ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, |s n (z n)| ≤ B * widthScale n e

def Lower (s : Statistic k d) (e : ℝ := 0) : Prop :=
  ∃ A : ℝ, 0 < A ∧ ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, A * widthScale n e ≤ |s n (z n)|

def ExactOrder (s : Statistic k d) (e : ℝ := 0) : Prop := Upper s e ∧ Lower s e

/-- A pathwise bound even permits a constant depending on the initial logit history [MP:42–45]. -/
def StarUpper (s : Statistic k d) : Prop :=
  ∀ᵐ z ∂widthLaw k d, ∃ B : ℝ, ∀ᶠ n in atTop, |s n (z n)| ≤ B

def StarLower (s : Statistic k d) : Prop :=
  ∀ᵐ z ∂widthLaw k d, ∃ A : ℝ, 0 < A ∧ ∀ᶠ n in atTop, A ≤ |s n (z n)|

structure Network (k d : ℕ) where
  param : AbcParam (k + 1)
  act : ℝ → ℝ

inductive Feature where
  | pre
  | post

variable (N : Network k d)

def state (u : Routine d) {n : ℕ} (t : ℕ) (z : Draw k d n) :=
  trajectory N.param N.act u z t

def logits (u : Routine d) (t : ℕ) (ξ : Input d) : Statistic k d :=
  fun _ z => (state N u t z).f N.act ξ

def initialLogit (ξ : Input d) : Statistic k d :=
  fun _ z => (initialize N.param z).f N.act ξ

def vector (kind : Feature) (w : Weights k d n) (l : Layer k) (ξ : Input d) : Fin n → ℝ :=
  match kind with
  | .pre => w.h N.act ξ l
  | .post => w.x N.act ξ l

def change (kind : Feature) (u : Routine d) (t : ℕ) (l : Layer k) (ξ : Input d)
    {n : ℕ} (z : Draw k d n) : Fin n → ℝ :=
  vector N kind (state N u t z) l ξ - vector N kind (initialize N.param z) l ξ

def gramChange (kind : Feature) (u : Routine d) (t : ℕ) (l : Layer k) (ξ ζ : Input d) :
    Statistic k d := fun n z =>
  let atState := fun (w : Weights k d n) => Training.gram (vector N kind w l ξ) (vector N kind w l ζ)
  atState (state N u t z) - atState (initialize N.param z)

def InitialStable : Prop :=
  ∀ ξ : Input d, ξ ≠ 0 →
    (∀ kind l, ExactOrder (fun _ z => Soundness.rms (vector N kind (initialize N.param z) l ξ))) ∧
    (∃ B : ℝ, ∀ᶠ n in atTop,
      Integrable (fun z => (initialLogit N ξ n z) ^ 2) (drawLaw k d n) ∧
      (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) ≤ B)

def Stable : Prop :=
  InitialStable N ∧ ∀ (u : Routine d) t ξ,
    (∀ kind l, StarUpper (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
    StarUpper (logits N u t ξ)

def Trivial : Prop := ∀ (u : Routine d) t ξ,
  AtLimit (fun n z => logits N u t ξ n z - initialLogit N ξ n z) 0

def Nontrivial : Prop := ¬ Trivial N

inductive Observable where
  | displacement
  | kernel

def Moves (kind : Feature) (o : Observable) (l : Layer k) : Prop :=
  ∃ (u : Routine d) t, 0 < t ∧ match o with
    | .displacement => ∃ ξ, StarLower (fun _ z => Soundness.rms (change N kind u t l ξ z))
    | .kernel => ∃ ξ ζ, StarLower (gramChange N kind u t l ξ ζ)

def Fixes (kind : Feature) (o : Observable) (l : Layer k) : Prop :=
  ∀ (u : Routine d) t, match o with
    | .displacement => ∀ ξ, AtLimit (fun _ z => Soundness.rms (change N kind u t l ξ z) ^ 2) 0
    | .kernel => ∀ ξ ζ, AtLimit (gramChange N kind u t l ξ ζ) 0

def MaximalHidden (l : Layer k) : Prop :=
  ∃ (u : Routine d) t ξ, 0 < t ∧ ExactOrder (fun _ z =>
    Soundness.rms (hiddenUpdate (initialize N.param z) (state N u t z) N.act ξ l))

def MaximalReadout (term : ∀ {n}, Weights k d n → Weights k d n → (ℝ → ℝ) → Input d → ℝ) : Prop :=
  ∃ (u : Routine d) t ξ, 0 < t ∧ ExactOrder (fun _ z =>
    term (initialize N.param z) (state N u t z) N.act ξ)

def Smooth (φ : ℝ → ℝ) : Prop :=
  Differentiable ℝ φ ∧
  ∀ g ∈ ({φ, deriv φ} : Set (ℝ → ℝ)), ∃ C m,
    Limits.PseudoLipschitz (fun v : Fin 1 → ℝ => g (v 0)) C m

end TensorEngine.TP4Class.Analytic
