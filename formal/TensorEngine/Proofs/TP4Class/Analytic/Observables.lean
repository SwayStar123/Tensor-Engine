import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.TP4Class.Analytic.Trajectory
import TensorEngine.Soundness.Defs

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
  fun _ z => (initWeights N.param z).f N.act ξ

/-- Evaluating this history at width `n` gives the initial function for that draw. -/
def initialHistory (z : Samples k d) (n : ℕ) (ξ : Input d) : ℝ := initialLogit N ξ n (z n)

/-- The envelope at width `n` sees that network's initial logits [MP:38–46, 384–409]. -/
def StarUpper (s : Statistic k d) : Prop :=
  ∃ B : (Input d → ℝ) → ℝ, ∀ᵐ z ∂widthLaw k d,
    ∀ᶠ n in atTop, |s n (z n)| ≤ B (initialHistory N z n)

def StarLower (s : Statistic k d) : Prop :=
  ∃ A : (Input d → ℝ) → ℝ, ∀ᵐ z ∂widthLaw k d,
    ∀ᶠ n in atTop, 0 < A (initialHistory N z n) ∧ A (initialHistory N z n) ≤ |s n (z n)|

/-- Evaluation at the query supplies the envelope even for a nonzero GP initialization. -/
theorem starUpper_initialLogit (ξ : Input d) : StarUpper N (initialLogit N ξ) :=
  ⟨fun f => |f ξ|, Eventually.of_forall fun _ => Eventually.of_forall fun _ => le_rfl⟩

/-- A single pathwise bound serves every sufficiently large width of the draw. -/
def UniformUpper (s : Statistic k d) : Prop :=
  ∃ B : (ℕ → Input d → ℝ) → ℝ, ∀ᵐ z ∂widthLaw k d,
    ∀ᶠ n in atTop, |s n (z n)| ≤ B (initialHistory N z)

def UniformLower (s : Statistic k d) : Prop :=
  ∃ A : (ℕ → Input d → ℝ) → ℝ, ∀ᵐ z ∂widthLaw k d,
    0 < A (initialHistory N z) ∧ ∀ᶠ n in atTop, A (initialHistory N z) ≤ |s n (z n)|

def vector (kind : Feature) (w : Weights k d n) (l : Layer k) (ξ : Input d) : Fin n → ℝ :=
  match kind with
  | .pre => w.h N.act ξ l
  | .post => w.x N.act ξ l

def change (kind : Feature) (u : Routine d) (t : ℕ) (l : Layer k) (ξ : Input d)
    {n : ℕ} (z : Draw k d n) : Fin n → ℝ :=
  vector N kind (state N u t z) l ξ - vector N kind (initWeights N.param z) l ξ

def gramChange (kind : Feature) (u : Routine d) (t : ℕ) (l : Layer k) (ξ ζ : Input d) :
    Statistic k d := fun n z =>
  let atState := fun (w : Weights k d n) => Training.gram (vector N kind w l ξ) (vector N kind w l ζ)
  atState (state N u t z) - atState (initWeights N.param z)

def InitialStable : Prop :=
  ∀ ξ : Input d, ξ ≠ 0 →
    (∀ kind l, ExactOrder (fun _ z => Soundness.rms (vector N kind (initWeights N.param z) l ξ))) ∧
    (∃ B : ℝ, ∀ᶠ n in atTop,
      Integrable (fun z => (initialLogit N ξ n z) ^ 2) (drawLaw k d n) ∧
      (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) ≤ B)

def StableWith (upper : Statistic k d → Prop) : Prop :=
  InitialStable N ∧ ∀ (u : Routine d) t ξ,
    (∀ kind l, upper (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
    upper (logits N u t ξ)

def Stable : Prop := StableWith N (StarUpper N)

def UniformStable : Prop := StableWith N (UniformUpper N)

def Trivial : Prop := ∀ (u : Routine d) t ξ,
  AtLimit (fun n z => logits N u t ξ n z - initialLogit N ξ n z) 0

def Nontrivial : Prop := ¬ Trivial N

inductive Observable where
  | displacement
  | kernel

def MovesWith (lower : Statistic k d → Prop) (kind : Feature) (o : Observable) (l : Layer k) : Prop :=
  ∃ u : Routine d, ∃ t, 0 < t ∧ match o with
    | .displacement => ∃ ξ, lower (fun _ z => Soundness.rms (change N kind u t l ξ z))
    | .kernel => ∃ ξ ζ, lower (gramChange N kind u t l ξ ζ)

def Moves := MovesWith N (StarLower N)

def UniformMoves := MovesWith N (UniformLower N)

def Fixes (kind : Feature) (o : Observable) (l : Layer k) : Prop :=
  ∀ (u : Routine d) t, match o with
    | .displacement => ∀ ξ, AtLimit (fun _ z => Soundness.rms (change N kind u t l ξ z) ^ 2) 0
    | .kernel => ∀ ξ ζ, AtLimit (gramChange N kind u t l ξ ζ) 0

def Smooth (φ : ℝ → ℝ) : Prop :=
  Differentiable ℝ φ ∧
  ∀ g ∈ ({φ, deriv φ} : Set (ℝ → ℝ)), ∃ C m,
    Limits.PseudoLipschitz (fun v : Fin 1 → ℝ => g (v 0)) C m

end TensorEngine.TP4Class.Analytic
