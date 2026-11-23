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

/-- Absolute initial logits summed over a finite input panel. -/
def panelSize (X : Finset (Input d)) : Statistic k d := fun n z => ∑ ξ ∈ X, |initialLogit N ξ n z|

/-- The constant is a nondecreasing function of the same-width initial logits on a finite panel 𝒳, i.e. it
depends locally boundedly on f₀(𝒳) [MP:20–22, 38–46, 384–409]. -/
def StarUpper (s : Statistic k d) : Prop :=
  ∃ (X : Finset (Input d)) (B : ℝ → ℝ), Monotone B ∧ ∀ᵐ z ∂widthLaw k d,
    ∀ᶠ n in atTop, |s n (z n)| ≤ B (panelSize N X n (z n))

/-- The positive constant is bounded away from zero while f₀(𝒳) stays bounded [MP:20–22, 89–103]. -/
def StarLower (s : Statistic k d) : Prop :=
  ∃ (X : Finset (Input d)) (A : ℝ → ℝ), Antitone A ∧ (∀ r, 0 < A r) ∧ ∀ᵐ z ∂widthLaw k d,
    ∀ᶠ n in atTop, A (panelSize N X n (z n)) ≤ |s n (z n)|

theorem starUpper_initialLogit (ξ : Input d) : StarUpper N (initialLogit N ξ) :=
  ⟨{ξ}, id, monotone_id, ae_of_all _ fun _ => Eventually.of_forall fun _ => by simp [panelSize]⟩

theorem starUpper_of_upper {s : Statistic k d} (h : Upper s) : StarUpper N s := by
  obtain ⟨B, _, h⟩ := h
  exact ⟨∅, fun _ => B, monotone_const, by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using h⟩

theorem starLower_of_lower {s : Statistic k d} (h : Lower s) : StarLower N s := by
  obtain ⟨A, hA, h⟩ := h
  exact ⟨∅, fun _ => A, antitone_const, fun _ => hA,
    by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using h⟩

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
