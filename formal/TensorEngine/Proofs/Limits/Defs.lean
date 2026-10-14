/- Definitions the Limits claims are stated about (imported by `Generated/Limits.lean`): an L-layer MLP at
   init with standard Gaussian weights, the executed linear op `Ops.linear` with the fused factor σ/√fan_in,
   its sample space (the weights of the first l layers, a product of independent layers) and law, and the
   Gaussian-process kernel recursion. No proofs here; they are in `Proofs/Limits.lean`.

   Width n: every hidden layer has n units; the input `x : Fin d0 → ℝ` is fixed (d0 fixed as n → ∞). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Basic.Real.Basic
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Limits

/-- E ψ(Z) for Z ~ N(0, v) (v the variance). -/
def gaussAvg (ψ : ℝ → ℝ) (v : NNReal) : ℝ := ∫ z, ψ z ∂(gaussianReal 0 v)

/-- Law of an m × d weight matrix with iid standard Gaussian entries (the factor σ/√fan_in is applied by
    `Ops.linear`, as the engine fuses init std and multiplier). -/
def weightLaw (m d : ℕ) : Measure (Fin m → Fin d → ℝ) :=
  Measure.pi fun _ => Measure.pi fun _ => gaussianReal 0 1

/-- Fan-in of layer l + 1: the input dimension d0 for the first layer, the width n after. -/
def fanIn (d0 n : ℕ) : ℕ → ℕ
  | 0 => d0
  | _ + 1 => n

/-- Sample space of the first l layers' weights: `Space d0 n (l + 1) = Space d0 n l × (weights of layer l + 1)`. -/
def Space (d0 n : ℕ) : ℕ → Type
  | 0 => Unit
  | l + 1 => Space d0 n l × (Fin n → Fin (fanIn d0 n l) → ℝ)

/-- Its σ-algebra (the product σ-algebra, recursively). -/
@[instance_reducible]
def Space.measurableSpace (d0 n : ℕ) : (l : ℕ) → MeasurableSpace (Space d0 n l)
  | 0 => (inferInstance : MeasurableSpace Unit)
  | l + 1 => @Prod.instMeasurableSpace _ _ (Space.measurableSpace d0 n l) MeasurableSpace.pi

instance (d0 n l : ℕ) : MeasurableSpace (Space d0 n l) := Space.measurableSpace d0 n l

/-- The law of the weights: independent layers (a product measure), each `weightLaw`. -/
def law (d0 n : ℕ) : (l : ℕ) → Measure (Space d0 n l)
  | 0 => Measure.dirac ()
  | l + 1 => (law d0 n l).prod (weightLaw n (fanIn d0 n l))

/-- The input of layer l + 1 (a function of the first l layers' weights): the fixed input x for l = 0,
    else φ of the previous pre-activation. Layer l + 1 computes `Ops.linear (σ / √fanIn) W (post l)`. -/
def post (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) :
    (l : ℕ) → Space d0 n l → Fin (fanIn d0 n l) → ℝ
  | 0 => fun _ => x
  | l + 1 => fun p i =>
      φ (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) p.2 (post d0 n σ φ x l p.1) i)

/-- The pre-activation h^(l+1) of layer l + 1 (width n), as executed: `Ops.linear (σ/√fan_in) W a`. -/
def pre (d0 n : ℕ) (σ : ℝ) (φ : ℝ → ℝ) (x : Fin d0 → ℝ) (l : ℕ) (p : Space d0 n (l + 1)) : Fin n → ℝ :=
  Ops.linear (σ / Real.sqrt (fanIn d0 n l)) p.2 (post d0 n σ φ x l p.1)

/-- The Gaussian-process kernel (variance) recursion: q 0 = σ² ‖x‖²/d0 is the variance of layer 1's
    pre-activations, q (l + 1) = σ² E φ(√(q l) Z)². -/
def kernel (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => σ ^ 2 * q0
  | l + 1 => σ ^ 2 * gaussAvg (fun z => φ z ^ 2) (kernel σ φ q0 l).toNNReal

/-! ### NETSOR programs in which every matrix is used once

Instruction k (k = 0, 1, ...) multiplies a fresh n × n matrix W^k (iid N(0, 1) entries, executed as
`Ops.linear (σ k / √n)`) by the vector x^k with coordinates x^k_j = φ k (g^0_j, ..., g^(k-1)_j), a function of
all previous G-vars (coordinatewise), producing the G-var g^k = W^k x^k. Each matrix is used once and the
vector it multiplies does not depend on it. (Initial Gaussian vectors are the case φ 0 = constant.) -/

/-- Sample space of the first k instructions' matrices. -/
def PSpace (n : ℕ) : ℕ → Type
  | 0 => Unit
  | k + 1 => PSpace n k × (Fin n → Fin n → ℝ)

/-- Its σ-algebra (the product σ-algebra, recursively). -/
@[instance_reducible]
def PSpace.measurableSpace (n : ℕ) : (k : ℕ) → MeasurableSpace (PSpace n k)
  | 0 => (inferInstance : MeasurableSpace Unit)
  | k + 1 => @Prod.instMeasurableSpace _ _ (PSpace.measurableSpace n k) MeasurableSpace.pi

instance (n k : ℕ) : MeasurableSpace (PSpace n k) := PSpace.measurableSpace n k

/-- The law of the matrices: independent, each `weightLaw n n`. -/
def progLaw (n : ℕ) : (k : ℕ) → Measure (PSpace n k)
  | 0 => Measure.dirac ()
  | k + 1 => (progLaw n k).prod (weightLaw n n)

/-- The G-vars after k instructions, by coordinate: `gvars σ φ n k ω i = (g^0_i, ..., g^(k-1)_i)`. -/
def gvars (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ) :
    (k : ℕ) → PSpace n k → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun ω i => Fin.snoc (α := fun _ => ℝ) (gvars σ φ n k ω.1 i)
      (Ops.linear (σ k / Real.sqrt n) ω.2 (fun j => φ k (gvars σ φ n k ω.1 j)) i)

/-- E ψ(Z^0, ..., Z^(k-1)) for independent Z^m ~ N(0, v m), as an iterated integral (the last variable
    innermost). -/
def gaussIter : (k : ℕ) → (Fin k → NNReal) → ((Fin k → ℝ) → ℝ) → ℝ
  | 0 => fun _ ψ => ψ Fin.elim0
  | k + 1 => fun v ψ => gaussIter k (Fin.init v)
      (fun u => ∫ z, ψ (Fin.snoc (α := fun _ => ℝ) u z) ∂(gaussianReal 0 (v (Fin.last k))))

/-- The limit variances: v k = σ_k² E φ_k(Z^0, ..., Z^(k-1))². -/
def progVar (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) : (k : ℕ) → Fin k → NNReal
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (α := fun _ => NNReal) (progVar σ φ k)
      (σ k ^ 2 * gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)).toNNReal

/-- Pseudo-Lipschitz of degree p (sup norm on ℝ^k): |f u − f u'| ≤ L (1 + ‖u‖ + ‖u'‖)^p ‖u − u'‖. -/
def PseudoLipschitz {k : ℕ} (f : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ) : Prop :=
  ∀ u u', |f u - f u'| ≤ L * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖

end TensorEngine.Limits
