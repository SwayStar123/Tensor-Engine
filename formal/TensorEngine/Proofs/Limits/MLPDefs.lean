/- Finite-depth MLP definitions. -/
import TensorEngine.Proofs.Limits.Base

open MeasureTheory ProbabilityTheory
noncomputable section
namespace TensorEngine.Limits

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


end TensorEngine.Limits
