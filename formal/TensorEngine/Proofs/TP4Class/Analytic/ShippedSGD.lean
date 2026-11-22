import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.TP4Class.MlpSgd
import TensorEngine.Soundness.Defs

noncomputable section
namespace TensorEngine.TP4Class.Analytic

variable {k d n : ℕ}

def parameters (w : Weights k d n) : Soundness.Par (k + 1) d n → ℝ
  | .inl (i, j) => w.input i j
  | .inr (.inl (l, i, j)) => w.hidden l i j
  | .inr (.inr i) => w.readout i

def engineSetup (φ : ℝ → ℝ) (u : Routine d) (t : ℕ) : Soundness.Setup (k + 1) d where
  x := fun j => u.sample t j * (1 / Real.sqrt d)
  φ := φ
  ℓ := u.loss t
  opt := .sgd
  c := fun (_, kind) => match kind with
    | .sigma => 1
    | .mu => u.η
  ε₀ := 0

/-- The shipped multiplier-free gauge uses init exponent −a−b and LR exponent μ−g [TP4:283, MP:357–361]. -/
def engineExponents (p : AbcParam (k + 1)) (g : Fin (k + 2) → ℝ) : Soundness.Coord (k + 1) → ℝ
  | (l, .sigma) => -p.initCost l
  | (l, .mu) => g l - p.stepCost l

def engineDraw (z : Draw k d n) : Soundness.Par (k + 1) d n → ℝ :=
  parameters (⟨Programs.Training.Ue z.1, Programs.blk z.2, Programs.Training.ve z.1⟩ : Weights k d n)

/-- Regrouping the independent input, body and readout entries preserves the shipped initialization law [MP:25–27]. -/
theorem engine_draw_law : MeasureTheory.MeasurePreserving (engineDraw (k := k) (d := d) (n := n))
    (drawLaw k d n) (Soundness.law (k + 1) d n) := by
  sorry

/-- The same standard normals and the same initialization powers go into shipProbe [MP:25–27]. -/
theorem engine_init (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (u : Routine d) (t : ℕ)
    (g : Fin (k + 2) → ℝ) (z : Draw k d n) :
    parameters (initWeights p z) = (engineSetup φ u t).init (engineExponents p g) (engineDraw z) := by
  sorry

/-- Equality of the executed forward pass in the shipped coordinates [TP4:275–277]. -/
theorem engine_forward (φ : ℝ → ℝ) (u : Routine d) (t : ℕ) (w : Weights k d n) :
    let S : Soundness.Setup (k + 1) d := engineSetup φ u t
    (∀ l : Layer k, S.pre (parameters w) (parameters w) l.val = w.h φ (u.sample t) l) ∧
    S.out (parameters w) (parameters w) 0 = w.f φ (u.sample t) := by
  sorry

/-- Each abc step is the engine's shipStep on its actual entrywise loss derivatives [MP:355–361]. -/
theorem engine_step (p : AbcParam (k + 1)) (φ : ℝ → ℝ) (hφ : Differentiable ℝ φ)
    (u : Routine d) (t : ℕ) (w : Weights k d n) (hn : 0 < n) (g : Fin (k + 2) → ℝ) :
    parameters (w.step φ p u t) = parameters w +
      (engineSetup φ u t).shipStep g (engineExponents p g) (parameters w) := by
  sorry

/-- Decode the certificate's three matrix columns and execute its bias-free TP4 specialization. -/
theorem certified_matrix_trajectory (c : ℝ) (φ : ℝ → ℝ) (u : Routine d) (z : Draw 1 d n) (t : ℕ) :
    let p := MlpSgd.readAbc MlpSgd.solution c
    let e := engineExponents p (MlpSgd.grad MlpSgd.solution)
    (∀ j, e (j, .sigma) = MlpSgd.sigma MlpSgd.solution j ∧
      e (j, .mu) = MlpSgd.mu MlpSgd.solution j) ∧
      trajectory p φ u z t = trajectory (muP 2) φ u z t := by
  constructor
  · intro j
    constructor <;> dsimp [engineExponents, MlpSgd.readAbc, AbcParam.initCost, AbcParam.stepCost] <;> ring
  · obtain ⟨θ, he⟩ := (muP_characterization _).mp (MlpSgd.certified_fullyMaximal c)
    rw [he, trajectory_shift]

end TensorEngine.TP4Class.Analytic
