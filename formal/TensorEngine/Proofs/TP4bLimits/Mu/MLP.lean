import TensorEngine.Proofs.TP4bLimits.Mu.Limit

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

variable {H d B D T : ℕ}

def SmoothActivation (φ : ℝ → ℝ) : Prop :=
  Differentiable ℝ φ ∧ ∃ L p, Limits.PLn (deriv φ) L p

/-- Preactivation after the indicated hidden matrix labels, in forward order [eqn:MLP]. -/
def preactivation (φ : ℝ → ℝ) (ξ : Fin d → ℝ) :
    (k : ℕ) → (Fin k → Fin H) → Row H (d+1) 0
  | 0, _ => Row.point (fun z => ∑ j, z j * ξ j) (fun j => .vector j.castSucc)
  | k+1, labels =>
    .mul (labels (Fin.last k)) false
      (Row.point (k := 1) (fun z => φ (z 0)) (fun _ => preactivation φ ξ k (fun j => labels j.castSucc)))

/-- Averaging this row gives the scalar μP prediction, with trainable input and readout [defn:mup]. -/
def mlpOutput (H : ℕ) (φ : ℝ → ℝ) (ξ : Fin d → ℝ) : Row H (d+1) 0 :=
  Row.times (.vector (Fin.last d))
    (Row.point (k := 1) (fun z => φ (z 0)) (fun _ => preactivation φ ξ H id))

theorem mlp_output_smooth (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin d → ℝ) :
    (mlpOutput H φ ξ).kernels SmoothKernel := by
  sorry

theorem mlp_output_pl (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin d → ℝ) :
    (mlpOutput H φ ξ).kernels KernelPL := by
  sorry

/-- μP at any positive hidden depth, including time- and layer-dependent histories [thm:mulimit_MLP, TP4b:1254-1301,1324-1358]. -/
theorem mlp_mu_limit.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (u : Routine H (d+1) 0 B) (hu : u.Regular) (q : Selection H (d+1) 0 T D)
    (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit.{w} u (fun b => mlpOutput H φ (ξ b)) q :=
  architecture_mu_limit u hu _ (fun b => mlp_output_smooth φ hφ (ξ b)) q hq

/-- Each selected prediction may use its own held-out input and training time [eqn:muP_out_update]. -/
theorem mlp_test_predictions.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (u : Routine H (d+1) 0 B) (hu : u.Regular) (t : Fin D → Fin (T+1)) (test : Fin D → Fin d → ℝ) :
    let o : Outputs H (d+1) 0 B := fun b => mlpOutput H φ (ξ b)
    let q : Selection H (d+1) 0 T D := fun j => (t j, mlpOutput H φ (test j))
    ∃ C : Encoding (selected u o q), ReadoutLaw.{w} u o q C ∧
      ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → OuterAS.PrimitiveDraw H (d+1) n),
      (∀ n, MeasurePreserving (X n) μ (OuterAS.primitiveLaw H (d+1) n)) →
      ∀ᵐ ω ∂μ, Tendsto (fun n j => (mlpOutput H φ (test j)).mean
        (run u o (initial Fin.elim0 (X n ω)) (t j).val).1)
        atTop (𝓝 (fun j => C.limit (fun z => z j) Fin.elim0)) := by
  let q : Selection H (d+1) 0 T D := fun j => (t j, mlpOutput H φ (test j))
  obtain ⟨⟨C⟩, h⟩ := mlp_mu_limit.{w} φ hφ ξ u hu q (fun j => mlp_output_pl φ hφ (test j))
  refine ⟨C, h C, ?_⟩
  intro Ω _ μ X hX
  exact (h C).predictions_ae X hX (fun _ _ => Fin.elim0) (fun _ => Fin.elim0)
    (ae_of_all _ fun _ => tendsto_const_nhds)

/-- One hidden layer with arbitrary history updates [thm:muLimit_1LP, eqn:1LP_u_update, TP4b:981-1000]. -/
theorem shallow_mu_limit.{w} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
    (u : Routine 0 (d+1) 0 B) (hu : u.Regular) (q : Selection 0 (d+1) 0 T D)
    (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit.{w} u (fun b => mlpOutput 0 φ (ξ b)) q :=
  mlp_mu_limit φ hφ ξ u hu q hq

end TensorEngine.Programs.Mu
