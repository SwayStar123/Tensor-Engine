import TensorEngine.Proofs.TP4bLimits.Mu.Limit
import Mathlib.Analysis.Calculus.Deriv.Comp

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

/-- Project one coordinate from the anchor slot of a pointwise kernel. -/
private def mlpCoordinate {k : ℕ} (j : Fin k) : (Fin 1 → Fin k → ℝ) →L[ℝ] ℝ :=
  (ContinuousLinearMap.proj j : (Fin k → ℝ) →L[ℝ] ℝ).comp (ContinuousLinearMap.proj (0 : Fin 1))

/-- The two coordinate projections contract the nested sup norm. -/
private theorem mlp_coordinate_norm_le {k : ℕ} (j : Fin k) (z : Fin 1 → Fin k → ℝ) :
    ‖mlpCoordinate j z‖ ≤ ‖z‖ :=
  (norm_le_pi_norm (z 0) j).trans (norm_le_pi_norm z 0)

/-- The input dot product has constant slot partials. -/
private theorem mlp_dot_smooth (ξ : Fin d → ℝ) :
    SmoothKernel (fun z : Fin 1 → Fin d → ℝ => ∑ j, z 0 j * ξ j) := by
  let A : (Fin 1 → Fin d → ℝ) →L[ℝ] ℝ := ∑ j, ξ j • mlpCoordinate j
  have hA : (fun z : Fin 1 → Fin d → ℝ => ∑ j, z 0 j * ξ j) = ⇑A := by
    funext z
    simp only [A, ContinuousLinearMap.sum_apply, smul_apply, smul_eq_mul]
    apply Finset.sum_congr rfl
    intro j _
    exact mul_comm (z 0 j) (ξ j)
  rw [hA]
  refine ⟨A.differentiable, fun a j => ⟨0, 0, ?_⟩⟩
  intro x y
  simp only [slotPartial, ContinuousLinearMap.fderiv, sub_self, abs_zero, zero_mul, le_rfl]

/-- The activation inherits its derivative bound through the anchor projection. -/
private theorem mlp_activation_smooth {φ : ℝ → ℝ} (hφ : SmoothActivation φ) :
    SmoothKernel (fun z : Fin 1 → Fin 1 → ℝ => φ (z 0 0)) := by
  let A := mlpCoordinate (0 : Fin 1)
  have hderiv (x : Fin 1 → Fin 1 → ℝ) :
      HasFDerivAt (fun z => φ (z 0 0)) (deriv φ (x 0 0) • A) x :=
    (hφ.1 (A x)).hasDerivAt.comp_hasFDerivAt x A.hasFDerivAt
  refine ⟨fun x => (hderiv x).differentiableAt, ?_⟩
  intro a j
  have ha : a = 0 := Fin.fin_one_eq_zero a
  have hj : j = 0 := Fin.fin_one_eq_zero j
  subst a
  subst j
  have hp : slotPartial (fun z : Fin 1 → Fin 1 → ℝ => φ (z 0 0)) 0 0 =
      (fun x => deriv φ (A x)) := by
    funext x
    rw [slotPartial, (hderiv x).fderiv]
    simp [A, mlpCoordinate, smul_eq_mul]
  rw [hp]
  obtain ⟨L, p, h⟩ := hφ.2
  exact ⟨|L|, p, h.comp_hom A.toLinearMap.toAddMonoidHom (mlp_coordinate_norm_le 0)⟩

/-- Each slot partial of the readout product is the opposite coordinate. -/
private theorem mlp_readout_smooth :
    SmoothKernel (fun z : Fin 1 → Fin 2 → ℝ => z 0 0 * z 0 1) := by
  let f : (Fin 1 → Fin 2 → ℝ) → ℝ := fun z => z 0 0 * z 0 1
  have hderiv (x : Fin 1 → Fin 2 → ℝ) :
      HasFDerivAt f (x 0 0 • mlpCoordinate 1 + x 0 1 • mlpCoordinate 0) x :=
    (mlpCoordinate (0 : Fin 2)).hasFDerivAt.mul (mlpCoordinate (1 : Fin 2)).hasFDerivAt
  change SmoothKernel f
  refine ⟨fun x => (hderiv x).differentiableAt, ?_⟩
  have hcoord (j : Fin 2) : KernelPL (fun z : Fin 1 → Fin 2 → ℝ => z 0 j) := by
    refine ⟨1, 0, ?_⟩
    intro x y
    have h : ‖x 0 j - y 0 j‖ ≤ ‖x - y‖ := mlp_coordinate_norm_le j (x - y)
    simpa only [pow_zero, one_mul, Real.norm_eq_abs] using h
  intro a
  have ha : a = 0 := Fin.fin_one_eq_zero a
  subst a
  have h01 : (0 : Fin 2) ≠ 1 := by decide
  have h10 : (1 : Fin 2) ≠ 0 := Ne.symm h01
  rw [Fin.forall_fin_two]
  constructor
  · have hp : slotPartial f 0 0 = (fun x => x 0 1) := by
      funext x
      rw [slotPartial, (hderiv x).fderiv]
      simp [mlpCoordinate, h10, smul_eq_mul]
    rw [hp]
    exact hcoord 1
  · have hp : slotPartial f 0 1 = (fun x => x 0 0) := by
      funext x
      rw [slotPartial, (hderiv x).fderiv]
      simp [mlpCoordinate, h01, smul_eq_mul]
    rw [hp]
    exact hcoord 0

theorem mlp_output_smooth (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin d → ℝ) :
    (mlpOutput H φ ξ).kernels SmoothKernel := by
  have hact := mlp_activation_smooth hφ
  have hpre : ∀ k (labels : Fin k → Fin H),
      (preactivation φ ξ k labels).kernels SmoothKernel := by
    intro k
    induction k with
    | zero =>
      intro labels
      exact ⟨mlp_dot_smooth ξ, fun _ => True.intro⟩
    | succ k ih =>
      intro labels
      exact ⟨hact, fun _ => ih (fun j => labels j.castSucc)⟩
  unfold mlpOutput Row.times Row.point
  refine ⟨mlp_readout_smooth, ?_⟩
  rw [Fin.forall_fin_two]
  constructor
  · simpa only [Matrix.cons_val_zero, Row.kernels] using True.intro
  · simpa only [Matrix.cons_val_one, Matrix.cons_val_zero, Row.kernels] using
      (show SmoothKernel (fun z : Fin 1 → Fin 1 → ℝ => φ (z 0 0)) ∧
        ∀ _ : Fin 1, (preactivation φ ξ H id).kernels SmoothKernel from
        ⟨hact, fun _ => hpre H id⟩)

/-- Smoothness supplies the PL bound at every nonlinear node of a row. -/
private theorem kernels_pl_of_smooth {M V S : ℕ} :
    (e : Row M V S) → e.kernels SmoothKernel → e.kernels KernelPL
  | .vector _, _ => True.intro
  | .scalar _, _ => True.intro
  | .mul _ _ e, h => kernels_pl_of_smooth e h
  | .outer _ es, h =>
    ⟨smooth_kernel_pl h.1, fun j => kernels_pl_of_smooth (es j) (h.2 j)⟩

theorem mlp_output_pl (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin d → ℝ) :
    (mlpOutput H φ ξ).kernels KernelPL := by
  exact kernels_pl_of_smooth _ (mlp_output_smooth φ hφ ξ)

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
