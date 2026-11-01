import TensorEngine.Proofs.Programs.Defs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.ResidualLimit.Init

/-! Definitions of the used-once rate (`uo*`), the homogeneous MLP rate (`hom*`) and the ξ-space of the proof.

`uo*`: programs in which each matrix is used once (`Limits.gvars`, `Limits.progLaw`), inputs Lipschitz through one
linear functional of the earlier G-vars; a linear recursion at root scale (RMS) with the exact variance of the ideal
program. `hom*`: the plain MLP of `mlp_init_rate` with φ positively homogeneous, whose exact gain is σ² G(1). -/

open MeasureTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

/-! ### Programs with every matrix used once -/

section UsedOnce

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)

/-- G_k = E φ_k(Z)², Z_j ~ N(0, v_j) independent, v = `progVar` (the limit mean square of instruction k's input). -/
def uoG (k : ℕ) : ℝ := gaussIter k (progVar σ φ k) (fun u => φ k u ^ 2)

/-- Var φ_k(Z)² under the same law. -/
def uoVar (k : ℕ) : ℝ := gaussIter k (progVar σ φ k) (fun u => φ k u ^ 4) - uoG σ φ k ^ 2

/-- √n × the L² bound on rms(x^k) − √G_k, from √n × the L² bounds e_j on r̂_j − r*_j (j < k): the propagated
    part Lφ_k (Σ_j w_kj² e_j²)^½ (ℓ²(rows) triangle inequality, martingale orthogonality of the columns) plus the
    ideal program's own fluctuation (Var_k / G_k)^½ (x / 0 = 0: G_k = 0 forces x*^k = 0 a.s.). -/
def uoX (k : ℕ) (e : Fin k → ℝ) : ℝ :=
  Lφ k * Real.sqrt (∑ j, w k j ^ 2 * e j ^ 2) + Real.sqrt (uoVar σ φ k / uoG σ φ k)

/-- √n × the L² bounds on r̂_j − r*_j, j < k (r̂_j = |σ_j| rms(x^j), r*_j = √v_j): e_k = |σ_k| X_k. -/
def uoE : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 => Fin.snoc (α := fun _ => ℝ) (uoE k) (|σ k| * uoX σ φ Lφ w k (uoE k))

/-- √n × the L² bound on rms(Σ_j a_j g^j) − (Σ_j a_j² v_j)^½ for a fixed readout a (j < k): the G-var output of
    instruction k − 1 is a = e_(k−1); the residual stream is a = `cf c`. -/
def uoRead (k : ℕ) (a : Fin k → ℝ) : ℝ :=
  Real.sqrt (∑ j, a j ^ 2 * uoE σ φ Lφ w k j ^ 2) + Real.sqrt (2 * ∑ j, a j ^ 2 * (progVar σ φ k j : ℝ))

end UsedOnce

/-! ### Positively homogeneous MLP (`Limits.pre`, the object of `mlp_init_rate`) -/

section Hom

variable (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (n : ℕ)

/-- G(1) = E φ(Z)² and κ = Var φ(Z)², Z ~ N(0, 1). -/
def homG : ℝ := gaussAvg (fun z => φ z ^ 2) 1

def homKappa : ℝ := gaussAvg (fun z => φ z ^ 4) 1 - homG φ ^ 2

/-- S_l = E ms(a^l)² (a^l the l-th layer input): S_0 = q0², S_(l+1) = σ⁴ (G(1)² + κ/n) S_l, from
    E (ms(a^(l+1))² | past) = V² (G(1)² + κ/n), V = σ² ms(a^l). -/
def homSq : ℕ → ℝ
  | 0 => q0 ^ 2
  | l + 1 => σ ^ 4 * (homG φ ^ 2 + homKappa φ / n) * homSq l

/-- C_l(n): E (ms(a^l) − P_l)² ≤ C_l(n)/n (P_l = `postKernel`); C_0 = 0, C_(l+1) = σ⁴ (κ S_l + G(1)² C_l)
    (exact conditional variance κ V² and gain G(1) V). -/
def homConst : ℕ → ℝ
  | 0 => 0
  | l + 1 => σ ^ 4 * (homKappa φ * homSq σ φ q0 n l + homG φ ^ 2 * homConst l)

/-- E (ms(h^(l+1)) − q_l)² ≤ homMs/n: σ⁴ (2 S_l + C_l). -/
def homMs (l : ℕ) : ℝ := σ ^ 4 * (2 * homSq σ φ q0 n l + homConst σ φ q0 n l)

end Hom

/-! ### The ξ-space: the columns of the matrices as independent standard vectors -/

/-- Sample space of k independent standard vectors Ξ_0, ..., Ξ_(k-1) ∈ ℝⁿ, nested like `PSpace`. -/
def XSpace (n : ℕ) : ℕ → Type
  | 0 => Unit
  | k + 1 => XSpace n k × (Fin n → ℝ)

/-- Its σ-algebra (the product σ-algebra, recursively). -/
@[instance_reducible]
def XSpace.measurableSpace (n : ℕ) : (k : ℕ) → MeasurableSpace (XSpace n k)
  | 0 => (inferInstance : MeasurableSpace Unit)
  | k + 1 => @Prod.instMeasurableSpace _ _ (XSpace.measurableSpace n k) MeasurableSpace.pi

instance (n k : ℕ) : MeasurableSpace (XSpace n k) := XSpace.measurableSpace n k

/-- The law of the columns: independent, each `Programs.stdPi n`. -/
def xiLaw (n : ℕ) : (k : ℕ) → Measure (XSpace n k)
  | 0 => Measure.dirac ()
  | k + 1 => (xiLaw n k).prod (Programs.stdPi n)

instance xiLaw_isProbabilityMeasure (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => (inferInstance : IsProbabilityMeasure (Measure.dirac ()))
  | k + 1 => by
      have := xiLaw_isProbabilityMeasure n k
      exact (inferInstance : IsProbabilityMeasure ((xiLaw n k).prod (Programs.stdPi n)))

/-! ### Unfolding and sign lemmas -/

section UsedOnce

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (Lφ : ℕ → ℝ) (w : (k : ℕ) → Fin k → ℝ)

theorem uoE_succ_last (k : ℕ) :
    uoE σ φ Lφ w (k + 1) (Fin.last k) = |σ k| * uoX σ φ Lφ w k (uoE σ φ Lφ w k) := by
  simp [uoE]

theorem uoE_succ_castSucc (k : ℕ) (j : Fin k) :
    uoE σ φ Lφ w (k + 1) j.castSucc = uoE σ φ Lφ w k j := by
  simp [uoE]

theorem uoX_nonneg {k : ℕ} (hL : 0 ≤ Lφ k) (e : Fin k → ℝ) : 0 ≤ uoX σ φ Lφ w k e :=
  add_nonneg (mul_nonneg hL (Real.sqrt_nonneg _)) (Real.sqrt_nonneg _)

theorem uoE_nonneg (hL : ∀ k, 0 ≤ Lφ k) (k : ℕ) (j : Fin k) : 0 ≤ uoE σ φ Lφ w k j := by
  induction k with
  | zero => exact j.elim0
  | succ k ih =>
    induction j using Fin.lastCases with
    | last => rw [uoE_succ_last]; exact mul_nonneg (abs_nonneg _) (uoX_nonneg σ φ Lφ w (hL k) _)
    | cast j => rw [uoE_succ_castSucc]; exact ih j

end UsedOnce

section Hom

variable (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (n : ℕ)

/-- κ ≥ 0 (a variance) is a hypothesis: without integrability the Bochner integrals default to 0. -/
theorem homSq_nonneg (hκ : 0 ≤ homKappa φ) (l : ℕ) : 0 ≤ homSq σ φ q0 n l := by
  induction l with
  | zero => exact sq_nonneg _
  | succ l ih => exact mul_nonneg (mul_nonneg (by positivity) (by positivity)) ih

theorem homConst_nonneg (hκ : 0 ≤ homKappa φ) (l : ℕ) : 0 ≤ homConst σ φ q0 n l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    exact mul_nonneg (by positivity)
      (add_nonneg (mul_nonneg hκ (homSq_nonneg σ φ q0 n hκ l)) (mul_nonneg (sq_nonneg _) ih))

end Hom

end TensorEngine.Rates
