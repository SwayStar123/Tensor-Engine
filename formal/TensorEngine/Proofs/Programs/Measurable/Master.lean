/- Measurable master theorems (gap G5a) at every polynomial rate n⁻ˢ: the master theorem for Borel
   polynomially bounded nonlinearities and tests with any reuse of each matrix in either orientation (NETSOR⊤,
   `netsor_measurable_master_rate`), and for Borel controlled nonlinearities and tests with one orientation per matrix
   (NETSOR, `netsor_controlled_master_rate`).

   Both are moment-free specializations of the active-window feedback theorem. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledStep
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareInstance
import TensorEngine.Proofs.Programs.Measurable.Square

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

variable {mat tr σ φ}

open BorelFeedback.VarDim

private lemma rowProgram_rate {K : ℕ} {ψ : (Fin K → ℝ) → ℝ}
    (h : BorelFeedback.TestRate (rowProgram mat tr σ φ) (fun _ => Set.univ) (fun x => ψ x.1))
    {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} := by
  simpa only [BorelFeedback.Program.badRate, Set.univ_inter, Set.preimage_setOf_eq,
    BorelFeedback.Program.stat, BorelFeedback.Program.center, BorelFeedback.avg, winAvg_self, rowProgram_run,
    rowProgram_law, div_eq_inv_mul] using h ε hε

/-- **Theorem A (measurable master theorem)**: for Borel polynomially bounded nonlinearities, any transposes and a
    Borel polynomially bounded test ψ, P(|(1/n)Σ_i ψ(g_i) − E_μ_K ψ| ≥ ε) = O(n⁻ˢ) for every s. -/
theorem netsor_measurable_master_rate (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) {K : ℕ}
    {ψ : (Fin K → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} :=
  rowProgram_rate (square_constant_from_active.{0} _ (rowProgram_constant hφm hφ K)
    (fun x => ψ x.1) (BorelFeedback.h1_parameterFree hψm hψ _ _)).1 hε

/-- **Theorem B (controlled master theorem)**: for Borel controlled nonlinearities, each matrix used in one
    orientation, and a Borel controlled test ψ of the G-vars, P(|(1/n)Σ_i ψ(g_i) − E_μ_K ψ| ≥ ε) = O(n⁻ˢ) for every s. -/
theorem netsor_controlled_master_rate (h1 : Programs.Measurable.OneOrientation mat tr) (hφm : ∀ a, Measurable (φ a))
    (hφ : ∀ a, Controlled (φ a)) {K : ℕ} {ψ : (Fin K → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : Controlled ψ) {ε : ℝ}
    (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K)|} := by
  let P := rowProgram mat tr σ φ
  let Q := squareInstance P
  have gate (a : ℕ) : (fun u => Q.gate a u 0) = fun u => σ a * φ a u :=
    funext fun u => square_gate P a u 0
  have hc := moment_free_controlled (K := K) Q (fun a _ b _ => h1 a b)
    (fun a _ => by rw [gate]; exact (hφm a).const_mul _)
    (fun a _ => by rw [gate]; exact (controlled_const _).mul (hφ a))
  let b : BorelFeedback.Coefficients 0 := fun j _ => Q.coef unitScales j
  let f := fun x : (Fin K → ℝ) × (Fin 0 → ℝ) => ψ x.1
  have hf : CtrlTest Q b (Q.classTest () f) := by
    rw [square_classTest]
    exact ctrl_parameter_free Q hψm hψ
  refine rowProgram_rate ?_ hε
  exact ((square_tails P (.hybrid ∅ b) f).1 (hc.tails (fun _ _ => rfl) () hf)).1

end TensorEngine.Programs.Measurable
