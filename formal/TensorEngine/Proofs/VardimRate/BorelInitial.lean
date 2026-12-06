/- TP1's VarDim master theorem with Gaussian input rows for Borel forward programs, at rate (min n)⁻² (gaps G5a,
   G9; target (a)).

   The Gaussian inputs are prepended as fresh square seed instructions read through the affine decoder
   (`GaussianInputs.encoded`); its gates stay Borel and in class 𝒫 or 𝒞 (`encoded_gate_mem`, affine growth), so
   `vardim_borel_forward_rate` / `vardim_controlled_forward_rate` apply to the encoded program, whose limit is
   E ψ(Z) with Z the Gaussian inputs N(μ^c, Σ^c) followed by the G-vars (TP1 [L:479], [L:3771]). -/
import TensorEngine.Proofs.TPCor.Rows
import TensorEngine.Proofs.VardimRate.Borel
import TensorEngine.Proofs.VardimRate.Initial

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.GaussianInputs

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] (I : GaussianInputs C) (S : Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) {T : ℕ}

omit [Fintype C] [Nonempty C] in
lemma decode_growth (c : C) (k : ℕ) : ∃ A : ℝ, 0 ≤ A ∧ ∀ u : Fin (I.d + k) → ℝ, ‖I.decode c u k‖ ≤ A * (1 + ‖u‖) :=
  TPCor.RowProgram.encRow_growth (I.classMean c) (I.classLoading c) k

/-- **TP1's VarDim master theorem with Gaussian inputs, Borel class 𝒫**: the class-c average of a Borel
    polynomially bounded test of the inputs and G-vars is within ε of its Gaussian limit except with probability
    ≤ K (min n)⁻² on every positive profile. -/
theorem borel_forward_rate (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (hφ : ∀ k < T, PolyBounded fun u => S.σ k * φ k u) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) :
    ProfileBound 2 fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} := by
  have hdec : ∀ (c : C) (k : ℕ) {f : (Fin (I.d + k) → ℝ) → ℝ}, PolyBounded f →
      PolyBounded fun u => f (I.decode c u k) := fun c k _ hf =>
    let ⟨_, hA, hr⟩ := I.decode_growth c k
    TPCor.RowProgram.polynomial_comp_of_growth hf hA hr
  obtain ⟨K, hK⟩ := Forward.vardim_borel_forward_rate _ (I.encoded_measProgram S φ hφm) (I.encoded_forward S φ hf)
    (I.encoded_gate_mem S φ (Pr := fun _ f => PolyBounded f) (fun _ => PolyBounded.const 1) hdec hφ) c
    (I.measurable_encodedTest c hψm) (hdec c T hψ) hε
  exact ⟨K, fun n hn => (I.input_deviation_eq S φ hf hφm c hψm n hn ε _).trans_le (hK n hn)⟩

/-- **TP1's VarDim master theorem with Gaussian inputs, Borel class 𝒞**: as `borel_forward_rate` for controlled
    gates and test. -/
theorem controlled_forward_rate (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (hφ : ∀ k < T, Controlled fun u => S.σ k * φ k u) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Controlled ψ) {ε : ℝ} (hε : 0 < ε) :
    ProfileBound 2 fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} := by
  have hdec : ∀ (c : C) (k : ℕ) {f : (Fin (I.d + k) → ℝ) → ℝ}, Controlled f →
      Controlled fun u => f (I.decode c u k) := fun c k _ hf =>
    let ⟨_, hA, hr⟩ := I.decode_growth c k
    TPCor.RowProgram.controlled_comp_of_growth hf hA hr
  obtain ⟨K, hK⟩ := Forward.vardim_controlled_forward_rate _ (I.encoded_measProgram S φ hφm)
    (I.encoded_forward S φ hf)
    (I.encoded_gate_mem S φ (Pr := fun _ f => Controlled f) (fun _ => controlled_const 1) hdec hφ) c
    (I.measurable_encodedTest c hψm) (hdec c T hψ) hε
  exact ⟨K, fun n hn => (I.input_deviation_eq S φ hf hφm c hψm n hn ε _).trans_le (hK n hn)⟩

end TensorEngine.VardimReal.GaussianInputs
