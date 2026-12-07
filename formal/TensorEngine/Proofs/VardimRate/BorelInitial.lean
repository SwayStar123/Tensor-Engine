/- TP1's VarDim master theorem with Gaussian input rows for Borel forward programs, at rate (min n)⁻ˢ for every s
   (gaps G5a, G9; target (a)).

   The Gaussian inputs are prepended as fresh square seed instructions read through the affine decoder
   (`GaussianInputs.encoded`); its gates stay Borel and in class 𝒫 or 𝒞 (`encoded_gate_mem`, affine growth), so
   `Forward.forward_rate_of_class` applies to the encoded program (`forward_rate_of_class`). The centre is the
   encoded program's `realLimit` (TP1's recursion with each Gaussian seed a fresh matrix on the constant input);
   its equality with the explicit N(μ^c, Σ^c)-input expectation of TP1 [L:3806] is not proved here. -/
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

/-- **TP1's VarDim master theorem with Gaussian inputs for a test class** closed under constants and maps of
    affine growth, made a P76 test class of the encoded program by containing its gates: the class-c average of a
    Borel test of the inputs and G-vars in the class is within ε of the encoded limit except with probability
    ≤ K (min n)⁻ˢ, every s, on every positive profile. -/
theorem forward_rate_of_class (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : (∀ k, Tc k (Forward.rowGate (I.encoded S φ) (I.d + T) k)) →
      TestClass (I.encoded S φ).mat (fun _ => false) (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) Tc)
    (h0 : ∀ k, Tc k fun _ => 0) (h1 : ∀ k, Tc k fun _ => 1)
    (hg : ∀ {k m : ℕ} {f : (Fin m → ℝ) → ℝ} (r : (Fin k → ℝ) → Fin m → ℝ) {A : ℝ}, 0 ≤ A →
      (∀ u, ‖r u‖ ≤ A * (1 + ‖u‖)) → Tc m f → Tc k fun u => f (r u))
    (hφ : ∀ k < T, Tc (I.d + k) fun u => S.σ k * φ k u) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Tc (I.d + T) ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} := by
  have hdec (c : C) (k : ℕ) {f : (Fin (I.d + k) → ℝ) → ℝ} (hf : Tc (I.d + k) f) :
      Tc (I.d + k) fun u => f (I.decode c u k) :=
    let ⟨_, hA, hr⟩ := TPCor.encRow_growth (I.classMean c) (I.classLoading c) k
    hg _ hA hr hf
  obtain ⟨K, hK⟩ := Forward.forward_rate_of_class _ (I.encoded_measProgram S φ hφm) (I.encoded_forward S φ hf) hT h0
    (fun hf r hr => hg r zero_le_one (fun u => (hr u).trans (by linarith [norm_nonneg u])) hf)
    (I.encoded_gate_mem S φ h1 hdec hφ) c (I.measurable_encodedTest c hψm) (hdec c T hψ) hε s
  exact ⟨K, fun n hn => (I.input_deviation_eq S φ hf hφm c hψm n hn ε _).trans_le (hK n hn)⟩

/-- **TP1's VarDim master theorem with Gaussian inputs, Borel class 𝒫**: `forward_rate_of_class` for polynomially
    bounded gates and test. -/
theorem borel_forward_rate (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (hφ : ∀ k < T, PolyBounded fun u => S.σ k * φ k u) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : PolyBounded ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} :=
  I.forward_rate_of_class S φ hf hφm (polyClass (Forward.measurable_rowGate _ (I.encoded_measProgram S φ hφm)))
    (fun _ => PolyBounded.const 0) (fun _ => PolyBounded.const 1)
    (fun _ _ hA hr hf => TPCor.polynomial_comp_of_growth hf hA hr) hφ c hψm hψ hε s

/-- **TP1's VarDim master theorem with Gaussian inputs, Borel class 𝒞**: `forward_rate_of_class` for controlled
    gates and test. -/
theorem controlled_forward_rate (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (hφ : ∀ k < T, Controlled fun u => S.σ k * φ k u) (c : C) {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψm : Measurable ψ)
    (hψ : Controlled ψ) {ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q -
      (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ)|} :=
  I.forward_rate_of_class S φ hf hφm
    (ctrlClass (fun _ _ _ => rfl) (Forward.measurable_rowGate _ (I.encoded_measProgram S φ hφm)))
    (fun _ => controlled_const 0) (fun _ => controlled_const 1)
    (fun _ _ hA hr hf => TPCor.controlled_comp_of_growth hf hA hr) hφ c hψm hψ hε s

end TensorEngine.VardimReal.GaussianInputs
