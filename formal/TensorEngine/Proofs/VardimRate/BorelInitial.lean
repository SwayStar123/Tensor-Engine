/- TP1's VarDim master theorem with Gaussian input rows for Borel forward programs, at rate (min n)⁻ˢ for every s
   (gaps G5a, G9; target (a)).

   The Gaussian inputs are prepended as fresh square seed instructions read through the affine decoder
   (`GaussianInputs.encoded`); its gates stay Borel and in class 𝒫 or 𝒞 (`encoded_gate_mem`, affine growth), so
   `Forward.forward_rate_of_class` applies to the encoded program (`forward_limit_of_class`). Its centre, the
   encoded program's ratio-free limit, is TP1's explicit E ψ(Z^c) with Z^c the Gaussian row of
   `eqn:extendedMuSigmaCDC` [L:3806] (`limitRow`, `limitRow_cov`, `realLimit_encoded_eq`); the same identification
   serves the pseudo-Lipschitz theorems (`realLimit_encoded_eq_pl`). -/
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.TPCor.Rows
import TensorEngine.Proofs.VardimRate.Borel
import TensorEngine.Proofs.VardimRate.GaussianRow

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.GaussianInputs

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] (I : GaussianInputs C) (S : Spec C)
  (φ : (k : ℕ) → (Fin (I.d + k) → ℝ) → ℝ) {T : ℕ}

variable {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
  (hg : ∀ {k m : ℕ} {f : (Fin m → ℝ) → ℝ} (r : (Fin k → ℝ) → Fin m → ℝ) {A : ℝ}, 0 ≤ A →
    (∀ u, ‖r u‖ ≤ A * (1 + ‖u‖)) → Tc m f → Tc k fun u => f (r u))
include hg

omit [Fintype C] [Nonempty C] in
lemma mem_decode (c : C) (k : ℕ) {f : (Fin (I.d + k) → ℝ) → ℝ} (hf : Tc (I.d + k) f) :
    Tc (I.d + k) fun u => f (I.decode c u k) :=
  let ⟨_, hA, hr⟩ := TPCor.encRow_growth (I.classMean c) (I.classLoading c) k
  hg _ hA hr hf

omit [DecidableEq C] [Fintype C] [Nonempty C] in
lemma mem_select {k m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : Tc m f) (r : (Fin k → ℝ) → Fin m → ℝ)
    (hr : ∀ u, ‖r u‖ ≤ ‖u‖) : Tc k fun u => f (r u) :=
  hg r zero_le_one (fun u => (hr u).trans (by linarith [norm_nonneg u])) hf

omit [Nonempty C] in
/-- The encoded program's test class, from a class with 0 and 1, closed under maps of affine growth, holding the
    gates. -/
theorem encoded_testClass
    (hT : (∀ k, Tc k (Forward.rowGate (I.encoded S φ) (I.d + T) k)) →
      TestClass (I.encoded S φ).mat (fun _ => false) (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) Tc)
    (h0 : ∀ k, Tc k fun _ => 0) (h1 : ∀ k, Tc k fun _ => 1) (hφ : ∀ k < T, Tc (I.d + k) fun u => S.σ k * φ k u) :
    TestClass (I.encoded S φ).mat (fun _ => false) (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) Tc :=
  hT (Forward.rowGate_mem _ h0 (mem_select hg) (I.encoded_gate_mem S φ h1 (I.mem_decode hg) hφ))

/-- **TP1's VarDim master theorem with Gaussian inputs for a test class** closed under constants and maps of
    affine growth, holding the gates: per class c the limit row Z^c is TP1's Gaussian (μ^c, 0) + Bξ with
    `eqn:extendedMuSigmaCDC` [L:3806] covariance, every Borel test ψ in the class is integrable against it, and the
    class-c average of ψ is within ε of E ψ(Z^c) except with probability ≤ K (min n)⁻ˢ, every s, on every positive
    profile. -/
theorem forward_limit_of_class (hf : S.Forward T) (hφm : ∀ k < T, Measurable fun u => S.σ k * φ k u)
    (hT : (∀ k, Tc k (Forward.rowGate (I.encoded S φ) (I.d + T) k)) →
      TestClass (I.encoded S φ).mat (fun _ => false) (fun _ => 1) (Forward.rowGate (I.encoded S φ) (I.d + T)) Tc)
    (h0 : ∀ k, Tc k fun _ => 0) (h1 : ∀ k, Tc k fun _ => 1) (hφ : ∀ k < T, Tc (I.d + k) fun u => S.σ k * φ k u) :
    let Z := I.limitRow S φ T
    (∀ c, ∃ B : Fin (I.d + T) → Fin (I.d + T) → ℝ, ∀ ξ, Z c ξ = Fin.append (I.classMean c) 0 + mv B ξ) ∧
    (∀ (c : C) (i j : Fin I.d), ∫ ξ, (Z c ξ (Fin.castAdd T i) - I.classMean c i) *
      (Z c ξ (Fin.castAdd T j) - I.classMean c j) ∂stdPi (I.d + T) = ∑ l, I.classLoading c i l * I.classLoading c j l) ∧
    (∀ (c : C) (i : Fin I.d) (t : Fin T), ∫ ξ, (Z c ξ (Fin.castAdd T i) - I.classMean c i) * Z c ξ (Fin.natAdd I.d t)
      ∂stdPi (I.d + T) = 0) ∧
    (∀ (c : C) (s t : Fin T), ∫ ξ, Z c ξ (Fin.natAdd I.d s) * Z c ξ (Fin.natAdd I.d t) ∂stdPi (I.d + T) =
      if S.outputClass s = c ∧ S.outputClass t = c ∧ S.mat s = S.mat t then S.σ s * S.σ t *
        ∫ ξ, φ s (fun i => Z (S.inputClass s) ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le I.d) i)) *
          φ t (fun i => Z (S.inputClass t) ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le I.d) i)) ∂stdPi (I.d + T)
      else 0) ∧
    ∀ (c : C) (ψ : (Fin (I.d + T) → ℝ) → ℝ), Measurable ψ → Tc (I.d + T) ψ →
      Integrable (fun ξ => ψ (Z c ξ)) (stdPi (I.d + T)) ∧ ∀ ε > (0 : ℝ), ∀ s : ℕ, ProfileBound s fun n =>
        I.inputLaw S n {q | ε ≤ |I.inputAverage S φ n c ψ q - ∫ ξ, ψ (Z c ξ) ∂stdPi (I.d + T)|} := by
  intro Z
  have hT' := I.encoded_testClass S φ hg hT h0 h1 hφ
  have hm := Forward.measurable_rowGate _ (I.encoded_measProgram S φ hφm)
  obtain ⟨hv, hx, hgv⟩ := I.limitRow_cov hT' hm
  refine ⟨I.limitRow_affine S φ, hv, hx, hgv, fun c ψ hψm hψ => ⟨I.integrable_limitRow hT' hm c hψm
    (mem_select hg (I.mem_decode hg c T hψ) _ (Forward.norm_classTest_arg_le _ c)), fun ε hε s => ?_⟩⟩
  obtain ⟨K, hK⟩ := Forward.forward_rate_of_class _ (I.encoded_measProgram S φ hφm) (I.encoded_forward S φ hf) hT h0
    (mem_select hg) (I.encoded_gate_mem S φ h1 (I.mem_decode hg) hφ) c (I.measurable_encodedTest c hψm)
    (I.mem_decode hg c T hψ) hε s
  rw [← I.realLimit_encoded_eq hT' hm hf c hψm]
  exact ⟨K, fun n hn => (I.input_deviation_eq S φ hf hφm c hψm n hn ε _).trans_le (hK n hn)⟩

omit hg

omit [Nonempty C] in
/-- With pseudo-Lipschitz gates the encoded limit is TP1's E ψ(Z^c): the gates are Borel and in class 𝒫. -/
theorem realLimit_encoded_eq_pl (hf : S.Forward T)
    (hφ : ∀ k < T, ∃ L p, Limits.PseudoLipschitz (fun u => S.σ k * φ k u) L p) (c : C)
    {ψ : (Fin (I.d + T) → ℝ) → ℝ} (hψ : Measurable ψ) :
    (I.encoded S φ).realLimit (fun _ => 1) c (I.encodedTest c ψ) = ∫ ξ, ψ (I.limitRow S φ T c ξ) ∂stdPi (I.d + T) :=
  have hm := Forward.measurable_rowGate _ (I.encoded_measProgram S φ (I.measurable_gates S φ hφ))
  I.realLimit_encoded_eq (I.encoded_testClass S φ (fun _ _ hA hr hf => TPCor.polynomial_comp_of_growth hf hA hr)
    (polyClass hm) (fun _ => PolyBounded.const 0) (fun _ => PolyBounded.const 1)
    fun k hk => PolyBounded.of_pseudoLipschitz (hφ k hk).choose_spec.choose_spec) hm hf c hψ

end TensorEngine.VardimReal.GaussianInputs
