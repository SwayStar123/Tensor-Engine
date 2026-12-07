/- TP3's Z for Borel polynomially bounded φ, any transposes (gap G5a): Theorem A's limit is Ẑ + Ż read through
   eq:ExpectationPartialDer [N:222-231] (`zdot_identification`, `netsor_measurable_master_zRow`); ZDot read with
   a.e. derivatives is false (`zdot_ae_derivative_counterexample`). -/
import TensorEngine.Proofs.Programs.Measurable.IdentifyAdjoint
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit

open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}

/-- **Z is a function of Ẑ** (TP3 [N:125]): rows with the same Ẑ have the same Z. -/
theorem zRow_congr (hφm : ∀ a, Measurable (φ a)) {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) {K : ℕ} {ξ ξ' : Fin K → ℝ}
    (h : ∀ j : Fin K, zHat mat tr σ φ θ K j ξ = zHat mat tr σ φ θ K j ξ') :
    zRow mat tr σ φ θ K ξ = zRow mat tr σ φ θ K ξ' := by
  have key : ∀ k (hk : k < K), zRow mat tr σ φ θ K ξ ⟨k, hk⟩ = zRow mat tr σ φ θ K ξ' ⟨k, hk⟩ := by
    intro k
    induction k using Nat.strong_induction_on with
    | _ k ih =>
    intro hk
    obtain ⟨b, hb⟩ := zRow_eq_zHat_add hφm hT ⟨k, hk⟩
    rw [hb ξ, hb ξ', h ⟨k, hk⟩]
    refine congrArg _ (sum_congr rfl fun t _ => congrArg _ ?_)
    simp only [xRow, inp, dite_eq_left ((t.1.isLt.trans hk).le)]
    exact congrArg _ (congrArg _ (funext fun i => ih i (i.isLt.trans t.1.isLt) _))
  funext k
  exact key k k.isLt

/-- **TP3's Z** (defn:Z [N:108-134] with eq:ExpectationPartialDer [N:222-231]) for Borel polynomially bounded φ, any
    transposes: Z = `zRow K` ξ is Ẑ + Ż with Yang's Ẑ and Ż. -/
theorem zdot_identification (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) (K : ℕ) :
    (∀ ξ ξ' : Fin K → ℝ, (∀ j : Fin K, zHat mat tr σ φ 1 K j ξ = zHat mat tr σ φ 1 K j ξ') →
      zRow mat tr σ φ 1 K ξ = zRow mat tr σ φ 1 K ξ') ∧
    IsGaussian ((stdPi K).map fun ξ (j : Fin K) => zHat mat tr σ φ 1 K j ξ) ∧
    (∀ j : Fin K, ∫ ξ, zHat mat tr σ φ 1 K j ξ ∂(stdPi K) = 0) ∧
    (∀ i j : Fin K, ∫ ξ, zHat mat tr σ φ 1 K i ξ * zHat mat tr σ φ 1 K j ξ ∂(stdPi K)
      = if cls mat tr i = cls mat tr j then ∫ ξ, xRow mat tr σ φ 1 K i ξ * xRow mat tr σ φ 1 K j ξ ∂(stdPi K) else 0) ∧
    (∀ w : Fin (2 * M),
      IndepFun (fun ξ (j : Fin K) => if cls mat tr j = w then zHat mat tr σ φ 1 K j ξ else 0)
        (fun ξ (j : Fin K) => if cls mat tr j = w then 0 else zHat mat tr σ φ 1 K j ξ) (stdPi K)) ∧
    ∀ k : Fin K,
      (∃ b : oppIdx mat tr k → ℝ, ∀ ξ,
        zRow mat tr σ φ 1 K ξ k = zHat mat tr σ φ 1 K k ξ + ∑ t, b t * xRow mat tr σ φ 1 K t ξ) ∧
      (∀ t : oppIdx mat tr k,
        ∫ ξ, xRow mat tr σ φ 1 K t ξ * (zRow mat tr σ φ 1 K ξ k - zHat mat tr σ φ 1 K k ξ) ∂(stdPi K)
        = ∫ ξ, zHat mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K k ξ ∂(stdPi K)) ∧
      (∀ a : oppIdx mat tr k → ℝ,
        (Matrix.of fun t t' : oppIdx mat tr k =>
          ∫ ξ, xRow mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K t' ξ ∂(stdPi K)) *ᵥ a
          = (fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K k ξ ∂(stdPi K)) →
        (fun ξ => zRow mat tr σ φ 1 K ξ k - zHat mat tr σ φ 1 K k ξ) =ᵐ[stdPi K]
          fun ξ => ∑ t, a t * xRow mat tr σ φ 1 K t ξ) ∧
      (Matrix.of fun t t' : oppIdx mat tr k =>
        ∫ ξ, xRow mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K t' ξ ∂(stdPi K)) *ᵥ
          (cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun t t' : oppIdx mat tr k =>
            ∫ ξ, xRow mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K t' ξ ∂(stdPi K)) *ᵥ
              fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K k ξ ∂(stdPi K))
        = (fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K k ξ ∂(stdPi K)) ∧
      (fun ξ => zRow mat tr σ φ 1 K ξ k - zHat mat tr σ φ 1 K k ξ) =ᵐ[stdPi K]
        fun ξ => ∑ t, (cfc (·⁻¹ : ℝ → ℝ) (Matrix.of fun t t' : oppIdx mat tr k =>
          ∫ ξ, xRow mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K t' ξ ∂(stdPi K)) *ᵥ
            fun t : oppIdx mat tr k => ∫ ξ, zHat mat tr σ φ 1 K t ξ * xRow mat tr σ φ 1 K k ξ ∂(stdPi K)) t
          * xRow mat tr σ φ 1 K t ξ := by
  have hT := polyClass (mat := mat) (tr := tr) (σ := σ) (θ := 1) hφm hφ
  refine ⟨fun _ _ => zRow_congr hφm hT, isGaussian_zHat K, fun j => integral_zHat K j, integral_zHat_mul hφm hT,
    indepFun_zHat K, fun k => ?_⟩
  obtain ⟨hsol, hpinv⟩ := dot_normal hφm hT (fun _ _ _ => rfl) k
  rw [Pi.one_apply, one_smul] at hsol hpinv
  refine ⟨zRow_eq_zHat_add hφm hT k, fun t => ?_, hsol, hpinv, hsol _ hpinv⟩
  have h := adjoint hφm hT (fun _ _ _ => rfl) k k.isLt t (t.1.isLt.trans k.isLt) t.2
  rw [l2B_apply, l2B_apply, Pi.one_apply, one_mul] at h
  refine (integral_congr_ae (ae_of_all _ fun ξ => ?_)).trans h
  rw [coe_dotL]
  rfl

/-- **TP3's NETSOR⊤ Master Theorem** [N:186-200] with the Z of `zdot_identification`: for a Borel polynomially bounded
    test ψ, P(|(1/n)Σ_i ψ(g_i) − E ψ(Z)| ≥ ε) = O(n⁻²). -/
theorem netsor_measurable_master_zRow (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) {K : ℕ}
    {ψ : (Fin K → ℝ) → ℝ} (hψm : Measurable ψ) (hψ : PolyBounded ψ) :
    Integrable (fun ξ => ψ (zRow mat tr σ φ 1 K ξ)) (stdPi K) ∧ ∀ ε, 0 < ε →
      Rate.InvSqRate fun n => matsLaw M n {Ws | ε ≤
        |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - ∫ ξ, ψ (zRow mat tr σ φ 1 K ξ) ∂(stdPi K)|} := by
  have hz := measurable_zRow (mat := mat) (tr := tr) (σ := σ) (θ := 1) hφm K
  have hint := (polyClass (mat := mat) (tr := tr) (σ := σ) (θ := 1) hφm hφ).integrable hψm hψ
  have e : ∫ u, ψ u ∂(limLaw mat tr σ φ 1 K) = ∫ ξ, ψ (zRow mat tr σ φ 1 K ξ) ∂(stdPi K) := by
    rw [limLaw_eq_map_zRow hφm K, integral_map hz.aemeasurable hψm.aestronglyMeasurable]
  rw [limLaw_eq_map_zRow hφm K] at hint
  refine ⟨(integrable_map_measure hψm.aestronglyMeasurable hz.aemeasurable).1 hint, fun ε hε => ?_⟩
  rw [← e]
  exact (netsor_measurable_master_rate hφm hφ hψm hψ hε).invSqRate

/-- 𝟏{u₀ > 0} has derivative 0 off the hyperplane u₀ = 0. -/
lemma hasFDerivAt_phiW_one {v : Fin 1 → ℝ} (hv : v 0 ≠ 0) :
    HasFDerivAt (phiW 1) (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) v := by
  have hc : Continuous fun u : Fin 1 → ℝ => u 0 := continuous_apply 0
  rcases hv.lt_or_gt with h | h
  · refine (hasFDerivAt_const 0 v).congr_of_eventuallyEq ?_
    filter_upwards [(hc.isOpen_preimage _ isOpen_Iio).mem_nhds h] with u (hu : u 0 < 0)
    simp [phiW, not_lt.2 hu.le]
  · refine (hasFDerivAt_const 1 v).congr_of_eventuallyEq ?_
    filter_upwards [(hc.isOpen_preimage _ isOpen_Ioi).mem_nhds h] with u (hu : 0 < u 0)
    simp [phiW, hu]

/-- **The a.e.-derivative reading of TP3's ZDot is false** (g⁰ = W1/√n, g¹ = Wᵀ𝟏{g⁰ > 0}/√n): the a.e. derivative of
    φ₁ = 𝟏{u₀ > 0} is 0 and Ẑ^{g¹} is centred, so that reading gives E Z^{g¹} = 0, while the averages of g¹ converge at
    rate n⁻ˢ, every s, to E_μ₂ g¹ > 0. -/
theorem zdot_ae_derivative_counterexample :
    (∀ v : Fin 1 → ℝ, v 0 ≠ 0 → HasFDerivAt (phiW 1) (0 : (Fin 1 → ℝ) →L[ℝ] ℝ) v) ∧
    ∫ ξ, zHat (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) phiW 1 2 1 ξ ∂(stdPi 2) = 0 ∧
    (∀ ε, 0 < ε → Rate.FastRate fun n => matsLaw 1 n {Ws | ε ≤
      |(∑ i, gvarsT (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) phiW n 2 Ws i 1) / n
        - ∫ u, u 1 ∂(limLaw (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) phiW 1 2)|}) ∧
    0 < ∫ u, u 1 ∂(limLaw (fun _ : ℕ => (0 : Fin 1)) (fun k => decide (k = 1)) (fun _ => 1) phiW 1 2) := by
  obtain ⟨-, -, hd, hmean⟩ := witness_stein
  refine ⟨fun v hv => hasFDerivAt_phiW_one hv, integral_zHat 2 1, fun ε hε => ?_, hmean ▸ hd⟩
  exact netsor_measurable_master_rate witness_hyps.1 witness_hyps.2.1 (measurable_pi_apply 1)
    ⟨1, 1, fun u => by simpa using (norm_le_pi_norm u 1).trans (le_add_of_nonneg_left zero_le_one)⟩ hε

end TensorEngine.Programs.Measurable
