import TensorEngine.Proofs.ProgramsAS.InitialCor
import TensorEngine.Proofs.Programs.BPLikePlus.Square

open MeasureTheory Filter Topology Finset
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs Rate
open Limits (PseudoLipschitz)

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

local notation "α" => IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K
local notation "G" => IV.gvarsV mat tr σ φ ψ

/-- Square BP-like ⁺ with jointly PL feedback has O(n⁻²) bad events and a.s. convergence under every coupling. -/
theorem netsor_bplike_plus_master_as (ro : Fin d → Bool) (hS : S.PosSemidef)
    (hμ : ∀ i, ro i = true → μ i = 0) (hro : ∀ i j, ro i ≠ ro j → S i j = 0)
    (hφ : IV.JointPLV φ) (hψ : IV.JointPLV ψ) (hBP : IV.BPLikeFeedback mat tr σ φ ψ μ S ro K) :
    ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ,
      IV.ExtendedCovariance mat tr σ φ μ S K α cov ∧
      (∀ b (hb : b ≤ K), α b = ∫ u, ψ b (fun j => α j) (IV.rowPrefix hb u) ∂(IV.ivRow (Fin.append μ 0) cov)) ∧
      (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
        CvI InvSqRate (fun n => IV.ivLaw M n μ S)
          (fun n q => (∑ j, f (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
          (∫ u, f u ∂(IV.ivRow (Fin.append μ 0) cov))) ∧
      (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
        PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
          f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
        CvI InvSqRate (fun n => IV.ivLaw M n μ S)
          (fun n q => (∑ j, f (fun b => IV.momV ψ q.1 (G n q.1 K q.2) b)
            (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
          (∫ u, f (fun b => α b) u ∂(IV.ivRow (Fin.append μ 0) cov))) ∧
      (∀ b ≤ K, CvI InvSqRate (fun n => IV.ivLaw M n μ S)
        (fun n q => IV.momV ψ q.1 (G n q.1 K q.2) b) (α b)) ∧
      ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
        (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Idx M n → ℝ)),
        (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = IV.ivLaw M n μ S) →
        (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
          ∀ᵐ ω ∂P, Tendsto (fun n => (∑ j, f (Fin.append ((q n ω).1 j)
            (G n (q n ω).1 K (q n ω).2 j))) / n) atTop (𝓝 (∫ u, f u ∂(IV.ivRow (Fin.append μ 0) cov)))) ∧
        (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
          PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
            f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
          ∀ᵐ ω ∂P, Tendsto (fun n =>
            let V := (q n ω).1
            let g := G n V K (q n ω).2
            (∑ j, f (fun b => IV.momV ψ V g b) (Fin.append (V j) (g j))) / n) atTop
            (𝓝 (∫ u, f (fun b => α b) u ∂(IV.ivRow (Fin.append μ 0) cov)))) ∧
        ∀ᵐ ω ∂P, ∀ b ≤ K, Tendsto (fun n => IV.momV ψ (q n ω).1 (G n (q n ω).1 K (q n ω).2) b)
          atTop (𝓝 (α b)) := by
  have hz := IV.opposite_output_input_zero mat tr σ φ ψ μ S K ro hμ hro hφ hψ hBP
  have hh := IV.output_eq_hat_of_orthogonal mat tr σ φ ψ μ S K hφ hz
  obtain ⟨cov, hcov, hlaw⟩ := IV.gaussian_law_of_output_hats mat tr σ φ ψ μ S K hh
  have hInt (f : (Fin (d + K) → ℝ) → ℝ) (hf : Measurable f) :
      (∫ ξ, f (IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(stdPi (d + K))) =
        ∫ u, f u ∂(IV.ivRow (Fin.append μ 0) cov) := hlaw.integral_comp hf.aestronglyMeasurable
  have hC := iv_master_complete mat tr σ μ S K Rate.rateIdeal_invSqRate hφ hψ
  have hJoint (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) {L : ℝ} {p : ℕ}
      (hf : PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
        f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p) :
      Measurable (f (fun b => α b)) := by
    have hPair : Measurable (fun u : Fin (d + K) → ℝ => ((fun b : Fin K => α b), u)) :=
      measurable_const.prodMk measurable_id
    simpa only [Function.comp_def, Fin.append_left, Fin.append_right] using
      hf.continuous.measurable.comp ((Fin.continuous_append K (d + K)).measurable.comp hPair)
  refine ⟨cov, IV.extendedCovariance_of_output_hats mat tr σ φ ψ μ S K hS hφ hh hcov hlaw, ?_,
    ?_, ?_, hC.2.2, ?_⟩
  · intro b hb
    rw [IV.momLimV_eq_row_expect mat tr σ φ ψ μ S K hφ hψ hb]
    apply hInt (fun u => ψ b (fun t => α t) (IV.rowPrefix hb u))
    exact (IV.measurable_of_jointPLV hψ b).comp
      (measurable_const.prodMk (measurable_pi_iff.2 fun i => measurable_pi_apply _))
  · intro f L p hf
    rw [← hInt f hf.continuous.measurable]
    exact hC.1 f L p hf
  · intro f L p hf
    rw [← hInt _ (hJoint f hf)]
    exact hC.2.1 f L p hf
  · intro Ω _ P q hq hqLaw
    have hAS := ((netsor_initial_vectors mat tr σ φ ψ μ S K).2.2.2.2 hφ hψ).2 P q hq hqLaw
    refine ⟨fun f L p hf => ?_, fun f L p hf => ?_, hAS.2.2⟩
    · rw [← hInt f hf.continuous.measurable]
      exact hAS.1 f L p hf
    · rw [← hInt _ (hJoint f hf)]
      exact hAS.2.1 f L p hf

end TensorEngine.ProgramsAS
