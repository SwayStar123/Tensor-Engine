/- The universality theorem for general NETSOR⊤ programs (task 41, stage 2), over product laws. `lindeberg_univ`: for a
   PolySmooth program, a PolySmooth test function and a smooth h with bounded derivatives, `E h(c_n)` under independent
   standardised entries (entry e ~ ν n e, one class) and under Gaussian entries differ by `O(1/√n)` (the cubic bound
   `third_spd_sq` fed to the modular swap `lindeberg_of_cubic`). `master_univ_prod`: the master theorem under such a
   product family, for pseudo-Lipschitz test functions of every degree. Instances: `netsor_general_master_univ` (iid
   entries with all moments finite), `netsor_general_master_univ_subG` (sub-Gaussian), `master_univ_mix` (the matrices
   in S iid μ, the others Gaussian). -/
import TensorEngine.Proofs.Programs.Univ.Backprop.Bound
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Master
import TensorEngine.Proofs.Programs.Univ.Mix

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}
  {μ : Measure ℝ}

/-- **Lindeberg comparison for the test average.** -/
theorem lindeberg_univ {ν : (n : ℕ) → Idx M n → Measure ℝ} (hν : ∀ n e, Std (ν n e)) {m : ℕ → ℝ}
    (hm : ∀ n e, InClass m (ν n e)) (hγ : InClass m (gaussianReal 0 1)) (hφ : ∀ k, PolySmooth (φ k))
    {ψ : (Fin K → ℝ) → ℝ} (hψ : PolySmooth ψ) {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) {Ch : ℝ}
    (hCh : ∀ j, j ≤ 3 → ∀ x, |iteratedDeriv j h x| ≤ Ch) :
    ∃ C : ℝ, ∀ n, 1 ≤ n →
      |∫ W, h ((∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n) ∂prodLaw (ν n)
        - ∫ W, h ((∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n) ∂matsLaw M n| ≤ C / Real.sqrt n := by
  obtain ⟨C, hC⟩ := third_spd_sq (mat := mat) (tr := tr) (σ := σ) hφ hψ m hh hCh
  refine lindeberg_of_cubic (fun n W => h ((∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n)) (fun n => ?_)
    (fun n => ⟨Ch, fun W => by simpa using hCh 0 (by norm_num) _⟩) m (fun n e => ⟨hm n e, (hν n e).var⟩) hγ C
    fun n hn ν hν κ => hC n hn ν hν κ
  refine hh.comp (ContDiff.div_const (ContDiff.sum fun i _ => hψ.1.comp (contDiff_pi.2 fun a => ?_)) _)
  exact contDiff_gvarsT (fun k => (hφ k).1) K i a

/-- **The general NETSOR⊤ master theorem under independent non-Gaussian entries.** Every program with PolySmooth
    nonlinearities (transposes, reuse, any order), every product family of standardised entry laws in one class
    (mean 0, all absolute moments bounded by m) and every pseudo-Lipschitz test function of any degree: the test
    average converges in probability to the Gaussian limit. -/
theorem master_univ_prod {ν : (n : ℕ) → Idx M n → Measure ℝ} (hν : ∀ n e, Std (ν n e))
    (hm : ∃ m : ℕ → ℝ, ∀ n e, InClass m (ν n e)) (hφ : ∀ k, PolySmooth (φ k)) (K : ℕ)
    (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) :
    MasterConcl (fun n => prodLaw (ν n)) mat tr σ φ K ψ := by
  have := fun n e => (hν n e).prob
  obtain ⟨m₀, hm₀⟩ := hm
  obtain ⟨m, hmm, hγ⟩ := exists_inClass_gaussian m₀
  have hνm : ∀ n e, InClass m (ν n e) := fun n e => hmm _ (hm₀ n e)
  have hφl : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p := fun k => polySmooth_pseudoLipschitz (hφ k)
  have hrow : ∀ ν' : (n : ℕ) → Idx M n → Measure ℝ, (∀ n e, InClass m (ν' n e)) →
      RowMom (fun n => prodLaw (ν' n)) mat tr σ φ K := fun ν' hν' q => by
    obtain ⟨B, hB⟩ := row_moment (mat := mat) (tr := tr) (σ := σ) hφ m K q
    exact ⟨B, fun n α => hB n (ν' n) (hν' n) α⟩
  refine master_of_polySmooth hφl (fun ψ' hψ' => master_of_comparison hφl hψ' fun h hh Ch hCh => ?_)
    (hrow ν hνm) (hrow (fun _ _ => gaussianReal 0 1) fun _ _ => hγ) hψ
  obtain ⟨C, hC⟩ := lindeberg_univ (mat := mat) (tr := tr) (σ := σ) hν hνm hγ hφ hψ' hh hCh
  exact tendsto_zero_of_le_div_sqrt (C := C) fun n hn => by simpa only [abs_abs] using hC n hn

/-- **The general NETSOR⊤ master theorem under non-Gaussian entries.** Every program with PolySmooth nonlinearities
    (transposes, reuse, any order), every standardised entry law with all moments finite and every pseudo-Lipschitz
    test function of any degree: the test average converges in probability to the Gaussian limit. -/
theorem netsor_general_master_univ (hμ : Std μ) (hmom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) μ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, PolySmooth (φ k)) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ)
    (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw μ M) mat tr σ φ K ψ :=
  master_univ_prod (ν := fun _ _ => μ) (fun _ _ => hμ) ⟨_, fun _ _ => inClass_of_std hμ hmom⟩ hφ K ψ L p hψ

/-- The same for sub-Gaussian standardised entry laws. -/
theorem netsor_general_master_univ_subG (hμ : Std μ) (hs : SubG μ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, PolySmooth (φ k)) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ)
    (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw μ M) mat tr σ φ K ψ := by
  have := hμ.prob
  exact netsor_general_master_univ hμ hs.integrable_abs_pow mat tr σ φ hφ K ψ L p hψ

/-- **The master theorem under mixed laws**: the matrices in S have iid μ entries (all moments finite), the others
    are Gaussian. -/
theorem master_univ_mix (hμ : Std μ) (hmom : ∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) (S : Finset (Fin M))
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, PolySmooth (φ k)) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ)
    (hψ : PseudoLipschitz ψ L p) : MasterConcl (fun n => mixLaw μ S n) mat tr σ φ K ψ := by
  obtain ⟨m, hmm, hγ⟩ := exists_inClass_gaussian (fun k => ∫ x, |x| ^ k ∂μ)
  exact master_univ_prod (ν := fun _ e => if e.1 ∈ S then μ else gaussianReal 0 1) (fun _ e => std_mix hμ S e)
    ⟨m, fun _ e => inClass_mix (hmm _ (inClass_of_std hμ hmom)) hγ S e⟩ hφ K ψ L p hψ

end TensorEngine.Programs.Univ
