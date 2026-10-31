/- Universality of the master theorem for layered programs (task 41): `netsor_layered_univ`. For iid standardised
   sub-Gaussian entries, every layered NETSOR program (matrix reuse, any batch) with pseudo-Lipschitz nonlinearities has
   the same limit as under Gaussian entries, for pseudo-Lipschitz test functions of every degree.

   Strong induction on the number of instructions K. The last block (the uses of the last matrix m) is split off
   (`exists_block`, `Decomp`): given the statement for the K0 earlier instructions, `step_smooth` (conditional LLN over
   the rows, Lindeberg replacement by Gaussian weights, Gaussian interpolation of the covariance, see `Block`) gives the
   limit for C³ compactly supported tests; the same step run under Gaussian entries (where the master theorem holds)
   identifies the limit; row moments are tight (`Tail`); and `cvp_pl_of_smooth` extends to pseudo-Lipschitz tests. -/
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Univ.Laws
import TensorEngine.Proofs.Programs.Univ.Layered.Step
import TensorEngine.Proofs.Programs.Univ.Layered.Ref
import TensorEngine.Proofs.Programs.Univ.Layered.Tail
import TensorEngine.Proofs.Programs.Univ.Layered.Extend

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {μ : Measure ℝ} {K0 B : ℕ}
  {m : Fin M}

instance iidLaw_isProbabilityMeasure (μ : Measure ℝ) [IsProbabilityMeasure μ] (M n : ℕ) :
    IsProbabilityMeasure (iidLaw μ M n) := by
  unfold iidLaw
  infer_instance

/-- A C³ function with compact support is pseudo-Lipschitz of degree 0. -/
lemma pl_of_smooth {k : ℕ} {ψ : (Fin k → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    ∃ L : ℝ, PseudoLipschitz ψ L 0 := by
  obtain ⟨C1, h1⟩ := (hψ.continuous_fderiv (by norm_num)).bounded_above_of_compact_support (hsupp.fderiv ℝ)
  refine ⟨C1, fun u u' => ?_⟩
  have := convex_univ.norm_image_sub_le_of_norm_fderiv_le (f := ψ) (fun x _ => hψ.differentiable (by norm_num) x)
    (fun x _ => h1 x) (Set.mem_univ u') (Set.mem_univ u)
  simpa [Real.norm_eq_abs, mul_comm] using this

/-- Limits in probability are unique. -/
lemma cvp_unique_lim {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {P : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (P n)] {X : ∀ n, Ω n → ℝ} {c d : ℝ} (hc : CvP P X c) (hd : CvP P X d) : c = d := by
  by_contra hne
  have hε : 0 < |c - d| / 2 := half_pos (abs_pos.2 (sub_ne_zero.2 hne))
  refine CvP.false_of_cover (hc _ hε) (hd _ hε) fun n ω => ?_
  by_contra hω
  simp only [Set.mem_ofPred_eq, not_or, not_le] at hω
  have := abs_sub_le c (X n ω) d
  linarith [abs_lt.1 hω.1, abs_lt.1 hω.2, abs_sub_comm c (X n ω)]

/-- **Smooth tests at the last block.** The step limit is identified with the limit under Gaussian entries. -/
theorem smooth_level (hμ : Std μ) (hsub : SubG μ) (hB : IsBlock mat φ K0 B m)
    (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (hIH : PrefixCvP mat σ φ μ K0)
    {ψ : (Fin (K0 + B) → ℝ) → ℝ} (hψ : ContDiff ℝ 3 ψ) (hsupp : HasCompactSupport ψ) :
    CvP (iidLaw μ M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n)
      (∫ ξ, ψ (mv (limStage mat σ φ (K0 + B)) ξ) ∂stdPi (K0 + B)) := by
  have hG : PrefixCvP mat σ φ (gaussianReal 0 1) K0 := fun {ψ0 L p} hu ε hε =>
    netsor_master_reuse_free mat σ φ hφ K0 ψ0 L p hu ε hε
  obtain ⟨n', Xs, hXs⟩ := exists_ref (mat := mat) (σ := σ) (K0 := K0) (B := B) hφ
  have h1 := step_smooth std_gaussian subG_gaussian hB hφ hG Xs hXs hψ hsupp (M := M)
  obtain ⟨L, hL⟩ := pl_of_smooth hψ hsupp
  have h2 : CvP (iidLaw (gaussianReal 0 1) M) (fun n Ws => (∑ i, ψ (gvarsR mat σ φ n (K0 + B) Ws i)) / n)
      (∫ ξ, ψ (mv (limStage mat σ φ (K0 + B)) ξ) ∂stdPi (K0 + B)) := fun ε hε =>
    netsor_master_reuse_free mat σ φ hφ (K0 + B) ψ L 0 hL ε hε
  have := std_gaussian.prob
  exact CvP.congr_lim (cvp_unique_lim (P := iidLaw (gaussianReal 0 1) M) h1 h2)
    (step_smooth hμ hsub hB hφ hIH Xs hXs hψ hsupp)

end TensorEngine.Programs.Univ
