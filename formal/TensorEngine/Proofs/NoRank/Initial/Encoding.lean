import TensorEngine.Proofs.NoRank.Initial.Program
import TensorEngine.Proofs.NoRank.Initial.Uniform
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.Initial.PL

open MeasureTheory Filter Topology Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.NoRank.Initial

variable {M d r K : ℕ}

/-- Shift the moment registers past the fresh Gaussian instructions. -/
def encKernel (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (K : ℕ) (init : ℝ)
    (f : (k : ℕ) → Kernel r d k) (a : ℕ) (c : Fin r → ℝ) (m u : Fin a → ℝ) : ℝ :=
  if a < d then init else if a < d + K then IV.encPsi μ A (fixed f c) a m u else 0

def encTest (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ) (h : Kernel r d K)
    (a : Fin (r + (d + K)) → ℝ) (u : Fin (d + K) → ℝ) : ℝ :=
  h (Fin.append (fun i : Fin r => a (Fin.castAdd (d + K) i))
    fun b : Fin K => a (Fin.natAdd r (Fin.natAdd d b))) (IV.encRow μ A u K)

/-- The encoding uses only affine row maps and coordinate selections in the scalar block. -/
theorem encoding_joint (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)
    (f : (k : ℕ) → Kernel r d k) (init : ℝ) (hf : ∀ k < K, Joint (f k))
    {h : Kernel r d K} (hh : Joint h) :
    ProgramsAS.JointPLS (encKernel μ A K init f) ∧
      ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (stacked (encTest μ A h)) L p := by
  sorry

variable (P : Program M d r) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

/-- Encoding commutes with both evaluators at fixed scalar values, including singular Gaussian inputs. -/
theorem encoded_test_eq (h : Kernel r d K) :
    let A := CFC.sqrt S
    let φ := encKernel μ A K 1 P.φ
    let ψ := encKernel μ A K 0 P.ψ
    let H := encTest μ A h
    let mat := IV.encMat P.mat d
    let tr := IV.encTr P.tr d
    let σ := IV.encSig P.σ d
    (∀ n c (W : Idx (M + d) n → ℝ), sampleAverage mat tr σ φ ψ (d + K) H n c W =
      P.eval (.test h) c (IV.vOf μ A W, IV.restr W)) ∧
    ∀ c, starAverage mat tr σ φ ψ (d + K) H c = P.limit μ S (.test h) c := by
  sorry

/-- At positive widths an earlier scalar is a broadcast test and the last scalar is its defining average. -/
theorem readout_as_test (o : Readout r d K) (ho : o.Regular) (hψ : Joint (P.ψ K)) :
    ∃ h : Kernel r d K, Joint h ∧
      (∀ n, 0 < n → ∀ c (q : Draw M d n), P.eval o c q = P.eval (.test h) c q) ∧
      ∀ c, P.limit μ S o c = P.limit μ S (.test h) c := by
  sorry

/-- Regularity on the finite program gives joint continuity in the actual data and external parameters. -/
theorem continuous_eval (hφ : ∀ k < K, Joint (P.φ k))
    (hψ : ∀ b ≤ K, Joint (P.ψ b) ∨ ParameterOnly (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) (n : ℕ) :
    Continuous fun x : (Fin r → ℝ) × Draw M d n => P.eval o x.1 x.2 := by
  sorry

/-- The compact-cube estimate concerns only the Gaussian draw, so it passes through the IV law. -/
theorem iv_readout_uniform (hφ : ∀ k < K, Joint (P.φ k)) (hψ : ∀ b ≤ K, Joint (P.ψ b))
    (o : Readout r d K) (ho : o.Regular) :
    UniformLimit (fun n => IV.ivLaw M n μ S) (fun _ c q => P.eval o c q) (P.limit μ S o) := by
  sorry

/-- P68 R2 allows substitution on each good Gaussian path, at every rate of scalar convergence. -/
theorem pathLimits_joint {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Q : ∀ n, Ω → Draw M d n)
    (hQ : GaussianDraws ν μ S Q) (c₀ : Fin r → ℝ)
    (hφ : ∀ k < K, Joint (P.φ k)) (hψ : ∀ b ≤ K, Joint (P.ψ b)) :
    PathLimits P μ S ν Q K c₀ := by
  intro o ho
  obtain ⟨ht, hbad⟩ := iv_readout_uniform P μ S hφ hψ o ho
  let R := ‖c₀‖ + 1
  have hR : 0 ≤ R := add_nonneg (norm_nonneg _) zero_le_one
  have hgood := fun j : ℕ => ProgramsAS.ae_eventually_of_summable
    (hbad R hR (1 / ((j : ℝ) + 1)) (by positivity)) ν Q hQ.measurable hQ.law
  filter_upwards [ae_all_iff.2 hgood] with ω hω
  intro c hc
  have hball : ∀ᶠ n in atTop, ‖c n‖ < R :=
    hc.norm.eventually (gt_mem_nhds (show ‖c₀‖ < R from lt_add_of_pos_right _ one_pos))
  have hlim := ht.continuousAt.tendsto.comp hc
  apply Metric.tendsto_atTop.2
  intro ε hε
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt (half_pos hε)
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 hlim (ε / 2) (half_pos hε)
  apply eventually_atTop.1
  filter_upwards [hω j, hball, eventually_ge_atTop N] with n hn hcn hnN
  have he : |P.eval o (c n) (Q n ω) - P.limit μ S o (c n)| ≤ 1 / ((j : ℝ) + 1) :=
    le_of_not_gt fun h => hn ⟨c n, hcn.le, h⟩
  calc
    dist (P.eval o (c n) (Q n ω)) (P.limit μ S o c₀)
        ≤ dist (P.eval o (c n) (Q n ω)) (P.limit μ S o (c n)) +
          dist (P.limit μ S o (c n)) (P.limit μ S o c₀) := dist_triangle _ _ _
    _ < ε / 2 + ε / 2 := add_lt_add (by simpa only [Real.dist_eq] using he.trans_lt hj) (hN n hnN)
    _ = ε := add_halves ε

end TensorEngine.Programs.NoRank.Initial
