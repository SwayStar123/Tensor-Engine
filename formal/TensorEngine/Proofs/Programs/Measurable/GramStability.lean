/- Gram stability of Borel features on the square, moment-free instance. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareRank
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Programs.Measurable.RankStability

open MeasureTheory Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

open BorelFeedback.VarDim

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Gram rank stability at rate n⁻ˢ**: P(ker K_n ≠ ker K*) ≤ C/nˢ, K_n = (1/n) Σ_i ψ(g_i)ψ(g_i)ᵀ, K* = E_μ_K ψψᵀ. -/
theorem netsor_measurable_gram_rank_stability_rate (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
    {K l : ℕ} {ψ : Fin l → (Fin K → ℝ) → ℝ} (hψm : ∀ a, Measurable (ψ a)) (hψ : ∀ a, PolyBounded (ψ a)) (s : ℕ) :
    ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n → matsLaw M n {Ws |
      LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          (∑ i, ψ a (gvarsT mat tr σ φ n K Ws i) * ψ b (gvarsT mat tr σ φ n K Ws i)) / n))
        ≠ LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K)))} ≤ C / (n : ENNReal) ^ s := by
  let Y (u : Fin K → ℝ) (i : Fin l) := ψ i u
  let μ := limLaw mat tr σ φ 1 K
  let A := Matrix.of fun i j => ∫ u, Y u i * Y u j ∂μ
  have hL (i : Fin l) : MemLp (ψ i) 2 μ := by
    apply (memLp_two_iff_integrable_sq (hψm i).aestronglyMeasurable).2
    exact (polyClass hφm hφ).integrable ((hψm i).pow_const 2) (by simpa only [sq] using (hψ i).mul (hψ i))
  have hker : BorelFeedback.borelKernel (rowProgram mat tr σ φ) Y = BorelFeedback.matrixKer A := by
    unfold BorelFeedback.borelKernel
    rw [rowProgram_law]
    have he : {v | ∀ᵐ u ∂μ, ∑ j, v j * Y u j = 0} =
        (BorelFeedback.matrixKer A : Set (Fin l → ℝ)) :=
      Set.ext fun v => (window_population_kernel (Z := Y) hL v).symm
    rw [he, Submodule.span_eq]
  obtain ⟨C,hC,h⟩ := square_borel_gram (rowProgram_constant (mat := mat) (tr := tr) (σ := σ) hφm hφ K)
    Y (measurable_pi_iff.2 hψm) s
  refine ⟨C,hC,fun n hn => (measure_mono ?_).trans (h n hn)⟩
  intro W hW
  left
  simpa only [BorelFeedback.empiricalGram, BorelFeedback.avg, rowProgram_run, winAvg_self, hker,
    BorelFeedback.matrixKer, A, μ, Y, div_eq_inv_mul, Set.mem_setOf_eq] using hW

/-- **Gram rank stability, a.s.**: under any coupling, ker K_n = ker K* for all large n. -/
theorem netsor_measurable_gram_rank_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
    {K l : ℕ} {ψ : Fin l → (Fin K → ℝ) → ℝ} (hψm : ∀ a, Measurable (ψ a)) (hψ : ∀ a, PolyBounded (ψ a))
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop,
      LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          (∑ i, ψ a (gvarsT mat tr σ φ n K (W n ω) i) * ψ b (gvarsT mat tr σ φ n K (W n ω) i)) / n))
        = LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
          ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K))) := by
  set bad : ∀ n, Set (Idx M n → ℝ) := fun n => {Ws |
    LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
        (∑ i, ψ a (gvarsT mat tr σ φ n K Ws i) * ψ b (gvarsT mat tr σ φ n K Ws i)) / n))
      ≠ LinearMap.ker (Matrix.toLin' (Matrix.of fun a b : Fin l =>
        ∫ u, ψ a u * ψ b u ∂(limLaw mat tr σ φ 1 K)))}
  have hrate : Rate.InvSqRate fun n => matsLaw M n (bad n) :=
    netsor_measurable_gram_rank_stability_rate (mat := mat) (tr := tr) (σ := σ) hφm hφ hψm hψ 2
  have hsum : ∑' n, matsLaw M n (bad n) ≠ ⊤ := Rate.invSq_summable (fun _ => prob_le_one) hrate
  filter_upwards [ProgramsAS.ae_eventually_of_summable (μ := fun n => matsLaw M n) (A := bad) hsum P W hW hlaw]
    with ω hω
  filter_upwards [hω] with n hn
  by_contra hne
  exact hn hne

end TensorEngine.Programs.Measurable
