/- Uniform null-set avoidance and eventual exact relations for row-wise square programs. -/
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareInstance
import TensorEngine.Proofs.Programs.Measurable.Square

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs BorelFeedback.VarDim

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Zero stability, uniform over tests**: for every s one C bounds P(∃ i, f(g_i) ≠ 0) by C/nˢ for every f
    vanishing μ_K-a.e. -/
theorem netsor_measurable_zero_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) (K s : ℕ) :
    ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[limLaw mat tr σ φ 1 K] 0 →
      ∀ n : ℕ, 1 ≤ n → matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≤ C / (n : ENNReal) ^ s := by
  have hc := rowProgram_constant (mat := mat) (tr := tr) (σ := σ) hφm hφ K
  have hV := (square_constant _ hc.standing).2 hc
  obtain ⟨C,hC,h⟩ := constant_local_zero hV (square_active_limits _) le_rfl () s
  refine ⟨C,hC,fun f hf n hn => ?_⟩
  let μ := limLaw mat tr σ φ 1 K
  let B := toMeasurable μ {u | f u ≠ 0}
  have hm : MeasurableSet B := measurableSet_toMeasurable _ _
  have h0 : (squareInstance (rowProgram mat tr σ φ)).classLaw unitScales K () B = 0 := by
    rw [Program.classLaw, square_population, rowProgram_law,
      show (squareInstance (rowProgram mat tr σ φ)).mask (k := K) () = id from funext (square_mask _),
      Measure.map_id]
    exact (measure_toMeasurable _).trans (ae_iff.1 hf)
  let b (m : ℕ) := matsLaw M m {W | ∃ i, gvarsT mat tr σ φ m K W i ∈ B}
  have bound (z : VardimReal.Forward.PosProfile Unit) : b (Width z) ≤ C / (Width z : ENNReal) ^ s := by
    simpa only [Program.observe, square_mask, square_run_same, rowProgram_run, square_active_width,
      square_minDim, Fin.isLt, true_and] using Filter.eventually_top.1 h z B hm h0
  have he := bound (squareProfile ⟨n,hn⟩)
  rw [square_width] at he
  refine (measure_mono ?_).trans he
  rintro W ⟨i,hi⟩
  exact ⟨i,subset_toMeasurable μ _ hi⟩

/-- **Rank stability**: f vanishing μ_K-a.e. (e.g. y − Σ_j b_j f_j) vanishes at every row for all large n, a.s.
    under any coupling of the widths. -/
theorem netsor_measurable_rank_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) {K : ℕ}
    {f : (Fin K → ℝ) → ℝ} (hf : f =ᵐ[limLaw mat tr σ φ 1 K] 0)
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hW : ∀ n, Measurable (W n))
    (hlaw : ∀ n, P.map (W n) = matsLaw M n) :
    ∀ᵐ ω ∂P, ∀ᶠ n in Filter.atTop, ∀ i : Fin n, f (gvarsT mat tr σ φ n K (W n ω) i) = 0 := by
  have hrate : Rate.InvSqRate fun n => matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} := by
    obtain ⟨C, hC, h⟩ := netsor_measurable_zero_stability (mat := mat) (tr := tr) (σ := σ) hφm hφ K 2
    exact ⟨C, hC, h f hf⟩
  have hsum : ∑' n, matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≠ ⊤ :=
    Rate.invSq_summable (fun _ => prob_le_one) hrate
  filter_upwards [ProgramsAS.ae_eventually_of_summable (μ := fun n => matsLaw M n)
    (A := fun n => {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0}) hsum P W hW hlaw] with ω hω
  filter_upwards [hω] with n hn i
  by_contra hi
  exact hn ⟨i, hi⟩

end TensorEngine.Programs.Measurable
