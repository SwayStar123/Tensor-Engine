/- TP3's zero and rank stability (`lemma:zerofunStability`, `thm:rankstabilitymain`) for Borel polynomially bounded
   nonlinearities and any transposes (P446 Theorem 2.1; gap G5). On the prefix event Ω, whose failure is O(n⁻ˢ) for
   every s (`PrefixEvent` of `prefixInvariant_all` on the square design), P76's restricted absolute continuity (5.2)
   keeps every row out of a fixed μ_K-null Borel set, a.s., so the bound does not depend on the test. -/
import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Zero stability, uniform over tests**: for every s one C bounds P(∃ i, f(g_i) ≠ 0) by C/nˢ for every f
    vanishing μ_K-a.e. -/
theorem netsor_measurable_zero_stability (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) (K s : ℕ) :
    ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ f : (Fin K → ℝ) → ℝ, f =ᵐ[limLaw mat tr σ φ 1 K] 0 →
      ∀ n : ℕ, 1 ≤ n → matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ≤ C / (n : ENNReal) ^ s := by
  obtain ⟨Ω, _, hrate, hac⟩ :=
    (prefixInvariant_all (squareDesign (mat := mat) (tr := tr) (σ := σ) hφm) hφm (polyClass hφm hφ) K).event
  obtain ⟨C, hC, h⟩ := hrate s
  refine ⟨C, hC, fun f hf n hn => ?_⟩
  set row : Fin n → (Fin n → Fin K → ℝ) → Fin K → ℝ := fun i E => GenX.resGen mat tr (rowX σ φ) K E i
  set A : Set (Fin n → Fin K → ℝ) := Ω ⟨n, hn⟩
  have hacA : RestrictedAC (Limits.weightLaw n K) (limLaw mat tr σ φ 1 K) A row := hac ⟨n, hn⟩
  have hAc : Limits.weightLaw n K Aᶜ ≤ C / (n : ENNReal) ^ s := Filter.eventually_top.1 h ⟨n, hn⟩
  set B : Set (Fin K → ℝ) := toMeasurable (limLaw mat tr σ φ 1 K) {u | f u ≠ 0}
  have hBm : MeasurableSet B := measurableSet_toMeasurable _ _
  have hB0 : limLaw mat tr σ φ 1 K B = 0 := (measure_toMeasurable _).trans (ae_iff.1 hf)
  set S : Set (Fin n → Fin K → ℝ) := ⋃ i : Fin n, (fun G : Fin n → Fin K → ℝ => G i) ⁻¹' B
  have hSm : MeasurableSet S := MeasurableSet.iUnion fun i => (measurable_pi_apply i) hBm
  have hsub : {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0} ⊆ gvarsT mat tr σ φ n K ⁻¹' S := fun Ws ⟨i, hi⟩ =>
    Set.mem_iUnion.2 ⟨i, subset_toMeasurable (limLaw mat tr σ φ 1 K) {u | f u ≠ 0} hi⟩
  have hzero : Limits.weightLaw n K (A ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) = 0 := by
    have heq : A ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S = ⋃ i : Fin n, A ∩ row i ⁻¹' B := by
      ext E
      simp only [S, row, Set.mem_inter_iff, Set.mem_preimage, Set.mem_iUnion]
      exact ⟨fun ⟨h1, i, h2⟩ => ⟨i, h1, h2⟩, fun ⟨i, h1, h2⟩ => ⟨h1, i, h2⟩⟩
    rw [heq, measure_iUnion_null_iff]
    exact fun i => hacA B hBm hB0 i
  calc matsLaw M n {Ws | ∃ i, f (gvarsT mat tr σ φ n K Ws i) ≠ 0}
      ≤ matsLaw M n (gvarsT mat tr σ φ n K ⁻¹' S) := measure_mono hsub
    _ = Limits.weightLaw n K (GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) := by
        rw [← Measure.map_apply (measurable_gvarsT hφm K) hSm, gvarsT_eq_rowX,
          GenX.resampleGen_law mat tr (rowX σ φ) (meas_rowX hφm) K,
          Measure.map_apply (GenX.measurable_resGen mat tr _ (meas_rowX hφm) K) hSm]
    _ ≤ Limits.weightLaw n K (A ∩ GenX.resGen mat tr (rowX σ φ) K ⁻¹' S) + Limits.weightLaw n K Aᶜ :=
        (measure_mono fun E hE => (em (E ∈ A)).imp (fun hEA => ⟨hEA, hE⟩) id).trans (measure_union_le _ _)
    _ ≤ C / (n : ENNReal) ^ s := by
        rw [hzero, zero_add]
        exact hAc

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
