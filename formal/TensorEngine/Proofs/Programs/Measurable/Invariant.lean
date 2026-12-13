/- The induction invariant of Theorems A and B (P76 §5.1, (5.1)–(5.3), §6.4; gap G5a) and its base case.

   At prefix length k, for the resampled program of a design on the iid array: prefix events Ω_z with
   P(Ω_zᶜ) = O(m_z⁻ˢ) for every s on which the rows are restrictedly absolutely continuous w.r.t. the limit law μ_k
   ((5.1)–(5.2)), and the rate O(m_z⁻ˢ) for every s and every window-o average of every Borel test in a class T that
   reads only window o ((5.3) at every order, P76 takes s = 2; polynomially bounded for Theorem A, controlled for
   Theorem B), all eventually along the design's filter. The empty prefix satisfies it with Ω_z = everything
   (`prefixInvariant_zero`). -/
import TensorEngine.Proofs.Programs.Measurable.ACZero
import TensorEngine.Proofs.Programs.Measurable.Design
import TensorEngine.Proofs.Programs.Measurable.Moments
import TensorEngine.Proofs.Programs.Rate.Defs

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {θ : ℕ → ℝ} (D : Design mat tr σ φ θ) (T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop)

/-- The deviation event {|winAvg_(r_z(o)) f(g_i) − E_μ_k f| ≥ ε} of the resampled program's rows at z. -/
def devEvent (k : ℕ) (z : D.ι) (o : D.O) (f : (Fin k → ℝ) → ℝ) (ε : ℝ) : Set (Fin (D.N z) → Fin k → ℝ) :=
  {E | ε ≤ |winAvg (D.r z o) (fun i => f (GenX.resGen mat tr (D.X z) k E i)) - ∫ u, f u ∂(limLaw mat tr σ φ θ k)|}

/-- Fixed-test calibration of every prefix on the original resampling space. -/
def Design.polyRates : Prop :=
  ∀ k (f : (Fin k → ℝ) → ℝ), Measurable f → PolyBounded f → ∀ o : D.O, D.Adm o f → ∀ ε : ℝ, 0 < ε →
    Rate.FilterRate D.F D.m fun z => Limits.weightLaw (D.N z) k (devEvent D k z o f ε)

/-- (5.1)–(5.2) at prefix length k: prefix events Ω_z, with P(Ω_zᶜ) = O(m_z⁻ˢ) for every s, on which the rows are
    restrictedly absolutely continuous w.r.t. μ_k. -/
def PrefixEvent (k : ℕ) : Prop :=
  ∃ Ω : ∀ z, Set (Fin (D.N z) → Fin k → ℝ), (∀ z, MeasurableSet (Ω z)) ∧
    D.Rate (fun z => Limits.weightLaw (D.N z) k (Ω z)ᶜ) ∧
    ∀ z, RestrictedAC (Limits.weightLaw (D.N z) k) (limLaw mat tr σ φ θ k) (Ω z)
      fun i E => GenX.resGen mat tr (D.X z) k E i

/-- **The induction invariant** at prefix length k for the tests of class T (P76 (5.1)–(5.3)), each on its window. -/
structure PrefixInvariant (k : ℕ) : Prop where
  event : PrefixEvent D k
  rate : ∀ f : (Fin k → ℝ) → ℝ, Measurable f → T k f → ∀ o : D.O, D.Adm o f → ∀ ε : ℝ, 0 < ε →
    D.Rate fun z => Limits.weightLaw (D.N z) k (devEvent D k z o f ε)

/-- **Base case**: the empty prefix (every row is the empty vector, μ_0 = δ). -/
theorem prefixInvariant_zero : PrefixInvariant D T 0 := by
  have hrow : ∀ {n : ℕ} (X : GenX.InMap) (E : Fin n → Fin 0 → ℝ) i, GenX.resGen mat tr X 0 E i = Fin.elim0 :=
    fun _ _ _ => Subsingleton.elim _ _
  refine ⟨⟨fun _ => Set.univ, fun _ => MeasurableSet.univ, fun _ => ⟨0, ENNReal.zero_ne_top,
    Filter.Eventually.of_forall fun z => by simp⟩, fun z B hB h0 i => ?_⟩,
    fun f _ _ o _ ε hε _ => ⟨0, ENNReal.zero_ne_top, Filter.Eventually.of_forall fun z => ?_⟩⟩
  · rw [limLaw, Measure.dirac_apply' _ hB, Set.indicator_apply_eq_zero] at h0
    have hB0 : Fin.elim0 ∉ B := fun h => one_ne_zero (h0 h)
    simp [hrow, hB0]
  · have hempty : devEvent D 0 z o f ε = ∅ := by
      ext E
      simp only [devEvent, hrow, winAvg_const (D.r_pos z o) (D.r_le z o), limLaw,
        integral_dirac, sub_self, abs_zero, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      exact hε
    simp [hempty]

lemma RestrictedAC.mono {Ω α ι : Type*} [MeasurableSpace Ω] [MeasurableSpace α] {P : Measure Ω} {ν : Measure α}
    {A A' : Set Ω} {u : ι → Ω → α} (hac : RestrictedAC P ν A u) (h : A' ⊆ A) : RestrictedAC P ν A' u :=
  fun B hB hν i => measure_mono_null (Set.inter_subset_inter_left _ h) (hac B hB hν i)

/-- **(5.2) at k + 1**: rows restrictedly absolutely continuous w.r.t. μ_k on Ω, R² integrable, and a measurable
    S ⊆ Ω of prefixes that are good (basis event with the population retained bases, s_n ≠ 0, leverages < 1)
    whenever q_* > 0: the rows at k + 1 are restrictedly absolutely continuous w.r.t. μ_(k+1) on S. -/
theorem restrictedAC_succ (hφ : ∀ a, Measurable (φ a)) {n k : ℕ} {X : GenX.InMap} {w : ℕ → ℕ → ℝ}
    (hX : GenX.Meas X) (hW : RowWeighted mat tr σ φ X n w) {Ω S : Set (Fin n → Fin k → ℝ)}
    (hS : MeasurableSet S) (hSΩ : S ⊆ Ω)
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ θ k) Ω
      fun i E => GenX.resGen mat tr X k E i)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2) (limLaw mat tr σ φ θ k))
    (hgood : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k) → ∀ f ∈ S, GoodPrefix mat tr X
      (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
      (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) f) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ θ (k + 1)) (initCol ⁻¹' S)
      fun i E => GenX.resGen mat tr X (k + 1) E i := by
  have hq0 : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ θ k) := integral_nonneg fun _ => sq_nonneg _
  rcases hq0.eq_or_lt with hq | hq
  · exact (resGen_restricted_ac_zero hφ hW hac hint hq.symm).mono (Set.preimage_mono hSΩ)
  · exact resGen_restricted_ac_limLaw hX
      hφ hS (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
      (fun t ht => (mem_retained_iff.1 ht).imp_right And.left) (hgood hq) (hac.mono hSΩ) hq

end TensorEngine.Programs.Measurable
