/- The induction invariant of Theorem A (P76 §5.1, (5.1)–(5.3); gap G5a) and its base case.

   At prefix length k, for the resampled row-wise program on the iid array: prefix events Ω_n with
   P(Ω_nᶜ) ≤ 𝖠/n² on which the rows are restrictedly absolutely continuous w.r.t. the limit law μ_k ((5.1)–(5.2)),
   and the C/n² rate for every Borel polynomially bounded test of the rows ((5.3)). The empty prefix satisfies it
   with Ω_n = everything (`prefixInvariant_zero`). -/
import TensorEngine.Proofs.Programs.Measurable.ACZero
import TensorEngine.Proofs.Programs.Rate.Defs

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- |f(u)| ≤ A(1 + ‖u‖)^p. -/
def PolyBounded {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop := ∃ A : ℝ, ∃ p : ℕ, ∀ u, |f u| ≤ A * (1 + ‖u‖) ^ p

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The deviation event {|(1/n) Σ_i f(g_i) − E_μ_k f| ≥ ε} of the resampled program's rows. -/
def devEvent (k n : ℕ) (f : (Fin k → ℝ) → ℝ) (ε : ℝ) : Set (Fin n → Fin k → ℝ) :=
  {E | ε ≤ |(n : ℝ)⁻¹ * ∑ i, f (GenX.resGen mat tr (rowX σ φ) k E i) - ∫ u, f u ∂(limLaw mat tr σ φ k)|}

/-- (5.1)–(5.2) at prefix length k: prefix events Ω_n with P(Ω_nᶜ) ≤ 𝖠/n² on which the rows are restrictedly
    absolutely continuous w.r.t. μ_k. -/
def PrefixEvent (k : ℕ) : Prop :=
  ∃ (Ω : ∀ n, Set (Fin n → Fin k → ℝ)) (A : ℝ≥0∞), A ≠ ∞ ∧ (∀ n, MeasurableSet (Ω n)) ∧
    (∀ n, 1 ≤ n → Limits.weightLaw n k (Ω n)ᶜ ≤ A / (n : ℝ≥0∞) ^ 2) ∧
    ∀ n, RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) (Ω n)
      fun i E => GenX.resGen mat tr (rowX σ φ) k E i

/-- **The induction invariant** at prefix length k (P76 (5.1)–(5.3)). -/
structure PrefixInvariant (k : ℕ) : Prop where
  event : PrefixEvent mat tr σ φ k
  rate : ∀ f : (Fin k → ℝ) → ℝ, Measurable f → PolyBounded f → ∀ ε > 0,
    Rate.InvSqRate fun n => Limits.weightLaw n k (devEvent mat tr σ φ k n f ε)

/-- **Base case**: the empty prefix (every row is the empty vector, μ_0 = δ). -/
theorem prefixInvariant_zero : PrefixInvariant mat tr σ φ 0 := by
  have hrow : ∀ {n : ℕ} (E : Fin n → Fin 0 → ℝ) i, GenX.resGen mat tr (rowX σ φ) 0 E i = Fin.elim0 :=
    fun _ _ => Subsingleton.elim _ _
  refine ⟨⟨fun _ => Set.univ, 0, ENNReal.zero_ne_top, fun _ => MeasurableSet.univ, fun n _ => by simp,
    fun n B hB h0 i => ?_⟩, fun f _ _ ε hε => ⟨0, ENNReal.zero_ne_top, fun n hn => ?_⟩⟩
  · rw [limLaw, Measure.dirac_apply' _ hB, Set.indicator_apply_eq_zero] at h0
    have hB0 : Fin.elim0 ∉ B := fun h => one_ne_zero (h0 h)
    simp [hrow, hB0]
  · have hn0 : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (by omega)
    have hempty : devEvent mat tr σ φ 0 n f ε = ∅ := by
      ext E
      simp only [devEvent, hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, limLaw,
        integral_dirac, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      rw [← mul_assoc, inv_mul_cancel₀ hn0, one_mul, sub_self, abs_zero]
      exact hε
    simp [hempty]

lemma RestrictedAC.mono {Ω α ι : Type*} [MeasurableSpace Ω] [MeasurableSpace α] {P : Measure Ω} {ν : Measure α}
    {A A' : Set Ω} {u : ι → Ω → α} (hac : RestrictedAC P ν A u) (h : A' ⊆ A) : RestrictedAC P ν A' u :=
  fun B hB hν i => measure_mono_null (Set.inter_subset_inter_left _ h) (hac B hB hν i)

variable {mat tr σ φ}

lemma mem_retained {k : ℕ} {ν : Measure (Fin k → ℝ)} {w : Fin (2 * M)} {j : ℕ}
    (hj : j ∈ retained mat tr σ φ ν w) : j < k ∧ cls mat tr j = w := by
  simp only [retained, Finset.mem_filter, Finset.mem_range] at hj
  exact ⟨hj.1, hj.2.1⟩

/-- **(5.2) at k + 1**: rows restrictedly absolutely continuous w.r.t. μ_k on Ω, R² integrable, and a measurable
    S ⊆ Ω of prefixes that are good (basis event with the population retained bases, s_n ≠ 0, leverages < 1)
    whenever q_* > 0: the rows at k + 1 are restrictedly absolutely continuous w.r.t. μ_(k+1) on S. -/
theorem restrictedAC_succ (hφ : ∀ a, Measurable (φ a)) {n k : ℕ} {Ω S : Set (Fin n → Fin k → ℝ)}
    (hS : MeasurableSet S) (hSΩ : S ⊆ Ω)
    (hac : RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) Ω
      fun i E => GenX.resGen mat tr (rowX σ φ) k E i)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ k) u ^ 2) (limLaw mat tr σ φ k))
    (hgood : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k) → ∀ f ∈ S, GoodPrefix mat tr (rowX σ φ)
      (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
      (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) f) :
    RestrictedAC (Limits.weightLaw n (k + 1)) (limLaw mat tr σ φ (k + 1)) (initCol ⁻¹' S)
      fun i E => GenX.resGen mat tr (rowX σ φ) (k + 1) E i := by
  have hq0 : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ k) := integral_nonneg fun _ => sq_nonneg _
  rcases hq0.eq_or_lt with hq | hq
  · exact (resGen_restricted_ac_zero hφ hac hint hq.symm).mono (Set.preimage_mono hSΩ)
  · exact resGen_restricted_ac_limLaw (meas_rowX hφ)
      hφ hS (fun j hj => mem_retained hj) (fun t ht => mem_retained ht) (hgood hq) (hac.mono hSΩ) hq

end TensorEngine.Programs.Measurable
