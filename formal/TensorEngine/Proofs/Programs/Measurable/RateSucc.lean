/- The rate half of the induction step and the full invariant (P76 (5.35)–(5.37), §5.8; gap G5a).

   For a Borel polynomially bounded test f at k + 1, F_* = K_f(a_*, √q_*) is a Borel polynomially bounded prefix test
   with μ_k F_* = μ_(k+1) f ((2.4)). If q_* > 0, the error split (5.36) bounds the deviation by the failure of the
   test-specific event (5.31), the conditional fluctuation 𝒢(H̄, η)/n² ((5.35), `cond_fluct_le`) and the prefix rate of
   F_* at η = ε/3 ((5.37), `rate_succ_pos`). If q_* = 0, the new row is (u_i, c_*ᵀY(u_i)) on Ω_k almost surely, so
   P_(k+1) f = P_k F_* there ((5.9), `rate_succ_zero`). Hence the invariant passes from k to k + 1
   (`prefixInvariant_succ`) and holds at every prefix length (`prefixInvariant_all`). -/
import TensorEngine.Proofs.Programs.Measurable.ParamEvent

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

lemma ofReal_div_sq_le (c : ℝ) {n : ℕ} (hn : 1 ≤ n) :
    ENNReal.ofReal (c / n ^ 2) ≤ ENNReal.ofReal c / (n : ℝ≥0∞) ^ 2 := by
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow (Nat.cast_nonneg n), ENNReal.ofReal_natCast]

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma weightLaw_initCol_preimage {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S) = Limits.weightLaw n k S := by
  rw [← Measure.map_apply (measurable_initCol n k) hS, weightLaw_map_initCol]

variable (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
include hφm hφ

/-- (2.4) for a Borel polynomially bounded test: μ_(k+1) f = μ_k F_*. -/
lemma integral_limLaw_succ_of_poly {k : ℕ} {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f) (hfb : PolyBounded f) :
    ∫ y, f y ∂(limLaw mat tr σ φ (k + 1)) =
      ∫ u, smoothStar mat tr σ φ (limLaw mat tr σ φ k) f u ∂(limLaw mat tr σ φ k) :=
  integral_limLaw_succ hφm hf ((polyMoments_limLaw hφm hφ (k + 1)).integrable hf.aestronglyMeasurable hfb)

/-- **The rate at k + 1 for q_* > 0** (P76 (5.35)–(5.37)). -/
theorem rate_succ_pos {k : ℕ} (hI : PrefixInvariant mat tr σ φ k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k)) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfb : PolyBounded f) {ε : ℝ} (hε : 0 < ε) :
    Rate.InvSqRate fun n => Limits.weightLaw n (k + 1) (devEvent mat tr σ φ (k + 1) n f ε) := by
  set ν := limLaw mat tr σ φ k
  set η := ε / 3
  have hη : 0 < η := by positivity
  have hηe : ε = 3 * η := by
    simp only [η]
    ring
  obtain ⟨S, Hb, ⟨hSm, CS, hCS, hS⟩, hprop⟩ := exists_param_event hφm hφ hI hq hf hfb hη
  set Fs := smoothStar mat tr σ φ ν f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  obtain ⟨CF, hCF, hFr⟩ := hI.rate Fs hFm (polyBounded_smoothStar hφ hfb) η hη
  have hμ := integral_limLaw_succ_of_poly (mat := mat) (tr := tr) (σ := σ) hφm hφ hf hfb
  refine ⟨CS + ENNReal.ofReal (concG Hb η) + CF, by simp [hCS, hCF], fun n hn => ?_⟩
  set Fl := initCol ⁻¹' S n ∩ {E | η ≤ |(n : ℝ)⁻¹ * ∑ i, (f (GenX.resGen mat tr (rowX σ φ) (k + 1) E i) -
    condK mat tr (rowX σ φ) (retained mat tr σ φ ν (cls mat tr k)) (retained mat tr σ φ ν (oppClass mat tr k)) f
      (initCol E) i)|}
  have hfl : Limits.weightLaw n (k + 1) Fl ≤ ENNReal.ofReal (concG Hb η / n ^ 2) :=
    cond_fluct_le (meas_rowX hφm) (hSm n) (fun j hj => mem_retained hj) (fun t ht => mem_retained ht)
      (fun g hg => (hprop n g hg).1) (fun g hg => (hprop n g hg).2.1) hf (fun g hg => (hprop n g hg).2.2.1) hη
      fun g hg => (hprop n g hg).2.2.2.1
  have hsub : devEvent mat tr σ φ (k + 1) n f ε ⊆
      (initCol ⁻¹' S n)ᶜ ∪ Fl ∪ initCol ⁻¹' devEvent mat tr σ φ k n Fs η := by
    intro E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, Set.mem_compl_iff, not_not, Set.mem_preimage] at hcon
    obtain ⟨⟨hES, hEF⟩, hEp⟩ := hcon
    have hZ := lt_of_not_mem_devEvent hEp
    have hY := (hprop n (initCol E) hES).2.2.2.2
    set K := fun i => condK mat tr (rowX σ φ) (retained mat tr σ φ ν (cls mat tr k))
      (retained mat tr σ φ ν (oppClass mat tr k)) f (initCol E) i
    set u := fun i => GenX.resGen mat tr (rowX σ φ) k (initCol E) i
    have hX : |(n : ℝ)⁻¹ * ∑ i, (f (GenX.resGen mat tr (rowX σ φ) (k + 1) E i) - K i)| < η :=
      not_le.1 fun h => hEF ⟨hES, h⟩
    have hY' : |(n : ℝ)⁻¹ * ∑ i, (K i - Fs (u i))| ≤ η := by
      rw [abs_mul, abs_of_nonneg (inv_nonneg.2 (Nat.cast_nonneg n))]
      exact (mul_le_mul_of_nonneg_left (abs_sum_le_sum_abs _ _) (by positivity)).trans hY
    have e : (n : ℝ)⁻¹ * ∑ i, f (GenX.resGen mat tr (rowX σ φ) (k + 1) E i) - ∫ y, f y ∂(limLaw mat tr σ φ (k + 1))
        = (n : ℝ)⁻¹ * ∑ i, (f (GenX.resGen mat tr (rowX σ φ) (k + 1) E i) - K i)
          + (n : ℝ)⁻¹ * ∑ i, (K i - Fs (u i)) + ((n : ℝ)⁻¹ * ∑ i, Fs (u i) - ∫ u, Fs u ∂ν) := by
      rw [hμ, sum_sub_distrib, sum_sub_distrib]
      ring
    have hE' : ε ≤ _ := hE
    rw [e] at hE'
    linarith [abs_add_three ((n : ℝ)⁻¹ * ∑ i, (f (GenX.resGen mat tr (rowX σ φ) (k + 1) E i) - K i))
      ((n : ℝ)⁻¹ * ∑ i, (K i - Fs (u i))) ((n : ℝ)⁻¹ * ∑ i, Fs (u i) - ∫ u, Fs u ∂ν)]
  have hFsm := measurableSet_devEvent (mat := mat) (tr := tr) (meas_rowX (σ := σ) hφm) hFm (n := n) η
  calc Limits.weightLaw n (k + 1) (devEvent mat tr σ φ (k + 1) n f ε)
      ≤ Limits.weightLaw n (k + 1) (initCol ⁻¹' S n)ᶜ + Limits.weightLaw n (k + 1) Fl
        + Limits.weightLaw n (k + 1) (initCol ⁻¹' devEvent mat tr σ φ k n Fs η) :=
        (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    _ ≤ CS / (n : ℝ≥0∞) ^ 2 + ENNReal.ofReal (concG Hb η) / (n : ℝ≥0∞) ^ 2 + CF / (n : ℝ≥0∞) ^ 2 := by
        rw [weightLaw_initCol_compl (hSm n), weightLaw_initCol_preimage hFsm]
        exact add_le_add (add_le_add (hS n hn) (hfl.trans (ofReal_div_sq_le _ hn))) (hFr n hn)
    _ = _ := by rw [ENNReal.add_div, ENNReal.add_div]

/-- **The rate at k + 1 for q_* = 0** (P76 (5.9)): P_(k+1) f = P_k F_* on Ω_k almost surely. -/
theorem rate_succ_zero {k : ℕ} (hI : PrefixInvariant mat tr σ φ k)
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ k) = 0) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfb : PolyBounded f) {ε : ℝ} (hε : 0 < ε) :
    Rate.InvSqRate fun n => Limits.weightLaw n (k + 1) (devEvent mat tr σ φ (k + 1) n f ε) := by
  obtain ⟨Ω, A, hA, hΩm, hΩ, hac⟩ := hI.event
  have hint := integrable_resStar_sq (mat := mat) (tr := tr) (σ := σ) hφm hφ k
  set Fs := smoothStar mat tr σ φ (limLaw mat tr σ φ k) f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  obtain ⟨CF, hCF, hFr⟩ := hI.rate Fs hFm (polyBounded_smoothStar hφ hfb) ε hε
  have hμ := integral_limLaw_succ_of_poly (mat := mat) (tr := tr) (σ := σ) hφm hφ hf hfb
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) hφm k
  have hFz : ∀ u, Fs u = f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ k) u) := fun u => by
    simp [Fs, smoothStar_apply, stepRow, zeroRow, hq, meanStar_of_qStar_eq_zero hint hq]
  refine ⟨A + CF, ENNReal.add_ne_top.2 ⟨hA, hCF⟩, fun n hn => ?_⟩
  have hsub : devEvent mat tr σ φ (k + 1) n f ε ⊆ (initCol ⁻¹' Ω n)ᶜ ∪ (initCol ⁻¹' Ω n ∩
      {E | GenX.colOf (GenX.resGen mat tr (rowX σ φ) (k + 1) E) k ≠ ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k),
        cStar mat tr σ φ (limLaw mat tr σ φ k) j • GenX.colOf (GenX.resGen mat tr (rowX σ φ) k fun i => Fin.init (E i)) j}) ∪
      initCol ⁻¹' devEvent mat tr σ φ k n Fs ε := by
    intro E hE
    by_cases hEΩ : E ∈ initCol ⁻¹' Ω n
    · by_cases hcol : GenX.colOf (GenX.resGen mat tr (rowX σ φ) (k + 1) E) k = ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ k)
          (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ k) j • GenX.colOf (GenX.resGen mat tr (rowX σ φ) k fun i => Fin.init (E i)) j
      · refine Or.inr ?_
        have hE' : ε ≤ _ := hE
        simp only [resGen_succ_row_of_col hcol, hμ] at hE'
        simp only [← hFz] at hE'
        exact hE'
      · exact Or.inl (Or.inr ⟨hEΩ, hcol⟩)
    · exact Or.inl (Or.inl hEΩ)
  calc Limits.weightLaw n (k + 1) (devEvent mat tr σ φ (k + 1) n f ε)
      ≤ Limits.weightLaw n (k + 1) (initCol ⁻¹' Ω n)ᶜ + 0
        + Limits.weightLaw n (k + 1) (initCol ⁻¹' devEvent mat tr σ φ k n Fs ε) := by
        rw [← resGen_zero_col_null hφm (hac n) hint hq]
        exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    _ ≤ A / (n : ℝ≥0∞) ^ 2 + CF / (n : ℝ≥0∞) ^ 2 := by
        rw [weightLaw_initCol_compl (hΩm n), add_zero,
          weightLaw_initCol_preimage (measurableSet_devEvent (meas_rowX (σ := σ) hφm) hFm ε)]
        exact add_le_add (hΩ n hn) (hFr n hn)
    _ = _ := (ENNReal.add_div).symm

/-- **The induction step** (P76 §5.1–§5.7): the invariant passes from k to k + 1. -/
theorem prefixInvariant_succ {k : ℕ} (hI : PrefixInvariant mat tr σ φ k) : PrefixInvariant mat tr σ φ (k + 1) :=
  ⟨prefixEvent_succ hφm hφ hI, fun f hf hfb ε hε => by
    rcases (integral_nonneg fun _ => sq_nonneg _ : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ k)).eq_or_lt with hq | hq
    · exact rate_succ_zero hφm hφ hI hq.symm hf hfb hε
    · exact rate_succ_pos hφm hφ hI hq hf hfb hε⟩

/-- **The invariant at every prefix length** (P76 §5.8): Ω_k with rate n⁻², restricted absolute continuity, and the
    C/n² rate for every Borel polynomially bounded test of the resampled rows. -/
theorem prefixInvariant_all : ∀ k, PrefixInvariant mat tr σ φ k
  | 0 => prefixInvariant_zero mat tr σ φ
  | k + 1 => prefixInvariant_succ hφm hφ (prefixInvariant_all k)

end TensorEngine.Programs.Measurable
