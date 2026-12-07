/- The rate half of the induction step and the full invariant (P76 (5.35)–(5.37), §5.8, (6.26), (6.34); gap G5a).

   For a Borel test f of a test class T at k + 1, F_* = K_f(a_*, √q_*) is a Borel prefix test in T with
   μ_k F_* = μ_(k+1) f ((2.4)). If q_* > 0, the error split (5.36) bounds the deviation by the failure of the
   test-specific event (5.31) at order s, the conditional fluctuation 𝒢(s, H̄, η)/rˢ ((5.35), `cond_fluct_le`, r ≥ m
   the window) and the prefix rate of F_* at η = ε/3 ((5.37), `rate_succ_pos`), for every s. If q_* = 0, the new row is (u_i, c_*ᵀY(u_i)) on Ω_k
   almost surely, so P_(k+1) f = P_k F_* there ((5.9), `rate_succ_zero`). Hence the invariant passes from k to k + 1
   (`prefixInvariant_succ`) and holds at every prefix length (`prefixInvariant_all`). -/
import TensorEngine.Proofs.Programs.Measurable.ParamEvent

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma weightLaw_initCol_preimage {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S) = Limits.weightLaw n k S := by
  rw [← Measure.map_apply (measurable_initCol n k) hS, weightLaw_map_initCol]

variable {D : Design mat tr σ φ} {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a))
  (hT : TestClass mat tr σ φ 1 T)
include hφm hT

/-- **The rate at k + 1 for q_* > 0** (P76 (5.35)–(5.37)), on the window o. -/
theorem rate_succ_pos {k : ℕ} (hI : PrefixInvariant D T k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ 1 k)) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfT : T (k + 1) f) (o : D.O) {ε : ℝ} (hε : 0 < ε) :
    D.Rate fun z => Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z o f ε) := fun s => by
  set ν := limLaw mat tr σ φ 1 k
  set η := ε / 3
  have hη : 0 < η := by positivity
  have hηe : ε = 3 * η := by
    simp only [η]
    ring
  obtain ⟨S, Hb, ⟨hSm, hS⟩, hprop⟩ := exists_param_event hφm hT hI hq hf hfT s hη o
  set Fs := smoothStar mat tr σ φ 1 ν f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  have hFr := hI.rate Fs hFm (hT.smoothStar_mem hf hfT) o η hη
  have hμ := hT.integral_limLaw_succ hφm hf hfT
  refine (((hS s).add (D.rateAt_ofReal s (concG s Hb η) fun z => D.m_le z o)).add (hFr s)).mono fun z => ?_
  set r := D.r z o
  set K := fun E i => condK mat tr (D.X z) (retained mat tr σ φ ν (cls mat tr k))
    (retained mat tr σ φ ν (oppClass mat tr k)) f (initCol E) i
  set Fl := initCol ⁻¹' S z ∩ {E | η ≤ |winAvg r fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i) - K E i|}
  have hfl : Limits.weightLaw (D.N z) (k + 1) Fl ≤ ENNReal.ofReal (concG s Hb η / r ^ s) :=
    cond_fluct_le (D.meas z) (hSm z) (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
      (fun t ht => (mem_retained_iff.1 ht).imp_right And.left)
      (fun g hg => (hprop z g hg).1) (fun g hg => (hprop z g hg).2.1) hf s (fun g hg => (hprop z g hg).2.2.1) hη
      (D.r_le z o) fun g hg => (hprop z g hg).2.2.2.1
  have hsub : devEvent D (k + 1) z o f ε ⊆ (initCol ⁻¹' S z)ᶜ ∪ Fl ∪ initCol ⁻¹' devEvent D k z o Fs η := by
    intro E hE
    by_contra hcon
    simp only [Set.mem_union, not_or, Set.mem_compl_iff, not_not, Set.mem_preimage] at hcon
    obtain ⟨⟨hES, hEF⟩, hEp⟩ := hcon
    have hZ := lt_of_not_mem_devEvent hEp
    have hY := (hprop z (initCol E) hES).2.2.2.2
    set u := fun i => GenX.resGen mat tr (D.X z) k (initCol E) i
    have hX : |winAvg r fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i) - K E i| < η :=
      not_le.1 fun h => hEF ⟨hES, h⟩
    have hY' : |winAvg r fun i => K E i - Fs (u i)| ≤ η := (abs_winAvg_le _ _).trans hY
    have e : winAvg r (fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i)) - ∫ y, f y ∂(limLaw mat tr σ φ 1 (k + 1))
        = (winAvg r fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i) - K E i)
          + (winAvg r fun i => K E i - Fs (u i)) + (winAvg r (fun i => Fs (u i)) - ∫ u, Fs u ∂ν) := by
      rw [hμ, winAvg_sub, winAvg_sub]
      ring
    have hE' : ε ≤ _ := hE
    rw [e] at hE'
    linarith [abs_add_three (winAvg r fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i) - K E i)
      (winAvg r fun i => K E i - Fs (u i)) (winAvg r (fun i => Fs (u i)) - ∫ u, Fs u ∂ν)]
  calc Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z o f ε)
      ≤ Limits.weightLaw (D.N z) (k + 1) (initCol ⁻¹' S z)ᶜ + Limits.weightLaw (D.N z) (k + 1) Fl
        + Limits.weightLaw (D.N z) (k + 1) (initCol ⁻¹' devEvent D k z o Fs η) :=
        (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    _ ≤ _ := by
        rw [weightLaw_initCol_compl (hSm z), weightLaw_initCol_preimage (measurableSet_devEvent z o hFm η)]
        exact add_le_add (add_le_add le_rfl hfl) le_rfl

/-- **The rate at k + 1 for q_* = 0** (P76 (5.9)): P_(k+1) f = P_k F_* on Ω_k almost surely. -/
theorem rate_succ_zero {k : ℕ} (hI : PrefixInvariant D T k)
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ 1 k) = 0) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfT : T (k + 1) f) (o : D.O) {ε : ℝ} (hε : 0 < ε) :
    D.Rate fun z => Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z o f ε) := by
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  have hint := hT.integrable_resStar_sq (k := k) hφm
  set Fs := smoothStar mat tr σ φ 1 (limLaw mat tr σ φ 1 k) f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  have hFr := hI.rate Fs hFm (hT.smoothStar_mem hf hfT) o ε hε
  have hμ := hT.integral_limLaw_succ hφm hf hfT
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) (θ := 1) hφm k
  have hFz : ∀ u, Fs u = f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ 1 k) u) := fun u => by
    simp [Fs, smoothStar_apply, stepRow, zeroRow, hq, meanStar_of_qStar_eq_zero hint hq]
  refine (hΩ.add hFr).mono fun z => ?_
  have hsub : devEvent D (k + 1) z o f ε ⊆ (initCol ⁻¹' Ω z)ᶜ ∪ (initCol ⁻¹' Ω z ∩
      {E | GenX.colOf (GenX.resGen mat tr (D.X z) (k + 1) E) k
        ≠ ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ 1 k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ 1 k) j
          • GenX.colOf (GenX.resGen mat tr (D.X z) k fun i => Fin.init (E i)) j}) ∪
      initCol ⁻¹' devEvent D k z o Fs ε := by
    intro E hE
    by_cases hEΩ : E ∈ initCol ⁻¹' Ω z
    · by_cases hcol : GenX.colOf (GenX.resGen mat tr (D.X z) (k + 1) E) k
          = ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ 1 k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ 1 k) j
            • GenX.colOf (GenX.resGen mat tr (D.X z) k fun i => Fin.init (E i)) j
      · refine Or.inr ?_
        have hE' : ε ≤ _ := hE
        simp only [resGen_succ_row_of_col hcol, hμ] at hE'
        simp only [← hFz] at hE'
        exact hE'
      · exact Or.inl (Or.inr ⟨hEΩ, hcol⟩)
    · exact Or.inl (Or.inl hEΩ)
  calc Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z o f ε)
      ≤ Limits.weightLaw (D.N z) (k + 1) (initCol ⁻¹' Ω z)ᶜ + 0
        + Limits.weightLaw (D.N z) (k + 1) (initCol ⁻¹' devEvent D k z o Fs ε) := by
        rw [← resGen_zero_col_null hφm (D.weighted z) (hac z) hint hq]
        exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    _ = _ := by
        rw [weightLaw_initCol_compl (hΩm z), add_zero,
          weightLaw_initCol_preimage (measurableSet_devEvent z o hFm ε)]

/-- **The induction step** (P76 §5.1–§5.7): the invariant passes from k to k + 1. -/
theorem prefixInvariant_succ {k : ℕ} (hI : PrefixInvariant D T k) : PrefixInvariant D T (k + 1) :=
  ⟨prefixEvent_succ hφm hT hI, fun f hf hfT o ε hε => by
    rcases (integral_nonneg fun _ => sq_nonneg _ : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ 1 k)).eq_or_lt with hq | hq
    · exact rate_succ_zero hφm hT hI hq.symm hf hfT o hε
    · exact rate_succ_pos hφm hT hI hq hf hfT o hε⟩

variable (D) in
/-- **The invariant at every prefix length** (P76 §5.8): Ω_k with rate m⁻ˢ, restricted absolute continuity, and the
    rate m⁻ˢ for every s and every window average of every Borel test of the class T of the resampled rows. -/
theorem prefixInvariant_all : ∀ k, PrefixInvariant D T k
  | 0 => prefixInvariant_zero D T
  | k + 1 => prefixInvariant_succ hφm hT (prefixInvariant_all k)

end TensorEngine.Programs.Measurable
