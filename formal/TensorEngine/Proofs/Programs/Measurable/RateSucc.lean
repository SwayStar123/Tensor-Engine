/- The rate half of the induction step and the full invariant (P76 (5.35)–(5.37), §5.8, (6.26), (6.34); gap G5a).

   For a Borel test f of a test class T at k + 1 reading one window o, F_* = K_f(a_*, √q_*) is a Borel prefix test
   in T with μ_k F_* = μ_(k+1) f ((2.4)). If o is not the window of k's output, f ignores the new coordinate, so
   F_* = f(·, 0) reads o and the deviation at k + 1 is that of F_* at k (`rate_succ_off`). Otherwise, if q_* > 0,
   the error split (5.36) bounds the deviation by the failure of the test-specific event (5.31) at order s, the
   conditional fluctuation 𝒢(s, H̄, η)/rˢ ((5.35), `cond_fluct_le`, r ≥ m the window) and the prefix rate of F_* at
   η = ε/3 ((5.37), `rate_succ_pos`), for every s. If q_* = 0, the new row is (u_i, c_*ᵀY(u_i)) on Ω_k almost surely,
   so P_(k+1) f = P_k F_* there ((5.9), `rate_succ_zero`). Hence the invariant passes from k to k + 1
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

variable {θ : ℕ → ℝ} {D : Design mat tr σ φ θ} {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
  (hφm : ∀ a, Measurable (φ a)) (hT : TestClass mat tr σ φ θ T)
include hφm hT

/-- **The rate at k + 1 off the window of k's output**: f(u) = F_*(init u), so the deviation is that at k. -/
theorem rate_succ_off {k : ℕ} (hI : PrefixInvariant D T k) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfT : T (k + 1) f) {o : D.O} (ho : D.oOut k ≠ o) (hfa : D.Adm o f) {ε : ℝ} (hε : 0 < ε) :
    D.Rate fun z => Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z o f ε) := by
  set Fs := smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) f
  have hsnoc : ∀ (u v : Fin k → ℝ) y y', (∀ j : Fin k, D.oOut j = o → u j = v j) →
      f (Fin.snoc (α := fun _ => ℝ) u y) = f (Fin.snoc (α := fun _ => ℝ) v y') := fun u v y y' h =>
    hfa _ _ fun j hj => by
      cases j using Fin.lastCases with
      | last => exact absurd (by simpa using hj) ho
      | cast l =>
        simp only [Fin.snoc_castSucc]
        exact h l (by simpa using hj)
  have hFs : ∀ u y, Fs u = f (Fin.snoc (α := fun _ => ℝ) u y) := fun u y => by
    simp [Fs, smoothStar_apply, stepRow, hsnoc u u _ y fun _ _ => rfl]
  have hFa : D.Adm o Fs := fun u v h => by
    rw [hFs u 0, hFs v 0]
    exact hsnoc u v 0 0 h
  have hμ := hT.integral_limLaw_succ hφm hf hfT
  refine D.rateClosed.mono (fun z => ?_)
    (hI.rate Fs (measurable_smoothStar hφm hf) (hT.smoothStar_mem hf hfT) o hFa ε hε)
  have e : devEvent D (k + 1) z o f ε = initCol ⁻¹' devEvent D k z o Fs ε := by
    ext E
    simp only [devEvent, Set.mem_setOf_eq, Set.mem_preimage, hμ]
    simp only [resGen_succ_row, ← hFs]
    exact Iff.rfl
  rw [e, weightLaw_initCol_preimage (measurableSet_devEvent z o (measurable_smoothStar hφm hf) ε)]

/-- **The rate at k + 1 for q_* > 0** (P76 (5.35)–(5.37)), on the window o of k's output. -/
theorem rate_succ_pos {k : ℕ} (hI : PrefixInvariant D T k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfT : T (k + 1) f) (hfa : D.Adm (D.oOut k) f) {ε : ℝ} (hε : 0 < ε) :
    D.Rate fun z => Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z (D.oOut k) f ε) := by
  refine Rate.FilterRate.of_le_add_div_pow fun s => ?_
  set ν := limLaw mat tr σ φ θ k
  set o := D.oOut k
  set η := ε / 3
  have hη : 0 < η := by positivity
  have hηe : ε = 3 * η := by
    simp only [η]
    ring
  obtain ⟨S, Hb, ⟨hSm, hS⟩, hprop⟩ := exists_param_event hφm hT hI hq hf hfT hfa s hη
  set Fs := smoothStar mat tr σ φ θ ν f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  have hFr := hI.rate Fs hFm (hT.smoothStar_mem hf hfT) o (hfa.smoothStar ν) η hη
  have hμ := hT.integral_limLaw_succ hφm hf hfT
  refine ⟨_, D.rateClosed.add hS hFr, ENNReal.ofReal (concG s Hb η), ENNReal.ofReal_ne_top, fun z => ?_⟩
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
    have e : winAvg r (fun i => f (GenX.resGen mat tr (D.X z) (k + 1) E i)) - ∫ y, f y ∂(limLaw mat tr σ φ θ (k + 1))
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
        rw [add_right_comm]
        refine add_le_add le_rfl (hfl.trans ?_)
        rw [Rate.ofReal_div_pow _ (D.r_pos z o).ne']
        exact ENNReal.div_le_div_left (pow_le_pow_left₀ zero_le (Nat.cast_le.2 (D.m_le z o)) s) _

/-- **The rate at k + 1 for q_* = 0** (P76 (5.9)): P_(k+1) f = P_k F_* on Ω_k almost surely. -/
theorem rate_succ_zero {k : ℕ} (hI : PrefixInvariant D T k)
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ k) = 0) {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f)
    (hfT : T (k + 1) f) (hfa : D.Adm (D.oOut k) f) {ε : ℝ} (hε : 0 < ε) :
    D.Rate fun z => Limits.weightLaw (D.N z) (k + 1) (devEvent D (k + 1) z (D.oOut k) f ε) := by
  set o := D.oOut k
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  have hint := hT.integrable_resStar_sq (k := k) hφm
  set Fs := smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) f
  have hFm : Measurable Fs := measurable_smoothStar hφm hf
  have hFr := hI.rate Fs hFm (hT.smoothStar_mem hf hfT) o (hfa.smoothStar _) ε hε
  have hμ := hT.integral_limLaw_succ hφm hf hfT
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφm k
  have hFz : ∀ u, Fs u = f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ θ k) u) := fun u => by
    simp [Fs, smoothStar_apply, stepRow, zeroRow, hq, meanStar_of_qStar_eq_zero hint hq]
  refine D.rateClosed.mono (fun z => ?_) (D.rateClosed.add hΩ hFr)
  have hsub : devEvent D (k + 1) z o f ε ⊆ (initCol ⁻¹' Ω z)ᶜ ∪ (initCol ⁻¹' Ω z ∩
      {E | GenX.colOf (GenX.resGen mat tr (D.X z) (k + 1) E) k
        ≠ ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ θ k) j
          • GenX.colOf (GenX.resGen mat tr (D.X z) k fun i => Fin.init (E i)) j}) ∪
      initCol ⁻¹' devEvent D k z o Fs ε := by
    intro E hE
    by_cases hEΩ : E ∈ initCol ⁻¹' Ω z
    · by_cases hcol : GenX.colOf (GenX.resGen mat tr (D.X z) (k + 1) E) k
          = ∑ j ∈ retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k), cStar mat tr σ φ (limLaw mat tr σ φ θ k) j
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
        rw [← resGen_zero_col_null hφm (D.rowWeighted z) (hac z) hint hq]
        exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _))
    _ = _ := by
        rw [weightLaw_initCol_compl (hΩm z), add_zero,
          weightLaw_initCol_preimage (measurableSet_devEvent z o hFm ε)]

/-- **The induction step** (P76 §5.1–§5.7): the invariant passes from k to k + 1. -/
theorem prefixInvariant_succ {k : ℕ} (hI : PrefixInvariant D T k) : PrefixInvariant D T (k + 1) :=
  ⟨prefixEvent_succ hφm hT hI, fun f hf hfT o hfa ε hε => by
    by_cases ho : D.oOut k = o
    · subst ho
      rcases (integral_nonneg fun _ => sq_nonneg _ : 0 ≤ qStar mat tr σ φ (limLaw mat tr σ φ θ k)).eq_or_lt with hq | hq
      · exact rate_succ_zero hφm hT hI hq.symm hf hfT hfa hε
      · exact rate_succ_pos hφm hT hI hq hf hfT hfa hε
    · exact rate_succ_off hφm hT hI hf hfT ho hfa hε⟩

variable (D) in
/-- **The invariant at every prefix length** (P76 §5.8): Ω_k with rate m⁻ˢ, restricted absolute continuity, and the
    rate m⁻ˢ for every s and every window average of every Borel test of the class T of the resampled rows. -/
theorem prefixInvariant_all : ∀ k, PrefixInvariant D T k
  | 0 => prefixInvariant_zero D T
  | k + 1 => prefixInvariant_succ hφm hT (prefixInvariant_all k)

end TensorEngine.Programs.Measurable
