import TensorEngine.Proofs.VardimRate.BorelTails.PositivePrefix

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)

/-- At zero stages use exact relations and at positive stages use test-specific, past-measurable good events. -/
structure StageBudget (k : ℕ) : Prop where
  monotoneRow : ∀ j, Monotone (R j)
  monotoneInput : ∀ j, Monotone (X j)
  integrable : ∀ f, Measurable f → G (k+1) f → Integrable f (limLaw mat tr σ φ θ (k+1))
  residual : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
    (limLaw mat tr σ φ θ k)
  step : ∃ L > (0 : ℝ), ∀ r ≥ 1, r ≤ L * R k r ∧
    (∀ j < k, mat j = mat k → tr j = tr k → R j r ≤ L * R k r) ∧
    (∀ j < k, mat j = mat k → tr j ≠ tr k → X j r ≤ L * R k r)
  gate : ∀ K > (0 : ℝ), ∃ L > (0 : ℝ), ∀ r ≥ 1, ∀ u : Fin (k+1) → ℝ,
    (∀ j, |u j| ≤ K * R j r) → |inp σ φ (k+1) (k+1) u| ≤ L * X (k+1) r
  grammar : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
    G k (fun u => inp σ φ k j u * inp σ φ k l u)
  cross : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
    G k (fun u => eg u t * inp σ φ k j u)
  clip : ∀ f, G (k+1) f → ∀ K > (0 : ℝ), ∃ Y : (Fin (k+1) → ℝ) → ℝ, Measurable Y ∧
    (∀ z, 0 ≤ Y z) ∧ Integrable Y (Programs.stdPi (k+1)) ∧
    (∃ C > (0 : ℝ), ∃ c > (0 : ℝ), ∀ t ≥ 0,
      Programs.stdPi (k+1) {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(c * H.eval t)))) ∧
    ∀ (e u : Fin (k+1) → ℝ),
      (∀ j, |u j| ≤ K * R j (1 + ‖e‖)) → |f u| ≤ Y e
  zero : ∀ f, G (k+1) f →
    G k (fun u => f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) (limLaw mat tr σ φ θ k) u))
  max_leverage : ∀ c > (0 : ℝ), Cheap A H fun z => Limits.weightLaw (A.N z) k
    {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
      ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (X j (1 + ‖E i‖)) ^ 2}

/-- At prefix zero the first gate is a deterministic constant with its declared input envelope. -/
def SeedEnvelope (_ : Design mat tr σ φ θ) (X : ℕ → ℝ → ℝ) : Prop :=
  ∃ K > (0 : ℝ), |inp σ φ 0 0 Fin.elim0| ≤ K * X 0 1

/-- The empty program's output rows are deterministic. -/
lemma borel_tail_prefix_zero (hbase : SeedEnvelope A X) : BorelTailInvariant A H G R X 0 := by
  obtain ⟨B, hB, hseed⟩ := hbase
  have hrow (z : A.ι) (E : Fin (A.N z) → Fin 0 → ℝ) (i : Fin (A.N z)) :
      prefixRows A 0 z E i = Fin.elim0 := Subsingleton.elim _ _
  have ht (f : (Fin 0 → ℝ) → ℝ) (o : A.O) (ε : ℝ) (hε : 0 < ε) :
      Cheap A H (fun z => Limits.weightLaw (A.N z) 0 (devEvent A 0 z o f ε)) := by
    refine ⟨1, one_pos, 1, one_pos, Filter.Eventually.of_forall fun z => ?_⟩
    have he : devEvent A 0 z o f ε = ∅ := by
      ext E
      simp only [devEvent, hrow, winAvg_const (A.r_pos z o) (A.r_le z o), limLaw,
        integral_dirac, sub_self, abs_zero, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false, not_le]
      exact hε
    change Limits.weightLaw (A.N z) 0 (devEvent A 0 z o f ε) ≤ _
    rw [he, measure_empty]
    exact zero_le
  refine ⟨⟨fun _ => Set.univ, fun _ => MeasurableSet.univ, ?_, ?_, B, hB, ?_⟩,
    fun f _ _ o _ ε hε => ht f o ε hε, fun f _ _ o _ ε hε => ht f o ε hε⟩
  · refine ⟨1, one_pos, 1, one_pos, Filter.Eventually.of_forall fun z => ?_⟩
    simp
  · intro z S hS hnull i
    rw [limLaw, Measure.dirac_apply' _ hS, Set.indicator_apply_eq_zero] at hnull
    have hn : Fin.elim0 ∉ S := fun h => one_ne_zero (hnull h)
    simp [hrow, hn]
  · intro z E _
    refine ⟨fun j => Fin.elim0 j, fun i => ⟨fun j => Fin.elim0 j, ?_⟩⟩
    intro j hj
    have hj' : j = 0 := Nat.eq_zero_of_le_zero hj
    subst j
    have hnorm : ‖E i‖ = 0 := by rw [show E i = 0 from Subsingleton.elim _ _, norm_zero]
    simpa only [hrow, hnorm, add_zero] using hseed

/-- Structural step: exact zero propagation or positive regression, AC, and bounded coefficients/envelopes. -/
lemma borel_tail_structural_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hI : BorelTailInvariant A H G R X k) (hB : StageBudget A H G R X k)
    (hp : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k) →
      ∃ S : ∀ z, Set (Fin (A.N z) → Fin k → ℝ), (∀ z, MeasurableSet (S z)) ∧
        Cheap A H (fun z => Limits.weightLaw (A.N z) k (S z)ᶜ) ∧
        ∀ z E, E ∈ S z → PositivePrefix A k z E) :
    PrefixGood A H R X (k+1) := by
  sorry

/-- Bounded test step: condition on the old event, use projected Borel concentration and kernel L¹. -/
lemma borel_tail_bounded_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) {k : ℕ}
    (hI : BorelTailInvariant A H G R X k) (hB : StageBudget A H G R X k)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k))
    (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (hb : ∃ L : ℝ, ∀ u, |f u| ≤ L)
    (o : A.O) (hadm : A.Adm o f) (ε : ℝ) (hε : 0 < ε) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
  sorry

/-- Unbounded tests reduce to bounded tests and an unconditional i.i.d. clipping cost. -/
lemma borel_tail_remove_clip (hH : H.Valid) {k : ℕ}
    (hB : StageBudget A H G R X k)
    (hgood : PrefixGood A H R X (k+1))
    (hbounded : ∀ (f : (Fin (k+1) → ℝ) → ℝ), Measurable f → (∃ L : ℝ, ∀ u, |f u| ≤ L) →
      ∀ o, A.Adm o f → ∀ ε > (0 : ℝ), Cheap A H fun z =>
        Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε))
    (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (hfG : G (k+1) f)
    (o : A.O) (hadm : A.Adm o f) (ε : ℝ) (hε : 0 < ε) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
  let δ := min (ε/5) 1
  have hδ : 0 < δ := lt_min (by positivity) one_pos
  have hδε : δ ≤ ε/5 := min_le_left _ _
  obtain ⟨S, _, hS, _, K, hK, hrows⟩ := hgood
  obtain ⟨Y, hY, hY₀, hiY, ht, hdom⟩ := hB.clip f hfG K hK
  let μ := limLaw mat tr σ φ θ (k+1)
  have hi : Integrable f μ := hB.integrable f hf hfG
  obtain ⟨n, hnY, hnf⟩ := ((cutoff_mean hY hiY hδ).and (cutoff_mean hf hi hδ)).exists
  let U := {u | (n:ℝ) < |f u|}
  let V := {e | (n:ℝ) < |Y e|}
  let g := Uᶜ.indicator f
  let W := V.indicator Y
  have hU : MeasurableSet U := measurableSet_lt measurable_const hf.abs
  have hV : MeasurableSet V := measurableSet_lt measurable_const hY.abs
  have hW (e) : 0 ≤ W e ∧ W e ≤ Y e := by
    by_cases he : e ∈ V
    · rw [show W e = Y e from Set.indicator_of_mem he Y]
      exact ⟨hY₀ _, le_rfl⟩
    · rw [show W e = 0 from Set.indicator_of_notMem he Y]
      exact ⟨le_rfl, hY₀ _⟩
  have hw := cheap_window_tail hH o Y hY hY₀ ht W (hY.indicator hV) hW δ hδ (min_le_right _ _)
  have hb : ∃ L : ℝ, ∀ u, |g u| ≤ L := by
    refine ⟨n, fun u => ?_⟩
    by_cases hu : u ∈ U
    · rw [show g u = 0 from Set.indicator_of_notMem (not_not.mpr hu) f, abs_zero]
      exact Nat.cast_nonneg _
    · rw [show g u = f u from Set.indicator_of_mem hu f]
      exact le_of_not_gt hu
  have ha : A.Adm o g := by
    intro u v huv
    have he := hadm u v huv
    simp only [g, Set.indicator, Set.mem_compl_iff, U, Set.mem_ofPred, he]
  have hg := hbounded g (hf.indicator hU.compl) hb o ha δ hδ
  have hμ : |(∫ u, f u ∂μ) - ∫ u, g u ∂μ| < δ := by
    rw [← integral_sub hi (hi.indicator hU.compl)]
    have he : f - g = U.indicator f := by
      ext u
      by_cases hu : u ∈ U <;> simp [g, hu]
    change |∫ a, (f - g) a ∂μ| < δ
    rw [he]
    exact hnf
  refine ((hS.add hg).add hw).mono fun z => ?_
  let D := devEvent A (k+1) z o g δ
  let T := {E : Fin (A.N z) → Fin (k+1) → ℝ | (∫ e, W e ∂stdPi (k+1)) + δ <
    winAvg (A.r z o) (fun i => W (E i))}
  refine le_trans (measure_mono (t := ((S z)ᶜ ∪ D) ∪ T) ?_)
    ((measure_union_le _ _).trans (add_le_add (measure_union_le _ _) le_rfl))
  intro E he
  by_contra hbad
  have hSE : E ∈ S z := not_not.mp fun h => hbad (Or.inl (Or.inl h))
  let G := prefixRows A (k+1) z E
  let r := A.r z o
  have h₁ : |winAvg r (fun i => g (G i)) - ∫ u, g u ∂μ| < δ :=
    lt_of_not_ge fun h => hbad (Or.inl (Or.inr h))
  have h₂ : winAvg r (fun i => W (E i)) ≤ (∫ e, W e ∂stdPi (k+1)) + δ :=
    le_of_not_gt fun h => hbad (Or.inr h)
  have h₃ : |winAvg r (fun i => f (G i)) - winAvg r (fun i => g (G i))| ≤
      winAvg r (fun i => W (E i)) := by
    rw [← winAvg_sub]
    refine (abs_winAvg_le _ _).trans (winAvg_mono r fun i _ => ?_)
    by_cases hu : G i ∈ U
    · have hle := hdom (E i) (G i) (((hrows z E hSE).2 i).1)
      have hv : E i ∈ V := (show (n:ℝ) < |f (G i)| from hu).trans_le (hle.trans (le_abs_self _))
      rw [show g (G i) = 0 from Set.indicator_of_notMem (not_not.mpr hu) f, sub_zero,
        show W (E i) = Y (E i) from Set.indicator_of_mem hv Y]
      exact hle
    · rw [show g (G i) = f (G i) from Set.indicator_of_mem hu f, sub_self, abs_zero]
      exact (hW _).1
  have h₄ : (∫ e, W e ∂stdPi (k+1)) < δ := (le_abs_self _).trans_lt hnY
  change ε ≤ |winAvg r (fun i => f (G i)) - ∫ u, f u ∂μ| at he
  exact he.not_gt (abs_lt.2 (by
    obtain ⟨_,_⟩ := abs_lt.1 h₁
    obtain ⟨_,_⟩ := abs_lt.1 hμ
    obtain ⟨_,_⟩ := abs_le.1 h₃
    constructor <;> linarith))

/-- The single fixed-reference invariant, assembled once for both scales; scalars are absent in the moment-free case. -/
theorem borel_tail_prefix_all (hH : H.Valid) (hφ : ∀ a, Measurable (φ a)) (D : ℕ)
    (hbase : SeedEnvelope A X) (hB : ∀ k < D, StageBudget A H G R X k) :
    BorelTailInvariant A H G R X D := by
  have aux : ∀ k ≤ D, BorelTailInvariant A H G R X k := by
    intro k
    induction k with
    | zero => exact fun _ => borel_tail_prefix_zero A H G R X hbase
    | succ k ih =>
      intro hk
      have hb := hB k (Nat.lt_of_succ_le hk)
      have hi := ih (Nat.le_of_succ_le hk)
      have hp := fun hq => prepare_positive_prefix A H hH G R X hφ hi hb.grammar hb.cross hb.residual hq hb.max_leverage
      have he := borel_tail_structural_succ A H G R X hH hφ hi hb hp
      have ht := borel_tail_bounded_succ A H G R X hH hφ hi hb hb.residual
      exact ⟨he, ht, borel_tail_remove_clip A H G R X hH hb he ht⟩
  exact aux D le_rfl

end TensorEngine.Programs.Measurable
