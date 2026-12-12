import TensorEngine.Proofs.VardimRate.BorelTails.BoundedCenter
import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSection
import TensorEngine.Proofs.VardimRate.BorelTails.ConditionalCost
import TensorEngine.Proofs.VardimRate.BorelTails.JointSection
import TensorEngine.Proofs.VardimRate.BorelTails.PositivePrefix
import TensorEngine.Proofs.VardimRate.BorelTails.Structural

open Filter MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)
    (H : TailScale) (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)

/-- The empty program's output rows are deterministic. -/
lemma borel_tail_prefix_zero (hbase : SeedEnvelope σ φ X) : LocalControl A H G R X 0 := by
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
    ⟨fun f _ _ o _ ε hε => ht f o ε hε, fun f _ _ o _ ε hε => ht f o ε hε⟩⟩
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

/-- Bounded test step: condition on the old event, use projected Borel concentration and kernel L¹. -/
lemma borel_tail_bounded_succ (hH : H.Valid) (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) {k : ℕ}
    (hI : LocalControl A H G R X k) (hB : StageBudget A H G R X k)
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k))
    (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (hb : ∃ L : ℝ, ∀ u, |f u| ≤ L)
    (o : A.O) (hadm : A.Adm o f) (ε : ℝ) (hε : 0 < ε) :
    Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
  obtain ⟨L,hL⟩ := hb
  let B := max 1 L
  have hb : 0 < B := zero_lt_one.trans_le (le_max_left _ _)
  have hfb (u) : |f u| ≤ B := (hL u).trans (le_max_right _ _)
  let ν := limLaw mat tr σ φ θ k
  let q := qStar mat tr σ φ ν
  let F := smoothStar mat tr σ φ θ ν f
  obtain ⟨hF,hFL,hμ⟩ := bounded_smoothing (mat := mat) (tr := tr) (σ := σ) (θ := θ) hφ hf hfb
  have hdet (ha : A.Adm o F) (hr : Typical A H (k+1) fun z e => ∀ i,
      f (prefixRows A (k+1) z e i) = F (prefixRows A k z (initCol e) i)) :
      Cheap A H fun z => Limits.weightLaw (A.N z) (k+1) (devEvent A (k+1) z o f ε) := by
    have hh := (hI.bounded_test hF ⟨B,hFL⟩ ha hε).init
    refine Cheap.mono (hr.and hh) fun z => measure_mono ?_
    intro e he h
    apply h.2
    change ε ≤ |winAvg (A.r z o) (fun i => f (prefixRows A (k+1) z e i)) - _| at he
    simp only [h.1,hμ] at he
    exact he
  by_cases ho : A.oOut k = o
  case neg =>
    have hsnoc := hadm.off_snoc ho
    have he (u) (y : ℝ) : F u = f (Fin.snoc (α := fun _ => ℝ) u y) := by
      simp [F, smoothStar_apply, stepRow, hsnoc u u _ y fun _ _ => rfl]
    apply hdet
    · intro u v huv
      rw [he u 0,he v 0]
      exact hsnoc _ _ _ _ huv
    · refine Typical.of_eventually (Eventually.of_forall fun z e i => ?_)
      unfold prefixRows
      rw [resGen_succ_row]
      exact (he _ _).symm
  subst o
  have hq : 0 ≤ q := integral_nonneg fun _ => sq_nonneg _
  rcases hq.eq_or_lt with hz | hp
  · obtain ⟨Ω,hm,hc,hac,_⟩ := hI.good
    have hν : IsProbabilityMeasure ν := isProbabilityMeasure_limLaw hφ k
    have he (u) : F u = f (zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) ν u) := by
      unfold q at hz
      simp [F,smoothStar_apply,stepRow,zeroRow,hz.symm,meanStar_of_qStar_eq_zero hint hz.symm,ν]
    refine hdet (hadm.smoothStar _) ((exact_zero_stop hφ hB hz.symm hm hc hac 1).mono ?_)
    intro z e h i
    unfold prefixRows
    rw [resGen_succ_row_of_col (h.1 hz.symm).2]
    exact (he _).symm
  let η := ε/6
  have ht : 0 < η := by
    unfold η
    positivity
  let SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨S,_,hs,hgood⟩ := prepare_positive_prefix A H G R X hφ hT hI hB.gramTests hp hB.max_leverage
  have htS : Typical A H k (fun z e => e ∈ S z) := hs
  have hc := bounded_center hφ hT hI hB hp hf hb hfb hadm ht
  have hw := Typical.large A k hH (4*B*SU.card/η)
  refine cheap_sections hH (by positivity : 0 < η^2/(4*B^2)) _
    (fun z => measurableSet_devEvent z _ hf _) (((htS.and hc).and hw).mono ?_)
  intro z e h
  have hg := hgood z e h.1.1
  simpa only [η,show 6*(ε/6) = ε by ring] using bounded_section hg hf hb hfb ht h.2 (h.1.2 hg)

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
  have hw := cheap_window_tail hH (fun z => A.r z o) (fun z => A.m_le z o)
    (fun z => A.r_le z o) Y hY hY₀ ht W (hY.indicator hV) hW δ hδ (min_le_right _ _)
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

/-- The sole prefix induction. Structural stops use the fixed-reference consequence of the
tracking clause; only the update of test errors depends on the scale. -/
theorem borel_tail_prefix_all (hH : H.Valid) (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) (D : ℕ)
    (hbase : SeedEnvelope σ φ X) (hB : ∀ k < D, StageBudget A H G R X k)
    (T : ℕ → Prop) (hz : T 0)
    (fixed : ∀ k, T k → FixedTracking A H G k)
    (step : ∀ k < D, T k → LocalControl A H G R X k → PrefixGood A H R X (k+1) → T (k+1)) :
    ∀ k ≤ D, BorelTailInvariant A H R X T k := by
  intro k
  induction k with
  | zero => exact fun _ => ⟨(borel_tail_prefix_zero A H G R X hbase).good,hz⟩
  | succ k ih =>
    intro hk
    have hb := hB k (Nat.lt_of_succ_le hk)
    have hi := ih (Nat.le_of_succ_le hk)
    have hI : LocalControl A H G R X k := ⟨hi.good,fixed k hi.tests⟩
    have hp := fun hq => prepare_positive_prefix A H G R X hφ hT hI hb.gramTests hq hb.max_leverage
    have he := borel_tail_structural_succ A H G R X hH hφ hT hI hb hp
    exact ⟨he,step k (Nat.lt_of_succ_le hk) hi.tests hI he⟩

/-- On unrestricted forward profiles the budget can also be logarithmic; only fixed tolerances are needed. -/
theorem forward_prefix (hH : H.Valid) (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) (D : ℕ)
    (hbase : SeedEnvelope σ φ X) (hB : ∀ k < D, StageBudget A H G R X k) :
    LocalControl A H G R X D := by
  refine borel_tail_prefix_all A H G R X hH hφ hT D hbase hB (FixedTracking A H G)
    (borel_tail_prefix_zero A H G R X hbase).tests (fun _ h => h) ?_ D le_rfl
  intro k hk _ hI he
  have hb := hB k hk
  have ht := borel_tail_bounded_succ A H G R X hH hφ hT hI hb hb.residual
  exact ⟨ht,borel_tail_remove_clip A H G R X hH hb he ht⟩

end TensorEngine.Programs.Measurable
