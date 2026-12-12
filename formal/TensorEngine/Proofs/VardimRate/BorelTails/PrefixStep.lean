import TensorEngine.Proofs.Programs.Measurable.RateSucc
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
lemma borel_tail_prefix_zero (hbase : SeedEnvelope σ φ X) : PrefixGood A H R X 0 := by
  obtain ⟨B,hB,hseed⟩ := hbase
  have hrow (z : A.ι) (E : Fin (A.N z) → Fin 0 → ℝ) (i : Fin (A.N z)) :
      prefixRows A 0 z E i = Fin.elim0 := Subsingleton.elim _ _
  refine ⟨fun _ => Set.univ, fun _ => MeasurableSet.univ, ?_, ?_, B, hB, ?_⟩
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

/-- For each common cap, one concentration modulus applies to every admissible bounded test. -/
lemma borel_tail_bounded_succ (hall : A.F = ⊤) (hH : H.Valid) (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) {k : ℕ}
    (hI : LocalControl A H G R X k) (hB : StageBudget A H G R X k)
    (hpast : PositiveStop A H k) (hgood : PrefixGood A H R X (k+1))
    (hprev : ∀ L, EnvelopeRate A H k (fun _ => L)) (L : ℝ) :
    EnvelopeRate A H (k+1) (fun _ => L) := by
  let B := max 1 L
  have hb : 0 < B := zero_lt_one.trans_le (le_max_left _ _)
  let ν := limLaw mat tr σ φ θ k
  let q := qStar mat tr σ φ ν
  let F := smoothStar mat tr σ φ θ ν
  let a := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  let s := Real.sqrt q
  refine envelope_rate hall ?_
  intro o ε hε
  let η := ε/6
  have ht : 0 < η := by
    unfold η
    positivity
  obtain ⟨p,hp,hpred⟩ := (hprev B).cost o ht
  have hfb (f : (Fin (k+1) → ℝ) → ℝ) (hl : ∀ u, |f u| ≤ L) (u) : |f u| ≤ B :=
    (hl u).trans (le_max_right _ _)
  have old (z) (f : (Fin (k+1) → ℝ) → ℝ) (hf : Measurable f) (had : A.Adm o f)
      (hl : ∀ u, |f u| ≤ L) :
      Limits.weightLaw (A.N z) k (devEvent A k z o (F f) η) ≤ p z :=
    hpred z _ (measurable_smoothStar hφ hf) (had.step_average ν a s)
      (fun u => rowSmooth_bound (hfb f hl) u _ _)
  let D := fun z (e : Fin (A.N z) → Fin (k+1) → ℝ) =>
    ∀ f, A.Adm o f → ∀ i, f (prefixRows A (k+1) z e i) = F f (prefixRows A k z (initCol e) i)
  by_cases hd : Typical A H (k+1) D
  · refine ⟨_,(Cheap.add hd hp),fun z f hf had hl => ?_⟩
    let T := devEvent A k z o (F f) η
    have hm := measurableSet_devEvent (D := A) (f := F f) z o (measurable_smoothStar hφ hf) η
    refine le_trans (measure_mono (t := {e | ¬ D z e} ∪ initCol ⁻¹' T) ?_)
      ((measure_union_le _ _).trans (add_le_add le_rfl ((weightLaw_initCol_preimage hm).le.trans
        (old z f hf had hl))))
    intro e he
    by_cases h : D z e
    case neg => exact Or.inl h
    right
    have hμ : (∫ y, f y ∂limLaw mat tr σ φ θ (k+1)) = ∫ y, F f y ∂ν :=
      (bounded_smoothing hφ hf (hfb f hl)).2.2
    change ε ≤ |winAvg (A.r z o) (fun i => f (prefixRows A (k+1) z e i)) - _| at he
    simp only [h f had,hμ] at he
    exact (show η ≤ ε by
      unfold η
      linarith).trans he
  have ho : A.oOut k = o := by
    by_contra ho
    refine hd (Typical.of_eventually (Eventually.of_forall fun z e f had i => ?_))
    unfold prefixRows
    rw [resGen_succ_row]
    exact (had.off_average ho ν a s _ _).symm
  subst o
  have hq : 0 < q := by
    refine lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) fun hz => hd ?_
    exact (hgood.zero_rows hφ (hT.integrable_resStar_sq hφ) hz.symm).mono fun _ _ h f _ => h f
  let SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hc := bounded_center hφ hT hI hB hq hb ht
  have hw := Typical.large A k hH (4*B*SU.card/η)
  obtain ⟨S,_,hs,hS⟩ := (((hpast hq).and hc).and hw).measurable
  let b := η^2/(4*B^2)
  have hcost := Cheap.exponential A hH (by
    unfold b
    positivity : 0 < b)
  refine ⟨_,(hs.add hp).add hcost,fun z f hf had hl => ?_⟩
  let U := ENNReal.ofReal (2*Real.exp (-(b*A.m z)))
  have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
    unfold Limits.weightLaw
    infer_instance
  refine le_trans (joint_section (S := (S z)ᶜ ∪ devEvent A k z (A.oOut k) (F f) η)
    (U := fun _ => U) (measurableSet_devEvent z _ hf _) ?_) (add_le_add
      ((measure_union_le _ _).trans (add_le_add le_rfl (old z f hf had hl))) (by simp [U]))
  refine ae_of_all _ fun e hn => ?_
  obtain ⟨h₁,h₂⟩ := not_or.mp hn
  obtain ⟨⟨hP,hc⟩,hw⟩ := hS z e (not_not.mp h₁)
  simpa only [η,U,b,show 6*(ε/6) = ε by ring] using
    bounded_section hP hf hb (hfb f hl) ht hw (hc hP f hf (hfb f hl) h₂)

/-- Unbounded tests reduce to bounded tests and an unconditional i.i.d. clipping cost. -/
lemma borel_tail_remove_clip (hall : A.F = ⊤) (hH : H.Valid) {k : ℕ}
    (hT : TestClass mat tr σ φ θ (fun _ => Controlled))
    (hgood : PrefixGood A H (fun _ => id) X (k+1))
    (hbounded : ∀ L, EnvelopeRate A H (k+1) (fun _ => L))
    (Z : (Fin (k+1) → ℝ) → ℝ) (hz : Measurable Z) (hzG : LinearTest H (k+1) Z) :
    EnvelopeRate A H (k+1) (fun u => |Z u|) := by
  refine envelope_rate hall ?_
  intro o ε hε
  let δ := min (ε/5) 1
  have hδ : 0 < δ := lt_min (by positivity) one_pos
  have hδε : δ ≤ ε/5 := min_le_left _ _
  obtain ⟨S, _, hS, _, K, hK, hrows⟩ := hgood
  obtain ⟨Y, hY, hY₀, hiY, ht, hdom⟩ := hzG.cutoff hH hK
  let μ := limLaw mat tr σ φ θ (k+1)
  have hiZ : Integrable Z μ := hT.integrable hz hzG.1
  obtain ⟨n, hnY, hnZ⟩ := ((cutoff_mean hY hiY hδ).and (cutoff_mean hz.abs hiZ.abs hδ)).exists
  let V := {e | (n:ℝ) < |Y e|}
  let W := V.indicator Y
  have hV : MeasurableSet V := measurableSet_lt measurable_const hY.abs
  have hW (e) : 0 ≤ W e ∧ W e ≤ Y e := by
    by_cases he : e ∈ V
    · rw [show W e = Y e from Set.indicator_of_mem he Y]
      exact ⟨hY₀ _, le_rfl⟩
    · rw [show W e = 0 from Set.indicator_of_notMem he Y]
      exact ⟨le_rfl, hY₀ _⟩
  have hw := cheap_window_tail hH (fun z => A.r z o) (fun z => A.m_le z o)
    (fun z => A.r_le z o) Y hY hY₀ ht W (hY.indicator hV) hW δ hδ (min_le_right _ _)
  obtain ⟨p,hp,hpred⟩ := (hbounded n).cost o hδ
  refine ⟨_,(hS.add hp).add hw,fun z f hf hadm henv => ?_⟩
  let U := {u | (n:ℝ) < |f u|}
  let g := Uᶜ.indicator f
  have hU : MeasurableSet U := measurableSet_lt measurable_const hf.abs
  have hi : Integrable f μ := hiZ.abs.mono' hf.aestronglyMeasurable (ae_of_all _ fun u =>
    by simpa only [Real.norm_eq_abs] using henv u)
  have hb (u) : |g u| ≤ n := by
    by_cases hu : u ∈ U
    · rw [show g u = 0 from Set.indicator_of_notMem (not_not.mpr hu) f, abs_zero]
      exact Nat.cast_nonneg _
    · rw [show g u = f u from Set.indicator_of_mem hu f]
      exact le_of_not_gt hu
  have ha : A.Adm o g := by
    intro u v huv
    have he := hadm u v huv
    simp only [g, Set.indicator, Set.mem_compl_iff, U, Set.mem_ofPred, he]
  have hg := hpred z g (hf.indicator hU.compl) ha hb
  have hμ : |(∫ u, f u ∂μ) - ∫ u, g u ∂μ| < δ := by
    rw [← integral_sub hi (hi.indicator hU.compl)]
    have he : f - g = U.indicator f := by
      ext u
      by_cases hu : u ∈ U <;> simp [g, hu]
    change |∫ a, (f - g) a ∂μ| < δ
    rw [he]
    let T := {u | (n:ℝ) < |Z u|}
    have hm : MeasurableSet T := measurableSet_lt measurable_const hz.abs
    simp only [abs_abs] at hnZ
    refine abs_integral_le_integral_abs.trans_lt ((integral_mono (hi.indicator hU).abs
      (hiZ.abs.indicator hm) ?_).trans_lt ((le_abs_self _).trans_lt hnZ))
    intro u
    dsimp only
    by_cases hx : u ∈ U
    · have hT : u ∈ T := (show (n:ℝ) < |f u| from hx).trans_le (henv u)
      rw [Set.indicator_of_mem hx,Set.indicator_of_mem hT]
      exact henv u
    rw [Set.indicator_of_notMem hx,abs_zero]
    exact Set.indicator_nonneg (fun _ _ => abs_nonneg _) _
  let D := devEvent A (k+1) z o g δ
  let T := {E : Fin (A.N z) → Fin (k+1) → ℝ | (∫ e, W e ∂stdPi (k+1)) + δ <
    winAvg (A.r z o) (fun i => W (E i))}
  refine le_trans (measure_mono (t := ((S z)ᶜ ∪ D) ∪ T) ?_)
    ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans (add_le_add le_rfl hg)) le_rfl))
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
    · have hle := (henv (G i)).trans (hdom (E i) (G i) (((hrows z E hSE).2 i).1))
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
    (step : ∀ k < D, T k → LocalControl A H G R X k → PositiveStop A H k →
      PrefixGood A H R X (k+1) → T (k+1)) :
    ∀ k ≤ D, BorelTailInvariant A H R X T k := by
  intro k
  induction k with
  | zero => exact fun _ => ⟨borel_tail_prefix_zero A H R X hbase,hz⟩
  | succ k ih =>
    intro hk
    have hb := hB k (Nat.lt_of_succ_le hk)
    have hi := ih (Nat.le_of_succ_le hk)
    have hI : LocalControl A H G R X k := ⟨hi.good,fixed k hi.tests⟩
    have hp := prepare_positive_prefix A H G R X hφ hT hI hb.gramTests hb.max_leverage
    have he := borel_tail_structural_succ A H G R X hH hφ hT hI hb hp
    exact ⟨he,step k (Nat.lt_of_succ_le hk) hi.tests hI hp he⟩

/-- The logarithmic instance keeps the whole envelope ball and all positive tolerances in the invariant. -/
theorem forward_prefix (hall : A.F = ⊤) (hH : H.Valid) (hφ : ∀ a, Measurable (φ a))
    (hT : TestClass mat tr σ φ θ (fun _ => Controlled)) (D : ℕ)
    (hbase : SeedEnvelope σ φ X) (hB : ∀ k < D, StageBudget A H (LinearTest H) (fun _ => id) X k) :
    BorelTailInvariant A H (fun _ => id) X (EnvelopeTracking A H (LinearTest H)) D := by
  have he (Y : (Fin 0 → ℝ) → ℝ) : EnvelopeRate A H 0 Y := by
    refine fun o => ⟨fun _ => 1,fun t ht => ⟨one_pos,fun z f _ _ _ => ?_⟩⟩
    have hh : devEvent A 0 z o f t = ∅ := by
      ext E
      change (t ≤ |winAvg (A.r z o) (fun i => f (prefixRows A 0 z E i)) -
        ∫ u, f u ∂limLaw mat tr σ φ θ 0|) ↔ False
      simp [empty_average,limLaw,ht.not_ge]
    rw [hh,measure_empty]
    exact zero_le
  refine borel_tail_prefix_all A H (LinearTest H) (fun _ => id) X hH hφ hT D hbase hB (EnvelopeTracking A H (LinearTest H))
    ⟨fun _ => he _,fun _ _ _ => he _⟩ (fun _ h => h.fixed) ?_ D le_rfl
  intro k hk hprev hI hp hgood
  have hb := hB k hk
  have ht := borel_tail_bounded_succ A H (LinearTest H) (fun _ => id) X hall hH hφ hT hI hb hp hgood hprev.bounded
  exact ⟨ht,borel_tail_remove_clip A H X hall hH hT hgood ht⟩

end TensorEngine.Programs.Measurable
