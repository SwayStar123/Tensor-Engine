import TensorEngine.Proofs.VardimRate.BorelTails.InnovationBound
import TensorEngine.Proofs.VardimRate.BorelTails.ParameterStops
import TensorEngine.Proofs.VardimRate.BorelTails.Propagation

open Filter MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {k : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

lemma Typical.init {P : ∀ z, (Fin (A.N z) → Fin k → ℝ) → Prop} (hp : Typical A H k P) :
    Typical A H (k+1) fun z e => P z (initCol e) := by
  obtain ⟨S,hm,hc,hs⟩ := hp.measurable
  refine hc.mono fun z => ?_
  rw [← weightLaw_initCol_compl (hm z)]
  exact measure_mono fun e => mt (hs z (initCol e))

/-- At zero innovation, both the input and the executed column satisfy the population relation. -/
lemma exact_zero_stop (hφ : ∀ a, Measurable (φ a))
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k)) (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ k) = 0)
    {Ω : ∀ z, Set (Fin (A.N z) → Fin k → ℝ)} (hm : ∀ z, MeasurableSet (Ω z))
    (hc : Cheap A H (fun z => Limits.weightLaw (A.N z) k (Ω z)ᶜ))
    (hac : ∀ z, RestrictedAC (Limits.weightLaw (A.N z) k) (limLaw mat tr σ φ θ k) (Ω z)
      (fun i E => prefixRows A k z E i)) (C : ℝ) :
    Typical A H (k+1) fun z e => LastRegression A k z e C := by
  let ν := limLaw mat tr σ φ θ k
  let S := retained mat tr σ φ ν (cls mat tr k)
  let c := cStar mat tr σ φ ν
  refine hc.mono fun z => ?_
  let μ := Limits.weightLaw (A.N z) (k+1)
  let V : Set (Fin (A.N z) → Fin (k+1) → ℝ) := initCol ⁻¹' Ω z
  let F := fun e : Fin (A.N z) → Fin (k+1) → ℝ => prefixRows A k z (initCol e)
  let B := {e : Fin (A.N z) → Fin (k+1) → ℝ | ∃ (i : Fin (A.N z)) (_ : Unit), resStar mat tr σ φ ν (F e i) ≠ 0}
  let D := {e : Fin (A.N z) → Fin (k+1) → ℝ | GenX.colOf (prefixRows A (k+1) z e) k ≠
    ∑ j ∈ S, c j • GenX.colOf (F e) j}
  have hb : μ (V ∩ B) = 0 := relations_hold_on_event (restrictedAC_initCol (hac z))
    (ρ := fun _ : Unit => resStar mat tr σ φ ν) (fun _ => measurable_resStar hφ)
    (fun _ => resStar_ae_zero hint hq)
  have hd : μ (V ∩ D) = 0 := resGen_zero_col_null hφ (A.rowWeighted z) (hac z) hint hq
  rw [← weightLaw_initCol_compl (hm z)]
  refine le_trans (measure_mono (t := Vᶜ ∪ ((V ∩ B) ∪ (V ∩ D))) ?_)
    ((measure_union_le _ _).trans ((add_le_add le_rfl (measure_union_le _ _)).trans_eq ?_))
  · intro e he
    by_cases h : e ∈ V
    case neg => exact Or.inl h
    by_cases h₁ : e ∈ B
    · exact Or.inr (Or.inl ⟨h,h₁⟩)
    by_cases h₂ : e ∈ D
    · exact Or.inr (Or.inr ⟨h,h₂⟩)
    apply (he _).elim
    refine ⟨fun _ => ⟨?_,not_not.mp h₂⟩,fun h => (not_lt_of_ge hq.le h).elim⟩
    refine (A.rowWeighted z).xin_comb (fun j hj => (mem_retained_iff.1 hj).2.1) fun i => ?_
    exact sub_eq_zero.mp (not_not.mp fun h' => h₁ ⟨i,(),h'⟩)
  · change μ Vᶜ + (μ (V ∩ B) + μ (V ∩ D)) = μ Vᶜ
    rw [hb,hd,add_zero,add_zero]

/-- Reuse the zero-pivot identity already stored by the structural successor. -/
lemma PrefixGood.zero_rows (hg : PrefixGood A H R X (k+1)) (hφ : ∀ a, Measurable (φ a))
    (hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k))
    (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ k) = 0) :
    let ν := limLaw mat tr σ φ θ k
    Typical A H (k+1) fun z e => ∀ (f : (Fin (k+1) → ℝ) → ℝ) i,
      f (prefixRows A (k+1) z e i) = smoothStar mat tr σ φ θ ν f (prefixRows A k z (initCol e) i) := by
  intro ν
  obtain ⟨S,_,hs,_,_,_,hr⟩ := hg
  have ht : Typical A H (k+1) (fun z e => e ∈ S z) := hs
  have : IsProbabilityMeasure ν := isProbabilityMeasure_limLaw hφ k
  refine ht.mono fun z e he f i => ?_
  have hcol := (((hr z e he).1 (Fin.last k)).1 hq).2
  have hrow : prefixRows A (k+1) z e i =
      zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) ν (prefixRows A k z (initCol e) i) :=
    resGen_succ_row_of_col hcol i
  rw [hrow]
  simp [smoothStar_apply,stepRow,zeroRow,hq,meanStar_of_qStar_eq_zero hint hq,ν]

/-- The extra innovation and regression constants needed for a row envelope stay bounded. -/
lemma positive_stop (hφ : ∀ a, Measurable (φ a))
    {Tc : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hT : TestClass mat tr σ φ θ Tc) (hI : LocalControl A H G R X k)
    (hB : StageBudget A H G R X k) :
    let ν := limLaw mat tr σ φ θ k
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    ∃ C > (0:ℝ), Typical A H k fun z e => PositivePrefix A k z e →
      let x := GenX.xin (A.X z) (prefixRows A k z e)
      (‖regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) e‖ ≤ C) ∧
      gsNrm (cls mat tr) x k ≤ C ∧
      invNormF SU (fun i j => ip (x i) (x j)) ≤ 2*C ∧
      ∀ j ∈ SU, |A.ω z (oppClass mat tr k)| ≤ C := by
  intro ν SU
  let Γ := popGram σ φ ν
  let Ξ := fun t a => θ k * crossGram σ φ ν t a
  let a := coefF mat tr σ φ ν Γ Ξ
  let s := Real.sqrt (qStar mat tr σ φ ν)
  let d := invNormF SU Γ
  obtain ⟨W,hW,hw⟩ := opp_weight_bound (k := k) A SU
    (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
  have hs : 0 ≤ s := Real.sqrt_nonneg _
  have hd : 0 ≤ d := norm_nonneg _
  let C := ‖a‖+s+d+W+1
  have hc : 0 < C := by
    unfold C
    positivity
  have hwt : Typical A H k (fun z _ => ∀ j ∈ SU, |A.ω z (oppClass mat tr k)| ≤ W) :=
    Typical.of_eventually (hw.mono fun _ h _ => h)
  refine ⟨C,hc,((hI.parameters hφ hT hB.gramTests hB.cross one_pos).and hwt).mono ?_⟩
  intro z e he hp
  obtain ⟨ha,hq,hi⟩ := he.1 hp
  let x := GenX.xin (A.X z) (prefixRows A k z e)
  let b := regCoefN mat tr σ φ ν (A.X z) (A.ω z (oppClass mat tr k)) e
  change ‖b-a‖ < 1 at ha
  change |gsNrm (cls mat tr) x k - s| < 1 at hq
  change invNormF SU (fun i j => ip (x i) (x j)) ≤ d+1 at hi
  change ‖b‖ ≤ C ∧ gsNrm (cls mat tr) x k ≤ C ∧
    invNormF SU (fun i j => ip (x i) (x j)) ≤ 2*C ∧ _
  have hn := norm_nonneg a
  unfold C
  refine ⟨by linarith [norm_le_norm_add_norm_sub' b a], by linarith [(abs_lt.1 hq).2],
    by linarith,fun j hj => (he.2 j hj).trans ?_⟩
  linarith

end TensorEngine.Programs.Measurable
