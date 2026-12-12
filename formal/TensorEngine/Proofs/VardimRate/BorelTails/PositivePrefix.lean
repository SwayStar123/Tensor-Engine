import TensorEngine.Proofs.VardimRate.BorelTails.MaxLeverage
import TensorEngine.Proofs.VardimRate.BorelTails.Typical
import TensorEngine.Proofs.Programs.Measurable.EventSucc

open Filter MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} (A : Design mat tr σ φ θ)

set_option maxHeartbeats 800000 in
/-- Prepare the retained basis and leverage event from tracked Gram/cross seeds and row envelopes. -/
lemma prepare_positive_prefix (H : TailScale) (_hH : H.Valid)
    (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)
    (hφ : ∀ a, Measurable (φ a))
    {k : ℕ} (hI : BorelTailInvariant A H G R X k)
    (hΓ : ∀ j ≤ k, ∀ l ≤ k, cls mat tr j = cls mat tr l →
      G k (fun u => inp σ φ k j u * inp σ φ k l u))
    (_hΞ : ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ j ≤ k, cls mat tr j = cls mat tr k →
      G k (fun u => eg u t * inp σ φ k j u))
    (_hint : Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2)
      (limLaw mat tr σ φ θ k))
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k))
    (hmax : ∀ c > (0 : ℝ), Cheap A H fun z => Limits.weightLaw (A.N z) k
      {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
        ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (X j (1 + ‖E i‖)) ^ 2}) :
    ∃ S : ∀ z, Set (Fin (A.N z) → Fin k → ℝ),
      (∀ z, MeasurableSet (S z)) ∧
      Cheap A H (fun z => Limits.weightLaw (A.N z) k (S z)ᶜ) ∧
      ∀ z E, E ∈ S z → PositivePrefix A k z E := by
  classical
  by_cases hv : Cheap A H (fun _ => 1)
  · refine ⟨fun _ => ∅,fun _ => .empty, hv.mono fun z => ?_, fun _ _ h => h.elim⟩
    have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
      unfold Limits.weightLaw
      infer_instance
    exact prob_le_one
  let ν := limLaw mat tr σ φ θ k
  let S := retained mat tr σ φ ν (oppClass mat tr k)
  have hl₂ (a) : MemLp (inp σ φ k a) 2 ν := by
    by_cases h : a ≤ k
    · refine (memLp_two_iff_integrable_sq (measurable_inp hφ k a).aestronglyMeasurable).2 ?_
      exact hI.integrable hφ ((measurable_inp hφ k a).pow_const 2) (by
        simpa only [sq] using hΓ a h a h rfl) ((A.adm_inp k a).pow 2) (fun _ => sq_nonneg _) hv
    · rw [show inp σ φ k a = 0 from funext fun _ => dite_eq_right h]
      exact MemLp.zero
  obtain ⟨δ,hδ,L₀,htol⟩ := exists_seed_tol hl₂ hq
  let L := max 1 L₀
  have hL : 0 < L := zero_lt_one.trans_le (le_max_left _ _)
  let pairs := (range (k+1) ×ˢ range (k+1)).filter fun p => cls mat tr p.1 = cls mat tr p.2
  let Γ (z : A.ι) (e : Fin (A.N z) → Fin k → ℝ) :=
    let x := GenX.xin (A.X z) (prefixRows A k z e)
    fun a b => ip (x a) (x b)
  have hclose : Typical A H k fun z e => ∀ p ∈ pairs,
      |Γ z e p.1 p.2 - popGram σ φ ν p.1 p.2| < δ := by
    apply Typical.all_finset
    rintro ⟨a,b⟩ hp
    obtain ⟨hp,he⟩ := mem_filter.1 hp
    obtain ⟨ha,hb⟩ := mem_product.1 hp
    have ha' : a ≤ k := Nat.le_of_lt_succ (mem_range.1 ha)
    have hb' : b ≤ k := Nat.le_of_lt_succ (mem_range.1 hb)
    let p := popGram σ φ ν a b
    let η := min 1 (δ/(|p|+2))
    have hη : 0 < η := lt_min one_pos (by positivity)
    have hηδ : η * (1+|p|+1) ≤ δ := by
      rw [show 1+|p|+1 = |p|+2 by ring, ← le_div_iff₀ (by positivity)]
      exact min_le_right _ _
    have ht := hI.test ((measurable_inp hφ k a).mul (measurable_inp hφ k b))
      (hΓ a ha' b hb' he) ((A.adm_inp k a).mul (A.oIn_eq he ▸ A.adm_inp k b)) hη
    have hw : Typical A H k fun z _ => |A.κ z a - 1| < η :=
      Typical.of_eventually ((A.eventually_κ (k+1) hη).mono fun _ hz _ => hz a ha)
    exact (ht.and hw).mono fun z e h => ip_xin_close (D := A) (a := a) (b := b) (p := p) (prefixRows A k z e) he
      (le_refl |p|) (min_le_left _ _) hηδ h.2 (by simpa only [Pi.mul_apply,η,popGram,p,ν,prefixRows] using lt_of_not_mem_devEvent h.1)
  obtain ⟨Ω,_,hΩ,hac,B,hB,hrows⟩ := hI.good
  let Z := (range k).filter fun s => cholRec (cls mat tr) (popGram σ φ ν) s s = 0
  let bad (z : A.ι) := {e : Fin (A.N z) → Fin k → ℝ | ∃ (i : Fin (A.N z)) (s : Z),
    relRes mat tr σ φ ν s (prefixRows A k z e i) ≠ 0}
  have hrel : Typical A H k fun z e => e ∈ Ω z ∧ e ∉ bad z := by
    refine hΩ.mono fun z => ?_
    have hzero : Limits.weightLaw (A.N z) k (Ω z ∩ bad z) = 0 :=
      relations_hold_on_event (hac z) (ρ := fun s : Z => relRes mat tr σ φ ν s)
        (fun s => measurable_relRes hφ _) fun s =>
          relRes_ae_zero hl₂ (mem_range.1 (mem_filter.1 s.2).1) (mem_filter.1 s.2).2
    refine le_trans (measure_mono (t := (Ω z)ᶜ ∪ (Ω z ∩ bad z)) ?_)
      ((measure_union_le _ _).trans_eq (by rw [hzero, add_zero]))
    intro e he
    by_cases h : e ∈ Ω z
    · exact Or.inr ⟨h, not_not.mp fun h' => he ⟨h,h'⟩⟩
    exact Or.inl h
  let c := 1 / (16*L*(S.card+1)*B^2)
  have hc : 0 < c := by
    unfold c
    positivity
  have hsmall : 2*L*S.card*(2*B^2*c) ≤ 1/4 := by
    unfold c
    field_simp
    linarith
  have hκ : Typical A H k fun z _ => ∀ a ∈ range (k+1), |A.κ z a - 1| < 1 :=
    Typical.of_eventually ((A.eventually_κ (k+1) one_pos).mono fun _ h _ => h)
  have hm : Typical A H k fun z e => ¬ ∃ j < k, cls mat tr j = oppClass mat tr k ∧
      ∃ i, c * A.r z (A.oOut k) ≤ (X j (1 + ‖e i‖)) ^ 2 := by
    unfold Typical
    simpa only [not_not] using hmax c hc
  apply Typical.measurable
  refine ((hclose.and hrel).and (hκ.and hm)).mono ?_
  rintro z e ⟨⟨hseed,hE,hN⟩,hK,hx⟩
  let u := prefixRows A k z e
  let x := GenX.xin (A.X z) u
  obtain ⟨hC,hD,hq',hinv⟩ := htol (blockGram mat tr σ φ ν (Γ z e)) fun a ha b hb => by
    by_cases he : cls mat tr a = cls mat tr b
    · rw [blockGram,ite_eq_left he]
      exact hseed (a,b) (mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 ha,mem_range.2 hb⟩,he⟩)
    rw [blockGram,ite_eq_right he,sub_self,abs_zero]
    exact hδ
  rw [gramMat_blockGram] at hC hD
  rw [qF_blockGram] at hq'
  rw [invNormF_blockGram] at hinv
  have hlev (i) : projU x S i i ≤ 1/4 := by
    refine le_trans (leverage_of_max x S hL (hinv.trans
      (mul_le_mul_of_nonneg_left (le_max_right 1 L₀) zero_le_two)) ?_ i) hsmall
    intro j hj l
    obtain ⟨hj',he,_⟩ := mem_retained_iff.1 hj
    have hkj := (abs_lt.1 (hK j (mem_range.2 (hj'.trans k.lt_succ_self)))).2
    exact weighted_row_square u he (by linarith) hB hc l
      (((hrows z e hE).2 l).2 j hj'.le)
      (le_of_not_gt fun h => hx ⟨j,hj',he,l,h.le⟩)
  refine ⟨goodPrefix_of_seeds (A.rowWeighted z) (fun s hs h₀ i => ?_) hC hD hq'
    (fun i => (hlev i).trans_lt (by norm_num)), hlev⟩
  exact not_not.mp fun h => hN ⟨i,⟨s,mem_filter.2 ⟨mem_range.2 hs,h₀⟩⟩,h⟩

end TensorEngine.Programs.Measurable
