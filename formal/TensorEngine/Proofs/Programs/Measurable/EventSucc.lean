/- The event half of the induction step (P76 §5.3–§5.6, (5.1)–(5.2) at m + 1; gap G5a).

   From the invariant at k for a test class T on a design: if q_* = 0, Ω_(k+1) = Ω_k (P76 (5.9)); if q_* > 0,
   Ω_(k+1) = Ω_k ∩ 𝒩ᶜ ∩ S(δ) ∩ {P P₄ ≤ μP₄ + 1} ∩ {m ≥ N_str} (P76 (5.16), `exists_struct_event`): the zero-pivot
   relations cost 0 on Ω_k ((5.7)), the same-class Gram seeds x̃_a x̃_b (a, b ≤ k, each over its class window; the
   other pairs enter `exists_seed_tol` at their population values, `blockGram`) and the fourth-moment test
   P₄ = (Σ_(t ∈ S_U) x̃_t²)² over the window of S_U cost their rates at k, the small widths cost 0 beyond N_str
   ((5.22)), and the weights κ_a near 1 and the width bound N ≤ K r_U cost 0 eventually along the design's filter. The
   weighted Grams are κ_a times the seeds, so on this event every prefix is good (`goodPrefix_of_seeds`) with
   leverages ≤ J₀/√N and ≤ ½ (Lemma 3.2, (1/N)Σ‖U_i‖⁴ = κ_U² (N/r_U) winAvg P₄), and `restrictedAC_succ` gives (5.2) at
   k + 1 (`prefixEvent_succ`). -/
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.Measurable.StructuralEvent
import TensorEngine.Proofs.Programs.Measurable.TestClass

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}
  {D : Design mat tr σ φ θ}

lemma lt_of_not_mem_devEvent {k : ℕ} {z : D.ι} {o : D.O} {f : (Fin k → ℝ) → ℝ} {ε : ℝ}
    {E : Fin (D.N z) → Fin k → ℝ} (h : E ∉ devEvent D k z o f ε) :
    |winAvg (D.r z o) (fun i => f (GenX.resGen mat tr (D.X z) k E i)) - ∫ u, f u ∂(limLaw mat tr σ φ θ k)| < ε :=
  not_le.1 h

lemma weightLaw_initCol_compl {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S)ᶜ = Limits.weightLaw n k Sᶜ := by
  rw [← Set.preimage_compl, ← Measure.map_apply (measurable_initCol n k) hS.compl, weightLaw_map_initCol]

/-- |a w − b p| < δ when |a − b|, |w − p| < η ≤ 1, |b| ≤ B, |p| ≤ P and η (B + P + 1) ≤ δ. -/
lemma abs_mul_sub_mul_lt {a b w p B P η δ : ℝ} (hb : |b| ≤ B) (hp : |p| ≤ P) (hη : η ≤ 1)
    (hηδ : η * (B + P + 1) ≤ δ) (ha : |a - b| < η) (hw : |w - p| < η) : |a * w - b * p| < δ := by
  have hA : |a| ≤ B + 1 := by linarith [abs_sub_abs_le_abs_sub a b]
  have e : a * w - b * p = a * (w - p) + (a - b) * p := by ring
  have h1 : |a| * |w - p| < (B + 1) * η :=
    (mul_le_mul_of_nonneg_right hA (abs_nonneg _)).trans_lt
      (mul_lt_mul_of_pos_left hw (by linarith [abs_nonneg b]))
  have h2 : |a - b| * |p| ≤ η * P := mul_le_mul ha.le hp (abs_nonneg _) (by linarith [abs_nonneg (a - b)])
  rw [e]
  calc |a * (w - p) + (a - b) * p| ≤ |a| * |w - p| + |a - b| * |p| := by
        rw [← abs_mul, ← abs_mul]
        exact abs_add_le _ _
    _ < η * (B + P + 1) := by linarith
    _ ≤ δ := hηδ

variable (D) in
/-- Eventually along F, every κ_a with a < K is within η of 1. -/
lemma Design.eventually_κ (K : ℕ) {η : ℝ} (hη : 0 < η) : ∀ᶠ z in D.F, ∀ a ∈ range K, |D.κ z a - 1| < η :=
  (Filter.eventually_all_finset _).2 fun a _ =>
    ((D.gram a).eventually (Metric.ball_mem_nhds 1 hη)).mono fun z hz => by
      simpa [Design.κ, Design.oIn, Real.dist_eq] using hz

/-- The weighted Gram of same-class inputs within δ of the population one, from its window seed within η and its
    weight within η of 1. -/
lemma ip_xin_close {k : ℕ} {z : D.ι} (G : Fin (D.N z) → Fin k → ℝ) {a b : ℕ} (hab : cls mat tr a = cls mat tr b)
    {p P η δ : ℝ} (hp : |p| ≤ P) (hη : η ≤ 1) (hηδ : η * (1 + P + 1) ≤ δ) (hκ : |D.κ z a - 1| < η)
    (hw : |winAvg (D.r z (D.oIn a)) (fun i => inp σ φ k a (G i) * inp σ φ k b (G i)) - p| < η) :
    |ip (GenX.xin (D.X z) G a) (GenX.xin (D.X z) G b) - p| < δ := by
  rw [D.ip_xin z G hab, ← one_mul p]
  exact abs_mul_sub_mul_lt (by simp) hp hη hηδ hκ hw

/-- The rows of the opposite-class inputs: weight ω_U on the window of the output of k, 0 below. -/
lemma xin_opp (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {t : ℕ} (ht : cls mat tr t = oppClass mat tr k)
    (i : Fin (D.N z)) : GenX.xin (D.X z) G t i =
      (if (i : ℕ) < D.r z (D.oOut k) then D.ω z (oppClass mat tr k) else 0) * inp σ φ k t (G i) := by
  rw [D.weighted, ← D.oIn_opp ht, Design.oIn, ht]

/-- (1/N)Σ_i (Σ_(t ∈ S) x_t(i)²)² = κ_U² (N/r_U) winAvg P₄ for opposite-class inputs S. -/
lemma fourth_opp (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {S : Finset ℕ}
    (hS : ∀ t ∈ S, cls mat tr t = oppClass mat tr k) {t₀ : ℕ} (ht₀ : t₀ ∈ S) :
    (D.N z : ℝ)⁻¹ * ∑ i, (∑ j ∈ S, GenX.xin (D.X z) G j i ^ 2) ^ 2
      = D.κ z t₀ ^ 2 * (D.N z / D.r z (D.oOut k)) *
        winAvg (D.r z (D.oOut k)) fun i => (∑ j ∈ S, inp σ φ k j (G i) ^ 2) ^ 2 := by
  have hN : (D.N z : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (D.N_pos z).ne'
  have hr : (D.r z (D.oOut k) : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (D.r_pos z _).ne'
  have e : ∀ i, (∑ j ∈ S, GenX.xin (D.X z) G j i ^ 2) ^ 2 = (if (i : ℕ) < D.r z (D.oOut k) then
      D.ω z (oppClass mat tr k) ^ 4 else 0) * (∑ j ∈ S, inp σ φ k j (G i) ^ 2) ^ 2 := fun i => by
    rw [sum_congr rfl fun j hj => by rw [xin_opp z G (hS j hj)]]
    split_ifs
    · simp only [mul_pow, ← mul_sum]
      ring
    · simp
  simp only [e]
  rw [inv_mul_sum_window (D.r_pos z _), Design.κ, D.oIn_opp (hS t₀ ht₀), hS t₀ ht₀]
  field_simp

variable {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a)) (hT : TestClass mat tr σ φ θ T)
include hφm hT

/-- **The structural event** at k + 1 for q_* > 0 (P76 (5.16), (5.22)): rate events on which the rows
    are restrictedly absolutely continuous w.r.t. μ_k, every prefix is good and every leverage is ≤ J₀/√N and ≤ ½.
    The Gram seeds are the same-class pairs only, each averaged over its class window (M1). -/
theorem exists_struct_event {k : ℕ} (hI : PrefixInvariant D T k) (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) :
    ∃ (S : ∀ z, Set (Fin (D.N z) → Fin k → ℝ)) (J₀ : ℝ), RateEvent D k S ∧
      (∀ z, RestrictedAC (Limits.weightLaw (D.N z) k) (limLaw mat tr σ φ θ k) (S z)
        fun i E => GenX.resGen mat tr (D.X z) k E i) ∧
      ∀ z, ∀ f ∈ S z, GoodPrefix mat tr (D.X z) (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) f ∧
        ∀ i, projU (GenX.xin (D.X z) (GenX.resGen mat tr (D.X z) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) i i ≤ J₀ / √(D.N z) ∧
          projU (GenX.xin (D.X z) (GenX.resGen mat tr (D.X z) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) i i ≤ 1 / 2 := by
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  set ν := limLaw mat tr σ φ θ k
  have hL2 := hT.memLp_inp (k := k) hφm
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hSU : ∀ t ∈ SU, cls mat tr t = oppClass mat tr k := fun t ht => (mem_retained_iff.1 ht).2.1
  obtain ⟨δ, hδ, H, _, htol⟩ := exists_seed_tol (mat := mat) (tr := tr) hL2
  -- the window seed tolerance η: weights within η of 1 and seeds within η give Grams within δ
  set P := ∑ p ∈ range (k + 1) ×ˢ range (k + 1), |popGram σ φ ν p.1 p.2|
  have hP : ∀ a < k + 1, ∀ b < k + 1, |popGram σ φ ν a b| ≤ P := fun a ha b hb =>
    single_le_sum (f := fun p : ℕ × ℕ => |popGram σ φ ν p.1 p.2|) (fun _ _ => abs_nonneg _)
      (mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩ : (a, b) ∈ range (k + 1) ×ˢ range (k + 1))
  have hP0 : 0 ≤ P := sum_nonneg fun _ _ => abs_nonneg _
  set η := min 1 (δ / (P + 2))
  have hη : 0 < η := lt_min one_pos (by positivity)
  have hηδ : η * (1 + P + 1) ≤ δ := by
    rw [show 1 + P + 1 = P + 2 by ring, ← le_div_iff₀ (by positivity)]
    exact min_le_right _ _
  -- the same-class seed tests and the fourth-moment test
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set P4 : (Fin k → ℝ) → ℝ := fun u => (∑ j ∈ SU, inp σ φ k j u ^ 2) ^ 2
  have hm4 : Measurable P4 := (Finset.measurable_sum _ fun j _ => (measurable_inp hφm k j).pow_const 2).pow_const 2
  have ha4 : D.Adm (D.oOut k) P4 := (Design.Adm.sum _ fun j hj => (D.oIn_opp (hSU j hj) ▸ D.adm_inp k j).pow 2).pow 2
  obtain ⟨K, hK0, hK⟩ : ∃ K : ℝ, 0 ≤ K ∧ ∀ᶠ z in D.F, SU.Nonempty → (D.N z : ℝ) ≤ K * D.r z (D.oOut k) := by
    by_cases hex : ∃ j < k, cls mat tr j = oppClass mat tr k
    · obtain ⟨K, hK⟩ := D.width k hex
      exact ⟨max K 0, le_max_right _ _, hK.mono fun z hz _ =>
        hz.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (Nat.cast_nonneg _))⟩
    · exact ⟨0, le_rfl, Filter.Eventually.of_forall fun z ⟨t, ht⟩ =>
        absurd ⟨t, (mem_retained_iff.1 ht).1, hSU t ht⟩ hex⟩
  set Mf := 4 * K * (∫ u, P4 u ∂ν + 1)
  have hP4 : 0 ≤ ∫ u, P4 u ∂ν := integral_nonneg fun u => by positivity
  have hMf : 0 ≤ Mf := mul_nonneg (by positivity) (by linarith)
  set Nstr := max 1 ⌈4 * (2 * H * √Mf) ^ 2⌉₊
  set Q := (range (k + 1) ×ˢ range (k + 1)).filter fun p => cls mat tr p.1 = cls mat tr p.2
  -- the zero-pivot relations
  set Z := (range k).filter fun s => cholRec (cls mat tr) (popGram σ φ ν) s s = 0
  set Nrel : ∀ z, Set (Fin (D.N z) → Fin k → ℝ) := fun z =>
    {f | ∃ (i : Fin (D.N z)) (s : Z), relRes mat tr σ φ ν s (GenX.resGen mat tr (D.X z) k f i) ≠ 0}
  have hrelm : ∀ (s : Z), Measurable (relRes mat tr σ φ ν s) := fun s => measurable_relRes hφm s
  have hrel0 : ∀ (s : Z), relRes mat tr σ φ ν s =ᵐ[ν] 0 := fun s => by
    have hs := mem_filter.1 s.2
    exact relRes_ae_zero hL2 (mem_range.1 hs.1) hs.2
  have hNm : ∀ z, MeasurableSet (Nrel z) := fun z => by
    simp only [Nrel, Set.ofPred_exists]
    exact MeasurableSet.iUnion fun i => MeasurableSet.iUnion fun s =>
      ((hrelm s).comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ (D.meas z) k)))
        (MeasurableSet.singleton 0).compl
  have hS0 : RateEvent D k fun z => Ω z ∩ (Nrel z)ᶜ := by
    refine ⟨fun z => (hΩm z).inter (hNm z).compl, D.rateClosed.mono (fun z => ?_) hΩ⟩
    have hsub : (Ω z ∩ (Nrel z)ᶜ)ᶜ ⊆ (Ω z)ᶜ ∪ (Ω z ∩ Nrel z) := fun f hf => by
      by_cases h : f ∈ Ω z
      · exact Or.inr ⟨h, by simpa [h] using hf⟩
      · exact Or.inl h
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
    rw [relations_hold_on_event (hac z) hrelm hrel0, add_zero]
  refine ⟨fun z => Ω z ∩ (Nrel z)ᶜ ∩ (⋂ p ∈ Q, (devEvent D k z (D.oIn p.1) (h2 p) η)ᶜ) ∩
    (devEvent D k z (D.oOut k) P4 1)ᶜ ∩ {_f | Nstr ≤ D.m z} ∩
    {_f | (∀ a ∈ range (k + 1), |D.κ z a - 1| < η) ∧ (SU.Nonempty → (D.N z : ℝ) ≤ K * D.r z (D.oOut k))},
    2 * H * √Mf,
    ((((hS0.inter (RateEvent.biInter Q fun p hp => hI.rateEvent (D.oIn p.1)
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      (hT.mul_mem (hT.inp_mem p.1) (hT.inp_mem p.2))
      ((D.adm_inp k p.1).mul (D.oIn_eq (mem_filter.1 hp).2 ▸ D.adm_inp k p.2)) hη)).inter
      (hI.rateEvent (D.oOut k) hm4 (hT.pow_mem (hT.sum_mem _ fun j _ => hT.pow_mem (hT.inp_mem j) 2) 2) ha4
        one_pos)).inter (rateEvent_ge D k Nstr)).inter
      (rateEvent_of_eventually D k ((D.eventually_κ (k + 1) hη).and hK))),
    fun z => (hac z).mono fun f hf => hf.1.1.1.1.1, fun z f hf => ?_⟩
  obtain ⟨⟨⟨⟨⟨-, hN⟩, hseed⟩, h4⟩, hNn⟩, hκ, hKz⟩ := hf
  set G := GenX.resGen mat tr (D.X z) k f
  set x := GenX.xin (D.X z) G
  obtain ⟨hC', hD', hq', hinv⟩ := htol (blockGram mat tr σ φ ν fun a b => ip (x a) (x b)) fun a ha b hb => by
    by_cases hab : cls mat tr a = cls mat tr b
    · have h := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hseed (a, b)
        (mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩, hab⟩))
      rw [blockGram, if_pos hab]
      exact ip_xin_close G hab (hP a ha b hb) (min_le_left _ _) hηδ (hκ a (mem_range.2 ha))
        (by simpa only [h2, popGram] using h)
    · rw [blockGram, if_neg hab, sub_self, abs_zero]
      exact hδ
  rw [gramMat_blockGram] at hC' hD'
  rw [qF_blockGram] at hq'
  rw [invNormF_blockGram] at hinv
  have hM : (D.N z : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, x j i ^ 2) ^ 2 ≤ Mf := by
    rcases SU.eq_empty_or_nonempty with h0 | ⟨t, ht⟩
    · simp only [h0, sum_empty]
      simpa using hMf
    have hw := lt_of_not_mem_devEvent h4
    have hκt := hκ t (mem_range.2 ((mem_retained_iff.1 ht).1.trans k.lt_succ_self))
    have hr : (0 : ℝ) < D.r z (D.oOut k) := Nat.cast_pos.2 (D.r_pos z _)
    rw [fourth_opp z G hSU ht]
    refine mul_le_mul (mul_le_mul ?_ ?_ (by positivity) (by norm_num)) ?_ (winAvg_nonneg _ fun i => by positivity)
      (by positivity)
    · nlinarith [abs_lt.1 hκt, min_le_left 1 (δ / (P + 2))]
    · rw [div_le_iff₀ hr]
      exact hKz ⟨t, ht⟩
    · linarith [le_abs_self (winAvg (D.r z (D.oOut k)) (fun i => P4 (G i)) - ∫ u, P4 u ∂ν)]
  have hNN : Nstr ≤ D.N z := hNn.trans ((D.m_le z (D.oOut k)).trans (D.r_le z _))
  have hhalf := projU_le_half x SU hinv hM hNN
  refine ⟨goodPrefix_of_seeds (D.rowWeighted z) (fun s hs h0 i => ?_) hC' hD' (hq' hq)
    fun i => (hhalf i).trans_lt (by norm_num), fun i => ⟨projU_le x SU hinv hM i, hhalf i⟩⟩
  by_contra hne
  exact hN ⟨i, ⟨s, mem_filter.2 ⟨mem_range.2 hs, h0⟩⟩, hne⟩

/-- **(5.1)–(5.2) at k + 1** from the invariant at k (P76 §5.3–§5.6). -/
theorem prefixEvent_succ {k : ℕ} (hI : PrefixInvariant D T k) : PrefixEvent D (k + 1) := by
  have hint := hT.integrable_resStar_sq (k := k) hφm
  by_cases hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)
  · obtain ⟨S, J₀, ⟨hSm, hS⟩, hac, hgood⟩ := exists_struct_event hφm hT hI hq
    refine ⟨fun z => initCol ⁻¹' S z, fun z => measurable_initCol _ k (hSm z), D.rateClosed.mono (fun z => ?_) hS, fun z =>
      restrictedAC_succ hφm (D.meas z) (D.rowWeighted z) (hSm z) subset_rfl (hac z) hint
        fun _ f hf => (hgood z f hf).1⟩
    rw [weightLaw_initCol_compl (hSm z)]
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  refine ⟨fun z => initCol ⁻¹' Ω z, fun z => measurable_initCol _ k (hΩm z), D.rateClosed.mono (fun z => ?_) hΩ, fun z =>
    restrictedAC_succ hφm (D.meas z) (D.rowWeighted z) (hΩm z) subset_rfl (hac z) hint fun h => absurd h hq⟩
  rw [weightLaw_initCol_compl (hΩm z)]

end TensorEngine.Programs.Measurable
