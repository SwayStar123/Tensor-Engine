/- The event half of the induction step (P76 §5.3–§5.6, (5.1)–(5.2) at m + 1; gap G5a).

   From the invariant at k for a test class T on a design: if q_* = 0, Ω_(k+1) = Ω_k (P76 (5.9)); if q_* > 0,
   Ω_(k+1) = Ω_k ∩ 𝒩ᶜ ∩ S(δ) ∩ {P P₄ ≤ μP₄ + 1} ∩ {m ≥ N_str} (P76 (5.16), `exists_struct_event`): the zero-pivot
   relations cost 0 on Ω_k ((5.7)), the same-class Gram seeds x_a x_b (a, b ≤ k, each over its class window; the
   other pairs enter `exists_seed_tol` at their population values, `blockGram`) and the fourth-moment test
   P₄ = (Σ_(t ∈ S_U) x_t²)² cost their rates at k, and the small widths cost 0 beyond N_str ((5.22)); on this
   event every prefix is good (`goodPrefix_of_seeds`) with leverages ≤ J₀/√n and ≤ ½ (Lemma 3.2), so
   `restrictedAC_succ` gives (5.2) at k + 1 (`prefixEvent_succ`). -/
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.Measurable.StructuralEvent
import TensorEngine.Proofs.Programs.Measurable.TestClass

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {D : Design mat tr σ φ}

lemma lt_of_not_mem_devEvent {k : ℕ} {z : D.ι} {o : D.O} {f : (Fin k → ℝ) → ℝ} {ε : ℝ}
    {E : Fin (D.N z) → Fin k → ℝ} (h : E ∉ devEvent D k z o f ε) :
    |winAvg (D.r z o) (fun i => f (GenX.resGen mat tr (D.X z) k E i)) - ∫ u, f u ∂(limLaw mat tr σ φ 1 k)| < ε :=
  not_le.1 h

lemma weightLaw_initCol_compl {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S)ᶜ = Limits.weightLaw n k Sᶜ := by
  rw [← Set.preimage_compl, ← Measure.map_apply (measurable_initCol n k) hS.compl, weightLaw_map_initCol]

variable {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a)) (hT : TestClass mat tr σ φ 1 T)
include hφm hT

/-- **The structural event** at k + 1 for q_* > 0 (P76 (5.16), (5.22)): rate events on which the rows
    are restrictedly absolutely continuous w.r.t. μ_k, every prefix is good and every leverage is ≤ J₀/√N and ≤ ½.
    The Gram seeds are the same-class pairs only, each averaged over its class window (M1). -/
theorem exists_struct_event {k : ℕ} (hI : PrefixInvariant D T k) (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ 1 k)) :
    ∃ (S : ∀ z, Set (Fin (D.N z) → Fin k → ℝ)) (J₀ : ℝ), RateEvent D k S ∧
      (∀ z, RestrictedAC (Limits.weightLaw (D.N z) k) (limLaw mat tr σ φ 1 k) (S z)
        fun i E => GenX.resGen mat tr (D.X z) k E i) ∧
      ∀ z, ∀ f ∈ S z, GoodPrefix mat tr (D.X z) (retained mat tr σ φ (limLaw mat tr σ φ 1 k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ 1 k) (oppClass mat tr k)) f ∧
        ∀ i, projU (GenX.xin (D.X z) (GenX.resGen mat tr (D.X z) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ 1 k) (oppClass mat tr k)) i i ≤ J₀ / √(D.N z) ∧
          projU (GenX.xin (D.X z) (GenX.resGen mat tr (D.X z) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ 1 k) (oppClass mat tr k)) i i ≤ 1 / 2 := by
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  set ν := limLaw mat tr σ φ 1 k
  have hL2 := hT.memLp_inp (k := k) hφm
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨δ, hδ, H, htol⟩ := exists_seed_tol hL2 hq
  -- the same-class seed tests and the fourth-moment test
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set P4 : (Fin k → ℝ) → ℝ := fun u => (∑ j ∈ SU, inp σ φ k j u ^ 2) ^ 2
  have hm4 : Measurable P4 := (Finset.measurable_sum _ fun j _ => (measurable_inp hφm k j).pow_const 2).pow_const 2
  set Mf := ∫ u, P4 u ∂ν + 1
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
    refine ⟨fun z => (hΩm z).inter (hNm z).compl, hΩ.mono fun z => ?_⟩
    have hsub : (Ω z ∩ (Nrel z)ᶜ)ᶜ ⊆ (Ω z)ᶜ ∪ (Ω z ∩ Nrel z) := fun f hf => by
      by_cases h : f ∈ Ω z
      · exact Or.inr ⟨h, by simpa [h] using hf⟩
      · exact Or.inl h
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
    rw [relations_hold_on_event (hac z) hrelm hrel0, add_zero]
  refine ⟨fun z => Ω z ∩ (Nrel z)ᶜ ∩ (⋂ p ∈ Q, (devEvent D k z (D.oIn p.1) (h2 p) δ)ᶜ) ∩
    (devEvent D k z D.full P4 1)ᶜ ∩ {_f | Nstr ≤ D.m z}, 2 * H * √Mf,
    (((hS0.inter (RateEvent.biInter Q fun p _ => hI.rateEvent (D.oIn p.1)
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      (hT.mul_mem (hT.inp_mem p.1) (hT.inp_mem p.2)) hδ)).inter
      (hI.rateEvent D.full hm4 (hT.pow_mem (hT.sum_mem _ fun j _ => hT.pow_mem (hT.inp_mem j) 2) 2) one_pos)).inter
      (rateEvent_ge D k Nstr)), fun z => (hac z).mono fun f hf => hf.1.1.1.1, fun z f hf => ?_⟩
  obtain ⟨⟨⟨⟨-, hN⟩, hseed⟩, h4⟩, hNn⟩ := hf
  set G := GenX.resGen mat tr (D.X z) k f
  set x := GenX.xin (D.X z) G
  have hxU : ∀ j ∈ SU, ∀ i, x j i = inp σ φ k j (G i) := fun j hj =>
    D.xin_unit z G (mem_retained_iff.1 hj).2.1 (Or.inr rfl)
  obtain ⟨hC', hD', hq', hinv⟩ := htol (blockGram mat tr σ φ ν fun a b => ip (x a) (x b)) fun a ha b hb => by
    by_cases hab : cls mat tr a = cls mat tr b
    · have h := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hseed (a, b)
        (mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩, hab⟩))
      rw [blockGram, if_pos hab, D.ip_xin z G hab]
      simpa only [h2, popGram] using h
    · rw [blockGram, if_neg hab, sub_self, abs_zero]
      exact hδ
  rw [gramMat_blockGram] at hC' hD'
  rw [qF_blockGram] at hq'
  rw [invNormF_blockGram] at hinv
  have hM : (D.N z : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, x j i ^ 2) ^ 2 ≤ Mf := by
    have h := lt_of_not_mem_devEvent h4
    rw [D.winAvg_full] at h
    have e : ∀ i, (∑ j ∈ SU, x j i ^ 2) ^ 2 = P4 (G i) := fun i => by
      simp only [P4]
      rw [sum_congr rfl fun j hj => by rw [hxU j hj i]]
    simp only [e]
    linarith [le_abs_self ((D.N z : ℝ)⁻¹ * ∑ i, P4 (G i) - ∫ u, P4 u ∂ν)]
  have hNN : Nstr ≤ D.N z := hNn.trans ((D.m_le z D.full).trans (D.r_le z D.full))
  have hhalf := projU_le_half x SU hinv hM hNN
  refine ⟨goodPrefix_of_seeds (D.weighted z) (fun s hs h0 i => ?_) hC' hD' hq'
    fun i => (hhalf i).trans_lt (by norm_num), fun i => ⟨projU_le x SU hinv hM i, hhalf i⟩⟩
  by_contra hne
  exact hN ⟨i, ⟨s, mem_filter.2 ⟨mem_range.2 hs, h0⟩⟩, hne⟩

/-- **(5.1)–(5.2) at k + 1** from the invariant at k (P76 §5.3–§5.6). -/
theorem prefixEvent_succ {k : ℕ} (hI : PrefixInvariant D T k) : PrefixEvent D (k + 1) := by
  have hint := hT.integrable_resStar_sq (k := k) hφm
  by_cases hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ 1 k)
  · obtain ⟨S, J₀, ⟨hSm, hS⟩, hac, hgood⟩ := exists_struct_event hφm hT hI hq
    refine ⟨fun z => initCol ⁻¹' S z, fun z => measurable_initCol _ k (hSm z), hS.mono fun z => ?_, fun z =>
      restrictedAC_succ hφm (D.meas z) (D.weighted z) (hSm z) subset_rfl (hac z) hint
        fun _ f hf => (hgood z f hf).1⟩
    rw [weightLaw_initCol_compl (hSm z)]
  obtain ⟨Ω, hΩm, hΩ, hac⟩ := hI.event
  refine ⟨fun z => initCol ⁻¹' Ω z, fun z => measurable_initCol _ k (hΩm z), hΩ.mono fun z => ?_, fun z =>
    restrictedAC_succ hφm (D.meas z) (D.weighted z) (hΩm z) subset_rfl (hac z) hint fun h => absurd h hq⟩
  rw [weightLaw_initCol_compl (hΩm z)]

end TensorEngine.Programs.Measurable
