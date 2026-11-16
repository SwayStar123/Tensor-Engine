/- The event half of the induction step (P76 §5.3–§5.6, (5.1)–(5.2) at m + 1; gap G5a).

   From the invariant at k (Borel polynomially bounded φ): if q_* = 0, Ω_(k+1) = Ω_k (P76 (5.9)); if q_* > 0,
   Ω_(k+1) = Ω_k ∩ 𝒩ᶜ ∩ S(δ) ∩ {P P₄ ≤ μP₄ + 1} ∩ {n ≥ N_str} (P76 (5.16), `exists_struct_event`): the zero-pivot
   relations cost 0 on Ω_k ((5.7)), the Gram seeds x_a x_b (a, b ≤ k) at the tolerance of `exists_seed_tol` and the
   fourth-moment test P₄ = (Σ_(t ∈ S_U) x_t²)² cost their rates at k, and the small widths N_str²/n² ((5.22)); on this
   event every prefix is good (`goodPrefix_of_seeds`) with leverages ≤ J₀/√n and ≤ ½ (Lemma 3.2), so
   `restrictedAC_succ` gives (5.2) at k + 1 (`prefixEvent_succ`). -/
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.Measurable.StructuralEvent

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma lt_of_not_mem_devEvent {k n : ℕ} {f : (Fin k → ℝ) → ℝ} {ε : ℝ} {E : Fin n → Fin k → ℝ}
    (h : E ∉ devEvent mat tr σ φ k n f ε) :
    |(n : ℝ)⁻¹ * ∑ i, f (GenX.resGen mat tr (rowX σ φ) k E i) - ∫ u, f u ∂(limLaw mat tr σ φ k)| < ε :=
  not_le.1 h

lemma weightLaw_initCol_compl {n k : ℕ} {S : Set (Fin n → Fin k → ℝ)} (hS : MeasurableSet S) :
    Limits.weightLaw n (k + 1) (initCol ⁻¹' S)ᶜ = Limits.weightLaw n k Sᶜ := by
  rw [← Set.preimage_compl, ← Measure.map_apply (measurable_initCol n k) hS.compl, weightLaw_map_initCol]

variable (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
include hφm hφ

omit hφm in
lemma polyBounded_resStar {k : ℕ} (ν : Measure (Fin k → ℝ)) : PolyBounded (resStar mat tr σ φ ν) :=
  (polyBounded_inp hφ k).sub (PolyBounded.sum _ fun j _ => (PolyBounded.const _).mul (polyBounded_inp hφ j))

lemma integrable_resStar_sq (k : ℕ) :
    Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ k) u ^ 2) (limLaw mat tr σ φ k) :=
  (polyMoments_limLaw hφm hφ k).integrable ((measurable_resStar hφm).pow_const 2).aestronglyMeasurable
    ((polyBounded_resStar hφ _).pow 2)

/-- **The structural event** at k + 1 for q_* > 0 (P76 (5.16), (5.22)): prefix events of rate n⁻² on which the rows
    are restrictedly absolutely continuous w.r.t. μ_k, every prefix is good and every leverage is ≤ J₀/√n and ≤ ½. -/
theorem exists_struct_event {k : ℕ} (hI : PrefixInvariant mat tr σ φ k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k)) :
    ∃ (S : ∀ n, Set (Fin n → Fin k → ℝ)) (J₀ : ℝ), RateEvent k S ∧
      (∀ n, RestrictedAC (Limits.weightLaw n k) (limLaw mat tr σ φ k) (S n)
        fun i E => GenX.resGen mat tr (rowX σ φ) k E i) ∧
      ∀ n, ∀ f ∈ S n, GoodPrefix mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) f ∧
        ∀ i, projU (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) i i ≤ J₀ / √n ∧
          projU (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k f))
          (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) i i ≤ 1 / 2 := by
  obtain ⟨Ω, A, hA, hΩm, hΩ, hac⟩ := hI.event
  set ν := limLaw mat tr σ φ k
  have hL2 := memLp_inp_limLaw (mat := mat) (tr := tr) (σ := σ) hφm hφ k
  have hX := meas_rowX (σ := σ) hφm
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨δ, hδ, H, htol⟩ := exists_seed_tol hL2 hq
  -- the seed tests and the fourth-moment test
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set P4 : (Fin k → ℝ) → ℝ := fun u => (∑ j ∈ SU, inp σ φ k j u ^ 2) ^ 2
  have hm4 : Measurable P4 := (Finset.measurable_sum _ fun j _ => (measurable_inp hφm k j).pow_const 2).pow_const 2
  set Mf := ∫ u, P4 u ∂ν + 1
  set Nstr := max 1 ⌈4 * (2 * H * √Mf) ^ 2⌉₊
  set Q := range (k + 1) ×ˢ range (k + 1)
  -- the zero-pivot relations
  set Z := (range k).filter fun s => cholRec (cls mat tr) (popGram σ φ ν) s s = 0
  set Nrel : ∀ n, Set (Fin n → Fin k → ℝ) := fun n =>
    {f | ∃ (i : Fin n) (s : Z), relRes mat tr σ φ ν s (GenX.resGen mat tr (rowX σ φ) k f i) ≠ 0}
  have hrelm : ∀ (s : Z), Measurable (relRes mat tr σ φ ν s) := fun s => measurable_relRes hφm s
  have hrel0 : ∀ (s : Z), relRes mat tr σ φ ν s =ᵐ[ν] 0 := fun s => by
    have hs := mem_filter.1 s.2
    exact relRes_ae_zero hL2 (mem_range.1 hs.1) hs.2
  have hNm : ∀ n, MeasurableSet (Nrel n) := fun n => by
    simp only [Nrel, Set.ofPred_exists]
    exact MeasurableSet.iUnion fun i => MeasurableSet.iUnion fun s =>
      ((hrelm s).comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ hX k)))
        (MeasurableSet.singleton 0).compl
  have hS0 : RateEvent k fun n => Ω n ∩ (Nrel n)ᶜ := by
    refine ⟨fun n => (hΩm n).inter (hNm n).compl, A, hA, fun n hn => ?_⟩
    have hsub : (Ω n ∩ (Nrel n)ᶜ)ᶜ ⊆ (Ω n)ᶜ ∪ (Ω n ∩ Nrel n) := fun f hf => by
      by_cases h : f ∈ Ω n
      · exact Or.inr ⟨h, by simpa [h] using hf⟩
      · exact Or.inl h
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
    rw [relations_hold_on_event (hac n) hrelm hrel0, add_zero]
    exact hΩ n hn
  refine ⟨fun n => Ω n ∩ (Nrel n)ᶜ ∩ (⋂ p ∈ Q, (devEvent mat tr σ φ k n (h2 p) δ)ᶜ) ∩
    (devEvent mat tr σ φ k n P4 1)ᶜ ∩ {_f | Nstr ≤ n}, 2 * H * √Mf,
    (((hS0.inter (RateEvent.biInter Q fun p _ => hI.rateEvent hφm
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      ((polyBounded_inp hφ p.1).mul (polyBounded_inp hφ p.2)) hδ)).inter
      (hI.rateEvent hφm hm4 ((PolyBounded.sum _ fun j _ => (polyBounded_inp hφ j).pow 2).pow 2) one_pos)).inter
      (rateEvent_ge Nstr)), fun n => (hac n).mono fun f hf => hf.1.1.1.1, fun n f hf => ?_⟩
  obtain ⟨⟨⟨⟨-, hN⟩, hseed⟩, h4⟩, hNn⟩ := hf
  set G := GenX.resGen mat tr (rowX σ φ) k f
  set x := GenX.xin (rowX σ φ) G
  have hx : ∀ a i, x a i = inp σ φ k a (G i) := fun a i => congrFun (xin_rowX G a) i
  obtain ⟨hC', hD', hq', hinv⟩ := htol (fun a b => ip (x a) (x b)) fun a ha b hb => by
    have h := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hseed (a, b) (mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩))
    simpa only [ip, hx, div_eq_inv_mul, h2, popGram] using h
  have hM : (n : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, x j i ^ 2) ^ 2 ≤ Mf := by
    have h := lt_of_not_mem_devEvent h4
    simp only [P4, hx] at h ⊢
    linarith [le_abs_self ((n : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, inp σ φ k j (G i) ^ 2) ^ 2 - ∫ u, P4 u ∂ν)]
  have hhalf := projU_le_half x SU hinv hM hNn
  refine ⟨goodPrefix_of_seeds (fun s hs h0 i => ?_) hC' hD' hq' fun i => (hhalf i).trans_lt (by norm_num),
    fun i => ⟨projU_le x SU hinv hM i, hhalf i⟩⟩
  by_contra hne
  exact hN ⟨i, ⟨s, mem_filter.2 ⟨mem_range.2 hs, h0⟩⟩, hne⟩

/-- **(5.1)–(5.2) at k + 1** from the invariant at k (P76 §5.3–§5.6). -/
theorem prefixEvent_succ {k : ℕ} (hI : PrefixInvariant mat tr σ φ k) : PrefixEvent mat tr σ φ (k + 1) := by
  have hint := integrable_resStar_sq (mat := mat) (tr := tr) (σ := σ) hφm hφ k
  by_cases hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k)
  · obtain ⟨S, J₀, ⟨hSm, A, hA, hS⟩, hac, hgood⟩ := exists_struct_event hφm hφ hI hq
    refine ⟨fun n => initCol ⁻¹' S n, A, hA, fun n => measurable_initCol n k (hSm n), fun n hn => ?_, fun n =>
      restrictedAC_succ hφm (hSm n) subset_rfl (hac n) hint fun _ f hf => (hgood n f hf).1⟩
    rw [weightLaw_initCol_compl (hSm n)]
    exact hS n hn
  obtain ⟨Ω, A, hA, hΩm, hΩ, hac⟩ := hI.event
  refine ⟨fun n => initCol ⁻¹' Ω n, A, hA, fun n => measurable_initCol n k (hΩm n), fun n hn => ?_, fun n =>
    restrictedAC_succ hφm (hΩm n) subset_rfl (hac n) hint fun h => absurd h hq⟩
  rw [weightLaw_initCol_compl (hΩm n)]
  exact hΩ n hn

end TensorEngine.Programs.Measurable
