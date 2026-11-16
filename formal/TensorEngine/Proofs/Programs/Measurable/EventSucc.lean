/- The event half of the induction step (P76 §5.3–§5.6, (5.1)–(5.2) at m + 1; gap G5a).

   From the invariant at k (Borel polynomially bounded φ): if q_* = 0, Ω_(k+1) = Ω_k (P76 (5.9)); if q_* > 0,
   Ω_(k+1) = Ω_k ∩ 𝒩ᶜ ∩ S(δ) ∩ {P P₄ ≤ μP₄ + 1} ∩ {n ≥ N_str} (P76 (5.16)): the zero-pivot relations cost 0 on Ω_k
   ((5.7)), the Gram seeds x_a x_b (a, b ≤ k) at the tolerance of `exists_seed_tol` and the fourth-moment test
   P₄ = (Σ_(t ∈ S_U) x_t²)² cost their rates at k, and the small widths N_str²/n² ((5.22)); on this event every prefix is
   good (`goodPrefix_of_seeds`), so `restrictedAC_succ` gives (5.2) at k + 1 (`prefixEvent_succ`). -/
import TensorEngine.Proofs.Programs.Measurable.SeedGood
import TensorEngine.Proofs.Programs.Measurable.StructuralEvent

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

lemma measurableSet_devEvent (hX : GenX.Meas (rowX σ φ)) {k n : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (ε : ℝ) :
    MeasurableSet (devEvent mat tr σ φ k n f ε) :=
  measurableSet_le measurable_const ((measurable_const.mul (Finset.measurable_sum _ fun i _ =>
    hf.comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ hX k)))).sub_const _).abs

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

/-- **(5.1)–(5.2) at k + 1** from the invariant at k (P76 §5.3–§5.6). -/
theorem prefixEvent_succ {k : ℕ} (hI : PrefixInvariant mat tr σ φ k) : PrefixEvent mat tr σ φ (k + 1) := by
  obtain ⟨Ω, A, hA, hΩm, hΩ, hac⟩ := hI.event
  set ν := limLaw mat tr σ φ k
  have hL2 := memLp_inp_limLaw (mat := mat) (tr := tr) (σ := σ) hφm hφ k
  have hint := integrable_resStar_sq (mat := mat) (tr := tr) (σ := σ) hφm hφ k
  have hX := meas_rowX (σ := σ) hφm
  by_cases hq : 0 < qStar mat tr σ φ ν
  swap
  · refine ⟨fun n => initCol ⁻¹' Ω n, A, hA, fun n => measurable_initCol n k (hΩm n), fun n hn => ?_, fun n =>
      restrictedAC_succ hφm (hΩm n) subset_rfl (hac n) hint fun h => absurd h hq⟩
    rw [weightLaw_initCol_compl (hΩm n)]
    exact hΩ n hn
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨δ, hδ, H, htol⟩ := exists_seed_tol hL2 hq
  -- the seed tests and the fourth-moment test
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set P4 : (Fin k → ℝ) → ℝ := fun u => (∑ j ∈ SU, inp σ φ k j u ^ 2) ^ 2
  have hm2 : ∀ p, Measurable (h2 p) := fun p => (measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2)
  have hm4 : Measurable P4 := (Finset.measurable_sum _ fun j _ => (measurable_inp hφm k j).pow_const 2).pow_const 2
  have hr2 : ∀ p, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ n, 1 ≤ n → Limits.weightLaw n k (devEvent mat tr σ φ k n (h2 p) δ) ≤
      C / (n : ℝ≥0∞) ^ 2 := fun p =>
    hI.rate _ (hm2 p) ((polyBounded_inp hφ p.1).mul (polyBounded_inp hφ p.2)) δ hδ
  choose C hC hCb using hr2
  obtain ⟨C4, hC4, hC4b⟩ := hI.rate P4 hm4 ((PolyBounded.sum _ fun j _ => (polyBounded_inp hφ j).pow 2).pow 2) 1 one_pos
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
  set S : ∀ n, Set (Fin n → Fin k → ℝ) := fun n => Ω n ∩ (Nrel n)ᶜ ∩ (⋂ p ∈ Q, (devEvent mat tr σ φ k n (h2 p) δ)ᶜ) ∩
    (devEvent mat tr σ φ k n P4 1)ᶜ ∩ {_f | Nstr ≤ n}
  have hNm : ∀ n, MeasurableSet (Nrel n) := fun n => by
    simp only [Nrel, Set.ofPred_exists]
    exact MeasurableSet.iUnion fun i => MeasurableSet.iUnion fun s =>
      ((hrelm s).comp ((measurable_pi_apply i).comp (GenX.measurable_resGen mat tr _ hX k)))
        (MeasurableSet.singleton 0).compl
  have hSm : ∀ n, MeasurableSet (S n) := fun n =>
    ((((hΩm n).inter (hNm n).compl).inter (Finset.measurableSet_biInter _ fun p _ =>
      (measurableSet_devEvent hX (hm2 p) δ).compl)).inter (measurableSet_devEvent hX hm4 1).compl).inter
        (MeasurableSet.const (Nstr ≤ n))
  refine ⟨fun n => initCol ⁻¹' S n, A + ∑ p ∈ Q, C p + C4 + (Nstr : ℝ≥0∞) ^ 2,
    ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨hA, ENNReal.sum_ne_top.2 fun p _ => hC p⟩,
      hC4⟩, by simp⟩, fun n => measurable_initCol n k (hSm n), fun n hn => ?_, fun n => ?_⟩
  · rw [weightLaw_initCol_compl (hSm n)]
    refine structural_event_bound hn Q _ (hΩ n hn) ?_ (fun p _ => by rw [compl_compl]; exact hCb p n hn)
      (by rw [compl_compl]; exact hC4b n hn)
    exact relations_hold_on_event (hac n) hrelm hrel0
  · refine restrictedAC_succ hφm (hSm n) (fun f hf => hf.1.1.1.1) (hac n) hint fun _ f hf => ?_
    obtain ⟨⟨⟨⟨-, hN⟩, hseed⟩, h4⟩, hNn⟩ := hf
    set G := GenX.resGen mat tr (rowX σ φ) k f
    set x := GenX.xin (rowX σ φ) G
    have hx : ∀ a i, x a i = inp σ φ k a (G i) := fun a i => congrFun (xin_rowX G a) i
    obtain ⟨hC', hD', hq', hinv⟩ := htol (fun a b => ip (x a) (x b)) fun a ha b hb => by
      have h := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hseed (a, b) (mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩))
      simpa only [ip, hx, div_eq_inv_mul, h2, popGram] using h
    refine goodPrefix_of_seeds (fun s hs h0 i => ?_) hC' hD' hq' fun i => ?_
    · by_contra hne
      exact hN ⟨i, ⟨s, mem_filter.2 ⟨mem_range.2 hs, h0⟩⟩, hne⟩
    · have hM : (n : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, x j i ^ 2) ^ 2 ≤ Mf := by
        have h := lt_of_not_mem_devEvent h4
        simp only [P4, hx] at h ⊢
        linarith [le_abs_self ((n : ℝ)⁻¹ * ∑ i, (∑ j ∈ SU, inp σ φ k j (G i) ^ 2) ^ 2 - ∫ u, P4 u ∂ν)]
      exact (projU_le_half x SU hinv hM hNn i).trans_lt (by norm_num)

end TensorEngine.Programs.Measurable
