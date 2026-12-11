-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.BorelFeedback.RetainedUniqueness
import TensorEngine.Proofs.BorelFeedback.PositiveReindexMaps
import TensorEngine.Proofs.Programs.Measurable.ACZero

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (resStar resStar_ae_zero measurable_inp mem_retained_iff)

variable {M L K k : ℕ} {P : Program M L} {dead : Set ℕ} {c : Coefficients L}

/-- Existing live coefficients, frozen at their own prefixes, reconstruct the entire
    population row together with the dead-coordinate surrogate. -/
lemma hybrid_embed_center_of_coefficients (h : P.Causal c K) (hk : k ≤ K)
    (hc : ∀ j < k, P.pivot j = 0 → j ∉ dead → ∀ a ∈ P.same j,
      c j (P.pop j).θ a = P.coef j a)
    (u : Row (Fintype.card ↑(P.pos k))) :
    P.embed dead c k (P.pop k).θ u (P.surrogate dead k u) = P.frozenEmbed k u := by
  classical
  funext i
  by_cases hp : i ∈ P.pos k
  · simp only [Program.embed,Program.frozenEmbed,hp,if_true]
  · have hz : P.pivot i.val = 0 := le_antisymm
      (le_of_not_gt fun hh => hp (mem_filter.2 ⟨mem_univ _, hh⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hempty : i ∉ P.deadAt (∅ : Set ℕ) k := by simp [Program.deadAt]
    by_cases hd : i.val ∈ dead
    · have hi : i ∈ P.deadAt dead k := by simp [Program.deadAt,Program.zeros,hz,hd]
      simp only [Program.frozenEmbed,Program.embed,hp,hi,hempty,if_false,if_true]
      exact surrogate_picked_eq_sum P dead k u i hi
    · have hi : i ∉ P.deadAt dead k := by simp [Program.deadAt,hd]
      simp only [Program.frozenEmbed,Program.embed,hp,hi,hempty,if_false]
      have hclip : c i.val (P.pop k).θ = c i.val (P.pop i.val).θ := by
        rw [← clipScalars_pop P i.isLt.le]
        exact h i.val (i.isLt.trans_le hk) _ _ (fun j hj => by simp [clipScalars,hj])
      apply sum_congr rfl
      intro a ha
      rw [hclip,hc i.val i.isLt hz hd a ha]

/-- Every live exact coefficient agrees at the center with its retained population regression. -/
lemma hybrid_exact_coeff_center (h : HybridHyp P K dead c) :
    ∀ k < K, P.pivot k = 0 → k ∉ dead → ∀ a ∈ P.same k, c k (P.pop k).θ a = P.coef k a := by
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro hk hz hd
    let t := (P.pop k).θ
    have hE (u : Row (Fintype.card ↑(P.pos k))) :
        P.embed dead c k t u (P.surrogate dead k u) = P.frozenEmbed k u :=
      hybrid_embed_center_of_coefficients h.causal hk.le
        (fun j hj => ih j hj (hj.trans hk)) u
    obtain ⟨r,hr,N,hmN,hN,hex⟩ := h.exact k hk hz hd
    let f (a : ℕ) := inp 1 P.freeze k a
    have hFm (a : ℕ) : Measurable (f a) := by
      dsimp [f]
      rw [← inp_clipFrozen_eq hk a]
      exact measurable_inp (measurable_clipFrozen h.standing) k a
    have hEq :
        ∀ᵐ w ∂(P.pop k).law, f k w = ∑ a ∈ P.same k, c k t a * f a w := by
      rw [← reduced_frozen_pushforward h.standing k hk.le]
      have hB : MeasurableSet {w | f k w = ∑ a ∈ P.same k, c k t a * f a w} :=
        measurableSet_eq_fun (hFm k) (Finset.measurable_sum _ fun a _ => (hFm a).const_mul _)
      apply (ae_map_iff (p := fun w => f k w = ∑ a ∈ P.same k, c k t a * f a w)
        (measurable_frozenEmbed_aux P k).aemeasurable hB).2
      have hAE : ∀ᵐ u ∂(P.reducedLaw k), u ∉ N := by
        rw [ae_iff]
        have hSet : {u | ¬ u ∉ N} = N := Set.ext fun u => by simp
        rw [hSet]
        exact hN
      filter_upwards [hAE] with u hu
      let w := P.frozenEmbed k u
      have he := hex u hu (P.surrogate dead k u) t (by simpa [t] using hr.le)
      change P.input k (P.embed dead c k t u (P.surrogate dead k u)) t =
        ∑ a ∈ P.same k, c k t a * P.inputAt a (P.embed dead c k t u (P.surrogate dead k u)) t at he
      rw [hE] at he
      have hmain : f k w = P.input k w t := by
        simp only [f, inp, dite_eq_left le_rfl, Pi.one_apply, one_mul, Program.freeze] <;> rfl
      change f k w = _
      rw [hmain, he]
      apply sum_congr rfl
      intro a ha
      rw [inputAt_population P (mem_retained_iff.1 ha).1.le]
    have hZero :
        ∀ᵐ w ∂(P.pop k).law, f k w = ∑ a ∈ P.same k, P.coef k a * f a w := by
      have hz' := resStar_ae_zero (population_resStar_sq_integrable h.standing hk) hz
      filter_upwards [hz'] with w hw
      simpa only [resStar,Pi.zero_apply,sub_eq_zero,f,Program.coef,Program.same] using hw
    apply retained_coefficients_unique h.standing hk (c k t) (P.coef k)
    filter_upwards [hEq,hZero] with w h₁ h₂
    exact h₁.symm.trans h₂

end TensorEngine.BorelFeedback
