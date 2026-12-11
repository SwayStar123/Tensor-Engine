-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Seeds
import TensorEngine.Proofs.BorelFeedback.PopulationRetained
import TensorEngine.Proofs.BorelFeedback.FrozenPopulation
import TensorEngine.Proofs.Programs.Measurable.ParamError

open Finset MeasureTheory
open scoped Topology

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L K k : ℕ} {P : Program M L}

private lemma coefF_selected_congr {Γ Γ' Ξ Ξ' : ℕ → ℕ → ℝ}
    (hX : ∀ a ∈ insert k (P.same k), ∀ b ∈ insert k (P.same k), Γ a b = Γ' a b)
    (hU : ∀ a ∈ P.opposite k, ∀ b ∈ P.opposite k, Γ a b = Γ' a b)
    (hΞ : ∀ a ∈ P.opposite k, ∀ b ∈ insert k (P.same k), Ξ a b = Ξ' a b) :
    coefF P.mat P.tr 1 P.freeze (P.pop k).law Γ Ξ =
      coefF P.mat P.tr 1 P.freeze (P.pop k).law Γ' Ξ' := by
  have hC : solveMat Γ (P.same k) (fun j => Γ j k) =
      solveMat Γ' (P.same k) (fun j => Γ' j k) :=
    solveMat_congr (fun a ha b hb => hX a (mem_insert_of_mem ha) b (mem_insert_of_mem hb))
      (fun a ha => hX a (mem_insert_of_mem ha) k (mem_insert_self _ _))
  have hD : dF (P.same k) (P.opposite k) k Γ Ξ = dF (P.same k) (P.opposite k) k Γ' Ξ' := by
    unfold dF
    rw [hC]
    refine solveMat_congr hU fun i hi => ?_
    rw [hΞ i hi k (mem_insert_self _ _)]
    congr 1
    apply Finset.sum_congr rfl
    intro j _
    by_cases hj : j ∈ P.same k
    · rw [hΞ i hi j (mem_insert_of_mem hj)]
    · rw [solveMat_of_not_mem hj, zero_mul, zero_mul]
  change regCoef P.mat P.tr 1 P.freeze (P.pop k).law
      (solveMat Γ (P.same k) (fun j => Γ j k)) (dF (P.same k) (P.opposite k) k Γ Ξ) =
    regCoef P.mat P.tr 1 P.freeze (P.pop k).law
      (solveMat Γ' (P.same k) (fun j => Γ' j k)) (dF (P.same k) (P.opposite k) k Γ' Ξ')
  rw [hC,hD]

/-- The two Gram blocks and the retained cross block alone control the regression coefficients. -/
lemma feedback_coefficient_tol (h : Standing P K) (hk : k < K) {ε : ℝ} (hε : 0 < ε) :
    let Γ₀ := popGram 1 P.freeze (P.pop k).law
    let Ξ₀ := crossGram 1 P.freeze (P.pop k).law
    ∃ δ > 0, ∀ Γ Ξ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ insert k (P.same k) ∧ b ∈ insert k (P.same k)) ∨
        (a ∈ P.opposite k ∧ b ∈ P.opposite k) → |Γ a b - Γ₀ a b| < δ) →
      (∀ a ∈ P.opposite k, ∀ b ∈ insert k (P.same k), |Ξ a b - Ξ₀ a b| < δ) →
      dist (coefF P.mat P.tr 1 P.freeze (P.pop k).law Γ Ξ)
        (coefF P.mat P.tr 1 P.freeze (P.pop k).law Γ₀ Ξ₀) < ε := by
  classical
  intro Γ₀ Ξ₀
  let ν := (P.pop k).law
  have hdet (w : Fin (2*M)) :
      detF (retained P.mat P.tr 1 P.freeze ν w)
        (gramExt (k+1) (gramRestr (k+1) Γ₀)) ≠ 0 := by
    rw [detF, gramMat_ext_restr _ (fun j hj => Finset.mem_range.2
      ((mem_retained_iff.1 hj).1.trans (Nat.lt_succ_self k)))]
    exact (isUnit_det_gramMat_retained (memLp_population_inp h k hk) subset_rfl).ne_zero
  obtain ⟨δ,hδ,hδ'⟩ := exists_delta_of_continuousAt₂ (K := k+1)
    (F := coefF P.mat P.tr 1 P.freeze ν)
    (Γ₀ := Γ₀) (Ξ₀ := Ξ₀)
    (fun _ _ _ _ h => coefF_congr h) (continuousAt_coefF (hdet _) (hdet _)) hε
  refine ⟨δ,hδ,fun Γ Ξ hΓ hΞ => ?_⟩
  let R (a b : ℕ) : Prop := (a ∈ insert k (P.same k) ∧ b ∈ insert k (P.same k)) ∨
    (a ∈ P.opposite k ∧ b ∈ P.opposite k)
  let T (a b : ℕ) : Prop := a ∈ P.opposite k ∧ b ∈ insert k (P.same k)
  let B (a b : ℕ) := if R a b then Γ a b else Γ₀ a b
  let D (a b : ℕ) := if T a b then Ξ a b else Ξ₀ a b
  have hc : coefF P.mat P.tr 1 P.freeze ν B D = coefF P.mat P.tr 1 P.freeze ν Γ Ξ :=
    coefF_selected_congr (fun a ha b hb => if_pos (Or.inl ⟨ha,hb⟩))
      (fun a ha b hb => if_pos (Or.inr ⟨ha,hb⟩)) (fun a ha b hb => if_pos ⟨ha,hb⟩)
  rw [← hc]
  apply hδ'
  intro a _ b _
  constructor
  · by_cases hab : R a b
    · simpa [B,hab] using hΓ a b hab
    · simpa [B,hab] using hδ
  · by_cases hab : T a b
    · simpa [D,hab] using hΞ a hab.1 b hab.2
    · simpa [D,hab] using hδ

/-- The center of the empirical regression coefficients is the frozen population coefficient. -/
lemma feedback_coefF_population (h : Standing P K) (hk : k < K) :
    coefF P.mat P.tr 1 P.freeze (P.pop k).law (popGram 1 P.freeze (P.pop k).law)
      (crossGram 1 P.freeze (P.pop k).law) =
    regCoef P.mat P.tr 1 P.freeze (P.pop k).law (cStar P.mat P.tr 1 P.freeze (P.pop k).law)
      (dStar P.mat P.tr 1 P.freeze 1 (P.pop k).law) := by
  let ν := (P.pop k).law
  let S := P.same k
  let Γ := popGram 1 P.freeze ν
  let Ξ := crossGram 1 P.freeze ν
  let c := cStar P.mat P.tr 1 P.freeze ν
  have hi (a b : ℕ) : Integrable (fun u => eg u a * inp 1 P.freeze k b u) ν := by
    have hν := (probability_moments_pop h k hk.le).2
    have hm := measurable_eg k a
    have hp := polyBounded_eg (k := k) a
    have he : MemLp (fun u => eg u a) 2 ν := (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
      (hν.integrable (hm.pow_const 2).aestronglyMeasurable (by simpa only [sq] using hp.mul hp))
    exact he.integrable_mul (memLp_population_inp h k hk b)
  have he (a : ℕ) : Ξ a k - (∑ j ∈ Finset.range k, c j * Ξ a j) =
      ∫ u, eg u a * resStar P.mat P.tr 1 P.freeze ν u ∂ν := by
    have hS : S ⊆ Finset.range k := fun j hj => mem_range.2 (mem_retained_iff.1 hj).1
    rw [← Finset.sum_subset hS (fun j _ hj => by
      change solveMat Γ S (fun a => Γ a k) j * Ξ a j = 0
      rw [solveMat_of_not_mem hj,zero_mul])]
    dsimp only [Ξ,crossGram]
    simp_rw [← integral_const_mul]
    rw [← integral_finset_sum _ (fun j _ => (hi a j).const_mul _),
      ← integral_sub (hi a k) (integrable_finset_sum _ fun j _ => (hi a j).const_mul _)]
    apply integral_congr_ae
    refine ae_of_all _ fun u => ?_
    unfold resStar
    dsimp only
    rw [mul_sub,Finset.mul_sum]
    exact congrArg _ (Finset.sum_congr rfl fun j _ => by ring)
  change regCoef P.mat P.tr 1 P.freeze ν c (dF S (P.opposite k) k Γ Ξ) =
    regCoef P.mat P.tr 1 P.freeze ν c (dStar P.mat P.tr 1 P.freeze 1 ν)
  congr 1
  unfold dF dStar
  simp only [Pi.one_apply,one_mul]
  exact congrArg (solveMat Γ (P.opposite k)) (funext he)

/-- The opposite population coefficient is zero when the input residual vanishes. -/
lemma dStar_eq_zero_of_zero_pivot (h : Standing P K) (hk : k < K) (hz : P.pivot k = 0) :
    dStar P.mat P.tr 1 P.freeze 1 (P.pop k).law = 0 := by
  have hRes := resStar_ae_zero (population_resStar_sq_integrable h hk) hz
  have he (a : ℕ) : (∫ u, eg u a * resStar P.mat P.tr 1 P.freeze (P.pop k).law u ∂(P.pop k).law) = 0 := by
    have hh : (fun u => eg u a * resStar P.mat P.tr 1 P.freeze (P.pop k).law u)
        =ᵐ[(P.pop k).law] (fun _ => 0) := hRes.mono fun u hu => by simp [hu]
    rw [integral_congr_ae hh,integral_zero]
  unfold dStar
  simp only [Pi.one_apply,one_mul,he]
  funext j
  unfold solveMat
  split_ifs
  · exact congrFun (Matrix.mulVec_zero _) _
  · rfl

end TensorEngine.BorelFeedback
