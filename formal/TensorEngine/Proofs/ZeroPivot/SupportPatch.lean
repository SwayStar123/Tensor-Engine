import TensorEngine.Proofs.BorelFeedback.PopulationScalars
import TensorEngine.Proofs.ZeroPivot.NoGoTransfer

open Finset Filter MeasureTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)

variable {M L K : ℕ} {P : Program M L}

/-- Constant exactness only for the scalar vectors in the Borel sets `E k`, which read the scalars
available at instruction `k`, contain the population scalars, and are left at a fast rate. -/
structure SupportHyp (P : Program M L) (K : ℕ) (E : ℕ → Set (Row L)) : Prop where
  standing : Standing P K
  integrands : P.integrands K fun k F => H1 (P.pop k).law (P.pop k).θ F
  exact : ∀ k < K, P.pivot k = 0 →
    ∃ r > 0, ∃ N : Set (Row k), MeasurableSet N ∧ (P.pop k).law N = 0 ∧
      ∀ u ∉ N, ∀ t, ‖t - (P.pop k).θ‖ ≤ r → t ∈ E k →
        P.input k u t = ∑ a ∈ P.same k, P.coef k a * P.inputAt a u t
  measurable : ∀ k < K, MeasurableSet (E k)
  causal : ∀ k < K, ∀ t t' : Row L, (∀ j : Fin L, P.time j ≤ k → t j = t' j) → (t ∈ E k ↔ t' ∈ E k)
  mem : ∀ k < K, (P.pop k).θ ∈ E k
  rate : ∀ k < K, P.pivot k = 0 → P.badRate k fun n => {G | P.evalScalars G ∉ E k}

/-- The scalars visible at instruction `k`, zero elsewhere. -/
def Program.visible (P : Program M L) (k : ℕ) (s : {j : Fin L // P.time j ≤ k} → ℝ) : Row L :=
  fun j => if h : P.time j ≤ k then s ⟨j, h⟩ else 0

/-- At a zero pivot below `K`, outside `E k` the input is replaced by its constant-coefficient relation. -/
def Program.patch (P : Program M L) (K : ℕ) (E : ℕ → Set (Row L)) : Program M L :=
  P.withInput fun k x =>
    if k < K ∧ P.pivot k = 0 ∧ P.visible k x.2 ∉ E k then
      ∑ a ∈ P.same k, P.coef k a * P.inputAt a x.1 (P.visible k x.2)
    else P.φ k x

lemma visible_eq_clip (P : Program M L) (k : ℕ) (t : Row L) :
    P.visible k (fun j => t j.val) = clipScalars P k t := by
  funext j
  by_cases h : P.time j ≤ k <;> simp [Program.visible, clipScalars, h]

lemma inputAt_clip {a k : ℕ} (ha : a ≤ k) (u : Row k) (t : Row L) :
    P.inputAt a u (clipScalars P k t) = P.inputAt a u t := by
  unfold Program.inputAt Program.input
  rw [dif_pos ha, dif_pos ha]
  refine congrArg (fun v => P.φ a (GenX.restrRow ha u, v)) (funext fun j => ?_)
  simp [clipScalars, j.property.trans ha]

lemma patch_input (K : ℕ) (E : ℕ → Set (Row L)) (k : ℕ) (u : Row k) (t : Row L) :
    (P.patch K E).input k u t = if k < K ∧ P.pivot k = 0 ∧ clipScalars P k t ∉ E k then
      ∑ a ∈ P.same k, P.coef k a * P.inputAt a u (clipScalars P k t) else P.input k u t := by
  change (if k < K ∧ P.pivot k = 0 ∧ P.visible k (fun j => t j.val) ∉ E k then
      ∑ a ∈ P.same k, P.coef k a * P.inputAt a u (P.visible k (fun j => t j.val))
    else P.φ k (u, fun j => t j.val)) = _
  rw [visible_eq_clip]
  rfl

lemma patch_input_eq {K : ℕ} {E : ℕ → Set (Row L)} {k : ℕ}
    (hc : ∀ t t' : Row L, (∀ j : Fin L, P.time j ≤ k → t j = t' j) → (t ∈ E k ↔ t' ∈ E k))
    (u : Row k) (t : Row L) :
    (P.patch K E).input k u t = if k < K ∧ P.pivot k = 0 ∧ t ∉ E k then
      ∑ a ∈ P.same k, P.coef k a * P.inputAt a u t else P.input k u t := by
  have hmem : clipScalars P k t ∈ E k ↔ t ∈ E k :=
    hc _ _ fun j hj => by simp [clipScalars, hj]
  rw [patch_input]
  simp only [hmem]
  refine ite_congr rfl (fun h => Finset.sum_congr rfl fun a ha => ?_) fun _ => rfl
  rw [inputAt_clip (((Programs.Measurable.mem_retained_iff.1 ha).1).le) u t]

lemma patch_input_pop {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ)
    (u : Row k) : (P.patch K E).input k u (P.pop k).θ = P.input k u (P.pop k).θ := by
  rw [patch_input, clipScalars_pop P le_rfl]
  by_cases hk : k < K
  · simp [hmem k hk]
  · simp [hk]

lemma pop_patch {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ) :
    (P.patch K E).pop k = P.pop k :=
  pop_withInput (K := k + 1) (fun j _ u => patch_input_pop hmem j u) k (Nat.le_succ k)

lemma freeze_patch {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ) :
    (P.patch K E).freeze k = P.freeze k := by
  funext u
  unfold Program.freeze
  rw [pop_patch hmem k]
  exact patch_input_pop hmem k u

lemma pivot_patch {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ) :
    (P.patch K E).pivot k = P.pivot k := by
  have hf : (P.patch K E).freeze = P.freeze := funext (freeze_patch hmem)
  change Programs.Measurable.qStar P.mat P.tr 1 (P.patch K E).freeze ((P.patch K E).pop k).law = _
  rw [hf, pop_patch hmem k]
  rfl

lemma same_patch {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ) :
    (P.patch K E).same k = P.same k := by
  have hf : (P.patch K E).freeze = P.freeze := funext (freeze_patch hmem)
  change Programs.Measurable.retained P.mat P.tr 1 (P.patch K E).freeze ((P.patch K E).pop k).law _ = _
  rw [hf, pop_patch hmem k]
  rfl

lemma coef_patch {K : ℕ} {E : ℕ → Set (Row L)} (hmem : ∀ k < K, (P.pop k).θ ∈ E k) (k : ℕ) :
    (P.patch K E).coef k = P.coef k := by
  have hf : (P.patch K E).freeze = P.freeze := funext (freeze_patch hmem)
  change Programs.Measurable.cStar P.mat P.tr 1 (P.patch K E).freeze ((P.patch K E).pop k).law = _
  rw [hf, pop_patch hmem k]
  rfl

end TensorEngine.BorelFeedback
