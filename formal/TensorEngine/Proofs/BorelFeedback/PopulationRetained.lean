-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Measurable.IdentifyChol

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded PolyMoments popGram retained)

variable {M L K k : ℕ} {P : Program M L}

lemma inp_clipFrozen_eq (hk : k < K) (a : ℕ) :
    inp 1 (clipFrozen P K) k a = inp 1 P.freeze k a := by
  unfold inp
  split_ifs with ha
  · simp only [clipFrozen, if_pos (ha.trans_lt hk)]
  · rfl

/-- Frozen input coordinates at an executed prefix have the square integrability needed for regression. -/
lemma memLp_population_inp (h : Standing P K) (k : ℕ) (hk : k < K) (a : ℕ) :
    MemLp (inp 1 P.freeze k a) 2 (P.pop k).law := by
  rw [← inp_clipFrozen_eq hk a]
  have hm := Programs.Measurable.measurable_inp (σ := 1) (measurable_clipFrozen h) k a
  have hp := Programs.Measurable.polyBounded_inp (k := k) (σ := 1) (polyBounded_clipFrozen h) a
  exact (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
    ((probability_moments_pop h k hk.le).2.integrable (hm.pow_const 2).aestronglyMeasurable
      (by simpa only [sq] using hp.mul hp))

lemma inp_clipFrozen_eq_for_input {l a : ℕ} (ha : a < K) :
    inp 1 (clipFrozen P K) l a = inp 1 P.freeze l a := by
  unfold inp
  split_ifs with h
  · simp only [clipFrozen,if_pos ha]
  · rfl

/-- Earlier Gram entries are identical when read from a longer executed population prefix,
    including the terminal prefix whose next input may not be measurable. -/
lemma population_gram_stage (h : Standing P K) {j k a b : ℕ} (hj : j ≤ k) (hk : k ≤ K)
    (hjK : j < K) (ha : a ≤ j) (hb : b ≤ j) :
    popGram 1 P.freeze (P.pop j).law a b = popGram 1 P.freeze (P.pop k).law a b := by
  have he (l : ℕ) :
      popGram 1 P.freeze (P.pop l).law a b = popGram 1 (clipFrozen P K) (P.pop l).law a b := by
    simp only [popGram, inp_clipFrozen_eq_for_input (ha.trans_lt hjK),
      inp_clipFrozen_eq_for_input (hb.trans_lt hjK)]
  rw [he j, he k,
    pop_eq_frozen h j (hj.trans hk), ← limLaw_clipFrozen P K j (hj.trans hk),
    pop_eq_frozen h k hk, ← limLaw_clipFrozen P K k hk]
  exact Programs.Measurable.popGram_stage (measurable_clipFrozen h) hj ha hb

/-- The retained input indices are exactly those with positive innovation in the selected class. -/
lemma mem_retained_population (h : Standing P K) {k j : ℕ} (hk : k < K) {w : Fin (2*M)} :
    j ∈ retained P.mat P.tr 1 P.freeze (P.pop k).law w ↔
      j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot j := by
  rw [Programs.Measurable.mem_retained_iff]
  have he (hj : j < k) : P.pivot j = cholRec (cls P.mat P.tr)
      (popGram 1 P.freeze (P.pop k).law) j j ^ 2 := by
    unfold Program.pivot
    rw [Programs.Measurable.qStar_eq_cholRec_sq (memLp_population_inp h j (hj.trans hk))]
    rw [cholRec_congr (cls P.mat P.tr) j
      (fun a b ha hb => population_gram_stage h hj.le hk.le (hj.trans hk) ha hb) j]
  refine ⟨fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩, fun ⟨hj,hw,hp⟩ => ⟨hj,hw,?_⟩⟩
  · rw [he hj]
    exact sq_pos_of_ne_zero hp
  · intro hz
    rw [he hj, hz] at hp
    norm_num at hp

/-- A population input evaluated on a later row still reads its original scalar prefix. -/
lemma inputAt_population (P : Program M L) {a k : ℕ} (ha : a ≤ k) (u : Row k) :
    P.inputAt a u (P.pop k).θ = inp 1 P.freeze k a u := by
  simp only [Program.inputAt, inp, dif_pos ha, Pi.one_apply, one_mul, Program.freeze]
  unfold Program.input
  apply congrArg (fun t => P.φ a (GenX.restrRow ha u,t))
  funext j
  exact population_scalar_preserved P j.val j.property ha

/-- Earlier retained inputs are the restriction of the later retained class to that prefix. -/
lemma retained_prefix_filter (h : Standing P K) {k j : ℕ} (hk : k < K) (hj : j < k)
    {w : Fin (2*M)} (hw : cls P.mat P.tr j = w) :
    P.same j = (retained P.mat P.tr 1 P.freeze (P.pop k).law w).filter (· < j) := by
  ext a
  unfold Program.same
  rw [hw, Finset.mem_filter, mem_retained_population h (hj.trans hk), mem_retained_population h hk]
  exact ⟨fun ⟨ha,hc,hp⟩ => ⟨⟨ha.trans hj,hc,hp⟩,ha⟩, fun ⟨⟨_,hc,hp⟩,ha⟩ => ⟨ha,hc,hp⟩⟩

end TensorEngine.BorelFeedback
