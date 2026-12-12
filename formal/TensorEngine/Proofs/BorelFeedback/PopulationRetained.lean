import TensorEngine.Proofs.BorelFeedback.Population
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareSemantics

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded PolyMoments popGram retained)

open VarDim (squareInstance square_jointBorel square_growth unitScales)

variable {M L K k : ℕ} {P : Program M L}

lemma inp_clipFrozen_eq (hk : k < K) (a : ℕ) :
    inp 1 (clipFrozen P K) k a = inp 1 P.freeze k a := by
  unfold inp
  split_ifs with ha
  · simp only [clipFrozen, if_pos (ha.trans_lt hk)]
  · rfl

/-- Frozen input coordinates at an executed prefix have the square integrability needed for regression. -/
lemma memLp_population_inp (h : Standing P K) (k : ℕ) (hk : k < K) (a : ℕ) :
    MemLp (inp 1 P.freeze k a) 2 (P.pop k).law :=
  VarDim.population_inp_memLp (square_jointBorel P h) (square_growth P h) hk a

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
    popGram 1 P.freeze (P.pop j).law a b = popGram 1 P.freeze (P.pop k).law a b :=
  VarDim.scaled_population_gram_stage (p := unitScales) (square_jointBorel P h) hj hk hjK ha hb

/-- The retained input indices are exactly those with positive innovation in the selected class. -/
lemma mem_retained_population (h : Standing P K) {k j : ℕ} (hk : k < K) {w : Fin (2*M)} :
    j ∈ retained P.mat P.tr 1 P.freeze (P.pop k).law w ↔
      j < k ∧ cls P.mat P.tr j = w ∧ 0 < P.pivot j :=
  VarDim.mem_keep_iff_positive (square_jointBorel P h) (square_growth P h) hk

/-- A population input evaluated on a later row still reads its original scalar prefix. -/
lemma inputAt_population (P : Program M L) {a k : ℕ} (ha : a ≤ k) (u : Row k) :
    P.inputAt a u (P.pop k).θ = inp 1 P.freeze k a u := by
  simp only [Program.inputAt, inp, dif_pos ha, Pi.one_apply, one_mul, Program.freeze]
  unfold Program.input
  apply congrArg (fun t => P.φ a (GenX.restrRow ha u,t))
  funext j
  exact population_scalar_preserved P j.val j.property ha

end TensorEngine.BorelFeedback
