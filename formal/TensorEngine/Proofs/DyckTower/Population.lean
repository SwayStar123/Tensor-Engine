import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenMoments
import TensorEngine.Proofs.DyckTower.Interior

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX (restrRow measurable_restrRow)

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M} (W : Witness U k r)
variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) {i j : ℕ}

/-- Exact Convention II ratios, without a limiting aspect-ratio assumption. -/
def params (P : Program C M 0) (n : PosProfile C) : Scales :=
  ⟨1, fun j => ratioN (n.1 (P.inputClass j)) (n.1 (P.outputClass j))⟩

abbrev scales := params W.program n
abbrev lawAt (j : ℕ) := (W.program.pop (W.scales n) j).law
abbrev φ := W.program.freeze (W.scales n)
abbrev X (j i : ℕ) := inp (W.scales n).σ (W.φ n) j i
abbrev μ := W.lawAt n W.stop
abbrev Q (j : ℕ) := W.program.pivot (W.scales n) j
abbrev mean (j : ℕ) := meanStar W.program.mat W.program.tr (W.scales n).σ
  (W.φ n) (W.scales n).γ (W.lawAt n j)

def angle (i j : ℕ) := ∫ u, eg u i * W.X n W.stop j u ∂W.μ n

omit [Fintype C] [Nonempty C] in
lemma borel : W.program.jointBorel W.stop := by
  refine ⟨⟨fun j _ => ?_,fun j => j.elim0⟩,fun j => j.elim0⟩
  have e : (fun x : Row j × Row 0 => W.program.gate j x.1 x.2) =
      (fun x => W.program.gate j x.1 0) :=
    funext fun x => congrArg (W.program.gate j x.1) (Subsingleton.elim _ _)
  rw [e]
  exact (W.gateMeasurable j).comp measurable_fst

omit [Fintype C] [Nonempty C] in
lemma growth (j : ℕ) : PolyBounded (W.φ n j) := by
  refine ⟨1, 1, fun u => ?_⟩
  change |W.input j (U.skeleton.mask _ u)| ≤ _
  rw [one_mul, pow_one]
  have he : |eg (U.skeleton.mask (U.skeleton.inputClass j) u) (W.prev j)| ≤ ‖u‖ := by
    unfold eg Program.mask
    split_ifs
    all_goals first | exact norm_le_pi_norm u _ | simp
  unfold input bit Set.indicator
  split_ifs
  all_goals first | exact he.trans (le_add_of_nonneg_left zero_le_one) | simp
  all_goals positivity

omit [Fintype C] [Nonempty C] in
lemma φmeas (j : ℕ) : Measurable (W.φ n j) := by
  have he : (W.program.pop (W.scales n) j).θ = 0 := Subsingleton.elim _ _
  unfold φ Program.freeze
  rw [he]
  exact W.gateMeasurable j

lemma prior (hj : j ≤ W.stop) (f : Row j → ℝ) (hf : Measurable f) :
    (∫ u, f (restrRow hj u) ∂W.μ n) = ∫ u, f u ∂W.lawAt n j := by
  rw [← integral_map (measurable_restrRow hj).aemeasurable hf.aestronglyMeasurable,
    population_window_restrRow W.borel hj le_rfl]

omit [Fintype C] [Nonempty C] in
lemma empty (hj : j < W.stop) :
    W.program.keep (W.scales n) j (cls W.program.mat W.program.tr j) = ∅ :=
  eq_empty_iff_forall_notMem.mpr fun i hi => W.simple j hj i (mem_retained_iff.mp hi).1
    (mem_retained_iff.mp hi).2.1

omit [Fintype C] [Nonempty C] in
lemma residual (hj : j < W.stop) :
    resStar W.program.mat W.program.tr (W.scales n).σ (W.φ n) (W.lawAt n j) = W.X n j j := by
  funext u
  have he := W.empty n hj
  unfold Program.keep at he
  rw [resStar, he, sum_empty, sub_zero]

lemma stageEnergy (hj : j < W.stop) {l : ℕ} (hj' : j ≤ l) (hl : l ≤ W.stop) :
    W.Q n j = popGram (W.scales n).σ (W.φ n) (W.lawAt n l) j j := by
  rw [← scaled_population_gram_stage W.borel hj' hl hj le_rfl le_rfl]
  change (∫ u, resStar _ _ _ _ _ u ^ 2 ∂W.lawAt n j) = _
  rw [W.residual n hj]
  simp only [popGram,sq,X]

lemma energy (hj : j < W.stop) : W.Q n j = ∫ u, (W.X n W.stop j u)^2 ∂W.μ n := by
  rw [W.stageEnergy n hj hj.le le_rfl]
  simp only [X,μ,popGram,sq]

omit [Fintype C] [Nonempty C] in
lemma inactive {l : ℕ} (h : i ∉ W.route) (u : Row l) : W.X n l i u = 0 := by
  unfold X inp
  split_ifs
  · change _ * W.input i _ = 0
    simp [input,h]
  rfl

omit [Fintype C] [Nonempty C] in
lemma old {l : ℕ} (hj : j ≤ l) (u : Row l) :
    W.X n l j u = W.input j (U.skeleton.mask (U.skeleton.inputClass j) (restrRow hj u)) := by
  rw [X, inp, dite_eq_left hj]
  exact one_mul _

omit [Fintype C] [Nonempty C] in
lemma unit {l : ℕ} (hr : r ≤ l) (u : Row l) : W.X n l r u = 1 := by
  obtain ⟨s,h⟩ := W.routeHead
  simp [W.old n hr,input,h]

lemma readX (h : [i,j] <:+: W.route) (u : Row W.stop) :
    W.X n W.stop j u =
      if j ≤ k then eg u i else bit (j == W.first) (eg u i) := by
  rw [W.old n (W.before (h.subset (by simp : j ∈ [i,j]))).le]
  exact W.gateRead h u

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
