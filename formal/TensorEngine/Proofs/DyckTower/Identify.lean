import TensorEngine.Proofs.DyckTower.Moments
import TensorEngine.Proofs.DyckTower.Root

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX (restrRow measurable_restrRow)

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M 0} (W : Witness U k r)
variable [Fintype C] [DecidableEq C] [Nonempty C] (n : PosProfile C) {i j : ℕ}

private lemma treeTime (h : j ∈ W.tree.chain) : j < W.stop :=
  W.before (List.mem_append_left _ h)

private lemma edgeX (h : [i,j] <:+: W.tree.chain) (u : Row W.stop) :
    W.X n W.stop j u = eg u i := by
  rw [W.readX n (h.trans (List.prefix_append _ W.path).isInfix),
    ite_eq_left (W.treeLe (h.subset (by simp)))]

/-- Joint population induction for the transported angle and second moment. -/
lemma populationBlock (D : Derivation U j i)
    (hf : ∀ u, W.mean n i u = 0) (hq : 0 < W.Q n i)
    (h : D.chain ++ [j] <:+: W.tree.chain) :
    W.Q n j = power n D * W.Q n i ∧
      W.angle n i j = D.weight U n * W.Q n i := by
  induction D with
  | @leaf j i _ =>
    have hj := W.treeTime (h.subset (by simp : j ∈ [i,j]))
    have hi := W.treeTime (h.subset (by simp : i ∈ [i,j]))
    have h₀ (u) : W.mean n i u = 0 * W.X n i i u := by rw [hf,zero_mul]
    have hm := W.secondMoment n hi le_rfl h₀
    simp only [zero_pow two_ne_zero,zero_mul,zero_add] at hm
    change [i,j] <:+: W.tree.chain at h
    simp only [W.energy n hj, angle, W.edgeX n h, ← sq, hm, Derivation.weight_leaf, power,one_mul,and_self]
  | @node j i s t hs ht l p ihl ihp =>
    obtain ⟨hl,hp,hsj⟩ := W.parts h
    have hj := W.treeTime (hsj.subset (by simp : j ∈ [s,j]))
    have hs' := W.treeTime (hsj.subset (by simp : s ∈ [s,j]))
    have hit : i < t := by
      have hh := (refocusing_chain_order U W.tree).1.sublist hp.sublist
      obtain ⟨u,hu⟩ := headD p
      rw [hu,List.cons_append] at hh
      exact (List.pairwise_cons.mp hh).1 t (by simp)
    obtain ⟨hQ,hG⟩ := ihp hf hq hp
    have hq' : 0 < W.Q n t := hQ.symm ▸ mul_pos (zero_lt_one.trans_le (onePower n p)) hq
    obtain ⟨hqL,hgL⟩ := ihl (W.openMean n ht hs') hq' hl
    have hm := W.closeMean n ht hs' hq' hgL
    have hγ : (W.scales n).γ s = U.edgeRatio s n := rfl
    constructor
    · simp only [W.energy n hj, W.edgeX n hsj,W.secondMoment n hs' ht.1.le hm,
        hqL,hQ,power]
      ring
    simp only [angle, W.edgeX n hsj]
    rw [W.crossMoment n hs' ht.1.le (hit.trans ht.1) hm,hγ,hG,Derivation.weight_node]
    ring

lemma rootPop : W.Q n k = W.qStar n ∧ ∀ u, W.mean n k u = W.tree.monomial U n := by
  have hk := W.treeTime (j := k) (by simp [Refocusing.chain])
  have hr := W.tree.root.1.trans hk
  have : IsProbabilityMeasure (W.μ n) := W.probability n le_rfl
  have hq : W.Q n r = 1 := by
    rw [W.energy n hr]
    simp [W.unit n hr.le]
  have hp := zero_lt_one.trans_eq hq.symm
  obtain ⟨he,hg⟩ := W.populationBlock n W.tree.derive (W.openMean n W.tree.root hk) hp
    (List.infix_refl _)
  refine ⟨by simpa only [qStar,hq,mul_one] using he, fun u => ?_⟩
  rw [W.closeMean n W.tree.root hk hp hg, W.unit n W.tree.root.1.le, mul_one]
  exact (W.tree.monomial_eq U n).symm

/-- The pivot of a window or tail gate is the Gaussian probability of its event. -/
lemma gateProbability {d : ℝ} (hj : [i,j] <:+: W.route) (hp : j ∈ W.path)
    (hm : ∀ u, W.mean n i u = d) :
    W.Q n j = (gaussianReal 0 1).real (gate (j == W.first) d (√(W.Q n i))) := by
  have ht := W.before (hj.subset (by simp : i ∈ [i,j]))
  have h : Measurable (fun x => bit (j == W.first) x ^ 2) :=
    (measurable_const.indicator (gateMeas ..)).pow_const _
  rw [W.energy n (W.before (List.mem_append_right _ hp))]
  simp only [W.readX n hj, ite_eq_right (not_le.mpr (W.later hp))]
  rw [W.marginal n ht hm h]
  have he (z : ℝ) : bit (j == W.first) (d+√(W.Q n i)*z)^2 =
      (gate (j == W.first) d (√(W.Q n i))).indicator 1 z := by
    cases (j == W.first) <;> simp [bit,gate,Set.indicator]
  simp_rw [he]
  rw [integral_indicator_one (gateMeas ..)]

private lemma gateLive {d : ℝ} (hj : [i,j] <:+: W.route) (hp : j ∈ W.path) (hi : 0 < W.Q n i)
    (hm : ∀ u, W.mean n i u = d) : 0 < W.Q n j := by
  rw [W.gateProbability n hj hp hm]
  exact gatePos _ _ (sqrt_pos.mpr hi)

lemma lastLive : W.last ∈ W.path ∧ 0 < W.Q n W.last := by
  have h : ∀ (l : List ℕ) (i : ℕ), i :: l <:+: W.route → i :: l <:+: W.path →
      0 < W.Q n i → (i::l).getLastD 0 ∈ W.path ∧ 0 < W.Q n ((i::l).getLastD 0) := by
    intro l
    induction l with
    | nil => exact fun i _ hp hi => ⟨hp.subset (by simp : i ∈ [i]),hi⟩
    | cons j l ih =>
      intro i he hp hi
      have h₁ := (show [i,j] <:+: i::j::l from ⟨[],l,rfl⟩).trans he
      have h₂ : j::l <:+: i::j::l := ⟨[i],[],by simp⟩
      exact ih j (h₂.trans he) (h₂.trans hp) (W.gateLive n h₁
        (hp.subset (by simp)) hi (W.freshMean n (hp.subset (by simp))))
  have he : k::W.path <:+: W.route := ⟨W.tree.derive.chain,[],by simp [route,Refocusing.chain]⟩
  have h₁ := (show [k,W.first] <:+: k::W.path from ⟨[],W.rest,rfl⟩).trans he
  have hq : 0 < W.Q n k := by
    rw [(W.rootPop n).1]
    exact zero_lt_one.trans_le (onePower n W.tree.derive)
  exact h W.rest W.first ⟨W.tree.chain,[],by simp [route,path]⟩ (List.infix_refl _)
    (W.gateLive n h₁ (by simp [path]) hq (W.rootPop n).2)

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
