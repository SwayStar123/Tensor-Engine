import TensorEngine.Proofs.DyckTower.Padding
import TensorEngine.Proofs.DyckTower.Witness

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

namespace Witness

variable {C : Type} {M k r : ℕ} {U : Usage C M 0} (W : Witness U k r)

variable {a j i : ℕ}

lemma headD (D : Derivation U j i) : ∃ t, D.chain = i :: t := by
  induction D with
  | leaf => exact ⟨[],rfl⟩
  | node _ _ _ _ _ ih =>
    obtain ⟨t,he⟩ := ih
    rw [Derivation.chain, he]
    exact ⟨_,rfl⟩

variable [Fintype C] [DecidableEq C] [Nonempty C]
lemma links : W.route.IsChain fun i j => i ∈ U.reads j :=
  List.IsChain.append_overlap (l₂ := [k]) (l₃ := W.path)
    (refocusing_chain_order U W.tree).2.2 W.reads (by simp)

lemma sorted : W.route.Pairwise (· < ·) :=
  List.isChain_iff_pairwise.mp (W.links.imp fun _ _ h => (U.causal _ _ h).1)

lemma before (hj : j ∈ W.route) : j < W.stop := by
  have hn : W.route ≠ [] := by simp [route,path]
  have h := (W.sorted.imp (fun {_ _} h => h.le)).rel_getLast hj
  change j < W.path.getLastD 0 + 1
  have he : W.route.getLast hn = W.path.getLastD 0 := by
    rw [← Option.some_inj, ← List.getLast?_eq_some_getLast]
    simp [route, List.getLast?_eq_some_getLast (show W.path ≠ [] by simp [path])]
  exact Nat.lt_succ_iff.mpr (h.trans_eq he)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma routeHead : ∃ s, W.route = r :: s := by
  obtain ⟨s,hs⟩ := headD W.tree.derive
  rw [route, Refocusing.chain,hs]
  exact ⟨_,rfl⟩

lemma treeLe (hj : j ∈ W.tree.chain) : j ≤ k := by
  have h := (List.pairwise_append.mp (refocusing_chain_order U W.tree).1).2.2
  rcases List.mem_append.mp hj with he | he
  · exact (h _ he k (by simp)).le
  exact (List.mem_singleton.mp he).le

lemma later (hj : j ∈ W.path) : k < j :=
  (List.pairwise_append.mp W.sorted).2.2 k (by simp [Refocusing.chain]) j hj

lemma predecessor (h : [i,j] <:+: W.route) : W.prev j = i := by
  obtain ⟨s,t,he⟩ := h
  have e : W.route = s ++ i :: j :: t := by simpa using he.symm
  have h₁ := List.pairwise_append.mp (e ▸ W.sorted : (s ++ i :: j :: t).Pairwise (· < ·))
  have h₂ := List.pairwise_cons.mp h₁.2.1
  have hs : s.filter (· < j) = s :=
    List.filter_eq_self.mpr fun b hb => decide_eq_true (h₁.2.2 b hb j (by simp))
  have ht : t.filter (· < j) = [] :=
    List.filter_eq_nil_iff.mpr fun b hb => by
      simpa using ((List.pairwise_cons.mp h₂.2).1 b hb).not_gt
  simp [prev, e, hs, ht, h₂.1 j (by simp)]

variable (n : PosProfile C)

abbrev inputs : InMap := W.program.paddedWith .input n (fun _ => none)
abbrev Array (W : Witness U k r) (n : PosProfile C) := Fin (Width n) → Row W.stop
abbrev rows := GenX.resGen U.skeleton.mat U.skeleton.tr (W.inputs n) W.stop (n := Width n)
abbrev feed (E : W.Array n) := xin (W.inputs n) (W.rows n E)

omit [Fintype C] [Nonempty C] in
lemma gateMeasurable (j : ℕ) : Measurable (fun u => W.program.gate j u 0) := by
  have hp : Measurable fun u => eg (U.skeleton.mask (U.skeleton.inputClass j) (k := j) u) (W.prev j) :=
    (measurable_eg j _).comp (measurable_pi_iff.mpr fun i => by
      unfold Program.mask
      split_ifs
      · exact measurable_pi_apply _
      exact measurable_const)
  change Measurable fun u => W.input j (U.skeleton.mask _ u)
  unfold input bit
  split_ifs
  all_goals first | exact measurable_const | exact hp | exact (measurable_const.indicator (gateMeas ..)).comp hp

omit [Nonempty C] in
lemma inputsMeas : GenX.Meas (W.inputs n) := by
  intro N j
  refine measurable_pi_iff.mpr fun l => ?_
  unfold inputs Program.paddedWith Program.gate BorelFeedback.Program.input
  dsimp only
  split_ifs
  · apply Measurable.const_mul
    change Measurable fun G : Fin N → Row j => W.input j (W.program.mask (W.program.inputClass j) (G l))
    exact (W.gateMeasurable j).comp (measurable_pi_apply l)
  exact measurable_const

variable (E : W.Array n)

lemma feedEq (hj : j ∈ W.route) {o : C} (ho : U.skeleton.inputClass j = o) (x : Row (n.1 o))
    (h : ∀ l : Fin (n.1 o), let i := Fin.castLE (le_outerWidth n.1 o) l
      W.input j (U.skeleton.mask o (restrRow (W.before hj).le (W.rows n E i))) = x l) :
    W.feed n E j = pad (Width n) x := by
  subst o
  funext l
  unfold feed xin
  rw [dite_eq_left (W.before hj).le]
  change (if l.val < n.1 (U.skeleton.inputClass j) then √((Width n:ℝ) / n.1 (U.skeleton.inputClass j)) *
    W.input j (U.skeleton.mask _ (restrRow (W.before hj).le (W.rows n E l))) else 0) = _
  unfold pad
  split_ifs with hl
  · exact congrArg (_ * ·) (h ⟨_,hl⟩)
  rfl

lemma gateRead (h : [i,j] <:+: W.route) (u : Row W.stop) :
    W.input j (U.skeleton.mask (U.skeleton.inputClass j)
      (restrRow (W.before (h.subset (by simp : j ∈ [i,j]))).le u)) =
      if j ≤ k then eg u i else bit (j == W.first) (eg u i) := by
  have hj := h.subset (by simp : j ∈ [i,j])
  have hi := h.subset (by simp : i ∈ [i,j])
  obtain ⟨hij,hc⟩ := U.causal j i (List.isChain_pair.mp (W.links.infix h))
  have hne : j ≠ r := by
    obtain ⟨s,hs⟩ := W.routeHead
    rw [hs] at hi
    have := (List.pairwise_cons.mp (hs ▸ W.sorted : (r::s).Pairwise (· < ·))).1
    rcases List.mem_cons.mp hi with rfl | hi
    · exact hij.ne'
    exact (lt_trans (this _ hi) hij).ne'
  simp [input,hj,hne,W.predecessor h,eg,hij,Program.mask,hc,W.before hi,restrRow]

lemma read (h : [i,j] <:+: W.route) :
    W.feed n E j = pad (Width n) (n := n.1 (U.skeleton.inputClass j)) (fun l =>
      let y := crop (le_outerWidth n.1 (U.skeleton.inputClass j)) (colOf (W.rows n E) i) l
      if j ≤ k then y else bit (j == W.first) y) := by
  have hj := h.subset (by simp : j ∈ [i,j])
  apply W.feedEq n E hj rfl
  intro l
  exact W.gateRead h _

omit [Nonempty C] in
lemma feedZero (hj : j ∉ W.route) : W.feed n E j = 0 := by
  unfold feed xin
  split_ifs with h
  · funext i
    unfold inputs Program.paddedWith
    dsimp only
    split_ifs
    · change _ * W.input j _ = 0
      simp [input,hj]
    rfl
  rfl

end Witness

end TensorEngine.BorelFeedback.VarDim.Tower
