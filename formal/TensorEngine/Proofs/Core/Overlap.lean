/- Verifies the core's score-value overlap decision (`Core/Overlap.lean`): a decided average has P36's shape in the
   bound graph. The weights are rows of a pairwise contraction over the same coordinates; its two operands and the
   values are maps of one norm's output over exactly the contracted coordinates; the three maps are distinct draws,
   each `Dependence.Independent` of what it is applied to (across layers too); every op walked is declared and none
   is a stream's start. The value is the lookup law's max(pi, 1 / |contracted|) read from the trusted collision
   exponent, or Theta(1) for a dense input of fixed size. Trusted: the declared carries, the collision exponent, the
   fixed dense inputs and the dims' sizes, and the draws' independence (`Proofs/Core/Dependence.lean`). -/
import TensorEngine.Core.Overlap
import TensorEngine.Proofs.Core.Dependence

namespace TensorEngine.Core.Overlap

open Dependence TensorEngine.Rules

universe u v

variable {ops : List Op} {cs : List Carry} {t : String} {o : Op}

theorem producerOf_sound (h : producerOf ops cs t = some o) :
    o ∈ ops ∧ o.node.out = t ∧ ∀ c ∈ cs, c.start ≠ t := by
  unfold producerOf at h
  split at h
  · cases h
  · rename_i hn
    exact ⟨List.mem_of_find?_eq_some h, by simpa using List.find?_some h,
      fun c hc he => hn (List.any_eq_true.mpr ⟨c, hc, by simp [he]⟩)⟩

/-- An op behind a tensor is declared and in the graph, and no stream starts at its output. -/
theorem behind_sound {rs : List Role} (h : behind ops cs t = some (o, rs)) :
    o ∈ ops ∧ o.declared = some rs ∧ ∀ c ∈ cs, c.start ≠ o.node.out := by
  unfold behind at h
  split at h
  · rename_i o' ho
    obtain ⟨hm, hout, hs⟩ := producerOf_sound ho
    obtain ⟨r, hr, he⟩ := Option.map_eq_some_iff.mp h
    simp only [Prod.mk.injEq] at he
    obtain ⟨rfl, rfl⟩ := he
    exact ⟨hm, hr, fun c hc => hout ▸ hs c hc⟩
  · cases h

theorem mapBehind_sound {m : MapAt} (h : mapBehind ops cs t = some m) :
    behind ops cs t = some (m.op, [Role.map m.axes m.kept]) := by
  unfold mapBehind at h
  split at h
  · rename_i heq
    cases h
    exact heq
  · cases h

theorem lookupGram_spec {c : Option Exp} {over e : Exp} (h : lookupGram c over = some e) :
    ((over.neg.le (c.getD over.neg) = true ∧ e = (c.getD over.neg).smul (1 / 2)) ∨
      ((c.getD over.neg).le over.neg = true ∧ e = over.neg.smul (1 / 2))) := by
  unfold lookupGram at h
  dsimp only at h
  split at h
  · rename_i hr
    cases h
    exact .inl ⟨hr, rfl⟩
  · split at h
    · rename_i hp
      cases h
      exact .inr ⟨hp, rfl⟩
    · cases h

/-- The Gram's exponent is a lookup's rows read through its collision law, or a dense input of fixed size's. -/
theorem gram_sound {s : Shared} {e : Exp} (h : gram ops cs s = some e) :
    (∃ lk ids, behind ops cs s.input = some (lk, [Role.lookup]) ∧ lk ∈ ops ∧ (∀ c ∈ cs, c.start ≠ lk.node.out) ∧
        lk.node.ins[0]? = some ids ∧ (∀ x ∈ ops, x.node.out ≠ ids) ∧
        ((s.over.neg.le (lk.data.collision.getD s.over.neg) = true ∧
            e = (lk.data.collision.getD s.over.neg).smul (1 / 2)) ∨
          ((lk.data.collision.getD s.over.neg).le s.over.neg = true ∧ e = s.over.neg.smul (1 / 2)))) ∨
    (e = Exp.one ∧ fixedInput ops (source ops cs ops.length s.input) = true) := by
  unfold gram at h
  split at h
  · rename_i lk heq
    obtain ⟨hm, -, hs⟩ := behind_sound heq
    split at h
    · rename_i ids hids
      split at h
      · cases h
      · rename_i hn
        refine .inl ⟨lk, ids, heq, hm, hs, hids, ?_, lookupGram_spec h⟩
        intro x hx hxe
        exact hn (List.any_eq_true.mpr ⟨x, hx, by simp [hxe]⟩)
    · cases h
  · split at h
    · rename_i hf
      cases h
      exact .inr ⟨rfl, hf⟩
    · cases h

/-- P36's shape at `o`: what its decided shared input says of the bound graph. -/
theorem shared_sound {a : Analysis} {s : Shared} (ha : a = analyse (ops.map (·.node)) cs)
    (h : shared a ops cs o = some s) :
    o.data.roles = [some Role.weights, some Role.values] ∧
    ∃ (sc : ScoresAt) (m0 m1 m2 : MapAt) (n : NormAt) (p0 p1 p2 : String),
      (∃ w r, o.node.ins[0]? = some w ∧ rowsBehind ops cs w = some r ∧ scoresBehind ops cs r = some sc ∧
        sc.queries = sc.keys ∧ ∀ i ∈ sc.queries, m0.kept[i]? = some none) ∧
      (∃ qi ki, sc.op.node.ins[0]? = some qi ∧ sc.op.node.ins[1]? = some ki ∧
        mapBehind ops cs qi = some m0 ∧ mapBehind ops cs ki = some m1) ∧
      (∃ v, o.node.ins[1]? = some v ∧ mapBehind ops cs v = some m2) ∧
      m0.axes = m1.axes ∧ m0.axes = m2.axes ∧ m0.kept = m1.kept ∧ m0.kept = m2.kept ∧
      m0.op.node.param = some p0 ∧ m1.op.node.param = some p1 ∧ m2.op.node.param = some p2 ∧
      p0 ≠ p1 ∧ p0 ≠ p2 ∧ p1 ≠ p2 ∧
      Independent.{u, v} (ops.map (·.node)) cs m0.op.node p0 ∧ Independent.{u, v} (ops.map (·.node)) cs m1.op.node p1 ∧
        Independent.{u, v} (ops.map (·.node)) cs m2.op.node p2 ∧
      (∃ x0 x1 x2 n1 n2, m0.op.node.ins[0]? = some x0 ∧ m1.op.node.ins[0]? = some x1 ∧
        m2.op.node.ins[0]? = some x2 ∧ normBehind ops cs x0 = some n ∧ normBehind ops cs x1 = some n1 ∧
        normBehind ops cs x2 = some n2 ∧ n1.op.node.out = n.op.node.out ∧ n2.op.node.out = n.op.node.out) ∧
      sameAxes n.axes m0.axes = true ∧ n.op.node.ins[0]? = some s.input ∧
      ∃ sizes, m0.axes.mapM (n.op.data.sizes[·]?) = some sizes ∧ s.over = sizes.foldl (· + ·) Exp.one := by
  subst ha
  simp only [shared, bind, Option.bind_eq_some_iff] at h
  obtain ⟨w, hw, v, hv, r, hr, sc, hsc, qi, hqi, m0, hm0, ki, hki, m1, hm1, m2, hm2, p0, hp0, p1, hp1, p2, hp2,
    x0, hx0, n0, hn0, x1, hx1, n1, hn1, x2, hx2, n2, hn2, sizes, hsz, hh, hh', hc⟩ := h
  split at hc
  · rename_i hcond
    cases hc
    simp only [Bool.and_eq_true, and_assoc, beq_iff_eq, bne_iff_ne, ne_eq, List.all_eq_true] at hcond
    obtain ⟨hroles, hax1, hax2, hk1, hk2, hqk, hall, h01, h02, h12, hf0, hf1, hf2, hno1, hno2, hsa⟩ := hcond
    exact ⟨hroles, sc, m0, m1, m2, n0, p0, p1, p2, ⟨w, r, hw, hr, hsc, hqk, hall⟩, ⟨qi, ki, hqi, hki, hm0, hm1⟩,
      ⟨v, hv, hm2⟩, hax1, hax2, hk1, hk2, hp0, hp1, hp2, h01, h02, h12, fresh_independent hf0,
      fresh_independent hf1, fresh_independent hf2, ⟨x0, x1, x2, n1, n2, hx0, hx1, hx2, hn0, hn1, hn2, hno1.symm, hno2.symm⟩,
      hsa, hh', sizes, hsz, rfl⟩
  · cases hc

/-- A decided op's value is the Gram and collision of its shared input, at a shape `shared_sound` describes. -/
theorem decide_sound {j : Nat} {d : Decision} (h : (decide ops cs)[j]? = some (some d)) :
    ∃ o s, ops[j]? = some o ∧ shared (analyse (ops.map (·.node)) cs) ops cs o = some s ∧
      d.overlap = gram ops cs s ∧ d.collision = collision ops cs s := by
  simp only [decide, List.getElem?_map] at h
  obtain ⟨o, ho, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨s, hs, he⟩ := Option.map_eq_some_iff.mp h
  cases he
  exact ⟨o, s, ho, hs, rfl, rfl⟩

end TensorEngine.Core.Overlap
