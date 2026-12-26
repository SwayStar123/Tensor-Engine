/- Verifies the core's overlap decision (`Core/Overlap.lean`) structurally: a decided average has P36's shape in the
   bound graph, and a decided contraction the shape its Gram is read at. The weights are rows of a pairwise contraction
   over the same coordinates; its two operands and the values are maps of one norm's output over exactly the
   contracted coordinates; the three maps are distinct draws, each `Dependence.Independent` of what it is applied to
   (across layers too); every op walked is declared (or equals its input at init, `GOp.passes`) and none is a stream's start. The Gram's value is the lookup law's
   max(pi, 1 / |contracted|) read from the trusted collision exponent through a lookup that is nonzero at init, or
   through a sum of such lookups of distinct fresh tables (at the largest collision, the tables named `tied`, whose
   init scales the checker finds equal at x*), or Theta(1) for a dense input of fixed size through maps that are. What is not proved: that P^1/2 is the exponent
   those shapes read (P36's law, `claims.attention_score_scale_moment`; `claims.keymask_hidden_diagonal`). Trusted: the
   declared carries, the collision exponent, the fixed dense inputs and the dims' sizes, and the draws' independence
   (`Proofs/Core/Dependence.lean`).

   An average of softmax rows over m = Theta(1) keys per query (`averages`): the structural shape is proved
   (`averages_sound`, `averageAt_sound`, `bothSides_sound`, `lookupBuilt_sound`): softmax-row weights and three counts the first of size
   one; for both sides also values a map of a fresh draw that neither the weights nor the map's input read, and a
   lookup or sum of lookups behind that input, or a norm of a sum
   of lookups and maps of draws apart from them (`ledBy_sound`, `leads_sound`; their share Theta(1) at x* is
   `Cert.ledTied`'s). Not proved: the Gram law, E_{W_v}|out|^2 = sigma_v^2 p^T G p with G = sum_k s_k B_k + O(n^-1/2)
   (for a led input, the lookups' share of that plus a Gram, the cross terms O(n^-1/2)), and that the declared weights
   and values are the average's. The upper side's bound (sum_j p_j v_j)^2 <= sum_j p_j v_j^2 is
   `Orthogonal.convex_upper`; the Gram bounds p^T G p >= 1/m and >= share/m for p >= 0, sum p = 1 are
   `Orthogonal.convex_gram_lower` and `Orthogonal.led_gram_lower`. -/
import Mathlib.Logic.Relation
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

/-- Following maps from a tensor walks only maps that are nonzero at init. -/
theorem source_sound : ∀ (n : Nat) (a x : String), source ops cs n a = some x →
    ∃ a', Relation.ReflTransGen (fun u v => ∃ m, mapBehind ops cs u = some m ∧ ¬ m.op.node.zero = true ∧
        m.op.node.ins[0]? = some v) a a' ∧ (x = a' ∨ x = through ops cs ops.length a')
  | 0, a, x, h => by
    simp only [source, Option.some.injEq] at h
    exact ⟨a, .refl, .inl h.symm⟩
  | n + 1, a, x, h => by
    unfold source at h
    split at h
    · rename_i m hm
      split at h
      · cases h
      · rename_i hz
        obtain ⟨y, hy, hs⟩ := Option.bind_eq_some_iff.mp h
        obtain ⟨a', hr, he⟩ := source_sound n y x hs
        exact ⟨a', .head ⟨m, hm, hz, hy⟩ hr, he⟩
    · simp only [Option.some.injEq] at h
      exact ⟨a, .refl, .inr h.symm⟩

/-- A lookup accepted at init is a declared lookup op of the graph, nonzero, its ids no op's output, its table a fresh
    draw, its collision the trusted one. -/
theorem lookupAt_sound {a : Analysis} {c : Option Exp} {p : String} (h : lookupAt a ops cs t = some (c, p)) :
    ∃ lk ids, behind ops cs t = some (lk, [Role.lookup]) ∧ lk ∈ ops ∧ (∀ x ∈ cs, x.start ≠ lk.node.out) ∧
      ¬ lk.node.zero = true ∧ lk.node.ins[0]? = some ids ∧ (∀ x ∈ ops, x.node.out ≠ ids) ∧
      lk.node.param = some p ∧ a.fresh lk.node p = true ∧ c = lk.data.collision := by
  unfold lookupAt at h
  split at h
  · rename_i lk heq
    obtain ⟨hm, -, hs⟩ := behind_sound heq
    obtain ⟨ids, hids, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨q, hq, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · cases h
    · rename_i hn
      simp only [Bool.or_eq_true, Bool.not_eq_true', not_or] at hn
      cases h
      refine ⟨lk, ids, heq, hm, hs, by simpa using hn.1.1, hids, ?_, hq, by simpa using hn.2, rfl⟩
      intro x hx hxe
      exact hn.1.2 (List.any_eq_true.mpr ⟨x, hx, by simp [hxe]⟩)
  · cases h

theorem mapM_some {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ls : List β}, xs.mapM f = some ls → ∀ x ∈ xs, ∃ l ∈ ls, f x = some l
  | [], _, _, x, hx => by simp at hx
  | y :: xs, ls, h, x, hx => by
    simp only [List.mapM_cons, bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
    obtain ⟨l, hl, ls', hls, rfl⟩ := h
    rcases List.mem_cons.mp hx with rfl | hx
    · exact ⟨l, List.mem_cons_self .., hl⟩
    · obtain ⟨m, hm, he⟩ := mapM_some hls x hx
      exact ⟨m, List.mem_cons_of_mem _ hm, he⟩

/-- The lookups behind a tensor are one accepted lookup, or the inputs of an op declared a sum on every input, each an
    accepted lookup, over distinct tables. -/
theorem lookupsAt_sound {a : Analysis} {ls : List (Option Exp × String)} (h : lookupsAt a ops cs t = some ls) :
    (∃ l, ls = [l] ∧ lookupAt a ops cs t = some l) ∨
    (∃ o rs, behind ops cs t = some (o, rs) ∧ o ∈ ops ∧ rs ≠ [] ∧ (∀ r ∈ rs, r = Role.sum) ∧
      (∀ x ∈ o.node.ins, ∃ l ∈ ls, lookupAt a ops cs x = some l) ∧ (ls.map (·.2)).Nodup) := by
  unfold lookupsAt at h
  split at h
  · rename_i l hl
    cases h
    exact .inl ⟨l, rfl, hl⟩
  · split at h
    · rename_i o rs hb
      split at h
      · cases h
      · rename_i hc
        have hc : rs.isEmpty = false ∧ (rs.all (· == Role.sum)) = true := by
          revert hc
          cases rs.isEmpty <;> cases rs.all (· == Role.sum) <;> simp
        obtain ⟨ls', hls, hn⟩ := Option.bind_eq_some_iff.mp h
        split at hn
        · rename_i hnd
          cases hn
          exact .inr ⟨o, rs, hb, (behind_sound hb).1, by simpa using hc.1, fun r hr => by simpa using List.all_eq_true.mp hc.2 r hr,
            mapM_some hls, hnd⟩
        · cases hn
    · cases h

/-- The collision of a list of addends is none only for an empty list, else one of them. -/
theorem maxCollision_spec : ∀ {l : List Exp} {m : Option Exp}, maxCollision l = some m →
    (m = none ↔ l = []) ∧ ∀ e, m = some e → e ∈ l
  | [], m, h => by
    simp only [maxCollision, Option.some.injEq] at h
    subst h
    simp
  | c :: cs, m, h => by
    simp only [maxCollision, Option.bind_eq_some_iff] at h
    obtain ⟨m', hm', h⟩ := h
    obtain ⟨hn, ih⟩ := maxCollision_spec hm'
    cases m' with
    | none =>
      simp only [Option.some.injEq] at h
      subst h
      simp [hn.1 rfl]
    | some x =>
      have hx := ih x rfl
      simp only at h
      split at h
      · simp only [Option.some.injEq] at h
        subst h
        exact ⟨by simp, fun e he => by cases he; simp⟩
      · split at h
        · simp only [Option.some.injEq] at h
          subst h
          exact ⟨by simp, fun e he => by cases he; exact List.mem_cons_of_mem _ hx⟩
        · cases h

/-- The Gram's exponent is a lookup's rows (or those of a sum of lookups, at the largest collision) read through
    `lookupGram`, or a dense input of fixed size's, through nonzero maps (`source_sound`). -/
theorem gram_sound {a : Analysis} {s : Shared} {e : Exp} (h : gram a ops cs s = some e) :
    (∃ ls c, lookupsAt a ops cs s.input = some ls ∧ maxCollision (ls.filterMap (·.1)) = some c ∧
        ((s.over.neg.le (c.getD s.over.neg) = true ∧ e = (c.getD s.over.neg).smul (1 / 2)) ∨
          ((c.getD s.over.neg).le s.over.neg = true ∧ e = s.over.neg.smul (1 / 2)))) ∨
    (e = Exp.one ∧ ∃ x, source ops cs ops.length s.input = some x ∧ fixedInput ops x = true) := by
  unfold gram at h
  split at h
  · rename_i ls hls
    obtain ⟨c, hc, hg⟩ := Option.bind_eq_some_iff.mp h
    exact .inl ⟨ls, c, hls, hc, lookupGram_spec hg⟩
  · split at h
    · rename_i x hx
      split at h
      · rename_i hf
        cases h
        exact .inr ⟨rfl, x, hx, hf⟩
      · cases h
    · cases h

/-- The tied tables are none, or the tables of the lookups `lookupsAt` reads. -/
theorem tied_spec {a : Analysis} {s : Shared} {ts : List String} (h : tied a ops cs s = ts) :
    ts = [] ∨ ∃ ls, lookupsAt a ops cs s.input = some ls ∧ ts = ls.map (·.2) := by
  unfold tied at h
  split at h
  · rename_i ls hls
    split at h
    · exact .inl h.symm
    · exact .inr ⟨ls, hls, h.symm⟩
  · exact .inl h.symm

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

/-- A decided op's value is the Gram, collision and tied tables of its shared input, at a shape `shared_sound`
    describes. -/
theorem decide_sound {j : Nat} {d : Decision} (h : (decide ops cs)[j]? = some (some d)) :
    ∃ o s, ops[j]? = some o ∧ shared (analyse (ops.map (·.node)) cs) ops cs o = some s ∧
      d.overlap = gram (analyse (ops.map (·.node)) cs) ops cs s ∧
      d.collision = collision (analyse (ops.map (·.node)) cs) ops cs s ∧
      d.tied = tied (analyse (ops.map (·.node)) cs) ops cs s := by
  simp only [decide, List.getElem?_map] at h
  obtain ⟨o, ho, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨s, hs, he⟩ := Option.map_eq_some_iff.mp h
  cases he
  exact ⟨o, s, ho, hs, rfl, rfl, rfl⟩

/-- A lookup-built input is a lookup or sum of lookups (`lookupsAt_sound`), behind a norm over the map's coordinates
    or not. -/
theorem lookupBuilt_sound {a : Analysis} {m : MapAt} {h : String} (hb : lookupBuilt a ops cs m h = true) :
    (∃ ls, lookupsAt a ops cs h = some ls) ∨
    ∃ n x ls, normBehind ops cs h = some n ∧ sameAxes n.axes m.axes = true ∧ n.op.node.ins[0]? = some x ∧
      lookupsAt a ops cs x = some ls := by
  unfold lookupBuilt at hb
  split at hb
  · rename_i n hn
    simp only [Bool.and_eq_true, Option.isSome_iff_exists] at hb
    obtain ⟨hs, ls, hls⟩ := hb
    obtain ⟨x, hx, hl⟩ := Option.bind_eq_some_iff.mp hls
    exact .inr ⟨n, x, ls, hn, hs, hx, hl⟩
  · exact .inl (Option.isSome_iff_exists.mp hb)

/-- A leaf of `summands` is `t` itself or a leaf of an input of the sum (`Role.sum` on every input) behind `t`. -/
theorem summands_spec {n : Nat} {y : String} (hy : y ∈ summands ops cs (n + 1) t) :
    y = t ∨ ∃ o rs, behind ops cs t = some (o, rs) ∧ rs ≠ [] ∧ (∀ r ∈ rs, r = Role.sum) ∧
      ∃ z ∈ o.node.ins, y ∈ summands ops cs n z := by
  simp only [summands] at hy
  split at hy
  · rename_i o rs hb
    split at hy
    · rename_i hc
      simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true, beq_iff_eq] at hc
      exact .inr ⟨o, rs, hb, hc.1, hc.2, List.mem_flatMap.mp hy⟩
    · exact .inl (List.mem_singleton.mp hy)
  · exact .inl (List.mem_singleton.mp hy)

/-- A lookup-led input is a norm over the map's coordinates of a sum (`summands`) whose leaves are accepted lookups
    (at least one, of distinct tables; the lookups' outputs returned) or maps of draws `Independent` of their input,
    none a table or the norm's gain: the lookups are apart from those draws, so the cross terms vanish. -/
theorem ledBy_sound {a : Analysis} {m : MapAt} {h x : String} {outs : List String}
    (ha : a = analyse (ops.map (·.node)) cs) (hl : ledBy a ops cs m h = some (x, outs)) :
    ∃ n, normBehind ops cs h = some n ∧ sameAxes n.axes m.axes = true ∧ n.op.node.ins[0]? = some x ∧
      let looks := lookupsOf a ops cs (summands ops cs ops.length x)
      outs = looks.map (·.2) ∧ looks.map (·.1) ≠ [] ∧ (looks.map (·.1)).Nodup ∧
      ∀ t ∈ summands ops cs ops.length x, (∃ l, lookupAt a ops cs t = some l) ∨
        ∃ mt q, mapBehind ops cs t = some mt ∧ mt.op.node.param = some q ∧ q ∉ looks.map (·.1) ∧
          n.op.node.param ≠ some q ∧ Independent.{u, v} (ops.map (·.node)) cs mt.op.node q := by
  subst ha
  simp only [ledBy, bind, Option.bind_eq_some_iff] at hl
  obtain ⟨n, hn, x', hx, hc⟩ := hl
  split at hc
  · rename_i hcond
    cases hc
    simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, decide_eq_true_eq,
      List.all_eq_true, Bool.or_eq_true, Option.isSome_iff_exists] at hcond
    obtain ⟨⟨⟨hs, hne⟩, hnd⟩, hall⟩ := hcond
    refine ⟨n, hn, hs, hx, rfl, hne, hnd, fun t ht => ?_⟩
    rcases hall t ht with hlk | hm
    · exact .inl hlk
    · cases hmt : mapBehind ops cs t with
      | none => simp [hmt] at hm
      | some mt =>
        cases hq : mt.op.node.param with
        | none => simp [hmt, hq] at hm
        | some q =>
          simp only [hmt, hq, Option.any_some, Bool.and_eq_true, Bool.not_eq_true', bne_iff_ne, ne_eq] at hm
          obtain ⟨⟨hnt, hng⟩, hf⟩ := hm
          exact .inr ⟨mt, q, rfl, hq, fun hq' => by simp [hq'] at hnt, hng, fresh_independent hf⟩
  · cases hc

/-- The lower side's evidence: values a map of a draw that neither the weights nor the map's input read, that input
    lookup-built or lookup-led. -/
theorem bothSides_sound {a : Analysis} {w : String} (ha : a = analyse (ops.map (·.node)) cs)
    (h : bothSides a ops cs o w = true) :
    ∃ (v : String) (m : MapAt) (p h0 : String), o.node.ins[1]? = some v ∧ mapBehind ops cs v = some m ∧
      m.op.node.param = some p ∧ m.op.node.ins[0]? = some h0 ∧
      Independent.{u, v} (ops.map (·.node)) cs m.op.node p ∧
      Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [w] } p ∧
      (lookupBuilt a ops cs m h0 || (ledBy a ops cs m h0).isSome) = true := by
  subst ha
  simp only [bothSides, bind, Option.getD_eq_iff, Option.bind_eq_some_iff] at h
  rcases h with ⟨v, hv, m, hm, p, hp, h0, hh, u, hg, hc⟩ | ⟨hn, hf⟩
  · simp only [guard] at hg
    split at hg
    · rename_i hcond
      simp only [Bool.and_eq_true] at hcond
      simp only [pure, Option.some.injEq] at hc
      exact ⟨v, m, p, h0, hv, hm, hp, hh, fresh_independent hcond.1, fresh_independent hcond.2, hc⟩
    · cases hg
  · cases hf

/-- An average's values' scale is decided at a softmax-row average over a width-free keys-per-query count (from above,
    the convex bound, whatever its values); `true` (both sides) where `bothSides_sound`'s evidence holds. -/
theorem averageAt_sound {a : Analysis} {e : Bool} (ha : a = analyse (ops.map (·.node)) cs)
    (h : averageAt a ops cs o = some e) :
    o.data.roles = [some Role.weights, some Role.values] ∧ o.data.sizes.length = 3 ∧ o.data.sizes[0]? = some Exp.one ∧
    ∃ (w r : String), o.node.ins[0]? = some w ∧ rowsBehind ops cs w = some r ∧ (o.node.ins[1]?).isSome ∧
      (e = true →
        ∃ (v : String) (m : MapAt) (p h0 : String), o.node.ins[1]? = some v ∧ mapBehind ops cs v = some m ∧
          m.op.node.param = some p ∧ m.op.node.ins[0]? = some h0 ∧
          Independent.{u, v} (ops.map (·.node)) cs m.op.node p ∧
          Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [w] } p ∧
          (lookupBuilt a ops cs m h0 || (ledBy a ops cs m h0).isSome) = true) := by
  simp only [averageAt, bind, Option.bind_eq_some_iff] at h
  obtain ⟨w, hw, v, hv, r, hr, hc⟩ := h
  split at hc
  · rename_i hcond
    cases hc
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    obtain ⟨⟨hroles, hlen⟩, hsz⟩ := hcond
    exact ⟨hroles, hlen, hsz, w, r, hw, hr, by simp [hv], fun he => bothSides_sound ha he⟩
  · cases hc

/-- A decided op is an average `averageAt_sound` describes. -/
theorem averages_sound {j : Nat} {e : Bool} (h : (averages ops cs)[j]? = some (some e)) :
    ∃ o, ops[j]? = some o ∧ averageAt (analyse (ops.map (·.node)) cs) ops cs o = some e := by
  simp only [averages, List.getElem?_map] at h
  obtain ⟨o, ho, h⟩ := Option.map_eq_some_iff.mp h
  exact ⟨o, ho, h⟩

/-- A lead is that of an average decided from both sides, through `ledBy` and not `lookupBuilt`. -/
theorem leads_sound {j : Nat} {x : String} {outs : List String}
    (h : (leads ops cs)[j]? = some (some (x, outs))) :
    ∃ o v m h0, ops[j]? = some o ∧ averageAt (analyse (ops.map (·.node)) cs) ops cs o = some true ∧
      o.node.ins[1]? = some v ∧ mapBehind ops cs v = some m ∧ m.op.node.ins[0]? = some h0 ∧
      lookupBuilt (analyse (ops.map (·.node)) cs) ops cs m h0 = false ∧
      ledBy (analyse (ops.map (·.node)) cs) ops cs m h0 = some (x, outs) := by
  simp only [leads, List.getElem?_map] at h
  obtain ⟨o, ho, h⟩ := Option.map_eq_some_iff.mp h
  simp only [bind, Option.bind_eq_some_iff, guard] at h
  obtain ⟨u, hg, v, hv, m, hm, h0, hh, hc⟩ := h
  split at hg
  · rename_i heq
    split at hc
    · cases hc
    · rename_i hb
      exact ⟨o, v, m, h0, ho, by simpa using heq, hv, hm, hh, by simpa using hb, hc⟩
  · cases hg

/-- A contraction's operand is the first of a declared pairwise contraction, over the coordinates it sizes, none of which
    a map behind it keeps. -/
theorem pairShared_sound {s : Shared} (h : pairShared ops cs o = some s) :
    ∃ qa ka h0 sizes, o.declared = some [Role.queries qa, Role.keys ka] ∧ o.node.ins[0]? = some h0 ∧
      s.input = h0 ∧ (∀ m, mapBehind ops cs h0 = some m → ∀ i ∈ qa, m.kept[i]? = some none) ∧
      qa.mapM (o.data.sizes[·]?) = some sizes ∧ s.over = sizes.foldl (· + ·) Exp.one := by
  unfold pairShared at h
  split at h
  · rename_i qa ka h0 hd he
    obtain ⟨sizes, hsz, hc⟩ := Option.bind_eq_some_iff.mp h
    split at hc
    · rename_i hf
      cases hc
      refine ⟨qa, ka, h0, sizes, hd, he, rfl, ?_, hsz, rfl⟩
      intro m hm i hi
      unfold freshCoords at hf
      rw [hm] at hf
      simpa using List.all_eq_true.mp hf i hi
    · cases hc
  · cases h

/-- A decided contraction's value is the Gram of the first operand `pairShared_sound` describes. -/
theorem grams_sound {j : Nat} {e : Exp} (h : (grams ops cs)[j]? = some (some e)) :
    ∃ o s, ops[j]? = some o ∧ pairShared ops cs o = some s ∧
      gram (analyse (ops.map (·.node)) cs) ops cs s = some e := by
  simp only [grams, List.getElem?_map] at h
  obtain ⟨o, ho, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨s, hs, hg⟩ := Option.bind_eq_some_iff.mp h
  exact ⟨o, s, ho, hs, hg⟩

end TensorEngine.Core.Overlap
