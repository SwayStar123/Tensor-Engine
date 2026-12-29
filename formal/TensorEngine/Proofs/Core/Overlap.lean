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

   A softmax average (`averages_sound`, `averageAt_sound`, `bothSides_sound`) with fixed key count m:
   for the lower side the values are a map of a fresh draw that neither the weights nor its input read.
   That input is lookup-built (`lookupBuilt_sound`), lookup-led (`ledBy_sound`) or a normed prefix of an
   additive stream with fresh local writes (`streamLead_sound`, `carried_sound`). The share test is
   `Cert.ledTied` / `ledFault`. Growing counts need fixed ids (`fixedSupport_sound`, `id_gram_lower`,
   `id_average_upper`). Not proved: the Gram law, E_{W_v}|out|^2 = sigma_v^2 p^T G p with G = sum_k s_k B_k + O(n^-1/2)
   (for a led input, the lookups' share of that plus a Gram, the cross terms O(n^-1/2)), and that the declared weights
   and values are the average's. The upper side's bound (sum_j p_j v_j)^2 <= sum_j p_j v_j^2 is
   `Orthogonal.convex_upper`; the Gram bounds p^T G p >= 1/m and >= share/m for p >= 0, sum p = 1 are
   `Orthogonal.convex_gram_lower` and `Orthogonal.led_gram_lower`. For a stream `prefix_energy_le`,
   `stream_cross_bound` and `stream_gram_lower` give the prefix, cross and Gram bounds, not the
   instantiation of the moment and normalisation hypotheses on the executed graph. -/
import Mathlib.Data.List.Induction
import Mathlib.Logic.Relation
import TensorEngine.Core.Overlap
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.Fold
import TensorEngine.Proofs.Core.Orthogonal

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

/-- The state port and the scaled write port of the accepted Fold, at matching labels. -/
theorem additive_sound {t : Term.Valued} {i : Nat} {j : Option Nat} (h : additive t = some (i,j)) :
    ∃ ls step state, t.nd t.term.root = .fold ls step state ∧ t.nd state = .input i ls ∧
      match j with
      | none => step = state
      | some b => i ≠ b ∧ ∃ w ws v f, t.nd step = .co ls "add" [state,w] ∧
          t.nd w = .co ws "mul" [v,f] ∧ t.nd v = .input b ls ∧ Fold.factor ⟨t,#[]⟩ f = true := by
  simp only [additive, Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at h
  repeat' first | contradiction | split at h | dsimp only at h
  · cases h
    simp_all
    exact ⟨_, _, ⟨rfl, rfl⟩, by assumption⟩
  · cases h
    simp_all
    rename_i hm hr hn _
    refine ⟨_, _, _, ⟨rfl, rfl, rfl⟩, hn, ?_⟩
    have split := Fold.read_sound i hr
    simp only [Fold.Write.mode, Fold.Write.subjects, Fold.Write.coefficients, Fold.Write.deferred,
      Fold.Write.scaled] at split
    generalize hmode : "add" = mode at split
    cases split with
    | additive hstep hmul hls hf hp =>
      rename_i w ws v f
      simp only [Term.Valued.labelsOf, hn, Term.Node.labels] at hstep hls
      refine ⟨_, hstep, _, _, _, hmul, ?_, hf⟩
      cases hp with
      | input hi =>
        simp only [hi] at hls
        exact hls ▸ hi
      | move he _ _ =>
        change t.nd v = _ at he
        by_cases hv : v < t.term.nodes.size
        · specialize hm v hv
          simp [Term.Valued.nd, Term.node, hv] at he
          simp [he] at hm
        · simp [Term.Valued.nd, Term.node, hv] at he
    | replacement => contradiction
    | history => contradiction

theorem index_sound {α : Type} {pairs : List (String × α)} {s : String} {x : α}
    (h : index pairs s = some x) : (s,x) ∈ pairs := by
  let size := pairs.length + 1
  let bucket := fun k : String => (hash k).toNat % size
  let put := fun (bs : Array (List (String × α))) (p : String × α) => bs.modify (bucket p.1) (p :: ·)
  have incl (ps : List (String × α)) (i : Nat) :
      ∀ p ∈ (ps.foldl put (Array.replicate size [])).getD i [], p ∈ ps := by
    induction ps using List.reverseRecOn with
    | nil => by_cases hi : i < size <;> simp [hi]
    | append_singleton ps z ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      change ∀ p ∈ ((ps.foldl put (Array.replicate size [])).modify (bucket z.1) (z :: ·)).getD i [], _
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify] at *
      split
      · generalize (ps.foldl put (Array.replicate size []))[i]? = entry at *
        cases entry <;> simp at * <;> grind
      · exact fun p hp => List.mem_append_left _ (ih _ hp)
  obtain ⟨l, r, he, _⟩ := List.lookup_eq_some_iff.mp h
  apply incl pairs (bucket s)
  change (pairs.foldl put (Array.replicate size [])).getD (bucket s) [] = _ at he
  rw [he]
  simp

def Produces (ops : List Op) (fetch : String → Option Op) : Prop :=
  ∀ t o, fetch t = some o → o ∈ ops ∧ o.node.out = t

/-- One step backwards through the block: the write is a map whose own draw leaves
    the seed, prior stream and its own input unchanged before this layer's carry. -/
def Writes (ops : List Op) (cs : List Carry) (c : Carry) (seed t prev : String) : Prop :=
  ∃ o i j y w q, o ∈ ops ∧ o.node.out = t ∧ o.node.stream = some c.start ∧ t ∈ c.block ∧
    o.data.fold = some (i, some j) ∧ o.node.ins[i]? = some prev ∧ o.node.ins[j]? = some y ∧
    mapBehind ops cs y = some w ∧ w.op.node.param = some q ∧ q ∈ c.own ∧ (∀ k ∈ w.kept, k = none) ∧
    Independent.{u, v} (ops.map (·.node)) cs w.op.node q ∧
    Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [seed, prev] } q

theorem previous_sound {c : Carry} {fetch : String → Option Op} {seed prev : String}
    (hf : Produces ops fetch) (h : previous (analyse (ops.map (·.node)) cs) ops cs fetch c seed t = some prev) :
    Writes.{u, v} ops cs c seed t prev := by
  simp only [previous, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨o, ho, _, hg, ij, hij, he⟩ := h
  split at hg <;> try contradiction
  rename_i hstream
  split at he <;> try contradiction
  simp only [Option.bind_eq_some_iff, Option.some.injEq] at he
  obtain ⟨prev', hprev, y, hy, w, hw, q, hq, _, hg, rfl⟩ := he
  split at hg <;> try contradiction
  rename_i hc
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.contains_iff_mem,
    and_assoc] at hc hstream
  obtain ⟨hin, hout⟩ := hf _ _ ho
  exact ⟨_, _, _, _, _, _, hin, hout, hstream.1, hstream.2, hij, hprev, hy, hw, hq,
    hc.1, by simpa using hc.2.1, fresh_independent hc.2.2.1, fresh_independent hc.2.2.2⟩

/-- A read anywhere on the path is covered on both sides: from the read to the seed,
    and from the feedback output to the read. -/
theorem states_sound {c : Carry} {fetch : String → Option Op} {seed : String} {fuel : Nat} {path : List String}
    (hf : Produces ops fetch) (h : states (analyse (ops.map (·.node)) cs) ops cs fetch c seed fuel t = some path) :
    Relation.ReflTransGen (Writes.{u, v} ops cs c seed) t c.start ∧
    ∀ x ∈ path, Relation.ReflTransGen (Writes.{u, v} ops cs c seed) t x ∧
      Relation.ReflTransGen (Writes.{u, v} ops cs c seed) x c.start := by
  induction fuel generalizing t path with
  | zero => contradiction
  | succ fuel ih =>
    rw [states] at h
    split at h
    · cases h
      rename_i he
      rw [eq_of_beq he]
      exact ⟨.refl, fun _ hx => List.mem_singleton.mp hx ▸ ⟨.refl, .refl⟩⟩
    · simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at h
      obtain ⟨prev, hp, tail, ht, rfl⟩ := h
      have hw := previous_sound.{u, v} hf hp
      obtain ⟨hall, ih⟩ := ih ht
      refine ⟨.head hw hall, fun x hx => ?_⟩
      rcases List.mem_cons.mp hx with rfl | hx
      · exact ⟨.refl, .head hw hall⟩
      · exact ⟨.head hw (ih x hx).1, (ih x hx).2⟩

/-- A cache hit identifies an actual lookup seed and both parts of the feedback path. -/
theorem carried_sound {a : Analysis} {t x : String} {outs : List String}
    (ha : a = analyse (ops.map (·.node)) cs) (hl : carried a ops cs t = some (x, outs)) :
    ∃ c start i seed ls,
      c ∈ cs ∧ c.output = x ∧ start ∈ ops ∧ start.node.out = c.start ∧
      start.data.fold = some (i, none) ∧ start.node.ins[i]? = some seed ∧ lookupsAt a ops cs seed = some ls ∧
      outs ≠ [] ∧ outs = (lookupsOf a ops cs (summands ops cs ops.length seed)).map (·.2) ∧
      Relation.ReflTransGen (Writes.{u, v} ops cs c seed) x t ∧
      Relation.ReflTransGen (Writes.{u, v} ops cs c seed) t c.start := by
  subst a
  let fetch := index (ops.map fun o => (o.node.out, o))
  have hf : Produces ops fetch := by
    intro t o ho
    obtain ⟨o', hmem, he⟩ := List.mem_map.mp (index_sound ho)
    obtain ⟨hout, rfl⟩ := Prod.mk.inj he
    exact ⟨hmem, hout⟩
  unfold carried at hl
  obtain ⟨c, hc, h⟩ := List.mem_flatMap.mp (index_sound hl)
  split at h
  · contradiction
  rename_i path los hp
  obtain ⟨y, hy, he⟩ := List.mem_map.mp h
  obtain ⟨rfl, rfl, rfl⟩ := (show y = t ∧ c.output = x ∧ los = outs by simpa using he)
  simp only [carryLead, bind, Option.bind_eq_some_iff, guard, pure] at hp
  obtain ⟨start, hst, _, hij, hp⟩ := hp
  split at hp <;> try contradiction
  simp only [Option.bind_eq_some_iff, Option.some.injEq, Prod.mk.injEq] at hp
  obtain ⟨seed, hs, ls, hlk, _, hg, _, hpath, rfl, rfl⟩ := hp
  split at hg <;> try contradiction
  rename_i hne
  exact ⟨_, _, _, _, _, hc, rfl, (hf _ _ hst).1, (hf _ _ hst).2, hij, hs, hlk,
    by simpa using hne, rfl, (states_sound.{u, v} hf hpath).2 _ hy⟩

/-- A stream lead reads an indexed state through a norm over the contracted axes. -/
theorem streamLead_sound {cache : String → Option Lead} {m : MapAt} {h : String} {l : Lead}
    (hl : streamLead ops cs cache m h = some l) :
    ∃ n r, normBehind ops cs h = some n ∧ n.op.node.draw = false ∧ n.axes ≠ [] ∧
      sameAxes n.axes m.axes = true ∧ n.op.node.ins[0]? = some r ∧ cache (through ops cs ops.length r) = some l := by
  simp only [streamLead, bind, Option.bind_eq_some_iff, guard] at hl
  obtain ⟨n, hn, _, hg, r, hr, h⟩ := hl
  split at hg <;> try contradiction
  rename_i hax
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff] at hax
  exact ⟨_, _, hn, hax.1.1, hax.1.2, hax.2, hr, h⟩

/-- A growing count uses a single lookup of fixed input size, possibly through a norm. -/
theorem fixedSupport_sound {a : Analysis} {m : MapAt} {h : String} (hf : fixedSupport a ops cs m h = true) :
    ∃ x l o, (x = h ∨ ∃ n, normBehind ops cs h = some n ∧ sameAxes n.axes m.axes = true ∧
        n.op.node.ins[0]? = some x) ∧ lookupAt a ops cs x = some l ∧
      behind ops cs x = some (o, [Role.lookup]) ∧ o.data.fixedIds = true := by
  have hh : ∃ x, (x = h ∨ ∃ n, normBehind ops cs h = some n ∧ sameAxes n.axes m.axes = true ∧
      n.op.node.ins[0]? = some x) ∧ ((lookupAt a ops cs x).isSome &&
      (behind ops cs x).any (·.1.data.fixedIds)) = true := by
    unfold fixedSupport at hf
    split at hf
    · exact ⟨h, .inl rfl, hf⟩
    · rename_i n hn
      obtain ⟨ha, hm⟩ := Bool.and_eq_true_iff.mp hf
      obtain ⟨x, hx, ht⟩ := (Option.any_eq_true _ _).mp hm
      exact ⟨x, .inr ⟨n, hn, ha, hx⟩, ht⟩
  obtain ⟨x, hx, h⟩ := hh
  obtain ⟨hl, ho⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨⟨c,p⟩, hl⟩ := Option.isSome_iff_exists.mp hl
  obtain ⟨o, _, hb, _⟩ := lookupAt_sound hl
  exact ⟨_, _, _, hx, hl, hb, by simpa [hb] using ho⟩

/-- The lower side's evidence, including the scale check it actually requests. -/
theorem bothSides_sound {a : Analysis} {w : String} {l : Option Lead} (ha : a = analyse (ops.map (·.node)) cs)
    (h : bothSides a ops cs (carried a ops cs) o w = some l) :
    ∃ (v : String) (m : MapAt) (p h0 : String), o.node.ins[1]? = some v ∧ mapBehind ops cs v = some m ∧
      m.op.node.param = some p ∧ m.op.node.ins[0]? = some h0 ∧
      Independent.{u, v} (ops.map (·.node)) cs m.op.node p ∧
      Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [w] } p ∧
      if o.data.sizes[0]? ≠ some Exp.one then l = none ∧ fixedSupport a ops cs m h0 = true
      else match l with
        | none => lookupBuilt a ops cs m h0 = true
        | some z => ledBy a ops cs m h0 = some z ∨ streamLead ops cs (carried a ops cs) m h0 = some z := by
  subst a
  simp only [bothSides, bind, Option.bind_eq_some_iff, guard, pure, bne_iff_ne] at h
  obtain ⟨v, hv, m, hm, p, hp, h0, hh, _, hg, hc⟩ := h
  split at hg <;> try contradiction
  rename_i hcond
  obtain ⟨hf, hw⟩ := Bool.and_eq_true_iff.mp hcond
  refine ⟨v, m, p, h0, hv, hm, hp, hh, fresh_independent hf, fresh_independent hw, ?_⟩
  split at hc
  · rename_i hne
    simp only [hne, ne_eq, not_false_eq_true, ite_true]
    obtain ⟨_, hg, heq⟩ := Option.bind_eq_some_iff.mp hc
    cases heq
    split at hg <;> simp_all
  · rename_i he
    simp only [he, ite_false]
    split at hc
    · cases hc
      assumption
    · simp only [Option.bind_eq_some_iff, Option.some.injEq] at hc
      obtain ⟨z, hz, rfl⟩ := hc
      cases hd : ledBy (analyse (ops.map (·.node)) cs) ops cs m h0 <;> simp [hd] at hz ⊢
      · exact hz
      · exact .inl hz

/-- A growing count needs the fixed-support witness of `bothSides_sound`; only a
    fixed count can receive the convex upper bound without lower evidence. -/
theorem averageAt_sound {a : Analysis} {e : Bool} {l : Option Lead}
    (h : averageAt a ops cs (carried a ops cs) o = some (e,l)) :
    o.data.roles = [some Role.weights, some Role.values] ∧ o.data.sizes.length = 3 ∧
    ∃ (w r : String), o.node.ins[0]? = some w ∧ rowsBehind ops cs w = some r ∧ (o.node.ins[1]?).isSome ∧
      ((e = true ∧ bothSides a ops cs (carried a ops cs) o w = some l) ∨
       (e = false ∧ o.data.sizes[0]? = some Exp.one ∧ l = none)) := by
  simp only [averageAt, bind, Option.bind_eq_some_iff, guard] at h
  obtain ⟨w, hw, v, hv, r, hr, _, hg, hc⟩ := h
  split at hg <;> try contradiction
  rename_i hcond
  simp only [Bool.and_eq_true, beq_iff_eq] at hcond
  refine ⟨hcond.1, hcond.2, w, r, hw, hr, by simp [hv], ?_⟩
  cases hb : bothSides a ops cs (carried a ops cs) o w <;> simp [hb] at hc ⊢ <;> grind

/-- A decided op has the scale evidence described by `averageAt_sound`. -/
theorem averages_sound {j : Nat} {e : Bool} (h : (averages ops cs).1[j]? = some (some e)) :
    let a := analyse (ops.map (·.node)) cs
    ∃ o l, ops[j]? = some o ∧ averageAt a ops cs (carried a ops cs) o = some (e,l) := by
  simp only [averages, List.getElem?_map, Option.map_eq_some_iff] at h
  obtain ⟨_, ⟨o, ho, rfl⟩, ⟨e, l⟩, he, rfl⟩ := h
  exact ⟨o, l, ho, he⟩

/-- The scale gate sees precisely the lead computed with the lower decision. -/
theorem leads_sound {j : Nat} {e : Bool} {l : Option Lead} {a : Analysis}
    (ha : a = analyse (ops.map (·.node)) cs) (ho : ops[j]? = some o)
    (h : averageAt a ops cs (carried a ops cs) o = some (e,l)) :
    (averages ops cs).1[j]? = some (some e) ∧ (averages ops cs).2[j]? = some l := by
  subst a
  simp [averages, ho, h]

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

/-! ### The Gram of an additive carry -/

open Finset MeasureTheory

/-- Aggregate a convex row by id. Its lookup Gram quadratic form is bounded below
    using the size of the id space, independent of how often the ids repeat. -/
theorem id_gram_lower {m k : ℕ} (p : Fin m → ℝ) (idx : Fin m → Fin k) (hs : ∑ i, p i = 1) :
    1 / (k : ℝ) ≤ ∑ i, ∑ j, if idx i = idx j then p i * p j else 0 := by
  let mass := fun r => ∑ i, if idx i = r then p i else 0
  have hm : ∑ r, mass r = 1 := by
    unfold mass
    rw [sum_comm]
    simpa using hs
  have h : (1 : ℝ) ≤ k * ∑ r, mass r ^ 2 := by
    simpa [hm] using sq_sum_le_card_mul_sum_sq (s := univ) (f := mass)
  have he : ∑ r, mass r ^ 2 = ∑ i, ∑ j, if idx i = idx j then p i * p j else 0 := by
    simp only [mass, sq, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun j _ => by simp [ite_mul, eq_comm (a := idx j)]
  rw [← he]
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp at hm
  · rw [div_le_iff₀ (by exact_mod_cast hk : (0 : ℝ) < k), mul_comm]
    exact h

/-- A fixed id space also suffices from above: each id receives at most unit mass. -/
theorem id_average_upper {m k : ℕ} (p : Fin m → ℝ) (idx : Fin m → Fin k) (v : Fin k → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) :
    (∑ i, p i * v (idx i)) ^ 2 ≤ ∑ r, v r ^ 2 := by
  refine (Orthogonal.convex_upper p (v ∘ idx) hp hs).trans ?_
  calc ∑ i, p i * v (idx i) ^ 2 ≤ ∑ i, p i * ∑ r, v r ^ 2 :=
        sum_le_sum fun i _ => mul_le_mul_of_nonneg_left
          (single_le_sum (f := fun r => v r ^ 2) (fun _ _ => sq_nonneg _) (mem_univ _)) (hp i)
    _ = _ := by rw [← sum_mul, hs, one_mul]

/-- Prefix energy cannot exceed the full depth sum when the fresh writes (include the seed as
    one term) are pairwise orthogonal in second moment. -/
theorem prefix_energy_le {Ω τ : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {S T : Finset τ} {w : τ → Ω → ℝ} (h : S ⊆ T) (hL : ∀ t ∈ T, MemLp (w t) 2 μ)
    (hc : ∀ t ∈ T, ∀ u ∈ T, u ≠ t → ∫ ω, w t ω * w u ω ∂μ = 0) :
    ∫ ω, (∑ t ∈ S, w t ω) ^ 2 ∂μ ≤ ∫ ω, (∑ t ∈ T, w t ω) ^ 2 ∂μ := by
  rw [Orthogonal.sum_second_moment_of_cross (fun t ht => hL t (h ht))
      (fun t ht u hu => hc t (h ht) u (h hu)), Orthogonal.sum_second_moment_of_cross hL hc]
  exact sum_le_sum_of_subset_of_nonneg h fun _ _ _ => integral_nonneg fun _ => sq_nonneg _

/-- One normalised lookup row against a prefix of fresh writes at any other position.
    Output-row swaps preserve the seed; distinct projected terms are orthogonal (flip
    the later write, or just its output row). Only the *unweighted* depth energy C is
    needed: no fourth-moment bound uniform in depth. -/
theorem stream_cross_bound {Ω τ : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {d : ℕ}
    (T : Finset τ) (l : Fin d → Ω → ℝ) (w : τ → Fin d → Ω → ℝ) (C : ℝ)
    (r : Fin d) (hl : ∀ ω, ∑ k, l k ω ^ 2 = (d : ℝ))
    (hL : ∀ t ∈ T, ∀ k j, MemLp (fun ω => l k ω * w t j ω) 2 μ)
    (hc : ∀ z ∈ T ×ˢ (univ : Finset (Fin d)), ∀ y ∈ T ×ˢ (univ : Finset (Fin d)), y ≠ z →
      ∫ ω, (l z.2 ω * w z.1 z.2 ω) * (l y.2 ω * w y.1 y.2 ω) ∂μ = 0)
    (hs : ∀ t ∈ T, ∀ k, ∃ σ : Ω ≃ᵐ Ω, MeasurePreserving σ μ μ ∧
      (∀ ω, l k (σ ω) = l k ω) ∧ ∀ ω, w t k (σ ω) = w t r ω)
    (he : (∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) ≤ C) :
    (∫ ω, ((∑ k, l k ω * ∑ t ∈ T, w t k ω) / d) ^ 2 ∂μ) ≤ C / d := by
  let A := fun z : τ × Fin d => fun ω => l z.2 ω * w z.1 z.2 ω
  have hh := Orthogonal.sum_second_moment_of_cross (A := A)
    (fun z hz => hL z.1 (mem_product.mp hz).1 z.2 z.2) hc
  simp only [sum_product, A] at hh
  simp_rw [mul_sum, sum_comm (s := univ) (t := T), div_pow]
  rw [integral_div, hh]
  have hdiag : ∀ t ∈ T, (∑ k, ∫ ω, (l k ω * w t k ω) ^ 2 ∂μ) =
      d * ∫ ω, w t r ω ^ 2 ∂μ := by
    intro t ht
    calc ∑ k, ∫ ω, (l k ω * w t k ω) ^ 2 ∂μ = ∑ k, ∫ ω, (l k ω * w t r ω) ^ 2 ∂μ := by
          refine sum_congr rfl fun k _ => ?_
          obtain ⟨σ, hσ, ha, hb⟩ := hs t ht k
          rw [← hσ.integral_comp' (f := σ) (fun ω => (l k ω * w t k ω) ^ 2)]
          simp only [ha, hb]
      _ = _ := by
          have hint : ∀ k, Integrable (fun ω => (l k ω * w t r ω) ^ 2) μ := fun k => by
            simp only [sq]
            exact (hL t ht k r).integrable_mul (hL t ht k r)
          rw [← integral_finsetSum _ (fun k _ => hint k), ← integral_const_mul]
          simp_rw [mul_pow, ← sum_mul, hl]
  rw [sum_congr rfl hdiag, ← mul_sum]
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos r
  calc (d * ∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) / (d : ℝ) ^ 2 =
        (∑ t ∈ T, ∫ ω, w t r ω ^ 2 ∂μ) / d := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_right he hd.le

private theorem gram_expand {m d : ℕ} (p : Fin m → ℝ) (a b : Fin m → Fin d → ℝ) :
    ∑ k, (∑ i, p i * a i k) * (∑ j, p j * b j k) =
      ∑ i, ∑ j, p i * p j * ∑ k, a i k * b j k := by
  simp_rw [sum_mul_sum, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun k _ => by ring

/-- Any prefix of writes, even for data-dependent weights. `L` is the lookup component,
    `a` the row normalisations. Charge finite-width errors entrywise, before taking the convex
    combination. At zero error the lower bound is the lookup share divided by the key count. -/
theorem stream_gram_lower {m d : ℕ} {τ : Type*} (T : Finset τ) (p a : Fin m → ℝ)
    (L : Fin m → Fin d → ℝ) (W : τ → Fin m → Fin d → ℝ) (v b ε δ : ℝ)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (ha : ∀ i, b ≤ a i) (hb : 0 ≤ b) (hv : 0 ≤ v)
    (hl : ∀ i j, (if i = j then v else 0) ≤ (∑ k, L i k * L j k) + ε)
    (hc : ∀ i j, -δ ≤ ∑ k, L i k * ∑ t ∈ T, W t j k) :
    b ^ 2 * v / m ≤ (∑ k, (∑ i, p i * a i * (L i k + ∑ t ∈ T, W t i k)) ^ 2) +
      (ε + 2 * δ) * (∑ i, p i * a i) ^ 2 := by
  let q := fun i => p i * a i
  let R := fun i k => ∑ t ∈ T, W t i k
  have hq : ∀ i, 0 ≤ q i := fun i => mul_nonneg (hp i) (hb.trans (ha i))
  have hd : (1 : ℝ) ≤ m * ∑ i, p i ^ 2 := by
    simpa [hs] using sq_sum_le_card_mul_sum_sq (s := univ) (f := p)
  have hdiag : b ^ 2 * v / m ≤ ∑ i, q i * q i * v := by
    rcases Nat.eq_zero_or_pos m with rfl | hm
    · simp at hs
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    calc b ^ 2 * v / m ≤ ∑ i, (p i * b) ^ 2 * v := by
          simp_rw [mul_pow, ← sum_mul]
          rw [div_le_iff₀ hm']
          nlinarith [mul_le_mul_of_nonneg_right hd (mul_nonneg (sq_nonneg b) hv)]
      _ ≤ _ := sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (by
        rw [sq]
        exact mul_self_le_mul_self (mul_nonneg (hp i) hb)
          (mul_le_mul_of_nonneg_left (ha i) (hp i))) hv
  have hentry : (∑ i, q i * q i * v) ≤
      (∑ k, (∑ i, q i * L i k) * (∑ j, q j * L j k)) +
      2 * (∑ k, (∑ i, q i * L i k) * (∑ j, q j * R j k)) + (ε + 2 * δ) * (∑ i, q i) ^ 2 := by
    rw [gram_expand, gram_expand, sq, sum_mul_sum]
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    refine sum_le_sum fun i _ => ?_
    rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
    conv_lhs => rw [show q i * q i * v = ∑ j, q i * q j * (if i = j then v else 0) by simp]
    refine sum_le_sum fun j _ => ?_
    have h := mul_nonneg (hq i) (hq j)
    have h1 := mul_le_mul_of_nonneg_left (hl i j) h
    have h2 := mul_le_mul_of_nonneg_left (hc i j) h
    dsimp only [R]
    linarith
  refine hdiag.trans (hentry.trans (add_le_add ?_ le_rfl))
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun k _ => ?_
  change _ ≤ (∑ i, q i * (L i k + R i k)) ^ 2
  simp_rw [mul_add, sum_add_distrib]
  nlinarith [sq_nonneg (∑ i, q i * R i k)]

end TensorEngine.Core.Overlap
