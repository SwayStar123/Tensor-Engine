/- Verifies the core's overlap decision (`Core/Overlap.lean`) structurally: a decided average has the score-value
   overlap shape in the bound graph, and a decided contraction the shape its Gram is read at. The weights are rows of a
   pairwise contraction over the same coordinates; its two operands and the values are maps of one norm's output over
   exactly the contracted coordinates; the three maps are distinct draws, each `Dependence.Independent` of what it is
   applied to (across layers too); every op walked is declared (or equals its input at init, `GOp.passes`) and none is a
   stream's start. The Gram's value is the lookup law's max(pi, 1 / |contracted|) read from the trusted collision
   exponent through a lookup that is nonzero at init, or through a sum of such lookups of distinct fresh tables (at the
   largest collision, the tables named `tied`, whose init scales the checker finds equal at x*), or Theta(1) for a dense
   input of fixed size through maps that are. What is not proved: that P^1/2 is the exponent those shapes read (the
   overlap law, `claims.attention_score_scale_moment`; `claims.keymask_hidden_diagonal`). Trusted: the declared carries,
   the collision exponent, the fixed dense inputs and the dims' sizes, and the draws' independence
   (`Proofs/Core/Dependence.lean`).

   A softmax average (`averages_sound`, `averageAt_sound`, `bothSides_sound`) with fixed key count m:
   for the lower side the values are a map of a fresh draw that neither the weights nor its input read.
   That input is lookup-built (`lookupBuilt_sound`), lookup-led (`ledBy_sound`) or a normed prefix of an
   additive stream with fresh local writes (`streamLead_sound`, `carried_sound`). The share test is
   `Cert.ledTied` / `ledFault`. Growing counts need fixed ids (`fixedSupport_sound`, `id_gram_lower`,
   `id_average_upper`).
   These are structural checks, not bounds on the lookup share. A mixed candidate needs the replay gate
   beyond `Cert.ledTied`: under the row, realization and Gram hypotheses, `led_gaussian_lower` gives
   a value moment at least σ²(s/m − ε) for share floor s and entrywise error ε. Trusted: the declared
   weights and values, fresh draws and empirical Gram approximation after normalization.
   The fixed-support route uses the declared norm and map
   acting alike at equal ids. The upper side's bound (sum_j p_j v_j)^2 <= sum_j p_j v_j^2 is
   `Orthogonal.convex_upper`; the Gram bounds p^T G p >= 1/m and >= share/m for p >= 0, sum p = 1 are
   `Orthogonal.convex_gram_lower` and `Orthogonal.led_gram_lower`. For a stream `prefix_energy_le`,
   `stream_cross_bound` and `stream_gram_lower` give the prefix, cross and Gram bounds, not the
   instantiation of the moment and normalisation hypotheses on the executed graph. -/
import Mathlib.Data.List.Induction
import Mathlib.Logic.Relation
import TensorEngine.Core.Overlap
import TensorEngine.Proofs.Core.Dependence
import TensorEngine.Proofs.Core.Fold
import TensorEngine.Proofs.Core.Term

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

/-- On a well-formed graph only: the Gram's exponent is a lookup's rows (or those of a sum of lookups, at the largest collision) read through
    `lookupGram`, or a dense input of fixed size's, through nonzero maps (`source_sound`). -/
theorem gram_sound {a : Analysis} {s : Shared} {e : Exp} (h : gram a ops cs s = some e) :
    a.valid = true ∧ ((∃ ls c, lookupsAt a ops cs s.input = some ls ∧ maxCollision (ls.filterMap (·.1)) = some c ∧
        ((s.over.neg.le (c.getD s.over.neg) = true ∧ e = (c.getD s.over.neg).smul (1 / 2)) ∨
          ((c.getD s.over.neg).le s.over.neg = true ∧ e = s.over.neg.smul (1 / 2)))) ∨
    (e = Exp.one ∧ ∃ x, source ops cs ops.length s.input = some x ∧ fixedInput ops x = true)) := by
  unfold gram at h
  split at h
  · cases h
  rename_i hv
  refine ⟨by simpa using hv, ?_⟩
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

/-- The overlap shape at `o`: what its decided shared input says of the bound graph. -/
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
    none a table or the norm's gain. Control of empirical cross terms is part of the Gram law. -/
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
        cases entry <;> simp at *
        grind
      · exact fun p hp => List.mem_append_left _ (ih _ hp)
  obtain ⟨l, r, he, _⟩ := List.lookup_eq_some_iff.mp h
  apply incl pairs (bucket s)
  change (pairs.foldl put (Array.replicate size [])).getD (bucket s) [] = _ at he
  rw [he]
  simp

theorem members_iff {names : List String} {s : String} : members names s = true ↔ s ∈ names := by
  let pairs := names.map (·, ())
  let size := pairs.length + 1
  let bucket := fun k : String => (hash k).toNat % size
  let put := fun (bs : Array (List (String × Unit))) (p : String × Unit) => bs.modify (bucket p.1) (p :: ·)
  constructor
  · intro hm
    obtain ⟨x, hx⟩ := Option.isSome_iff_exists.mp hm
    simpa using index_sound hx
  intro hm
  have inv (ps : List (String × Unit)) :
      ∃ l, (ps.foldl put (Array.replicate size []))[bucket s]? = some l ∧
        ((s, ()) ∈ ps → (s, ()) ∈ l) := by
    induction ps using List.reverseRecOn with
    | nil =>
      have h : bucket s < size := Nat.mod_lt _ (Nat.succ_pos _)
      exact ⟨[], by simp [h], by simp⟩
    | append_singleton ps z ih =>
      obtain ⟨l, hl, hmem⟩ := ih
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      change ∃ _, ((ps.foldl put (Array.replicate size [])).modify (bucket z.1) (z :: ·))[bucket s]? = _ ∧ _
      rw [Array.getElem?_modify, hl]
      split
      · exact ⟨_, rfl, by grind⟩
      · exact ⟨l, rfl, by grind⟩
  obtain ⟨l, hl, hmem⟩ := inv pairs
  change (((pairs.foldl put (Array.replicate size [])).getD (bucket s) []).lookup s).isSome = true
  rw [Array.getD_eq_getD_getElem?, hl, Option.getD_some]
  cases hno : l.lookup s with
  | none =>
    have h := List.lookup_eq_none_iff.mp hno (s, ()) (hmem (by simpa [pairs] using hm))
    simp at h
  | some _ => rfl

theorem draws_sound {a : Analysis} {n : Dependence.Node} {p : String}
    (h : draws a p n.ins = true) : a.fresh n p = true := by
  unfold draws at h
  obtain ⟨hv, h⟩ := Bool.and_eq_true_iff.mp h
  obtain ⟨dep, hd, hall⟩ := (Option.any_eq_true _ _).mp h
  obtain ⟨⟨q, ts⟩, hmem, he⟩ := List.mem_map.mp (index_sound hd)
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
  refine Bool.and_eq_true_iff.mpr ⟨hv, List.any_eq_true.mpr ⟨(q, ts), hmem, ?_⟩⟩
  simp only [beq_self_eq_true, Bool.true_and, List.all_eq_true, Bool.not_eq_true'] at hall ⊢
  intro t ht
  simpa [← Bool.not_eq_true, members_iff] using hall t ht

def Produces (ops : List Op) (fetch : String → Option Op) : Prop :=
  ∀ t o, fetch t = some o → o ∈ ops ∧ o.node.out = t

/-- One step backwards through the block: the write is a map whose own draw leaves
    the seed, prior stream and its own input unchanged before this layer's carry. -/
def Writes (ops : List Op) (cs : List Carry) (c : Carry) (seed t prev : String) : Prop :=
  ∃ o i j y w axes kept q, o ∈ ops ∧ o.node.out = t ∧ o.node.stream = some c.start ∧ t ∈ c.block ∧
    o.data.fold = some (i, some j) ∧ o.node.ins[i]? = some prev ∧ o.node.ins[j]? = some y ∧
    w ∈ ops ∧ w.node.out = y ∧ w.node.stream = none ∧ w.declared = some [Role.map axes kept] ∧
    w.node.param = some q ∧ q ∈ c.own ∧ (∀ k ∈ kept, k = none) ∧
    Independent.{u, v} (ops.map (·.node)) cs w.node q ∧
    Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [seed, prev] } q

theorem previous_sound {c : Carry} {fetch : String → Option Op} {seed prev : String}
    (hf : Produces ops fetch)
    (h : previous fetch (draws (analyse (ops.map (·.node)) cs)) (members c.block) (members c.own)
      c.start seed t = some prev) : Writes.{u, v} ops cs c seed t prev := by
  simp only [previous, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨o, ho, _, hg, ij, hij, he⟩ := h
  split at hg <;> try contradiction
  rename_i hstream
  split at he <;> try contradiction
  simp only [Option.bind_eq_some_iff] at he
  obtain ⟨prev', hprev, y, hy, w, hw, he⟩ := he
  split at he <;> try contradiction
  rename_i hmap
  simp only [Option.bind_eq_some_iff, Option.some.injEq] at he
  obtain ⟨q, hq, _, hg, rfl⟩ := he
  split at hg <;> try contradiction
  rename_i hc
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, members_iff, Option.isNone_iff_eq_none,
    and_assoc] at hc hstream
  exact ⟨_, _, _, _, _, _, _, _, (hf _ _ ho).1, (hf _ _ ho).2, hstream.1, hstream.2, hij, hprev, hy,
    (hf _ _ hw).1, (hf _ _ hw).2, hc.1, hmap, hq, hc.2.1, hc.2.2.1,
    fresh_independent (draws_sound hc.2.2.2.1), fresh_independent (draws_sound hc.2.2.2.2)⟩

/-- A read anywhere on the path is covered on both sides: from the read to the seed,
    and from the feedback output to the read. -/
theorem states_sound {c : Carry} {fetch : String → Option Op} {seed : String} {fuel : Nat} {path : List String}
    (hf : Produces ops fetch)
    (h : states (previous fetch (draws (analyse (ops.map (·.node)) cs)) (members c.block)
      (members c.own) c.start seed) c.start fuel t = some path) :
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

private theorem position_sound {t : Term.Term} {ls : List Nat} {kind : Term.Kind} {p i : Nat}
    (h : position t ls kind = some (p,i)) :
    (Term.labelOf t p).sort = kind ∧ ls[i]? = some p := by
  simp only [position, Option.bind_eq_bind, Option.bind, Option.pure_def, guard] at h
  repeat' first | contradiction | split at h | dsimp only at h
  cases h
  rename_i hls he
  have hp := List.mem_filter.mp (show _ ∈ _ from hls.symm ▸ List.mem_cons_self ..)
  refine ⟨?_, by rw [List.getElem?_eq_getElem (List.idxOf_lt_length_iff.2 hp.1), List.getElem_idxOf]⟩
  generalize (Term.labelOf t _).sort = k at he ⊢
  cases k <;> cases kind <;> first | rfl | contradiction

/-- On every structural path to the unary input, the output reads its own position. -/
theorem keepsPosition_sound {t : Term.Term} {i : Nat} (h : keepsPosition t = some i) :
    ∃ p xs, (Term.labelOf t p).sort = .position ∧ xs[i]? = some p ∧
      (Term.node t t.root).labels[i]? = some p ∧
      t.nodes.toList.filterMap (fun n => match n with | .input 0 ls => some ls | _ => none) = [xs] ∧
      Term.tableRows t = some 1 ∧
      ∀ b n ls y x, Term.node t n = .input 0 ls →
        Term.Depends (Term.Unroll t b (t.nodes.size+1)) n x t.root y → x p = y p := by
  unfold keepsPosition at h
  split at h <;> try contradiction
  rename_i xs hxs
  simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq] at h
  obtain ⟨⟨p, i⟩, hp, _, h1, r, hr, _, h2, rfl⟩ := h
  split at h1 <;> try contradiction
  rename_i ho
  split at h2 <;> try contradiction
  rename_i hm
  obtain ⟨hy, ht⟩ := Bool.and_eq_true_iff.mp ho
  obtain ⟨hk, hx⟩ := position_sound hp
  refine ⟨_, _, hk, hx, (position_sound (eq_of_beq hy)).2, hxs, eq_of_beq ht, ?_⟩
  intro b n ls y x hi hd
  obtain ⟨r, hr', hu, _⟩ := Term.analyse_upper t b hi hd
  rw [hr] at hr'
  cases hr'
  specialize hu p
  rw [hm] at hu
  exact hu

private theorem port_sound {t : Term.Valued} {rs : List (Option Role)} {args ls : List Nat} {role : Role}
    (h : port t rs args role = some ls) :
    ∃ a ∈ args, ∃ i, t.nd a = .input i ls ∧ rs[i]? = some (some role) := by
  obtain ⟨a, ha, he⟩ := List.exists_of_findSome?_eq_some h
  split at he <;> try contradiction
  split at he <;> try contradiction
  cases he
  exact ⟨a, ha, _, by assumption, eq_of_beq (by assumption)⟩

theorem keySlot_sound {t : Term.Valued} {rs : List (Option Role)} {i : Nat} (h : keySlot t rs = some i) :
    ∃ out args k, t.nd t.term.root = .ein out args ∧ t.summed out args = [k] ∧
      (Term.labelOf t.term k).sort = .key ∧
      (∃ a ∈ args, ∃ j ls, t.nd a = .input j ls ∧ rs[j]? = some (some Role.weights) ∧ k ∈ ls) ∧
      ∃ a ∈ args, ∃ j ls, t.nd a = .input j ls ∧ rs[j]? = some (some Role.values) ∧ ls[i]? = some k := by
  unfold keySlot at h
  split at h <;> try contradiction
  rename_i hroot
  split at h <;> try contradiction
  rename_i hsum
  simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq] at h
  obtain ⟨ws, hw, vs, hv, ⟨p, i⟩, hp, _, hg, rfl⟩ := h
  split at hg <;> try contradiction
  rename_i hk
  simp only [Bool.and_eq_true, beq_iff_eq, List.contains_iff_mem] at hk
  obtain ⟨rfl, hmem⟩ := hk
  obtain ⟨a, ha, j, hwa, hrw⟩ := port_sound hw
  obtain ⟨b, hb, l, hvb, hrv⟩ := port_sound hv
  obtain ⟨hk, hpos⟩ := position_sound hp
  exact ⟨_, _, _, hroot, hsum, hk, ⟨a, ha, _, _, hwa, hrw, hmem⟩, b, hb, _, _, hvb, hrv, hpos⟩

/-- A table hit is a direct, nonzero lookup with graph-input ids. -/
theorem tables_sound {a : Analysis} {f : Option Nat} (h : tables ops (draws a) t = some f) :
    ∃ o ids p, o ∈ ops ∧ o.node.out = t ∧ o.declared = some [Role.lookup] ∧ o.node.stream = none ∧
      o.node.zero = false ∧ o.node.param = some p ∧ o.node.ins[0]? = some ids ∧
      (∀ u ∈ ops, u.node.out ≠ ids) ∧ a.fresh o.node p = true ∧
      (if o.data.fixedIds then o.data.rowAxis else none) = f := by
  unfold tables at h
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp (index_sound h)
  simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq, Prod.mk.injEq] at he
  obtain ⟨_, hg, p, hp, ids, hi, _, hd, rfl, rfl⟩ := he
  split at hg <;> try contradiction
  rename_i hrole
  split at hd <;> try contradiction
  rename_i hf
  simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none, Bool.not_eq_true', and_assoc] at hrole hf
  refine ⟨_, _, _, ho, rfl, hrole.1, hrole.2.1, hrole.2.2, hp, hi, ?_, draws_sound hf.2, rfl⟩
  intro u hu hu'
  have := members_iff.mpr (List.mem_map.mpr ⟨u, hu, hu'⟩ : ids ∈ ops.map (·.node.out))
  exact Bool.false_ne_true (hf.1.symm.trans this)

/-- A cache hit identifies an actual lookup seed and both parts of the feedback path. -/
theorem carried_sound {a : Analysis} {t x : String} {outs : List String}
    (ha : a = analyse (ops.map (·.node)) cs) (hl : (carried a ops cs).stream t = some (x, outs)) :
    ∃ c start i seed f,
      c ∈ cs ∧ c.output = x ∧ start ∈ ops ∧ start.node.out = c.start ∧
      start.data.fold = some (i, none) ∧ start.node.ins[i]? = some seed ∧
      tables ops (draws a) seed = some f ∧ outs = [seed] ∧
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
  rename_i path seed hp
  obtain ⟨y, hy, he⟩ := List.mem_map.mp h
  obtain ⟨rfl, rfl, rfl⟩ := (show y = t ∧ c.output = x ∧ [seed] = outs by simpa using he)
  simp only [carryLead, bind, Option.bind_eq_some_iff, pure] at hp
  obtain ⟨start, hst, _, hij, hp⟩ := hp
  split at hp <;> try contradiction
  simp only [Option.bind_eq_some_iff, Option.some.injEq, Prod.mk.injEq] at hp
  obtain ⟨_, hs, f, hlk, _, hpath, rfl, rfl⟩ := hp
  exact ⟨_, _, _, _, _, hc, rfl, (hf _ _ hst).1, (hf _ _ hst).2, hij, hs, hlk, rfl,
    (states_sound.{u, v} hf hpath).2 _ hy⟩

/-- An indexed norm uses the contracted axes and no gain drawn like a write. -/
theorem normSource_sound {a : Analysis} {m : MapAt} {h r : String} {axis : Option Nat}
    (hl : normSource (carried a ops cs) m h axis = some r) :
    ∃ n axes, n ∈ ops ∧ n.node.out = h ∧ n.declared = some [Role.norm axes] ∧
      n.node.stream = none ∧ n.node.draw = false ∧ axes ≠ [] ∧
      sameAxes axes m.axes = true ∧ n.node.ins[0]? = some r ∧
      (∀ i, axis = some i → n.data.rowAxis = some i) := by
  simp only [normSource, bind, Option.bind_eq_some_iff, guard] at hl
  obtain ⟨n, hn, _, hg, hr⟩ := hl
  split at hg <;> try contradiction
  rename_i hax
  change norms ops h = some n at hn
  unfold norms at hn
  obtain ⟨o, ho, he⟩ := List.mem_filterMap.mp (index_sound hn)
  split at he <;> try contradiction
  rename_i hd
  simp only [bind, Option.bind_eq_some_iff, guard, pure, Option.some.injEq, Prod.mk.injEq] at he
  obtain ⟨_, hg, rfl, rfl⟩ := he
  split at hg <;> try contradiction
  rename_i hnorm
  simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff,
    Option.isNone_iff_eq_none] at hax hnorm
  refine ⟨_, _, ho, rfl, hd, hnorm.1, hnorm.2, hax.1.1, hax.1.2, hr, ?_⟩
  intro i hi
  simpa [hi] using hax.2

theorem streamLead_sound {cache : Cache} {m : MapAt} {h : String} {l : Lead}
    (hl : streamLead cache m h = some l) :
    ∃ r, normSource cache m h = some r ∧ cache.stream r = some l :=
  Option.bind_eq_some_iff.mp hl

/-- The averaged key is precisely the position axis preserved from the ids, through
    the optional norm and the map. A table's fixed input size is trusted graph data. -/
theorem fixedSupport_sound {a : Analysis} {m : MapAt} {h : String}
    (hf : fixedSupport (carried a ops cs) o m h = true) :
    ∃ i x t, o.data.rowAxis = some i ∧ m.op.data.rowAxis = some i ∧
      (x = h ∨ normSource (carried a ops cs) m h (some i) = some x) ∧
      tables ops (draws a) x = some (some i) ∧ t ∈ ops ∧ t.node.out = x ∧
      t.declared = some [Role.lookup] ∧ t.data.fixedIds = true ∧ t.data.rowAxis = some i := by
  simp only [fixedSupport, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, Option.any_eq_true] at hf
  obtain ⟨i, hi, hm, hx⟩ := hf
  have : ∃ x, (x = h ∨ normSource (carried a ops cs) m h (some i) = some x) ∧
      tables ops (draws a) x = some (some i) := by
    rcases hx with ht | ⟨x, hn, ht⟩
    · exact ⟨_, .inl rfl, ht⟩
    · exact ⟨_, .inr hn, ht⟩
  obtain ⟨x, hx, ht⟩ := this
  obtain ⟨t, _, _, hmem, ho, hd, _, _, _, _, _, _, hrow⟩ := tables_sound ht
  split at hrow <;> try contradiction
  exact ⟨_, _, _, hi, hm, hx, ht, hmem, ho, hd, by assumption, hrow⟩

/-- A fixed-count decision follows exact carries. With growing counts, the value
    input must itself be a declared map output. -/
theorem valueMap_sound {a : Analysis} {v : String} {m : MapAt}
    (h : valueMap ops cs (carried a ops cs) o v = some m) :
    (o.data.sizes[0]? = some Exp.one ∧ mapBehind ops cs v = some m) ∨
    (m.op ∈ ops ∧ m.op.node.out = v ∧ m.op.node.stream = none ∧
      m.op.declared = some [Role.map m.axes m.kept]) := by
  unfold valueMap at h
  split at h
  · rename_i he
    exact .inl ⟨eq_of_beq he, h⟩
  simp only [bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨w, hw, h⟩ := h
  obtain ⟨w', hw', he⟩ := List.mem_map.mp (index_sound hw)
  obtain ⟨hv, rfl⟩ := Prod.mk.inj he
  split at h <;> try contradiction
  rename_i hd
  obtain ⟨_, hg, hm⟩ := Option.bind_eq_some_iff.mp h
  cases hm
  split at hg <;> try contradiction
  rename_i hn
  exact .inr ⟨hw', hv, by simpa using hn, hd⟩

theorem inputOf_sound {d : Data} {ins : List String} {role : Role} {v : String}
    (h : d.inputOf ins role = some v) : (some role, v) ∈ d.roles.zip ins := by
  obtain ⟨⟨r, t⟩, hf, rfl⟩ := Option.map_eq_some_iff.mp h
  have hr : r = some role := by simpa using List.find?_some hf
  subst r
  exact List.mem_of_find?_eq_some hf

/-- The value tensor the peak check uses is declared with the value role. -/
theorem valueInput_sound {d : Data} {ins : List String} {v : String} (h : d.valueInput ins = some v) :
    (some Role.values, v) ∈ d.roles.zip ins := inputOf_sound h

/-- The lower side's evidence, including the scale check it actually requests. -/
theorem bothSides_sound {a : Analysis} {w : String} {l : Option Lead} (ha : a = analyse (ops.map (·.node)) cs)
    (h : bothSides a ops cs (carried a ops cs) o w = some l) :
    ∃ (v : String) (m : MapAt) (p h0 : String), o.data.valueInput o.node.ins = some v ∧ valueMap ops cs (carried a ops cs) o v = some m ∧
      m.op.node.param = some p ∧ m.op.node.ins[0]? = some h0 ∧
      Independent.{u, v} (ops.map (·.node)) cs m.op.node p ∧
      Independent.{u, v} (ops.map (·.node)) cs { o.node with ins := [w] } p ∧
      if o.data.sizes[0]? ≠ some Exp.one then l = none ∧ fixedSupport (carried a ops cs) o m h0 = true
      else match l with
        | none => lookupBuilt a ops cs m h0 = true
        | some z => ledBy a ops cs m h0 = some z ∨ streamLead (carried a ops cs) m h0 = some z := by
  subst a
  simp only [bothSides, bind, Option.bind_eq_some_iff, guard, pure, bne_iff_ne] at h
  obtain ⟨v, hv, m, hm, p, hp, h0, hh, _, hg, hc⟩ := h
  split at hg <;> try contradiction
  rename_i hcond
  obtain ⟨hf, hw⟩ := Bool.and_eq_true_iff.mp hcond
  refine ⟨v, m, p, h0, hv, hm, hp, hh, fresh_independent (draws_sound hf),
    fresh_independent (draws_sound (n := { o.node with ins := [w] }) hw), ?_⟩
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
  obtain ⟨_, hg, w, hw, v, hv, r, hr, hc⟩ := h
  split at hg <;> try contradiction
  rename_i hcond
  simp only [Bool.and_eq_true, beq_iff_eq] at hcond
  refine ⟨hcond.1, hcond.2, w, r, hw, hr, by simp [hv], ?_⟩
  cases hb : bothSides a ops cs (carried a ops cs) o w <;> simp [hb] at hc ⊢ <;> grind

/-- A decided op has the scale evidence described by `averageAt_sound`. -/
theorem averages_sound {j : Nat} {e : Bool} (h : (averages ops cs).1[j]? = some (some e)) :
    let a := analyse (ops.map (·.node)) cs
    ∃ o l, ops[j]? = some o ∧ averageAt a ops cs (carried a ops cs) o = some (e,l) := by
  simp only [averages, assessed, List.getElem?_map, Option.map_eq_some_iff] at h
  obtain ⟨_, ⟨o, ho, rfl⟩, ⟨e, l⟩, he, rfl⟩ := h
  exact ⟨o, l, ho, he⟩

/-- The scale gate sees precisely the lead computed with the lower decision. -/
theorem leads_sound {j : Nat} {e : Bool} {l : Option Lead} {a : Analysis}
    (ha : a = analyse (ops.map (·.node)) cs) (ho : ops[j]? = some o)
    (h : averageAt a ops cs (carried a ops cs) o = some (e,l)) :
    (averages ops cs).1[j]? = some (some e) ∧ (averages ops cs).2[j]? = some l := by
  subst a
  simp [averages, assessed, ho, h]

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
