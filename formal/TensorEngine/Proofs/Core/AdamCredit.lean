/- Step credit, not a GIA theorem. At the physical product the activation
   has unit scale and the cotangent is the tiled row divided by n. The
   limiting constant is for the JOINT law of those trained rows. -/
import TensorEngine.Proofs.Core.AdamOrder
import TensorEngine.Proofs.Core.NetsorRowTie

noncomputable section
open MeasureTheory Filter

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert Programs Programs.AdamNet TensorEngine.Rules

private lemma indexed_val {K V : Type} [BEq K] [Hashable K] (xs : List (K × V)) :
    (materialized xs).val = nameIndex xs := (materialized xs).property

/-- A hit in the power index is exactly the least value read at the
    first occurrence of out. No equal-length hypothesis on the lists. -/
private lemma dy_at {ns : List String} {vs : MaxPlus.Values} {out : String} {d : ℚ}
    (h : nameIndex (ns.zip vs) out = some (some d)) :
    vs.at (ns.idxOf out) = some d := by
  rw [nameIndex_eq] at h
  induction ns generalizing vs with
  | nil => simp at h
  | cons n ns ih =>
    cases vs with
    | nil => simp at h
    | cons v vs =>
      by_cases hn : n = out
      · subst n
        simpa [MaxPlus.Values.at] using h
      · simp only [List.zip_cons_cons, List.lookup_cons, beq_eq_false_iff_ne.mpr (Ne.symm hn)] at h
        rw [List.idxOf_cons, beq_eq_false_iff_ne.mpr hn, ite_eq_right (by decide)]
        exact ih h

/-- An indexed hit is a sent row with this exact port; synthetic stream
    edges cannot enter the index. -/
private lemma port_mem {w : Swept} {k : ℕ × ℕ} {s : Sent} (h : w.index.edges k = some s) :
    s ∈ w.sent ∧ s.port = some k := by
  simp only [Swept.index, indexed_val, nameIndex_eq] at h
  have hm : (k,s) ∈ w.sent.filterMap (fun t => t.port.map (·,t)) := by
    obtain ⟨_,_,he,_⟩ := List.lookup_eq_some_iff.mp h
    rw [he]
    simp
  obtain ⟨t,ht,he⟩ := List.mem_filterMap.mp hm
  obtain ⟨k',hk,e⟩ := Option.map_eq_some_iff.mp he
  cases e
  exact ⟨ht,hk⟩

private lemma port_origin {c : Cert.Cert} {ss : Scales} {rs : List Replay}
    {ex : List (String × Exact)} {s : Sent} {j k : ℕ}
    (hs : s ∈ (sweep c ss rs ex).sent) (hp : s.port = some (j,k)) :
    ∃ op, c.ops[j]? = some op ∧ op.out = s.src ∧ op.ins[k]? = some s.dst ∧
      op.sends.getD k false ∧ backRow c ss j op k = s.row := by
  rcases List.mem_append.mp hs with h | h
  · obtain ⟨⟨op,j'⟩,hj,h⟩ := List.mem_flatMap.mp h
    have hg : c.ops[j']? = some op := (List.mem_zipIdx_iff_getElem? (x := (op,j'))).mp hj
    dsimp only at h
    split at h
    · contradiction
    obtain ⟨i,_,hi⟩ := List.mem_filterMap.mp h
    split at hi
    · next send =>
      obtain ⟨dst,hd,rfl⟩ := Option.map_eq_some_iff.mp hi
      cases hp
      exact ⟨op,hg,rfl,hd,send,rfl⟩
    · contradiction
  · unfold streamEdges at h
    obtain ⟨_,_,h⟩ := List.mem_flatMap.mp h
    obtain ⟨⟨a,b⟩,_,h⟩ := List.mem_filterMap.mp h
    dsimp only at h
    split at h <;> cases h
    contradiction

private lemma row_inputs {c : Cert.Cert} {ss : Scales} {j k : ℕ} {op : GOp} {r : BackRow}
    (h : backRow c ss j op k = .ok r) :
    ∃ env own, backEnv c ss j op = .ok (env,own) ∧ r.inputs = env.xs := by
  cases he : backEnv c ss j op with
  | error e =>
    simp [backRow, he, Bind.bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
    split at h <;> contradiction
  | ok pair =>
    obtain ⟨env,own⟩ := pair
    refine ⟨env,own,rfl,?_⟩
    simp only [backRow, he, Bind.bind, Except.bind, pure, Except.pure,
      throw, throwThe, MonadExceptOf.throw] at h
    repeat' split at h
    all_goals cases h
    all_goals rfl

/-- The op field used by the generated rule is the one bound by the
    typed gate. No executable law selection by kind is needed. -/
private lemma env_kind {p : Plan} {i : p.Key} {c o : Cert.Cert} {ordered : Bool} (g : p.Gate c i ordered)
    (same : o.ops = c.ops) {ss : Scales} {op : GOp} {env : Env} {own : Own}
    (hg : o.ops[i.val]? = some op) (h : backEnv o ss i.val op = .ok (env,own)) :
    env.op.kind = g.op.kind := by
  have hw := g.wire
  rw [← same, hg, Option.map_some] at hw
  have he := (Prod.mk.inj (Prod.mk.inj (Option.some.inj hw)).2).2
  have hk : Protocol.str op.fields "kind" = g.op.kind :=
    he.symm ▸ (Netsor.opInfo_fields g.rule).1.symm
  unfold backEnv at h
  simp only [Bind.bind, Except.bind, pure, Except.pure, Except.mapError, throw, throwThe,
    MonadExceptOf.throw] at h
  split at h <;> try contradiction
  next v hf =>
    obtain ⟨op',f,own'⟩ := v
    have heq : op = op' := Option.some.inj (hg.symm.trans (Netsor.fieldsOf_op hf))
    subst op'
    cases hr : Protocol.opInfo f with
    | error e => simp [hr] at h
    | ok info =>
      obtain ⟨fac,aa,rfl⟩ := Netsor.fieldsOf_fields hf
      have hh : info.kind = g.op.kind := by
        rw [(Netsor.opInfo_fields hr).1, Protocol.str,
          Netsor.callFields_lookup (by decide) (by decide)
            (Netsor.lookup_of_str hk (by rw [g.kind]; decide))]
        rfl
      simp only [hr] at h
      repeat' split at h
      all_goals cases h
      all_goals exact hh

/-- Explicit provenance, including the actual slot and generated
    backRow, even if the two slots have the same reading label. -/
def SentRead (r : Rescaled) (j : ℕ) (kind out : String) (b : Bool) (name : String) : Prop :=
  ∃ op s row env own, r.cert.ops[j]? = some op ∧ op.out = out ∧
    op.sends.getD b.toNat false ∧ op.ins[b.toNat]? = some s.dst ∧
    s ∈ r.w.sent ∧ s.port = some (j,b.toNat) ∧ s.src = out ∧ s.row = .ok row ∧
    backEnv r.cert r.ss j op = .ok (env,own) ∧ env.op.kind = kind ∧ env.xs = [Exp.one,Exp.one] ∧
    backRow r.cert r.ss j op b.toNat = .ok row ∧ row.gains = [0] ∧ row.claims = [(name,out)]

def Replayed (r : Rescaled) (j : ℕ) (kind out l u : String) : Prop :=
  (∃ vs, r.w.values = some vs ∧ MaxPlus.Values.at vs (r.w.names.idxOf out) = some (-1)) ∧
    ∀ b : Bool, SentRead r j kind out b (if b then u else l)

private lemma slot_read {r : Rescaled} {p : Plan} {i : p.Key} {c : Cert.Cert}
    {ordered : Bool} (g : p.Gate c i ordered) (same : r.cert.ops = c.ops)
    (sw : r.w = sweep r.cert r.ss r.rs (exacts r.cert)) {out name : String} {b : Bool}
    (ok : r.w.index.read i.val out b = some name) :
    r.w.index.dy out = some (some (-1)) ∧ SentRead r i.val g.op.kind out b name := by
  simp only [SweepIndex.read, Bind.bind, Option.bind_eq_some_iff] at ok
  obtain ⟨s,hix,_,hg',row,hr,hs⟩ := ok
  have hout : s.src = out := by
    by_contra hn
    simp [guard,hn] at hg'
  have he' : s.row = .ok row := by
    cases h : s.row <;> simp [h,Except.toOption] at hr ⊢
    exact hr
  have ⟨hm,hk⟩ := port_mem hix
  rw [sw] at hm
  obtain ⟨op,hg,ho,hinput,hsend,hrow⟩ := port_origin hm hk
  unfold reading at hs
  split at hs <;> try contradiction
  next label src hclaims =>
    split at hs <;> try contradiction
    next h =>
      cases hs
      simp only [Bool.and_eq_true,beq_iff_eq] at h
      obtain ⟨⟨⟨rfl,hdy⟩,hx⟩,hgain⟩ := h
      have he := hrow.trans he'
      obtain ⟨env,own,h₁,h₂⟩ := row_inputs he
      exact ⟨hdy,op,s,row,env,own,hg,ho.trans hout,hsend,hinput,sw ▸ hm,hk,hout,he',
        h₁,env_kind g same hg h₁,h₂.symm.trans hx,he,hgain,hclaims⟩

private lemma replayed {r : Rescaled} {p : Plan} {i : p.Key} {c : Cert.Cert}
    {ordered : Bool} (g : p.Gate c i ordered) (same : r.cert.ops = c.ops)
    (sw : r.w = sweep r.cert r.ss r.rs (exacts r.cert)) {out l u : String}
    (ok : r.w.index.pair i.val out = some (l,u)) : Replayed r i.val g.op.kind out l u := by
  simp only [SweepIndex.pair, Bind.bind, Option.bind_eq_some_iff, pure,
    Option.some.injEq, Prod.mk.injEq] at ok
  obtain ⟨_,hl,_,hu,rfl,rfl⟩ := ok
  obtain ⟨hd,h₀⟩ := slot_read g same sw hl
  have h₁ := (slot_read g same sw hu).2
  refine ⟨?_,fun b => by cases b <;> assumption⟩
  cases hv : r.w.values with
  | none => simp [Swept.index, indexed_val, hv, nameIndex_eq] at hd
  | some vs =>
    simp only [Swept.index, indexed_val, hv, Option.getD_some] at hd
    exact ⟨vs,rfl,dy_at hd⟩

def usePower (axis : String) (d : Tables) (g : GOp) : Option ℚ :=
  match g.factor with
  | none => some 0
  | some (some e) => some (e.get axis)
  | some none => d.point ("alpha",g.out)

/-- The compiler reads every coefficient at the same storage power as
    the tiled interpreter. Resolve the three representations of a factor. -/
private lemma group_power {axis : String} {d : Tables} {l : Layer} {q : String}
    (h : bound axis d l) (hq : l.g.param = some q) :
    let u := units l.initPower (l.op == .linear) (l.op == .readout)
    usePower axis d l.g = some u.mult ∧ d.point ("sigma",q) = some u.a ∧
      d.point ("mu",q) = some u.lr ∧ d.coef ("lr",q) = some (some u.lr) ∧
      d.coef ("eps",q) = some (some u.eps) ∧ d.coef ("wd",q) = some (some u.wd) ∧
      renderedPowers l.g = some (u.lr,u.eps,u.wd) := by
  unfold bound at h
  cases hc : checkGroup axis d l.g l.op with
  | error _ => simp [hc,Except.toOption] at h
  | ok power =>
    simp [hc,Except.toOption] at h
    subst power
    unfold usePower
    rcases hf : l.g.factor with _ | (_ | e)
    case' some.none => cases hm : d.point ("alpha",l.g.out)
    case' some.some => by_cases hv : e.all (·.1 == axis)
    all_goals
      simp only [checkGroup, *, Bind.bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw,
        Option.isSome_some, Option.elim_none, Option.elim_some, Bool.true_or,
        ite_true, ite_false, Bool.false_eq_true] at hc
    all_goals
      repeat' first | contradiction | split at hc
    all_goals
      rename_i hgood
      simp only [Bool.not_eq_true, Bool.or_eq_false_iff, bne_eq_false_iff_eq,
        Bool.not_eq_false', beq_iff_eq] at hgood
      obtain ⟨⟨⟨⟨⟨hmul,hu⟩,hl⟩,he⟩,hw⟩,hp⟩ := hgood
      simp only [Except.ok.injEq] at hc
      subst_vars
      refine ⟨?_,?_,?_,hl,he,hw,hp⟩ <;> first | rfl | assumption | simp only [hmul]

/-- Charged multipliers are nonzero. An absent local factor is not
    charged: its sentinel value can safely be zero. -/
def NonzeroFactors (p : Plan) : Prop :=
  ∀ i : p.Key, (p.layer i).group.multiplier ≠ 0 ∧ (p.layer i).group.scale ≠ 0 ∧
    ∀ s, (p.layer i).op = .head s → (p.layer i).g.factor.isSome →
      ∃ q, Link.multiplier (p.layer i) = some q ∧ q ≠ 0

/-- Applies to a bound fixed run and to each Seal.atStep: changing the
    data does not change the layers or their factors. -/
theorem NonzeroFactors.used {axis : String} {b : Bound axis} (h : NonzeroFactors b.plan)
    (i : b.plan.Key) {s : String} (hi : (b.plan.layer i).op = .head s)
    (hk : Link.scalarUsed (b.toLinked.matched i hi).vt) : b.scalar i ≠ 0 := by
  have fg : (b.plan.layer i).g.factor = some (some []) :=
    (b.toLinked.matched i hi).factor.trans (ite_eq_left hk)
  obtain ⟨q,hq,hn⟩ := (h i).2.2 s hi (by rw [fg]; rfl)
  have he : some (b.scalar i) = some q := (Option.some_get (b.supplied i)).trans hq
  exact ne_of_eq_of_ne (Option.some.inj he) hn

private lemma finite_sound {p : Plan} (ok : ∀ i, finiteFactors (p.layer i)) : NonzeroFactors p := by
  intro i
  have h := ok i
  simp only [finiteFactors, Bool.and_eq_true, bne_iff_ne] at h
  obtain ⟨⟨hm,hs⟩,h⟩ := h
  refine ⟨hm,hs,?_⟩
  intro s hi hf
  simpa only [headKind, hi, Option.isSome_some, hf, Bool.not_true, Bool.false_or,
    Option.any_eq_true, bne_iff_ne] using h

/-- Pin the actual bank to the digest-covered op, even if its own step
    verdict failed. Adam ε has power -1-h-a, distinct from the fixed RMS δ.
    Plan.rendered gives the corresponding storage constants. -/
def Pinned (c : Cert.Cert) (p : Plan) : Prop :=
  ∀ (k : p.Tile) (q : String), (p.layer k.1).g.param = some q →
    let l := p.layer k.1
    let mat := l.op == .linear
    let u := p.bank k mat
    let G := if mat then p.gauge.mat k else p.gauge.vec k
    let d := tables c
    usePower c.axis d l.g = some u.mult ∧ d.point ("sigma",q) = some u.a ∧
      d.point ("mu",q) = some u.lr ∧ d.coef ("lr",q) = some (some u.lr) ∧
      d.coef ("eps",q) = some (some u.eps) ∧ d.coef ("wd",q) = some (some u.wd) ∧
      G.toPowers = ⟨u.a,u.mult,u.lr,u.eps,u.wd⟩ ∧
      ∃ op, c.ops[k.1.val]? = some op ∧ op.param = some q ∧
        renderedPowers op = some (u.lr,u.eps,u.wd) ∧
        renderedUse op = some (l.group.baseScale,l.group.literal)

/-- The op-bound renderer vector gives the actual stored AdamW coefficients
    for every replication and schedule step. No acceptance hypothesis for
    that bank's own lr, eps or wd report lines. -/
theorem Pinned.storage {c : Cert.Cert} {p : Plan} (h : Pinned c p) (k : p.Tile) {q : String}
    (hq : (p.layer k.1).g.param = some q) :
    let m := (p.layer k.1).op == .linear
    let G := if m then p.gauge.mat k else p.gauge.vec k
    let g := p.group k
    ∃ op lr eps wd, c.ops[k.1.val]? = some op ∧ op.param = some q ∧
      renderedPowers op = some (lr,eps,wd) ∧ ∀ n t : ℕ,
        G.lr n g.lr * (p.clock k).rate t = (g.lr0 : ℝ) * (n : ℝ) ^ (lr : ℝ) * p.run.rate t ∧
        G.eps n g.eps = (g.eps0 : ℝ) * (n : ℝ) ^ (eps : ℝ) ∧
        G.wd n ((p.clock k).decay t) = (g.wd0 : ℝ) * (n : ℝ) ^ (wd : ℝ) := by
  intro m G g
  obtain ⟨_,_,_,_,_,_,_,op,ho,hq',hv,_⟩ := h k q hq
  exact ⟨op,_,_,_,ho,hq',hv,Plan.rendered k m⟩

/-- The common coefficient in dense_forward, dense_transpose, dense_step,
    lookup and readout is the product of the two digest-bound scalars,
    not just the first one. This holds even on an otherwise unsupported
    bank upstream of a credited product. -/
theorem Pinned.use {c : Cert.Cert} {p : Plan} (h : Pinned c p) (nz : NonzeroFactors p)
    (k : p.Tile) {q : String} (hq : (p.layer k.1).g.param = some q) :
    ∃ op a s, c.ops[k.1.val]? = some op ∧ op.param = some q ∧
      renderedUse op = some (a,s) ∧ (p.group k).scale = a * s ∧ a ≠ 0 ∧ s ≠ 0 := by
  obtain ⟨_,_,_,_,_,_,_,op,ho,hq',_,hu⟩ := h k q hq
  have hn := (nz k.1).2.1
  exact ⟨op,_,_,ho,hq',hu,rfl,left_ne_zero_of_mul hn,right_ne_zero_of_mul hn⟩

open Plan Blocks in
/-- Both pullbacks and the forward at an arbitrary trained state, with
    the literal from this op (not from any other use) exposed. In the
    plan's gauge delta is n times the physical cotangent. -/
theorem Pinned.linear {c : Cert.Cert} {p : Plan} (h : Pinned c p) (nz : NonzeroFactors p)
    (i : p.Key) {q : String} (hq : (p.layer i).g.param = some q) (hi : (p.layer i).op = .linear) :
    ∃ op a s, c.ops[i.val]? = some op ∧ op.param = some q ∧
      renderedUse op = some (a,s) ∧ s ≠ 0 ∧
      ∀ {n : ℕ} (L : p.Library) (A : p.Weights n) (x : p.Pos)
        (u : Fin (p.width i)) (v : Fin (p.fan i)) (j k : Fin n),
      let d := ((a * s : Rat) : ℝ)
      let r := Fin.castLE (outBound i) u
      let b := Fin.castLE (inBound i) v
      let X := fun y => flatIn n (p.fan i) (source L A i y)
      let D := fun y => flatIn n (p.width i) (Plan.delta L A i y)
      (pass L A (i,x,r,.value)).1 j =
          Ops.linear (d / Real.sqrt n) (dense A i) (X x) (finProdFinEquiv (j,u)) ∧
      (pass L A (i,x,b,.edge false)).1 k =
          Ops.linearT (d / Real.sqrt n) (dense A i) (D x) (finProdFinEquiv (k,v)) ∧
      gradient L A true (i,r,b) j k / (n * Real.sqrt n) =
          Ops.linearWeightVjp (d / (n * Real.sqrt n)) D X
            (finProdFinEquiv (j,u)) (finProdFinEquiv (k,v)) := by
  obtain ⟨op,a,s,ho,hq',hu,he,_,hs⟩ := h.use nz (i,p.zero,p.zero) hq
  change (p.layer i).group.scale = a * s at he
  refine ⟨op,a,s,ho,hq',hu,hs,?_⟩
  intro n L A x u v j k d r b X D
  dsimp only [d,r,b,X,D]
  rw [← he, dense_forward L A i hi, dense_transpose L A i hi]
  refine ⟨rfl,rfl,?_⟩
  simp only [Ops.linearWeightVjp_apply, flatIn_flat (outBound i), flatIn_flat (inBound i)]
  rw [div_mul_eq_mul_div, Finset.mul_sum]
  unfold gradient
  refine congrArg (· / (n * Real.sqrt n)) (Finset.sum_congr rfl fun y _ => ?_)
  simp [grad,hi,u.isLt,v.isLt,signal,scale,E.value,Plan.delta,input_source,Ops.mulElem]
  ring

theorem checkedLayer_sound {c : Cert.Cert} {p : Plan}
    (h : ∀ i : p.Key, checkedLayer c.axis (tables c) c.ops.toArray i.val (p.layer i)) :
    Pinned c p ∧ NonzeroFactors p := by
  simp only [checkedLayer, Bool.and_eq_true, List.getElem?_toArray, Option.any_eq_true,
    beq_iff_eq] at h
  refine ⟨?_,finite_sound (fun i => (h i).1.2)⟩
  intro k q hq l mat u G d
  obtain ⟨op,ho,⟨hparam,hfields⟩,hs⟩ := (h k.1).2
  simp only [hparam, hq, Option.isNone_some, Bool.false_or, beq_iff_eq] at hs
  obtain ⟨hm,ha,hu',hl,he,hw,hp⟩ := group_power (l := p.layer k.1) (h k.1).1.1 hq
  have hu : u = units l.initPower (l.op == .linear) (l.op == .readout) := by
    dsimp only [u,mat,l,Plan.bank]
    cases (p.layer k.1).op <;> rfl
  rw [hu]
  refine ⟨hm,ha,hu',hl,he,hw,?_,op,ho,hparam.trans hq,?_,hs⟩
  · rw [← hu]
    dsimp only [G,u]
    cases mat <;> rfl
  · unfold renderedPowers at hp ⊢
    rw [hfields]
    exact hp

#print axioms NonzeroFactors.used
#print axioms Pinned.storage
#print axioms Pinned.use
#print axioms Pinned.linear
#print axioms checkedLayer_sound

variable {p : Plan} {i : p.Key} {c : Cert.Cert}

/-- The physical entry on the stored trajectory, *before* any exponent
    from the step checker is considered. -/
def physical (L : p.Library) (g : p.Gate c i) (t : ℕ)
    (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool)
    (n : ℕ) (z : Idx ((Plan.net L).nMat p.run.steps) n → ℝ) (j : Fin n) : ℝ :=
  let N := Plan.net L
  let T := p.run.steps
  let R := N.rawRow p.gauge p.schedule (N.W0 T z) (N.g0 T z) t
  let pr := g.pair x a ha b
  Ops.mulElem (R (.row pr.1) (1 / n) j) (R (.row pr.2) 1 j)

/-- Pathwise, including all earlier EMA updates. The n-scaled local
    derivative is the executed valued term's VJP in the tile gauge. -/
theorem physical_eq (L : p.Library) (g : p.Gate c i) {t : ℕ} (ht : t ≤ p.run.steps)
    (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool)
    (n : ℕ) (z : Idx ((Plan.net L).nMat p.run.steps) n → ℝ) (j : Fin n) :
    let N := Plan.net L
    let T := p.run.steps
    let S := Plan.train L (N.W0 T z) (N.g0 T z) t
    physical L g t x a ha b n z j / (n : ℝ) ^ (-1 : ℝ) =
      g.vt.vjpInput (g.env L S) (g.dy L S) b.toNat
        [x.val / p.run.seq,x.val % p.run.seq,p.width i * j.val + a.val] := by
  intro N T S
  have he := (Plan.realizes_execution L (N.W0 T z) (N.g0 T z)).raw_vjp ht g x a ha b (1/n) 1 j
  have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos j)
  dsimp only [physical]
  dsimp only [N, T, Plan.execution] at he
  rw [he, Real.rpow_neg_one]
  dsimp only [S,N,T]
  field_simp

/-- RMS power m: the squared entry normalized by n^(2m) has positive
    limit C, with eventual bounds C/2 and 3C/2 uniform in the entry. -/
def OrderAt {M : ℕ} (F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ) (m C : ℝ) : Prop :=
  0 < C ∧ RowStats (fun n z j => (F n z j / (n : ℝ) ^ m) ^ 2) C ∧
  ∀ᶠ n in atTop, ∀ j : Fin n,
    let E := ∫ z, (F n z j) ^ 2 ∂matsLaw M n
    C / 2 * (n : ℝ) ^ (2*m) ≤ E ∧ E ≤ 3 * C / 2 * (n : ℝ) ^ (2*m)

private lemma attained {M : ℕ} {F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {m C : ℝ}
    (hc : 0 < C) (h : RowStats (fun n z j => (F n z j / (n : ℝ) ^ m) ^ 2) C) :
    OrderAt F m C := by
  refine ⟨hc,h,?_⟩
  filter_upwards [h.entry (C/2) (half_pos hc)] with n hn
  intro j
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos j)
  have he := abs_lt.mp (hn j)
  simp only [div_pow, integral_div, lt_sub_iff_add_lt, sub_lt_iff_lt_add,
    lt_div_iff₀ (by positivity : 0 < ((n : ℝ) ^ m) ^ 2),
    div_lt_iff₀ (by positivity : 0 < ((n : ℝ) ^ m) ^ 2)] at he
  rw [two_mul, Real.rpow_add hn', ← sq]
  constructor <;> linarith

def dyPower (axis : String) : Exp := [(axis, -1)]

def edgePower (axis : String) : Exp := (Exp.one.add (dyPower axis)).add Exp.one

private lemma dy_val (axis : String) : Exp.val {axis} (fun _ => 1) (dyPower axis) = -1 := by
  simp [dyPower, Exp.val, Exp.get]

theorem edge_val (axis : String) : Exp.val {axis} (fun _ => 1) (edgePower axis) = -1 := by
  simp [edgePower, dy_val]

/-- Joint second moment of the scheduled program, not a product of
    marginal moments; the stored and normalized runs use the same draws. -/
def mixed (L : p.Library) (g : p.Gate c i) (t : ℕ)
    (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool) : ℝ :=
  let N := Plan.net L
  let T := p.run.steps
  let pr := g.pair x a ha b
  ∫ ξ, Ops.mulElem (N.limitW p.schedule T t (.row pr.1) ξ)
    (N.limitW p.schedule T t (.row pr.2) ξ) ^ 2 ∂stdPi (2 * N.K T)

/-- Both generated outputs, and the order for *each* token, real tile,
    slot and step on the full stored training trajectory. -/
def Both (L : p.Library) (g : p.Gate c i) : Prop :=
  (∀ par factor ass effects,
    (backward g.op [Exp.one,Exp.one] (dyPower c.axis) par factor ass).run effects =
      .ok ([some (edgePower c.axis),some (edgePower c.axis)], effects)) ∧
  ∀ (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (t : ℕ), t ≤ p.run.steps →
    ∀ b : Bool, OrderAt (physical L g t x a ha b)
      (Exp.val {c.axis} (fun _ => 1) (edgePower c.axis)) (mixed L g t x a ha b)

private lemma rule {ordered : Bool} (g : p.Gate c i ordered) (par : Option ParamScales) (factor : Option Exp)
    (ass : Assumptions) (effects : Effects) :
    (backward g.op [Exp.one,Exp.one] (dyPower c.axis) par factor ass).run effects =
      .ok ([some (edgePower c.axis),some (edgePower c.axis)], effects) := by
  simp [backward, g.kind, Claims.MUL_BACKWARD]
  rfl

def Joint (L : p.Library) (g : p.Gate c i) : Prop :=
  ∀ (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (t : ℕ), t ≤ p.run.steps →
    ∀ b : Bool, let pr := g.pair x a ha b
    ∃ ξ, (Plan.net L).limitW p.schedule p.run.steps t (.row pr.1) ξ ≠ 0 ∧
      (Plan.net L).limitW p.schedule p.run.steps t (.row pr.2) ξ ≠ 0

private theorem both (L : p.Library) (g : p.Gate c i) (hj : Joint L g) : Both L g := by
  refine ⟨rule g,?_⟩
  intro x a ha t ht b
  obtain ⟨mx,my,he,hx,hy⟩ := g.readings L x a ha {c.axis} (fun _ => 1) ht
    (dyPower c.axis) Exp.one Exp.one none none {} {}
  rw [rule] at he
  cases he
  simp only [Net.RawEnergy, dy_val, Exp.val_one, edge_val, Real.rpow_zero, Real.rpow_neg_one] at hx hy
  rw [edge_val]
  have joint := hj x a ha t ht b
  cases b
  · apply attained (hx.2.mpr joint)
    simp only [physical, Real.rpow_neg_one, one_div]
    exact hx.1
  · apply attained (hy.2.mpr joint)
    simp only [physical, Real.rpow_neg_one, one_div]
    exact hy.1

namespace Indexed

variable {b : Stream} (D : b.Windows) (L : Stream.Libraries D) {i : b.layout.Key}
  (g : b.layout.Gate c i true)

local notation "P" => b.layout
local notation "B" => Stream.batches D L
local notation "T" => b.header.steps

/-- Stored reads in the two physical units, on the shared union draws. -/
def physical (t : ℕ) (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) (slot : Bool)
    (n : ℕ) (z : (B).Draw n) (j : Fin n) : ℝ :=
  let R := (B).rawRow (P).schedule (P).gauge z t
  let pr := g.pair x a ha slot
  Ops.mulElem (R (.row pr.1) (1/n) j) (R (.row pr.2) 1 j)

/-- Pathwise identification on the panel selected at step t, not on
    repeated training on that panel. -/
theorem physical_eq (h : compileOrderOpen c = .ok b) {t : ℕ} (ht : t ≤ T)
    (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) (slot : Bool)
    (n : ℕ) (z : (B).Draw n) (j : Fin n) :
    let N := (B).union
    let d := Batch.index T t
    let G := b.gateAt h g D d
    let S := Stream.train D L (N.W0 T z) (fun k => N.g0 T z (.inl k)) t
    physical D L g t x a ha slot n z j / (n : ℝ) ^ (-1 : ℝ) =
      G.vt.vjpInput (G.env (L d) S) (G.dy (L d) S) slot.toNat
        [x.val / (P).run.seq, x.val % (P).run.seq, (P).width i * j.val + a.val] := by
  intro N d G S
  have hn : (0 : ℝ) < n := Nat.cast_pos.mpr (Fin.pos j)
  have e : physical D L g t x a ha slot n z j =
      (1 / (n : ℝ)) * 1 * (Stream.cells D L z t (i,x,a,.edge slot)).1 j := by
    cases slot
    · exact Stream.raw_edge D L g.site false g.in1 x a ht z j (1/n) 1
    · exact Stream.raw_edge D L g.site true g.in0 x a ht z j (1/n) 1
  rw [e, Real.rpow_neg_one]
  erw [G.vjp (L d) S x a ha slot j]
  change (1 / (n : ℝ)) * 1 * _ / _ = (Stream.cells D L z t (i,x,a,.edge slot)).1 j
  field_simp

def mixed (t : ℕ) (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) (slot : Bool) : ℝ :=
  let pr := g.pair x a ha slot
  ∫ ξ, Ops.mulElem ((B).limitW (P).schedule t (.row pr.1) ξ)
    ((B).limitW (P).schedule t (.row pr.2) ξ) ^ 2 ∂stdPi (2 * (B).union.K T)

def Both : Prop :=
  (∀ par factor ass effects,
    (backward g.op [Exp.one,Exp.one] (dyPower c.axis) par factor ass).run effects =
      .ok ([some (edgePower c.axis),some (edgePower c.axis)], effects)) ∧
  ∀ (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) (t : ℕ), t ≤ T →
    ∀ slot : Bool, OrderAt (physical D L g t x a ha slot)
      (Exp.val {c.axis} (fun _ => 1) (edgePower c.axis)) (mixed D L g t x a ha slot)

theorem both {h : compileOrderOpen c = .ok b} (ok : b.checkSupport h)
    (hg : (P).gate c i (b.origin h) = some g) : Both D L g := by
  obtain ⟨g',hg',hj⟩ := Stream.checked_joint D L ok g.site
  cases Option.some.inj (hg.symm.trans hg')
  refine ⟨rule g,?_⟩
  intro x a ha t ht slot
  obtain ⟨mx,my,he,hx,hy⟩ := Stream.readings D L g.site g.in0 g.in1 g.rule g.kind x a ht
    {c.axis} (fun _ => 1) (dyPower c.axis) Exp.one Exp.one none none {} {}
  rw [rule] at he
  cases he
  simp only [Batch.RawEnergy, dy_val, Exp.val_one, edge_val, Real.rpow_zero, Real.rpow_neg_one] at hx hy
  rw [edge_val]
  have joint := hj x a ha t ht slot
  cases slot
  · have hc : 0 < mixed D L g t x a ha false := hx.2.mpr joint
    apply attained hc
    simp only [physical, mixed, Real.rpow_neg_one, one_div]
    exact hx.1
  · have hc : 0 < mixed D L g t x a ha true := hy.2.mpr joint
    apply attained hc
    simp only [physical, mixed, Real.rpow_neg_one, one_div]
    exact hy.1

#print axioms physical_eq
#print axioms both
/-- Positive energy of the executed vt pullback itself, at a real
    channel in the current panel and after the shared update history. -/
theorem valued {h : compileOrderOpen c = .ok b} (ok : b.checkSupport h)
    (hg : (P).gate c i (b.origin h) = some g)
    (x : b.Pos) (a : (P).Col) (ha : a.val < (P).width i) {t : ℕ} (ht : t ≤ T) (slot : Bool) :
    let N := (B).union
    let d := Batch.index T t
    let G := b.gateAt h g D d
    let C := mixed D L g t x a ha slot
    0 < C ∧ RowStats (M := N.nMat T) (fun _ z j =>
      let S := Stream.train D L (N.W0 T z) (fun k => N.g0 T z (.inl k)) t
      (G.vt.vjpInput (G.env (L d) S) (G.dy (L d) S) slot.toNat
        [x.val / (P).run.seq, x.val % (P).run.seq, (P).width i * j.val + a.val]) ^ 2) C := by
  have H := (both D L g ok hg).2 x a ha t ht slot
  rw [edge_val] at H
  refine ⟨H.1, ?_⟩
  have stats := H.2.1
  simp only [physical_eq D L g h ht] at stats
  exact stats

#print axioms valued

end Indexed

def Approval.indexedData : Approval c → Bool
  | .fixed _ => false
  | .indexed .. => true

def Approval.source : (b : Approval c) → b.plan.Origin c b.indexedData
  | .fixed b => Bound.origin b.origin
  | .indexed b h _ => b.family.origin (Stream.Seal.origin h)

/-- Both forms of closure provide a library for every fixed assignment;
    indexed credit additionally quantifies over *every* data stream. -/
def Proven : (b : Approval c) → (i : b.plan.Key) → b.plan.Gate c i b.indexedData → Prop
  | .fixed b, _, g =>
    compileBound c = .ok b.toBound ∧ trajectory c = .ok b.plan.run ∧
    b.plan.checkSupport (Bound.origin b.origin) ∧ ∀ δ, Both (b.library δ) g
  | .indexed b h _, _, g =>
    compileOrderBound c = .ok b ∧ recipe c = .ok (b.family.header, .order b.family.order) ∧
    b.family.checkSupport (Stream.Seal.origin h) ∧ ∀ D δ, Indexed.Both D (b.libraries D δ) g

/-- One width axis, real arithmetic, fixed horizon, Gaussian initialization.
    Trust external scheduled AdamW to implement train on the fixed batch or a member of Windows. -/
theorem approved (b : Approval c) (i : b.plan.Key) (op : (b.plan.layer i).op = .mul) :
    ∃ g, b.plan.gate c i b.source = some g ∧ Proven b i g := by
  cases b with
  | fixed b =>
    obtain ⟨g,hg,_⟩ := Plan.checked_joint (b.library fun _ => ⟨1,one_pos⟩) b.checked op
    refine ⟨g,hg,b.origin, (compileOpen_sound (Bound.origin b.origin).compiled).1, b.checked, fun δ => ?_⟩
    obtain ⟨g',hg',hj⟩ := Plan.checked_joint (b.library δ) b.checked op
    cases Option.some.inj (hg.symm.trans hg')
    exact both (b.library δ) g hj
  | indexed b h ok =>
    change b.family.layout.Key at i
    have wire := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2).2
    have present : (b.family.layout.gate c i (b.family.origin (Stream.Seal.origin h))).isSome := by
      change (b.family.layout.layer i).op = .mul at op
      simpa [op] using List.all_eq_true.mp wire i (by simp)
    obtain ⟨g,hg⟩ := Option.isSome_iff_exists.mp present
    exact ⟨g,hg,h,(compileOrderOpen_sound (Stream.Seal.origin h)).1,ok,fun D δ => Indexed.both D (b.libraries D δ) g ok hg⟩

#print axioms approved

/-- Both sweeps in the plan's loss-seed gauge, one width axis, real
    arithmetic and a fixed horizon. Trust Gaussian initialization and that the
    external trainer implements scheduled AdamW on the fixed batch or a member of Windows. -/
def Sound (c : Cert.Cert) (name out : String) : Prop :=
  ∃ (B : Approval c) (i : B.plan.Key) (g : B.plan.Gate c i B.indexedData) (l u : String),
    B.plan.gate c i B.source = some g ∧ Proven B i g ∧ (B.plan.layer i).g.out = out ∧
    c.weights = [(c.axis, 1)] ∧ Pinned c B.plan ∧ NonzeroFactors B.plan ∧
    (name = l ∨ name = u) ∧
    (∀ r ∈ [c.primary, c.rescaled], Replayed r i.val g.op.kind out l u) ∧
    Exp.val {c.axis} (fun _ => 1) (edgePower c.axis) = (-1 : ℝ) + 0

private lemma certified_mem {t s : Option (String × String)} {name out src : String}
    (h : (name,out) ∈ certified t s src) :
    src = out ∧ ∃ l u, (name = l ∨ name = u) ∧ t = some (l,u) ∧ s = some (l,u) := by
  unfold certified at h
  split at h
  · next l u =>
    split at h
    · next hs =>
      simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at h
      exact ⟨by tauto, l, u, by tauto, rfl, eq_of_beq hs⟩
    · contradiction
  · contradiction

/-- One-axis fixed-horizon width limit, no rate premise. Trust the bound
    renderer, Gaussian draws and real scheduled AdamW on the fixed batch or a member of Windows. -/
theorem credit_sound {name out : String} (ok : (name,out) ∈ c.orderEvidence) :
    Sound c.offMinima name out := by
  unfold Cert.orderEvidence orderReads AdamCredit.orders at ok
  dsimp only at ok
  split at ok
  · contradiction
  rename_i haxis
  have hwgt : c.offMinima.weights = [(c.offMinima.axis, 1)] := by
    simp only [Bool.not_eq_true, Bool.or_eq_false_iff, bne_eq_false_iff_eq] at haxis
    exact haxis.2
  split at ok
  · contradiction
  next b _ =>
    split at ok
    · next hall =>
      obtain ⟨i,_,hi⟩ := List.mem_flatMap.mp ok
      split at hi
      · next h =>
        obtain ⟨hs,l,u,hn,ht,ho⟩ := certified_mem hi
        obtain ⟨g,hg,hp⟩ := approved b i (eq_of_beq h)
        subst out
        obtain ⟨banks,nz⟩ := checkedLayer_sound (c := c.offMinima) (p := b.plan)
          (fun k => List.all_eq_true.mp hall k (by simp))
        refine ⟨b,i,g,l,u,hg,hp,rfl,hwgt,banks,nz,hn,?_,by rw [edge_val, add_zero]⟩
        intro r hm
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl
        · exact replayed g rfl rfl ht
        · exact replayed g rfl rfl ho
      · contradiction
    · contradiction

#print axioms physical_eq
#print axioms credit_sound

end TensorEngine.Core.AdamCredit

end

-- Executed wire regression (not a kernel proof of the string parser).
namespace TensorEngine.Core.AdamCredit.Example
open AdamCompile Cert TensorEngine.Rules
open private normalized changeV from TensorEngine.Proofs.Core.AdamSupportExample

private def gainData (name : String) : String :=
  "grp=w:1 pin=1 pout=w:1 insizes=w:1 outsize=w:1 group=1 psum=1 unk=0 over=w:1 oname=" ++ name ++ " prog=" ++
  Protocol.pctEncode ("1 3 9 in 0 _ 0 0 0 co sq 1 0 red mean 1 2 1 0 1 1 1 1 eps 0 co add 2 2 3 co rsqrt 1 4 " ++
    "co mul 2 0 5 param 1 1 0 co mul 2 6 7 3 0 1 2 3 0 1 2 2 0 1 0 2 0 1 2 0 1 3 0 1 2 1 2 3 0 1 2 0 0 1 2 0 1 2")

private def binary (fn : String) :=
  "insizes=w:1;w:1 unk=0 prog=" ++ Protocol.pctEncode ("2 3 3 in 0 _ 0 0 0 in 1 _ 0 0 0 co " ++ fn ++
    " 2 0 1 3 0 1 2 3 0 1 2 3 0 1 2 0 0 1 2 0 1 2 1 2")

private def dense : String :=
  " group=1 positions=1 draw=1 psum=1 prog=" ++ Protocol.pctEncode ("1 4 5 in 0 _ 0 0 0 param 1 0 0 ein 2 0 1 leaf 0 0 0 0 1 0 co " ++
    "mul 2 2 3 3 0 1 2 2 3 2 3 0 1 3 0 3 0 1 3 0 0 2 2 3 0 1 2")

private def extra : List String := [
  "insizes=1 pin=1 pout=w:1 outsize=w:1 oname=x fanRows=1;1~w:1 fanCols=1;2~1" ++ dense, gainData "m",
  "insizes=w:1 pin=w:1 pout=w:1 outsize=w:1 oname=u fanRows=1;2~w:1 fanCols=1;1~w:1" ++ dense,
  "insizes=w:1 oname=a unk=0 prog=" ++ Protocol.pctEncode "1 3 2 in 0 _ 0 0 0 co silu 1 0 3 0 1 2 3 0 1 2 0 0 1 2 0 1 2",
  "insizes=w:1 pin=w:1 pout=w:1 outsize=w:1 oname=b fanRows=1;2~w:1 fanCols=1;1~w:1" ++ dense,
  binary "mul" ++ " joint_law=1 oname=z",
  "insizes=w:1 pin=w:1 pout=w:1 oname=y fanRows=1;1~w:1 fanCols=1;2~w:1" ++ dense,
  binary "add" ++ " oname=s", gainData "t",
  "insizes=w:1 pin=w:1 pout=1 oname=f fanRows=1;2~1 fanCols=1;1~w:1" ++ dense]

private def fields : List String := [
  "var 14 F x", "var 15 F m", "var 16 F u", "var 17 F a", "var 18 F b", "var 19 F z", "var 20 F y", "var 21 F s", "var 22 F t",
  "call 0 forward xs=1 p=1 sigma=$0:1 mu=$1:1 grown=$1:1 channel=shared",
  "call 1 forward xs=$14:1 p=1 sigma=$10:1 mu=$11:1 grown=$11:1 channel=shared",
  "call 2 forward xs=$15:1 p=1 sigma=$2:1 mu=$3:1 grown=$3:1 channel=shared",
  "call 3 forward xs=$16:1 p=0 channel=shared",
  "call 4 forward xs=$15:1 p=1 sigma=$4:1 mu=$5:1 grown=$5:1 channel=shared",
  "call 5 forward xs=$17:1;$18:1 p=0 channel=shared",
  "call 6 forward xs=$19:1 p=1 sigma=$6:1 mu=$7:1 grown=$7:1 channel=shared",
  "call 7 forward xs=$14:1;$20:1 p=0 channel=shared",
  "call 8 forward xs=$21:1 p=1 sigma=$12:1 mu=$13:1 grown=$13:1 channel=shared"]

private def rests : List String := [
  "unbuilt change independence", "sum term moments", "symmetric activation input",
  "trained random backward independence", "random backward independence", "activation gradient independence",
  "conditionally Gaussian update coherence", "attained accumulated update", "attained grown action on a new vector",
  "bounded radial share",
  "bounded radial share beyond the sample", "floored divisor gradient at its mean moment at init",
  "floored divisor gradient at its mean moment in training", "floored divisor eps-free branch at m",
  "floored divisor eps-free branch at t",
  "monomial domain", "monomial moments", "monomial scales", "monomial small ball"]

private def sample : String :=
  let lines := ((normalized.replace "gs=" "ic=- aa=aligned bm=b>1>1|u>1>1 gs=").replace
    "law=gaussian" "law=gaussian weightRead=0").splitOn "\n"
  let ls := lines.mapIdx fun i s =>
    if s.startsWith "point" then s ++ " 0 0 0 0 0 0 0 0 0" else if i < 10 then s ++ " noise=- " ++ extra.getD i "" else s
  "\n".intercalate (ls ++ fields ++ rests.map fun s => "stated " ++ Protocol.pctEncode s)

-- Change the down map's rule metadata and compensate its training gain
-- only. The other sweep still sends both slots but reads DY at -3/2.
private def shifted : String :=
  let ls := sample.splitOn "\n"
  "\n".intercalate (ls.map fun l =>
    if l.startsWith "op 6 " then l.replace "pout=w:1" "pout=1"
    else if l.startsWith "point " then l ++ " 0"
    else if l.startsWith "var 22 " then l ++ "\nvar 23 grown W"
    else if l.startsWith "call 6 " then l.replace "grown=$7:1" "grown=$23:1"
    else l)

-- Isolate the verdict boundary by treating the LP variables as settled.
-- Use actual derivations, not a purported minimum of two hand-built reads.
private def check (text param : String) (supported want : Bool) (otherDY : Rat := -1) : Bool := Id.run do
  let .ok parsed := Cert.parse text | return false
  let c := parsed.offMinima
  let .ok _ := compile c | return false
  let r := c.primary
  let o := Thunk.mk fun _ => c.rescaled
  let id := Claims.MUL_BACKWARD.name
  let pair := some (id,id)
  let t := r.w.index
  let i := o.get.w.index
  if t.pair 5 "z" != pair || t.dy "z" != some (some (-1)) ||
      i.dy "z" != some (some otherDY) || (approve c).toOption.isSome != supported then
    return false
  if otherDY == -1 && i.pair 5 "z" != pair then return false
  let cache := c.sharedOrders r.w o (Cert.clear_twice parsed) rfl rfl
  let verdict := fun result => coefVerdict c (List.range c.vars.size)
    (fun _ => .other "unsettled") none (some (-1)) result cache
  let fault := fun result => (verdict result).any (·.family == "credit mul_backward")
  -- drop the sample's other tight rows whose claims are proved from above only (here `rms_norm_backward`)
  let own := fun (d : Derived) => {d with lower := d.lower.filter fun (name, out) =>
    name == id || (creditFault c .lower [out] (d.premises.map (·.premise)) name).isNone}
  let .ok start := otherGrad c o.get param | return false
  let .ok train := gradOf c r.rs r.ss r.w param | return false
  if otherDY == -1 && (verdict (.ok (own (train.least start)))).isNone != want then return false
  return ["grad","eps"].all fun kind =>
    let result := derive c r.rs r.ss r.w o kind param
    match result with
    | .error _ => false
    | .ok d =>
      d.value == -1 && d.rows.contains (id,"z") && d.lower.contains (id,"z") &&
      (creditFault c .upper ["z"] (d.premises.map (·.premise)) id).isSome &&
      (creditFault c .lower ["z"] (d.premises.map (·.premise)) id).isSome &&
      if !want then fault result else
        (verdict (.ok (own d))).isNone &&
        fault (.ok {own d with rows := [(id,"a")]}) &&
        fault (.ok {own d with rows := [], lower := [(id,"a")]}) &&
        fault (.ok {own d with claims := id :: d.claims}) &&
        (verdict (.ok {own d with rows := [("unknown","z")]})).isSome

#guard check sample "V" true true
#guard check sample "U" true true
-- Distinct positive scales, including changing examples.
#guard check (changeV sample "V") "V" true true
private def indexed : String :=
  (((changeV sample "V").replace ":3:2:0,1:1,1" ":3:1:-:-").replace
    "adBatch=-" "adBatch=Order%3A%3A1%3A1").replace "tokenCount=2" "tokenCount=1"
#guard check (sample.replace "factor=1 adUse=1" "factor=1 adUse=-1/2") "U" true true
#guard check (indexed.replace "factor=1 adUse=1" "factor=1 adUse=-1/2") "V" true true
#guard check indexed "U" true true
#guard check indexed "V" true true
#guard check (indexed.replace "adSchedule=1/2,1,1/4" "adSchedule=100,1,1/4") "V" false false

-- Bypassing V now fails even earlier, in the participation check.
#guard match Cert.parse ((sample.replace "in=a;b" "in=a;a").replace "$17:1;$18:1" "$17:1;$17:1") >>= compileFixed with
  | .error e => e == "op 4 (b): non-participating AdamW parameter: no path to loss"
  | .ok _ => false

-- Zero retention erases the selected draw despite unchanged replay powers.
#guard check (sample.replace "adSchedule=1/2,1,1/4" "adSchedule=100,1,1/4") "V" false false
-- The primary replay alone cannot confer credit, even when support closes.
#guard check shifted "V" true false (-3/2)

end TensorEngine.Core.AdamCredit.Example
