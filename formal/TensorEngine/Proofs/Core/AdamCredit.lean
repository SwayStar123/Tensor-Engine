/- Step credit, not a GIA theorem. At the physical product the activation
   has unit scale and the cotangent is the tiled row divided by n. The
   limiting constant is for the JOINT law of those trained rows. -/
import TensorEngine.Proofs.Core.AdamSupportExample
import TensorEngine.Proofs.Core.AdamOrder

noncomputable section
open MeasureTheory Filter

namespace TensorEngine.Core.AdamCredit

open AdamCompile Cert Programs Programs.AdamNet TensorEngine.Rules

/-- All occurrences survive the gate: both sent rows, including a
    non-maximizing one. This describes the actual inputs to edgesOf. -/
def Replayed (r : Rescaled) (j : ℕ) (out : String) (d : ℚ) (u v : Exp) (gain : Bool → ℚ) : Prop :=
  ∃ g vs env own,
    r.cert.ops[j]? = some g ∧ g.out = out ∧ g.sends = [true, true] ∧
    r.w.values = some vs ∧ MaxPlus.Values.at vs (r.w.names.idxOf out) = some d ∧
    backEnv r.cert r.ss j g = .ok (env, own) ∧ env.op.kind = "mul" ∧ env.xs = [u,v] ∧
    ∀ b : Bool, ∃ row, backRow r.cert r.ss j g b.toNat = .ok row ∧
      row.claims = [(Claims.MUL_BACKWARD.name, out)] ∧ row.gains = [gain b]

private lemma replayed {r : Rescaled} {j : ℕ} {out : String} (ok : r.productAt j out) :
    Replayed r j out (-1) Exp.one Exp.one (fun _ => 0) := by
  unfold Rescaled.productAt at ok
  split at ok
  · next g vs hg hv =>
    simp only [Bool.and_eq_true, beq_iff_eq, Option.any_eq_true, List.all_eq_true] at ok
    obtain ⟨⟨⟨⟨ho,hs⟩,hd⟩,⟨⟨env,own⟩,he,hk,hx⟩⟩,hb⟩ := ok
    refine ⟨g,vs,env,own,hg,ho,hs,hv,hd,?_,hk,hx,fun b => ?_⟩
    · cases h : backEnv r.cert r.ss j g <;> simp [h, Except.toOption] at he ⊢
      exact he
    · obtain ⟨row,hr,hc,hw⟩ := hb b (by cases b <;> simp)
      refine ⟨row,?_,hc,hw⟩
      cases h : backRow r.cert r.ss j g b.toNat <;> simp [h, Except.toOption] at hr ⊢
      exact hr
  · contradiction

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
      d.coef ("eps",q) = some (some u.eps) ∧ d.coef ("wd",q) = some (some u.wd) := by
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
      obtain ⟨⟨⟨⟨hmul,hu⟩,hl⟩,he⟩,hw⟩ := hgood
      simp only [Except.ok.injEq] at hc
      subst_vars
      refine ⟨?_,?_,?_,hl,he,hw⟩ <;> first | rfl | assumption | simp only [hmul]

/-- Pin the actual bank's powers to this certificate, including the
    damping replay. Plan.rendered gives the resulting storage constants. -/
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
      G.toPowers = ⟨u.a,u.mult,u.lr,u.eps,u.wd⟩

private lemma pinned {c : Cert.Cert} {p : Plan}
    (h : ∀ i, bound c.axis (tables c) (p.layer i)) : Pinned c p := by
  intro k q hq l mat u G d
  have H := group_power (l := p.layer k.1) (h k.1) hq
  have hu : u = units l.initPower (l.op == .linear) (l.op == .readout) := by
    dsimp only [u,mat,l,Plan.bank]
    cases (p.layer k.1).op <;> rfl
  rw [hu]
  exact ⟨H.1,H.2.1,H.2.2.1,H.2.2.2.1,H.2.2.2.2.1,H.2.2.2.2.2,by
    rw [← hu]
    dsimp only [G,u]
    cases mat <;> rfl⟩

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

/-- Both forms of closure provide a library for every fixed assignment;
    indexed credit additionally quantifies over *every* data stream. -/
def Proven : (b : Approval c) → b.plan.Key → Prop
  | .fixed b, j =>
    compileBound c = .ok b.toBound ∧ trajectory c = .ok b.plan.run ∧
    b.plan.checkSupport (Bound.origin b.origin) ∧
    ∃ g, b.plan.gate c j (Bound.origin b.origin) = some g ∧ ∀ δ, Both (b.library δ) g
  | .indexed b h _, j =>
    compileOrderBound c = .ok b ∧ recipe c = .ok (b.family.header, .order b.family.order) ∧
    b.family.checkSupport (Stream.Seal.origin h) ∧ ∃ g, b.family.layout.gate c j (b.family.origin (Stream.Seal.origin h)) = some g ∧
      ∀ D δ, Indexed.Both D (b.libraries D δ) g

theorem approved (b : Approval c) (i : b.plan.Key) (op : (b.plan.layer i).op = .mul) :
    Proven b i := by
  cases b with
  | fixed b =>
    refine ⟨b.origin, (compileOpen_sound (Bound.origin b.origin).compiled).1, b.checked, ?_⟩
    obtain ⟨g,hg,_⟩ := Plan.checked_joint (b.library fun _ => ⟨1,one_pos⟩) b.checked op
    refine ⟨g,hg,fun δ => ?_⟩
    obtain ⟨g',hg',hj⟩ := Plan.checked_joint (b.library δ) b.checked op
    cases Option.some.inj (hg.symm.trans hg')
    exact both (b.library δ) g hj
  | indexed b h ok =>
    change b.family.layout.Key at i
    refine ⟨h, (compileOrderOpen_sound (Stream.Seal.origin h)).1, ok, ?_⟩
    have wire := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp ok).2).2
    have present : (b.family.layout.gate c i (b.family.origin (Stream.Seal.origin h))).isSome := by
      change (b.family.layout.layer i).op = .mul at op
      simpa [op] using List.all_eq_true.mp wire i (by simp)
    obtain ⟨g,hg⟩ := Option.isSome_iff_exists.mp present
    exact ⟨g,hg,fun D δ => Indexed.both D (b.libraries D δ) g ok hg⟩

#print axioms approved

/-- The guarded row route. No support, gauge-fit, independence or
    convergence premise. The certificate here is the step checker's
    point (exact minima cleared), not an ambient model or a supplied net. -/
def Sound (c : Cert.Cert) (out : String) : Prop :=
  ∃ (B : Approval c) (i : B.plan.Key), Proven B i ∧ (B.plan.layer i).g.out = out ∧
    c.weights = [(c.axis, 1)] ∧ Pinned c B.plan ∧
    (∀ r ∈ [c.primary, c.rescaled], Replayed r i.val out (-1) Exp.one Exp.one (fun _ => 0)) ∧
    Exp.val {c.axis} (fun _ => 1) (edgePower c.axis) = (-1 : ℝ) + 0

/-- The approved output is checked in both sweeps and both slots.
    Neither the stored run nor the normalized energy is supplied to the guard. -/
theorem credit_sound {out : String} (ok : out ∈ c.adamProducts) :
    Sound c.offMinima out := by
  unfold Cert.adamProducts AdamCredit.outputs at ok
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
      obtain ⟨i,_,hi⟩ := List.mem_filterMap.mp ok
      split at hi
      · next h =>
        simp only [Bool.and_eq_true, beq_iff_eq] at h
        cases hi
        refine ⟨b,i,approved b i h.1,rfl,hwgt,
          pinned (fun k => List.all_eq_true.mp hall k (by simp)),?_,by rw [edge_val, add_zero]⟩
        intro r hm
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hm
        rcases hm with rfl | rfl
        · exact replayed h.2.1
        · exact replayed h.2.2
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
    "law=gaussian" "law=gaussian factor=1 weightRead=0").splitOn "\n"
  let ls := lines.mapIdx fun i s =>
    if s.startsWith "point" then s ++ " 0 0 0 0 0 0 0 0 0" else if i < 10 then s ++ " noise=- " ++ extra.getD i "" else s
  "\n".intercalate (ls ++ fields ++ rests.map fun s => "stated " ++ Protocol.pctEncode s)

-- Exercise real generated gradRows, both sweeps and the merged read.
-- The other rows' premises are fixture data, not a proof of an LP.
private def check (text : String) (param : String) (want : Bool) : Bool := Id.run do
  let .ok c := Cert.parse text | return false
  let .ok _ := compile c | return false
  let r := c.primary
  let .ok train := gradOf c r.rs r.ss r.w param | return false
  let .ok start := otherGrad c c.rescaled param | return false
  if !r.productAt 5 "z" || !c.rescaled.productAt 5 "z" || (approve c).toOption.isSome != want then
    return false
  return [train,train.least start].all fun d =>
    d.value == -1 && d.rows.contains (Claims.MUL_BACKWARD.name, "z") &&
    (creditFault c .upper ["z"] (d.premises.map (·.premise)) Claims.MUL_BACKWARD.name).isSome &&
    match d.uncredited c with
    | none => want
    | some e => !want && e.family == "credit mul_backward"

#guard check sample "V" true
#guard check sample "U" true
-- Distinct positive scales, including changing examples.
#guard check (changeV sample "V") "V" true
private def indexed : String :=
  (((changeV sample "V").replace ":3:2:0,1:1,1" ":3:1:-:-").replace
    "adBatch=-" "adBatch=Order%3A%3A1%3A1").replace "tokenCount=2" "tokenCount=1"
#guard check indexed "U" true
#guard check indexed "V" true
#guard check (indexed.replace "adSchedule=1/2,1,1/4" "adSchedule=100,1,1/4") "V" false

-- Bypassing V now fails even earlier, in the participation check.
#guard match Cert.parse ((sample.replace "in=a;b" "in=a;a").replace "$17:1;$18:1" "$17:1;$17:1") >>= compileFixed with
  | .error e => e == "op 4 (b): non-participating AdamW parameter: no path to loss"
  | .ok _ => false

-- A keep factor of zero erases the selected draw. Still a closed
-- trajectory with the same exponents, but not a checked support proof.
#guard check (sample.replace "adSchedule=1/2,1,1/4" "adSchedule=100,1,1/4") "V" false

end TensorEngine.Core.AdamCredit.Example
