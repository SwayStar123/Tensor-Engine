/- Step credit, not a GIA theorem. At the physical product the activation
   has unit scale and the cotangent is the tiled row divided by n. The
   limiting constant is for the JOINT law of those trained rows. -/
import TensorEngine.Proofs.Core.AdamCompileSound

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

private lemma attained {M : ℕ} {F : (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} {m C D : ℝ}
    (h : RowStats (fun n z j => (F n z j / (n : ℝ) ^ m) ^ 2) C)
    (hd : 0 < D) (h' : RowStats (fun n z j => (F n z j / (n : ℝ) ^ m) ^ 2) D) :
    OrderAt F m C := by
  have hc : 0 < C := by
    obtain ⟨n, hn, h₁, h₂⟩ := ((eventually_gt_atTop 0).and
      ((h.entry (D/3) (by positivity)).and (h'.entry (D/3) (by positivity)))).exists
    let j : Fin n := ⟨0, hn⟩
    linarith [(abs_lt.mp (h₁ j)).2,(abs_lt.mp (h₂ j)).1]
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

private lemma rule (g : p.Gate c i) (par : Option ParamScales) (factor : Option Exp)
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
  obtain ⟨D,hD,hd⟩ := g.edge_limit L x a ha b ht
  rw [edge_val]
  refine attained ?_ (hd.mpr (hj x a ha t ht b)) ?_
  · obtain ⟨mx,my,he,hx,hy⟩ := g.readings L x a ha {c.axis} (fun _ => 1) ht
      (dyPower c.axis) Exp.one Exp.one none none {} {}
    rw [rule] at he
    cases he
    simp only [Net.RawEnergy, dy_val, Exp.val_one, edge_val, Real.rpow_zero, Real.rpow_neg_one] at hx hy
    simp only [physical, mixed, Real.rpow_neg_one, one_div]
    cases b
    · exact hx.1
    · exact hy.1
  · simp only [physical_eq L g ht, g.vjp L _ x a ha b]
    exact hD

/-- The guarded row route. No support, gauge-fit, independence or
    convergence premise. The certificate here is the step checker's
    point (exact minima cleared), not an ambient model or a supplied net. -/
def Sound (c : Cert.Cert) (out : String) : Prop :=
  ∃ (B : Supported c) (i : B.plan.Key) (g : B.plan.Gate c i),
    compile c = .ok B.toClosed ∧ trajectory c = .ok B.plan.run ∧
    B.plan.checkSupport (Closed.origin B.origin) ∧
    B.plan.gate c i (Closed.origin B.origin) = some g ∧ (B.plan.layer i).g.out = out ∧
    c.weights = [(c.axis, 1)] ∧ Pinned c B.plan ∧
    (∀ r ∈ [c.primary, c.rescaled], Replayed r i.val out (-1) Exp.one Exp.one (fun _ => 0)) ∧
    Exp.val {c.axis} (fun _ => 1) (edgePower c.axis) = (-1 : ℝ) + 0 ∧ Both B.library g

def SupportedAt (c : Cert.Cert) : Prop :=
  ∀ (b : Supported c) (i : b.plan.Key), (b.plan.layer i).op = .mul →
    ∃ g, b.plan.gate c i (Closed.origin b.origin) = some g ∧ Joint b.library g

theorem credit_sound (support : SupportedAt c.offMinima) {out : String} (ok : out ∈ c.adamProducts) :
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
        have hr := (compile_sound b.origin).1
        obtain ⟨g,hg,hb⟩ := support b i h.1
        cases hi
        refine ⟨b,i,g,b.origin,hr,b.checked,hg,rfl,hwgt,
          pinned (fun k => List.all_eq_true.mp hall k (by simp)),?_,by rw [edge_val, add_zero],both b.library g hb⟩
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
