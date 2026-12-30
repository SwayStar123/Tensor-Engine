/- Finite-width semantics of the tiled graph and a simulation, including the
   learned weights and both histories. No distribution or independence
   assumptions. Source evaluation is by the graph's producer/consumer order,
   with Ops.linear/linearT, not AdamNet.pass or a limit at initialization. -/
import TensorEngine.Proofs.Core.AdamCompile
import TensorEngine.Proofs.AdamNet.BatchLimit

noncomputable section

namespace TensorEngine.Core.AdamCompile.Plan

open Programs Programs.AdamNet Programs.AttentionAdam

variable {p : Plan} {r n : ℕ}

abbrev Cell (n : ℕ) := (Fin n → ℝ) × ℝ
abbrev Weights (p : Plan) (n : ℕ) := State p.Tile p.Tile n

def E.value (δ : p.Floors) (v : p.Before r → Cell n) (w : p.Tile → Fin n → ℝ) (i : Fin n) : p.E r → ℝ
  | .get a => (v a).1 i
  | .mom a => (v a).2
  | .vec k => w k i
  | .lit q => q
  | .mul e f => Ops.mulElem (e.value δ v w i) (f.value δ v w i)
  | .sum es => ∑ j, (es j).value δ v w i
  | .silu e => Ops.silu (e.value δ v w i)
  | .slope e => Ops.siluVjp 1 (e.value δ v w i)
  | .rms j e => NormNet.sN (p.floor δ j) (e.value δ v w i)
  | .ce q a y m => Ops.causalSoftmaxRow q (fun j => (v (m j)).2) a - if a.val = y then 1 else 0

variable (lib : p.Library) (S : p.Weights n)

/-- A forward or reverse site, reading only results of preceding stages.
    An auxiliary moment has no row, every other instruction has no moment. -/
def Line.exec (v : p.Before r → Cell n) (l : p.Line r) : Cell n :=
  let y := fun (e : p.E r) i => e.value lib.floors v S.w i
  match l with
  | .row e => (y e, 0)
  | .fwd k e => (Ops.linear (1 / Real.sqrt n) (S.W k) (y e), 0)
  | .bwd k e => (Ops.linearT (1 / Real.sqrt n) (S.W k) (y e), 0)
  | .mom e f => (0, (∑ i, y e i * y f i) / n)
  | .port q => (fun i => lib.value q.site q.kind q.bound q.edge
      (fun b x a => y (q.input b x a) i) (fun x a => y (q.incoming x a) i) q.pos q.channel, 0)

def pass (a : p.Tag) : Cell n :=
  (p.code a).exec lib S (fun b => pass b.val)
termination_by p.rank a
decreasing_by exact b.property

/-- The very same row *and* moment as observed through AdamNet. -/
def observed (a : p.Tag) : Cell n :=
  ((net lib).reW S.W S.w (.row a), (net lib).momW S.W S.w a)

lemma E.observe (e : p.E r) (i : Fin n) :
    e.value lib.floors (fun b => observed lib S b.val) S.w i = (net lib).reW S.W S.w (e.lower lib.floors) i := by
  induction e with
  | get | vec | lit => rfl
  | mom | ce => simp only [value, lower, Net.reW, Net.ev, RE.eval, mul_one, observed]
  | mul e f he hf =>
    rw [value, he, hf]
    simp only [lower, Net.reW, Net.ev, RE.eval_prod, Ops.mulElem]
  | sum es ih =>
    rw [value, lower, Net.reW_sum]
    exact Finset.sum_congr rfl fun j _ => ih j
  | silu _ he | slope _ he | rms _ _ he => rw [value, he]; rfl

private lemma line_eq (a : p.Tag) (l : p.Line r) (h : (net lib).ins a = l.ins lib) :
    l.exec lib S (fun b => observed lib S b.val) = observed lib S a := by
  have hw := wf lib
  cases l with
  | row e =>
    change (net lib).ins a = .row (e.lower lib.floors) at h
    refine Prod.ext (funext fun i => (e.observe lib S i).trans (Net.reW_row_row _ _ hw h i).symm) ?_
    exact (congrArg Prod.snd (Net.pass_row S.W S.w h)).symm
  | fwd k e =>
    change (net lib).ins a = .fwd k (e.lower lib.floors) at h
    simp only [Line.exec, E.observe]
    unfold observed
    rw [Net.reW_row_fwd _ _ hw h, Net.momW, Net.pass_fwd hw _ _ h]
  | bwd k e =>
    change (net lib).ins a = .bwd k (e.lower lib.floors) at h
    simp only [Line.exec, E.observe]
    unfold observed
    rw [Net.reW_row_bwd _ _ hw h, Net.momW, Net.pass_bwd hw _ _ h]
  | mom e f =>
    change (net lib).ins a = .mom (e.lower lib.floors) (f.lower lib.floors) at h
    refine Prod.ext (funext fun _ => (Net.rowVal_of_mom h _ _ _).symm) ?_
    simp only [Line.exec, E.observe]
    exact (Net.momW_mom _ _ hw h).symm
  | port q =>
    change (net lib).ins a = .row (lib.emit q) at h
    refine Prod.ext (funext fun i => ?_) (congrArg Prod.snd (Net.pass_row S.W S.w h)).symm
    change _ = (net lib).reW S.W S.w (.row a) i
    rw [Net.reW_row_row _ _ hw h i]
    simp only [Line.exec, E.observe, Net.reW, Net.ev, lib.eval]

/-- Every tile, named expression, cotangent, edge and moment, at *any* weights. -/
theorem pass_eq (a : p.Tag) : pass lib S a = observed lib S a := by
  induction ha : p.rank a using Nat.strong_induction_on generalizing a with
  | h k ih =>
    rw [pass]
    have hv : (fun b : p.Before (p.rank a) => pass lib S b.val) =
        fun b => observed lib S b.val :=
      funext fun b => ih _ (ha ▸ b.property) b.val rfl
    rw [hv]
    exact line_eq lib S a (p.code a) rfl

/-- Matrix gradient numerator (divide by n√n) or vector numerator
    (take i=j, divide by n). Sum *before* taking Adam moments. -/
def gradient (matrix : Bool) (k : p.Tile) (i j : Fin n) : ℝ :=
  ∑ x : p.Pos, ((p.grad matrix k x).1.value lib.floors (fun a => pass lib S a.val) S.w i) *
    ((p.grad matrix k x).2.value lib.floors (fun a => pass lib S a.val) S.w j)

lemma grad_eq (k : p.Tile) (i j : Fin n) :
    gradient lib S true k i j = (net lib).mOuterW S.W S.w k i j ∧
    gradient lib S false k i i = (net lib).vOuterW S.W S.w k i := by
  constructor <;> simp only [gradient, pass_eq, E.observe] <;> rfl

def cfg (p : Plan) (ε : ℝ) : AdamMlp.Cfg :=
  ⟨id,id,id,0,p.run.b1,p.run.b2,ε⟩

/-- Matrix and vector banks share the source site's clock. η is the
    normalized base rate; the matrix step alone divides it by √n. -/
def clock (p : Plan) (k : p.Tile) : Clock :=
  ⟨fun t => p.run.rate t, fun _ => (p.group k).decay⟩

def schedule (p : Plan) : Schedule p.Tile p.Tile := ⟨p.clock, p.clock⟩

private def storage (g : AdamCompile.Group) (u : Units) : AdamNet.Group :=
  ⟨⟨u.a, u.mult, u.lr, u.eps, u.wd⟩, g.σ, by exact_mod_cast g.pos⟩

private lemma storage_fits (g : AdamCompile.Group) (u : Units) :
    (storage g u).Fits u.h u.r := by
  simp only [storage, Powers.Fits, Units.mult, Units.lr, Units.eps, Units.wd]
  push_cast
  exact ⟨by ring, rfl, by ring, rfl⟩

/-- Only one bank is live at a site. Even the unused bank has to fit
    its own built-in divisor to transport the entire padded state. -/
def gauge (p : Plan) : Gauge p.Tile p.Tile where
  mat := fun k => storage (p.group k) (p.bank k true)
  vec := fun k => storage (p.group k) (p.bank k false)
  divisor := fun k => (p.bank k false).r

theorem gauge_fits (p : Plan) : p.gauge.Fits := by
  constructor
  · intro k
    simpa [bank, units, gauge] using storage_fits (p.group k) (p.bank k true)
  · intro k
    simpa [bank, units, gauge] using storage_fits (p.group k) (p.bank k false)

/-- At any replication, the coefficients used by rawStep are precisely
    the rendered storage constants times the checked width powers. -/
theorem rendered (k : p.Tile) (m : Bool) (n t : ℕ) :
    let G := if m then p.gauge.mat k else p.gauge.vec k
    let g := p.group k
    let u := p.bank k m
    G.lr n g.lr * (p.clock k).rate t = (g.lr0 : ℝ) * (n : ℝ) ^ (u.lr : ℝ) * p.run.rate t ∧
    G.eps n g.eps = (g.eps0 : ℝ) * (n : ℝ) ^ (u.eps : ℝ) ∧
    G.wd n ((p.clock k).decay t) = (g.wd0 : ℝ) * (n : ℝ) ^ (u.wd : ℝ) := by
  have hs : ((p.group k).σ : ℝ) ≠ 0 := by exact_mod_cast (p.group k).pos.ne'
  cases m <;> simp [gauge, storage, clock, AdamNet.Group.lr, AdamNet.Group.eps,
    AdamNet.Group.wd, AdamCompile.Group.lr, AdamCompile.Group.eps, AdamCompile.Group.decay, hs]

def update (t : ℕ) : p.Weights n where
  mat := fun k =>
    let g := p.group k
    let s := p.clock k
    adamW (p.cfg (g.eps / (n * Real.sqrt n))) (g.lr / Real.sqrt n * s.rate t) (s.keep g.lr t) t
      (fun i j => gradient lib S true k i j / (n * Real.sqrt n)) (S.mat k)
  vec := fun k =>
    let g := p.group k
    let s := p.clock k
    adamW (p.cfg (g.eps / n)) (g.lr * s.rate t) (s.keep g.lr t) t
      (fun i _ => gradient lib S false k i i / n) (S.vec k)

theorem update_eq (t : ℕ) : update lib S t = (net lib).stepW p.schedule t S := by
  have hm := fun k i j => (grad_eq lib S k i j).1
  have hv := fun k i => (grad_eq lib S k i i).2
  simp only [update, hm, hv]
  rfl

variable (W : p.Tile → Fin n → Fin n → ℝ) (v : p.Tile → Fin n → ℝ)

def train : ℕ → p.Weights n
  | 0 => ⟨fun k => matrixInit (W k), fun k => matrixInit fun i _ => (p.vstart k).getD (v k i)⟩
  | t+1 => update lib (train t) t

/-- Equality of weights AND both Adam moments after any finite number of steps. -/
theorem train_eq (t : ℕ) : train lib W v t = (net lib).runW p.schedule W v t := by
  induction t with
  | zero =>
    rw [train, Net.runW, Net.init]
    congr 1
    funext k
    congr 1
    funext i j
    unfold Net.initVec
    change _ = (match p.vstart k with | some c => fun _ => c | none => v k) i
    cases p.vstart k <;> rfl
  | succ t ih =>
    rw [train, Net.runW, ih]
    exact update_eq lib _ t

/-- Storage-scale weights and both histories, without assuming any
    extra gauge equations or restricting draws. -/
theorem raw_eq (hn : 0 < n) (t : ℕ) :
    (net lib).rawRun p.gauge p.schedule W v t = p.gauge.stored (train lib W v t) := by
  rw [train_eq, Net.gauge_transport _ _ _ _ _ hn p.gauge_fits]

/-- Every width and draw, all rows of the trained graph in Adam gauge,
    including transposed uses of matrices updated by earlier full passes. -/
theorem trained_eq (T t : ℕ) (Z : Idx ((net lib).nMat T) n → ℝ) (a : p.Tag) :
    (pass lib (train lib ((net lib).W0 T Z) ((net lib).g0 T Z) t) a).1 =
      (net lib).trainedW p.schedule T Z t (.row a) := by
  rw [train_eq, pass_eq]
  rfl

end TensorEngine.Core.AdamCompile.Plan

namespace TensorEngine.Core.AdamCompile.Stream

open Programs Programs.AdamNet
open Plan (net wf poly update pass_eq scale total back forward grad cot)

variable {b : Stream} {n : ℕ} (D : b.Windows)

abbrev Floors (b : Stream) := Fin b.layers.size → {ε : ℝ // 0 < ε}

/-- Open ports may be lowered per panel, but runtime RMS floors belong
    to sites, not panels. Literal floors still come from the layer. -/
structure Libraries (D : b.Windows) where
  floors : b.Floors
  get : ∀ t, (b.panel D t).Library
  shared : ∀ t, (get t).floors = floors

instance : CoeFun (Libraries D) (fun _ => ∀ t, (b.panel D t).Library) :=
  ⟨Libraries.get⟩

theorem Libraries.floor_eq (L : Libraries D) (t : b.Step) (i : Fin b.layers.size) :
    (b.panel D t).floor (L t).floors i = (b.panel D 0).floor L.floors i := by
  rw [L.shared]
  rfl

/-- All plan addresses, group constants and physical banks are shared.
    The actual forward, reverse and outer instructions are panel-specific. -/
def batches (L : Libraries D) :
    Batch b.header.steps (b.panel D 0).Tag (b.panel D 0).Tile (b.panel D 0).Tile where
  panel := fun t => net (p := b.panel D t) (L t)
  shared := fun _ => ⟨rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩
  wf := fun t => wf (L t)
  poly := fun t => poly (L t)

variable (L : Libraries D)
local notation "P" => b.panel D 0
local notation "B" => batches D L
local notation "step" => Batch.index b.header.steps

/-- The tiled interpreter calls update on **one** concrete panel. -/
def train (L : Libraries D) (W : (P).Tile → Fin n → Fin n → ℝ) (v : (P).Tile → Fin n → ℝ) :
    ℕ → (P).Weights n :=
  Nat.rec (Plan.train (L 0) W v 0) fun t S => update (p := b.panel D (step t)) (L (step t)) S t

theorem train_eq (W : (P).Tile → Fin n → Fin n → ℝ) (v : (P).Tile → Fin n → ℝ)
    (t : ℕ) : train D L W v t = (B).runW (P).schedule W v t := by
  induction t with
  | zero => exact Plan.train_eq (L 0) W v 0
  | succ t ih =>
    change update (p := b.panel D (step t)) (L (step t)) (train D L W v t) t = _
    rw [ih, Batch.runW]
    exact Plan.update_eq (p := b.panel D (step t)) (L (step t)) _ t

theorem raw_eq (W : (P).Tile → Fin n → Fin n → ℝ) (v : (P).Tile → Fin n → ℝ)
    (hn : 0 < n) (t : ℕ) :
    (B).rawRun (P).schedule W v (P).gauge t = (P).gauge.stored (train D L W v t) := by
  rw [Stream.train_eq, Batch.gauge_transport _ _ _ _ _ hn (P).gauge_fits]

def cells (Z : (B).Draw n) (t : ℕ) :=
  let N := (B).union
  Plan.pass (L (step t)) (train D L (N.W0 b.header.steps Z)
    (fun k => N.g0 b.header.steps Z (.inl k)) t)

theorem trained_eq (Z : (B).Draw n) (t : ℕ) (a : (P).Tag) :
    (cells D L Z t a).1 = (B).trainedW (P).schedule Z t (.row a) := by
  unfold cells
  erw [Stream.train_eq, pass_eq]
  rfl

theorem decoded {t : ℕ} (ht : t ≤ b.header.steps) (Z : (B).Draw n) (a : (P).Tag) (j : Fin n) :
    let N := (B).union
    let H := b.header.steps
    let s := Batch.clocks (P).schedule H
    (cells D L Z t a).1 j = N.decodeW s H t (.row (step t,a))
      (Programs.Outer.row Programs.Outer.ordM (N.kernelW s) (N.gvarsW s H Z) (2 * N.K H) le_rfl j) := by
  rw [Stream.trained_eq]
  exact ((B).decodeW_exec (P).schedule ht Z (.row a) j).symm

/-- This particular lookup, its embedding outer factor, and the token-mean
    CE cotangent read the same step and position. Repeated ids are allowed. -/
theorem examples (t : b.Step) (x : b.Pos)
    {i r : (P).Key} (hi : ((P).layer i).op = .lookup) (hr : ((P).layer r).op = .readout)
    (a u : (P).Col) :
    let p := b.panel D t
    let pair := b.sample D t x
    let last : p.Col := ⟨min (p.width r - 1) (p.cap - 1), by have := p.zero.isLt; omega⟩
    p.forward i x a = .row (scale (p.layer i).group.scale (total (p.fan i) fun j =>
      if j.val == pair.1 then .vec (i,j,a) else .lit 0)) ∧
    p.grad false (i,u,a) x = (if u.val == pair.1 && a.val < p.width i then
        (p.signal i x a, .lit (p.layer i).group.scale) else (.lit 0,.lit 0)) ∧
    p.cot r x a = scale (1 / (b.order.sequences * b.header.seq : Nat) : Rat)
      (.ce last a pair.2 fun j => ⟨(r,x,j,.aux p.zero), by
        change 2*r.val < p.back r
        unfold back
        have : r.val < p.layers.size := r.isLt
        omega⟩) := by
  intro p pair last
  have h : (p.layer i).op = .lookup := hi
  have h' : (p.layer r).op = .readout := hr
  have hy : p.run.targets.getD x.val 0 = pair.2 := by
    rw [Column.getD, dite_eq_left (show x.val < p.run.targets.size from x.isLt)]
    rfl
  constructor
  · unfold forward
    dsimp only
    split <;> first | rfl | rename_i he; simp [h] at he
  constructor
  · simp only [grad, h]
    rfl
  · simp only [cot, h', beq_self_eq_true, ↓reduceIte, hy]
    rfl

/-- The executed embedding gradient numerator sums every occurrence
    in the current global panel. No padding exclusion or frequency divisor. -/
theorem lookup_scatter (t : b.Step) (S : (P).Weights n) {i : (P).Key}
    (hi : ((P).layer i).op = .lookup) (u a : (P).Col) (ha : a.val < (P).width i) (j : Fin n) :
    Plan.gradient (L t) S false (i,u,a) j j =
      (∑ x : b.Pos, if u.val = (b.sample D t x).1 then
        (Plan.pass (L t) S (i,x,a,.cot)).1 j else 0) * ((P).layer i).group.scale := by
  let p := b.panel D t
  have h : (p.layer i).op = .lookup := hi
  have hw : a.val < p.width i := ha
  unfold Plan.gradient
  erw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun x _ => ?_
  have hx : p.run.ids[x] = (b.sample D t x).1 := rfl
  change ((p.grad false (i,u,a) x).1.value _ _ _ _) * ((p.grad false (i,u,a) x).2.value _ _ _ _) = _
  simp only [grad, h, hx, hw, decide_true, Bool.and_true, beq_iff_eq]
  split <;> simp only [Plan.signal, Plan.E.value, Rat.cast_zero, zero_mul]
  rfl

end TensorEngine.Core.AdamCompile.Stream
