/- Finite-width semantics of the tiled graph and a simulation, including the
   learned weights and both histories. No distribution or independence
   assumptions. Source evaluation is by the graph's producer/consumer order,
   with Ops.linear/linearT, not AdamNet.pass or a limit at initialization. -/
import TensorEngine.Proofs.Core.AdamCompile
import TensorEngine.Proofs.AdamNet.GaugeExec
import TensorEngine.Proofs.AdamNet.GaugeTransport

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
    have hm := fun k i j => (grad_eq lib ((net lib).runW p.schedule W v t) k i j).1
    have hv := fun k i => (grad_eq lib ((net lib).runW p.schedule W v t) k i i).2
    simp only [update, hm, hv]
    rfl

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
