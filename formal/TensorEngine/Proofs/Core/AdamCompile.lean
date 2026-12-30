/- Interpret the executable Adam compiler's typed rows in the actual all-degree
   AdamNet IR. Net.Reg (bounded gates) is intentionally NOT asserted. -/
import TensorEngine.Core.AdamCompileRows
import TensorEngine.Proofs.AdamNet.ProductRows
import TensorEngine.Proofs.AttentionLimit.Classes
import TensorEngine.Proofs.AttentionLimit.Softmax
import TensorEngine.Proofs.Coefficients.ActSups
import TensorEngine.Proofs.NormLimit.ScaleFn
import Mathlib.Tactic.DeriveFintype

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs Programs.AdamNet

deriving instance Fintype for Phase

namespace Plan

variable {p : Plan} {r : ℕ}

private lemma params (p : Plan) :
    0 ≤ p.run.b1 ∧ p.run.b1 < 1 ∧ 0 < p.run.b2 ∧ p.run.b2 < 1 ∧
    ∀ i : p.Key, 0 < (p.layer i).group.eps ∧ 0 < (p.layer i).floor := by
  have h := p.checked
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  refine ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, fun i => ?_⟩
  exact (h.2 i (by simp)).1.1

abbrev Row (p : Plan) := RE p.Tag p.Tile

def E.lower : p.E r → p.Row
  | .get a => .row a.val
  | .mom a => .scl (fun z : Fin 1 → ℝ => z 0) (fun _ => a.val) (.cst 1)
  | .vec k => .vpar k
  | .lit q => .cst q
  | .mul e f => e.lower.prod f.lower
  | .sum es => .sum fun j => (es j).lower
  | .silu e => .lip Ops.silu e.lower
  | .slope e => .lip (Ops.siluVjp 1) e.lower
  | .rms i e => .lip (NormNet.sN (p.layer i).floor) e.lower
  | .ce q a y m => .scl (fun u => Ops.causalSoftmaxRow q u a - if a.val = y then 1 else 0)
      (fun j => (m j).val) (.cst 1)

lemma E.reads (e : p.E r) : e.lower.Reads (fun a => p.rank a < r) := by
  induction e with
  | get a => exact a.property
  | mom a => exact ⟨fun _ => a.property, trivial⟩
  | vec | lit => trivial
  | mul _ _ he hf => exact ⟨he,hf⟩
  | sum _ ih => exact ih
  | silu _ he | slope _ he | rms _ _ he => exact he
  | ce _ _ _ m => exact ⟨fun j => (m j).property, trivial⟩

lemma E.poly (e : p.E r) : e.lower.Poly := by
  induction e with
  | get | vec | lit => trivial
  | mom => exact ⟨(GenX.plx_coord (0 : Fin 1)).pl, trivial⟩
  | mul _ _ he hf => exact he.prod hf
  | sum _ ih => exact ih
  | silu _ he =>
    exact ⟨⟨5/4, by norm_num, Coefficients.lip_of_deriv Coefficients.silu_sups.1
      Coefficients.silu_sups.2.1⟩, he⟩
  | slope _ he => exact ⟨⟨1/2, by norm_num, Coefficients.silu_sups.2.2⟩, he⟩
  | rms i _ he =>
    have h := ((params p).2.2.2.2 i).2
    exact ⟨NormNet.sN_lip (by exact_mod_cast h), he⟩
  | ce q a y m =>
    refine ⟨⟨2, 0, fun u v => ?_⟩, trivial⟩
    simp only [sub_sub_sub_cancel_right]
    exact AttnNet.softmaxRow_pl q a u v

/-- Slot for lane 5b. This is a *local* compiler contract: the two operands
    and the incoming gradient at arbitrary values, one fixed-channel panel
    each. No hypothesis about an executed activation or a training history.
    The separate pass simulation below uses value, not emit. -/
abbrev Panel (p : Plan) := p.Pos → p.Col → ℝ

structure Library (p : Plan) where
  value : (i : p.Key) → (k : String) → (p.layer i).op = .head k →
    Option Bool → (Bool → p.Panel) → p.Panel → p.Panel
  emit : ∀ {r}, p.Port r → p.Row
  reads : ∀ {r} (q : p.Port r), (emit q).Reads fun a => p.rank a < r
  poly : ∀ {r} (q : p.Port r), (emit q).Poly
  eval : ∀ {r} (q : p.Port r) (u m : p.Tag → ℝ) (w : p.Tile → ℝ),
    (emit q).eval u m w =
      value q.site q.kind q.bound q.edge (fun b x a => (q.input b x a).lower.eval u m w)
        (fun x a => (q.incoming x a).lower.eval u m w) q.pos q.channel

variable (lib : p.Library)

def Line.ins : p.Line r → Ins p.Tag p.Tile p.Tile
  | .row e => .row e.lower
  | .fwd k e => .fwd k e.lower
  | .bwd k e => .bwd k e.lower
  | .mom e f => .mom e.lower f.lower
  | .port q => .row (lib.emit q)

lemma Line.reads (l : p.Line r) : (l.ins lib).Reads fun a => p.rank a < r := by
  cases l with
  | row e | fwd _ e | bwd _ e => exact e.reads
  | mom e f => exact ⟨e.reads, f.reads⟩
  | port q => exact lib.reads q

lemma Line.poly (l : p.Line r) : (l.ins lib).Poly := by
  cases l with
  | row e | fwd _ e | bwd _ e => exact e.poly
  | mom e f => exact ⟨e.poly, f.poly⟩
  | port q => exact lib.poly q

def factors (p : Plan) (matrix : Bool) (k : p.Tile) : AdamNet.Outer p.Tag p.Tile :=
  ⟨p.run.ids.size, fun x => (p.grad matrix k x).1.lower, fun x => (p.grad matrix k x).2.lower⟩

def vstart (p : Plan) (k : p.Tile) : Option ℝ :=
  if (p.layer k.1).op == .rms then some (p.layer k.1).group.scale else none

/-- All unrolling is done by AdamNet, not the compiler. Matrix and vector
    banks have separate keys, even when indexed by the same triple. -/
def net (lib : p.Library) : Net p.Tag p.Tile p.Tile where
  N := AttnNet.Numbering.ofRank p.rank
  ins := fun a => (p.code a).ins lib
  mgrad := p.factors true
  vgrad := p.factors false
  vinit := p.vstart
  β₁ := p.run.b1
  β₂ := p.run.b2
  mlr := fun k => (p.layer k.1).group.lr
  meps := fun k => (p.layer k.1).group.eps
  vlr := fun k => (p.layer k.1).group.lr
  veps := fun k => (p.layer k.1).group.eps

theorem wf : (net lib).WF := fun a => (p.code a).reads lib

theorem poly : (net lib).Poly := by
  obtain ⟨a,b,c,d,h⟩ := params p
  have eps (k : p.Tile) : 0 < ((p.layer k.1).group.eps : ℝ) := by exact_mod_cast (h k.1).1
  exact ⟨by simpa [net] using a, by change (p.run.b1 : ℝ) < 1; exact_mod_cast b, by simpa [net] using c,
    by change (p.run.b2 : ℝ) < 1; exact_mod_cast d, eps, eps, fun t => (p.code t).poly lib,
    fun k x => ⟨(p.grad true k x).1.poly, (p.grad true k x).2.poly⟩,
    fun k x => ⟨(p.grad false k x).1.poly, (p.grad false k x).2.poly⟩⟩

end Plan

namespace Closed

private lemma noPort (b : Closed) (i : b.plan.Key) (k : String)
    (h : (b.plan.layer i).op = .head k) : False := by
  have h' := (List.find?_eq_none.mp b.linked) i (by simp)
  change ¬ (headKind (b.plan.layer i)).isSome = true at h'
  simp [headKind, h] at h'

/-- Standalone compiler success requires no hypothesis from the local-head lane. -/
def library (b : Closed) : b.plan.Library where
  value := fun i k h => (b.noPort i k h).elim
  emit := fun q => (b.noPort q.site q.kind q.bound).elim
  reads := fun q => (b.noPort q.site q.kind q.bound).elim
  poly := fun q => (b.noPort q.site q.kind q.bound).elim
  eval := fun q => (b.noPort q.site q.kind q.bound).elim

abbrev net (b : Closed) := Plan.net b.library

theorem regular (b : Closed) : b.net.WF ∧ b.net.Poly := ⟨Plan.wf _, Plan.poly _⟩

end Closed

end TensorEngine.Core.AdamCompile
