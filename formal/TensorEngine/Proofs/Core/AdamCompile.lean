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
    ∀ i : p.Key, 0 < (p.layer i).group.eps := by
  have h := p.checked
  simp only [ready, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  refine ⟨h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, fun i => ?_⟩
  exact (h.2 i (by simp)).1.1

abbrev Row (p : Plan) := RE p.Tag p.Tile

/-- One runtime scalar per site, shared across every pass, draw and width.
    Entries at literal sites are ignored, never used to override the wire. -/
abbrev Floors (p : Plan) := p.Key → {ε : ℝ // 0 < ε}

def floor (p : Plan) (δ : p.Floors) (i : p.Key) : ℝ :=
  match (p.layer i).floor with
  | .runtime => δ i
  | .fixed q _ => q

lemma floor_pos (p : Plan) (δ : p.Floors) (i : p.Key) : 0 < p.floor δ i := by
  unfold floor
  split
  · exact (δ i).property
  · rename_i q h _
    exact_mod_cast h

def E.lower (δ : p.Floors) : p.E r → p.Row
  | .get a => .row a.val
  | .mom a => .scl (fun z : Fin 1 → ℝ => z 0) (fun _ => a.val) (.cst 1)
  | .vec k => .vpar k
  | .lit q => .cst q
  | .mul e f => (e.lower δ).prod (f.lower δ)
  | .sum es => .sum fun j => (es j).lower δ
  | .silu e => .lip Ops.silu (e.lower δ)
  | .slope e => .lip (Ops.siluVjp 1) (e.lower δ)
  | .rms i e => .lip (NormNet.sN (p.floor δ i)) (e.lower δ)
  | .ce q a y m => .scl (fun u => Ops.causalSoftmaxRow q u a - if a.val = y then 1 else 0)
      (fun j => (m j).val) (.cst 1)

variable (δ : p.Floors)

lemma E.reads (e : p.E r) : (e.lower δ).Reads (fun a => p.rank a < r) := by
  induction e with
  | get a => exact a.property
  | mom a => exact ⟨fun _ => a.property, trivial⟩
  | vec | lit => trivial
  | mul _ _ he hf => exact ⟨he,hf⟩
  | sum _ ih => exact ih
  | silu _ he | slope _ he | rms _ _ he => exact he
  | ce _ _ _ m => exact ⟨fun j => (m j).property, trivial⟩

lemma E.poly (e : p.E r) : (e.lower δ).Poly := by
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
    exact ⟨NormNet.sN_lip (p.floor_pos δ i), he⟩
  | ce q a y m =>
    refine ⟨⟨2, 0, fun u v => ?_⟩, trivial⟩
    simp only [sub_sub_sub_cancel_right]
    exact AttnNet.softmaxRow_pl q a u v

/-- A wire may occur twice with different slot IDs. -/
def incidence (p : Plan) (i j : p.Key) (b : Bool) : List (p.Key × Bool) :=
  if i.val < j.val ∧ (p.layer j).parents[b.toNat]? = some i.val then [(j,b)] else []

private lemma record_eq {i j : p.Key} (b : Bool) {a : Adjacency p.layers} {xs : List (p.Key × Bool)}
    (h : a[i.val]? = some xs.toArray) :
    (record p.layers j b a)[i.val]? = some (xs ++ p.incidence i j b).toArray := by
  unfold record incidence layer
  cases he : p.layers[j].parents[b.toNat]? with
  | none => simp [h]
  | some k =>
    by_cases hk : k = i.val
    · subst k
      by_cases ht : i.val < j.val <;> simp [ht, h, Array.getElem?_modify]
    · by_cases ht : k < j.val <;> simp [ht, h, hk, Array.getElem?_modify]

/-- Cached reverse edges are exactly the slot-wise inverse image, in
    consumer order, not a set of op names or distinct operands. -/
theorem consumers_eq (p : Plan) (i : p.Key) :
    (p.consumers i).toList = (List.finRange p.layers.size).flatMap
      (fun j => p.incidence i j false ++ p.incidence i j true) := by
  let step := fun (a : Adjacency p.layers) j => record p.layers j true (record p.layers j false a)
  have aux (ks : List p.Key) :
      (ks.foldl step (Array.replicate p.layers.size #[]))[i.val]? =
        some (ks.flatMap fun j => p.incidence i j false ++ p.incidence i j true).toArray := by
    induction ks using List.reverseRecOn with
    | nil => simp [i.isLt]
    | append_singleton ks j ih =>
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil, List.flatMap_append]
      simpa only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_assoc] using
        record_eq (j := j) true (record_eq (j := j) false ih)
  unfold consumers
  rw [p.indexed, reverseEdges, Array.getD_eq_getD_getElem?, aux]
  simp

/-- At every environment the sparse cotangent sums precisely the actual
    edge values. In particular no contribution was discarded for x*x. -/
theorem cot_collect {i : p.Key} (h : (p.layer i).op ≠ .readout) (x : p.Pos) (a : p.Col)
    (u m : p.Tag → ℝ) (w : p.Tile → ℝ) :
    ((p.cot i x a).lower δ).eval u m w =
      ((p.consumers i).toList.map fun e => u (e.1,x,a,.edge e.2)).sum := by
  let us := p.consumers i
  have eq (k : Fin us.size) :
      ((p.contribution i us[k].1 us[k].2 x a).lower δ).eval u m w = u (us[k].1,x,a,.edge us[k].2) := by
    have mem : us[k] ∈ us.toList := Array.mem_toList_iff.mpr (Array.getElem_mem _)
    change us[k] ∈ (p.consumers i).toList at mem
    rw [consumers_eq] at mem
    obtain ⟨j,_,hj⟩ := List.mem_flatMap.mp mem
    have ok : i.val < us[k].1.val ∧ (p.layer us[k].1).parents[us[k].2.toNat]? = some i.val := by
      rcases List.mem_append.mp hj with hd|hd <;> unfold incidence at hd <;>
        split at hd <;> simp_all only [List.mem_singleton, List.not_mem_nil] <;> grind
    simp only [contribution, ok.1, ok.2, beq_self_eq_true, dite_eq_left, ite_eq_left]
    rfl
  have el : us.toList = List.ofFn (fun j : Fin us.size => us[j]) := by
    exact (congrArg Array.toList (Array.ofFn_getElem (xs := us))).symm.trans Array.toList_ofFn
  rw [cot, ite_eq_right (by simpa using h)]
  change (∑ k : Fin us.size, ((p.contribution i us[k].1 us[k].2 x a).lower δ).eval u m w) =
    (us.toList.map _).sum
  rw [el, List.map_ofFn, List.sum_ofFn]
  exact Finset.sum_congr rfl fun k _ => eq k

/-- Slot for lane 5b. This is a *local* compiler contract: the two operands
    and the incoming gradient at arbitrary values, one fixed-channel panel
    each. No hypothesis about an executed activation or a training history.
    The separate pass simulation below uses value, not emit. -/
abbrev Panel (p : Plan) := p.Pos → p.Col → ℝ

/-- Universally quantified in the execution and limit theorems. Runtime
    RMS sites use the same assignment in row code and outer gradients. -/
structure Library (p : Plan) where
  floors : p.Floors
  value : (i : p.Key) → (k : String) → (p.layer i).op = .head k →
    Option Bool → (Bool → p.Panel) → p.Panel → p.Panel
  emit : ∀ {r}, p.Port r → p.Row
  reads : ∀ {r} (q : p.Port r), (emit q).Reads fun a => p.rank a < r
  poly : ∀ {r} (q : p.Port r), (emit q).Poly
  eval : ∀ {r} (q : p.Port r) (u m : p.Tag → ℝ) (w : p.Tile → ℝ),
    (emit q).eval u m w =
      value q.site q.kind q.bound q.edge (fun b x a => ((q.input b x a).lower floors).eval u m w)
        (fun x a => ((q.incoming x a).lower floors).eval u m w) q.pos q.channel

variable (lib : p.Library)

def Line.ins : p.Line r → Ins p.Tag p.Tile p.Tile
  | .row e => .row (e.lower lib.floors)
  | .fwd k e => .fwd k (e.lower lib.floors)
  | .bwd k e => .bwd k (e.lower lib.floors)
  | .mom e f => .mom (e.lower lib.floors) (f.lower lib.floors)
  | .port q => .row (lib.emit q)

lemma Line.reads (l : p.Line r) : (l.ins lib).Reads fun a => p.rank a < r := by
  cases l with
  | row e | fwd _ e | bwd _ e => exact e.reads lib.floors
  | mom e f => exact ⟨e.reads lib.floors, f.reads lib.floors⟩
  | port q => exact lib.reads q

lemma Line.poly (l : p.Line r) : (l.ins lib).Poly := by
  cases l with
  | row e | fwd _ e | bwd _ e => exact e.poly lib.floors
  | mom e f => exact ⟨e.poly lib.floors, f.poly lib.floors⟩
  | port q => exact lib.poly q

def factors (p : Plan) (δ : p.Floors) (matrix : Bool) (k : p.Tile) : AdamNet.Outer p.Tag p.Tile :=
  ⟨p.run.ids.size, fun x => (p.grad matrix k x).1.lower δ, fun x => (p.grad matrix k x).2.lower δ⟩

def vstart (p : Plan) (k : p.Tile) : Option ℝ :=
  if (p.layer k.1).op == .rms then some (p.layer k.1).group.baseScale else none

/-- All unrolling is done by AdamNet, not the compiler. Matrix and vector
    banks have separate keys, even when indexed by the same triple. -/
def net (lib : p.Library) : Net p.Tag p.Tile p.Tile where
  N := AttnNet.Numbering.ofRank p.rank
  ins := fun a => (p.code a).ins lib
  mgrad := p.factors lib.floors true
  vgrad := p.factors lib.floors false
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
  have eps (k : p.Tile) : 0 < ((p.layer k.1).group.eps : ℝ) := by exact_mod_cast (h k.1)
  exact ⟨by simpa [net] using a, by change (p.run.b1 : ℝ) < 1; exact_mod_cast b, by simpa [net] using c,
    by change (p.run.b2 : ℝ) < 1; exact_mod_cast d, eps, eps, fun t => (p.code t).poly lib,
    fun k x => ⟨(p.grad true k x).1.poly lib.floors, (p.grad true k x).2.poly lib.floors⟩,
    fun k x => ⟨(p.grad false k x).1.poly lib.floors, (p.grad false k x).2.poly lib.floors⟩⟩

end Plan

namespace Closed

private lemma noPort (b : Closed) (i : b.plan.Key) (k : String)
    (h : (b.plan.layer i).op = .head k) : False := by
  have h' := (List.find?_eq_none.mp b.linked) i (by simp)
  change ¬ (headKind (b.plan.layer i)).isSome = true at h'
  simp [headKind, h] at h'

/-- Standalone compiler success requires no hypothesis from the local-head lane. -/
def library (b : Closed) (δ : b.plan.Floors) : b.plan.Library where
  floors := δ
  value := fun i k h => (b.noPort i k h).elim
  emit := fun q => (b.noPort q.site q.kind q.bound).elim
  reads := fun q => (b.noPort q.site q.kind q.bound).elim
  poly := fun q => (b.noPort q.site q.kind q.bound).elim
  eval := fun q => (b.noPort q.site q.kind q.bound).elim

abbrev net (b : Closed) (δ : b.plan.Floors) := Plan.net (b.library δ)

theorem regular (b : Closed) (δ : b.plan.Floors) : (b.net δ).WF ∧ (b.net δ).Poly := ⟨Plan.wf _, Plan.poly _⟩

end Closed

end TensorEngine.Core.AdamCompile
