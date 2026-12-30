/- Compile Jacobian columns and pair with the incoming cotangent. The
   ordinary Valued reverse sweep is exactly this pairing (vjp_eq). This
   also specifies real input VJPs for the two constructors a term
   `evaluable` refuses may hold: closed powers and masked exponentials. -/
import TensorEngine.Proofs.Core.TermEval

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term

structure Jet where
  x : ℝ
  d : ℝ
  live : Bool := true

abbrev Values := Nat → Coord → Jet
variable (t : Valued) (E : Env ℝ) (D : Dir)

namespace Jet

/-- Keep the same partials, tie convention and stop as Valued.tstep.
    The values are parameters because closed powers and masked exps
    change the values subsequently read by ordinary instructions. -/
def diff (v : Values) (n : Nat) : Tensor ℝ :=
  let X := fun j c => (v j c).x
  let T := fun j c => (v j c).d
  match t.nd n with
  | .input i ls => fun c => D.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit _ => fun _ => 0
    | _ => fun c => D.leaf n (ls.map c)
  | .ein ls args => boxSum E.ext (t.summed ls args) fun c =>
    ((leaveOut args).map fun (a, os) => T a c * prodList (os.map (X · c))).sum
  | .co _ fn args => match Fn.ofName fn with
    | some f => fun c => (args.zipIdx.map fun (a, k) => f.partial k (args.map (X · c)) * T a c).sum
    | none => fun _ => 0
  | .red _ over a _ => match t.val n with
    | .how .sum => boxSum E.ext over (T a)
    | .how .mean => fun c => boxSum E.ext over (T a) c / Ops.Scalar.ofNat (Valued.count E.ext over)
    | .how .max => fun c => boxSum E.ext over (fun c' => T a c' * winners E.ext over (X a) c') c /
        boxSum E.ext over (winners E.ext over (X a)) c
    | _ => fun _ => 0
  | .move _ [(a, axes, act)] => readAt (t.pull E.ext n a axes act) (T a)
  | _ => fun _ => 0

def visibleMax (f : ℕ → Jet) : List ℕ → Option ℝ
  | [] => none
  | j :: js =>
    let m := visibleMax f js
    if (f j).live then some (m.elim (f j).x (max (f j).x)) else m

/-- A hole propagates through selection and subtraction, and contributes
    zero to exp and its differential. A stopped maximum reduces over
    visible keys only (zero shift on an empty set). -/
def extra (v : Values) (n : Nat) (c : Coord) (x d : ℝ) : Jet :=
  match t.nd n with
  | .masked => ⟨0,0,false⟩
  | .red _ over a _ =>
    if t.evaluable then ⟨x,d,true⟩ else
    match t.val n,over with
    | .how .max,[l] =>
      ⟨(visibleMax (fun i => v a (c.set l i)) (List.range (E.ext l))).getD 0,0,true⟩
    | _,_ => ⟨x,d,true⟩
  | .co _ "pow" [a,b] => if t.evaluable then ⟨x,d,true⟩ else ⟨(v a c).x ^ (v b c).x,0,true⟩
  | .co _ "where" [a,b,u] => ⟨x,d,if nonzero (v a c).x then (v b c).live else (v u c).live⟩
  | .co _ "sub" [a,_] => ⟨x,d,(v a c).live⟩
  | .co _ "exp" [a] => if (v a c).live then ⟨x,d,true⟩ else ⟨0,0,true⟩
  | _ => ⟨x,d,true⟩

def step (v : Values) (n : Nat) (c : Coord) :=
  extra t E v n c (t.step E (fun j z => (v j z).x) n c) (diff t E D v n c)

theorem congr (n : Nat) {v w : Values} (h : ∀ a ∈ (t.nd n).operands, v a = w a) :
    step t E D v n = step t E D w n := by
  have hv := t.step_congr E n (f := fun j z => (v j z).x) (g := fun j z => (w j z).x)
    (fun a ha => by rw [h a ha])
  have hd : diff t E D v n = diff t E D w n := by
    unfold diff
    dsimp only
    split <;> try rfl
    all_goals rename_i he; simp [he, Node.operands] at h
    · congr 1
      funext c
      congr 1
      refine List.map_congr_left fun x hx => ?_
      rw [h _ (Valued.mem_leaveOut hx).1]
      congr 2
      exact List.map_congr_left fun a ha => by rw [h a ((Valued.mem_leaveOut hx).2 a ha)]
    · split
      · funext c
        congr 1
        refine List.map_congr_left fun x hx => ?_
        rw [h _ (List.fst_mem_of_mem_zipIdx hx)]
        congr 2
        exact List.map_congr_left fun a ha => by rw [h a ha]
      · rfl
    · rw [h]
    · rw [h]
  funext c
  rw [step,step,hv,hd]
  unfold extra
  split <;> simp_all [Node.operands]

def standard (n : ℕ) (c : Coord) : Jet := ⟨t.v E n c,t.tangent E D n c,true⟩

def read : Values :=
  if t.evaluable then standard t E D else
    build (fun _ => ⟨0,0,true⟩) (step t E D) t.term.nodes.size

theorem fix (earlier : ∀ j < t.term.nodes.size, ∀ a ∈ (t.nd j).operands, a < j)
    {j : ℕ} (hj : j < t.term.nodes.size) :
    read t E D j = step t E D (read t E D) j := by
  rw [read]
  split
  · rename_i ht
    have hd : diff t E D (standard t E D) j = t.tstep E D (t.tangent E D) j := by
      unfold diff Valued.tstep
      cases t.nd j <;> rfl
    funext c
    rw [step,hd,← t.tangent_fix ht E D hj]
    change standard t E D j c = extra t E _ _ _ (t.step E (t.v E) j c) _
    rw [← t.v_fix ht E hj]
    have hn := (t.evaluable_node ht hj).1
    unfold extra
    split <;> first | rfl | simp_all [Valued.nodeOk,Fn.ofName,standard]
    all_goals exact ite_self _
  · refine build_eq _ _ _ ?_ hj
    intro m hm f g h
    exact congr t E D m (fun a ha => h a (earlier m hm a ha))

open Finset Valued
/-- The basis contraction recovers *the actual reverse sweep*, not
    just some linearization, even without differentiability assumptions. -/
theorem column (ht : t.evaluable) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) {n i : ℕ} {ls : List ℕ}
    (hn : n < t.term.nodes.size) (h : t.nd n = .input i ls) {c' : Coord}
    (hc : ∀ l ∈ ls, c' l < E.ext l) :
    t.vjpInput E dy i (ls.map c') = pair E.ext (t.labelsOf t.term.root) dy
      (fun c => (read t E (Dir.single i (ls.map c')) t.term.root c).d) := by
  rw [read,ite_eq_left ht]
  change _ = pair _ _ _ (t.tangent E (Dir.single i _) _)
  rw [← t.vjp_eq ht E hdy]
  symm
  unfold Valued.vjp
  rw [sum_eq_single n]
  · have hnd := (t.evaluable_node ht hn).2.2
    simp only [labelsOf, h, Node.labels] at hnd
    simp only [gradPair, h, Dir.single, true_and, pair]
    rw [boxSum_congr E.ext ls _ (g := fun c => if ls.map c = ls.map c' then t.vjpInput E dy i (ls.map c') else 0)
      fun c _ _ => by split_ifs with hx <;> simp [hx]]
    exact boxSum_indicator E.ext hnd hc _ _
  · intro m hm hne
    unfold gradPair
    split
    · next j ls' hm' =>
      have hji : j ≠ i := fun hji => hne (t.evaluable_inputsOnce ht m (mem_range.1 hm) n hn _ _ _ (hji ▸ hm') h)
      simp [Dir.single, hji, pair_zero_right]
    · split <;> simp [Dir.single, pair_zero_right]
    · rfl
  · simp [hn]

end Jet
end TensorEngine.Core.AdamCompile.Link
