/- A backward use of mul. Compose the actual valued-term VJP and the
   executed graph with the two rule-language readings. No credit decision. -/
import TensorEngine.Proofs.Core.AdamCompileExec
import TensorEngine.Proofs.AdamNet.ProductRule
import TensorEngine.Proofs.Core.TermEval

noncomputable section

namespace TensorEngine.Core.AdamCompile

open Programs Programs.AdamNet TensorEngine.Rules

private lemma point_nodes (v : Term.Valued) (h : point v "mul") :
    v.term.nodes = #[.input 0 [0,1,2], .input 1 [0,1,2], .co [0,1,2] "mul" [0,1]] ∧
    v.term.root = 2 := by
  unfold point at h
  split at h
  · next f hn =>
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    exact ⟨Array.toList_inj.mp (h.2 ▸ hn), h.1⟩
  · contradiction

private def coord (u x k : ℕ) := Term.Coord.put (fun _ => 0) [0,1,2] [u,x,k]

set_option maxRecDepth 4096 in
set_option maxHeartbeats 800000 in
private lemma point_vjp (v : Term.Valued) (h : point v "mul") (env : Term.Env ℝ)
    (dy : Term.Tensor ℝ) (u x k : ℕ) (b : Bool) :
    v.vjpInput env dy b.toNat [u,x,k] =
      Ops.mulElem (dy (coord u x k)) (env.input (!b).toNat [u,x,k]) := by
  obtain ⟨ns,hr⟩ := point_nodes v h
  rcases v with ⟨⟨ls, nodes, root, masks⟩, vals⟩
  dsimp only at ns hr
  subst nodes root
  cases b
  · change 0 + (0 + dy (coord u x k) * env.input 1 [u,x,k]) = _
    rw [zero_add, zero_add]
    rfl
  · change 0 + (0 + dy (coord u x k) * env.input 0 [u,x,k]) = _
    rw [zero_add, zero_add]
    rfl

namespace Plan.Gate

variable {p : Plan} {c : Cert.Cert} {i : p.Key} {n : ℕ}
    (g : p.Gate c i) (lib : p.Library) (S : p.Weights n)

/-- Flatten a channel panel back to the vt label order. -/
def panel (src : p.Pos → p.Col → p.Tag) (x k : ℕ) : ℝ :=
  if hx : x < p.run.ids.size then
    if ha : k % p.width i < p.cap then
      if hj : k / p.width i < n then
        (pass lib S (src ⟨x,hx⟩ ⟨k % p.width i,ha⟩)).1 ⟨k / p.width i,hj⟩
      else 0
    else 0
  else 0

def env : Term.Env ℝ where
  ext := fun l => if l == 0 then p.run.ids.size / p.run.seq else if l == 1 then p.run.seq else n * p.width i
  input := fun b xs => panel (i := i) lib S
    (fun x a => (p.up (i := i) (if b == 0 then g.left else g.right), x, a, .value))
    (xs.getD 1 0 + p.run.seq * xs.getD 0 0) (xs.getD 2 0)
  leaf := fun _ _ => 0
  draw := fun _ _ => 0

def dy (k : Term.Coord) : ℝ :=
  panel (i := i) lib S (fun x a => (i,x,a,.cot)) (k 1 + p.run.seq * k 0) (k 2)

variable (x : p.Pos) (a : p.Col) (ha : a.val < p.width i) (b : Bool) (j : Fin n)
include ha

private lemma panel_at (src : p.Pos → p.Col → p.Tag) :
    panel (i := i) lib S src x.val (p.width i * j.val + a.val) = (pass lib S (src x a)).1 j := by
  have hw : 0 < p.width i := Nat.zero_lt_of_lt ha
  simp [panel, Nat.mul_add_div hw, Nat.div_eq_of_lt ha, Nat.mod_eq_of_lt ha]

/-- At every width, the named edge is the product of precisely the selected
    rows. This is *before* adding contributions from other consumers. -/
theorem edge_eq :
    let pr := g.pair x a ha b
    (pass lib S (i,x,a,.edge b)).1 j =
      Ops.mulElem ((pass lib S pr.1).1 j) ((pass lib S pr.2).1 j) := by
  have hh : p.edge i x a b = .row (.mul (p.incoming i x a)
      (p.input (r := p.back i+2) i (by unfold back; omega) (!b) x a)) := by
    unfold edge
    dsimp only
    split <;> first | rfl | rename_i he; simp [g.site] at he
  rw [pass, code, hh]
  cases b <;> simp only [input, Bool.not_false, Bool.not_true, g.in0, g.in1,
    Line.exec, E.value, incoming, pair, Bool.false_eq_true, ↓reduceIte]

/-- The op's actual `Valued.vjpInput`, not a product inferred from its name.
    Batch-major token x, physical channel (j,a), on the two executed inputs. -/
theorem vjp :
    g.vt.vjpInput (g.env lib S) (dy (i := i) lib S) b.toNat
      [x.val / p.run.seq,x.val % p.run.seq,p.width i * j.val + a.val] = (pass lib S (i,x,a,.edge b)).1 j := by
  rw [point_vjp _ g.body, edge_eq g lib S x a ha b j]
  have hh (src : p.Pos → p.Col → p.Tag) :
      panel (i := i) lib S src (x.val % p.run.seq + p.run.seq * (x.val / p.run.seq))
        (p.width i * j.val + a.val) = (pass lib S (src x a)).1 j := by
    rw [Nat.mod_add_div]
    exact panel_at lib S x a ha j src
  cases b <;> simp only [dy, env, pair, Bool.not_false, Bool.not_true, Bool.toNat,
    Bool.false_eq_true, ↓reduceIte] <;> exact congrArg₂ Ops.mulElem (hh _) (hh _)

/-- Both actual generated readings and their entrywise order statements,
    for any ray multipliers applied to these trained rows. No GIA, no
    support premise; the eventual lower bound is iff joint support. -/
theorem readings (A : Finset String) (ray : String → ℝ) {t : ℕ} (ht : t ≤ p.run.steps)
    (d u v : Exp) (par : Option ParamScales) (factor : Option Exp) (assumptions : Assumptions)
    (s : Effects) :
    let left := g.pair x a ha false
    let right := g.pair x a ha true
    ∃ ml mr, (backward g.op [u,v] d par factor assumptions).run s = .ok ([some ml,some mr],s) ∧
      (net lib).ProductScale A ray p.run.steps t (.row left.1) (.row left.2) d v ml ∧
      (net lib).ProductScale A ray p.run.steps t (.row right.1) (.row right.2) d u mr :=
  Net.mul_backward_rule A ray (poly lib) (wf lib) ht
    (dy := .row (i,x,a,.cot)) (u := .row (g.pair x a ha true).2) (v := .row (g.pair x a ha false).2)
    trivial trivial trivial g.op g.kind d u v par factor assumptions s

/-- Directly on the executed n-scaled VJP, including training updates on
    transposed matrices. Both the single-entry and empirical modes. -/
theorem edge_limit {t : ℕ} (ht : t ≤ p.run.steps) :
    let N := net lib
    let T := p.run.steps
    let pr := g.pair x a ha b
    let F := fun (m : ℕ) (z : Idx (N.nMat T) m → ℝ) (j : Fin m) =>
      (pass lib (train lib (N.W0 T z) (N.g0 T z) t) (i,x,a,.edge b)).1 j ^ 2
    ∃ C : ℝ, RowStats (M := N.nMat T) F C ∧
      (0 < C ↔ ∃ ξ, N.productRow T t (.row pr.1) ξ ≠ 0 ∧ N.productRow T t (.row pr.2) ξ ≠ 0) := by
  intro N T pr F
  obtain ⟨_, hs, hp⟩ := Net.mul_backward_limit (poly lib) (wf lib) ht
    (dy := .row pr.1) (gate := .row pr.2) trivial trivial
  refine ⟨_, ?_, hp⟩
  have he (m : ℕ) (z : Idx (N.nMat T) m → ℝ) (j : Fin m) :
      F m z j = Ops.mulElem (N.trained T t (.row pr.1) z j) (N.trained T t (.row pr.2) z j) ^ 2 := by
    unfold F
    rw [edge_eq g lib _ x a ha b j]
    simp only [N, pr, trained_eq]
  rw [show F = _ from funext fun m => funext fun z => funext fun j => he m z j]
  exact hs

end Plan.Gate

end TensorEngine.Core.AdamCompile
