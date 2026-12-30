/- Link a local function to arbitrary operand and cotangent panels, as
   required by the graph compiler's Library. No extra regularity argument
   for its lowered input expressions. -/
import TensorEngine.Proofs.LocalHead.Head

noncomputable section

namespace TensorEngine.Programs.AdamNet.LocalHead

variable {I Tag Vec : Type}

/-- Template entries are formal vector variables, with no possible row or
    moment tag. For two inputs and an incoming signal use I = Option Bool × Pos × Col. -/
abbrev Template (I : Type) := Code (fun _ : Empty => False) I

namespace Template

def instantiate (x : I → RE Tag Vec) : RE Empty I → RE Tag Vec
  | .row i => i.elim
  | .vpar i => x i
  | .cst c => .cst c
  | .sum es => .sum fun j => instantiate x (es j)
  | .lip g e => .lip g (instantiate x e)
  | .bmul p e f => .bmul p (instantiate x e) (instantiate x f)
  | .vmul i e => (x i).prod (instantiate x e)
  | .scl σ ms e => .scl σ (fun j => (ms j).elim) (instantiate x e)

def emit (k : Template I) (x : I → RE Tag Vec) := instantiate x k.expr

def value (k : Template I) (x : I → ℝ) : ℝ := val ⟨Empty.elim, Empty.elim, x⟩ k

/-- All three link obligations, including agreement on arbitrary real
    environments, not just reachable ones or the initial distribution. -/
theorem link (k : Template I) {P : Tag → Prop} {x : I → RE Tag Vec}
    (hr : ∀ i, (x i).Reads P) (hp : ∀ i, (x i).Poly) :
    (k.emit x).Reads P ∧ (k.emit x).Poly ∧
    ∀ (u m : Tag → ℝ) (w : Vec → ℝ),
      (k.emit x).eval u m w = k.value (fun i => (x i).eval u m w) := by
  obtain ⟨e, he, hr0, hpl0⟩ := k
  change (instantiate x e).Reads P ∧ (instantiate x e).Poly ∧ ∀ u m w,
    (instantiate x e).eval u m w = e.eval Empty.elim Empty.elim (fun i => (x i).eval u m w)
  clear hr0 hpl0
  induction e with
  | row i => exact i.elim
  | vpar i => exact ⟨hr i, hp i, fun _ _ _ => rfl⟩
  | cst _ => exact ⟨trivial, trivial, fun _ _ _ => rfl⟩
  | sum es ih =>
    refine ⟨fun i => (ih i (he i)).1, fun i => (ih i (he i)).2.1, fun u m w => ?_⟩
    exact Finset.sum_congr rfl fun i _ => (ih i (he i)).2.2 u m w
  | lip g e ih =>
    obtain ⟨h, p, a⟩ := ih he.2
    exact ⟨h, ⟨he.1, p⟩, fun u m w => congrArg g (a u m w)⟩
  | bmul p e f ih jh =>
    obtain ⟨h, pe, a⟩ := ih he.2.1
    obtain ⟨h', pf, b⟩ := jh he.2.2
    exact ⟨⟨h, h'⟩, ⟨he.1, pe, pf⟩, fun u m w => by simp only [instantiate, RE.eval, a, b]⟩
  | vmul i e ih =>
    obtain ⟨h, p, a⟩ := ih he
    exact ⟨⟨hr i, h⟩, (hp i).prod p, fun u m w => by simp only [instantiate, RE.eval_prod, RE.eval, a]⟩
  | scl σ ms e ih =>
    obtain ⟨h, p, a⟩ := ih he.2
    refine ⟨⟨fun j => (ms j).elim, h⟩, ⟨he.1, p⟩, fun u m w => ?_⟩
    exact congrArg₂ (· * ·) (congrArg σ (funext fun j => (ms j).elim)) (a u m w)

end Template

variable {G S h : ℕ}

private def formals : Group G S h (Template (Port G × Fin S × Fin (h+h))) :=
  fun a p c => vec (a,p,c)

/-- Lower an entire head group on arbitrary raw RE operands. -/
def lower (b : Config h) (x : Group G S h (RE Tag Vec)) : Group G S h (RE Tag Vec) :=
  fun a p c => Template.emit (compile b formals a p c) fun i => x i.1 i.2.1 i.2.2

theorem lower_spec (b : Config h) (x : Group G S h (RE Tag Vec)) {P : Tag → Prop}
    (hr : ∀ a p c, (x a p c).Reads P) (hp : ∀ a p c, (x a p c).Poly)
    (a : Port G) (p : Fin S) (c : Fin (h+h)) :
    (lower b x a p c).Reads P ∧ (lower b x a p c).Poly ∧
    ∀ u m w, (lower b x a p c).eval u m w =
      execute b (fun j s d => (x j s d).eval u m w) a p c := by
  let y := fun i : Port G × Fin S × Fin (h+h) => x i.1 i.2.1 i.2.2
  have H := Template.link (compile b formals a p c) (x := y) (P := P)
    (fun _ => hr _ _ _) (fun _ => hp _ _ _)
  refine ⟨H.1, H.2.1, fun u m w => (H.2.2 u m w).trans ?_⟩
  let ρ := Env.mk (Tag := Empty) Empty.elim Empty.elim (fun i => (y i).eval u m w)
  exact congrArg (fun z : Group G S h ℝ => z a p c) (val_compile b ρ formals)

end TensorEngine.Programs.AdamNet.LocalHead
