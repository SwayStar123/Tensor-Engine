/- Shared-node folds for the row expressions of a NETSOR program. -/
namespace TensorEngine.Core.Netsor

/-- The entrywise maps with a limit rule: each is `Ops`' forward map and VJP. -/
inductive Kernel
  | relu | tanh | silu
deriving BEq, DecidableEq, Repr

def Kernel.ofName : String → Option Kernel
  | "relu" => some .relu
  | "tanh" => some .tanh
  | "silu" => some .silu
  | _ => none

/-- A coordinatewise map of a non-negative row or moment: `rsqrt ε` is `x ↦ 1 / √(max x 0 + ε)`, for `ε > 0` (bounded and continuous). -/
inductive ScalarMap
  | rsqrt (ε : Rat) (pos : 0 < ε)
deriving BEq, DecidableEq, Repr

/-- A row's coordinate map over G-vars, initial vectors and base constants, through the catalogue's maps and VJPs;
    `seed` is the readout's backward Σ_r ℓ'_r(κy) u_r. `mom b` is moment instruction `b`'s value, `lit` a fixed constant. -/
inductive Expr
  | g (j : Nat)
  | v (i : Nat)
  | c (p : Nat)
  | act (k : Kernel) (e : Expr)
  | vjp (k : Kernel) (dy x : Expr)
  | add (a b : Expr)
  | mul (a b : Expr)
  | seed
  | lit (q : Rat)
  | mom (b : Nat)
  | map (f : ScalarMap) (e : Expr)
deriving BEq, DecidableEq, Repr

/-- A fold reads the original node and the answers for its children, using `z` for absent children. -/
def Expr.fold {α : Type} (z : α) (step : Expr → α → α → α) : Expr → α
  | e@(.act _ x) | e@(.map _ x) => step e (x.fold z step) z
  | e@(.vjp _ x y) | e@(.add x y) | e@(.mul x y) => step e (x.fold z step) (y.fold z step)
  | e => step e z z

namespace Dag

/-- A sparse radix index. One path per address, at most one bit per machine-word bit.
    Correctness of a hit comes from the checked key and stored answer, not the index. -/
inductive Index (α : Type) where
  | empty
  | entry (key : Nat) (value : α)
  | branch (even odd : Index α)

variable {α : Type}

def Index.get (key : Nat) : Index α → Option α
  | .empty => none
  | .entry k v => if key == k then some v else none
  | .branch l r => if key % 2 == 0 then l.get (key / 2) else r.get (key / 2)

def Index.put (v : α) (fuel key : Nat) (m : Index α) : Index α :=
  match fuel, m with
  | 0, _ | _, .empty => .entry key v
  | n + 1, .entry k w =>
    if k == key then .entry key v
    else
      let old := Index.entry (k / 2) w
      let l := if k % 2 == 0 then old else .empty
      let r := if k % 2 == 0 then .empty else old
      if key % 2 == 0 then .branch (l.put v n (key / 2)) r else .branch l (r.put v n (key / 2))
  | n + 1, .branch l r =>
    if key % 2 == 0 then .branch (l.put v n (key / 2)) r else .branch l (r.put v n (key / 2))

abbrev Answer (f : Expr → α) (x : Expr) := {v : α // v = f x}
abbrev Cache (f : Expr → α) := Index (Σ x, Answer f x)

variable {β : Type} [Subsingleton β] {f : Expr → α}

/-- Addresses stay private to a fold. A cache entry includes a proof about its original expression.
    Even a collision or a different index layout cannot change the continuation's unique result. -/
def memo (e : Expr) (m : Cache f) (k : Answer f e → Cache f → β)
    (miss : (Answer f e → Cache f → β) → β) : β :=
  withPtrAddr e (fun ptr =>
    let key := ptr.toNat
    let fill := fun _ : Unit =>
      miss (fun a m' => k a (m'.put ⟨e, a⟩ System.Platform.numBits key))
    match m.get key with
    | none => fill ()
    | some ⟨x, a⟩ =>
      match withPtrEqDecEq x e (fun _ => inferInstance) with
      | isTrue h => k (h ▸ a) m
      | isFalse _ => fill ()) (fun _ _ => Subsingleton.elim _ _)

variable (z : α) (step : Expr → α → α → α)

/-- The state is threaded through both children, including asymmetric shared descendants. -/
def visit (e : Expr) (m : Cache (Expr.fold z step))
    (k : Answer (Expr.fold z step) e → Cache (Expr.fold z step) → β) : β :=
  memo e m k fun save =>
    match e with
    | .act op x => visit x m fun a s => save ⟨step (.act op x) a.val z, by rw [a.property]; rfl⟩ s
    | .map op x => visit x m fun a s => save ⟨step (.map op x) a.val z, by rw [a.property]; rfl⟩ s
    | .vjp op x y => visit x m fun a s => visit y s fun b t =>
      save ⟨step (.vjp op x y) a.val b.val, by rw [a.property, b.property]; rfl⟩ t
    | .add x y => visit x m fun a s => visit y s fun b t =>
      save ⟨step (.add x y) a.val b.val, by rw [a.property, b.property]; rfl⟩ t
    | .mul x y => visit x m fun a s => visit y s fun b t =>
      save ⟨step (.mul x y) a.val b.val, by rw [a.property, b.property]; rfl⟩ t
    | .g j => save ⟨step (.g j) z z, rfl⟩ m
    | .v i => save ⟨step (.v i) z z, rfl⟩ m
    | .c q => save ⟨step (.c q) z z, rfl⟩ m
    | .lit q => save ⟨step (.lit q) z z, rfl⟩ m
    | .mom j => save ⟨step (.mom j) z z, rfl⟩ m
    | .seed => save ⟨step .seed z z, rfl⟩ m

def run (e : Expr) : Answer (Expr.fold z step) e :=
  haveI : Subsingleton (Answer (Expr.fold z step) e) :=
    ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩
  visit z step e .empty (fun a _ => a)

end Dag

def Expr.indexed {α : Type} (z : α) (step : Expr → α → α → α) (e : Expr) : α :=
  (Dag.run z step e).val

@[csimp] theorem Expr.fold_eq_indexed : @Expr.fold = @Expr.indexed := by
  funext α z step e
  exact (Dag.run z step e).property.symm

namespace Dag

/-- Equality in compiler readback compares two sharing graphs. Memoize corresponding
    node pairs: sharing on just the left is not evidence that the right nodes agree. -/
abbrev Comparisons := Index (Index (Σ a : Expr, Σ b : Expr, Decidable (a = b)))

variable {β : Type} [Subsingleton β]

def compareAt (x y : Expr) (m : Comparisons) (k : Decidable (x = y) → Comparisons → β)
    (miss : (Decidable (x = y) → Comparisons → β) → β) : β :=
  withPtrAddr x (fun p => withPtrAddr y (fun q =>
    let row := (m.get p.toNat).getD .empty
    let fill := fun _ : Unit =>
      miss (fun h s =>
        let updated := ((s.get p.toNat).getD .empty).put ⟨x, y, h⟩ System.Platform.numBits q.toNat
        k h (s.put updated System.Platform.numBits p.toNat))
    match row.get q.toNat with
    | none => fill ()
    | some ⟨a, b, d⟩ =>
      match withPtrEqDecEq a x (fun _ => inferInstance), withPtrEqDecEq b y (fun _ => inferInstance) with
      | isTrue hx, isTrue hy => k (hx ▸ hy ▸ d) m
      | _, _ => fill ()) (fun _ _ => Subsingleton.elim _ _)) (fun _ _ => Subsingleton.elim _ _)

def compareNodes (x y : Expr) (m : Comparisons) (k : Decidable (x = y) → Comparisons → β) : β :=
  compareAt x y m k fun save =>
    match x, y with
    | .add a b, .add c d | .mul a b, .mul c d =>
      compareNodes a c m fun ac s =>
        compareNodes b d s fun bd t =>
          letI := ac
          letI := bd
          save (decidable_of_iff (a = c ∧ b = d) (by simp)) t
    | .vjp f a b, .vjp g c d =>
      compareNodes a c m fun ac s =>
        compareNodes b d s fun bd t =>
          letI := ac
          letI := bd
          save (decidable_of_iff (f = g ∧ a = c ∧ b = d) (by simp)) t
    | .act f a, .act g b | .map f a, .map g b =>
      compareNodes a b m fun ab s =>
        letI := ab
        save (decidable_of_iff (f = g ∧ a = b) (by simp)) s
    | _, _ => save inferInstance m

def indexedEq : DecidableEq Expr := fun x y =>
  withPtrEqDecEq x y (fun _ => compareNodes x y .empty fun d _ => d)

end Dag

@[csimp] theorem Expr.eq_indexedEq : instDecidableEqExpr = Dag.indexedEq := by
  funext x y
  exact Subsingleton.elim _ _

end TensorEngine.Core.Netsor
