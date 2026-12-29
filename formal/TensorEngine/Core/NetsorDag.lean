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

/-- Bounded continuous map of a row or moment: `rsqrt ε` is `x ↦ 1 / √(max x 0 + ε)`, for `ε > 0`. -/
inductive ScalarMap
  | rsqrt (ε : Rat) (pos : 0 < ε)
deriving BEq, DecidableEq, Repr

/-- A row's coordinate map over G-vars, initial vectors and base constants, through the catalogue's maps and VJPs;
    `seed` is the readout's backward Σ_r ℓ'_r(κy) u_r, `mom b` a moment register, `lit` a fixed constant. -/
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

variable {α : Type}
abbrev Answer (f : Expr → α) (x : Expr) := {v : α // v = f x}
variable {β : Type} [Subsingleton β]

/-- Sparse radix map for compiler keys, DAG memo entries and Gaussian leaves. -/
inductive Tree (α : Type)
  | empty
  | node (val : Option α) (children : Array (Tree α))

namespace Tree

variable {α : Type}

def kids (t : Array (Tree α)) : Vector (Tree α) 16 :=
  if h : t.size = 16 then ⟨t, h⟩ else Vector.replicate 16 .empty

@[simp] theorem kids_of (v : Vector (Tree α) 16) : kids v.toArray = v := by simp [kids]

def get (m : Tree α) (n : Nat) : Option α := match m with
  | .empty => none
  | .node a t => if n = 0 then a else (kids t)[n%16].get (n/16)
termination_by n
decreasing_by omega

def put (v : α) (m : Tree α) (n : Nat) : Tree α :=
  let (a,t) := match m with
    | .empty => (none, Vector.replicate 16 (Tree.empty : Tree α))
    | .node a t => (a,kids t)
  if n = 0 then .node (some v) t.toArray
  else .node a (t.set (n%16) (t[n%16].put v (n/16))).toArray
termination_by n
decreasing_by omega

theorem get_put (m : Tree α) (v : α) (i j : Nat) :
    (m.put v i).get j = if j = i then some v else m.get j := by
  induction i using Nat.strongRecOn generalizing m j with
  | ind i ih =>
    have go {m : Tree α} (hi : i ≠ 0) (he : i % 16 = j % 16) :
        (m.put v (i/16)).get (j/16) = if j = i then some v else m.get (j/16) := by
      rw [ih _ (show i/16 < i by omega)]
      by_cases h : j = i
      · simp [h]
      · simp [h, show j/16 ≠ i/16 by omega]
    cases m <;> rw [put] <;> by_cases hi : i = 0 <;> by_cases hj : j = 0 <;>
      by_cases he : i % 16 = j % 16 <;>
      simp only [get, hi, hj, he, kids_of, Vector.getElem_set, Vector.getElem_replicate, ↓reduceIte] <;>
      first | rw [go hi he] <;> simp [get] | simp [show j ≠ i by omega] <;> omega

variable {P Q : α → Prop}

structure All (P : α → Prop) (s : Tree α) : Prop where
  get_some : ∀ {k v}, s.get k = some v → P v

theorem All.empty : (Tree.empty : Tree α).All P := by
  constructor
  intro k v h
  simp [get] at h

theorem All.mono {m : Tree α} (h : m.All P) (f : ∀ a, P a → Q a) : m.All Q :=
  ⟨fun hv => f _ (h.get_some hv)⟩

theorem All.put {m : Tree α} (h : m.All P) {v : α} (hv : P v) (key : Nat) : (m.put v key).All P := by
  constructor
  intro i x hx
  rw [get_put] at hx
  split at hx
  · exact Option.some.inj hx ▸ hv
  · exact h.get_some hx

end Tree

abbrev Key := Expr × Nat × Nat

def payload : Expr → Nat
  | .g i | .v i | .mom i | .c i => i
  | .lit q | .map (.rsqrt q _) _ => (hash (q.num, q.den)).toNat
  | _ => 0

def keyHash (k : Key) := (hash (payload k.1, k.2)).toNat

abbrev Dict := Tree (List (Key × Nat))

def Dict.lookup (m : Dict) (k : Key) : Option Nat :=
  (((m.get (keyHash k)).getD []).find? fun p => decide (p.1 = k)).map Prod.snd

def Dict.insert (m : Dict) (k : Key) (n : Nat) : Dict :=
  m.put ((k,n) :: (m.get (keyHash k)).getD []) (keyHash k)

theorem Dict.insert_eq (m : Dict) (k j : Key) (n : Nat) :
    (m.insert k n).lookup j = if j = k then some n else m.lookup j := by
  by_cases h : j = k
  · simp [insert, lookup, Tree.get_put, h]
  · by_cases hh : keyHash j = keyHash k <;> simp [insert, lookup, Tree.get_put, h, hh, Ne.symm h]

def tag : Expr → Expr
  | .act k _ => .act k .seed
  | .map f _ => .map f .seed
  | .vjp k .. => .vjp k .seed .seed
  | .add .. => .add .seed .seed
  | .mul .. => .mul .seed .seed
  | e => e

def left : Expr → Option Expr
  | .act _ x | .map _ x | .vjp _ x _ | .add x _ | .mul x _ => some x
  | _ => none

def right : Expr → Option Expr
  | .vjp _ _ x | .add _ x | .mul _ x => some x
  | _ => none

def rebuild (k : Expr) (x y : Option Expr) : Expr := match k with
  | .act a _ => .act a (x.getD .seed)
  | .map f _ => .map f (x.getD .seed)
  | .vjp a .. => .vjp a (x.getD .seed) (y.getD .seed)
  | .add .. => .add (x.getD .seed) (y.getD .seed)
  | .mul .. => .mul (x.getD .seed) (y.getD .seed)
  | _ => k

theorem rebuild_eq (e : Expr) : rebuild (tag e) (left e) (right e) = e := by cases e <;> rfl

/-- Zero stands for an absent child. A positive code names the node's shallow
    constructor with its original payload and the codes of both children. -/
inductive Link (d : Dict) : Option Expr → Nat → Prop where
  | nil : Link d none 0
  | node {e : Expr} {i j k : Nat} :
    Link d (left e) i → Link d (right e) j → d.lookup (tag e, i, j) = some k → Link d (some e) (k+1)

def Dict.Ext (d f : Dict) : Prop := ∀ k n, d.lookup k = some n → f.lookup k = some n

theorem Dict.Ext.trans {d e f : Dict} (h : d.Ext e) (k : e.Ext f) : d.Ext f :=
  fun _ _ g => k _ _ (h _ _ g)

theorem Link.mono {d f : Dict} {e i} (h : Link d e i) (hdf : d.Ext f) : Link f e i := by
  induction h with
  | nil => exact .nil
  | node _ _ hk l r => exact .node l r (hdf _ _ hk)

theorem Link.unique {d : Dict} {e i j} (h : Link d e i) (g : Link d e j) : i = j := by
  induction h generalizing j with
  | nil => cases g <;> rfl
  | node _ _ hk l r =>
    cases g with
    | node a b c =>
      rw [← l a, ← r b, hk] at c
      rw [Option.some.inj c]

def Dict.Injective (d : Dict) : Prop := ∀ x y i, d.lookup x = some i → d.lookup y = some i → x = y

theorem Link.inj {d : Dict} {x y i} (h : Link d x i) (g : Link d y i) (hd : d.Injective) : x = y := by
  induction h generalizing y with
  | nil => cases g <;> rfl
  | @node e i j k _ _ hk l r =>
    cases g with
    | @node f a b _ u v w =>
      obtain ⟨he,h1,h2⟩ := (show tag e = tag f ∧ i = a ∧ j = b by simpa using hd _ _ _ hk w)
      subst a b
      exact congrArg some (by rw [← rebuild_eq e, he, l u, r v, rebuild_eq])

theorem Dict.insert_ext {d : Dict} {k : Key} (h : d.lookup k = none) (i : Nat) :
    d.Ext (d.insert k i) := by
  intro a b hab
  have ne : a ≠ k := by
    rintro rfl
    simp [hab] at h
  rwa [insert_eq, ite_eq_right ne]

structure Names where
  dict : Dict
  next : Nat
  injective : dict.Injective
  small : ∀ k i, dict.lookup k = some i → i < next
  memo : Tree (Expr × Nat)
  valid : memo.All fun p => Link dict (some p.1) p.2

def Names.empty : Names :=
  ⟨.empty, 0, by simp [Dict.Injective, Dict.lookup, Tree.get], by simp [Dict.lookup, Tree.get], .empty, .empty⟩

def Names.fresh (s : Names) (k : Key) (h : s.dict.lookup k = none) : Names where
  dict := s.dict.insert k s.next
  next := s.next + 1
  injective := by
    intro x y i hx hy
    simp only [Dict.insert_eq] at hx hy
    split at hx <;> split at hy
    · exact ‹x = k›.trans ‹y = k›.symm
    · obtain rfl := Option.some.inj hx
      exact False.elim (Nat.lt_irrefl _ (s.small _ _ hy))
    · obtain rfl := Option.some.inj hy
      exact False.elim (Nat.lt_irrefl _ (s.small _ _ hx))
    · exact s.injective _ _ _ hx hy
  small := by
    intro x i hx
    rw [Dict.insert_eq] at hx
    split at hx
    · exact Option.some.inj hx ▸ Nat.lt_succ_self _
    · exact Nat.lt_succ_of_lt (s.small _ _ hx)
  memo := s.memo
  valid := s.valid.mono fun _ hl => hl.mono (Dict.insert_ext h _)

abbrev Next (s : Names) (e : Expr) (β : Type) :=
  ∀ t : Names, s.dict.Ext t.dict → ∀ i, Link t.dict (some e) i → β

theorem Dict.Ext.refl (d : Dict) : d.Ext d := fun _ _ h => h

def Names.intern (s : Names) (e : Expr) (i j : Nat) (hi : Link s.dict (left e) i)
    (hj : Link s.dict (right e) j) (k : Next s e β) : β :=
  let key := (tag e, i, j)
  match h : s.dict.lookup key with
  | some n => k s (.refl _) (n+1) (.node hi hj h)
  | none =>
    let t := s.fresh key h
    have ext : s.dict.Ext t.dict := Dict.insert_ext h _
    k t ext (s.next+1) (.node (hi.mono ext) (hj.mono ext) (by
      change (s.dict.insert key s.next).lookup key = some _
      simp [Dict.insert_eq]))

def Names.save (s : Names) (e : Expr) (ptr i : Nat) (hi : Link s.dict (some e) i) : Names :=
  {s with memo := s.memo.put (e,i) ptr, valid := s.valid.put hi _}

def Names.cached (s : Names) (e : Expr) (k : Next s e β) (miss : Next s e β → β) : β :=
  withPtrAddr e (fun ptr =>
    let fill := fun _ : Unit => miss fun t ht i hi => k (t.save e ptr.toNat i hi) ht i hi
    match h : s.memo.get ptr.toNat with
    | none => fill ()
    | some (x, i) =>
      match withPtrEqDecEq x e (fun _ => inferInstance) with
      | isTrue hx => k s (.refl _) i (hx ▸ (show Link s.dict (some x) i from s.valid.get_some h))
      | isFalse _ => fill ()) (fun _ _ => Subsingleton.elim _ _)

/-- Intern each input node once. A hit in the structural table tests a shallow key:
    the child codes, not a fresh recursive comparison of the two subgraphs. -/
def name (e : Expr) (s : Names) (k : Next s e β) : β :=
  s.cached e k fun save =>
    match e with
    | .act op x =>
      name x s fun t ht i hi =>
        t.intern (.act op x) i 0 hi .nil fun u hu n h => save u (ht.trans hu) n h
    | .map op x =>
      name x s fun t ht i hi =>
        t.intern (.map op x) i 0 hi .nil fun u hu n h => save u (ht.trans hu) n h
    | .mul x y =>
      name x s fun t ht i hi => name y t fun u hu j hj =>
        u.intern (.mul x y) i j (hi.mono hu) hj fun v hv n h => save v ((ht.trans hu).trans hv) n h
    | .add x y =>
      name x s fun t ht i hi => name y t fun u hu j hj =>
        u.intern (.add x y) i j (hi.mono hu) hj fun v hv n h => save v ((ht.trans hu).trans hv) n h
    | .vjp op x y =>
      name x s fun t ht i hi => name y t fun u hu j hj =>
        u.intern (.vjp op x y) i j (hi.mono hu) hj fun v hv n h => save v ((ht.trans hu).trans hv) n h
    | .g i => s.intern (.g i) 0 0 .nil .nil save
    | .v i => s.intern (.v i) 0 0 .nil .nil save
    | .c i => s.intern (.c i) 0 0 .nil .nil save
    | .mom i => s.intern (.mom i) 0 0 .nil .nil save
    | .lit q => s.intern (.lit q) 0 0 .nil .nil save
    | .seed => s.intern .seed 0 0 .nil .nil save

def compareNodes (x y : Expr) (m : Names) (k : Decidable (x = y) → Names → β) : β :=
  name x m fun s _ i hi => name y s fun t ht j hj =>
    k (decidable_of_iff (i = j) (by
      constructor
      · rintro rfl
        exact Option.some.inj ((hi.mono ht).inj hj t.injective)
      · rintro rfl
        exact (hi.mono ht).unique hj)) t

def indexedEq : DecidableEq Expr := fun x y =>
  withPtrEqDecEq x y (fun _ => compareNodes x y .empty fun d _ => d)

structure Cache (f : Expr → α) where
  nodes : Tree (Σ x, Answer f x) := .empty
  comparisons : Names := .empty

variable {f : Expr → α}

/-- Addresses stay private to a fold. A cache entry includes a proof about its original expression.
    Even a collision or a different index layout cannot change the continuation's unique result. -/
def memo (e : Expr) (m : Cache f) (k : Answer f e → Cache f → β)
    (miss : (Answer f e → Cache f → β) → β) : β :=
  withPtrAddr e (fun ptr =>
    let key := ptr.toNat
    let fill := fun _ : Unit =>
      miss (fun a m' => k a {m' with nodes := m'.nodes.put ⟨e, a⟩ key})
    match m.nodes.get key with
    | none => fill ()
    | some ⟨x, a⟩ =>
      match withPtrEqDecEq x e (fun _ => inferInstance) with
      | isTrue h => k (h ▸ a) m
      | isFalse _ => fill ()) (fun _ _ => Subsingleton.elim _ _)

variable (z : α) (step : Expr → α → α → α)

/-- A multiplication rule may consult the common table of structural codes. -/
abbrev MulStep (step : Expr → α → α → α) (σ β : Type) :=
  ∀ (x y : Expr) (l r : α), σ → ({v // v = step (.mul x y) l r} → σ → β) → β

def direct {σ : Type} : MulStep step σ β := fun _ _ _ _ cs k => k ⟨_, rfl⟩ cs

/-- The state is threaded through both children, including asymmetric shared descendants. -/
def visit {σ : Type}
    (cache : ∀ x, σ → (Answer (Expr.fold z step) x → σ → β) → ((Answer (Expr.fold z step) x → σ → β) → β) → β)
    (mul : MulStep step σ β) (e : Expr) (m : σ) (k : Answer (Expr.fold z step) e → σ → β) : β :=
  cache e m k fun save =>
    match e with
    | .act op x => visit cache mul x m fun a s =>
      save ⟨step (.act op x) a.val z, by simp only [a.property, Expr.fold]⟩ s
    | .map op x => visit cache mul x m fun a s =>
      save ⟨step (.map op x) a.val z, by simp only [a.property, Expr.fold]⟩ s
    | .vjp op x y => visit cache mul x m fun a s => visit cache mul y s fun b t =>
      save ⟨step (.vjp op x y) a.val b.val, by simp only [a.property, b.property, Expr.fold]⟩ t
    | .add x y => visit cache mul x m fun a s => visit cache mul y s fun b t =>
      save ⟨step (.add x y) a.val b.val, by simp only [a.property, b.property, Expr.fold]⟩ t
    | .mul x y => visit cache mul x m fun a s => visit cache mul y s fun b t =>
      mul x y a.val b.val t fun v u =>
        save ⟨v.val, by simp only [v.property, a.property, b.property, Expr.fold]⟩ u
    | .g j => save ⟨step (.g j) z z, rfl⟩ m
    | .v i => save ⟨step (.v i) z z, rfl⟩ m
    | .c q => save ⟨step (.c q) z z, rfl⟩ m
    | .lit q => save ⟨step (.lit q) z z, rfl⟩ m
    | .mom j => save ⟨step (.mom j) z z, rfl⟩ m
    | .seed => save ⟨step .seed z z, rfl⟩ m

def run (e : Expr) : Answer (Expr.fold z step) e :=
  haveI : Subsingleton (Answer (Expr.fold z step) e) :=
    ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩
  visit z step memo (direct step) e {} (fun a _ => a)

variable {γ δ : Type} (get : γ → Expr) (emit : γ → α → δ)

def map (items : List γ) (m : Cache (Expr.fold z step))
    (k : {ys // ys = items.map fun x => emit x ((get x).fold z step)} → Cache (Expr.fold z step) → β) : β :=
  match items with
  | [] => k ⟨[], rfl⟩ m
  | x :: xs =>
    visit z step memo (direct step) (get x) m fun a s =>
      map xs s fun rest t =>
        k ⟨emit x a.val :: rest.val, by simp only [a.property, rest.property, List.map_cons]⟩ t

def batch (items : List γ) : {ys // ys = items.map fun x => emit x ((get x).fold z step)} :=
  haveI : Subsingleton {ys // ys = items.map fun x => emit x ((get x).fold z step)} :=
    ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩
  map z step get emit items {} fun a _ => a

/-- A single equality cache belongs to the whole traversal, not to an individual product. -/
def sqStep (step : Expr → α → α → Bool → α) (e : Expr) (l r : α) : α :=
  step e l r (match e with | .mul x y => decide (x = y) | _ => false)

def checkMul (step : Expr → α → α → Bool → α) :
    MulStep (sqStep step) (Cache (Expr.fold z (sqStep step))) β :=
  fun x y l r t k => compareNodes x y t.comparisons fun d cs =>
    k ⟨step (.mul x y) l r (@decide (x = y) d), by
      by_cases h : x = y <;> simp [sqStep, h]⟩ {t with comparisons := cs}

def checked (step : Expr → α → α → Bool → α) (e : Expr) : Answer (Expr.fold z (sqStep step)) e :=
  haveI : Subsingleton (Answer (Expr.fold z (sqStep step)) e) :=
    ⟨fun a b => Subtype.ext (a.property.trans b.property.symm)⟩
  visit z (sqStep step) memo (checkMul z step) e {} (fun a _ => a)

end Dag

def Expr.indexed {α : Type} (z : α) (step : Expr → α → α → α) (e : Expr) : α :=
  (Dag.run z step e).val

@[csimp] theorem Expr.fold_eq_indexed : @Expr.fold = @Expr.indexed := by
  funext α z step e
  exact (Dag.run z step e).property.symm

@[csimp] theorem Expr.eq_indexedEq : instDecidableEqExpr = Dag.indexedEq := by
  funext x y
  exact Subsingleton.elim _ _

def Expr.checkFold {α : Type} (z : α) (step : Expr → α → α → Bool → α) (e : Expr) : α :=
  e.fold z (Dag.sqStep step)

def Expr.indexedCheck {α : Type} (z : α) (step : Expr → α → α → Bool → α) (e : Expr) : α :=
  (Dag.checked z step e).val

@[csimp] theorem Expr.checkFold_eq_indexed : @Expr.checkFold = @Expr.indexedCheck := by
  funext α z step e
  exact (Dag.checked z step e).property.symm

def Expr.batch {α γ δ : Type} (z : α) (step : Expr → α → α → α) (get : γ → Expr) (emit : γ → α → δ)
    (items : List γ) : List δ := (Dag.batch z step get emit items).val

theorem Expr.batch_eq_map {α γ δ : Type} (z : α) (step : Expr → α → α → α) (get : γ → Expr)
    (emit : γ → α → δ) (items : List γ) :
    Expr.batch z step get emit items = items.map (fun x => emit x ((get x).fold z step)) :=
  (Dag.batch z step get emit items).property

end TensorEngine.Core.Netsor
