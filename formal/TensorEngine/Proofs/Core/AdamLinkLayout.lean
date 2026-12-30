/- A common physical layout and local coordinates. A stable labelled
   coordinate is an arbitrary digit in one fixed panel of a growing row.
   Predicates and pointwise maps need not use any particular axis IDs. -/
import TensorEngine.Proofs.Core.AdamLinkAlgebra

noncomputable section
namespace TensorEngine.Core.AdamCompile.Link
open Term
open Programs.AdamNet.LocalHead (vec)

/-- All input entries and all cotangents, independently arbitrary. -/
structure Data where
  input : ℕ → List ℕ → ℝ
  dy : List ℕ → ℝ

/-- One growing row in the tensor, not just row zero of one example. -/
structure At (S : ℕ) where
  batches : ℕ
  rows : ℕ
  b : Fin batches
  i : Fin rows
  t : Fin S

variable {S : ℕ} (p : At S) (X : Data) (k : Kernel)

/-- Physical coordinate of a channel; score panels have layout B,Q,K,H. -/
def index (s : Shape) (t a : ℕ) : List ℕ :=
  match s with
  | .heads h d => [p.b,t,p.i.val*h+a/d,a%d]
  | .stream d => [p.b,t,p.i.val*d+a]
  | .scores h => [p.b,t,a/h,p.i.val*h+a%h]
  | .fixed _ => []

lemma oneSum (f : ℕ → ℝ) (n : ℕ) :
    (List.range n).foldl (fun s i => s + f i) 0 = ∑ j : Fin n, f j.val := by
  rw [foldl_add_range, zero_add, Fin.sum_univ_eq_sum_range]

lemma div_addr {d : ℕ} (hd : 0 < d) (i : ℕ) (c : Fin d) : (i*d+c.val)/d = i := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd, Nat.div_eq_of_lt c.isLt, zero_add]

lemma mod_addr (i : ℕ) {d : ℕ} (c : Fin d) : (i*d+c.val)%d = c.val := by
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt c.isLt]

lemma pack_lt {i h a d : ℕ} (hi : i < h) (ha : a < d) : i*d+a < h*d := by
  calc
    _ < i*d+d := by omega
    _ = (i+1)*d := (Nat.succ_mul ..).symm
    _ ≤ _ := Nat.mul_le_mul_right _ hi

def decode (s : Shape) (xs : List ℕ) : ℕ × ℕ :=
  match s,xs with
  | .stream d, [_,_,a] => (a/d,a%d)
  | .heads h d, [_,_,j,c] => (j/h,j%h*d+c)
  | .scores h, [_,_,k,j] => (j/h,k*h+j%h)
  | _, _ => (0,0)

lemma unindex {S : ℕ} (p : At S) {s : Shape} {a : ℕ} (ha : a < s.channels S)
    (hs : ∀ v, s ≠ .fixed v) (t : ℕ) :
    decode s (index p s t a) = (p.i.val,a) := by
  cases s with
  | fixed v => exact (hs v rfl).elim
  | stream d =>
    change a < d at ha
    exact Prod.ext (div_addr (by omega) _ ⟨_,ha⟩) (mod_addr _ ⟨_,ha⟩)
  | heads h d =>
    change a < h*d at ha
    have hh := Nat.pos_of_mul_pos_right (Nat.zero_lt_of_lt ha)
    have hd := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt ha)
    let j : Fin h := ⟨a/d,(Nat.div_lt_iff_lt_mul hd).mpr ha⟩
    change ((p.i.val*h+j.val)/h,(p.i.val*h+j.val)%h*d+a%d) = _
    rw [div_addr hh _ j,mod_addr _ j,Nat.mul_comm j.val,Nat.div_add_mod]
  | scores h =>
    change a < S*h at ha
    have hh := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt ha)
    let j : Fin h := ⟨_,Nat.mod_lt a hh⟩
    change ((p.i.val*h+j.val)/h,a/h*h+(p.i.val*h+j.val)%h) = _
    rw [div_addr hh _ j,mod_addr _ j,Nat.mul_comm (a/h),Nat.div_add_mod]

def ext (l : ℕ) :=
  match k.axes l with
  | .batch => p.batches
  | .time => S
  | .grow d => p.rows*d
  | .fixed d => d

def count (S : ℕ) : Axis → ℕ
  | .batch => 1
  | .time => S
  | .grow d | .fixed d => d

def offset : Axis → ℕ
  | .batch => p.b
  | .grow d => p.i.val*d
  | _ => 0

def Slice (V : Slot → ℝ) : Prop :=
  ∀ e t a, t < S → a < (k.shape e).channels S →
    V (e,t,a) = match e with
      | none => X.dy (index p (k.shape e) t a)
      | some b => X.input b.toNat (index p (k.shape e) t a)

structure Query (k : Kernel) (S : ℕ) where
  edge : Option Bool
  time : Fin S
  channel : ℕ
  valid : channel < (k.shape edge).channels S

variable {k} {q : Query k S}

/-- p is the row currently evaluated; target is the row perturbed. -/
structure World {k : Kernel} {S : ℕ} (q : Query k S) where
  p : At S
  b : Fin p.batches
  i : Fin p.rows
  data : Data
  v : Slot → ℝ
  agree : Slice p data k v

instance : Scope (World q) where
  read := World.v
  active w := decide (w.p.b = w.b ∧ w.p.i = w.i)

def World.target (w : World q) : At S := {w.p with b := w.b, i := w.i}
def World.dir (w : World q) : Dir :=
  Dir.single (match q.edge with | none => 2 | some b => b.toNat)
    (index w.target (k.shape q.edge) q.time q.channel)

def World.env (w : World q) (t : Valued) (ε τ : ℝ) : Term.Env ℝ :=
  ⟨ext w.p k,w.data.input,fun j _ => match t.val j with | .factor => τ | _ => ε, fun _ _ => 0⟩

abbrev Coords (q : Query k S) := World q → Coord
def Stable (C : Coords q) (l : ℕ) :=
  ∃ a : ℕ, a < count S (k.axes l) ∧ ∀ w, C w l = offset w.p (k.axes l) + a

def Aligned (C : Coords q) (ls : List ℕ) := ∀ l ∈ ls, Stable C l

variable {C : Coords q} {ls : List ℕ} {l : ℕ}

lemma Aligned.sub {us} (h : Aligned C ls) (hs : ∀ a ∈ us, a ∈ ls) :
    Aligned C us := fun a ha => h a (hs a ha)

lemma Stable.lt (h : Stable C l) (w : World q) : C w l < ext w.p k l := by
  obtain ⟨a,ha,he⟩ := h
  rw [he]
  unfold ext
  cases hax : k.axes l
  all_goals simp_all [count,offset]
  exact pack_lt w.p.i.isLt ha

lemma little (hl : k.small l) (p : At S) :
    ext p k l = count S (k.axes l) ∧ offset p (k.axes l) = 0 := by
  unfold Kernel.small at hl
  cases e : k.axes l <;> simp [e,ext,offset,count] at hl ⊢

lemma little_pos (q : Query k S) (hl : k.small l) : 0 < count S (k.axes l) := by
  unfold Kernel.small at hl
  cases e : k.axes l <;> simp [e,count] at hl ⊢
  · exact Fin.pos q.time
  · exact hl

lemma Stable.fixed (h : Stable C l) (hl : k.small l) :
    ∃ a, ∀ w, C w l = a := by
  obtain ⟨a,_,he⟩ := h
  exact ⟨a,fun w => by rw [he,(little hl _).2,zero_add]⟩

lemma Aligned.set (h : Aligned C ls) (hl : k.small l) {i : ℕ} (hi : i < count S (k.axes l)) :
    Aligned (fun w => (C w).set l i) (l :: ls) := by
  intro m hm
  by_cases e : m = l
  · subst m
    exact ⟨i,hi,fun w => by simp [(little hl w.p).2]⟩
  obtain ⟨a,ha,he⟩ := h m ((List.mem_cons.mp hm).resolve_left e)
  exact ⟨a,ha,fun w => by simp [Coord.set_apply,e,he]⟩

lemma panel {s : Shape} (hs : fits k s ls) (h : Aligned C ls) :
    ∃ t a, t < S ∧ a < s.channels S ∧ ∀ w, ls.map (C w) = index w.p s t a := by
  unfold fits at hs
  split at hs <;> simp only [decide_eq_true_eq,Bool.false_eq_true] at hs
  · rename_i d b t r
    obtain ⟨eb,et,er,hd⟩ := hs
    obtain ⟨z,hz,hb⟩ := h b (by simp)
    obtain ⟨u,hu,ht⟩ := h t (by simp)
    obtain ⟨a,ha,hr⟩ := h r (by simp)
    simp only [eb,et,er,count,offset,zero_add] at hz hb hu ht ha hr
    exact ⟨u,a,hu,ha,fun w => by simp [index,hb,ht,hr,show z = 0 by omega]⟩
  · rename_i H d b t r c
    obtain ⟨eb,et,er,ec,_,hd⟩ := hs
    obtain ⟨z,hz,hb⟩ := h b (by simp)
    obtain ⟨u,hu,ht⟩ := h t (by simp)
    obtain ⟨a,ha,hr⟩ := h r (by simp)
    obtain ⟨v,hv,hc⟩ := h c (by simp)
    simp only [eb,et,er,ec,count,offset,zero_add] at hz hb hu ht ha hr hv hc
    exact ⟨u,a*d+v,hu,pack_lt ha hv,fun w => by
      simp [index,hb,ht,hr,hc,show z = 0 by omega,
        show (a*d+v)/d = a from div_addr hd _ ⟨v,hv⟩,Nat.mod_eq_of_lt hv]⟩
  · rename_i H b t u r
    obtain ⟨eb,et,eu,er,hh⟩ := hs
    obtain ⟨z,hz,hb⟩ := h b (by simp)
    obtain ⟨x,hx,ht⟩ := h t (by simp)
    obtain ⟨a,ha,hr⟩ := h r (by simp)
    obtain ⟨v,hv,hc⟩ := h u (by simp)
    simp only [eb,et,er,eu,count,offset,zero_add] at hz hb hx ht ha hr hv hc
    exact ⟨x,v*H+a,hx,pack_lt hv ha,fun w => by
      simp [index,hb,ht,hr,hc,show z = 0 by omega,
        show (v*H+a)/H = v from div_addr hh _ ⟨a,ha⟩,Nat.mod_eq_of_lt ha]⟩

lemma input {b : Bool} (hs : fits k (k.shape (some b)) ls) (h : Aligned C ls) :
    Reg (fun w : World q =>
      ⟨w.data.input b.toNat (ls.map (C w)),w.dir.input b.toNat (ls.map (C w)),true⟩) := by
  obtain ⟨t,a,ht,ha,he⟩ := panel hs h
  refine ⟨⟨vec (some b,t,a),fun w => ?_⟩,⟨Programs.AdamNet.LocalHead.const
    (if q.edge = some b ∧ t = q.time.val ∧ a = q.channel then 1 else 0),fun w => ?_⟩,fun _ => rfl⟩
  · dsimp only
    rw [he]
    exact w.agree _ _ _ ht ha
  · dsimp only
    rw [he]
    have hn : ∀ v, k.shape (some b) ≠ .fixed v := by
      intro v hv
      rw [hv] at hs
      unfold fits at hs
      split at hs <;> contradiction
    have equiv (eq : q.edge = some b) :
        index w.p (k.shape (some b)) t a =
          index w.target (k.shape q.edge) q.time q.channel ↔
        (w.p.b = w.b ∧ w.p.i = w.i) ∧ t = q.time.val ∧ a = q.channel := by
      rw [eq]
      have hq := q.valid
      rw [eq] at hq
      constructor
      · intro same
        have hd := congrArg (decode (k.shape (some b))) same
        rw [unindex w.p ha hn,unindex w.target hq hn] at hd
        have hbt : (w.p.b.val,t) = (w.b.val,q.time.val) := by
          cases hsh : k.shape (some b) <;> simp [hsh,index,World.target] at same <;> first | exact (hn _ hsh).elim | exact Prod.ext same.1 same.2.1
        exact ⟨⟨Fin.ext (congrArg Prod.fst hbt),Fin.ext (congrArg Prod.fst hd)⟩,
          congrArg Prod.snd hbt,congrArg Prod.snd hd⟩
      · rintro ⟨⟨hb,hi⟩,rfl,rfl⟩
        simp [World.target,← hb,← hi]
    change (if decide (_ ∧ _) then (if _ then (1:ℝ) else 0) else 0) = w.dir.input _ _
    by_cases hq : q.edge = some b
    · have hh := equiv hq
      rw [hq] at hh
      simp [World.dir,Dir.single,hh,hq,ite_and]
    · cases hq' : q.edge <;> cases b <;> simp_all [World.dir,Dir.single]

end TensorEngine.Core.AdamCompile.Link
