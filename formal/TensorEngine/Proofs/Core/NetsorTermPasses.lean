/- `compile` is sound (`compile_sound`): its forward fold over the ops keeps each op's node invariant
   (`nodes_inv`) at the rows it reads, its backward fold over the ops up to the readout, in reverse, adds each op's
   inputs' cotangents (`sweep_inv`, `input_vjp`) to their gradient rows, each complete before its op is swept (an op
   reads only earlier ops). -/
import TensorEngine.Proofs.Core.NetsorInputs
import TensorEngine.Proofs.Core.NetsorProjection
import TensorEngine.Proofs.Core.NetsorTermBwd
import TensorEngine.Proofs.Core.NetsorPack

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Solver
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor labelOf)

/-! ### Folds -/

/-- A fold that succeeds keeps an invariant of what is left to fold, each step seeing the rest fold to the result. -/
theorem foldlM_rest_inv {ε α β : Type} (step : β → α → Except ε β) (P : List α → β → Prop) {F : β} :
    ∀ {l : List α} {b : β}, l.foldlM step b = .ok F → P l b →
      (∀ x rest b b', P (x :: rest) b → step b x = .ok b' → rest.foldlM step b' = .ok F → P rest b') → P [] F
  | [], b, h, h0, _ => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact h0
  | x :: rest, b, h, h0, hs => by
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨b', h1, h2⟩ := h
    exact foldlM_rest_inv step P h2 (hs x rest b b' h0 h1 h2) hs

/-- A fold that succeeds keeps a relation to its start that each step keeps. -/
theorem foldlM_rel {ε α β : Type} (step : β → α → Except ε β) (R : β → β → Prop) (hR : ∀ b, R b b)
    (htr : ∀ a b d, R a b → R b d → R a d) :
    ∀ {l : List α} {b F : β}, (∀ b x b', x ∈ l → step b x = .ok b' → R b b') → l.foldlM step b = .ok F → R b F
  | [], b, F, _, h => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact hR b
  | x :: rest, b, F, hs, h => by
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨b', h1, h2⟩ := h
    exact htr _ _ _ (hs b x b' List.mem_cons_self h1)
      (foldlM_rel step R hR htr (fun b x b' hx => hs b x b' (List.mem_cons_of_mem _ hx)) h2)

theorem zipIdx_drop {α : Type} {l : List α} {j : Nat} {x : α × Nat} {rest : List (α × Nat)}
    (h : l.zipIdx.drop j = x :: rest) : ∃ hj : j < l.length, x = (l[j], j) ∧ rest = l.zipIdx.drop (j + 1) := by
  have hj : j < l.zipIdx.length := by
    by_contra hc
    rw [List.drop_eq_nil_of_le (by omega)] at h
    cases h
  rw [List.drop_eq_getElem_cons hj] at h
  obtain ⟨rfl, rfl⟩ := List.cons.inj h
  refine ⟨by simpa using hj, ?_, rfl⟩
  simp

theorem take_reverse_cons {α : Type} {l : List α} {j : Nat} (hj : j ≤ l.length) {x : α} {rest : List α}
    (h : (l.take j).reverse = x :: rest) : ∃ i, j = i + 1 ∧ ∃ hi : i < l.length, x = l[i] ∧ rest = (l.take i).reverse := by
  cases j with
  | zero => simp at h
  | succ i =>
    have hi : i < l.length := by omega
    rw [List.take_add_one, List.getElem?_eq_getElem hi, Option.toList_some, List.reverse_append] at h
    obtain ⟨rfl, rfl⟩ := List.cons.inj h
    exact ⟨i, rfl, hi, rfl, rfl⟩

theorem lookup_prefix {β : Type} {l l' : List (String × β)} (h : l <+: l') {u : String} {e : β}
    (hl : l.lookup u = some e) : l'.lookup u = some e := by
  obtain ⟨r, rfl⟩ := h
  induction l with
  | nil => simp at hl
  | cons a l ih =>
    obtain ⟨k, b⟩ := a
    cases hk : u == k
    · simp only [List.lookup, List.cons_append, hk] at hl ⊢
      exact ih hl
    · simp only [List.lookup, List.cons_append, hk] at hl ⊢
      exact hl

theorem lookup_append_fresh {β : Type} {l : List (String × β)} {u : String} (hu : l.lookup u = none) (e : β) :
    (l ++ [(u, e)]).lookup u = some e := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨k, b⟩ := a
    cases hk : u == k
    · simp only [List.lookup, List.cons_append, hk] at hu ⊢
      exact ih hu
    · simp only [List.lookup, hk] at hu
      cases hu

theorem lookup_none {β : Type} {l : List (String × β)} {u : String} (h : u ∉ l.map (·.1)) : l.lookup u = none := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨k, b⟩ := a
    simp only [List.map_cons, List.mem_cons, not_or] at h
    have hk : (u == k) = false := by simpa using h.1
    simp [List.lookup, hk, ih h.2]

theorem lookup_mem_keys {β : Type} {l : List (String × β)} {u : String} {e : β} (h : l.lookup u = some e) :
    u ∈ l.map (·.1) := by
  by_contra hc
  rw [lookup_none hc] at h
  cases h

/-! ### Gradient rows -/

/-- A port's class at the node's (band, lane) labels. -/
def Port.cls (v : Port) (w : Nat × Nat) : Cls := match v with
  | .row e => .row w.2 e 0
  | .band es => .band w.2 es 0
  | .rows es => .rows w.1 w.2 es 0

/-- A port's shape: a row, a finite family or a band of rows. -/
def Port.kind : Port → Nat
  | .row _ => 0
  | .band _ => 1
  | .rows _ => 2

def Port.val (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) (r : Nat) : Port → ℝ
  | .row e => p.ev p.zeroVec μ W e i
  | .band es => n * p.ev p.zeroVec μ W (es.getD r (.lit 0)) i
  | .rows es => p.ev p.zeroVec μ W (es.getD r (.lit 0)) i

/-- A reader's cotangent at the width coordinate i or finite coordinate r. -/
def rowVal (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (l : Wires) (u : String)
    (i : Fin n) (r : Nat) : ℝ :=
  (l.lookup u).elim 0 (Port.val p μ W i r)

theorem Port.val_plus (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (i : Fin n) (r : Nat)
    {a : Option Port} {b total : Port} (hs : Port.plus a b = some total) :
    total.val p μ W i r = a.elim 0 (Port.val p μ W i r) + b.val p μ W i r := by
  rcases a with _ | (d | ds | ds)
  · obtain rfl := Option.some.inj hs
    simp [Option.elim]
  · cases b with
    | row e =>
      obtain rfl := Option.some.inj hs
      exact p.ev_add _ _ _ _ _
    | band _ | rows _ => contradiction
  · cases b with
    | row _ | rows _ => contradiction
    | band es =>
      simp only [Port.plus] at hs
      split at hs
      next he =>
        obtain rfl := Option.some.inj hs
        have hsize := beq_iff_eq.mp he
        by_cases hr : r < ds.size
        · have h' : r < es.size := hsize ▸ hr
          simp [Port.val, Option.elim, Array.getD_eq_getD_getElem?, hr, h', Prog.ev_add, mul_add]
        · have h' : ¬r < es.size := hsize ▸ hr
          simp [Port.val, Option.elim, Array.getD_eq_getD_getElem?, hr, h', Prog.ev_lit]
      · contradiction
  · cases b with
    | row _ | band _ => contradiction
    | rows es =>
      simp only [Port.plus] at hs
      split at hs
      next he =>
        obtain rfl := Option.some.inj hs
        have hsize := beq_iff_eq.mp he
        by_cases hr : r < ds.size
        · have h' : r < es.size := hsize ▸ hr
          simp [Port.val, Option.elim, Array.getD_eq_getD_getElem?, hr, h', Prog.ev_add]
        · have h' : ¬r < es.size := hsize ▸ hr
          simp [Port.val, Option.elim, Array.getD_eq_getD_getElem?, hr, h', Prog.ev_lit]
      · contradiction

theorem lookup_snoc_ne {β : Type} {l : List (String × β)} {u t : String} (hu : u ≠ t) (e : β) :
    (l ++ [(t, e)]).lookup u = l.lookup u := by
  induction l with
  | nil => simp [List.lookup, beq_eq_false_iff_ne.2 hu]
  | cons a l ih =>
    obtain ⟨k, b⟩ := a
    cases hk : u == k
    · simp only [List.lookup, List.cons_append, hk]
      exact ih
    · simp only [List.lookup, List.cons_append, hk]

theorem lookup_setGrad (bw : Wires) (t : String) (e : Port) (u : String) :
    (setGrad bw t e).lookup u = if u = t then some e else bw.lookup u := by
  unfold setGrad
  cases h : List.lookup t bw with
  | none =>
    split_ifs with hu
    · subst hu
      exact lookup_append_fresh h e
    · exact lookup_snoc_ne hu e
  | some d =>
    have key : ∀ l : Wires, (l.map fun (v, x) => (v, if v == t then e else x)).lookup u =
        (l.lookup u).map fun x => if u == t then e else x := by
      intro l
      induction l with
      | nil => rfl
      | cons a l ih =>
        obtain ⟨k, b⟩ := a
        cases hk : u == k
        · simp only [List.map_cons, List.lookup, hk]
          exact ih
        · simp only [List.map_cons, List.lookup, hk, Option.map_some]
          rw [beq_iff_eq.1 hk]
    rw [key]
    by_cases hu : u = t
    · subst hu
      simp [h]
    · simp [hu]

theorem rowVal_addGrad (p : Prog) (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (bw : Wires)
    (t : String) (e : Port) (u : String) (i : Fin n) (r : Nat) {total : Port}
    (hs : Port.plus (bw.lookup t) e = some total) :
    rowVal p μ W (setGrad bw t total) u i r = rowVal p μ W bw u i r + if u = t then e.val p μ W i r else 0 := by
  unfold rowVal
  rw [lookup_setGrad]
  split_ifs with hu
  · subst hu
    exact Port.val_plus _ _ _ _ _ hs
  · simp

inductive Contribution : Cls → Cot → Port → Prop
  | row (w w' : Nat) (e d : Expr) (x : ℚ) : Contribution (.row w e x) (.row w' d 0) (.row d)
  | band (o o' : Nat) (es ds : Array Expr) (x : ℚ) : Contribution (.band o es x) (.band o' ds 1) (.band ds)
  | rows (o w o' w' : Nat) (es ds : Array Expr) (x : ℚ) : Contribution (.rows o w es x) (.rows o' w' ds 0) (.rows ds)

theorem inputGrad_ok {C : Ctx} {cs : Array Cls} {cots : Array Cot} {bw bw' : Wires} {m : Nat}
    (h : inputGrad (m := Except Refusal) C cs cots bw m = .ok bw') :
    (bw' = bw ∧ ∀ k ls, C.t.nd m = .input k ls → (∀ f, cs.getD m default ≠ .sel f) → cots.getD m .zero = .zero) ∨
      ∃ k ls d u total, C.t.nd m = .input k ls ∧ Contribution (cs.getD m default) (cots.getD m .zero) d ∧
        C.g.ins[k]? = some u ∧ Port.plus (bw.lookup u) d = some total ∧ bw' = setGrad bw u total := by
  unfold inputGrad at h
  split at h
  swap
  · rename_i hn
    exact Or.inl ⟨((pure_ok_iff _ _).1 h).symm, fun k ls hnd => absurd hnd (hn k ls)⟩
  rename_i k ls hnd
  split at h
  swap
  · refuse h
  rename_i u hu
  split at h
  · exact Or.inl ⟨((pure_ok_iff _ _).1 h).symm, fun _ _ _ _ => by assumption⟩
  · rename_i f hf _
    exact Or.inl ⟨((pure_ok_iff _ _).1 h).symm, fun _ _ _ h' => absurd hf (h' _)⟩
  rotate_right
  · refuse h
  all_goals
    rename_i hd hcl
    dsimp only at h
    split at h
    swap
    · refuse h
    rename_i hx
    obtain rfl := beq_iff_eq.1 hx
    simp only [pure_bind] at h
    split at h
    swap
    · refuse h
    rename_i total hs
    refine Or.inr ⟨k,ls,_,u,total,hnd,?_,hu,hs,((pure_ok_iff _ _).1 h).symm⟩
    rw [hd,hcl]
    constructor

/-- A fold over the nodes that succeeds adds each step's increment. -/
theorem foldlM_range_sum {β : Type} (F : β → Nat → Except Refusal β) (V : β → ℝ) (d : Nat → ℝ) :
    ∀ {N : Nat} {b b' : β}, (∀ m < N, ∀ b b', F b m = .ok b' → V b' = V b + d m) →
      (List.range N).foldlM F b = .ok b' → V b' = V b + ∑ m ∈ Finset.range N, d m
  | 0, b, b', _, h => by
    simp only [List.range_zero, List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    simp
  | N + 1, b, b', hF, h => by
    rw [List.range_succ, List.foldlM_append, Time.bind_ok] at h
    obtain ⟨b1, h1, h2⟩ := h
    simp only [List.foldlM_cons, List.foldlM_nil] at h2
    rw [Time.bind_ok] at h2
    obtain ⟨b2, h3, h4⟩ := h2
    simp only [pure, Except.pure, Except.ok.injEq] at h4
    subst h4
    rw [hF N (by omega) b1 b2 h3, foldlM_range_sum F V d (fun m hm => hF m (by omega)) h1, Finset.sum_range_succ]
    ring

/-! ### Term cotangents -/

theorem foldl_addAt_zero : ∀ (L : List (Nat × Tensor ℝ)), (∀ x ∈ L, ∀ cc, x.2 cc = 0) → ∀ (T : Array (Tensor ℝ)),
    (∀ j cc, T.getD j (fun _ => 0) cc = 0) → ∀ j cc, (L.foldl (fun T x => Valued.addAt T x.1 x.2) T).getD j
      (fun _ => 0) cc = 0
  | [], _, T, hT => hT
  | x :: L, hL, T, hT => by
    refine foldl_addAt_zero L (fun y hy => hL y (List.mem_cons_of_mem _ hy)) _ fun j cc => ?_
    rw [Valued.addAt_getD]
    split_ifs
    · simp [hT j cc, hL x List.mem_cons_self cc]
    · exact hT j cc

/-- A zero output cotangent gives zero cotangents. -/
theorem cotangents_zero (t : Valued) (env : Env ℝ) {dy : Tensor ℝ} (hdy : ∀ cc, dy cc = 0) :
    ∀ j cc, (t.cotangents env dy).getD j (fun _ => 0) cc = 0 := by
  unfold Valued.cotangents Valued.cotangentsWith
  generalize List.range t.term.nodes.size = l
  induction l with
  | nil =>
    intro j cc
    simp only [List.foldr_nil, Array.getD_eq_getD_getElem?, Array.set!_eq_setIfInBounds, Array.getElem?_setIfInBounds,
      Array.getElem?_replicate]
    split_ifs <;> simp [hdy]
  | cons n l ih => exact foldl_addAt_zero _ (send_zero env _ n (ih n)) _ ih

theorem vjpInput_sum (t : Valued) (env : Env ℝ) (dy : Tensor ℝ) (k : Nat) (xs : List Nat) :
    t.vjpInput env dy k xs = ∑ m ∈ Finset.range t.term.nodes.size, match t.nd m with
      | .input j ls => if j = k then (t.cotangents env dy).getD m (fun _ => 0) (Coord.put (fun _ => 0) ls xs) else 0
      | _ => 0 := by
  unfold Valued.vjpInput
  rw [List.foldl_ext _ (fun acc m => acc + match t.nd m with
    | .input j ls => if j = k then (t.cotangents env dy).getD m (fun _ => 0) (Coord.put (fun _ => 0) ls xs) else 0
    | _ => 0) _ fun acc m _ => ?_, Term.foldl_add_range, zero_add]
  cases t.nd m <;> simp only [add_zero]
  split_ifs <;> simp

theorem list_sum_filter {α : Type} (l : List α) (P : α → Bool) (f : α → ℝ) :
    ((l.filter P).map f).sum = (l.map fun a => if P a then f a else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => by_cases h : P a <;> simp [h, ih]

theorem sum_ite_sum {s s' : Finset ℕ} (P : ℕ → Prop) [DecidablePred P] (X : ℕ → ℕ → ℝ) :
    ∑ k ∈ s, (if P k then ∑ m ∈ s', X k m else 0) = ∑ m ∈ s', ∑ k ∈ s, if P k then X k m else 0 := by
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs <;> simp

theorem sum_ite_eq' (s : Finset ℕ) (P : ℕ → Prop) [DecidablePred P] (j : ℕ) (A : ℕ → ℝ) :
    ∑ k ∈ s, (if P k then (if j = k then A k else 0) else 0) = if j ∈ s ∧ P j then A j else 0 := by
  rw [Finset.sum_congr rfl fun k _ => (show (if P k then (if j = k then A k else 0) else 0) =
    if j = k then (if P k then A k else 0) else 0 by split_ifs <;> simp_all), Finset.sum_ite_eq]
  split_ifs <;> simp_all

section Vjp

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- Node `m`'s share of op `g`'s VJP into `u` at width coordinate `i`: on an input node reading `u`, its cotangent. -/
def nodeVjp (g : GOp) (t : Valued) (u : String) (ρ : ℚ) (i r : ℕ) (m : Nat) : ℝ := match t.nd m with
  | .input k ls => if g.ins[k]? = some u then (t.cotangents (envOf c p μ y W g t) (dyOf c p μ y W g t ρ)).getD m
      (fun _ => 0) (Coord.put (fun _ => 0) ls (ls.map fun l => if axAt c g t l = some Ax.width then i else if axAt c g t l = some Ax.band then r else 0)) else 0
  | _ => 0

variable {c p μ y W}

/-- Op `g`'s VJP into `u` is the sum of its nodes' shares. -/
theorem vjpOf_nodes {g : GOp} {t : Valued} (ht : termOf g = some t) (hev : t.evaluable = true) (u : String) (ρ : ℚ)
    (i r : ℕ) : vjpOf c p μ y W g u ρ i r = ∑ m ∈ Finset.range t.term.nodes.size, nodeVjp c p μ y W g t u ρ i r m := by
  unfold vjpOf
  rw [ht]
  dsimp only
  rw [list_sum_filter, list_sum_range]
  simp only [vjpInput_sum]
  rw [sum_ite_sum]
  refine Finset.sum_congr rfl fun m hm => ?_
  unfold nodeVjp
  cases hnd : t.nd m with
  | input j ls =>
    simp only
    rw [sum_ite_eq', inLabels_eq hev (Finset.mem_range.1 hm) hnd]
    by_cases hj : j < g.ins.length <;> simp [hj]
  | _ => simp

end Vjp

/-! ### The forward step -/

/-- Even a stationary position cannot be silently reduced as if it were a singleton
    by a width instruction. This covers a joint position/width mean as well as a sum. -/
theorem position_reduction {t : Valued} {ls over : List ℕ} {a l : ℕ} {b : Bool}
    (h : TensorEngine.Core.Term.Node.red ls over a b ∈ t.term.nodes)
    (hl : l ∈ over) (hp : (TensorEngine.Core.Term.labelOf t.term l).sort = .position) :
    localReductions t = false := by
  apply Bool.eq_false_iff.mpr
  intro hd
  obtain ⟨i, hi, he⟩ := Array.mem_iff_getElem.mp h
  have ha := Array.all_eq_true.mp hd i hi
  rw [he] at ha
  have hu := List.all_eq_true.mp ha l hl
  simp [hp] at hu
  contradiction

/-- One forward step `f` to `f'` of op `g` (index `j`): it is guarded and reads only earlier ops; it is the readout's
    zero bias (`f` unchanged), or its term's nodes compile to `cs` with a row root (a forward row) or a readout root (the
    readout, its fields agreeing). -/
def FwdStep (c : Cert) (p : Prog) (D : String) (f f' : Fwd) (g : GOp) (j : Nat) : Prop :=
  Guarded g ∧ (∀ u ∈ g.ins, produced c u = true → ((c.ops.take j).any (·.out == u)) = true) ∧
  ((∃ r o k e, f.readout = some (r, o, k, e) ∧ (termOf g).any (fun t => Valued.addsLeaf t (axOf c g D t)) = true ∧
      g.ins = [o] ∧ Protocol.str g.fields "law" "-" = "zero" ∧ g.factor = none ∧
      (g.loss = true → ∃ q, g.param = some q ∧ p.rbias = some q) ∧ f' = f) ∨
    ∃ t cs, termOf g = some t ∧ (t.evaluable = true ∧ localReductions t = true) ∧
      (g.factor = some none → (weights t).bind (·[t.term.root]?) = some 0) ∧
      (ctxOf c g t D).nodes (Entries.lookup p) f.fw = .ok cs ∧
      (∀ a < cs.size, ∀ f0, cs.getD a default = .sel f0 →
        (t.labelsOf t.term.root).any (axOf c g D t · == some .fixed) = false) ∧
      (∀ r o k e, f.readout = some (r, o, k, e) → o ∉ g.ins) ∧ f'.cls = f.cls ++ [(g.out, cs)] ∧
      ((∃ w : Nat × Nat, ∃ e : Port, cs.getD t.term.root default = e.cls w ∧ f'.fw = f.fw ++ [(g.out, e)] ∧ f'.readout = f.readout) ∨
        ∃ o k e q u₀, cs.getD t.term.root default = .ro o k e 0 ∧ f.readout = none ∧ g.param = some q ∧
          size c g "pin" = .ok 1 ∧ size c g "pout" = .ok 0 ∧
          gauge c g q = .ok readoutGauge ∧ g.ins = [u₀] ∧ f.fw.lookup u₀ = some (.row e) ∧ idxIn p.params q = .ok k ∧
          f'.fw = f.fw ∧ f'.readout = some (j, g.out, k, e)))

theorem toOption_some {α : Type} {x : Except Refusal α} {a : α} (h : x.toOption = some a) : x = .ok a := by
  cases x <;> simp_all [Except.toOption]

theorem throw_bind {α β : Type} (e : Refusal) (k : α → Except Refusal β) :
    (throw e >>= k : Except Refusal β) = throw e := rfl

theorem ite_throw {α : Type} {c : Prop} [Decidable c] {e : Refusal} {b : Except Refusal α} {x : α}
    (h : (if c then throw e else b) = .ok x) : ¬c ∧ b = .ok x := by
  split_ifs at h with hc
  exact ⟨hc, h⟩

theorem fwdOp_ok {c : Cert} {p : Prog} {D : String} {f f' : Fwd} {g : GOp} {j : Nat}
    (h : fwdOp (Entries.lookup p) c D f (g, j) = .ok f') : FwdStep c p D f f' g j := by
  unfold fwdOp fwdWith at h
  dsimp only at h
  simp only [throw_bind] at h
  obtain ⟨h1, h⟩ := ite_throw h
  obtain ⟨h2, h⟩ := ite_throw h
  obtain ⟨h3, h⟩ := ite_throw h
  have hgd : Guarded g := by
    simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at h1
    obtain ⟨⟨hm, hsp⟩, hu⟩ := h1
    refine ⟨hm, hsp, hu, fun b hb => ?_⟩
    simp only [List.any_eq_true, not_exists, not_and] at h2
    simpa using h2 b hb
  have htopo : ∀ u ∈ g.ins, produced c u = true → ((c.ops.take j).any (·.out == u)) = true := fun u hu hp => by
    by_contra hc
    exact h3 (List.any_eq_true.2 ⟨u, hu, by simpa [hp] using hc⟩)
  refine ⟨hgd, htopo, ?_⟩
  by_cases hz : (f.readout.any fun x => g.ins.contains x.2.1) = true
  · rw [if_pos hz] at h
    obtain ⟨h4, h⟩ := ite_throw h
    obtain ⟨h5, h⟩ := ite_throw h
    obtain ⟨h6, h⟩ := ite_throw h
    obtain ⟨hf, hlink⟩ : f' = f ∧ (g.loss = true → ∃ q, g.param = some q ∧ p.rbias = some q) := by
      by_cases hl : g.loss = true
      · rw [if_pos hl] at h
        cases hq : g.param with
        | none =>
          rw [hq] at h
          refuse h
        | some q =>
          rw [hq, Time.bind_ok] at h
          obtain ⟨-, -, h⟩ := h
          by_cases hr : p.rbias = some q
          · simp only [Entries.lookup, hr, beq_self_eq_true, ite_true, pure_bind, pure_ok_iff] at h
            exact ⟨h.symm, fun _ => ⟨q, rfl, hr⟩⟩
          · have hr' : (p.rbias == some q) = false := by simpa using hr
            simp only [Entries.lookup, hr', Bool.false_eq_true, ite_false] at h
            refuse h
      · rw [if_neg hl] at h
        exact ⟨((pure_ok_iff _ _).1 h).symm, fun h' => absurd h' hl⟩
    cases hro : f.readout with
    | none => simp [hro] at hz
    | some x =>
      obtain ⟨r, o, k, e⟩ := x
      simp only [hro, Option.any_some, Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at h4
      simp only [bne_iff_ne, ne_eq, not_not] at h5
      exact Or.inl ⟨r, o, k, e, rfl, by simpa using h4.1, h4.2, h5, by simpa using h6, hlink, hf⟩
  rw [if_neg hz] at h
  right
  cases ht : termOf g with
  | none =>
    simp only [ht] at h
    refuse h
  | some t =>
  simp only [ht] at h
  obtain ⟨h4, h⟩ := ite_throw h
  obtain ⟨hloc, h⟩ := ite_throw h
  obtain ⟨h5, h⟩ := ite_throw h
  rw [Time.bind_ok] at h
  obtain ⟨cs, hcs, h⟩ := h
  obtain ⟨h6, h⟩ := ite_throw h
  have hfree : ∀ r o k e, f.readout = some (r, o, k, e) → o ∉ g.ins := fun r o k e hro hc => by
    simp [hro, hc] at hz
  refine ⟨t, cs, rfl, ⟨by simpa using h4, by simpa using hloc⟩, fun hf => by simpa [hf] using h5, hcs, fun a ha f0 hs => ?_,
    hfree, ?_⟩
  · simp only [Bool.and_eq_true, not_and] at h6
    rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem ha, Option.getD_some] at hs
    simpa using h6 (Array.any_eq_true.2 ⟨a, ha, by simp [hs]⟩)
  rcases hroot : cs.getD t.term.root default with ⟨w, e, x⟩ | ⟨e, x⟩ | _ | f0 | ⟨o, k, e, x⟩ | ⟨w, es, x⟩ |
    ⟨o, w, es, x⟩
  all_goals simp only [hroot] at h
  · obtain ⟨h7, h⟩ := ite_throw h
    simp only [pure_ok_iff] at h
    subst h
    simp only [bne_iff_ne, ne_eq, not_not] at h7
    subst h7
    exact ⟨rfl, Or.inl ⟨(0, w), .row e, rfl, rfl, rfl⟩⟩
  rotate_right
  · obtain ⟨h7, h⟩ := ite_throw h
    simp only [pure_ok_iff] at h
    subst h
    simp only [bne_iff_ne, ne_eq, not_not] at h7
    subst h7
    exact ⟨rfl, Or.inl ⟨(o, w), .rows es, rfl, rfl, rfl⟩⟩
  rotate_right
  · obtain ⟨h7, h⟩ := ite_throw h
    simp only [pure_ok_iff] at h
    subst h
    simp only [bne_iff_ne, ne_eq, not_not] at h7
    subst h7
    exact ⟨rfl, Or.inl ⟨(0, w), .band es, rfl, rfl, rfl⟩⟩
  · refuse h
  · refuse h
  · refuse h
  obtain ⟨h7, h⟩ := ite_throw h
  obtain ⟨h8, h⟩ := ite_throw h
  cases hq : g.param with
  | none =>
    simp only [hq] at h
    refuse h
  | some q =>
  simp only [hq] at h
  obtain ⟨h9, h⟩ := ite_throw h
  obtain ⟨h10, h⟩ := ite_throw h
  rw [Time.bind_ok] at h
  obtain ⟨k', hk', h⟩ := h
  obtain ⟨h11, h⟩ := ite_throw h
  simp only [pure_ok_iff] at h
  subst h
  simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not] at h9 h10
  simp only [bne_iff_ne, ne_eq, not_not] at h7 h11
  subst h7 h11
  obtain ⟨u₀, hu₀⟩ := List.length_eq_one_iff.1 h10.1
  refine ⟨rfl, Or.inr ⟨o, k', e, q, u₀, rfl, by simpa using h8, rfl, toOption_some h9.1.1,
    toOption_some h9.1.2, toOption_some h9.2, hu₀, ?_, hk', rfl, rfl⟩⟩
  have h10 := h10.2
  simp only [hu₀, List.head?_cons, Option.bind_some] at h10
  cases hl : List.lookup u₀ f.fw with
  | none => simp [hl] at h10
  | some e' =>
    cases e' with
    | row e' =>
      have : e' = e := by simpa [hl, Port.row?] using h10
      rw [this]
    | band _ | rows _ => simp [hl, Port.row?] at h10

/-! ### Rows -/

/-- Dropping finite ports preserves first-match lookup on a table with distinct keys. -/
theorem find_width (l : Wires) (hn : (l.map Prod.fst).Nodup) (u : String) (b b' : Bool) :
    (l.filterMap fun (t,v) => v.row?.map (Row.mk t b)).find? (fun r => r.tensor == u && r.backward == b') =
      if b = b' then ((l.lookup u).bind Port.row?).map (Row.mk u b) else none := by
  induction l with
  | nil => simp
  | cons a l ih =>
    obtain ⟨t,v⟩ := a
    simp only [List.map_cons, List.nodup_cons] at hn
    specialize ih hn.2
    rw [List.filterMap_cons, List.lookup]
    cases v with
    | row e =>
      change ((Row.mk t b e) :: _).find? _ = _
      rw [List.find?_cons, ih]
      by_cases ht : u = t
      · subst t
        cases b <;> cases b' <;> simp [Port.row?]
      · simp [beq_eq_false_iff_ne.2 ht, beq_eq_false_iff_ne.2 (Ne.symm ht)]
    | band es | rows es =>
      change (l.filterMap fun (t,v) => v.row?.map (Row.mk t b)).find? _ = _
      rw [ih]
      by_cases ht : u = t
      · subst t
        rw [lookup_none hn.1]
        simp [Port.row?]
      · simp [beq_eq_false_iff_ne.2 ht]

theorem scalarPorts_lookup {w : Wires} {u : String} {es : Array Expr} (hu : scalarPorts w = true)
    (h : w.lookup u = some (.band es)) : es.all Expr.scalar = true := by
  have hm : (u, Port.band es) ∈ w := by
    clear hu
    induction w with
    | nil => simp at h
    | cons a l ih =>
      obtain ⟨t,v⟩ := a
      by_cases he : u = t
      · subst t
        simp [List.lookup] at h
        simp [h]
      · exact List.mem_cons_of_mem _ (ih (by simpa [List.lookup,beq_eq_false_iff_ne.2 he] using h))
  simp only [scalarPorts, Expr.batch_eq_map, List.all_map, List.all_eq_true, id_eq, Function.comp_def] at hu
  rw [Array.all_eq_true]
  intro i hi
  exact hu es[i] (List.mem_flatMap.2 ⟨_, hm, by simp [Port.coordinates]⟩)

structure PortLayout (c : Cert) (p : Prog) (f : Fwd) (bw : Wires) : Prop where
  rows : termRows f bw = p.rows
  fwd : wires c p false = f.fw
  bwd : wires c p true = bw
  nd : (f.fw.map Prod.fst).Nodup
  nb : (bw.map Prod.fst).Nodup
  sf : scalarPorts f.fw = true
  sb : scalarPorts bw = true

theorem PortLayout.find {c : Cert} {p : Prog} {f : Fwd} {bw : Wires} (hr : PortLayout c p f bw) (u : String) (b : Bool) :
    (p.rows.find? fun r => r.tensor == u && r.backward == b) =
      ((((if b then bw else f.fw).lookup u).bind Port.row?).map (Row.mk u b)) := by
  rw [← hr.rows, termRows, List.find?_append, find_width _ hr.nd, find_width _ hr.nb]
  cases b <;> simp

theorem Prog.val_termRows {c : Cert} {p : Prog} {f : Fwd} {bw : Wires} (hr : PortLayout c p f bw) (μ : Model)
    {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (u : String) (b : Bool) (i : Fin n) :
    p.val p.zeroVec μ W u b i =
      (((if b then bw else f.fw).lookup u).bind Port.row?).elim 0 (fun e => p.ev p.zeroVec μ W e i) := by
  unfold Prog.val
  rw [hr.find]
  cases ((if b then bw else f.fw).lookup u).bind Port.row? <;> rfl

theorem rows_any_termRows {c : Cert} {p : Prog} {f : Fwd} {bw : Wires} (hr : PortLayout c p f bw) (u : String)
    (b : Bool) : (p.rows.any fun r => r.tensor == u && r.backward == b) =
      (((if b then bw else f.fw).lookup u).bind Port.row?).isSome := by
  apply Bool.eq_iff_iff.mpr
  rw [List.any_eq_true, ← List.find?_isSome, hr.find, Option.isSome_map]

/-! ### The forward fold -/

theorem out_idx_inj {c : Cert} (hnd : (c.ops.map (·.out)).Nodup) {k k' : Nat} {g g' : GOp} (hk : c.ops[k]? = some g)
    (hk' : c.ops[k']? = some g') (ho : g.out = g'.out) : k = k' := by
  obtain ⟨hkl, rfl⟩ := List.getElem?_eq_some_iff.1 hk
  obtain ⟨hkl', rfl⟩ := List.getElem?_eq_some_iff.1 hk'
  exact (List.Nodup.getElem_inj_iff hnd (i := k) (j := k') (hi := by simpa using hkl) (hj := by simpa using hkl')).1
    (by simpa using ho)

theorem produced_of {c : Cert} {k : Nat} {g : GOp} (hk : c.ops[k]? = some g) : produced c g.out = true :=
  List.any_eq_true.2 ⟨g, List.mem_of_getElem? hk, by simp⟩

theorem take_any {l : List GOp} {j : Nat} {u : String} (h : ((l.take j).any (·.out == u)) = true) :
    ∃ k < j, ∃ g, l[k]? = some g ∧ g.out = u := by
  obtain ⟨g, hg, hu⟩ := List.any_eq_true.1 h
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hg
  rw [List.getElem?_take] at hk
  split_ifs at hk with hkj
  exact ⟨k, hkj, g, hk, by simpa using hu⟩

theorem FwdStep.mono {c : Cert} {p : Prog} {D : String} {f f' : Fwd} {g : GOp} {j : Nat}
    (h : FwdStep c p D f f' g j) :
    f.fw <+: f'.fw ∧ f.cls <+: f'.cls ∧ ∀ x, f.readout = some x → f'.readout = some x := by
  obtain ⟨-, -, ⟨r, o, k, e, -, -, -, -, -, -, rfl⟩ | ⟨t, cs, -, -, -, -, -, -, hcls, hroot⟩⟩ := h
  · exact ⟨List.prefix_refl _, List.prefix_refl _, fun _ h => h⟩
  rw [hcls]
  rcases hroot with ⟨w, e, -, hfw, hro⟩ | ⟨o, k, e, q, u₀, -, hro0, -, -, -, -, -, -, -, hfw, -⟩
  · rw [hfw, hro]
    exact ⟨List.prefix_append _ _, List.prefix_append _ _, fun _ h => h⟩
  · rw [hfw, hro0]
    exact ⟨List.prefix_refl _, List.prefix_append _ _, fun _ h => by cases h⟩

/-- The forward fold over `l` from `f` ends at `F`, each step keeping or growing the rows, classes and readout. -/
theorem fwd_mono {c : Cert} {p : Prog} {D : String} {l : List (GOp × Nat)} {f F : Fwd}
    (h : l.foldlM (fwdOp (Entries.lookup p) c D) f = .ok F) :
    f.fw <+: F.fw ∧ f.cls <+: F.cls ∧ ∀ x, f.readout = some x → F.readout = some x :=
  foldlM_rel _ (fun a b => a.fw <+: b.fw ∧ a.cls <+: b.cls ∧ ∀ x, a.readout = some x → b.readout = some x)
    (fun _ => ⟨List.prefix_refl _, List.prefix_refl _, fun _ h => h⟩)
    (by
      intro a b d h1 h2
      exact ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, fun x hx => h2.2.2 x (h1.2.2 x hx)⟩)
    (fun _ x _ _ hs => (fwdOp_ok (j := x.2) hs).mono) h

/-- A readout the fold over `l` ends with was there at its start or set by an op of `l`. -/
theorem readout_later {c : Cert} {p : Prog} {D : String} :
    ∀ {l : List (GOp × Nat)} {f F : Fwd}, l.foldlM (fwdOp (Entries.lookup p) c D) f = .ok F →
      ∀ x, F.readout = some x → f.readout = some x ∨ ∃ g, (g, x.1) ∈ l
  | [], f, F, h, x, hx => by
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h
    subst h
    exact Or.inl hx
  | (g, j) :: l, f, F, h, x, hx => by
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨f', h1, h2⟩ := h
    rcases readout_later h2 x hx with h' | ⟨g', hg'⟩
    · obtain ⟨-, -, ⟨r, o, k, e, -, -, -, -, -, -, rfl⟩ | ⟨t, cs, -, -, -, -, -, -, -, hroot⟩⟩ := fwdOp_ok h1
      · exact Or.inl h'
      rcases hroot with ⟨w, e, -, -, hro⟩ | ⟨o, k, e, q, u₀, -, -, -, -, -, -, -, -, -, -, hro⟩
      · exact Or.inl (hro ▸ h')
      · rw [hro] at h'
        obtain rfl := Option.some.inj h'
        exact Or.inr ⟨g, List.mem_cons_self⟩
    · exact Or.inr ⟨g', List.mem_cons_of_mem _ hg'⟩

theorem mem_zipIdx_drop {α : Type} {l : List α} {j k : Nat} {a : α} (h : (a, k) ∈ l.zipIdx.drop j) :
    j ≤ k ∧ l[k]? = some a := by
  obtain ⟨m, hm⟩ := List.mem_iff_getElem?.1 h
  rw [List.getElem?_drop] at hm
  obtain ⟨hlt, he⟩ := List.getElem?_eq_some_iff.1 hm
  rw [List.getElem_zipIdx] at he
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
  simp

/-- The forward fold after op `g` (index `j`) adds no row for `g`'s output. -/
theorem fw_later {c : Cert} {p : Prog} {D : String} (hnd : (c.ops.map (·.out)).Nodup) {j : Nat} {g : GOp}
    (hg : c.ops[j]? = some g) {f F : Fwd} (h : (c.ops.zipIdx.drop (j + 1)).foldlM (fwdOp (Entries.lookup p) c D) f = .ok F)
    (hf : f.fw.lookup g.out = none) : F.fw.lookup g.out = none := by
  refine foldlM_rel _ (fun f f' => f.fw.lookup g.out = none → f'.fw.lookup g.out = none) (fun _ h => h)
    (fun _ _ _ h1 h2 h => by exact h2 (h1 h)) (fun f x f' hx hst hn => ?_) h hf
  obtain ⟨g', k⟩ := x
  obtain ⟨hk, hg'⟩ := mem_zipIdx_drop hx
  have hne : g.out ≠ g'.out := fun he => by
    have := out_idx_inj hnd hg hg' he
    omega
  obtain ⟨-, -, ⟨_, _, _, _, _, _, _, _, _, _, rfl⟩ | ⟨_, _, _, _, _, _, _, _, _, ⟨_, _, _, hfw, _⟩ |
    ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, hfw, _⟩⟩⟩ := fwdOp_ok hst
  · exact hn
  · rw [hfw, lookup_snoc_ne hne]
    exact hn
  · rw [hfw]
    exact hn

theorem input_cls {p : Prog} {C : Ctx} (hsrc : C.src.get = source C.c C.g) {fw : Wires} {pre : Array Cls} {m k : Nat} {ls : List Nat}
    {cl : Cls} (hnd : C.t.nd m = .input k ls) (h : C.node (Entries.lookup p) fw pre m = .ok cl) :
    ∃ u, C.g.ins[k]? = some u ∧ ((∃ e : Port, ∃ w : Nat × Nat, fw.lookup u = some e ∧ cl = e.cls w) ∨
      (fw.lookup u = none ∧ produced C.c u = false ∧ ∃ f, cl = .sel f)) := by
  unfold Ctx.node at h
  simp only [hnd, hsrc, Ctx.read_eq] at h
  cases hu : C.g.ins[k]? with
  | none =>
    simp only [hu] at h
    refuse h
  | some u =>
    simp only [hu] at h
    refine ⟨u, rfl, ?_⟩
    rcases he : fw.lookup u with _ | (e | es | es)
    rotate_right
    · simp only [he] at h
      split at h
      next o w _ =>
        split at h
        · exact Or.inl ⟨.rows es, (o, w), rfl, ((pure_ok_iff _ _).1 h).symm⟩
        · refuse h
      · refuse h
    rotate_right
    · simp only [he] at h
      split at h
      next o ho =>
        split at h
        · exact Or.inl ⟨.band es, (0, o), rfl, ((pure_ok_iff _ _).1 h).symm⟩
        · refuse h
      · refuse h
    rotate_right
    ·
      cases hw : oneOf C.ax .width (C.t.labelsOf m) with
      | none => cases hf : oneOf C.ax .fixed (C.t.labelsOf m) <;> simp [he, hw, hf] at h
      | some w =>
        simp only [he, hw] at h
        exact Or.inl ⟨.row e, (0, w), rfl, ((pure_ok_iff _ _).1 h).symm⟩
    · cases hf : oneOf C.ax .fixed (C.t.labelsOf m) with
      | none => cases hw : oneOf C.ax .width (C.t.labelsOf m) <;> simp [he, hw, hf] at h
      | some f =>
        simp only [he, hf] at h
        by_cases hsel : (source C.c C.g == some u) = true
        · rw [if_pos hsel] at h
          exact Or.inr ⟨rfl, source_external (beq_iff_eq.mp hsel), f, ((pure_ok_iff _ _).1 h).symm⟩
        · rw [if_neg hsel] at h
          refuse h

theorem root_move {c : Cert} {y : ℕ → ℝ} {g : GOp} {t : Valued}
    (hfac : g.factor = some none → (weights t).bind (·[t.term.root]?) = some 0) : nodeMove c y g t t.term.root = 0 := by
  unfold nodeMove
  by_cases hfg : g.factor = some none
  · have h := hfac hfg
    cases hw : weights t with
    | none => simp [hw] at h
    | some ws =>
      simp only [hw, Option.bind_some] at h
      simp [wt, hw, Array.getD_eq_getD_getElem?, h]
  · rw [factorMove_fixed c y g hfg, zero_mul]

section Fwd

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (D : String)

/-- Op `g`'s node classes `cs` meet the node invariants; an input's node is a row exactly where the input is produced. -/
structure ClsOk (g : GOp) (t : Valued) (cs : Array Cls) : Prop where
  setup : Setup c p y g t n D
  size : cs.size = t.term.nodes.size
  inv : ∀ k < t.term.nodes.size, FInv c p μ y W g t k (cs.getD k default) ∧ Wit c g t (cs.getD · default) k
  rf : rootFixed c g t = true → ∀ a < t.term.nodes.size, ∀ f, cs.getD a default ≠ .sel f
  root : nodeMove c y g t t.term.root = 0
  ins : ∀ m < t.term.nodes.size, ∀ k ls u, t.nd m = .input k ls → g.ins[k]? = some u →
    ((∃ w : Nat × Nat, ∃ v : Port, cs.getD m default = v.cls w ∧ produced c u = true ∧
      (wires c p false).lookup u = some v) ∨
      (produced c u = false ∧ ∃ f, cs.getD m default = .sel f))

/-- The readout the forward pass `F` records, set at op `r`: its fields, input `u₀`, base constant and root. -/
def RoOk (F : Fwd) (r : Nat) (o : String) (kk : Nat) (e : Expr) : Prop :=
  ∃ g₀ q u₀ t₀ cs₀ o', c.ops[r]? = some g₀ ∧ g₀.out = o ∧ g₀.param = some q ∧
    size c g₀ "pin" = .ok 1 ∧ size c g₀ "pout" = .ok 0 ∧ gauge c g₀ q = .ok readoutGauge ∧ g₀.ins = [u₀] ∧
    F.fw.lookup u₀ = some (.row e) ∧ kk = p.params.idxOf q ∧ termOf g₀ = some t₀ ∧ F.cls.lookup o = some cs₀ ∧
    cs₀.getD t₀.term.root default = .ro o' kk e 0

/-- What the forward pass `F` did with op `g` (index `k`), guarded and reading only earlier ops: the readout's zero
    bias, or its classes meet `ClsOk`, it reads no readout before it, and its root is a forward row or the readout. -/
def OpDone (F : Fwd) (k : Nat) (g : GOp) : Prop :=
  Guarded g ∧ (∀ u ∈ g.ins, produced c u = true → ∃ k' < k, ∃ g', c.ops[k']? = some g' ∧ g'.out = u) ∧
  ((∃ r kk e g₀, r < k ∧ c.ops[r]? = some g₀ ∧ F.readout = some (r, g₀.out, kk, e) ∧ ZeroBias c p D g g₀ ∧
      F.fw.lookup g.out = none) ∨
    ∃ t cs, termOf g = some t ∧ F.cls.lookup g.out = some cs ∧ ClsOk c p μ y W D g t cs ∧
      (∀ x, F.readout = some x → x.1 < k → x.2.1 ∉ g.ins) ∧
      ((∃ w : Nat × Nat, ∃ e : Port, cs.getD t.term.root default = e.cls w ∧ F.fw.lookup g.out = some e) ∨
        ∃ o kk e, cs.getD t.term.root default = .ro o kk e 0 ∧ F.readout = some (k, g.out, kk, e) ∧
          F.fw.lookup g.out = none))

/-- The forward fold's state `f` after `j` ops, against its end `F`. -/
structure FwdInv (F : Fwd) (j : Nat) (f : Fwd) : Prop where
  keys : ∀ u, u ∈ f.fw.map (·.1) ∨ u ∈ f.cls.map (·.1) → ∃ k < j, ∃ g, c.ops[k]? = some g ∧ g.out = u
  ro : ∀ r o kk e, f.readout = some (r, o, kk, e) → r < j ∧ RoOk c p F r o kk e
  done : ∀ k < j, ∀ g, c.ops[k]? = some g → OpDone c p μ y W D F k g

variable {c p μ y W D}

theorem cls_ok {g : GOp} {t : Valued} (S : Setup c p y g t n D) {fw : Wires}
    (hfw : FwOk c p μ y W fw) {cs : Array Cls} (hcs : (ctxOf c g t D).nodes (Entries.lookup p) fw = .ok cs)
    (hroot : nodeMove c y g t t.term.root = 0)
    (hsel : ∀ a < cs.size, ∀ f0, cs.getD a default = .sel f0 →
      (t.labelsOf t.term.root).any (axOf c g D t · == some .fixed) = false) : ClsOk c p μ y W D g t cs := by
  obtain ⟨hsz, hstep⟩ := foldlM_push_ok _ default hcs
  have hrf : rootFixed c g t = true → ∀ a < t.term.nodes.size, ∀ f, cs.getD a default ≠ .sel f := by
    intro hr a ha f hf
    have := hsel a (hsz ▸ ha) f hf
    unfold rootFixed at hr
    rw [axAt_eq S.wd] at hr
    rw [hr] at this
    cases this
  obtain ⟨-, hinv⟩ := nodes_inv S hfw hcs hrf
  refine ⟨S, hsz, hinv, hrf, hroot, fun m hm k ls u hnd hu => ?_⟩
  obtain ⟨pre, -, -, hnode⟩ := hstep m hm
  obtain ⟨u', hu', hcl⟩ := input_cls rfl hnd hnode
  obtain rfl : u = u' := Option.some.inj (hu.symm.trans hu')
  rcases hcl with ⟨e, w, he, hc⟩ | ⟨-, hp, f, hc⟩
  · exact Or.inl ⟨w, e, hc, (hfw u e he).1, (hfw u e he).2.1⟩
  · exact Or.inr ⟨hp, f, hc⟩

theorem fwd_fold (hn : 0 < n) (hwf : p.Wf) (hnd : (c.ops.map (·.out)).Nodup) (hsh : sharedParam c = false)
    (hD : widthAxis c = some D) {F : Fwd} (hF : c.ops.zipIdx.foldlM (fwdOp (Entries.lookup p) c D) {} = .ok F)
    {bw : Wires} (hr : PortLayout c p F bw) :
    (∀ k g, c.ops[k]? = some g → OpDone c p μ y W D F k g) ∧
      ∀ r o kk e, F.readout = some (r, o, kk, e) → RoOk c p F r o kk e := by
  let P : List (GOp × Nat) → Fwd → Prop := fun rest f => ∃ j, rest = c.ops.zipIdx.drop j ∧ FwdInv c p μ y W D F j f
  suffices hs : ∀ x rest f f', P (x :: rest) f → fwdOp (Entries.lookup p) c D f x = .ok f' →
      rest.foldlM (fwdOp (Entries.lookup p) c D) f' = .ok F → P rest f' by
    obtain ⟨j, hj, I⟩ := foldlM_rest_inv _ P hF
      ⟨0, rfl, ⟨fun u hu => (by simp at hu), fun r o kk e h => (by cases h), fun k hk => absurd hk (Nat.not_lt_zero k)⟩⟩ hs
    have hlen : c.ops.length ≤ j := by simpa using List.drop_eq_nil_iff.1 hj.symm
    exact ⟨fun k g hk => I.done k (by have := (List.getElem?_eq_some_iff.1 hk).1; omega) g hk,
      fun r o kk e h => (I.ro r o kk e h).2⟩
  intro x rest f f' hI hstep hrest
  obtain ⟨j, hx, I⟩ := hI
  obtain ⟨hj, rfl, rfl⟩ := zipIdx_drop hx.symm
  refine ⟨j + 1, rfl, ?_⟩
  have hg : c.ops[j]? = some c.ops[j] := List.getElem?_eq_getElem hj
  generalize c.ops[j] = g at hg hstep
  have S := fwdOp_ok hstep
  obtain ⟨hs1, hs2, hs3⟩ := S.mono
  obtain ⟨hm1, hm2, hm3⟩ := fwd_mono hrest
  have hfresh : ∀ u, u ∈ f.fw.map (·.1) ∨ u ∈ f.cls.map (·.1) → u ≠ g.out := fun u hu hug => by
    obtain ⟨k, hk, g', hg', rfl⟩ := I.keys u hu
    have := out_idx_inj hnd hg' hg hug
    omega
  have hfw : FwOk c p μ y W f.fw := fun u e he => by
    obtain ⟨k, -, g', hg', rfl⟩ := I.keys u (Or.inl (lookup_mem_keys he))
    have hl := lookup_prefix (hs1.trans hm1) he
    refine ⟨produced_of hg', by rw [hr.fwd, hl], ?_, ?_⟩
    · rintro es rfl
      exact scalarPorts_lookup hr.sf hl
    rintro e' rfl i
    rw [Prog.val_termRows hr (modelAt c p μ y n) W, if_neg (by decide), hl]
    rfl
  have hkeys : ∀ u, u ∈ f.fw.map (·.1) ∨ u ∈ f.cls.map (·.1) → ∃ k < j + 1, ∃ g', c.ops[k]? = some g' ∧ g'.out = u :=
    fun u hu => by
      obtain ⟨k, hk, g', hg', rfl⟩ := I.keys u hu
      exact ⟨k, by omega, g', hg', rfl⟩
  have hdone : ∀ (D' : OpDone c p μ y W D F j g), ∀ k < j + 1, ∀ g', c.ops[k]? = some g' → OpDone c p μ y W D F k g' :=
    fun D' k hk g' hg' => by
      rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
      · exact I.done k hk g' hg'
      · obtain rfl : g' = g := Option.some.inj (hg'.symm.trans hg)
        exact D'
  obtain ⟨hgd, htopo, hcase⟩ := S
  have htopo' : ∀ u ∈ g.ins, produced c u = true → ∃ k' < j, ∃ g', c.ops[k']? = some g' ∧ g'.out = u :=
    fun u hu hp => take_any (htopo u hu hp)
  rcases hcase with ⟨r, o, kk, e, hro, hkind, hins, hlaw, hfac0, hlink, rfl⟩ |
    ⟨t, cs, ht, ⟨hev, _⟩, hfac, hcs, hsel, hfree, hcls, hroot⟩
  · obtain ⟨hrj, g₀, -, -, -, -, -, hg₀, ho, -⟩ := I.ro r o kk e hro
    subst ho
    refine ⟨hkeys, fun r' o' kk' e' h' => ?_, hdone ⟨hgd, htopo', Or.inl ⟨r, kk, e, g₀, hrj, hg₀, hm3 _ hro,
      ⟨hkind, hins, hlaw, hfac0, hlink⟩, fw_later hnd hg hrest (lookup_none fun h => hfresh _ (Or.inl h) rfl)⟩⟩⟩
    obtain ⟨h1, h2⟩ := I.ro r' o' kk' e' h'
    exact ⟨by omega, h2⟩
  have Sg : Setup c p y g t n D := ⟨hn, hwf, List.mem_of_getElem? hg, hsh, hD, hev, by
    by_cases hfg : g.factor = some none
    · right
      have := hfac hfg
      cases hw : weights t <;> simp_all
    · exact Or.inl (factorMove_fixed c y g hfg)⟩
  have hok := cls_ok Sg hfw hcs (root_move hfac) hsel
  have hclsF : F.cls.lookup g.out = some cs := lookup_prefix hm2 (by
    rw [hcls]
    exact lookup_append_fresh (lookup_none fun h => hfresh _ (Or.inr h) rfl) _)
  have hfreeF : ∀ x, F.readout = some x → x.1 < j → x.2.1 ∉ g.ins := fun x hx hxj => by
    rcases readout_later hrest x hx with h | ⟨g'', hm⟩
    · rcases hroot with ⟨_, _, -, -, hro'⟩ | ⟨_, _, _, _, _, -, -, -, -, -, -, -, -, -, -, hro2⟩
      · obtain ⟨r, o, kk, e⟩ := x
        exact hfree r o kk e (hro' ▸ h)
      · rw [hro2] at h
        obtain rfl := Option.some.inj h
        exact absurd hxj (lt_irrefl _)
    · have := (mem_zipIdx_drop hm).1
      omega
  rcases hroot with ⟨w, e, hre, hfw', hro'⟩ |
    ⟨o, kk, e, q, u₀, hre, hro0, hq, hpin, hpout, hgauge, hins, hlu, hidx, hfw', hro'⟩
  · refine ⟨fun u hu => ?_, fun r o kk e h => ?_, hdone ⟨hgd, htopo', Or.inr ⟨t, cs, ht, hclsF, hok, hfreeF,
      Or.inl ⟨w, e, hre, lookup_prefix hm1 (by
        rw [hfw']
        exact lookup_append_fresh (lookup_none fun h => hfresh _ (Or.inl h) rfl) _)⟩⟩⟩⟩
    · rw [hfw', hcls] at hu
      simp only [List.map_append, List.mem_append, List.map_cons, List.map_nil, List.mem_singleton] at hu
      rcases hu with (hu | rfl) | (hu | rfl)
      · exact hkeys u (Or.inl hu)
      · exact ⟨j, by omega, g, hg, rfl⟩
      · exact hkeys u (Or.inr hu)
      · exact ⟨j, by omega, g, hg, rfl⟩
    · obtain ⟨h1, h2⟩ := I.ro r o kk e (hro' ▸ h)
      exact ⟨by omega, h2⟩
  · refine ⟨fun u hu => ?_, fun r' o' kk' e' h => ?_, hdone ⟨hgd, htopo', Or.inr ⟨t, cs, ht, hclsF, hok, hfreeF,
      Or.inr ⟨o, kk, e, hre, hm3 _ hro', fw_later hnd hg hrest (by
        rw [hfw']
        exact lookup_none fun h => hfresh _ (Or.inl h) rfl)⟩⟩⟩⟩
    · rw [hfw', hcls] at hu
      simp only [List.map_append, List.mem_append, List.map_cons, List.map_nil, List.mem_singleton] at hu
      rcases hu with hu | hu | rfl
      · exact hkeys u (Or.inl hu)
      · exact hkeys u (Or.inr hu)
      · exact ⟨j, by omega, g, hg, rfl⟩
    · rw [hro'] at h
      obtain ⟨rfl, rfl, rfl, rfl⟩ : j = r' ∧ g.out = o' ∧ kk = kk' ∧ e = e' := by simpa using h
      exact ⟨by omega, g, q, u₀, t, cs, o, hg, rfl, hq, hpin, hpout, hgauge, hins,
        lookup_prefix (hs1.trans hm1) hlu, (idxIn_idxOf hidx).1.symm, ht, hclsF, hre⟩

end Fwd


/-! ### The backward step -/

theorem bwdOp_ok {c : Cert} {p : Prog} {D : String} {F : Fwd} {bw bw' : Wires} {g : GOp}
    (h : bwdOp (Entries.lookup p) c D F bw g = .ok bw') :
    (bw' = bw ∧ ∀ cs t, F.cls.lookup g.out = some cs → termOf g = some t →
        F.readout.any (·.2.1 == g.out) = false ∧
          bw.lookup g.out = none) ∨
      ∃ cs t dy cots, F.cls.lookup g.out = some cs ∧ termOf g = some t ∧
        ((F.readout.any (·.2.1 == g.out) = true ∧ dy = .ro (-readoutGauge)) ∨
          (∃ d w e x, bw.lookup g.out = some (.row d) ∧
            cs.getD t.term.root default = .row w e x ∧ dy = .row w d 0) ∨
          (∃ ds o es x, bw.lookup g.out = some (.band ds) ∧
            cs.getD t.term.root default = .band o es x ∧ ds.size = es.size ∧
            dy = .band o ds 1) ∨
          (∃ ds o w es x, bw.lookup g.out = some (.rows ds) ∧
            cs.getD t.term.root default = .rows o w es x ∧ ds.size = es.size ∧
            dy = .rows o w ds 0)) ∧
        (ctxOf c g t D).sweep (Entries.lookup p) cs dy = .ok cots ∧
        (List.range t.term.nodes.size).foldlM (inputGrad (m := Except Refusal) (ctxOf c g t D) cs cots) bw = .ok bw' := by
  unfold bwdOp bwdWithAxes at h
  cases hc : F.cls.lookup g.out with
  | none =>
    simp only [hc, pure_ok_iff] at h
    exact Or.inl ⟨h.symm, fun _ _ h' => by cases h'⟩
  | some cs =>
  simp only [hc] at h
  cases ht : termOf g with
  | none =>
    simp only [ht, pure_ok_iff] at h
    exact Or.inl ⟨h.symm, fun _ _ _ h' => by cases h'⟩
  | some t =>
  simp only [ht] at h
  by_cases hro : F.readout.any (·.2.1 == g.out) = true
  · simp only [hro, ite_true] at h
    rw [Time.bind_ok] at h
    obtain ⟨dy, hdy, h⟩ := h
    rw [Time.bind_ok] at h
    obtain ⟨cots, hcots, h⟩ := h
    exact Or.inr ⟨cs, t, dy, cots, rfl, rfl, Or.inl ⟨hro, ((pure_ok_iff _ _).1 hdy).symm⟩, hcots, h⟩
  simp only [hro, Bool.false_eq_true, ite_false] at h
  have hro' : F.readout.any (·.2.1 == g.out) = false := by simpa using hro
  cases hl : bw.lookup g.out with
  | none =>
    simp only [hl, pure_ok_iff] at h
    exact Or.inl ⟨h.symm, fun cs' t' hc' ht' => ⟨hro', rfl⟩⟩
  | some d =>
  simp only [hl] at h
  split at h
  · rename_i d' w e x hd hroot
    simp only [pure_bind] at h
    rw [Time.bind_ok] at h
    obtain ⟨cots,hcots,h⟩ := h
    exact Or.inr ⟨cs,t,_,cots,rfl,rfl,Or.inr (Or.inl ⟨d',w,e,x,hd,hroot,rfl⟩),hcots,h⟩
  · rename_i ds o es x hd hroot
    split at h
    next hs =>
      simp only [beq_iff_eq] at hs
      simp only [pure_bind] at h
      rw [Time.bind_ok] at h
      obtain ⟨cots,hcots,h⟩ := h
      exact Or.inr ⟨cs,t,_,cots,rfl,rfl,Or.inr (Or.inr (Or.inl ⟨ds,o,es,x,hd,hroot,hs,rfl⟩)),hcots,h⟩
    · refuse h
  · rename_i ds o w es x hd hroot
    split at h
    next hs =>
      simp only [beq_iff_eq] at hs
      simp only [pure_bind] at h
      rw [Time.bind_ok] at h
      obtain ⟨cots,hcots,h⟩ := h
      exact Or.inr ⟨cs,t,_,cots,rfl,rfl,Or.inr (Or.inr (Or.inr ⟨ds,o,w,es,x,hd,hroot,hs,rfl⟩)),hcots,h⟩
    · refuse h
  all_goals contradiction

/-! ### The backward fold -/

section Bwd

variable {c : Cert} {p : Prog} {μ : Model} {y : ℕ → ℝ} {n : ℕ} {W : Idx (p.matrices μ) n → ℝ} {D : String}

theorem labelWith_oneOf {ax : Nat → Option Ax} {r : Ax} (hr : r ≠ Ax.unit) {ls : List Nat} {w : Nat}
    (h : oneOf ax r ls = some w) : labelWith ax r ls = w := by
  obtain ⟨hw, hax, -⟩ := oneOf_mem h
  unfold labelWith
  cases hf : ls.find? (ax · == some r) with
  | none => exact absurd (List.find?_eq_none.1 hf w hw) (by simp [hax])
  | some l =>
    have hl := List.find?_some hf
    exact oneOf_unique hr h (List.mem_of_find?_eq_some hf) (by simpa using hl)

theorem labelWith_band {ax : Nat → Option Ax} {ls : List Nat} {o w : Nat} (h : bandRow ax ls = some (o, w)) :
    labelWith ax .band ls = o ∧ labelWith ax .width ls = w := by
  obtain ⟨ho, hw, hox, hwx, hu⟩ := bandRow_spec h
  have key : ∀ r l, l ∈ ls → ax l = some r → (∀ l' ∈ ls, ax l' = some r → l' = l) → labelWith ax r ls = l := by
    intro r l hl hax huq
    unfold labelWith
    cases hf : ls.find? (ax · == some r) with
    | none => exact absurd (List.find?_eq_none.1 hf l hl) (by simp [hax])
    | some l' => exact huq l' (List.mem_of_find?_eq_some hf) (by simpa using List.find?_some hf)
  refine ⟨key _ o ho hox fun l hl hl' => ?_, key _ w hw hwx fun l hl hl' => ?_⟩
  · rcases hu l hl (by rw [hl']; decide) with rfl | rfl
    · rfl
    · rw [hwx] at hl'
      cases hl'
  · rcases hu l hl (by rw [hl']; decide) with rfl | rfl
    · rw [hox] at hl'
      cases hl'
    · rfl

theorem rootFixed_other {g : GOp} {t : Valued} {w : Nat} {s : Ax} (hs : s ≠ .fixed)
    (h : oneOf (axAt c g t) s (t.labelsOf t.term.root) = some w) : rootFixed c g t = false := by
  obtain ⟨-, hw, hu⟩ := oneOf_mem h
  unfold rootFixed
  rw [List.any_eq_false]
  intro l hl hf
  have hf : axAt c g t l = some Ax.fixed := by simpa using hf
  rw [hu l hl (by rw [hf]; simp), hw] at hf
  exact hs (Option.some.inj hf)

theorem rootFixed_rows {g : GOp} {t : Valued} {o w : Nat}
    (h : bandRow (axAt c g t) (t.labelsOf t.term.root) = some (o, w)) : rootFixed c g t = false := by
  obtain ⟨-, -, hox, hwx, hu⟩ := bandRow_spec h
  unfold rootFixed
  rw [List.any_eq_false]
  intro l hl hf
  have hf : axAt c g t l = some Ax.fixed := by simpa using hf
  rcases hu l hl (by rw [hf]; simp) with rfl | rfl
  · rw [hox] at hf
    cases hf
  · rw [hwx] at hf
    cases hf

theorem port_not_fixed {g : GOp} {t : Valued} {w : Nat × Nat} {v : Port}
    (h : FInv c p μ y W g t t.term.root (v.cls w)) : rootFixed c g t = false := by
  cases v
  · exact rootFixed_other (by decide : Ax.width ≠ .fixed) h.1
  · exact rootFixed_other (by decide : Ax.band ≠ .fixed) h.1
  · exact rootFixed_rows h.1

theorem rootFixed_ro {g : GOp} {t : Valued} {o : Nat}
    (h : oneOf (axAt c g t) .fixed (t.labelsOf t.term.root) = some o) : rootFixed c g t = true := by
  obtain ⟨ho, hax, -⟩ := oneOf_mem h
  exact List.any_eq_true.2 ⟨o, ho, by simp [hax]⟩

theorem vjpOf_not_mem {g : GOp} {u : String} (hu : u ∉ g.ins) (ρ : ℚ) (i r : ℕ) : vjpOf c p μ y W g u ρ i r = 0 := by
  unfold vjpOf
  split
  · rfl
  · rw [List.filter_eq_nil_iff.2 fun k _ hk => hu (List.mem_of_getElem? (by simpa using hk))]
    rfl

theorem vjpOf_zero {g : GOp} {t : Valued} (ht : termOf g = some t) (hev : t.evaluable = true) {ρ : ℚ}
    (hdy : ∀ cc, dyOf c p μ y W g t ρ cc = 0) (u : String) (i r : ℕ) : vjpOf c p μ y W g u ρ i r = 0 := by
  rw [vjpOf_nodes ht hev]
  refine Finset.sum_eq_zero fun m _ => ?_
  unfold nodeVjp
  split
  · split_ifs
    · exact cotangents_zero t _ hdy m _
    · rfl
  · rfl

theorem dyOf_row {g : GOp} {t : Valued} {w : Nat} (hw : oneOf (axAt c g t) .width (t.labelsOf t.term.root) = some w)
    {d : Expr} (hd : (wires c p true).lookup g.out = some (.row d)) (ρ : ℚ) (cc : Coord) (h : cc w < n) :
    dyOf c p μ y W g t ρ cc = p.val p.zeroVec (modelAt c p μ y n) W g.out true ⟨cc w, h⟩ := by
  unfold dyOf
  simp only [rootFixed_other (by decide) hw, Bool.false_eq_true, ite_false, hd]
  rw [labelWith_oneOf (by decide) hw]
  unfold coord
  rw [dif_pos h]

theorem dyOf_none {g : GOp} {t : Valued} (hrf : rootFixed c g t = false)
    (hd : (wires c p true).lookup g.out = none)
    (hv : ∀ i, p.val p.zeroVec (modelAt c p μ y n) W g.out true i = 0) (ρ : ℚ) (cc : Coord) : dyOf c p μ y W g t ρ cc = 0 := by
  unfold dyOf
  simp only [hrf, Bool.false_eq_true, ite_false, hd]
  unfold coord
  split_ifs <;> simp [hv]

theorem readRows_modelAt (r : Fin μ.dOut) (j : Fin n) :
    p.readRows p.zeroVec (modelAt c p μ y n) W r j = p.readRows p.zeroVec μ W r j := by
  unfold Prog.readRows
  exact Prog.exec_v_resc0 _ _ W (by unfold Prog.vectors; exact Nat.add_lt_add_left r.2 _) j

/-- A readout root's outputs: its base constant times its input read against the readout rows. -/
theorem yOf_ro {g : GOp} {t : Valued} {cs : Array Cls} (O : ClsOk c p μ y W D g t cs) {o kk : Nat} {e : Expr}
    (hro : cs.getD t.term.root default = .ro o kk e 0) (r : Fin μ.dOut) :
    yOf c p μ y W g t r =
      (modelAt c p μ y n).κ kk * ((∑ j, p.readRows p.zeroVec μ W r j * p.ev p.zeroVec (modelAt c p μ y n) W e j) / n) := by
  have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
  rw [hro] at hf
  obtain ⟨ho, hv⟩ := hf
  unfold yOf fixedAt
  show t.v _ t.term.root _ = _
  rw [hv _ (by simp [(oneOf_mem ho).2.1]), O.root]
  simp [(oneOf_mem ho).2.1]

/-- The readout's seed: the loss gradient at x*'s normalisation. -/
theorem readout_binv {g : GOp} {t : Valued} {cs : Array Cls} (O : ClsOk c p μ y W D g t cs) {o : Nat}
    (hro : cs.getD t.term.root default = .ro o p.scale p.readout 0) :
    BInv c p μ y W g t (lossAt c p μ y W) t.term.root (cs.getD t.term.root default) (.ro (-readoutGauge))
      (dyOf c p μ y W g t readoutGauge) := by
  have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
  rw [hro] at hf ⊢
  have hrf := rootFixed_ro hf.1
  refine ⟨o, p.scale, p.readout, 0, rfl, hrf, fun cc h => ?_⟩
  have hy : yOf c p μ y W g t = fun r' : Fin μ.dOut => (modelAt c p μ y n).κ p.scale *
      coord (Prog.moments p p.zeroVec (modelAt c p μ y n) W) (p.yStage μ.dOut r') := by
    funext r'
    rw [yOf_ro O hro, show coord (Prog.moments p p.zeroVec (modelAt c p μ y n) W) (p.yStage μ.dOut r') = _ from
      Prog.moment_y (z := p.zeroVec) p (modelAt c p μ y n) W O.setup.wf r'.2]
    exact congrArg _ (congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun j _ =>
      congrArg (· * _) (readRows_modelAt r' j).symm))
  unfold dyOf
  simp only [hrf, ite_true]
  rw [labelWith_oneOf (by decide) hf.1, O.root, hy]
  unfold coord
  rw [dif_pos h]
  unfold lossAt
  push_cast
  simp only [add_zero]
  rfl

def InRange (c : Cert) (p : Prog) (u : String) (r : Nat) : Prop :=
  ∀ es, ((wires c p false).lookup u = some (.band es) ∨ (wires c p false).lookup u = some (.rows es)) → r < es.size

/-- An input cotangent is the contribution of that term node, at any valid
    coordinate of the input. Reading a finite cotangent restores the factor n. -/
theorem input_vjp {g : GOp} {t : Valued} {cs : Array Cls} (O : ClsOk c p μ y W D g t cs)
    (ht : termOf g = some t) {dy : Cot}
    (hB : BInv c p μ y W g t (lossAt c p μ y W) t.term.root (cs.getD t.term.root default) dy
      (dyOf c p μ y W g t readoutGauge))
    {cots : Array Cot} (hs : (ctxOf c g t D).sweep (Entries.lookup p) cs dy = .ok cots) {bw bw' : Wires}
    (h : (List.range t.term.nodes.size).foldlM (inputGrad (m := Except Refusal) (ctxOf c g t D) cs cots) bw = .ok bw')
    {u : String} (hu : produced c u = true) (i : Fin n) {r : Nat} (hr : InRange c p u r) :
    rowVal p (modelAt c p μ y n) W bw' u i r =
      rowVal p (modelAt c p μ y n) W bw u i r + vjpOf c p μ y W g u readoutGauge i r := by
  rw [vjpOf_nodes ht O.setup.ev]
  have hfi := fun a ha => (O.inv a ha).1
  have hw := fun a ha => (O.inv a ha).2
  have hsw := (sweep_inv O.setup hfi hw hB hs).2.2
  refine foldlM_range_sum _ (fun b => rowVal p (modelAt c p μ y n) W b u i r) _ (fun m hm b b' hst => ?_) h
  have hinput : ∀ k ls, t.nd m = .input k ls → g.ins[k]? = some u →
      (∃ w : Nat × Nat, ∃ v : Port, cs.getD m default = v.cls w ∧ (wires c p false).lookup u = some v) := by
    intro k ls hnd hk
    rcases O.ins m hm k ls u hnd hk with ⟨w,v,hv,_,hl⟩ | ⟨hp,_⟩
    · exact ⟨w,v,hv,hl⟩
    · rw [hu] at hp
      contradiction
  rcases inputGrad_ok hst with ⟨rfl, hz⟩ | ⟨k, ls, d, u', total, hnd, hcl, hu', hs', rfl⟩
  · suffices nodeVjp c p μ y W g t u readoutGauge i r m = 0 by simp [this]
    unfold nodeVjp
    split
    · rename_i k ls hnd
      split_ifs with hk
      · obtain ⟨w,v,hv,-⟩ := hinput k ls hnd hk
        have hP : Trk c g t D cs m := by cases v <;> simp [Trk, Ctx.tracked, hnd, hv, Port.cls]
        have hBm := hsw m hm hP
        beta_reduce at hBm
        rw [hz k ls hnd (by cases v <;> simp [hv, Port.cls])] at hBm
        exact hBm _
      · rfl
    · rfl
  · rw [rowVal_addGrad p (modelAt c p μ y n) W _ _ _ _ _ _ hs']
    congr 1
    change t.nd m = _ at hnd
    change g.ins[k]? = _ at hu'
    unfold nodeVjp
    rw [hnd]
    dsimp only
    by_cases huu : u = u'
    swap
    · rw [if_neg huu, if_neg fun h' => huu (Option.some.inj (h'.symm.trans hu'))]
    subst u'
    rw [if_pos rfl, if_pos hu']
    obtain ⟨w,v,hv,hl⟩ := hinput k ls hnd hu'
    have hP : Trk c g t D cs m := by cases v <;> simp [Trk, Ctx.tracked, hnd, hv, Port.cls]
    have hBm := hsw m hm hP
    beta_reduce at hBm
    have hfm := hfi m hm
    rw [hv] at hBm hfm hcl
    have hnodup : ls.Nodup := labelsOf_input hnd ▸ (t.evaluable_node O.setup.ev hm).2.2
    generalize hct : cots.getD m .zero = d' at hBm hcl
    let atIn := fun l => if axAt c g t l = some Ax.width then (i : Nat) else if axAt c g t l = some Ax.band then r else 0
    cases v <;> simp only [Port.cls] at hcl <;> cases hcl
    · obtain ⟨⟨_,_,he⟩,hT⟩ := hBm
      obtain rfl := (Cls.row.inj he).1
      have hwm := oneOf_mem (labelsOf_input hnd ▸ hfm.1)
      have hcw : Coord.put (fun _ => 0) ls (ls.map atIn) w.2 = i := by
        rw [Coord.put_map _ _ hnodup hwm.1]
        simp [atIn,hwm.2.1]
      rw [hT _ (by rw [hcw]; exact i.2), move_input O.setup.ev O.setup.move hm hnd]
      simp only [Rat.cast_zero, add_zero, Real.rpow_zero, one_mul]
      unfold Port.val
      exact congrArg (p.ev p.zeroVec (modelAt c p μ y n) W _) (Fin.ext hcw.symm)
    · obtain ⟨⟨_,_,he,hsize⟩,hT⟩ := hBm
      obtain ⟨rfl,rfl,rfl⟩ := Cls.band.inj he
      have hwm := oneOf_mem (labelsOf_input hnd ▸ hfm.1)
      have hcw : Coord.put (fun _ => 0) ls (ls.map atIn) w.2 = r := by
        rw [Coord.put_map _ _ hnodup hwm.1]
        simp [atIn,hwm.2.1]
      rw [hT _ (by rw [hcw,hsize]; exact hr _ (Or.inl hl)) i, move_input O.setup.ev O.setup.move hm hnd, hcw]
      unfold Port.val
      simp
    · obtain ⟨⟨_,_,he,hsize⟩,hT⟩ := hBm
      obtain ⟨rfl,rfl,rfl,rfl⟩ := Cls.rows.inj he
      obtain ⟨hol, hwl, hox, hwx, -⟩ := bandRow_spec (labelsOf_input hnd ▸ hfm.1)
      have hco : Coord.put (fun _ => 0) ls (ls.map atIn) w.1 = r := by
        rw [Coord.put_map _ _ hnodup hol]
        simp [atIn, hox]
      have hcw : Coord.put (fun _ => 0) ls (ls.map atIn) w.2 = i := by
        rw [Coord.put_map _ _ hnodup hwl]
        simp [atIn, hwx]
      rw [hT _ (by rw [hcw]; exact i.2) (by rw [hco, hsize]; exact hr _ (Or.inr hl)),
        move_input O.setup.ev O.setup.move hm hnd, hco]
      simp only [Rat.cast_zero, add_zero, Real.rpow_zero, one_mul]
      unfold Port.val
      exact congrArg (p.ev p.zeroVec (modelAt c p μ y n) W _) (Fin.ext hcw.symm)

/-- One backward step adds the op's VJP to each input's cotangent. -/
theorem bwd_step {F : Fwd} {BW bw bw' : Wires} (hr : PortLayout c p F BW) {g : GOp} {t : Valued}
    {cs : Array Cls} (ht : termOf g = some t) (hcs : F.cls.lookup g.out = some cs) (O : ClsOk c p μ y W D g t cs)
    (hroot : (∃ w : Nat × Nat, ∃ e : Port, cs.getD t.term.root default = e.cls w ∧ F.readout.any (·.2.1 == g.out) = false) ∨
      ∃ o, cs.getD t.term.root default = .ro o p.scale p.readout 0 ∧ F.readout.any (·.2.1 == g.out) = true)
    (hfin : BW.lookup g.out = bw.lookup g.out) (h : bwdOp (Entries.lookup p) c D F bw g = .ok bw') {u : String}
    (hu : produced c u = true) (i : Fin n) {r : Nat} (hv : InRange c p u r) :
    rowVal p (modelAt c p μ y n) W bw' u i r =
      rowVal p (modelAt c p μ y n) W bw u i r + vjpOf c p μ y W g u readoutGauge i r := by
  have hlt : t.term.root < t.term.nodes.size := by simpa using t.evaluable_root O.setup.ev
  have hval := Prog.val_termRows hr (modelAt c p μ y n) W g.out true
  have hf := (O.inv _ hlt).1
  rcases bwdOp_ok h with ⟨hbw, hl⟩ | ⟨cs', t', dy, cots, hcs', ht', hdy, hsw, hfold⟩
  · rw [hbw]
    obtain ⟨htest, hnone⟩ := hl cs t hcs ht
    rcases hroot with ⟨w, e, hre, -⟩ | ⟨o, -, htest'⟩
    · rw [hre] at hf
      rw [vjpOf_zero ht O.setup.ev (dyOf_none (port_not_fixed hf) (by rw [hr.bwd,hfin,hnone]) (fun i => by
        rw [hval]
        simp [hfin, hnone]) _), add_zero]
    · rw [htest] at htest'
      cases htest'
  obtain rfl := Option.some.inj (hcs'.symm.trans hcs)
  obtain rfl := Option.some.inj (ht'.symm.trans ht)
  refine input_vjp O ht ?_ hsw hfold hu i hv
  rcases hdy with ⟨htest, rfl⟩ | ⟨d,w,e,x,hd,hre,rfl⟩ | ⟨ds,o,es,x,hd,hre,hsize,rfl⟩ | ⟨ds,o,w,es,x,hd,hre,hsize,rfl⟩
  · rcases hroot with ⟨w, e, -, htest'⟩ | ⟨o, hro, -⟩
    · rw [htest] at htest'
      cases htest'
    · exact readout_binv O hro
  · rw [hre] at hf ⊢
    refine ⟨⟨e, x, rfl⟩, fun cc hc => ?_⟩
    rw [dyOf_row hf.1 (d := d) (by rw [hr.bwd,hfin,hd]) _ cc hc, hval, if_pos rfl, hfin, hd, O.root]
    simp [Port.row?, Option.elim]
  · rw [hre] at hf ⊢
    have hsc := scalarPorts_lookup hr.sb (hfin.trans hd)
    refine ⟨⟨es,x,rfl,hsize⟩,fun cc hc i => ?_⟩
    simp only [dyOf, rootFixed_other (by decide) hf.1, Bool.false_eq_true, ite_false, hr.bwd,hfin,hd,
      labelWith_oneOf (by decide) hf.1, bandValue_eq hsc hc i, O.root, Rat.cast_one, add_zero, Real.rpow_one]
  · rw [hre] at hf ⊢
    refine ⟨⟨es,x,rfl,hsize⟩,fun cc hc hr' => ?_⟩
    simp only [dyOf, rootFixed_rows hf.1, Bool.false_eq_true, ite_false, hr.bwd, hfin, hd,
      (labelWith_band hf.1).1, (labelWith_band hf.1).2, rowsValue, dif_pos hc, O.root, Rat.cast_zero, add_zero,
      Real.rpow_zero, one_mul]

theorem inputGrad_frame {C : Ctx} {cs : Array Cls} {cots : Array Cot} {N : Nat} {bw bw' : Wires}
    (h : (List.range N).foldlM (inputGrad (m := Except Refusal) C cs cots) bw = .ok bw') {u : String} (hu : u ∉ C.g.ins) :
    bw'.lookup u = bw.lookup u :=
  foldlM_rel _ (fun b b' => b'.lookup u = b.lookup u) (fun _ => rfl)
    (fun _ _ _ h1 h2 => by exact h2.trans h1)
    (fun b m b' _ hst => by
      rcases inputGrad_ok hst with ⟨rfl, -⟩ | ⟨k, ls, d, u', _, -, -, hu', -, rfl⟩
      · rfl
      · rw [lookup_setGrad, if_neg fun h' => hu (by rw [h']; exact List.mem_of_getElem? hu')]) h

def PortSource (c : Cert) (p : Prog) (u : String) (s : Nat) : Prop :=
  produced c u = true ∧ ((wires c p false).lookup u).map (Port.kind) = some s

theorem inputGrad_keys {g : GOp} {t : Valued} {cs : Array Cls} (O : ClsOk c p μ y W D g t cs) {cots : Array Cot}
    {bw bw' : Wires}
    (h : (List.range t.term.nodes.size).foldlM (inputGrad (m := Except Refusal) (ctxOf c g t D) cs cots) bw = .ok bw')
    {u : String} {s : Nat} (hu : (bw'.lookup u).map (Port.kind) = some s) :
    (bw.lookup u).map (Port.kind) = some s ∨ (PortSource c p u s ∧ u ∈ g.ins) := by
  refine foldlM_rel _ (fun (b b' : Wires) => (b'.lookup u).map (Port.kind) = some s →
      (b.lookup u).map (Port.kind) = some s ∨ (PortSource c p u s ∧ u ∈ g.ins))
    (fun _ h => Or.inl h) (fun _ _ _ h1 h2 hu => (h2 hu).elim h1 Or.inr) (fun b m b' hm hst hu => ?_) h hu
  rcases inputGrad_ok hst with ⟨rfl, -⟩ | ⟨k, ls, d, u', total, hnd, hcl, hu', hs, rfl⟩
  · exact Or.inl hu
  rw [lookup_setGrad] at hu
  split_ifs at hu with huu
  swap
  · exact Or.inl hu
  subst huu
  cases hb : b.lookup u with
  | some a =>
    rw [hb] at hs
    left
    cases a <;> cases d <;> simp only [Port.plus] at hs <;> try contradiction
    all_goals
      try split at hs <;> try contradiction
      obtain rfl := Option.some.inj hs
      exact hu
  | none =>
    rw [hb] at hs
    obtain rfl := Option.some.inj hs
    simp only [Option.map_some, Option.some.injEq] at hu
    subst s
    refine Or.inr ⟨?_,List.mem_of_getElem? hu'⟩
    rcases O.ins m (List.mem_range.1 hm) k ls u hnd hu' with ⟨w,v,hv,hp,hl⟩ | ⟨_,f,hf⟩
    · refine ⟨hp,?_⟩
      rw [hl, Option.map_some]
      -- A width cotangent always comes from a width input. Finite cotangents
      -- have the same coordinate count by the sweep invariant, not by shape alone.
      generalize cots.getD m .zero = d' at hcl
      cases v <;> rw [hv] at hcl <;> cases hcl <;> rfl
    · rw [hf] at hcl
      cases hcl

theorem bwd_frame {F : Fwd} {bw bw' : Wires} {g : GOp} (h : bwdOp (Entries.lookup p) c D F bw g = .ok bw')
    {u : String} (hu : u ∉ g.ins) : bw'.lookup u = bw.lookup u := by
  rcases bwdOp_ok h with ⟨rfl, -⟩ | ⟨_, _, _, _, _, _, _, _, hfold⟩
  · rfl
  · exact inputGrad_frame hfold hu

theorem fold_frame {F : Fwd} {l : List GOp} {bw BW : Wires}
    (h : l.foldlM (bwdOp (Entries.lookup p) c D F) bw = .ok BW) {u : String} (hu : ∀ g ∈ l, u ∉ g.ins) :
    BW.lookup u = bw.lookup u :=
  foldlM_rel _ (fun b b' => b'.lookup u = b.lookup u) (fun _ => rfl)
    (fun _ _ _ h1 h2 => by exact h2.trans h1)
    (fun _ g _ hg hst => bwd_frame hst (hu g hg)) h

theorem bwd_keys {F : Fwd} {bw bw' : Wires} {g : GOp} (h : bwdOp (Entries.lookup p) c D F bw g = .ok bw')
    (hO : ∀ t cs, termOf g = some t → F.cls.lookup g.out = some cs → ClsOk c p μ y W D g t cs) {u : String}
    {s : Nat} (hu : (bw'.lookup u).map (Port.kind) = some s) :
    (bw.lookup u).map (Port.kind) = some s ∨ (PortSource c p u s ∧ u ∈ g.ins) := by
  rcases bwdOp_ok h with ⟨rfl, -⟩ | ⟨cs, t, _, _, hcs, ht, _, _, hfold⟩
  · exact Or.inl hu
  · exact inputGrad_keys (hO t cs ht hcs) hfold hu

theorem mem_take_idx {α : Type} {l : List α} {j : Nat} {a : α} (h : a ∈ l.take j) : ∃ k < j, l[k]? = some a := by
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 h
  rw [List.getElem?_take] at hk
  split_ifs at hk with hkj
  exact ⟨k, hkj, hk⟩

variable {F : Fwd} (hnd : (c.ops.map (·.out)).Nodup) (hD : ∀ k g, c.ops[k]? = some g → OpDone c p μ y W D F k g)
include hnd hD

/-- An op's output is read by no op up to it. -/
theorem out_not_in {a k : Nat} {g g' : GOp} (hg : c.ops[a]? = some g) (hg' : c.ops[k]? = some g') (hk : k ≤ a) :
    g.out ∉ g'.ins := fun hm => by
  obtain ⟨k', hk', g'', hg'', hout⟩ := (hD k g' hg').2.1 g.out hm (produced_of hg)
  have := out_idx_inj hnd hg'' hg hout
  omega

/-- Every op up to the readout (x*'s base constant and readout) is compiled, its root a row or the readout. -/
theorem early_op {r : Nat} {o : String} (hro : F.readout = some (r, o, p.scale, p.readout))
    (hR : RoOk c p F r o p.scale p.readout) {k : Nat} {g : GOp} (hk : k ≤ r) (hg : c.ops[k]? = some g) :
    ∃ t cs, termOf g = some t ∧ F.cls.lookup g.out = some cs ∧ ClsOk c p μ y W D g t cs ∧
      ((∃ w : Nat × Nat, ∃ e : Port, cs.getD t.term.root default = e.cls w ∧ F.readout.any (·.2.1 == g.out) = false) ∨
        ∃ o', cs.getD t.term.root default = .ro o' p.scale p.readout 0 ∧ F.readout.any (·.2.1 == g.out) = true) := by
  obtain ⟨-, -, ⟨r', kk, e, g₀, hr', -, hro', -, -⟩ | ⟨t, cs, ht, hcs, O, -, hroot⟩⟩ := hD k g hg
  · rw [hro] at hro'
    simp only [Option.some.injEq, Prod.mk.injEq] at hro'
    omega
  refine ⟨t, cs, ht, hcs, O, ?_⟩
  rcases hroot with ⟨w, e, hre, -⟩ | ⟨o', kk', e', hre, hro', -⟩
  · refine Or.inl ⟨w, e, hre, ?_⟩
    rw [hro]
    simp only [Option.any_some, beq_eq_false_iff_ne]
    rintro rfl
    obtain ⟨g₀, _, _, t₀, cs₀, _, hg₀, hout, _, _, _, _, _, _, _, ht₀, hcs₀, hre₀⟩ := hR
    obtain rfl := out_idx_inj hnd hg₀ hg hout
    obtain rfl := Option.some.inj (hg₀.symm.trans hg)
    obtain rfl := Option.some.inj (ht₀.symm.trans ht)
    obtain rfl := Option.some.inj (hcs₀.symm.trans hcs)
    rw [hre] at hre₀
    cases e <;> cases hre₀
  · rw [hro] at hro'
    simp only [Option.some.injEq, Prod.mk.injEq] at hro'
    obtain ⟨-, hgo, rfl, rfl⟩ := hro'
    exact Or.inr ⟨o', hre, by simp [hro, hgo]⟩

/-- **The backward pass**: each gradient row is the sum over its readers of their VJPs. -/
theorem bwd_fold {BW : Wires} (hr : PortLayout c p F BW) {r : Nat} {o : String}
    (hro : F.readout = some (r, o, p.scale, p.readout)) (hR : RoOk c p F r o p.scale p.readout)
    (h : (c.ops.take (r + 1)).reverse.foldlM (bwdOp (Entries.lookup p) c D F) [] = .ok BW) :
    (∀ u v, BW.lookup u = some v → PortSource c p u v.kind ∧ u ≠ o) ∧
    ∀ u, produced c u = true → u ≠ o → ∀ i a, InRange c p u a →
      rowVal p (modelAt c p μ y n) W BW u i a =
      ((c.ops.filter (·.ins.contains u)).map fun g => vjpOf c p μ y W g u readoutGauge i a).sum := by
  obtain ⟨g₀, _, _, _, _, _, hg₀, hout, -⟩ := id hR
  have hrl : r < c.ops.length := (List.getElem?_eq_some_iff.1 hg₀).1
  let Q : String → Nat → Prop := fun u s => PortSource c p u s ∧ ∃ k ≤ r, ∃ g, c.ops[k]? = some g ∧ u ∈ g.ins
  have hK : ∀ u v, BW.lookup u = some v → Q u v.kind := fun u v hu => by
    refine (foldlM_rel _ (fun (b b' : Wires) => ∀ s, (b'.lookup u).map (Port.kind) = some s →
        (b.lookup u).map (Port.kind) = some s ∨ Q u s)
      (fun _ _ h => Or.inl h) (fun _ _ _ h1 h2 s hu => (h2 s hu).elim (h1 s) Or.inr)
      (fun b x b' hx hst s hu => ?_) h _ (by rw [hu]; rfl)).resolve_left (by simp [List.lookup])
    obtain ⟨k, hk, hg⟩ := mem_take_idx (List.mem_reverse.1 hx)
    refine (bwd_keys (μ := μ) (y := y) (W := W) hst (fun t cs ht hcs => ?_) hu).imp id fun ⟨hp, hm⟩ => ⟨hp, k, by omega, x, hg, hm⟩
    obtain ⟨t', cs', ht', hcs', O, -⟩ := early_op hnd hD hro hR (by omega) hg
    obtain rfl := Option.some.inj (ht.symm.trans ht')
    obtain rfl := Option.some.inj (hcs.symm.trans hcs')
    exact O
  have hBW : ∀ g k, c.ops[k]? = some g → r < k → BW.lookup g.out = none := fun g k hg hk => by
    cases hb : BW.lookup g.out with
    | none => rfl
    | some _ =>
      obtain ⟨-, k', hk', g', hg', hm⟩ := hK g.out _ hb
      exact absurd hm (out_not_in hnd hD hg hg' (by omega))
  refine ⟨fun u v hv => ?_, ?_⟩
  · obtain ⟨hp,k,hk,g,hg,hm⟩ := hK u v hv
    refine ⟨hp,fun he => ?_⟩
    exact out_not_in hnd hD hg₀ hg hk (by rw [hout, ← he]; exact hm)
  let P : List GOp → Wires → Prop := fun rest bw => ∃ j ≤ r + 1, rest = (c.ops.take j).reverse ∧
    ∀ u, produced c u = true → u ≠ o → ∀ i a, InRange c p u a → rowVal p (modelAt c p μ y n) W bw u i a =
      (((c.ops.drop j).filter (·.ins.contains u)).map fun g => vjpOf c p μ y W g u readoutGauge i a).sum
  have hinit : P (c.ops.take (r + 1)).reverse [] := ⟨r + 1, le_rfl, rfl, fun u hu huo i z _ => by
    symm
    refine List.sum_eq_zero fun v hv => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hv
    obtain ⟨hgd, hc⟩ := List.mem_filter.1 hg
    obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hgd
    rw [List.getElem?_drop] at hk
    have hm : u ∈ g.ins := by simpa using hc
    obtain ⟨-, -, ⟨r', kk, e, g₀', -, -, hro', hzb, -⟩ | ⟨t, cs, ht, hcs, O, -, hroot⟩⟩ := hD _ g hk
    · rw [hro] at hro'
      simp only [Option.some.injEq, Prod.mk.injEq] at hro'
      rw [hzb.2.1, List.mem_singleton] at hm
      exact absurd (hm.trans hro'.2.1.symm) huo
    · rcases hroot with ⟨w, e, hre, -⟩ | ⟨o', kk', e', -, hro', -⟩
      · have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
        rw [hre] at hf
        refine vjpOf_zero ht O.setup.ev (dyOf_none (port_not_fixed hf)
          (by rw [hr.bwd,hBW g _ hk (by omega)]) (fun i => ?_) _) u i z
        rw [Prog.val_termRows hr (modelAt c p μ y n) W, if_pos rfl, hBW g _ hk (by omega)]
        rfl
      · rw [hro] at hro'
        simp only [Option.some.injEq, Prod.mk.injEq] at hro'
        omega⟩
  suffices hs : ∀ x rest bw bw', P (x :: rest) bw → bwdOp (Entries.lookup p) c D F bw x = .ok bw' →
      rest.foldlM (bwdOp (Entries.lookup p) c D F) bw' = .ok BW → P rest bw' by
    obtain ⟨j, hj, hnil, hV⟩ := foldlM_rest_inv _ P h hinit hs
    have hj0 : j = 0 := by
      rcases List.take_eq_nil_iff.1 (List.reverse_eq_nil_iff.1 hnil.symm) with h0 | h0
      · exact h0
      · simp [h0] at hrl
    subst hj0
    simpa using hV
  intro x rest bw bw' ⟨j, hj, hx, hV⟩ hst hrest
  obtain ⟨a, rfl, ha, rfl, rfl⟩ := take_reverse_cons (by omega : j ≤ c.ops.length) hx.symm
  have hg : c.ops[a]? = some c.ops[a] := List.getElem?_eq_getElem ha
  obtain ⟨t, cs, ht, hcs, O, hroot⟩ := early_op hnd hD hro hR (by omega) hg
  have hfin : BW.lookup c.ops[a].out = bw.lookup c.ops[a].out :=
    (fold_frame hrest fun g' hg' => by
      obtain ⟨k, hk, hk'⟩ := mem_take_idx (List.mem_reverse.1 hg')
      exact out_not_in hnd hD hg hk' (by omega)).trans (bwd_frame hst (out_not_in hnd hD hg hg le_rfl))
  refine ⟨a, by omega, rfl, fun u hu huo i z hrz => ?_⟩
  rw [bwd_step hr ht hcs O hroot hfin hst hu i hrz, hV u hu huo i z hrz, List.drop_eq_getElem_cons ha, List.filter_cons]
  by_cases hc : c.ops[a].ins.contains u
  · simp only [hc, ite_true, List.map_cons, List.sum_cons]
    ring
  · have hc' : u ∉ c.ops[a].ins := by simpa using hc
    rw [vjpOf_not_mem hc']
    simp [hc']

end Bwd

/-! ### The readout bias's term -/

/-- Over labels `lb` among `ls`, whose one non-unit label `w` (of role `r`) `lb` has, the coordinate of role `r` is
    `w`'s. -/
theorem coordWith_sub {ax : Nat → Option Ax} {r : Ax} (hr : r ≠ Ax.unit) {ls lb : List Nat} {w : Nat}
    (h : oneOf ax r ls = some w) (hsub : ∀ l ∈ lb, l ∈ ls) (hw : w ∈ lb) (c : Coord) :
    coordWith ax r lb (lb.map c) = c w := by
  obtain ⟨-, hax, -⟩ := oneOf_mem h
  unfold coordWith
  rw [zip_map_self, List.find?_map]
  simp only [Function.comp_def]
  cases hf : lb.find? (fun l => ax l == some r) with
  | none => exact absurd hax (by simpa using List.find?_eq_none.1 hf w hw)
  | some l =>
    have hl := List.find?_some hf
    obtain rfl := oneOf_unique hr h (hsub l (List.mem_of_find?_eq_some hf)) (by simpa using hl)
    rfl

/-- A term that adds a leaf to its input (`Valued.addsLeaf`) is, at fixed coordinate `r`, its input there plus its
    leaf there. -/
theorem addsLeaf_eval {t : Valued} {ax : Nat → Option Ax} (h : Valued.addsLeaf t ax = true) {env : Env ℝ}
    {yo bo : ℕ → ℝ} (hin : ∀ i xs, env.input i xs = yo (coordWith ax Ax.fixed (t.labelsOf t.term.root) xs))
    (hleaf : ∀ m xs, env.leaf m xs = bo (coordWith ax Ax.fixed (t.labelsOf m) xs)) (r : ℕ) :
    t.eval env (fun l => if ax l = some Ax.fixed then r else 0) = yo r + bo r := by
  unfold Valued.addsLeaf at h
  simp only [Bool.and_eq_true] at h
  obtain ⟨hev, h⟩ := h
  have hroot := t.evaluable_root hev
  obtain ⟨hok, hlt, -⟩ := t.evaluable_node hev hroot
  set ls := t.labelsOf t.term.root
  set c : Coord := fun l => if ax l = some Ax.fixed then r else 0
  split at h
  · rename_i ls' a b hnd
    have hsub : ∀ x ∈ [a, b], ∀ l ∈ t.labelsOf x, l ∈ ls := by
      unfold Valued.nodeOk at hok
      rw [hnd] at hok
      simp only [Bool.and_eq_true, List.all_eq_true] at hok
      intro x hx l hl
      have : l ∈ ls' := by simpa using hok.2 x hx l hl
      simpa [ls, Valued.labelsOf, hnd, Term.Node.labels] using this
    have hop : ∀ x ∈ [a, b], x < t.term.nodes.size := fun x hx =>
      (hlt x (by simpa [hnd, Term.Node.operands] using hx)).trans hroot
    have key : ∀ x z, x ∈ [a, b] → z ∈ [a, b] →
        (match t.nd x with | .input 0 _ => true | _ => false) = true → t.labelsOf x = ls →
        (match t.nd z, t.val z with | .leaf _, .param => true | _, _ => false) = true →
        (oneOf ax .fixed ls).any (t.labelsOf z).contains = true →
        t.v env x c = yo r ∧ t.v env z c = bo r := by
      intro x z hx hz hxi hxl hzl hzo
      obtain ⟨o, ho, hoz⟩ := Option.any_eq_true _ _ |>.1 hzo
      have hco : c o = r := by simp [c, (oneOf_mem ho).2.1]
      constructor
      · rw [t.v_fix hev env (hop x hx)]
        unfold Valued.step
        split at hxi <;> try cases hxi
        rename_i ls'' hn
        rw [hn]
        simp only
        rw [hin, ← hco, ← coordWith_sub (by decide) ho (fun l hl => hl) (oneOf_mem ho).1 c]
        congr 2
        simp [hxl.symm, Valued.labelsOf, hn, Term.Node.labels]
      · rw [t.v_fix hev env (hop z hz)]
        unfold Valued.step
        split at hzl <;> try cases hzl
        rename_i lz hn hv
        rw [hn]
        simp only [hv]
        rw [hleaf, ← hco, ← coordWith_sub (by decide) ho (hsub z hz) (by simpa using hoz) c]
        simp [Valued.labelsOf, hn, Term.Node.labels]
    show t.v env t.term.root c = _
    rw [t.v_fix hev env hroot]
    unfold Valued.step
    rw [hnd]
    simp only [Term.Fn.ofName, List.map, Term.Fn.apply]
    simp only [Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with ⟨⟨hai, hal⟩, hbl, hbo⟩ | ⟨⟨hbi, hbl'⟩, hal, hao⟩
    · obtain ⟨h1, h2⟩ := key a b (by simp) (by simp) hai (by simpa using hal) hbl hbo
      rw [h1, h2]
    · obtain ⟨h1, h2⟩ := key b a (by simp) (by simp) hbi (by simpa using hbl') hal hao
      rw [h1, h2, add_comm]
  · cases h


/-! ### Soundness -/

theorem passes_ok {c : Cert} {p : Prog} {D : String} {f : Fwd} {BW : Wires}
    (h : passes (Entries.lookup p) c D = .ok (f, BW)) :
    (f.fw.map Prod.fst).Nodup ∧ (BW.map Prod.fst).Nodup ∧ scalarPorts f.fw = true ∧ scalarPorts BW = true ∧
    c.ops.zipIdx.foldlM (fwdOp (Entries.lookup p) c D) {} = .ok f ∧ ∃ r o kk e, f.readout = some (r, o, kk, e) ∧
      (∀ g ∈ c.ops, g.loss = true → g.out = o ∨ g.ins = [o]) ∧
      (c.ops.take (r + 1)).reverse.foldlM (bwdOp (Entries.lookup p) c D f) [] = .ok BW := by
  unfold passes passesBy at h
  rw [Time.bind_ok] at h
  obtain ⟨f', hf, h⟩ := h
  rcases hro : f'.readout with _ | ⟨r, o, kk, e⟩
  · simp only [hro] at h
    refuse h
  simp only [hro, throw_bind] at h
  obtain ⟨hl, h⟩ := ite_throw h
  rw [Time.bind_ok] at h
  obtain ⟨_, -, h⟩ := h
  rw [Time.bind_ok] at h
  obtain ⟨bw, hbw, h⟩ := h
  obtain ⟨hn,h⟩ := ite_throw h
  obtain ⟨hs,h⟩ := ite_throw h
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h)
  simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false, distinctPorts_iff] at hn
  simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, Bool.not_eq_false] at hs
  refine ⟨hn.1, hn.2, hs.1, hs.2, hf, r, o, kk, e, hro, fun g hg hlg => ?_, hbw⟩
  simp only [Bool.not_eq_true', List.all_eq_false, List.mem_filter, Bool.or_eq_true, beq_iff_eq, not_or,
    not_exists, not_and] at hl
  by_cases ho : g.out = o
  · exact Or.inl ho
  · exact Or.inr (by simpa using hl g ⟨hg, hlg⟩ ho)

/-- The passes read back from the program are the conditioned network's init passes. -/
theorem passes_sound {c : Cert} {p : Prog} (hwf : p.wf = true) (hnd : (c.ops.map (·.out)).Nodup)
    (hsh : sharedParam c = false) {D : String} {f : Fwd} {BW : Wires} (hD : widthAxis c = some D)
    (hp : passes (Entries.lookup p) c D = .ok (f, BW)) (hrows : termRows f BW = p.rows)
    (hk : (f.readout.any fun (_, _, k, e) => k == p.scale && decide (e = p.readout)) = true) :
    ∀ μ, WidthSound c p μ := by
  obtain ⟨hfnd, hbnd, hsf, hsb, hF, r, o, kk, e, hro, hloss, hB⟩ := passes_ok hp
  have hr : PortLayout c p f BW := ⟨hrows, by simp [wires,hD,hp], by simp [wires,hD,hp], hfnd, hbnd, hsf, hsb⟩
  rw [hro] at hk
  simp only [Option.any_some, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hk
  obtain ⟨rfl, rfl⟩ := hk
  intro μ y n hn W
  simp only [hD, Option.getD_some]
  obtain ⟨hdone, hroOk⟩ := fwd_fold (μ := μ) (y := y) (W := W) hn (Prog.wf_sound hwf) hnd hsh hD hF hr
  have hR := hroOk r o p.scale p.readout hro
  obtain ⟨g₀, q₀, u₀, t₀, cs₀, o', hg₀, hout, hq, hpin, hpout, hgauge, hins, hlu, hidx, ht₀, hcs₀, hre₀⟩ :=
    id hR
  have ⟨hkeys, hsum⟩ := bwd_fold hnd hdone hr hro hR hB
  have hany : ∀ u, (p.rows.any fun r => r.tensor == u && !r.backward) = ((f.fw.lookup u).bind Port.row?).isSome := fun u => by
    simpa using rows_any_termRows hr u false
  have hanyB : ∀ u, (p.rows.any fun r => r.tensor == u && r.backward) = ((BW.lookup u).bind Port.row?).isSome := fun u => by
    simpa using rows_any_termRows hr u true
  have hzb : ∀ {k r' : Nat} {g g₀' : GOp} {kk' : Nat} {e' : Expr}, c.ops[r']? = some g₀' → f.readout = some (r', g₀'.out, kk', e') →
      ZeroBias c p D g g₀' → c.ops[k]? = some g → ZeroBias c p D g g₀ := fun hg₀' hro' hz _ => by
    rw [hro] at hro'
    simp only [Option.some.injEq, Prod.mk.injEq] at hro'
    obtain ⟨rfl, -⟩ := hro'
    obtain rfl := Option.some.inj (hg₀.symm.trans hg₀')
    exact hz
  refine ⟨fun g hg i hrow => ?_, g₀, q₀, ⟨List.mem_of_getElem? hg₀, hq, sizeAt_ok c g₀ "pin" hpin,
    sizeAt_ok c g₀ "pout" hpout⟩, hgauge, fun g hg => ?_, fun g hg => ?_, fun g hg hl => ?_,
    ⟨t₀, u₀, ht₀, hins, fun r' => ?_, fun g hg hz hl => ?_⟩, fun u hu => ?_⟩
  · obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hg
    rw [hany] at hrow
    obtain ⟨-, -, ⟨_, _, _, _, _, _, _, _, hnone⟩ | ⟨t, cs, ht, -, O, -, ⟨w, e, hre, hfwe⟩ | ⟨_, _, _, _, _, hnone⟩⟩⟩ :=
      hdone k g hk
    · rw [hnone] at hrow
      cases hrow
    · cases e with
      | band es | rows es => simp [hfwe, Port.row?] at hrow
      | row e =>
      refine ⟨t, ht, ?_⟩
      have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
      rw [hre] at hf
      simp only [Port.cls, FInv] at hf
      obtain ⟨hw, hv⟩ := hf
      rw [Prog.val_termRows hr (modelAt c p μ y n) W, if_neg (by decide), hfwe]
      simp only [Option.bind_some, Port.row?, Option.elim]
      show _ = t.v _ t.term.root _
      rw [hv _ (by simp [outCoord, (oneOf_mem hw).2.1]), O.root]
      simp [outCoord, (oneOf_mem hw).2.1]
    · rw [hnone] at hrow
      cases hrow
  · obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hg
    exact (hdone k g hk).1
  · obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hg
    obtain ⟨-, -, ⟨_, _, _, _, _, hg₀', hro', hz, -⟩ | ⟨t, cs, ht, hcs, O, -, ⟨w, e, hre, hfwe⟩ | ⟨_, _, _, -, hro', -⟩⟩⟩ :=
      hdone k g hk
    · exact Or.inr (Or.inr (Or.inl (hzb hg₀' hro' hz hk)))
    · cases e with
      | row e => exact Or.inr (Or.inl (by simp [hany, hfwe, Port.row?]))
      | band es =>
        have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
        rw [hre] at hf
        have hwl : (wires c p false).lookup g.out = some (.band es) := hr.fwd ▸ hfwe
        refine Or.inr (Or.inr (Or.inr (Or.inl ⟨t,w.2,es,ht,hwl,hf.1,hf.2.1,fun a ha => ⟨?_,?_⟩⟩)))
        · simp only [bandAt, hwl, Bool.false_eq_true, ite_false, one_mul, bandValue, coord, dif_pos hn]
          show _ = t.v _ t.term.root _
          rw [hf.2.2 _ (by simpa using ha) ⟨0,hn⟩, O.root]
          simp
        · have hne : g.out ≠ o := by
            intro he
            have he' := out_idx_inj hnd hk hg₀ (he.trans hout.symm)
            subst k
            obtain rfl := Option.some.inj (hk.symm.trans hg₀)
            obtain rfl := Option.some.inj (ht.symm.trans ht₀)
            rw [hout] at hcs
            obtain rfl := Option.some.inj (hcs.symm.trans hcs₀)
            rw [hre] at hre₀
            cases hre₀
          have hrange : InRange c p g.out a := by
            intro xs hx
            rw [hwl] at hx
            rcases hx with hx | hx
            · obtain rfl := Port.band.inj (Option.some.inj hx)
              exact ha
            · cases hx
          rw [← hsum _ (produced_of hk) hne ⟨0,hn⟩ a hrange]
          unfold bandAt rowVal
          rw [hr.bwd]
          rcases hb : BW.lookup g.out with _ | (d | ds | ds)
          · rfl
          · have hh := (hkeys _ _ hb).1.2
            simp [hwl,Port.kind] at hh
          · simp [bandValue, coord, hn, Option.elim, Port.val]
          · have hh := (hkeys _ _ hb).1.2
            simp [hwl,Port.kind] at hh
      | rows es =>
        have hf := (O.inv _ (by simpa using t.evaluable_root O.setup.ev)).1
        rw [hre] at hf
        have hwl : (wires c p false).lookup g.out = some (.rows es) := hr.fwd ▸ hfwe
        obtain ⟨-, -, hox, hwx, -⟩ := bandRow_spec hf.1
        have how : w.1 ≠ w.2 := fun e => by rw [e, hwx] at hox; cases hox
        refine Or.inr (Or.inr (Or.inr (Or.inr ⟨t,w.1,w.2,es,ht,hwl,hf.1,hf.2.1,fun a ha i hi => ⟨?_,?_⟩⟩)))
        · simp only [rowsAt, hwl, rowsValue, dif_pos hi]
          show _ = t.v _ t.term.root _
          rw [hf.2.2 _ (by simpa [how.symm] using hi) (by simpa using ha), O.root]
          simp [how.symm]
        · have hne : g.out ≠ o := by
            intro he
            have he' := out_idx_inj hnd hk hg₀ (he.trans hout.symm)
            subst k
            obtain rfl := Option.some.inj (hk.symm.trans hg₀)
            obtain rfl := Option.some.inj (ht.symm.trans ht₀)
            rw [hout] at hcs
            obtain rfl := Option.some.inj (hcs.symm.trans hcs₀)
            rw [hre] at hre₀
            cases hre₀
          have hrange : InRange c p g.out a := by
            intro xs hx
            rw [hwl] at hx
            rcases hx with hx | hx
            · cases hx
            · obtain rfl := Port.rows.inj (Option.some.inj hx)
              exact ha
          rw [← hsum _ (produced_of hk) hne ⟨i,hi⟩ a hrange]
          unfold rowsAt rowVal
          rw [hr.bwd]
          rcases hb : BW.lookup g.out with _ | (d | ds | ds)
          · rfl
          · have hh := (hkeys _ _ hb).1.2
            simp [hwl,Port.kind] at hh
          · have hh := (hkeys _ _ hb).1.2
            simp [hwl,Port.kind] at hh
          · simp [rowsValue, hi, Option.elim, Port.val]
    · rw [hro] at hro'
      simp only [Option.some.injEq, Prod.mk.injEq] at hro'
      obtain ⟨rfl, -⟩ := hro'
      exact Or.inl (Option.some.inj (hk.symm.trans hg₀))
  · obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 hg
    rcases hloss g hg hl with ho | ho
    · obtain rfl := out_idx_inj hnd hk hg₀ (ho.trans hout.symm)
      exact Or.inl (Option.some.inj (hk.symm.trans hg₀))
    have hm : g₀.out ∈ g.ins := by simp [ho, hout]
    obtain ⟨-, -, ⟨_, _, _, _, _, hg₀', hro', hz, -⟩ | ⟨t, cs, -, -, -, hfree, -⟩⟩ := hdone k g hk
    · exact Or.inr (hzb hg₀' hro' hz hk)
    · by_cases hkr : k ≤ r
      · exact absurd hm (out_not_in hnd hdone hg₀ hk hkr)
      · exact absurd (hout ▸ hm) (hfree _ hro (by simp only; omega))
  · obtain ⟨t, cs, ht, hcs, O, -⟩ := early_op hnd hdone hro hR le_rfl hg₀
    obtain rfl := Option.some.inj (ht.symm.trans ht₀)
    rw [hout] at hcs
    obtain rfl := Option.some.inj (hcs.symm.trans hcs₀)
    have hval : ∀ j, p.val p.zeroVec (modelAt c p μ y n) W u₀ false j = p.ev p.zeroVec (modelAt c p μ y n) W p.readout j := fun j => by
      rw [Prog.val_termRows hr (modelAt c p μ y n) W, if_neg (by decide), hlu]
      rfl
    rw [yOf_ro O hre₀]
    unfold Prog.readoutAt Prog.weight
    rw [Ops.linear_apply _ (p.readRows p.zeroVec (modelAt c p μ y n) W) (p.val p.zeroVec (modelAt c p μ y n) W u₀ false) r',
      gaugeAt_ok c g₀ q₀ hgauge, ← hidx, show ((readoutGauge : ℚ) : ℝ) = -1 by
      norm_num [readoutGauge], Real.rpow_neg_one]
    have hs : (∑ j, p.readRows p.zeroVec (modelAt c p μ y n) W r' j * p.val p.zeroVec (modelAt c p μ y n) W u₀ false j) =
        ∑ j, p.readRows p.zeroVec μ W r' j * p.ev p.zeroVec (modelAt c p μ y n) W p.readout j := Finset.sum_congr rfl fun j _ => by
      rw [hval j]
      exact congrArg (· * _) (readRows_modelAt r' j)
    rw [hs]
    ring
  · obtain ⟨t, ht, hadd⟩ := Option.any_eq_true _ _ |>.1 hz.1
    refine ⟨t, ht, fun r' => ?_⟩
    have hax : axOf c g D t = axAt c g t := by simp [axAt, hD]
    rw [hax] at hadd
    have := addsLeaf_eval hadd (env := biasEnv c p μ y W g t (yOf c p μ y W g₀ t₀)) (yo := coord (yOf c p μ y W g₀ t₀))
      (bo := coord (p.biasAt (modelAt c p μ y n) W)) (fun _ _ => rfl) (fun _ _ => rfl) r'
    refine this.trans ?_
    unfold coord
    rw [dif_pos r'.2]
    exact congrArg _ (dif_pos r'.2)
  · rw [hanyB] at hu
    rcases hb : BW.lookup u with _ | (e | es | es) <;> simp only [hb, Option.bind_none, Option.bind_some, Port.row?,
      Option.isSome_none, Bool.false_eq_true] at hu
    obtain ⟨⟨hp,hk⟩,hne⟩ := hkeys _ _ hb
    refine ⟨hp, fun i => ?_⟩
    have hrange : InRange c p u 0 := by
      intro xs hx
      rcases hx with hx | hx <;> simp [hx,Port.kind] at hk
    rw [gaugeAt_ok c g₀ q₀ hgauge, Prog.val_termRows hr (modelAt c p μ y n) W, if_pos rfl, hb,
      ← hsum u hp hne i 0 hrange]
    unfold rowVal
    rw [hb]
    rfl

/-- The term compiler is sound at the fixed input cut and on both width passes. -/
theorem compile_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) : CompileSound c p := by
  obtain ⟨hwf, hn, hsh, _, _, _, hsep, _, _, _, _, _, _, _, _, _, _, hD, hp, hr, hk⟩ := compile_spec hc
  have hs := Inputs.body_sublist c
  refine ⟨hn.sublist ((Inputs.fixed_sublist c).map _), Inputs.closed c hn,
    fun _ => Inputs.separate hsep, fun d _ => d.eval hn,
    fun _ => Inputs.readers hn, Inputs.modelAt_eq hsep, passes_sound hwf (hn.sublist (hs.map _)) ?_ hD hp hr hk⟩
  simp only [sharedParam, Bool.not_eq_false', decide_eq_true_eq] at hsh ⊢
  exact hsh.sublist (hs.filterMap _)

/-- The original order, including producers removed at the fixed input cut. -/
theorem compile_earlier {c : Cert} {p : Prog} (hc : compile c = .ok p)
    {i j : Nat} {x y : GOp} (hx : c.ops[i]? = some x) (hy : c.ops[j]? = some y)
    (hin : x.out ∈ y.ins) : i < j := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, ho, _⟩ := compile_spec hc
  have h := List.findSome?_eq_none_iff.mp ho (y,j) (List.mem_zipIdx_iff_getElem?.mpr hy)
  by_contra! hji
  dsimp only at h
  split at h
  · contradiction
  rename_i hbad
  apply hbad
  refine List.any_eq_true.mpr ⟨x.out, hin, ?_⟩
  rw [buckets_get]
  exact List.any_eq_true.mpr ⟨(x,i), List.mem_filter.mpr
    ⟨List.mem_zipIdx_iff_getElem?.mpr hx, by simp⟩, by simp [hji]⟩

theorem compile_row_body {c : Cert} {p : Prog} (hc : compile c = .ok p)
    {g : GOp} (hg : g ∈ c.ops) (hr : (p.rows.any fun r => r.tensor == g.out && !r.backward) = true) :
    g ∈ (inputCut c).body.ops := by
  refine (Inputs.partition c g hg).resolve_left fun h => ?_
  obtain ⟨r, hm, he⟩ := List.any_eq_true.mp hr
  exact ((compile_sound hc).separated g h).2
    (List.mem_map.mpr ⟨r, hm, beq_iff_eq.mp (Bool.and_eq_true_iff.mp he).1⟩)

theorem compile_row_wire {c : Cert} {p : Prog} (hc : compile c = .ok p)
    {u : String} (hr : (p.rows.any fun r => r.tensor == u && !r.backward) = true) :
    ∃ e, (wires (inputCut c).body p false).lookup u = some (.row e) := by
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, _, D, f, bw, hd, hp, hrows, -⟩ := compile_spec hc
  obtain ⟨hfnd, hbnd, hsf, hsb, -⟩ := passes_ok hp
  have hl : PortLayout (inputCut c).body p f bw :=
    ⟨hrows, by simp [wires,hd,hp], by simp [wires,hd,hp], hfnd, hbnd, hsf, hsb⟩
  rw [hl.fwd]
  have h : ((f.fw.lookup u).bind Port.row?).isSome := by
    simpa using (rows_any_termRows hl u false).symm.trans (by simpa using hr)
  rcases hv : f.fw.lookup u with _ | (e | es | es) <;> simp [hv, Port.row?] at h ⊢

theorem compile_forward {c : Cert} {p : Prog} (hc : compile c = .ok p)
    (μ : Model) (y : ℕ → ℝ) {n : ℕ} (hn : 0 < n) (W : Idx (p.matrices μ) n → ℝ)
    {g : GOp} (hg : g ∈ c.ops) (i : Fin n) (hr : (p.rows.any fun r => r.tensor == g.out && !r.backward) = true) :
    ∃ t, termOf g = some t ∧ p.val p.zeroVec (modelAt c p μ y n) W g.out false i =
      t.eval (envOf (inputCut c).body p μ y W g t) (outCoord (inputCut c).body g t i) := by
  have h := compile_sound hc
  obtain ⟨t, ht, he⟩ := (h.passes μ y n hn W).1 g (compile_row_body hc hg hr) i hr
  have hk := congrArg Model.κ (h.gauge μ y n)
  simp only [modelAt, Model.scaleκ, Model.rescale] at hk he
  rw [hk] at he
  exact ⟨t, ht, he⟩

/-- Original independent tables, in the conditional program. At the normalized model the passes
    run for every tape draw, hence in particular the representative `pack`; there the actual
    parameter entries are the supplied table entries at the original scale, not surrogate columns.
    `Aligned` trusts the common layouts and raw coordinates. The body equations are algebraic
    with data fixed; `Inputs.compile_stationary` justifies that condition at points respecting the pins. -/
theorem compile_realized {c : Cert} {p : Prog} (hc : compile c = .ok p)
    (d : Inputs.Data) (μ : Model) (hl : d.Live c p) (ha : d.Aligned c p μ hl) :
    let a := (inputCut c).body
    let ν := d.condition c p μ hl
    let m := Projection.model a p ν
    WidthSound a p m ∧
    (∀ g ∈ a.ops, ∀ u, source a g = some u → projected a p g = true → ∀ t, termOf g = some t →
      ∀ k f, g.ins[k]? = some u → oneOf (axAt a g t) .fixed (inLabels t k) = some f →
        (m.feature u).dim = d.extent g t f ∧ (produced c u = false → ∀ j, (m.feature u).value j =
          d.input u ((inLabels t k).map fun l => if l = f then j else 0))) ∧
    ∀ g ∈ a.ops, ∀ q u, g.param = some q → source a g = some u → projected a p g = true →
      ∀ t, termOf g = some t → ∀ w f, axAt a g t w = some Ax.width → axAt a g t f = some Ax.fixed →
      ∀ n : ℕ, 0 < n → ∀ (W : Idx (p.matrices ν) n → ℝ) (y : ℕ → ℝ) (i : Fin n) (j : ℕ),
        paramAt a p m y (Projection.pack a p ν W) g t [w, f] [i, j] =
          μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt a y q * μ.table q i j := by
  intro a ν m
  have h := compile_sound hc
  refine ⟨h.passes m, ?_, ?_⟩
  · intro g hg u hu hp t ht k f hk hf
    obtain ⟨hd, hr⟩ := ha g hg u hu hp t ht k f hk hf
    refine ⟨hd, fun hraw j => ?_⟩
    have hn : (inputCut c).fixed.find? (·.out == u) = none := by
      apply List.find?_eq_none.mpr
      intro b hb he
      have hp : produced c u = true := List.any_eq_true.mpr
        ⟨b, (Inputs.fixed_sublist c).subset hb, he⟩
      exact Bool.false_ne_true (hraw.symm.trans hp)
    have hnone : Inputs.Data.producer c p u = none := by simp [Inputs.Data.producer, hn]
    change (ν.feature u).value j = _
    simp only [ν, Inputs.Data.condition]
    split
    · exact hr hraw j
    · rename_i _ _ hs
      rw [hnone] at hs
      contradiction
  intro g hg q u hq hu hp t ht w f hw hf n hn W y i j
  obtain ⟨hlaw, hk, hv, hz⟩ := Projection.projected_registered hp hq
  have hs : (c.ops.filterMap (·.param)).Nodup := by simpa [sharedParam] using (compile_spec hc).2.2.1
  have hfind := find?_param (hs.sublist ((Inputs.body_sublist c).filterMap _)) hg hq
  change a.ops.find? (·.param == some q) = some g at hfind
  have hport : Projection.port a p q = some u := by
    unfold Projection.port
    simp [hfind, hp, hu]
  exact Projection.entry (μ := ν) hn W y hq hlaw hu hport hw hf hk hv hz i j

theorem OpDone.evaluable {c : Cert} {p : Prog} {μ : Model} {y : ℕ → ℝ} {n : ℕ}
    {W : Idx (p.matrices μ) n → ℝ} {D : String} {F : Fwd} {j : ℕ} {g : GOp} {t : Valued}
    (done : OpDone c p μ y W D F j g) (ht : termOf g = some t) : t.evaluable := by
  rcases done.2.2 with ⟨_, _, _, _, _, _, _, hb, -⟩ | ⟨t', _, ht', _, O, -⟩
  · have ha := hb.1
    rw [ht, Option.any_some] at ha
    simp only [Valued.addsLeaf, Bool.and_eq_true] at ha
    exact ha.1
  · have heqt := Option.some.inj (ht'.symm.trans ht)
    subst t'
    exact O.setup.ev

/-- At the solved point the network equations use exactly the model of the row limits. -/
theorem modelAt_solved (c : Cert) (p : Prog) (μ : Model) (n : ℕ) :
    modelAt c p μ (solved c) n = μ := by
  simp [modelAt, Model.scaleκ, Model.rescale, gaugeGain]

/-- A factorisation of a term's rows, with an inverse on the input, output and readout coordinates
    queried by the network equations. These are index conditions only. -/
structure Layout (c : Cert) (g : GOp) (t : Valued) (E : Env ℝ) where
  actual : Env ℝ
  pack : Coord → Coord
  expand : Coord → Coord
  digits : Relayout t E actual pack
  output : ∀ i, pack (expand (outCoord c g t i)) = outCoord c g t i
  readout : ∀ r, pack (expand (fixedAt c g t r)) = fixedAt c g t r

/-- Ordered feature coordinates in the actual tensor, without the canonical unit slots
    of the selected example and position. -/
def Layout.features {c : Cert} {g : GOp} {t : Valued} {E : Env ℝ} (A : Layout c g t E)
    (ls : List ℕ) (i : ℕ) : List ℕ :=
  (ls.filter fun l => (Term.labelOf t.term l).sort == .feature).map (A.expand (outCoord c g t i))

/-- The declarations realised at multiple m. A zero base is not a number: only a single
    common symbolic width can be left free, in which case m is that width. -/
structure Declared {c : Cert} {g : GOp} {t : Valued} {E : Env ℝ} (A : Layout c g t E)
    (B : Packing.Total) (m : ℕ) (dim : String → ℕ) (wire : String → ℕ → List ℕ) : Prop where
  growing : ∀ l < t.term.labels.size, axAt c g t l = some .width →
    let lab := Term.labelOf t.term l
    ∃ d, lab.extent = .dim d ∧
      B.symbol = (if lab.base == 0 then some d else none) ∧
      dim d = lab.base.max 1 ∧ A.actual.ext l = dim d * m ∧ 0 < A.actual.ext l
  digit : ∀ l < t.term.labels.size,
    roles c g ((widthAxis c).getD "") t l = some .fixed → axAt c g t l = some .unit →
    let lab := Term.labelOf t.term l
    0 < lab.base ∧ A.actual.ext l = lab.base ∧ ∀ d, lab.extent = .dim d → dim d = lab.base
  bound : ∀ i < B.base * m, ∀ l, axAt c g t l = some .unit ∨ axAt c g t l = some .width →
    A.expand (outCoord c g t i) l < A.actual.ext l
  count : ∀ j < t.term.nodes.size, ∀ w, oneOf (axAt c g t) .width (t.labelsOf j) = some w →
    Valued.count A.actual.ext (t.labelsOf j) = B.base * m
  output : ∀ i, A.features (t.labelsOf t.term.root) i = wire g.out i
  input : ∀ j < t.term.nodes.size, ∀ k ls u, t.nd j = .input k ls → g.ins[k]? = some u →
    ∀ i, A.features ls i = wire u i

namespace Packing

def dimAt (S : String → List Cell) (d : String) := ((S ("d" ++ d)).headD default).base

def wireAt (S : String → List Cell) (u : String) (i : ℕ) :=
  (S ("o" ++ u)).map fun cell => cell.index.eval i

theorem assigned {c b : Cert} {g : GOp} {t : Valued} {E : Env ℝ} {m : ℕ} (hm : 0 < m)
    (he : t.evaluable)
    (raw_eq : roles c g ((widthAxis c).getD "") t = roles b g ((widthAxis b).getD "") t)
    (total_eq : total c = total b)
    (unit : ∀ l, axAt b g t l = some .unit → E.ext l = 1)
    (width : ∀ l, axAt b g t l = some .width → E.ext l = (total c).base * m)
    {v : Table} {S : String → List Cell} (ok : Checked g (spec c (total c) g t) v S) :
    ∃ A : Layout b g t E, Declared A (total c) m (dimAt S) (wireAt S) := by
  let a := spec c (total c) g t
  have same (r : Ax) (hr : r = .unit ∨ r = .width) (l : ℕ) :
      a.ax l = some r ↔ axAt b g t l = some r := by
    change axAt c g t l = some r ↔ _
    rw [axAt, axAt, axOf_packed hr, axOf_packed hr, raw_eq, total_eq]
  have hu := same .unit (.inl rfl)
  have hw := same .width (.inr rfl)
  have valid : ∀ l, a.ax l ≠ none → l < a.t.term.labels.size := by
    intro l hl
    by_contra hn
    simp [a, spec, axOf, axes, labelTable, Array.getD_eq_getD_getElem?, show ¬l < t.term.labels.size from hn] at hl
  have pair : ∀ f w, a.digit f → a.mate f = some w → paired a.t f w := by
    intro f w hf hw
    simp only [Spec.digit, Bool.and_eq_true, beq_iff_eq] at hf
    obtain ⟨w', hw', hp⟩ := packed_witness (c := c) (g := g) (D := (widthAxis c).getD "") (t := t) hf.1 hf.2
    have hm' : a.mate f = some w' := hw'
    obtain rfl := Option.some.inj (hm'.symm.trans hw)
    exact hp
  obtain ⟨R⟩ := realise (a := a) (E := E) (m := m) he
    (fun l h => unit l ((hu l).mp h)) (fun l h => width l ((hw l).mp h)) valid pair ok.run
  let A : Layout b g t E := ⟨R.actual, R.pack, R.expand, R.digits,
    fun i => R.inverse _ fun l hl => by
      have hl := (hu l).mp hl
      simp [outCoord, hl],
    fun r => R.inverse _ fun l hl => by
      have hl := (hu l).mp hl
      simp [fixedAt, hl]⟩
  have row_eq (i : ℕ) : outCoord b g t i = a.row i := by
    funext l
    simp only [outCoord, Spec.row, hw l]
  have coord_eq : ∀ u ls, shape t v ls = S ("o" ++ u) → ∀ i, A.features ls i = wireAt S u i := by
    intro u ls hl i
    rw [wireAt, ← hl, Layout.features, shape, List.map_map, row_eq]
    exact List.map_congr_left fun l _ => R.selector i l
  refine ⟨A, fun l hl hw' => ?_, fun l hl hf hu' => ?_,
    fun i hi l h => by
      rw [row_eq]
      exact R.bound i hi l (h.imp (hu l).mpr (hw l).mpr),
    fun j hj w hw => ?_, coord_eq _ _ ok.output,
    fun j hj _ _ _ hi hk => coord_eq _ _ (ok.input hj hi hk)⟩
  · have hw := (hw l).mpr hw'
    obtain ⟨d, hd, hs, hb, hv⟩ := ok.size_width hl hw
    have hm' : dimAt S d = (v.getD l default).base := by rw [dimAt, hv]; rfl
    have ha : A.actual.ext l = (v.getD l default).base * m := R.width l hw
    refine ⟨d, hd, hs, hm'.trans hb, by rw [hm', ha], ?_⟩
    rw [ha, hb]
    exact Nat.mul_pos (Nat.lt_of_lt_of_le Nat.zero_lt_one (Nat.le_max_right _ _)) hm
  · have hu := (hu l).mpr hu'
    rw [← raw_eq] at hf
    have digit : a.digit l = true := by
      rw [Spec.digit, Bool.and_eq_true, beq_iff_eq, beq_iff_eq]
      exact ⟨hf, hu⟩
    obtain ⟨hp, hb, hv⟩ := ok.size_digit hl digit
    refine ⟨hp, (R.unit l hu).trans hb, fun d hd => ?_⟩
    rw [dimAt, hv d hd]
    exact hb
  · obtain ⟨hl, hw', hrest⟩ := oneOf_mem hw
    rw [A.digits.count hj]
    exact count_row E.ext (t.evaluable_node he hj).2.2 hl (width _ hw') fun l h hne =>
      unit l (Classical.byContradiction fun hu => hne (hrest l h hu))

end Packing

section Network

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)
  (L : ∀ g t, Layout c g t (envOf c p μ y W g t))

/-- The op VJP on the split tensors. Each op reads the same program draw and its inputs and
    upstream cotangent in the common row coordinates, pulled back to its own label order. -/
def layoutVjp (g : GOp) (u : String) (ρ : ℚ) (i : ℕ) : ℝ := match termOf g with
  | none => 0
  | some t =>
    let A := L g t
    let z := A.expand (outCoord c g t i)
    (((List.range g.ins.length).filter (g.ins[·]? == some u)).map fun j =>
      t.vjpInput A.actual (dyOf c p μ y W g t ρ ∘ A.pack) j ((inLabels t j).map z)).sum

theorem layoutVjp_eq (g : GOp) (u : String) (ρ : ℚ) (i : ℕ) :
    layoutVjp c p μ y W L g u ρ i = vjpOf c p μ y W g u ρ i := by
  unfold layoutVjp vjpOf
  cases ht : termOf g with
  | none => rfl
  | some t =>
    simp only
    congr 1
    refine List.map_congr_left fun j _ => ?_
    rw [(L g t).digits.equations.2, (L g t).output]
    simp
    rfl

def LayoutEquations : Prop :=
    (∀ g ∈ c.ops, ∀ i : Fin n, (p.rows.any fun r => r.tensor == g.out && !r.backward) = true →
      ∃ t, termOf g = some t ∧ p.val p.zeroVec (modelAt c p μ y n) W g.out false i =
        t.eval (L g t).actual ((L g t).expand (outCoord c g t i))) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧
      (∃ t u, termOf g₀ = some t ∧ g₀.ins = [u] ∧ ∀ r : Fin μ.dOut,
        t.eval (L g₀ t).actual ((L g₀ t).expand (fixedAt c g₀ t r)) =
          p.readoutAt p.zeroVec (modelAt c p μ y n) W (p.weight c (modelAt c p μ y n) n g₀ q₀) u r) ∧
      ∀ u, (p.rows.any fun r => r.tensor == u && r.backward) = true → ∀ i : Fin n,
        p.val p.zeroVec (modelAt c p μ y n) W u true i = ((c.ops.filter (·.ins.contains u)).map fun g =>
          layoutVjp c p μ y W L g u (gaugeAt c g₀ q₀) i).sum

variable {c p}

theorem layout_equations (hc : WidthSound c p μ) (hn : 0 < n) :
    LayoutEquations c p μ y W L := by
  obtain ⟨hf, g₀, q₀, hr, -, -, -, -, ⟨t, u, ht, hu, hy, -⟩, hb⟩ := hc y n hn W
  refine ⟨fun g hg i hi => ?_, g₀, q₀, hr, ⟨t, u, ht, hu, fun r => ?_⟩, fun v hv i => ?_⟩
  · obtain ⟨a, ha, heq⟩ := hf g hg i hi
    refine ⟨a, ha, ?_⟩
    rw [(L g a).digits.equations.1, (L g a).output, heq]
  · rw [(L g₀ t).digits.equations.1, (L g₀ t).readout]
    exact hy r
  · simp only [layoutVjp_eq]
    exact (hb v hv).2 i

/-- For every actual read, the two ends of the edge agree in their respective layouts. -/
theorem compile_edge (hc : WidthSound c p μ) (hn : 0 < n) {src g : GOp}
    (hwire : ∃ e, (wires c p false).lookup src.out = some (.row e)) (hs : src ∈ c.ops)
    (hr : (p.rows.any fun r => r.tensor == src.out && !r.backward) = true)
    {t : Valued} (_ht : termOf g = some t) (hev : t.evaluable) {m k : ℕ} {ls : List ℕ}
    (hm : m < t.term.nodes.size) (hi : t.nd m = .input k ls) (hk : g.ins[k]? = some src.out)
    {w : ℕ} (hw : oneOf (axAt c g t) .width ls = some w) (i : Fin n) :
    ∃ a, termOf src = some a ∧
      (L g t).actual.input k (ls.map ((L g t).expand (outCoord c g t i))) =
      a.eval (L src a).actual ((L src a).expand (outCoord c src a i)) := by
  obtain ⟨a, ha, heq⟩ := (layout_equations μ y W L hc hn).1 src hs i hr
  refine ⟨a, ha, ?_⟩
  have hp : produced c src.out = true := List.any_eq_true.mpr ⟨src, hs, by simp⟩
  obtain ⟨e, he⟩ := hwire
  rw [← heq, (L g t).digits.input hm hi, (L g t).output]
  simp only [envOf, outCoord, hk, hp, he, ite_true, inLabels_eq hev hm hi, coordWith_map (by decide) hw,
    (oneOf_mem hw).2.1, coord, dite_eq_left i.2]

end Network

def AlignedReads (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)
    (L : ∀ g t, Layout c g t (envOf c p μ y W g t)) : Prop :=
  ∀ src ∈ c.ops, (p.rows.any fun r => r.tensor == src.out && !r.backward) = true →
    ∀ g ∈ c.ops, ∀ t, termOf g = some t → ∀ j < t.term.nodes.size, ∀ k ls,
      t.nd j = .input k ls → g.ins[k]? = some src.out →
      ∀ w, oneOf (axAt c g t) .width ls = some w → ∀ i : Fin n,
        ∃ a, termOf src = some a ∧
          (L g t).features ls i = (L src a).features (a.labelsOf a.term.root) i ∧
          (L g t).actual.input k (ls.map ((L g t).expand (outCoord c g t i))) =
            a.eval (L src a).actual ((L src a).expand (outCoord c src a i))

private theorem widthAxis_name {c : Cert} {D : String} (h : widthAxis c = some D) : D = c.axis := by
  obtain ⟨g, _, hg⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨t, _, ht⟩ := Option.bind_eq_some_iff.mp hg
  obtain ⟨l, _, hl⟩ := List.exists_of_findSome?_eq_some ht
  dsimp only at hl
  split at hl <;> try contradiction
  split at hl <;> first | contradiction | exact (Option.some.inj hl).symm

private theorem widthAxis_body {c : Cert} {D : String} (h : widthAxis (inputCut c).body = some D) :
    widthAxis c = some D := by
  cases hc : widthAxis c with
  | some d =>
    rw [widthAxis_name hc, widthAxis_name h]
    rfl
  | none =>
    obtain ⟨g, hg, hx⟩ := List.exists_of_findSome?_eq_some h
    have hn := List.findSome?_eq_none_iff.mp hc g ((Inputs.body_sublist c).subset hg)
    exact absurd (hn.symm.trans hx) (by simp)

theorem findSome?_filter {α β : Type} (l : List α) (q : α → Bool) (f : α → Option β)
    (h : ∀ x ∈ l, q x = false → f x = none) : (l.filter q).findSome? f = l.findSome? f := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    have ih' := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    by_cases hx : q x = true
    · simp [List.filter_cons, hx, List.findSome?_cons, ih']
    · have hfx := h x List.mem_cons_self (by simpa using hx)
      simp [List.filter_cons, hx, List.findSome?_cons, hfx, ih']

/-- The input cut removes only ops without a width label, so the body proposes the same common total. -/
private theorem total_body {c : Cert} {D : String} (hD : widthAxis (inputCut c).body = some D)
    (hnd : (c.ops.map (·.out)).Nodup) : Packing.total c = Packing.total (inputCut c).body := by
  have hw := widthAxis_body hD
  have hnone : ∀ g ∈ c.ops, g ∉ (inputCut c).body.ops → ∀ t, termOf g = some t →
      (t.labelsOf t.term.root).find? (roles c g D t · == some Ax.width) = none := by
    intro g hg hb t ht
    rcases Inputs.partition c g hg with hf | hb'
    · have h := (Inputs.closed c hnd g hf).1
      simp only [fixedOp, ht, Option.any_some, Bool.and_eq_true] at h
      have hroot := t.evaluable_root h.2.1.2
      rw [List.find?_eq_none]
      intro l hl hr
      have hall := List.all_eq_true.mp (Array.all_eq_true.mp h.2.1.1 t.term.root (by simpa using hroot)) l
        (by simpa [Valued.labelsOf, Valued.nd, Term.node, Array.getD_eq_getD_getElem?, hroot] using hl)
      rw [hw, Option.getD_some] at hall
      by_cases hlt : l < t.term.labels.size
      · have hax : axOf c g D t l = some Ax.width := by
          rw [axOf_packed (.inr rfl)]
          exact ⟨hlt, by simp [packedAxis, (by simpa using hr : roles c g D t l = some Ax.width)]⟩
        simp [hax] at hall
      · simp [axOf, axes, labelTable, Array.getD_eq_getD_getElem?, hlt] at hall
    · exact absurd hb' hb
  unfold Packing.total
  simp only [hw, hD, Option.getD_some]
  congr 1
  refine (findSome?_filter _ _ _ fun g hg hq => ?_).symm
  have hb : g ∉ (inputCut c).body.ops := fun hm => by
    simp only [inputCut, List.mem_filter] at hm
    rw [hm.2] at hq
    cases hq
  cases ht : termOf g with
  | none => rfl
  | some t =>
    simp only [Option.bind_some]
    rw [hnone g hg hb t ht]
    rfl

/-- The compiler supplies a simultaneous family of physical layouts, not a hypothesis
    about a putative family. At every multiple of the common width the shipped row
    equations, readout and sum of input VJPs hold with the declared extents and indices. -/
theorem compile_layout {c : Cert} {p : Prog} (hc : compile c = .ok p) (μ : Model) (y : ℕ → ℝ)
    (m : ℕ) (hm : 0 < m) (W : Idx (p.matrices μ) ((Packing.total c).base * m) → ℝ) :
    0 < (Packing.total c).base ∧
    let a := (inputCut c).body
    ∃ (L : ∀ g t, Layout a g t (envOf a p μ y W g t)) (dim : String → ℕ) (wire : String → ℕ → List ℕ),
      (∀ g ∈ c.ops, ∀ t, termOf g = some t → Declared (L g t) (Packing.total c) m dim wire) ∧
      LayoutEquations a p μ y W L ∧ AlignedReads a p μ y W L := by
  obtain ⟨hwf, hnd, hsh, _, _, _, _, _, _, _, hpack, _, _, _, D, F, BW, hD, hpass, hrows, -⟩ := compile_spec hc
  obtain ⟨hb, S, hs⟩ := Packing.checked hpack
  have hn := Nat.mul_pos hb hm
  let a := (inputCut c).body
  have sub := Inputs.body_sublist c
  have hsh' : sharedParam a = false := by
    simp only [sharedParam, Bool.not_eq_false', decide_eq_true_eq] at hsh ⊢
    exact hsh.sublist (sub.filterMap _)
  obtain ⟨hfnd, hbnd, hsf, hsb, hF, -⟩ := passes_ok hpass
  have hr : PortLayout a p F BW := ⟨hrows, by simp [a,wires,hD,hpass], by simp [a,wires,hD,hpass], hfnd, hbnd, hsf, hsb⟩
  have done := (fwd_fold (μ := μ) (y := y) (W := W) hn (Prog.wf_sound hwf) (hnd.sublist (sub.map _)) hsh' hD hF hr).1
  have ev : ∀ g ∈ c.ops, ∀ t, termOf g = some t → t.evaluable := by
    intro g hg t ht
    rcases Inputs.partition c g hg with hf | ha
    · have h := (Inputs.closed c hnd g hf).1
      simp only [fixedOp, ht, Option.any_some, Bool.and_eq_true] at h
      exact h.2.1.2
    · obtain ⟨j,hj⟩ := List.mem_iff_getElem?.mp ha
      exact (done j g hj).evaluable ht
  have all : ∀ g t, ∃ A : Layout a g t (envOf a p μ y W g t), g ∈ c.ops → termOf g = some t →
      Declared A (Packing.total c) m (Packing.dimAt S) (Packing.wireAt S) := by
    classical
    intro g t
    by_cases h : g ∈ c.ops ∧ termOf g = some t
    · obtain ⟨v, hv⟩ := hs g h.1 t h.2
      have eq : roles c g ((widthAxis c).getD "") t = roles a g ((widthAxis a).getD "") t := by
        dsimp only [a]
        rw [widthAxis_body hD, hD]
        rfl
      obtain ⟨A, ha⟩ := Packing.assigned hm (ev g h.1 t h.2) eq (total_body hD hnd)
        (fun _ => envOf_ext_unit a p μ y W g t) (fun _ => envOf_ext_width a p μ y W g t) hv
      exact ⟨A, fun _ _ => ha⟩
    exact ⟨⟨_, id, id, .refl, fun _ => rfl, fun _ => rfl⟩,
      fun hg ht => False.elim (h ⟨hg, ht⟩)⟩
  choose L hL using all
  have sound := (compile_sound hc).passes μ
  refine ⟨hb, L, _, _, fun g hg t ht => hL g t hg ht, layout_equations μ y W L sound hn, ?_⟩
  intro src hs hr g hg t ht j hj k ls hi hk w hw i
  obtain ⟨b, ha, he⟩ := compile_edge μ y W L sound hn (compile_row_wire hc hr) hs hr ht
    (ev g (sub.subset hg) t ht) hj hi hk hw i
  exact ⟨b, ha, ((hL g t (sub.subset hg) ht).input j hj k ls _ hi hk i).trans
    ((hL src b (sub.subset hs) ha).output i).symm, he⟩

/-- Even before the whole-program check, a unit role requires a known, fixed size. -/
theorem axOf_unit {c : Cert} {g : GOp} {D : String} {t : Valued} {l : Nat}
    (h : axOf c g D t l = some .unit) :
    ∃ e, (labelSizes g t).getD l none = some e ∧ Structure.rate c.weights e = 0 := by
  apply Option.map_eq_some_iff.mp
  by_contra hn
  let raw := roles c g D t
  have hr : raw l ≠ some .unit ∧ raw l ≠ some .fixed := by
    dsimp only [raw, roles]
    split <;> (try split_ifs) <;> simp_all
    obtain ⟨⟨e, he, hr⟩, _⟩ := ‹(∃ _, _ ∧ _) ∧ _›
    exact hn e he hr
  have hp := ((axOf_packed (.inl rfl)).mp h).2
  change packedAxis t raw (occurrences t) (companions t raw (occurrences t)).read (packable t) (Packing.total c).base l =
    some .unit at hp
  simp [packedAxis, hr.2, hr.1] at hp

/-- The same label roles as `envOf`: only width grows, at rate one. Constancy of a size
    does not identify its base extent with one. The term semantics selects one example and position. -/
def FixedSizes (c : Cert) : Prop :=
  (∀ b ∈ c.streams, ∃ e, (rawMono b.loop).toOption = some e ∧ Structure.rate c.weights e = 0) ∧
  (∃ counts, c.counts = some counts ∧ ∀ s ∈ counts, ∃ e, s.2 = some e ∧ Structure.rate c.weights e = 0) ∧
  ∀ g ∈ c.ops, ∃ t, termOf g = some t ∧
    (∀ l < t.term.labels.size, ∃ e, (labelSizes g t).getD l none = some e ∧
      Structure.rate c.weights e = if axAt c g t l = some .width then 1 else 0) ∧
    (∀ s ∈ packedSizes g t, ∃ extent, s.2.1 = some extent ∧ s.2.2 = some extent) ∧
    ∃ op, Protocol.opInfo g.fields = .ok op ∧
      (∀ s ∈ replayCounts op, along c s.2 = some 0) ∧
      ∀ s ∈ replayShapes c ((widthAxis c).getD "") g t op (axAt c g t),
        ∃ r, s.2.2 = some r ∧ along c s.2.1 = some r

private theorem packFault_none {name : String} {a b : Option PackSize} :
    packFault name a b = none ↔ ∃ extent, a = some extent ∧ b = some extent := by
  cases a <;> cases b <;> simp [packFault, eq_comm]

private theorem sizeFault_none {name : String} {r : Option Rat} {q : Rat} :
    sizeFault name r q = none ↔ r = some q := by
  cases r <;> simp [sizeFault]

/-- The structural size check is independent of the other compilation gates. -/
theorem widthOnly_sound {c : Cert} (h : widthOnly c ((widthAxis c).getD "") = none) : FixedSizes c := by
  simp only [widthOnly, Option.orElse_eq_orElse, Option.orElse_eq_or, Option.or_eq_none_iff,
    List.findSome?_eq_none_iff, sizeFault_none, Option.map_eq_some_iff] at h
  obtain ⟨loops, counts, ops⟩ := h
  refine ⟨loops, ?_, ?_⟩
  · split at counts
    · contradiction
    · rename_i xs hx
      exact ⟨xs, hx, by simpa only [List.findSome?_eq_none_iff, sizeFault_none, Option.map_eq_some_iff] using counts⟩
  · intro g hg
    have hg' := ops g hg
    unfold opSizeFault at hg'
    split at hg'
    · contradiction
    · rename_i t ht
      simp only [Option.orElse_eq_orElse, Option.orElse_eq_or, Option.or_eq_none_iff,
        List.findSome?_eq_none_iff, List.mem_range, sizeFault_none, packFault_none,
        Option.map_eq_some_iff, beq_iff_eq] at hg'
      obtain ⟨packs, labels, _, hcounts⟩ := hg'
      refine ⟨t, ht, labels, packs, ?_⟩
      split at hcounts
      · contradiction
      · rename_i op hop
        simp only [Option.or_eq_none_iff, List.findSome?_eq_none_iff, sizeFault_none] at hcounts
        refine ⟨op, hop, hcounts.1, ?_⟩
        intro s hs
        have hshape := hcounts.2 s hs
        split at hshape
        · contradiction
        · exact ⟨_, by assumption, sizeFault_none.mp hshape⟩

/-- A batch or position label in a sum is known to have exactly one element.
    Zero growth alone is not sufficient. -/
def SingletonSums (t : Valued) (domain : List Nat) : Prop :=
  ∀ l ∈ domain, (labelOf t.term l).sort = .batch ∨ (labelOf t.term l).sort = .position →
    (labelOf t.term l).extent = .lit 1

/-- Beyond leaves, the only exception is a scalar whose sole operand is a
    literal leaf, so the scatter cannot contribute to a tensor input VJP. -/
def SingletonScatter (t : Valued) (domain args : List Nat) : Prop :=
  ∀ a ∈ args, (∀ ls, t.nd a ≠ .leaf ls) →
    (∃ over b k ls q, t.nd a = .red [] over b k ∧ t.nd b = .leaf ls ∧ t.val b = .lit q) ∨
    SingletonSums t (domain.filter fun l => !(t.labelsOf a).contains l)

/-- Reduction domains in the forward and reverse passes cannot mix batch or position coordinates. -/
def PositionLocal (t : Valued) : Prop :=
  ∀ k < t.term.nodes.size, match t.nd k with
  | .red _ over .. => SingletonSums t over
  | .ein ls args => SingletonSums t (t.summed ls args) ∧ SingletonScatter t (ls ++ t.summed ls args) args
  | .co ls _ args => SingletonScatter t ls args
  | _ => True

private theorem scatter_singleton {t : Valued} {domain args : List Nat}
    (h : SingletonSums t (scatterAxes t domain args)) : SingletonScatter t domain args := by
  intro a ha hn
  apply or_iff_not_imp_left.mpr
  intro hc l hl
  apply h l
  refine List.mem_flatMap.mpr ⟨a, ha, ?_⟩
  dsimp only
  split
  · rename_i ls hs
    exact absurd hs (hn ls)
  · split
    · exact False.elim (hc ⟨_, _, _, _, _, by assumption, by assumption, by assumption⟩)
    · exact hl
  · exact hl

private theorem sumFault_local {t : Valued} {out : String}
    (h : ∀ nd ∈ t.term.nodes.toList, sumFault out t nd = none) : PositionLocal t := by
  intro k hk
  have hm : t.nd k ∈ t.term.nodes.toList := by
    simp only [Valued.nd, Term.node, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem hk, Option.getD_some]
    simp
  have he : SingletonSums t (sumAxes t (t.nd k)) := by
    intro l hl hsort
    have hu := h (t.nd k) hm
    unfold sumFault at hu
    have hu := List.findSome?_eq_none_iff.mp hu l hl
    rcases hsort with hb | hp <;> simp [*] at hu <;> exact hu
  cases hn : t.nd k <;> try trivial
  · rw [hn, sumAxes] at he
    exact ⟨fun l hl => he l (List.mem_append_left _ hl),
      scatter_singleton (fun l hl => he l (List.mem_append_right _ hl))⟩
  · rw [hn, sumAxes] at he
    exact scatter_singleton he
  · rw [hn, sumAxes] at he
    exact he

/-- A successful size check rules out non-singleton batch or position sums in every
    valued term, including reverse broadcasts into tensor inputs. -/
theorem widthOnly_local {c : Cert} {D : String} (h : widthOnly c D = none) :
    ∀ g ∈ c.ops, ∃ t, termOf g = some t ∧ PositionLocal t := by
  simp only [widthOnly, Option.orElse_eq_orElse, Option.orElse_eq_or, Option.or_eq_none_iff,
    List.findSome?_eq_none_iff] at h
  intro g hg
  have hop := h.2.2 g hg
  unfold opSizeFault at hop
  split at hop
  · contradiction
  next t ht =>
    simp only [Option.orElse_eq_orElse, Option.orElse_eq_or, Option.or_eq_none_iff,
      List.findSome?_eq_none_iff] at hop
    exact ⟨t, ht, sumFault_local hop.2.2.1⟩

/-- The checked forward and backward pass equations hold with all non-width sizes fixed on the solve ray. -/
theorem compile_width {c : Cert} {p : Prog} (hc : compile c = .ok p) : CompileSound c p ∧ FixedSizes c := by
  obtain ⟨_, _, _, _, _, _, _, h, _⟩ := compile_spec hc
  exact ⟨compile_sound hc, widthOnly_sound h⟩

/-- Reading the same bound label in the pass environments at two widths: a rate-zero label
    has unchanged extent, a rate-one label ranges over exactly the program width. -/
theorem compile_ext {c : Cert} {p : Prog} (hc : compile c = .ok p)
    {g : GOp} (hg : g ∈ c.ops) {t : Valued} (ht : termOf g = some t) {l : Nat} (hl : l < t.term.labels.size)
    (μ : Model) (y : ℕ → ℝ) {n m : ℕ} (W : Idx (p.matrices μ) n → ℝ) (V : Idx (p.matrices μ) m → ℝ) :
    ∃ e, (labelSizes g t).getD l none = some e ∧
      ((Structure.rate c.weights e = 0 ∧ (envOf c p μ y W g t).ext l = (envOf c p μ y V g t).ext l) ∨
       (Structure.rate c.weights e = 1 ∧ (envOf c p μ y W g t).ext l = n ∧ (envOf c p μ y V g t).ext l = m)) := by
  obtain ⟨u, hu, labels, _⟩ := (compile_width hc).2.2.2 g hg
  cases Option.some.inj (hu.symm.trans ht)
  obtain ⟨e, he, hr⟩ := labels l hl
  refine ⟨e, he, ?_⟩
  rw [hr]
  cases hax : axAt c g t l with
  | none => simp [envOf, hax]
  | some a => cases a <;> simp [envOf, hax]

/-- At every successful compile the actual pass equations hold, only width grows,
    and the sum domains of the terms respect the one-example, one-position semantics. -/
theorem compile_positionLocal {c : Cert} {p : Prog} (hc : compile c = .ok p) :
    CompileSound c p ∧ FixedSizes c ∧ ∀ g ∈ c.ops, ∃ t, termOf g = some t ∧ PositionLocal t := by
  obtain ⟨hs, hw⟩ := compile_width hc
  obtain ⟨_, _, _, _, _, _, _, h, _⟩ := compile_spec hc
  exact ⟨hs, hw, widthOnly_local h⟩

/-- For every op, the output and all tensor operands agree on the ordered
    batch and position labels and their physical extent sources. In particular
    this equality holds under every choice of lengths for symbolic axes.
    Unrecorded layouts can inherit only a checked producer's domain. -/
def AlignedDomains (c : Cert) : Prop :=
  let table := (domainTable c).read
  ∀ g ∈ c.ops, ∃ t d, termOf g = some t ∧ table g.out = some d ∧
    ∀ j < t.term.nodes.size, match t.nd j with
    | .input k ls =>
      retained t ls = retained t (t.labelsOf t.term.root) ∧
      ∃ u, g.ins[k]? = some u ∧ table u = (if produced c u then some d else none) ∧
        operandDomain t u (table u) ls (layouts g)[k]? = some d
    | .leaf ls => ∀ l ∈ retained t ls, (labelOf t.term l).extent = .lit 1 ∧ ∃ q, t.val j = .lit q
    | _ => True

private theorem external_domain {c : Cert} {u : String} (h : produced c u = false) :
    (domainTable c).read u = none := by
  have hn : (c.ops.map GOp.out).idxOf? u = none := by
    apply Option.isNone_iff_eq_none.mp
    simp [produced, List.any_eq_false] at h
    simpa [Option.isNone_iff_eq_none, List.idxOf?_eq_none_iff] using h
  simp only [domainTable, firstSlot_eq, hn, Option.bind_none]

/-- Every proposed domain is validated at every operand, not just at the
    representative used to construct the table. -/
theorem domainFault_sound {c : Cert} (h : domainFault c = none) : AlignedDomains c := by
  let table := (domainTable c).read
  have checked : ∀ g ∈ c.ops, ∃ t d, termOf g = some t ∧ table g.out = some d ∧
      sameDomains table g t d = true := by
    intro g hg
    unfold domainFault at h
    have hc := List.findSome?_eq_none_iff.mp h g hg
    split at hc
    next ht =>
      obtain ⟨t, ht, hd⟩ := Option.any_eq_true _ _ |>.mp ht
      obtain ⟨d, hd, he⟩ := Option.any_eq_true _ _ |>.mp hd
      exact ⟨t,d,ht,hd,he⟩
    · contradiction
  intro g hg
  obtain ⟨t,d,ht,hd,he⟩ := checked g hg
  refine ⟨t,d,ht,hd,fun j hj => ?_⟩
  unfold sameDomains at he
  have hn := List.all_eq_true.mp he j (List.mem_range.mpr hj)
  cases hnd : t.nd j <;> try trivial
  case leaf ls =>
    rw [hnd] at hn
    intro l hl
    have hc := List.all_eq_true.mp hn l hl
    simp only [Bool.and_eq_true, beq_iff_eq] at hc
    refine ⟨hc.1, ?_⟩
    have hv := hc.2
    split at hv
    · exact ⟨_, by assumption⟩
    · contradiction
  case input k ls =>
    rw [hnd] at hn
    simp only [List.getElem?_toArray] at hn
    obtain ⟨u,hu,hu'⟩ := Option.any_eq_true _ _ |>.mp hn
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hu'
    refine ⟨hu'.1.1,u,hu,?_,hu'.2⟩
    cases hp : produced c u with
    | false => exact external_domain hp
    | true =>
      obtain ⟨a,ha,ho⟩ := List.any_eq_true.mp hp
      obtain ⟨_,ds,_,hs,_⟩ := checked a ha
      rw [beq_iff_eq.mp ho] at hs
      have hh := hu'.1.2
      simp only [hs, Option.all_some, decide_eq_true_eq] at hh
      exact hs.trans (congrArg some hh)

/-- The one-position tensor VJP is guarded against both sums over missing
    labels and implicit expansion along a label retained by both operands. -/
theorem compile_domains {c : Cert} {p : Prog} (hc : compile c = .ok p) :
    CompileSound c p ∧ FixedSizes c ∧ AlignedDomains c ∧
      ∀ g ∈ c.ops, ∃ t, termOf g = some t ∧ PositionLocal t := by
  obtain ⟨hs, hw, hl⟩ := compile_positionLocal hc
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, _, h, _⟩ := compile_spec hc
  exact ⟨hs, hw, domainFault_sound h, hl⟩

#print axioms domainFault_sound
#print axioms compile_domains
#print axioms widthOnly_local
#print axioms compile_positionLocal
#print axioms axOf_unit
#print axioms compile_ext
#print axioms widthOnly_sound
#print axioms compile_width

end TensorEngine.Core.Netsor
