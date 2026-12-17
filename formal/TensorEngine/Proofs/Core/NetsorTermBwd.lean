/- The term compiler's backward pass (`Core/NetsorTermCompile.lean`'s `Ctx.sweep`, read in its check) is its ops'
   terms' reverse sweep (`Valued.cotangents`): every node the sweep tracks carries, at every LP point `y`, a cotangent
   that is n to its exponent (plus its move) times its `Expr` in the program at `modelAt`, or on the readout that power
   times the loss gradient `L` (`sweep_inv`), one induction over the nodes from the root down as `cotangents` folds. -/
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Programs TensorEngine.Solver
open _root_.TensorEngine.Core.Term (Valued Env Coord Tensor Fn boxSum prodList)

section Bwd

variable (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (g : GOp) (t : Valued)
  (L : Fin μ.dOut → ℝ)

/-- What node `k`'s cotangent class says of its term cotangent `T`, `cl` its forward class: zero; a row or constant of
    `cl`'s shape, n to its exponent (plus its move) times its `Expr` in the program at `modelAt`; on the readout, that
    power times the loss gradient `L` at its fixed coordinate. -/
def BInv (k : Nat) (cl : Cls) : Cot → Tensor ℝ → Prop
  | .zero, T => ∀ cc, T cc = 0
  | .row w e x, T => (∃ e' x', cl = .row w e' x') ∧ ∀ (cc : Coord) (h : cc w < n),
      T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) * p.ev (modelAt c p μ y n) W e ⟨cc w, h⟩
  | .scal e x, T => (∃ e' x', cl = .scal e' x') ∧ ∀ (cc : Coord) (i : Fin n),
      T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) * p.ev (modelAt c p μ y n) W e i
  | .ro x, T => ∃ o kk e' x', cl = .ro o kk e' x' ∧ ∀ (cc : Coord) (h : cc o < μ.dOut),
      T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) * L ⟨cc o, h⟩

/-- The sweep's state: `N` cotangent classes and term cotangents, related at every node `P` tracks (`cls` its forward
    classes). -/
def SwInv (cls : Nat → Cls) (P : Nat → Prop) (N : Nat) (cots : Array Cot) (T : Array (Tensor ℝ)) : Prop :=
  cots.size = N ∧ T.size = N ∧
    ∀ j < N, P j → BInv c p μ y W g t L j (cls j) (cots.getD j .zero) (T.getD j fun _ => 0)

variable {c p μ y W g t L}

theorem BInv.congr {k : Nat} {cl : Cls} {d : Cot} {T T' : Tensor ℝ} (h : BInv c p μ y W g t L k cl d T)
    (hT : ∀ cc, T' cc = T cc) : BInv c p μ y W g t L k cl d T' := by
  rw [show T' = T from funext hT]
  exact h

theorem plus_inv {k : Nat} {cl : Cls} {a b d : Cot} {Ta Tb : Tensor ℝ} (ha : BInv c p μ y W g t L k cl a Ta)
    (hb : BInv c p μ y W g t L k cl b Tb) (h : Ctx.Cot.plus a b = .ok d) :
    BInv c p μ y W g t L k cl d fun cc => Ta cc + Tb cc := by
  have hz' : Ctx.Cot.plus a .zero = .ok d → (∀ cc, Tb cc = 0) →
      BInv c p μ y W g t L k cl d fun cc => Ta cc + Tb cc := fun h h0 => by
    cases a <;> simp only [Ctx.Cot.plus, pure_ok_iff] at h <;> subst h <;>
      exact ha.congr fun cc => by simp [h0 cc]
  cases a with
  | zero =>
    have h0 : ∀ cc, Ta cc = 0 := ha
    cases b <;> simp only [Ctx.Cot.plus, pure_ok_iff] at h <;> subst h <;>
      exact hb.congr fun cc => by simp [h0 cc]
  | row w e x =>
    cases b with
    | zero => exact hz' h hb
    | row v e2 x2 =>
      simp only [Ctx.Cot.plus] at h
      by_cases hc : (w == v && x == x2) = true
      · rw [if_pos hc] at h
        simp only [pure_ok_iff] at h
        subst h
        simp only [Bool.and_eq_true, beq_iff_eq] at hc
        obtain ⟨rfl, rfl⟩ := hc
        refine ⟨ha.1, fun cc hc => ?_⟩
        show Ta cc + Tb cc = _
        rw [ha.2 cc hc, hb.2 cc hc, evAt_plus]
        ring
      · rw [if_neg hc] at h
        refuse h
    | scal _ _ | ro _ =>
      simp only [Ctx.Cot.plus] at h
      refuse h
  | scal e x =>
    cases b with
    | zero => exact hz' h hb
    | scal e2 x2 =>
      simp only [Ctx.Cot.plus] at h
      by_cases hc : (x == x2) = true
      · rw [if_pos hc] at h
        simp only [pure_ok_iff] at h
        subst h
        simp only [beq_iff_eq] at hc
        subst hc
        refine ⟨ha.1, fun cc i => ?_⟩
        show Ta cc + Tb cc = _
        rw [ha.2 cc i, hb.2 cc i, evAt_plus]
        ring
      · rw [if_neg hc] at h
        refuse h
    | row _ _ _ | ro _ =>
      simp only [Ctx.Cot.plus] at h
      refuse h
  | ro x =>
    cases b with
    | zero => exact hz' h hb
    | row _ _ _ | scal _ _ | ro _ =>
      simp only [Ctx.Cot.plus] at h
      refuse h

/-- The compiler's contributions against the term's, in order: one at the same operand on both sides (related where
    `P` holds), or the term's alone (zero where `P` holds). -/
inductive Rel (P : Nat → Prop) (R : Nat → Cot → Tensor ℝ → Prop) : List (Nat × Cot) → List (Nat × Tensor ℝ) → Prop
  | nil : Rel P R [] []
  | pair {a : Nat} {d : Cot} {f : Tensor ℝ} {L' Ls} : (P a → R a d f) → Rel P R L' Ls →
      Rel P R ((a, d) :: L') ((a, f) :: Ls)
  | term {a : Nat} {f : Tensor ℝ} {L' Ls} : (P a → ∀ cc, f cc = 0) → Rel P R L' Ls → Rel P R L' ((a, f) :: Ls)

theorem getD_set! {α : Type} (xs : Array α) {a j : Nat} (ha : a < xs.size) (v d : α) :
    (xs.set! a v).getD j d = if a = j then v else xs.getD j d := by
  simp only [Array.getD_eq_getD_getElem?, Array.set!_eq_setIfInBounds, Array.getElem?_setIfInBounds]
  split_ifs with h
  · subst h
    simp [ha]
  · rfl

theorem gather_inv {cls : Nat → Cls} {P : Nat → Prop} {N : Nat} {C : Ctx} :
    ∀ {L' : List (Nat × Cot)} {Ls : List (Nat × Tensor ℝ)},
      Rel P (fun a d f => BInv c p μ y W g t L a (cls a) d f) L' Ls → (∀ x ∈ Ls, x.1 < N) →
      ∀ {cots : Array Cot} {T : Array (Tensor ℝ)} {cots' : Array Cot}, SwInv c p μ y W g t L cls P N cots T →
      C.gather (m := Except Refusal) cots L' = .ok cots' →
      SwInv c p μ y W g t L cls P N cots' (Ls.foldl (fun T (a, f) => Valued.addAt T a f) T)
  | _, _, .nil, _, _, _, _, hI, h => by
    simp only [Ctx.gather, List.foldlM_nil, pure_ok_iff] at h
    subst h
    exact hI
  | _, _, .pair (a := a) (d := d) (f := f) (L' := L') (Ls := Ls) hR hrel, hlt, cots, T, cots', hI, h => by
    unfold Ctx.gather at h
    rw [List.foldlM_cons, except_bind_ok] at h
    obtain ⟨cs1, h1, h⟩ := h
    simp only [liftE_except] at h1
    rw [except_bind_ok] at h1
    obtain ⟨r, hr, h1⟩ := h1
    simp only [pure_ok_iff] at h1
    subst h1
    have haN : a < N := hlt _ List.mem_cons_self
    refine gather_inv (C := C) hrel (fun x hx => hlt x (List.mem_cons_of_mem _ hx)) ?_
      (show C.gather (m := Except Refusal) _ L' = _ from h)
    obtain ⟨hs, hT, hj⟩ := hI
    refine ⟨by simp [hs], by simp [Valued.addAt_size, hT], fun j hjN hPj => ?_⟩
    rw [getD_set! _ (by omega), Valued.addAt_getD]
    by_cases haj : a = j
    · subst haj
      simp only [true_and, if_true, show a < T.size by omega]
      exact plus_inv (hj a hjN hPj) (hR hPj) (mapError_ok.1 hr)
    · simp only [haj, false_and, if_false]
      exact hj j hjN hPj
  | _, _, .term (a := a) (f := f) (L' := L') (Ls := Ls) hz hrel, hlt, cots, T, cots', hI, h => by
    have haN : a < N := hlt _ List.mem_cons_self
    refine gather_inv (C := C) hrel (fun x hx => hlt x (List.mem_cons_of_mem _ hx)) ?_ h
    obtain ⟨hs, hT, hj⟩ := hI
    refine ⟨hs, by simp [Valued.addAt_size, hT], fun j hjN hPj => ?_⟩
    rw [Valued.addAt_getD]
    by_cases haj : a = j
    · subst haj
      simp only [true_and, if_true, show a < T.size by omega]
      exact (hj a hjN hPj).congr fun cc => by simp [hz hPj cc]
    · simp only [haj, false_and, if_false]
      exact hj j hjN hPj

/-- A from-the-top fold over the nodes that succeeds keeps an invariant its steps keep. -/
theorem foldrM_range_inv {β γ : Type} (P : β → γ → Prop) (F : Nat → β → Except Refusal β) (G : Nat → γ → γ) :
    ∀ {N : Nat} {b0 : β} {c0 : γ}, P b0 c0 → (∀ k < N, ∀ b c b', P b c → F k b = .ok b' → P b' (G k c)) →
      ∀ {res : β}, (List.range N).foldrM F b0 = .ok res → P res ((List.range N).foldr G c0)
  | 0, _, _, h0, _, _, h => by
    simp only [List.range_zero, List.foldrM_nil, pure_ok_iff] at h
    subst h
    exact h0
  | N + 1, b0, c0, h0, hs, res, h => by
    rw [List.range_succ, List.foldrM_append] at h
    rw [List.range_succ, List.foldr_append]
    simp only [List.foldrM_cons, List.foldrM_nil, List.foldr_cons, List.foldr_nil] at h ⊢
    rw [except_bind_ok] at h
    obtain ⟨b1, h1, h⟩ := h
    rw [except_bind_ok] at h1
    obtain ⟨b2, h2, h1⟩ := h1
    simp only [pure_ok_iff] at h2
    subst h2
    exact foldrM_range_inv P F G (hs N (by omega) _ _ _ h0 h1) (fun k hk => hs k (by omega)) h

/-! ### One node's send -/

/-- A zero cotangent sends zeros. -/
theorem send_zero (env : Env ℝ) (at_ : Nat → Tensor ℝ) (k : Nat) {dy : Tensor ℝ} (hdy : ∀ cc, dy cc = 0) :
    ∀ x ∈ t.send env at_ k dy, ∀ cc, x.2 cc = 0 := by
  have hz : ∀ (ls : List Nat) (F : Tensor ℝ) cc, boxSum env.ext ls (fun c => dy c * F c) cc = 0 := fun ls F cc => by
    rw [Term.boxSum_congr env.ext ls cc (g := fun _ => 0) fun c' _ _ => by simp [hdy c'], Term.boxSum_zero]
  intro x hx cc
  unfold Valued.send at hx
  cases hnd : t.nd k <;> simp only [hnd] at hx
  all_goals try exact absurd hx List.not_mem_nil
  case ein ls args =>
    obtain ⟨⟨a, os⟩, -, rfl⟩ := List.mem_map.1 hx
    exact hz _ _ cc
  case co ls fn args =>
    split at hx
    · obtain ⟨⟨a, j⟩, -, rfl⟩ := List.mem_map.1 hx
      exact hz _ _ cc
    · exact absurd hx List.not_mem_nil
  case red ls over a b =>
    split at hx <;> simp only [List.mem_singleton, List.not_mem_nil] at hx
    all_goals first | (subst hx; simp [hdy]) | skip
  case move ls es =>
    rcases es with _ | ⟨⟨a, axes, act⟩, _ | _⟩ <;> simp only [List.mem_singleton, List.not_mem_nil] at hx
    subst hx
    refine (Term.boxSum_congr env.ext _ cc (g := fun _ => 0) fun c' _ _ => ?_).trans (Term.boxSum_zero _ _ _)
    simp only [Term.sendAt, hdy]
    split <;> simp

theorem rel_zero {P : Nat → Prop} {R : Nat → Cot → Tensor ℝ → Prop} :
    ∀ {Ls : List (Nat × Tensor ℝ)}, (∀ x ∈ Ls, ∀ cc, x.2 cc = 0) → Rel P R [] Ls
  | [], _ => .nil
  | _ :: _, h => .term (fun _ => h _ List.mem_cons_self) (rel_zero fun x hx => h x (List.mem_cons_of_mem _ hx))

/-- A `filterMapM` against a `map`: each kept entry related to the term's, each dropped one zero where `P` holds. -/
theorem rel_filterMapM {P : Nat → Prop} {R : Nat → Cot → Tensor ℝ → Prop} {ι κ : Type} (G : ι → Nat × Tensor ℝ)
    (π : ι → κ) (F : κ → Except Refusal (Option (Nat × Cot))) :
    ∀ {l : List ι} {out : List (Nat × Cot)}, (∀ i ∈ l, ∀ o, F (π i) = .ok o →
      (o = none → P (G i).1 → ∀ cc, (G i).2 cc = 0) ∧ ∀ a d, o = some (a, d) → a = (G i).1 ∧ (P a → R a d (G i).2)) →
      (l.map π).filterMapM F = .ok out → Rel P R out (l.map G)
  | [], out, _, h => by
    simp only [List.map_nil, List.filterMapM_nil, pure_ok_iff] at h
    subst h
    exact .nil
  | i :: l, out, hF, h => by
    rw [List.map_cons, List.filterMapM_cons, except_bind_ok] at h
    obtain ⟨o, ho, h⟩ := h
    obtain ⟨h0, h1⟩ := hF i List.mem_cons_self o ho
    have ih : ∀ {out}, (l.map π).filterMapM F = .ok out → Rel P R out (l.map G) := fun h =>
      rel_filterMapM G π F (fun j hj => hF j (List.mem_cons_of_mem _ hj)) h
    rcases o with _ | ⟨a, d⟩
    · exact .term (h0 rfl) (ih h)
    · simp only at h
      rw [except_bind_ok] at h
      obtain ⟨rest, hr, h⟩ := h
      simp only [pure_ok_iff] at h
      subst h
      obtain ⟨rfl, hR⟩ := h1 a d rfl
      exact .pair hR (ih hr)

variable {D : String}

/-- The nodes the compiler's sweep tracks. -/
abbrev Trk (c : Cert) (g : GOp) (t : Valued) (D : String) (cs : Array Cls) (a : Nat) : Prop :=
  (ctxOf c g t D).tracked cs a = true

/-- The relation the sweep keeps at a node. -/
abbrev BRel (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (g : GOp)
    (t : Valued) (L : Fin μ.dOut → ℝ) (cs : Array Cls) : Nat → Cot → Tensor ℝ → Prop :=
  fun a d f => BInv c p μ y W g t L a (cs.getD a default) d f

theorem send_red (S : Setup c p y g t n D) {cs : Array Cls} {k a : Nat} {ls over : List Nat} {b : Bool}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .red ls over a b) (hw : Wit c g t (cs.getD · default) k)
    (hfa : FInv c p μ y W g t a (cs.getD a default))
    {d : Expr} {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t L k (cs.getD k default) (.scal d xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.scal d xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  obtain ⟨hmax, hrow, hscal⟩ := hw.2 ls over a b hnd
  obtain ⟨hw', hvk, hnodup, -⟩ := t.red_ok (t.evaluable_node S.ev hk).1 hnd
  have hδ := move_one S.ev S.move hk (Or.inr ⟨ls, over, b, hnd⟩)
  have hond : over.Nodup := hnodup.of_append_right
  set env := envOf c p μ y W g t
  have hT : t.send env (t.v env) k dyT =
      [(a, if hw' = .mean then fun cc => dyT cc / (Valued.count env.ext over : ℝ) else dyT)] := by
    unfold Valued.send
    rw [hnd]
    simp only
    rw [hvk]
    cases hw' <;> simp_all
  have hmean : (ctxOf c g t D).isMean k = decide (hw' = .mean) := by
    simp only [Ctx.isMean, hvk]
    cases hw' <;> simp_all
  rw [hT]
  unfold Ctx.send at h
  simp only [hnd] at h
  by_cases ht : Trk c g t D cs a
  · simp only [Trk] at ht
    simp only [ht, Bool.not_true, Bool.false_eq_true, if_false] at h
    split at h
    · rename_i w e x hcl
      simp only [pure_ok_iff] at h
      subst h
      obtain ⟨hwo, hun⟩ := hrow w e x hcl
      refine .pair (fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩) .nil
      have hdy := hB.2 cc ⟨cc w, hc⟩
      rw [hδ] at hdy
      rw [hmean]
      cases hw'
      · simp only [reduceCtorEq, if_false, decide_false, Bool.false_eq_true]
        exact hdy
      · have haxw := (oneOf_mem (show oneOf (axAt c g t) Ax.width (t.labelsOf a) = some w from ?_)).2.1
        · have hcount := count_row env.ext hond hwo (envOf_ext_width c p μ y W g t haxw) fun l hl hlw =>
            envOf_ext_unit c p μ y W g t (units_mem hun (List.mem_erase_of_ne hlw |>.2 hl))
          simp only [if_true, decide_true]
          rw [hdy, hcount]
          have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
          push_cast
          rw [show (xd : ℝ) - 1 + nodeMove c y g t a = ((xd : ℝ) + nodeMove c y g t a) - 1 by ring,
            Real.rpow_sub_one hn'.ne']
          ring
        · rw [hcl] at hfa
          exact hfa.1
      · exact absurd hvk hmax
    · rename_i e x hcl
      simp only [pure_ok_iff] at h
      subst h
      have hcount := count_ones env.ext fun l hl => envOf_ext_unit c p μ y W g t (units_mem (hscal e x hcl) hl)
      refine .pair (fun _ => ⟨⟨e, x, hcl⟩, fun cc i => ?_⟩) .nil
      cases hw' <;> simp [hcount, hB.2 cc i, hδ]
    · refuse h
  · simp only [Trk] at ht
    simp only [ht, Bool.not_false, ite_true, pure_ok_iff] at h
    subst h
    exact .term (fun h' => absurd h' ht) .nil

/-! ### Contractions -/

theorem leaveOut_fst (l : List Nat) : (Term.leaveOut l).map Prod.fst = l := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [Term.leaveOut, List.map_cons, List.map_map]
    congr 1

/-- What a contraction of a tracked row `a` (width `w`) with leaf `lf` (labels `[b, w]`) sends `a`: over the node's
    labels `a` lacks, which are `b` and units. -/
theorem ein_split (S : Setup c p y g t n D) {k a lf b w : Nat} {ls args os : List Nat} {r : Ax} (hr : r ≠ Ax.unit)
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hlf : ∃ ls', t.nd lf = .leaf ls') (ha : ∀ ls', t.nd a ≠ .leaf ls') (hos : (a, os) ∈ Term.leaveOut args)
    (hlfk : lf < k) (hlb : t.labelsOf lf = [b, w]) (hsum : t.summed ls args = [w])
    (haw : oneOf (axAt c g t) .width (t.labelsOf a) = some w) (hb : oneOf (axAt c g t) r ls = some b) :
    os = [lf] ∧ (ls ++ t.summed ls args).filter (fun l => !(t.labelsOf a).contains l) =
        ls.filter (fun l => !(t.labelsOf a).contains l) ∧ (ls.filter (fun l => !(t.labelsOf a).contains l)).Nodup ∧
      b ∈ ls.filter (fun l => !(t.labelsOf a).contains l) ∧
      ∀ l ∈ ls.filter (fun l => !(t.labelsOf a).contains l), l ≠ b → axAt c g t l = some Ax.unit := by
  have hne : a ≠ lf := fun h => by
    obtain ⟨ls', h'⟩ := hlf
    exact ha ls' (h ▸ h')
  have hbw : b ≠ w := by
    have := (t.evaluable_node S.ev (hlfk.trans hk)).2.2
    rw [hlb] at this
    simpa using this
  have hwa := oneOf_mem haw
  have hbo := oneOf_mem hb
  have hba : b ∉ t.labelsOf a := fun h => hbw (hwa.2.2 b h (by rw [hbo.2.1]; simpa using hr))
  refine ⟨?_, ?_, (t.evaluable_node S.ev hk).2.2 |> fun h => ?_, ?_, fun l hl hlb' => ?_⟩
  · rcases hargs with rfl | rfl <;> simp [Term.leaveOut, hne] at hos <;> exact hos
  · rw [List.filter_append, hsum]
    simp [hwa.1]
  · simp only [Valued.labelsOf, hnd, Term.Node.labels] at h
    exact h.filter _
  · exact List.mem_filter.2 ⟨hbo.1, by simpa using hba⟩
  · by_contra hu
    exact hlb' (hbo.2.2 l (List.mem_filter.1 hl).1 hu)

/-- The term's send at a contraction: each operand gets the box sum of the cotangent times the others. -/
theorem send_ein_eq {k : Nat} {ls args : List Nat} (hnd : t.nd k = .ein ls args) (env : Env ℝ) (dy : Tensor ℝ) :
    t.send env (t.v env) k dy = (Term.leaveOut args).map fun x => (x.1, boxSum env.ext
      ((ls ++ t.summed ls args).filter fun l => !(t.labelsOf x.1).contains l)
        fun c => dy c * prodList (x.2.map (t.v env · c))) := by
  unfold Valued.send
  rw [hnd]

theorem send_ein_row (S : Setup c p y g t n D) {cs : Array Cls} {k : Nat} {ls args : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) (hw : Wit c g t (cs.getD · default) k)
    {w0 : Nat} {d : Expr} {xd : ℚ} {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t L k (cs.getD k default) (.row w0 d xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.row w0 d xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hδ := move_ein S.ev S.move hk hnd
  obtain ⟨⟨e0, x0, hk0⟩, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  unfold Ctx.send at h
  simp only [hnd] at h
  rw [send_ein_eq hnd]
  rw [← leaveOut_fst args] at h
  refine rel_filterMapM _ Prod.fst _ ?_ h
  rintro ⟨a, os⟩ hmem o ho
  simp only at ho ⊢
  have hmem' := (Valued.mem_leaveOut hmem).1
  by_cases ht : Trk c g t D cs a
  swap
  · simp only [Trk] at ht
    simp only [ht, Bool.not_false, ite_true, pure_ok_iff] at ho
    subst ho
    exact ⟨fun _ hP => absurd hP ht, fun _ _ h => by cases h⟩
  have ht' := ht
  simp only [Trk] at ht'
  simp only [ht', Bool.not_true, Bool.false_eq_true, ite_false] at ho
  split at ho
  swap
  · refuse ho
  rename_i w e x hcl
  simp only [Entries.lookup, liftE_except] at ho
  rw [except_bind_ok] at ho
  obtain ⟨q, hq, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨mt, hmt, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨jj, hjj, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  have hq' : g.param = some q := param_ok hq
  obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ := hw.1 ls args hnd a hmem' w e x hcl
  obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  have hbx : axAt c g t b = some Ax.width ∧ oneOf (axAt c g t) Ax.width ls = some b := by
    rcases hcase with hc1 | ⟨hbx, hbo⟩
    · exact hc1
    · have h1 := oneOf_mem hfk.1
      have h2 := oneOf_mem hbo
      rw [Valued.labelsOf, hnd, Term.Node.labels] at h1
      have := h2.2.2 w0 h1.1 (by rw [h1.2.1]; decide)
      subst this
      rw [h1.2.1] at hbx
      cases hbx
  obtain ⟨hbx, hbo⟩ := hbx
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain rfl : w0 = b := Option.some.inj ((hls ▸ hfk.1).symm.trans hbo)
  obtain ⟨rfl, hSx, hnd', hbS, hunits⟩ := ein_split S (by decide) hk hnd hargs hlf hnl hmem hlfk hlb hsum hfa.1 hbo
  have hwx := (oneOf_mem hfa.1).2.1
  have hbw : w0 ≠ w := by
    have := (t.evaluable_node S.ev (hlfk.trans hk)).2.2
    rw [hlb] at this
    simpa using this
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.choose_spec).1 hlfv
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  obtain ⟨hmidx, hmmem⟩ := idxIn_idxOf hmt
  have hsc := param_scale S.pos S.mem S.sh hq' hsg hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  have hins := (idxIn_ok hjj).1
  obtain ⟨ins, hins', hbe, htr⟩ := S.wf.instr jj (List.getElem?_eq_some_iff.1 hins).1
  rw [hins] at hins'
  obtain rfl := Option.some.inj hins'
  obtain ⟨htr, hmlt⟩ := htr rfl
  have hF : p.forward ≤ jj := by simpa using htr.symm
  have hmlt' : mt < p.matrices (modelAt c p μ y n) := by
    simp only [Prog.matrices, Prog.tape] at hmlt ⊢
    omega
  have hmlt0 : mt < p.matrices μ := hmlt'
  rw [hSx]
  have hpar : ∀ c' : Coord, ∀ (h1 : c' w0 < n), c' w = cc w →
      prodList ([lf].map (t.v env · c')) = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) *
        W (⟨mt, hmlt0⟩, ⟨c' w0, h1⟩, ⟨cc w, hc⟩) := fun c' h1 hcw => by
    rw [Term.prodList_eq]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, hlb, paramAt_leaf hq']
    rw [List.filter_cons_of_pos (by simp [hbx]), List.filter_cons_of_pos (by simp [hwx]), List.filter_nil]
    simp only [List.map_cons, List.map_nil, hbx, hwx, hlaw, hcw]
    rw [dif_pos ⟨h1, hc⟩, hidx, hsc]
    simp [Prog.square, hmmem, hmidx, hmlt0]
  rw [boxSum_row env.ext hnd' hbS (envOf_ext_width c p μ y W g t hbx)
    (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
    (G := fun i => (n : ℝ) ^ ((xd : ℝ) - -nodeMove c y g t k) * p.ev (modelAt c p μ y n) W d i *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * W (⟨mt, hmlt0⟩, i, ⟨cc w, hc⟩)))
    (P := fun c' => c' w = cc w) (fun c' hc' h1 => by rw [hdy c' h1, hpar c' h1 hc', sub_neg_eq_add])
    (fun c' l kk' hl hc' => by
      rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [(oneOf_mem hfa.1).1] at hl), hc']) cc rfl]
  rw [gvar_alg S.pos, Prog.ev_g p (modelAt c p μ y n) W S.wf (k := jj) (m := mt) (sc := kk) (e := d)
    (hins.trans (by simp [hF])) hmlt' hbe, ite_eq_left hF, Ops.linearT_apply, hδk]
  congr 1
  · push_cast
    ring_nf
  · congr 1
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- The loss gradient at the program's readout, as its seed reads it. -/
def lossAt (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) : Fin μ.dOut → ℝ :=
  (modelAt c p μ y n).loss fun r' => (modelAt c p μ y n).κ p.scale *
    coord (Prog.moments p (modelAt c p μ y n) W) (p.yStage μ.dOut r')

theorem ev_seed (kk : Nat) (j : Fin n) :
    p.ev (modelAt c p μ y n) W (.mul (.c kk) .seed) j =
      (modelAt c p μ y n).κ kk * ∑ r, lossAt c p μ y W r * p.readRows μ W r j := by
  rw [evAt_mulc]
  congr 1
  rw [show p.ev (modelAt c p μ y n) W .seed j = _ from p.rowMap_seed (modelAt c p μ y n) _ _]
  unfold Prog.seedAt lossAt Prog.readRows
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  exact Prog.exec_v_resc0 _ _ W (by unfold Prog.vectors; exact Nat.add_lt_add_left r.2 _) j

theorem send_ein_ro (S : Setup c p y g t n D) (hrf : rootFixed c g t = true) {cs : Array Cls} {k : Nat}
    {ls args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) (hw : Wit c g t (cs.getD · default) k)
    {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t (lossAt c p μ y W) k (cs.getD k default) (.ro xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.ro xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t (lossAt c p μ y W) cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hδ := move_ein S.ev S.move hk hnd
  obtain ⟨o, kk0, e0, x0, hk0, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  unfold Ctx.send at h
  simp only [hnd] at h
  rw [send_ein_eq hnd]
  rw [← leaveOut_fst args] at h
  refine rel_filterMapM _ Prod.fst _ ?_ h
  rintro ⟨a, os⟩ hmem o' ho
  simp only at ho ⊢
  have hmem' := (Valued.mem_leaveOut hmem).1
  by_cases ht : Trk c g t D cs a
  swap
  · simp only [Trk] at ht
    simp only [ht, Bool.not_false, ite_true, pure_ok_iff] at ho
    subst ho
    exact ⟨fun _ hP => absurd hP ht, fun _ _ h => by cases h⟩
  have ht' := ht
  simp only [Trk] at ht'
  simp only [ht', Bool.not_true, Bool.false_eq_true, ite_false, hk0] at ho
  rcases hcl : cs.getD a default with ⟨w, e, x⟩ | _ | _ | _ | _
  rotate_left
  all_goals try (simp only [hcl] at ho; refuse ho)
  simp only [hcl] at ho
  simp only [Entries.lookup, liftE_except] at ho
  rw [except_bind_ok] at ho
  obtain ⟨q, hq, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [except_bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  have hq' : g.param = some q := param_ok hq
  obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ := hw.1 ls args hnd a hmem' w e x hcl
  obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hbx : axAt c g t b = some Ax.fixed ∧ oneOf (axAt c g t) Ax.fixed ls = some b := by
    rcases hcase with ⟨hbx, hbo⟩ | hc2
    · have h1 := oneOf_mem hfk.1
      have h2 := oneOf_mem hbo
      rw [hls] at h1
      have := h2.2.2 o h1.1 (by rw [h1.2.1]; decide)
      subst this
      rw [h1.2.1] at hbx
      cases hbx
    · exact hc2
  obtain ⟨hbx, hbo⟩ := hbx
  obtain rfl : o = b := Option.some.inj ((hls ▸ hfk.1).symm.trans hbo)
  obtain ⟨rfl, hSx, hnd', hbS, hunits⟩ := ein_split S (by decide) hk hnd hargs hlf hnl hmem hlfk hlb hsum hfa.1 hbo
  have hwx := (oneOf_mem hfa.1).2.1
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.choose_spec).1 hlfv
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  have hsc := param_scale S.pos S.mem S.sh hq' hsg hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  rw [hSx]
  have hpar : ∀ c' : Coord, ∀ (h1 : c' o < μ.dOut), c' w = cc w →
      prodList ([lf].map (t.v env · c')) = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) *
        p.readRows μ W ⟨c' o, h1⟩ ⟨cc w, hc⟩ := fun c' h1 hcw => by
    rw [Term.prodList_eq]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, hlb, paramAt_leaf hq']
    rw [List.filter_cons_of_pos (by simp [hbx]), List.filter_cons_of_pos (by simp [hwx]), List.filter_nil]
    simp only [List.map_cons, List.map_nil, hbx, hwx, hlaw, hcw]
    rw [dif_pos ⟨h1, hc⟩, hidx, hsc]
  rw [boxSum_row env.ext hnd' hbS (envOf_ext_fixed_root c p μ y W g t hbx hrf)
    (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
    (G := fun r => (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) * lossAt c p μ y W r *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.readRows μ W r ⟨cc w, hc⟩))
    (P := fun c' => c' w = cc w) (fun c' hc' h1 => by rw [hdy c' h1, hpar c' h1 hc'])
    (fun c' l kk' hl hc' => by
      rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [(oneOf_mem hfa.1).1] at hl), hc']) cc rfl]
  rw [ev_seed, hδk, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have : (n : ℝ) ^ (((xd + sg : ℚ) : ℝ) + nodeMove c y g t a) =
      (n : ℝ) ^ ((xd : ℝ) + (nodeMove c y g t a + factorMove c y g)) * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) := by
    rw [← Real.rpow_add hn']
    push_cast
    ring_nf
  rw [this]
  ring

end Bwd

end TensorEngine.Core.Netsor
