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
    power times the loss gradient `L` at its fixed coordinate (the op's output fixed: it is the readout). -/
def BInv (k : Nat) (cl : Cls) : Cot → Tensor ℝ → Prop
  | .zero, T => ∀ cc, T cc = 0
  | .row w e x, T => (∃ e' x', cl = .row w e' x') ∧ ∀ (cc : Coord) (h : cc w < n),
      T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W e ⟨cc w, h⟩
  | .scal e x, T => (∃ e' x', cl = .scal e' x') ∧ ∀ (cc : Coord) (i : Fin n),
      T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W e i
  | .band o ds x, T => (∃ es y, cl = .band o es y ∧ ds.size = es.size) ∧
      ∀ (cc : Coord), cc o < ds.size → ∀ i : Fin n,
        T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) *
          p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD (cc o) (.lit 0)) i
  | .rows o w ds x, T => (∃ es y, cl = .rows o w es y ∧ ds.size = es.size) ∧
      ∀ (cc : Coord) (h : cc w < n), cc o < ds.size →
        T cc = (n : ℝ) ^ ((x : ℝ) + nodeMove c y g t k) *
          p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD (cc o) (.lit 0)) ⟨cc w, h⟩
  | .ro x, T => ∃ o kk e' x', cl = .ro o kk e' x' ∧ rootFixed c g t = true ∧ ∀ (cc : Coord) (h : cc o < μ.dOut),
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
    | scal _ _ | ro _ | band _ _ _ | rows _ _ _ _ =>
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
    | row _ _ _ | ro _ | band _ _ _ | rows _ _ _ _ =>
      simp only [Ctx.Cot.plus] at h
      refuse h
  | ro _ | band _ _ _ | rows _ _ _ _ =>
    cases b with
    | zero => exact hz' h hb
    | row _ _ _ | scal _ _ | ro _ | band _ _ _ | rows _ _ _ _ =>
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
    simp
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
    rw [List.foldlM_cons, Time.bind_ok] at h
    obtain ⟨cs1, h1, h⟩ := h
    simp only [liftE_except] at h1
    rw [Time.bind_ok] at h1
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
    rw [Time.bind_ok] at h
    obtain ⟨b1, h1, h⟩ := h
    rw [Time.bind_ok] at h1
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
    all_goals subst hx
    all_goals simp [hdy]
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
    rw [List.map_cons, List.filterMapM_cons, Time.bind_ok] at h
    obtain ⟨o, ho, h⟩ := h
    obtain ⟨h0, h1⟩ := hF i List.mem_cons_self o ho
    have ih : ∀ {out}, (l.map π).filterMapM F = .ok out → Rel P R out (l.map G) := fun h =>
      rel_filterMapM G π F (fun j hj => hF j (List.mem_cons_of_mem _ hj)) h
    rcases o with _ | ⟨a, d⟩
    · exact .term (h0 rfl) (ih h)
    · simp only at h
      rw [Time.bind_ok] at h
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
  obtain ⟨hmax, hrow, hscal, -⟩ := hw.2 ls over a b hnd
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

/-- What a contraction of a tracked row `a` (width `w`) with leaf `lf` (packed labels `[b, w]`) sends `a`: over the node's
    labels `a` lacks, which are `b` and units. -/
theorem ein_split (S : Setup c p y g t n D) {s : Ax} {k a lf b w : Nat} {ls args os : List Nat} {r : Ax} (hr : r ≠ Ax.unit)
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args) (hargs : args = [a, lf] ∨ args = [lf, a])
    (hlf : ∃ ls', t.nd lf = .leaf ls') (ha : ∀ ls', t.nd a ≠ .leaf ls') (hos : (a, os) ∈ Term.leaveOut args)
    (hlfk : lf < k) (hlb : (t.labelsOf lf).filter (axAt c g t · != some Ax.unit) = [b, w])
    (hsum : ∀ l ∈ t.summed ls args, l ∈ t.labelsOf a)
    (haw : oneOf (axAt c g t) s (t.labelsOf a) = some w) (hb : oneOf (axAt c g t) r ls = some b) :
    os = [lf] ∧ (ls ++ t.summed ls args).filter (fun l => !(t.labelsOf a).contains l) =
        ls.filter (fun l => !(t.labelsOf a).contains l) ∧ (ls.filter (fun l => !(t.labelsOf a).contains l)).Nodup ∧
      b ∈ ls.filter (fun l => !(t.labelsOf a).contains l) ∧
      ∀ l ∈ ls.filter (fun l => !(t.labelsOf a).contains l), l ≠ b → axAt c g t l = some Ax.unit := by
  have hne : a ≠ lf := fun h => by
    obtain ⟨ls', h'⟩ := hlf
    exact ha ls' (h ▸ h')
  have hbw : b ≠ w := by
    have := (t.evaluable_node S.ev (hlfk.trans hk)).2.2.filter (axAt c g t · != some Ax.unit)
    rw [hlb] at this
    simpa using this
  have hwa := oneOf_mem haw
  have hbo := oneOf_mem hb
  have hba : b ∉ t.labelsOf a := fun h => hbw (hwa.2.2 b h (by rw [hbo.2.1]; simpa using hr))
  refine ⟨?_, ?_, (t.evaluable_node S.ev hk).2.2 |> fun h => ?_, ?_, fun l hl hlb' => ?_⟩
  · rcases hargs with rfl | rfl <;> simp [Term.leaveOut, hne] at hos <;> exact hos
  · have he : (t.summed ls args).filter (fun l => !(t.labelsOf a).contains l) = [] :=
      List.filter_eq_nil_iff.mpr fun l hl => by simp [hsum l hl]
    rw [List.filter_append, he, List.append_nil]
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

theorem ein_out {ax : Nat → Option Ax} {ls : List Nat} {b o : Nat} {r : Ax} (hr : r ≠ .unit)
    (h : ∃ r', oneOf ax r' ls = some b) (ho : oneOf ax r ls = some o) :
    ax b = some r ∧ oneOf ax r ls = some b := by
  obtain ⟨r', hb⟩ := h
  obtain ⟨hm, ha, -⟩ := oneOf_mem ho
  obtain rfl := (oneOf_mem hb).2.2 o hm (by rw [ha]; simpa using hr)
  exact ⟨ha, ho⟩

/-- A row node's contraction reads a plain matrix: a block of square matrices outputs a band of rows. -/
theorem einW_node {k : Nat} {ls args : List Nat} (hnd : t.nd k = .ein ls args) {a w : Nat} {r : Ax} {v : Nat}
    (hv : oneOf (axAt c g t) r (t.labelsOf k) = some v)
    (h : EinW c g t ls args a w ∨ ∃ o b, bandRow (axAt c g t) ls = some (o, b)) : EinW c g t ls args a w := by
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  rcases h with h | ⟨o, b, hb⟩
  · exact h
  · rw [hls] at hv
    rw [bandRow_oneOf hv] at hb
    cases hb

theorem leaveOut_pair {args os : List Nat} {a lf : Nat} (hos : (a, os) ∈ Term.leaveOut args)
    (h : args = [a, lf] ∨ args = [lf, a]) (hne : a ≠ lf) : os = [lf] := by
  rcases h with rfl | rfl <;> simp [Term.leaveOut, hne] at hos <;> exact hos

theorem filter_summed {ls args : List Nat} {a : Nat} (hsum : ∀ l ∈ t.summed ls args, l ∈ t.labelsOf a) :
    (ls ++ t.summed ls args).filter (fun l => !(t.labelsOf a).contains l) =
      ls.filter (fun l => !(t.labelsOf a).contains l) := by
  have he : (t.summed ls args).filter (fun l => !(t.labelsOf a).contains l) = [] :=
    List.filter_eq_nil_iff.mpr fun l hl => by simp [hsum l hl]
  rw [List.filter_append, he, List.append_nil]

theorem FInv.rows_at {k o w : Nat} {es : Array Expr} {x : ℚ} (h : FInv c p μ y W g t k (.rows o w es x))
    {cc : Coord} {i : Fin n} (hi : cc w = i) (hr : cc o < es.size) :
    t.v (envOf c p μ y W g t) k cc = (n : ℝ) ^ ((x : ℝ) - nodeMove c y g t k) *
      p.ev p.zeroVec (modelAt c p μ y n) W (es.getD (cc o) (.lit 0)) i := by
  obtain ⟨iv, hiv⟩ := i
  simp only at hi
  subst hi
  exact h.2.2 cc hiv hr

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
  next f es x hcl =>
    simp only [liftE_except] at ho
    rw [Time.bind_ok] at ho
    obtain ⟨q, hq, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨j, hj, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨kk, hkk, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨ds, hds, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨sg, hsg, ho⟩ := ho
    simp only [pure_ok_iff] at ho
    subst ho
    obtain ⟨hsize, he⟩ := analyse_eq (μ := μ) (W := W) (c := c) (y := y) S.wf hj hds
    refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
    simp only [Option.some.injEq, Prod.mk.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    refine ⟨rfl, fun _ => ⟨⟨es, x, hcl, hsize⟩, fun cc hc i => ?_⟩⟩
    have hq' : g.param = some q := param_ok hq
    obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ :=
      einW_node hnd hfk.1 (hw.1 ls args hnd a hmem' f (by simp only [hcl, Cls.lane]))
    obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
    have hfa := hfi a ((hops a hmem').trans hk)
    rw [hcl] at hfa
    have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
    have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
    have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
    obtain ⟨hbx, hbo⟩ := ein_out (r := .width) (o := w0) (by decide) hcase (hls ▸ hfk.1)
    obtain rfl : w0 = b := Option.some.inj ((hls ▸ hfk.1).symm.trans hbo)
    obtain ⟨rfl,hSx,hnd',hbS,hunits⟩ := ein_split S (by decide) hk hnd hargs hlf hnl hmem hlfk hlb hsum hfa.1 hbo
    have hfx := (oneOf_mem hfa.1).2.1
    have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf.choose_spec).1 hlfv
    have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
      rw [hδ]
      rcases hargs with rfl | rfl <;> simp [hδlf, add_comm]
    obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
    have hsc := param_scale S.pos S.mem S.sh hq' hsg hmem (μ := μ) (y := y)
    rw [hidx] at hsc
    rw [hSx, he _ (hsize ▸ hc) i]
    have hpar : ∀ c' : Coord, ∀ (h1 : c' w0 < n), c' f = cc f →
        prodList ([lf].map (t.v env · c')) = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) *
          p.column μ W q₀ (cc f) ⟨c' w0, h1⟩ := fun c' h1 hcf => by
      rw [Term.prodList_eq]
      simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
      rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, paramAt_leaf hq', hlb]
      simp only [List.map_cons, List.map_nil, hbx, hfx, hlaw, hcf]
      rw [hidx, hsc, coord, dif_pos h1]
    rw [boxSum_row env.ext hnd' hbS (envOf_ext_width c p μ y W g t hbx)
      (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
      (G := fun z => (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W d z *
        ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.column μ W q₀ (cc f) z))
      (P := fun c' => c' f = cc f) (fun c' hc' h1 => by rw [hdy c' h1, hpar c' h1 hc'])
      (fun c' l kk' hl hc' => by
        rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [(oneOf_mem hfa.1).1] at hl), hc']) cc rfl]
    rw [← sub_neg_eq_add (xd : ℝ) (nodeMove c y g t k), ro_alg S.pos, hδk]
    push_cast
    ring_nf
  split at ho
  next ob wb esb xb hcl =>
    simp only [liftE_except] at ho
    rw [Time.bind_ok] at ho
    obtain ⟨⟨q, o', b⟩, hblk, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨kk, hkk, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨mt, hmt, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨sg, hsg, ho⟩ := ho
    rw [Time.bind_ok] at ho
    obtain ⟨js, hjs, ho⟩ := ho
    simp only [pure_ok_iff] at ho
    subst ho
    obtain ⟨hjsz, hins⟩ := emitBlocks_ok hjs
    have hfa := hfi a ((hops a hmem').trans hk)
    rw [hcl] at hfa
    refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
    simp only [Option.some.injEq, Prod.mk.injEq] at hsome
    obtain ⟨rfl, rfl⟩ := hsome
    refine ⟨rfl, fun _ => ⟨⟨esb, xb, hcl, by rw [Array.size_map, hjsz, hfa.2.1]⟩, fun cc hc hr => ?_⟩⟩
    rw [Array.size_map, hjsz] at hr
    obtain ⟨hq, hlaw, hargs, ⟨ls', hlf⟩, hlfv, hsum, hfan, hshape, -⟩ := block_ok hblk
    obtain ⟨hsb, hbo⟩ := hshape rfl
    simp only [ctxOf, ← axAt_eq S.wd, leaveOut_fst] at hq hlaw hlf hlfv hfan hsb hbo hsum hargs
    set lf := Ctx.other args a
    have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
    obtain rfl : b = w0 := (Option.some.inj ((hls ▸ hfk.1).symm.trans hbo)).symm
    obtain ⟨hoa, hwa, hoax, hwax, hau⟩ := bandRow_spec hfa.1
    obtain ⟨hos, hws, hosx, -, -⟩ := bandRow_spec hsb
    have hsuma := hsum a hmem'
    obtain rfl : ob = o' := by
      rcases hau o' (hsuma o' hos) (by rw [hosx]; decide) with h' | h'
      · exact h'.symm
      · rw [h', hwax] at hosx
        cases hosx
    obtain ⟨hbl, hbx, hbu⟩ := oneOf_mem hbo
    have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
    have hne : a ≠ lf := fun h' => hnl ls' (h' ▸ hlf)
    have hargs' : args = [a, lf] ∨ args = [lf, a] := hargs
    have hlfk : lf < k := hops lf (by rcases hargs' with h' | h' <;> rw [h'] <;> simp)
    obtain rfl := leaveOut_pair hmem hargs' hne
    have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf).1 hlfv
    have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
      rw [hδ]
      rcases hargs' with h' | h' <;> rw [h'] <;> simp [hδlf, add_comm]
    obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
    have hsc := param_scale S.pos S.mem S.sh hq hsg hmem (μ := μ) (y := y)
    rw [hidx] at hsc
    have hba : b ∉ t.labelsOf a := fun h' => by
      rcases hau b h' (by rw [hbx]; decide) with h'' | h''
      · rw [h'', hoax] at hbx
        cases hbx
      · exact (t.mem_summed.mp (show b ∈ t.summed ls args by rw [h'']; exact hws)).2 hbl
    have hnd' : (ls.filter fun l => !(t.labelsOf a).contains l).Nodup := by
      have h' := (t.evaluable_node S.ev hk).2.2
      simp only [Valued.labelsOf, hnd, Term.Node.labels] at h'
      exact h'.filter _
    obtain ⟨hm, htr, hg⟩ := ev_gvar (μ := μ) (W := W) (c := c) (y := y) S.wf (hins (cc ob) hr)
    have hF : p.forward ≤ js.getD (cc ob) 0 := by simpa using htr.symm
    rw [filter_summed hsuma, getD_map_g (by rw [hjsz]; exact hr), hg ⟨cc wb, hc⟩]
    simp only [show decide (p.forward ≤ js.getD (cc ob) 0) = true from by simpa using hF, ite_true,
      ← blockAt_eq hmt hr hm, Fin.val_mk]
    rw [boxSum_row env.ext hnd' (List.mem_filter.2 ⟨hbl, by simpa using hba⟩) (envOf_ext_width c p μ y W g t hbx)
      (fun l hl hlb' => envOf_ext_unit c p μ y W g t (Classical.byContradiction fun hu =>
        hlb' (hbu l (List.mem_filter.1 hl).1 hu)))
      (G := fun j => (n : ℝ) ^ ((xd : ℝ) - -nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W d j *
        ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.blockAt μ W q (cc ob) j (cc wb)))
      (P := fun z => z ob = cc ob ∧ z wb = cc wb) (fun z hz h1 => by
        rw [hdy z h1, sub_neg_eq_add, Term.prodList_eq]
        simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
        rw [v_param S (hlfk.trans hk) ⟨⟨ls', hlf⟩, hlfv⟩, paramAt_block hq hlaw hfan, hidx, hsc, hz.1, hz.2])
      (fun z l kk' hl hz => by
        have hl' := (List.mem_filter.1 hl).2
        exact ⟨by rw [Term.Coord.set_ne _ _ (fun h' => by subst h'; simp [hoa] at hl'), hz.1],
          by rw [Term.Coord.set_ne _ _ (fun h' => by subst h'; simp [hwa] at hl'), hz.2]⟩) cc ⟨rfl, rfl⟩]
    rw [gvar_alg S.pos, hδk]
    push_cast
    ring_nf
  split at ho
  swap
  · refuse ho
  rename_i w e x hcl
  simp only [Entries.lookup, liftE_except] at ho
  rw [Time.bind_ok] at ho
  obtain ⟨q, hq, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨mt, hmt, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨jj, hjj, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  have hq' : g.param = some q := param_ok hq
  obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ := einW_node hnd hfk.1 (hw.1 ls args hnd a hmem' w (by simp only [hcl, Cls.lane]))
  obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨hbx, hbo⟩ := ein_out (r := .width) (o := w0) (by decide) hcase (hls ▸ hfk.1)
  obtain rfl : w0 = b := Option.some.inj ((hls ▸ hfk.1).symm.trans hbo)
  obtain ⟨rfl, hSx, hnd', hbS, hunits⟩ := ein_split S (by decide) hk hnd hargs hlf hnl hmem hlfk hlb hsum hfa.1 hbo
  have hwx := (oneOf_mem hfa.1).2.1
  have hbw : w0 ≠ w := by
    have := (t.evaluable_node S.ev (hlfk.trans hk)).2.2.filter (axAt c g t · != some Ax.unit)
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
    rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, paramAt_leaf hq', hlb]
    simp only [List.map_cons, List.map_nil, hbx, hwx, hlaw, hcw]
    rw [dif_pos ⟨h1, hc⟩, hidx, hsc]
    simp [Prog.square, hmmem, hmidx, hmlt0]
  rw [boxSum_row env.ext hnd' hbS (envOf_ext_width c p μ y W g t hbx)
    (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
    (G := fun i => (n : ℝ) ^ ((xd : ℝ) - -nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W d i *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * W (⟨mt, hmlt0⟩, i, ⟨cc w, hc⟩)))
    (P := fun c' => c' w = cc w) (fun c' hc' h1 => by rw [hdy c' h1, hpar c' h1 hc', sub_neg_eq_add])
    (fun c' l kk' hl hc' => by
      rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [(oneOf_mem hfa.1).1] at hl), hc']) cc rfl]
  rw [gvar_alg S.pos, Prog.ev_g (z := p.zeroVec) p (modelAt c p μ y n) W S.wf (k := jj) (m := mt) (sc := kk) (e := d)
    (hins.trans (by simp [hF])) hmlt' hbe, ite_eq_left hF, Ops.linearT_apply, hδk]
  congr 1
  · push_cast
    ring_nf
  · congr 1
    exact Finset.sum_congr rfl fun i _ => mul_comm _ _

/-- A band of rows' cotangent sent through a block of square matrices to its row operand: one transposed G-var
    per block, summed. -/
theorem send_ein_rows (S : Setup c p y g t n D) {cs : Array Cls} {k : Nat} {ls args : List Nat}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default))
    {o0 w0 : Nat} {ds : Array Expr} {xd : ℚ} {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t L k (cs.getD k default) (.rows o0 w0 ds xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.rows o0 w0 ds xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hδ := move_ein S.ev S.move hk hnd
  obtain ⟨⟨es0, x0, hk0, hsize⟩, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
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
  simp only [ht', Bool.not_true, Bool.false_eq_true, ite_false] at ho
  split at ho
  swap
  · refuse ho
  rename_i v e x hcl
  simp only [liftE_except] at ho
  rw [Time.bind_ok] at ho
  obtain ⟨⟨q, o, b⟩, hblk, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨mt, hmt, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨js, hjs, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  obtain ⟨hjsz, hins⟩ := emitBlocks_ok hjs
  obtain ⟨hq, hlaw, hargs, ⟨ls', hlf⟩, hlfv, hsum, hfan, -, hshape⟩ := block_ok hblk
  obtain ⟨hsw, hbr⟩ := hshape rfl
  simp only [ctxOf, ← axAt_eq S.wd, leaveOut_fst] at hq hlaw hlf hlfv hfan hsw hbr hsum hargs
  set lf := Ctx.other args a
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj ((hls ▸ hfk.1).symm.trans hbr))
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  obtain ⟨hva, hvx, hvu⟩ := oneOf_mem hfa.1
  obtain ⟨hol, hbl, hox, hbx, hlu⟩ := bandRow_spec hbr
  obtain ⟨hvs, -, -⟩ := oneOf_mem hsw
  have hsuma := hsum a hmem'
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hne : a ≠ lf := fun h' => hnl ls' (h' ▸ hlf)
  have hargs' : args = [a, lf] ∨ args = [lf, a] := hargs
  have hlfk : lf < k := hops lf (by rcases hargs' with h' | h' <;> rw [h'] <;> simp)
  obtain rfl := leaveOut_pair hmem hargs' hne
  have hδlf := (move_leaf S.ev S.move (hlfk.trans hk) hlf).1 hlfv
  have hδk : nodeMove c y g t k = nodeMove c y g t a + factorMove c y g := by
    rw [hδ]
    rcases hargs' with h' | h' <;> rw [h'] <;> simp [hδlf, add_comm]
  obtain ⟨hidx, hmem⟩ := idxIn_idxOf hkk
  have hsc := param_scale S.pos S.mem S.sh hq hsg hmem (μ := μ) (y := y)
  rw [hidx] at hsc
  have hoa : o0 ∉ t.labelsOf a := fun h' => by
    rw [hvu o0 h' (by rw [hox]; decide), hvx] at hox
    cases hox
  have hba : w0 ∉ t.labelsOf a := fun h' => by
    have e := hvu w0 h' (by rw [hbx]; decide)
    exact (t.mem_summed.mp (show w0 ∈ t.summed ls args by rw [e]; exact hvs)).2 hbl
  have hnd' : (ls.filter fun l => !(t.labelsOf a).contains l).Nodup := by
    have h' := (t.evaluable_node S.ev hk).2.2
    simp only [Valued.labelsOf, hnd, Term.Node.labels] at h'
    exact h'.filter _
  have how : o0 ≠ w0 := fun h' => by rw [h', hbx] at hox; cases hox
  have hd : ds.size = countOf t o0 := hsize.trans hfk.2.1
  rw [filter_summed hsuma, ev_sum_gvars ⟨cc v, hc⟩ (F := fun r => (∑ l : Fin n, p.blockAt μ W q r l (cc v) *
      p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD r (.lit 0)) l) * ((modelAt c p μ y n).κ kk * (1 / Real.sqrt n)))
    (fun r hr => by
      obtain ⟨hm, htr, hg⟩ := ev_gvar (μ := μ) (W := W) (c := c) (y := y) S.wf (hins r (hjsz ▸ hr))
      have hF : p.forward ≤ js.getD r 0 := by simpa using htr.symm
      rw [hg ⟨cc v, hc⟩]
      simp only [show decide (p.forward ≤ js.getD r 0) = true from by simpa using hF, ite_true,
        ← blockAt_eq hmt (hjsz ▸ hr) hm, Fin.val_mk]), hjsz]
  rw [boxSum_band_row env.ext hnd' (List.mem_filter.2 ⟨hol, by simpa using hoa⟩)
    (List.mem_filter.2 ⟨hbl, by simpa using hba⟩) how ((envOf_ext_band hox).trans hd.symm)
    (envOf_ext_width c p μ y W g t hbx)
    (fun l hl hno hnw => envOf_ext_unit c p μ y W g t (Classical.byContradiction fun hu =>
      (hlu l (List.mem_filter.1 hl).1 hu).elim hno hnw))
    (G := fun r j => (n : ℝ) ^ ((xd : ℝ) - -nodeMove c y g t k) *
      p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD r (.lit 0)) j *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.blockAt μ W q r j (cc v)))
    (P := fun z => z v = cc v) (fun z hz hzo hzw => by
      rw [hdy z hzw hzo, sub_neg_eq_add, Term.prodList_eq]
      simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
      rw [v_param S (hlfk.trans hk) ⟨⟨ls', hlf⟩, hlfv⟩, paramAt_block hq hlaw hfan, hidx, hsc, hz])
    (fun z l kk' hl hz => by
      have hl' := (List.mem_filter.1 hl).2
      rw [Term.Coord.set_ne _ _ (fun h' => by subst h'; simp [hva] at hl'), hz]) cc rfl]
  rw [Fin.sum_univ_eq_sum_range (fun r => ∑ j : Fin n, (n : ℝ) ^ ((xd : ℝ) - -nodeMove c y g t k) *
      p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD r (.lit 0)) j *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.blockAt μ W q r j (cc v))),
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [gvar_alg S.pos, hδk]
  push_cast
  ring_nf

/-- A row cotangent through a reduction over a band of rows' band: the same row at every band coordinate. -/
theorem send_red_rows (S : Setup c p y g t n D) {cs : Array Cls} {k a : Nat} {ls over : List Nat} {b : Bool}
    (hk : k < t.term.nodes.size) (hnd : t.nd k = .red ls over a b) (hw : Wit c g t (cs.getD · default) k)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default))
    {w0 : Nat} {d : Expr} {xd : ℚ} {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t L k (cs.getD k default) (.row w0 d xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.row w0 d xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  obtain ⟨hmax, -, -, hrows⟩ := hw.2 ls over a b hnd
  obtain ⟨hw', hvk, hnodup, hlab⟩ := t.red_ok (t.evaluable_node S.ev hk).1 hnd
  have hδ := move_one S.ev S.move hk (Or.inr ⟨ls, over, b, hnd⟩)
  have hond : over.Nodup := hnodup.of_append_right
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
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
  obtain ⟨⟨e0, x0, hk0⟩, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  rw [hT]
  unfold Ctx.send at h
  simp only [hnd] at h
  by_cases ht : Trk c g t D cs a
  · simp only [Trk] at ht
    simp only [ht, Bool.not_true, Bool.false_eq_true, if_false] at h
    split at h
    · rename_i o w es x hcl
      simp only [pure_ok_iff] at h
      subst h
      obtain ⟨hoo, hun⟩ := hrows o w es x hcl
      have hfa := hfi a (((t.evaluable_node S.ev hk).2.1 a (by simp [hnd, Term.Node.operands])).trans hk)
      rw [hcl] at hfa
      obtain ⟨-, hwa, haxo, haxw, -⟩ := bandRow_spec hfa.1
      have hwo : w ∉ over := fun h' => by
        have := units_mem hun ((List.mem_erase_of_ne (fun e => by rw [e, haxo] at haxw; cases haxw)).2 h')
        rw [haxw] at this
        cases this
      obtain rfl : w0 = w := (oneOf_mem (hls ▸ hfk.1)).2.2 w (((hlab w).1 hwa).resolve_right hwo)
        (by rw [haxw]; decide) |>.symm
      have hext : env.ext o = es.size := (envOf_ext_band haxo).trans hfa.2.1.symm
      refine .pair (fun _ => ⟨⟨es, x, hcl, by simp⟩, fun cc hc hr => ?_⟩) .nil
      rw [Array.size_replicate] at hr
      have hdy' := hdy cc hc
      rw [hδ] at hdy'
      have hget : ∀ e' : Expr, (Array.replicate es.size e').getD (cc o) (.lit 0) = e' := fun e' => by
        simp [Array.getD_eq_getD_getElem?, hr]
      rw [hmean, hget]
      cases hw'
      · simp only [reduceCtorEq, if_false, decide_false, Bool.false_eq_true]
        exact hdy'
      · have hcount := count_row env.ext hond hoo hext fun l hl hlo =>
          envOf_ext_unit c p μ y W g t (units_mem hun (List.mem_erase_of_ne hlo |>.2 hl))
        simp only [if_true, decide_true, evAt_mul, evAt_lit]
        rw [hdy', hcount]
        push_cast
        ring
      · exact absurd hvk hmax
    · refuse h
  · simp only [Trk] at ht
    simp only [ht, Bool.not_false, ite_true, pure_ok_iff] at h
    subst h
    exact .term (fun h' => absurd h' ht) .nil

/-- The loss gradient at the program's readout, as its seed reads it. -/
def lossAt (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) : Fin μ.dOut → ℝ :=
  (modelAt c p μ y n).loss fun r' => (modelAt c p μ y n).κ p.scale *
    coord (Prog.moments p p.zeroVec (modelAt c p μ y n) W) (p.yStage μ.dOut r')

theorem ev_seed (kk : Nat) (j : Fin n) :
    p.ev p.zeroVec (modelAt c p μ y n) W (.mul (.c kk) .seed) j =
      (modelAt c p μ y n).κ kk * ∑ r, lossAt c p μ y W r * p.readRows p.zeroVec μ W r j := by
  rw [evAt_mulc]
  congr 1
  rw [show p.ev p.zeroVec (modelAt c p μ y n) W .seed j = _ from p.rowMap_seed (modelAt c p μ y n) _ _]
  unfold Prog.seedAt lossAt Prog.readRows
  refine Finset.sum_congr rfl fun r _ => ?_
  congr 1
  exact Prog.exec_v_resc0 _ _ W (by unfold Prog.vectors; exact Nat.add_lt_add_left r.2 _) j

theorem send_ein_ro (S : Setup c p y g t n D) {cs : Array Cls} {k : Nat}
    {ls args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) (hw : Wit c g t (cs.getD · default) k)
    {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t (lossAt c p μ y W) k (cs.getD k default) (.ro xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.ro xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t (lossAt c p μ y W) cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hδ := move_ein S.ev S.move hk hnd
  obtain ⟨o, kk0, e0, x0, hk0, hrf, hdy⟩ := hB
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
  rcases hcl : cs.getD a default with ⟨w, e, x⟩ | _ | _ | _ | _ | _ | _
  rotate_left
  all_goals try (simp only [hcl] at ho; refuse ho)
  simp only [hcl] at ho
  simp only [Entries.lookup, liftE_except] at ho
  rw [Time.bind_ok] at ho
  obtain ⟨q, hq, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  have hq' : g.param = some q := param_ok hq
  obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ := einW_node hnd hfk.1 (hw.1 ls args hnd a hmem' w (by simp only [hcl, Cls.lane]))
  obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨hbx, hbo⟩ := ein_out (r := .fixed) (o := o) (by decide) hcase (hls ▸ hfk.1)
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
        p.readRows p.zeroVec μ W ⟨c' o, h1⟩ ⟨cc w, hc⟩ := fun c' h1 hcw => by
    rw [Term.prodList_eq]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, paramAt_leaf hq', hlb]
    simp only [List.map_cons, List.map_nil, hbx, hwx, hlaw, hcw]
    rw [dif_pos ⟨h1, hc⟩, hidx, hsc]
  rw [boxSum_row env.ext hnd' hbS (envOf_ext_fixed_root c p μ y W g t hbx hrf)
    (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
    (G := fun r => (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) * lossAt c p μ y W r *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.readRows p.zeroVec μ W r ⟨cc w, hc⟩))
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

theorem send_ein_band (S : Setup c p y g t n D) {cs : Array Cls} {k : Nat}
    {ls args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .ein ls args)
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) (hw : Wit c g t (cs.getD · default) k)
    {o : Nat} {ds : Array Expr} {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t L k (cs.getD k default) (.band o ds xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.band o ds xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hδ := move_ein S.ev S.move hk hnd
  obtain ⟨⟨es, x0, hk0, hsize⟩, hdy⟩ := hB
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
  simp only [ht', Bool.not_true, Bool.false_eq_true, ite_false] at ho
  split at ho
  swap
  · refuse ho
  rename_i w e x hcl
  simp only [liftE_except] at ho
  rw [Time.bind_ok] at ho
  obtain ⟨q, hq, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨j, hj, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨kk, hkk, ho⟩ := ho
  rw [Time.bind_ok] at ho
  obtain ⟨sg, hsg, ho⟩ := ho
  simp only [pure_ok_iff] at ho
  subst ho
  refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  obtain ⟨rfl, rfl⟩ := hsome
  refine ⟨rfl, fun _ => ⟨⟨e, x, hcl⟩, fun cc hc => ?_⟩⟩
  have hq' : g.param = some q := param_ok hq
  obtain ⟨lf, b, q₀, hargs, hlf, hlfv, hlb, hsum, hq₀, hlaw, hcase⟩ := einW_node hnd hfk.1 (hw.1 ls args hnd a hmem' w (by simp only [hcl, Cls.lane]))
  obtain rfl : q₀ = q := Option.some.inj (hq₀.symm.trans hq')
  have hfa := hfi a ((hops a hmem').trans hk)
  rw [hcl] at hfa
  have hnl : ∀ ls', t.nd a ≠ .leaf ls' := fun ls' hl => by simp [Ctx.tracked, hl] at ht'
  have hlfk : lf < k := hops lf (by rcases hargs with rfl | rfl <;> simp)
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨hbx, hbo⟩ := ein_out (r := .band) (o := o) (by decide) hcase (hls ▸ hfk.1)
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
  have hpar : ∀ c' : Coord, ∀ (h1 : c' o < ds.size), c' w = cc w →
      prodList ([lf].map (t.v env · c')) = (modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) *
        p.column μ W q₀ (c' o) ⟨cc w, hc⟩ := fun c' h1 hcw => by
    rw [Term.prodList_eq]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one]
    rw [v_param S (hlfk.trans hk) ⟨hlf, hlfv⟩, paramAt_leaf hq', hlb]
    simp only [List.map_cons, List.map_nil, hbx, hwx, hlaw, hcw]
    rw [hidx, hsc, coord, dif_pos hc]
  rw [boxSum_row env.ext hnd' hbS (show env.ext o = ds.size from (envOf_ext_band hbx).trans (hsize.trans hfk.2.1).symm)
    (fun l hl hlb' => envOf_ext_unit c p μ y W g t (hunits l hl hlb'))
    (G := fun r => (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) *
      p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD r (.lit 0)) ⟨cc w, hc⟩ *
      ((modelAt c p μ y n).κ kk * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) * p.column μ W q₀ r ⟨cc w, hc⟩))
    (P := fun c' => c' w = cc w) (fun c' hc' h1 => by rw [hdy c' h1 ⟨cc w, hc⟩, hpar c' h1 hc'])
    (fun c' l kk' hl hc' => by
      rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [(oneOf_mem hfa.1).1] at hl), hc']) cc rfl]
  rw [synthesise_eq hj, hδk, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun r _ => ?_
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have : (n : ℝ) ^ (((xd + sg : ℚ) : ℝ) + nodeMove c y g t a) =
      (n : ℝ) ^ ((xd : ℝ) + (nodeMove c y g t a + factorMove c y g)) * (n : ℝ) ^ ((sg : ℝ) - factorMove c y g) := by
    rw [← Real.rpow_add hn']
    push_cast
    ring_nf
  rw [this]
  ring

/-! ### Maps -/

theorem Kernel.vjp_one (k : Kernel) (d a : ℝ) : k.vjp d a = d * k.vjp 1 a := by
  cases k
  · simp only [Kernel.vjp, Ops.reluVjp]
    split_ifs <;> ring
  all_goals simp only [Kernel.vjp, Ops.tanhVjp, Ops.siluVjp]
  all_goals try ring

theorem Fn.partial_relu (a : ℝ) : Fn.partial .relu 0 [a] = Kernel.vjp .relu 1 a := by
  simp only [Fn.partial, Kernel.vjp, Ops.reluVjp]

theorem Fn.partial_tanh (a : ℝ) : Fn.partial .tanh 0 [a] = Kernel.vjp .tanh 1 a := rfl

theorem Fn.partial_silu (a : ℝ) : Fn.partial .silu 0 [a] = Kernel.vjp .silu 1 a := rfl

/-- An `rsqrt`'s operand, as the check reads it: a non-negative row or constant plus a positive literal. -/
theorem rsqrt_operand (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {a₁ : Nat}
    (ha₁ : a₁ < t.term.nodes.size) {e : Expr} {sm : ScalarMap}
    (hr : (ctxOf c g t D).rsqrtArg (m := Except Refusal) cs (fun x => pure (x.nonneg p.instrs)) a₁ = .ok (e, sm))
    (hδa : nodeMove c y g t a₁ = 0) {w : Option Nat}
    {ex : Expr} {xx : ℚ} (hR : (∃ v, cs.getD a₁ default = .row v ex xx ∧ w = some v) ∨ cs.getD a₁ default = .scal ex xx)
    (cc : Coord) (i : Fin n) (hi : ∀ v, w = some v → cc v = i) :
    ∃ q hq, sm = .rsqrt q hq ∧ t.v (envOf c p μ y W g t) a₁ cc = p.ev p.zeroVec (modelAt c p μ y n) W e i + q ∧
      0 ≤ p.ev p.zeroVec (modelAt c p μ y n) W e i := by
  obtain ⟨ls₁, s₁, l₁, ls', q, hq, hnd₁, hl, hlq, rfl, hcs, hnn⟩ := rsqrtArg_ok hr
  have hops₁ : ∀ b ∈ [s₁, l₁], b < a₁ := fun b hb =>
    (t.evaluable_node S.ev ha₁).2.1 b (by simpa [Term.Node.operands, hnd₁] using hb)
  have hs₁ := hfi s₁ ((hops₁ s₁ (by simp)).trans ha₁)
  have hmv₁ := move_co S.ev S.move ha₁ hnd₁ (f := Fn.add) rfl
  have hδs := (hmv₁.2.2.1 (Or.inl rfl) s₁ l₁ rfl).1
  have hv₁ := v_co (μ := μ) (W := W) S ha₁ hnd₁ (f := Fn.add) rfl
  have hl₁ := v_lit (env := envOf c p μ y W g t) S.ev ((hops₁ l₁ (by simp)).trans ha₁) hl hlq
  obtain ⟨-, -, -, hsub₁⟩ := t.co_ok (t.evaluable_node S.ev ha₁).1 hnd₁
  have hA₁ := hfi a₁ ha₁
  obtain ⟨iv, hiv⟩ := i
  have hsv : t.v (envOf c p μ y W g t) s₁ cc = p.ev p.zeroVec (modelAt c p μ y n) W e ⟨iv, hiv⟩ := by
    rcases hcs with ⟨w', hw'⟩ | hsc
    · rw [hw'] at hs₁
      have hw'₁ := oneOf_mem hs₁.1
      have hw'a : w' ∈ t.labelsOf a₁ := by
        simpa [Valued.labelsOf, hnd₁, Term.Node.labels] using hsub₁ s₁ (by simp) w' hw'₁.1
      rcases hR with ⟨v, hv', hwv⟩ | hsc'
      · rw [hv'] at hA₁
        obtain rfl : w' = v := oneOf_unique (by decide) hA₁.1 hw'a hw'₁.2.1
        obtain rfl : cc w' = iv := hi w' hwv
        rw [hs₁.2 cc hiv, hδs, hδa]
        simp
      · rw [hsc'] at hA₁
        exact absurd (hw'₁.2.1.symm.trans (units_mem hA₁.1 hw'a)) (by decide)
    · rw [hsc] at hs₁
      rw [hs₁.2 cc ⟨iv, hiv⟩, hδs, hδa]
      simp
  refine ⟨q, hq, rfl, ?_, Expr.nonneg_ev p (modelAt c p μ y n) W S.wf hnn ⟨iv, hiv⟩⟩
  rw [hv₁]
  simp only [List.map_cons, List.map_nil, Fn.apply_real_add]
  rw [hsv, hl₁]

/-- A map's partial in operand `j`, times the node's cotangent `n^(xd + δ) · d`, is `partialRow`'s row at its
    exponent (plus the operand's move), at a coordinate `i` of the map's shape. -/
theorem partial_eq (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {f : Fn}
    (hf : Fn.ofName fn = some f) {w : Option Nat} {es : List (Expr × ℚ)}
    (hF : List.Forall₂ (fun cl e => (∃ v, cl = .row v e.1 e.2 ∧ w = some v) ∨ cl = .scal e.1 e.2)
      (args.map (cs.getD · default)) es) {j a : Nat} (hj : args[j]? = some a) {d e : Expr} {xd yy : ℚ}
    (h : (ctxOf c g t D).partialRow (Entries.lookup p) cs args f j d es = .ok (e, yy)) (cc : Coord) (i : Fin n)
    (hi : ∀ v, w = some v → cc v = i) :
    (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W d i *
        f.partial j (args.map (t.v (envOf c p μ y W g t) · cc)) =
      (n : ℝ) ^ (((xd + yy : ℚ) : ℝ) + nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e i := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  have hargs : ∀ a ∈ args, FInv c p μ y W g t a (cs.getD a default) := fun a ha => hfi a ((hops a ha).trans hk)
  obtain ⟨f', hf', harity', -⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have harity : f.arity = args.length := by rw [Option.some.inj (hf.symm.trans hf')]; exact harity'
  have hmv := move_co S.ev S.move hk hnd hf
  have hA := co_args S hargs hF cc i hi
  have hlen : args.length = es.length := by simpa using hF.length_eq
  unfold Ctx.partialRow at h
  have hpow : ∀ a b : ℝ, (n : ℝ) ^ (a + b) = (n : ℝ) ^ a * (n : ℝ) ^ b := fun a b => Real.rpow_add hn' a b
  cases f
  case add | sub | mul =>
    obtain ⟨a₁, a₂, rfl⟩ := List.length_eq_two.1 harity.symm
    obtain ⟨⟨b₁, y₁⟩, ⟨b₂, y₂⟩, rfl⟩ := List.length_eq_two.1 (hlen.symm.trans harity.symm)
    obtain ⟨h₁, h₂⟩ := two_of_forall₂ hA
    rcases j with _ | _ | j <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
      Option.some.injEq, reduceCtorEq] at hj
    all_goals try subst hj
    all_goals simp only [pure_ok_iff, Prod.mk.injEq] at h
    all_goals obtain ⟨rfl, rfl⟩ := h
    all_goals simp only [Fn.partial, List.map_cons, List.map_nil, ite_true, ite_false, Nat.succ_ne_zero, h₁, h₂, evAt_mul, evAt_lit, evAt_times]
    all_goals first
      | (obtain ⟨hδ₁, hδ₂⟩ := hmv.2.2.1 (Or.inl rfl) a₁ a₂ rfl
         first | rw [hδ₁] | rw [hδ₂]
         push_cast
         ring)
      | (obtain ⟨hδ₁, hδ₂⟩ := hmv.2.2.1 (Or.inr rfl) a₁ a₂ rfl
         first | rw [hδ₁] | rw [hδ₂]
         push_cast
         ring)
      | (rw [hmv.1 rfl a₁ a₂ rfl]
         push_cast
         first
           | rw [show (n : ℝ) ^ ((xd : ℝ) + y₂ + nodeMove c y g t a₁) =
               (n : ℝ) ^ ((xd : ℝ) + (nodeMove c y g t a₁ + nodeMove c y g t a₂)) *
                 (n : ℝ) ^ (y₂ - nodeMove c y g t a₂) by rw [← hpow]; ring_nf]
           | rw [show (n : ℝ) ^ ((xd : ℝ) + y₁ + nodeMove c y g t a₂) =
               (n : ℝ) ^ ((xd : ℝ) + (nodeMove c y g t a₁ + nodeMove c y g t a₂)) *
                 (n : ℝ) ^ (y₁ - nodeMove c y g t a₁) by rw [← hpow]; ring_nf]
         ring)
  case neg | sq | identity =>
    obtain ⟨a₁, rfl⟩ := List.length_eq_one_iff.1 harity.symm
    obtain ⟨⟨b₁, y₁⟩, rfl⟩ := List.length_eq_one_iff.1 (hlen.symm.trans harity.symm)
    have h₁ := one_of_forall₂ hA
    rcases j with _ | j <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
      Option.some.injEq, reduceCtorEq] at hj
    subst hj
    all_goals simp only [pure_ok_iff, Prod.mk.injEq] at h
    all_goals obtain ⟨rfl, rfl⟩ := h
    all_goals simp only [Fn.partial, List.map_cons, List.map_nil, h₁, evAt_mul, evAt_lit, Ops.ofNat_real]
    first
      | (rw [hmv.2.2.2.1 (Or.inl rfl) a₁ rfl]
         push_cast
         ring)
      | (rw [hmv.2.2.2.1 (Or.inr rfl) a₁ rfl]
         push_cast
         ring)
      | (rw [hmv.2.1 rfl a₁ rfl]
         push_cast
         rw [show (n : ℝ) ^ ((xd : ℝ) + y₁ + nodeMove c y g t a₁) = (n : ℝ) ^ ((xd : ℝ) + 2 * nodeMove c y g t a₁) *
           (n : ℝ) ^ (y₁ - nodeMove c y g t a₁) by rw [← hpow]; ring_nf]
         ring)
  case relu | tanh | silu | rsqrt =>
    obtain ⟨a₁, rfl⟩ := List.length_eq_one_iff.1 harity.symm
    obtain ⟨⟨b₁, y₁⟩, rfl⟩ := List.length_eq_one_iff.1 (hlen.symm.trans harity.symm)
    have h₁ := one_of_forall₂ hA
    rcases j with _ | j <;> simp only [List.getElem?_cons_zero, List.getElem?_cons_succ, List.getElem?_nil,
      Option.some.injEq, reduceCtorEq] at hj
    subst hj
    all_goals obtain ⟨hk0, ha0⟩ := hmv.2.2.2.2 (by decide) a₁ rfl
    all_goals by_cases hy : (y₁ != 0) = true
    all_goals try (simp only [hy, if_true] at h; refuse h)
    all_goals simp only [hy, Bool.false_eq_true, if_false] at h
    all_goals simp only [bne_iff_ne, ne_eq, not_not] at hy
    all_goals subst hy
    all_goals simp only [h₁, ha0, hk0, Rat.cast_zero, sub_zero, Real.rpow_zero, one_mul, add_zero, List.map_cons,
      List.map_nil]
    first
      | (simp only [pure_ok_iff, Prod.mk.injEq] at h
         obtain ⟨rfl, rfl⟩ := h
         rw [Prog.ev_vjp p (modelAt c p μ y n) W, Kernel.vjp_one]
         simp only [Fn.partial_relu, Fn.partial_tanh, Fn.partial_silu, add_zero]
         ring)
      | (simp only [Entries.lookup, List.headD_cons] at h
         rw [Time.bind_ok] at h
         obtain ⟨⟨e', sm⟩, hr, h⟩ := h
         simp only [pure_ok_iff, Prod.mk.injEq] at h
         obtain ⟨rfl, rfl⟩ := h
         obtain ⟨q, hq, rfl, hv, h0⟩ := rsqrt_operand S hfi ((hops a₁ (by simp)).trans hk) hr ha0
           (one_of_forall₂ (R := fun (cl : Cls) (e : Expr × ℚ) => (∃ v, cl = .row v e.1 e.2 ∧ w = some v) ∨ cl = .scal e.1 e.2)
             (by simpa only [List.map_cons, List.map_nil] using hF)) cc i hi
         have hb : p.ev p.zeroVec (modelAt c p μ y n) W b₁ i = p.ev p.zeroVec (modelAt c p μ y n) W e' i + q := by
           rw [← hv, h₁, ha0]
           simp
         rw [hb, evAt_mul, evAt_mul, evAt_mul, evAt_mul, evAt_lit, evAt_map]
         simp only [ScalarMap.fn, max_eq_left h0, add_zero, Fn.partial, Ops.ofNat_real]
         have hpos : 0 < p.ev p.zeroVec (modelAt c p μ y n) W e' i + q := by positivity
         have hs : Real.sqrt (p.ev p.zeroVec (modelAt c p μ y n) W e' i + q) ≠ 0 := (Real.sqrt_pos.2 hpos).ne'
         have hsq := Real.sq_sqrt hpos.le
         simp only [show ∀ x : ℝ, Ops.Scalar.sqrt x = Real.sqrt x from fun _ => rfl]
         field_simp
         rw [hsq]
         push_cast
         ring)
  all_goals simp only [throw, throwThe, MonadExceptOf.throw, reduceCtorEq] at h

/-- A shape's width label is some operand's. -/
theorem shapeOf_some : ∀ {cls : List Cls} {v : Nat} {es : List (Expr × ℚ)}, Ctx.shapeOf cls = .ok (some v, es) →
    ∃ e x, Cls.row v e x ∈ cls
  | [], v, es, h => by simp [Ctx.shapeOf] at h
  | .row v' e x :: cls, v, es, h => by
    simp only [Ctx.shapeOf] at h
    rw [Time.bind_ok] at h
    obtain ⟨⟨w', es'⟩, -, h⟩ := h
    split_ifs at h
    · refuse h
    obtain ⟨hv, -⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
    obtain rfl := Option.some.inj hv
    exact ⟨e, x, List.mem_cons_self⟩
  | .scal e x :: cls, v, es, h => by
    simp only [Ctx.shapeOf] at h
    rw [Time.bind_ok] at h
    obtain ⟨⟨w', es'⟩, h1, h⟩ := h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj ((pure_ok_iff _ _).1 h)
    obtain ⟨e', x', hm⟩ := shapeOf_some h1
    exact ⟨e', x', List.mem_cons_of_mem _ hm⟩
  | .param :: _, _, _, h | .sel _ :: _, _, _, h | .ro .. :: _, _, _, h | .band .. :: _, _, _, h => by
    simp [Ctx.shapeOf] at h

theorem forall₂_getElem? {α β : Type} {R : α → β → Prop} :
    ∀ {l₁ : List α} {l₂ : List β}, List.Forall₂ R l₁ l₂ → ∀ {j : Nat} {x : α}, l₁[j]? = some x →
      ∃ z, l₂[j]? = some z ∧ R x z
  | _, _, .nil, _, _, h => by simp at h
  | _, _, .cons hr _, 0, _, h => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h
    exact ⟨_, rfl, hr⟩
  | _, _, .cons _ hl, _ + 1, _, h => by simpa using forall₂_getElem? hl (by simpa using h)

theorem send_co_eq {k : Nat} {ls : List Nat} {fn : String} {args : List Nat} (hnd : t.nd k = .co ls fn args) {f : Fn}
    (hf : Fn.ofName fn = some f) (env : Env ℝ) (dy : Tensor ℝ) :
    t.send env (t.v env) k dy = args.zipIdx.map fun x => (x.1, boxSum env.ext
      (ls.filter fun l => !(t.labelsOf x.1).contains l) fun c => dy c * f.partial x.2 (args.map (t.v env · c))) := by
  unfold Valued.send
  rw [hnd]
  simp only [hf]

theorem send_co (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {dyc : Cot} {d : Expr} {xd : ℚ}
    (hdyc : (∃ w, dyc = .row w d xd) ∨ dyc = .scal d xd) {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t L k (cs.getD k default) dyc dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k dyc = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  set env := envOf c p μ y W g t
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  obtain ⟨f, hf, -, hsub⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  have hlsnd : ls.Nodup := hls ▸ (t.evaluable_node S.ev hk).2.2
  have hfk := hfi k hk
  unfold Ctx.send at h
  rcases hdyc with ⟨wd, rfl⟩ | rfl <;> simp only [hnd, hf, liftE_except] at h
  all_goals rw [Time.bind_ok] at h
  all_goals obtain ⟨⟨w, es⟩, hsh, h⟩ := h
  all_goals have hF := shapeOf_ok (mapError_ok.1 hsh)
  all_goals rw [send_co_eq hnd hf]
  all_goals rw [← List.map_id args.zipIdx] at h
  all_goals refine rel_filterMapM _ id _ ?_ h
  all_goals rintro ⟨a, j⟩ hmem o ho
  all_goals simp only [id] at ho ⊢
  all_goals have hj : args[j]? = some a := List.mem_zipIdx_iff_getElem?.1 hmem
  all_goals have ha : a ∈ args := List.mem_of_getElem? hj
  all_goals have hfa := hfi a ((hops a ha).trans hk)
  all_goals by_cases ht : Trk c g t D cs a
  rotate_left
  all_goals try (simp only [Trk] at ht
                 simp only [ht, Bool.not_false, ite_true, pure_ok_iff] at ho
                 subst ho
                 exact ⟨fun _ hP => absurd hP ht, fun _ _ h => by cases h⟩)
  all_goals have ht' := ht
  all_goals simp only [Trk] at ht'
  all_goals simp only [ht', Bool.not_true, Bool.false_eq_true, ite_false] at ho
  all_goals rw [Time.bind_ok] at ho
  all_goals obtain ⟨⟨e, yy⟩, hpr, ho⟩ := ho
  all_goals rw [Time.bind_ok] at ho
  all_goals obtain ⟨cot, hcot, ho⟩ := ho
  all_goals simp only [pure_ok_iff] at ho
  all_goals subst ho
  all_goals refine ⟨(fun h => by cases h), fun a' d' hsome => ?_⟩
  all_goals simp only [Option.some.injEq, Prod.mk.injEq] at hsome
  all_goals obtain ⟨rfl, rfl⟩ := hsome
  all_goals refine ⟨rfl, fun _ => ?_⟩
  all_goals have hPE := fun cc i hi => partial_eq S hfi hk hnd hf hF hj hpr (xd := xd) cc i hi
  all_goals obtain ⟨⟨ej, yj⟩, -, hFa⟩ := forall₂_getElem? hF (by rw [List.getElem?_map, hj]; rfl)
  all_goals simp only at hFa
  -- the constant node
  · obtain ⟨⟨e0, x0, hk0⟩, hdy⟩ := hB
    rw [hk0] at hfk
    have hu : units (axAt c g t) ls = true := hls ▸ hfk.1
    rw [hk0] at hcot
    have hnw : ∀ v, w ≠ some v := fun v hv => by
      obtain ⟨e', x', hm⟩ := shapeOf_some (mapError_ok.1 (hv ▸ hsh))
      obtain ⟨b, hb, hbe⟩ := List.mem_map.1 hm
      have hfb := hfi b ((hops b hb).trans hk)
      rw [hbe] at hfb
      have hvb := oneOf_mem hfb.1
      exact absurd ((units_mem hu (hsub b hb v hvb.1)).symm.trans hvb.2.1) (by decide)
    rcases hFa with ⟨v, -, hwv⟩ | has
    · exact absurd hwv (hnw v)
    rw [has] at hcot hfa
    simp only [Ctx.toward, pure_ok_iff] at hcot
    subst hcot
    refine ⟨⟨_, _, has⟩, fun cc i => ?_⟩
    refine boxSum_ones env.ext (fun l hl => envOf_ext_unit c p μ y W g t (units_mem hu (List.mem_filter.1 hl).1))
      (P := fun _ => True) (fun c' _ => ?_) (fun _ _ _ _ => trivial) cc trivial
    rw [hdy c' i, hPE c' i fun v hv => absurd hv (hnw v)]
  -- the row node
  · obtain ⟨⟨e0, x0, hk0⟩, hdy⟩ := hB
    have hwk : ∀ v, w = some v → ∀ wk, oneOf (axAt c g t) .width ls = some wk → v = wk := fun v hv wk hwk => by
      subst hv
      obtain ⟨e', x', hm⟩ := shapeOf_some (mapError_ok.1 hsh)
      obtain ⟨b, hb, hbe⟩ := List.mem_map.1 hm
      have hfb := hfi b ((hops b hb).trans hk)
      rw [hbe] at hfb
      have hvb := oneOf_mem hfb.1
      exact oneOf_unique (by decide) hwk (hsub b hb v hvb.1) hvb.2.1
    rw [hk0] at hfk
    have hfk1 : oneOf (axAt c g t) .width ls = some wd := hls ▸ hfk.1
    rw [hk0] at hcot
    rcases hFa with ⟨v, hav, hwv⟩ | has
    · rw [hav] at hcot hfa
      simp only [Ctx.toward, pure_ok_iff] at hcot
      subst hcot
      obtain rfl := hwk v hwv wd hfk1
      refine ⟨⟨_, _, hav⟩, fun cc hc => ?_⟩
      have hva := oneOf_mem hfa.1
      refine boxSum_ones env.ext (fun l hl => envOf_ext_unit c p μ y W g t ?_) (P := fun c' => c' v = cc v)
        (fun c' hc' => ?_) (fun c' l hl hc' => ?_) cc rfl
      · obtain ⟨hl1, hl2⟩ := List.mem_filter.1 hl
        by_contra hu
        have := (oneOf_mem hfk1).2.2 l hl1 hu
        subst this
        simp [hva.1] at hl2
      · rw [hdy c' (by rw [hc']; exact hc), show (⟨c' v, _⟩ : Fin n) = ⟨cc v, hc⟩ from Fin.ext hc',
          hPE c' ⟨cc v, hc⟩ fun v' hv' => by rw [hwv] at hv'; cases hv'; exact hc']
      · rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [hva.1] at hl), hc']
    · rw [has] at hcot hfa
      simp only [Ctx.toward, Entries.lookup] at hcot
      rw [Time.bind_ok] at hcot
      obtain ⟨b, hb, hcot⟩ := hcot
      simp only [pure_ok_iff] at hcot
      subst hcot
      refine ⟨⟨_, _, has⟩, fun cc i => ?_⟩
      have hins := (idxIn_ok hb).1
      obtain ⟨ins, hins', hbe, -⟩ := S.wf.instr b (List.getElem?_eq_some_iff.1 hins).1
      rw [hins] at hins'
      obtain rfl := Option.some.inj hins'
      have hwkm := oneOf_mem hfk1
      have hwS : wd ∈ ls.filter fun l => !(t.labelsOf a).contains l :=
        List.mem_filter.2 ⟨hwkm.1, by simpa using fun h => absurd (units_mem hfa.1 h) (by rw [hwkm.2.1]; decide)⟩
      rw [boxSum_row env.ext (hlsnd.filter _) hwS (envOf_ext_width c p μ y W g t hwkm.2.1)
        (fun l hl hlw => envOf_ext_unit c p μ y W g t (by
          by_contra hu
          exact hlw (hwkm.2.2 l (List.mem_filter.1 hl).1 hu)))
        (G := fun j => (n : ℝ) ^ (((xd + yy : ℚ) : ℝ) + nodeMove c y g t a) * p.ev p.zeroVec (modelAt c p μ y n) W e j)
        (P := fun _ => True) (fun c' _ h1 => by
          rw [hdy c' h1, hPE c' ⟨c' wd, h1⟩ fun v' hv' => by rw [hwk v' hv' wd hfk1]]) (fun _ _ _ _ _ => trivial) cc
        trivial]
      rw [Prog.ev_mom (z := p.zeroVec) p (modelAt c p μ y n) W S.wf hins hbe, ← Finset.mul_sum]
      push_cast
      rw [show ((xd : ℝ) + yy + 1 + nodeMove c y g t a) = ((xd : ℝ) + yy + nodeMove c y g t a) + 1 by ring,
        Real.rpow_add_one hn'.ne']
      field_simp

/-- On the readout, the row `a` of a map multiplying it by the unit-literal constant `b`: its share of the readout's
    cotangent is the readout's, `b`'s exponent added. -/
theorem ro_entry (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {a b o : Nat} (ha : a ∈ args)
    (hb : b ∈ args) (hrf : rootFixed c g t = true) (hfo : oneOf (axAt c g t) .fixed ls = some o) {xd : ℚ} {dyT : Tensor ℝ}
    (hdy : ∀ (cc : Coord) (h : cc o < μ.dOut), dyT cc = (n : ℝ) ^ ((xd : ℝ) + nodeMove c y g t k) * L ⟨cc o, h⟩)
    (hδ : nodeMove c y g t k = nodeMove c y g t a + nodeMove c y g t b) {o' kk' : Nat} {e' : Expr} {x' : ℚ}
    (hca : cs.getD a default = .ro o' kk' e' x') {e : Expr} {yy : ℚ} (he : e.isLit 1 = true)
    (hcb : cs.getD b default = .scal e yy) {F : Tensor ℝ} (hF : ∀ cc, F cc = t.v (envOf c p μ y W g t) b cc) :
    BInv c p μ y W g t L a (cs.getD a default) (.ro (xd + yy))
      (boxSum (envOf c p μ y W g t).ext (ls.filter fun l => !(t.labelsOf a).contains l) fun cc => dyT cc * F cc) := by
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 S.pos
  have hops : ∀ a ∈ args, a < k := fun a ha => (t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])
  obtain ⟨f, -, -, hsub⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hfa := hfi a ((hops a ha).trans hk)
  have hfb := hfi b ((hops b hb).trans hk)
  rw [hca] at hfa ⊢
  rw [hcb] at hfb
  have hoa := oneOf_mem hfa.1
  obtain rfl : o' = o := oneOf_unique (by decide) hfo (hsub a ha o' hoa.1) hoa.2.1
  refine ⟨o', kk', e', x', rfl, hrf, fun cc hc => ?_⟩
  refine boxSum_ones _ (fun l hl => envOf_ext_unit c p μ y W g t ?_) (P := fun c' => c' o' = cc o')
    (fun c' hc' => ?_) (fun c' l hl hc' => ?_) cc rfl
  · obtain ⟨hl1, hl2⟩ := List.mem_filter.1 hl
    by_contra hu
    have := (oneOf_mem hfo).2.2 l hl1 hu
    subst this
    simp [hoa.1] at hl2
  · rw [hF, hfb.2 c' ⟨0, S.pos⟩, Expr.isLit_eq he, evAt_lit, hdy c' (by rw [hc']; exact hc),
      show (⟨c' o', _⟩ : Fin μ.dOut) = ⟨cc o', hc⟩ from Fin.ext hc', hδ]
    push_cast
    have key : (n : ℝ) ^ ((xd : ℝ) + (nodeMove c y g t a + nodeMove c y g t b)) *
        (n : ℝ) ^ ((yy : ℝ) - nodeMove c y g t b) = (n : ℝ) ^ ((xd : ℝ) + yy + nodeMove c y g t a) := by
      rw [← Real.rpow_add hn']
      ring_nf
    linear_combination L ⟨cc o', hc⟩ * key
  · rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [hoa.1] at hl), hc']

/-- On the readout, a map multiplying the readout row by a unit-literal constant sends the row the readout's
    cotangent, the constant's exponent added. -/
theorem send_co_ro (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {xd : ℚ} {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t L k (cs.getD k default) (.ro xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.ro xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  obtain ⟨f, hf, -, -⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨o, kk, e0, x0, hk0, hrf, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  have hfo : oneOf (axAt c g t) .fixed ls = some o := hls ▸ hfk.1
  have hmv := move_co S.ev S.move hk hnd hf
  rw [send_co_eq hnd hf]
  unfold Ctx.send at h
  simp only [hnd, hf] at h
  split at h
  rotate_right
  · refuse h
  all_goals rename_i hfm hcls
  all_goals obtain rfl : f = .mul := Option.some.inj hfm
  all_goals simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcls
  all_goals split_ifs at h with hc
  all_goals simp only [pure_ok_iff] at h
  all_goals subst h
  all_goals simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
  all_goals simp only [List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil]
  · refine .pair (fun _ => ro_entry S hfi hk hnd (by simp) (by simp) hrf hfo hdy (hmv.1 rfl _ _ rfl) hcls.1 hc.1 hcls.2
      fun cc => by simp [Fn.partial]) (.term (fun hb => absurd hb (by simp [Trk, hc.2])) .nil)
  · refine .term (fun hb => absurd hb (by simp [Trk, hc.2])) (.pair (fun _ => ro_entry S hfi hk hnd (by simp)
      (by simp) hrf hfo hdy (by rw [hmv.1 rfl _ _ rfl, add_comm]) hcls.2 hc.1 hcls.1 fun cc => by simp [Fn.partial]) .nil)

theorem ev_pull {fn : String} {f : Fn} {b : Ctx.Point} (hf : Fn.ofName fn = some f)
    (hb : Ctx.point fn = some b) (d a : Expr) (i : Fin n) :
    p.ev p.zeroVec μ W (b.pull d a) i =
      p.ev p.zeroVec μ W d i * f.partial 0 [p.ev p.zeroVec μ W a i] := by
  rcases point_cases hf hb with ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩ | ⟨rfl,rfl⟩
  all_goals first
    | rw [Ctx.Point.pull, Prog.ev_vjp, Kernel.vjp_one, Fn.partial_relu]
    | rw [Ctx.Point.pull, Prog.ev_vjp, Kernel.vjp_one, Fn.partial_tanh]
    | rw [Ctx.Point.pull, Prog.ev_vjp, Kernel.vjp_one, Fn.partial_silu]
    | (simp only [Ctx.Point.pull, Prog.ev_mul, Prog.ev_add, Prog.ev_lit, ev_sigmoid, Fn.partial, Ops.sigmoidVjp]
       push_cast
       ring)

/-- A finite-coordinate map scatters to the same coordinate, summing only singleton axes. -/
theorem band_entry (S : Setup c p y g t n D) {cs : Array Cls} {a o o' : Nat} {ls : List Nat}
    (hfo : oneOf (axAt c g t) .band ls = some o)
    (hsub : ∀ l ∈ t.labelsOf a, l ∈ ls) {es : Array Expr} {x : ℚ}
    (hca : cs.getD a default = .band o' es x) (hfa : FInv c p μ y W g t a (.band o' es x))
    {dx : ℚ} {ds : Array Expr} {F : Tensor ℝ} (hlen : ds.size = countOf t o)
    (hF : o' = o → ∀ cc : Coord, cc o < ds.size → ∀ i : Fin n,
      F cc = (n : ℝ) ^ ((dx : ℝ) + nodeMove c y g t a) *
        p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD (cc o) (.lit 0)) i) :
    BInv c p μ y W g t L a (cs.getD a default) (.band o ds dx)
      (boxSum (envOf c p μ y W g t).ext (ls.filter fun l => !(t.labelsOf a).contains l) F) := by
  have hoa := oneOf_mem hfa.1
  obtain rfl : o' = o := oneOf_unique (by decide) hfo (hsub o' hoa.1) hoa.2.1
  refine ⟨⟨es,x,hca,hlen.trans hfa.2.1.symm⟩,fun cc hc i => ?_⟩
  refine boxSum_ones _ (fun l hl => envOf_ext_unit c p μ y W g t ?_) (P := fun c' => c' o' = cc o')
    (fun c' hc' => ?_) (fun c' l hl hc' => ?_) cc rfl
  · obtain ⟨hl1, hl2⟩ := List.mem_filter.1 hl
    by_contra hu
    have := (oneOf_mem hfo).2.2 l hl1 hu
    subst this
    simp [hoa.1] at hl2
  · rw [hF rfl _ (by omega) i, hc']
  · rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [hoa.1] at hl), hc']

theorem send_co_band (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {o : Nat} {ds : Array Expr}
    {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t L k (cs.getD k default) (.band o ds xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.band o ds xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  obtain ⟨f, hf, -, hsub⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨⟨es, x0, hk0, hsize⟩, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  have hfo : oneOf (axAt c g t) .band ls = some o := hls ▸ hfk.1
  have hl := hsize.trans hfk.2.1
  have hmv := move_co S.ev S.move hk hnd hf
  have hop : ∀ a ∈ args, FInv c p μ y W g t a (cs.getD a default) :=
    fun a ha => hfi a (((t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])).trans hk)
  have scale : ∀ a ∈ args, ∀ b ∈ args, ∀ o' es' x' e yy,
      cs.getD a default = .band o' es' x' → cs.getD b default = .scal e yy → e.isLit 1 = true →
      nodeMove c y g t k = nodeMove c y g t a + nodeMove c y g t b →
      BInv c p μ y W g t L a (cs.getD a default) (.band o ds (xd + yy))
        (boxSum (envOf c p μ y W g t).ext (ls.filter fun l => !(t.labelsOf a).contains l)
          fun cc => dyT cc * t.v (envOf c p μ y W g t) b cc) := by
    intro a ha b hb o' es' x' e yy hca hcb he hδ
    have hfa := hop a ha
    have hfb := hop b hb
    rw [hca] at hfa
    rw [hcb] at hfb
    refine band_entry S hfo (hsub a ha) hca hfa hl fun _ cc hc i => ?_
    rw [hdy _ hc i, hfb.2 cc i, Expr.isLit_eq he, evAt_lit, hδ]
    push_cast
    rw [mul_one, mul_right_comm, ← Real.rpow_add (Nat.cast_pos.2 S.pos : (0 : ℝ) < n)]
    ring_nf
  rw [send_co_eq hnd hf]
  unfold Ctx.send at h
  simp only [hnd, hf] at h
  split at h
  rotate_right
  · refuse h
  rotate_right
  · rename_i a o' xs x hfm hcls
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcls
    obtain rfl := Option.some.inj hfm
    split at h
    next b hb =>
      split at h
      next hx =>
        obtain rfl := beq_iff_eq.1 hx
        obtain rfl := ((pure_ok_iff _ _).1 h).symm
        have hfa := hop a (by simp)
        rw [hcls] at hfa
        obtain ⟨hk0,ha0⟩ := hmv.2.2.2.2 (point_move hf hb) a rfl
        have ha : o' = o := oneOf_unique (by decide) hfo (hsub a (by simp) _ (oneOf_mem hfa.1).1)
          (oneOf_mem hfa.1).2.1
        subst o'
        simp only [List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil]
        have hlen : ds.size = xs.size := hl.trans hfa.2.1.symm
        refine .pair (fun _ => band_entry S hfo (hsub a (by simp)) hcls hfa (by simp [hlen,hfa.2.1]) ?_) .nil
        intro _ cc hc i
        rw [Array.size_zipWith, hlen, Nat.min_self] at hc
        have hd : cc o < ds.size := hlen.symm ▸ hc
        rw [hdy _ hd i, hfa.2.2 _ hc i, hk0, ha0]
        simp only [Rat.cast_zero, sub_zero, add_zero, Real.rpow_zero, one_mul, Array.getD_eq_getD_getElem?,
          Array.getElem?_zipWith, Array.getElem?_eq_getElem hc, Array.getElem?_eq_getElem hd,
          Option.getD_some, ev_pull (p := p) (μ := modelAt c p μ y n) (W := W) hf hb,
          mul_assoc]
      · refuse h
    · refuse h
  all_goals rename_i hfm hcls
  all_goals obtain rfl : f = .mul := Option.some.inj hfm
  all_goals simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcls
  all_goals split_ifs at h with hc
  all_goals simp only [pure_ok_iff] at h
  all_goals subst h
  all_goals simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
  all_goals simp only [List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, Fn.partial]
  · exact .pair (fun _ => scale _ (by simp) _ (by simp) _ _ _ _ _ hcls.1 hcls.2 hc.1 (hmv.1 rfl _ _ rfl))
      (.term (fun hb => absurd hb (by simp [Trk, hc.2])) .nil)
  · exact .term (fun hb => absurd hb (by simp [Trk, hc.2])) (.pair (fun _ =>
      scale _ (by simp) _ (by simp) _ _ _ _ _ hcls.2 hcls.1 hc.1 (by rw [hmv.1 rfl _ _ rfl, add_comm])) .nil)

/-- A band of rows' map scatters to the same band and width coordinates, summing only singleton axes. -/
theorem bandRow_sub {ax : Nat → Option Ax} {ls lb : List Nat} {o w o' w' : Nat} (h : bandRow ax ls = some (o, w))
    (hsub : ∀ l ∈ lb, l ∈ ls) (h' : bandRow ax lb = some (o', w')) : o' = o ∧ w' = w := by
  obtain ⟨-, -, hox, hwx, hu⟩ := bandRow_spec h
  obtain ⟨ho', hw', hox', hwx', -⟩ := bandRow_spec h'
  refine ⟨?_, ?_⟩
  · rcases hu o' (hsub o' ho') (by rw [hox']; decide) with e | e
    · exact e
    · rw [e, hwx] at hox'
      cases hox'
  · rcases hu w' (hsub w' hw') (by rw [hwx']; decide) with e | e
    · rw [e, hox] at hwx'
      cases hwx'
    · exact e

theorem rows_entry (S : Setup c p y g t n D) {cs : Array Cls} {a o w o' w' : Nat} {ls : List Nat}
    (hfo : bandRow (axAt c g t) ls = some (o, w)) (hsub : ∀ l ∈ t.labelsOf a, l ∈ ls) {es : Array Expr} {x : ℚ}
    (hca : cs.getD a default = .rows o' w' es x) (hfa : FInv c p μ y W g t a (.rows o' w' es x))
    {dx : ℚ} {ds : Array Expr} {F : Tensor ℝ} (hlen : ds.size = countOf t o)
    (hF : o' = o → w' = w → ∀ (cc : Coord) (i : Fin n), cc w = i → cc o < ds.size →
      F cc = (n : ℝ) ^ ((dx : ℝ) + nodeMove c y g t a) *
        p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD (cc o) (.lit 0)) i) :
    BInv c p μ y W g t L a (cs.getD a default) (.rows o w ds dx)
      (boxSum (envOf c p μ y W g t).ext (ls.filter fun l => !(t.labelsOf a).contains l) F) := by
  obtain ⟨ho', hw', hox', hwx', -⟩ := bandRow_spec hfa.1
  obtain ⟨-, -, hox, hwx, hu⟩ := bandRow_spec hfo
  have hoo : o' = o := by
    rcases hu o' (hsub o' ho') (by rw [hox']; decide) with h | h
    · exact h
    · rw [h, hwx] at hox'
      cases hox'
  have hww : w' = w := by
    rcases hu w' (hsub w' hw') (by rw [hwx']; decide) with h | h
    · rw [h, hox] at hwx'
      cases hwx'
    · exact h
  subst hoo
  subst hww
  refine ⟨⟨es, x, hca, hlen.trans hfa.2.1.symm⟩, fun cc hc hr => ?_⟩
  refine boxSum_ones _ (fun l hl => envOf_ext_unit c p μ y W g t ?_) (P := fun c' => c' o' = cc o' ∧ c' w' = cc w')
    (fun c' hc' => ?_) (fun c' l hl hc' => ?_) cc ⟨rfl, rfl⟩
  · obtain ⟨hl1, hl2⟩ := List.mem_filter.1 hl
    by_contra hun
    rcases hu l hl1 hun with rfl | rfl <;> simp [ho', hw'] at hl2
  · rw [hF rfl rfl c' ⟨cc w', hc⟩ hc'.2 (by rw [hc'.1]; exact hr), hc'.1]
  · have hl' := (List.mem_filter.1 hl).2
    exact ⟨by rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [ho'] at hl'), hc'.1],
      by rw [Term.Coord.set_ne _ _ (fun h => by subst h; simp [hw'] at hl'), hc'.2]⟩

theorem send_co_rows (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default)) {k : Nat} {ls : List Nat} {fn : String}
    {args : List Nat} (hk : k < t.term.nodes.size) (hnd : t.nd k = .co ls fn args) {o w : Nat} {ds : Array Expr}
    {xd : ℚ} {dyT : Tensor ℝ} (hB : BInv c p μ y W g t L k (cs.getD k default) (.rows o w ds xd) dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k (.rows o w ds xd) = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  obtain ⟨f, hf, -, hsub⟩ := t.co_ok (t.evaluable_node S.ev hk).1 hnd
  have hls : t.labelsOf k = ls := by simp [Valued.labelsOf, hnd, Term.Node.labels]
  obtain ⟨⟨es, x0, hk0, hsize⟩, hdy⟩ := hB
  have hfk := hfi k hk
  rw [hk0] at hfk
  have hfo : bandRow (axAt c g t) ls = some (o, w) := hls ▸ hfk.1
  have hl := hsize.trans hfk.2.1
  have hmv := move_co S.ev S.move hk hnd hf
  have hop : ∀ a ∈ args, FInv c p μ y W g t a (cs.getD a default) :=
    fun a ha => hfi a (((t.evaluable_node S.ev hk).2.1 a (by simpa [Term.Node.operands, hnd])).trans hk)
  have hdy' : ∀ (cc : Coord) (i : Fin n), cc w = i → cc o < ds.size → dyT cc = (n : ℝ) ^ ((xd : ℝ) +
      nodeMove c y g t k) * p.ev p.zeroVec (modelAt c p μ y n) W (ds.getD (cc o) (.lit 0)) i := by
    intro cc i hi hr
    obtain ⟨iv, hiv⟩ := i
    simp only at hi
    subst hi
    exact hdy cc hiv hr
  have scale : ∀ a ∈ args, ∀ b ∈ args, ∀ o' w' es' x' e yy,
      cs.getD a default = .rows o' w' es' x' → cs.getD b default = .scal e yy → e.isLit 1 = true →
      nodeMove c y g t k = nodeMove c y g t a + nodeMove c y g t b →
      BInv c p μ y W g t L a (cs.getD a default) (.rows o w ds (xd + yy))
        (boxSum (envOf c p μ y W g t).ext (ls.filter fun l => !(t.labelsOf a).contains l)
          fun cc => dyT cc * t.v (envOf c p μ y W g t) b cc) := by
    intro a ha b hb o' w' es' x' e yy hca hcb he hδ
    have hfa := hop a ha
    have hfb := hop b hb
    rw [hca] at hfa
    rw [hcb] at hfb
    refine rows_entry S hfo (hsub a ha) hca hfa hl fun _ _ cc i hi hc => ?_
    rw [hdy' cc i hi hc, hfb.2 cc i, Expr.isLit_eq he, evAt_lit, hδ]
    push_cast
    rw [mul_one, mul_right_comm, ← Real.rpow_add (Nat.cast_pos.2 S.pos : (0 : ℝ) < n)]
    ring_nf
  rw [send_co_eq hnd hf]
  unfold Ctx.send at h
  simp only [hnd, hf] at h
  split at h
  rotate_right
  · refuse h
  rotate_right
  · rename_i a o' w' xs x hfm hcls
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcls
    split at h
    next b hb =>
      split at h
      next hx =>
        obtain rfl := beq_iff_eq.1 hx
        obtain rfl := ((pure_ok_iff _ _).1 h).symm
        have hfa := hop a (by simp)
        rw [hcls] at hfa
        obtain ⟨hmk, hma⟩ := hmv.2.2.2.2 (point_move hf hb) a rfl
        obtain ⟨ho', hw'⟩ := bandRow_sub hfo (hsub a (by simp)) hfa.1
        subst o' w'
        have hlen : ds.size = xs.size := hl.trans hfa.2.1.symm
        simp only [List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil]
        refine .pair (fun _ => rows_entry S hfo (hsub a (by simp)) hcls hfa (by simp [hlen, hfa.2.1]) ?_) .nil
        intro _ _ cc i hi hc
        rw [Array.size_zipWith, hlen, Nat.min_self] at hc
        have hd : cc o < ds.size := hlen.symm ▸ hc
        rw [hdy' cc i hi hd, hfa.rows_at hi hc, hmk, hma]
        simp only [Rat.cast_zero, sub_zero, add_zero, Real.rpow_zero, one_mul, Array.getD_eq_getD_getElem?,
          Array.getElem?_zipWith, Array.getElem?_eq_getElem hc, Array.getElem?_eq_getElem hd,
          Option.getD_some, ev_pull (p := p) (μ := modelAt c p μ y n) (W := W) hf hb, mul_assoc]
      · refuse h
    · refuse h
  all_goals rename_i hfm hcls
  all_goals obtain rfl : f = .mul := Option.some.inj hfm
  all_goals simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hcls
  all_goals split_ifs at h with hc
  all_goals simp only [pure_ok_iff] at h
  all_goals subst h
  all_goals simp only [Bool.and_eq_true, Bool.not_eq_true'] at hc
  all_goals simp only [List.zipIdx_cons, List.zipIdx_nil, List.map_cons, List.map_nil, Fn.partial]
  · exact .pair (fun _ => scale _ (by simp) _ (by simp) _ _ _ _ _ _ hcls.1 hcls.2 hc.1 (hmv.1 rfl _ _ rfl))
      (.term (fun hb => absurd hb (by simp [Trk, hc.2])) .nil)
  · exact .term (fun hb => absurd hb (by simp [Trk, hc.2])) (.pair (fun _ =>
      scale _ (by simp) _ (by simp) _ _ _ _ _ _ hcls.2 hcls.1 hc.1 (by rw [hmv.1 rfl _ _ rfl, add_comm])) .nil)

/-- A leaf, an input or a stop sends nothing, in the program and in the term. -/
theorem send_nil {cs : Array Cls} {k : Nat}
    (hnd : (∃ ls, t.nd k = .leaf ls) ∨ (∃ i ls, t.nd k = .input i ls) ∨ ∃ ls a, t.nd k = .stop ls a)
    {dyc : Cot} {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k dyc = .ok out)
    (env : Env ℝ) (at_ : Nat → Tensor ℝ) (dyT : Tensor ℝ) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t L cs) out (t.send env at_ k dyT) := by
  have hT : t.send env at_ k dyT = [] := by
    unfold Valued.send
    rcases hnd with ⟨ls, hnd⟩ | ⟨i, ls, hnd⟩ | ⟨ls, a, hnd⟩ <;> simp [hnd]
  unfold Ctx.send at h
  rw [hT]
  rcases hnd with ⟨ls, hnd⟩ | ⟨i, ls, hnd⟩ | ⟨ls, a, hnd⟩ <;> cases dyc <;> simp only [hnd, pure_ok_iff] at h <;> subst h <;>
    exact .nil

/-- Each node's send, against the term's, at a cotangent its class relates where the sweep tracks it. -/
theorem send_rel (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default))
    (hw : ∀ k < t.term.nodes.size, Wit c g t (cs.getD · default) k) {k : Nat} (hk : k < t.term.nodes.size)
    {dyc : Cot} {dyT : Tensor ℝ}
    (hB : Trk c g t D cs k → BInv c p μ y W g t (lossAt c p μ y W) k (cs.getD k default) dyc dyT)
    {out : List (Nat × Cot)} (h : (ctxOf c g t D).send (Entries.lookup p) cs k dyc = .ok out) :
    Rel (Trk c g t D cs) (BRel c p μ y W g t (lossAt c p μ y W) cs) out
      (t.send (envOf c p μ y W g t) (t.v (envOf c p μ y W g t)) k dyT) := by
  by_cases ht : Trk c g t D cs k
  swap
  · have hfk := hfi k hk
    simp only [Trk, Ctx.tracked, Bool.and_eq_true, Bool.not_eq_true'] at ht
    refine send_nil (or_iff_not_imp_right.2 fun hin => ?_) h _ _ _
    rcases hcl : cs.getD k default with ⟨w, e, x⟩ | ⟨e, x⟩ | _ | f | ⟨o, kk, e, x⟩ | ⟨o, es, x⟩ | ⟨o, w, es, x⟩ <;>
      rw [hcl] at hfk ht
    all_goals first
      | exact hfk.1
      | exact absurd (Or.inl hfk.2.1) hin
      | (cases hnd : t.nd k <;> simp_all)
  have hB' := hB ht
  have hops : ∀ a ∈ (t.nd k).operands, a < t.term.nodes.size := fun a ha =>
    ((t.evaluable_node S.ev hk).2.1 a ha).trans hk
  cases dyc with
  | zero =>
    unfold Ctx.send at h
    simp only [pure_ok_iff] at h
    subst h
    exact rel_zero (send_zero _ _ k hB')
  | row w d xd =>
    cases hnd : t.nd k
    case co => exact send_co S hfi hk hnd (Or.inl ⟨w, rfl⟩) hB' h
    case ein => exact send_ein_row S hk hnd hfi (hw k hk) hB' h
    case red => exact send_red_rows S hk hnd (hw k hk) hfi hB' h
    case leaf => exact send_nil (Or.inl ⟨_, hnd⟩) h _ _ _
    case input => exact send_nil (Or.inr (Or.inl ⟨_, _, hnd⟩)) h _ _ _
    case stop => exact send_nil (Or.inr (Or.inr ⟨_, _, hnd⟩)) h _ _ _
    all_goals unfold Ctx.send at h
    all_goals simp only [hnd] at h
    all_goals refuse h
  | scal d xd =>
    cases hnd : t.nd k
    case co => exact send_co S hfi hk hnd (Or.inr rfl) hB' h
    case red ls over a b => exact send_red S hk hnd (hw k hk) (hfi a (hops a (by simp [hnd, Term.Node.operands]))) hB' h
    case leaf => exact send_nil (Or.inl ⟨_, hnd⟩) h _ _ _
    case input => exact send_nil (Or.inr (Or.inl ⟨_, _, hnd⟩)) h _ _ _
    case stop => exact send_nil (Or.inr (Or.inr ⟨_, _, hnd⟩)) h _ _ _
    all_goals unfold Ctx.send at h
    all_goals simp only [hnd] at h
    all_goals refuse h
  | band o ds x =>
    cases hnd : t.nd k
    case co => exact send_co_band S hfi hk hnd hB' h
    case ein => exact send_ein_band S hk hnd hfi (hw k hk) hB' h
    case leaf => exact send_nil (Or.inl ⟨_, hnd⟩) h _ _ _
    case input => exact send_nil (Or.inr (Or.inl ⟨_, _, hnd⟩)) h _ _ _
    case stop => exact send_nil (Or.inr (Or.inr ⟨_, _, hnd⟩)) h _ _ _
    all_goals unfold Ctx.send at h
    all_goals simp only [hnd] at h
    all_goals refuse h
  | rows o w ds x =>
    cases hnd : t.nd k
    case co => exact send_co_rows S hfi hk hnd hB' h
    case ein => exact send_ein_rows S hk hnd hfi hB' h
    case leaf => exact send_nil (Or.inl ⟨_, hnd⟩) h _ _ _
    case input => exact send_nil (Or.inr (Or.inl ⟨_, _, hnd⟩)) h _ _ _
    case stop => exact send_nil (Or.inr (Or.inr ⟨_, _, hnd⟩)) h _ _ _
    all_goals unfold Ctx.send at h
    all_goals simp only [hnd] at h
    all_goals refuse h
  | ro x =>
    cases hnd : t.nd k
    case co => exact send_co_ro S hfi hk hnd hB' h
    case ein => exact send_ein_ro S hk hnd hfi (hw k hk) hB' h
    case leaf => exact send_nil (Or.inl ⟨_, hnd⟩) h _ _ _
    case input => exact send_nil (Or.inr (Or.inl ⟨_, _, hnd⟩)) h _ _ _
    case stop => exact send_nil (Or.inr (Or.inr ⟨_, _, hnd⟩)) h _ _ _
    all_goals unfold Ctx.send at h
    all_goals simp only [hnd] at h
    all_goals refuse h

/-! ### The sweep -/

/-- **The backward node invariant**: the check's sweep from `dy` at the root against the term's `cotangents` from
    `dyT`: every node the sweep tracks carries its term cotangent. -/
theorem sweep_inv (S : Setup c p y g t n D) {cs : Array Cls}
    (hfi : ∀ a < t.term.nodes.size, FInv c p μ y W g t a (cs.getD a default))
    (hw : ∀ k < t.term.nodes.size, Wit c g t (cs.getD · default) k) {dy : Cot} {dyT : Tensor ℝ}
    (hB : BInv c p μ y W g t (lossAt c p μ y W) t.term.root (cs.getD t.term.root default) dy dyT)
    {cots : Array Cot} (h : (ctxOf c g t D).sweep (Entries.lookup p) cs dy = .ok cots) :
    SwInv c p μ y W g t (lossAt c p μ y W) (cs.getD · default) (Trk c g t D cs) t.term.nodes.size cots
      (t.cotangents (envOf c p μ y W g t) dyT) := by
  have hr := t.evaluable_root S.ev
  unfold Ctx.sweep at h
  unfold Valued.cotangents Valued.cotangentsWith
  refine foldrM_range_inv (SwInv c p μ y W g t (lossAt c p μ y W) (cs.getD · default) (Trk c g t D cs)
    t.term.nodes.size) _ _ ?_ (fun k hk cots T cots' hI hs => ?_) h
  · refine ⟨by simp, by simp, fun j hj _ => ?_⟩
    rw [getD_set! _ (by simpa using hr), getD_set! _ (by simpa using hr)]
    split_ifs with hrj
    · subst hrj
      exact hB
    · simp only [Array.getD_eq_getD_getElem?, Array.getElem?_replicate, hj, ite_true, Option.getD_some]
      exact fun _ => rfl
  · rw [Time.bind_ok] at hs
    obtain ⟨out, hout, hs⟩ := hs
    have hrel := send_rel S hfi hw hk (fun hP => hI.2.2 k hk hP) hout
    exact gather_inv hrel (fun x hx => ((t.evaluable_node S.ev hk).2.1 _
      (t.send_ops _ k _ x hx)).trans hk) hI hs

end Bwd

end TensorEngine.Core.Netsor
