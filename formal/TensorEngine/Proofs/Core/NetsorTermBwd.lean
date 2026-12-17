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

end Bwd

end TensorEngine.Core.Netsor
