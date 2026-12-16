/- The shape of a compiled program's maps (`Core/Netsor.lean`'s `compile`): every initial column is read through its own
   parameter's base constant, every seed through the readout's, and every instruction's matrix and constant are one
   parameter's. Proved by the forward and backward loops' invariants over `FwdOut` and `BwdOut`. -/
import TensorEngine.Proofs.Core.NetsorCompile

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- `e` reads columns of `V` through their parameter's constant (in `P`) and, if `sd`, the seed through `sc`. -/
inductive Shape (P V : List String) (sc : ℕ) : Bool → Expr → Prop
  | g (sd : Bool) (j : ℕ) : Shape P V sc sd (.g j)
  | col (sd : Bool) (q i : ℕ) (n : String) : V[i]? = some n → n ∈ P → q = P.idxOf n →
      Shape P V sc sd (.mul (.c q) (.v i))
  | seed : Shape P V sc true (.mul (.c sc) .seed)
  | act (sd : Bool) (k : Kernel) {e : Expr} : Shape P V sc sd e → Shape P V sc sd (.act k e)
  | vjp (sd : Bool) (k : Kernel) {d x : Expr} : Shape P V sc sd d → Shape P V sc sd x → Shape P V sc sd (.vjp k d x)
  | add (sd : Bool) {a b : Expr} : Shape P V sc sd a → Shape P V sc sd b → Shape P V sc sd (.add a b)
  | mul (sd : Bool) {a b : Expr} : Shape P V sc sd a → Shape P V sc sd b → Shape P V sc sd (.mul a b)

theorem Shape.mono {P P' V V' : List String} {sc : ℕ} {sd : Bool} {e : Expr} (h : Shape P V sc sd e) (hP : P <+: P')
    (hV : V <+: V') : Shape P' V' sc sd e := by
  induction h with
  | g sd j => exact .g sd j
  | col sd q i n h1 h2 h3 =>
    exact .col sd q i n (getElem?_prefix hV h1) (hP.subset h2) (h3.trans (idxOf_prefix hP h2).symm)
  | seed => exact .seed
  | act sd k _ ih => exact .act sd k ih
  | vjp sd k _ _ ihd ihx => exact .vjp sd k ihd ihx
  | add sd _ _ iha ihb => exact .add sd iha ihb
  | mul sd _ _ iha ihb => exact .mul sd iha ihb

/-- A seed-free shape holds at any readout constant, and with the seed allowed. -/
theorem Shape.lift {P V : List String} {sc sc' : ℕ} {sd : Bool} {e : Expr} (h : Shape P V sc sd e) (hsd : sd = false) :
    Shape P V sc' true e := by
  induction h with
  | g sd j => exact .g _ j
  | col sd q i n h1 h2 h3 => exact .col _ q i n h1 h2 h3
  | seed => cases hsd
  | act sd k _ ih => exact .act _ k (ih hsd)
  | vjp sd k _ _ ihd ihx => exact .vjp _ k (ihd hsd) (ihx hsd)
  | add sd _ _ iha ihb => exact .add _ (iha hsd) (ihb hsd)
  | mul sd _ _ iha ihb => exact .mul _ (iha hsd) (ihb hsd)

/-- Instruction `i` applies matrix `q` read at `q`'s constant. -/
def InstrOK (mats params : List String) (i : Instr) : Prop :=
  ∃ q, mats[i.mat]? = some q ∧ q ∈ params ∧ i.scale = params.idxOf q

theorem InstrOK.mono {M M' P P' : List String} {i : Instr} (h : InstrOK M P i) (hM : M <+: M') (hP : P <+: P') :
    InstrOK M' P' i := by
  obtain ⟨q, h1, h2, h3⟩ := h
  exact ⟨q, getElem?_prefix hM h1, hP.subset h2, h3.trans (idxOf_prefix hP h2).symm⟩

/-! ### The forward pass -/

/-- The forward pass's invariant. -/
structure FS (s : State) : Prop where
  bw : s.bw = []
  fw : ∀ u e, (u, e) ∈ s.fw → Shape s.prog.params s.prog.vecs 0 false e
  instrs : ∀ (k : ℕ) (i : Instr), s.prog.instrs[k]? = some i →
    InstrOK s.prog.mats s.prog.params i ∧ Shape s.prog.params s.prog.vecs 0 false i.input
  readout : ∀ x, s.readout = some x → Shape s.prog.params s.prog.vecs 0 false s.prog.readout

theorem FS.zero : FS {} where
  bw := rfl
  fw u e h := by simp at h
  instrs k i h := by simp at h
  readout x h := by simp at h

theorem FS.gen {s s' : State} (hs : FS s) (hle : Le s s') (hbw : s'.bw = []) (A : List (String × Expr))
    (hfw : s'.fw = s.fw ++ A) (hA : ∀ u e, (u, e) ∈ A → Shape s'.prog.params s'.prog.vecs 0 false e)
    (hins : ∀ (k : ℕ) (i : Instr), s'.prog.instrs[k]? = some i → s.prog.instrs[k]? = some i ∨
      (InstrOK s'.prog.mats s'.prog.params i ∧ Shape s'.prog.params s'.prog.vecs 0 false i.input))
    (hrd : ∀ x, s'.readout = some x → s.readout = some x ∨
      Shape s'.prog.params s'.prog.vecs 0 false s'.prog.readout) : FS s' where
  bw := hbw
  fw u e h := by
    rw [hfw, List.mem_append] at h
    rcases h with h | h
    · exact (hs.fw u e h).mono hle.params hle.vecs
    · exact hA u e h
  instrs k i hk := by
    rcases hins k i hk with h | h
    · obtain ⟨h1, h2⟩ := hs.instrs k i h
      exact ⟨h1.mono hle.mats hle.params, h2.mono hle.params hle.vecs⟩
    · exact h
  readout x hx := by
    rcases hrd x hx with h | h
    · obtain ⟨-, hr, -⟩ := hle.readout x h
      rw [hr]
      exact (hs.readout x h).mono hle.params hle.vecs
    · exact h

theorem Shape.col_new {P V : List String} {sc : ℕ} {sd : Bool} (p : String) :
    Shape (ext P p) (V ++ [p]) sc sd (.mul (.c ((ext P p).idxOf p)) (.v V.length)) :=
  .col sd _ _ p (by simp) (mem_ext _ _) rfl

theorem FS.step {c : Cert} {j : ℕ} {g : GOp} {s s' : State} (hs : FS s) (ho : FwdOut c j g s s') : FS s' := by
  cases ho with
  | act h1 h2 h3 h4 =>
    rename_i t k e
    refine hs.gen (le_withFw s _ _) hs.bw [(g.out, .act k e)] rfl ?_ (fun k i h => Or.inl h) fun x hx => Or.inl hx
    intro u e' h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
    exact .act _ k (hs.fw _ _ (lookup_mem h4))
  | biasOut h1 h2 h3 h4 h5 => exact hs
  | biasZero h1 h2 h3 h4 h5 h6 =>
    rename_i p t e
    refine hs.gen (le_withFw s _ _) hs.bw [(g.out, e)] rfl ?_ (fun k i h => Or.inl h) fun x hx => Or.inl hx
    intro u e' h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
    exact hs.fw _ _ (lookup_mem h6)
  | biasDrawn h1 h2 h3 h4 h5 h6 h8 =>
    rename_i p t e
    refine hs.gen ((le_withVec s p g.out).trans (le_withFw _ _ _)) hs.bw [(g.out, _)] rfl ?_
      (fun k i h => Or.inl h) fun x hx => Or.inl hx
    intro u e' h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
    exact .add _ ((hs.fw _ _ (lookup_mem h8)).mono (prefix_ext _ _) (List.prefix_append _ _)) (Shape.col_new p)
  | input h1 h2 h3 h4 h5 h6 h7 =>
    rename_i p t
    refine hs.gen ((le_withVec s p g.out).trans (le_withFw _ _ _)) hs.bw [(g.out, _)] rfl ?_
      (fun k i h => Or.inl h) fun x hx => Or.inl hx
    intro u e' h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
    exact Shape.col_new p
  | square h1 h2 h3 h4 h5 h6 h7 =>
    rename_i p t e
    refine hs.gen ((le_withSquare s p e).trans (le_withFw _ _ _)) hs.bw [(g.out, .g s.prog.instrs.length)] rfl
      (fun u e' h => by
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
        exact .g _ _) ?_ fun x hx => Or.inl hx
    intro k i hk
    simp only [State.withFw, State.withSquare, List.getElem?_append] at hk
    by_cases hkl : k < s.prog.instrs.length
    · refine Or.inl ?_
      simpa [hkl] using hk
    · right
      have hk' : k - s.prog.instrs.length = 0 := by
        by_contra hne
        simp [hkl, hne] at hk
      have hkk : i = Instr.mk ((ext s.prog.mats p).idxOf p) false ((ext s.prog.params p).idxOf p) e false := by
        simpa [hkl, hk'] using hk.symm
      subst hkk
      refine ⟨⟨p, ?_, mem_ext _ _, rfl⟩, ?_⟩
      · exact List.getElem?_idxOf (mem_ext _ _)
      · exact (hs.fw _ _ (lookup_mem h7)).mono (prefix_ext _ _) (List.prefix_refl _)
  | readout h1 h2 h3 h4 h5 h6 h7 h8 =>
    rename_i p t e
    refine hs.gen ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
      List.prefix_refl _, fun x hx => by simp [h7] at hx⟩ hs.bw [] (List.append_nil _).symm (by simp)
      (fun k i h => Or.inl h) fun x hx => Or.inr ?_
    exact (hs.fw _ _ (lookup_mem h8)).mono (prefix_ext _ _) (List.prefix_refl _)

theorem forwardPass_shape (c : Cert) : Wp (forwardPass c) (fun _ s' => FS s') {} := by
  unfold forwardPass
  rw [wp_bind]
  refine Wp.mono (wp_forIn c.ops.zipIdx _ (fun _ s' => FS s') {} FS.zero ?_) ?_
  swap
  · intro _ s' h
    rw [wp_pure]
    exact h
  intro done x rest s' hl hs
  obtain ⟨g, j⟩ := x
  simp only [wp_bind, wp_pure]
  exact (forward_out c j g s').mono fun _ s'' ho => ⟨trivial, hs.step ho⟩

/-! ### The backward pass -/

/-- The backward pass's invariant, from the forward pass's final state `sF`. -/
structure BS (sF s : State) : Prop where
  le : Le sF s
  fw : s.fw = sF.fw
  scale : s.prog.scale = sF.prog.scale
  vecs : s.prog.vecs = sF.prog.vecs
  readout : s.prog.readout = sF.prog.readout
  bw : ∀ u e, (u, e) ∈ s.bw → Shape s.prog.params s.prog.vecs s.prog.scale true e
  instrs : ∀ (k : ℕ) (i : Instr), s.prog.instrs[k]? = some i →
    InstrOK s.prog.mats s.prog.params i ∧ Shape s.prog.params s.prog.vecs s.prog.scale true i.input

/-- A forward row of `sF`, read in `s`. -/
theorem BS.fwShape {sF s : State} (hF : FS sF) (hs : BS sF s) {u : String} {e : Expr} (h : (u, e) ∈ s.fw) :
    Shape s.prog.params s.prog.vecs s.prog.scale true e := by
  rw [hs.fw] at h
  exact ((hF.fw u e h).mono hs.le.params hs.le.vecs).lift rfl

theorem BS.addBw {sF s : State} (hs : BS sF s) (t : String) {e : Expr}
    (he : Shape s.prog.params s.prog.vecs s.prog.scale true e) : BS sF (s.addBw t e) where
  le := hs.le.trans (le_addBw s t e)
  fw := by rw [addBw_fw, hs.fw]
  scale := by rw [addBw_prog, hs.scale]
  vecs := by rw [addBw_prog, hs.vecs]
  readout := by rw [addBw_prog, hs.readout]
  bw u x h := by
    rw [addBw_prog]
    rcases addBw_mem h with h | ⟨-, d, hd, rfl⟩ | ⟨-, rfl⟩
    · exact hs.bw u x h
    · exact .add _ (hs.bw t d hd) he
    · exact he
  instrs k i h := by
    rw [addBw_prog] at h ⊢
    exact hs.instrs k i h

theorem BS.withTranspose {sF s : State} (hs : BS sF s) (p : String) {d : Expr}
    (hd : Shape s.prog.params s.prog.vecs s.prog.scale true d) : BS sF (s.withTranspose p d) where
  le := hs.le.trans (le_withTranspose s p d)
  fw := hs.fw
  scale := hs.scale
  vecs := hs.vecs
  readout := hs.readout
  bw u x h := (hs.bw u x h).mono (prefix_ext _ _) (List.prefix_refl _)
  instrs k i hk := by
    simp only [State.withTranspose, List.getElem?_append] at hk
    by_cases hkl : k < s.prog.instrs.length
    · obtain ⟨h1, h2⟩ := hs.instrs k i (by simpa [hkl] using hk)
      exact ⟨h1.mono (prefix_ext _ _) (prefix_ext _ _), h2.mono (prefix_ext _ _) (List.prefix_refl _)⟩
    · have hk' : k - s.prog.instrs.length = 0 := by
        by_contra hne
        simp [hkl, hne] at hk
      have hkk : i = Instr.mk ((ext s.prog.mats p).idxOf p) true ((ext s.prog.params p).idxOf p) d false := by
        simpa [hkl, hk'] using hk.symm
      subst hkk
      exact ⟨⟨p, List.getElem?_idxOf (mem_ext _ _), mem_ext _ _, rfl⟩, hd.mono (prefix_ext _ _) (List.prefix_refl _)⟩

theorem BS.step {c : Cert} {g : GOp} {sF s s' : State} (hF : FS sF) (hs : BS sF s) (ho : BwdOut c g s s') :
    BS sF s' := by
  cases ho with
  | none h => exact hs
  | act h1 h2 h3 h4 h5 =>
    exact hs.addBw _ (.vjp _ _ (hs.bw _ _ (lookup_mem h1)) (hs.fwShape hF (lookup_mem h5)))
  | bias h1 h2 h3 => exact hs.addBw _ (hs.bw _ _ (lookup_mem h1))
  | skip h1 h2 h3 h4 h5 h6 => exact hs
  | transpose h1 h2 h3 h4 h5 h6 =>
    rename_i d p t
    exact (hs.withTranspose p (hs.bw _ _ (lookup_mem h1))).addBw t (.g _ _)

/-- Every map of `p` has the shape `compile` gives it. -/
structure Prog.Shaped (p : Prog) : Prop where
  instrs : ∀ (k : ℕ) (i : Instr), p.instrs[k]? = some i →
    InstrOK p.mats p.params i ∧ Shape p.params p.vecs p.scale true i.input
  readout : Shape p.params p.vecs p.scale true p.readout
  rows : ∀ r ∈ p.rows, Shape p.params p.vecs p.scale true r.expr

theorem backwardPass_shape (c : Cert) {r : ℕ} {input : String} {sF : State} (hF : FS sF)
    (hro : sF.readout = some (r, input)) : Wp (backwardPass c r input) (fun _ s' => s'.prog.Shaped) sF := by
  unfold backwardPass
  simp only [wp_bind, wp_modify, wp_get]
  set s1 : State := { sF with prog.forward := sF.prog.instrs.length } with hs1
  have h1 : BS sF s1 :=
    { le := ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
        List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩
      fw := rfl
      scale := rfl
      vecs := rfl
      readout := rfl
      bw := fun u e h => by simp [hs1, hF.bw] at h
      instrs := fun k i hk => by
        obtain ⟨h2, h3⟩ := hF.instrs k i hk
        exact ⟨h2, h3.lift rfl⟩ }
  rw [wp_addBw]
  refine Wp.mono (wp_forIn ((c.ops.take r).reverse) _ (fun _ s' => BS sF s') _
    (h1.addBw input .seed) ?_) ?_
  swap
  · intro _ s' h
    simp only [wp_set]
    refine ⟨fun k i hk => h.instrs k i hk, ?_, fun x hx => ?_⟩
    · rw [h.readout]
      exact ((hF.readout _ hro).mono h.le.params h.le.vecs).lift rfl
    · simp only [List.mem_append, List.mem_map] at hx
      rcases hx with ⟨⟨u, e⟩, hm, rfl⟩ | ⟨⟨u, e⟩, hm, rfl⟩
      · exact h.fwShape hF hm
      · exact h.bw u e hm
  intro done x rest s' hl hs
  simp only [wp_bind, wp_pure]
  exact (backward_wp c x s').mono fun _ s'' ho => ⟨trivial, hs.step hF ho⟩

theorem go_shape (c : Cert) : Wp (compile.go c) (fun _ s' => s'.prog.Shaped) {} := by
  unfold compile.go
  rw [wp_bind]
  refine (forwardPass_shape c).mono fun _ sF hF => ?_
  simp only [wp_bind, wp_get]
  cases hro : sF.readout with
  | none => exact wp_throw _ _ _
  | some ri =>
    obtain ⟨r, input⟩ := ri
    simp only [wp_bind, wp_ite, wp_throw]
    exact ⟨fun _ => trivial, fun _ => backwardPass_shape c hF hro⟩

/-- **Every compiled program has the shape**: each column and seed read through its own constant. -/
theorem compile_shaped {c : Cert} {p : Prog} (hc : compile c = .ok p) : p.Shaped := by
  unfold compile at hc
  by_cases h1 : (!c.streams.isEmpty) = true
  · simp [h1] at hc
    cases hc
  by_cases h2 : (!decide (c.ops.map (·.out)).Nodup) = true
  · simp [h1, h2] at hc
    cases hc
  by_cases h3 : scaledAct c = true
  · simp [h1, h2, h3] at hc
    cases hc
  by_cases h4 : sharedParam c = true
  · simp [h1, h2, h3, h4] at hc
    cases hc
  simp only [h1, h2, h3, h4] at hc
  cases hl : lossLaw c with
  | error e => simp [hl, bind, Except.bind] at hc
  | ok x =>
  simp only [hl, bind, Except.bind] at hc
  cases hr : (compile.go c).run {} with
  | error e => simp [hr] at hc
  | ok v =>
    obtain ⟨⟨⟩, s'⟩ := v
    simp only [hr] at hc
    obtain rfl : s'.prog = p := Except.ok.inj hc
    exact go_shape c _ _ hr

end TensorEngine.Core.Netsor
