/- What `compile` (`Core/Netsor.lean`) produces: a weakest-precondition calculus for its state monad, and the
   invariants its forward and backward loops keep, from which `compile_sound` is read off. -/
import TensorEngine.Proofs.Core.NetsorDenote

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-! ### A weakest-precondition calculus for the compiler's monad -/

/-- `m` run from `s` ends only in values and states satisfying `Q`. -/
def Wp {α : Type} (m : M α) (Q : α → State → Prop) (s : State) : Prop :=
  ∀ a s', m.run s = .ok (a, s') → Q a s'

@[simp] theorem wp_pure {α : Type} (a : α) (Q : α → State → Prop) (s : State) :
    Wp (pure a : M α) Q s ↔ Q a s := by
  constructor
  · intro h
    exact h a s rfl
  · intro h a' s' h'
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj h')
    exact h

theorem wp_bind {α β : Type} (m : M α) (f : α → M β) (Q : β → State → Prop) (s : State) :
    Wp (m >>= f) Q s ↔ Wp m (fun a s' => Wp (f a) Q s') s := by
  constructor
  · intro h a s' hm b s'' hf
    apply h
    rw [StateT.run_bind, hm]
    exact hf
  · intro h b s'' hr
    rw [StateT.run_bind] at hr
    cases hm : m.run s with
    | error e =>
      rw [hm] at hr
      cases hr
    | ok r =>
      obtain ⟨a, s'⟩ := r
      rw [hm] at hr
      exact h a s' hm b s'' hr

theorem wp_map {α β : Type} (f : α → β) (m : M α) (Q : β → State → Prop) (s : State) :
    Wp (f <$> m) Q s ↔ Wp m (fun a => Q (f a)) s := by
  rw [← bind_pure_comp, wp_bind]
  simp only [wp_pure]

theorem wp_throw {α : Type} (e : String) (Q : α → State → Prop) (s : State) : Wp (throw e : M α) Q s := by
  intro a s' h
  cases h

@[simp] theorem wp_throw_iff {α : Type} (e : String) (Q : α → State → Prop) (s : State) :
    Wp (throw e : M α) Q s ↔ True := iff_true_intro (wp_throw e Q s)

theorem wp_throw_bind {α β : Type} (e : String) (f : α → M β) (Q : β → State → Prop) (s : State) :
    Wp ((throw e : M α) >>= f) Q s := by
  rw [wp_bind]
  exact wp_throw _ _ _

theorem wp_ite {α : Type} (b : Prop) [Decidable b] (m₁ m₂ : M α) (Q : α → State → Prop) (s : State) :
    Wp (if b then m₁ else m₂) Q s ↔ (b → Wp m₁ Q s) ∧ (¬b → Wp m₂ Q s) := by
  by_cases h : b <;> simp [h]

theorem wp_get (Q : State → State → Prop) (s : State) : Wp (get : M State) Q s ↔ Q s s := wp_pure s _ s

theorem wp_set (t : State) (Q : Unit → State → Prop) (s : State) : Wp (set t : M Unit) Q s ↔ Q () t := by
  constructor
  · intro h
    exact h () t rfl
  · intro h a' s' h'
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Except.ok.inj h')
    exact h

theorem wp_modify (f : State → State) (Q : Unit → State → Prop) (s : State) :
    Wp (modify f : M Unit) Q s ↔ Q () (f s) := by
  constructor
  · intro h
    exact h () (f s) rfl
  · intro h a' s' h'
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Except.ok.inj h')
    exact h

theorem wp_liftM {α : Type} (x : Except Refusal α) (Q : α → State → Prop) (s : State) :
    Wp (liftM x : M α) Q s ↔ ∀ a, x = .ok a → Q a s := by
  constructor
  · intro h a hx
    exact h a s (by simp [liftM, monadLift, MonadLift.monadLift, StateT.lift, StateT.run, hx, bind, Except.bind,
      pure, Except.pure])
  · intro h a' s' h'
    cases hx : x with
    | error e => simp [hx, liftM, monadLift, MonadLift.monadLift, StateT.lift, StateT.run, bind, Except.bind] at h'
    | ok a =>
      simp [hx, liftM, monadLift, MonadLift.monadLift, StateT.lift, StateT.run, bind, Except.bind, pure,
        Except.pure] at h'
      obtain ⟨rfl, rfl⟩ := h'
      exact h _ hx

/-- The list with `p` appended unless it is there. -/
def ext (l : List String) (p : String) : List String := if p ∈ l then l else l ++ [p]

theorem idxOf?_of_mem {l : List String} {a : String} (h : a ∈ l) : l.idxOf? a = some (l.idxOf a) := by
  induction l with
  | nil => simp at h
  | cons x l ih =>
    by_cases hx : x = a
    · subst hx
      simp [List.idxOf?, List.idxOf, List.findIdx?_cons, List.findIdx_cons]
    · have h' : a ∈ l := by simpa [Ne.symm hx] using h
      have := ih h'
      simp only [List.idxOf?, List.idxOf, List.findIdx?_cons, List.findIdx_cons] at this ⊢
      simp [hx, this]

theorem wp_const (p : String) (Q : Nat → State → Prop) (s : State) :
    Wp (const p) Q s ↔ Q ((ext s.prog.params p).idxOf p) { s with prog.params := ext s.prog.params p } := by
  unfold const
  rw [wp_bind, wp_get]
  by_cases h : p ∈ s.prog.params
  · simp [h, idxOf?_of_mem h, ext]
  · simp [h, List.idxOf?_eq_none_iff.2 h, wp_map, wp_set, ext, List.idxOf_append_of_notMem h]

theorem wp_mat (p : String) (Q : Nat → State → Prop) (s : State) :
    Wp (mat p) Q s ↔ Q ((ext s.prog.mats p).idxOf p) { s with prog.mats := ext s.prog.mats p } := by
  unfold mat
  rw [wp_bind, wp_get]
  by_cases h : p ∈ s.prog.mats
  · simp [h, idxOf?_of_mem h, ext]
  · simp [h, List.idxOf?_eq_none_iff.2 h, wp_map, wp_set, ext, List.idxOf_append_of_notMem h]

theorem wp_vec (p : String) (Q : Nat → State → Prop) (s : State) : Wp (vec p) Q s ↔
    (p ∉ s.prog.vecs → Q s.prog.vecs.length { s with prog.vecs := s.prog.vecs ++ [p] }) := by
  unfold vec
  rw [wp_bind, wp_get]
  by_cases h : p ∈ s.prog.vecs
  · simpa [h] using wp_throw_bind _ _ _ _
  · simp [h, wp_map, wp_set]

theorem wp_instr (m : Nat) (tr : Bool) (sc : Nat) (e : Expr) (Q : Expr → State → Prop) (s : State) :
    Wp (instr m tr sc e) Q s ↔
      Q (.g s.prog.instrs.length) { s with prog.instrs := s.prog.instrs ++ [Instr.mk m tr sc e] } := by
  unfold instr
  rw [wp_bind, wp_get]
  simp [wp_map, wp_set]

theorem wp_fwOf (t : String) (Q : Expr → State → Prop) (s : State) :
    Wp (fwOf t) Q s ↔ ∀ e, s.fw.lookup t = some e → Q e s := by
  unfold fwOf
  rw [wp_bind, wp_get]
  cases h : s.fw.lookup t <;> simp [wp_throw]

theorem wp_setFw (t : String) (e : Expr) (Q : Unit → State → Prop) (s : State) :
    Wp (setFw t e) Q s ↔ Q () { s with fw := s.fw ++ [(t, e)] } := by
  unfold setFw
  rw [wp_modify]

/-- `addBw t e`'s result: `e` added to `t`'s gradient row. -/
def State.addBw (s : State) (t : String) (e : Expr) : State :=
  match s.bw.lookup t with
  | some d => { s with bw := s.bw.map fun (u, x) => (u, if u == t then .add d e else x) }
  | Option.none => { s with bw := s.bw ++ [(t, e)] }

theorem wp_addBw (t : String) (e : Expr) (Q : Unit → State → Prop) (s : State) :
    Wp (addBw t e) Q s ↔ Q () (s.addBw t e) := by
  unfold addBw State.addBw
  rw [wp_modify]
  exact Iff.rfl

theorem wp_single (g : GOp) (Q : String → State → Prop) (s : State) :
    Wp (single g) Q s ↔ ∀ t, g.ins = [t] → Q t s := by
  unfold single
  cases h : g.ins with
  | nil => simp [wp_throw]
  | cons a l => cases l <;> simp [wp_throw]

theorem wp_param (g : GOp) (Q : String → State → Prop) (s : State) :
    Wp (param g) Q s ↔ ∀ q, g.param = some q → Q q s := by
  unfold param
  cases h : g.param <;> simp [wp_throw]

/-- A list loop whose body always yields keeps an invariant `Inv` of the prefix processed. -/
theorem wp_forIn {α : Type} (l : List α) (body : α → PUnit → M (ForInStep PUnit)) (Inv : List α → State → Prop)
    (s : State) (h0 : Inv [] s)
    (hs : ∀ done x rest s', done ++ x :: rest = l → Inv done s' →
      Wp (body x ⟨⟩) (fun r s'' => r = ForInStep.yield ⟨⟩ ∧ Inv (done ++ [x]) s'') s') :
    Wp (forIn l ⟨⟩ body) (fun _ s' => Inv l s') s := by
  suffices h : ∀ rest done s', done ++ rest = l → Inv done s' →
      Wp (forIn rest ⟨⟩ body) (fun _ s'' => Inv l s'') s' by
    exact h l [] s rfl h0
  intro rest
  induction rest with
  | nil =>
    intro done s' hl hi
    rw [List.forIn_nil, wp_pure]
    simpa [← hl] using hi
  | cons x rest ih =>
    intro done s' hl hi
    rw [List.forIn_cons, wp_bind]
    intro r s'' hr
    obtain ⟨rfl, hi'⟩ := hs done x rest s' hl hi r s'' hr
    exact ih (done ++ [x]) s'' (by simpa using hl) hi'

theorem Wp.mono {α : Type} {m : M α} {Q Q' : α → State → Prop} {s : State} (h : Wp m Q s)
    (hq : ∀ a s', Q a s' → Q' a s') : Wp m Q' s :=
  fun a s' hr => hq a s' (h a s' hr)

/-! ### The forward pass's outcomes -/

/-- `s` with `e` the forward row of `t`. -/
def State.withFw (s : State) (t : String) (e : Expr) : State := { s with fw := s.fw ++ [(t, e)] }

/-- `s` after `const p` and `vec p`. -/
def State.withVec (s : State) (p : String) : State :=
  { s with prog.params := ext s.prog.params p, prog.vecs := s.prog.vecs ++ [p] }

/-- `s` after `mat p`, `const p` and the appended forward instruction on input `e`. -/
def State.withSquare (s : State) (p : String) (e : Expr) : State :=
  { s with prog.mats := ext s.prog.mats p, prog.params := ext s.prog.params p,
           prog.instrs := s.prog.instrs ++ [Instr.mk ((ext s.prog.mats p).idxOf p) false
             ((ext s.prog.params p).idxOf p) e] }

/-- `s` after the readout (op `j`, parameter `p`, input `t` with row `e`) is compiled. -/
def State.withReadout (s : State) (p : String) (j : Nat) (t : String) (e : Expr) : State :=
  { s with prog.params := ext s.prog.params p, readout := some (j, t), prog.readout := e,
           prog.scale := (ext s.prog.params p).idxOf p }

/-- The compiler is past the readout and `t` is its output (so a bias reading it is the readout's own). -/
def readoutBias (c : Cert) (s : State) (t : String) : Bool :=
  s.readout.any fun (r, _) => (c.ops[r]?).any (·.out == t)

theorem forwardAct_wp (g : GOp) (s : State) : Wp (forwardAct g) (fun _ s' =>
    ∃ t k e, g.ins = [t] ∧ Kernel.ofName (Protocol.str g.fields "fn" "") = some k ∧ s.fw.lookup t = some e ∧
      s' = s.withFw g.out (.act k e)) s := by
  unfold forwardAct
  cases hk : Kernel.ofName (Protocol.str g.fields "fn" "") with
  | none => simp
  | some k =>
    simp only [wp_bind, wp_single, wp_fwOf, wp_setFw]
    intro t ht e he
    exact ⟨t, k, e, ht, rfl, he, rfl⟩

theorem forwardBias_wp (c : Cert) (g : GOp) (p t : String) (fout : Rat) (s : State) :
    Wp (forwardBias c g p t fout) (fun _ s' =>
      (readoutBias c s t = true ∧ s' = s) ∨
      (readoutBias c s t = false ∧ varOf c "sigma" p = none ∧ ∃ e, s.fw.lookup t = some e ∧
        s' = s.withFw g.out e) ∨
      (readoutBias c s t = false ∧ (varOf c "sigma" p).isSome = true ∧ gauge c g p = .ok 0 ∧
        p ∉ s.prog.vecs ∧ ∃ e, s.fw.lookup t = some e ∧
        s' = (s.withVec p).withFw g.out (.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length))))) s := by
  unfold forwardBias
  simp only [wp_bind, wp_ite, wp_get, wp_pure, wp_fwOf, wp_setFw, wp_liftM, wp_const, wp_vec, wp_throw_iff]
  refine ⟨fun h => Or.inl ⟨h, trivial⟩, fun h => ?_⟩
  have hr : readoutBias c s t = false := by simpa [readoutBias] using h
  refine ⟨fun hd e he => Or.inr (Or.inl ⟨hr, by simpa using hd, e, he, rfl⟩), fun hd a ha => ?_⟩
  refine ⟨fun _ => trivial, fun hne e he hv => Or.inr (Or.inr ⟨hr, Option.isSome_iff_ne_none.2 (by simpa using hd), ?_, hv, e, he, rfl⟩)⟩
  simp only [bne_iff_ne, ne_eq, Bool.or_eq_true, not_or, not_not] at hne
  rw [ha, hne.2]

theorem forwardInput_wp (c : Cert) (g : GOp) (p : String) (s : State) :
    Wp (forwardInput c g p) (fun _ s' => Lookup.selects (produced c) g.ins g.encs = true ∧ gauge c g p = .ok 0 ∧
      p ∉ s.prog.vecs ∧
      s' = (s.withVec p).withFw g.out (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length))) s := by
  unfold forwardInput
  simp only [wp_bind, wp_ite, wp_setFw, wp_liftM, wp_const, wp_vec, wp_throw_iff]
  refine ⟨fun _ => trivial, fun hs a ha => ⟨fun _ => trivial, fun hne hv => ⟨by simpa using hs, ?_, hv, rfl⟩⟩⟩
  simp only [bne_iff_ne, ne_eq, not_not] at hne
  rw [ha, hne]

theorem forwardSquare_wp (c : Cert) (g : GOp) (p t : String) (s : State) :
    Wp (forwardSquare c g p t) (fun _ s' => gauge c g p = .ok (-1/2) ∧ ∃ e, s.fw.lookup t = some e ∧
      s' = (s.withSquare p e).withFw g.out (.g s.prog.instrs.length)) s := by
  unfold forwardSquare
  simp only [wp_bind, wp_ite, wp_setFw, wp_liftM, wp_const, wp_mat, wp_fwOf, wp_instr, wp_throw_iff]
  refine fun a ha => ⟨fun _ => trivial, fun hne e he => ⟨?_, e, he, rfl⟩⟩
  simp only [bne_iff_ne, ne_eq, not_not] at hne
  rw [ha, hne]

theorem forwardReadout_wp (c : Cert) (j : Nat) (g : GOp) (p t : String) (s : State) :
    Wp (forwardReadout c j g p t) (fun _ s' => gauge c g p = .ok (-1) ∧ s.readout = none ∧ ∃ e,
      s.fw.lookup t = some e ∧ s' = s.withReadout p j t e) s := by
  unfold forwardReadout
  simp only [wp_bind, wp_ite, wp_get, wp_liftM, wp_const, wp_fwOf, wp_modify, wp_throw_iff]
  refine fun a ha => ⟨fun _ => trivial, fun hne => ⟨fun _ => trivial, fun hnone e he => ⟨?_, ?_, e, he, rfl⟩⟩⟩
  · simp only [bne_iff_ne, ne_eq, not_not] at hne
    rw [ha, hne]
  · simpa using hnone

/-- What one forward step did, op `g` at index `j`. -/
inductive FwdOut (c : Cert) (j : ℕ) (g : GOp) (s : State) : State → Prop
  | act {t k e} : g.ins = [t] → Protocol.str g.fields "kind" "" = "act" →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → s.fw.lookup t = some e →
      FwdOut c j g s (s.withFw g.out (.act k e))
  | biasOut {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = true → FwdOut c j g s s
  | biasZero {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = false → varOf c "sigma" p = none → s.fw.lookup t = some e →
      FwdOut c j g s (s.withFw g.out e)
  | biasDrawn {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = false → (varOf c "sigma" p).isSome = true → gauge c g p = .ok 0 →
      p ∉ s.prog.vecs → s.fw.lookup t = some e →
      FwdOut c j g s ((s.withVec p).withFw g.out
        (.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length))))
  | input {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 0 → size c g "pout" = .ok 1 → Lookup.selects (produced c) g.ins g.encs = true →
      gauge c g p = .ok 0 → p ∉ s.prog.vecs →
      FwdOut c j g s ((s.withVec p).withFw g.out (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)))
  | square {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 1 → gauge c g p = .ok (-1/2) → s.fw.lookup t = some e →
      FwdOut c j g s ((s.withSquare p e).withFw g.out (.g s.prog.instrs.length))
  | readout {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 0 → gauge c g p = .ok (-1) → s.readout = none →
      s.fw.lookup t = some e →
      FwdOut c j g s (s.withReadout p j t e)

theorem forward_wp (c : Cert) (j : ℕ) (g : GOp) (s : State) :
    Wp (forward c j g) (fun _ s' => FwdOut c j g s s') s := by
  unfold forward
  simp only [wp_bind, wp_ite, wp_param, wp_single, wp_liftM, wp_throw_iff]
  refine ⟨fun _ => trivial, fun _ => ⟨fun _ => trivial, fun _ => ⟨fun hk => ?_, fun hk => ⟨fun hlb q hq => ?_,
    fun _ => trivial⟩⟩⟩⟩
  · exact (forwardAct_wp g s).mono fun _ _ ⟨t, k, e, ht, hk', he, hs⟩ =>
      hs ▸ FwdOut.act ht (by simpa using hk) hk' he
  refine ⟨fun _ => trivial, fun _ a ha a₂ ha₂ => ⟨fun _ => trivial, fun _ t ht => ⟨fun hb => ?_, fun hb => ?_⟩⟩⟩
  · have hb' : Protocol.str g.fields "kind" "" = "bias" := by simpa using hb
    refine (forwardBias_wp c g q t a₂ s).mono fun _ s' h => ?_
    rcases h with ⟨h1, rfl⟩ | ⟨h1, h2, e, he, rfl⟩ | ⟨h1, h2, h3, h4, e, he, rfl⟩
    · exact FwdOut.biasOut hq ht hb' h1
    · exact FwdOut.biasZero hq ht hb' h1 h2 he
    · exact FwdOut.biasDrawn hq ht hb' h1 h2 h3 h4 he
  · have hl : Protocol.str g.fields "kind" "" = "linear" := by
      simp only [Bool.or_eq_true, beq_iff_eq] at hlb
      simp only [beq_iff_eq] at hb
      rcases hlb with h | h
      · exact h
      · exact absurd h hb
    refine ⟨fun h01 => ?_, fun _ => ⟨fun h11 => ?_, fun _ => ⟨fun h10 => ?_, fun _ => trivial⟩⟩⟩
    · simp only [Bool.and_eq_true, beq_iff_eq] at h01
      obtain ⟨rfl, rfl⟩ := h01
      exact (forwardInput_wp c g q s).mono fun _ s' ⟨h1, h2, h3, h4⟩ => h4 ▸ FwdOut.input hq ht hl ha ha₂ h1 h2 h3
    · simp only [Bool.and_eq_true, beq_iff_eq] at h11
      obtain ⟨rfl, rfl⟩ := h11
      exact (forwardSquare_wp c g q t s).mono fun _ s' ⟨h1, e, he, h2⟩ => h2 ▸ FwdOut.square hq ht hl ha ha₂ h1 he
    · simp only [Bool.and_eq_true, beq_iff_eq] at h10
      obtain ⟨rfl, rfl⟩ := h10
      exact (forwardReadout_wp c j g q t s).mono fun _ s' ⟨h1, h2, e, he, h3⟩ =>
        h3 ▸ FwdOut.readout hq ht hl ha ha₂ h1 h2 he

/-! ### The backward pass's outcomes -/

/-- `s` after `mat p`, `const p` and the appended backward instruction on input `d`. -/
def State.withTranspose (s : State) (p : String) (d : Expr) : State :=
  { s with prog.mats := ext s.prog.mats p, prog.params := ext s.prog.params p,
           prog.instrs := s.prog.instrs ++ [Instr.mk ((ext s.prog.mats p).idxOf p) true
             ((ext s.prog.params p).idxOf p) d] }

theorem backwardAct_wp (g : GOp) (d : Expr) (s : State) : Wp (backwardAct g d) (fun _ s' =>
    ∃ t k e, g.ins = [t] ∧ Kernel.ofName (Protocol.str g.fields "fn" "") = some k ∧ s.fw.lookup t = some e ∧
      s' = s.addBw t (.vjp k d e)) s := by
  unfold backwardAct
  simp only [wp_bind, wp_single]
  intro t ht
  cases hk : Kernel.ofName (Protocol.str g.fields "fn" "") with
  | none => simp
  | some k =>
    simp only [wp_bind, wp_fwOf, wp_addBw]
    intro e he
    exact ⟨t, k, e, ht, rfl, he, rfl⟩

theorem backwardLinear_wp (c : Cert) (g : GOp) (d : Expr) (s : State) : Wp (backwardLinear c g d) (fun _ s' =>
    ∃ p, g.param = some p ∧ ((∃ a, size c g "pin" = .ok a ∧ ¬(a == 1) = true) ∧ s' = s ∨
      size c g "pin" = .ok 1 ∧ ∃ t, g.ins = [t] ∧
        s' = (s.withTranspose p d).addBw t (.g s.prog.instrs.length))) s := by
  unfold backwardLinear
  simp only [wp_bind, wp_ite, wp_param, wp_liftM, wp_single, wp_mat, wp_const, wp_instr, wp_addBw, wp_pure]
  intro p hp a ha
  refine ⟨fun h1 t ht => ⟨p, hp, Or.inr ⟨?_, t, ht, rfl⟩⟩, fun h1 => ⟨p, hp, Or.inl ⟨⟨a, ha, h1⟩, trivial⟩⟩⟩
  simpa [ha] using h1

/-- What one backward step did, op `g`. -/
inductive BwdOut (c : Cert) (g : GOp) (s : State) : State → Prop
  | none : s.bw.lookup g.out = none → BwdOut c g s s
  | act {d t k e} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" = "act" → g.ins = [t] →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → s.fw.lookup t = some e →
      BwdOut c g s (s.addBw t (.vjp k d e))
  | bias {d t} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" = "bias" → g.ins = [t] →
      BwdOut c g s (s.addBw t d)
  | skip {d p a} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" ≠ "act" →
      Protocol.str g.fields "kind" "" ≠ "bias" → g.param = some p → size c g "pin" = .ok a → ¬(a == 1) = true →
      BwdOut c g s s
  | transpose {d p t} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" ≠ "act" →
      Protocol.str g.fields "kind" "" ≠ "bias" → g.param = some p → size c g "pin" = .ok 1 → g.ins = [t] →
      BwdOut c g s ((s.withTranspose p d).addBw t (.g s.prog.instrs.length))

theorem backward_wp (c : Cert) (g : GOp) (s : State) : Wp (backward c g) (fun _ s' => BwdOut c g s s') s := by
  unfold backward
  simp only [wp_bind, wp_get]
  cases hd : s.bw.lookup g.out with
  | none => simpa using BwdOut.none hd
  | some d =>
    simp only [wp_ite, wp_bind, wp_single, wp_addBw]
    refine ⟨fun hk => ?_, fun hk => ⟨fun hb t ht => ?_, fun hb => ?_⟩⟩
    · exact (backwardAct_wp g d s).mono fun _ s' ⟨t, k, e, ht, hk', he, hs⟩ =>
        hs ▸ BwdOut.act hd (by simpa using hk) ht hk' he
    · exact BwdOut.bias hd (by simpa using hb) ht
    · exact (backwardLinear_wp c g d s).mono fun _ s' ⟨p, hp, h⟩ => by
        rcases h with ⟨⟨a, ha, h1⟩, rfl⟩ | ⟨h1, t, ht, rfl⟩
        · exact BwdOut.skip hd (by simpa using hk) (by simpa using hb) hp ha h1
        · exact BwdOut.transpose hd (by simpa using hk) (by simpa using hb) hp h1 ht

/-! ### Lists the compiler only appends to -/

theorem lookup_mem {α : Type} [BEq String] [LawfulBEq String] {l : List (String × α)} {t : String} {e : α}
    (h : l.lookup t = some e) : (t, e) ∈ l := by
  induction l with
  | nil => simp [List.lookup] at h
  | cons x l ih =>
    obtain ⟨u, v⟩ := x
    by_cases hu : t = u
    · subst hu
      simp [List.lookup] at h
      simp [h]
    · have : (t == u) = false := by simpa using hu
      simp [List.lookup, this] at h
      exact List.mem_cons_of_mem _ (ih h)

theorem lookup_none_iff {α : Type} {l : List (String × α)} {t : String} :
    l.lookup t = none ↔ ∀ e, (t, e) ∉ l := by
  induction l with
  | nil => simp [List.lookup]
  | cons x l ih =>
    obtain ⟨u, v⟩ := x
    by_cases hu : t = u
    · subst hu
      simp only [List.lookup, beq_self_eq_true, reduceCtorEq, false_iff]
      intro h
      exact h v (List.mem_cons_self ..)
    · have : (t == u) = false := by simpa using hu
      simp [List.lookup, this, ih, hu]

theorem lookup_prefix {α : Type} {l l' : List (String × α)} (h : l <+: l') {t : String} {e : α}
    (hl : l.lookup t = some e) : l'.lookup t = some e := by
  obtain ⟨a, rfl⟩ := h
  induction l with
  | nil => simp [List.lookup] at hl
  | cons x l ih =>
    obtain ⟨u, v⟩ := x
    by_cases hu : t = u
    · subst hu
      simpa [List.lookup] using hl
    · have : (t == u) = false := by simpa using hu
      simp only [List.cons_append, List.lookup, this] at hl ⊢
      exact ih hl

theorem lookup_append_none {α : Type} {l : List (String × α)} {t u : String} {e : α} (h : l.lookup t = none)
    (hu : t ≠ u) : (l ++ [(u, e)]).lookup t = none := by
  rw [lookup_none_iff] at h ⊢
  intro e' he'
  rcases List.mem_append.1 he' with h1 | h1
  · exact h e' h1
  · simp at h1
    exact hu h1.1

theorem lookup_append_new {α : Type} {l : List (String × α)} {t : String} {e : α} (h : l.lookup t = none) :
    (l ++ [(t, e)]).lookup t = some e := by
  induction l with
  | nil => simp [List.lookup]
  | cons x l ih =>
    obtain ⟨u, v⟩ := x
    have hu : t ≠ u := by
      intro hu
      subst hu
      simp [List.lookup] at h
    have : (t == u) = false := by simpa using hu
    simp only [List.cons_append, List.lookup, this] at h ⊢
    exact ih h

theorem idxOf_prefix {l l' : List String} (h : l <+: l') {q : String} (hq : q ∈ l) : l'.idxOf q = l.idxOf q := by
  obtain ⟨a, rfl⟩ := h
  exact List.idxOf_append_of_mem hq

theorem getElem?_prefix {α : Type} {l l' : List α} (h : l <+: l') {k : ℕ} {a : α} (hk : l[k]? = some a) :
    l'[k]? = some a := by
  obtain ⟨b, rfl⟩ := h
  rw [List.getElem?_append_left]
  · exact hk
  · exact (List.getElem?_eq_some_iff.1 hk).1

theorem mem_ext (l : List String) (p : String) : p ∈ ext l p := by
  unfold ext
  split_ifs with h
  · exact h
  · simp

theorem prefix_ext (l : List String) (p : String) : l <+: ext l p := by
  unfold ext
  split_ifs
  · exact List.prefix_refl _
  · exact List.prefix_append _ _

theorem idxOf_ext_lt (l : List String) (p : String) : (ext l p).idxOf p < (ext l p).length :=
  List.idxOf_lt_length_iff.2 (mem_ext l p)

/-- `s'` extends `s`: every list the compiler appends to only grew, and the readout once set stayed. -/
structure Le (s s' : State) : Prop where
  fw : s.fw <+: s'.fw
  params : s.prog.params <+: s'.prog.params
  vecs : s.prog.vecs <+: s'.prog.vecs
  mats : s.prog.mats <+: s'.prog.mats
  instrs : s.prog.instrs <+: s'.prog.instrs
  readout : ∀ x, s.readout = some x → s'.readout = some x ∧ s'.prog.readout = s.prog.readout ∧
    s'.prog.scale = s.prog.scale

theorem Le.refl (s : State) : Le s s :=
  ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    fun _ h => ⟨h, rfl, rfl⟩⟩

theorem Le.trans {s s' s'' : State} (h : Le s s') (h' : Le s' s'') : Le s s'' :=
  ⟨h.fw.trans h'.fw, h.params.trans h'.params, h.vecs.trans h'.vecs, h.mats.trans h'.mats, h.instrs.trans h'.instrs,
    fun x hx => by
      obtain ⟨a, b, c⟩ := h.readout x hx
      obtain ⟨a', b', c'⟩ := h'.readout x a
      exact ⟨a', b'.trans b, c'.trans c⟩⟩

/-! ### What the compiler recorded for each op -/

/-- `t` is the output of an op before op `j`. -/
def Made (c : Cert) (j : ℕ) (t : String) : Prop := ∃ j' < j, (c.ops[j']?).map (·.out) = some t

/-- The readout (op `j`) as the compiler left it. -/
def RdDone (c : Cert) (j : ℕ) (s : State) (g : GOp) : Prop :=
  ∃ p t e, g.param = some p ∧ g.ins = [t] ∧ Protocol.str g.fields "kind" "" = "linear" ∧
    size c g "pin" = .ok 1 ∧ size c g "pout" = .ok 0 ∧ gauge c g p = .ok (-1) ∧ Made c j t ∧
    s.fw.lookup t = some e ∧ s.fw.lookup g.out = none ∧ s.readout = some (j, t) ∧ s.prog.readout = e ∧
    p ∈ s.prog.params ∧ s.prog.scale = s.prog.params.idxOf p

theorem RdDone.mono {c : Cert} {j : ℕ} {s s' : State} {g : GOp} (h : RdDone c j s g) (hl : Le s s')
    (hn : s.fw.lookup g.out = none → s'.fw.lookup g.out = none) : RdDone c j s' g := by
  obtain ⟨p, t, e, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩ := h
  obtain ⟨r1, r2, r3⟩ := hl.readout _ h10
  refine ⟨p, t, e, h1, h2, h3, h4, h5, h6, h7, lookup_prefix hl.fw h8, hn h9, r1, r2.trans h11,
    hl.params.subset h12, ?_⟩
  rw [r3, h13, idxOf_prefix hl.params h12]

/-- What the compiler recorded for op `g` (index `j`) in state `s`. -/
inductive Done (c : Cert) (j : ℕ) (s : State) (g : GOp) : Prop
  | act {t k e} : g.ins = [t] → Protocol.str g.fields "kind" "" = "act" →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → Made c j t → s.fw.lookup t = some e →
      s.fw.lookup g.out = some (.act k e) → Done c j s g
  | biasOut {t} : g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" → s.fw.lookup g.out = none →
      Done c j s g
  | biasZero {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      varOf c "sigma" p = none → Made c j t → s.fw.lookup t = some e → s.fw.lookup g.out = some e →
      Done c j s g
  | biasDrawn {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      (varOf c "sigma" p).isSome = true → gauge c g p = .ok 0 → Made c j t → p ∈ s.prog.params →
      p ∈ s.prog.vecs → s.fw.lookup t = some e →
      s.fw.lookup g.out = some (.add e (.mul (.c (s.prog.params.idxOf p)) (.v (s.prog.vecs.idxOf p)))) →
      Done c j s g
  | input {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 0 → size c g "pout" = .ok 1 → produced c t = false → gauge c g p = .ok 0 →
      p ∈ s.prog.params → p ∈ s.prog.vecs →
      s.fw.lookup g.out = some (.mul (.c (s.prog.params.idxOf p)) (.v (s.prog.vecs.idxOf p))) → Done c j s g
  | square {p t e k} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 1 → gauge c g p = .ok (-1/2) → Made c j t →
      s.fw.lookup t = some e → s.fw.lookup g.out = some (.g k) → p ∈ s.prog.mats → p ∈ s.prog.params →
      s.prog.instrs[k]? = some (Instr.mk (s.prog.mats.idxOf p) false (s.prog.params.idxOf p) e) → Done c j s g
  | readout : RdDone c j s g → Done c j s g

theorem Done.mono {c : Cert} {j : ℕ} {s s' : State} {g : GOp} (h : Done c j s g) (hl : Le s s')
    (hn : s.fw.lookup g.out = none → s'.fw.lookup g.out = none) : Done c j s' g := by
  have hf : ∀ {t e}, s.fw.lookup t = some e → s'.fw.lookup t = some e := fun h => lookup_prefix hl.fw h
  have hi : ∀ {l l' : List String} {q}, l <+: l' → q ∈ l → l'.idxOf q = l.idxOf q := fun h hq => idxOf_prefix h hq
  cases h with
  | act h1 h2 h3 h4 h5 h6 => exact .act h1 h2 h3 h4 (hf h5) (hf h6)
  | biasOut h1 h2 h3 => exact .biasOut h1 h2 (hn h3)
  | biasZero h1 h2 h3 h4 h5 h6 h7 => exact .biasZero h1 h2 h3 h4 h5 (hf h6) (hf h7)
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    refine .biasDrawn h1 h2 h3 h4 h5 h6 (hl.params.subset h7) (hl.vecs.subset h8) (hf h9) ?_
    rw [hi hl.params h7, hi hl.vecs h8]
    exact hf h10
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    refine .input h1 h2 h3 h4 h5 h6 h7 (hl.params.subset h8) (hl.vecs.subset h9) ?_
    rw [hi hl.params h8, hi hl.vecs h9]
    exact hf h10
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    refine .square h1 h2 h3 h4 h5 h6 h7 (hf h8) (hf h9) (hl.mats.subset h10) (hl.params.subset h11) ?_
    rw [hi hl.mats h10, hi hl.params h11]
    exact getElem?_prefix hl.instrs h12
  | readout h => exact .readout (h.mono hl hn)

/-! ### Scope of a row map -/

/-- `e` reads only G-vars below `gb`, initial vectors below `vb`, and the seed if `sd`. -/
def Expr.Below (gb vb : ℕ) (sd : Bool) : Expr → Prop
  | .g j => j < gb
  | .v i => i < vb
  | .c _ => True
  | .act _ e => e.Below gb vb sd
  | .vjp _ d x => d.Below gb vb sd ∧ x.Below gb vb sd
  | .add a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .mul a b => a.Below gb vb sd ∧ b.Below gb vb sd
  | .seed => sd = true

theorem Expr.Below.mono {gb gb' vb vb' : ℕ} {sd sd' : Bool} (hg : gb ≤ gb') (hv : vb ≤ vb')
    (hs : sd = true → sd' = true) {e : Expr} (h : e.Below gb vb sd) : e.Below gb' vb' sd' := by
  induction e with
  | g j => exact lt_of_lt_of_le h hg
  | v i => exact lt_of_lt_of_le h hv
  | c _ => trivial
  | act _ e ih => exact ih h
  | vjp _ d x ihd ihx => exact ⟨ihd h.1, ihx h.2⟩
  | add a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | mul a b iha ihb => exact ⟨iha h.1, ihb h.2⟩
  | seed => exact hs h

/-! ### The forward loop's invariant -/

/-- After `n` ops of the forward pass. -/
structure InvF (c : Cert) (n : ℕ) (s : State) : Prop where
  names : ∀ u e, (u, e) ∈ s.fw → ∃ j < n, (c.ops[j]?).map (·.out) = some u
  done : ∀ j g, j < n → c.ops[j]? = some g → Done c j s g
  instrs : ∀ k < s.prog.instrs.length, ∃ m sc e, s.prog.instrs[k]? = some (Instr.mk m false sc e) ∧
    e.Below k s.prog.vecs.length false ∧ m < s.prog.mats.length
  below : ∀ u e, (u, e) ∈ s.fw → e.Below s.prog.instrs.length s.prog.vecs.length false
  readout : ∀ r t, s.readout = some (r, t) → ∃ g, c.ops[r]? = some g ∧ r < n ∧ RdDone c r s g
  bw : s.bw = []

theorem InvF.zero (c : Cert) : InvF c 0 {} where
  names u e h := by simp [show ({} : State).fw = [] from rfl] at h
  done j g h := absurd h (Nat.not_lt_zero _)
  instrs k h := by simp [show ({} : State).prog.instrs = [] from rfl] at h
  below u e h := by simp [show ({} : State).fw = [] from rfl] at h
  readout r t h := by simp [show ({} : State).readout = none from rfl] at h
  bw := rfl

theorem out_inj {c : Cert} (hnd : (c.ops.map (·.out)).Nodup) {j k : ℕ} {u : String}
    (hj : (c.ops[j]?).map (·.out) = some u) (hk : (c.ops[k]?).map (·.out) = some u) : j = k := by
  rw [← List.getElem?_map] at hj hk
  have hlen : j < (c.ops.map (·.out)).length := (List.getElem?_eq_some_iff.1 hj).1
  exact (List.Nodup.getElem?_inj hlen hnd).1 (hj.trans hk.symm)

theorem InvF.lookup_none {c : Cert} {n : ℕ} {s : State} {g : GOp} (hnd : (c.ops.map (·.out)).Nodup)
    (hi : InvF c n s) (hg : c.ops[n]? = some g) : s.fw.lookup g.out = none := by
  rw [lookup_none_iff]
  intro e he
  obtain ⟨j, hj, hjo⟩ := hi.names _ _ he
  have := out_inj hnd hjo (k := n) (by simp [hg])
  omega

theorem InvF.step_gen {c : Cert} {n : ℕ} {s s' : State} {g : GOp} (hnd : (c.ops.map (·.out)).Nodup)
    (hi : InvF c n s) (hg : c.ops[n]? = some g) (hle : Le s s') (A : List (String × Expr))
    (hfw : s'.fw = s.fw ++ A)
    (hA : ∀ u e, (u, e) ∈ A → u = g.out ∧ e.Below s'.prog.instrs.length s'.prog.vecs.length false)
    (hbw : s'.bw = []) (hd : Done c n s' g)
    (hins : ∀ k < s'.prog.instrs.length, ∃ m sc e, s'.prog.instrs[k]? = some (Instr.mk m false sc e) ∧
      e.Below k s'.prog.vecs.length false ∧ m < s'.prog.mats.length)
    (hrd : s'.readout = s.readout ∨ (s.readout = none ∧ ∃ t, s'.readout = some (n, t) ∧ RdDone c n s' g)) :
    InvF c (n + 1) s' where
  names u e h := by
    rw [hfw, List.mem_append] at h
    rcases h with h | h
    · obtain ⟨j, hj, hjo⟩ := hi.names u e h
      exact ⟨j, by omega, hjo⟩
    · exact ⟨n, by omega, by simp [hg, (hA u e h).1]⟩
  done j g' hj hg' := by
    by_cases hjn : j = n
    · subst hjn
      rw [hg] at hg'
      obtain rfl := Option.some.inj hg'
      exact hd
    · refine (hi.done j g' (by omega) hg').mono hle fun hn => ?_
      rw [hfw, lookup_none_iff]
      intro e he
      rw [List.mem_append] at he
      rcases he with he | he
      · exact lookup_none_iff.1 hn e he
      · have := out_inj hnd (j := j) (k := n) (u := g'.out) (by simp [hg']) (by simp [hg, (hA _ _ he).1])
        omega
  instrs := hins
  below u e h := by
    rw [hfw, List.mem_append] at h
    rcases h with h | h
    · exact (hi.below u e h).mono hle.instrs.length_le hle.vecs.length_le (fun h => h)
    · exact (hA u e h).2
  readout r t h := by
    rcases hrd with hsame | ⟨-, t', hs', hrdn⟩
    · rw [hsame] at h
      obtain ⟨g', hg', hr, hrd⟩ := hi.readout r t h
      refine ⟨g', hg', by omega, hrd.mono hle fun hn => ?_⟩
      rw [hfw, lookup_none_iff]
      intro e he
      rw [List.mem_append] at he
      rcases he with he | he
      · exact lookup_none_iff.1 hn e he
      · have := out_inj hnd (j := r) (k := n) (u := g'.out) (by simp [hg']) (by simp [hg, (hA _ _ he).1])
        omega
    · rw [hs'] at h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      exact ⟨g, hg, by omega, hrdn⟩
  bw := hbw

theorem le_withFw (s : State) (t : String) (e : Expr) : Le s (s.withFw t e) :=
  ⟨List.prefix_append _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    fun _ h => ⟨h, rfl, rfl⟩⟩

theorem le_withVec (s : State) (p : String) : Le s (s.withVec p) :=
  ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_append _ _, List.prefix_refl _, List.prefix_refl _,
    fun _ h => ⟨h, rfl, rfl⟩⟩

theorem le_withSquare (s : State) (p : String) (e : Expr) : Le s (s.withSquare p e) :=
  ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, prefix_ext _ _, List.prefix_append _ _,
    fun _ h => ⟨h, rfl, rfl⟩⟩

theorem InvF.step {c : Cert} {n : ℕ} {s s' : State} {g : GOp} (hnd : (c.ops.map (·.out)).Nodup)
    (hi : InvF c n s) (hg : c.ops[n]? = some g) (ho : FwdOut c n g s s') : InvF c (n + 1) s' := by
  have hnone := hi.lookup_none hnd hg
  have hmade : ∀ {t e}, s.fw.lookup t = some e → Made c n t := fun h => by
    obtain ⟨j, hj, hjo⟩ := hi.names _ _ (lookup_mem h)
    exact ⟨j, hj, hjo⟩
  have hbelow : ∀ {t e}, s.fw.lookup t = some e →
      e.Below s.prog.instrs.length s.prog.vecs.length false := fun h => hi.below _ _ (lookup_mem h)
  cases ho with
  | act h1 h2 h3 h4 =>
    rename_i t k e
    refine hi.step_gen hnd hg (le_withFw s _ _) [(g.out, .act k e)] rfl ?_ hi.bw ?_ hi.instrs (Or.inl rfl)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, by simpa [Expr.Below, State.withFw] using hbelow h4⟩
    · exact .act h1 h2 h3 (hmade h4) (lookup_prefix (List.prefix_append _ _) h4) (lookup_append_new hnone)
  | biasOut h1 h2 h3 h4 =>
    refine hi.step_gen hnd hg (Le.refl s) [] (List.append_nil _).symm (by simp) hi.bw ?_ hi.instrs (Or.inl rfl)
    exact .biasOut h2 h3 hnone
  | biasZero h1 h2 h3 h4 h5 h6 =>
    rename_i p t e
    refine hi.step_gen hnd hg (le_withFw s _ _) [(g.out, e)] rfl ?_ hi.bw ?_ hi.instrs (Or.inl rfl)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, hbelow h6⟩
    · exact .biasZero h1 h2 h3 h5 (hmade h6) (lookup_prefix (List.prefix_append _ _) h6) (lookup_append_new hnone)
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 =>
    rename_i p t e
    have hv : (s.prog.vecs ++ [p]).idxOf p = s.prog.vecs.length := by
      rw [List.idxOf_append_of_notMem h7]
      simp
    refine hi.step_gen hnd hg ((le_withVec s p).trans (le_withFw _ _ _)) [(g.out, _)] rfl ?_ hi.bw ?_ ?_ (Or.inl rfl)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      refine ⟨rfl, ?_, trivial, ?_⟩
      · exact (hbelow h8).mono (le_refl _) (by simp [State.withFw, State.withVec]) (fun h => h)
      · simp [Expr.Below, State.withFw, State.withVec]
    · refine .biasDrawn h1 h2 h3 h5 h6 (hmade h8) (mem_ext _ _) (by simp [State.withFw, State.withVec])
        (lookup_prefix (List.prefix_append _ _) h8) ?_
      have := lookup_append_new (e := Expr.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)))
        hnone
      simpa [State.withFw, State.withVec, hv] using this
    · intro k hk
      obtain ⟨m, sc, e', h, hb, hm⟩ := hi.instrs k hk
      exact ⟨m, sc, e', h, hb.mono (le_refl _) (by simp [State.withFw, State.withVec]) (fun h => h), hm⟩
  | input h1 h2 h3 h4 h5 h6 h7 h8 =>
    rename_i p t
    have hv : (s.prog.vecs ++ [p]).idxOf p = s.prog.vecs.length := by
      rw [List.idxOf_append_of_notMem h8]
      simp
    have hprod : produced c t = false := by
      rw [h2] at h6
      cases hE : g.encs with
      | nil => simp [Lookup.selects, hE] at h6
      | cons e es =>
        simp only [Lookup.selects, hE, Bool.and_eq_true, Bool.not_eq_true'] at h6
        exact h6.1
    refine hi.step_gen hnd hg ((le_withVec s p).trans (le_withFw _ _ _)) [(g.out, _)] rfl ?_ hi.bw ?_ ?_ (Or.inl rfl)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      refine ⟨rfl, trivial, ?_⟩
      simp [Expr.Below, State.withFw, State.withVec]
    · refine .input h1 h2 h3 h4 h5 hprod h7 (mem_ext _ _) (by simp [State.withFw, State.withVec]) ?_
      have := lookup_append_new (e := Expr.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)) hnone
      simpa [State.withFw, State.withVec, hv] using this
    · intro k hk
      obtain ⟨m, sc, e', h, hb, hm⟩ := hi.instrs k hk
      exact ⟨m, sc, e', h, hb.mono (le_refl _) (by simp [State.withFw, State.withVec]) (fun h => h), hm⟩
  | square h1 h2 h3 h4 h5 h6 h7 =>
    rename_i p t e
    refine hi.step_gen hnd hg ((le_withSquare s p e).trans (le_withFw _ _ _)) [(g.out, .g s.prog.instrs.length)] rfl
      ?_ hi.bw ?_ ?_ (Or.inl rfl)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, by simp [Expr.Below, State.withFw, State.withSquare]⟩
    · refine .square h1 h2 h3 h4 h5 h6 (hmade h7) (lookup_prefix (List.prefix_append _ _) h7)
        (lookup_append_new hnone) (mem_ext _ _) (mem_ext _ _) ?_
      simp [State.withFw, State.withSquare]
    · intro k hk
      simp only [State.withFw, State.withSquare, List.length_append, List.length_singleton] at hk
      by_cases hkl : k < s.prog.instrs.length
      · obtain ⟨m, sc, e', h, hb, hm⟩ := hi.instrs k hkl
        refine ⟨m, sc, e', ?_, by simpa [State.withFw, State.withSquare] using hb, ?_⟩
        · simpa [State.withFw, State.withSquare, List.getElem?_append_left hkl] using h
        · simp only [State.withFw, State.withSquare]
          exact lt_of_lt_of_le hm (prefix_ext _ _).length_le
      · have hk' : k = s.prog.instrs.length := by omega
        subst hk'
        refine ⟨(ext s.prog.mats p).idxOf p, (ext s.prog.params p).idxOf p, e, by simp [State.withFw, State.withSquare], by simpa [State.withFw, State.withSquare] using hbelow h7, ?_⟩
        exact idxOf_ext_lt _ _
  | readout h1 h2 h3 h4 h5 h6 h7 h8 =>
    rename_i p t e
    have hrd : RdDone c n (s.withReadout p n t e) g :=
      ⟨p, t, e, h1, h2, h3, h4, h5, h6, hmade h8, h8, hnone, rfl, rfl, mem_ext _ _, rfl⟩
    refine hi.step_gen hnd hg ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _,
      List.prefix_refl _, fun x hx => by simp [h7] at hx⟩ [] (List.append_nil _).symm (by simp) hi.bw
      (.readout hrd) hi.instrs (Or.inr ⟨h7, t, rfl, hrd⟩)

theorem forwardPass_wp (c : Cert) (hnd : (c.ops.map (·.out)).Nodup) :
    Wp (forwardPass c) (fun _ s' => InvF c c.ops.length s') {} := by
  unfold forwardPass
  rw [wp_bind]
  refine Wp.mono (wp_forIn c.ops.zipIdx _ (fun done s' => InvF c done.length s') {} (InvF.zero c) ?_) ?_
  swap
  · intro _ s' h
    rw [wp_pure]
    simpa using h
  intro done x rest s' hl hi
  have hx : c.ops.zipIdx[done.length]? = some x := by
    rw [← hl]
    simp
  rw [List.getElem?_zipIdx] at hx
  obtain ⟨g, hg, hgx⟩ : ∃ g, c.ops[done.length]? = some g ∧ (g, 0 + done.length) = x := by
    cases hc : c.ops[done.length]? with
    | none => simp [hc] at hx
    | some g =>
      simp only [hc, Option.map_some] at hx
      exact ⟨g, rfl, Option.some.inj hx⟩
  subst hgx
  simp only [zero_add, wp_bind, wp_pure]
  refine (forward_wp c done.length g s').mono fun _ s'' ho => ⟨trivial, ?_⟩
  simpa using hi.step hnd hg ho

/-! ### Gradient rows, read through any evaluator -/

theorem Kernel.vjp_zero (k : Kernel) (x : ℝ) : k.vjp 0 x = 0 := by
  cases k <;> simp [Kernel.vjp, Ops.reluVjp, Ops.tanhVjp, Ops.siluVjp]

theorem lookup_append_ne {α : Type} {l : List (String × α)} {t u : String} (e : α) (hu : u ≠ t) :
    (l ++ [(t, e)]).lookup u = l.lookup u := by
  induction l with
  | nil =>
    have : (u == t) = false := by simpa using hu
    simp [List.lookup, this]
  | cons a l ih =>
    obtain ⟨b, v⟩ := a
    by_cases hb : u = b
    · subst hb
      simp [List.lookup]
    · have h1 : (u == b) = false := by simpa using hb
      simp only [List.cons_append, List.lookup, h1]
      exact ih

theorem lookup_map_same {l : List (String × Expr)} {t : String} {d : Expr} (y : Expr) (h : l.lookup t = some d) :
    (l.map fun (u, x) => (u, if u == t then y else x)).lookup t = some y := by
  induction l with
  | nil => simp [List.lookup] at h
  | cons a l ih =>
    obtain ⟨u, v⟩ := a
    by_cases hu : t = u
    · subst hu
      simp [List.lookup]
    · have : (t == u) = false := by simpa using hu
      have hu' : (u == t) = false := by simpa [eq_comm] using hu
      simp only [List.lookup, this] at h
      simp only [List.map_cons, List.lookup, this, hu']
      exact ih h

theorem lookup_map_ne {l : List (String × Expr)} {t u : String} (y : Expr) (hu : u ≠ t) :
    (l.map fun (a, x) => (a, if a == t then y else x)).lookup u = l.lookup u := by
  induction l with
  | nil => simp [List.lookup]
  | cons a l ih =>
    obtain ⟨b, v⟩ := a
    by_cases hb : u = b
    · subst hb
      have : (u == t) = false := by simpa using hu
      simp [List.lookup, this]
    · have h1 : (u == b) = false := by simpa using hb
      simp only [List.map_cons, List.lookup, h1]
      exact ih

theorem addBw_lookup_same_some {s : State} {t : String} {d : Expr} (e : Expr) (h : s.bw.lookup t = some d) :
    (s.addBw t e).bw.lookup t = some (.add d e) := by
  unfold State.addBw
  rw [h]
  exact lookup_map_same _ h

theorem addBw_lookup_same_none {s : State} {t : String} (e : Expr) (h : s.bw.lookup t = none) :
    (s.addBw t e).bw.lookup t = some e := by
  unfold State.addBw
  rw [h]
  exact lookup_append_new h

theorem addBw_lookup_ne {s : State} {t u : String} (e : Expr) (hu : u ≠ t) :
    (s.addBw t e).bw.lookup u = s.bw.lookup u := by
  unfold State.addBw
  cases h : s.bw.lookup t with
  | none => exact lookup_append_ne _ hu
  | some d => exact lookup_map_ne _ hu

end TensorEngine.Core.Netsor