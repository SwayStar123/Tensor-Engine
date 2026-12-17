/- What `compile` (`Core/Netsor.lean`) produces: a weakest-precondition calculus for its state monad, and the
   invariants its forward and backward loops keep, from which `compile_sound` is read off. -/
import TensorEngine.Proofs.Core.NetsorNorm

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

theorem wp_vec (p out : String) (Q : Nat → State → Prop) (s : State) : Wp (vec p out) Q s ↔
    Q s.prog.vecs.length { s with prog.vecs := s.prog.vecs ++ [p], prog.vecOut := s.prog.vecOut ++ [(p, out)] } := by
  unfold vec
  rw [wp_bind, wp_get]
  simp [wp_map, wp_set]

theorem wp_instr (m : Nat) (tr : Bool) (sc : Nat) (e : Expr) (Q : Expr → State → Prop) (s : State) :
    Wp (instr m tr sc e) Q s ↔
      Q (.g s.prog.instrs.length) { s with prog.instrs := s.prog.instrs ++ [Instr.mk m tr sc e false] } := by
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

/-- `s` after `const p` and `vec p out`. -/
def State.withVec (s : State) (p out : String) : State :=
  { s with prog.params := ext s.prog.params p, prog.vecs := s.prog.vecs ++ [p],
           prog.vecOut := s.prog.vecOut ++ [(p, out)] }

/-- `s` after `mat p`, `const p` and the appended forward instruction on input `e`. -/
def State.withSquare (s : State) (p : String) (e : Expr) : State :=
  { s with prog.mats := ext s.prog.mats p, prog.params := ext s.prog.params p,
           prog.instrs := s.prog.instrs ++ [Instr.mk ((ext s.prog.mats p).idxOf p) false
             ((ext s.prog.params p).idxOf p) e false] }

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
      (readoutBias c s t = true ∧ Protocol.str g.fields "law" "-" = "zero" ∧ s' = s) ∨
      (readoutBias c s t = false ∧ Protocol.str g.fields "law" "-" = "zero" ∧ ∃ e, s.fw.lookup t = some e ∧
        s' = s.withFw g.out e) ∨
      (readoutBias c s t = false ∧ Protocol.str g.fields "law" "-" = "gaussian" ∧ gauge c g p = .ok 0 ∧
        ∃ e, s.fw.lookup t = some e ∧
        s' = (s.withVec p g.out).withFw g.out (.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v
            s.prog.vecs.length))))) s := by
  unfold forwardBias
  simp only [wp_bind, wp_ite, wp_get, wp_pure, wp_fwOf, wp_setFw, wp_liftM, wp_const, wp_vec, wp_throw_iff]
  refine ⟨fun h => ⟨fun _ => trivial, fun hz => Or.inl ⟨h, by simpa using hz, trivial⟩⟩, fun h => ?_⟩
  have hr : readoutBias c s t = false := by simpa [readoutBias] using h
  refine ⟨fun hz e he => Or.inr (Or.inl ⟨hr, by simpa using hz, e, he, rfl⟩), fun hz => ⟨fun _ => trivial, fun hg a ha
      => ?_⟩⟩
  refine ⟨fun _ => trivial, fun hne e he => Or.inr (Or.inr ⟨hr, by simpa using hg, ?_, e, he, rfl⟩)⟩
  simp only [bne_iff_ne, ne_eq, Bool.or_eq_true, not_or, not_not] at hne
  rw [ha, hne.2]

theorem forwardInput_wp (c : Cert) (g : GOp) (p : String) (s : State) :
    Wp (forwardInput c g p) (fun _ s' => Lookup.selects (produced c) g.ins g.encs = true ∧ gauge c g p = .ok 0 ∧
      s' = (s.withVec p g.out).withFw g.out (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length))) s := by
  unfold forwardInput
  simp only [wp_bind, wp_ite, wp_setFw, wp_liftM, wp_const, wp_vec, wp_throw_iff]
  refine ⟨fun _ => trivial, fun hs a ha => ⟨fun _ => trivial, fun hne => ⟨by simpa using hs, ?_, rfl⟩⟩⟩
  simp only [bne_iff_ne, ne_eq, not_not] at hne
  rw [ha, hne]

theorem forwardSquare_wp (c : Cert) (g : GOp) (p t : String) (s : State) :
    Wp (forwardSquare c g p t) (fun _ s' => gauge c g p = .ok (-1/2) ∧ ∃ e, s.fw.lookup t = some e ∧
      s' = (s.withSquare p e).withFw g.out (.g s.prog.instrs.length)) s := by
  unfold forwardSquare
  simp only [wp_bind, wp_ite, wp_setFw, wp_liftM, wp_const, wp_mat, wp_fwOf, wp_instr, wp_throw_iff]
  refine ⟨fun _ => trivial, fun _ a ha => ⟨fun _ => trivial, fun hne e he => ⟨?_, e, he, rfl⟩⟩⟩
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

/-- `s` after a norm op's moment instructions `ms`, its record and its forward row `e`. -/
def State.withNorm (s : State) (out : String) (pe e : Expr) (ms : List Expr) : State :=
  { s with prog.instrs := s.prog.instrs ++ ms.map Instr.moment,
           norms := s.norms ++ [(out, s.prog.instrs.length, pe)], fw := s.fw ++ [(out, e)] }

/-- What `normGain` did: the gain row `pe` and the state after its constant and vector. -/
inductive GainOut (c : Cert) (g : GOp) (s : State) : Expr → State → Prop
  | none : g.param = none → GainOut c g s (.lit 0) s
  | zero {p} : g.param = some p → Protocol.str g.fields "law" "-" = "zero" → GainOut c g s (.lit 0) s
  | undrawn {p} : g.param = some p → Protocol.str g.fields "law" "-" = "const" → gauge c g p = .ok 0 →
      GainOut c g s (.c ((ext s.prog.params p).idxOf p)) { s with prog.params := ext s.prog.params p }
  | gaussian {p} : g.param = some p → Protocol.str g.fields "law" "-" = "gaussian" → gauge c g p = .ok 0 →
      GainOut c g s (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)) (s.withVec p g.out)

theorem normGain_wp (c : Cert) (g : GOp) (s : State) : Wp (normGain c g) (fun pe s1 => GainOut c g s pe s1) s := by
  unfold normGain
  cases hp : g.param with
  | none => simpa using GainOut.none hp
  | some p =>
    simp only [wp_bind, wp_ite, wp_pure, wp_liftM, wp_const, wp_vec, wp_throw_iff]
    refine ⟨fun h => GainOut.zero hp (by simpa using h), fun hz => ⟨fun _ => trivial, fun hl a ha => ?_⟩⟩
    refine ⟨fun _ => trivial, fun hne => ?_⟩
    have hg : gauge c g p = .ok 0 := by
      simp only [bne_iff_ne, ne_eq, not_not] at hne
      rw [ha, hne]
    refine ⟨fun hu => GainOut.undrawn hp (by simpa using hu) hg, fun hu => ?_⟩
    have hga : Protocol.str g.fields "law" "-" = "gaussian" := by
      simp only [Bool.and_eq_true, bne_iff_ne, ne_eq, beq_iff_eq, not_and, not_not] at hl hu
      exact hl hu
    exact GainOut.gaussian hp hga hg

theorem GainOut.fw {c : Cert} {g : GOp} {s s1 : State} {pe : Expr} (h : GainOut c g s pe s1) :
    s1.fw = s.fw ∧ s1.prog.instrs = s.prog.instrs ∧ s1.norms = s.norms := by
  cases h <;> simp [State.withVec]

theorem forwardNorm_wp (c : Cert) (g : GOp) (s : State) : Wp (forwardNorm c g) (fun _ s' =>
    ∃ D t xe pe s1 e ms, DTerm.parse (Protocol.str g.fields "dt" "-") = some D ∧ g.ins = [t] ∧
      s.fw.lookup t = some xe ∧ GainOut c g s pe s1 ∧ D.tr xe pe s1.prog.instrs.length = some (e, ms) ∧ ms ≠ [] ∧
      s' = s1.withNorm g.out pe e ms) s := by
  unfold forwardNorm
  cases hD : DTerm.parse (Protocol.str g.fields "dt" "-") with
  | none => simp
  | some D =>
    simp only [wp_bind, wp_ite, wp_single, wp_fwOf, wp_throw_iff]
    refine ⟨fun _ => trivial, fun _ => ⟨fun _ => trivial, fun _ t ht xe hxe => ?_⟩⟩
    refine (normGain_wp c g s).mono fun pe s1 hg => ?_
    simp only [wp_get, wp_setFw, wp_pure]
    cases hT : DTerm.tr xe pe D s1.prog.instrs.length with
    | none => simp
    | some r =>
      obtain ⟨e, ms⟩ := r
      simp only [wp_ite, wp_modify, wp_setFw, wp_throw_iff, Bool.not_eq_true']
      refine ⟨fun h => wp_throw_bind _ _ _ _, fun h => ?_⟩
      simp only [wp_bind, wp_modify, wp_setFw]
      refine ⟨D, t, xe, pe, s1, e, ms, rfl, ht, ?_, hg, hT, by simpa using h, rfl⟩
      exact hxe

/-- What one forward step did, op `g` at index `j`. -/
inductive FwdOut (c : Cert) (j : ℕ) (g : GOp) (s : State) : State → Prop
  | act {t k e} : g.ins = [t] → Protocol.str g.fields "kind" "" = "act" →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → s.fw.lookup t = some e →
      FwdOut c j g s (s.withFw g.out (.act k e))
  | biasOut {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = true → Protocol.str g.fields "law" "-" = "zero" → FwdOut c j g s s
  | biasZero {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = false → Protocol.str g.fields "law" "-" = "zero" → s.fw.lookup t = some e →
      FwdOut c j g s (s.withFw g.out e)
  | biasDrawn {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      readoutBias c s t = false → Protocol.str g.fields "law" "-" = "gaussian" → gauge c g p = .ok 0 →
      s.fw.lookup t = some e →
      FwdOut c j g s ((s.withVec p g.out).withFw g.out
        (.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length))))
  | input {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 0 → size c g "pout" = .ok 1 → Lookup.selects (produced c) g.ins g.encs = true →
      gauge c g p = .ok 0 →
      FwdOut c j g s ((s.withVec p g.out).withFw g.out (.mul (.c ((ext s.prog.params p).idxOf p)) (.v
          s.prog.vecs.length)))
  | square {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 1 → gauge c g p = .ok (-1/2) → s.fw.lookup t = some e →
      FwdOut c j g s ((s.withSquare p e).withFw g.out (.g s.prog.instrs.length))
  | readout {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 0 → gauge c g p = .ok (-1) → s.readout = none →
      s.fw.lookup t = some e →
      FwdOut c j g s (s.withReadout p j t e)
  | norm {D t xe pe s1 e ms} : Protocol.str g.fields "kind" "" = "norm" →
      DTerm.parse (Protocol.str g.fields "dt" "-") = some D → g.ins = [t] → s.fw.lookup t = some xe →
      GainOut c g s pe s1 → D.tr xe pe s1.prog.instrs.length = some (e, ms) → ms ≠ [] →
      FwdOut c j g s (s1.withNorm g.out pe e ms)

theorem forward_out (c : Cert) (j : ℕ) (g : GOp) (s : State) :
    Wp (forward c j g) (fun _ s' => FwdOut c j g s s') s := by
  unfold forward
  simp only [wp_bind, wp_ite, wp_param, wp_single, wp_liftM, wp_throw_iff]
  refine ⟨fun _ => trivial, fun _ => ⟨fun _ => trivial, fun _ => ⟨fun hk => ?_, fun hk => ⟨fun hlb q hq => ?_,
    fun hlb => ⟨fun hn => ?_, fun _ => trivial⟩⟩⟩⟩⟩
  · exact (forwardAct_wp g s).mono fun _ _ ⟨t, k, e, ht, hk', he, hs⟩ =>
      hs ▸ FwdOut.act ht (by simpa using hk) hk' he
  refine ⟨fun _ => trivial, fun _ a ha a₂ ha₂ => ⟨fun _ => trivial, fun _ t ht => ⟨fun hb => ?_, fun hb => ?_⟩⟩⟩
  · have hb' : Protocol.str g.fields "kind" "" = "bias" := by simpa using hb
    refine (forwardBias_wp c g q t a₂ s).mono fun _ s' h => ?_
    rcases h with ⟨h1, h2, rfl⟩ | ⟨h1, h2, e, he, rfl⟩ | ⟨h1, h2, h3, e, he, rfl⟩
    · exact FwdOut.biasOut hq ht hb' h1 h2
    · exact FwdOut.biasZero hq ht hb' h1 h2 he
    · exact FwdOut.biasDrawn hq ht hb' h1 h2 h3 he
  · have hl : Protocol.str g.fields "kind" "" = "linear" := by
      simp only [Bool.or_eq_true, beq_iff_eq] at hlb
      simp only [beq_iff_eq] at hb
      rcases hlb with h | h
      · exact h
      · exact absurd h hb
    refine ⟨fun h01 => ?_, fun _ => ⟨fun h11 => ?_, fun _ => ⟨fun h10 => ?_, fun _ => trivial⟩⟩⟩
    · simp only [Bool.and_eq_true, beq_iff_eq] at h01
      obtain ⟨rfl, rfl⟩ := h01
      exact (forwardInput_wp c g q s).mono fun _ s' ⟨h1, h2, h3⟩ => h3 ▸ FwdOut.input hq ht hl ha ha₂ h1 h2
    · simp only [Bool.and_eq_true, beq_iff_eq] at h11
      obtain ⟨rfl, rfl⟩ := h11
      exact (forwardSquare_wp c g q t s).mono fun _ s' ⟨h1, e, he, h2⟩ => h2 ▸ FwdOut.square hq ht hl ha ha₂ h1 he
    · simp only [Bool.and_eq_true, beq_iff_eq] at h10
      obtain ⟨rfl, rfl⟩ := h10
      exact (forwardReadout_wp c j g q t s).mono fun _ s' ⟨h1, h2, e, he, h3⟩ =>
        h3 ▸ FwdOut.readout hq ht hl ha ha₂ h1 h2 he
  · exact (forwardNorm_wp c g s).mono fun _ _ ⟨D, t, xe, pe, s1, e, ms, h1, h2, h3, h4, h5, h6, h7⟩ =>
      h7 ▸ FwdOut.norm (by simpa using hn) h1 h2 h3 h4 h5 h6

/-! ### The backward pass's outcomes -/

/-- `s` after `mat p`, `const p` and the appended backward instruction on input `d`. -/
def State.withTranspose (s : State) (p : String) (d : Expr) : State :=
  { s with prog.mats := ext s.prog.mats p, prog.params := ext s.prog.params p,
           prog.instrs := s.prog.instrs ++ [Instr.mk ((ext s.prog.mats p).idxOf p) true
             ((ext s.prog.params p).idxOf p) d false] }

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

/-- `s` after the moment instructions `ms`. -/
def State.withMoments (s : State) (ms : List Expr) : State :=
  { s with prog.instrs := s.prog.instrs ++ ms.map Instr.moment }

theorem backwardNorm_wp (g : GOp) (d : Expr) (s : State) : Wp (backwardNorm g d) (fun _ s' =>
    ∃ D t xe o i0 pe e nb, DTerm.parse (Protocol.str g.fields "dt" "-") = some D ∧ g.ins = [t] ∧
      s.fw.lookup t = some xe ∧ s.norms.find? (·.1 == g.out) = some (o, i0, pe) ∧
      D.bw xe pe i0 d s.prog.instrs.length = some (e, nb) ∧ s' = (s.withMoments nb).addBw t e) s := by
  unfold backwardNorm
  cases hD : DTerm.parse (Protocol.str g.fields "dt" "-") with
  | none => simp
  | some D =>
    simp only [wp_bind, wp_get, wp_single, wp_fwOf, wp_throw_iff]
    refine fun t ht xe hxe => ?_
    cases hN : s.norms.find? (·.1 == g.out) with
    | none => simp
    | some r =>
      obtain ⟨o, i0, pe⟩ := r
      simp only [wp_bind, wp_get, wp_pure]
      cases hB : D.bw xe pe i0 d s.prog.instrs.length with
      | none => simp
      | some r =>
        obtain ⟨e, nb⟩ := r
        simp only [wp_bind, wp_modify, wp_addBw, wp_pure]
        exact ⟨D, t, xe, o, i0, pe, e, nb, rfl, ht, hxe, rfl, hB, rfl⟩

/-- What one backward step did, op `g`. -/
inductive BwdOut (c : Cert) (g : GOp) (s : State) : State → Prop
  | none : s.bw.lookup g.out = none → BwdOut c g s s
  | act {d t k e} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" = "act" → g.ins = [t] →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → s.fw.lookup t = some e →
      BwdOut c g s (s.addBw t (.vjp k d e))
  | bias {d t} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" = "bias" → g.ins = [t] →
      BwdOut c g s (s.addBw t d)
  | skip {d p a} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" ≠ "act" →
      Protocol.str g.fields "kind" "" ≠ "bias" → Protocol.str g.fields "kind" "" ≠ "norm" → g.param = some p → size c g "pin" = .ok a → ¬(a == 1) = true →
      BwdOut c g s s
  | transpose {d p t} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" ≠ "act" →
      Protocol.str g.fields "kind" "" ≠ "bias" → Protocol.str g.fields "kind" "" ≠ "norm" → g.param = some p → size c g "pin" = .ok 1 → g.ins = [t] →
      BwdOut c g s ((s.withTranspose p d).addBw t (.g s.prog.instrs.length))
  | norm {d D t xe o i0 pe e nb} : s.bw.lookup g.out = some d → Protocol.str g.fields "kind" "" = "norm" →
      DTerm.parse (Protocol.str g.fields "dt" "-") = some D → g.ins = [t] → s.fw.lookup t = some xe →
      s.norms.find? (·.1 == g.out) = some (o, i0, pe) → D.bw xe pe i0 d s.prog.instrs.length = some (e, nb) →
      BwdOut c g s ((s.withMoments nb).addBw t e)

theorem backward_wp (c : Cert) (g : GOp) (s : State) : Wp (backward c g) (fun _ s' => BwdOut c g s s') s := by
  unfold backward
  simp only [wp_bind, wp_get]
  cases hd : s.bw.lookup g.out with
  | none => simpa using BwdOut.none hd
  | some d =>
    simp only [wp_ite, wp_bind, wp_single, wp_addBw]
    refine ⟨fun hk => ?_, fun hk => ⟨fun hb t ht => ?_, fun hb => ⟨fun hn => ?_, fun hn => ?_⟩⟩⟩
    · exact (backwardAct_wp g d s).mono fun _ s' ⟨t, k, e, ht, hk', he, hs⟩ =>
        hs ▸ BwdOut.act hd (by simpa using hk) ht hk' he
    · exact BwdOut.bias hd (by simpa using hb) ht
    · exact (backwardNorm_wp g d s).mono fun _ _ ⟨D, t, xe, o, i0, pe, e, nb, h1, h2, h3, h4, h5, h6⟩ =>
        h6 ▸ BwdOut.norm hd (by simpa using hn) h1 h2 h3 h4 h5
    · exact (backwardLinear_wp c g d s).mono fun _ s' ⟨p, hp, h⟩ => by
        rcases h with ⟨⟨a, ha, h1⟩, rfl⟩ | ⟨h1, t, ht, rfl⟩
        · exact BwdOut.skip hd (by simpa using hk) (by simpa using hb) (by simpa using hn) hp ha h1
        · exact BwdOut.transpose hd (by simpa using hk) (by simpa using hb) (by simpa using hn) hp h1 ht

/-! ### Lists the compiler only appends to -/

theorem lookup_mem {α : Type} {l : List (String × α)} {t : String} {e : α}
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

theorem lookup_append_new {α : Type} {l : List (String × α)} {t : String} {e : α} (h : l.lookup t = none) :
    (l ++ [(t, e)]).lookup t = some e := by
  simp [List.lookup_append, h]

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
  vecOut : s.prog.vecOut <+: s'.prog.vecOut
  mats : s.prog.mats <+: s'.prog.mats
  instrs : s.prog.instrs <+: s'.prog.instrs
  norms : s.norms <+: s'.norms
  readout : ∀ x, s.readout = some x → s'.readout = some x ∧ s'.prog.readout = s.prog.readout ∧
    s'.prog.scale = s.prog.scale

theorem Le.refl (s : State) : Le s s :=
  ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem Le.trans {s s' s'' : State} (h : Le s s') (h' : Le s' s'') : Le s s'' :=
  ⟨h.fw.trans h'.fw, h.params.trans h'.params, h.vecs.trans h'.vecs, h.vecOut.trans h'.vecOut, h.mats.trans h'.mats,
    h.instrs.trans h'.instrs, h.norms.trans h'.norms,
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
  refine ⟨p, t, e, h1, h2, h3, h4, h5, h6, h7, hl.fw.lookup_eq_some h8, hn h9, r1, r2.trans h11,
    hl.params.subset h12, ?_⟩
  rw [r3, h13, idxOf_prefix hl.params h12]

theorem find?_prefix {α : Type} {p : α → Bool} {l l' : List α} (h : l <+: l') {a : α} (ha : l.find? p = some a) :
    l'.find? p = some a := by
  obtain ⟨t, rfl⟩ := h
  rw [List.find?_append, ha]
  rfl

theorem MomAt.prefix {ins ins' : List Instr} {i : ℕ} {ms : List Expr} (h : MomAt ins i ms) (hp : ins <+: ins') :
    MomAt ins' i ms := fun k e hk => getElem?_prefix hp (h k e hk)

theorem momAt_append (l : List Instr) (ms : List Expr) : MomAt (l ++ ms.map Instr.moment) l.length ms :=
  fun k e hk => by simp [List.getElem?_append_right, hk]

/-- The gain row `pe` of norm op `g` as the final state `s` holds it. -/
inductive GainIn (c : Cert) (g : GOp) (s : State) : Expr → Prop
  | none : g.param = none → GainIn c g s (.lit 0)
  | zero {p} : g.param = some p → Protocol.str g.fields "law" "-" = "zero" → GainIn c g s (.lit 0)
  | undrawn {p} : g.param = some p → Protocol.str g.fields "law" "-" = "const" → gauge c g p = .ok 0 →
      p ∈ s.prog.params → GainIn c g s (.c (s.prog.params.idxOf p))
  | gaussian {p} : g.param = some p → Protocol.str g.fields "law" "-" = "gaussian" → gauge c g p = .ok 0 →
      p ∈ s.prog.params → p ∈ s.prog.vecs → s.prog.vecOut.lookup p = some g.out →
      GainIn c g s (.mul (.c (s.prog.params.idxOf p)) (.v (s.prog.vecs.idxOf p)))

/-- What the compiler recorded for op `g` (index `j`) in state `s`. -/
inductive Done (c : Cert) (j : ℕ) (s : State) (g : GOp) : Prop
  | act {t k e} : g.ins = [t] → Protocol.str g.fields "kind" "" = "act" →
      Kernel.ofName (Protocol.str g.fields "fn" "") = some k → Made c j t → s.fw.lookup t = some e →
      s.fw.lookup g.out = some (.act k e) → Done c j s g
  | biasOut {t} : g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" → s.fw.lookup g.out = none →
      Protocol.str g.fields "law" "-" = "zero" → readoutBias c s t = true → Done c j s g
  | biasZero {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      Protocol.str g.fields "law" "-" = "zero" → Made c j t → s.fw.lookup t = some e → s.fw.lookup g.out = some e →
      Done c j s g
  | biasDrawn {p t e} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "bias" →
      Protocol.str g.fields "law" "-" = "gaussian" → gauge c g p = .ok 0 → Made c j t → p ∈ s.prog.params →
      p ∈ s.prog.vecs → s.fw.lookup t = some e →
      s.fw.lookup g.out = some (.add e (.mul (.c (s.prog.params.idxOf p)) (.v (s.prog.vecs.idxOf p)))) →
      s.prog.vecOut.lookup p = some g.out → Done c j s g
  | input {p t} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 0 → size c g "pout" = .ok 1 → produced c t = false → gauge c g p = .ok 0 →
      p ∈ s.prog.params → p ∈ s.prog.vecs →
      s.fw.lookup g.out = some (.mul (.c (s.prog.params.idxOf p)) (.v (s.prog.vecs.idxOf p))) →
      s.prog.vecOut.lookup p = some g.out → Done c j s g
  | square {p t e k} : g.param = some p → g.ins = [t] → Protocol.str g.fields "kind" "" = "linear" →
      size c g "pin" = .ok 1 → size c g "pout" = .ok 1 → gauge c g p = .ok (-1/2) → Made c j t →
      s.fw.lookup t = some e → s.fw.lookup g.out = some (.g k) → p ∈ s.prog.mats → p ∈ s.prog.params →
      s.prog.instrs[k]? = some (Instr.mk (s.prog.mats.idxOf p) false (s.prog.params.idxOf p) e false) → Done c j s g
  | readout : RdDone c j s g → Done c j s g
  | norm {D t xe pe e i0 ms} : Protocol.str g.fields "kind" "" = "norm" →
      DTerm.parse (Protocol.str g.fields "dt" "-") = some D → g.ins = [t] → Made c j t → s.fw.lookup t = some xe →
      s.fw.lookup g.out = some e → s.norms.find? (·.1 == g.out) = some (g.out, i0, pe) →
      D.tr xe pe i0 = some (e, ms) → ms ≠ [] → MomAt s.prog.instrs i0 ms → GainIn c g s pe →
      xe.Below i0 s.prog.vecs.length false → pe.Below i0 s.prog.vecs.length false → Done c j s g

theorem GainIn.mono {c : Cert} {g : GOp} {s s' : State} {pe : Expr} (h : GainIn c g s pe) (hl : Le s s') :
    GainIn c g s' pe := by
  have hi : ∀ {l l' : List String} {q}, l <+: l' → q ∈ l → l'.idxOf q = l.idxOf q := fun h hq => idxOf_prefix h hq
  cases h with
  | none h1 => exact .none h1
  | zero h1 h2 => exact .zero h1 h2
  | undrawn h1 h2 h3 h4 =>
    rw [← hi hl.params h4]
    exact .undrawn h1 h2 h3 (hl.params.subset h4)
  | gaussian h1 h2 h3 h4 h5 h6 =>
    rw [← hi hl.params h4, ← hi hl.vecs h5]
    exact .gaussian h1 h2 h3 (hl.params.subset h4) (hl.vecs.subset h5) (hl.vecOut.lookup_eq_some h6)

theorem Done.mono {c : Cert} {j : ℕ} {s s' : State} {g : GOp} (h : Done c j s g) (hl : Le s s')
    (hn : s.fw.lookup g.out = none → s'.fw.lookup g.out = none) : Done c j s' g := by
  have hf : ∀ {t e}, s.fw.lookup t = some e → s'.fw.lookup t = some e := fun h => hl.fw.lookup_eq_some h
  have hi : ∀ {l l' : List String} {q}, l <+: l' → q ∈ l → l'.idxOf q = l.idxOf q := fun h hq => idxOf_prefix h hq
  cases h with
  | act h1 h2 h3 h4 h5 h6 => exact .act h1 h2 h3 h4 (hf h5) (hf h6)
  | biasOut h1 h2 h3 h4 h5 =>
    refine .biasOut h1 h2 (hn h3) h4 ?_
    obtain ⟨⟨r, t'⟩, hr, hrt⟩ := (Option.any_eq_true _ _).1 h5
    exact (Option.any_eq_true _ _).2 ⟨(r, t'), (hl.readout _ hr).1, hrt⟩
  | biasZero h1 h2 h3 h4 h5 h6 h7 => exact .biasZero h1 h2 h3 h4 h5 (hf h6) (hf h7)
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 =>
    refine .biasDrawn h1 h2 h3 h4 h5 h6 (hl.params.subset h7) (hl.vecs.subset h8) (hf h9) ?_ (hl.vecOut.lookup_eq_some
        h11)
    rw [hi hl.params h7, hi hl.vecs h8]
    exact hf h10
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 =>
    refine .input h1 h2 h3 h4 h5 h6 h7 (hl.params.subset h8) (hl.vecs.subset h9) ?_ (hl.vecOut.lookup_eq_some h11)
    rw [hi hl.params h8, hi hl.vecs h9]
    exact hf h10
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    refine .square h1 h2 h3 h4 h5 h6 h7 (hf h8) (hf h9) (hl.mats.subset h10) (hl.params.subset h11) ?_
    rw [hi hl.mats h10, hi hl.params h11]
    exact getElem?_prefix hl.instrs h12
  | readout h => exact .readout (h.mono hl hn)
  | norm h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 =>
    exact .norm h1 h2 h3 h4 (hf h5) (hf h6) (find?_prefix hl.norms h7) h8 h9 (h10.prefix hl.instrs) (h11.mono hl)
      (h12.mono le_rfl hl.vecs.length_le fun h => h) (h13.mono le_rfl hl.vecs.length_le fun h => h)

theorem Prog.plain_not_mom {p : Prog} (h : p.plain = true) {i : Instr} (hi : i ∈ p.instrs) : i.mom = false := by
  simp only [Prog.plain, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at h
  exact (h.1.2 i hi).1

/-- With no moment instruction in the program, no op is a norm. -/
theorem Done.nonorm {c : Cert} {j : ℕ} {s : State} {g : GOp} (hd : Done c j s g)
    (hp : ∀ i ∈ s.prog.instrs, i.mom = false) : Protocol.str g.fields "kind" "" ≠ "norm" := by
  intro hk
  cases hd with
  | act h1 h2 => exact absurd (hk.symm.trans h2) (by decide)
  | biasOut h1 h2 => exact absurd (hk.symm.trans h2) (by decide)
  | biasZero h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
  | biasDrawn h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
  | input h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
  | square h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
  | readout h =>
    obtain ⟨p, t, e, h1, h2, h3, -⟩ := h
    exact absurd (hk.symm.trans h3) (by decide)
  | norm h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 =>
    obtain ⟨m, ms', rfl⟩ := List.exists_cons_of_ne_nil h9
    have := hp _ (List.mem_of_getElem? (h10 0 m rfl))
    simp [Instr.moment] at this

/-- Op `g` is a plain forward op: no stream, mapped, split or unit op and no stopped gradient. -/
def Guarded (g : GOp) : Prop :=
  g.stream = none ∧ g.mapped = false ∧ g.split = false ∧ g.unit = false ∧ ∀ b ∈ g.sends, b = true

theorem forward_wp (c : Cert) (j : ℕ) (g : GOp) (s : State) :
    Wp (forward c j g) (fun _ s' => Guarded g ∧ FwdOut c j g s s') s := by
  by_cases h : Guarded g
  · exact (forward_out c j g s).mono fun _ _ ho => ⟨h, ho⟩
  · unfold forward
    simp only [wp_bind, wp_ite, wp_throw_iff]
    refine ⟨fun _ => trivial, fun h1 => ⟨fun _ => trivial, fun h2 => absurd ?_ h⟩⟩
    simp_all [Guarded]

/-- Instruction `k` reads earlier stages (`input` below `k`, initial vectors below `vb`, the seed if `sd`) and is a
    matrix instruction (direction `tr`, matrix below `nm`) or a moment. -/
def InstrOk (nm vb : ℕ) (sd tr : Bool) (k : ℕ) (i : Instr) : Prop :=
  i.input.Below k vb sd ∧ (i.mom = false → i.tr = tr ∧ i.mat < nm)

theorem InstrOk.mono {nm nm' vb vb' : ℕ} {sd tr : Bool} {k : ℕ} {i : Instr} (h : InstrOk nm vb sd tr k i)
    (hn : nm ≤ nm') (hv : vb ≤ vb') : InstrOk nm' vb' sd tr k i :=
  ⟨h.1.mono le_rfl hv fun h => h, fun hm => ⟨(h.2 hm).1, lt_of_lt_of_le (h.2 hm).2 hn⟩⟩

/-! ### The forward loop's invariant -/

/-- After `n` ops of the forward pass. -/
structure InvF (c : Cert) (n : ℕ) (s : State) : Prop where
  names : ∀ u e, (u, e) ∈ s.fw → ∃ j < n, (c.ops[j]?).map (·.out) = some u
  done : ∀ j g, j < n → c.ops[j]? = some g → Done c j s g
  instrs : ∀ k < s.prog.instrs.length, ∃ i, s.prog.instrs[k]? = some i ∧
    InstrOk s.prog.mats.length s.prog.vecs.length false false k i
  below : ∀ u e, (u, e) ∈ s.fw → e.Below s.prog.instrs.length s.prog.vecs.length false
  readout : ∀ r t, s.readout = some (r, t) → ∃ g, c.ops[r]? = some g ∧ r < n ∧ RdDone c r s g
  vo : ∀ q o, (q, o) ∈ s.prog.vecOut → q ∈ s.prog.vecs
  vecs : ∀ q ∈ s.prog.vecs, q ∈ (c.ops.take n).filterMap (·.param)
  bw : s.bw = []
  norms : ∀ x ∈ s.norms, ∃ j < n, (c.ops[j]?).map (·.out) = some x.1

theorem InvF.zero (c : Cert) : InvF c 0 {} where
  names u e h := by simp at h
  done j g h := absurd h (Nat.not_lt_zero _)
  instrs k h := by simp at h
  below u e h := by simp at h
  readout r t h := by simp at h
  vo q o h := by simp at h
  vecs q h := by simp at h
  bw := rfl
  norms x h := by simp at h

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
    (hbw : s'.bw = []) (hnr : s'.norms = s.norms ∨ ∃ i0 pe, s'.norms = s.norms ++ [(g.out, i0, pe)])
    (hd : Done c n s' g)
    (hins : ∀ k < s'.prog.instrs.length, ∃ i, s'.prog.instrs[k]? = some i ∧
      InstrOk s'.prog.mats.length s'.prog.vecs.length false false k i)
    (hrd : s'.readout = s.readout ∨ (s.readout = none ∧ ∃ t, s'.readout = some (n, t) ∧ RdDone c n s' g))
    (hvo : ∀ q o, (q, o) ∈ s'.prog.vecOut → q ∈ s'.prog.vecs)
    (hvs : ∀ q ∈ s'.prog.vecs, q ∈ (c.ops.take (n + 1)).filterMap (·.param)) :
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
  vo := hvo
  vecs := hvs
  bw := hbw
  norms x h := by
    rcases hnr with hn | ⟨i0, pe, hn⟩
    · obtain ⟨j, hj, hjo⟩ := hi.norms x (hn ▸ h)
      exact ⟨j, by omega, hjo⟩
    · rw [hn, List.mem_append] at h
      rcases h with h | h
      · obtain ⟨j, hj, hjo⟩ := hi.norms x h
        exact ⟨j, by omega, hjo⟩
      · obtain rfl := List.mem_singleton.1 h
        exact ⟨n, by omega, by simp [hg]⟩

/-- An initial vector stays one of the read ops' parameters. -/
theorem InvF.vecs_succ {c : Cert} {n : ℕ} {s : State} (hi : InvF c n s) :
    ∀ q ∈ s.prog.vecs, q ∈ (c.ops.take (n + 1)).filterMap (·.param) := fun q hq => by
  rw [List.take_add_one, List.filterMap_append]
  exact List.mem_append_left _ (hi.vecs q hq)

/-- Op `n`'s parameter joins the initial vectors as one of the read ops' parameters. -/
theorem InvF.vecs_push {c : Cert} {n : ℕ} {s : State} {g : GOp} {p : String} (hi : InvF c n s)
    (hg : c.ops[n]? = some g) (hp : g.param = some p) :
    ∀ q ∈ s.prog.vecs ++ [p], q ∈ (c.ops.take (n + 1)).filterMap (·.param) := fun q hq => by
  rcases List.mem_append.1 hq with h | h
  · exact hi.vecs_succ q h
  · rw [List.mem_singleton.1 h, List.take_add_one, List.filterMap_append, hg]
    simp [hp]

/-- With no parameter read by two ops (`sharedParam`), op `n`'s parameter is no initial vector yet. -/
theorem InvF.fresh {c : Cert} {n : ℕ} {s : State} {g : GOp} {p : String} (hi : InvF c n s)
    (hsp : (c.ops.filterMap (·.param)).Nodup) (hg : c.ops[n]? = some g) (hp : g.param = some p) :
    p ∉ s.prog.vecs := fun hm => by
  have hd : p ∈ (c.ops.drop n).filterMap (·.param) :=
    List.mem_filterMap.2 ⟨g, List.mem_of_getElem? (i := 0) (by simpa [List.getElem?_drop] using hg), hp⟩
  rw [← List.take_append_drop n c.ops, List.filterMap_append, List.nodup_append] at hsp
  exact hsp.2.2 p (hi.vecs p hm) p hd rfl

theorem le_withFw (s : State) (t : String) (e : Expr) : Le s (s.withFw t e) :=
  ⟨List.prefix_append _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem le_withVec (s : State) (p out : String) : Le s (s.withVec p out) :=
  ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_append _ _, List.prefix_append _ _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem le_withSquare (s : State) (p : String) (e : Expr) : Le s (s.withSquare p e) :=
  ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _, prefix_ext _ _,
    List.prefix_append _ _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

/-- A norm's gain row (`normGain`) leaves everything but the parameter's constant and vector alone. -/
theorem GainOut.step {c : Cert} {n : ℕ} {s s1 : State} {g : GOp} {pe : Expr}
    (hsp : (c.ops.filterMap (·.param)).Nodup) (hi : InvF c n s) (hg : c.ops[n]? = some g)
    (h : GainOut c g s pe s1) :
    Le s s1 ∧ s1.fw = s.fw ∧ s1.bw = s.bw ∧ s1.prog.instrs = s.prog.instrs ∧ s1.norms = s.norms ∧
    s1.readout = s.readout ∧ s1.prog.mats = s.prog.mats ∧
    (∀ q o, (q, o) ∈ s1.prog.vecOut → q ∈ s1.prog.vecs) ∧
    (∀ q ∈ s1.prog.vecs, q ∈ (c.ops.take (n + 1)).filterMap (·.param)) ∧
    pe.Below s.prog.instrs.length s1.prog.vecs.length false ∧ GainIn c g s1 pe := by
  cases h with
  | none h1 => exact ⟨Le.refl s, rfl, rfl, rfl, rfl, rfl, rfl, hi.vo, hi.vecs_succ, trivial, .none h1⟩
  | zero h1 h2 => exact ⟨Le.refl s, rfl, rfl, rfl, rfl, rfl, rfl, hi.vo, hi.vecs_succ, trivial, .zero h1 h2⟩
  | undrawn h1 h2 h3 =>
    rename_i p
    exact ⟨⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
      List.prefix_refl _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩, rfl, rfl, rfl, rfl, rfl, rfl, hi.vo,
      hi.vecs_succ, trivial, .undrawn h1 h2 h3 (mem_ext _ _)⟩
  | gaussian h1 h2 h3 =>
    rename_i p
    have h7 := hi.fresh hsp hg h1
    have hv : (s.prog.vecs ++ [p]).idxOf p = s.prog.vecs.length := by
      rw [List.idxOf_append_of_notMem h7]
      simp
    have hvl : (s.prog.vecOut ++ [(p, g.out)]).lookup p = some g.out :=
      lookup_append_new (lookup_none_iff.2 fun o ho => h7 (hi.vo p o ho))
    refine ⟨le_withVec s p g.out, rfl, rfl, rfl, rfl, rfl, rfl, fun q o h => ?_, hi.vecs_push hg h1, ?_, ?_⟩
    · simp only [State.withVec, List.mem_append, List.mem_singleton, Prod.mk.injEq] at h ⊢
      rcases h with h | ⟨rfl, -⟩
      · exact Or.inl (hi.vo q o h)
      · exact Or.inr rfl
    · simp [Expr.Below, State.withVec]
    · have := GainIn.gaussian (c := c) (s := s.withVec p g.out) h1 h2 h3 (mem_ext _ _)
        (by simp [State.withVec]) (by simpa [State.withVec] using hvl)
      simpa [State.withVec, hv] using this

theorem le_withNorm (s : State) (out : String) (pe e : Expr) (ms : List Expr) : Le s (s.withNorm out pe e ms) :=
  ⟨List.prefix_append _ _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_append _ _, List.prefix_append _ _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem InvF.step {c : Cert} {n : ℕ} {s s' : State} {g : GOp} (hnd : (c.ops.map (·.out)).Nodup)
    (hsp : (c.ops.filterMap (·.param)).Nodup) (hi : InvF c n s) (hg : c.ops[n]? = some g) (ho : FwdOut c n g s s') :
    InvF c (n + 1) s' := by
  have hnone := hi.lookup_none hnd hg
  have hmade : ∀ {t e}, s.fw.lookup t = some e → Made c n t := fun h => by
    obtain ⟨j, hj, hjo⟩ := hi.names _ _ (lookup_mem h)
    exact ⟨j, hj, hjo⟩
  have hbelow : ∀ {t e}, s.fw.lookup t = some e →
      e.Below s.prog.instrs.length s.prog.vecs.length false := fun h => hi.below _ _ (lookup_mem h)
  cases ho with
  | act h1 h2 h3 h4 =>
    rename_i t k e
    refine hi.step_gen hnd hg (le_withFw s _ _) [(g.out, .act k e)] rfl ?_ hi.bw (Or.inl rfl) ?_ hi.instrs (Or.inl rfl) hi.vo
      hi.vecs_succ
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, by simpa [Expr.Below, State.withFw] using hbelow h4⟩
    · exact .act h1 h2 h3 (hmade h4) ((List.prefix_append _ _).lookup_eq_some h4) (lookup_append_new hnone)
  | biasOut h1 h2 h3 h4 h5 =>
    refine hi.step_gen hnd hg (Le.refl s) [] (List.append_nil _).symm (by simp) hi.bw (Or.inl rfl) ?_ hi.instrs (Or.inl rfl) hi.vo
      hi.vecs_succ
    exact .biasOut h2 h3 hnone h5 h4
  | biasZero h1 h2 h3 h4 h5 h6 =>
    rename_i p t e
    refine hi.step_gen hnd hg (le_withFw s _ _) [(g.out, e)] rfl ?_ hi.bw (Or.inl rfl) ?_ hi.instrs (Or.inl rfl) hi.vo
      hi.vecs_succ
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, hbelow h6⟩
    · exact .biasZero h1 h2 h3 h5 (hmade h6) ((List.prefix_append _ _).lookup_eq_some h6) (lookup_append_new hnone)
  | biasDrawn h1 h2 h3 h4 h5 h6 h8 =>
    rename_i p t e
    have h7 := hi.fresh hsp hg h1
    have hv : (s.prog.vecs ++ [p]).idxOf p = s.prog.vecs.length := by
      rw [List.idxOf_append_of_notMem h7]
      simp
    have hvo : ∀ q o, (q, o) ∈ (s.withVec p g.out).prog.vecOut → q ∈ (s.withVec p g.out).prog.vecs :=
      fun q o h => by
      simp only [State.withVec, List.mem_append, List.mem_singleton, Prod.mk.injEq] at h ⊢
      rcases h with h | ⟨rfl, -⟩
      · exact Or.inl (hi.vo q o h)
      · exact Or.inr rfl
    have hvl : (s.prog.vecOut ++ [(p, g.out)]).lookup p = some g.out :=
      lookup_append_new (lookup_none_iff.2 fun o ho => h7 (hi.vo p o ho))
    refine hi.step_gen hnd hg ((le_withVec s p g.out).trans (le_withFw _ _ _)) [(g.out, _)] rfl ?_ hi.bw (Or.inl rfl) ?_ ?_ (Or.inl
        rfl) hvo (hi.vecs_push hg h1)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      refine ⟨rfl, ?_, trivial, ?_⟩
      · exact (hbelow h8).mono (le_refl _) (by simp [State.withFw, State.withVec]) (fun h => h)
      · simp [Expr.Below, State.withFw, State.withVec]
    · refine .biasDrawn h1 h2 h3 h5 h6 (hmade h8) (mem_ext _ _) (by simp [State.withFw, State.withVec])
        ((List.prefix_append _ _).lookup_eq_some h8) ?_ (by simpa [State.withFw, State.withVec] using hvl)
      have := lookup_append_new (e := Expr.add e (.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)))
        hnone
      simpa [State.withFw, State.withVec, hv] using this
    · intro k hk
      obtain ⟨i, h, hok⟩ := hi.instrs k hk
      exact ⟨i, h, hok.mono le_rfl (by simp [State.withFw, State.withVec])⟩
  | input h1 h2 h3 h4 h5 h6 h7 =>
    rename_i p t
    have h8 := hi.fresh hsp hg h1
    have hv : (s.prog.vecs ++ [p]).idxOf p = s.prog.vecs.length := by
      rw [List.idxOf_append_of_notMem h8]
      simp
    have hvo : ∀ q o, (q, o) ∈ (s.withVec p g.out).prog.vecOut → q ∈ (s.withVec p g.out).prog.vecs :=
      fun q o h => by
      simp only [State.withVec, List.mem_append, List.mem_singleton, Prod.mk.injEq] at h ⊢
      rcases h with h | ⟨rfl, -⟩
      · exact Or.inl (hi.vo q o h)
      · exact Or.inr rfl
    have hvl : (s.prog.vecOut ++ [(p, g.out)]).lookup p = some g.out :=
      lookup_append_new (lookup_none_iff.2 fun o ho => h8 (hi.vo p o ho))
    have hprod : produced c t = false := by
      rw [h2] at h6
      cases hE : g.encs with
      | nil => simp [Lookup.selects, hE] at h6
      | cons e es =>
        simp only [Lookup.selects, hE, Bool.and_eq_true, Bool.not_eq_true'] at h6
        exact h6.1
    refine hi.step_gen hnd hg ((le_withVec s p g.out).trans (le_withFw _ _ _)) [(g.out, _)] rfl ?_ hi.bw (Or.inl rfl) ?_ ?_ (Or.inl
        rfl) hvo (hi.vecs_push hg h1)
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      refine ⟨rfl, trivial, ?_⟩
      simp [Expr.Below, State.withFw, State.withVec]
    · refine .input h1 h2 h3 h4 h5 hprod h7 (mem_ext _ _) (by simp [State.withFw, State.withVec]) ?_
        (by simpa [State.withFw, State.withVec] using hvl)
      have := lookup_append_new (e := Expr.mul (.c ((ext s.prog.params p).idxOf p)) (.v s.prog.vecs.length)) hnone
      simpa [State.withFw, State.withVec, hv] using this
    · intro k hk
      obtain ⟨i, h, hok⟩ := hi.instrs k hk
      exact ⟨i, h, hok.mono le_rfl (by simp [State.withFw, State.withVec])⟩
  | square h1 h2 h3 h4 h5 h6 h7 =>
    rename_i p t e
    refine hi.step_gen hnd hg ((le_withSquare s p e).trans (le_withFw _ _ _)) [(g.out, .g s.prog.instrs.length)] rfl
      ?_ hi.bw (Or.inl rfl) ?_ ?_ (Or.inl rfl) hi.vo hi.vecs_succ
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, by simp [Expr.Below, State.withFw, State.withSquare]⟩
    · refine .square h1 h2 h3 h4 h5 h6 (hmade h7) ((List.prefix_append _ _).lookup_eq_some h7)
        (lookup_append_new hnone) (mem_ext _ _) (mem_ext _ _) ?_
      simp [State.withFw, State.withSquare]
    · intro k hk
      simp only [State.withFw, State.withSquare, List.length_append, List.length_singleton] at hk
      by_cases hkl : k < s.prog.instrs.length
      · obtain ⟨i, h, hok⟩ := hi.instrs k hkl
        refine ⟨i, by simpa [State.withFw, State.withSquare, List.getElem?_append_left hkl] using h, ?_⟩
        exact hok.mono (prefix_ext _ _).length_le le_rfl
      · have hk' : k = s.prog.instrs.length := by omega
        subst hk'
        refine ⟨Instr.mk ((ext s.prog.mats p).idxOf p) false ((ext s.prog.params p).idxOf p) e false,
          by simp [State.withFw, State.withSquare], by simpa [State.withFw, State.withSquare] using hbelow h7,
          fun _ => ⟨rfl, idxOf_ext_lt _ _⟩⟩
  | readout h1 h2 h3 h4 h5 h6 h7 h8 =>
    rename_i p t e
    have hrd : RdDone c n (s.withReadout p n t e) g :=
      ⟨p, t, e, h1, h2, h3, h4, h5, h6, hmade h8, h8, hnone, rfl, rfl, mem_ext _ _, rfl⟩
    refine hi.step_gen hnd hg ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _,
      List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, fun x hx => by simp [h7] at hx⟩ [] (List.append_nil _).symm
      (by simp)
          hi.bw (Or.inl rfl)
      (.readout hrd) hi.instrs (Or.inr ⟨h7, t, rfl, hrd⟩) hi.vo hi.vecs_succ
  | norm h1 h2 h3 h4 h5 h6 h7 =>
    rename_i D t xe pe s1 e ms
    obtain ⟨hle, hfw, hbw, hins, hnrm, hro, hmats, hvo, hvs, hpe, hgin⟩ := GainOut.step hsp hi hg h5
    obtain ⟨hEb, hsc⟩ := DTerm.tr_below ((hbelow h4).mono le_rfl hle.vecs.length_le fun h => h) hpe D _ e ms
      (by rw [hins]) h6
    have hfwS : (s1.withNorm g.out pe e ms).fw = s.fw ++ [(g.out, e)] := by simp [State.withNorm, hfw]
    have hfn : s.norms.find? (·.1 == g.out) = none := List.find?_eq_none.2 fun x hx hb => by
      obtain ⟨j, hj, hjo⟩ := hi.norms x hx
      have := out_inj hnd (j := j) (k := n) (u := x.1) hjo (by simp [hg, beq_iff_eq.1 hb])
      omega
    have hlN := le_withNorm s1 g.out pe e ms
    refine hi.step_gen hnd hg (hle.trans hlN) [(g.out, e)] hfwS ?_ (by simp [State.withNorm, hbw, hi.bw])
      (Or.inr ⟨s1.prog.instrs.length, pe, by simp [State.withNorm, hnrm]⟩) ?_ ?_ (Or.inl (by simp [State.withNorm, hro]))
      hvo hvs
    · intro u e' h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (List.mem_singleton.1 h)
      exact ⟨rfl, by simpa [State.withNorm] using hEb⟩
    · have hxb : xe.Below s1.prog.instrs.length s1.prog.vecs.length false := by
        rw [hins]
        exact (hbelow h4).mono le_rfl hle.vecs.length_le fun h => h
      have hpb : pe.Below s1.prog.instrs.length s1.prog.vecs.length false := by
        rw [hins]
        exact hpe
      refine .norm h1 h2 h3 (hmade h4) ?_ ?_ ?_ h6 h7 (momAt_append _ _) (hgin.mono hlN) hxb hpb
      · rw [hfwS]
        exact (List.prefix_append _ _).lookup_eq_some h4
      · rw [hfwS]
        exact lookup_append_new hnone
      · have : (s1.withNorm g.out pe e ms).norms = s.norms ++ [(g.out, s1.prog.instrs.length, pe)] := by
          simp [State.withNorm, hnrm]
        rw [this, List.find?_append, hfn]
        simp
    · intro k hk
      have hk2 : k < s1.prog.instrs.length + ms.length := by simpa [State.withNorm] using hk
      by_cases hlt : k < s1.prog.instrs.length
      · obtain ⟨i, hi', hok⟩ := hi.instrs k (by rw [hins] at hlt; exact hlt)
        refine ⟨i, ?_, ?_⟩
        · show (s1.prog.instrs ++ ms.map Instr.moment)[k]? = some i
          rw [List.getElem?_append_left hlt, hins]
          exact hi'
        · refine hok.mono ?_ hle.vecs.length_le
          simp [State.withNorm, hmats]
      · obtain ⟨k', hkk⟩ : ∃ k', k = s1.prog.instrs.length + k' := ⟨k - s1.prog.instrs.length, by omega⟩
        obtain ⟨e', he'⟩ : ∃ e', ms[k']? = some e' := ⟨_, List.getElem?_eq_getElem (by omega)⟩
        refine ⟨Instr.moment e', ?_, ?_, fun h => absurd h (by simp [Instr.moment])⟩
        · show (s1.prog.instrs ++ ms.map Instr.moment)[k]? = _
          rw [hkk, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
          simp [he']
        · show e'.Below k (s1.prog.vecs.length) false
          rw [hkk]
          exact hsc k' _ he'

theorem forwardPass_wp (c : Cert) (hnd : (c.ops.map (·.out)).Nodup) (hsp : (c.ops.filterMap (·.param)).Nodup) :
    Wp (forwardPass c) (fun _ s' => InvF c c.ops.length s' ∧ ∀ g ∈ c.ops, Guarded g) {} := by
  unfold forwardPass
  rw [wp_bind]
  refine Wp.mono (wp_forIn c.ops.zipIdx _ (fun done s' => InvF c done.length s' ∧ ∀ g ∈ c.ops.take done.length,
      Guarded g) {}
    ⟨InvF.zero c, by simp⟩ ?_) ?_
  swap
  · intro _ s' h
    rw [wp_pure]
    simpa using h
  intro done x rest s' hl ⟨hi, hgd⟩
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
  refine (forward_wp c done.length g s').mono fun _ s'' ⟨hg', ho⟩ => ⟨trivial, ?_, ?_⟩
  · simpa using hi.step hnd hsp hg ho
  · intro g' hg''
    rw [List.length_append, List.length_singleton, List.take_add_one, hg] at hg''
    rcases List.mem_append.1 hg'' with h | h
    · exact hgd g' h
    · obtain rfl : g' = g := by simpa using h
      exact hg'

/-! ### Gradient rows, read through any evaluator -/

theorem Kernel.vjp_zero (k : Kernel) (x : ℝ) : k.vjp 0 x = 0 := by
  cases k <;> simp [Kernel.vjp, Ops.reluVjp, Ops.tanhVjp, Ops.siluVjp]

theorem lookup_append_ne {α : Type} {l : List (String × α)} {t u : String} (e : α) (hu : u ≠ t) :
    (l ++ [(t, e)]).lookup u = l.lookup u := by
  have : (u == t) = false := by simpa using hu
  rw [List.lookup_append]
  simp [List.lookup, this]

theorem lookup_map_same {l : List (String × Expr)} {t : String} {d : Expr} (y : Expr) (h : l.lookup t = some d) :
    (l.map fun (u, x) => (u, if u == t then y else x)).lookup t = some y := by
  induction l with
  | nil => simp [List.lookup] at h
  | cons a l ih =>
    obtain ⟨u, v⟩ := a
    by_cases hu : t = u
    · subst hu
      simp only [List.map_cons, List.lookup, beq_self_eq_true, ite_true]
    · have : (t == u) = false := by simpa using hu
      have hu' : (u == t) = false := by simpa using Ne.symm hu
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
      simp only [List.map_cons, List.lookup, beq_self_eq_true, this, Bool.false_eq_true, ite_false]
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

/-- The weights a gradient row is read with: base constants, the 1/√n factor and the square matrices. -/
structure Wts (n : ℕ) where
  κ : ℕ → ℝ
  Cn : ℝ
  A : ℕ → Fin n → Fin n → ℝ

variable {n : ℕ}

/-- The value at coordinate `i` of the row of `t` in `s`, read through the evaluator `Ev` (0 without a row). -/
def valF (s : State) (Ev : Fin n → Expr → ℝ) (t : String) (i : Fin n) : ℝ :=
  match s.fw.lookup t with
  | some e => Ev i e
  | none => 0

def valB (s : State) (Ev : Fin n → Expr → ℝ) (t : String) (i : Fin n) : ℝ :=
  match s.bw.lookup t with
  | some e => Ev i e
  | none => 0

/-- `Ev` evaluates sums and VJPs entrywise and the backward instructions of `s` as `Ops` applies them. -/
structure ModelB (W : Wts n) (s : State) (Ev : Fin n → Expr → ℝ) : Prop where
  add : ∀ i a b, Ev i (.add a b) = Ev i a + Ev i b
  vjp : ∀ i k d x, Ev i (.vjp k d x) = k.vjp (Ev i d) (Ev i x)
  gvar : ∀ k m sc e, s.prog.instrs[k]? = some (Instr.mk m true sc e false) → ∀ i,
    Ev i (.g k) = Ops.linearT (W.κ sc * W.Cn) (W.A m) (fun j => Ev j e) i
  norm : NormEv n s.prog.instrs Ev

theorem ModelB.mono {W : Wts n} {s s' : State} {Ev : Fin n → Expr → ℝ} (h : ModelB W s' Ev) (hl : Le s s') :
    ModelB W s Ev :=
  ⟨h.add, h.vjp, fun k m sc e hk => h.gvar k m sc e (getElem?_prefix hl.instrs hk),
    ⟨h.norm.add, h.norm.mul, h.norm.lit, h.norm.map, fun b e hb => h.norm.mom b e (getElem?_prefix hl.instrs hb)⟩⟩

/-- Op `x`'s VJP into its input `t`'s gradient, as `Ops` computes it from the gradient of `x`'s output. -/
def vjpAt (W : Wts n) (s : State) (Ev : Fin n → Expr → ℝ) (x : GOp) (t : String) (i : Fin n) : ℝ :=
  if Protocol.str x.fields "kind" "" = "act" then
    match Kernel.ofName (Protocol.str x.fields "fn" "") with
    | some k => k.vjp (valB s Ev x.out i) (valF s Ev t i)
    | none => 0
  else if Protocol.str x.fields "kind" "" = "bias" then valB s Ev x.out i
  else if Protocol.str x.fields "kind" "" = "linear" then
    Ops.linearT (W.κ (s.prog.params.idxOf (x.param.getD "")) * W.Cn) (W.A (s.prog.mats.idxOf (x.param.getD "")))
      (fun j => valB s Ev x.out j) i
  else if Protocol.str x.fields "kind" "" = "norm" then
    match DTerm.parse (Protocol.str x.fields "dt" "-") with
    | some D => D.vjp (fun l => valF s Ev t l) (fun l => match s.norms.find? (·.1 == x.out) with
        | some (_, _, pe) => Ev l pe
        | none => 0) (fun l => valB s Ev x.out l) i
    | none => 0
  else 0

theorem vjpAt_zero (W : Wts n) (s : State) (Ev : Fin n → Expr → ℝ) (x : GOp) (t : String) (i : Fin n)
    (h : s.bw.lookup x.out = none) : vjpAt W s Ev x t i = 0 := by
  have hb : ∀ j, valB s Ev x.out j = 0 := fun j => by simp [valB, h]
  unfold vjpAt
  split_ifs
  · cases Kernel.ofName (Protocol.str x.fields "fn" "") with
    | none => rfl
    | some k => simp [hb, Kernel.vjp_zero]
  · exact hb i
  · simp [hb]
  · cases DTerm.parse (Protocol.str x.fields "dt" "-") with
    | none => rfl
    | some D => simp [hb, DTerm.vjp_zero]
  · rfl

/-- What `vjpAt` reads of the compiler's lists for op `x`. -/
def Plain (s : State) (x : GOp) : Prop :=
  (Protocol.str x.fields "kind" "" = "act" → ∃ k t e, x.ins = [t] ∧
    Kernel.ofName (Protocol.str x.fields "fn" "") = some k ∧ s.fw.lookup t = some e) ∧
  (Protocol.str x.fields "kind" "" = "linear" → ∃ p, x.param = some p ∧ p ∈ s.prog.mats ∧ p ∈ s.prog.params) ∧
  (Protocol.str x.fields "kind" "" = "norm" → ∃ D t e i0 pe, DTerm.parse (Protocol.str x.fields "dt" "-") = some D ∧
    x.ins = [t] ∧ s.fw.lookup t = some e ∧ s.norms.find? (·.1 == x.out) = some (x.out, i0, pe))

theorem vjpAt_mono (W : Wts n) {s s' : State} (Ev : Fin n → Expr → ℝ) {x : GOp} {t : String} (i : Fin n)
    (hp : Plain s x) (hins : x.ins = [t]) (hl : Le s s') (hb : s'.bw.lookup x.out = s.bw.lookup x.out) :
    vjpAt W s' Ev x t i = vjpAt W s Ev x t i := by
  have hB : ∀ j, valB s' Ev x.out j = valB s Ev x.out j := fun j => by simp [valB, hb]
  unfold vjpAt
  split_ifs with h1 h2 h3 h4
  · obtain ⟨k, t', e, ht', hk, he⟩ := hp.1 h1
    obtain rfl : t = t' := by simpa [hins] using ht'
    simp only [hk, hB]
    simp [valF, he, hl.fw.lookup_eq_some he]
  · exact hB i
  · obtain ⟨q, hq, hm, hpar⟩ := hp.2.1 h3
    simp only [hq, Option.getD_some, idxOf_prefix hl.params hpar, idxOf_prefix hl.mats hm, hB]
  · obtain ⟨D, t', e, i0, pe, hD, ht', he, hfn⟩ := hp.2.2 h4
    obtain rfl : t = t' := by simpa [hins] using ht'
    have hfw : ∀ l, valF s' Ev t l = valF s Ev t l := fun l => by simp [valF, he, hl.fw.lookup_eq_some he]
    simp only [hD, find?_prefix hl.norms hfn, hfn, hB, hfw]
  · rfl

theorem Done.plain {c : Cert} {j r : ℕ} {s : State} {x : GOp} {t0 : String} (hd : Done c j s x)
    (hr : s.readout = some (r, t0)) (hj : j ≠ r) (hni : ∀ t, x.ins = [t] → produced c t = true) : Plain s x := by
  cases hd with
  | act h1 h2 h3 h4 h5 h6 =>
    exact ⟨fun _ => ⟨_, _, _, h1, h3, h5⟩, fun h => by simp [h2] at h, fun h => by simp [h2] at h⟩
  | biasOut h1 h2 h3 =>
    exact ⟨fun h => by simp [h2] at h, fun h => by simp [h2] at h, fun h => by simp [h2] at h⟩
  | biasZero h1 h2 h3 h4 h5 h6 h7 =>
    exact ⟨fun h => by simp [h3] at h, fun h => by simp [h3] at h, fun h => by simp [h3] at h⟩
  | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    exact ⟨fun h => by simp [h3] at h, fun h => by simp [h3] at h, fun h => by simp [h3] at h⟩
  | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
    have := hni _ h2
    rw [h6] at this
    cases this
  | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
    exact ⟨fun h => by simp [h3] at h, fun _ => ⟨_, h1, h10, h11⟩, fun h => by simp [h3] at h⟩
  | norm h1 h2 h3 h4 h5 h6 h7 =>
    refine ⟨fun h => by simp [h1] at h, fun h => by simp [h1] at h, fun _ => ⟨_, _, _, _, _, h2, h3, h5, h7⟩⟩
  | readout h =>
    obtain ⟨p, t, e, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13⟩ := h
    rw [hr] at h10
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj h10)
    exact absurd rfl hj

/-! ### The backward loop's invariant -/

theorem produced_of_made {c : Cert} {j : ℕ} {t : String} (h : ∃ j' < j, (c.ops[j']?).map (·.out) = some t) :
    produced c t = true := by
  obtain ⟨j', -, hj⟩ := h
  obtain ⟨x, hx, rfl⟩ : ∃ x, c.ops[j']? = some x ∧ x.out = t := by
    cases hc : c.ops[j']? with
    | none => simp [hc] at hj
    | some x =>
      simp only [hc, Option.map_some] at hj
      exact ⟨x, rfl, Option.some.inj hj⟩
  simp only [produced, List.any_eq_true, beq_iff_eq]
  exact ⟨x, List.mem_of_getElem? hx, rfl⟩

theorem mem_proc {α : Type} {l : List α} {r m : ℕ} {x : α} (h : x ∈ (l.take r).drop m) :
    ∃ i, m ≤ i ∧ i < r ∧ l[i]? = some x := by
  obtain ⟨k, hk⟩ := List.mem_iff_getElem?.1 h
  rw [List.getElem?_drop, List.getElem?_take] at hk
  split_ifs at hk with hlt
  · exact ⟨m + k, by omega, hlt, hk⟩

theorem proc_cons {α : Type} {l : List α} {r m : ℕ} {h : α} (hm : m < r) (hh : l[m]? = some h) :
    (l.take r).drop m = h :: (l.take r).drop (m + 1) := by
  have hl : m < l.length := (List.getElem?_eq_some_iff.1 hh).1
  have hlen : m < (l.take r).length := by
    rw [List.length_take]
    omega
  rw [List.drop_eq_getElem_cons hlen]
  congr 1
  rw [List.getElem_take]
  exact (List.getElem?_eq_some_iff.1 hh).2

theorem addBw_mem {s : State} {t : String} {e x : Expr} {u : String} (h : (u, x) ∈ (s.addBw t e).bw) :
    (u, x) ∈ s.bw ∨ (u = t ∧ ∃ d, (t, d) ∈ s.bw ∧ x = .add d e) ∨ (u = t ∧ x = e) := by
  unfold State.addBw at h
  cases hl : s.bw.lookup t with
  | none =>
    rw [hl] at h
    simp only [List.mem_append, List.mem_singleton, Prod.mk.injEq] at h
    rcases h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inr h)
  | some d =>
    rw [hl] at h
    simp only [List.mem_map, Prod.mk.injEq] at h
    obtain ⟨⟨u', y⟩, hy, hu, hx⟩ := h
    simp only at hu hx
    subst hu
    by_cases hut : u' = t
    · subst hut
      simp only [beq_self_eq_true, ite_true] at hx
      exact Or.inr (Or.inl ⟨rfl, d, lookup_mem hl, hx.symm⟩)
    · have : (u' == t) = false := by simpa using hut
      simp only [this, Bool.false_eq_true, ite_false] at hx
      subst hx
      exact Or.inl hy

theorem addBw_fw (s : State) (t : String) (e : Expr) : (s.addBw t e).fw = s.fw := by
  unfold State.addBw
  split <;> rfl

theorem addBw_prog (s : State) (t : String) (e : Expr) : (s.addBw t e).prog = s.prog := by
  unfold State.addBw
  split <;> rfl

theorem addBw_readout (s : State) (t : String) (e : Expr) : (s.addBw t e).readout = s.readout := by
  unfold State.addBw
  split <;> rfl

theorem addBw_norms (s : State) (t : String) (e : Expr) : (s.addBw t e).norms = s.norms := by
  unfold State.addBw
  split <;> rfl

theorem le_addBw (s : State) (t : String) (e : Expr) : Le s (s.addBw t e) :=
  ⟨by rw [addBw_fw], by rw [addBw_prog], by rw [addBw_prog], by rw [addBw_prog], by rw [addBw_prog],
    by rw [addBw_prog], by rw [addBw_norms], fun x h => ⟨by rw [addBw_readout, h], by rw [addBw_prog], by rw [addBw_prog]⟩⟩

theorem le_withTranspose (s : State) (p : String) (d : Expr) : Le s (s.withTranspose p d) :=
  ⟨List.prefix_refl _, prefix_ext _ _, List.prefix_refl _, List.prefix_refl _, prefix_ext _ _,
    List.prefix_append _ _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem addBw_some (s : State) (t : String) (e : Expr) {u : String} {d : Expr} (h : s.bw.lookup u = some d) :
    ∃ d', (s.addBw t e).bw.lookup u = some d' := by
  by_cases hu : u = t
  · subst hu
    exact ⟨_, addBw_lookup_same_some e h⟩
  · exact ⟨d, by rw [addBw_lookup_ne e hu, h]⟩

/-- `t` is the output of an op before `m`, so no op from `m` on outputs it. -/
theorem out_ne_of_made {c : Cert} (hnd : (c.ops.map (·.out)).Nodup) {m k : ℕ} {t : String} {y : GOp}
    (hm : Made c m t) (hk : c.ops[k]? = some y) (hmk : m ≤ k) : y.out ≠ t := by
  rintro rfl
  obtain ⟨j, hj, hjo⟩ := hm
  have := out_inj hnd hjo (k := k) (by simp [hk])
  omega

theorem InvF.produced {c : Cert} {n : ℕ} {s : State} (hi : InvF c n s) {t : String} {e : Expr}
    (h : s.fw.lookup t = some e) : produced c t = true := by
  obtain ⟨j, hj, hjo⟩ := hi.names _ _ (lookup_mem h)
  exact produced_of_made ⟨j, hj, hjo⟩

/-- Op `x`'s backward instruction in `s`: a linear op of parameter `p` with fan-in n and a gradient `d` has the
    transposed instruction of its matrix on `d`. -/
def BwdInstr (c : Cert) (s : State) (x : GOp) : Prop :=
  ∀ (p : String) (d : Expr), x.param = some p → Protocol.str x.fields "kind" "" = "linear" → size c x "pin" = .ok 1 →
    s.bw.lookup x.out = some d → p ∈ s.prog.mats ∧ p ∈ s.prog.params ∧
      ∃ k : ℕ, s.prog.instrs[k]? = some (Instr.mk (s.prog.mats.idxOf p) true (s.prog.params.idxOf p) d false)

theorem BwdInstr.mono {c : Cert} {s s' : State} {x : GOp} (h : BwdInstr c s x) (hl : Le s s')
    (hb : s'.bw.lookup x.out = s.bw.lookup x.out) : BwdInstr c s' x := by
  intro p d hp hk hpin hd
  obtain ⟨hm, hpp, k, hk'⟩ := h p d hp hk hpin (by rwa [← hb])
  refine ⟨hl.mats.subset hm, hl.params.subset hpp, k, ?_⟩
  rw [idxOf_prefix hl.mats hm, idxOf_prefix hl.params hpp]
  exact getElem?_prefix hl.instrs hk'

/-- `e` is op `x`'s VJP into its input as `backward` adds it, from its output's gradient row `dx`: a catalogue VJP, `dx`
    itself through a bias, or the transposed instruction of its matrix on `dx`. -/
def Contrib (s : State) (x : GOp) (dx e : Expr) : Prop :=
  (Protocol.str x.fields "kind" "" = "act" ∧ ∃ k f, Kernel.ofName (Protocol.str x.fields "fn" "") = some k ∧
    e = .vjp k dx f) ∨
  (Protocol.str x.fields "kind" "" = "bias" ∧ e = dx) ∨
  (Protocol.str x.fields "kind" "" = "linear" ∧ ∃ q j, x.param = some q ∧ q ∈ s.prog.mats ∧ q ∈ s.prog.params ∧
    e = .g j ∧ s.prog.instrs[j]? = some (Instr.mk (s.prog.mats.idxOf q) true (s.prog.params.idxOf q) dx false)) ∨
  Protocol.str x.fields "kind" "" = "norm"

theorem Contrib.mono {s s' : State} {x : GOp} {dx e : Expr} (h : Contrib s x dx e) (hl : Le s s') :
    Contrib s' x dx e := by
  rcases h with h | h | ⟨hk, q, j, hq, hm, hp, he, hj⟩ | h
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · refine Or.inr (Or.inr (Or.inl ⟨hk, q, j, hq, hl.mats.subset hm, hl.params.subset hp, he, ?_⟩))
    rw [idxOf_prefix hl.mats hm, idxOf_prefix hl.params hp]
    exact getElem?_prefix hl.instrs hj
  · exact Or.inr (Or.inr (Or.inr h))

/-- An index in `[m, r)` is a processed op. -/
theorem proc_mem {α : Type} {l : List α} {r m i : ℕ} {x : α} (h1 : m ≤ i) (h2 : i < r) (h : l[i]? = some x) :
    x ∈ (l.take r).drop m := by
  refine List.mem_iff_getElem?.2 ⟨i - m, ?_⟩
  rw [List.getElem?_drop, show m + (i - m) = i by omega, List.getElem?_take_of_lt h2, h]

/-- A gradient row `d` of `t` that is no sum, after ops `[m, r)`: the seed, no processed op sending into it, or the one
    processed op's contribution. -/
def Syn (c : Cert) (sF : State) (r : ℕ) (t0 : String) (m : ℕ) (s : State) (t : String) (d : Expr) : Prop :=
  (t = t0 ∧ d = .mul (.c sF.prog.scale) .seed ∧ ∀ k x, m ≤ k → k < r → c.ops[k]? = some x → x.ins = [t] →
    s.bw.lookup x.out = none) ∨
  (t ≠ t0 ∧ ∃ k x dx, m ≤ k ∧ k < r ∧ c.ops[k]? = some x ∧ x.ins = [t] ∧ s.bw.lookup x.out = some dx ∧
    Contrib s x dx d ∧ ∀ k' x', m ≤ k' → k' < r → k' ≠ k → c.ops[k']? = some x' → x'.ins = [t] →
      s.bw.lookup x'.out = none)

/-- `Syn` survives a step at op `m` that keeps the later ops' rows and gives op `m`, if it reads `t`, no row. -/
theorem Syn.step {c : Cert} {sF s s' : State} {r m : ℕ} {t0 t : String} {d : Expr} (h : Syn c sF r t0 (m + 1) s t d)
    (hle : Le s s') (hlater : ∀ k y, m < k → c.ops[k]? = some y → s'.bw.lookup y.out = s.bw.lookup y.out)
    (hm : ∀ y, c.ops[m]? = some y → y.ins = [t] → s'.bw.lookup y.out = none) : Syn c sF r t0 m s' t d := by
  rcases h with ⟨h0, hs0, hall⟩ | ⟨hne, k, x, dx, hk1, hk2, hk3, hk4, hk5, hk6, huniq⟩
  · refine Or.inl ⟨h0, hs0, fun k' x' h1 h2 h3 h4 => ?_⟩
    rcases Nat.eq_or_lt_of_le h1 with hkm | hkm
    · subst hkm
      exact hm x' h3 h4
    · rw [hlater k' x' hkm h3]
      exact hall k' x' hkm h2 h3 h4
  · refine Or.inr ⟨hne, k, x, dx, by omega, hk2, hk3, hk4, by rw [hlater k x (by omega) hk3, hk5], hk6.mono hle,
      fun k' x' h1 h2 h3 h4 h5 => ?_⟩
    rcases Nat.eq_or_lt_of_le h1 with hkm | hkm
    · subst hkm
      exact hm x' h4 h5
    · rw [hlater k' x' hkm h4]
      exact huniq k' x' hkm h2 h3 h4 h5

/-- After the backward pass has processed the ops `[m, r)` before the readout `r` (input `t0`), from the forward
    pass's final state `sF`. -/
structure InvB (c : Cert) (W : Wts n) (sF : State) (r : ℕ) (t0 : String) (m : ℕ) (s : State) : Prop where
  le : Le sF s
  fw : s.fw = sF.fw
  keys : ∀ u e, (u, e) ∈ s.bw → ∃ e', sF.fw.lookup u = some e'
  key0 : ∃ d, s.bw.lookup t0 = some d
  contrib : ∀ x ∈ (c.ops.take r).drop m, ∀ t, x.ins = [t] → produced c t = true →
    (∃ d, s.bw.lookup x.out = some d) → ∃ d, s.bw.lookup t = some d
  sem : ∀ Ev, ModelB W s Ev → ∀ t d, s.bw.lookup t = some d → ∀ i,
    Ev i d = (if t = t0 then Ev i (.mul (.c sF.prog.scale) .seed) else 0) +
      ((((c.ops.take r).drop m).filter (·.ins == [t])).map fun x => vjpAt W s Ev x t i).sum
  forward : s.prog.forward = sF.prog.instrs.length
  vecs : s.prog.vecs = sF.prog.vecs
  keys2 : ∀ u e, (u, e) ∈ s.bw → ∃ j < r, (c.ops[j]?).map (·.out) = some u
  bwBelow : ∀ u e, (u, e) ∈ s.bw → e.Below s.prog.instrs.length sF.prog.vecs.length true
  binstrs : ∀ k, sF.prog.instrs.length ≤ k → k < s.prog.instrs.length → ∃ i,
    s.prog.instrs[k]? = some i ∧ InstrOk s.prog.mats.length sF.prog.vecs.length true true k i
  trs : ∀ x ∈ (c.ops.take r).drop m, BwdInstr c s x
  -- read by `NetsorRowTie`'s `Compiled.live`
  syn : ∀ t d, s.bw.lookup t = some d → (∀ a b, d ≠ .add a b) → Syn c sF r t0 m s t d

theorem InvB.plain {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m : ℕ} {N : ℕ}
    (hf : InvF c N sF) (hro : sF.readout = some (r, t0)) (hi : InvB c W sF r t0 m s) {j : ℕ} {x : GOp} {t : String}
    (hj : j < r) (hr : r < N) (hx : c.ops[j]? = some x) (hxi : x.ins = [t]) (ht : produced c t = true) :
    Plain s x := by
  have hd : Done c j sF x := hf.done j x (by omega) hx
  have hd' : Done c j s x := hd.mono hi.le fun hn => by rwa [hi.fw]
  exact hd'.plain ((hi.le.readout _ hro).1) (by omega) fun t' h => by
    rw [hxi] at h
    obtain rfl := List.cons.inj h |>.1
    exact ht

/-- One step that adds `e'` into the gradient of `x`'s input `t`, read as `x`'s VJP. -/
theorem InvB.step_add {c : Cert} {W : Wts n} {sF s s₁ s' : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x) {t : String}
    {d e' : Expr} (hxi : x.ins = [t]) (hmade : Made c m t) (hft : ∃ e, sF.fw.lookup t = some e)
    (hd : s.bw.lookup x.out = some d) (hle : Le s s₁) (hfw : s₁.fw = s.fw) (hbw : s₁.bw = s.bw)
    (hs' : s' = s₁.addBw t e') (hval : ∀ Ev, ModelB W s' Ev → ∀ i, Ev i e' = vjpAt W s' Ev x t i)
    (hv : s₁.prog.vecs = s.prog.vecs) (hfo : s₁.prog.forward = s.prog.forward)
    (hins : ∀ k, sF.prog.instrs.length ≤ k → k < s₁.prog.instrs.length → ∃ i,
      s₁.prog.instrs[k]? = some i ∧ InstrOk s₁.prog.mats.length sF.prog.vecs.length true true k i)
    (he' : e'.Below s₁.prog.instrs.length sF.prog.vecs.length true) (hxb : BwdInstr c s' x)
    (hsyn : Contrib s' x d e') : InvB c W sF r t0 m s' := by
  have hle' : Le s s' := hle.trans (hs' ▸ le_addBw _ _ _)
  have hbwx : ∀ {y : GOp} {k : ℕ}, c.ops[k]? = some y → m ≤ k → s'.bw.lookup y.out = s.bw.lookup y.out :=
    fun hk hmk => by
      rw [hs', addBw_lookup_ne _ (out_ne_of_made hnd hmade hk hmk), ← hbw]
  have hprod := produced_of_made hmade
  have hproc : (c.ops.take r).drop m = x :: (c.ops.take r).drop (m + 1) := proc_cons hmr hx
  have hmono : ∀ Ev t', ∀ y ∈ (c.ops.take r).drop (m + 1), y.ins = [t'] → produced c t' = true → ∀ i,
      vjpAt W s' Ev y t' i = vjpAt W s Ev y t' i := by
    intro Ev t' y hy hyi hp i
    obtain ⟨k, hk1, hk2, hk⟩ := mem_proc hy
    exact vjpAt_mono W Ev i (hi.plain hf hro hk2 hr hk hyi hp) hyi hle' (hbwx hk (by omega))
  have hnew : ∀ u, (∃ d, s.bw.lookup u = some d) → ∃ d, s'.bw.lookup u = some d := fun _ ⟨d, h⟩ =>
    hs' ▸ addBw_some s₁ t e' (hbw ▸ h)
  have hlen : s₁.prog.instrs.length ≤ s'.prog.instrs.length := by rw [hs', addBw_prog]
  refine ⟨hi.le.trans hle', by rw [hs', addBw_fw, hfw, hi.fw], ?_, hnew _ hi.key0, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_⟩
  · intro u e h
    rcases addBw_mem (hs' ▸ h) with h | ⟨rfl, -⟩ | ⟨rfl, -⟩
    · exact hi.keys u e (hbw ▸ h)
    · exact hft
    · exact hft
  · intro y hy t' hyi hp ⟨dy, hdy⟩
    rw [hproc, List.mem_cons] at hy
    rcases hy with rfl | hy
    · obtain rfl : t = t' := by simpa [hxi] using hyi
      rw [hs']
      cases hl : s₁.bw.lookup t with
      | some dd => exact ⟨_, addBw_lookup_same_some e' hl⟩
      | none => exact ⟨_, addBw_lookup_same_none e' hl⟩
    · obtain ⟨k, hk1, hk2, hk⟩ := mem_proc hy
      rw [hbwx hk (by omega)] at hdy
      exact hnew _ (hi.contrib y hy t' hyi hp ⟨dy, hdy⟩)
  · intro Ev hM t' d' hd' i
    have hMs : ModelB W s Ev := hM.mono hle'
    by_cases htt : t' = t
    · subst htt
      have hL : (((((c.ops.take r).drop (m + 1)).filter (·.ins == [t'])).map fun y => vjpAt W s' Ev y t' i)) =
          ((((c.ops.take r).drop (m + 1)).filter (·.ins == [t'])).map fun y => vjpAt W s Ev y t' i) := by
        apply List.map_congr_left
        intro y hy
        have := List.mem_filter.1 hy
        exact hmono Ev t' y this.1 (by simpa using this.2) hprod i
      rw [hproc, List.filter_cons_of_pos (by simp [hxi]), List.map_cons, List.sum_cons, hL, ← hval Ev hM i]
      cases hl : s.bw.lookup t' with
      | some dd =>
        have h1 : s'.bw.lookup t' = some (.add dd e') := by
          rw [hs']
          exact addBw_lookup_same_some e' (by rwa [hbw])
        rw [h1] at hd'
        obtain rfl := Option.some.inj hd'
        rw [hM.add, hi.sem Ev hMs t' dd hl i]
        ring
      | none =>
        have h1 : s'.bw.lookup t' = some e' := by
          rw [hs']
          exact addBw_lookup_same_none e' (by rwa [hbw])
        rw [h1] at hd'
        obtain rfl := Option.some.inj hd'
        have hne : t' ≠ t0 := by
          rintro rfl
          obtain ⟨d0, h0⟩ := hi.key0
          rw [hl] at h0
          cases h0
        have hz : ((((c.ops.take r).drop (m + 1)).filter (·.ins == [t'])).map fun y => vjpAt W s Ev y t' i).sum = 0 :=
            by
          apply List.sum_eq_zero
          intro v hv
          obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hv
          have hy' := List.mem_filter.1 hy
          apply vjpAt_zero
          cases hb : s.bw.lookup y.out with
          | none => rfl
          | some dy =>
            obtain ⟨dd, hdd⟩ := hi.contrib y hy'.1 t' (by simpa using hy'.2) hprod ⟨dy, hb⟩
            rw [hl] at hdd
            cases hdd
        rw [hz]
        simp only [hne, ↓reduceIte]
        ring
    · have h1 : s'.bw.lookup t' = s.bw.lookup t' := by rw [hs', addBw_lookup_ne _ htt, hbw]
      rw [h1] at hd'
      have hpr : produced c t' = true := by
        obtain ⟨e, he⟩ := hi.keys t' d' (lookup_mem hd')
        exact hf.produced he
      have hL : (((((c.ops.take r).drop (m + 1)).filter (·.ins == [t'])).map fun y => vjpAt W s' Ev y t' i)) =
          ((((c.ops.take r).drop (m + 1)).filter (·.ins == [t'])).map fun y => vjpAt W s Ev y t' i) := by
        apply List.map_congr_left
        intro y hy
        have := List.mem_filter.1 hy
        exact hmono Ev t' y this.1 (by simpa using this.2) hpr i
      have hxn : ¬ (x.ins == [t']) = true := by
        simp only [hxi, beq_iff_eq, List.cons.injEq, and_true]
        exact fun h => htt h.symm
      rw [hproc, List.filter_cons_of_neg (p := fun y : GOp => y.ins == [t']) hxn, hL]
      exact hi.sem Ev hMs t' d' hd' i
  · rw [hs', addBw_prog, hfo, hi.forward]
  · rw [hs', addBw_prog, hv, hi.vecs]
  · intro u e h
    rcases addBw_mem (hs' ▸ h) with h | ⟨rfl, -⟩ | ⟨rfl, -⟩
    · exact hi.keys2 u e (hbw ▸ h)
    · obtain ⟨j', hj', hjo⟩ := hmade
      exact ⟨j', by omega, hjo⟩
    · obtain ⟨j', hj', hjo⟩ := hmade
      exact ⟨j', by omega, hjo⟩
  · intro u e h
    rcases addBw_mem (hs' ▸ h) with h | ⟨-, dd, h, hx⟩ | ⟨-, hx⟩
    · exact (hi.bwBelow u e (hbw ▸ h)).mono hle'.instrs.length_le le_rfl fun h => h
    · rw [hx]
      exact ⟨(hi.bwBelow t dd (hbw ▸ h)).mono hle'.instrs.length_le le_rfl fun h => h,
        he'.mono hlen le_rfl fun h => h⟩
    · rw [hx]
      exact he'.mono hlen le_rfl fun h => h
  · intro k h1 h2
    simpa [hs', addBw_prog] using hins k h1 (by simpa [hs', addBw_prog] using h2)
  · intro y hy
    rw [hproc, List.mem_cons] at hy
    rcases hy with rfl | hy
    · exact hxb
    · obtain ⟨k, hk1, hk2, hk⟩ := mem_proc hy
      exact (hi.trs y hy).mono hle' (hbwx hk (by omega))
  · intro t' d' hd' hna
    have hxt : ∀ {k' : ℕ} {x' : GOp}, c.ops[k']? = some x' → x'.ins = [t'] → k' = m → t' = t := fun hk' hx'i hkm => by
      subst hkm
      obtain rfl := Option.some.inj (hx.symm.trans hk')
      exact (List.cons.inj (hx'i.symm.trans hxi)).1
    by_cases htt : t' = t
    · subst htt
      cases hl : s.bw.lookup t' with
      | some dd =>
        have h1 : s'.bw.lookup t' = some (.add dd e') := by
          rw [hs']
          exact addBw_lookup_same_some e' (by rwa [hbw])
        rw [h1] at hd'
        obtain rfl := Option.some.inj hd'
        exact absurd rfl (hna dd e')
      | none =>
        have h1 : s'.bw.lookup t' = some e' := by
          rw [hs']
          exact addBw_lookup_same_none e' (by rwa [hbw])
        rw [h1] at hd'
        obtain rfl := Option.some.inj hd'
        have hne : t' ≠ t0 := by
          rintro rfl
          obtain ⟨d0, h0⟩ := hi.key0
          rw [hl] at h0
          cases h0
        refine Or.inr ⟨hne, m, x, d, le_rfl, hmr, hx, hxi, by rw [hbwx hx le_rfl, hd], hsyn, ?_⟩
        intro k' x' hk1 hk2 hk3 hk4 hx'i
        rw [hbwx hk4 hk1]
        cases hb : s.bw.lookup x'.out with
        | none => rfl
        | some dy =>
          obtain ⟨dd, hdd⟩ := hi.contrib x' (proc_mem (by omega) hk2 hk4) t' hx'i hprod ⟨dy, hb⟩
          rw [hl] at hdd
          cases hdd
    · have h1 : s'.bw.lookup t' = s.bw.lookup t' := by rw [hs', addBw_lookup_ne _ htt, hbw]
      rw [h1] at hd'
      exact (hi.syn t' d' hd' hna).step hle' (fun k y hk hy => hbwx hy hk.le)
        fun y hy hyi => absurd (hxt hy hyi rfl) htt

theorem RdDone.absurd {c : Cert} {j r : ℕ} {sF : State} {x : GOp} {t0 : String} (h : RdDone c j sF x)
    (hro : sF.readout = some (r, t0)) (hj : j < r) : False := by
  obtain ⟨p, t, e, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, -⟩ := h
  rw [hro] at h10
  have := (Prod.mk.inj (Option.some.inj h10)).1
  omega

/-- A step that leaves the state: `x` contributes nothing to any gradient row. -/
theorem InvB.step_same {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m : ℕ}
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) {x : GOp} (hx : c.ops[m]? = some x)
    (hskip : ∀ t, (∃ d, s.bw.lookup t = some d) → x.ins = [t] → s.bw.lookup x.out = none)
    (hcon : ∀ t, x.ins = [t] → produced c t = true → (∃ d, s.bw.lookup x.out = some d) →
      ∃ d, s.bw.lookup t = some d) (hxb : BwdInstr c s x) : InvB c W sF r t0 m s := by
  have hproc : (c.ops.take r).drop m = x :: (c.ops.take r).drop (m + 1) := proc_cons hmr hx
  refine ⟨hi.le, hi.fw, hi.keys, hi.key0, ?_, ?_, hi.forward, hi.vecs, hi.keys2, hi.bwBelow, hi.binstrs, ?_, ?_⟩
  · intro y hy t' hyi hp hd
    rw [hproc, List.mem_cons] at hy
    rcases hy with rfl | hy
    · exact hcon t' hyi hp hd
    · exact hi.contrib y hy t' hyi hp hd
  · intro Ev hM t' d' hd' i
    rw [hproc]
    by_cases hxt : (x.ins == [t']) = true
    · rw [List.filter_cons_of_pos (p := fun y : GOp => y.ins == [t']) hxt, List.map_cons, List.sum_cons,
        vjpAt_zero W s Ev x t' i (hskip t' ⟨d', hd'⟩ (by simpa using hxt)), zero_add]
      exact hi.sem Ev hM t' d' hd' i
    · rw [List.filter_cons_of_neg (p := fun y : GOp => y.ins == [t']) hxt]
      exact hi.sem Ev hM t' d' hd' i
  · intro y hy
    rw [hproc, List.mem_cons] at hy
    rcases hy with rfl | hy
    · exact hxb
    · exact hi.trs y hy
  · intro t' d' hd' hna
    have hx' : ∀ {k' : ℕ} {x' : GOp}, c.ops[k']? = some x' → x'.ins = [t'] → k' = m → s.bw.lookup x'.out = none :=
      fun hk' hx'i hkm => by
        subst hkm
        obtain rfl := Option.some.inj (hx.symm.trans hk')
        exact hskip t' ⟨d', hd'⟩ hx'i
    exact (hi.syn t' d' hd' hna).step (Le.refl s) (fun _ _ _ _ => rfl) fun y hy hyi => hx' hy hyi rfl

theorem InvB.step_act {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x) {t : String}
    {k : Kernel} {d e : Expr} (hd : s.bw.lookup x.out = some d) (hk : Protocol.str x.fields "kind" "" = "act")
    (hxi : x.ins = [t]) (hfn : Kernel.ofName (Protocol.str x.fields "fn" "") = some k) (he : s.fw.lookup t = some e) :
    InvB c W sF r t0 m (s.addBw t (.vjp k d e)) := by
  have hmade : Made c m t := by
    cases hf.done m x (by omega) hx with
    | act h1 h2 h3 h4 h5 h6 =>
      obtain rfl : t = _ := (List.cons.inj (hxi.symm.trans h1)).1
      exact h4
    | biasOut h1 h2 h3 => exact absurd (hk.symm.trans h2) (by decide)
    | biasZero h1 h2 h3 h4 h5 h6 h7 => exact absurd (hk.symm.trans h3) (by decide)
    | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 => exact absurd (hk.symm.trans h3) (by decide)
    | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 => exact absurd (hk.symm.trans h3) (by decide)
    | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 => exact absurd (hk.symm.trans h3) (by decide)
    | readout h => exact (h.absurd hro hmr).elim
    | norm h1 _ _ _ _ _ _ _ _ _ _ _ _ => exact absurd (hk.symm.trans h1) (by decide)
  have hbd := hi.bwBelow x.out d (lookup_mem hd)
  have hbe := hf.below t e (lookup_mem (hi.fw ▸ he))
  refine hi.step_add hnd hf hro hmr hr hx hxi hmade ⟨e, hi.fw ▸ he⟩ hd (Le.refl s) rfl rfl rfl ?_ rfl rfl
    hi.binstrs ⟨hbd, hbe.mono hi.le.instrs.length_le (hi.vecs ▸ le_rfl) fun h => by cases h⟩
    (fun p d _ hl => absurd (hk.symm.trans hl) (by decide)) (Or.inl ⟨hk, k, e, hfn, rfl⟩)
  intro Ev hM i
  have hb : (s.addBw t (.vjp k d e)).bw.lookup x.out = some d := by
    rw [addBw_lookup_ne _ (out_ne_of_made hnd hmade hx le_rfl), hd]
  rw [hM.vjp]
  unfold vjpAt
  simp only [hk, ↓reduceIte, hfn]
  simp only [valB, valF, hb, addBw_fw, he]

theorem InvB.step_bias {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x) {t : String}
    {d : Expr} (hd : s.bw.lookup x.out = some d) (hk : Protocol.str x.fields "kind" "" = "bias")
    (hxi : x.ins = [t]) : InvB c W sF r t0 m (s.addBw t d) := by
  have hmf : Made c m t ∧ ∃ e, sF.fw.lookup t = some e := by
    cases hf.done m x (by omega) hx with
    | act h1 h2 h3 h4 h5 h6 => exact absurd (hk.symm.trans h2) (by decide)
    | biasOut h1 h2 h3 =>
      obtain ⟨e, he⟩ := hi.keys _ _ (lookup_mem hd)
      rw [h3] at he
      cases he
    | biasZero h1 h2 h3 h4 h5 h6 h7 =>
      obtain rfl : t = _ := (List.cons.inj (hxi.symm.trans h2)).1
      exact ⟨h5, _, h6⟩
    | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
      obtain rfl : t = _ := (List.cons.inj (hxi.symm.trans h2)).1
      exact ⟨h6, _, h9⟩
    | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 => exact absurd (hk.symm.trans h3) (by decide)
    | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 => exact absurd (hk.symm.trans h3) (by decide)
    | readout h => exact (h.absurd hro hmr).elim
    | norm h1 _ _ _ _ _ _ _ _ _ _ _ _ => exact absurd (hk.symm.trans h1) (by decide)
  refine hi.step_add hnd hf hro hmr hr hx hxi hmf.1 hmf.2 hd (Le.refl s) rfl rfl rfl ?_ rfl rfl hi.binstrs
    (hi.bwBelow x.out d (lookup_mem hd)) (fun p d' _ hl => absurd (hk.symm.trans hl) (by decide))
    (Or.inr (Or.inl ⟨hk, rfl⟩))
  intro Ev hM i
  have hb : (s.addBw t d).bw.lookup x.out = some d := by
    rw [addBw_lookup_ne _ (out_ne_of_made hnd hmf.1 hx le_rfl), hd]
  unfold vjpAt
  simp +decide only [hk, ↓reduceIte]
  simp only [valB, hb]

theorem InvB.step_transpose {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x) {t : String}
    {d : Expr} {p : String} (hd : s.bw.lookup x.out = some d) (hka : Protocol.str x.fields "kind" "" ≠ "act")
    (hkb : Protocol.str x.fields "kind" "" ≠ "bias") (hkn : Protocol.str x.fields "kind" "" ≠ "norm")
    (hp : x.param = some p) (hpin : size c x "pin" = .ok 1)
    (hxi : x.ins = [t]) :
    InvB c W sF r t0 m ((s.withTranspose p d).addBw t (.g s.prog.instrs.length)) := by
  obtain ⟨hmade, hft, hkl, hpm, hpp⟩ : Made c m t ∧ (∃ e, sF.fw.lookup t = some e) ∧
      Protocol.str x.fields "kind" "" = "linear" ∧ p ∈ sF.prog.mats ∧ p ∈ sF.prog.params := by
    cases hf.done m x (by omega) hx with
    | act h1 h2 h3 h4 h5 h6 => exact absurd h2 hka
    | biasOut h1 h2 h3 => exact absurd h2 hkb
    | biasZero h1 h2 h3 h4 h5 h6 h7 => exact absurd h3 hkb
    | biasDrawn h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 => exact absurd h3 hkb
    | input h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
      rw [hpin] at h4
      have := Except.ok.inj h4
      norm_num at this
    | square h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 =>
      obtain rfl : t = _ := (List.cons.inj (hxi.symm.trans h2)).1
      obtain rfl : p = _ := (Option.some.inj (hp.symm.trans h1))
      exact ⟨h7, ⟨_, h8⟩, h3, h10, h11⟩
    | readout h => exact (h.absurd hro hmr).elim
    | norm h1 _ _ _ _ _ _ _ _ _ _ _ _ => exact absurd h1 hkn
  have hpm' : p ∈ s.prog.mats := hi.le.mats.subset hpm
  have hpp' : p ∈ s.prog.params := hi.le.params.subset hpp
  have hbd := hi.bwBelow x.out d (lookup_mem hd)
  have hb : ((s.withTranspose p d).addBw t (.g s.prog.instrs.length)).bw.lookup x.out = some d := by
    rw [addBw_lookup_ne _ (out_ne_of_made hnd hmade hx le_rfl)]
    exact hd
  have hxb : BwdInstr c ((s.withTranspose p d).addBw t (.g s.prog.instrs.length)) x := by
    intro p' d' hp' _ _ hd'
    obtain rfl : p' = p := Option.some.inj (hp'.symm.trans hp)
    obtain rfl := Option.some.inj (hb.symm.trans hd')
    simp only [addBw_prog, State.withTranspose]
    exact ⟨mem_ext _ _, mem_ext _ _, s.prog.instrs.length, by simp⟩
  refine hi.step_add hnd hf hro hmr hr hx hxi hmade hft hd (le_withTranspose s p d) rfl rfl rfl ?_ rfl rfl ?_
    (by simp [State.withTranspose, Expr.Below]) hxb
    (Or.inr (Or.inr (Or.inl ⟨hkl, p, s.prog.instrs.length, hp, by simp [addBw_prog, State.withTranspose, mem_ext],
      by simp [addBw_prog, State.withTranspose, mem_ext], rfl, by simp [addBw_prog, State.withTranspose]⟩)))
  swap
  · intro k h1 h2
    by_cases hk : k < s.prog.instrs.length
    · obtain ⟨i, h, hok⟩ := hi.binstrs k h1 hk
      refine ⟨i, ?_, hok.mono (prefix_ext _ _).length_le le_rfl⟩
      simpa [State.withTranspose, List.getElem?_append_left hk] using h
    · have hk' : k = s.prog.instrs.length := by
        simp only [State.withTranspose, List.length_append, List.length_singleton] at h2
        omega
      subst hk'
      exact ⟨Instr.mk ((ext s.prog.mats p).idxOf p) true ((ext s.prog.params p).idxOf p) d false,
        by simp [State.withTranspose], hbd, fun _ => ⟨rfl, idxOf_ext_lt _ _⟩⟩
  intro Ev hM i
  have hg := hM.gvar s.prog.instrs.length ((ext s.prog.mats p).idxOf p) ((ext s.prog.params p).idxOf p) d
    (by simp [addBw_prog, State.withTranspose]) i
  rw [hg]
  unfold vjpAt
  simp +decide only [hkl, ↓reduceIte]
  have hB : ∀ j, valB ((s.withTranspose p d).addBw t (.g s.prog.instrs.length)) Ev x.out j = Ev j d :=
    fun j => by simp only [valB, hb]
  simp only [hB, hp, Option.getD_some]
  simp only [addBw_prog, State.withTranspose, ext, hpm', hpp', ↓reduceIte]

theorem le_withMoments (s : State) (ms : List Expr) : Le s (s.withMoments ms) :=
  ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_append _ _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩

theorem InvB.step_norm {c : Cert} {W : Wts n} {sF s : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x) {d : Expr}
    {D : DTerm} {t : String} {xe : Expr} {o : String} {i0 : ℕ} {pe e : Expr} {nb : List Expr}
    (hd : s.bw.lookup x.out = some d) (hk : Protocol.str x.fields "kind" "" = "norm")
    (hD : DTerm.parse (Protocol.str x.fields "dt" "-") = some D) (hxi : x.ins = [t]) (hxe : s.fw.lookup t = some xe)
    (hfn : s.norms.find? (·.1 == x.out) = some (o, i0, pe))
    (hb : D.bw xe pe i0 d s.prog.instrs.length = some (e, nb)) :
    InvB c W sF r t0 m ((s.withMoments nb).addBw t e) := by
  obtain ⟨hmade, hxeF, hfnF, hxb, hpb, ms, Ef, htr, hms, hmom⟩ : Made c m t ∧ sF.fw.lookup t = some xe ∧
      sF.norms.find? (·.1 == x.out) = some (x.out, i0, pe) ∧ xe.Below i0 sF.prog.vecs.length false ∧
      pe.Below i0 sF.prog.vecs.length false ∧ ∃ ms Ef, D.tr xe pe i0 = some (Ef, ms) ∧ ms ≠ [] ∧
      MomAt sF.prog.instrs i0 ms := by
    cases hf.done m x (by omega) hx with
    | act h1 h2 => exact absurd (hk.symm.trans h2) (by decide)
    | biasOut h1 h2 => exact absurd (hk.symm.trans h2) (by decide)
    | biasZero h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
    | biasDrawn h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
    | input h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
    | square h1 h2 h3 => exact absurd (hk.symm.trans h3) (by decide)
    | readout h => exact (h.absurd hro hmr).elim
    | norm h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 =>
      rename_i D' t' xe' pe' e' i0' ms'
      obtain rfl : t = t' := (List.cons.inj (hxi.symm.trans h3)).1
      have hxe' : xe' = xe := Option.some.inj ((h5.symm.trans (hi.fw ▸ hxe)))
      subst hxe'
      have hfn' := find?_prefix hi.le.norms h7
      obtain ⟨rfl, rfl, rfl⟩ : x.out = o ∧ i0' = i0 ∧ pe' = pe := by
        have h := Option.some.inj (hfn'.symm.trans hfn)
        simp only [Prod.mk.injEq] at h
        exact h
      obtain rfl : D' = D := Option.some.inj (h2.symm.trans hD)
      exact ⟨h4, h5, h7, h12, h13, ms', e', h8, h9, h10⟩
  have hmomS : MomAt s.prog.instrs i0 ms := hmom.prefix hi.le.instrs
  have hbd := hi.bwBelow x.out d (lookup_mem hd)
  obtain ⟨hEb, hsc⟩ := DTerm.bw_below (hxb.mono le_rfl le_rfl fun h => by cases h)
    (hpb.mono le_rfl le_rfl fun h => by cases h) D i0 Ef ms d s.prog.instrs.length e nb le_rfl htr
    (hmomS.len_le hms |>.trans (le_refl _)) hbd hb
  refine hi.step_add hnd hf hro hmr hr hx hxi hmade ⟨xe, hxeF⟩ hd (le_withMoments s nb) rfl rfl rfl ?_ rfl rfl ?_
    (by simpa [State.withMoments] using hEb) (fun p d _ hl => absurd (hk.symm.trans hl) (by decide))
    (Or.inr (Or.inr (Or.inr hk)))
  · intro Ev hM i
    have hb' : ((s.withMoments nb).addBw t e).bw.lookup x.out = some d := by
      rw [addBw_lookup_ne _ (out_ne_of_made hnd hmade hx le_rfl)]
      exact hd
    have hN := hM.norm
    rw [addBw_prog] at hN
    have key := DTerm.bw_eval hN xe pe D i0 Ef ms d s.prog.instrs.length e nb htr
      (hmomS.prefix (List.prefix_append _ _)) hb (momAt_append _ _) i
    have hF : ∀ l, valF ((s.withMoments nb).addBw t e) Ev t l = Ev l xe := fun l => by
      simp [valF, addBw_fw, State.withMoments, hxe]
    have hB : ∀ l, valB ((s.withMoments nb).addBw t e) Ev x.out l = Ev l d := fun l => by simp [valB, hb']
    have hnS : ((s.withMoments nb).addBw t e).norms = s.norms := addBw_norms _ _ _
    unfold vjpAt
    simp +decide only [hk, ↓reduceIte]
    simp only [hD, hnS, hfn, hF, hB]
    exact key
  · intro k h1 h2
    have hk2 : k < s.prog.instrs.length + nb.length := by simpa [State.withMoments] using h2
    by_cases hlt : k < s.prog.instrs.length
    · obtain ⟨i, hi', hok⟩ := hi.binstrs k h1 hlt
      refine ⟨i, ?_, hok⟩
      show (s.prog.instrs ++ nb.map Instr.moment)[k]? = some i
      rw [List.getElem?_append_left hlt]
      exact hi'
    · obtain ⟨k', hkk⟩ : ∃ k', k = s.prog.instrs.length + k' := ⟨k - s.prog.instrs.length, by omega⟩
      obtain ⟨e', he'⟩ : ∃ e', nb[k']? = some e' := ⟨_, List.getElem?_eq_getElem (by omega)⟩
      refine ⟨Instr.moment e', ?_, ?_, fun h => absurd h (by simp [Instr.moment])⟩
      · show (s.prog.instrs ++ nb.map Instr.moment)[k]? = _
        rw [hkk, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]
        simp [he']
      · show e'.Below k sF.prog.vecs.length true
        rw [hkk]
        exact hsc k' _ he'

theorem InvB.step {c : Cert} {W : Wts n} {sF s s' : State} {r : ℕ} {t0 : String} {m N : ℕ}
    (hnd : (c.ops.map (·.out)).Nodup) (hf : InvF c N sF) (hro : sF.readout = some (r, t0))
    (hi : InvB c W sF r t0 (m + 1) s) (hmr : m < r) (hr : r < N) {x : GOp} (hx : c.ops[m]? = some x)
    (ho : BwdOut c x s s') : InvB c W sF r t0 m s' := by
  cases ho with
  | none h =>
    exact hi.step_same hmr hx (fun _ _ _ => h) (fun _ _ _ ⟨d, hd⟩ => by simp [h] at hd)
      (fun _ d _ _ _ hd => by simp [h] at hd)
  | act h1 h2 h3 h4 h5 => exact hi.step_act hnd hf hro hmr hr hx h1 h2 h3 h4 h5
  | bias h1 h2 h3 => exact hi.step_bias hnd hf hro hmr hr hx h1 h2 h3
  | skip h1 h2 h3 hn h4 h5 h6 =>
    have hunp : ∀ t, x.ins = [t] → produced c t = false := by
      intro t ht
      cases hf.done m x (by omega) hx with
      | act k1 k2 k3 k4 k5 k6 => exact absurd k2 h2
      | biasOut k1 k2 k3 => exact absurd k2 h3
      | biasZero k1 k2 k3 k4 k5 k6 k7 => exact absurd k3 h3
      | biasDrawn k1 k2 k3 k4 k5 k6 k7 k8 k9 k10 => exact absurd k3 h3
      | input k1 k2 k3 k4 k5 k6 k7 k8 k9 k10 =>
        obtain rfl : t = _ := (List.cons.inj (ht.symm.trans k2)).1
        exact k6
      | square k1 k2 k3 k4 k5 k6 k7 k8 k9 k10 k11 k12 =>
        rw [h5] at k4
        have := Except.ok.inj k4
        simp [this] at h6
      | readout h => exact (h.absurd hro hmr).elim
      | norm k1 _ _ _ _ _ _ _ _ _ _ _ _ => exact absurd k1 hn
    refine hi.step_same hmr hx (fun t ⟨e, he⟩ hxi => ?_) (fun t hxi hp _ => ?_)
      fun _ _ _ _ hpin _ => ?_
    · obtain ⟨e', he'⟩ := hi.keys t e (lookup_mem he)
      have := hf.produced he'
      rw [hunp t hxi] at this
      cases this
    · rw [hunp t hxi] at hp
      cases hp
    · rw [h5] at hpin
      have := Except.ok.inj hpin
      simp [this] at h6
  | transpose h1 h2 h3 hn h4 h5 h6 => exact hi.step_transpose hnd hf hro hmr hr hx h1 h2 h3 hn h4 h5 h6
  | norm h1 h2 h3 h4 h5 h6 h7 => exact hi.step_norm hnd hf hro hmr hr hx h1 h2 h3 h4 h5 h6 h7

/-! ### The backward pass and `compile` -/

/-- The rows `backwardPass` ends with: the forward rows, then the gradient rows. -/
def rowsOf (s : State) : List Row :=
  s.fw.map (fun (t, e) => Row.mk t false e) ++ s.bw.map fun (t, e) => Row.mk t true e

theorem backwardPass_wp (c : Cert) (hnd : (c.ops.map (·.out)).Nodup) {r : ℕ} {input : String} {sF : State}
    (hf : InvF c c.ops.length sF) (hro : sF.readout = some (r, input)) :
    Wp (backwardPass c r input) (fun _ s' => ∃ s, (∀ {n : ℕ} (W : Wts n), InvB c W sF r input 0 s) ∧
      s' = { s with prog.rows := rowsOf s }) sF := by
  obtain ⟨g, hg, hr, hrd⟩ := hf.readout r input hro
  have hfwin : Made c r input ∧ ∃ e, sF.fw.lookup input = some e := by
    obtain ⟨p, t, e, -, -, -, -, -, -, h7, h8, -, h10, -⟩ := hrd
    rw [hro] at h10
    obtain ⟨-, rfl⟩ := Prod.mk.inj (Option.some.inj h10)
    exact ⟨h7, e, h8⟩
  have hrl : r ≤ c.ops.length := hr.le
  unfold backwardPass
  simp only [wp_bind, wp_modify, wp_get]
  set s1 : State := { sF with prog.forward := sF.prog.instrs.length } with hs1
  have hle1 : Le sF s1 := ⟨List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, List.prefix_refl _,
    List.prefix_refl _, List.prefix_refl _, List.prefix_refl _, fun _ h => ⟨h, rfl, rfl⟩⟩
  have hbw1 : s1.bw = [] := hf.bw
  rw [wp_addBw]
  have h0 : ∀ {n : ℕ} (W : Wts n), InvB c W sF r input r (s1.addBw input (.mul (.c sF.prog.scale) .seed)) := by
    intro n W
    refine ⟨hle1.trans (le_addBw _ _ _), by rw [addBw_fw], ?_, ?_, ?_, ?_, by rw [addBw_prog], by rw [addBw_prog],
      ?_, ?_, ?_, ?_, ?_⟩
    · intro u e h
      rcases addBw_mem h with h | ⟨-, d, h, -⟩ | ⟨hu, -⟩
      · rw [hbw1] at h
        cases h
      · rw [hbw1] at h
        cases h
      · rw [hu]
        exact hfwin.2
    · exact ⟨_, addBw_lookup_same_none _ (by rw [hbw1] <;> rfl)⟩
    · intro x hx
      rw [List.drop_eq_nil_of_le (by simp)] at hx
      cases hx
    · intro Ev hM t d hd i
      obtain ⟨ht, hd'⟩ : t = input ∧ d = .mul (.c sF.prog.scale) .seed := by
        rcases addBw_mem (lookup_mem hd) with h | ⟨-, d, h, -⟩ | ⟨ht, hd'⟩
        · rw [hbw1] at h
          cases h
        · rw [hbw1] at h
          cases h
        · exact ⟨ht, hd'⟩
      rw [ht, hd']
      simp [List.drop_eq_nil_of_le]
    · intro u e h
      rcases addBw_mem h with h | ⟨-, d, h, -⟩ | ⟨hu, -⟩
      · rw [hbw1] at h
        cases h
      · rw [hbw1] at h
        cases h
      · rw [hu]
        exact hfwin.1
    · intro u e h
      rcases addBw_mem h with h | ⟨-, d, h, -⟩ | ⟨-, hx⟩
      · rw [hbw1] at h
        cases h
      · rw [hbw1] at h
        cases h
      · rw [hx]
        exact ⟨trivial, rfl⟩
    · intro k h1 h2
      simp [addBw_prog, hs1] at h2
      omega
    · intro x hx
      rw [List.drop_eq_nil_of_le (by simp)] at hx
      cases hx
    · intro t d hd _
      obtain ⟨ht, hd'⟩ : t = input ∧ d = .mul (.c sF.prog.scale) .seed := by
        rcases addBw_mem (lookup_mem hd) with h | ⟨-, d, h, -⟩ | ⟨ht, hd'⟩
        · rw [hbw1] at h
          cases h
        · rw [hbw1] at h
          cases h
        · exact ⟨ht, hd'⟩
      exact Or.inl ⟨ht, hd', fun k x hk1 hk2 => absurd hk2 (by omega)⟩
  refine Wp.mono (wp_forIn ((c.ops.take r).reverse) _
    (fun done s' => ∀ {n : ℕ} (W : Wts n), InvB c W sF r input (r - done.length) s') _
    (fun W => by simpa using h0 W) ?_) ?_
  swap
  · intro _ s' h
    simp only [wp_set]
    refine ⟨s', fun W => ?_, rfl⟩
    have := h W
    simpa [hrl] using this
  intro done x rest s' hl hi
  have hlen : done.length < r := by
    have := congrArg List.length hl
    simp [hrl] at this
    omega
  have hx : c.ops[r - 1 - done.length]? = some x := by
    have : ((c.ops.take r).reverse)[done.length]? = some x := by
      rw [← hl]
      simp
    rw [List.getElem?_reverse (by
      simp
      omega)] at this
    rw [List.getElem?_eq_getElem (show r - 1 - done.length < c.ops.length by omega)]
    simpa [List.getElem?_take, hrl, show r - 1 - done.length < r by omega] using this
  simp only [wp_bind, wp_pure]
  refine (backward_wp c x s').mono fun _ s'' ho => ⟨trivial, fun {n} W => ?_⟩
  have h1 : r - done.length = (r - 1 - done.length) + 1 := by omega
  have h2 : r - (done ++ [x]).length = r - 1 - done.length := by
    simp
    omega
  rw [h2]
  rw [h1] at hi
  exact InvB.step hnd hf hro (hi W) (by omega) hr hx ho

/-- Every loss op is the readout (op `r`) or reads its output. -/
def LossAt (c : Cert) (r : ℕ) : Prop :=
  ∀ j x, c.ops[j]? = some x → x.loss = true → j = r ∨ ∃ g₀, c.ops[r]? = some g₀ ∧ x.ins = [g₀.out]

theorem go_wp (c : Cert) (hnd : (c.ops.map (·.out)).Nodup) (hsp : (c.ops.filterMap (·.param)).Nodup) :
    Wp (compile.go c) (fun _ s' =>
    ∃ sF r input s, InvF c c.ops.length sF ∧ sF.readout = some (r, input) ∧ (∀ g ∈ c.ops, Guarded g) ∧
      LossAt c r ∧ (∀ {n : ℕ} (W : Wts n), InvB c W sF r input 0 s) ∧ s' = { s with prog.rows := rowsOf s }) {} := by
  unfold compile.go
  rw [wp_bind]
  refine (forwardPass_wp c hnd hsp).mono fun _ sF ⟨hf, hgd⟩ => ?_
  simp only [wp_bind, wp_get]
  cases hro : sF.readout with
  | none => exact wp_throw _ _ _
  | some ri =>
    obtain ⟨r, input⟩ := ri
    simp only [wp_bind, wp_ite, wp_throw]
    refine ⟨fun _ => trivial, fun hall => ?_⟩
    have hloss : LossAt c r := by
      intro j x hx hl
      obtain ⟨g₀, hg₀, -⟩ := hf.readout r input hro
      simp only [Bool.not_eq_true', Bool.not_eq_false] at hall
      have hmem : j ∈ (c.ops.zipIdx.filter (·.1.loss)).map (·.2) :=
        List.mem_map.2 ⟨(x, j), List.mem_filter.2 ⟨List.mem_zipIdx_iff_getElem?.2 hx, by simpa using hl⟩, rfl⟩
      have := List.all_eq_true.1 hall j hmem
      simp only [Bool.or_eq_true, beq_iff_eq, hx, Option.any_some, hg₀, Option.map_some, Option.getD_some,
        beq_iff_eq] at this
      exact this.imp id fun h => ⟨g₀, hg₀, h⟩
    exact (backwardPass_wp c hnd hf hro).mono fun _ s' ⟨s, hs, he⟩ => ⟨sF, r, input, s, hf, hro, hgd, hloss, hs, he⟩

theorem compile_spec {c : Cert} {p : Prog} (hc : compile c = .ok p) :
    (c.ops.map (·.out)).Nodup ∧ (c.ops.filterMap (·.param)).Nodup ∧ ∃ sF r input s, InvF c c.ops.length sF ∧ sF.readout = some (r, input) ∧
      (∀ g ∈ c.ops, Guarded g) ∧ LossAt c r ∧ (∀ {n : ℕ} (W : Wts n), InvB c W sF r input 0 s) ∧
      p = { s.prog with rows := rowsOf s } := by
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
  by_cases h3' : offSummary c = true
  · simp [h1, h2, h3, h3'] at hc
    cases hc
  by_cases h4 : sharedParam c = true
  · simp [h1, h2, h3, h3', h4] at hc
    cases hc
  have hnd : (c.ops.map (·.out)).Nodup := by simpa using h2
  refine ⟨hnd, by simpa [sharedParam] using h4, ?_⟩
  simp only [h1, h2, h3, h3', h4] at hc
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
    obtain ⟨sF, r, input, s, hf, hro, hgd, hloss, hs, he⟩ := go_wp c hnd (by simpa [sharedParam] using h4) _ _ hr
    exact ⟨sF, r, input, s, hf, hro, hgd, hloss, hs, by rw [he]⟩

end TensorEngine.Core.Netsor
