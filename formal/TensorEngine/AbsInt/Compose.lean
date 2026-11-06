/- The composition theorem at init. A tensor's abstract value is a certificate or UNKNOWN (`Except String Cert`,
   the reason); a node's transfer is the engine's forward rule (`forwardNode`, the generated rules) with explicit
   constants, UNKNOWN when an input is, a fact the node needs of them is missing (`Node.missingFact`) or the rule
   fails, so the run continues past it. Soundness is the generic induction `graph_soundV`; `propagateV_sim` ties the
   exponents to the engine's `propagate`. -/
import TensorEngine.AbsInt.Node
import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic
import TensorEngine.Proofs.RuleCheck.Graph

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory

section generic

variable {V W : Type}

theorem propagateV_prefix : ∀ (nodes : List (VNode V)) (env final : List V), propagateV env nodes = some final →
    env <+: final := by
  intro nodes
  induction nodes with
  | nil => intro env final h; simp only [propagateV, Option.some.injEq] at h; subst h; exact List.prefix_refl _
  | cons node nodes ih =>
    intro env final h
    simp only [propagateV, Option.bind_eq_bind] at h
    cases hvs : node.inputs.mapM (env[·]?) with
    | none => simp [hvs] at h
    | some vs =>
      cases hv : node.rule vs with
      | none => simp [hvs, hv] at h
      | some v =>
        simp only [hvs, hv, Option.bind_some] at h
        exact (List.prefix_append env [v]).trans (ih _ final h)

theorem mapM_getElem_sim (R : V → W → Prop) {env : List V} {envW : List W} (henv : List.Forall₂ R env envW) :
    ∀ (ins : List ℕ) (vs : List V), ins.mapM (env[·]?) = some vs →
      ∃ ws, ins.mapM (envW[·]?) = some ws ∧ List.Forall₂ R vs ws := by
  intro ins
  induction ins with
  | nil => intro vs h; simp at h; subst h; exact ⟨[], rfl, List.Forall₂.nil⟩
  | cons i ins ih =>
    intro vs h
    simp only [List.mapM_cons, Option.bind_eq_bind] at h
    cases hi : env[i]? with
    | none => simp [hi] at h
    | some v =>
      cases hrest : ins.mapM (env[·]?) with
      | none => simp [hi, hrest] at h
      | some vs' =>
        simp [hi, hrest] at h
        subst h
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.mp hi
        obtain ⟨ws, hws, hR⟩ := ih vs' hrest
        have hlt' : i < envW.length := henv.length_eq ▸ hlt
        refine ⟨envW[i] :: ws, by simp [List.mapM_cons, List.getElem?_eq_getElem hlt', hws],
          List.Forall₂.cons ?_ hR⟩
        simpa using henv.get hlt hlt'

/-- **Simulation.** A run whose every value is related by `R` to some value (e.g. known) is matched by a run of
    nodes that, on related inputs, compute a related value wherever the first does so. -/
theorem propagateV_sim (R : V → W → Prop) :
    ∀ (nodes : List (VNode V)) (nodes' : List (VNode W)) (env final : List V) (envW : List W),
      List.Forall₂ (fun n n' => n'.inputs = n.inputs ∧ ∀ vs ws v, List.Forall₂ R vs ws → n.rule vs = some v →
        (∃ w, R v w) → ∃ w, n'.rule ws = some w ∧ R v w) nodes nodes' →
      propagateV env nodes = some final → (∀ v ∈ final, ∃ w, R v w) → List.Forall₂ R env envW →
      ∃ finalW, propagateV envW nodes' = some finalW ∧ List.Forall₂ R final finalW := by
  intro nodes nodes' env final envW hn
  induction hn generalizing env envW with
  | nil =>
    intro h _ henv
    simp only [propagateV, Option.some.injEq] at h
    subst h
    exact ⟨envW, rfl, henv⟩
  | @cons n n' _ _ hnn _ ih =>
    intro h hk henv
    obtain ⟨hin, hrule⟩ := hnn
    have hfin := h
    simp only [propagateV, Option.bind_eq_bind] at h
    cases hvs : n.inputs.mapM (env[·]?) with
    | none => simp [hvs] at h
    | some vs =>
      cases hv : n.rule vs with
      | none => simp [hvs, hv] at h
      | some v =>
        simp only [hvs, hv, Option.bind_some] at h
        have hvk : ∃ w, R v w := hk v ((propagateV_prefix _ _ final h).subset (by simp))
        obtain ⟨ws, hws, hR⟩ := mapM_getElem_sim R henv n.inputs vs hvs
        obtain ⟨w, hw, hvw⟩ := hrule vs ws v hR hv hvk
        obtain ⟨finalW, hW, hF⟩ := ih (env ++ [v]) (envW ++ [w]) h hk
          (List.rel_append henv (List.Forall₂.cons hvw List.Forall₂.nil))
        refine ⟨finalW, ?_, hF⟩
        simp only [propagateV, Option.bind_eq_bind, hin, hws, hw, Option.bind_some, hW]

/-- **An ok transfer's exponent is the rule's.** If each node giving a certificate `c` read known inputs `cs` on which
    its rule gives `val c`, a run with no UNKNOWN value is matched by the rules' run on the inputs' `val`. -/
theorem propagateV_known {C : Type} (val : C → W) (nodes : List (VNode (Except String C))) (rules : List (VNode W))
    (hn : List.Forall₂ (fun n n' => n'.inputs = n.inputs ∧ ∀ vs c, n.rule vs = some (.ok c) →
      ∃ cs : List C, vs = cs.map .ok ∧ n'.rule (cs.map val) = some (val c)) nodes rules)
    (env : List C) (final : List (Except String C)) (h : propagateV (env.map .ok) nodes = some final)
    (hknown : ∀ v ∈ final, ∃ c, v = .ok c) :
    ∃ vals, propagateV (env.map val) rules = some vals ∧
      List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ val c = e) final vals := by
  let R := fun (v : Except String C) (e : W) => ∃ c, v = .ok c ∧ val c = e
  have hsim : List.Forall₂ (fun n n' => n'.inputs = n.inputs ∧ ∀ vs ws v, List.Forall₂ R vs ws → n.rule vs = some v →
      (∃ w, R v w) → ∃ w, n'.rule ws = some w ∧ R v w) nodes rules := by
    refine List.Forall₂.imp (fun n n' (hnn : n'.inputs = n.inputs ∧ ∀ vs c, n.rule vs = some (.ok c) →
      ∃ cs : List C, vs = cs.map .ok ∧ n'.rule (cs.map val) = some (val c)) =>
        ⟨hnn.1, fun vs ws v hR hv hvk => ?_⟩) hn
    obtain ⟨_, c, rfl, -⟩ := hvk
    obtain ⟨cs, rfl, hc⟩ := hnn.2 vs c hv
    rw [List.forall₂_map_left_iff] at hR
    have hws : ws = cs.map val := by
      clear hc hv
      induction hR with
      | nil => rfl
      | cons h _ ih => obtain ⟨_, h1, h2⟩ := h; cases h1; simp [h2, ih]
    exact ⟨val c, by rw [hws]; exact hc, c, rfl, rfl⟩
  refine propagateV_sim R nodes rules _ final _ hsim h (fun v hv => ?_) ?_
  · obtain ⟨c, hc⟩ := hknown v hv
    exact ⟨val c, c, hc, rfl⟩
  · rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    exact List.forall₂_same.mpr fun c _ => ⟨c, rfl, rfl⟩

end generic

theorem propagate_eq_propagateV : ∀ (nodes : List GNode) (env : List Exp),
    propagate env nodes = propagateV env (nodes.map fun g => ⟨g.inputs, g.rule⟩) := by
  intro nodes
  induction nodes with
  | nil => intro env; rfl
  | cons g nodes ih =>
    intro env
    simp only [propagate, propagateV, List.map_cons, ih]

/-- Known values pass `mapM id` unchanged. -/
theorem mapM_ok_map {α : Type} (cs : List α) : (cs.map Except.ok).mapM id = (.ok cs : Except String _) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.map_cons, List.mapM_cons, ih]
    rfl

theorem mapM_ok_eq {α : Type} {vs : List (Except String α)} {cs : List α} (h : vs.mapM id = .ok cs) :
    vs = cs.map .ok := by
  induction vs generalizing cs with
  | nil => simp only [List.mapM_nil] at h; cases h; rfl
  | cons v vs ih =>
    cases v with
    | error m => simp [List.mapM_cons] at h; cases h
    | ok c =>
      cases hr : vs.mapM id with
      | error m => simp [List.mapM_cons, hr] at h; cases h
      | ok cs' =>
        simp [List.mapM_cons, hr] at h
        cases h
        simp [ih hr]

variable {Ω : Type*}

/-- The engine's forward rule for the node (`forwardNode`, the generated rules). -/
def Node.rule (n : Node Ω) : GNode := forwardNode n.op.op n.op.inputs n.op.p n.op.ctx

/-- The op's sources from its inputs' (`ds`): its own draws and theirs (`none` if any is not tracked). -/
def _root_.TensorEngine.Rules.FOp.deps (o : FOp) (ds : List (Option (List String))) : Option (List String) := do
  let own ← o.src
  let ds ← ds.mapM id
  pure (own ++ ds.flatten).eraseDups

/-- Each of the op's own draws is fresh: every input's sources (`ds`) are tracked and none of them is that draw. -/
def _root_.TensorEngine.Rules.FOp.fresh (o : FOp) (ds : List (Option (List String))) : Bool :=
  (o.src.getD []).all fun p => ds.all fun d => d.any fun D => !D.contains p

/-- The node's sources from its inputs' certificates. -/
def Node.deps (n : Node Ω) (cs : List Cert) : Option (List String) := n.op.deps (cs.map (·.deps))

/-- Whether the node's own draws are fresh against its inputs' certificates. -/
def Node.fresh (n : Node Ω) (cs : List Cert) : Bool := n.op.fresh (cs.map (·.deps))

/-- The sources of a graph's tensors (the inputs' `env` first), op by op. -/
def depsRun (env : List (Option (List String))) (ops : List FOp) : Option (List (Option (List String))) :=
  propagateV env (ops.map fun o => ⟨o.inputs, fun ds => some (o.deps ds)⟩)

/-- A one-input node's sources: its own and the input's. -/
theorem Node.deps_one {n : Node Ω} {c : Cert} {L D : List String} (hs : n.op.src = some L) (hc : c.deps = some D) :
    n.deps [c] = some (L ++ D).eraseDups := by
  simp [Node.deps, FOp.deps, hs, hc]

/-- Every input's sources, when `mapM` tracks them all. -/
theorem mapM_deps_mem : ∀ {cs : List Cert} {ds : List (List String)}, cs.mapM (·.deps) = some ds →
    ∀ c ∈ cs, ∃ D, c.deps = some D ∧ D ∈ ds
  | [], _, _, c, hc => by simp at hc
  | c0 :: cs, ds, h, c, hc => by
    cases h0 : c0.deps with
    | none => simp [List.mapM_cons, h0] at h
    | some D0 =>
      cases h1 : cs.mapM (·.deps) with
      | none => simp [List.mapM_cons, h0, h1] at h
      | some ds' =>
        simp only [List.mapM_cons, h0, h1, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
          Option.some.injEq] at h
        subst h
        rcases List.mem_cons.mp hc with rfl | hc
        · exact ⟨D0, h0, List.mem_cons_self ..⟩
        · obtain ⟨D, hD, hm⟩ := mapM_deps_mem h1 c hc
          exact ⟨D, hD, List.mem_cons_of_mem _ hm⟩

/-- A node's tracked sources contain each input's, all tracked. -/
theorem Node.deps_sub {n : Node Ω} {cs : List Cert} {X : List String} (h : n.deps cs = some X) :
    ∀ c ∈ cs, ∃ D, c.deps = some D ∧ ∀ l ∈ D, l ∈ X := by
  cases hs : n.op.src with
  | none => simp [Node.deps, FOp.deps, hs] at h
  | some L =>
    cases hd : cs.mapM (·.deps) with
    | none => simp [Node.deps, FOp.deps, hs, hd] at h
    | some ds =>
      simp only [Node.deps, FOp.deps, hs, List.mapM_map, CompTriple.comp_eq, hd, Option.bind_eq_bind,
        Option.bind_some, Option.pure_def, Option.some.injEq] at h
      intro c hc
      obtain ⟨D, hD, hm⟩ := mapM_deps_mem hd c hc
      exact ⟨D, hD, fun l hl => h ▸ List.mem_eraseDups.mpr
        (List.mem_append_right _ (List.mem_flatten.mpr ⟨D, hm, hl⟩))⟩

/-- The node's certificate from known inputs with fresh own draws: the engine's exponent, the node's constants and
    law fact, its and its inputs' stated assumptions, and sources. -/
def Node.certify (n : Node Ω) (cs : List Cert) : Option Cert :=
  if n.fresh cs then (n.rule.rule (cs.map (·.exp))).map fun e =>
    Cert.of e (n.κ cs) (n.stated ++ cs.flatMap (·.stated)).eraseDups (n.law cs) (n.deps cs)
  else none

/-- The node's transfer: UNKNOWN (with the reason) if an input is, a fact it needs of them is missing, or its rule
    fails. -/
def Node.transfer (n : Node Ω) (vs : List (Except String Cert)) : Except String Cert := do
  let cs ← vs.mapM id
  if let some m := n.missingFact cs then throw m
  match n.certify cs with
  | some c => pure c
  | none => throw s!"{n.op.op.kind}: the forward rule fails or an own draw is not fresh"

theorem Node.transfer_ok {n : Node Ω} {vs : List (Except String Cert)} {c : Cert} (h : n.transfer vs = .ok c) :
    ∃ cs, vs = cs.map .ok ∧ n.missingFact cs = none ∧ n.certify cs = some c := by
  unfold Node.transfer at h
  cases hcs : vs.mapM id with
  | error m => simp [hcs, bind, Except.bind] at h
  | ok cs =>
    refine ⟨cs, mapM_ok_eq hcs, ?_⟩
    cases hm : n.missingFact cs <;> cases hc : n.certify cs <;>
      simp [hcs, hm, hc, bind, Except.bind, pure, Except.pure, throw, throwThe, MonadExceptOf.throw] at h ⊢
    exact h

/-- On known inputs with no fact missing, the transfer is the certificate. -/
theorem Node.transfer_of_certify {n : Node Ω} {cs : List Cert} {c : Cert} (hm : n.missingFact cs = none)
    (h : n.certify cs = some c) : n.transfer (cs.map .ok) = .ok c := by
  unfold Node.transfer
  rw [mapM_ok_map]
  show (if let some m := n.missingFact cs then throw m else
    match n.certify cs with | some c => pure c | none => _) = _
  rw [hm, h]
  rfl

/-- The abstract values of a graph's tensors (the known inputs `env` first). -/
def certRun (env : List Cert) (nodes : List (Node Ω)) : Option (List (Except String Cert)) :=
  propagateV (env.map .ok) (nodes.map fun n => ⟨n.op.inputs, fun vs => some (n.transfer vs)⟩)

/-- **The sources run is the certificates'.** Wherever the run gives a certificate, its sources are `depsRun`'s on the
    ops alone, from the inputs' sources. -/
theorem absint_deps_run {env : List Cert} {nodes : List (Node Ω)} {final : List (Except String Cert)}
    (h : certRun env nodes = some final) :
    ∃ ds, depsRun (env.map (·.deps)) (nodes.map (·.op)) = some ds ∧
      List.Forall₂ (fun v d => ∀ c, v = .ok c → c.deps = d) final ds := by
  let R := fun (v : Except String Cert) (d : Option (List String)) => ∀ c, v = .ok c → c.deps = d
  have hcs : ∀ {cs : List Cert} {ws}, List.Forall₂ R (cs.map .ok) ws → ws = cs.map (·.deps) := by
    intro cs ws hR
    rw [List.forall₂_map_left_iff] at hR
    induction hR with
    | nil => rfl
    | cons h _ ih => simp [h _ rfl, ih]
  refine propagateV_sim R _ _ _ final _ ?_ h (fun v _ => ?_) ?_
  · rw [List.forall₂_map_left_iff, List.map_map, List.forall₂_map_right_iff]
    refine List.forall₂_same.mpr fun n _ => ⟨rfl, fun vs ws v hR hv _ => ⟨_, rfl, fun c hc => ?_⟩⟩
    obtain ⟨cs, rfl, -, hcert⟩ := Node.transfer_ok ((Option.some.inj hv).trans hc)
    rw [hcs hR]
    unfold Node.certify at hcert
    split at hcert
    · obtain ⟨e, -, rfl⟩ := Option.map_eq_some_iff.mp hcert
      rfl
    · simp at hcert
  · cases v with
    | ok c => exact ⟨c.deps, fun c' h => by cases h; rfl⟩
    | error m => exact ⟨none, fun c h => by cases h⟩
  · rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    exact List.forall₂_same.mpr fun c _ c' h => by cases h; rfl

variable [MeasurableSpace Ω] (A : Finset String) (r : String → ℝ) (asm : String → Prop)
  (S : String → ℝ → MeasurableSpace Ω)

/-- Local soundness, on the node's own data only: on inputs within certificates `cs` (all components) with no needed
    fact missing, the executed op's output (of size `outDim`) is within the node's certificate. -/
def Node.LocalSound (μ : Measure Ω) (n : Node Ω) (ins : Inputs Ω) (outDim : ℝ → ℕ) : Prop :=
  ∀ cs c, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
    n.missingFact cs = none → n.certify cs = some c →
      ConcF A r asm S μ outDim (fun N ω => n.exec N ω (ins.vals.map (· N ω))) c

/-- The output's entries are a measurable function of the inputs' (`ins`: sizes and entries): measurable for every
    σ-algebra all the inputs' are. -/
def OutMeas (ins : List ((ℝ → ℕ) × (ℝ → Ω → ℕ → ℝ))) (od : ℝ → ℕ) (out : ℝ → Ω → ℕ → ℝ) : Prop :=
  ∀ (N : ℝ) (m : MeasurableSpace Ω), (∀ t ∈ ins, Measurable[m] fun ω (j : Fin (t.1 N)) => t.2 N ω j) →
    Measurable[m] fun ω (j : Fin (od N)) => out N ω j

variable {A r asm S}

omit [MeasurableSpace Ω] in
/-- `OutMeas` of one input. -/
theorem outMeas_one {d od : ℝ → ℕ} {x out : ℝ → Ω → ℕ → ℝ}
    (h : ∀ (N : ℝ) (m : MeasurableSpace Ω), Measurable[m] (fun ω (j : Fin (d N)) => x N ω j) →
      Measurable[m] fun ω (j : Fin (od N)) => out N ω j) : OutMeas [(d, x)] od out :=
  fun N m hx => h N m (hx _ (List.mem_singleton_self _))

omit [MeasurableSpace Ω] in
/-- Output entries that are input entries are a measurable function of them. -/
theorem outMeas_pass {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ}
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) : OutMeas [(d, v)] od w :=
  outMeas_one fun N _ hv => by
    choose! J hJ using hent N
    refine measurable_pi_iff.mpr fun i => ?_
    obtain ⟨hj, hl⟩ := hJ i i.2
    rw [show (fun ω => w N ω i) = fun ω => v N ω (J i) from funext hl]
    exact (measurable_pi_apply (⟨J i, hj⟩ : Fin (d N))).comp hv

/-- **A node computing a measurable function of its inputs** (`OutMeas`) has the non-law facts: its sources contain
    its inputs' (whatever its own draws), and its entries are measurable since theirs are. -/
theorem Node.facts_of_outMeas (n : Node Ω) {cs : List Cert} {ins : List ((ℝ → ℕ) × (ℝ → Ω → ℕ → ℝ))}
    {od : ℝ → ℕ} {out : ℝ → Ω → ℕ → ℝ} (h : OutMeas ins od out)
    (hins : List.Forall₂ (fun t c => DepsHold S t.1 t.2 c.deps ∧ VecMeas (fun _ => ‹_›) t.1 t.2) ins cs) :
    DepsHold S od out (n.deps cs) ∧ VecMeas (fun _ => ‹_›) od out := by
  have hex : ∀ t ∈ ins, ∃ c ∈ cs, DepsHold S t.1 t.2 c.deps ∧ VecMeas (fun _ => ‹_›) t.1 t.2 := by
    clear h
    induction hins with
    | nil => simp
    | cons hab _ ih =>
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · exact ⟨_, List.mem_cons_self .., hab⟩
      · obtain ⟨c, hc, hr⟩ := ih t ht
        exact ⟨c, List.mem_cons_of_mem _ hc, hr⟩
  refine ⟨?_, fun N hN => h N _ fun t ht => (hex t ht).choose_spec.2.2 N hN⟩
  cases hX : n.deps cs with
  | none => trivial
  | some X =>
    intro N hN
    refine h N _ fun t ht => ?_
    obtain ⟨c, hc, hd, -⟩ := hex t ht
    obtain ⟨D, hD, hsub⟩ := Node.deps_sub hX c hc
    rw [hD] at hd
    exact measurable_deps_mono hsub (hd N hN)

/-- **Facts of a transfer whose output entries are input entries** with the input's entry fourth moments and moment
    facts (`hlaw`), the node's sources. -/
theorem facts_pass {A : Finset String} {r : String → ℝ} {asm : String → Prop}
    {S : String → ℝ → MeasurableSpace Ω}
    {μ : Measure Ω} {n : Node Ω} {d od : ℝ → ℕ} {v w : ℝ → Ω → ℕ → ℝ} {c0 c : Cert}
        (h0 : Facts A r asm S μ d v c0)
    (hm4 : ∀ N ω, ms4 (od N) (w N ω) = ms4 (d N) (v N ω))
    (hent : ∀ N : ℝ, ∀ i < od N, ∃ j < d N, ∀ ω, w N ω i = v N ω j) (hval : val A r c.exp = val A r c0.exp)
    (hN0 : c0.N0 ≤ c.N0) (hlaw : c.law = { c0.law with rows := none }) (hst : ∀ s ∈ c0.stated, s ∈ c.stated)
    (hdeps : c.deps = n.deps [c0]) : Facts A r asm S μ od w c := by
  intro hasm
  obtain ⟨hl, hd, hm⟩ := h0 fun s hs => hasm s (hst s hs)
  rw [hdeps]
  exact ⟨by rw [hval, hlaw]; exact lawHolds_pass hm4 hent hN0 hl,
    n.facts_of_outMeas (outMeas_pass hent) (.cons ⟨hd, hm⟩ .nil)⟩

/-- A certificate's stated assumptions include those of the inputs it is built from. -/
theorem stated_sub {st l l' : List String} (h : l ⊆ l') : ∀ s ∈ l, s ∈ (st ++ l').eraseDups := fun _ hs =>
  List.mem_eraseDups.mpr (List.mem_append_right _ (h hs))

/-- The stated assumptions of a node's certificate cover each input's. -/
theorem stated_two {st : List String} {ca cb : Cert}
    (h : ∀ s ∈ (st ++ [ca, cb].flatMap (·.stated)).eraseDups, asm s) :
    (∀ s ∈ ca.stated, asm s) ∧ ∀ s ∈ cb.stated, asm s :=
  ⟨fun s hs => h s (stated_sub (fun s hs => List.mem_flatMap.mpr ⟨ca, by simp, hs⟩) s hs),
    fun s hs => h s (stated_sub (fun s hs => List.mem_flatMap.mpr ⟨cb, by simp, hs⟩) s hs)⟩

omit [MeasurableSpace Ω] in
/-- The node's own draws are among its tracked sources. -/
theorem src_sub_deps {n : Node Ω} {cs : List Cert} {X : List String} (h : n.deps cs = some X) :
    ∀ l ∈ n.op.src.getD [], l ∈ X := by
  cases hs : n.op.src with
  | none => simp
  | some L =>
    cases hd : cs.mapM (·.deps) with
    | none => simp [Node.deps, FOp.deps, hs, hd] at h
    | some ds =>
      simp only [Node.deps, FOp.deps, hs, List.mapM_map, CompTriple.comp_eq, hd, Option.bind_eq_bind,
        Option.bind_some, Option.pure_def, Option.some.injEq] at h
      intro l hl
      exact h ▸ List.mem_eraseDups.mpr (List.mem_append_left _ (by simpa using hl))

/-- A one-input node's certificate from the input's `c0` (the rule's exponent `e` for `[c0.exp]`, the own draws
    fresh against `c0`). -/
theorem certify_one {n : Node Ω} {μ : Measure Ω} {d : ℝ → ℕ} {v : ℝ → Ω → ℕ → ℝ} {ins : Inputs Ω}
    (hd : ins.dims = [d]) (hv : ins.vals = [v]) {cs : List Cert} {c : Cert}
    (hcs : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs)
    (h : n.certify cs = some c) :
    ∃ c0 e, ConcF A r asm S μ d v c0 ∧ (forwardNode n.op.op n.op.inputs n.op.p n.op.ctx).rule [c0.exp] = some e ∧
      n.fresh [c0] = true ∧
      c = Cert.of e (n.κ [c0]) (n.stated ++ c0.stated).eraseDups (n.law [c0]) (n.deps [c0]) := by
  rw [hd, hv] at hcs
  obtain ⟨c0, h0, rfl⟩ : ∃ c0, ConcF A r asm S μ d v c0 ∧ cs = [c0] := by
    simp only [List.zip_cons_cons, List.zip_nil_right] at hcs
    cases hcs with
    | cons h0 h1 => cases h1; exact ⟨_, h0, rfl⟩
  unfold Node.certify at h
  split at h
  · rename_i hf
    simp only [Node.rule, List.map_cons, List.map_nil, Option.map_eq_some_iff, List.flatMap_cons,
      List.flatMap_nil, List.append_nil] at h
    obtain ⟨e, he, rfl⟩ := h
    exact ⟨c0, e, h0, he, hf, rfl⟩
  · simp at h

/-- A two-input node's certificate from the inputs' `c1`, `c2` (as `certify_one`). -/
theorem certify_two {n : Node Ω} {μ : Measure Ω} {d1 d2 : ℝ → ℕ} {v1 v2 : ℝ → Ω → ℕ → ℝ}
    {ins : Inputs Ω}
    (hd : ins.dims = [d1, d2]) (hv : ins.vals = [v1, v2]) {cs : List Cert} {c : Cert}
    (hcs : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs)
    (h : n.certify cs = some c) :
    ∃ c1 c2 e, cs = [c1, c2] ∧ ConcF A r asm S μ d1 v1 c1 ∧ ConcF A r asm S μ d2 v2 c2 ∧
      n.rule.rule [c1.exp, c2.exp] = some e ∧
      n.fresh [c1, c2] = true ∧
      c = Cert.of e (n.κ [c1, c2]) (n.stated ++ [c1, c2].flatMap (·.stated)).eraseDups (n.law [c1, c2])
        (n.deps [c1, c2]) := by
  rw [hd, hv] at hcs
  obtain ⟨c1, c2, h1, h2, rfl⟩ : ∃ c1 c2, ConcF A r asm S μ d1 v1 c1 ∧ ConcF A r asm S μ d2 v2 c2 ∧
      cs = [c1, c2] := by
    cases hcs with
    | cons h1 h2 => cases h2 with
      | cons h3 h4 => cases h4; exact ⟨_, _, h1, h3, rfl⟩
  unfold Node.certify at h
  split at h
  · rename_i hf
    obtain ⟨e, he, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨c1, c2, e, rfl, h1, h2, he, hf, rfl⟩
  · simp at h

/-- **The engine's forward rules compose soundly at init.** For a graph executed by `X` (node k computes tensor
    `env.length + k`), each node locally sound and the inputs within their certificates: every tensor lies within its
    abstract value (explicit constants and threshold, given the stated assumptions; UNKNOWN trivially), and when no
    tensor is UNKNOWN the exponents are the engine's forward propagation. -/
theorem absint_init_sound (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω)) (env : List Cert)
    (final : List (Except String Cert)) (h : certRun env nodes = some final)
    (henv : ∀ i (hi : i < env.length), ConcF A r asm S μ (X.dim i) (X.val i) env[i])
    (hcomp : ∀ k (hk : k < nodes.length), X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec)
    (hloc : ∀ k (hk : k < nodes.length),
      nodes[k].LocalSound A r asm S μ (X.inputs nodes[k].op.inputs) (X.dim (env.length + k))) :
    (∀ i (hi : i < final.length), ConcE A r asm S μ (X.dim i) (X.val i) final[i]) ∧
      ((∀ v ∈ final, ∃ c, v = .ok c) → ∃ es, propagate (env.map (·.exp)) (nodes.map Node.rule) = some es ∧
        List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) final es) := by
  constructor
  · refine graph_soundV (fun i v => ConcE A r asm S μ (X.dim i) (X.val i) v) id _ _ final h
      (fun i hi => by simp only [List.getElem_map, ConcE]; exact henv i (by simpa using hi)) fun k hk vs v hv hvs => ?_
    simp only [List.length_map] at hk
    simp only [List.getElem_map, Option.some.injEq, List.map_id, id] at hv hvs ⊢
    subst hv
    cases ht : nodes[k].transfer vs with
    | error m => trivial
    | ok c =>
      obtain ⟨cs, rfl, hm, hc⟩ := Node.transfer_ok ht
      rw [List.forall₂_map_right_iff] at hvs
      have hout : X.val (env.length + k) = fun N ω => nodes[k].exec N ω ((X.inputs nodes[k].op.inputs).vals.map
          (· N ω)) := by
        funext N ω
        simp [hcomp k hk N ω, Net.inputs, Function.comp_def]
      simp only [ConcE, List.length_map]
      rw [hout]
      refine hloc k hk cs c ?_ hm hc
      simp only [Net.inputs, List.zip_map', List.forall₂_map_left_iff]
      exact hvs
  · intro hknown
    rw [propagate_eq_propagateV, List.map_map]
    refine propagateV_known (·.exp) _ _ ?_ env final h hknown
    rw [List.forall₂_map_left_iff, List.forall₂_map_right_iff]
    refine List.forall₂_same.mpr fun n _ => ⟨rfl, fun vs c hc => ?_⟩
    obtain ⟨cs, rfl, -, hcert⟩ := Node.transfer_ok (Option.some.inj hc)
    unfold Node.certify at hcert
    split at hcert
    · obtain ⟨e, he, rfl⟩ := Option.map_eq_some_iff.mp hcert
      exact ⟨cs, rfl, he⟩
    · simp at hcert

end TensorEngine.AbsInt
