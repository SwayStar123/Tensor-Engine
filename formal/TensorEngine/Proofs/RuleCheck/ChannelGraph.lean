/- The change channels: a graph theorem for the forward scale and the change per channel (shared / local / prop)
   together, with the model of `solve._delta_terms` (`deltaChannels`, compared with solve by the differential test),
   whose emitted terms (a random matrix rotating a shared change into the local channel) are added to the receiving
   channel.

   How `changeNode` + `propagateV` relate to `solve.evaluate` (`solve._propagate`): for an op that is not a stream op
   (`stream`, `residual`), one node is exactly one step of `_propagate`: the forward scale is `mono_max(forward)`, and
   each channel's change is `mono_max` of that channel's `_delta_terms` (`none` when empty). Differences:
   (1) stream ops: `_propagate` replaces a stream op's change by the stream's accumulated change S (one variable per
   stream, every channel's terms of every op of that stream maxed into it, in the "prop" channel), and `evaluate`
   iterates the sweep until S stops changing (at most 20 times); this model has no such variable, so a graph with
   residual streams is covered only through the stream's fixed point taken as an input (its value at the fixed
   point is a hypothesis, not computed here); (2) `_propagate` continues after a violated `require_le` (recording an
   issue), a node here fails instead, so the theorem is about evaluations without issues; (3) the training-scale
   activations the backward pass reads (max of the forward scale and the changes) are not modelled here. -/
import TensorEngine.Proofs.RuleCheck.Bridge3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### graphs over any kind of value -/

structure VNode (V : Type) where
  inputs : List Nat
  rule : List V → Option V

def propagateV {V : Type} (env : List V) : List (VNode V) → Option (List V)
  | [] => some env
  | node :: nodes => do
    let vs ← node.inputs.mapM (env[·]?)
    let v ← node.rule vs
    propagateV (env ++ [v]) nodes

def LocalSoundV {V Q : Type} (R : Q → V → Prop) (node : VNode V) (qIn : List Q) (qOut : Q) : Prop :=
  ∀ vs v, node.rule vs = some v → List.Forall₂ R qIn vs → R qOut v

theorem mapM_getElem_forall₂V {V Q : Type} (R : Q → V → Prop) (env : List V) (q : Nat → Q)
    (henv : ∀ i (hi : i < env.length), R (q i) env[i]) :
    ∀ (ins : List Nat) (vs : List V), ins.mapM (env[·]?) = some vs → List.Forall₂ R (ins.map q) vs := by
  intro ins
  induction ins with
  | nil => intro vs h; simp at h; subst h; exact List.Forall₂.nil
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
        exact List.Forall₂.cons (henv i hlt) (ih vs' hrest)

/-- **Graph soundness over any value type**: the induction of `graph_sound`, for any semantic relation R between
    real quantities and propagated values. -/
theorem graph_soundV {V Q : Type} (R : Q → V → Prop) (q : Nat → Q) :
    ∀ (nodes : List (VNode V)) (env final : List V), propagateV env nodes = some final →
      (∀ i (hi : i < env.length), R (q i) env[i]) →
      (∀ k (hk : k < nodes.length), LocalSoundV R nodes[k] (nodes[k].inputs.map q) (q (env.length + k))) →
      ∀ i (hi : i < final.length), R (q i) final[i] := by
  intro nodes
  induction nodes with
  | nil =>
    intro env final h henv _
    simp only [propagateV, Option.some.injEq] at h
    subst h
    exact henv
  | cons node nodes ih =>
    intro env final h henv hloc
    simp only [propagateV, Option.bind_eq_bind] at h
    cases hes : node.inputs.mapM (env[·]?) with
    | none => simp [hes] at h
    | some vs =>
      cases he : node.rule vs with
      | none => simp [hes, he] at h
      | some v =>
        simp only [hes, he, Option.bind_some] at h
        have hnew : R (q env.length) v := by
          have := hloc 0 (by simp)
          simp only [List.getElem_cons_zero, add_zero] at this
          exact this vs v he (mapM_getElem_forall₂V R env q henv node.inputs vs hes)
        refine ih (env ++ [v]) final h ?_ ?_
        · intro i hi
          simp only [List.length_append, List.length_singleton] at hi
          by_cases hlt : i < env.length
          · rw [List.getElem_append_left hlt]; exact henv i hlt
          · have hi' : i = env.length := by omega
            subst hi'
            simpa using hnew
        · intro k hk
          have := hloc (k + 1) (by simp; omega)
          simp only [List.getElem_cons_succ] at this
          simpa [List.length_append, Nat.add_assoc, Nat.add_comm 1 k] using this

/-! ### the forward scale and the three change channels -/

/-- A tensor's propagated forward scale and its change in the shared, local and prop channels. -/
abbrev ChangeVal := Exp × Option Exp × Option Exp × Option Exp

/-- Its real quantities: the second moment and the change's mean square per channel. -/
abbrev ChangeQ := (ℝ → ℝ) × (ℝ → ℝ) × (ℝ → ℝ) × (ℝ → ℝ)

def ChangeR (A : Finset String) (r : String → ℝ) (q : ChangeQ) (v : ChangeVal) : Prop :=
  Upper A r q.1 v.1 ∧ OptScale A r q.2.1 v.2.1 ∧ OptScale A r q.2.2.1 v.2.2.1 ∧ OptScale A r q.2.2.2 v.2.2.2

/-- One step of `solve._propagate` for an op that is not a stream op: the forward scale (`mono_max`) and each channel's
    change (`mono_max` of `_delta_terms`), failing if a rule fails or records a violated `require_le`. -/
def changeNode (op : OpInfo) (inputs : List Nat) (p : Option ParamScales) (ctx : Ctx) : VNode ChangeVal where
  inputs := inputs
  rule vs :=
    let xs := vs.map (·.1)
    match (forward op xs p ctx).run {}, (deltaChannels op xs (vs.map (·.2.1)) (vs.map (·.2.2.1))
        (vs.map (·.2.2.2)) p ctx).run {} with
    | .ok (fts, fe), .ok ((tS, tL, tP), de) =>
      if fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2) then
        (maxList fts).map fun f => (f, maxList tS, maxList tL, maxList tP)
      else none
    | _, _ => none

theorem optScale_of_upperSum (hr : ∀ a, 0 ≤ r a) {q : ℝ → ℝ} {ts : List Exp} (h : UpperSum A r q ts)
    (n : Nonneg q) : OptScale A r q (maxList ts) := by
  cases hm : maxList ts with
  | none =>
    have : ts = [] := by cases ts with
      | nil => rfl
      | cons e es => simp [maxList] at hm
    subst this
    intro N hN
    obtain ⟨C, hC⟩ := h
    have := hC N hN
    simp at this
    exact le_antisymm this (n N hN)
  | some m => exact upper_of_upperSum hr h hm

/-- What the change node of an op needs: forward local soundness (from `FwdHyp`) and the soundness of the three
    channels' terms of `deltaChannels` for the change quantities, given the inputs' scales and changes. -/
def DeltaChannelsSound (A : Finset String) (r : String → ℝ) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  ∀ vs : List ChangeVal, List.Forall₂ (ChangeR A r) qIn vs → ∀ tS tL tP de,
    (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2)) p ctx).run {}
      = .ok ((tS, tL, tP), de) →
    UpperSum A r qOut.2.1 tS ∧ UpperSum A r qOut.2.2.1 tL ∧ UpperSum A r qOut.2.2.2 tP

theorem forall₂_map_fst {qIn : List ChangeQ} {vs : List ChangeVal} (h : List.Forall₂ (ChangeR A r) qIn vs) :
    List.Forall₂ (fun q e => Upper A r q e) (qIn.map (·.1)) (vs.map (·.1)) := by
  induction h with
  | nil => exact List.Forall₂.nil
  | cons hqv _ ih => exact List.Forall₂.cons hqv.1 ih

/-- **Local soundness of a change node** from the forward per-op hypotheses and the channels' soundness. -/
theorem changeNode_localSound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List ChangeQ} {qOut : ChangeQ} (hfwd : FwdHyp A r op p ctx (qIn.map (·.1)) qOut.1)
    (hdel : DeltaChannelsSound A r op p ctx qIn qOut)
    (n : Nonneg qOut.2.1 ∧ Nonneg qOut.2.2.1 ∧ Nonneg qOut.2.2.2) (inputs : List Nat) :
    LocalSoundV (ChangeR A r) (changeNode op inputs p ctx) qIn qOut := by
  intro vs v hv hvs
  simp only [changeNode] at hv
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at hv; cases hv
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2)) p ctx).run {} with
    | error e => rw [hf, hd] at hv; cases hv
    | ok dr =>
      obtain ⟨⟨tS, tL, tP⟩, de⟩ := dr
      rw [hf, hd] at hv
      simp only at hv
      split_ifs at hv with hreq
      cases hm : maxList fts with
      | none => rw [hm] at hv; cases hv
      | some f =>
        rw [hm] at hv
        simp only [Option.map_some, Option.some.injEq] at hv
        subst hv
        simp only [Bool.and_eq_true] at hreq
        -- the forward scale, through the forward bridge
        have hnode : (forwardNode op inputs p ctx).rule (vs.map (·.1)) = some f := by
          simp only [forwardNode, hf, hreq.1, if_true, hm]
        have hF := forwardNode_localSound hr hfwd inputs (vs.map (·.1)) f hnode (forall₂_map_fst hvs)
        obtain ⟨hS, hL, hP⟩ := hdel vs hvs tS tL tP de hd
        exact ⟨hF, optScale_of_upperSum hr hS n.1, optScale_of_upperSum hr hL n.2.1, optScale_of_upperSum hr hP n.2.2⟩

/-- **The change graph**: forward scales and the three channels' changes together, op by op (no stream ops); every
    node locally sound (e.g. from `changeNode_localSound`) gives every tensor sound scales and changes. -/
theorem change_graph_sound (q : Nat → ChangeQ) (ops : List FOp) (env final : List ChangeVal)
    (h : propagateV env (ops.map fun o => changeNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), ChangeR A r (q i) env[i])
    (hloc : ∀ k (hk : k < ops.length), LocalSoundV (ChangeR A r) (changeNode ops[k].op ops[k].inputs ops[k].p
      ops[k].ctx) (ops[k].inputs.map q) (q (env.length + k))) :
    ∀ i (hi : i < final.length), ChangeR A r (q i) final[i] := by
  refine graph_soundV (ChangeR A r) q _ env final h henv fun k hk => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map]
  exact hloc k hk

/-! ### the emits: the linear map's three channels together -/

/-- The linear map's `deltaChannels` (its shared input change present): the shared channel keeps the step's action
    and the grown part's (`hidS`), the local channel its own terms plus the init part's action on the SHARED change
    that the shared call emitted (`hidL`), the prop channel its own (`hidP`); frozen parameters (no step) outside the
    shared channel. -/
theorem deltaChannels_linear_sound (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option Exp) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (hpg : propagationGain (fans op).1 (fans op).2 ctx.assumptions = pure pg)
    (x σ d : Exp) (mu gr dL dP : Option Exp) (xr : List Exp) (dr1 dr2 dr3 : List (Option Exp)) (s : Effects)
    (tS tL tP : List Exp) (s' : Effects)
    (h : (deltaChannels op (x :: xr) (some d :: dr1) (dL :: dr2) (dP :: dr3) (some ⟨some σ, mu, gr⟩) ctx).run s
      = .ok ((tS, tL, tP), s'))
    (qS qL qP qx qdS qdL qdP qmu qG s2 kk Gq P : ℝ → ℝ) (hx : Upper A r qx x) (hdS : Upper A r qdS d)
    (hdL : OptScale A r qdL dL) (hdP : OptScale A r qdP dP) (hmu : OptScale A r qmu mu) (hG : OptScale A r qG gr)
    (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg) (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qx ∧ Nonneg qdS ∧ Nonneg qdL ∧ Nonneg qdP ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧ Nonneg kk ∧
      Nonneg Gq ∧ Nonneg P) (K : ℝ)
    (hidS : ∀ N : ℝ, 1 ≤ N → qS N ≤ K * (Gq N * (kk N * qmu N * qx N) + Gq N * (kk N * qG N * qdS N)))
    (hidL : ∀ N : ℝ, 1 ≤ N → qL N ≤ K * (kk N * s2 N * P N * qdL N + Gq N * (kk N * qG N * qdL N)
      + kk N * s2 N * P N * qdS N))
    (hidP : ∀ N : ℝ, 1 ≤ N → qP N ≤ K * (kk N * s2 N * P N * qdP N + Gq N * (kk N * qG N * qdP N))) :
    UpperSum A r qS tS ∧ UpperSum A r qL tL ∧ UpperSum A r qP tP := by
  obtain ⟨nx, ndS, ndL, ndP, nmu, nG, ns2, nkk, nGq, nP⟩ := h0
  simp [deltaChannels, delta, hk, hst, hrank, hug, hf, hpg, nth, need, ctxFactor, sumOpt_some4, emit] at h
  obtain ⟨hts, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl⟩ := hts
  have nL : ∀ q : ℝ → ℝ, Nonneg q → Nonneg (fun N => kk N * s2 N * P N * q N) := fun q nq N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (nP N hN)) (nq N hN)
  have nGk : ∀ q1 q2 : ℝ → ℝ, Nonneg q1 → Nonneg q2 → Nonneg (fun N => Gq N * (kk N * q1 N * q2 N)) :=
    fun q1 q2 n1 n2 N hN => mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (n1 N hN)) (n2 N hN))
  -- the init part on a change dz: one term sigma + pg + dz + k (none if no change)
  have hR : ∀ (K' : ℝ) (dz : Option Exp) (qz : ℝ → ℝ), OptScale A r qz dz → Nonneg qz →
      UpperSum A r (fun N => max K' 0 * (kk N * s2 N * P N * qz N)) (keep [sumOpt [some σ, some pg, dz, some k]]) := by
    intro K' dz qz hz nz
    cases dz with
    | none => exact upperSum_nil fun N hN => by simp [(hz : ∀ N : ℝ, 1 ≤ N → qz N = 0) N hN]
    | some e =>
      rw [sumOpt_some4]
      exact upperSum_single (upper_of_val_eq (upper_const_mul (upper_mul (upper_mul (upper_mul hkk hs2 nkk ns2) hP
        (nonneg_mul nkk ns2) nP) (hz : Upper A r qz e) (nonneg_mul (nonneg_mul nkk ns2) nP) nz) K' (nL qz nz))
        (by simp; ring))
  have hzero : OptScale A r (fun _ => (0 : ℝ)) (none : Option Exp) := fun _ _ => rfl
  -- a frozen channel (no step) on a change dz: the grown part and the init part
  have frozen : ∀ (K' : ℝ) (dz : Option Exp) (qz qc : ℝ → ℝ), OptScale A r qz dz → Nonneg qz →
      (∀ N : ℝ, 1 ≤ N → qc N ≤ K' * (kk N * s2 N * P N * qz N + Gq N * (kk N * qG N * qz N))) →
      UpperSum A r qc (keep (List.map ((fun u => sumOpt [none, some u, some x]) ∘ fun x => x.add k) gs ++
        sumOpt [some σ, some pg, dz, some k] :: List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs)) := by
    intro K' dz qz qc hz nz hc
    have uC := upperSum_keep_map gs k gr dz Gq kk qG qz hGq hkk hG hz nGq nkk nG nz
    have uA := upperSum_keep_map gs k none (some x) Gq kk (fun _ => 0) qx hGq hkk hzero hx nGq nkk
      (fun _ _ => le_refl 0) nx
    rw [keep_append, show (sumOpt [some σ, some pg, dz, some k] ::
        List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs)
      = [sumOpt [some σ, some pg, dz, some k]] ++ List.map ((fun u => sumOpt [gr, some u, dz]) ∘ fun x => x.add k) gs
      from rfl, keep_append]
    refine upperSum_of_le (upperSum_append uA (upperSum_append (hR K' dz qz hz nz) uC (fun N _ => le_refl _))
      (fun N _ => le_refl _)) (max K' 0 + 1) (fun N hN => ?_) (fun N hN => ?_)
    · have e := hc N hN
      have a1 := nL qz nz N hN; have a2 := nGk qG qz nG nz N hN
      simp only [mul_zero, zero_mul, zero_add]
      nlinarith [le_max_left K' 0, le_max_right K' 0, mul_nonneg (le_max_right K' 0) a1]
    · have a1 := nL qz nz N hN; have a2 := nGk qG qz nG nz N hN
      simp only [mul_zero, zero_mul, zero_add]
      have := le_max_right K' 0
      positivity
  refine ⟨?_, ?_, ?_⟩
  · -- shared: the step's action and the grown part on the shared change (the init part is emitted)
    rw [keep_append, keep_cons_none]
    have uA := upperSum_keep_map gs k mu (some x) Gq kk qmu qx hGq hkk hmu hx nGq nkk nmu nx
    have uC := upperSum_keep_map gs k gr (some d) Gq kk qG qdS hGq hkk hG hdS nGq nkk nG ndS
    exact upperSum_of_le (upperSum_append uA uC (fun N _ => le_refl _)) K hidS (fun N hN =>
      add_nonneg (nGk qmu qx nmu nx N hN) (nGk qG qdS nG ndS N hN))
  · -- local: its own frozen terms, then the emitted init part on the shared change
    have own := frozen 1 dL qdL (fun N => kk N * s2 N * P N * qdL N + Gq N * (kk N * qG N * qdL N)) hdL ndL
      (fun N _ => by rw [one_mul])
    have em := hR 1 (some d) qdS hdS ndS
    rw [sumOpt_some4] at em
    refine upperSum_of_le (upperSum_append own em (fun N _ => le_refl _)) K (fun N hN => ?_) (fun N hN => ?_)
    · have := hidL N hN
      simp only [show max (1 : ℝ) 0 = 1 by norm_num, one_mul]
      linarith
    · have a1 := nL qdL ndL N hN; have a2 := nGk qG qdL nG ndL N hN; have a3 := nL qdS ndS N hN
      simp only [show max (1 : ℝ) 0 = 1 by norm_num, one_mul]
      positivity
  · exact frozen K dP qdP qP hdP ndP hidP

end TensorEngine.Rules
