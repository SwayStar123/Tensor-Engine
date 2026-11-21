/- The change channels: a graph theorem for the forward scale and the change per channel (shared / local / prop /
   prop_grown)
   together, with the model of `solve._delta_terms` (`deltaChannels`, compared with solve by the differential test),
   whose emitted terms (a random matrix rotating a shared change into the local channel, a map routing its init and
   grown parts between the propagated channels) are added to the receiving channel.

   How `changeNode` + `propagateV` relate to `solve.evaluate` (`solve._propagate`): for an op that is not a stream op
   (`stream`, `residual`), one node is exactly one step of `_propagate`: the forward scale is `mono_max(forward)`, and
   each channel's change is `mono_max` of that channel's `_delta_terms` (`none` when empty). Differences:
   (1) stream ops: `_propagate` replaces a stream op's change by the stream's accumulated change S (per stream a prop
   and a prop_grown value, every channel's terms of every op of that stream maxed into one of them), and `evaluate`
   iterates the sweep until S stops changing (at most 20 times); that is modelled in `Rules/Sweep.lean` and its
   soundness at the computed fixed point proved in `Proofs/RuleCheck/Sweep.lean`; (2) `_propagate` continues after a violated `require_le` (recording an
   issue), a node here fails instead, so the theorem is about evaluations without issues; (3) the training-scale
   activations the backward pass reads (max of the forward scale and the changes) are not modelled here. -/
import TensorEngine.Proofs.RuleCheck.BridgeGraph
import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic
import TensorEngine.Proofs.RuleCheck.PerOp5

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/- `ChangeVal` (a tensor's forward scale and its change per channel) is `Rules/Sweep.lean`'s. -/

/-- One step of `solve._propagate` for an op that is not a stream op: the forward scale (`mono_max`) and each channel's
    change (`mono_max` of `_delta_terms`), failing if a rule fails or records a violated `require_le`. -/
def changeNode (op : OpInfo) (inputs : List Nat) (p : Option ParamScales) (ctx : Ctx) : VNode ChangeVal where
  inputs := inputs
  rule vs :=
    let xs := vs.map (·.1)
    match (forward op xs p ctx).run {}, (deltaChannels op xs (vs.map (·.2.1)) (vs.map (·.2.2.1))
        (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) p ctx).run {} with
    | .ok (fts, fe), .ok ((tS, tL, tP, tG), de) =>
      if fe.requires.all (fun b => b.1.le b.2) && de.requires.all (fun b => b.1.le b.2) then
        (maxList fts).map fun f => (f, maxList tS, maxList tL, maxList tP, maxList tG)
      else none
    | _, _ => none

/-- What the change node of an op needs: forward local soundness (from `FwdHyp`) and the soundness of the four
    channels' terms of `deltaChannels` for the change quantities, given the inputs' scales and changes. -/
def DeltaChannelsSound (A : Finset String) (r : String → ℝ) (op : OpInfo) (p : Option ParamScales) (ctx : Ctx)
    (qIn : List ChangeQ) (qOut : ChangeQ) : Prop :=
  ∀ vs : List ChangeVal, List.Forall₂ (ChangeR A r) qIn vs → ∀ tS tL tP tG de,
    (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1)) (vs.map (·.2.2.2.2)) p
      ctx).run {} = .ok ((tS, tL, tP, tG), de) →
    UpperSum A r qOut.2.1 tS ∧ UpperSum A r qOut.2.2.1 tL ∧ UpperSum A r qOut.2.2.2.1 tP ∧ UpperSum A r qOut.2.2.2.2 tG

/-- **Local soundness of a change node** from the forward per-op hypotheses and the channels' soundness. -/
theorem changeNode_localSound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List ChangeQ} {qOut : ChangeQ} (hfwd : FwdHyp A r op p ctx (qIn.map (·.1)) qOut.1)
    (hdel : DeltaChannelsSound A r op p ctx qIn qOut)
    (n : Nonneg qOut.2.1 ∧ Nonneg qOut.2.2.1 ∧ Nonneg qOut.2.2.2.1 ∧ Nonneg qOut.2.2.2.2) (inputs : List Nat) :
    LocalSoundV (ChangeR A r) (changeNode op inputs p ctx) qIn qOut := by
  intro vs v hv hvs
  simp only [changeNode] at hv
  cases hf : (forward op (vs.map (·.1)) p ctx).run {} with
  | error e => rw [hf] at hv; cases hv
  | ok fr =>
    obtain ⟨fts, fe⟩ := fr
    cases hd : (deltaChannels op (vs.map (·.1)) (vs.map (·.2.1)) (vs.map (·.2.2.1)) (vs.map (·.2.2.2.1))
        (vs.map (·.2.2.2.2)) p ctx).run {} with
    | error e => rw [hf, hd] at hv; cases hv
    | ok dr =>
      obtain ⟨⟨tS, tL, tP, tG⟩, de⟩ := dr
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
        obtain ⟨hS, hL, hP, hG⟩ := hdel vs hvs tS tL tP tG de hd
        exact ⟨hF, optScale_of_upperSum hr hS n.1, optScale_of_upperSum hr hL n.2.1,
          optScale_of_upperSum hr hP n.2.2.1, optScale_of_upperSum hr hG n.2.2.2⟩

/-- **The change graph**: forward scales and the four channels' changes together, op by op (no stream ops); every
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

/-! ### the emits: the linear map's four channels together -/

theorem keep_cons (o : Option Exp) (l : List (Option Exp)) : keep (o :: l) = o.toList ++ keep l := by
  cases o <;> rfl

theorem keep_nil : keep [] = [] := rfl

/-- The init part's action on a change dz (`linearInit`, none without one): kk s2 P qz. -/
theorem upperSum_linearInit {σ pg k : Exp} {kk s2 P : ℝ → ℝ} (hkk : Upper A r kk k) (hs2 : Upper A r s2 σ)
    (hP : Upper A r P pg) (nkk : Nonneg kk) (ns2 : Nonneg s2) (nP : Nonneg P) (dz : Option Exp) (qz : ℝ → ℝ)
    (hz : OptScale A r qz dz) (nz : Nonneg qz) :
    UpperSum A r (fun N => kk N * s2 N * P N * qz N) (linearInit σ pg k dz).toList := by
  cases dz with
  | none => exact upperSum_nil fun N hN => by simp [(hz : ∀ N : ℝ, 1 ≤ N → qz N = 0) N hN]
  | some e =>
    exact upperSum_single (upper_of_val_eq (upper_mul (upper_mul (upper_mul hkk hs2 nkk ns2) hP (nonneg_mul nkk ns2)
      nP) (hz : Upper A r qz e) (nonneg_mul (nonneg_mul nkk ns2) nP) nz) (by simp [linearInit, sumOpt]; ring))

/-- The grown part's action on a change dz (`linearGrown`): Gq kk qG qz. -/
theorem upperSum_linearGrown {gs : List Exp} {k : Exp} {gr : Option Exp} {Gq kk qG : ℝ → ℝ} (hGq : UpperSum A r Gq gs)
    (hkk : Upper A r kk k) (hG : OptScale A r qG gr) (nGq : Nonneg Gq) (nkk : Nonneg kk) (nG : Nonneg qG)
    (dz : Option Exp) (qz : ℝ → ℝ) (hz : OptScale A r qz dz) (nz : Nonneg qz) :
    UpperSum A r (fun N => Gq N * (kk N * qG N * qz N)) (keep (linearGrown gs k gr dz)) := by
  simpa [linearGrown, List.map_map] using upperSum_keep_map gs k gr dz Gq kk qG qz hGq hkk hG hz nGq nkk nG nz

/-- The linear map's `deltaChannels`: the shared channel keeps the step's action and the grown part's on the shared
    change (`hidS`); the local channel its own init and grown parts plus the init part's action on the SHARED change that
    the shared call emitted (`hidL`); prop the init part's action on both propagated changes (`hidP`: its own, and the
    one the prop_grown call routed to it); prop_grown the grown part's on both (`hidG`); frozen parameters (no step)
    outside the shared channel. A use not under a route (`Plain`). -/
theorem deltaChannels_linear_sound (op : OpInfo) (hk : op.kind = "linear") (ctx : Ctx) (st : String)
    (hst : structureOf op ctx.assumptions = pure st) (rk : Option RankSetting) (hrank : rankOf op ctx.assumptions = pure rk)
    (gs : List Exp) (hug : linearUpdateGains op st rk = pure gs) (pg k : Exp)
    (hf : ctx.factor = some k) (x σ : Exp) (mu gr dS dL dP dG : Option Exp)
    (hpg : ∀ d, d ∈ dS ∨ d ∈ dL ∨ d ∈ dP ∨ d ∈ dG →
      propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions d) = pure pg)
    (xr : List Exp) (dr1 dr2 dr3 dr4 : List (Option Exp)) (s : Effects)
    (tS tL tP tG : List Exp) (s' : Effects)
    (h : (deltaChannels op (x :: xr) (dS :: dr1) (dL :: dr2) (dP :: dr3) (dG :: dr4) (some ⟨some σ, mu, gr⟩) ctx).run s
      = .ok ((tS, tL, tP, tG), s'))
    (qS qL qP qGr qx qdS qdL qdP qdG qmu qG s2 kk Gq P : ℝ → ℝ) (hx : Upper A r qx x) (hdS : OptScale A r qdS dS)
    (hdL : OptScale A r qdL dL) (hdP : OptScale A r qdP dP) (hdG : OptScale A r qdG dG) (hmu : OptScale A r qmu mu)
    (hG : OptScale A r qG gr) (hs2 : Upper A r s2 σ) (hkk : Upper A r kk k) (hP : Upper A r P pg)
    (hGq : UpperSum A r Gq gs)
    (h0 : Nonneg qx ∧ Nonneg qdS ∧ Nonneg qdL ∧ Nonneg qdP ∧ Nonneg qdG ∧ Nonneg qmu ∧ Nonneg qG ∧ Nonneg s2 ∧
      Nonneg kk ∧ Nonneg Gq ∧ Nonneg P) (K : ℝ)
    (hidS : ∀ N : ℝ, 1 ≤ N → qS N ≤ K * (Gq N * (kk N * qmu N * qx N) + Gq N * (kk N * qG N * qdS N)))
    (hidL : ∀ N : ℝ, 1 ≤ N → qL N ≤ K * (kk N * s2 N * P N * qdL N + Gq N * (kk N * qG N * qdL N)
      + kk N * s2 N * P N * qdS N))
    (hidP : ∀ N : ℝ, 1 ≤ N → qP N ≤ K * (kk N * s2 N * P N * (qdP N + qdG N)))
    (hidG : ∀ N : ℝ, 1 ≤ N → qGr N ≤ K * (Gq N * (kk N * qG N * (qdP N + qdG N))))
    (hplain : Plain op) :
    UpperSum A r qS tS ∧ UpperSum A r qL tL ∧ UpperSum A r qP tP ∧ UpperSum A r qGr tG := by
  obtain ⟨nx, ndS, ndL, ndP, ndG, nmu, nG, ns2, nkk, nGq, nP⟩ := h0
  have hrows (dx : Option Exp) : dx = none ∨ st ≠ "flat" ∨ op.routedOutputSize = none :=
    .inr (.inr (OpInfo.routedOutputSize_of_no_support hplain))
  have e1 := delta_linear_eq op hk { ctx with channel := "shared" } st hst rk hrank gs hug pg k hf x σ mu gr dS
    (fun d hd => hpg d (.inl hd)) (hrows dS) xr dr1 (.inl hplain)
  have e2 := delta_linear_eq op hk { ctx with channel := "local" } st hst rk hrank gs hug pg k hf x σ none gr dL
    (fun d hd => hpg d (.inr (.inl hd))) (hrows dL) xr dr2 (.inl hplain)
  have e3 := delta_linear_eq op hk { ctx with channel := "prop" } st hst rk hrank gs hug pg k hf x σ none gr dP
    (fun d hd => hpg d (.inr (.inr (.inl hd)))) (hrows dP) xr dr3 (.inl hplain)
  have e4 := delta_linear_eq op hk { ctx with channel := "prop_grown" } st hst rk hrank gs hug pg k hf x σ none gr dG
    (fun d hd => hpg d (.inr (.inr (.inr hd)))) (hrows dG) xr dr4 (.inl hplain)
  simp [deltaChannels, e1, e2, e3, e4] at h
  obtain ⟨hts, rfl⟩ := Prod.mk.inj (ok_pure_inj h)
  simp only [Prod.mk.injEq] at hts
  obtain ⟨rfl, rfl, rfl, rfl⟩ := hts
  simp only [List.map_append, List.filter_append, filter_map_tag, ite_true, ite_false, String.reduceEq,
    List.append_nil, List.nil_append]
  have nI : ∀ q : ℝ → ℝ, Nonneg q → Nonneg (fun N => kk N * s2 N * P N * q N) := fun q nq N hN =>
    mul_nonneg (mul_nonneg (mul_nonneg (nkk N hN) (ns2 N hN)) (nP N hN)) (nq N hN)
  have nGk : ∀ q1 q2 : ℝ → ℝ, Nonneg q1 → Nonneg q2 → Nonneg (fun N => Gq N * (kk N * q1 N * q2 N)) :=
    fun q1 q2 n1 n2 N hN => mul_nonneg (nGq N hN) (mul_nonneg (mul_nonneg (nkk N hN) (n1 N hN)) (n2 N hN))
  have hI := upperSum_linearInit hkk hs2 hP nkk ns2 nP
  have hGr := upperSum_linearGrown hGq hkk hG nGq nkk nG
  -- the frozen parameter's step: no terms
  have hU : keep (linearUpdates gs k x none) = [] := by simp [linearUpdates, keep, sumOpt]
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- shared: the step's action and the grown part on the shared change (the init part is emitted)
    have uA := upperSum_keep_map gs k mu (some x) Gq kk qmu qx hGq hkk hmu hx nGq nkk nmu nx
    simp only [keep_append, keep_cons_none, linearUpdates, List.map_map] at uA ⊢
    refine upperSum_of_le (upperSum_append uA (hGr dS qdS hdS ndS) (fun N _ => le_refl _)) K hidS (fun N hN =>
      add_nonneg (nGk qmu qx nmu nx N hN) (nGk qG qdS nG ndS N hN))
  · -- local: its own frozen terms, then the init part's action on the shared change the shared call emitted
    simp only [keep_append, keep_cons, hU, List.nil_append]
    refine upperSum_of_le (upperSum_append (upperSum_append (hI dL qdL hdL ndL) (hGr dL qdL hdL ndL)
      (fun N _ => le_refl _)) (hI dS qdS hdS ndS) (fun N _ => le_refl _)) K
      (fun N hN => (hidL N hN).trans_eq (by ring)) (fun N hN => ?_)
    have := nI qdL ndL N hN; have := nGk qG qdL nG ndL N hN; have := nI qdS ndS N hN
    positivity
  · -- prop: the init part on its own change, then on the prop_grown change the prop_grown call routed to it
    simp only [keep_append, keep_cons, keep_nil, hU, List.nil_append, List.append_nil]
    refine upperSum_of_le (upperSum_append (hI dP qdP hdP ndP) (hI dG qdG hdG ndG)
      (fun N _ => le_refl _)) K (fun N hN => (hidP N hN).trans_eq (by ring)) (fun N hN => ?_)
    have := nI qdP ndP N hN; have := nI qdG ndG N hN
    positivity
  · -- prop_grown: the grown part on its own change, then on the prop change the prop call routed to it
    simp only [keep_append, hU, List.nil_append, keep_cons_none]
    refine upperSum_of_le (upperSum_append (hGr dG qdG hdG ndG) (hGr dP qdP hdP ndP) (fun N _ => le_refl _)) K
      (fun N hN => (hidG N hN).trans_eq (by ring)) (fun N hN => ?_)
    have := nGk qG qdG nG ndG N hN; have := nGk qG qdP nG ndP N hN
    positivity

end TensorEngine.Rules
