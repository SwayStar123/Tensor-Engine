/- Forward soundness of a whole graph from the per-op theorems and the generated forward rules' reading
   (`forward_graph_sound_of_claims`). -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Bridge
import TensorEngine.Proofs.RuleCheck.BridgeHyp
import TensorEngine.Proofs.RuleCheck.Graph
import TensorEngine.Proofs.RuleCheck.RequiresMono

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- **Local soundness of the model's `forward` node** from the per-op theorems and, for a pretrained weight, the
    delta rule's soundness for its grown part. -/
theorem forwardNode_localSound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} (hyp : FwdHyp A r op p ctx qIn qOut) (inputs : List Nat) :
    LocalSound A r (forwardNode op inputs p ctx) qIn qOut := by
  intro es e he hes
  obtain ⟨ts, eff, hrun, hreq, hmax⟩ := forwardNode_ok he
  cases hyp with
  | prim h hng =>
    rw [forward_of_noGrown hng] at hrun
    exact (fwdHypPrim_sound hr h hes hrun hreq).1 e hmax
  | gen h hng =>
    obtain ⟨rs, hrs, hread⟩ := h
    rw [forward_of_noGrown hng, forwardPrim_gen hrs] at hrun
    exact upper_of_upperSum hr (reads_sound hr (hread es hes) {} _ eff hrun hreq) hmax
  | @grown σ g ctx qIn qy qb qg hnc hb hd h0 K hid =>
    simp only [forward, grownRun] at hrun
    obtain ⟨ts1, s1, h1, hrun2⟩ := run_bind_ok' _ _ _ _ _ hrun
    obtain ⟨ts2, s2, h2, hrun3⟩ := run_bind_ok' _ _ _ _ _ hrun2
    obtain ⟨hts, hs⟩ := Prod.mk.inj (ok_pure_inj hrun3)
    subst hts
    subst hs
    -- the first part's checks hold: they are a prefix of the final ones
    obtain ⟨ts3, s3, h3, -, hs3⟩ := withEmits_run h2
    have hpre := kr_delta op es (es.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" }
      s1 ts3 s3 h3
    have hreq1 : ∀ b ∈ s1.requires, b.1.le b.2 = true := fun b hb' => hreq b (by rw [hs3]; exact hpre.subset hb')
    obtain ⟨hU1, hne1⟩ := fwdHypPrim_sound hr hb hes h1 hreq1
    obtain ⟨m1, hm1⟩ := hne1 hnc
    have hUS := hd es hes s1 ts2 s2 h2
    have hle : ∀ t ∈ ts1 ++ ts2, ∀ x, get t x ≤ get e x := le_maxList hmax
    have hb1 : Upper A r qb e :=
      upper_mono hr (hU1 m1 hm1) (get_maxList_le_of hm1 fun t ht => hle t (List.mem_append_left _ ht))
    have hb2 : Upper A r qg e := by
      cases ts2 with
      | nil =>
        obtain ⟨C, hC⟩ := hUS
        exact ⟨0, fun N hN => by simpa using hC N hN⟩
      | cons t2 ts2' =>
        obtain ⟨m2, hm2⟩ : ∃ m2, maxList (t2 :: ts2') = some m2 := ⟨_, rfl⟩
        exact upper_mono hr (upper_of_upperSum hr hUS hm2)
          (get_maxList_le_of hm2 fun t ht => hle t (List.mem_append_right _ ht))
    exact upper_of_le_add hb1 hb2 h0.1 h0.2 K hid

/-- **Forward graph soundness from the claims.** In a graph whose every op has its per-op hypotheses (`FwdHyp`: its
    claim on the actual quantities, its parameters' and sizes' scales, or its generated forward rule read from them,
    `FwdHyp.gen`), and whose inputs have their scales, every
    tensor's second moment has the scale the forward propagation computes, whenever propagation succeeds (every
    rule applies and records no violated `require_le`). -/
theorem forward_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (q : Nat → ℝ → ℝ) (ops : List FOp) (env final : List Exp)
    (h : propagate env (ops.map fun o => forwardNode o.op o.inputs o.p o.ctx) = some final)
    (henv : ∀ i (hi : i < env.length), Upper A r (q i) env[i])
    (hyp : ∀ k (hk : k < ops.length), FwdHyp A r ops[k].op ops[k].p ops[k].ctx (ops[k].inputs.map q)
      (q (env.length + k))) :
    ∀ i (hi : i < final.length), Upper A r (q i) final[i] := by
  refine graph_sound q _ env final h henv fun k hk => ?_
  simp only [List.length_map] at hk
  simp only [List.getElem_map]
  exact forwardNode_localSound hr (hyp k hk) _

end TensorEngine.Rules
