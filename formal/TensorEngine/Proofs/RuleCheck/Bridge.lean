/- Bridges from the per-op forward theorems to the graph theorem: `FwdHyp` packages, op kind by op kind, exactly
   the hypotheses a per-op theorem needs besides its inputs' scales (the op's claim `hid` on the real quantities,
   its parameters' and multiplier's scales, its sizes); `forwardNode_localSound` derives the node's local soundness
   from it; `forward_graph_sound_of_claims` instantiates the graph theorem: in a graph where every op's claim
   holds for the actual quantities, every tensor's second moment has the scale the forward pass propagates.
   A case without a per-op theorem has no constructor, so such a graph cannot be given an `FwdHyp` (honest). -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.BridgeBasic
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.RequiresMono
import TensorEngine.Proofs.RuleCheck.Concat
import TensorEngine.Proofs.RuleCheck.Forward
import TensorEngine.Proofs.RuleCheck.Forward2
import TensorEngine.Proofs.RuleCheck.Forward3
import TensorEngine.Proofs.RuleCheck.ForwardTied
import TensorEngine.Proofs.RuleCheck.PerOp7

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A self- or init-coherent contraction (claims.CONTRACT_SELF_DIAGONAL) when the operands are coherent by weight
    reuse rather than being one tensor. -/
theorem forward_contract_coherent_sound (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "contract")
    (o : Exp) (ho : op.over = some o) (x y k : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hcoh : initCoherent op ctx.assumptions = true) (hf : ctx.factor = some k) (s : Effects) (ts : List Exp)
    (s' : Effects) (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (qz qx qy kk n : ℝ → ℝ) (hx : Upper A r qx x) (hy : Upper A r qy y) (hkk : Upper A r kk k)
    (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r o) (h0 : Nonneg qx ∧ Nonneg qy ∧ Nonneg kk) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qz N ≤ K * (kk N * n N ^ 2 * qx N * qy N)) :
    ∃ m, maxList ts = some m ∧ Upper A r qz m := by
  have heq : (forwardPrim op (x :: y :: rest) p ctx).run s
      = (CONTRACT_SELF_DIAGONAL.exponent [("a", x), ("b", y), ("size", o), ("factor", k)]).run s := by
    simp [forwardPrim, hk, hcoh, ho, hf, nth, need, ctxFactor]
  rw [heq] at h
  let Q : String → ℝ → ℝ := fun nm => if nm = "a" then qx else if nm = "b" then qy
    else if nm = "size" then (fun N => n N ^ 2) else kk
  refine exponent_sound_max hr _ (by simp [CONTRACT_SELF_DIAGONAL]) _ ts s s' h Q ?_ ?_ qz ?_
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, List.forall_mem_cons, Q]
    simp
    exact ⟨h0.1, h0.2.1, fun N _ => sq_nonneg _, h0.2.2⟩
  · simp only [CONTRACT_SELF_DIAGONAL, List.mem_singleton, forall_eq, Scaled, List.forall_mem_cons, lookupE, Q]
    simp
    exact ⟨hx, hy, upper_count hn, hkk⟩
  · refine ⟨K, fun N hN => (hid N hN).trans_eq ?_⟩
    congr 1
    simp [claimSum, termProd, CONTRACT_SELF_DIAGONAL, Q]
    ring

/-- **Soundness of the primitive's forward rule from the per-op theorems**: every forward op whose hypotheses are
    supplied bounds its output by the max of `forwardPrim`'s terms (and, but for a concatenation, which may have no
    term, there is one). -/
theorem fwdHypPrim_sound_from (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} (hyp : FwdHypPrim A r op p ctx qIn qOut) {es : List Exp}
    (hes : List.Forall₂ (fun q e => Upper A r q e) qIn es) {ts : List Exp} {s eff : Effects}
    (hrun : (forwardPrim op es p ctx).run s = .ok (ts, eff)) (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true) :
    (∀ e, (∀ t ∈ ts, ∀ x, get t x ≤ get e x) → Upper A r qOut e) ∧
      (op.kind ≠ "concat" → ∃ m, maxList ts = some m) := by
  have fin : ∀ m, maxList ts = some m → Upper A r qOut m →
      (∀ e, (∀ t ∈ ts, ∀ x, get t x ≤ get e x) → Upper A r qOut e) ∧
        (op.kind ≠ "concat" → ∃ m, maxList ts = some m) :=
    fun m hm hU => ⟨fun e he => upper_mono hr hU (get_maxList_le_of hm he), fun _ => ⟨m, hm⟩⟩
  cases hyp with
  | linearInit hk hf hcoh hs2 hkk hn h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_init_sound hr op hk _ _ _ _ _ _ ctx hf hcoh s ts eff hrun _ _ _ _ _ hs2 hx
      hkk hn h0 hid
    exact fin m hm hU
  | linearCoherent hk hf hcoh hs2 hkk hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_coherent_sound hr op hk _ _ _ _ _ _ ctx hf hcoh s ts eff hrun _ _ _ _ _ hs2 hx
      hkk hn h0 K hid
    exact fin m hm hU
  | linearZeroAligned hk hst hrank hf hG hkk hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_zero_init_aligned_sound hr op hk ctx hst _ hrank _ _ _ _ _ hf s ts eff hrun
      _ _ _ _ _ hG hx hkk hn h0 K hid
    exact fin m hm hU
  | bias hk hb h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_bias_sound hr op hk _ _ _ _ _ ctx s ts eff hrun _ _ _ hx hb h0 K hid
    exact fin m hm hU
  | biasZero hk hb h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_bias_zero_sound hr op hk _ _ _ _ ctx s ts eff hrun _ _ _ hx hb h0 K hid
    exact fin m hm hU
  | add hk h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_add_sound hr op hk _ _ _ _ ctx s ts eff hrun _ _ _ hx hy h0 K hid
    exact fin m hm hU
  | offset hk hc h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_offset_sound hr op hk _ _ _ ctx s ts eff hrun _ _ _ hx hc h0 K hid
    exact fin m hm hU
  | gain hk hw h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_gain_sound hr op hk _ _ _ _ _ ctx s ts eff hrun _ _ _ hx hw h0 K hid
    exact fin m hm hU
  | scale hk hf hkk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_scale_sound hr op hk _ _ _ _ ctx hf s ts eff hrun _ _ _ hx hkk h0 hid
    exact fin m hm hU
  | mul hk h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_mul_sound hr op hk _ _ _ _ ctx s ts eff hrun _ _ _ hx hy h0 hid
    exact fin m hm hU
  | actRelu hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_relu_sound op hk hf _ _ _ ctx s ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | actBounded hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_bounded_sound op hk hf _ _ _ ctx s ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | actConst hk hf K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_const_sound op hk hf _ _ _ ctx s ts eff hrun _ K hid
    exact fin m hm hU
  | actAffine hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_affine_sound hr op hk hf _ _ _ ctx s ts eff hrun hreq _ _ hx h0 K hid
    exact fin m hm hU
  | actAbs hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_abs_sound op hk hf _ _ _ ctx s ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | actRange hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_range_sound hr op hk hf _ _ _ ctx s ts eff hrun hreq _ _ hx h0 K hid
    exact fin m hm hU
  | normRms hk hl hg h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_rms_sound op hk hl _ _ _ _ _ ctx s ts eff hrun _ _ hg h0 K hid
    exact fin m hm hU
  | normRmsNoGain hk hl K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_rms_nogain_sound op hk hl _ _ ctx s ts eff hrun _ K hid
    exact fin m hm hU
  | normL2 hk hl ho hg hn h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_l2_sound op hk hl _ ho _ _ _ _ _ ctx s ts eff hrun _ _ _ hg hn h0 K hid
    exact fin m hm hU
  | reshape hk h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_reshape_sound op hk _ _ _ ctx s ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | expand hk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_expand_sound op hk _ _ _ ctx s ts eff hrun _ _ hx h0 hid
    exact fin m hm hU
  | rope hk h0 hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_rope_sound op hk _ _ _ ctx s ts eff hrun _ _ hx h0 hid
    exact fin m hm hU
  | stream hk hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_stream_sound op hk _ _ _ ctx s ts eff hrun _ _ hx hid
    exact fin m hm hU
  | residual hk hn hu hf hd hkk hL h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_sound_from hr op hk hn _ _ _ _ _ _ ctx hu hf hd s ts eff hrun hreq _ _ _ _ _ hx hy hkk
      hL h0 hid
    exact fin m hm hU
  | residualTied hk hn ht hf hd hgs hkk hL h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_tied_sound_from hr op hk hn _ _ _ _ _ _ ctx ht hf hd _ hgs s ts eff hrun hreq _ _ _ _ _
      hx hy hkk hL h0 K hid
    exact fin m hm hU
  | residualNormalized hk hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_residual_normalized_sound op hk hn _ (by simp) _ ctx s ts eff hrun _ K hid
    exact fin m hm hU
  | contractInit hk hsame ho hf hcoh hkk hn h0 hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_init_sound hr op hk hsame _ ho _ _ _ _ _ ctx hf hcoh s ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 hid
    exact fin m hm hU
  | contractSelf hk hsame ho hf hkk hn h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_self_sound hr op hk hsame _ ho _ _ _ _ _ ctx hf s ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 K hid
    exact fin m hm hU
  | contractCoherent hk hcoh ho hf hkk hn h0 K hid =>
    cases hes with | cons hx hes => cases hes with | cons hy _ =>
    obtain ⟨m, hm, hU⟩ := forward_contract_coherent_sound hr op hk _ ho _ _ _ _ _ ctx hcoh hf s ts eff hrun _ _ _ _ _
      hx hy hkk hn h0 K hid
    exact fin m hm hU
  | softmax hk hkeys hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_softmax_sound hr op hk _ hkeys _ _ _ ctx s ts eff hrun _ _ hn K hid
    exact fin m hm hU
  | attend hk hkeys heff hao hn h0 Km hcommon K hid =>
    cases hes with | cons hw hes => cases hes with | cons hs _ =>
    obtain ⟨m, hm, hU⟩ := forward_attend_sound hr op hk _ _ hkeys ctx heff hao _ _ _ _ s ts eff hrun _ _ _ _ _ hw
      (upper_common hs Km hcommon h0.2.2) hs hn h0 K hid
    exact fin m hm hU
  | attendOverlap hk hkeys hcoh heff hao hn h0 Km hcommon K hid =>
    -- with an across overlap the mean is the value-independence common part or the score-value covariance, not the
    -- coherent worst case
    cases hes with | cons hw hes => cases hes with | cons hs hes => cases hes with | cons hl _ =>
    obtain ⟨m, hm, hU⟩ := forward_attend_overlap_sound hr op hk _ _ _ hkeys ctx hcoh heff hao _ _ _ _ _ s ts eff hrun
      _ _ _ _ _ _ hw (upper_common hs Km hcommon h0.2.2.1) hs hl hn h0 K hid
    exact fin m hm hU
  | lerp hk hw h0 K hid =>
    cases hes with | cons ha hes => cases hes with | cons hb _ =>
    obtain ⟨m, hm, hU⟩ := forward_lerp_sound hr op hk _ _ _ _ _ _ ctx s ts eff hrun _ _ _ _ ha hb hw h0 K hid
    exact fin m hm hU
  | actPass hk hf h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_act_pass_sound op hk hf _ _ _ ctx s ts eff hrun _ _ hx h0 K hid
    exact fin m hm hU
  | normL2NoGain hk hl ho hn K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_norm_l2_nogain_sound op hk hl _ ho _ _ ctx s ts eff hrun _ _ hn K hid
    exact fin m hm hU
  | linearZero hk hst hrank hgs hug hf hG hkk hGq h0 K hid =>
    cases hes with | cons hx _ =>
    obtain ⟨m, hm, hU⟩ := forward_linear_zero_init_sound hr op hk ctx _ hst _ hrank _ hgs hug _ _ _ _ _ hf s ts eff
      hrun _ _ _ _ _ hG hx hkk hGq ⟨h0.1, h0.2.1, h0.2.2.1, h0.2.2.2⟩ K hid
    exact fin m hm hU
  | concat hk htot ns hns h0 K hid =>
    have hrun' := forwardPrim_concat_run hk htot hrun
    have hsum := concat_sound hr op (es.map some) _ htot s ts eff hrun' qOut (qIn.zip ns)
      (forall₂_zip_concat hes hns h0) K hid
    exact ⟨fun e he => upper_of_upperSum_le hr hsum he, fun h => absurd hk h⟩


/-- Primitive soundness when the effects start empty. -/
theorem fwdHypPrim_sound (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {p : Option ParamScales} {ctx : Ctx}
    {qIn : List (ℝ → ℝ)} {qOut : ℝ → ℝ} (hyp : FwdHypPrim A r op p ctx qIn qOut) {es : List Exp}
    (hes : List.Forall₂ (fun q e => Upper A r q e) qIn es) {ts : List Exp} {eff : Effects}
    (hrun : (forwardPrim op es p ctx).run {} = .ok (ts, eff)) (hreq : ∀ b ∈ eff.requires, b.1.le b.2 = true) :
    (∀ m, maxList ts = some m → Upper A r qOut m) ∧ (op.kind ≠ "concat" → ∃ m, maxList ts = some m) := by
  obtain ⟨hb, hne⟩ := fwdHypPrim_sound_from hr hyp hes hrun hreq
  exact ⟨fun m hm => hb m (le_maxList hm), hne⟩

end TensorEngine.Rules
