/- The backward bridge: `BwdHyp` (the hypotheses of each per-op backward theorem besides the output gradient's
   scale) and the backward graph theorem instantiated by the per-op theorems. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Backward
import TensorEngine.Proofs.RuleCheck.Backward2
import TensorEngine.Proofs.RuleCheck.Backward3Model
import TensorEngine.Proofs.RuleCheck.Bridge2
import TensorEngine.Proofs.RuleCheck.Bridge3Basic
import TensorEngine.Proofs.RuleCheck.Bridge3Rule
import TensorEngine.Proofs.RuleCheck.Concat
import TensorEngine.Proofs.RuleCheck.PerOp6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- **Local soundness of a backward op from its per-op theorem**: with its output gradient of scale g, every input
    slot's contribution has the scale the rule computes. -/
theorem bwdHyp_slots (hr : ∀ a, 0 ≤ r a) {op : OpInfo} {xs : List Exp} {p : Option ParamScales} {f : Option Exp}
    {a : Assumptions} {qg : ℝ → ℝ} {qs : List (ℝ → ℝ)} (hyp : BwdHyp A r op xs p f a qg qs) (g : Exp)
    (hg : Upper A r qg g) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p f a).run {} = .ok (out, s')) : List.Forall₂ (SlotOK A r) out qs := by
  cases hyp with
  | linearAligned hk htr hst hroute hs2 hG hkk hn h0 K hid =>
    exact slots1 (backward_linear_sound hr op hk a htr hst hroute _ g _ _ _ _ {} out s' h _ qg _ _ _ _ hg hs2 hG hkk hn h0 K hid)
  | linearInit hk hst hno hs2 hkk hn h0 K hid =>
    exact slots1 (backward_linear_init_sound hr op hk a _ hst _ g _ _ _ _ hno {} out s' h _ qg _ _ _ hg hs2 hkk hn h0 K
      hid)
  | linearNonaligned hk htr hst hna hroute hrank hug hs2 hG hkk hGq hn h0 K hid =>
    exact slots1 (backward_linear_nonaligned_sound hr op hk a htr _ hst hna hroute _ hrank _ hug _ g _ _ _ _ {} out s' h _ qg
      _ _ _ _ _ hg hs2 hG hkk hGq hn h0 K hid)
  | normRms hk hfb hl hll hw hx h0 K hid =>
    exact slots1 (backward_norm_rms_sound hr op hk hfb hl hll _ _ g _ _ _ _ a {} out s' h _ qg _ _ hg hw hx h0 K hid)
  | normLayer hk hfb hl hw hx h0 K hid =>
    exact slots1 (backward_norm_layer_sound hr op hk hfb hl _ _ g _ _ _ _ a {} out s' h _ qg _ _ hg hw hx h0 K hid)
  | normL2 hk hfb hl ho hw hx hn h0 K hid =>
    exact slots1 (backward_norm_l2_sound hr op hk hfb hl _ ho _ _ g _ _ _ _ a
    {} out s' h _ qg _ _ _ hg hw hx hn h0 K hid)
  | softmax hk hkeys hn h0 K hid =>
    exact slots1 (backward_softmax_sound hr op hk _ hkeys _ g _ _ a {} out s' h _ qg _ hg hn h0 K hid)
  | mul hk hx hy h0 hidx hidy =>
    exact slots2 (backward_mul_sound op hk _ _ _ g _ _ a {} out s' h _ _ qg _ _ hg hx hy h0 hidx hidy)
  | residual hk hn hkk h0 hids hidb =>
    exact slots2 (backward_residual_sound op hk hn _ g _ _ a {} out s' h _ _ qg _ hg hkk h0 hids hidb)
  | residualNormalized hk hn hkk hqa h0 K hids hidb =>
    exact slots2 (backward_residual_normalized_sound op hk hn _ g _ _ _ _ a {} out s' h _ _ qg _ _ hg hkk hqa h0 K
      hids hidb)
  | contract hk hkeys hqueries heffK heffQ hkk hnk hnq hmb hy hma hx h0 K hida hidb =>
    exact slots2 (backward_contract_sound hr op hk a _ _ _ _ _ g _ _ hkeys hqueries heffK heffQ _ _ {} out s' h _ _ qg
      _ _ _ _ _ _ _ hg hkk hnk hnq hmb hy hma hx h0 K hida hidb)
  | attend hk hps hqueries he1 he2 hv hvm hw Kg hgm hD hT h0 K hidp hidv =>
    exact slots2 (backward_attend_sound hr op hk a _ _ _ _ g _ _ hps hqueries he1 he2 _ _ _ {} out s' h _ _ qg _ _ _ _
      _ _ hg hv hvm hw (upper_common' hg Kg hgm h0.1) hD hT h0 K hidp hidv)
  | expand hk hin hn h0 K hid =>
    exact slots1 (backward_expand_sound op hk a one _ hin _ g _ _ {} out s' h _ qg _ hg hn h0 K hid)
  | gain hk hw h0 K hid =>
    exact slots1 (backward_gain_sound op hk _ g _ _ _ _ a {} out s' h _ qg _ hg hw h0 K hid)
  | lerp hk hw h0 K hida hidb =>
    exact slots2 (backward_lerp_sound hr op hk _ g _ _ _ _ a {} out s' h _ _ qg _ hg hw h0 K hida hidb)
  | reshape hk hout hin hratio h0 K hid =>
    exact slots1 (backward_reshape_sound op hk _ _ hout hin _ g _ _ a {} out s' h _ qg _ hg hratio h0 K hid)
  | passthrough hk h0 K hid =>
    rcases hk with hk | hk | hk | hk | hk
    · exact slots1 (backward_passthrough_sound op (Or.inl hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_passthrough_sound op (Or.inr (Or.inl hk)) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_passthrough_sound op (Or.inr (Or.inr hk)) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_shape_passthrough_sound op (Or.inl hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
    · exact slots1 (backward_shape_passthrough_sound op (Or.inr hk) _ g _ _ a {} out s' h _ qg hg h0 K hid)
  | concatSlice hk hslice hlen h0 K hid =>
    rw [backward_concat hk, concat_backward_slice_eq _ _ g _ _ a hslice] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    rw [List.forall₂_iff_zip]
    refine ⟨by simpa using hlen.symm, fun {o q} hoq => ?_⟩
    have ho := (List.of_mem_zip hoq).1
    have hqm := (List.of_mem_zip hoq).2
    obtain ⟨_, _, rfl⟩ := List.mem_map.mp ho
    exact ⟨_, rfl, upper_of_val_eq (upper_of_single hg K (hid q hqm) h0) (by simp)⟩
  | @concatScatter _ _ _ _ _ _ qs hk hslice hlen hq h0 K hid =>
    rw [backward_concat hk, concat_backward_scatter_eq _ _ g _ _ a hslice hlen.le] at h
    obtain ⟨rfl, -⟩ := Prod.mk.inj (ok_pure_inj h)
    rw [List.forall₂_iff_zip]
    refine ⟨by simpa [hlen] using hq, fun {o q} hoq => ?_⟩
    obtain ⟨i, hi, hp⟩ := List.getElem_of_mem hoq
    simp only [List.length_zip, List.length_map, List.length_range] at hi
    have hiC : i < op.concatGainCounts.length := by omega
    have hiQ : i < qs.length := by omega
    have hm : (op.concatGainCounts[i], qs[i]) ∈ op.concatGainCounts.zip qs := by
      rw [List.mem_iff_getElem]
      exact ⟨i, by simp; omega, by simp⟩
    simp only [List.getElem_zip, List.getElem_map, List.getElem_range, List.getElem?_eq_getElem hiC,
      Option.map_some, Prod.mk.injEq] at hp
    obtain ⟨rfl, rfl⟩ := hp
    exact ⟨_, rfl, concat_scatter_slot_upper hg h0 K (hid _ hm)⟩
  | add hk h0 K hida hidb =>
    exact slots2 (backward_add_sound op hk _ g _ _ a {} out s' h _ _ qg hg h0 K hida hidb)

/-- One backward op of a graph: the tensors it reads, the tensor it writes, the forward scales its rule reads, its
    parameter, multiplier and assumptions. -/
structure BOp where
  op : OpInfo
  inputs : List Nat
  output : Nat
  xs : List Exp
  p : Option ParamScales
  factor : Option Exp
  a : Assumptions

/-- The node of a backward op: the model's rule (`Rules.backward`); a failing rule contributes nothing (the bridge
    theorem requires every rule to succeed). -/
def BOp.node (b : BOp) : BNode where
  inputs := b.inputs
  output := b.output
  rule g := match (backward b.op b.xs g b.p b.factor b.a).run {} with
    | .ok (out, _) => out
    | .error _ => []

/-- **Backward graph soundness from the claims.** Every op's rule succeeds and has its per-op hypotheses
    (`BwdHyp`, with `qslot b` the quantities of its contributions to its input slots), ops read only earlier
    tensors, a tensor's gradient is at most a constant times its seed plus the sum of the contributions reading it
    (the chain rule: `hsum`), an op whose output has no gradient contributes nothing (`hdead`). Then every tensor's
    gradient has the scale the backward pass computes. -/
theorem backward_graph_sound_of_claims (hr : ∀ a, 0 ≤ r a) (ops : List BOp) (seed : Nat → List Exp)
    (G : Nat → Option Exp) (hG : ∀ t, G t = maxList (seed t ++ ops.flatMap (fun b => bcontrib G b.node t)))
    (htopo : ∀ b ∈ ops, ∀ j ∈ b.inputs, j < b.output)
    (q : Nat → ℝ → ℝ) (seedQ : Nat → ℝ → ℝ) (qslot : BOp → List (ℝ → ℝ)) (K : ℝ)
    (hsum : ∀ t (N : ℝ), 1 ≤ N → q t N ≤ K * (seedQ t N + (ops.map fun b => slotSum b.inputs (qslot b) t N).sum))
    (hseed : ∀ t, UpperSum A r (seedQ t) (seed t)) (nseed : ∀ t, Nonneg (seedQ t))
    (nslot : ∀ b, ∀ x ∈ qslot b, Nonneg x)
    (hdead : ∀ b ∈ ops, G b.output = none → ∀ t (N : ℝ), 1 ≤ N → slotSum b.inputs (qslot b) t N = 0)
    (hok : ∀ b ∈ ops, ∀ g, ∃ out s', (backward b.op b.xs g b.p b.factor b.a).run {} = .ok (out, s'))
    (hyp : ∀ b ∈ ops, BwdHyp A r b.op b.xs b.p b.factor b.a (q b.output) (qslot b)) :
    ∀ t e, G t = some e → Upper A r (q t) e := by
  refine backward_graph_sound_gen hr ops BOp.node seed G hG htopo q seedQ (fun b => slotSum b.inputs (qslot b)) K hsum
    hseed nseed (fun b t N hN => List.sum_nonneg fun y hy => by
      obtain ⟨jq, hjq, rfl⟩ := List.mem_map.mp hy
      exact nslot b jq.2 (List.of_mem_zip (List.mem_filter.mp hjq).1).2 N hN) ?_ ?_
  · intro b hb t hcase N hN
    rcases hcase with hnone | hnot
    · exact hdead b hb hnone t N hN
    · simp only [slotSum]
      rw [List.filter_eq_nil_iff.mpr]
      · rfl
      · intro jq hjq heq
        simp only [decide_eq_true_eq] at heq
        exact hnot (heq ▸ (List.of_mem_zip hjq).1)
  · intro b hb g hgo hout t
    obtain ⟨out, s', hrun⟩ := hok b hb g
    have hslots := bwdHyp_slots hr (hyp b hb) g hout out s' hrun
    have : bcontrib G b.node t = (b.inputs.zip out).filterMap fun (j, c) => if j = t then c else none := by
      have hgo' : G b.output = some g := hgo
      unfold bcontrib
      simp only [BOp.node]
      rw [hgo']
      simp only [hrun]
    rw [this]
    exact upperSum_slots t b.inputs out (qslot b) hslots (nslot b)

end TensorEngine.Rules
