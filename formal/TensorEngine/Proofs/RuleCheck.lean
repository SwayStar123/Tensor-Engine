/- Proofs of the generated claim statements of area RuleCheck (`TensorEngine/Generated/RuleCheck.lean`, generated
   from `tensor_engine/claims/rulecheck.py`), and the soundness of the Lean model of the engine's rules
   (`TensorEngine/Rules/Model.lean`):
   * `Proofs/RuleCheck/Exp.lean`: the semantics of exponent vectors (coordinates, real exponent along a ray);
   * `Proofs/RuleCheck/Scale.lean`: a claim's exponent reading is sound, generically (`exponent_sound`,
     `present_sound`), and so is `_prune` (`upperSum_prune`);
   * `Proofs/RuleCheck/Forward*.lean`, `Delta.lean`, `Backward.lean`: per-op soundness of the model's rules
     (`ForwardTied.lean`: the residual of a depth-tied stream, whose branches add coherently);
   * `Proofs/RuleCheck/Graph.lean`: graph-level soundness (`graph_sound`);
   * `Proofs/RuleCheck/GenRules.lean`, `LangSound.lean`: the generated rules (`Rules/Gen.lean`) evaluated, and the rule
     language's soundness once for every rule written in it, lifted to graphs of generated forward rules;
   * `Proofs/RuleCheck/Bridge*.lean`, `ChannelGraph.lean`, `ChannelBridge.lean`: the per-op theorems feeding whole
     graphs (forward, backward, change channels);
   * `Proofs/RuleCheck/Sweep.lean`: `solve.evaluate`'s whole propagation, residual streams at their fixed point;
     `ForwardDirection.lean`: solve's init-direction run is that propagation where no op has a forward-direction update;
   * `Proofs/RuleCheck/Lower.lean`, `Lower2.lean`: the forward exponents attained (lower bounds), for the norms'
     deltas; a concatenation's scale and the flat update's rank from below;
   * `Proofs/RuleCheck/Sizes.lean`: sizes are integers, so only of order N^e up to constants (`SizeTheta`; the exact
     law is unsatisfiable, `exact_size_law_unsat`); `Witness.lean`, `WitnessNet.lean`: a random network (Rademacher
     weights, hidden widths ⌈N⌉ + 1) meeting every hypothesis of the MLP corollary on a growing ray;
   * `Proofs/RuleCheck/PerOpDropout.lean`, `LinkDropout.lean`, `WitnessDropout.lean`: the dropout op's forward,
     delta (change and noise channels) and backward rules are sound, from the proven dropout claims, with a witness
     of their hypotheses on a growing ray (noise ratio r² = N, ⌈N⌉ + 1 Bernoulli masks);
   * `Proofs/RuleCheck/RequiresMono.lean`, `GrownBridge.lean`, `WitnessGrown.lean`: a pretrained weight's grown part in
     the model's `forward` (`rules.forward` adds the primitive's delta terms for a live update of the grown size, no
     input changing): `FwdHyp.grown` and the node theorem (`Bridge.lean`), the checks a run appends (`kr_delta`), the
     delta rule's soundness for the grown part derived per weight-reading kind (linear, bias, gain, lerp, norm), and a
     pretrained head on a growing ray meeting every hypothesis, nondegenerately (`rule_model_pretrained_head_nonvacuous`);
   * `Proofs/RuleCheck/Link3.lean` ... `Link9.lean`, `NormLip.lean`, `LinkNorm.lean`: the per-op hypotheses
     (FwdHyp, DeltaHyp, BwdHyp, LowHyp) derived from the proven claim identities for the executed ops (quantities:
     expected mean squares of random tensors); `LinkNode.lean`, `LinkMlp2.lean`: the MLP corollary with every
     per-op claim so discharged (`mlp2_relu_adam_bounds_real`); `LinkBundles.lean`, `LinkContract.lean`: the other
     corollaries' bundles; `LinkActions.lean`: the independent and flat (Muon) update actions; `LinkAttendOverlap.lean`:
     attention's overlap read from the exact-output bound under bounded scores;
   * `Proofs/RuleCheck/Concrete.lean`, `ConcreteAttn.lean`, `ConcreteDeep.lean`: the derived exponents of three
     concrete networks (an MLP, an attention block, a deep pre-norm transformer with its residual stream) as upper
     bounds, computed by the kernel, given only the claims;
   * `ConcreteMuon.lean`, `ConcreteNgpt.lean`: the same for the MLP with Muon (plain and rank-capped) and for nGPT's
     normalised residual stream (`SweepConvDepth.lean`: its head stream bound derived block by block); `SweepConv.lean`,
     `SweepSlow.lean`: when the stream loop converges (exact condition,
     a bound from monotonicity in a finite set, no bound in terms of the graph alone); `LowerConcat.lean`,
     `ConcreteCatNorm.lean`: lower bounds carried through concatenations; `LinkExpSubgaussian.lean`,
     `LinkExpNonpositive.lean`: exp's per-op hypotheses on a sub-Gaussian or a nonpositive input; `Violated.lean`: runs past a violated
     requirement (sound where no violation is upstream; not in general downstream). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.RuleCheck
import TensorEngine.Proofs.RuleCheck.Bridge3
import TensorEngine.Proofs.RuleCheck.ConcreteCatNorm
import TensorEngine.Proofs.RuleCheck.ConcreteMuon
import TensorEngine.Proofs.RuleCheck.Link
import TensorEngine.Proofs.RuleCheck.Link2
import TensorEngine.Proofs.RuleCheck.LinkActions
import TensorEngine.Proofs.RuleCheck.LinkAttendOverlap
import TensorEngine.Proofs.RuleCheck.LinkBundles
import TensorEngine.Proofs.RuleCheck.LinkBundlesRuleClaims
import TensorEngine.Proofs.RuleCheck.Link8
import TensorEngine.Proofs.RuleCheck.LinkContract
import TensorEngine.Proofs.RuleCheck.LinkExpNonpositive
import TensorEngine.Proofs.RuleCheck.LinkMlp2
import TensorEngine.Proofs.RuleCheck.Param
import TensorEngine.Proofs.RuleCheck.SweepConvDepth
import TensorEngine.Proofs.RuleCheck.SweepSlow
import TensorEngine.Proofs.RuleCheck.WitnessDropout

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rule_model_graph_sound_identity_holds : rule_model_graph_sound_identity :=
  fun _ _ q nodes env final => Rules.graph_sound q nodes env final

theorem rule_model_forward_graph_from_claims_identity_holds : rule_model_forward_graph_from_claims_identity :=
  fun _ _ hr q ops env final h henv hyp => Rules.forward_graph_sound_of_claims hr q ops env final h henv hyp

theorem rule_language_sound_identity_holds : rule_language_sound_identity :=
  fun _ _ hr _ _ _ h s ts s' hrun hchk => Rules.reads_sound hr h s ts s' hrun hchk

theorem rule_language_forward_graph_sound_identity_holds : rule_language_forward_graph_sound_identity :=
  fun _ _ hr q ops env final h henv hyp => Rules.generated_forward_graph_sound hr q ops env final h henv hyp

theorem rule_model_evaluate_sound_identity_holds : rule_model_evaluate_sound_identity :=
  fun _ _ hr q ops nIn vals S k h hin hnode => Rules.evaluate_sound hr q ops nIn vals S k h hin hnode

theorem rule_model_mlp2_real_identity_holds : rule_model_mlp2_real_identity :=
  by intro _ _ hr _ _ _ _ _ _ _ M hM; exact ⟨Rules.Mlp2.evaluates, Rules.mlp2_relu_adam_bounds_real hr M hM⟩

theorem rule_model_mlp2_real_nonvacuous_identity_holds : rule_model_mlp2_real_nonvacuous_identity :=
  ⟨Rules.witnessNet_claims, Rules.sizeTheta_wn1, Rules.sizeTheta_wn1, Rules.wr_nonneg,
    ⟨Rules.Mlp2.evaluates,
      Rules.mlp2_relu_adam_bounds_real Rules.wr_nonneg Rules.witnessNet Rules.witnessNet_claims⟩,
    fun c v hc hv => Rules.exact_size_law_unsat c v hc hv⟩

theorem rule_model_pretrained_head_nonvacuous_identity_holds : rule_model_pretrained_head_nonvacuous_identity :=
  ⟨Rules.GrownWitness.headFwdHyp, Rules.GrownWitness.head_forward_exponent, Rules.GrownWitness.head_logits_upper,
    Rules.GrownWitness.head_logits_lower, Rules.GrownWitness.head_random_part_small⟩

end TensorEngine
