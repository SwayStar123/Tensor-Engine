/- Proofs of the generated claim statements of area RuleCheck (`TensorEngine/Generated/RuleCheck.lean`, generated
   from `tensor_engine/claims/rulecheck.py`), and the soundness of the Lean model of the engine's rules
   (`TensorEngine/Rules/Model.lean`):
   * `Proofs/RuleCheck/Exp.lean`: the semantics of exponent vectors (coordinates, real exponent along a ray);
   * `Proofs/RuleCheck/Scale.lean`: a claim's exponent reading is sound, generically (`exponent_sound`,
     `present_sound`), and so is `_prune` (`upperSum_prune`);
   * `Proofs/RuleCheck/Forward*.lean`, `Delta.lean`, `Backward.lean`: per-op soundness of the model's rules
     (`ForwardTied.lean`: the residual of a depth-tied stream, whose branches add coherently);
   * `Proofs/RuleCheck/Graph.lean`: graph-level soundness (`graph_sound`);
   * `Proofs/RuleCheck/Bridge*.lean`, `ChannelGraph.lean`, `ChannelBridge.lean`: the per-op theorems feeding whole
     graphs (forward, backward, change channels);
   * `Proofs/RuleCheck/Sweep.lean`: `solve.evaluate`'s whole propagation, residual streams at their fixed point;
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
     corollaries' bundles; `LinkActions.lean`: the independent and flat (Muon) update actions;
   * `Proofs/RuleCheck/Concrete.lean`, `ConcreteAttn.lean`, `ConcreteDeep.lean`: the derived exponents of three
     concrete networks (an MLP, an attention block, a deep pre-norm transformer with its residual stream) as upper
     bounds, computed by the kernel, given only the claims;
   * `ConcreteMuon.lean`, `ConcreteNgpt.lean`: the same for the MLP with Muon (plain and rank-capped) and for nGPT's
     normalised residual stream (`SweepConvDepth.lean`: its head stream bound derived block by block); `SweepConv.lean`,
     `SweepSlow.lean`: when the stream loop converges (exact condition,
     a bound from monotonicity in a finite set, no bound in terms of the graph alone); `LowerConcat.lean`,
     `ConcreteCatNorm.lean`: lower bounds carried through concatenations; `Violated.lean`: runs past a violated
     requirement (sound where no violation is upstream; not in general downstream). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Generated.RuleCheck
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.RuleCheck.ClassifierFixtures
import TensorEngine.Proofs.RuleCheck.Backward
import TensorEngine.Proofs.RuleCheck.Homogeneity
import TensorEngine.Proofs.RuleCheck.Delta2
import TensorEngine.Proofs.RuleCheck.Backward3
import TensorEngine.Proofs.RuleCheck.Link
import TensorEngine.Proofs.RuleCheck.Link2
import TensorEngine.Proofs.RuleCheck.ChannelGraph
import TensorEngine.Proofs.RuleCheck.Graph
import TensorEngine.Proofs.RuleCheck.Sweep
import TensorEngine.Proofs.RuleCheck.ConcreteDeep
-- round 3, Half B: Muon and nGPT corollaries, the stream loop's convergence, concat in the lower propagation, runs
-- past a violated requirement
import TensorEngine.Proofs.RuleCheck.ConcreteMuon
import TensorEngine.Proofs.RuleCheck.ConcreteNgpt
import TensorEngine.Proofs.RuleCheck.SweepConvDepth
import TensorEngine.Proofs.RuleCheck.SweepSlow
import TensorEngine.Proofs.RuleCheck.ConcreteCatNorm
-- round 3, Half A: the per-op hypotheses derived from the proven claims, the MLP corollary with them
import TensorEngine.Proofs.RuleCheck.LinkContract
-- round 4: sizes are integers (two-sided convention) and the non-vacuity witness of the MLP corollary
import TensorEngine.Proofs.RuleCheck.Sizes
import TensorEngine.Proofs.RuleCheck.WitnessNet
-- round 4: the dropout op in the model: per-op soundness, the link from the proven dropout claims, a witness
import TensorEngine.Proofs.RuleCheck.WitnessDropout
-- T14 E: a pretrained weight's grown part in `forward`: the delta rule's soundness for it per kind, a pretrained head
import TensorEngine.Proofs.RuleCheck.GrownBridge
import TensorEngine.Proofs.RuleCheck.WitnessGrown

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

theorem rule_model_graph_sound_identity_holds : rule_model_graph_sound_identity :=
  fun _ _ q nodes env final => Rules.graph_sound q nodes env final

theorem rule_model_forward_graph_from_claims_identity_holds : rule_model_forward_graph_from_claims_identity :=
  fun _ _ hr q ops env final h henv hyp => Rules.forward_graph_sound_of_claims hr q ops env final h henv hyp

theorem rule_model_evaluate_sound_identity_holds : rule_model_evaluate_sound_identity :=
  fun _ _ hr q ops nIn vals S k h hin hnode => Rules.evaluate_sound hr q ops nIn vals S k h hin hnode

theorem rule_model_mlp2_real_identity_holds : rule_model_mlp2_real_identity :=
  by intro _ _ hr _ _ _ _ _ _ _ M hM; exact Rules.mlp2_relu_adam_bounds_real hr M hM

theorem rule_model_mlp2_real_nonvacuous_identity_holds : rule_model_mlp2_real_nonvacuous_identity :=
  ⟨Rules.witnessNet_claims, Rules.sizeTheta_wn1, Rules.sizeTheta_wn1, Rules.wr_nonneg,
    Rules.mlp2_relu_adam_bounds_real Rules.wr_nonneg Rules.witnessNet Rules.witnessNet_claims,
    fun c v hc hv => Rules.exact_size_law_unsat c v hc hv⟩

theorem rule_model_pretrained_head_nonvacuous_identity_holds : rule_model_pretrained_head_nonvacuous_identity :=
  ⟨Rules.GrownWitness.headFwdHyp, Rules.GrownWitness.head_forward_exponent, Rules.GrownWitness.head_logits_upper,
    Rules.GrownWitness.head_logits_lower, Rules.GrownWitness.head_random_part_small⟩

end TensorEngine
