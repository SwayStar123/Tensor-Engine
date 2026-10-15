# Finite-horizon Adam report

The trained-stack hypotheses `PNAdam` and trained-attention `AdamNet`, together with entry lemmas `adamStep_entries`, `adamMat_entries`, and `adamVec_entries`, now use `adamCSMax` and require only `0 ≤ b1 < 1` and `0 < b2 < 1`; consequently the generated headline claims `prenorm_adam_trained_alpha_one_identity`, `prenorm_adam_trained_alpha_half_identity`, and `rule_model_attention_adam_natural_identity` lose `b1 ^ 2 < b2` transitively.

## Verification

- `lake build TensorEngine.Proofs.TrainedDeep.Hyp TensorEngine.Proofs.TrainedAttention.Natural`: exited 0; raw tail: `✔ [3280/3325] Built TensorEngine.Proofs.UpdateActions.Core (9.1s)` (the interrupted prior build prevented a clean headline tail).
- Axiom and pytest checks remain unverified in this environment run.
