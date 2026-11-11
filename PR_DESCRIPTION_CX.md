This PR derives per-tensor position counts, gradient reach and per-use loss normalization from graph structure and primitive rules.

## Status

Published head: `9c234024b`. An edit-only follow-up addressing the independent `REVIEW_CX.md` at that head is prepared in the local worktree; those follow-up source edits are not yet committed or pushed. Final cloud verification, generated artifacts and the Windows execution-golden check are pending. Earlier pass summaries do not verify this follow-up.

## Behavior

- Physical layouts and primitive count rules establish each tensor's positions. Position-preserving multi-input joins require matching physical position axes; equal total counts cannot rule out broadcasting. Unproved correspondence refuses with `position correspondence not derived`. Contractions, attention and feature concatenations retain verified layouts.
- Gradient reach follows selections, stopped gradients and masks. A parameter's coherent gradient factor is the reached P_use / P_loss. Pairwise objectives average over queries. Rank readings count reached outer products and refuse automatic rank when narrowed support lacks a finite base count.
- Contractions derive unrestricted query/key counts from their operands and reject contradictory declarations. Reader restrictions retain the unrestricted counts separately.
- Block masks derive visible keys as min(K, Q/r) from physical queries Q and keys K, with the explicit `nonempty block-mask coverage` premise Q >= 2r and K >= 1. Missing physical axes, contradictory block-count declarations and underived coverage/intersections refuse.
- Transported P_eff rests on the stated uniform position-covariance premise; a global average correlation alone does not prove subset or merged covariance. Independent broadcast feature coordinates remain separate.
- Causal softmax support requires established physical query/key axes. Equal powers or missing query axes do not establish that support. Unsupported rectangular windows refuse.
- Unfold and bounded stochastic dropout do not certify finite base coverage. Growing dropout noise ratios refuse the unproved gradient-support reading.

## Review follow-up

The local follow-up adds regressions for crossed (B,T,1,F)/(B,1,T,F) joins, including the ReLU/readout gradient-rank counterexample; physical rectangular block-mask counts and support; explicit count refusals; and retained layouts. The exchangeability regression now uses an accepted top-k reader while preserving fixed physical queries and growing physical keys.

`NOTES_CX.md` contains the per-finding handoff, regression names, every generator and exact cloud verification commands. `REVIEW_CX.md` remains uncommitted. No pytest, Lean, build, generator or Python importing torch was run in the local edit-only follow-up. Local checks are stdlib AST parsing and `git diff --check` only.

## Open obligations

The coupled 14-seed pool W_z calibration, including overlap, remains **NOT FIXED / unchecked**. Certification refuses with `pool operating-point calibration not derived`. There is no measured cap or fitted allowance. The uniform Gaussian primitive's exact chi-square null/power test does not certify the coupled graph.

Per-input covariance declarations, growing row-exposure laws, position broadcasts, added-position independence, mask intersections, partial reach through mixing maps, separate loss normalization at different counts, stochastic support laws and the Lean composition theorem remain open where documented. The new block-coverage premise is conditional, not a proof covering every scaling ray.

Regenerate the formalization map, claim/certificate/rule artifacts, direct Lean imports and derivation golden in the cloud, then verify the final source with raw logs. Execution-golden regeneration belongs to the Windows reference owner under CLAUDE.md. Independent re-review of the final source and generated diffs is still required before merge.
