# P261 — Upstream uses of a route's scores at the training reading: the selected-RMS allowance on the part not built through the router, at every step

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
Every flat-update parameter upstream of a route's scores is refused (`tensor_engine/primitives/route.py:205-235`
`_unsplit`): V4.1 47 entries / 33 names, 38 / 27 after P211's indexer cut, 2 of them the routers' own
(`results/pro_answers/P156-engine-9ca8e43e5.txt:176`: `embed.weight`, `*.moe.norm.weight`, attention and hc
projections); K3 136 / 61, 4 routers' own (`P157-kimi_k3-engine.txt:251`); golden `embed` (`moe.txt:484/1468/2444`).
P216 item 3 (routed) clears them as BOUNDED: the part of the score change DX built through the router reads
+ (members − top)/2 (`SELECTED_RMS_BOUND`); the rest (the CLT part) keeps the dense reading on sol's init certificate.
But the engine's default is the training reading (`gradient_scale` TRAINING, `assumptions.py:2026`: the golden `default`
sections, V4.1, K3); only `init_grads` reads at init (`tests/derivation_grid.py:87`). P216: "At the training reading,
state or allow it: selected rows can carry larger row norms." Allowing (members − top)/2 on the whole DX would wrongly cut
`embed` / `ln` (measured `embed` selected/dense ≈ 1); stating it leaves every release MoE upstream rule on an unproved
premise.
Target: **the training-reading selected-RMS theorem for the part of an upstream change not built through the router: at
every step t, a two-sided bound on the selected-to-dense ratio of the trained router's action on it (init part
conditioned on the training history, plus grown part), with explicit constants in (n, N, k, t, B, P, optimizer), the
regime where it is Θ(1) so the dense reading is sound, the allowance elsewhere, and the engine reading that follows.**

Out of scope: P260 (router's own action, mark coherence), P267 (crossed-fan init / lr envelope); routed P216 items 1-3
(SGD router-own selected-row fix, `ROUTER_SELECTED_CAP`, `SELECTED_RMS_BOUND` with its built-part allowance and the init
certificate: givens), the P211 change-path cut, P164 item 1 (routed exposure).

## Givens (refereed; take as given, do not re-derive)
- `verify/P211.md`: an upstream step built through R_Tᵀ concentrates its score change on the selected rows; excess over
  the dense reading √(N(n−1)/(k(n+N−2))) (Muon, SGD equal at rank one, Adam 0.88×), bounded along one axis (√(n/k) along
  experts, √(N/k) along width), growing only on joint rays; no dilution for P ≤ fan-in. Selected ≤ √(N/k)·dense, sharp.
- `verify/P216.md` items 1-3 and tables: routed Cauchy–Schwarz bound (1) attained; sol's init certificate
  (`P216-sol.txt:97-101`): R fresh Gaussian, T measurable from (x, Rx) and exogenous randomness ⇒ R_T P is conditionally
  k × (n−1) Gaussian on x^⊥ and d_T(Rq) ≲ σ_R(1 + √(n/k))‖q‖ for adaptive q ⊥ x; no such certificate at a trained state. Golden `moe_block` probe: `embed` SGD / Adam
  selected/dense 0.7-1.3 along experts, 0.9-1.2 joint, weights' term flat; router-path-only positive control SGD
  2.11 → 7.87, Adam 1.94 → 6.97 (√(N/2k) = 8.0). The SGD router's own step is row-supported (+0.50 along experts).
- Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P216/`
  (`moe_probe.py`, `embed.out`, `embed_control.py` → `.out`, `witness.py`) and `ref6/P211/` (`probe.py`,
  `probe_positions.py`, `fixed_n.py`). All are single steps from init: no training-reading measurement exists yet.

Code: `route.py:149-160` (`_trained_uses`), `:321` `DWEIGHT` (the DX operand; P216's :314 is stale), `:331` `WEIGHTS`;
`primitives/linear.py:34` (`SIGMA`, `GROWN`), `:56` `GROWN_ACTS` (grown part acts at the training reading), `:99-100`
(`BUILT`, `CLT`), `:112-124` (`SPLIT_DELTA`, `DELTA`); `rules.py:426-445` `propagation_gain`;
`claims/trained_rules.py:136` `PROPAGATION_SPLIT` (trained non-built change meets W only through Gram entries in the limit); `provenance.py:1570` `built_parts`, `:1781` `derive_propagation`;
`assumptions.py:1340` `BALANCED_EXPOSURE`; `claims/routing.py:229` `ROUTED_EFFECTIVE_POSITIONS`.

## Targets
1. **Init part along training.** Write R_t = R_0 + ΔR_t. Condition R_0 on everything training has multiplied it with
   (R_0 x_s, R_0ᵀ δ_s over the past tokens; the exact resampling law), with T_t chosen on R_t x_t. Bound d_T(R_0 q) /
   d_N(R_0 q) two-sided for the non-built part q at step t: in the fixed-t TP limit, and when the conditioning rank tBP
   is comparable to or exceeds n (batch and duration axes). Explicit constants; the crossover.
2. **Grown part.** The selected-to-dense ratio of ΔR_t acting on q and on the built part, from ΔR_t's row-norm profile.
   Muon, SGD and Adam steps are supported on the rows hit, so rows selected more often grow more. Derive the profile
   under `BALANCED_EXPOSURE` (rows hit at rate k/N, counted positions tPk/N per row) and without it, for each optimizer.
   Find the regime where the profile stays flat (ratio Θ(1)) and where it reaches √(N/k). Give a witness where trained
   selected rows exceed the dense reading at a fixed width, and say whether a balanced-routing premise excludes it.
3. **Two-sided statement and its sharpness.** Combine 1-2 into the allowance a(t) ∈ [0, (members − top)/2] on the non-built
   part, with hypotheses that are graph-derivable or a named `Stated`. Show that it is attained, and that it reduces at
   t = 0 to sol's certificate. A counterexample family for any premise you drop.
4. **Engine rule.** What `SELECTED_RMS_BOUND`'s reading becomes at gradient_scale TRAINING: its inputs (horizon,
   `ROUTED_EFFECTIVE_POSITIONS`, structure, exposure), output, refusal conditions, new or removed `Stated`. Predict which
   rows move on the golden `default` sections (sgd, adam, muon, hyperp; `embed`, `ln`), on V4.1's 25 upstream names
   (muon_rms, Balanced, AdamW tables) and on K3's 57, read from `derive_for` (no hand-written exponents). Executed test:
   `moe_block` (`route.py:960`), router and upstream trained t ∈ {1, many} steps per optimizer via `EngineOptimizer.step`, weights' term
   isolated by replay on held-out tokens; the measured selected/dense ratio inside the derived allowance. Negative
   control that must fire: a specialised router (a fixed source routed to the same rows) exceeds the dense reading.
5. **Lean.** The conditional-Gaussian step and the row-profile bound, reusing `netsor_general_resample_law_identity_holds`
   (`Proofs/Programs.lean:107`), `block_resample_law` (`Proofs/Blocks/Block.lean:32`), `Comp3.gaussian_rect_opNorm`
   (`Proofs/Composition3/RectOpNorm.lean:167`), `sparse_rms_identity_holds` / `sparse_rms_scaling_holds`
   (`Proofs/Routing.lean:593/605`), `propagation_split_identity_holds` (`Proofs/TrainedRules.lean:26`), `routeSel_card`
   (`OpsReal/Route.lean:41`); P216's `selected_rms_le` is routed (state it as a hypothesis).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
