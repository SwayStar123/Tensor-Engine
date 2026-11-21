# P260 — Muon router under a residual-dependent mask: mark coherence at the init reading, the checkable declaration, and the routed output's lower side

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
The Muon / HyperP router's own coefficients are refused (`tensor_engine/primitives/route.py:205-235`, `_unsplit_router`;
`UNSPLIT_ROUTER_UPDATE`, `assumptions.py:1474`): V4.1 2 router uses, Kimi K3 4 (`results/pro_answers/
P156-engine-9ca8e43e5.txt:176`, `P157-kimi_k3-engine.txt:251`), golden 8 sites (`tests/golden/derivation/moe.txt:484/684/
1468/1660/2444/2644`, `moe_unnormalized.txt:484/684`). P216 item 2 (routed) turns the refusal into a stability-only cap,
maximality unchecked. P212 proved the two-sided law FORCED for every scalar a user can declare (ρ, κ, V_eff, n, N, k, M,
score and mask law): only a joint (source τ, input x, mask S, signed cotangent δ) law fixes it, judged "obtainable only
from a run". Its counterexamples choose the marks freely; at init the marks come from Gaussian-init values and the graph's
own loss, and the engine already computes unit-scaling constants by quadrature over the init law. If that joint law is
computable the same way, the router's rate is DERIVED under one declaration, not BOUNDED. V4.1-Flash: n = 5120, N = 384,
k = 6 (`docs/research/frontier_deepseek_v41_flash.md:32,99`), nN/k = 327 680, n/k ≈ 853.
Target: **decide whether the fresh-token Muon router action under a residual-dependent top-k mask is fixed, two-sided with
explicit constants, by a law the engine can hold at the init reading (κ and the masked moments by closed form or
quadrature); state the checkable declaration that admits it and prove the routed output's lower side there, so the
router's rate is DERIVED; or prove the refusal forced at the init reading too.**

Out of scope: P261 (upstream uses at the training reading), P267 (crossed-fan init / lr envelope choice); routed P216
items 1-3 (SGD router-own selected-row fix, `ROUTER_SELECTED_CAP`, `SELECTED_RMS_BOUND`), the P211 change-path cut, P164
item 1 (routed exposure: the router gradient's E-part gains E^-½; account for it), P169's `RouterSources` conditional
(extend it, do not re-derive it).

## Givens (refereed; take as given, do not re-derive)
- `verify/P169.md`: astra's exact floor + self-action identity (5), polar bound (6), count rule (8); sol's law-free
  decomposition (1)-(2), frequency bounds (4), mode law (6). Fresh tokens read the population source count;
  `DataLaw.tokens`' 1/Σm² misses the replica 2.3×.
- `verify/P212.md` (whole): κ = E‖a_τ‖²/J ∈ [0, 1], repeat identity κJ = E⟨δ, δ′⟩; masked-moment identity (3)
  kA² = E Σ tᵢᵀKᵢtᵢ (exact on the toy to 5 digits); Loewner certificate (4) and cap L_T²E‖x‖²/k, L_T = 121/100 for NS5;
  sol's matrix pair moment, R_coh, Schur lower bound (5), dropout law (6) with κ = p (72/72 rows); the κ-equal
  arms (ratio 99, 9999; width-padded exponent gap ½, heuristic); scalar floor + ρκ·source ≈ 4.1 vs 8.97 (2.2× low);
  MC κ .530 / .106; astra's enclosure is a-posteriori; off-g counterexample 0.2025 vs 0.1269; no D^-½ along-g gain from Δz.
- `verify/P216.md`: routed Cauchy–Schwarz bound (1), attained; Muon router-own cap η‖x‖/√k exact at P = 1.
- Probes under `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/`:
  `P169/toy_V.py` (+ `probe_law.py`), `toy_V_rho05.out`, `toy_V_rho1.out`, `replica_fresh.py` → `_s3.out`, `block_law.py`,
  `fixture_covered.py`; `P212/cx_check.py`, `toy_enclosure.py`, `dropout_law.py`, `offg_check.py`. Replica:
  `C:/blind/referee-v41/exp4_router.py`, model `C:/blind/v41/model.py`.

Acceptance numbers (polar unless marked; A² unscaled):
- Toy (`toy_V.py`: n = 128, N = E, k = 2, nn.Linear router, Gaussian embeddings and per-type contrasts C[τ],
  x = RMSNorm(√ρ emb_τ + √(1−ρ) ξ), M = 4096, V = 16, 3 seeds): ρ = .5 fresh **5.25 / 8.97** at E = 4 / 64 (NS5
  5.58 / 7.08); ρ = 1: 14.14 / 59.13.
- Replica, V = 256, M = 512: fresh A² 2.851 → 16.060 at E = 4 → 64, i.e. scaled RMS 0.18√128·A = **3.44 → 8.16**.

Code: `route.py:190-235`, `:321-353` (`DWEIGHT`, `WEIGHTS`, `PRODUCT`), `:413-424` (`Route.decided`); `assumptions.py:1383`
`ROUTER_OWN_DESCENT`, `:1417` `ROUTER_MAXIMALITY`, `:1464` `SUMMED_ROUTER_UPDATE`, `:1825` `DataLaw`; `torch_ops.py:177`
`route`; `torch_optim.py:226` `EngineOptimizer.step`; `tests/test_routing.py:2971`.

## Targets
1. **Init-reading joint law.** At step 0, δ_e = f′(z_e)·c⟨g, v_e − u⟩/S with Gaussian-init values and the cotangent g
   of the graph's own loss. Is the joint (τ, x, S, δ) law, hence κ and the masked moments Kᵢ(H), a functional of (graph,
   init law, declared source and target laws)? Closed form or certified quadrature (Gaussian conditioning, order
   statistics of the N scores, Stein), or two laws equal in every declarable init input with different fresh actions.
   Say what changes after step 1.
2. **Predictive two-sided bound in a declared family.** For the family the toy instantiates (marks a function of the
   source, mask of the residual), compute κ and the bound from the family's law alone (no measured input) and reproduce
   5.25 / 8.97 inside it. Say whether κ then follows from (ρ, router init, k, N) alone or needs the mark law. Explain the
   2.2× failure of the scalar ρκ reading; width and expert exponents; crossovers in (n, N, k, M, V_eff, ρ). For the
   replica, its interval from its init law, or the piece no declaration can supply.
3. **Checkable declaration.** The weakest declaration admitting target 2, the condition the engine checks on the module
   (graph predicates, init independence, the law's fields) and the refusal text otherwise. P212's κ-equal arms must be
   refused or told apart.
4. **Routed output lower side and the rule.** Under the declaration, the routed output attains the Cauchy–Schwarz bound
   within explicit constants (the off-g coherent-source term P169 left stated), or a counterexample; then η, λ, ε are
   DERIVED. Engine rule (inputs, output, `Stated` changes, how `_unsplit` / `Route.decided` consume it); predicted W_router
   rows on `moe.txt`'s muon sections and the release cells, from `derive_for`. Executed test via `torch_ops.route` +
   `EngineOptimizer.step` (router only, decay 0, polar and NS5): two declared laws, slopes from the derivation; negative
   control `cx_check.py`'s arms, which must fire.
5. **Lean.** Target 1 or 2's statement and target 4's lower side, reusing `orthogonalise_quad_ge` (`Proofs/Capture.lean:88`),
   `exists_orth_diag` / `sq_sum_eq_gram` / `quad_orth_diag` / `nsIter_gram` (`Proofs/UpdateActions/NewtonSchulz.lean:20/37/
   48/145`), `sum_sq_transpose_mulVec_le`, `pair_spectral` (`Proofs/Calculus/Semi.lean:41/98`),
   `route_weight_change_identity_holds`, `hasDerivAt_sqrt_softplus` (`Proofs/Routing.lean:216/93`), `routeSel_card`
   (`OpsReal/Route.lean:41`).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
