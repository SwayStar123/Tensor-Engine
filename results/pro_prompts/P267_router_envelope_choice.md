# P267 — The router's crossed fan: why V4.1 / K3 return the per-axis product and the MoE golden an lr envelope, and which envelope is sound and maximal

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
A router (m = EG rows, fan-in n) is a crossed fan: readout along experts, input layer along width. Its largest stable
init min(n^-½, (EG)^½n^-1) (`tensor_engine/solve.py:4002-4024` `_crossed_init_held`) is no product of per-axis rules.
V4.1 and K3 return the per-axis product for the Muon routers, init n^-1 and lr n^-1
(`results/pro_answers/P156-engine-9ca8e43e5.txt:122,162`, `P157-kimi_k3-engine.txt:148,178,208,234`), and flag
`act sqrt_softplus` reading the router below O(1) on experts = width (P156:176; 2 + 4 flags). The MoE golden holds the
init at n^-1 and returns the lr envelope min(E^½G^½n^-1, n^-½) (`tests/golden/derivation/moe.txt:404`, certified `:487`,
held-init NotMaximal `:484`). P215: the init envelope (a) is selected-stable but cures the bulk only on h ≥ u; the lr
envelope (b) overdrives the selected rows by √(m/k), against P216's cap. The choice decides 2 V4.1 + 4 K3 Muon cells and
the golden's muon / hyperp router rows. Notation: n = N^u, E = N^v, G = N^g, h = v + g.
Target: **(i) a static trace, from solve.py alone, of the branch returning the per-axis product on V4.1 / K3 and the lr
envelope on the golden; (ii) a proof of which of (a), (b) and the product is sound (fan stability, the selected-logit
cap, flips, the √softplus read) and which is the lexicographic maximum among the sound rules on the crossed cone;
(iii) the general engine rule that returns it.**

Out of scope: P260 (router's own action under a declared law), P261 (upstream uses at the training reading); routed P216
items 1-3 (`ROUTER_SELECTED_CAP` η ≤ τ√k/(L b X) is a given row here; the SGD router-own fix; `SELECTED_RMS_BOUND`),
P215 items 1-2 (shipped-path coord check, crossed-fan message), the P211 cut, P164 item 1.

## Givens (refereed; take as given, do not re-derive)
- `verify/P215.md`: the bulk degeneracy is real (`deepseek.py:99-130`, `torch_ops.py:177-195`) and forced at monomial
  rules (below the crossed-fan bound on the whole cone iff a ≤ −1, b ≤ 0, c ≤ 0: n^-1 is the monomial maximum).
  (a) σ = min(n^-½, (EG)^½n^-1), lr n^-1; (b) η = min((EG)^½n^-1, n^-½), init n^-1. At the rendered lr n^-1 (the
  selected-row cap) the selected logits move by a constant. The selected read has no law (P169, P212): "unknown"
  (`desiderata.py:113`).
- `verify/P216.md`: the router-own cap, exact at P = 1; rate rows have no componentwise largest vector; predicted golden
  Muon W_router √(EG/n) → √(G/n).
- `docs/findings.md:220-223`: the joint-ray rule is returned where its evaluation settles (the MoE block), not in the
  frontier replicas ("their residual streams do not settle at it").
- Probe `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P215/probe.py`
  (→ `out_iso.txt`, `out_lowrank.txt`, `out_sub.txt`): toy V4.1 router, one shape-scaled Muon step (γ = 0.18, NS5),
  k = 2, n = 64 → 1024. Acceptance numbers, ray m = n/16, rank-16 law:

| arm | all-row init | bulk change | selected change |
|---|---|---|---|
| rendered (n^-1, n^-1) | 0.126 → 0.031 (slope −0.47) | 0.050 → 0.020 | 0.050, 0.051, 0.057, 0.051, 0.050 |
| (a) | 0.252 → 0.248 | 0.049 → 0.020 | 0.049-0.058 (selected level 0.263 → 0.557) |
| (b) | 0.126 → 0.031 | 0.099 → 0.163 | 0.099 → 0.472 (iso train 0.056 → 0.562) |

On m = √n/2 the (a) init read falls 0.25 → 0.12, as √(m/n).

Code (`solve.py`): `:3895-3911` (floated attempt, `held(True)` on `_UnverifiedInits`), `:6063-6066` ("built shares
oscillating between envelopes"), `:3946-3993` `_held_stated` (held inits also filed `Checked.KEPT`, :3979-3980),
`:4105-4150` (coupled fixed point, `_at_returned_rules`), `:4226-4253` `_evaluate_returned` (products kept when the
returned rules fail evaluation), `:4722-4735` `pins`, `:5096-5112` `_crossed_fans`, `:5224-5454` `_couplings` (`HELD`
:5343, `KEPT` :5388/:5397/:5405/:5432/:5437, certified :5440-5443), `:519-521` (`unresolved` omits `NotMaximal`); also
`update_norms.py:179-182` (shape wrapper), `desiderata.py:108-152`. Caveat: `P156-engine-script.py` prints only
`d.unresolved` and cuts each `Stated` at its first colon, so the router-named `per-axis product kept` statement
(P156:175, P157-kimi_k3:250) hides its reason, and a held-init NotMaximal would not show.

## Targets
1. **Static trace.** From the code above, the path each derivation takes for the router's sigma and mu. Golden
   `moe / muon / default`: axes (experts, granularity, width), plain Muon. V4.1 / K3: axes add depth; muon_rms
   `UnitRMS(by='shape')`; the route refused upstream. Which verdict line produces V4.1's router `KEPT`, and why is no lr
   envelope certified there: the depth axis, the shape wrapper, unsettled stream reads, or the refused route's rows?
   Reconcile the golden's `mu` (moe.txt:404) with its table η E^½G^½n^-½ (:494); say what a cloud trace must log.
2. **Soundness.** For (a), (b), the product, and any other envelope you find, two-sided on every ray of the (u, v, g)
   cone: fan stability, the `ROUTER_SELECTED_CAP` row, the init selected-logit level (top-k of m scores ~ √(2 log m)),
   the flip / margin term (`route.py:345-347`), the √softplus curvature. Explicit constants.
3. **Maximality.** Under the gauge convention (upstream-most scale at its largest allowed value, `desiderata.py:108-111`),
   the lexicographic maximum among the sound rules on the crossed cone, or a proof that none exists (as for rate rows).
   Decide whether the bulk act read is the right desideratum for a route's score input: the route reads only the k
   selected rows, and ranking is f-invariant at equal balance. Should the read be the selected one (verdict "unknown")?
4. **Engine rule.** The general change (structural, not router-specific): which crossed fans it covers, where in
   `_couplings` / `_crossed_init_held` it acts, refusal conditions, `Stated` / `NotMaximal` changes. Predicted W_router
   init / lr rows on `moe.txt`'s muon and hyperp sections, the V4.1 and K3 Muon cells and AdamW (predicted 0), from
   `derive_for`. Executed test: `experiments.models.deepseek.MoE(d, experts = d // 16)`, init and lr from the
   derivation's `Rule`, one `EngineOptimizer.step`, init-read and selected-change slopes against the derivation.
   Negative controls: the (b) arm must exceed the cap; a one-axis fan (experts fixed) must not move.
5. **Lean.** The crossed-fan monomial maximum ((∀ u, v, g ≥ 0, au + bv + cg ≤ min(−u/2, (v+g)/2 − u)) ↔ a ≤ −1 ∧ b ≤ 0 ∧
   c ≤ 0) and the chosen envelope's soundness, reusing `Rules.Actions.orthogonalise_opBound`
   (`Proofs/UpdateActions/NewtonSchulz.lean:193`), `Comp3.gaussian_rect_opNorm` (`Proofs/Composition3/RectOpNorm.lean:167`),
   `linear_ems` (`AbsInt/Kinds/Linear.lean:65`), `hasDerivAt_sqrt_softplus` (`Proofs/Routing.lean:93`), `flip_gap_lt`
   (`Proofs/RouteFlips/Gate.lean:353`).

If the mathematics leads beyond these targets — a more general theorem, a sharper constant, a different engine reading — go there and say what it changes.
