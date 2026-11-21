# P211 — Flat (Muon) updates upstream of a route's scores: the scores' change without a coherent / own split

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine (small torch CPU probes ≤ 1024 wide, ≤ 1 min, if indispensable). Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R2: the largest refusal on a release model)
Under its default optimizer (Muon on matrices) DeepSeek-V4.1 renders with two `NotDerived` issues
(`results/pro_answers/P156-engine-9ca8e43e5.txt`, the `unresolved:` line of the DEEPSEEK_V41 section): route `route` lists 14
flat parameters upstream of its scores and route `route_1` lists 45 (embed, every attention projection wq_a / wq_b / wkv /
wkv_c / wgate_c / wo_a / wo_b, the indexer, every mHC `hc.fn`, shared experts, `wkv_global`, the routers). Kimi K3's Muon
rendering has the same refusal (`results/pro_answers/P157-kimi_k3-engine.txt`). The refusal is `route.py:205-235`
(`_unsplit`, `_unsplit_reason`, `_unsplit_router`): **every** trained parameter upstream of input 0 (the scores) whose
executed step is flat / independent (`_trained_uses` `:149`, `upstream_ops`), not just the router, makes the route's
coefficients "not derived", because the weights' change the route reads (`claims.ROUTE_WEIGHTS_SPLIT` at the init reading on
member-private values, else the aligned sum over the selected members) needs a coherent / own split of the scores' change.

Partition (no overlap): P163 / P169 (refereed, below) and P212 (running) = the **router's own** Muon update. **P211 (this one)**
= every other flat parameter upstream of the scores: its change reaches the scores only through the router's input x
(Δs = W_r Δx at the first order, W_r trained by its own optimizer).

## Givens (refereed)
- P163 (`results/pro_answers/verify/P163.md`): no structural monomial law for the router's own Muon η; the router-only
  refusal is necessary (executed on the replica). P169 (`verify/P169.md`): the router's own change is floor + source, exact in
  a block law; the refusal can become conditional on a per-route `RouterSources` declaration; the referee's "Routed output:
  why the declaration suffices" section explains which engine readings (`ROUTER_MAXIMALITY` `assumptions.py:1417`,
  `SUMMED_ROUTER_UPDATE` `:1464`, `UNSPLIT_ROUTER_UPDATE` `:1474`, `ROUTE_WEIGHT_CHANGE`, `SELECTED_MEAN_CENTERING`) consume
  the split.
- Findings: `docs/findings_log.md:1141-1148` (Muon router refused at every reading; router-only routed change N^0.44 above the
  ceiling; Adam conforms), `:3592-3605` (routed members' own changes √k on a member-private input; the weights' change
  D^-1/2 coherent at init; members on a shared input correlate Θ(k/N) per pair).
- Sign / aligned upstream updates get the split from `SIGN_UPDATE_COHERENCE` term 0 / `PROPAGATION_SPLIT` term 0
  (the coherent part to "shared", the CLT part to "local").

## Targets
1. **The scores' change from an upstream flat update.** For a flat (polar / NS) update of a parameter upstream of the
   router's input, at the init reading and at the training reading: derive the size of Δs restricted to the selected
   members and its split into a part common to the k selected members (coherent, adds as k) and a member-own part (adds as
   √k), as functions of (n, N, k, the update's rank and capture, the depth between the update and the route). Decide whether
   the router's init W_r⁰ reading Δx is a CLT read (W_r⁰ independent of Δx at leading order: which TP fact, and is it
   `RANDOM_BACKWARD_INDEPENDENCE` again or something weaker that a flat update satisfies by its isotropy) or carries an
   aligned part through the backward pass that built Δx.
2. **When the existing readings already bound it.** Prove or refute: for a non-router upstream flat update, the aligned sum
   over the selected members (the engine's training reading) is an upper bound on the weights' change, and the init reading
   on member-private values is attained — so `_unsplit` may drop every non-router upstream use without a new declaration.
   If false, give the counterexample (an upstream flat update whose induced weights' change exceeds the aligned sum) and the
   strongest true replacement (a condition on the graph the engine can check: e.g. a norm between the use and the route, the
   route reading x only through a trained W_r, depth ≥ 1).
3. **Interaction with the router's own update.** Where both the router (P169's floor + source) and upstream parameters
   change, give the joint reading (cross term ΔW_r Δx, second order or not), so the conditional router rule P169 item 3 and
   this rule compose.
4. **Engine rule.** File:line changes to `_unsplit` / `_trained_uses` / `Route.decided`; the new claim or Stated; predicted
   change on V4.1's DEEPSEEK_V41 rendering (how many of the 59 listed parameters' coefficients become derived, and whether any
   coefficient value changes) and on `tests/golden/derivation/moe.txt` (muon sections); an executed conformance test
   (a two-layer routed toy with a Muon-trained attention projection upstream of an Adam- or frozen-router, the routed output's
   change along N and k against the derivation's prediction) with a negative control where the refusal must stay.
5. **Lean.** The statement of the target-2 bound, naming `formal/TensorEngine/` declarations to reuse (routing / route-weights
   split proofs; grep `Routing.lean`, `ROUTE_WEIGHTS_SPLIT`).
