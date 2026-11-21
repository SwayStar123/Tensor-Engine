# P215 — A router score read below its activation's own scale: V4.1's sqrt-softplus nondegeneracy failure

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R6: DeepSeek-V4.1's router score read below its own order)
V4.1's default rendering (`results/pro_answers/P156-engine-9ca8e43e5.txt:176`, `unresolved:`) reports two nondegeneracy
failures: "degenerate: act sqrt_softplus reads its input enc.0.moe.body.router.weight below its own O(1) scale on the ray
experts=1, width=1: the read (trained: init scale or change) max(experts^(-1/2) granularity^(-1/2), n^(-1/2)) vanishes there"
(and `sqrt_softplus_1` for the decoder router). The router's scores pass through √softplus (DeepSeek-V4's scoring), which is
nonlinear at O(1): a score read that vanishes along the joint experts × width ray makes the activation linear there
(degenerate). Source: `tensor_engine/desiderata.py:146` (the emission), `nondegeneracy.py`, the router init / lr in the
rendering (`enc.0.moe.body.router.weight*` rows of the DEEPSEEK_V41 and ADAMW tables), `experiments/models/deepseek.py`
(router and `sqrt_softplus`), `assumptions.py:1417` `ROUTER_MAXIMALITY`.

## Givens (refereed)
- P169 / P212 (`results/pro_answers/verify/P169.md`, `verify/P212.md`): the router's own Muon change has no structural law;
  a law-free cap exists. P150 (`verify/P150.md`, remaining nondegeneracy), P166.
- `docs/findings.md:552,663` (router nondegeneracy entries; read them).

## Targets
1. **Is the degeneracy real?** At the rendered router init (σ = n^-1 under Muon, see the table) and lr, compute the router
   score's scale along every ray of (width, experts, granularity, depth) at init and after the derived step. Decide whether the
   √softplus really reads a vanishing input on the experts = width ray (so the router acts linearly: a genuine loss of
   feature learning, the engine is right to flag it) or the engine's read omits a term (e.g. the score bias, the
   normalisation of scores, the selection's dependence on the top-k gap rather than the score scale).
2. **What should the router's init be?** If real, derive the init / multiplier that keeps the score read Θ(1) on every ray
   (stability and maximality both), as a rule from the graph (the activation's O(1) nonlinearity scale is a primitive fact),
   and say whether it conflicts with the route's other desiderata (spread routing weights, `ROUTER_MAXIMALITY`).
3. **Engine rule.** File:line; predicted coefficient change on V4.1 (router init / multiplier / lr) and on any golden with a
   nonlinear score activation; an executed coord check (score RMS along experts × width at init and after one derived step)
   with a negative control (a linear-score router where no degeneracy can arise).
4. **Lean.** The statement that fixes the score scale, reusing nondegeneracy / activation claims in `formal/TensorEngine/`.
