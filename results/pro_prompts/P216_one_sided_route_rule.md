# P216 — A stability-only (bounded) rule where the route refusal is forced, and the upstream sign / aligned soundness gap

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R2 follow-up: what the engine can emit where the route refusal is forced)
P211 and P212 (refereed, `results/pro_answers/verify/P211.md`, `verify/P212.md`) prove the Muon route refusal FORCED: the
router's own change (P212: only a declared joint law of source, input, mask and signed cotangent fixes it; not checkable,
not user-suppliable) and upstream uses built from the route's own backward pass (P211: the selected score change exceeds the
dense reading by √(N(n−1)/(k(n+N−2))); a sound upper bound is selected RMS ≤ √(N/k) · dense RMS) leave no two-sided law. P211
also found the excess is not specific to flat updates: SGD at rank one gives the same direction as Muon, Adam's first step
0.88× the Muon excess, so `SUMMED_ROUTER_UPDATE` (`assumptions.py:1464`) fails for non-router sign / aligned uses.
Refusing every coefficient upstream of every router (33 parameters on V4.1, Kimi K3 likewise) leaves the release MoE models
without rules. CLAUDE.md: report what the theory leaves open as undetermined, never fill it in.

## Targets
1. **One-sided rule.** Prove a stability-only (upper-bound) rule for the coefficients refused by `route.py:205-235`: from the
   law-free cap (P212) and the √(N/k) selected-RMS bound (P211), the largest lr / smallest init at which every routed
   output's change stays O(1) on every ray, under each optimizer (Muon, Adam, SGD). Emit it as `Decision.BOUNDED` with
   maximality reported undetermined (not stated). Show the bound is attained by P211's / P212's counterexamples (so it is the
   sharpest law-free statement), and how far below the maximal-update value it can sit (per ray: along width, experts,
   granularity, joint).
2. **Soundness for Adam / SGD.** Given P211's finding, derive the correct reading of upstream sign / aligned uses' effect on
   the routed weights' change (the √(N/k) allowance or a sharper regime law: bounded along experts or width alone, growing
   only on joint width × experts rays per verify/P211.md item 5), and which shipped Adam / SGD MoE coefficients (goldens
   `tests/golden/derivation/moe.txt`, `moe_unnormalized.txt`; V4.1 AdamW) are then not upper bounds — i.e. a strict bug list
   with predicted corrected exponents.
3. **Engine rule.** File:line changes (`route.py` `_unsplit_router` → a bounded rule, `Route.decided`, `SUMMED_ROUTER_UPDATE`
   scope); predicted changes on V4.1 / Kimi K3 (coefficients go from NotDerived to bounded, which values) and the goldens; an
   executed test (routed toy, upstream projection trained by Adam / SGD / Muon, the measured routed-output change against the
   emitted bound along N and k) with a negative control (a fixed selection, `_fixed_selection`, where the two-sided rule
   holds).
4. **Lean.** The selected-RMS lemma and routed Cauchy–Schwarz bound (verify/P211.md Lean items), stated so the bounded rule
   computes from them.
