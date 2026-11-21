# P213 — A fan that shrinks along a scaling axis: the grown-operator refutation on DeepSeek-V4.1's experts, and every reading of a negative fan exponent

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R3: the only refusal on DeepSeek-V4.1 under the demos' AdamW)
V4.1's AdamW rendering (`results/pro_answers/P156-engine-9ca8e43e5.txt`, ADAMW section `unresolved:`) reports for
`enc.0.moe.body.w_up`, `w_gate`, `dec.0.moe.body.w_up`, `w_gate`: "its sign update's RMS operator norm outgrows its tested gain
(claims.NORMALIZED_UPDATE_OPERATOR's floor), so `grown-map near identity` at that gain is false and the stream's grown-map
response is not certified". Source: `tensor_engine/rules.py:409-422` `grown_operator` (None = refuted where even the largest
tested gain, P_eff = 1, is below the floor), `solve.py:6939` `_grown_maps`, `:3386-3401` `_decide_grown_operators`,
`:6976` `_grown_operator_issues`; claim `tensor_engine/claims/grown_map.py:17` `NORMALIZED_UPDATE_OPERATOR` (floor terms
fan_in/2 and fan_in − fan_out/2, exponent reading n = N^f, m = N^o); `assumptions.py:866` `GROWN_MAP_NEAR_IDENTITY`, `:887`
`SIGN_UPDATE_OPERATOR`; `rules.py:352` `update_gains`.

The routed expert matrices are `experiments/models/deepseek.py:99-113`: `routed_ff = active_width // granularity`, so the expert
fan_out (`n32_2` in the rendering's shape column) carries granularity^-1: it **shrinks** along the granularity axis. Hypothesis
to test, not to assume: along an axis where a fan's exponent o is negative, the floor term f − o/2 exceeds the ceiling f
(claim (a)), which is impossible for m ≥ 1, so the refutation is an artefact of reading a bounded axis (G ≤ active width) as
unbounded; or else it is a true statement that the grown map is not near identity at that lr along granularity.

## Targets
1. **Decide the V4.1 refutation.** For a stacked routed expert (E experts × G granularity, k·G selected of E·G, hidden
   active/G, fan_in n), under Adam (sign-like update over the member's routed positions P_eff = B·k/N tokens), derive the
   RMS operator norm of the update and its tested gain along width, experts and granularity, at finite sizes with m ≥ 1.
   Is `grown-map near identity` at the derived lr true or false along granularity? If true, the refusal is an engine bug:
   give the corrected reading. If false, say what the engine must change (the lr exponent along granularity, or a stated
   regime boundary at G ~ active width) and whether any V4.1 coefficient changes.
2. **General rule for shrinking fans.** Every claim whose exponent reading takes fan exponents as arbitrary reals
   (grep `claims/` for `counts=("fan_in", "fan_out")`, `terms_kind`) silently assumes the fans stay ≥ 1. Give the general
   principle: how the engine should read a dim whose size falls along an axis (it is bounded by another dim it divides;
   asymptotics along that axis are only meaningful up to the range where the size hits its floor; `TrainingScale.axis_ranges`
   and the trace's axis ranges exist). Which readings change sign or become vacuous at o < 0 (the operator floor (b)/(c),
   Bai–Yin √m + √n, CLT √fan_out terms, flat rank min(fi, fo))? List the shipped claims affected and what each should report.
3. **Is granularity a well-posed axis at all?** Complete-μE / granularity papers (`docs/papers/complete_mue.md`; check every
   attribution against `docs/papers/`) scale granularity with active width fixed. Say which limits are well-defined (e.g. joint
   rays with width growing faster than granularity, where the hidden still grows) and what the engine should do on a pure
   granularity ray.
4. **Engine rule.** File:line changes; predicted change on V4.1's AdamW and DEEPSEEK_V41 renderings (does `unresolved:` empty?)
   and on `tests/golden/derivation/moe.txt`; an executed test (a stacked-expert toy where the expert hidden shrinks with
   granularity: measured RMS operator of the Adam update and its tested gain against the derivation) with a negative control
   (a matrix whose fan_out genuinely grows slower than its fan_in, where the floor must still refute a too-small gain).
5. **Lean.** If the fix needs a statement (e.g. the claim restricted to o ≥ 0, or the finite-size floor), give it, reusing
   `formal/TensorEngine/Proofs/GrownMap/Core.lean`.
