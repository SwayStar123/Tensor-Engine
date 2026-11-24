# Hard problem, round 3: block 0's token readers, and a width-transfer test that can actually fail

**Repo:** SwayStar123/Tensor-Engine (private). CLAUDE.md is binding: theory only, nothing fitted, constants from closed
forms or quadrature over the declared law, every assumption explicit. Read with `git show <ref>:<path>`. No builds or
training on the owner's PC; CPU numerics on your own machines are fine.

## Givens (don't re-derive; treat as established, and flag anything you find wrong)
- **Round 1:** `results/pro_answers/HARD_crossover_demo-claude.txt` on `claude/modest-planck-s9gabm`.
- **Round 1's independent referee:** `results/pro_answers/verify/HARD_crossover_demo.md` on `cl-ref-crossover-demo`.
  It confirmed that "no width drift" cannot be derived, and rejected [0, +0.17] as a bound.
- **Round 2:** `results/pro_answers/HARD_crossover_demo_2-claude.txt` on the same branch, with `verify/hard_crossover_demo_2/`.
  - Step-1 statistics don't determine drift (the matched-pair counterexample).
  - The collapse mechanism: writers amplify the stream's mean over positions, with a width-free per-step rate.
  - R15's structured-cotangent estimand is a proved 1-D integral; demo-shape P_eff for w2/wq/wk/wv/wo.
  - Joint rows are not additive.
  - The demo's widths sit below the loaded token count, so its drift test can't separate an exponent error from
    finite-size effects.
- **Measured at the demo shape:** branch `cl-probe-demo-fans`, `results/pro_answers/verify/probe_demo_fans/REPORT.md`
  and `logs/tables.md`. The shipped Engine arm on real text, 3 seeds, widths 256/512/1024.
  - 24 of 29 reads collapse: fans <= 43 from step 8 and <= 27 from step 16, inside tau.
  - **Block 0's token-input readers `wq`/`wk`/`wv` never collapse:** fans about 40-300, excursions to about 2600.
  - Block 0's `w1`/`w3` rebound to about 120-280 by step 32.
- **Running in parallel** (don't duplicate): an independent referee of round 2, whose verdicts will appear as
  `verify/HARD_crossover_demo_2.md` on `cl-ref-crossover-demo-2`. Engine emission of the crossover is in PR #418.

## Targets (hardest and most valuable first)
1. **Block 0's token readers in training.**
   - Why do `wq`/`wk`/`wv` (and the w1/w3 rebound) not collapse while every deeper read does? Derive their trained fan
     as a function of step, the token law (Zipf-like plus the loaded-token count), B, S, lr, beta1 and beta2, under
     checkable premises.
   - Is there a floor? Does it scale with width?
2. **Their weight in the lr optimum, the open core of O1.** For a real network, not a frozen-feature toy, how much
   does a single read group's crossover move the loss-optimal base lr? Either a functional (for example, through each
   group's share of the loss decrease, or its curvature contribution) under stated premises, giving the drift
   contributed by block 0's token readers at the demo shapes, or a proof that no group-local statistic determines it,
   with the minimal extra quantity that would.
3. **A width-transfer test that can fail informatively.** The current drift test can't separate an exponent error from
   finite-size effects. Design the test the demo SHOULD register instead. Options to weigh, or better ones:
   - widths above the loaded token count;
   - a per-group lr-sensitivity probe;
   - a paired comparison against a planted wrong exponent (a power analysis: can the test tell the engine's exponent
     from exponent +/- 1/4 at the demo budget?);
   - testing transfer of the loss at the transferred lr rather than drift of the optimum.
   Give its statistic, null, power at the owner's budget (2^27 tokens, 40 seeds Engine/SP, 3 muP seeds), and what each
   outcome would mean.
4. **The engine rule:** whatever from 1-3 the engine should emit or refuse, with Stated texts.
Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true replacements.
Do this problem by breaking it into smaller parts, with a fable or opus agent on each piece. Manage a swarm: judge by
difficulty, upgrade the model when a piece fails, and use opus or even sonnet where it's straightforward. Do the best
possible version of the solution, not the minimum that meets the bar. Write
`results/pro_answers/HARD_crossover_demo_3-claude.txt` on a pushed branch.
