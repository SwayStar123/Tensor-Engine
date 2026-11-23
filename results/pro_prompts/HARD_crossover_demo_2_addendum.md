# Addendum to HARD_crossover_demo_2: the independent referee of round 1 has reported

Read `results/pro_answers/verify/HARD_crossover_demo.md` and `HARD_crossover_demo.d/` on branch `cl-ref-crossover-demo`
(4b3318525). Treat its verdicts as givens, and where it rejects a round-1 claim, don't rebuild on that claim.
- **Stands:** "no width drift" is not derivable. The step-1 fans reproduce on the shipped Engine arm at 256 x 1024
  (w1/w3 82-83, w2 98-100, head 89/122, wv 61-64, wo 6-7, wk 75-79), and at 256 sequences the targets' unigram sets
  the count.
- **Trained collapse:** confirmed for blocks 1-3 and the head (h <= 13 from step 8, w2 up to 26). At the demo shape it
  happens in steps 4-7. It ALSO appears under pure-noise training, later, so the mechanism is open: that is target 2.
- **Rejected or narrowed:**
  - [0, +0.17] is not a bound. Trained block-0 token readers reach h 71-274 at the demo batch (F +0.15, Q +0.29).
  - The first-doubling clause is irrelevant: the gate reads only the OLS slope over four widths.
  - The lr-optimum slope's realistic error is +-0.11 and excludes nothing.
  - In the engine rule, "two-term batch reading" is false under T1.4, R4 refuses the demo's head, and "none on the
    step-one plateau" is unsound.
- **Consequence for target 1 (O1):** a drift prediction must cover block 0's token-input readers in the trained
  regime at the demo batch. They are the read that keeps the drift open.
- **Already being implemented** (don't redo): the demo registers "undetermined" for engine and mup on dense, GDN and
  KDA. A shared-mean collision law in `effective_positions` is in progress in PR #418. Real text reads 46-69, against
  #418's 134.9.
