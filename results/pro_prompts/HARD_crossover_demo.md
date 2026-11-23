# Hard problem: does width transfer hold at the release demo's shape? Finite-width sign-step crossover under real text and real training

**Repo:** SwayStar123/Tensor-Engine (private). CLAUDE.md is binding: theory-only, nothing fitted, constants from closed
forms or quadrature over the declared law, every assumption explicit. Read with `git show <ref>:<path>`. No builds or
training on the owner's PC; CPU numerics on your own machines are fine.

## Why this decides the release
The headline demo tunes the base lr once on a small dense Llama (width 256, sequence 1024, vocab 50304) and transfers
zero-shot to widths 256–2048 and to GDN/KDA hybrids, under the protocol in `experiments/demos/PROTOCOL.md`. It is
preregistered with "no width drift".

The release-check diagnosis (`results/pro_answers/verify/release_misses_diagnosis.md` on branch `cl-diagnose-misses`,
scripts under `verify/release_misses/`) found the following.
- **No engine exponent is wrong,** but under the checks' data law (uniform ids, random targets), every hidden matrix
  except `wo` sits far BEFORE a finite-width crossover at all four demo widths. Its first step at width 2048 would be
  0.36–0.43 of the proxy's.
- **The crossover:** a sign step becomes coherent only above fan h ≈ (π/2)·P_eff − 1. The engine assumes P_eff = 1
  position. Measured P_eff is 13–125 at 128 tokens. Evaluated on init kernels at the proxy's shape, it is 2,200–3,900
  for Q/K/V/MLP, 1,198 for the head and 32–48 for `wo`, and it grows with the number of sequences; the demo uses 256.
- **The refereed law** that predicts this is P300's unified observable A² = (1/m)E‖Ux*‖² (`verify/P300.md` on branch
  `pro-answers`). It matches the measured slopes within 0.008, with no free constant.
- **Not decided:** real text, which has more token collisions and shared signal in the targets, both moving the
  crossover to smaller widths; and the trained regime past step 1, under Adam memory.

## Targets
1. **P_eff from the declared token law.** For a declared unigram law (Zipf-like, or the real tokenizer's, given as a
   table), batch B, sequence length S and a declared target-dependence law, derive P_eff for each matrix kind:
   - token-indexed (embedding and head);
   - position-mixed (Q/K/V and the MLP after attention);
   - `wo`.

   Give it in closed form or by quadrature over the declared law, with the crossover fan h for each, and the
   collision and shared-direction effects explicit.
2. **Past step 1 under Adam.** Does momentum or second-moment averaging over T steps raise or lower the effective
   count?
   - Give the crossover as a function of T, β₁, β₂, B and S.
   - Give the trained regime, where the gradient picks up shared feature directions, under stated, checkable
     premises.
   - Is there a horizon beyond which the demo widths sit past the crossover?
3. **The logits' joint first-step change.** This is the head row: the change in the logits under every group's joint
   step. It inherits the hidden-matrix crossover through the backward kernels, which P300 does not cover. Give its
   closed prediction, and the same for the gate's deeper blocks (KDA `f_up` and upstream parts).
4. **What the demo should register.** Either a predicted Engine drift computed from (1)–(3) at the training shape and
   the real unigram law, with an error bar, or a statement that width transfer is undetermined below h, with the
   minimal premise that would decide it. Give the exact numbers at the demo's shapes.
5. **The engine rule.** Emit the crossover for every sign read (P300 work item 3), with P_eff taken from the declared
   token law and batch instead of `positions` = 1. Give the inputs it reads, the `Stated` text and the refusal
   conditions.

Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true
replacements. Write `results/pro_answers/HARD_crossover_demo-claude.txt` on a pushed branch.
