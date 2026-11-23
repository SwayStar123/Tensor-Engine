# Hard problem, round 2: the width-drift question at the release demo, past step one and across groups

**Repo:** SwayStar123/Tensor-Engine (private). CLAUDE.md is binding: theory only, nothing fitted, constants from closed
forms or quadrature over the declared law, every assumption explicit. Read with `git show <ref>:<path>`. No builds or
training on the owner's PC; CPU numerics on your own machines are fine.

## Givens (round 1, your own answer; do not re-derive)
`results/pro_answers/HARD_crossover_demo-claude.txt` on branch `claude/modest-planck-s9gabm`, with its scripts under
`results/pro_answers/verify/hard_crossover_demo/`. Its verdict: "no width drift" cannot be registered as derived. At
step 1 on real text, every derivable read is past its crossover at width 256, but the predicted drift is 0 to +0.17
octaves per doubling, depending on which premise picks the lr optimum. Trained fans collapse to <= 12 from step 8 at CPU
shape.
Running in parallel, so don't duplicate them:
- an independent referee of round 1 (its verdicts will come back as `verify/HARD_crossover_demo.md`);
- a demo-shape measurement of the trained fans (O4, O6, O9; branch `cl-probe-demo-fans`).

## Targets (round 1's open items, hardest first)
1. **O1, the lr optimum with feedback.** This decides the sign and size of the drift. Give a functional for the
   loss-optimal base lr under sign-type (Adam/sign/Lion) updates past step one that survives your own toys (F, Q and R
   were each refuted as general statements). It should apply under checkable premises on the declared data law and the
   rendered parameterization. From it, derive the drift per doubling at the demo shapes, with an error bar, or prove
   that no functional of the step-1 statistics determines it (with a counterexample pair), and give the minimal extra
   premise.
2. **O5, the trained Gram.** Derive why the trained fans collapse: a law for the shared feature direction the gradient
   picks up, the cotangent-column dependence T2.1 excludes, and the expectation of the ratio for the accumulated
   estimand. Give the step k* after which the crossover fan is below width w, as a function of B, S, beta1, beta2, lr and
   the declared token law. Is k* small at the demo shape?
3. **O2 and O3, exact estimands.** The estimand for structured cotangents on a mixed Gram (Gamma != I, refused today as
   R15). The laws for `w2` (non-Gaussian product input), `wk`, and exact `wv` and `wo`.
4. **O7, joint rows.** The Llama joint logits row (the change in the logits under every group's joint step) in closed
   form, or the exact kernels it needs and a proof that they suffice. The GDN/KDA hybrids' rows and the KDA gate at
   deeper blocks (rms(delta z_l) of the stream).
5. **The registration.** With 1-4, restate exactly what the demo should register: a predicted interval with its
   premises and refutation conditions, and the engine rule changes (sections 6.3-6.5 of round 1), updated.

Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true replacements.
Do this problem by breaking it into smaller parts, with a fable or opus agent on each piece. Manage a swarm: judge by
difficulty, upgrade the model when a piece fails, and use opus or even sonnet where it's straightforward. Do the best
possible version of the solution, not the minimum that meets the bar. Write
`results/pro_answers/HARD_crossover_demo_2-claude.txt` on a pushed branch.
