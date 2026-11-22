# P402: discharge, scope or give a family to `NORM_EPS_DOMINANCE`, the premise on every release coefficient

You are a research mathematician with read access to the Tensor Engine repository (the current directory; read code at
`origin/cl-train-v43` with `git show origin/cl-train-v43:<path>`). Read CLAUDE.md first; it is binding. Do not run
tests, builds, Lean or training; tiny numpy/sympy checks are fine. Edit no file. Put your exact model name on the
first line. Never kill a process you did not start. Label every claim **proved**, **heuristic** or **numerical**. Aim for
the complete end-goal rule, and go beyond the targets where the mathematics leads.

## Why it matters
The narrowing study (`results/pro_answers/HARD_narrowing-claude.txt` on branch `claude/sweet-hypatia-bju5ag`, §4.2)
found that `norm eps dominance` is on every LP-reading field of every release model, with 86 sites on Llama dense. It
has no written alternative, so no per-coefficient narrowing can drop it. It is the single largest blocker to any
release coefficient leaving "stated".

The premise says each sampled row's moment is ≥ ε (`tensor_engine/assumptions.py`, `NORM_EPS_DOMINANCE`, about
:1648–1674 on master). Known facts:
- P151's referee (`results/pro_answers/verify/P151.md`, side finding) showed it is FALSE at init on about 10% of GDN
  position-0 heads.
- At width order 0 it is not needed for the exponents: ε attenuates by a width-free O(1) factor.
- P303 notes radial floors rest on it.

## Targets
1. **Exactly what each consumer needs.** Classify every site that reads it on Llama dense, GDN, KDA and V4.1 (find
   them via `Norm.assumes` and the derivation's `stated` lists) by what the derivation actually uses:
   - the exponent of a normaliser's output;
   - a radial floor;
   - the gradient through the norm;
   - an ε-attenuation constant.

   For each class, give the weakest statement that suffices.
2. **Derive or scope it from structure.** Find a provable sufficient condition for each class, checkable on the graph
   and the declared init law. For example:
   - the moment's width order is > 0, so ε vanishes relative to it;
   - order 0 with ε entering only as a width-free constant;
   - a Gaussian-row lower tail that holds with probability → 1.

   Where it holds, the premise is discharged or narrowed to (op, phase). Where it fails (the GDN position-0 heads),
   give the correct rule with ε kept, as P151's fixed-ε limit does.
3. **A declared alternative family,** for the sites where it stays a premise: the world in which a row's moment is
   below ε. Give the family and the rule the engine would compute in that world, so the narrowing test can test
   dependence on it.
4. **The engine change:** the exact `Stated` replacement, field scopes, the inputs read and the refusal conditions.
   Then say which release coefficients' lists lose it.
5. **A test spec:** executed on GraphModel, with a negative control where a row's moment really is below ε.

Write the complete answer in your reply.
