# Hard problem: which assumptions does each coefficient actually rest on?

**Repo:** SwayStar123/Tensor-Engine (private), master 3e44c256d. The verification-status work is on `cl-train-v43` (PR #368).
CLAUDE.md is binding: theory-only, nothing fitted, every assumption explicit. Research files are on branch
`pro-answers` under `results/`; read them with `git show origin/pro-answers:<path>`. No builds or training on the
owner's PC.

## Why this is the bottleneck for "proven"
Every coefficient the engine emits carries a status: proved, derived, stated, conformance-failed or undetermined.
Today each coefficient is charged with every claim and stated assumption its derivation reads anywhere, because no
sound narrowing exists. So all four release models read 100% "stated".

The round-11 sweep removed 3,780 assumption reads, with about 9,300 more predicted, and moved **0** coefficients. A
coefficient can't leave "stated" while any assumption remains anywhere in its derivation. Proving assumptions one at
a time can never show up in the label.

## What failed before
- **P153:** narrowing by *weakening* a premise's rows is unsound. Most premises shrink a term, so the true row under
  failure is tighter. Two exact failures on the shipped MLP-Adam solve:
  - tightening row 16 moves mu[W_h1] although row 16 is outside its dual support;
  - weakening the input layer's update rows moves the hidden init sigma[W_h1].

  See `results/pro_answers/verify/P153.md`.
- **P305:** later-field narrowing is decidable but exponential, so "first-field-only" stayed the release contract
  (`verify/P305.md`).

## Target
A **sound, executable, affordable** per-coefficient narrowing. That means deciding, for each coefficient and each
stated assumption or claim X, whether the coefficient genuinely depends on X. The engine is a deterministic exact-
rational LP over a lexicographic objective (`tensor_engine/solve.py`).
1. **Define dependence correctly.** Candidates:
   - under every alternative premise in X's declared alternative set;
   - under any premise in a declared family;
   - two-sided: tightening and weakening.

   Prove the definition is the one the user-facing status needs: "this coefficient is proven if its own premises are
   proven".
2. **An algorithm.** For example, exact re-solves under declared alternatives, or LP sensitivity on the lexicographic
   face with both directions. Prove it sound: it never drops a premise the coefficient depends on. Give its cost on
   the release models, which have hundreds of names per derivation, and keep that affordable without approximation.
   Where exact narrowing is exponential, give the strongest sound polynomial over-approximation.
3. **What the engine should report.** Spell out the semantics of each status after narrowing. Then say which release
   coefficients would plausibly move: use the R11D sweep's executed name-reads, `verify/R11D.md` and
   `verify/P350.md`–`P361.md`.
4. **A test spec:** an executed differential against brute-force re-derivation on small graphs, with negative
   controls built from P153's two failures.
5. **Lean, a stretch goal:** the soundness theorem for the narrowing over the solver's LP model, stated so that it
   verifies what the engine computes.

Label every claim **proved**, **heuristic** or **numerical**. Give counterexamples and the strongest true
replacements. Write `results/pro_answers/HARD_narrowing-claude.txt` on a pushed branch.
