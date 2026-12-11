# Adversary brief (limit-calculus research)

Repo /home/user/Tensor-Engine (branch cl-limit-calculus). Read CLAUDE.md. Read-only except your output file; do NOT run
`lake`/`lean`/`lake build` (you may read built oleans' sources only). Your job: BREAK one design for a "prove once,
instantiate" calculus over the per-(architecture × optimizer × limit) Lean proofs in `formal/TensorEngine/Proofs/`.
Read the design (named below) and the census files `census_*.md` in `results/research/limit_calculus/` for context. Do
NOT read the other design.

Attack, with evidence (path:line quotes of actual Lean statements and definitions):
1. Every "X is an instance of general theorem G" / "G already proves this" claim: open G's statement and X's headline
   statement; check hypotheses and conclusion match (convergence mode, regularity class, rank/pivot hypotheses,
   activation class, what the limit object is, executed vs ideal network). Verdict per claim: HOLDS / WEAKER / FALSE.
2. Every "proved once" piece: is it really general, or does its proof secretly need case structure? Look for a
   concrete case in the repo (an existing per-case theorem) the proposed general theorem would NOT cover, and say
   which hypothesis fails.
3. Size estimates: recount from the files (`wc -l`), challenge the "deleted" totals (is the deleted code also used by
   something else? is it engine-read? does a test or generator depend on it — `tensor_engine/claims/`, `tests/`).
4. Optimizer and limit-kind coverage against `tensor_engine/calculus.py` (SGD, Adam, sign, Lion, Muon, clipping,
   momentum, weight decay): which ones does the design actually handle, which are hand-waved?
5. The (L)/(U) lesson (`git show origin/pro-answers:results/research/compute_not_prove/RESULT.md` §0): does the design
   claim computation or a general theorem settles a uniformity/nondegeneracy fact it cannot?
6. CLAUDE.md compliance: "Formal work verifies the engine" (does the design tie anything to the shipped engine, or
   only to TP research?), "Fully general, no special cases", "Proofs replace tests".
Output `results/research/limit_calculus/adversary_<A|B>.md`: a numbered list of breaks, each with severity
(FATAL / MAJOR / MINOR), evidence, and the fix if one exists; then a table of every instance claim with verdict;
then corrected size estimates. Final message ≤ 25 lines.
