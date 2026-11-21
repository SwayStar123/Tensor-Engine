# P214 — Balanced (Sinkhorn-normalised) steps over fused row blocks of unequal gradients: V4.1's mHC fn weights

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters (refusal sweep, cluster R5: DeepSeek-V4.1's mHC fused rows under its default optimizer)
V4.1's default rendering (`results/pro_answers/P156-engine-9ca8e43e5.txt:176`, `unresolved:`) reports four `NotDerived`:
"coefficients not derived: enc.0.attn.hc.fn.weight's one balanced step over slices of unequal gradients (getitem_2 L^-2,
getitem_3 L^-1, getitem_4 L^-1): its transform declares no share (`RowBlocks`)", and the same for `enc.0.moe.hc.fn`,
`dec.0.attn.hc.fn`, `dec.0.moe.hc.fn`. The mHC `fn` weight is one matrix whose row slices feed the pre / post / residual maps
with gradients of different depth orders. Source: `tensor_engine/parts.py:72-180` (`row_block_steps`, `_own_shifts`,
`_spanned`, `_accepted`), `calculus.py:318` `RowBlocks` (OWN, POOLED, SPANNED, EQUAL; None = refused when slices differ),
`update_norms.py:292` `Balanced` (Sinkhorn-balanced Nesterov update: rows with norm ≤ τ·mean zeroed, then `iterations` (odd)
alternating l2 normalisations rows first and last, times sqrt(row length); `side`), the V4.1 optimizer assignment
(`P156-engine-9ca8e43e5.txt:4-88`: `hc.fn.weight: balanced / Balanced(rank='full', ..., side='in')`).

## Givens (refereed)
- `results/pro_answers/verify/rowcoupled.md` (rule R for row-slice shares, PR #334): polar T1a/T1b (full row rank: ‖Q_i‖² = m_i;
  innovation-rank limit), the fp32 cut, `ROW_BLOCK_SATURATION`; Shampoo / SOAP / EMA results. Read its verdict table and work
  items; do not re-derive them.
- `docs/findings.md:84` (one exponent per fused parameter is maximal for every slice only where an exchange reconciles them;
  Muon / Shampoo over unequal slices are bracketed, not derived).

## Targets
1. **Balanced's row-block law.** For the executed `Balanced.balance` (alternating row / column l2 normalisation, odd count,
   rows last, after the Nesterov EMA and the τ cut) applied to a matrix whose row blocks have gradient scales g_1 ≫ g_2 ≥ ...
   (here L^-2 vs L^-1 along depth, block sizes from `experiments/models/deepseek.py` mHC), derive each block's step size: is it
   OWN (rows last ⇒ every row unit RMS whatever its gradient: each block's own step), or does the column normalisation couple
   blocks (a heavy block suppressing the light ones' share, SPANNED-like), and how many iterations until rows-last dominates?
   Exact statement for `side='in'` and `side='out'`, with the τ cut (does a light block fall below τ·mean row norm and get
   zeroed? at which depth ratio — that would be a true zero step: say what the engine must report).
2. **Declare `row_blocks` for Balanced** with a proof, or prove no single `RowBlocks` value is right and give the bracket the
   engine should emit (`_spanned` semantics). Include the fp32 cut of rowcoupled.md if relevant.
3. **Engine rule.** File:line (`update_norms.Balanced.row_blocks` and any `parts.py` change); predicted change on the four V4.1
   `hc.fn` rows (lr / wd per slice, whether `unresolved:` loses these four), on the goldens if any use Balanced; an executed test
   through the shipped `EngineOptimizer` on a fused matrix with slices of gradient ratio r ∈ {1, 10, 100, 1e4}, measured
   per-slice step RMS against the derivation, with a negative control (a transform whose blocks genuinely couple, where the
   refusal or bracket must stay).
4. **Lean.** The block-norm statement after rows-last normalisation, reusing `formal/TensorEngine/` row-normalisation /
   `Balanced` claims (grep `BALANCED_UNIT_ROWS`).
