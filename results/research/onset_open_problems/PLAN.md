# Onset open problems O1–O3, O8–O12 (spec v2 §C): plan

Inputs: `origin/pro-answers` — spec `results/specs/p450_followups_v2.md` (§C), P452 + parts, P450 + T1c + round2,
referee reports `results/audits/P452_referee_T1..T5.md` (win over P452), dichotomy `results/research/generic_dichotomy/`
+ `results/audits/dichotomy_referee.md` (cite its Lemma A / Thm B / Thm T / Thm L, never redo). Code: `tensor_engine/
onset.py` on master and `cl-p448-interval-upper` (#670). O4–O7 belong to another team.

Rules (all workers): read and think only; no code, tests, python, lean, lake; `git show origin/<b>:<path>`, never
checkout; never kill foreign processes; write only the assigned file here; no subagents; web papers quoted exactly.

## Wave 1: provers (10 Sonnet workers, parallel)

| File | Target | Prior | Notes |
|---|---|---|---|
| W01a_O1.md, W01b_O1.md | O1: FB limit S_u/t → c_{u,k}(δ); decide ν(c_{u,k} = 0) = 0 from (graph, token law); vector-χ check vs T1c NA₀/(L) | 1 | two independent provers; A gets candidate routes, B none |
| W12a_O12.md, W12b_O12.md | O12: per-quantity onset, signed / gated (tropical path); F-dominators of unknown sign; polylog window of later T_i; exact finite-K recompute (T2b 3.1(d) fix); gain-1 at \|m\| = 1 | 2 | two independent provers; A gets routes |
| W08a_O8.md, W08b_O8.md | O8: ν(ρ̄_*^{(k)} = 0) = 0 on release-like data ((AN) deep, token patterns, attention); data-uniform p_k(t) ≥ 1 − Ct | 3 | two independent provers; A gets routes |
| W02_O2.md | O2: c_u = 0 → level 2, k ≥ 3, FB | 4 | one prover |
| W03_O3.md | O3: AdamW decay in D* and c_u | 5 | one prover; must read the engine's decay scaling |
| W10_O10_O11.md | O10: exact ε-leader orders (2nd gen, zero variance, row cells, matrices), falling-step history bound (#670 @ 70e2c84); O11: FB regime (b) atoms at k = 2, 3 | 6 | one prover |
| W09_O9.md | O9: mean-type k ≥ 3, Adam / Lion, FB | 7 | one prover |

Shared candidate tool (lead's, unverified; given to A provers and O2 only): first-order coefficients are linear in
the per-group lr multipliers η̂_g with η̂-free group terms, so by Fubini, for a.e. η̂, ν(c = 0) = ν(all group terms
= 0); this turns "a.e. nonzero" into per-group structural-zero questions. Must be checked against what "generic"
means for the engine (tied lr ratios inside a group).

## Wave 2: adversarial referees (after wave 1)

- RA: O1 (both), O2, O3 — counterexamples to every PROVED claim, check engine ties.
- RB: O12 (both) — counterexamples to every PROVED claim; certificate soundness (weak duality).
- RC: O8 (both), O9, O10/O11.
Must-fix items folded by the lead (re-referee where a fix changes a theorem).

## Wave 3

Lead writes RESULT.md (< 350 lines): verdict per target, theorems with marked hypotheses, hand-checked
counterexamples, engine decision procedure + certificate format per result, spec v2 change list, remaining open
problems. Cold referee (fresh worker, RESULT.md + sources only) → must-fix folded.

## Log

- 2026-12-10: inputs read (spec v2, R-T1/T2/T3/T5, P452 §1–2, dichotomy RESULT + referee head); plan written; wave 1
  dispatched.
- Wave 1 done (10 files). Discrepancies for referees: O12 finite K uses |K| max-plus steps (W12a) vs max K + 1
  full-system steps (W12b); O8 one-hot mass exponent (k−1)B (spec) vs (k−1)BP (W08a); O1 C_{k−1} vs FB history
  weights (W01a); O2 Adam k = 3 has t² log(1/t) (W02) vs spec "Θ(t²)"; O9 Adam t² log(1/t) term.
- Wave 2 dispatched: R1 (O1), R2 (O2+O3), R3 (O12), R4 (O8), R5 (O9), R6 (O10/O11).
- Wave 2 done (R1–R6); RESULT.md drafted with all must-fixes folded; cold referee dispatched.
- Cold referee R7: ACCEPT WITH CORRECTIONS; 8 must-fix folded into RESULT.md; SHOULD-FIX listed in §11. Done.
