# Trained CLT for the release models — plan

Goal: the trained CLT at the right rate for dense Llama, DeepSeek-V4.1-Flash, Kimi K3, or the exact failure point.
Inputs (origin/pro-answers): P452 (T3, T4a, T4b + referees), P450, `results/audits/P452_referee_T4.md` (wins over P452),
`results/specs/p450_followups_v2.md` §0 (D0), Task 7(d), §C (O4–O7). Engine: origin/master.

## Working hypotheses (to be proved or refuted, not assumed)

- H1 (O5). Both top-k's select over a **fixed finite set** (experts E; key positions T) by scores that are width
  contractions: a **scalar-level** discontinuity (Θ-level), not a row- or pair-level Outer kernel. If the limit scores
  have no tie, the selection is eventually the limit one and the smooth theorem applies unchanged (n^{−½}).
- H2 (O5). Where the limit scores tie (H_sym router logits; μP-type readout init with zero limit), the selection is
  decided by √n-scale fluctuations: the limit is a mixture, not a deterministic TP limit. Rate and law then differ.
- H3 (O4). A damped zero-limit source moves a MatMul input by r_n → 0; a rescaled program (query the innovation
  u = Δ/r_n) restores (RS) when the limit Gram of (x̊, ů) is nonsingular; Q_ε C^{1,1} costs a remainder r_n²/ε².
- H4 (O7). After one row-level discontinuity the vector rms rate is n^{−¼} exactly when the limit discriminant has a
  density at 0 along a line; a premise of the form E[1/|ρ̊|²] < ∞ (or a separation) restores n^{−½}.
- H5 (O6). T3 Lemma 1.1 + Prop 6.1 lift any fixed-batch CLT whose constants are measurable in δ and whose premises
  hold ν-a.e.; the work is checking the premises' measurability and uniformity.

## Workers (Sonnet, read/think only)

| id | task | output |
|---|---|---|
| G | grounding: every MatMul, discontinuity (level: scalar / row / pair), init law and scaling, ε regime per tensor, damped sources, in the three release models and the engine; quote TP-IVb OuterNonlin | `G_grounding.md` |
| O4a, O4b | O4 independent provers (damped sources, regime (b), engine (RS) decision procedure) | `O4a.md`, `O4b.md` |
| O5a, O5b | O5 independent provers (top-k; margin premise; tied limits) | `O5a.md`, `O5b.md` |
| O6 | fresh-batch lift of T4a Thm A, T4b Thm B | `O6.md` |
| O7a, O7b | O7 independent provers (vector rate after a discontinuous level; nested k ≥ 2) | `O7a.md`, `O7b.md` |
| ADV | adversarial referee: counterexamples against every round-1 claim, from the code, not from the provers' reasoning | `ADV.md` |
| COLD | cold referee of RESULT.md draft | `COLD.md` |

Round 1: G, O4a, O4b, O5a, O5b, O6, O7a, O7b in parallel. Round 2: ADV (and G-derived corrections). Synthesis
`RESULT.md` draft; COLD; fold must-fix; final. Item 5 (trained random backward independence) is written in synthesis
from the round-1 verdicts (it follows wherever a CLT with (RS) holds), checked by ADV and COLD.

## Rules (every worker)

Read and think only; no code, tests, python, lean, lake; no checkout (`git show origin/<b>:<path>`); never kill a
process it did not start; write only its own file here; papers quoted exactly, never from memory; each theorem names
the engine computation or premise it supports; every hypothesis marked; counterexamples hand-checked.
