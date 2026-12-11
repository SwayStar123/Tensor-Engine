# P454 — G5: program-level characterisations for non-PL NETSOR⊤⁺ with zero pivots and transposes

You are a research mathematician (probability, random matrices, Tensor Programs) helping finish a Lean 4 + Mathlib
formalisation of Greg Yang's Tensor Programs Master Theorems. For Borel / non-PL NETSOR⊤⁺ programs (moment feedback,
arbitrary transposes, zero pivots) the repository has sharp *sufficient* conditions, each with counterexamples to
weaker conditions, but no program-level characterisation. Find the characterisations, or prove that none of the
natural forms exists.

## Setting and givens

Read first, in `/home/user/pa/results/`: the prompt `pro_prompts/P449_tp_master_theorem_leftovers.md` (§1 Setting,
§2 Givens, §3 counterexamples: the definitions of zero pivots, inexact pivots, (H1-comp), (H2)(a'-red), (H2)(b),
Regimes I–III, NCPI, DirFlatFast, OneOrientation, u_P, U_R); the consolidated P446 status in
`pro_answers/P446b-referee.md`; and the certified verdicts of the two P449 rounds:
`pro_answers/P449b2-referee.md` (T2, T3), `pro_answers/P449d2-referee.md` (T6, T7), with the answers they referee
(`P449b-neon.md`, `P449b2-neon.md`, `P449d-neon.md`, `P449d2-neon.md`). Everything they certify PROVED or REFUTED is
a given: cite it by file and number, never re-prove it. The Lean side is described in `/home/user/Tensor-Engine/docs/
formalization.md`, "L4 — Master Theorem coverage", gaps G4, G5, G5a, G5b.

## Targets, in priority order (the OPEN items the P449 referees left)

1. **T2: rank-free convergence at every degree.** A program-level iff for the all-degree rank-free rate (P449 Reduction
   Lemma T2.2: all-degree (H-cont) rate ⇔ MomBddFast ⇔ ZdotSumMomFast). Sufficient conditions T2.4–T2.6 exist; weaker
   ones fail (T2-G, T2-H, 3.2, T2-A). Open: the iff; PL(p ≥ 1) φ with non-PL ψ or non-Lipschitz Φ (obstruction: moment
   tails uniform in ϑ for moment-free globally PL(p) families; the Lipschitz-in-W argument breaks once p ≥ 1);
   bounded-kink-density piecewise expressions (ReLU backward); the reduced-space (H2)(a'-red) version of T2.6.
2. **T3: zero pivots with transposes.** General multi-step Regime II with transposes (cascaded Regime II steps on the
   same matrix; obstruction: the e^{+Cn} smoothing Lipschitz constant amplifies the O(n^{−1/2}) gap ã − E and the
   leverage error); θ-dependent pre-leak opposite-class inputs, or ones behind an earlier inexact pivot; ∀c vs ∃C
   floor for transposed terminal steps; a program-level replacement for NCPI and DirFlatFast; the Regime II–III
   boundary outside the C3 / OneOrientation classes.
3. **T7: feedback with transposes on unbalanced widths.** The moment-free gap between U_R and the polytope
   {M_T ≤ R}; the characterisation for the feedback class (which E_Stein edges decoders make necessary, including
   in(k) = ∅ steps where Zʳ has nonzero mean); necessity in the moving-centre sense.

For each target: either the characterisation with full proof, or a proof that the natural candidate fails (an explicit
program) together with the strongest true statement and the obstruction. Prefer conditions a compiler could decide from
the program and its limit (they will become Lean predicates).

## Working rules (binding)

- You work on paper. Files on this machine: `/home/user/pa` is a read-only checkout of the `pro-answers` branch
  (earlier prompts in `results/pro_prompts/`, answers and referee reports in `results/pro_answers/`);
  `/home/user/Tensor-Engine` is the repository at `master` (Lean in `formal/TensorEngine/`, coverage table in
  `docs/formalization.md` section "L4 — Master Theorem coverage", paper transcriptions in `docs/papers/tp*.md`).
  Modify neither. Never run `pytest`, `lake` or `lean`. Small numeric sanity checks are fine with
  `/home/user/venv/bin/python` (at most 2 cores, 10 minutes each); numerics are evidence, never proof.
- Never kill a process you did not start.
- Write your full answer to the file named at the end of this prompt (Markdown, ASCII or Unicode maths). Write it
  incrementally as you go, so a partial answer survives; the last version of the file is your answer.
- Label every claim **PROVED** (complete enough for a hostile referee), **OPEN**, or **REFUTED** (with an explicit
  counterexample, numbers checked). "Standard arguments" is not acceptable at a central step; cite outside results
  with their exact statement and hypotheses.
- Givens listed below are refereed: use them freely, citing them by file and number. Do not re-prove them.
- Aim at the complete end-goal theorem stated in the Target, not the next increment. If the full goal is out of reach,
  prove the strongest sharp partial result and give a counterexample marking its boundary. Then go further: generalise,
  harden, and say what the most valuable next result would be.
- End with a section "Formalisation plan": for each PROVED result, the Lean statement shape over the repository's
  existing objects (name the Lean definitions and theorems you would build on, after checking that they exist with
  `grep` in `/home/user/Tensor-Engine/formal`), the lemma list in dependency order, and the Mathlib-missing pieces with a
  rough size.

Write your answer to `/home/user/lead/answers/P454-{MODEL}.md`.
