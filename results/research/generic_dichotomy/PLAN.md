# Generic-constants dichotomy: plan (lead)

## 0. Lead's reading of the problem

P450 proved the dichotomy for polynomial φ / SGD, Muon, SGD + norms / softmax / CE (P2), the fixed-direction class 𝒟
(R2-D Thm D1: two-layer nets at k = 2 along lr rays), the variance-form class (T3 Thm 1.5), and PA under GNA (T1c Thm 3.3);
semialgebraic SA conditional on unverified o-minimal citations (R2-D Thm D4). It located the obstruction at "moving
directions" and "nested outer integrals with moving kinks".

**Lead's new route (to be proved / refuted by the workers): carriers.** Every program variable is a function of
independent standard Gaussian blocks N_j. If each block can be re-parametrised by an affine, c-analytic, invertible map
X_j = D_j(c)N_j + m_j(c, X_{<j}) with linear-growth shifts, such that every argument of every non-polynomial map
(relu, sign, tanh, SiLU, Adam's Q₀, Lion, kinks, moment tests) is a **c-free** Borel function of X, then the constants
enter only the Gaussian chain density of X, whose complexification is dominated by a c-free chain. Dominated convergence
and Morera give analyticity — for any Borel φ, with no smoothness, no Lemma P, no o-minimality, and with outer integrals
(Adam / sign / Lion on hidden matrices, any B, any history) handled because outer functions F(c, r) are holomorphic in c
uniformly in r (the c sits in the column density, not inside the sign). NA becomes c-independent on each component.

Known consistency checks: T3 Prop 1.3 (D = a, non-analytic exactly at a = 0); CE-3a (one coordinate, two different
c-shifts: not admissible, and indeed non-analytic); CE-3b (quadratic shift: not admissible, non-analytic at c = 0).

Obstructions to admissibility the lead expects: (O1) moving direction (one coordinate read in non-polynomial positions
at two non-proportional c-scales with no absorbing carrier: two-layer nets at k ≥ 3, Adam on input layers / biases
feeding a nonlinearity, vector readout under Adam with B ≥ 2); (O2) superlinear shifts (gates / SwiGLU, SGD-trained
gains: Ż terms and updates with product growth); (O3) carrier scales ≡ 0 on a component (structural degeneracy, pattern
changes); (O4) in-law regimes (NA failing on a whole component).

## 1. Shared framework (quoted in every brief)

See the "FRAMEWORK" block in each brief (identical text): TP limit structure, carrier chain (C1)-(C2), Lemma A,
the CF / CH_lin / CH_poly typing rules, admissibility, the good set Ω.

## 2. Work split (≤ 10 workers)

| W | Topic | Depends on | Output |
|---|---|---|---|
| W1 | Lemma A (finite-dim analytic lemma), sharp hypotheses, necessity examples | — | W1_lemmaA.md |
| W2 | Theorem B: program-level typing, induction over the TP recursion, good set, NA c-independence; MLP / resnet / norm members under SGD, Muon, Adam / sign / Lion (incl. outer kernels) | Lemma A as given | W2_programs.md |
| W3 | Transformer primitives: attention (fixed positions), vocabulary CE / LM head, embeddings, gains, gates (SwiGLU), under SGD and Adam: admissible or which obstruction | Lemma A, typing as given | W3_transformer.md |
| W4 | (O1) moving directions: fibre-integration / regular-value route; prove analyticity off closed null set or refute | givens only | W4_moving.md |
| W5 | (O2) superlinear shifts: Fourier / exponential-moment extension of Lemma A; gated nets | Lemma A as given | W5_superlinear.md |
| W6 | Counterexample hunt + stress test of Lemma A / typing; support-boundary zeros with bounded φ | framework | W6_counterexamples.md |
| W7 | Literature: verify (CM1), (CM2) and related integration theorems (web), make R2-D Thm D4 unconditional or say what fails | — | W7_literature.md |
| W8 | (D1) structural zeros, (C) certificate and its computability / decidability, in-law form of the dichotomy | Theorem B as given | W8_certificate.md |
| W9 | Adversarial referee of W1 + W2 + W3 | wave 1 | W9_referee_core.md |
| W10 | Cold referee of RESULT.md | RESULT.md | W10_referee_final.md |

Engine consequences: written by the lead.

## 3. Status log
(updated as workers return)

## Status log (final, 2026-12-10)
- Wave 1 W1–W8 returned; no send-backs needed (every OPEN stated with its obstruction). W9 refereed W1–W4 headline
  claims (M1 CORRECT WITH GAPS, filled); W10 cold-refereed RESULT.md: ACCEPT WITH CORRECTIONS, all must-fix applied.
- Workers used: 10 of 10. Verdict: PARTIAL (see RESULT.md §0).
