# Many tokens per step (Q ≫ n): plan

**Question.** Every TP theorem behind the engine's width rules takes n → ∞ at fixed Q = B·T (and fixed vocab,
positions, steps). The release trains at Q = 256 × 1024 = 262144 with n ∈ [256, 2048]. Find the asymptotic framework
for (n, Q) → ∞ jointly and decide what it says about the engine's coefficients.

**Rules (all workers).** Read and think only; no code, tests, python, lean, lake. `git show origin/<branch>:<path>`,
never checkout. Write only under this folder. Papers quoted exactly, `docs/papers/` first. Never kill processes.

## Workers (Sonnet, background)

Phase 1, in parallel:

| Id | File | Task |
|---|---|---|
| LA | `lit_A.md` | Proportional / high-dimensional literature: random features, one-step feature learning, high-dim SGD (BAGJ, Paquette et al.), rigorous DMFT for SGD, effective-rank covariance concentration |
| LB | `lit_B.md` | Mean-field / DMFT / μP with data and batch: finite-width fluctuations, scaling-law DMFT, consistency across widths, population-data mean field, TP's fixed quantities, μP at large batch, critical batch |
| EM | `engine_map.md` | Where Q, B, T, tokens enter the engine's exponents and premises; counting arguments that could saturate at min(Q, n); conformance evidence at Q > n |
| PA | `prover_A.md` | Core theorem, prover A (independent) |
| PB | `prover_B.md` | Core theorem, prover B (independent; same brief, neither reads the other) |
| ADV | `adversary.md` | Break it first: a natural training program at Q ≫ n whose width exponent differs from the fixed-Q prediction |
| DP | `demo_protocol.md` | 2(c): Q fixed vs Q/n fixed; what the demos do; crossover functions Φ(Q/n), D/params; protocol change and cost |
| QX | `q_axis.md` | Q as an engine axis: how `sde.py`'s batch / tokens axes and the monomial algebra could carry joint (n, Q) exponents and crossovers |

Phase 2, after phase 1:

| Id | File | Task |
|---|---|---|
| REF | `referee_proofs.md` | Proof referee: checks PA, PB and ADV step by step; adjudicates disagreements |
| COLD | `referee_cold.md` | Cold referee of the RESULT.md draft (no other context); must-fix items folded in by the lead |

## Core theorem target (PA, PB)

For a k-step program (k fixed), mean-reduced loss over Q tokens per step, fresh iid batches or a fixed token set, SGD
and Adam: are the fixed-Q width exponents of (Q1) update entry size and ΔW x (in-batch and fresh; LLN vs CLT), (Q2)
W0ᵀg at training scale, (Q3) batch Gram / update rank min(Q, n), (Q4) Adam's per-entry signal-to-noise, unchanged along
every path Q(n) → ∞? Routes to evaluate: population TP with iterated limits and uniform-in-Q bounds; effective rank of
the token kernel against n; proportional corrections; averaged-Gram (robust) vs spectral / inverse / rank reads
(non-robust). Deliver a theorem with checkable hypotheses, or a precise obstruction.

## Lead synthesis

RESULT.md (< 300 lines): literature table with exact quotes; verdicts on 2(a)–(c); theorem or obstruction;
counterexamples; engine action (axis, premise wording, decided check, or demo protocol change); what this unblocks in
trained-CLT, compute-not-prove and spec v3.
