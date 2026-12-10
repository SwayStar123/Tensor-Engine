# Decay coherence: plan (2026-12-10)

Problem: todo "Decay coherence" (docs/todo.md ~1219 on origin/master 878daeeac3). Replace the user's
`DecayRun.coherent` and the asserted `RunCoherence` / `RUN_DEPTH_COHERENCE` by derivations where theory allows;
state the rest with exact wording.

## Working hypothesis (manager's, to be tested, not given to the H-workers)

- K_a with a mean: for g_t = mu + xi_t and a linear step, K_a = r_f (1+a)/(1-a) + (1 - r_f) K_a^0 exactly, r_f the
  filtered mean share. Coherent (K_a(1-a) = Theta(1)) iff per-step SNR >> 1 - a = lr wd, i.e. samples in the decay
  memory B / (lr wd) >> B_simple = tr Sigma / |G|^2 (McCandlish).
- On the engine's iso-horizon family (A ~ sigma D^-1/2, c = lr wd D/B fixed) the ratio SNR / (lr wd) is invariant
  along batch and duration: coherence is a base-run property there.
- Nonstationary drift caps the coherent sum at the drift's correlation time (DMFT two-time kernel): not graph-decidable.
- Muon: a low-rank mean under a full-rank noise keeps only above-BBP directions; the mean's Frobenius share ~ k / n,
  so coherence can fail with width. The engine's entrywise correlation map misses this.
- Depth rho_T: init writes independent, learned writes correlated through the shared backward signal; g follows
  from the depth limit (alpha = 1 continuum vs alpha = 1/2).

## Workers (Sonnet, background, read-only; outputs in this directory)

| id | task | output |
|---|---|---|
| A | engine audit: every use of the coherence inputs and what each decides; release models' affected groups | audit.md |
| L | literature: exact quotes (Wang & Aitchison, Kosson et al., McCandlish, critical batch, Malladi SDE, Power Lines, Straight-to-zero, Andriushchenko et al.) | literature.md |
| H1a, H1b | two independent attempts: window coherence for SGD / momentum / Adam / sign / Lion; phase boundary; axes | H1_a.md, H1_b.md |
| H2a, H2b | two independent attempts: Muon / orthogonalised steps, matrix-level coherence, low-rank mean | H2_a.md, H2_b.md |
| H3a, H3b | two independent attempts: depth write coherence rho_T and its drift g from infinite-depth limits | H3_a.md, H3_b.md |
| R1 | adversarial referee of the RESULT.md draft (break each theorem) | referee_adversarial.md |
| R2 | cold referee (no context beyond RESULT.md and the code) | referee_cold.md |

Hard parts (H1, H2, H3) get two independent attempts with identical prompts; the manager reconciles them.
Counterexamples are asked of every H worker and of A (release models).

## Synthesis

Manager writes RESULT.md (< 300 lines): definitions, theorems with marked hypotheses, the decision procedure, the
stated premises (exact text), release-model effect, open problems. Referees R1 and R2 review it; must-fix items are
folded in.
