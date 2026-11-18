# Pre-registration: which depth rule transfers the base lr on Block AttnRes?

Committed before any sweep run (a 4-run, one-seed pilot at L = 4 fixed only the grid's starting centre, -7.5).

## Models (`models.py`, width 64, head dim 16, vocab 256)

- **attnres**: Kimi K3's Block AttnRes wiring as in `experiments/models/kimi.py` (`AttnResLayer`, `K3AttnResBlock`,
  `KimiK3`: zero-init pseudo-queries `q_mixer`, `q_mlp` per layer and `q_out`, RMS-normalised keys, the shipped
  `depth_stack` / `depth_read` / `depth_push`), one layer per block, with QK-norm rotary causal attention and a dense SwiGLU
  MLP (11d/4) in place of KDA / MLA and the LatentMoE: the full Kimi block is 0.5 s/step at L = 4 on one core, too slow.
  Depth L = number of blocks.
- **prenorm**: the same layers on a plain pre-norm residual stream (the control).

Data: byte-level Python standard-library source (`experiments/xarch_common.python_source`, split by file; train /
val / test). Adam (betas 0.9, 0.99, base ε 1e-8, no weight decay), batch 32 × 64 bytes, 400 steps, 5% warmup + cosine.
Val loss on 256 fixed held-out windows selects; test is reported alongside.

## Arms (depth exponents per group; every arm uses the engine's init, groups and width coefficients)

All arms are the engine's trace → derive → `parameterize(MultiplierFree)` → `init_` / `param_groups`, then each
parameter's init, lr and ε are rescaled by (L/4)^(e_arm − e_engine). So the arms coincide at L0 = 4 and differ only in
their depth exponents. Exponents as dumped from the engine and `run.arm_exponents` (trace base depth 1):

| group | engine (attnres) | engine (prenorm) | CompleteP α=1 (both models) | μP |
|---|---|---|---|---|
| wo, w2 (branch outputs) init / lr / ε | 0 / 0 / −1 | −1 / −1 / 0 | −1 / −1 / 0 | 0 / 0 / 0 |
| wq wk wv w1 w3, block norms, `q_mixer` `q_mlp` init / lr / ε | 0 / 0 / −1 | 0 / 0 / −1 | 0 / 0 / −1 | 0 / 0 / 0 |
| embedding ε | −1 | 0 | 0 | 0 |
| everything else (head, final norm, `q_out`) | 0 | 0 | 0 | 0 |

Sources: engine = derivation output (`unresolved == []`). CompleteP = `docs/papers/completep.md` §4.1 Table 1, α = 1:
branch multiplier m_L^-1 (folded into the branch-output matrices in the multiplier-free gauge: init, lr × L^-1, ε
× L^-1 / L^-1 = 1), hidden and Pre-LN lr no depth factor, residual-block ε m_L^-1, embedding / unembedding / final LN
none. On AttnRes it is applied by analogy (wo, w2 write the block sum as a residual branch writes the stream; the
pseudo-queries are in-block vectors like the Pre-LN gains). μP: no depth rule.

Consequences fixed now:
- prenorm: engine ≡ CompleteP on every exponent, so they are one run set (reported as "engine = CompleteP").
- attnres: engine ≡ μP on init and lr; they differ in ε only. μP is run at L = 16 only, as a check that ε is inert
  (also read from each run's end-of-training max ε / RMS √v).
- attnres: CompleteP − engine = L^-1 on wo / w2 init and lr: 1 octave at L = 8, 2 at L = 16.

## Predictions (optimum base lr drift, octaves, from L = 4)

| model | arm | L = 8 | L = 16 |
|---|---|---|---|
| attnres | engine (= μP on init/lr) | 0 (|drift| ≤ ½) | 0 (|drift| ≤ ½) |
| attnres | CompleteP | up, in (0, +1] | up, in (0, +2]; predicted miss (> +½) |
| prenorm | engine = CompleteP | 0 | 0 |
| prenorm | μP | down, in [−1, 0) | down, in [−2, 0); predicted miss (< −½) |

Why the engine gives AttnRes no depth factor (its derivation; `depth_read` / `depth_stack` / `depth_push` docstrings):
at a zero query a read is the uniform mean of its n ≈ L sources. A branch update moves its block's sum (one stack entry)
by Θ(1); a later read sees every entry's change with weight 1/n, summed coherently over the L blocks: Θ(1). A plain
residual stream sums the branches with weight 1, so it needs the L^-1 that AttnRes's 1/n already supplies. Backward,
each entry gets 1/n of a read's gradient from each of ~L later reads: Θ(1). Stated assumptions it rests on include
`uncorrelated depth sources`, `query update as a readout`, `depth coherence policy`, `norm eps dominance`.
If the engine is right, CompleteP by analogy updates the branch outputs L/4 too little; if CompleteP is right, the
engine's (and μP's) branch updates are L/4 too large and the engine arm's optimum drifts down.

## Grid and analysis

- log2 base lr on a half-octave grid; each cell starts with 5 points centred on its model's L = 4 optimum (L = 4: on
  −7.5) and adds 2 points past an edge while the seed-mean val minimum sits on it (bounds −13, −2). Seeds 0, 1, 2 at
  every point. A diverged run scores ln 256.
- Optimum: vertex of a quadratic in log2 lr fitted to the seed-mean val loss over the argmin ± 1 octave (5 points);
  clamped and flagged if not convex or outside. Per-seed optima by the same fit give the SE (sd/√3), drift SE =
  √(SE_L² + SE_4²).
- Regret: the fitted val loss at L at the transferred lr (the L = 4 optimum) minus the fitted minimum at L.
- **Pass:** |drift| ≤ ½ octave at both L = 8 and 16 (point estimate, 3 seeds, ± SE reported). **Clear miss:**
  |drift| − 2 SE > ½.
- **Power (the test can fail):** prenorm μP must clearly miss at L = 16. If it does not, a ×4 on the branch outputs is
  not resolvable at this size and the AttnRes verdict is "underpowered", whatever the AttnRes drifts are.
- **Verdict:** engine supported if attnres-engine passes and attnres-CompleteP misses upward; CompleteP supported if
  attnres-CompleteP passes and attnres-engine misses downward; otherwise inconclusive (both pass: the loss is flat to
  the ×4 at this size; both miss: neither rule transfers here).
- Budget: about 12 CPU-hours, so cells run in the order of `sweep.CELLS`; anything not run is reported as not run.
