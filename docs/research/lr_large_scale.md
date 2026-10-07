# How to Set the Learning Rate for Large-Scale Pre-training?

## Citation
- Yunhua Zhou*, Shuhao Xing*, Junhao Huang, Xipeng Qiu, Qipeng Guo (Shanghai AI Lab, SJTU, Fudan). Jan 2026.
- arXiv:2601.05049 (v1, 8 Jan 2026).

## Core idea
Compare two paradigms for choosing the LR of a large run: (1) **Fitting** — directly fit a power law
η*(N, D) for the optimal global LR under standard parameterization (SP) from small runs, made cheap by (a) fitting
loss vs log-LR with a quadratic (invex bowl) to get η* from few LR points and (b) extrapolating loss vs data with
L(D) = L_0 + A·D^{-α} under a WSD constant phase; (2) **Transfer** — μTransfer using the Complete(d)P table (width,
depth α=1, weight decay, token horizon) on a Qwen3-MoE proxy. At a 12B-total / 1.3B-active MoE trained on 500B
tokens, the Fitting paradigm beats μTransfer on MMLU/CMMLU through the stable and decay phases. They also find
per-module LR tuning (embedding, LM head, router, hidden) yields no gain over the fitted global LR, that update RMS
is ≈ uniform (~0.2) across modules under AdamW, and that SP models with QK-norm show no width "blow-up" (the blow-up
reappears when QK-norm is removed). This is an empirical counterpoint paper, not a new derivation.

## The exact rules
### Fitting paradigm (SP, WSD stable phase, AdamW β=(0.9, 0.95), ε=1e-8, batch 4M tokens, seq 4096, WD 0.1)
- Loss vs LR at fixed (N, D): L(η) = a + b·(log η − c)²; η* = e^c (Eq. 2–3). R² > 0.995 per fit.
- Loss vs data at fixed (N, η): L(D) = L_0 + A·D^{-α} (Eq. 4) — used to smooth and to extrapolate to larger D
  (validated: 120B → 200B and 120B → 500B within ~0.004 loss, except for too-small LRs that haven't converged).
- Optimal LR law (Eq. 6): **η*(N, D) = 38.4588 · N^{-0.2219} · D^{-0.3509}** (N = total params, D = tokens; fit on
  Qwen3-MoE 0.5B–7B total, 80B–220B tokens; RMSE criterion; R² = 0.962).
  - Data exponent ≈ −0.35 is close to Bjorck et al.'s fitted −0.32 for models ≥760M
    (`docs/papers/token_horizons.md:80-87`), and shallower than the −0.5 SDE iso-horizon rule.
  - Parameter exponent −0.22 in *total* params (mixing width and depth growth at fixed aspect ratio; the paper keeps
    the width:depth aspect ratio constant in the fitting set).
- Complexity reduction claimed: O(n³) grid over (N, D, η) → O(n_N · n_η) runs + extrapolation in D.

### Transfer paradigm (Table 10 = Complete(d)P Table 1, reproduced verbatim)
- Residual branches × m_L^{-α}, α = 1 (CompleteP recommendation).
- Width init per Malanicki et al. for MoE; everything else per Complete(d)P: hidden init var ×m_N^{-1}, unemb
  ×m_N^{-2}; LR hidden ×m_N^{-1}m_L^{α−1}, biases/norms ×m_L^{α−1}, unemb ×m_N^{-1}; ε hidden ×m_N^{-1}m_L^{-α},
  QK-norm ×m_L^{-α}, input emb ×m_N^{-1}; WD hidden/unemb ×m_N; token-horizon factors √(m_B/m_D) etc. (batch held
  constant so only the D factor is used).
- Weight decay changed proportionally with LR when sweeping ("δλ ∝ δlr").
- Proxy 2B-total (290M active) searched over LR {8e-5 … 2e-3} and init std {5e-4 … 2e-2}; 200B tokens, extrapolated
  to 500B via Eq. 4 and Complete(d)P horizon rule.

### Module-level LR (greedy search, order LM head → router → hidden → embedding, 120B tokens)
| model (total) | global η* | LM head | router (incl. experts) | hidden (attn+LN) | embedding |
|---|---|---|---|---|---|
| 500M | 8.75e-4 | 6.92e-4 | 7.62e-4 | 1.05e-3 | 1.95e-3 |
| 1B | 7.24e-4 | 4.25e-4 | 6.55e-4 | 6.99e-4 | 8.38e-4 |
| 2B | 6.36e-4 | 3.72e-4 | 5.93e-4 | 5.80e-4 | 2.00e-3 |
| 3B | 5.90e-4 | 3.81e-4 | 5.23e-4 | 4.79e-4 | 1.15e-3 |
| 4B | 5.55e-4 | 2.86e-4 | 4.89e-4 | 3.78e-4 | 1.05e-3 |
Loss at module-optimal LRs is within noise of the global-optimum loss (4B, 120B tokens: curves indistinguishable,
Δ<0.01). Note the trends are μP-like anyway (LM head and hidden LRs fall with size; embedding stays high/noisy) but
the loss surface is flat in these directions.

## Derivation principles
None new. Fitting is purely empirical (power law in N, D; quadratic bowl in log η). Transfer follows Complete(d)P.
Their mechanistic analysis:
- **Update RMS**: under AdamW every module's per-step update RMS ≈ 0.2 ≈ √((1−β1)/(1+β1)) = 0.2294 for β1 = 0.9
  (the RMS of an EMA of iid-sign-like normalized gradients) — uniform across embedding, gate, router, norm,
  attention, LM head, in SP and μP alike. They argue this uniformity means no module is under-trained, so no
  per-module LRs are needed.
- **SP stability**: std of (x_t − x_0) for embeddings, attention logits and output logits does not grow with width
  in SP when QK-norm is present; without QK-norm attention logits blow up with width as μP predicts.
- **Data dominates**: internal-state drift is larger along data scaling than model scaling, offered as an
  explanation for |D exponent| (0.35) > |N exponent| (0.22).

## Assumptions (→ engine knobs / caveats)
- WSD schedule; LR fit refers to the constant (stable) phase peak LR; decay phase anneals to 10% with 100B extra
  high-quality tokens.
- Fixed batch size (4M tokens) throughout — batch axis not studied.
- Fixed width:depth aspect ratio in fitting set; N counts total MoE params (not active).
- QK-norm present (this is what makes SP "balanced").
- AdamW with coupled WD 0.1; ε 1e-8 (not scaled).
- μP baseline uses a *single* 2B proxy; errors in proxy tuning (coarse LR/std grids, half-decade spacing) propagate.

## What an engine needs (from this paper)
- Not derivation rules but a **validation harness** and a **fallback/correction model**: (i) quadratic-in-log-LR fit to
  locate optima from ≤7 LR points; (ii) L(D) power-law extrapolation to shorten sweeps; (iii) an optional empirical
  power-law correction on top of transferred LRs (η_transfer × (N/N_0)^{γ_N}(D/D_0)^{γ_D}) when the asymptotic rules
  drift.
- Diagnostics worth building: per-module update RMS (compare to √((1−β1)/(1+β1)) for Adam), std(x_t − x_0) of
  embeddings/attention logits/logits vs width and vs tokens (μP-style coordinate check over long horizons).
- Engine should treat architectural stabilizers (QK-norm) as changing the *effective* geometry: QK-norm pins q,k
  scale, removing the width sensitivity of attention logits that μP's 1/d_head addresses.

## Empirical claims (validation targets)
- η*(N, D) = 38.46 N^{-0.222} D^{-0.351} on Qwen3-MoE (0.5B–7B total, 80–220B tokens); predicts 4B and 12B optima.
- 4B-A0.5B (width-only extrapolation of proxy) and 12B-A1.3B trained 500B tokens: Fitting LR > μTransfer on MMLU,
  CMMLU during stable phase; after WSD decay +1.28% MMLU (42.23→43.51) and +2.23% CMMLU (40.58→42.81).
- Module-wise LRs give no improvement (4B, 120B tokens).
- Update RMS ≈ 0.2 (β1 = 0.9) across all modules and model sizes, with and without μP / QK-norm.
- SP + QK-norm: no width blow-up of attention logits; SP without QK-norm: blow-up reproduced.
- L(D) extrapolation accurate (predicted 2.066 vs actual 2.070 at 500B from ≤120B fit).

## Limitations / disagreements
- **Directly contradicts Complete(d)P** on per-module HP value (Complete(d)P: 1.32× speedup at 7.2B; here: no gain)
  and on transfer quality at scale. Confounders: WSD (Complete(d)P used cosine; its horizon rule is schedule-specific),
  MoE (router/expert data exposure not in Complete(d)P — see Complete-μE), coarse proxy search (LR grid ~3× spacing,
  one proxy size), QK-norm, constant batch with 4M tokens (possibly outside the SDE regime), and extrapolating the
  proxy's own optimum from 200B to 500B tokens.
- The "update RMS ≈ 0.2 everywhere" argument conflates per-entry update RMS (which Adam fixes by construction) with
  the *effect* of the update on features (which μP targets); Adam's RMS being uniform is expected and does not show
  features learn equally — μP's point is about ΔW·x scaling with fan-in. So this is not evidence against μP per se.
- Fitting is only valid within the fitted (N, D, aspect ratio, batch, schedule) family; it has no mechanism to
  handle architecture/optimizer changes — exactly what a derivation engine is for. Fit R² = 0.96 with 3 params on
  5 sizes.
- Dense architectures untested; batch-size and schedule transfer untested.
