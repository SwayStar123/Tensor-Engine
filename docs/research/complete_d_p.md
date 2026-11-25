# Complete(d)P — Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration

## Citation
- Bruno Mlodozeniec, Pierre Ablin, Louis Béthune, Dan Busbridge, Michal Klein, Jason Ramapuram, Marco Cuturi (Apple).
  Dec 2025. arXiv:2512.22382 (v1, 26 Dec 2025).

## Core idea
Unify four scaling axes in one AdamW parameterization: width and depth (a corrected CompleteP, extended to QK-norm),
plus batch size and training duration via an SDE-limit argument (Malladi et al. 2022 extended to AdamW weight decay,
plus a new "iso-horizon" rule for token count). Then show that *per-module* hyperparameters (LR, WD, ε, β1, β2, init
scale, residual multipliers — 79 HPs for 13 module types + per-depth factors) found by trust-region random search on
a 50M/1.6B-token proxy transfer through this parameterization to a 7.2B/143B-token run (~600× FLOPs) with a 1.32×
speedup over transferred global HPs. Per-module HPs are factorized as type × depth × SDE(T,B) × CompleteP(N,L).

## Notation
- Ratios vs base: m_N (width), m_L (depth), m_B (batch size), m_D (tokens / data size). Training iterations ∝ m_D/m_B.
- Residual: h^{ℓ+1} = h^ℓ + m_L^{-α} F_ℓ(h^ℓ), α ∈ [1/2, 1].
- Base values: σ_b (init std), η_b (LR), ε_b, λ_b, β_{1,b}, β_{2,b}.
- AdamW is PyTorch-style (decay multiplied by LR): θ ← θ − η(m̂/(√v̂+ε) + λθ).

## The exact rules (Table 1). Brackets = what CompleteP had instead.
Width/depth columns multiply a base value; the batch/duration factor applies to **every** row of the group.

### Multipliers
| | μP (TP V "Table 3" variant, no output multiplier) | Complete(d)P |
|---|---|---|
| MHA residual | x + MHA(x) | x + m_L^{-α} MHA(x) |
| MLP residual | x + MLP(x) | x + m_L^{-α} MLP(x) |
| Unembedding forward | unaugmented | unaugmented [CompleteP: ×m_N^{-1}] |

### Init variances (base σ_b²)
| tensor | μP | Complete(d)P |
|---|---|---|
| Input embedding | ×1 | ×1 |
| Hidden weights | ×m_N^{-1} | ×m_N^{-1} |
| Hidden biases / norms | ×1 | ×1 |
| Unembedding LN | ×1 | ×1 |
| Unembedding weights | ×m_N^{-2} | ×m_N^{-2} [CompleteP: ×1 with 1/m_N forward multiplier] |
(no batch/duration dependence)

### Learning rates (base η_b), then × √(m_B/m_D) for all rows
| tensor | μP | Complete(d)P |
|---|---|---|
| Input embedding | ×1 | ×1 |
| Hidden weights | ×m_N^{-1} | ×m_N^{-1} · m_L^{α−1} |
| Hidden biases / norms (incl. QK-norm) | ×1 | ×m_L^{α−1} |
| Unembedding LN | ×1 | ×1 |
| Unembedding weights | ×m_N^{-1} | ×m_N^{-1} [CompleteP: ×1 with 1/m_N multiplier] |

### AdamW ε (base ε_b), then × √(m_D/m_B) for all rows
| tensor | μP | Complete(d)P |
|---|---|---|
| Hidden weights / biases / norms | ×m_N^{-1} | ×m_N^{-1} · m_L^{-α} |
| QK-norm gains/biases (shared across heads) | NA | ×m_L^{-α} [CompleteP: NA] |
| Input embedding | ×m_N^{-1} | ×m_N^{-1} [CompleteP: ×1 — the bug] |
| Output (unemb) weights / biases / norms | ×1 | ×1 |

### Weight decay (base λ_b, PyTorch-coupled), then × √(m_B/m_D) for all rows
| tensor | μP | Complete(d)P |
|---|---|---|
| Hidden weights | ×m_N | ×m_N |
| Unembedding weights | ×m_N | ×m_N |
| Rest (embeddings, biases, norms) | ×1 | ×1 |

### Adam momenta and steps
- (1 − β1) = (1 − β_{1,b}) × m_B/m_D; (1 − β2) = (1 − β_{2,b}) × m_B/m_D.
- Training iterations ∝ m_D/m_B.

## Derivation principles
### Width (App B) — from μP facts (TP IV / IVb)
Under μP hidden (pre)activations are Θ(1), backpropagated grads wrt hidden (pre)activations are Θ(1/N), both
asymptotically iid. "Adam ε must match the gradient scale of that tensor" (Yang & Littwin 2023).
- **Input embedding ε ∝ 1/N (B.2)**: gradient wrt embedding output is Θ(1/N) and input is one-hot (Θ(1)), so
  gradient entries are Θ(1/N) ⇒ ε ∝ m_N^{-1}. CompleteP had ×1.
- **QK-norm gains (B.1)**: q̂_ij = m_j q_ij + b_j with parameters shared across N_heads = Θ(N) heads (width scaled
  by adding heads at fixed d_head). Gradient ∂L/∂m_j = Σ_i (∂L/∂q̂_ij) q_ij = (1/N) Σ_i [N ∂L/∂q̂_ij · q_ij];
  the bracketed rescaled terms are Θ(1) and ~iid ⇒ LLN ⇒ gradient is Θ(1) in width ⇒ ε Θ(1) in width, and LR has
  no width factor (vector param, Adam). Depth factors follow block rules (ε ∝ m_L^{-α}, LR ∝ m_L^{α−1}).
  General principle: **a parameter shared (broadcast) across a width-scaling axis gets its gradient summed over that
  axis** — the engine must track broadcast axes.
- **Unembedding reparameterization (B.3)**: For Adam, a forward multiplier c is equivalent (up to precision) to
  init variance × c², LR × c, ε / c. CompleteP's 1/m_N output multiplier is converted to init var ×m_N^{-2} and LR
  ×m_N^{-1}; ε is *not* changed because in the multiplier-free form the unembedding gradient is Θ(1) ⇒ ε Θ(1).
  (CompleteP's ε_base for unembedding with its multiplier would have needed ε ∝ 1/m_N — Complete(d)P: "derived incorrectly"; CompleteP's appendix had ε ∝ 1/N, only its v2-v3 table was wrong.)
  Motivation: removes the explicit logit multiplier so fused/Cut-Cross-Entropy kernels can be used.

### Depth
Inherited from CompleteP (see completep.md): LR ×m_L^{α−1} for everything inside residual branches (weights, biases,
norms), ε ×m_L^{-α} (gradient scale inside branches), no depth factor on WD, embedding/unembedding untouched.

### Batch size — AdamW SDE (Sec 2.2)
Simplified RMSProp-W model: gradients g_k = g + σ e_k (e_k iid N(0,I)); in the small-batch limit noise dominates
(σ ≫ ‖g‖), so the preconditioner ≈ σ:
θ_{k+1} = θ_k − η(g_k/σ + λθ_k) = θ_k − (η/σ)(g + λσθ_k) − η e_k.
This is Euler–Maruyama for dΘ_t = −(1/(ησ))(g + λσΘ_t)dt + dW_t with step η² (θ_k ≈ Θ_{kη²}).
Invariance of the iterate distribution θ(m_k k; m_η η, m_λ λ, m_σ σ) requires
**m_k m_η² = 1, m_η m_σ = 1, m_λ = m_η**. Batch ×κ ⇒ m_σ = κ^{-1/2} ⇒
**η' = √κ η, λ' = √κ λ, steps' = steps/κ** (the paper prints k' = κk — clearly a typo given m_k m_η² = 1 and
iterations ∝ m_D/m_B). From Malladi et al.: 1−β ∝ κ, and ε ∝ σ ∝ κ^{-1/2}.
- **AdamLH** (original decoupled AdamW, θ ← θ − ηg/σ − λθ): m_λ = m_η² ⇒ λ ∝ κ (doubling batch doubles WD).
- Compatible with Wang & Aitchison's τ_EMA = B/(ηλD) = const (here ηλ ∝ B ⇒ τ const), but more specific (fixes η
  and λ separately). Same WD rule as Compagnoni et al. / Bergsma et al. but from a different principle.

### Token horizon — SDE iso-horizon rule (Sec 2.3)
- Observation: at fixed batch, optimal LR falls ≈ 1/√ρ when iterations grow by ρ. Bjorck et al. instead fit 0.32 for
  models ≥760M (`docs/papers/token_horizons.md:80-87`).
- Interpretation: keep the SDE integration horizon fixed and only change the signal-to-noise ratio. Increasing
  tokens by raising batch at fixed iterations only improves SNR (no HP change needed; Fig 14 shows near-perfect LR
  transfer). Combining that with the batch rule to re-express any (B, D) gives the table factor √(m_B/m_D) on η and λ,
  √(m_D/m_B) on ε, m_B/m_D on 1−β, iterations ∝ m_D/m_B.
- Net effect at fixed batch and ρ× tokens: η, λ ×ρ^{-1/2}; ε ×ρ^{1/2}; 1−β ×ρ^{-1}.
- The η, ε, β and step factors are Malladi's batch rule with κ = m_B/m_D; the ε factor differs from the engine's along
  D (`adam_eps_duration.md`).

### Per-module factorization (Eq. 3)
log ψ_{m,ℓ}(T,N,L,B) = log ψ_type(m) + log ψ_depth(ℓ) + log ψ_SDE(T,B) + log CP_m(N,L), for ψ ∈ {η, λ, ε, 1−β1,
1−β2, σ_init} (plus residual multipliers). |M|·L free multipliers → |M| + L. Depth multipliers are transferred to a
new depth by linear interpolation in ℓ/L (justified as discretization of a continuous depth-limit schedule for
α ∈ [1/2, 1]).

## Assumptions (→ engine knobs)
- `depth_alpha` α ∈ [1/2, 1] (both work here).
- `width_axis = heads` (width scaled by head count at fixed d_head) — determines that QK-norm params are shared
  across a scaling axis. If width scaled by d_head instead, the QK-norm rule changes.
- `adamw_variant ∈ {pytorch_coupled, loshchilov_hutter_decoupled}` — changes WD batch exponent (√κ vs κ).
- `sde_regime`: batch small enough that AdamW ≈ SDE discretization (noise-dominated gradients, small effective step);
  expected to break at large batch (beyond critical batch).
- `schedule`: results with fixed cosine schedule; iso-horizon rule may be schedule-specific.
- Width/depth from asymptotic μP facts (Θ(1) activations, Θ(1/N) backward grads, asymptotic iid).
- Output layer has no multiplier (reparameterized form) — requires the Adam multiplier↔(init, LR, ε) equivalence.
- Norm layers pre-norm + QK-norm; z-loss mixed into CE.

## What an engine needs to reproduce this table
1. All of CompleteP's rules (residual multiplier, inside/outside-branch distinction, depth coherence).
2. **Gradient-scale tracker per tensor** = (forward input RMS) ⊗ (backward signal RMS) with LLN summation over any
   axis the parameter is broadcast over (bias over tokens is not width; QK-norm gain over heads *is* width). ε := that
   gradient scale.
3. **Adam multiplier equivalence**: (multiplier c) ≡ (init std × c, LR × c, ε / c) — so the engine can move between
   gauges (with/without output multiplier) and must move ε consistently. This is where CompleteP v2-v3's table had a typo (appendix right; fixed in v4).
4. **Optimizer-dynamics layer (SDE)**, independent of architecture: given noise model σ ∝ B^{-1/2}, find exponents
   of (η, λ, ε, 1−β, steps) keeping the SDE (drift/diffusion/horizon) invariant; separately encode the AdamW
   implementation (coupled vs decoupled decay) since that changes m_λ.
5. **Horizon rule** as an explicit policy: "iso-horizon, SNR-only" — i.e., the token-count axis is mapped through
   "increase batch at fixed steps (no change)" + "batch rule" rather than derived from first principles.
6. Composition: final value = product of independent multiplicative factors from (width, depth) × (batch, tokens) ×
   tuned per-module constants. The engine should keep these factors separate and auditable.

## Empirical claims (validation targets)
- LR transfer across width (Fig 2) and depth for α=1/2 and α=1 (3 seeds); α=1/2 slightly better optimal loss at
  largest depth (3.023 vs 3.050).
- Batch-size LR transfer requires √ rule (Fig 3); WD transfers only as λ/√κ "effective WD" or with the full SDE rule
  (Fig 4).
- Fixed-batch horizon scaling: optimal LR ∝ 1/√(tokens ratio) (Fig 5, 0.8B–32B tokens); scaling tokens via batch at
  fixed steps transfers LR ~perfectly (Fig 14, 250M model).
- Scaling-law comparison (Fig 6): with SDE horizon rule, fitted law has lower irreducible term than CompleteP-only.
- Optimal LR schedule at short horizon is never a prefix of longer-horizon optimum (4,842 piecewise-constant
  schedules, 121M GPT-2) — schedules don't transfer greedily.
- QK-norm improves stability but removing it does not break depth transfer (Fig 13), contra CompleteP.
- Transfer quality vs proxy size: 58M proxy incurs a small penalty at 483M; ≥136M proxies essentially none (Fig 12).
- Per-module HP landscape: near-invex but with sharp, module-dependent divergence cliffs (orders-of-magnitude
  different per module); random search and GP-BO struggle; trust-region random search (log2 box radius 1, shrink
  0.7 after 100 non-improving trials, 100 parallel) beats a CMA-ES variant.
- Per-module (79 HPs) at 50M: global HPs need 2.3× longer to match; transferred to 1.3B/26B tokens: 27% speedup;
  to 7.2B/143B tokens: 1.32× speedup + better downstream. Depth-Kronecker factorization captures ~all gains of fully
  uncoupled per-layer LRs; per-depth multipliers give notable extra gain over per-type only.
- Baseline global sweep (2048 trials, 50M, 33 TPP): best 3.34 nats; grids given in App D.2.

## Limitations / disagreements / hand-waving
- **vs CompleteP**: (1) input-embedding Adam ε should be ×m_N^{-1} (CompleteP ×1); (2) QK-norm rules added;
  (3) unembedding multiplier reparameterized away; (4) α=1/2 does transfer (CompleteP said it doesn't; CompleteP's
  released code used one ε for all weights).
- **vs "How to Set the LR for Large-Scale Pre-training"**: that paper applies this exact table to Qwen3-MoE at 12B/500B
  tokens and finds the fitted (non-transfer) LR beats μTransfer, and that per-module LR tuning gives no gain at scale
  (opposite of this paper's per-module finding). Possible confounders: WSD vs cosine, MoE, QK-norm balancing modules.
- **vs preconditioned-optimizer paper** (`docs/papers/precond_transfer.md:28, 131-133`): that paper finds independent
  WD should scale as 1/width under compute-optimal training (empirical; it never writes the update equation, so the
  comparison below is conditional on our reading of its decay convention). Here, per-step shrink for hidden matrices is η·λ ∝ (m_N^{-1}·√(m_B/m_D))·
  (m_N·√(m_B/m_D)) = m_B/m_D, i.e. total shrink over training (steps ∝ m_D/m_B) is constant = constant τ_EMA.
  The two agree when tokens ∝ width at fixed batch (the regime of their experiments); they diverge when width and
  tokens are decoupled (Complete(d)P says width alone should not change η·λ; the 1/width rule says it should).
  The engine should treat "WD couples to width" vs "WD couples to horizon" as a policy knob.
- SDE rules are asymptotic in small effective step; no quantitative validity bound; horizon rule is a hypothesis
  validated only for cosine schedules and one dataset (RedPajama).
- The typo k' = κk in Eq. 2; the √ batch rule for ε and β only stated via the table.
- Per-module search is expensive (6,730 A100-h at 50M); gains shrink slowly with scale — unknown whether from
  imperfect finite-size transfer or an asymptotic effect.
