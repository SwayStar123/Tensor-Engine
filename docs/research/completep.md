# CompleteP — Don't be lazy: CompleteP enables compute-efficient deep transformers

## Citation
- Nolan Dey*, Bin Claire Zhang*, Lorenzo Noci, Mufan Li, Blake Bordelon, Shane Bergsma, Cengiz Pehlevan, Boris Hanin,
  Joel Hestness (Cerebras, ETH, Princeton, Harvard). 2025.
- arXiv:2505.01618 (v2, 14 May 2025). Reference impl: github.com/EleutherAI/nanoGPT-mup/tree/completep.

## Core idea
Extend μP (width) to joint width+depth scaling of pre-LN transformers. Each residual branch output is scaled by
L^{-α}: h^{ℓ+1} = h^ℓ + L^{-α} F_ℓ(h^ℓ), α ∈ [1/2, 1]. Three desiderata are proposed: (D1) stable init,
(D2) maximal residual-stream update (each block contributes Θ(1/L), embed/unembed Θ(1)), and the new (D3)
"complete feature learning": no layer is lazy (asymptotically linear) w.r.t. any subset of parameters. D1+D2 allow
any α ∈ [1/2, 1]; only α = 1 satisfies D3, hence "CompleteP". The paper also fills in rules the depth literature
had omitted: bias and LayerNorm-gain LRs, AdamW ε, and weight decay, and shows these corrections are *needed*
(α = 1/2 without them is unstable in coordinate checks). Empirically α = 1 gives depth-wise HP transfer (LR and init
std), 11.8% FLOP savings at optimal N:L and 34.4% for the deepest 1.5B models vs μP, and makes narrow-deep shapes
(N:L ≈ 11.8) near compute-optimal.

## Notation
- Width multiplier m_N = N/N_base, depth multiplier m_L = L/L_base (N_base = 256, L_base = 2 in experiments; L counts
  transformer layers, each with 2 residual blocks — MHA and MLP).
- At m_N = m_L = 1 all parameterizations coincide (base model where HPs are tuned).
- "Hidden" = all linear layers in the transformer backbone (QKV, O, MLP up/down).

## The exact rules (Table 1, AdamW, pre-LN transformer)
| quantity | SP | μP | α ∈ {1/2, 1} (CompleteP when α=1) |
|---|---|---|---|
| Emb. init var | σ²_base | σ²_base | σ²_base |
| Emb. LR | η_base | η_base | η_base |
| Pre-LN (block) init var | σ²_base | σ²_base | σ²_base |
| Pre-LN (block) LR | η_base | η_base | η_base · m_L^{α−1} |
| Hidden init var | σ²_base | σ²_base · m_N^{-1} | σ²_base · m_N^{-1} |
| Hidden LR | η_base | η_base · m_N^{-1} | η_base · m_N^{-1} · m_L^{α−1} |
| Hidden bias LR | η_base | η_base | η_base · m_L^{α−1} |
| Hidden WD (PyTorch coupled AdamW) | λ_base | λ_base · m_N | λ_base · m_N |
| MHA residual | X + MHA(LN X) | same | X + m_L^{-α} MHA(LN X) |
| MLP residual | Z + MLP(LN Z) | same | Z + m_L^{-α} MLP(LN Z) |
| Final-LN init var / LR | σ²_base / η_base | same | same |
| Unemb. init var | σ²_base | σ²_base | σ²_base |
| Unemb. LR | η_base | η_base | η_base |
| Unemb. forward | X W_unembᵀ | X W_unembᵀ · m_N^{-1} | X W_unembᵀ · m_N^{-1} |
| AdamW ε (residual blocks) | ε_base | ε_base · m_N^{-1} | ε_base · m_N^{-1} · m_L^{-α} |
| AdamW ε (emb & unemb) | ε_base | ε_base | ε_base |

Notes:
- Embedding init variance is width-independent because inputs are one-hot (footnote: dense input would need a
  fan-in prefactor N_in^{-1/2}).
- Attention logits use QKᵀ/d_head (1/d, not 1/√d) for all parameterizations (μP convention for correlated Q,K).
- Unembedding uses a forward multiplier 1/m_N instead of 1/m_N² init variance + 1/m_N LR (equivalent for Adam
  except ε; see disagreement below).
- Weight decay is PyTorch-style coupled (decay = η·λ·W); ×m_N on λ makes the per-step shrink η·λ width-independent
  for hidden matrices ("independent WD" constant).

## Derivation principles
### D1 stable init ⇒ α ≥ 1/2 (App D.1)
Toy: h^{ℓ+1} = h^ℓ + L^{-α}(1/√N) W^ℓ φ(h^ℓ). Residual norm H_ℓ = |h^ℓ|²/N obeys
H_{ℓ+1} = H_ℓ + L^{-2α} σ² E φ(h)². For ReLU: H_L = (1 + σ²L^{-2α}/2)^L H_0 → H_0 (α > 1/2), exp(σ²/2)H_0
(α = 1/2), ∞ (α < 1/2). So α ≥ 1/2. For α > 1/2 the init-time signal propagation becomes trivial (identity-like);
α = 1/2 keeps nonlinearity-dependent covariance.

### D2 maximal residual update ⇒ η ∝ N^{-1} L^{α−1} (App D.2, E.1)
- Backward signals g^ℓ are strongly correlated across layers (g^ℓ = g^{ℓ+1} + L^{-α}(...)), so layer-sums of
  per-layer contributions add coherently: a sum over L layers is Θ(L), not Θ(√L).
- Sign-GD proxy for Adam: ΔW_ij = η · g_i φ(h_j)/√Z_ij (numerator and denominator scale together ⇒ entries Θ(η)).
  Per block the update adds L^{-α} · η · N · (Θ(1) inner product)/N... summed over L correlated blocks:
  Δh^L ~ L^{-α} · L · N · η. Requiring Θ(1) gives η = η_base N^{-1} L^{α−1} (Eq. 18/31).
- Equivalently each block must move the stream by Θ(1/L): L^{-α}·ΔF_ℓ = Θ(L^{-1}) ⇒ ΔF_ℓ = Θ(L^{α−1}); since
  Adam's ΔW scales with η, η ∝ L^{α−1}.
- Biases inside blocks: Δb = Θ(L^{α−1}) ⇒ η_b ∝ L^{α−1} (no width factor: vector, Adam). Embedding/unembedding
  (outside the residual stack) need Θ(1) changes ⇒ η Θ(1) in L.
- F_ℓ = Θ(1) w.r.t. L requires α ≤ 1 (combined with D1: α ∈ [1/2, 1]).

### LayerNorm gains/biases (App E.2)
- Block LN (inside residual branches): Δg, Δb = Θ(L^{α−1}) ⇒ LR ∝ m_L^{α−1}.
- Paper's Eq. 25 states the *same* Θ(L^{α−1}) for first/last LN, while Table 1 keeps Final-LN LR = η_base — internal
  inconsistency; follow Table 1 (final LN is outside the residual stack, so Θ(1) is the logically consistent value).

### Weight decay (App E.3)
- SignGD-with-decay: ΔW φ(h) = −η[(1/Z)⊙g φᵀ]φ − ηλ h^{ℓ+1}; h^{ℓ+1} = Θ(1). With η = η_base L^{α−1}/N,
  requiring the decay term to be on the same scale as the gradient term gives "λ = Θ_{N,L}(1)", and the paper's
  stated contribution is **no depth correction** to weight decay. The table nevertheless lists λ_base·m_N for hidden
  weights — this is the same statement expressed for PyTorch coupled decay, where the effective shrink is η·λ; the
  appendix derivation is loose about which λ is meant. Engine should model coupled vs decoupled explicitly.
- Weight decay is set in practice by holding τ_EMA = 1/(η_base λ_base n_steps) fixed (Wang & Aitchison), with
  τ_EMA = 0.1407 found near-optimal for all parameterizations.

### AdamW ε (App E.4) — "ε must match the gradient scale"
- Gradient moment scalings: hidden (residual blocks) m_t, √v_t ~ L^{-α} N^{-1}; embedding/readout ~ N^{-1} (with
  unit-variance read-in/readout init and 1/N output multiplier).
- Rule: ε ∝ ε_0 L^{-α} N^{-1} for hidden; ε ∝ ε_0 N^{-1} for read-in/readout (Eq. 40).
- **Table 1 says ε_base (no width scaling) for Emb & Unemb, contradicting Eq. 40** — this is the error Complete(d)P
  fixes for the input embedding. (Complete(d)P also argues the unembedding ε is Θ(1) after reparameterizing away the
  1/m_N multiplier; with the multiplier kept, it should be m_N^{-1} per Eq. 40.)
- Alternative presented: reparameterize read-in/readout with 1/L multipliers and L² init variance so one global ε
  ∝ L^{-α}N^{-1} suffices; then η_{0,L} ∝ L and hidden η ∝ L^{-1}N^{-1} (Eqs. 41–45). (Appears to specialize α=1.)
- Practically: "small enough" ε (1e-16 used) gives consistent dynamics; Fig 8 shows the depth-ε rule widens the good
  ε_base range.

### D3 complete feature learning ⇒ α = 1 (Sec 6)
- Laziness: layer h is lazy w.r.t. θ if |Δh − Δh_lin|/|Δh_lin| = o(1) as N, L → ∞.
- Toy block h^{ℓ+1} = h^ℓ + L^{-α} W²W¹h^ℓ with ΔW^i = Θ(L^{α−1}) (from D2). Taylor expansion:
  first-order term L^{-α}(W²ΔW¹ + ΔW²W¹)h = Θ(L^{-1}); second-order term L^{-α}ΔW²ΔW¹h = Θ(L^{α−2}).
  Ratio = Θ(L^{α−1}) → 0 unless α = 1. General k-th order: L^{-α}·L^{k(α−1)} (Eq. 7).
- So with α < 1 every block becomes asymptotically linear in its own parameters as L → ∞; α = 1 keeps all orders.
- Verified numerically: relative distance from linearization decays like 1/√L for α=1/2 and stays constant for α=1.

## Assumptions (→ engine knobs)
- `depth_alpha ∈ [1/2, 1]` (α). α=1 is CompleteP; α=1/2 is Depth-μP. The engine should expose α and derive all
  depth exponents from it.
- Residual block depth is fixed (each F_ℓ is a bounded-depth network); scaling only the number of blocks.
- Pre-LN transformer; normalization inside branches; LN parameters exist (gain, bias).
- Adam treated as SignGD (momentum and second-moment EMA do not change N, L exponents).
- Backward signals across layers are strongly correlated (coherent sums over depth) — a *depth alignment* assumption
  analogous to width LLN alignment.
- Theory at fixed token count; experiments show it survives compute-optimal (20 TPP) with batch size from a FLOP
  power law (their Eq. 47, empirical fit) — i.e., batch and duration are NOT
  parameterized here.
- Weight decay coupled (PyTorch AdamW).
- Heads: width scaled by increasing number of heads at fixed d_head = 64 (implicit).

## What an engine needs to reproduce this table
1. **Residual primitive** with branch multiplier m_L^{-α} and a notion of "position in residual stack" (inside branch
   vs outside), because LR/ε rules differ for parameters inside vs outside the stack.
2. **Depth accumulation rule**: contributions from L blocks to the stream add coherently (Θ(L) × per-block
   contribution) for updates; at init they add incoherently (variance adds: L · L^{-2α}).
3. **Per-block target**: each block's update contribution to the stream = Θ(1/L); embed/unembed Θ(1).
4. **Optimizer rule (Adam as sign-like)**: ΔW entries = Θ(η) independent of gradient scale; hence η absorbs all
   needed scale. ε must equal the gradient-entry scale of that tensor (gradient scale = forward-input scale ×
   backward-signal scale, where backward signal inside a block is N^{-1}·L^{-α}).
5. **Vector parameters** (bias, LN gain): contraction dim is not width ⇒ no LLN factor N; LR gets only the depth
   factor.
6. **Weight decay rule**: coupled λ scales as 1/η_width-part to keep η·λ constant in width; no depth factor.
7. **Laziness check** (optional diagnostic): compare order of first- vs second-order Taylor terms of block output in
   L — selects α = 1.
8. The output multiplier/LR/init/ε form must respect the Adam symmetry (multiplier c ≡ init×c², LR×c, ε×c).

## Empirical claims (validation targets)
- 300M-token, B=128, λ=0 sweeps, N=256, L ∈ {2..128}: SP, μP, α=1/2 optimal η_base and σ_init drift with depth; α=1
  stable minima (η_base* ≈ 2^{-8}) and loss monotonically improves with depth.
- Compute-optimal (20 TPP) setup: α=1 still transfers and gives lowest loss; η_base = 0.0039, σ_base = 0.02,
  τ_EMA = 0.1407, β=(0.9, 0.95), ε=1e-16, linear warmup then linear decay to 0, ALiBi, ReLU², untied embeddings,
  d_head = 64, FFN 4N.
- Coordinate check (Fig 7): α=1/2 *without* bias/LN LR corrections is depth-unstable; with them both α stable.
- N:L study at 50M/300M/1.5B non-emb params (20 TPP): optimal N:L grows with scale but < ~60; CompleteP saves
  11.8% FLOPs at optimal shape (N=1984, L=32) and 34.4% at deepest (N=832, L=179) vs μP; α=1/2 is *worse* than μP
  (−19.6% / −23.7%). N:L = 11.8 within 1% of optimal for α=1 vs 38.7 for μP.
- Downstream (1.5B): CompleteP best average accuracy (55.2 vs 54.3 μP at optimal shape).
- Laziness toy (Fig 6): distance from linearization ∝ L^{-1/2} for α=1/2, flat for α=1.
- 200 TPP (Table 3): α=1 still best.

## Limitations / disagreements / hand-waving
- **Embedding Adam ε**: Table 1 uses ε_base for embeddings; own Eq. 40 implies ε ∝ m_N^{-1}. Complete(d)P says the
  correct embedding ε is m_N^{-1} (gradient wrt embedding output is Θ(1/N)) and that this mistake breaks thorough
  coordinate checks. Also reported: CompleteP's public implementation applies one ε to all weights, against its own
  recommendation.
- **α = 1/2 transfer**: CompleteP reports α=1/2 fails to transfer; Complete(d)P (with QK-norm and the ε fix) finds
  both α=1/2 and α=1 transfer, and even slightly better loss for α=1/2 at the largest depth. So "only α=1 transfers"
  may be an implementation artifact; D3 is a heuristic, not a theorem about transfer.
- Final-LN LR: Table 1 (Θ(1)) vs Eq. 25 (Θ(L^{α−1})) inconsistent.
- WD derivation informal (λ = Θ(1) claim vs table λ·m_N; coupled/decoupled ambiguity).
- No QK-norm in the architecture; QK-norm gains are shared across heads, which needs a separate rule (Complete(d)P).
- Theory at fixed tokens; no batch/horizon parameterization. EMA-based WD tuning ignores schedule.
- Scaling-law fits over only 3 points; limited to ≤1.5B non-embedding params, AdamW, pre-LN decoder LMs.
- D2 derivation for Adam uses SignGD and ignores ε; the ε rule is argued separately "to match gradient scale".
