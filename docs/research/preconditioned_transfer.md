# Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales

## Citation
- Shikai Qiu*, Zixi Chen*, Hoang Phan, Qi Lei, Andrew Gordon Wilson (NYU). NeurIPS 2025.
- arXiv:2512.05620 (pinned v2; `docs/papers/precond_transfer.md:239`). Code + wandb logs released.

## Core idea
Give a short, general recipe for deriving μP learning-rate (and damping ε) scaling for *any* optimizer, including
matrix-preconditioned ones (Shampoo, SOAP, Muon, AdaMuon) with blocking and grafting, plus CompleteP-style depth
scaling. Key simplification: init and gradient scales are optimizer-independent, so the μP condition reduces to one
algebraic equation: choose η (and ε) so that Q(G)x' = Θ(1), with G = δxᵀ rank-1, δ = Θ(1/d_out), x = Θ(1),
xᵀx' = Θ(d_in). Empirically μP improves transfer for all optimizers but can show finite-width drift (high stable
rank of preconditioned updates late in training; SOAP's dense eigenbasis updates); blocking and explicit spectral
normalization fix this. For compute-optimal runs, independent WD should scale as 1/width. With μP + 1/width WD,
The TeX reports near-1.4× speedups over AdamW for all three optimizers from 190M to 1.4B (`docs/papers/precond_transfer.md:243`); with SP the speedup vanishes.

## Setup / notation
- MLP: h_ℓ = W_ℓ x_{ℓ−1}, x_ℓ = φ(h_ℓ), f = w_Lᵀ x_{L−1}; W_ℓ ∈ R^{d_out × d_in}. d = width.
- RMS convention: v = Θ(g(d)) means ‖v‖_RMS = Θ(g(d)).
- Blocking: W split into n_out × n_in blocks of size b_out × b_in; n_blk = n_in·n_out = d_in d_out/(b_in b_out).
- Shampoo exponents e_L, e_R (original 1/4, 1/4; "Shampoo²" 1/2, 1/2). SOAP e_L, e_R ∈ {0,1} = which sides are
  rotated. Grafting Q1#Q2: direction of Q2, Frobenius norm of Q1.
- Depth: residual branch multiplier 1/L (α = 1, CompleteP); parameters outside residual blocks use L = 1.

## The exact rules (Table 1 / Table 2)
Per-layer LR η and damping ε as functions of (d_in, d_out, L, b_in, b_out, n_blk). Bias: d_in = 1.

| optimizer | η | ε |
|---|---|---|
| SGD | d_out/d_in | – |
| Adam / SignSGD | 1/d_in | 1/d_out (width); 1/(L d_out) with depth |
| Shampoo (e_L, e_R), blocked | (d_out/d_in)^{1−(e_L+e_R)} / ( L^{2(e_L+e_R)−1} · n_blk^{e_L+e_R} ) | d_in / (L² d_out n_blk) |
| SOAP (e_L, e_R), blocked | b_out^{e_L/2} b_in^{e_R/2} / d_in | b_out^{e_L/2} b_in^{e_R/2} / (L d_out) |
| Muon | √(d_out/d_in) | (1/L)√(d_in/d_out) (ε in G/(‖G‖_F + ε)) |
| AdaMuon | 1/d_in | √(1/(d_in d_out)) (ε in Adam denominator on orthogonalized grad) |
| Grafting Q1#Q2 | η_{Q1} | (1/η_{Q2})√(d_out/d_in) (grafting ε, normalizes ‖Q2(G)‖) |

Special cases:
- Unblocked Shampoo: n_blk = 1 ⇒ η ∝ (d_out/d_in)^{1−e_L−e_R} (reproduces Ishikawa & Karakida). Shampoo ε is in
  eigenvalue (gradient²) units: ε_{L,R} = Θ(λ) = Θ(d_in/d_out) (width only).
- Shampoo with b_in = b_out = 1 and e_L+e_R = 1/2 ⇒ Adam: η = 1/d_in. ✔
- SOAP specializations (width only): Adam (e=0,0): η 1/d_in, ε 1/d_out; left-only: √b_out/d_in, √b_out/d_out;
  right-only: √b_in/d_in, √b_in/d_out; two-sided: √(b_out b_in)/d_in, √(b_out b_in)/d_out. Unblocked two-sided
  SOAP (b = d): η = √(d_out/d_in) (same as Muon), ε = √(d_in/d_out) (= size of the single nonzero rotated-gradient
  entry, B.6).
- Muon per-layer multipliers relative to hidden (for Muon-with-Adam-embedding setups): hidden exponent 0,
  embedding (d_in fixed) ∝ √d → LR ∝ d^{1/2}, readout (d_out fixed) ∝ d^{-1/2}.
- Depth: SOAP, Muon and AdaMuon LR have no L factor. SOAP and Muon ε pick up 1/L, Shampoo ε picks up 1/L², and
  AdaMuon ε has no L dependence (`docs/papers/precond_transfer.md:240`).

### Init (optimizer-independent, B.1)
σ_ℓ = Θ(1/√d_in,ℓ) for ℓ < L (d_in = 1 for the input layer ⇒ Θ(1)), σ_L = Θ(1/d) for the readout (or zero init).
Readout must be Θ(1/d) because after training Δx_{L−1} is aligned with w_L (backprop makes it a function of w_L),
so f = w_Lᵀx sums coherently (LLN) — this holds for every optimizer.

## Derivation principle (μP condition for general optimizers, Sec 3.1, App B)
1. Consider one step, batch 1, on input ξ; evaluate change on generic ξ'. Momentum/EMA ignored (don't change width
   exponents); B, t = Θ(1).
2. Scales at init (all optimizers): δ = ∇_h L = Θ(1/d_out) entries (backprop through readout w_L = Θ(1/d) then
   through Θ(1/√d_in) hidden matrices preserves it), x = Θ(1), xᵀx' = Θ(d_in) (alignment: x and x' produced by the
   same weights ⇒ correlated ⇒ LLN), δᵀδ = Θ(1/d_out).
3. G = δxᵀ (rank one). Solve η·Q(G)x' = Θ(1).
   - SGD: Gx' = δ(xᵀx') = Θ(d_in/d_out) ⇒ η = d_out/d_in.
   - SignSGD/Adam: entries |G_ij| = Θ(1/d_out) ⇒ ε must be Θ(1/d_out) (reparam ε = ε̃/d_out, ε̃ = Θ(1)) to keep
     G/(|G|+ε) non-trivial; then Q(G) has Θ(1) entries that are a function of (δ_i, x_j); row·x' = Θ(d_in) by LLN
     ⇒ η = 1/d_in. Adam's EMAs add no powers of d.
   - Shampoo: L = δδᵀ(xᵀx), R = x(δᵀδ)xᵀ share unique nonzero eigenvalue λ = (xᵀx)(δᵀδ) = Θ(d_in/d_out) with
     eigenvectors δ, x. Damping must be Θ(λ) for O(1) effect. Q(G) = λ^{-(e_L+e_R)} δxᵀ ⇒ Q(G)x' =
     Θ((d_in/d_out)^{1−e_L−e_R}) ⇒ η = (d_out/d_in)^{1−e_L−e_R}.
   - Blocked Shampoo: block eigenvalue λ_ij = (x_jᵀx_j)(δ_iᵀδ_i) = Θ(b_in b_out/d_out²); the n_in column-blocks
     contribute coherently (iid with non-zero mean) ⇒ Δh_i = η λ_ij^{-(e_L+e_R)} δ_i b_in n_in ⇒
     η = (d_out/d_in)^{1−e_L−e_R} (n_in n_out)^{-(e_L+e_R)}.
   - Muon = Shampoo without accumulation, e_L+e_R = 1/2 (UVᵀ): η = √(d_out/d_in). Its ε normalizes G by
     ‖G‖_F + ε with ‖G‖_F = ‖δ‖‖x‖ = Θ(√d_in/(L√d_out)) ⇒ ε ∝ (1/L)√(d_in/d_out).
   - Grafting: if both Q1(G), Q2(G) have O(1) stable rank, ‖·‖_F ∝ ‖·‖_2, so Q1#Q2 has the same spectral scale as
     Q1 ⇒ use η_{Q1}; grafting ε must match ‖Q2(G)‖_F.
   - SOAP: rotate G into eigenbases of L, R: G̃ = ‖δ‖‖x‖ e1 e1ᵀ, a single nonzero entry g = Θ(√(d_in/d_out));
     Adam-ε must be Θ(g) ⇒ ε ∝ √(d_in/d_out); Q_SOAP(G) ∝ δxᵀ/(‖δ‖‖x‖) ⇒ Q x' = Θ(√(d_in/d_out)) ⇒
     η = √(d_out/d_in) (unblocked). Blocked version per Table.
4. **Spectral-norm equivalence (B.7)**: Q(G) is left-aligned with δ and right-aligned with x, so ‖Q(G)x'‖ is governed
   by the spectral norm; the condition ‖ΔW‖_2 = Θ(√(d_out/d_in)) (Yang, Simon, Bernstein 2023) is an equivalent
   characterization for all these optimizers.
5. **Batch > 1, steps > 1 (B.8/B.9)**: with B, t = Θ(1), G has O(1) nonzero singular values all Θ(√(d_in/d_out)),
   so exponents are unchanged; Shampoo with B > 1 is still a Tensor Program ⇒ deterministic infinite-width limit.
6. **Depth (App C)**: with 1/L branch multipliers and Θ(1) feature learning per block, gradients inside blocks are
   δ = Θ(1/(L d_out)) ⇒ δᵀδ = Θ(1/(L² d_out)) ⇒ λ ∝ 1/L²; redo algebra: Shampoo
   η ∝ L^{1−2(e_L+e_R)}(d_out/d_in)^{1−e_L−e_R}, ε ∝ d_in/(L² d_out). Adam (e_L+e_R = 1/2, blocks of 1): η has no L
   factor (matches CompleteP α=1: L^{α−1} = 1), ε ∝ 1/(L d_out) (matches CompleteP m_N^{-1}m_L^{-α}).

## Weight decay (Sec 3.4)
- μP prescribes Θ(1) *independent* weight decay (per-step shrink η·λ constant); empirically for compute-optimal
  training (20 TPP, FineWeb) the optimal independent WD scales ≈ 1/width for Muon, Shampoo, SOAP (and AdamW,
  following Xiao 2024). At these sizes, tokens ∝ width roughly, so 1/D WD ≈ constant τ_EMA.
- Constant *coupled* WD with μP-Adam (η ∝ 1/d) happens to give independent WD ∝ 1/d — which is why "constant WD"
  works for AdamW but is wrong for Muon (whose hidden η is width-independent).
- IsoFLOP (varying TPP at fixed FLOPs): μP LR plus *constant* independent WD is optimal (consistent with Bergsma
  et al.).

## Assumptions (→ engine knobs)
- Width-only asymptotics with B, t = Θ(1) (`time_regime = finite_steps`); momentum/EMAs ignored.
- Alignment xᵀx' = Θ(d_in) (LLN) and δ aligned with readout.
- **Low stable rank of updates** (Θ(1)): critical for Frobenius/RMS-normalized optimizers (grafting, AdaMuon, Adam's
  RMS). The paper shows this fails late in training for matrix preconditioners (stable rank grows ~ d^κ, κ≈1),
  causing optimal LR to drift upward with width. Knob: `update_stable_rank_model ∈ {O(1), min(d, tB)}` or
  enforce spectral normalization.
- Damping parameterized relative to the relevant eigenvalue/gradient scale (ε in gradient or gradient² units).
- Depth: α = 1 with Θ(1) per-block feature learning.
- Attention logit 1/d_head (μP), not 1/√d_head.
- WD policy: `independent_wd ∝ 1/width` (empirical, compute-optimal) vs `constant` (μP) vs `constant τ_EMA`.

## What an engine needs
1. A generic **optimizer-transform scale calculus**: represent Q as a composition of primitives on the rank-1
   (or rank-r, r = O(1)) gradient δxᵀ: elementwise normalization (sign/Adam), left/right Kronecker preconditioning
   with power e (eigenvalue λ = ‖δ‖²‖x‖²), orthogonalization (UVᵀ: equivalent to e_L+e_R = 1/2), Frobenius
   normalization, rotation to eigenbasis + elementwise, blocking (per-block eigenvalues, coherent sum over blocks),
   grafting (norm transfer). Each primitive maps (scale of δ, scale of x, d_in, d_out, block sizes) → scale of Q(G)
   entries and its spectral norm.
2. For every primitive with a damping ε, the rule "ε ∝ the quantity it is added to" (gradient entry, eigenvalue,
   Frobenius norm, rotated entry).
3. Then η := target / (Q(G) spectral action on aligned x') with target Θ(1) feature change (or Θ(1/L) per block and
   depth coherence ⇒ Θ(1) after L blocks, which yields the L factors).
4. Optional **finite-width correction**: spectral normalization of each update to exactly √(d_out/d_in) (online power
   iteration, 2 mat-vecs/layer/step); embeddings: RMS-normalize the full embedding update (one-hot inputs ⇒ each
   row is a d_in=1 "matrix").
5. Stable-rank tracker (diagnostic) to warn when RMS/Frobenius-normalized updates will under-shoot spectral norm.

## Empirical claims (validation targets)
- OpenWebText, 100M tokens, vocab 96 (so full preconditioners on embed/readout), depth 3, d_head 64, MLP ratio 1,
  widths 128→4096, zero-init readout and output projections: μP stabilizes optimal LR vs SP for Muon, Muon-Adam,
  AdaMuon, Shampoo, Adam#Shampoo, Adam#Shampoo², SOAP. Coordinate check at step 10 passes except SOAP.
- Optimal LR drifts upward with width under μP for AdaMuon and grafted Shampoo (late-training spectral undershoot);
  blocking (b=128) or spectral normalization restores transfer (Fig 3).
- Depth 3→192 (width 128), 1/L branches: stable LR and early Δh for all optimizers (Fig 4).
- Muon-Kimi (0.2·√max(d_in,d_out) RMS matching) and "Adam μP for Muon" (1/d_in) fail to transfer (App G).
- Compute-optimal FineWeb 20 TPP: μP near-optimal to D=2048 from D=256; spectral norm reduces LR sensitivity;
  optimal independent WD ∝ 1/D (Fig 5).
- Llama 190M→1.4B (32 layers, width 512→1536, batch 128×1024 tokens): the TeX says all three optimizers achieve
  near-1.4× over AdamW; per-optimizer figure values are not in the TeX (`docs/papers/precond_transfer.md:243`).
  Doubling/halving scaled LR or WD never helps beyond 0.1% noise floor (H.3).
- Optimal TPP: Adam 9.6 vs Muon 7.4 (ratio ≈1.3, consistent with compute multiplier).
- Base HPs (190M): Adam LR 4e-3, β=(0.9, 0.98), WD 2e-4 (independent), warmup 0.2; Muon LR 8e-3, embed/readout Adam
  LR-mult 1.6, β1 0.95; Shampoo LR 2e-3, mult 32; SOAP LR 3.2e-2.

## Limitations / disagreements
- μP's infinite-width model mis-predicts expressive preconditioners at realistic width/batch (stable rank grows;
  SOAP's rotated update is dense). Their LR rules are asymptotic, not finite-width exact.
- WD: μP says constant independent WD; data says 1/width at compute-optimal; Complete(d)P says constant τ_EMA
  (η·λ ∝ B/D). These coincide only when tokens ∝ width.
- Slow downward drift of optimal LR with scale in compute-optimal runs (possibly horizon effect, Everett et al.) —
  "at larger scales our LR scaling may break down"; suggests a power-law correction on top of μP.
- Depth analysis only for α = 1; no batch/horizon rules; β's not scaled.
- Small batch (0.12M tokens) ⇒ speedups likely a lower bound. Model sizes ≤ 1.4B.
- SOAP unblocked readout inconsistent even with spectral norm; fixed by using Adam in readout.
