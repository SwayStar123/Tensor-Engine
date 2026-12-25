# F200-V23e blind hand derivation (written before reading engine output)

Model: pre-norm transformer, width d, heads H = d/d_h (d_h fixed), QK-norm = per-head RMSNorm on q,k with learned
gain g (size d_h), mHC: n residual streams (n fixed, O(1)), per layer H_pre (1×n), H_post (n×1), H_res (n×n,
Sinkhorn-normalised doubly stochastic) computed from the (normalised, flattened) stream by small linear maps
phi (n·d → n²+2n) plus static biases, with scalar gates alpha.
Exponents are powers of d (fan_in = d for hidden matrices). Attention scale 1/d_h (fixed, d_h O(1)), so width only via d.

Convention: μP "table 8" style with all multipliers on the parameters, init variance as written; lr per Adam/AdamW
(scale-invariant) and Muon (spectral, scale-invariant, update spectral norm ~ lr·sqrt(fan_out/fan_in) shape factor
applied).

| parameter | init std | multiplier | AdamW lr | Muon lr (with sqrt(out/in) shape factor in lr) |
|---|---|---|---|---|
| embedding (vocab→d) | 1 | 1 | 1 | n/a (Adam) → 1 |
| hidden matrices W_q,W_k,W_v,W_o,W_up,W_down (d→d) | d^-1/2 | 1 | d^-1 | 1 (shape factor sqrt(out/in)=Θ(1)) |
| QK-norm gains g_q,g_k (vector, d_h, per head) | 1 (init 1) | 1 | 1 | Adam on vectors: 1 |
| RMSNorm gains (pre-norm, d) | 1 | 1 | 1 | 1 (Adam) |
| unembedding (d→vocab) | d^-1/2 with mult d^-1/2 (i.e. effective out ~ 1/d) | d^-1 (or init d^-1 with mult 1) | d^-1 (μP) | Adam: d^-1 ; Muon: d^-1/2·... see note |
| mHC phi maps (n·d → n²+2n) | d^-1/2 | 1 | d^-1 | 1 (out/in = 1/d → shape factor d^-1/2) |
| mHC static biases b (n², n) | 1 | 1 | 1 | 1 |
| mHC gates alpha (scalar) | 1 | 1 | 1 | 1 |

Key reasoning:
- QK-norm: q,k are normalised per head, so logits q·k/d_h are Θ(1) regardless of W_q,W_k scale; the gain is a d_h-vector
  (O(1) size along width) acting elementwise → behaves like a bias/vector param: Θ(1) init, Θ(1) Adam lr. W_q,W_k
  become scale-invariant downstream (RMSNorm), so the μP 1/d attention scaling is NOT needed (1/d_h with fixed d_h is
  fine; the 1/sqrt vs 1/d question disappears because q,k have fixed norm). W_q,W_k themselves: the norm makes the
  output invariant to their scale, so any init exponent is admissible for forward stability; maximal update still
  requires their update to move normalised q by Θ(1) relative to its Θ(1)-norm-per-coordinate value: relative
  update ΔW x / W x = Θ(1) → with init d^-1/2 the standard hidden-matrix lr d^-1 (Adam) / 1 (Muon). If init is
  changed, Adam lr must scale with init std ·d^-1/2 (scale invariance) — i.e. lr ∝ σ_init·d^{-1/2}.
- mHC: H_res is doubly stochastic from Sinkhorn, so its entries are Θ(1) and spectral norm ≤ 1 independently of d;
  it mixes n streams (n fixed) and introduces no width factor. The coefficient logits come from phi applied to the
  RMS-normalised flattened stream (fan_in n·d): phi is a d→O(1) readout-like matrix. For its output (the logits) to be
  Θ(1) at init with a correlated input it would be readout-like (init d^-1 / mult d^-1/2 μP-wise); with an
  input-independent init (CLT) logits are Θ(1) at std d^-1/2. Updates: phi's gradient is correlated with the input
  (LLN), so Adam update moves logits by lr·d → lr ∝ d^-1. That is the readout rule: init d^-1/2 for CLT stability but
  output scale after training dominated by the update: I state init std d^-1/2 (CLT, mHC paper uses small init /
  alpha gate ~0.01) and Adam lr d^-1; for Muon the shape factor sqrt(fan_out/fan_in) = d^-1/2 makes the spectral
  step give logit change Θ(1)·d^-1/2·sqrt(d) = Θ(1) → Muon lr exponent 0 with shape factor, i.e. d^-1/2 raw.
- Unembedding: standard μP readout, output multiplier d^-1 (or init d^-1), Adam lr d^-1 under init-d^-1/mult-1 form;
  ambiguity between abc-equivalent forms. Muon on readout: usually not used (Adam); if Muon: d^-1/2 shape factor.
- AdamW weight decay: decoupled wd·lr product should be Θ(1/steps) relative → wd exponent = -(lr exponent): hidden
  wd ∝ d (if wd multiplies lr, i.e. torch AdamW wd·lr ∝ 1); independent wd for vectors: 1.
- Depth not studied here (fixed L).
