# u-μP: The Unit-Scaled Maximal Update Parametrization

## Citation
- Title: *u-μP: The Unit-Scaled Maximal Update Parametrization*
- Authors: Charlie Blake*, Constantin Eichenberg*, Josef Dean, Lukas Balles, Luke Y. Prince, Björn Deiseroth,
  Andres Felipe Cruz-Salinas, Carlo Luschi, Samuel Weinbach, Douglas Orr (Graphcore, Aleph Alpha, Cohere)
- arXiv:2407.17465v3 [cs.LG], 10 Jan 2025 (first version July 2024). Venue not stated in the PDF.
- Code: `graphcore-research/unit-scaling` (PyTorch library: `unit_scaling`, `unit_scaling.functional`, `uu.optim.AdamW`).
  Large-scale code: `Aleph-Alpha/scaling`.
- Builds on: Unit Scaling (Blake, Orr, Luschi, ICML 2023) and μP / Tensor Programs V (+ depth-μP, TP-VI).

## Core idea (one paragraph)
μP fixes *how* hyperparameters must scale with width/depth but says nothing about the absolute scale of
tensors; Unit Scaling fixes the absolute scale (every activation, weight and gradient ≈ unit variance at init,
via static per-op forward/backward multipliers) but says nothing about learning dynamics across sizes.
Because μP is only defined up to the abc-symmetry (a gauge freedom that moves scale between the parameter
multiplier A, init std B and LR C), one can pick the gauge B=1 and A=1/sqrt(fan-in), which is exactly the
Unit Scaling matmul. u-μP = μP in the unit-scaling gauge, plus (i) all non-matmul ops replaced by
unit-scaled versions, (ii) a principled, minimal, near-independent HP set where multipliers attach to
*operations* (non-homogeneous ops and residual merges) rather than weights, (iii) no base-shape HPs,
(iv) an empirically changed embedding LR rule (1/sqrt(fan-out)). Result: default HPs (all α=1) are
near-optimal, a 1-D LR sweep suffices, HP interdependence drops (transfer error 0.03 → 0.005), and
matmuls can be cast to FP8 with a bare `.to(float8)`.

## Exact rules and formulas

### abc-parametrization and symmetry (Eq. 1–3)
- w_0 ~ N(0, B_W^2);  W_t = A_W · w_t;  w_{t+1} = w_t + C_W · Φ_t(∇L_0..∇L_t).
- Scaling rule: A_W ∝ a_W, B_W ∝ b_W, C_W ∝ c_W (width-dependent factors).
- abc-symmetry for Adam (TP-V J.2.1): for any θ>0,
  A_W ← A_W·θ,  B_W ← B_W/θ,  C_W ← C_W/θ   leaves training dynamics unchanged
  (exact for Adam only when ε→0; see engine notes for the general optimizer form).
- Full μP with user HPs and base shape (Eq. 3):
  A_W ← α_W · a_W / a_{W_base},  B_W ← σ_W · b_W / b_{W_base},  C_W ← η_W · c_W / c_{W_base}.

### Table 1 — μP (Adam), weight type by which dims scale with width
| | Input (fan-out ∝ width) | Hidden (both) | Output (fan-in ∝ width) |
|---|---|---|---|
| A_W (param mult) | 1 | 1 | 1/fan-in |
| B_W (init std)   | 1 | 1/sqrt(fan-in) | 1 |
| C_W (Adam LR)    | 1 | 1/fan-in | 1 |

### Table 2 — extended μP implementation vs. u-μP
μP (extended HP set):
| | Input | Hidden | Output | Residual* |
|---|---|---|---|---|
| A_W | α_emb | 1 (or α_attn) | α_out · base-fan-in/fan-in | sqrt(base-depth/depth) |
| B_W | σ_init | σ_init · sqrt(base-fan-in/fan-in) | σ_init | — |
| C_W | η · η̂_emb | η · base-fan-in/fan-in | η | sqrt(base-depth/depth) |

u-μP:
| | Input (embedding lookup) | Hidden | Output | Residual* |
|---|---|---|---|---|
| A_W | 1 | 1/sqrt(fan-in) | 1/fan-in ‡ | 1/sqrt(depth) |
| B_W | 1 | 1 | 1 | — |
| C_W | η / sqrt(fan-out) | η / sqrt(fan-in) | η | 1/sqrt(depth) |

\* residual multipliers applied at the end of each branch (not per linear layer); depth-μP style.
‡ output layer: forward multiplier 1/fan-in, but backward (grad wrt input) uses 1/sqrt(fan-out) to keep
unit gradient scale — allowed because the output layer's input edge is a cut-edge (see cut-edge rule).
u-μP α HPs are attached to ops, not weights, so they are not in this table.

Derivation path (Sec. 4.1, App. I):
1. Drop σ_W and base-fan-in; move α_W to ops. Intermediate (Table 11):
   input A=1,B=1,C=1; hidden A=1, B=1/sqrt(fan-in), C=1/fan-in; output A=1/fan-in, B=1, C=1;
   residual A=1/sqrt(depth), C=1/sqrt(depth).
2. Hidden: apply abc-symmetry with θ = 1/sqrt(fan-in):
   (A,B,C) = (1, 1/sqrt(fan-in), η/fan-in) → (1/sqrt(fan-in), 1, η/sqrt(fan-in)).   (Eq. 4 → Eq. 5)
3. Output: keep A=1/fan-in (deviates from unit scaling in fwd; OK since no downstream matmul);
   fix backward with 1/sqrt(fan-out).
4. Embedding LR: c_emb = 1 → c_emb = 1/sqrt(fan-out) (empirical; Sec. 4.4, Fig. 3). Authors state no theory.

### Unit Scaling recipe (App. E.2) and per-op factors (Table 8)
Notation: α = forward output scale; β_i = backward scale on grad of input i. Derived as reciprocal of the
output std assuming independent unit-variance zero-mean Gaussian inputs and incoming gradients.

- matmul(X,W)=XW, X∈R^{b×d_in}, W∈R^{d_in×d_out}: σ(XW) = sqrt(d_in)·σ_X·σ_W, so
  α = 1/sqrt(fan-in),  β_x = 1/sqrt(fan-out),  β_w = 1/sqrt(batch-size).
  (Three different ideal scales per linear layer: fwd, grad_x, grad_w.)
- attention(q,k,v) = softmax(α_attn · d_head^{-1} · (q kᵀ) ⊙ c_mask) v   (μP 1/d_head, not 1/sqrt(d_head)):
  α = β_q = β_k = β_v = 1 / log_interpolate( 1/(1 + 4 d_head/α_attn^2), 1, sqrt(log(s)/s) ),
  log_interpolate(t, b_up, b_lo) = exp( t·log b_up + (1−t)·log b_lo ), s = sequence length.
  Empirical fit. Limits make sense: α_attn→∞ (one-hot attention picks one value) → scale 1;
  α_attn→0 (uniform causal averaging) → mean over positions k of 1/k ≈ H_s/s ≈ log(s)/s variance.
  Note 1/(1+4d_head/α²) = v/(v+4) with v = α²/d_head = logit variance for unit q,k.
- gated_silu(x_in, x_gate) = x_in ⊙ x_gate ⊙ sigmoid(α_ffn-act · x_gate):
  α = β_in = β_gate = 1 / log_interpolate( 1/(1 + 1/α_ffn-act^2), 1/sqrt(2), 1/2 ).
  Limits: α→∞ gives x_in·relu(x_gate) → std 1/sqrt(2); α→0 gives x_in·x_gate/2 → std 1/2.
- residual_add(x_resid, x_skip) = a·x_resid + b·x_skip, a = τ/sqrt(τ²+1), b = 1/sqrt(τ²+1)
  (τ from the residual scheme below; residual multiplier's backward application is delayed to the base of
  the branch, following Unit Scaling Fig. 3c, so the branch stays unit-scaled regardless of multiplier).
- softmax_xent(x,t) = log_softmax(α_loss-softmax · x)_t :  α = 1,  β = s/sqrt(s−1)  (s = vocab size).
- RoPE: α=β=1 (rotations preserve scale). Non-trainable RMSNorm: α=β=1.
- Worked example of a new op (App. D.2, hardtanh = clip(x,−1,1)):
  y_scale = 1/sqrt(1 − sqrt(2/(πe))),  grad_scale = 1/sqrt(erf(1/sqrt 2)).
  (Check: E[min(x²,1)] = 1 − 2φ(1) = 1 − sqrt(2/(πe)); grad var = P(|x|<1) = erf(1/√2).)
  Pattern: compute fwd/bwd scales independently → apply constraint → scale_bwd on inputs, scale_fwd on outputs.
  Validation: x=randn(2^20); check std(y)≈1 and std(x.grad)≈1 with constraint=None.

### Constraints and the cut-edge rule (App. H, E.2)
- Graph: nodes = forward ops, edges = op outputs. An input edge is a *cut-edge* if deleting it increases
  the number of connected components (in a transformer: embedding-gather output, residual-add output,
  final-norm output, logits, all weights).
- Cut-edge inputs: fwd scale and grad scale may differ freely. Non-cut-edge inputs (inputs to residual
  adds, intermediates inside a branch): fwd output scale and input-grad scale must be *equal*, otherwise
  y = x + f(x) sums a rescaled branch gradient with an unscaled skip gradient → gradient wrong by more
  than a constant factor.
- Choice of the shared value: Unit Scaling (2023) used geometric mean of fwd/bwd; u-μP uses the *forward*
  scale (so every α-HP has the exact interpretation "std of the input to this op"). Default library
  constraint `to_output_scale`. Weight gradients are cut-edges → β_w free (= 1/sqrt(batch)).

### Pre-norm residual reparametrization (App. F) — exact, not approximate
Original: R_0 = r_0 x;  R_l = r_l f_l(R_{l−1}) + R_{l−1};  R_{L+1} = f_{L+1}(R_L), all f_l 0-homogeneous
(pre-norm), so σ(R_l)² = r_l² σ(f_l)² + σ(R_{l−1})² grows.
Unit-scaled ansatz: R̂_l = a_l f_l(R̂_{l−1}) + b_l R̂_{l−1}, a_l² + b_l² = 1, with ratio preserved:
  τ_l² = r_l² / Σ_{i=0}^{l−1} r_i²,  a_l = τ_l/sqrt(τ_l²+1),  b_l = 1/sqrt(τ_l²+1).
Lemma F.1: R̂_l = R_l / sqrt(Σ_{i=0}^{l} r_i²) (induction; needs no unit-scaling of f_l, only the pre-norm
0-homogeneity). Since f_{L+1} is 0-homogeneous, R̂_{L+1} = R_{L+1}: mathematically identical network.
Transformer with r_0=α_emb, r_odd=α_attn-residual, r_even=α_ffn-residual, ℓ=floor((l−1)/2):
  τ_l² = α_attn² / (α_emb² + ℓα_attn² + ℓα_ffn²)          (l odd)
  τ_l² = α_ffn²  / (α_emb² + (ℓ+1)α_attn² + ℓα_ffn²)      (l even)

### u-μP residual HPs (App. G.2)
Residual output decomposed R_L = R^(e) + R^(a) + R^(f), with depth-μP branch multipliers α/sqrt(L/2).
Define α_r = σ(R^(a,f))/σ(R^(e)) (residual-to-embedding ratio, with σ(R^(a,f))² = mean of the two squared)
and α_ρ = σ(R^(a))/σ(R^(f)) (attention-to-FFN ratio). Divide everything by α_e (allowed by final
0-homogeneity) → only (α_r, α_ρ) remain, as expressive as (α_e, α_a, α_f). Under unit scaling
(σ(x)=σ_a=σ_f=1):  α̂_a = α_ρ α̂_f,  α̂_f = α_r sqrt(2/(α_ρ²+1)),  α̂_e = 1.   (Eq. 19–21)
Final scheme (Eq. 22–31), R_0 = c x, R_l = a_l f_l(R_{l−1}) + b_l R_{l−1}:
  a_l² = τ_l²/(τ_l²+1),  b_l² = 1/(τ_l²+1),  c = 1,
  τ_l² = α̂_a² / (L/2 + ℓα̂_a² + ℓα̂_f²)            (l odd, attention)
  τ_l² = α̂_f² / (L/2 + (ℓ+1)α̂_a² + ℓα̂_f²)        (l even, FFN),  ℓ = floor((l−1)/2)
  α̂_a² = α_res-attn-ratio² · α̂_f²,   α̂_f² = 2/(α_res-attn-ratio² + 1) · α_res².
Property: Var(R_l) = 1 for all l at init; (α_res, α_res-attn-ratio) are interpretable ratios.

### HP placement by homogeneity analysis (App. G.1, Table 10)
Rule: a pre-scale α on a unary op h ↦ f(αh) propagates through f if f is k-homogeneous (k>0):
f(αx) = α^k f(x). Walk the graph; the accumulated scale is
- absorbed into a new multiplier at the next *non-homogeneous* op,
- absorbed into a residual multiplier at a *non-unary* op (residual add),
- annihilated at a *0-homogeneous* op (norm) → restart.
Llama walk-through: embedding (absorbed into residual HPs) → RMSNorm (0-hom, reset) → Q,K proj (linear)
→ QKᵀ (2-homogeneous in the shared input) → softmax (non-hom) ⇒ **α_attn-softmax** → V, PV, out-proj
(linear) → residual add ⇒ **α_res, α_res-attn-ratio** → RMSNorm (reset) → up proj (linear) → sigmoid input
(non-hom) ⇒ **α_ffn-act** → product (homogeneous) → down proj → residual add → final RMSNorm (reset)
→ head (linear) → cross-entropy (non-hom) ⇒ **α_loss-softmax**.

### HP sets (Table 3)
- SP: η, σ-scheme. μP: η, σ_init, α_emb | η̂_emb, α_attn, α_out, base-width, base-depth.
- u-μP: η (basic); extended: α_ffn-act, α_attn-softmax, α_res, α_res-attn-ratio, α_loss-softmax.
- Single global η; no per-tensor η̂_W (App. A.4, Fig. 13: per-tensor LR multipliers give little gain;
  embedding is the most promising one to tune).
- Criteria (Sec. 4.3): minimal cardinality, maximal expressivity, minimal interdependence, interpretability.
  σ_W removed via abc-symmetry (θ = σ_W) so weights start at unit scale; α and η remain.
- Why σ_init grouping is bad in μP: std(x_swish) ∝ σ_{W_gate} (linear) but std(attn logits) ∝ σ_{W_Q}σ_{W_K}
  (quadratic). And η, σ interact through the ratio η/σ (relative update size).

### Training-setup prerequisites for transfer (Sec. 3.1, App. C)
- Non-trainable (parameter-free) RMSNorm/LayerNorm (dominant effect: narrower LR basin → better transfer).
- *Independent* AdamW weight decay (decay not multiplied by LR), λ = 2^-13 in their runs.
- Under-fitting regime (≤ ~1 epoch). TP-V's WikiText-2, 10k steps, constant LR setting made transfer
  look misleadingly good.
- Reducing steps: keep warmup fixed, still decay (cosine to 10%) to the same final ratio.

### Independent HP search (App. A.6)
1. 1-D LR sweep with all α=1 (9 runs). 2. 1-D sweep of each α in parallel. 3. Combine, re-evaluate.
Transfer error metric (Algorithm 1): for fixed-HP value f ≠ f*, take t_f = argmin_t L(f,t), accumulate
L(f*, t_f) − L(f*, t*), average over n−1 values.

### FP8 scheme (Sec. 4.2)
- Non-critical matmuls (Q, K, V, FFN input layers): inputs & weights E4M3, output grads E5M2, for fwd and
  both bwd matmuls; accumulate in higher precision. Optimizer states FP32.
- Critical tensors (scale growth during training): inputs to attention out-projection and FFN
  down-projection, and decoder-head weight → keep in higher precision (or E5M2 / dynamic rescaling).
- ~70% of transformer-block matmul FLOPs in FP8. Large-scale runs still needed "lightweight dynamic
  re-scaling" for two ops.
- Static scale adds no overhead if passed as an input scale to `torch._scaled_mm` (App. K).

## Geometric view
- **Gauge**: (A,B,C) is a redundant coordinate system; the abc-symmetry orbit is the physical object.
  μP fixes the orbit's width-scaling; unit scaling is a *gauge fixing* (B=1 everywhere, A chosen so that
  forward outputs are unit). u-μP is literally "μP expressed in the unit-scale gauge". Base shapes are
  another gauge choice (align with an SP model at one shape) — u-μP drops it.
- **Scale per tensor**: RMS (sqrt(σ²+μ²)) of each tensor; Fig. 6 reports RMS because it upper-bounds
  both mean and spread w.r.t. format range. Target RMS = 1 for activations, weights *and* gradients.
- **Why the gauge matters in practice despite "invariance"**: invariance is only exact in real arithmetic
  and for ε→0 Adam. With finite formats (FP8/FP16) and finite ε, the gauge determines underflow/overflow
  and whether ε dominates the second moment. μP gradients sit at RMS ~2^-24..2^-16 (Fig. 6), i.e. near FP8
  underflow and far below Adam ε=1e-8's relevance threshold; u-μP gradients start at ~1.
- **Spectral reading**: hidden W with entries RMS 1 and multiplier 1/sqrt(fan-in): effective operator norm
  ≈ (sqrt(fan-in)+sqrt(fan-out))/sqrt(fan-in) = Θ(sqrt(fan-out/fan-in)); Adam updates ±η/sqrt(fan-in)
  per entry ×1/sqrt(fan-in) → effective per-entry η/fan-in, low-rank spectral norm Θ(η sqrt(fan-out/fan-in)).
  Same as the spectral μP condition (Yang, Simon, Bernstein). Output layer 1/fan-in multiplier makes the
  readout operator norm Θ(sqrt(fan-out)/sqrt(fan-in)) → 0 relative to hidden — the μP readout.
- **Norms as gauge-annihilators**: 0-homogeneous ops (norms) erase incoming scale, which both (a) resets
  multiplier propagation and (b) enables the exact residual reparametrization. The residual stream on
  a_l²+b_l²=1 is a variance-preserving convex-in-squares mixing — a "spherical" interpolation in variance.
- **Low precision**: unit scale centers tensors in the float exponent range; relative rounding error is
  scale-invariant, so only clipping (range) is addressed. Unit scaling is guaranteed only at init — during
  training RMS drifts, mainly with LR (Fig. 20: right of the optimal LR basin, end RMS explodes; width,
  depth, steps, batch have little effect).

## What an automatic derivation engine must encode
1. **Per-primitive scale transfer functions** (fwd and each bwd separately): given input RMS (and
   correlation assumptions), return output RMS and input-gradient RMS. Analytic where possible:
   - linear/matmul: σ_out = sqrt(d_contract)·σ_x·σ_w; grad_x contracts over fan-out; grad_w over batch.
   - elementwise f with x~N(0,1): fwd var E[f(x)²], bwd var E[f'(x)²] (1-D Gaussian integrals; can be
     computed by quadrature for any nonlinearity — hardtanh example shows the closed forms).
   - bilinear/gated: use independence: E[(xy)²] = E[x²]E[y²]; gates with multiplier α need a family in α.
   - softmax-attention: depends on logit variance v and sequence length s (and causal mask); limits are
     analytic (1 and H_s/s), intermediate empirical (log-interpolation in the paper).
   - cross-entropy: grad scale per logit ≈ sqrt(s−1)/s at uniform predictions → β = s/sqrt(s−1).
   - rotations (RoPE), parameter-free norms: identity scale fwd (norm bwd scales by 1/σ_in).
   - Fallback: Monte-Carlo calibration (sample unit Gaussians over a grid of shape/HP values, fit curve),
     exactly as the library's "empirical" path. Store constants with provenance (analytic vs fitted).
2. **Constraint solver on the graph**: compute cut-edges (bridge-finding on the forward DAG, treating
   weights as leaves); for non-cut input edges tie β to α; policy = take forward scale (u-μP) or geometric
   mean (Unit Scaling). Weight-grad edges always free.
3. **Homogeneity analysis** to place HPs automatically: tag each op with its homogeneity degree k per input
   (linear: 1; QKᵀ: 2 w.r.t. shared source; norms: 0; softmax/sigmoid/CE: non-homogeneous; products:
   sum of degrees). Propagate multipliers; emit an α at each non-homogeneous op and a ratio-HP at each merge.
4. **Residual reparametrization pass**: detect pre-norm residual chains terminated by a 0-homogeneous op;
   convert (r_0, r_1, …) into (a_l, b_l) via τ_l; expose (α_res, α_ρ) ratio HPs; apply depth-μP 1/sqrt(L/2).
   Generalize α_ρ to K branch types (ratios relative to a reference branch type).
5. **Gauge/abc machinery**: represent each weight's (A,B,C) plus the optimizer's homogeneity degree in the
   gradient (Adam/Lion/sign/Muon: 0; SGD: 1) to know which transformations are symmetries
   (Adam: C←C/θ; SGD: C←C/θ² when A←Aθ,B←B/θ) and how ε must transform (Adam: ε ← ε·θ if gradients
   scale by θ). Then pick the gauge that puts weights/grads at unit RMS and re-derive LR exponents.
6. **Weight roles from shape**: input (only fan-out scales), hidden (both), output (only fan-in scales),
   plus residual depth factors; bias/norm params as vectors. The library tags `mup_type` ∈
   {bias, norm, weight, output}; the engine should infer these from the graph (e.g. embedding gather =
   input; last matmul before loss = output).
7. **Correlation awareness** (App. L): the iid assumption fails after causal near-uniform attention
   (running mean along sequence ⇒ correlated tokens ⇒ next layer's attention output not unit-scaled ⇒
   skip-stream growth ⇒ global gradient rescaling via final norm Jacobian). An engine needs either
   correlation tracking (e.g. per-op "effective sample count" along the sequence axis) or should insert
   normalization (the μnit Scaling fix).
8. **Empirical overrides** as first-class data: embedding LR 1/sqrt(fan-out), attention and gated-SiLU
   log-interpolation fits, the forward-scale constraint policy.

## Empirical claims worth reproducing (validation targets)
- Llama-style, WikiText-103, width 256 proxy, depth 4, 8192 steps, batch 64, seq 256:
  optimal global LR ≈ 2^1.5 for u-μP (≈ 2^-7.5 for μP); constant across widths 128→4096 (Fig. 1b).
- LR-only sweep (9 runs) reaches near-optimal loss for u-μP; μP needs full random search (~339 runs).
- Transfer error (Algorithm 1): μP 0.03 vs u-μP 0.005 average across HP pairs.
- u-μP width 2048 ≈ μP width 4096 loss (attributed mostly to the embedding LR fix).
- Optimal LR ≈ constant across steps (4k–32k), batch (32–256), depth (1–16; weakest), seq len (u-μP better).
- Optimal non-LR α's ≈ 1 across widths (Fig. 17).
- Per-tensor RMS ≈ 1 at init and within E4M3 range after training (Fig. 6); critical tensors grow.
- FP8 (simple cast) vs FP32: small degradation at 8k steps; 1B/3B/7B on 300B SlimPajama tokens:
  FP8 u-μP matches BF16 u-μP and is competitive with SP (Table 4); at large scale best HPs were
  η = 2^3.5, α_res-attn-ratio = 2^-2, others 1. Proxy: width 1024, depth 8 (512-wide proxy too noisy).
- Fig. 2: TP-V setting shows transfer; standard Llama setting breaks it; non-parametric norms +
  independent WD restore it.
- Unit test: each unit-scaled op produces std≈1 output and input-grad for unit Gaussian inputs.

## Limitations, open questions, suspicious points
- Embedding LR 1/sqrt(fan-out) is purely empirical and violates μP's own c_emb=1 (they still call it μP).
  μnit Scaling uses c_emb=1 and gets transfer — so the need may depend on setup (Adam vs Lion, norms,
  independent WD). Needs a theory (possibly: sparse row updates + Adam second-moment + following RMSNorm).
- Attention and gated-SiLU scale factors are curve fits, not derivations; the attention fit ignores value
  correlations (App. L admits depth-growing scale at init).
- Forward-scale constraint breaks strict backward unit-scale in branches; justified only empirically
  ("disparity not large").
- Unit scale is an *init-time* property; no mechanism keeps it during training → critical tensors must stay
  in BF16 or need dynamic rescaling. "Out-of-the-box FP8" is partial (~70% of block FLOPs).
- Depth transfer: they use depth-μP but acknowledge transformers don't get depth transfer under depth-μP;
  depth is the weakest axis empirically. The residual C_W = 1/sqrt(depth) placement (which weights' LRs get
  it) is under-specified in the text.
- abc-symmetry assumes Adam with ε→0; with ε=1e-8 and weight decay (independent) the symmetry is not exact
  (independent WD is invariant under B/θ though, since it's multiplicative).
- Validated only on Llama-style decoders; "unit scale ≈ optimal" is an empirical observation, not a law.
- β_w = 1/sqrt(batch-size) is irrelevant for Adam (0-homogeneous) except via ε and gradient-format range;
  for SGD it would change the effective LR — a gauge consequence not discussed.
- Loss-softmax β = s/sqrt(s−1) assumes near-uniform predictions; after training the logit-gradient scale
  collapses as predictions sharpen (gradient RMS shrinks with loss).
