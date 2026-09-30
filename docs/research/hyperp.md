# HyperP — Rethinking LM Scaling under Transferable Hypersphere Optimization

## Citation
- Title: *Rethinking Language Model Scaling under Transferable Hypersphere Optimization*
- Authors: Liliang Ren, Yang Liu, Yelong Shen, Weizhu Chen (Microsoft)
- arXiv: 2603.28743v2 (cs.LG), 5 Apr 2026. Code: github.com/microsoft/ArchScale
- Builds on: MuonH / "hyperball optimization" (Wen et al. 2025, "Fantastic pretraining optimizers II"),
  Muon (Jordan et al. 2024), Depth-muP (Yang et al. 2023, TP-VI), muP (TP-V), muP++ (Ren et al. 2025),
  Bjorck et al. 2025 (LR vs token horizon, exponent 0.32 for AdamW).

## Core idea (one paragraph)
Constrain every hidden weight matrix to a fixed-radius **Frobenius sphere** (radius = its init norm) and
optimize it with **MuonH** (Muon direction, update rescaled to the same Frobenius norm as the weight,
followed by renormalization/retraction). On that sphere (i) weight decay is (to first order, in fact
exactly up to an LR reparametrization) a no-op, so the (eta, lambda) search collapses to eta;
(ii) width transfer is automatic because the relative update size ||dW||_F/||W||_F = eta is fixed by
construction and Muon's flat spectrum makes Frobenius a proxy for spectral norm; (iii) depth transfer
still needs Depth-muP (residual multiplier 1/sqrt(2d), LR ~ 1/sqrt(d)); (iv) token-horizon transfer
follows an empirical power law eta* ~ T^-0.32 (same exponent as reported for AdamW). The resulting
recipe "HyperP" lets one base LR tuned at 208M active params transfer to 3.8B dense / 13.3B-total MoE,
giving 1.58x compute-efficiency leverage (CEL) over a tuned Muon+muP++ baseline at 6e21 FLOPs, bounded
logits/Z-values without z-loss, and an MoE gate ("SqrtGate") that keeps routed-output RMS independent
of top-k.

## Exact rules / formulas

### Generic hypersphere step (Eq. 1)
    W <- C * (W - eta G) / ||W - eta G||
C constant radius, ||.|| a chosen matrix norm (MuonH: Frobenius; MuonSphere/SSO: spectral).

### MuonH (Eq. 2) — the optimizer HyperP uses
    G      = Muon update (momentum 0.95, Newton–Schulz orthogonalized momentum)
    G_hat  = c_G * G / ||G||_F
    W^+    = c_W * (W - eta G_hat) / ||W - eta G_hat||_F
    c_W    = ||W_0||_F   (radius frozen at init norm)
    c_G    = c_W         (update scaled to the weight's norm)
=> relative update ||eta G_hat||_F / ||W||_F = eta for every layer (before retraction).
- MuonH on every hidden matrix. "AdamH" (AdamW direction with the same weight+update normalization)
  on the LM-head (unembedding) matrix. Plain AdamW on embeddings and vector params (norm gains etc.).
- Because relative update magnitude is the same scalar eta for MuonH and AdamH, one LR scale serves both.

### Theorem 1 (first-order form of Frobenius-sphere updates)
With ||W||_F = c_W, W~ = W + Delta, W^+ = c_W W~/||W~||_F:
    W^+ - W = Pi_T(Delta) + O(||Delta||_F^2),   Pi_T(Delta) = Delta - (<Delta,W>_F / ||W||_F^2) W
(proof: vectorize, expand ||w+delta|| = c_W (1 + <w,delta>/c_W^2) + O(||delta||^2)).
Corollary 1.1: Delta = -eta G - eta lambda W  =>  W^+ - W = -eta Pi_T(G) + O(eta^2), since Pi_T(W)=0.
=> weight decay has no first-order effect.
(Engine note, stronger & exact: (1-eta lambda)W - eta G = (1-eta lambda)(W - eta' G) with
eta' = eta/(1-eta lambda); radial rescaling is killed by the retraction, so decoupled WD is *exactly*
an LR reparametrization on any norm sphere, for any update direction. For MuonH with G normalized to
c_G the same holds. The paper only states first order.)

### Theorem 2 (width transfer on Frobenius sphere)
Assume ||W||_rms = C/sqrt(d_in), i.e. ||W||_F = C sqrt(d_out), C = O(1) in width, and W roughly
isotropic (flat nonzero singular values). Then
    ||W X||_2 ~= ||W||_F / sqrt(min(d_in,d_out)) * ||X||_2
and, since sqrt(d_in/min(d_in,d_out)) = O(1) for fixed aspect ratios,
    ||Y||_rms ~= C ||X||_rms.
Lemma 7: ||W||_2 <= ||W||_F <= sqrt(r) ||W||_2 with equality iff all nonzero sigma equal and r=min dim.
Consequence: init std ~ 1/sqrt(d_in) (Kaiming-uniform in PyTorch default) + frozen radius ⇒ no explicit
1/w LR multiplier needed (unlike muP for Adam).

### Theorem 3 (depth; residual net x_{l+1} = x_l + alpha_L f_l(x_l; W_l), ||W_l||_F = c_W)
Assumes local Jacobians O(1), small step, first-order Taylor + triangle inequality (worst case, no
independence assumptions across layers). Unrolled: dx_L = sum_l (prod_{k>l} A_k) b_l,
A_l = I + alpha_L J^{(l)}_{f,x}, b_l = alpha_L J^{(l)}_{f,W} dW_l.
1. Weights renormalized only, raw gradient step (scale-dependent optimizer): ||G_l||_F = O(alpha_L),
   ||dW_l|| = O(eta alpha_L), ||b_l|| = O(eta alpha_L^2), total O(L alpha_L^2 eta).
   alpha_L = L^-1/2 => eta = O(1); alpha_L = L^-1 => eta = O(L).
2. Weight + update normalized (MuonH; ||U_l||_F = c_G): ||b_l|| = O(alpha_L eta), total O(L alpha_L eta)
       eta_l = O( 1 / (L alpha_L) )                                    (Eq. 6/37)
   alpha_L = L^-1/2 => eta = O(L^-1/2); alpha_L = L^-1 => eta = O(1).
3. Post-norm x_{l+1} = LN(x_l + alpha_L f_l): LN Jacobian J_LN(u) = (1/sigma)(P - v v^T/(d sigma^2)),
   P = I - 11^T/d; sigma = O(1) in depth => ||J_LN||_op = O(1) => same exponent as pre-norm.
Conclusion: MuonH is NOT inherently depth-transferable (contradicting the MuonH paper); Depth-muP still
needed. Uses L = 2d residual branches (attention + MLP per block).

### Data (token-horizon) scaling — empirical (Eq. 8)
d=8 (208M), T in {10.4, 20.8, 41.6, 83.2, 166.4}B tokens, LR grid {0.004..0.018}, quadratic fit in log eta:
    eta*(T) = 24.27 * T^-0.320          (T in tokens; leave-one-out mean abs error 1.50%)
Table 4 fitted eta*: 0.01515, 0.01208, 0.00958, 0.00772, 0.00635; min loss 2.4741 -> 2.3214.

### Batch size — empirical (Fig. 4, Table 8), d=8, 10.4B tokens
    eta*(B) = 4.657e-6 * B^0.558        (B in tokens, 256K..2M)
fitted eta*: 256K 0.00504, 512K 0.00706, 1M 0.01056, 2M 0.01562; min loss flat within 0.004 nats
(all below critical batch size). Exponent 0.56 sits between sqrt (SDE rule, 0.5) and linear.
Batch fixed at 2M tokens thereafter — B is NOT part of HyperP's transfer law.

### Table 1 — HyperP vs muP vs muP++ (Muon family). w = width, d = depth, T = tokens
| Param | Scheme | LR mult | Init std | Res mult | Weight mult | WD |
|---|---|---|---|---|---|---|
| Embedding/vector | muP | 1 | 1 | - | 1 | 1 |
|  | muP++ | 1/sqrt(d) | 1 | - | 1 | 0 |
|  | HyperP | 1/sqrt(d) | 1 | - | 1 | 0 |
| Unembedding | muP | 1 | 1 | - | 1/w | 1 |
|  | muP++ | 1/sqrt(d) | 1 | - | 1/w | 0 |
|  | HyperP | 1/sqrt(d) | 1 | - | **1** | 0 |
| Hidden | muP | sqrt(d_out/d_in) | 1/sqrt(d_in) | 1 | 1 | 1/w |
|  | muP++ | sqrt(d_out/(d_in d)) | 1/sqrt(d_in) | 1/sqrt(2d) | 1 | 1/w |
|  | HyperP | **1/(T^0.32 sqrt(d))** | 1/sqrt(d_in) | 1/sqrt(2d) | 1 | 0 |
(muP and muP++ use Muon for matrices + AdamW for vectors/unembedding; HyperP uses MuonH for matrices,
AdamH for unembedding, AdamW for vectors.)
Operationally: eta_hidden(d,T) = eta_0 * (T/T_0)^-0.32 * (d/d_0)^-1/2 with eta_0 tuned at d_0=8.
Note the T factor appears only on the hidden-weight row of the table.

### Bounded logits (Prop. 4)
||W||_F = C, ||x||_rms = O(1):  ||Wx||_2 <= ||W||_2 ||x||_2 <= C ||x||_2 = C ||x||_rms sqrt(d_in);
per-element |[Wx]_j| <= C ||x||_2; ||Wx||_rms <= C sqrt(d_in/d_out) ||x||_rms. Same for spectral sphere.
=> Attention/router/LM-head logits are structurally bounded; z-loss unnecessary.

### MoE: SqrtGate (Props. 5-6)
y = sum_{i<=k} g_i E_i(x) + E_shared(x), sum g_i = 1. If ||E_i||_rms = r and <E_i,E_j> ~ 0:
    ||y_route||_rms ~= r sqrt(sum g_i^2)  -> r/sqrt(k) for uniform g  (shrinks with k)
SqrtGate: y'_route = sum sqrt(g_i) E_i(x)  =>  ||y'_route||_rms ~= r sqrt(sum g_i) = r  (k-invariant).
With a shared expert, multiply the final y by 1/sqrt(2). Softmax applied after top-k selection.
Architecture: top-(k-1) of (kS-1) routed experts + 1 always-on shared expert; expert intermediate
dim shrinks with k to keep active params constant. Aux loss (Switch): L_aux = gamma N sum_i f_i P_i,
global-batch statistics; gamma = 0.1 chosen (larger than typical). MaxVio = (max_i c_i - c_bar)/c_bar.

### Experimental setup (to replicate)
- "Transformer-Next": GQA (4 KV heads), head dim 128, aspect ratio w = 128 d, n_head = 2d, QK-Norm,
  head-wise gated attention, SwiGLU with 4w intermediate, Pre-Norm. d in {8,12,16,20,24}
  (208M–3.8B dense; MoE 913M–22.9B total with S=8).
- SlimPajama, context 4K, batch 2M tokens, linear decay to 10% of peak, **no warm-up**, momentum 0.95
  for Muon/MuonH, Kaiming-uniform init, independent WD for Muon baseline.
- FLOPs scaling: Chinchilla-style, 50 tokens per parameter (TPP = T/N); fine-grained FLOP count incl.
  embedding/LM head/attention.
- CEL: fit L = A C^-b + C0 per method; rho = C_base / C* at the method's loss.
- Stability metrics: Z = (1/(BT)) sum LSE(z)^2 for attention and router logits; residual-branch output
  RMS; outlier% = fraction of elements > 5 sigma from per-token mean.

## Geometric view
- Hidden matrices live on the Frobenius sphere S_F(c_W) with c_W = ||W_0||_F ~ sqrt(d_out) (init std
  1/sqrt(d_in)), i.e. RMS-entry norm ||W||_rms = C/sqrt(d_in). This is the "unit scaling"-compatible
  radius: for isotropic inputs output RMS ~ C * input RMS.
- The optimizer direction is Muon (steepest descent under the spectral norm / orthogonalized momentum:
  all singular values of the update equal). The step length is then measured in Frobenius norm and
  fixed relative to the weight's radius. For a flat-spectrum update of rank r = min(d_in, d_out):
  ||dW||_2 = ||dW||_F/sqrt(r) = eta c_W / sqrt(r). With c_W = C sqrt(d_out): ||dW||_2 = eta C sqrt(d_out/r),
  which equals the spectral-condition target Theta(sqrt(d_out/d_in)) when d_in <= d_out, and overshoots by
  sqrt(d_in/d_out) when d_in > d_out (a constant under fixed aspect ratios, e.g. 2 for SwiGLU down-proj).
- The retraction W -> c_W W/||W|| is a projection onto the manifold; to first order the update equals
  the tangent-space projection Pi_T (Riemannian gradient step with a Euclidean-metric tangent space).
  Note the mismatch: direction is spectral-steepest, constraint is Frobenius, tangent projection is
  Euclidean. MuonSphere / SSO use a spectral sphere; SSO does true steepest descent on it.
- Relation to muP / spectral condition: fixing ||W|| and ||dW||/||W|| = eta is exactly "relative update
  size is O(1) and width-independent" — the spectral condition of Yang–Simon–Bernstein holds provided
  Frobenius ~ sqrt(rank) * spectral, which Muon's orthogonalization promotes. Width transfer thus comes
  from norm control rather than from 1/fan-in LR multipliers.
- Depth: residual multiplier alpha_L = (2d)^-1/2 and relative-step LR ~ 1/(L alpha_L) = Depth-muP for
  scale-invariant optimizers (same exponent as Adam in TP-VI).
- Duration: T^-0.32 has no geometric derivation; empirical.

## What an automatic derivation engine must encode to reproduce HyperP
1. **Manifold constraint per parameter**: `constraint = Sphere(norm="fro", radius=init_norm)`; the engine
   must know that the retraction removes the radial component (=> WD is redundant; simplify the HP set).
   Encode the exact algebraic fact: decay ∘ retraction == retraction with rescaled eta.
2. **Optimizer descriptor**: direction map (Muon: msign(M) / polar factor; Adam: elementwise m/sqrt(v)),
   *step-size norm* (Frobenius, target = eta * radius), momentum. The engine must compute
   ||dW||_2 from ||dW||_F using the direction's known spectrum profile (flat for msign: ||.||_2 = ||.||_F/sqrt(r);
   for sign-like Adam updates: ||.||_2 ~ ||.||_F/sqrt(r) only heuristically; ||.||_F = sqrt(d_in d_out) for sign).
3. **Primitive rule for Linear**: output RMS = (||W||_F/sqrt(d_out)) * sqrt(d_out/d_in)... i.e. with
   entry-RMS s, ||y||_rms = s sqrt(d_in) ||x||_rms for isotropic x (CLT) and up to ||W||_2 ||x||_2/sqrt(d_out)
   for aligned x (LLN). The engine should track both "typical" and "aligned/worst-case" propagation, since
   theorem 2's flat-spectrum assumption is what bridges them.
4. **Residual rule**: sum of L branches each scaled alpha_L; first-order perturbation sums coherently
   (triangle inequality) => requires alpha_L * (branch perturbation) * L = O(1). Engine should count L as the
   number of residual branches (2 per transformer block) automatically from the graph.
5. **Optimizer-class dependence of depth rule**: if update norm is fixed (normalized/scale-invariant
   optimizer) => eta ~ 1/(L alpha_L); if update ~ gradient magnitude => eta ~ 1/(L alpha_L^2). The engine
   needs to know whether the optimizer's step size is gradient-scale-dependent (SGD) or normalized
   (Adam, Muon, MuonH, sign) — "homogeneity degree of the update in the gradient" (0 vs 1).
6. **Norm layers**: LN/RMSNorm Jacobian = (1/sigma)(P - v v^T/(d sigma^2)): op-norm O(1/sigma); engine rule:
   norm layers reset forward scale to 1 and scale backward by 1/sigma(input).
7. **Softmax/logit primitive**: logit bound from ||W|| constraint (Prop. 4) => engine can certify bounded
   Z-values when all logit-producing weights are sphere-constrained and inputs are normalized.
8. **Gating/mixture primitive**: sum of k weighted, uncorrelated unit-RMS branches has RMS sqrt(sum g_i^2);
   engine rule "to preserve RMS under weighted sums of uncorrelated branches, weights must satisfy
   sum w_i^2 = 1" => sqrt(g) gate, 1/sqrt(2) for adding shared expert. This is the unit-scaling
   "sum of independent terms" rule, and generalizes to any add/concat/mixture node.
9. **Empirical-law slot**: token horizon eta ~ T^-0.32 and batch eta ~ B^0.56 are not derivable here;
   engine should expose them as calibrated exponents (or replace with a principled/parameter-free
   mechanism such as Prodigy-style distance estimation or schedule-free averaging).

## Empirical claims / validation targets
- MuonH (lambda=0) matches/beats tuned Muon at d=8, 10.4B: loss 2.475 vs 2.479; eta* 0.0155 vs 0.0222
  (Muon best lambda=1e-3; lambda=4e-3 costs +0.021 nats).
- Depth: without Depth-muP eta* drifts 0.016 (d=8) -> 0.008 (d=24); with Depth-muP stays 0.014–0.016 for
  d=8..24 (Table 7). Using eta=0.02 without Depth-muP costs +0.098 nats at d=20.
- Data: eta* = 24.27 T^-0.32 over 16x token range (10.4B–166.4B).
- Batch: eta* ~ B^0.558 over 256K–2M tokens, min loss flat (<0.004 nats).
- FLOPs (Table 12/13, 50 TPP, eta_0 = 0.02 tuned at d=8): losses at d=24 (5.96e21 FLOPs): Muon 1.8785,
  MuonH+HyperP 1.8365, MuonH 1.9015. CEL of HyperP over Muon: 0.99, 1.04, 1.16, 1.35, 1.58 (d=8..24);
  vanilla MuonH (eta*=0.01, no HyperP): 0.96, 1.19, 1.17, 0.99, 0.70. MoE (S=8, k=8): up to 3.38x.
- Fitted floors C0: Muon 1.23, MuonH 1.62, MuonH+HyperP 0.85, MoE 0.87.
- MoE LR transfer: eta* 0.0115–0.0163 across S=1..32 (Table 10); 0.0122–0.0140 across k=2..64 (Table 11).
  SqrtGate improves loss at every k (e.g. k=2: 2.4131 vs 2.4306); best k=32 at 2.3096 vs baseline saturating
  at k=16. Loss vs sparsity: L* = 0.505 S^-0.171 + 1.973.
- Aux loss: gamma in {1e-3,1e-2,1e-1} all same eta* = 0.012; gamma=0.1 best loss 2.332 and MaxVio 0.086
  (vs 0.848 at 1e-3).
- Stability: attention Z plateaus ~200–220 across depths; router Z peak decreases 56 (d=8) -> 33 (d=20);
  residual output RMS and 5-sigma outlier fraction decrease with depth. Without SqrtGate router Z grows
  25 -> >190; with SqrtGate < 40.
- Architecture: GatedAttn+QK-Norm -0.023 nats vs baseline at d=8, CEL peaks ~1.15x then shrinks to ~0.99
  at d=20.
- LR-estimation methodology: 5 sweep points give <=4.1% LR error, ~0.04% loss error; loss min is
  50–140x less sensitive than argmin.

## Limitations, open questions, suspicious points
- **T^-0.32 is purely empirical**, fit at one model size (d=8), one batch size, one schedule (linear decay
  to 10%, no warm-up). Its interaction with depth/width (is the exponent size-independent?) is assumed,
  not tested separately; along the FLOPs trajectory T and d co-vary (T ~ 50 N ~ d^3), so the joint rule
  eta ~ T^-0.32 d^-0.5 is only validated along that one ray.
- Batch-size law measured at fixed T (so larger B = fewer steps); not folded into HyperP. A step-count
  vs token-count formulation would disambiguate (eta*(B) ~ B^0.56 and eta*(T) ~ T^-0.32 at fixed B could
  both be read as functions of step count S = T/B: eta ~ S^-0.32 would predict B^0.32, not 0.56 — so the
  two laws are not reducible to a single step-count law; interesting target for the engine).
- Theorem 2 assumes flat singular spectrum of W itself (not just the update). Muon updates are flat, but
  W = W_0 + accumulated updates only approximately. For *random isotropic* inputs the result holds without
  any spectral assumption (E||Wx||^2 = ||W||_F^2 ||x||^2 / d_in); the flat-spectrum assumption is what's
  needed for inputs *aligned* with W — the paper conflates these.
- The Frobenius–spectral gap is sqrt(d_in/d_out) when fan-in > fan-out; harmless at fixed aspect
  ratios but matters for bottlenecks / wide expansion changes / MoE experts whose intermediate dim shrinks
  with k.
- **Unembedding with weight mult 1 and init std ~1**: under AdamH with radius frozen at ||W_0||_F =
  sigma sqrt(V w) the per-logit RMS for random x is ~sigma sqrt(w) ||x||_rms, which grows with width; muP
  would use 1/w multiplier. The table claims O(1) weight mult works; no derivation is given (maybe
  "init std ~1" is relative to a 1/sqrt(w) base, or the final RMSNorm+constant is absorbing it). Must
  check the ArchScale code before encoding.
- Embedding/unembedding LR multipliers 1/sqrt(d) are inherited from muP++ with no derivation here; the T
  factor is not applied to them (inconsistency or intentional?).
- Depth theorem uses worst-case triangle inequality over layers (coherent accumulation). This is the
  "aligned" assumption; if layer perturbations were independent the exponent would differ. Empirics support
  it for d=8..24 only (3x depth range).
- "Weight decay is a first-order no-op" is actually exact (LR reparametrization); the paper undersells
  it. But momentum buffers and the choice c_W = ||W_0||_F mean the *radius* becomes the hidden HP that
  replaces WD — not studied (radius ablation absent).
- CEL floors C0 from 5-point fits with 3 free parameters are fragile (MuonH floor 1.62 vs HyperP 0.85 is
  implausible as a true irreducible-loss difference).
- Vanilla MuonH's CEL drop to 0.70x is attributed to LR mis-transfer, but its base LR was 0.01 vs 0.02;
  the comparison mixes base-LR choice and transfer rule.
- No warm-up used; interaction of retraction with warm-up/Adam-epsilon not studied. Vector params (norm
  gains) still use plain AdamW — not on any sphere; their LR rule is borrowed.
- Uniqueness of Frobenius choice left open; the spectral-sphere (SSO) comparison is not run.
