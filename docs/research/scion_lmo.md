# Scion — Training Deep Learning Models with Norm-Constrained LMOs

## Citation
- Title: *Training Deep Learning Models with Norm-Constrained LMOs*
- Authors: Thomas Pethick, Wanyun Xie, Kimon Antonakopoulos, Zhenyu Zhu, Antonio Silveti-Falls, Volkan Cevher
  (LIONS EPFL; CVN Université Paris-Saclay)
- ICML 2025 (PMLR 267); arXiv: 2502.07529v2 (6 Jun 2025). Code: github.com/LIONS-EPFL/scion
  (reference impl "ScionLight").
- Builds on: modular norm (Large et al. 2024), modular duality / "old optimizer, new norm"
  (Bernstein & Newhouse 2024), spectral condition (Yang, Simon, Bernstein 2023), Muon, SCG (Mokhtari et al. 2020).

## Core idea (one paragraph)
Replace "gradient step" by a **linear minimization oracle (lmo)** over a norm ball chosen a priori to
match each layer's geometry: lmo(s) = argmin_{||x||<=rho} <s, x>. The update direction depends only on
the *direction* of the (momentum-averaged) gradient, its length is fixed at gamma*rho in the chosen norm.
Two algorithms: **uSCG** (unconstrained; x += gamma lmo(d)) and **SCG** (constrained Frank–Wolfe style;
x = (1-gamma) x + gamma lmo(d), iterates stay in the ball; = uSCG + decoupled weight decay).
Choosing the norm per layer as an **operator norm between the norms of that layer's input and output
activations** (RMS->RMS = scaled spectral for hidden layers, 1->RMS ColNorm for one-hot embeddings,
RMS->inf / 1->inf Sign for the output layer) gives the family **Scion** / **Unconstrained Scion**. This
single framework reproduces normalized SGD, signSGD/Signum, Muon (and LARS/LAMB-style layer
normalization), gives width-transfer of the step size (muP-like "maximal update" invariance) for free,
needs no Adam anywhere (one weight + one gradient buffer, bf16 OK), and comes with nonconvex stochastic
convergence rates O(n^-1/4) that do not require knowing the Lipschitz constant.

## Exact rules / formulas

### LMO and relation to steepest descent
    lmo(s) ∈ argmin_{x ∈ D} <s, x>,   D = {x : ||x|| <= rho}                    (Eq. 2)
Properties: scale invariant lmo(a s) = lmo(s) for a > 0; ||lmo(s)|| = rho; <s, lmo(s)> = -rho ||s||_*.
Sharp operator (steepest descent): s^# = argmax_x {<s,x> - ||x||^2/2}; <s,s^#> = ||s^#||^2 = ||s||_*^2.
    s^# = -(1/rho) ||s||_* lmo(s)                                                 (Eq. 9)
Steepest descent: x+ = x - gamma [g]^# = x + (gamma/rho) ||g||_* lmo(g)          (Eq. 7)
=> uSCG = *normalized* steepest descent (drop the dual-norm factor). Muon in practice is exactly this
(ignores ||.||_* of the spectral dual = nuclear norm).

### Algorithms
Momentum (averaging):  d^k = alpha_k grad f(x^k, xi_k) + (1 - alpha_k) d^{k-1}      (Eq. 3)
- uSCG (Alg. 1):  x^{k+1} = x^k + gamma_k lmo(d^k)
- SCG  (Alg. 2):  x^{k+1} = (1 - gamma_k) x^k + gamma_k lmo(d^k)   (always feasible in D)
- Weight-decay link: x^{k+1} = x^k + gamma lmo(d) - gamma mu x  is SCG with radius rho' = rho/mu and
  step gamma' = gamma mu. So every Table-1 method + WD guarantees ||x|| <= rho/mu.
- Insight 3.1 (norm control): SCG: ||x|| <= rho. uSCG: ||x|| <= rho * sum_k gamma_k (grows; empirically
  spectral norms grow ~sqrt(n) at fixed gamma on CIFAR10).
- ALMOND (Alg. 4, App. D.3): d^k = alpha lmo(grad f(x^k, xi_k)) + (1-alpha) d^{k-1}; x += gamma d^k
  (average the lmos, not the gradients; generalizes normalized-SGD of Zhao et al.; needs large batches).
- Memory-efficient form (App. E.2), using scale invariance of lmo:
      G <- G + grad f(x, xi)   (backprop accumulates into grad buffer; never zero it)
      x <- x + gamma lmo(G)       (or (1-gamma)x + gamma lmo(G) for SCG)
      G <- (1 - alpha) G
- Muon as uSCG: G^k = g^k + beta G^{k-1}; x += gamma lmo(G^k) (non-Nesterov) or lmo(g^k + beta G^k)
  (Nesterov); d^k = alpha G^k with alpha = 1 - beta.

### Table 1 — special cases of uSCG
| Method | alpha_k | lmo set | lmo(d) |
|---|---|---|---|
| Normalized SGD | 1 | l2 ball | -rho d/||d||_2 |
| Momentum normalized SGD | [0,1] | l2 ball | -rho d/||d||_2 |
| SignSGD | 1 | l_inf (max-norm) ball | -rho sign(d) |
| Signum | [0,1] | l_inf ball | -rho sign(d) |
| Muon (non-Nesterov) | [0,1] | spectral (Schatten-inf) ball | -rho U V^T (reduced SVD d = U diag(s) V^T) |
LARS: uSCG with norm max_l ||W_l||_F; Lion-K: Scion is Lion-K with K = indicator of the ball;
MARS-Shampoo: SCG with spectral ball and STORM estimator.

### Operator norms (Eq. 4) and Table 2 (A ∈ R^{d_out x d_in})
||A||_{alpha->beta} = max_{z != 0} ||Az||_beta / ||z||_alpha; ||z||_RMS = ||z||_2/sqrt(d).
| Norm | value | lmo (radius 1) |
|---|---|---|
| 1->RMS (ColNorm) | max_j (1/sqrt(d_out)) ||col_j(A)||_2 | col_j -> -sqrt(d_out) col_j/||col_j||_2 |
| 1->inf (Sign) | max_{i,j} |A_ij| | -sign(A) |
| RMS->RMS (Spectral) | sqrt(d_in/d_out) ||A||_{S_inf} | -sqrt(d_out/d_in) U V^T |
| RMS->inf (RowNorm) | max_i sqrt(d_in) ||row_i(A)||_2 | row_i -> -(1/sqrt(d_in)) row_i/||row_i||_2 |
Vector norm equivalences (Eq. 5): ||z||_inf <= ||z||_2 <= ||z||_1 <= sqrt(d)||z||_2 <= d ||z||_inf.
Fact 3.1: if ||z||_beta <= rho ||z||_c for all z then ||A||_{alpha->beta} <= rho ||A||_{alpha->c}; if
||z||_alpha >= (1/rho)||z||_c then ||A||_{alpha->beta} <= rho ||A||_{c->beta}. (Norm-conversion calculus.)

### Layerwise norm on the full parameter (Eq. 6)
    ||x|| := max_{l in [L]} (1/rho_l) max{ ||W_l||_{alpha_l -> beta_l}, ||b_l||_{beta_l} }
Max-combination => lmo separates per layer: each layer gets its own lmo scaled by rho_l (Alg. 3).
Requirements on activations: bound the average entry (1/d)||h||_1, typical entry ||h||_RMS, or max entry
||h||_inf; hidden layers use RMS: ||W_1||_{alpha_1->RMS} <= 1, ||W_l||_{RMS->RMS} <= 1, ||W_L||_{RMS->beta_L} <= 1.
Note ||A||_{RMS->RMS} = sqrt(d_in/d_out) ||A||_{2->2}, i.e. the spectral condition's scaled spectral norm.

### Algorithm 3 — (Unconstrained) Scion
    d^k = alpha_k grad f(x^k, xi_k) + (1 - alpha_k) d^{k-1}
    for each layer l:
      unconstrained: W_l <- W_l + gamma rho_l lmo_{||.||_{alpha_l->beta_l}}(d_l^k)
      constrained:   W_l <- (1-gamma) W_l + gamma rho_l lmo_{||.||_{alpha_l->beta_l}}(d_l^k)

### Table 3 — per-layer lmo & init (W_l = U diag(s) V^T)
| Param | W_1 (image) | W_l, l=2..L-1 | W_L (RMS->RMS) | W_L (RMS->inf) | W_L (1->inf) | b_l |
|---|---|---|---|---|---|---|
| Norm | RMS->RMS | RMS->RMS | RMS->RMS | RMS->inf | 1->inf | RMS |
| lmo | -max(1, sqrt(d_out/d_in)) U V^T | -sqrt(d_out/d_in) U V^T | -sqrt(d_out/d_in) U V^T | row_i -> -(1/sqrt(d_in)) row_i/||row_i|| | -(1/d_in) sign(W_L) | -b/||b||_RMS |
| Init | semi-orthogonal | semi-orthogonal | semi-orthogonal | row-normalized Gaussian | random sign | 0 |
Table 4 (W_1 with one-hot inputs, ||z||_1 = ||z||_2 = ||z||_inf = 1 so 1->RMS = 2->RMS = inf->RMS on this
domain): 2->RMS: -sqrt(d_out) U V^T (semi-orth init); 1->RMS (ColNorm): col_j -> -sqrt(d_out) col_j/||col_j||
(column-normalized Gaussian init); 1->inf: -sign(W_1) (random sign init).
Table 6 (same norm type everywhere, rescaled via Fact 3.1; bias norms in brackets):
- Spectral RMS->RMS (RMS): W_1 1-hot -sqrt(d_out) U V^T; W_1 image / W_l / W_L: -sqrt(d_out/d_in) U V^T; b: -b/||b||_RMS
- ColNorm 1->RMS (RMS): W_1 1-hot col -> -sqrt(d_out) col/||col||; W_l, W_L: col -> -(sqrt(d_out)/d_in) col/||col||
- RowNorm RMS->inf (RMS): W_1 1-hot row -> -row/||row||; W_l, W_L: row -> -(1/sqrt(d_in)) row/||row||
- Sign 1->inf (inf): W_1 1-hot -sign(W_1); W_l, W_L: -(1/d_in) sign(W_l); b: -sign(b)
(Text states ||A||_{RMS->inf} <= (1/d_in)||A||_{1->inf}; the correct inequality is
||A||_{RMS->inf} <= d_in ||A||_{1->inf}, i.e. constrain max|A_ij| <= 1/d_in — which is what the lmo
-(1/d_in) sign(A) implements. Typo in text, table is right.)

### Recommendation 3.1 (First -> Intermediate -> Last)
(i) image inputs: Spectral -> Spectral -> Sign; (ii) one-hot inputs: ColNorm -> Spectral -> Sign;
(iii) tied embedding/unembedding: Sign -> Spectral -> Sign.
Insight 3.2: for one-hot inputs ColNorm ≡ Spectral on layer 1 (ColNorm cheaper, exact); Sign usable for
both first and last (weight sharing); for proxies narrower than input dim use max(1, sqrt(d_out/d_in)).

### Input radius / init scaling (App. B.1, B.3)
- Spectral scaling ||W||_2 = sqrt(d_out/d_in) at the first layer makes preactivations vanish when
  d_in > d_out (coordinate check Fig. 4). Kaiming Gaussian has ||A||_2 ≈ sigma(sqrt(d_in)+sqrt(d_out)) =>
  ||W||_2 ≈ 1 + sqrt(d_out/d_in). Fix: radius max(1, sqrt(d_out/d_in)) for layer 1 (also in the lmo,
  since for SCG iterates sit on the ball boundary).
- Boundary initialization (for SCG feasibility): semi-orthogonal via QR of Gaussian G = QR,
  Q' = Q sign(diag(R)); column-normalized Gaussian; row-normalized Gaussian; random ±1 sign;
  each scaled elementwise by the corresponding lmo scaling (and rho).

### Width-transfer lemma (App. C.2)
Setup: L-layer MLP f^(l) = W^(l) h^(l-1), h = sigma(f), sigma Lipschitz with sigma(0)=0; batch size 1;
alpha_k = 1 (no momentum); init ||W^(l)||_{S_inf} = Theta(sqrt(d_l/d_{l-1})); spectral lmos as Table 3.
Lemma C.5: for rank-1 gradient (dL/df) h^T, lmo = sqrt(d_l/d_{l-1}) * (dL/df / ||dL/df||_2)(h/||h||_2)^T.
Lemma C.6: Delta f_i^(l) = gamma sqrt(d_l/d_{l-1}) [dL/df]_i/||dL/df|| * ||h^(l-1)||_2 + (W Delta h)_i, so
E||Delta f^(l)||^2 ≈ gamma^2 (d_l/d_{l-1}) E||h^(l-1)||^2 + E||W Delta h||^2, with ||h^(l)||^2 = Theta(d_l) =>
E||Delta f^(l)||^2 ≈ gamma^2 d_l and per-coordinate E(Delta f_i)^2 ≈ gamma^2 — independent of width.
So the "maximal update" LR gamma* (E(Delta f_i)^2 ≈ 1) is width-invariant.

### Convergence (Sec. 5; Assumptions: grad f L-Lipschitz w.r.t. ||.||_* on X — actually only locally
within radius gamma*rho; unbiased oracle, variance <= sigma^2 in l2)
- Thm 5.4 uSCG, const alpha, gamma = 1/sqrt(n):    E||grad f(x̄^n)||_* <= O(L rho / sqrt(n) + sigma)
- Thm 5.5 uSCG, alpha_k = 1/sqrt(k), 1/(2n^{3/4}) < gamma < 1/n^{3/4}:  O(1/n^{1/4} + L rho / n^{3/4})
- Thm 5.6 SCG, const alpha, gamma = 1/sqrt(n):     FW gap E<grad f(x̄), x̄ - u> <= O(L rho^2/sqrt(n) + sigma)
- Thm 5.7 SCG, alpha_k = 1/sqrt(k), same gamma:    O(1/n^{1/4} + L rho^2 / n^{3/4})
- Lemma D.8 ALMOND, gamma = 1/sqrt(n): O(1/sqrt(n)) + 2 mu sigma, mu = max ||x||_*/||x||_2 (non-vanishing
  noise term => needs large batches).
- Template (Lemma D.1): E||grad f(x̄)||_* <= (f(x^1)-f*)/(rho gamma n) + L rho gamma/2
  + (1/n)(rho_2/rho + zeta) sum_k sqrt(E||lambda^k||^2), lambda^k = d^k - grad f(x^k), zeta = max||x||_*/||x||_2.
- Momentum error recursion (Lemma D.2): E||lambda^k||^2 <= (1 - alpha_k/2) E||lambda^{k-1}||^2
  + 2 L_2^2 rho_2^2 gamma^2 / alpha_k + alpha_k^2 sigma^2.
- Insight 5.1: step size needs no knowledge of L (normalized method). Insight 5.2: constant momentum
  trades a sqrt(alpha) sigma floor against O(sigma/n) and O(1/(alpha sqrt(n))) terms.
- First provable rate for Muon with and without weight decay (as uSCG / SCG).

### Experimental configs (Tables 7-11)
- NanoGPT (modded-nanogpt snapshot 10/17/24, FineWeb): 12 layers, head dim 128, vocab 50304, batch 512,
  block 1024, 5100 iters, constant then linear decay over last 28.5%; AdamW/Muon use ReLU^2, Scion uses
  ScaledReLU^2(x) = 2 ReLU(x)^2 (from ScaledReLU = sqrt(2) ReLU, variance-preserving); Scion: no warm-up,
  no grad clipping, averaging alpha = 0.1, no boundary init, radii rho_1/rho_l/rho_L = -/50/3000
  (Sign->Spectral->Sign with tied embeddings). Muon: stepsize multiplier 0.1, Nesterov; AdamW: 5% warm-up,
  clipping, betas 0.9/0.95.
- Shallow GPT (3 layers, head dim 64, Shakespeare char, vocab 64, batch 32, 122 iters, sqrt(2)·GELU):
  alpha = 0.1, boundary init yes, radii 1/3/10.
- MLP (3 layers ReLU, CIFAR10, batch 2048, 20 epochs): alpha 0.1, boundary init, radii 1/1/1024.
- CNN (airbench, widths factor x (64,256,256), GELU, batch 2000, 8 epochs): alpha 0.5, radii 1/1/20
  (uSCG) and 1/1/100 (SCG); BatchNorm params use l2 norm sharing rho_l.
- DeiT-base ImageNet: LayerNorm -> non-learnable RMSNorm, sqrt(2) GELU; Spectral->Spectral->Sign with
  l_RMS constraints on pos-embeddings/class token (share rho_l); max lr 0.00024 (uSCG) / 0.0004 (SCG),
  no warm-up, batch 4096, 200 epochs, cosine, alpha 0.1, radii 25/25/500. AdamW baseline: lr 1e-3,
  5 warm-up epochs, batch 1024, 300 epochs.
- Radii are tuned once on a small proxy (like muP input/output multipliers), with a possibly suboptimal
  gamma; then gamma is swept. Linear-decay schedule motivated by last-iterate guarantees.

## Geometric view
- Each layer is a map between normed activation spaces; the parameter norm is the induced **operator
  norm** alpha_l -> beta_l, scaled by a radius rho_l, and the global parameter norm is the **max** over
  layers (a modular-norm-style composition). The optimizer is "steepest descent / Frank–Wolfe in that
  norm with fixed step length": ||Delta W_l||_{alpha->beta} = gamma rho_l exactly.
- Optimizer geometry dictionary (what an optimizer implicitly assumes):
  * SGD / normalized SGD: Frobenius/l2 (flattened Euclidean; not width-aware).
  * sign / Signum ≈ Adam without EMA of second moment: l_inf (max-norm) ball on entries = 1->inf operator
    norm. Scion's rescaled sign -(1/d_in) sign(W) for hidden layers reproduces muP's Adam rule
    "per-entry LR ∝ 1/fan_in". Adam = lmo of the l_inf ball, preconditioned.
  * Muon: spectral norm; with sqrt(d_out/d_in) factor = RMS->RMS operator norm = spectral condition.
  * ColNorm (1->RMS): natural for one-hot inputs (embedding rows used independently; each used column
    gets a unit-RMS update of size sqrt(d_out)).
  * RowNorm (RMS->inf): each output unit's weight vector normalized — natural for logits (bound each
    logit) — cf. nGPT's unit-norm rows of E_output.
  * LARS/LAMB: layerwise Frobenius.
- Relation to muP / spectral condition: the RMS->RMS radius-1 constraint *is* ||W||_2 <= sqrt(d_out/d_in),
  and the lmo produces ||Delta W||_2 = gamma rho sqrt(d_out/d_in): the two halves of the spectral condition
  are enforced by construction (init on the ball boundary + fixed-length lmo steps). SCG additionally keeps
  weights on/inside the ball => constrained optimization ≈ hypersphere/hyperball methods (HyperP uses a
  Frobenius sphere; SCG uses the spectral *ball* with FW averaging instead of retraction).
- Unit scaling link: bounding ||h||_RMS <= 1 at every layer is the unit-scaling invariant; operator norms
  with RMS on both sides certify it layer by layer (worst case, not just at init).

## What an automatic derivation engine must encode to reproduce Scion
1. **Tensor norm annotations**: each activation edge carries a norm type (RMS, l1-avg, l_inf, one-hot
   1-norm) and a bound. Inputs: images -> RMS (pixel-rescaled), tokens -> one-hot (||z||_1 = ||z||_2 = 1).
   Outputs: RMS or l_inf (logits).
2. **Operator-norm table**: for a Linear primitive with (in_norm, out_norm) produce (norm formula, lmo,
   boundary init) — exactly Table 2/3/4/6 — plus Fact 3.1 conversion factors between norms via Eq. 5
   (dimension-dependent constants sqrt(d), d). The engine must pick the cheapest exact lmo given
   domain restrictions (e.g. one-hot => ColNorm ≡ Spectral).
3. **Composition rule**: global norm = max_l (1/rho_l) ||W_l||, so lmo decomposes per parameter; weight
   sharing (tied embeddings) forces a single norm valid for both uses (=> Sign).
4. **Optimizer descriptor** = (averaging rule: momentum alpha on gradients vs on lmos; lmo/norm per param;
   step form: additive (uSCG) vs convex combination (SCG, = WD with rho/mu); radius rho_l). Scale
   invariance of lmo lets the engine ignore gradient magnitudes entirely (no epsilon, no second moments).
5. **Width-transfer check** (Lemma C.6 style): propagate Delta f per coordinate given ||Delta W||_op and
   ||h||; the engine verifies E(Delta f_i)^2 = Theta(gamma^2) independent of widths; needs the rank/
   alignment assumption (rank-1 gradient at batch 1 => update fully aligned with input h).
6. **Edge cases**: d_in > d_out at the input layer => use max(1, sqrt(d_out/d_in)); activation functions
   must be variance-preserving (ScaledReLU = sqrt(2) ReLU, ScaledReLU^2 = 2 ReLU^2, sqrt(2) GELU) — the
   engine should auto-insert such gains (unit-scaling rule for nonlinearities).
7. **Hidden hyperparameters**: radii rho_1, rho_l, rho_L (and gamma, alpha) — the engine should treat
   radii as the *scale* part of the geometry. A parameter-free extension could estimate per-layer rho / step length
   online; Prodigy itself estimates one global distance scalar (`docs/papers/prodigy.md:190`).

## Empirical claims / validation targets
- Width transfer of optimal gamma (NanoGPT 64M -> ~1B params, widths 512..2560 at 12 layers, Fig. 1):
  Scion & Unconstrained Scion optima coincide across widths, Adam's and Muon's drift.
- 124M NanoGPT (speedrun entry): Scion slightly lower val loss than Muon (3 seeds). Largest width with
  Muon tuned there: Muon 2.988 vs Unconstrained Scion 2.984.
- 3B model (d=2560, 36 layers, proxy config from 124M): val loss Adam 3.024, Muon 2.909,
  Unconstrained Scion 2.882, Scion 2.890.
- Batch-size robustness (124M, fixed tokens, gamma swept over 2^-17..2^-5): Scion/uScion degrade far less
  than Muon and Adam as batch grows to 6144; at batch 6144 Scion matches Muon's loss with 25% less
  wall-clock.
- DeiT-base ImageNet: 81.8% reached with ~30% fewer epochs and >40% wall-clock speedup (larger critical
  batch 4096 vs 1024); no warm-up.
- CIFAR10 airbench: Scion (constrained) beats uScion for more epochs; uScion spectral norms grow ~sqrt(n),
  Scion's stay bounded; optimal gamma transfers across width factors 0.5..4.
- Shallow 3-layer GPT: transfer across widths 256..2048 for all input-layer norms (Sign/Spectral/ColNorm)
  and all-Sign / all-RowNorm / all-ColNorm configurations with proper Table 6 rescaling; plain Signum and
  SP AdamW do not transfer.
- 3-layer MLP: transfer across widths 256..8192 for all last-layer choices (Spectral/RowNorm/Sign).

## Limitations, open questions, suspicious points
- **Width only**. No depth rule (no residual scaling analysis); the 3B run changes depth 12 -> 36 and just
  reuses the proxy config. Duration/batch scaling of gamma not derived. Compare HyperP: depth needs
  Depth-muP even for normalized methods.
- Transfer lemma is a heuristic: batch size 1 (rank-1 gradients make all Schatten norms coincide, so
  "spectral" is special only because of this), alpha = 1 (no momentum), MLP without residuals/norms,
  "≈" steps, and assumes no cancellation between the two terms of Delta f.
- **Radii are real hyperparameters** and large/odd for NanoGPT (rho_l = 50, rho_L = 3000); they are tuned
  on a proxy just like muP multipliers. Unconstrained Scion is therefore not "parameter-free"; the constant
  gamma*rho_l defines the absolute step length. Radius transfer across width is assumed.
- Convergence rates are worst-case nonconvex stationarity bounds; constant-momentum versions have a
  non-vanishing O(sigma) term; they say nothing about which norm is better (constants L, rho depend on norm).
- Text typo: the RMS->inf vs 1->inf inequality is stated with 1/d_in instead of d_in (lmo table correct).
- Gains over well-tuned Muon at 124M are small (2.984 vs 2.988); the 3B comparison uses one run each and
  Muon/Adam hyperparameters transferred from 124M without depth correction — the Muon baseline may be
  mis-tuned at 3B (Muon's hidden LR does not transfer across width per Fig. 1, which is part of the claim).
- Newton–Schulz only approximates U V^T (non-flat spectrum, bf16) — the lmo is inexact; no analysis of
  inexact lmos.
- Embedding LR in a ColNorm/Sign geometry updates all rows every step (lmo of sparse gradient: ColNorm
  touches only used columns; Sign gives sign(0)=0 for unused) — behavior with momentum on rare tokens not
  discussed.
- No treatment of normalization-layer gains (DeiT used non-learnable RMSNorm) or attention-specific
  structure (per-head norms, QK logits); these are left to "vector params with l_RMS / l2 norms".
