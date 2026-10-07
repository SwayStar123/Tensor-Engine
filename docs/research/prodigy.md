# Prodigy: An Expeditiously Adaptive Parameter-Free Learner

## Citation
- Konstantin Mishchenko (Samsung AI Center), Aaron Defazio (Meta FAIR).
- arXiv:2306.06101 (version read: v4, 19 Mar 2024). Published at ICML 2024.
- Code: https://github.com/konstmish/prodigy (the paper says it is the recommended optimizer for HF Diffusers DreamBooth LoRA).
- Builds on: Defazio & Mishchenko, "Learning-rate-free learning by D-Adaptation" (ICML 2023).

## Core idea (one paragraph)
For convex G-Lipschitz problems the optimal fixed step of (sub)gradient / AdaGrad-type methods is
`D / sqrt(sum ||g_i||^2)` with `D = ||x0 - x*||`. D-Adaptation keeps a provable running *lower bound*
`d_k <= D` computed from observed gradients and iterates, and plugs it into the step. Its theory pays a
factor `D^2/d0^2` (or `log(D/d0)`) because early gradients were weighted by tiny `d_k`. Prodigy fixes
this by putting the `d_k` weights **inside the AdaGrad denominator** as well: the denominator becomes
`sqrt(sum d_i^2 ||g_i||^2)` (so it estimates the product D*G, hence "Prodigy"), and the numerator
becomes `d_k^2`. This makes early (small-d) gradients count less in the denominator, which yields a
larger step and improves the worst-case rate from `O(log(D/d0))` to `O(sqrt(log(D/d0)))` dependence,
which the paper shows is optimal among "exponentially bounded" methods. The practical Adam variant
reuses the same D lower bound, but in the ℓ∞ / ℓ1 geometry natural for coordinate-wise (Adam)
preconditioning, and with EMAs instead of sums.

## Algorithms (exact)

Notation: `g_k ∈ ∂f(x_k)`, `d0 > 0` initial estimate, `G >= 0` gradient bound (the paper does not discuss setting it to zero; `docs/papers/prodigy.md:185`),
`λ_k` weights, `log2+(a) = 1 + log2(a)`.

### Algorithm 1 — Prodigy, Gradient Descent version
```
input: d0 > 0, x0, G >= 0
for k = 0..n:
    g_k ∈ ∂f(x_k)
    choose λ_k (default 1)
    η_k   = d_k^2 λ_k / sqrt( d_k^2 G^2 + Σ_{i<=k} d_i^2 λ_i^2 ||g_i||^2 )
    x_{k+1} = x_k - η_k g_k
    d̂_{k+1} = Σ_{i<=k} η_i <g_i, x0 - x_i>  /  ||x_{k+1} - x0||
    d_{k+1} = max(d_k, d̂_{k+1})
return x̂_n = Σ η_k x_k / Σ η_k
```
Note: `d̂` numerator is the *step-weighted* correlation between gradients and displacement-from-start;
denominator is the distance travelled. Since `x_{k+1} - x0 = -Σ η_i g_i`, the denominator equals
`||Σ η_i g_i||`.

### Algorithm 2 — Prodigy, Dual Averaging version
```
input: d0 > 0, x0, G >= 0, s0 = 0
for k = 0..n:
    g_k ∈ ∂f(x_k)
    λ_k = d_k^2
    s_{k+1} = s_k + λ_k g_k
    d̂_{k+1} = Σ_{i<=k} λ_i <g_i, x0 - x_i> / ||s_{k+1}||
    d_{k+1} = max(d_k, d̂_{k+1})
    γ_{k+1} = 1 / sqrt( λ_{k+1} G^2 + Σ_{i<=k} λ_i ||g_i||^2 )
    x_{k+1} = x0 - γ_{k+1} s_{k+1}
return x̄_n = Σ λ_k x_k / Σ λ_k
```
DA analysis requires monotone non-increasing `γ`, so only `λ_k = d_k^2` is analysed here.

### Algorithm 3 — Prodigy, Adam version (the one used in all DL experiments)
```
input: d0 > 0 (default 1e-6), x0, β1 (0.9), β2 (0.999), ε (1e-8),
       γ_k (default 1, with cosine annealing)          # γ_k is the user LR *schedule* multiplier
init:  r0 = 0, s0 = 0 (vector), m0 = 0, v0 = 0
for k = 0..n:
    g_k ∈ ∂f(x_k)
    m_{k+1} = β1 m_k + (1-β1) d_k g_k
    v_{k+1} = β2 v_k + (1-β2) d_k^2 g_k^2                 # coordinate-wise square
    r_{k+1} = sqrt(β2) r_k + (1-sqrt(β2)) γ_k d_k^2 <g_k, x0 - x_k>     # scalar
    s_{k+1} = sqrt(β2) s_k + (1-sqrt(β2)) γ_k d_k^2 g_k                 # vector
    d̂_{k+1} = r_{k+1} / ||s_{k+1}||_1
    d_{k+1} = max(d_k, d̂_{k+1})
    x_{k+1} = x_k - γ_k d_k m_{k+1} / ( sqrt(v_{k+1}) + d_k ε )
```
Key structural facts:
- Momentum and second moment are built on `d_k g_k` (the "EMA of d_k g_k" observation). Because
  `m ∝ d`, `sqrt(v) ∝ d`, the ratio `m/sqrt(v)` is scale-free in d; the step is `γ_k d_k × (Adam direction)`.
  So **d_k plays exactly the role of Adam's learning rate** (per-coordinate ℓ∞ step size).
- ε is multiplied by `d_k` so that it stays commensurate with `sqrt(v) ∝ d |g|`.
- The D-estimator EMA uses `sqrt(β2)` (not β2): derived from weights `λ_k = β2^{-k/2}`; more
  conservative / longer memory (mean lifetime ≈ 2000 steps; half-life ≈ 1390, `docs/papers/prodigy.md:183`).
- Denominator is the **ℓ1 norm** of the weighted gradient sum — dual of the ℓ∞ distance
  (coordinate-wise theory, Alg. 4). So D here is `D∞ = ||x0 - x*||_∞`.
- The gradient used inside `r` and `s` is the raw gradient (not the Adam-preconditioned one).
- No bias correction in Alg. 3 as printed; paper notes the (1-β2) factor in v can be optionally
  compensated by Adam-style bias correction.
- Since the lr schedule `γ_k` enters `r` and `s`, the estimate is "schedule-weighted".
- `(1-β2)` in v and `(1-sqrt β2)` in r,s: these constants cancel in the ratio d̂ (r/s) but not in the step.

### Algorithm 4 — Coordinate-wise Dual Averaging Prodigy (appendix A.5, theory for the Adam version)
```
input: d0, x0, G∞ >= 0; s0 = 0, a0 = 0 (vectors)
for k:
    λ_k = d_k^2
    s_{k+1} = s_k + λ_k g_k
    d̂_{k+1} = Σ λ_i <g_i, x0 - x_i> / ||s_{k+1}||_1
    d_{k+1} = max(d_k, d̂_{k+1})
    a_{k+1}^2 = λ_{k+1} G∞^2 + Σ_{i<=k} λ_i g_i^2           # coordinate-wise
    A_{k+1} = diag(a_{k+1});   x_{k+1} = x0 - A_{k+1}^{-1} s_{k+1}
return x̄_n = Σ λ_k x_k / Σ λ_k
```
Algorithms 1, 2 and 4 use normalized returns; the printed denominators are misprints (`docs/papers/prodigy.md:160`).
Assumption: `||g||_∞ <= G∞`. Hölder with (ℓ1, ℓ∞) gives `d_k <= D∞ = ||x0-x*||_∞`.

### Interpretation from public implementation (NOT in this paper; verify against code before relying)
From memory of `konstmish/prodigy` (`prodigyopt.Prodigy`), defaults roughly:
`lr=1.0, betas=(0.9, 0.999), beta3=None (-> sqrt(beta2)), eps=1e-8, weight_decay=0, decouple=True,
use_bias_correction=False, safeguard_warmup=False, d0=1e-6, d_coef=1.0, growth_rate=inf`.
- `d_coef`: multiplies d̂ (the practical "fudge" knob; <1 more conservative, >1 more aggressive).
- `growth_rate`: `d_{k+1} = max(d_k, min(d̂_{k+1}, growth_rate * d_k))` — caps per-step growth.
- `safeguard_warmup`: during LR warmup, the `s` accumulator uses `d` instead of `d * lr` so that the
  small warmup `γ_k` does not shrink the denominator and blow up the estimate (recommended when a
  warmup schedule is used).
- `use_bias_correction`: multiplies step by `sqrt(1-β2^k)/(1-β1^k)` (Adam correction), affecting early d.
- Implementation scales numerator and `s` by `d/d0` for float stability (cancels in ratio).
- Decoupled weight decay: `x *= 1 - wd * d * lr` (so WD strength is also d-scaled).
- d is **global**: computed from sums over all param groups and written back to every group.

## What quantity is estimated, in what norm, global vs per-layer
- Target: `D = ||x0 - x*||`. GD/DA variants: ℓ2. Adam variant (Alg. 3/4): `D∞ = ||x0 - x*||_∞`,
  i.e. the largest per-coordinate distance any single weight must travel. Lower-bound certificate:
  `d̂ = Σ λ_i <g_i, x0 - x_i> / ||Σ λ_i g_i||_1 <= D∞` (valid in convex case since
  `Σλ_i (f(x_i)-f*) >= 0` and Hölder).
- In deployment, d is a **single scalar for the entire model** (global). The certificate
  `d̂ <= D` is only guaranteed for the global sum; it is not a per-layer statement.
- Decomposition (my analysis): with parameter blocks l,
  `d̂ = Σ_l N_l / Σ_l S_l`, `N_l = Σλ<g_l, x0_l - x_l>`, `S_l = ||s_l||_1`.
  So d̂ is an `S_l`-weighted average of per-block ratios `d_l = N_l/S_l`. `S_l` is an ℓ1 mass that
  grows with **parameter count** × typical |g|. Big matrices (hidden layers, big embeddings) dominate;
  biases, norm gains, small heads barely affect d.

### Reparameterization / abc-symmetry analysis (my analysis, not in paper)
- Adam direction `m/sqrt(v)` is invariant to per-tensor gradient rescaling, so the update of every
  coordinate has magnitude ≈ `γ d`. Under an abc-reparameterization `W = n^{-a} w`, μP says the Adam
  LR on `w` must scale as `n^{-c_l}` with **different exponents per layer type** (e.g. hidden matrices
  ~1/fan_in in W-space vs O(1) for vectors/embeddings in SP-like param). A single scalar d cannot
  express these ratios; Prodigy therefore is NOT abc-invariant. It gives every coordinate the same
  ℓ∞ step, which in standard parameterization is only right up to per-layer width factors.
- Under a global rescale of all params by c (x = c x'), `D∞` scales by c and so does d → invariant
  to *uniform* scaling; broken by *non-uniform* per-tensor scaling, which is exactly what abc/μP does.
- Loss scale: d̂ is invariant to f → αf (numerator and denominator both ∝ α); Adam direction too. Good.
- Consequence: with a global d, the effective per-layer LR is set by the S-weighted mix; for a wide
  transformer d locks onto what the big matrices "want" in the ℓ∞ sense, while small vectors and
  layers with different natural scale are mis-stepped. With width scaling, the required ℓ∞ movement
  of hidden weights shrinks like 1/n in SP → d must shrink with width, but embeddings/gains still want
  O(1) → tension grows with width.

### Transfer to engine geometry
If the engine supplies per-group multipliers `ρ_l` (μP LR ratios) and we step
`x_l -= γ d ρ_l m_l/(sqrt(v_l)+dε)`, then in the normalized coordinates `u_l = x_l / ρ_l` every
coordinate should move O(d). Adam direction is invariant to the gradient rescale `ρ_l g_l`, and the
distance becomes `(x0_l - x_l)/ρ_l`. The consistent estimator is therefore
```
d̂ = Σ_l Σ_i λ_i <g_{l,i}, x0_l - x_{l,i}>   /   Σ_l ρ_l ||s_l||_1
```
(numerator unchanged, denominator ρ-weighted). The Prodigy certificate `d̂ <= D∞(u-space)` still
holds (it is the same derivation in u-coordinates). With a correct ρ, the remaining unknown d is a
**dimensionless O(1) multiplier on the μP base LR**, ideally width/depth-independent.
- Sign/ℓ∞ geometry (Adam, Lion): (ℓ∞ distance, ℓ1 dual) pair as above.
- Spectral geometry (Muon): analogous certificate by Hölder for Schatten norms:
  `d̂ = Σ λ_i <G_i, X0 - X_i>_F / ||Σ λ_i G_i||_{S1}` (nuclear norm), lower-bounding
  `||X0 - X*||_{op}`. Include the engine's RMS→RMS factor `sqrt(fan_out/fan_in)` in ρ_l.
- Hypersphere-constrained weights: D is bounded a priori (chord ≤ 2 in unit-norm, angle ≤ π). The
  estimator must use Riemannian (tangent-projected) gradients and the displacement should be
  measured along the sphere (or chord). For scale-invariant weights (followed by a norm layer),
  Euler: `<g, x> = 0`, so `<g_k, x0 - x_k> = <g_k, x0>` — only the component toward the start matters;
  radial gradient components are pure noise for d̂ and must be removed.

## Theory summary
- Thm 1 (GD, weights 1 <= λ0 <= ... <= λn, convex G-Lipschitz):
  `f(x̂_n) - f* <= sqrt(2 λ_n) D G · d_{n+1} (2 + log(1 + Σ λ_k^2)) / sqrt(Σ λ_k d_k^2)`.
- Lemma 1: for non-decreasing d_k and `N >= 2 log2+(d_N/d0)`:
  `min_{t<N} d_{t+1}/sqrt(Σ_{k<=t} d_k^2) <= 4 sqrt(log2+(d_N/d0)) / sqrt(N)`.
  (The improvement vs D-Adaptation: bounding `d_{t+1}/sqrt(Σ d_k^2)` instead of `d_{t+1}/Σ d_k`.)
- Corollary 1 (λ=1): `f(x̂_t) - f* <= 4 sqrt2 DG (2+log(n+2))/sqrt(n) · sqrt(log2(2D/d0))`.
- Corollary 2 (λ_k=(k+1)^p): `O(DG (p+1)^{3/2} log(n+1) / sqrt(n+1))` — asymptotically no D/d0
  dependence. Also `λ_k = β2^{-k^p}` with p < 1/3 still converges (rate `O(1/n^{(1-3p)/2})`) —
  partial justification of exponential (Adam-like) weights; the actual Adam weights `β2^{-k/2}`
  (p = 1) are NOT covered.
- Thm 2 (DA): `f(x̄_t) - f* <= 4GD/sqrt(n) · sqrt(log2+(D/d0))` (removes log(n)).
- Thm 7 (coordinate-wise DA): `f(x̄_t) - f* <= 4 p G∞ D∞/sqrt(n) · sqrt(log2+(D∞/d0))`, p = dimension.
  Note the explicit **dimension factor p** (from ℓ1/ℓ∞ pairing).
- Lemma 2: `d_k <= D` for all k given `d0 <= D` (convexity needed).
- Exponentially bounded algorithms: `||x_k - x0|| <= 2^k d0`. D-Adaptation, DoG, Prodigy are
  exponentially bounded (d_{n+1} <= Σ d_k ⇒ doubling). Lower bound (Thm 4/8):
  any such method has `min_k f(x_k) - f* >= DG sqrt(log2(D/x1)) / (2 sqrt(n+1))` on a 1-D resisting
  oracle (f(x)=|x - x*| + x*, x* chosen after seeing iterates). So `sqrt(log(D/d0))` is optimal for
  this class; beating it requires overshooting (risky for locally-Lipschitz nets).
- Proposition 3: any method with `d_k <= cD`, `γ_k <= d_k/G` satisfies `||x_k-x0|| <= (2c+1)^n ||x1-x0||`.

## Known failure modes / reliability issues
- **d is monotone (max)**: overestimates can never be undone. A transient spike in d̂ (e.g. from a
  lucky correlation early, loss spikes, warmup artefacts) permanently raises LR.
- **Interpretation of Fig. 3:** the plotted Prodigy step size appears to keep rising and test loss appears to overfit;
  the TeX states only consistency across seeds and roughly equivalent test losses (`docs/papers/prodigy.md:180`). In non-convex settings `<g, x0 - x>` keeps
  accumulating positive mass as the net moves "downhill away from x0", so d̂ tracks distance travelled,
  not distance to a solution; it is not bounded by anything meaningful when no x* exists near x0.
- **Still needs a schedule**: CIFAR-10 and nanoGPT use cosine annealing, and nanoGPT uses warmup + clipping; the
  other DL schedules are not stated (`docs/papers/prodigy.md:184`). Prodigy removes the LR *scale*, not the schedule.
- **Global d**: one scalar for all params; mismatch across layers of different natural scale (see
  above). The authors compare to L-DoG (layer-wise DoG) and find no consistent winner.
- **Noise sensitivity** (my analysis): `||s||_1` of noisy gradient sums is inflated by noise
  (~ sqrt(window)·σ per coordinate in the sum vs. window·|E g|), biasing d̂ low for small batches /
  high noise; numerator ⟨g, x0-x⟩ is unbiased in expectation. The ℓ1 norm is also dimension-heavy:
  noisy near-zero coordinates contribute |noise| each, so huge models inflate the denominator.
- **d0 dependence**: only `sqrt(log(D/d0))` in theory, but in practice tiny d0 means many early
  steps at negligible LR; the certificate only grows by ≤ 2x per step-ish (exponentially bounded).
- **Weight decay** decoupled and scaled by d: WD strength implicitly couples to the estimate.
- Independent evaluation (Pang et al. 2024, see `param_free_reliability.md`): Prodigy Adam reliability
  0.56, fails on ViT-B from scratch (e.g. CIFAR-10 21.1% vs 56.3% best Adam), GPT-2 LoRA on GLUE
  (e.g. MNLI 33% vs 79%, QQP F1 27.5 vs 81.8), some BERT tasks.
- ViT: D-Adaptation had a large gap to tuned Adam; Prodigy "almost closes" it (74.63% vs 75.4%), with
  weight decay retuned to 0.05; high run-to-run variance (1–2%).
- DoG diverged when modified to Adam-like steps (authors' heuristic attempt).

## What an engine + parameter-free design would need (ideas)
1. **Geometry-normalized coordinates.** Let the engine emit, per tensor l, a norm ‖·‖_l (ℓ∞ for
   Adam/sign, spectral for Muon, tangent for sphere) and a scale ρ_l such that the μP-correct update
   is `ρ_l · η · (normalized direction)`. Run Prodigy's certificate in u = x/ρ coordinates (formula
   above). Remaining unknown: a single dimensionless η* ≈ d, expected O(1) and width-invariant.
2. **Per-group d vs global d.** Options:
   (a) global d over normalized coordinates (theoretically clean; certificate holds);
   (b) per-group d_l = N_l/S_l with shrinkage toward global: `d_l = d_glob · clip(d_l/d_glob, 1/κ, κ)`;
   (c) per-*role* d (hidden matrices / embeddings / vectors / readout) — few groups, less noise.
   Per-group certificates are not valid (per-block `<g_l, x_l - x*_l>` can be negative), so per-group
   estimates may overestimate; use (a) as primary, (b)/(c) only as diagnostics or bounded corrections.
3. **Diagnostic for engine correctness**: log per-group d_l/d_glob. If the engine's ρ_l are right,
   these ratios should be ~O(1) and **stable across widths**. Systematic width drift of d_l/d_glob
   is a direct test of whether the μP ratios are correct — a free "coord check" for LR ratios.
4. **Dual-norm denominators per geometry**: ℓ1 for Adam, nuclear for Muon (Hölder pairs), tangent-space
   ℓ2 (or ℓ1) for sphere params. Mix by summing per-block `ρ_l · ||s_l||_{l,*}`.
5. **Guardrails**: growth_rate cap (e.g. ≤ 1.02–1.1/step after warmup), d_coef, allow slow decrease
   (e.g. d tracks a max over a window rather than all-time max) — needed because non-convex d̂ is
   not a certified lower bound anymore.
6. **Warmup**: with unit scaling + hypersphere constraints, early updates are bounded by construction
   (sphere radius), so d-growth risk is lower; can start from d0 = small fraction of O(1) rather than 1e-6.
7. **Combine with schedule-free** (see `schedule_free.md`): compute Prodigy numerator on the base
   z-sequence, `<g(y_t), z_1 - z_t>`; this is exactly the quantity in SF's large-LR condition.
8. **Tests**: (i) width sweep (64→4096) of an MLP/transformer; the learned d (in normalized coords)
   should be width-constant and final loss should be monotone in width; (ii) compare Prodigy-global
   vs Prodigy-in-μP-coords vs tuned μP Adam; (iii) per-group d_l diagnostics; (iv) scale a single
   layer's multiplier by 10x at init (abc-reparam) — engine-normalized estimator should be invariant,
   vanilla Prodigy should not.

## Empirical claims worth reproducing
- 12 LIBSVM multiclass (multi-margin hinge loss) full-batch, 1000 steps, 10 seeds: Prodigy (GD & DA)
  beats D-Adaptation; beats DoG on 10/12 datasets.
- CIFAR-10, VGG11 & ResNet-50, bs 256, no WD, cosine, lr=1 for Prodigy vs Adam 1e-3, 8 seeds:
  Prodigy closes the gap D-Adapt Adam leaves vs Adam; Prodigy's step size > D-Adapt's (Fig. 2).
- nanoGPT 6-layer Shakespeare: the TeX says bs 256 and then accumulation to 480 without restricting it by method
  (`docs/papers/prodigy.md:182`); clip 1, fp16, AdamW
  β2=0.99, WD 0.1, lr 1e-3, cosine+100-step warmup; Prodigy ≈ tuned AdamW train loss; d is consistent across 8 seeds.
- Large-scale suite values are figure readings or D-Adaptation baselines, not values stated in this TeX
  (`docs/papers/prodigy.md:181`); its text states ViT 74.63% vs Adam 75.4%.
- Validation target for us: reproduce nanoGPT d-trajectory; then show engine-normalized Prodigy gives
  width-invariant d and matches tuned μP-Adam across widths.

## Limitations, open questions, hand-waving
- All guarantees are convex, Lipschitz, deterministic (or at least not stochastic-noise aware). The
  Adam variant (exponential weights β2^{-k/2}, EMA with sqrt(β2), momentum) has **no proof**; theory
  covers only λ_k = β2^{-k^p}, p < 1/3.
- ℓ1 denominator is justified only by the coordinate-wise DA analysis, which carries a dimension
  factor p in the rate.
- Why `d_k` multiplies g in m and v (rather than applying d at the step) is argued from the weighted
  AdaGrad derivation, but in Adam-EMA form it mostly just means d-changes are "smoothed" by EMAs.
- No analysis of interaction with LR schedules, warmup, weight decay, clipping, mixed precision.
- No per-layer theory; no discussion of μP/width scaling; experiments are ≤ ~100M-scale.
- Lower bound is for a very strong adversary (chooses D after seeing x1); general lower bound for
  n >> log(D/d0) is open.
- Open question for us: does d̂ in normalized coordinates converge to an O(1), width-free value?
  Does the non-convex "keeps growing" behavior disappear on the hypersphere (bounded D)?
