# The Road Less Scheduled (Schedule-Free SGD / AdamW)

## Citation
- Aaron Defazio (Meta FAIR, research co-lead), Xingyu (Alice) Yang (Meta FAIR, engineering co-lead),
  Harsh Mehta (Google Research), Konstantin Mishchenko (Samsung AI Center), Ahmed Khaled (Princeton),
  Ashok Cutkosky (Boston University, senior author).
- NeurIPS 2024. arXiv:2405.15682 (v4, 29 Oct 2024).
- Code: https://github.com/facebookresearch/schedule_free. Won MLCommons AlgoPerf 2024 Self-Tuning track.

## Core idea (one paragraph)
Schedules that depend on the stopping time T (cosine, linear decay) beat anytime schedules and
Polyak-Ruppert (PR) averaging in practice. Schedule-Free (SF) replaces the schedule with a specific
**interpolation between PR averaging and primal averaging**: the base optimizer runs on a fast
sequence z with a constant LR; x is a uniform (or LR²-weighted) running average of z; and gradients
are evaluated at y, an interpolation of z and x with constant weight β. A new online-to-batch
conversion theorem shows `F(x_T) - F* <= (weighted regret of z)/Σw` for *any* β_t ∈ [0,1] and any
online learner producing z, so SF inherits worst-case optimality for any β (unlike EMA momentum).
The averaging implicitly implements a linear-decay schedule "ending at the current step", which is
why no schedule and no T are needed. It still needs a base LR (and warmup, WD); optimal SF LRs are
typically much larger than scheduled ones.

## Algorithms (exact)

### Schedule-Free SGD (eqs. 3–5)
```
z_1 = x_1
for t = 1..T:
    y_t     = (1-β) z_t + β x_t                 # gradient location
    z_{t+1} = z_t - γ ∇f(y_t, ζ_t)              # base sequence (SGD, constant γ)
    x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1},   c_{t+1} = 1/(t+1)   # evaluation sequence
return x_T
```
- β = 0 → Polyak-Ruppert averaging (grad at z). β = 1 → primal averaging (grad at x). Default β = 0.9
  (α := 1-β = 0.1). The immediate effect of g_t on y is (1-β) g_t, same as EMA momentum; the rest
  enters slowly via x.
- Theorem 1: F convex, G-Lipschitz, `D = ||x1 - x*||`, `γ = D/(G sqrt(T))` ⇒ `E[F(x_T) - F*] <= DG/sqrt(T)`
  **for any β ∈ [0,1]** (EMA momentum can hurt worst-case rate in non-smooth setting).

### General online-to-batch (Theorem 2)
```
x_t = Σ_{i<=t} w_i z_i / Σ_{i<=t} w_i  = (1 - c_t) x_{t-1} + c_t z_t,  c_t = w_t / Σ_{i<=t} w_i
y_t = β_t x_t + (1-β_t) z_t
g_t = ∇f(y_t, ζ_t)
⇒ E[F(x_T) - F(x*)] <= E[ Σ_t w_t <g_t, z_t - x*> ] / Σ_t w_t      (for any online learner z)
```
Recovers: PR averaging (w=1, β=0); primal averaging / Nesterov-Shikhman / Cutkosky anytime (w=1, β=1);
linear-decay last-iterate result of Zamani-Glineur / Defazio et al. 2023 (w=1, β_t = t/T).
Proof idea: identity `w_{1:t}F(x_t) - w_{1:t-1}F(x_{t-1}) - w_t F(x*) <= w_t <∇F(y_t), z_t - x*>`,
using `z_t - y_t = β_t/(1-β_t)(y_t - x_t)` and monotonicity of subgradients.

### Momentum form (Theorem 4, App. B)
With `Δ_t = z_{t+1}-z_t`, `m_t = x_{t+1}-x_t`, `u_t = y_{t+1}-y_t`:
```
m_t = (w_{t+1} w_{1:t-1})/(w_t w_{1:t+1}) m_{t-1} + (w_{t+1}/w_{1:t+1}) Δ_t
u_t = (β_t + (β_t - β_{t+1}) w_{1:t}/w_{t+1}) m_t + (1-β_t) Δ_t
```
Constant β, w=1: `m_t = (t-1)/(t+1) m_{t-1} + Δ_t/(t+1)`, `u_t = β m_t + (1-β) Δ_t`.
Linear decay recovered: need coefficient of m_t to vanish ⇒ α_t = 1-β_t satisfies
`α_{t+1} = ((t+1)α_t - 1)/t`, solved by α_t = (T-t)/T (linear decay) or α_t = 1 (PR). General w:
`α_t = w_{t+1:T}/w_{1:T}` (Defazio et al. 2023 refinement result).

### Schedule-Free AdamW (Algorithm 1)
```
input: x1, γ, decay λ, T_warmup, β1, β2, ε
z1 = x1; v0 = 0
for t = 1..T:
    y_t = (1-β1) z_t + β1 x_t                          # momentum via interpolation
    g_t ∈ ∂f(y_t, ζ_t)                                  # gradient at y
    v_t = β2 v_{t-1} + (1-β2) g_t^2
    γ_t = γ · sqrt(1 - β2^t) · min(1, t/T_warmup)       # warmup + Adam bias-correction fused into LR
    z_{t+1} = z_t - γ_t g_t / (sqrt(v_t) + ε) - γ_t λ y_t   # decoupled WD evaluated at y
    c_{t+1} = γ_t^2 / Σ_{i<=t} γ_i^2
    x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}
return x_T
```
- No first-moment EMA: β1 is used only as the interpolation constant. No first-moment bias correction.
- c weighting by γ_t² (eq. 23): after warmup it decays as 1/t; weights proportional to (powers of) LR,
  motivated by Theorem 2 (weights ∝ polynomials of LR). This was "greatly improved" performance vs
  uniform when warmup is used.
- WD at y (not z or x): "significantly better" on ImageNet and NanoGPT.
- Memory: same as base optimizer. Store z and one of {x, y}; `x = (y - (1-β) z)/β`. PyTorch impl keeps
  z plus a buffer holding y during training and x during eval (swap via `optimizer.train()/eval()`).
- BatchNorm: running stats computed at y; must be recomputed at x before eval (few training batches, or
  PreciseBN). Hurt AlgoPerf Conformer/DeepSpeech results.
- Official code (not paper; verify) generalizes weights to `w_t = t^r · (max_{i<=t} γ_i)^{weight_lr_power}`
  with defaults r=0, power=2. AlgoPerf entry used "polynomial in c_t average" r = 0.75.

### Other variants in the appendices
- Theorem 5 (Bregman-exact version): adds negative Bregman terms `-(w_t/α_t)B(y_t,x_t) - w_t(1-α_t)/α_t B(x_t,y_t) - w_{1:t-1}B(x_{t-1},x_t) - w_t B(x*,y_t)`.
- Acceleration (App. D): with an optimistic online learner for z, `w_t = t`, `α_t <= 1/(5(t-1))`,
  L-smooth: `E[F(x_T)-F*] = O(D^2 L/T^2 + Dσ/sqrt T)` without knowing L or σ (needs D bound for
  the projection in Lemma 1).
- Strongly convex (App. E): `z_{t+1} = Π_{||z||<=D}[z_t - 2(g_t + μ(z_t - y_t))/(μ(t+1))]`, w_t=t ⇒
  `O((G + 2μD)^2/(μ(T+1)))`.
- Large step size (Thm 3 / Thm 7): SGD z-sequence with **γ = D/G** (not D/(G sqrt T)) still gives
  `(1/T)Σ<g_t, z_t - z*> = O((D/T) sqrt(Σ||g_t||^2))` **provided the checkable condition**
  `Σ_t <g_t, z_t - z_1> <= D sqrt(Σ_t ||g_t||^2)` holds. Authors check it with z* = x_T and report it
  holds in every experiment. Proof reuses D-Adaptation identities:
  `Σγ<g_t, z_t - z_1> = ½Σγ²||g_t||² - ½||s_{T+1}||²`, `Σγ<g_t, z_t - z*> <= ||s_{T+1}|| D + Σγ<g_t, z_t - z_1>`.

## What is estimated / geometry / invariance
- SF estimates nothing; it removes the *horizon* T, not the LR scale. The LR γ still encodes D/G.
- Relation to D-estimation: Theorem 3's condition involves `Σ<g_t, z_1 - z_t>` — **exactly the
  D-Adaptation/Prodigy numerator evaluated on the z-sequence**. The regret framing (Thm 2) says any
  online learner can drive z, including a parameter-free one (Prodigy/D-Adapt/coin-betting). So
  "Schedule-Free Prodigy" is a natural composition: y-gradients, z updated by Prodigy-Adam with d
  estimated from `<g(y_t), z_1 - z_t>` and `||Σ λ g||_1`. (The official repo has community/official
  SF-Prodigy-style variants; not covered by this paper.)
- Reparameterization: all SF operations (interpolation, averaging) are linear and coordinate-wise,
  so they commute with any fixed per-tensor linear reparameterization x = ρ ⊙ x'. SF itself is
  abc-neutral: invariance/non-invariance is entirely inherited from the base optimizer on z (AdamW
  here: invariant to gradient scale per tensor, not to per-tensor parameter scaling; the μP LR ratios
  must still be supplied as per-group γ). Warmup & c-weights are global scalars → fine if per-group
  LR multipliers are constant in time; if per-group LRs differ in *schedule*, c_t should be per-group
  (weights ∝ γ_{l,t}²).
- Hypersphere constraints: x (a convex average of z's) and y leave the sphere (norm < 1 when z's
  differ in direction). Options: (a) run SF in an unconstrained parameterization and normalize in
  the forward pass (weights are scale-invariant, so averaging only affects direction — but norm
  shrinkage changes the effective angular LR on z vs x); (b) renormalize y and x after each step
  (projected averaging ≈ Fréchet-mean approximation on sphere; theory not covered); (c) average in the
  tangent space at x (Riemannian averaging). Also z on a sphere with a large constant γ may move far
  along the sphere; the averaging then mixes nearly-orthogonal directions, collapsing norm.
- Weight decay semantics change: WD applied at y with constant γ acts like L2 with strength γλ on the
  fast sequence; λ optimum differs from scheduled AdamW (NanoGPT 0.05 vs 0.1).

## Known failure modes / reliability issues
- **LR and WD still must be swept**; best values differ from scheduled ones (authors' stated primary
  practical limitation). SF optimal LRs are larger: CIFAR-10 WRN SGD 10 vs cosine 0.2; CIFAR-100
  DenseNet 5 vs 0.05; ImageNet ResNet-50 1.5 vs 0.05; NanoGPT AdamW 0.005 vs 5e-4; IWSLT 0.02 vs 0.01.
- **β sensitivity at scale**: β = 0.9 works everywhere except NanoGPT (124M), where loss started to
  increase rapidly (similar to Polyak averaging divergence in App. H); β = 0.98 was stable. So
  transformers/LLMs need larger β (more primal-averaging-like coupling).
- **Gradient clipping must be disabled** for SF NanoGPT runs ("crucial").
- Warmup is still necessary (linear, ~2–5%).
- BatchNorm stats must be recomputed at x.
- Mild horizon dependence of the optimal LR (similar to schedules); for short runs (≤ 25 epochs)
  larger LRs are better (Fig. 10).
- Polyak averaging diverges on NanoGPT (App. H: test loss 5.59), primal averaging slow (3.06); SF 2.878
  at 200k — interpolation is essential.
- No gradient-norm collapse at end of training (Fig. 6) — good for continued learning, but also means
  the last "annealed" basin-settling of a schedule is replaced by averaging; performance hinges on x.

## Relevance to engine + parameter-free design
1. SF solves the **schedule** axis; Prodigy-style estimation solves the **scale** axis; the engine solves
   the **relative per-tensor scale** axis. Together: LR-free *and* schedule-free, with only β (and
   maybe WD) left.
2. Compose as: engine gives ρ_l (μP ratios) and norms; z-sequence = Prodigy-Adam (or sign/Muon) in
   engine-normalized coordinates; d estimated from `Σ λ_t <g(y_t), z_1 - z_t>` / `Σ_l ρ_l ||s_l||_*`;
   c_{t+1} ∝ (d_t γ_t)² weights (Thm 2 allows w_t depending on the past, as long as independent of ζ_t;
   using d_t which depends on past gradients is standard for D-Adapt analyses but the independence
   assumption in Thm 2 should be checked — w_t must not depend on ζ_t, which d_t (computed before g_t)
   satisfies).
3. Large-LR condition as a runtime diagnostic: monitor `Σ<g_t, z_t - z_1>` vs `D̂ sqrt(Σ||g_t||²)`
   (with D̂ = ||x_T - z_1||-proxy). Violations flag an overestimated d.
4. Because SF LRs are ~10× larger than scheduled LRs, a Prodigy estimate calibrated on the z sequence
   (constant-LR) will naturally land at "SF-scale" values; don't transfer d from scheduled runs.
5. Unit scaling interaction: SF adds no scale-dependent constants (β, c_t are dimensionless), so with
   unit-scaled tensors and ρ_l from the engine, β = 0.9–0.98 should transfer across width. Test whether
   the NanoGPT need for β = 0.98 is a width/depth effect (engine could then prescribe β(depth)).
6. Tests: (i) SF-AdamW with μP ratios, width sweep: does optimal γ transfer? (ii) SF-Prodigy in
   normalized coords vs SF-AdamW tuned; (iii) β sweep {0.9, 0.95, 0.98} across width/depth to see if the
   instability at 0.9 is scale-dependent; (iv) hypersphere: projected vs unprojected averaging.

## Empirical claims worth reproducing (validation targets)
- 28 problems overall. Deep learning (Fig. 5): CIFAR-10 WRN-16-8 SF 96.03% vs cosine 95.73% vs
  step 95.59%; CIFAR-100 DenseNet 78.71 vs 77.41; SVHN ResNet-3-96 98.40 vs 98.27; ImageNet ResNet-50
  76.90 vs 76.90 (tie); IWSLT14 LSTM test loss 4.18 vs cosine 4.23 (PR 4.35, primal 4.44); fastMRI
  SSIM 0.9112 vs 0.9110; DLRM 0.7915 vs linear-decay 0.7906; MAE ViT fine-tune 83.54 vs 83.52;
  NanoGPT 124M OpenWebText 2.831 vs cosine 2.853 (600k steps, bs 12×40 GPUs×16 accum, 1024 ctx).
- SF tracks the Pareto frontier of loss vs training time for cosine schedules of different lengths in a
  single run (Fig. 1) — cheap to reproduce on a small GPT: one SF run vs several cosine runs.
- Convex: 12 LIBSVM logistic-regression problems, SF beats PR, primal averaging, and linear decay
  (faster on 11/12, higher acc on 6, ties rest).
- Quadratic toy (Fig. 3): 20-dim quadratics, eigenvalues log-uniform in [1e-6, 1]: β < 1 allows
  convergence at much larger γ than β = 1 — easy unit test of an implementation.
- ImageNet momentum sweep (Fig. 9, 200 epochs): β = 0.9 best (77.78%) vs 0.75/0.95/0.98.
- AlgoPerf self-tuning: beats NAdamW baseline on WMT, ViT, fastMRI, OGBG; ties Criteo, Conformer;
  slightly worse DeepSpeech. Hyperparameters: lr 0.0025, 1-β1 = 0.1, β2 = 0.9955, WD 0.0812,
  warmup 2%, dropout 0.1, label smoothing 0.2, c_t polynomial 0.75.
- Hyperparameters table (App. G): CIFAR-10 SF lr 10, WD 1e-4, warmup 5%, bs 128; ImageNet SF lr 1.5,
  WD 5e-5, bs 32×8; IWSLT SF lr 0.02, β1 0.9, β2 0.98, WD 0.05, warmup 5%; NanoGPT SF lr 0.005,
  β 0.98, WD 0.05, warmup 2000, grad clip 0; DLRM SF lr 5e-4, β2 0.999, no warmup; MRI SF lr 0.005.

## Limitations, open questions, hand-waving
- Theory is convex (Lipschitz) + online-to-batch; the non-convex success is empirical. The claim that
  large LRs (γ = D/G) work is supported only by a conditional theorem whose condition is checked
  empirically, plus a conjecture about asymptotically quadratic behavior (Bach & Moulines).
- Why β=0.9 is optimal and horizon-independent is empirical (one ImageNet sweep).
- c_t ∝ γ_t² weighting is heuristic ("motivated by" Thm 2), as is the fused bias-correction/warmup LR.
- No analysis of Adam's preconditioner changing over time within Theorem 2 (the regret of the Adam
  z-sequence is assumed, not proven).
- Interaction with parameter-free LR estimation, per-layer LRs, μP, normalization layers beyond BN,
  and constrained (spherical) parameters is not studied.
- Open for us: (1) does SF + certificate-based d estimation remain stable at LLM scale (β, clipping)?
  (2) Which sequence should the D-estimator use (z vs y) and which reference point (z_1 vs x_1)?
  (3) Correct averaging on the hypersphere; (4) whether engine-provided ratios make β transfer.
