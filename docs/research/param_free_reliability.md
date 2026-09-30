# Towards Reliability of Parameter-free Optimization (AdamG / GOG)

## Citation
- Yijiang Pang, Shuyang Yu, Bao Hoang, Jiayu Zhou (Michigan State University).
- "Towards Reliability of Parameter-free Optimization", preprint, arXiv:2405.04376 (v3, 27 May 2024).
- Proposes GOG (Golden step size Over Gradients, AdaGrad-Norm based) and ADAMG (Adam with the Golden
  step size), plus a "reliability" evaluation criterion.

## Core idea (one paragraph)
Instead of estimating the distance to solution D online (D-Adaptation/Prodigy/DoG), the authors
choose the *numerator* of the AdaGrad-Norm step as a fixed power of the accumulated squared-gradient
sum, `η = s(v) = p·v^q`. Starting from a known non-convex AdaGrad-Norm bound (Wang et al. 2023),
they model the bound as `h(η, x) = (γ1 η^2 + γ2 η ln x + γ3/η)/sqrt(x)` with `x = v_K`, restrict to
η that keep "tuning-free convergence" (h → 0 as x → ∞), and pick the η that maximizes the *expected*
bound (a proxy for "largest non-divergent step") over a uniform prior on x, then halve it
(since the optimal step for smooth descent is ½ of the divergence threshold). This gives
`η_gold = ½ lim_{t→1/4^-} x^t`, i.e. `η ≈ 0.5 · v^{0.25^-}`. The resulting step is claimed to be
independent of the problem constants γ1..γ3. They build it into AdaGrad-Norm (GOG) and Adam (ADAMG),
and introduce a *reliability* metric: fraction of tasks on which a parameter-free method is within 5%
of the best hand-tuned Adam, averaged over task categories grouped by which Adam LR was best.

## Algorithms (exact)

### Algorithm 1 — GOG (AdaGrad-Norm + golden step size)
```
input: x1, step size η_k (default 1), objective f, p, q
v1 = 0;  s(x) = p x^q
for k = 1..K:
    g_k ∈ ∂f(x_k, ξ_k)
    v_{k+1} = v_k + ||g_k||^2                  # scalar, global AdaGrad-Norm accumulator
    r_{k+1} = s(v_{k+1}) = p · v_{k+1}^q
    x_{k+1} = x_k - η_k · r_{k+1}/sqrt(v_{k+1}) · g_k
```
Effective step on g: `η_k p v^{q - 1/2}`; with q≈0.24, ~ `p · v^{-0.26}`.

### Algorithm 2 — ADAMG (Adam + golden step size)
```
input: x1, η_k (default 1, cosine-annealed in experiments), p, q, β1, β2, β3, ε
init:  m1 = 0, v1 = 0, r1 = 0 ;  s(x) = p x^q
for k = 1..K:
    g_k ∈ ∂f(x_k, ξ_k)
    v_{k+1} = β2 v_k + (1-β2) g_k^2               # coordinate-wise
    v̂_{k+1} = v_{k+1} / (1 - β2^k)
    r_{k+1} = β3 r_k + (1-β3) s(v_{k+1})          # coordinate-wise, uses *uncorrected* v
    m_{k+1} = β1 m_k + (1-β1) r_{k+1} g_k          # golden numerator folded into momentum
    m̂_{k+1} = m_{k+1} / (1 - β1^k)
    x_{k+1} = x_k - min(η_k, 1/sqrt(k)) · m̂_{k+1} / (sqrt(v̂_{k+1}) + ε)
```
Defaults: `β1 = 0.95, β2 = 0.999, β3 = 0.95, ε = 1e-8`; experiments use `s(x) = 0.2 x^{0.24}` for all
tasks (theory says p → 1/2, q → 1/4^-). `η_k = 1` with cosine annealing (Appendix A.3: constant η_k=1
gives about the same results).
- `min(η_k, 1/sqrt(k))`: since η_k ≤ 1, this is effectively a built-in **1/sqrt(k) decay** (the
  "piratical practice" borrowed from stochastic analysis); cosine only matters at the very end.
- Folding `r` into momentum mirrors D-Adapt Adam (which puts d_k into m).

### Scale behaviour of ADAMG (my analysis; the paper does not state this)
Per coordinate, with `v ≈ g_rms^2` in steady state:
`|Δx| ≈ (1/sqrt k) · p · v^{q} · |g| / sqrt(v) ≈ (1/sqrt k) · p · g_rms^{2q}` = `(1/sqrt k)·0.2·g_rms^{0.48}`.
So the effective per-coordinate Adam LR is ≈ `0.2 · g_rms^{0.48} / sqrt(k)`:
- **Not invariant to gradient/loss scale** (Adam and Prodigy are). f → αf scales every step by α^{0.48}.
  The paper's "scale-free" claim (Sec. 3.4) refers to independence of γ1..γ3 in the *derivation*, not
  to invariance of the trajectory; ADAMG's trajectory does depend on α.
- It is implicitly **per-coordinate adaptive in LR magnitude**: coordinates/tensors with small typical
  gradients get smaller steps. This accidentally approximates some layer-wise scaling (e.g. under μP-ish
  setups hidden-weight gradient entries shrink with width, so steps shrink ~ n^{-0.48} rather than the
  μP-correct n^{-1} for Adam on hidden matrices). It is a heuristic "D proxy": |g| as a stand-in for
  how far a coordinate should move.
- The sensitivity to p (Table 12–14) confirms a residual unit-dependence: p=0.5 improves image tasks
  but destroys BERT fine-tuning (CoLA 0.0, SST-2 50.9, STS-B 26.3). So a hidden hyperparameter remains.

## Theory / derivation (and where it's hand-wavy)
- Assumptions: L-smooth, affine noise variance `E||g||^2 <= D0 + D1 ||∇f||^2`.
- Corollary 3.3 (variant of Wang et al. 2023 Thm 2): for AdaGrad-Norm with any constant η:
  `min_k ||∇f(x_k)||^2 <= (1/O(sqrt(v_K))) · ( 4/η (f(x1)-f*) + 2 D1 ξ(0) + (2(LηD1)^2 + D1(Lη)^2 + D0/2)·4/sqrt(v0) + 2Lη ln v_K )`.
- Abstracted: `h(η, x) = (γ1 η^2 + γ2 η ln x + γ3/η)/sqrt(x)`. Constraint `lim_{x→∞} h = 0` forces
  η = O(x^t) with t ∈ (-1/2, 1/4).
- "Golden step": `η_gold = ½ argmax_η E_{x~U(C1,C2)} h(η, x)` subject to the constraint. For η = x^t,
  `E h ≈ O(C2^{-1/2 + 2t})`, maximized as t → 1/4^- giving O(1); for constant η, `E h ≈ O(ln C2/sqrt C2)`.
  So they pick t → 1/4 from below.
- Hand-waving:
  1. They **maximize an upper bound** on the gradient norm as a proxy for "the largest step before
     divergence". Maximizing a bound does not identify a divergence threshold; the logic is heuristic.
  2. The uniform prior on v_K is arbitrary; the result "t → 1/4" is driven by the constraint boundary.
  3. The ½ factor comes from the quadratic descent lemma, but it is applied to a quantity (argmax of h)
     that is not the divergence step size.
  4. Corollary 3.3 holds for **constant** η; the algorithm uses η depending on v_K (App. D.2 swaps in
     dynamic v_k and argues heuristically that the same order is obtained, requiring
     `Σ v_k^q ≈ v_K^{q+1}/(q+1)`, which is an unverified condition on the trajectory).
  5. No convergence proof for ADAMG; momentum/EMA/1/sqrt(k)/bias-corrections are all heuristic.
  6. The authors acknowledge the diverging step size for AdaGrad-Norm isn't directly connected to the
     progressive update formula.
- Scale-free discussion: cites NGD (`x_{k+1} = x_k - η ∇f/||∇f||`, `η_opt = D0/sqrt(K)`) as scale-free;
  notes that parameter-free ≠ ability to arbitrarily scale the derived step.

## What is estimated, which norm, global vs per-layer
- GOG: nothing is estimated about D; the numerator is `p · (Σ||g||^2)^q` — a global (whole-model)
  ℓ2 gradient-energy statistic. It acts as a proxy for D·G growth (DoG-like `r̄/sqrt(v)` with
  `r̄` replaced by a power of v).
- ADAMG: per-coordinate EMA statistics; the "golden" numerator is per-coordinate, i.e. implicitly
  **per-parameter** step magnitudes ∝ g_rms^{0.48}.
- Reparameterization: under x = c·x' for one tensor (optimizing x'), g_{x'} = c·g_x, so the step in x'
  is ∝ c^{0.48}, and the induced step in x is ∝ c^{1.48}, whereas an invariant method would leave the
  x-step unchanged (c^0). Plain Adam has mismatch c^{1} (step in x' is fixed at lr); ADAMG is worse,
  c^{1.48}. **Not abc-invariant**. Under f → αf, steps scale as α^{0.48}. Both break the kind of
  invariance an engine wants.

## Evaluation protocol ("reliability")
- 42–43 tasks: image classification (CIFAR-10, CIFAR-100, Tiny-ImageNet) × (DenseNet121, ResNet18,
  ViT-B/16, VGG11) × (pretrained fine-tune for 20 epochs, random init for 100 epochs); language:
  BERT full fine-tune on GLUE (3 epochs) and GPT-2 LoRA (rank 4) on GLUE (3 epochs). 3 seeds.
  Batch 1024 (images, 32/32/64 px), 32 (language). Single RTX A5000.
- Baselines: Adam at LR 1e-2/1e-3/1e-4/1e-5 (+cosine), SGD(-M), DoG, DoWG, GOG, D-Adapt Adam,
  Prodigy Adam (both with lr 1 + cosine), ADAMG.
- Definition 4.1 (Reliability): group tasks by which Adam LR was best; within each group compute the
  fraction of tasks where the method has < 5% performance drop vs best Adam; average the 4 group
  ratios (so each LR-category weighs equally). Unclear if 5% is absolute points or relative — tables
  suggest absolute points of the metric.
- Solution quality: mean over tasks of `max(Perf_bestAdam − Perf_method, 0)`.

## Headline numbers (Table 1 / 4)
| Method | Reliability | Avg gap to best Adam (%) |
|---|---|---|
| DoG | 0.49 | 9.9 |
| DoWG | 0.31 | 12.9 |
| GOG | 0.53 | 9.3 |
| D-Adapt Adam | 0.46 | 18.5 |
| Prodigy Adam | 0.56 | 8.2 |
| Adam(1e-3) fixed | 0.56 | 15.5 |
| ADAMG | **0.76** | **3.0** |

Per-category (best-Adam-LR = 1e-2 / 1e-3 / 1e-4 / 1e-5; denominators 5/14/15/8):
- Prodigy: 1/5, 12/14, 7/15, 6/8. D-Adapt: 4/5, 10/14, 3/15, 1/8. ADAMG: 2/5, 11/14, 15/15, 7/8.
- Reading: Prodigy fails both on tasks needing large LR (1e-2) and on tasks needing small LR
  (1e-4, mostly ViT/VGG from scratch and LoRA). D-Adapt fails small-LR tasks badly (overestimates).
  ADAMG is best at small-LR tasks (its 1/sqrt(k) + g^{0.48} scaling is conservative) and weak on
  large-LR tasks.

Notable individual failures (test acc/score, method vs best Adam):
- ViT-B/16 random init: CIFAR-10 Prodigy 21.1 / D-Adapt 11.3 vs 56.3 (Adam 1e-4); ADAMG 58.1.
  CIFAR-100: Prodigy 5.7, D-Adapt 1.0 vs 27.8; ADAMG 31.5.
- VGG11 random init CIFAR-10: D-Adapt 49.1±27.7 (unstable) vs 77.3.
- GPT-2 LoRA GLUE: Prodigy and D-Adapt collapse broadly (e.g. QQP F1 27.5 / 27.6 vs 81.8; MNLI 33.1 /
  32.8 vs 78.8; STS-B 35.1 / 4.5 vs 84.9); ADAMG 80.8 / 78.8 / 83.9. Plausible cause (my hypothesis):
  LoRA's B=0 init + product parameterization gives very different natural scales for A and B, and a
  global ℓ∞ D estimate is wrong for both; also tiny number of trainable params with large gradients.
- BERT full fine-tune: D-Adapt gives 0.0 CoLA / nan STS-B / 0.0 QQP (divergence); Prodigy MRPC 82.0,
  STS-B 57.6, WNLI 46.5 (worse than chance-ish), otherwise fine. ADAMG CoLA 50.6 vs 57.2.
- Pretrained fine-tuning generally easier for all methods (D small, x0 close to x*).

## Known failure modes / reliability issues (of ADAMG and in general)
- ADAMG still fails on "tail tasks" (authors' limitation 2); weakest when large LR is needed
  (2/5 on 1e-2 category), e.g. randomly-initialized DenseNet/ResNet (68.1 vs 79.6; 75.9 vs 85.3 on C10).
- Hidden hyperparameter p (0.2 vs 0.5) shifts which tasks succeed ("covering shift").
- Built-in 1/sqrt(k) decay makes it horizon-dependent in effect; long pretraining runs would be
  under-stepped late (not tested: no from-scratch LLM pretraining, runs are short).
- Not invariant to loss scale / parameterization (see above) → sensitive to unit conventions — exactly
  what unit scaling would normalize.
- Evaluation limitations: ≤ 100 epochs, small models, no weight-decay study, only Adam-type baselines at
  4 LRs (the "best Adam" is coarse), no warmup ablation, 3 seeds.

## Lessons for engine + parameter-free design
1. **The reliability metric is the right validation target**: evaluate on a task grid whose optimal
   Adam LR spans ≥ 3 orders of magnitude, and report per-category success. A geometry-aware method
   should be uniformly good across categories — failures concentrated in one LR category indicate a
   systematic scale bias (under- or over-estimation).
2. **Most failures of D-estimators are in from-scratch ViT/VGG and LoRA** — i.e. architectures with
   heterogeneous per-tensor scales (patch embed, cls/pos embeddings, LN gains, LoRA A/B). These are
   the cases where supplying μP/unit-scaling ratios should help most. Good first targets.
3. **ADAMG shows per-coordinate magnitude adaptivity helps reliability** even though it is heuristic.
   The engine can provide the *principled* version: the per-tensor scale ρ_l from μP/unit scaling
   replaces `g_rms^{0.48}` as the relative-scale prior, and a Prodigy-style certificate estimates the
   remaining global scalar.
4. **Unit scaling removes the scale-dependence problem** that forces a p constant in ADAMG: if every
   tensor's gradient and weight are O(1) by construction, a fixed p·v^q numerator becomes meaningful;
   conversely, without unit scaling, any power-law-in-gradient rule is not transferable across models.
5. **Conservative bias beats aggressive bias** for reliability in fine-tuning; pretraining from scratch
   rewards larger steps. A design should (a) start conservative, (b) grow d with a certificate,
   (c) cap growth. Consider an explicit two-sided safeguard: a certified lower bound (Prodigy) and an
   instability upper bound (e.g. loss-spike or update/weight-ratio monitor on the sphere).
6. Concrete ablation grid for us: {vanilla Prodigy, Prodigy-in-engine-coords, ADAMG, ADAMG-in-engine-
   coords (replace g_rms-power by ρ_l), tuned μP-Adam} × {ViT-S scratch, ResNet18 scratch, GPT-2 small
   pretrain, LoRA fine-tune, BERT fine-tune} × widths; report reliability + gap.

## Empirical claims worth reproducing
- ADAMG reliability 0.76 vs Prodigy 0.56 on the 42-task grid (cheap-ish: single A5000, ≤ 8h/task).
- Prodigy/D-Adapt collapse on ViT-B/16 from scratch on CIFAR and on GPT-2 LoRA GLUE — sharp, cheap
  reproductions that our geometry-aware variant must fix.
- ADAMG robustness to removing cosine (Table 10/11): ≤ ~1 pt difference — because of its 1/sqrt(k).
- p-sensitivity (Table 12–14): p=0.5 better for images, catastrophic for BERT.

## Limitations, open questions
- Derivation is heuristic (maximizing an upper bound; arbitrary uniform prior; constant-η corollary
  applied to dynamic η). No convergence guarantee for ADAMG.
- Claimed "scale-free" property is not trajectory scale invariance; ADAMG depends on loss scale.
- Why q = 0.24 not 0.25: numerical safety from the open constraint; p = 0.2 chosen empirically.
- No large-scale pretraining, no width/depth scaling study, no interaction with weight decay/warmup.
- Open for us: can a certificate-based estimator (Prodigy) in engine-normalized coordinates reach
  ADAMG-level reliability without its hidden p and 1/sqrt(k) decay?
