# GQA-μP — The Maximal Parameterization Update for Grouped Query Attention

## Citation
- Kyle R. Chickering*, Huijuan Wang*, Mengxi Wu, Alexander Moreno, Muhao Chen, Xuezhe Ma, Daria Soboleva,
  Joel Hestness, Zhengzhong Liu, Eric Xing (UC Davis, USC, MBZUAI IFM, Cerebras, CMU). May 2026.
- arXiv:2605.15290 (v1, 14 May 2026).

## Core idea
Use the spectral-norm view of μP (Yang, Simon, Bernstein 2023: ‖W_0‖, ‖ΔW_t‖ = Θ(√(n/m)) for W ∈ R^{n×m}) as the
*definition* of feature learning, applied to compositional units (layers, residual blocks), not just matrices.
Two innovations: (1) for rank-degenerate weights (GQA's K/V projections are r-fold repeated, so rank ≤ n/r) the
spectral norm over-estimates the typical action on iid inputs; replace it by the **expected operator norm**
‖A‖_E = E_x[‖Ax‖/‖x‖] (x iid Gaussian) for the init condition; (2) this yields a GQA-specific LR (and WD) scale for
K/V projections depending on the repetition factor r. Also re-derives CompleteP's depth scaling (β = Θ(1/L)) and the
μP weight-decay scaling from spectral conditions without the "no lazy learning" desideratum. Empirically the
vanilla Adam-μP passes activation-RMS coordinate checks under GQA yet fails LR transfer across r; spectral coordinate
checks (‖ΔW_t‖) expose the failure, and GQA-μP narrows (but does not eliminate) the drift.

## The exact rules (Table 1; n = embedding width, r = H/p = KV-head repetition factor; PyTorch coupled AdamW)
| | Embed | Unemb | Attn Q, O | Attn K, V | Feed-forward |
|---|---|---|---|---|---|
| Init "var" (listed; effectively std) | 1 | 1 | 1/√n | 1/√n | 1/√n |
| Multiplier | 1 | 1/n | 1 | 1 | 1 |
| LR | 1 | 1 | 1/n | **(1 + √r)/(2n)** | 1/n |
| Weight decay (coupled λ) | 1 | 1 | n | **2n/(1 + √r)** | n |
(The table labels the row "Init. Var." but the values are std-like 1/√n (Eq. 7: σ = σ_0/√n); treat as std.)
- Per-head K/V block W_{p,K} ∈ R^{(n/r)×n}, full W_K^⊕ = concat of r copies along output dim.
- Normalization factor 2 chosen so r = 1 recovers the standard hidden rule η_0/n.
- Adam ε: hidden ε ∝ ε_0/n (App A.1: Adam update not width-invariant unless ε scales with gradient Θ(1/n); in
  practice ε = 1e-12 suffices). Experiments used ε = 1e-9/n.
- Decoupled (Loshchilov–Hutter) WD: λ = λ_0 (no width scaling) — footnote 2.
- Depth: residual G_ℓ(x) = x + β g_ℓ(x) with **β = Θ(1/L)** (CompleteP α = 1).

## Derivation principles
### Spectral feature-learning condition (Eq. 1) promoted to a definition
‖W_0‖ = Θ(√(n/m)) and ‖ΔW_t‖ = Θ(√(n/m)) (for W: R^m → R^n), applied recursively to every compositional unit.
It implies Yang–Hu feature learning (‖h‖, ‖Δh‖ = Θ(√n)) but not conversely: e.g. ΔW = o(1) in spectral norm but
paired with Θ(1) change of an extra factor can still pass the activation check (the text's toy with L^{-α}
contributions). Hence activation-RMS coordinate checks are *necessary but not sufficient*; check ‖ΔW_t‖ too.

### Adam re-derivation (App A.1, Bai–Yin)
Adam step r̂_t has Θ(1) entries (for small ε), and its spectral norm follows Bai–Yin by shape:
- input layer (vector-like, n×fixed): ‖ΔW‖ = η·Θ(√n) = Θ(√n) ⇒ η = Θ(1);
- hidden (n×n): ‖ΔW‖ = η·Θ(n) = Θ(1) ⇒ η = Θ(1/n);
- output (fixed×n), target √(1/n): multiplier-free ‖ΔW‖ = η·Θ(√n) = Θ(n^{-1/2}) ⇒ η = Θ(1/n). Table 1 instead
  uses a 1/n forward multiplier with LR Θ(1): effective ‖ΔW‖ = (1/n)·η·√n = η/√n — same thing in another gauge.
(Implicit assumption: Adam update is low rank / sign-like so ‖r̂‖ ≈ √(rows·cols); for a dense iid ±1 matrix the
spectral norm would be √rows + √cols. The paper applies "Bai–Yin" loosely — see limitations.)

### GQA K/V projections (Sec 3.2)
- Init: expected operator norm of the r-fold concatenation W^⊕ (n×n, entries σ): LLN + CLT give
  ‖W_0^⊕‖_E = Θ(σ√n) ⇒ σ = Θ(n^{-1/2}) (same as dense).
- Spectral norm of the constituent W_0 ∈ R^{(n/r)×n} by Bai–Yin: σ(√n + √(n/r)) = Θ((1+√r)/√r) with σ = n^{-1/2};
  and ‖W^⊕‖ = √r‖W‖ (Lemma 1), so spectral and expected norms disagree by the rank deficiency.
- Update: require ‖ΔW_t‖ = Θ(‖W_0‖) (constituent). Adam: ‖ΔW_t‖ = η‖r̂_t‖ = Θ(η n/√r) (sign-like (n/r)×n
  matrix, ‖·‖ ≈ √(n/r · n)). Equate: η n/√r = (1+√r)/√r ⇒ **η = Θ((1+√r)/n)**, normalized to η_0(1+√r)/(2n).
- WD: keep ηλ constant ⇒ λ = 2n/(1+√r)·λ_0.

### Weight decay (Sec 3.1)
ΔW_t = −λη W_t − η r̂_t. Balance ‖ληW_t‖ = Θ(‖ηr̂_t‖) = Θ(‖ΔW_t‖) ≈ Θ(‖W_t‖) ⇒ **λη = Θ(1)** (per-step shrink
Θ(1)... relative). With μP η: input Θ(1) ⇒ λ Θ(1); hidden/output η Θ(1/n) ⇒ λ = Θ(n). Argues any λ = λ_0 n^{1±δ}
either lets decay dominate (weights → 0) or vanish (plain Adam). For decoupled WD: λ = λ_0 constant.

### Depth (Sec 3.3) — spectral recursion
Assumptions: ‖x‖ = Θ(√n); ‖g_ℓ‖ = Θ(1), ‖Δg_ℓ‖ = Θ(1), g_ℓ full-rank, β‖g‖ < 1; no exact cancellation.
Composition G^t_ℓ = G^t_{ℓ−1} + β g^t_ℓ ∘ G^t_{ℓ−1} ⇒ ‖G_{ℓ+1}‖ ≲ (1 + (ℓ+1)β) by induction ⇒ ‖G_L‖ = Θ(1 + βL)
⇒ need βL = Θ(1) ⇒ **β = Θ(1/L)**; β = Θ(L^{-γ}), γ > 1 makes branches vanish. Claims to recover CompleteP without
the laziness desideratum. (Note: this argument uses norms, so it cannot distinguish α = 1/2 variance-based
arguments; it implicitly assumes worst-case coherent accumulation across depth.)

## Assumptions (→ engine knobs)
- `feature_learning_criterion ∈ {activation_rms (Yang–Hu), spectral (Yang–Simon–Bernstein), expected_operator}` —
  the paper argues the stricter spectral/expected-operator criterion is the right target.
- `rank_model`: tensors built by tying/repeating parameters (GQA r-fold repeat, weight sharing) need a rank-aware
  norm; engine must know the *parameter* shape vs the *effective operator* shape.
- Adam update modelled as sign-like with Θ(1) entries and spectral norm ≈ √(rows·cols) (low-rank) — an assumption
  about update stable rank.
- Width scaled at fixed head size; r treated as a (formally) scaling variable though in practice r ≤ 16.
- PyTorch coupled WD (λ ∝ 1/η); decoupled WD would be constant.
- Depth: norm-based composition with no cancellation ⇒ α = 1.

## What an engine needs
1. **Parameter-tying / broadcast primitive** (repeat_interleave / expand of KV heads): the backward of a repeat is
   a sum over r copies — gradient scale changes, and the effective operator has rank n/r. The engine should
   propagate both an "entry scale" and a "spectral/operator scale" and know when they diverge (rank-deficient,
   repeated, or low-stable-rank tensors).
2. Norm calculus per tensor shape: Gaussian iid init spectral ‖W‖ ≈ σ(√rows + √cols); expected-operator norm on
   iid inputs ‖W‖_E ≈ σ√rows (‖Wx‖ ≈ σ√rows‖x‖); sign-like low-rank update ‖·‖ ≈ √(rows·cols)·entry.
3. A target choice: ‖ΔW‖ = Θ(‖W_0‖) (relative update) vs ‖ΔW‖ = Θ(√(d_out/d_in)) (absolute spectral target). For
   full-rank square matrices these coincide; for GQA they differ — the paper uses the constituent spectral norm for
   ΔW but the expected-operator norm for init. The engine should make this choice explicit.
4. WD rule: keep η·λ constant (coupled) or λ constant (decoupled).
5. Spectral coordinate check as a validation primitive (track ‖ΔW_t‖ per tensor across r / width).

## Empirical claims (validation targets)
- 125M-ish models (width 768, depth 7, 12 heads, d_head 64), KV heads ∈ {1,2,3,4,6,12} (r = 12..1), 10 TPP, 3 seeds:
  SP optimal LR drifts; vanilla Adam-μP optimal LR drifts with r; GQA-μP narrows spread (Fig 1). Noise grows as KV
  heads decrease.
- Activation-norm coordinate check passes under vanilla μP across r (Fig 4) but ‖ΔW_t‖ check shows non-linear
  r dependence (Fig 5); GQA-μP flat (Fig 6).
- 20 TPP, 136M proxy → 1.2B target, r ∈ {1,2,4,8}: target optimum 2^{-9} for both; vanilla proxy optima at
  2^{-8.5} for 3/4 r values; GQA-μP matches target for r ∈ {4,8}, off by half a power for r ∈ {1,2}.
- WD transfer (3 TPP, 26M→177M non-emb, width/depth/batch/iters scaled): variance of optimal LR across sizes
  SP 1.34, μP 4.75e-2, μP+WD-scaling 5.54e-3; τ_epoch = 1/(η_0 λ_0 iters) transfers slightly better than λ.
- Batch size rule used: B ∝ √(tokens) (B = 0.000733·√n_tokens, following Bergsma et al.).

## Limitations / disagreements / hand-waving
- Asymptotics in r are formal (r ≤ 16 in practice); authors suggest avoiding GQA when transfer is critical — they
  describe a dichotomy: transfer with noisy dynamics vs stable dynamics with shifted optimum.
- Mixed norms: init uses expected-operator norm of W^⊕, update uses spectral norm of the constituent W and targets
  ‖W_0‖ rather than √(d_out/d_in) — not fully consistent; the factor (1+√r)/2 is essentially a Bai–Yin aspect-ratio
  correction for an (n/r)×n matrix.
- Adam update spectral norm "via Bai–Yin" is inconsistent with the sign-like low-rank structure used in TP/
  preconditioned-optimizer analyses (low-rank: ‖·‖ ≈ √(mn); dense random: √m + √n). Their GQA result uses the
  low-rank form (n/√r); their Adam hidden derivation uses Θ(n) (also low-rank form). OK but unstated.
- Gradient to W_{p,K} sums over r repeated copies; the Adam-normalized update is insensitive to this, but for
  SGD/Muon/Shampoo the r-sum changes gradient scale — not addressed.
- Table 1 labels init as variance but gives std values; the unembedding multiplier 1/n with LR 1 differs in gauge
  from Complete(d)P (no multiplier, LR 1/n, init var 1/n²) — equivalent for Adam only if ε is also moved.
- Depth argument uses norm upper bounds; it does not engage with α = 1/2 variance-based stability or with
  Complete(d)P's finding that α = 1/2 also transfers.
- Small models (≤1.2B), OpenWebText only; ε handling "avoidable in practice with 1e-12".
- Relatedly Zheng et al. 2026 ("Spectral condition for μP under width-depth scaling", arXiv:2603.00541) apply the
  spectral framework to many optimizers — worth reading for the engine.
