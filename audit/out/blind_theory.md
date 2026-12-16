# Blind theory referee: A (growing d_h), B (d_ff ∝ n²), C (cancelling sum into a norm)

Notation: exponents are powers of n. For a weight, sigma = init-std exponent, mu = Adam lr exponent. For a vector, "x"
= exponent of its coordinate size. Adam: a first step is lr·sign(g ⊗ input) (rank one, entries ±lr), so
ΔW·input contracts by LLN (factor fan_in) and the output update points along sign(g), which has Θ(1) correlation with g.
Sanity sims: `sim.py`, `sim2.py` in this directory (numpy, seconds).

## A. Attention, H fixed, d_h = Θ(n)

Let q, k have coordinate exponents x_q, x_k (sigma_q = x_q − 1/2 by CLT over d_model = Θ(n)), α = n^e,
u_q = mu_q + 1 (Δq = ΔW_q a, LLN over d_model), u_k likewise. Write S = e + x_q + x_k.

Contributions to the scores s_ij = α q_i·k_j (sums over d_h = Θ(n)):

| term | why | exponent |
|---|---|---|
| init α q·k | W_q ⊥ W_k → CLT | S + 1/2 |
| α Δq·k | ∂L/∂W_q ∝ α k ⊗ a, so Δq ∥ sign(k): LLN | e + u_q + x_k + 1 |
| α q·Δk | symmetric | e + u_k + x_q + 1 |
| α Δq·Δk | both aligned | e + u_q + u_k + 1 |
| upstream path | g_a ∋ W_q(0)ᵀ(α ∂L/∂s k), size n^S vs the n^-1 of other paths; a trained upstream layer moves a by Θ(1) along it, then W_q(0)Δa ≈ n^{2x_q}(...)k by LLN over d_model | S + 1 |

The last row is the effect Bordelon et al. find in the backward pass (`docs/papers/multihead_limits.md`, item 3,
[N:1378-1380]: "not visible from a simple heuristic analysis of the forward pass"); under Adam it is a direction
effect: when S > −1 the q/k path dominates g_a, Adam normalises the magnitude, and the aligned Δa blows the logits
up like n^{S+1}. Sim: e = −1/2, x = 0 gives slope 0.40 (pred 0.5); e = −1, x = 0 and e = 0, x = −1/2 give ≈ 0.

Constraints (one step, all of W_q, W_k and upstream trained):
- maximal update of W_q at step 1: e + u_q + x_k + 1 = 0; of W_k: e + u_k + x_q + 1 = 0;
- cross term ≤ 0 and upstream path ≤ 0.

If x_q > u_q the upstream term is S + 1 > e + u_q + x_k + 1 = 0: unstable. If x_q < u_q, W_k's step-1 effect
(e + u_k + x_q + 1) vanishes (zero-init W_q gives W_k an exactly zero first gradient). Hence one-step maximality plus
stability **forces x_q = u_q, x_k = u_k and S = −1**, i.e.

    e + x_q + x_k = −1,   sigma = x − 1/2,   mu = x − 1   (mu − sigma = −1/2; relative update Δq/q = Θ(1)).

(i) The split of x_q, x_k, e is a gauge (Adam abc symmetry with α as the shared multiplier): unobservable in exact
arithmetic, so a **choice** unless another desideratum pins it.
- α derived, q and k required Θ(1) (TP5 desideratum 1, every (pre)activation Θ(1), `tp5.md` "Desiderata",
  TP5.tex:2441-2449): x = 0 **forced** → α = n^-1 (1/d_h), sigma_q = sigma_k = −1/2, mu_q = mu_k = −1. This is TP5's
  μP: Def 4.1 (`tp5.md:306`, TP5.tex:520) and the d_k → ∞ remark (`tp5.md:314`, TP5.tex:2521).
- α = 1: x_q + x_k = −1. Symmetric choice: sigma = −1, mu = −3/2 (q, k coordinates n^-1/2). Asymmetric splits (e.g.
  sigma_q = −1/2, mu_q = −1, sigma_k = −3/2, mu_k = −2) are equivalent.
- α = 1/√d_h: x_q + x_k = −1/2. Symmetric: sigma = −3/4, mu = −5/4.
With α fixed, "q, k Θ(1)" cannot hold; it is the price of the fixed gauge, not a stability failure. Keeping α = 1/√d_h
with q, k Θ(1) (S = −1/2) is unstable via the upstream path (n^{1/2}); lowering only the q/k lr does not fix it.
If upstream of a is frozen (no trainable layer feeds a), the upstream constraint drops and S ∈ [−1, −1/2] is
admissible with mu_q = −2 − e − x_k.

(ii) At init the logits are n^{S+1/2} = **n^{-1/2}: they vanish, softmax uniform at init. This is forced**, not a
choice: Θ(1) init logits (S = −1/2) and maximal update with trained upstream are incompatible. Same conclusion as
`multihead_limits.md` item 3 ("both lead to the same vanishing initial condition for the pre-attention variables",
[N:1380]) and Fig. caption [N:1109] (μP: all A = 0 at init). The choice that remains: how fast they vanish. n^-1/2
(random, nonzero) is the only value keeping both W_q and W_k maximal at step 1; zero-init of W_q (TP5 App. D.2,
`tp5.md:147-149`) is stable and identical in the limit but delays W_k's learning to step 2.

(iii) Lexicographic "largest init, then largest lr": with α free it is ill-posed (the gauge direction raises init and
lr together without bound) unless q, k Θ(1) caps x at 0; with that cap it picks x = 0: α = n^-1, sigma = −1/2,
mu = −1, logits n^-1/2 at init (not zero-init, not Θ(1)). With α fixed the sum x_q + x_k is fixed, so "largest init"
per tensor is order-dependent (x_q = 0, x_k = −1 − e if q is maximised first); only a symmetric tie-break gives the
values above. It never picks Θ(1) init logits, which are unstable.

## B. MLP with N = Θ(n²)

h = W_up a (fan_in n), u = φ(h), out = W_down u (fan_in N = n²).

- sigma_up = −1/2: h Θ(1) (CLT over n). **Forced.**
- mu_down = −2: ΔW_down u = lr·N·Θ(1) (LLN over N). **Forced.**
- Init out: n^{sigma_down + 1} (CLT over N) → stability sigma_down ≤ −1.
- W_up's update through W_down: Δh ∝ sign(φ'(h) ⊙ W_downᵀ g_out) has size n^{u_up} (u_up = mu_up + 1) and Θ(1)
  correlation with W_downᵀ g, i.e. it lies in W_down's n-dimensional row space in R^N, where W_down has singular
  values n^{sigma_down}·√N. So Δout ≈ n^{sigma_down + 3/2 + u_up} = n^{sigma_down + mu_up + 5/2} (not the
  n^{sigma_down + 1 + u_up} CLT reading). Sim: sigma_down = −1, mu_up = −1 gives slope 0.52 (pred 0.5);
  (−3/2, −1) Θ(1) (0.30, 0.33, 0.35 at n = 32, 64, 128); (−3/2, −3/2) ∝ n^-1/2.
- Constraints: Δh ≤ Θ(1) → mu_up ≤ −1; Δout ≤ Θ(1) → sigma_down + mu_up ≤ −5/2.

(i, ii) With W_up's effect on out maximal at step 1 (equality) and both stability bounds:

    sigma_down ∈ [−3/2, −1],   mu_up = −5/2 − sigma_down ∈ [−1, −3/2].

An interval, coupled to mu_up. The two endpoints each satisfy one of the stated strict desiderata and violate the
other; they are **jointly infeasible** for N/n → ∞ (needs sigma_down = −1 and mu_up = −1, but −1 − 1 > −5/2):
- sigma_down = −1, mu_up = −3/2: out Θ(1) at init, but W_up moves its own output h by only n^-1/2 (relative), no
  feature learning in the hidden layer h; its Θ(1) effect on out comes only through the aligned large W_down.
- sigma_down = −3/2, mu_up = −1: h moves Θ(1) (maximal), out at init n^-1/2.
Generally for N = n^ν the conflict appears iff ν > 1 (needs (ν − 1)/2 ≤ 0); at ν = 1 it is the usual μP point.

Which is right: the desiderata as literally stated leave it **undetermined** (a choice), and require a priority.
Under μP's desiderata (TP5.tex:2441-2454, `tp5.md:58`: activations Θ(1), output O(1) "can go to zero at
initialization", every parameter updated maximally) sigma_down = −3/2, mu_up = −1 is **forced**: out is a residual
branch, not a (pre)activation, so its vanishing init is allowed, while desideratum 3 rules out the shrunken mu_up.
The spectral condition gives the same point: ‖W_down‖_* ~ √(n/N) = n^-1/2 needs std n^-3/2 (`spectral.md` item 2,
[intro:56-61]). Choosing −3/2 violates no standard desideratum: the stream stays Θ(1) through the skip, the branch's
init contribution vanishes like n^-1/2, the analogue of μP's readout f_0 → 0 (`tp4.md` item 6, Cor 3.10). It does
break a "unit scaling" or "branch Θ(1) at init" gauge requirement, which then has to be bought with mu_up = −3/2.
Below −3/2 (e.g. zero init) remains stable but W_up's step-1 effect on out vanishes (works from step 2 through ΔW_down).

## C. y = (H − H) + m, z = RMSNorm(y)

(i) H − H is exactly 0 (also in IEEE arithmetic for finite H), so y = m: coordinates n^-1/2 (mean of n i.i.d. Θ(1),
CLT, attained: variance Var(Q)/n > 0). rms(y) = Θ(n^-1/2), z = m/rms(m) has Θ(1) coordinates and does not depend on
W or x at all.

(ii) The "no cancellation" reading gives y = Θ(1), rms divisor Θ(1). The divisor is **not attained** at that scale; it
is n^-1/2, smaller by n^{1/2}. Consequences:
- z's forward scale is still Θ(1) (scale invariance), so the init of layers consuming z is right.
- The norm's Jacobian 1/rms(y) is under-read by n^{1/2}. For the producers of Q (whose updates are coherent along the
  averaged axis, so Δm ≈ ΔQ by LLN): Adam lr exponent over-derived by +1/2 (actual Δz is n^{1/2} beyond maximal;
  z saturates, init is forgotten after one step); SGD lr over-derived by +1 (Jacobian enters twice); gradient-scale
  quantities (Adam ε) under-derived by 1/2 relative to the true gradient.
- W (and anything feeding x only through H) is credited with a maximal update moving z, whereas its gradient is
  exactly zero: a false feature-learning claim (numerically harmless, certificate wrong).
- With a fixed Θ(1) norm ε (not in this question) it gets worse: rms(y) → 0 below ε, z becomes n^-1/2 and every
  downstream layer is mis-scaled by n^{1/2} (inputs vanish).

(iii) A sound analysis should read H + (−1)·H, the same value with coefficients summing exactly to 0, as **exactly
zero**: an algebraic identity, no premise. For operands that are correlated but not syntactically identical, the
Θ(scale) reading is sound only as an upper bound (fine for O(1) stability claims); anything needing a lower bound (a
norm divisor being attained, a maximality claim) must prove non-cancellation (e.g. independence ⇒ variances add),
**state it as a premise**, or **refuse**. Never assume it silently.
