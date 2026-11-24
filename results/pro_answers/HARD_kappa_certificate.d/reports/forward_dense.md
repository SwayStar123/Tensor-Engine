# forward_dense: `out.weight` and the final `norm.weight` on dense Llama (target 1, forward-only roles)

Piece `forward_dense` of HARD_kappa_certificate. Checkout `36fae2e`. Checks (torch CPU, one thread; they check the
derivation and never supply a certificate constant): `results/pro_answers/HARD_kappa_certificate.d/forward_dense/`
(`chain.py`, `limit.py`, `width_scan.py`, `real_vs_chain.py`, `stiefel_check.py`, `limit_check.py`,
`block_moments.py`, `hessian_scale.py`, `derivative_scales.py`, `summarize.py`; logs in `runs/`).
Labels: **proved**, **proved (code reading)** (what the engine computes, read from the source, not executed),
**numerical**, **heuristic**. The engine facts of §0 are my own reading; `S/out/map.md` appeared afterwards and
agrees with them on every point used (its items 2, 3c, 3f, 4 are executed runs), with the differences listed at the
end of §0. Units: Λ = 1 for `out.weight` (the readout's lr constant times 256), η = 1 for
`norm.weight` (the gain's lr constant); they multiply a by Λ (η) and b by Λ² (η²) and cancel in every relative error.

## Results

| # | statement | label |
|---|---|---|
| F1 | Both roles' a and b are explicit one- and two-particle functionals of the final normed stream's 64 token columns; the population enters only through the final normalised Gram K~ (64 x 64) and n. Closed forms at Adam's eps -> 0: Props. O, N. | proved |
| F2 | Reduction: at init the 64-column stream Gram K is an exactly specified Markov chain over the 8 sublayers, the stream is U (nK)^1/2 with U Haar Stiefel independent of K, and E[a], E[b] at virtual width w are expectations of the functionals of F1 along that chain with exact factors c_n. The conjecture holds with K alone as the state. Corrections to its wording: the averaging population of attention is the KV group (m = 1), not the head (m = 4); the engine's replica is not forward-only (it transposes every trunk matrix), though its law is the forward-only one. | proved; engine identification by code reading; real network vs chain numerical |
| F3 | E[b] of `norm.weight` is within ±0.33% of η²(1 - (1 + E D)/K) = 0.999419 η² at every width, for every trunk (dense or hybrid), with no width analysis: B_g / B_h = 1 ± 0.65% is certified outright. | proved (Adam eps -> 0; eps term bounded) |
| F4 | On id-disjoint rows the limit Gram's held x step block is exactly 0, so a_∞ = b_∞ = 0 for `out.weight`, a_∞ = b0_∞ = 0 for `norm.weight`. At B = 1 the limits live on the id-coincidence event, of probability 0.020151: E[a]_∞ = P_c E[a_∞ given a coincidence]. (`tok.weight`: exactly 0 off that event at every width.) | proved |
| F5 | Off that event the means are a pure finite-width leak, n E -> alpha_1: 0.360 ± 0.028 (a_out), 49.5 ± 0.6 (K b_out), 0.512 ± 0.044 (a_norm), 59.9 ± 0.5 (K b0_norm), flat over w = 1..32. Against the limits: bias / centre = 72/w (a_out), 1085/w (b_out), 74/w (a_norm): at the rungs 32, 64, 128 the leak is 2.3, 1.1, 0.56 times the limit of a and 34, 17, 8.5 times the limit of b_out. | numerical |
| F6 | Per-replica sd / centre at 2V = 128: about 74 (a_out), 12 (b_out), 76 (a_norm). The three-width extrapolation to 4.33% needs about 5e7 (a_out) and 2e6 (b_out) replicas. | numerical / heuristic |
| F7 | Adam's kink is not an obstacle for these roles: psi acts on one particle's own O(1) gradient entry and is integrated in closed form; no fractional power of w. The eps -> 0 error is at most sqrt(2/π)(ε/s)(1 + ln(1 + s/ε)), about 2e-9 (class rows) and 2e-6 (rest row) relative. | proved |
| F8 | Composition theorem for the w^-3 remainder (telescoping, sup norms, four families of terms) and a localisation lemma (normalisers bounded below by 0.53 off an event of probability 2e-34 at w = 32). | proved |
| F9 | M_X by sol's norm-based bound is out of reach by orders. Evaluated at the limit point (not a supremum) one sublayer already gives M / centre of about 4e2 conditional on a coincidence, 2e4 unconditional, against 2270; the provable one-sided localisation inflates L_6 by 10²–10⁴ more. Dominating op: the residual addition's cross term X^T O / n (m = 256 but 4096 Gaussian coordinates), then the attention KV groups (m = 1). The true third-order coefficient is far below the allowance. | heuristic, with numerical inputs |
| F10 | Strongest replacement: limit-direct evaluation. For these two roles X_∞ is a deterministic kernel recursion on the coincidence patterns; it needs no width extrapolation, no M_X, and only Lipschitz (L_1) constants plus bounded-kernel concentration. Values: E[a_out]_∞ = 1.98e-5 Λ, E[b_out]_∞ = 3.54e-9 Λ², E[a_norm]_∞ = 2.75e-5 η (each ±10%, first order in coincidences). | design heuristic; values numerical |

## 0. Engine facts used (proved by code reading unless noted)

- Model: `experiments/models/llama.py:31-58` (GQA causal attention, kv heads = heads / 4 `:37`, QK RMS-norm over the 64
  channels `:50-52`, RoPE `:53`, `scaled_dot_product_attention` with scale 1/sqrt(64)), `:139-148` (SwiGLU, hidden
  11 n / 4), `:166-168` (pre-norm residual block, `nn.RMSNorm` with the dtype eps), `:187-194` (final norm, readout).
  Proxy: width 256, depth 4 (`experiments/demos/plan.py:38-40`), head dim 64 (`experiments/release/sweep.py:75`),
  vocabulary 50304 (`sweep.py:201`), probe positions 32 (`experiments/demos/predictions.py:44`).
- Init and rules (`experiments/demos/predictions.json`, `/variants/dense/rules`, `factors` empty): `tok.weight` std 1;
  hidden matrices std n^-1/2 with base 1/sqrt(base fan-in) (`tensor_engine/primitives/linear.py:638-643`,
  `primitives/base.py:1180-1183`), so every hidden matrix has entries N(0, 1/fan_in) at every width; `out.weight`
  std n^-1, lr n^-1, eps n^0; `norm.weight` init 1, lr n^0, eps n^-1; no residual multiplier.
- Virtual width: a growing dim has `round(base * virtual)` particles (`tensor_engine/tp/tape.py:327-328`): stream
  n = 256 w, heads 4 w, KV heads w, hidden 704 w; head dim 64 is fixed. A matrix with two growing sides is a
  `GrownMatrix`, never materialised, with scale weight_std sqrt(base_in) relative to entries 1/sqrt(fan-in)
  (`tp/program.py:210-244`, `:505-508`).
- Probe: step and held-out batches run as one forward (`tp/kappa.py:472-473`, `:497`); ids uniform over the vocabulary,
  targets Zipf (`kappa.py:139-157`, `assumptions.py:1964-1968`, `experiments/demos/architecture_part.py:39-41`). At
  B = 1: a step row S and a held-out row H of P = 32 positions, T = 64 token columns, N = 32 step rows.
- Readout limit: init logits must vanish (`kappa.py:500-502`); reduced class space `_classes` (`:325-349`), one row
  per distinct step target (D of them, set C) with seed (1/K - [c = c_i]) / N and a rest row drawn sqrt(K - D) times a
  row with seed 1/(K N); a and b as `_Classes.gain`, `.curvature`, `._shifted` (`:299-322`); the halves keep
  alternate particles of the readout's fan-in at weight 2 (`_masks` `:363-371`, `_halves` `:445-462`); b_perp
  (`_perp` `:258-271`, `_radial` `:234-255`) added to b at `:577-578`.
- Adam's first step on an explicit parameter: psi = g / (|g| + eps_c), eps_c the eps coefficient when eps and the
  gradient have the same width exponent, else 0 (`tp/updates.py:367-394`, `tp/limits.py:204-231`); base eps
  `DEFAULT_EPS = 1e-12` (`torch_optim.py:39`, `kappa.py:484`). Both roles: exponents equal, eps_c = 1e-12 times an
  O(1) coefficient.
- The backward differentiates the whole tape (`tp/tape.py:584-618`); every `GrownMatrix` product's VJP calls
  `w.act(g_cols, not transpose)` (`tp/program.py:1039-1046`), frozen groups discard the result
  (`program.py:1222-1227`). `_Line.forward` then replays the same trunk inputs (`kappa.py:398-409`).
- Reconciled with `S/out/map.md`: (i) the traced RMSNorm eps is the float32 one, 1.19e-7 (map 3f), not float64's;
  the checks here use 2.2e-16; immaterial (K_tt >= 0.53 on the event of Lemma G, K~_aa = 1 - 4e-8). (ii) Master
  reports the 2V value; the weights (1/3, -2, 8/3) enter through `_particle`'s bias term (map F2). (iii) The map's
  runs at virtual 2 show the backward's saturation is never read by these two roles' logits and every stencil product
  is a verbatim replay (map item 4, F8): the transposes cost time, not refusals, for them. (iv) B = 1 is PR #435's
  `KAPPA_BATCH`, not master's export (map F5). (v) The unmerged kernel recursion (`cl-kappa-exact-a2`, map item 6)
  refuses Adam on these two roles because the final norm's output is "non-Gaussian"; by Theorem R(b) its particle
  is exactly Gaussian given K in the limit (a Haar Stiefel row at finite n), so that refusal is not needed.

## 1. Exact estimands

Notation. x_t in R^n (t = 1..T) the final stream columns, K = X^T X / n, D = diag(K_tt + eps_norm), z_t = x_t / sqrt(D_tt)
(gain 1), K~ = D^-1/2 K D^-1/2, particle j: z_j = (z_1j, .., z_Tj) in R^T. Step targets c_i, labels C, D = |C|, law π.
For l in R^S: phi(z; l, a) = psi(l . z_S) z_a. Class seeds s_c = (1/K - [c_i = c])_i / N, rest seed proportional to 1_S.

**Proposition E1 (`out.weight` alone; proved).** The reduced readout's gradient at particle j is G_cj = s_c . z_Sj
(rest classes: 1_S . z_Sj / (K N) each). With e^h_ac = (2/n) sum over particles j of parity h of psi(G_cj) z_aj:
x^h_ac = -e^h_ac + e^h_a,rest, and

    a = mean_{a in H} sum_{c in C} (π_c - 1/K) (x^0_ac + x^1_ac) / 2,
    b = (1/K) mean_{a in H} [ sum_c x^0_ac x^1_ac - (sum_c x^0_ac)(sum_c x^1_ac) / K ],      b_perp = 0.

The step is exactly linear in c (trunk frozen, readout linear), so the central differences are exact (Astra).
*Proof.* `_classes` seeds, Adam's entrywise step, `_shifted` with beta the rest row's own move (alpha = beta because
the reduced rest logit moves only by its own row), `gain`, `curvature`; `_radial` returns False since `out.weight` is
not upstream of the readout's input. ∎

**Proposition E2 (final `norm.weight` alone; proved).** The readout-limit fields ω_cj (c in C: N(0, σ²); rest:
N(0, (K - D) σ²); n σ = 16) are exactly Gaussian, independent across particles and of the trunk. With
m_cj = sum_{i: c_i = c} z_ij, s_j = sum_i z_ij, the gain's gradient is g_j = sum_c ω_cj t_cj, N t_cj = s_j / K - m_cj
(rest: N t_rest,j = s_j / K), its move -η psi(g_j), and

    x^h_ac = fdot^h_ac - fdot^h_a,rest / (K - D),   fdot^h_ac = -η (2/n) sum_{j of parity h} n ω_cj psi(g_j) z_aj,
    a, b0 as in E1 from x,       b = b0 + ((K - 1 - D) / K) mean_{a in H} mean_j psi(g_j)² z_aj².

*Proof.* As E1; z is affine in c so `_radial` is True and `squared`'s second difference is exactly
2 η² mean_j psi(g_j)² z_aj²; `_perp` = (K - 1 - D) / (2K) at the proxy's own shape (v n = (1/16)² 256 = 1). ∎

**Which parts are single-particle (proved).** By F2 the particles are exchangeable, so E[a] = E Φ_a(z_1) (one
particle, plus its own ω for E2) and E[b] (b0) = E Φ_b(z_1, z_2) for two distinct particles (a half-0 and a half-1
index are always distinct); the readout Wishart self-term is absent. The population enters only through D (the final
norm's mean squares) and the Gram: given K~, (z_1, z_2) are two rows of sqrt(n) U K~^1/2, U Haar.

**Lemma S (Stiefel rows; proved, checked in `stiefel_check.log`).** Let U be Haar on the Stiefel manifold
V_r(R^n), M in R^(r x T), K~ = M^T M, z_j = sqrt(n) M^T u_j (u_j the j-th row), ζ ~ N(0, K~), and F positively
homogeneous of degree 1 with E|F(ζ)| finite. Then

    E F(z_1) = c_n E F(ζ),                 c_n = sqrt(n/2) Γ(n/2) / Γ((n+1)/2) = 1 + 1/(4n) + 1/(32 n²) + ..,
    E[F(z_2) | z_1] = c_(n-1) sqrt(n/(n-1)) E F(ζ'),      ζ' ~ N(0, K~ - z_1 z_1^T / n).

*Proof.* Rows 1, 2 of the first r columns of a Haar orthogonal matrix have the law of the first r coordinates of an
orthonormal pair v_1 = g / |g|, v_2 uniform on the unit sphere of v_1's complement. |g| is independent of g / |g|, so
E|g| E F(sqrt(n) M^T v_1[1:r]) = sqrt(n) E F(M^T g[1:r]) and sqrt(n) / E|g| = c_n. Given v_1, a Gaussian vector of
the complement has first-r covariance I_r - v_1[1:r] v_1[1:r]^T and norm χ_(n-1) independent of its direction; n K~
- z_1 z_1^T is the Gram of the remaining rows. ∎
MC at n = 12, r = 5: one row 1.15869 ± 0.00186 against c_n × Gaussian = 1.15999 (Gaussian value 1.13610); two rows
0.81418 ± 0.00536 against the formula 0.82169 ± 0.00173 (product of means: 1.153).

**Proposition O (`out.weight`, eps -> 0; proved).** With ρ_a(l; K~) = (K~ l)_a / sqrt(l^T K~_SS l) and
E sign(u . ζ)(v . ζ) = sqrt(2/π) v^T K~ u / sqrt(u^T K~ u):

    E[x_ac | K~] = c_n sqrt(2/π) [ -ρ_a(s_c; K~) + ρ_a(1_S; K~) ] =: c_n X_ac(K~),
    E[a | K~] = c_n mean_a sum_c (π_c - 1/K) X_ac(K~)                      (exactly linear in the block K~_HS),
    E[x^0_ac x^1_ac' | K~] = c_(n-1) sqrt(n/(n-1)) E[ χ_c(z_1) X_ac'(K~ - z_1 z_1^T / n) ],
    χ_c(z) = -sign(s_c . z_S) z_a + sign(1_S . z_S) z_a,

so E[b | K~] = Ψ_b,n(K~) is an explicit one-row Stiefel expectation, equal to the product form
(1/K) mean_a [sum_c X_ac² - (sum_c X_ac)² / K] up to a relative O(1/n) with explicit, n-analytic coefficients.

**Proposition N (`norm.weight`, eps -> 0; proved).** E_ω[ω_c sign(sum ω t)] = σ sqrt(2/π) τ_c² t_c / |t|_τ gives

    E[x_ac | particle] = 16 η sqrt(2/π) z_a m_c / den,     den² = sum_{c in C} m_c² - s² / K,
    E[a | K~] = 16 η sqrt(2/π) c_n mean_a sum_c (π_c - 1/K) E_ζ[ ζ_a m_c(ζ) / den(ζ) ],
    b = η² [ (K - 1 - D) / K ] mean_a K~_aa + b0,       |b0| <= η² (512 / π) (1 + D/K) / ((1 - D/K) K) <= 3.25e-3 η².

*Proof of the bound.* sum_c m_c² / den² <= 1 / (1 - D/K) because s² <= D sum m_c²; Cauchy–Schwarz over particles
gives |e^h_a.|² <= q_h / (1 - D/K), q_h the half's mean of z_aj², q_0 + q_1 = 2 K~_aa <= 2, so sum_c e^0 e^1 <=
sqrt(q_0 q_1) / (1 - D/K) <= 1 / (1 - D/K); the second term is at most D/K times it. ∎

**Corollary F3 (proved).** E[b] of `norm.weight` lies in η² [E(K - 1 - D)/K - 3.25e-3, E(K - 1 - D)/K + 3.25e-3]
(K~_aa = K_aa / (K_aa + eps_norm) = 1 to 3e-7 on the event of Lemma G), with E D = sum_c (1 - (1 - π_c)^32) =
28.2139 under the Zipf law (H_K = 11.40307): centre 0.999419 η², relative half-width 0.33%, at every w and in the
limit. The proof never uses the trunk: it holds for the GDN / KDA hybrids as well, so for `norm.weight`
B_g / B_h = 1 ± 0.65% and kappa_g / kappa_h reduces to A_h / A_g. The engine's 12 replicas of this b carry no
information beyond D. (Numerically b0 K = 0.045 given a coincidence and 60 / n otherwise: the true error is below 1e-6.)
With eps_c = ε > 0 the lower endpoint drops by at most 2 E[mean_j min(1, ε / |g_j|) z_aj²], of order 1e-9 by the
bound of F7 below. Consistent with the map's executed GDN run at vocabulary 512 (b = 0.94822 against
(K - 1 - D) / K = 0.947 at D = 26).

**Adam's kink (F7; proved).** In Props. O and N psi multiplies a single particle's own gradient entry (G_cj or g_j),
an O(1) Gaussian coordinate with a density, not a particle average: P411's counterexample (psi of Z / sqrt(w)) does
not arise, `_averaged` (`kappa.py:710-727`) is the engine's screen for the other case, and the integral is the
closed form above, real-analytic in K~ where l^T K~_SS l > 0. For eps_c = ε > 0 and g ~ N(0, s²):
|E[(psi_ε - sign)(g) z_a]| <= E[ε |z_a| / (|g| + ε)] <= ε |β| + E|z_⊥| sqrt(2/π) (ε/s)(1 + ln(1 + s/ε)), z_a = β g + z_⊥;
with s about 1e-2 (class rows) and 9e-6 (rest row, 1_S / (K N)) and ε = 1e-12: 2e-9 and 2e-6 relative. Under the
Stiefel law the density of g is bounded by the Gaussian's maximum 1 / (s sqrt(2π)) (Gautschi), which gives the same
bound up to a constant.

## 2. The exact reduction (Theorem R)

**Theorem R (proved).** Fix w and the ids. Let the network be `Llama(256 w, 4, vocab, .)` with tok entries i.i.d.
N(0, 1), every linear weight i.i.d. N(0, 1/fan_in), gains 1, in exact arithmetic; X_k (n x T) the stream after
sublayer k = 0..8 (attention, MLP alternating), K_k = X_k^T X_k / n, r_k = rank K_k, K^ = D^-1/2 K D^-1/2.
(a) (K_0, .., K_8) is a Markov chain:
 - *Embedding.* K_0 = J^T W J / n, W ~ Wishart_d(n, I_d), d the number of distinct ids, J the d x T indicator.
 - *Residual addition* (every sublayer). Given K (rank r, K = K^(1/2)T K^(1/2) with K^(1/2) in R^(r x T)) and the branch
   covariance Σ (below): K⁺ = K + n^-1/2 (K^(1/2)T Γ Σ^(1/2) + its transpose) + n^-1 Σ^(1/2)T (Γ^T Γ + W) Σ^(1/2),
   Γ in R^(r x T) i.i.d. N(0, 1), W ~ Wishart_T(n - r, I_T), independent of each other, of Σ and of the past.
 - *Attention branch.* Given K^: w i.i.d. KV-group particles; group g draws k_g, v_g and four queries q_h, each a
   64 x T matrix with i.i.d. rows N(0, K^); A_h = causal softmax per row of R(q^_h)^T R(k^_g) / 8, q^, k^ the
   per-(head, token) RMS normalisation over the 64 channels and R the RoPE rotation; y_hc = A_h v_gc in R^T.
   Σ = (1/w) sum_g M_g, M_g = (1/256) sum_{h in g} sum_{c <= 64} y_hc y_hc^T. Given the weights A, the 64 w
   channel terms (1/4) sum_{h in g} A_h v_gc v_gc^T A_h^T are independent with mean (1/4) sum_{h in g} A_h K^ A_h^T.
 - *MLP branch.* Given K^: 704 w i.i.d. particles (u1_i, u3_i) ~ N(0, K^) x N(0, K^), h_i = silu(u1_i) ⊙ u3_i in R^T,
   Σ = (1/(704 w)) sum_i h_i h_i^T, with E[Σ | K^] = K^ ∘ κ(K^), κ(c) = sum_k a_k² c^k (unit diagonal; Mehler,
   a_k = E[silu(u) He_k(u)] / sqrt(k!): a_0² = 0.042692, a_1² = 0.25, a_2² = 0.061546, a_3 = 0, sum = E silu² = 0.355776).
(b) X_8 = U R with R^T R = n K_8 and U Haar on V_r(R^n) independent of (K_0, .., K_8): the particle matrix is left
orthogonally invariant.
(c) E[a] = c_n E[A(K~_8)] exactly, A the Gaussian functional of Prop. O or N, and E[b] = E[Ψ_b,n(K~_8)]
(+ the deterministic b_perp of F3).

*Proof.* (i) If W (p x q, i.i.d. N(0, 1/q)) is independent of Y (q x T) then W Y given Y has i.i.d. rows
N(0, Y^T Y / q), and its law given the whole past depends on the past only through that Gram. (ii) Each trunk matrix
is used once, on the joint T columns, so (i) applies to wq, wk, wv, w1, w3 (input the normed stream, Gram K^) and
to wo, w2 (input the branch particles, Gram Σ). (iii) Residual: O = G Σ^(1/2) with G (n x T) i.i.d. N(0, 1)
independent of X = U R; X^T O = R^T (U^T G) Σ^(1/2) and G^T G = (U^T G)^T (U^T G) + G^T (I - U U^T) G, a Gaussian
r x T block and an independent Wishart with n - r degrees of freedom. (iv) Invariance: for Q in O(n) replace tok by
Q tok, each stream-input matrix W by W Q^T and each stream-output matrix by Q W: the law of the weights is
unchanged, the RMS norm with uniform gain is equivariant, SiLU and the head structure act on hidden coordinates,
which are not rotated, so X_k -> Q X_k for all k while every K_k is fixed. Hence X_8 given the chain is uniform on
its orbit. (v) (c) is (b) with Lemma S. ∎

**Multiplicities (proved).** Embedding Wishart and every residual addition: n = 256 w Gaussian particles (m = 256;
the cross term is the mean of n i.i.d. r x T Gaussian matrices, the Wishart has n - r terms). SwiGLU: m = 704.
Attention: the i.i.d. particle is the **KV group**, m = 1 (the four heads of a group share k and v and are
dependent; heads are not an i.i.d. population of 4 w); inside it, conditionally on the attention weights, 64 w
channel terms (m = 64). The QK-norm is inside the group particle: a per-head χ²_64 normaliser, not a population
statistic, so it needs no localisation, only moments (E|q|^-j finite for j < 64). The final norm and the readout
halves are the Stiefel factor of Lemma S. Sizes at the rungs 32 / 64 / 128: n = 8192 / 16384 / 32768, KV groups
32 / 64 / 128.

**Verdict on the conjecture.** True, with these precisions: (1) the state is the stream Gram alone (no cross-Gram or
per-head block is a state; the cross-Gram X^T O is integrated exactly); (2) the population multiplicity of attention
is 1 (KV groups), not 4; (3) the engine's replica is **not** forward-only in execution: the backward transposes every trunk matrix
(§0), which conditions each `GaussianMatrix`; the transposed products are discarded, their saturation is not read by
these roles' logits and the replays reproduce the recorded outputs (map item 4, executed at virtual 2), so in exact
arithmetic (and up to `PINV_RTOL = 1e-9`, `tp/gaussian.py:46`) the estimand's law is that of Theorem R. A
forward-only replica for groups whose gradient needs no trunk backward is law-equivalent and cheaper.

**Check (numerical, `runs/real_vs_chain_w1.log`).** The real module with materialised weights at width 256 against
`chain.forward` at w = 1, 400 inits each: seven statistics of K~ (within-row mean off-diagonal 0.17757 vs 0.17805,
mean cross² 5.360e-3 vs 5.351e-3, E[a | K~], product-form b, λ_min 0.1850 vs 0.1859, two entries) agree with
|z| <= 1.17.

## 3. The limit, and why the centre is small (Theorems L, Z)

**Theorem L (limit chain; proved).** As w -> ∞ with the ids fixed, K_k -> K_k^∞ in probability:
K_0^∞ = [id_a = id_b]; attention: K <- K + E[(1/4) sum_{h in g} A_h K^ A_h^T] (one group particle; the values are
integrated exactly since v is independent of (q, k)); MLP: K <- K + K^ ∘ κ(K^). Both estimands are bounded
(|a_out| <= 2Λ, |x_ac| <= 2 for `out.weight`; Prop. N's bound for `norm.weight`), so E[a], E[b] converge to the
functionals of Props. O, N at K~^∞ with c_n = 1 and the product form of b.
*Proof.* Induction with the weak law at each block (bounded group matrices given A; finite variance of h h^T; the
cross term and Wishart of the residual are O(n^-1/2)), continuity of the Gaussian law in its covariance, and bounded
convergence. ∎ Check (`runs/limit_check.log`): on the pattern "held position 15 = step position 0" the mean K~ over
300 (w = 4) and 80 (w = 16) inits is within 0.0085 and 0.0062 of K~^∞ on all 1024 entries of the held x step block
(largest limit entry 0.342; noise 0.002 per entry). Limit values on distinct ids (`runs/block_moments.log`): mean
diagonal 1.557, 2.168, 2.830, 3.537 after layers 0..3 (position 0: 6.42), λ_min(K~^∞) = 0.511, within-row mean
correlation 0.178.

**Theorem Z (proved).** If the step row and the held-out row share no token id, then (K_k^∞)_HS = 0 for every k,
hence X_ac = 0 and a_∞ = b_∞ = 0 for `out.weight`, a_∞ = b0_∞ = 0 for `norm.weight`.
*Proof.* (K_0^∞)_HS = 0. Attention acts within a row, so (A K^ A^T)_HS = A^(H) K^_HS A^(S)T = 0; the SwiGLU kernel is
K^_HS ∘ κ = 0 (E[silu(u1) u3] = 0: no common mean). Prop. O is linear in K~_HS; in Prop. N the held coordinate is
independent of the step row and centred. ∎
(The hybrids differ: `S/out/forward_hybrid.md` R6 finds a nonzero cross-row kernel 0.041 for the delta mixers.)

**Corollary (rare-coincidence law; proved).** At B = 1, P = 32, uniform ids over 50304:
P_c = P(the rows share an id) = 1 - E[(1 - d/V)^32] = 0.020151 (d the step row's distinct ids), and
X_∞ = P_c E[Ψ_∞ | coincidence] for X in {a_out, b_out, a_norm, b0_norm}. In kappa = E[b] / E[a] of `out.weight`
P_c cancels: kappa_∞ = E[b_∞ | coincidence] / E[a_∞ | coincidence]. For `tok.weight` (not this piece; its update is
nonzero only on the step's ids, map 3f) the held-out forward does not read a moved embedding row off the event, so a = b = 0 there exactly at every width: with 12
replicas the event is absent with probability 0.98^12 = 78%. P410's "rare-spike law" is the actual law of this probe.

**Centres (numerical, `limit.py`, `runs/limit_patterns.log`).** 189 single cross-coincidence patterns (held position
p = step position q, uniform), 64 target draws each, attention kernel by 800 heads with the values integrated, SwiGLU
kernel by the Mehler series: given a coincidence a_out = 9.80e-4 ± 1.0e-4, b_out = 1.758e-7 ± 0.13e-7
(K b = 8.85e-3), a_norm = 1.367e-3 ± 1.4e-4, b0_norm = 9.01e-7 ± 0.19e-7. Hence
E[a_out]_∞ = 1.98e-5 Λ, E[b_out]_∞ = 3.54e-9 Λ² (K E[b] = 1.78e-4), E[a_norm]_∞ = 2.75e-5 η, E[b_norm]_∞ = 0.999419 η²;
kappa_out,∞ = 1.79e-4 Λ, kappa_norm,∞ = 3.63e4 η. Not certified: pattern sampling ±10%, patterns with a second
coincidence (relative weight about 4%) left out.

**The leak off the event (F5; numerical, `width_scan.py`, `runs/width_scan_summary.log`).** Id-disjoint rows,
antithetic pairs (the held row's embeddings negated on the same draws), particle estimators of E1 / E2 (a_out also by
Prop. O):

| w (n) | replicas | n E[a_out] | n K E[b_out] | n E[a_norm] | n K E[b0_norm] | n E[K~_HS²] |
|---|---|---|---|---|---|---|
| 1 (256) | 4000 | 0.362 ± 0.033 | 48.95 ± 0.95 | 0.534 ± 0.054 | 60.11 ± 0.81 | 1.3885 ± 0.0050 |
| 2 (512) | 3000 | 0.346 ± 0.056 | 49.28 ± 1.03 | 0.491 ± 0.089 | 59.17 ± 0.85 | 1.3832 ± 0.0053 |
| 4 (1024) | 1500 | 0.41 ± 0.11 | 51.7 ± 1.6 | 0.43 ± 0.17 | 61.8 ± 1.3 | 1.3954 ± 0.0081 |
| 8 (2048) | 700 | 0.46 ± 0.23 | 50.7 ± 2.4 | 0.63 ± 0.38 | 60.3 ± 2.0 | 1.388 ± 0.012 |
| 16 (4096) | 300 | -0.49 ± 0.50 | 47.0 ± 2.9 | -1.17 ± 0.79 | 58.0 ± 2.5 | 1.367 ± 0.015 |
| 32 (8192) | 120 | -0.28 ± 0.91 | 48.8 ± 5.9 | -1.4 ± 1.4 | 55.7 ± 3.8 | 1.369 ± 0.024 |

Weighted: alpha_1 = 0.360 ± 0.028, 49.5 ± 0.6, 0.512 ± 0.044, 59.9 ± 0.5. No 1/n² term is visible:
|alpha_2 / alpha_1| <~ 16 for b_out, i.e. |c_2 / c_1| <~ 0.06 in units of w. In w units c_1 = alpha_1 / 256:
1.41e-3 (a_out), 0.193 / K (b_out), 2.00e-3 (a_norm). Mechanism (proved identity, heuristic size): the MLP branch has
E[Σ_ab | K^] = a_0² K^_ab + a_1² K^_ab² + .., whose even part (a_1² = 1/4) turns the zero-mean O(n^-1/2) noise of
K^_HS into an O(1/n) mean; b reads the variance of the branch Grams' held x step blocks, which two particles share.

| mean | centre X_∞ | c_1 (per w) | c_1 / centre | bias / centre at w = 32, 64, 128 | per-replica sd at w = 128 / centre |
|---|---|---|---|---|---|
| a_out | 1.98e-5 | 1.41e-3 | 72 | 2.2, 1.1, 0.56 | 74 |
| b_out (times K) | 1.78e-4 | 0.193 | 1085 | 34, 17, 8.5 | 12 |
| a_norm | 2.75e-5 | 2.00e-3 | 74 | 2.3, 1.2, 0.58 | 76 |
| b_norm | 0.999419 | 4.7e-6 | 5e-6 | negligible | (D only) |

(sd: 0.265 / sqrt(n) for a_out, 0.38 / sqrt(n) for a_norm, 71 / n for K b_out, measured at w = 8, 16, 32.) The engine's 2V point is therefore off
by a factor (1 + 8.5) / (1 + 0.56) = 6.1 on kappa_out and 1 / 1.58 = 0.63 on kappa_norm; the three-point rule
amplifies sampling error by 5 + 0.0625 c_1 / centre = 9.5 (a) and 73 (b_out), and needs about 5e7 (a_out) and 2e6
(b_out) replicas for 4.33% (F6; heuristic arithmetic on numerical inputs).

## 4. M_X by the conditional Taylor route

### 4.1 Composition (Theorem C; proved)

Blocks k = 1..B. Block k maps a state s to Φ_k(s, ξ-bar), ξ-bar the mean of n_k = m_k w conditionally independent
centred vectors with conditional moments m_j^(k)(s) of their norms (identically distributed, or averages over the
terms). P_k^w f(s) = E f(Φ_k(s, ξ-bar)), P_k f(s) = f(Φ_k(s, 0)), V_k = P_(k+1) .. P_B Ψ the limit continuation,
P_(j,k) = P_(j+1) .. P_(k-1). Sol's lemma gives P_k^w f = P_k f + A_k f / n_k + B_k f / n_k² + R_k f with
A_k f = D_ξ² (f∘Φ_k)(s, 0) : Σ_k(s) / 2, B_k f = D³ : E ξ^⊗3 / 6 + D⁴ : Wick_4(Σ_k) / 24, and with L_j the suprema of
|D_ξ^j (f∘Φ_k)|:

    ρ1_k[f] = sup_s L_2 m_2 / 2,     ρ2_k[f] = sup_s [ L_3 m_3 / 6 + L_4 (3 m_2² + m_4 / n_k) / 24 ],
    ρ3_k[f] = sup_s [ L_4 (m_4 + 3 m_2²) / 24 + L_5 (m_5 + 10 m_3 m_2) / 120 + L_6 (m_6 + 15 m_4 m_2 + 10 m_3² + 15 m_2³) / 720 ],

bounding |P_k^w f - P_k f| n_k, |P_k^w f - P_k f - A_k f / n_k| n_k², |R_k f| n_k³. Then F(w) = P_1^w .. P_B^w Ψ (s_0)
= F_∞ + c_1 / w + c_2 / w² + r(w),

    c_1 = sum_k P_(<k) A_k V_k / m_k,     c_2 = sum_k P_(<k) B_k V_k / m_k² + sum_{j<k} P_(<j) A_j P_(j,k) A_k V_k / (m_j m_k),
    w³ |r(w)| <= M = sum_k ρ3_k[V_k] / m_k³ + sum_{j<k} ρ2_j[P_(j,k) A_k V_k] / (m_j² m_k)
                   + sum_{j<k} ρ1_j[P_(j,k) B_k V_k] / (m_j m_k²) + sum_{i<j<k} ρ1_i[P_(i,j) A_j P_(j,k) A_k V_k] / (m_i m_j m_k).

*Proof.* Telescope: prod P_k^w - prod P_k = sum_k P_(<k)^w (P_k^w - P_k) V_k, the prefix a Markov contraction in sup
norm. Insert the third-order expansion of P_k^w - P_k on V_k; telescope the prefix again on A_k V_k (second-order
expansion of the earlier block, then once more with the first-order bound) and on B_k V_k (first-order bound).
Collect powers of w. ∎
The cross terms of first- and second-order corrections of different blocks are the second to fourth sums; they need
V up to six derivatives and Σ_k(·), E ξ^⊗3(·) up to four, in the state. Blocks for the dense chain (29): the
embedding Wishart; per sublayer the Gaussian cross mean (n terms; K⁺ is a quadratic function of it), the Wishart
(n - r terms: 1/(n - r) re-expanded in 1/n, an explicit analytic factor) and the branch population (KV groups, then
channels given the weights; or SwiGLU particles). The final functional is exact (Props. O, N, Lemma S), analytic in
1/n with m = 256. The outer expectation over ids and targets is an average of such F.

**Existence (proved in outline, constants not evaluated).** On the localised domain of 4.2 every map is smooth with
finite constants: the normalisers by 4.2; SiLU and the SwiGLU kernel by Price's theorem (bounded derivatives,
Gaussian moments); the group particle through softmax (bounded derivatives) and the QK-norm (j-th derivative of
q / |q| of order |q|^-j, integrable against χ_64 for j < 64, so 12 Gaussian-integration-by-parts steps for six Gram
derivatives are available); dependence of each block's law on its input Gram by differentiating the Gaussian density
(needs λ_min(K^) > 0: distinct columns, 4.2(b)). So r(w) = O(w^-3) with a finite M for these two roles. What is
missing is every number.

### 4.2 Localisation (Lemma G; proved)

(a) *Diagonals.* K⁺_tt >= (1 - cos²θ_t) K_tt, θ_t the angle between x_t and o_t; o_t is isotropic and independent of
x_t whatever Σ, so P(cos²θ_t >= δ) <= 2 e^(-n δ / 2) (spherical cap). K_0,tt = χ²_n / n >= 1 - δ_0 off probability
e^(-n δ_0² / 4). On G = {all 64 columns, all 8 additions}: K_k,tt >= (1 - δ_0)(1 - δ)^k, and
P(G^c) <= 64 e^(-n δ_0² / 4) + 1024 e^(-n δ / 2). With δ_0 = 0.2, δ = 0.05, n = 8192: every stream normaliser reads
K_tt >= κ_0 = 0.531 and P(G^c) <= 1.8e-34 (smaller at 64, 128). Replace x^-1/2 below κ_0 by a smooth bounded
extension: the modified chain equals the true one on G, both observables are bounded (Theorem L), so
|F - F_mod| <= 2 sup|Ψ| P(G^c), which changes w³ r(w) by at most 2 sup|Ψ| sup_w w³ P(G^c) < 1e-28, and the
dtype eps is irrelevant. On G: |d^j x^-1/2| <= (2j - 1)!! 2^-j κ_0^-(j + 1/2), = 9.9e3 at j = 6, against 162 at
x = 1 and 0.2 at the limit's x = 2.8.
(b) *Eigenvalues.* (X + O)^T (X + O) >= X^T (I - P_O) X, P_O the projection on span O = span G, so
λ_min(K⁺) >= (1 - δ_op) λ_min(K), δ_op <= ((sqrt r + sqrt T + t) / (sqrt n - sqrt T - t))² off probability
2 e^(-t² / 2) (Davidson–Szarek on U^T G and G). With t = 10, n = 8192: δ_op <= 0.129, λ_min(K_0) >= 0.642 for
distinct ids, so λ_min(K_8) >= 0.21 off 18 e^-50. For K~ this must be divided by an upper bound on the diagonal
(about 20 from crude tail bounds), giving λ_min(K~_8) >= 0.01 against the limit's 0.511.
(c) *What this costs.* The provable localisation is one-sided and loses (K_lim / κ_0)^(j + 1/2) per normaliser and
(0.51 / 0.01)^j on the final functional. A two-sided localisation (K within a few percent of K^∞) needs the Lipschitz
constants of the limit chain, i.e. the same constants as the certificate: not done.

### 4.3 Blocks: vectors, multiplicities, moments

Frobenius norms on T x T matrices in the units of K; moments at the limit point on distinct ids.

| block | vector averaged | m | m_2 | m_4, m_6 | third-order bracket per unit L_4, L_5, L_6 (w units) | label |
|---|---|---|---|---|---|---|
| embedding | g g^T - I, g ~ N(0, I_64) | 256 | 64² + 64 = 4160 | Gaussian chaos, closed form | about 0.06 (m_2 / m)³ = 240 on L_6 | proved |
| residual cross term, sublayer k | K^(1/2)T Γ_i Σ^(1/2) + transpose | 256 | 2 (tr K tr Σ + tr KΣ): m_2 / m = 6.5, 12.7, 21.3, 31.8 (attention 0..3), 13.7, 20.6, 28.2, 36.2 (MLP 0..3) | Gaussian: m_2j <= (2j - 1)!! m_2^j | about 0.7, 33, 1.8e3 at attention 3; 2.7e3 on L_6 at MLP 3 | proved (closed form), values numerical |
| residual Wishart | Σ^(1/2)T (g g^T - I) Σ^(1/2) | 256 (n - r terms) | (tr Σ)² + tr Σ²: m_2 / m about 2 | closed form | below 1 | proved |
| attention KV group, layer l | M_g - E M_g (bounded given A: entries of A K^ A^T in [-1, 1]) | 1 | 2.49, 4.10, 6.50, 9.15 | m_4 = 6.7, 19.6, 53, 111; m_6 = 19.6, 113, 556, 1839 | (1.06, 0.93, 0.92), (2.9, 3.4, 4.3), (7.5, 11.2, 18.2), (15.1, 27.0, 52.8) | numerical (`block_moments.log`) |
| SwiGLU particle | h h^T - E, h = silu(u1) u3 | 704 | 715 .. 860 | m_4 = 1.9e6 .. 4.6e6, m_6 = 1.5e10 .. 1.1e11 (heavy tail) | (4e-4, 9e-3, 0.20) .. (8e-4, 2.5e-2, 0.81) | numerical; rigorous: \|h\|² <= sum u1² u3², E\|h\|^12 <= 64⁶ 10395² |
| final functional | Stiefel rows | 256 | exact (Lemma S) | | analytic in 1/n | proved |

The branch perturbs K⁺ additively in all three blocks of a sublayer, so they share one continuation and one set of
L_j. In this norm the order is: residual cross term (m_2 / m up to 36 per w, third-order bracket about 2e3 L_6),
attention KV groups (m_2 / m up to 9.1, bracket 53 L_6), embedding, then Wishart and SwiGLU (below 1 L_6).

### 4.4 Numbers, and by how much the bound fails

*Derivative scale at the limit point* (numerical, one coincidence pattern, f = E[a_out | K~] = 2.30e-3 as a function
of the stream Gram after attention block 3; `runs/hessian_scale.log`, `runs/derivative_scales_3.log`):
|grad f|_F = 4.0e-3, |D²f| = 3.1e-4 (Hessian spectral norm), |D⁴f| >= 9.2e-5, |D⁶f| >= 2.2e-4 (power iterations:
lower bounds of the norms at that point; suprema over the domain are larger). After attention block 0:
|Df| = 1.6e-2, |D²f| >= 2.9e-3, |D⁴f| >= 1.4e-3; its sixth-order estimate (0.42) is not trusted (frozen head-block
noise near a nearly singular Gram).

*Sol's bound with these point values* (heuristic; L_5 taken as the geometric mean 1.4e-4 of the fourth and sixth):
one sublayer (attention 3): residual cross term 1.8e3 × 2.2e-4 + 33 × 1.4e-4 = 0.40, KV groups
53 × 2.2e-4 + 27 × 1.4e-4 + 15 × 9.2e-5 = 0.017. That is 1.7e2 f from one of 8 sublayers, before the cross-block
sums of Theorem C.

| mean | allowance 2270 × centre | point-value bound, one sublayer | rigorous inflation still to pay |
|---|---|---|---|
| a_out given a coincidence (centre 9.8e-4) | 2.2 | 0.4 (0.2 of the allowance; all sublayers and cross terms: at or above it) | × 10²–10⁴ on L_6 (4.2(c)) |
| a_out unconditional (centre 1.98e-5) | 0.045 | 0.4 (9 times the allowance) | same |
| b_out, a_norm | same structure; b_out's allowance is 2.1 c_1 against 31 c_1 for a_out | not evaluated | same |

Verdict (heuristic, numerical inputs): the norm-based bound exceeds the allowance by 1–2 orders at point values for
the engine's unconditional estimand and by 3–6 orders once suprema over the provable domain are paid; it is within
reach only conditionally on a coincidence and only with a two-sided localisation. **Dominating op: the residual
addition's cross term X^T O / n**, the stream Gram's own sampling noise (m = 256, but 4096 Gaussian coordinates of
size tr K tr Σ), about 25 times the attention KV-group term at the last attention sublayer; among true populations the KV groups (m = 1) are next.
The looseness is structural: sol's bound pays |D^j f|_op m_2^(j/2), while the true coefficients are traces
D^j f : (covariance)^(j/2) over 4096 coordinates (c_1 = sum_k D²V_k : Σ_k / (2 m_k) exactly).

*The true third-order coefficient* (heuristic): c_3 / c_1 is of the order (c_2 / c_1)² <~ 4e-3 per w², so
M_true / centre <~ 0.3 (a) and 4 (b_out) against 2270: the three-point residual itself is harmless; what cannot be
had is its proof, and (F6) the sampling.

### 4.5 Alternatives

- *Raising V.* Plain 2V value within 4.33%: w >= c_1 / (0.0433 centre) = 1.7e3 (a), 2.5e4 (b_out), i.e.
  n = 4e5 .. 6e6. Three-point rule with the norm-based M: V must grow by the cube root of the excess, 10 to 100
  times. Neither is feasible. (heuristic)
- *First-order certificate (bias <= c / w, L_2 only, no extrapolation).* Impossible for these means at any rung:
  the true bias at 2V is 56% (a) and 850% (b_out) of the limit, so no valid bound certifies 4.33%. It becomes
  meaningful only after stratifying on the coincidence event (leak / conditional centre = 1.5 / w for a_out,
  22 / w for b_out) and still fails for b_out at 2V (17%). (numerical)
- *Exact c_1 instead of a bound.* c_1 is a computable trace (Theorem C); subtracting it leaves c_2 / w², about
  0.06 c_1 / w² : 0.4% of the centre of b_out at w = 128. Needs ρ2-type constants; not done. (heuristic)
- *Limit-direct evaluation (recommended).* By Theorems L, Z and Prop. O / N, X_∞ = P_c E[Ψ(K~^∞(ids), targets) |
  coincidence]: sample id patterns conditionally on a coincidence (P_c exact; no rare event remains; Ψ bounded), run
  the deterministic recursion, with the SwiGLU kernel by its Mehler series (tail bounded by E silu² minus the
  partial sum) and the attention kernel by head blocks with the values integrated (summands in [-1, 1]: Hoeffding or
  empirical Bernstein per entry, any number of head blocks, independent of V). Errors propagate through the remaining
  recursion with Lipschitz (L_1) constants only; no M_X, no extrapolation, no trunk transposes and so no rank gate
  (any B). For `norm.weight`, B needs nothing (F3). Not carried to a certificate here: the L_1 constants are not
  evaluated. (design heuristic; `limit.py` is its numerical prototype)

## 5. What failed or is open

- No rigorous M_X, and no rigorous L_j for any block beyond finiteness; the closed-form moment rows of 4.3 are the
  only certificate-grade constants besides F3, Lemma S, Lemma G and F7.
- The leak coefficients alpha_1 are measured, not derived (they are the traces c_1 of Theorem C).
- Centres are first order in coincidences with ±10% pattern noise; second-coincidence patterns (about 4% relative)
  are not enumerated.
- Theorem R is for exact arithmetic; the engine's equality with it rests on code reading and on the map's runs at
  virtual 2 (verbatim replays), not on an executed run of `tp.kappa` at the rungs 32, 64, 128.
- The simulations condition on 64 distinct ids (probability 0.9606 of the pattern law); repeated prefixes reduce the
  rank r and are covered by the theorems but not by the checks.
- The sixth-derivative scale at early blocks is unreliable; the at-point values are lower bounds of norms at one
  point on one pattern.
