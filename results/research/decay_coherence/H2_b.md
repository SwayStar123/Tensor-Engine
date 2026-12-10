# H2_b: decay coherence of an orthogonalised (Muon) step

Status labels: PROVED / DERIVED UNDER APPROXIMATION (named) / CONJECTURE. No code was run; every number below is
hand arithmetic (checked against limits, not simulated). Repo reads at origin/master: `step_correlation.py`,
`decay_reading.py`, `calculus.py` (`Orthogonal`), `docs/papers/muon_scalable.md`, `spectral.md`.

## 0. Conventions

- Weight n x m, n <= m (else transpose; polar is transpose-covariant). c := n/m <= 1. Exact polar factor
  u = polar(M) = U V^T (all min(n,m) singular values 1), |u|_F^2 = n, so U^2 = n (the task's note). The engine's step
  is the K-step quintic Newton-Schulz (NS); section 7 lists what changes.
- M = G + E. G deterministic. E has i.i.d. N(0, sigma^2) entries, sigma^2 = v_eff / B, where v_eff is the per-sample
  entry variance times the momentum filter's noise gain (below). Normalised noise X = E / (sigma sqrt(m)) has entry
  variance 1/m. Spike strength theta_i := s_i / (sigma sqrt(m)).
- Momentum gain. Mean passes the filter with gain H(1) = sum h_k, noise variance is sum h_k^2 sigma_g^2 (sigma_g
  the per-step noise std). The ratio theta_eff^2 = gamma_beta theta_1^2 with gamma_beta = (sum h)^2 / (sum h^2).
  EMA(beta): gamma = (1+beta)/(1-beta) (39 at beta = 0.95). Nesterov in the engine's descriptor (g + beta buf,
  buf = sum beta^j g_{t-j}): taps (1+beta), beta^2, beta^3, ...; sum h = 1/(1-beta); sum h^2 = (1+beta)^2 +
  beta^4/(1-beta^2). gamma = 32.9 at beta = 0.95 (arithmetic: 400 / 12.157). PROVED (arithmetic). Below theta means
  theta_eff.
- Entry SNR rho_e := |G|_F^2 / (n m sigma^2) = sum_i theta_i^2 / n (since sigma^2 m theta_i^2 = s_i^2). This is
  the engine's `r = |G|_F^2 B / (n m v)` (with momentum gain).
- coherent share r_u = |Eu|^2 / E|u - Eu|^2. Write rbar := |Eu|_F^2 / n, so r_u = rbar / (1 - rbar).

## 1. Random-matrix input (quoted; provenance)

Source: Benaych-Georges & Nadakuditi, arXiv 1103.2221, read via the ar5iv HTML page through a summarising fetch
(the PDF streams were unreadable); equations below are as returned, not re-checked against the TeX. Checks I did
myself: square case reproduces the standard BBP overlap 1 - 1/theta^2, and section 2's independent derivation
reproduces threshold and slope.

- Setup: X_n is n x m, c = lim n/m, entries variance 1/m, finite-rank P_n with singular values theta_i;
  phi_mu(z) = int z/(z^2 - t^2) dmu(t); D_mu(z) = phi_mu(z) [c phi_mu(z) + (1-c)/z]; threshold
  thetabar = D_mu(b^+)^{-1/2}.
- Thm 2.8 (as renumbered by the fetch): sigma_i(X + P) -> D^{-1}(1/theta_i^2)^{1/2} if theta_i > thetabar, else
  the edge b.
- Thm 2.9: for theta_{i0} > thetabar, rho = D^{-1}(1/theta^2): |<u~, Span u_i>|^2 -> -2 phi_mu(rho) /
  (theta^2 D'(rho)); right vector with phi_{mu~}, mu~ = c mu + (1-c) delta_0.
- Gaussian, Example 3.1: thetabar = c^{1/4}; sigma_i -> sqrt((1+theta^2)(c+theta^2)/theta^2) above threshold, 1 +
  sqrt(c) below; rank one: |<u~,u>|^2 -> 1 - c(1+theta^2)/(theta^2 (theta^2 + c)), |<v~,v>|^2 -> 1 - (c +
  theta^2)/(theta^2 (theta^2 + 1)), both 0 below c^{1/4}. Thm 2.10: below threshold (and phi'(b+) = -infinity,
  true for the edge exponent 1/2) the top singular vectors have vanishing overlap.
- Threshold in physical units: s_c = sigma (n m)^{1/4}, symmetric in n, m.

Consequence for the task's phrase "below threshold the direction is lost": only the TOP singular vectors of M lose
the spike. The polar factor is a sum over all n singular triplets, and the bulk still carries a coherent (linear
response) part. That part is not small; it is what makes the entrywise engine map right at small SNR (section 4).

## 2. Mean of the polar factor (rank-k spike, Gaussian noise)

Hypotheses.
- H1: E has i.i.d. N(0, sigma^2) entries (hence bi-orthogonally invariant); n, m -> infinity, n/m -> c in (0, 1].
- H2: G = sum_{i<=k} s_i u_i v_i^T, k fixed, theta_i fixed positive limits, u_i, v_i fixed unit vectors (orthonormal
  families).
- H3: exact polar factor; M a.s. full rank n.
- H4 (the approximation): isotropic deterministic equivalents hold uniformly on the contour used below, and
  limit and the t-integral commute (the integrand is bounded for t >> 1/n; the window t ~ 1/n is not controlled).

Derivation.
1. (A)^{-1/2} = (2/pi) int_0^inf (A + t^2)^{-1} dt gives polar(M) = M (M^T M)^{-1/2} =
   (2/pi) int_0^inf M (M^T M + t^2)^{-1} dt.
2. M (M^T M + t^2)^{-1} is the upper-right block of the resolvent (H - z)^{-1} of the Hermitisation
   H = [[0, M],[M^T, 0]] at z = it.
3. H = H_E + V, V of rank 2k supported on span{(u_i,0),(0,v_i)}. Restricted resolvent of H_E to that span is
   asymptotically diag(g1, g2) (cross terms -> 0 by invariance), g1(z) = <u,(H_E - z)^{-1} u>. Woodbury:
   restricted resolvent of H = (diag(g1,g2)^{-1} + V_sub)^{-1}; per spike V_sub = s [[0,1],[1,0]]; the off-diagonal
   entry is  -s g1 g2 / (1 - s^2 g1 g2).
4. At z = it, g1 = i a(t), g2 = i b(t), a = t int dmu/(x^2+t^2) (spectral measure of the n-block), b likewise (m-block).
   Gaussian self-consistency (n-block self-energy g2, m-block self-energy c g1): a = 1/(t + b), b = 1/(t + c a).
   Eliminating: a = (1 - P)/t, b = (1 - cP)/t, P := a b solves c P^2 - (1 + c + t^2) P + 1 = 0:
   P(t) = [ (1 + c + t^2) - sqrt((1 + c + t^2)^2 - 4c) ] / (2c).
5. u^T E[polar(M)] v_i -> alpha(theta_i) with

   alpha(theta) = (2/pi) int_0^inf theta P(t) / (1 + theta^2 P(t)) dt.

   Cross terms between distinct spikes vanish, so E u = sum_i alpha(theta_i) u_i v_i^T. DERIVED UNDER APPROXIMATION
   (H4).
6. General bi-invariant noise (BGN's setting): the same formula with P(t) = -D_mu(it), D their transform of the
   noise's limiting singular-value law (matches step 4: phi(it) = -i a). CONJECTURE only for the exchange of limit
   and integral; the algebra is the same.

Checks (all by hand).
- c = 1: t = 2 sinh(phi) gives P = e^{-2 phi}; the integral closes:

  alpha(theta) = (2/pi) [ (1 - theta^{-2}) arctan(theta) + 1/theta ]     (c = 1, DERIVED UNDER APPROXIMATION).

  Small theta: alpha = (2/pi)(4 theta/3 - 8 theta^3/15 + ...), slope 8/(3 pi) = 0.849. Large theta: alpha = 1 -
  theta^{-2} + O(theta^{-3}): the top triplet alone gives sqrt(O_L O_R) = 1 - theta^{-2} (Thm 2.9 at c = 1), the bulk
  adds only O(theta^{-3}). theta -> infinity: alpha -> 1.
- Slope in general (PROVED asymptotically): alpha(theta) = mu_1(c) theta + O(theta^3), mu_1(c) := (1/n) E|X|_* the mean
  singular value of X (8/(3 pi) at c = 1). Proof sketch: E_Z L_Z (L_Z the polar's differential at Z) is
  O(n) x O(m)-equivariant on R^{n x m}, irreducible for n, m > 1, so by Schur it is a scalar l. Stein: E<Z, polar(Z)> =
  E div polar(Z) = tr(E L) = l n m, and <Z, polar(Z)> = |Z|_*. Hence l = mu_1 (variance 1/m units). Holds at any
  rank-k or full-rank G to first order: E u = mu_1 G / (sigma sqrt m) + O(theta^3). Caveat: at finite square size
  E 1/sigma_min diverges logarithmically, so exactness is asymptotic only.
- Counting: sum_i alpha_i^2 <= n trivially (|E u|_F <= |u|_F); and |E u|_op <= 1 (mean of contractions) gives alpha <= 1.

Coherent share (rank-k, fixed k):

  rbar = sum_i alpha(theta_i)^2 / n,   r_u = rbar / (1 - rbar) ~ rbar  (rbar << 1).     (DERIVED UNDER APPROXIMATION)

In words: each signal direction contributes at most 1 (saturation) to |E u|^2, whatever its SNR, while |u|^2 = n.
Entry-wise: rbar_Muon = (1/n) sum_i phi(theta_i^2), phi(x) = alpha(sqrt x)^2, phi(x) ~ mu_1^2 x for x << 1, phi -> 1 for
x >> 1. Adam/SGD on the same model: rbar_Adam ~ rho_e = (1/n) sum_i theta_i^2 (SGD: exactly (Eu)^2/Var;
Adam: u_ij ~ (g + xi)/sqrt(g^2 + sigma^2), r = rho/(1+rho)/(1 - rho/(1+rho)) = rho for entrywise Gaussian: DERIVED
UNDER APPROXIMATION, Gaussian-entry + RMS-preconditioner approximation). So

  rbar_Muon = rbar_Adam * mu_1^2   for all theta_i << 1,   rbar_Muon << rbar_Adam   once any theta_i >> 1.

Muon never has more coherent share than (mu_1^2 ~ 0.72) times Adam's at small SNR and caps at k/n per direction.

## 3. Window coherence K_a

Let the engine's zero-mean quantity be K_0 = `decay_correlation_factor(Orthogonal, betas, a, n, m)` (1 + 2 sum
a^d f(rho_d), f measured at the shape). Lag decomposition, with delta u = u - E u:

  E<u_t, u_{t+d}> = |E u|^2 + E<delta u_t, delta u_{t+d}>,   C(d) = rbar + (1 - rbar) f_s(rho_d),

f_s the fluctuation correlation map in the presence of the spike. DERIVED UNDER APPROXIMATION (H4 plus):
- H5: f_s(rho) = f(rho) (1 + O(k/n)). Reason: the spike alters O(k) triplets of n directly and, in the bulk, shifts
  the polar by L_E[G] whose Frobenius norm is O(theta) = O(1) out of n. I did not prove f_s - f = O(k/n) beyond
  this heuristic.
- H6: the noise E_t is stationary, lag-correlated only through the momentum filter (correlation rho_d as in
  `step_correlation`), G constant over the decay window (mean drift over N steps is slow).

Summing the geometric series:

  K_a = (1 - rbar) K_0 + rbar (1 + a)/(1 - a) + O((k/n) K_0).

Phase boundary (coherent in the engine's sense K_a (1-a) = Theta(1)): rbar (1+a) / (1-a) >~ K_0 (1 - rbar),
i.e. in the usual N = 1/(lr wd) language  **rbar * N >> K_0 / 2**. The O(k/n) K_0 error is below the retained term
whenever r bar N >> 1/(1 - beta), and is irrelevant when rbar N << 1 (then K_a = K_0 (1 + O(k/n))).

Learned-part radius: R^2 = K_a (lr U)^2 / (1 - a^2), so K_a's width dependence is the radius's.

## 4. Does the entrywise correlation map capture a low-rank mean?

What the engine's map models: A = G + E_t, B = G + E_{t+d} as jointly Gaussian with ENTRY correlation
rho_eff = (rho_G + rho_d) / (1 + rho_G), rho_G = rho_e (a lag-independent mean as isotropic entry correlation).
Equivalent model: G is itself a fixed i.i.d. Gaussian matrix with entry SNR rho_e (a full-rank, flat
Marchenko-Pastur spectrum, all theta_i = O(sqrt(rho_e n)/sqrt(n)) = O(sqrt rho_e) per direction).

Results.
(a) PROVED (asymptotic, Stein+Schur above): for first order in the mean, the map's slope is exactly right.
f'(0) = mu_1(c)^2 (derive: f(rho) = rho E<u(A), L_Z[A]>/n + O(rho^2) with E_Z L_Z = mu_1 / (sigma sqrt m) I). It equals
the low-rank slope (alpha^2 ~ mu_1^2 theta^2 per direction). Prediction (a test the owner's cloud runner can check):
the measured `shape_map` slope at rho -> 0 at c = 1 is (8/(3 pi))^2 = 0.7197 up to the quintic's gain (section 7).
So for theta_i << 1 (all directions weak), the entrywise reading is correct whatever the rank.
(b) The map is exact for a full-rank white mean (G i.i.d. Gaussian), where nonlinearity is the MP spectrum's.
(c) The map is WRONG in the saturated regime: a rank-k G with theta_i >~ 1 (rho_e = sum theta_i^2 / n). Entrywise
model: rbar_engine = f(rho_e) ~ mu_1^2 rho_e (for rho_e << 1). Truth: rbar = sum alpha(theta_i)^2 / n. Ratio
engine / truth = mu_1^2 sum theta_i^2 / sum alpha(theta_i)^2 ~ mu_1^2 theta^2 for a single spike theta >> 1
(sum over the saturated spikes: engine over-counts coherence by ~ mu_1^2 mean(theta_i^2) >> 1). Direction:
OVER-estimates K_a (it believes a high-SNR low-rank mean is spread over the entries and each entry is coherent).
Worked case: k = 1, n = m, theta = 10: rbar_truth = alpha(10)^2 / n = (0.9899)^2 /n ~ 0.98/n; rho_e = 100/n;
engine rbar ~ 0.72 * 100 / n = 72 / n: error factor ~ 73 (for 72/n < 1, i.e. n > 72; the engine's own f
saturates at 1 for rho_e ~ 1).
(d) The other direction (engine UNDER-estimates): a mean spread over directions all above threshold with
proportional rank k ~ n: theta_i = O(1), alpha_i ~ 1, rbar -> Theta(1), but rho_e could be O(1) too. Then
f(rho_e) vs sum alpha^2 / n differ by O(1) factors in either direction; not derived here: needs the n-spike
free-probability extension (CONJECTURE: replace noise by the rectangular free convolution G (+) E and apply the
subordination in the same resolvent integral; not worked out).
(e) What the correct input is: a SPECTRAL correlation: the singular-value law of G / (sigma sqrt m) (theta_i's),
not an entrywise rho. rbar = F(spectrum of theta) with F additive per spike for finite rank (section 2) and
f(rho_e) only when the spectrum is MP. The engine's pairs-correlation interface cannot carry it; a map that takes
the vector theta (or a stated bound on sum min(theta_i^2, 1)) would.

## 5. Scaling with width; Muon vs Adam

Setting. Spectral/muP scaling: lr ~ sqrt(fan_out / fan_in) so that |lr u|_op is the spectral target; for a square
hidden matrix lr ~ X^0, and the engine's horizon reading lr wd ~ X^0 holds (step share 1, `decay_reading`), so N is
X^0 in width. Kimi-style Muon: W -= eta (0.2 sqrt(max(A,B)) u + lambda W) [muon_scalable.md [2:79-81]]; the decay
is eta lambda, independent of the shape factor (it only multiplies u), so N = 1/(eta lambda) is also X^0 in
width at shared eta, lambda. In both, rbar is unaffected by lr scalings (it is lr-free).

Case A: fixed k (H-a) with entry SNR rho_e width-independent. sum_i theta_i^2 = n rho_e so theta_i^2 ~ n rho_e / k -> infinity: all
spikes saturate, alpha -> 1 - theta^{-2}, rbar -> k / n. Then rbar N = k N / n -> 0: the coherent contribution to
K_a is 2 k N / n, falling as 1/n. Muon's hidden weights become diffusive with width (K_a -> K_0 = Theta(1)),
while Adam's/SGD's coherent share rho_e is X^0 (coherent contribution 2 rho_e N, no decay in width). So the
conjecture in the task holds: rank-k mean gradient => coherent share O(k / n), but conditional on k being fixed and
the SNR per entry fixed (not graph data).
Case B: fixed total signal theta_i = O(1) (rho_e = O(1/n)): both Muon and Adam are O(1/n); Muon is within a factor
mu_1^2 ~ 0.7 of Adam (no relative loss of coherence).
Case C (H-b): power-law s_i = s_1 i^{-gamma}, gamma > 1/2, rho_e fixed (so theta_i^2 = n rho_e i^{-2 gamma} / zeta(2 gamma)).
Directions above threshold: theta_i^2 > c^{1/2}  <=>  i < i* = (n rho_e / (zeta sqrt c))^{1/(2 gamma)} ~ n^{1/(2 gamma)}.
Additivity (H7: spikes act independently, fine while i* << n; unproved for many spikes, CONJECTURE):
rbar ~ (i* + mu_1^2 sum_{i > i*} theta_i^2) / n ~ (i*/n) (1 + mu_1^2 / (2 gamma - 1))
 ~ n^{-(1 - 1/(2 gamma))}.
DERIVED UNDER APPROXIMATION. The decay exponent 1 - 1/(2 gamma) is in (0,1) for gamma > 1/2 and -> 0 as gamma -> 1/2
(near-flat spectrum: coherence survives). For gamma <= 1/2 the above-threshold count is proportional to n and
rbar = Theta(1) (outside the finite-rank derivation). Adam: rbar_Adam = rho_e = sum theta_i^2 / n, X^0.
Batch axis: theta^2 ~ B, so i* ~ B^{1/(2 gamma)} and rbar ~ min(1, (B/n)^{1/(2 gamma)} ...) in Case C. Muon's
coherence rises with B up to Theta(1) when i* ~ n: the coherence reading is batch-dependent (the engine's
`DecayRun.coherent` must hold at every transferred batch, `DECAY_FIXED_POINT`).

When this matters (decision relevance). N is X^0 in width, so K_a = Theta(1) both ways; the issue is not the
exponent but the constant: K_a(n) = K_0 + 2 k N / n means the radius R^2 depends on width through k N / n. Calibrating
at base width n_0 with k N / n_0 >> 1 and transferring to n >> n_0 changes K_a by up to a factor n / n_0 (R falls
~ sqrt(n_0 / n) relative to the engine's `DECAY_EQUILIBRIUM` prediction). Along an axis where lr wd falls (depth,
step share < 1; the fixed-point reading), N grows as X^rho and rbar is X^0 (theta is invariant under common gradient
rescaling, so depth Jacobian scalings cancel in the SNR): coherent iff rbar = Omega(1), i.e. only if rbar does not
carry the 1/n.

Illustrative arithmetic (invented values, not engine output): lr wd = 2e-3 (N = 500), k = 10: rbar N = 5 at n = 1024
(coherent-leaning), 0.6 at n = 8192 (diffusive-leaning).

## 5b. Rank of the minibatch noise (B T tokens)

A linear layer's batch gradient is E = (1/B) sum over BT token outer products: rank E <= q := BT (this is the
engine's R in `Orthogonal.rank`, read by `read_rank`; momentum lifts it by the lag count).
- PROVED (two lemmas). (i) If G^T E = 0 and G E^T = 0 (disjoint left and right supports), polar(G + E) = polar(G) +
  polar(E): then E u = polar(G) exactly, |E u|^2 = rank G, |u|^2 = rank G + rank E, so
  rbar = k / (k + q) for ANY SNR. Noise of rank q cannot mask a signal outside its support; there is no BBP
  threshold. (ii) For rank E = q < n with G in generic position relative to E (nearly disjoint) the same.
- q >> n (the usual LLM regime: BT ~ 10^5-10^6 vs width ~ 10^3-10^4): E is full rank; section 2 applies, with the
  caveat that tokens are not Gaussian-isotropic (sample covariance with anisotropic Sigma_x, Sigma_delta). Then E is
  not i.i.d. entries; replace by effective ranks: CONJECTURE: n -> n_eff = participation ratio of the noise law in
  the formulas of sections 2-3 (denominator U^2 = n stays the rank the polar normalises; theta uses the noise's
  singular-value law via P(t) = -D_mu(it)).
- q < n, G within the sampled span (G = E[delta x^T] lies in the population span, sampled directions of large
  covariance are in the sample span): intermediate. CONJECTURE: rbar ~ k_eff / min(n, q), width-independent for
  q fixed (the denominator is q, not n). So at fixed BT and growing width, Muon's coherent share does NOT decay
  like 1/n: it plateaus at k_eff / q. When it matters: MoE experts see BT a / N tokens (exposure a/N); small-scale
  runs with BT < width; each GQA head treated as its own matrix (d_head fixed, min(n,m) = d_head fixed): rbar =
  k / d_head is width-independent (cf. muon_scalable.md [2:61-65] on per-head matrices).

## 6. Counterexamples

Declaring coherent=True would be wrong at a transferred width when:
1. Llama-type hidden matrices (q/k/v/o, gate/up/down, fused, width n -> 8 n) with a fixed-rank mean gradient and
   per-entry SNR fixed: rbar N = k N / n falls by 8 over the transfer (section 5, case A). The base may look
   coherent (k N / n_0 >> 1), the target diffusive. Declaration is then right at the base and wrong at the target.
2. Kimi-style Muon with lambda = 0.1, shared eta: N = 1/(eta lambda) is width-independent, so nothing in the
   optimizer rescues it; rbar ~ k_eff / n or n^{-(1 - 1/(2 gamma))} (case C) falls with n.
3. A power-law data kernel with gamma = 1: rbar ~ n^{-1/2} (i* ~ n^{1/2}): rbar N falls as n^{-1/2} across the transfer.

Declaring coherent=False would be wrong when:
4. Noise rank is below width: MoE experts at exposure a/N with BT a / N < expert width; any matrix with a bounded
   minimum dimension (per-head d_head), where rbar = k / min(n, q) = Theta(1) at every width (section 5b). The
   default `DECAY_EQUILIBRIUM` K_a = Theta(1) is right in width, but along depth, where N grows, the fixed-point
   reading is the correct one and `coherent=False` leaves it undetermined or horizon-read wrongly.
5. Large batch: theta^2 ~ B pushes i* up; at B with i* ~ n, rbar = Theta(1) and Muon is coherent although the
   base-batch run is diffusive (the declaration is per transferred size, `DecayRun`).
6. Early training / high-SNR phases (mean gradient dominates, k_eff ~ n): rbar = Theta(1) from the proportional-rank
   regime outside the finite-rank derivation.
7. The Adam/Muon mixture: the same graph's embeddings, norms, biases, and LM head run Adam (the engine's
   `Orthogonal` says "vectors run Adam"): their coherence is rho_e = X^0 while the matrices' is O(k/n), so one global
   `DecayRun.coherent` flag is wrong for one of the two groups at wide widths; it must be per group.

## 7. Newton-Schulz instead of exact polar (approximation, not derived)

The engine's quintic maps normalised singular value x = sigma~ / |M|_F to p^5(x) (gain 0.6964 at the first step; band
[~0.7, ~1.13] on the flat part, `newton_schulz_band`). Effects: (a) |u|^2 != n: U^2 = n * E p(.)^2, the engine's
claims state it; (b) the spike's top direction has x = sigma~_1 / |M|_F which is O(theta) up to normalisation:
alpha_NS = alpha * p-gain on that direction (a factor within the band) plus bulk response with p'(small x) = 3.4x...
for bulk directions (x ~ 1/sqrt n: well in the flat part for n >~ 10^3, but outside it for tiny singular values
below ~10^-3 |M|_F, which the quintic suppresses: the effective U^2 < n, raising rbar relative to the exact
polar). Statement: the above are exact-polar results; NS multiplies rbar by a factor in roughly [0.5, 1.5] (guess
from the band squared, UNVERIFIED) and shifts nothing in the 1/n scaling. A proper NS version needs the odd-polynomial
analogue of step 1 (f(M) = contour integral of resolvents); CONJECTURE only.

## 8. What the engine can certify, and what must be stated

Derivable from graph + optimizer descriptor (all by structure):
- G1. Noise rank q <= BT (outer-product count) and the polar's norm U^2 = min(n, m, R) (`read_rank`).
- G2. The shape exponents n, m, min(n, m) along each axis (min dimension e_min).
- G3. The unconditional bound rbar <= rank(E u) / min(n, m): |E u|_op <= 1 (convex mean of contractions; NS band
  1.13) and |A|_F^2 <= rank(A) |A|_op^2. If the mean polar had rank at most r (true for bi-invariant noise, rank
  r = k by section 2), rbar <= r / min(n,m). This turns a stated k into a width exponent.
- G4. For per-group entrywise steps (Adam, SGD, sign): r = rho_e, the signal-to-noise ratio, itself not graph data.

Not derivable, must be stated: k (the number of mean-gradient directions above c^{1/4} sigma sqrt(m)), the spectrum
gamma, the SNR rho_e and how it scales with B, noise isotropy/Gaussianity, stationarity of G over N steps.

Draft premise (engine style; text for `assumptions.py`, name `orthogonal mean rank`):

"orthogonal mean rank. The step is the polar factor of a momentum of gradient mean G plus noise E. Under it the mean
gradient's directions above the noise threshold sigma (n m)^{1/4} are k = O(X^0) in the scaled axes, with
sigma^2 = v_eff / B, and the noise is a full-rank isotropic random matrix of rank q = min(n, m, BT) >> k.
Then the coherent share of the step is |E u|^2 / |u|^2 = sum_i alpha(theta_i)^2 / min(n, m) <= k / min(n, m)
(alpha <= 1, theta_i the spike's ratio to the noise's edge), the window factor is K_a = (1 - rbar) K_0 + rbar (1 +
a)/(1 - a) with K_0 the engine's zero-mean factor, and a learned part counts as coherent in the engine's sense only
if rbar >> lr wd at every transferred size. The engine does not derive k, theta_i or the noise's isotropy; it
derives q, min(n, m) and the bound rbar <= k / min(n, m). The derivation holds for the exact polar factor; for the
shipped quintic it is stated at the exact polar's value (its band multiplies rbar by a constant factor in about [0.5,
1.5], unverified). `DecayRun.coherent=True` for an orthogonalised group is then undetermined unless rbar >> lr wd is
declared at every size (the transferred minimum dimension, batch, token count)."

Engine-side recommendation: (R1) for a `StepForm.MUON` group, `DecayRun.coherent=True` should require a
declared coherent-rank exponent (k in X^e_k), refusing it when k / min(n, m) -> 0 and N does not grow to compensate,
instead of a bare bool; (R2) `step_correlation` should add an optional lag-independent term rbar to the map input
(C(d) = rbar + (1 - rbar) f(rho_d)): needs a stated rbar, with the engine's present `f` as the (1 - rbar) part; (R3)
test the slope claim f'(0) = mu_1(c)^2 against `shape_map` (a unit test for the engine's measured Muon map at small rho,
square shape 0.7197 for the exact polar, a falsifiable consequence of this note).

## 9. Gaps (candid)

- alpha(theta) rests on isotropic deterministic equivalents for the Hermitised resolvent (standard for Gaussian
  matrices, not re-proved here) and a limit/integral exchange near t ~ 1/n; I verified the formula's two limits and
  its slope against an independent Stein+Schur argument and BGN's top-overlap at c = 1, not against numerics.
- The n-spike (proportional rank), non-Gaussian noise (real gradients are heavy-tailed and anisotropic), and
  non-stationary G cases are not covered; the power-law exponent (section 5, case C) assumes additive spikes.
- f_s - f = O(k/n) is a heuristic (H5); the decision-level formula for K_a is stated to leading order only.
- BGN equations are second-hand (ar5iv through a summarising fetch); BGN Thm numbers are as the fetch returned them
  (2.8, 2.9, 2.10, Example 3.1).
- Newton-Schulz is not treated.
- "k_eff" is a quantity real models would need measured; I give no estimate for Llama q/k/v/o or MLP matrices, and
  the section 6 items are structural counterexamples, not data.
