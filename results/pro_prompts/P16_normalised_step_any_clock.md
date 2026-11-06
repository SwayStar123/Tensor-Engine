# Step-size exponent for a normalised step after an exponential moving average of any memory

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need.

## Setting

Let N be one of two maps, each positively homogeneous of degree 0:

- (sign) V = ℝ^d with d ≥ 1 fixed, N(v) = (sign v_1, …, sign v_d), sign 0 = 0;
- (polar) V = ℝ^{n×m} with n, m fixed and min(n, m) ≥ 2, N(M) = UVᵀ for a thin SVD M = UΣVᵀ (defined almost surely
  on the iterates below, which have a density).

Give V the Euclidean (Frobenius) inner product. Fix σ > 0, x0 ≠ x* in V, c > 0 and a self-adjoint positive definite
linear operator H0 on V. For K → ∞ take any integers B = B_K ≥ 1, put D = BK and H = D^{−1/2}H0, and take memory
parameters h = h_K ∈ [1/K, 1] with hK → λ ∈ [1, ∞]. Iterate, for k = 0, …, K − 1,

  g_k = H(x_k − x*) + B^{−1/2}ξ_k,  ξ_k iid N(0, σ²I_V);
  m_{k+1} = (1 − h)m_k + h g_k,  m_0 = 0;
  x_{k+1} = x_k − η N(m_{k+1}).

(Rescaling m by a positive constant, e.g. a bias correction, does not change the step.) Note the regime: the mean
gradient has size D^{−1/2}, the averaged noise has size σ(h/B)^{1/2}, so their ratio is (Kh)^{−1/2} ≤ 1.

Call a sequence of laws of the paths X^K_t = x_{⌊tK⌋}, t ∈ [0, 1], **nondegenerate** if it is tight in the Skorokhod
space D([0, 1]; V) and every subsequential limit X has finite first moments, and E X_t ≠ x0 and Cov X_t ≠ 0 for some t.

## Claims to prove or refute

(i) η = c(h/K)^{1/2} gives a nondegenerate sequence (for every λ ∈ [1, ∞] and every choice of B_K).

(ii) η = c(h/K)^{1/2}·r_K gives X^K → x0 in law (uniformly in t) when r_K → 0, and laws that are not tight when
r_K → ∞.

Together: the step size must scale as (h·B/D)^{1/2} = (h/K)^{1/2}, uniquely up to a constant. If false, give a
counterexample (a λ, an H0, or a sequence h_K) and, if possible, the correct exponent.

Also welcome: the limit process for λ = ∞ (expected: an SDE whose drift is the linear response of N at the origin
applied to H0(x − x*) and whose diffusion is the integrated autocovariance of N(m) for the pure-noise moving average),
and for λ < ∞ (a coupled limit in which m does not average out).

## Heuristic behind the claim (not a proof)

With linear (Gaussian) susceptibility at signal-to-noise ratio ≤ 1, E N(m) ≈ (Kh)^{−1/2}·(linear map)(x − x*); N(m)
is correlated over about 1/h steps, so the sum of K steps has covariance of order K/h. Drift ηK(Kh)^{−1/2} and
diffusion η²K/h are both Θ(1) iff η ∝ (h/K)^{1/2}. For polar, the linear response of the polar map at a Gaussian matrix
must be shown finite and nondegenerate (an integrability question when singular values of the noise approach 0).

## Given results (you may use them)

- **Proved (zero force, h = 1/K, sign).** Let K be even, ξ_k iid N(0, 1) scalars, m_0 = 0,
  m_k = (1 − 1/K)m_{k−1} + ξ_k/K, S_K = Σ_{k=1}^K sign(m_k). Then E(S_K/K)² ≥ 1/32. Consequently for
  θ_k = θ_{k−1} − aK^{−α}sign(m_k), θ_0 = 0, a ≠ 0: Pr(|θ_K| ≥ |a|K^{1−α}/8) ≥ 1/64 for every even K ≥ 2; so α < 1
  gives non-tight terminal laws, α > 1 paths converging uniformly to 0, and α = 1 a nontrivial limit. (Proof idea:
  E[sign U sign V] = (2/π)arcsin Corr(U, V) for centred jointly Gaussian U, V, and arcsin r ≥ r on [0, 1].) This is
  claim (i)–(ii) for sign at λ = 1 with zero force; the claim predicts η ∝ 1/K there, consistent.
- **Numerical evidence (not proof).** On noisy quadratics with mean gradient ∝ D^{−1/2} and h fixed (λ = ∞), the
  loss-optimal step of sign after the moving average (and of polar after a fixed-memory Nesterov-type filter) scaled
  as (B/D)^{1/2} within about ±0.1 in the exponent; for sign with h ∝ 1/K it scaled as K^{−1.00 ± 0.08}.
