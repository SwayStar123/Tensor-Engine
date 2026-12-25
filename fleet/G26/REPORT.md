F200-G26 | DONE | (1) correct at first order; (2) correct only for centred, jointly Gaussian, entrywise, eps = 0; (3) two-group and full-Gram forms exact, k >= 3 pairwise lower bound not exact

# F200-G26: referee of the joint-update claims

Independent derivation, then numpy Monte Carlo (`python fleet/G26/check_g26.py`, 8 s, numpy only, 18 checks, all
pass on master bbf02df). No engine, test or doc file was touched. The claims were given without a source statement, so
each is refereed as worded; where the wording leaves a choice open, every reading is judged.

Notation: groups g = 1..k, uses u = 1..U (the coordinates of the tensor the loss reads), d_g in R^U the change of
that tensor caused by group g's step, s_g = |d_g| (RMS = s_g / sqrt U), C_gh = <d_g, d_h> / (s_g s_h).

## Claim 1: groups join by the Gram of their per-use contributions, not by independence of draws

Verdict: **CORRECT UNDER ADDED HYPOTHESIS** (first order in the step). The negative half is CORRECT outright.

Derivation. To first order f(theta + sum_g D_g) - f(theta) = sum_g J_g D_g, so |sum_g d_g|^2 = sum_gh <d_g, d_h> =
s' C s: the joint size is a function of the Gram alone. For SGD d_g = -lr_g K_g r (K_g = J_g J_g', r the loss
cotangent), so <d_g, d_h> = lr_g lr_h r' K_g K_h r, the kernels' overlap on r. Independent draws do not make this
vanish: every K_g is PSD and every d_g is a descent direction (<d_g, -r> >= 0), and with one use the changes are
exactly parallel.

- 1a/1b: f = v.tanh(Wx)/sqrt n with independent Gaussian v, W: cosine exactly 1 on one use (200 draws), mean 0.954
  (min 0.826) on 8 uses; the cross term equals r'K_vK_Wr to 6e-16.
- 1d: independence is not necessary either: two groups with identical draws on disjoint uses are exactly orthogonal.

Gaps.
- **First order only** (1c): the executed joint change differs from sum_g d_g by a cross-group term (dv.dW) of
  relative size Theta(lr) (1.0e-4 at lr 1e-2, halving with lr). It belongs to no group; the claim needs "to first
  order" or a rule for the mixed terms.
- **"Kernels" is SGD wording.** For a nonlinear step d_g = J_g P_g(J_g' r) is not K_g r; the Gram statement
  survives, the kernel-product formula does not.
- **PSD does not sign the overlap** (1e): r'K_gK_hr can be negative (cosine -0.447 with both groups descending), so
  "aligned because both descend" is false beyond one use.
- **What independence does give** (1f): orthogonality in mean when the *updates* (not the initial draws) are
  independent and sign-symmetric; realised cosines still spread as U^-1/2 (std 0.353 at U = 8, 0.044 at U = 512).
  Gradient steps are never of this kind: every group's update reads the same r.
- The Gram determines the l2 / RMS join only; another norm of the sum is not a function of it.

## Claim 2: Cov(sign g, sign h) = (2/pi) arcsin(rho)

Verdict: **CORRECT UNDER ADDED HYPOTHESES**: per pair of scalar entries, **zero-mean**, **jointly** Gaussian,
nondegenerate, pure sign (no eps). As a statement about two groups with one scalar rho it is **WRONG**
(counterexample 2e).

Derivation. For centred jointly Gaussian (U, V) with correlation rho, P(UV > 0) = 1/2 + arcsin(rho)/pi (the angle
between two unit vectors at angle arccos rho cut by a uniform random hyperplane), so E sign U sign V = (2/pi) arcsin
rho, and the sign means vanish (Sheppard). Scale-free in each variable. 2a: 8 values of rho, 4e6 samples, worst
deviation 1.5 standard errors.

Gaps.
- **Nonzero mean** (2b). With U ~ N(a,1), V ~ N(b,1) (a, b the signal-to-noise ratios), Plackett's identity gives
  Cov(sign U, sign V) = (2/pi) int_0^{arcsin rho} exp(-(a^2 - 2ab sin t + b^2) / (2 cos^2 t)) dt,
  strictly smaller in magnitude than (2/pi) arcsin rho whenever (a, b) != 0 (the exponent is a positive definite
  form). MC matches it and rejects the arcsine law: a=1, b=-1, rho=.6 gives 0.094 against 0.410; a=b=1.5, rho=.9
  gives 0.158 against 0.713. So the law is an upper bound on |cov| and holds only for noise-dominated gradients; it
  fails for full-batch or large-batch steps.
- **Joint Gaussianity** (2c): V = U on |U| < 1.538, -U outside is N(0,1), uncorrelated with U, and E sign U sign V =
  0.751 (law: 0).
- **Group level** (2d, 2e): what joins outputs (claim 1) is E<d_g, d_h> = sum_ij (J_g'J_h)_ij (2/pi) arcsin R_ij,
  which needs the entrywise correlation matrix R, the Jacobians treated as fixed, and is not a function of any
  aggregate rho: entry correlations (.5, .5) and (1, 0) have the same mean and give 1/3 and 1/2. In 2d the
  output-level raw-gradient cosine is +0.03 while the sign steps' output overlap is +0.38.
- **eps** (2f): g/(|g| + eps) has normalised cross moment 0.409, 0.526, 0.591 at eps/sigma = 0, 0.3, 3 (rho = 0.6):
  it moves from (2/pi) arcsin rho to rho. Momentum and the second-moment EMA likewise replace sign by another map.
- Direction of the effect: |(2/pi) arcsin rho| <= |rho| with equality only at 0 and +-1, so sign steps decorrelate.

## Claim 3: exact upper and lower bounds on the joint RMS from per-group RMS and the overlap

Verdict: **CORRECT** for two groups and for the full-Gram identity; **WRONG as "exact"** for a k >= 3 lower bound
stated through a pairwise overlap bound (counterexample 3c); the overlap-free lower bound is exact only with U >= 2.

Derived (all checked on 2000 random configurations, 3a):
- Identity: S^2 = s' C s. With the full overlap matrix there is nothing to bound.
- No overlap information: max(0, 2 max s - sum s) <= S <= sum s. Upper attained by parallel groups; lower attained
  iff U >= 2 (polygon inequality). On one use the minimum is the best signed sum: s = (3,2,2) gives 1, not 0 (3e).
- Spectral: lambda_min(C) sum s^2 <= S^2 <= lambda_max(C) sum s^2, attained when s is the eigenvector.
- Two groups, |C_12| <= kappa: S^2 in [s1^2 + s2^2 - 2 kappa s1 s2, s1^2 + s2^2 + 2 kappa s1 s2], both attained (3b).
- k groups, |C_gh| <= kappa: (1+kappa) sum s^2 - kappa (sum s)^2 <= S^2 <= (1-kappa) sum s^2 + kappa (sum s)^2.
  The upper is always attained (needs U >= k for kappa < 1). The lower is attained **iff kappa <= 1/(k-1)** (3d):
  beyond it the all-(-kappa) overlap matrix is not PSD. Counterexample (3c): s = (10,1,1), kappa = 0.9: the formula
  gives S^2 >= 64.20, the true minimum over PSD overlaps is 67.24 (grid search 67.26). The exact lower bound is a
  semidefinite programme in general, not a closed form in (s, kappa).
- The orthogonal join sqrt(sum s^2) is neither bound: S / sqrt(sum s^2) ranges over [0, sqrt k] (3f).
- In mean square over draws the same statements hold with C_gh = E<d_g,d_h> / sqrt(E s_g^2 E s_h^2) (Cauchy-Schwarz
  in L2); they then bound sqrt(E S^2), not E S or a single draw.

## Consequences for the engine (not acted on)

A join that reads independence of draws to add group contributions in quadrature under-counts by up to sqrt k; for
gradient steps the safe default is the linear sum, exact on one use. An arcsine overlap for sign-type steps must
state centred jointly Gaussian gradients and eps = 0, and is otherwise only an upper bound on the magnitude.

Not done: no check against a specific engine formula or Lean statement, since the task named none.
