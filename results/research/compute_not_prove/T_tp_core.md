# T: `tp/` and the verified core, audited for "compute the limit quantity with certified bounds"

Read-only audit of `origin/master` (HEAD b544cda399). Tags: QUOTED (text copied from the path:line named), PROVED
(follows by arithmetic or logic from quoted text), CONJECTURE (my reading, not shown). Line numbers are of the file at
origin/master; quotes are exact, trimmed with "..." only at line ends.

## A. `tensor_engine/tp/`

### A1. What it computes, and what is exact vs sampled

Sizes (lines): series 981, tape 1383, program 1377, updates 527, compare 788, gaussian 385, limits 236, spaces 234,
slices 200, reference 170, nulltest 157, claim_bridge 82, select 77, subleading 60, finite 49.

- Representation, QUOTED `tp/series.py:1-9`: "A tensor of a width-n network is ``sum_k r^e_k Z_k``: r is the width
  ratio ..., the e_k are exact rational exponents, and each Z_k is the limiting per-coordinate random variable of
  that order, sampled by Monte Carlo over "particles" (coordinates of a virtual width)."
- LLN moments are particle means, not exact expectations. QUOTED `tp/program.py` docstring: "moments are their LLN
  limits; their r^-1/2 fluctuations are dropped, except that a moment whose LLN limit is exactly zero ... is kept as
  its fluctuation"; "entrywise updates (Adam) integrate over a fixed sample of coordinates (`sample`)"; "Gaussian
  conditioning and Z-dot regressions are in-sample over the particles: their error grows with `Trace.fill`".
- Z-hat by Gaussian conditioning, Z-dot by Stein regression, QUOTED `tp/gaussian.py:1-12`: "Z-hat^{W x}: Gaussian,
  jointly with every earlier Z-hat^{W x'} with covariance E[x x'] (moments over the input space). Sampled
  conditionally on the earlier ones (Gaussian conditioning)." and "The expected derivative is read off by Stein's
  lemma, a regression of x on the Z-hat^{W^T y} (exact for a Gaussian family)." The covariance E[x x'] is the
  empirical Gram `x.T @ x / x.shape[0]` over particles (`gaussian.py` `_apply_unit`: `residual = x.T @ x / x.shape[0]
  - a.T @ a`; noise `torch.randn(n_out, m, ...)`), so even the "exact for a Gaussian family" step is in-sample.
- Unit factors are claim-backed, `tp/claim_bridge.py:41-49`: `hat_covariance()`, `zdot_coefficient()` read
  `NETSOR_MOMENT_MASTER_JOINTPL`; its docstring (`gaussian.py:12-13`) says it "covers square matrices only (rho = 1)".
- Adam (entrywise) outer maps, QUOTED `tp/updates.py:1-25`: "Delta W_ij = psi(G_1,ij, ..., G_t,ij), a nonlinear
  function of the pair of coordinates (i, j) ... Its action ... is an integral over the input coordinates j, estimated
  with a fixed random sample of them". `AdamPairs` keeps "all rows x the sampled columns and the sampled rows x all
  columns".
- SGD and Muon are finite rank, QUOTED `updates.py:1-25`: SGD "a finite-rank sum of such outer products ... the inner
  products X^T y are moments (LLN over the input space)"; Muon a polynomial in G G^T applied to G "Exact for the
  executed quintic iteration, and for the exact polar factor". The Gram matrices D^T D, X^T X are particle means.
- Exact parts (PROVED from quotes): (a) the exponents e_k are `Fraction`s; (b) parity zeros are structural:
  `series.py` docstring "A moment E[a b] whose integrand is odd under some source ... is exactly zero (the Monte Carlo
  estimate would only be noise), so it is dropped structurally"; (c) a normaliser's radial identity (`nulltest.py`
  docstring: "never sampled"); (d) top-k selection is exact lexicographic ordering of coefficient arrays
  (`select.py:1-12`) but refuses where noise is untracked (`UNTRACKED`). Everything else numerical is float64 / sampled.
- Error bounds: none on the sampled moments. The only statistical statement is `nulltest.py`: the self-normalised
  bound "P(|T| >= z) <= 2 exp(-z^2 / 2) for every m (Efron 1969)" for independent terms symmetric about zero, with
  the caveat "for other integrands ... the threshold is a resolution heuristic, not a certified level." The second
  (whole-row) test is stated uncalibrated: `PARTICLE_UNCALIBRATED = "particle_noise_uncalibrated: no remainder bound or
  established seed law"`.

### A2. Reach: primitives and transforms, what is out of reach

- Primitives: 44 of the 48 files in `tensor_engine/primitives/` define `def limit(self` (grep), i.e. a limit rule is a
  per-primitive method (`primitives/base.py:1397` `limit(self, op, model, xs, layer, name)`, `:1404`
  `limit_fluctuation`). `reference.has_limit_rule` = `type(PRIMITIVES[kind]).limit is not Primitive.limit`.
- Transforms: exactly three classes override `Transform.limit_rule` (`calculus.py:1113` `Identity`, `:1588`
  `Elementwise`, `:2482` `Orthogonal`): SGD (with momentum), Adam / entrywise maps, Muon / polar. The base raises
  `LimitRefusal("limit of transform ...: no update rule in the limit")` (`calculus.py:800`). `program.transform_of`
  refuses any manifold: "the limit has no manifolds", so `Sphere(...)` / nGPT-type geometry is out. `limits.py:1-8`:
  "only the transforms with a rule here (SGD, Adam, Muon) can be run in the limit."
- Out of reach, QUOTED `docs/research/tp_calculator.md` (open work list): "out of reach: buffer RoPE (no module at
  virtual size), `score_bias`, feature `concat`, `unfold`, inputs with a growing dim, rank "auto" on traced graphs ...,
  dead branches (refused, not pruned)". Also: "Shampoo's needs the group's base betas ...; SOAP has no per-lag
  response"; "an undetermined lift (Shampoo, SOAP, NorMuon, Sign(M), grafts) ... gives unknown crossovers past step
  one". Fixed width only in the sweep: `tp_reference_report.md` "Width only: graphs growing other axes ... compare r^0
  with r^0 there"; "3 steps at V = 32; 43 runs over the cap"; "No corpus graph ran under Muon; corpus coverage is 8/26".
- Scope (program.py docstring): "width -> infinity at fixed batch, positions, depth and number of steps". Hence depth,
  batch, duration, heads, experts uniformity is not what it computes (CONJECTURE: depth is run at fixed L, base blocks
  per stream, `LimitModel(base_depth)`).

### A3. Is any premise quantity already an output of tp/?

No premise is decided by tp/; the nearest outputs say the opposite (PROVED from quotes):
- `compare.py:12-13`: kind "nondegeneracy" is "a stated training-built mean the run's sums did not tell from zero".
  `OPEN_KINDS = ("nondegeneracy", "bound", "crossover", "refused")` (`compare.py:416`) are "neither confirmed nor
  refuted". `_nondegeneracy` (`compare.py:507-541`): "Any floor qualifies: the mean's size is not derived, so no
  floor is known to lie below it." The mean here is the engine's stated training-built common part
  (`onset.common_parts`), the same family as MOMENTUM_NONCANCELLATION-type premises' sibling, not those five.
- `Resolution.told` / `floors` (`nulltest.py`): per (kind, tensor, step) the largest order at which an entry was "told
  from zero" and the weakest resolvable mean. `resolution_floor(z, terms)` is `inf` for `terms <= z*z` (QUOTED:
  "the statistic cannot exceed sqrt(m), the sum is not resolvable at all"). Arithmetic (PROVED): at FIRST_BUDGET=4096,
  ALPHA=0.05, z = sqrt(2 ln(2*4096/0.025)) ~ 5.0, so at V=32 the floor is ~5.0/sqrt(32-25.4) ~ 2 sd, at V=128 ~0.5 sd.
  So a mean below ~half a standard deviation per particle is not seen at the shipped default `virtual=128`.
- `compare.TRAINED_ALIGNMENT` (`compare.py:386-410`): a note citing `onset.TRAINED_ALIGNMENT`
  (`onset.py:62-71`, QUOTED: "attainment step undetermined ... the step it is built by is not derived: it may grow
  with the width, so `Orders.fixed_point` is where the recurrence stabilises and those orders hold from it only if
  the alignment is built by then"). The note is a label on rows; the limit gives no verdict on it.
- `experiments/onset_attainment.py` runs `limit_reference` at 6 steps, V=32 and finite-width slopes at steps (5, 20)
  for two fuzz recipes; `tp_calculator.md`: "finite width sides with the engine for fuzz 25 and moves from the limit
  toward the engine for fuzz 34 (open)". An experiment, not a decision.
- READOUT_COHERENCE: `assumptions.py:600-605` QUOTED: "Checked numerically at the derived exponents over a small
  grid of init and step constants, k = 2 and 3, SGD and Adam, two seeds, for relu, bounded_decay, ... tanh with biases
  (tests/test_readout_coherence.py); every other case rests on the sign argument alone, unchecked." So the existing
  evidence for that premise is a seeded finite-width grid, not tp/ and not a bound.
- MOMENTUM_NONCANCELLATION (`assumptions.py:1240`): "leading coefficients of different steps do not cancel";
  PRODUCT_CHANGE_MOMENTS (`:1246`): "no magnitude conspiracy between a change and what it multiplies". Neither is a
  tp/ output (grep of `tensor_engine/tp/` for these names: none; CONJECTURE that tp/ could produce the underlying
  numbers per step, since it carries per-step Series for deltas and updates).

### A4. What would make it certified; is the step-k variable a function of finitely many Gaussian sources?

Counting (CONJECTURE, from the Master Theorem structure the file quotes; not computed by the repo). At fixed batch
B, positions P, M = B*P, step count k, L blocks, c_m Gaussian matrices per block, every infinite-width matrix W is
touched by: forward products W_0 x_{t,m} (t = 0..k, m = M columns) and, for the gradient at each of the k updates,
W_0^T g_{t,m}. Updates (SGD/Adam/Muon) are stored finite-rank or as entrywise functions of the gradient history
(`updates.py`), adding no new Gaussian leaves. So per matrix the Gaussian leaves per coordinate number at most
(k+1)M forward + kM backward = (2k+1)M, and `_Basis` keeps only linearly independent directions ("a block that lies
in the span adds nothing", `gaussian.py:20-30`). Total at most c_m L (2k+1) B P leaf coordinates per hidden
coordinate (plus the explicit embeddings/heads, which are not Gaussian-matrix leaves). At k <= 3, M = 1:
<= 7 c_m L; the two families of one matrix are independent of each other and of every other matrix
(`gaussian.py:14-17`: "The two families (W and W^T products) are independent of each other and of every other matrix").
The set is finite for any fixed (B, P, k, L), so the finite-dimensional claim is right at fixed (B, P, k, L); it grows
linearly in L and in M, which is the integration dimension problem (not mine; see M).

Does tp/ keep that structure? Partly (PROVED from code quoted):
- Kept as metadata: `Families` (bit mask of which Gaussian families a term depends on, `series.py`), `Parity`
  per source (`series.py`, `provenance`), `slices` / source keys, `_Family.blocks` and `pairs` (which Z-hat leaf block
  came from which input parity). So the dependency *graph* of sources is kept.
- Not kept: the function. A `Term` holds `coef` arrays (coordinates x columns) of sampled values; `_Family.leaves`
  holds the sampled Z-hat vectors; the covariance is the in-sample Gram of the basis. There is no object "this
  coordinate = phi(Zhat_1, ..., Zhat_G)" with an explicit covariance matrix and explicit smooth maps; primitive
  `limit` rules act on sampled arrays (`smooth` expands Taylor orders in r at the sampled base point, `series.py`).
  The "Z-dot = sum y E[dx/dZhat]" coefficients are regressions on samples, not derivative expectations of a symbolic
  integrand.
- Therefore certification is not a patch of tp/: it is a second backend. Needed: (1) an expression DAG over the finite
  source set with an explicit covariance (Gram of earlier-step limits as exact expectations, a recursion in step and
  layer), (2) per primitive a rule producing that DAG with interval-evaluable derivatives (44 `limit` rules, each
  written against torch arrays today), (3) per transform (SGD, Adam, Muon) the update as a DAG function of the gradient
  history, (4) an interval quadrature or exact polynomial-moment enclosure for each Gaussian expectation, including
  the 2n-dim pair integrals of Adam's psi, (5) conditioning with interval Cholesky (singular Gram after the first
  steps is common: `PINV_RTOL = 1e-9` truncation is a stated error of tp/ today, `gaussian.py:25-29`), (6) the
  Resolution/parity zeros kept structural (already exact).
- Not representable in the limit even in principle (QUOTED `tp_calculator.md`): fluctuation (CLT) corrections are
  "not part of the Master Theorem limit and are not represented" except zero-LLN moments (`series.py` docstring); and
  "Berry-Esseen", "growing-output moments ... unproved". A premise whose quantity is an r^-1/2 effect is outside.

### A5. Does using a certified tp/ as a premise check break theory-only?

Argument that it does not (CONJECTURE, but follows the rule text). `CLAUDE.md` "Theory-only engine": "Rules come purely
from graph structure, primitive rules, optimizer descriptors and stated assumptions; never from a training run, sweep
or fitted constant. Experiments validate the theory ... they are never an input." Evaluating the Master-Theorem limit
of the user's own program at the user's own constants is a closed-form computation from graph + rules + constants (same
class as `softmax_moments`, which O17 blesses: "Exact means a closed form or a quadrature with a certified bound;
fixed-seed Monte Carlo on the coefficient path goes" `docs/todo.md:219`). There is no data, no seed, no fit.
Argument that it does: (a) as shipped, tp/ docstring `tp/__init__.py:1` says "validation of the engine, never an
input", and it uses fixed-seed particles, so the current code cannot be the check; the certified backend would be a
different module, not a promotion of this one. (b) It shares code with the engine ("a comparison is a consistency
check of two engine paths, not an independent reference", `tp/__init__.py:3-4`), so a check built on it would carry
the engine's own rule errors (circularity) unless rules are re-derived from the TP program independent of the
primitive rule. (c) The limit equals the premise's quantity only through a Master Theorem for the whole program;
Lean has TP master theorems "convergence in probability for Gaussian weights, no rate" (`docs/formalization.md:2209`)
and "the init theorems say nothing about the weights after training" (same line), so a step-k limit value is tied to
the finite-width engine claim only by stated bridge. Verdict (CONJECTURE): theory-only is not broken by computing, if
the result is a certificate (enclosure excluding 0) whose inputs are the user's constants; it is broken by any
unverified float quadrature whose result silently decides a Stated item, or by tuning anything to its output.

## B. `tensor_engine/softmax_moments.py`

Error model, QUOTED (module docstring): "Both levels are trapezoid sums on R, whose error for an integrand analytic in
the strip |Im| < a is at most 2 M / (e^(2 pi a / h) - 1), M bounding its L1 norm on the strip lines (Trefethen and
Weideman, SIAM Rev. 56 (2014), Thm 5.1) ... Explicit tail bounds cover the truncations, the inner errors carry through
each node's product as an interval, and float64 roundoff enters as (n + 8) u per sum of n terms plus u |argument| per
exp, which assumes libm's exp / expm1 / log1p within one ulp. `Moments.bound` is the sum." Gate: `TOLERANCE = 1e-10`
relative per entry, `REFINEMENTS = 4` halvings then `DerivationError` (`row_moments`), range `SCORE_RMS_LIMIT = 48.0`,
`SINK_LIMIT = 30.0`. Structure: Gamma identity Z^-L = Gamma(L)^-1 int t^(L-1) e^(-tZ) dt turns a G-dim softmax moment into
a 1-D outer times 1-D inner integral "whose cost does not grow with G"; tails by explicit bounds (`_upper_tail` with
`phi_l(t) <= (m / (e t))^m e^((l-m)^2 sigma^2 / 2)`).

Consumers (grep): `softmax.py:398` (`expect(...)[0]`), `softmax.py:383` (`row_moments(...).table`),
`pool.py:652` (`expect(...)[0]`), `feature_softmax.py:409` (`expect(poly, n, 0, logit_rms)[0]`),
`constants.py:341-348` (`cross_entropy_gradient_ms` takes `row_moments(...).table[(2,), 0]`). Every caller takes the
value and discards the bound (PROVED by the `[0]` / `.table` at those lines); the bound acts only as the refusal gate
inside `row_moments`. Hence downstream quantities carry "within 1e-10 relative per moment entry" only as a stated
tolerance, not as an interval.

Lean: not checked. `grep softmax_moments formal/` finds only a docstring in `Generated/StepConstants.lean:112`:
"The weights' law, which the engine averages over exactly (`softmax_moments`), is not part of it." Tests:
`tests/test_softmax_moments.py` (against independent references), plants `tests/plants/softmax_moments.py` (the
refusals fire). Trusted: the Trefethen-Weideman theorem (outside Lean), the hand-derived tail bounds, float64 libm
within 1 ulp, numpy/scipy `ndtr`, `gammainc`, `exp1` accuracy (they are used for *bounds*, `_inner_rows`: "left =
... gammainc(...)"), i.e. scipy special functions are in the trust base of the bound.

Generalisation: the pattern (Laplace/Gamma identity to a 1-D integral, trapezoid on an analytic strip, explicit tails,
interval propagation through products) is specific to softmax's exponential structure and to row sums over i.i.d.
Gaussians. It extends to (O17 `todo.md:219`) `pair_moments` (two correlated rows: "two Gamma variables, a 2-D per-key
factor"), not to generic d-dim Gaussian expectations of activation/gate compositions: cost is n_nodes^d and the strip
analytic bound M must be re-derived per integrand. CONJECTURE: for a premise quantity of the form E[F(Z)] with F
smooth and Z in R^d, d <= 3, a tensor-product trapezoid in Hermite-aligned coordinates with a user-supplied
analyticity strip works at d <= 2-3 but needs per-function strip bounds (tanh has poles at i pi/2; silu/gelu/softmax
likewise: strip half-width constrained).

## C. The verified core and the certificate route

Files, `git ls-tree origin/master formal/TensorEngine/Core`: Api, Cert, Linear, Lookup, Lp, Protocol, Reads, ReadsApi,
Scale, Sha256, Support, SupportApi, shim.c. The core is a Mathlib-free Lake package: `tools/build_core.py`: "compiled to
C by the core-only Lake package `formal/core` (no Mathlib)". `Lp.lean:1-4` QUOTED: "The solver's LP certificate checker,
executable and Mathlib-free: the verified core's ... and the kernel's".

What the checker verifies today (QUOTED / PROVED):
- `Core/Cert.lean` header: a certificate is "one lexicographic LP solve over the derivation's bound lines"; "Coefficient
  `k` is certified when `x*` satisfies every row and every rebuilt recipe row, and `check` accepts the masked LP
  restricted to step `k` and the steps it reads". Arithmetic: `Rat` (`Lp.lean`: `structure Row where form : Form
  bound : Rat`; "exact rational arithmetic; evaluated by the kernel"; `Certificate` carries `point : List Rat` and
  `steps ... dual : List (Nat x Rat)` exact dual multipliers). So exponents (rationals) are certified with exact duals.
- Trusted boundary (`derivation_certificates.md`): "Python analyses" for `reads`, `budget`, `unit`, `mapped`, `split`;
  the traced-graph equality checked by differential tests, not Lean; replays through `maxOf`, `prune`, ... "syntactic"
  not proved; "decided" facts (init coherence, floor bound, update structure, update attained,
  `measurable.independent_where_read`) "have no core checker yet"; "credit does not follow certification yet".
  Stated premises are recorded (SHA-256 of the premise list) and *conditioning* the certificate, not discharged.
- Other core procedures: scale order (`Scale`), reads, support (`Support.lean`: P450's C2 character-support
  certificate for parity-type zeros, "Soundness: `Proofs/Core/Support.lean`"). `Support` is the D1-type exact-zero
  decider; tp/'s parity bookkeeping is the sampled-side counterpart (CONJECTURE: they implement the same fact).
- Interval/rational coefficient precedent, NOT in the native core: `Proofs/Coefficients/Check.lean` (QUOTED header):
  "Nondegeneracy coefficient certificates: data and an executable checker (exact rational interval arithmetic) ...
  `check` evaluates each expression in exact `Rat` interval arithmetic over the box and accepts iff every box interval
  is nonempty and each result lies in its claimed enclosure, which excludes 0. The soundness theorem
  (`coefficient_certificate_identity_holds`) turns `check c = true` into: for every real theta in the box, every
  coefficient's real value lies in its enclosure and is nonzero." Atom kinds: `sqrt`, `gauss m` ("the Gaussian
  activation moment brackets `ActLower.bracketOk` over the variance interval"), `cdf m` (`ActLower.cdfOk`), `arctan`,
  `pi` ([3.141592, 3.141593], Mathlib `Real.pi_gt_d6`). "Adding an atom kind = one constructor, one `atomOk` case,
  one soundness lemma." The files are generated by `python -m tensor_engine.claims.coefficient_certificates --write`.
  Python builds the expression tree and `verify` mirrors the Lean algorithm; Lean checks it by `decide +kernel`.
  What it covers, QUOTED (`coefficient_certificates.py` docstring): step 0 and the onset step 1 own-update row, single
  sample and one position (`one_sample_one_position`), per-op constants for linear/relu/tanh/rmsnorm/attend (lower
  bounds) ; "What is not certified, and why ...: witness paths through local / propagated / grown / stream rows,
  assumption rows (residual multipliers: depth coherence), requirement rows, onset steps >= 2 (the TP training limit),
  ops without a closed-form constant (attention backward through the probabilities, a fixed-dim norm's backward,
  Theta(1) logits), and Adam steps whose eps is not dominated or matched by the gradient."
  This is the closest existing thing to "premise decided by an enclosure": it already decides "coefficient != 0" over a
  box of constants for step <= 1, with Lean-checked atoms. It does not reach step >= 2, batches, or any multi-source
  joint law (a sum "needs the law of p").
- Lean bracket atoms (QUOTED `Proofs/ActLower/Check.lean`): `bracketOk` uses closed-form monotone bounds (e.g. "tanh^2
  in [v/(1+3v), 1 - 1/sqrt(1+2v)]"), "no irrational number is computed", "crude where the theory is (silu', the tanh
  lower bound: only the second and fourth moments enter), never fitted". `CdfCheck.lean`: Phi by alternating Maclaurin
  partial sums of e^{-u}: "I(q) lies between the partial sums `cdfSeries q (2m)` <= I(q) <= `cdfSeries q (2m+1)`",
  sqrt(2 pi) in [2.506628274631, 2.506628274632], "m = 30 covers |q| <= 4". So Lean already has a *proved*, exact-rational
  enclosure of a 1-D Gaussian integral (Phi) and rational brackets for 9 Gaussian moments; it has no general quadrature
  and no multi-dimensional expectation.

Mathlib/engine facts for option (i) (from `formal/.lake/packages/mathlib` read-only, and `git grep formal/TensorEngine`):
- Present: Gaussian integral `integral_gaussian` and complex form (`Analysis/SpecialFunctions/Gaussian/GaussianIntegral.lean`);
  Poisson summation for Gaussians: `Real.tsum_exp_neg_mul_int_sq`, `Complex.tsum_exp_neg_quadratic`
  (`.../Gaussian/PoissonSummation.lean`); `mgf_gaussianReal` (`Probability/Distributions/Gaussian/Real.lean:492`);
  `trapezoidal_error_le`, `trapezoidal_error_le_of_c2` (`MeasureTheory/Integral/IntervalIntegral/TrapezoidalRule.lean`,
  an O(h^2) bound from a second-derivative bound on a finite interval); Taylor remainders
  (`taylor_mean_remainder_lagrange`, `taylor_mean_remainder_bound` in `Analysis/Calculus/Taylor.lean`);
  `Real.exp_bound`, `exp_bound'` (`Analysis/Complex/Exponential.lean`); Bohr-Mollerup / Gamma
  (`Analysis/SpecialFunctions/Gamma/*`); alternating-series test (`Analysis/SpecificLimits/Normed.lean`); `Dyadic`
  (`Data/Dyadic.lean`). The engine already uses `exp_bound_div_one_sub_of_interval` in several proofs.
- Absent (grep of Mathlib, no hits): Euler-Maclaurin; exponentially convergent trapezoid on an analytic strip
  (Trefethen-Weideman Thm 5.1, which `softmax_moments` assumes); an `erf` / Phi function with bounds; Hermite
  polynomial moment expansion (Isserlis/Wick); a ready tail bound `P(|Z| > R)` with explicit constants (`gaussianReal`
  has the mgf, so a Chernoff bound is two lines; the engine has `Proofs/Programs/Univ/SubGaussian` and
  `RuleCheck/LinkExpSubgaussian`). In `formal/TensorEngine` grep for "trapezoidal_error", "Hermite", "Isserlis|wick"
  finds nothing (the one Hermite hit is a comment in `Generated/Elementwise.lean:28`: "Gauss-Hermite quadrature on the
  kink is not [exact]").

Options:

(i) Lean re-runs interval quadrature in exact rational / dyadic arithmetic with a proved error theorem.
  - Core extension: the native core is Mathlib-free and would run `Rat` kernels (already: `Lp`, `Cert`). A new op
    `gauss-int` in `Core/Api.lean`'s protocol (`le`, `witness`, `max`, `add`, `cert`, `cert-whatif`, `support`,
    `reads.*`) running trapezoid/Gauss-Legendre with outward `Rat` or dyadic rounding is straightforward programming;
    transcendental `exp`, `tanh`, `Phi` need interval versions with proofs (series with remainder: the engine's
    CdfCheck is the template). Cost grows like nodes^d; softmax-type exponential decay needs analytic-strip bounds.
  - Proof side: soundness of the quadrature needs (a) a trapezoid or Gauss rule with a bound; Mathlib gives O(h^2)
    only (`trapezoidal_error_le_of_c2`), exponentially accurate bounds (Thm 5.1) must be proved from Poisson summation
    plus a contour-shift estimate, none present; the practical alternative is Taylor-model quadrature: enclose f by
    a polynomial plus a Lagrange remainder on cells (Mathlib Taylor), integrate polynomials against the Gaussian by
    exact moments; (b) tails: Chernoff from `mgf_gaussianReal`; (c) multi-dim: Fubini on product Gaussians (engine has
    `Proofs/CLT/JointGaussian`, `FiniteGaussian`; covariance factorisation via Cholesky to independent Gaussians).
  - Size: XL for general d with interval AD over primitives (each of ~44 primitive limit rules needs an interval
    rule with a soundness lemma); L for a fixed library of atoms (tanh, sigmoid, silu, gelu, relu, softmax weights) at
    d <= 2 (new atom kinds in `Coefficients/Check.lean` style, "one constructor, one atomOk case, one soundness
    lemma", but each lemma is a real analysis proof, not the brackets' two-line monotonicity).
  - Trust gained: the quadrature code is the verified one (no Python twin, in line with `CLAUDE.md` "written once in
    executable Lean"). Trust still outside: the statement that the computed quantity is the premise's limit.

(ii) Python computes, Lean checks a short witness.
  - Template exists: `coefficient_certificates.py` -> Lean `Coefficients.check`. Witness for "E[F(Z)] in [lo, hi]":
    Z = L g (rational Cholesky or an LDL witness the checker verifies by multiplying), a polynomial p of degree D
    (rational coefficients) with `|F - p| <= eps` on `[-R, R]^d` (checked as: per-cell Lagrange remainder with a rational
    bound on the (D+1)-th derivative, the derivative bound itself coming from a per-function lemma) and a tail bound
    `E[|F| 1{|Z|_inf > R}] <= C * exp(-R^2/(2 s))` (rational C, s). Lean evaluates `E[p(Z)]` exactly via Wick/Isserlis in
    `Rat` (new executable `Rat` code plus a proof of the Gaussian polynomial-moment formula; the engine has moment
    pieces in `Proofs/CLT/GaussianMoments` but no Isserlis by name) and returns [lo, hi]. The short witness is small
    (p's coefficients, R, eps, C); the heavy numerics stay in Python and are untrusted. Verification cost is polynomial
    moments only (d <= 3, D ~ 20-40: Isserlis in d dims has (D+d choose d) monomials), not a quadrature.
  - Size: M for a first atom (one activation, 1-D, reusing CdfCheck's pattern; polynomial-moment lemma + Taylor bound);
    L for the library at d <= 3 with sign-nondegenerate composition (interval arithmetic over expressions already there);
    XL to cover multi-step (k <= 3) programs generically, because the expression DAG over steps, Stein/Z-dot derivative
    coefficients and Adam's psi has no Lean representation (the DAG itself is the missing IR of A4).
  - Fit with `CLAUDE.md`: "Certified derivations. Coefficients are proved by checking each derivation's certificate ...
    not by porting the Python that found them." Option (ii) is exactly that pattern for Gaussian expectations.

(iii) Unverified Python with a stated premise "the enclosure code is correct".
  - This is what `softmax_moments` is today (float64, libm-within-1ulp assumption, scipy special functions, no Lean).
    Size: S-M for the code (extend `softmax_moments`-style interval quadrature to atoms; reuse `certified.py`'s directed
    Decimal intervals: `certified.directed`, outward rounding, used already by `nulltest.threshold`), plus a `Stated`
    premise. Cost: it replaces premise "limit quantity nonzero" by premise "enclosure code correct", which is a
    narrower, testable premise (plants, differential tests, a second implementation) but is the "Python twin" the
    CLAUDE.md "verified core" rule forbids for soundness-critical decision procedures: a decision that settles a
    Stated item is soundness-critical by that rule's own definition (CONJECTURE: the rule would apply; owner call).
    Intermediate: Python decides, core refuses to credit (as the cert report already says "credit does not follow
    certification yet"): the premise would stay in `Derivation.stated` annotated "decided by unverified enclosure".

## Which premises could an enclosure route reach at all (limit on what A/C show)

CONJECTURE, from the rows above (inventory is I1/I2's): (1) a pure first-step scalar at fixed constants (the
`Coefficients` regime) is decided today by Lean-checked brackets where atoms exist; (2) multi-step k <= 3 quantities
need the missing DAG backend (A4); (3) premises that are uniform statements (all B, P, L, widths, signs of a sum of
terms, or "k(n)" as in `TRAINED_ALIGNMENT`, where the quantity may depend on width through the attainment step) are
not a limit value at fixed (B, P, L, k) and are not decided by one enclosure; (4) premises about r^-1/2 corrections
are outside the Master-Theorem limit that tp/ and any certified backend would compute.

## Summary table

| Item | What exists | What is missing | Size |
|---|---|---|---|
| Limit of a user graph at k <= 3 | `tp/` (MC particles, 44 primitive `limit` rules, SGD/Adam/Muon, fixed width/B/P/L, no error bound, validation-only by doc) | symbolic backend: DAG over finite Gaussian sources with explicit covariance; interval rules for primitives and transforms | XL |
| Finite source structure | `Families`, `Parity`, `_Family.blocks/pairs`, `_Basis` (rank-capped), exact parity zeros | functions of sources (tp/ keeps sampled `coef` arrays and in-sample Grams); source count itself is <= c_m L (2k+1) B P by my count | L (to make explicit) |
| Premise quantities as outputs | `Resolution.told/floors`, "nondegeneracy" rows, `TRAINED_ALIGNMENT` note, `readout_coherence` seeded grid test | none is a decided output; tp/ says "no floor is known to lie below" the mean; floor ~0.5 sd at V=128 | M (per premise, after backend) |
| Certified 1-D/closed-form coefficient | `Coefficients/Check.lean` (exact Rat intervals, atoms sqrt/gauss/cdf/arctan/pi, kernel `decide`), `ActLower` brackets, `CdfCheck` | not in native core; steps <= 1, single path, no joint laws | S-M (move to core), covers little |
| Certified quadrature | `softmax_moments.py` (trapezoid, strip bound, float64, tolerance gate; 1-D softmax moments only) | bound discarded by callers (`[0]`), not in Lean, scipy special functions in trust base; no pair/joint law | M (Lean twin or witness check) |
| Lean facts for quadrature | Mathlib: `integral_gaussian`, `tsum_exp_neg_mul_int_sq` (Poisson), `trapezoidal_error_le_of_c2` (O(h^2)), Taylor remainders, `exp_bound`, `mgf_gaussianReal`, Dyadic | exponential-rate trapezoid (TW Thm 5.1), Euler-Maclaurin, erf/Phi (engine has Maclaurin Phi), Isserlis/Wick, explicit Gaussian tail | L |
| Option (ii) witness checker | pattern (`Coefficients.check`, atoms, SHA-bound premises in core) | Cholesky witness check, polynomial-remainder lemma per atom, Wick moments in `Rat`, DAG IR | M (one atom) / L (library, d <= 3) / XL (multi-step generic) |
| Option (iii) unverified | `certified.py` (directed Decimal), `softmax_moments` model | new module, plants, `Stated` "enclosure code correct" | S-M; conflicts with single-source rule |
| theory-only compatibility | O17 "quadrature with a certified bound" is blessed; no training in the loop | circularity (tp/ shares engine rules); Master Theorem only in probability, no rate, nothing after training (`formalization.md:2209`) | owner/theory call |
