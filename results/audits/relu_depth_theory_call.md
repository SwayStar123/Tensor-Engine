# Theory call: ReLU depth stack (test_a_marker_in_a_depth_stack_derives_and_executes_its_depth_exponent)

Read-only audit of origin/master ccc268bcd3 (nothing run). Paths are relative to the repo.

## Verdict

The test's expectation (marked stack = plain stack under abc symmetry) is right, and so is the marked answer,
effective (init, lr) = (L^-1 n^-1/2, L^-1 n^-1), i.e. alpha = 1. The plain stack's L^-1/2 n^-1/2 init is **unstable at
init**: each block writes relu(W x) straight into the stream, and relu's output has a positive mean in every block. The
given diagnosis correctly explains *why the two answers differ* but misses that the plain answer breaks stability.
Option (b) would pass the test with **both** stacks at the unstable point; option (a) would pass it for an unrelated
reason and leave the bug. The principled fix is a third one: derive the write's mean (section 3).

## 1. Verified diagnosis

- **ReLU's change is upper-only.** `ACT_LIPSCHITZ` is `Bounds.UPPER` (claims/elementwise.py:643); relu's ATTAINS row
  is "upper_only: Lipschitz bound ...; relu removes a change of its inactive half" (claims/positivity.py:839, from
  c43319bca9 #132). leaky_relu gets `lower: act_leaky_relu_change_lower` (positivity.py:838; act_lower.py:241,
  deterministic slope >= s). Until 8b968f4952 (#484, "the solver stops reading upper bounds as attained") the solver
  read it as attained. relu's *backward* is attained (positivity.py:860), so W's update is not weak.
- **Exemption** (solve.py:1852-1856). relu's delta claim is unattained, so `claims_ok` is False and relu is `exempt`;
  its output, and the stream it writes, become `partial`. Next block, proj's delta call reads that partial dx, so proj
  is exempt as a **whole op, own update ΔW·x included**: no non-lazy row anywhere in the stack. #598 (e1ee8d945f) fixed
  this by keeping the witnessed own SHARED/LOCAL terms; train v57 dropped it (a370f80619) over DeepSeek, not on merit.
- **Lex order** (solve.py:38-45; `_objective_segments` 2257-2290) maximises raw (sigma, mu, alpha) op by op; in the
  marked graph proj's mu precedes the marker's alpha. Under the CLT reading (below), both stacks share one feasible set
  in effective coordinates e = (mult+sigma, mult+mu): {e_i <= -1/2, e_l <= -1, e_l <= e_i}. Plain: sigma first ->
  (-1/2, -1). Marked (sigma pinned at 0): mu = 0 first, then alpha = -1 -> (-1, -1). So the failure comes from the
  order not being abc-invariant.
- **Missed: the init depth sum.** `_op_mean` (roles.py:223-258) cannot derive relu's mean: no exact linear own rule
  (`Act.own_gains` is "an approximation", primitives/act.py:439), not odd, and `adds` (roles.py:234) fires only when
  phi(0) != 0. The write lands in `unproved_writes` (roles.py:465), the solve states "writes mean zero over depth"
  (solve.py:8187), and the init sum is read as CLT (`summed_forward`, primitives/residual.py:78-90, on
  `RESIDUAL_FORWARD`, claims/elementwise.py:1077: "branches mean zero, pairwise uncorrelated"). For this graph the
  premise is **false, and the engine knows it**: `ACTIVATIONS["relu"]` has `gaussian_mean_nonzero=True,
  nonnegative=True` (activations.py:404-411), and `Act.capture_law` already derives `Law.MEAN` from it
  (primitives/act.py:323-334, "ReLU: 1/pi").

## 2. Derivation

Model: x_l = x_{l-1} + m·relu(W_l x_{l-1}), W_l iid N(0, s^2/n) fresh per block, Adam; effective exponents
e_i = m+sigma (init), e_l = m+mu (lr).

- **Init.** Given the past, z = W_l x_{l-1} has iid N(0, q) coordinates, q = s^2|x|^2/n, exactly at any n. The
  coordinate mean c(x) = (1/n) sum_i x_i obeys E[c(x_l)|past] = c(x_{l-1}) + m·s·sqrt(q/(2pi)): the increment is >= 0
  in every block, and E|x|^2 does not decrease once c >= 0. So c(x_L) >~ L·L^{e_i}·rms(x_0)/sqrt(2pi): the writes add
  **coherently, and the sum is attained** (Jensen: ms(sum b_l) >= |sum E b_l|^2). Stability at init needs e_i <= -1;
  at e_i = -1/2 the stream RMS grows like sqrt(L/(2pi)) (a submartingale argument; mine, unrefereed). Papers:
  - TP6: mean subtraction is needed because without it "the mean of phi will dominate the depthwise dynamics"
    (docs/papers/tp6.md:69, tex main.tex:535-537); Depth-muP's alpha = 1/2 is derived only for MS blocks (tp6.md:11).
  - Yao et al., `prop:post-act` (tex prelim:36-47) and Fig. `pre-act-vs-post-act` (tex exp:3-33): this exact block at
    1/sqrt L "grows rapidly". Their ReLU bound (c2 = 0) is weaker than the mean argument above.
  - CompleteP's D1 ReLU recursion (completep.md:132, app:21-46) is for x + L^-a W phi(x), a mean-zero write: n/a here.
- **Training.** Each block's change ≈ m·ΔW·x is aligned across blocks (coherent; CompleteP D2, completep.md:136), so
  e_l <= -1; faithfulness of h gives mu <= 0.
- **Point.** With the coherent init row, the effective set's maximum is (-1, -1) in both graphs (plain sigma = mu = -1;
  marked mu = 0, alpha = -1), and the order decides nothing. This is alpha = 1 (CompleteP; Adam hidden lr L^0 under a
  multiplier L^-1, completep.md:85-94). Non-laziness independently agrees: at block depth 1, layerwise linearization
  holds iff alpha in [1/2, 1) (TP6 Claim 7.6, tp6.md:151, tex 708-710); CompleteP D3 selects 1 (completep.md:139-143).
- **Is ReLU's change attained?** "Upper-only" is sound but too weak at step 1, and truly law-dependent later.
  - Deterministically it is false: d supported on {h < 0, h + d < 0} gives Δrelu = 0 with d != 0.
  - Derived, general fact: for positively homogeneous phi = a z+ - b z- with a+b > 0 (relu, leaky; not abs), the odd
    part is linear, so Δphi(h,d) - Δphi(-h,-d) = (a+b) d. Under a law of (h, d) symmetric under a joint sign flip,
    E Δphi^2 >= ((a+b)/2)^2 E d^2. This covers the propagated hat part W·Δx at step 1 (odd in the fresh draw).
  - The own term ΔW·x breaks that symmetry (its gradient carries phi'(h)) but is attained by alignment: row i of ΔW is
    proportional to phi'(h_i) g_i, so on the training inputs Δh lives where relu passes it.
  - From step 2 on, the law of (h, d) is not derived from init: attainment is a premise (like
    `attained_change_uncancelled`).

## 3. Recommended fix

Generalize `adds` from "phi(0) != 0" to "phi's even part has a mean at the input's law". No ReLU case: sigmoid's 1/2
(already caught by `adds`) and relu's |h|/2 are the same fact.

1. `_op_mean` (tensor_engine/roles.py:223-258). For an elementwise op whose inputs are all ZERO_MEAN (odd in an own
   sign-symmetric draw, so symmetric given the past) and whose `capture_law(op, [Law.DIFFUSE], scales)` is `Law.MEAN`
   (reuse that hook; add no new one), return `_Mean(carries=True, rest=MEAN_ZERO, adds=True, bounds=(reason,))`.
   `_mean_parts` / `_write_means` (solve.py:9175-9216, `if mean.adds`) then read the write coherently at its output's
   scale. A W2 after the activation still returns ZERO_MEAN via the `draws` branch, so release MLPs keep CLT.
2. Attainment claim (claims/act_lower.py area, Lean + proof). For phi nonnegative, or homogeneous with a nonzero
   Gaussian mean, z ~ N(0, v) gives E phi(z) = k·sqrt(v), k > 0 (relu: 1/sqrt(2pi)), and a depth sum of writes with
   conditional means k·sqrt(v_l) has ms >= (sum_l k sqrt(v_l))^2. Then the coherent read is **attained**,
   `unproved_writes` drops the op, and the false premise disappears. Without the claim the read is still a sound upper
   bound, reported as one.
3. Never state a premise the engine refutes. Keep stated-CLT for writes with an undecided mean (the #619 decision);
   add a test that `Derivation.stated` never has "writes mean zero over depth" naming a write with `Law.MEAN`.
4. Tests: both ReluStacks give (L^-1 n^-1/2, L^-1 n^-1) with non_lazy on **and** off (`desiderata=()`), which covers
   the bug the non-lazy rows masked before #484; a plant (W2 after the relu keeps CLT); `test_a_marker_*` unchanged.
5. Separately: (i) revive #598's own-row logic, since the laziness exemption is too wide for every activation, not
   only relu; (ii) O-item: detect abc trades (a multiplier vs the init/lr of the parameters it scales) in
   `_order_choices` and state or quotient them. Today a marker changes the trained function wherever non-lazy rows are
   exempt and the effective face is a segment, e.g. x + m·W2 relu(W1 x).

Not (b) here: under today's CLT reading an abc-invariant order gives (-1/2, -1) for both stacks, which is unstable.
Not (a) as a bare premise: it is false deterministically, it is unneeded (relu's backward is already attained; #598
restores the own row), and it hides the stability bug whenever non_lazy is off or exempt.

## Risks

- The release grid has no bare non-odd activation writing into a stream (#619: "release coefficients byte-identical,
  ... grid lacks bare relu write"); confirm with the derivation goldens. Test graphs with relu -> stream (hyper_residual
  / stream_map fixtures, the conformance ReluStack) will move to L^-1.
- `_buffers_attained` and the nondegenerate / non-lazy readers take a coherent sum as attained: without step 2's claim
  that is an unproved lower bound.
- Verified core: the new read is conservative (a larger upper bound), but under certified derivations the coherent row
  needs its rule instance (step 2) in the checker.
- Conformance blind spot: at L <= 16 with the 0.4 allowance, the sqrt L drift has a pre-asymptotic slope of only ~0.3,
  so the slow depth test can pass wrong rules. Measure at L 16-256 (cf. findings_log.md:3735, slope +0.48).
- The growth argument is mine and unrefereed: get an independent check before it enters findings.

## What would falsify this call

1. Plain ReluStack at init, n = 512, std L^-1/2 n^-1/2, L = 16..256: if the stream RMS slope in log L stays below
   ~0.15, the init argument is wrong (prediction: -> 0.5; at L^-1 init, -> 0).
2. `Derivation.stated` for the plain ReluStack on master lacks "writes mean zero over depth" naming its stream update,
   or `roles.unproved_writes` is empty: then the mechanism above is wrong.
3. After fixes 1+2 the plain stack still derives sigma = -1/2: some other row dominates.
4. A TP-limit computation shows the coordinate mean of relu(W x) cancels across blocks (e.g. through the dot term) at
   step 0.
