# Theorem 2: a graded-ket exponent calculus, from the Tensor Programs side

Read-only; nothing run. Sources: `docs/papers/{tp3,tp4,tp4b}.md` (quoted, anchors given), `docs/formalization.md` (FZ), and the six sibling
notes (audit_A/B, scope, census, worked, adversary). "(own)" = my derivation by hand, not checked against code, Lean or a source;
"(inf)" = inference. Exponents are of RMS entry size (TP4b Defn 1.2.4: "This is entrywise (RMS) size, not norm", tp4b.md:68).

## 0. Verdict
1. One true theorem exists, in three layers; only the middle one is a corollary of a Master Theorem (MT).
   L1 local soundness of ~6 instruction rules (finite N, Gaussian conditioning, no MT). L2 MT-exactness for *regular graded* programs:
   rms(x)/N^e -> sqrt(E(Z~^x)^2) a.s., so Theta iff the limit ket is nonzero; LLN-vs-CLT is vanishing of a kernel entry; the "built" share of
   a MatMul input is the Stein/Dot coefficient. L3 training is the same calculus on the unrolled program (TP4's route): delta, backward,
   gradient and update exponents are not separate rules; the optimizer is the regime profile of Q (degree 0 or 1, plus epsilon).
2. The alignment dichotomy and non-degeneracy are DERIVED at fixed T / fixed arity / Gaussian init, modulo ONE global genericity hypothesis (G)
   and ONE data input (D: the input Gram); the engine currently has ~dozens of per-op alignment premises for the same facts.
3. Not corollaries: all upper bounds on fluctuation-level quantities are fine (Otilde(N^-1/2), rate theorem), but their Theta lower bounds are not;
   the sign/eps->0 Adam regime; non-proportional unbalanced transposes (use random-matrix bounds, not MT); depth, batch, duration, growing top-k,
   causal prefix sums, steady-state-in-t alignment. Weakest hypothesis: B4 (all rescaled scalars converge); see section 9.
4. The 5 single-axis, fixed-arity classes cover 38 of 44 kinds up to G and D (section 7). The theorem would replace the E-hooks (about 5.5% of
   per-primitive Python, census.md:185) and the per-kind `KindSound` obligations, not the structure/analysis hooks (about 64%, audit_A:157).

## 1. Program class, domain, quantity
**Class G.** Finite program (K instructions, T training steps unrolled, B fixed inputs) over dimension classes c with size N^{s_c}.
Instructions: Init (iid N(0,1) coordinates or iid input G-vars); MatMul by W or W^T, W iid N(0, sigma_W^2), sigma_W = c N^{sigma} (entry std exponent
sigma), several uses in any order; LinComb with coefficients c N^{alpha}; Nonlin phi(x^1..x^k; theta) coordinatewise, k fixed; Moment/Avg (1/n_c) sum psi;
OuterNonlin of order r (NE x OR-top, tp4b.md:109-110); fixed index maps (permute, gather, stride-split, concat, expand, fixed 0/1 sums).
* Multi-coordinate instructions with FIXED arity add no instruction: a fixed group of K coordinates is K stride-split vectors of class size n/K,
  proportional (own). Heads growing at fixed head_dim, shortconv at fixed K, softmax over fixed T all become Nonlin of K vectors. This is the
  repo's reading too: tp5.md:129 via worked_derivations.md:41.
* A sum over a *growing* axis is covered exactly when that axis is a dimension class of the program's Gaussian matrices, proportional to them: it is
  then a Moment over the class (keys, experts, copies, heads). Sums over a non-proportional axis, index-dependent weights (causal prefix sums,
  top-k) and growing depth are NOT instructions (section 6).
* Typing tiers. Tier P: all classes proportional (n_c/N -> rho_c in (0,inf)); MT/VarDim apply (`cdc_plus_master_real_ratios`, FZ 1054-1056).
  Tier R: arbitrary exponents s_c, forward-only programs where each W meets arguments independent of it: exact Gaussian conditioning, no MT
  (`vardim_forward_rate`, FZ 1054); with transposes at unbalanced sizes MT is FALSE (FZ 1063: "at (N, N^2) the average is exactly N(0, 1)").
**Domain.** Per vector x: e_x in Q u {-inf} and a provenance split e_x = max(e_x^perp, e_x^par[W]) per matrix W: the part independent of W vs the
part built through W^T-products (finite span; tp3.md:56 `rem:ZIntuition`). Per scalar: w_theta plus a flag {LLN, zero-limit}. Kernel limits G~_ij
= <x~_i|x~_j> are not exponents but are the semantic objects; exactness conditions are stated on them (Prop N).
**Quantity.** (a) Theta_P / O_P for every vector, plus a.s. for the LLN part. TP4's a.s.-Theta (tp4.md:57-59: "almost surely ... for a.e. realisation")
is the wrong notion for zero-limit (CLT-level) quantities: if x = n^{-1/2} xi_N with xi_N asymptotically N(0,1), then a.s. liminf |xi_N| = 0 is allowed,
so no a.s. lower bound holds (own; true for independent-ish couplings, coupling-dependent in general). (b) Finite-N E ms (the engine's `Upper`) vs
P-quantities: for programs whose Nonlins are polynomial of bounded degree, coordinatewise Gaussian hypercontractivity gives
E x_a^4 <= C (E x_a^2)^2, hence ||ms||_{L2} <= C^{1/2} E ms (Minkowski), hence ms = O_P(E ms) and P(ms >= E ms / 2) >= 1/(4C) (Paley-Zygmund):
E and Theta_P exponents agree for polynomial programs, but the lower bound is only with positive probability (own, elementary).
For tanh/gelu (bounded / linear growth) TP3's `thm:NetsorTMeanConvergenceLinearlyBounded` (tp3.md:126, quadratically bounded psi, linearly bounded
Nonlin, L^1 limit) gives E ms -> E (Z)^2 directly. For exp, 1/x, 1/sqrt(m+eps) near 0: no E-bridge (needs tails; adversary O-3, O-8).
Choice: state L2 in a.s./in-probability (what MT gives); state L1 in expectation (what AbsInt gives); the bridge is the paragraph above.

## 2. Transfer functions (forward; every other direction is a program transformation)
Notation: fi, fo = size exponents of a matrix's input / output classes; ()^+ = max(.,0); [u] = max-plus; Phi-bar = monotone envelope of the regime
profile Phi(e) = log_N rms phi_N(N^e Z) (own). Upper bound (U) always; equality (E) under Prop N.
| instr | forward exponent | backward dual (program transformation) |
|---|---|---|
| Init | 0 (or declared) | none |
| LinComb z = sum a_i x_i | U: max_i(alpha_i + e_i). E: top set T, c_T^T G~_T c_T > 0 | coefficient-scaled copy |
| MatMul y = Wx | e_y = [sigma + fi/2 + e_{x perp}] u [sigma + fi/2 + (fi-fo)^+/2 + e_{x par}] (own) | MatMul by W^T with fi <-> fo and par w.r.t. W |
| Nonlin phi | e_y = Phi-bar_phi(e_x...). Homogeneous degree d: d e_x. phi(0) != 0 adds a 0 term (mean). Taylor order tau: tau e_x for e_x < 0 | g .* phi'(x): e = e_g + Phi-bar_{phi'}(e_x) |
| Moment theta = avg psi(x) | w = Phi-bar_psi(e_x); zero limit => U: w - 1/2 (rate thm), E needs a CLT (not in Lean) | dx = (dtheta/n) psi'(x) |
| OuterNonlin y_a = avg_b psi(z_a; x_b) | LLN part: kets psibar(Z_a) = E_b psi(Z_a; Z_b); nonzero iff psibar != 0 | derivative in both slots |
| index maps | permute/stride-split: e unchanged; gather of fraction: unchanged; concat: max of (e_part + size gap/2) | scatter / sum over G copies: G^{1/2} if copy kernels orthogonal, else G |
| param gradient dW = sum_p g_p x_p^T | entries e_g + e_x (+ log of B, fixed) | the outer product is an OuterNonlin of order 0 / a rank-B MatMul |
The MatMul row is the one non-trivial formula; it is the operator-norm bound: ||W||_op = sigma(sqrt(fo) + sqrt(fi)) (Gaussian, Davidson-Szarek; NOT checked
against a source; no Lean statement found by me, FZ L4 table names none), so rms(Wx) <= sigma sqrt(max(fi,fo)) sqrt(fi/fo) rms(x) = exactly the "built" gain
fi/2 + (fi-fo)^+/2 (own algebra). The fresh gain fi/2 is Gaussian conditioning (chi^2_{fo}). So engine `PROPAGATION_SPLIT` (built: sigma + fi - fo/2;
CLT: sigma + fi/2, worked_derivations.md:58) = {operator norm, conditioning}; fo >= fi makes them equal (so built = fresh there; (own) check of the max).
Monotone envelope: Phi must be taken as sup over e' <= e, else soundness under upstream cancellation fails (counterexample: phi = exp(-x^2): Phi(e) = 0
for e <= 0 but -e/2 for e > 0, i.e. decreasing; declared e too large gives an unsound lower value).
Saturated change of bounded phi at e_x > 0: true change is ~ e_dx - e_x/2 (fraction N^{-e_x} of coordinates near 0, needs a small-ball estimate at shrinking scale,
not MT); shipped rule (Lipschitz, e_dx) is a sound upper bound (audit_A D1). Bump/density-at-0 facts are an input from phi's regime table, not derived.

## 3. The theorems
**L1 (local, finite N, elementary).** Per row of section 2, under its side condition, E ms(out) <= C ms-transfer(inputs) with C depending only on the
program: MatMul fresh (x measurable w.r.t. a sigma-field independent of W): exact E||Wx||^2 = sigma^2 fo ||x||^2; MatMul general: op-norm tail; Nonlin: envelope
+ delocalisation; LinComb: Cauchy-Schwarz or orthogonality; Moment: Cauchy-Schwarz. Delocalisation bit is NECESSARY: a = b = sqrt(n) e_1 have rms 1 but rms(a.*b) =
sqrt(n); an rms-exponent calculus for degree >= 2 Nonlin is unsound without it (own). In regular programs (L2) it is automatic. Composition is already in Lean:
`graph_sound` / `absint_of_kinds` (scope (b).2, census.md:161); L1 would replace the 50 proved + 64 open `KindSound` obligations by ~6, given faithful decompositions.
**L2 (Theorem B, MT-exactness).** Hypotheses, all explicit:
 B1 Gaussian: matrices and initial vectors iid, mutually independent; finite instruction list; classes proportional (Tier P). Lean: `GenX` + `NoRank.Initial`
    (FZ 1000-1002, 1062). `master_initial_vectors_ae` is labelled "forward only" at FZ 1053; transposes + feedback + random scalars together are `netsor_initial_vectors` /
    `netsor_moment_master_complete` for JointPL without initial data (FZ 1079, 1062): I did not verify one theorem with all four features (inf).
 B2 Scalar multipliers c_j(N) N^{a_j}, a_j rational, c_j(N) -> c_j^0 a.s., finite, nonzero (`master_initial_ae`, Master.lean:118-125).
 B3 Regular grading: e from section 2 applied to the program as declared; for each Nonlin the rescaled family phi~_N(x~;theta~) = N^{-e_y} phi(N^{e_x} x~; N^{w} theta~)
    stays in a Lean class with a convergent profile: (i) jointly PL (homogeneous phi, or e_x = 0, or eps~ -> finite eps~^0 > 0); (ii) moment-free Borel poly-bounded
    (`netsor_measurable_master_rate`); (iii) kinks without atoms (`netsor_piecewise_master_theorem`); (iv) class A with parameter control under RankStableG
    (`netsor_param_controlled_master`). Moment feedback only into PL maps, or maps locally PL with positive limiting denominators (FZ 1063).
 B4 (R-scalar) every scalar of the rescaled program converges a.s. to a constant. No scalar is a zero-limit Moment later multiplied by a divergent factor.
Conclusion: (a) every vector, a.s.: rms(x) = N^{e_x}(sqrt(E (Z~^x)^2) + o(1)). Hence rms = O(N^{e_x}), and Theta iff E(Z~^x)^2 > 0. (b) every scalar: theta =
N^{w}(theta~^0 + o(1)); in the NE x OR-top fragment with Otilde(N^{-1/2}) initial scalars, error N^w Otilde(N^{-1/2}) (FZ 1040-1042: "if the initial scalars are all
Otilde(n^-1/2) then c - c^ = Otilde(n^-1/2) as well"). (c) limit kets by tp3.md:44-49: Cov(Zhat^{Wx}, Zhat^{Wy}) = sigma_W^2 E Z^x Z^y; Zdot^{Wx} = sigma_W^2 sum Z^y E dZ^x/dZhat^{W^T y}.
Proof: substitute x = N^{e_x} x~; the rescaled program is a program of the covered class; apply a.s. convergence of (1/n)sum psi (psi = x^2 for (a)) (own, 5 lines).
Under cancellation e is an upper bound only if every Phi is enveloped (section 2); under B4 failure nothing is claimed (section 9).
**Prop N (non-degeneracy, Theta vs O).** In Theorem B, e_x is exact iff E(Z~^x)^2 > 0. Certificates: (N1) Init, and fresh MatMul of a non-null ket:
Zhat^{Wx} ~ N(0, sigma^2 ||Pi^perp Z^x||^2) with Pi^perp the projection off the span of the earlier y_i with W^T y_i used, so nonzero iff Z^x not in that span
(this is rank stability, `netsor_rank_stability_general`, FZ 1059). (N2) a diagonal kernel <x|x> > 0 for any nonzero ket. (N3) structural zeros by independence/parity: the repo
already has a character-support certificate (`Core/Support.lean`, census.md:236, 133 lines). (N4) otherwise generic: the limit kernels are real-analytic in the base
constants (inf: true for analytic phi on the PD interior of the covariance, piecewise for relu), so a kernel entry is identically 0 or nonzero off a null set. G := "constants avoid the
exceptional null sets"; this is the engine's `EXACT_CANCELLATION` (adversary O-1, onset.py:1-20) stated once.
**Corollary D (dichotomy is derived).** LLN vs CLT for any Moment, any MatMul "built" share, any update alignment: LLN iff the relevant limit kernel
entry is nonzero (Moment limit E Z^x Z^y; Dot coefficient a = C^+ b of `rem:ExpectationPartialDer`, tp3.md:52-53). Decided by (N2)(N3) when structural, by G otherwise;
only DATA-dependent kernels (cross-sample <x_s|x_s'>, input Gram) remain inputs (D). Not derived: any Theta lower bound for a zero-limit quantity (CLT); steady-state alignment
"built after step 1" (O-6: the exponent can depend on t, e.g. "limit scores are still 0 after one SGD step and nonzero after two", FZ 1873 via scope (e).5).

## 4. Training = unrolled program (L3) and update exponents
TP4's route is the unrolling: tp4.md:235 "Encode SGD as a Tensor Program ... if the three conditions hold all theta's tend to 0 or 1 so the limit exists". With the forward calculus
the abc classification is a corollary for the executed MLP (`stable_iff`, `nonDeg_all`, FZ 1310-1357); the repo's Soundness Stage 1 is one step only (scope (b).1).
Gradient rank-one per sample: G_ab = g_a x_b. Update function Q on gradient history; epsilon in gradient units. Regime profile of Q: |Q| ~ min(1, |G|/eps) for Adam
`Q = m / sqrt(v + eps^2)` (tp4b.md:77: "Q_t(g_0..g_t)" with eps inside the root).
| optimizer | exponent of (Delta W x') (out RMS), LLN branch | alignment, derived |
|---|---|---|
| SGD | -c + e_g + fi + e_x + e_{x'} (degree 1 in G; CLT branch fi/2) | kernel <x|x'> E Z^x Z^{x'}; same sample => > 0 (N2) |
| entrywise Adam / sign | -c + fi + e_{x'} + min(0, e_G - e_eps). OuterNonlin y_a = fi avg_b Q(g_a x_b) x'_b; kets psibar(g) = E_x[Q(g x) x']; for x' = x, Q odd and sign-preserving, psibar(g) = sign(g) E[Q(|g||x|)|x|] > 0 | sign-preservation (tp4b.md:144-148 Assumption 2.8.2 as listed by scope (b)); P (batch/positions) fixed |
| Muon (polar of K-rank G = A B^T) | polar(G) = A M B^T, M a function of the Gram moments A^T A/fo, B^T B/fi (degree 0 in A and B separately); out = -c + (fi-fo)/2 + e_{x'} | cos(B, x') kernel; Gram PD (tau*_w > 0) required: FZ 1690-1699 (`muon_mlp_t_steps_limit`, band caveat 1/500) |
Reading: gain exponents follow from homogeneity degree of the update instruction (SGD degree 1: lr scales with 1/(e_g+e_x); Adam/sign/Muon degree 0: lr
exponent independent of gradient scale). Muon formula matches worked_derivations.md:67 (own derivation here agrees: ||polar(G)x'|| ~ ||B^T x'||).
**epsilon placement.** Rescale G~ = N^{-e_G} G, eps~ = eps N^{-e_G}. The program is regular (Theorem B, eps > 0 required by `adam_mlp_t_steps_limit`, FZ 1643) iff eps~ -> eps~^0 in (0,inf),
i.e. e_eps = e_G: "epsilon tracks the quantity it is added to" is the REGULARITY condition, and matches tp4b.md:93 (Remark 2.2.6: "for epsilon > 0 the almost homogeneity gives an equivalent
definition: instead of multiplying g_s by n^{d_l}, multiply epsilon by n^{-d_l}"). eps~ -> inf gives the SGD-like regime and eps~ -> 0 the sign regime: both are DIAGONAL limits
(eps~_N -> boundary). The repo has the counterexample: FZ 1649-1651 "at each width the test average is continuous as eps -> 0+, so there the two limits do not commute" and
`adam_eps0_two_step_counterexample` (FZ 1363). So the sign-regime exponents are NOT corollaries of MT; only T = 1 (piecewise sign program, `adam_eps0_one_step_limit`) is proved.

## 5. Quantities of the 4 rule channels, where each comes from
Forward = L2. Delta (step change) = difference of two unrolled copies, first order: Delta y = phi'(x) Delta x with regime profile, saturated by boundedness (min of Lipschitz and range).
Backward = autodiff dual (section 2) = same MatMul/Nonlin rules; the Dot term of the transposed use is the Stein coefficient c = E d g/d hhat (zero when the upstream factor is mean-zero
independent: TP2's GIA; nonzero after training). Parameter gradient = rank-B outer product; param_activation = Moment/OuterNonlin over positions, B fixed.

## 6. What is provable from the MT as formalised / Lean engineering / new mathematics
| item | status |
|---|---|
| L2 conclusion (a),(c) on Tier P, Gaussian, PL phi, any order of W / W^T | PROVABLE NOW from `master_initial_ae`, `master_initial_vectors_ae`, `netsor_general_master_as`, `netsor_moment_master_complete`, `netsor_zdot_identification` (FZ 1052-1062), via rescaling |
| rate (b) for scalars, zero-limit upper bounds | PROVABLE NOW in NE x OR-top: `nexort_master_theorem` (InterleavedMaster.lean:20-35); `ASRootRate` (Complete.lean:66-68) is an UPPER rate; lower (CLT) not in Lean |
| SGD, Adam eps~^0 > 0, Muon (nondegenerate) as programs at fixed T | PROVABLE for the executed MLP: `adam_mlp_t_steps_*`, `muon_mlp_t_steps_*`, `batch_mlp_t_steps_free` (FZ 1640-1700). ENGINEERING: general graph (per-architecture instances only: scope (c)) |
| homogeneous phi at e != 0; fixed-arity multi-coordinate (stride-split) | ENGINEERING: retyping lemma (own); homogeneity rescaling is exact, so PL class is closed |
| non-homogeneous phi with e_x != 0 (tanh saturation, eps~ -> boundary) | ENGINEERING/HARD: parameter control at infinity (G5b); `netsor_param_controlled_master` is class A under RankStableG; I did not verify tanh(N^e x) fits |
| instruction-level L1 lemmas, delocalisation, E-vs-P bridge (hypercontractivity) | ENGINEERING (some exist: `linear_fresh_gaussian`; hypercontractivity is Mathlib-heavy) |
| Tier R (non-proportional rectangular): two-sided singular-value bounds | MATH exists (Davidson-Szarek, unchecked), not in Lean; MT cannot give it (FZ 1063) |
| CLT lower bound (Theta of zero-limit Moments, SP 1/sqrt(d) scores) | NEW: fluctuation MT; adversary O-2 (tp_calculator.md:83-104) lists only first-layer, fixed-depth, fresh readouts as proved |
| growing fan-in sums not Moments: softmax over keys at non-proportional T, causal prefix sums, top-k | NEW (scope (e).1, (e).3; FZ 2386 "ms >= H_T/T^2": log factors need exponents with log slack) |
| Borel feedback (non-PL with Moment) | OPEN (G5); non-PL with controlled exp (softmax normaliser) not covered |
| depth growth, batch growth, duration, weight decay equilibrium, crossover constants | NEW and not TP axes (adversary O-4, O-5); `DepthRay` only specific rays (FZ 2107-2158) |
| matrix reuse in NE x OR-top (Adam/Muon with tied/backward uses) | OPEN (G10, FZ 1064); Gaussian NETSOR-top covers reuse |
| non-entrywise optimizers beyond Muon (Shampoo, SOAP) | NEW (free probability, adversary O-7) |
| steady-state alignment (t -> infinity after N -> infinity) | NEW; `uniform_in_time` only a tiny model (FZ 1750-1762) |

## 7. Coverage of the 44 kinds (up to G and D; section 3 hypotheses; fixed T)
* FULLY (25): linear, act, add, bias, offset, scale, gain, lerp, mul, concat, reshape, expand, rope, zero, stop_gradient, stream, unfold, spatial_transform, spatial_pool, score_bias,
  norm, feature_reduce, contract, grouped, depth_stack. Caveats inside: rope is a deterministic orthogonal buffer (exponent-trivial, MT not needed); act needs the phi regime
  profile table (per phi: Taylor order, growth degree, phi(0), monotone envelope); norm needs eps~ regular (finite limit) or the boundary branches by homogeneity (not diagonal);
  expand/grouped backward with growing copy/group count needs the copies to be a proportional class (then it is a Moment).
* FIXED-ARITY ONLY (13): softmax, attend, sink_softmax, pool, shortconv, scan, mix, keymask (window/blocks), position_reduce, delta_rule, feature_softmax, sinkhorn, dropout (fixed rate).
  The characteristic regime (growing T, memory, taps, rows, rate r, joint growth with the logits' fan-in) is new mathematics.
* DEPTH-STRUCTURED (5): residual, hyper_residual, depth_push, depth_read, stream_map. At fixed L they are unrolled programs in the class; their rules are depth rules, uncovered.
* NOT (1): route (top-k selection with growing experts: ties decided by N^{-1/2} fluctuation, extreme values, order statistics; adversary O-2/O-3).
Counts (own): 25 + 13 + 5 + 1 = 44; covered in their characteristic regime: 25; at fixed arity: 38. Adversary.md:231-234 estimates 19 / 16 / 9 (covered / given inputs / not) counting regimes:
my 25 is larger because fixed-arity heads, taps, streams retype into the class and Dot/Stein replaces per-op alignment premises; my 19 "regime not covered" (13 + 5 + 1) is larger than its 9 because I do not count growth-regime kinds as covered.

## 8. Instantiations vs shipped rules (worked_derivations.md, hand derived there; compare)
**Linear.** Forward fresh sigma + fi/2 + x + k: agrees. Forward built sigma + fi - fo/2 + x + k: agrees (= operator norm with fo < fi; for fo >= fi built = fresh by
(fi-fo)^+, whereas the shipped table lists the same formula for any ratio: (inf) harmless if the solver takes the max). Own component (tied head): Dot, agrees (item 2 there).
Update: SGD gain fi (LLN) / fi/2 (CLT); the choice is Corollary D, not a premise: for the same-sample update the kernel is <x|x> > 0. Adam/sign gain fi - p/2 with P_eff: at fixed B the
exponent is fi (kernel psibar != 0); the P_eff reduction concerns positions/batch growth, not covered (new). Muon: (fi-fo)/2 agrees. Flag F1: backward of the INIT weights when the upstream
factor correlates with the forward product (after step 1) and fo/fi grows polynomially: Dot/Hat ratio ~ sqrt(fo/fi) x Stein coefficient, i.e. a coherent term larger than the CLT term; the
shipped init-backward is CLT over fo (worked #2, same suspicion); at init it vanishes by parity. UNVERIFIED; check with fo = N^{1+delta} fi at step 2.
**RMSNorm over a growing group.** m = avg x^2 (Moment, limit E(Z~^x)^2), y = g x / sqrt(m + eps). Rescale x~ = N^{-e}x, eps~ = eps N^{-2e}. Regular iff eps~ finite (e = e_eps/2: crossover:
Theta(1) mixture, exponent gain + min(0, e - e_eps/2) tropically) or by homogeneity at the two ends (eps~ -> 0: degree 0; eps~ -> inf: degree 1 / sqrt(eps)); here no diagonal problem
arises because the homogeneity class is exact. This reproduces both branches the shipped rule leaves "undetermined past the crossover" (norm.py:131-139, audit_A D5): shipped is weaker. Delta: Saturate(gain + dx - x, gain) = Taylor part
vs boundedness: derived. Backward g + gain - x: exact iff radial share cos^2 = E[Z^xZ^u]^2 / (E Z_x^2 E Z_u^2) < 1, a kernel fact (derived; shipped `BOUNDED_RADIAL_SHARE` stated). Equality cos^2 = 1 is
structural (u = lambda x as kets) or non-generic (N3/N4). Gain gradient: sum over positions P: fixed B only. Fixed-group norm (qk-norm over head_dim): E[1/m] problem (adversary O-8) is
outside; fixed group is a Nonlin with chi^2 law of the statistic, exact limits need quadrature (shipped refusal is the right call).
**Softmax attention (contract -> softmax -> attend).** d growing, T, H fixed: NETSOR+ exactly (worked (A)). Scores = Moment(q.*k)*d*factor: limit E Z^q Z^k = 0 for independent
projections, so U: rate Otilde(d^{-1/2}) (rate thm), E (Theta) needs the CLT: shipped "k_s + d/2" is the CLT statement; as theorem: U only (B4 holds only after the 1/d rescaling that
makes the limit 0 and keeps no divergent multiplier). After a step: delta s = Theta(1) by the kernel <dq|k> with dq = sum (dL/ds_t) k_t, so <dq|k_t'> = sum_t dL/ds_t Sigma_{tt'} and Sigma_tt > 0: LLN
derived, gives k_s = -d (1/d attention), agrees with tp5.md:46 as quoted there. Softmax (T fixed): smooth bounded map of T scalars, PL (class i): p = 1/T + O(s) uniform at s -> 0, delta
Delta s - t, backward g - t: derived; the shipped refusal of Delta s unbounded (D6) is looser than the theorem's saturation min(1, p Delta s). Attend: Nonlin over T value vectors and T scalars,
exact; beta (value Gram) is an input kernel from the input Gram D (derived from D by the recursion, not a stated premise). Backward contract/attend: shipped UPPER bounds (Cauchy-Schwarz; "measured
-0.45 vs -1/4" audit worked #6) vs exact at fixed T: the theorem is TIGHTER and predicts the exact value from the independence of dS from the keys at init (CLT) and kernel at step >= 1.
Row max for the self-diagonal (`CONTRACT_SELF_DIAGONAL`): at fixed T a constant, no tail; at growing T (softmax over proportional keys) Moment of exp needs controlled-class MT with Moment feedback (G5): open.
Disagreements: (D-a) CLT-level scores: engine states Theta, theorem gives only U (not a contradiction); (D-b) norm crossover/D5: engine weaker; (D-c) F1 above: engine possibly weaker; (D-d) H growing,
d fixed: theorem gives NO 1/d factor (no Moment over a growing axis for the scores), consistent with worked #2 / `_COMPLETEP_LITERAL_SCORE` (tests/references.py:196-204); the engine's choice is its own assumption.

## 9. Weakest hypothesis and a counterexample
Weakest: B4, "every scalar of the rescaled program converges a.s." (R-scalar). The TP4 route is explicitly "all theta's tend to 0 or 1" (tp4.md:235): convergence of every
rescaled scalar is the criterion, and it is exactly what fails when a zero-limit (CLT-level) Moment is later amplified. Likely failure mode: SP attention (scale 1/sqrt(d)) or any rule where
a score s = d^{-1/2} sum_c q_c k_c enters softmax: s_N => N(0, E q^2 E k^2) in distribution only; no a.s. limit, so P~ has a non-convergent scalar and MT (even `master_initial_in_probability`,
which needs theta -> c0 in probability, Master.lean:105-110) does not apply; the exponents (p = uniform + O(1) random) are still right in probability but with a RANDOM limit
(conditionally Gaussian kets). Fluctuation-driven alignment after training (step 2 of the attention scores, FZ 1873) is the same phenomenon: a scalar equal to N^{1/2} times a zero-limit
moment. Second most likely: G (genericity): analyticity of the limit kernels in the constants fails for non-analytic phi (relu has analytic kernel; sign/step at atoms does not) and for Q = sign
at atoms (gradient entries exactly 0 for relu nets; `adam_eps0_degenerate_no_limit`). Counterexample to the unconditional claim "Theta iff kernel nonzero" at eps~ = 0: tanh, loss gradient identity
with target 0, T = 1, Adam eps = 0: no limit (FZ 1649); every eps > 0 gives 0 (FZ 1650). Counterexample to monotone-only transfer: Nonlin exp(-x^2) (section 2).
What this theorem does NOT justify: running the shipped exponents on rays with transposes at unbalanced sizes (MT false there); using it for T-uniform ("all-t") claims; using the CLT scale as Theta.
