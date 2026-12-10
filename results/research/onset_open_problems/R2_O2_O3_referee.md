# R2 referee: W02 (O2) and W03 (O3)

Read: CLAUDE.md, spec `p450_followups_v2.md` (Task 5 items 2-5, §C), W02, W03, `P452_referee_T1.md`, `P452_referee_T3.md`,
dichotomy RESULT.md (grep only), engine `assumptions.py` (`DECAYED_UPDATE_OPERATOR`, `DECAY_EQUILIBRIUM`), `torch_optim.py`
(decay = theta(1 - lr wd) before the step), `primitives/base.py` (`Rescaling.degrees`). Nothing run. Every check below is by hand;
exact values are shown where a number is claimed. Verdicts: CONFIRMED / CONFIRMED WITH GAP / WRONG / UNCHECKABLE.

## 0. Verdict table

### W02 (O2)

| Claim | Verdict | Note |
|---|---|---|
| Lemma E3: phi = <chi0,z> + Var_U(z) + mu3/2 + O(4) | CONFIRMED | a = Pz, q = mean a^2: <p - 1/V, z> = mean(a^2) + mean((a^2-q)a)/2 + m mean(a^2-q)/2 = q + mu3/2. V = 2: d sigma(d) = d/2 + d^2/4 - d^4/48, Var_U = d^2/4, mu3 = 0 |
| Thm 1: lambda2 = <chi0,w2> + Var_U(w) | CONFIRMED | Spec's phi has Var_U coefficient 1 |
| lambda2 = [L]_2 + 1/2 Var_U(w) (the factor 1/2) | CONFIRMED | l(z) - log V = (m - z_l) + log(1 + q/2 + ..) = <chi0,z> + q/2 + O(3). Loss carries 1/2, phi carries 1: both consistent; [L]_2 = <chi0,w2> + Var/2, so lambda2 = [L]_2 + Var/2 |
| Cor 1a | CONFIRMED | trivial from the line above |
| Thm 2 (V = 2: s = d sigma(d), c = d1/2, Pw = 0 iff d1 = 0) | CONFIRMED | sigma > 0 so s = 0 iff d = 0; first nonzero margin coefficient d_m gives s ~ d_m t^m/2 |
| Thm 3 (class R jets, SGD +- HB, k, FB) | CONFIRMED | C_{k-1,m} = sum_{i=m}^{k-1} beta^{i-m} is the heavy-ball displacement weight; chi = chi0 + Pz/V + O(2); k = 3 fixed batch: w3 = (2+beta)w, w2 = eta^2 P K^2 chi0 / V (beta-free) |
| Sign / Lion k = 2, 3 | CONFIRMED | DF[delta] = sqrt(2/pi) kappa/N from F = sqrt(2/pi) Ka/sqrt(a'Ka); Lion argument (c1+c2)(g + r t gamma). Prop 2.2 numerics (-1/pi) not re-derived: K of Prop 2.2 not in W02 (UNCHECKABLE here, matches referee T1's Ka = (0,3/8,3/8)) |
| Prop 4 (Adam k = 3, no 2nd-order jet) | CONFIRMED WITH GAP | Re-derived: Q = sign(g1) h(g2/g1), h'(1) = a2 - b2 = (b2-b1)/((1+b1)(1+b2)) (betas) ; E[Y gamma / |g|] = kappa * 2 p_g(0) log(1/t) + O(1), 2 p_g(0) = sqrt(2/pi)/N; z2 = 2tw - t^2 eta h'(1) sqrt(2/pi)(kappa/N) log(1/t) + O(t^2); consistent with T3 Rem 3.6 (kappa = 0 there). Gap: only at relative eps = 0; see M6. (b) "smooth" should be C^1 (d^2 Q ~ 1/r^2 in R^2 is log-divergent); C^1 suffices for w2 |
| Spec's "Adam: Theta(t^2)" corrected | CONFIRMED | Theta(t^2) only for proportional gradients (kappa = 0) at eps = 0 |
| Thm 5 (k = 2 exact criterion, alive iff Pw != 0) | CONFIRMED | zero-init readout freezes features at step 1; s = phi(tw) exactly; (d) Sum_v w_v = 0 for SGD/Muon (1'chi0 = 0, 1'U = 0 for polar), sign-type w_v = n_v/N_v, Sum n_v = 0 => alpha Sum N_v = 0. One-hot: w = eta(h - (N/V)1), c = eta(N/V - h_l); V = 3, h = (1,0,2), l = 1, N = 3: c = 0, Var_U(h) = 2/3 > 0 alive |
| Thm 6 (V = 2 SGD k = 3, tanh criterion) | CONFIRMED | m' = m + 2 tau K^e sigma(-m); 2 sigma(-m) = 1 - tanh(m/2); m2 = 2 tau b - tau K^e tanh(tau b/2); poles pi i/(2 beta) argument sound (smallest modulus is unique to beta_max). Even powers only when b_u = 0, so level 3 = 0 |
| Ex A (s_{u,3} = -t^4/32 + O(t^6)) | CONFIRMED | Norms 1/16+9/16+6/16 = 1 = 9/16+1/16+6/16. X = (0,2,0), b = (0,3/2,3/2,1/2,1/2), K_u = (1,1/4,1/4,-3/4,-3/4); (Kb)_u = 3/4 - 3/4 = 0; m_u = -tau[ (1/2)tanh(3tau/4) - (3/2)tanh(tau/4) ]; cubic: (1/2)(-(27/64)/3) + (3/2)(1/64)/3 = -9/128 + 1/128 = -1/16, so m = tau^4/16, s = -m sigma(-m) = -tau^4/32. Slip: W02's "t^2 coefficient -(1/2)(Kb)_u" is the coefficient of m; of s it is +(1/4)(Kb)_u |
| Ex B (exact dead) | CONFIRMED | Y_u - Y_p - Y_q = (1 - 1/2 - 1/2, -sqrt3/2 + sqrt3/2, 0) = 0, K(.,r) = 0 |
| Ex C (-8/3 vs 8/3) | CONFIRMED | all exact values re-derived: w = (0,1,-1), c = 0, w_p = (-4, 106/13, -54/13), K(u,.).w = (-8, 225/13, -121/13), w2 = (8/3,-75/13,121/39), <chi0,w2> = (-208-225+121)/117 = -312/117 = -8/3, Var_U(2w) = 8/3, lambda2 = 0; r = 621/660 = 207/220 >= -1/12 so Gram PSD; [L]_2 = -4/3 |
| Thm 7 (Fubini over eta) and its repair | CONFIRMED WITH GAP | restrict to a bounded box (Lebesgue measure of the orthant is infinite) |
| Thm D (analytic in tau: s == 0 or isolated zeros) | CONFIRMED | |
| Thm 9 / Cert Z | CONFIRMED WITH GAP | M7 |
| Cor 8 (FB analytic) | CONFIRMED | jointly analytic s(t;delta) not identically 0 => for a.e. delta s(.;delta) not identically 0 |
| Route 2 structure (3.9) | CONFIRMED | Taylor split; sign-type zero-init: dU = O(t), R1 dy = O(t^2) (level 2), SGD O(t^3) |
| Engine certificate L2-witness (OR of two enclosures) | CONFIRMED | if c != 0 alive; if c = 0 then lambda2 decides; OR is sound; premise SECOND_ORDER_JET stated |

### W03 (O3)

| Claim | Verdict | Note |
|---|---|---|
| Lemma 0 (theta_{k-1} = a^{k-1} theta0 + H) | CONFIRMED | induction, and H/t -> D* |
| Thm D1 (decay invisible to c_u, untied independent zero-mean readout) | CONFIRMED WITH GAP | Key step re-derived: z(theta~) - z0 = R0 (a_R^{k-1} y~ - y0)/n, y~ independent of R0, variance sigma^2 rms^2/n, so O_P(t n^{-1/2}). Needs no symmetry. Gap: the second bracket reuses T1c Lemmas 1.2-1.4 at the rescaled base point theta~ with extra scalars a_p(t): not refereed (M5). Weaker label is CONDITIONAL, not PROVED |
| Prop D1' / C1 (tied: d phi = -gamma (phi + Var_p)(z0)) | CONFIRMED | grad phi_j = chi_j + p_j(z_j - E_p z); <grad phi, z> = phi + Var_p. V = 2, z0 = (b,-b), s = p1: phi = -2b(1-s), Var_p = 4 b^2 s(1-s), d phi = 2 gamma b (1-s)(1 - 2bs) |
| D1'(c) zero-init: y1 = y0 iff Sum d_p log a_p = 0 | WRONG | M2. Normaliser removes any positive scalar |
| C2 (rho2 = -sqrt(2/pi)(1+a)/sqrt(2(1+a^2))) | CONFIRMED | Cov(y0,y1) = (1+a)/sqrt(2(1+a^2)); r = 1 - eps^2/8 (eps = 1-a): sqrt(1+u) with u = -eps + eps^2/2 gives 1 - eps/2 + eps^2/8, so r = 1 - eps^2/8 + O(eps^3); rms(y1 - y0)^2 = 2(1-r) = eps^2/4 |
| C3 (rho2 = -lam sigma_h / sqrt(pi(‖x‖1^2 + lam^2 sigma_h^2))) | CONFIRMED | S/t -> -eta lam E relu(Z) = -eta lam sigma_h/sqrt(2 pi); rms(Dphi)/t = eta sqrt((‖x‖1^2 + lam^2 sigma_h^2)/2) (cross term E s = 0, P(h>0) = 1/2). Ratio: sqrt(2)/sqrt(2 pi) = 1/sqrt(pi). Stein: E[phi'(Z)Z] = 0 for odd phi, so tanh keeps zero. Needs R0 symmetric (E s = 0), see M1 |
| C4 (rho_tot^2 = (g^2 + tau^2)/(g^2 n + tau^2)) | CONFIRMED | ‖W0 v‖^2 = n, ‖H‖_F = tau, ‖Hx‖ = tau sqrt(n) (x = v), ‖x‖ = sqrt(n) |
| Lemma P (parity) | CONFIRMED WITH GAP | M1: (P1) symmetric is necessary, not [conv] |
| Thm D2 (parity selection, degree <= 2 polynomial) | CONFIRMED WITH GAP | parity algebra re-derived: only equal-parity products survive; self-sum E[U^2] + E[Delta^2]. Gap M1 |
| D2(4) Euler: Delta_Y = -(Sum gamma_p d_p) Y0 | CONFIRMED WITH GAP | only for Y multi-homogeneous in the decayed tensors (M3) |
| Thm D3 (descent, history, c_k unchanged) | CONFIRMED WITH GAP | Xi_R = <chi0, z0> = O(n^{-1/2}); upstream Xi_p variance sigma^2 ‖Theta_p y‖^2/n^2. Conditional on T1c lemmas (M5) |
| Engine consequences 1, 2, 4 | CONFIRMED | conservative; 2 matches Lemma 0 and C4 |
| Engine consequence 3 (decay_tangent decider) | WRONG as stated | M3 |
| Engine consequence 5 | CONFIRMED WITH GAP | M4 |

## 1. MUST-FIX (each with the corrected statement)

**M1 (W03 Lemma P, D2, C3, consequences 4-5): the readout law must be symmetric, not only zero-mean.** W03 calls symmetry
[conv] because "the skewed path does not survive the CLT". There is no CLT over v: V is fixed, and dy_i = sum_v chi0_v R_{v,i} is a
fixed-V sum per coordinate i. Witness (V = 3, label 1, chi0 = (-2/3, 1/3, 1/3)): R iid on {2 w.p. 1/3, -1 w.p. 2/3} (mean 0); T = R2 + R3 - 2 R1 = 3 dy has
P(T > 0) = 10/27, P(T < 0) = 8/27, P(T = 0) = 9/27, so E sign(dy) = 2/27 != 0. Then a sign-type step has E s != 0 and the C2 mean-type zero
fails already without decay. Correct statement: **Thm D1 and D3 need only R0 independent, zero mean, finite variance; Lemma P, D2 and every
"parity-zero" decision need the law of R0 invariant under R -> -R (and an odd map Phi).** The engine's init spec must check symmetry
before it reads a parity zero (the original spec item 3 already says "symmetric").

**M2 (W03 D1'(c), Q1 summary): normaliser invariance is not Sum d_p log a_p = 0.** RMSNorm(c x) = RMSNorm(x) for every c > 0. Correct:
"y1 = y0 exactly iff the pre-norm stack is multi-homogeneous in the decayed tensors, x(a . theta) = (Prod a_p^{d_p}) x(theta), for any degrees d_p
(not only degree 0); a residual or bias branch with a different multi-degree breaks it (C2: e undecayed degree 0, b degree 1)." C2's own computation is right.

**M3 (W03 consequence 3, `DECAY_FREE`): the two deciders are unsound as worded.**
(A) "no decayed tensor upstream of f" is right for a forward factor only. For a backward factor dy_f the dependency set is every tensor between f and the loss
and all their forward inputs (e.g. a decayed readout R scales dy: Delta_dy = -gamma_R dy). Use the factor's dependency cone, not graph-upstream.
(B) Euler degree is defined only when the composite is multi-homogeneous in each decayed tensor (`Rescaling.degrees` is per op, with ties for sums; a sum of
branches with different multi-degrees has none). Rule: **decay_tangent(f) = 0 iff every decayed tensor in f's cone either is absent or f is multi-homogeneous of degree exactly 0 in it;
a sum that mixes degrees in a decayed tensor refuses, it is not "degree 0".** Per-tensor d_p = 0 is the right form (degrees can be negative, e.g. Div, so
Sum gamma_p d_p = 0 can cancel at one base decay; W03's "d_p >= 0" aside must go).

**M4 (W03 consequence 5, `DECAY_TANGENT` premise): the nonzero statement is mis-stated.** For parities p1 != p2 the no-decay term E[U1 U2] is 0 by parity, so
N(gamma) = gamma . l (linear) and "certified nonzero when N^upd != 0 and gamma small" is vacuous there; for p1 = p2 N = N^upd + N^quad(gamma), nonzero for gamma small only with an explicit bound.
Corrected premise: "N(gamma) is the stated polynomial (parity-selected); the engine assumes it is not identically zero and that the base gamma is not on its zero set; for p1 = p2 with N^upd != 0 a certified
bound on gamma discharges the second part." A user-chosen base decay is not a random point, so "a.e." must be worded as an assumption, as W02 caveat (iii) already does for eta.

**M5 (W03 Q1/D1/D3 labels): downgrade PROVED to CONFIRMED, CONDITIONAL on tangent continuity at the rescaled base point.** The statement used is: the quotient program of T1c Lemma 1.2,
evaluated at theta~ = a^{k-1} theta0, has the same limit tangent as at theta0 as a(t) -> 1. T1c's lemmas are refereed at theta0 only; the extension with scalars a_p is not. Either prove it
(it follows if the T1c limit program is continuous in its input scalars: state which lemma gives this) or label D1, D3, D2(1) "CONDITIONAL on tangent continuity in a_p".

**M6 (W02 Prop 4, table, spec §6 text): scope the log to relative eps = 0.** Prop 4 is proved for bias-corrected Adam at eps~ = 0, class R, fixed batch (degenerate history). W02 [N] notes
that at fixed relative eps~ > 0 Q_eps has a finite derivative at t = 0 (|dQ_eps/dt| is bounded, no 1/|g|), so w2 exists and depends on eps~ (log(1/eps~) as eps~ -> 0): a base constant the engine does
not derive. Corrected statements: (i) table "Adam at k = 3 REFUTED as a jet" -> "at eps~ = 0 and a degenerate history"; (ii) spec item 2 -> "Adam: Theta(t^2) for proportional gradients; at eps~ = 0 and
non-proportional history t^2 log(1/t) (W02 Prop 4); at eps~ > 0 a jet whose w2 depends on eps~: undetermined"; (iii) the engine's `SECOND_ORDER_JET` is stated false only when the optimiser descriptor has eps~ = 0, and a declared eps~ > 0
leaves lambda2 undetermined at c = 0 (c != 0 still certifies).

**M7 (W02 Thm 9 / Cert Z): three scopes missing.** Corrected statement: *In class R (only the readout carries gradient; features frozen) with features jointly Gaussian, let A contain x with (i') the features of A independent of the
features outside A, i.e. K(w',w) = 0 for w' in A, w not in A (independence needs joint Gaussianity for sign / Adam / Lion / Muon; for SGD zero covariance suffices) and (ii) Sum_{w in A cap B_m} chi0_w Y_w = 0 in L^2 for every batch m. Then
z_{w'}(theta_j) = 0 for every w' in A, every j and t, for THIS realised batch pattern.* It is a statement about the realised pattern: (ii) is a linear dependence among features, a data event for atomless
features (probability 0) and an atom event for one-hot data. It supports "K_{S_u} = empty" for the pattern only, and "for nu-a.e. delta" only where (i'),(ii) follow from the graph or token structure (repeated tokens with
balanced label histogram), never from a coincidence; under FB it holds for those draws. State class R as a premise the engine verifies (no tensor upstream of the readout trains, or all upstream gradients vanish exactly).

**M8 (W02 §5 vs W03 D1): lambda2 under weight decay.** W02 excludes decay ([N] in class R, correct): with a zero-init readout and decay, y1 = y(a theta0_hid) != y0 gives z1 = t w + t^2 w2^dil with
<chi0, w2^dil> of the order of Var_U(w) (W03 §6.3 leaves it open). Corrected engine rule: **c_u != 0 certifies under decay by W03 D1 (untied independent zero-mean readout); the level-2 certificate lambda2 is emitted only
with no decay on any tensor in z's cone; with decay and c_u = 0 the cell is undetermined (stated).** Add this to the O2 line of the spec so the two results are not read as composing.

## 2. SHOULD-FIX

1. Ex A: change "t^2 coefficient -(1/2)(Kb)_u" to "the t^2 coefficient of m is -(1/2)(Kb)_u eta^2, of s it is +(1/4)(Kb)_u eta^2".
2. Prop 4(b): "Q(g1, g2(t)) is smooth" -> "E[Y Q] is C^1 in t (dQ ~ 1/r is integrable in R^2); that gives w2". The FB Adam w2 is not computed; the table already says OPEN, keep it.
3. Thm 7: fix a bounded box for eta before integrating; the orthant has infinite measure.
4. Thm 5(d) Muon: state the used fact 1'U = 0 (1'G = 0 since 1'chi0 = 0, polar U = G (G'G)^{-1/2}).
5. W03: `torch_optim.py` docstring calls the decay "coupled" while it is the AdamW `theta(1 - lr wd)` form; W03 treats it as decoupled (correct, 1 - lr wd before the step). Reword the docstring or W03's "coupled L2" heading so the two names do not collide.
6. W03 §0 "equal in operator norm": rests on ‖W0‖_op -> 2 sigma (Gaussian) and the engine's own `DECAYED_UPDATE_OPERATOR` says a spectrally coherent W adds ~sqrt(n) and depth adds ~sqrt(L). Say "worst case studied: e_p = 0; coherent W is outside".
7. W03 C3: state which engine sums are mean-type (partner = the constant vector, or any partner with nonzero limit mean) so the revocation (consequence 4) is attached to a sum class, not to the example.
8. W02 Cor 8 and Thm 7 rest on analytic features (explicit K); name that as the hypothesis wherever "a.e. delta" appears, and on (AN) for deep nets (T3 ref Thm 3.4: proved only for the frozen-first-layer class).
9. Prop 2.2 numbers (-1/pi, -3/16) use K from P452 T1 that W02 does not restate; add K so the check is self-contained.

## 3. Engine-consequence audit

- No K_S = empty from a data event or a vanishing jet: W02 §5.3 is right (lambda2 = 0, Pw = 0, zero level, no symmetry found => undetermined; Ex A and Ex C are the witnesses). The only empty-set source, Cert Z, is exact in class R but is a realised-pattern statement (M7).
- No "k in K_S" without a certificate: L2-witness (enclosure of <chi0,w> or lambda2) and the witness-evaluation for class R SGD are sound given class R; the Adam Lambda route is sound at eps~ = 0 (M6) because t^2 log(1/t) dominates O(t^2). All three need class R or a computed w2: for a general network w2 is unavailable (self-curvature), so lambda2 is certifiable only in class R and at k = 2 for a zero-init readout (where w2 = 0 and the criterion is Pw != 0).
- W03: removing `DECAY_DESCENT` for c_u on untied readouts is sound (D1, subject to M5); revoking zero certificates through a decayed factor is correct (C3); `DECAY_FREE` as written is not (M3). Tied embeddings: the engine must not read the no-decay c_u (C1); level 0 is unchanged.

## 4. Unrefereed inputs behind overclaims

- W03 D1, D2(1), D3: T1c Lemmas 1.2-1.4 at a rescaled base point with scalars a_p (M5). T1c lemmas themselves were taken as refereed by referee T1, not re-proved.
- W03 Lemma P with non-Gaussian hidden init: "fresh Gaussians of backward W0' instructions" is a Gaussian-init statement; for other hidden inits state it conditional on the TP rule for those inits.
- W02 §4 (iv) dichotomy Thm B ("CORRECT WITH GAPS", RESULT.md W9) and its jet certificate are used only as a statement of what is usable; no W02 result depends on Thm B itself.
- W02 FB results (Thm 3 FB, Cor 8) and W03 D3(c) rely on T3 Thm 3.1, referee-confirmed only at B = 1 and under (AN) for deep nets.
- T3 referee scope note (AdamW decay O(t), release optimiser needs D* - lambda(k-1) W0) is the premise W03 answers; consistent with Lemma 0.

## 5. Best statements for the final RESULT.md

**O2-1 (level 2).** For the per-position sum S_u = phi(z_u) at a final RMSNorm (exact, P452 T1 C1), if z_{u,k-1}(t) = t w + t^2 w2 + o(t^2) then s(t) = t c + t^2 lambda2 + o(t^2), c = <chi0,w>,
lambda2 = <chi0,w2> + Var_U(w) = [L]_2 + (1/2) Var_U(w), Var_U(w) = |Pw|^2/V. Lemma: phi(z) = <chi0,z> + Var_U(z) + (1/2) mean((Pz)^3) + O(|z|^4).
**O2-2 (class R, SGD +- heavy ball, any k, fixed batch or FB, no decay).** w and w2 are the closed forms of W02 Thm 3 (k = 3, fixed batch: w3 = (2+beta)w, <chi0,w2> = eta^2/V Sum K(x,w')K(w',w'')Gamma_{xw''}).
Sign / Lion k = 2, 3: w2 from DF[delta] (Theta_x, r Theta_x). Adam k = 3 at eps~ = 0, degenerate history: s = 2tc + t^2 log(1/t) h'(1) Theta_x + O(t^2) (no jet); at eps~ > 0 a jet with an eps~-dependent w2.
**O2-3 (k = 2, zero-init readout, any upstream, no decay).** s(t) = phi(t w) exactly; with c = 0, 2 in K_S iff Pw != 0; for V = 2 this is w != 0.
**O2-4 (exact decision, V = 2, SGD, k = 3, class R).** m2 = 2 tau b - tau K^e tanh(tau b/2); s_{u,3} == 0 iff b_u = 0 and A_beta = 0 for all beta > 0; otherwise 3 in K_S for t small.
**O2-5 (no finite level decides).** Ex A (level 2 and 3 vanish, s = -t^4/32 + O(t^6), V = 2); Ex C (lambda2 = 0 with Pw != 0 and w != 0, V = 3: <chi0,w2> = -8/3, Var_U(2w) = 8/3); Ex B (exact dead).
Hence: lambda2 != 0 certifies "alive"; lambda2 = 0 decides nothing; "empty" only from an exact identity (Cert Z, M7 scope).
**O3-1.** AdamW: theta_{k-1} = a^{k-1} theta0 + H, a = 1 - t eta lam, H/t -> D*, so the first-order direction is D* - (k-1) eta lam theta0.
For an untied readout with iid zero-mean finite-variance init independent of all else (V fixed, logits consumed only by the loss), the decay tangent of z_u is O_P(t n^{-1/2}): c_u, D, C_{k-1} and the criterion c_u != 0
are those of the no-decay theory (conditional on tangent continuity in a_p, M5). No premise on the 5c head. Tied embedding, single-token context: c_1 gains -gamma_E (phi + Var_p)(z0) (C1); general tied context undetermined.
**O3-2.** Trained part of a matrix = W_{k-1} - (1 - lr wd)^{k-1} W0; the total change reads as unaligned (rho_tot^2 = (g^2 + tau^2)/(g^2 n + tau^2), C4).
**O3-3.** Zero certificates through a decayed factor are revoked (C3: relu mean-type rho2 = -lam sigma_h/sqrt(pi(‖x‖1^2 + lam^2 sigma_h^2)) != 0; tanh keeps 0) when the factor's dependency cone contains a decayed tensor of nonzero multi-degree
(M3); parity selection needs a symmetric readout law (M1). Sums with forward trained parts: first-order numerator a polynomial of degree <= 2 in the base decays (M4); self-sums cannot cancel.
**O3-4.** y1 != y0 under decay unless the pre-norm stack is multi-homogeneous in the decayed tensors (M2); then 2 in K_S for t < t0 (C2: rho2 = -sqrt(2/pi)(1+a)/sqrt(2(1+a^2))).
**Open.** lambda2 under decay (M8); a.e.-in-delta for the corrected numerator; Muon w2; sign-type k >= 4; beta1 = beta2 Adam; Prop 4 at eps~ > 0.
