# Referee report: EXCHANGE_EPS.md (round 3, target 1)

Refereed 2026-11-22, independently of the author. Repo read at HEAD 627b324 (the document says b19bc5b; every cited
line still matches). Nothing in the repo was edited; no pytest, no Lean. Scripts and outputs of this report:
this folder (`c1.py`, `mc.py`, `net.py`, `net2.py`, `net3.py`, `cs.py`; copies of the author's `rec_eps.py`,
`verify_bounds.py`, `verify_upper.py` rerun here).

## Verdict

**The mathematics is correct.** I re-derived every lemma and theorem by hand and found no wrong step. Lemma OUT,
the eps-recursion, Lemma C_eps, T1, Lemmas 1e-4, Theorem A_eps, S_eps, D_eps, T2, OUT-SGN and T3 all hold as
proved. Three statements need tightening (must-fix, all wording or hypotheses, no proof changes). The headline of
Corollary W is the only overclaim.

## MUST-FIX

**M1. T1's loss hypothesis is stated three different ways** (section 0 row T1; section 2.1; section 8 row "loss").
- Section 0 and the theorem say "l' continuous at 0". Section 2.1 adds l'(0, y) != 0. Section 8 says "chi = 0
  allowed" for T1.
- The recursion 3.1 is written in eps = epshat/|chi| and s = sgn chi. At l'(0, y) = 0 neither has a limit.
- Corrected statement: T1 holds for l'(., y) continuous at 0 **and l'(0, y) != 0**. Then on Omega_0, f_0 -> 0,
  chi^n -> l'(0, y), eps_i^n -> epshat_i/|l'(0, y)| and s^n = s eventually. This is what the proof uses, and it is
  not circular: the time-0 coupling does not involve the step.
- The case l'(0, y) = 0 is covered only by T2's form q(chi^n a_i b_j/epshat). There |q| <= |chi^n||a_i b_j|/epshat,
  so the outer terms vanish in ||.||_n and the limit is the no-step recursion. Say so, and move "chi = 0 allowed"
  to T2.

**M2. Corollary W and row W: "the instability of the rho = 0 end is cured exactly when ..." is overclaimed as a
headline.** What is proved is a two-sided bound on the step-one coherent displacement of the recursion.
- Hypotheses the headline drops: T = 1, B = 1, probe = train, frozen embedding and read, width first at fixed L,
  eta2 > 0 (lower bound), a <= a_max (both constants), E1 and E2 of the same order (upper bound).
- The last holds automatically on the engine path, because both groups share one epshat. It should still be in
  the statement.
- Round 2's open item was growth at T = 2, 5, 20. Nothing here bears on it.
- Corrected statement: "For the T = 1, B = 1 recursion with eta2 > 0, a <= a_max and E1, E2 of common order E:
  ||c sum_l D_l|| = Theta(c L/(1 + E)). At c = c0 L^-1/2 the step-one displacement is bounded in L iff E >~ sqrt L."
  Label: PROVED (recursion); T >= 2 OPEN.
- With eta2 = 0 and eta1 > 0 there is no lower bound, as in round 1.

**M3. 7.4(d), the counterexample, is false as worded for the exact sign with a general loss.**
- "h^1 = h^2, chi_2 = -chi_1: G1 = G2 = 0 at every n" needs chi_2^n = -chi_1^n exactly at finite n. That holds for
  losses with l_2' = -l_1' identically (the linear losses of `net_eps.py`).
- It fails for MSE with labels +-y: chi_1^n + chi_2^n = 2 f_0 != 0. At eps = 0 the step is then a full rank-one
  sign step, sgn(f_0) sgn(a) sgn(b)^T, and rho_1 does not tend to 0.
- Corrected statement: (i) eps > 0, any losses with limit derivatives chi_2 = -chi_1 on identical inputs: by T2
  the limit is the no-step recursion, so rho_1 -> 0. (ii) eps = 0: only for losses that cancel exactly at every n.
- The conclusion "no floor uniform over batches" stands for eps > 0.

## SHOULD-FIX

1. **Non-uniformity in c (Theorem A_eps (b)).** "It is NOT uniform in c at fixed eps2 as a -> infinity" is proved
   only of the floor formula. That the true rho_1 tends to 0 is not proved: D_eps carries e^{2a}. It is true
   numerically (`cs.py`, L = 8, e = 1, eta = (.5, .7)): rho_1 = .068, .039, .011, .0013, .0001 at c = .5, 2, 8, 32,
   128, against .183 -> .130 at e = 0. Label that sentence NUMERICAL.
2. **Section 1 item 4, "the shipped step is sign-like to ~10 digits".** True for step one at the repo's
   `DEFAULT_EPS`, c_base = 1, chi = l'(0, y) = O(1). `param_groups` has no default base eps, and at later steps
   chi shrinks on fitted examples. Scope the sentence to step one.
3. **T2 / T3 and the Lean route.** EX.2.1b's identification of `limLaw` with the Z rules used nonzero pivots.
   T2 allows repeated inputs, where the Gram C is singular. Via TP III's text the statement is fine: plain NETSOR⊤
   needs no rank assumption (`tp3.md:136`, rank stability is a theorem there), and the repo's recorded NoRS gap
   concerns ⁺ programs only. Via the Lean theorem, "the Z's of P_B" should read "`limLaw` of P_B"; its equality with
   the pseudo-inverse form (ZD) at zero pivots is not written anywhere. Add it to the on-paper list.
4. **No numerics test 7.1's Z-system** (said in section 9). [B] tests Lemma OUT only. The row
   chi = (1, -.8, .6, -1.2) has a 7% relative gap at n = 4000 at both e; it is decreasing but far from converged.
5. **[G], "depth-free eps: saturating".** drift^2 still rises 18% from L = 64 to 128. Boundedness is D_eps, not
   the table. At these parameters the proved window for drift^2 is roughly [0.002, 50]. Say "bounded (D_eps);
   numerically still rising slowly at L = 128".
6. **`verify_bounds.py` prints "exact-sign bound, NOT claimed at eps>0"** for the diagonal lower bound
   sigma1^2 sigma2^2/(4 pi), which Lemma 3e does claim, and correctly proves, at eps > 0. Fix the print.
7. **Lemma 4 states r in [0, 1)**; note r_{ll'} < 1 needs c > 0 (assumed).
8. **D_eps proof:** p|nu_l| <= (1/2) E[|uhat||f(|uhat|)|]. The stated bound without the 1/2 is true but loose.
9. **Citations:** `calculus.py:1258-1261` should be `:1263` (`moment: SecondMoment = SecondMoment.ENTRY`).
   `deep.txt:3908-3916` is the Beta = 1/2 preset (branch and gradient L^-3/4). It shows that eps copies the
   gradient, not the INDEPENDENT end; the L^-1/2 claim rests on the derive call, which I reproduced.

## VERIFIED (and how)

**1. Engine facts.**
- Read the cited lines of `calculus.py`, `torch_optim.py`, `torch_bridge.py`, `parameterization.py`,
  `claims/calculus.py`, `assumptions.py`.
- Step one: `Elementwise().execute` on a random gradient with empty state equals g/(|g| + eps) to 2e-16 for
  betas (0.9, 0.99), (0, 0.5), (0.5, 0) and eps 1e-12, 1e-3, 1 (`c1.py`). So eps is outside the root, bias
  correction is on both moments, and the betas are irrelevant at T = 1.
- Exponents: `derive_for(prenorm_mlp_stack(), ADAM, Assumptions(depth_coherence=...))` then `parameterize` gives,
  ALIGNED: W_a, W_b init n^-1/2, lr n^-1, eps L^-1 n^-1, res L^-1; INDEPENDENT: eps L^-1/2 n^-1, res L^-1/2;
  W_e eps n^-1, W_out eps 1. As claimed.
- `DEFAULT_EPS = 1e-12` (`torch_optim.py:39`). The map (1.1) and the formula for e_l recomputed: e_l =
  base_eps sqrt(n0 q_{l+1})/(c_base |chi| sigma1). Width-free exactly; depth-free up to sqrt(q_{l+1}/q0) in
  [1, sqrt(1 + a)], because eps and the branch factor carry the same L exponent at both ends.
- Rendered values (1.25e-13, 6.25e-14) are consistent with the exponents. TP IVb and TP VI quotes checked against
  `docs/papers/tp4b.md:75,142` and `tp6.md:147,161`.

**2. Lemma OUT.** Correct and deterministic.
- Assumed: bounded second-moment averages of U and W (H1), and convergence of (1/n) sum_j Q(u, W_j) for countably
  many fixed u (H2). The second is a test of W alone. No independence of U and W is used anywhere.
- The diagonal term j = i is harmless: the bound is uniform over |u| <= rho, and rows outside the ball are counted
  by Markov.
- In the applications: (H1) holds because ||v||_n = ||v^1||_n = 1 and the coupled norms converge. (H2) holds by MT
  on the ideal arrays for rational u, then is moved to the network arrays by Q's Lipschitz bound in w.
- F = Psi is an n-independent bounded Lipschitz function, so P_eps stays a parameterless NETSOR⊤ program.
- Relation to `Outer.outer_lln` (`formal/.../Outer/Basic.lean:160`, read): accurate. Lean has the same net plus
  tail argument (`ms_bound`), with rows and columns from one array, in probability, class `Regular` = (Q1), (Q2)
  plus pseudo-Lipschitz in w.

**3. T1.**
- Recursion 3.1 re-derived from (N2e), (N3e). For W1: a = b_l, b = v_l, read against v_l^1, so Psi1_l(u) =
  E[q(u Z^v/eps1) V_l] = omega_l T(u/eps1). The D_k drop out because they are odd in a symmetric variable and
  independent of Z^{v_l}. For W2: a = delta_{l+1}, b = x_l, read against x_l^1.
- chi and c sit inside eps = epshat/|chi| exactly as in (1.1).
- mu_l re-derived: Cov(betahat_l, delta_{k+1}) = (c/s°_l) gamma^2 p_{l+1}, Gaussian regression for an odd Phi,
  division by sigma2^2 p_{l+1}/2. nu_l and the Gram follow as in round 2.
- Coupling: the step is Lipschitz in the pre-step vectors, constants 1/eps_i. Lemma OUT plus that bound replaces
  Lemma SGN. (R4) is used for 1{z_l > 0} at time 0 only.
- 3.3(a), the iterated limits in eps: correct. 3.3(b): correct.
- Independent numerics. My own particle implementation of 3.1 (`mc.py`, 4e5 particles, mu_l computed directly
  as E[betahat_l V_l]/E b^2, not from the closed form) agrees with `rec_eps.py` at e = .01, 1, 10: rho_1
  .1394/.1408 against .1406, .0523/.0540 against .0534, .0031/.0045 against .0037; mu_l and nu_l to 3e-3.
- Network reruns (`net3.py`, L = 4, e = 1): n = 1500, 24 seeds: rho_1 = .0528 +- .0020, makeup^2 = 1.61 +- .02,
  <r, sum U> = -.508 +- .005; n = 3000, 16 seeds: .0550 +- .0021, 1.586 +- .017, -.522 +- .006 (standard errors).
  Recursion: .0534, 1.576, -.514.

**4. Theorem A_eps.**
- Lemma 1e: the induction goes through with T. f(u) = mu_l u - eta1 omega_l T(u/eps1) is odd and <= 0 on u > 0;
  symmetrising uhat gives nu_l <= 0. Psi2_l is odd, nondecreasing, and has the sign of d.
- Lemma 2e: Jensen over the sign of uhat removes f; the conditional bound on E[relu(Zhat1) | zeta] holds for every
  omega in [0, 1]; q(tx) >= q(t) min(x, 1) holds.
- Constants recomputed (`c1.py`): k0 = 0.086121, P1 = 0.682689, (sqrt2/3) k0^2 P1^2 = 1.6295e-3,
  2 k0 P1/3 = 0.039196. The pair sum: sum_{l != l'} r_{ll'} / (sqrt2 L(L-1)/3) >= 1.41 for L = 2..1000.
- Lemma 4 is the right lemma and is proved: the tanh identity needs only odd functions that are >= 0 on (0, inf),
  not monotonicity. The Mehler step gives c_1 = E[m(X) X] = P1.
- Lemma 3e and C_d recomputed.
- Floor against the recursion (`net.py`): (L, c, e, sigma) = (4, .5, 1, (1.2, 1.3)): floor 1.28e-5, rho_1 = .0534.
  (16, .25, 1, (1, 1)): 1.89e-5 against .0674. (16, .25, 10, (1, 1)): 5.3e-7 against .0049. The floor is valid and
  three to four orders loose.
- `verify_bounds.py` rerun: identical output (360 configurations, min ratios 745, 4.2, 2.9, 13.4, 6.9).

**5. S_eps, D_eps, W.** Both proofs recomputed, including E[|X| min(|X|, 1)] = P1, the Gronwall step
(c^2 sigma1^2 sigma2^2/q0 = 2a/L) and the J bound. At (16, .25, 1): |<r, sum U>| = .731 against the bound .049;
drift .78 against c L K_D = 14.2. Exponent arithmetic E ~ L^(alpha - beta) is right. See M2 for the headline.
`verify_upper.py` rerun: identical output (540 configurations, min K_D/||D_l|| = 2.02).

**6. T2, T3.**
- T2: time-0 dot terms vanish for every pair of inputs by the same two independence arguments. S^p_l > 0. Lemma
  OUT with a B-tuple row argument applies with Lam = max|chi|/(B epshat).
- OUT-SGN: all four steps checked. The pair count (1/n^2) sum_ij D_i E_j t_kap(U_i . W_j) is turned into the
  product-measure quantity varpi(kap) by Lemma OUT. So (NA) on law(row) x law(column) is exactly the right
  condition, even though rows and columns of the network are dependent.
- The reductions (NA) = (NA1), (NA2) are right: b_i != 0 forces a mask on; x_j != 0 forces a mask on.
- The sufficient condition is proved. It needs Sigma^1 positive definite on the trained block and every chi_b != 0.
- "Probe = train dropped" is true of the network limit only, as the table says.

**7. Labels and gaps.** 7.4(a)-(c) are proved as stated. The Stein step in (c) is valid for the degenerate top
block because Psi2 is C^1. 7.4(e) is an honest GAP. Nothing labelled PROVED rests on a numerical input.

**8. Numerics.** Table [A] tests T1 at e = .01, 1, 10 and reproduces. [G] tests the two eps laws on the recursion
to L = 128 and on the network to L = 32 only.

## Labels each result deserves

| Result | Label |
|---|---|
| A (engine facts) | VERIFIED from code and calls; "sign-like" scoped to step one at the default base |
| OUT | PROVED |
| T1 | PROVED MODULO MT, with l'(0, y) != 0 added (M1). On paper only, as in round 2: encoding of h_1 and r, `limLaw` = 3.1, Lemma C_eps |
| 3.3 (limits in eps) | PROVED (iterated limits; no joint limit, no rate) |
| A_eps | PROVED (recursion); networks PROVED MODULO MT. Non-uniformity in c of the true rho_1: NUMERICAL |
| S_eps, D_eps | PROVED (recursion) |
| W | PROVED as a two-sided step-one bound under eta2 > 0, a <= a_max, E1 and E2 of common order; "cure" is a step-one statement; T >= 2 OPEN (M2) |
| T2 | PROVED MODULO MT (limit = P_B's; `limLaw` identification at zero pivots not written; Z-system not tested numerically) |
| OUT-SGN | PROVED |
| T3 | PROVED MODULO MT under (NA); sufficient condition PROVED |
| A-B (a)-(c) | PROVED (limit) |
| A-B (d) | PROVED for eps > 0, or for exactly cancelling losses at eps = 0 (M3) |
| A-B (e) | GAP, as stated |
