# REFEREE_EXCHANGE.md — referee report on EXCHANGE.md (width limit of the one-sign-step network, T = 1, B = 1)

Refereed: `scratchpad/r2/exch/EXCHANGE.md`, `check.py`, `check.out`. Sources read: `docs/papers/tp3.md` (lines 30-67,
100-124, 136, 180-196, 226-250), `docs/papers/tp2.md:130`, `docs/papers/tp4b.md:113,142,152`,
`docs/formalization.md:990-1056`, `formal/TensorEngine/Proofs/Programs/Measurable/{Master,Limit}.lean`,
`formal/TensorEngine/Generated/ProgramsMeasurable.lean`, `formal/TensorEngine/Proofs/Programs/Transpose/Defs.lean`,
LIMIT.md 0-2, ATTN.md 1.1-1.2, `owner_referee.md` "Theorem A (item 1)". Not done: no Lean build, no pytest, no check
of the transcription against the TeX (`references/` is absent), ATTN.md 1.2 not re-refereed (hypotheses matched only).

## Verdict

**Accept. No mathematical error found.** Every step of sections 2.2-5 was re-derived by hand and holds.

Exact label for Theorem 1 and Corollary 2(a), (c):

> **PROVED MODULO the NETSOR⊤ Master Theorem for Borel, polynomially bounded nonlinearities and tests**
> (TP III `thm:NetsorTMasterTheorem` [N:186-200] with the derivative-free ZDot of `rem:ExpectationPartialDer`
> [N:222-231]), for Gaussian h_1, Gaussian r, c > 0. Mode: almost surely under every coupling for which that theorem
> holds almost surely; in probability under every coupling.

Corollary 2(b) (Theorem A for networks): the same, **and modulo ATTN.md 1.2** (hand-refereed inequality for the
recursion).

The external statement can be shrunk to the repo's own formal theorem: `netsor_measurable_master_rate_identity`
(`Generated/ProgramsMeasurable.lean:10`) plus the identification of its `limLaw` with 3.2 for the program P, which I
supply below (M1). With that, the mode becomes "almost surely under every coupling", modulo the Lean build.

Not "PROVED" outright, and the document's first paragraph ("CLOSED", "No gap is left") must carry the modulo.

## MUST-FIX

**M1. Status paragraph (lines 3-10) overstates the label; the minimal external statement is not isolated.**
"CLOSED ... proves ... No gap is left" contradicts the document's own label for Theorem 1 (PROVED MODULO 2.1) and its
own caveat (quotes unchecked against the TeX; Lean `limLaw` not identified). Replace by the label above. Add the
identification, which removes the dependence on TP III's Z rules when the Lean theorem is used:

*Lemma (limLaw of P = 3.2).* Encode h_1 = A_1 1 and r = A_2 1 with two extra matrices (phi_0 = 1; coordinates iid
N(0, q0), N(0, R), independent), every other non-G vector as a Borel polynomially bounded function of the earlier
G-vars. `limLaw` gives the new G-var as c_*ᵀY + d_*ᵀU + sqrt(q_*) N (same-class regression on retained inputs applied
to their G-vars, opposite-class Stein term on the retained opposite inputs, fresh N). For P, in program order:
- z~_l, g~_l (first use of the matrix): no retained input of either class; N(0, sigma^2 E(input)^2), independent of
  the past. Equals zeta_l, ghat0_l.
- u~_l = W2_l^T delta~_{l+1}: no same-class input; opposite input x~_l (pivot sigma1^2/2 > 0);
  d_* = E[Z^{g~_l} Z^{delta~_{l+1}}]/E x^2 = 0; q_* = sigma2^2 p_{l+1}. Equals uhat_l, independent of the past.
- beta~_l = W1_l^T b~_l: opposite input v~_l; d_* = E[zeta_l 1{zeta_l > 0} uhat_l] = 0; q_* = gamma^2 p_{l+1}.
- w~_l = W1_l v~_l^1: same-class input v~_l, c_* = omega_l, residual R = V_l - omega_l Z^{v~_l},
  q_* = sigma1^2 (1 - omega_l^2); opposite input b~_l, d_* = E[Z^{beta~_l} R]/E b^2 = mu_l (E[betahat_l Z^{v~_l}] = 0).
  So Z^{w~_l} = omega_l zeta_l + sigma1 sqrt(1 - omega_l^2) N + mu_l Z^{b~_l} = Zhat1_l + mu_l Z^{b~_l}.
- y~_l = W2_l x~_l^1: same-class input x~_l, c_* = E[x x^1]/E x^2; opposite input delta~_{l+1},
  d_* = (E[uhat_l relu(Z^{z_l^1})] - c_* E[uhat_l relu(zeta_l)])/p_{l+1} = nu_l. So Z^{y~_l} = ghat1_l + nu_l Z^{delta~_{l+1}}
  with Cov(ghat0_l, ghat1_l) = sigma2^2 E[relu(zeta_l) relu(Z^{z_l^1})].
All pivots are nonzero (1, sigma1^2/2, p_{l+1}, sigma2^2 p_{l+1}/2), so nothing is dropped by `retained`. This is 3.2
case by case. I checked it against the docstring of `limLaw` and the definitions in `Measurable/Limit.lean:35-77`
(`cStar`, `dStar`, `qStar`, `stepRow`), not by running Lean.

**M2. Theorem 1's hypotheses do not match the network it names.**
- `c >= 0` must be `c > 0`. At c = 0 the gradient is identically 0, sgn(0) = 0, and sign descent makes no step, while
  (N2) as written still steps. The theorem is true for (N2) as a definition but (N2) is then not "LIMIT.md section 0
  verbatim". Theorem A needs c > 0 anyway.
- State in Theorem 1 and in the status paragraph that r and h_1 have iid Gaussian coordinates. LIMIT.md section 0
  allows "r iid with E r^2 = R"; TP III's setup [N:54] requires Gaussian initial vectors. Non-Gaussian r is not
  covered as written. (It would be if r = F(g) with g Gaussian, F Borel polynomially bounded and P(r = 0) = 0: then
  Z^{delta_{L+1}} has no atom at 0 and Z^{delta_l}, l <= L, has a Gaussian convolution factor. Not written.)

No other must-fix.

## Item-by-item

**1. External theorem — VERIFIED against the transcription and the Lean statement; not against the TeX.**
- (a) `tp3.md:121` (`thm:NetsorTMasterTheorem` [N:186-200]): NETSOR⊤ (MatMul with W or W^T, `tp3.md:30-32`), every
  Nonlin phi polynomially bounded, any polynomially bounded psi, no continuity. Polynomially bounded = |phi(x)| <=
  C|x|^p + c (`tp3.md:61`). sgn and the step qualify. Matches my memory of the published Theorem 2.10.
- (b) No extra condition for NETSOR⊤: rank stability is free for parameterless programs (`tp3.md:105`, `:123`
  footnote [N:198], `lemma:rankStability`). The degenerate case (sigma° = 0) is handled inside the proof by the core
  set (`tp3.md:195`). The recorded false theorems (9a#16, G5b, `formalization.md:1047-1050`) are the ⁺ theorems with
  Moment scalars under `assm:asRankStab`; the document does not use them, and its argument that sgn(x - t y) is not
  parameter-controlled at t = 0 is correct. "Controlled tests with transposes are refuted" (`formalization.md:1045`)
  concerns the e^{|x|^β} class, not the polynomial class.
- (c) Almost sure, per fixed test; a countable family is fine. TP III does not specify the coupling of the widths.
  The Lean form gives O(n^-2) and a.s. under every coupling.
- (d) The ideal program contains no data-dependent scalar. Checked line by line: (I0) division by the constant
  s°_l; (I1) both projection coefficients dropped; (I3) S_l, theta_l, kappa_l are expectations over Z's of earlier
  vectors, defined recursively, n-independent. Every line is MatMul or a fixed polynomially bounded Nonlin.
- (e) h_1, r are initial vectors in the sense of `setup:netsort` (`tp3.md:33`): iid coordinates from a Gaussian,
  here diagonal covariance. For Lean, initial vectors are "by encoding" (see M1).
- Lean counterpart (`Master.lean:53-58`, `Generated/ProgramsMeasurable.lean:10-20`): assumes `Measurable (φ k)` and
  |φ_k(u)| <= A(1 + ‖u‖)^p, the same for ψ; `mat : ℕ → Fin M`, `tr : ℕ → Bool` arbitrary (any reuse, any
  orientation, no nondegeneracy); conclusions: ψ integrable, P(dev >= ε) <= C/n^2, a.s. under every coupling. No
  Lipschitz hypothesis. Limit is `limLaw`, identified with Yang's Z in Lean only for pseudo-Lipschitz φ
  (`netsor_measurable_pl_limit`); for P see M1.
- Line references in 2.1 (`tp3.md:30-33, 41-47, 52-54, 61, 64, 121, 192`; `tp2.md:130`; `tp4b.md:113, 142, 152`;
  `formalization.md:1039-1044, 1047-1050`; `claims/adam_relu.py:35-37, 83-87`) all point where the document says.

**2. Limit of the ideal program = LIMIT.md 2.1 (i)-(iv) — VERIFIED.**
Re-derived from (ZD): Zdot^{w~_l} = mu_l Z^{b~_l} with mu_l = E[betahat_l V_l]/E b^2; the closed form
(c^2 sigma1^2/(S_l s_l)) sum_{k<l}[nu_k - eta2 s kappa_k sqrt(2/(pi p_{k+1}))] is right (factors: c/S_l from V_l, c/s°_l
from delta_{k+1} ∋ betahat_l, gamma^2/(sigma2^2/2) = sigma1^2). Zdot^{y~_l} = nu_l Z^{delta~_{l+1}},
nu_l = E[uhat_l relu(z_l^1)]/p_{l+1}. Time-0 Zdot terms vanish (independence of groups; E uhat = 0). p_l q_l = R,
theta_l = sqrt(2/pi) omega_l, omega_l > 0, S_l >= q0/sqrt(q_l), the Gram (f): all correct. The four discontinuous
arguments (z_l, u_l, h_l, delta_{l+1}) are time-0 vectors with centred Gaussian limits of variances sigma1^2,
sigma2^2 p_{l+1}, q_l, p_{l+1}, independent of the lr and of s. Nesting depth 1: correct. The exact identities
sgn(b_l) = m_l sgn(u_l), sgn(x_l) = m_l, sgn(v_l) = sgn(h_l) and the rank-one formulas in (N3) are correct.

**3. Coupling lemma — VERIFIED, every step.**
- Lemma OP: net size 5^n, chi-square Chernoff (t e^{1-t})^{n/2}, 5 x 0.05495 < 0.275. Correct; Borel-Cantelli gives
  every coupling.
- Denominators: s_l -> sqrt(q_l) >= sqrt(q0) and S_l^n -> S_l >= q0/sqrt(q_l) follow inside the induction from
  x ≈ x~ and the Master Theorem on squares. Asymptotic lower bounds only, which is all a limit statement needs.
- Lemma SGN: correct. Mismatch fraction <= band(eps) + ‖a - a~‖_n^2/eps^2. The document does not optimise eps: it
  fixes eps = 1/j, lets n -> ∞, then j -> ∞. No power is claimed in the lemma. The optimised power (gap^{2/3}) is
  quoted correctly in section 6.
- Band fraction of the ideal vector: the Master Theorem is applied to the indicator 1{|x| <= 1/j}. Legitimate for
  the theorem as cited (psi only polynomially bounded) and for the Lean form (Borel). It is not needed: the tent
  τ_j(x) = min(1, max(0, 2 - j|x|)) is Lipschitz, >= the indicator, and E τ_j(Z) <= P(|Z| <= 2/j) -> 0. Same for
  the tail test in (R5): u^2 1{|u| > M} <= u^2 min(1, max(0, 2|u|/M - 1)), pseudo-Lipschitz. So only the
  nonlinearities, not the tests, need the discontinuous class. See S2.
- Lemma MASK / (R5): correct. Uniform integrability is obtained by truncation at M with the test u~^2 1{|u~| > M}
  (second moment of Z^u only; no fourth moment needed), then M -> ∞. Justified.
- Induction order: (N0) -> (N1) downward -> signs -> (N3). Each compared quantity uses earlier ones only. m_l uses
  z_l from (N0); theta_l^n uses sgn(h_l) (time 0) and v_l^1; kappa_l^n uses m_l and x_l^1. No circularity.
- Scalars: a_{L+1} = f_0 -> 0, a_l -> 0, s_l, S_l^n, theta_l^n, kappa_l^n by (R6). Correct.
- Loss sign: handled in Corollary 2(c).

**4. Corollary 2 — VERIFIED ((b) modulo ATTN.md 1.2).**
xy is in the stated class: |xy - x'y'| <= |(x,y) - (x',y')| (|y| + |x'|). Diagonal limit > 0 (indeed
>= c^2 sigma1^2 sigma2^2/(4 pi) by ATTN Lemma 3; the document's own argument also works). D^n -> D > 0 gives
rho_1^(n) -> rho_1. (c): (r, s) -> (-r, -s) leaves W1', W2' unchanged exactly, so the Gram has the same law at every
n for s = ±1 and the two deterministic limits coincide; on Omega_0(+1) ∩ Omega_0(-1) any sequence s^n gives the same
limit. Correct for s-invariant functionals (Gram, rho, makeup), which is what is claimed. ATTN.md 1.2's hypotheses
(L >= 2, c > 0, eta1 >= 0, eta2 > 0, s = +1 in Lemma 1) match (b); s = -1 follows from (c).

**5. Mode — honest.** "Almost surely under any coupling for which 2.1 holds a.s.; in probability always" is exactly
what is proved. With the Lean theorem and M1 it is every coupling. Label: see Verdict.

**6. Proposition 3 — correct as stated; not needed; its heading overclaims (S1).**
The counting step and the forward Lipschitz induction are right (forward induction, so the lower bound
S_l^n >= S_l/4 for the eps-network is available when needed). It proves limsup_n ‖X - X^eps‖_n <= K sqrt(eps). It
does not prove that lim_n of the eps-network exists, and its eps-network (band smoothing of the step only, exact
relu' in the backward pass) is not LIMIT.md's PROVED* model (TP IVb, pseudo-Lipschitz phi' and Q). Theorem 1 and
Corollary 2 do not use it.

**7. Numerics — they test the claim; reproduced.**
`check.py` compares the network with the ideal program on the same weights (ideal constants from the recursion) and
the code matches (N0)-(N3) and 3.2. Reported gap x n^{1/4} = 0.87-0.91 over n = 250..4000 is arithmetic-correct. My
rerun (`exch_ref/ref_check.py`, other seeds, 1e6 particles): limit rho 0.1448; n = 200, 800, 3200: gap 0.245, 0.143,
0.124 (x n^{1/4}: 0.92, 0.76, 0.94); rho 0.176, 0.145, 0.141 (s.e. 0.010, 0.007, 0.002); sign-mismatch fraction
0.055, 0.022, 0.015 (x sqrt n: 0.78, 0.63, 0.87). Consistent with gap ~ n^-1/4 and mismatch ~ n^-1/2. Limits: the
gap is still 0.11 at n = 4000, so the numerics support but cannot establish convergence; [C]'s gap/sqrt(eps) rises
from 0.30 to 0.47 as eps falls, so "O(sqrt eps), uniform in n" is supported for two widths only.

**8. Overclaims.** M1 (status paragraph), S1 (section 6 heading), S3 (section 7 "sharp"). The open-problems list
(section 8) is accurate; I found nothing claimed there that is not open.

## SHOULD-FIX

- **S1 (section 6 heading).** "Smoothing does commute ... PROVED" -> "the eps-network stays within K sqrt(eps) of the
  exact network uniformly in n". Commutation needs lim_n of the eps-network; it follows from Lemma C run on the
  eps-ideal program (same band counting), which is not written.
- **S2 (Lemma C (ii), (R4), (R5)).** Replace the indicator and tail tests by the tent / ramp majorants above. The
  proof then needs the Master Theorem with pseudo-Lipschitz tests only.
- **S3 (section 7).** "Lemma C is sharp in its hypothesis": only sufficiency is proved. Say "the proof uses the
  no-atom condition only in (R4)".
- **S4 (section 3.1).** List the auxiliary Nonlin lines of P explicitly: m~_l, sgn(u~_l), sgn(h~_l),
  sgn(delta~_{l+1}), b~_l, x~_l, x~_l^1. Lemma C (ii) and (R6) take products with sgn(h~_l), which is not a line of
  P as written (theta_l is a constant there). Adding Nonlin lines changes no Z.
- **S5 (Theorem 1).** "almost surely (on Omega_0 ...)" for an arbitrary psi: the null set depends on psi. Say "for
  each psi, almost surely" (or fix a countable family).
- **S6 (Corollary 2).** J^(n) is used but not defined (J = Q^n/D^n). c1 depends on eta/sigma ratios; quote the formula.
- **S7 (section 9).** "mean of 3 seeds" is right for [A]; say that [B] and [C] are one seed (it does for [B]).

## Files

- This report: `<scratchpad>/r2/exch_ref/REFEREE_EXCHANGE.md`
- Rerun script: `<scratchpad>/r2/exch_ref/ref_check.py`
