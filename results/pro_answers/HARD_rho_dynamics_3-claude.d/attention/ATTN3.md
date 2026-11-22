# ATTN3.md — round 3, target 3: section 4 (attention and mixed stacks), corrected

Replaces section 4 of `HARD_rho_dynamics_2-claude.txt` and `attention/ATTN2.md`. Every correction of the owner's
referee (round-2 report, section 5 and "Rejected claims") is applied; section D maps each round-2 claim to its fate.
Nothing in the repo was edited or run (no pytest, no lake). Scripts and raw outputs are beside this file; compute
about 37 minutes, at most 2 threads, peak 2.6 GB.

## 0. Labels, setting, verdict

Labels (the object is always named):
- **PROVED (network, mod MT)**: the exact finite-n network converges as n -> infinity, modulo the NETSOR⊤ Master
  Theorem for Borel polynomially bounded nonlinearities (as in round 2's `exchange/EXCHANGE.md`, 2.1 / 2.1b).
- **PROVED (recursion)**: elementary proof about the fixed-L recursion A.3 (a deterministic system of scalars).
- **PROVED (ODE)**: proof about the alpha = 1 system (C.1) of ATTN2.md (c = c0/L, L -> infinity). That system is not
  derived from any network: as a network limit it is HEURISTIC twice (depth continuum; S positions treated as a
  batch, i.e. the entrywise sign of a sum of S outer products, which no exchange proof covers).
- **HEURISTIC**, **NUMERICAL** (n, L, S, seeds stated), **OPEN**, **FALSE**, **WITHDRAWN**.

Setting. Width first, T = 1, one sequence of S positions, probe = train, frozen embedding and frozen scalar read
f_i = <r, N(h_{L+1,i})>_n shared by positions, loss derivative chi_i per position. Pre-norm residual stack,
h_{l+1,i} = h_{l,i} + c x write. Entries N(0, sigma^2/n), per-entry step eta/n, e = eta/sigma. x := c L gamma/sqrt(q0),
y := c^2 L gamma^2/q0 = x^2/L, gamma = sigma_V sigma_O. rho_1 = (J - 1)/(L - 1), J = Q/D from the Gram of unit writes
pooled over positions. Law E: c = c_hat (L J)^-1/2.

Verdict.
1. **Scope (A).** The attention recursion describes one class: fixed uniform non-causal mixing with **no Q/K step**.
   For the network with no Q/K at all it is now a theorem: the W_V and W_O gradients are exactly rank one at every
   n, and round 2's exchange proof goes through line by line. **PROVED (network, mod MT)**, hypotheses
   rhobar_0 > 0 and mean chi != 0 (both are no-atom conditions and both are needed). For any network with trainable
   Q/K the recursion is not a limit statement of any kind at the shipped eps (C).
2. **sbar (B).** sbar = 0 is the condition, not "sign-balanced". What is proved (ODE): MLP-only units have a floor
   uniform in c0 only if sbar != 0; one-signed chi gives one. For general chi no bound rho_1 >= k sbar^2 holds:
   the floor is not a function of sbar. New counterexample to round 2's own large-makeup value (B.2). For units
   with attention the upper bound needs sbar = 0 **and** mean chi = 0; on the referee's counterexample neither a
   floor nor its absence is proved. The vector-read claim is withdrawn; the true condition is "g = 0 on the read's
   span" (B.5).
3. **Shipped Q/K eps (C).** Step 1 moves Q/K. The time-1 logits follow an explicit formula in one S x S Gaussian
   fluctuation matrix per attention block (HEURISTIC; NUMERICAL: entrywise correlation >= .999 with the network at
   block 1). rho_1 is then **not deterministic** in the width limit for non-exchangeable token kernels (NUMERICAL:
   seed-to-seed sd of the paired difference flat in n, against a 3x fall per 4x in n when Q/K are frozen in the
   limit; small at the tested constants, .05-2.4 % of rho_1). The
   only statement that survives every attention pattern is the one-signed ReLU floor of the ODE, conditional on P^1
   (PROVED (ODE), needs nonnegative column sums of the token kernel; counterexample without).
4. **Release models.** Nothing here is established for them (C.6).

---

## A. Scope of the attention recursion

### A.1 The class

The recursion A.3 describes exactly this object:
- one head; **fixed** mixing weights p_ij = 1/S for all i, j (non-causal), the same at time 0 and time 1;
- no trainable Q/K. Proved case: no Q/K parameters at all. Two further cases are "frozen in the limit" and are
  HEURISTIC + NUMERICAL only: Q/K present and not stepped (logits n^-1/2 at both times), and Q/K stepped with eps
  on the hidden-gradient scale c/n, where |g|/eps ~ n^-1/2 (C.3: paired difference to the unstepped network falls
  about 3x per 4x in n);
- equal per-position norms q0 (used only to write the limit in closed form), token kernel rho^0,
  rhobar_0 := S^-2 sum_jj' rho^0_jj' > 0;
- mean loss derivative chibar := S^-1 sum_i chi_i != 0;
- scalar read; exact sign step on W_V and W_O; e_V + e_O > 0 for the bounds of A.4 (not for A.2);
- its constants are the exact-sign ones. For the Q/K-free network that is lim_n at eps = 0 (A.2). For a network
  with Q/K it could only be lim_(eps0 -> 0) lim_n with eps = eps0 c/n on every matrix (Q/K frozen for each eps0,
  then the damping removed): HEURISTIC. At any fixed eps0 the n-limit is different (ATTN2 `t4c.out`: .155 at eps0 = 1
  against .237). "For a smoothed step" (round 2) is **WITHDRAWN**.

Outside the class, with no statement from the recursion: trainable Q/K at the shipped eps (C); mean chi = 0
(below); causal or any other mixing whose rows differ (the gradients are sums of S outer products of rank up to
S); several sequences; vector reads; T >= 2.

### A.2 Theorem Q — the Q/K-free network converges to the recursion. PROVED (network, mod MT)

Network N_U. Fix L >= 1, S >= 1, c > 0, eta_V, eta_O >= 0, sigma_V, sigma_O, q0, R > 0, a kernel rho^0 (positive
semidefinite, unit diagonal), chi in R^S. Tokens: the rows (h_{1,1,a}, .., h_{1,S,a}), a = 1..n, are iid N(0, q0 rho^0);
r has iid N(0, R) coordinates; W_{V,l}, W_{O,l} have iid N(0, sigma^2/n) entries; all independent. sgn(0) = 0.

    (N0) s_{l,i} = ||h_{l,i}||_n, v_{l,i} = h_{l,i}/s_{l,i}, xbar_l = S^-1 sum_i v_{l,i}, zeta_l = W_V xbar_l, g_l = W_O zeta_l,
         h_{l+1,i} = h_{l,i} + c g_l.
    (N1) Delta_{L+1,i} = chi_i (r - a_i v_{L+1,i})/s_{L+1,i}, a_i = <v_{L+1,i}, r>_n;  dbar_{l+1} = S^-1 sum_i Delta_{l+1,i},
         ubar_l = W_O^T dbar_{l+1}, beta_l = W_V^T ubar_l, Delta_{l,j} = Delta_{l+1,j} + (c/s_{l,j})(beta_l - <v_{l,j}, beta_l>_n v_{l,j}).
    (N2) W_O' = W_O - (eta_O/n) sgn(dbar_{l+1}) sgn(zeta_l)^T,   W_V' = W_V - (eta_V/n) sgn(ubar_l) sgn(xbar_l)^T.
    (N3) H_{1,i} = h_{1,i}; xbar^1_l = S^-1 sum_i H_{l,i}/||H_{l,i}||_n; theta^n_l = <sgn(xbar_l), xbar^1_l>_n,
         z^1_l = W_V xbar^1_l - eta_V theta^n_l sgn(ubar_l); kappa^n_l = <sgn(zeta_l), z^1_l>_n,
         g^1_l = W_O z^1_l - eta_O kappa^n_l sgn(dbar_{l+1}); H_{l+1,i} = H_{l,i} + c g^1_l.

**Rank one, exactly, at every n (PROVED, finite n).** Every position reads the same mixed input xbar_l, so with
Delta_{l,i} = n dLoss/dh_{l,i}: n dLoss/dW_O = c sum_i Delta_{l+1,i} zeta_l^T = c S dbar_{l+1} zeta_l^T and
n dLoss/dW_V = c S ubar_l xbar_l^T. Hence (N2) is the exact entrywise sign step, and (N3) is exact algebra. This is
the point where a sum over S positions could have been the "B >= 2" problem and is not: it holds only because
the rows of the mixing matrix are identical. (Same for any fixed P = 1 p^T, with xbar the p-weighted mean; for an
MLP sub-block on S >= 2 positions it fails: the masks differ by position.)

**Theorem Q.** Assume rhobar_0 > 0 and chibar != 0. Then every conclusion of EXCHANGE.md Theorem 1 holds for N_U
with the limit variables of A.3: for the vectors of (N0)-(N3) and every psi with
|psi(x) - psi(y)| <= C |x - y| (1 + |x| + |y|), (1/n) sum_a psi(X^1_a, .., X^k_a) -> E psi(Z^{X^1}, .., Z^{X^k}), almost
surely under every coupling for which the Master Theorem holds almost surely. In particular the write Gram
converges, rho_1^(n) -> rho_1 of A.3, and makeup^2 -> (T^1_{L+1} - T_1)/q0. For unequal token norms the same holds
with the Z's of the ideal program below (no closed form written). If chi_i = loss'(f_i, y_i) with loss' continuous
at 0, the theorem holds with chi_i := loss'(0, y_i) (f_i -> 0; rule R1), provided their mean is nonzero.

Proof. (a) Ideal program P_U: the same lines on the same weights with every data-dependent scalar replaced by a
constant: s_{l,i} -> sqrt(q_l), a_i -> 0, <v, beta> -> 0, ||H_{l,i}||_n -> S_l, theta^n_l -> theta_l, kappa^n_l -> kappa_l
(constants of A.3). It is a NETSOR⊤ program: initial vectors h_{1,1..S}, r (jointly Gaussian per coordinate, which the
quoted setup allows: "a multivariate Gaussian Z^V", EXCHANGE.md 2.1), matrices W_V, W_O, and Nonlin lines that are
fixed linear combinations and sgn. No relu, no mask.
(b) Its Z's. Independent Gaussian groups G(W_V,l) = {zeta_l, Zhat1_l}, G(W_V,l^T) = {betahat_l}, G(W_O,l) = {ghat0_l,
ghat1_l}, G(W_O,l^T) = {uhat_l}. Time 0: g_l is the first use of W_O,l, so Z^{g_l} = ghat0_l ~ N(0, gamma^2 rhobar_l) with
rhobar_l = E (Z^{xbar_l})^2 = T_l/q_l; the stream is h_1 plus a common Gaussian vector, which gives the q, T lines of
A.3. Backward: Zdot^{ubar_l} has coefficient E[ghat0_l Z^{dbar_{l+1}}]/E zeta_l^2 = 0 (Z^{dbar_{l+1}} is a function of Z^r and
the groups G(W_V,k^T), k > l) and Zdot^{beta_l} has coefficient E[zeta_l uhat_l]/rhobar_l = 0. So uhat_l ~ N(0, sigma_O^2
pibar_{l+1}), betahat_l ~ N(0, gamma^2 pibar_{l+1}), Z^{dbar_l} = Z^{dbar_{l+1}} + (c/sqrt q_l) betahat_l with independent
increments, pibar_l = pibar_{l+1}(1 + c^2 gamma^2/q_l), pibar_{L+1} = chibar^2 R/q_{L+1}, pibar_l T_l constant. The dropped
coefficients have limit E[Z^{v} Z^{r}] = 0 and E[Z^{v_l} betahat_l] = 0 (v is a function of h_1 and the groups G(W_O,k)).
Time 1: the only earlier W_V^T use is beta_l, so Z^{W_V xbar^1_l} = Zhat1_l + mu_l uhat_l with Cov(zeta_l, Zhat1_l) =
sigma_V^2 lam_l, lam_l := E[Z^{xbar_l} Z^{xbar^1_l}], and mu_l = E[betahat_l Z^{xbar^1_l}]/(sigma_O^2 pibar_{l+1}); the only earlier
W_O^T use is ubar_l, so Z^{g^1_l} = ghat1_l + nu_l Z^{dbar_{l+1}} - eta_O kappa_l sgn(Z^{dbar_{l+1}}) with nu_l =
E[uhat_l Z^{z^1_l}]/pibar_{l+1} = sigma_O^2 mu_l - eta_V theta_l sigma_O sqrt(2/(pi pibar_{l+1})). The drifts D_k are functions
of Z^r and the G(W_V^T) groups, hence independent of time-0 forward vectors, and E[sgn(X) Y] = sqrt(2/pi)
Cov(X, Y)/sd(X) for jointly Gaussian (X, Y) gives theta_l = sqrt(2/pi) lam_l/sqrt(rhobar_l), kappa_l = sigma_V sqrt(2/pi)
lam_l/sqrt(rhobar_l), E[betahat_l Z^{dbar_{k+1}}] = (c/sqrt q_l) gamma^2 pibar_{l+1} and E[betahat_l sgn(Z^{dbar_{k+1}})] =
that times sqrt(2/(pi pibar_{k+1})) for k < l. With a_l := lam_l/sqrt(rhobar_l), dhat := dbar/sqrt(pibar),
m_l := -sigma_O mu_l sqrt(pibar_{l+1}), these are the lines of A.3; each was checked against `rec.py`.
(c) No atoms. The four pre-sign variables are centred Gaussians: Z^{xbar_l} (variance rhobar_l), zeta_l (sigma_V^2
rhobar_l), Z^{dbar_{l+1}} (pibar_{l+1}), uhat_l (sigma_O^2 pibar_{l+1}). rhobar_l >= q0 rhobar_0/(q0 + L c^2 gamma^2) > 0 **iff
rhobar_0 > 0**; pibar_{l+1} >= chibar^2 R/q_{L+1} > 0 **iff chibar != 0**. All are time-0 quantities, independent of the
lr. Also S_l > 0: S_l^2 = q0(1 - rhobar_0) + T^1_l and T^1_l >= T01_l^2/T_l >= T_1^2/T_l > 0.
(d) Coupling. EXCHANGE.md Lemma C with rules (R1) linear combinations with convergent coefficients, (R2) operator
norm, (R4) sgn of a vector whose limit has no atom at 0, (R6) inner products, in the order (N0), (N1), signs, (N3).
(R3) and (R5) are not needed. Every use of (R4) is covered by (c). QED.

What a referee must re-check: (b) line by line (it was not refereed); that the Lean reduction of EXCHANGE.md 2.1b
extends to S correlated initial vectors (encode h_{1,i} = sum_k C_ik A_k 1 with C a Cholesky factor of q0 rho^0: one
LinComb line per token; not run in Lean); the list in (c).

The hypotheses are sharp for this conclusion. If chibar = 0 the limit of dbar is identically 0, (R4) fails, and
the exact-sign network is not the recursion: the recursion has no update (rho_1 = 0) while the network takes a
full-size step set by n^-1/2 fluctuations (ATTN2 `t4c.out`, n = 2000: rho_1 = .21, .20, .29). NUMERICAL.

Not claimed: a mixed stack at S = 1 (a linear block and a ReLU block, each rank one) should follow by the same
induction; it is not written, so it has no label.

### A.3 The recursion (unchanged from ATTN2.md A.1; now derived, A.2(b))

    q_{l+1} = q_l + c^2 gamma^2 T_l/q_l,  T_{l+1} = T_l (1 + c^2 gamma^2/q_l),  T_1 = q0 rhobar_0,  r_kl = sqrt(T_min/T_max)
    S_l^2 = q0 (1 - rhobar_0) + T^1_l,   a_l = T01_l/(S_l sqrt(T_l)),   a_V = (2/pi) eta_V sigma_O,  a_O = sqrt(2/pi) eta_O sigma_V
    m_l  = (c^2 sigma_V^2 sigma_O/(S_l sqrt(q_l))) sum_{k<l} r_{k+1,l+1} [nb_k + sqrt(2/pi) b_k]
    nb_l = sigma_O m_l + a_V a_l,   b_l = a_O a_l,   D_l = -[nb_l dhat_{l+1} + b_l sgn(dhat_{l+1})]
    E[D_k D_l] = nb_k nb_l r + sqrt(2/pi) r (nb_k b_l + nb_l b_k) + b_k b_l (2/pi) arcsin r,   r = r_{k+1,l+1}
    noise_l = sigma_O^2 [sigma_V^2 T^1_l/S_l^2 + (m_l + (2/pi) eta_V a_l)^2 + (2/pi)(1 - 2/pi) eta_V^2 a_l^2]
    T^1_{l+1} = T_1 + c^2 sum_{k<=l} noise_k + c^2 sum_{k,k'<=l} E[D_k D_k'],   T01_{l+1} = T01_l (1 + c^2 gamma^2/(sqrt(q_l) S_l))
    rho_1 = sum_{k != l} E[D_k D_l] / ((L-1) sum_l (noise_l + E D_l^2)).

It depends on the data only through rhobar_0 (and "chibar != 0").

### A.4 The two-sided bound, with its hypotheses. PROVED (recursion); by A.2 it bounds lim_n rho_1^(n) of N_U

Hypotheses: L >= 2, c > 0, equal norms, rhobar_0 > 0, chibar != 0, **e_V + e_O > 0**. Constants:
abar := (2/pi) e_V + sqrt(2/pi) e_O; xi_- := (2/pi)^2 (e_V + e_O)^2; C_n := 1 + (1 + (2/pi) e_V)^2 + (2/pi)(1 - 2/pi) e_V^2;
C_d := C_n + (1 + abar)^2; G := 1 + y e^y; kappa_+ := sqrt(rhobar_0) e^{y/2}; beta_+ := x^2 e^{-y/2} xi_-;
W_+^2 := min( min(1, kappa_+)^2, 2 kappa_+/sqrt(beta_+) + min(1, kappa_+)^2/L ). Then

    phi_-(x, y, L) := xi_- e^{-y/2} rhobar_0 / ( C_d min(e^y, 1 + y/rhobar_0) (1 + y C_n + x^2 G^2 abar^2 W_+^2) )  <=  rho_1
    rho_1  <=  phi_+(x, y, L) := min(1, G^2 abar^2 W_+^2 L/((L-1) rhobar_0)),

and for y -> 0: k_-/(1 + b_- x) <= rho_1 <= k_+/x with k_- = xi_- rhobar_0/C_d, b_- = 2 abar^2 sqrt(rhobar_0)/sqrt(xi_-),
k_+ = 2 abar^2/sqrt(xi_- rhobar_0). Proof: ATTN2.md A.2, steps (1)-(6), re-derived line by line by the owner's
referee (8640 grid points, no violation, tightest ratios 1.51 and 1.12). Consequences, same label: no floor
uniform in c for this class; at c = c0 L^-1/2, rho_1 = Theta(L^-1/2) and makeup^2 = Theta(sqrt L).

### A.5 Law E and the bounded-makeup statement, with the referee's fix. PROVED (recursion)

Let c be any root of c^2 L J(L; c) = c_hat^2, yhat := c_hat^2 gamma^2/q0. Then
(i) c_hat <= c L (J <= L); (ii) y <= yhat (J >= 1); (iii) x^2 rho_1 (L-1)/L <= yhat (J >= (L-1) rho_1), so
x^2 phi_-(x, y, L) <= 2 yhat **at the root's own y = x^2/L**.
ATTN2.md:289-290 took the infimum of phi_- over L >= 2 with x free. That is wrong: at L = 2 the term
min(1, kappa_+)^2/L in W_+^2 does not decay, x^2 phi_- stays bounded (`a1.out`: at most .28 for x = 10 .. 10^4) and bounds
nothing. The fix uses (ii): 1/L = y/x^2 <= yhat/x^2, so x^2 W_+^2 <= 2 x sqrt(rhobar_0) e^{3 yhat/4}/sqrt(xi_-) + yhat, and

    phi_- >= Phi(x) := xi_- e^{-yhat/2} rhobar_0 / ( C_d min(e^yhat, 1 + yhat/rhobar_0)
                        (1 + yhat C_n + G(yhat)^2 abar^2 [2 x sqrt(rhobar_0) e^{3 yhat/4}/sqrt(xi_-) + yhat]) ).

x^2 Phi(x) is increasing and unbounded, so x <= X_+(c_hat), the root of x^2 Phi(x) = 2 yhat, **for every L >= 2**.

**Statement.** Under the hypotheses of A.4, every law-E root has c_hat <= c L and c L gamma/sqrt(q0) <= X_+(c_hat),
and rho_1 >= Phi(X_+) > 0 there, uniformly in L. So for this class: no floor uniform in c, a floor on the law's
own trajectory, and c = Theta(1/L) is the only exponent a law-E sequence can have.
Caveats that belong to the statement: X_+ and the floor are far from sharp (A.6); the crossover to c ~ 1/L is
late (at c_hat = 10, c L = 16, 25, 43, 71, 112 for L = 4..1024), so over any real depth range the law sits near
c ~ L^-1/2 (referee). Existence of a root: PROVED (recursion) (continuity and the intermediate value theorem).
Uniqueness (ATTN2 A2.2(f)) and the large-c_hat sizes (c), (e): unchanged labels, not refereed, not re-checked here.

### A.6 Numerical record for A

- `a2.out` (N_U by autograd, exact sign, L = 16, c0 = 1.5, S = 4, rhobar_0 = .475, 6 seeds; recursion .23588):
  chi = (1, 1, 1, 1): mean .2338, .2369, .2373, .2358 at n = 500, 1000, 2000, 4000 (sd .0062, .0048, .0042, .0016);
  chi = (1, -.5, 2, 1): .2337, .2376 at n = 500, 2000; chi = (3, -1, -1, -.5) (chibar = .125): .2370, .2381 (sd .0116,
  .0096). Every mean is within one standard error of the recursion; at n = 4000 it is .2358 +- .0007.
  The recursion depends on chi only through "chibar != 0": three chi with different signs and sizes agree.
- `a1.out`, `a1b.out` (A.5): 63 law-E roots (3 parameter sets, c_hat = 1, 3, 10, L = 2..1024) all satisfy
  c_hat <= c L, y <= yhat, x <= X_+, Phi(x) <= phi_- <= rho_1; Phi <= phi_- on 20000 random points of the constraint
  set, no violation; the unfixed L = 2 infimum gives x^2 phi_- = .13, .26, .28, .28 at x = 10 .. 10^4 (bounded).
  **The uniform bound is qualitative.** X_+/gamma = 8.3e3 at c_hat = 1 against a true c L <= 2.2; about 1e19 and
  1e149 at c_hat = 3, 10 (the e^yhat factors; `a1b.out`, since `a1.py`'s bisection stops at 1e12) against 11.5 and 112. With the y -> 0 constants, valid only
  asymptotically in L, ATTN2 gave 71, 630, 6987 and a floor 4e-6 at c_hat = 10 against the true .007 (referee).

---

## B. The sbar condition, corrected

All statements in B are about the alpha = 1 system (C.1) of ATTN2.md: label **PROVED (ODE)** means "proved for
that system", which is HEURISTIC as a network limit (section 0), and concerns the order "L first, then c0". At
fixed L the network saturates as c grows and does not follow it (ATTN2: at L = 16, chi = (1, -1), the network
gives .041 where the system gives .00035).

### B.1 Definitions

zeta = (zeta_1, .., zeta_S) ~ N(0, sigma1^2 rho^0): the unit's MLP pre-activations at init on the S positions; its law
is the token kernel at the MLP input (rho^0 at every depth in the alpha = 1 system). With X := sum_i chi_i relu(zeta_i):

    sbar := E sign(X) = P(X > 0) - P(X < 0)        (sign(0) = 0; sigma1 drops out),
    chibar := S^-1 sum_i chi_i,   and   E X = S chibar sigma1/sqrt(2 pi).

So chibar is the mean of X and sbar its sign-mean: neither vanishes with the other. Where each enters: the W_2
own amplitude at position j is eta2 kappa_j, kappa_j = E[sign(X) relu(z^1_j)], and kappa_j -> sbar sigma1/sqrt(2 pi) when the
time-0 / time-1 overlap omega_j -> 0 (large makeup). The attention drift is proportional to sign(chibar) and is
absent iff chibar = 0 (uniform attention transmits the position-mean gradient). For a mixed-sign chi the amplitude
at small makeup is f_j(1) = E[sign(X) relu(zeta_j)], not sbar (B.2(e)).

### B.2 MLP-only units

(a) **C1, one-signed chi. PROVED (ODE).** chi_i > 0 for all i (or all < 0), eta2 > 0: rho_1 >= c_mix for every c0 >= 0
    (ATTN2.md C.2, constant there). Then sbar >= 1/2.
(b) **C2, sbar = 0. PROVED (ODE).** rho_1 <= 4 K sqrt(q0)/(c0 sigma1^2 sigma2^2), K = (2/pi) sigma2 eta1 + sqrt(2/pi) eta2 sigma1 (1 + e1).
(c) Hence, MLP-only: **a floor uniform in c0 exists only if sbar != 0. PROVED (ODE).** The converse is proved for
    one-signed chi only.
(d) **Amplitude near balance. PROVED (ODE).** For every chi and omega_j:
    |kappa_j - sbar sigma1 sqrt(1 - omega_j^2)/sqrt(2 pi)| <= omega_j sigma1 sqrt(2/pi) (1 + e1)
    (split relu(z^1_j) at the part independent of zeta; relu is 1-Lipschitz). So wherever omega_j <= |sbar|/(4 (1 + e1)),
    the amplitude has the sign of sbar and |kappa_j| >= |sbar| sigma1/(4 sqrt(2 pi)). The drift is proportional to
    sbar only where the stream has already rotated; this is the sense in which "the floor scales like sbar^2 and
    fades continuously near balance". It is not a bound on rho_1.
(e) **eta1 = 0: the exact criterion, and why rho_1 >= k sbar^2 is not a theorem. PROVED (ODE).** With eta1 = 0
    the W_1 route is off, each position obeys its own scalar equation
        y_j' = eta2 f_j(omega_j),  omega_j = (1 + c0^2 y_j^2/q0)^-1/2,  f_j(omega) := E[sign(X) relu(omega zeta_j + sigma1 sqrt(1 - omega^2) xi)],
    f_j(0) = sbar sigma1/sqrt(2 pi), f_j(1) = E[sign(X) relu(zeta_j)]. A scalar autonomous solution is monotone and cannot
    cross a zero of f_j. So position j either **escapes** (f_j has no zero on [0, 1]: |y_j(1)| >= eta2 min |f_j| for
    every c0) or is **trapped** at the largest zero omega* of f_j in (0, 1]: |y_j| <= sqrt(q0 (omega*^-2 - 1))/c0 (a zero only at
    omega = 0 is case (b)). Therefore
    - uniform floor iff some position escapes, and then rho_1 >= eta2^2 sum_esc (min |f_j|)^2 / (S (sigma1^2 sigma2^2/2 + eta2^2 sigma1^2/(2 pi)));
    - lim_(c0 -> infinity) rho_1 = phi N/(I + phi N), phi := (escaping positions)/S, N = eta2^2 sbar^2 sigma1^2/(2 pi), I = sigma1^2 sigma2^2/2
      (when every f_j is zero-free or has a zero in (0, 1]).
    The floor is a function of the S functions f_j, i.e. of the whole kernel and chi; sbar fixes only their common
    value at omega = 0. **Round 2's large-makeup value N/(I + N) (ATTN2 C.4, HEURISTIC there) is FALSE in general.**
    NUMERICAL (`b2_b.out`, `b2_c.out`; S = 2, kernel .3):
    - chi = (1, -.6): sbar = +.104. f_1 > 0 on [0, 1] (.050 at omega = 0 to .392 at 1): escapes. f_2(0) = +.050,
      f_2(1) = -.144, zero at omega* = .30: trapped. System at eta1 = 0, c0 = 16, 64, 256: omega_2(1) = .653, .402, .311;
      c0 int be_2 = -1.16, -2.28, -3.06 (bound 3.2); rho_1 = .0131, .0047, .0018, towards phi N/(I + phi N) = .00050
      (phi = 1/2), half of N/(I + N) = .00100.
    - chi = (1, -.3) (a row of ATTN2's table; marginal: f_2(1) = -.0016, se .0005, the zero is within Monte Carlo
      error of 1): eta1 = 0: omega_2(1) = .937 at c0 = 256 and 1024, c0 int be_2 = -.372, -.373, rho_1 = .0035, .0024,
      already below N/(I + N) = .0037 (limit .0019). eta1 = .5: .0042 at c0 = 256, towards .0037.
(f) **eta1 > 0: OPEN.** The per-position system is two-dimensional (W_1 and W_2 routes) and the W_1 amplitude al_j
    has no sign. In both examples of (e) it frees the trapped position (eta1 = .5, c0 = 256: omega_2(1) = .155 for
    chi = (1, -.3) and .212 < omega* for chi = (1, -.6), where int be_2 has just turned positive). No bound rho_1 >= k sbar^2 valid for all c0 is proved; a zero of both
    routes at one omega is not excluded.
(g) At bounded makeup sbar is not the relevant quantity. For eta1 = 0 and c0 -> 0, rho_1 = eta2^2 sum_j f_j(1)^2 /
    sum_j (I + eta2^2 f_j(1)^2) and sum_j chi_j f_j(1) = E|X| > 0, so rho_1 > 0 for every chi != 0, sbar = 0 included
    (PROVED (ODE)). A floor of the form k/(1 + b c0) for MLP units with sbar = 0 at eta1 > 0 remains HEURISTIC
    (NUMERICAL: c0 rho_1 -> .36 for chi = (1, -1); .25 for the referee's (1, -.2992, -.2992), `b2_a_first.out`).

### B.3 Units with an attention sub-block

The attention amplitude is common to all positions, w = sign(chibar) S^-1 sum_j omega_j cs_j/sqrt(rhobar_0), cs_j the
kernel's column means. Two conditions, not one:

| chi | proved (ODE) |
|---|---|
| one-signed, cs_j >= 0 | floor c_mix uniform in c0 (C1; any attention pattern: C.4) |
| sbar = 0 **and** chibar = 0 | rho_1 <= K/c0 (C2: the attention sub-block is dead and only adds incoherent energy) |
| sbar = 0, chibar != 0 | **nothing.** C2's proof fails: |w| is bounded by the largest overlap over positions, not by omega_i |
| chibar = 0, sbar != 0 | attention dead; the MLP statements of B.2 |
| otherwise | nothing |

- **The referee's counterexample** chi = (1, -.2992, -.2992), S = 3, exchangeable kernel .3: sbar = -.0002 (se .0005),
  chibar = +.134 (`b1.out`). The attention sub-block keeps a coherent drift of sign chibar on every position, so
  "uniform in c0 only if sbar != 0 (PROVED, ODE)" was not proved for units with attention: **WITHDRAWN** there.
  NUMERICAL (ODE, `b2_a2.out`, `b2_a_first.out`):
  MLP-only: c0 rho_1 = .052, .135, .213, .247, .253, .252 at c0 = 1, 4, .., 1024 (C2 applies). Attention + MLP:
  rho_1 = .139, .028, .0020 at c0 = 1, 16, 256, c0 rho_1 = .14, .45, .51. Attention only: c0 rho_1 = .26, .84, .94.
  So no floor appears on this example: the attention drift is itself self-limiting (every overlap falls, largest
  omega .08 at c0 = 256) and rho_1 ~ .5/c0, twice the MLP-only constant. On this example round 2's sentence is
  numerically true and unproved. For comparison chi = (2, -1, -1) (chibar = 0, sbar = -.126): MLP-only .055, .017,
  .0022 and attention + MLP .040, .014, .0020 at c0 = 1, 16, 256, with identical overlaps (attention dead), towards
  N/(I + N) = .0015 and its diluted value: a floor exists and is small, of order sbar^2.
- Why no proof either way is offered: a position held at a fixed overlap (as in B.2(e), with the attention drift
  balancing the MLP's) would keep w of order one and feed every other position a constant coherent drift; then a
  floor would exist with sbar = 0. Excluding or constructing this is OPEN.
- The row "sbar = 0 and chibar = 0" is a statement about the system only. There the attention sub-block is dead
  because the system uses eps on the hidden-gradient scale before n -> infinity; the exact-sign network is not dead
  (ATTN2: system .033, network .111, .106, .108).

### B.4 When sbar = 0, and its name

- **Symmetry (PROVED).** If a permutation pi of the positions preserves the kernel (rho^0_{pi(i) pi(j)} = rho^0_ij) and
  maps chi to -chi, then X has the law of -X and sbar = 0 (also chibar = 0). Examples: S = 2, chi = (1, -1), any
  kernel; balanced +-1 labels on exchangeable tokens. These have positive probability.
- **Accidental zeros.** sbar is odd, 0-homogeneous, and continuous in chi where all chi_i != 0 and rho^0 is
  nonsingular, so {sbar = 0} is a cone of codimension one separating {sbar > 0} from {sbar < 0}. It is not the
  hyperplane chibar = 0 and it moves with the kernel: sbar(1, -b, -b) = 0 at b = .201, .299, .389 for kernel
  correlation 0, .3, .6 (`b1.out`).
- **"Sign-balanced" is WITHDRAWN as the name.** chi = (2, -1, -1) has chibar = 0 and sbar = -.156 (iid positions),
  -.126 (kernel .3). The condition is "sbar = 0".
- Generic chi has |sbar| of order one: iid Gaussian chi, iid positions, S = 8, 64, 512: median .38, .35, .40;
  7-10 % of draws have |sbar| < .05 (`b1.out`; the referee's medians: .31, .29, .37).

### B.5 Vector reads: the claim is withdrawn; the true condition

**WITHDRAWN (it is FALSE):** ATTN2.md C.6 and section 4.1 / 4.5, "E g(d)^2 is nonzero for rank >= 2, so the degenerate
case looks specific to scalar reads".
With V outputs, coordinate a of the backward vectors is d_a = (sum_o chi_io r_oa)_i, Gaussian on the read's span
**L := col(chi)** in R^S (chi the S x V matrix of loss derivatives). The decorrelated W_2 own amplitude is (ReLU mean) x
g(d_a), g(d) := E_zeta sign(sum_i d_i relu(zeta_i)), so sbar^2 is replaced by E_d g(d)^2 (HEURISTIC; vector reads are
outside every proof and were not simulated as networks). What is true of g (PROVED, elementary):
- E_d g(d)^2 = 0 iff g = 0 almost everywhere on L. Rank is irrelevant.
- g = 0 on all of L if a kernel-preserving permutation acts as -1 on L. The referee's example: L =
  span{(1, -1, 0, 0), (0, 0, 1, -1)}, exchangeable kernel, permutation (12)(34). Rank 2, degenerate.
- E_d g(d)^2 > 0 if L contains a vector with all coordinates > 0 (g >= 1/2 on the open set of such vectors).
  For softmax cross-entropy the column of an output that is no position's target is such a vector.
So the right condition is "g vanishes on the read's span", a property of the labels and the kernel, and it fades
continuously like sbar. NUMERICAL (`b1.out`, S = 4, kernel .3): the referee's span: max |g| = .0008 over 20
directions (se .001), E g^2 = 0; three random rank-2 spans: E g^2 = .44, .037, .23; cross-entropy at zero logits,
V = 6, targets (0, 1, 0, 2): .27; V = 2, targets (0, 1, 0, 1) (rank 1, d along (1, -1, 1, -1)): 0.

### B.6 "Always" is withdrawn

**WITHDRAWN:** ATTN2.md:184, "a floor on every bounded-makeup trajectory always". By class: PROVED (recursion)
and, with A.2, for the network N_U (attention-only, no Q/K, A.5); PROVED (ODE) for one-signed chi in units with a
ReLU MLP; PROVED (ODE) at c0 -> 0 and eta1 = 0 for every chi (B.2(g)); HEURISTIC otherwise.

---

## C. Mixed stacks under the shipped Q/K eps

### C.1 What the engine ships, and why step 1 moves (referee: correct)

`tests/golden/derivation/transformer.txt`, "transformer / adam / default", rules mup (v43 lines 513-516): W_q0, W_k0:
init n^-1/2, lr n^-1, **eps n^-3/2**; W_v0, W_o0: eps n^-1. Logits carry 1/d_head (`primitives/attend.py`), so the
init logits are n^-1/2 and the time-0 attention is uniform up to n^-1/2. With A_ij = <W_Q v_i, W_K v_j>_n:

    dLoss/dA_ij = c n^-1/2 M_ij,   M := (Ghat - row mean)/S,   Ghat_ij := sqrt(n) <W_O^T Delta_{l+1,i}, W_V v_j>_n,
    dLoss/dW_Q[a,b] = c n^-3/2 sum_ij M_ij k_ja v_ib,     dLoss/dW_K[a,b] = c n^-3/2 sum_ij M_ij q_ia v_jb.

M is Theta(1) and random: to leading order Ghat is centred Gaussian with Cov(Ghat_ij, Ghat_i'j') = gamma^2 Pi_{l+1}(i,i')
rho_l(j,j') (Pi = Gram of the backward vectors, rho_l the token kernel at block l), independent across blocks (a fresh
W_V per block). HEURISTIC + NUMERICAL (`c2_2.out`: rms entry of M predicted .217, measured .225, .199, .224 at n = 256,
1024, 4096). Round 1 and ATTN2 B.1 labelled the Gaussian law "PROVED (finite n, exact)": that is too strong, the
backward vectors above the block depend on W_V through the forward stream; it holds to leading order only.
So the Q/K entry gradient is on the scale c n^-3/2, the shipped eps has the same exponent, |g|/eps is width-free
and each Q/K entry moves by a Theta(1) fraction of lr in a direction set by M. This holds whatever the base
ratio e0 := eps n^3/2/c; Q/K are frozen only if the tuned e0 is large, and then at every width.

### C.2 The law of the time-1 attention. HEURISTIC formula; NUMERICAL check

With psi(x) := x/(|x| + e0) (e0 = 0: sgn), nu ~ N(0, rho_l), kappa ~ N(0, sigma_K^2 rho_l), theta ~ N(0, sigma_Q^2 rho_l)
independent S-vectors, C10_l(i,i') := <v^1_{l,i}, v^0_{l,i'}> and R_l := C10_l rho_l^+ (block 1: R = I):

    A^1_l - A^0_l  ->  -eta_Q R_l E[psi(nu^T M_l kappa) nu kappa^T] R_l^T - eta_K R_l E[psi(theta^T M_l nu) theta nu^T] R_l^T,   (C.2)
    P^1_l = softmax(A^1_l).

Derivation. The W_Q step is the entrywise function psi of the "nonlinear outer product" sum_ij M_ij k_ja v_ib; acting
on v^1_i it is a law of large numbers over b given M (psi bounded, 1-Lipschitz for e0 > 0), and pairing with
W_K v^1_j is one over a; the regression of the time-1 coordinates on the time-0 ones gives R_l (the remainder is
independent of the psi factor and centred). The eta_Q eta_K cross term vanishes by oddness. The step conditional
on M is outside the Master Theorem, whose scalars must converge: HEURISTIC.
Properties of (C.2): odd in M (A^1 and -A^1 equally likely); exact sign: 0-homogeneous in M; e0 -> infinity:
linear, A^1 - A^0 = -((eta_Q sigma_K^2 + eta_K sigma_Q^2)/e0) C10 M C10^T.
**Answer to "is it Gaussian with a covariance computable from the kernel":** only in the linear regime e0 >> |Gamma|.
In general the centred logits are a fixed odd nonlinear image of the Gaussian matrix M_l, whose covariance is
computable from the kernels (C.1); they are independent across attention blocks and heads given the kernels, and
P^1 is a random row-stochastic matrix, Theta(1) away from uniform, at every width.
NUMERICAL (`c2_1.out`, `c2_2.out`; attention-only, S = 4, exchangeable kernel .3, chi = (1, -.5, 2, 1), eta_Q = eta_K = .5,
sigma_Q = sigma_K = 1, e0 = 1 and exact sign):
- Per seed, (C.2) with the network's realized M, rho_l, R_l against the measured A^1 - A^0, entrywise. Block 1,
  n = 4096 (L = 2) and n = 2048 (L = 4), 4 seeds each, both modes: correlation >= .999 in all 16 runs, rms error
  .001-.009 against a null (init logits) of .012-.026. Last block: correlation .986-1.000, rms error .003-.015.
- The law. M drawn from C.1's Gaussian (block 1 of L = 2): predicted rms centred logit .0774 (sd over M .016;
  10 / 90 % quantiles .055 / .097) at e0 = 1; measured .0878 (se .0035), .0798 (.0028), .0823 (.0039) at
  n = 256, 1024, 4096 (48, 48, 16 seeds); adding the n^-1/2 init logits in quadrature predicts .087, .080, .078.
  Exact sign: predicted .1713; measured .1771 (.0029), .1759 (.0016), .1718 (.0021).
  This is the "measured .07-.09" of round 2: a mean of .077 with a seed spread of .016, flat in n.

### C.3 Is rho_1 deterministic in the width limit? NUMERICAL: no, for non-exchangeable kernels

`c1.py` (paired design: per seed one network and one time-0 backward pass; second forward pass under each Q/K
step; mixed unit attention + MLP, all other matrices exact sign; kernel sqrt(w_i w_j) with w from .05 to .9;
chi = (1, -.5, 2, 1) repeated; c = 1.5/L; 12 seeds, 8 at the top width). Statistic: seed-to-seed sd of
rho_1(Q/K stepped) - rho_1(Q/K present, not stepped). Widths 256, 1024, 4096 for L = 4 and 256, 1024, 2048 for
L = 16 (n = 4096 at L = 16 needs 6.4 GB of weights; this is the one departure from the brief).

| L, S | sd of rho_1 itself (unstepped) | eps = c/n (hidden scale), eta .5 | shipped exponent, e0 = 1, eta .5 | same, eta 2 | exact sign, eta .5 | exact sign, eta 2 |
|---|---|---|---|---|---|---|
| 4, 4 | .0190, .0144, .0057 | .00010, .00003, .00001 | .00072, .00040, .00034 | .0031, .0017, .0026 | .0017, .0010, .0008 | .0077, .0048, .0062 |
| 4, 16 | .0218, .0128, .0037 | .00006, .00002, .00001 | .00026, .00014, .00020 | .0009, .0006, .0009 | .0004, .0002, .0003 | .0016, .0010, .0018 |
| 16, 4 | .0100, .0071, .0031 | .00004, .00001, .00001 | .00019, .00015, .00017 | .0008, .0007, .0006 | .0004, .0004, .0003 | .0021, .0017, .0015 |
| 16, 16 | .0113, .0065, .0030 | .00003, .00001, .00001 | .00013, .00010, .00012 | .0005, .0004, .0005 | .0002, .0002, .0002 | .0007, .0007, .0009 |

- Q/K frozen in the limit (eps on the hidden scale): the paired sd falls about 3x per 4x in n. Deterministic.
- Q/K moving (shipped exponent, or exact sign): the paired sd does **not** fall. From n = 1024 to the top width
  its ratio is .85, 1.4, 1.1, 1.2 (shipped, eta .5) and 1.3, 1.8, .85, 1.2 (sign, eta 2): geometric mean about 1.2
  over 16 mode-cell pairs. rho_1 keeps a seed-dependent part that the width does not remove.
- Control with the exchangeable kernel (`c1_am_exch.out`, L = 4, S = 4): the same four moving modes fall, ratios
  .30, .39, .32, .44 from n = 1024 to 4096. So the statistic can tell the two apart.
- Size. At the shipped exponent with e0 = 1 and eta_QK = .5: 1e-4 to 4e-4, i.e. .05-.15 % of rho_1. At eta_QK = 2:
  up to .0026 (1 %). Exact sign, eta_QK = 2, L = 4, S = 4: .0062, larger than the whole finite-n scatter at
  n = 4096 (.0057). It falls with L and S (independent M per block, averaging over positions).
- Mean shift, same runs: negative and growing with the Q/K lr at the top width (L = 4, S = 4: -.0032 at shipped
  eta 2, -.0116 at sign eta 2; attention-only exchangeable: -.013 at sign eta 2, 5 % of rho_1).

Reading (HEURISTIC, consistent with all rows). Conditional on P^1 the write amplitudes are P^1-weighted averages
over keys of per-key amplitudes (C.4). If the per-key amplitudes differ (non-exchangeable kernel, or positions
rotated differently by the MLP), rho_1 is first order in P^1 - P, hence in the Gaussian M_l: a nondegenerate
random variable at infinite width, with sd proportional to the Q/K lr. If they are equal, the first order
cancels; what remains is second order: the mixed input x^1_i = sum_j p^1_ij v^1_j is longer than the uniform mean,
the incoherent energy grows and rho_1 drops.
Limits of this evidence: 8-12 seeds (each sd is known to about 25 %), three widths, one kernel family, one chi
family, V/O/MLP at exact sign. A flat sd over a factor 2-4 in n does not exclude a slow decay. Round 2's "effect on
rho_1: none resolved" was run on the exchangeable kernel at L = 2, the least sensitive configuration, and is
**WITHDRAWN** as evidence of anything.

### C.4 Given P^1: the write Gram, and what survives for a floor

**Structure. HEURISTIC** (conditional on the realized P^1_l; not a Master Theorem statement). The time-0 gradients
of W_V and W_O are those of uniform attention up to n^-1/2, so their sign steps are (N2) of A.2. In the second
forward pass position i of block l reads x^1_i = sum_j p^1_ij v^1_j, and by exact algebra

    write_i = W_O z^1_i - eta_O kappa_i sgn(dbar_{l+1}),   z^1_i = W_V x^1_i - eta_V theta_i sgn(ubar_l),
    theta_i = sum_j p^1_ij <sgn(xbar_l), v^1_j>_n,        kappa_i = <sgn(zeta_l), z^1_i>_n -> sum_j p^1_ij kappa°_j.

So (a) the drift directions are unchanged (dbar_{l+1} and its sign; Q/K have no direction of their own at T = 1);
(b) the amplitudes become P^1-weighted combinations of per-key amplitudes; (c) the W_O-hat part is still
orthogonal across blocks, for any attention pattern (distinct W_O), and now differs by position; (d) the MLP
sub-blocks are touched only through the stream. At alpha = 1 with a scalar read this is round 1's "general P"
system (ATTN.md 4.4, 4.6) with the realized P^1(tau) in the time-1 quantities and uniform P in the time-0 ones.
ATTN2 B.4's fixed-L floor "with rhobar_0 replaced by min_j mean_j' rho^0_jj'" was not re-derived: HEURISTIC, unrefereed.

**Theorem C1' (one-signed chi; any attention pattern). PROVED (ODE).** Take system (C.1) of ATTN2.md with the
attention amplitude at position i replaced by w_i(tau) = sign(chibar) sum_j p_ij(tau) omega_j(tau) cs_j/sqrt(rhobar_0),
cs_j := S^-1 sum_j' rho^0_j'j, and the attention incoherent energy by gamma_A^2 p_i^T rho^1 p_i + (2/pi) sigma_O^2 eta_V^2 w_i^2,
for an **arbitrary** measurable family P(tau) of row-stochastic matrices. Assume every unit contains a ReLU MLP
with eta2 > 0, chi_i > 0 for all i (or all < 0), and **cs_j >= 0 for all j** (true if rho^0 >= 0 entrywise). Then
for every c0 >= 0 and every P(.),

    rho_1 >= c_mix = (1 - 2/pi) eta2^2 sigma1^2/(8 pi C_den)       (the constant of ATTN2.md C.2, unchanged).

Proof. MLP part: as in C.2 of ATTN2.md, sign(X) >= 1{zeta_j > 0} and Jensen over the coin give
be^M_j >= eta2 sigma1 (1 + omega_j)/(2 sqrt(2 pi)); this uses only omega_j in (0, 1], which holds because the time-1
stream is h_j minus a vector in span(dhat, sgn dhat), independent of the tokens. Attention part: p >= 0, omega > 0,
cs >= 0 give w_i >= 0, so it adds a_O w_i >= 0 to be_i. |(a, b)|_M^2 >= (1 - 2/pi) b^2 needs no sign of al. Denominator:
|cs_j| = |<xbar^0, v^0_j>| <= sqrt(rhobar_0) gives |w_i| <= 1, and p_i^T rho^1 p_i <= 1, so C_den is unchanged. QED.
The attention sub-block cannot destroy the MLP sub-block's own drift, and adds a term of the same sign, exactly
when the kernel's column sums are nonnegative.

**Counterexample without the kernel condition. PROVED (ODE).** S = 3, tokens 1 and 2 identical, rho^0_13 = rho^0_23 = -.8
(v_3 = -.8 v_1 + .6 w): cs = (.4, .4, -.2), rhobar_0 = .2. chi = (1, 1, 1), eta1 = eta_V = 0 (so al = 0). At omega = 1,
be^M_i = eta2 sigma1/sqrt(2 pi) exactly. Let every row of P be the same p with a_O (p . cs)/sqrt(.2) = -eta2 sigma1/sqrt(2 pi);
such p exists as soon as eta_O sigma_V >= 1.12 eta2 sigma1 (p . cs ranges over [-.2, .4]). Then be = 0, C = 0, omega = 1
solves the system: **rho_1 = 0** for every c0, with one-signed chi and a ReLU MLP in every unit. The realized P^1 is
random with a symmetric law, not adversarial: the example shows that no pattern-free floor exists for such
kernels, not that the network reaches rho_1 = 0.

What this gives the mixed unit under the shipped eps: one conditional floor (one-signed chi, nonnegative column
sums, alpha = 1 system, scalar read), as a statement about a heuristic limit object. Nothing for mixed-sign chi.

### C.5 What cannot be stated

- **A number for rho_1.** Under the shipped eps the limit, if it exists, is a law over (M_l). No recursion in
  deterministic scalars describes it. A proof would need a conditional Master Theorem (scalars that converge in
  law, not in probability): OPEN.
- **The data.** For a language-model loss chi_i = softmax - one-hot per position and per output: its signs over
  positions, sbar, mean chi, the kernel's symmetries and column sums are properties of the sequence and labels.
- **Vector reads** (B.5): outside every proof; HEURISTIC condition only.
- **Causal masks.** The time-0 gradient is a sum of S outer products with different prefix means: not rank one,
  A.2 does not apply; at c^2 L = Theta(1) no pair-kernel positivity is known for mixed signs. OPEN.
- **T >= 2.** Logits are Theta(1) by learning in every convention; rank-one gradients, the position-mean reduction
  and collinear drifts are lost. Only the orthogonality of the W_O-hat parts across blocks survives (HEURISTIC
  for the exact network). OPEN.
- **The shipped eps on W_V, W_O and the MLP** (n^-1, the gradient's own scale: a damped, not exact, sign): every
  constant here is an exact-sign constant. Target 1 of this round.
- B >= 2 sequences; S growing with n or L; several heads with different P^1 (they average the Q/K randomness like
  H^-1/2: HEURISTIC).

### C.6 What the release models can and cannot inherit

They have trainable Q/K at the shipped eps, causal masks, vector reads, many sequences and T >> 1, so they are
outside every class above. **Cannot inherit:** the recursion A.3, its two-sided bound and its law-E statement
(a network with no Q/K step only); any deterministic value of rho_1 (C.3); the sbar statements as conditions on
a model (scalar read, alpha = 1 system, T = 1); any floor for mixed-sign loss derivatives. **Can inherit, as
structure and with the label HEURISTIC:** at step 1 the Q/K matrices move by a full-size random step and make
the time-1 attention a random row-stochastic matrix with the explicit law (C.2); that step changes amplitudes
and the diagonal, not the drift directions; a ReLU MLP sub-block keeps its own drift under any attention
pattern, and the one-signed floor survives when the token kernel has nonnegative column sums. **For the engine:
nothing.** sbar, mean chi, the read's span, the kernel's symmetries and its column sums are properties of the
data, not of the graph; a refusal condition or a flag built on them would be a data-dependent special case, and
none is proposed. ATTN2.md C.7 ("refusal conditions") is to be read as this scope statement only.

---

## D. Every claim of round 2's section 4 / ATTN2.md: kept, restated or withdrawn

| # | Round-2 claim (where) | Fate | Now |
|---|---|---|---|
| 1 | "Theorem A's floor holds for S >= 2 whatever the signs of chi" is FALSE (4.1; C.3) | kept | FALSE; the class of counterexamples is "sbar = 0", not "sign-balanced" |
| 2 | C1: one-signed chi, unit with a ReLU MLP: floor uniform in c0, PROVED (ODE) (4.1; C.2) | restated | PROVED (ODE); the system is HEURISTIC as a network limit; hypothesis weakened to nonnegative column sums and extended to any attention pattern (C.4) |
| 3 | C2: sbar = 0 gives rho_1 <= K/c0, PROVED (ODE) (4.1; C.3) | restated | PROVED (ODE) for MLP-only units, and for units with attention only if also chibar = 0 (B.3); order "L first, then c0" |
| 4 | "Uniform in c0 only if sbar != 0 (PROVED, ODE)" (4.1; C.4) | restated / withdrawn | PROVED (ODE) for MLP-only units. **WITHDRAWN** for units with attention: referee's chi = (1, -.2992, -.2992) (sbar = 0, chibar = .134) is outside C2; B.3 |
| 5 | "sign-balanced" as the condition (4.1; verdict 1; C.3) | withdrawn | the condition is sbar = 0; referee's chi = (2, -1, -1) has mean 0 and sbar = -.156; B.4 |
| 6 | Large makeup: rho_1 -> N/(I + N), "attention only dilutes", HEURISTIC + NUMERICAL (4.1; C.4) | restated | holds on the eight tabulated rows (eta1 = .5); **FALSE in general**: at eta1 = 0 a trapped position drops out (B.2(e), new) |
| 7 | "Uniform floor iff sbar != 0" (C.4) | withdrawn | "only if" as row 4; "if" is false as a function of sbar alone (B.2(e)); eta1 > 0 OPEN |
| 8 | "A floor on every bounded-makeup trajectory always; uniform in c exactly when sbar != 0" (ATTN2.md:184; 4.1) | withdrawn | B.6, by class |
| 9 | Vector reads: "E g(d)^2 nonzero for rank >= 2; the degenerate case looks specific to scalar reads" (4.1, 4.5; C.6) | withdrawn | **FALSE** (referee's rank-2 span). True condition: g = 0 on the read's span; B.5 |
| 10 | C.7 "refusal conditions" | restated | scope statements about limit objects; no engine flag, no refusal condition (C.6) |
| 11 | Recursion A.1 "PROVED*", "for a smoothed step" (0; A.1; 4.2) | restated | derived (A.2(b)) and **PROVED (network, mod MT)** for the network with no Q/K at all, exact sign, rhobar_0 > 0, chibar != 0. No statement for trainable Q/K. "Smoothed step" **WITHDRAWN** |
| 12 | A2.1: phi_- <= rho_1 <= phi_+, rates k_-/(1 + b x) and k_+/x; no uniform floor; rho ~ L^-1/2 at c ~ L^-1/2 (4.2; A.2) | kept | PROVED (recursion), with the omitted hypotheses written (A.4); a statement about N_U only |
| 13 | A2.2(a) existence of the law-E root (4.2; A.3) | kept | PROVED (recursion) |
| 14 | A2.2(b): c_hat <= c L <= X(c_hat) uniformly in L; trajectory floor (4.2; A.3) | restated | PROVED (recursion) after the referee's fix y = x^2/L (A.5); constants qualitative (A.6) |
| 15 | A2.2(c)-(e): sizes, late crossover (A.3) | kept | HEURISTIC (ODE) + NUMERICAL; the late crossover is part of the statement |
| 16 | A2.2(f) uniqueness (4.2; A.3) | kept | PROVED (ODE) up to one scalar inequality (NUMERICAL); finite L NUMERICAL. Not refereed, not re-checked |
| 17 | Closed form at A > 0 (4.2; A.4) | kept | PROVED as the ODE's solution; HEURISTIC limit; NUMERICAL agreement |
| 18 | "No data-free depth statement for non-causal attention-only (PROVED, recursion, smoothed step)": chibar = 0 dead, exponents 1/2 against 1 (4.2; A.5) | restated | chibar != 0 side: PROVED (network N_U, mod MT). chibar = 0 side: dead only if eps sits on the hidden-gradient scale as n -> infinity (HEURISTIC + NUMERICAL); the exact-sign network is not dead. The pair is HEURISTIC as a statement about one optimizer |
| 19 | Q/K: shipped eps n^-3/2, step 1 moves; round 1's "frozen" FALSE (4.3; B.2) | kept | referee: correct. Golden lines 513-516 |
| 20 | Q/K gradient law "PROVED (finite n)" (B.1) | restated | the n^-1/2 scale stands; the exact conditional Gaussian law holds to leading order only: HEURISTIC + NUMERICAL (C.1) |
| 21 | "Effect on rho_1: none resolved" (4.3; B.3) | withdrawn | as evidence of harmlessness. Replaced by C.3: rho_1 is not deterministic for non-exchangeable kernels (NUMERICAL) |
| 22 | Regime split: frozen / moving; conditional on P^1 directions unchanged, amplitudes convex combinations (B.4) | restated | C.4, HEURISTIC; the frozen regime is not the shipped one, so sections A and B of ATTN2 do not apply to the shipped model |
| 23 | Moving regime, fixed L: floor with rhobar_0 replaced by min_j mean_j' rho^0_jj' (B.4) | kept, unrefereed | HEURISTIC; not re-derived |
| 24 | T >= 2: OPEN (4.4; B.4) | kept | OPEN |
| 25 | 4.5 "for the release models: HEURISTIC" | restated | nothing is established for them; C.6 |

## E. Files, and what was not done

`sim3.py` (network; reproduces round 2's `sim.py` bit for bit, `t0.out`), `rec.py`, `ode.py` (round 2's, unchanged),
`a1.py`, `a1b.py`, `a2.py` (A), `b1.py`, `b2.py` (B), `c1.py`, `c2.py` (C), and their `.out` files.
Not done: no simulation of a vector-read network or a causal mask; no run with the shipped eps on W_V, W_O and
the MLP; n = 4096 at L = 16 (memory); no proof of a conditional Master Theorem for the moving Q/K step; the
sbar = 0, chibar != 0 case is neither proved nor refuted; Theorem Q's proof is written here and not refereed.
