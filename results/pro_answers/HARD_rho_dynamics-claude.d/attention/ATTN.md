# ATTN.md — law E at T = 1 for the MLP stack (theorem), and the limit object with attention blocks

Nothing in the repo was edited or run. Scripts (numpy only, this directory): `mlp.py` (deterministic fixed-L limit
recursion by 2-D quadrature, alpha = 1 ODE), `a3.py` / `a3b.py` (tables, expansions), `a4.py` / `record.py` (finite L,
law E, bound scan, cusp), `mixed32.py`, `mlpsim.py` (finite n; uses `../th1/limit_t1.finite`), `attn.py` (attention stack: finite n,
ODE, exact-sign Q/K), `qk.py`, `closed.py` (closed form), `mixed.py` (mixed stacks: finite n and limit). Outputs:
`record.out`, `a3b.out`, `mlpsim.out`, `mixed.out`.

## 0. Labels, model, verdict

Labels as in `th1/LIMIT.md` section 0 (binding): **PROVED\*** = proved for the smoothed model by the NE(x)OR^T Master
Theorem (docs/papers/tp4b.md:299; scalars and scalar-fed nonlinearities are in the language, tp4b.md:106-112), formula
for sign/ReLU = eps -> 0 limit of the limit object, exchange with n -> infinity not proved; **PROVED** = elementary,
proof given; statements "PROVED (limit object)" are elementary proofs about the PROVED\* recursion (they inherit its
status as statements about networks); **HEURISTIC**; **OPEN**; **FALSE**.

MLP model, notation and the T = 1 recursion (i)-(iv), the Gram formula 2.2 and the alpha = 1 system (section 7) are
those of LIMIT.md; s = sign(chi) = +1 without loss (rho_1 is even in s). Reduced parameters used throughout:

    e1 = eta1/sigma1,  e2 = eta2/sigma2   (per-entry sign lr in units of the init entry scale: the relative step)
    A  = c0^2 sigma1^2 sigma2^2/q0 = 2 c0^2 gamma^2/q0   (c = c0/L; twice LIMIT.md's init makeup a at tau = 1)

Verdict.
1. (A1, A2) **PROVED (limit object)**: at T = 1, B = 1, probe = train, for every L >= 2, every c > 0 and every
   eta1 >= 0, eta2 > 0: every drift pair kernel is >= 0, and rho_1(L; c) >= c1(e1, e2) > 0 with an explicit c1
   independent of c, L, q0, R. Hence J >= 1 + c1 (L-1); bounded makeup forces c = Theta(1/L); c = c0 L^-alpha gives
   makeup of exact order L^(1-alpha). The proof uses the ReLU mean (kappa_l >= sigma1/(2 sqrt(2 pi)) whatever the
   stream does) and fails for the W1-only case eta2 = 0 (stated).
2. (A3) rho_1(infinity) depends on (e1, e2, A) only; 1-D ODE + 1-D quadrature; expansion
   rho = (2/pi^2)(e1^2 + 2 e1 e2) + e2^2/pi + rho_3 + O(e^4); **LIMIT.md's implicit "c0 enters late" is wrong by one
   order: c0 enters at e^3** (through sqrt(1 - omega^2) = O(e)), formula in 2.3, checked. e2 -> infinity: rho -> 1.
3. (A4) rho_1(L) - rho_1(inf) = -C L^-1/2 + b/L: the cusp term is negative (rho rises to its limit, g < 0) and small;
   at L = 4..64 it is not the main effect. Under law E the main finite-L effect is the crossover of c L =
   chat sqrt(L/J) (growing until J >> 1) times d rho_1/d(cL) < 0: predicted g_loc from about -0.1 to +0.3 depending
   on (lr, makeup); +0.15..0.3 over L = 8..64 at large makeup and rho ~ 0.03-0.1, -> 0 once L >> 1/rho.
4. (B) With 1/d_head logits (the engine's convention) attention is uniform at init. Uniform non-causal attention
   block == a linear two-matrix block on the position mean, exactly (PROVED\*), so sections 1-2 of LIMIT.md apply with
   phi = id. Closed form for rho_1(inf) of an attention-only stack (3.6). The Q/K question has two different answers:
   smoothed sign / Adam with eps on the hidden-gradient scale: Q, K do not move at T = 1 (all orders); exact sign at
   finite n: Q, K move by Theta(1) in a RANDOM direction and the time-1 logits are Theta(1), non-self-averaging
   (PROVED at the level of the gradient law, checked by simulation). The exchange eps -> 0 / n -> infinity FAILS here.

## 1. Piece A: the theorem at Theta(1) lr and arbitrary c

### 1.1 Sign structure — PROVED (limit object)

**Lemma 1.** For every l: omega_l > 0, theta_l > 0, kappa_l > 0, mu_l <= 0, nu_l <= 0 (s = +1).
Proof. Induction on l. omega_l = (q0 + c^2 sum_{k<l} sigma2^2 E[phi(zeta_k) phi(z_k^1)])/(S_l s_l) > 0 because
phi >= 0. theta_l = sqrt(2/pi) omega_l. mu_l = (c^2 sigma1^2/(S_l s_l)) sum_{k<l} [nu_k - eta2 kappa_k
sqrt(2/(pi p_{k+1}))] <= 0 by the hypothesis on k < l and kappa_k = E[1{zeta>0} phi(z^1)] >= 0. On {zeta_l > 0},
z_l^1 = Zhat1 + f(uhat), f(u) = mu_l u - eta1 theta_l sign(u): f is odd and f(u) <= 0 for u > 0; uhat is independent
of (zeta_l, Zhat1) and symmetric, so
  p nu_l = E[uhat phi(z^1)] = E[ 1{zeta>0} |uhat| ( phi(Zhat1 + f(|uhat|)) - phi(Zhat1 - f(|uhat|)) ) ] <= 0
(phi nondecreasing). kappa_l > 0 by Lemma 2. QED.

**Lemma 2 (amplitude floor).** kappa_l >= sigma1 (1 + omega_l)/(2 sqrt(2 pi)) >= sigma1/(2 sqrt(2 pi)).
Proof. Conditionally on (zeta, Zhat1, |uhat|) the sign of uhat is a fair coin and z^1 = Zhat1 +- f; phi convex gives
E[phi(z^1) | .] >= phi(Zhat1) on {zeta > 0}. E[1{x>0} y_+] = (1 + omega)/(2 sqrt(2 pi)) for a standard pair of
correlation omega. QED. This is where ReLU's mean enters: the bound does not need omega_l bounded below, so it survives
any rotation of the stream.

**Lemma 3 (a priori bounds).** |mu_l| sigma2 sqrt(p_{l+1}) <= sqrt2 sigma1 (Cauchy-Schwarz in mu_l = E[betahat_l V_l]
/E[b_l^2], E betahat^2 = sigma1^2 E b^2, E b^2 = sigma2^2 p/2); theta_l <= sqrt(2/pi). Hence, with
M^2 := sigma1^2 (1 + (1 + e1/sqrt(pi))^2):  E (z_l^1)^2 <= M^2,  kappa_l <= M/sqrt2,  |nu_l| sqrt(p_{l+1}) <= sigma2 M,
  sigma1^2 sigma2^2/(4 pi) <= sigma2^2 E phi(z_l^1)^2 + E D_l^2 <= C_d := M^2 (sigma2^2 + (sigma2 + eta2/sqrt2)^2).
(Lower bound: E phi^2 >= 2 kappa^2 by Cauchy-Schwarz on {zeta > 0}; then Lemma 2.)

### 1.2 Theorem A (A1 + A2) — PROVED (limit object); T = 1, B = 1, probe = train

For every L >= 2, c > 0, eta1 >= 0, eta2 > 0, with r_{ll'} = sqrt(q_{min(l,l')+1}/q_{max(l,l')+1}):

(a) D_l = -psi_l(delta_{l+1}), psi_l(x) = |nu_l| x + eta2 kappa_l sign(x) odd and nondecreasing, and
    E[D_l D_l'] = nbar nbar' r + eta2 sqrt(2/pi) r (nbar kappa' + nbar' kappa) + eta2^2 kappa kappa' (2/pi) arcsin r
               >= eta2^2 (sigma1^2/(8 pi)) (2/pi) arcsin r_{ll'}  >= eta2^2 (sigma1^2/(8 pi)) (2/pi) arcsin (1+a)^-1/2,
    nbar := |nu| sqrt(p), a := c^2 L gamma^2/q0. Every term is >= 0: there is no cancellation at any lr.
(b) r_{ll'} >= sqrt(l/l') for l < l' (any c), so mean_{l != l'} (2/pi) arcsin r_{ll'} >= 2 sqrt2/(3 pi) = 0.300 for
    every L >= 2: the pair-averaged kernel is bounded below uniformly in a in [0, infinity), not only on compacts.
    (sum_{l<l'} sqrt(l/l') >= (2/3) sum_{l'} (l'-1)^(3/2)/sqrt(l') >= L(L-1)/(3 sqrt2).) The pointwise bound in (a)
    does degrade as a -> infinity; the average does not (kappa_own -> 1/2, LIMIT.md 4.1).
(c) rho_1(L; c) >= c1 := sqrt2 e2^2 / ( 12 pi^2 [1 + (1 + e1/sqrt(pi))^2] [1 + (1 + e2/sqrt2)^2] ) > 0,
    a function of the relative steps only. J(L) = 1 + (L-1) rho_1 >= 1 + c1 (L-1).
(d) Makeup. With frozen embedding, makeup^2 := ||sum_l U_l||^2/||h_1||^2 = c^2 L d^2 J/q0, d^2 = D/L in
    [sigma1^2 sigma2^2/(4 pi), C_d]. So  c^2 L (1 + c1 (L-1)) sigma1^2 sigma2^2/(4 pi q0) <= makeup^2 <= c^2 L^2 C_d/q0.
    Makeup bounded above and below in L  <=>  c = Theta(1/L). With c = c0 L^-alpha: makeup = Theta(L^(1-alpha))
    (alpha = 1/2: Theta(sqrt L)). Any self-consistent law-E sequence c = chat (L J)^-1/2 has c L in
    [chat, chat/sqrt(c1)]: alpha = 1 is the unique self-consistent exponent (existence of the fixed point:
    LOOP.md 3.1, continuity of rho_1 in c).
Proof. (a) Lemma 1 gives the signs; E[X sign Y] = sqrt(2/pi) r sd(X), E[sign X sign Y] = (2/pi) arcsin r; then
Lemma 2 and q_{l'+1} <= q0 (1 + a). (b) (q0 + x l)/(q0 + x l') >= l/l'. (c) numerator from (a), (b), denominator
from Lemma 3. (d) from (c) and Lemma 3. QED.

What the theorem does not cover (exactly what is missing).
- eta2 = 0 (only W1 trained): D_l = nu_l delta_{l+1}, still E[D_l D_l'] >= 0, but |nu_l| is proportional to theta_l
  ~ omega_l, which has no positive lower bound uniform in c L (the stream can rotate away): no uniform c1. OPEN
  whether J >= 1 + c1 (L-1) uniformly; for c L bounded it holds (omega bounded below).
- c1 is far from sharp (4.7e-4 at eta = (.5, .7), sigma = (1.2, 1.3), scan minimum 0.064 over c <= 100, L <= 32, record.out).
- T >= 2, B >= 2, probe != train: not covered. For probe != train at alpha = 1 see 3.1 (still positive).
- It is a statement about the infinite-width object at fixed L; nothing uniform in (n, L) (LIMIT.md 8).
- Adam: step 1 with bias correction is the sign step for eps = 0 (LIMIT.md 5.2); eps > 0 on the gradient scale
  changes psi_l to a smooth odd nondecreasing function, (a) keeps its sign, the constant changes.
Numerical scan (`record.out`): eta = (.5, .7): rho_1(L, c) for c from 1e-3 to 100: L = 2: 0.163 .. 0.119; L = 8:
0.163 .. 0.106; L = 32: 0.163 .. 0.0645 (monotone decreasing in c). eta = (.05, .05), L = 32: 0.00146 .. 0.0037
(increasing in c: the through-W(0) coherent terms A_xi). Makeup^2 at c = L^-1/2: 2.47, 4.57, 9.59, 22.2 at L = 4, 16,
64, 256 (linear in L, as (d) says).

## 2. Piece A: the alpha = 1 limit (A3) and finite L (A4)

### 2.1 Re-derivation — HEURISTIC limit of the PROVED\* recursion (same status as LIMIT.md 7), independently done

c = c0/L. q_l -> q0, r -> 1, all delta_{l+1} -> delta (variance p = R/q0), mu_l = O(1/L) -> 0, c sum ghat -> 0.
Let (x, y) be a standard pair of correlation omega and, for a shift t,
  F(t; omega)  := E[1{x>0} (y+t)_+]   = int_0^inf phi(x) sd G1((omega x + t)/sd) dx,   sd = sqrt(1 - omega^2),
  F2(t; omega) := E[1{x>0} (y+t)_+^2] = int_0^inf phi(x) sd^2 G2((omega x + t)/sd) dx,
  G1(u) = phi(u) + u Phi(u),  G2(u) = (1+u^2) Phi(u) + u phi(u);  dF/dt = P(x > 0, y > -t).
With alpha(tau) := e1 sqrt(2/pi) omega(tau) (on {zeta > 0}, z^1/sigma1 = y -+ alpha with probability 1/2 each):
  ktil(tau) := kappa/sigma1 = [F(alpha) + F(-alpha)]/2,
  ntil(tau) := |nu| sqrt(p)/(sigma1 sigma2) = sqrt(2/pi) [F(alpha) - F(-alpha)]/2,
  m2(tau)   := E phi(z^1)^2/sigma1^2 = [F2(alpha) + F2(-alpha)]/2 + 1/2 - F2(0),
  Ntil' = ntil, Ktil' = ktil,   X(tau) := Ntil^2 + 2 sqrt(2/pi) e2 Ntil Ktil + e2^2 Ktil^2,
  omega(tau) = (1 + A X(tau))^-1/2,
  x(tau) := ntil^2 + 2 sqrt(2/pi) e2 ntil ktil + e2^2 ktil^2,
  **rho_1(inf) = X(1) / int_0^1 [ m2(tau) + x(tau) ] dtau.**
A 2-dimensional ODE with 1-D quadratures. The time-1 stream is H(tau) = H_1 - c0 sigma1 sigma2 [Ntil dbar +
e2 Ktil sign(dbar)], dbar = delta/sqrt(p); A X(tau) is its drift energy over q0 (the trained makeup^2 at depth tau).
Dependence: (e1, e2, A) only. Not R, not s, not the loss, not the data (T = 1, B = 1, probe = train): PROVED\* at
fixed L (LIMIT.md 2.2), inherited. It does depend on c0 (through omega(tau), i.e. S(tau)), as expected.
Agreement with LIMIT.md: sigma = (1.2, 1.3), eta = (.5, .7), c0 = 2: 0.13840 here (deterministic) against 0.1388
there (particles); fixed L = 6, c = 6^-1/2: 0.14161 here against 0.1411 there (10^6 particles).

### 2.2 Table 1 (rho_1(inf); `a3.py`, ODE with 400 midpoint steps; last two columns: e^2 term and e^2 + e^3 at A = 0)

| e1 | e2 | A=0 | A=0.25 | A=1 | A=4 | A=16 | A=100 | e^2 | +e^3 (A=0) |
|---|---|---|---|---|---|---|---|---|---|
| .05 | .05 | .00229 | .00229 | .00229 | .00228 | .00225 | .00215 | .00232 | .00230 |
| .1 | .1 | .00901 | .00900 | .00897 | .00888 | .00864 | .00773 | .00926 | .00913 |
| .2 | .2 | .03420 | .03411 | .03386 | .03307 | .03094 | .02472 | .03705 | .03602 |
| .4 | .4 | .11618 | .11553 | .11368 | .10792 | .09487 | .06864 | .14820 | .13994 |
| .4 | 0 | .02527 | .02521 | .02503 | .02436 | .02235 | .01645 | .03242 | .02829 |
| 0 | .4 | .04846 | .04841 | .04827 | .04772 | .04590 | .03947 | .05093 | .05093 |
| .4167 | .5385 | .16307 | .16195 | .15886 | .14965 | .13025 | .09458 | .21843 | .20774 |
| .8 | .8 | .30240 | .29948 | .29139 | .26897 | .22874 | .16598 | .593 | .527 |
| 1.6 | 1.6 | .55099 | .54419 | .52570 | .48411 | .42448 | .34122 | - | - |
| 3.2 | 3.2 | .78377 | .75710 | .71433 | .65913 | .60621 | .55130 | - | - |

(Row .4167/.5385 is sigma = (1.2, 1.3), eta = (.5, .7); A = 9.73 is c0 = 2: 0.13840.) rho_1(inf) decreases in A: a
larger branch rotates the time-1 stream away from the time-0 stream, omega falls, and with it kappa (toward half its
value) and the W1 amplitude.

### 2.3 Small-lr expansion — PROVED from the ODE (expansion of the HEURISTIC limit); checked

  rho_1(inf) = rho_2 + rho_3 + O(e^4),
  rho_2 = (2/pi^2)(e1^2 + 2 e1 e2) + e2^2/pi           [ = 2 X_0, X_0 = e1^2/pi^2 + 2 e1 e2/pi^2 + e2^2/(2 pi);
                                                         the coherent drift energy of LIMIT.md 3.2 (A_loc, B) over gamma^2 ]
  rho_3 = -((e1 + e2)/pi^2) (alpha0^3/s1) I(alpha0/s1),  alpha0 = e1 sqrt(2/pi),  s1 = sqrt(A X_0),
          I(a) = int_a^inf Gam(u) u^-4 du,  Gam(u) = (1 + u^2)(2 Phi(u) - 1) + 2 u phi(u);
  A -> 0:  rho_3 = -(2/pi^3) e1^2 (e1 + e2).
Derivation: 1 - omega^2 = A X = A X_0 tau^2 + ... is O(e^2), so sd = sqrt(1 - omega^2) = s1 tau is O(e), the same
order as the shift alpha: P(x>0, y>-t) = 1/2 - phi(0) sd G1(-t/sd) + O(e^2) gives
ntil = e1/pi - (sd^2/(4 pi)) Gam(alpha0/sd) + O(e^3), ktil = 1/sqrt(2 pi) + O(e^2), denominator 1/2 + O(e^2).
So **c0 enters at order e^3** (not e^4) and only when e1 > 0; with e1 = 0 it enters at e^4.
Check (`a3b.out`), (rho - rho_2)/e^3 at e1 = e2 = e = .1, .05, .025, .0125 against the predicted coefficient:
A = 0: -.251, -.192, -.161, -.145 -> -.1290;  A = 1: -.289, -.226, -.193, -.176 -> -.1588;  A = 4: -.378, -.305,
-.265, -.245 -> -.2245;  e1 = 2 e2, A = 4: -.168, -.154, -.147 -> -.1394 (successive differences halve: O(e^4) term).

### 2.4 Large lr — from the ODE; numerics `a3b.out` (6000 steps)

- e2 -> infinity, e1 fixed: rho_1(inf) -> 1 (PROVED from the ODE: Ntil = O(1), x >= e2^2 ktil^2 with ktil in
  [1/(2 sqrt(2 pi)), 1/sqrt(2 pi) + O(alpha)], all drifts along sign(delta)). Rate: A = 0: 1 - rho = pi/e2^2 (omega = 1;
  numerics .0461, .00315, .00020 at e2 = 8, 32, 128); A > 0: slower, a boundary layer tau <~ 1/(sqrt(A) e2) in which
  ktil falls from 1/sqrt(2 pi) to 1/(2 sqrt(2 pi)) (numerics 1 - rho = .109, .0345, .0133).
- e1 -> infinity, e2 = 0: A = 0: rho -> 1/(1 + 2 pi) = 0.1373 (PROVED from the ODE: omega = 1, half of the active
  units are pushed to y + alpha, half are switched off; numerics .1365, .13724, .13730). A > 0: no positive limit seen;
  rho = .125, .091, .064 at e1 = 8, 128, 2048 (A = 4), consistent with a slow (logarithmic) decay: alpha self-limits
  like tau^-1/2. HEURISTIC / numerical only.
- e1 = e2 = e -> infinity, A = 4: .687, .602, .449, .393 at e = 4, 16, 64, 256: no limit identified. OPEN (irrelevant
  for tuned lr; recorded because "large-eta limit" was asked).

### 2.5 Verification record (A3): finite n against the deterministic recursion and the ODE (`mlpsim.out`)

sigma = (1.2, 1.3), q0 = 1, c = c0/L, n = 2000, seeds 1, 2, 3 (finite-n code of th1, unmodified):

| L | c0 | eta | ODE (L = inf) | recursion (this L, n = inf) | finite n, 3 seeds | mean |
|---|---|---|---|---|---|---|
| 16 | 2 | (.5, .7) | .13840 | .14044 | .14262, .13820, .14311 | .14131 |
| 16 | 1 | (.2, .2) | .02183 | .02214 | .02328, .02120, .02301 | .02250 |
| 16 | 1 | (1.5, 1.5) | .39838 | .38505 | .38867, .38473, .39112 | .38817 |
| 32 | 2 | (.5, .7) | .13840 | .13781 | .13355, .13421, .13921 | .13566 |

Seed scatter 1-3%; means within 1.6% of the recursion. The third row is the Theta(1)-lr regime in which the stream
rotates (rho_2 would give 1.78).

### 2.6 Finite L (A4) — HEURISTIC asymptotics of the PROVED\* recursion; numbers exact for the limit object

c = c0/L (`a4.py`; rho_1(L) by the deterministic recursion; g_loc = -d ln rho/d ln L between successive L):

| L | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 | 4096 | inf |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eta (.5,.7), c0 = 2 | .13247 | .14447 | .14395 | .14044 | .13781 | .13660 | .13634 | .13652 | .13720 | .13773 | .13840 |
| eta (.5,.7), c0 = .5 | .15217 | .15642 | .15763 | .15820 | .15865 | .15904 | .15938 | .15964 | .16000 | .16019 | .16040 |
| eta (.1,.1), c0 = 2 | .00589 | .00696 | .00677 | .00630 | .00596 | .00576 | .00567 | .00563 | .00561 | .00562 | .00564 |

Structure:  rho_1(L) = rho_1(inf) - C L^-1/2 + b/L + o(1/L).
- Cusp term, **negative**: 1 - (2/pi) arcsin r = (2/pi) sqrt(2(1-r)) and 1 - r = c0^2 gamma^2 |l-l'|/(2 q0 L^2), so
  the own-own kernel loses (2/pi)(c0 gamma/sqrt(q0)) sqrt|tau-tau'| L^-1/2:
    C_direct = (2/pi)(c0 gamma/sqrt q0) eta2^2 int int kappa(tau) kappa(tau') sqrt|tau - tau'| / int (hat + E D^2).
  A second L^-1/2 term of the opposite sign comes through S(tau) (the same cusp lowers the time-1 stream norm and
  raises omega); not put in closed form. Numbers: predicted C_direct = .0515, .0137, .0014 for the three rows;
  recursion (rho(inf) - rho(L)) sqrt L at L = 1024, 2048, 4096: (.0385, .0410, .0427) -> .047 extrapolated;
  (.0128, .0130, .0132); (.0008, .0009, .0011). So the O(L^-1/2) approach from BELOW is confirmed (c0 = .5: C =
  C_direct to 4%; c0 = 2: net C about 9% below C_direct).
- b/L, **positive** in these rows: the O(c^2 l) terms (mu_l, the through-W(0) coherent part, the trained share f
  falling from .182 to .140), i.e. LOOP.md 3.1b's a/(L-1) term. It wins at small L when the lr is small.
- Size: |g_loc| <= 0.04 for L >= 8 at eta = (.5, .7); up to +0.10 (L = 8..32) at eta = (.1, .1), c0 = 2;
  asymptotically g_loc = -(C/(2 rho)) L^-1/2 < 0 (-0.003 at L = 1000). At fixed c0 the T = 1 theory predicts
  essentially g = 0.

Law E proper (`record.out`): c = chat (L J)^-1/2 with J = 1 + (L-1) rho_1(L, c) solved self-consistently
(sigma = (1.2, 1.3), q0 = 1):

| eta | chat | rho_1 at L = 4, 8, 16, 32, 64 | c L at the same L | g_loc (4-8, 8-16, 16-32, 32-64) | g(4->32) |
|---|---|---|---|---|---|
| (.5,.7) | 0.3 | .1565 .1567 .1563 .1561 .1560 | .49 .59 .66 .70 .73 | -.002 +.004 +.003 +.000 | +.001 |
| (.5,.7) | 1 | .1470 .1440 .1375 .1316 .1277 | 1.67 2.00 2.29 2.51 2.66 | +.029 +.066 +.064 +.043 | +.053 |
| (.5,.7) | 3 | .1304 .1206 .1063 .0928 .0823 | 5.1 6.3 7.5 8.6 9.7 | +.113 +.182 +.196 +.173 | +.164 |
| (.3,.3) | 1 | .0502 .0503 .0475 .0437 .0401 | 1.86 2.43 3.06 3.69 4.26 | -.003 +.083 +.122 +.124 | +.067 |
| (.3,.3) | 3 | .0526 .0518 .0457 .0382 .0312 | 5.6 7.3 9.2 11.5 13.9 | +.022 +.181 +.261 +.290 | +.154 |
| (.2,.2) | 3 | .0286 .0301 .0276 .0234 .0190 | 5.8 7.7 10.1 12.9 16.2 | -.074 +.125 +.241 +.302 | +.097 |
| (.1,.1) | 3 | .0086 .0101 .0101 .0092 .0078 | 5.9 8.2 11.2 15.0 19.7 | -.223 -.009 +.138 +.240 | -.031 |
| (.05,.05) | 3 | .0023 .0029 .0031 .0031 .0028 | 6.0 8.4 11.7 16.2 22.1 | -.308 -.114 +.022 +.124 | -.134 |

(chat = 0.3 rows for the smaller lr: |g_loc| <= 0.02.) Mechanism, HEURISTIC: under law E, c L = chat sqrt(L/J) is
not constant before J >> 1: d ln(cL)/d ln L = (1 - rho)/(2J), and rho_1 falls with A = (cL)^2 sigma^2/q0 (Table 1), so
  g_loc ~ |d ln rho_1/d ln A| (1 - rho)/J  + (the fixed-c0 corrections above),
which is transient: it vanishes like 1/J once L >> 1/rho, and the asymptotic drift is the cusp's small negative one.
Answer to the question asked: a weak positive drift g ~ 0.15-0.3 over L = 4..32 is what the T = 1 limit object
itself gives under law E when the makeup is large (cL sigma1 sigma2/sqrt(q0) ~ 8-20) and rho ~ 0.03-0.13; it is a
crossover in c L, not a power law and not the arcsin cusp, and at small makeup theory gives g ~ 0. The row
(.3,.3), chat = 3 (rho .053 -> .038 from L = 4 to 32) is the same size and shape as the measured .072 -> .043; this
is a comparison of magnitudes of a one-step MLP object with a trained transformer, NOT a fit and not a claim about
T >> 1. Prediction that separates the mechanisms: re-measured at fixed c L (pure alpha = 1) the drift should vanish;
and g_loc should fall as L passes 1/rho.

## 3. Piece A5: other probes, embedding, readout, B -> infinity

### 3.1 Probe != train — HEURISTIC limit (alpha = 1) of LIMIT.md 4.5 (PROVED\* at fixed L)

At alpha = 1 the init kernel rho_l(x, x') = rho0 at every depth. The write on a probe x' has the SAME directions
(delta and sign(delta) of the training input; at alpha = 1, delta = r/s is input-independent anyway, see 3.3) and
probe-dependent amplitudes: everything in 2.1 holds with
  omega(tau) -> omega'(tau) = rho0 (1 + A X'(tau))^-1/2      (the probe's time-1 stream against the TRAINING input's
                                                              time-0 stream; X' built from the probe's Ntil', Ktil'),
and no other change: one more kernel variable, rho_1^probe(inf) = Psi(e1, e2, A; rho0), Psi(.; 1) = rho_1(inf).
Closed form at rho0 = 0 (PROVED from the ODE): theta' = 0, the W1 update does not act, kappa' = sigma1/(2 sqrt(2 pi))
(ReLU's mean), so with t = e2^2/(4 pi):  **Psi(e1, e2, A; 0) = t/(1 + t)**, independent of e1 and c0.
Table 2 (`a3.py`), (e1, e2) = (.4167, .5385), A = .25: rho0 = 1, .9, .5, .2, 0: .16195, .13925, .07246, .03832,
.02256 (closed form .02256). Positivity: Psi > 0 for e2 > 0 at every rho0 >= 0 (same proof as Lemma 2).
Statistic: the realized Gram given the training input, integrated over the probe law: numerator and denominator are
each averaged over rho0 = cos(x, x') (pooled E Q/E D over probes). Isotropic Gaussian inputs in fixed input
dimension d: the law of rho0 is the same from every training point, so the realized and pooled statistics coincide
(LIMIT.md 4.6); d -> infinity: rho0 -> 0 and the probe-averaged rho_1 -> t/(1+t), a function of e2 alone.

### 3.2 Trained embedding and trained readout at T = 1

- Readout: no effect on the block writes at T = 1 (the time-1 forward pass does not contain r). PROVED (finite n).
- Embedding, sign step on the stream input, H_1^1 = H_1 - eta_E sign(delta_1): at alpha = 1, delta_1 = delta, so in
  2.1 only omega changes:  omega(tau) = (1 + A X_E(tau))^-1/2 with X_E = X computed with e2 Ktil replaced by
  e2 Ktil + eta_E/(c0 sigma1 sigma2) inside S (the block Gram keeps X). HEURISTIC limit of LIMIT.md 2.6.
  Table 3, (e1, e2, A) = (.4167, .5385, 8.2), q0 = 1: eta_E = 0, .1, .3, 1, 3: .14094, .13548, .12375, .08786, .04790.
  The embedding's own step lowers rho_1 (it rotates the stream at depth 0) and enters as eta_E/sqrt(q0): a new base
  constant. The makeup's denominator becomes ||E_T||^2 = q0 + eta_E^2.

### 3.3 Batch B, and B -> infinity

**Collinearity at alpha = 1 — HEURISTIC limit of a PROVED\* statement.** With a scalar readout,
delta_{L+1}(x_b) = r/s_b and the backward increments have total variance O(c^2 L) -> 0: delta_l(x_b) = r/sqrt(q0) =:
delta for every block and every input. Then for every B (LIMIT.md 5.3 specialised):
  sign(sum_b chi_b delta_i phi(zeta^b)_j) = sign(delta_i) sign(m_j),  m_j := sum_b chi_b phi(zeta_j^b):
the W2 update is again a tensor product; the write of block l on a probe is
  c ( ghat_l + nu_l(x') delta - eta2 kappa_l^B(x') sign(delta) ),   kappa_l^B(x') = E[ sign(m) phi(z_l^1(x')) ],
  z^1(x') = Zhat1(x') - eta1 sign(uhat) Theta[zeta](x'),
  Theta = sqrt(2/pi) (w . c')/sqrt(w^T C w),  w_b = chi_b 1{zeta^b > 0},  C_bb' = <v^b, v^b'>,  c'_b = <v^b, v^1(x')>.
So at alpha = 1, T = 1 the drift of every block lies in span{delta, sign(delta)} for EVERY batch size: the drift
direction is batch-independent and two-dimensional; the batch, the labels and the data law enter only through the
scalar amplitude profiles (nu_l, kappa_l), and the limit Gram is
  the ratio of 2.1 (X(1) over the depth integral of m2 + x) evaluated with these amplitude profiles.
(Vector readout with V outputs: delta^b = sum_o chi_bo r_o/s spans up to min(B, V) Gaussian directions; the own part
is psi(r_.i) = E_j[sign(sum_o r_oi M_oj) y_j], M_oj = sum_b chi_bo phi(zeta_j^b), an odd function of the V-vector of
readout coordinates; all blocks share the same r, and at small lr the same psi, so the own parts are still exactly
parallel across depth.)
At alpha = 1/2 the delta^b are not collinear and LIMIT.md 5.3's B-dimensional nonlinear outer product stays.

**B -> infinity (after n -> infinity) — HEURISTIC.** m_j/B -> mfrak[zeta] := E_x[chi(x) phi(zeta(x))], the population
W2-gradient functional of the unit's time-0 Gaussian process zeta(.) (covariance sigma1^2 k0(x, x'')); likewise
  kappa^inf(x') = E[ sign(mfrak[zeta]) phi(z^1(x')) ],
  Theta^inf[zeta](x') = sqrt(2/pi) E_x[chi(x) 1{zeta(x)>0} k01(x, x')] / ( E_{x,x''}[chi chi'' 1{zeta(x)>0} 1{zeta(x'')>0} k0(x, x'')] )^1/2,
outer expectations over the Gaussian process, inner ones over the data law: deterministic, batch-independent (the
realized and pooled statistics coincide), no closed form in general. Two exact corner cases:
- chi of one sign (or labels independent of inputs with E chi != 0): phi >= 0 gives sign(mfrak) = sign(E chi) for
  every unit, so kappa^inf(x') = E phi(z^1(x')): the FULL ReLU mean, sigma1/sqrt(2 pi) at small lr for every probe,
  against sigma1 (1 + rho0)/(2 sqrt(2 pi)) at B = 1. The own-part amplitude doubles for uncorrelated probes.
- E[chi | x] = 0 (balanced labels independent of inputs): mfrak = 0, the sign is set by the O(B^-1/2) batch
  fluctuation, which is asymptotically independent of zeta(x'): kappa^B = O(B^-1/2), the coherent own part vanishes.
  The population-gradient limit exists only where the population gradient is nonzero; this is the T = 1 form of
  P162's batch-history obstruction.
Not checked numerically (B >= 2 was not simulated here, except that S positions of one sequence act as a batch of
size S for MLP blocks: `mixed.py`, "MLP only (S = 4)", section 4.6).

## 4. Piece B: attention blocks

### 4.0 Model and the engine's convention

S positions i = 1..S (fixed), stream h_{l,i} in R^n, v_i = h_i/rms(h_i). Single head, d_head = n:
  q_i = W_Q v_i, k_j = W_K v_j, A_ij = <q_i, k_j> := q_i . k_j / n,  p_i. = softmax_j A_ij (optionally masked),
  val_j = W_V v_j,  m_i = sum_j p_ij val_j,  g_i = W_O m_i,  U_{l,i} = c g_i,  h_{l+1,i} = h_{l,i} + c g_i.
W_Q, W_K, W_V, W_O iid N(0, sigma_.^2/n). Loss sum_i loss(f_i, y_i), f_i = (1/n) r . N(h_{L+1,i}) (scalar readout
shared by positions), chi_i = loss'(f_i, y_i) (zero where there is no loss). Backward vectors carry chi:
Delta_{l,i} := n dLoss/dh_{l,i}; Delta_{L+1,i} = chi_i r/s_i. Sign step, per-entry lr eta_./n.
Gram: G_ll' = (1/S) sum_i <U_{l,i}, U_{l',i}> (stream metric pooled over positions), rho_1 as before.
Convention (cited, not from memory): the engine scales logits by 1/d_head when d_head grows (README.md:60-63;
tests/references.py:457 `ATTENTION_LOGIT_SCALE = n(-1)` for TP5, u-muP, Bordelon et al., Modula;
tests/golden/derivation/transformer.txt:159 `factors={'scores0': n^-1, ..}`, :27 `forward scores0: n^(-1/2)`,
:61 `delta scores0: 1`); papers: docs/papers/tp5.md:46 (1/d attention), :149 (zero-init W^q, "exactly 0 as
d_head -> infinity"), completep.md:46, multihead_limits.md:98,107. The attend primitive reads init weights as spread
over the keys (tensor_engine/primitives/attend.py:146-151) and treats zero init logits as a case
(attend.py:312-314). So at init A_ij = Theta(n^-1/2) -> 0 and **p_ij = P_ij, uniform over the visible keys**
(P = 11^T/S, or causal P_ij = 1{j<=i}/i). With 1/sqrt(n) logits instead, A_ij would be Theta(1) Gaussians at init
and the softmax would be a nonlinear function of S^2 random scalars: not treated (4.8).

### 4.1 Init with fixed P — PROVED\* (linear Gaussian recursions)

x_i := sum_j P_ij v_j (the mixed input), zeta_i := W_V x_i, g_i = W_O zeta_i, gamma_A^2 := sigma_V^2 sigma_O^2.
K_l(j,j') := <h_{l,j}, h_{l,j'}>, D_l = diag(K_l)^1/2, rho_l = D^-1 K D^-1, Lam_l := P rho_l P^T = (<x_i, x_i'>).
  forward:  K_{l+1} = K_l + c^2 gamma_A^2 Lam_l            (the write is correlated ACROSS positions: sigma_O^2
                                                            sigma_V^2 Lam_ii'; it is orthogonal across blocks)
  backward: Delta_{l,j} = Delta_{l+1,j} + (c/s_j) betahat_{l,j},  betahat_j = Zhat^{W_V^T ubar_j},
            ubar_j = sum_i P_ij uhat_i,  uhat_i = W_O^T Delta_{l+1,i},
            Pi_l := (<Delta_{l,j}, Delta_{l,j'}>) = Pi_{l+1} + c^2 gamma_A^2 D_l^-1 P^T Pi_{l+1} P D_l^-1,
            independent increments downward: E[Delta_{l,j} Delta_{l',j'}] = Pi_{max(l,l')}(j, j').
The Q/K path contributes nothing to the backward pass at init: dLoss/dA_ij = c p_ij eps_ij with
eps_ij := <uhat_i, val_j - m_i> -> 0 (4.3).
**(B3) Backward kernel, uniform non-causal attention, closed form — PROVED\*.** P = 11^T/S; all positions have the
same norm q_l; let T_l := S^-2 sum_jj' K_l(j,j') = q_l rhobar_l (rhobar = mean of the normalised kernel over all
position pairs, diagonal included) and pibar_l := S^-2 sum_jj' Pi_l(j,j'). Then
  q_{l+1} = q_l + c^2 gamma_A^2 rhobar_l,   T_{l+1} = T_l (1 + c^2 gamma_A^2/q_l),   q_l - T_l = q0 (1 - rhobar_0)
  (conserved: every position receives the same write, rank collapse rhobar_l = 1 - q0 (1 - rhobar_0)/q_l),
  pibar_l = pibar_{l+1} (1 + c^2 gamma_A^2/q_l),  so  pibar_l T_l = pibar_{L+1} T_{L+1}   (the analogue of p_l q_l = R),
  Delta_{l,j} = Delta_{L+1,j} + (common Gaussian vector),  Pi_l(j,j') = Pi_{L+1}(j,j') + pibar_l - pibar_{L+1},
  with a scalar readout Pi_{L+1}(j,j') = chi_j chi_j' p_top, pibar_{L+1} = chibar^2 p_top (chibar = mean_i chi_i):
  cos(Delta_{l,j}, Delta_{l',j'}) = [chi_j chi_j' + chibar^2 (T_{L+1}/T_{max(l,l')} - 1)]
        / sqrt( [chi_j^2 + chibar^2 (T_{L+1}/T_l - 1)] [chi_j'^2 + chibar^2 (T_{L+1}/T_l' - 1)] ).
Uniform attention transports only the position-MEAN gradient dbar_l := S^-1 sum_i Delta_{l,i}; dbar has independent
increments with cos(dbar_l, dbar_l') = sqrt(T_min/T_max) (the MLP's sqrt(q_min/q_max) with T for q); if chibar = 0
the attention blocks neither transmit nor receive any gradient. alpha = 1/2: depth-scale kernel
(T(tau) solves q T' = c0^2 gamma_A^2 T); alpha = 1: r -> 1, Delta_{l,j} -> chi_j delta.

### 4.2 T = 1 with uniform non-causal attention: exact reduction — PROVED\*  (B1, B2 for W_O and W_V)

With P = 11^T/S (at time 0 and at time 1, see 4.3 for when the latter holds): x_i = xbar := mean_j v_j and
zeta_i = zeta for all i, so  dLoss/dW_O = (c/n) sum_i Delta_{l+1,i} (x) zeta = (c S/n) dbar_{l+1} (x) zeta and
dLoss/dW_V = (c S/n) ubar (x) xbar, ubar = W_O^T dbar_{l+1}: both rank one. Therefore:

**Theorem B.** A uniform-attention block is, exactly, a two-matrix block with phi = identity acting on the position
mean xbar (norm^2 rhobar_l), with backward vector dbar_{l+1}, writing the same vector at every position. LIMIT.md
2.1-2.2 hold verbatim with phi = id, sigma1 -> sigma_V, sigma2 -> sigma_O, delta -> dbar, p -> pibar, and
  lam_l := <xbar^0_l, xbar^1_l>   (time-0 against time-1 mean input; = T01_l/(s_l S_l), T01_{l+1} = T01_l + c^2 gamma_A^2 lam_l),
  theta_l = sqrt(2/pi) lam_l/sqrt(rhobar_l),   z^1 := W_V^1 xbar^1 = Zhat1 + mu_l ubar - eta_V theta_l sign(ubar),
  write: U_{l,i} = c ( ghat^1_l + D_l ),   D_l = nu_l dbar_{l+1} - eta_O kappa_l sign(dbar_{l+1}),
  kappa_l = <sign(zeta), z^1> = sigma_V sqrt(2/pi) lam_l/sqrt(rhobar_l)                  [own part of W_O],
  nu_l = sigma_O^2 mu_l - eta_V theta_l sigma_O sqrt(2/(pi pibar_{l+1}))                [W_O(0) on W_V's own part + mu],
  mu_l = (c^2 sigma_V^2/(S_l s_l)) sum_{k<l} [nu_k - eta_O kappa_k sqrt(2/(pi pibar_{k+1}))]   [W_V(0) re-reading lower drifts],
  noise: ghat^1_l ~ N(0, sigma_O^2 E (z^1)^2), E (z^1)^2 = sigma_V^2 <xbar^1, xbar^1> + mu^2 sigma_O^2 pibar
         + 2 |mu| eta_V theta sigma_O sqrt(2 pibar/pi) + eta_V^2 theta^2.
- (B1) **Confirmed, PROVED\***: the noise part ghat^1_l (all Zhat of W_O(0)) is orthogonal to the noise of every other
  block and to every drift, for any P and any mix of block types (distinct last matrices; hats of W_O are
  independent of hats of W_O^T). Within a block it is correlated across positions (sigma_O^2 <m^1_i, m^1_i'>), which
  the position-pooled Gram never sees off the diagonal.
- (B2) own part of W_O: along sign(dbar_{l+1}), amplitude kappa_l proportional to the OVERLAP lam_l of the mean
  input before and after the step. There is no activation mean to carry it: unlike the MLP's kappa (Lemma 2),
  kappa_l -> 0 if the stream rotates away. Own part of W_V: -eta_V theta_l sign(ubar) in the value space, of which
  W_O(0) keeps a coherent share 2/pi along dbar_{l+1} (energy (4/pi^2) eta_V^2 theta^2 sigma_O^2 against the
  incoherent (2/pi) eta_V^2 theta^2 sigma_O^2 that goes to the noise; the MLP's share is 1/pi).
- Signs (PROVED, same induction as Lemma 1 with phi = id, chibar > 0 w.l.o.g.): lam_l > 0, mu_l <= 0, nu_l <= 0,
  D_l = -psi_l(dbar_{l+1}) with psi_l odd nondecreasing, every pair kernel >= 0,
  E[D_l D_l'] >= eta_O^2 kappa_l kappa_l' (2/pi) arcsin sqrt(T_{min+1}/T_{max+1}) > 0.
  What does NOT transfer from Theorem A: the uniform-in-c lower bound (no floor for kappa_l). See 4.5.
- H heads, fixed H, d_head = n/H: at uniform attention sum_h W_O^h P W_V^h v = [W_O^1..W_O^H][W_V^1; ..; W_V^H] xbar
  is the single-head block with the concatenated Gaussian matrices, and the entrywise sign step acts on the same
  entries: identical at any n (PROVED), provided all heads have the same P (true at T = 1 in the smoothed
  convention).
General P (causal, masked), any c: the gradients are sums over S positions, not rank one; the own parts are
"Lam-normalised" (Gaussian inputs, LIMIT.md 5.3's W1 formula applied to both matrices because the block is linear):
  own W_O at position i: -eta_O sigma_V sqrt(2/pi) (lam^1 Delta)_i/sqrt(Delta^T Lam Delta),  Delta = (Delta_{l+1,i'})_i'
  own W_V in value space: -eta_V sqrt(2/pi) (lam^1 uhat)_i/sqrt(uhat^T Lam uhat),   lam^1_ii' := <x^0_i', x^1_i>,
coordinatewise odd 0-homogeneous functions of S Gaussians (PROVED\*); the Gram needs S-dimensional quadrature unless
the Delta_i are collinear (alpha = 1, 4.4).

### 4.3 The Q/K updates at T = 1: settled, with a failure of the limit exchange

Gradient: dLoss/dW_Q = (c/n) sum_i dq_i (x) v_i, dq_i = sum_j E_ij k_j, E_ij = p_ij eps_ij,
eps_ij = <uhat_i, val_j - m_i>; similarly W_K with dk_j = sum_i E_ij q_i.
(i) **PROVED (finite n, exact).** Conditionally on the streams and backward vectors, sqrt(n) <uhat_i, W_V v_j> is
    exactly Gaussian with covariance sigma_V^2 <uhat_i, uhat_i'> <v_j, v_j'> (W_V is independent of uhat = W_O^T Delta
    and of v). So eps = n^-1/2 Ghat with Ghat a nondegenerate centred Gaussian S x S matrix (rows centred by P), unless
    all visible v_j coincide. The Q/K gradients are n^-1/2 smaller than the W_V, W_O gradients and have a RANDOM
    direction that does not concentrate.
(ii) **PROVED\* (smoothed sign, or Adam with eps > 0 fixed on the hidden-gradient scale c/n — the engine's eps rule,
    LOOP.md 1.1).** Q(g) -> Q(0) = 0: W_Q, W_K do not move at T = 1 in the limit; the attention is uniform at time 0
    and time 1; the write is unaffected at every order in (eta_Q, eta_K), not merely at second order.
    (TP V's zero-init W_Q, tp5.md:149, makes dLoss/dW_K vanish exactly at step 1 and changes nothing else.)
(iii) **Exact sign (eps = 0) at finite n: Theta(1) random update; the write changes at FIRST order.** sign() of the
    n^-1/2 gradient is a full step: (dW_Q v^1_i)_a = -eta_Q sqrt(2/pi) (X_a . c^1_i)/sqrt(X_a^T rho^0 X_a) with
    X_a = E k_.a (HEURISTIC: TP calculus conditional on Ghat; outside the Master Theorem, whose scalars must
    converge), so the time-1 logits are
      A^1_ij = -eta_Q sqrt(2/pi) E_k[ (c^1_i . E k) k_j / sqrt(k^T E^T rho^0 E k) ]
               -eta_K sqrt(2/pi) E_q[ (c^1_j . E^T q) q_i / sqrt(q^T E rho^0 E^T q) ] + O(eta_Q eta_K),
    k ~ N(0, sigma_K^2 rho^0), q ~ N(0, sigma_Q^2 rho^0): Theta(1), homogeneous of degree 0 in E, i.e. a function of
    the DIRECTION of the random matrix Ghat. Simulation (`qk.py`; S = 4, L = 4, eta_Q = eta_K = .5, sigma_Q = sigma_K
    = 1): max |E_ij| sqrt(n) = .43, .53, .33, .41 at n = 300, 600, 1200, 2400 (so E ~ n^-1/2), while the rms centred
    time-1 logit is .14, .17, .17, .17 (three seeds each within +-.02): it does NOT decay with n, and the logit
    matrices of two seeds have opposite sign patterns. FALSE: "at T = 1 the Q, K updates change the write only at
    second order" (true only as "not at all" in convention (ii)).
(iv) Consequence for the Gram (PROVED\* structure, conditional on the time-1 attention P^1): Q/K have NO drift
    direction of their own at T = 1. Their effect goes through W_O(0) W_V(0) (P^1 - P) v, a hat of W_O, hence into the
    DIAGONAL (noise energy sigma_O^2 <m^1_i, m^1_i>) and into the scalar overlaps lam^1 that set the own-part
    amplitudes. Under (iii) rho_1 therefore fluctuates from seed to seed at relative order eta_QK even at infinite
    width, with zero first-order mean (Ghat -> -Ghat flips A^1); with H heads the fluctuation averages like H^-1/2.
    Simulation: rho_1 with exact-sign Q/K at n = 2400: .2494, .2487, .2470; frozen Q/K: .2382, .2477, .2687 (L = 4;
    the difference is inside the seed scatter at these lr).
(v) The exchange "eps -> 0 of the limit object" versus "n -> infinity at eps = 0", which LIMIT.md expects to be
    harmless for the MLP, is NOT harmless for Q/K at T = 1: (ii) and (iii) differ at order one. Everything below uses
    convention (ii) (P^1 = P); under (iii) replace P by the realized P^1 in the time-1 quantities.
    For the engine: its own/delta `scores: 1` (transformer.txt:61,95) is the aligned steady state; at step 1 from a
    1/d-scaled Gaussian init the score gradient is n^-1/2 below that scale, so with the engine's eps the first Q/K
    step is suppressed by n^-1/2 and with eps = 0 it is a full-size random step. (Observation, no engine change
    implied.)

### 4.4 alpha = 1, general P, scalar readout — HEURISTIC limit; checked by simulation (4.6)

Delta_{l,i} -> chi_i delta (4.1), so all sums over positions factor: sign(sum_i Delta_i (x) zeta_i) =
sign(delta) (x) sign(sum_i chi_i zeta_i). With
  w_i(tau) := (lam^1(tau) chi)_i / sqrt(chi^T Lam chi),   a_V := eta_V sigma_O (2/pi),   a_O := eta_O sigma_V sqrt(2/pi),
  Xi := a_V^2 + 2 sqrt(2/pi) a_V a_O + a_O^2 = gamma_A^2 Xit,   Xit = (4/pi^2) e_V^2 + (8/pi^2) e_V e_O + (2/pi) e_O^2,
the attention drift at position i is  D^A_i = -w_i(tau) [a_V dbar + a_O sign(dbar)]  (dbar = delta/sqrt p), EXACT in
the lr (the block is linear; the lr enters otherwise only through lam^1). Stream and kernels:
  H_j(tau) = H_{1,j} - c0 W_j(tau) [a_V dbar + a_O sign dbar],  W_j' = w_j,
  S_j^2 = q0 + c0^2 Xi W_j^2,  <v^0_j', v^1_j> = rho^0_j'j sqrt(q0)/S_j,  lam^1 = P (<v^0_j', v^1_j>)^T P^T,
  rho^1_jj' = (q0 rho^0_jj' + c0^2 Xi W_j W_j')/(S_j S_j'),  Lam^1 = P rho^1 P^T,
  **rho_1^attn(inf) = Xi sum_i W_i(1)^2 / int_0^1 sum_i [ gamma_A^2 Lam^1_ii + ((2/pi) sigma_O^2 eta_V^2 + Xi) w_i^2 ] dtau.**
An S-dimensional ODE, no quadrature (`attn.limit_attn`).

### 4.5 (B4) Attention-only stack, uniform attention: closed form — HEURISTIC limit of Theorem B; PROVED as ODE solution

w_i = w = sqrt(rhobar)/sqrt(1 + b W^2) at every position, b := A_A Xit, A_A := c0^2 gamma_A^2/q0, rhobar = rhobar_0:
  W_1 solves   W_1 sqrt(1 + b W_1^2) + asinh(sqrt(b) W_1)/sqrt(b) = 2 sqrt(rhobar),
  **rho_1^attn(inf) = Xit W_1^2 / ( 1 + [(1 + k1) rhobar - 1] asinh(sqrt(b) W_1)/sqrt(b rhobar) ),   k1 := (2/pi) e_V^2 + Xit.**
(den = int [(rhobar + b W^2) + k1 rhobar]/(1 + b W^2) dtau, change of variable dtau = sqrt(1 + b W^2) dW/sqrt(rhobar).)
- c0 -> 0 (b = 0):  rho_1^attn = Xit/(1 + (2/pi) e_V^2 + Xit), exact at every lr, INDEPENDENT of the data (rhobar
  cancels: write noise and drift both scale with rhobar). Small lr: rho = Xit = (4/pi^2) e_V (e_V + 2 e_O) +
  (2/pi) e_O^2, exactly twice the MLP's rho_2 at equal relative steps (no ReLU half).
- e -> infinity at b = 0: rho -> Xit/((2/pi) e_V^2 + Xit) < 1 (e_V = e_O: 0.744): W_V's incoherent energy caps it.
- trained makeup^2 = b W_1^2: for large b, makeup^2 ~ 2 sqrt(b rhobar): the attention stream SELF-LIMITS (amplitude
  ~ overlap ~ 1/makeup), makeup grows like sqrt(c0), not c0.
Table 4 (`closed.py`), rho_1^attn(inf):

| (e_V, e_O) | rhobar | A_A=0 | .25 | 1 | 4 | 16 | 100 |
|---|---|---|---|---|---|---|---|
| (.1, .1) | 1 | .01807 | .01805 | .01797 | .01766 | .01663 | .01289 |
| (.1, .1) | .1 | .01807 | .01805 | .01797 | .01765 | .01650 | .01160 |
| (.3636, .5556) | 1 | .27626 | .27026 | .25552 | .21965 | .16416 | .09147 |
| (.3636, .5556) | .475 | .27626 | .27017 | .25450 | .21387 | .15034 | .07528 |
| (.3636, .5556) | .1 | .27626 | .27008 | .25336 | .20556 | .12655 | .04881 |
| (1, 1) | 1 | .53093 | .51047 | .46968 | .39347 | .29523 | .17191 |
| (1, 1) | .1 | .53093 | .50886 | .45597 | .34019 | .20346 | .08635 |
| (4, 4) | 1 | .72601 | .66926 | .60827 | .53199 | .44702 | .32800 |

Law E for attention-only stacks (HEURISTIC scaling; the closed form is derived for c L = Theta(1) only): at fixed L,
any c, the pair kernels are >= 0 (4.2) but rho_1 is not bounded below uniformly in c: for c L >> 1 the overlap decays,
rho_1 ~ 1/(cL) and makeup ~ sqrt(cL). With c = L^-alpha: rho_1 ~ L^(alpha-1), J ~ L^alpha, and c = (L J)^-1/2 =
L^-(1+alpha)/2 equals L^-alpha only at alpha = 1; makeup ~ L^((1-alpha)/2) (alpha = 1/2: L^1/4, against the MLP's
L^1/2). So alpha = 1 is again the only self-consistent exponent, by a different mechanism (self-limiting overlap, not
an amplitude floor), and it is not a theorem: OPEN to prove (needs the non-collinear regime c^2 L = Theta(1)).

### 4.6 (B4) Mixed stacks — HEURISTIC limit (alpha = 1); checked by simulation

At alpha = 1 every block, of either type, sees Delta_{.,i} = chi_i delta, so every drift is
  D_{l,i} = -[ al_{l,i} dbar + be_{l,i} sign(dbar) ],
  attention:  al = a_V w_i,  be = a_O w_i  (4.4);
  MLP block on S positions (positions act as a batch of size S, 3.3): al_i = nbar_i, be_i = eta2 kappa_i,
    kappa_i = E[ sgn phi(z^1_i) ],  sgn = sign(sum_i' chi_i' phi(zeta_i')),
    nbar_i = sigma2 sqrt(2/pi) E[ phi(Zhat1_i + eta1 Th_i) - phi(Zhat1_i - eta1 Th_i) ]/2,
    Th_i = sqrt(2/pi) (w . c^1_.i)/sqrt(w^T rho^0 w),  w_i' = chi_i' 1{zeta_i' > 0},
    (zeta, Zhat1) Gaussian with Cov(zeta_i', zeta_i'') = sigma1^2 rho^0, Cov(zeta_i', Zhat1_i) = sigma1^2 <v^0_i', v^1_i>:
    an S-dimensional Gaussian integral over 2^S activation patterns (no closed form for S >= 2; kappa_i, nbar_i can
    have either sign when the chi_i have mixed signs).
Unit = block as the engine counts (attention + MLP summed into one depth unit): amplitudes add, al^unit = al^A + al^M,
be^unit = be^A + be^M (the two sub-blocks see the same stream up to O(1/L)); the two noises add (independent last
matrices); the coherent cross term E[D^A D^M] lands on the unit's DIAGONAL. With cal_i(tau) = int al_i,
cbe_i(tau) = int be_i over all units in depth order:
  K^1_jj' = q0 rho^0_jj' + c0^2 [cal_j cal_j' + sqrt(2/pi)(cal_j cbe_j' + cal_j' cbe_j) + cbe_j cbe_j'],
  **rho_1(inf) = sum_i [cal_i(1)^2 + 2 sqrt(2/pi) cal_i(1) cbe_i(1) + cbe_i(1)^2]
                 / int_0^1 sum_i [ noise_i(tau) + al_i^2 + 2 sqrt(2/pi) al_i be_i + be_i^2 ] dtau,**
  noise_i = gamma_A^2 Lam^1_ii + (2/pi) sigma_O^2 eta_V^2 w_i^2 (attention) + sigma2^2 E phi(z^1_i)^2 (MLP).
"MLP blocks then attention blocks": the same formula with the block type switching at tau*; the attention part
starts from the stream already rotated by the MLP part (its overlap lam^1, hence its amplitude, is lower).
The pair kernel between ANY two units is the product form above with r = 1: a mixed stack is as coherent as a pure
one; what changes is the amplitude profile over depth and positions.
Verification (`mixed.out`; S = 4, rho^0 = .3 off-diagonal, chi = (1, -.5, 2, 1), sigma_V, sigma_O, sigma1, sigma2 =
1.1, .9, 1.2, 1.3, eta_V, eta_O, eta1, eta2 = .4, .5, .5, .7, c0 = 1.5 per branch, L = 16 units, n = 1500, seeds
1-3; limit by 100 midpoint steps and 10^5 Gaussian samples):

| stack | limit (L = inf) | finite n, 3 seeds | mean |
|---|---|---|---|
| attention only | .2350 | .2375, .2335, .2452 | .2387 |
| MLP only, S = 4 (positions as a batch) | .1113 | .1086, .1115, .1096 | .1099 |
| interleaved, unit = attention + MLP | .2262 | .2369, .2345, .2324 | .2346 |
| MLP blocks (8) then attention blocks (8) | .1471 | .1541, .1497, .1570 | .1536 |
| chi = (1,1,1,1): MLP only, S = 4 | .1396 | .1383, .1401, .1399 | .1394 |
| chi = (1,1,1,1): interleaved | .2507 | .2582, .2545, .2556 | .2561 |

Depth convergence of the interleaved case (`mixed32.py`, n = 1200, means of 3 seeds): L = 8: .2397; L = 16: .2346;
L = 32: .2252 (seeds .2265, .2202, .2291) against the limit .2262.

Agreement 1-4.5% at L = 16, 0.5% at L = 32 for the interleaved case: the residual is finite depth. The 'MLP then
attention' row (4.4% at L = 16) was not rerun at L = 32. Attention-only, n = 1200 (`attn.py`): uniform, e = (.4, .5): ODE .2350, closed form .2350, finite .2226,
.2271, .2362; e = (.15, .2): .0567 against .0505, .0502, .0586; causal P, e = (.4, .5): S-dim ODE .2071 against
.2045, .2033, .2112.

### 4.7 (B5) Data-law inputs and the statistic

- What enters at T = 1 (one sequence, convention 4.3(ii)): the realized position kernel rho^0_jj' of the sequence at
  the stream input (token identities, tied/position embeddings: for independent Gaussian token embeddings
  rho^0_jj' = 1{token_j = token_j'}), through Lam = P rho^0 P^T and lam^1; and the vector of loss derivatives chi
  (signs AND relative sizes, because signs of position sums are taken: unlike the MLP at B = 1, s does not cancel).
  Uniform non-causal attention only: rhobar (the sequence's collision frequency, >= 1/S) and the requirement
  chibar != 0; at c0 -> 0 not even rhobar. MLP blocks on S positions: the full rho^0 and chi (2^S patterns).
- Statistic: the limit is the REALIZED Gram, conditional on the realized sequence(s) and labels, with the stream
  metric averaged over positions (and over probe tokens if the probe is another sequence: then lam^1 and the MLP
  kernels are cross-sequence kernels, directions unchanged, as in 3.1). Pooled over sequences = ratio of averaged
  numerator and denominator over the law of (rho^0, chi). They coincide when rho^0 and the sign pattern of chi are
  the same for every sequence, or as S -> infinity with iid tokens (rhobar -> sum_t pi_t^2), or B -> infinity (3.3).
- Under exact sign (4.3(iii)) there is additional seed randomness (the direction of Ghat per block and head) that
  no data law removes.

### 4.8 (B6) What fails or stays OPEN

- T >= 2. At T = 2 the logits are Theta(1) in every convention: eps_ij = <uhat^1_i, val^1_j - m^1_i> != 0 because W_O
  and W_V moved coherently (uhat^1 contains sign(zeta)-type terms, val^1 contains sign(ubar)-type terms), so Q/K
  move deterministically at step 2 and p^2 = softmax of Theta(1) scalars that are bilinear moments of non-Gaussian
  vectors. The TP limit exists for the smoothed model (PROVED\*: scalars + Avg, tp4b.md:106-112) but the reduction
  of 4.2 (rank-one gradients, position-mean) is lost, the backward pass acquires the Q/K path, and nothing is in
  closed form. OPEN; computable by particles at fixed (L, S, T).
- Exact sign at T = 1: non-self-averaging attention (4.3(iii)); a law for rho_1 (over Ghat) rather than a number.
  The conditional-TP step is HEURISTIC. OPEN: a theorem for sign of vanishing scalars' gradients.
- General P with c^2 L = Theta(1) (alpha = 1/2): S-dimensional nonlinear outer products for both matrices; pair
  kernels have no arcsin form; positivity of the pooled pair kernel sum_i w_i(tau) w_i(tau') for causal P at
  Theta(1) lr is not proved (true at small lr: |Lam chi|^2/(chi^T Lam chi) >= 0).
- Uniform lower bound J >= 1 + c1 (L-1) for stacks containing attention: OPEN (4.5); for mixed stacks the MLP blocks'
  floor (Lemma 2 needs chi of one sign when S >= 2: with mixed signs kappa_i can vanish or change sign) is also not
  available in general.
- Long sequences (S growing with n or L), sharp or sink attention, heads growing at fixed d_head (logit factor 1,
  tests/references.py:460: Theta(1) random logits at init, non-uniform random P at time 0), 1/sqrt(d) logits,
  vector readouts with loss-dependent direction mixing across positions, B >= 2 sequences: not treated.
- Joint (n, L) limits and the L -> infinity limits are HEURISTIC throughout (LIMIT.md 8).

## 5. Status table

| claim | status |
|---|---|
| Lemmas 1-3, Theorem A (rho_1 >= c1 for every c, L; c = Theta(1/L) forced; makeup ~ L^(1-alpha)) | PROVED (limit object; T = 1, B = 1, probe = train, eta2 > 0) |
| same with eta2 = 0, or T >= 2, or B >= 2 | OPEN |
| rho_1(inf)(e1, e2, A) system 2.1; no R / loss / data dependence | HEURISTIC limit of PROVED\*; verified (2.5) |
| expansion rho_2 + rho_3, c0 at order e^3 | PROVED from the ODE; verified |
| e2 -> inf limit 1; e1 -> inf (A = 0) limit 1/(1+2 pi) | PROVED from the ODE; other large-lr limits OPEN |
| finite L: -C L^-1/2 (C_direct explicit) + b/L | HEURISTIC; numerics exact for the limit object |
| law-E drift g_loc table; crossover mechanism | exact numerics of the limit object; mechanism HEURISTIC; comparison with real runs NOT a finding |
| probe != train (Psi, closed form at rho0 = 0), embedding, readout | HEURISTIC limit of PROVED\*; readout PROVED |
| alpha = 1: drift in span{delta, sign delta} for every B; B -> inf functionals | HEURISTIC; not simulated for B >= 2 inputs |
| attention init recursions, backward kernel 4.1 | PROVED\* |
| Theorem B (uniform attention = linear block on the position mean), signs, heads | PROVED\* (convention 4.3(ii)) |
| Q/K gradient law (i); frozen in the smoothed limit (ii) | PROVED; PROVED\* |
| exact-sign Q/K: Theta(1) random logits at T = 1, first-order effect | simulation + HEURISTIC formula; "second order" FALSE |
| attention-only closed form 4.5; S-dim ODE 4.4; mixed formula 4.6 | HEURISTIC limits; verified by finite-n simulation (1-4%) |
| law E for attention stacks (alpha = 1 by self-limiting overlap) | HEURISTIC; uniform bound OPEN |
