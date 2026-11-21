# ATTN2.md — round 2, target 4: what holds for attention-only and mixed MLP + attention stacks at one sign step

Nothing in the repo was edited or run (no pytest, no lake). Scripts and raw outputs are beside this file
(`<scratchpad>/r2/attn/`):
`rec.py` (exact fixed-L limit recursion, uniform attention, deterministic; explicit bounds; law-E solver),
`ode.py` (alpha = 1 limit for MLP / attention / mixed units on S positions), `sim.py` (finite n, **torch autograd**,
no hand-written backward: independent of round 1's `attn.py` / `mixed.py`), `t1..t6.py` (drivers),
`t2.out, t3.out, t4a/b/c.out, t5.out, t5_first.out` (outputs). Compute used: about 31 minutes, at most 2 threads.

## 0. Labels, setting, verdict

Labels. **PROVED (recursion)**: elementary proof about the width-first limit recursion at fixed L (the recursion
itself is round 1's PROVED\*: Master Theorem for the smoothed model, exchange with exact sign / ReLU not proved;
section A.1 re-derives it and D.1 checks it against a real network). **PROVED (ODE)**: proof about the alpha = 1
depth-continuum system (c = c0/L, L -> infinity), whose derivation from the recursion is HEURISTIC.
**PROVED (finite n)**: exact at finite width. **HEURISTIC**, **NUMERICAL** (n, L, S, seeds stated), **OPEN**, **FALSE**.

Setting. Width first. Pre-norm residual stack, S positions, h_{l+1,i} = h_{l,i} + c * write. Attention sub-block:
single head, d_head = n, logits q.k/n (uniform at init), write W_O sum_j p_ij W_V v_j. MLP sub-block:
W_2 relu(W_1 v_i). Unit = one sub-block or attention + MLP (writes summed: the engine's depth unit). Entries
N(0, sigma^2/n), per-entry step eta/n, relative steps e = eta/sigma. Frozen embedding (norm^2 q0, position kernel
rho^0_jj'), frozen scalar readout shared by positions, f_0 -> 0, loss derivative chi_i per position (linear loss in
the simulations). One step u = g/(|g| + eps). Gram of unit writes pooled over positions; J = Q/D,
rho_1 = (J - 1)/(L - 1). Law E: c = c_hat (L J)^-1/2. Throughout
x := c L gamma/sqrt(q0) (init-scale makeup if all writes were aligned), y := c^2 L gamma^2/q0 = x^2/L.

Verdict (details and labels below).
1. **Mixed-sign positions (C).** FALSE: "Theorem A's amplitude floor holds for S >= 2 positions whatever the signs
   of chi". The ReLU-mean floor is the product (ReLU mean) x (sign-mean sbar), sbar := E sign(sum_i chi_i relu(zeta_i))
   over the unit's init pre-activations. sbar = 1/2 at S = 1, sbar >= 1/2 for one-signed chi, and sbar = 0 for
   sign-balanced configurations (S = 2, chi = (1, -1), any kernel). PROVED (ODE): one-signed chi gives a floor
   uniform in c0 for every unit containing a ReLU MLP (attention sub-block included); sbar = 0 gives
   rho_1 <= K/c0 -> 0. HEURISTIC + NUMERICAL: the large-makeup value is e2^2 sbar^2/(2 pi) over the unit's incoherent
   energy; the attention sub-block contributes only incoherent energy there (it dilutes, it does not help).
2. **Attention-only (A).** PROVED (recursion), every L >= 2 and c > 0: k_-/(1 + b_- x) <= rho_1 <= min(1, k_+/x) for
   y bounded (explicit constants, 1188-point grid check, no violation). So no floor uniform in c, the 1/(1 + b x)
   shape is exact up to constants, and on every law-E trajectory c L is bounded above and below uniformly in L
   (PROVED): the coherent exponent is the only self-consistent one. Existence of the fixed point PROVED; uniqueness
   PROVED (ODE), NUMERICAL at finite L (60 loops, always one root, g monotone). Round 1's closed form at A > 0
   re-derived and confirmed.
3. **Q/K (B).** Round 1's attribution is FALSE: the engine ships W_q / W_k eps = n^-3/2 against n^-1 for W_v / W_o
   (same lr n^-1), i.e. eps sized at the Q/K step-1 gradient, "so it damps no step". Under the shipped eps step 1 is
   in the MOVING regime (random, Theta(1) logits, not self-averaging), not the frozen one. NUMERICAL confirmation
   of all three regimes, n = 256..4096. The effect on rho_1 is inside seed scatter.
4. **No data-free statement.** Two label configurations with identical constants and different law-E depth
   exponents exist for non-causal attention-only stacks (mean loss derivative zero: exponent 1/2; nonzero: 1).

---

## C. Mixed stacks and S >= 2 positions (priority)

### C.1 The limit object used — alpha = 1, scalar readout, uniform attention (re-derived; HEURISTIC limit)

c = c0/L, L -> infinity: backward vectors are collinear, Delta_{l,i} -> chi_i delta, with dhat := delta/sd(delta).
Every sub-block's drift at position j is D_j = -[al_j dhat + be_j sign(dhat)]. Time-1 stream:
H_j(tau) = h_j - c0 [Cal_j dhat + Cbe_j sign(dhat)], (Cal, Cbe) = int_0^tau (al, be). With the positive definite
form M = [[1, sqrt(2/pi)], [sqrt(2/pi), 1]] (Gram of (dhat, sign dhat)) and |v|_M^2 = v^T M v:

    S_j^2 = q0 + c0^2 |C_j|_M^2,   omega_j := sqrt(q0)/S_j in (0, 1],   <v^0_j', v^1_j> = rho^0_j'j omega_j.

So the time-0 / time-1 overlap of position j is the single scalar omega_j: Zhat1_j = omega_j zeta_j + sigma1
sqrt(1 - omega_j^2) xi_j, xi independent of zeta. Amplitudes:

- MLP: X := sum_i chi_i relu(zeta_i), w_i := chi_i 1{zeta_i > 0}, theta_j := sqrt(2/pi) (rho^0 w)_j/sqrt(w^T rho^0 w)
  (|theta_j| <= sqrt(2/pi)), z^1_j = Zhat1_j - eta1 eps omega_j theta_j with eps a fair coin independent of (zeta, xi):
  be_j = eta2 kappa_j, kappa_j = E[sign(X) relu(z^1_j)];
  al_j = sigma2 sqrt(2/pi) E[relu(Zhat1_j + eta1 omega_j theta_j) - relu(Zhat1_j - eta1 omega_j theta_j)]/2;
  incoherent energy sigma2^2 E relu(z^1_j)^2.
- Uniform attention, chibar := mean chi != 0: (al, be)_j = w (a_V, a_O) for every j, a_V = (2/pi) eta_V sigma_O,
  a_O = sqrt(2/pi) eta_O sigma_V, w = sign(chibar) lam/sqrt(rhobar), lam = S^-2 sum_jj' omega_j rho^0_jj';
  incoherent energy gamma_A^2 Lam^1 + (2/pi) sigma_O^2 eta_V^2 w^2 (Lam^1 = time-1 mean kernel, <= 1).
  chibar = 0: no gradient, no update, only the init write gamma_A^2 Lam^1.

With A_j(tau) := sum over the unit's sub-blocks of (al_j, be_j) in R^2:

    rho_1(inf) = sum_j |int_0^1 A_j dtau|_M^2 / int_0^1 sum_j [ incoherent_j + |A_j|_M^2 ] dtau.            (C.1)

This is round 1's 4.6 formula (same content, derived again; `ode.py` is an independent implementation). It is the
"||int A||^2 / int ||A||^2" form: A(tau) depends on depth only through omega(tau).
NUMERICAL agreement of `ode.py` with `sim.py` (n = 1500, L = 16, 3 seeds, c0 = 1.5 per branch, S = 4, rho^0 = .3
off-diagonal; sigma = (1.1, .9, 1.2, 1.3), eta = (.4, .5, .5, .7)): unit attention + MLP, chi = (1,1,1,1): ODE .2505,
network .2541, .2541, .2455; chi = (1,-.5,2,1): ODE .2260 (round 1: .2262), network .2305, .2309, .2266. MLP-only,
S = 2, c0 = 1: chi = (1,1): .1490 against .1463, .1469, .1460; chi = (1,-1): .0738 against .0780, .0784, .0753.
Null (no update, n = 1500): rho = +.0002, -.0014, +.0001.

### C.2 Theorem C1 — one-signed chi: floor uniform in c0. PROVED (ODE)

Hypotheses: (C.1)'s system; every unit contains a ReLU MLP sub-block with eta2 > 0; chi_i > 0 for all i (or all
< 0); if the unit also has an attention sub-block, rho^0_jj' >= 0 entrywise. Then for every c0 >= 0

    rho_1(inf) >= c_mix := (1 - 2/pi) eta2^2 sigma1^2 / (8 pi C_den),
    C_den = [gamma_A^2 (1 + (2/pi) e_V^2)] + sigma1^2 sigma2^2 (1 + sqrt(2/pi) e1)^2
            + [a_V + a_O + (2/pi) sigma2 eta1 + eta2 sigma1 (1 + sqrt(2/pi) e1)]^2
    (bracketed attention terms dropped for MLP-only units).

Proof. chi > 0 and relu >= 0 give sign(X) = 1{some position active} >= 1{zeta_j > 0}. Hence
kappa_j >= E[1{zeta_j > 0} relu(z^1_j)]. The coin eps is independent of (zeta, xi) and theta_j is a function of
zeta, so by convexity of relu, E[relu(z^1_j) | zeta, xi] >= relu(Zhat1_j); therefore
kappa_j >= E[1{zeta_j > 0} relu(Zhat1_j)] = sigma1 (1 + omega_j)/(2 sqrt(2 pi)) >= sigma1/(2 sqrt(2 pi)) for every
omega_j, i.e. whatever the stream has done. The attention part adds w a_O >= 0 (lam >= 0 because rho^0 >= 0). So
Cbe_j(1) >= eta2 sigma1/(2 sqrt(2 pi)). For any real a, |(a, b)|_M^2 >= (1 - 2/pi) b^2, so no sign condition on
al_j is needed. Denominator: |theta_j| <= sqrt(2/pi) gives E (z^1_j)^2 <= sigma1^2 (1 + sqrt(2/pi) e1)^2,
|al^M_j| <= (2/pi) sigma2 eta1 (relu is 1-Lipschitz), |be^M_j| <= eta2 sigma1 (1 + sqrt(2/pi) e1), and |w| <= 1,
Lam^1 <= 1 by Cauchy-Schwarz. QED.

Scope, exactly: the ODE limit; scalar readout; Q/K frozen at step 1 (see B for when that holds); T = 1. At finite
L and arbitrary c the backward vectors of different positions are not collinear and the W_1, W_2 updates are
S-dimensional nonlinear outer products: Theorem A for S >= 2 at fixed L is **OPEN** even for one-signed chi.

### C.3 Theorem C2 — sign-balanced chi: no floor uniform in c0. PROVED (ODE). Round 1's hope is FALSE

**FALSE:** "for S >= 2 positions the MLP's amplitude floor (Theorem A, Lemma 2) holds for mixed-sign chi."
Counterexample class: MLP-only stack, any S, any rho^0, with **sbar := E sign(X) = 0** (e.g. S = 2, equal norms,
chi = (1, -1): X -> -X under the swap). Then for every c0 > 0

    rho_1(inf) <= 4 K sqrt(q0) / (c0 sigma1^2 sigma2^2),   K := (2/pi) sigma2 eta1 + sqrt(2/pi) eta2 sigma1 (1 + e1).

Proof. xi is independent of zeta, so E[sign(X) relu(sigma1 sqrt(1 - omega_j^2) xi)] = sbar x const = 0. Subtracting it
and using that relu is 1-Lipschitz: |kappa_j| <= omega_j (E|zeta_j| + eta1 E|theta_j|) <= omega_j sigma1 sqrt(2/pi)
(1 + e1); likewise |al_j| <= (2/pi) sigma2 eta1 omega_j. So |A_j|_M <= K omega_j = K/sqrt(1 + c0^2 |C_j|_M^2/q0)
<= K sqrt(q0)/(c0 |C_j|_M), hence d|C_j|_M^2/dtau <= 2 K sqrt(q0)/c0 and |C_j(1)|_M^2 <= 2 K sqrt(q0)/c0. The
denominator is at least sum_j sigma2^2 E relu(z^1_j)^2 >= S sigma1^2 sigma2^2/2 (Jensen over the coin for relu^2).
QED. The same holds for the unit attention + MLP when in addition chibar = 0 (the attention sub-block is then dead
and only adds incoherent energy).

Mechanism: with sbar = 0 the W_2 own amplitude is carried only by the before/after overlap omega_j of the
pre-activations, exactly like attention's W_O amplitude; there is no activation mean behind it. The stream then
self-limits and rho_1 ~ 1/c0.

NUMERICAL (`t5.out`, ODE, S = 2, rho^0 = .3, sigma = (1.2, 1.3), eta = (.5, .7)), chi = (1, -1):
c0 = 1, 4, 16, 64, 256, 1024: rho_1 = .0738, .0511, .0199, .0056, .0014, .00035; c0 rho_1 = .074, .204, .319, .360,
.366, .363 (the bound's constant is 4K/(sigma1^2 sigma2^2) = 2.0). Unit attention + MLP, S = 4,
chi = (1,-1,1,-1): .0332, .0227, .0092, .0027, .00035 at c0 = 1.5, 6, 24, 96, 768.

### C.4 The dichotomy and the value of the floor — HEURISTIC, NUMERICAL

Claim (HEURISTIC: boundary-layer argument, not proved): for a stack whose units contain a ReLU MLP,

    lim_{c0 -> inf} rho_1(inf) = N/(I + N),   N := eta2^2 sbar^2 sigma1^2/(2 pi),
    I := sigma1^2 sigma2^2/2 (+ gamma_A^2 if the unit has an attention sub-block),

because omega_j -> 0 outside a layer tau <~ 1/c0, where kappa_j -> sbar x (ReLU mean sigma1/sqrt(2 pi)), al_j -> 0
and the attention amplitude w -> 0. So: uniform floor iff sbar != 0 ("only if" is Theorem C2; "if" is proved only
for one-signed chi, Theorem C1); at large makeup the attention sub-block adds no coherent drift, only its init
energy gamma_A^2: it dilutes the MLP floor by I_MLP/(I_MLP + gamma_A^2).
NUMERICAL (ODE at c0 = 1024 or 768 against the formula; sbar by 4e5 samples):

| stack, chi | sbar | formula | ODE at largest c0 (trend) |
|---|---|---|---|
| MLP, S = 2, (1, 1) | .703 | .0436 | .0452 (.0572, .0484, .0452 at 64, 256, 1024) |
| MLP, S = 2, (1, -.3) | .202 | .00374 | .00381 (`t5_first.out`: .0087, .0044, .0038) |
| MLP, S = 2, (1, -1) | 0 | 0 | .00035, falling like .36/c0 |
| MLP, S = 4, (1,1,1,1) | .859 | .0638 | .0652 |
| MLP, S = 4, (1,-.5,2,1) | .666 | .0393 | .0406 |
| attention + MLP, S = 4, (1,1,1,1) | .859 | .0363 | .0393 (.0514 at 96) |
| attention + MLP, S = 4, (1,-.5,2,1) | .666 | .0222 | .0248 (.0360 at 96) |
| attention only, S = 4, chibar != 0 | - | 0 | .0012, falling like 1/c0 (section A) |

Consequences. (i) S = 1 gives sbar = 1/2 and N/(I+N) = t/(1+t), t = e2^2/(4 pi): round 1's Psi(.;0) and the
mechanism of Theorem A. (ii) One-signed chi with more positions RAISES the floor (sbar -> 1). (iii) The floor is a
function of the data: the token kernel and the signs and relative sizes of the loss derivatives.
Between sbar = 0 and one-signed chi a positive lower bound for all c0 is **OPEN**: individual components can change
sign with depth (chi = (1, -.3): int be_2 = -.005 at c0 = 1 and +.059 at c0 = 1024), so positivity of the pair
kernel is not available; only the sum over positions is observed positive.

Finite L (NUMERICAL, network, n = 1500, L = 16, 3 seeds; `t4a.out`): at fixed L the limit c -> infinity saturates
(the pre-norm stack is scale-free there) and positions decorrelate backward, so rho_1 does not reach 0:
MLP, S = 2, c0 = 1, 4, 16, 64, 256: chi = (1,1): .146, .124, .098, .091, .090; chi = (1,-.3): .080, .065, .050, .045,
.046; chi = (1,-1): .077, .067, .047, .040, .041. Theorem C2 is a statement about the order "L first, then c0";
whether inf_c rho_1(L; c) -> 0 as L grows for sbar = 0 was not run (needs L >= 128 at n >= 700): **OPEN**.

### C.5 Uniform in c, or only on bounded-makeup trajectories?

- One-signed chi, unit contains a ReLU MLP: uniform in c0 (Theorem C1). Then as in round 1's Theorem A(d): bounded
  makeup <=> c = Theta(1/L), every law-E solution has c L in [c_hat, c_hat/sqrt(c_mix)] asymptotically. PROVED (ODE).
- sbar = 0 or attention-only: no uniform floor; a floor of the form k/(1 + b c0) for bounded c0. For attention-only
  this is a theorem at every fixed L (section A). For MLP units with sbar = 0 the lower half (amplitude >= k omega)
  is HEURISTIC; NUMERICAL: c0 rho_1 -> .36.
- Identity (K1 of the brief, no hypothesis): c^2 L J = Q L/D, so law E is exactly "makeup^2 = c_hat^2 dbar^2/q0",
  dbar^2 = mean per-unit write energy / c^2. Whenever per-unit energy is bounded above and below (true in every
  case here), a law-E trajectory IS a bounded-makeup trajectory, and what the exponent needs is only
  "makeup -> infinity as c L -> infinity". A floor phi(x) with x^2 phi(x) -> infinity suffices; phi ~ 1/x does,
  phi ~ 1/x^2 would not. This is why the 1/x rate in section A had to be proved and not only a positive bound.
- So for the mixed units of release models the honest statement is: **a floor on every bounded-makeup trajectory
  always; a floor uniform in c exactly when the pooled sign-mean sbar is nonzero.**

### C.6 Vector readouts (what release models have) — HEURISTIC, not simulated

With V outputs, Delta_{L+1,i} = sum_o chi_io r_o/s and the positions' backward vectors have Gram <chi_i, chi_i'>
(rank min(S, V)), not rank one. The W_2 own part at coordinate a becomes -eta2 Psi_j(delta_a),
Psi_j(d) = E[sign(sum_i d_i relu(zeta_i)) relu(z^1_j)], d in R^S, and in the decorrelated limit
Psi_j -> (ReLU mean) g(d), g(d) := E_zeta sign(sum_i d_i relu(zeta_i)). g is odd and g(d) != 0 on the open set where
all d_i have one sign. The floor's sbar^2 is replaced by E_d[g(d)^2] over the Gaussian law of d, which is zero only
if that law sits on {g = 0}: for rank >= 2 it does not. So the degenerate case sbar = 0 is specific to rank-one
(scalar-readout, collinear) backward vectors; for generic vector readouts the ReLU floor is expected to survive
with sbar^2 replaced by E_d[g(d)^2] (S = 1: g = +-1/2, the value 1/4 of Theorem A). This is outside every proof here (S-dimensional nonlinear outer
product; the owner's referee lists B >= 2 as not closable by the rank-one argument). **OPEN**; it is the statement a
release-model claim would need.

### C.7 Refusal conditions (theorems about the limit object, not engine flags)

A depth statement at T = 1 from this analysis is available only where the listed hypothesis holds; otherwise the
correct output is "not derived":
1. Unit contains a dense ReLU MLP with a trained last map, loss derivatives of one sign over positions, scalar
   readout: uniform floor (C1). Mixed signs: only the bounded-makeup floor; uniform iff sbar != 0 (C2, C4).
2. Non-causal attention-only with mean loss derivative zero: no drift at all in the limit (A.5); exponent 1/2.
3. Attention-only otherwise: bounded-makeup floor only (A.2, A.3).
4. Vector readout, causal masks at c^2 L = Theta(1), S growing, T >= 2, B >= 2 sequences: not covered.
5. Everything is at T = 1; the owner's referee's rejection of T = 1 flags as derivation inputs stands. Nothing here
   should enter the engine other than as a test oracle (rho_1 from `rec.py` / `ode.py`) or as text.

---

## A. Attention-only stacks, uniform non-causal attention, T = 1

### A.1 The exact recursion at fixed L — re-derived (status PROVED\* as in round 1; checked D.1)

Every position receives the same write, so deviations from the position mean never change: N_perp := q0 (1 - rhobar_0)
is conserved at both times. Time 0: q_{l+1} = q_l + c^2 gamma^2 T_l/q_l, T_{l+1} = T_l (1 + c^2 gamma^2/q_l),
T_1 = q0 rhobar_0 (T = norm^2 of the mean stream). Mean backward vector dbar_l: independent increments,
cos(dbar_k, dbar_l) = r_kl = sqrt(T_min/T_max). Time 1, with T^1_l, T01_l the time-1 and cross norms of the mean
stream, S_l^2 = N_perp + T^1_l:

    a_l := T01_l/(S_l sqrt(T_l))                  (overlap amplitude; = cos(mean streams) x sqrt(rhobar^1_l) <= 1)
    m_l  = (c^2 sigma_V^2 sigma_O/(S_l s_l)) sum_{k<l} r_{k+1,l+1} [nb_k + sqrt(2/pi) b_k]          (W_V(0) re-reading)
    nb_l = sigma_O m_l + a_V a_l,   b_l = a_O a_l,   D_l = -[nb_l dhat_l + b_l sign(dhat_l)]
    E[D_k D_l] = nb_k nb_l r + sqrt(2/pi) r (nb_k b_l + nb_l b_k) + b_k b_l (2/pi) arcsin r
    noise_l = sigma_O^2 [sigma_V^2 rhobar^1_l + (m_l + (2/pi) eta_V a_l)^2 + (2/pi)(1 - 2/pi) eta_V^2 a_l^2]
    T^1_{l+1} = T_1 + c^2 sum_{k<=l} noise_k + c^2 sum_{k,k'<=l} E[D_k D_k'],   T01_{l+1} = T01_l (1 + c^2 gamma^2/(s_l S_l))
    rho_1 = sum_{k != l} E[D_k D_l] / ((L-1) sum_l (noise_l + E D_l^2)),   makeup^2 = (T^1_{L+1} - T_1)/q0.

All scalars are closed form (the block is linear): `rec.rec` is deterministic, no quadrature. This is round 1's
Theorem B written out; a_V, a_O as in C.1. Signs by induction: a_l > 0, m_l >= 0, every pair kernel >= 0,
T^1_l >= T_l, S_l >= s_l.

### A.2 Theorem A2.1 — explicit non-uniform floor and matching ceiling. PROVED (recursion), every L >= 2, c > 0

Constants: abar := (2/pi) e_V + sqrt(2/pi) e_O; xi_- := (2/pi)^2 (e_V + e_O)^2;
C_n := 1 + (1 + (2/pi) e_V)^2 + (2/pi)(1 - 2/pi) e_V^2; C_d := C_n + (1 + abar)^2; G := 1 + y e^y;
kappa_+ := sqrt(rhobar_0) e^{y/2}; beta_+ := x^2 e^{-y/2} xi_-;
W_+^2 := min( min(1, kappa_+)^2, 2 kappa_+/sqrt(beta_+) + min(1, kappa_+)^2/L ). Assume e_V + e_O > 0, rhobar_0 > 0,
chibar != 0. Then

    rho_1(L; c) >= phi_-(x, y) := xi_- e^{-y/2} rhobar_0 / ( C_d min(e^y, 1 + y/rhobar_0) (1 + y C_n + x^2 G^2 abar^2 W_+^2) ),
    rho_1(L; c) <= phi_+(x, y) := min(1, G^2 abar^2 W_+^2 L/((L-1) rhobar_0)).

For y -> 0 and large x, W_+^2 = 2 sqrt(rhobar_0)/(x sqrt(xi_-)), so

    k_-/(1 + b_- x) <= rho_1 <= k_+/x,   k_- = xi_- rhobar_0/C_d,  b_- = 2 abar^2 sqrt(rhobar_0)/sqrt(xi_-),
    k_+ = 2 abar^2/sqrt(xi_- rhobar_0):

**phi ~ k/(1 + b c L) is the right shape, with matching upper and lower rates** (for bounded y). In particular
inf_c rho_1(L; c) <= phi_+ along c = L^-1/2 = O(L^-1/2) -> 0: "no floor uniform in c" is now PROVED (recursion),
and at c = c0 L^-1/2: rho_1 = Theta(L^-1/2), makeup^2 = Theta(sqrt L) (makeup ~ L^1/4), PROVED two-sided.

Proof. Write W_l := (1/L) sum_{k<l} a_k.
(1) m_l <= sigma_V (Cauchy-Schwarz in the Zdot coefficient, as round 1's Lemma 3), a_l <= 1: noise_l <= gamma^2 C_n,
    E D_l^2 <= (nb_l + b_l)^2 <= gamma^2 (1 + abar)^2, so D <= c^2 L gamma^2 C_d; also noise_l >= gamma^2 rhobar_0.
(2) sigma_O m_l <= (y/L) sum_{k<l} [sigma_O m_k + (a_V + a_O) a_k] (S, s >= sqrt q0, r <= 1). Discrete Gronwall:
    sum_{k<l} sigma_O m_k <= y e^y (a_V + a_O) L W_l, so ||sum_{k<l} D_k|| <= G (a_V + a_O) L W_l.
(3) Lower bound on a: T01_l >= T_1 and T_l <= T_1 min(e^y, 1 + y/rhobar_0), S_l^2/q0 <= 1 + y C_n + x^2 G^2 abar^2 W_l^2.
(4) Upper bound on a: S_k >= s_k gives T01_l/sqrt(T_l) = sqrt(T_1) prod_{k<l} (1 + u/(s_k S_k))/sqrt(1 + u/s_k^2)
    <= sqrt(T_1) prod_{k<l} sqrt(1 + u/s_k^2) = sqrt(T_l) <= sqrt(T_1) e^{y/2} (u := c^2 gamma^2), i.e. a_l <= sqrt(T_l)/S_l;
    and arcsin r >= r, nb >= a_V a give E[D_k D_k'] >= r a_k a_k' gamma^2 xi_-, r >= e^{-y/2}, so
    S_l^2/q0 >= 1 + beta_+ W_l^2 and a_l <= kappa_+/sqrt(1 + beta_+ W_l^2).
(5) From (4): W_{l+1}^2 - W_l^2 = 2 W_l a_l/L + a_l^2/L^2 <= 2 kappa_+/(sqrt(beta_+) L) + min(1, kappa_+)^2/L^2;
    sum over L steps: W_{L+1}^2 <= W_+^2.
(6) Floor: a_l >= the bound of (3) at W_+ for every l; Q - D >= c^2 e^{-y/2} gamma^2 xi_- L (L-1) min_l a_l^2; divide
    by (1). Ceiling: Q - D <= c^2 ||sum D||^2 <= c^2 G^2 (a_V + a_O)^2 L^2 W_+^2 and D >= c^2 L gamma^2 rhobar_0. QED.

For large y (c >> L^-1/2) the constants degrade like e^{-cy}: the floor is positive for every (L, c) but not sharp
there. NUMERICAL at fixed L = 64: rho_1 = .120, .060, .036, .032, .0315, .0314 at c = .1, .3, 1, 3, 10, 30 (saturates:
the stack is scale-free as c -> infinity).

Check (`t2.out`): 1188 grid points, L in {2, 3, 8, 32, 128, 512}, x from .01 to 1000, rhobar_0 in {1, .475, .05}, six
(e_V, e_O) including (0, .5), (.5, 0), (8, 1): **no violation**; min rho/phi_- = 1.36, min phi_+/rho = 1.12.
Shape: x rho_1 at L = 1024: .253, .530, .748, .824 at x = 1, 3, 10, 30; the ODE's limit 2 sqrt(rhobar Xit) = .887.
c = L^-1/2: rho_1 sqrt(L) = .71, .84, .86, .83, .79 and makeup^2/sqrt(L) = .89, .89, .86, .82, .77 at L = 16..4096.

### A.3 Theorem A2.2 — law E for attention-only stacks. PROVED (recursion) unless marked

Let g_L(c) := c^2 L J(L; c) = c^2 L + c^2 L (L-1) rho_1(L; c); law E is g_L(c) = c_hat^2.
(a) Existence, every L, c_hat > 0. rho_1(L; .) is continuous on (0, infinity) (finite composition of rational
    functions, square roots and arcsin of strictly positive quantities), 0 <= rho_1 <= 1, so g_L is continuous,
    g_L(0+) = 0, g_L >= c^2 L -> infinity: a root exists by the intermediate value theorem. PROVED (recursion).
    (The same argument proves existence for the MLP recursion of round 1, where it was only asserted, given
    continuity of its Gaussian integrals in c; that continuity is standard but not written here.)
(b) Every root satisfies c_hat <= c L (from J <= L), y <= yhat := c_hat^2 gamma^2/q0 (from J >= 1), and
    x^2 phi_-(x, yhat) <= 2 c_hat^2 gamma^2/q0 (from J >= (L-1) rho_1 and L/(L-1) <= 2; phi_-(x, yhat) here denotes the
    infimum of phi_-(x, y) over y <= yhat and L >= 2, which is positive and of order 1/x). Since x^2 phi_-(x, yhat) grows
    like x, this bounds x by X_+(c_hat) < infinity, **uniformly in L**. So c L = Theta(1): alpha = 1 is the only
    exponent a law-E sequence can have, and rho_1 >= phi_-(X_+, yhat) > 0 along it: **no floor uniform in c, but a
    floor on the law's own trajectory**. Round 1's heuristic claim is now a theorem for the limit recursion.
    Bootstrapped: J >= 1 + (L-1) phi_- gives y = O(1/L) on the trajectory, so asymptotically the y -> 0 constants
    apply.
(c) Size. Asymptotically c0^2 rho_1(inf)(c0) = c_hat^2; for large c_hat, c L ~ c_hat^2 gamma/(2 sqrt(rhobar Xit q0))
    (quadratic in c_hat; the MLP's is linear), makeup ~ c_hat (as the identity of C.5 says), and
    rho* ~ 4 rhobar Xit q0/(c_hat^2 gamma^2). HEURISTIC (ODE), NUMERICAL below.
(d) Honest caveat on (b): X_+ is far from sharp. y -> 0 constants, sigma = (1.1, .9), rhobar = .475,
    e = (.3636, .5556): c L <= 71, 630, 6987 at c_hat = 1, 3, 10 against the recursion's 2.2, 11.5, 112; trajectory
    floor 4e-4, 5e-5, 4e-6 against the true .205, .067, about .007.
(e) The crossover is late: the coherent exponent is reached only for L >> 1/rho*. NUMERICAL (`t2.out`), roots at
    L = 4, 16, 64, 256, 1024: c_hat = 1: c L = 1.52, 1.92, 2.13, 2.19, 2.20 (converged); c_hat = 3: 4.8, 6.7, 9.0, 10.8,
    11.5; c_hat = 10: 16, 25, 43, 71, 112 (ODE asymptote about 112); e = (.1, .1), c_hat = 10: 19, 33, 55, 95, 167
    (asymptote about 530, rho* about 4e-4, so L >> 2500 is needed). Before the crossover the law runs at
    c ~ c_hat L^-1/2. Makeup^2 at the root is flat throughout (98, 96 at c_hat = 10), as the identity requires.
(f) Uniqueness. PROVED (ODE): with u := makeup at tau = 1, c0^2 rho_1(inf) is proportional to u^2/(1 + kap h(u)),
    h(u) = 2 asinh u/(u sqrt(1 + u^2) + asinh u), kap = (1 + k1) rhobar - 1 > -1, u increasing in c0. For kap >= 0
    this is increasing because h decreases. For kap < 0 the worst case is kap = -1, where monotonicity is the
    one-variable inequality s (u s - a)(2 u s + a) > u^3 (u s + a), s = sqrt(1 + u^2), a = asinh u: leading terms
    cancel at u -> 0 with a positive O(u^2) remainder, 2 u^3 s^3 against u^4 s at infinity; checked on 2e5 points of
    [.05, 1e4] (minimum relative margin 7.8e-4 at u = .05). So the proof is complete up to that scalar inequality,
    which is NUMERICAL on the stated range. At finite L: NUMERICAL, 60 loops (3 parameter sets, c_hat in
    {.3, 1, 3, 10}, L in {4, .., 1024}, 400-point grid on [c_hat/L, c_hat/sqrt L]): one root and g_L monotone in all.
    A proof of monotonicity of g_L at finite L is **OPEN**. No bifurcation was seen for attention-only stacks.

### A.4 The closed form at A > 0 (round 1's 4.5): independent check — PROVED (ODE); NUMERICAL agreement

Re-derivation from A.1 with c = c0/L, L -> infinity: T_l -> T_1, r -> 1, m_l -> 0, c^2 sum noise -> 0, so
a = sqrt(rhobar)/sqrt(1 + b W^2), W' = a, b = A_A Xit, A_A = c0^2 gamma^2/q0,
Xit = (4/pi^2) e_V^2 + (8/pi^2) e_V e_O + (2/pi) e_O^2; per-unit energy over gamma^2 is
(rhobar + b W^2)/(1 + b W^2) + k1 rhobar/(1 + b W^2), k1 = (2/pi) e_V^2 + Xit. Changing variable
dtau = sqrt(1 + b W^2) dW/sqrt(rhobar) gives exactly round 1's

    W_1 sqrt(1 + b W_1^2) + asinh(sqrt(b) W_1)/sqrt(b) = 2 sqrt(rhobar),
    rho_1 = Xit W_1^2 / (1 + [(1 + k1) rhobar - 1] asinh(sqrt(b) W_1)/sqrt(b rhobar)).

Confirmed, no correction. NUMERICAL (`t1.py`, `t2.out`; sigma = (1.1, .9), S = 4, rho^0 = .3 so rhobar = .475,
chi = (1, -.5, 2, 1); network = torch autograd, n = 2000, seeds 1-3):

| L, c0, (e_V, e_O), A_A | closed form (L = inf) | exact recursion at L | network, 3 seeds (mean) | makeup^2: recursion / network |
|---|---|---|---|---|
| 16, 1.5, (.364, .556), 2.2 | .23502 | .23588 | .2378, .2354, .2376 (.2369) | .492 / .488, .506, .510 |
| 16, 6, (.364, .556), 35.3 | .11426 | .15225 | .1496, .1574, .1537 (.1536) | 7.90 / 7.89, 8.36, 7.86 |
| 32, 3, (1, 1), 8.8 | .31432 | .31425 | .3132, .3188, .3281 (.3200) | 4.30 / 4.32, 4.43, 4.69 |

Recursion to closed form as L grows (c = c0/L), L = 64, 256, 1024, 4096, 16384: c0 = 1.5: .23248, .23286, .23371,
.23431, .23466 -> .23503; c0 = 6: .12445, .11490, .11325, .11341, .11375 -> .11426; c0 = 20, rhobar = .1, e = (1, 1):
.05416, .04727, .04428, .04350, .04352 -> .04386. Slow, O(L^-1/2), non-monotone at large c0: row 2 shows a 33 %
finite-L excess at L = 16, c0 = 6 (y = 2.2), which the fixed-L recursion reproduces and the closed form cannot.
The network's min normalised off-diagonal Gram entry is positive in all 9 runs (.055 to .171).

### A.5 Dead attention: the pair that excludes a data-free statement — PROVED (recursion) / NUMERICAL

Uniform non-causal attention transmits only the position-mean gradient. If chibar = 0 the W_V, W_O gradients vanish
in the limit and (smoothed step) nothing moves: rho_1 = 0, J = 1, law E gives c = c_hat L^-1/2. If chibar != 0,
A.3 gives c = Theta(1/L). **Same graph, same constants, same token kernel; labels (1, -1, 1, -1) against
(1, 1, 1, 1); depth exponents 1/2 against 1.** So no depth-free statement that ignores the data exists for this
class. With frozen embedding and readout the first case stays dead at every T (the gradient is zero again at each
step); with a trained readout the same holds for exchangeable positions and an odd-symmetric loss (the readout
moves along sign(v_1 - v_2), orthogonal to v_1 + v_2). Balanced +-1 targets at f_0 = 0 have positive probability,
so this is not a measure-zero configuration. Causal masks remove it: position i's write reads the prefix mean, and
the gradient vanishes only if every chi_i = 0. For causal P the pooled pair kernel is >= 0 when chi >= 0 and
rho^0 >= 0 (all amplitudes nonnegative); for mixed signs its positivity is **OPEN**.
Limit-exchange warning, NUMERICAL (`t4c.out`; attention-only, S = 4, L = 16, c0 = 1.5, 3 seeds):

| n | chi | exact sign | eps = c/n (the hidden-gradient exponent the engine ships for W_v, W_o) | null (no update) |
|---|---|---|---|---|
| 500 | (1,1,1,1) | .237, .233, .222 | .155, .152, .143 | -.005, .002, .000 |
| 500 | (1,-1,1,-1) | .217, .227, .282 | -.004, .002, .013 | |
| 2000 | (1,1,1,1) | .238, .236, .237 | .158, .154, .157 | .003, -.003, -.002 |
| 2000 | (1,-1,1,-1) | .214, .195, .291 | .001, -.008, .006 | |

With the exact sign the n^-1/2 residual gradient is amplified to a full-size step that is coherent across blocks
(rho about .23, large seed scatter): the dead case is dead only with eps on the hidden-gradient scale, where it is
at the null. Same failure of the eps -> 0 / n -> infinity exchange as for Q/K, now for W_V, W_O. This also explains
the one disagreement between `ode.py` and the exact-sign network: attention + MLP, chi = (1,-1,1,-1), c0 = 1.5:
ODE .033, network .111, .106, .108.

---

## B. The Q/K step

### B.1 The gradient law — PROVED (finite n), re-derived

dL/dA_ij = c p_ij eps_ij, eps_ij = <W_O^T Delta_i, val_j - m_i>. At init W_V is independent of W_O^T Delta_i and of v, so
sqrt(n) eps_ij is centred Gaussian given the streams: Q/K per-entry gradients are c n^-3/2, W_V / W_O gradients c n^-1.
NUMERICAL (`t3.out`; S = 4, L = 2, c = .375, eta_Q = eta_K = .5, 4 seeds): rms gradient x n^1.5/c for Q/K = .88, .61, .81
at n = 256, 1024, 4096; x n/c for V/O = 2.40, 2.41, 2.40. The n^-1/2 ratio holds over a factor 16 in n.

### B.2 What the engine ships — read from the code and goldens (master 3e44c25 and origin/cl-train-v43, identical)

`tests/golden/derivation/transformer.txt`, section "transformer / adam / default", rules mup: W_q0, W_k0:
lr n^-1, **eps n^(-3/2)**; W_v0, W_o0, W_up0, W_down0: lr n^-1, **eps n^-1**. (Unit gauge: n^-2 against n^-3/2; the
init_grads variant: n^-1 against n^-1/2. Always n^-1/2 below the hidden eps.) Reason, `tensor_engine/solve.py`
`eps_readings` / `size_eps` (lines 3062-3140): eps is sized at "the smallest gradient of every reading of its run,
so it damps no step", including the init-scale reading; the consequence is stated by the engine itself as
`EPS_BELOW_TRAINED_GRADIENT` ("eps below the trained gradient", `assumptions.py:827`) and `EPS_DAMPED_ONSET` (`:817`).

**FALSE (round 1, ATTN.md 4.3(ii) and (v)):** "Adam with eps on the hidden-gradient scale c/n — the engine's eps
rule"; "with the engine's eps the first Q/K step is suppressed by n^-1/2". The engine's Q/K eps is on the Q/K
step-1 gradient's own scale. Under the shipped exponents, |g|/eps = Theta(1) in width at step 1 (its value is the
base-constant ratio), the update eta g/(|g| + eps) is a Theta(1) fraction of a full step in a random direction:
step 1 is in the **moving** regime. It is frozen only if the tuned base eps makes eps >> |g| at the tuning width,
and then it stays frozen at every width (the ratio is width-free).

### B.3 The three regimes — NUMERICAL (independent simulation; `t3.out`)

Time-1 centred logits of block 1 (rms over the S x S matrix; mean over 4 seeds), against the time-0 null:

| n | null (time 0) | exact sign | eps = c n^-3/2 (engine's exponent) | eps = c n^-1 (hidden exponent) |
|---|---|---|---|---|
| 256 | .040 | .180 | .092 | .045 |
| 1024 | .021 | .178 | .071 | .022 |
| 4096 | .011 | .176 | .084 | .0125 |

- Exact sign: Theta(1), n-independent (.14-.21 per seed), 16x above the null at n = 4096. Round 1's .14-.17 is
  confirmed. Not self-averaging: one fixed entry over seeds has mean +.04 to +.07 and sd .17 to .19 at every n.
- Engine's exponent: Theta(1), n-independent, half the sign value at base ratio 1. Moving.
- Hidden exponent: at the null and falling like n^-1/2. Frozen.
- rho_1 is unchanged within seed scatter: paired differences between the three modes are at most .005 at
  n >= 1024 (e.g. n = 4096: .2399, .2107, .2599, .2539 / .2409, .2138, .2607, .2545 / .2411, .2151, .2605, .2544);
  all off-diagonal Gram cosines positive. L = 2 here, so rho_1 is one pair and noisy; this is a null result at
  these step sizes, not a bound.

### B.4 Regime split for rho_1

- **Frozen** (eps above the Q/K step-1 gradient): Theorem B, section A, section C apply as written.
- **Moving** (exact sign or the engine's eps): the time-0 gradients of W_V, W_O are unchanged (rank one), so the
  drift directions are unchanged (dbar and sign dbar); only the time-1 attention P^1 differs. Conditionally on P^1
  the amplitude at position i becomes a_{l,i} = sum_j p^1_ij a°_{l,j}, a°_{l,j} the overlap of key j's time-1
  stream with the time-0 mean: a convex combination. If rho^0 >= 0 entrywise all a°_{l,j} >= 0 by induction, so
  every pooled pair kernel stays >= 0 and the floor keeps its form with rhobar_0 replaced by
  min_j mean_j' rho^0_jj' >= 1/S (worst case: attention concentrates on the least typical key). The W_O noise is
  still orthogonal across blocks. So Q/K at step 1 change amplitudes and the diagonal only, by a random,
  non-self-averaging amount: rho_1 is a random variable at infinite width, with H heads averaging like H^-1/2.
  **HEURISTIC** (the conditional Tensor-Programs step is outside the Master Theorem: its scalars do not converge),
  consistent with B.3.
- **T >= 2** (logits Theta(1) by learning in every convention). What survives, PROVED\* for the smoothed model:
  the W_O-hat parts of different blocks are orthogonal (noise-noise). What is lost: rank-one gradients, the
  position-mean reduction, collinearity of the drift across positions, and (owner's referee, round-1 erratum)
  noise-drift orthogonality unless c = Theta(1/L). The drift is an attention-weighted mean with learned weights.
  I have no depth-free statement for T >= 2 and no proof that none exists beyond A.5's pair, which persists to every
  T in the limit. **OPEN.**

---

## D. Numerical record

| # | claim checked | script | n, L, S, seeds | result |
|---|---|---|---|---|
| D.1 | recursion A.1 = real network (autograd) | `t1.py` | 2000; 16, 32; 4; 3 | 3 settings, means within 0.4 %, 0.9 %, 1.8 % |
| D.2 | closed form A.4 at A > 0 | `t1.py`, `t2.py` | L to 16384 (recursion) | converges, O(L^-1/2) |
| D.3 | bounds A.2 | `t2.py` | 1188 grid points | 0 violations |
| D.4 | law E roots, uniqueness | `t2.py` | L = 4..1024 | 60 loops, 1 root each |
| D.5 | Q/K regimes | `t3.py` | 256, 1024, 4096; 2; 4; 4 | B.3; null = time-0 logits |
| D.6 | MLP on S = 2 positions, chi signs | `t4.py a` | 1500; 16; 2; 3 | C.4; null rho = -.0004 |
| D.7 | mixed units | `t4.py b` | 1500; 16; 4; 3 | below |
| D.8 | dead attention, exchange failure | `t4.py c` | 500, 2000; 16; 4; 3 | A.5 |
| D.9 | ODE: dichotomy and large-c0 values | `t5.py`, `t6.py` | 4e4-6e4 samples, 120-200 steps | C.3, C.4 |

D.7 (`t4b.out`; exact-sign network; c0 = 1.5, 6, 24, 96): attention + MLP: chi = (1,1,1,1): .251, .176, .131, .117;
(1,-.5,2,1): .229, .166, .126, .115; (1,-1,1,-1): .108, .083, .058, .054 (exact-sign attention is not dead, A.5).
"8 MLP units then 8 attention units", c0 = 1.5, 24: (1,1,1,1): .164, .109; (1,-1,1,-1): .056, .062 (seed scatter
.026-.081). Not checked: any vector readout, causal masks beyond round 1's one row, L >= 64 networks, T >= 2.
The ODE runs use common random numbers; their Monte Carlo error is about 1 % (sbar = +.001 where 0 is exact).

## E. Status table

| claim | status |
|---|---|
| Theorem A's floor for S >= 2 positions with mixed-sign chi | **FALSE**; replaced by C1, C2, C4 |
| C1: one-signed chi, unit contains ReLU MLP (attention allowed): rho_1 >= c_mix for all c0 | PROVED (ODE) |
| C2: sbar = 0 (e.g. chi = (1,-1)): rho_1 <= K/c0 | PROVED (ODE); NUMERICAL c0 rho -> .36 |
| C4: large-makeup value N/(I + N), uniform floor iff sbar != 0, attention only dilutes | HEURISTIC; NUMERICAL (8 rows) |
| lower bound for all c0 when sbar != 0 and chi mixed; fixed-L version of C1 | OPEN |
| vector readouts: sbar^2 -> E g(d)^2, nonzero for rank >= 2 | HEURISTIC, not simulated; OPEN |
| A2.1: phi_- <= rho_1 <= phi_+, shape k/(1 + b c L), no uniform floor, rho ~ L^-1/2 at alpha = 1/2 | PROVED (recursion) |
| A2.2 (a) existence; (b) c L bounded on every law-E trajectory, coherent exponent only, trajectory floor | PROVED (recursion) |
| A2.2 (f) uniqueness | PROVED (ODE) up to one scalar inequality (NUMERICAL); finite L: NUMERICAL; proof OPEN |
| late crossover L >> 1/rho*, c L ~ c_hat^2 | HEURISTIC (ODE) + NUMERICAL |
| closed form 4.5 at A > 0 | PROVED (ODE), re-derived; NUMERICAL agreement with recursion and network |
| A.5: chibar = 0 against != 0: exponents 1/2 against 1, no data-free statement | PROVED (recursion, smoothed step); exact sign differs (NUMERICAL) |
| Q/K gradient n^-1/2 below hidden, random | PROVED (finite n); NUMERICAL |
| "engine's eps freezes Q/K at step 1" (round 1) | **FALSE**: shipped eps n^-3/2, moving regime |
| exact-sign Q/K: Theta(1) logits, not self-averaging | NUMERICAL (confirmed independently); formula HEURISTIC |
| moving-regime Gram: directions unchanged, amplitudes convex combinations, kernels >= 0 for rho^0 >= 0 | HEURISTIC |
| T >= 2 | OPEN; only noise-noise orthogonality (PROVED\*) |

Not done, and why: no network run at L >= 64 for the sbar = 0 case (memory at n >= 700); no vector-readout
simulation; no proof of monotonicity of g_L at finite L; nothing at T >= 2. Everything is at T = 1 with a frozen
embedding and a scalar readout, and inherits the open width-limit exchange of round 1 (target 1 of the updated
brief), which A.5 and B.3 show is genuinely broken wherever a gradient is n^-1/2 below its eps-free scale.
