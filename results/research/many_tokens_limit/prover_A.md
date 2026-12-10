# Prover A: width exponents in the joint limit (n, Q) -> infinity

Labels: PROVED / SKETCH (gap named) / CONJECTURE / REFUTED / QUOTED (source:anchor). Nothing was run; every number
below is hand-computed. Sources read: `CLAUDE.md`, `PLAN.md`, `tensor_engine/assumptions.py` ~700-735,
`results/pro_answers/verify/p60c.md`, `docs/papers/tp4.md`, `tp4b.md`, RESULT.md section 3.11 (origin/pro-answers).
Fetched: Koltchinskii-Lounici (arXiv:1405.2468).

## 0. Answer in six lines

1. The right hypothesis is not "Q << n". It is **[H-r]: the effective rank r = tr K / ||K|| of the token kernel (and of
   the gradient kernel) at the layer is << n**, plus (for exponents, not just validity) **[H-pop]: the population
   operator has an n-independent top eigenvalue** (r_inf = 1/lambda_1 = n-independent).
2. Under [H-r] and [H-pop], every read in Q1-Q4 keeps its fixed-Q exponent along every path Q(n) -> infinity; Q enters
   only constants (self term 1/Q, sampling noise (nQ)^(-1/2), entry SNR).
3. Without [H-r] there is an explicit obstruction (CE-1, exact closed form): the maximal-update lr exponent of a hidden
   SGD layer moves from 0 (fixed Q) to +1 (Q >> n). The cause is rank saturation of the token kernel, not W0 being
   revealed.
4. Q2 (W0^T g): an any-Q, any-g deterministic band exists only for fan_out/fan_in < 1 (P60b); the upper bound
   (1+sqrt(rho))^2 holds for every g at every rho. Past rho >= 1 the lower bound is a premise (P60c).
5. Adam: the alignment class (coherent LLN vs incoherent CLT) flips at n ~ D_eff (distinct inputs in an entry's sum),
   exactly the same threshold (CE-2).
6. The TP master theorem is applied here as a black box: its constants depend on the program width (number of vectors),
   not made explicit in TP3/TP4b. That is gap G1; everything else is closed.

## 1. Setting and definitions

Layer: W0 in R^{m x n}, entries N(0, sigma^2/n), rho = m/n fixed. Inputs X in R^{n x Q} (columns x_q), RMS-normalised
|x_q|^2 = n. Token kernel K = X^T X / n (Q x Q, K_qq = 1). Batch gradients G in R^{m x Q} (column g_q = d loss_q / d h_q,
loss = mean over Q tokens, so the per-token factor 1/Q sits in the update). Gradient kernel Gt = G^T G / m.
Preactivations h_q = W0 x_q. SGD: DW = -(eta/Q) G X^T = -eta Sig_hat, Sig_hat = G X^T / Q. Write eta = eta_hat / n (the mu-P
hidden scale; the question is whether eta_hat = Theta(1) remains the right normalisation).

Effective rank r(K) = tr K / ||K||_op = Q / ||K||_op. Stable rank sr(M) = ||M||_F^2 / ||M||_op^2. D_eff = number of
distinct (non-repeated) inputs entering a sum. Noise scale B_noise = tr Sigma_g / ||S||_F^2, S = E[g x^T].

Read classes (the engine's reads, sorted by how they depend on the Q x Q kernels):
- **A, averaged-entry**: functionals (1/Q^2) sum_pq F(K_pq, Gt_pq) with F Lipschitz: ||DW||_F, <DW, grad>, loss change,
  coordinate-RMS of DW x, mean-over-batch tangent kernel.
- **B, spectral**: lambda_max / lambda_min / inverse / polar factor / rank of K, Gt, DW; ||DW||_op; Newton-Schulz (Muon).
- **C, freshness**: needs W0 unrevealed after the transcript (lower bounds on W0^T g, on W0 x for x in span X).

Path: Q = Q(n) -> infinity arbitrarily; "exponent" = lim log(size)/log n along the path. Data model D1: Q iid draws from
nu per step (fresh each step) or a fixed token set; D2 (population kernel): T = integral operator of K(xi, xi') on
L^2(nu), diag 1, top eigenvalue lambda_1(T); r_inf = 1/lambda_1.

## 2. Theorems

### T1 (exact Gram reductions). PROVED (linear algebra), any n, m, Q
(a) DW x = -eta n (1/Q) G K_{.,x}, with K_{q,x} = x_q.x/n.
(b) ||DW||_F^2 = eta^2 (n m / Q^2) <K, Gt>_Hadamard (sum of entrywise products): class A.
(c) ||DW||_op^2 = eta^2 (n m / Q^2) lambda_max(K^{1/2} Gt K^{1/2}): class B (product, not Hadamard).
(d) stable rank sr(DW) = ||DW||_F^2/||DW||_op^2; entry size = ||DW||_F / sqrt(mn) = ||DW||_op sqrt(sr/(mn)).
(e) For isotropic fresh x (cov I): E|DW x|^2/m = ||DW||_F^2/m. For an input aligned with the top right singular vector the
    response reaches ||DW||_op sqrt(n/m). The two differ by sqrt(sr): the LLN/CLT gap is a stable-rank statement.
Proof of (c): ||G X^T||^2_op = lambda_max(G X^T X G^T) = n lambda_max(G K G^T) = n lambda_max(K^{1/2} G^T G K^{1/2}). Rest direct.

### T2 (init-level Gram, uniform in Q). PROVED for (i); (ii) lower half PROVED, upper half QUOTED
Given deterministic X, the rows z_i = (h_{q,i})_q in R^Q, i = 1..m, are iid N(0, sigma^2 K). Hence:
(i) Entrywise: E[(h_p.h_q/m - sigma^2 K_pq)^2] = sigma^4 (K_pp K_qq + K_pq^2)/m <= 2 sigma^4/m. (Isserlis: for a Gaussian pair,
    Var(h_p h_q) = sigma^4 (K_pp K_qq + K_pq^2); m independent rows.) The bound is uniform in Q, in the data, in all pairs.
    So every class-A read of the init forward Gram has error O(m^(-1/2)) with C independent of Q.
(ii) Spectral: K_h = (1/m) sum_i z_i z_i^T is a Gaussian sample covariance of m samples in R^Q.
    QUOTED (Koltchinskii-Lounici, arXiv:1405.2468 abstract): "\asymp \|\Sigma\|\biggl(\sqrt{\frac{{\bf r}(\Sigma)}{n}}\bigvee
    \frac{{\bf r}(\Sigma)}{n}\biggr)" for E||Sigma_hat - Sigma||_op, with n the number of samples and r the effective rank.
    Here samples = m, Sigma = sigma^2 K, so E||K_h - sigma^2 K||_op <= C sigma^2 ||K|| (sqrt(r/m) v r/m).
    Lower bound: for the top unit eigenvector v of K, v^T K_h v = sigma^2 ||K|| chi^2_m / m >= sigma^2 ||K|| (1 - 2 t/sqrt m)
    with probability >= 1 - e^{-t^2/2} (Laurent-Massart); PROVED.
    Consequence: if r <= c m then ||K_h||_op = Theta(||K||_op); if r >> m the op-norm error is >> ||K||_op (and for r ~ m the
    spectrum is Marchenko-Pastur distorted, with lambda_min -> 0 at rho = 1: inverse / s_min reads change exponent).
Entrywise convergence to the limit kernel is therefore NOT enough for class B; the operator error is ||K|| sqrt(r/m).
Distinct iid tokens with Q >= n: ||K||_op ~ (1 + sqrt(Q/n))^2 against the TP limit kernel I_Q (norm 1): spectral exponent
Q/n vs 1.

### T3 (spectral lr law). PROVED given T1(c), plus the conditional statement under [H-r]
Define eta*(n, Q) = the largest eta for which |DW x|/sqrt(m) = O(1) for every x with |x|^2 = n. By T1(c),
eta* = c sqrt(m/n) / ||Sig_hat||_op and
  ||Sig_hat||_op^2 = (n m / Q^2) lambda_max(K^{1/2} Gt K^{1/2}).
The exponent of the maximal-update lr along any path is minus the exponent of this top eigenvalue (over Q^2, times n m).
If K_hat, Gt_hat are the finite-n kernels and K_0, G_0 the TP limits at fixed Q, then (by T2 / Weyl)
  |lambda_max(K^{1/2} Gt K^{1/2}) - lambda_max(K_0^{1/2} G_0 K_0^{1/2})| <= (relative error of order ||K_hat - K_0||/||K_0|| + the same for Gt) * ||K_0|| ||G_0||.
With KL this relative error is sqrt(r/n) v r/n. Hence **[H-r]: r(K_0), r(G_0) << n** (with Q entering only through r) gives
the fixed-Q exponent. Unreferenced finite-n entrywise error: O(n^(-1/2)) (T2) times Q entries is NOT summable to operator norm
without r; this is exactly where "Q << n" was a proxy for "r << n".

### T4 (population TP, iterated limits). Part (a) PROVED reduction; (b) SKETCH, gap G1
Setting: finite atom set, ie nu supported on V inputs a_1..a_V (n-independent), batch counts N_a, weights w_a = N_a/Q.
(a) The k-step program has one vector per atom per layer (identical inputs give identical vectors); Q enters only through the
    scalar weights w in the simplex. So the fixed-Q TP limit is Phi_k(w) with w = N/Q, a program of width V, not Q.
    PROVED: reduction (identical x_q give identical h, g; the batch sum is a w-weighted scalar combination).
    Phi_k is smooth (the limit recursion has bounded pseudo-Lipschitz coefficients on the compact simplex), so
    |Phi_k(w_hat_Q) - Phi_k(nu)| <= L_k ||w_hat_Q - nu||_1 = O_P(L_k sqrt(V/Q)) (L_k from Gronwall over k steps: exp(C k)).
(b) Finite-n error: the master theorem gives |Theta_n - Phi_k(w)| <= C(V,k)/sqrt(n) with C uniform over w in the simplex IF
    the master theorem is uniform over programs of one structure with a common nonlinearity profile. QUOTED
    (docs/papers/tp4b.md item 27, on TP4b:5469,5495): "both hold uniformly over programs of one structure whose nonlinearities
    share one profile". The weights w_a enter as bounded scalars, so one structure.
    Conclusion (SKETCH, gap G1: C(V,k)'s dependence on V is not extracted from TP3/TP4b; I expect poly(V) with exponent 1
    matching KL r/n, unproved):
      |Theta_{n,Q} - Phi_k(nu)| <= C(V,k) n^(-1/2) + L_k sqrt(V/Q)
    for every path Q(n) -> infinity, so lim_Q lim_n = lim_n lim_Q = Phi_k(nu) and the joint limit holds, with C independent of Q.
    Uniformity fails exactly in V: C(V,k) sqrt(1/n) needs V << n^c. Layers whose inputs are all distinct (every deeper layer
    in an attention LM: positions have distinct contexts) have V = Q, so T4 gives nothing there; that regime is T5-T7.

### T5 (exact first-step law, random-feature class M). Mehler identity PROVED; error bound SKETCH
Class M: x_q deterministic, |x_q|^2 = n; W0 iid N(0, sigma^2/n); readout f_q = (1/m) sum_i v_i phi(h_{q,i}), v_i iid N(0,1)
independent of W0; loss l(f, y) with |l'| <= L0, l' L1-Lipschitz; eps_q = l'(f_q; y_q); one SGD step
DW_ij = -(eta_hat/(nQ)) sum_q eps_q v_i phi'(h_{q,i}) x_{q,j}. Then
  (DW x_p)_i = -eta_hat v_i S_{p,i},  S_{p,i} = (1/Q) sum_q eps_q phi'(h_{q,i}) K_qp.
Claim: (1/m) E|DW x_p|^2 = eta_hat^2 sum_{k>=0} b_k^2 alpha^T K^{o k} alpha + err,
 alpha_q = eps0_q K_qp / Q, eps0_q = l'(0; y_q), K^{o k} the k-th Hadamard power, b_k = E[phi'(sigma zeta) He_k(zeta)]/sqrt(k!),
 |err| <= C eta_hat^2 m^(-1/2) uniformly in Q.
Proof of the identity: for fixed i, (h_{q,i})_q ~ N(0, sigma^2 K) exactly (T2). Mehler: E[He_k(zeta_q) He_l(zeta_q')] =
delta_kl k! K_qq'^k. Expand phi' in Hermite polynomials; the cross terms vanish; the claim follows with eps replaced by eps0.
Error: f_q has variance E phi^2/m, so |eps_q - eps0_q| <= L1 |f_q| = O(m^(-1/2)) in L^2 uniformly in q, and sum_q |K_qp|/Q <= 1;
Hoelder handles the v_i factor. (SKETCH only for the constants.)
Consequences (PROVED):
 (i) 0 <= response <= eta_hat^2 (E phi'^2) L0^2 (so the update is stable at every (n, Q)): the pieces are k=0
     b_0^2((1/Q) sum eps0_q K_qp)^2 (class A, an average of kernel entries) and k >= 1 pieces alpha^T K^{ok} alpha;
     k >= 2 pieces are <= (sum|alpha_q|)^2 (class A); only k = 1 is a quadratic form in K itself (class B in spirit).
 (ii) For iid sphere inputs with eps0 independent of x: alpha_p = eps0_p/Q, other alpha_q ~ n^(-1/2)/Q, so
     response ~ eta_hat^2 [ c_1 / Q^2 + c_2 / (n Q) ]: the in-batch self term 1/Q^2 against the cross term 1/(nQ); they trade
     at Q ~ n. With no label-input signal the whole response vanishes as Q -> infinity at fixed eta_hat. (Pure noise: nothing
     to learn.)
 (iii) With a population signal the k=0, k=1 pieces converge, as Q -> infinity, to E_nu-functionals with error O(Q^(-1/2)),
     provided the batch averages of the kernel rows converge, which is [H-pop].

### T6 (sign-update coherence). PROVED to leading order given a Gaussian-sum step (SKETCH: Berry-Esseen in Q)
Signal-free model: g_{q,i}, x_{q,j} iid N(0,1), eta = eta_hat/n... let the update be DW = -eta sign(Sig_hat). For token p:
Q Sig_hat_ij = g_{p,i} x_{p,j} + R_ij, R_ij ~ N(0, Q-1) (CLT over the other Q-1 tokens). Small-argument expansion of
2 Phi(t) - 1 (error O(Q^(-3/2)), E u^4 = 9 finite):
  E[(DW x_p)_i | g_{p,i}] = -eta n sqrt(2/pi) g_{p,i} / sqrt(Q-1),   Var((DW x_p)_i | g) = eta^2 n (1 - O(1/Q)).
Coherent^2 / fluctuating^2 = (2/pi) n/(Q-1). The coherent (LLN, "update aligned with its input") class holds iff n >> Q (in
general n >> D_eff). Along Q >> n the same update is incoherent (CLT class, size eta sqrt(n)). Hand check:
n = 1000, Q = 1001: ratio = 0.6366; so coherent and incoherent are equal at Q ~ (2/pi) n.
With a population signal S_ij the same computation replaces 1/sqrt(Q-1) by the mean sign chi_ij = erf(S_ij sqrt(Q)/(sqrt2 sigma_N)),
entry SNR = S_ij sqrt(Q)/sigma_N: SNR << 1 gives an SGD-like linear response (coefficient sqrt(2/pi) SNR) plus incoherent sign noise
of unit variance; SNR >> 1 gives sign(S), Q-independent. Q enters the constant through SNR only; the alignment class is set by
whether chi's structured action (stable rank sr(chi)) beats the incoherent eta sqrt(n): coherent response ~ eta n chi_bar
needs n chi_bar^2 >> 1, chi_bar = typical correlation of s_ij with x_{.,j}, = D_eff^(-1/2) for D_eff competing atoms.

### T7 (deterministic backward band). QUOTED + PROVED reduction, any Q, any g, any k
A = W0/sigma, fan_out k0 x fan_in d, entries N(0, 1/d), R(g) = |A^T g|^2/|g|^2. For every g (even g depending on W0 and
on the whole transcript): s_min(A^T)^2 |g|^2 <= |A^T g|^2 <= s_max(A)^2 |g|^2. For rho = k0/d <= rho_bar < 1,
QUOTED (results/pro_answers/verify/p60c.md section 1): "band [(1 - sqrt rho)^2, (1 + sqrt rho)^2]" valid w.h.p. in d, with
no query budget. PROVED consequence: every Q, every step count, every adversary.
At rho >= 1: the upper bound (1 + sqrt rho)^2 is unconditional; lower bound only in a transcript-free sense. QUOTED
(p60c.md bottom line item 1): "no dimension-free lower bound on the backward gain holds once the transcript can recover
W0"; GD realises s_min(A)^2 = O(d^-2) at k = d, an exact kernel vector at k = 2d. Natural training stayed in [0.58, 3.6]
(p60c 5d, Q ~ 2.6e5 >> d): evidence, not a theorem.

## 3. Proofs of the quantitative claims not already given

### CE-1 (the obstruction) closed form. PROVED (exact, sphere inputs; Gaussian = leading order)
Linear autoencoder first step: loss_q = |W x_q - x_q|^2/2, m = n, g_q = A x_q with A = W0 - I fixed and independent of X;
a = E||A||_F^2/n = 1 + sigma^2. For simplicity take A = c I (c scalar; for a general independent A, multiply by a/c^2:
E|A u|^2 = a E|u|^2 for isotropic u after averaging over x_p). Inputs x_q iid uniform on the sphere of radius sqrt(n).
By T1(a): D h_p = -eta_hat c (1/(nQ)) X X^T x_p. Write X X^T = x_p x_p^T + Y, Y = sum_{q != p} x_q x_q^T, with
E Y = (Q-1) I, E Y^2 = (Q-1) n I + (Q-1)(Q-2) I (using E[|x|^2 x x^T] = n I on the sphere). Then
  E |(XX^T) x_p|^2 = |x_p|^6 + 2 |x_p|^2 E x_p^T Y x_p + E x_p^T Y^2 x_p
                    = n^3 + 2 n^2 (Q-1) + n^2 (Q-1) + n (Q-1)(Q-2)
                    = n^3 + 3 n^2 (Q-1) + n (Q-1)(Q-2).
Dividing by n (coordinates) and by n^2 Q^2 (from the prefactor), the mean-square coordinate response is
  (1/n) E|D h_p|^2 = eta_hat^2 c^2 [ 1/Q^2 + 3 (Q-1)/(n Q^2) + (Q-1)(Q-2)/(n^2 Q^2) ]            (**)
Hand checks: Q = 1 gives 1 (D h = -eta_hat c x_p, coordinate^2 = 1: correct). Q = 2, n = 4: 1/4 + 3/16
+ 0 = 0.4375 (the last term (Q-1)(Q-2) = 0). Large n at fixed Q: -> 1/Q^2 (exponent 0). Q = gamma n: (1/n^2)(gamma^-2 + 3 gamma^-1 + 1)
(exponent -2). Q >> n: 1/n^2.
Fresh input x' (independent): (1/n) E|D h'|^2 = eta_hat^2 c^2 E tr(XX^T)^2/(n^3 Q^2) with tr (XX^T)^2 = sum_{qq'} (x_q.x_q')^2,
E = Q n^2 + Q(Q-1) n, giving eta_hat^2 c^2 [1/(nQ) + (Q-1)/(n^2 Q)]: leading 1/(nQ) + 1/n^2. The generalisation gap in-batch minus
fresh is 1/Q^2 + 2/(nQ): vanishes against 1/n^2 iff Q >> n.
Consequence (REFUTED claim): "eta_hat = Theta(1) gives Theta(1) layer response for every Q(n) -> infinity".
 The response is Theta(1/n) once Q >= n (eta_hat fixed), so keeping the response Theta(1) needs eta_hat* ~ n (lr exponent 0, not -1)
 along every path with Q >= gamma n, while eta_hat* ~ Q (n^0) at fixed Q. The exponent depends on the path: it is 0 at fixed Q, 1
 along Q >= n. By T1(c): lambda_max(K^{1/2} Gt K^{1/2}) = c^2 (n/m) ||K||^2, ||K|| ~ (1 + sqrt(Q/n))^2, so
 ||DW||_op = eta c n ||K|| / Q: matches (**) at Q << n (eta_hat c/Q) and Q >> n (eta_hat c/n).
Why [H-r] fails: r(K) = Q/||K|| -> n (flat spectrum) against r = Q at the TP-limit kernel I_Q; stable rank of the population
update S = -c I is n.
The same obstruction for a rank-one population gradient: g_q = w (u.x_q)/sqrt(n) (entries Theta(1)): S = w u^T/sqrt(n), in-batch
self term eta_hat g_p/Q (Theta(1/Q)), population term eta_hat w (u.x_p)/(n sqrt(n)) ~ eta_hat/n: also 1/n. Hence it is
the *distinctness of the inputs* (K_qp = O(n^(-1/2)) off diagonal), not the stable rank of the gradient, that gives
the 1/n; what lifts it to Theta(1) is [H-pop] below.

### What lifts the obstruction: K with Theta(1) off-diagonal structure
Take x_q = mu + noise with |mu|^2 = kappa n: K_qp = kappa + O(n^(-1/2)). Then (1/Q) sum_q g_q K_qp -> kappa g_bar: coherent,
Theta(1), exponent 0 at every Q >= 1, no 1/n. In general (population operator T on L^2(nu), diag 1):
||K||_op ~ Q lambda_1(T) and r_inf = 1/lambda_1. Atom case (V uniform tokens, V << n): lambda_1 = 1/V, response eta_hat nu(a) g_a = Theta(1/V).
V >> n: ||K_hat|| saturates at Q/n (rank n), so lambda_1^eff = 1/min(V, n): **rank saturation increases the effective lambda_1**,
and the response gain is 1/min(V, n). V fixed (the release has V = 50304 >> n <= 2048 for the embedding output but the embedding
output layer itself is not a W0 acting on distinct Gaussian vectors).

### Hypotheses (engine-checkability)
 [H-I] i.i.d. batches from a fixed law, or a fixed token set: declared data. Engine: from declared data.
 [H-A] inputs RMS-normalised (|x|^2 = n), nonlinearities with bounded pseudo-Lipschitz constants, loss gradient Lipschitz:
        structurally from the graph. Engine: yes.
 [H-S] Gaussian init, independent across layers, Q inputs independent of W0 at the first step: from the graph. Engine: yes.
 [H-D] D_eff(layer) = number of distinct linearly independent inputs per layer: from the graph/data (first layer: vocabulary
        support; deeper layers with attention: Q). Engine: partially (counts V if declared; deeper layers = Q).
 [H-r] r(K_0), r(G_0) << n: needs the data kernel spectrum. Engine: NOT checkable from the graph; it can state it and
        report r_inf from a user-supplied or sampled kernel (a diagnostic, not a derivation).
 [H-pop] lambda_1(T) bounded below independent of n (r_inf = n^{o(1)}): data property. NOT engine-checkable.
 [H-U] the master-theorem constant C(V, k) at most polynomial in V with exponent < 1/2 per gap G1. NOT checkable yet.
 [H-noise] Q >> B_noise(n) so the sampling noise is below the signal (population regime): data property.
 [H-ke] k fixed (see section 7).

### Q3 (rank saturation) proof of the verdict
By T1(d): entry size^2 = ||DW||_op^2 sr / (mn). Fixed Q: sr <= Q, a constant, so entry exponent = op exponent - 1. For Q >> n:
sr(DW) = sr(S + N) with N a noise bulk. ||N||_F^2 = (n/Q-style): E||N||_F^2 = tr Sigma_g / Q ~ n m / Q (entries Theta(1) per token
gradient); ||N||_op ~ sqrt(n/Q) + n/Q after the eta n scaling... (Q >> n: sqrt(n m/Q)/ .. ). Entry^2 of the noise = eta^2/Q = eta_hat^2/(n^2 Q).
Signal entry^2 = eta_hat^2 ||S||_F^2/(n^2 m n). Noise < signal iff Q > B_noise. CE-1: S = -cI: ||S||_F^2 = c^2 n, so entry^2 = eta_hat^2 c^2/n^3:
B_noise ~ n. So the Frobenius entry exponent of a population update with sr(S) ~ n changes from -1 (noise/in-batch-dominated at
fixed Q: entry^2 = eta_hat^2 c^2/(n^2 Q)) to -3/2 (signal-dominated, Q >> n). This is a real exponent change in a
class-A read, driven by sr(S) ~ n, and it coincides with the Q* ~ n crossover. Spectral: ||DW||_op = eta_hat c/n (exponent -1)
versus eta_hat c/Q at fixed Q (exponent 0): matches CE-1.

## 4. Per-quantity verdicts (Q1-Q4 x {SGD, Adam})

Legend: UNCH = exponent unchanged (constants listed); CONST = constant changes; CHG = exponent changes in a named regime; OPEN.

| Quantity | SGD | Adam |
|---|---|---|
| Q1 entry size ||DW||_F/sqrt(mn) | UNCH under [H-pop] + [H-r]; CONST in Q via noise term (1/Q, ratio Q/B_noise); CHG if sr(S) ~ n^s (CE-1: -1 -> -3/2) | UNCH for |entry|: sign has entries +-1 at every Q; CONST: coherent part chi(SNR) |
| Q1(i) in-batch DW x_p | UNCH only while n >> D_eff (self term 1/Q coherent); at Q >> n population value (1/n for distinct inputs, Theta(1) with a mean direction) -> CHG if [H-pop] fails (CE-1: 0 -> 1) | coherent/incoherent flip at n ~ (pi/2) Q (CE-2, T6); CHG to the CLT class past it |
| Q1(ii) fresh x | UNCH: noise (nQ)^(-1/2) + population 1/n; in-batch/fresh gap 1/Q^2 + 2/(nQ) closes at Q >> n | CLT class always (sqrt(n) eta) unless x in the support of the signal |
| Q2 W0^T g, rho < 1 (down-proj 3/8: band [0.150, 2.600]) | UNCH, any g, any Q: PROVED band | same (Adam only rescales) |
| Q2 W0^T g, rho >= 1 (attn q,k,v,o rho = 1; gate/up 8/3; lm head V/n) | upper bound unconditional; lower bound a premise, REFUTED in general (P60c); natural runs in [0.58, 3.6] | same; plus eps tracks the gradient scale, so a decayed gradient makes eps matter: CONST |
| Q3 rank saturation Frobenius vs op | CHG for sr(S) ~ n^s; UNCH for sr(S) = O(1), then entry = op sqrt(sr/(mn)) | Adam's update sr: sign(S+N) full-rank bulk; op ~ sqrt(n) incoherent, ~n coherent |
| Q3 spectral condition ||DW||_op | UNCH iff [H-r]; CHG otherwise (CE-1) | UNCH under [H-r]; the op-norm of a sign matrix is ~2 sqrt(n) whenever incoherent |
| Q4 SNR sign flips | n/a | alignment class set by n chi_bar^2 vs 1; chi_bar^2 = 1/D_eff for an entry summing D_eff atoms; Q enters via SNR in chi = erf(...). OPEN: the exponent for hidden layers of a real LM (D_eff unknown) |

Constants as functions of what: Q enters through (1/Q, (nQ)^(-1/2), n/Q) corrections, entry SNR sqrt(Q) S/sigma_N, and V/Q sampling
error L_k sqrt(V/Q) (T4); Marchenko-Pastur constants (1 +- sqrt(Q/n))^2 for proportional Q/n -> gamma (R3: changes
constants only when the read depends on K only through ||K||_op / the average; changes the exponent if the read needs the
reference kernel to have the same effective rank, as in CE-1).

## 5. Obstructions and counterexamples (hand-checked)

CE-1 (section 3): lr exponent of a hidden SGD layer path-dependent; closed form (**); checks Q=1 -> 1, Q = 2, n = 4 -> 0.4375,
fixed Q -> 1/Q^2, Q >= n -> 1/n^2. Natural program: linear autoencoder.
CE-2 (T6): Adam in-batch coherence ratio (2/pi) n/(Q-1); n = 1000, Q = 1001 -> 0.637; Q = 10^5 -> 0.0064 (incoherent).
CE-3 (P60c, QUOTED): rho >= 1, Q >= d: constructed losses drive the backward gain to d^-2 (k = d, GD, exact to 1e-12) or an exact
kernel vector (k = 2d, ~1e-30). Statement not re-derived here; it concerns revealing (class C) only.
CE-4 (product-form counterexample to "entrywise convergence suffices"): Q >= n distinct Gaussian tokens, G = c X (linear
autoencoder). All entries of K converge to K_0 = I at rate n^(-1/2), yet lambda_max(K) = (1 + sqrt(Q/n))^2 -> Q/n vs 1.
Entrywise convergence is true and irrelevant: the read is class B.
CE-5 (revealing does not affect size reads): after Q >= n independent queries, W0 is determined by its answers, yet
|W0 x| <= s_max |x| for every x (class upper bound), and the init forward Gram is exact at step 1 (T2, T5): freshness is
needed only for lower-bound (non-degeneracy) reads, class C. R4 verdict: size reads need only deterministic bounds; the
non-degeneracy reads at rho >= 1 are the only ones needing freshness.

## 6. "Does transfer need Q/n fixed or Q fixed?"

Neither is licensed in general. Licensed statement: exponents along the path Q(n) equal the fixed-Q TP exponents iff
[H-r] (r << n at the relevant kernels) and [H-pop]; then **Q fixed is fine** provided Q >> B_noise(n_max) (noise term
n/Q < constant tolerance). If [H-r] fails the right invariant is the crossover function of Q/n: e.g. CE-1:
Phi(gamma) = 1 + 3/gamma + 1/gamma^2 (response^2 n^2 / (eta_hat c)^2 with gamma = Q/n). At the release: Q = 262144, n in [256, 2048]:
gamma in [128, 1024]; Phi in [1.0029, 1.0234]: within 2.4%, so the release sits in the saturated regime and *either*
the exponent is the TP one (if [H-r], [H-pop] hold) or the population one (if r ~ n), with a clean power law either way. The
data cannot distinguish a drifting from a clean transfer; they distinguish the two exponents. The determining quantity is
||K||_op / Q at the hidden layers (r = Q/||K||): measure it at two widths; if it is width-independent the TP exponents
hold, if it scales like 1/n the lr exponent shifts as in CE-1. This is a diagnostic of the hypothesis, not an input to
the engine.
Q/n-fixed protocols hold gamma constant, so Phi(gamma) cancels: they are exact in exponent whenever the path is within the
class; their cost is that tokens scale with n.

## 7. Open gaps

G1. C(V, k) of the TP master theorem as an explicit function of the number of vectors (and the weights); needed to turn T4(b)
    into a theorem for V growing. Expected sqrt(V/n) up to logs; unproved. Where uniformity fails: V >~ n.
G2. T5 is a first-step statement in one layer class. Multi-step (k >= 2) with reused W0: the transcript makes W0 a function of
    its answers when Q >= n; the conditional law of step 2 is the P60/E1 conditioning, with the revealed-direction count
    min(Q, n). No uniform-in-Q bound on the lower-bound (class C) reads at rho >= 1 beyond the quoted evidence.
G3. [H-pop] and [H-r] for real hidden activations (mean direction, power-law spectrum): empirical; the engine cannot derive
    them. A theory-only route: derive r from the architecture's kernel recursion (the infinite-width kernel of the layer
    is computable by the TP limit; its eigenvalue lambda_1(T) is then a derived constant, not a fit).
G4. Duration: k growing. CONJECTURE: with fresh iid batches the population limit is uniform up to k ~ log n (Gronwall
    exp(C k) in L_k); the total tokens Q k vs parameters n^2 matters only through noise accumulation (sqrt(k)/sqrt(Q)
    against coherent k S) and, for a repeated fixed token set, through memorisation once Q k >~ n^2 (labels revealed);
    nothing in this file proves it. Release: Q k = 1.3e8 vs ~12 n^2 L = 2e8 at n = 2048: at the memorisation scale if data
    were repeated, irrelevant for fresh data.
G5. Adam: T6 is a one-step Gaussian-entry model; multi-step second-moment clocks (beta2) turn SNR into a function of the
    EMA window; the exponent for hidden layers in the CLT class (lr ~ n^(-1/2) at SNR -> 0) is a CONJECTURE, supported by
    T6's variance eta^2 n and the stability bound eta sqrt(n) = O(1).
G6. Cross-layer interaction: CE-1 is one layer; whether the rank-saturation shift propagates through residual depth with
    the same exponent is open.

## 8. What the engine can do with this

- State, per hidden use, the premise "token kernel effective rank << n (and population lambda_1 = n^{o(1)})" next to
  PRODUCT_SCALE_COEFFICIENT; mark every Q-fixed transfer as resting on it.
- Offer a diagnostic: ||K||_op/Q at two widths (class B read), plus the sign coherence ratio n/D_eff.
- The theory-only quantities derivable now: T1 identities, T2 entrywise bound, T7 band (certified tall layers), CE-1 closed
  forms (the exact crossover functions are the engine's Q axis candidates).
