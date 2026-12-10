# Referee REF: proofs of prover A, prover B, adversary (many-tokens limit)

Nothing was run; every number below is hand arithmetic from the formulas shown. Verdicts: CORRECT / FIX (correct with
the stated fix) / WRONG / UNVERIFIABLE (cannot be checked from what is written or quoted). Sources read: the five
files in this folder, `effective_positions.py`, `claims/updates.py:66-125`, `assumptions.py` (UPDATE_INPUT_ALIGNMENT
1482, PRODUCT_SCALE_COEFFICIENT ~720), findings_log 2026-11-23/24, `docs/papers/tp4.md` §1, `tp4b.md` item 27.

Two facts used throughout.
(F1) "Entrywise / averaged-read uniform in Q" is an ABSOLUTE-error statement (error O(n^-1/2), constant free of Q).
     An exponent statement needs the error to be small RELATIVE to the population value of the read. When the
     population value is 0 (or decays with Q), the n^-1/2 and n^-1 floors dominate and the exponent moves. This is the
     single mechanism behind A's CE-1, B's CE1 and the P_eff growth below; it is what both provers call [H-pop]/[H4].
(F2) In TP the input enters through a FIXED-dimension data space (tp4.md §1: "input dim d (fixed), output dim fixed,
     width n -> infinity"; tp4.md:372 the maximality derivation assumes "x^T xbar/n -> R != 0 (LLN)"). So every
     limit kernel K(xi, xi') is an n-free function on data space, and R != 0 is itself the alignment premise.

## Part 1. Claim-by-claim

### Prover A

| Claim | Verdict | Check |
|---|---|---|
| T1(a),(b) | CORRECT | tr(X^T X G^T G) = n m <K, Gt>_Hadamard-sum; symmetric A B trace. |
| T1(c) | CORRECT | ||G X^T||^2 = lmax(G (nK) G^T) = n m lmax(K^1/2 Gt K^1/2) (G^T G = m Gt). |
| T1(d) | CORRECT | F = op sqrt(sr), entry = F/sqrt(mn). |
| T1(e) | FIX | "differ by sqrt(sr)" is wrong. Isotropic fresh x (E|x|^2 = n): rms coordinate = op sqrt(sr/m); aligned: op sqrt(n/m). Ratio = sqrt(n/sr) (rank one: sqrt n, the LLN/CLT gap). Qualitative point (stable-rank statement) stands. |
| T2(i) | CORRECT | rows iid N(0, s^2 K); Isserlis Var(h_p h_q) = s^4 (K_pp K_qq + K_pq^2) <= 2 s^4 (K_pp = 1, Cauchy-Schwarz); divide by m. Uniform in Q and data. |
| T2(ii) | FIX | KL is quoted correctly (E||S^ - S|| ~ ||S|| (sqrt(r/m) v r/m), samples = m). Lower half correct (Laurent-Massart with 2t/sqrt m is weaker than the true sqrt2 t/sqrt m, so still true). Fix: see T3. |
| T3 | FIX | (1) T1(c) correct. (2) BBP point: for a spike-dominated K (lmax >> bulk scale) the TOP eigenvalue obeys lmax^/lmax = 1 + O(m^-1/2) + (tr K - lmax)/(m lmax) ~ 1 + O(m^-1/2) + r/m (bias r/m, fluctuation m^-1/2). sqrt(r/m) is the bound for the whole operator error (bulk distortion), loose by sqrt(m/r) for lmax. For EXPONENTS only r/m -> 0 matters, identical under both forms; the form matters for the finite-width drift at the release: Zipf-1 top spike r = 1/f_1 = 11.4: bias 11.4/256 = 4.4% (n=256), 0.56% (n=2048), local slope ln(1.0406/1.0051)/ln 8 = 0.017; the sqrt form would give 21% -> 7.5%, which overstates it ~5x. (3) The Weyl step is not valid as written: |lmax(K^1/2 Gt K^1/2) - lmax(K0^1/2 G0 K0^1/2)| <= (rel err) ||K0|| ||G0|| is an error relative to ||K0|| ||G0||, not to the value, which can be much smaller (misaligned top eigenvectors). Add: value >= c ||K0|| ||G0||, or use multiplicative (relative) perturbation bounds. |
| T4(a) | CORRECT | Reduction to V atoms, weights w = N/Q; E||w^ - nu||_1 <= sqrt(V/Q) (sum of sqrt(nu_a/Q), Cauchy-Schwarz). Applies only to token-separable networks (no attention mixing), as A says. |
| T4(b) / G1 | FIX | (1) The quoted support is mis-attributed: tp4b.md item 27 says uniformity "over programs of one structure whose nonlinearities share one profile" for Lemma 4.9.2/4.9.3 (partial-derivative bounds), not for the master-theorem convergence. (2) For FIXED V no explicit C(V,k) is needed: Theta_n(w) is equi-Lipschitz in w on the compact simplex (w enters polynomially, vectors O(1) whp) and converges pointwise, so convergence is uniform in w by a finite net. So G1 is exactly the V = V(n) -> infinity case, which is the release (V = 50304 >> n). G1 is correctly identified but only for that case; and at the release, step <= 1 is covered instead by B's Thm 1 (no V anywhere). Multi-step uniformity remains open (A's G2). |
| T5 | CORRECT | (DW x_p)_i = -eta v_i S_{p,i}; E S^2 = sum_k b_k^2 alpha^T K^{ok} alpha by Mehler/Hermite (unit-variance zeta, K_qq = 1). (i) bound uses |K^{ok}| <= 1. (ii) k=0 piece: E(sum alpha)^2 = 1/Q^2 + (Q-1)/(nQ^2)... = c1/Q^2 + c2/(nQ) checked. Error term is a sketch (eps_q correlated with phi'(h_qi) at O(1/m) per row), plausible. |
| T6 | CORRECT | Stein: E[x sign(g x + R)] = sqrt(2/pi) g/sqrt(g^2+v); coherent^2/fluct^2 = (2/pi) n/(Q-1). n=1000, Q=1001: 0.6366; Q=1e5: 0.00637. Identical in form to the engine's law with 1/P_eff = c^2/(c^2+v) and P_eff = Q here (no population mean). |
| CE-1 (**) | CORRECT | E Y^2 = (Q-1) n I + (Q-1)(Q-2) I (diagonal terms |x|^2 x x^T = n x x^T, off-diagonal independent, E xx^T = I): re-derived. E|XX^T x_p|^2 = n^3 + 2 n^2 (Q-1) + n^2 (Q-1) + n (Q-1)(Q-2). (**) = 1/Q^2 + 3(Q-1)/(nQ^2) + (Q-1)(Q-2)/(n^2 Q^2). Checks: Q=1 -> 1; Q=2, n=4 -> 0.25 + 0.1875 = 0.4375; Q = gn -> (1/n^2)(g^-2 + 3 g^-1 + 1); Q >> n -> 1/n^2. Gaussian rows: n+2 for n (leading order same). |
| CE-1 fresh | CORRECT | E tr(XX^T)^2 = Q n^2 + Q(Q-1) n -> 1/(nQ) + (Q-1)/(n^2 Q); gap in-batch minus fresh = 1/Q^2 + (2Q-3)/(nQ^2) - 2(Q-1)/(n^2 Q^2) ~ 1/Q^2 + 2/(nQ). |
| CE-1 lr exponent | CORRECT | rms coordinate eta^ c/n at Q >> n (population update -(eta^ c/n) I acts on x_p); needs eta^* ~ n, i.e. eta ~ n^0, vs eta^ ~ Q at fixed Q. The kernel overlap of E[g(x') K(x',x)] is Theta(1/n): [H4]'s "n-free" fails, not just "nonzero". |
| Q3 (-1 -> -3/2) | CORRECT | ||DW||_F^2 = (eta^ c/(nQ))^2 [Q n^2 + Q(Q-1) n] = eta^2 c^2 [1/Q + (Q-1)/(nQ)]; entry^2 = that / n^2 = eta^2 c^2 [1/(n^2 Q) + (Q-1)/(n^3 Q)]. Fixed Q: n^-2 (entry exponent -1); Q >> n: n^-3 (-3/2); crossover Q = n = B_noise. Note this is a FROBENIUS read changing exponent, in tension with A's own "class A is Q-uniform" wording in T1: class A is uniform in absolute error only (F1); the claim holds under [H-pop] and not otherwise. |
| T7 | CORRECT | Quoted band; 3/8: sqrt = 0.6124, [0.1502, 2.600]. |
| CE-2..CE-5 | CORRECT / QUOTED | CE-4 MP (1+sqrt(Q/n))^2 correct; CE-3 quoted only. |
| Table row "Q1(ii) fresh x: UNCH ... [H-pop]" | FIX | Needs c_pop = Lambda_pop(x) != 0 (A uses [H-pop] on the kernel only; kernel lmax(T) > 0 does not imply T g != 0). See Part 2. |

### Prover B

| Claim | Verdict | Check |
|---|---|---|
| Thm 0 | FIX | Forward direction: triangle inequality, correct. Converse: also correct, but needs the one-line argument that the bad Q(n) -> infinity (for each fixed Q, a_{n,Q} -> a_{inf,Q}, so sup over Q <= Q0 -> 0). Exponent use: apply it to the NORMALISED read a/|a_{inf,Q}| with inf_Q |a_{inf,Q}| > 0 (F1); otherwise it gives only absolute convergence. |
| Thm 1 | FIX | Bernstein (centered products of Lipschitz-of-Gaussian, sub-exponential) + union bound over Q: correct at init for h = W0 x (coordinates = independent rows); for deeper layers "coordinates iid" is [IH]/gap G2. R_i <= t mean|g| is a worst-case bound: the true R_i in CE-1 is ~1/n (own-coordinate correlation of g_i with K^ - K), the bound ~ sqrt(log Q/n): fine as an upper bound, but the theorem yields an exponent only if Lambda_pop >> sqrt(log Q/n) (n >> log Q/Lambda^2). Q enters only through log Q: [H6] holds at release (ln 262144 = 12.5). (b) Q^-1/2 sampling is conditional on weights; for a fixed (not fresh) token set later steps are not iid. |
| Thm 2 | FIX | Correct at init for ONE input weight used once and token-separable downstream: g_q = F(z_q, theta), theta independent of W0; split r_i = (r_i.u) u + P r_i; |W0^T g|^2 = (g.z)^2/|h|^2 + s^2|g|^2 chi^2_{n_in-1} (orthogonal pieces); R in [1-eps, 1+eps+(1+eps) rho], lower bound holds at ANY rho at step 0 (no contradiction with P60c, which needs a transcript). Answer to the referee question: for a per-token loss, mean reduction does not couple W0 across tokens (grad wrt z_q = (1/Q) dl_q/dz_q), so "depends on W0 only through z_q" is valid ONLY when no op downstream of W0 mixes tokens. Every hidden matrix of a transformer except the final block's MLP and the head has attention downstream: g_q then depends on z_q' of its T = 1024 >= n_in tokens, so the theorem does not apply there (B's G6 concedes). Also it bounds each token's W0^T g_q, not a summed product sum_q c_q W0^T g_q (g~ = sum c_q g_q depends on all z_q; triangle inequality gives only a factor-Q bound), and the engine's SUMMED_BACKWARD_NONCANCELLATION is about that sum. |
| Thm 3 | CORRECT | Davidson-Szarek; W0^T tall iff rho < 1: smin(W0^T) = s sqrt(n_in)(1-sqrt rho -t), smax = s sqrt(n_in)(1+sqrt rho + t). Caveats: it bounds the INIT matrix's product W0^T g (not (W0+DW)^T g); "cannot raise the exponent" holds only for n-free rho; at the readout rho = V/n in [24.6, 196] the upper bound (1+sqrt rho)^2 ~ n_out/n_in is a polynomial-in-n slack, i.e. vacuous as an exponent statement. |
| Thm 4 | FIX | Identity E|sum Phi_i r_i|^2 = n_o E[Phi^2 |r|^2] + n_o (n_o-1) |E Phi r|^2 exact for iid rows with Phi_i a function of row i and DETERMINISTIC shared scalars; L4 bound |E Phi^2 |r|^2 - s^2 n_in E Phi^2| <= ||Phi||_4^2 s^2 sqrt(2 n_in) correct (Var chi^2_n = 2n); Gaussian IBP E[Phi r] = s^2 sum_q E[d_q Phi] h_q correct. In a real network g_i depends on the other rows through downstream sums (O(1/n) per row); the pair-correlation of those couplings, summed over n_o^2 pairs, is the same order as the Z-dot term, so the identity is not "exact" beyond row-separable Phi: B labels this SKETCH (correct label). Concentration under [H7]: UNVERIFIABLE (not written). |
| Thm 5 | WRONG as stated (condition) | Bernstein p_ij(Q) <= 2 exp(-cQ min(mu^2/tau^2, |mu|/b)) correct; E_i bound by Cauchy-Schwarz correct; E p(Q) -> 0 iff P(mu_ij = 0) = 0 correct. But that controls only the ERROR E_i. The main term sum_j sign(mu_ij) h_j(x) is Theta(n) iff rho(x) := E_j[sign(mu_ij) h_j(x)] != 0, i.e. iff Cov_j(mu_ij, h_j(x)) = Lambda_pop,i(x) != 0, which is NOT implied by P(mu = 0) = 0. Counterexample: fresh x with K(xi, x) = 0 for every xi in supp(nu) (or any h_j(x) independent of the row field): all signs converge to sign(mu) and mu != 0 a.s., yet the sum is a CLT sum of size sqrt n. Constant: in the jointly Gaussian model rho = sqrt(2/pi) Corr(mu, h(x)) = sqrt(2/pi) Lambda/ sqrt(<g, T g>); then mu_E^2 = rho^2 = (2/pi)/P_eff gives P_eff(inf) = 1/Corr^2. Fix [H4] for Adam to "Corr(mu_i., h(x)) != 0 with n-free law" (the same as SGD's Lambda_pop != 0). Verdict table rows "LLN iff P(mu=0)=0" must be replaced. |
| Thm 5 (i),(iii), in-batch advantage | CORRECT | Increasing-in-Q coherence (sign agreement -> 1) correct given Lambda != 0; own-term shifts sign probability by ~ X_p phi(SNR)/(tau sqrt Q): agrees with A's T6. |
| Thm 6(a),(b) | FIX | (a) is true as an identity, but the verdict row "Q3: no exponent change for Frobenius/linear reads (type A)" is refuted by A's CE-1 whenever [H4] fails (F1; Frobenius exponent -1 -> -3/2). Add the [H4] premise to the row. |
| Thm 6(c) | FIX | Noise bulk op norms correct (n s_g/Q for Q <= n, 2 s_g sqrt(n/Q) for Q >= n; Q = n matches within the Wigner factor 2). But the spike threshold is misstated: signal op norm n s_g m vs noise edge 2 s_g sqrt(n/Q) gives detectability m > 2/sqrt(nQ), and the BBP point is m ~ 1/sqrt(nQ), not "m sqrt Q <~ 1" (that is the entrywise sign SNR). Spectral detection is easier than entrywise sign by sqrt n. B's own noise/signal ratio 1/(m sqrt(nQ)) contradicts the sentence. Muon "exponent unchanged": true for the in-batch action (isometry both sides) but not for a FRESH x: fixed-Q fresh effect eta sqrt(Q/n)|x| (rank Q) vs eta |x| at Q >= n; adversary B1 has this right. |
| CE1 | CORRECT | rms eta Q^-1/2, mean eta m, noise eta sqrt((1-m^2)/Q), crossover Q ~ m^-2. (Normalisation slip: with f = w.h/n, df has an extra 1/n; absorbed in eta.) It is the c_pop = 0 case; exponent changes along Q = n^a only because the population signal is absent. |
| CE2 | CORRECT | MP edges (1 +- sqrt(Q/n))^2: Q/n = 1/4 -> [0.25, 2.25]; hard edge lmin ~ n^-2 at Q = n; rank n < Q beyond. gamma in [128, 1024] at release. |
| Sec 6 (fix Q large) | CORRECT | Q/n fixed makes noise/signal ~ n^-1/2: drifts for non-width reasons. |

## Part 2. Reconciliation

### (i) Relation of the hypothesis sets

- Kernel vs pairing. A's [H-pop] is a property of the data kernel T on L^2(nu): lmax(T) bounded below, n-free. B's [H4] is a
  property of the pairing (T g)(x) = Lambda_pop(x) = integral K(x, xi) g(xi) d nu, resp. Corr(mu_i., h(x)) for sign.
  [H4] => [H-pop] (T g != 0 forces T != 0, T PSD compact so lmax > 0). Not conversely (g can be orthogonal to the top
  eigenfunctions, or x unrelated to supp nu). So B's is STRONGER and read-specific; A's is necessary, not sufficient.
- A's [H-r] (r << n). Under F2 every limit kernel is n-free, so r_inf = 1/lmax(T) is n-free: [H-r] holds for n >> r_inf
  and is then a FINITE-n crossover in r_inf/n, not an extra exponent hypothesis. [H-r] has content only when the
  input law scales with n (CE-1: x_q uniform on S^{n-1}, K0 = I_Q, T = 0, r_inf = infinity).
- Read scopes differ. A also covers top-spectral reads (lmax, op norm, polar of the signal part): uniform under [H-pop]
  because lmax(K^) = Q lmax(T)(1 + O(n^-1/2) + r/n). B's [H3] excludes all spectral reads. Bulk/bottom reads (lmin, K^-1, rank,
  polar factor of a noise-dominated G) are non-uniform in BOTH (Q > n gives K^ rank n < Q), consistent. B's [H3] is
  therefore too coarse in one direction (top-spectral reads are fine) and A is silent on the sign/coordinate-wise
  structure.
- [H7] (B) and G2 (A) are the same technical gap (trained, multi-step backward). [H6] log Q <= cn is the only place Q
  appears in B's proofs; A's analogue is V/n.
- Verdict: DIFFERENT but nested on the kernel side: B[H4] => A[H-pop]; A[H-r] is implied by [H-pop] in the TP class.
  A single hypothesis suffices for exponents of class-T reads (token-averaged, coordinate-sum, top-r spectral):
  **c_pop(x) := population pairing of the update with the tested input is nonzero and n-free.** Everything else
  (r_inf/n, P_eff(inf)/n, log Q/n, B_noise/Q, k/n) sets the finite-width/constant corrections.

### (ii) Is CE-1 inside the TP input model?

Outside, as a TP-class counterexample: its inputs are Q independent n-vectors (input dimension n, K0 = I_Q, atomless
nu with delta kernel), so every population coherence is 0 or O(1/n) (here Lambda_i(x) = c x_i/n). By F2 the TP class
has K n-free. It is nonetheless real for LMs in two places: (a) the embedding table with V >> n atoms: K0 = I_V,
response gain 1/min(V, n) for FLAT token laws; for Zipf-1, V = 50304 the effective atom count is 1/sum f^2 = 79.05
(zeta(2)/H^2 = 1.6449/130.03 = 0.01265), so the release sits at V_eff << n; (b) hidden layers whose position kernel has
a delta-like part (distinct contexts): the content is whether the kernel has an n-free positive component (common mode,
position, shared token). Engine data say yes (P_eff finite, 42 for lookup reads, 700-3,900 deeper at the proxy shape).
CE-1 therefore does not threaten TP-class programs; it is the exact negation of c_pop != 0.
Corollary the provers missed: for sign/Adam step 1 the engine's collision P_eff law is coordinate-wise (columns of the
table independent), exact for any V and n, so V >> n does not matter there; for SGD it does (cross-talk x_q . x_p ~
n^-1/2), through the per-token ratio f_u^2 n / p_c.

### (iii) The lead's DRAFT synthesis

Mostly right; five breaks, one qualifier.

1. "(a) c_pop != 0 (no structural zero)": the parenthetical is B's error (Thm 5). c_pop is a CORRELATION
   Corr(mu_i., h(x)) (SGD: Lambda_pop(x)), not mu != 0 a.s.; and it must be n-free (CE-1 has c_pop ~ 1/n != 0).
2. "n-free in the TP class": true for a fixed atom/data law as n -> infinity; at the release V >> n the TP limit with V
   fixed is not the program. n-freeness then rests on Bernstein + union bound at init (B Thm 1, any V) or on the
   coordinate-wise law (sign), and for steps >= 1 is the open [IH]/G2.
3. "(b) type A": replace by "class T" (token averages, coordinate sums, top-r spectral data with r n-free); exclude
   bulk/inverse/rank reads, any lower bound on W0^T g at rho >= 1 after training, SUMMED backward products
   sum_q c_q W0^T g_q (B Thm 2 is per token), and token-mixing downstream (attention, T = 1024 >= n).
4. "(c) uniform master theorem, gap G1/G2": for fixed V it holds by compactness plus equicontinuity (no explicit C(V,k));
   G1 is needed only for V = V(n) -> infinity; the multi-step statement is G2 and is open. The draft is also for k fixed:
   the release has k = 512 steps and Section D of the adversary shows a separate k/n correction (Gronwall e^{Ck}).
5. "P_eff(inf) = O(1/c_pop^2)": correct. Exact form in the engine's Gaussian model: mu_E = E[x sign G]; mu_E^2 =
   (2/pi)/P_eff; as Q -> infinity G_ij -> mu_ij and mu_E -> c_pop^sign := E_j[sign(mu_ij) h_j(x)], so
   P_eff(inf) = (2/pi)/(c_pop^sign)^2 = 1/Corr(mu, h(x))^2 (Gaussian pair). In the one-row model
   1/P_eff(Q) = (Lambda + g/Q)^2 / (V_mu + tau^2/Q), which saturates at Q ~ g/Lambda and is consistent with the
   measured 107/68/51/42 at 1/16/64/256 sequences (falling toward a shared-mean limit). Constants: the engine's
   expectation-of-ratio (41.6) differs from the ratio of expectations (35.1) by 18%, so "~" not "=".
6. "If c_pop = 0, P_eff(Q) grows like Q": from the formula, ~Q if also V_mu = 0 (null kernel: 1/P = g^2/(Q tau^2)),
   ~Q^2 if V_mu > 0 but Lambda(x) = 0. Say "at least linearly in Q".
7. Qualifier: c_pop depends on the tested token x; for Zipf Lambda(x_u) ~ f_u, so 1/c_pop^2 ~ f_u^-2: rare tokens are
   CLT-class at every release width. Reads must be stated as mass-weighted (e.g. the mean-square action).
Also missing from the draft: Q enters constants for SGD through sampling noise B_noise/Q (n-free), and the finite-width
crossover has several n-free ingredients (P_eff(inf), r_inf, V_eff, k, B_noise/Q), not P_eff only.

Corrected statement (what the evidence supports).
  Theorem (corrected, step <= 1 proved; steps >= 2 conditional). TP-class program, fixed data law nu, token-separable
  downstream (or T-bounded mixing with n-free influence), mean-reduced loss, fresh iid batches, k fixed, log Q = o(n).
  Let a read be class T and let c_pop(x) be the population pairing of its update with the tested input (SGD:
  Lambda_pop(x) = (T g)(x); sign/Adam: Corr(mu_i., h(x))), n-free and nonzero for the mass-weighted tested input.
  Then (1) along every path Q(n) -> infinity the read equals its population value times (1 + O((log Q/n)^1/2 +
  r_inf/n + P_eff-type ratios) + O(sqrt(B_noise/Q)/c_pop)), so its width exponent is the fixed-Q TP exponent;
  (2) the in-batch sign read is A^2 = n(1 + (2/pi)(n-1)/P_eff(Q)) with P_eff(Q) -> P_eff(inf) = (2/pi)/c_sign^2
  finite, TP slope iff n >> (pi/2) P_eff(inf); (3) if c_pop = 0 the in-batch sign read has P_eff(Q) >~ Q and the SGD
  in-batch response has the 1/n floor of (**): the exponent changes along Q(n) >> n (CE-1, CE1).
  Hypothesis for steps >= 2: [IH]/G2 (uniform-in-Q propagation), unproved.

Engine SGD ALIGNED: yes, same premise. UPDATE_INPUT_ALIGNMENT already says it "fails if the tested input is unrelated
to the update's input side"; at fixed Q the in-batch own term (n/Q) g_p supplies relatedness for free, at Q >> n it does
not (own term 1/Q vs population 1/n in CE-1), so the premise must be reworded to "n-free population alignment of the
update with the tested input", not memorisation of the batch.
Adam random walk c sqrt(k/n): a separate duration effect. It is Q-independent (sign saturates; each gradient is weighted
once in total, sum_t (1-b1) b1^(t-s) = 1), vanishes in TP at fixed k, and is O(c) when n <~ k c^2; same family as A's G4
and B's G5 (k/n). It does not alter a Q exponent, but it is not covered by any theorem here.

## Part 3. Adversary

| # | Claim | Arithmetic | Verdict |
|---|---|---|---|
| 1 (§C) | in-batch sign amplitude slope 0.501 (P_eff = Q) / 0.663 (P_eff = T) | P = Q: 1 + 0.6366(255)/262144 = 1.000619, n=2048: 1.004970; amplitude slope 0.5 + ln(1.00435)/(2 ln 8) = 0.501. P = T: 1 + 162.3/1024 = 1.1585; 1 + 1303.1/1024 = 2.2726; 2048(2.2726)/(256(1.1585)) = 15.69, ln 15.69/ln 8 = 1.324 (A^2), 0.662 (A). h = pi P/2 - 1 = 1607 / 411,774. All correct. | Real but mis-framed (see below). |
| 2 (§D) | Adam walk c sqrt(k/n) | k=512: 1.414c, 1.0c, 0.5c at n = 256, 512, 2048; coherent/random ratio 1/(0.8 s_e sqrt(kn)) = 0.0035 at s_e = 1, n = 256 (sqrt(kn) = 362). Correct. | Separate k/n duration effect, exponent -1/2 = TP, constant O(c). |
| 3 (§B) | polar: fresh effect -1/2 -> 0, in-batch coherent share sqrt(n/Q) | sqrt(256/262144) = 0.03125, sqrt(2048/262144) = 0.0884. Correct. NS quintic 3.4445^5 ~ 485 not checked. | Genuine exponent change of a read, ENCODED by the engine (r = min(R, fan_in, fan_out)); see caveat. |
| 4 (§A) | op norm / stable rank of noise gradient | N entries var 1/(n^2 Q) (gamma sigma = 1/n); op = 2/sqrt(nQ) = 2.44e-4 (n=256, sqrt(nQ) = 8192), 8.63e-5 (n=2048); sr = n/4; BBP s > 1/sqrt(nQ), r < nQ/B_noise. All correct. | Real exponent change of op norm / sr; the engine reads neither for SGD/Adam coefficients. |
| §E | Zipf-1, V = 50304 | H_V = 10.8258 + 0.5772 = 11.403; p_c = 0.01265; cross/self = 1.283 r/sqrt n, r* = 12.5 / 35.3; mass H_12/H_V = 0.272, H_35/H_V = 0.364; sign r < 0.622 sqrt n = 9.9 / 28.2; participation 60.4 / 76.1; per-row Q f_r = 22,988/r, mass slope -0.249. All verified. | NO EFFECT on rms reads: occurrence-weighted self/cross = n sum f^3/p_c = n(8.107e-4)/0.01265 = 0.0641 n = 16.4 (n=256), 131 (n=2048): self wins. |

Corrections to the adversary.
- #1: neither declaration is what the engine has. Measured P_eff for lookup reads is 41.6 (not Q, not T), saturating
  in batch (107/68/51/42); the engine derives it only for lookup reads and calls every other sign read's crossover
  undetermined. For deeper matrices the measured 700-3,900 (proxy shape) gives h = (pi/2)P_eff - 1 = 1,099 to 6,125,
  i.e. INSIDE or above [256, 2048]: the local slope of the in-batch gain is mixed there. That is a crossover in
  P_eff(inf)/n, not Q/n (Q enters only through saturation), exactly what the engine's finite_width report encodes.
  The adversary's resolution ("population criterion binds, exponent -1") is not established: as Q -> infinity in-batch
  and population coincide, the population coherent term is n^2 c_sign^2 and "binds" iff n > 1/c_sign^2 = (pi/2)
  P_eff(inf), the same crossover. His s_e = sqrt(Q/B_noise) growth is the small-SNR linear regime only; for s_e >> 1
  E sign saturates at c_pop. With c_sign = sqrt(2/(pi P_eff)): P_eff 3,900 -> c = 0.0143.
- Unit slip in §C: B_opt 39.7 sequences x T = 1024 = 40.7k tokens, not 81k (he used 2048); conclusion unaffected.
- #3: the engine's polar rank r must be the rank of G (min(Q, n), until the detectability cut r_true <= nQ/B_noise),
  not P_eff; "R ~ positions per step" read as P_eff-type (41) would underestimate by a power of n. UNVERIFIABLE here
  (rules.py not re-read); flag.
- Missing from the adversary: A's CE-1 mechanism (population signal with stable rank ~ n); his own §A assumes low-rank
  signal, i.e. [H4]-type input.

Genuine exponent changes for reads the engine makes: only (1) the sign/Adam in-batch crossover (P_eff(inf)/n; engine-
known, no Q axis needed) and (2) Muon's fresh-input rank (engine-encoded, check the meaning of R). The op-norm change
(#4) and the walk (#2) are not coefficient exponents; Zipf cross-talk is no effect on rms reads.

## MUST-FIX list for RESULT.md

1. State the hypothesis as c_pop(x) = population pairing of update and tested input, n-free and nonzero, NOT
   "P(mu = 0) = 0" and not "kernel lmax > 0" alone; give the SGD form Lambda_pop = T g and the sign form Corr(mu_i., h(x)).
2. Strike B's Thm 5 "LLN iff P(mu = 0) = 0" and the verdict-table rows built on it; keep the Bernstein error bound only.
3. Strike "Frobenius/linear reads: no exponent change" and "class A is uniform in Q" unqualified: add F1 (absolute vs
   relative error) and CE-1's -1 -> -3/2.
4. Present A's [H-r] as a finite-width crossover (r_inf/n) in the TP class; it is an exponent hypothesis only for
   n-scaling input laws (CE-1). Say CE-1 is outside F2 and is the exact negation of c_pop != 0.
5. Give P_eff(inf) = (2/pi)/c_sign^2 = 1/Corr^2 and the one-row formula; say P_eff(Q) >~ Q if c_pop = 0; do not claim
   P_eff = Q or T anywhere; cite 41.6 and 700-3,900.
6. Release implication: for deeper matrices h = 1,099-6,125 lies in/above [256, 2048]; report the in-batch sign read as
   mixed-slope there (finite_width), with P_eff(inf) the quantity to derive; this is not a Q effect.
7. T3: replace the sqrt(r/n) top-eigenvalue claim by O(n^-1/2) + r/n for spike-dominated K (4.4% -> 0.56% for the
   Zipf spike), keep the exponent condition r = o(n); add the non-degeneracy condition on the Weyl step.
8. T4: drop the tp4b item-27 quote as support for master-theorem uniformity; fixed-V uniformity is compactness +
   equicontinuity; G1 = V(n) -> infinity (release V >> n) and multi-step G2 stay open.
9. B Thm 2: state the token-separable-downstream hypothesis; note it fails for every attention-downstream matrix
   (T = 1024 >= n), and does not bound summed backward products; the ρ >= 1 trained lower bound stays a premise
   (PRODUCT_SCALE_COEFFICIENT / TRAINED_RANDOM_BACKWARD_INDEPENDENCE unchanged).
10. B Thm 3: say it bounds the init matrix's W0^T g and, at the readout (rho = V/n), the upper bound is a polynomial
    slack, not an exponent statement.
11. B Thm 6(c): fix the BBP threshold to m ~ 1/sqrt(nQ) and the Muon fresh-input exponent change (-1/2 -> 0).
12. A T1(e): sqrt(n/sr), not sqrt(sr).
13. Reword UPDATE_INPUT_ALIGNMENT for Q >> n: n-free population alignment, not in-batch memorisation.
14. Scope: all statements are k fixed, step <= 1 proved; the release's k = 512 adds a k/n correction (adversary §D,
    A G4, B G5), tail tokens (Lambda ~ f_u) are CLT-class, reads must be mass-weighted.
15. Protocol: fixing Q (not Q/n) is supported (A §6, B §6, F1 consequence); measure P_eff(inf) / c_sign per matrix at two
    widths as validation (not an engine input).
