# R3 referee of O12 (W12a vs W12b): per-quantity onset, F-dominators, polylog window, finite K, gain-1 at |m| = 1

Read-only; nothing run. Every check below is by hand. Sources read: spec Task 6 + section C, `P452_referee_T2.md`, W12a, W12b
(T2a/T2b only through the referee's confirmations and the two files' quotations). Notation as W12a/W12b.
Convention: pair p = (i,m), M_p = A_i. - e_i, P_Z = pairs with row not in Z, sigma(Z;d) the LP, L_i = max_{Z not i} sigma(Z).

## 0. Verdict table

| Claim | W12a | W12b | Referee |
|---|---|---|---|
| Sign-free per-quantity lower bound T_i >= c n^{L_i^all}, upper cap only | Thm 1 | Thm 1 | **CONFIRMED** (both). Re-derived, not broken (section 1). |
| Polylog window c n^{L_i} <= T_i <= N C n^{L_i} ln n, positive (S) | Thm 4, no restart | Thm 5, restart chain | **CONFIRMED** (both). ln n does not compound; the two proofs are the same argument (section 2). kappa_0 vs eps_0 immaterial. |
| Dijkstra form L_i = max_{Z subset J_i} sigma(Z) | Prop 1.2 | (none) | **CONFIRMED**; its engine sentence is unsound as worded (MUST-FIX 4). |
| Per-quantity upper certificate, signed, staged boxes (D^Z) | Thm 3 | Thm 2 (box (D) only) | **CONFIRMED** both; Thm 3 contains Thm 2 (section 3). Two statement gaps (MUST-FIX 6, SHOULD-FIX 4). |
| F-dominator of unknown sign, first onset | Thm F PROVED | Prop 4b CONDITIONAL + Lem 4a | **Thm F CONFIRMED for ODE**; Euler "same proof" is not written (SHOULD-FIX 1). W12b's "engine cannot act" is superseded for the Thm F class. |
| Finite K, Euler | Thm 5 (k-bar steps) but engine text says "|K| steps" | Thm 6, k_K = max K + 1 | **W12b's rule is right; W12a's Thm 5 agrees with it; W12a's verdict/engine/spec wording "|K| steps" is WRONG** (section 4, MUST-FIX 3). |
| Finite K, ODE | Thm 5' (gfp of G_0, single interval) | Gamma_S per interval, composed | **CONFIRMED** at exponent level; W12b's composition is the general statement. |
| m = -1, monotone forcing | Thm 6: "T_i ~ T_F, slaved with factor 2" | 7b(ii)+7d: bracket, upper end needs F to reach 2 eps_0 | **W12a's exponent-equality claim is FALSE** (counterexample, MUST-FIX 1); W12b's bracket CONFIRMED. |
| LP' slaved rows (W12b Thm 7c) | (none) | "any signs elsewhere" | Sound for |m|<=q<1 rows; for m=-1 rows the forcing's input cone must be positive coherent (MUST-FIX 2). |
| Lean certificates | listed | listed | all decidable over Q and sound (section 5), with the corrections above. |

## 1. Sign-free lower bound (Thm 1 in both): re-derived

Setup: |c| <= c+, gates only shrink c, A >= 0, (S) upper cap |x_j| <= K for t >= T_j, T_j = first time |x_j| >= eps_0 < 1,
K_0 = max(1,K) >= eps_0. Fix i not in Z and rational (delta, sigma) with delta in [0,d], delta_Z = 0,
e_p + (M_p delta) >= sigma for every pair whose row is not in Z.
Boxes: B_j = K_0 (j in Z); 2b n^{-delta_j} (j not in Z, delta_j > 0); eps_0/2 (j not in Z, delta_j = 0).
1. Valid for every j in Z at every t, whatever the true saturation state: before T_j, |x_j| < eps_0 <= K_0; after, <= K. So Z need not be
   the true saturated set; no equation for Z-rows is used.
2. While all j not in Z obey their box: prod_l B_l^{A_l} <= max(2b,1)^{sum A} K_0^{sum A} n^{-(A delta)_j} (a column with delta_l = 0 has
   B_l <= 1, contributing 0 = (A delta)_l; a column in Z has delta_l = 0 by the LP). Each pair gives
   n^{-e_p} prod B^A <= C n^{-(e_p+(A delta)_j)} <= C n^{-delta_j-sigma} (pair constraint, row j not in Z). Hence |RHS_j| <= C1 n^{-delta_j-sigma}.
3. ODE: |x_j(t)| <= b n^{-d_j} + C1 t n^{-delta_j-sigma}; Euler: |x_j(k)| <= |x_j(0)| + sum_{l<k}|RHS_j(l)| (triangle inequality, sign-free).
   With delta_j <= d_j and t < c n^sigma, c < min(b, eps_0/4)/C1: strictly inside 2b n^{-delta_j} (resp. eps_0/2). First-exit contradicts.
   In Euler the exit step uses only values at earlier steps, so it is strict. So i (not in Z) has |x_i| < eps_0 on [0, c n^sigma]. QED.
Attempted breaks, all fail: (a) a Z-row that has not saturated (covered, <= K_0); (b) sign changes of x_j (only |x_j| enters); (c) rows j not in Z
with delta_j = 0 and d_j > 0 (box eps_0/2 vs seed b n^{-d_j} < eps_0/4: needs b small, constant only); (d) P_Z empty (sigma = infinity, rows frozen, T = infinity).
Only gap in both files: if d_j = 0 for some row the seed is O(1) and the box needs b n^{0} < eps_0/2; both exclude d_i <= 0 (spec). Fine.
Sharpness (positive system attains L_i^all) is the referee-confirmed Thm B of T2a at exponent level (needs both halves of (S)). Hand check of the
sign flip example (W12b): x1' = x1^2, x2' = -n^{-3} x1, d = (1,2): sigma({1}) = 3 (only row 2, delta_1 = 0, e = 3), so T_2 >= c n^3.
|x2| <= n^{-2} + n^{-3} K t < eps_0 for t < c n^3. OK.
The uncapped-majorant failure CX1 (W12a) re-verified: x1' = x1^2 from n^{-1} gives x1 = 1/(n-t), x2' = n^{-3} x1, x2(t) = n^{-2} + n^{-3} ln(n/(n-t)),
reaches eps_0 only at t = n(1 - e^{-n^3(eps_0 - n^{-2})}) = n - O(e^{-cn^3}): exponent 1, not 3. Capped at kappa: ~ eps_0 n^3/kappa. Correct.

## 2. Polylog window (W12a Thm 4, W12b Thm 5)

Re-derived Thm 4 line by line.
- Stage: Z(t) = {j : T_j <= t}, constant on a stage; for j in Z, x_j in [eps_0, K_0] (positive system, (S) lower half, kappa_0 = eps_0), for j not in Z,
  x_j nondecreasing and < eps_0. Dual y optimal for sigma(Z;d) = min_{y in Delta(P_Z)}[y.e + sum_{j not in Z} d_j w_j^+], w = sum_p y_p M_p
  (weak duality: sigma <= y.e + w.delta <= y.e + sum w_j^+ d_j for any y; strong duality gives equality at the optimum).
- Phi = sum_r y_r ln x_r with y_r = sum_m y_(r,m) (sum_r y_r = 1). ODE: Phi' = sum_r y_r sum_m c e^{z_(r,m)} >= c_- sum_p y_p e^{z_p}
  (y_r >= y_(r,m), terms >= 0) >= c_- exp(sum y_p z_p) (Jensen), and sum y_p z_p = -(y.e) ln n + w.u.
  j not in Z: u_j in [ln a - d_j ln n, ln eps_0], ln eps_0 < 0, so w_j u_j >= w_j^+ (ln a - d_j ln n) for either sign of w_j (w_j < 0 gives w_j u_j > 0).
  j in Z: |w_j u_j| <= |w_j| U, constant. So Phi' >= c'_Z n^{-sigma(Z;d)}.
- Euler: y_r ln(1 + sum_m u_m) >= sum_m y_(r,m) ln(1+u_m); v -> ln(1 + c_- e^v) is convex increasing; Jensen. Correct.
- Phi < ln eps_0 on the whole stage (every row of supp y is unsaturated); Phi(start) >= sum y_r(ln a - d_r ln n) because x_r(start) >= x_r(0) by
  monotonicity. This uses the ORIGINAL deficits d, not d'. So the stage length is <= H(Z) := [(sum y_r d_r) ln n + ln(eps_0/a)] n^{sigma(Z;d)}/c'_Z.
- The stage ends when some row enters Z (it must be in supp y). Z grows strictly, at most N stages, all with i not in Z before T_i, so
  sigma(Z_s;d) <= L_i, and T_i <= sum_s H(Z_s) <= N C n^{L_i} ln n. Lower end: Thm 1.
ln n does not compound: every stage bound is absolute (it restarts nothing; Phi(start) is bounded below by the initial profile), so bounds ADD. W12b's chain
"T_{pi(s+1)} <= T_{pi(s)} + C n^{sigma(Z_s)} ln n" is literally the same sum; its use of x_j(t_0) >= a n^{-d_j} is the same monotone bound. Confirmed: no
restart at d' and no monotonicity of sigma in d is needed.
Sharpness: CX3 (W12a) re-derived: sigma({1}) = 3 (pair of row 2: e = 3, M = (1,0), delta_1 = 0), sigma(emptyset) = 1, L_2 = 3; after T_1 ~ n,
x1 = kappa, x2 = x2(T_1) exp(n^{-3} kappa (t - T_1)), x2(T_1) = n^{-1}(1+o(1)) (n^{-3} int x1 = O(n^{-2}) -> 0), so T_2 = n^3 kappa^{-1} ln(eps_0 n)(1+o(1)).
So ln n is attained for a non-first quantity (r = 1 cannot be lowered); E3 attains the other end. Both W12a and W12b sharpness claims confirmed.
**kappa_0 vs eps_0 (W12b item 9).** If (S) only says |x_j| >= kappa_0 for t >= T_j with kappa_0 <= eps_0, Thm 4/5 still hold: kappa_0 enters only through
U = max(|ln kappa_0|, ln K_0) and W12b's hat-y_j := kappa_0 instead of eps_0, constants only. The window and exponents do not depend on the convention.
The convention matters only for T2b's "first time reaching kappa_0" per-quantity step, which neither file uses.
**Prop 1.2 (Dijkstra).** Re-derived: let J_i = {j != i : L_j <= L_i}, tau-bar = max_{Z subset J_i} sigma(Z) <= L_i, B = N C n^{tau-bar} ln n.
Every row j not in J_i has T_j >= c n^{L_j} > B for large n because L_j > L_i >= tau-bar (strict gap beats ln n). So up to time B only rows of J_i U {i}
can enter Z; every stage dual-bound argument above applies with Z subset J_i (the supported row that must saturate cannot be outside J_i U {i}). Hence
T_i <= B, and L_i <= tau-bar. Correct. Note the strict gap is essential: ties (L_j = L_i) must be in J_i (they are).

## 3. Signed per-quantity upper certificates

**W12a Thm 3 (staged (D^Z)).** Re-derived.
- gamma_Z(lambda) = e' - e-bar - sum_{j not in Z}(A-bar - A')_j^+ d_j. Bounding tau'/prod tau_m^{lambda_m} = n^{-(e'-e-bar)} prod |x_j|^{(A'-A-bar)_j}:
  negative exponents j not in Z use x_j >= x_j(0) >= a n^{-d_j} (a factor n^{+d_j (A-bar - A')_j}), positive ones the cap K_0, saturated j (in Z) are
  O(1) both ways via [kappa_0, K_0]. Gives <= K1 n^{-gamma_Z}. AM-GM: prod tau_m^{lambda_m} <= sum_P tau. So sum_U |c tau| <= (c_-/2) sum_P tau for n >= n_0,
  RHS_i = sum_P c~ tau with c~ = c(1+rho), |rho| <= 1/2. x_i > 0 and nondecreasing, so the box [x_j(0), eps_0) stays forward invariant on its lower side;
  no horizon, no G-terms. Then Thm 4's stage argument runs for the positive system. Chain with Z subset J: sound.
- Rows j not in J (primal certificate sigma_j > tau-bar) cannot saturate before B = N C n^{tau-bar} ln n < c n^{sigma_j}: same strict-gap argument as Prop 1.2.
- CE-C re-verified: row 1: P n^{-1} (A = 0, e = 1), U c x1 x2^2 (A' = (1,2), e' = 0): gamma = 0 - 1 - 0 = -1 < 0 for Z = {2} AND for Z = emptyset
  (all (A-bar - A')^+ vanish). W12a's remark that the staged certificate "sees what the initial-box (D) of Thm 2.2 misses" mislabels the reason: both Z fail here,
  because W12a's boxes have no envelope (upper end eps_0). The certificate is correctly refused; for c < 0, x1' = n^{-1} + c x1 x2^2 with x2 = O(1) gives T_1 = infinity.
**W12b Thm 2 (box (D) per quantity).** Re-derived: same proof with the region R = {|x_j| in [(a/2) n^{-d_j}, K]}, uses d_j even for saturated j (pessimistic).
Its step (1) proves sigma_P(Z) = sigma_all(Z) via the lambda-average of the row-k constraint plus gamma^box > 0 (with delta <= d). Correct. Thm 2 is the special case of Thm 3 where
gamma^box <= gamma_Z for every Z. W12b's G-type remark (sandwich only) is correctly marked CONDITIONAL.
**Gaps.** (i) Thm 3's closing "with y^Z optimal, tau-bar = L_i^all" silently needs sigma_P(Z) = sigma_all(Z) for every Z subset J minus {i}; this follows from (D^Z)
exactly as W12b step (1) (with delta_Z = 0 the sum is over j not in Z), but W12a does not say it (MUST-FIX 6). (ii) Both: positive seeds x_k(0) > 0 and A >= 0 must be in the statement.
Necessity remarks (U-only row frozen; gamma = 0 order-only x^2 - x^2) re-checked and fine.

## 4. Finite K: the conflict resolved

Euler order recursion (W12b Phi_S, W12a d'(k+1)): d(k+1)_i = min(d(k)_i, min_{p active at step k, row i}(e_p + (A d(k))_i)). Exactness of one step
(constants multiply, finitely many steps): x_i(k+1) = x_i(k) + sum c_p monomial, all c in [c_-, c_+] on active pairs, all terms >= 0, so the sum is within constants of its
largest term. This is correct in both files.
**The deciding example (K = {5}, other pairs active at steps 0-4).** Single row, d = 3, Euler
 x_{k+1} = x_k + x_k^2 + c1 n^{-1} 1[k=0] + c2 n^{-1/2} 1[k=5],  c in [c_-, c_+].
Pairs: sq (A=2, e=0, K = N), p_a (A=0, e=1, K={0}), p_b (A=0, e=1/2, K={5}); sup of finite K's = 5, so k-bar = 6.
Steps: delta(1) = min(3, 0+6, 1) = 1; steps 1-4: min(1, 2) = 1; step 5: min(1, 2, 1/2) = 1/2. So d' = 1/2 after 6 steps. By hand: x(1) = n^{-3} + n^{-6} + c1/n ~ c1/n,
x(5) = c1/n (1 + O(1/n)), x(6) = c2 n^{-1/2}(1 + o(1)); then x_{k+1} = x_k + x_k^2 blows up after ~ 1/x(6) = n^{1/2}/c2 steps. Exponent 1/2, equal to
sigma({sq}; d' = 1/2) = 1/2 (LP: delta <= d', delta >= sigma).
- k-bar = max K + 1 = 6 full-system steps (W12b): d' = 1/2, exponent 1/2. CORRECT.
- "|K| steps": |K_a| + |K_b| = 2 (or max |K_p| = 1) gives d' = 1, predicts exponent 1 (T ~ n). WRONG.
- No step count at all (referee's old d): sigma(sq; 3) = 3. WRONG.
Single-gate variant (referee's (a) generalised): x_{k+1} = x_k + x_k^2 + c 1[k=5], d = 3: 6 steps give delta(6) = min(3, 0) = 0, T = O(1), exponent 0;
"|K| = 1 step with p_0 off" gives d' = 3 and exponent 3. WRONG; one step with p_0 forced on coincides with the truth only by accident.
Chain variant where steps 1-4 move orders by other pairs (x1 += c n^{-1}; x2 += x1; x3 += x2; gated p_0: x4 += c 1[k=3] x3, x4 += x4^2): d(4) = (1,1,1,1) after
4 steps; one step gives (1,3,3,3). So the intermediate steps, not just K's steps, move d': the rule is k-bar full steps.
**Verdict:** W12a's Thm 5 itself defines k-bar = 1 + max(sup of finite K_p, max of complement of cofinite K_p) and runs k <= k-bar, which equals W12b's k_K. W12a's verdict row,
section 6 engine item (i), and section 8 spec text say "|K| steps" (inherited from the referee, item 1 of P452_referee_T2): that wording is the error. **W12b is right: k_K = max K + 1,
not |K|; the referee's phrase is correct only when K = {0,...,|K|-1} is an initial segment.**
Referee counterexamples: (a) Euler x + x^2 + c 1[k=0], d = 3: delta(1) = min(3, 0) = 0, d' = 0, T = O(1): exponent 0, matches both files (neither claims a window since d' = 0).
(b) ODE x' = x^2 + n^{-1} 1_[0,1]: Phi(3) = min(3, 1, 6) = 1, Phi(1) = min(1, 1, 2) = 1, gfp 1; x(1) = n^{-3}/(1 - n^{-3}) + n^{-1}(1 + O(n^{-1})) ~ n^{-1}; then x' = x^2 from n^{-1} blows up at t ~ n:
exponent 1 in (sigma* = 1/2, 3). Matches both. ODE sublinear 2-cycle (W12a CX4c) re-verified: x = (t/2 + n^{-1})^2 reaches 1/4 at t = 1; iterates d/2^l never 0, gfp 0.
So the ODE needs the exponent-level fixed point, not finite steps; Euler needs the exact finite iteration (the Euler recursion is exact at each step, no limit).
**ODE general form (W12b).** Active sets S_1,...,S_r on successive O(1) intervals: d' = Gamma_{S_r} o ... o Gamma_{S_1}(d), Gamma_S(delta) = largest pre-fixed point <= delta of Phi_S
(Knaster-Tarski; Kleene limit since Phi_S is monotone continuous). Upper envelope: any delta_ <= min(d, Phi_S(delta_)) gives x <= C n^{-delta_} on O(1)/c windows (Lemma 0.1, constants multiply finitely many times); lower:
Picard step dyadic gives deficit <= Phi_S^k(delta) for every k. Confirmed. W12a Thm 5' is the one-interval case (K = [0,t_0]); it does not state the composition. No log window in the ODE (constants depend on eps) correct.
**Window after k-bar (Thm 5 / Thm 6).** Restart at k-bar with seeds [a',b'] n^{-d'}; pairs S_infty (c in [c_-,c_+], others 0): Thm 4 upper, Thm 1 lower: c n^{sigma'} <= T - k-bar <= C n^{sigma'} ln n,
sigma' = sigma(S_infty; d'). Hypothesis needed (W12b has it, W12a drops it): d' > 0. If some d'_i = 0, x_i(k-bar) is an O(1) constant whose position relative to eps_0/2 is not determined by orders; the
bootstrap box eps_0/2 can fail; only sigma' = 0 statements (trivially fine) survive (MUST-FIX 5).
W12b Cor 6b (FB, K data-dependent in {0..k-bar-1}) re-derived: d'_hi = Phi_{all but p_0}^{k-bar}(d) (pair never on) gives x(k-bar) >= a'' n^{-d'_hi} by cooperative comparison (c >= 0);
d'_lo = Phi_all^{k-bar}(d) gives x <= b'' n^{-d'_lo} (upper order bound holds for any activity pattern). d'_lo <= d'_hi so the LP bracket is ordered. Sound. W12a Cor 5.2 (monotone in t, non-uniform n_0) agrees.
Weak points of W12a Cor 5.2: "pair matters iff limit exceeds sigma*_all" stated with an unfinished sentence ("..."); drop it.
If c in [0,c_+] off K: two recursions (d^up only from pairs with c >= c_-, d^lo from all possibly active pairs): both files agree; sound.

## 5. Q2 F-dominator (W12a Thm F, W12b Lem 4a/Prop 4b)

Re-derived Thm F (ODE). I(t) = s(x_i - x_i(0)) obeys c1 tau0 <= I' <= c2 tau0 (c1 = (1-theta)c_-, c2 = c_+ + theta c_-). tau0 nondecreasing (other rows positive coherent), so J = int tau0 is convex, J(lambda t) >= lambda J(t).
t1 = inf{c2 J >= |x0|/2}, t2 = inf{c1 J >= 2|x0|}; J(t1) = |x0|/(2 c2), J(t2) = 2|x0|/c1, ratio 4 c2/c1 = Lambda, so t2 <= Lambda t1 (convexity). t1 <= t2 always.
Outside W = [t1,t2]: t < t1: |x_i| >= |x0| - I >= |x0|/2 >= l(t); t >= t2: |x_i| >= I - |x0| >= c1 J/2 >= l(t), l = (|x0| + c1 J)/3. Both algebra checks pass.
Rows k != i: F_k nondecreasing in |x_i|, so x_k' >= F_k(x_{-i}, l~), l~ = l off W, 0 on W. Shift x~(u) = x(u) (u < t1), x(u+delta) (u >= t1), delta = t2 - t1: rows jump UP at t1 (x_k nondecreasing),
and l(u+delta) = (|x0| + c1 J(u+delta))/3 >= (|x0| + c1 int_0^u tau0(x~))/3 =: zeta[x~](u) because J(t2) >= J(t1). So (x~_{-i}, zeta[x~]) is a supersolution of the cooperative system z
(z_i' = (c1/3) tau0(z_{-i}), z_i(0) = |x0|/3, other rows coefficient c_-), x~(0) = z(0) on the shared coordinates; a monotone functional zeta, jump upward: comparison holds. At T_z, either some z_k = eps_0
(so x~_k >= eps_0, i.e. onset of x by T_z + delta) or z_i = eps_0 (so |x_i|(T_z+delta) >= l >= eps_0). T_first <= T_z + delta <= (1 + Lambda) T_z. Correct. LP equality sigma*_all = Sigma* by (D) with lambda = e_{m0}: (A' - A0)_i = A'_i >= 0 so no lower bound on |x_i| needed. Correct.
CX2 re-checked: x1 = n^{-1} - n^{-2} t, |x1| < n^{-1}/2 on (n/2, 3n/2), zero at t = n; t1 = n/2, t2 = 2n, Lambda = 4. Refutes the "x_i >= (1-6 eta) x_i(0) persists" step of T2b 2.6.1; Thm F needs neither.
W12b Lem 4a re-derived: window bound t_b - t_a <= 15 (c~_+/c~_-) Lambda^2 t_a (their printed constant 90 (c_+/c_-) Lambda^2 is a valid but loose version of 45 (c_+/c_-) Lambda^2, since c~_+ = 3c_+/2, c~_- = c_-/2). Nit.
W12b's Prop 4b is the same theorem with a looser interface: W12a Thm F fills the flagged gap for the class "every other row positive coherent". Neither covers U-terms of other rows that need a lower bound on |x_i| (negative exponent), rows with self-coherent terms next to F, or cycles of F-rows: all correctly left OPEN. W12a's "CONJECTURE box-(D) suffices" and W12b's "compounding through cycles" are both unproved: fine as labelled.
Euler: "same proof" is not enough. Euler J is a discrete convex sum, I can overshoot a threshold by one increment c2 tau0 (possibly > |x0|), so t1,t2 satisfy t2 <= Lambda t1 + 1 only (when overshoot, t2 = t1 and W is empty, fine); the shift delta is an integer. Doable, not written (SHOULD-FIX 1).

## 6. Q5 gain-1 rows at |m| = 1 (Euler)

Re-derived: x_{k+1} = m x_k + F_k, m = -1: y_k = (-1)^k x_k satisfies y_{k+1} = y_k + (-1)^{k+1} F_k exactly, so x_k = (-1)^k (x_0 + S_k), S_k = sum_{l<k}(-1)^{l+1} F_l.
F >= 0 nondecreasing: k even, S_k = sum (F_{2j+1} - F_{2j}) in [0, F_{k-1} - F_0]; k odd, S_k = S_{k-1} - F_{k-1} in [-F_{k-1}, -F_0]. So |x_k| <= |x_0| + F_{k-1} (W12a Thm 6, W12b 7b(ii) agree).
x_k + x_{k+1} = F_k gives max(|x_k|,|x_{k+1}|) >= F_k/2 (W12b 7d; sign-free for |m| <= 1).
**Counterexample to W12a Thm 6's exponent equality (and its Engine (iii)).** F_l = min(l s, 1.5 eps_0), x_0 = 0 (s = n^{-f}). Ramp: x_{2m} = x_{2m+1} = s m, i.e. |x_k| ~ F/2. After the plateau F = f0 = 1.5 eps_0 the map is
x_{k+1} = f0 - x_k, a 2-cycle {u, f0 - u} with u ~ f0/2 +- s/2: |x_k| ~ 0.75 eps_0 < eps_0 forever. So T_i = infinity while F crossed eps_0 at time eps_0/s. W12a's "T_i is bracketed by the crossing
times of F at eps_0 - |x_0| and 2 eps_0" is true only as a bracket whose upper end may be infinity; "exponent of T_i = exponent of T_F ... no n^gamma amplification" is false in general. W12b states the right condition ("needs |F| to reach 2 eps_0 [N]").
**F must be monotone on the run, not only structurally.** F is nondecreasing only while its inputs are unsaturated: (S) lets a saturated input wander in [kappa_0, K], so F built from it can oscillate, and then the lemma's hypothesis fails and the alternating sum can resonate.
So the bound |x_k| <= |x_0| + F_{k-1} holds on [0, T*) with T* = first onset among F's inputs. Exogeneity (W12a) is unnecessary: the identity is exact for any F sequence, and endogenous but monotone F (W12b's slaving system, F = x_2 with x_2' = x_1^2 >= 0) is fine. W12a's "endogenous: undetermined" should read "non-monotone: undetermined".
W12b LP' (Thm 7c): |x_i| <= |x_0| + max_l |F_l| gives delta_i <= min(d_i, min_{p in F_i}(e_p + (A delta)_i)) with no time factor; sound. Slaving.py check: LP' sigma' = 1 at g = 2: x1 ~ x2/2, x2' ~ x2^2/4 from n^{-1}, T ~ n. Consistent.
For |m_k| <= q < 1: |x_k| <= q^k |x_0| + max|F|/(1-q), sign-free: LP' valid for any signs there. The claim "any signs elsewhere" is false for m = -1 rows (needs monotone F, i.e. F's input cone positive coherent): MUST-FIX 2.
W12a items 3 (bracket for m = 1 - mu), 2 (m = 1 + c n^{-gamma} a pair), 5-7 (CX5, CX6) re-checked (e.g. CX6: m = 1 +- eta, F = n^{-f}: growth vs x -> F/eta): correct.
Lemma 7a (W12b): c-tilde in [-2,0] with tau <= 1 gives |m| <= 1, |x_{k+1}| <= |x_k| + |F_k|; sound.

## 7. Lean certificates: soundness and decidability

All accept conditions are finite rational checks over Q:
1. Row-masked primal (Thm 1): delta in [0,d]^N cap Q, delta_Z = 0, i not in Z, min over P_Z of (e_p + M_p delta) >= sigma. Sound by the bootstrap (finite induction in Euler; ODE by first-exit). Decidable.
2. Dual (Thm 4/Thm 3 stage bound): y >= 0, sum y = 1, supp y in P_Z, value v(y) = y.e + sum_{j not in Z} d_j (sum_p y_p M_pj)^+ <= tau-bar. Weak duality needs no optimality. The statement being certified is the analytic stage bound H(Z) (Jensen per stage plus finite sum over <= N stages); the accept condition is decidable, the soundness lemma is analytic (Lemma 0.3).
3. (D^Z): rational lambda in Delta(P_i), gamma_Z(lambda) > 0 (strict). Decidable; one per (Z subset J minus {i}, U-pair of a row not in Z).
4. Pruning primals: one per excluded row j with sigma_j > tau-bar (strict, rational).
5. Min-plus trace (Euler finite K): each step an equality or "<=" check of rationals; upper-deficit d'' needs d''(k+1)_i >= min(d''(k)_i, min over pairs with c >= c_- of (e_p + (A d''(k))_i)); lower-deficit d''' needs <= min over all possibly active pairs. ODE: pre-fixed delta_ <= min(d, Phi_S(delta_)), upper deficits from any finite iterate. Decidable, sound by exactness induction.
Weak points: the "dual value equals sigma" equality form (Cert) is only needed for the primal-equal-dual exactness claim, not for the upper bound. The certificate for Thm 3 must also carry the P-pair list with c >= c_- (coherence is a stated premise).

## 8. Engine consequences: soundness audit

Sound as proposed: per-quantity lower window [n^{L_i^all}, infinity) for any signs/gates (Thm 1); window [n^{L_i}, n^{L_i} ln n] for positive (S) (Thm 4); pruned family (once MUST-FIX 4 is applied); signed upper bound only with Thm 3 data
(and never an upper bound for a negative coefficient off a certificate); Euler finite-K via the trace with k-bar steps; Thm F for the stated class.
**Not sound as written:** W12a engine (iii) (m = -1, "T_i ~ T_F"); W12a engine (i) for finite K ("|K| steps"); W12a Prop 1.2 engine sentence ("subsets of {j: primal-certified L_j <= tau-bar}" is an upper claim no primal can certify; the safe set is the complement of the primal-excluded rows, a SUPERSET of J_i; using a subset drops stages).
W12b engine rows are sound; row "Lem 4a / Prop 4b" is now superseded for the Thm F class; Thm 7c row needs the input-cone clause.

## 9. MUST-FIX (each with the corrected statement)

1. **W12a Thm 6, verdict Q5, engine (iii), spec item 6.** Replace "T_i ~ T_F, exponent of T_i = exponent of T_F" by: "m = -1 exactly, F >= 0 nondecreasing on [0, T*): then |x_k| <= |x_0| + F_{k-1} for k < T*, and max(|x_k|, |x_{k+1}|) >= F_k/2 for all k. So T_i >= min(T*, inf{k : F_{k-1} >= eps_0 - |x_0|}) and T_i <= 1 + inf{k : F_k >= 2 eps_0} (infinity allowed). The exponent of T_i equals that of the forcing only if F's time to reach 2 eps_0 is certified (same exponent as its crossing of eps_0)." Counterexample to the old statement: F_l = min(l s, 1.5 eps_0), x_0 = 0: T_i = infinity.
2. **W12a Thm 6 and W12b Thm 7c/7b(ii).** State the premise as "F nondecreasing and >= 0 along the run until T*, T* = first onset among F's inputs (derived from positive coherence of those rows)", not "exogenous" (W12a) nor "any signs elsewhere" (W12b Thm 7c). For |m| <= q < 1 rows no monotonicity is needed (any signs). The m = -1 bracket applies only to first-onset or to times before T*.
3. **Finite K wording (W12a verdict Q4, section 6 engine (i), section 8 spec text; also the spec's Task 6 item 4).** "Euler, finite K_p, c = 0 off K_p: d'(0) = d, d'(k+1)_i = min(d'(k)_i, min over pairs of row i active at step k of (e_p + (A^{(m)} d'(k))_i)) for k = 0..k-bar - 1 with ALL pairs active at their own steps; k-bar = 1 + max(sup finite K_p, max complement of cofinite K_p); NOT |K| steps (valid only if K is an initial segment). Then, with d'(k-bar) > 0 and no x_j(k) >= eps_0 for k <= k-bar: c n^{sigma-bar} <= T - k-bar <= C n^{sigma-bar} ln n, sigma-bar = sigma(emptyset; S_infty; d'(k-bar))." Deciding example in section 4 (exponent 1/2; |K| = 2 steps would say 1; no steps would say 3).
4. **W12a Prop 1.2 engine sentence.** Replace by: "restrict Z to subsets of J = [N] minus {i} minus {j : a primal certificate (Z_j, delta, sigma_j > tau-bar) exists}; J contains J_i, so the restricted max is >= the Dijkstra max; soundness of the upper bound needs a superset, never a subset, of J_i."
5. **W12a Thm 5(b).** Add the hypothesis d'(k-bar) > 0 (or x_i(k-bar) <= eps_0/2 certified when d'_i = 0), as W12b Thm 6 has; remove "(the row still imposed ... which is the LP's own convention)" as a proof step (the bootstrap box eps_0/2 can fail for an O(1) seed).
6. **W12a Thm 3, last sentence.** "With y^Z optimal over P cap P_Z, tau-bar = L_i^all" requires and follows from: under (D^Z) for all U-pairs of rows not in Z, sigma_P(Z) = sigma_all(Z) (proof: W12b Thm 2 step 1, summing lambda_m times the row constraints, delta <= d, delta_Z = 0). State it. Also state x_k(0) > 0, A >= 0, and that every row carrying a U-pair has a P-pair.

## 10. SHOULD-FIX

1. W12a Thm F is ODE-proved; write the Euler version (t2 <= Lambda t1 + 1, one-step overshoot, integer shift) or restrict the engine claim to the ODE-limit model.
2. W12a CE-C remark: the staged certificate fails for Z = emptyset as well (gamma = -1); drop "sees what the initial-box (D) misses".
3. W12b Thm 3 (uniform-density gates): replace "|x_j(u)| >= |x_j(t/2)|" for saturated j by the constant (kappa_0/K)^{sum A} factor (lower half gives only kappa_0); W12b Lem 4a constant: 45 (c_+/c_-) Lambda^2.
4. W12b Hyp tag "kappa_0 = eps_0 [C]" and W12a "kappa_0 = eps_0" are not needed; say "any kappa_0 in (0, eps_0]" with constants U = max(|ln kappa_0|, ln K_0).
5. W12a Cor 5.2 trailing "..." sentence; W12a Thm 5' state the composition over successive intervals (W12b Gamma_S o ... o Gamma_S).
6. W12a Cor 2.1 stays CONDITIONAL (sampling reduction checks out, Thm 4's Phi argument uses only inequalities and the [kappa_0, K_0] bounds for saturated coordinates); W12b Thm 3's Picard version is equivalent.
7. W12a section 5 "Engine (i)": list the hypotheses (D certificate with margin theta < 1 for every other pair of row i, every other row all-coherent, ODE model) so a plant can fire on each.
8. Plants: add the section-4 example (fault: |K| steps -> exponent 1; clean: 6 steps -> 1/2); the F_l = min(l s, 1.5 eps_0) m = -1 case (fault: T_i ~ T_F; clean: T_i = infinity vs bracket); fault: W12a Prop 1.2 with J_i replaced by a primal-certified-small subset.

## 11. Reconciled best statements for RESULT.md

**R1 (sign-free per-quantity lower bound; PROVED, ODE and unit Euler).** Any signs, gates, seeds in the n^{-d} class, A >= 0, (S) upper cap alone, |c| <= c+. For every i and Z not containing i and every rational (delta, sigma) with delta in [0,d], delta_Z = 0, e_p + M_p delta >= sigma on all pairs whose row is not in Z: T_i >= c n^sigma. Hence T_i >= c n^{L_i^all}; sharp (positive systems in (S) attain it). Certificate: one row-masked primal.
**R2 (polylog window; PROVED, ODE and Euler).** Positive system (c in [c_-, c_+], x(0) > 0, A >= 0, every quantity with a pair), (S) with lower half |x_j| >= kappa_0 for t >= T_j: c n^{L_i} <= T_i <= N C n^{L_i} ln n; both ends attained (E3, CX3); ln n does not compound (stage bounds add; each stage's potential starts from the initial profile d). Dijkstra form: L_i = max{sigma(Z) : Z subset of J_i}, J_i = {j != i : L_j <= L_i}; engine prune uses any superset of J_i (rows not primal-excluded at level tau-bar).
**R3 (signed per-quantity upper certificate; PROVED).** U-pairs (|c| <= c+) with, for every Z subset J minus {i} and U-pair (k,m') with k not in Z, rational lambda in Delta(P_k) with gamma_Z(lambda) = e' - e-bar - sum_{j not in Z}(A-bar - A')_j^+ d_j > 0; for every such Z a dual y^Z on P cap P_Z of value <= tau-bar; every row of J's complement primal-excluded (sigma_j > tau-bar). Then T_i <= N C n^{tau-bar} ln n; sigma_P(Z) = sigma_all(Z) under (D^Z); with a primal at tau-bar the window [c n^{tau-bar}, N C n^{tau-bar} ln n]. Without certificates only R1. Uniform-density gates: unchanged (Cor 2.1/Thm 3, sampling). Open: envelope/(G) versions and the path (time-dependent) lower envelope (CE-B, Ex 2.3 show box (D) is not necessary).
**R4 (F-dominator of unknown sign; PROVED ODE, first onset).** One row i with F-term s kappa tau0 (A0_ii = 0, s = +-1 unknown, kappa in [c_-, c_+]), remainder |R_i| <= theta c_- tau0 certified by (D) with lambda = e_{m0}, every other row positive coherent (may read |x_i|): sigma*_all = Sigma* (LP with the F-pair counted as coherent), c n^{sigma*_all} <= T_first <= (1 + Lambda) T_z <= C n^{sigma*_all} ln n, Lambda = 4 c2/c1. Open: U-terms of other rows needing a lower bound on |x_i|; self-coherent terms next to F; cycles of F-rows; Euler (rounding only).
**R5 (finite gate sets; PROVED).** Euler: the trace d'(0..k-bar) of section 9 item 3, k-bar = 1 + max(sup finite K_p, max complement of cofinite K_p) full-system steps, then the window after k-bar with sigma-bar = sigma(S_infty; d'(k-bar)) in [sigma*_all, sigma(S_infty; d)], d' > 0; the pair "matters" iff d'(k-bar) = d. ODE: exponent only, d' = Gamma_{S_r} o ... o Gamma_{S_1}(d) (largest pre-fixed points per constant-active-set interval); finite steps do NOT suffice (sublinear 2-cycle). c in [0, c_+] off K: bracket with d^up (pairs c >= c_-) and d^lo (all possibly active); FB data-dependent K inside {0..k-bar-1}: bracket [sigma(.; d'_lo), sigma(.; d'_hi)]; K depending on t: sigma-bar(t) nonincreasing as t -> 0 (pointwise, n_0 non-uniform).
**R6 (|m| = 1; PROVED parts).** m = 1: no pair. m = 1 + c n^{-gamma}: pair with e = gamma (c > 0); c < 0: G1 test with s-bar < gamma. m = -1 exactly, F >= 0 nondecreasing until T*: |x_k| <= |x_0| + F_{k-1}; max(|x_k|,|x_{k+1}|) >= F_k/2; T_i in [first F >= eps_0 - |x_0|, 1 + first F >= 2 eps_0], upper end possibly infinity; LP' lower bound for slaved rows (|m| <= q < 1: any signs; m = -1: forcing's input cone positive coherent). Endogenous non-monotone, state-dependent m_k: undetermined (CX5, CX6, parametric resonance).

## 12. Open (sharpest, after referee)

Signed per-quantity upper bounds beyond staged box (D^Z) (path region with lower envelope n^{-g_j(tau)}, g_i(L_i) possibly > 0); F-dominators with unsigned readers of x_i or self-coherent terms; ODE finite-K log window; no-log criterion for later T_i (needs grown deficits, residual Prop A.2); common zero-density gating per quantity; endogenous m = -1.
