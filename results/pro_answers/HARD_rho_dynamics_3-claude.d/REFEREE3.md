# Referee report: HARD_rho_dynamics_3-claude.txt, sections 0, 2, 3, 5, 6 (and 1 for faithfulness)

Independent of the author. Nothing in the repo was edited; no pytest, no Lean. Own checks in this folder:
`chk1.py` (sbar by Monte Carlo, 8e6 samples; f_j by deterministic polar quadrature), `chk3.py` (own integration of the
eta1 = 0 scalar system of ATTN3 B.2(e) with quadrature f_j). Hand derivations for 2.1, 2.4, Theorem Q, C1'.
Not checked: section 4 (Lean); EXCHANGE_EPS.md proofs (REFEREE_EPS.md taken as given); ATTN2's system (C.1) and its
constants; Theorem Q's lines for m_l, noise_l, T01; no network was simulated.
Not available: `map/theory.md` does not exist; `map/out/*` (the raw rows and tables MAP.md cites) is not in the
appendix, so section 2's numbers were checked against MAP.md's text only.

Verdict. The mathematics of 2.1 and of section 3's restatements holds, with one false "iff" and missing hypotheses.
The must-fixes are labels and wording that are stronger than the appendices, two misquotes, one selective report,
and one numerical example that sits exactly on a knife edge and whose appendix numbers are sampling artefacts.

## MUST-FIX

**M1. Section 0, T1: "Theorem A now holds ... at B = 1 and for every fixed batch at eps > 0, and for B >= 2 with the
exact sign under a no-atom condition".** WRONG as worded. Theorem A is the floor. For B >= 2 only the limit exchange
(T2, T3) is proved; 1.6 says "There is NO floor uniform over batches" and T1's own last line says "Not done: a floor
for B >= 2". "DONE for step one" inherits the error.
- Corrected: "The limit exchange (network -> recursion) is PROVED (network, mod MT) at T = 1 for eps > 0 and every
  fixed B, and for eps = 0, B >= 2 under (NA). Theorem A (the floor) is proved at B = 1 only, eps > 0, for bounded
  a = c^2 L sigma1^2 sigma2^2/(2 q0); frozen embedding and read."

**M2. 2.4, first bullet, label PROVED: "the memoryless damped step is (lr/eps)-Lipschitz in the gradient: no jumps,
no gaps, a root exists."** OVERCLAIMED for the model of section 2 (ReLU). MAP.md 2.6 itself says: "At finite n and
smooth activation the T-step map c -> theta_T is then Lipschitz in c; with ReLU the gradient itself jumps at
training-kink crossings". A row of dL/dW1 carries 1{z_i > 0}, so at T >= 2 the damped step jumps by O(eta n^-1/2)
(Frobenius) each time a training pre-activation crosses 0. Existence of a root also needs inf_c J > 0 (M3).
- Corrected: "PROVED: the step is (lr/eps)-Lipschitz in the gradient. For a smooth activation c -> J is then
  continuous and, if inf J > 0, a root exists. For ReLU at finite n the gradient jumps at kink crossings (one row or
  column, O(eta n^-1/2) each): no macroscopic jump, continuity not proved."
- Same fix in 2.5 ("Existence ... PROVED for continuous J": add "and inf J > 0"; no optimizer here is shown to give
  a continuous J with ReLU at finite n).

**M3. 2.4: "Adam past step one is Lipschitz in the current gradient even at eps = 0, through its second-moment
memory" (PROVED).** OVERCLAIMED. The bound |du_t/dg_t| <= (a_t + U_t sqrt b_t)/sqrt(vhat_t) is right (re-derived),
but it is entrywise with constant ~ sqrt(t)/|g_1,ij|:
- no uniform constant over entries (entries of g_1 come arbitrarily close to 0);
- entries with zero history (v_{t-1,ij} = 0: a ReLU unit dead on every earlier batch gives exact zero rows/columns)
  take an exact sign step when they wake;
- step one is still the exact sign, so c -> theta_T is not continuous at eps = 0 (MAP.md 2.6's "Adam past its first
  step is continuous in c with no eps at all" is false of the T-step map).
- Corrected: "PROVED: at t >= 2 and eps = 0, each entry with v_{t-1,ij} > 0 is Lipschitz in g_t,ij with constant
  <= (a_t + U_t sqrt b_t)/sqrt(vhat_t,ij); not uniform over entries; entries with zero history and step one remain
  sign steps."

**M4. 2.2, B >= 2: "The fraction of flipped update signs equals the angle between consecutive batch gradients over
pi (ratio 1.00-1.15 over 185 cells)."** WRONG twice against MAP.md 2.3 / 3.4.
- The angle is between the gradients of the same step at two neighbouring branch factors, angle(g(c), g(c')), not
  between consecutive batch gradients.
- "1.00-1.15" is the range of averages; the cells range 0.84-1.34 ("1.00-1.15 on average (range 0.84-1.34)").
- Corrected: "the fraction of update signs that differ between neighbouring c equals angle(g(c), g(c'))/pi
  (HEURISTIC; NUMERICAL: ratio 1.00-1.15 on average, 0.84-1.34 over 185 cells, n = 256)".

**M5. 2.3 and section 0 T2 and section 5 item 1: persistence across widths is reported selectively.** MAP.md's
persistence table has two sequences with a large drop at n = 256: sequence 3 (0.326, 0.349, 0.202: persists) and
sequence 2 (0.202 at n = 256, **0 at n = 1024**, not run at 2048). The text reports only "one sequence keeps a
20-35 % ... drop ...; another has none at any width". Section 5 then generalises: "the steep stretch is a property of
the trained map and persists across widths for a fixed batch sequence".
- Corrected (2.3): "Of the two sequences with a >= 20 % drop at n = 256, one keeps it at n = 1024 and 2048 (ln M drop
  0.33, 0.35, 0.20), the other has none at n = 1024." Section 5: "... a property of the finite-n trained map; in one
  of two sequences it persists to n = 2048". T2: "persists ... in one of the two sequences that show it at n = 256".
- MAP.md verdict 3 ("The feature belongs to the batch sequence") needs the same correction.

**M6. Section 0 T2: "what is shown is that rho* depends on the batch sequence and that this does not shrink with
width"; 2.5: "not shrinking".** OVERCLAIMED. Evidence: sd .017 (8 seeds, n = 256) and .029 (5 seeds, n = 1024): two
widths, sd known to ~30 %. A seed fixes init, batch sequence and the 512-example probe; MAP.md 3 says probe noise
alone "moves a root (e.g. 0.031 vs 0.040)". The answer applies "no width trend is shown" to the features and the
opposite standard here.
- Corrected: "the seed-to-seed spread of rho* (init, batch sequence and probe sample, not separated) is .017 at
  n = 256 (8) and .029 at n = 1024 (5): no decrease seen; two widths."

**M7. 3.1 and section 0 T3: "fixed uniform non-causal mixing with NO Q/K step ... for that network ... PROVED
(network, mod MT)".** OVERCLAIMED scope. ATTN3 A.1/A.2 prove it only for (i) an attention-only (W_V, W_O) stack, no
MLP sub-block ("for an MLP sub-block on S >= 2 positions it fails"; the mixed stack at S = 1 "has no label"), and
(ii) no Q/K parameters at all. "Q/K present and not stepped" is "HEURISTIC + NUMERICAL only" (A.1).
- Corrected: "Theorem Q: for the attention-only stack with no Q/K parameters (fixed uniform mixing), exact sign,
  scalar read, rhobar_0 > 0, mean chi != 0: PROVED (network, mod MT), unrefereed. Q/K present but unstepped, and any
  stack with an MLP sub-block at S >= 2: not covered."
- The label itself is acceptable (see VERIFIED 3a); "unrefereed" should become "partly refereed" only if the author
  wants to cite this report: the lines for m_l, noise_l, T01 and the use of Lemma C were not re-derived.

**M8. 3.3 and section 0 T3: "rho_1 is NOT deterministic in the width limit for non-exchangeable kernels:
NUMERICAL".** OVERCLAIMED; stronger than its appendix (C.3: "A flat sd over a factor 2-4 in n does not exclude a
slow decay").
- Three widths (two-fold top step at L = 16, where n^-1/2 decay predicts a ratio 0.71 against observed 0.85-1.2 with
  ~35 % error per ratio: not discriminating). Only the two L = 4 cells discriminate.
- The "16 mode-cell pairs" share seeds and networks across modes (paired design): about 4 independent cells.
- `c1_am.out`, L = 4, S = 4: the mean paired difference is not converged either: shipped eta 2: +.00019, -.00008,
  **-.00320** (sd .0026, 8 seeds, ~3.5 se) at n = 256, 1024, 4096; sign eta 2: -.0044, -.0048, -.0116. The top width
  is still moving, so a limit law is not what is being measured.
- One kernel family, one chi family, V/O/MLP at exact sign, base ratio e0 = 1 chosen (not the repo default).
- Corrected: "NUMERICAL: the paired seed sd is not seen to fall from n = 1024 to 4096 (L = 4) / 2048 (L = 16), while
  it falls ~3x per 4x with a hidden-scale eps and with an exchangeable kernel; a slow decay is not excluded, and the
  mean shift is still moving at the top width. Consistent with a non-deterministic limit (HEURISTIC mechanism)."
  Same wording in T3 and in 3.4 ("no deterministic rho_1" -> "no proved deterministic rho_1").

**M9. 3.2, the numerical example "chi = (1, -.3): rho_1 = .0024 at c0 = 1024, below N/(I + N) = .0037".** The
example is a knife edge and the appendix numbers behind it are sampling artefacts.
- For S = 2 with kernel correlation r and chi = (1, -b), f_2(1) = 0 **exactly** at b = r: on zeta_2 > 0,
  sign(X) = sign(zeta_1 - r zeta_2), which is independent of zeta_2. Quadrature (`chk1.py`): f_2(1) = -0.00000;
  f_2 > 0 on [0, 1). ATTN3's "f_2(1) = -.0016, se .0005" is a 3-se fluctuation, and its "omega_2(1) = .937,
  c0 int be_2 = -.372" comes from `ode.py`'s 20 000-sample amplitude (noise ~ .004 > |f_2(1)|).
- Exact system (`chk3.py`): position 2 does not move (omega_2 = 1.000). rho_1 = .00351, .00231, .00198, .00190 at
  c0 = 256, 1024, 4096, 16384: the quoted rho_1 values are right, by accident of the artefact not mattering.
- At b = .25 position 2 escapes and rho_1 -> .0044 = N/(I + N); at b = .35 it is trapped at omega* = .81. So (1, -.3)
  is the boundary case; y_2 = 0 is semi-stable.
- The clean example is the other one, extended: chi = (1, -.6), f_2 changes sign at omega* = .305; own integration:
  rho_1 = .01305, .00468, .00178, .00084, .00059, .00052 at c0 = 16 .. 16384; N/(I + N) = .00101, limit .00050. The
  appendix stops at c0 = 256 (.0018), which is still above N/(I + N).
- Corrected: "chi = (1, -.6), kernel .3: position 2 trapped at omega* = .30; rho_1 = .00084 at c0 = 1024, below
  N/(I + N) = .00101, towards .00050". Drop (1, -.3) or state it as the boundary case b = r. Fix ATTN3 B.2(e).
- Also: "FALSE in general" -> "FALSE at eta1 = 0; at eta1 > 0 it holds on both examples and is unproved" (T3's "one
  more round-2 formula of ours is false" likewise).

**M10. 2.1(d): "c_hat -> c(L) is [a function] iff M_L is continuous and strictly increasing" (PROVED).** The "only
if" is false for regulated M. Counterexample: M increasing 0 -> 1 on (0, 1), 2 -> 3 on [1, 2), 1 -> 2 on [2, 3),
3 -> infinity after: one root for every c_hat (1 - U + D = 1 in the gap), M discontinuous. Non-generic, but the
label is PROVED.
- Corrected: "if M_L is continuous and strictly increasing; conversely, for continuous M, only if". (For (b) the
  "iff" is true, see VERIFIED 1b.)

**M11. 2.2, B = 1: "PROVED (finite n): ... its sign change flips every entry at once and J jumps."** What is proved
is that each hidden matrix jumps by a rank-one matrix of operator norm Theta(eta) (MAP 2.4). That J differs on the
two sides is "unless ... by coincidence" (MAP 2.4): NUMERICAL. Likewise "a macroscopic jump needs a positive
fraction of the n^2 entries" is "PROVED for the weights" (MAP 2.2); for J it uses a Lipschitz lemma "not written
out here".
- Corrected: "PROVED (finite n): the weights jump by a rank-one Theta(eta) matrix where chi_t changes sign and
  nothing else does. That J jumps there: NUMERICAL (ratio 2.6 at every width, training example)."
- "the trained weights are piecewise constant in c": state as "locally constant off the exceptional set Z"; MAP 2.1:
  "That Z is locally finite is generic, not proved".

## SHOULD-FIX

1. **2.1, standing hypotheses.** (a)-(d) use M(infinity) = infinity and J_min := inf_c J > 0. MAP.md 1 writes this as
   a "standing fact"; it is an assumption (2.5 itself says no floor on J is proved past one step). State "regulated
   J, inf J > 0". (a) also needs "c_hat^2 not a one-sided limit or value at a jump".
2. **2.1(c).** "Every root with M locally increasing" -> "every root with j > -2". "In an upward gap no orbit
   converges" needs "M increasing on both sides, c_hat^2 != M(c+)".
3. **2.2, B = 1 numbers.** "J drops 3.4 -> 1.3" is J on the training example (probe = train). On the held-out probe
   the ln ratio is 0.26-0.29 (factor 1.3). Say which. "11 of 65" omits the n = 4096 seed (table: 12 of 70); say
   "n = 256, 1024". "5e-6" is MAP's verdict; its table says <= 1e-6.
4. **2.3.** "0.24 in ln J over 1.2 % of c (slope ~30)": 0.24/0.012 = 20. MAP: slope ~30 holds below 0.6 % of c
   (S(0.001) = 0.164). "20-35 %" are drops of ln M (0.20-0.35); in M the 2048 value is 18 %. "round 2's '0 of 7 at
   n >= 1024' was wrong": the count was right (owner: "Correct as counted"); the inference was wrong. "unique in all
   26": add "in the scanned window rho_in in [0, 0.2], at grid resolution".
5. **2.4, numerical bullets.** "at matched step size": MAP: "This matches the first step only; at e0 = 10 the rule is
   SGD-like with a large lr, a different unstable regime" (eta = 0.75, 4.2; roots at rho 0.07-0.17). Say so; then
   "refutes an eps-ratio threshold independent of eta" is fair. Adam: only e0 = 0.01 is a test. At e0 = 1 the run
   has barely trained (rho* .007-.013) and at e0 = 10 there is no root in the window, so "unique stable root" is
   wrong there. beta1 and beta2 are not separated; the PROVED bullet credits the second moment, MAP 3.5 credits
   momentum.
6. **2.5.** "Uniqueness fails ..." and "it can fail in narrow windows": label NUMERICAL, memoryless sign step. "The
   exponent is unaffected" needs J(c_a)/J(c_b) = O(1) in L, i.e. J = Theta(L) on both roots (rho >= c1), not just a
   positive floor: the proved spread bound L/J_min allows a factor sqrt(L) in c. Carry MAP 4's sentence that the
   shipped Adam is not shown to be exposed.
7. **Target 2 coverage.** Fair overall, but say it once: the PROVED criterion is a restatement in terms of the
   unknown J (per realisation); the region in (eta, T, B, L, n, optimizer) is NUMERICAL: n = 256, L = 16, B = 128,
   4 sequences per cell.
8. **3.1.** "The two-sided bound k_-/(1 + b x) <= rho_1 <= k_+/x stands": these are the y -> 0 forms (A.4); the
   list of hypotheses lacks e_V + e_O > 0 and L >= 2.
9. **3.2.** Give the kernels with the reproduced numbers (exchangeable .3 for (1, -.2992, -.2992); iid for
   (2, -1, -1)).
10. **Section 0 T1.** "the engine ships the opposite": it ships eps proportional to the gradient entry (E
    depth-free), by design ("eps tracks the quantity it is added to"). Add "B = 1, T = 1" to the cure sentence
    (REFEREE_EPS M2).
11. **Appendix.** Ship `map/out/` or drop MAP.md's references to it; the brief names `map/theory.md`, which does
    not exist. MAP.md 1.2(iv)-(v) proves the 2-Lipschitz "iff" only for continuous J or a single jump; the general
    case needs the first-jump argument (VERIFIED 1b).

## Bloat and clarity

- Cut: 2.2 "My round-3 guess (fitted amplitude crossing 1) is not what happens" (keep "max fitted amplitude 0.79"
  only if the brief's idea E2 is named); 1.5's tp6 analogy; 3.4's last sentence (repeats 3.2, 3.3); section 0 T4
  (repeats 4.5).
- Misreadable: T1's "at B = 1 and for every fixed batch" (M1); "NO Q/K step" (M7); "consecutive batch gradients"
  (M4); "refutes the criterion I hoped for" (which criterion: name it); "Damping (eps) does not remove it at matched
  step size" (first step only).

## VERIFIED (and how)

**1. Section 2.1 (hand derivation).**
- (a) Root count: 1{M > v} goes 0 -> 1; it changes at crossings and jumps across v; with M increasing between jumps
  roots = 1 - U + D. Correct given M(0+) = 0 (J <= L) and M(infinity) = infinity.
- (b) Two roots a < b of one c_hat iff a^2 J(a) = b^2 J(b) iff chord slope -2. A 2-cycle {a, b}:
  b^2 L J(a) = c_hat^2 = a^2 L J(b) iff slope +2, with c_hat^4 = M(a) M(b); conversely slope +2 defines the c_hat.
  Both are "for some c_hat". Correct.
- "Single-valued and 2-cycle-free for every c_hat iff ln J strictly 2-Lipschitz": TRUE, for regulated J with a
  first jump and inf J > 0. With m = ln M and g = ln J - 2 ln c: no double root iff m injective, no 2-cycle iff g
  injective. Before the first jump m is continuous from -infinity, g from +infinity; a downward first jump lands m
  in its covered range, an upward one lands g in its covered range. So injectivity of both forces continuity, then
  m strictly increasing and g strictly decreasing, which is strict 2-Lipschitz. The converse is immediate. "For every
  c_hat" is needed (one c_hat needs less). Direction of both implications as stated.
- (c) Log-variable multiplier -j/2; damped 1 - theta(1 + j/2); attracting iff j > -2 and theta < 4/(2 + j); for
  j < -2 the multiplier is 1 + theta |1 + j/2| > 1 for every theta > 0. Correct.
- (d) (c_b/c_a)^2 = J(c_a)/J(c_b) <= L/J_min from M(c_a) = M(c_b) and Cauchy-Schwarz J <= L. Correct.

**2. Section 2 numbers against MAP.md** (20 checked). Match: seeds 8/6/3; 3.4 -> 1.3; sd .027, .012, .0074; rho
0.159 / 0.020; 3-6 jumps; 74-77 %; 0.79; 3/8, 1/5, 2/3 with grids; T = 20 3/8; j from -9 to +8; 26; F' = -4.4; the
five (eta, T) cells; 5 of 5; |j| <= 0.4; .043 +- .017, .053 +- .029. Do not match or misdescribe: M4, M5, should-fix
3, 4. 2.5's "no width trend is shown in either direction" and "neither supported nor refuted" are fair.
- Frozen-pattern lemma: dead ReLU units are handled (entries "identically zero" on the interval keep sgn = 0);
  zero pre-activations are in Z.

**3. Section 3.**
- (a) Theorem Q. Rank one at every n: every position reads xbar_l, so n dL/dW_O = c S dbar zeta^T and
  n dL/dW_V = c S ubar xbar^T. Checked, including the backward line (N1). Sign arguments: xbar_l, zeta_l,
  dbar_{l+1}, ubar_l, all time-0, centred Gaussian in the ideal program; variance > 0 iff rhobar_0 > 0 (forward) and
  iff mean chi != 0 (backward). No further sign argument. Data-dependent scalars s_{l,i}, a_i, <v, beta>,
  ||H_{l,i}||, theta^n, kappa^n are all frozen in the ideal program; "equal per-position norms" is a limit
  statement (finite-n norms differ at n^-1/2 and are coupled by R1), and the theorem also states the unequal case.
  D_l, b_l, nb_l, E[D_k D_l] and r_kl re-derived from (b). Label "PROVED (network, mod MT), unrefereed" is fair with
  M7's scope. Quoted .2358 +- .0007 against .23588 matches `a2.out`.
- (b) sbar, own Monte Carlo (8e6, se .00035): (1, -.2992, -.2992), exchangeable .3: +.0003; (2, -1, -1), iid: -.1560;
  (2, -1, -1), exchangeable .3: -.1246; (1, -.6): +.1043; (1, -.3): +.2015. The restatements (MLP-only "only if";
  attention units need sbar = 0 and mean chi = 0; "nothing proved" on the referee's example; "sign-balanced" and
  "always" withdrawn) match the owner's section 5. Trap argument at eta1 = 0: correct (scalar autonomous equation,
  Lipschitz in y, cannot cross a zero); confirmed numerically on (1, -.6) (M9).
- (c) Vector reads: (12)(34) maps d to -d on the referee's span and preserves the kernel, so g = 0; g >= 1/2 on
  positive d. Withdrawal and restatement correct; numbers .44, .037, .23 match `b1.out`.
- (e) C1' and its counterexample: cs = (.4, .4, -.2), rhobar_0 = .2, threshold eta_O sigma_V >= 1.118 eta2 sigma1,
  E[1{zeta > 0} relu(z^1)] = sigma1 (1 + omega)/(2 sqrt(2 pi)): all recomputed. Correct relative to ATTN2's system.
- Numbers against ATTN3 and the .out files (16 checked): .9999 / .986-1.000; .0774 against .080-.088; .1713 against
  .172-.177; 3x per 4x; .05-.15 %; 2.4 % (.0062/.25); 8e3 against 2.2; c0 rho_1 -> .5; .134; -.156; .0037; golden
  lines 513-516 (read: W_q0, W_k0 eps n^(-3/2); W_v0, W_o0 n^-1). All match.

**4. Sections 0, 5, 6.**
- Section 5 against the owner's "Rejected claims", item by item: all sixteen are withdrawn or corrected (items on
  sbar, vector reads, "always", "smoothed step", "none resolved" through section 3; the patch sentence through the
  patch's withdrawal). Reintroductions: M5 (section 5 item 1), M6 (a width claim), M8 (a limit claim).
- Section 1 against EXCHANGE_EPS.md / REFEREE_EPS.md: M1-M3 of that report are applied (l'(0, y) != 0 in 1.3;
  hypotheses in 1.5; the eps = 0 caveat in 1.6); constants, 745, 18 %, .0392, the three network numbers match. The
  only statement stronger than the appendix is section 0's T1 (M1 here).
- Section 6 matches the body.
