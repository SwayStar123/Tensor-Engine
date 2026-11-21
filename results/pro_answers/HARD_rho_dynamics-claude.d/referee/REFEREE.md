# Referee report: HARD_rho_dynamics-claude.txt

Scope: main answer + appendices (LIMIT.md, ATTN.md, RESULTS.md read in full; LOOP.md sections 0, 1, 3.1b only;
RhoDynamics.lean statements read and recompiled). Nothing in the repo or the answer was edited. My scripts:
`sim.py`, `t2.py`, `t2b.py` in this directory.

Summary. Theorem A is correct as a statement about the T = 1 recursion, and the recursion is correct (re-derived and
independently simulated). The engine-law reading is confirmed. The main defects: (1) the noise/drift orthogonality is
claimed "at every horizon" and is false for T >= 2; (2) "g = 0" / "depth-free past L*" is promoted from a T = 1
heuristic limit to a derived default; (3) Depth-muP is misidentified with the engine's rho = 0 end; (4) the Lean
positivity lemmas are pairwise while Theorem A and P+ need the pooled form.

## MUST-FIX

### M1. Noise is NOT orthogonal to other blocks' drifts for T >= 2
Where: V4 ("exact with no cross-term premise"), 3.5 ("PROVED* at fixed (L, T, B): ... noise orthogonal across blocks
and to all other blocks' drifts"), 4.5 first bullet, D1, F1's replacement, `FRESH_LAST_MAP` ("orthogonal ... to
every other unit's drift at every horizon (exactly in the limit ...)"), `RUN_DEPTH_COHERENCE` ("rho_T = r_T f_T");
LIMIT.md 2.4 "Replacement (PROVED*, any T)", 6.1.

Why it is wrong. The drift of block l' at T >= 2 is a function of delta^s_{l'+1}, s >= 1. With a normed read,
exactly at finite n,
    delta^s_{L+1} = (r - <r, v^s_{L+1}> v^s_{L+1}) / S,   <r, v^s> = n f_s = Theta(1) once the output has moved,
and v^s_{L+1} contains c W2_l(0) phi(z_l^s) = c (ghat^s_l + ...) for every block l. (LIMIT.md 6.1 itself lists a
second route, "Zdot along v_l^{s'}", in the backward stream, and then asserts independence.) ghat^T_l is jointly
Gaussian with ghat^s_l (same matrix, covariance sigma2^2 <phi(z^T), phi(z^s)> != 0), so
E[ghat^T_l sign(delta^s_{l'+1})] != 0 for l != l'. At T = 1 only delta^0 enters and the claim holds.

Check (`t2b.py`, L = 6, c = 6^-1/2, eta = (.5, .7), squared loss y = 1, sign descent, 3 seeds each):
mean over l != l' of <g^0_l, sign(delta^t_{l'+1})> / |g^0_l|, with g^0_l = W2_l(0) phi(z^0_l) (a pure hat):
t = 0: 0.002, 0.012, 0.007 (n = 1500);  t = 1: -0.113, -0.105, -0.119 (n = 1500), -0.111, -0.117, -0.120 (n = 3000).
Width-independent, every pair (matrix of means -0.085 .. -0.137); predicted size -(n f_1) c sigma-terms / S^2 ~ -0.12.
`t2.py`: projecting W2_l(0) phi(z^T_l) off span{delta^s_{l+1}} leaves residuals whose off-diagonal sum is -2.5..-3.1
at T = 2, 3 (three seeds; -0.15..+0.37 at T = 1), which the claimed structure forbids.

Size: a noise-drift pair is O(c n f / eta) of a drift-drift pair. It vanishes at c = Theta(1/L) and is O(1) at
c ~ lr ~ L^-1/2. That is the pattern of the answer's own open item (5) and RESULTS.md C2: cross term absent at
T = 1, -0.76 at T = 2, width-independent, gone at alpha = 1, sign set by the loss derivative.

Corrected statement. "At T = 1 (any B, any probe) the fresh-Gaussian parts are orthogonal to each other and to
every other unit's drift in the width-first limit (PROVED*). For T >= 2 noise-noise orthogonality stays; noise-drift
does not: the backward vectors of steps s >= 1 contain the forward stream, hence every block's noise. The pooled
off-diagonal noise-drift sum is then a premise (hNA of `split_pooled`), of relative order c n f_T / eta: negligible
where c = Theta(1/L), leading order at c ~ lr ~ L^-1/2. Candidate mechanism for the negative cross term of 5.3
(HEURISTIC, not derived)." D1, V4, 3.5, F1 and the three Stated texts must carry this. Zero-init last maps are
unaffected (no noise).

### M2. "g = 0" and "depth-free past L*" are not derived; P+ does not give them
Where: V5 last sentence, D2 ("the sum's exponent is 1 (g = 0)"), `RUN_DEPTH_COHERENCE` ("rho_T is depth-free past
L* ... under `positive drift kernel`"), the paragraph after the Stated texts ("g = 0 with the crossover is the
derived form"), F3, "Minimal X ... Nothing else is missing in class C".

Why. (a) P+ is a lower bound. With a share floor it gives J = Theta(L), i.e. exponent 1. It does not give a
depth-constant rho, so it does not give the factor ratio. (b) Depth-constancy is only the HEURISTIC L -> infinity
ODE limit at T = 1, MLP, fixed c L, approached like L^-1/2 from below, with a law-E transient that D3 itself calls
unbounded ("no bound on the transient is proved"). (c) The answer's own data resolve a nonzero drift at fixed c L:
RESULTS.md C4, alpha = 1: rho slope +0.10 +- 0.01 (T = 5), +0.04 +- 0.02 (T = 20); loop kappa slopes 0.08 +- 0.03,
0.12 +- 0.03; T = 20, eta = 0.3: theta slope -0.17 +- 0.04; zero-init quadratic teacher 0.23 -> 0.67. (d) depth_law.py
says "g = 0 an assertion, not a default"; making it the derived default fills in what the theory leaves open
(CLAUDE.md, Theory-only engine).

Corrected statements.
- D2: "Under R2, R3, a scale-invariant step, P+ and a depth-uniform lower bound on the drift share, J = Theta(L):
  the sum's exponent is 1. The profile rho_T(L) between two depths is not derived at any T; at T = 1 its
  L -> infinity limit exists (HEURISTIC). g stays asserted."
- Minimal X, factor: "(rho_T at BOTH depths, or rho_0 and an asserted profile) and m". Delete "Nothing else is
  missing in class C".
- Delete the recommendation to make g = 0 the default.
- Say plainly that P+ plus the share floor is `TRAINED_DEPTH_COHERENCE` ("rho_T bounded below uniformly in L")
  restated through D1; the new content is the T = 1 proof, not a new premise.

### M3. Depth-muP is not the engine's rho = 0 end
Where: V2 ("Depth-muP and CompleteP are the two sides of one crossover, not two answers"), F4 ("alpha = 1/2
(Depth-muP) ...").

Why. docs/papers/tp6.md:85, 97: Depth-muP under Adam is branch a/sqrt(L) WITH lr eta/sqrt(L). Theorem A (e) is
about c ~ L^-1/2 with a depth-free relative step, which is the engine's independent end, not Depth-muP; that with
Theta(1) sign steps one needs lr ~ L^-1/2 at c ~ L^-1/2 is TP VI's own Section 3 computation (tp6.md:123, 193). The
repo already records "Depth-muP's alpha = 1/2 is not the beta = 1 end" (findings_log 2026-11-19, digest 2.1). The
answer's 5.3 says the lr ~ L^(alpha-1) family "cannot select alpha", which contradicts V2's sentence.

Corrected statement. "The engine's two ends at a depth-free relative step (c ~ L^-1/2 at rho = 0, c ~ L^-1 at
rho = 1) are two sides of one crossover in class C at T = 1. Depth-muP and the CompleteP alpha < 1 columns impose
lr ~ L^(alpha-1) (tp6.md:85; references.py `_completep`); Theorem A does not apply to them (5.3)." F4: drop
"(Depth-muP)".

### M4. Scope and label of Theorem A in the verdict and in the Stated text
Where: V2 first sentence ("the loop closes, and it selects alpha = 1"), V2 "PROVED for the limit object", 4.1
header, 5.1 ("the fixed point exists ... alpha = 1 is the unique exponent"), `POSITIVE_DRIFT_KERNEL` ("Proved after
one sign step on one example for ReLU two-matrix units with a trained last map").

Why. The proof is an elementary proof about the recursion LIMIT.md 2.1 (i)-(iv). That recursion describes exact
sign/ReLU networks only as PROVED* (limit of the smoothed limit; exchange with n -> infinity open). ATTN.md 0 says
this ("they inherit its status as statements about networks"); the main text and the Stated text do not. The
hypotheses frozen embedding, independent frozen scalar readout, probe = train, B = 1, eps = 0, one horizon nobody
tunes at (D4's own words) are missing from the headline and the Stated text. Existence of the law-E fixed point
uses continuity of rho_1(L; c) in c, asserted in ATTN.md 1.2 (d), not written.

Corrected statements. 4.1 header: "PROVED for the recursion 3.2; PROVED* as a statement about networks". V2 first
sentence: "In class C at T = 1, B = 1, probe = train, frozen embedding, the T = 1 loop has alpha = 1 as its only
self-consistent exponent; at the tuning horizon this is a conjecture." Stated text: "Proved for the width-first
limit recursion after one sign step (eps = 0) on one example read on that example, frozen embedding, independent
scalar readout, ReLU two-matrix units with a trained last map; for networks up to the open sign/ReLU limit exchange."
5.1: "exists, given continuity of the recursion in c (not written out)".

### M5. Lean (2.4) is pairwise; Theorem A and P+ need the pooled form
Where: 2.4, 4.1 ("The algebraic step (b)+(bounds) => (d),(e) is Lean's `ratio_floor`, `multiplier_bound`"),
section 8 table; RhoDynamics.lean 218-297.

Why. `offdiag_floor`, `Q_floor`, `ratio_floor`, `multiplier_bound` assume
`hpos : ∀ i j, i ≠ j → k0 * t ^ 2 ≤ ⟪A i, A j⟫`. Theorem A's pairwise bound is (2/pi) arcsin r_ll' with
r_ll' >= sqrt(l/l'), whose minimum over pairs is ~L^-1/2: not depth-uniform. The depth-uniform constant 2 sqrt2/(3 pi)
is for the pair AVERAGE (4.1 (c)). So the Lean lemmas as stated give k0 ~ L^-1/2 and do not deliver (d), (e). Section
9 itself concludes "P+ must be stated on the average". The same lemmas also assume pairwise hNN, hNA.

Fix. Restate with `hpos : k0 * t ^ 2 * L * (L - 1) ≤ off A A` and pooled `off N N = 0`, `off N A = 0` (as
`split_pooled` already does), or drop the sentence claiming Lean covers the step. 2.4's text likewise.

### M6. `FRESH_LAST_MAP`: the finite-width clause is unsupported
Text: "(exactly in the limit; a mean-zero 1 / (L n^1/2) fluctuation of rho at width n)" "at every horizon".
Why. The mean-zero 1/(L sqrt n) statement is proved at init only (LIMIT.md 8: "PROVED (exact, any n, init)"); for
T >= 1 LIMIT.md 8 labels it HEURISTIC and the joint limit OPEN. After M1 it is also false as "exactly in the limit"
for T >= 2.
Corrected: "At init the finite-width error of Q - D is mean-zero and rho fluctuates at order 1/(L n^1/2); after
training no finite-width rate is known."

### M7. Validation spec: two pass criteria cannot be met as written
- V-2 (iii) "at fixed c L the local drift of rho is within the null": the answer's own E2 run has slope
  +0.10 +- 0.01 at T = 5 (RESULTS.md C4, alpha = 1). The T = 1 theory itself predicts a rise from below (4.3).
  Replace by a prediction of the recursion at T = 1 (the fixed-c0 table of ATTN.md 2.6), and make no pass claim
  at T > 1.
- V-1 "inside the calibrated null band": the random-sign null sits at rho ~ 0 with sd 8e-4..2e-3; the statistic
  sits at rho ~ 0.14 with seed sd ~0.004 at n = 2500 (my three seeds: 0.1394, 0.1435, 0.1474). The band must be the
  seed sd at the operating point, from >= 10 seeds; the random-sign null answers a different question (is rho > 0).
- Shipped path: `EngineOptimizer` runs Adam with the engine's eps (L^-1 n^-1 scale), not an exact sign step. The
  oracle limit_t1.py is eps = 0. Either state the eps = 0 override, or compute the smoothed-psi recursion (4.1 says
  only "the constant changes"). As written the detector does not validate the shipped step.

### M8. Numbers that do not match the appendices
- D3 "(-0.05..+0.3)": ATTN.md 2.6 law-E table has g_loc from -0.308 to +0.302 (ATTN text: "-0.1 to +0.3").
- 4.6 "0.65-0.9 (sign, linear teacher, depth-free)": RESULTS C7 sign/lin rows are 0.63-0.77; 0.88-0.92 is the
  quadratic teacher at T = 1.
- 5.2 "drift share, relative travel and drift coherence depth-free within noise": RESULTS lists the exception
  (T = 20, eta = 0.3: theta -0.17 +- 0.04, f -0.25 +- 0.05) and kappa slopes 0.08 +- 0.03, 0.12 +- 0.03, 0.10 +- 0.06.
  These are also init-map-split quantities (f = tr G_aa / D, kappa of a_l), not noise/drift quantities; the main
  text relabels them "drift share" / "drift coherence" (also 3.4 "drift coherence (0.51 -> 0.55)").
- 5.3 "share slope -0.97" next to T = 5 numbers: T = 5 is -0.98; -0.97 is T = 1.
- 4.5 "0.14-0.18": ATTN.md 4.3 gives .14, .17, .17, .17.
- 3.4 quotes the null sd (2e-3, 8e-4) in a sentence about L = 64; RESULTS measured it at L = 16.

## SHOULD-FIX

S1. Limit of the limit object (LIMIT.md 0). "smooth phi, then eps -> 0" is order-dependent: for a smoothing with
    phi > 0 on z < 0 (softplus), eps -> 0 first gives sign(phi(z)) = 1 everywhere, so kappa = E phi(z^1) and
    sign(b) = sign(uhat) everywhere, a different recursion. State: phi -> ReLU first, or a smoothing that vanishes
    identically on z <= 0. (Exact ReLU at finite n has exact zeros, and my simulation agrees with the stated
    recursion, so the recursion is the right one.)
S2. 4.1 last sentence (Adam eps > 0: "psi_l becomes a smooth odd nondecreasing function, (b) keeps its sign"): no
    derivation in any appendix; the W1 update is then not rank one. Label HEURISTIC.
S3. 4.3 comparison with the repo's measured drift (.072 -> .043, g = 0.22; "-0.73 against -0.69 +- 0.18"). One row
    of eight was chosen to match, then disclaimed ("NOT a fit", "no claim"). Cut: it reads as empirical support and
    the repo forbids experiments as input.
S4. Rule reads. R2 must also read the optimizer's scale invariance from the calculus (SGD satisfies "relative change
    of depth exponent 0" as written; nothing here is derived for it). R4 is not readable from `DataLaw`, which
    declares targets independent of inputs by assumption and knows nothing about "balanced loss derivative": make
    it a Stated premise. R3 must also require independence from the embedding and readout matrices (pr372: an
    embedding equal to a block's last matrix breaks HORTH).
S5. Architecture cases by name. Refusals and Stated texts name "ReLU two-matrix units" and "attention-only units".
    The actual property is per primitive: does the own-write amplitude have a floor that does not depend on the
    before/after overlap (true for an activation with positive mean, false for a linear or odd one). State it as a
    primitive-level property; an odd activation is currently neither covered nor refused.
S6. `DEPTH_FREE_MAKEUP`: "d is depth-free where the relative step is and c L is (derived at T = 1)". Proved is
    d^2 in [sigma1^2 sigma2^2/(4 pi), C_d] (bounded, T = 1 recursion); depth-free is the heuristic ODE limit. The
    current `RUN_DEPTH_COHERENCE` carries "each unit's write norm ... depth-free" as a premise; the replacement
    drops it. Keep it as a premise.
S7. D3 is exact only where rho_0 does not matter (L0, L1 >> L*: ratio -> L1/L0). Say so in one line; the rule then
    adds nothing to the coherent end plus the existing scenario pair.
S8. D4 (compute rho_1 from the user's constants) is a test oracle, not a coefficient rule; it belongs in
    validation, not in the engine rule (P0.10: the engine's job ends at coefficients).
S9. 3.3 "Recorded disagreement" with infinite_depth_dynamics: backed by docs/papers (line 11, 60, 117, 143), and my
    reading of the note agrees that only the adjacent block is counted. Keep, but it is stated twice (3.3 and
    LIMIT.md 8); once is enough.
S10. Section 8 says the file compiles in the stated way; here it took 2 min wall, not ~15 s. Harmless.
S11. Junk-value edges in Lean, fine but say so: `rho_eq_drift_mul_share` holds at D A = 0 only because
    rho A = -1/(L-1) is multiplied by 0; `sqrt_profile_linear` for b < 0 is sqrt b = 0; `sqrt_profile_flat` is
    stated with a literal `0 * (x - 1)`.
S12. Bloat. Cut: 2.6 and the `loop_*` Lean lemmas ("a law the engine does not ship: record only"); F8; 5.3 third
    bullet's "(PROVED: gone when ...)" history; the Stated texts are 8-12 lines each against the repo's short-docs
    rule (RUN_DEPTH_COHERENCE repeats the algebra of 2.2 and the T = 1 result). ATTN.md says "1-D ODE" in the
    verdict and "2-dimensional ODE" in 2.1.
S13. 4.5 mixed-stack bullet: "pair kernel between any two units has r = 1" holds at alpha = 1 only; say it in that
    bullet. Theorem B is under convention (ii) (Q/K frozen in the limit); the header should say so, since the next
    bullet shows exact sign breaks it.

## VERIFIED (how)

1. LIMIT.md 2.1 recursion (i)-(iv). Re-derived: the only W1_l^T image is W1_l^T b_l^0, the only W2_l^T image is
   W2_l^T delta^0_{l+1}; the norm's projection term has coefficient <z_l, b_l> = 0 at time 0; uhat_k, Zhat1_k,
   ghat_k are hats independent of betahat_l, so H_l depends on betahat_l only through D_k, k < l; mu_l formula
   follows. Zdot of W1(0) v^1 = mu_l b_l is complete at T = 1.
2. Independent simulation (`sim.py`: explicit backprop, no TP formulas; L = 6, c = 6^-1/2, eta = (.5, .7), n = 2500):
   rho_1 = 0.1394, 0.1435, 0.1474; off-diagonal/c^2 6.99, 7.39, 7.51; trace 10.04, 10.30, 10.20. My own particle
   evaluation of the recursion (2e6 samples): 0.1415, 7.22, 10.20; nu_l, kappa_l match LIMIT.md 9A to 3 digits.
   Draft: 0.1411 / 0.14161, 7.19, 10.19. Agreement.
3. Theorem A, every step: Lemma 1 induction (omega_l > 0 from phi >= 0; mu_l <= 0 from the hypothesis and
   kappa_k >= 0; nu_l <= 0 by the symmetric-uhat pairing; contribution of {zeta <= 0} is zero). Lemma 2: on
   {zeta > 0} sign(b) = sign(uhat), uhat independent of (zeta, Zhat1) and symmetric, so the fair coin is right;
   E[1{x>0} y_+] = (1 + omega)/(2 sqrt(2 pi)) checked at omega = -1, 0, 1 and is the known closed form. Lemma 3:
   |mu| sigma2 sqrt(p) <= sqrt2 sigma1, E (z^1)^2 <= M^2 (cross term vanishes by oddness), kappa <= M/sqrt2,
   |nu| sqrt p <= sigma2 M, C_d, lower bound sigma1^2 sigma2^2/(4 pi). r_ll' >= sqrt(l/l'); sum bound
   L(L-1)/(3 sqrt2); c1 recomputed = sqrt2 e2^2/(12 pi^2 [..][..]), = 4.72e-4 at e = (.4167, .5385). Makeup two-sided
   bound and "bounded iff c = Theta(1/L)", and c L in [chat, chat/sqrt(c1)], all correct.
4. Engine law (check 2). Confirmed directly on origin/cl-train-v42 goldens: `deep / adam / default` and
   `deep / adam / depth_half`: every block weight lr n^-1 (no depth), init, multiplier, wd no depth; eps L^-1 /
   L^-3/4; factors res_attn = res_mlp = L^-1 / L^-3/4. Independent end: tests/test_desiderata.py:1408-1418 asserts
   the multiplier L^-1/2; the lr at beta = 1 is not in a golden, it follows from depth_law's affinity check
   (enforced at run time; tests/test_depth_law.py exercises it on deep_transformer x ADAM). I did not run a
   derivation. The answer states this inference correctly.
5. Paper claims against docs/papers: tp4b.md (2.6.10, 2.3.2, 2.8.4, 3.1.1, 4.2.12, 4.8.3), tp6.md:160 (b^l), tp6.md
   1812-1820 remark, infinite_depth_dynamics.md, completep.md "lazy": all present as cited. Exception: M3.
6. Lean: recompiled from formal/ with `lake env lean`, exit 0, no warnings or errors in the output, every printed
   theorem on [propext, Classical.choice, Quot.sound]; toolchain v4.34.1, Mathlib d13f23b7; 545 lines; no sorry.
   Statements of split_pooled, rho_eq_drift_mul_share('), lift(_ratio), transfer_bounds, the tendsto lemmas and
   ar1_* say what 2.1-2.3, 2.5, 2.6 claim. Exception: M5.
7. Numbers checked against appendices and found matching (25+): 3.3 shares 9/47/77 %; 4.1 4.7e-4 and 0.064; all
   eight 4.2 table values; 1.6 % and 0.4-3.3 %; small-lr coefficients (0.00926, 0.00913 at e = .1); pi/e2^2;
   1/(1+2 pi); 4.3 .053 -> .038; 4.4 .141 -> .048 and t/(1+t); 5.1 0.075 -> 0.02; 5.2 0.36/0.36, 0.29/0.29, J = 23,
   1.4, 2.5, -0.84, x373, 6 of 276, 0.041 <-> 0.069, 0.036; 5.3 0.005/0.068/0.43, -0.38/-0.39/-0.40, 0.44-0.81;
   section 9 all entries; repo numbers .072 -> .043, g = 0.22, -0.73, -0.69 +- 0.18, AttnRes 0.3 -> 0.1 (findings_log
   on v42).
8. P162/P301: the makeup m, batch history and J0/J1 (Model I) caveats are kept; the transfer identity matches.
   The one conflict is M2 (P301: "do not infer g from one endpoint").

Not checked: LOOP.md beyond the sections listed; the attention closed form and mixed-stack quadrature (read, not
re-derived); TABLES_FULL.md; NOTES.md.
