# R1 (adversarial referee) of RESULT.md

Read-only; nothing run. Line numbers are RESULT.md's unless prefixed. Sources re-read: A1, A2, I1, M, X, D, RR (local), and on
origin: assumptions.py, onset.py, validate.py, softmax_moments.py, Check.lean, MlpSgd.lean, T3, T1a, v3, RES, docs/todo.md,
findings_log.md. Arithmetic in S4 is by hand.

## Must-fix

**M1. The dimension wall is overclaimed: the reduction that removes M is in A1 and in the repo, and RESULT drops it.**
- Where: l.48-52 (item 3, "out of reach by about five orders of magnitude, for every optimizer"), l.21-22, l.272-283
  ("It decides nothing about the shapes they run at"), l.368.
- Evidence, A1_design.md:168-171: "Exact class factorisation (works, narrowly). If cross-token Grams are exactly block
  diagonal (distinct tokens at the embedding of an iid-row untied init, token-wise MLP stack, no attention coupling), then
  the gates are independent across tokens and the w-sum is a sum of independent terms: E[F(sum_m a_m)] = 1-D integral by the
  M-fold power of the 1-token characteristic function (Gil-Pelaez), cost independent of M ... and gives a release-shape result
  for token-wise parts." A2_design.md:225 (d) has the low-rank form. A1's own table (:155-163) and RESULT inherit "D ~ kM" and
  never reconcile with item 2.
- The shipped template says the same: `softmax_moments.py` docstring, "a 1-D integral of 1-D Gaussian integrals whose cost
  does not grow with G" (the `(1 - psi(v))^(G-k)` factor is an M-fold power). RESULT cites that file as its quadrature
  template (l.141) yet ignores its dimension-free-in-G mechanism.
- My extension (not in the sources, CONJECTURE, but short): A1's condition "exactly block diagonal" is too strong. For
  non-centred phi (relu) the cross-token Gram of distinct tokens is a constant k-bar > 0, not 0. Equicorrelated Gaussians are
  iid given O(k) common factors, so conditionally on those the M-token sum is an M-fold power of one per-token
  characteristic function; the common factors add O(k) dimensions. After updates the sums S_s = sum_m g_m(s) are shared by
  all tokens; their joint law is a u-dimensional Fourier grid, not M-dimensional. Tokens group into coincidence/label classes
  (Bell(M) patterns, RES:183), so the cost is per class (Zipf: few multiplicities), not per token. The same holds for the
  Adam inner sum u_ij = sum_m g_{m,i} x_{m,j}: conditionally on the i-side and j-side commons the terms are iid.
- Verdict on the count: D_site <= 2Mk is a valid generic-Gram upper bound but too high for class-structured token-wise cells;
  effective dimension is O(k) + per-class convolution powers. It is too low (or at least not shown) where tokens share a
  coordinate: attention over P (already CELL_OPEN), BOS/positional tables, tied rows, a shared router, batch-centred ops, and
  possibly where Z-dot couples forward stream coordinates of earlier layers into later backward ones (A2 l.157-158 is
  "CONJECTURE" and RESULT states depth does not enter, l.279).
- Fix: add the reduction as §2.6 item 4 with its conditions (equicorrelated/class-structured Gram, position-wise block, no
  shared coordinate); restate the §0 verdict: token-wise cells are reachable at the user's own B*P in the limit-quantity
  sense; attention, routing, shared-coordinate cells and the Q >> n identification gap remain. This does not overturn
  PARTIAL; it removes "for every optimizer, five orders" and "decides nothing".

**M2. The §2.4 witness-box proof has a gap when Sigma is itself a node enclosure.**
- Where: l.149-156 and l.337-338 ("a rational Cholesky factor, checked by multiplication"); A2:75-77.
- RESULT: "A box Q in whitened source space ... gives N >= a^2 gamma(Q), where gamma(Q) >= prod_i (Phi(b_i) - Phi(a_i))".
  The product bound holds for xi ~ N(0, I). But the Gaussian sources' covariance is the Gram of earlier-level vectors, which are
  node enclosures (RESULT's own l.124-127). A Cholesky of a rational surrogate Sigma_0 is not the Cholesky of the true Sigma;
  the true zeta = L_true xi, so "zeta in L_0 Q" has no product mass bound. Isotonicity covers F's arguments, not the measure.
- Fix: (a) whiten with an interval Cholesky (interval LDL^T with every pivot enclosure > 0, i.e. the GRAM obligation), evaluate
  F(L xi, theta) over xi in Q with L in the interval factor; or (b) put the box in zeta-space and bound the mass by a density
  lower bound from lambda_min/lambda_max enclosures. Šidák/Anderson give dimension-free bounds only for boxes centred at 0,
  and F often vanishes at 0 (odd integrands), so do not cite them. A rank-deficient Sigma (coincident tokens) needs the
  structural rank certificate, never an interval one.
- Also: gamma(Q) is exponentially small in d. NONZERO(lo, ...) with lo = a^2 gamma(Q) is a valid but meaningless margin;
  l.99 and A2 "Output also a margin lo/hi" should not present it as distance-to-wall.

**M3. The pair-type reduction (§2.6 item 3, l.192-196) mis-specifies the premise it claims to decide.**
- The algebra is right: for exchangeable X_m with equal variance k_d and equal pair moment k-bar,
  E[(sum X)^2] = M k_d + M(M-1) k-bar.
- But SUMMED_BACKWARD's lower half is a ratio. I1 §2(b): "R(S) = E[(sum_s (Zhat_s + Zdot_s))^2] / E[(sum_s Zhat_s)^2] in
  [c, C]"; assumptions.py:702-705 says Z-dot "neither cancelling the summed CLT parts nor adding coherently past a constant".
  RESULT l.85 lists the lower half as the numerator alone. M k_d <= numerator does not give R >= c: if the CLT sum has
  k-bar^Z > 0 then R ~ k_d/(M k-bar^Z) -> 0. The decision needs four scalars (k_d, k-bar, k_d^Z, k-bar^Z); the limit is
  k-bar/k-bar^Z, and when all are >= 0 R(M) is a mediant of k_d/k_d^Z and k-bar/k-bar^Z. So both halves are decided at u = 0 for
  all M, and l.249/l.296 ("upper halves ... stay") underclaims there.
- Sign condition missing: it decides uniformity only if every pair type's kernel is >= 0 or there is one type. With mixed
  signs the pattern sum can vanish at particular counts: RR l.204 (E3 2d) "A_B = sigma^2 S_B^2 E[g^2]/B^2; the walk returns to 0
  i.o." is exactly the antisymmetric-label case, with k-bar = 0 and a vanishing per-delta value. RESULT cites RR's E3 Prop 3
  as "the same two-scalar form" (l.196), but RR's is a bound on a law-averaged quantity ("B^-1 k_d <= E A_B <= B^-1 k_d + k-bar"),
  not a per-pattern identity.
- Is k-bar M-independent? Only for position-wise nets at u = 0, where Z-dot_s = sum_y y E[d g_s/d Zhat_y] has no cross-token
  terms. Attention, batch-centred ops and shared coordinates break it; state this.
- Fix: state the ratio premise, the four scalars, the sign-semiring condition, the no-cross-token condition.

**M4. RESULT contradicts itself on whether release shapes are reached.**
- l.282-283: "decides nothing about the shapes they run at" vs l.295 (§6) "SUMMED_BACKWARD lower half at u = 0 for every M (pair
  types)". The §5 table (l.274) lists 5.2e5 dims at release shape for k = 1, but at u = 0 the quadratic premises cost
  (#pair types) x 2-D, not 2M.
- Fix: give k = 1 its own column ("pair types, any M") and say what the u = 0 route decides at release shape.

**M5. §1 row 1 and §6 l.289 overstate feasibility at M_c = 2.**
- RESULT: "yes at M <= 2, k <= 3 (SGD/Muon); Adam to k = 2". A1's table (:155-160): M_c = 2 SGD/Muon dims 4, 6, 8 with "SGD
  k=1,2 (relu: orthants); Adam k=1 only"; A2:193-196: "SGD/Muon u = 1, M0 = 2 ... infeasible except relu orthant cells";
  "AdamW u = 1, M0 = 2 ... infeasible except via sign/orthant cells".
- Fix: M_c = 1: SGD/Muon k <= 3, Adam k <= 2. M_c = 2: SGD/Muon k <= 2 (relu orthants), Adam k = 1.
- Also "D <= 5-6 (M §1)" (l.50): M_methods.md:114 says "r <= 4 (r = 5 at sigma_f ~ 1, eps 1e-6)"; 5-6 is A1's rounding up.

**M6. §4's Lean claim and premise list.**
- "which is the Lean AboveP form (I1 §1)" (l.229-230): only READOUT_COHERENCE has a Lean statement (`aboveP_of_model`,
  I1 §1b, Soundness/Defs.lean:27). MOMENTUM, SUMMED_BACKWARD, PRODUCT_CHANGE and NONCANCELLING have only Stated text.
  Say so, or name each premise's finite-width form.
- Missing premise (S0): the LimitIR program is built at the engine's derived exponents. The Master Theorem applies only if all
  vectors are Theta(1) there. That stability is the engine's own LP output (and some premises feed it), so a decided premise
  is conditional on the derived scaling. Add it beside S1.
- S3 is re-read by me: T1a.md:15 "Tier 1 (Thm C) ... Polynomial growth is PROVED only conditional on (MB) (Tier 2). This covers
  gates, GLU, polynomial phi" is accurate. Thm C (T1a:169) needs (NA_K) and (G1); Cor C.1 (:188) needs "its denominator's limit
  > 0"; the program must have n-independent constants (fixed M): list those hypotheses and drop "the lead did not re-read it".

**M7. The CHECKABLE slot is mis-described, and the finite-width check dominates a sampled limit check.**
- l.171-181 says a sampled limit check "belongs there: evidence, never a decision". assumptions.py:169: "CHECKABLE: a `validate`
  check exists; only its confirming run on a model discharges it there", and :321 `Rung.CHECKABLE if self.check`. A confirming
  CHECKABLE run discharges the premise on that model. A sampled limit check placed there would discharge, contradicting RESULT.
- `use_sum_noncancellation` (validate.py:6077; assumptions.py:176) already tests the summed-backward premise at the user's actual
  shape, finite n, per-example, against a sign-flip null: it avoids S3 and the Q >> n gap. A sampled limit-quantity check is
  weaker than that. Randomness is useful only as an untrusted proposer of witness boxes and node values (A2's design).
- O17 (docs/todo.md:217-219) is about "fixed-seed Monte Carlo on the coefficient path"; it does not forbid a check. The ground
  for refusing A1's SAMPLED_NONZERO is CLAUDE.md's verified-core and "results resting on an approximation say so" rules.
- Fix: drop the CHECKABLE recommendation for limit samples; point to the finite-width checks as the slot for sampled evidence.

## Should-fix

**S1. O-7 (population limit) is mis-sold (l.326-332, l.65-66, l.8).**
- RESULT: "the site dimension returns to O(k), and release shapes become computable ... highest value". A1:176-182 says: "CONJECTURE;
  stays a research item, not part of the check" and needs the M x M Gram operator norm. A2:226-227 says "release V = 50304 types
  make it infinite-dimensional anyway: not recommended". RR E3 Thm 2 is M1 only and "REFUTED a.s. when centred" (RR:204).
- Sensible only as the identification object for M >> n (the order of limits the release runs in). It is not a dimension
  reduction: the M -> infinity "Gaussian plus drift" is conditional on common-mode factors, and the drift is a functional of
  them. The kernel is finite-rank only for few token types. M1's exact finite-M power is the lever that works without it.
- Fix: demote O-7 to "identification order of limits (Q >> n)"; promote M1's reduction.

**S2. §6 "theorem chases that become unnecessary" (l.307-312) names none; the category is nearly empty.**
- "Any chase whose only engine use is 'nonzero at c0'": RR 6.1a/5.4 and open problem 9's (R, M) bounds are the only real
  members, and 9 also contains "decidability of D1 for non-polynomial primitives" (RR:310), which a box enclosure does not
  supersede (l.305 deletes the whole item).
- A2 §6 deletes RR O2-a/O2-b/O1-a2 and others; RESULT keeps them (l.324-325) without saying it overruled A2. The RESULT choice is
  right: they are a.e.-in-c analyticity statements covering all axes jointly (RR l.171 countable union), which a point check
  cannot replace. State that A2's list is rejected and why.
- v3 Task-5 hand certificates (l.299-304: "pairs rational r > -1, triples rational leading minors", v3:109) are rational
  algebra, not TP-quantity enclosures; MEAN_K3_DATA's "witness Theta_A(., mu0) !== 0" is a function of data and rests on the
  analytic witness lemma (D §2), not on a value at c0. Re-label them.
- Fix: name the members (RR 5.4/6.1b radius route; the c0-only parts of v3 Task 5 items) or delete the subsection.

**S3. "Fixed-batch limit is not the fresh-batch premise" (l.53-56, §3 l.212-222) mislabels the gap.**
- T3 Lemma 1.1 (T3:26-28): "For each delta, omega -> Phi_n(omega, delta) is the quantity of a program P_delta in P450's class ...
  with kB + r inputs as n-independent constants, in which step m's gradient sums the backward/forward vectors of batch m
  only." A check at a pattern with distinct slots per step is the fresh-batch program P_delta. The real gaps are Prop 1.2a
  ("(LA) holds unconditionally <=> nu(x = 0) = 0": one delta covers {delta}) and Prop 6.1 ("Centring is at the data-dependent TP
  limit Theta-ring(D)"). "Fixed" (same batch every step) is a different program; rename the section and keep the kB-slot count.

**S4. Heavy-ball witness (l.40-41, X §X5).**
- e_k = r^k sin((k+1)theta)/sin theta is the Chebyshev recurrence with e_0 = 1, e_{-1} = 0 (e_1 = 2r cos theta = 1 + beta - eta
  lambda), i.e. a momentum kick at step 0. Plain heavy ball from a zero buffer has e_1 = 1 - eta lambda = 2 r cos theta - beta,
  so e_k = r^k (U_k - r U_{k-1}), and theta = pi/5 gives e_4 = -r^5 U_3 != 0. "Checked by A2 and the lead" checks the wrong initial
  condition.
- The witness still exists. By hand: c = cos theta = 0.9 gives U_3 = 2.232, U_4 = 1.7776, r = U_4/U_3 = 0.796 < 1, eta lambda =
  1 + r^2 - 2rc = 0.201 > 0; e_1 = 0.799, e_2 ~ r^2 (2.24 - 1.433) = 0.807 r^2, e_3 ~ r^3 (2.232 - 0.796 x 2.24) = 0.449 r^3, all
  nonzero, and e_4 = 0. State that formulation, or say "a toy analogue; not shown realised by a user model" (X says so).
- Note: MOMENTUM_NONCANCELLATION (assumptions.py:1240) is about the leading exponent of the filtered numerator and the
  coefficients of different steps; e_k is an analogue, not that quantity.

**S5. Quote and attribution errors.**
- l.55 "v3 (C5): Q >> n": (C5) at v3:34 requires "n >> Q" ("width-free constants, fixed K and batch, n >> Q"); the release violates
  it (v3:296-297, "the release reads >= 8192 tokens per step against n <= 2048"). Reword.
- l.71 puts "c depends on delta only via the coincidence pattern and label partition" in quotation marks as RES:126; the text is
  "c depends on delta only through (token/position coincidence pattern, label partition)".
- l.35-36 "RR 6.1a proves that no data away from c0 can certify N(c0)": RR:186 scopes it to "analytic N with no bound"; with (R, M)
  RR 6.1b certifies a radius. Add the qualifier.
- l.364 "sum-to-zero CE chi (v3 Thm O1.2: Sum_l c(l) = 0, so NONCANCELLING is false there)": v3:118-120 states a coefficient
  identity for NZ(u,k) / INIT_NONATOMIC (c indexed by label l). The inference that the engine's NONCANCELLING_CHANGE_TERMS fails is
  X §2.5's, not the source's. Cite it as X's inference, or drop it.
- l.83 etc. "RR §5 premise map ... used as given": RR is unrefereed (l.8); say which cells depend on it.

**S6. §7 Lean composition.**
- Check.lean is as described (Expr over a theta box; atoms sqrt, gauss, cdf, arctan, pi; `check` = Bool). It is already the
  compute-and-certify box checker for the D6 coefficients: MlpSgd.lean:80 `theorem checks : check certificate = true := by
  decide +kernel`, with the generated certificate stating "readout_term_noncancellation: ... its non-cancellation against the
  other changes ... is NOT certified" (the premise at issue). "steps <= 1 today" is a limit of `coefficient_certificates.py`
  ("mu[p] (the onset step, which must be 1)"), not of Check.lean.
- Decision RESULT skips: extend this kernel-`decide` flow (certificate files) or add a native-core `premise-nz` op (CLAUDE.md:
  new soundness-critical deciders go to the core). Row 2 says "move it into the native core"; give the reason, and note that
  box-mass and the DAG evaluation have no counterpart in Check.lean.
- Stage-4/5 claims ("Mathlib lacks the strip bound, Euler-Maclaurin, erf") hold on a grep of the vendored copy (only
  TrapezoidalRule.lean matches); Mathlib does have Poisson summation (`tsum_exp_neg_mul_int_sq`), as T l.321 says.

## Notes
- N1. Adam "2 + 2 separable" at M = 1, u = 1 (A2:163) holds for sign (eps -> 0); with eps > 0 it is nested 1 + 2. Still feasible.
- N2. §6 l.294 "NONCANCELLING at fixed m: SIGN or REFUTED": the all-L statement can still be decided structurally by the sign
  semiring (`keeps_sign`) where it exists; say the computation adds REFUTED and finite-m signs, the semiring gives the axis.
- N3. The READOUT_COHERENCE_GENERIC failure mode is suboptimality, not instability (assumptions.py:608 per I1 §1(a)); the payoff
  of deciding it is detecting a non-maximal init. Worth one line in §0.
- N4. Verified correct: inventory quotes (assumptions.py:579-610, :702, :1240, :1246, :2134; onset.py:62-72 "it may grow with
  the width"); plan.py:31-32; T3 Prop 1.2a/6.1; T1a:15; findings_log 2026-10-31 (l.6420); tp/updates.py:1-25; todo.md O17; the 2Mk
  arithmetic; the analytic witness lemma (D §2); the E[(sum X)^2] algebra; heavy-ball existence (with S4).

## Bloat (373 lines; target <= 300; these cuts remove about 80)

- Delete §8 (l.358-368): every row restates §0's "What does not work" or §1's last column. Delete §9 (stub).
- §1 table (l.81-91): drop the "Data dependence" and "Method" columns (repeat §2.3 and §3).
- §2.3 (l.134-147): method detail that lives in M; keep three lines and a pointer.
- §4 "What it does not imply" (l.242-250) duplicates §0 items 1-5. §6 "Become decided checks" (l.287-305) restates §1.
- §5 notes and the three-row table (l.272-283): merge into M1's restated verdict. Header (l.6-17): 3-line pointer.

## Overall verdict

PARTIAL is the right headline, and the strongest parts stand: (U) axes are never decided by one computation, intervals never
decide exact zeros, identification (T1a Tier 2, no rate, Q >> n) stays Stated, and the isolated-zero and REFUTED uses are
real. But the draft overclaims its main negative. The dimension wall is real only for coupled cells (attention, shared
coordinates, routing, AdamW k >= 3 beyond M_c = 1); for token-wise class-structured cells the sources contain an exact
M-independent reduction (A1 §4 item 2; `softmax_moments`) that RESULT dropped, so "does not reach the release models, by five
orders, for every optimizer" must be softened to the limit quantity of token-wise cells, still conditional on a Q >> n
identification that no computation here touches. Two of its PROVED items need repair: the witness-box mass bound with
enclosed covariance, and the pair-type reduction, which decides a ratio, not the numerator, and only for one-signed types.
The CHECKABLE recommendation contradicts `Rung.CHECKABLE`'s discharge semantics, O-7 is promoted against its own sources, and
the deletion list names no actual chase. Fix M1-M7 and S1-S3 and the result is sound and honest; the file then fits 300 lines.
