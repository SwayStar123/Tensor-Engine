# REFEREE2: HARD_rho_dynamics_2-claude.txt (branch claude/sweet-hypatia-bju5ag @ ba0a6de)

Independent of the answer's own referee. Nothing in the repo was edited; no pytest.

What I ran:
- `LEAN_NUM_THREADS=3 python tools/lean_cache.py build TensorEngine.Axioms.TrainedDeep`: exit 0, `Build completed
  successfully (3490 jobs)`, the four new `#print axioms` lines are `[propext, Classical.choice, Quot.sound]`, no
  `sorry` in HalfUnstable.lean. Log: `ref2/build.log`. Side effect: the script uploaded 6 objects to the shared cache.
- `python -m tensor_engine.claims --area TrainedDeep` (no `--write`): output identical to the committed
  `Generated/TrainedDeep.lean` and `Axioms/TrainedDeep.lean`.
- `ref2/hdepth.py 1000` (mine, numpy, 3 seeds, one sign step, c = L^-1/2, eta = (.5, .7), L = 8..64): see V1, V9.
- Hand re-derivation of 2.2, 1.2, Lemma W, Theorem H, ATTN2 C.2 / C.3. About 60 numbers checked against appendices.

Not done: ATTN2 A.2 (attention floor / ceiling) line by line (spot-checked only: A.3(b) uniformity in L holds because
x^2/L = y); EXCHANGE.md beyond its statement and Lemma C (it has its own referee); RESULTS2 raw tables beyond the
quoted numbers.

Verdict: the mathematics I checked is correct. The must-fix items are labels, scope, the Lean prose and witness, and
several wrong numbers. No theorem is false as stated in the appendices.

## MUST-FIX

**M1. Section 0 does not map to the prompt, and three asked items are silently missing.**
The prompt (origin/pro-answers) has targets 1 horizon premise "at a fixed T and under the SDE clock", 2 rho as a
function of tuned constants + runtime inputs + refusal conditions, 3 L*, 4 attention, 5 Lean bridge. The answer's
T1..T5 are a different list (T1, the exchange, is not a prompt target) and "after the re-scope" (line 331) is never
explained. Missing from the main text: (a) the SDE clock (HORIZON.md line 24 says it was dropped "on instruction";
the main text is silent); (b) P+ itself is neither proved nor refuted, only withdrawn; (c) the owner's referee's Lean
bridge items 1 (a `depth_law` claim: "the only route by which these theorems verify an engine computation") and 3
(HDEPTH as Q <= kappa D, kappa - 1 = (L-1) rho_prop: "the one statement here with engine content") were not done, and
NOTES2.md line 4 says the Gram algebra was dropped.
Fix: add to section 0 one line per prompt target: answered where / declined (referee) / not done, including "SDE
clock: not addressed", "prompt target 2: declined, referee's rejection", "referee Lean items 1, 3: not done". Say who
re-scoped target 5.

**M2. T2 verdict line and 2.2: scope and the "all 13 regimes" count.**
"T2 The shipped rho = 0 end under Adam ... PROVED (recursion; network mod MT)" carries no hypotheses. The proof is
for one exact sign step (Adam's first step at eps = 0), B = 1, probe = train, frozen embedding, frozen independent
scalar read, width first; the engine trains embedding and read (rows (0, 0)) and ships eps > 0 (1.1 lists eps > 0 as
not covered). "it grows in all 13 regimes tried" is wrong: 14 were tried, eta = 0.03 does not grow at L <= 64
(RESULTS2 Table 2.2), as 2.3 itself says.
Corrected: "PROVED (recursion; network mod MT), in Theorem A's class (one exact sign step = Adam's first step at
eps = 0, B = 1, probe = train, frozen embedding and read, width first): ... NUMERICAL: grows in 13 of 14 regimes at
T = 2, 5, 20; no growth at eta = 0.03 up to L = 64."

**M3. 2.4 reintroduces a rejected proposal and mislabels it.**
"What the engine can report without guessing: L*_1 ... The engine holds all three ... an upper estimate of where the
rule's run leaves the makeup class." L*_1 is a function of rho_1(e, A); the owner's referee rejected rho_1(e, A) "as
anything but a test oracle" and reporting from tuned constants as "constant estimation at the wrong horizon"; a
contains the branch constant being transferred. "Upper estimate" of the horizon L* rests on "L* falls with T", which
is NUMERICAL in one setting (B = 1, y = 1), and the nearly-fitted regimes have L*_T = 88-442.
Corrected: "L*_1 is a T = 1, B = 1, probe = train recursion quantity: a test oracle (referee). It is not proposed as
an engine output. That it bounds the horizon L* from above is NUMERICAL in one setting, not derived."
Also "L*_T <= 2 / e_out^2" is only "any L with L e_out(L)^2 >= 2 has J >= 2": e_out is measured at that L.

**M4. 2.4 accuracy of the closed form L*_1 ~ 1 + 1/rho_2 is misquoted.**
Text: "within 6 % at e <= .1, 20-30 % at .2-.3, 2x at 1". From the table in the same section: (.1, .1): 109 against
116, 111, 122 = up to 12 %; (.2, .2): 14-29 %; (.3, .3): 13 against 16, 17, 20 = 23-54 %; (.42, .54): 43-96 %;
(1, 1): 1.9x-2.9x. Same error in HORIZON.md II.5. Corrected: "within 6 % at e = .05, 12 % at .1, 14-54 % at .2-.3,
2x-3x at 1".

**M5. Lemma W is oversold as a measurement (T3, 3.1, 3.6).**
"measurable from two forward passes ... No pair sum" suggests it is cheaper than the conclusion. e_out needs
D = sum ||U_l||^2 (per-block write norms), and with those hooks J = ||h_{L+1} - h_1||^2 / D is available from the same
single forward pass: Q is a norm, not a pair sum. Lemma W is one Cauchy-Schwarz: its premise is the conclusion for
the rank-one projection of the write Gram on r. Its real content is Theorem H's implication (bounded summed writes
+ a branch-carried output => coherence). "Lemma W gives it a run-level check" (3.6): J itself is the run-level
check; Lemma W is a weaker, sufficient one, never run on the pooled B = 128 protocol.
Corrected T3: "Lemma W (Cauchy-Schwarz on the read direction): J >= L e_out^2. It is not cheaper to measure than J;
its use is Theorem H: bounded step-one makeup and a nonzero branch-carried output imply J = Theta(L). Sufficient,
not necessary; not evaluated on the pooled protocol." Also state the pooled form exactly: Q, D and
(f S - f_abl s_1)^2 averaged over probes, e_out^2 := avg[(f S - f_abl s_1)^2] / (R^ L avg D) (average of squares,
not the mean of e_out).

**M6. Theorem H's label and class (3.2).**
"PROVED (finite n, except its use of 2.2)" reads as a finite-n theorem for any T, B. (A1) is a width-limit,
T = 1, B = 1, probe = train, frozen-embedding, frozen-independent-read, exact-sign statement, so Theorem H holds only
in that class and only as n -> infinity; (A0) also needs per-entry travel <= eta T / n. Corrected label: "PROVED
(recursion; network mod MT) in Theorem A's class at step one; the horizon half is finite n."

**M7. Section 4 labels.**
(a) "PROVED (ODE limit)" is not in the label list. ATTN2.md defines it: a proof about the alpha = 1 continuum system
"whose derivation from the recursion is HEURISTIC", and the exchange was not redone for S >= 2. Add the label with
that sentence; the owner's referee rated the ODE "supported as a heuristic limit".
(b) T4: "the floor survives iff ... (sbar != 0)". Only "only if" is proved (ODE); "if" is proved for one-signed chi.
Write "only if; if for one-signed chi".
(c) 4.1 "a floor on bounded-makeup trajectories always": ATTN2 C.5 says for MLP units with sbar = 0 "the lower half
(amplitude >= k omega) is HEURISTIC". Proved only for attention-only (recursion) and one-signed mixed units (ODE).
(d) 4.1 "PROVED (ODE limit): sbar = 0 gives rho_1 <= K / c0 (... attention + MLP with zero mean chi)": ATTN2 A.5 / D.7
show the exact-sign network does not follow this ODE there (ODE .033, network .111, .106, .108; .054 at c0 = 96).
Say so next to the claim.
(e) "Uniform in c." -> "uniform in c0 (c = c0 / L)"; fixed L, arbitrary c is OPEN (ATTN2 C.2).
(f) 4.2's "PROVED (recursion)" is the attention recursion of ATTN2 A.1 (round 1's Theorem B, status PROVED*), not
LIMIT.md 2.1 as the label list defines; no exchange theorem covers it and the answer's own numerics show the
exact-sign exchange fails in the dead case. State that.

**M8. 4.5 is speculative and partly unsupported; label it.**
"A language-model loss has per-position derivatives of mixed sign, so the uniform floor is not established for
them; the bounded-makeup floor is." Release models have vector reads, causal masks, B >= 2, T >= 2: ATTN2 C.7 item 4
says "not covered", and C.6 (HEURISTIC, not simulated) says the sbar = 0 degeneracy is specific to scalar reads.
"the bounded-makeup floor is [established]" is false for them. Corrected: "HEURISTIC. Nothing here is established
for release models (vector read, causal masks, B >= 2, T >= 2: ATTN2 C.7 item 4). For scalar reads the uniform
floor needs sbar != 0; whether a vector read removes the degenerate case is OPEN (C.6)."

**M9. Lean: "converse" and "the instability is formalised" overstate `half_unstable`.**
Statement read (Generated/TrainedDeep.lean, second conjunct): for any `PNNet`, any sets E, under PoolReg and
integrability, HDEPTH's inequality with a real kappa, `k^2 kappa D_prop <= P`, and `hgrow` (k^2 X_own unbounded):
`not exists C, forall N >= 1, EQT ss(Lb N) <= C and EQT ss 0 <= C`.
- Same quantity as `prenorm_trained_half`: yes (`q 7`'s prop_grown entry, `valsHalf[7]` exponent `one`).
- It is not a converse. `prenorm_trained_half` is (PNBase at muHalf and PNHalf) => bounds; this is (HDEPTH and hP
  and hgrow) => not bounded, i.e. a necessary condition: bounded stream => k^2 X_own bounded.
- The proof is X_own <= Q_own <= 2 Q_total + 2 Q_prop <= 2 Q_total + 2 kappa D_prop and one more parallelogram
  step. No Cauchy-Schwarz, and the Gram identity only as Q = D + X with D >= 0. With prop = 0 (the only instance)
  it is "k^2 (Q - D) unbounded => k^2 Q unbounded". Everything that makes the rho = 0 end unstable (depth-free own
  energy, the correlation floor) is in `hgrow`. This is what the owner's referee called "all assumed".
Corrected prose (T2, T5, section 5, the claim's `statement`, the file header, NOTES2.md): "A necessary condition for
`prenorm_trained_half`'s stream bound on the same model: if the prop channel satisfies HDEPTH with k^2 kappa D_prop
bounded and the own channels' scaled pooled cross sum is unbounded, the stream change is unbounded. The coherence
is a hypothesis." Delete "Lean: the instability is formalised on the engine's model" (T2) and "its converse".
In the claim text also fix "needs D_own = O(1/L) per block or rho_own = O(1/L)": what is necessary (given HDEPTH,
hP) is the product rho_own x (D_own / L) = O(1/L).

**M10. Lean witness fails the quality bar; the table says "no" overstatement.**
`zlNet` is width 1 and constant in omega (one-point in law), with prop = 0. At width 1 all own changes of one sign
are parallel automatically, so it witnesses nothing about coherence; with prop = 0 HDEPTH holds with kappa = 0 and is
not exercised; the step `ΔW = -1` is postulated. The bar: "not a one-point space, not a zero or constant history",
and "if a stronger one is reachable, prove the stronger one ... If it is not reachable, don't present it as a
headline result". A stronger witness is reachable from `zero_last_stream_ge` (Gaussian W_a, width n(N), tau_l the
sign of the block's activations, E an event bounding c_l). Also `zl_unstable` is proved through
`zero_last_stream_ge` with kappa = 0, not by instantiating `half_unstable`: the table's "witness: zl_unstable" for
`half_unstable` is not what the Lean does, so `half_unstable` has no checked instance.
Fix: build the nondegenerate instance and feed it to `half_unstable`, or remove conjunct 4 from the claim and call
`zlNet` a sanity instance. In the table add HDEPTH (constant kappa) and hP to "hypotheses that can fail" for
`stream_change_ge` and `half_unstable` (now only X_own / hgrow is listed).

**M11. `stream_proj_ge` is not Lemma W (T3, 3.1, section 5).**
Its hypothesis is a floor per block (`forall l < L, a <= crossN w (prop_l + own_l)`), its conclusion
k^2 (L a)^2 <= ms w * ms(s_L - s_0), on the model's `ss` (a first-order channel model), with no D and no J. Lemma W
assumes only the aggregate projection and bounds J on the executed stream. Corrected: "Lean: a per-block-floor
variant of the Cauchy-Schwarz step on `PNNet`'s model stream (`stream_proj_ge`); Lemma W itself is not formalised."

**M12. Section 6 omits one rejected claim, and section 5 echoes it.**
The referee rejected "(2.1)-(2.4) are about the observable `RUN_DEPTH_COHERENCE` names" as a tie to the engine; it
is not in the withdrawn list. Section 5's "That is what `depth_coherence` computes with" makes the same kind of tie:
the theorem verifies no engine computation (claim `bounds` undeclared, "formal statement only"). Add the bullet;
replace the sentence by "consistent with `depth_coherence`'s readings; it verifies no engine computation".

## SHOULD-FIX

S1. 2.2 / T2 "for every horizon T >= 1" and "sup_{t <= T}": the sup is its t = 1 term. The content is: tp6
Definition 7.2 (tp6.md:40: stable during training = one-step changes of h, x, f are O(1) for any routine, t, l) is
violated at t = 0 for x^L, in "n then L". Cite line 40 and drop the horizon wording; it invites the reading
"the terminal stream has grown", which 2.3 says is OPEN.
S2. 1.1 "within one seed sd ... in every row but one (L = 16: .1180 +- .0027 against .1154)". ENGINE_RULE.md:456:
"Every row is within one seed sd"; .0026 < .0027. The L = 16 mean is about 3 s.e. above. Say that.
S3. 2.3 slope ranges ".12-.24 (T = 2), .22-.39 (T = 5)" and "up to 54x" exclude eta = 3 (.49, .71; x5700) while
listing it among the regimes. Say "excluding eta = 3".
S4. 2.2 "loose 25x": 25x at L = 32, 50x at L = 8 (in makeup^2).
S5. 4.1 "8 rows within 1-12 %": six rows at 2-12 %; two rows have limit 0 and no percentage.
S6. Section 5 "three unused-variable linter warnings in Proofs/TrainedDeep.lean:64-70": the build prints 7 there (six
at line 64, one at line 70) and 20 in the file. None comes from this change (`git diff 10d3cc7` only appends lines
79-85).
S7. 1.2 "The iteration map has F'(rho) = -(1/2) d ln J / d ln c": true at a fixed point; in general the factor is
(L-1) rho_1 / (2 J_in). 1.3 "|F'| ~ 0.7-0.9": the appendix has contraction ratios -.72, -.77 and F' down to -1.0.
1.3 "PROVED (elementary): a downward jump ... two solutions": add "if M is increasing on both sides".
S8. T1 "CLOSED": the exchange referee asked that "CLOSED" carry the modulo. Write "closed modulo MT".
S9. 2.2 "Theorem A's conclusion with a constant 6 % smaller" (HORIZON II.1): J >= c1'' L gives no bound on rho below
L = 1/c1'' (about 2250 at eta = (.5, .7)); it is Theorem A's makeup consequence, not its floor at every L >= 2.
S10. Claim metadata: no `bounds`, `conditional_on`, `witness`, unlike its neighbours. Undeclared `bounds` = "no
engine credit", which is right; say so in section 5. The `statement` (about 2600 characters) carries unformalised
prose ("with a zero last map the stream Jacobian is the identity, so every block sees the same sign pattern"): mark
it "not formalised" or cut it.
S11. Dangling references: EXCHANGE.md:394 `Proofs/TrainedDeep/WriteGram.lean` (does not exist); NOTES2.md:5
`WriteGram_v1_superseded.lean` "in this folder" (absent).
S12. 4.2 proofs (ATTN2 A.2, A.3) have no referee report; say "not independently refereed".
S13. Bloat (CLAUDE.md "short docs"): cut 1.1's proof idea (it is EXCHANGE.md section 0), 2.4's table (HORIZON II.5),
3.4 and 3.5 to two lines each, the test bullet list of section 5 to the summary line plus "not verified: ...".
S14. `python tools/lean_imports.py --write`, docs/formalization.md and a second-agent statement review are owed
before merge (the answer says so); the import-graph budget is at 32999 / 33000.

## VERIFIED (how)

V1. 2.2 / HORIZON II.1, every step by hand. <r, ghat_l> = 0 (r an initial vector, independent of every Zhat);
<r, delta_{l+1}> = R / s_{L+1} (delta_{L+1} = r / s_{L+1} in the limit since <v, r> -> 0, lower increments fresh);
<r, sign delta> = sqrt(2/pi) Cov / sd = sqrt(2R/pi) sqrt(q_{l+1}/q_{L+1}); nu_l <= 0 and kappa_l >=
sigma1 / (2 sqrt(2 pi)) are round 1's Lemmas 1-2 (re-read: Jensen over the sign of uhat, needs omega_l >= 0, which
Lemma 1 gives); sqrt(2/pi) / (2 sqrt(2 pi)) = 1 / (2 pi); (q0 + l x)/(q0 + L x) >= l/L; sum_{l<=L} sqrt(l/L) >= 2L/3
(right-endpoint sum of an increasing function); C_d of Lemma 3 gives c1'' exactly; c1''/c1 = 0.943.
Numerically (mine): |<r, sum U>| = 1.21, 1.53, 1.95, 2.46 against the bound .25, .36, .50, .71 at L = 8..64;
makeup^2 3.24, 4.42, 6.49 (answer: 3.2, 4.6, 6.4); J 1.96, 2.75, 4.24.
V2. "PROVED (network, mod MT) through 1.1": Theorem 1's vector list contains r, H_l, h_l and its test class
contains products and squares, so <r, H_{L+1} - h_1>_n and ||H_{L+1} - h_1||_n converge for each fixed L. The
statement is "n then L", which is tp6's order. Corollary 2(c) covers the random loss sign.
V3. tp6: Definition 7.2 (tp6.md:40) is about one-step changes, so a step-one blow-up of x^L is "not stable during
training" in tp6's sense; with a normed read Delta f and Delta h stay bounded, as the answer says. tp6.md:11, 16,
102, 105, 111, 147 say what 2.1 attributes to them. tp3.md:121, :61, 9a#16 and formalization.md G5b as quoted.
V4. 1.2 / HORIZON I.1-I.3: continuity (the two discontinuous factors 1{x > 0}, sign(u) are parameter-free;
domination; S_l^2 >= q0; denominator >= L sigma1^2 sigma2^2 / (4 pi)); continuity at c = 0 holds because c^2 cancels
in rho_1; the bracket (G(c_hat/L) >= 0 from J <= L, G(upper) <= 0 from Theorem A); uniqueness iff M strictly
increasing (the converse by IVT from M(0) = 0); (c_b/c_a)^2 <= L / (1 + c1 (L-1)) < min(L, 1/c1) for L >= 2,
0 < c1 < 1. d ln M / d ln c >= 1.59 and [-0.40, +0.06] agree between the two appendices.
V5. Lemma W (W1-W3) and Theorem H's algebra. r must be the read vector in force when f is the model's output; the
pooled form is right with averaged squares (M5).
V6. ATTN2 C.2 (one-signed floor) and C.3 (sbar = 0 ceiling), as statements about system (C.1). The sbar
counterexample: (zeta_1, zeta_2) is exchangeable for any kernel because pre-norm gives both unit rms; it needs
|chi_1| = |chi_2|. E sign(relu(z1) - relu(z2)) = 0 with sign(0) = 0.
V7. Lean: builds; statements read; no junk-value issue found (integrability and L^2 are hypotheses, real
subtraction only, L = 0 and K < 2 handled, kappa may be any real). Generated files current. rules.py:273-284 as
quoted.
V8. Section 6 against the referee's rejected list: all withdrawn except M12; 2.4 is the one quiet reintroduction
(M3). The referee is quoted correctly.
V9. `half_unstable`'s hypotheses are not vacuous beyond the zero-last instance, NUMERICAL (mine, n = 1000, 3 seeds,
Gaussian init, one sign step, c = L^-1/2; prop_l := W2(0)[relu(W1(0) v^1) - relu(W1(0) v^0)]): prop Q/D = 1.19,
1.19, 1.20, 1.21 at L = 8, 16, 32, 64 (HDEPTH with kappa about 1.2), k^2 D_prop = .29, .45, .60, .74 (bounded by the
norm), k^2 X_own = 1.09, 2.00, 3.63, 6.23 (growing). So the theorem's premises look right for the regime; they are
not proved there.
V10. Numbers that match their appendix: 1.1 gaps and rho; 1.3 (.0530, .036, 7/16, 0/7, .053/.012/.025, 6.5 -> 1.7,
.147 -> .053); 2.3 (.99-1.02, .60 +- .04, -.13, 2.5/3.1/5.1, -0.15, eta = 0.03 slopes); 2.4 table and rho_2;
8.3/5.8/4.1; 3.3 (74-79 %, .48-.59, .07-.10, 5e-6 against 0.4); 3.4; 3.5 (22 of 24, +.14, +.19, 1.9-2.3, 0.04);
4.1 (.36, .090/.046/.041); 4.2 (1188, 16..112, 0.4-1.8 %, 33 %, 0.23); 4.3 (.18, .07-.09, <= .005); section 5 build
line and axioms.
