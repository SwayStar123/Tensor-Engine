# I1 inventory (a): four Stated premises, read as quantities to COMPUTE

Sources: `origin/master:tensor_engine/assumptions.py` (A:line), `origin/pro-answers:results/audits/dichotomy_referee.md`
(REF:line), `origin/pro-answers:results/research/generic_dichotomy/RESULT.md` (RES:line), Lean `Soundness/*.lean`,
`tensor_engine/claims/*.py`, `docs/papers/tp4b.md`. Tags: PROVED (argument given), QUOTED (path:line), CONJECTURE.
Nothing was run. "Hat" = Z-hat, "dot" = Z-dot; all limits are width limits at fixed step k.

Common frame (QUOTED RES:49): "Fixed step k, batch B, read points, width n -> infinity, Gaussian init"; RES:257: "It
proves nonvanishing only, not signs, not uniform constant factors, not statements about a step that grows with the width."

## 1. READOUT_COHERENCE / READOUT_COHERENCE_GENERIC  (A:579-610, `readout_coherence`)

Name collision, QUOTED: `claims/step_constants.py:515` also defines a claim named `readout_coherence` (Wishart moments
`E tr(B^2) = n(n+1)tr(A^2) + n tr(A)^2`, logit anisotropy): a finite-n exact identity, NOT this premise.
### (a) Quoted text (A:588-591, shared `condition`)
"The derivation reads the init weight W of {names} acting on its input's change dx with the coherent gain
(claims.PROPAGATION_SPLIT); that reading is attained, and W's derived init maximal, only while the coherence coefficient
(1/n) sum_j Z_W,j dx_j stays bounded away from zero (Lean `Soundness.Coherence k`, claims.SOUNDNESS_STAGE1)."
Non-generic (A:595-603): "For the first step on one sample at one position (which the exponents do not record), one use
per matrix, every op and update on dx's path keeps each term's sign ... so it is assumed at every base constant. Proved
at every depth for the bias-free MLP with a scalar readout under `Soundness.Hyp` ... A batch, a reused matrix or later
steps are not covered." Generic (A:606-609): "No sign argument covers every base constant, so it is assumed for generic
base constants only; where it vanishes a larger init of W is stable (docs/findings_log.md 2026-10-31)."

### Where attached / what rests on it
- `solve.py:4115-4116`: `readouts = readout_coherence(coherent_readouts(d, optimizer))`, appended to `d.stated`
  (derivation-level, not per rule). `provenance.coherent_readouts` (provenance.py:1570) lists each "contraction" use
  (`contractions`: fan_in > fan_out: readouts, tied heads, shared K/V projection, LoRA A, routers) with coherent gain
  `(fan_in - fan_out)/2 + share > 1`, and per use the reasons the coefficient may flip sign: upstream ops
  (`Primitive.coherence_sign`; Act: not monotone, or feeds a trained matrix and neither odd nor one-signed, act.py:~419),
  upstream trained params used more than once per step, or whose first step has no sign rule (`Transform.keeps_sign`).
  No reasons -> READOUT_COHERENCE (every constant); reasons -> GENERIC.
- Exponent reading (QUOTED claims/trained_rules.py:136-, PROPAGATION_SPLIT): exponent(W dx) = max(CLT gain fan_in/2 + dx,
  coherent gain fan_in - fan_out/2 + share). The premise says the coherent branch is attained, so W's derived init
  exponent is maximal. Failure mode = suboptimal (a larger init is stable), not unstable (A:608).
### (b) Precise quantity
Readout-vector case (Lean `Setup.coh`, Soundness/Basic.lean:~104, QUOTED): `coh = (sum_j z(out,j) *
(phi(hStep(k-1) j) - phi(hInit(k-1) j))) / n`. Limit: K(c) := E[ zeta * (phi(h'_{k-1}) - phi(h_{k-1})) ], zeta the
per-coordinate readout-weight variable (Z_W), h, h' the pre-activation at init and after the step (h' depends on zeta via
the backward pass: the Z-dot term). By Gaussian IBP K = E[d(dphi)/d zeta] (standard; my restatement). For multi-output W
(p x n) the coherent part is b = W^T v (PROPAGATION_SPLIT); I found no sharper Lean/TP statement for it.
Meaning of "bounded away from zero" (QUOTED Soundness/Defs.lean:27): `AboveP mu X Y := forall delta>0, exists b>0,
eventually mu_n{X_n < b Y_n} <= delta`. Lean proves it via convergence in probability of `coh` to a deterministic limit
(`aboveP_of_model`, StepK.lean:~134; k=1: `coherence_one`, K1Step.lean:~541, uses `integral_psiC_ne`: limit integral != 0).
So in the proved class AboveP(|coh|) follows from K(c) != 0 (PROVED direction, Lean). Hence:
- Fixed-(k,B,P,L) finite part: one scalar K(c) != 0. Upper bound free (Cauchy-Schwarz).
- Sign is a proof device only. QUOTED findings_log.md 2026-10-31 (line ~6416): "For odd strictly increasing phi, sign K =
  -sign l'(0) at every constant, for SGD and Adam and every k >= 2, is proved (`sigma_cohL_neg` ...)". Engine needs K != 0.
- Concrete failure an enclosure would catch (QUOTED same entry): phi = 1 + logsigmoid, k = 2, SGD: "K is affine in the
  hidden step constant and vanishes at one value (c(h,mu) ~ 3.11 with c(in,sigma) = 0.3, c(in,mu) = 5)". A fixed-k=2,
  low-dimensional scalar: exactly what a certified enclosure at the user's constants decides, and what "generic constants"
  cannot.
- Non-finite parts: (i) "stays": the engine applies it at every step of a run; Lean covers the first step of a batch-1
  MLP of any hidden-layer count (`coherence_k`). Steps 2..T are a family K_t(c); only t <= 3 computable. (ii) batch,
  positions, reuse: A:600 "A batch, a reused matrix or later steps are not covered". (iii) residual-depth uniformity not
  stated. (iv) finite-n: AboveP has no width threshold or rate.
### (c) Dimension
MLP (QUOTED claims/soundness.py:36-38: "iterated rank-two Gaussian conditioning of each hidden matrix over its uses in
the step"): per hidden matrix, hats for W applied to phi(h_init) and phi(h_step) (rank two) plus one for W^T applied to
the backprop vector; plus readout zeta, input layer. About 3 coordinates per hidden layer (CONJECTURE, my count from
rank-two description and `bpR`). Covariances are deterministic scalars from lower layers (recursion rho_m =
E[a_{m-1}a'_{m-1}]/E[a_{m-1}^2], QUOTED findings 2026-10-31), so K is a depth-k recursion of <=3-D integrals plus one
outer one, not necessarily one 3k-D integral (CONJECTURE). General graphs: B samples x P positions each add vectors to
every matrix's hat family: ~ B P (steps+1) #uses per family (CONJECTURE from the `tp/gaussian.py` doc: "columns the
vectors applied at once (batch x positions)"). SGD updates are rank one per sample: no outer nonlinearity. Adam (first
step `g/(|g| + eps0 rms g)`) is an entrywise map of the outer product g_i x_j: TP OuterNonlin (QUOTED tp4b.md:109-110,
"y_alpha = n^-r sum_beta psi(x_alpha; x_beta_1; ...; c)", ket "f(y) = E psi(y; |x>^[1]; ...; |x>^[r]; c)"): an INNER
expectation over r independent copies of the whole ket (j side) as a function of the i-side argument, inside the OUTER
expectation (i side): dimension dim_i + r dim_j. At B > 1 the argument is sum_b g_b,i x_b,j, so the inner map lives on R^B.
Each stored Adam update is such an f, so nesting depth grows with the step number. Relative eps > 0 is smooth
(pseudo-Lipschitz); eps -> 0 (sign) is not.
### (d) Class
Finite-dimensional Gaussian, TP recursion of such. Closed forms only for 1-2 variable relu (arc-cosine kernel); tanh /
sigmoid / softplus / gelu none; relu with 3+ correlated Gaussians needs orthant integrals. Certified enclosures then need
rigorous cubature, plausibly to 3-4 dims per integral (CONJECTURE on feasibility, untested). The shipped `tensor_engine/tp`
calculator samples particles (Monte Carlo, `tp/gaussian.py`): not certified.
### (e) Data dependence
Lean MLP: one input x != 0, fixed fan-in d; h_0 = w.x ~ N(0, s^2 |x|^2), step scales with |x|^2 (CONJECTURE reading of
the `Setup` fields), plus chi = l'(f0, y) != 0 (QUOTED soundness.py:29 "l'(0) != 0"). B > 1: Gram (x_b . x_b') and chi_b;
token models: equality pattern of ids (repeated tokens correlate perfectly).
### (f) Theorem-chase status (QUOTED)
REF:94: "`READOUT_COHERENCE_GENERIC` | (1/n)Sum_j Z_W,j dx_j bounded away from 0, generic base constants | its fixed-k limit
(Z-dot-type scalar, or E[Z-dot^2]) is = 0 or a.e. != 0 per component | **Reduced, not discharged.** Phrasing matches
(generic); still needs class membership, a D2 witness, fixed B, P, L. "Stays" (all steps, k(n)) not covered". RES:259-260
calls it "discharged"; the referee overrules. Both give "a.e. constants", never "at c0". REF:102-104 itself offers "certify
by a C2 enclosure at c0 itself, which needs no dichotomy".

## 2. SUMMED_BACKWARD_NONCANCELLATION  (A:702-710)
### (a) Quoted text
"Where a stored parameter gradient upstream of a random init matrix's backward product W0^T g sums those vectors (batch,
positions, a shared or depth-tied weight's uses), their Z-dot parts are read as neither cancelling the summed CLT parts
nor adding coherently past a constant, at init and at training gradient scale: `random backward independence` for the
sum, which claims.TRANSPOSE_EVENT_PROGRAM does not give (it bounds each vector, with probability >= 1 - delta and only at
d_w >= 64 ln 9 (1 + rho) cap / eps^2 or more; task 129, P51 Theorem 1B). That the sum's coherent part keeps one use's is
`use-sum noncancellation`."
Referenced via `summed=` by RANDOM_BACKWARD_INDEPENDENCE (A:742-761), TRAINED_RANDOM_BACKWARD_INDEPENDENCE (A:726-734),
PRODUCT_SCALE_COEFFICIENT (A:712-723). USE_SUM_NONCANCELLATION (A:1526) is a different premise: "||sum_u g_u||^2 /
sum_u ||g_u||^2 exceeds its sign-flip null" (checked by `validate`); its remainder (A:1516) says "The Z-dot parts of summed
random backward products: `summed backward noncancellation`".

### Where attached
Not rule-by-rule. `provenance._gradient_flow` (provenance.py:1327, QUOTED docstring: "at training gradient scale their
trained readings, `Stated.trained`, each with its `Stated.summed`: the gradients upstream sum its vectors") adds
`r.summed` to every parameter whose gradient passes a random init matrix's transposed read at a use `backward_scale` does
not certify (or only its coefficient). Rests on it: the gradient exponents (`ParamResult.grad`, `Derivation.grad`) of
trained params upstream of such a W0^T, hence SGD lr and Adam eps exponents (CONJECTURE on exact list).
### (b) Precise quantity
TP: Z^{W0^T g_s} = Zhat_s + Zdot_s; hat parts jointly Gaussian with Cov = rho s^2 <g_s|g_s'> (QUOTED tp4b.md Hat:
"Cov = 1(W=U)<x|y>"); Zdot via `|x><grad_{W^T x}|` = sum_y |y> E d|x>/d hat|W^T y> (QUOTED tp4b.md Dot). Summed condition
(my reading of the text), with S = batch x positions x uses:
  R(S) = E[(sum_{s in S}(Zhat_s + Zdot_s))^2] / E[(sum_{s in S} Zhat_s)^2]  in [c, C], c, C > 0 independent of S,
at init and at training scale (g at step k contains earlier updates). Lower side = "neither cancelling"; upper side =
"not adding coherently past a constant". No sign or ordering is asserted.
- Finite part: R(S) is one finite TP limit scalar at fixed S and k (PROVED given the TP master theorem for the program);
  R > 0 is a nonvanishing check; at fixed finite S an upper bound R <~ |S| is automatic, so only S-independence is a premise.
- Non-finite: c, C uniform in |S| (batch, positions, uses); the training-scale clause (g depends on W0 through all earlier
  steps; fixed k only); the finite-n Lean content has unsatisfiable width thresholds (QUOTED A:703-708). REF:96: "'Non-
  cancellation half discharged at fixed k' overclaims: uniformity in B, P, uses is part of that half".
- Batch transfer moves B, so a certificate at B0 does not cover B1. CONJECTURE: for iid examples a B -> infinity population
  limit (declared data law) replaces B-uniformity with one more computable scalar.
### (c) Dimension
Hats: one per distinct vector applied to W0^T, |S| x steps (CONJECTURE, from `tp/gaussian.py`: W^T family has its own Gram,
Z-dot uses earlier W-applied vectors as control variates). Each Z-dot coefficient E[d g_s / d hat] is itself an expectation
over the prefix program (nested, same dimension as the prefix). Roughly linear growth in B P uses k L; the sum needs all
|S|^2 cross moments E[g_s g_s'], each a prefix expectation. Adam nests as in 1(c).
### (d) Class
TP recursion (hat Gaussian + Z-dot by Stein regression, `tp/gaussian.py`). Finite-dimensional for each fixed (S, k); the
all-S statement is not.
### (e) Data dependence
Gram of per-sample activations, chi_b = l'(f_b, y_b), sequence structure through attention mixing; a degenerate data law
(identical samples) makes terms coherent (R grows with |S|). The premise is explicitly a joint-law assumption.
### (f) Theorem-chase status (QUOTED)
REF:96: "`SUMMED_BACKWARD_NONCANCELLATION` | Z-dot and CLT sums over batch / positions / uses neither cancel nor add coherently
**past a constant** | nonvanishing at fixed B, P, use count, a.e. | **Partial.** 'Non-cancellation half discharged at fixed k'
overclaims: uniformity in B, P, uses is part of that half". RES:263-265: "the non-cancellation half ... is **discharged**
at fixed k where the summed coefficient is a limit scalar; the 'not coherently past a constant' half is an upper scale
bound, not addressed." P51/P60b/P60c (A:704, A:712-720): "refereed on paper, not in Lean".

## 3. PRODUCT_CHANGE_MOMENTS  (A:1246-1254)
### (a) Quoted text
"Each term of a product's change (da b, a db, da db) has mean square within constant factors of the product of its
factors' mean squares: no magnitude conspiracy between a change and what it multiplies (training correlates them; this
bounds the derived change) and no change concentrated where the other factor is small, as a gate can do (this makes the
largest term attained). In a summed bilinear op Cauchy-Schwarz bounds each kept index's sum, but the operands typically
share kept axes (batch), and the mean over them is this assumption."

### Where attached (QUOTED `assumes =`)
mul.py:35, contract.py:89, attend.py:59 (with SPREAD_ATTENTION), gain.py:44, lerp.py:31, mix.py:218, pool.py:140,
route.py:416, hyper_residual.py:111. Rules: each op's delta rule (claims MUL_DELTA elementwise.py:773, GAIN_DELTA :941,
LERP_DELTA :1214; `averaged_product_delta` for attend/pool). Effect (QUOTED elementwise.py:781-784): "Reading each term's
exponent as da + b etc., as attained, is `product change moments`". It sizes the change of SwiGLU gates, attention scores
(q.k contract) and probability x value, gains, mixing; downstream: the maximal-update / non-lazy claims.
### (b) Precise quantity
For T in {da b, a db, da db}, TP limit (coordinates iid): r_T = E[T^2] / (E[da^2] E[b^2]) in [c, C], c, C > 0. For summed
bilinear ops (contract/attend) the mean over shared kept (batch) axes of ms(sum_j da c) is compared with the factors' ms
times the sum gain.
- Finite part: r_T is one finite scalar. PROVED: r_T < infinity for pseudo-Lipschitz functions of Gaussians (all moments
  finite); r_T > 0 iff T != 0 a.s. (a support statement; squares cannot cancel). So at a single fixed limit the two-sided
  premise is near-vacuous (any r in (0, inf) is "a constant"); the content is uniformity.
- Non-finite: c, C uniform over (i) depth L (L blocks multiply the constants), (ii) base constants c (transfer re-tunes
  them), (iii) batch B (the "mean over shared kept axes" clause), (iv) steps k ("training correlates them"), (v) gates (da
  concentrated where b is small: r -> 0, A:1252 "as a gate can do").
### (c) Dimension
Gaussian coordinates of the program prefix up to the op (da, b depend on everything upstream, changes included): ~ B P x
layers x steps (CONJECTURE). E[da^2 b^2] is a fourth-moment-type integral over that joint law. Attention/routing: softmax
inside, top-k non-smooth.
### (d) Class
Finite-dim Gaussian integral of a composed pseudo-Lipschitz integrand at fixed (k,B,P,L); closed form only for
polynomial-in-Gaussian cases; sigmoid/silu gates: quadrature only.
### (e) Data dependence
Joint law of the two factors across batch/positions: Gram of inputs, token equality pattern, chi through da. For b = a
(h * h) r_T is an explicit kurtosis-type ratio of one variable.
### (f) Theorem-chase status (QUOTED)
REF:97: "`PRODUCT_CHANGE_MOMENTS` | each term's mean square within constant factors, incl. the batch-mean reading; aimed at
gates | at fixed everything a finite limit ratio (upper bound automatic), a.e. != 0 (lower bound) | **Partial, fixed B
only.** Gates are O2 (open), so the main use is uncovered". RES:266-268: "only the lower-bound half (the term's limit mean
square is nonzero) follows, a.e. at fixed k; the uniform upper half is not addressed. **Partially discharged.**" RES:280-281:
"For the release models (Llama-type SwiGLU + AdamW) **nothing is discharged yet**: O2 is the blocking item."

## 4. NONCANCELLING_CHANGE_TERMS  (A:2134-2138)
### (a) Quoted text
"the terms a sum's or a product's change rule adds (an input's change beside another's, a factor's change on the other
factor, their second-order product: `add_bound`, `mul_delta`, `gain_delta`) are pairwise nonnegatively correlated, so each
is attained (`noncancel_sum`); a tie between anticorrelated terms can cancel below it".

### Where attached
Not via `assumes`: via the attainment table. `claims/positivity.py:788` `TIES_CONDITIONAL`; rows at 879-880 (add),
915-918 (bias), 907 (attend mul_delta term 2), 955-957 (contract), 1021-1024 (gain), 1215-1217 (mul). `READINGS` maps each
to NONCANCELLING_CHANGE_TERMS (positivity.py:1451-1452 `tie_readings`), consumed by `attainment.Unattained.upper`
(attainment.py:207) and `InitStructure.charged` (:331). Effect: a derived exponent that is the max of such terms is read as
attained (lower bound); otherwise "upper_only". `noncancel_sum` (positivity.py:77, QUOTED): "A sum of K terms X_j in L^2
(any joint law) with pairwise nonnegative correlations, E[X_i X_j] >= 0 for i != j ... has E[(sum_j X_j)^2] >= sum_j
E[X_j^2] >= E[X_i^2] for every i". `add_bound` (elementwise.py:838) is upper-only: "a lower bound needs the parts not to cancel".
### (b) Precise quantity
For each rule instance with terms T_1..T_m (TP per-coordinate variables):
- As stated: E[T_i T_j] >= 0 for all i != j (m(m-1)/2 sign conditions).
- What the engine consumes (PROVED: nonneg pairwise correlations imply it with c = 1 by `noncancel_sum`): E[(sum_i T_i)^2]
  >= c max_i E[T_i^2], c > 0 independent of width. Only the binding (max-exponent) terms matter in practice (CONJECTURE).
- Finite part: the m x m Gram M_ij = E[T_i T_j] at fixed m: decidable by enclosure (sign pattern or the weaker scalar).
- Non-finite: m = depth L in residual stacks, batch copies, positions (QUOTED REF:98: "`noncancel_sum` serves residual
  stacks (K = depth) and sums over copies (batch), where it fails"): ~m^2 sign conditions uniform in m. Signs are not
  continuous in constants (can flip at isolated c, as in 1), so a generic theorem cannot give them; an enclosure certifies
  only the tested constants.
### (c) Dimension
M_ij: union of the two terms' prefixes. Residual `add_bound`: block changes dx_l, pairs (l, l'): ~ per-block hats x max(l,l')
(CONJECTURE). `mul_delta`/`gain_delta`: three terms over one op (dimension as 3(c)). Adam's dw nests as in 1(c).
### (d) Class
Finite-dim Gaussian cross moments at fixed (k,B,P,L); the uniform-in-m sign family is not finite-dimensional.
### (e) Data dependence
Through correlation between changes of different inputs/factors/blocks: input Gram, chi_b, and for sums over copies the
pairwise sample couplings (x_b . x_b', chi_b chi_b'). Identical or antialigned samples are the ties (A:2137-8).
### (f) Theorem-chase status (QUOTED)
REF:98: "`NONCANCELLING_CHANGE_TERMS` | pairwise nonnegative correlation, so each term attained (`noncancel_sum`) | a sign:
not given | **Not discharged.** The replacement 'sum's leading coefficient != 0' is not 'now proved': it needs D2, and holds
only at a fixed number of terms. `noncancel_sum` serves residual stacks (K = depth) and sums over copies (batch), where it
fails". RES:271-274: "a sign premise, **not proved**. ... can be **replaced** by the weaker, now proved, premise 'the sum's
leading coefficient is != 0 on the component'". The referee overrules "now proved" (REF:98, REF:145).

## Cross-cutting observations

1. Premises 1, 2, 4 are, at fixed (k,B,P,L), one finite TP limit scalar (or small array) to be excluded from 0 or compared
   with another: directly enclosable. Premise 3's fixed-scalar part is near-vacuous; its content is a uniform constant that
   no single computation certifies.
2. Best fit to "certify the user's constants": 1 (nonvanishing of one scalar, with a known sign-flip example at one constant)
   and 4 (sign pattern / one scalar). For 2 and 3 a computation certifies only the base build (B0, P0, L0, c0); B and L
   transfer needs a recomputation at the target (higher dimension) or a separate argument.
3. CONJECTURE: "computed at k <= 3" closes steps <= 3. The engine's exponents are claimed for the whole run (premise 1 "stays",
   momentum in 4). The Lean sign argument for odd or one-signed phi is the only all-step handle today.
4. Curse of dimension: nesting via OuterNonlin (tp4b.md:109, QUOTED) grows with k for Adam/sign; hats grow ~linearly in B P;
   L at least linearly. Relative eps > 0 needed for smoothness.

## Summary table

| premise | quantity (TP limit, fixed k) | finite-dim fixed-k part | non-finite parts (uniformity / sign / k(n)) | dimension growth | data dependence |
|---|---|---|---|---|---|
| READOUT_COHERENCE(_GENERIC) | K(c) = E[zeta (phi(h') - phi(h))], zeta = readout-weight Z, h' step-moved | one scalar K(c) != 0 (Lean AboveP follows from K != 0 under CvP; sign only a proof device); flips at isolated c (1+logsigmoid, k=2) | "stays": steps >= 2, batch, reuse, residual depth, finite-n rate | ~3 hats/hidden layer (MLP); ~B P (steps+1) uses in general; Adam: nested OuterNonlin | input norm / Gram, chi = l'(f0,y) != 0 |
| SUMMED_BACKWARD_NONCANCELLATION | R(S) = E[(sum_s(Zhat_s+Zdot_s))^2] / E[(sum_s Zhat_s)^2] in [c,C] | R(S) finite scalar at fixed S, nonzero check | c, C independent of S = batch x positions x uses; training-scale g; B transfer | hats ~ abs(S) x steps; Zdot nested derivatives; abs(S)^2 cross moments | Gram of activations, chi_b, sequence structure; identical samples cohere |
| PRODUCT_CHANGE_MOMENTS | r_T = E[T^2] / (E[da^2] E[b^2]), T in {da b, a db, da db} | one finite scalar; > 0 iff T != 0 a.s. (near-vacuous at a point) | constants uniform in L, c, B, k; gates (r -> 0) | prefix hats ~ B P layers steps | joint law of factors; chi via da |
| NONCANCELLING_CHANGE_TERMS | M_ij = E[T_i T_j] >= 0, or E[(sum T)^2] >= c max E[T_i^2] | m x m array at fixed m, decidable by enclosure | m = depth L, batch copies, positions: m^2 signs, uniform in m; signs flip at constants | pair-prefix hats; Adam nests | Gram, chi_b chi_b', ties between anticorrelated samples/blocks |
