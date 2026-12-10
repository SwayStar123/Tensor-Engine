# P2b: transients and width transfer (independent prover)

Read-only; nothing run; all mathematics by hand. Written BEFORE reading B1/B2; section 7 checks it against both.
Paper anchors are file:line (one exact quote, per the copyright rule): TP4b.tex:200 "training time to be constant, and take
only the width to infinity" (T, L, batch fixed; only n grows). Other anchors: TP5.tex:1020 (definition of zero-shot transfer: the
optimal HP converges as width grows), TP4b.tex:1485-1495 (stable during training: Delta h, Delta x, Delta f = O(1) for any
time t), TP4b.tex:1380 (unstable = "training blows up"; trivial = stuck at init), TP5.tex:2570 (a parameter fixed at its
initialization in the limit has a useless learning rate), TP5.tex:1301-1319 (zero-init of readout/query removes the initial-GP
mismatch of the proxy), docs/papers/tp4.md:251 (feature learning forces f_0 -> 0), docs/papers/tp3.md:179 (vanishing-moment
set in the Master Theorem proof), docs/papers/infinite_depth_dynamics.md:100 + 6_proofs.tex:2697 (the one-update mechanism
"extends to any fixed training horizon"), super_consistency.tex:655 (loss curves depart later in training; early dynamics
consistent).

## 0. Verdict (one paragraph)

Transient analysis is relevant to width transfer in exactly three ways and irrelevant in a fourth. **Relevant:** (E) a step
<= T that over-steps (some limit-scale quantity of order n^{s}, s > 0, feeding the loss) destroys the limit (blow-up) or, when
absorbed by a bounded op downstream (normaliser, softmax), kills the offending group's constant (an erased init, then frozen);
(N) a direction whose Theta(1) seed is absent from the limit recursion is dead at EVERY fixed T (its onset time grows with n),
so its constants are unidentifiable and "transfer" lands on the wrong (restricted) limit; (B) CLT-decided signs, exact ties and
selections make the limit a law or a branch, not a number. **Irrelevant:** onsets that the limit recursion itself completes in
K <= |state| steps (independent of n and c), CLT rates n^{-1/2}, ln n / H^{1/2} constants at fixed betas: they change the finite-T
value of L_inf and finite-width constants, never the existence or the transferability of the optimum. Key structural fact
(Thm 1): in the limit every direction is alive from a finite step or dead forever; an onset time that grows with n (ln n,
n^sigma) occurs iff the limit recursion is dead there. Repair by a step-independent coefficient (Thm 4-5): lr / multiplier / wd /
abc-shift NEVER repair (they shift every step's update order alike); epsilon repairs damped (degree-0) loops at the cost of the
eps/g knob; init exponents repair overstep and dead seeds only for parameters whose init is free and not architectural, and
trade against randomness. So transients are NOT only a reporting matter: the SGD lr peak and the Adam eps minimum reading are
coefficient decisions; deadness, ties, selection and finite chains are reports about architecture + init.

## 1. Setting and definitions

Network class [S] H_MT: Tensor Programs (TP) with pseudo-Lipschitz maps, Gaussian init, fixed T, fixed finite batch sequence
(or finite-support law), update functions Lipschitz (eps > 0 where a transform divides). n -> inf, T = Theta(1) (TP4b.tex:200).
Order: |q| ~ n^{o(q)}. Transfer (TP5.tex:1020): argmin_c L_n(T,c) converges as n grows.

* State S: the finitely many recurrent limit quantities per step (parameter groups, tensors, scalars). The TP limit recursion R
  evolves their limit moments (Master Theorem: tp3.md:179, tp4.md:299). Alive set A_t: quantities with a Theta(1) limit
  moment at step t.
* Lemma 1 (alive closure; also B2 L1; re-derived). A quantity is alive at t iff a Theta(1) LIMIT-moment term feeds it. A sum
  over n coordinates of products of independent-source tensors is O(n^{-1/2}) (mean zero), i.e. in the vanishing-moment set
  (tp3.md:179), so it contributes 0 to R. Aligned sums (a coordinatewise product of two tensors that share a source, or an
  update that is the outer product of the gradient with the input) are Theta(n) before the 1/n: LLN, contribute Theta(1).
  Exponent form: the aligned recurrence is an UPPER reading of o(q); the unaligned (init-scale) recurrence a lower one; alive
  needs the Theta(1) moment actually nonzero (generic c: a proper analytic set of c where it cancels, RES O1: positive-mass
  zero events exist for token data, so "generic" is per pattern).
* Lemma 2 (monotone, finite). For generic c, A_t is nondecreasing (liveness only grows: onset.py `update`) and S is finite, so
  A_t stabilises at K_inf <= |S| x (batch period), a structural number independent of n, T and c.

## 2. Theorem 1 (finite or never) [S: H_MT, generic c]

For each state variable q exactly one holds: (F) q in A_K, K <= K_inf: its finite-n onset time T_q(n) = O(1) with probability
-> 1; (D) q is dead: for every fixed T, q_T(n) -> 0 in probability and T_q(n) -> inf.
Proof. Master Theorem gives q_t(n) -> limit at each fixed t, finitely many t <= T. A limit that is 0 for all t forces
T_q(n) -> inf (crossing a fixed threshold eps_0 at fixed T has probability -> 0); a limit nonzero at some t forces crossing by
t. Lemma 2 bounds the first such t. QED.
Corollaries. (a) Every onset time growing with n (RES Thm O12.2: c n^{L_i} <= T_i <= N C n^{L_i} ln n; ln n loops; the O12.4
chain x_{k+1} = x_k + x_k^2 + c1 n^-1 1[k=0] + c2 n^{-1/2} 1[k=5], whose limit is the zero solution) is a DEAD quantity of the limit.
The O12 windows are rate information about dead directions, not about a transient to a live fixed point. (b) Finite structural
onsets (zero readout then hidden: K = 2; adaLN-zero: K ~ 3-4; LoRA B = 0: K = 2) are (F). (c) Order of limits: dead directions
come alive only at T >~ n^{L_i}: lim_T lim_n and lim_n lim_T differ exactly on (D); the engine's fixed point is lim_T.

## 3. Theorem 2 (existence) [S: H_MT; (S_T)]

(S_T): every limit-scale quantity (activations, their changes, update-induced output changes, readout) is O(1) at every step
t <= T (TP4b.tex:1485-1495 asks this for all t). Then L_n(T,c) converges (a.s. if the init environment is deterministic, else
in law). [N] (S_T) is necessary for generic networks: if a coherent (all terms same sign / no certified cancellation) generating
term makes a loss-feeding quantity n^{s}, s > 0, at some step <= T, L_n -> inf. Saturating consequence: if the path to the loss
passes a bounded op (RMSNorm, softmax, tanh) a blow-up is absorbed: the limit exists but is degenerate (hard selection; the
upstream group's pre-step state erased), and every base constant of the overstepping group is flat in the limit (Thm 3(ii)).
Proof sketch: TP4b's stability notion plus the Master Theorem for stable programs; necessity by the coherent lower bound
(no cancellation by assumption).

## 4. Theorem 3 (what a transient changes) [S: H_MT, (S_T) uniformly on a compact C of base constants]

Let L_inf(T,.) be the loss of R. (i) L_n(T,.) -> L_inf(T,.) locally uniformly on C [S: continuity of the limit map in c], so if
L_inf has a unique minimiser c*, argmin L_n -> c* (TP5.tex:1020). The transient enters L_inf only through the finite-step
structure of R (a layer starting at step 2 instead of 1): a different function, the same transferability. (ii) If a parameter
group stays at its initial value in R for all t (dead, or erased-then-frozen), L_inf is constant in that group's lr constant:
unidentifiable; the finite-n argmin is set by lower-order terms and drifts with n (TP5.tex:2570 is the paper's statement for
non-maximally updated parameters; here the cause is a transient seed, not the exponent). (iii) If every direction is (F) and
(S_T) holds, then L_n - L_inf has contributions only from the o(1) transient quantities: O(n^{-min d}) when the loss is a
pseudo-Lipschitz function of the state at fixed T. CONJECTURE: TP papers prove convergence, not rates; a rate needs the
quantitative Master Theorem (the n^{-1/2} CLT scale is the expected floor). Super-consistency (tex:655) is exactly this:
early loss/sharpness consistent, finite-size effects accumulate later: (R), not (E).
Where finite-n and limit disagree in practice: T <~ n^{L_i} ln n for dead i (n = 4096, L = 1/2: ~ 64 ln n steps: negligible
against 1e4 steps; L = 1: not).

## 5. Classification of limit-changing transients (the three questions)

| class | mechanism | limit | transfer |
|---|---|---|---|
| E1 blow-up | (S_T) fails at a step <= T (SGD corner, falling step with stale memory, INIT-sized lr) | none (L_n -> inf) | none; optimum drifts as c n^{-s} |
| E2 absorbed overstep | (S_T) fails upstream of a normaliser | exists, group erased then frozen | constant dead (flat), nonidentifiable |
| N lost direction | gain at the frozen state has a Theta(1)-seed-free loop: LLN-dead seeds, or damped (eps > g) loops | restricted network at every fixed T | exists, wrong; dead constants unidentifiable |
| B random | CLT-sign decides (Adam on a scalar gate, token ties), seed O(1) Gaussian | in law | expected loss transfers; per run no, unless a symmetry makes L even |
| B selection | exact tie (margin 0), top-k not pseudo-Lipschitz | branch fixed by tie-break or law | width-independent given the rule; not by c |
| R rate | everything else: finite K, CLT, ln n / H^{1/2} at fixed betas, critical-c null set | exists, intended | transfers; constants |

Degree-0 facts (proved). Let a transform be homogeneous of degree gamma in the gradient above eps: SGD 1, Adam / sign / Lion /
Muon 0, Shampoo-type -1. (a) gamma = 0 with beta2 > 0 (or beta1 = 0): Cauchy-Schwarz with weights a_s = (1-beta1)beta1^{k-s},
b_s = (1-beta2)beta2^{k-s}: |m_hat| <= (sum a_s^2/b_s)^{1/2} v_hat^{1/2}, and at fixed T every b_s >= (1-beta2)beta2^T > 0, so
|update_k| <= C(T,beta) lr per entry at every gradient history. Hence no gradient-size overstep exists at fixed T. [N]: beta2 = 0
< beta1 (spike then quiet gradient: update ~ g_{k-1}/g_k, an n^a order, B1 variant). B1's C4 (beta2 < beta1^2) needs j* ~ a ln n/
ln(1/sqrt(beta2)) steps to reach n^{theta a}: at fixed T it is a constant (b1/sqrt(b2))^T, class R. (b) Forward amplification of
a bounded update is at most the fully aligned (LLN) value: |sum_j dW_ij x_j| <= lr C sum_j |x_j|; so for degree 0 (S_T) at
transient steps follows from steady stability PROVIDED every forward rule is monotone in its inputs' orders or bounded (a
divisor of a quantity smaller than steady breaks it, B1 L3). (c) gamma > 0: the step exceeds the steady one iff o(g_k) > o(g_*)
at some k. (d) gamma < 0: the step exceeds the cap when the preconditioner memory is unmatched (stale root) or eps is below
the sizing gradient.

## 6. Repairability (Theorems 4 and 5)

**Theorem 4 (lr / multiplier / wd / abc cannot repair) [S: update = eta m Q(g), Q homogeneous of degree gamma != 0].** Let
u_k = o(eta m) + gamma o(g_k). Any step-independent change delta of o(eta m), including every abc-shift (SGD: a+theta, b-theta,
c-2theta, which preserves the whole trajectory, tp4.md:420), changes every u_k by delta. Hence u_peak - u_* = gamma(P - o(g_*)),
P = max_k o(g_k) over the reachable states, is invariant. For SGD maximal-and-stable (u_* = u_max and u_peak <= u_max) holds iff
P = o(g_*); otherwise lr must be sized at P and the steady step is submaximal by P - o(g_*): this is the engine's
`peak_gradients` and is a COEFFICIENT decision made by a transient. Weight decay: at fixed T the decay is (1 - eta lambda)^T;
unless eta lambda = Theta(1) (which changes the equilibrium, not the transient) it is 1 + o(1) and cannot move P.
CONJECTURE (not proved): with rotational equilibrium the relative step is fixed by wd and the steady point alone.
P is a max over reachable CORNERS, not over {init, steady} (B1 C2): gradient orders are mixed-monotone (a divisor lowers,
numerators raise), extrema of a piecewise-linear function of the state box [init, steady]^S sit at vertices; a vertex is
reachable when a downstream tensor is steady while an upstream divisor is still at init, which structural onset delay
(zero-init chains, alignment delay) creates.

**Theorem 5 (repairs that exist) [S: H_MT].**
(R-eps) Degree-0 with eps: update = Q(g)/(1 + eps/|g|)-type. A step with |g_k| << eps is damped by g_k/eps -> 0 in the limit.
If the damped steps form the only route to a quantity (closed loop), the quantity is dead at every fixed T (the
`EPS_DAMPED_ONSET` sentence is right for the limit). Taking eps below the smallest reading over the run (the engine's
`solve.eps_readings`) undamps every step, leaves the maximal fixed point (eps below the steady gradient: update -> Q(g)) and
is stable for all T; cost: the steady eps/g = O(1) knob is lost (`EPS_BELOW_TRAINED_GRADIENT`). Also degree 0 PROMOTES a
CLT seed: with eps << seed gradient n^{-1/2} zeta the update Q(zeta n^{-1/2}) = Q(zeta) is Theta(1) with the sign of a
Gaussian: alive, random (class B). For degree 1 the same seed stays a seed (dead). This is the whole SGD-vs-Adam difference
for gates.
(R-init) Let o_stab(p) be the largest stable init order of parameter p (activations and gradients Theta(1) at init) and s(p) its
steady order. Raising the init order of p to min(o_stab, s) changes no steady order (the steady order is the max of the init
and trained parts) and closes p's box [init, steady]: it removes every mismatch whose cause is p's own gap (a divisor at init, a
gate seed). It cannot repair: gaps of derived quantities (the grown readout), inits pinned by f_0 -> 0 (tp4.md:251, readout),
and architectural zeros (ReZero, adaLN-zero, LoRA B = 0 are zero BY DEFINITION of the model; a nonzero init is a different
model). Cost: a seed at the steady order is an O(1) Gaussian in the limit (class B for selection consumers; TP5.tex:1301-1319
chooses the opposite direction, zero, to kill that randomness). So the two repair directions (raise vs zero) trade E/N against B.
(R-none) Exact saddles (two consecutive zero factors, LoRA A = B = 0) and exact ties: no exponent changes them, only a
symmetry-breaking init (`DegenerateInit`).
(R-optimizer) Stale-root falling steps: refresh every step (matched memory); not an exponent.

## 7. Worked examples (genuine)

**ReZero / scalar gate, SGD (dead).** h = x0 + g F, g scalar, g_0 = 0, F = V phi(U x0) with V,U ~ N(0,1/n), readout w trained,
w_0 ~ n^-1 (or 0). a_t = <w_t, F>, b_t = g_t. Limit moments: a_0 = E[Z^w Z^F] = 0 (independent sources), <x0,F> -> 0, b_0 = 0. The
limit recursion a_{t+1} = a_t + kappa sum_s (y-f_s)(<x0,F> + b_s q), b_{t+1} = b_t + eta sum (y-f_s) a_s has the exact fixed
point (0,0): dead at every fixed T. Finite n: seed n^{-1/2}, growth mu^t, T_i = (1/2) ln n / ln mu (class N, Thm 1). lr_g up to
n^{1/2} makes the seed step Theta(1) but the next gradient is Theta(1): b_3 ~ n^{1/2}, class E1 (Thm 4: lr cannot repair).
Repair: g_0 = Theta(1) (init, leaves ReZero).
**Same net, Adam.** g_1 = -lr sign(grad_g) with grad_g = (f-y) a_0 ~ n^{-1/2} zeta: alive, random sign. f_2 = g_1 a_2 is even in
g_1 (a_2 carries g_1's sign through the coherent term): deterministic loss, the sign is a gauge. Harmful only if a non-odd map
follows: then a two-point mixture (class B). With eps at the trained gradient (n^{1/2} above the seed gradient) the loop is
damped: dead (class N), repaired by eps at the minimum reading.
**Zero-init readout (TP5.tex:1301-1319).** V_0 = 0: hidden gradient exactly 0 at step 1; V_1 = -eta chi x_0 aligned,
Theta(1); hidden moves from step 2 at full order: K = 2 (class R). Random V_0 (variance n^-2) contributes the Gaussian
Z^{V_0} to dx at the same order as Delta V (dx_0 = Theta(1/n), tp4.md:368), so the two limits DIFFER (limit change) and both
transfer; the finite-width difference is the initial GP of variance Theta(1/n) (O(n^{-1/2}): TP5's rate reason).
**adaLN-zero / vector gate / LayerScale.** grad alpha_i = (O^T dy)_i F_i: elementwise, LLN-coherent after O_1 = lr dy x0^T:
alpha_i = -lr sign(x0_i F_i) coherent, branch output Theta(1) at step 2-3, K ~ 3-4 independent of depth (parallel residual
paths): class R. The scalar gate is dead under SGD only because its gradient is a SUM over width of independent-source
products; the graph exposes sum vs elementwise (derivable, no role names).
**LoRA B = 0, A random.** B_1 = lr dy (Ax)^T; grad_A = B_1^T dy' = lr ||dy||^2 Ax: alive at step 2 (K = 2, class R). A = B = 0: exact
saddle (R-none).
**MoE router.** Zero router with ties: top-k selection at margin 0 is discontinuous in lr at lr -> 0 at every width
(`Onset.tied`); the first update breaks ties by a limit-scale gradient, so the limit is a deterministic function of the
tie-break rule (class B selection) and width-independent; identical upcycled experts can stay tied forever (R-none). Router init
std n^{-1/2} (scores Theta(1) random): selection is a function of init draws, loss in law (class B). Exponents cannot repair;
only a deterministic init.
**Normalised small-init projection with zero readout, SGD (B1 C2).** W_r (init d^-1) -> RMSNorm -> U (zero). Steps: U moves at
step 1, W_r gradient 0 until step 2, then gradient d^{1/2} (numerator steady, divisor still at init: a corner), update d^{-1/2}
> mu = d^-1: |a| = d^{1/2}, y = a/|a| still Theta(1): class E2: W_r's lr constant dead (relative step d^-1 afterward); safe lr
d^{-3/2} (submaximal at steady) or init W_r at d^{-1/2} (R-init; [CONJECTURE: the engine's d^-1 for this internal projection is
not forced by f_0 -> 0, which constrains only the final readout]). Adam: Delta a = lr d = d^0, no overstep (Thm 4a).

## 8. Check against B2 and B1 (read after sections 1-7)

Agreements. B2: (E) iff (S_T); (N) separate from TP "trivial" (TP4b.tex:1567 is for every routine: I agree and show the
equivalence N <-> not in the alive closure, Thm 1); W-B1 / W-B1' / W-B3 / W-D reproduce my ReZero, vector-gate, zero-readout
cases; L2 = my Thm 4; W-A1 (INIT-sized lr) is a coefficient error giving E1; W-C = class B. B1: C2 (corner) = Thm 4 corner paragraph
and example above; C1 / C3 (falling steps) are the gamma < 0 clauses of section 5; Adam does not overstep (their section 8 =
Thm 4a).
Disagreements and resolutions.
1. B2 L3 / C1*: "degree 0 never over-steps" needs beta2 > 0 and monotone-or-bounded forward rules. Resolved: I carry both as
   hypotheses; beta2 = 0 < beta1 and a divisor are [N] witnesses.
2. B1 C4 (beta2 < beta1^2, n^{0.35} over ~ln n steps) is order-level but off the fixed-T recurrence. Resolved: at fixed T the
   exceedance is a constant (b1/sqrt(b2))^T: class R; it matters only for T >~ ln n (practical!). Reported, not a transfer defect.
3. B1 C5 (critical cancellation, 1/|1+c|): L_inf is singular on a null set of c; transfer unaffected unless the optimum sits
   there; "generic c" is a hypothesis everywhere (Thm 1, Lemma 2).
4. B2 says W-B1 "fixable by coefficient: no". Resolved: no exponent of lr / mult / wd / eps repairs it (SGD); an init exponent
   does (g_0 = Theta(1)) at the price of leaving the architecture; so it is a report unless the user allows a nonzero gate init.
5. B2 W-B2(i) (frozen head: steady rule also small): not a mismatch; Thm 1 says deadness is a limit property, "mismatch" is deadness
   relative to the steady claim. Agreed.
6. B1 says the closed-loop eps-damping dip corner is "suspected, unconstructed". Thm 5 (R-eps): a damped loop stalls iff eps
   exceeds the TRUE gradient at every step of the loop by a width power; the engine's readings are upper bounds, so eps at the
   minimum of both brackets is certified only where a reading is a genuine lower bound. Not refuted; not constructed. Same status.
7. B2 section 4(R) cites n^{-1/4} for matrix-vector sums: I do not re-derive; Thm 3(iii) leaves the rate CONJECTURE.
8. B2 claims scalar-vs-vector gate is the clean separator: agreed (sum over width vs elementwise), and it is exactly Lemma 1's
   aligned/unaligned dichotomy.
9. B1's engine miss on C2 (master `plain` forward) is outside this proof: by Thm 4 the correct peak is the corner max; I do not
   assess the code beyond reading `peak_gradients` / `Overstep`.

## 9. Answers to the question, plainly

* When does a transient mismatch change the limit? Only (E1) overstep at a step <= T; (E2) absorbed overstep; (N) a dead
  direction (equivalently onset time growing with n); (B) random / tie / selection. Otherwise (finite K from the limit's own
  closure, CLT, ln n, constants at fixed betas) only finite-width constants and rates.
* Can a step-independent coefficient repair it and keep the fixed point maximal and stable? lr / multiplier / wd / abc-shift:
  never (Thm 4). eps: yes for damped loops and to promote CLT seeds (degree 0 only), losing the O(1) eps/g knob (Thm 5).
  init exponents: yes for E1/E2/N when the culprit parameter has free, non-architectural init (raise to min(o_stab, steady));
  they trade against class B and leave architectures defined by zero init. Exact saddles, ties, selection: no exponent.
* Hence transients are a coefficient matter in exactly two places (SGD lr peak via corners; eps minimum reading) and
  a reporting matter elsewhere. The one object that decides transfer is the finite limit recursion R: its alive-set closure
  (a finite structural check of shared sources) and its reachable-corner peak; onset TIMES at order level are rate data.
* Gaps (CONJECTURE): quantitative rates (Thm 3(iii)); weight-decay non-repair under rotational equilibrium; completeness of the
  corner maximum for min-envelope rules (B1 C6 open); alive-closure with token-data exact zeros per pattern (RES O1/O8).
