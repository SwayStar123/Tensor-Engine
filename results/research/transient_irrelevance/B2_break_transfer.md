# B2: breaking candidate 2 ("transients are irrelevant to width transfer")

Read-only, nothing run; every order below derived by hand. Sources: `docs/papers/tp4b.md`, `references/papers/{tp4,tp4b,tp5}` TeX,
`results/research/onset_open_problems/RESULT.md` §2 (RES), `results/audits/onset_referee_{A,B}.md`, spec v3 §0/task 6,
`tensor_engine/onset.py`, `solve.py` (`eps_readings`, `_peak_sized_steps`), `assumptions.py`. Paper anchors are file:line (exact
text is there; one load-bearing quote only, per the copyright rule): TP4b.tex:200 "training time to be constant, and take only
the width to infinity" (T, L, batch fixed; only n grows).

## 0. Verdict

Candidate 2 is **false as stated** and **true on a precise, checkable sub-class**. Three independent breaks:

1. (existence) the limit at fixed T exists iff NO step <= T over-steps, not only the fixed point. SGD-linear steps and
   gradient-degree < 0 steps can over-step at a transient step; no step-independent lr/eps repairs this without creating (2).
2. (maximality) the Tensor Programs (TP) limit is the **LLN closure** of the init-seeded quantities. A quantity whose only
   seed is n^{-1/2}-sized (an n-sum of independent products: CLT) is **exactly zero in the limit at every fixed T** unless a
   Theta(1) LLN term feeds it. Genuine nets (ReZero / scalar-gate residual branch + trainable readout; frozen-head adapters)
   have the intended feature-learning direction dead at every fixed T although the loss limit exists. The engine's
   structural-zero analysis (`onset`: "a sum of structurally nonzero terms is nonzero") cannot see this; only the unaligned
   bracket (`Orders.lower`, init-scale coherence) and `TRAINED_ALIGNMENT` do.
3. (determinism) with selection maps or scale-invariant steps seeded by CLT noise the limit exists only in law (random
   environment); the HP optimum is then per-seed.

What candidate 2 gets right: for finite-K structural onsets (a chain of exact zeros, RES Thm O12.4 finite K) and CLT rates, the
transient changes only T < K and O(n^{-1/2}) constants. And for degree-0 optimizers (Adam, sign, Lion, Muon at undamped eps) the
step itself can never over-step (bounded update), so existence reduces to steady stability.

## 1. Three notions (kept apart throughout)

- (E) EXISTS: L_T^n converges as n -> inf at fixed T. Master Theorem route (TP4b Ch.4; hypotheses H_MT: pseudo-Lipschitz maps,
  Gaussian init, fixed T/L/batch, damped update functions Lipschitz) gives it iff every limit quantity at every step <= T is
  O(1) ("stable during training", TP4b.tex:1485-1495; the unstable case is "training blows up", TP4b.tex:1380).
- (N) NONTRIVIAL in every group: the limit moves each maximal-update direction at its steady order. TP's "trivial" is defined
  over **every** training routine and the function (TP4b.tex:1567-1568, TP4.tex:704-712): a single dead direction is not
  "trivial" in TP's sense, so TP's nontriviality theorem does not protect (N). TP4.tex:997 footnote even says feature learning
  can coexist with a trivial parametrization; the notions are independent.
- (R) RATE: |L_T^n - L_T^inf| constants, ln n delays, onset windows c n^{L_i} <= T_i <= N C n^{L_i} ln n (RES Thm O12.2).
- Transfer in TP5's sense (TP5.tex:1020: the optimal HP "converges as width goes to infinity, i.e. stays approximately optimal")
  needs (E) uniformly in the HP on a compact set, and is *about the limit object*; (N) decides whether that object is the
  intended one. Super Consistency (docs/papers/super_consistency.md §0, claim (ii)) is a statement about (R): "does not accumulate
  finite-size effects over time"; the paper does not prove it at finite time (md line 11).

Order of limits: candidate 2 is lim_n at fixed T. The engine's coefficients are fixed-point (steady) objects: the right
object is T >= T_onset(n), i.e. lim_T lim_n vs lim_n lim_T differ exactly when some T_i^n -> inf (class (b) below).

## 2. Three lemmas (hand proofs)

**L1 (LLN closure).** In the limit program a coordinate is nonzero at step t iff it has a Theta(1) generating term from limit
quantities of steps < t. Seeds of order n^{-1/2} (inner products (1/n) sum u_i v_i of tensors sharing no source:
E[Z^u Z^v] = 0) vanish in the limit and never promote, because promotion needs a Theta(1) coefficient that itself is a limit
moment. So the alive set S = smallest set containing the Theta(1) init seeds and closed under limit-nonzero terms. This is
the same phenomenon as RES §3 Z1 ("decoupled read", s-bar == 0 for every t, k; CE-A) and the engine's `GradientScale.INIT`
(init-scale coherence: independent sums read n^{-1/2}) vs `TRAINING` (aligned).

**L2 (degree trade-off).** A step with update ~ lr * g^delta (delta the gradient degree: SGD 1, Adam/sign/Lion/Muon 0 above eps,
falling steps like Shampoo with exponent -1/2: -1). Let the onset step's gradient be g_o = n^{-s} g_trained, s > 0.
- lr sized at the trained gradient: update_o = n^{-s delta} * steady. delta > 0: under-step (delay); delta = 0: exact;
  delta < 0: over-step n^{s|delta|} (unstable).
- lr sized at the onset gradient: delta > 0: the steady step over-steps n^{s delta} (unstable once the gradient has grown);
  delta < 0: steady under-step.
So for delta != 0 **no step-independent lr is both stable and unhindered**; delta = 0 is immune (only eps can break it, below).
Adam-type with eps: update = g/(|g|+eps) has delta = 0 above and delta = 1 below eps; eps sized at the minimum reading
(`solve.eps_readings`) keeps every onset step above eps (delta = 0), eps sized at the trained gradient puts onset steps in the
delta = 1 regime (damped).

**L3 (bounded step).** For a degree-0 transform |Q| <= C(beta1, beta2) (bias-corrected Adam: <= (1-beta1)/sqrt(1-beta2) up to
constants; sign: 1; Lion: 1; Muon: unit spectral norm), so every parameter update is <= C lr at every step regardless of the
gradient history. Forward amplification of such updates at any step is at most the fully-coherent (LLN) value that the engine's
steady alignment already assumes. Hence (E) for degree-0 optimizers reduces to steady stability **provided the steady rule
assumes full coherence**; where a steady rule is a partial-alignment stated assumption (alignment "is a stated assumption"),
a transient with more alignment (e.g. same-batch memorisation at step 1) can exceed it. Hand sketch at exponent level, not a
rigorous bound with constants.

## 3. Counterexamples

Common network **N1 (ReZero / scalar-gate residual block, genuine).** x0 = E xi, E in R^{n x d} Gaussian, xi in R^d fixed dim
(inputs, N samples; nonlinear target y = psi(xi), not linear in xi). F = V phi(U x0), U, V in R^{n x n} N(0, 1/n). Stream
h = x0 + g F, g a **scalar**, g_0 = 0. Readout f = w.h, w in R^n. MSE loss. muP exponents: w_0 ~ N(0, n^{-2}) (or exactly 0,
TP5.tex:1301-1318 recommends zero output init), SGD lr_w = n^{-1} (kappa/n), lr_g = n^0 (steady gradient of g is Theta(1):
(f-y) w.F with w aligned to F), U, V muP. This is what the engine's fixed-point rules give.

Scalars: c_t = w_t.x0 (skip path, needs only linear-in-xi targets, so (y-f) persists Theta(1)), a_t = w_t.F, b_t = g_t,
f_t = c_t + b_t a_t. Dot products: x0.F = sqrt(n) rho (rho = Theta(1), mean 0 over V: Gaussian in law), F.F = n q.
Updates (SGD): a_{t+1} = a_t + kappa (y-f_t)(n^{-1/2} rho + b_t q); b_{t+1} = b_t + eta (y-f_t) a_t (eta = lr_g).
Seeds: a_0 = w_0.F = n^{-1} sqrt(n) = n^{-1/2} (or 0), b_0 = 0. Steady (aligned) state: a = Theta(g), grad_g = Theta(1).

### W-B1 (class b, genuine, SGD): lost direction at every fixed T
Step orders (g := gate gradient): step 1: grad_w Theta(1), update_w n^{-1}, c_1 = Theta(1) (alive); grad_g = (f_0-y) a_0 =
Theta(n^{-1/2}) (steady: Theta(1)); update_g = lr_g n^{-1/2}, so b_1 = Theta(n^{-1/2}); a_1 = O(n^{-1/2}) (rho term).
Step t: a_t, b_t = n^{-1/2} Theta(mu^t) with mu = 1 + (y-f) sqrt(kappa q eta) (eigenvalue of [[1, kappa q y],[eta y, 1]]).
Hence T_i = (1/2) ln n / ln mu + O(1). Limit program (n = inf): a_0 = <w~_0|F> = E[Z^w Z^F] = 0, b_0 = 0, <x0|F> = 0, so
a_t = b_t = 0 **for all t** (exact fixed point of the limit recursion); V, U get gradient propto g = 0 and never move. L_T^inf
= (loss of the network without the branch), for every T. Stable (all orders <= 0), (E) holds, loss limit is width independent,
but (N) fails: the branch, the only route to the nonlinear part of y, is dead for every fixed T (and for T -> inf after n -> inf).
Finite n escapes at ~ (1/2) ln n / ln mu steps (a seed Gaussian sqrt(n) a_0 ~ N(0, .), so the delay is random of O(1) spread).
Escape requires the residual (y-f) along the gate direction to persist (sum_t (y-f_t) = inf in the loop); if the skip path
interpolated everything the factor prod (1+r(y-f_t)) is bounded and the gate never matters, harmless.
Engine reading: `Orders.lower` (unaligned, n^{-1/2} gradient) has update order -1/2 at every step: `first` = None ("a deficit
that closes only after a number of steps growing with the width"), `TRAINED_ALIGNMENT` stated; matches. The structural onset
(`onset.on`) says "gate gradient nonzero from step 2", which is only an upper reading.
Is the transient irrelevant? No: it decides which limit exists. **Fixable by coefficient: no (SGD).** lr_g = n^{1/2} makes the
seed step Theta(1) (b_1 = y zeta, a_2 = Theta(1)) but the next gradient is Theta(1), so b_3 ~ n^{1/2}: unstable (W-A1). Only an
init change (g_0 = Theta(1), i.e. no longer ReZero) removes it: a_1 = kappa (y-f) g_0 q Theta(1) aligned at step 1.

### W-B1' (same net, Adam): not lost, but random limit (class c-type)
Adam on scalar g, eps sized by the engine at the minimum reading n^{-1/2} (the unaligned-bracket gradient, `eps_readings`):
step 2 update psi(sqrt(n) grad/e) with e = eps base constant, grad = -y a_1 ~ n^{-1/2} zeta: g_1 = lr * psi(Gaussian), Theta(1).
a_2 = lr_w n sum sign-coherent = Theta(1) with the sign of g_1; f_2 = g_1 a_2 even in g_1: positive, random magnitude |psi(zeta)|
(deterministic only as e -> 0, where |psi| -> 1 and the sign is a loss-invariant coin). So (E) holds **in law**: the limit is a
random variable of the init environment (spec v3 `RANDOM_LIMIT_ENVIRONMENT`, (C6) failing), (N) holds. With eps at the trained
gradient (e ~ n^{1/2}): update = lr * a/eps, gain Theta(1)/step, T_i ~ (1/2) ln n / ln(1+lambda): the `EPS_DAMPED_ONSET` loop.
Fixable by coefficient: **yes** (eps at the min reading), at the cost already stated (`EPS_BELOW_TRAINED_GRADIENT`): the base
eps is not the trained-scale one. Randomness of the loss at fixed e > 0 is not removable by any coefficient.

### W-B2 (class b, polynomial delay)
(i) Open loop: freeze w (frozen random head, PEFT/adapter on a frozen backbone). Then a = n^{-1/2} fixed, f = b a,
b_t = b_0 + eta y a t: Theta(1) output needs t ~ n^{1/2}, **no log**; here the *steady* rule also reads a = n^{-1/2}, so the
engine's maximal lr_g = n^{1/2} is correct and no transient mismatch exists (the fixed point itself is small): not a counterexample
to coefficient correctness, only a reminder that (N) is relative to the engine's steady claim.
(ii) lr reduced by a peak: if lr_g carries an extra n^{-sigma} (SGD sizing at a peak P > trained gradient in the same group,
`_peak_sized_steps`; sigma = P - g_trained), growth rate r n^{-sigma/2} per step, T_i = n^{sigma/2} (1/2) ln n / r:
the RES window n^{L_i} ln n with L_i = sigma/2. The limit at every T is the dead branch; practical (T, n) = (1e4, 1e4), sigma = 1:
n^{1/2} = 100 steps: HP optimum drifts with n although the limit exists. **Fixable by coefficient: no**: raising lr_g undoes the
peak guard and re-creates W-A1.

### W-B3 (contrast, alive): vector gates and LoRA
Per-channel gate alpha_i (LayerScale / adaLN-zero; DiT zero final layer, `docs/papers/dit_mup.md`): grad alpha_i = (O^T dy)_i F_i
is an elementwise product, not a sum; O_1 = lr dy (x0)^T gives (O_1^T dy')_i propto x0_i, so Adam steps sign(x0_i F_i) and
O.(alpha F) = sum_i O_i alpha_i F_i = Theta(1) coherent at step 2: LLN-alive. Chain length independent of depth (parallel
residual paths): finite K ~ 3-4, class (d). LoRA B = 0, A random: B_1 = lr dy (A x)^T, A's gradient B_1^T dy' = (Ax) ||dy||^2 lr:
alive at step 2. Zero-init query with W_o = 0: step 2 gradient (v_j - v-bar).v-bar = Theta(d): alive (TP5.tex:1316 "will
generally become nonzero after a gradient step" is correct there because k and v are nonzero random Theta(1) vectors with a
shared-index outer-product gradient). So scalar-vs-vector, trainable-vs-frozen, and shared-source structure decide alive-ness:
no graph-name argument, but a derivable property (which tensors share a random source).
Both-zero products (A = B = 0, g = w = 0 with a vector-gate-free path): exact saddle at every n, `DegenerateInit`: a report,
not a rate; no coefficient (only init) changes it.

### W-A (class a, instability)
W-A1 (SGD, genuine, coefficient-induced): N1 with lr_g sized at the init-scale gradient (`GradientScale.INIT`, stated
`INIT_SIZED_STEP`: "the same lr over-steps the derived update by their ratio once training grows the gradient"): lr_g = n^{1/2}.
b_1 = n^{1/2} y a_0 = y zeta; a_2 = Theta(1); b_3 = b_2 + n^{1/2}(y-f_2) a_2 = Theta(n^{1/2}); f_3 ~ n^{1/2}.
At T = 3 the loss diverges as n -> inf: no limit. Under fixed-point-correct exponents (lr_g = 1) the same net is W-B1 instead.
So (E) vs (N) is decided entirely by a transient reading: the L2 trade-off in the flesh.
W-A2 (falling step, genuine optimizer): `SHAMPOO2` (Kronecker(1/2,1/2), degree -1) on attention W_q, init gradient n^{-3/2} below
the training gradient n^{-1} (`tests/test_damping.py:287-302`), derived at INIT, `every = 10` (referee B O10(b), UNSOUND in
#670: with a stale root update ~ eps^{-1} g_train = n^2 per unit lr, the engine reads n^{3/2}): over-step by n^{1/2} at steps 2..10.
With eps raised to the trained scale the cap is 1 (`falling_step_cap`, k >= -d) but onset steps under-step (damped): L2 again.
Fixable by coefficient: **only trading W-A for W-B**; for SGD and any delta != 0 optimizer there is no step-independent coefficient
that is both stable and maximal at an order-mismatched transient (L2). For delta = 0 the issue does not arise (L3).
W-A3 (degree 0): none found. I found **no natural SGD network** whose transient gradient order exceeds the trained one when
the fixed-point exponents already include the init (readout init b = 1/2 changes the steady readout to n^{-1/2}); abstract
instances exist (RES CX1 uncapped majorant; T2a E-systems). Treat (a) as a statement about coefficient sizing choices
(peak/INIT sizing) and delta < 0 optimizers, not about generic nets.

### W-C (class c, branch decided by a transient or by noise)
C1 exact tie: top-1 MoE, zero router, identical (upcycled) experts, index tie-break: experts k.. get no tokens and no
gradient for every n and T: dense limit forever. Engine: `DegenerateInit` ("every position ties"). No lr/eps/init-exponent
changes it (only a nonzero router / noise: an init).
C2 routing is not pseudo-Lipschitz, so H_MT fails. Router logits r.x with fan-in init are Theta(1) random scalars; the top-k
pattern is a function of iid draws; exchangeability makes the loss law, not the loss, deterministic. With a finite batch the loss
at T converges at best in law. A transient wrongly sized router lr (too small) freezes routing at the init draw; a maximal lr
re-decides it from step 1. Transient decides *which* random branch, never concentrates it: fixable by coefficient: **no**
(property of discrete selection + init).
C3 sign decided at step 1: W-B1' (Adam) picks sign(g_1) from the sign of a CLT fluctuation; harmless when the loss is even in g
(f = g a). Harmful if followed by a non-odd map (SiLU/ReLU gate of the product): sign(g_1) = - then kills the path with
probability 1/2 at every n: limit loss a two-point mixture. Coefficient: **no** (the decision uses a CLT-scale quantity the
rules cannot size); only a deterministic init (g_0 > 0 Theta(1)) or a symmetric loss.

### W-D (class d, constants only; candidate 2 holds)
D1 zero readout + hidden layers: hidden gradient exactly 0 at step 1, steady from step 2: K = 2.
D2 adaLN-zero/DiT: O moves step 1, alpha and W_ada step 2, branch (U, V) step 3, branch output changes step 4: K = O(1),
independent of depth (the residual stream gives parallel gate paths). The limit at T >= K is the intended one; T < K degenerate,
for every n.
D3 RES Thm O12.4 finite gate sets: x_{k+1} = x_k + x_k^2 + c1 n^{-1} 1[k=0] + c2 n^{-1/2} 1[k=5]: k-bar = 6, d' = 1/2: onset exponent
1/2, not 1 ("|K| steps") and not 3 (no recompute): constants in T, an exponent in n; still a **limit-changing** transient if the
resulting T_i grows with n (here n^{1/2} ln n): this one is class (b), not (d).
D4 CLT rates: finite-n corrections n^{-1/2} (matrix-vector sums n^{-1/4} for sign/Lion/H_eps, RES/REF-B CE1: scalar sums
n^{-1/2} log n): (R) only.

## 4. The corrected statement (what candidate 2 should say)

Setting: a TP-representable network class (H_MT), step-independent exponents Pi, fixed T, fixed finite batch sequence (or
finite-support batch law).

**Theorem (conditional; hand proof from the Master Theorem and L1-L3).**
(E) [existence] If (S_T): every limit quantity (activations, their changes, update-induced output changes, readout) is O(1)
at **every** step t <= T under Pi, and H_MT holds, then L_T^n converges (a.s. if the init-environment is non-random, in law
otherwise). (S_T) is necessary for generic networks (an O(n^s) quantity that feeds the loss does not cancel). [N: W-A1, W-A2]
(N) [intended limit] Let I_max be the engine's maximal-update directions (the fixed-point alignment). L_T^inf equals the
intended limit for all T >= K iff each i in I_max lies in the LLN-closure alive set S_K and reaches its steady order within K
steps independent of n (equivalently the unaligned recurrence `Orders.lower` reaches the aligned fixed point at a fixed step:
`Orders.first` is not None for both brackets). [N: W-B1, W-B2(ii), W-C1; both brackets]
(H) [HP transfer] if (S_T) holds uniformly over a compact HP set and L_T^inf is continuous in HP with a unique minimiser,
the minimiser of L_T^n converges to that of L_T^inf. If (N) fails the minimiser converges to the dead-direction optimum, not the
intended one. Uniformity is part of the hypothesis: edges of the HP range can leave (S_T) (a lr multiple that over-steps).
(R) |L_T^n - L_T^inf| = O(n^{-1/2}) (log n for scalar sums of Lion/sign/H_eps; n^{-1/4} for matrix-vector sums) when (S_T), (N);
T_i^n in [c n^{L_i}, N C n^{L_i} ln n] (RES Thm O12.2) otherwise, hence a practical T >= max T_i^n(1+) is needed for
the intended limit to describe the run.
(L) [degree-0 reduction] For delta = 0 steps with eps sized at the min reading, (S_T) at transient steps follows from steady
stability (L3), and onset delays come only from LLN-dead seeds (W-B1, no coefficient) or finite K (class d).
Necessity of each hypothesis: S_T (W-A1/A2), N (W-B1/B2), H_MT (W-C2/C3), uniformity in HP (W-A at the edge), non-random limit
for a deterministic value (W-B1' with e > 0).

## 5. Counterexamples ranked by damage

1. **W-B1 / W-B2(ii)** (SGD, scalar gate, trainable readout; frozen-factor variants): limit exists, wrong (dead branch) at every
   fixed T; onset ln n or n^{sigma/2} ln n; invisible to structural-zero analysis; no coefficient fix. Highest: silent, and it
   makes "transfer" transfer to the wrong limit.
2. **W-A1 / W-A2 and L2** (the trade-off): limit nonexistent or dead; for delta != 0 optimizers the engine must pick one failure.
   Damage is "coefficient-determined", but the pair has no good point, so for SGD the engine's `NotMaximal`/peak outputs are
   reports of an architecture property, not decisions.
3. **W-C3 / W-C1** (non-odd branch after a CLT-decided sign; exact ties): branch (mixture or dense) independent of every
   coefficient. Lower frequency (needs a non-symmetric map or a tie).
4. **W-B1'** (Adam gate, eps at min reading): random loss limit, deterministic as e -> 0; mild: exponents right.
5. **ε-damped loop** (eps at the trained gradient): ln n delay; engine already refuses to size there (min-reading rule);
   `EPS_DAMPED_ONSET`'s sentence is **correct for the limit** ("stays damped at every fixed step") and misleading only for (R).
   It is also **incomplete**: a loop can stay at zero without damping (W-B1 is undamped, delta = 1, eps absent).
6. **W-D** constants: harmless.

## 6. Can a coefficient (step-independent) fix it?

| Case | Property of | Coefficient that helps | Cost / residual |
|---|---|---|---|
| W-B1 SGD scalar gate | architecture + init (g_0 = 0, scalar) | none (lr_g up -> W-A1) | init g_0 = Theta(1) leaves ReZero |
| W-B1' Adam same net | init + sign of CLT seed | eps at min reading (engine does it) | random limit for e > 0; `EPS_BELOW_TRAINED_GRADIENT` |
| W-B2(ii) lr reduced by peak | optimizer sizing | raise lr (undo guard) | re-creates W-A |
| W-A1 INIT-sized SGD | coefficient choice | size at the trained gradient | then W-B1 |
| W-A2 degree -1 step | optimizer degree | eps at trained scale | onset under-step (damped) |
| eps-damped loop (Adam) | coefficient choice | eps at the min reading | base-eps transfer statement |
| W-C1 exact tie | init + tie-break rule | none | init only |
| W-C2 selection | discrete map | none | law-level determinism |
| W-C3 sign x non-odd map | init noise + map | none | init only |
| W-D finite K | graph structure | irrelevant | report K or nothing |

Reading for the project: a **coefficient decision** exists only where delta = 0 and the question is eps (min-reading rule,
which `solve.eps_readings` already implements; `_peak_sized_steps` and `Overstep` implement the SGD side of L2). Everything
else (LLN-dead seeds, ties, selection, finite chains) is a **report** about architecture + init, to be stated, not tuned.

## 7. Engine implications (checks, not edits)

- `onset.py` docstring "a sum of structurally nonzero terms is nonzero" is the point where LLN-dead seeds leak: a gradient that
  is an n-sum of products of independent-source tensors is structurally nonzero and LLN-zero. The unaligned bracket carries the
  n^{-1/2} order; what is missing is the *consequence*: the limit stays dead at every T (exponent recurrence cannot see the
  Theta(ln n) loop; `Orders.first` None is the correct output). A certified "dead at every fixed T" needs the alive-set closure
  of L1 (a finite check: tensors sharing no source, gain Theta(1) only through alive terms), which would upgrade `TRAINED_ALIGNMENT`
  (attainment unknown) to "attained at no fixed T" for exactly the W-B1 class.
- `EPS_DAMPED_ONSET`: keep; add that an undamped delta = 1 loop can also be dead (W-B1).
- The clean separator for scalar vs vector gates is the **reduction** of the gradient (sum over width vs elementwise), which the
  graph exposes: this is derivable, no role names (consistent with the fully-general rule).

## 8. Unverified / hand-only

W-B1's ln n delay is linearised (seed + exponential), saturation by RES O12.2; the Master Theorem application (scalar gate,
trained readout) is by inspection of the limit recursion a_t = kappa sum (y-f_s) b_s q, b_t = eta sum (y-f_s) a_s, which has
(0, 0) as an exact fixed point when <w~_0|F> = <x0|F> = 0 (independent Gaussian V, U, w_0). The Adam random-limit claim needs
psi Lipschitz (e > 0). Random-limit statement for selection (C2) rests on non-Lipschitz maps being outside H_MT. L3 is an
exponent-level argument, not a constant-level bound. No engine file or number was run.
