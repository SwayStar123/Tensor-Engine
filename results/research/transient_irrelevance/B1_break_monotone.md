# B1: breaking candidate 1 ("monotone onset")

Read-only, nothing run; every order below is by hand. Code read: master `tensor_engine/onset.py` (`_step_order` 892-905,
`_recurrence` 1179-1277, `Overstep` 1089, `peak_gradients` 1098), `solve.py` (`labelled_eps_readings`, `eps_readings`,
`size_eps`, `_peak_holds_damped`, `_peak_sized_steps`), `calculus.py` (`FALLING_STEP`, `Kronecker`), `assumptions.py`;
PR #670 via `git diff master...origin/cl-p448-interval-upper`; `results/audits/onset_referee_B.md` (O10) re-derived, not
trusted. "By reading" = not confirmed by a run (none allowed): each such item names the plant to run.

## 0. Verdict

The claim is **false as stated** at L1, L2, L3 and L4. Three counterexamples are genuine training programs; two of them
are engine misses today (master; one also on #670 unless its matched-memory fix lands). What survives is narrow (section 7):
parameter level for scale-invariant (degree 0) steps with bounded filter ratio, and the forward level of bounded or
max-plus rules by induction. Gradient level (L4) fails structurally, not by accident: the gradient is a
mixed-monotone function of the state, so its extremes sit at *mixed corners* of the box [init, steady]^tensors, not at the two
global states (all-init, all-steady).

Sharpened claim, used for the attacks:

> **C1+.** Let every trained parameter have a step whose update order at gradient order g is lr + (g - g_sized)*d with
> d >= 0 homogeneous (or d = 0), eps <= every reading, lr sized at the larger of the init-scale and training-scale
> steady readings. Then for every transient step k and every parameter p: (L1) upd_k(p) <= mu(p); (L2) the change of each op's
> output caused by step k is <= its steady change; (L3) order of every tensor at theta_k lies in [init, steady]; (L4) every
> gradient order at theta_k lies in [min, max] of the init-scale and training-scale steady readings.

Two hypothesis defects of the claim as worded, before the counterexamples:

* **H1 (direction of eps for falling steps).** "eps at or below the minimum of every reading" is the wrong direction for
  d < 0. `size_eps` (solve.py ~3798) sizes a falling step's eps *at* the sizing gradient and only when that gradient is
  <= every reading (`size if all(size.le(g) ...) else None`: unsized, `EPS_DAMPED_ONSET`). Eps *below* the sizing gradient
  raises the peak of Q(g) = g (g^p + eps)^(-q) (Thm O10.1: sup = C K eps^(d/p)): see C3.
* **H2 (SGD).** For d > 0 "no Overstep" is false for the training-scale-sized lr by design: `Overstep` fires and
  `peak_gradients` repairs it by raising P (a coefficient decision). The claim survives only as "after sizing at P", and
  then L4 is what makes P = max(two readings) suffice. L4 is C2's casualty.

## 1. C2 (worst): zero-init readout + normalised small-init projection, SGD. Breaks L1, L2, L3, L4

**Graph** (the engine's own `normalised_projection`, tests/test_gradient_peak.py, with one flag changed):
tokens (vocab, fixed) -> embed E (vocab -> d, width d, sigma 1) -> `ln` -> W_r (d -> k, k fixed, init std d^-1, as the engine
derives it for an output-like projection: a = W_r ln(h) has entries d^-1/2) -> y = RMSNorm_k(a) -> U (k -> vocab) -> CE loss.
Change: `unembed` U is `zero_init=True` (graph.py:619 flag). Fixed dims k, vocab: U has no width exponent. B = 1 token,
delta = dL/dlogits = Theta(1). Optimizer SGD (also heavy-ball: same orders, constant 1/(1-beta)).

**Steady (engine's own, test line 71):** grad(W_r) = d^0, grad(U) = d^0, mu(W_r) = d^-1 (Delta a = lr * d^0 * |ln h|^2 = lr d,
Theta(1) wanted), lr(W_r) = mu - grad = d^-1 (derived exponent -1 at training peak). With nonzero U0 the test shows the init
reading d^(1/2) and lr exponent -1.5.

**Step by step (by hand, widths in powers of d):**

| step | state (a-scale, U) | grad U | grad y = U^T delta | grad a = grad y / rms(a) | grad W_r | update W_r | Delta a |
|---|---|---|---|---|---|---|---|
| theta_0 init | rms(a)=d^-1/2, U=0 | 0 (y*delta: Theta(1)) | 0 | 0 | **0 (exactly)** | none | none |
| k=1 | U_1 = -lr_U * Theta(1) = Theta(1) (lr_U = d^0) | Theta(1) | 0 | 0 | 0 | 0 | 0 |
| k=2 | rms(a_1)=d^-1/2 (W_r unmoved: its grad was exactly 0) | Theta(1) | Theta(1) | **d^(1/2)** | **d^(1/2)** | lr * d^(1/2) = **d^-1/2** | d^-1/2 * d = **d^(1/2)** |
| steady | rms(a)=d^0 | Theta(1) | Theta(1) | d^0 | d^0 | d^-1 = mu | d^0 |

Failure at k=2, by exponent 1/2 at every level:
L1: update d^-1/2 > mu = d^-1 (exceeds by d^(1/2)). L2: Delta a = d^(1/2) > steady d^0. L3: tensor a at theta_2 has order
d^(1/2) > both init (d^-1/2) and steady (d^0): a non-monotone, out-of-box state (y = a/|a| stays Theta(1): bounded rule).
L4: gradient d^(1/2) > max(init-scale reading 0, training reading d^0) = d^0. The init reading is *exactly zero*, so no
"init-scale reading" can see it.

Why it is the mixed corner: grad W_r = (U_1^T delta) / rms(a). The numerator is already at its steady order (U moves at
k=1); the divisor is still at its init order (W_r cannot move before k=2, its gradient is structurally zero). The corner
(U grown, a at init) is neither global state. Consequence for the coefficient, not only a report: the lr that is safe is
lr(W_r) = mu - d^(1/2) = d^-1.5 (as the nonzero-U0 variant), but a training-peak sizing gives d^-1. At d^-1 the step-2
overshoot sets |a| = d^(1/2); then grad a = d^-1/2, relative direction change per step lr*d*d^-1/2/d^(1/2) = d^-1: W_r's
feature learning is dead. So the transient decides lr here.

**Engine, master (by reading, 75% sure; confirm with the plant below).** `_recurrence` line 1234-1235:
`plain = not dormant and all(grown[p] == scales[p].grown for p in zero_init)`; `forward = derivation.forward if plain`. At
k=2: grown[U] = update_1(U) = mu_U (SGD sized at the training gradient of U) = steady grown, so `plain` is True and the
forward is the *steady* forward, where rms(a) = d^0. Only `zero_init` parameters are tracked in the plain test; W_r is
nonzero-init and has not moved, but its forward is read at steady. k=2 reads grad W_r at the training reading
(line 1228: `scale = TRAINING` for k>1) = d^0. `peak_gradients` = d^0, no Overstep, lr(W_r) = -1.
Prediction to check: `derive_for(normalised_projection(zero_init unembed), SGD).params["W_r"]` has `grad_peak == grad`
(exponent 0) and lr exponent -1, versus -1.5 for the nonzero-init U (Theta(1) vs 0 init of a *fixed-dim* layer is the same
order, so the exponents must agree: any difference is a miss). Plant: this graph, fault = lr exponent -1.
**#670:** `_recurrence` reads each rule at its falling inputs' init orders (`init_forward`, `low`, `_falls_reads`); the
divisor of RMSNorm is a falling input, so k=2 gives d^(1/2) and `peak_gradients` raises P (aligned bracket; stated
`BOX_CORNER_PEAK`, `NORMALISER_*`). So #670 catches it; master misses it.

**Genuine?** Yes: zero-init output projection feeding a block whose input is normalised and small at init (per-head q/k/v
projection into RMSNorm, Kimi's delta-rule case already cited in the test docstring) is standard; SGD(+momentum) is a
supported optimizer. **Adam / Muon / sign do not break at L1, L2**: update = lr per entry at any gradient, Delta a = lr*d =
d^0. L4 still fails for them (gradient d^(1/2) at k=2) but nothing reads it (eps is <= min reading; a bigger gradient never
damps). So C2 is an SGD-peak and falling-step phenomenon.

**Generalisation:** any chain of zero-init (or, non-zero-init-but-delayed: gradient structurally zero until step j) layers
downstream of a normaliser divisor produces the corner (all downstream grown, divisor at init) at step j+1. Depth of the
chain j is the number of fixed steps the extreme is delayed (this is the engine's `on.update` onset), so P is a max over
`reachable` corners, not over two states.

## 2. C1 (confirmed, engine miss): falling step with unmatched memory. Breaks L1 (and L2 downstream)

**Referee O10 re-derived** (no new code reading is needed for the maths; the engine facts below were re-read).
Kronecker(1/2,1/2) = `SHAMPOO2`, d = -1 (Q = G / (lambda + eps), lambda = ||G||_F^2 on rank one), `every = 10` (calculus.py:2584,
root refreshed only when (t-1) % every == 0 per the referee; `state["L"]` is updated every step, the inverse root is not).
Step orders by hand for a rank-one G of Frobenius norm g and bias-corrected momentum m_hat_t = sum_s a_s g_s:

* matched (root refreshed every step, beta2 > 0 or beta1 = 0): |Q_t| <= C_m sup_g g/(g^2+eps)-type = C_m/(2 sqrt(eps)) (Hölder:
  |N| <= C W^(1/2), W + eps >= W: referee Thm O10.1 (ii)). With eps = Gamma^2 (the training gradient) this is mu up to C_m.
* unmatched (stale root from step 1, g_1 small, then momentum carries a larger g_t): Q_t = m_hat_t / (g_1^2 + eps). Take g_1
  <= sqrt(eps): Q_t >= g_t/(2 eps) *linear* in g_t. At g_t = lambda_max-window gradient G: Q_t = G/(2 Gamma^2) versus the cap
  1/(2 Gamma): ratio G / Gamma. The falling step turned into an SGD-with-preconditioner-1/eps step.

**Explicit program (composes with C2).** C2's graph with `SHAMPOO2` on W_r, TRAINING scale. k = 1: G_1 = 0, root refresh at t=1
gives (0+eps)^(-1/2) on both sides = Gamma^-1 each; update 0. Sized eps = Gamma^2 (training gradient Gamma, all readings >= it
by the engine's rule). k = 2: g_2 = d^(1/2) Gamma (C2's corner); stale root; Q_2 = m_hat_2 / eps = g_2/((1+beta1) Gamma^2)
= d^(1/2) / ((1+beta1) Gamma). Cap 1/(2 Gamma). Exceeds by 2 d^(1/2)/(1+beta1): exponent 1/2 on L1 and L2 (Delta a likewise).
Fresh root (every=1): Q_2 = (1+beta2)/((1+beta1) g_2) = d^(-1/2)/Gamma, *below* mu: the right memory is safe.
Alternative without C2: referee's (b): `attention_graph(scale_heads=False)`, W_q at INIT gradient scale, init gradient n^-3/2 <
training n^-1, eps at n^-3, steps 2..10 reuse L_1 ~ eps: Q ~ eps^-1 g_train = n^2, engine reads eps^(-1/2) = n^(3/2): under-reads by n^(1/2).
The *only* variants: beta2 = 0 < beta1 with every = 1 (L = G_t G_t^T, momentum carries G_<t): Q_t = m_t/(g_t^2 + eps), m_t ~ beta1(1-beta1) g_{t-1}:
spike after a quiet step gives g_{t-1}/eps. Hybrid memory: 1-beta2 = c/H, beta1 fixed: C_inf^2 ~ (1-beta1)/((1+beta1)(1-beta2)) ~ H, so
the run-long exceedance is H^(1/2) (referee GAP (c), re-derived: Cauchy-Schwarz with b_l = (1-beta2) beta2^l, a_l = (1-beta1) beta1^l,
sum a_l^2/b_l = (1-beta1)^2/((1-beta2)(1 - beta1^2/beta2)) -> infinity as 1-beta2 -> 0).

**Engine.** master: `_step_order` has no history and no memory test; the read is `mu + (max(g,eps_at) - sized)*d + ...` which is
<= mu for every g when eps_at = training. Always silent. #670: adds `optimizer.matched_memory`, history-max, `cap + g.max(history) - eps_at`
(diff above): catches the stale-root and beta2=0 variants (if `matched_memory` is false for them: check Kronecker's body, not
shown in the diff I read); the hybrid H^(1/2) factor stays a constant-vs-horizon gap in the cap's C_m (referee c).
**Genuine?** Yes: Shampoo with a refresh interval (precondition_frequency) is how every production Shampoo runs; default in the
engine's own executable transform. Rank 2 because the exceedance needs a gradient that grows inside a refresh window above its
eps size (normaliser onset, zero-init chain, or an INIT-scale eps), which is exactly C2's pattern.

## 3. C3: the claim's eps hypothesis is backwards for falling steps. Breaks L1 (hypothesis)

Q(g) = g/(g^2 + eps) (Shampoo2, d=-1, p=2). Sup over g is 1/(2 sqrt(eps)) at g = sqrt(eps). lr sized at the training gradient
Gamma: mu = lr Q(Gamma). With eps = Gamma^2: sup/Q(Gamma) = 1. With eps = Gamma_i^2, Gamma_i = n^(-1/2) Gamma (an init reading
below the training one, the case of W_q above): sup = 1/(2 Gamma_i) = n^(1/2)/(2 Gamma), Q(Gamma) ~ 1/Gamma: **n^(1/2) over**,
at the step whose gradient is Gamma_i (k=1 at the INIT scale). So "eps at or below the minimum of every reading" is a
violation recipe for d < 0. The engine does not do this: `eps_readings` returns None (unsized, stated `EPS_DAMPED_ONSET`)
when a reading is below the sizing gradient, and `_eps_at` reads the cap at `eps_gradient or training`. Verdict: engine
consistent; claim as worded wrong. Damage to the claim: it must read "eps = the sizing gradient, which must be the minimum
reading" for d<0 and "eps <= min reading" for d=0 only.

## 4. C4: Adam with beta2 < beta1^2 (unbounded filter ratio). Breaks L1 only for ~ln(n) steps, off the engine's recurrence

|m_t|/sqrt(v_t) <= (1-b1)/sqrt(1-b2) * (1 - b1^2/b2)^(-1/2) (Cauchy-Schwarz) iff b2 >= b1^2 (the O10 constant C_m, also behind
ADAM_RESPONSE_SCOPE's "no condition on beta1", whose window is beta2 >= bmin with noise innovations). Outside it: spike S then
silence g = 0 (gradient falling by a factor n^a): m_j = (1-b1) b1^j S, sqrt(v_j) = sqrt(1-b2) b2^(j/2) S until eps; the ratio
(b1/sqrt(b2))^j grows until sqrt(v_j) = eps: j* = a ln n / ln(1/sqrt(b2)); update/mu = (S/eps)^theta, theta = ln(b1/sqrt(b2)) / ln(1/sqrt(b2)).
(b1,b2) = (0.9, 0.5): theta = 0.241/0.347 = 0.696: update exceeds mu by n^(0.696 a) over ~2.9 a ln n steps. With a = 1/2 (a
normaliser's init amplification, as in the test): n^0.35. For (0.9, 0.8): theta = 0.056.
Engine: no hypothesis b2 >= b1^2 found in `calculus.py` (grep for beta1**2, bmin: only the response scope's window); the recurrence is over
fixed steps (round limit = #tensors + #params), a ln n-step window is invisible to it (not stated either). Genuine only for
exotic betas: low rank, but it is an unstated precondition of "degree 0 => L1".

## 5. C5, C6: L3 failures and what the engine says about them

* **Critical cancellation (stated on #670, not on master).** a_1 = a_0 + Delta with Delta of the same order as a_0 (a tie) and
  coefficient c: |a_1| = |a_0||1 + c| vanishes at the isolated constant c = -1, so a normaliser's gradient 1/|a_1| exceeds both
  init and steady (both order d^-1/2) at that step by 1/|1+c|. Width order is unchanged for generic constants. Engine: #670's
  `NORMALISER_NO_CANCELLATION` ("holds for generic constants", P448 Model D). Damage: C1+ must say "for generic base
  constants" even at L3. Since the user tunes the base lr, a tuner moving toward the critical c is a transfer hazard, not a width
  one (n-dependent fine tuning of c would be needed for a width exponent). Master: unread, silent.
* **Interior peaks of min-envelope rules (open).** If a rule's order is min(u, v) with u rising and v falling along the box, its
  maximum sits inside (the crossing), above both endpoints. #670 states `BOX_CORNER_PEAK` ("not shown for a rule with a min envelope
  or damping min, which may peak inside"; a centre probe checks one point). The golden's `grad mid.up = min(L^-1 inner^-1,
  L^(-1/2) inner^(-1/2) outer^(-1/2))` is such an envelope (CLT-vs-LLN). I found no genuine graph where u rises and v falls with the
  state; it is an open claim item, not a refutation. Sum-with-cancellation (h - h) belongs here too (NORMALISER_INIT_ROWS names it).

## 6. The listed risks, one by one

(i) **falling-step bug**: confirmed, = C1 and C3. (a)-(d) re-derived above; (d) "cap-produced gradients are upper readings" is a
separate defect: a downstream gradient driven by an over-read capped update is an upper reading; if it is a parameter's smallest
reading its eps is sized too high and damps that step unstated. Not an Overstep (maps are nondecreasing: referee), an *eps and
attainment* defect. #670's `upper` / `_step_attained` / `history_upper` answer it.

(ii) **eps-damped zero-init gates, closed loop**: **no Overstep counterexample**: damping only lowers a d = 0 step (update <= mu), so it
cannot break L1; with degree 0 the claim "no Overstep" is untouched. It breaks something else: *attainment*. The closed loop
(two zero-init factors, each damped while the other is zero) stays damped only if eps exceeds the true gradient by a width power at
every step; eps = min over the recurrence's readings, and the readings are by design upper bounds (`TRANSIENT_PROPAGATION`:
"meant as an upper bound ... not derived as one"; step-1 key-query change). So eps > true gradient needs a recurrence over-read
by a width power. I could not exhibit a genuine graph with such an over-read, and the exactly-zero case is caught: `eps_readings`
returns None for a zero reading and states `EPS_DAMPED_ONSET`. Conditions for a miss: over-read at a step that is the minimum
reading. This is the dual of C2 (a dip corner: factor a falling early, factor b rising late: product exponent a_inf + b_0 below both
endpoints). In the lattice it is generic; I found no chain direction that realises it with a genuine graph (the divisor's
parameter moves at the same step as, or after, its upstream factors in every chain I tried). Left as a **suspected, unconstructed**
failure of "eps <= min of two readings sizes eps" and of "reporting only".

(iii) **SGD heavy ball**: **survives at orders** given P = max over corners (C2's repair). Heavy ball update_k = lr sum_s beta^(k-s) g_s <= lr
P/(1-beta): a constant at fixed beta; with 1-beta = c/H (slow memory) a spike lasting j steps accumulates min(j, H/c) P, constant when
j = O(1). Where the gradient exceeds the training one for a number of steps growing with the width (the engine's `converged=False`
cases) the accumulation is j-dependent; not constructed. Golden `readout_stack_final_norm.txt` (line 64): W_in's peak
max(inner^-1/2 outer^-1/2, outer^-1) is above training. By structure W_in feeds the normaliser through a skip path (mid.down is the
zero-init *residual branch*), so W_in has a nonzero gradient at k=1 and the peak is most likely the init-scale reading: a max of two,
**not** a witness. I cannot confirm without running `derive` at `GradientScale.INIT`; the check is `grad_peak == init reading`. The
zero-init mid.down does make mid.up the C2 pattern (grad to mid.up is zero at k=1): mid.up has no `grad_peak` issue in the golden.
By C2's mechanism it should: its gradient at k=2 reads through `final`'s divisor at init (merge's forward is init-sized, below 1 when
inner < outer). Not asserted; plant it.

(iv) **Adam mismatched memories**: = C4. Bias correction does not change the order: m_hat/sqrt(v_hat) ratios are the referee's
bias-corrected C_m; constants at fixed steps, O(H^(1/2)) for hybrid memory.

(v) **L2 via CLT-steady vs LLN-transient**: **no counterexample from this pattern.** The engine reads steady at the *maximal* alignment
(`TRAINED_ALIGNMENT`: aligned from step 2; step-1 change in the aligned bracket is also aligned); a transient step cannot be more
aligned than the maximal one, so the pattern needs a steady reading below maximal alignment, which the engine does not make (its
`lower` bracket is the unaligned *lower* one). For entrywise degree-0 steps L2 reduces to L1 + L3 of the inputs:
|sum_j dW_ij x_j| <= lr C sum_j |x_j| for any signs. For spectral steps (Muon) ||dW x|| <= lr ||x||, any x. The one place a
mismatch could live is along the *batch* axis: a same-batch (within-batch aligned) change versus a fresh-batch change aligned only
through the mean. The engine's SDE factors multiply width orders; I did not derive it. Open item for the SDE spec, not a width counterexample.

(vi) **L3**: C2 (tensor a), C5. Normaliser inputs are the non-monotone case; bounded rules (the normaliser's own output, tanh) keep
the downstream forward in the box.

## 7. Ranking (damage to the claim)

| # | counterexample | levels | optimizer | master | #670 | genuine | size |
|---|---|---|---|---|---|---|---|
| 1 | C2 zero-init readout behind a normalised small-init projection | L1 L2 L3 L4 | SGD (momentum too) | **miss** (plain forward, by reading) | caught (box), stated | yes (zero-init o_proj + qk-norm) | d^(1/2), lr exponent -1 vs -1.5 |
| 2 | C1 stale-root / beta2=0 / hybrid-H Shampoo | L1 L2 | Kronecker (SHAMPOO2) | **miss** (no history, no memory test) | fixed for every / beta2=0 (matched_memory); H^(1/2) cap constant remains | yes (`every=10` default) | n^(1/2) (window growth); H^(1/2) (hybrid) |
| 3 | C3 eps below sizing gradient, d<0 | L1 | falling steps | engine returns None (consistent) | same | yes | n^(1/2) |
| 4 | C4 beta2 < beta1^2 | L1 | Adam, spike + silence | silent (no beta hypothesis) | silent | exotic betas | n^(theta a), ~ln n steps |
| 5 | C5 critical cancellation (tied init and change) | L3 L4 | any with a divisor | silent | stated (generic constants) | yes, measure zero | 1/|1+c| |
| 6 | interior peaks of min-envelope rules | L3 L4 | any | silent | stated `BOX_CORNER_PEAK` | unconstructed | open |
| 7 | closed-loop eps damping, dip corner | attainment (not Overstep) | Adam | `EPS_DAMPED_ONSET` states the zero/falling cases | same | unconstructed | open |

C2 gets rank 1: it breaks every level at once, changes an SGD lr exponent (a coefficient decision, in direct conflict with "transient
analysis is only reporting"), the engine's two-state model (init at k=1, steady at k>=2) cannot see it by construction, and its
exactly-zero init reading is the engine's own structural-zero onset notion, so no init-scale or training-scale steady reading carries
it. Two independent structural facts: forward read at theta_{k-1} is the steady forward for every non-zero-init tensor (`plain`),
and only two gradient scales are ever read for a nonzero-init network.

## 8. What survives (strongest version of candidate 1)

> **C1\*.** Let a trained parameter's step satisfy: (a) its update is a *scale-invariant* map of the gradient history, i.e. degree
> d = 0 (Adam, Lion, sign, Muon, with or without eps), with filter ratio bounded: beta2 >= beta1^2 (Adam: C_m^2 = (1-b1)^2/((1-b2)(1-b1^2/b2)),
> an O(1) constant at fixed betas, O(H^(1/2)) for hybrid memory; any (b1,b2) with b1^2 <= b2). Then at every step k and every
> parameter: upd_k(p) <= mu(p) up to the constant C_m (L1), with no hypothesis on eps (damping only lowers it) and no hypothesis on
> L3/L4. (b) Forward: if every forward rule is nondecreasing in each input's order (max-plus) or bounded, then by induction on the
> graph, tensor order at theta_k <= steady forward order for the *bounded and monotone* tensors (L3 on the monotone fragment).
> Normaliser inputs and any divisor are excluded, they are exactly where L3 fails (a at theta_2 in C2). (c) For an entrywise
> degree-0 step with inputs satisfying (b): the output change <= lr C_m sum |x| <= steady, up to constants (L2).

> **SGD and falling steps (d >= 0 gradient-linear, d < 0).** Replace L4 by the corner statement: with each tensor's order
> ranging independently over its box B_t = [init_t, steady_t] (a zero-init parameter's box [0, grown]), and the corner set
> reachable by the structural onset (`on.update`; a parameter delayed to step j sees its downstream at steady and its upstream
> divisors at init for steps up to j), the SGD peak is P = sup over reachable corners of the gradient rule (not the max of two
> global-state readings). It holds for max-plus rules (P448 Lemma 0, `BOX_CORNER_PEAK`'s admitted scope), not for min-envelope
> rules or at critical constants. A falling step (d < 0) is <= mu only if eps = its sizing gradient and every reading >= it, and the
> memory is matched (root refreshed each step; beta1 = 0 or beta2 > 0), with C_m an O(1) constant only at fixed steps.

Consequence for the question "is transient analysis only reporting": **not for SGD or falling steps.** For degree-0 optimizers (Adam,
Lion, sign, Muon) the parameter-level Overstep cannot occur at order level and transient gradients can only affect attainment
(eps damping, reported), so there the claim reduces to reporting. For SGD the peak P is a coefficient set by transients; the
box-corner closure (P448, #670) is the minimal faithful computation, not two steady readings. For Kronecker-type falling steps the
memory-matching predicate and the eps = sizing-gradient condition are required hypotheses, not reporting.

## 9. Checks for whoever has a runner (none run by me)

1. Plant for C2: `normalised_projection` with `unembed` zero-init, SGD; expect master `W_r` lr exponent -1 (fault) vs nonzero-U0 -1.5;
   expect #670 -1.5.
2. Plant for C1: C2 graph + `SHAMPOO2`, `every` in {1, 10}; fault at every=10 (exceed d^(1/2)), clean at every=1; plus beta=(0.9, 0)
   every=1 with a spike-then-small gradient.
3. Compare `readout_stack_final_norm` W_in `grad_peak` with its INIT-scale reading, and mid.up's `grad_peak` with its training reading
   (C2's mechanism through `final`'s divisor).
4. Conformance run of C2's step 2 numerically at d in {256, 1024, 4096}: slope of |Delta a| in d (predicted 1/2), of update (-1/2).
