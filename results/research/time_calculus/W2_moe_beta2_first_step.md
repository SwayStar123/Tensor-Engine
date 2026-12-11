# W2: beta2 clock under MoE exposure; Adam first-step norm (hand derivations; master c2b094b52a; nothing executed)

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Engine findings are unexecuted (read only). Paths under
`tensor_engine/` unless stated. Notation: q = a/N (routing share), M = B T tokens per step (B sequences), K = D/(B T)
optimizer steps if D counts tokens (the engine writes steps = D - B in exponents, `claims/schedules.py:21-28`),
B_exp = M q expert tokens per step, D_exp = D q.

# TASK 1: the beta2 clock under MoE exposure

## 1.1 Hand derivation

(i) Steps. The optimizer takes one step per global batch, whether or not an expert is hit. PROVED (definition): K = D/M,
the same for every parameter. Quoted claim `SDE_STEPS` (`claims/schedules.py:21-28`): "K = D / B (definition of the
batch axis; the real-valued relaxation of the executed ceil(D / B)". Exposure changes who receives data, not the step count.

(ii) Per-expert effective batch and duration. Balanced routing (stated: `assumptions.py:1604-1616` BALANCED_EXPOSURE,
"selection probability k / N, independently across positions") gives E[tokens per step] = M q = B_exp and
E[tokens over the run] = K M q = D q = D_exp. PROVED (linearity of expectation). Both carry the same factor q, so
B_exp / D_exp = M/D = 1/K.

(iii) What 1 - beta2 must be. A slow EMA of window W = 1/(1 - beta2) steps covers a fixed fraction c of the run when
W = c K, i.e. 1 - beta2 = M/(c D). In the expert's own data this window holds W B_exp = c K M q = c D_exp tokens: the same
fraction c of its run. PROVED. So "cover fraction c of the run" is one condition in steps and in expert data, and
1 - beta2 = (1/c) B_exp/D_exp = (1/c) M/D: exposure cancels, the clock is the horizon power (B/D)^p with p = 1.
Hybrid (beta1 fixed, beta2 slow): same for beta2; beta1's window is O(1) steps and holds B_exp/(1 - beta1) tokens.
PROVED that beta2's fraction-of-run argument is unchanged by beta1's class.

(iv) Step clock or data clock? Because exposure is stationary under balanced routing, expert data accrues linearly in
steps, data time = q x step time, so the two clocks differ by the constant q and give one exponent. What beta2 averages
is g^2 per step. Decisive case, B_exp < 1 (an expert often gets no token):
- Zero-gradient step, same tensor. Adam's recursion v <- beta2 v + (1 - beta2) g^2 with g = 0 decays v; m decays; the
  parameter still moves by m_hat/(sqrt(v_hat) + eps). This is the step clock: the EMA estimates E g^2 including the
  zeros. E g^2 = q E[g_tok^2]-type (compound sum: E(sum_{j<=N} xi_j)^2 = E[N] s^2 exactly for mean-zero independent
  xi_j, N random, PROVED), so per-step noise variance is E[N] s^2 whatever B_exp is, and the SNR is sqrt(B_exp) with no
  floor at 1. The estimate v has relative variance ~ (1 - beta2) kappa/2, kappa = E g^4/(E g^2)^2 ~ 1/B_exp for B_exp < 1
  (sparse events), i.e. ~ (1 - beta2)/B_exp = 1/(c D_exp). PROVED (sketch, one-pole EMA variance). So the slow clock
  makes v self-averaging iff D_exp -> infinity, not B_exp >= 1.
- Fixed beta2 (O(1)): v's relative variance is ~ 1/B_exp (1 - beta2): an O(1) constant that depends on B_exp when it
  is O(1) or below. CONJECTURE that no premise states "window holds many expert tokens"; the exponent is unaffected, the
  constant is.
- Event clock (implementation skips the expert when `p.grad is None`). Then beta advances per hit step. Hit probability
  per step is min(1, B_exp) (CONJECTURE: for a balanced Poisson count, 1 - exp(-B_exp)); events K_ev = K min(1, B_exp);
  cover fraction c needs 1 - beta2 = 1/(c K_ev) = (1/c) max(M/D, 1/D_exp) (using K B_exp = D_exp). PROVED. A max-plus
  form: exponent(1 - beta2) = max(b - d, -(d + e)) with e <= 0 the exposure exponent. For B_exp >= 1 this is M/D. The
  step counter, bias correction and weight decay then also run on the hit count (torch semantics, from memory: the
  param loop skips `grad is None`; CONJECTURE, torch source not read here).
- Conclusion: global step clock, M/D, exposure-free, as long as the optimizer steps every expert every step (a zero
  gradient tensor). The data clock coincides with it up to the constant q. They differ only when steps are skipped.

Hybrid-memory check (m fast, v slow). u = m/sqrt(v): E u^2 ~ SNR^2/(1 + SNR^2) (drift) + (1 - beta1)/2 (noise); the noise part
does not depend on B_exp because v normalises by E g^2 including the empty steps. PROVED (stationary one-pole). So the
expert's drift per step is ~ sqrt(B_exp) in noise-dominated regime, and the SDE bookkeeping (drift over K steps, noise
from B_exp) is that of a batch M q with the same K: the horizon ratio B_exp/D_exp = M/D, hence lr and the clocks
unchanged. This is Complete-mu-E's "expert-side" rule: quoted below.

## 1.2 The papers

QUOTED `docs/papers/complete_mue.md:158`: "Per-expert exposure: B_exp(a) ~ B a/N, D_exp(a) ~ T B a/N (Eq. eq:expert-activated-factors)".
QUOTED `:159`: expert-side correction "eta' ~ eta sqrt(rho_B^exp / rho_D^exp), lambda' ~ lambda sqrt(rho_B^exp / rho_D^exp)".
QUOTED `:164`: capacity scaling "rho_B^exp = rho_D^exp = N/N'". With both ratios equal the correction is 1, and Table 3
(`:143`) gives "1 - beta_{1,2} proportional to rho_B/rho_D": for the expert (rho_B^exp/rho_D^exp = 1) beta unchanged.
That equals my (iii) and the engine's exposure-free clock (1.3).
QUOTED `:166`: "Not given: expert-side (rho^exp-dependent) factors for AdamW eps and 1 - beta_{1,2} (only eta, lambda are
stated for MoE architectural changes)". So the paper does not state the beta2 rule for experts; the engine's value is
the paper's global rule applied through rho^exp (a derivation the paper omits), not a reproduction of a paper entry.
QUOTED `docs/papers/mup_moe.md:80`: "no epsilon, weight decay, depth, batch or duration factor". `moe_mss.md` (MSSP):
width/router regimes only, no beta (grep: no beta clock). `deepseek_v4*.md`, `kimi_k3.md`, `kimi_k2.md`: grep found no
beta or per-expert-batch statement (AdamW named only for which parameters use it). No paper addresses the empty-step
case B_exp < 1.

## 1.3 The engine's trace

- `parameter_exposures` (`sde.py:51-77`): per parameter, over uses carrying `support_over`, `Exposure(exposure_scale,
  exposure_constant)` read from op attrs (QUOTED :68); a use with no recorded share refuses (:65-67); a parameter with
  uses of different exposures refuses (:72-75, QUOTED "have different data exposures").
- route.py: `_exposure` (QUOTED `primitives/route.py:830`) `Exposure(k - over.size, Fraction(top_base, over.base_size))`,
  scale k/N as a Mono, constant the reference share; `selects_all` iff exposure equals the empty `Exposure()` (:831);
  `selects_every_member` (:891) tests scale == ONE and constant == 1. Members inherit it in `refresh_routed_support`
  (:876-878).
- Substitution (QUOTED `sde.py:1135-1143`): `batch = B + exposure.scale; tokens = D + exposure.scale; horizon = batch -
  tokens; beta_i = clock + scale*(clock.get("batch") + clock.get("tokens"))`, and the same shift for `mean_gradient` and
  `displacement`. Defaults (QUOTED `calculus.py:410-414`): `MemoryClocks.default`: SLOW (H, H), HYBRID (ONE, H), FIXED
  (ONE, ONE), H = B/D.
- PROVED (algebra; also C1 section 3): for a clock (B/D)^p the batch and token coefficients are p and -p, so
  b + t = 0 and the shift is zero: `beta1, beta2 = (B/D)^p` for every expert, `horizon = B - D` and `steps = D - B` (:1137,
  1144) are exposure-free. Fixed clocks stay Mono(). A clock off the horizon (B^p) would pick up e^p but is refused
  at `_clock_powers`. This equals my (iii) in exponent form.
- What exposure does reach: `moments(batch=B+e, tokens=D+e)` (:1146), hence the noise candidate `source - axis/2` with
  axis = B + e (`SDE_MOMENT_CANDIDATE`, `claims/schedules.py:61-68`, "candidate = source - axis / 2"; `SDE_GRADIENT_NOISE`
  :37-47, sigma ~ B^-1/2), and the shifted `mean_gradient` / `displacement`. lr, decay, eps, one_minus_beta1/2 come
  from `schedule`'s exponent algebra on these (:1252-1437, not re-traced here); the exposure constant enters only the
  offset corner check (C1 section 3). CONJECTURE (not traced): the expert's eps is tied to its own gradient scale, which
  the route's backward carries the factor k/N into (BALANCED_EXPOSURE text "gives each member's gradient the exposure
  k / N"); no SDE-level eps factor for e is derived.
- Optimizer execution: `EngineOptimizer.step` skips only `p.grad is None` (QUOTED `torch_optim.py:376`) and steps
  stacked members per member state (:403-404 `members`), so experts held as one tensor are stepped every step including
  all-zero slices, with equal step counters: the step clock. `torch_routing.py` holds routing tables / balancers only
  (grep: no optimizer or exposure code beyond "does not enforce balanced exposure" docstrings :54-55, :85); the engine
  makes no assumption about per-expert-module storage.
- Compare. Engine: 1 - beta2 = (B/D)^p, no exposure factor; mine: same, plus a floor: max(M/D, 1/D_exp) for an
  event-clocked implementation. Match for the stacked-tensor / zero-gradient implementation (agreement), mismatch only
  for B_exp < 1 with skipped experts (the engine neither models nor refuses).
- The engine does floor a different quantity: the sign update's P_eff over a routed member is M = 1 + (P-1) k/N
  (QUOTED `claims/routing.py:264-275`; exponent "max(0, positions + top - members)"), a count conditioned on one hit,
  whereas `sde.py` uses the unfloored B + e for noise. By my compound-Poisson argument the unfloored noise exponent is
  right in expectation; the floor matters for the sign coherence (P_eff) only. CONJECTURE that the two exponents agree
  where B_exp >= 1 and are consistent below it.

## 1.4 The algebra, and every hand-written special case

One chain: (1) exposure = substitution (B, D) -> (B e, D e) inside every batch/token monomial; (2) beta clock exponent =
b + t shifted: invariant iff the clock is a horizon power (b + t = 0); (3) memory class = zero pattern of the clock pair;
(4) steps = D - B; (5) noise exponent = source - (B + e)/2; (6) event-clocked floor (not in the engine): exp(1 - beta) =
max(b - d, -(d + e)). Special cases the engine passes through for this path: a) the three-fold copy of step (1)
(:1139-1143); b) the 21 `memory is X` branches replaced by (3) (C1 section 5.2); c) refusal of off-horizon clocks except
fixed (`_clock_powers`); d) `selects_all` (e = 0) special flag (route.py:831, 891); e) refusal on mixed-exposure uses
(:72-75) and unrecorded share (:65-67); f) `Exposure.constant` kept only for the offset check; g) no premise on window
tokens D_exp >> 1 (slow) or B_exp/(1 - beta2) >> 1 (fixed); h) no model of skipped steps or empty steps; i) declared
`stationary_mean_response` / `token_noise` are not exposure-shifted (C1 5.1). A single time algebra over
(k, M, D, e, beta) = max-plus on exponent vectors with a distinguished floor term `-(d+e)` would give the event-clock case
and the premise (g) as one comparison `D_exp >> 1`.

# TASK 2: the first-step norm of Adam on a hidden linear

## 2.1 Hand derivation

Setup. W in R^{n x n}, uses u = 1..M (M = B T tokens, one weight used at M positions), inputs x_u in R^n, backward signals
g_u in R^n, mean loss (a constant 1/M on G, killed by the sign). G_ij = sum_u g_ui x_uj. Adam, state zero, step 1:
m = (1 - b1) G, v = (1 - b2) G^2, bias corrections 1 - b1, 1 - b2 (PROVED from `calculus.py:435-450` `_bias_correction`
first call and torch's `step = lr/bias1 * m/(sqrt(v)/sqrt(bias2) + eps)`), so
Delta W = -lr G/(|G| + eps); eps -> 0: Delta W = -lr sign(G). Entries all +-lr: update RMS = lr exactly, no width exponent
and no beta, k = 1 dependence.

Gaussian positions model (`claims/adam_positions.py:8-15`, `positions_sign_action` :80-98): x_kj = <A_k, Z_j>, S = A A^T,
G_j = sum g_k x_kj, gamma = Cov(x_qj, G_j), w = Var G_j. QUOTED exact law (:84-86):
E (sum_j x_qj sign G_j)^2 = n(n-1)(2/pi) gamma^2/w + n S_qq. So for a test input of position q,
||Delta W x||_RMS(row i) = lr sqrt(n S) sqrt(1 + (2/pi)(n-1) c^2), c^2 = gamma^2/(S w) = 1/P_eff (:88-89).
(PROVED, quoted from the Lean-stated claim.)

Cases (S = rms(x)^2):
- Fresh input independent of the batch: gamma = 0, c^2 = 0: lr sqrt(n) rms(x). Width exponent 1/2 (CLT), constant 1.
- In batch, M = 1 (rank one G_ij = g_i x_j): sign(G) = sign(g_i) sign(x_j), Delta W x = -lr sign(g_i) ||x||_1,
  ||x||_1 = n sqrt(2/pi) s: RMS lr n sqrt(2/pi) rms(x) (exact: lr sqrt(n(1 + (2/pi)(n-1))) rms(x)). Exponent 1 (LLN),
  constant sqrt(2/pi). PROVED directly; c^2 = 1.
- In batch, M tokens, positions uncorrelated, equal-magnitude signals: c^2 = 1/M, A^2 = n S (1 + (2/pi)(n-1)/M):
  LLN iff n >> (pi/2) M; for M >= n it is CLT (exponent 1/2). This is the `many_tokens_limit` sign law, QUOTED
  (`git show origin/pro-answers:results/research/many_tokens_limit/RESULT.md` section 0.3): "the crossover is the sign
  law A^2 = n(1 + (2/pi)(n-1)/P_eff)", P_eff(inf) = 1/Corr^2 (lookup reads 107/68/51/42 at 1/16/64/256 sequences).
- Correlated positions, equal signals, correlation rho_p: P_eff = K/(1 + (K-1) rho_p) (QUOTED
  `claims/adam_positions.py:192`), saturating at 1/rho_p: c^2 = rho_p + (1 - rho_p)/M = max-plus ~ max(rho_p, 1/M).
  So the batch enters only through max(1/M, rho_p): below the plateau M it is a power of M, above it a constant.
  Fresh input correlated with batch inputs with correlation rho_c: c^2 -> rho_c (n-free): LLN, exponent 1 (this is the
  c_pop != 0 assumption of `many_tokens_limit` section 0.1, an alignment assumption).
- Sign-law dependence on the backward signals (PROVED algebra): with iid random-sign signals instead of equal ones,
  gamma/S = rho_p Sum g + (1 - rho_p) g_q, w/S = rho_p (Sum g)^2 + (1 - rho_p) Sum g^2; for M -> infinity,
  c^2 -> rho_p^2 a^2/(rho_p a^2 + 1 - rho_p), a ~ N(0,1) (Sum g = sqrt(M) a). At rho_p = 1/2: E c^2 = 0.5 E[a^2/(a^2+1)] =
  0.5 (1 - sqrt(pi/2) e^(1/2) erfc(1/sqrt 2)) ~ 0.17, not the equal-signal 0.5. Constants differ by O(1); the exponent
  (LLN vs CLT, n-independent plateau) does not. The engine's value is the claim's equal-signal "(E gamma^2/w) average"
  (:189-192 for equal nonzero signals), with a note at :187 that P_eff can exceed K.

Time axis, derivation. (a) k = 1: the product (1 - b)(1/(1 - b)) cancels in both moments; betas disappear; no clock
exponent. Without bias correction: u_1 = (1 - b1)/sqrt(1 - b2) sign G, exponent (p1 - p2/2) in M/D for clocks (M/D)^p:
a time-axis factor (CONJECTURE for the engine, section 2.2). (b) k >= 2: u_k = m_hat/sqrt(v_hat) with m_hat the mean of k
gradients: |u_k| ~ 1/sqrt(k) for noise-dominated gradients (k << 1/(1 - b)), so step 1 is the maximal coherent step; the
Adam random walk c sqrt(k/n) (`many_tokens_limit` section 0.6) is the k-axis. (c) eps: u = G/(|G| + eps); sign limit iff
eps << |G|; with mean-loss noise-dominated gradient |G|_rms = s_g s_x/sqrt(M) so the damping u_d = eps/sqrt(Var G) ~ eps
sqrt(M): the onset is where eps sqrt(M) ~ 1 and the eps that keeps a fixed damping scales eps ~ M^(-1/2) = rho_B^(-1/2),
agreeing with QUOTED `docs/papers/complete_mue.md:140` (batch row: eps ~ rho_B^(-1/2)) at step 1. The duration row
(rho_D^(1/2)) is not from step 1 (step-1 gradient does not read D): later-gradient decay, not derived here (CONJECTURE).
(d) Maximal-update lr from this: Theta(1) change in the layer output needs lr n sqrt(...) = 1/(LLN gain) so lr ~ 1/n
(LLN) or n^(-1/2) (CLT, M >> n): the engine's exponent is lr = mu - alpha - step_entry - ... (below).

## 2.2 The engine's trace

- Exponent system. `validate.first_update` (QUOTED `validate.py:2872-2890`): U1 = lr + alpha + E_1(g1) with
  `Optimizer.step_entry(first=True)` (`calculus.py:272-275`; Chain version :3541-3556: first step reads the declared
  counts' rank `step_one_rank`, undetermined if absent); `first_scales` (:2918-2932); `_first_gain` (:2893-2915) adds
  the action gain `update_gains(read_fan_in, fan_out, structure, positions, rank)` of the first step's rank minus the
  rules' rank, Undetermined where Structure.SIGN and positions grow along the axis (QUOTED :2909-2910 "its sign reading's
  declared P_eff ... grows along {axis}").
- Gain exponents. `rules.update_gains` (QUOTED `rules.py:368-372`): SIGN "gain max(fi - P_eff/2, fi/2)", in the form
  Stein coherent + own terms (`SIGN_UPDATE_COHERENCE`, :378). Equals my exponents: n^1 (c^2 = 1/P_eff, P_eff n-free) or n^(1/2).
  Match. ALIGNED (rank one built from past inputs) "gain fi (LLN), the muP assumption" (:386-387), the M = 1 case.
- Constants. `Elementwise.action_ratio` (QUOTED `calculus.py:1634-1651`): "1 + (n - 1)(2/pi)(rho^2 + (1 - rho^2)/K)", or
  `1.0 + (n - 1) * 2.0/math.pi * law.coherence.sign_action` when `law.coherence` is given. Equal to my A^2/(n S) with
  c^2 = rho^2 + (1 - rho^2)/K (rho there is the loading, correlation rho^2). Match for the equal-signal case; random-sign
  signals give a smaller plateau (above). `action_law` (:1653-1657): damped step needs `damping = u` declared; u > 0
  only for eps on sqrt(V) (power 1) of a bias-corrected V (QUOTED :1656-1657), otherwise refused; first step with
  eps raises unless declared (:1663 region).
- `Elementwise.first_step` (QUOTED `calculus.py:1613-1632`): sign step response `StepResponse(law.grad_l1(),
  sqrt(law.nonzero()))`: gain ||G||_1, size sqrt(nonzero) (unit entries). `expected_l1` (QUOTED `step_constants.py:768-789`):
  one use: rows k E|delta| sum_j count_j root_j (my ||x||_1 form: E|G_ij| = E|delta| E|x_j|); K >= 2: rows cols |k|
  sqrt(2/pi) rms_delta rms_x root with root = Gamma-matched E sqrt(sum_u w_u) (`gamma_root_var`), -> sqrt(K) for a
  constant input. PROVED consistent with my E|G_ij| = sqrt(2/pi) sqrt(Sum_u E delta^2 x^2): K = 1: (2/pi) rms rms = E|delta|E|x|
  ratio, since sqrt(2/pi) E|delta||x|/(rms rms)... the one-use branch uses the exact E|g|E|x| (not the Gaussian
  scale mixture): match. Population-gradient branch (:776-779): `entries * folded_mean(mean, noise)` with noise from
  `_noise_f2`: the sign step's gain saturates at |mean| times entries (all entries aligned) when M is large.
- Time-axis inputs in this module: k = 1 only (C3 section 3); betas never enter the sign response (`calculus.py:1613` takes
  `betas`, `Elementwise.first_step` ignores them), eps = 0 (a missing stated premise, C3 S1), batch only through
  K = effective uses and `coherence`. The module has no engine caller on the coefficient path (C3 section 0.1, 4).
  The coefficient-path step-1 content is `validate.first_updates`/`first_scales`: `step_one_orders(...).update` at the
  damped step (QUOTED :2209-2215), and its eps crossing report (:2229-2246) that "the theory does not locate" where
  a step-1 gradient meets its eps (`EPS_DAMPED_ONSET`, `assumptions.py:906-914`). So the onset question
  (eps vs |G_1|) is by design left open: my (c) gives its batch law, eps sqrt(M) = O(1), but the engine's eps is sized
  at "the smallest gradient of its run", so an onset by construction does not damp.
- Compare. Exponent: match (max(fi - P_eff/2, fi/2); aligned fi). Constant: match to the equal-signal model
  (rho^2 + (1 - rho^2)/K); differs by O(1) for random signs. B dependence: engine refuses when P_eff grows along the axis
  (:2909), while the hand law is c^2 = max-plus(rho, 1/M): along B it is a power up to M ~ 1/rho then flat. A calculus
  with a saturating positions term would decide it; today it is Undetermined.
- Uncorrected Adam (bias correction off) CONJECTURE: first-step entry misses the factor (1 - b1)/sqrt(1 - b2) (= (M/D)^(p1 -
  p2/2)); `Elementwise.first_step` has no beta input; the engine may route this through `uncorrected_damped_moment`
  refusal (`sde.py:1201-1204`, C1 section 4); not read here.

## 2.3 The algebra, and the special cases passed through

Chain: entry(u) = sign (degree 0, exponent 0); action exponent = max(fi - P/2, fi/2) with P = positions exponent; positions
exponent = min(m, p_inf) where m = exponent of M and p_inf = exponent of 1/rho_p (a min of an exponent and a constant);
lr = mu - alpha - entry - action; eps scaling from the onset condition eps sqrt(M) = O(1) i.e. exponent(eps) = -m/2 (a
linear form in m); step 1 contributes no clock (k = 1: betas cancel), bias correction as a degree-0 factor. Hand-written
special cases the engine passes through: a) separate `first_step` (law propagation, numerics) and `step_entry` (exponents)
systems (C3 section 0.3); b) P_eff refused when growing (`validate.py:2909`) rather than min(m, p_inf); c) `damping=u`
declared rather than derived from eps sqrt(M) (`calculus.py:1653-1663`); d) `first_step` hooks per transform class
(Identity 1132, Elementwise 1613, Kronecker 2515, ...); e) `step_one_rank` / `first_step_reads_counts` special rank
reading; f) eps = 0 assumed unstated (C3 S1); g) bias correction state machine (`_bias_correction` :435-450) vs `second_moment_bias_corrected`
flags; h) the equal-signal P_eff and the Gaussian-input model, both stated in claims, not in `Derivation.stated`
for the layer. One time-scaling algebra over (k, M, eps, beta) reproduces the exponent parts if it carries: degree-0 steps,
min(m, p_inf), and the linear eps form; it cannot reproduce the constants (sqrt(2/pi), Gamma root, equal-signal c^2), which
are the numeric first-step module.

## Summary (8 lines)

1. Steps K = D/M, per-expert B_exp = M q and D_exp = D q (PROVED; BALANCED_EXPOSURE stated), so the slow beta2 window covers the same run fraction in steps and in expert data: 1 - beta2 = M/(c D), exposure-free.
2. Step clock vs data clock coincide up to the constant q for stationary routing; they differ only if the optimizer skips empty steps (grad None): then 1 - beta2 = (1/c) max(M/D, 1/D_exp), a max-plus floor the engine does not model.
3. Engine: `sde.py:1139-1140` shifts a clock by e (b + t) = 0 for (B/D)^p, so beta1/2, steps, horizon are exposure-free; matches mine; `torch_optim.py:376` steps stacked experts every step (step clock). Exposure enters only through noise B + e, mean gradient, displacement.
4. Papers: `complete_mue.md:158-166` gives B_exp, D_exp, eta' = eta sqrt(rho_B^exp/rho_D^exp), and states expert-side eps and 1 - beta factors are not given; mup_moe/moe_mss/deepseek/kimi state none; nobody treats B_exp < 1.
5. Missing premise (CONJECTURE): the sparse-event variance of v needs D_exp >> 1 (slow) or B_exp/(1 - beta2) >> 1 (fixed); nothing states it.
6. Adam step 1 at eps -> 0 is sign(G), update RMS = lr; Delta W x RMS = lr sqrt(n) rms(x) sqrt(1 + (2/pi)(n-1) c^2), c^2 = rho + (1 - rho)/M for equal signals: fresh CLT n^(1/2) const 1; in-batch M = 1 LLN n^1 const sqrt(2/pi); crossover n ~ (pi/2) P_eff.
7. Engine exponent max(fi - P_eff/2, fi/2) (`rules.py:368`) and `action_ratio` (`calculus.py:1651`) match; constants match only for equal backward signals (random signs give ~0.17 vs 0.5 at rho = 1/2, K -> inf); P_eff growing along B is refused (`validate.py:2909`) though min(m, p_inf) would decide it.
8. Time enters step 1 only via eps sqrt(M) (onset; eps ~ M^-1/2 matches `complete_mue.md:140`) and bias correction (cancels); the engine leaves the onset open by design (EPS_DAMPED_ONSET) and ignores betas in `first_step`.
