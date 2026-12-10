# ADV: adversarial referee of the round-1 files (G, O4a, O4b, O5a, O5b, O6, O7a, O7b)

Read/think only; nothing was run. Code facts are from origin/master (`git show`), fetched once. Arithmetic is by hand in the
text. Verdicts: CONFIRMED (re-derived), GAP (missing step), WRONG (error, corrected statement), UNCHECKED (why).
Sources not re-fetched: the P452/P450 files themselves (I judged the round-1 files against the engine code and my own
derivations, and took the refereed T4a/T4b statements only as the provers quote them).

## MUST-FIX (numbered; corrected statements)

1. **The V4.1/K3 forward is a random-limit program at init, far beyond the router and the indexer top-k** (new; no
   round-1 file draws it). Code: `deepseek.py:214,234` `kv = kv_norm(wkv(x))`, `wkv = Linear(d, 64)`; `:217-220,238` `wkv_c`,
   `wgate_c` -> `c_norm`; `:373-385` `wkv_global` -> `kv_global_norm`; `:184-185` indexer q,k `rms_norm`; `kimi.py:90,98`
   `wkv_a = Linear(d, 16)` -> `kv_norm`. Each is a **fixed-fan-out readout followed by an RMSNorm over its fixed output
   dimension**. Its pre-norm value is `n^{-1/2} zeta` (a CLT-scale Gaussian, zero TP limit), and the norm makes the output the
   scale-free random direction `sqrt(m) zeta/|zeta|`: an O(1) **random** limit, not a deterministic TP limit, whatever init
   scale the engine picks (G fact 8 states the gauge; nobody drew the consequence). Corrected statement: for V4.1 and K3 every
   TRAINED_CLT / rate claim is **conditional on the environment xi = (all such normalised fixed-fan-out readouts and the
   router rows)**; O5a T2's conditional-on-xi device covers only k = 0, and from step 1 these readouts are updated by
   functions of xi, so **no round-1 theorem covers any V4.1/K3 quantity at a trained step**. Dense Llama has none of this
   (verified, A6). Practical regime is the opposite of the theorem's regime: see A3(b) (crossover width n* = n0/(3 eps_norm)).
2. **O5a T1 / O5b Thm 1 (positive margin) have hypothesis (M) false for every shipped selection** at init (tied limit; O5b
   Prop 3 says so) **and at every later step** (A2: the router's step-1 logit change is a random limit, so the later margins
   are random, T2 is k = 0 only, O5-1 is open). T1 may be cited only for a selection whose limit scores are deterministic
   and separated; no shipped MoE/indexer arm qualifies. Also the "flip probability O(n^{-q/2})" holds only for a **fixed
   positive** margin; with a margin law having density p0 at 0 (fresh batches, random environment) it is
   `p0 sigma/sqrt(2 pi n)`, O6 Lemma S (hand-checked below): n^{-1/2}, not n^{-q/2}.
3. **Regime (b) is the engine's own default for every fully damped source, and it is random.** `EPS_DAMPED_ONSET`
   (`assumptions.py:901`): eps "sized at the smallest gradient of its run (both gradient scales)", i.e. at the CLT-scale
   init gradient of a zero-limit source. That is `e1 = 0` (O4b). The step-1 update is then Theta(1) and a nonlinear function
   of the init fluctuation, for **every** fixed eps/(CLT gradient) in (0, inf): the toy (A2) is exact. The router is such a
   source (golden `moe.txt:303`: eps `n^{-1/2}`, trained gradient `n^0`). Statement to state, not `TRAINED_CLT`:
   `RANDOM_LIMIT_ENVIRONMENT` with the size Theta(1). Explicit router law (sign regime, Gaussian token rows): after step 1
   `Delta logit_e = -eta sqrt(2/pi) G zeta'_e / sqrt(zeta'_e^T G zeta'_e)` (G = limit token Gram, zeta'_e the CLT-scale
   router gradient coefficients), 0-homogeneous in zeta', non-degenerate for every T.
4. **O4b V3/Thm 1(i) "PROVED (class K)" proves nothing for the release models.** Class K excludes elementwise products of
   two vectors (SwiGLU: all three models) and softmax attention (all three). For them the result rests on (WS), which O4b
   says is not proved. Relabel: CONDITIONAL on (WS) for all three release models. O4a D1 "PROVED" is conditional on H5,
   which only the unimplemented `RSDecide` certifies; relabel likewise.
5. **O7a Cor 1.3 / O7b Prop 1.4 mechanism (beta proportional to rho0) is not general.** It holds when the only step-1
   fluctuation is in the scalar loss factors (one hidden layer, frozen readout: the CE1 model). In a deeper network the row
   carries Lemma-R coefficient fluctuations (Onsager `d_n = d0 + n^{-1/2} zeta_d`), giving `beta_i = zeta_d psi'(h_i) psi(h_i)`,
   not proportional to `rho0_i = chi psi'(h_i) b_i`. Then Thm 1 applies with `a = B_eff`: exponent -1/2 iff `B_eff >= 2`
   (sqrt(log) at 2, and the log power is 3 not 1 for `psi' * b` rows), and **-1/4 at `B_eff = 1` even with every loss factor
   live** (hand check A4). Correct the engine-map row "step-1 update, all live: -1/2 exactly, no log". For LM batches
   `B_eff` is large, so the exponent survives; the premise is `B_eff >= 3` of independent live positions, not "all live".
6. **Fixed-Q asymptotics vs the release regime.** Every (RS) Gram is over Q = (batch x positions x steps) retained queries;
   the release has Q >= 8192 (trace batch 8 x seq 1024) against widths <= 2048: the finite-n Gram has rank <= n < Q. The
   theorems are n -> infinity at fixed Q. State `n >> Q` (the engine's own `PRODUCT_SCALE_COEFFICIENT` text says
   `d* >= 4Q - 2`) as a premise, not a footnote; none of the files do.
7. **Fixed-eps~ asymptotics reached iff `eps/rms(gradient entry) >> n^{-1/2}`** (A8). Give the engine this formula; it
   reads the measured ratio, no invented magnitude.
8. O6 flag H-rect is **dischargeable** (rational-ratio blocking, A6); O6 Prop 4 and Cor 5 stand (A7). No must-fix there beyond
   Lemma-L bookkeeping: say that (T) (Thm 3) stays unrefereed.

## Verdict table

| Claim | Verdict |
|---|---|
| A1 routers: logits n^{-1/2}, tie at the TP limit, init pattern uniform, CE-A (1/2 Bern(2/3)), CE1 (Bern(1/4)) | CONFIRMED, with corrections: (i) uniform at any init scale (exchangeability), not an effect of n^{-1/2}; (ii) "no deterministic TP limit" only for pattern-dependent reads (O5b Lemma E: symmetric one-token reads are deterministic); (iii) MUST-FIX 1 |
| A1 engine arm uses the derived router init | CONFIRMED (`arms.initialize` -> `traced.init_`; `frontend.init_plan`: `moved(rule.init_std, ratios, ., base std)`); SP/mup arms use `ordinary_init_std` (not read) |
| A2 O4b toy, four gamma rows; O4a gamma = 1/2 | CONFIRMED (re-derived); applies to the router (MUST-FIX 3) |
| A3 O5a T1 / O5b Thm 1 | GAP: hypothesis (M) vacuous for the shipped models; 0/0 wider than the indexer; rate statement conflates fixed vs random margins; (RS) for selected-token Grams CONFIRMED branch-uniform at first use only |
| A4 one-level exponent -min(a,2)/4, Adam formula | CONFIRMED (re-derived). Cor 1.3: GAP/WRONG as general. CX2 3/8 CONFIRMED. CE-N CONFIRMED (arithmetic), realisability OPEN, correctly scoped. CX4 CONFIRMED, but a<1 is not release-relevant. "Three features needed": CONFIRMED for zero-limit reads, mechanism of feature 1 wrong |
| A5 (RS) not necessary: O4a CE-A1 (3 vs 2), O4b CE-B | CONFIRMED both. Exact rewrite A2: CONFIRMED; Psi_a legitimate Outer kernels with Lipschitz (not C^{1,1}) dependence on the damped scalars |
| A6 dense Llama: fixed head_dim, W_Q/W_K not damped | CONFIRMED against `llama.py` and `HEAD_AVERAGED_SCORES`; block-row/rectangular extension: reduction exists |
| A7 O6 Lemma L, Thm 1-3, Prop 4, Cor 5, exact-repeat | CONFIRMED (Thm 3 conditional on (T), as stated) |
| A8 practical regime | formula given; asymptotics not reached for the router at any width; others depend on the measured ratio |

## A1. Routers

Code: `deepseek.py:114,126` `router = Linear(d, E)`, `scores = sqrt_softplus(router(x))`; `kimi.py:155,166` sigmoid scores;
`balance` is `register_buffer(zeros)` and never written (G fact 11; I did not re-grep). Golden `moe.txt:4,15`: `sigma = n^-1`,
`forward W_router: n^(-1/2)`. Arithmetic: logit = `sum_i w_i x_i`, `w_i ~ N(0, c^2 n^-2)`, `x_i` O(1): sd `c n^{-1/2}`. Engine arm: `arms.py:109-130`
(`initialize` -> `_draw` -> `traced.init_(model, rules, scale, confirmed)`); `frontend.py:init_plan` scales the module's own base
std by the derived ratio power (`moved(rule.init_std, ratios, ., value)`), so std = `std_base n0/n`. Logits at width n:
`std_base (n0/n) sqrt(n) = O(n^{-1/2})`. CONFIRMED: the release Engine arm is the derived router init.

Exchangeability argument (any scale): rows `w_e` iid, `b = 0` -> ranking of `(zeta_te)_e` is uniform over orderings, so the
top-k pattern is uniform over C(E,k) patterns for one token at every n and every init scale. O(1) logits (SP) give the same
pattern law; they differ only in that the **weights** then depend on zeta at O(1). So the tie is not caused by the n^{-1/2}
scaling; the engine rule only makes the weights equal (1/k) at leading order.

Hand checks of the counterexamples.
- O5b CE1: E = 8, k = 2, `P(expert 1 selected) = C(7,1)/C(8,2) = 7/28 = 1/4` for every n; Bernoulli(1/4): var `3/16`,
  sd `0.4330`, sd/mean `sqrt 3`. CONFIRMED.
- O5a CE-A: `d_t = zeta_{t1} - zeta_{t2}`, `Var d_t = 2`, `Cov(d_1,d_2) = 2 rho` (one rho per expert), corr `= rho = 1/2`.
  `P(sign d_1 = sign d_2) = 1/2 + arcsin(1/2)/pi = 1/2 + 1/6 = 2/3` (= `1 - arccos(1/2)/pi`). Same expert: `Theta_n = x_1^T A^T A x_2 / n
  -> rho`, because `E[A^T A]_{ij} = sum_k E[A_ki A_kj] = delta_ij n (1/n)`. Different experts: independent isotropic, `O_P(n^{-1/2})`.
  `Theta_n => (1/2) Bern(2/3)`, mean `1/3`, var `(1/4)(2/9) = 1/18`. CONFIRMED. (Relevant only because the read is not
  permutation-symmetric across experts' *joint* use by two tokens.)
- O5a CE-B: `max(zeta_1, zeta_2)` mean `1/sqrt pi`; `sigma(x/sqrt n) = 1/2 + x/(4 sqrt n)`; limit mean `1/(4 sqrt pi) = 0.141`. CONFIRMED.

Corrections. (i) "No deterministic TP limit": false for permutation-symmetric one-token reads (O5b Lemma E: `Theta^{sigma pi} =
Theta^pi`); true for pattern-dependent reads and for any read through token overlaps (T tokens: the overlap type is random;
relative spread plausibly `~T^{-1/2}`, O5b O5-7, unproved). The sentence in the brief should say "pattern-dependent reads". (ii) The unconditional
law of a symmetric read can still be non-Gaussian (O5a T2(c): `grad_c Theta . G^{1/2} xi` term), size n^{-1/2} unchanged. (iii) K3 has no AdamW arm (G fact 12);
for Muon on the router the polar factor is 0-homogeneous in the gradient, so the random regime of MUST-FIX 3 is automatic
(not derived here; UNCHECKED which optimizer K3's router takes).

## A2. Router eps and the damped-source toy

Engine reading (`EPS_DAMPED_ONSET`, `EPS_BELOW_TRAINED_GRADIENT`, `assumptions.py:901-923`) plus golden
`moe.txt:303,324`: router lr `n^-1`, eps `E^{-1/2} gran^-1 n^{-1/2}`, trained-scale gradient `E^{-1/2} gran^-1 n^0`. Init
gradient entries `G_{e,i} = sum_t g_te x_ti`, `g_te = s'(l)/S (<dy_t, v_e> - sum_f w_f <dy_t, v_f>)`; at init `dy_t` (through the
readout, entries ~ n^-1) is independent of the expert outputs `v_e`, so `g_te` is a zero-limit scalar, entries `n^{-1/2}` of
the trained scale. eps = `n^{-1/2}` = that CLT scale. **Regime (b), `e1 = 0`. The claim applies to the router.** Unselected
experts have gradient exactly 0 (`Q(0) = 0`).

O4b toy re-derived. `b_i, c_i` iid N(0,1), `theta = n^-1 sum b_i c_i`, loss `theta^2/2`, `g_i = theta c_i / n = n^{-3/2} zeta c_i`
(`zeta = sqrt n theta`, Var 1). First Adam step (bias-corrected, `m^ = g`, `v^ = g^2`): `Q(g_i) = g_i/(|g_i| + eps_n)`,
`eps_n = eps~ n^{-1-gamma}`, update `theta' = theta - eta n^-1 sum c_i Q(g_i)`. Divide by `n^{-3/2}`:
`Q = zeta c_i/(|zeta c_i| + eps~ n^{1/2-gamma})`.
- gamma = 0: `Q = g/eps - R`, `|R| <= g^2/eps^2` (`x/eps - x/(|x|+eps) = x|x|/(eps(|x|+eps))`); `theta' = theta(1 - eta/eps~) + O(n^-1)`: CLT. OK.
- 0 < gamma < 1/2: `theta' = theta - (eta/eps~) n^{gamma-1/2} zeta (1+o(1))`, remainder relative `n^{gamma-1/2} -> 0`: Gaussian at rate `n^{-(1/2-gamma)}`. OK.
- gamma = 1/2: `theta' -> -eta h(zeta)`, `h(t) = E[t c^2/(|t||c| + eps~)] sgn`: `h(0.1 eps~) <= 0.1`
  (since `E c^2 = 1`, `|zeta c|/(|zeta c|+eps~) <= |zeta c|/eps~`); `h(100 eps~) >= (10/11) E[|c| 1_{|c| >= 0.1}]
  >= (10/11)(0.7979 - 0.1 * 0.0797) = 0.718` (`100c^2/(100|c|+1) = |c| * 100|c|/(100|c|+1) >= |c| 10/11` for `|c| >= 0.1`).
  Both events have positive probability: **no limit constant**. OK.
- gamma > 1/2 / eps = 0: `theta' = theta - eta sgn(theta) A_n`, `A_n -> sqrt(2/pi)`; `|theta| < eta A_n` w.h.p., `P(theta' > 0) = 1/2`
  by symmetry at every n. OK.

O4a's gamma = 1/2 row ("nonlinear in Z, Theta(1)") and gamma > 1/2 row ("sign(Z), mixture") agree with these (same
convention eps_n/s_n = n^{-gamma}; regime (b) is gamma = 1/2 in both).

Router transcription (my derivation, not in the files). Rows of `x` over i: `x_{.,i} ~ N(0, G)` (T tokens), `g_i = zeta'^T x_{.,i}`.
Sign regime: `E_i[sgn(g_i) x_ti] = sqrt(2/pi) (G zeta')_t/sqrt(zeta'^T G zeta')` (Gaussian regression `E[X sgn Y] =
sqrt(2/pi) Cov(X,Y)/sd Y`). T = 1: `Delta logit_e = -eta sqrt(2/pi) sqrt(G) sgn(zeta'_e)`: independent coin flips per expert; experts with equal sign
tie again, broken by the n^{-1/2} fluctuation (a second random level). Fixed eps~: `h`-type nonlinear function of zeta'. So the MoE
arms have a random limit **even if the init selection had no tie** (e.g. an SP-type O(1) bias separating experts at init is
irrelevant after step 1 because the step is Theta(1) and random). The toy is faithful: fully damped source (all gradient factors
zero-limit), one step. Caveat: the toy has one scalar zeta; the router has the T x E matrix zeta' (not external constants:
it is a program moment, O5-1).

## A3. Positive-margin top-k (O5a T1, O5b Thm 1)

What is right. Lemma 2.1 / Lemma K / Lemma C (partition by pattern) are correct and elementary. Level classification (scalar-level over
fixed index sets) is right for all release selections at fixed width config.

Gaps.
(a) **Premise (M) is empty for the release models**: routers tie at the limit at init (O5b Prop 3); the indexer's scores are
random-limit (below); and after step 1 the router logits are a random limit (A2), so the "limit gap" is a random variable. T1
is a theorem about a different object (deterministic separated limit scores). Conditional-on-xi versions need the xi-external-
constant device, valid for init only (O5a T2 scope; O5a-2, O5b O5-1 open).
(b) **0/0 is not only the indexer** (MUST-FIX 1) and the theorem regime is never reached: `rms_norm(x) = x/sqrt(ms(x) + eps_norm)`,
`eps_norm = finfo.eps` (torch default for `F.rms_norm`/`nn.RMSNorm`: 1.19e-7 fp32, 7.81e-3 bf16; which dtype the executor runs the norm in: UNCHECKED).
At fixed `eps_norm` and n -> infinity the pre-norm readout has `ms_pre = n0 ms(x)/(3n)` (module-default std `1/sqrt(3 n0)` scaled
by `n0/n`; assumes the traced base module has the default init) -> 0, so `q -> 0` deterministically (kv = 0, uniform attention):
a different limit program than the scale-free regime. The transition is `ms_pre = eps_norm`, i.e. `n* = n0/(3 eps_norm)`:
n0 = 512 gives `1.4e9` (fp32), `2.2e4` (bf16). At every release width (<= 4096) `ms_pre in [0.04, 0.33] >> eps_norm(fp32)`: the run
sits in the scale-free random-direction regime, which no theorem covers. O5a-1's "decide whether eps_norm turns q -> 0" is thus decided: only for n >> n*.
Indexer score at the scale-free regime: `q^, k^` independent, uniform on the sphere of radius `sqrt 32`; `u = q^.k^/sqrt 32 = sqrt 32 cos(theta)`,
`sd(cos) = 1/sqrt 32` so `u ~ N(0,1)`-like with positive density at 0: the relu pattern and the ranking are random at O(1), not a TP scalar.
(c) **Rate statement.** T1(a) `(2 C_q/m)^q n^{-q/2}` is for a fixed `m > 0`. O6 Lemma S hand check, re-done: score difference `= g + sigma n^{-1/2} Z`,
`P(flip) = integral_0^1 Phibar(sqrt n g/sigma) dg = (sigma/sqrt n) integral_0^{sqrt n/sigma} Phibar(u) du -> sigma/sqrt(2 pi n)`
(`integral_0^inf Phibar = E Z^+ = 1/sqrt(2 pi)`) for `g ~ U(0,1)`; with margin density `p0` at 0: `p0 sigma/sqrt(2 pi n)`.
L^1 error `~ n^{-1/2}`, L^2 error `~ n^{-1/4}` (each flip O(1)). Expected flipped tokens per batch `T L p0 sigma/sqrt(2 pi n)`
(T tokens, L layers): at T = 8192, n = 2048, p0 sigma ~ 1: ~ 0.9% of tokens per layer, ~ 75 tokens per layer per step. Their per-token
effect on a batch-averaged scalar is `~ 0.9% x O(1)`: the same order as the CLT term `n^{-1/2} Sigma^{1/2}`, i.e. a **centring bias of CLT size**
unless T fixed and n -> infinity. So T1(c) "centring at the TP limit, rate O_P(n^{-1/2})" is true only as `P(no flip) -> 1` at fixed T.
(d) (RS) for selected-token Grams: CONFIRMED for first use (O5b Prop 4 remark): the retained family `{x_t : t in S_e}` has a Gram that is a principal
submatrix of the token Gram, nonsingular if the full one is. Later steps are pattern dependent (queries `x_t^{(k)}` that moved by pattern-dependent amounts);
branch-uniform (RS) is O5-2, open. Zero-loss tokens (ignored labels) have zero cotangent and are absent, not zero queries: OK.
(e) Relu plateau: CE-C/CE4 fine: the output atom (`P(I_1 = I_2 = 0) = 1/4` for two keys, one head) is not a wall of the argument. Not a gap.
(f) Indexer trained by its own KL on detached inputs (`deepseek.py:155-191`): its gradient factor is the random-limit pattern `1{u > 0}` and target; the update direction
after step 1 is a deterministic function of xi, the init randomness of wq washed out (pre-norm init `~n^{-1/2}`, update Theta(1)).

## A4. Vector exponents after a discontinuous level (O7a, O7b)

Re-derivation of the shared formula. Step-1 row output `y_i = -eta F_tau(rho_i)`, `|F_tau|^2 ~ kappa^2/max(|rho|, tau)^2` (O7b Cor 3, from
`m(s) = E[Q_1(s z) z]`, `0.385 min(s,1) <= m <= min(s, sqrt(2/pi))`; I re-checked `g(s) = E[z^2/(1+s|z|)] >= 1/(1 + s E|z|^3)`, `E|z|^3 = 2 sqrt(2/pi) = 1.596`). With `kappa = eps w`,
`P(|rho0_L| <= t) ~ t^a`, `M = max(tau, eps)`: `E y^2 ~ eps^2 [M^{-2} P(T <= M) + integral_{T > M} T^{-2} dP] = eps^2 M^{a-2}` (a < 2), `eps^2 log(1/M)` (a = 2),
`O(eps^2)` (a > 2). With `tau = n^{-gamma}`, `eps = n^{-1/2}`: rms exponent `-1/2 + gamma(2-a)/2` for `gamma <= 1/2`, `-a/4` beyond. CONFIRMED; equals
`-1/2 + (1/2) min(gamma, 1/2)(2 - min(a,2))`. Closed form at a = 1 (density p at 0): `integral eps^2 dA/(max(|A|,tau)^2 + eps^2) p
= p [2 tau eps^2/(tau^2+eps^2) + 2 eps (pi/2 - arctan(tau/eps))] -> 4 p eps^2/tau (tau >> eps), pi p eps (tau << eps)`: crossover `tau ~ eps = n^{-1/2}`. OK.
The two files agree because they share T4b's Cor 3 / Prop 3.2; the agreement is not independent evidence, but I found no flaw in the shared step
(0-homogeneity of F on Gaussian columns; common factors cancel in `rho0` and `beta` only if `beta` carries the same factor: true at step 1 for backward rows
`psi'(h) * (...)`, false at step >= 2 where `h' = h + y`).

CX2 (3/8): `F = rho_2/|rho|`, `dF/d rho_2 = rho_1^2/|rho|^3 = cos^2 phi/r`; `E D^2 = eps^2 E[cos^4 phi] integral_{2 eps}^inf e^{-r^2/2} dr/r` with `E cos^4 = 3/8`
(uniform phi) and `integral_c^inf e^{-r^2/2}dr/r = log(1/c) + O(1)`: `(3/8) eps^2 log(1/eps)`. CONFIRMED; `P_n D^2 = (3/16) n^{-1} log n`.

CE-N (-1/8). `B^2 = eps^2/(a^2+eps^2)`, `a^2 + B^2 = (a^2(a^2+eps^2)+eps^2)/(a^2+eps^2)`, `B^2/(a^2+B^2) = eps^2/(a^4 + eps^2 a^2 + eps^2)`; `a = sqrt(eps) x`:
`= 1/(x^4 + eps x^2 + 1)`; `E v^2 = (2/pi) phi(0) sqrt(eps) integral dx/(1+x^4) = (2/pi)(0.3989)(pi/sqrt 2) sqrt(eps) = 0.5642 sqrt(eps) = sqrt(eps/pi)`;
rms `0.751 n^{-1/8}`. At eps = 1e-4: `E v^2 = 5.6e-3`. CONFIRMED. Scope: violates (FI) (the level-2 live argument is the same `a`), so it does not contradict O7a Thm N; both
files say so. Realisability in a trajectory: I agree with O7b 8.4: at step 2 the live argument is `psi'(h + y^{al})` with `y^{al}` the Theta(1) aligned shift (zero at `h = g* -+ a`),
disjoint from the level-1 zero set, so coincidence needs `a = 0`. Matrix products between levels (layers) re-randomise rows, giving (FI). The risky nesting is same-tensor, multi-step: O7b Lemma 5/Thm 4
(`alpha_Pi` of block products), not O7a's "no loss with depth" table row, which must be restricted to levels separated by a MatMul.

CX4 (`-a^j/4`, a < 1): `P(sign(x+mu) = 1) = 1/2 + mu^a/2` for density `(a/2)|t|^{a-1}`, `E Y = mu^a`; flips `D_i != 0` iff `x_i in (-mu, 0)`, `p = mu^a/2`;
`mu^{(j)} = (eps zeta)^{a^j}`; `P_n|D|^2 = 4 q_j = 2 mu^{a}`: rms `n^{-a^j/4}`. CONFIRMED. a < 1 means a zero of order > 1 of the multiplier; SiLU/GELU have simple zeros, so not
release-relevant. Needs `n eps^{a^j} -> inf`: ok.

Attack on Cor 1.3 (MUST-FIX 5). Claim: perturbation `beta = Lambda rho0` costs `O(eps)`; with every `chi0_u != 0` the step-1 update is covered. The segment argument is right
(`|rho_s| >= (1-C eps)|rho0|`, `|grad F| <= K/|rho|`). The premise fails in a network with a second weight matrix after the layer: `b_u = W_2^T delta^{(2)}_u`,
Lemma R: `b_{u,i} = chi_u [s e_i + d x_{u,i} + ...]`, `d_n = d0 + n^{-1/2} zeta_d`. Then `delta_{u,i} = psi'(h_{u,i}) b_{u,i}`, `beta_{u,i} = zeta_d psi'(h) psi(h)`
(common factor `psi'(h)` cancels, but `psi(h) != b`). Hand check at `B = 1` (single live position, all loss factors live, sign update): `y_i = -eta sgn(delta_i) E|sigma|`; flip iff `b` between `0` and
`-eps zeta_d psi(h)/chi`: `P(flip) = eps |zeta_d| E|psi(h)| p_b(0)/|chi|`, so `P_n D^2 = 4 P(flip) ~ eps`: rms `n^{-1/4}`. With `B_eff >= 2` independent live positions `a = B_eff`, `-1/2` (log^3 at 2).
For the **zero-limit reads of O7b** the conclusion is right by Prop 1.3/1.4 (a read uncorrelated with all live columns has `kappa = O(eps)` in every row, so `|y_i| <= O(eps)`
uniformly, independent of `rho0`): "three features needed" (dead position, `alpha < 2`, read correlated with the dead column) is CONFIRMED for zero-limit reads (dead position is then
definitional: a read correlated at O(1) with a live column is aligned, not zero-limit). What is not general is Cor 1.3's reading of the **aligned** vector deviation `y - y^`.

SiLU/SwiGLU rows. Per position `u`, `P(|rho_u| <= t)`: tanh `psi'`: super-polynomial (a = inf); SiLU hidden `psi'(h) b`: product of a simple-zero factor and a Gaussian: `~ t log(1/t)`
(a = 1, one log); SwiGLU gate branch `SiLU'(a) c b`: `t log^2`; up branch `SiLU(a) b`: `t log`. For `B_eff` independent positions `P(|rho| <= t) ~ t^{B_eff} log^{B_eff (k-1)}`, so
`a = B_eff` up to logs; at `B_eff = 2` the integral gives `eps^2 log^{2k-1}(1/eps)` (`log^3` for k = 2) not CX2's `log`; exponent unchanged. Shared-input positions: the common
`psi'(h)` factors out of both `rho0` and `beta` at step 1 (homogeneity): `a` = number of distinct Gaussian backward coordinates. CONFIRMED.

## A5. (RS) not necessary

O4a CE-A1. `Z = n^{-1/2} x^T v`, `x' = x + n^{-1/2} Z u`, `Theta = <Wx', Wu>/n = T_1 + n^{-1/2} Z ||Wu||^2/n`, `T_1 = x^T A u/n`, `A = W^T W`.
`E[T_1^2 | W] = ||A||_F^2/n^2`; `E||A||_F^2 = n E(chi^2_n/n)^2 + n(n-1) n (1/n^2) = n(1 + 2/n) + (n-1) = 2n + 1`; `Var(sqrt n T_1) -> 2`; `||Wu||^2/n -> 1`;
`E[Z T_1] = 0`. `sqrt n Theta => N(0, 3)`; frozen reading `Wx' := Wx` gives `N(0,2)`. Limit Gram of `(x, x')` singular. CONFIRMED: the frozen-tensor CLT is wrong by an O(1) factor.
O4b CE-B. `h' = h - mu theta_0 g` exact; `x' - x = -mu theta_0 v + r`, `|r_i| <= 0.39 mu^2 theta_0^2 g_i^2` (`|tanh''| <= 0.77`); `W_2` independent of `(v, r)`;
`n^{-1}||W_2 v||^2 = sigma_2^2 ||v||^2/n (1 + O_P(n^{-1/2}))`; `|n^{-1}<W_2 r, W_2 v>| <= ||W_2||_op^2 ||r|| ||v||/n = O(1) n^{-1/2} n^{1/2}/n = O(n^{-1})`;
`sqrt n Theta => N(0, mu^2 sigma_2^4 m^2)`, `m = sigma_1^2 E sech^4(sigma_1 Z)`. `(x, x', v)` queries to `W_2`: `x' -> x`, `x' notin span{x, v}` exactly: (RS) fails, CLT holds. CONFIRMED.
O4a Lemma A2: `Q(g^N + sum chi_a gamma_a) - Q(g^N) = sum chi_a Psi_a`, `Psi_a = integral_0^1 grad Q(g^N + s g^V) ds . gamma_a`: exact (FTC on `s`). Legitimacy as an Outer kernel: `Psi_a` is a
function of the pair rows `(g^N_ij, gamma_a(i,j))` **and of the scalars `chi_b`** (through `g^V`): allowed in T4a (O) as a scalar parameter `theta`, but then `Psi_a` is Lipschitz, not C^{1,1}, in `chi`
(`grad Q` Lipschitz). So Thm B (pseudo-Lipschitz kernels) applies to the rewrite (rate), and the CLT needs the linear-update case (D2(i)) or Lemma N, exactly as O4a states. The rows `D_a(i) = n^{-1} sum_j Psi_a(i,j) x_j`
are Outer outputs of earlier rows. GAP only in H5 (rescaled (RS)) being an assumption certified by an unimplemented decider (MUST-FIX 4). Other O4b items: Thm 1(ii) CONDITIONAL on (TL)/(PB) as stated; L3 proof correct.

## A6. Dense Llama, head blocks, non-square

Code (`llama.py:22-50`): `heads = width//64`, `kv_heads = max(1, heads//4)`, `wq: width -> heads*64`, `wk, wv: width -> kv_heads*64`, per-head parameter-free `F.rms_norm(q, (64,))`, `rotary`,
SDPA default scale `1/sqrt(64)`, GQA. Each head's score `q^.k^/8 = 8 cos(theta)`, `sd(cos) = 1/8`: O(1) random per head, not vanishing, not `H_unif` (that is `<q,k>/n`, P450 only).
Engine text confirms the layout: `HEAD_AVERAGED_SCORES` (`assumptions.py` ~1844): "a growing retained score axis (heads, positions) at a fixed contracted size d". Gradient: `dL/dq_{t,(h,c)} = sum_s (dL/ds_{h,ts}) k^_{s,c}/8`,
`dL/ds_{h,ts} = p_{ts} <dO_{t,h}, v_{s,h} - vbar_t>`: a contraction over the 64 fixed channels of one head, sizes `sqrt(64)/n x O(1)`: the **same order as W_V's** entry gradient `p dO z`. The odd-in-readout mean over heads
vanishes but each row has an O(1) random amplitude; Adam on `G_ij = delta_i z_j` moves `W z'` through `E_j[sgn(z_j) z'_j]`, coherent in the correlation of `z'` with `z`, independent of the row's mean. So W_Q/W_K are **not
damped** and no zero-limit source exists in dense Llama; (RS) holds on the Grams of `(z, z')` as for any hidden matrix. CONFIRMED (G, O4a F, O4b V11). qk-norm acts on hidden-matrix outputs (positive energy O(1)): no 0/0, unlike V4.1/K3.

Block-row extension (the brief's question): **reduction exists.** Write `H = n/64`, `q^{(c)} in R^H` (c = 1..64), `q^{(c)}_h = q_{(h,c)}`. `W_Q^{(c)} in R^{H x n}`: rectangular with ratio `1/64` (`p = 64`).
General rational ratio `m/n = q/p`, `p | n`, `N' = n/p`: partition input coordinates into `p` blocks and output into `q` blocks of size `N'`; `W^{(ab)} in R^{N' x N'}` iid `N(0, sigma_b^2/N')`, `sigma_b^2 = sigma^2/p`;
`y^{(a)} = sum_b W^{(ab)} x^{(b)}`. The rectangular program **is literally** a square-matrix program with `p q` independent Gaussian matrices on `N'` iid super-rows (an n-type vector becomes `p` program vectors, an m-type `q`; coordinatewise
Nonlin acts per block; Moments `(1/n) sum_i tau(x_i) = (1/p) sum_b (1/N') sum_i tau(x^{(b)}_i)`; Outer updates are blockwise; transposed uses `W^{(ab)T} u^{(a)}`). (RS) at `W^{(ab)}`: Gram of `{x_k^{(b)}}_k`, whose limit equals the original limit Gram of `{x_k}`
by exchangeability of the n coordinates: so (RS) transfers verbatim. Per-head objects (rms_norm over c, RoPE pairs, `q_h.k_h`, softmax over keys, value mixing) are Nonlin of 64 program vectors **coordinatewise in h**: no sum over h, no Outer. GQA (4 query heads
share a kv head): take the super-row to be the kv group (4x64 q-coordinates, 64 k, 64 v): ratio blocking again. SwiGLU `11/4` (`p = 4, q = 11`), V4.1 `d/2, d/4`, MoE `ff = d/2/g`: all rational with divisibility enforced by the constructors
(`width % 4`, `% head_dim`). Needs: rational ratio, divisibility, coordinate-dependent structure (RoPE frequency by channel, per-channel gains) indexed by the *vector* label c, not the row. **Obstruction only for non-rational/growing ratios and
fixed fan-out** (V4.1 `wkv: d -> 64`, router): those are readouts (initial-vector rows), handled as in MUST-FIX 1, not as square blocks. So O6's H-rect flag is discharged for Llama and the hidden matrices of V4.1/K3.
Constants grow with the number of blocks `p q` (4096 for W_Q at head_dim 64): finite, but multiply the effective Q of MUST-FIX 6.

## A7. O6

Lemma L. (L1) `P(E_n) = integral p_n d nu` (Fubini), `limsup (1 - p_n) <= a` a.e. gives `limsup(1 - P(E_n)) <= integral a d nu` by reverse Fatou (dominating 1, finite nu). (L3): `G_M(delta) = limsup_n P(a_n|X_n - c| > M | delta)`
Borel, in [0,1], nonincreasing in M, `-> 0` a.e.; dominated convergence `integral G_M -> 0`; reverse Fatou bounds the unconditional limsup. No uniformity in `delta` is used or needed. (L4): `E[f(X_n) g(D)] = integral g kappa_n(f) d nu -> integral g mu(f) d nu`
by DCT for bounded Borel g. CONFIRMED. Thm 1 (stable CLT, centring `Theta^(D)`, variance mixture), Thm 2 (O_P rate): CONFIRMED given T4a Thm A per delta (Prop M1: coordinatewise medians converge to a point-mass limit; M2: characteristic function limit Borel).
Thm 3: CONDITIONAL on (T) (Borel coupling kernel by the transfer theorem), unrefereed: agreed.

Prop 4 ("`n^{-1/2}` attained iff `nu(Sigma = 0) = 0`", `Theta^ = 0` a.e.). `P(sqrt n |Theta_n| < c) -> E[2 Phi(c/Sigma^{1/2}) - 1]` with the convention value 1 on `{Sigma = 0}` (L4 + portmanteau, boundary `{|x| = c}` null for
`N(0, Sigma)`, `Sigma > 0`; on `{Sigma = 0}` the limit is a point mass at 0 and `P(|.| < c) = 1`). As `c -> 0` the expression decreases to `nu(Sigma = 0)`; "attained" (for each eta a c with `liminf P(sqrt n|Theta_n| >= c) >= 1 - eta`) iff `nu(Sigma = 0) <= eta`
for all eta. Cannot break it: Ex E1 (atom at `xi = 0`, Theta_n = 0 exactly, `nu(Sigma=0) = 1/2`) is a hand-checked witness of necessity, E2 (`E_nu Theta^ = 0`, `Theta_n = ybar Lambda_n`) of the `Theta^ = 0` a.e. requirement. CONFIRMED.
Practical note: LM data have atoms (repeated token ids), so `nu(Sigma = 0) > 0` is possible only for fully degenerate batches; negligible, but the engine must state it (O6-4).

Cor 5 (exponent-level discharge of `trained random backward independence`). Lower bound for retained `g`: `R_n >= s^2/(sigma^2 ms(g)) = ms(g - T c)/ms(g)` (other terms nonnegative; `e` fresh, independent of earlier rows in L^2(P)): fine. Exact-repeat bound: `g = sum_j a_j t_j`,
`h = sum_j a_j h_j`, `h_j = V_{<j} c_j + F_{<j} d_j + s_j (e_j - F_{<j} beta_j)`; with `j*` the last j with `a_j -> abar_j != 0`, the coefficient of `e_{j*}` in `h` is `abar_{j*} s_{j*}`; every other surviving term (j < j*) is measurable w.r.t. coordinates created
before `e_{j*}` (forward inputs `F_{<j}` precede query j in program order; terms j > j* carry `a_j -> 0` and vanish in the limit). So `ms(h) >= abar^2 s_{j*}^2 > 0`, `s_{j*}^2 = sigma^2 ms(t_{j*} - Pi_{<j*} t_{j*}) > 0` by (RS). I looked for a cancellation counterexample:
`g = t_1 - t_2` (`W^T` linear): `||W^T(t_1 - t_2)||^2 ~ sigma^2 ||t_1 - t_2||^2 > 0`; cancellation needs forward queries of `W` that precede and reproduce `e_{j*}` (the "out of order square W0" case the text already excludes: program order only). Holds as stated.
One caveat to carry: the coefficients `a_j` of an "exact combination" must be program scalars; at finite n they carry `O(n^{-1/2})` dependence on later vectors, which the limit ignores (fine for the in-probability bound, not for a sup over steps).
Corollary 6 (sums at fixed U): fine, `ms(g_Sigma) > 0` is the content.

Where Cor 5 stops (do not claim more): coefficient `r^` generally `!= 1` (1 + rho example `W^T W x`, `||h||^2/||x||^2 -> 2 sigma^4` at ratio 1: Marchenko-Pastur second moment `1 + 1`: re-checked); growing Q; fixed K, B (MUST-FIX 6).

## A8. Practical regime

Lemma Q: `Q_eps(x) = x/(|x|+eps)`, `Q' = eps/(|x|+eps)^2 <= 1/eps`, `|Q''| <= 2/eps^2`, jump `-+2/eps^2` at 0. Every T4a/T4b constant scales as a power of `eps~^{-1}` where `eps~ = eps/s_n`, `s_n` = rms of the Adam input (history `sqrt(v^)`) entries
of the group at the step read. Two ratios:
- `r = rms(training-scale gradient entry)/eps` (so `eps~ = 1/r`);
- `kappa = eps/rms(CLT-scale init gradient entry of a zero-limit source)`.
Fixed-eps~ asymptotics (rate n^{-1/2}, Thm A/B) require the Taylor remainder `(Delta g/eps)^2` with `Delta g/g ~ n^{-1/2}` to be small: **`r n^{-1/2} << 1`, i.e. `n >> r^2`**; crossover width `n_c = (rms(g)/eps)^2` (CE1 crossover `eps~ ~ n^{-1/2}`).
Reading rule from O7a/O7b with `gamma_eff = log r/log n`: vector rms `= n^{-1/2} r^{(2-a)/2}` for `1 <= r <= n^{1/2}` (a < 2), `n^{-a/4}` for `r >= n^{1/2}`; a = 1: `n^{-1/2} sqrt r` then `n^{-1/4}`; scalars `n^{-1/2} r^{1-a}` (a < 1). Release check: with eps = 1e-8 (G fact 12), `n_c = (rms(g)/1e-8)^2`;
at n = 2048 the asymptotics hold only if `rms(g) << 45 x 1e-8 = 4.6e-7`; whether the release gradients are below that is a measurement (not asserted). Along the transfer the engine scales eps by its derived power: if `e_eps = e_g` (eps tracks the gradient) `r` is width-independent and the question is `r_0 << sqrt(n0)` at the proxy only;
if `e_eps = e_g - 1/2` (`EPS_BELOW_TRAINED_GRADIENT`, the router) `r_n = r_0 sqrt(n/n0)` grows and `kappa` is constant: the router is in regime (b) at **every** width and is random for every `kappa in (0, inf)` (toy row 3): not an "unreached asymptotics" but a different limit.
Damped step amplitude (O4b): `r_n^{step} = n^{-1/2} s/eps = r/sqrt n`; rows: `<= n^{-1/2}`: CLT; between: Gaussian at `r n^{-1/2}`; `~ 1`: random nonlinear; beyond: sign.
Two further regime inversions to state next to this: the fixed `eps_norm` crossover `n* = n0/(3 eps_norm)` (A3b) and `n >> Q` (MUST-FIX 6). All three put the release widths on the non-asymptotic side; the theory's content is the exponent structure, which the engine may read per regime, not a width at which the CLT size is attained.

## What I could not check

K3 optimizer/router group (no AdamW release arm: G 12); `ordinary_init_std` for the SP/mup arms; the executor dtype of `F.rms_norm`; the engine's actual init choice for output-normalised readouts (G: "pure gauge"); the P452 T4a/T4b texts themselves
(statements taken as quoted; the referee note says Thm A needs `(RS)` and PC^{1,1}); `RSDecide`/`selectionClass`/CERT soundness (specifications, no code to run); Lean statements (none compiled).
