# HARD: what should the engine's weight-decay rule preserve?

Lead answer, 2026-11-24. Theory first; the runs in section 6 validate predictions and are no source of any rule.
Part reports (papers, three theory parts, code reading) are in `HARD_decay_objective_parts/`; the validation script
is `HARD_decay_objective_scripts/decay_objective.py`. No engine code was changed.
Status tags: **PROVED** (elementary proof here, not formalised), **CITED**, **CONDITIONAL**, **HEURISTIC**, **OPEN**.

## 0. Answer

1. **Keep the shipped rule: one decay horizon, `lr*wd*steps = c`, the same exponent for every group** (objective T).
   It is the only exponent for which the base constant survives in the fixed-horizon limit (Theorem 1), and "decay the
   size of the update", measured on the stream after the copies are summed, is this rule (Proposition 3). No
   coefficient moves.
2. **The per-step reading (#421's `wd ~ 1` for the post-norm gain, CompleteP's `lr*lambda ~ L^-1/2`) is the same
   comparison made before the sum.** A held init sums incoherently (CLT) and an update coherently (LLN); comparing
   them per copy or per entry manufactures the factor. At a fixed horizon it switches decay off for those groups
   (measured: the decay's function-space size falls as `L^-1/2`, `L^-1`, `n^-1/2`, section 6).
3. **What the shipped rule does not preserve, and must state.** A decayed weight has two dimensionless numbers:
   the horizon `c = lr*wd*steps` and the box `Pi = |u|max / (wd * s)` (the largest weight the steps can hold, over
   the stored scale `s`). One multiplicative decay holds only one of them where one copy's step is below its stored
   weight by `X^-rho` (in-stream post-norm gains `rho = 1`; at alpha = 1/2 the pre-norm gains and the interior block
   matrices, `rho = 1/2`). T holds `c` and lets `Pi ~ X^-rho`: the transfer is exact in the limit at fixed `c` but only
   while `c + ln(1/Pi_0) < rho ln(X/X_0)` (Theorem 2). Past that the group's radius falls at least as `X^-rho` (measured
   `-1.8`, `-2.0` on the post-norm gains, `-1.2` on the alpha = 1/2 pre-norm gains). The per-step / fixed-point rule holds `Pi` and loses `c`.
   Neither transfers in both regimes; the theory leaves that open, and the engine should say so per group.
4. **The equilibrium-radius ("init") reading is not a transfer rule on width or depth.** It equals T on every group
   whose step is the size of its weight, and switches decay off elsewhere at fixed steps (measured slope `-1`, `-2`);
   it is T under the extra coupling `steps ~ (s / (lr*|u|))^2`, which differs per group. On batch and duration the
   engine's own lr rule makes it coincide with T.
5. **Recommended change (section 5):** correct the stated principle (the default is a horizon rule, not an
   equilibrium-radius rule), add a derived per-group `decay_box` exponent and a `Stated` for the groups where it is
   negative, offer the fixed-point reading as a named non-default (`DecayRadius.FIXED_POINT`, #421's `_update_share`),
   and fix CLAUDE.md's recipe step 6. Ship #421's `wd ~ L` with that statement.

## 1. Setup

One group: `W <- (1 - d) W - eta u`, `d = lr*wd` (what `EngineOptimizer` executes), `a = 1 - d`,

    W_t = a^t W_0 - eta * sum_{j<t} a^(t-1-j) u_j.                                                   (1)

`s` stored entry scale, `U` the bound on `|u|` entries (Adam: `adam_step_bound`), `K = D/B` steps, `X` the axis
(n or L). Three dimensionless numbers per group:

- `c = d*K`: the init's retention is `e^-c`, the learned part's memory `1/c` of the run;
- `Pi = eta*U / (d*s) = U / (wd*s)`: Adam's box over the stored scale;
- `q = (eta*U / s)^2`: one step's squared relative size; `Pi = sqrt(q) / d`.

`rho >= 0`: one copy's step over its stored weight, at the output of the copy's use, is `X^-rho` (what #421's
`_update_share` computed: `own / forward`). `rho = 0` for embeddings, readouts, biases, alpha = 1 gains, q/k gains,
the final gain, and hidden matrices along width (entrywise `n^-1/2`, but a maximal update is aligned: its output is
the size of the weight's). `rho = 1 - alpha` for the alpha < 1 block matrices `W_v, W_o, W_up, W_down` and pre-norm
gains; `rho = 1` for in-stream post-norm gains.

## 2. The objectives, as properties of the dynamics, and their exponents

- **T (timescale / EMA).** The filter in (1) is the same function of the step index (width, depth: `d ~ X^0`) and of
  the run fraction (batch, duration: `d*K = c`). With a schedule the invariant is `c = wd * sum_t lr_t`. A statement
  about the filter, not about radius or balance.
- **P (per-step size match).** `d * (held) = (one update)`, at a locus: **P_par** per entry (`d = eta*U/s`);
  **P_copy** at one copy's output (`d = X^-rho`); **P_net** on the stream after the sum over copies.
- **N (fixed point).** `d W* = -eta E[u(W*)]`; for `|u| <= U` the box `limsup |W_ij| <= U/wd`; holding `W*` needs
  the mean bias `|E u| = wd |W*|`. "Hold the fixed point at the functional scale with a size-free bias `kappa`" is
  `d = kappa * X^-rho`.
- **E (equilibrium radius).** `R^2 = (eta U)^2 K_a / (1 - a^2)` (claim `weight_decay_equilibrium`) held at `s`.
  With a persistent share `kappa` of the update's energy, `R^2 = (eta U)^2 [(1-kappa)/(2d) + kappa/d^2]`, so
  `d ~ max(q, sqrt(kappa q))`: the engine's "init" reading is the incoherent end `d ~ q`; the coherent end is N.

`d` exponents, Adam, muP gauge (`wd = d / lr`; lr and init from `format_table` on master and on `cl-fix-postnorm`):

| class | lr | T (shipped) | P_par | P_copy = N at saturated mean | P_net | E incoherent ("init") |
|---|---|---|---|---|---|---|
| embedding | 1 | 1 | 1 | 1 | 1 | 1 |
| hidden matrix, alpha = 1 | n^-1 | 1 | n^-1/2 | 1 | 1 | n^-1 |
| hidden matrix, alpha = 1/2 (W_v, W_o, W_up, W_down) | L^-1/2 n^-1 | 1 | L^-1/2 n^-1/2 | L^-1/2 | 1 | L^-1 n^-1 |
| W_q, W_k at alpha = 1/2 | n^-1 | 1 | n^-1/2 | 1 | 1 | n^-1 |
| readout | n^-1 | 1 | 1 | 1 | 1 | 1 |
| bias, zero init | 1 | 1 | 1 (own size) | 1 | 1 | 1 (fallback) |
| pre-norm gain, alpha = 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| pre-norm gain, alpha = 1/2 | L^-1/2 | 1 | L^-1/2 | L^-1/2 | 1 | L^-1 |
| q/k gain, alpha = 1/2 (init L^-1/4) | L^-1/4 | 1 | 1 | 1 | 1 | 1 |
| final gain | 1 | 1 | 1 | 1 | 1 | 1 |
| in-stream (mapped) post-norm gain, #421 | L^-1 | 1 | L^-1 | L^-1 (counting the radial motion) | 1, or undetermined (section 4.3) | L^-2 |
| in-stream post-norm bias, zero init | L^-1 | 1 | 1 (own size) / L^-1 (its use's output) | same two | 1 | 1 (fallback) |
| sphere / fixed-radius manifold | | no wd | no wd | no wd | no wd | no wd |

So `wd`: T gives the shipped column (hidden `n`, alpha = 1/2 hidden `L^1/2 n`, mapped gain `L`); P_copy gives
CompleteP's hidden `n` at alpha = 1/2 and the blind solver's mapped-gain `1`; "init" gives hidden `1`, mapped gain
`L^-1`. A "mapped gain" is the gain of the one normaliser on a stream map (`roles.maps_stream` on the branch); a
pre-norm gain sits inside the branch.

Batch and duration (Adam, every group, lr `~ (B/D)^1/2`):

| objective | d | wd | d*K |
|---|---|---|---|
| T (shipped, `sde_decay_displacement`) | B/D | (B/D)^1/2 | 1 |
| P, any locus, and the N box (`kappa = 1`) | (B/D)^1/2 | 1 | K^1/2 |
| N with the family's own mean response (`~ K^-1/2`, `sde_horizon_response`) | B/D | (B/D)^1/2 | 1 |
| E incoherent | B/D | (B/D)^1/2 | 1 |

SGD (MLP, width, from `format_table`): `W_in` lr n, hidden lr 1, readout lr n^-1; T and "init" give `d`:
1 / 1 / 1 and 1 / n^-1 / 1; P_par hidden `n^-1/2`. SGD depth, batch and duration cells were not derived: **OPEN**.

## 3. What the papers actually state

Quotes are from `docs/papers/<note>.md` with the note's line and its source anchor; full tables in
`HARD_decay_objective_parts/papers_mup.md`, `papers_decay.md`. Classification into objectives is ours.

| paper | rule as stated | d along n / L / (B, D) | objective | basis |
|---|---|---|---|---|
| Wang & Aitchison (`adamw_wd.md`) | `tau_iter = 1/(eta*lambda)` [note:21-23; L:407-413]; "as dataset size increases, the optimal tau_epoch should remain approximately fixed" [note:36; L:675]; width: `eta = eta_base/s`, `lambda = s*lambda_base` [note:51-52; L:868-877] | 0 / not scaled / -1 in D at fixed B | T | identity, one theorem for scale-invariant nets [L:443-482], empirical hypothesis; "Weight decay is not applied to normalization layers in any experiment" [note:40; L:544] |
| CompleteP (`completep.md`) | "Hidden WD (AdamW) ... lambda_base * m_N" [note:68; main:206-208]; "no additional depth correction to the weight decay parameter lambda is required" [note:109; app:184]; chosen so "the decay term eta lambda h^{l+1} is on the same scale as the gradient term" [note:154; app:180-184] | 0 / alpha - 1 / none | P_copy | heuristic SignGD argument; hidden weights only ("there is no weight-decay row for any non-hidden parameter" [note:79]) |
| Complete(d)P (`complete_d_p.md`) | PyTorch AdamW [note:9; cdp:108-109]; WD rows hidden `x m_N`, unembedding `x m_N`, Rest `x 1` [note:81-87; tab:52-55]; `m_lambda = m_eta`, `m_k m_eta^2 = 1` [note:128-130; cdp:99-104]; AdamLH `m_lambda = m_eta^2` [note:131; cdp:109] | 0 / alpha - 1 (inherited; also gains and biases through "Rest") / B/D | T on batch, duration (SDE matching); width, depth cells are table entries | "inherited from CompleteP without a derivation" [note:189] |
| Complete-muE (`complete_mue.md`) | `eta' ~ eta sqrt(rho_B/rho_D)`, `lambda'` the same, per expert exposure [note:159; L:1434-1439] | - / - / B/D per exposure | T | SDE proxy, stated as a hypothesis [note:88] |
| GQA-muP (`gqa_mup.md`) | `||Delta W|| = Theta(lambda eta ||W||) = Theta(eta ||r||) = Theta(1)`, so `lambda eta = Theta(1)` [note:86; s2:184-188] | 0 / - / - | P in an unstated norm, outcome T | heuristic |
| MSSP (`moe_mss.md`) | "the weight-decay multiplier should always be the inverse of the LR multiplier so that eta * wd stays scale-independent" [note:62; main:616-618] | 0 / 0 / - | T (the shipped rule verbatim) | caption statement |
| TP4b (`tp4b.md`) | `w_t = (1 - lambda) w_{t-1} - eta n^{-c_l} Q_t`; "It's obvious that lambda should be invariant to the width n" [note:249; TP4b.tex:2336-2344] | 0 / - / - | T | the limit with decay is written (Sec. 2.10), numbered only for NT |
| munit (`munit.md`) | "With fully decoupled weight decay, optimal lambda stays constant for all layers with increasing width" [note:54; tex:181] | 0 / - / - | T | empirical; "muP does not give a theoretical basis" [note:154; tex:407] |
| u-muP (`u_mup.md`) | "use independent AdamW weight decay" [note:37; sC:5-11], `2^-13` [note:176] | constant | none stated | prerequisite, not a rule |
| Depth-muP, Yang (`tp6.md`) | "Not covered: ... weight decay" [note:19] | | none | |
| Bordelon et al. (`depthwise.md`) | `dW/dt = ... - eta_0 lambda W`, "clearly will admit an infinite width and depth limit" [note:129; L:1925-1941] at `1/sqrt(L)` branches | 0 / 0 / - | T | existence of the limit asserted |
| HyperP (`hyperp.md`) | `cor:wd_noop`: with `Delta = -eta G - eta lambda W`, `W+ - W = -eta Pi_T(G) + O(eta^2)` [note:78; tex:242]; wd 0 on hidden spheres, and 0 on vectors and embeddings [note:46-54] | sphere: none | radius replaces decay | first order; the engine's claim (c) is the exact form |
| nGPT (`ngpt.md`) | "The normalization renders weight decay unnecessary" [note:115; tex:65] | none | radius replaces decay | one sentence |
| Scion (`scion.md`) | `x+ = x + gamma lmo(d) - gamma mu x` is SCG with radius `rho/mu`, step `gamma mu` [note:30; Method:59-66] | no axes | N | algebraic identity |
| Kosson et al. (`rotational_equilibrium.md`) | AdamW equilibrium norm `sqrt(eta C/(2 lambda))`, rotation `sqrt(2 eta lambda (1-beta1)/(1+beta1))` [note:68-75; main:219-238]; "not meant to be a formal theoretical analysis" [note:10; main:196]; "Weight decay is applied only to omega, not to b or other parameters" [note:21; main:147] | no axes | E as a mechanism; its target (equal rotation) is equal `d` | heuristic and measurement |
| Power Lines (`power_lines.md`) | `tau = B/(eta lambda D)` [note:23-24; lam:103-117]; `tau_opt = 1.084 TPP^-0.527` [note:55; lam:129-132]; "lambda_opt scales linearly with B" [note:89; lam:168] | - / - / T in B, `D^-0.473` in D | T in B; fitted departure in D | empirical fit; recorded disagreement stands |
| SCG batch (`scg_batch.md`) | `beta_* ~ 1/K` [note:59; main:350-352] | - / - / B/D | T | upper-bound theorem |

Fetched from arXiv e-print TeX today (no `docs/papers/` note yet, so not citable in `tests/references.py`; line
numbers are the fetched files', versions unpinned):

- **D'Angelo et al. (2310.04415):** "the product eta*lambda is the quantity controlling the regularization"
  [tex:540-543] (SGD, one model, one run length: T at fixed K, empirical); for LLMs decay acts through the effective
  lr `eta_t/||w_t||_2` [tex:836]; decaying LayerNorm weights "leads to the same effect for smaller lambda (like 0.1)
  but underperforms on larger lambda (like 0.3)" [tex:1890]; "we do not prove new theoretical results" [tex:1072].
- **Loshchilov & Hutter (1711.05101):** `lambda = lambda_norm sqrt(b/(B T))`, "merely one possibility informed by few
  experiments" [tex:874-884]: independent decay `d ~ K^-1/2`, none of the four objectives.
- **Xie & Li (2404.04454):** if full-batch AdamW converges, the limit is a KKT point of `min L` on
  `||x||_inf <= 1/lambda` [intro.tex:26-33]; "it is unlikely that the 1/lambda upper bound can be reached when there
  is large gradient noise" [discussions.tex:3]. N, as a theorem about a limit point.
- **van Laarhoven (1706.05350):** with normalisation L2 only sets the scale and "thereby ... the effective learning
  rate" [tex:1007-1008]; gains: "we did not use regularization for these parameters" [tex:1870]. Suspected paper
  error (ours): the printed `sqrt(eta/lambda)` [tex:1364] contradicts its own next sentence; `sqrt(eta*lambda)`
  follows from its norms and agrees with Kosson.

What this says about the dispute:

1. Width is uncontested: every rule gives `d ~ n^0`. No paper states P_par or prescribes E.
2. Depth has two sides. CompleteP / Complete(d)P: `d ~ L^(alpha-1)` (heuristic; their depth transfer was run at
   `lambda_base = 0`, `completep.md:177`, so the alpha = 1/2 decay rule is untested there). MSSP and Bordelon:
   `d ~ L^0` (asserted).
3. **No paper derives a decay rule for a gain or a bias**; most leave them undecayed. The mapped-gain cell has no
   precedent either way.

Records in `tests/references.py` style (not applied; the full list is in the part reports' sections 4 and D):

```python
("COMPLETEP_ALPHA_HALF", hidden, "weight_decay"): stands. Add to the reason: the paper matches decay and update
    at one block's output (completep.md:154 [app:180-184]); the engine matches them on the stream (the horizon).
("COMPLETE_D_P_TRANSFORMER", "ln_attn0", "weight_decay"): paper ONE ("Rest" [tab:55], lr x m_L^(alpha-1)),
    engine L^(1-alpha): agree at alpha = 1, disagree at alpha = 1/2; a table entry, no derivation.     # new
("COMPLETE_D_P_TRANSFORMER", "unembed", "weight_decay"): paper n [tab:54], engine n: agree.           # new
("MSSP", "all", "lr_times_weight_decay"): paper ONE (moe_mss.md:62 [main:616-618]), engine ONE: agree. # new
("DEPTHWISE_BORDELON", "hidden", "lr_times_weight_decay"): paper ONE at 1/sqrt(L) branches
    (depthwise.md:129 [L:1925-1941]), engine ONE: agree; the opposite side to CompleteP.              # new
("ADAMW_WD_WIDTH", "hidden", "weight_decay"): paper n (adamw_wd.md:51-52 [L:868-877]), engine n: agree;
    "norm_gain": paper undecayed [L:544], engine decays: not comparable.                              # new
("HYPERP", "vector_and_embedding", "weight_decay"): paper 0 (hyperp.md:46-51), engine ONE: disagree,
    no justification in the note.                                                                     # new
("ROTATIONAL_EQUILIBRIUM_ADAMW", "init_reading"): the balance is the paper's; holding the radius at the init is
    ours, not a paper rule.                                                                           # new
```

`docs/research` conflicts with `docs/papers` (papers win): `research/completep.md:129` gives the objective as "keep
eta*lambda constant in width", hiding `L^(alpha-1)`; `research/completep.md:82` says `tau_EMA` is near-optimal for all
parameterizations, the caption says it "seems slightly off" for muP and alpha = 1; `research/complete_d_p.md:173`
attributes a per-step-shrink gloss to Qiu et al. that the source does not contain.

## 4. Theory: which objective makes the base constant transfer

"Transfers": the limit dynamics as a function of the base constant do not depend on size, and do depend on the
constant.

### 4.1 Theorem 1 (fixed horizon): exponent 0 is the only one with a constant in the limit. CONDITIONAL

By (1) `W_t` is a linear combination of `W_0` and `u_0 .. u_(t-1)` with coefficients `a^t`, `eta a^(t-1-j)`.

- (i) They are size-independent iff `d` has exponent 0. The decayed run is then the undecayed program with other
  O(1) scalars, so its limit exists whenever the undecayed one does, and depends on `c` (retention `a^t` of the
  init, kernel `a^j` on the learned part). **PROVED** given the limit.
- (ii) If `d -> 0`: for the same `u`, `|W_K^(d) - W_K^(0)| <= d K |W_0| + eta U d K^2 / 2`, a relative `O(dK)`
  perturbation along the weight itself, so by stability of the limit the decayed run tends to the undecayed one for
  every base constant. **PROVED** given stability.
- (iii) A positive exponent is infeasible at size (`0 < lr*wd < 1`, `DECAY_STEP_STATIONARITY`).

Premises: (a) the undecayed limit exists under the engine's rules (width: Tensor Programs; depth: the engine's
stated depth premises, no theorem); (b) decay in the limit: TP4b Sec. 2.10 writes the mu-limit with `(1 - lambda)` on
the previous step and says "It's obvious that lambda should be invariant to the width" [`tp4b.md:249`;
TP4b.tex:2336-2403], numbered only for the NT limit, "analogous modifications" otherwise, relu and `eps = 0` outside
its assumptions; `tensor_engine/tp/` has no decay term; (c) the horizon is a fixed number of steps, or a fixed `c`
on the duration axis. Not established: convergence uniform in `c`, and uniqueness of the limit loss's minimiser,
both needed to transfer an *optimum* (Theorem 2 shows the first fails for `rho > 0`).

For an exact scale gauge the limit still depends on `c`: `retract((1-c) W - eta u) = retract(W - eta/(1-c) u)`, an
effective-lr factor `a^-t` (Wang & Aitchison's theorem, `adamw_wd.md:63-65`).

### 4.2 Proposition 3: P depends on where it is measured; on the stream it is T. PROVED given (i)-(iii)

Premises: (i) per-copy held contributions of size `L^-a` summing to `L^(k - a)`; (ii) per-copy updates `L^-b`
summing coherently to `L^(1-b) = Theta(1)` (the premise behind the lr rule); (iii) decay acts along the weight, so
its stream displacement is `-d` times the held sum. Then P on the stream is `d = L^(1-k) * (P per copy)`.
At alpha = 1/2, `k = 1/2` (the init branches are independent across depth): P_copy `= L^-1/2`, P_net `= L^0`.
Width is the same statement with fan-in for depth: entry step `n^-1` against entry init `n^-1/2` is P_par's
`n^-1/2`; after the fan-in sum both are `Theta(1)`. So CompleteP's `L^(alpha-1)`, P_par's `n^-1/2` and the engine's
`1` are one comparison made before or after a sum.

Exact model (P_copy fails at fixed steps): `f = L^-1/2 sum_l w_l phi_l`, fixed independent unit features, `w_l(0) =
1`, sign step with lr `eta_0 L^-1/2`. Each step moves `f` by `Theta(1)`; decay maps the held part to `(1 - d)` times
itself, exactly. T: size-free, `c` acts. P_copy (`d = c L^-1/2`): the loss depends on `c` through `c L^-1/2`; the
finite-size optimum drifts as `L^1/2` and the limit is flat.

Along batch and duration P fails outright: `d ~ K^-1/2` gives `d*K ~ K^1/2`. Scalar zero-init `w` with the family's
mean step `m_0 K^-1/2`, `eta = eta_0 K^-1/2`: `w_K = eta m (1 - a^K)/d`; T gives `eta_0 m_0 (1 - e^-c)/c`, P gives
`(eta_0 m_0 / c) K^-1/2 -> 0`. **PROVED.**

### 4.3 The in-stream gain: the per-step function-space argument is degenerate. PROVED for the homogeneous case

`x_l = g_l * LN(x_(l-1) + f(x_(l-1))) + b_l`. T gives gain and bias the same `d`, so a step's decay is exactly
`x_l -> (1 - d) x_l`. For a degree-1 homogeneous branch and norm eps 0 the next norm removes it: the first-order
function change of an interior gain's decay is zero for every `d`; only the last gain (no norm after it) moves the
logits, by `Theta(d)`. Otherwise the residue per block is `d * kappa_nh * |f|/|x|`, `kappa_nh` the branch's
non-homogeneity (un-normalised attention scores: degree 2; branch biases; gelu; eps). So in function space one
step's decay is `<= Theta(d * kappa_nh)` against the update's `Theta(1)`: an upper bound `d <~ 1` (T is its
boundary) and no lower bound. The per-copy `L^-1` counts the radial (gauge) displacement `d*|g|` as functional.
The decay's effect on this group is second order, through the radius it sets: the effective lr `eta/|g|`, the weight
of non-homogeneous terms, `eps/sigma^2`. That is a statement about time, 4.4. `kappa_nh` is not structural: **OPEN**.

### 4.4 Theorem 2 (box): T's transfer is not uniform in the horizon where `rho > 0`. PROVED

**Lemma.** If `|u| <= U` entrywise then `|W_t - a^t W_0| <= eta U (1 - a^t)/d`, so `|W_t| <= s (a^t + Pi)`.
(Geometric sum in (1); operator norm of an `n x n` learned part `<= n eta U/d`.)

Under T, `Pi = Pi_0 (X/X_0)^-rho`. Hence:

- Fixed `c`, `X -> infinity`: `Pi -> 0`, radius `-> e^(-c t/K) s`. The limit exists and depends on `c`; it is a
  forced multiplier on the init that the updates cannot answer (a branch attenuation `e^(-p c tau)` for a chain of
  `p` decayed factors; an effective-lr growth `e^(c tau)` for a gauge radius).
- Finite size: the init remnant meets the box at `t*d = rho ln(X/X_0) + ln(1/Pi_0)`; after it the radius is
  `<= 2 Pi s ~ X^-rho`. A base model with `Pi_0 >= 1` (box not binding, the weight held by learning) is not in the
  limit's regime at all, and its tuned `c` does not transfer over the range `X/X_0 <~ (Pi_0 e^c)^(1/rho)`.
- Chain (upper bound): a branch with `p` decayed factors in series at alpha = 1/2 sums over depth to
  `<= C L^((1-p)/2) d^-p` once `t*d >> ln(1/Pi)`: `p = 1` no collapse (a matrix writing the stream is not lazy at
  group level), `p = 2`: `L^-1/2`, `p = 3` with the pre-norm gain: `L^-1`. The branches die with depth.
- Gauge radius (exact in the idealisation: `L` weights in `R^2`, `F = sum_l angle(g_l)`, normalised tangent step
  `eta_0/L`): at fixed `t` the limit's step of `F` is `eta_0 a^-(t+1)`, at fixed `L` it tends to `Theta(L sqrt(d))`.
  The fixed-`t` limit is good only for `t*d < ln L + const`: `stream_map.TRANSPORT`'s per-entry step over a fixed
  number of steps failing in time. Predicted radius slopes in depth: `-1` (T), `-1/2` (P_copy, incoherent), `0` (E).

For `rho = 0`, `Pi = Theta(1)` in operator terms and nothing obstructs a time-uniform limit; none is proved
(`docs/research/uniform_in_time.md` is SGD without decay): **OPEN**.

With the engine's duration rule `t*d <= c` for every size, so within its family the collapse happens only through
the size of `c`. Practice, by our arithmetic from the notes (not paper claims): Power Lines' `tau_opt` over TPP 20 to
1280 is `c ~ 4.5 to 40` (`power_lines.md`, lam:129-132); Wang & Aitchison's baseline is `c ~ 8 to 128` (UNVERIFIED
class count). At `c >= 5` the init remnant is below 1%: for `rho > 0` groups the operating regime is the box, not
the limit.

### 4.5 N and P_copy hold the box and lose the horizon. PROVED / CONDITIONAL

- N with a saturated mean is P_copy; for `rho = 0` groups N = P = T. On batch and duration N with the family's own
  response is T. **PROVED** from the definitions.
- Under N / P_copy the bias that holds a weight of functional scale is `c` for every group at every size (the
  fixed-point condition is size-invariant); under T it is `c X^rho > U` once `X^rho > U/c`: impossible. **PROVED.**
- Under N / P_copy at a fixed horizon the group's decay vanishes as `X^-rho` (Theorem 1 (ii)): an optimum in the
  constant cannot be carried by that limit. In the time unit `t/X^rho` the radial dynamics are size-free, provided
  `u` is stationary over `X^rho` function-times: a joint ray `K >~ X^rho`, different for each `rho`, which the
  engine does not have. **CONDITIONAL.**
- N has no content where the loss is scale-invariant in the weight under SGD (tangent gradients: only `W* = 0`,
  `decay_tangent_momentum` (a)); the radius is then set by the random-walk balance. For hidden matrices the fixed
  point is coherent (operator norm `n/wd`); the random bulk is in no fixed point, so P_par is not a fixed-point
  statement.

So for `rho > 0`: **two invariants (`c`, `Pi`), one knob.** Decay toward the init
(`W <- W - d (W - W_0)`, free for gains and biases) holds both: `|W - W_0| <= Pi s` for all `t` by the Lemma, with a
`Theta(1)` memory on the learned part. It is another optimizer, not a coefficient; recorded as a remark.

### 4.6 E is T under a coupling the engine does not make. PROVED given W-independent centred updates

- At fixed `K`, E's decay drops out for every group with `q -> 0` (Theorem 1 (ii), `dK = c q K`), and equals T
  where `q ~ 1`. On width and depth E never differs from T by a nontrivial decay.
- If `K = k_0/q` and `K_a = Theta(1)`: `|W_K|^2/|W_0|^2 = e^(-2 c k_0) + (K_a/2c)(1 - e^(-2 c k_0))`, size-free. So
  E preserves the Frobenius radius process under `K ~ 1/q`; `1/q` is `1, n, nL, L^2` across the table, so no scaling
  of `K` serves every group. Whether the function is preserved there is not shown.
- On batch and duration the engine has `K q = O(1)` and `d/q = O(1)` for every group (findings 2026-10-10): E and T
  coincide. This is why "one equilibrium-radius principle gives the batch / duration wd" (findings) was true, and
  why it does not extend to width or depth.
- Coherence. A maximal update is aligned by design, so `rho_k = Theta(1)` at O(1) lags; frozen `u = sign(p r^T)`
  with E's `d = c eta_0^2/n` tends to entries `Theta(1)`, operator norm `n/(c eta_0)`, after `~n` steps, where
  `d = c` gives `eta_0/c`. The undecayed muP run already has operator norm `eta_0 t`; E's fault is that it does not
  act. Conversely, i.i.d. sign steps over `K = k_0 n` steps: T at a fixed number of steps erases the layer to entries
  `n^-1`; T as a fraction of the run equals E.
- Scale-invariant weights: the radius is a gauge only jointly with lr (`eta U/R` is the functional step). At fixed
  `K` both T (`R = e^-ct s`, an implicit lr warm-up `e^ct`, the same at every size) and E keep the functional
  rotation size-free; in equilibrium the per-step angle is `sqrt(2d/K_a)` whatever the lr
  (`rotational_equilibrium.md`, Table 1 [main:219-238]): only `d` transfers anything there.
- **Sphere.** A fixed-radius sphere at the engine's lr rotates by `theta^2 = q` per step: memory `~1/q` steps, i.e.
  it realises E's `d_eff = q/2`, not T's memory. "The radius replaces decay" is exact for the radius (claim (c)) and
  leaves the memory at `1/q`: a decayed group and its sphere twin differ in memory by `1/q`. **OPEN** whether that
  matters.

### 4.7 Verdict per candidate

| objective | transfers the constant | fails |
|---|---|---|
| T | fixed horizon, every group (Thm 1); every horizon so far unobstructed for `rho = 0` | `rho > 0` once `c + ln(1/Pi_0) > rho ln(X/X_0)` (Thm 2) |
| P_net | = T | |
| P_copy / N | long run with `K >~ X^rho` and stationary `u` (conditional); the fixed-point bias | fixed horizon: vanishes as `X^-rho`; batch / duration (P: `d*K ~ K^1/2`) |
| P_par | nowhere beyond P_copy | width: `n^-1/2`, not a fixed point |
| E ("init") | `K ~ 1/q` with incoherent steps; batch / duration (= T) | width, depth at fixed steps: switches decay off; coherent updates |

Open: no depth limit theorem; decay in the TP limit for general architectures is stated, not proved; no
time-uniform limit with decay for any group; the exponent of the updates' persistence over `1/d` steps (`K_a`,
`DECAY_EQUILIBRIUM`); `kappa_nh`; whether a fixed horizon is loss-optimal along duration (Power Lines' fit says no).

## 5. Recommendation and the engine change

**Per-group objective: T for every group. `lr*wd` stays shared.** The engine's family fixes steps along width and
depth and `c` along batch and duration; in that family T is the only rule with a constant in the limit, and it
needs nothing the engine does not already derive. For `rho > 0` groups it is shipped with its validity window
stated; the fixed-point reading is offered as a named alternative for runs past the window.

1. **Coefficients that move by default: none.** #421's `wd ~ L` for the in-stream gain and bias is the rule.
2. **Statement of the principle** (claim `weight_decay_equilibrium`, `Optimizer.weight_decay`, `parameterize`,
   README, findings "Weight decay"): the default is "one decay horizon for every group", not "weight decay holds a
   weight at its own scale"; drop "only init carries the principle's content". CLAUDE.md step 6: "Weight decay: one
   decay horizon `lr*wd*steps` for every group (decay the size of the update on the stream, after the copies are
   summed); where one copy's step is below its stored weight the horizon is stated; on a fixed-radius sphere the
   radius replaces it."
3. **A derived per-rule field** `Rule.decay_box: Mono | None`: the exponent of `Pi`, i.e. of
   `(own change) / (forward)` at the parameter's uses (`_update_share` of `904a097`, the least over uses, `ONE` for
   a zero init), exported in `rules_data`. General: no role, name or architecture.
4. **Stated text.** Replace `DECAY_EQUILIBRIUM` as the default reading's premise by:
   - `DECAY_HORIZON` (every decayed rule): "The decay is a horizon: `lr*wd` has no width or depth exponent and
     `lr*wd*steps` is the base constant c, so the init's retention and the learned part's memory are the same
     functions of the step at every size. The constant transfers where the undecayed dynamics do, at a fixed number
     of steps or a fixed c; decay in the Tensor Programs limit is stated for general architectures, not proved.
     It holds no radius: the weight's size is `e^-c` of its init plus what its steps hold."
   - `DECAY_BOX` (rules whose `decay_box` is below `ONE`): "One copy's step is below its stored weight by
     `{decay_box}`, so its steps cannot hold the weight the decay erases: `|W| <= s (e^(-lr wd t) + Pi)`,
     `Pi = |u|max/(wd s)` falling as `{decay_box}`. The transfer holds while `lr*wd*steps + ln(1/Pi_base)` is below
     `ln` of the size ratio to the power `-{decay_box}`; past it the weight's radius falls as `{decay_box}`. The
     fixed-point reading holds `Pi` instead and loses the horizon."
   `DECAY_STEP_STATIONARITY` stays; `DECAY_EQUILIBRIUM` (with `DECAY_EQUILIBRIUM_TANGENT`) moves to the "init"
   reading alone, where its `K_a = Theta(1)` is what the rule reads.
5. **`DecayRadius.FIXED_POINT`** (non-default): `d = decay_box`. Premises stated: runs of `K >~ X^rho`
   function-times with stationary updates; the decay of these groups vanishes at a fixed horizon. Cells that move
   under it (from `904a097`; only these two goldens): `deep_alpha_half` and `deep_normalized_alpha_half`: `W_v`,
   `W_o`, `W_up`, `W_down` `wd L^1/2 n -> n`; `ln_attn`, `ln_mlp` `L^1/2 -> 1` (the normalised model's cells
   UNVERIFIED by us beyond the commit's stat); on `cl-fix-postnorm` the mapped gains `ln1`, `ln2` `L -> 1`; zero-init
   in-stream biases stay. `W_q`, `W_k`, q/k gains, embeddings, readouts do not move. It makes the CompleteP alpha =
   1/2 hidden cells agree and the Complete(d)P "Rest" gain cell agree.
6. **"init" reading:** keep as is, with its premise corrected: it holds the Frobenius radius under incoherent steps
   over `~1/q` steps and is not a transfer rule at fixed steps on width or depth. A sphere twin's memory is `1/q`
   (section 4.6): add one line to `Assignment.weight_decay`.
7. **Composition with batch / duration.** Unchanged: `_schedule_factor` multiplies the per-group width / depth
   `wd` by the group's own schedule factor (`parameterization.py:231-236`, `sde.py:1285-1288` are per group). Under
   the default `lr*wd` is shared; under `FIXED_POINT` it is per group on depth only, which composes with no change
   to `sde.py`.
8. **Trained-substack theorem.** Nothing needed. Its Lean hypothesis is per layer, `0 <= eta*wd <= 2`
   (`formal/.../TrainedStack/AdamW.lean:34-35`, `:185-191`), so the default satisfies it and so would any per-group
   `d_g <= 2`; #421's "breaks the hypotheses" is not supported by the code. What a per-group depth exponent does
   break: `tests/test_claims_trained_substack.py:78` (an equality test on that upper bound, at alpha = 1/2),
   `tests/test_attention_coherence.py:99-104` (asserts every group's product equal, arm B is alpha = 1/2),
   `seeded.escape_scaling` (`seeded.py:397-399`: the two factors of one pair need equal exponents; no zoo model has
   such a pair), the witness wording (`TfWitness.lean:171`), the two goldens and the CompleteP disagreement
   records. `claims/trained_stack.py:799-804` already says its alpha = 1/2 sublayer reduction fails under a
   depth-independent `lr*wd`; that is Proposition 3's `Theta(d)` common-mode term, consistent with T.
9. **References:** add the records of section 3; D'Angelo, Loshchilov-Hutter, Xie-Li and van Laarhoven need
   `docs/papers/` notes first. Fix the three `docs/research` lines.
10. **Not recommended:** a per-group default (P_copy / N) for `rho > 0` groups. It trades an exact fixed-horizon
    rule for one whose regime (`K >~ X^rho`) the engine's axes do not contain, and it breaks the shared horizon.
    Leaving gains and biases undecayed is a base-constant choice (`c_g = 0`), which transfers trivially and is what
    every paper in section 3 does; the engine's one `base_weight_decay` for all groups cannot express it, a
    `torch_bridge` matter outside the rule.

## 6. Validation on the shipped path

`HARD_decay_objective_scripts/decay_objective.py`: `GraphModel`, `param_groups`, `EngineOptimizer` (AdamW), 3 seeds,
size ratios 1, 2, 4, 8. Each objective's `lr*wd` exponent is computed from the engine's rules (lr, init std, the
"init" reading); nothing is fitted. Master `7c59478` for `mlp_width` (hidden 32 to 256) and `alpha_half_depth`
(2 to 16 blocks); a worktree of `origin/cl-fix-postnorm` `8131d09` for `postnorm_depth` (2 to 16 blocks). Base lr
`1e-2`. Allowance for a slope at these sizes: the engine's `SMALL_SIZES = 0.25`.

**6.1 The decay's function-space size against the update's.** Statistic: `|f_decayed - f_undecayed| / |f_undecayed
- f_init|` on a 64-input probe after `T` steps, the two arms sharing every seed, only the named class decaying, at
base `lr*wd = 0.32/T`. Null: two undecayed runs are bit-equal (asserted in every cell), so the statistic is exactly
0 without decay. Prediction (Theorem 1, Proposition 3): the slope along the axis is the objective's `lr*wd`
exponent. Slope mean +- sd over seeds:

| case, decayed class | T steps | T (shipped): pred 0 | P_copy: pred | P_copy: measured | "init": pred | "init": measured |
|---|---|---|---|---|---|---|
| width, hidden matrices | 16 | -0.02 +- 0.05 | -1/2 (P_par) | -0.56 +- 0.06 | -1 | -1.08 +- 0.06 |
| width, hidden matrices | 1 | **-0.32 +- 0.06** | -1/2 (P_par) | -0.85 +- 0.06 | -1 | -1.37 +- 0.06 |
| depth alpha = 1/2, block matrices | 16 | +0.05 +- 0.06 | -1/2 | -0.38 +- 0.03 | -1 | -0.81 +- 0.11 |
| depth alpha = 1/2, block matrices | 1 | -0.02 +- 0.05 | -1/2 | -0.49 +- 0.06 | -1 | -0.99 +- 0.07 |
| depth alpha = 1/2, pre-norm gains | 16 | +0.08 +- 0.05 | -1/2 | -0.35 +- 0.09 | -1 | -0.86 +- 0.07 |
| depth alpha = 1/2, pre-norm gains | 1 | +0.01 +- 0.05 | -1/2 | -0.52 +- 0.06 | -1 | -1.03 +- 0.07 |
| depth post-norm, in-stream gains | 16 | -0.02 +- 0.06 | -1 | -0.87 +- 0.17 | -2 | **-1.46 +- 0.07** |
| depth post-norm, in-stream gains | 1 | +0.04 +- 0.04 | -1 | -0.96 +- 0.04 | -2 | -1.96 +- 0.04 |
| depth post-norm, block matrices (`rho = 0`, all objectives equal) | 16 | **+0.31 +- 0.06** | | | | |
| depth post-norm, block matrices | 1 | -0.07 +- 0.07 | | | | |

The detector fires: the three objectives are separated by their predicted half or whole units in every row. Misses,
in bold, not diagnosed: one step from init along width (-0.32; the same cell is -0.02 at 16 steps, and the three
objectives keep their spacing); the "init" reading on the gains at 16 steps (-1.46 for -2: the effect is at the 1%
level at the largest depth); the post-norm block matrices at 16 steps (+0.31: the effect doubles from 2 to 4 blocks,
then is flat, 0.47 / 0.43 / 0.46). In the post-norm model the gains' whole `Theta(d)` effect under T can come from
the last gain alone (4.3: its branches are relu MLPs, degree 1); the run does not separate that from the interior.

**6.2 The radius at the end of the horizon.** RMS entry of the decayed class after 400 steps, base `lr*wd*steps =
c`, only the class decaying. Prediction at `c = 1` (Theorem 2, limit regime): T retains `e^-1 = 0.37` of the init
at every depth (slope 0); P_copy retains `e^(-1/ratio)`: 0.37, 0.61, 0.78, 0.88.

| case, class, c | objective | radius at ratio 1, 2, 4, 8 | slope |
|---|---|---|---|
| post-norm gains, c = 1 | T | 0.372, 0.345, 0.365, 0.365 | +0.00 +- 0.01 |
| | P_copy | 0.372, 0.574, 0.769, 0.877 | +0.41 +- 0.00 |
| | "init" | 0.372, 0.742, 0.926, 0.978 | +0.45 +- 0.00 |
| alpha = 1/2 block matrices, c = 1 | T | 0.108, 0.101, 0.096, 0.092 | -0.08 +- 0.01 |
| | P_copy | 0.108, 0.125, 0.147, 0.165 | +0.21 +- 0.01 |
| | "init" | 0.108, 0.148, 0.185, 0.207 | +0.31 +- 0.01 |
| alpha = 1/2 pre-norm gains, c = 1 | T | 0.415, 0.400, 0.393, 0.383 | -0.04 +- 0.00 |
| | P_copy | 0.415, 0.509, 0.614, 0.704 | +0.26 +- 0.00 |
| | "init" | 0.415, 0.612, 0.781, 0.882 | +0.36 +- 0.00 |

At `c = 1` the horizon rule is the depth-invariant one, as Theorem 1 says.

`c = 40` in 400 steps (`lr*wd = 0.1` per step at base lr `1e-2`: `Pi_0 = 0.1` for the gains, the box binding at the
base, an operating point chosen before the theory part was read):

| case, class | objective | radius at ratio 1, 2, 4, 8 | box `1/wd` | slope |
|---|---|---|---|---|
| post-norm gains | T | 0.023, 0.0018, 0.00075, 0.00032 | 0.1, 0.05, 0.025, 0.0125 | -2.0 +- 0.2 |
| | P_copy | 0.023, 0.0030, 0.0019, 0.0091 | 0.1 at every depth | -0.47 +- 0.07 |
| | "init" | 0.023, 0.0039, 0.088, 0.53 | 0.1, 0.2, 0.4, 0.8 | +1.8 +- 0.0 |
| alpha = 1/2 block matrices | T | 2e-8, 3e-10, 7e-12, 1e-13 | | collapsed |
| alpha = 1/2 pre-norm gains | T | 0.013, 0.0061, 0.0023, 0.0012 | 0.1, 0.071, 0.05, 0.035 | -1.19 +- 0.06 |
| | P_copy | 0.013, 0.013, 0.0096, 0.0095 | 0.1 at every depth | -0.19 +- 0.05 |
| | "init" | 0.013, 0.025, 0.034, 0.055 | 0.1, 0.14, 0.2, 0.28 | 0.66 +- 0.04 |

The Lemma's bound holds in every cell (radius below `e^-c + box`), and under T the gains fall faster than the box
(post-norm `-2.0` against `-1`, pre-norm `-1.19` against `-1/2`; #421's lead measured `-1.57` at `c = 400`). The bound is an upper bound; the excess is not
explained (candidates in `theory_E.md` (e): the mean update unsaturated with depth, the collapsed stream reaching
the norm's eps). The alpha = 1/2 matrices at `c = 40` collapse to zero at every depth, the base included: the chain
of 4.4 with the box binding at the base; not a transfer test.

**6.3 Long run with the box open at the base** (`Pi_0 = 2`: 2000 steps, `c = 10`, base `lr*wd = 5e-3`, post-norm,
only the gains decaying). Prediction (Theorem 2): under T the radius is at most `e^-10 + 2/ratio` times `|u|max`,
so it must fall with depth; P_copy keeps the box at 2.

| objective | radius at ratio 1, 2, 4, 8 | box `1/wd` | slope |
|---|---|---|---|
| T | 0.091, 0.018, 0.015, 0.0016 | 2, 1, 0.5, 0.25 | -1.76 +- 0.28 |
| P_copy | 0.091, 0.027, 0.077, 0.26 | 2 at every depth | +0.63 +- 0.11 (not monotone) |
| "init" | 0.091, 0.090, 0.48, 0.81 | 2, 4, 8, 16 | +1.19 +- 0.03 |

The bound holds and T's radius falls with depth, again faster than the box. The base model's gains sit at 0.09
with the box at 2: the steps do not hold these gains at all (their radial direction is near a gauge, 4.3, and
carries no mean update), so the fixed-point reading's premise, a saturated mean, fails here too. P_copy's radius at
ratios 4 and 8 is its init remnant `e^(-10/ratio)` = 0.08, 0.29, not an equilibrium. No objective gives a
depth-flat radius in this run; the run was stopped after the gains' rows (the matrices' rows were not needed).

**What the runs do not show.** Whether a tuned decay constant's *optimum* transfers (no loss optimum was located;
that needs the GPU wd-transfer test, todo); anything along batch or duration; SGD; more than one architecture per
class; sizes beyond a factor 8.

## 7. Open questions

1. The `rho > 0` groups have no rule that transfers in both regimes with a multiplicative decay toward zero. Decay
   toward the init would (4.5); it is an optimizer change.
2. `kappa_nh`: how much of an in-stream gain's decay survives the next norm (4.3).
3. The radius falling faster than the box under T (6.2).
4. Decay in the Tensor Programs limit for general architectures and for depth; time-uniform limits with decay.
5. The sphere's memory `1/q` against a decayed group's `1/d` (4.6).
6. Whether a fixed horizon is final-loss optimal along duration (Power Lines; findings 2026-10-10).
7. SGD cells along depth, batch and duration.
