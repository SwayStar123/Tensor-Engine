# HARD: what should the engine's weight-decay rule preserve?

Lead answer, 2026-11-24, revised after an independent referee (`HARD_decay_objective_parts/referee.md`). Theory first; the runs in section 6 validate predictions and are no source of any
rule. Part reports are in `HARD_decay_objective_parts/`; the validation script and its raw outputs in
`HARD_decay_objective_scripts/`. No engine code was changed.
Tags: **PROVED** (elementary proof here, not formalised), **CONDITIONAL**, **HEURISTIC**, **OPEN**.

## 0. Answer

1. **Where one copy's step is the size of its stored weight at its use (`rho = 0`), the horizon, per-copy and
   fixed-point rules are one rule, the shipped one**: `lr*wd` with no width or depth exponent, `lr*wd*steps = c`
   along batch and duration. That covers embeddings, readouts, biases, hidden matrices along width, and every block
   parameter at alpha = 1. The entrywise readings (P_par `n^-1/2`, "init" `n^-1` on hidden matrices) differ there
   and are not transfer rules on width (4.2, 4.6); no paper states either.
2. **The objectives part only on `rho > 0` groups**: at alpha < 1 the block matrices `W_v, W_o, W_up, W_down` and
   pre-norm gains (`rho = 1 - alpha`), and in-stream post-norm gains (`rho = 1`). A decayed weight there has three
   dimensionless numbers and one knob:
   - the horizon `c = lr*wd*steps` (retention of the init, memory of the learned part): held by **T**, the shipped
     rule, `lr*wd ~ X^0`;
   - the step's share of the box, `Pi = |u|max/(wd*s)`: held by the **per-copy / fixed-point** rule,
     `lr*wd ~ X^-rho` (CompleteP's `L^(alpha-1)`, the blind solver's `wd ~ 1`);
   - the random-walk radius, `q/(lr*wd)`: held by the **equilibrium ("init")** rule, `lr*wd ~ q` (`X^(-2 rho)` for a gain or vector; a further `n^-1` for
     a matrix, entrywise).
3. **Theory.** T is the only exponent whose constant survives in the fixed-step limit (Theorem 1); the other two
   switch the group's decay off there. T's limit is not uniform in the horizon: `|W| <= s (e^-c + Pi)` with
   `Pi ~ X^-rho` (Theorem 2, a bound), so once the init remnant is gone the weight is at most its box, which shrinks
   with size. The per-copy rule keeps the box and the fixed-point bias size-free, and needs `c X^-rho >~ 1` to act.
   For an exactly scale-invariant weight in equilibrium the lr rule's functional step is kept only by the
   equilibrium rule. **No single exponent transfers the constant in all three regimes; which regime a run is in is
   set by its own `c`, a number the user knows.** That is where the theory stops.
4. **Recommendation (a judgement, section 5).** Keep T as the default, because it is the derivation in the engine's
   own limit and moves no coefficient, and state what it does not hold: export each group's `rho` and attach a
   `Stated` bound to `rho > 0` groups. Offer the per-copy rule as a named reading (`DecayRadius.FIXED_POINT`, #421's
   `_update_share`). The case for making it the default on `rho > 0` groups is real: cited practice sits at
   `c ~ 5 to 40`, where the remnant is below 1%, and there the per-copy rule kept the alpha = 1/2 pre-norm gains
   within a factor 1.4 over 8x depth where T lost a factor 11 (section 6.2). The owner should decide the default;
   either way the reading must be explicit and CLAUDE.md's step 6 reworded.
5. **#421.** `wd ~ L` on the in-stream gain is T, correct in the limit at fixed `c`; `wd ~ 1` is the per-copy
   reading, not an engine bug; `wd ~ L^-1` is the equilibrium reading, which #421's lead first shipped (`6806e41`)
   and which under tangent steps is the lr-consistent one for a gauge radius at long horizons. The radius of this gain is close to a
   gauge (section 4.3), so the cleanest fix is none of the three: do not decay it, or fix its radius.

## 1. Setup

One group: `W <- (1 - d) W - eta u`, `d = lr*wd` (what `EngineOptimizer` executes), `a = 1 - d`,

    W_t = a^t W_0 - eta * sum_{j<t} a^(t-1-j) u_j.                                                   (1)

`s`: stored scale; `U`: bound on `|u|` (Adam: `adam_step_bound`); `K = D/B` steps; `X`: the axis (n or L).
Scales are read at the output of the parameter's use (for a hidden matrix: operator terms, so an aligned step of
entries `n^-1` and an init of entries `n^-1/2` are both `Theta(1)`). Per group:

- `c = d*K`;
- `Pi = eta*U/(d*s)`: the most the steps can hold, over the stored scale;
- `q = (eta*U/s)^2` entrywise (Frobenius): one step's squared relative size;
- `rho >= 0`: `eta*U/s = X^-rho` at the use (#421's `_update_share`, `own / forward`).

`rho = 0`: embeddings, readouts, biases, alpha = 1 gains and matrices, q/k gains and `W_q, W_k`, the final gain,
hidden matrices along width. `rho = 1 - alpha`: `W_v, W_o, W_up, W_down` and pre-norm gains at alpha < 1.
`rho = 1`: in-stream (mapped) post-norm gains: the gain of the one normaliser on a stream map
(`roles.maps_stream`, `cl-fix-postnorm`); a pre-norm gain sits inside the branch.

## 2. The objectives, as properties of the dynamics, and their exponents

- **T (timescale / EMA).** The filter in (1) is the same function of the step index (width, depth: `d ~ X^0`) and
  of the run fraction (batch, duration: `d*K = c`; with a schedule `c = wd * sum_t lr_t`). A statement about the
  filter, not about radius or balance.
- **P (per-step size match).** `d * (held) = (one update)`: **P_par** per entry, `d = eta*U/s_entry`;
  **P_copy** at one copy's use, `d = X^-rho`.
- **N (fixed point).** `d W* = -eta E[u(W*)]`; for `|u| <= U` the box `limsup |W| <= U/wd`; holding `W*` needs the
  mean bias `|E u| = wd |W*|`. Held at the functional scale with a size-free bias `b`: `d = b X^-rho`. With a
  saturated mean (`b = Theta(1)`) N is P_copy.
- **E (equilibrium radius).** `R^2 = (eta U)^2 K_a/(1 - a^2)` held at `s`, `K_a = 1 + 2 sum_k a^k r_k` with `r_k`
  the steps' lag-`k` correlation (claim `weight_decay_equilibrium`). With a persistent share `p` of the update's
  energy, `R^2 = (eta U)^2 [(1-p)/(2d) + p/d^2]`, so `d ~ max(q, sqrt(p q))`: the engine's "init" reading is the
  incoherent end `d ~ q`; the coherent end is N.

`d` exponents, Adam, muP gauge (`wd = d/lr`; lr and init from `format_table` on master and `cl-fix-postnorm`):

| class | lr | T (shipped) | P_par | P_copy = N, saturated mean | E incoherent ("init") |
|---|---|---|---|---|---|
| embedding | 1 | 1 | 1 | 1 | 1 |
| hidden matrix, alpha = 1 | n^-1 | 1 | n^-1/2 | 1 | n^-1 |
| W_v, W_o, W_up, W_down, alpha = 1/2 | L^-1/2 n^-1 | 1 | L^-1/2 n^-1/2 | L^-1/2 | L^-1 n^-1 |
| W_q, W_k, alpha = 1/2 | n^-1 | 1 | n^-1/2 | 1 | n^-1 |
| readout | n^-1 | 1 | 1 | 1 | 1 |
| bias, zero init | 1 | 1 | 1 (own size) | 1 | 1 (fallback) |
| pre-norm gain, alpha = 1 | 1 | 1 | 1 | 1 | 1 |
| pre-norm gain, alpha = 1/2 | L^-1/2 | 1 | L^-1/2 | L^-1/2 | L^-1 |
| q/k gain, alpha = 1/2 (init L^-1/4) | L^-1/4 | 1 | 1 | 1 | 1 |
| final gain | 1 | 1 | 1 | 1 | 1 |
| in-stream post-norm gain, #421 | L^-1 | 1 | L^-1 | L^-1 (counting the radial motion, 4.3) | L^-2 |
| in-stream post-norm bias, zero init | L^-1 | 1 | 1 (own size) / L^-1 (its use's output) | same two | 1 (fallback) |
| sphere / fixed-radius manifold | | no wd | no wd | no wd | no wd |

So `wd`: T is the shipped column (hidden `n`, alpha = 1/2 block matrices `L^1/2 n`, in-stream gain `L`); P_copy
gives CompleteP's `n` at alpha = 1/2 and the blind solver's in-stream `1`; "init" gives hidden `1` at alpha = 1,
`L^-1/2` at alpha = 1/2, in-stream gain `L^-1`. Two shipped paths already leave the shared `lr*wd`: a
weight-relative step is forced to "init" (`calculus.py:3239-3245`) and gradient-coupled L2 bypasses
`Optimizer.weight_decay` (`parameterization.py:238-240`).

Batch and duration (Adam, every group, lr `~ (B/D)^1/2`):

| objective | d | wd | d*K |
|---|---|---|---|
| T (shipped, `sde_decay_displacement`) | B/D | (B/D)^1/2 | 1 |
| P at any locus, and the N box (`b = 1`) | (B/D)^1/2 | 1 | K^1/2 |
| N with the family's own mean response (`~ K^-1/2`, `sde_horizon_response`) | B/D | (B/D)^1/2 | 1 |
| E incoherent | B/D | (B/D)^1/2 | 1 |

SGD: the shipped rule is the same `d` (exponent 0 on width and depth, `B/D`): MLP `W_in` lr n, wd n^-1; hidden lr
1, wd 1 ("init": n^-1); readout lr n^-1, wd n; batch / duration lr `B^2 D^-3/2`, wd `B^-1 D^1/2`
(`format_table`); depth in `tests/golden/derivation/deep_alpha_half.txt` (sgd block). P_par hidden `n^-1/2`. The
other objectives' SGD depth cells follow from `rho` as for Adam; not tabulated.

## 3. What the papers actually state

Quoted words are the notes' (`docs/papers/<note>.md`, line, then the note's source anchor), which paraphrase in places; full tables in
`HARD_decay_objective_parts/papers_mup.md`, `papers_decay.md`. Classification into objectives is ours.

| paper | rule as stated | d along n / L / (B, D) | objective | basis |
|---|---|---|---|---|
| Wang & Aitchison (`adamw_wd.md`) | `tau_iter = 1/(eta*lambda)` [note:21-23; L:407-413]; "as dataset size increases, the optimal tau_epoch should remain approximately fixed" [note:36; L:675]; width: `eta = eta_base/s`, `lambda = s*lambda_base` [note:51-52; L:868-877] | 0 / not scaled / -1 in D at fixed B | T | identity, one theorem for scale-invariant nets [L:443-482], empirical hypothesis; "Weight decay is not applied to normalization layers in any experiment" [note:40; L:544] |
| CompleteP (`completep.md`) | "Hidden WD (AdamW) ... lambda_base * m_N" [note:68; 206]; "no additional depth correction to the weight decay parameter lambda is required" [note:109; app:184]; chosen so "the decay term eta lambda h^{l+1} is on the same scale as the gradient term" [note:154; app:180-184] | 0 / alpha - 1 / none | outcome `L^(alpha-1)`: P_copy in our reading (the note's `h^{l+1}` is its stream variable) | heuristic SignGD argument; hidden weights only ("there is no weight-decay row for any non-hidden parameter" [note:79]) |
| Complete(d)P (`complete_d_p.md`) | PyTorch AdamW [note:9; cdp:108-109]; WD rows hidden `x m_N`, unembedding `x m_N`, Rest `x 1` [note:81-87; tab:52-55]; `m_lambda = m_eta`, `m_k m_eta^2 = 1` [note:128-130; cdp:99-104]; AdamLH `m_lambda = m_eta^2` [note:131; cdp:109] | 0 / alpha - 1 (inherited; also gains and biases through "Rest") / B/D | T on batch, duration (SDE matching); width, depth cells are table entries | the note marks the WD rule SUSPECTED: "inherited from CompleteP without a derivation" [note:189] |
| Complete-muE (`complete_mue.md`) | `eta' ~ eta sqrt(rho_B/rho_D)`, `lambda'` the same, per expert exposure [note:159; L:1434-1439] | - / - / B/D per exposure | T | SDE proxy, stated as a hypothesis [note:88] |
| GQA-muP (`gqa_mup.md`) | `||Delta W|| = Theta(lambda eta ||W||) = Theta(eta ||r||) = Theta(1)`, so `lambda eta = Theta(1)` [note:86; s2:184-188] | 0 / - / - | P in an unstated norm, outcome T | heuristic |
| MSSP (`moe_mss.md`) | "the weight-decay multiplier should always be the inverse of the LR multiplier so that eta * wd stays scale-independent" [note:62; main:616-618] | 0 / 0 / - | T (the shipped rule verbatim) | caption statement |
| TP4b (`tp4b.md`) | `w_t = (1 - lambda) w_{t-1} - eta n^{-c_l} Q_t`; "It's obvious that lambda should be invariant to the width n" [note:249; TP4b.tex:2336-2344] | 0 / - / - | T | the limit with decay is written (Sec. 2.10) [note:293]; other theorems "with analogous modifications" [note:347] |
| munit (`munit.md`) | "With fully decoupled weight decay, optimal lambda stays constant for all layers with increasing width" [note:54; tex:181] | 0 / - / - | T | empirical; "muP does not give a theoretical basis" [note:154; tex:407] |
| u-muP (`u_mup.md`) | "use independent AdamW weight decay" [note:37; sC:5-11], `2^-13` [note:176] | constant | none stated | prerequisite, not a rule |
| Depth-muP, Yang (`tp6.md`) | "Not covered: ... weight decay" [note:19] | | none | |
| Bordelon et al. (`depthwise.md`) | `dW/dt = ... - eta_0 lambda W`, "clearly will admit an infinite width and depth limit" [note:129; L:1925-1941] at `1/sqrt(L)` branches | 0 / 0 / - | T | existence of the limit asserted; gradient flow / SGD, not Adam |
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
  experiments" [tex:874-884]: independent decay `d ~ K^-1/2`: P's exponent on batch and duration at a fixed lr (section 2), not derived there.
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
   `d ~ L^0` (asserted; Bordelon under gradient flow).
3. **No paper derives a decay rule for a gain or a bias.** Most leave them undecayed; Complete(d)P decays them
   through its underived "Rest" row. The mapped-gain cell has no
   precedent either way.

Records in `tests/references.py` style (not applied; the full list is in the part reports' sections 4 and D):

```python
("COMPLETEP_ALPHA_HALF", hidden, "weight_decay"): stands. Add to the reason: the paper matches decay and update
    on "the same scale" (completep.md:154 [app:180-184]) with outcome lr*lambda ~ L^(alpha-1), the per-copy
    match in our reading; the engine holds the horizon.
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

"Transfers": the limit dynamics as a function of the base constant do not depend on size, and do depend on it.

### 4.1 Theorem 1 (fixed horizon): exponent 0 is the only one with a constant in the limit. CONDITIONAL

By (1) `W_t` is a linear combination of `W_0` and `u_0 .. u_(t-1)` with coefficients `a^t`, `eta a^(t-1-j)`.

- (i) They are size-independent iff `d` has exponent 0. The decayed run is then a program of the undecayed one's
  class with other O(1) scalars, so its limit exists whenever that class has one, and depends on `c`. **PROVED**
  given the limit.
- (ii) If `d -> 0`: for the same `u`, `|W_K^(d) - W_K^(0)| <= d K |W_0| + eta U d K^2/2` (from `|a^K - 1| <= dK`),
  a relative `O(dK)` perturbation along the weight. If the map from weights to updates is stable uniformly in size
  over `K` steps, the decayed run tends to the undecayed one for every base constant. **PROVED** given that
  stability (not automatic: Adam's direction at small eps is not Lipschitz).
- (iii) A positive exponent is infeasible at size (`0 < lr*wd < 1`, `DECAY_STEP_STATIONARITY`).

Premises: (a) the undecayed limit exists under the engine's rules (width: Tensor Programs; depth: the engine's
stated premises, no theorem); (b) decay in the limit: TP4b Sec. 2.10 writes the mu-limit with `(1 - lambda)` on the
previous step, "It's obvious that lambda should be invariant to the width" [`tp4b.md:249`, `:293`], the other
theorems "with analogous modifications" [`tp4b.md:347`], relu and `eps = 0` outside its assumptions;
`tensor_engine/tp/` has no decay term; (c) stability as in (ii); (d) a fixed number of steps, or a fixed `c` on
the duration axis. Not established: convergence uniform in `c` (4.4 shows it fails for `rho > 0`) and a unique
minimiser of the limit loss, both needed to transfer an *optimum*.

For an exact scale gauge the limit still depends on the constant: `retract((1-d) W - eta u) = retract(W -
eta/(1-d) u)`, an effective-lr factor `a^-t` (Wang & Aitchison's theorem, `adamw_wd.md:63-65`).

### 4.2 Proposition 1: the per-copy match compares an incoherent sum with a coherent one. PROVED given (i)-(iii)

Premises: (i) per-copy init contributions to the stream of size `L^-alpha`, independent across depth, summing to
`L^(1/2 - alpha)`; (ii) per-copy updates `L^-1` summing coherently to `Theta(1)` (the premise behind the lr rule);
(iii) decay acts along the weight, so its stream displacement is `-d` times the held content on the stream.
Per copy the match is `d = L^(alpha-1)`. On the stream, one step's decay moves `d * (L^(1/2-alpha) + trained
part)`, at most `Theta(d)` for alpha in [1/2, 1], against the update's `Theta(1)`: the decay's stream displacement
is within the update's iff `d <~ 1`, and equal in order at alpha = 1/2 from the first step. So at alpha = 1/2
"decay the size of the update" is `L^-1/2` per copy and `L^0` on the stream; at alpha = 1 the per-copy match is `L^0`
(`rho = 0`) and the stream bound `d <~ 1` agrees. Width is the same statement with fan-in for depth: P_par's `n^-1/2` against `n^0` after the fan-in sum.

Exact model (P_copy at fixed steps): `f = L^-1/2 sum_l w_l phi_l`, fixed independent unit features, `w_l(0) = 1`,
sign step with lr `eta_0 L^-1/2`. Each step moves `f` by `Theta(1)`; decay maps the held part to `(1 - d)` times
itself. T: size-free, `c` acts. P_copy (`d = c L^-1/2`): the loss depends on `c` through `c L^-1/2`; the limit is
flat in `c`.

Along batch and duration P fails outright: `d ~ K^-1/2`, `d*K ~ K^1/2`. Scalar zero-init `w`, the family's mean
step `m_0 K^-1/2`, `eta = eta_0 K^-1/2`: `w_K = eta m (1 - a^K)/d`; T gives `eta_0 m_0 (1 - e^-c)/c`, P gives
`(eta_0 m_0/c) K^-1/2 -> 0`. **PROVED.**

### 4.3 The in-stream gain: the per-step function-space argument is degenerate. PROVED for the homogeneous case

`x_l = g_l * LN(x_(l-1) + f(x_(l-1))) + b_l`. If gain and bias take the same `d`, a step's decay is exactly
`x_l -> (1 - d) x_l`. For a degree-1 homogeneous branch and norm eps 0 the next norm removes it: the first-order
function change of an interior gain's decay is zero for every `d`; only a gain with no norm after it moves the
logits, by `Theta(d)`. Otherwise the residue per block is `d * h * |f|/|x|`, `h` the branch's non-homogeneity
(un-normalised attention scores, branch biases, gelu, eps). So one step's decay is `<= Theta(d h)` against the
update's `Theta(1)`: an upper bound `d <~ 1` and no lower bound. The per-copy `L^-1` counts the radial (gauge)
displacement as functional. The decay acts on this group at second order, through the radius it sets (effective
lr `eta/|g|`, the weight of non-homogeneous terms, `eps/sigma^2`): a statement about time, 4.4 and 4.6.
`h` is not structural: **OPEN**.

### 4.4 Theorem 2 (box): a bound, and what follows from it

**Lemma (PROVED).** If `|u| <= U` then `|W_t - a^t W_0| <= eta U (1 - a^t)/d`, so `|W_t| <= s (a^t + Pi)` in RMS
(geometric sum in (1); operator norm of an `n x n` learned part `<= n eta U/d`).

Under T, `Pi = Pi_0 (X/X_0)^-rho`. **PROVED consequences:**

- Fixed `c`, `X -> infinity`: `Pi -> 0`, the weight tends to `e^(-c t/K)` of its init. The limit exists and depends
  on `c`; it is a forced multiplier on the init that the steps cannot answer.
- The remnant `e^-c` is above the box only while `c + ln(Pi_0) < rho ln(X/X_0)`. Past that the weight is at most
  `2 Pi s ~ X^-rho`: a ceiling that shrinks with size.
- Chain: a branch with `m` decayed factors in series at alpha = 1/2 sums over depth to at most
  `C L^((1-m)/2) d^-m` once the remnants are gone: `m = 1` no obstruction (a matrix writing the stream is not lazy
  at group level), `m = 2`: `L^-1/2`, `m = 3` with the pre-norm gain: `L^-1`.
- Gauge radius (exact in the idealisation: `L` weights in `R^2`, `F = sum_l angle(g_l)`, tangent step `eta_0/L`):
  at fixed `t` the limit's step of `F` is `eta_0 a^-(t+1)`; at fixed `L` it tends to `Theta(L sqrt(d))`. The
  fixed-`t` limit holds only for `t*d < ln L + const`: `stream_map.TRANSPORT`'s per-entry step over a fixed number
  of steps failing in time.

**CONDITIONAL (how far below the remnant-free ceiling):** once the remnant is gone the weight is its learned part,
`eta * EMA(u)`, which carries the lr's `X^-rho` whether the updates are coherent (at the box, `eta U/d`) or not
(`eta U sqrt(K_a/(2d))`, far below it). Coherence over `1/d` steps, the engine's open `K_a` question, sets the
level and the onset, not the exponent: a base with `Pi_0 > 1` whose learned part is incoherent is still
remnant-dominated (section 6.2's `c = 1` run has `Pi_0 = 4` and transfers). What the function loses when the
radius falls is not derived here.

For `rho = 0`, `Pi = Theta(1)` and nothing obstructs a time-uniform limit; none is proved
(`docs/research/uniform_in_time.md` is SGD without decay): **OPEN**.

Practice, by our arithmetic from the notes (not paper claims): Power Lines' `tau_opt` over TPP 20 to 1280 is
`c ~ 4.5 to 40` (`power_lines.md`, lam:129-132); Wang & Aitchison's baseline may be larger (class count
UNVERIFIED, not used). At `c >= 5` the remnant is below 1%: a `rho > 0` group under T is then all learned part,
`eta * EMA(u)`, which carries the lr's `X^-rho`.

### 4.5 N and P_copy hold the box and lose the horizon. PROVED / CONDITIONAL

- For `rho = 0`, N = P = T. On batch and duration N with the family's own response is T. **PROVED** from the
  definitions.
- Under N / P_copy the bias that holds a weight of functional scale is the same at every size; under T it is
  `c X^rho`, above `U` once `X^rho > U/c`: impossible. **PROVED.**
- Under N / P_copy the group's horizon is `c X^-rho`. Where it tends to 0 the decay vanishes (Theorem 1 (ii)); it
  stays above 1 for `X/X_0 <= c^(1/rho)`, which at `c ~ 5 to 40` is a size ratio of 5 to 40 at `rho = 1` and 25 to
  1600 at `rho = 1/2`. Within that range the weight relaxes to the same fixed point, provided the mean update is
  stationary over the longer memory `X^rho/d_0`. **CONDITIONAL.**
- N has no content where the loss is scale-invariant in the weight under SGD (tangent gradients: only `W* = 0`,
  `decay_tangent_momentum` (a)); the radius is then the random-walk balance, 4.6. For hidden matrices every fixed
  point is coherent; the random bulk is in none, so P_par is not a fixed-point statement.

### 4.6 E: T under a coupling the engine does not make; the lr-consistent rule for a gauge radius. PROVED given centred, W-independent updates

- At fixed `K`, E's decay drops out for every group with `q -> 0` (Theorem 1 (ii): `dK = c q K`) and equals T
  where `q ~ 1`.
- If `K = k/q` and `K_a = Theta(1)`: `|W_K|^2/|W_0|^2 = e^(-2ck) + (K_a/2c)(1 - e^(-2ck))`, size-free. E preserves
  the Frobenius radius process under `K ~ 1/q`; `1/q` is `1, n, nL, L^2` across the table, so no scaling of `K`
  serves every group.
- On batch and duration the engine has `K q = O(1)` and `d/q = O(1)` for every group (findings 2026-10-10): E and
  T coincide. That is why "one equilibrium-radius principle gives the batch / duration wd" held, and why it does
  not extend to width or depth.
- Coherence: frozen `u = sign(v w^T)` with E's `d = c eta_0^2/n` tends to operator norm `n/(c eta_0)` after `~n`
  steps, where `d = c` gives `eta_0/c`. The undecayed muP run has operator norm `eta_0 t` anyway; E's fault there
  is that it does not act.
- **Scale-invariant vector group (a gain whose radius is a gauge), long horizon, tangent incoherent steps.** The
  function sees `g/|g|`; the functional step is `eta U/R`. In equilibrium the per-step angle is `sqrt(2d/K_a)`
  whatever the lr (`rotational_equilibrium.md`, Table 1 [main:219-238]). It equals the lr rule's design step
  `X^-rho` iff `d ~ X^(-2 rho)`, the equilibrium rule (for a vector `q = X^(-2 rho)`). T gives an angle `Theta(1)`
  per copy (summed over `L` in-stream gains: `L` times the budget), P_copy `X^(-rho/2)`. So for such a group past
  its relaxation time only E leaves the lr rule standing; `6806e41` shipped this for the in-stream gain before the
  per-step rule replaced it. Scope: for a matrix the angle is Frobenius and the design step is aligned (low rank),
  so the comparison does not carry over (it would ask `d ~ n^-1` on width, where an aligned step's `K_a` is
  large); not claimed. Caveats: under Adam the step is not tangent and `K_a = Theta(1)` is unproved
  (`decay_adam_tangent_orbit`); E's relaxation takes `~1/q` steps (`L^2` for the in-stream gain), before which it
  does nothing; at a fixed horizon T's radius `e^(-ct) s` is an implicit lr warm-up `e^(ct)`, the same at every
  size.
- **Sphere** (incoherent steps): a fixed-radius sphere at the engine's lr rotates by `theta^2 = q` per step, memory
  `~1/q` steps: it realises E's `d = q/2`, not T's memory. With a persistent direction the memory is `q^-1/2`.

### 4.7 Verdict per candidate

| objective | holds | transfers the constant | fails |
|---|---|---|---|
| T | `c` | fixed horizon, every group (Thm 1); `rho = 0`: every horizon, unobstructed | `rho > 0`, `c + ln(Pi_0) > rho ln(X/X_0)`: the weight is capped at a box `~ X^-rho` (Thm 2) |
| P_copy / N | the box, the fixed-point bias | `rho > 0` while `c X^-rho >~ 1`, stationary mean update (conditional) | fixed horizon: vanishes as `X^-rho`; batch / duration as P (`d*K ~ K^1/2`) |
| P_par | | nowhere beyond P_copy | width `n^-1/2`; not a fixed point |
| E ("init") | the random-walk radius | `K ~ 1/q`, incoherent steps; a gauge radius in equilibrium; batch / duration (= T) | width, depth at fixed steps: switches decay off; coherent updates |

For `rho > 0` no multiplicative decay toward zero holds `c`, the box and the radius together. Routes that do not
need the knob: alpha = 1 (no block group has `rho > 0`); a fixed radius on the gauge-like groups (the engine's
sphere); a zero base constant on them; decay toward the init (`W <- W - d (W - W_0)`: `|W - W_0| <= Pi s` for all
`t` by the Lemma, so the radius stays `Theta(s)` with a `1/d` memory on the learned part; another optimizer, not a
coefficient).

Open: no depth limit theorem; decay in the TP limit for general architectures; no time-uniform limit with decay;
the persistence of updates over `1/d` steps (`K_a`, `DECAY_EQUILIBRIUM`); `h` of 4.3; whether a fixed horizon is
loss-optimal along duration (Power Lines' fit says no).

## 5. Recommendation and the engine change

**The theory fixes the rule for `rho = 0` groups and leaves the `rho > 0` default open.** My recommendation is T
as the default with its bound stated and the per-copy rule one argument away; the opposite default (per-copy on
`rho > 0` groups) is defensible on the evidence of 4.4-4.5 and 6.2, and is the owner's call. What is not
optional: the reading is explicit, each group's `rho` is exported, and the principle's text is corrected.

For T as default: it is the derivation in the engine's limit (fixed steps on width and depth, fixed `c` on
duration); no coefficient moves; `lr*wd` stays shared. Against: at `c >= 5` its `rho > 0` groups run on the box,
and what was measured there is the radius falling with size (no function or loss measurement), where the
per-copy rule's failure at small `c` is a fading decay.

1. **Coefficients that move by default: none.** #421's `wd ~ L` on the in-stream gain and bias stands.
2. **Principle text** (claim `weight_decay_equilibrium`, `Optimizer.weight_decay`, `parameterize`, README, findings
   "Weight decay"): the default is "one decay horizon for every group", not "weight decay holds a weight at its own
   scale"; drop "only init carries the principle's content". CLAUDE.md step 6: "Weight decay: one decay horizon
   `lr*wd*steps` for every group; where one copy's step is below its stored weight (alpha < 1 blocks, in-stream
   gains) the horizon, the fixed point and the radius are three rules and the one chosen is stated; on a
   fixed-radius sphere the radius replaces it."
3. **A derived per-rule field** `Rule.step_share: Mono | None`: `(own change)/(forward)` at the parameter's uses,
   the least over uses, `ONE` for a zero init (`_update_share` of `904a097`); exported in `rules_data`. It is
   `X^-rho` on width and depth. No role, name or architecture enters. Along batch and duration the box opens
   (`Pi ~ K^1/2` under T) and the field carries no factor.
4. **Stated text.**
   - `DECAY_HORIZON` (every rule whose decay is the default reading; not the weight-relative override or coupled
     L2, which keep their own): "The decay is a horizon: lr wd has no width or depth exponent and lr wd steps is the
     base constant c, so the init's retention and the learned part's memory are the same functions of the step at
     every size. The constant transfers where the undecayed dynamics do, at a fixed number of steps or a fixed c
     (decay in the Tensor Programs limit is stated for general architectures, not proved). No radius is held."
   - `DECAY_BOX` (rules with `step_share` below `ONE`): "One copy's step is `{step_share}` of its stored weight, so
     its steps cannot restore what the decay erases: |W| <= s (exp(-lr wd t) + P), P = |u|max/(wd s) falling as
     `{step_share}`. At a horizon where exp(-c) is below P the weight is capped at a size-dependent box; the
     fixed-point reading holds P and lets the horizon fall as `{step_share}`; the init reading holds the random-walk
     radius." A bound: no collapse is asserted.
   `DECAY_STEP_STATIONARITY` stays; `DECAY_EQUILIBRIUM` / `DECAY_EQUILIBRIUM_TANGENT` move to the "init" reading,
   whose `K_a = Theta(1)` they are.
5. **`DecayRadius.FIXED_POINT`** (named, non-default): `d = step_share`. Stated premises: the mean update is
   stationary over the memory `1/d`; the group's decay fades at a fixed horizon. Weight-relative steps keep their
   override and coupled L2 its own branch. Cells that move (from `904a097`): in `deep_alpha_half` and
   `deep_normalized_alpha_half` `W_v, W_o, W_up, W_down` `wd L^1/2 n -> n` and `ln_attn, ln_mlp` `L^1/2 -> 1` (the
   normalised model's cells by the commit's stat only); on `cl-fix-postnorm` `ln1, ln2` `L -> 1`. `W_q, W_k`, q/k
   gains, embeddings, readouts, zero-init biases do not move. It makes CompleteP's alpha = 1/2 hidden cells and
   Complete(d)P's "Rest" gain cell agree.
6. **"init" reading:** unchanged, premise corrected: it holds the Frobenius radius under incoherent steps over
   `~1/q` steps; it is not a transfer rule at fixed steps on width or depth; it is the lr-consistent reading for a
   gauge radius at long horizons (4.6). One line in `Assignment.weight_decay`: a sphere's memory is `1/q` under
   incoherent steps.
7. **Composition with batch / duration.** Unchanged and per group already: `_schedule_factor` multiplies each
   group's width / depth `wd` by its own schedule factor (`parameterization.py:231-236`, `sde.py:1285-1288`). The
   default keeps `lr*wd` shared; `FIXED_POINT` makes it per group on depth only, with no change to `sde.py`.
8. **Trained-substack theorem.** Its Lean hypothesis is per layer, `0 <= eta*wd <= 2`
   (`formal/.../TrainedStack/AdamW.lean:34-35`, `:185-191`): satisfied by the default and by any per-group
   `d_g <= 2`. #421's "breaks the hypotheses" is not supported by the code. `claims/trained_stack.py:799-804`
   says its alpha = 1/2 sublayer reduction needs steps `O(L^-1/2)` and fails under a depth-independent `lr*wd`:
   a point for the per-copy rule in the formal work.
   What a per-group depth exponent changes: `tests/test_claims_trained_substack.py:78` (an equality test on that
   upper bound), `tests/test_attention_coherence.py:99-104` (every group's product asserted equal),
   `seeded.escape_scaling` (`seeded.py:397-399`: one pair's two factors need equal exponents; no zoo model has
   such a pair), the witness wording (`TfWitness.lean:171`), `DECAYED_UPDATE_OPERATOR`'s text
   (`assumptions.py:986-990`, which already notes the `sqrt(L)`), `step_correlation.decay_correlation_factor`, the
   CompleteP records, `tests/test_stream_map_decay.py` on the branch, and two goldens' wd cells. Items 3-4 alone
   (a new field, new `Stated`) touch every derivation golden, `rules_data` and the generated claim files.
9. **References:** add section 3's records; D'Angelo, Loshchilov-Hutter, Xie-Li, van Laarhoven need `docs/papers/`
   notes first. Fix the three `docs/research` lines.
10. **Per-group base constants.** Not decaying gains and biases is `c_g = 0`, which transfers trivially and is what
    most papers do; the engine's single `base_weight_decay` cannot express it (`torch_bridge.py:91`). Outside the
    rule, but it is the practical exit for the in-stream gain.

## 6. Validation on the shipped path

`HARD_decay_objective_scripts/decay_objective.py`: `GraphModel`, `param_groups`, `EngineOptimizer` (AdamW), seeds
0, 1, 2, size ratios 1, 2, 4, 8, base lr `1e-2`. Each objective's `lr*wd` exponent is computed from the engine's
rules (lr, init std, the "init" reading); nothing is fitted. Master `7c59478` for `mlp_width` (hidden 32 to 256)
and `alpha_half_depth` (2 to 16 blocks); a worktree of `origin/cl-fix-postnorm` `8131d09` for `postnorm_depth`
(2 to 16 blocks). Only the named class decays. The script's `P_fn` is P_copy here. Slopes are mean +- sd over
seeds; the allowance at these sizes is the engine's `SMALL_SIZES = 0.25`, borrowed, not calibrated for these
statistics.

**6.1 A fixed `lr*wd` has a size-independent function-space effect** (Theorem 1 (i), Proposition 1). Statistic:
`|f_decayed - f_undecayed| / |f_undecayed - f_init|` on a 64-input probe after a number of steps, the two arms sharing
every seed, base `lr*wd = 0.32/steps`. The zero is calibrated: two undecayed runs are bit-equal, asserted in every
cell. Prediction: slope 0 along the axis under T.

| case, decayed class | steps | slope under T |
|---|---|---|
| width, hidden matrices | 16 | -0.02 +- 0.05 |
| width, hidden matrices | 1 | **-0.32 +- 0.06** |
| depth alpha = 1/2, block matrices | 16 | +0.05 +- 0.06 |
| depth alpha = 1/2, block matrices | 1 | -0.02 +- 0.05 |
| depth alpha = 1/2, pre-norm gains | 16 | +0.08 +- 0.05 |
| depth alpha = 1/2, pre-norm gains | 1 | +0.01 +- 0.05 |
| depth post-norm, in-stream gains | 16 | -0.02 +- 0.06 |
| depth post-norm, in-stream gains | 1 | +0.04 +- 0.04 |
| depth post-norm, block matrices | 16 | **+0.31 +- 0.06** |
| depth post-norm, block matrices | 1 | -0.07 +- 0.07 |

Eight of ten cells within the allowance. Misses, not diagnosed: one step from init along width; the post-norm
block matrices at 16 steps (the effect doubles from 2 to 4 blocks, then is flat: 0.22, 0.47, 0.43, 0.46).
The other objectives' columns were run too, but the statistic is linear in `lr*wd` here, so they return the T
slope plus the imposed exponent (e.g. width, 16 steps: -0.56 for P_par, -1.08 for "init"; in-stream gains, 1
step: -0.96, -1.96) and test nothing beyond that linearity. It fails where the effect is small or the T cell
misses: width 1 step -0.85, -1.37; gains 16 steps "init" -1.46 for -2.
The in-stream gain rows do not test interior gains: the model has no norm after its last map and its branches are
relu MLPs (degree 1), so by 4.3 the whole effect can be the last gain's; the gains' biases were not decayed.

**6.2 The radius at the end of the horizon.** RMS entry of the decayed class after 400 steps at base
`lr*wd*steps = c`. Box `= lr/(lr*wd)` (`|u|max = 1`).

`c = 1` (remnant-dominated; base `Pi_0 = 4`): T predicts the remnant `e^-1 = 0.37` of the init at every
depth; the other two predict their own retention `e^(-1/ratio^k)` (rising, not a power law).

| class | objective | radius at ratio 1, 2, 4, 8 | T's slope |
|---|---|---|---|
| post-norm in-stream gains | T | 0.372, 0.345, 0.365, 0.365 | +0.00 +- 0.01 |
| | P_copy | 0.372, 0.574, 0.769, 0.877 (retention 0.37, 0.61, 0.78, 0.88) | |
| | "init" | 0.372, 0.742, 0.926, 0.978 | |
| alpha = 1/2 pre-norm gains | T | 0.415, 0.400, 0.393, 0.383 | -0.04 +- 0.00 |
| | P_copy | 0.415, 0.509, 0.614, 0.704 | |
| | "init" | 0.415, 0.612, 0.781, 0.882 | |
| alpha = 1/2 block matrices | T | 0.108, 0.101, 0.096, 0.092 | -0.08 +- 0.01 |
| | P_copy | 0.108, 0.125, 0.147, 0.165 | |
| | "init" | 0.108, 0.148, 0.185, 0.207 | |
| post-norm block matrices (`rho = 0`) | all | 0.079, 0.062, 0.058, 0.059 | -0.13 +- 0.03 |

At `c = 1` the horizon rule is the depth-invariant one.

`c = 40` (`lr*wd = 0.1` per step; base `Pi_0 = 0.1`, the box binding at the base):

| class | objective | radius at ratio 1, 2, 4, 8 | box | slope |
|---|---|---|---|---|
| alpha = 1/2 pre-norm gains | T | 0.013, 0.0061, 0.0023, 0.0012 | 0.1, 0.071, 0.05, 0.035 | -1.19 +- 0.06 |
| | P_copy | 0.013, 0.013, 0.0096, 0.0095 | 0.1 | -0.19 +- 0.05 |
| | "init" | 0.013, 0.025, 0.034, 0.055 | 0.1, 0.14, 0.2, 0.28 | +0.66 +- 0.04 |
| post-norm in-stream gains | T | 0.023, 0.0018, 0.00075, 0.00032 | 0.1, 0.05, 0.025, 0.0125 | -2.0 +- 0.2 |
| | P_copy | 0.023, 0.0030, 0.0019, 0.0091 | 0.1 | V-shaped |
| | "init" | 0.023, 0.0039, 0.088, 0.53 | 0.1, 0.2, 0.4, 0.8 | retention |
| post-norm block matrices (`rho = 0`) | T | 0.0083, 0.0077, 0.0081, 0.0080 | 0.1 | -0.01 +- 0.01 |
| alpha = 1/2 block matrices | T | 2e-8, 3e-10, 7e-12, 1e-13 | | collapsed |
| | P_copy | 2e-8, 2e-7, 6e-7, 9e-6 | | collapsed |
| | "init" | 2e-8, 4e-4, 2e-3, 9e-3 | | retention |

- The Lemma's bound holds in every cell.
- `rho = 0` under T holds its radius at `c = 40` (-0.01): unobstructed, as 4.4 says.
- **The pre-norm gains are the clean `rho > 0` case: the per-copy rule holds the radius within a factor 1.4 over
  8x depth; T loses a factor 11.** This supports 4.5.
- Under T the radius falls faster than the box in all three `rho > 0` runs (-1.19 for -1/2, -2.0 and 6.3's -1.76
  for -1; #421's lead measured -1.57): about twice the box's exponent. A miss of the `X^-rho` prediction, not
  explained (candidates in `theory_E.md` (e)).
- The post-norm P_copy and "init" rows are not power laws: their upturn is init retention (`e^(-40/8) = 0.007`,
  `e^(-40/ratio^2) = 0.08, 0.54`), and P_copy loses a factor 7.5 from ratio 1 to 2 at a constant box: the
  per-copy rule does not hold this (near-gauge) radius.
- The alpha = 1/2 matrices collapse to zero at the base too (the chain of 4.4 with the box binding): no transfer
  test.

**6.3 Long run with the box open at the base** (post-norm in-stream gains, 2000 steps, `c = 10`, `Pi_0 = 2`):

| objective | radius at ratio 1, 2, 4, 8 | box | slope |
|---|---|---|---|
| T | 0.091, 0.018, 0.015, 0.0016 | 2, 1, 0.5, 0.25 | -1.76 +- 0.28 |
| P_copy | 0.091, 0.027, 0.077, 0.26 | 2 | not monotone |
| "init" | 0.091, 0.090, 0.48, 0.81 | 2, 4, 8, 16 | retention |

The base gains sit at 0.09 with the box at 2: the steps do not hold this radius at all (no mean update along a
near-gauge direction), so the fixed point's saturated-mean premise fails here; P_copy's values at ratios 4 and 8
are its remnant `e^(-10/ratio)` = 0.08, 0.29. No objective gives a depth-flat radius; "init" would need `~L^2`
times longer.

**What the runs do not show.** Whether a tuned constant's *optimum* transfers (no loss optimum was located: the
GPU wd-transfer test, todo); batch or duration; SGD; more than one architecture per class; ratios beyond 8;
interior in-stream gains under a non-homogeneous branch.

## 7. Open questions

1. The default for `rho > 0` groups (section 5): the theory leaves it to the run's `c`.
2. `h`: how much of an in-stream gain's decay survives the next norm (4.3).
3. The radius falling at about twice the box's exponent under T (6.2).
4. Decay in the Tensor Programs limit for general architectures and for depth; time-uniform limits with decay.
5. `K_a` under Adam on scale-invariant weights; the sphere's memory `1/q` against a decayed group's `1/d` (4.6).
6. Whether a fixed horizon is final-loss optimal along duration (Power Lines; findings 2026-10-10).
