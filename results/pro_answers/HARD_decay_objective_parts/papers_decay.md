# Weight-decay theory papers vs the candidate objectives T / P / E / N

Worker report for `BRIEF.md`. Read-only work: nothing run, no engine/test/doc file edited.

Notation (brief): step `W <- (1-d) W - eta u`, `d = lr*wd`, K = D/B steps, s = init entry scale, axes n, L, B, D.
"coupled" = PyTorch AdamW (shrink `lr*wd`), "independent" = Loshchilov-Hutter (shrink `wd` times a schedule
multiplier, no lr), "L2" = decay added to the gradient. Anchors: `[note:N]` = line N of the named
`docs/papers/*.md` note, followed by the note's own TeX anchor. For section B, `[tex:N]` = line of the TeX file
fetched today into the scratchpad (path given per paper). "ours" marks an inference that no paper states.

Fetch status (B): all four arXiv e-prints downloaded (HTTP 200) and read as text only. None is UNFETCHED.
They are NOT source-anchored notes in `docs/papers/`, so by the repo rule they cannot yet be cited in
`tests/references.py`; a `docs/papers/` note would be needed first.

## 0. Findings the lead needs first

1. **No paper in the cluster states a decay rule for a gain or a bias.** Every one either leaves them undecayed or
   says nothing: Wang & Aitchison "Weight decay is not applied to normalization layers in any experiment"
   [adamw_wd:40; L:544]; Kosson et al. "Weight decay is applied only to omega, not to b or other parameters"
   [rotational_equilibrium:21; main:147]; van Laarhoven "we did not use regularization for these parameters"
   [tex:1870]; CompleteP "there is no weight-decay row for any non-hidden parameter" [completep:79]; D'Angelo et al.
   report that decaying LayerNorm weights is neutral at lambda = 0.1 and worse at 0.3 [tex:1890]. The disputed cell
   (post-norm in-stream gain) has no literature precedent on either side.
2. **T is the only objective with a transfer rule behind it in this cluster**, and only for matrices with fan-in
   scaling under muP lr (width) and along dataset size at fixed B. It has one theorem (scale-invariant networks,
   Wang & Aitchison) and otherwise rests on an empirical hypothesis.
3. **E and N are mechanisms, not rules, in every paper that derives them.** Kosson et al. and van Laarhoven derive
   the equilibrium radius as an OUTPUT of (eta, lambda); nobody prescribes d to hold the radius at init. Xie & Li
   prove the box `|W_ij| <= 1/wd` only full-batch and say it is unlikely to be reached under large gradient noise.
4. **P_fn appears once**, in CompleteP's appendix heuristic (decay term on the scale of the gradient term at the
   layer output), and it is exactly the rule that disagrees with the engine in depth (`lr*lambda ~ L^-1/2`).
5. **Equilibrium links T and E** (Kosson Table 1; Wang & Aitchison appendix): at equilibrium the per-step relative
   update is `sqrt(2d)` whatever the lr, and the radius is `eta U / sqrt(2d)`. So fixing d (T) fixes the equilibrium
   rotation; fixing the radius at s (E) gives `d = (eta U / s)^2 / 2`, the brief's E up to the factor 1/2. The two
   coincide only where `eta U / s` has exponent 0.
6. Two suspected paper errors found in fetched sources (section B4): van Laarhoven's printed effective learning
   rates `sqrt(eta/lambda)` and `cbrt(eta^2/lambda)` contradict the paper's own next sentence; `sqrt(eta*lambda)` and
   `cbrt(eta^2*lambda)` follow from its own norms and agree with Kosson Table 1.

## A. Notes already in `docs/papers/`

### A1. Wang & Aitchison, arXiv 2405.13698v3 (`adamw_wd.md`)

Convention: coupled (PyTorch AdamW) [adamw_wd:8, 19; L:387-396].

| item | statement | anchor |
|---|---|---|
| EMA view | `1/tau_iter;t = eta_t*lambda`, `ema_t = w_t`, `q_t = -(1/lambda) m_hat/(sqrt(v_hat)+eps)` "recovers AdamW"; constant eta: `tau_iter = 1/(eta*lambda)` | [adamw_wd:21-23; `eq:ema_quantities`, L:407-413] |
| weighted average | `w_t = (1/tau_iter) sum_t' exp(-(t-t')/tau_iter) q_t'`; "The EMA averages over roughly the last tau_iter minibatch updates" | [adamw_wd:24; L:421-429] |
| approximation | the q_t are correlated with the weights; EMA used "as an approximation" | [adamw_wd:35; L:431] |
| tau_epoch | `tau_epoch = tau_iter / M = 1/(eta*lambda*N/B)`, M = N/B iterations per epoch; computed at the initial lr | [adamw_wd:25-27; `eq:tauepoch`, L:666-670, L:644] |
| dataset size | "as dataset size increases, the optimal tau_epoch should remain approximately fixed"; `lambda = 1/(eta*M*tau_epoch)`; "optimal weight decay scales with 1/dataset size under a fixed learning rate schedule" | [adamw_wd:36, 50; L:675, `eq:lambda:dataset_size` L:679-683, L:304] |
| model size | `eta = eta_base/s`, `lambda = s*lambda_base`, so `tau_iter = tau_iter;base`; with fixed lambda `tau_iter = s*tau_iter;base` | [adamw_wd:51-52; `eq:improved_mup` L:868-877, `eq:standard_mup` L:849-858] |
| learned size | `W_ij ~ 1/lambda`; with `lambda ~ fan_in`, `W_ij ~ 1/fan_in`, giving `y_i ~ 1` | [adamw_wd:39, 53; L:955-966, L:1612] |
| relative update | steady-state EMA with coefficient gamma has relative update `r = sqrt(2*gamma)` | [adamw_wd:54; L:1544-1608] |
| theorem | scale-invariant net, `w_0 = sigma*xi`, same `eta_t*lambda` trajectory, same `eta_0/sigma`: `w'_t = w_t/c` with `c = sigma/sigma' = eta/eta' = lambda'/lambda = eps'/eps` | [adamw_wd:63-65; Theorem `thm`, L:443-482] |

Answers to the lead's questions:
- **Does the model-size rule depend on the lr scaling being muP's?** Yes. The rule is "keep tau_iter fixed"; lambda
  proportional to s follows only because eta is proportional to 1/s: "to keep tau_iter fixed with eta ~ 1/s one must
  take lambda ~ s" [adamw_wd:83; L:862-877]. Read per group it is `wd = 1/(lr*tau_iter)`, the engine's "update"
  reading (ours: the paper writes it only for the fan-in factor s).
- **Which layers?** Stated only through `s = fan_in/fan_in_base` [adamw_wd:29; L:843-847]. Experiments use the `mup`
  library's per-type lr; no decay rule is stated for the embedding [adamw_wd:132]; normalization layers are not
  decayed [adamw_wd:40; L:544]. Depth is not scaled [adamw_wd:10].
- **Experiments**: ResNet-18 / ViT on ImageNet-32 subsets, 3 seeds, dataset size [adamw_wd:93; L:684-694]; NanoGPT
  124M on 1/4, 1/2, all of OpenWebText, 1 seed [adamw_wd:94; L:696]; width s in {0.5, 1, 2} ResNet-18
  [adamw_wd:96; L:880-891]; 8-layer GPT widths 256/512/1024 [adamw_wd:97; L:893]; weight norm follows `c/lambda`
  [adamw_wd:99; L:1610-1624]; theorem check needs output batchnorm, a decoupled lr for normalization scale/bias and
  an eta-dependent init [adamw_wd:92; L:1348-1372].
- **Stated limits**: the width optimum may still drift up, suggesting `lambda_base ~ s^alpha`, alpha > 1, "we would
  need more, larger-scale experiments" [adamw_wd:96; L:889-891]; B fixed in all experiments [adamw_wd:10; L:983];
  the batch statements (`eta ~ B` or `lambda ~ B`) are related-work remarks with no experiment [adamw_wd:56; L:983];
  one-epoch LLM optimum is not constant, `tau_epoch ~ TPP^-0.527` per Bergsma et al. [adamw_wd:86; L:984]; the
  theorem needs scale invariance and an eta-aware init [adamw_wd:38; L:1358-1365].

Normalised (exponents; "-" = not scaled by the paper):

| class | axis | d = lr*wd | wd (coupled) | condition |
|---|---|---|---|---|
| weights with fan-in scaling | n | 0 | +1 | lr ~ n^-1 (muP Adam) |
| same | L | - | - | depth not scaled |
| all decayed weights | D (their N) | -1 | -1 | B and eta fixed |
| all decayed weights | B | +1 | +1 (eta fixed) or 0 (eta ~ B) | remark only, untested |
| norm gains / biases | any | none | none | not decayed |

Objective: **T** (`d*K` invariant: tau_epoch at fixed epoch count is `1/(d*K)` up to the epoch count). The
consistency argument `W_ij ~ 1/lambda ~ 1/fan_in` is an **N**-type check at the aligned scale, and it agrees with T
for this class. Justification: algebraic identity (EMA form) + one theorem (scale-invariant) + empirical hypothesis
(constant tau_epoch).

### A2. Kosson, Messmer, Jaggi, arXiv 2305.17212v4 (`rotational_equilibrium.md`)

Conventions analysed: AdamW coupled (`eta*lambda*p`), SGDM with L2 inside the momentum buffer, Adam+L2, Lion
[rotational_equilibrium:9, 28-31; main:233, 277-280, 825-827].

| quantity | AdamW | SGDM | anchor |
|---|---|---|---|
| equilibrium norm | `sqrt(eta*C/(2*lambda))`; exact `sqrt(eta*C/(2*lambda - eta*lambda^2))` | `(eta*E||g~||^2 / (2*lambda*(1-alpha)))^(1/4)` | [rotational_equilibrium:69, 74-75; Table `tab:equilibrium_summary` main:219-238, `eq:adamw_equilibrium_norm` main:310-312, main:857] |
| expected rotation per step | `sqrt(2*eta*lambda*(1-beta1)/(1+beta1))` | `sqrt(2*eta*lambda/(1+alpha))` | [rotational_equilibrium:68; main:219-238] |
| rotational diffusion rate | `sqrt(2*eta*lambda)` | `sqrt(2*eta*lambda/(1-alpha))` | [rotational_equilibrium:95; Table `tab:equilibrium_diffusion` main:1677-1698] |
| approach to equilibrium (AdamW) | `E[w_i^2] = E[w_0^2] a^i + eta^2 C/(2 eta lambda - eta^2 lambda^2) (1 - a^i)`, `a = (1 - eta*lambda)^2` | not given in closed form | [rotational_equilibrium:82; `eq:adamw_norm_convergence` main:295-305] |

- **Time to equilibrium**: the paper states no time constant; `a^i` gives `1/(2d)` steps for the squared norm
  (the note's reading, [rotational_equilibrium:216]). "the weight decay value affects the convergence rate towards
  equilibrium" [rotational_equilibrium:83; main:471]. Ours: equilibrium is reached only where `d*K >> 1`.
- **Assumed**: gradient dominated by minibatch noise, "a random walk"; scale-invariant weights; "this is not meant
  to be a formal theoretical analysis" [rotational_equilibrium:10; main:195-203]; eps and bias correction dropped,
  `E<u, w> = 0`, `E||u||^2 = eta^2 C` [rotational_equilibrium:39-45; main:284-293]; validity "when beta1, beta2 are
  low compared to a" [rotational_equilibrium:44; main:308]. No theorem environments [rotational_equilibrium:4].
- **Non-scale-invariant weights**: a radial gradient component acts as extra decay,
  `lambda_u = -E[u_par]/(eta*||w||)`, `lambda_e = lambda + lambda_u`; predictions use lambda_e
  [rotational_equilibrium:57, 108-109; main:339-341, 1239-1244]. The final FC layer of ResNet-50 deviates
  [rotational_equilibrium:161; main:448-457].
- **Gains and biases**: undecayed [rotational_equilibrium:21; main:147]; their size is the absolute update
  `eta_g`, and "Weight decay can therefore be seen as a scaling factor for the effective (equilibrium) update size
  of the weights (eta_r) relative to other parameters such as biases (eta_g)" [rotational_equilibrium:129;
  main:526]. The rotational wrapper has an "optional learnable gain for scale-sensitive weights"
  [rotational_equilibrium:125; main:1269-1320].
- **Scaling axes: none** [rotational_equilibrium:11].

Normalised (per entry, AdamW, constants dropped): `R = eta / sqrt(2d)`; per-step relative update `sqrt(2d)`.
The brief's E (`d ~ (eta*U/s)^2`) is this balance solved for `R = s`. Objective: **E as mechanism**; the paper's
own target is balanced rotation (equal `eta_r` across neurons and layers), which under AdamW is equal d, i.e.
**T at fixed K** (ours: with per-group lr this reads `wd ~ 1/lr`, the engine's "update" reading; the paper has one
global eta and lambda). Justification: heuristic derivation + simulation + measurements; no rule along n, L, B, D.

### A3. Power Lines, arXiv 2505.13738v2 (`power_lines.md`)

Convention: coupled AdamW with muP lr [power_lines:21; `eq:adamw` lam:61-63].
- `tau = tau_iter/S = B/(eta*lambda*D)` [power_lines:23-24, 54; `eq:tepoch` lam:103-117].
- `tau_opt(TPP) = c_tau * TPP^m_tau`, `c_tau = 1.084`, `m_tau = -0.527`, R^2 = 0.975 [power_lines:55;
  `eq:tepoch_scaling` lam:129-132].
- `lambda_opt = B / (eta * D * tau_opt(TPP))` [power_lines:56; `eq:lambdaopt` lam:143-146].
- "The optimal tau remains stable as B scales; lambda_opt scales linearly with B" [power_lines:89; Finding 1,
  lam:168], only below B_crit [power_lines:40; lam:171-177]. "With AdamW, we should adjust lambda, not eta, as B
  changes" [power_lines:90; lam:212].

Normalised (`d = 1/(tau*K)`; N = parameter count):

| axis | d | wd (coupled, eta fixed) | note |
|---|---|---|---|
| B (fixed N, D) | +1 | +1 | `d*K` invariant |
| D (fixed N, B) | -0.473 | -0.473 | `d*K ~ D^0.527`, not invariant |
| N at fixed D, B | -0.527 in N (ours: n^-1.054 at fixed depth, with N ~ L n^2) | n^-0.054 if eta ~ n^-1 (ours) | [power_lines:172] states the N-axis conflict |
| fixed TPP | `d ~ 1/K` | | agrees with T |

Objective: **T along B; a fitted departure from T along D and N.** Justification: empirical fit (about 400 runs,
eta not re-tuned [power_lines:39]).

### A4. SCG batch, arXiv 2603.21191v2 (`scg_batch.md`)

Frank-Wolfe form `x <- (1 - beta) x + ...`; "a Frank-Wolfe stepsize of this form is used in practice when employing
decoupled weight decay" [scg_batch:34; main:353]. Rule: `beta_* ~ 1/K` [scg_batch:59, 162; `eq:critical_stepsize`
main:350-352]. No separate decay coefficient and no manifold variant [scg_batch:25, 150]. The heuristic
longer-horizon baseline is `beta_1 = sqrt(T_0)/sqrt(T_1)` [scg_batch:81; main:1304-1306], which the note flags as
inconsistent with the prior work it cites [scg_batch:141].
Normalised: `d = beta ~ B^+1 D^-1`; ball radius (= 1/wd in the `docs/research/scg_batch.md` reading) exponent 0.
Objective: **T**, executed as **N** (iterates stay in the norm ball; the ball is the constraint set). Justification:
upper-bound theorem with a sufficient parameter choice, not a trajectory match (`tests/references.py:302-305`).

### A5. Notes with a convention or a remark but no scaling rule

| note | what it states | anchor | objective |
|---|---|---|---|
| `lion.md` | coupled: `theta_t = theta_{t-1} - eta_t (sign(c_t) + lambda*theta_{t-1})`; "the value of lambda used for Lion is 3-10x larger than that for AdamW in order to maintain a similar strength" | [lion:26, 41; L:1129, L:553, 1011-1012] | holds `d = lr*lambda` across optimizers: T at fixed K; empirical O(1) constant |
| `lars.md` | L2 inside the trust ratio, `lambda^l = eta*||w||/(||grad L|| + beta*||w||)`; quotes Krizhevsky: scale B by k, "increase LR by k while keeping other hyper-parameters (momentum, weight decay, etc) unchanged" | [lars:35, 28; L:246, L:109] | SGD L2 with lr ~ B at fixed epochs gives `d ~ B`, `d*K` invariant: T; heuristic, not the paper's own claim |
| `lamb.md` | decay inside the layer-normalised direction `r + lambda*x`; default lambda = 0.01; theorems only for lambda = 0 | [lamb:43-45, 51, 26; alg:60, app:283-289, alg:67, alg:83] | none; the per-step shrink is not `lr*lambda` here |
| `adafactor.md` | "Weight decay is not part of the algorithm" | [adafactor:50, 144] | none |
| `critical_batch.md` | decay swept, "little effect on the critical batch size", disabled | [critical_batch:21, 133; appendix:96-98, 121-122] | none |
| `token_horizons.md` | fixed decay 0.1; weight decay "not studied" | [token_horizons:23, 44, 92; discussion:7, appendix:7-27] | none stated. Ours: fixed lambda with the fitted `LR* ~ D^-0.32` [token_horizons:11-12] makes `d ~ D^-0.32`, neither T's -1 nor a tuned decay |
| `shallow_horizons.md` | no decay content (only our remark at [shallow_horizons:123]) | | none |
| `normalized_lr_transfer.md` | "weight decay 0" | [normalized_lr_transfer:9; exp:11-12] | none |
| `fslr.md` | AdamW decay 0.1 in one appendix run; decay not discussed | [fslr:138, 191] | none |

### A6. Outside the assigned list, same cluster, already anchored (for the lead's table)

- CompleteP: "choose lambda so the decay term `eta*lambda*h^{l+1}` is on the same scale as the gradient term";
  `lambda = Theta_{N,L}(N)`; "no additional depth correction to the weight decay parameter lambda is required"
  [completep:109, 154; app:141-184]. With `eta ~ L^(alpha-1)/N`: `d ~ n^0 L^(alpha-1)`. Objective **P_fn**;
  heuristic SignGD argument; hidden weights only [completep:79].
- Complete(d)P: AdamW SDE multipliers `m_k m_eta^2 = 1`, `m_lambda = m_eta` [complete_d_p:128; cdp:99-104], so
  `d ~ 1/K`: **T**, by SDE trajectory matching. Width rule inherited from CompleteP without derivation
  [complete_d_p:189]. AdamLH: `m_lambda = m_eta^2` [complete_d_p:131; cdp:109], the same d.
- munit scaling: "With fully decoupled weight decay, optimal lambda stays constant for all layers with increasing
  width" [munit:54; tex:181], an empirical claim [munit:37; tex:407-409, 581]: `d ~ n^0` for every layer. T,
  empirical.

## B. Papers fetched from arXiv today (not in `docs/papers/`)

Scratchpad root: `/tmp/claude-0/-home-user-Tensor-Engine/5688be5d-6c93-5f19-bd43-85d959802e3d/scratchpad/papers/`.

### B1. Loshchilov & Hutter, arXiv 1711.05101 (`1711.05101/x/iclr2019_crc.tex`)

- Decay as a per-step rate: `theta_{t+1} = (1 - lambda) theta_t - alpha * grad f_t(theta_t)`, "lambda defines the
  rate of the weight decay per step" [tex:234-240, `eq:wdecay`].
- Proposition 1 (SGD): decay lambda equals L2 with `lambda' = lambda/alpha` [tex:243-245]; "the best value of
  lambda' is tightly coupled with the learning rate alpha" [tex:249].
- AdamW step: `theta_t <- theta_{t-1} - eta_t (alpha * m_hat/(sqrt(v_hat)+eps) + lambda*theta_{t-1})` [tex:301];
  SGDW: `- eta_t*lambda*theta_{t-1}` [tex:279]. eta_t is the schedule multiplier, alpha the lr [tex:314].
- Proposition 3: with a fixed preconditioner decay equals a scale-adjusted L2; it "does not directly apply to
  practical adaptive gradient algorithms" [tex:393-402].
- Bayesian-filtering reading: decay is the state-transition regulariser `A = lambda*I`, "multiplying the current
  mean estimate theta_t by (1 - lambda) at each step" [tex:421-426].
- Normalised weight decay: "lambda = lambda_norm * sqrt(b/(B T))", "b is the batch size, B is the total number of
  training points and T is the total number of epochs"; "lambda_norm can be interpreted as the weight decay used if
  only one batch pass is allowed"; "our choice of normalization is merely one possibility informed by few
  experiments" [tex:874-884].

Normalised: independent convention, `d = eta_t*lambda` with no lr factor; `b/(B T) = 1/K`, so `d ~ K^-1/2`, i.e.
B^+1/2, D^-1/2; no n or L rule; no per-class rule. Objective: **none of the four** (`d*K ~ K^1/2`); the nearest is
T with the exponent halved. Justification: empirical ("few experiments"). The Bayesian reading is a T-type
mechanism (a forgetting rate per step), offered as intuition.

### B2. Xie & Li, arXiv 2404.04454 (`2404.04454/x/sections/*.tex`)

- Convention: coupled, `x_t <- x_{t-1} - eta_t m_t/sqrt(v_t) - lambda*eta_t*x_{t-1}` [intro.tex:14].
- Theorem `thm:main`: for continuously differentiable L, `beta1 <= beta2 < 1`, non-increasing eta_t with divergent
  sum, "if the iterates of AdamW ... converges to some x_inf, then x_inf is a KKT point ... of the constrained
  optimization problem min_{||x||_inf <= 1/lambda} L(x)"; convex L gives the constrained minimiser
  [intro.tex:27-33]. "in the deterministic case, where a full-batch loss is used" [intro.tex:26].
- Fixed point: `Delta_inf = -lambda * x_inf`, `||Delta_inf||_inf <= 1` [adamw.tex:8-10], the brief's
  `d W* = -eta E[u]`.
- Entering the ball: `||x_t|| - 1/lambda <= max(exp(-lambda * sum eta_i) (||x_0|| - 1/lambda), 0)` for updates of
  norm at most 1; "It can hold under non-deterministic settings" [warm_up.tex:11-13].
- Normalised steepest descent with decay equals Frank-Wolfe on the ball of radius 1/lambda with step
  `gamma_t = eta_t*lambda` [warm_up.tex:17-19] (the SCG paper's beta).
- Finite-time bound per coordinate, constant eta [adamw.tex:39-43]; convex rate `O(H/(T lambda^2))`
  [intro.tex:39].
- Limits: `beta1 <= beta2` is necessary, with a counter-example [adamw.tex:13]; "it is unlikely that the 1/lambda
  upper bound can be reached when there is large gradient noise, especially when beta2 is very close to 1"
  [discussions.tex:3].

Normalised: no scaling rule on any axis. Box radius `1/wd` per entry; contraction to it takes about `1/d` steps
(`exp(-lambda*sum eta) = exp(-d*K)`), so N is active only where `d*K` is at least order 1 (ours). Objective: **N**;
justification: theorem (deterministic, convergence assumed) plus an unconditional update bound.

### B3. D'Angelo, Andriushchenko, Varre, Flammarion, arXiv 2310.04415 (`2310.04415/x/neurips_2024.tex`)

- Over-training (SGD with L2): "the l2-norm of the learned model's parameters is inconsequential" [tex:345];
  "Constraining the parameter norm hinders the decrease of the CE, thereby enabling non-vanishing noise in SGD"
  [tex:374]; Conjecture `conj:general`: the mean of the stationary distribution is a stationary point of
  `L_lambda(w) + eta*sigma^2_{eta,lambda} ||J(w)||_F^2` [tex:526-529]; "the minimum error is not achieved by a
  single combination of eta and lambda, but rather along a contour where their product eta x lambda appears to be
  constant"; "the product eta*lambda is the quantity controlling the regularization"; optimum
  `eta*lambda ~ 0.005` on Tiny-ImageNet [tex:540-543].
- Under-training (LLM, AdamW): "WD in combination with sign SGD ... is equivalent to projected SGD on the sphere,
  with an effective LR eta_eff ~ eta_t/||w_t||_2" [tex:836]; a no-decay run with the matched effective lr schedule
  gives "the same loss profile as the original AdamW run" [tex:900-904]; matching `eta_t/||w_t||_2` rather than
  `eta_t/||w_t||_2^2` "is critical for AdamW" [tex:908]; decay "modulates the ELR to attune the bias-variance
  tradeoff" [tex:1065]; decay prevents late divergence in bfloat16 [tex:1023-1028].
- LayerNorm weights: decaying them "leads to the same effect for smaller lambda (like 0.1) but underperforms on
  larger lambda (like 0.3)" [tex:1890].
- Limits: "we do not prove new theoretical results" [tex:1072]; the sphere argument needs sign(grad) determined by
  the direction, "when the function l is scale-invariant or homogeneous" [tex:852].

Normalised: no rule along n, L, B or D. The only quantitative statement is "optimal `d = eta*lambda` constant along
the (eta, lambda) contour" at fixed model and run: **T at fixed K**, empirical. The LLM mechanism is **E-type**
(decay matters through the radius, via the effective lr); it is a mechanism, with no target radius.

### B4. van Laarhoven, arXiv 1706.05350 (`1706.05350/x/paper-regularization.tex`)

- Convention: L2, `L_lambda(w) = L(w) + lambda*||w||_2^2` [tex:1118] (no 1/2), plain SGD [tex:1243].
- "L2 regularization has no regularizing effect when combined with normalization. Instead, regularization has an
  influence on the scale of weights, and thereby on the effective learning rate" [tex:1007-1008];
  `L_lambda(alpha*w) = L_{lambda*alpha^2}(w)` [tex:1129].
- "The effective learning rate in terms of the normalized w' is then eta_eff = eta/||w||_2^2" [tex:1265]; "by
  decreasing the scale of the weights, weight decay increases the effective learning rate" [tex:1266].
- Optimal lr: "eta*(lambda) must be proportional to 1/lambda" [tex:1272-1276]; RMSProp:
  `eta*(lambda) ~ 1/sqrt(lambda)` [tex:1509].
- Equilibrium: `E||w_next||^2 = (1 - eta*lambda)^2 ||w||^2 + eta^2 gamma^2 sigma^2 / (2||w||^2)`, converged norm
  `(eta^2 gamma^2 sigma^2 / (4 eta lambda - 2 eta^2 lambda^2))^(1/4) ~ O((eta/lambda)^(1/4))` [tex:1350-1358];
  momentum `(eta/((1-rho)*lambda))^(1/4)` [tex:1480]; RMSProp / Adam with L2 `O((eta/lambda)^(1/3))`
  [tex:1446-1448, 1524-1526]. Model: inputs and output gradients "drawn from some simple probability distribution"
  after convergence [tex:1335-1337].
- Gains: "we did not use regularization for these parameters, though preliminary experiments show that
  regularization here does not affect the results"; with ReLU "the only parameters that are actually regularized
  are the gamma's for the last layer" [tex:1870-1871].

SUSPECTED paper error (ours): the printed effective rates `eta_eff = sqrt(eta/lambda)` [tex:1364, 1442] and
`cbrt(eta^2/lambda)` [tex:1446, 1528] do not follow from the paper's own `eta/||w||^2` and `eta/||w||` with its
norms, which give `sqrt(eta*lambda)` and `cbrt(eta^2*lambda)`; the next sentence, "Picking eta ~ 1/lambda ...
results in a constant effective learning rate" [tex:1365], holds only for the product form. The product forms match
Kosson Table 1 (SGDM `sqrt(2 eta lambda/(1+alpha))`; Adam+L2 "rotation depends on eta^2*lambda"
[rotational_equilibrium:68, 78]).

Normalised: SGD L2, `d = 2*eta*lambda` under the paper's objective (it writes `(1 - eta*lambda)^2`); equilibrium
relative step `~ sqrt(d)`; no scaling axes; holds for scale-invariant weights only. Objective: **E as mechanism**;
its only prescription, `eta ~ 1/lambda`, is "d fixed": **T at fixed K**. Justification: exact rescaling identity
plus a heuristic Gaussian model.

## C. Classification summary

| paper | convention | d along n | L | B | D | classes covered | objective | justification |
|---|---|---|---|---|---|---|---|---|
| Wang & Aitchison | coupled | 0 (lr ~ n^-1) | - | +1 (remark) | -1 (fixed B) | fan-in weights; norms undecayed | T (+ N check) | identity + theorem (scale-invariant) + empirical hypothesis |
| Kosson et al. | coupled / L2 | - | - | - | - | scale-invariant weight vectors; gains, biases undecayed | E mechanism; target = equal rotation = T | heuristic + measurement |
| Power Lines | coupled | (-1.054 at fixed D, ours) | (-0.527 at fixed D, ours) | +1 | -0.473 | one global lambda | T in B; fitted departure in D, N | empirical fit |
| SCG batch | FW step | - | - | +1 | -1 | whole iterate | T (N as constraint) | upper-bound theorem |
| CompleteP | coupled | 0 | alpha - 1 | - | - | hidden weights | P_fn | heuristic |
| Complete(d)P | coupled | 0 | (inherits) | +1 | -1 | hidden, unembedding | T | SDE matching |
| munit | independent | 0 | - | - | - | all layers | T | empirical |
| Loshchilov & Hutter | independent | - | - | +1/2 | -1/2 | global | none (half of T) | few experiments |
| Xie & Li | coupled | - | - | - | - | every coordinate | N | theorem, full-batch |
| D'Angelo et al. | L2 (SGD), coupled (AdamW) | - | - | - | - | global; LayerNorm decay hurts at 0.3 | T at fixed K; E mechanism | empirical + conjecture |
| van Laarhoven | L2 | - | - | - | - | scale-invariant weights; gains undecayed | E mechanism; T at fixed K | identity + heuristic |
| Lion / LARS | coupled / L2 | - | - | (+1, LARS quote) | - | global | T | empirical / heuristic |

What each objective would say for the disputed and neighbouring cells, using only the formulas above (ours;
Adam, U = 1, engine lr and init from the brief's table):

| class | lr | s | T: wd | P_par (d = lr/s): wd | E (d = (lr/s)^2): wd | box 1/wd at the shipped "update" wd |
|---|---|---|---|---|---|---|
| hidden matrix, alpha = 1 | n^-1 | n^-1/2 | n | n^1/2 | 1 | n^-1 (W&A's aligned scale) |
| hidden matrix, alpha = 1/2 | L^-1/2 n^-1 | n^-1/2 | L^1/2 n | n^1/2 | L^-1/2 | L^-1/2 n^-1 |
| pre-norm gain, alpha = 1/2 | L^-1/2 | 1 | L^1/2 | 1 | L^-1/2 | L^-1/2, below the gain's init radius 1 |
| q/k norm gain, alpha = 1/2 | L^-1/4 | L^-1/4 | L^1/4 | L^1/4 | L^1/4 | L^-1/4, equal to its init radius |
| post-norm in-stream gain (PR #421) | L^-1 | 1 | L | 1 | L^-1 | L^-1, below the gain's init radius 1 |

The E column reproduces the brief's "init" column and the P_par value reproduces the blind solver's `wd ~ 1`, so
the three names in the brief match the three readings in the dispute. The last column is the Xie & Li box at the
shipped value: for a gain of radius 1 the shipped decay puts the deterministic fixed-point box below the init
radius, already on master for the alpha = 1/2 pre-norm gains (L^-1/2), more strongly for the post-norm gain (L^-1).
This is an implication of a full-batch theorem applied outside its stated regime; it is not a paper claim and not a
derivation.

## D. Agreement / disagreement records (in `tests/references.py` style; nothing was edited)

Engine values are the brief's table (Adam, muP gauge, "update" reading unless stated) and its batch/duration line.
Keys follow the existing `(RECORD, [parameter,] quantity)` shape. Records for section B papers need a
`docs/papers/` note before they could be added.

```python
# --- Wang & Aitchison (docs/papers/adamw_wd.md) ---
("ADAMW_WD_WIDTH", "hidden", "weight_decay"):
    paper  = Mono.of(width=1)            # eq:improved_mup [L:868-877], with lr n^-1
    engine = Mono.of(width=1)            # AGREE (update reading); init reading gives width=0: DISAGREE
("ADAMW_WD_WIDTH", "hidden", "per_step_decay"):
    paper  = Mono()                      # tau_iter = tau_iter;base
    engine = Mono()                      # AGREE
("ADAMW_WD_WIDTH", "embedding", "weight_decay"):
    paper  = None                        # no rule stated [adamw_wd:132]
    engine = Mono()                      # NOT COMPARABLE (NOT_ENGINE_COEFFICIENTS-style: paper silent)
("ADAMW_WD_WIDTH", "norm_gain", "weight_decay"):
    paper  = "not decayed"               # [L:544]
    engine = per brief table             # NOT COMPARABLE: paper has no rule; engine decays gains
("ADAMW_WD_DATASET", "per_step_decay"):
    paper  = Mono.of(tokens=-1)          # eq:lambda:dataset_size [L:679-683], B and eta fixed
    engine = Mono.of(batch=1, tokens=-1) # AGREE on d ~ 1/K
("ADAMW_WD_DATASET", "weight_decay"):
    paper  = Mono.of(tokens=-1)          # eta held fixed
    engine = Mono.of(tokens="-1/2")      # DISAGREE in the split only: engine lr ~ D^-1/2 (already in
                                         # adamw_wd.md 9b.1); a differing assumption (SDE noise regime), not d
("ADAMW_WD_BATCH", "weight_decay"):
    paper  = Mono.of(batch=1) or lr ~ B  # related-work remark, untested [L:983]
    engine = Mono.of(batch="1/2")        # same d ~ B, different split (adamw_wd.md 9b.4)

# --- Kosson et al. (docs/papers/rotational_equilibrium.md) ---
("ROTATIONAL_EQUILIBRIUM_ADAMW", "equilibrium_radius_sq"):
    paper  = "eta*C/(2*lambda)"          # Table 1 [main:219-238]; exact form [main:310-312]
    engine = "eta^2 U^2/(1-(1-d)^2)"     # AGREE in exponents (claim weight_decay_equilibrium part (a));
                                         # constants differ by (1-beta1)/(1+beta1) if U is the per-step norm
                                         # (rotational_equilibrium.md 9b, first bullet)
("ROTATIONAL_EQUILIBRIUM_ADAMW", "premises"):
    paper  = "scale-invariant weight, noise-dominated random walk"   # [main:195-203]
    engine = "update orthogonal to the weight, constant norm"        # DIFFERING ASSUMPTION: the engine's
                                         # DECAY_EQUILIBRIUM is applied to gains, biases and non-scale-invariant
                                         # weights, which the paper leaves undecayed [main:147]
("ROTATIONAL_EQUILIBRIUM_ADAMW", "init_reading"):
    paper  = None                        # no prescription that the radius equal the init radius
    engine = "d = (step/radius)^2"       # NOT A PAPER RULE: the formula is the paper's, the target is ours

# --- Power Lines: existing records POWER_LINES_ADAMW stand (tests/references.py:315-357). Addition: ---
("POWER_LINES_ADAMW", "per_step_decay_width_at_fixed_d"):
    paper  = Mono.of(parameters="-0.527")  # from eq:tepoch + eq:tepoch_scaling at fixed D, B (ours; conflict
                                           # stated at power_lines.md:172)
    engine = Mono()                        # DISAGREE: fitted final-loss optimum vs trajectory matching
("POWER_LINES_ADAMW", "weight_decay_batch"):
    paper  = Mono.of(batch=1)            # Finding 1 [lam:168], eta fixed, B < B_crit
    engine = Mono.of(batch="1/2")        # same d ~ B; split differs (power_lines.md 9b.1)

# --- SCG: existing SCG_BATCH["fw_stepsize"] = B/D agrees with engine lr*wd (references.py:306, 664). ---

# --- CompleteP: existing ("COMPLETEP_ALPHA_HALF", hidden, "weight_decay") stands (references.py:180-184). ---
# Classification to add to its reason: the paper's desideratum is P_fn ("decay term eta*lambda*h on the same scale
# as the gradient term", completep.md:154 [app:180-184]); the engine's is T.

# --- Complete(d)P: existing COMPLETE_D_P_SCHEDULE["weight_decay"] = B^1/2 D^-1/2 AGREES (references.py:292). ---

# --- munit (docs/papers/munit.md:54) ---
("MUNIT_DECAY", "all_layers", "per_step_decay"):
    paper  = Mono()                      # independent lambda constant in width, empirical [tex:181, 407-409]
    engine = Mono()                      # AGREE (update reading)

# --- Loshchilov & Hutter 1711.05101 (fetched; no docs/papers note yet) ---
("ADAMW_NORMALIZED_DECAY", "per_step_decay"):
    paper  = Mono.of(batch="1/2", tokens="-1/2")  # lambda = lambda_norm sqrt(b/(B T)), independent [tex:874-875]
    engine = Mono.of(batch=1, tokens=-1)          # DISAGREE: empirical heuristic "informed by few experiments"
                                                  # [tex:884]. The paper's exponent equals the engine's COUPLED
                                                  # wd exponent only because the conventions differ.

# --- Xie & Li 2404.04454 (fetched) ---
("ADAMW_LINF_BOX", "fixed_point"):
    paper  = "|x_j| <= 1/lambda, Delta_inf = -lambda x_inf"   # thm:main [intro.tex:27-33], [adamw.tex:8-10]
    engine = None                        # NOT_ENGINE_COEFFICIENT: the engine derives no box. Full-batch only;
                                         # the authors expect it not to bind under large gradient noise
                                         # [discussions.tex:3], the engine's batch/duration regime.

# --- D'Angelo et al. 2310.04415 (fetched) ---
("WHY_WEIGHT_DECAY", "optimum_contour"):
    paper  = "eta*lambda constant"       # empirical, SGD, fixed model and run [tex:540-543]
    engine = "lr*wd exponent 0 at fixed K"   # AGREE in kind; no axis is scaled in the paper
("WHY_WEIGHT_DECAY", "norm_gain", "weight_decay"):
    paper  = "decaying LayerNorm weights: neutral at 0.1, worse at 0.3"   # [tex:1890], one model
    engine = per brief table             # NOT COMPARABLE: an observation at one scale, no exponent

# --- van Laarhoven 1706.05350 (fetched) ---
("L2_VS_NORMALIZATION", "equilibrium_radius"):
    paper  = "(eta/lambda)^(1/4) SGD+L2; (eta/lambda)^(1/3) RMSProp/Adam+L2"   # [tex:1358, 1446-1448]
    engine = "SGD: eta^2 |g|^2/(2d), |g| ~ 1/r"   # AGREE for SGD (same balance, cf. Kosson SGDM); the engine
                                         # executes decoupled decay, so the Adam+L2 cube root has no engine cell
("L2_VS_NORMALIZATION", "effective_lr"):
    paper  = "sqrt(eta/lambda)"          # as printed [tex:1364]
    engine = "sqrt(d) ~ sqrt(eta*lambda)"   # PAPER ERROR (suspected): contradicts [tex:1365] and its own norms
```

## E. Not verified

- UNVERIFIED: the width / depth split of Power Lines' N exponent (`N ~ L n^2`, section A3) is our substitution; the
  paper fits TPP only and its models change width and depth together.
- UNVERIFIED: every "ours" line in sections 0, C and D, in particular the box column and the reading of balanced
  rotation as `wd ~ 1/lr` per group.
- The section B quotations were read from arXiv e-print TeX fetched today, not from repo-anchored notes. Line
  numbers refer to those files; arXiv versions were not pinned (`1706.05350` archive is dated 2017-06-19,
  `1711.05101` 2019-01-08, `2404.04454` 2024-04-09, `2310.04415` 2024-11-06).
- Engine values are taken from the brief's table; no derivation was run.
