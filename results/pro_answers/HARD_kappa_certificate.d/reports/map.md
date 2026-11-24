# MAP: what the engine computes for kappa on the arm (d) release pairs (piece `map`)

Checkout: `36fae2e` (master; branch `claude/adoring-fermi-al1swc`, clean). Every file:line below is at this commit.
Scripts and raw logs: `/home/user/Tensor-Engine/results/pro_answers/HARD_kappa_certificate.d/map/` (`instrument.py`,
`probe_init.py`, `param_init.py`, `perp_check.py`, `graph_dump.py`, `cfg.py`, `*.log`). Labels: **code** = read off the
code at the anchor; **run** = observed in an instrumented run of the shipped path (all runs: B = 1, P = 32, seed 0,
float64, one thread; virtual 2 unless said; the trace's vocabulary reduced to 512 to fit 4 GB: this changes only
`tok.weight`'s row count, the number of distinct ids in the probe and the class count K, not any hidden structure).

## 0. Flags: where the brief / givens / protocol and the code disagree (read first)

F1. **None of PRs #435, #437, #440 is in this checkout** (item 7). The givens' referee (P410, `verify_P410.md`) ran on
    PR #430's head `035cf3515` (branch `claude/certify-kappa-cross-arch-inkr8k`), which is NOT an ancestor of master:
    its `kappa.py` differs (`_run(..., eps, ..., weight_decay)`, decoupled weight decay on the line, `b` adds
    r0^T fddot under decay, `REACH` stencil halving, Fieller `ratio`, `lookup_dims`, traced base stds and constant
    inits). Everything below is master's `kappa.py`, not that branch's.

F2. **Master reports the 2V value, not the (1/3, -2, 8/3) extrapolation.** `_bounded` returns `at(m, 2)` (the 2V
    Richardson-in-step mean) as the value (kappa.py:736) and `_group` kappa = `at(m, 2)` (kappa.py:768-770). The
    three-width combination enters only as the size of the particle-bias term in the error bound: `_particle` computes
    bias = d1 - (d0 - 2 d1)/3 (kappa.py:674), i.e. at2 - bias = at0/3 - 2 at1 + 8 at2/3, and adds |bias| + |d0 - 2d1|/6
    (+ t-se's) to the error (kappa.py:676, 739). The brief's "extrapolates with weights (1/3, -2, 8/3)" describes the
    implied limit estimate, not the reported value. (PR #435 changes the reported quantity to a finite-2V estimate.)

F3. **The limit runs a different init than the trained proxy network** (run: `param_init_kda.log`; code:
    `architecture_part.graph_model` builds `GraphModel(traced.graph, derivation, rules, shape)` with no `base_std`,
    architecture_part.py:44-50; `first_steps` refuses a model with base stds, kappa.py:879-881; the limit draws every
    explicit parameter with its primitive's `init` at the rule's scale, program.py:557-561, and scales Gaussian matrices
    by `weight_std(op, ctx) * sqrt(base_in)`, program.py:505-507). Per parameter, limit vs trained (`Traced.init_` from
    `Traced.base_init`, frontend.py:883-952):
    - hidden matrices (wq, wk, wv, wo, w1, w3, w2, g_proj, b_proj, a_proj): limit entries N(0, 1/fan_in); trained
      std 0.0361 = 1/sqrt(3*256) at the proxy (torch's kaiming-uniform std, kept as "normal"): **variance ratio 3**
      (w2: 0.02176 = 1/sqrt(3*704)).
    - `decay_bias` (GDN: per head; KDA: per channel): limit **N(0, 1) i.i.d.** (Bias.init, bias.py:274-277, with
      `zero_init` False); trained **constant -4.0** (PROTOCOL "Model", llama.py:22, 79). Run: block-0 GDN decay at init
      has mean 0.142 (limit) instead of exp(-5 sigmoid(-4)) ~ 0.91 (trained).
    - `out.weight`: limit std 1/16 = 1/sqrt(256) at the proxy shape (r^-1 coefficient std 0.0625); trained 0.0361.
    - KDA `f_up`: limit 1/sqrt(64) = 0.125; trained 0.0720. `f_down`: limit r^-1 coefficient std 0.0625; trained 0.0360.
    - same in both: `tok.weight` N(0, 1); norm gains const 1; conv taps std ~0.5 (= 1/sqrt(4)).
    The unmerged certify branch has commits "kappa: run the trained model (base stds, base eps)" (`fc013ceb1`) and "a
    traced constant start runs at its base value (model and limit)" (`3946253d5`); master has neither. So master's
    kappa is the kappa of the engine-default-init model (Gaussian 1/fan_in, random decay bias), not of the run.

F4. **Optimizer settings differ from the trained run.** The limit uses Adam eps base `DEFAULT_EPS` = 1e-12
    (torch_optim.py:39; kappa.py:484) times each rule's eps monomial, betas from the config (0.9, 0.95), **no weight
    decay**; the proxy config has eps 1e-8 and weight_decay 0.1 (`cfg.py` run). At step one eps is "held" for all three
    groups (item 3c), so psi = G/(|G| + 1e-12 c): numerically sign(G).

F5. **The frozen export is stale and at B = 256, not B = 1.** `architecture_part._parts` calls `architecture_part(...,
    batch=b.batch_seqs, seq_len=b.seq)` (architecture_part.py:63-64): batch_seqs = 256 (`arm_d_inputs.json` "batch":
    256, "seq": 32). Its refusal strings ("its readout has K / N = 6.14 classes per particle ...") no longer exist in
    `tensor_engine/` (grep: no hit): master removed the K/N refusal (readout taken to its limit, kappa.py:8-21). The B = 1
    probe is #435's `KAPPA_BATCH = 1`, not on master. PROTOCOL.md:221-224 ("the delta mixers' L2 `normalize` has no
    first-step rule") is also stale w.r.t. master's limit, which executes `normalize` (norm.py:910).

F6. **KDA's f_down/f_up path vanishes at r^0 in the limit** (run `init_kda_v2.log`): f_down's init exponent is r^-1
    (an output-like rule, PROTOCOL.md:61-62), so f_down z is an order r^-1/2 fluctuation and f_up f_down z + bias has r^0
    part = bias alone. **At r^0 the KDA decay is bounded_decay(b_c), b_c the per-channel bias, input-independent.** The
    "random rank-d Gram of f_down after its own step" in `KAPPA_PARTICLE_BIAS` (assumptions.py:699-701) concerns
    f_down's own group, not the three matched groups.

F7. **Effective particle counts are much larger than "w" for most populations and smaller for one.** "Virtual width w"
    is particles per unit of a dim's base size (item 2): at w = 32/64/128 the stream has 8192/16384/32768 particles, the
    MLP 22528/45056/90112, the q heads 128/256/512, but the **attention kv-groups only 32/64/128** (dense: all 4 layers;
    hybrids: block 3).

F8. `cl-ref-p410`'s per-width B bounds ("GDN/KDA: B*P <= 127", "dense: B <= 31") were measured for `tok.weight`
    (the referee's default group). For `out.weight` and `norm.weight` no hidden matrix is reused (item 4), so neither
    the gate count nor the K/V count binds them at any B with 2BP < 256 w (forward side), and the backward's
    saturation is never read by their logits (run: GDN out.weight at virtual 2 runs although its gates' W^T bases fill).

## 1. Model definitions at the proxy

Config (run `cfg.py`; `predictions.proxy_config`, predictions.py:47-50; `plan.config`): arch llama, width d = 256
(plan.py:38-39 PROXY), depth 4 (plan.py:40), vocab K = 50304, seq traced at P = 32 (`TRACE_SEQ`, predictions.py:44),
head_dim 64, qk_norm True, betas (0.9, 0.95), eps 1e-8, weight_decay 0.1, trace axes width [256, 512]. Layer patterns
(plan.py:29-34): dense `attention x4`; GDN `gdn, gdn, gdn, attention`; KDA `kda, kda, kda, attention` (blocks 0-2
hybrid, block 3 attention). Torch module: experiments/models/llama.py. Traced graph: `graph_dump.py` log
`graph_gdn_v512.log` (op list with dims, eps, factors).

Skeleton (llama.py:151-194): x0 = tok[ids] (untied `nn.Embedding`, no positional embedding); per block
x <- x + mixer(RMSNorm_attn(x)); x <- x + SwiGLU(RMSNorm_mlp(x)); logits = out(RMSNorm_final(x)). No biases. Every
`nn.RMSNorm(width)` has eps None -> traced eps = float32 eps 1.1920928955078125e-07 over the 256 stream channels,
with a learnable gain (init const 1).

- **SwiGLU** (llama.py:139-148): hidden 11*256/4 = 704; w2(silu(w1 z) * w3 z).
- **Attention** (llama.py:31-58): heads H = 256/64 = 4, kv_heads = max(1, H/4) = 1 (GQA repeat 4), head dim 64; q =
  wq z (4x64), k = wk z, v = wv z (1x64 each); QK-norm = parameter-free per-head `F.rms_norm` over the 64 channels,
  traced eps 1.19e-7 (graph: `rms_norm_3/4`); RoPE after QK-norm (`rotary`, base 10000 = rope.py:18, pairs over the 64
  channels, frequencies 10000^(-2i/64)); scores = (q.k) * 0.125 (contract `base_factor` 0.125 = 1/sqrt(64), factor 1);
  causal softmax over key positions; o = softmax V (kv head shared by its 4 q heads via `expand`); wo (256 -> 256).
- **GDN mixer** (llama.py:61-97, mixer "gdn"): wq, wk, wv: 256 -> 4x64; per channel causal short conv, 4 taps
  (KERNEL = 4, llama.py:21; weights (heads, 64, 4) ~ randn/2), zero left padding; SiLU; q, k `F.normalize` over the 64
  channels = x / max(||x||_2, 1e-12) (clamp; traced eps 1e-12); v = silu(conv(wv z)) (no normalisation); beta =
  sigmoid(b_proj z) (256 -> 4, one per head and position); decay = bounded_decay(a_proj z + decay_bias) (a_proj
  256 -> 4; decay_bias shape (4,)), one per head and position; bounded_decay(x) = min(exp(-5 sigmoid(x)), 1 - 2^-24
  (float32-representable cap)) (activations.py:86-159; kink at sigmoid(x) ~ 1.19e-8, x ~ -18.2); delta rule
  (torch_ops.py:33-58): per head, state S (64 x 64) = 0; for t: S <- alpha_t S; S <- S - beta_t k_t (k_t^T S);
  S <- S + beta_t k_t v_t^T; o_t = q_t^T S; output RMSNorm per head over 64 channels, no gain, eps 1e-6
  (`OUTPUT_NORM_EPS`, llama.py:26, 94-95); gate = sigmoid(g_proj z) (256 -> 256 = 4x64, full rank); wo(gate * o).
- **KDA mixer** (same, mixer "kda"): no a_proj; decay = bounded_decay(f_up(f_down z) + decay_bias), f_down 256 -> 64,
  f_up 64 -> 256 (4x64), decay_bias shape (256,): one decay per key channel (llama.py:75-76, 79, 90-91).
- Executors: the limit traces the reference `delta_rule` (not `chunked_delta_rule`).

Rules (MultiplierFree gauge, run `graph_dump.py`; multipliers all 1; exponents in n = width ratio, B = batch, D =
tokens): hidden matrices init n^-1/2, lr B^1/2 D^-1/2 n^-1, eps B^-1/2 n^-1; `out.weight` init n^-1, lr
B^1/2 D^-1/2 n^-1, eps B^-1/2; `tok.weight`, norm gains, convs, decay_bias: init n^0, lr B^1/2 D^-1/2, eps
B^-1/2 n^-1; KDA `f_down` init n^-1 (run: limit init exponent -1), `f_up` n^0. Absolute stds in the limit: F3.

## 2. The virtual-width model

`Layout(graph, base, virtual)` (tape.py:115-142): a dim is growing iff its width exponent is 1 (tape.py:144-145; only 0
or 1 allowed, :137-139); `vsize(d) = round(base[d] * virtual)` for a growing dim, `base[d]` for a fixed one
(tape.py:327-328). A sum over growing dims becomes base/vsize times the particle sum (LLN, `sum_factor`
tape.py:334-341) or sqrt(base/vsize) times it where an odd source makes its LLN limit 0 (CLT, `sum_of` tape.py:343-371).
`LimitModel` defaults `VIRTUAL, SAMPLE = 64, 1024` (program.py:385); `kappa._group` runs virtual V/2, V, 2V =
32, 64, 128 (kappa.py:750). So **"virtual width w" = particles per unit of base size, and n = m w per population with
m = the dim's base size at the proxy** (run: layout table in `dense_out_v2.log`, `gdn_out_v2.log`):

| population (graph dim) | base m | particles at w = 32 / 64 / 128 | where |
|---|---|---|---|
| stream channels (n256) | 256 | 8192 / 16384 / 32768 | residual stream, all RMSNorm statistics, readout fan-in, every matrix's input side except w2 |
| MLP hidden (n704) | 704 | 22528 / 45056 / 90112 | w1, w3 out; w2 in |
| q heads (n4) | 4 | 128 / 256 / 512 | attention q heads; GDN/KDA heads; GDN b_proj, a_proj outputs; GDN decay_bias |
| q/k/v/gate inner (n256 = n4 x f64) | 256 | 8192 / ... | wq out; GDN/KDA wk, wv, g_proj, f_up out; wo in; KDA decay_bias entries |
| kv heads (n1) | 1 | **32 / 64 / 128** | attention kv heads (one per 4 q heads) |
| kv inner (n64 = n1 x f64) | 64 | 2048 / 4096 / 8192 | attention wk, wv out |
| head dim (f64) | fixed 64 | 64 | QK-norm, L2 normalize, delta state, output RMSNorm, KDA bottleneck (f_down out) |
| conv taps (f4) | fixed 4 | 4 | short conv |
| reduced classes (`~classes`) | fixed D + 1 | D + 1 | readout rows (D distinct step targets + rest row, `_classes`) |
| vocabulary rows (f50304) | fixed K | K | `tok.weight` rows (explicit array K x 256 w) |

(A fixed dim of size 64 is the head dimension: the 64 channels of a head are 64 entries of a growing output space
n256 = n4 x f64; they are never series-expanded, item 5.) Empirical averages and their populations:
- RMSNorm (attn_norm, mlp_norm, final norm): per token column, the mean of x^2 over the 256 w stream particles
  (`_statistic`, norm.py:738-748: `mean` over the normalised dims for rms).
- Each Gaussian product W x: covariance = the input's empirical Gram over its input particles, (1/n_in) X^T X
  (gaussian.py:292, 296; columns first normalised to unit RMS and rescaled after, :275-279). n_in = 256 w for every
  matrix except w2 (704 w). wo's input Gram is an average over q-head particles (GDN/KDA: 4w heads x 64 channels) or
  kv-groups (attention: w groups, each = 1 kv head + its 4 q heads x 64 channels).
- The readout's logits change: average over the 256 w stream particles (halves: 128 w each, alternate indices,
  `_masks` kappa.py:363-371).
- QK-norm, L2 normalize, delta output RMSNorm: over the 64 fixed channels of one head: per particle, no population
  average. Softmax: over key positions (fixed). Delta rule: per head, exact.
- Adam's coordinate sample (`sample = SAMPLE * virtual` = 16 w, kappa.py:70, 485) applies only to grown matrices'
  entrywise updates; the three matched groups are explicit arrays, updated exactly entrywise (no sampling).

## 3. The estimands

3a. **Run layout** (`_stepped`, kappa.py:465-510). Two probe batches per replica (`probe`, kappa.py:139-157): tokens
i.i.d. uniform over K (DataLaw.zipf sets only targets, assumptions.py:1965-1968), targets Zipf p_i ~ 1/i over K
(`architecture_part.data_law`, :39-41), B x P = 1 x 32 each. They run as ONE joint batch (2B, P) = (2, 32): 64 token
columns, step rows first (kappa.py:472-473). All groups except h are frozen (`lr=None`, kappa.py:747). The readout is
`_reclassed` to D + 1 reduced classes (kappa.py:215-231, 481-494): D = distinct step targets (at K = 50304, 32 Zipf
draws: D mean 28.2, range 21-32, run `perp_check.py`), rows i.i.d. Gaussian, the rest row scaled sqrt(K - D)
(`_classes`, kappa.py:343-349). Init forward (step 0) -> refusal if the init logits' r^0 coefficient is nonzero
(kappa.py:500-502; run: the init logits are order r^-1/2 only) -> backward with fixed seeds: step row t, class c:
(1/K - [c = y_t]) / (BP), rest row 1/(K BP), held-out rows 0 (kappa.py:503-506, 346) -> `limit.step(1)` at base lr 1
(kappa.py:509). Then `_Line` (kappa.py:384-462): every later forward sets theta = theta0 + c u (explicit:
`with_init(param_init, moves * c)`, kappa.py:399-400; grown: updates scaled by c, :401-402), forward on the same joint
batch, read the held-out rows' reduced logits' r^0 coefficient per particle half (`_halves`, :445-462).

3b. **a, b per replica** (`_replica`, kappa.py:547-566; `_Classes`, :286-322). fdot = (L(+c) - L(-c)) / 2c per half
(halves (2, held rows, D+1)). With C the D step classes, pi_C = pi on C, x = fdot on C minus alpha (alpha = (fdot_rest -
beta)/(K - D) + beta, beta the rest row's own update part, nonzero only when out.weight is stepped; `_shifted`
:314-322, `update_part` :411-425):
- a = mean over held rows a of sum_{c in C} (pi_c - 1/K) x_{a,c}, x from the halves' mean (`gain`, :299-303, 560).
- b = mean over held rows of (x^(1) . x^(2) - (sum x^(1))(sum x^(2)) / K) / K, x^(1), x^(2) the two halves (`curvature`,
  :305-312) — fdot^T H0 fdot with H0 = I/K - 11^T/K^2, square read as a product of independent halves.
- plus b_perp (`_perp` :258-271, `_run` :577-578) = (K - 1 - D)/(2K) v n * d^2/dc^2 (||z||^2/n), z the readout input,
  v n = 1/256 * 256 = 1 at the proxy; second difference of `squared()` (:432-443) at h and h/2. `_radial`
  (:234-255; run `perp_check.py`): **out.weight: 0** (z does not depend on it); **norm.weight: read** (z = g * xhat is
  affine in c: b_perp = (K-1-D)/(2K) * 2 mean_i (dg_i)^2 xhat_i^2 ~ 0.4997 * radial); **tok.weight: 0** (z leaves an
  RMSNorm of uniform gain whose eps 1.19e-7 = machine eps counts as eps-free).
- Rows per replica: [a_h, b_h, a_{h/2}, b_{h/2}] per width, 12 columns over V/2, V, 2V (kappa.py:759, 762).
- Readout-limit reduction (P115 §1, `KAPPA_LIMIT_READOUT` assumptions.py:703-716): r0 = 1/K - e_y, H0 = I/K - 11^T/K^2
  at vanishing init logits; held-out targets integrated (a uses pi, b uses H0); r0^T fddot dropped ("given, not
  derived"); step targets sampled (Adam is not linear: `integrated` False, kappa.py:478-481).

3c. **Adam's first step in the limit** (explicit groups: `AdamEntrywise.explicit_step`, limits.py:204-237;
`AdamRunning.push`, updates.py:367-394). t = 1: m_hat = G, v_hat = G^2 at the gradient's leading order e; eps regime
by comparing eps's width exponent with e (updates.py:381 dominating if eps.exp > e; :392 held if equal; vanishing if
lower). Run (`ADAMLOG` in each log): **out.weight: e = 0, eps (1e-12, 0) -> held; norm.weight: e = -1, eps (1e-12, -1)
-> held; tok.weight: e = -1, eps (1e-12, -1) -> held.** So psi = G / (|G| + 1e-12) entrywise (0 where G = 0,
updates.py:394), the update u = -lr * psi with lr = 1 * r^-1 (out) or r^0 (norm, tok), one order (shift 0). Same in GDN
and KDA (runs).

3d. **Step stencil.** `MOVE` = 1e-2 (kappa.py:72). Pilot (`_pilot`, :513-521; only replica 0 at width V/2, then shared
by every replica and width, :755-756): s = MOVE/rms(held-out logits at c = 1), h = s * MOVE / rms(held-out logits at c = s) (the halves' mean; init logits vanish). Forwards per
replica: pilot replica c = 1, s, 0, +h, -h, +h/2, -h/2 (7); others 0, +h, -h, +h/2, -h/2 (5). c = 0 must reproduce the
vanishing init logits (:552-554). Richardson per mean: (4 m_{h/2} - m_h)/3 (`_bounded` :734-735); kappa per width
(4 b_{h/2} - b_h)/(4 a_{h/2} - a_h) (:768-769); step term (kappa_{h/2} - kappa_h)/3 bounded via `_step_bound`
(:650-660) with rho = largest `smooth_reach` (R3: refused at rho >= 1 per forward, :524-533; at rho^2 >= 3/7 in the bound).
Run: out.weight a_h = a_{h/2} and b_h = b_{h/2} exactly (dense, GDN, KDA); norm.weight a exact, b to 1e-11 relative
(affine logits); reach 0 for both. tok.weight: differs at 1e-4 relative, reach 0.034 (dense v2).

3e. **Control variates** (`_controls` :636-647): per replica, of exact mean 0: (step targets' histogram - pi) .
(pi - 1/K); (step token histogram - unif) . (held token histogram - unif); step token dispersion minus its multinomial
mean; recorded at width V only (:757-758), applied to all 12 columns by leave-one-out regression (`_adjusted`
:614-628; R = 12 = 4 x 3 controls exactly the threshold). Error bound: `_bounded` (:730-739), kappa (P115 (92)) :775.
`FIXED_EPS_PARTICLES` is stated in every run here (QK-norm rows are particles), so `_doubling` (:689-707) screens.

3f. **Per group: particle structure and what the step needs** (code + run):
- **out.weight** (explicit, (D+1) x 256w). G_{c,i} = sum_{t in step} s_{t,c} z_{t,i} (z = final-norm output, s the
  seeds); u_{c,i} = -psi(G_{c,i}) r^-1. Logit change at r^0: fdot_{a,c} = (1/N) sum_i z_{a,i} u_{c,i} (N = 256w
  particles; the init part W0 z is an r^-1/2 CLT term, dropped at r^0). **a and each half's fdot are particle averages
  of a single-particle function of zeta_i = (z_{t,i})_{t = 1..64}; the only population coupling is through z = RMSNorm(x):
  z_{t,i} = x_{t,i} / sqrt(mean_j x_{t,j}^2 + 1.19e-7) (64 empirical second moments).** No backward through the trunk
  is needed (the gradient reads z only), **no hidden matrix is re-applied to a new input**: the line's forwards replay
  init exactly (item 4). Logits affine in c: central differences exact.
- **norm.weight** (explicit gain g, 256w). G_i = sum_{t in step} xhat_{t,i} (W0^T s_t)_i, W0 the readout init rows
  (explicit i.i.d. Gaussian, per particle i a (D+1)-vector, rest row x sqrt(K-D)); u_i = -psi(G_i) (r^0). fdot_{a,c} =
  (1/N) sum_i W0_{c,i} xhat_{a,i} u_i at r^0 (the W0 . xhat LLN mean vanishes by parity, u correlates with W0 through
  G). **Particle average of a single-particle function of (xhat_{.,i}, W0_{.,i}); population coupling through the same 64
  RMSNorm statistics.** The step needs only W0^T applied to the seeds (explicit readout rows, no Gaussian matrix): no
  trunk backward is read, no hidden reuse. Logits affine in c; b_perp adds 0.4997 x 2 mean_i u_i^2 xhat_i^2 (held rows).
- **tok.weight** (explicit K x 256w, rows looked up by id). G_{v,i} = sum_{t: id_t = v, t in step} (dL/dx0)_{t,i}: the
  full backward through all 4 blocks (every Gaussian matrix's W^T applied once per order, Z-dot regressions on the
  forward leaves, attention / delta-rule / norm VJPs); u_{v,i} = -psi(G_{v,i}), nonzero only on the step's ids. Every
  stencil forward at c != 0 re-applies **every** trunk matrix to new inputs (conditioned on all earlier columns of that
  matrix, Z-dot on its transpose leaves). Not a particle average of a single-particle function: the full Tensor
  Program (in-sample Stein regressions included).

## 4. Gaussian conditioning events

Mechanics (gaussian.py): each `GrownMatrix` (program.py:210-300) owns a `GaussianMatrix` with two families
(forward W x, transpose W^T y, :223). A product (`_apply_unit`, :281-315) draws noise (n_out x m) from the matrix's
stream (:289), whitens x against the family's basis (a = L^-1 G(basis, x), parity-odd moments zeroed :130-135), residual
Schur complement R = x^T x/n - a^T a (:292); Z-hat = leaves C(a) + noise sqrt_psd(var R) with eigenvalues <= var * 1e-9 *
max diag moment zeroed (`sqrt_psd` :60-62, `_residual_tolerance` :65-66, `PINV_RTOL` = 1e-9 :46), or the stored leaf if
x equals a vector applied before any transpose product (`repeat_controls`, :293-297, 310-311); var = rho
(transpose) or 1, `hat_covariance()` = `zdot_coefficient()` = 1 (claim_bridge.py:22-30, run). Z-dot (`_zdot`
:317-349) only if the other family is non-empty and x depends on it (`independent` flag :252-256, 301): least squares
of x on the regression basis = this family's controls (vectors applied before the first opposite product) then the
other family's leaves (`_regression` :351-380), in-sample over the side's particles. Basis growth keeps directions with
residual eigenvalue > 1e-9 x max diag (`extend` :149-169), at most n. SATURATED (program.py:80-81) is read when, before
the product, the conditioning basis of that side spans all its particles (side_fill >= 1, program.py:257), or after it
when the Z-dot regression basis does (:276); it is recorded as a refusal of the value/gradient being computed
(`_read`, program.py:1049-1052) and `_logits` refuses any logits reading it (kappa.py:169-173). A matrix's product is
one `act` per series order of its input (program.py:264-271), each a separate `_apply_unit` with m = 2BP = 64 columns.

Per model (run: summaries at the end of each `*_v2.log`; matrices per block in graph order):
- dense: per block wq (256w -> 256w), wk, wv (256w -> 64w), wo (256w -> 256w), w1, w3 (256w -> 704w),
  w2 (704w -> 256w): 28 matrices.
- GDN blocks 0-2: wq, wk, wv (256w -> 256w), b_proj, a_proj (256w -> 4w), g_proj (256w -> 256w), wo, w1, w3, w2
  (30) + block 3 as dense (7) = 37.
- KDA blocks 0-2: wq, wk, wv, b_proj, g_proj, wo, w1, w3, w2 (27; f_down, f_up are explicit arrays) + block 3 (7) = 34.

Events, in order, for **out.weight and norm.weight stepped alone** (identical for both; run at virtual 2 on all three
models; GDN/KDA norm.weight: GDN run, KDA see the addendum):
1. Init forward: each matrix once (dense, GDN) with 64 columns on an empty basis: Z-hat rows i.i.d. N(0, Ghat), Ghat the
   64 x 64 input Gram (rank 64, or less with repeated ids at block 0: 60 at vocab 512; uniform ids over 50304 collide
   with probability ~4%). **KDA: from block 0's wo onward each matrix is applied 3 times (series orders r^0, r^-1/2,
   r^-1 of its input, 64 columns each, each conditioned on the earlier ones; basis 188-190)**; the r^-1/2, r^-1 blocks
   come from f_down's fluctuation and do not enter the r^0 logits.
2. Backward (master pulls the whole tape, tape.py:584-597, program.py:1149): each matrix's W^T once per order with 64
   columns (32 nonzero: held rows seeded 0; basis 31-32), Z-dot regression on the forward leaves computed (dense, GDN:
   zero; KDA block 0: nonzero). **Its results feed only frozen groups' gradients and are never read by out/norm's
   logits** (`step` discards frozen matrices' factors, program.py:1223-1228). PR #440 would skip these pulls.
3. Stencil forwards (7 for the pilot replica, 5 otherwise): every product is a verbatim replay (`repeated` True every
   time: basis unchanged, no fresh draw used, Z-dot not called because x carries no transpose-family dependency).
**Answer: for out.weight and norm.weight the hidden computation is forward-only; each hidden Gaussian matrix is applied
once (KDA: once per series order) to the joint 64 token columns, never transposed into anything they read, never
replayed on a new input.** Fill: forward bases <= 64 (KDA <= 192) of n_in >= 256 w: never saturated for w >= 1.

For **tok.weight** (dense run `dense_tok_v2_full.log`): (1) as above; (2) backward: every W^T once (32 live columns,
regression basis = 60-64 forward controls + leaves); (3) each stencil forward with c != 0 re-applies every matrix to new
inputs: block-0 wq's basis 60 -> 90 at c = 1 and stays (later c in the span: inputs are per-column rescalings of
e0 + c u), block-3 w2's basis 64 -> 125 -> 186 -> 220 -> 276 (a fresh draw of the residual for each new c), Z-dot
nonzero on every c != 0. Counts that bind (dimension, P410 referee): gates' transpose side 4w must exceed the forward
leaves' rank 2BP = 64 (Z-dot regression fill), i.e. w > 16; at w = 2 the GDN run refuses with SATURATED on every
gate (below).

**Refusals at B = 1 on master (exact strings, run at virtual 2):**
- dense: out.weight, norm.weight, tok.weight: none (rows printed in the logs).
- GDN out.weight: none (row [9.838, 23.950, 9.838, 23.950], h = 7.50e-4). GDN norm.weight: none ([0.05830, 0.94822,
  0.05830, 0.94822], h = 2.79e-3). KDA out.weight: none ([9.475, 25.329, 9.475, 25.329], 987 s at virtual 2).
- GDN tok.weight: `LimitRefusal: the logits out.weight read what the limit refuses: blocks.{0,1,2}.mixer.{a_proj,b_proj}
  .weight__0: a Gaussian basis spans all of a side's particles: its Z-dot regressions fit any input in-sample, so their
  coefficients are Monte Carlo noise (`GaussianMatrix.fill`); the limit needs more particles; normalize@0: selection
  noise not tracked through blocks.0.mixer.wq.weight@0; normalize_1@0: ... wk ...; normalize_2@0 ... normalize_5@0`
  (the 6 q/k L2 normalisers). The SATURATED part is the virtual-2 gate count (8 particles); the `normalize` part is
  structural (norm.py:926 `refuse_untracked` -> select.py:31-35: the clamp's input noise is `Unknown` once a stencil
  forward's product carries a sampled Z-dot), independent of w: #437's report confirms it at V/2, B = 1.
- KDA tok.weight / norm.weight, GDN tok.weight at w = 17: see the addendum at the end.

## 5. Nonlinearities on the forward path and the series machinery

| op | map | smoothness / singular set | statistic population |
|---|---|---|---|
| SiLU (q/k/v after conv; w1 branch) | x sigmoid(x) | real-analytic, poles of sigmoid at x = i pi (2k+1): analytic in the strip abs(Im x) < pi | entrywise |
| sigmoid (beta, gate) | 1/(1+e^-x) | same strip | entrywise |
| bounded_decay | min(exp(-5 sigmoid(x)), 1 - 2^-24) | kink at x ~ -18.2 (cap), else analytic in the strip; in the limit its input is r^0 ~ N(0, ~1-2) (F3), far from the kink | entrywise |
| stream RMSNorm (attn_norm, mlp_norm per block; final norm) | x / sqrt(mean_j x_j^2 + 1.19e-7) times gain | analytic where mean + eps != 0 | mean over 256 w stream particles per token |
| QK-norm (attention) | per head over 64 channels, eps 1.19e-7, no gain | analytic off the complex zero set of sum x^2 + eps | none (fixed 64) |
| L2 normalize (GDN/KDA q, k) | x / max(abs(x)_2, 1e-12) | clamp kink at abs(x) = 1e-12 (`_clamped_l2` norm.py:910+, branch decided per row; equality refused as a tie); x/abs(x) singular at 0 | none (fixed 64) |
| delta output RMSNorm | per head over 64, eps 1e-6, no gain | analytic where sum o^2/64 + 1e-6 != 0; R3 measures reach to its complex zero (`_reach`, `record_reach` program.py:923-932) | none |
| softmax (causal) | over key positions, scores (q.k)/8 after QK-norm and RoPE | entire in the scores; scores bounded by 8 (unit-RMS rows) | none (fixed positions) |
| delta rule | polynomial in (q, k, v, beta, alpha) | entire; unrolled exactly (delta_rule.py:733-791), key moments over dk = 64 fixed: exact sums | none (per head) |
| short conv | linear, 4 taps, zero left padding | linear | none |
| RoPE | linear (fixed rotation) | linear | none |
| Adam step psi | G/(abs(G) + 1e-12) | kink (sign) at G = 0 | entrywise on the explicit groups |

Smooth maps are executed per particle on the coefficient arrays (`LimitModel.smooth` program.py:839-846 ->
`Tape.smooth` -> `series.smooth` series.py:821+): the r^0 coefficient is fn(r^0 inputs) exactly; lower orders
(window 1, series.py:43) are Taylor corrections around it. Normalisers use `norm.limit` (norm.py:670-722): the
statistic is computed on the particles (`_statistic`), eps held as executed (`FIXED_EPS_PARTICLES`,
assumptions.py:1769-1777, stated in every run here). **A fixed head block is sampled per head, not series-expanded:**
q, k, v, gate of head h are 64 output rows (i.i.d. given the input Gram) of a Gaussian matrix whose output space is
n4 x f64; the head's QK-norm / normalize / delta rule / output norm / softmax run exactly on those 64 x positions arrays
(and on its own explicit conv taps and bias). Particles: GDN/KDA heads (4w); attention kv-groups (w; 4 q heads share a
kv head through `expand`); the r^0 decay of KDA is per channel bounded_decay(b_c), b_c ~ N(0, 1) explicit (F3, F6).
Series orders below r^0 appear only in KDA (f_down) and in the readout (init logits r^-1/2): they are carried
(3 Gaussian applications per matrix in KDA) but do not reach the r^0 logits.

## 6. A deterministic kernel recursion ("exact a_h")

Not on master (no `tensor_engine/tp/kernel.py` or `law.py`). It exists on unmerged branches (`git ls-remote`):
`cl-kappa-exact-a` (= `claude/tensor-programs-kappa-exact-7mrkgk`, 9efed8f), `cl-kappa-exact-a-2` (8f59836),
`cl-kappa-exact-a2` (de64905, 2026-11-18, "Port #250 (exact a_h, b_h at init: tp.law / tp.kernel, KappaKernel
claims) onto train 1123b"), and merged into `cl-kappa-width-limit-2` (92d13a0, "SGD groups read exact row kernels").
All predate master's limit-readout kappa (they carry tens of thousands of lines of divergence). What it covers (code on
`cl-kappa-exact-a2`): `tp.law.Recursion` propagates per-row laws (products of functions of jointly Gaussian leaves,
leading order only) by per-primitive `kernel` / `kernel_backward` rules with quadrature error bounds; rules exist for
act, add, attend, bias, contract, delta_rule (a "placeholder" where its C is the Grams' fluctuation), expand, linear,
mul, norm, reshape, rope, scale, softmax; **no `shortconv` rule** (base default raises "no kernel map"), so GDN/KDA
refuse. a_h: closed form under SGD (`row_kernels`; on master `kappa.kernel_step` kappa.py:274-283 consumes such a
kernel but nothing on master produces it); under Adam (`AdamEntrywise.kernel_gain`) only for gradient factors that
are one Gaussian plus constants, two Gaussians (`_sign`, sign_gain with an eps error term) or all constants; a
non-Gaussian factor (e.g. an RMSNorm output after SiLU layers, which out.weight and norm.weight read) is refused. b_h:
"derived under stated assumptions, with no width rate" (`EXACT_B_NO_RATE`). docs/todo.md:28-38, 100-102 (O0) list
it as open.

## 7. PRs

| PR | title | state | head branch | in this checkout |
|---|---|---|---|---|
| #435 | Arm (d): kappa as a finite-2V estimate (value + MC SE), not certified, at a 1-sequence probe batch | open | `claude/arm-d-kappa-estimate-1iq8gu` | no (commit 700f1ee09 is on `origin/cl-train-v44` only) |
| #437 | kappa cost: short_conv by shifted products, stencil passes free their values | open | `claude/optimize-shortconv-limit-kappa-sbwy73` | no (d5db5a69a on `cl-train-v44`) |
| #440 | TP limit: L2 clamp branch on untracked particle noise stated, not refused; backward skips frozen-only entries | open, stacked on #437 | `claude/gdn-arm-d-selection-noise-wka7l4` | no |

(GitHub REST, 2026-11-24.) #440's body: with it, GDN `blocks.0.mixer.wq` at V/2, B = 1 next refuses by R3 on the
delta output norms ("no admissible step: at c = 2.95e-05 its change leaves the smooth region of rms_norm@0 (reach
1.18), rms_norm_1@0 (6.23), rms_norm_2@0 (6.22)"); new premise `CLAMP_BRANCH_PARTICLES`. #437: on master GDN at V/2,
B = 1 init forward 295 s, backward+step ~524 s, one stepped forward 579 s (~56 min per replica); with #437 ~5.5 min;
V = 64 does not fit 15 GB.
