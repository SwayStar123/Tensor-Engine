# W1: Adam eps for a Llama-style pre-norm transformer, by hand, then through the engine (master c2b094b52a; nothing run)

Labels: QUOTED (path:line), PROVED (argument given), CONJECTURE. Paths are under `tensor_engine/` unless they start with
`tests/`, `docs/`, `experiments/`. Engine findings are unexecuted (by reading). Paper rules are quoted from `docs/papers/`.

Proxies. The release Llama (`experiments/models/llama.py:128-145`: untied, RMSNorm with gain, SwiGLU, GQA with kv heads =
heads/4, head_dim 64, RoPE, qk-norm via `F.rms_norm` WITHOUT a gain, so it has no q_norm/k_norm parameters) is not
recorded as a derivation (RESULT of transient_irrelevance: "UNKNOWN by count"). Proxy: `tests/golden/derivation/
transformer_heads_qk_glu.txt` (heads and d_model grow with width, head_dim fixed, qk-norm WITH a shared gain, GLU, untied),
adam section lines 433-863; depth: `deep_modern_tied_pos.txt` adam lines 263-580. Where the proxy differs from the
release model (q_norm/k_norm rows only) I say so.

## 1. Result in one table (QUOTED: transformer_heads_qk_glu.txt:632-659, mup gauge, no TrainingScale)

| group | grad (trained) | eps (engine) | CdP width part (references.py:34-36, 217-224) |
|---|---|---|---|
| embed | n^-1 | n^-1 | n^-1 |
| W_q W_k W_v W_o, W_up W_gate W_down | n^-1 | n^-1 | n^-1 |
| ln_attn, ln_mlp (RMSNorm gains) | n^-1 | n^-1 | n^-1 |
| q_norm, k_norm (shared gain; proxy only) | 1 | n^(-1/2) | 1 (recorded disagreement, references.py:265-270) |
| ln_f | n^-1 | n^-1 | 1 (recorded disagreement, references.py:239-246) |
| unembed (init n^-1, lr n^-1) | 1 | 1 | 1 |

Depth (deep_modern_tied_pos.txt:263-300, 389-405): block parameters carry L^-1 (ln, W: L^-1 n^-1; q_norm L^-1 n^-1/2),
embed and ln_f do not. Batch/duration (same file's rows 662-690 of the Llama proxy): every group carries the same factor,
eps = (width/depth part) x B^(-1/2) D^0 on the noise-dominated base scale, x B^0 D^(-1/2) on the mean-dominated one
(transformer_heads_qk_glu.txt:662-689 and 720-747).

## 2. Width axis by hand (PROVED, under the engine's own model; the engine's rule names are in the golden `uncredited:` list)

Model: n = width, heads H ~ n, d_ff ~ n, head_dim, vocab V, positions fixed. mup abc: activations Theta(1), readout init n^-1,
Adam steps are sign-like (degree 0). eps is sized so it damps no step: eps_p = min over every reading of p's gradient order
(solve.py:3797-3819). So the work is the gradient orders g_p and which readings exist.

Step 1, output gradient. c_v = dL/dlogit_v = p_v - y_v = Theta(1) (V fixed; engine premise UNIT_LOSS_GRADIENT,
assumptions.py:946).
Step 2, readout. dL/dU_vi = c_v z_i = Theta(1): eps_unembed = n^0. Check: lr_U n^-1 is forced by n lr_U Theta(1) = Theta(1) (LLN
over the n inputs); the engine lr is n^-1 (golden :659). eps tracks the entry the lr moves, not the lr.
Step 3, stream gradient. dL/dz_i = sum_{v<=V} c_v U_vi = Theta(n^-1) (V terms, each n^-1, no CLT issue as V is fixed);
RMSNorm backward has an O(1) Jacobian on Theta(1) entries, so delta_i = dL/dh_i = Theta(n^-1).
Step 4, gains. dL/dg_i = sum_pos (dL/dz_i) zhat_i = Theta(n^-1): ln_f, and ln_attn / ln_mlp (their dL/dz_i = sum_a W_ai delta_a
sums n_out terms: init CLT n^{1/2} n^{-1/2} n^-1 = n^-1, trained LLN n n^-1 n^-1 = n^-1, the same order, so the init and
trained readings coincide). eps = n^-1. lr = n^0 (one coordinate, Theta(1) change).
Step 5, embedding. dL/dE_iv = sum_{pos: token v} delta_i = Theta(n^-1) (a fixed occurrence count): eps = n^-1, lr n^0.
Step 6, hidden matrices. dL/dW_ij = sum_pos delta_i x_j with x_j = Theta(1) (RMSNorm output, attention output, SwiGLU hidden)
and delta_i = Theta(n^-1) (for o, down it is the stream's; for q, k, v, gate, up it is the stream's through W_o^T / W_down^T and
an O(1) attention / activation Jacobian, same init-CLT = trained-LLN equality as step 4). eps = n^-1, lr n^-1.
qk-scaling: with head_dim fixed the score scale is O(1) (golden `factors={'scores0': 1}` :430); with a growing head_dim a
1/d_h score scale enters the Jacobian and the same argument shifts W_q, W_k by that factor (not this model).
Step 7, shared qk-norm gain (proxy only). dL/dg_c = sum_{h<=H} sum_pos (dL/dz_hc) zhat_hc, each term Theta(n^-1), H ~ n terms.
INIT scale (signs independent, CLT): n^{1/2} n^-1 = n^-1/2. TRAINING scale (aligned through trained W_q, LLN): n n^-1 = 1.
eps = min = n^-1/2 (attained at the INIT reading). This is the only group where min != trained gradient.
The engine states why: 'broadcast gradient mean at q_norm0' and 'eps below the trained gradient' (golden stated lists).
Step 8, gauge. A multiplier c moves a weight W = c W': dL/dW' = c dL/dW, so eps shifts with the multiplier; the unit-gauge
rows (golden :749-777) are the mup rows + multiplier (W: n^-1 + n^-1/2 = n^-3/2), `tests/references.py:297-303`.

Engine line per step: gradient orders are the primitive rules evaluated by `solve.state` (solve.py:8098); eps from them:
`eps_params` solve.py:3618; `labelled_eps_readings` 3734; `eps_readings` 3797 (min at 3819); `size_eps` 3843 writes
`ParamResult.eps_gradient`; `Elementwise.eps` calculus.py:1534-1539 (`ADAM_DAMPING`, exponent = the gradient's, claims/
calculus.py:667); `Chain.eps` 3558-3559 reads `r.eps_gradient`; `_stored` 3536-3539 adds the multiplier alpha.

## 3. Where the "time" of the onset recurrence enters the width exponent (the staircase)

Readings (QUOTED solve.py:3755-3790). Per parameter: (i) steady, both gradient scales (INIT, TRAINING); (ii) layers incl. the
earliest block layer; (iii) per row slice if eps is per entry (Adam `Elementwise()` has `RowBlocks.OWN`, calculus.py:1397-1404,
so every Adam parameter is per entry) at both scales and at each step of the split graph; (iv) each step k of the undamped
onset recurrence, both brackets (aligned: INIT coherence at k=1, TRAINING at k>=2, onset.py:1228; lower: INIT throughout),
plus layer readings per step. eps = `mono_min` of all (an Envelope where readings cross a ray).

K for this model. No zero-init parameter (llama.py has none; the proxy golden's sigma column is nonzero for all), so every
update, gradient and change onset is step 1: `last = 1`, `fixed_start = 1` (onset.py:1213-1214). The recurrence returns at
k = 2 (`after == grown`, onset.py:1264-1269): two rule evaluations per bracket, i.e. K+1 = 2 (CONJECTURE for the release
model; PROVED from the code for a model whose onsets are all 1 and degree 0, `_step_order` returns mu + 0 once eps <= g).
States: sigma_0 = init weights, INIT coherence; sigma_1 = every parameter at its steady growth, TRAINING (aligned) or INIT
(lower) coherence.

Result for Llama (PROVED by hand in step 2-7 for the orders; CONJECTURE that the step readings add nothing, since I did not
see the `EpsReading` labels): at sigma_0 under INIT coherence the orders are exactly the INIT-scale steady ones; at sigma_1
the forward activations are Theta(1) as at sigma_0, so the same orders (steps 4, 6 are equal at both scales; step 7's
n^-1/2 holds at INIT coherence at any state because it is a sum of independent-sign terms). Hence
eps_p = min(ord g_p^INIT, ord g_p^TRAIN) here, and the staircase's extra states are redundant (consistent with RESULT
Theorem A: "ε_p is the minimum of p's readings over at most 2(K+1) staircase states plus the steady and layer readings").
`_damps_nothing` (onset.py:917-935) is then true by construction: it compares eps with the same readings eps was the min
of, so `orders(damping=True)` returns the undamped run (onset.py:1080-1085) and `EPS_DAMPED_ONSET` (assumptions.py:906) is
not stated (absent from the golden's stated list). `EPS_BELOW_TRAINED_GRADIENT` (assumptions.py:916) IS stated, for
q_norm/k_norm via `kernel_regularity.eps_vanishes` (kernel_regularity.py:20-22, set at solve.py:4136-4137).

So the time axis of the onset (k) changes the width exponent of eps only through the min, and only where a transient reading
is below both steady ones. For Llama it never is. Where it can be: zero-init parameters (K >= 2: step-1 gradients of
dependents are exactly zero, no eps to size at k=1, the later readings are lower or equal), degree != 0 steps (peak), and
normaliser divisions (RESULT sections 1-3; not Llama).

## 4. Batch / duration axis by hand (PROVED for the exponent algebra; the regime assumptions are stated, not derived)

Setting: step noise per entry sigma/sqrt(B) (sde_gradient_noise, claims/schedules.py:37-58), one-sample sigma ~ D^s,
mean gradient A ~ D^alpha. Adam divides by sqrt(V-hat), V-hat the bias-corrected EMA of g^2. The damped quantity sqrt(V-hat)
has the scale b = RMS(g) = sqrt(A^2 + sigma^2/B). eps "co-scaled" means eps/b kept (so eps damps the same fraction of
entries whatever B, D). In exponents, a max-plus sum:

    b = max(A, sigma - B/2)        (engine: `TrainingScale._dominant`, sde.py:477-499, decided by the sign of
                                   log(A/sigma) at the corners of the stated axis ranges; Undetermined if they cross)
    eps_time = b

- Noise-dominated, sigma fixed (s = 0): eps = B^-1/2 D^0. Mean-dominated on the iso-horizon family (A = D^-1/2): eps = D^-1/2, B^0.
- Engine rows: transformer_heads_qk_glu.txt:665 (ranges all 1, ratio 0.5, noise side: B^(-1/2) n^-1) and :724 (B 16-64,
  D 4096-16384, ratio 100, mean side: D^(-1/2) n^-1).

Engine path (each line quoted): `TrainingScale.noise_dominated` (sde.py:436-443) builds A = D^-1/2, sigma = 1, ratio 0.5;
`moments` (501-527): noise_a = sigma - D/2, noise_b = sigma - B/2 via SDE_MOMENT_CANDIDATE (claims/schedules.py:61-74),
`_dominant` picks a, b. `schedule` (1091): exposure substitution (trivial for dense Llama: `Exposure()`, e = 1, sde.py:1135-1143);
`damping = data.damping` is Adam's sqrt(V) with grade (first 0, second 1); `eps_response` defaults CO_SCALED (1190);
`_shared_damping` (1029-1040) returns `SDE_TRANSFORM_RESPONSE(grade.first filter_a + grade.second filter_b) = filter_b = b`
(one grade, so no min and `shared` False); `eps_premise` (193-222) states "co-scaled eps". FIXED_DOMINANT instead gives
eps = Mono() (1284), the constant-eps gauge. Composition with the width part is literal addition: `_schedule_factor(eps,
extra.eps)` (parameterization.py:545, 76-82). So eps_p = w_p(n, L) + b(B, D) by construction (QUOTED).

The weak-force bookkeeping that eps does NOT read: v, gain, `_squared_weight_ratio`, the joint match. For Adam (degree 0,
bias-corrected, gain 0) the response is m = A - b (SDE_FIXED_MEAN_RESPONSE, claims/schedules.py:93-112, with filtered state
f = b + v/2 and readout f - b), so lr = h - m + Delta = h - A + b (SDE_HORIZON_RESPONSE, sde.py:1397). With A = D^-1/2,
b = B^-1/2, h = B - D: lr = (B - D)/2 = B^1/2 D^-1/2 (golden :665). PROVED: lr, betas (B/D) and decay depend on (A, sigma)
only through b - A, i.e. A/sigma_step (a gauge in sigma); eps = b does not. This is the whole eps-duration question.

## 5. The disagreement with Complete(d)P in exponent algebra

QUOTED, docs/papers/complete_d_p.md:72 and :108: Complete(d)P Table 1, AdamW eps, "batch/token factor x sqrt(m_D / m_B)" for
all four rows (`\times \sqrt{\frac{\mDD}{\mBB}}`, [tab:47]); lr x sqrt(m_B/m_D) (:62), (1-beta) x m_B/m_D (:89), steps D/B.
The text does not derive it (:132, :186 item 5: "differing assumption, not a paper error"); it is Malladi's batch rule with
kappa = m_B/m_D: docs/papers/adaptive_sde.md:61 "Adam ... eta sqrt(kappa) ... epsilon/sqrt(kappa)", and :64 "the SDEs need sigma_0,
c_1, c_2, epsilon_0 constant ... sigma_0 = sigma eta unchanged by eta -> eta sqrt(kappa); epsilon_0 = epsilon eta unchanged by
epsilon -> epsilon/sqrt(kappa)". Principle the paper itself states: "The scale of the AdamW epsilon should match the scale of the
gradient" (complete_d_p.md:32, [app:169]; for width only).

Two co-scalings, in exponents (eta = lr = B^1/2 D^-1/2, both rules share it, tests/references.py:312-319):

    paper:  eps * eta = const      (eps_0 = eps eta, an SDE coordinate)       eps_P = -eta   = B^-1/2 D^+1/2
    engine: eps / b   = const      (eps/sqrt(V-hat), the damping fraction)    eps_E = b      = max(A, sigma - B/2)
    ratio:  eps_P - eps_E = -(eta + b) = -log sigma_0,  sigma_0 := eta b = the SDE noise coefficient (Malladi's sigma_0)

- Equal iff sigma_0 is constant, i.e. iff eta b = const. On the engine's iso-horizon family (A = D^-1/2, sigma fixed),
  eta + b = (B - D)/2 - B/2 = -D/2: sigma_0 ~ D^-1/2, ratio D^+1/2. This is `COMPLETE_D_P_EPS_OVER_ENGINE` (references.py:391),
  a hand-written Mono that equals -(lr + eps) read off the shipped schedule (CONJECTURE: not asserted by the test, but
  PROVED algebra; see finding F4).
- Along B at fixed D: both B^-1/2 (T1). Along D at fixed B: engine D^0 (noise) or D^-1/2 (mean), paper D^+1/2.
- Regime. Noise-dominated: engine = sigma D^s B^-1/2; agrees with the paper iff s = 1/2. Mean-dominated: engine = A, no B
  power, so it disagrees with the paper along B too (paper B^-1/2). The boundary "which regime" is `_dominant`'s corner test.
- PROVED (from sde.py:1029-1040, 501-527, 1397): the engine emits the paper's eps exactly when told the other iso-horizon
  family, A fixed and sigma ~ D^1/2 (`TrainingScale(mean_gradient=Mono(), token_noise=Mono.of(tokens="1/2"),
  axis_ranges=..., mean_noise_ratio=0.5)`): noise_a = D^0 = A (weak force holds), noise_b = D^1/2 B^-1/2, 2(A - noise_b) =
  B - D = h, so lr and betas are unchanged (they see only b - A) and eps = D^1/2 B^-1/2. Same lr, same betas, eps differs
  by the sigma gauge. The paper's rule is the engine's rule on that family; the two families are one gauge apart
  (`docs/research/adam_eps_duration.md` T2(d), same statement; its measured part, findings_log.md:1825-1866, is validation
  only and not an input here).
- Which quantity is "damped" matters: eps is added to sqrt(V-hat), whose conditional mean is the path-average of
  sigma^2/B + A^2 (adam_eps_duration.md T3a), not the current state's. The engine's eps_premise states "Assumed, not derived:
  ... path averages carry no D power" (sde.py:216-221, H4).

## 6. Does the time axis change the width exponent? (the factorisation)

Engine: no, by construction (additive: eps = w_p + b, parameterization.py:545). The true object is
eps_p = min_r (w_p^(r) + b^(r)(B, D)) over readings r (a min-plus sum), with b^(r) = max(A^(r), sigma^(r) - B/2) per reading.
It factorises to (min_r w^(r)) + b iff b^(r) does not depend on r. The engine assumes that, with these stated premises:
"P_noise / B is fixed along the scaled axes (not derived along width and depth)" (sde.py:522-523, two-moment dominance),
ONSET_EPS_SCHEDULE (assumptions.py:941-944: "the first gradients it sits at may be dominated by their mean, whose batch
law differs: not derived", attached at parameterization.py:559-560 when eps < trained gradient). For Llama this is live only
for the proxy's q_norm/k_norm (eps at the INIT-scale, CLT reading n^-1/2: its per-example RMS and its batch mean need not
share A/sigma with the trained reading). No other Llama group needs it (init and trained readings coincide, steps 4-6).
This is the "k/n and T/n" wall in miniature: the onset's k and the SDE's D/B never meet in the engine (orders live in
width/depth/positions axes; (B, D) live only in `sde`).

## 7. The derivation as one algebra

    g_p^(c,k)  = rule evaluation at staircase state sigma_k, coherence c            (solve.state; K+1 states, K from `onset`)
    w_p        = min_{c in {INIT,TRAIN}, k=0..K, bracket, layer, slice} ord g_p^(c,k)   (mono_min, solve.py:3819)
    eps^w_p    = w_p + alpha_p                                                       (multiplier gauge, _stored)
    b          = max(A, sigma - B/2)  [corner-sign decision]  -> {B^-1/2 D^s ; A}    (_dominant)
    eps_p(n,L,B,D) = eps^w_p + b                                                     (_schedule_factor)
    Llama:  w = (embed, ln_*, W_*) -> n^-1;  unembed -> 0;  [q_norm,k_norm -> n^-1/2];  block params also -log L.

Operations used: addition, min over a finite set of rule evaluations, max of two exponents decided by a corner sign.
So: yes, one min-plus / max-plus algebra over exponent vectors, with the readings family (K+1 states x 2 coherences)
as the only combinatorial input, reproduces the engine's numbers for Llama. The two places the algebra must decide, not
compute: (a) K and which states exist (zero-init/onset analysis), (b) the sign in `_dominant`. Everything else in the path
is a reading-family enumerator (section 8).

## 8. Hand-written special cases on the engine path for this model

Width side (solve.py / onset.py / calculus.py):
1. Reading kinds enumerated by hand (`labelled_eps_readings`, solve.py:3755-3794): two scales, layers + earliest layer
   (`earliest_layer`, 7938), `proven_grad` for unproven reads (3765), row slices (3777), split-graph steps (3779), onset
   steps in two brackets (3780-3786), `open_mean` (3792-3794). Master has 11 such readings (C2 section 2).
2. `eps_readings` branches (3810-3819): any None reading -> unsized; `_column_blocks_unread` concat refusal; falling-step
   branch (noise degree < 0: eps = sizing gradient) vs `mono_min`. Adam takes the last.
3. `Elementwise.eps` `damped` / `power` branch (calculus.py:1534-1539): per-transform rule (legitimate), power 1 for Adam.
4. `_damps_nothing` + the free/damped dispatch in `orders` (onset.py:917-935, 1054-1088).
5. `kernel_regularity.eps_vanishes` -> `EPS_BELOW_TRAINED_GRADIENT` (solve.py:4136), `ONSET_EPS_SCHEDULE` condition
   (parameterization.py:559-560): premise attachment keyed on eps < trained gradient.
6. Stated CLT-vs-LLN for broadcast gains ('broadcast gradient mean at q_norm0'): the 1 vs n^-1/2 split is a stated premise.
Time side (sde.py):
7. `_dominant` corner enumeration + the "two-moment dominance" Stated (477-527).
8. `EpsilonResponse` 3-way dispatch (1190, 1196-1197, 1232-1236, 1280-1286); `eps_premise` text per branch (193-222).
9. `moment_error` early return (1238-1246) and `require_first` (501, 1146-1147): any refusal anywhere in the lr machinery,
   or the FIRST-moment dominance, makes eps Undetermined (F1).
10. `_shared_damping` min over damped grades (1029-1040, trivial for Adam) and SHARED_DAMPING (1446-1449).
11. Exposure substitution (1135-1143): trivial for dense Llama.
12. Composition + gauge: `_schedule_factor` (parameterization.py:76-82, 545) and `GAUGE_SIGN` in tests (references.py:297).
13. Weak-force machinery (`weak`, `v`, `gain`, `_squared_weight_ratio`): computed on the path (1252-1270) but not read by eps.

## 9. Engine findings (all UNEXECUTED, from reading)

F1. CONJECTURE (medium-high). eps = b alone (sde.py:1282-1286, `_shared_damping` reads only filter_b for sqrt(V)), yet it is
returned Undetermined whenever `moment_error` is set (1238-1246) including errors that concern only the first moment
(`moments(require_first=memory is not FIXED)`, 1146-1147, so slow-memory Adam, the default, is killed by an undecided `a`) or
only lr (readout certificate, `_squared_weight_ratio`, joint match, UNREAD_DURATION_EXPONENT 1381). The eps exponent is
decided by `b`'s dominance and `_dominant` for b only; coupling it to lr's refusals is an avoidable Undetermined. A
time algebra that treats eps (a b-valued co-scaling) as its own output would not inherit them.
F2. PROVED algebra (sde.py:1029-1040, 1397). Adam's lr, betas, decay depend on (A, sigma) only through b - A; eps is the only
output that carries the sigma gauge. So the Complete(d)P eps is reproduced by the engine on a stated family (section 5);
the "recorded disagreement" is a statement about which family the user declares, not about the algebra.
F3. CONJECTURE (medium). Product form w + b is stated for width only through "P_noise/B fixed" (sde.py:522); for q_norm/k_norm
the min is taken at the INIT reading but b is taken from the training noise law (ONSET_EPS_SCHEDULE). A per-reading b^(r) would
make eps = min_r (w^(r) + b^(r)); the engine cannot express it, only state it.
F4. QUOTED + PROVED. `COMPLETE_D_P_EPS_OVER_ENGINE = Mono.of(tokens="1/2")` (tests/references.py:391, used
tests/test_batch_duration.py:147) is a hand-written exponent. It equals -(lr + eps) of the engine's schedule on the family
tested (section 5 algebra), so the test could compute it from the derivation (CLAUDE.md: "tests ... compare against the
derivation's predictions, never hand-written exponents").
F5. CONJECTURE (low). `eps_premise` unpacks `(power,) = ...powers_of(MARK)` for the dominant case (sde.py:197); a quantity with
two regimes would raise instead of refuse (C1 item 10); not on the Llama path.
F6. CONJECTURE (medium). The q_norm/k_norm n^-1/2 rows of the proxy do not exist for the release Llama (gain-free qk-norm,
llama.py:41-47); the release prediction is "all n^-1, unembed 1 (mup gauge), no `EPS_BELOW_TRAINED_GRADIENT`". A derivation dump
of the release model (RESULT section 7 O-a) would confirm it; not done.

## Summary (8 lines)
1. Llama width eps (mup gauge): embed, q/k/v/o, gate/up/down, RMSNorm gains n^-1; unembed n^0; qk-norm gain (proxy only) n^-1/2; blocks add L^-1.
2. By hand: eps = min over readings of the gradient order; init (CLT) and trained (LLN) readings agree except for the head-summed shared gain.
3. Staircase for Llama: no zero-init, K = 1, two rule evaluations per bracket; extra states redundant, `_damps_nothing` true by construction.
4. Time axis changes the width exponent only through that min (never for Llama); the engine composes width and time additively (parameterization.py:545).
5. Batch/duration: eps = b = max(A, sigma - B/2): B^-1/2 D^0 noise-dominated, D^-1/2 mean-dominated; lr and betas see only b - A.
6. Complete(d)P: eps*eta = const (eps = (D/B)^1/2) vs engine eps/b = const; ratio 1/sigma_0 = D^1/2; same engine on A fixed, sigma ~ D^1/2 gives the paper's.
7. One min-plus / max-plus algebra (min over K+1 states x 2 coherences, max over A vs sigma/sqrt(B), additive gauge) reproduces the numbers; 13 hand-written cases listed.
8. Findings: eps Undetermined by unrelated lr/first-moment refusals (F1), product form assumed (F3), hand-written D^1/2 in tests (F4); release Llama has no qk-norm gain rows (F6).
