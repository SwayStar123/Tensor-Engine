# A2: golden audit of transient readings (read-only; grep/awk counts, no engine run)

Labels: COUNTED = exact grep/awk count of a golden; HAND = derived by hand from graph structure or a cited doc/test;
UNKNOWN = not decidable from text (the goldens do not record readings, only exponents, `stated`, `issues`).

## 0. What the goldens record (limits of this audit)

- `tests/golden/derivation/*.txt` (27 files; `calculus.txt` has no section): 197 `===` sections = 185 grid sections
  + 12 `rank_auto`. Per grid section: `param ... grad=` (training-scale gradient), `issues=[...]`, `stated=[...]` (the
  derivation-level union of every param's stated list: not per parameter), and the 8 rule tables (first table =
  `mup`, no training scale; columns incl. `lr`, `eps`).
- Grid sections by optimizer x variant (`grep -h '^===' | awk '{print $4,$6}'`): sgd/adam/muon/hyperp/ngpt, 37 each
  = 25 default + 2 depth_half + 5 indep_act_beta_half + 5 init_grads. `init_grads` exists only for attn_plain, deep,
  mlp2_relu, moe, transformer.
- No grid graph passes a zero-init dict to `derive_for` (`tests/derivation_grid.py`); zero-init parameters come from the
  graph itself (`sigma=None` in the golden): attnres (read_attn0/read_mlp0/read_attn1/read_mlp1/read_out), readout_stack
  and readout_stack_final_norm (mid.down), mlp2_relu (bias), deep_biases_posembed (biases), post_norm (COUNTED:
  `grep sigma=None`).
- The golden stores NO eps gradient (`ParamResult.eps_gradient`), NO init-scale gradient of the default derivation, and
  NO onset step table. Which reading sets an eps is therefore never recorded. Only two sources decide it: (i)
  exponent comparison (eps column vs `grad=`), (ii) the docs/tests below.
- `tests/golden/execution_rules.json`: 168 keys (6 traced models x 14 optimizers x {mup, unit}; COUNTED
  `grep -o '^ "[^"]*": {' | wc -l`), per parameter only `eps`/`lr`/`init_std`/... width/depth exponents. No gradient,
  no stated list, no refusal marker. `execution.txt` has 0 hits for overstep/refused/unsettled/falling (COUNTED).

Mechanism of the flag (code, `solve.py:4097-4100`): `EPS_BELOW_TRAINED_GRADIENT` is added to a parameter when
`eps_gradient` is not >= the training gradient, whatever reading set it. It is NOT specific to onset steps (its docstring,
`assumptions.py:911`, says "an onset reading", but the test is any reading: init-scale steady, layer, slice, step).

## 1. Counts per mechanism

### (a) eps sizing

| item | count | label |
|---|---|---|
| `eps below the trained gradient` in `stated=` | 88 of 185 sections | COUNTED (`awk '/^===/{lab=$0} /^  stated=/ && /eps below the trained/'`) |
| by variant | default 64 (16 graphs x 4 opt), indep_act_beta_half 16 (4 graphs x 4), depth_half 8 (2 x 4), init_grads 0 | COUNTED |
| by optimizer | adam 22, muon 22, hyperp 22, ngpt 22, sgd 0 (sgd has no eps) | COUNTED |
| graphs flagged (default) | attn_norm_unit, attn_plain, attn_scaled, attnres, deep, deep_alpha_half, deep_biases_posembed, deep_modern_tied_pos, deep_normalized_alpha_half, deep_normalized_logit, hdit, hourglass, moe, moe_unnormalized, transformer, transformer_heads_qk_glu | COUNTED |
| graphs never flagged | mlp2_relu, mlp2_unitbias, mlp3_tanh_nobias, post_norm, pretrained_{mlp,deep,ngpt}, readout_stack, readout_stack_final_norm | COUNTED |
| `eps-damped onset` in `stated=` | 8 sections: {readout_stack, readout_stack_final_norm} x {adam, muon, hyperp, ngpt}, all `default` | COUNTED |

Per-row (Adam, default, first rules table; Adam's eps exponent equals its sizing gradient, so eps != grad string means
eps sits below it). awk over all 25 grid graphs: 328 Adam rows, 72 with eps != grad as text, minus 9 parse artefacts
(`W_q:`-style names with blank grad in deep_modern_tied_pos x7, moe W_down, moe_unnormalized W_down) = **63 Adam rows**
sized below their training gradient (heuristic string compare; muon/hyperp/ngpt eps are not a plain gradient so
per-row counts for them are UNKNOWN: only the 3 x 22 section flags above). Breakdown of the 63:

| group | rows | graphs |
|---|---|---|
| attention seq^-1/2 (ln, W_q, W_k, W_v: grad n^-1, eps seq^(-1/2) n^-1) | 12 | attn_plain, attn_scaled, attn_norm_unit (4 each) |
| qk-norm gains / logit scale (q_norm, k_norm: grad L^-1 or 1, eps x n^(-1/2)) | 11 | deep 2, deep_alpha_half 2, deep_modern_tied_pos 2, deep_normalized_alpha_half 2, deep_normalized_logit 2+logit_scale 1 |
| qk-norm gains, other | 8 | transformer_heads_qk_glu 4 (grad 1, eps n^-1/2), attnres q_norm0/1,k_norm0/1 4 |
| W_q/W_k n^-3/2 under grad n^-1 | 7 | transformer W_q0,W_k0,W_q1,W_k1 (4); deep_biases_posembed W_q,b_q,W_k (3) |
| attnres zero-init depth readers (grad L^-1, eps L^-2 n^-1/2; read_out grad 1, eps max(L^-1/2 n^-1/2, n^-1)) | 5 | attnres read_attn0/read_mlp0/read_attn1/read_mlp1/read_out |
| hdit (eps max(depth_mid^-1/2, depth_outer^-1/2) n^-1; fac n^-1/2) | 9 | hdit |
| hourglass (merge, W_b, split: eps is min(...) envelope) | 3 | hourglass |
| moe / moe_unnormalized (router, gate, up; unnormalized also embed, ln) | 3 + 5 | moe, moe_unnormalized |

Sum 12+11+8+7+5+9+3+8 = 63.

### (b) SGD lr sized at the peak gradient

- `sgd sized by its largest gradient` (SGD_PEAK) in `stated=`: 32 of the 32 training-scale sgd sections (25 default + 2
  depth_half + 5 indep) (COUNTED). Not an issue count: `_peak_sized_steps` states it also when a reading "rests on a
  premise" (`solve.py:3985`), so it appears with no coefficient effect.
- The coefficient-bearing case: issue "sized at its run's peak gradient ... above its training-scale one"
  (`solve.peak_sized_step`) in **2 sections**: `readout_stack_final_norm / sgd / default` (5 params: W_in, W_a, merge,
  mid.up, mid.down) and `attnres / sgd / depth_half` (5 params: read_attn0, read_mlp0, read_attn1, read_mlp1,
  read_out) (COUNTED, `grep -o "[A-Za-z_.0-9]*'s step, linear in its gradient"`). = **10 SGD lr rows** whose lr is
  sized by the peak, not mu/grad.
- `step sized at the init gradient` (INIT_SIZED_STEP, the init-scale variant of the same gap): 5 sections, the 5 sgd
  `init_grads` sections (COUNTED). Init-scale by definition, not transient.
- All other 30 sgd sections: no gap; peak = training gradient on every ray (the `DERIVED` branch,
  `solve.py:3989`).

Coefficient effect, readout_stack_final_norm sgd default, first rules table (COUNTED from the golden):
W_in lr = min(inner^(1/2) outer^(1/2), outer) vs `readout_stack` sgd (same graph minus final norm, no gap) W_in lr =
outer. mu/grad would give outer; the peak max(inner^(-1/2) outer^(-1/2), outer^-1) sets the other branch. Likewise
attnres depth_half read_* lr = min(L^(1/2), L^(3/4) n^-1) vs mu/grad = L^(3/4) n^-1.

### (c) refusals

COUNTED over all goldens (`grep -rc`): "over-steps in the damped recurrence" 0; "the onset recurrence the steps are
sized by was refused" 0; `DegenerateInit` 0; `Overstep` 0; "unsettled" issues 0. Non-empty `issues=` lines: 37 of 185,
all of other kinds: 15 "W_router's init is held ..." (moe), 20 "degenerate: norm/softmax reads its input below its own
O(1) scale on the ray depth=1" (attnres, steady-state reads: "(trained: init scale or change)", no onset step), 1 merge
init-held, and the 2 peak issues of (b).
Execution: no field for refusals in `execution_rules.json`; UNKNOWN (0 expected, as the grid).

### (d) falling steps

0 sections (`step falling with the gradient` absent from `stated=`, COUNTED). The grid's optimizers (sgd, adam, muon,
hyperp, ngpt) have no degree < 0 transform. `execution_rules.json` contains shampoo2 / shampoo_asym / sphere_shampoo /
soap (12 keys each) where a falling step can exist (`tests/test_eps_damped_onset.py:205` docstring: Shampoo2's W_q/W_k
keep eps at the training gradient); the JSON has no stated list: UNKNOWN rows.

## 2. KEY QUESTION: which reading sets an eps below the trained gradient?

### What the engine does, by code (`solve.labelled_eps_readings`, 3698-3760)
eps = axiswise min (a Mono; an Envelope where readings cross) over: training steady, init steady (other scale),
per-layer copies at both scales, per-slice readings at both scales, every step of the split-graph recurrence, every step
of `onset.orders(d, optimizer, damping=False)` in both brackets. Step 1 of the recurrence is the init state's gradient
(`assumptions.PEAK_STEP_ONSET` text: "exact at step 1 (its gradient is the init state's)"), so for a graph with no
zero-init parameter step 1 duplicates the init steady reading; a reading can lie strictly below both steady readings
only at a step k >= 2 (or in a layer/slice reading).

### Direct textual evidence that the init-scale STEADY reading sets eps
1. `tests/test_eps_damped_onset.py:184-192` (`test_an_eps_below_the_trained_gradient_is_stated_exactly_where_sized_below_it`):
   on the attention graph with Adam, "the init-scale reading is the run's smallest (the softmax score's gradient below
   the trained one at W_q, W_k)", and the test asserts the flagged set equals
   `{n : not r.grad.le(at_init.params[n].grad)}` (init-scale steady reading, `solve._at_other_scale`).
2. `docs/findings_log.md:2705-2711`: "At the shipped scales the init reading is eps exactly" for hourglass W_b /
   merge; the 2026-11-16 transformer/hyperp W_q/W_k fix; "EPS_BELOW_TRAINED_GRADIENT is stated on every eps sized below
   the trained gradient".
3. `docs/findings_log.md:3548-3556` (KDA): "their init gradients are n^-1/2 below the trained ones that set eps ...
   eps at the init-time order agrees on every row (`tests/test_delta_mixers_gate.py`)".
4. `tests/test_first_step_changes.py:116`: readout_into_stack's eps are unsized (`EPS_DAMPED_ONSET`) because "its
   init-scale reading does not settle": a non-transient cause of all 8 eps-damped sections.

No document or test in the repo states an eps set by a mid-run step strictly below both steady readings in the zoo.
`docs/findings.md:434` / `done.md:74-86` say eps "at the run's smallest gradient (both scales, slices, each step)"
but name no model where a step, not a steady reading, is the minimum.

### Worked rows (Adam, default; exponents from the golden)

W1. attn_plain W_q (also W_k, W_v, ln): train grad n^-1, eps seq^(-1/2) n^-1. The `init_grads` golden of the same
    graph gives init grad seq^(-1/2) n^(-1/2); axiswise min(n^-1, seq^(-1/2) n^(-1/2)) = seq^(-1/2) n^-1 = observed eps
    exactly. Set by the init steady reading in the seq axis, train steady in the n axis. Neither a step nor an
    envelope of steps. HAND (caveat: `init_grads` uses Propagation(default=None), the default derivation's init
    reading is not recorded; the exact match and test 1 above support it). 12 rows (3 graphs x 4).

W2. transformer W_q0 (W_k0, W_q1, W_k1): train grad n^-1, eps n^(-3/2). The `init_grads` golden shows init grad n^-1
    (Propagation None); test 1's docstring says the softmax-score gradient at init is below the trained one for W_q/W_k
    under the default propagation. No depth axis (no layer copies), no row slicing, so the candidates are the init
    steady reading or an onset step. HAND: init steady (by test 1); a step reading is not excluded. UNKNOWN to the
    strictness asked. 4 rows.

W3. deep q_norm (k_norm): train grad L^-1, eps L^-1 n^(-1/2). `init_grads` golden: init grad L^-1 (equal to train).
    The extra n^-1/2 is below both steady readings of the golden, so it comes from the default init reading (under
    default propagation), a layer copy (deep has a depth axis: `earliest=k>0` readings), or a step. Not decidable from
    text. UNKNOWN (finding `docs/findings.md` 2026-10-25 note: "a Stein term through ln_f gives an r^0 init gradient
    the INIT reading misses" shows the init reading can differ from the golden's). 11+8 gain rows in this class.

W4. readout_stack_final_norm (adam/muon/hyperp/ngpt): eps unsized (`eps-damped onset`), table eps = grad on every row.
    Cause per `test_first_step_changes.py:116`: init-scale reading not settled. Non-transient. mid.up's init-scale
    gradient is exactly 0 (zero-init mid.down, so d loss/d u = mid.down^T delta = 0) and its first nonzero gradient is at
    step 2, so its step readings differ from both steady readings; yet the eps is left unsized rather than set by a
    step. HAND.

W5. hourglass merge: train grad inner^-1, eps min(inner^-1, inner^(-1/2) outer^(-1/2)); W_b eps min(inner^-1,
    outer^-1); split eps min(inner^(1/2) outer^(-3/2), outer^-1). Envelope = two readings crossing on a ray; per
    findings_log 2705-2711 one of them is "the init reading = eps exactly". The other branch's source is UNKNOWN.

W6. attnres read_attn0/read_mlp0/read_attn1/read_mlp1: zero-init readers (sigma=None), train grad L^-1, eps L^-2
    n^(-1/2): an extra L^-1 and n^-1/2 below the train gradient. A zero-init query's init-scale gradient need not be
    structurally zero (read_attn0 sees a single pushed value; D1 in PR #670), so a step >= 2 reading is a candidate.
    UNKNOWN. These 5 rows (with read_out: eps max(L^(-1/2) n^(-1/2), n^-1) vs grad 1) are the only Adam rows whose
    parameters are zero-init AND below train: the highest-probability candidates for "strictly a mid-run step".

W7. moe W_router: train grad experts^(-1/2) granularity^-1, eps x n^(-1/2); W_gate/W_up eps drops one branch of an
    envelope grad. Routing-gradient attenuation at init. UNKNOWN (init steady most likely, HAND by analogy to W2).

### Tally for (a) (Adam rows; sections for the other optimizers)

- Rows sized below the trained gradient: 63 (Adam), 88 sections (all optimizers).
- Rows with direct textual evidence that an init steady reading is the minimum: attention-class W1 (12) via test 1
  (strong), hourglass one branch (3 rows, partial).
- Rows where a step/layer/slice reading is possible and undecidable: 63 - 12 = 51 (UNKNOWN each).
- Rows PROVEN set strictly by a mid-run onset step below both steady readings: **0** (no text gives one; the audit
  cannot run the engine).
- Candidate strict-step rows: 5 attnres zero-init readers (W6), mid.up in readout_stack(_final_norm) is a step-2
  parameter but its eps is unsized, not step-sized.
- Anomaly (UNKNOWN cause): in the 25 `init_grads` sections eps equals the init gradient (e.g. deep adam init_grads
  W_up eps L^-1 n^(-1/2) = init grad, while the training reading L^-1 n^-1 is smaller) and nothing is flagged; the
  both-scales min of `eps_readings` should have taken the training reading. Either the init-scale derivation is sized
  differently or the `other` reading is not the one the rule table uses. This blocks any use of `init_grads` as a
  proxy for the default derivation's init reading beyond W1.

## 3. (b) which SGD lrs are sized above the training gradient

| section | params (peak vs train) | peak reading |
|---|---|---|
| readout_stack_final_norm / sgd / default | W_in: peak max(inner^-1/2 outer^-1/2, outer^-1) vs outer^-1; W_a: same; merge: max(inner^-3/2 outer^1/2, inner^-1) vs inner^-1; mid.down: max(L^-1 inner^-3/2 outer^1/2, L^-1 inner^-1) vs L^-1 inner^-1 | HAND: step 1 = init state. The final norm divides by the stream's rms; the stream grows in training, so the normaliser's gradient factor is largest at the init state (the interval/monotone normaliser reading, PR #670 `NORMALISER_INPUT`). This is the init-scale steady reading, non-transient. |
| same | mid.up: peak max(min(L^-1 inner^-3/2 outer^1/2, L^-1/2 inner^-1), L^-1 inner^-1) vs train min(L^-1 inner^-1, L^-1/2 inner^-1/2 outer^-1/2) | HAND: mid.up's gradient is exactly 0 at step 1 (zero-init writer mid.down), so its init-scale steady reading is 0 and its peak is a step >= 2 reading. The only row of (b) that is strictly a mid-run step (above its training reading; step index UNKNOWN). |
| attnres / sgd / depth_half | read_attn0, read_mlp0, read_attn1, read_mlp1: peak max(L^-3/4, L^-1/2 n^-1) vs L^-3/4; read_out similar | UNKNOWN: step 1 or later (zero-init readers; the L^-1/2 n^-1 branch is a different path from the L^-3/4 train gradient, but no text says which step). |

Counts: 10 SGD lr rows changed by the peak (readout_stack_final_norm 5, attnres depth_half 5); of these 4 HAND
init-state (W_in, W_a, merge, mid.down), 1 HAND strictly mid-run (mid.up), 5 UNKNOWN (attnres). The 30 remaining sgd
sections have peak = train gradient.
Observation: in `attnres / sgd / default` (depth coherence default) there is no gap, so the attnres peak gap appears
only under the depth_half assumption.

## 4. Release models (dense Llama, DeepSeek-V4.1-Flash, Kimi K3)

Where recorded: NOT recorded anywhere in the repo. Their derivations are computed at test/experiment time
(`docs/research/release_gate.md:54`: DeepSeek derivations ~55 min per coord run on 4 CPUs) and no golden, doc or result
file lists their eps sizes, readings, issues or `stated` names. Searched: `docs/research/frontier_*.md`,
`release_gate.md`, `docs/findings*.md`, `docs/todo.md`, `docs/done.md`, `tests/release_*.py`, `tests/test_release_*.py`
(grep eps_gradient / EPS_DAMPED / SGD_PEAK / EPS_BELOW: no hit outside the zoo tests and `experiments/eps_onset_check.py`).

The only per-model record is PR #670's body (`gh pr view 670`):
> "Release models: no coefficient changed (sigma, mu, eps, peak and gradient are all identical). Only the stated premises are added:
> dense Llama: `NORMALISER_INPUT` on 37 of 39 parameters; DeepSeek-V4.1-Flash: `NORMALISER_ATTAINED` on 81 of 83
> parameters; Kimi K3 (Adam and Muon): `NORMALISER_ATTAINED` on 58 of 60 parameters each"
That sentence compares master with #670 (the interval-recurrence change); it does not say how many eps/lr depend on a
transient reading. It also says DeepSeek/Kimi depth stacks fall back to the "upper order" reading
(`NORMALISER_ATTAINED`, "the corners reach no finite state"): the transient interval recurrence is not used there.

| model | params with eps / lr / refusal depending on a transient reading | label |
|---|---|---|
| dense Llama (39 params, Adam) | UNKNOWN. By grid analogy (a transformer without qk-norm: `transformer` W_q/W_k eps n^-3/2 below train n^-1, init-steady per test 1): W_q, W_k (2 stacked params) would carry `eps below the trained gradient`; not a transient reading by itself. | UNKNOWN / HAND-analogy |
| DeepSeek-V4.1-Flash (83 params; Muon + AdamW) | UNKNOWN | UNKNOWN |
| Kimi K3 (60 params; Adam, Muon) | UNKNOWN | UNKNOWN |
| refusals (Overstep / DegenerateInit / refused recurrence) | The release derivations complete (they are derived and trained); a refusal would raise, so 0 by construction | HAND |
| SGD peak | the release arms use Adam / Muon; SGD peak does not apply (no gradient-linear step) | HAND |

To count: dump `d.params[n].eps_gradient` vs `r.grad` and `eps_readings` labels (`EpsReading.step is not None`) for the
three models (a read-only dump script, not run here). The reading labels already exist (`EpsReading.scale/step/bracket/
slice/earliest`), so one dump decides every UNKNOWN row above.

## 5. Summary table

| mechanism | zoo rows (golden) | release rows | of which set strictly by a mid-run step (not either steady reading) | source |
|---|---|---|---|---|
| (a) eps below trained gradient (`EPS_BELOW_TRAINED_GRADIENT`) | 88 sections; 63 Adam rows (muon/hyperp/ngpt rows UNKNOWN) | UNKNOWN (not recorded) | proven 0; 12 rows attention-class HAND init-steady; 51 UNKNOWN, candidates: 5 attnres zero-init readers | goldens `stated=`/tables; `test_eps_damped_onset.py:184`; `findings_log.md:2705,3548` |
| (a') eps-damped onset (`EPS_DAMPED_ONSET`) | 8 sections (readout_stack x 2 graphs x 4 opt) | UNKNOWN | 0: cause is the init-scale reading not settling (non-transient) | `test_first_step_changes.py:116` |
| (b) SGD peak above train gradient | 10 lr rows in 2 sections (readout_stack_final_norm 5, attnres depth_half 5); SGD_PEAK stated in 32 sections | 0 expected (Adam/Muon) | 1 HAND (mid.up, step >= 2); 4 HAND init state (step 1); 5 UNKNOWN | goldens issues; `solve.py:3962-3990` |
| (b') `INIT_SIZED_STEP` (init-scale sizing) | 5 sgd init_grads sections | n/a | 0 (init scale by definition) | goldens |
| (c) refusals (Overstep, refused recurrence, DegenerateInit, unsettled) | 0 | 0 by construction (HAND) | 0 | COUNTED greps, 0 hits |
| (d) falling steps | 0 (no degree<0 optimizer in the grid); execution shampoo2-class keys UNKNOWN | 0 (HAND) | 0 | goldens; `calculus.py:1057` |

## 6. Bottom line for the lead

- The goldens contain no row that provably depends on a mid-run onset reading strictly below both steady readings. The
  best-supported statement is: every eps flagged below the trained gradient that the repo explains is set by the
  init-scale steady reading (attention test, hourglass, KDA); the transient steps matter in the sizing only as a
  safety minimum that, where recorded, coincides with the init reading (step 1 of a graph with no zero-init
  parameter IS the init reading).
- Real transient dependence exists only where a zero-init parameter delays a gradient to step >= 2: mid.up in
  readout_stack_final_norm (SGD lr, 1 row, HAND), and the attnres zero-init readers (5 eps rows + 5 SGD lr rows,
  UNKNOWN). Those are the cases to attack when testing "transients irrelevant".
- One structural fact worth a proof target: for a graph with no zero-init parameter, step 1 = init steady; so a
  strictly-below-both reading needs a non-monotone gradient path between init and trained order (the onset's
  "steady-state share" approximation, `onset.TRANSIENT_PROPAGATION`, can create one).
- Open anomaly to resolve before relying on `init_grads`: eps = own-scale gradient there (section 2).
