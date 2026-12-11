# Worked example: W_up0 (Llama-like, Adam, mup gauge) -- stated by path vs shipped

Read-only hand derivation, master c2b094b52a. Labels: QUOTED (path:line), PROVED (argued here), CONJECTURE.
Coefficients: `lr` (n^-1) and `init std` (n^(-1/2)) of `W_up0`, golden `tests/golden/derivation/transformer_heads_qk_glu.txt`,
section `=== ... / adam / default`, `--- rules mup None` (line 632-660). Graph: `model_zoo/models.py:41-72`
(`transformer(scale_heads, qk_norm, glu)`: embed, then per layer ln_attn, W_q/W_k/W_v, q_norm/k_norm, scores, probs, attn,
merge, W_o, res_attn, ln_mlp, **W_up -> silu act**, W_gate, mul = glu, W_down, res_mlp; ln_f, unembed; 2 layers; 25 params).

## 0. What the shipped S is

- The golden shows ONLY `Derivation.stated` (the derivation-level union, line 628), not `param_stated`. Nothing in
  `tests/golden/` or `results/` lists per-coefficient or per-row premises (grep `param_stated|W_up0` over results: only
  codex reviews / pro answers, no dump). So "shipped S for this coefficient" can only be taken as the derivation-level set;
  the coefficient-level shipped set `by_param["W_up0"]` exists in code (`solve.py:4122-4140`) but is not in any artifact. I
  could not run it (rules).
- S (line 628): 71 entries, **47 distinct names**. QUOTED by script over the line.
- `verified: ... 175 stated` (line 660) is 25 params x 7 columns = 175 *cells* each at rung STATED; it is not a premise count.
- The golden's stated set for Adam has no `update-input alignment` (the SGD one has it, line 196): `rules.tested_use_stated`
  (`rules.py:395-411`) returns `UPDATE_INPUT_ALIGNMENT` only for `Structure.ALIGNED` (SGD) and
  `TESTED_USE_NONCANCELLATION, declared_positions(...)` for `Structure.SIGN` (Adam: golden `struct=sign`). QUOTED.

### Why names repeat (9 x 3 'floored divisor ...')
QUOTED `assumptions.py:1976-1991` (`floor_attained(side, name)`): each is built `Stated("floored divisor attenuation attained in training", f"{name}: {_FLOOR_OUTPUT}, ...")`; the statement text embeds the norm op's name.
`Stated` equality compares name, statement, consequence, special_cases, references, check, irreducible (all other fields
`compare=False`, `assumptions.py:222-262`), so the 9 norms (ln_attn0/1, ln_mlp0/1, q_norm0/1, k_norm0/1, ln_f) give 9 distinct
objects with one shared *name*; `dict.fromkeys(d.stated + ...)` (e.g. `solve.py:2800`, `4164`) dedups by equality, i.e. keeps
all nine; the golden prints names only. 3 names x 9 = 27 entries; 71 - 27 + 3 = 47 distinct names. PROVED from the code read.
The per-op *init* attenuation premise does not appear in S: CONJECTURE that it is decided (row floors, `FloorRows`)
and only the `remainder` (training) is stated.
Consequence for a calculus: names are not identities. Two different premises share a name (`Cert.lean` compares names:
`Rests`/`restsAt` are name tables, `Rests.lean:5`), so a per-op family (`restsAt`) is needed or the name must carry the op.
Today `restsAt` has only the 12 exp/sqrt entries (`Rests.lean:114-127`); the floored-divisor premises are not in either table (CONJECTURE: they enter the checker by
another channel, not traced).

## 1. The two dependency notions (the main result)

For one coefficient c = mu_up (equivalently lr_up, since Adam's step degree is 0) three different sets are called "what c reads":

1. **D_dual**: premises of the rows in the *support of the exact dual* (the upper-bound proof of mu_up <= -1 and its
   attainedness). This is what a certificate of "c is the maximal stable value" needs.
2. **D_feas**: premises of every row the *primal point* must satisfy for the parameterization at c to be stable
   (every tensor whose forward / change / gradient row contains c). This is what "c is stable" needs.
3. **shipped reach**: `rests_on` closure (below), a syntactic over-approximation of D_feas.

I derive D_dual by hand (small) and describe D_feas / shipped reach structurally (about the whole graph).

## 2. The shipped path machinery (QUOTED)

`solve._premises_by_rule` (`solve.py:2711-2753`): per trainable param p, premises = union over rows
{(forward, use out), (delta, use out), (param, p)} of `rests_on(...)` of `own` (premises charged on rows: `structure.charged()`
attained readings, plus each op's `measurable.stated(op)` placed on the rows whose rule *logs* it, else on all the op's rows
and `BROAD_PREMISE_EXPORT`) PLUS `own[delta, t]` of every tensor t downstream of the use (`fed`, line 2746).
`rests_on` (`solve.py:9021-9075`) closes: forward <- inputs' forward (except scale-free); change <- forward, inputs'
change; grad <- consumers' grads, consumers' inputs' scales and outputs' forward; param row <- uses' grads and inputs'
scales; **all of fwd/change/grad are unioned over stream members** (lines 9066-9070). Its docstring (line 9028): "the
other reads are read off the code, not proved" (only the input/stream closure of changes is proved,
`evaluate_lax_sound_upto`).
`derive_for` then forms `by_param[name]` (`solve.py:4101-4140`) = transform `assumptions_for` + EXACT_CANCELLATION / ZERO_PRODUCTS
+ `_primitive_param_stated` (whole block) + `support_premises` + UNIT_LOSS_GRADIENT (params upstream of the loss) +
broadcast / tied / copy / `kernel_regularity` + `d.param_stated` (the row closure above, the backward regimes,
`_state_*`) + every reading op's `measurable.stated` + EPS_BELOW (eps_vanishes) + onset's `attainment`.

Structural consequence (PROVED from the closure, by the stream rule): W_up0's forward row reads ln_mlp0, whose forward
reads res_attn0 (a norm with a floor is not scale-free, `_scale_free`, `solve.py:9086`), a stream member; every stream member's
row carries the union of all members' items (res_attn0/res_mlp0/res_attn1/res_mlp1), whose forward reads W_o, merge,
attn, probs, scores, q_norm/k_norm, W_q/W_k/W_v, ln_attn of BOTH layers. Its param row reads grads of every consumer down to
the loss. So the shipped per-coefficient set for W_up0 is essentially all op-level premises of the graph: the whole
attention stack of both layers, GLU, norms, unembed; it excludes only premises that sit on another parameter's `param` row
or in `by_param` of another parameter.

## 3. D_dual by hand

### 3a. init std sigma_up (mup gauge: multiplier 1, so sigma = abc-gauge split of the stability exponent)
Row: forward(W_up0 out) = sigma + fan_in/2 + x + factor, x = forward(ln_mlp0).
- Claim `linear_init_forward` (`claims/linear.py:15`, EXACT, no `regime`, no `identity_under`; so `Claim.premises` = {}).
  Rests (`Rests.lean:66-68`): `random forward independence`, `unbuilt change independence`, `vanishing Z-dot`.
  At W_up0 the first and third are exactly the op's certificates (`linear.py:296-297`, `independent_where_read`): decided
  (`measurable.decided`), hence NOT stated (they are absent from S: consistent). `unbuilt change independence` belongs to
  change rows (`rules.propagation_gain`), not to this forward row.
- x = forward(ln_mlp0) = `rms_norm_output` with gain 1 (`norm.py:126`): no regime, no Rests entry. Floor side (`through_floor`):
  CONJECTURE that the init side is decided (see 0).
- The gauge (multiplier 1) is a declared modelling choice, not stated.
=> **D_dual(sigma_up) = {} stated** (2 decided facts). PROVED modulo the CONJECTURE on the norm's floor side.

### 3b. lr_up (Adam, sign structure)
Row: change(W_up0 out) = mu + gains(sign; P_eff) + x <= 0, mu = log_n of the stored update; lr = mu - step_entry, step_entry = 0
(Adam degree 0, `calculus.py:237-240`), so lr = mu = -1 and the update term binds.
- `rules.update_gains` (`rules.py:377-378, 388-389`) reads `SIGN_UPDATE_COHERENCE` (`claims/updates.py`, no regime;
  Rests `Rests.lean:101`: `conditionally Gaussian update coherence`). QUOTED.
- the step: `ADAM_STEP_BOUND` (no regime; `Rests.lean:13`: `attained step magnitude`); also the transform's `assumes`
  (`calculus.py:1477-1481`: `CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE` + `moment.assumption`) and `ATTAINED_STEP_MAGNITUDE`
  (`calculus.py:257-258`, damped). QUOTED.
- the op family premises for the sign update at this use: `TESTED_USE_NONCANCELLATION`, `declared P_eff`
  (`rules.py:411`, called from `Linear.own_stated`, `linear.py:282-294`). QUOTED. **Neither has a `consequence`
  and neither is in `Rests.lean`** (grep: absent): they exist only as op-level statements.
- x = forward(ln_mlp0) = 0 (as 3a).
- Maximality / attainedness (the overshoot is attained, the update term not cancelled by the random propagation term at the
  same row): CONJECTURE that `attained change not cancelled` and `change terms not anticorrelated` (both in S) are read
  here (`assumptions.py:447` builds the first; not traced which rows charge it).
=> **D_dual(lr_up) = {conditionally Gaussian update coherence, attained step magnitude, tested-use noncancellation,
declared P_eff}** (4) PROVED from the read code; + {attained change not cancelled, change terms not anticorrelated} (2) CONJECTURE.

Claim-only calculus gap (PROVED): with the rule exactly as stated by the brief (Claim.premises + that claim's Rests) the set
is only {conditionally Gaussian update coherence, attained step magnitude}; `tested-use noncancellation` and `declared P_eff`
are missed because the link is op-level (`tested_use_stated`) not claim-level. So the claim-keyed `Rests` is under-complete
for sign updates; "per-op family premises" (`restsAt`) would need these two added or `Stated.consequence` set.

Gradient coupling (CONJECTURE): lr for Adam is not sized by the gradient (`gradient_sized` empty: Adam is not gradient-linear),
but the undamped reading of the step needs the gradient lower bound beyond eps (`attained step magnitude` says it); eps is
the coefficient that carries the gradient rows. So the gradient-reading premises (random/trained random backward independence,
backward alignment, summed / consumer-sum / use-sum noncancellation, one-sided gradient coefficients, dense gradient
support) belong to eps / wd / grad cells of W_up0, not to lr/sigma, unless the certificate for lr includes the eps<=gradient
side condition (not traced).

## 4. D_feas and shipped reach for W_up0 (structural, not by hand per item)

Rows W_up0's mu/sigma appear in: forward/change of act0 (silu: `ACT_LIPSCHITZ` etc.), glu0 (`MUL_FORWARD/MUL_DELTA`,
`Mul.assumes = PRODUCT_CHANGE_MOMENTS`, `mul.py:35`), W_down0 (`PROPAGATION_SPLIT`, `identity_under = CANONICAL_BUILT_PART`,
`claims/trained_rules.py:136`), res_mlp0 (`ADD_BOUND`), then layer 1 (norms, W_q/k/v1, scores (`contraction forward moments`,
`gradient independence`), probs (`spread attention`), attn (`SPREAD_ATTENTION, PRODUCT_CHANGE_MOMENTS`, `attend.py:59`,
head-averaged scores `attend.py:88`), W_o1, res, ln_mlp1, W_up1/gate1/down1), ln_f, unembed. All these premises are
the premises read to certify that the point is stable, and the shipped closure includes them all.

Classification of the 47 names of S relative to W_up0 (by where they enter):
- A. D_dual (4): conditionally Gaussian update coherence, attained step magnitude, tested-use noncancellation, declared P_eff.
- B. conjectured D_dual (2): attained change not cancelled, change terms not anticorrelated.
- C. stable-point reach through forward/change rows (shipped keeps; D_feas needs): spread attention (+beyond the sample),
  head-averaged scores, attained score scale, contraction forward moments, product change moments, symmetric activation input,
  canonical built part, bounded radial share (+beyond the sample), the 27 floored-divisor entries (9 norms x 3), fixed norm group
  entries, coefficient-gradient / values-gradient / gradient independence, use-sum noncancellation (+beyond the sample),
  non-lazy tensors, nondegenerate reads (global desiderata, `assumptions.py:2456-2465`), fixed id law (embed lookup op premise;
  CONJECTURE reaches via the stream's forward reads), unit crossover constant (crossover locations; global). ~22 names.
- D. gradient-reading (eps / wd / grad cells; not lr or sigma): random backward independence, trained random backward
  independence, backward alignment, summed backward noncancellation, consumer-sum noncancellation, one-sided gradient
  coefficients, dense gradient support (+beyond the sample), uncorrelated copy gradients, rank-stable limit (a program-level
  premise attached by `kernel_regularity.stated`, `kernel_regularity.py:71-75`: W_up0 is "two-sided hidden" and the program
  has a sign step, i.e. it depends on OTHER parameters' optimizer), premises read broadly (`BROAD_PREMISE_EXPORT`,
  `assumptions.py:887`: by its own statement a superset by construction). ~12 names.
- E. other parameters' only (not on W_up0's by_param in the code read): broadcast gradient mean at q_norm0/k_norm0/q_norm1/
  k_norm1 (`_broadcast_param_stated`, `solve.py:4702-4720`, keyed on the op's own param), eps below the trained gradient
  (`solve.py:4137`, only where eps < gradient: q/k norm gains have eps n^(-1/2) vs grad 1, W_up0 has eps n^-1 vs grad
  n^-1; CONJECTURE not W_up0). 5 names.
- F. global: attainment step undetermined (`onset`, aligned params only: CONJECTURE), readout coherence, generic constants
  (`coherent_readouts`, `solve.py:4156-4160` global `d.stated` only). 2 names.
(Counts approximate: some names fit two groups; totals 4 + 2 + ~22 + ~12 + 5 + 2 = 47.)

## 5. Comparison

- |S| = 47 distinct names (71 entries). |D| = 4 (6 with the conjectured two).
- D cap S = 4 (6). **D \ S = {}** at name level; no under-statement of this coefficient by the derivation-level set.
  (Where D would add: under the claim-only rule D_claims = {cond. Gaussian coherence, attained step magnitude} so the two
  op-level premises would be missed by a claims-keyed calculus; shipped S has them.)
- S \ D = 43 (41): groups C, D, E, F above.
- Note S is the union over 25 params x 7 columns; the right comparison is with `by_param["W_up0"]` (not dumped) which, by the
  closure code, is the union of A-D minus E and F: about 40 names. So the shipped per-coefficient set is about the size of S
  minus ~7, i.e. the per-parameter granularity already shipped removes almost nothing here.

## 6. Conclusion

- Gap per-derivation vs per-coefficient *path*: very large for D_dual (47 vs 4-6, ~8-10x), small for the shipped
  per-parameter closure (~47 vs ~40). The shipped closure is reachability, so in a connected pre-norm transformer
  (stream members share everything: `rests_on` lines 9066-9070) per-parameter ~ per-derivation.
- A calculus keyed by the dual support removes: the whole attention stack of both layers (C), all gradient-reading premises for
  lr/sigma (D), the other params' broadcast means and eps (E), the global ones (F), and the BROAD placement. It keeps
  stable-point premises only if the report also claims "c is stable", which needs D_feas (primal feasibility), which is
  reachability again. So the calculus needs two outputs per coefficient: maximality premises (dual support) and stability
  premises (feasible-point rows). The first is not unique (several dual solutions bind: the own change row and the downstream
  rows when the contribution is carried at Theta(1)); choose the premise-minimal dual, not any.
- A calculus adds: `tested-use noncancellation` and `declared P_eff` to the claim `sign_update_coherence`'s consequence (claim-level
  link incomplete today), the premises that sit only on norm ops by `assumes` (`BOUNDED_RADIAL_SHARE`: `consequence=()`,
  claim `rms_norm_backward` has no regime: the claim->premise link is op-level, which is why it falls to
  `BROAD_PREMISE_EXPORT`), and a per-op identity for the floored-divisor family (names collide). Also program-level premises
  (`rank-stable limit` on W_up0 from other params' steps) which a purely local path rule would miss: a global read.

## 7. Not traced
- `Derivation.row_regimes`/`_op_rows_logging` outputs (dynamic); which rows the exact dual of the LP actually selects; whether
  the lr certificate reads the eps <= gradient side; which op charges `attained change not cancelled`; the floored-divisor
  channel into the checker; the traced llama's extra premises (below).
- Traced llama (`tests/golden/execution.txt:547`, `experiments/models/llama.py`): same skeleton plus RoPE (`rope_pair_zero_cross_moment
  -> finite init product moments`, `Rests.lean:80`), GQA expand (`reshape_backward_scatter -> repeated selection`,
  `Rests.lean:79`), position scale op, causal masking, ratio-3 d_ff, norms with `default_eps=True` (eps 1.19e-7, vs the zoo's
  1e-12; this changes the floor branch). These add premises to group C only; D_dual(W_up0) (mu_up: own change row) is
  unchanged. In the traced graph the W_up0 analogue is `w3`/`w1`: which of w1/w3 is silu-gated decides which has the act row;
  not traced.
