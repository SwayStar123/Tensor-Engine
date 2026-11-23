# Referee report: post-norm BERT, disputed scaling exponents

All measurements use the given source in float64 on CPU, with random token and type ids from the case and a fixed batch. Slopes are log-log fits over sizes × seeds, ± standard error. Two runs were cut short for time: the query/key width sweep stopped after T=16 (T=32 never ran), and scheme A's depth sweep stopped after T=5 (T=20 never ran). The direct "perturb k.bias and compare logits" check also did not run; the k.bias verdict rests on the algebra and the measured gradient ratio.

## G1: tied token table, position / type tables, MLM-head LayerNorm

**Derivation.** The three tables enter the forward pass only through `emb_norm`, which removes their common scale, and through `logits = W_tok · h` with `h = gain ⊙ normalise(…) + bias`. So the map `W_tok, W_pos, W_type → c·(…)`, `head.norm.(gain, bias) → (…)/c` leaves every logit unchanged (exact up to `LN_EPS = 1e-12`). Under AdamW the same map is exact along the whole trajectory if each rescaled parameter's lr scales with the parameter, eps scales inversely (gradients scale by 1/c), and `lr·wd` is unchanged.

With c = n/32, B is A's solution moved along this symmetry:

| Cell family | A | B | Required relation | Holds? |
|---|---|---|---|---|
| tables init | −1 | 0 | B = A + 1 | yes |
| tables lr | −1 | 0 | B = A + 1 | yes |
| tables eps | 0 | −1 | B = A − 1 | yes |
| tables lr·wd | −1 + 1 = 0 | 0 + 0 = 0 | equal | yes |
| head.norm gain init | 0 (const) | −1 | B = A − 1 | yes |
| head.norm gain/bias lr | 0 | −1 | B = A − 1 | yes |
| head.norm gain/bias eps | −1 | 0 | B = A + 1 | yes |
| head.norm gain/bias lr·wd | 0 | −1 + 1 = 0 | equal | yes |

A's member is itself correct from first principles:
- **Decoder use:** n aligned terms with h = Θ(1) force an Adam step of n⁻¹ per entry.
- **Embedding use:** through the LayerNorm only the relative change lr/init matters, so init is also n⁻¹.
- **Gradient scale:** Θ(1) per entry for the tables, so eps exponent 0.
- **Decay:** lr·wd of order n⁰ keeps decay and update balanced.

**Predictions before measuring.** If the claims are equivalent, the logit trajectories coincide to round-off. If either were wrong, they would differ at the level of a control (A with the table eps exponent changed to −1). Gradient slopes: tables 0 (A) and −1 (B); head.norm gain/bias −1 (A) and 0 (B).

**Measured.** Trajectory comparison at L=2, 6 AdamW steps, base lr 2e-3, eps 1e-3 (deliberately not negligible), wd 0.1:

| n | max \|logit_A − logit_B\| | control \|A − C\| | rms logit |
|---|---|---|---|
| 64 | 2.9e-12 | 8.5e-3 | 0.17 |
| 128 | 7.4e-12 | 1.0e-2 | 0.16 |
| 256 | 2.3e-11 | 1.2e-2 | 0.15 |

Width slopes, n = 64…1024, 5 seeds, L=1:

| Quantity | A, T=0 | A, T=8 | B, T=0 | B, T=8 |
|---|---|---|---|---|
| rms logit | −0.49 ± 0.01 | −0.05 ± 0.01 | −0.49 ± 0.01 | −0.05 ± 0.01 |
| grad tok_emb | −0.00 ± 0.01 | +0.00 ± 0.01 | −1.00 ± 0.01 | −1.00 ± 0.01 |
| grad pos_emb | −0.02 ± 0.01 | −0.02 ± 0.01 | −1.02 ± 0.01 | −1.02 ± 0.01 |
| grad head.norm.weight | −0.98 ± 0.02 | −0.99 ± 0.00 | +0.02 ± 0.02 | +0.01 ± 0.00 |
| grad head.norm.bias | −0.99 ± 0.03 | −0.99 ± 0.03 | +0.01 ± 0.03 | +0.01 ± 0.03 |
| Δlogit per unit sign-step on tok_emb | +0.96 ± 0.01 | +0.93 ± 0.01 | −0.04 ± 0.01 | −0.07 ± 0.01 |

Each side's lr and eps exponents match the measured slopes in its own parametrisation (grad type_emb was not measured separately).

**Verdict: EQUIVALENT** for the whole group. One caveat on admissibility: the question says a constant-initialised parameter "keeps that init", and B's member rescales the `head.norm.weight` init of 1 by n⁻¹. So A's member is the one the question's format admits, and A's declaration that the table scale is fixed only by the decoder tie is correct. If a single table must be reported, report A's values.

## G2: query / key

### q.weight, q.bias, k.weight — eps, width

**Derivation.** Using the agreed init n^-3/4 and lr n^-5/4, q and k coordinates are n^-1/4. Then `dL/dq_i = (dL/dscore) · k_i / sqrt(d)`, and `dL/dW_q = dL/dq · xᵀ` with x = Θ(1).
- **At init:** `dL/dscore = Σ_j (dL/dy_j) v_j` is an unaligned sum of n terms of size n⁻¹, so n^-1/2, giving a gradient of n^-5/4 (B's number).
- **After training:** one o/v update aligns `W_oᵀδ` with v, so `dL/dscore = Θ(1)`, giving a gradient of n^-3/4 (A's number).

The regime says to use worst-case alignment "after training", and criterion 4 ties eps to the quantity it is added to, which is the trained √v. That supports A. B's exponent is the step-0 value.

**Predictions.** A predicts a trained slope of −0.75, B −1.25. I expected −1.25 at T=0 and a drift toward −0.75.

**Measured** (n = 64…2048, 5 seeds, L=1, scheme A with negligible eps; T = training steps):

| T | grad q.weight | grad k.weight | grad q.bias | grad v.weight (ref, −1) | score rms |
|---|---|---|---|---|---|
| 0 | −1.24 ± 0.02 | −1.25 ± 0.02 | −1.21 ± 0.04 | −0.98 ± 0.02 | −0.50 ± 0.01 |
| 1 | −1.11 ± 0.03 | −1.13 ± 0.03 | −1.03 ± 0.05 | −0.99 ± 0.02 | −0.15 ± 0.02 |
| 4 | −0.96 ± 0.07 | −0.96 ± 0.06 | −0.91 ± 0.08 | −0.99 ± 0.01 | −0.07 ± 0.02 |
| 8 | −0.91 ± 0.07 | −0.91 ± 0.06 | −0.80 ± 0.07 | −1.01 ± 0.01 | +0.01 ± 0.03 |
| 16 | −0.84 ± 0.05 | −0.82 ± 0.06 | −0.77 ± 0.09 | −1.00 ± 0.03 | +0.06 ± 0.04 |

The init slope is B's; the trained slope leaves −5/4 immediately and is still moving toward −3/4 at T=16, not yet there for the weights (pre-asymptotic). Scores become Θ(1), which confirms the aligned regime is reached.

**Verdict: A (−3/4)**, medium confidence. This borders on CONVENTION: B is right if eps is matched to the first-step gradient. The regime text supports the trained reading.

### k.bias — lr, eps, wd, both axes

**Derivation.** `score_ab = q_a·(W_k x_b + b_k)/√d` contains `q_a·b_k/√d`, which is constant over the keys b, so the softmax is exactly invariant to `b_k`. The gradient is identically zero, so Adam's m and v stay 0, the step is 0/(0+eps) = 0, and decay acts on 0. The parameter stays at 0 for any lr, eps or wd, and even if it moved, the function would not change.

**Measured.** max |grad k.bias| / |grad q.bias| is at most 1.2e-15 over all widths, seeds and T (float64 round-off).

**Verdict: EQUIVALENT.** B's declaration (exactly zero gradient, exponents undetermined) is correct. A's numbers, which mirror q.bias, are a harmless member of the free family and are what I would write if a member must be given. Neither changes the function. One practical note: in floating point the round-off gradient can make Adam random-walk this bias, which is harmless by the same invariance; setting lr = 0 avoids it.

## G3: depth scaling inside the post-norm block

**Derivation.** Criterion 3 requires each block to move the stream by Θ(1/L), at init and through its own updates. Both sides already put L⁻¹ on `attn.o` (init −1, lr −1, wd +1) and give v, q, k eps −1. The feed-forward branch is the same structure with fc2 in the role of o:
- **fc2.weight:** init L⁻¹ and lr L⁻¹; wd L⁺¹ keeps lr·wd fixed.
- **fc2.bias:** lr L⁻¹. The bias then accumulates to O(1/L), so decay `lr·wd·b` matches the update only with wd L⁺¹.
- **fc1.weight, fc1.bias eps:** their gradient passes through fc2 (∝ 1/L), so eps −1, exactly as for v.
- **Post-norm gains and biases:** they act directly on the stream. A per-coordinate change in block l is not removed by later LayerNorms (which remove only mean and overall scale) and propagates through L near-identity blocks. The L blocks' sign-updates add coherently, so lr must be L⁻¹. The bias wd is +1 by the same argument as fc2.bias; the gain sits at 1, so its wd stays 0 (agreed).

B leaves the feed-forward branch and all in-block LayerNorm parameters unscaled, which contradicts its own treatment of `attn.o`.

**Predictions.** Take one L-independent sign-step on a parameter class in all blocks and measure the logit change. A's lr exponent of −1 is right if this grows as L⁺¹; B's 0 is right if the slope is 0. Under A's fc2 init, the fc1 gradient slope should be −1; bias magnitude after training should be −1.

**Measured** (n=64, 5 seeds; scheme A at L = 1…32, scheme B at L = 1…16 with 4 seeds):

| Quantity (slope vs L) | A, T=0 | A, T=5 | B, T=0 | B, T=5 |
|---|---|---|---|---|
| Δlogit, fixed step on all fc2.weight | +1.00 ± 0.01 | +0.96 ± 0.01 | +1.00 ± 0.02 | +0.95 ± 0.02 |
| Δlogit, fixed step on all fc2.bias | +1.01 ± 0.01 | +0.93 ± 0.03 | +1.01 ± 0.02 | +0.95 ± 0.04 |
| Δlogit, fixed step on all ffn_norm.weight | +1.01 ± 0.01 | +1.01 ± 0.01 | +1.00 ± 0.02 | +0.99 ± 0.02 |
| Δlogit, fixed step on all ffn_norm.bias | +1.01 ± 0.01 | +0.93 ± 0.03 | +1.01 ± 0.02 | +0.94 ± 0.04 |
| Δlogit, fixed step on all attn_norm.weight | +1.02 ± 0.01 | +1.00 ± 0.01 | +1.01 ± 0.01 | +0.99 ± 0.02 |
| Δlogit, fixed step on all attn_norm.bias | +1.01 ± 0.01 | +0.93 ± 0.03 | +1.01 ± 0.02 | +0.95 ± 0.04 |
| Δlogit, fixed step on all attn.o.weight (agreed ref) | +1.03 ± 0.02 | +0.91 ± 0.02 | +1.03 ± 0.03 | +0.79 ± 0.03 |
| ‖ffn(x)‖/‖x‖ per block | −1.00 ± 0.00 | −1.01 ± 0.01 | +0.00 ± 0.00 | −0.09 ± 0.01 |
| grad fc1.weight | −0.99 ± 0.01 | −1.01 ± 0.01 | −0.00 ± 0.02 | −0.08 ± 0.01 |
| grad fc1.bias | −0.96 ± 0.02 | −1.06 ± 0.02 | +0.03 ± 0.04 | −0.08 ± 0.03 |
| \|ffn_norm.bias\| after training | n/a | −1.02 ± 0.01 | n/a | −0.16 ± 0.03 |
| \|fc2.bias\| after training | n/a | −1.02 ± 0.01 | n/a | −0.16 ± 0.03 |
| Δlogit of one full optimizer step | +0.01 ± 0.01 | −0.01 ± 0.01 | +0.11 ± 0.01 | +0.06 ± 0.01 |

- **lr cells:** every disputed class behaves exactly like the agreed `attn.o.weight` reference, with slope about +1 at fixed step size. So lr must carry L⁻¹.
- **fc1 eps and bias wd:** the fc1 gradient and bias magnitudes scale as L⁻¹ under A's scheme, consistent with A's linked values. This is a consistency check, not independent evidence, because it follows from the fc2 init choice.
- **fc2 init:** the branch-ratio row only confirms that each scheme does what it says; criterion 3 decides, and B's per-block feed-forward change does not shrink with L.
- **Whole-step drift:** under B the full-step logit change grows only mildly (+0.06 to +0.11) at L ≤ 16. This is pre-asymptotic: the base constants make these classes a small share of the step, so it is weak evidence, not a contradiction of the +1 class slopes.

**Verdict: A** for all thirteen cells. A's declaration that the attention 1/L can sit on v or o is correct, and both sides place it on o, so it is not in dispute.

```json
{"cells": [
{"id": "tok_emb.weight|init_std|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member; B's 0 is its image under tables*c, head.norm/c)", "confidence": "high", "measured": "logit slope -0.49 +- 0.01 at init in both; A/B trajectories agree to 2e-11", "why": "The tables' common scale cancels through emb_norm and trades exactly against head.norm gain/bias in the tied decoder. B's linked cells are all consistent with that symmetry, but only A's member keeps head.norm.weight at its constant init as the question requires."},
{"id": "tok_emb.weight|lr|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "dlogit per unit step: A +0.96 +- 0.01, B -0.04 +- 0.01", "why": "Each side's lr matches the measured step sensitivity in its own parametrisation. The two differ by exactly the rescaling factor c = n/32."},
{"id": "tok_emb.weight|eps|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "grad slope: A -0.00 +- 0.01, B -1.00 +- 0.01", "why": "Gradients scale by 1/c under the symmetry, so eps exponents 0 and -1 describe the same optimizer behaviour. Measured gradient slopes match each side."},
{"id": "tok_emb.weight|wd|width", "verdict": "EQUIVALENT", "correct": "1 (A's member)", "confidence": "high", "measured": "A/B trajectories with wd=0.1 agree to 2e-11", "why": "lr*wd has exponent 0 in both, so the per-step shrink factor is identical. Trajectories with nonzero weight decay coincide to round-off."},
{"id": "pos_emb.weight|init_std|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "The position table must share the token table's scale so the sum scales uniformly before emb_norm. Both sides do this consistently."},
{"id": "pos_emb.weight|lr|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "Through the LayerNorm only lr/init matters, and it is n^0 in both. The two lr exponents differ by the symmetry factor."},
{"id": "pos_emb.weight|eps|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "grad slope: A -0.02 +- 0.01, B -1.02 +- 0.01", "why": "The gradient through emb_norm scales inversely with the table scale. Each side's eps follows its own measured gradient slope."},
{"id": "pos_emb.weight|wd|width", "verdict": "EQUIVALENT", "correct": "1 (A's member)", "confidence": "high", "measured": "A/B trajectories with wd=0.1 agree to 2e-11", "why": "lr*wd is n^0 on both sides. The decay per step is therefore identical."},
{"id": "type_emb.weight|init_std|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "Same argument as the position table: it must share the common table scale. Both sides are consistent."},
{"id": "type_emb.weight|lr|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "lr/init is n^0 in both. The exponents differ only by the symmetry factor."},
{"id": "type_emb.weight|eps|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "A/B trajectories with non-negligible eps agree to 2e-11 (control with wrong eps differs by 1e-2)", "why": "The gradient scales by 1/c with the table, so eps must too. The control shows the test would detect a wrong eps exponent."},
{"id": "type_emb.weight|wd|width", "verdict": "EQUIVALENT", "correct": "1 (A's member)", "confidence": "high", "measured": "A/B trajectories with wd=0.1 agree to 2e-11", "why": "lr*wd is n^0 on both sides. Decay is identical in function space."},
{"id": "head.norm.weight|init_std|width", "verdict": "EQUIVALENT", "correct": "const (A's member; B's n^-1 rescaling breaks the keep-constant-init rule)", "confidence": "medium", "measured": "A/B trajectories agree to 2e-11", "why": "B's gain/c with tables*c gives an identical function and trajectory. It is not admissible under the question's rule that a constant init is kept, so A's member is the one to report."},
{"id": "head.norm.weight|lr|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "The gain is smaller by c in B, so its lr is too. Both give the same relative step."},
{"id": "head.norm.weight|eps|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "grad slope: A -0.98 +- 0.02, B +0.02 +- 0.02", "why": "The gain gradient is larger by c in B's parametrisation. Each eps matches its own measured gradient slope."},
{"id": "head.norm.weight|wd|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "A/B trajectories with wd=0.1 agree to 2e-11", "why": "lr*wd is n^0 for A (0+0) and for B (-1+1). The decay factor per step is identical."},
{"id": "head.norm.bias|lr|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "A/B trajectories agree to 2e-11", "why": "The bias lives in the same space as the gain-scaled output, so it carries the same 1/c factor in B. The step is the same in function space."},
{"id": "head.norm.bias|eps|width", "verdict": "EQUIVALENT", "correct": "-1 (A's member)", "confidence": "high", "measured": "grad slope: A -0.99 +- 0.03, B +0.01 +- 0.03", "why": "The gradient scales by c under the symmetry. Each side's eps follows its measured gradient."},
{"id": "head.norm.bias|wd|width", "verdict": "EQUIVALENT", "correct": "0 (A's member)", "confidence": "high", "measured": "A/B trajectories with wd=0.1 agree to 2e-11", "why": "lr*wd is n^0 on both sides. Decay is identical."},
{"id": "blocks.*.attn.q.weight|eps|width", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad slope -1.24 +- 0.02 at init, -0.84 +- 0.05 after 16 steps (still drifting toward -0.75)", "why": "The gradient is (dL/dscore) * k/sqrt(d) * x with k of order n^-1/4; dL/dscore is n^-1/2 only at init and Theta(1) once o/v align, which the regime says to assume. B's -5/4 is the step-0 value, and the measured slope leaves it after one step."},
{"id": "blocks.*.attn.q.bias|eps|width", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad slope -1.21 +- 0.04 at init, -0.77 +- 0.09 after 16 steps", "why": "Same gradient chain as q.weight without the Theta(1) input factor. The trained slope reaches A's value within error."},
{"id": "blocks.*.attn.k.weight|eps|width", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad slope -1.25 +- 0.02 at init, -0.82 +- 0.06 after 16 steps", "why": "Symmetric to q.weight under the agreed symmetric q/k split. The trained gradient scale is n^-3/4; n^-5/4 holds only at initialisation."},
{"id": "blocks.*.attn.k.bias|lr|width", "verdict": "EQUIVALENT", "correct": "undetermined (zero gradient); any value, e.g. -1/4 mirroring q.bias", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "The k bias adds a per-query constant to all keys' scores, so the softmax and the function are exactly invariant and the gradient is identically zero. B's declaration is right and A's value is a harmless member of the free family."},
{"id": "blocks.*.attn.k.bias|lr|depth", "verdict": "EQUIVALENT", "correct": "undetermined; any value, e.g. 0", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "Zero gradient means Adam never moves the parameter from 0 whatever the lr. Both answers give the same function."},
{"id": "blocks.*.attn.k.bias|eps|width", "verdict": "EQUIVALENT", "correct": "undetermined; any value, e.g. -3/4", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "eps is added to sqrt(v) = 0 and the numerator is 0, so the step is 0 for any eps. No function-space difference."},
{"id": "blocks.*.attn.k.bias|eps|depth", "verdict": "EQUIVALENT", "correct": "undetermined; any value, e.g. -1", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "Same softmax shift invariance. The exponent is free."},
{"id": "blocks.*.attn.k.bias|wd|width", "verdict": "EQUIVALENT", "correct": "undetermined; any value, e.g. 1/4", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "Decay multiplies a parameter that stays exactly 0. The criterion is inapplicable and any value gives the same function."},
{"id": "blocks.*.attn.k.bias|wd|depth", "verdict": "EQUIVALENT", "correct": "undetermined; any value, e.g. 0", "confidence": "high", "measured": "|grad k.bias|/|grad q.bias| <= 1.2e-15", "why": "Same as the width cell: decay of an identically zero, function-irrelevant parameter. B's declaration is correct and A's pick is admissible."},
{"id": "blocks.*.attn_norm.weight|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.02 +- 0.01 (init), +1.00 +- 0.01 (trained)", "why": "Gain updates act directly on the stream and add coherently over L blocks, so a fixed lr gives a function change growing as L. lr of L^-1 is needed for a Theta(1/L) per-block change."},
{"id": "blocks.*.attn_norm.bias|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained)", "why": "The bias adds straight into the stream in every block and the L sign-updates add up. The measured slope is about +1, the same as the agreed attn.o reference."},
{"id": "blocks.*.attn_norm.bias|wd|depth", "verdict": "A", "correct": "1", "confidence": "medium", "measured": "post-LN bias magnitude after training: -1.02 +- 0.01 (ffn_norm.bias; follows from lr L^-1)", "why": "With lr of L^-1 the bias is O(1/L), so decay lr*wd*b matches the update only if wd is L^+1, as both sides already agree for o.bias. The measurement is a consistency check that follows from the lr choice."},
{"id": "blocks.*.ffn.fc1.weight|eps|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "grad slope -0.99 +- 0.01 (init), -1.01 +- 0.01 (trained) under A's fc2 init; -0.00 +- 0.02 under B's", "why": "The fc1 gradient passes through fc2, which must carry the branch's 1/L, exactly as both sides treat v behind o. It is linked to fc2 init, where A is right."},
{"id": "blocks.*.ffn.fc1.bias|eps|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "grad slope -0.96 +- 0.02 (init), -1.06 +- 0.02 (trained) under A's fc2 init", "why": "Same backward path through fc2 as fc1.weight. The gradient scale is L^-1."},
{"id": "blocks.*.ffn.fc2.weight|init_std|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "branch ratio per block: A -1.00 +- 0.00, B +0.00 +- 0.00 (confirms each scheme; criterion 3 decides)", "why": "Criterion 3 requires the feed-forward branch to move the stream by Theta(1/L) per block, and fc2 plays the role both sides already give attn.o. B's unscaled branch contributes L times a Theta(1) change in total."},
{"id": "blocks.*.ffn.fc2.weight|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.00 +- 0.01 (init), +0.96 +- 0.01 (trained)", "why": "A fixed-size step on all blocks' fc2 changes the logits in proportion to L. lr must scale as L^-1, matching the agreed attn.o.weight."},
{"id": "blocks.*.ffn.fc2.weight|wd|depth", "verdict": "A", "correct": "1", "confidence": "high", "measured": "none (follows from init -1 and lr -1)", "why": "With init and lr both L^-1, decay lr*wd*W balances the update only if lr*wd is L^0. This is the same relation both sides use for attn.o.weight."},
{"id": "blocks.*.ffn.fc2.bias|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained)", "why": "The fc2 bias is added to the residual branch in every block, so its updates sum over depth. The measured slope is about +1, like the agreed o.bias."},
{"id": "blocks.*.ffn.fc2.bias|wd|depth", "verdict": "A", "correct": "1", "confidence": "medium", "measured": "|fc2.bias| after training: -1.02 +- 0.01 (follows from lr L^-1)", "why": "The bias is O(1/L) under lr of L^-1, so wd of L^+1 keeps decay the size of the update. This is consistent with the agreed o.bias wd of +1."},
{"id": "blocks.*.ffn_norm.weight|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.01 +- 0.01 (init), +1.01 +- 0.01 (trained)", "why": "Per-coordinate gain changes survive later LayerNorms and accumulate over L blocks. The total change scales as L at fixed lr."},
{"id": "blocks.*.ffn_norm.bias|lr|depth", "verdict": "A", "correct": "-1", "confidence": "high", "measured": "dlogit at fixed step: +1.01 +- 0.01 (init), +0.93 +- 0.03 (trained)", "why": "Same mechanism as attn_norm.bias: direct additive stream updates in every block. The measured slope is about +1."},
{"id": "blocks.*.ffn_norm.bias|wd|depth", "verdict": "A", "correct": "1", "confidence": "medium", "measured": "|ffn_norm.bias| after training: -1.02 +- 0.01 (follows from lr L^-1)", "why": "The bias is O(1/L), so decay matches the L^-1 update only with wd of L^+1. The measurement is a consistency check that follows from the lr choice."}
]}
```
