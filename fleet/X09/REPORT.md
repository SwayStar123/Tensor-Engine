F200-X09 | DONE | blind hand derivation matches the engine on 9 of 10 parameter rows; the one disagreement (untied readout init ∝ vocab^½) goes to the engine in its stated regime, with a regime caveat measured

Blind derivation: `BLIND.md` (commit f7d67ab, pushed before any engine output). Engine: master bbf02df, verified core
built (`tools/build_core.py`, exit 0), public workflow `trace → derive_for(ADAM) → parameterize`
(`engine_rules.py`, raw tables and stated assumptions in `out/engine_rules.txt`).

## Table (width n; V vocab, r rank; Adam; multiplier / init std / lr)

| Case | Parameter | Blind | Engine | Verdict |
|---|---|---|---|---|
| 1 tied | W as embedding | 1 / 1 / 1 | 1 / 1 / 1 | agree |
| 1 tied | same W as head | mult n^-1 | factor `lm` = n^-1 (`free=`); without `free=` the final norm's gain and bias carry n^-1 (init n^-1, lr n^-1), the same rescaling | agree |
| 2 untied | embedding | 1 / n^0 V^0 / n^0 V^0 | 1 / 1 / 1 | agree |
| 2 untied | head | 1 / n^-1 V^0 / n^-1 V^0 | 1 / **min(V^½ n^-1, n^-½)** / n^-1 | **init disagrees in V**; lr agrees |
| 3 LoRA, γ = α/r | A | 1 / n^-½ r^0 / n^-1 r^0 | 1 / n^-½ / n^-1 | agree |
| 3 LoRA, γ = α/r | B (zero) | γ·lr_B = r^-1 → lr 1 | lr 1 | agree |
| 3 LoRA, γ fixed | B (zero) | lr r^-1 | lr rank^-1 | agree (Adam: 1/r, not rsLoRA's r^-½) |
| 4 InfoNCE | logit scale t (exp) | 1 / 1 / 1 | 1 / 1 / 1 | agree |
| 5 MSE head | W_out | 1 / n^-1 / n^-1 | 1 / n^-1 / n^-1 | agree |
| 5 CE head | W_out | same as MSE | identical to MSE | agree |

Engine-side notes, not disagreements: the vocab axis adds ε laws (e.g. `min(V^½ n^-½, V n^-1)` upstream) and the
stated `uniform id growth`; the InfoNCE rules are flagged `^` (undetermined below the `F.normalize` ε crossover) and
`+` (unit loss gradient); MSE rows carry `+`, CE rows do not. The only MSE/CE difference is that stated premise.

## The disagreement: readout init along vocab

Blind: W_out·Δh = n·σ at the target logit (Δh aligned with the target's row), so σ ≤ n^-1, V^0.
Engine: reads the CE cotangent at RMS V^-½ (stated: "cross-entropy over a scaled class dim is RMS classes^-1/2 (l1 at
most 2)", no validate check), so the coherent read is n·σ·V^-½ and σ = V^½/n up to the CLT cap n^-½.

Cleaner derivation: with g the step's cotangent aggregated over the samples that share an update direction,
(W₀Δh)_u = n·σ·g_u/‖g‖₂. A sign-like update of a gradient that is a sum over ~V class terms correlates V^-½ with each
term, so the target entry is n·σ·V^-½ (engine). If the aggregate is concentrated on O(1) classes (few samples per
shared direction), g_y/‖g‖₂ = Θ(1) and the target entry is n·σ (blind). The blind rule is the worst case over that
concentration; the engine's is the spread case.

Experiment (`vocab_readout.py`, `out/vocab_readout.txt`; width 1024, B·T = 1024, V ∈ {16, 64, 256}, 3 seeds, torch
Adam ε = 1e-12, lr V-independent as both derivations say). Statistic: the init readout on the feature change,
W₀(h_k − h_0), on a probe batch; slope = d log / d log V. Seed std ≤ 4% of every mean.

| Data | Init | target-logit slope (k = 1, 4, 16) | RMS-over-vocab slope |
|---|---|---|---|
| bigram, fresh batches | engine V^½/n | +0.07, +0.06, +0.03 | −0.26, −0.33, −0.40 |
| bigram, fresh batches | blind 1/n | −0.43, −0.44, −0.46 | −0.76, −0.83, −0.88 |
| random targets, one fixed batch | engine V^½/n | +0.63, +0.62, +0.82 | −0.20, −0.20, −0.03 |
| random targets, one fixed batch | blind 1/n | +0.12, +0.11, +0.14 | −0.70, −0.71, −0.68 |

**Verdict: engine.** On learnable data with every class in each step, the target-logit read is V-independent under
the engine's init (slope ≈ 0) and shrinks as V^-½ under the blind init: the blind rule is not maximal there; my
per-sample alignment argument missed the V^-½ decorrelation of a sign-like update over V class terms.

**Caveat (candidate finding, not adjudicated here).** In the concentrated condition (B·T/V samples per input token
falling from 64 to 4, fitting one batch) the same read grows as V^0.6–0.8 under the engine's init and is flat
(+0.12) under the blind one, while the RMS over the vocabulary stays near flat. The RMS statistic the stated
assumption is phrased in does not see the target entry (one of V), which is the entry the loss reads. The engine's
V^½ therefore rests on the step's cotangent being spread over Θ(V) classes per shared update direction; that premise
is not named as such in `Derivation.stated` (the nearest are `uniform id growth` and the RMS sentence above). The
random condition conflates label noise with samples-per-token; a sweep of B·T/V at fixed V would separate them. Not run.

## Not done / limits

- One experiment only (case 2); cases 1, 3, 4, 5 agree and were not run numerically.
- The experiment sets init and lr by hand at fixed width (it does not go through `Traced.init_`/`param_groups`), so
  it tests the two init laws, not the shipped setup path.
- Bigram RMS slope under the engine init is −0.26…−0.40, not the 0 a literal RMS reading predicts; unexplained.
- No engine, test or doc edits; nothing landed.
