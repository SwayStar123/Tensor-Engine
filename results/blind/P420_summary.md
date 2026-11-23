# P420 — blind-differential wave 6: summary

Engine frozen at `origin/cl-train-v43` (10bb50f) before any blind agent started. Method: `P420_pipeline/README.md`.
Blind solvers and referees were fresh cloud sessions with no repository (prompt = question + plain-PyTorch source +
optimizer + axes); a separate in-repo normaliser per case compared cell by cell and anonymised the disputes (A/B by
coin). Per-case tables: `P420_<case>/verdict.md`; every disputed cell: `P420_cells.json`
(`python P420_pipeline/verdicts.py` regenerates both).

## Result

12 cases, 1732 cells (parameter or knob x coefficient x axis); 142 disputed, 126 of them refereed (115 with a
measurement; the rest follow from a measured cell of the same group).

| case | optimizer | axes | cells | agree | engine loses | convention / unjudged | equivalent | engine wins |
|---|---|---|---|---|---|---|---|---|
| neox (parallel residual) | AdamW | width, depth | 160 | 156 | 4 (B2, by reference) | | | |
| bert (post-norm) | AdamW | width, depth | 208 | 167 | 13 (B1) + 3 (B2) | | 19 (G1) + 6 | |
| t5 (encoder-decoder) | AdamW | width, depth | 208 | 155 | 13 (B2, 4 by reference) + 2 (B3) | 2 (B2) + 2 unjudged | 28 (G1) + 6 (no verdict) | |
| gemma (soft-capping) | AdamW | width, depth | 90 | 88 | 2 (B2) | | | |
| qwen (GQA + QK-norm) | AdamW | width, depth | 112 | 110 | 2 (B2) | | | |
| vitmoe | AdamW | width, depth, experts | 276 | 260 | | 4 (B2) | 9 | 3 |
| mamba (reduced) | AdamW | width, depth | 112 | 107 | | 5 (B2, referee leans engine) | | |
| llama_soap_default | SOAP | width, depth | 96 | 94 | 2 (B2) | | | |
| llama_adafactor | Adafactor | width, depth | 96 | 94 | 2 (B2) | | | |
| llama_lion | Lion | width, depth | 96 | 96 | | | | |
| ngpt (zoo graph) | Adam + sphere | width, depth | 158 | 143 | 8 (B2; 3 are derived duplicates) | | 7 | |
| unit (unit gauge) | AdamW | width, depth | 120 | 120 | | | | |

"Agree" includes cells not applicable on both sides (lion 24, ngpt 16). Outside B1 no init, lr or wd cell is an
engine loss: every other init / lr / wd difference is an exact gauge (G1, the q/k exchange, nGPT's
reparameterisation, a dead bias). The two fully agreeing cases were then audited by
measurement in a fresh blind session (told the claimed exponents, asked to falsify them): unit 34 cells (33 hold, 1
convention: head wd along width, 0 trained / +1/2 at init; 3 medium), llama_lion 24 cells (all hold, 7 medium; only
the sum of the q and k init exponents is pinned, not their equal split); both audits detected their deliberately
wrong controls. `llama_soap` with a declared spread is refused (F1), so SOAP ran as shipped.

## Engine-loses cells by class

**B1 — post-norm block: only the first residual add gets the depth factor (13 cells, bert; 10 high, 3 medium).**
In `x = LN(x + attn(x)); x = LN(x + ffn(x))` the engine gives `attn.o` L^-1 on init and lr but `ffn.fc2` (weight and
bias) none, gives the post-add LayerNorm gains and biases no L^-1 on lr, and `ffn.fc1` no L^-1 on eps. Referee: per-class
depth slopes of the update's effect +1.0 (should be 0); the fc1 eps and bias wd cells follow from the fc2 and lr cells
(consistency, not independent evidence), and its whole-step drift under the engine's rules was only +0.06 .. +0.11 at
L <= 16 (pre-asymptotic). Lead, on the shipped `Traced.init_` (`P420_bert/lead_branch_ratio.py`,
`engine/lead_branch_ratio.log`): branch / stream RMS over L = 2..32 has slope -1.00 for attention and 0.00 for the
FFN, so the engine treats the block's two branches differently whatever depth rule post-norm should have (the author
notes whether post-norm wants any 1/L as open; the verdict rests on the prompt's criterion 3). Likely cause (not diagnosed): the norm between the two adds ends the stream, so the second add is not read as a
residual write of the stack. `validate.module_conformance` cannot check it: it refuses this module (F8).

**B2 — eps sized at the first step's gradient where training raises the gradient's scale (47 cells, 10 cases).**
28 refereed for the blind value (4 high, 24 medium; 3 of nGPT's are derived invariants repeating an eps cell, so the
high ones are nGPT's s_z and t5's wi, wo), 11 judged a convention (vitmoe 4 and t5 2 with the text favouring the
trained reading; mamba 5 with the referee picking the engine's member, since only it keeps the first steps
maximal), 8 classed by reference (neox 4, t5 q/k 4). Four of the "blind" referees (bert, qwen, Adafactor, SOAP) said
their call borders on convention. The engine states this itself (`eps below the trained gradient`,
`solve.size_eps`, in every one of the 10 cases' `stated.txt`): the wave confirms the statement and measures the trained
exponents. In every measured cell the step-0 slope matches the engine; later slopes leave it toward the blind value,
but several stop short or wander (vitmoe q/k ~ -1; gemma at a small lr -0.95; Adafactor drifts on to -0.8 .. -1.2 by
step 60; qwen is back at -1/2 by step 200; nGPT q/k stay at the engine's value on the source's own task):

| where | engine | trained (blind) | evidence |
|---|---|---|---|
| q, k (+ biases) eps along width, fixed head count: bert, gemma, neox, vitmoe | n^-5/4 | n^-3/4 | gemma -1.28 -> -0.78 by step 10; bert -1.24 -> -0.84; vitmoe -1.24 -> -0.97 .. -1.12 |
| same under Adafactor (eps on g^2) / SOAP | n^-5/2 / n^-1/4 | n^-3/2 / n^1/4 | -2.50 -> -1.34 .. -1.49 / -0.23 -> +0.29 .. +0.35 (SOAP at the source's base std: +2.3 .. +2.6, neither claim) |
| QK-norm gains (qwen), nGPT s_q, s_k, q, k | n^-1/2, n^-3/2 | n^0, n^-1 | thin: qwen reaches 0 in one window only; nGPT only on a task built to use attention |
| nGPT logit gain s_z | n^-1/2 | n^0 | high: -0.47 at step 0, 0.00 from step 2 |
| mamba dt path / B, C projections | n^-2 / n^-1 | n^-1 / n^0 | all five: step 0 engine, step 10 blind |
| vitmoe router along width | n^-1/2 | n^0 | init -0.41; trained +0.78 .. +1.02 relative to v |
| t5 cross-attention norm and q along width | n^-3/2 | n^-1, n^-1/2 | norm -1.42 -> -1.15 at step 20 (pre-asymptotic); half of q's gap is the exact q/k exchange |
| t5 encoder block eps along depth (9 cells) | L^-3/2, L^-1/2 | L^-1, L^0 | the L decoder cross-attentions add incoherently at step 0 only; trained slope reached at L >= 16 for wi, wo, final_norm, the rest pre-asymptotic |

The mechanism is the same everywhere: a gradient that is a sum of terms incoherent at init (score gradient through
unaligned o / v, a gain's sum over heads, a readout's small init, L readers of one output) becomes coherent after the
first steps. The engine's value keeps eps negligible later (Adam stays sign-like); the trained value makes eps dominate
the first steps. One referee (mamba) leaned to the engine's member for that reason.

**B3 — eps of a score-bias table shared by a stack's blocks misses the sum over the blocks (2 cells, t5; 1 medium,
1 low).** Relative-position bias eps along depth: engine L^-3/2 (encoder), L^-1 (decoder); measured -0.99 -> ~-0.7
(encoder) and -0.36 -> -0.06 +- 0.32 (decoder). The engine's exponents are rejected; the blind 0 is not established
(a bound for the encoder; the decoder fit cannot exclude -1/2). The same tables' eps along width (engine n^-1/2,
blind n^0; 2 cells) was not refereed: unjudged.

**G1 — exact width gauge, but the engine's member rescales a constant-initialised gain (47 cells, bert 19, t5 28).**
With a tied head the engine keeps the tied table (and in t5 the stream and its writers o / wo) at n^0 and moves the
head's width factor onto the norm before it (`head.norm.weight` init n^-1; `decoder.final_norm.weight` init n^-1/2);
the blind solver keeps the gain constant and scales the table (t5: the stream at n^-1/2). Same function: trajectories
equal to 2e-11 (bert) and 4e-16 (t5 at norm eps 0; 2e-7 .. 1e-6 at the source's 1e-6, the symmetry is broken at
relative order eps * n). Both referees noted the question ("a constant init keeps that init") admits only the blind
member. Not a function-space loss.

## Engine wins / equivalent

- vitmoe experts axis: eps experts^-1/2 for router, up, down (blind -1; medium): measured -0.46 .. -0.55 (large-batch
  check -0.50 .. -0.62), > 15 se from -1. Routing was unbalanced in the runs (~23% of 512 experts ever selected;
  ever-active rows alone give -0.28 .. -0.37), and 0 is defensible for a first-activation reading.
- nGPT step sizes along depth (7 cells): the two sides differ by the exact `param * (INIT / SCALE)` reparameterisation
  (trajectory difference 0.0). `attn.k.bias` (bert 6, vitmoe 9): the engine's zero-gradient declaration is confirmed
  (|grad| <= 1.2e-15 relative). t5 cross q/k init / lr / wd (6, no recorded verdict): the exact q/k exchange.

## Frontend and report findings (from freezing; not blind cells)

Crashes instead of refusals:
- F2 (t5) `AttributeError: 'NoneType' object has no attribute 'producer'` in `frontend.start_stream`: a stack-level
  position bias added to scores before the residual add is taken as the stack's stream.
- F3 (mamba) `duplicate tensor 'mul_1_copies_source'`: a product whose two operands both broadcast.
- F4 (mamba) a depthwise `nn.Conv1d` on a transposed token-layout tensor fails the graph check (channels order).
- F5 (neox) NeoX's interleaved fused QKV (`view(B, T, heads, 3 * head_dim)`, `split`) fails the graph check with a
  shape error. The blocked fused layout traces but gets one rule for all three slices (the v slice takes q/k's rule;
  table kept in `P420_neox/fused_qkv_run/`; not blind-tested).
- F6 (neox, mamba) `derivation.undetermined()` raises `cannot capture final desiderata: variables absent from solver
  call`; (nGPT probe) `torch.lerp` with einsum attention crashes the frontend's fake-tensor run.

Refusals that block a named architecture:
- F1 SOAP's declared spread is refused at any step with more than one token (`rank="one"` against the traced count;
  `rank="auto"` then says spreads are read only at rank one).
- F7 no plain-torch causal mask on explicit scores (`masked_fill`, `torch.where` unsupported; additive tables refused),
  so soft-capped attention cannot be masked (gemma froze unmasked) and T5 had to go through SDPA; a mask built from
  shapes inside a block fails the per-block trace.
- F8 `validate.module_conformance` refuses the post-norm BERT (`UnsupportedMeasurementError`).
- F9 a plain-torch nGPT traces but its derivation is infeasible (no route to the normalised-residual primitive);
  Gemma 2's post-branch norms are infeasible along depth (probably correct: a unit-gain norm on each branch).
- F10 smaller: a learned position table indexed from a buffer is read as a score-bias table (bert); cached RoPE
  tables with a growing head dim and `ROTARY_PCT = 1` are refused; per-expert biases are refused; mamba's `A_log`
  init, `exp(dt * A)`, a bounded tensor after `expand`, tensor exponents and tensor division are refused (mamba froze
  with A fixed at -1).

Engine-reported: vitmoe's router init is held at n^-1 and not maximal (coupled fixed point diverges on joint width x
experts rays). Unit gauge: `o`'s O(1) unit constant drifts per layer and with depth by up to ~6%.

## Limits of this wave

- Eleven of the twelve blind solvers derived on paper (only t5's ran a numerical check); agreement of two derivations
  is not a measurement, hence the two audits. The other ten cases' agreed cells are unaudited.
- Most B2 verdicts are medium confidence and several measurements are pre-asymptotic; referees fixed the undisputed
  parameters from their own derivation, and the SOAP referee's main run used base std 1/sqrt(32), not the source's.
- The eps criterion in the blind prompt did not say init or trained; the regime text favours trained, which is how
  11 cells came back "convention".
- nGPT is the zoo graph's answer; mamba is a reduction; gemma is unmasked and without sandwich norms.
- A usage limit interrupted the Lion auditor and the t5 round-1 referee (each resumed in its own session with a
  neutral message) and three in-repo runners. neox's four B2 cells were never refereed (classed by gemma's verdict).
- The earlier waves' pipeline (`results/blind/pipeline`, P155-P320) is not in the repository; this pipeline was
  rebuilt from `docs/findings_log.md`.
