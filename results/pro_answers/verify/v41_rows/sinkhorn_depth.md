# DeepSeek-V4.1 depth rows `grad sinkhorn_2`, `grad sinkhorn_3`

Engine `origin/cl-train-v43` + release checks (8f5b5de). Release model at CPU sizes, init gradient reading, shipped path
(`release("deepseek_v41", cpu=True)`, `validate._initialised`, `_ModuleRecorder`). 16 seeds at depths 2..32, 4 at 64.

## Verdict

Both rows: **(a) engine bug of the second kind**: an exponent that is only a derived upper bound is asserted two-sided.
The mechanism is **(d)**: `COEFFICIENT_GRADIENT_INDEPENDENCE` fails for a mixing over near-copy streams.
Not (c): the pooled statistic and the typical layer have the same exponent. Not (b): no crossover of exponents.

| quantity | engine | true (derived below) | measured, depths 4..32, 16 seeds |
|---|---|---|---|
| dL/dB, bulk block (all four hyper-connections) | L^0 | L^-1/2 | −0.44 .. −0.47, se 0.02 (middle block) |
| dL/dB, pooled over blocks (the check's row) | L^0 | L^-1/2 (1 + O(1/L)) | −0.49 .. −0.51, se 0.02 |
| dL/dB, last decoder block | L^0 | L^-1 | −0.98, −0.98, se 0.025 |
| dL/dB, last encoder block | L^0 | L^-1/2 (no boundary: the decoder follows) | −0.51, −0.50, se 0.02 |
| write alignment w (below) | L^-1 (`grad` of the write) | L^-1 | −0.98 .. −1.07, se 0.02–0.03 |

The encoder rows measure the same and pass only because the engine marks them `upper`.

## Derivation

Sublayer l is the engine's `hyper_residual`: X' = BᵀX + c ⊗ F (the L^-1 sits on the branch F). G = dL/dB,
G_jk = ⟨X_j, g'_k⟩ per position, g' = dL/dX'.

| step | statement | status |
|---|---|---|
| 1 | ⟨B, G⟩ = ⟨X', g'⟩ − w, with w = ⟨c ⊗ F, g'⟩ = Σ_k c_k dL/dc_k | exact (bilinear) |
| 2 | Every later reader of the stream is degree 0 in it per position (gates and branch read the RMS-normalised stream; `Collapse` feeds an RMSNorm), except the next sublayer's mixed term. So ⟨X'_l, g'_l⟩ = ⟨X'_{l+1}, g'_{l+1}⟩ − w_{l+1}, and it is 0 after the last sublayer. Hence ⟨B_l, G_l⟩ = −Σ_{l' ≥ l} w_l' over every sublayer from l to the loss (an encoder sublayer: every decoder sublayer too) | exact; measured residual ≤ 2e-10 relative |
| 3 | Streams and cotangents are near-copies (deviation / stream ≤ 8e-4), so G = Ḡ 11ᵀ (share ≥ 0.99998), B = 11ᵀ/n and Ḡ_l = −(1/n) Σ_{l' ≥ l} w_l'. The engine derives the same deviation for both stacks: `deviation[enc.stream] = deviation[dec.stream] = L^-1 n^-1/2` at init | measured; engine agrees |
| 4 | At init each branch ends in a fresh zero-mean weight, so the w_l' are uncorrelated: E Ḡ_l² = n^-2 Σ_{l' ≥ l} E w_l'². w = Θ(L^-1) is the engine's own write gradient (`grad[mul_k] = L^-1`, forward 1). With N_l later sublayers, Ḡ_l = Θ(√N_l / L) | ms(Σ w) / Σ ms(w) = 0.80 (encoder), 0.94 (decoder) at L=2 → 0.95, 0.98 at L=32 |
| 5 | Bulk: N_l ~ L, so L^-1/2. Last Θ(1) decoder blocks: L^-1. Encoder: N_l ≥ 2L everywhere. Pooled (`validate._rms` over blocks): mean_b N_b / L² = L^-1 (1 + O(1/L)), the bulk exponent | — |

**Where the engine parts ways.** `HyperResidual.rule_set.backward[1]` reads G by
`COEFFICIENT_GRADIENT(grad, count, mean=stream+common, noise=stream)` under `COEFFICIENT_GRADIENT_INDEPENDENCE`: a CLT
sum of g' against X as if independent, L^0. Step 2 says g' is orthogonal to the stream up to the later writes.
The claim's `unattained` text already records this for copies ("measured absent, L^-1/2 below ... Not derived").

**Why only the decoder is asserted.** `HyperResidual.unattained_inputs` cuts the mixing edge only where
`copies.exact_axes(graph)[op.attrs["stream"]]` holds the stream axis: the stream *starts* as an exact broadcast.
`enc.stream` does. `dec.stream` starts at the encoder's output, whose writes differ per stream, so its edge stays
attained, `solve._attained_by_order` finds an "attained path", and `bounds._gradients` gives no bound. That path is not
real: it is the same unattained reading.

**Not the cause, not needed:** `mhc_eps.md` W1 (Sinkhorn ε channel rate), W2 (doubly-centred reading), `sinkhorn.md`
build order. They concern the part of G that survives Sinkhorn's Jacobian (⟨dev_j, c_k⟩, the `base_res` / `alpha_res`
gradient and its ε). These rows are the Sinkhorn *output's* gradient, the doubly-constant part ⟨m, ḡ⟩ that Sinkhorn then
annihilates. Here the bulk is the larger side (L^-1/2) and the boundary the smaller (L^-1), the reverse of `base_res`.

## Sweeps

Per-block profile: `block_profile.py` (raw: `data/profile_s0-3.pkl` depths 2..64, `data/profile_s4-15.pkl` depths
2..32; tables: `data/profile_tables.txt`). Its pooled value equals the check's row exactly (seeds 0–2, depths 2, 4,
8, against `depth_rows.py`'s `data/depth_3seeds.pkl`).

Pooled row by window (`validate.fit`'s estimator):

| window | seeds | sinkhorn | sinkhorn_1 | sinkhorn_2 | sinkhorn_3 |
|---|---|---|---|---|---|
| 2..8 (the check's) | 16 | −0.40 ± 0.04 | −0.38 ± 0.04 | −0.44 ± 0.04 | −0.42 ± 0.04 |
| 4..32 | 16 | −0.50 ± 0.02 | −0.49 ± 0.02 | −0.51 ± 0.02 | −0.50 ± 0.02 |
| 8..32 | 16 | −0.52 ± 0.04 | −0.52 ± 0.04 | −0.53 ± 0.04 | −0.52 ± 0.04 |
| 8..64 | 4 | −0.46 ± 0.02 | −0.46 ± 0.02 | −0.46 ± 0.02 | −0.45 ± 0.02 |

- The 3-seed −0.27 against the listed −0.45 (48 seeds) is seed spread: a seed's slope has sd 0.17, so 3 seeds have a
  true se of 0.10 (their own 2-dof se read 0.033). 16 seeds give −0.44 / −0.42, the listed values.
- At 2..8 the slope is shallower than −1/2: the w_l' are weakly anti-correlated at small L (step 4's ratio).

**Null and detector** (`null_walk.py`, `data/null_tables.txt`). The law's own model (step 4: independent Gaussian w
per sublayer, sizes s_kind / L²) through the same estimator. Constants and spread read on seeds 0–3 at depths 32, 64;
tested on the held-out seeds 4–15.

| statistic, depths 4..32, 12 held-out seeds | measured ± se | null mean ± sd | wrong predictions, t |
|---|---|---|---|
| sinkhorn_2 pooled | −0.503 ± 0.026 | −0.541 ± 0.049 | L^0: −19.7; L^-1: +19.5 |
| sinkhorn_3 pooled | −0.489 ± 0.025 | −0.531 ± 0.049 | L^0: −19.9; L^-1: +20.8 |
| sinkhorn_2 middle block | −0.444 ± 0.024 | −0.497 ± 0.053 | L^0: −18.3; L^-1: +22.9 |
| sinkhorn_3 middle block | −0.429 ± 0.023 | −0.482 ± 0.053 | L^0: −18.4; L^-1: +24.4 |
| sinkhorn_2 last block | −0.975 ± 0.034 | −0.997 ± 0.051 | L^0: −28.9; L^-1/2: −14.1 |
| sinkhorn_3 last block | −0.968 ± 0.035 | −0.996 ± 0.051 | L^0: −27.7; L^-1/2: −13.4 |
| sinkhorn (encoder) pooled | −0.481 ± 0.024 | −0.513 ± 0.049 | L^0: −20.0; L^-1: +21.5 |

Every measured value lies within one null sd of the null mean (z ≤ 0.9), on the shallow side throughout
(+0.02 .. +0.05).
At 2..8 the law's null is −0.60 / −0.58 ± 0.07 against −0.49 / −0.46 ± 0.05 measured (z +1.3).

## Fix

**1. Minimal (prototyped, commit 8243fa1).** The bound must follow the streams, not the stream's start.
- `copies.descend_from_copies(graph, t, position)` (new): exact copies in the first block, or on the axis' copy flow
  as a derived tensor with no graph input on it (`copies.flows`, `Flow.derived`, `copies.inputs`).
- `HyperResidual.unattained_inputs`: `{1}` where the stream start descends from copies.
- It is structural and conservative: a flow with a Θ(1) per-copy parameter is also marked. The scale-level criterion
  (the stream's deviation along its axis below its scale, `Derivation.deviation`) belongs in `_attained_by_order`,
  which already reads the evaluated scales; not prototyped.
- Also to do: rewrite `COEFFICIENT_GRADIENT.unattained` (steps 1–4 replace "Not derived") and regenerate the claims;
  remove the two rows from `tests/known_misses.py` (`test_release_checks` fails on a closed row).

Effect on the V4.1 release derivation (`prototype_rows.py`, `data/prototype_rows.txt`): `unattained_grads` gains
`sinkhorn_2`, `sinkhorn_3`; the two rows become `bound upper`; rules, parameter gradients and ε, `grad`, `delta`,
`attained_delta` and `stated` are unchanged (the mixing parameters were already weak in both stacks).

Tests (prototype): `test_a_multi_stream_mixing_s_own_gradient_is_bounded_in_every_stack_that_descends_from_copies`
replaces the monkeypatched `..._is_attained_off_copies`: two stacks on copies are both cut and bounded `upper` along
depth, a per-stream graph input is not. It fails on the unpatched engine.

```
tests/test_conformance.py -k multi_stream_mixing        2 passed, 471 deselected in 5.91s
  (same tests, unpatched engine)                        1 failed, 1 passed, 471 deselected in 2.98s
tests/test_streammix.py tests/test_mhc_depth.py tests/test_hyper_depth_tied.py tests/test_mhc_grown_coherence.py
tests/test_copies.py tests/test_claims_streammix.py -n 2
                                                        1 failed, 371 passed in 188.33s (0:03:08)
tests/test_copy_sum.py tests/test_stream_fixed_point.py -n 2
                                                        93 passed, 1 warning in 61.36s (0:01:01)
```
The failure is `test_depth_transferred_eps_keeps_the_exact_column_reading_of_the_mixing_gradient[False-optimizer1]`,
which fails on 8f5b5de too (`1 failed, 3 passed, 84 deselected in 21.29s`): `mhc_eps.md` item (a).

**2. Derive the exponent (not prototyped).** A claim for steps 1–2 (algebra, Lean-easy) and a rule term in
`HyperResidual.copy_backward`: on near-copies the mixing's gradient is max(its source-centred part, already `cen[1]`;
the write's gradient times the write, summed over the stream's later blocks). The sum is orthogonal at init
(as `HYPER_DEPTH_BOUND` reads the writes) and coherent in training: L^-1/2 at init, L^0 in training (today's value).
Step 2's premise (every reader scale-free) must be read from structure (`Primitive.rescaling`), never from names.
Gate: the middle block and the last block of the last stack against the derivation's two exponents, on the shipped
path, with the L^0 and L^-1 readings as the detector. The check's 2..8 window is too shallow for a two-sided −1/2.

## Unverified or approximate

- Training-scale reading (coherent w, L^0): not measured.
- Width axis: not examined.
- Step 4's independence is leading order; the +0.02 .. +0.05 offset from the null is its finite-depth residue.
- Depth 64 has 4 seeds; its L² ms(w) reads 35% above depths 2..32 (16 seeds), seed noise or drift undecided.
- Step 2's premise is checked numerically on this model only, not derived by the engine nor formalised.
- Not run: the full suite, the behaviour goldens, `test_release_checks` (the rows' `upper` is shown on the 3-seed data
  only), `test_first_step_mhc` (a first run including it was stopped at its 10-minute limit without output).
