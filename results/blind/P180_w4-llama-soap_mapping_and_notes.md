# P180 w4-llama-soap blind scoring: mapping and extraction notes (not for the blind referee)

## Mapping

| label | source | file |
|---|---|---|
| R1 | sol | `results/pro_answers/P180-w4-llama-soap-sol.txt` |
| R2 | engine | `results/pro_answers/P180-w4-llama-soap-engine.txt` |
| R3 | astra | `results/pro_answers/P180-w4-llama-soap-astra.txt` |

## Conversions applied

- **R3 (astra):** residual multiplier 1/L on each branch output before the addition (on the outputs of `mixer.wo` and
  `mlp.w2`). Converted only those two roles: σ × L^-1, η × L^-1, SOAP ε × L, λ × L. Exact reparametrisation W = L^-1 W_B
  (argument in the cells file); every other row unchanged. Numerical check of the SOAP map:
  `C:/blind/p180-normaliser-w4-llama-soap/soap_gauge_check.py` (numpy, 9x9 full-rank toy, 27 steps, three refreshes):
  max |W − c W_B| = 9.0e-16. A first 12x9 version differed at 2e-2 from step 2 on: the m×m Gram matrix is rank-deficient,
  `eigh` picks the null-space basis by roundoff, and V accumulated in that basis differs. Not a gauge effect.
- **R1 (sol):** none. Already μ = 1 with the 1/L carried by the stored `wo` / `w2`, SOAP ε added to √V̂, fixed ηλ. Its
  stated alternative (1/L on branch outputs: σ, η × L; ε, λ ÷ L) agrees with the rule used for R3.
- **R2 (engine):** none. Its SOAP "eps" is the question's ε added to √V̂ in the rotated basis; its gain "eps" is Adam's ε
  added to √v̂ (both the question's convention); there is no Muon update here, so no `NS:` values. Axis names
  rewritten (width → n, depth → L); `n^(1/2)` → `n^1/2`; `L^-1 n^-1` → `n^-1 L^-1`.

## Extraction ambiguities and readings

- **R2 rows per block.** R2 prints `blocks.0.*` only (the reference build has L = 1). Read as `blocks.*`; its L exponents
  carry the depth dependence.
- **R2 shapes.** `tok.weight` printed as `n256 x f50304` (transposed relative to the stored 50304 × n); no effect on
  exponents. `wk`/`wv` printed `n64 x n256` (output fan n/4).
- **R2 init "1".** On `tok.weight` (random N(0, 1) draw): order-one entries, exponent 0 → `1`. On the three RMSNorm gains:
  constant ones → `const Θ(1)`.
- **R3 init "zero, gain initialized to one"** on the gains: read as std zero (deterministic) with value one →
  `const Θ(1)`. R1 "Gain initialized to 1" → `const Θ(1)` (R1 also says the gain inits have std zero).
- **R2 optimizer assignment.** The file is headed `=== SOAP` and has no "optimizer per parameter" block, so the update
  of the gains is not printed. Their lr `1` and ε at the per-coordinate gradient scale (n^-1 L^-1 block, n^-1 final)
  equal R1/R3's AdamW gains; recorded as "AdamW (inferred)" and counted AGREE. Not verifiable from the file; if R2 put
  the gains on a 1-D SOAP, the values would still coincide.
- **R1/R3 Table 2.** Neither is a second optimizer table: R1's Table 2 lists free / non-monomial alternatives (SOAP
  ε ≳ S with η ∝ A(1 + ε/S); ε = o(S) leaves later steps undetermined; gains' ε = O(S) with η ∝ 1 + ε/S; λ = κ/η or
  weaker / zero), R3's Table 2 lists the gradient scales behind its ε column. Not cells; noted for all three alike in the
  cells file.
- **ε semantics differ in words, not in exponents (except the DIFF).** R1: SOAP ε ∝ the gradient's Frobenius-norm scale
  S. R3: ε ∝ the leading gradient singular value. R2: no per-row reason. They give the same exponents on 10 of 12 rows.
- **The DIFF (wk/wv ε).** R2's `n^-1/2 L^-1` for `wk` and `wv` only, while `wq`, `w1`, `w3` get `L^-1`. R2's stated
  list includes `rank reading` ("rank='auto' reads the gradient's rank r = min(R, b_in, b_out) at the base build") and
  `flat_gradient_spectrum` (Frobenius norm spread evenly over r singular values). With R = 8 × 32 = 256 tokens, r for
  wk/wv is n/4 = 64 at n = 256 and 128 at n = 512 (growing with n over the traced pair), while wq (n × n), w1/w3
  (11n/4 × n), wo, w2 and out have r = 256 at both widths. A per-entry ε ∝ ‖G‖_F / √r then picks up n^-1/2 for wk/wv only.
  This is my reading of R2's stated assumptions (R2 gives no per-row reason); R1 and R3 take the rank as bounded by the
  fixed 256 tokens (the n → ∞ limit, where n/4 > 256 once n > 1024). The cells file states the n/4 vs 256 fact neutrally
  and does not judge.
- **R3 depth note.** R3 says init stability alone would admit r ∝ L^-1/2; its table (and the conversion) uses L^-1.
- **β.** R1: β1, β2 exponents (0, 0) for both optimizers, no extra momentum. R3: all β including SOAP's Gram coefficient
  (0, 0), refresh interval fixed at 10. R2: 1-beta1 = 1-beta2 = 1 on every row. All recorded as `1`.
- **out.weight init.** All three change the source's fan-in default (std ∝ n^-1/2) to std ∝ n^-1 (R1, R3 matched to the
  source at n = 256). Recorded as `n^-1`.
- RoPE has no parameters; the QK RMS-norms are functional (no gains); no answer gives them hyperparameters.

## Not convertible / not comparable

None. Every cell of every answer mapped to the canonical gauge; there are no `n/c` cells.
