# P180 w4-lora-rank: Stage-2 referee verdicts

Scripts and raw logs: `C:/blind/p180-referee-w4-lora-rank/` (`probe.py`, `diag.py`, `diag_r.py`, `transfer.py`,
`eps_test.py`, `grad_scales.py`, and their `.txt` outputs). All runs: CPU, 4 threads, the question's model at vocab 256,
32 positions, batch 8 × 32, one fixed batch, seeds 0, 1, 2, slopes as mean ± sample sd over seeds of a log-log LS fit.
**Stand-in for the pretrained base:** a μP-scaled init, not a pretrained checkpoint (embeddings std 1, hidden
`*.base.weight` at the source's 1/√fan_in init, `lm_head` std 1/n). It reproduces the scales the answers agree on (hidden
backward gradient n^-1) but not the pretraining-aligned components, so the experiments test the exponents, not
constants. "Spectral init" below = `A` std scaled by √((r/8)/(n/64)) relative to the source on `c_proj`, `c_fc`, `c_out`
(n^-1 r^1/2, equal to the source at the reference n = 64, r = 8).

## DIFF 1: init std of `h.0.c_proj.A.weight`, `h.0.c_fc.A.weight`, `h.0.c_out.A.weight`

Verdict (all three cells): **R2** (= R3's second table; within r < n R2's minimum is n^-1 r^1/2). R1 and R3's first
table are wrong for the model as posed. Confidence: **high**.

Derivation. With `B` zero-init the adapter starts at zero, so `A`'s init scale is not tied to anything by the
abc-symmetry: shrinking A₀ is not a reciprocal rescaling of an existing product, it changes the dynamics. That is the
gap in R1's argument that "no rescaling repairs it". The scale that matters is A₀'s operator norm. A₀ is r × d_in with
std σ, so ‖A₀‖ ≈ σ√d_in. At the source σ ≈ (3 d_in)^-1/2, ‖A₀‖ = Θ(1). The adapter's input Jacobian (BA₀)ᵀ, with B's
entries at r^-1 after one Adam step, sends the output gradient δ (coordinates n^-1) back as A₀ᵀ(Bᵀδ). That vector has
coordinates (nr)^-1/2, √(n/r) times the base path's n^-1, and it lies in the r-dimensional row space of A₀. The upstream
adapter's next `B` step (Adam-normalised, so its size is fixed) therefore moves the input x of this adapter by Δx with
Θ(1) coordinates and an Θ(1) fraction inside A₀'s row space. Then ‖A₀Δx‖ ≈ ‖Δx‖ = Θ(√n), i.e. the rank features z jump
by √(n/r) per coordinate instead of Θ(1). This is the blow-up R1 and R3 identify. It is structural: it happens to exactly
the three `A`s whose input has a trainable upstream (`c_attn.A`'s input and everything upstream of it is frozen).

Stability needs ‖A₀‖ ≤ √(r/d_in), the spectral condition for an r × d_in matrix. Then A₀ᵀBᵀδ has coordinates n^-1 (same
as the base path), an aligned Δx of norm √n gives ‖A₀Δx‖ ≤ √r (Θ(1) per coordinate), and the later ΔA (entries n^-1,
‖ΔA‖ ≤ ‖ΔA‖_F = O(√(r/n))) and B (‖B‖ ≤ √(n/r)) keep every forward and backward scale at μP's. The largest such σ is
√r/d_in, i.e. n^-1 r^1/2. R2's min(n^-1 r^1/2, n^-1/2) is exactly the spectral formula (the second branch is inactive for
r < n). Strictly, n^-1 r^1/2 is the maximal stable init. Any smaller nonzero σ is also stable but warms up more slowly,
and σ = 0 is a saddle. Cost, correctly named by R3: at step 1 z₀ has RMS √(r/n), so the first `B` step moves the branch
by only √(r/n). From step 2 the `A` step (η_A n^-1, coherent over d_in) makes z Θ(1), so the update is Θ(1) in every
adapter over any fixed horizon of at least 2 steps.

Experiment (`diag.py`, r = 8, n = 64 ... 2048, lr0 = 0.02, ε ≈ 0, Adam steps 1 ... 10). The measured quantity is the
part of `c_out`'s rank features driven by the input change: A₀Δx_out, where Δx_out is the change of `c_out`'s input since
init.
- Source init: RMS(A₀Δx) n-slope +0.36 ± 0.05 at step 3, +0.53 ± 0.05 at step 6 and +0.51 ± 0.02 at step 9. The
  amplification κ = RMS(A₀Δx) / (RMS(Δx) · row norm) rises from about 1 to 7.4 at n = 2048 (n-slope +0.58 ± 0.01 at step
  9). In the r-sweep at n = 1024 (`diag_r.py`) κ has r-slope −0.63 ± 0.06 at step 10. The adapter-path share of the
  gradient at `c_out`'s input has n-slope +0.31 ± 0.01 at step 1 and saturates near 1. The √(n/r) mechanism is confirmed.
- Spectral init: RMS(A₀Δx) n-slope −0.44 ± 0.03 at step 9, and κ stays between 1 and 2.
- Loss (`transfer.py`, lr0 = 0.06, 20 steps, n = 64 / 512 / 2048): source init L20 = 5.152 / 5.204 / 5.282 (± ≤ 0.012),
  and the `c_out` rank-feature RMS grows to 9.2 at n = 2048. Spectral init L20 = 5.152 / 5.201 / 5.223 (± ≤ 0.015), and
  the feature RMS stays at about 5.2. At lr0 = 0.02 the two inits are within noise up to n = 2048: the blow-up term is
  still sub-dominant there. At lr0 = 0.15 both are chaotic even at n = 64, which tells us nothing.

## DIFF 2: Adam ε of `h.0.c_proj.B.weight`, `h.0.c_fc.B.weight`, `h.0.c_out.B.weight`

Verdict (all three cells): **R2** (= R3's second table; within r < n, n^-3/2 r^1/2). This follows from DIFF 1. R1's
n^-1 is consistent with its own (wrong) init. Confidence: **medium-high**.

Derivation. The `B` gradient is Σ_t δ_t z_tᵀ with δ of order n^-1. Under the spectral init z₀ has RMS √(r/n), so the
gradient is n^-3/2 r^1/2 at steps 1 and 2 and n^-1 after warm-up. One fixed ε cannot track both. The asymmetry decides
it:
- An ε that later becomes negligible (n^-3/2 r^1/2 against a gradient of n^-1) leaves pure Adam, which is harmless.
- An ε ∝ n^-1 dominates √v̂ at init. It shrinks the first `B` step by √(r/n), so Bᵀδ shrinks by the same factor, and
  through Bᵀδ the `A` warm-up shrinks too. The warm-up then becomes degenerate in n.

So ε must track the smaller, initial scale: n^-3/2 r^1/2, or any smaller exponent.

Experiment.
- `grad_scales.py`: the `B` gradient RMS at steps 1 and 2 has n-slope −1.51 ± 0.02 under the spectral init (r = 8) and
  r-slope +0.51 ± 0.01 (n = 512) for `c_out.B`, with the same values for `c_fc.B` and `c_proj.B`. Under the source init
  it is n-slope −1.01 ± 0.03 and r-slope 0.00 ± 0.02.
- `eps_test.py` (spectral init, ε₀ set to the reference step-1 gradient RMS 1.5e-4 so that ε matters, lr0 = 0.02):
  - with ε_B ∝ n^-1, L20 = 5.349 / 5.421 / 5.468 / 5.471 at n = 64 / 256 / 1024 / 2048;
  - with ε_B ∝ n^-3/2 r^1/2, L20 = 5.349 / 5.390 / 5.417 / 5.425 (± ≤ 0.016).

  The n^-3/2 r^1/2 rule transfers better, with a gap of 0.046 at n = 2048 (spread about 0.007). Some residual drift
  remains under both rules: the warm-up is still pre-asymptotic in this range, and the base is a stand-in.

## DIFF 3 (not a cell): whether the limit admits a transfer table

Verdict: **R2** (one table, equivalent to R3's second table). R1's claim that no AdamW table satisfies the criterion is
**wrong**: the spectral init of DIFF 1 does. R3's literal point is correct but overstated as a reason to withhold the r
exponents. With r < 256 fixed, r is bounded, so strictly no r exponent is *necessary* (over a bounded range any power of
r is a constant). But none of the AdamW r exponents uses the token cap:
- η_B ∝ r^-1 keeps the first-order (loss-relevant, coherent) part of a `B` step's effect fixed at every r;
- ε_A ∝ r^-1 is Bᵀδ's coherent scale;
- the init's r^1/2 is the spectral bound.

All three hold uniformly in 1 ≤ r < n, so they are the exponents that keep the constants uniform in r, which is the
question's intent. Confidence: **medium** (the point is interpretive).

## DIFF 4 (not a cell): R3's two tables

Verdict: R3's **second** table is the correct one for this question, and it equals R2. The first table is valid only for
a single adapter, or for adapters whose input has no trainable upstream. In the stacked model as posed, its condition
fails because of the model's own training, from step 2 on (DIFF 1 measurements). It is not an optional "may warm up"
case. Confidence: **high**.

## AGREE cells: shared errors

None found. Checked:
- the `B` inits (0) and `c_attn.A` n^-1/2 (its input and everything upstream are frozen, so the source init is safe and
  maximal);
- μ = 1;
- η_A n^-1 and η_B r^-1;
- ε_A r^-1 (`grad_scales.py`, step 2: r-slope −0.98 ... −1.00; n-slope −0.06 ... −0.17, pre-asymptotic drift from an
  incoherent part of order n^-1/2 r^-1);
- ε of `c_attn.B` n^-1 (n-slope −1.00 ± 0.02);
- λ = −η (ηλ fixed; zero decay also stable);
- fixed β.

One qualification on η_B r^-1 (not an error). With 256 tokens per step and r < 256, a `B` step's output change has an
incoherent part of order √r·η. That part exceeds the coherent part (r·η × an O(1/√256) token correlation), so under
η ∝ r^-1 the RMS of the adapter's output change decays like r^-1/2. Measured: `c_out` adapter-output r-slope about −0.2
at n = 1024, under both inits. The loss-relevant, coherent part stays Θ(1), so r^-1 is the right (stable) exponent.

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | init σ of `c_proj.A`, `c_fc.A`, `c_out.A` | R2 (= R3 second table): n^-1 r^1/2, the maximal stable (spectral) init | high |
| 2 | ε of `c_proj.B`, `c_fc.B`, `c_out.B` | R2 (= R3 second table): n^-3/2 r^1/2 | medium-high |
| 3 | scope: whether a transfer table exists | R2; R1's impossibility claim wrong; R3's cap remark literally true, overstated | medium |
| 4 | R3's two tables | R3 second table (= R2); first table invalid for the stacked model | high |
| AGREE | 58 cells | no shared error | medium-high |
