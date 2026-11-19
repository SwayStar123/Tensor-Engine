# What selects the depth exponent α: the executed check (pre-registered)

Pre-registered in `PREREGISTRATION.md` (`289a623`, pushed before any measurement run). The runs used the engine at
`fa4cb66`. The default coefficients are unchanged since (the review's fixes touch only β > 0 readings). After the
pre-registration, three harness changes were made, none of them to a criterion:
- the analysis loads `branch_depth_exponent`'s fit by path (module name clash);
- 3 workers, with mHC L = 64 two at a time (two such runs were killed by the host's memory limit and rerun whole);
- a selector cell with fewer than 3 complete depths is reported as incomplete.

66 runs (seeds 50–52), all complete, ≈ 7 CPU-hours. Reproduce: `scan.py OUT`, then `analyze.py OUT --raw`.

## The derivation

- A stream's per-step change is the sum of its L blocks' changes Δ_b. Each keeps a common share ρ, with
  ρ² = Σ_{b≠c} ⟨Δ_b, Δ_c⟩ / Σ_{b≠c} |Δ_b| |Δ_c|.
- So |Σ_b Δ_b|² ≈ c² (ρ² L² + (1 − ρ²) L), and keeping the stream within its start gives
  c ∝ (ρ² L² + (1 − ρ²) L)^-1/2 (`rules.sum_gains`, K_eff = 1 / ρ²).
- **The selector is the depth exponent β of the common share**, ρ² ∝ L^-β. The per-block change, wo / w2 init and lr
  together, is then L^-(1 − β/2). β = 0 is α = 1 (CompleteP, the engine's default); β = 1 is the incoherent end, L^-1/2.
- **At a fixed ρ there is a crossover**, at L* = (1 − ρ²) / ρ². Below it the sum is incoherent and the local exponent
  nears ½; above it, 1. A finite-depth departure from −1 with ρ flat in L is a base-constant effect, not a different
  exponent.
- **Correction to the pre-registration.** It calls β = 1 "Depth-μP's exponent". That is wrong.
  - Depth-μP's α = ½ is the residual multiplier, with per-block updates Θ(1/L) that are "highly correlated"
    (`docs/papers/tp6.md`, [main:98]). That is β = 0, with the branch's init and inner lr split differently.
  - Both CompleteP and Depth-μP rest on β = 0.
  - β > 0 is the case neither paper covers: blocks whose changes share less than a Θ(1) common part.

The engine states the selector: `Assumptions.depth_coherence`, default aligned (β = 0), read by every channel the
blocks' updates build (own, rotated, grown-map, deviation) and by the gradients their transposed grown maps carry back.

## P1: the selector

| model | end of training | 50 % | one step at 50 % |
|---|---|---|---|
| pre-norm (L 4–64) | β̂ = **+0.235 ± 0.015**: fails, α_∞ = 0.88 | +0.174 ± 0.027: fails | −0.044 ± 0.136: holds |
| AttnRes (L 4–32) | β̂ = **+0.053 ± 0.047**: holds | +0.081 ± 0.023: fails | +0.081 ± 0.123: holds |
| mHC (L 4–64) | β̂ = **−0.396 ± 0.137**: fails, common share grows, α_∞ = 1 | −0.168 ± 0.068 | −0.384 ± 0.085 |

Seed-mean ρ² at the end of training, at L = 4, 8, 16, 32, 64:

| model | L = 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| pre-norm | 0.102 | 0.078 | 0.059 | 0.059 | 0.052 |
| AttnRes | 0.138 | 0.108 | 0.128 | 0.115 | (not run) |
| mHC (2L sublayers' branch outputs) | 0.050 | 0.132 | 0.153 | 0.149 | 0.165 |

- **The common share is small, ρ² ≈ 0.05–0.17, on all three models.** That puts the crossover at L* ≈ 6–18, inside
  the L = 4…32 range every earlier study measured.
- **Pre-norm.** Its accumulated changes' common share falls slowly, so the primary selector fails. The asymptotic
  member is α ≈ 0.88: a direction, not a size, that challenges the default. Over a single step it is flat
  (β̂ ≈ 0, wide SE).
- **AttnRes.** Flat (holds).
- **mHC.** Its branch outputs' common share grows with depth (β̂ < 0), which reads as the coherent end. The
  departure there is not from incoherence.

## P2: pre-norm's optimum, L = 32 → 64

- **Measured shift:** +0.68 ± 0.97 (per-seed vertices −0.44 → −0.12, −0.52 → +2.00 concave, −0.03 → −0.83). The
  seed-mean curves give −0.25 → −0.10.
- **Predicted:** −log2(R(64) / R(32)) = +0.23 ± 0.02. It agrees, at 0.5 SE.
- The SE is 4× the gap between the alternatives (0 for the α = 1 asymptote, +0.17 for the constant −0.83), so P2 has
  no power to separate them, as the pre-registration disclosed. The L = 64 seed-mean surface is flat within ≈ 0.025 nats over
  k = −1…+1.

## The crossover reading against the measured exponents (post hoc, not pre-registered)

The measured ρ²(L) gives c(L) ∝ (ρ² K² + (1 − ρ²) K)^-1/2, with K blocks (mHC: 2L sublayers). Its slope over
L = 4…32 is the exponent the crossover predicts. No loss value enters it.

| model | predicted from ρ² | measured branch-output exponent (earlier studies) |
|---|---|---|
| pre-norm | **−0.68** | −0.66 ± 0.12 / −0.83 ± 0.18 (val), −0.95 ± 0.17 / −1.12 ± 0.21 (test) |
| AttnRes | **−0.79** | −0.74 ± 0.06, −0.67 ± 0.15 |
| mHC | −0.99 | −0.09 ± 0.21 (no verdict: flat L = 4 surface, learned write gate) |

- **Pre-norm and AttnRes.** The departure from −1 has the size the measured common share predicts at these depths.
- **mHC.** Its departure is not this mechanism. The pre-registration disclosed that the write gate C and the stream
  mixing sit between the branch output and the stream. `mhc_transfer` measured the gate shrinking with depth.

## What this establishes

- **The engine's α = 1 rests on a stated, measurable assumption.** The blocks' changes must keep a Θ(1) common share
  along depth.
- **On these models the common share is small (ρ² ≲ 0.17).** The optimum's exponent at L ≤ 32 follows the
  crossover. The exponent is not wrong asymptotically: AttnRes is flat, mHC grows, and pre-norm's single-step share
  is flat.
- **Pre-norm's accumulated share falls weakly (β ≈ 0.24).** This is the one measurement that, if it persists,
  selects α ≈ 0.88 rather than 1.
- **Still open:**
  - deriving ρ (an O(1) constant, which the theory leaves undetermined);
  - whether pre-norm's weak fall persists past L = 64;
  - mHC's departure (write gate and mixing).

## Width addendum (`PREREGISTRATION_WIDTH.md`, pre-registered, 24 more runs)

The P134 referee's discriminator, sized to this VM: pre-norm probes at widths 32 and 128, L = 4…32, seeds 50–52.
The runs used the engine at `e60c4e1`, whose pre-norm coefficients are unchanged.

| width | ρ² at L = 4, 8, 16, 32 | crossover exponent (L = 4…32) |
|---|---|---|
| 32 | 0.045, 0.048, 0.049, 0.044 | −0.68 |
| 64 | 0.102, 0.078, 0.059, 0.059 | −0.68 |
| 128 | 0.171, 0.111, 0.097, 0.084 | −0.71 |

- **W1 (ρ² rises with width): passes.** log2 ρ²(64) / ρ²(32) = +0.73 ± 0.18, log2 ρ²(128) / ρ²(64) = +0.62 ± 0.05,
  32 → 128 +1.34 ± 0.21. The blocks' common share grows by about 1.6× per width doubling, so ρ is a property of the
  run, not of the depth law. The engine therefore takes ρ as a premise stated on the target run (`run depth
  coherence`), never as a base constant.
- **W2 (D = e(128) − e(32) < 0): passes, but small.** D = −0.032 ± 0.006. The wider model's larger ρ is partly undone
  by its steeper fall of ρ² along depth at width 128.
- **The loss-scan form of the discriminator is not run.** That is the measured exponent at two widths, which the
  referee prices at ≈ 25 CPU-hours per width row.
- **Control C.** Zero-query AttnRes and pre-norm agree to round-off: logits 2.6e-15 / 2.3e-14, shared gradients
  8.0e-15 / 7.3e-14 at L = 4 / 16. Every query except block 0's single-source one gets a gradient. The check ran once
  before the addendum was written; the addendum discloses it.

## Corrections to this study's notation

- The study's ρ² is the referee's ρ, the mean pairwise correlation of the blocks' changes. It is not a squared share.
  So the crossover is L* = (1 − ρ²) / ρ² in this report's symbols. The numbers are unchanged.
- The engine now ships the finite-depth law, not an exponent selector (`depth_law`; see the findings entry).
- This study's ρ² is measured on cumulative, untransported block-output changes. The law's ρ is the Gram-ratio
  write coherence at the tuning horizon (refereed P134c; per-step ρ, 0.28–0.43 on pre-norm Adam in PR #349, is a third
  quantity). They are not interchangeable.

## Raw: `analyze.py OUT --raw`

```
### P1: the selector (beta-hat: depth slope of log2 1 / rho^2; engine default needs 0)

prenorm cumulative @1.0: beta +0.235 +- 0.015 -> fails; alpha_inf 0.88. L=4: rho2 0.102 R 0.632  L=8: rho2 0.078 R 0.464  L=16: rho2 0.059 R 0.360  L=32: rho2 0.059 R 0.317  L=64: rho2 0.052 R 0.271
prenorm cumulative @0.5: beta +0.174 +- 0.027 -> fails; alpha_inf 0.91. L=4: rho2 0.140 R 0.690  L=8: rho2 0.113 R 0.514  L=16: rho2 0.103 R 0.422  L=32: rho2 0.094 R 0.374  L=64: rho2 0.084 R 0.332
prenorm step @step at 0.5: beta -0.044 +- 0.136 -> holds (0 within 2 SE); alpha_inf 1.00. L=4: rho2 0.088 R 0.588  L=8: rho2 0.111 R 0.488  L=16: rho2 0.081 R 0.378  L=32: rho2 0.097 R 0.359  L=64: rho2 0.087 R 0.320
attnres cumulative @1.0: beta +0.053 +- 0.047 -> holds (0 within 2 SE); alpha_inf 0.97. L=4: rho2 0.138 R 0.597  L=8: rho2 0.108 R 0.473  L=16: rho2 0.128 R 0.430  L=32: rho2 0.115 R 0.380
attnres cumulative @0.5: beta +0.081 +- 0.023 -> fails; alpha_inf 0.96. L=4: rho2 0.188 R 0.628  L=8: rho2 0.151 R 0.511  L=16: rho2 0.175 R 0.478  L=32: rho2 0.149 R 0.420
attnres step @step at 0.5: beta +0.081 +- 0.123 -> holds (0 within 2 SE); alpha_inf 0.96. L=4: rho2 0.168 R 0.639  L=8: rho2 0.142 R 0.516  L=16: rho2 0.131 R 0.438  L=32: rho2 0.127 R 0.397
mhc cumulative @1.0: beta -0.396 +- 0.137 -> fails; alpha_inf 1.00. L=4: rho2 0.050 R 0.580  L=8: rho2 0.132 R 0.482  L=16: rho2 0.153 R 0.441  L=32: rho2 0.149 R 0.413  L=64: rho2 0.165 R 0.419
mhc cumulative @0.5: beta -0.168 +- 0.068 -> fails; alpha_inf 1.00. L=4: rho2 0.119 R 0.658  L=8: rho2 0.206 R 0.566  L=16: rho2 0.228 R 0.522  L=32: rho2 0.202 R 0.474  L=64: rho2 0.212 R 0.472
mhc step @step at 0.5: beta -0.384 +- 0.085 -> fails; alpha_inf 1.00. L=4: rho2 0.078 R 0.546  L=8: rho2 0.055 R 0.398  L=16: rho2 0.126 R 0.399  L=32: rho2 0.115 R 0.362  L=64: rho2 0.148 R 0.396

### P2: pre-norm optimum shift L = 32 -> 64

seed 50: k* -0.44 -> -0.12
seed 51: k* -0.52 -> +2.00 concave
seed 52: k* -0.03 -> -0.83
seed-mean curves: k* -0.25 -> -0.10
measured shift +0.682 +- 0.974; predicted -log2 R64/R32 +0.228 +- 0.022: agree (+0.5 SE)
  vs engine alpha = 1 (+0.00): +0.7 SE
  vs constant -0.83 (attnres_depth_rule) (+0.17): +0.5 SE

### W: width contrast (pre-norm, end of training, L = 4...32)

width 32: rho2 L=4: 0.045  L=8: 0.048  L=16: 0.049  L=32: 0.044; crossover exponent -0.68
width 64: rho2 L=4: 0.102  L=8: 0.078  L=16: 0.059  L=32: 0.059; crossover exponent -0.68
width 128: rho2 L=4: 0.171  L=8: 0.111  L=16: 0.097  L=32: 0.084; crossover exponent -0.71
W1 log2 rho2(64) / rho2(32): +0.725 +- 0.183 -> rises
W1 log2 rho2(128) / rho2(64): +0.617 +- 0.048 -> rises
W1 log2 rho2(128) / rho2(32): +1.342 +- 0.211 -> rises
W2 D = e(128) - e(32): -0.032 +- 0.006 -> D < 0

### raw

attnres w=64 L=4 k=+4 seed=50 val=2.0050 test=1.9479 R=0.595 rho2=0.134 52.3s
attnres w=64 L=4 k=+4 seed=51 val=2.0329 test=1.9692 R=0.604 rho2=0.151 50.9s
attnres w=64 L=4 k=+4 seed=52 val=2.0755 test=2.0158 R=0.590 rho2=0.129 51.9s
attnres w=64 L=8 k=+5 seed=50 val=1.9499 test=1.8853 R=0.488 rho2=0.128 146.4s
attnres w=64 L=8 k=+5 seed=51 val=1.8603 test=1.7910 R=0.464 rho2=0.097 128.1s
attnres w=64 L=8 k=+5 seed=52 val=1.8938 test=1.8254 R=0.468 rho2=0.098 122.2s
attnres w=64 L=16 k=+4 seed=50 val=1.8208 test=1.7528 R=0.444 rho2=0.142 373.6s
attnres w=64 L=16 k=+4 seed=51 val=1.7758 test=1.6999 R=0.419 rho2=0.118 533.3s
attnres w=64 L=16 k=+4 seed=52 val=1.8450 test=1.7753 R=0.428 rho2=0.124 349.5s
attnres w=64 L=32 k=+5 seed=50 val=1.7889 test=1.7244 R=0.398 rho2=0.130 1146.8s
attnres w=64 L=32 k=+5 seed=51 val=1.7703 test=1.6941 R=0.359 rho2=0.101 1152.4s
attnres w=64 L=32 k=+5 seed=52 val=1.7807 test=1.7134 R=0.381 rho2=0.115 1145.6s
mhc w=64 L=4 k=-1 seed=50 val=2.3418 test=2.2957 R=0.567 rho2=0.031 84.1s
mhc w=64 L=4 k=-1 seed=51 val=2.3631 test=2.3230 R=0.598 rho2=0.086 86.1s
mhc w=64 L=4 k=-1 seed=52 val=2.3458 test=2.2872 R=0.574 rho2=0.033 81.6s
mhc w=64 L=8 k=-1 seed=50 val=2.3538 test=2.3042 R=0.504 rho2=0.149 163.0s
mhc w=64 L=8 k=-1 seed=51 val=2.2378 test=2.1853 R=0.506 rho2=0.157 162.0s
mhc w=64 L=8 k=-1 seed=52 val=2.2820 test=2.2383 R=0.434 rho2=0.091 161.9s
mhc w=64 L=16 k=+0 seed=50 val=2.2317 test=2.1824 R=0.456 rho2=0.171 341.8s
mhc w=64 L=16 k=+0 seed=51 val=2.2272 test=2.1764 R=0.437 rho2=0.150 341.8s
mhc w=64 L=16 k=+0 seed=52 val=2.2048 test=2.1550 R=0.430 rho2=0.138 322.9s
mhc w=64 L=32 k=+1 seed=50 val=2.1609 test=2.1135 R=0.409 rho2=0.147 984.7s
mhc w=64 L=32 k=+1 seed=51 val=2.1241 test=2.0761 R=0.431 rho2=0.163 809.6s
mhc w=64 L=32 k=+1 seed=52 val=2.1869 test=2.1283 R=0.400 rho2=0.138 662.6s
mhc w=64 L=64 k=+1 seed=50 val=2.0909 test=2.0356 R=0.443 rho2=0.185 1380.9s
mhc w=64 L=64 k=+1 seed=51 val=2.1034 test=2.0511 R=0.377 rho2=0.129 1388.3s
mhc w=64 L=64 k=+1 seed=52 val=2.1610 test=2.1127 R=0.437 rho2=0.182 1393.3s
prenorm w=32 L=4 k=-1 seed=50 val=2.1555 test=2.0978 R=0.570 rho2=0.074 17.7s
prenorm w=32 L=4 k=-1 seed=51 val=2.2705 test=2.2242 R=0.604 rho2=0.046 22.9s
prenorm w=32 L=4 k=-1 seed=52 val=2.2083 test=2.1501 R=0.585 rho2=0.015 23.4s
prenorm w=32 L=8 k=-1 seed=50 val=2.1081 test=2.0429 R=0.412 rho2=0.036 73.0s
prenorm w=32 L=8 k=-1 seed=51 val=2.0701 test=2.0064 R=0.423 rho2=0.056 64.5s
prenorm w=32 L=8 k=-1 seed=52 val=2.0829 test=2.0349 R=0.440 rho2=0.051 72.5s
prenorm w=32 L=16 k=-1 seed=50 val=2.0086 test=1.9389 R=0.360 rho2=0.065 107.9s
prenorm w=32 L=16 k=-1 seed=51 val=2.0228 test=1.9413 R=0.328 rho2=0.037 100.0s
prenorm w=32 L=16 k=-1 seed=52 val=2.0189 test=1.9559 R=0.330 rho2=0.044 99.3s
prenorm w=32 L=32 k=+0 seed=50 val=1.9581 test=1.8830 R=0.287 rho2=0.047 134.7s
prenorm w=32 L=32 k=+0 seed=51 val=1.9778 test=1.9075 R=0.286 rho2=0.040 142.0s
prenorm w=32 L=32 k=+0 seed=52 val=1.9429 test=1.8784 R=0.293 rho2=0.046 213.9s
prenorm w=64 L=4 k=-1 seed=50 val=2.0195 test=1.9525 R=0.608 rho2=0.110 32.0s
prenorm w=64 L=4 k=-1 seed=51 val=1.9723 test=1.8916 R=0.611 rho2=0.109 32.0s
prenorm w=64 L=4 k=-1 seed=52 val=2.1083 test=2.0483 R=0.676 rho2=0.086 31.7s
prenorm w=64 L=8 k=-1 seed=50 val=1.8977 test=1.8240 R=0.451 rho2=0.075 62.0s
prenorm w=64 L=8 k=-1 seed=51 val=1.8732 test=1.8034 R=0.461 rho2=0.067 62.6s
prenorm w=64 L=8 k=-1 seed=52 val=1.9135 test=1.8484 R=0.482 rho2=0.093 60.3s
prenorm w=64 L=16 k=-1 seed=50 val=1.8308 test=1.7647 R=0.349 rho2=0.054 124.9s
prenorm w=64 L=16 k=-1 seed=51 val=1.7998 test=1.7333 R=0.360 rho2=0.065 120.8s
prenorm w=64 L=16 k=-1 seed=52 val=1.8754 test=1.8193 R=0.370 rho2=0.057 120.3s
prenorm w=64 L=32 k=-2 seed=50 val=1.8162 test=1.7516 R=0.299 rho2=0.054 332.3s
prenorm w=64 L=32 k=-2 seed=51 val=1.8098 test=1.7491 R=0.304 rho2=0.060 273.0s
prenorm w=64 L=32 k=-2 seed=52 val=1.8173 test=1.7561 R=0.274 rho2=0.037 240.8s
prenorm w=64 L=32 k=-1 seed=50 val=1.8277 test=1.7600 R=0.302 rho2=0.050 335.4s
prenorm w=64 L=32 k=-1 seed=51 val=1.7954 test=1.7253 R=0.308 rho2=0.059 253.5s
prenorm w=64 L=32 k=-1 seed=52 val=1.7881 test=1.7278 R=0.295 rho2=0.044 247.2s
prenorm w=64 L=32 k=+0 seed=50 val=1.7992 test=1.7325 R=0.319 rho2=0.056 243.9s
prenorm w=64 L=32 k=+0 seed=51 val=1.7939 test=1.7321 R=0.316 rho2=0.059 259.5s
prenorm w=64 L=32 k=+0 seed=52 val=1.7603 test=1.7097 R=0.316 rho2=0.062 244.3s
prenorm w=64 L=32 k=+1 seed=50 val=1.8162 test=1.7497 R=0.354 rho2=0.058 250.4s
prenorm w=64 L=32 k=+1 seed=51 val=1.8130 test=1.7406 R=0.329 rho2=0.062 244.0s
prenorm w=64 L=32 k=+1 seed=52 val=1.7793 test=1.7155 R=0.317 rho2=0.060 345.8s
prenorm w=64 L=32 k=+2 seed=50 val=1.8500 test=1.7812 R=0.343 rho2=0.065 252.7s
prenorm w=64 L=32 k=+2 seed=51 val=1.8380 test=1.7661 R=0.348 rho2=0.073 257.1s
prenorm w=64 L=32 k=+2 seed=52 val=1.8265 test=1.7566 R=0.347 rho2=0.079 268.4s
prenorm w=64 L=64 k=-2 seed=50 val=1.7896 test=1.7161 R=0.261 rho2=0.051 767.7s
prenorm w=64 L=64 k=-2 seed=51 val=1.7801 test=1.7204 R=0.257 rho2=0.048 504.4s
prenorm w=64 L=64 k=-2 seed=52 val=1.7864 test=1.7207 R=0.257 rho2=0.049 720.0s
prenorm w=64 L=64 k=-1 seed=50 val=1.7345 test=1.6684 R=0.269 rho2=0.054 764.4s
prenorm w=64 L=64 k=-1 seed=51 val=1.7695 test=1.6994 R=0.267 rho2=0.052 505.5s
prenorm w=64 L=64 k=-1 seed=52 val=1.7598 test=1.6920 R=0.256 rho2=0.047 712.2s
prenorm w=64 L=64 k=+0 seed=50 val=1.7410 test=1.6774 R=0.281 rho2=0.060 597.6s
prenorm w=64 L=64 k=+0 seed=51 val=1.7499 test=1.6905 R=0.264 rho2=0.046 551.4s
prenorm w=64 L=64 k=+0 seed=52 val=1.7577 test=1.7025 R=0.267 rho2=0.049 474.6s
prenorm w=64 L=64 k=+1 seed=50 val=1.7324 test=1.6651 R=0.275 rho2=0.052 492.2s
prenorm w=64 L=64 k=+1 seed=51 val=1.7661 test=1.7019 R=0.266 rho2=0.045 593.6s
prenorm w=64 L=64 k=+1 seed=52 val=1.8247 test=1.7553 R=0.307 rho2=0.071 572.7s
prenorm w=64 L=64 k=+2 seed=50 val=1.7849 test=1.7172 R=0.287 rho2=0.053 522.6s
prenorm w=64 L=64 k=+2 seed=51 val=1.7470 test=1.6759 R=0.270 rho2=0.046 514.6s
prenorm w=64 L=64 k=+2 seed=52 val=1.8174 test=1.7518 R=0.304 rho2=0.058 507.8s
prenorm w=128 L=4 k=-1 seed=50 val=1.9454 test=1.8656 R=0.688 rho2=0.185 101.1s
prenorm w=128 L=4 k=-1 seed=51 val=1.9491 test=1.8809 R=0.676 rho2=0.151 110.4s
prenorm w=128 L=4 k=-1 seed=52 val=1.9016 test=1.8344 R=0.682 rho2=0.176 72.8s
prenorm w=128 L=8 k=-1 seed=50 val=1.8097 test=1.7374 R=0.507 rho2=0.102 255.1s
prenorm w=128 L=8 k=-1 seed=51 val=1.8645 test=1.7970 R=0.516 rho2=0.118 296.2s
prenorm w=128 L=8 k=-1 seed=52 val=1.8464 test=1.7807 R=0.510 rho2=0.113 198.9s
prenorm w=128 L=16 k=-1 seed=50 val=1.7274 test=1.6660 R=0.424 rho2=0.085 489.0s
prenorm w=128 L=16 k=-1 seed=51 val=1.7425 test=1.6719 R=0.408 rho2=0.092 478.2s
prenorm w=128 L=16 k=-1 seed=52 val=1.7550 test=1.6992 R=0.432 rho2=0.114 578.2s
prenorm w=128 L=32 k=+0 seed=50 val=1.7131 test=1.6488 R=0.368 rho2=0.088 677.4s
prenorm w=128 L=32 k=+0 seed=51 val=1.7219 test=1.6592 R=0.367 rho2=0.076 837.9s
prenorm w=128 L=32 k=+0 seed=52 val=1.7520 test=1.6968 R=0.382 rho2=0.088 700.8s
```
