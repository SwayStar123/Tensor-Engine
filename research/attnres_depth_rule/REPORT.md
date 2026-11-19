# The derived AttnRes depth rule, executed (pre-registered)

Pre-registered in `PREREGISTRATION.md` (commit `63c1fc8`, pushed before any run). The runs used the engine at `63c1fc8`.
The final engine derives the same coefficients on both models (checked: identical rule tables). Since the
pre-registration, two things changed:
- the reads' norms are reported degenerate along depth again, not stated as an eps crossover only;
- the harness accepts exactly those issues.

198 runs (fresh seeds 30–32, 40–42), CPU, 4 workers. Three runs killed by the host's memory limit were rerun whole (no
partial rows). Reproduce: `scan.py OUT attnres_depth_rule`, then `analyze.py OUT --raw`.

## The rule

A zero-query read is exactly its sources' sum over n (claims.depthmix_uniform_weights). The stack's state (start plus
entries) is therefore a residual stream with factor 1. One-layer Block AttnRes is its pre-norm twin up to the reads'
1/n, which the RMSNorms after the reads remove, eps aside. So the residual's rules apply:
- at init the entries' depth sum stays within the start;
- per step the blocks' changes add coherently, which gives the branch outputs (wo, w2) init and lr L^-1 (α = 1);
- if the changes add as L^(1−s), the start-preserving member is α = 1 − s ∈ [½, 1] (`depth coherence policy`).

The old rule (L^0) compared the stack's change, counted at 1/n per entry, with the entries' scale. Under it the start
faded as 1/L in training, and nothing checked that. The cost of keeping the start: at a fixed embedding scale the
reads are L^-1, and each norm reading one is reported degenerate along depth (its eps eventually dominates).

## Result (val, the pre-registered selector)

| model | engine predicts | measured | vs engine | S1 (shared exponent) | S2 (α family) | S3 (−(1 + s)) |
|---|---|---|---|---|---|---|
| attnres | −1 | **−0.67 ± 0.15** | fail (2.2 SE) | agree (+0.16 ± 0.24) | yes | −0.81: agree |
| prenorm | −1 | **−0.83 ± 0.18** | pass | | yes | −0.68: agree |
| prenorm control (declared −2) | (−1) | −0.67 ± 0.24 | declared fails (5.5 SE) | | | |

- **The control requirements hold.** Its measured exponent agrees with the prenorm engine arm's (+0.16, combined
  SE 0.30), and its declared −2 fails. A verdict is therefore drawn.
- **AttnRes and pre-norm share one exponent, as derived.** Both lie in the α family. Each matches the member its
  blocks' measured change coherence selects (s = −0.20 ± 0.03 for AttnRes, −0.32 ± 0.04 for pre-norm).
- **The engine's −1 is the coherent end of that family.**
  - On AttnRes it fails by 2.2 SE, against 13 SE for the old rule's 0.
  - The earlier study's −0.74 ± 0.06 recurs within its error, as the pre-registration expected.
- **Transfer.**
  - The L = 4 optimum (k = +3.65 ≈ +4) carried by the new rule is the grid argmin at L = 32: val 1.7249, against
    1.7363 at +5.
  - Under the old rule the same transfer lost 0.11 nats (`branch_depth_exponent/REPORT.md`).
- **The AttnRes slope comes from L = 4 → 8.** The optima k* are +3.65, +4.86, +4.50, +4.64 at L = 4, 8, 16, 32: flat
  from 8 on.
- **The L = 4 not-flat check flags every arm.**
  - Each L = 4 argmin sits one octave from the grid's lower edge, so the point 2 octaves below was not run.
  - The check reads that as flat, as pre-registered.
  - One seed's L = 4 fit is concave in each engine arm.
- **Test split.** The test-loss fits are −0.63 ± 0.14 (attnres), −1.12 ± 0.21 (prenorm) and −0.79 ± 0.25 (control).

## What this establishes

- The derived rule removes the AttnRes failure: same exponent as pre-norm, no 0.11-nat transfer loss.
- What is left is the shared finite-depth departure from α = 1 on both models. At L = 4..32 the blocks' changes add
  less than coherently (sum ratio ∝ L^-0.2 to L^-0.3), and the measured exponent follows the member that coherence
  selects. The engine takes α = 1, the stable end. Selecting within the family needs the coherence derived, which is
  not done here and is not fitted.

## Raw: `analyze.py OUT` (exponents, flatness, family)

```
### branch-output depth exponent (val)

| model | arm | declared | slope of k* | SE | measured exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | per-seed slopes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attnres | engine | -1 | +0.330 | 0.147 | -0.670 | -1 | -1 | fail | fail | fail | +0.263 | +0.52 +0.44 +0.03 |
| prenorm | engine | -1 | +0.168 | 0.183 | -0.832 | -1 | -1 | pass | pass | pass | +0.344 | -0.22 +0.25 +0.47 |
| prenorm | control (engine -1) | -2 | +1.330 | 0.243 | -0.670 | -1 | -1 | pass | pass | fail | +1.685 | +0.75 +1.77 +1.48 |

per-depth optima k* (seed-mean curve; per-seed):
  attnres delta=+0 L=4: +3.65; +3.00 +3.44 +3.95
  attnres delta=+0 L=8: +4.86; +4.45 +4.54 +5.57
  attnres delta=+0 L=16: +4.50; +4.63 +4.55 +4.33
  attnres delta=+0 L=32: +4.64; +4.68 +4.90 +4.45
  attnres delta=+0 flagged per-seed fits: L4s30:concave
  prenorm delta=+0 L=4: -1.24; +1.00 -1.27 -1.52
  prenorm delta=+0 L=8: -0.89; -0.66 -1.02 -1.13
  prenorm delta=+0 L=16: -0.53; -0.10 -1.03 -0.60
  prenorm delta=+0 L=32: -0.21; +0.10 -0.44 -0.12
  prenorm delta=+0 flagged per-seed fits: L4s30:concave
  prenorm delta=-1 L=4: -1.80; +1.00 -2.05 -0.49
  prenorm delta=-1 L=8: -0.52; -0.35 +0.00 -0.90
  prenorm delta=-1 L=16: +1.33; +2.00 +2.00 +1.01
  prenorm delta=-1 L=32: +3.20; +2.70 +3.18 +3.79
  prenorm delta=-1 flagged per-seed fits: L4s40:concave L8s41:clamped L16s40:clamped L16s41:clamped

### branch-output depth exponent (test)

| model | arm | declared | slope of k* | SE | measured exponent | engine | CompleteP | vs engine | vs CompleteP | vs declared | seed-mean-curve slope | per-seed slopes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| attnres | engine | -1 | +0.368 | 0.139 | -0.632 | -1 | -1 | fail | fail | fail | +0.296 | +0.56 +0.49 +0.06 |
| prenorm | engine | -1 | -0.123 | 0.205 | -1.123 | -1 | -1 | pass | pass | pass | +0.280 | -0.32 +0.26 -0.31 |
| prenorm | control (engine -1) | -2 | +1.214 | 0.248 | -0.786 | -1 | -1 | pass | pass | fail | +1.648 | +0.72 +1.66 +1.26 |

per-depth optima k* (seed-mean curve; per-seed):
  attnres delta=+0 L=4: +3.63; +3.00 +3.34 +3.93
  attnres delta=+0 L=8: +4.77; +4.33 +4.45 +5.47
  attnres delta=+0 L=16: +4.55; +4.66 +4.56 +4.44
  attnres delta=+0 L=32: +4.68; +4.74 +4.92 +4.49
  attnres delta=+0 flagged per-seed fits: L4s30:concave
  prenorm delta=+0 L=4: -1.16; +1.00 -1.31 +1.00
  prenorm delta=+0 L=8: -0.89; -0.57 -1.08 -1.21
  prenorm delta=+0 L=16: -0.67; -0.40 -1.00 -0.77
  prenorm delta=+0 L=32: -0.30; -0.11 -0.47 -0.18
  prenorm delta=+0 flagged per-seed fits: L4s30:concave L4s32:concave
  prenorm delta=-1 L=4: -1.86; +1.00 -1.95 -0.01
  prenorm delta=-1 L=8: -0.41; -0.48 +0.00 -0.93
  prenorm delta=-1 L=16: +1.21; +1.81 +1.23 +0.91
  prenorm delta=-1 L=32: +3.09; +2.65 +3.17 +3.58
  prenorm delta=-1 flagged per-seed fits: L4s40:concave L8s41:clamped

### L = 4 not-flat check (val rise 2 octaves from the argmin, mean ± SE over seeds)
### L = 4 not-flat check (val rise 2 octaves from the argmin, mean ± SE over seeds)

attnres delta=+0: argmin +3, vertex +3.65; k=+1: nan ± nan; k=+5: 0.0218 ± 0.0097 -> flat
prenorm delta=+0: argmin -2, vertex -1.24; k=-4: nan ± nan; k=+0: 0.0158 ± 0.0010 -> flat
prenorm delta=-1: argmin -2, vertex -1.80; k=-4: nan ± nan; k=+0: 0.0447 ± 0.0238 -> flat

### alpha family (val; engine arms)

attnres - prenorm: +0.162 ± 0.235 -> agree
attnres: measured -0.670 ± 0.147, in [-1, -1/2]: yes; coherence slope s -0.195 ± 0.025, member -(1 + s) = -0.805: agree (+0.135 ± 0.149)
prenorm: measured -0.832 ± 0.183, in [-1, -1/2]: yes; coherence slope s -0.321 ± 0.040, member -(1 + s) = -0.679: agree (-0.153 ± 0.188)
### raw (seed-mean val / test per k)

attnres delta=+0 L=4: +2:2.0043/1.9798  +3:1.9672/1.9448  +4:1.9788/1.9580  +5:1.9890/1.9663  +6:2.0175/1.9952
attnres delta=+0 L=8: +2:1.9549/1.9363  +3:1.9165/1.8995  +4:1.8811/1.8642  +5:1.8831/1.8676  +6:1.8913/1.8787
attnres delta=+0 L=16: +2:1.9051/1.8897  +3:1.8180/1.8116  +4:1.7735/1.7635  +5:1.7769/1.7718  +6:1.8176/1.8023
attnres delta=+0 L=32: +2:1.8581/1.8437  +3:1.7818/1.7781  +4:1.7249/1.7219  +5:1.7363/1.7318  +6:1.7589/1.7513
prenorm delta=+0 L=4: -3:1.9881/1.9632  -2:1.9500/1.9359  -1:1.9583/1.9446  +0:1.9657/1.9448  +1:1.9603/1.9452
prenorm delta=+0 L=8: -3:1.9197/1.9017  -2:1.8810/1.8594  -1:1.8692/1.8547  +0:1.8808/1.8667  +1:1.9075/1.8867
prenorm delta=+0 L=16: -3:1.8652/1.8439  -2:1.8260/1.8070  -1:1.8020/1.7842  +0:1.8020/1.7915  +1:1.8288/1.8155
prenorm delta=+0 L=32: -3:1.8451/1.8262  -2:1.7850/1.7715  -1:1.7434/1.7327  +0:1.7429/1.7378  +1:1.7581/1.7522
prenorm delta=-1 L=4: -3:2.0047/1.9764  -2:1.9623/1.9397  -1:2.0119/1.9835  +0:2.0070/1.9838  +1:1.9768/1.9537
prenorm delta=-1 L=8: -4:2.0473/2.0224  -3:1.9943/1.9714  -2:1.9136/1.8969  -1:1.8658/1.8485  +0:1.8708/1.8500
prenorm delta=-1 L=16: -4:2.0895/2.0581  -3:2.0059/1.9837  -2:1.9329/1.9145  -1:1.8688/1.8562  +0:1.8133/1.8022  +1:1.7907/1.7821  +2:1.7944/1.7897
prenorm delta=-1 L=32: -4:2.1341/2.1075  -3:2.0591/2.0340  -2:1.9792/1.9554  -1:1.9097/1.8889  +0:1.8309/1.8173  +1:1.7853/1.7734  +2:1.7475/1.7392  +3:1.7364/1.7331  +4:1.7405/1.7374

```
