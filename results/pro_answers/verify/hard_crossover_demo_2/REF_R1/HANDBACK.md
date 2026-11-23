## Referee report on R1 (NSR / width drift)

My scripts and logs are in `<scratch>/work2/REF_R1/`: `sim.py`, `sim_uni.py` and the `*.out` files. The simulator is my own direct one, not R1's code. It uses exact population loss via S = XᵀDX, sampled-token gradients, lr = η₀s_t/n, a quarter-octave grid with a 5-point parabola fit, 5–8 paired seeds and nested features. Each script ran in under 2.5 minutes on 1 thread.

### Verdicts

| claim | verdict |
|---|---|
| (i) The NSR recursion predicts the optimum | **CORRECTED.** It is [heuristic] and reproduces sign and rough size, not "within ~2 SE". From R1's own z-scores, 29 of 45 doublings have \|z\|≤2. Only 3 of 15 toys (A2, E1, F1) are within 2 SE at every doubling. It errs by 25–40% at the demo shape and 2× on D2. It misses Adam's width-invariant term (G2). It has the wrong sign on softmax heads. |
| (ii) The drift is first order in the sample spectrum's width dependence; 1+h/n is a second-order floor | **CORRECTED.** The mechanism holds: drift comes from the sample Gram, and width-invariant Grams kill it (confirmed below). "First order √(N/n)" holds only for degenerate or near-degenerate loaded clusters. With a resolved non-degenerate spectrum, the drift is small, like the floor term: geometric p ∝ 0.7^k, V=16, n 128→1024, Gaussian features give secant −0.008(3) for sign and −0.051(6) for Adam. The "floor" for Adam is not "+h′/…, ≈0" but negative and O(N/n): orthogonal features give Adam −0.120(34) and −0.126(19) at N/n = ½–1. |
| (iii) No functional of step-1 statistics determines the drift | **CORRECTED** (see Q3). |
| (iv) Demo numbers | **CORRECTED** (see Q4 and Q1). The unigram +0.7…+1.1 is reproduced in its own setting. It does not hinge on rare-token targets, but it does hinge on fixed iid features. |
| Conclusion "undetermined"; do not register [0, +0.17] | **CONFIRMED.** |

### Q2: my direct simulation beside R1's

Drift per doubling (octaves), widths 64→128→256→512 unless stated. Bracketed digits are standard errors.

| case | R1 | mine |
|---|---|---|
| (a) uniform V32, sign, T128, τ1 | −0.813 −0.403 −0.211 | −0.758(49) −0.383(20) −0.213(13) |
| (a) uniform V32, Adam, T256, τ.1 | −0.802 −0.351 −0.153 | −0.861(67) −0.302(30) −0.115(28) |
| (b) orthogonal V64, sign | +0.033 +0.008 +0.016 | +0.042(11) +0.011(5) +0.003(3) |
| (b) orthogonal V64, Adam | −0.068 −0.033 −0.024 | −0.126(19) −0.032(15) −0.008(1) |
| (c) Zipf V512, sign | +0.883 +0.896 +0.581 | +0.962(86) +0.739(60) +0.642(37) |
| (c) Zipf V512, Adam | +1.089 +1.209 +0.659 | +1.139(48) +1.063(69) +0.650(34) |

The mechanistic swap keeps everything else fixed and replaces Gaussian features with exact orthogonal ones (XXᵀ/n = I at every width):

| case | Gaussian | orthogonal |
|---|---|---|
| V32 sign | −0.758 −0.383 −0.213 | +0.009(11) −0.003(7) −0.002(4) |
| V32 Adam | −0.861 −0.302 −0.115 | −0.120(34) −0.037(4) −0.012(4) |
| Zipf V512 Adam, n 512→1024→2048 | +0.035(29) −0.176(16) | −0.005(6) −0.007(3) |
| uniform V16 Adam, n 128→1024 | −0.217 −0.083 −0.044 | −0.069 −0.021 −0.003 |

So the drift does collapse to a small residual. For sign it is 0 to +0.04. For Adam it is −0.12 to 0 and scales roughly like N/n. That Adam residual is not the "+h′/n floor" R1 describes.

### Q1: is the toy faithful?

The Marchenko–Pastur structure is not an artefact. Under Tensor Programs, coordinates are iid given the inputs, so a read's sample Gram is Wishart-like around the limit kernel. The block-0 wq/wk/wv see exactly the iid-Gaussian token embeddings at init. What is toy-specific:
- the isotropic population kernel, which creates degenerate clusters (where √(N/n) applies);
- fixed features (embeddings are trained);
- the quadratic loss.

On the unigram table I ran `sim_uni.py`: V=49,774, Gaussian features, Adam, T256, P512, n 128→1024, 5 seeds.

| targets | drift per doubling | secant |
|---|---|---|
| iid on all tokens, τ=1 | +0.825 +0.852 +0.856 | +0.844(7) |
| iid on all tokens, τ=.1 | +0.806 +0.857 +0.891 | +0.851 |
| only top-128 tokens, τ=1 | +0.711 +0.551 +0.371 | +0.544(4) |
| only top-128 tokens, τ=.1 | +0.704 +0.631 +0.585 | +0.640 |
| only top-32 tokens | +0.506 +0.202 +0.060 | +0.256 |
| only top-8 tokens | +0.052 −0.188 −0.179 | −0.105 |
| only top-1 token | −0.128 −0.024 +0.040 | −0.037 |

The positive drift does not hinge on rare-token target energy. The relevant count is not 1/π₂ = 129 but the resolved count: tokens with p_v > (tail mass beyond v)/n. That is about 33, 66, 138 and 419 at n = 256, 512, 1024, 2048. Frequent-token targets beyond that count sit in the bulk that the rare tokens' fixed random features create, and that bulk shrinks like 1/n. The drift is positive while the loaded count exceeds the resolved count, and turns ≤ 0 once it is below it. The number therefore hinges on (a) rare-token features staying iid Gaussian, and (b) the loaded count relative to n_res(n).

### Q3: the counterexample pairs

From `pair_stats.out`:
- **Pair I** matches ρ² (0.250 vs 0.254, 1–2 SE apart), P_x (127/127) and P_Ḡ (124–128 both). Its h(1) is **not** matched: 202 vs 257.
- **Pair II** matches all four within noise, with only 4 seeds: P_Ḡ 61.0±6.1 vs 65.2 and h 96±3.5 vs 103 at n=128. But B's targets are built from each width's own sample eigenbasis, with the slow atom at 0.7, 0.6, 0.5 of the mean curvature. That makes it a different task at each width, chosen against the realised spectrum. It is a per-width construction, not a fixed task, and NSR fails on it.

What the pairs prove, [numerical] only:
- **Pair I** shows that (ρ², P_x, P_Ḡ, n, T) alone do not determine the drift (−0.47 vs +1.03 at the first doubling). It also refutes F: a Δh of 55 moves F by ≲0.05, against a 1.5-octave gap.
- **Pair II** shows that a functional that also includes h(1) fails, but only if targets may be width-dependent and spectrum-adapted.

No counterexample fixes the task across widths and also matches h(1). The statement "no functional of step-1 statistics determines the drift" is shown for (ρ², P_x, P_Ḡ). Extending it to include h(1) rests on the tuned pair.

### Q4: demo-shape simulations

The logs confirm Adam, T=512, P=262,144, widths 256–2048, 5 seeds and the demo schedule. There is no weight decay, EMA or softmax, and m=64. The three members are one declared family: 16 uniform atoms plus a shared direction, a degenerate cluster by construction.

"−0.075" depends on the family:
- R1's own NSR spans −0.003 to −0.107 in this family, −0.25 for the N=64 member and −0.55 for N=128.
- My non-degenerate resolved spectra give −0.01 (sign) and −0.05 (Adam).

S− ("resolved ⇒ drift ≤ 0") is observed, not proved. It is false as stated for sign with a width-invariant or nearly width-invariant Gram:
- R1's G1 gives +0.016(5) at 256→512 with N<n.
- My geometric orthogonal sign case gives +0.035(13).

Weakest correct form [numerical]: with iid Gaussian fixed features and loaded count < n, no measured doubling was positive beyond about 1.5 SE. The spectral term is ≤ 0. Its size is about 0.4–0.65 of dlog₂(1−√(N_c/n))² for degenerate clusters, and smaller (≤0.05) for non-degenerate ones.

### Q5: softmax

The row-wise closure gives the wrong sign on all three softmax heads, so no NSR number transfers to the demo's CE loss. What survives is the qualitative resolution rule, observed on 3 softmax heads, not derived. "Undetermined" is right.

Not registering [0, +0.17] is justified:
- F and Q fail in every Marchenko–Pastur toy here and mine.
- The positive F-like term is absent for Adam, whose residual is negative.
- The S+ alternative (+0.5…+1) is excluded by round 1's measurement (−0.011(56)), not by theory.

### Q6: labels

- "One step reads [proved inside the closure]" is a conditional algebraic identity; acceptable only if worded "algebra under a heuristic closure".
- The S−/S+/S0 sign statements carry no label; they must be [numerical].
- "Width enters in three places only" is true within the class, but it is a property of the toy, not of the network.
- The decomposition formula is labelled [heuristic]; fine.

### Weakest-premise statements about the demo drift

1. The sign and size are **undetermined** by theory: [proved] nothing; [heuristic] class excludes softmax and trained features.
2. If the dominant reads are resolved, meaning loaded count < n_res(256), the drift is ≤ ~0 to within about 0.05. Its size is 0 to −0.11 for clustered spectra, about −0.05 (Adam) for spread spectra, and the first doubling reaches −0.13. [numerical, toy class]
3. If a token-level read with fixed random rare-token features and loaded count > n_res(n) dominates, the drift is +0.4…+1. This holds even with all target energy on the top 128 tokens. [numerical]
4. F and Q's positive drift is not the mechanism in any tested toy. [numerical]

### Must not appear in the final answer

- "NSR within ~2 SE on 10/15 toys".
- "S−: resolved ⇒ drift ≤ 0" as a theorem, or unqualified for sign.
- "first order √(N/n)" without "degenerate cluster".
- "Adam's floor term is +h′/((n+h′)⟨κ⟩) ≈ 0"; it is negative O(N/n).
- "−0.075" as the demo prediction.
- "+0.7…+1.1 is due to rare-token targets", or that it holds for the real network.
- Pair I as matching h(1).
- "No functional of step-1 statistics including h(1)", without the per-width-target caveat.
- "1/π₂ ≈ 129 is the resolved count"; it is n_res ≈ 33–419.
- Any [proved] label on the sign rules.
- Registration of [0, +0.17].
