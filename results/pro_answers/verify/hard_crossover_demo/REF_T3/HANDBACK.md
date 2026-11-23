I ran my own checks for all seven mandatory items. **Overall: the algebra of T0 to T3 holds, but the main consequence the report draws for the release does not follow as stated.**

The report concludes that "no hidden group's logits RMS is flat at 256–2048 whatever P_eff" and that "the RMS row is the one relevant to an lr optimum". Both rest on two step-1 premises:
- **Uniform softmax.** The RMS equals the curvature only while the softmax is uniform. Once the softmax is near the unigram (the first tens of steps), the curvature weights each logit by π_v. The fan-out count then drops from V = 50304 to about 1/Σπ² (≈ 48–228 under declared Zipf laws).
- **The 1-step optimum.** In a toy, the 100-step lr optimum drifts at only 0.15× (V ≪ n) to 0.57× (V ≫ n) of the 1-step drift that the RMS predicts.

Other findings:
- The 0.049-rms slope agreement on 28 matrices is no better than a constant guess (0.045–0.046).
- The joint law's projection fails by a factor of 1.4–3.3 in energy when the head's rows of G have a mean (non-centred features).
- Q_eff ≈ P^J·V_eff is an approximation, not a theorem.
- The gate's "not passed at the demo" depends on uniform token ids.

All scripts and logs are in `<scratch>/work/REF_T3/`. None imports the author's modules. I re-ran the author's `diag_compare.py` and `kda_compare.py` and the output is byte-identical (`diag_rerun.out`, `kda_rerun.out`).

## Verdicts

| # | Claim | Verdict | Check |
|---|---|---|---|
| 1 | T0: −⟨e, δZ⟩ = η‖G‖₁ exactly at first order | CORRECT | Identity (⟨e, ψ_θ⟩ = G_θ). In my toy the batch gain equals η‖G‖₁ to 5 digits at every width (`step1_V*.out`). |
| 1b | "The aligned change has no crossover; the crossover lives in the RMS" | CORRECT for a matrix whose fan-out grows with width | Derivation below. |
| 1c | T0 slopes "−0.012 to −0.029 (hidden, embedding)" | **OVERSTATED (selective)** | The author's own `aligned_check.out` has `fd_0` at **−0.421**. It is left out of the summary. For a fixed-fan-out matrix (f_down) the gain falls as n^-1/2 (derivation below). |
| 2 | T1: four-class decomposition | CORRECT | Finite expansion. My MC agrees at 4 parameter points × 4 shapes. |
| 2b | T2: closed forms T_a to T_d | CORRECT | `t2_mc.out`. Points: isotropic; collisions plus a shared direction (0.3); anisotropic Λ (lognormal σ = 1); Zipf e. All 16 cells within \|z\| ≤ 2.0, e.g. 4.1404 ± 0.0076 vs 4.1355. Slight positive tendency, consistent with the upward bias of the plug-in T_d. |
| 2c | T_c = cσ²·trS exactly for Λ = σ²I, so V_eff = V "whatever e" | CORRECT (exact) | E[J sign(Jᵀt)] = √c·σ·t/‖t‖. Sampled 40.7431 vs closed 40.7437; Zipf-target e gives 40.7430 vs 40.7437. |
| 3 | Count law R, the slope formula, n₁, n₂ | CORRECT as algebra | Re-derived. In general n₂ = Q_eff/V_eff + Q_eff/(κP^J); it reduces to P^J + V_eff/κ only if Q_eff = P^J·V_eff. |
| 3b | "Q_eff ≈ P^J·V_eff" | **Approximation, not a theorem**; label [heuristic] | Within 1–6% at my 5 random points. Counterexample: every position has the same target, S = I. Then Q_eff = 4838 against P^J·V_eff = 3074 and PV/c = 4825 (factor 1/c). There the factorised R overshoots the MC by +12% at m = n = 64 and +34% at m = n = 256, while the 4-term law holds (`qcounter.out`). Targets shared across positions, as in real text, push toward this case. |
| 3c | n₂ ≈ 50,000 at the demo; "−0.53 to −0.92 per doubling whatever P_eff" | Arithmetic CORRECT for the Frobenius RMS at uniform softmax. **Relevance OVERSTATED** | `demo_H.out` reproduces the author's slopes exactly. In the curvature metric with π = unigram (below) the conclusion changes. |
| 3d | V_eff = V for real-text e | CORRECT for the RMS, **WRONG for the curvature** after π ≈ unigram | My MC with Zipf targets and H = diag(π) − ππᵀ. At V = 128: V_eff^H = 22.4 (1/Σπ² = 18), P^J unchanged (21.9 vs 21.8), Q^H ≈ P^J·V^H (490 vs 488); the full H-weighted law matches the MC within z ≤ 1.6. At V = 50304: V_eff^H = 228 / 97 / 44–48 for Zipf s = 0.9 / 1.0 / 1.1. |
| 3e | "At uniform softmax the logits RMS change is the curvature term" [proved] | CORRECT at step 1 only | H = (I − 11ᵀ/V)/V gives δZᵀHδZ = RMS²·(1 − O(1/V)). With π = unigram, an isotropic noise part still contributes about RMS², but the coherent part (concentrated on frequent target tokens) is up-weighted by about V·Σπ² (≈ 640 at Zipf(1), V = 50304). |
| 4 | "The RMS row is the one relevant to an lr optimum; the first-order gain is width-flat" | **OVERSTATED** | Toy below. The batch gain is flat. The population gain is flat only from n ≳ 128 (V = 4096: slopes −0.36, −0.25, 0, +0.10, −0.03). The RMS predicts the 1-step drift roughly; the 100-step drift is much smaller. |
| 5 | Joint law: sign ≈ √c·G/r + independent noise | Heuristic, and **fails without a stated premise** | Toy below. The law drops two exact terms: a cross term 2√c⟨t, N⟩ and off-diagonal residuals. |
| 5b | "−4.5% bias is constant and real" | UNVERIFIED as a constant; it is the net of those two omitted terms | In my toy the same terms range from +0.3% to +220% depending on feature centring and the head's normalisation. It is not a transferable constant. |
| 6 | KDA: D form and φ factor | CORRECT given Q = P_d·n, so [heuristic], not [proved] | f_up columns are isotropic in Rⁿ, so V_eff = n exactly; φ also needs Q = P_d·n (row 3b). |
| 6b | U "exactly n^-1/2, no crossover in width" | CORRECT up to P_u's width dependence | U² = lr_u²·m_d·σ_d²·n·s_z·(1 + c(m_d−1)/P_u), with σ_d²·n ∝ n⁻¹. The author's own net has fu_0 P^J at 13 → 29 across widths, so "exactly" holds only for fixed P_u. |
| 6c | Block-0 numbers ρ_U = 0.261, ρ_R = 0.062, n_gate = 171 | CORRECT arithmetic | 0.25·(1 + c·7/106) = 0.2605; 2/32 = 0.0625; (π·82.x/2)·1.323 ≈ 171. The same script's measured-residual estimate gives 191. |
| 6d | Demo-size gate table, "block 0's gate has n_gate ≥ 4,300: not passed" | **Premises partly unstated** | It uses the Q/K/V/MLP P_eff (uniform ids) for f_down, whose cotangent comes through f_up instead. Under Zipf text, block 0's input collisions cap P_d at about 1/Σp² ≈ 80–215, which gives n_gate ≈ 170–450: passed inside the demo widths. ρ_R = 2/768 assumes rms(δz)² = 2 per unit lr (unit-RMS embedding init); the demo's embedding init is not stated. |
| 7 | 28 matrices: slope miss 0.049 rms, mean +0.002 | Reproduced; **not informative** | `baseline.out`: predicting the measured mean for every matrix gives 0.045; a constant −0.6 gives 0.046; −½ gives 0.102; the own action − ½ gives 0.190. Correlation(law, measured) = 0.76, but the law's spread is too wide (sd 0.073 vs 0.045). |
| 7b | Which numbers are parameter-free | See corrections | Writers (wo, w2: the only rows whose counts are structurally right): law rms 0.067, mean −0.054, against 0.031 for an oracle constant. Readers (20 rows): 0.039, but they rest on two inputs the author's own net shows are wrong. With V_eff = V for readers too, readers go to rms 0.077 and the overall mean to −0.035. |
| 7c | "Parameter-free level" for block 3's w2, within 3–8% | **OVERSTATED** | σ_out = √32/n is "read off the rows" of the final gain, as the report itself says. That is a calibration on another group's row, so the label is [numerical]. |
| 8 | Net checks "within 0.038" | CORRECT as stated, but a self-consistency check | The bracketed "law" uses each group's measured kernel class sums and counts on the same net. It tests T2's Gaussian closed forms on a real net, not the count values carried to the demo. |

## Derivations

**Item 1: is η‖G‖₁ width-flat?**
- G_ij = Σ_p d_pi·x_pj. Through an n⁻¹ readout, d_pi = O(n⁻¹) and x = O(1).
- So G_ij's law is n-independent up to the factor n⁻¹: E|G_ij| ∝ n⁻¹, ‖G‖₁ = mn·E|G_ij| ∝ n when m ∝ n, and η‖G‖₁ ∝ n⁻¹·n = n⁰.
- This holds before and after h. The own-action fan h enters only the second moment ‖sign(G)x‖², never ⟨G, sign G⟩.
- **Exception, a fixed fan-out matrix (f_down: m_d × n).** Its cotangent comes back through f_up (n × m_d, entries m_d^-1/2) from n gate coordinates of size n⁻¹. That gives d ∝ n^-1/2, so η‖G‖₁ ∝ n⁻¹·m_d·n·n^-1/2 = n^-1/2. This matches the omitted −0.421.
- Toy: the batch gain is flat to within ±0.04 per doubling at both V.

**Item 3: the curvature metric with π = unigram and isotropic head columns.**
- T_c^H = c·σ²·E[‖ξ‖²·tᵀHt/‖t‖²], with t_v ≈ −Σ_{p: y_p = v} ξ_p, so E t_v² ∝ count_v ∝ π_v.
- Hence 1/V_eff^H ≈ (Σπ² − Σπ³)/(1 − Σπ²) plus O(1/P) corrections. MC: V_eff^H = 22.4 at V = 128; 97 at V = 50304 with Zipf(1).
- Demo writer, m = n, curvature metric with V_eff^H = 97 (Zipf(1)):

| P^J | slopes per doubling 256→2048 | 2048/256 | Frobenius (author) |
|---|---|---|---|
| 30 | −0.15, −0.08, −0.04 | 0.83 | 0.34 |
| 300 | −0.37, −0.22, −0.12 | 0.61 | 0.24 |
| 1000 | −0.52, −0.37, −0.25 | 0.46 | 0.18 |
| 3000 | −0.60, −0.49, −0.38 | 0.36 | 0.15 |

- In this metric n₂^H ≈ P^J + V^H, close to the own-action fan h ≈ (π/2)·P^J. So the logits' crossover is P^J-controlled, not V-controlled. "Whatever P_eff" does not survive past the first tens of steps.
- Context-dependent π (sharper than the unigram) shrinks V^H further. A head that has turned anisotropic also lowers the Frobenius V_eff. Neither is quantified.

## Item 4: toy check of the premise (a check, not an input)
Setup (`toy.py`, `step1.py`, `multistep.py`, `summary.out`):
- Fixed Gaussian embedding, Vin = 64 uniform input tokens.
- Hidden matrix W (n × n, std n^-1/2) trained alone by sign steps with lr η₀/n, then relu·√2.
- Fixed readout U (V × n, std 1/n).
- Teacher q(y|x) = softmax(log π + 2g_xy) with π Zipf(1). P = 64 positions per batch, fresh batches each step.
- Exact population loss. Common random numbers across the lr grid. Grid spacing ⅓ octave, parabola refinement, 3 seeds.

Step 1 (4 seeds):
- **V = 16:** RMS slope −0.46 → −0.03 over 32–1024; greedy optimum gain/curvature drifts +0.69, +0.56, +0.29, +0.09, +0.06 octaves per doubling.
- **V = 4096:** RMS slope −0.75 → −0.48. Greedy drift with the init (uniform) H: +1.14, +1.09, +1.19, +1.19, +0.94. With the unigram H: +1.08, +0.76, +0.58, +0.52, +0.11.

Measured optimum drift in octaves per doubling, 32 → 1024:

| case | T = 1 | T = 10 | T = 100 |
|---|---|---|---|
| V = 16 | +0.87, +0.68, +0.28, +0.11, +0.02 (total 1.95) | +0.39, +0.27, +0.04, +0.04, +0.04 (0.79) | +0.40, −0.19, +0.08, +0.01, −0.05 (0.25) |
| V = 4096 | +0.80, +1.23, +1.62, +0.75, +0.17 (4.57) | +1.62, +1.20, +0.75, +0.38, +0.24 (4.19) | +1.12, +0.81, +0.27, +0.58, +0.39 (3.18) |

Per-seed sd of the optimum is 0.03–0.5 octave.

What this shows [numerical, one toy]:
- **T = 1:** "drift ≈ −2 × RMS slope" holds roughly (1.95 vs 1.69 total; 4.57 vs 5.55).
- **T = 100:** the drift shrinks to 0.15× (V ≪ n) and 0.57× (V ≫ n) of the RMS-greedy prediction.
- The incoherent part does not set the multi-step optimum the way it sets the 1-step one. It also does not fully average out when V ≫ n: about +0.4–0.6 per doubling remains at 256–1024.
- At V = 4096, the T = 100 total (3.18) is close to the unigram-H greedy total (3.05), which supports the curvature-metric reading. At V = 16 the same comparison fails (0.25 vs 1.45; there π is already sharper than the unigram).
- So neither "RMS sets it" nor "coherent part only, flat" is right. The multi-step optimum is undetermined by the report's premise.

## Item 5: joint law in the toy (`joint.out`)
Groups W and U, first-order in-batch change. Exactly, ‖δZ‖² = c‖t‖² + 2√c⟨t, N⟩ + ‖N‖², with N = Σψ·res; the law keeps only the diagonal of ‖N‖².
- **W alone:** the law holds to +4% at width 32 and +0.3% at 512 (log ratio).
- **Head with relu (non-centred) features:** every non-target row of G_U is the same vector (1/V)·Σ_p h_p, so the residuals are coherent across rows and within rows.
  - V = 16: column normalisation +0.05 to +0.09; row normalisation +0.21 to +0.29.
  - V = 4096: column normalisation +0.95 to +1.19 (factor 3.3); row normalisation +0.34 to +0.38.
  - The error splits into the cross term (−0.13 to −0.55 or +0.16 to +0.28) and the off-diagonal term (+0.02 to +1.16).
- **Missing premise:** zero-mean, roughly Gaussian G entries within each normalisation unit, with residuals uncorrelated with ψ.
- The author's −4.5% is the sum of these two omitted terms on their net. It was not decomposed there.

## Corrections for the final answer
1. T0's summary must include f_down (−0.42). Flatness of the aligned gain needs fan-out ∝ width.
2. Q_eff ≈ P^J·V_eff is [heuristic]. General n₂ = Q_eff/V_eff + Q_eff/(κP^J). With targets shared across positions, Q_eff moves up to PV/c.
3. φ in the gate's D is [proved given Q = P_d·n], i.e. [heuristic].
4. The demo table is the **step-1 RMS** (curvature at uniform softmax). Add the curvature-metric table (V_eff^H ≈ 1/Σπ²), where the crossover is P^J-controlled. Drop "whatever P_eff" and "the RMS row is the one relevant to an lr optimum" except at step 1.
5. Diagnosis comparison: report the slope-agreement baseline (constant guess 0.045). Label the reader rows as compensating errors, the writer rows as rms 0.067 with a −0.054 bias, and the w2 level as [numerical] (σ_out read from rows).
6. The gate's "not passed at the demo" is conditional on uniform-id P_eff. Under Zipf ids, block-0 P_d ≲ 80–215.
7. Joint law: state its premise, and give the counterexample of a non-centred head input (+34% to +220%).

## Allowed into the final answer
- **[proved]:** T0 identity; T1; T2's four closed forms; T_c = cσ²·trS for isotropic Λ; the slope formula given counts; n₁; n₂ in its general Q-form; D and U forms given counts.
- **[proved + MC]:** V_eff^H in the H(π) metric is the π-weighted fan-out count (MC V = 128: 22.4; V = 50304, Zipf s = 1: 97).
- **[heuristic]:** Q_eff ≈ P^J·V_eff; the joint law (with its premise stated); the R term of the gate; structural V_eff for readers.
- **[numerical]:** net self-consistency checks; the w2 level; the toy drift results (labelled as a toy check of a premise).

## Open
- The multi-step lr optimum's width drift at the demo. It is not decided by the step-1 RMS. The minimal deciding input is the curvature in H(π_t) along the trajectory (π_t contextual), or a torch run at demo-like V ≫ n.
- P^J and Q_eff under real text (shared targets, input–target dependence).
- Head anisotropy after early training (Frobenius V_eff < V).
- Decomposition of the −4.5% on the author's net.
- The gate's rms(δz_l) for deeper blocks, and f_down's own P_d under Zipf ids.

Files are in `<scratch>/work/REF_T3/`:
- `t2_mc.py`, `t2_mc.out`
- `qcounter.py`, `qcounter.out`
- `demo_H.py`, `demo_H.out`
- `baseline.py`, `baseline.out`
- `toy.py`
- `step1.py`, `step1_V16.out`, `step1_V4096.out`, `step1_V4096u.out`
- `multistep.py`, `run_ms.sh`, `ms.out`, `ms_V*_n*_zipf.json`, `summarize.py`, `summary.out`, `coarse.out`
- `joint.py`, `joint.out`
- `diag_rerun.out`, `kda_rerun.out`