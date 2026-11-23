# T3 report: the logits' joint first-step change, and the KDA gate's deeper blocks

**`REPORT.md` was not written**: the harness refused the file ("subagents return findings as text"), so this message is the report. Everything else is in `<scratch>/work/T3/` (file list at the end). Nothing is fitted. No torch was installed, so the Llama's own backward kernels were not computed; what is still needed is in `KERNELS_NEEDED.md`. c = 2/π throughout.

## 0. Result
- The logits' change under one group's sign step is a **two-sided P300 law**: four classes (diagonal, fan-in coherent, fan-out coherent, fully coherent) and three counts P^J (fan-in), V_eff (fan-out; equals V for a matrix writing the stream), Q_eff ≈ P^J·V_eff.
- With lr ∝ n⁻¹ and head entries ∝ n⁻¹ the local slope runs −1 → −½ → 0 with **two crossover fans in sequence**: n₁ = (π/2)/(1/P^J + κ/V_eff) and n₂ = P^J + V_eff/κ (κ = fan-out/fan-in). Neither is the own-action fan h = πP_eff/2 − 1. The diagnosis' −0.50 to −0.66 is the passage through n₁ ≈ 20–140 and n₂ ≈ 270–810.
- On the diagnosis' 28 dense matrices the predicted slope on 32–512 misses by 0.049 rms (mean +0.002). For the one matrix whose backward kernel is closed (last block's `w2`) the **level** is within 3–8% at all six widths and every doubling slope within 0.04.
- Joint law: the sign step is √c times the row-normalised gradient step plus noise of energy tr K − c·self. On a numpy net: level −4.5% ± 0.3%, doublings within 0.01. **The Llama's joint row itself is not predicted** (needs one JVP per group in torch).
- Demo shape (V = 50304): n₂ ≈ 50,000, so no hidden group's logits RMS is flat at 256–2048 whatever P_eff: −0.53 (P_eff 30) to −0.92 (3000) per doubling, 2048/256 = 0.34 to 0.15. Only the head's own step can be flat.
- KDA gate: a² = D² + U² + R², n_gate = (πP_d/2)(1 + ρ_U + ρ_R). Block 0 on the diagnosis rows: closed levels within 2–6%, n_gate = 171. Deeper blocks need one kernel (rms δz) only torch can read.

## 1. The theorem (one group)
Setup: ψ_θ = ∂Z/∂θ ∈ R^{P×V} at init, e = ∂L/∂Z, G_θ = ⟨e, ψ_θ⟩, δZ = −η Σ_θ ψ_θ sign(G_θ) (first order). For a matrix W (m × n), positionwise readout: ψ_ij[q, v] = J_q[v, i] x_q[j].

Init used: Adam rules from `tests/golden/derivation/transformer_heads_qk_glu.txt` (hidden std n^-1/2, lr n⁻¹; unembed std n⁻¹, lr n⁻¹; embedding and gains lr 1). Graph-path constant σ_out = √32/n is **read off the rows, not the code** [numerical]: the final gain's row is 0.998 / 0.499 / 0.251 against √(32/n) = 1 / 0.5 / 0.25.

**T0 [proved]. The aligned change has no crossover.** −⟨e, δZ⟩ = η‖G‖₁ exactly. Slopes on 32–512: −0.004 (head), −0.012 to −0.029 (hidden, embedding), against RMS slopes −0.24 and −0.43 to −0.55 (`aligned_check.out`) [numerical]. The crossover lives in the RMS.

**T1 [proved]. Four classes.** If ψ_ij = F(ρ_i, κ_j) with iid rows ρ_i, iid columns κ_j, independent, f = ψ·sign⟨e, ψ⟩:

    E‖Σ_ij f_ij‖² = mn T_a + mn(n−1) T_b + m(m−1)n T_c + m(m−1)n(n−1) T_d
    T_a = E‖f‖², T_b = E‖E[f|ρ]‖², T_c = E‖E[f|κ]‖², T_d = ‖E f‖²

Proof: classify (i, j, i′, j′) by i = i′, j = j′; independence. It is P300 row 2 applied in both index directions.

**T2 [proved]. Gaussian closed forms.** ψ_ij = J_i ξ_jᵀ, J_i ~ N(0, Λ) in R^V, ξ_j ~ N(0, S) in R^P, M = E S Eᵀ, t = Eξ:

    T_a = trΛ · trS
    T_b = c E_J[ ‖J‖² ‖S EᵀJ‖² / (JᵀMJ) ]
    T_c = c E_ξ[ ‖ξ‖² ‖Λt‖² / (tᵀΛt) ]        (= c σ² trS exactly for Λ = σ²I: V_eff = V, whatever e)
    T_d = c ‖E_ξ[ Λ t ξᵀ / √(tᵀΛt) ]‖²_F

MC, normalised by mn·T_a (`mc_bilinear.out`, `mc_bilinear_small.out`):

| case | m, n | MC ± se | law |
|---|---|---|---|
| isotropic, collisions | 8, 8 | 1.3601 ± 0.0036 | 1.3603 |
| isotropic | 256, 256 | 49.98 ± 0.12 | 49.98 |
| isotropic | 512, 512 | 173.34 ± 0.33 | 173.33 |
| shared share 0.3 | 16, 16 | 2.4918 ± 0.0109 | 2.4932 |
| anisotropic readout | 256, 256 | 71.03 ± 0.26 | 70.86 |
| V < P | 512, 512 | 135.20 ± 0.20 | 135.31 |

All cells within about 2 se. **Fails:** the trace-ratio shortcut for the counts is off by +3% to +25%; use the quadrature.

**T3 [proved]. Conditional on the backward Jacobian** (only P300's premise: input columns ξ_j iid N(0, S) given J and the cotangent rows d_i = 𝒥_iᵀe; d̂_i = d_i/√(d_iᵀSd_i), ρ = d̂_iᵀSd̂_i′):

    E‖δZ‖² = η² [ n E‖Y‖² + n(n−1) ‖EY‖² ],   EY = √c Σ_i 𝒥_i S d̂_i
    E‖Y‖² = Σ_i tr(𝒥_i S 𝒥_iᵀ) + Σ_{i≠i′} tr(𝒥_iᵀ𝒥_i′ Ξ_ii′)
    Ξ_ii′ = c asin(ρ) S + c (1−ρ²)^-1/2 S[d̂_i d̂_i′ᵀ + d̂_i′ d̂_iᵀ − ρ(d̂_i d̂_iᵀ + d̂_i′ d̂_i′ᵀ)]S

MC (`mc_pair.out`): Ξ max |z| = 1.17; full identity on a fixed J: 5542.8 ± 3.4 against 5543.2. The backward kernel enters through the Gram of readout columns 𝒥_iᵀ𝒥_i′ and through d = 𝒥ᵀe; the coherent part is K^back = J_q J_pᵀ read back row by row.

**The law in counts.**

    R = 1 + c(n−1)/P^J + c(m−1)/V_eff + c(m−1)(n−1)/Q_eff,    RMS(δZ) = η √(tr K · R / (PV))
    1/P^J = T_b/(c T_a),  1/V_eff = T_c/(c T_a),  1/Q_eff = T_d/(c T_a)

- P^J is P300's count weighted by the readout norm per position; it equals P_eff when J is position-independent.
- V_eff is the "backward effective count" (m_eff): how many independent directions the readout columns span.
- Q_eff ≈ P^J·V_eff in T2's model (1123 against 16.95 × 64 = 1085).

**Slope and crossovers [proved in T2's model].** RMS² ∝ R/n². With m = κn, α = c(1/P^J + κ/V_eff), β = cκ/Q_eff:

    slope(n) = −1 + ½ (αn + 2βn²)/(1 + αn + βn²)
    n₁ = (π/2)/(1/P^J + κ/V_eff)     (−1 → −½)
    n₂ = P^J + V_eff/κ               (−½ → 0)

Why steeper than −½: below n₁ the step is noise in the layer (−½) read by an n⁻¹ readout as a random vector (another −½). Between n₁ and n₂ each row's action is coherent but the rows are read with random signs.

Special groups [proved, same expansion]:
- Head: J = I, classes c and d vanish: P300 (numpy net P^J 63.5–74.7 against P_eff 66.4–74.5).
- Embedding (positionwise): b = d = 0, a pure fan-out law. Through the blocks 1/V_eff gains a 1/width term: 30, 62, 105, 153, 192 at 32..512 against (1/n + 1/324)⁻¹ = 29, 53, 92, 143, 198 [numerical].
- Gains: diagonal class only at these sizes, slope −½; count ~ P·V.

**Counterexamples to "same crossover fan as the layer's own action":**
- T2, P_eff 16.95, V = 64 (h = 25.6): at m = n = 64 the own action is 70% coherent, the logits' change 36%. At m = 16, n = 256: own 90%, logits 17%. With the fan-out fixed, the coherent share is at most (m/V_eff)/(1 + m/V_eff) for any fan-in [proved].
- Numpy net, last block's `w2`: own slope −0.17, logits slope −0.54 on 32–512.
- Even the fan-in count differs behind a position-dependent gate (SwiGLU `w1`, `w3`): P^J = 14–18 against P_eff = 85–110 [numerical; mechanism (gate kurtosis) heuristic].
- Strongest true replacement: passing h only implies the logits' change has left the −1 regime. Flatness needs n ≫ P^J + V_eff/κ.

## 2. Joint step
**Law [heuristic].** sign(G_θ) = √c·G_θ/r(θ) + noise, r the row RMS of G (column RMS for token-indexed rows):

    E‖δZ_all‖² = c ‖Σ_g η_g t_g‖² + Σ_g η_g² (tr K_g − c·self_g),   t_g = JVP_g(G_g ⊘ r),  self_g = Σ_θ ‖ψ_θ‖² (G_θ/r)²

So Δlogits² = (Σ_g coherent_g)² + Σ_g incoherent_g² holds with coherent_g the **vector** √c η_g t_g. In T1's terms [proved for independent index families]: fully coherent parts always add linearly; row parts add for groups sharing output coordinates (all stream writers and the embedding); column parts for groups sharing inputs (Q/K/V of a block; `w1`, `w3`); the rest in quadrature. First order in η fails at training lr once a group's relative weight change is O(1); not at the measurement's η = 1e-6.

**MC, numpy net** (`net.py`, `net_analyze.out`): embedding → 2 pre-norm blocks (SwiGLU, a KDA-like gate) → norm → head; V = 256, 128 tokens, uniform ids and targets, engine exponents; widths 32–512, 4 seeds; exact first-order changes by complex step. Positionwise only: **attention is not in it**.

log(measured/law) at 32 / 64 / 128 / 256 / 512 (se 0.001–0.03 per cell):

| group | log(measured / law) | slope measured | law | tr K only | own action |
|---|---|---|---|---|---|
| head | +0.004 +0.010 +0.002 +0.009 −0.001 | −0.242 | −0.240 | −0.500 | −0.242 |
| embedding | +0.017 +0.002 +0.001 −0.002 −0.001 | −0.427 | −0.422 | −0.514 | 0 |
| w1 (block 1) | +0.022 +0.009 +0.007 +0.003 +0.000 | −0.530 | −0.523 | −1.011 | −0.251 |
| w2 (block 1, last) | −0.016 −0.025 −0.023 −0.035 −0.033 | −0.539 | −0.533 | −1.010 | −0.173 |
| w2 (block 0) | −0.017 −0.022 −0.028 −0.038 −0.038 | −0.553 | −0.544 | −1.021 | −0.177 |
| f_down (block 0) | −0.004 +0.017 −0.003 −0.003 +0.005 | −0.703 | −0.703 | −0.921 | −0.250 |
| final gain | +0.000 +0.001 +0.000 −0.003 +0.001 | −0.495 | −0.495 | −0.497 | 0 |

All 15 groups: |log| ≤ 0.038, slopes within 0.012. **Fails:** normalising by the group's global RMS (plain NTK form) is −4% to −10% for matrices, +3% to +6% for the head, −31% to −43% for the embedding; slopes survive.

Counts for the last block's `w2` (the layer meeting T2's premises), measured [kernel surrogate]:

| width | shares a / b / c / d | P^J | V_eff | Q_eff | P300 P_eff |
|---|---|---|---|---|---|
| 32 | .56 / .36 / .03 / .04 | 62 [57] | 332 [344] | 18090 [19216] | 64 |
| 128 | .24 / .48 / .07 / .21 | 82 [76] | 287 [287] | 24421 [23130] | 84 |
| 512 | .04 / .32 / .05 / .59 | 86 [80] | 264 [264] | 23368 [21761] | 83 |

P^J = P_eff, V_eff ≈ V = 256, Q ≈ P·V, width-independent. For readers (`w1`, `w3`) Q_eff grows ∝ width (1816 → 15068) and saturates only for width ≫ V.

Joint row:

| width | measured ± se | law | log ratio ± se | quadrature | linear sum |
|---|---|---|---|---|---|
| 32 | 16.15 ± 0.18 | 16.89 | −0.045 ± 0.003 | 10.38 | 31.24 |
| 64 | 11.48 ± 0.14 | 12.02 | −0.046 ± 0.002 | 7.13 | 20.54 |
| 128 | 8.49 ± 0.10 | 8.85 | −0.042 ± 0.003 | 5.27 | 14.20 |
| 256 | 7.27 ± 0.04 | 7.62 | −0.046 ± 0.001 | 4.41 | 10.99 |
| 512 | 6.27 ± 0.09 | 6.58 | −0.047 ± 0.002 | 3.74 | 8.70 |

Doublings: measured −0.493 −0.435 −0.223 −0.213; law −0.491 −0.442 −0.216 −0.213. The 4.5% level bias is constant and real (reported, not absorbed).

**Against the diagnosis' rows** (`diag_compare.out`; dense, 128 tokens, graph path). Inputs: each matrix' n, m, s, P_eff from `first_step_dense_T128.json`, V = 256, the exponents. Counts used: P^J = P_eff; V_eff = V for `wo`, `w2`; 1/V_eff = 1/width + 1/V for readers (structural guess, [heuristic]); Q = P·V_eff; backward gain assumed width-flat.

| kind (4 blocks) | slope 32-128-512 measured | law | own action | own − ½ | doublings measured | law |
|---|---|---|---|---|---|---|
| wq | −0.626 | −0.621 | −0.306 | −0.806 | −.78 −.69 −.54 −.50 −.41 | −.80 −.70 −.56 −.42 −.23 |
| wk | −0.671 | −0.709 | −0.320 | −0.820 | −.87 −.66 −.63 −.53 −.47 | −.87 −.76 −.65 −.55 −.38 |
| wv | −0.589 | −0.662 | −0.276 | −0.776 | −.69 −.62 −.52 −.52 −.37 | −.79 −.72 −.61 −.53 −.35 |
| wo | −0.560 | −0.478 | −0.183 | −0.683 | −.65 −.61 −.52 −.46 −.29 | −.55 −.62 −.43 −.32 −.15 |
| w1 | −0.561 | −0.566 | −0.293 | −0.793 | −.77 −.56 −.49 −.42 −.30 | −.75 −.64 −.50 −.37 −.19 |
| w3 | −0.557 | −0.567 | −0.293 | −0.793 | −.74 −.56 −.49 −.43 −.31 | −.75 −.65 −.50 −.37 −.19 |
| w2 | −0.572 | −0.546 | −0.261 | −0.761 | −.84 −.60 −.48 −.37 −.22 | −.80 −.62 −.46 −.30 −.14 |

- All 28 matrices, measured − law: mean +0.002, rms 0.049, range −0.095 to +0.093.
- **Parameter-free level**, last block's `w2` (rms(h_final) = 2.0 from the branches' s), widths 32..1024: law 4.267 / 2.426 / 1.550 / 1.140 / 0.917 / 0.825; measured 3.919 / 2.281 / 1.474 / 1.100 / 0.891 / 0.803; log ratio −0.085 → −0.028. Doublings: measured −.78 −.63 −.42 −.30 −.15, law −.78 −.67 −.44 −.31 −.15.
- Crossover fans (width 1024 P_eff): `w2` block 3: h 162, n₁ 142, n₂ 808; `wo` block 3: h 20, n₁ 20, n₂ 269; `wq` block 0: h 127, n₁ 91, n₂ 286.
- **Fails / limits:** (i) `wo` is 0.08 off (non-Gaussian input, P_eff 13–24). (ii) For every matrix but the last block's `w2` the law flattens too early at the top: 512–1024 measured −0.28 to −0.47, law −0.12 to −0.38; their path runs through later blocks where the direct-path counts do not apply. (iii) The readers' agreement partly rests on compensating errors: the numpy net shows their true P^J is far below P_eff and their fan-out class far smaller than the structural guess. (iv) The upstream gain is not exactly width-flat (block gains' rows read −0.52 to −0.55).
- **Joint row** (32 / 128 / 512): measured 97.8 / 42.8 / 25.7; quadrature 35.7 / 14.5 / 8.3; linear sum 179.9 / 72.1 / 38.8. Assuming perfect alignment, "only fully coherent parts add" gives 66.1 / 40.3 / 29.4 and "row- and column-coherent parts add too" 119.6 / 57.2 / 34.2. Measured sits between at 32 and 128 and **below both at 512**: the t_g are not perfectly aligned. No closed number for this row without their cosines.
- Module path (−0.357, then −0.153 on 128–2048) and hybrids (−0.37 at 1024): **not predicted**. The flattening is consistent with n₂ ≈ 300–800 at V = 256, nothing more.

## 3. Demo shape (`demo.out`) [heuristic: the proved law with counts as parameters]
Widths 256–2048, V = 50304; a stream writer has V_eff = V, so n₂ ≈ 50,000.

| P_eff | own action (P300): mean slope/doubling, 2048/256 | writer read at the logits (m = n): slopes 256→512→1024→2048, mean, 2048/256 | n₁ | n₂ |
|---|---|---|---|---|
| 30 | −0.034, 0.931 | −0.554 −0.523 −0.501, −0.526, 0.335 | 47 | 50334 |
| 100 | −0.097, 0.818 | −0.648 −0.582 −0.535, −0.589, 0.294 | 157 | 50404 |
| 300 | −0.201, 0.658 | −0.779 −0.691 −0.610, −0.693, 0.237 | 468 | 50604 |
| 1000 | −0.336, 0.498 | −0.903 −0.835 −0.747, −0.828, 0.179 | 1540 | 51304 |
| 3000 | −0.426, 0.412 | −0.961 −0.927 −0.870, −0.920, 0.148 | 4447 | 53304 |

`w2` (fan-in 11n/4): mean −0.505 / −0.533 / −0.595 / −0.715 / −0.837, ratio 0.350 / 0.330 / 0.290 / 0.226 / 0.175. Readers (structural): −0.524 … −0.909, ratio 0.336 … 0.151. At this V the backward count only fixes n₂; slopes at 256–2048 depend on P^J alone.

Joint row = head's own step (P300, first column, with P_head = P_eff/2 as at the proxy shape) plus hidden groups; ρ_H = hidden mean squares / head's at width 256. Value(2048)/value(256):

| P_eff | quadrature, ρ_H = 0.25 / 1 / 4 | all aligned, ρ_H = 0.25 / 1 / 4 |
|---|---|---|
| 30 | 0.875 / 0.722 / 0.525 | 0.754 / 0.649 / 0.545 |
| 100 | 0.809 / 0.664 / 0.478 | 0.693 / 0.593 / 0.494 |
| 300 | 0.690 / 0.565 / 0.401 | 0.587 / 0.500 / 0.412 |
| 1000 | 0.528 / 0.431 / 0.306 | 0.448 / 0.381 / 0.314 |
| 3000 | 0.416 / 0.341 / 0.244 | 0.355 / 0.303 / 0.252 |

Slopes per doubling, quadrature: P_eff 30, ρ_H 1: −0.245 −0.145 −0.080; P_eff 1000, ρ_H 1: −0.569 −0.397 −0.247; P_eff 3000, ρ_H 4: −0.820 −0.691 −0.523 (all in `demo.out`). **ρ_H is undetermined here** (a tr K ratio at the proxy). The joint row is steeper than the head's own at every setting.

Two remarks for target 4:
- At uniform softmax the loss Hessian in the logits is (I − 11ᵀ/V)/V per position, so the logits' RMS change is the first step's curvature term [proved], while the first-order gain is width-flat (T0). The RMS row is the one relevant to an lr optimum, and it is not flat below n₂ ~ V.
- The engine's Θ(1) for this row is the n → ∞ limit at fixed V: right as an exponent, with its crossover at width ~ V, not at h.

## 4. KDA decay gate (`kda_compare.out`, gate section of `net_analyze.out`)
Structure (`experiments/models/llama.py`, `DeltaMixer`): a = f_up(f_down(z)) + bias, f_down: n → m_d (64; 8 at CPU sizes), f_up: m_d → n, fixed fan-in. Engine: f_down entries ∝ n⁻¹, lr n⁻¹; f_up lr 1. δa = f_up δf_down z + δf_up u + f_up f_down δz.

- **D, f_down's own step [proved: T2 with readout f_up, V_eff = n, m = m_d]:** D² = σ_up² m_d · lr_d² n s_z (1 + c(n−1)/P_d)(1 + φ), φ = c(m_d−1)/n · (1 + (n−1)/P_d)/(1 + c(n−1)/P_d). Crossover h_d = πP_d/2 − 1. φ is +7% in amplitude at 32, +0.4% at 512.
- **U, f_up's own step [proved: P300, fan-in m_d, s_u = σ_d² n s_z ∝ n⁻¹]:** U² = lr_u² m_d s_u (1 + c(m_d−1)/P_u). Exactly n^-1/2 at init; no crossover in width.
- **R, upstream [heuristic: δz independent of f_down]:** R² = σ_up² m_d · σ_d² n · rms(δz_l)²: n^-1/2 times the stream's own slope.
- Sum in quadrature [heuristic]. With U, R ∝ n⁻¹:

      a² = D_flat² (1 + n_gate/n),  n_gate = (πP_d/2)(1 + ρ_U + ρ_R),  slope(n) = −1/(2(1 + n/n_gate))
      ρ_U = (lr_u σ_d / (lr_d σ_up))² (1 + c(m_d−1)/P_u),  ρ_R = (σ_d/lr_d)² rms(δz_l)²/s_z

MC, numpy net (log(measured/closed)): D −0.046 … +0.026, U +0.001 … +0.019, R per group −0.005 … +0.031. Sum: block 0 +0.033 … +0.060, block 1 +0.060 … +0.101: **the quadrature is 3–10% low** (f_down's step and the upstream change are partly coherent). Slopes: block 0 −0.306 against −0.303; block 1 −0.395 against −0.404.

Diagnosis rows, block 0, graph path, no fitted constant (σ_up²m_d = 1, σ_d = √32/n, R² = 2·32/n):

| part | measured 32 / 128 / 512 | closed | slope measured | closed |
|---|---|---|---|---|
| D | 6.890 / 3.917 / 3.189 | 6.736 / 3.935 / 3.167 | −0.278 | −0.272 |
| U | 3.087 / 1.460 / 0.712 | 2.977 / 1.462 / 0.714 | −0.529 | −0.515 |
| R | 1.470 / 0.709 / 0.359 | 1.414 / 0.707 / 0.354 | −0.509 | −0.500 |
| all | 7.961 / 4.358 / 3.339 | 7.499 / 4.256 / 3.265 | −0.313 | −0.300 |

P_d = 82, P_u = 106: ρ_U = 0.261, ρ_R = 0.062, **n_gate = 171** (h_d 128). Closed slope 128–1024: −0.167 (module path block 0 reads −0.13 to −0.17).

Blocks 1 and 2, graph path: D and U follow the same forms (D 6.81 / 3.91 / 2.97 against 6.84 / 3.92 / 2.98). R dominates: 119 / 47 / 26 and 881 / 234 / 163, carried by block 0's `wk`, `wq` (heavy-tailed, slopes ±0.2 across seeds). At 512, (a² − D²)/D_flat² = 336 and 3.4·10⁴: if R kept falling like n⁻¹ the crossover would be near width 1.7·10⁵ and 1.8·10⁷. This is **not a prediction**: it rests on measured R at 4 seeds. Module path (−0.33 / −0.44 on 128–1024): inverting the slope formula gives n_gate ≈ 700 and 2700 [numerical inversion]; a closed number needs rms(δz_l) on the module path.

Demo sizes (module init std (3·fan_in)^-1/2 at the proxy, m_d = 64, one base lr): ρ_U = 0.25(1 + 40.1/P_u); block 0 ρ_R = 2/768.

| P_d | block 0: n_gate, slopes 256..2048, 2048/256 | ρ_R = 3: n_gate, ratio | ρ_R = 30: n_gate, ratio |
|---|---|---|---|
| 30 | 75, −.09 −.05 −.03, 0.896 | 216, 0.774 | 1488, 0.503 |
| 100 | 213, −.19 −.11 −.07, 0.777 | 683, 0.603 | 4924, 0.410 |
| 300 | 606, −.31 −.23 −.15, 0.620 | 2019, 0.473 | 14742, 0.374 |
| 1000 | 1983, −.42 −.37 −.29, 0.474 | 6692, 0.397 | 49103, 0.360 |
| 3000 | 5919, −.47 −.45 −.40, 0.402 | 20043, 0.369 | 147278, 0.356 |

With the diagnosis' proxy-shape P_eff for normed-input matrices (2,200–3,900 at 4 sequences), block 0's gate has n_gate ≥ 4,300: not passed at the demo widths. Deeper blocks are later by 1 + ρ_R^l.

## 5. Proved, heuristic, failed, open
**Proved (with MC):** T0; T1; T2's four closed forms; T3 with Ξ; slope and n₁, n₂ in T2's model; head / embedding / gain reductions; D and U of the gate; curvature = RMS at uniform softmax.

**Heuristic:**
- J independent of the layer's inputs and Gaussian. Violated by gated readers (P^J 14–18 against P_eff 85–110); the class law with kernel estimators still holds there.
- Counts width-independent: holds for the direct writer; Q_eff ∝ width for readers until width ≫ V.
- The joint law's projection (−4.5% in level); the gate's quadrature (+3–10%).
- Structural V_eff for the Llama's readers and for writers in non-final blocks.
- Position-mixing J (attention): T3 covers it in form, unchecked.

**Failed:** trace-ratio counts; global-RMS NTK form; perfect-alignment joint brackets (at 512); early flattening of the structural law for non-final blocks; `wo`.

**Open, with the minimal deciding input:**
- The Llama's joint row on both paths and the hybrids' rows: per-group tangents t_g and tr K_g (one JVP and ~64 backward probes per group).
- V_eff and Q_eff through later blocks and attention.
- Deeper gate blocks on the module path and at the demo: rms(δz_l) under the joint upstream step.
- ρ_H at the demo's proxy.

## What a torch worker must compute
Specified in `KERNELS_NEEDED.md`: per group, Hutchinson probes H = ∇_g⟨ρ, Z⟩ giving tr K and the row / column / self class sums for sign(G), G⊘r, G⊘c (hence P^J, V_eff, Q_eff); the exact tangent t_g = JVP_g(G⊘r); the one-group and joint predictions with acceptance numbers and negative controls; rms(δz_l) for the gate; the same counts at the proxy shape.

## Files (all in `<scratch>/work/T3/`)
- `KERNELS_NEEDED.md`
- `mc_bilinear.py`, `mc_bilinear_small.py`, `mc_pair.py` and their `.out` (T1–T3)
- `net.py`, `net_analyze.py`, `net_a.json`, `net_b.json`, `net_c.json`, `net_analyze.out` (numpy net)
- `aligned_check.py`, `aligned_check.out` (T0)
- `diag_compare.py`, `diag_compare.out`, `kda_compare.py`, `kda_compare.out` (diagnosis rows; run with the diag `data/` directory as argument)
- `demo.py`, `demo.out`