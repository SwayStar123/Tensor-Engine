# Referee report on R1b (G1–G3)

My work directory is `<scratch>/work2/REF_R1b`. It holds `toy.py` (my own code, not R1b's), `runs.sh`, `runs2.sh`, `base_*.out` and `v_*.out`.
- Setup: numpy, 1 thread, one process at a time, ≤ 6 min per run.
- Grid: coarse integer octaves on seed 0, then a quarter-octave grid ±1.5 octaves and a 5-point parabola. 5 paired seeds with nested features. No edge flags in any run.
- Toy: Zipf V=512 (p ∝ 1/(k+3.7)), m=8, P=64, T=128, Adam (0.9, 0.95), 2% warmup then cosine to 10%, unit label noise, exact population loss.

## Verdicts

| claim | verdict |
|---|---|
| G1 sign flip (frozen S+ becomes ≤ 0 with a trained embedding) | **CONFIRMED** in their 7 cells, my reproduction and 5 new variants. |
| G1 kernel items 1–3 | **CONFIRMED** as algebra. Item 2 (Bussgang) is proved only for W independent of the residual d, i.e. at init. After training it is heuristic. |
| G1 "Φ law" (drift ≈ −½ dlogΦ*/dlog n) | **REFUTED as a mechanism.** It is a partial correlate (see below). Drop it. |
| G1 "finite-width vs exponent" | Finite-size at fixed V (data below). It is not an engine exponent error. But it is an O(1) effect per doubling for as long as n < the loaded token count, and the demo sits entirely in that regime. |
| G2 bracket "13 of 13" | **CORRECTED:** 12 of 12. The s=1 cell has no twins. Two of the 12 are equal within noise (orthogonal Adam: CE −0.003(3), GGN −0.000(6); V_out=1024 unresolved: +0.486(12), +0.472(5)). |
| G2 "CE follows the input-Gram resolution rule" | **CONFIRMED for Adam. CORRECTED for sign descent.** In 2 of the 3 twinned resolved sign cells the twins straddle zero (s=2: −0.604 / +0.047(19); s=4: −0.652 / +0.044(17)). Measured CE is negative in all 4 resolved sign cells: −0.267, −0.239, −0.154, −0.107 for s = 0.5, 1, 2, 4. It shrinks toward 0 as the teacher sharpens, and the GGN twin is > 0. For sign descent the sign is therefore measured, not implied by the bracket. It is untested beyond s=4, and the orthogonal-Gram sign cell is positive (+0.099(28)). |
| G3 fixed-task pair | **CONFIRMED, with the scope below.** |
| [proved] labels | **CORRECTED:** the G3 closed form for h(1) is not exact. See Labels. |

## 1. My G1 numbers beside theirs (Zipf512, quadratic, m=8, P=64, T=128)

| | theirs (drifts; secant) | mine (drifts; secant) |
|---|---|---|
| E frozen | +0.781 +0.837 +0.584; +0.734(10) | +0.669(32) +0.910(37) +0.624(35); +0.734(21) |
| E trained | −0.531 −0.570 −0.592; −0.564(10) | −0.492(51) −0.563(15) −0.565(22); −0.540(20) |
| Φ* (trained) | 59 111 190 249 | 60 113 193 254 |

## 2. Is it the engine's parameterisation or a toy artefact?

New variants, all trained-E unless marked, n 64→512, secant first:

| variant | secant | per doubling | Φ* |
|---|---|---|---|
| (a) m = n/2, trained | −0.416(13) | −0.377 −0.623 −0.250 | 90 → 520 |
| (a) m = n/2, frozen | +0.731(8) | | |
| (b) read std 1/√(3n), the hidden-matrix rule (Φ₀ = n/3), trained | −0.524(16) | | |
| (b) same, frozen | +0.929(18) | | |
| (b) read std c/n (base above) | −0.540 | | |
| (c) hidden H (n×n, std 1/√(3n), lr η·256/n) between E and W, E trained | −0.349(35) | | head Φ* 7 → 19 |
| (c) same, E frozen (H and W trained) | +0.762(43) | | |
| (d) T=512, trained | −0.616(8) | −0.645 −0.650 −0.552 | |
| (d) T=512, frozen | +1.183(16) | | |
| (e) embedding lr = η·√(256/n) | −0.299(18) | −0.181 −0.327 −0.388 | 48 → 295 |

- **The sign flip is robust** to m, the read init, a trained hidden layer, and T. Init is irrelevant: c=1, c=9.24 and 1/√(3n) all give about −0.53.
- **A trained hidden n×n layer does not remove S+ (+0.76). Only the per-token embedding does.** Its kernel is δ_uv. Any trained matrix sees tokens only through the rank-n Gram.
- **Φ is not the cause.**
  - Under (e) the Φ law predicts −0.03, +0.02, +0.19 per doubling. Measured: −0.18, −0.33, −0.39.
  - Scaling the embedding lr down by √n removes only about 45% of the drift.
- **The quantity that actually moves, from their loss curves and mine:** the large-lr branch is width-invariant, because the embedding's per-coordinate Adam step η gives a relative feature change η, as μP intends. The small-lr branch improves with n, because the read can fit about n token directions; that is the same resolvable count behind S+. The optimum sits at the junction of the two branches, so it falls. Φ ≈ the fitted-direction count is a symptom of this capacity growth, not the gain that sets η*.

**Finite-size or exponent?** V=128, n 128→2048:

| | per doubling | secant | Φ* |
|---|---|---|---|
| trained | −0.719(47) −0.448(19) −0.220(41) −0.114(16) | −0.375(11) | 141 → 172, saturating |
| frozen | −0.467 −0.639 −0.323 −0.150 | | |

- The drift roughly halves per doubling once n > V, i.e. it scales like V/n. Their V=512 run past the resolved point (−0.381, −0.189 for n 512→1024→2048) shows the same decay.
- So at fixed V it decays: a finite-size effect, consistent with the μP limit existing. It is not a mis-scaled exponent of the embedding/head rule.
- While n < V (V=512, or T=512) the drift does not decay: about −0.55 to −0.65 at every doubling.
- The demo has V=50,304 and a loaded token count ≫ 2048. "Finite-size" therefore gives no reassurance for the demo: the toy predicts a non-decaying O(1) correction there.
- In the toy, G1 does not show the engine's embedding/head exponents to be wrong. It shows that μP's width-invariance of η* fails at finite n < (loaded token count), with sign ≤ 0 once the embedding trains.

**Does the same quantity grow with n in the real Engine arm?**
- Structurally yes: the real arm trains the embedding (std 1, lr = base), and its head (std (1/√768)(256/n), lr base·256/n) reads √n-norm features. That is the toy's parameterisation exactly.
- What the toy lacks:
  - the head has m = V_out = 50,304 ≫ n;
  - softmax;
  - 4 blocks and R2's mean collapse.
- In R1b's only m ≫ n cell (CE, V_out=1024, data-limited) the trained drift is −0.021(16), about 0. The size there is genuinely undetermined and may be near 0.

## 3. G3, checked from the logs

- **Fixed task:** `g3.py` targets(k, seed) depend only on the seed and the level energy shares, never on n. The drift runs use targets(k, 0) at every width. Features are nested Gaussian from n_max=512. The label-noise split is n-independent: τ² = 1.25 on the two L1 tokens, 0.9375 elsewhere, with an assert that Σpτ² = 1.
- **Matched:**
  - paired A−B ρ² is −0.001(9) on a level of 0.61;
  - P_x is identical;
  - P_Ḡ is −0.31, −0.28, −0.21 (SE ≈ 0.17) on 17: about 2%, systematically negative but within 2 SE;
  - h(1) is −0.39(29), −0.12(30), −0.02(23) on 47.
- **Robust to the residual mismatch:** without the τ split (h off by −1.7(3)) the drifts were the same to 0.01 (`g3_drift.out` vs `g3c_drift.out`). Residual mismatches of this size do not drive the gap.
- **Gap beyond noise:** sign secants +0.010(13) vs −0.141(6), a gap of 0.15 (about 10 SE). Adam: −0.097(16) vs −0.304(11), a gap of 0.21 (about 10 SE). The optimum differs by about 1.4 octaves.
- **Exactly what is shown [numerical]:** for a fixed task, in the frozen-feature linear-read quadratic class with lr η₀s_t/n (sign or Adam), the four step-1 statistics matched to ≤ 2% at every width do not determine the drift (gap 2–2.5 τ) or the optimum. Both members are ≤ 0, so the gap is in size, not sign. It is not shown for trained features or softmax.

## 4. Labels to fix

- **G3 "closed forms [proved … Bussgang for h]":** the closed form gives h = 41.3, but measured h is 45–48 for both members. It is a ratio-of-expectations approximation; label it [heuristic]. The ρ² closed form (0.629 vs 0.607–0.632 measured) is a population quantity, not the sample statistic. Only "the moments M11, M21, M31 are equal" is proved.
- **G1 kernel item 2 [proved]:** proved for W independent of d, i.e. at init. Its use with trained W, in item 5 and the Φ law, is [heuristic], and refuted as the mechanism by (e).
- **"Bracket 13 of 13"** should read 12 of 12, two of them within noise. It is [numerical], never [proved].
- **"Φ carries 92% of the fall"** is a correlation in one cell. Remove it.

## Weakest-premise correct statement for the demo

[heuristic, backed by numerical toys] If the demo's width drift comes from the token-resolution mechanism of round 1 (a read seeing tokens through a rank-n Gram), then training the embedding at the engine's rule reverses its sign:
- every toy tested gives a drift ≤ 0: quadratic and CE, m from 8 to n/2, with or without a hidden layer, T = 128 or 512, the counted unigram table;
- secants run from about −0.02 (m ≫ n, data-limited) to −0.6;
- at fixed V the effect decays like V/n once n > V. The demo sits far on the n < V side.

The demo's sign is therefore expected ≤ 0 under that premise only; its size is undetermined. Other mechanisms (depth, attention, R2's mean collapse, weight decay, EMA) are not covered.

## Must not appear in the final answer

- Any registered interval containing a positive drift from S+: [0, +0.17] or +0.4…+1.
- "The engine's embedding/head rule is mis-scaled", or any exponent-error claim. The toy shows a finite-size effect.
- The Φ law as the mechanism or as a predictor ("drift ≈ −½ dlogΦ/dlog n", "Φ carries 92%").
- "CE follows the input-Gram rule" for sign descent as if implied by the bracket. "13 of 13".
- G3 closed forms for h(1) or ρ² labelled [proved].
- "A trained network removes S+" in general. Only the trained embedding table does; a trained hidden layer with a frozen embedding keeps +0.76.
- Any toy drift size quoted as a prediction of the demo's size.

Process note: R1b reports running five jobs at once, against the brief. It does not change the numbers.
