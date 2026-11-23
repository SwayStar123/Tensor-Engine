# R1b / O1 continued: trained embedding (G1), softmax (G2), fixed-task counterexample (G3)

Labels: [proved] / [heuristic] / [numerical]. Drift = octaves of optimum base lr per width doubling, positive = rises.
Bracketed digits = standard error over paired seeds (nested feature draws). Quarter-octave lr grid, 5-point parabola.
Everything is direct simulation (numpy, 1 thread); nothing is fitted. Schedule: 2% warmup + cosine to 10%.
Adam (0.9, 0.95), no eps effect (1e-30), no weight decay, no weight EMA.

Files: `g1.py` (two-layer toy), `g1_phi.py`, `g1_curve.py`, `g2.py` (softmax heads + two quadratic twins),
`g3.py`, `g3c.py`, `g3_paired.py`, `g3b.py`, `sim_tv.py` (referee's `sim.py` with per-token tau), logs `*.out`.

## G1. Trained embedding in front of the read

### Toy (`g1.py`)
Tokens v ~ p. Embedding E (V x n), std 1, Adam at lr eta. Optional RMSNorm (no gain). Read W (m x n), std c/n with
c = 256/sqrt(768) = 9.24 (the demo head), Adam at lr eta*256/n. Loss: quadratic (1/2m) sum_v p_v |W x_v - a_v|^2 with
iid N(0,1) per-token targets and unit label noise, or softmax CE with y ~ q(.|v) = softmax(log pi + 2 g_v), pi Zipf.
Modes: fixE (E frozen: round-1 class), trainE, normE (trainE + RMSNorm), onlyE (W frozen), normfix.
T = 128. Dense Adam on every embedding row that is ever touched (rows never touched do not move).

### Result [numerical]
Drift per doubling 64->128->256->512 and secant:

| law, loss | E frozen | E trained | E trained + RMSNorm |
|---|---|---|---|
| Zipf V=512, quad, m=8, P=64 (6 seeds) | +0.781(42) +0.837(46) +0.584(34); +0.734(10) | -0.531(41) -0.570(38) -0.592(24); -0.564(10) | -0.381(36) -0.469(32) -0.580(31); -0.476(15) |
| Zipf V=2048, quad, m=8, P=256 (5) | +0.602(38) +0.693(10) +0.843(20); +0.713(18) | -0.353(28) -0.509(32) -0.437(8); -0.433(10) | -0.293(21) -0.468(53) -0.454(24); -0.405(9) |
| counted unigram V=49,774, quad, m=8, P=256 (5, float32) | +0.435(28) +0.514(26) +0.420(8); +0.456(10) | -0.158(47) -0.168(39) -0.292(18); -0.206(20) | not run to the end (28 min per run) |
| Zipf V=512, CE, V_out=16, P=64 (5) | +0.543(59) +0.402(22) +0.078(21); +0.341(18) | -0.793(43) -0.325(39) -0.207(23); -0.442(16) | -0.760(88) -0.309(48) -0.192(17); -0.420(15) |
| Zipf V=512, CE, V_out=1024, P=64, n 64->128->256 (5) | +0.148(26) +0.065(18); +0.106(7) | +0.005(24) -0.047(17); -0.021(16) | |
| Zipf V=512, CE, V_out=256, P=1024, n 32->64->128 (5) | +0.812(25) +0.795(28); +0.804(11) | -0.664(43) -1.329(53); -0.997(17) | |
| Zipf V=512, quad, m=8, P=4096 (5) | +0.783(34) +1.563(19) +2.379(23); +1.575(20) | -0.662(30) -0.617(24) -0.466(9); -0.582(3) | |

Controls (Zipf V=512, quad): W zero-init, E frozen: +1.102(50) +1.154(40) +0.685(39) (reproduces R1's B2).
c = 1: E frozen +1.095 +1.148 +0.686; E trained -0.483(51) -0.579(34) -0.567(26) (the init constant is irrelevant).
RMSNorm with E frozen: +0.779 +0.831 +0.593 (the norm alone changes nothing).
onlyE (W frozen at c/n): c = 9.24: -0.325(12) -0.203(9) -0.128(7); c = 1: -0.066(19) -0.020(8) -0.002(7).
The c = 9.24 slope is the initial function W_0 e_v (std c/sqrt(n)); with c = 1 the embedding path alone is
width-invariant (S0 with Adam's small negative O(m/n) residual, as the referee's orthogonal case).

onlyE on the softmax head with V_out = 256 > n, P = 1024: +0.601(16) +0.332(17). With a frozen head and V_out > n the
embedding path alone is not width-invariant (it moves f only inside the n-dim column space of W); the joint
training is still strongly negative.

So in all seven cells the positive S+ drift does not survive a trained embedding. The secant becomes -0.2 .. -1.0
when the data suffice to fit the table (P T p_v >> 1 for the loaded tokens), and -0.02(2) in the one data-limited
cell (V_out = 1024, 8192 samples). RMSNorm does not matter. No cell with a trained embedding is positive.

### Loss curves (`g1_curve.py`, Zipf V=512, quad, 2 seeds), final loss against log2 eta
trainE:  eta 2^-8: .275 .208 .152 .116 (n = 64, 128, 256, 512); 2^-6: .201 .134 .089 .068; 2^-4: .154 .119 .109 .103;
2^-3: .211 .188 .174 .170; 2^-2: .380 .390 .400 .432.
fixE:    2^-8: .312 .246 .187 .145; 2^-6: .324 .246 .163 .105; 2^-4: .365 .291 .207 .133.
The large-lr branch of trainE is width-invariant; the small-lr branch falls with n (the read fits more). The optimum
sits where they meet, so it moves to smaller lr as n grows.

### Kernel of the pair [proved where stated]
f_v = W x_v. One sign-type step: Delta f_v = -(256 eta/n) U_W e_v - eta W U_{E,v}.
1. Embedding part, token space: d f_u / d e_v = 0 for u != v. The token kernel is exactly delta_uv at every width:
   full rank V, no sampling fluctuation, no Marchenko-Pastur law. [proved]
2. Embedding part, gain: for sign updates and W with iid N(0, sigma^2) entries independent of the residual d,
   E[W sign(W^T d)] = sqrt(2/pi) n sigma d/|d| = sqrt(2 Phi/pi) d/|d|, Phi := n |W|_F^2 / m; the orthogonal remainder
   has variance n sigma^2 (1 - 2/pi) per coordinate, i.e. relative size (pi/2 - 1) m/n. [proved: Bussgang identity for a
   Gaussian vector]. Engine head init sigma = c/n gives Phi_0 = c^2 at every width: the embedding step is
   width-invariant at init. Check: onlyE, c = 1: secant -0.029(5).
3. Read part: -256 eta g sum_u d_u K_W(u, v), K_W = E E^T / n. Self term width-invariant; K_W has rank n and is the
   Wishart Gram of round 1 (resolved tokens p_v, bulk (tail mass)/n, V - n null directions). [proved algebra; MP
   under iid Gaussian E]
4. Sum: the null directions of K_W, unlearnable with a frozen embedding, get width-invariant curvature from the
   embedding part. The min loss shows it: Zipf512 frozen .320 .247 .167 .104, trained .158 .112 .085 .068.
   S+ needed the n bulk modes (curvature ~ 1/n) to be the only learnable loaded modes; that premise is gone.
5. After training Phi is not c^2. For a min-norm fit of function values b_k on the Gram modes,
   n |W|_F^2 = sum_k |b_k|^2 / lambda_k [proved algebra]; a resolved token contributes |f_v|^2. So Phi is about the
   number of token directions the read has fitted, which is about n in the unresolved regime. Then the embedding step
   per occurrence is eta sqrt(2 Phi/pi) ~ eta sqrt(n).

### The Phi law [heuristic] and its checks [numerical] (`g1_phi*.out`, 3 seeds)
Claim: when the embedding path sets the optimum, eta* is proportional to Phi^(-1/2), so drift = -(1/2) dlog Phi*/dlog n,
in [-1/2, 0].
- Zipf V=2048 (V >> n), quad, m=8: Phi* = 40.0(1.3), 65.9(2.0), 117.9(.2), 210.0(1.4) at n = 64..512 (Phi is the same
  to 10% at a fixed eta). Predicted drift -0.36 -0.42 -0.42; measured -0.353(28) -0.509(32) -0.437(8).
  log2(eta* sqrt(Phi*)) = -0.95 -0.94 -1.03 -1.05: 92% of the 1.30-octave fall of eta* is carried by Phi.
- Zipf V=512: Phi* = 59 111 190 249. Predicted -0.45 -0.39 -0.20; measured -0.53 -0.57 -0.59. FAILS at 256->512
  (n -> V: the read fits everything by itself; the optimum becomes the read's own, which is lower).
- CE, V_out = 1024 >> n: Phi* = 219 414 597, predicted -0.46 -0.26; measured +0.005(24) -0.047(17). FAILS.
  The isotropic Phi is the wrong gain when m > n, and this cell is data-limited (8192 samples for a 512 x 1024 table,
  KL 1.58 -> 1.30). No functional is claimed for it.
So the Phi law is established only for m << n reads with V >> n. What is robust across all cells is the sign change.
The sizes are toy sizes (T = 128, tiny m): they are not a prediction of the demo's size.

Past the resolved point (Zipf V=512, n 512->1024->2048, 5 seeds): trained -0.381(14) -0.189(8), frozen -0.065(26)
-0.191(15). Once n >= V the read alone fits the table, the trained-embedding drift decays to the read's own S- value.

Not done: T = 512, the demo's P = 262,144, weight decay and EMA, a hidden n x n read between embedding and head, the
unigram Phi check.

## G2. Softmax heads on fixed features (`g2.py`)

Input tokens with fixed features, head W (V_out x n) from 0, lr eta0 s_t/n, teacher q = softmax(log pi + s g), CE on
sampled y. Two directly simulated quadratic twins on the same inputs:
`quad` = uniform curvature (softmax at uniform predictions: identical across tokens and classes), targets = centred
teacher logits, unit label noise; `ggn` = exact local quadratic of the KL at the teacher, H_v = diag q_v - q_v q_v^T,
multinomial noise. Secants (per-doubling values in the logs):

| cell | optimiser | quad twin | CE | GGN twin |
|---|---|---|---|---|
| resolved: V_in=64 uniform Gaussian, V_out=16, s=2, n 128->512 (8 seeds) | sign | -0.604(14) | -0.154(28) | +0.047(19) |
| | Adam | -0.653(23) | -0.189(26) | -0.130(21) |
| same, s = 0.5 | sign / Adam | -0.481(19) / -0.535(22) | -0.267(32) / -0.358(35) | -0.119(31) / -0.319(31) |
| same, s = 1 | sign / Adam | | -0.239(28) / -0.282(21) | |
| same, s = 4 | sign / Adam | -0.652(21) / -0.669(23) | -0.107(30) / -0.136(16) | +0.044(17) / -0.037(35) |
| width-invariant Gram (orthogonal features), s=2 | sign | -0.031(15) | +0.099(28) | +0.138(10) |
| | Adam | -0.065(19) | -0.003(3) | -0.000(6) |
| unresolved: V_in=2048 Zipf, V_out=16, n 64->512 (5) | sign | +0.935(21) | +0.701(19) | +0.636(15) |
| | Adam | +1.064(6) | +0.841(24) | +0.727(21) |
| resolved, V_out=1024 >> n: V_in=32, n 64->256 (5) | Adam | -0.464(25) | -0.132(40) | -0.026(15) |
| unresolved, V_out=1024: V_in=2048 Zipf, n 64->256 (5) | Adam | +0.954(12) | +0.486(12) | +0.472(5) |

Findings [numerical]:
1. In all 13 (cell, optimiser, s) comparisons the CE drift lies between the two twins (at the last row within noise).
2. Sign rule: the CE drift follows the resolution rule of the input-token Gram, exactly as the quadratic class:
   unresolved -> positive (+0.49 .. +0.84), resolved Gaussian -> negative (-0.11 .. -0.36), width-invariant Gram ->
   0 for Adam (-0.003(3)), small positive for sign (+0.10(3)). V_out against n is irrelevant (classes are rows).
3. Size: resolved CE is 0.2-0.7 of the uniform-curvature twin and shrinks as the teacher sharpens (s = .5 -> 4:
   -0.36 -> -0.14 Adam); unresolved CE is 0.5-0.8 of it.
Why round 1's row-wise closure had the wrong sign [heuristic, supported by the table]:
- The teacher's curvature weights q_vy differ between tokens. At the teacher the degenerate token cluster is split,
  the first-order sqrt(N/n) term is gone, and what is left is O(N/n) level repulsion (Adam GGN -0.13) plus, for sign,
  the positive white-noise floor (+0.14 with an invariant Gram). So even the exact teacher-GGN, simulated, is >= 0 for
  sign (+0.05). NSR further overstated that floor (+0.5).
- The run starts at uniform predictions, where H is the same for every token: the degenerate cluster is intact and
  the early dynamics has the quadratic twin's negative term. The curvature seen along the path, H(pi_t), moves from
  one twin to the other. CE therefore sits between them, and is negative.
Corrected functional: none in closed form. Corrected statement: drift_CE is bracketed by the two twins; when they
agree in sign (every Adam cell here) the sign is determined. For sign descent on a resolved degenerate input cluster
the twins straddle zero and the bracket alone does not give the sign (measured: negative, 5 of 5 cells).

## G3. Fixed-task pair with equal rho^2, P_x, P_Gbar and h(1), different drift (`g3.py`, `g3c.py`)

One token law for both models: 4 frequency levels, N = (2, 8, 64, 4096), p = (0.1, 0.0235, 0.008, 0.1/4096).
Same Gaussian features, P = 64, T = 128, m = 32, iid Gaussian targets. Only the split of target energy over the levels
differs: shares A = (0.095, 0.419, 0.010, 0.476) (L2 + unresolved tail), B = (0.108, 0.104, 0.779, 0.009) (the
64-token cluster). B - A is the null vector of the moments (1, p, p^2) over the levels, so
M11 = sum p t, M21 = sum p^2 t, M31 = sum p^3 t are equal; M20 and the mean label noise are shared.
Closed forms [proved for the population, Bussgang for h]: rho^2 = P M21/(M11 - M21 + tau^2), 1/P_x = M20,
P_Gbar = M21/M31, 1/h = (2/pi)(M21 + (P-1) M31 + tau^2 M20)/(M11 + (P-1) M21 + tau^2): 0.629, 35.1, 16.4, 41.3 for
both. The measured h(1) still differed by a paired -1.7(3) of 46 (a ratio-of-expectations effect; not 1/P: unchanged
at P = 256; a fifth level does not remove it, `g3b_scan.out`). It is cancelled by a width-independent label-noise
split in B: tau^2 = 1.25 on the two L1 tokens, 0.9375 elsewhere (sum p tau^2 = 1, so rho^2, P_x, P_Gbar are untouched).
Nothing depends on n.

Measured statistics (12 seeds; paired A - B):

| n | rho^2 A / B | P_x | P_Gbar A / B | h(1) A / B | paired: rho^2, P_Gbar, h(1) |
|---|---|---|---|---|---|
| 128 | .610(17) / .611(15) | 35.8 | 16.8(.5) / 17.2(.6) | 47.2(1.4) / 47.6(1.6) | -.001(9), -0.31(19), -0.39(29) |
| 256 | .607(17) / .608(16) | 35.5 | 16.8(.4) / 17.0(.5) | 47.1(.9) / 47.3(1.1) | -.001(8), -0.28(17), -0.12(30) |
| 512 | .607(16) / .608(15) | 35.2 | 16.7(.3) / 16.9(.4) | 46.8(.8) / 46.8(.9) | -.002(8), -0.21(15), -0.02(23) |

Optimum and drift (8 seeds, referee's simulator):

| | log2 eta0* at 128, 256, 512 | drift 128->256, 256->512 | secant |
|---|---|---|---|
| A sign | -0.855 -0.831 -0.835 | +0.024(14) -0.003(18) | +0.010(13) |
| B sign | +0.559 +0.403 +0.278 | -0.157(16) -0.125(8) | -0.141(6) |
| A Adam | -0.751 -0.832 -0.944 | -0.081(21) -0.112(24) | -0.097(16) |
| B Adam | +0.702 +0.382 +0.095 | -0.321(15) -0.287(13) | -0.304(11) |

Drift gap 0.15(1) (sign) and 0.21(2) (Adam) per doubling, 2-2.5 gate tolerances. The optimum itself differs by
1.0-1.5 octaves at equal statistics. So no functional of (rho^2, P_x, P_Gbar, h(1), n, T) gives the drift or the
optimum, also for fixed tasks. [numerical]
Caveat: the gap is in size, not in sign (A about 0 / -0.10, B -0.14 / -0.30). First design (`g3_v1*`, tail mass
0.344, cluster not separated from the bulk at n = 128) gave equal secants (+0.27 both): the placement must be
relative to the resolved count, as the referee said.
