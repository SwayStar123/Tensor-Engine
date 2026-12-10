# Worked derivations: linear, RMSNorm, softmax attention, from TP instructions, against the shipped rules

Read and think only; nothing was run. Cites are `file:line` in the checkout. "(inf)" marks my inference, not a read.
Paper text is quoted from `docs/papers/*.md` (source-anchored transcriptions); anything else is "not checked against a source".
Not read: `norm.py` past line 884, `calculus.py` beyond `step_degree` / `update_gains` / `propagation_gain`, no golden outputs.

Conventions. Exponents are of RMS entry scale, monomials in growing sizes N. fi, fo = fan-in / fan-out sizes, d = head dim,
H = heads, T = keys (t = its exponent), P = positions x batch in a gradient sum. sigma = init entry, mu = per-step update entry,
k = fused factor, x = input RMS, g = upstream gradient RMS. "CLT" = half the size exponent of a sum, "LLN" = all of it.

## 1. Decomposition into TP instructions

Instruction sets used: NETSOR+ has `Nonlin+` (coordinatewise phi with scalar parameters theta) and `Moment`
(1/n sum phi(x), a C-var) (`tp1.md:30,47`); NE(x)OR-top has `Avg`, `MatMul`, `OuterNonlin` (`tp4b.md:106-111`; Avg "replaces
NETSOR-top+'s Moment"). `tp1.md:30` says Nonlin+ is "Needed for layernorm and attention".

**linear**, y = k W x, W in R^{fo x fi}.
- Init: one `MatMul(W, x)`; the engine's (sigma, k) replaces TP's fixed N(0,1/n). Hat part: "Cov(hat|Wx>, hat|Uy>) = 1(W=U) <x|y>"
  (`tp4b.md:119`); dot part "dot|Wx> := |x><grad_{W^T x}|x>" (`tp4b.md:120`), nonzero only if x depends on W^T-built vectors.
- Step s: W_t = W_0 + sum_s dW_s. SGD: dW_s = u_s x_s^T, so dW x = sum_s u_s (n <x_s|x>): `Avg` (the kernel) times a vector
  (`Nonlin+` with a scalar). Adam / sign: dW_ij = psi(u_i, x_j), so dW x is an `OuterNonlin` with r = 1,
  y_a = (1/n) sum_b psi(x_a; x_b) (`tp4b.md:110`). Muon: a spectral map of the gradient; no instruction (matrix function of a
  sum of outer products), only the rank-r flat model.
- Backward: `MatMul(W^T, g)`, a second use of the same symbol W (Dot term whenever g depends on W x).
- Variants: lookup = one-hot x, W x selects a column; TP treats the input through its embedding as an input G-var
  (`tp1.md:28`). Readout = TP `Output` v^T y / sqrt(n) (`tp1.md:27`) or a MatMul with fo fixed. Zero init: W_0 = 0, y = sum of
  update actions only. Axes: fi, fo are TP widths; P (positions, batch) is a finite sample count in TP, not an axis that grows.

**norm** (RMS over the width axis, `norm.py:181`, gain inside the op, `norm.py:120`; `gain.py` is not involved).
- `Moment`: m = (1/n) sum_a x_a^2 (a C-var; limit E<x|x>), then `Nonlin+`: y_a = g_a x_a / sqrt(m + eps) with theta = m.
  Gain g = a further vector input, `Nonlin(xhat, g)`. LayerNorm adds a second Moment (mean). Reduced axis = width, grows.
- Over a fixed group (q-norm over head_dim, d fixed) there is no Moment over a growing axis: a Nonlin of finitely many vectors.
- Backward: dx = (u - x <x,u>/(n(m+eps)))/sqrt(m+eps): `Nonlin+` with the Moment <x,u> = Avg(x u). Param gradient: sum over rows
  of dy xhat, a finite or growing sum over P, outside the width limit.

**softmax attention** (engine: `contract` -> `softmax` -> `attend`, `models.py:131-132`). Three regimes of what grows:
- (A) d = width grows, T and H fixed: scores s_qk = k sum_c q_c k_c are `Moment`s (T^2 scalars); softmax is a `Nonlin+` of
  scalars (a function of C-vars: `Lemma 2.6.2`, `tp4b.md:112`); attend is a `Nonlin+` over the vectors v_k with scalar
  parameters p_qk. This is exactly NETSOR+. TP1 notes the scale: "this paper uses q^T k/n" (`tp1.md:78`).
- (B) H grows, d fixed: heads are coordinates, scores are finite sums over c < d, so a coordinatewise Nonlin; `tp5.md:129`:
  "attention is a coordinatewise nonlinearity in the n_head dimension and the rules 'already work'".
- (C) T grows with a second rate: sum_k p_qk v_k is `OuterNonlin` r = 1 only if the keys are the n coordinates and every other
  size is fixed. T = N^t with d, H on different rates is in no TP language (single n). Causal mask = indicator 1[b <= a], which
  needs a position vector as an initial vector; Setup 2.6.3 (2) demands iid N(0,1) initial vectors (`tp4b.md:113`).

## 2. Derived exponents (hand derivation, recipe of CLAUDE.md; sources of each line in brackets)

Linear (fixed alignment choices named). u-gain G in {fi (aligned, LLN), fi/2 (indep., CLT), max(fi - p/2, fi/2) (sign, P_eff = N^p),
fi - r/2 (flat, rank N^r)}.

| quantity | derived exponent |
|---|---|
| forward, init, x indep. of W | sigma + fi/2 + x + k  [Var y = k^2 sigma^2 sum x^2; TP: hat part, Var = <x|x>] |
| forward, x contains own row (tied head, c W_i + z) | sigma + fi + x_own + k  [Dot term: LLN of sum_j W_ij^2] |
| forward, lookup | sigma + 0 + x + k, x = O(1) [fan-in 1] |
| forward, zero init after training | grown + G + x + k |
| delta, dW x | mu + G + x + k |
| delta, W_0 dx, dx indep. of W_0 | sigma + fi/2 + dx + k |
| delta, W_0 dx, dx = W_0^T dy built | sigma + fi - fo/2 + dx + k [W W^T ~ sigma^2 fi I, |dy| = |dx|/(sigma sqrt fo)] |
| delta, grown part on dx | grown + G + dx + k |
| backward, random part | sigma + fo/2 + g + k [CLT over fo] |
| backward, grown part, aligned | grown + fo + g + k [the update's action with fans swapped; alignment of the output side with g] |
| weight gradient entry | g + x + k + (P with alignment: P, P/2, or P_eff) |
| maximal update, SGD (degree 1) | lr + (g + x + k + P-term) + G + x + k <= 0 (binding in the shared channel) |
| maximal update, Adam (degree 0, eps << |grad|) | mu = lr; mu + G + x + k = 0; P_eff = 1: lr = -fi - x - k (matches `tp5.md:122` "Adam LR eta_q/tilde d_model") |
| maximal update, Adam, eps >> |grad| | SGD-like: mu = lr + g' - eps_exp  (eps tracks the quantity it is added to) |
| maximal update, Muon | per-step singular value s, ||dW x|| = s |x|, so RMS out = s sqrt(fi/fo) x: s = sqrt(fo/fi) |
| readout (fo fixed, hidden change dz built through W_u^T) | sigma <= -fi - dz - k (the built term sigma + fi - fo/2 beats the CLT term sigma + fi/2): init variance 1/fi^2, as `tp5.md:125` |

Norm (m = x^2 exponent, ms of input N^{2x}):

| quantity | derived exponent |
|---|---|
| forward, m >> eps | gain (ms y = g^2 m/(m+eps) exactly) |
| forward, m << eps | gain + x - eps_exp/2 (divisor sqrt eps) |
| crossover | m ~ eps: both branches meet; output is gain + min(0, x - eps_exp/2) in the tropical limit |
| delta of y from dx | min(gain, gain + dx - x) (homogeneous degree 0 plus boundedness on the sphere) |
| delta from gain update | mu + 0 (coordinatewise, xhat = O(1)); Adam: mu = lr <= 0, i.e. width-free lr as `tp5.md:120` "Adam LR eta_LNw" |
| backward | g + gain - x if the radial share c = E[Z^x Z^u]^2/(E Z_x^2 E Z_u^2) < 1, else lower (Gram determinant of the limit kets) |
| gain param gradient | x_hat + (copies: P/2 CLT, P LLN) + g |
| eps below m | invisible; eps ~ m: factor m/(m+eps) = Theta(1), only exact constants change |

Softmax attention (t = T exponent, d head dim, qk-norm so a = b = 0):

| quantity | derived exponent |
|---|---|
| scores at init, independent q, k | k_s + d/2 [Moment c = (1/d) sum q k has limit E Z^q Z^k = 0, fluctuation O(d^-1/2) (`tp4b.md:299`)] |
| scores, shared projection / same input | k_s + d (diagonal), row max |
| score change after a step | k_s + d (the kernel <dq|k> is Theta(1) generically): Delta s = k_s + d; Delta <= 0 gives k_s = -d: 1/d |
| softmax probs | -t (uniform at init; spread attention: score range <= 2M) |
| softmax delta | Delta s - t (p (ds - <p,ds>), RMS over keys) |
| softmax backward | g - t |
| attend forward | max(t - t + v_mean, t/2 - t + v) = v - beta t/2, beta from the keys' position kernel of the values |
| attend delta | max(Delta p + v, p + Delta v + gain_T, Delta p + Delta v), gain_T over T keys |
| attend backward to probs | g + v + D (aligned over value dims) or g + v + D/2 (init) |
| attend backward to values | -t + g + T_q (aligned over queries seeing the key) |
| contract backward to q | g + k_s + t + b (aligned) or + t/2 (init) |

## 3. Shipped rules (read)

| op | forward | delta | backward | param_activation | file |
|---|---|---|---|---|---|
| linear | zero init: LINEAR_ZERO_INIT_GROWN(grown, gain, x, k); init_coherent: LINEAR_INIT_COHERENT; else LINEAR_INIT_FORWARD = sigma + fi/2 + x + k | split by channel: mu + gains(fi,fo,structure,P_eff,rank) + x + k; W_0 dx via PROPAGATION_SPLIT (built: sigma + fi - fo/2; CLT: sigma + fi/2); grown on dx | random: LINEAR_BACKWARD_RANDOM; grown: LINEAR_BACKWARD_ALIGNED or update gains with fans swapped, routed variant | (x + k) + BROADCAST_BACKWARD_SUM(prefix); lookup: read_share | `linear.py:87-153`, `Gen.lean:354-383,675-680` |
| norm | Regime + RMS_NORM_OUTPUT (gain), through_floor adds + sqrt-m on the floor-bound branch | Saturate(gain + dx - x, gain) + gain's own update at mu | RMS / LAYER / L2_NORM_BACKWARD (g + gain - x), through_floor | GAIN_PARAM_GRADIENT(copies, x = xhat) | `norm.py:118-206`, `Gen.lean:696-700` |
| contract | SELF_DIAGONAL (same input) / coherent part + CLT rest / INIT_FORWARD = a + b + d/2 + k | MUL_DELTA terms + activation_gain(d) + k | KEYS (count = visible keys) and QUERIES (count = attending queries), coherent or T^-beta/2 common | none | `contract.py:136-161`, `Gen.lean:577-581` |
| softmax | Regime(saturating) + SOFTMAX_UNIFORM_INIT = -t | Require(dx bounded O(1)) + SOFTMAX_DERIVATIVE = v - t | SOFTMAX_DERIVATIVE(g) | none | `softmax.py:120-129`, `Gen.lean:787-791` |
| attend | ATTEND_MEAN_PLUS_NOISE with mean = values + common part (COHERENT_AVERAGE / beta) | averaged_product_delta (MUL_DELTA over keys) | ATTEND_BACKWARD_PROBS (over D) and _VALUES (over queries) | none | `attend.py:160-186`, `Gen.lean:556-560` |

Stated per op: linear `VANISHING_Z_DOT`, `RANDOM_FORWARD_INDEPENDENCE` (non-lookup, `linear.py:292`), `UPDATE_INPUT_ALIGNMENT`
(aligned, `rules.py:393-406`), `BACKWARD_ALIGNMENT` (`assumptions.py:811`); norm `BOUNDED_RADIAL_SHARE` (`norm.py:164`),
`NORM_EPS_NEGLIGIBLE` (`norm.py:355`); contract `PRODUCT_CHANGE_MOMENTS`, `CONTRACT_FORWARD_PRODUCT_LAW` (`contract.py:164-167`);
softmax `SPREAD_ATTENTION`; attend `SPREAD_ATTENTION`, `PRODUCT_CHANGE_MOMENTS`, `HEAD_AVERAGED_SCORES`, value change (`attend.py:80-89`).

## 4. Comparison, line by line

**linear.**
1. Forward init (sigma + fi/2 + x + k): agrees. TP gives it as the hat variance; engine states `VANISHING_Z_DOT` and
   `RANDOM_FORWARD_INDEPENDENCE` where the dot coefficient is not decided. TP computes E dZ^x/dZhat^{W^T y} from the program,
   so those are decidable from the graph, not free inputs (`tp3.md:50` records that Z-dot = 0 in TP2's restricted programs, `thm:GIA`, and is
   nonzero in a general program). Engine carries a conservative certificate (`measurable.independent_where_read`).
2. Coherent forward (init_coherent, LINEAR_INIT_COHERENT: sigma + fi + x_own): agrees with the Dot term. The own component's
   scale `x_own` comes from `solve._own_scales` (a lookahead the theorem must supply as the kernel c = E dZ/dZhat).
3. Delta: the three terms agree with the ket decomposition; the choice of G is the content. LLN iff the Avg kernel
   <x_s|x> != 0; TP computes it for step 1, the engine writes it as `UPDATE_INPUT_ALIGNMENT` (aligned) and
   `TESTED_USE_NONCANCELLATION` (sign). Beyond step 1 or at special constants the kernel can vanish (the "dichotomy" research,
   `results/research/generic_dichotomy_r2/RESULT.md:12-22`): theorem input.
4. Sign (Adam) gain max(fi - p/2, fi/2): the engine's model is Gaussian x and a declared P_eff (`SIGN_UPDATE_COHERENCE`, `updates.py:66`).
   The OuterNonlin form (psi = sign(u_a x_b) x_b) gives, by TP, the limit E[x sign(c x + R)] = sqrt(2/pi) c/sqrt(c^2 + v): the
   exponent max(fi - p/2, fi/2) follows from c^2/(c^2+v) = 1/P_eff, where P_eff is a statement about the positions axis, which TP
   has no axis for. Gap: P (positions, batch).
5. Backward random part: engine CLT over fo with no Dot term. TP: dx = W^T g with g = phi'(h) o u gets a Dot term
   E[phi'' u] x (Stein), of size fo sigma^2 (coherent) against sigma sqrt(fo): ratio sqrt(fo/fi) in the sigma = fi^-1/2 scaling.
   For fo/fi constant (MLP 4x) invisible; for fo/fi growing polynomially (vocab head, d_ff = N^2) the engine reading
   could under-estimate (inf: needs a check; I did not find where `RANDOM_BACKWARD_INDEPENDENCE` covers it).
6. Grown part backward: `BACKWARD_ALIGNMENT` states that the output side aligns with g. TP: the same kernel (Avg of u_s g).
   Theorem input of the same kind as item 3.
7. Readout: derived, not a special case: fo fixed makes the built term sigma + fi - fo/2 dominate, forcing sigma = -fi, as
   `tp5.md:125` (init variance sigma_unemb^2/(d_model d~_model)). The `share` (built vs independent) is read from structure;
   a missing structural fact defaults to "whole change built" (`rules.py:467`). Agrees.
8. Lookup: fan-in 1 via LINEAR_LOOKUP; TP uses the embedding as an input vector (`tp1.md:28`). Agrees; the lookup update gain 1
   and `read_share` (ids repeated across positions) are about P and the token law, outside TP.
9. Update exponent per optimizer: SGD degree 1, Adam / sign / Muon degree 0 (`step_degree`, `calculus.py:3319`); the table in section 2 is
   what these give. Adam eps: ε added to sqrt(v) is a Nonlin with a scale-dependent coefficient (see norm item 2); not checked
   against `tp4b.md` Table 2.10.x (not read).

**norm.**
1. Forward: RMS_NORM_OUTPUT is the finite-n identity ms y = g^2 m/(m+eps); TP gives the same at the limit. Agrees, and the claim
   is stronger (no CLT or limit used).
2. Eps regimes. TP: with x of scale N^a and ψ(x; m) = x/sqrt(m + eps), normalise x' = N^-a x: eps_eff = eps N^{-2a}. The limit
   exists for a >= 0 with eps_eff -> 0 (a > 0) or finite (a = 0), and for a < 0 with eps_eff -> infinity. This is the engine's
   `floor_bound` regime read once at the base build; past the crossover it reports "undetermined"
   (`norm.py:131-139`, `parameterization.PastCrossover`). The theorem could derive both branches and the crossover tropically
   if Nonlin coefficients may carry N-dependent exponents. Theorem gap (calculus extension, not new analysis); not an engine bug.
3. Delta Saturate (min of relative change and gain): the first-order relative change is the Taylor part; the bound gain comes
   from boundedness of ψ on the sphere, a property of ψ's homogeneity degree at infinity. Derivable by a degree calculus
   (degree-0 homogeneous, bounded). No disagreement.
4. Backward g + gain - x: an upper bound. TP gives the exact limit: dx variance = E Z_u^2 - E[Z_u Z_x]^2/E Z_x^2 (Gram
   determinant); exact in exponent iff the radial share c is bounded away from 1 (`claims/norm.py:93-104`). Engine states
   `BOUNDED_RADIAL_SHARE` and checks it at the base build with a remainder. Cancellation (u proportional to x, a loss on the
   norm output) is a property of the program's kernels. Theorem input (kernel non-degeneracy): the same dichotomy.
5. Gain gradient: copies = P (CLT P/2 or LLN P): outside TP (P is a sample count). `GAIN_PARAM_GRADIENT` is UPPER-bound for
   cancelling signs (`claims/elementwise.py:1054-1055`).
6. LayerNorm centring and L2 variants: more Moments; unit-L2 gives sqrt(size) shift (`L2_NORM_OUTPUT`). Not examined further.
7. Fixed-size groups (qk-norm over head_dim): the engine treats a statistic over a fixed group as Theta(1) Jensen gap
   (`norm.py:794-797`, refusal of first-step law). TP: nonlinear finite Nonlin, the law of the statistic is a chi-square at finite
   d, exactly the case TP does not cover (a function of finitely many Gaussians is exact only for the limit n -> infinity of other
   axes). Inputs: the entry law.

**attention.**
1. Scale 1/d: derived. Scores at init: Moment of independent vectors, limit 0, fluctuation O(d^-1/2) (`tp4b.md:299`); after a
   step <dq|k> = Theta(1). The engine derives it through the free `scale=None` multiplier (`models.py:131`) where delta binds
   (k_s + d <= 0). Matches `tp5.md:46`: "1/d attention instead of 1/sqrt d" with the footnote's LLN argument, and
   `tp1.md:78`. Alignment (`activation_alignment`) is a stated reading of the Moment kernel: the same input as linear item 3.
   `tp5.md:149`: query projection initialised at 0 keeps logits exactly 0 (TP1: q^T k/n -> 0 at init); engine reads the same via
   LINEAR_ZERO_INIT_GROWN.
2. H grows, d fixed: no Moment over a growing axis, so the 1/d factor has no source; the engine's factor is `free_axes=("width",)`.
   CompleteP states scores divided by width N with fixed head dim; the engine's path differs from Table 1, recorded as
   `_COMPLETEP_LITERAL_SCORE` (`tests/references.py:196-204`). `completep.md:215`: "The paper literally prints Q^T K/N
   [main:156-157]". An existing finding, no verdict from me: an engine-vs-paper difference of assumption or a paper rule
   resting on a different reading (inf: the paper's N is the model width, the engine's head_dim is fixed, so the stated
   factor acts on the head-sum's growth in the heads axis).
3. Softmax uniform -t, delta Delta s - t, backward g - t: exact only for bounded score range M (`claims/attention.py:326`,
   `softmax_derivative` text 377-402). With Gaussian scores at T growing the range is sqrt(2 ln T): e^{+-4M} = T^{o(1)}, so
   exponents hold in the limit but finite-T slopes drift. Exponent calculus is polynomial; sub-polynomial factors are lost by
   design (also the causal-mask log factors: key k seen by T - k queries, `claims/attention.py:277-283`). Theorem gap: a
   tropical calculus has to state "up to N^{o(1)}", and exp needs tail (max) information, not RMS: the engine carries
   `Tail`/`entry_tail` (`linear.py:303-322`, `norm.py:470-478`) as a parallel track.
4. Spread vs sharp attention: sharp rows (score range c ln T, c >= 1) have p_max Theta(1), so Delta p = O(Delta s), no -t.
   Engine: `SPREAD_ATTENTION` stated, `Regime(saturating)` requires scaled scores bounded. TP (A) at fixed T has no such issue
   (every limit is finite). Theorem input: score-range regime.
5. attend forward v - beta t/2: beta is the average off-diagonal position kernel of the values' inputs
   (Cov(v_k, v_k') = sigma^2 <x_k|x_k'>). Data-law input (a stated assumption `value_independence`); at TP level a kernel
   computable from the program given an input kernel.
6. Backward counts: contract and attend backward are UPPER bounds (Cauchy-Schwarz): attained at aligned training, over-estimates
   at init when dS is independent of keys (`claims/attention.py:229-241,281-284`: "measured -0.45 vs -1/4"). The theorem
   derives exact limits for fixed T; T-growth is the gap.
7. Row max vs RMS: engine takes the largest entry for a self / shared-projection contract (`CONTRACT_SELF_DIAGONAL`: "the row's
   largest entry") because softmax is a max-sensitive Nonlin. TP's exact limit gives the joint law of all scores, from which
   the max follows; the exponent version needs the tail track again.
8. Composite attention: forward composite = max over regimes: the three rules compose without extra content; the heads
   averaging (`HEAD_AVERAGED_SCORES`) and `PRODUCT_CHANGE_MOMENTS` are about product terms not cancelling (no conspiracy): same
   kernel-non-degeneracy as above. No bounded-over-heads uniform bound exists (ln H factors, `assumptions.py:1844-1851`).

## 5. Consolidated list of disagreements and extra content

| # | place | shipped content | classification |
|---|---|---|---|
| 1 | linear Z-dot / forward independence | stated `VANISHING_Z_DOT`, `RANDOM_FORWARD_INDEPENDENCE` | decidable from the graph in TP; engine conservative: not a bug |
| 2 | linear backward random part, no Dot term | CLT over fo only | possible engine under-estimate when fo/fi grows polynomially (inference; needs a derivation or test) |
| 3 | alignment LLN vs CLT (linear delta, grown backward, attention delta) | `UPDATE_INPUT_ALIGNMENT`, `BACKWARD_ALIGNMENT`, `activation_alignment` | theorem input = non-vanishing kernel; generic in constants (dichotomy work); stated assumption |
| 4 | sign / Adam gain with P_eff | declared P_eff; Gaussian model | gap: P axis (positions, batch) is not a TP width; stated |
| 5 | weight-gradient and gain-gradient sums over P | BROADCAST_BACKWARD_SUM, GAIN_PARAM_GRADIENT | gap: batch / positions are not TP axes |
| 6 | init-coherent own components (tied head, shared W_q = W_k) | LINEAR_INIT_COHERENT, CONTRACT_SELF_DIAGONAL, `solve._own_scales` | derivable (Z-dot coefficient c); needs the engine's own-scale lookahead in the theorem |
| 7 | eps regimes in norm (floor_bound, crossovers, PastCrossover) | one branch at the base build; undetermined past crossover | theorem gap: Nonlin coefficients with N-dependent exponents (eps_eff = eps N^-2a); calculus extension |
| 8 | saturation (norm delta, softmax Require bounded) | Saturate, Require(BOUNDED_CHANGE) | derivable from homogeneity degree and boundedness of psi; no gap |
| 9 | radial share, kernel degeneracy (norm backward) | BOUNDED_RADIAL_SHARE (checked at base) | theorem input (Gram non-degeneracy) |
| 10 | attention scale 1/d vs 1/sqrt d (d grows) | derived via `scale=None` at delta binding | derived; agrees `tp5.md:46`, `tp1.md:78` |
| 11 | attention scale with H growing, d fixed | no 1/d source; engine differs from CompleteP Table 1 | recorded disagreement (`tests/references.py:196-204`); resolve in theory first; not mine to adjudicate |
| 12 | T growing (key / position growth, causal mask) | polynomial exponents in t, log factors ignored | theorem gap: second growing axis (multi-rate TP) and indicator masks (not iid Gaussian initial vectors) |
| 13 | exp / softmax tails, score range, row max | `SPREAD_ATTENTION`, `Tail`, `entry_tail` | theorem gap: RMS exponents do not control exp; needs a tail (max) calculus; assumption on score range |
| 14 | value / position kernel beta | `value_independence`, COHERENT_AVERAGE | input: data kernel across positions |
| 15 | attention backward counts (Cauchy-Schwarz UPPER bounds) | UPPER bound kinds in claims | gap only through T; exact at fixed T |
| 16 | fixed-size groups (qk-norm over head_dim) | refusals for statistics over fixed groups | gap: finite-d laws are outside the width limit |
| 17 | maximal update per optimizer | `step_degree`, transforms | derivable once 3, 4 and G are given; Muon has no instruction (matrix function), only the flat rank-r model |
| 18 | readout mu P | derived (built share) | agrees `tp5.md:125`; no special case |
| 19 | different fi, fo growth rates | engine allows monomial fans | gap: TP needs one n (constant ratios only); same root as 12 |

Net (candid): linear and the forward / delta of norm and attention at fixed T and a single growing width are mechanically
derivable from the Moment / Nonlin+ / MatMul decomposition, with the alignment kernels as the only genuine inputs. What the
instruction set alone does not give: (i) any axis other than width (P, T, H on separate rates, batch), (ii) tails of
non-polynomial Nonlins (exp, 1/sqrt(m+eps) near 0), (iii) N-dependent coefficients inside Nonlins (eps), (iv) the
data-kernel inputs (alignment, beta, radial share). Items (ii) and (iii) are extensions of the calculus; (i) needs mathematics
beyond NETSOR-top and NE(x)OR-top. `results/research/generic_dichotomy_r2/RESULT.md:31` agrees on (i) for softmax: "Softmax and
cross-entropy are not obstructions when the attention logits are TP scalars: d_head ∝ n with 1/n scaling and V finite".
