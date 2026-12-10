# Audit A: 22 primitives vs a generic TP degree calculus

Read-only audit; nothing was run. Cited from `tensor_engine/primitives/<kind>.py` unless a path is given (shortconv is `shortconv.py`).
Papers: only `docs/papers/dit_mup.md` and `tp4b.md` were opened (quoted once below); every other TP statement is taken from
`docs/formalization.md:1012-1065` (which itself quotes the papers) and is "not checked against a source" by me.

Legend. Classes C0..C5 as in the brief (secondary class in parentheses = what happens when the named axis also grows).
F/D/B/P = forward / delta / backward / param_activation. Y = a generic degree calculus over the decomposition reproduces the
shipped rule; I = needs an extra input (alignment, eps regime, constant, premise); N = differs (section "Disagreements");
`-` = the kind has no such rule (no parameter => no P). Hook counts are by my grouping of the module's `def`s (builders,
frontend `trace`, private helpers excluded): E exponent-rule/stated, S structure (axes, layout, roles, copies, capture),
A analysis (zero/parity/invariance/dependence/tails/floors/jets), X execution (run/predict/init/first_step/lipschitz/constants/netsor),
L limit. `Primitive` has ~150 overridable hooks (`base.py:469-1480`).

## Table

| kind | class | decomposition (width axis n) | beyond-exponent content | F/D/B/P | hooks E/S/A/X/L |
|---|---|---|---|---|---|
| linear | C0 (C3: Adam/sign update; vocab/experts growing) | `y = k W x`: MatMul(W_nxn or VarDim rect), transposed MatMul for backward; update `dW = sum_t Q(g_t x_t^T)` is Moment+LinComb (SGD) or OuterNonlin r=0 (Adam) | LLN/CLT alignment (`UpdateGains(fan_in,fan_out,structure,positions,rank)`), init-coherent own row (weight reuse), zero init grown part, one-hot lookup (`LINEAR_LOOKUP`), P_eff / span-rank caps, routed members, shared/local/own channels (`PROPAGATION_SPLIT`), tied transpose | Y*/I/I/I | 10/16/13/9/1 |
| bias | C0 | LinComb(x, b), b zero or iid vector, broadcast copies | zero-init grown size, released zeros (-inf+b), copy-sum coherence in grad, slices | Y/Y/Y/I | 4/13/10/8/2 |
| act | C0 for PL fns (C4: relu backward, exp, log, 1/x) | coordinatewise Nonlin(x) | per-fn claim sets x 3 input regimes (bounded / sub-Gaussian / nonpositive / floored), `Regime` saturation of bounded-input fns, mean carried (sigmoid reflection), unit-scaling constants `second_moment_claim` | Y/I, I, I, - | 5/11/21/7/1 |
| norm | C1 (C2: group/head norm; C4: eps=0 singular; C5: batch stat) | `x / sqrt(Moment(x^2)+eps) * g`; layer: + Moment(x) centring; l2: Moment times n | eps branch (`floor_bound`, `eps_moment`, `eps_statistic`, `through_floor`), `Saturate` of the change, radial-share premise, centred constant, group entries, gain non-uniform weighting, scale invariance | Y/I/I/Y | 13/11/19/8/1 |
| add | C0 | LinComb(a,b) | orthogonality of parts (cancellation if correlated), released zeros, floors/ceilings | Y/Y/Y/- | 2/9/14/7/1 |
| gain | C0/C1 (scalar per head: C-var) | coordinatewise Nonlin(x, w), w trained or const-1 | constant init gain vs random vs grown gain, `PRODUCT_CHANGE_MOMENTS`, `MULTIPLIER_SCALE_BOUNDS`, parameter map sign | Y/I/Y/I | 3/10/11/7/2 |
| lerp | C0 | Nonlin(a, b, w) = a + w(b-a) | mean-zero random w vs grown w, `PRODUCT_CHANGE_MOMENTS`, centred copy backward | Y/I/Y/I | 3/9/7/4/1 |
| offset | C0 | LinComb(x, const) | needs E x = 0 else cancellation; recorded constant/table (coordinate-class buffer) | Y/Y/Y/- | 1/8/15/6/1 |
| mul | C0 | coordinatewise Nonlin(a,b) = ab (PL of degree 2) | `PRODUCT_CHANGE_MOMENTS` (da*db), joint-law capture (`JOINT_CAPTURE_INDEPENDENCE`), even-power floors | Y/I/Y/- | 2/9/12/5/1 |
| scale | C0 | scalar times vector; multiplier = LP variable (free) or table | `MULTIPLIER_SCALE_BOUNDS`, table entries (coordinate-class buffer), base factor | Y/Y/Y/- | 4/6/16/7/2 |
| rope | C2 | per pair Nonlin(x_a, x_b, theta_i) rotation, theta a deterministic index-dependent buffer | frequency buffer law (`buffer_law(RotaryFrequencies)`), orthogonality | Y/Y/Y/- | 1/11/8/5/2 |
| stream | C5 | identity; depth content in `forward_sums("depth")` | declared depth; accumulated change belongs to solver | Y/Y/Y/- | 2/8/9/7/2 |
| reshape | C5 | permutation / regroup / select of coordinates | injectivity (backward `Fail` if output outgrows input), `REPEATED_SELECTION`, layouts | Y/Y/Y*/- | 2/17/14/5/2 |
| expand | C2 (C3: backward over a growing copy count) | fixed linear copy map; backward = sum over copies | copy coherence (`copy_common` vs `UNCORRELATED_COPY_GRADIENTS`) | Y/Y/I/- | 3/13/9/4/1 |
| concat | C2 (parts as coordinate classes) | Nonlin(x, y, class-indicator c) | size-weighted mean square, proportional-update premise, `CONTRACTED_CONCAT_AXIS`, `CONCAT_PARTS` | Y/Y/I/- | 2/15/8/5/1 |
| contract | C1 (dh grows) / C2 (dh fixed, heads grow) | `S = factor * Moment(q (.) k) * d` per (query,key) | CLT vs coherent (`CONTRACT_SELF_DIAGONAL`, `INIT_COHERENT`), product-law/moment premises, key/query counts, bilinear centred backward | I/I/I/- | 6/7/9/6/1 |
| softmax | C2 at fixed T (C3: keys grow) | Nonlin of T score scalars (smooth map R^T->R^T), per head coordinate | `SPREAD_ATTENTION` regime (scores O(1)), `BOUNDED_CHANGE`, masks/visible keys, sharp regime O(v) | I/I/I/- | 3/8/9/5/1 |
| attend | C2 (C3: keys grow; heads grow at fixed dh) | `o = sum_s p_s v_s`: Nonlin over T x dh coordinates of p (copied over dh) and v | value independence beta (common part), coherent bound, across-overlap, `HEAD_AVERAGED_SCORES`, `ALIGNED_HEAD_CHANGE`, `COEFFICIENT_GRADIENT_INDEPENDENCE` | I/I/I/- | 6/11/7/6/1 |
| residual | C5 (depth) over C0; nGPT: C1 | `h + k*branch` repeated L blocks; nGPT: Norm of LinComb | depth CLT vs coherent (`depth_tied`, identical part, buffers differ), `GROWN_RESPONSE`, forgetting length 1/c^2, `UNCORRELATED_WRITES`, eps floor (nGPT) | I/I/Y/I | 14/15/11/9/1 |
| dropout | C4 (Borel mask; r growing: rare/large) | Nonlin(x, xi), xi iid Bernoulli input vector (per example: random scalar) | fresh-mask independence, noise channels, mask-independent gradient (approximation), desideratum r=O(1) | Y/I/N/- | 0/9/7/6/1 |
| delta_rule | C1 if T, memory fixed (C3: memory grows) | unrolled: `u <- (I - e b k k^T) Diag(a) u` = Moment over dk + LinComb + scalar*vector, T^2 slots; read = Moment | CLT vs coherent memory, `EFFECTIVE_MEMORY`, contraction desideratum, first-order change, `INTEGRABLE_READ`, gate channel laws; first_step excluded | I/I/I/- | 6/7/8/4/1 |
| shortconv | C2 (K fixed; C3: K grows) | `y = sum_{j<K} w_j (.) x^(j)`: K coordinatewise Nonlin, x^(j) = x at other positions | CLT (K/2) vs coherent (K) taps, `ACTIVATION_ALIGNMENT`, `TAP_INDEPENDENCE`, base gain 1/sqrt K | Y/I/Y/I | 3/7/8/6/1 |

`Y*` = Y plus a stated caveat (below). `Y/I` = Y for the common case, I for the stated regime.

## Notes per primitive

**linear.** Rule set `linear.py:87-153`: forward `LINEAR_INIT_FORWARD` (sigma + fan_in/2 + x), delta = update gains + `PropagationGain` of the init matrix on dx,
backward = CLT over fan_out + aligned grown part. F is the Gaussian-matrix NETSOR exponent (Y); the init-coherent branch (weight reuse, tied) is the Z-dot case
(Y only with the pivot structure). D/B/P: the aligned-vs-CLT choice is `STRUCTURE` + `BACKWARD_ALIGNMENT` + `UNCORRELATED_COPY_GRADIENTS`; in TP these are determined
by the unrolled steps (Moment of earlier vectors) at a fixed step count, so I at the calculus level and derivable only up to a step horizon.
Under Adam/sign the update is a nonlinear outer product (TP4b OuterNonlin, `claims/adam_limit.py`); tied or transposed reuse is
"open maths" per `docs/formalization.md:1064`. Most beyond-exponent content of any kind lives here (P_eff, rank cap, routed, lookup).

**bias.** `bias.py:79-84`: `ADD_FORWARD(x, sigma or grown)`, `ADD_BOUND`, `ADD_BACKWARD`, copy sum `BROADCAST_BACKWARD_SUM`. All Y up to the orthogonality premise
(`claims/elementwise.py:809-833`: exact only for orthogonal parts; correlated parts can cancel, rule is then an upper bound).
P is a sum over K copies: coherent (`K m`) vs CLT (`sqrt K s`) = `UNCORRELATED_COPY_GRADIENTS` (stated; a TP kernel Sigma(g_c, g_c') derives it).

**act.** `act.py:194-211`: one forward/delta/backward claim per registered fn, selected by input regime (`_by_fn`, `input_regime`). PL fns at Theta(1) input: Y.
Non-PL fns (exp, softplus-like growth, log, 1/x) need a derived bounded range, sub-Gaussian law or floor, else "no rule reads it" (`_unranged`, `act.py:150-164`):
that premise is an Input. relu is PL forward; its derivative is a step (C4: TP nonsmooth route, `claims/nonsmooth.py`).
Bounded-input fns (tanh, sigmoid) get `Regime(0,"input")` + `Require(DX, BOUNDED_CHANGE)`; the delta is a Lipschitz upper bound, not the exact change (see D1).

**norm.** `norm.py:181-206`. Over a growing group it is C1: x / sqrt(Moment(x^2)+eps). Head/group norms over fixed dh are C2 with the statistic a coordinatewise
function of dh vectors (so `inverse_bounded`: E 1/(m+eps) finite only for dof>2 or eps>=ms, `norm.py:70-73`). Backward `RMS_NORM_BACKWARD` is an upper bound
`g + gain - x`, exact in exponent only if the radial share cos^2 stays below c<1 (`claims/norm.py:80-111`, stated as `BOUNDED_RADIAL_SHARE`).
Delta = `Saturate(relative change, gain)`: a Lipschitz bound and the sphere bound together (a calculus carrying both a Lipschitz and a boundedness degree reproduces it).
BatchNorm/GroupNorm over the batch: batch is not a TP axis (C5 for that statistic).

**add.** `add.py:88-90`; `ADD_FORWARD` is the max of the parts' exponents for orthogonal parts (Lean identity E(X+Y)^2 = EX^2+EY^2). Y. The calculus must carry
orthogonality of components (the engine's `Dependence((0,1), sum=True)`), i.e. exponents of Gram entries, not only scales.

**gain.** `gain.py:113-120`. Forward `GAIN_FORWARD(sigma, x)` (const-1 init gain: degree add). D includes the grown gain acting on dx and `PRODUCT_CHANGE_MOMENTS`
(da*db term dropped when change <= scale): I. P = copy sum like bias.

**lerp.** `lerp.py:75-82`; backward to the start `(1-w) g` is bounded `max(g, g+sigma)` (upper bound, not exact if w ~ 1). Otherwise as gain.

**offset.** `offset.py:72-74`: `ADD_FORWARD(x, 1)`, exponent max(x,0); the Lean identity needs E x = 0 (else x = -c cancels). Table/buffer constants are coordinate-class vectors.

**mul.** `mul.py:92-95`: `MUL_FORWARD`, delta `da b + a db + da db`, backward `g * other`. Product is PL (degree 2). Constants differ by the usual E[a^2 b^2] vs E a^2 E b^2
factor (`claims/attention.py:104-107`: 3 for a Gaussian scale) but not exponents. D needs `PRODUCT_CHANGE_MOMENTS` (stated).

**scale.** `scale.py:102-104`: reuses `GAIN_FORWARD/BACKWARD` with sigma = factor K. K is an LP variable; the rule only supplies constraints. Pure Y.

**rope.** `rope.py:129-130`: `ROPE_ROTATION` forward and delta, backward = G (orthogonal). Fixed 2x2 rotations per coordinate pair with angle theta_i*pos: a deterministic
non-iid buffer vector (the engine states `buffer_law`, `rope.py:229-231`); the TP master theorem takes iid Gaussian initial vectors, so a buffer extension is an Input.

**stream.** `rulelang.identity` with `forwardPrim_stream_homogeneous` (`stream.py:106`). Bookkeeping; depth content is in `forward_sums` and the solver (`stream.py:86`).

**reshape.** `reshape.py:312-317`. Coordinate relabelling is harmless for iid coordinates; selection by fraction restricts to a coordinate subset. Backward scatter needs injectivity; repeated
selections are refused/stated (`REPEATED_SELECTION`). Positions/keys selections (`position_index`, `key_consumed`) act on non-width axes.

**expand.** `expand.py:118-122`: forward copies; backward `BROADCAST_BACKWARD_SUM` with `copies = out - in`, coherent if `copy_common`. For GQA the sum over G query heads is a
sum over a growing count when heads grow at fixed kv: coherent `n m` vs CLT `sqrt n s` (also `limit` comment, `expand.py:264-273`): the calculus needs the Gram of the copies' gradients (I).

**concat.** `concat.py:107-111`: forward = size-weighted mean square (`CONCAT_FORWARD`, exponent max over parts of scale + (size - total)/2), backward = slice of g
(equal over parts at init, proportional to the activation in training: `INPUT_PROPORTIONAL_UPDATE`). Positions concat is bookkeeping (C5).

**contract.** `contract.py:136-161`. Forward `CONTRACT_INIT_FORWARD` = a + b + d/2 + factor (CLT) or coherent (self/shared weights). In TP terms `q.k/d` is a Moment whose LLN limit
is E[Z^q Z^k]; for independent W_q, W_k that limit is 0, so the engine's d/2 is a vanishing-rate (fluctuation) statement, which the Master Theorem does not give (needs the
Otilde(n^-1/2) rate: `docs/formalization.md:1042`, Lean `claims/clt.py`). The claim also needs the conditional-moment premise (`CONTRACT_FORWARD_MOMENTS`).

**softmax.** `softmax.py:120-129`. Over fixed T it is a smooth map of T scalar scores: forward uniform when the scores vanish (spread premise `SPREAD_ATTENTION`), delta = derivative
`p (ds - <p,ds>)` for bounded ds (`Require BOUNDED_CHANGE`), backward = same map. If scores are Theta(1) after training the exponent of p is not 1/T by degrees alone (regime). C3 if T grows.

**attend.** `attend.py:160-186`. `E o^2 = (sum p)^2 m^2 + sum p^2 s^2` (`claims/attention.py:40-73`): exponent max(k+w+mean, k/2+w+noise); beta (common part of the values) is the
across-position Gram, derivable from the TP kernel only for a fixed number of positions. With heads growing at fixed head_dim the statement `HEAD_AVERAGED_SCORES` is added
(`attend.py:80-89`). The DiT paper's attention proof uses head dimension 1 and no softmax (`docs/papers/dit_mup.md:143`: "attention is written with head dimension 1 and no softmax"),
i.e. the softmax-attention step is not proved in the TP literature I opened.

**residual.** `residual.py:155-174`. Width part is LinComb (C0). The rule is a depth rule: forward `RESIDUAL_FORWARD` (L orthogonal branches: sqrt L) or coherent L if depth-tied, with a depth bound
`factor + depth/2 + branch - stream <= 0`; delta sums per-block actions coherently over L plus `GROWN_RESPONSE`. Depth is not a TP axis (TP6's rigorous results are depth limits of linear
networks, `docs/formalization.md:994-995`), so F/D are I and a theorem gap. nGPT normalised stream (`UNCORRELATED_WRITES`) adds a Norm and a 1/c^2 forgetting length.

**dropout.** `dropout.py:102-117`. At a constant rate it is a coordinatewise Nonlin(x, xi) with xi an iid Bernoulli input vector: discontinuous (C4), covered by the Borel
TP3 form (`docs/formalization.md:1057`) but not by PL master theorems. Backward `m g / q` reads the mask independent of g (`MASK_INDEPENDENT_GRADIENT`, stated approximation), which a
coordinatewise derivation would not need (g_i depends on m_i exactly). Growing ratio r (keep prob -> 0): rare large entries, RMS reading "says less" (`dropout.py:44-50`). See D3.

**delta_rule.** `delta_rule.py:202-286`. The scan is unrolled exactly (`DELTA_RULE_UNROLL`) into Moment over dk, LinComb and scalar*vector with T slots, so at fixed T it is C1 (limit comment
`delta_rule.py:815-825`). Everything beyond is assumptions: `UNCORRELATED_SCORES`, `EFFECTIVE_MEMORY` (erasure horizon Theta(dk) only certified for iid centred keys), `FIRST_ORDER_CHANGE`,
`INTEGRABLE_READ` (D2), trained memory `TRAINED_MEMORY`. An erasing scan with a growing memory is refused (`UNVALIDATED_ERASING_MEMORY`). `first_step_excluded` set (no Gaussian gradient moments).

**shortconv.** `shortconv.py:70-82`. Fixed K: K coordinatewise products with taps independent of x; CLT sum sigma + K/2 + x, coherent sigma + K + x; at fixed K both are sigma + x (Y). Growing K
(`base_counts` taps) is C3: aligned vs CLT is `ACTIVATION_ALIGNMENT`; backward needs `TAP_INDEPENDENCE` (gradient independence approximation, like TP2 BP-like but stated).

## Disagreements (candidate findings; none verified by a run)

- **D1 (act, norm; N+/upper bound).** For bounded-input fns at a growing input scale `x ~ n^a (a>0)` the true change `dx * f'(x)` is super-polynomially small (f' = sech^2), while the rule
  (`ACT_LIPSCHITZ`, `Regime`) reports `dx`. It is a Lipschitz upper bound; exact only when f'(Z) is nondegenerate (a Theta(1) input). A Lipschitz calculus agrees; a derivative calculus
  would not. (Whether the engine's `unit_constant`/exactness flags for act respect this was not checked.)
- **D2 (delta_rule, norm fixed-group; theorem gap).** Typical-coordinate limit vs L2: `INTEGRABLE_READ` (`delta_rule.py:144-155`) says a normalised read at the first position has infinite second
  moment, the gradient's mean square grows like n^(1/2) while the rule sizes from the bulk (median head). 1/|o| is not PL, so a master-theorem calculus is silent: C4, not a Y.
- **D3 (dropout; engine approximation).** Backward uses mask-independent g; exact coordinatewise g_i = l'(x_i m_i). Only constants differ at fixed r, exponents differ when r grows.
- **D4 (norm; calculus is stronger).** The radial share cos^2 = (<u,x>/n)^2 / (ms * ms_u) is a Moment of vectors in the program, so its limit is the kernel ratio Sigma_ux^2/(Sigma_uu Sigma_xx),
  derived rather than stated as `BOUNDED_RADIAL_SHARE`; the engine reports one case it could not settle: a pre-norm stream's final norm before the readout, tangential slope about -1/4
  at widths 64-256 ("open", `claims/norm.py:104-108`). A calculus must then resolve u = lambda x exactly (rank/degenerate kernel).
- **D5 (norm eps; calculus is stronger).** The engine reads the branch selected at the base build and leaves coefficients "undetermined past the crossover" (`norm.py:131-139`: "the limit,
  D^2 ~ max(m, eps), is not read"). A tropical max(m, eps) gives the exponent on both branches.
- **D6 (softmax; engine more conservative).** Delta requires `BOUNDED_CHANGE` (refuses); softmax is bounded (sum p = 1), so a saturated bound min(1, p ds) exists where the engine refuses.
- **D7 (linear, expand; theorem gap).** Tied/transposed reuse and backward-pass reuse under Adam are open for TP4b (`docs/formalization.md:1064`); the engine reads them through `init_coherent` /
  `transpose` and stated premises.

## Summary

Counts (primary class): C0 = 9 (linear, bias, act, add, gain, lerp, offset, mul, scale); C1 = 3 (norm, contract, delta_rule); C2 = 6 (rope, expand, concat, softmax, attend, shortconv);
C3 = 0 as primary but a secondary flag on 8 kinds when an axis grows (linear: experts/vocab; expand: copies; softmax, attend: keys, heads at fixed dh; delta_rule: memory; shortconv: K;
norm: batch/groups); C4 = 1 (dropout; also act backward for relu and non-PL fns, norm at eps=0); C5 = 3 (stream, reshape, residual: depth).
Derivable counts: F: Y 15, Y/I 2, I 5. D: Y 9, I 13. B: Y 12, I 9, N 1 (dropout). P: of 7 kinds with a P rule, I 6 and Y 1 (norm).
Only the zero-parameter, zero-alignment rules (bias/add/offset/scale/rope/stream/reshape forward, backward and delta) are plain exponent arithmetic.

Most common beyond-exponent content: (1) alignment / coherence choices (LLN vs CLT over fan-in, copies, keys, taps, depth, positions): in most kinds, nearly always as a stated
premise (`UNCORRELATED_COPY_GRADIENTS`, `BACKWARD_ALIGNMENT`, `ACTIVATION_ALIGNMENT`, `value_independence`...); (2) orthogonality/non-cancellation of terms (add, offset, bias, residual,
norm backward); (3) input-regime premises for non-PL or floored fns, spread vs sharp attention; (4) first-order or product-change moment assumptions (`PRODUCT_CHANGE_MOMENTS`, `FIRST_ORDER_CHANGE`);
(5) buffers/tables (rope, scale, offset) that are deterministic, not iid; (6) eps floors (norm, residual nGPT).

What the Y verdicts really need. Every shipped primitive claim is a second-moment identity with an orthogonality hypothesis (`claims/elementwise.py:809-833`, `claims/attention.py:40-73`,
`claims/norm.py:80-111`), exponent = tropical max over orthogonal components. A sound generic calculus therefore must carry, per tensor, a tropical decomposition into orthogonal
components (mean/coherent part vs noise, per source/copy/position), i.e. degrees of Gram entries, not only scales. That machinery is spread across ~15 hooks of structure/analysis
(`dependence`, `lineage`, `carried`, `copy_flow`, `invariance`, `own_gains`, `capture_*`), about 64% of the ~740 hooks (S ~230, A ~245), against E ~99, X ~136, L ~29. The exponent rule
itself is one short `rule_set` per kind; the rest is bookkeeping other passes use. A theorem-derived rule set would replace E and part of A, not S or X.

Gaps a Master-Theorem calculus does not close: (a) depth (residual, stream): not a TP axis; (b) fluctuation/vanishing-rate exponents (contract, attend CLT d/2, K/2): needs the rate theorem
(Otilde(n^-1/2)) beyond a.s. LLN; (c) non-PL (1/|o|, relu', exp, masks): Borel/nonsmooth routes only; (d) growing keys/memory/taps/copies: sums over a growing non-width axis; (e) buffers
(rope, tables) as deterministic vectors; (f) Adam/sign updates through OuterNonlin (TP4b) with tied/backward reuse still open; (g) batch statistics.

Suspected disagreements: D1-D7 above; none is a confirmed engine bug. Highest-value to examine: D2 (L2 vs bulk exponent), D4/D5 (engine weaker than the calculus on norms), D3.
