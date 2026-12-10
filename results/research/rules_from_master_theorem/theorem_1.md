# Theorem 1: a tropical-ket exponent calculus, sound in expectation, upper tier plus certified-lower tier

Read and think only; nothing run. Sources: the six inputs here; `AbsInt/{Cert,Net,Obligation}.lean` (read directly); `moment_calculus.md:53-68`.
Paper statements are not restated from memory (not checked against a source by me). Hermite/Mehler, Paley-Zygmund, Gaussian conditioning
are classical, used unchecked. "(inf)" = my inference. Exponents are of RMS entry scale; axis sizes `N^{s_a}` (`SizeTheta`).

## 0. Verdict (candid)

1. A true general theorem exists in two tiers. **Tier U (stability)**: every tensor of every program in the class has
   `E ms <= C N^{2 e+}`, with `e+` computed by tropical transfer functions. It needs only Gaussian freshness, Lipschitz/PL
   regularity and moment equivalence, no nondegeneracy. **Tier L (maximality/attainment)**: `E ms >= c N^{2 e-}`, true only
   given per-node nondegeneracy certificates, and an *input* after step 0 unless the certificate is a computed nonzero constant.
2. The Master Theorem (MT) is almost NOT used by the proof. Exponent transfer for Gaussian MatMul, coordinatewise maps, sums and
   Moments is finite-N and elementary (Gaussian conditioning, Minkowski, Cauchy-Schwarz, Jensen, Paley-Zygmund); it must hold at
   POLYNOMIALLY different axis sizes, where MT with transposes is false (`master_theorem_scope.md` (d): (N,N^2) average exactly
   N(0,1)). MT's role is to *discharge Tier-L certificates* (limit constants, Z-dot, kernels) on proportional-axis rescaled programs.
3. Natural home: AbsInt. The theorem is `absint_of_kinds` with ~10 *instruction* obligations replacing 50 proved + 64 open *kind*
   obligations, plus new domain fields (Gram/ket record, mean exponent).
4. Coverage: 26 of 44 kinds with no named input, 17 with named inputs, 1 not at all (section 7). Nothing on depth growth, batch/duration,
   crossovers, logs, top-k; ~87% of per-primitive Python (census.md section 4) is untouched.

## 1. Decisions: class, quantity

**D1 Quantity: finite-N expected mean square** `q_x(N) = E (1/|x|) sum x_i^2`, as AbsInt `Conc`/`Holds` (`Net.lean:96`, `Cert.lean:54`:
`lo N^{2 val e} <= q <= hi N^{2 val e}` for `N >= N0`). Why not the a.s. TP limit of `n^-e ||x||^2/n`: (i) MT is per fixed program with
n-independent scalars and a.s. limits are often 0, which gives an upper bound, never Theta; (ii) exponent multipliers `N^-a`, growing
fan-in sums and unequal axis rates are outside GenX; (iii) the shipped claims, `reads_sound`, `graph_sound` and every certificate are
already stated for this quantity; (iv) finite-N constants are the checkable object. Cost: expectation is not typical size. Bridge
(Cor. 3): upper bound -> `O_P` by Markov; lower bound -> positive probability by Paley-Zygmund when the entry fourth moment is
certified (`Law.m4`, `Cert.lean:22`), never w.h.p. without a concentration input (`formalization.md` 2344, via scope (b).4).

**D2 Program class 𝒫.** Finite lists (K instructions, T training steps unrolled, depth L fixed) over typed axes with monomial sizes.
Randomness: independent Gaussian weights/vectors `N(0, s^2 N^{2 sig})`, each tensor tagged with its draws (`Cert.deps`, `Net.lean`);
optional independent Bernoulli/other fresh *factors* appearing only multiplicatively (dropout). Instructions:
- `MM(W,x)` / `MM^T(W,g)`: Gaussian matrix, any use pattern (conditioning handles reuse, tying, transposes).
- `Co(phi; x_1..x_k; theta)`: coordinatewise map of k same-axis tensors; class Lip (|phi(t)-phi(s)| <= L|t-s|) or PL_p, with *profile*
  `(a0, ainf, phi0)` = order of vanishing at 0, polynomial growth degree at infinity, phi(0)!=0 flag (act's ~24 per-fn claim sets become
  profile data). Discontinuous phi allowed only in a fresh factor (mask).
- `Mo(psi; x..; a)`: `(1/n_a) sum_a psi(x_a..)` (Moment) and unnormalised `Sum_a`.
- `Li(P)`: fixed linear structure (permutation, copy, selection, gather, window, fixed-coefficient sum/cumsum, rotation), carrying
  `||P||_op`, `||P||_F`, a fan-in/out profile and injectivity (class A kinds).
- `Bl(phi; b)`: map on blocks of fixed arity b (fixed-T softmax, fixed-group norm, fixed-K conv) = `Co` on a product axis.
- Optimizer instructions `Upd_SGD, Upd_Adam, Upd_Muon` (section 5), each a map from gradient histories to `Delta W`.
Excluded: nonlinear maps over a *growing* set (softmax over T^t keys, top-k, max, growing sinkhorn rows, nonlinear scans), growing
depth/batch/duration, non-Gaussian init, eps = 0, nonentrywise optimizers other than Muon's spectral bound.

## 2. Abstract domain: the tropical ket

TP represents a vector as `Z^x = Zhat + sum_k c_k Z^{v_k}` (fresh part plus Dot/Stein components along earlier vectors). The abstract
value keeps the *exponents of that decomposition*, not only a scale (this is exactly the "exponents of Gram entries / orthogonal
components" the audits asked for, audit_A.md:154-158):

`x# = ( e+, e-, nu, K, D, Lw )` with
- `e+` upper RMS exponent; `e-` lower (`-inf` = none; two-sided iff `e- = e+`), each a piecewise-linear function of the axis exponents `s`
  (valid along every ray of a cone, as AbsInt "every ray");
- `nu_a`: exponent of the *mean part along axis a* (coherent part). `e+ = max(nu_a, fluct)`. Without `nu` a centred vector pooled over
  a grows spuriously (the moment_calculus.md:68 "centring before pooling" counterexample);
- `K = { (v_k, c_k) }`: coherent components, i.e. source tensors of the program and coefficient exponents; the remainder is the noise
  term with exponent `e_noise` and flag `UNC_a` (entries uncorrelated along axis a);
- `D`: draw set (`Cert.deps`); components with disjoint draw sets and one centred are orthogonal in expectation;
- `Lw`: law fact `Law`-style: `m4` (or `hc_p`, the order-p moment-equivalence ratio, a small extension of `Law.m4`/`gmix`).
Plus a **Gram table** `gam(x,y)`: exponent of `|<x,y>|/dim`, default `-inf` for orthogonal, upper-bounded by `e_x+e_y` (Cauchy-Schwarz),
= `e_x+e_y` only when certified aligned.
**Alignment (LLN vs CLT) is not an input at init**: orthogonality / UNC / Hermite rank are derived from `D`, `K`, `phi`; the CLT bound is
valid whenever the record says orthogonal, the coherent bound always. After a parameter update the Gram of update-built components is an
input unless computed (section 5).

## 3. Transfer functions (RMS exponents; fi, fo = log-size exponents of input/output axis; `e_x` scale of x)

Local lemmas (all finite-N; "exact" = two-sided with equal constants).

| instr | forward | change `delta` | backward (VJP) | param gradient |
|---|---|---|---|---|
| `MM(W,x)`, W fresh to x | `sig + fi/2 + e_x` exact (`E||Wx||^2 = s^2 ||x||^2 fo`) | `max(MM(W0,dx) fresh, DeltaW x)` | see `MM^T` | `e_g + e_x` per entry, upper by hc/CS; exact if g,x entries independent |
| `MM^T(W,g)`, `g = G(Wx,u)` Co-function of `z=Wx` and draws independent of W | conditioning on `z`: `W^T g = (I-Pi) part + x(z.g)/||x||^2`. Fresh part `sig + fo/2 + e_g` exact. Dot part `<= sig + fo - fi/2 + e_g` (CS on `z.g`), `= sig + fo/2 - fi/2 + e_g` if Stein coefficient `E d_z G = 0` | `W0^T dg` same; coherent part via Gram | same family | `x g^T` |
| `Co(phi)` unary Lip, input `e_x` | `<= e_x` if `phi(0)=0` and `<= max(0,e_x)` else; `>=`: profile: `a0 e_x` (`e_x<0`), `ainf e_x` (`e_x>0`) | `min( e_dx + (a-1)e_x , forward-profile at max(e_x,e_dx) )` (Lipschitz and range bound) | `+ (a-1)e_x` profile of `phi'`, `-inf` if `phi'` super-polynomially small (tanh at large scale: D1 of audit_A) | none |
| `Co` product `a*b` (PL_2) | `<= e_a+e_b` using `m4` (CS); exact if joint law factorises | `max(da b, a db, da db)` terms | `g * other` | -- |
| `Mo(psi=x^2, over a)` | `m = ms(x)`, exact for nonneg psi (Jensen + Paley-Zygmund with `m4`) | `d(ms) <= 2 e_x e_dx`-type, via Co | `psi'` Co | -- |
| `Mo(psi signed)` | mean `nu` if `E psi != 0` certified, else fluct `e_psi - s_a/2` **only if** UNC_a and orthogonal draws; else `e_psi` (Minkowski) | same on `dpsi` | Co | -- |
| `Sum_a` / `Li` sum | `max` over orthogonal comps of `comp + s_a/2`; coherent comps `+ s_a`; always `<= + s_a` | same | transposed copy | `P` count: coherent `P`, uncorrelated `P/2` |
| `Li(P)` | `<= e_x + log||P||_op` (RMS-adjusted); exact for isometries (permute, rotate); copy/gather by injectivity | same | `P^T`, `scatter` | -- |
| `Bl(phi;b)` fixed b | `Co` on product axis (b-fold constants) | same | same | -- |

Co-transfer of **Gram** (derived alignment): for a conditionally Gaussian pair with normalised correlation `rho = N^{-r}`, Mehler gives
`Cov(phi(a),phi(b)) = sum_k c_k^2 rho^k`, so `gam_out = e_out + k*(gam_in - e_a - e_b)` with `k` the first Hermite order with `c_k != 0`
(k=0: mean product; odd phi: k odd). `c_k` are Gaussian integrals (quadrature; "constants come from theory"). This is the derivable
content of `act` "alignment/parity" and `Parity` (inf: the engine's `init_parity` is this Hermite rank for the 0/1 case).

Lemma hypotheses: H_fresh (draw independence in `D`/`K`; Gaussian conditioning, exact at any axis ratios); H_reg (Lip: none; PL_p: `hc_{2p}`); H_gram (Tier L).

## 4. Theorem statements

**Theorem 1 (U).** Let Pi in 𝒫, all weights Gaussian, all instruction hypotheses H_fresh, H_reg hold, `eps > 0` wherever a divisor or Adam
denominator occurs (eps may scale as `N^{e_eps}`), T, L, K fixed. Then for every tensor x of Pi, including activations, T-step changes,
VJP vectors, parameter gradients and update tensors, there are `C, N0` depending only on Lipschitz/hc constants, K, T, term counts with
`E ms(x_N) <= C N^{2 e+_x}` for `N >= N0`, along every ray of the cone where the exponents are linear; `e+` is the table's value, the min over
all applicable valid bounds (coherent, and CLT when orthogonal). *Proof shape*: induction along the DAG = `absint_of_kinds`
(`Obligation.lean:22`) with `KindSound` replaced by instruction lemmas (products via CS and `m4`, Minkowski for sums).

**Theorem 2 (L).** Add nondegeneracy certificates `Nz(x)` for the nodes in x's cone: (a) no leading-term cancellation (leading terms of a
sum are orthogonal, or one dominates, or the sum of leading *coefficients* is a certified nonzero constant), (b) profile conditions
(`phi'` nonzero on a set of positive probability: "act injective / act' never 0" `Soundness.Hyp`), (c) kernel conditions: every Gram
used as aligned has `gam = e_x+e_y` (non-vanishing normalised correlation), (d) rank stability (H4): Gram of the conditioning
constraint vectors has smallest eigenvalue at its trace scale, (e) lower-tail small-ball for each divisor Moment, `P(m < theta E m) <= eps_N/m`.
Then `E ms(x) >= c N^{2 e-}` with `e-` the same table read as lower bounds and `e- = e+` at every node where only exact lemmas were used.
`c` is explicit given the certificate constants.

**Corollary 3.** Under Thm 1, `ms(x) = O_P(N^{2e+})` (Markov). Under Thm 2 and `m4(x) <= M N^{4e}`: `P(ms(x) >= (c/2) N^{2e-}) >= c^2/(4M)`
(Paley-Zygmund), not 1-o(1). Convergence of probability to 1 needs a concentration input; MT supplies it at proportional axes (section 6).

**Corollary 4 (what the LP needs).** The engine's constraints (activations, gradients, changes `<= 0`) are Tier U; its desiderata ("update
moves output Theta(1)") are lower bounds = Tier L. With only Tier U the LP optimum is stable but possibly not maximal; this is the
`Soundness` split `EndGoal = maximal /\ LexMax` (scope (b).1) and why alignment stays a stated premise.

## 5. Update exponents per optimizer (fixed T, per parameter `W in R^{fo x fi}`, `P` = positions x batch in the sum)

Let `e_g, e_x` be gradient-side and input RMS exponents; `grad = e_g + e_x` per entry per sample (Thm 1 gradient row).
- **SGD**: `DeltaW = -lr sum_p u_p x_p^T`. Entry `lr + e_g + e_x + {P, P/2}` (aligned/uncorrelated sum over p; derived: uncorrelated
  across p only if the sample draws are independent and tensors centred, else upper `P`). Action `DeltaW y = -lr sum_p u_p <x_p,y>`:
  upper `lr + P + e_u + e_x + e_y + fi` coherent (CS); `fi/2` in place of `fi` when `<x_p,y>` is certified orthogonal. Degree 1 in the
  gradient: lr exponent couples to gradient exponent (SGD linear). Tier L: needs the Gram `gam(x_p,y)` aligned (input after step 0).
- **Entrywise Adam / sign**: `|m_ij|/sqrt(v_ij) <= C` pathwise (beta-geometric bound) and `|m|/(sqrt v + eps) <= min(C, |m|/eps)`.
  Update entry `<= lr + min(0, grad - e_eps)`: **eps tracks the quantity it is added to = tropical min** (rigorous in Tier U, no
  nondegeneracy). Action by Minkowski/CS: `lr + min(0,grad-e_eps) + fi + e_y` coherent; CLT `fi/2` when `sign(m_ij)` is uncorrelated
  with `y_j`. P_eff: `max(fi - p/2, fi/2)` needs the position-axis statement; **input** (`SIGN_UPDATE_COHERENCE`), because
  P is a sample count, not a TP width (worked_derivations.md:127-130). Tier L: entries nonatomic with `|m|/sqrt v` bounded below
  (needs a typical-spread input), eps > 0. eps = 0 is excluded: `adam_eps0_two_step_counterexample` (`formalization.md` 1363, via scope (c)).
- **Muon**: with polar factor `O` and Newton-Schulz band singular values `<= s_max` (1.21 in the Lean entry), `||DeltaW y||_2 <= lr s_max ||y||_2`
  **deterministically** (operator norm), i.e. RMS `lr + (fi - fo)/2 + e_y`. This is a Tier-U theorem needing no probability.
  Tier L needs `y` aligned with the gradient's row span and the band caveat (each normalised singular value `>= 1/500`, `formalization.md` 1697 via scope).
- Weight decay stays as in the engine (outside the theorem). Named inputs: `gam` of update-built vs new inputs after step 0; `P_eff`; spread of `|m|/sqrt v`.

## 6. Which part is provable from what

| component | route | status |
|---|---|---|
| Gauss `MM` fresh forward, exact | `AbsInt/Obligations.lean:72-81` `obl_linear_fresh_gaussian` (proved) | in Lean |
| `MM^T` with Dot (conditioning), `W` reuse/tying across steps | Gaussian conditioning, finite N, any ratios. MT only identifies the *limit* Z-dot: `netsor_zdot_identification` (`Proofs/Programs.lean:203`), `netsor_bplike_master_as` | new Lean (small); MT can discharge `c_Stein` at proportional axes |
| `Co` Lip / PL transfer, products, Moment of squares | elementary; mostly in `Obligations*`/`Kinds` already (act 3 obligations, mul, add) | partly in Lean |
| Mehler/Hermite Gram transfer, conditionally Gaussian pre-activations | exact conditionally on previous layer's Gram; Gram concentration at proportional axes = `master_initial_ae`, `netsor_moment_master_joint_pl` (O(n^-2)) | new Lean; MT used |
| nondegeneracy certificates (limit constants `E psi(Z) != 0`) | MT limit at rescaled proportional programs (`master_initial_ae`, `netsor_moment_master_complete`; training: `adam_mlp_t_steps_limit`, `muon_mlp_t_steps_limit`, `batch_*`) | per-architecture today; generic closure is new |
| composition over the DAG | `absint_of_kinds`, `absint_step_of_kinds`, `Conc/ConcE` | in Lean; extend `Cert` with `nu`, Gram, `hc_p` |
| rule language / certificates | `reads_sound`, `graph_sound`, `Core/Cert.lean` `certified` | reuse; the table is a `RuleSet` |
| growing-fan-in nonlinear (softmax over T^t, top-k, norm over growing set with tails), sinkhorn rows growing | none | **new maths**: second large dimension, tails, log factors (`Theta~`) |
| nondegeneracy closure under training (kernels after step t) | none; step-1 vanishing limits exist (`attention_adam_step1_pivot_vanishes`) | **new maths / input** |
| rank stability (H4) beyond K=1 constraint | `RankStableG` (class A), `netsor_rank_stability_general` (exact, square) | partial |
| depth growth, batch, duration, crossovers, eps->0 | `DepthRay` only for specific stacks; `sde` not TP | **new maths**, separate theories |
| non-Gaussian init, G10 reuse | open | excluded |
| faithfulness: kind = its decomposition | `Ops` vs `torch_ops` differential, `Primitive.limit` tape | needs per-kind table + differential |

## 7. Coverage of the 44 kinds (from audit_A/B; "full" = exponent rules derivable with only Gaussian/hc/fixed-size hypotheses)

- **Full (26)**: linear (Dot case fo>fi included, section 8), grouped (G fixed), act (Lip/PL profiles; exp/log/1/x need a range input, so
  those fns are "given input"), add, bias, score_bias, offset, scale, gain, lerp, mul, dropout (fresh mask, fixed rate), scan (fixed
  extent), shortconv (fixed K), stream, stop_gradient, zero, unfold, spatial_pool (avg; max is PL), spatial_transform, reshape,
  concat, rope (orthogonal `Li`), feature_reduce (`Mo`), depth_stack, keymask window/blocks. Delta/B/P are Tier U; Tier L needs certificates.
- **Given named inputs (17)**: norm (floor_bound / eps branch is tropical `max(m,eps)`, derived; radial share = Gram non-degeneracy; lower
  tail of m), contract (derived CLT/self-diagonal via Gram table; input: trained alignment), softmax (`SPREAD_ATTENTION`: bounded score
  range is an input for the uniform exponent), attend (value kernel beta = Gram input), pool, sink_softmax (bounded sink logit), mix,
  feature_softmax (fixed N, no joint growth), sinkhorn (fixed rows, `BOUNDED_LOGITS`), delta_rule (fixed T/memory; erasure horizon),
  expand (backward over copies needs copy Gram), position_reduce (position kernel `INDEPENDENT_POSITIONS`), and the fixed-L depth
  family residual, hyper_residual, depth_push, stream_map, depth_read (fixed n; per-block width part derived, depth premises
  `depth_tied`, `TRANSPORT` stay stated).
- **Not covered (1)**: route (top-k selection, flip margin law, `E max_N` order statistics). Also uncovered *regimes*: keymask topk
  mode, softmax/feature_softmax with growing keys/experts, sinkhorn rows growing, delta_rule erasing with growing memory, depth_read past
  n ~ width, fixed-group norm negative moments (`E 1/m = inf` below dof 3). By regimes: ~19 full, ~9 not covered (adversary.md section 3; inf).

## 8. Instantiations (derivations from the table, then comparison with `worked_derivations.md`)

**Linear `y = k W x`, W fresh.** Forward: `MM` exact, `sig + fi/2 + x + k` = shipped LINEAR_INIT_FORWARD. Zero init: `y = k DeltaW x`; SGD
`lr + gain(G) + x + k`, G in `{fi, fi/2, ...}` per Gram record = shipped delta. Backward: `MM^T` fresh part `sig + fo/2 + g + k` = shipped
LINEAR_BACKWARD_RANDOM; **new content**: Dot part `<= sig + fo - fi/2 + g + k` (CS) or `sig + fo/2 - fi/2 + g + k` (Stein 0). Compare
with CLT part: Dot <= CLT iff `fo <= fi`. So the shipped backward is sound for `fo <= fi` unconditionally, and for `fo > fi` (vocab head,
`d_ff = N^2`, expand) needs `c_Stein = 0` or a Dot term. This sharpens worked_derivations.md "disagreement 2" from a vague suspicion to
a condition (inf; not run). Maximal update: Adam entry `lr + min(0,grad-e_eps)`; with `eps << grad`, `mu = lr`, `lr + fi + x + k = 0` =
shipped. Readout (fo fixed, hidden change built through W_u^T): built term `sig + fi - fo/2 + dz + k` beats CLT, forcing `sig <= -fi - dz - k`:
derived as in worked_derivations.md row "readout", no special case. Disagreements: none beyond the Dot condition.

**RMSNorm `y = g (.) x / sqrt(m+eps)`, `m = Mo(x^2)`.** Forward: pathwise `ms(y) = g^2 m/(m+eps)` (no limit used); `E[m/(m+eps)] in
[1/2 min(1,E m/eps)*P0, min(1, E m/eps)]` where `P0 = (1-theta)^2/M` from Paley-Zygmund (`m^2 <= mean x^4` by Jensen, so `E m^2 <= M (E m)^2`
from `m4`). Exponent `g + min(0, x - e_eps/2)`: equals shipped RMS_NORM_OUTPUT on the m>>eps branch and **also gives the m<<eps branch and the
crossover tropically**, where the engine reads one branch at base and reports undetermined past it (audit_A D5; derivation is
a calculus extension, not new analysis; inf: requires `Co` with N-dependent coefficient exponent, which the table already has).
Change: `Saturate` = min(Lip, sphere bound), derived (row `Co`). Backward: `J = (g/sqrt(m+eps))(I - x x^T/(n(m+eps)))` is a contraction
times `g/sqrt(m+eps)`: Tier U `g_u + gain - max(x, e_eps/2)`, needs `E 1/(m+eps) <= c/max(m,eps)` = lower-tail of m (small-ball), which holds
for growing groups of conditionally Gaussian x (chi^2 tails) and is open for general deep stacks (the missing inverse-moment bound,
`formalization.md` 2764). Tier L needs the radial share `< 1` (Gram determinant), derived from the Gram table, stated as
`BOUNDED_RADIAL_SHARE` in the engine; the one case the Gram cannot decide is the pre-norm final norm (audit_A D4, open). Fixed-group norm:
excluded (negative moments). Gain gradient: `P` sum, input as in SGD.

**Softmax attention, regime A (d = width grows, T, H fixed).** `contract`: `s = k sum_c q_c k_c`; fresh independent `q,k` with UNC along c gives
`E s^2 = k^2 d ms_q ms_k` exactly, so `e_s = k + d/2 + a + b` = CONTRACT_INIT_FORWARD; shared/same-input (`q=k`) Gram record gives `+d` and row
max for the diagonal. After a step `<dq,k>` aligned: `k + d`; `Delta <= 0` gives `k = -d` (1/d scale) derived through the free multiplier,
equals the engine's `scale=None` path. `softmax` (fixed T): Lipschitz map, `e_p <= -t` and `delta <= Delta s - t` are Tier U for any scores
(`p_k <= 1`, row-sum 1; Jacobian norm <= 1/2). The *uniform* `-t` exponent (and Tier L) needs the score-range hypothesis: `p_k in [e^{-2M}, e^{2M}]/T`,
M = score sup; this is `SPREAD_ATTENTION`, an input; Tier U tightens the engine's `BOUNDED_CHANGE` refusal to `min(1, p ds)` (audit_A D6).
`attend`: `o = sum_s p_s v_s`; `E o^2 = (sum p)^2 m^2 + sum p^2 s^2` is the `Mo/Li` sum row: mean (common part, Gram input beta) plus noise
`v - t/2` = ATTEND_MEAN_PLUS_NOISE. Backward to probs `g + v + d/2` (orthogonal) or `+d` (aligned) = shipped (CS upper bound, attained only
aligned). All agree with shipped at fixed T. Not derived: T growing (log factors: AbsInt `ms >= H_T/T^2`), H growing at fixed head_dim (no `Mo`
over a growing axis; the CompleteP Table 1 disagreement `tests/references.py:196-204` stays), tails (`exp` needs max, not RMS).

## 9. Weakest hypothesis and how it is false

**Weakest: Tier-L nondegeneracy after step 0, i.e. "alignment kernels / leading coefficients do not vanish at the exponent where the calculus
places them", together with the genericity of the user's O(1) base constants.** It is an *input* in my theorem, so the theorem is not false
for it; but the claim "the engine's coefficient is maximal/Theta" is false exactly where it fails:
1. *Constant-locus cancellation (tropical blindness).* `y = (1/(s^2 fo)) W^T W x - x`: Dot part of `W^T(Wx)` is `x * (z.z)/(||x||^2 s^2 fo) = x(1+O(fo^{-1/2}))`,
   so `x`-components cancel exactly at that constant and the true scale is the fluctuation, smaller than `max(x, CLT)`. A degree calculus
   sees equal exponents, never the coefficient `1-1`. The theorem needs "leading coefficient polynomial in the base constants is not identically
   zero" and deciding that involves transcendental Gaussian-integral coefficients (identity testing): open (`EXACT_CANCELLATION`, onset.py).
2. *Time-dependent kernels.* `formalization.md` 1873 (via scope (e).5): attention "limit scores are still 0 after one SGD step and nonzero after
   two"; `attention_adam_step1_pivot_vanishes`. A step-1 theorem with certificate `gam = e_x+e_y` for `<dq,k>` would be false at step 1 and true at
   step 2; the engine's steady-state reading (`TRAINED_ALIGNMENT`) differs. So certificates must be indexed by step and cannot be hoisted out of T.
3. *Ill-conditioned conditioning (H4).* Multi-step Dot components use `(X^T X)^{-1}` of the constraint vectors; if two coincide up to `N^{-r}`
   and `g` is non-smooth, coefficients may be amplified by `N^{r}`. Smooth `G` gave O(1) in my hand K=2 check (inf): no explicit counterexample, but
   this is the likeliest theorem-level falsification (cf. TP1-3 rank-stable `+` theorems false as printed, scope (a)).
Also false if hypotheses are dropped: `eps = 0` Adam at T = 2 (`adam_eps0_two_step_counterexample`); MT used at (N, N^2) with transposes (CE 21); `1/m` on a fixed group.

## 10. Next step (not run): extend `Cert` with `nu`/Gram/`hc_p`, prove the ~10 instruction lemmas, discharge `KindSound` for the 26 "full" kinds by composition, diff derived
rules against `Gen.lean` with `tp/compare.py`. Not claimed: lower bounds without certificates; growing T, L, batch, keys, heads; depth; logs.
