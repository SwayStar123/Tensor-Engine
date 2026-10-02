# Formalization checklist

Goal: what the engine implements is what is formally verified. Mechanism (CLAUDE.md, "Reference
material"):
- `tensor_engine/claims/` is the single source, one module per area (sums, linear, norm, attention,
  elementwise, updates, calculus, schedules, solver, composition, steps, gaussian, limits, programs, stability,
  nonsmooth, adam_limit, muon_limit, rates, rulecheck, positivity, act_lower, pairing, coefficients; registry in
  `claims/__init__.py`);
- the rules compute from it;
- the Lean statements are generated from it (`python -m tensor_engine.claims --write` writes
  `formal/TensorEngine/Generated/<Area>.lean`, `Axioms/<Area>.lean` and the root `TensorEngine.lean`);
- proofs live in `formal/TensorEngine/Proofs/<Area>.lean` (shared lemmas: `Proofs/Common.lean`); area ops
  in `formal/TensorEngine/Ops/<Area>.lean` (bridged to ℝ in `OpsReal/<Area>.lean`, evaluated by the
  `primcheck_<area>` exe, `formal/PrimCheck/<Area>.lean`);
- `tests/test_claims.py` fails on a stale generated file, a claim without a proof, or any `sorryAx`
  (per area: `pytest tests/test_claims.py -k <Area>`).

An item is checked off only when **all** of the following hold:
1. the claim is in `tensor_engine/claims/<area>.py`;
2. the rule that uses it computes from it (no literal of its own);
3. it is proved in Lean without `sorry`;
4. where an op is involved, the statement is about the executable Lean definition that a
   differential test compares with `torch_ops.py`.

Levels, after a sidechat's estimate; the first three level-2 claims took an agent ~20 minutes:
- **L1:** exponent algebra / solver.
- **L2:** each primitive as an exact finite-size moment identity under stated hypotheses. The sweet
  spot.
- **L3:** composition through a network under stated independence hypotheses. These fail in real
  training (gradients reuse W^T); that is where the engine's alignment assumptions live.
- **L4:** the Tensor Programs Master Theorem (limits). Partial (round 3): see the L4 sections.

## Infrastructure
- [x] Single-source claims, generated statements, freshness / sorry test (`test_claims.py`)
- [x] Negative control: changing a coefficient breaks the proof
- [x] Primitives as pure torch functions (`torch_ops.py`, bit-identical to the executor)
- [x] Executable Lean definitions (`Ops.lean`: linear, linearT, rmsnorm, contract, causal softmax, attend, rope) + bridge lemmas to ℝ (`OpsReal.lean`)
- [x] Ops for act (relu/tanh/sigmoid/silu/exact gelu), bias, gain, scale, mul, residual, normalized residual, lerp, offset, concat, expand, reshape (`Ops/Elementwise.lean`, differential test ≤ 1.1e-15)
- [x] Float erf for the exact GELU (`Ops.floatErf`, `Ops/Gelu.lean`: Maclaurin series for |t| < 1, Laplace's continued
  fraction for erfc on 1 ≤ |t| < 6, ±1 beyond): numeric only, within ~2e-16 of torch forward and backward on a dense
  grid (`test_lean_differential_elementwise.py`). Over ℝ gelu is x Φ(x), Φ = `cdf (gaussianReal 0 1)`
  (`act_gelu_exact`); the Float algorithm itself is not proved (as Float rounding is not, for every op)
- [x] Differential test Lean (Float) vs `torch_ops` (`primcheck`, `test_lean_differential.py`; max |diff| 2.9e-16;
  shared helpers `tests/lean_runner.py`, per-area `tests/test_lean_differential_<area>.py`)
- [x] Split claims per area (`claims/<area>.py`, `formal/TensorEngine/{Generated,Proofs,Axioms,Ops,OpsReal}/<Area>.lean`,
  `formal/PrimCheck/<Area>.lean`, per-area tests) so several agents can work in parallel; behaviour unchanged
  (derivation dump over 14 graphs x 5 optimizers x 4 assumption sets x 2 gauges x 3 training scales
  byte-identical)

## L2 — sums (behind every rule)
- [x] Sum of mean + independent noise: E[(Σ(m+ξ_j))²] = K²m² + Ks² (`sum_gains`, `init_gain`)
- [x] Weaken independence to pairwise uncorrelated (round 2): `sum_of_mean_plus_noise`, `linear_init_forward` (random x;
  W's row uncorrelated, independent of x), `linear_backward_random`, `attend_mean_plus_noise`, `contract_init_forward`,
  contract / attend backward; elementwise `add_forward`, `lerp_forward` (only ∫XY = 0), `broadcast_backward_sum`,
  `gain_param_gradient`, `residual_forward` (pairwise orthogonal, per-term second moments; equal-moment and round-1
  independent forms kept as corollaries `*_independent` / `*_of_indep` / `*_equal_moments`). `mul_forward` keeps
  independence (X, Y uncorrelated is not enough: E[(XY)²] needs X², Y² uncorrelated; tested)
- [x] Diluted / fractional sums: `equicorrelated_sum` (unit terms, pairwise correlation c: E[(Σ)²] = K + K(K−1)c, within
  a factor 2 of K + K²c); routes `rules.sum_gains` / `_effective_count`. Justifies the reading max(k − k_eff/2, k/2) for
  any K_eff ≥ 1; which c a sum has (diluted by P_eff, fraction β) stays the rule's assumption

## L2 — forward rules (`rules.forward`)
- [x] linear, random init: E[(ΣW_j x_j)²] = s²Σx_j²
- [x] linear, zero init (grown part): `linear_zero_init_grown` (the grown weight Σ dW_s acts as the sum of the update
  actions, exactly; for an aligned history = one aligned update); routes `rules.forward` (linear, zero init). Round 3,
  momentum-free (or first-step) rank-one steps dW_s = u_s v_sᵀ (sign / Adam / Muon on a batch-1 gradient): exact
  ‖Wx‖² = Σ c_s c_t ⟨u_s, u_t⟩; aligned history attains T× one step, incoherent √T×, a random history in between;
  a fixed input direction makes the grown weight exactly one update of the same structure. Assumed: that the
  accumulated sum acts like one update when the input direction varies (the alignment assumption), and anything
  about momentum / EMA steps (not rank one) or batch > 1 beyond linearity
- [x] bias / add / offset: E[(X+Y)²] = E X² + E Y² (independent, one mean zero); (x+y)² ≤ 2(x²+y²) for deltas (`add_forward`, `add_bound`)
- [x] act — relu: E[relu(z)²] = v/2 exactly (`act_relu_forward`; `constants.act_rms` reads it); tanh / silu / sigmoid / gelu:
  bounds and brackets, Lipschitz deltas, VJPs. Exact gelu (round 3): x Φ(x) with Φ' = φ, VJP = Φ + xφ, −1/4 ≤ gelu' ≤ 5/4
  (`act_gelu_exact`); in `act_bounded_forward`, `act_lipschitz`, `act_backward(_adjoint)`, `act_kernel_pos`
- [x] norm (RMSNorm): mean(out²) = g² · ms/(ms+ε) ≤ g² (uniform gain; `rms_norm_output`)
- [x] norm with a non-uniform gain: mean(out²) = (Σ g_i² w_i)·ms/(ms+ε), w_i = x_i²/Σx² convex weights
  (`rms_norm_output_nonuniform`; the rule's "gain scale" reading is exact for a uniform gain, otherwise an
  upper bound by the largest entry)
- [x] l2 norm: Σ out² = g² S/(S+ε) ≤ g², entries |g| D^-1/2 (`l2_norm_output`, `Ops.l2normGain`; routes
  `rules._l2_shift`)
- [x] gain / scale / reshape / expand: exact mean-square identities (`gain_forward`, `reshape_forward`, `expand_forward`)
- [x] add: sum of two (independent / aligned) tensors
- [x] mul (SwiGLU): E[(xy)²] = E[x²]E[y²] for independent x, y
- [x] rope: norm preservation and linearity (`rope_rotation`)
- [x] contract (scores): E[S²] = factor² d s_a² s_b² for independent mean-zero coordinates
  (`contract_init_forward`); self-contraction: E[S_qq] = factor d s² (`contract_self_diagonal`; the rule's `a is b`
  branch reads the row's largest entry, not its RMS). Round 3: with kurtosis κ, E[S_qq²] = factor²(d²s⁴ + d(κ−1)s⁴), so the
  diagonal is two-sided (relative spread √((κ−1)/d)); |S_qk| ≤ √(S_qq S_kk), so the reading bounds every entry up to the
  row-norm ratio (exact after qk-norm)
- [x] softmax: constant scores give exactly 1/(q+1) on the q+1 unmasked keys, 0 ≤ p ≤ 1 for any scores
  (`softmax_uniform_init`; row sums to 1: `causalSoftmaxRow_sum`); forward and delta read it
- [x] attend: E[(Σp v)²] = (Σp)²m² + (Σp²)s² for independent values (`attend_mean_plus_noise`)
- [x] residual: stack E[out²] = x0² + L a² s² for independent branches at init (`residual_forward`)
- [x] normalized residual (nGPT): output RMS 1 (deterministic, eps stated)
- [x] lerp, offset, concat, expand (HDiT ops)
- [x] concat as the exact size-weighted mean square, ms(cat) = Σ size_i ms_i / Σ size_i: per part scale_i +
  (size_i − total)/2, two-sided up to the number of parts (`concat_forward`, routes `rules._concat` for forward and
  delta; round 2: was the max over the parts, which over-estimates a small part at a large scale). Backward: each
  part gets its slice of g, read as g (`reshape_forward`'s slice; g's entries alike over the parts, as at init), and in
  training also g + x_i − x_cat (a downstream grown weight's part of g ∝ cat(xs)); total = the largest part's size
- [x] gain / lerp deltas: the exact product identities with the second-order terms (`gain_delta`: [σ+dx, μ+x, grown+dx];
  `lerp_delta`: + grown+db, grown+da, with a proved 7-term mean-square bound; round 2: the rules had only the
  first-order terms). Changes the learned logit scale's step from n^1/2 to 1 in `deep_transformer(logit_scale=True)`
  (pre-norm and normalized stream): its input (μP logits) is n^-1/2 at init but changes by Θ(1)

## L2 — backward rules (`rules.backward`)
- [x] linear: `Ops.linearT` is the adjoint / VJP of `Ops.linear` (`linear_backward_adjoint`, HasDerivAt);
  E[(Wᵀg)_j²] = k² s² Σ g_i² for W independent of g (`linear_backward_random`, gradient-independence
  stated as an assumption); grown aligned part (a xᵀ)ᵀ g = x (a·g) (`linear_backward_aligned`; flat / sign
  / independent structures still go through `update_gains`)
- [x] norm backward (rms and l2): `Ops.rmsnormVjp` / `l2normVjp` are the VJP (HasDerivAt); exact
  mean(dx²) = mean(u²)/(ms+ε) − T²(2 − ms/(ms+ε))/(n²(ms+ε)²), T = Σ u x, so ≤ mean(u²)/(ms+ε) with
  equality iff T = 0 (`rms_norm_backward`, `l2_norm_backward`); the rule reads the bound (over-estimates a
  radial gradient)
- [x] contract backward: `Ops.contractBackA/B` (VJP, `contract_vjp`): da_q = Σ_k dS_qk b_k over the keys,
  db_k over the queries; E[da²] = factor²((Σ dS μ)² + (Σ dS²) s²) ≤ … (Cauchy–Schwarz; coherent T², independent
  T) (`contract_backward_keys`, `contract_backward_queries`); readings are upper bounds attained when aligned
- [x] softmax backward: `Ops.causalSoftmaxBackRow` is the VJP and (symmetric Jacobian) the JVP; rows sum to 0;
  at constant scores dS = (dP − mean dP)/(q+1), Σ dS² ≤ Σ dP²/K² (`softmax_derivative`). Round 3, any scores:
  Σ dS² = Σ P_k²(v_k − D)² exactly, ≤ ¼ Σ v²; worst-case gain Θ(p_max(1 − p_max)) (upper bound and attaining v);
  random v: gain² ~ 1/(K K_eff). So the rule's −keys reading holds for spread rows (p_max = O(1/K)) and saturated rows,
  but under-estimates by up to (1 − μ) keys when p_max = K^−μ, 0 ≤ μ < 1: it assumes spread attention (engine finding 1)
- [x] attend backward: `Ops.attendBackV/P` (VJP, `attend_vjp`), mean-plus-noise second moments with
  Cauchy–Schwarz bounds (`attend_backward_values`, `attend_backward_probs`)
- [x] mul / gain / residual / expand backward

## L2 — update response (`rules.update_gains`, the optimizer calculus)
- [x] aligned update action: (a xᵀ) x = a ‖x‖² (deterministic)
- [x] independent update: E[(D x)_i²] = k² s² Σ E x_j² (`independent_update_action`)
- [x] sign (Adam) update coherence: Stein's lemma proved (`sign_stein_identity`); exact second moment, exponent reading up to constants (`sign_update_coherence`); coherent
  part ~ P_eff^-1/2 (findings: "Theory of Adam's update coherence"). Round 3, beyond step 1: for a gradient direction
  fixed across steps the executed Adam step is ρ_t sign(G) (ε = 0), so the identity holds with ρ_t² (ρ = 1 for a
  constant scale). Not covered: directions changing between steps (that this acts like a larger P_eff is a hypothesis)
- [x] flat / orthogonal (Muon): ‖Qx‖² = ‖x‖² − ‖x − QᵀQx‖² (rows orthonormal), the maximum gain on the row space (`flat_update_action`)
- [x] calculus entries (`tensor_engine/calculus.py` computes them from `claims/calculus.py`; statements are about
  the mathematical transforms, with numeric checks against the executed `torch_optim` / `torch_precond` code in
  `tests/test_claims_calculus.py`):
  - [x] Identity: SGD momentum buffer is the exact geometric sum, degree 1 in the gradient (`sgd_momentum`)
  - [x] Elementwise: executed Adam step |m̂|/(√v̂+ε) ≤ a gradient-independent constant, degree 0 (`adam_step_bound`;
    round 3: uniform in t for β1² < β2, ≈ 31.8 at (0.9, 0.999); a constant gradient gives g/(|g|+ε) exactly; one-sign
    gradients with bounded magnitude ratio make it two-sided. Zero-mean sign-flipping gradients not covered); sign
    entries ±1, scale-invariant (`sign_step`)
  - [x] Orthogonal: ‖U diag σ Vᵀ‖_F² = Σσ², = r s² when flat (`spectral_entry_scale`: −max/2 or −(fi+fo)/2). Round 3,
    how far the executed Newton–Schulz realises s = 1: orbit bounds min(3^k t, 0.68) ≤ p^k(t) ≤ min(3.4445^k t, 1.21),
    explicit step count for a band, and Frobenius bounds on the executed output. Normalisation alone gives no t_min: the
    fixed 5 steps cover a flat spectrum up to r ≈ 1.3e5 (proved), and give −rank/2 instead of 0 as r → ∞ (engine finding 2)
  - [x] Kronecker rank one: cfc f(GGᵀ) G cfc h(GᵀG) = f(λ) h(λ) G, λ = ‖G‖_F², incl. the damped root
    (`kronecker_rank_one`); full rank via the spectral power on the range (`kronecker_singular_map`,
    `gram_eigenvalue`, `flat_singular_value`)
  - [x] Rotated rank one: two-sided SOAP on a rank-one G gives the unit rank-one (a/|a|)(b/|b|)ᵀ
    (`rotated_rank_one`). Round 3, what `spread` measures: in any orthogonal bases SOAP's first step has
    ‖S‖_F² = #{nonzero rotated entries} (ε = 0; a soft count for ε > 0): r in paired singular bases of a rank-r G, up to
    r² for a flat spectrum (`eigh` mixes a repeated eigenspace), and the two sides separate exactly for a rank-one G in
    any bases; one-sided SOAP on rank one: (a/|a|) sign(b)ᵀ. The measured (0.75, 0.2) with EMA statistics is not fixed
    by this theory and stays a structural input (engine finding 5)
  - [x] Grafted: ‖(‖A‖/‖B‖) B‖_F = ‖A‖_F (`graft_norm`; spectral = Frobenius needs low stable rank, assumed)
- [x] calculus eps: Adam / Adafactor (`adam_damping`, degree 1 / 2), Muon (`orthogonal_damping`), Shampoo
  (`kronecker_damping`), grafted; SOAP (round 2: `rotated_damping`, two-sided and one-sided on a rank-one G, step 1;
  matches the executed `torch_precond` SOAP; routes `calculus.Rotated.eps`; the spread reduction is an assumption)
- [x] Newton–Schulz: the executed `orthogonalise` maps singular values exactly by the quintic (`newton_schulz_spectral`); after ≥ 5 steps they lie in [0.68, 1.21] for t ≥ 0.0028 (`newton_schulz_band`) — NOT unit; differential test ≤ 4.5e-15 (or: a bound on the singular
  values after 5 steps) — ties `orthogonalise` to the Orthogonal transform

## L2 — schedules and lr-free (`sde.py`, `torch_optim.py`)
- [x] momentum_walk closed form: Σ_ij β^|i-j| = tτ − 2β(1−β^t)/(1−β)² (exact; checked against the executed formula, a closed form with no coefficient to route)
- [x] polynomial averaging: weights (r+1)(s)_r/(T)_{r+1} exactly for natural r; sum 1, nonnegative (checked against the executed `_anytime_update`)
- [x] sde exponents: 9 claims (steps, gradient noise, normaliser, lr, injected variance, eps, wd, decoupled wd, EMA complement); `sde.schedule` computes from them
- [x] anytime rendering (`anytime_rule`, routed) and injected noise η0² t0 log((T+1)/t0) ≤ Σ η² ≤ η0²(1 + t0 log(T/t0)) (`anytime_injected_noise`)
- [x] sphere random walk: E cos = Π cos e_k exactly, ≤ exp(−Σe²/2) (`sphere_walk_cosine`). Round 3, any (momentum-
  correlated) directions: cos θ_T = 1 − ‖x_T − x_0‖²/2 exactly, and for correlations β^|i−j| torch_optim's exp(−Θ²/2)
  is right to second order; at the executed operating point the proved relative error (~2%) exceeds the confinement
  margin (~1.25%), so it justifies the form of the reference, not its use at that threshold. Concentration (typical
  angle = angle of the mean cosine) not covered; β^|i−j| for Muon's normalised directions is assumed
- [x] confinement null spread: Var/E² = 2Σv²/(Σv)² ≥ 2/D, = 2/D for equal variances (`confinement_null_spread`; torch_optim
  reads the constant). Round 3, tails: Laurent–Massart lower tail; the threshold is crossed under the null with
  probability ≤ exp(−4.5 D_eff/D) per check (e^−4.5 ≈ 0.011 for equal variances), D_eff the executed statistic's
  participation ratio (HyperP D_eff/D ≈ 0.82–0.86); Chebyshev upper tail for misses. These assume an unbiased reference;
  the measured −0.44% calibration bias dominates (engine finding 4)

## L1 — solver
- [x] Per derivation, emit an LP certificate (primal solution + dual multipliers) and check it in
  Lean with rational arithmetic: every constraint satisfied, objective optimal (maximality)
- [x] Envelope extraction: a piece set reproduces every sampled ray (certificate per derivation; `lp_certificate`, `envelope_certificate`, kernel-checked for 5 derivations, 400+ LPs verified exactly in Python)

## Rule fixes from the Tensor Programs limit (round 2)
- [x] Init coherence under weight reuse: `Assumptions.init_coherent` defaults to `provenance.init_coherence` (derived
  from the graph); a coherent linear use reads `linear_init_coherent` (x_j = c W_ij + z_j: E[y] = k c n s², exact second
  moment; reading σ + fan_in + x + factor), a coherent contract reads `contract_self_diagonal` (extended: E[a_c b_c] = ρ
  gives E[S] = factor d ρ, E[S²] ≥ its square). Tied head at init n^-1/2 → 1; unit-scaled tied / shared-QK no longer
  blow up. Assumed: the own-row component is a Θ(1) fraction of the input
- [x] Muon's rank: `Orthogonal(rank=R)` caps the update rank at min(R, fan_in, fan_out) (`flat_update_action`, any-rank
  identity proved); default R ≥ every fan (unchanged)

## Rule-level verification (`claims/rulecheck.py`, `formal/TensorEngine/Rules/`)
Both real engine bugs so far were rules.py applying a correct fact wrongly; the claims layer cannot catch that.
- [x] Executable Lean model of the rules (`Rules/Model.lean`: forward, delta in all three channels with requirements and
  emits, backward, param_activation and their helpers, all 19 op kinds; claims' coefficients generated from the
  Python claims by `tests/gen_rulecheck_claims.py`), evaluated by the `rulecheck` exe
- [x] Differential test (`tests/test_rulecheck_differential.py`): the model equals rules.py exactly on every rule call of
  the behaviour-dump derivations plus randomly shifted copies; it catches both historical
  bugs (attention backward's sum over keys, sigmoid) and a swapped contract backward when re-introduced (45,517 queries
  after the init-coherence / rank-cap change, incl. a rank-capped Muon and `solve._delta_terms`). rules.py and the model must change together
- [x] Soundness (upper bounds along rays; 124 theorems): generic `exponent_sound`, `_present`, `_prune`, `sum_gains`,
  `update_gains` per structure; per-op theorems about the model for every forward kind, delta in all channels and
  structures (incl. normalized residual, softmax), backward (incl. linear at init / non-aligned, normalized residual,
  shape ops), param_activation; `hid` discharged from the proven claim identities for linear init / coherent, rms norm,
  relu, gain, add, mul, residual stack. Graph theorems fed by the per-op theorems: forward
  (`rule_model_forward_graph_from_claims`, via an inductive of per-op hypotheses), backward (reverse order, ops reading a
  tensor in several slots), change channels (`change_graph_sound`; linear's emitted local term). The model's
  `deltaChannels` equals `solve._delta_terms` (differential test, 45,517 queries)
- [x] The whole evaluation: `Rules/Sweep.lean` models `solve._propagate` and `evaluate`'s stream loop (cap a parameter);
  the differential test compares every derivation's whole propagation (forward + three channels, final streams,
  convergence, sweep count) with solve: 131 sweeps, 45,649 queries, all equal. Proved: sweeps only grow the streams;
  a converged loop is a fixed point; with the streams computed (not assumed) every value bounds the real quantities
  given per-op hypotheses (`rule_model_evaluate_sound`); per-channel delta bridges for every op except norm;
  the rms-norm delta bridge via lower-bound propagation (per-op attainment for linear init, zero-init bias, relu, rms
  norm, stream, residual, gain, add; `evaluate_sound_lower`). Exponents are kernel-computable (structural sort, proved
  equal to the old one), so concrete corollaries state the engine's actual derived exponents as upper bounds with every
  model side condition discharged by computation and only the per-op claims about the real network as hypotheses:
  `mlp2_relu_adam_bounds` (2-layer relu MLP + Adam), `attn_plain_adam_bounds` (attention block + Adam),
  `deep_adam_bounds` (the dump's `deep` transformer + Adam: residual stream at its computed fixed point, QK-norm,
  GELU MLP, depth^-1 branches; all 22 tensors). Delta bridges for every norm (rms / l2, with or without gain); concat
  totals and the flat update's rank derived
- [x] Round 3, more concrete networks: Muon MLP, plain and rank-capped (`mlp2_relu_muon_bounds`,
  `mlp2_relu_muon_rank_bounds`, `mlpMuon_net_bounds`); nGPT's normalised stream with sphere weights
  (`ngpt_sphere_bounds`; the head's stream bound derived from per-block hypotheses by a discrete Gronwall induction,
  `gronwall_discrete`, `streamClaims_of_blocks`, `ngpt_sphere_bounds_blocks`); a concatenation feeding a norm with lower
  bounds carried through it (`cat_norm_adam_bounds`, `evaluate_sound_lowerC`)
- [x] Round 3, the stream loop: converges iff an iterate within the cap is a fixed point (`evaluateStreams_converges_iff`);
  stabilises within K(|V| + 1) + 1 sweeps when the values stay in a finite set (`iterFrom_reaches_fixed`); no
  structural cap below 80 exists (`slowStream_sweeps_40_80`: same-structure graphs need 40 and 80 sweeps), so solve
  reports a non-converged stream as an issue. The cap is a parameter: a converged run is unchanged by a larger cap
  (`evaluateStreams_fuel_mono`, `evaluate_sound_cap`); the differential test passes `solve.MAX_STREAM_ITERATIONS` (20 in
  solve) and is checked at 200 (engine finding 3). Runs past a violated require_le: sound upstream of every violation
  (`evaluate_lax_sound_upto`), not a bound downstream in general (`residual_violated_not_bound`)
- [x] Round 3, per-op hypotheses derived from the proven claims (Link3-9, LinkNorm, LinkActions, LinkContract,
  LinkNode, LinkMlp2, LinkBundles: forward, delta, backward and lower for the executed ops; sizes c·N^e with any
  constant c > 0, so fixed dimensions are allowed; concat parts still exact powers): `rule_model_mlp2_real`, a 2-layer
  relu MLP + Adam with every per-op claim discharged except the update and grown parts' actions
  (`LinLayer.Claims.actions`, assumed). Quantities at a hybrid base point (linear layers at W0, zero-initialised biases at
  their grown value). Left as hypotheses: the claims' own (each row of W0 with orthogonal entries, independent of the
  layer's input and of each channel's change: gradient independence (GIA), which FAILS for a network trained by
  backpropagation, so this is the GIA network, not the trained one), L² entries and integrability. Bundles derived for
  every `Concrete*` bundle except `AttendClaims` (attention with random weights, its change) and `ResidualClaims` (the
  residual over L blocks with its depth sums)
- Open: the trained network (dropping GIA; the TP limits of AdamLimit / NonSmooth are the route); `AttendClaims` /
  `ResidualClaims`; Adam's sign-like and grown-part actions from claims; nGPT's Σ c_l = O(1) and
  the embedding path's change lower bound (checked separately / assumed, not engine checks); raising solve's cap to 200
- Findings acted on (round 2, dump unchanged): norm delta no longer takes a componentwise min of power laws (it
  under-estimates on rays where both axes grow; now the saturated bound unless ordered); lerp backward to the start is
  max(g, g + σ) (was g); dead `gradient_sum_gain` removed

## Nondegeneracy (lower bounds; `claims/positivity.py`, `pairing.py`, `coefficients.py`; `tensor_engine/nondegeneracy.py`)
- [x] At init: per-primitive lower bounds with local side conditions (`positivity.py`: generic non-cancellation for
  nonnegatively correlated sums and strict dominance; softmax Σp² ≥ 1/K for any scores; attend noise; rms / l2 norm
  output (eps ≤ ms); lerp, offset, self-contraction, GLU product, norm and softmax backward at init; Gaussian
  kurtosis) and the ATTAINS table classifying every returned term of every rule (by role) as exact / lower / upper_only
  (192 entries: 52 / 31 / 109, gelu forward and backward now lower; completeness-tested)
- [x] In training, step 1: descent pairing ⟨G, T(G)⟩ > 0 for every executed transform on unconstrained parameters
  (SGD, sign / Lion, Adam step 1, Newton–Schulz Muon (≥ 0.68‖G‖_* in its band), Shampoo with clamped roots, SOAP step 1,
  grafting); momentum at step ≥ 2 provably need not pair; on a sphere (retraction) a step descends iff ⟨P_T G, u⟩ > 0:
  SGD does, sign / Adam / Lion / Muon steps can ascend (proved counterexample) (`pairing.py`)
- [x] Activations (`act_lower.py`): Gaussian lower bounds (1/4)min(v,1) ≤ E tanh², v/4 ≤ E silu² ≤ v/2, E relu'² = 1/2,
  E tanh'² ≥ 1/√(1+4v), E σ'² ≥ 1/(16√(1+v)), E silu'² ≥ 1/8, v/4 ≤ E gelu² ≤ v/2 and 1/4 ≤ E gelu'² ≤ 13/16 at every v
  (`act_gelu_lower`, `act_gelu_backward_lower`), E|silu| = E|gelu| = E|z|/2 (`act_abs_mean`); moment-only (any L⁴ law)
  forms; GP kernel stays > 0 for any non-zero activation; kernel-checkable rational brackets of nine Gaussian moments
  (atoms for the certificates); rational brackets of Φ over any box (`normal_cdf_brackets`, ~1e-12 for |q| ≤ 4), proved
  but not yet read by any certificate
- [x] Onset ("Θ(1) from step k") by structural zeros, and witness paths from the LP duals (`nondegeneracy.py`); an
  exact zero-init saddle (e.g. two consecutive zero matrices with zero biases) is now rejected by `derive`
- [x] Coefficient certificates (`coefficients.py`, emitter `coefficient_certificates.py`): a Lean checker for exact
  rational interval arithmetic over expression trees (sqrt, π and Gaussian-moment atoms) with a soundness theorem
  (check = true → the box is nonempty and every value lies in its bound, which excludes 0); kernel-checked instances
  for 68 limiting coefficients, nonzero over a box of O(1) constants, onset step 1: MLPs with relu / tanh / silu /
  sigmoid / gelu (8 of 9 targets each; SGD exact, Adam lower bounds at step 1, Muon matrices exact given the Newton–Schulz
  gain in its band) and deep transformer + Adam (12 of 29; its GELU MLP now certified). Validated on CPU (never an input). Lean proves the formula
  is nonzero over the box; that it is the network's limiting coefficient is composed in Python from the per-op claims
  under named assumptions (gp_limit, gradient_independence, value_independence, vanishing_logits,
  elementary_sup_bounds). Not certified (stated reasons): rows needing Gaussian-CDF integrals (relu-layer changes
  through the readout; the Φ atom exists, no certificate composes it yet), gradients summed over several uses / through
  norm backward, fixed-dim norms (qk-norm over head_dim), assumption-bound rows (depth alignment, requirements),
  steps ≥ 2

## L3 — composition (research; hypotheses stated)
- [x] Two-layer MLP at init (`mlp_init_forward`, `mlp_init_backward`). Assumed: x fixed; entries within each row of
  W1 independent, L², variance s1², symmetric marginals; W2 entries independent (all (i, j) for the backward), mean 0,
  variance s2²; W2 ⟂ W1 as matrices; backward also dy fixed (gradient independence, broken in training) and h_j ≠ 0
  a.s. Proved: W2's row ⟂ relu(W1 x) (IndepFun.comp); E[relu²] = E[h²]/2 from symmetry alone; masked W1 entries ⟂
  Wᵀdy; E[W1_jl² 1[h_j > 0]] = s1²/2 (the per-op CLT lemma does not apply at layer 1: the column is not independent
  of the mask); exact second moments. Non-vacuous: `mlp_init_{forward,backward}_gaussian` discharge every hypothesis
  on an explicit Gaussian product space. The engine's derived exponents for `mlp(1..3)` equal the composed reading
- [x] Any depth (round 3, `deep_mlp_init`): any widths, x fixed, mutually independent weight matrices, rows with
  independent L² mean-zero entries, act measurable with act² ≤ C z². Proved: W_{l+1} ⟂ h_l by a filtration argument
  (the interior-layer conditioning), the exact one-layer step and a product bound for every layer; for a flip-class act
  (act(z)² + act(−z)² = c z²: relu, leaky relu, abs) with symmetric entries the exact closed form, no Gaussianity.
  Gaussian instance discharges every hypothesis. tanh / silu get only the upper bound
- [x] Residual stack at init (`residual_depth_bound`, `residual_stream_filtration`): independent branches give
  E[out²] = x0² + L^(1−2α)c²s² exactly, bounded uniformly in L for α ≥ ½ and exceeding every bound for α < ½ (about
  the stack); routes the residual constraint of `rules.forward`. Pre-norm stream with a single-linear branch
  (W_l mutually independent): W_l ⟂ x_l proved by a filtration argument, exact one-step recursion for E ms, upper bound
  E ms(x_L) ≤ ms(x0) + c²k²s²nγ² for α ≥ ½ (equality for eps = 0); Gaussian instance on Measure.infinitePi
  (`residual_stream_filtration_gaussian`)
- [x] Real branches (round 3), pre-norm, at init, as executed: a two-layer MLP branch (`residual_mlp_stream`: blocks
  independent over l, U ⟂ V, act² ≤ C z²; branch uncorrelated with the stream, exact one-step recursion, depth-uniform
  bound for α ≥ ½; exact for a flip-class act with symmetric U, eps = 0 and an a.s. nonzero stream, which is proved for
  the Gaussian init with x0 ≠ 0; divergence for α < ½) and one causal attention head (`residual_attention_stream`: no hypothesis
  on the laws of WQ, WK, so any scores; exact per-token recursion and |ζ_t|² ≤ nγ² give the depth-uniform bound for
  α ≥ ½; upper bound only, no divergence claim since uniform attention can shrink it ~1/(t+1)). Gaussian instances for
  both. Not covered: several heads, gated MLP branches, blocks correlated by training
- [x] One SGD step on a two-layer linear net (`claims/steps.py`): exact one-step output change and rank-one VJPs
  (`sgd_step_two_layer`, HasDerivAt; vs torch autograd); after one step W2 and layer 1's output are provably NOT
  independent, E[W2_ij h'_j] = −η1k1²k2|x|²s²dy_i, and the mean of W2 h' grows like fan_in (`sgd_step_correlation`);
  W acting on dx = Wᵀdy: E z = k²ms²dy, Σ E z² = k⁴m((m+p−2)s⁴+μ4)|dy|² (any iid L⁴ law) vs k⁴s⁴mp|dy|² for an
  independent input (`transpose_reuse_action`, `transpose_reuse_mean`): routes `rules.propagation_gain` ('spectral':
  attained by dx = Wᵀdy; 'independent': `linear_init_forward`); Adam's first step on a rank-one gradient is
  sign(a)sign(b)ᵀ (`sign_rank_one_action`, validation only)
- [x] Round 3, the spectral reading for every input change: for Gaussian W of any shape, |Wu|² ≤ 64(m + p)|u|² for
  every u except with probability (9e^−8)^(m+p), so ms(z)/ms(dx) ≤ 64k²(m²/p + m) for any dx however it depends on W:
  exactly the rule's max(fi − fo/2, fi/2), tight with `transpose_reuse_action` (`transpose_reuse_spectral`; high
  probability, not expectation); any L⁴ law, in expectation, loose by min(fi, fo)/4 (`transpose_reuse_upper`, under
  two stated assumptions); a mixed change Wᵀv + e splits exactly by the backprop-correlated share ρ (spectral attained
  iff ρ is bounded below, independent iff ρ m/p = O(1); the readings differ only when fi > fo) (`transpose_reuse_mixed`,
  v fixed). Open: the exact-step identities are for a linear net, one step, one input, and dy independent of W; many
  steps of real networks are the L4 training theorems (MLP SGD, Adam, Muon, relu)

## L4 — infinite-width limits (`claims/limits.py`, `claims/gaussian.py`)
- [x] One layer exactly at finite width: Gaussian law of h, E ms(h) = σ²ms(a), Var = 2(σ²ms(a))²/m
  (`mlp_layer_concentration`)
- [x] MLP at init, single fixed input, Gaussian weights, no biases, one σ: ms(h^l) → q_l and (1/n)Σψ(h^l_i) →
  E ψ(√q_l Z) in probability as n → ∞, for continuous polynomially bounded φ, ψ (`mlp_gaussian_process_limit`;
  diagonal kernel only; rates: see L4 — rates); exponent reading = `linear_init_forward` iterated (GP init keeps Θ(1))
- [x] NETSOR master theorem, restricted: no transposes, every (square n×n) matrix used once, one input,
  pseudo-Lipschitz nonlinearities of all earlier G-vars, Gaussian weights; limit = product of independent N(0, v_k),
  v_k = σ_k² E φ_k(Z)² (`netsor_master_theorem`)
- [x] Stage 1: Gaussian conditioning as reusable lemmas (`claims/gaussian.py`, exact at finite n, distributional
  form, no regular conditional probabilities): one-sided (W = (WX)G⁻¹Xᵀ + W P_X^⊥, the two pieces independent, joint
  law of (WX, W) = that of (WX, mean + independent projected copy)), two-sided with transposes (Yang's E[W | WX, WᵀY]
  and the doubly projected copy P_Y^⊥ W̃ P_X^⊥), projection form (no rank condition), rank-one with its marginal law;
  observations stated with `Ops.linear` / `Ops.linearT`; Gaussian entries assumed (essential)
- [x] Stage 2: NETSOR with matrix reuse, no transposes (`claims/programs.py`): exact resampling at every width n of
  the joint law of all G-vars by an iid Gaussian array with Gram–Schmidt coefficients (`netsor_resample_law`; any
  number of uses per matrix, inputs may depend on the matrix's own earlier outputs); master theorem in probability
  for pseudo-Lipschitz φ, ψ with no nondegeneracy hypothesis (round 3; round 2 assumed `NonDegenerate`, nonzero limit
  pivots): repeated inputs, x and −x, zero inputs and linear dependences are included, a zero pivot read as 0⁻¹ = 0
  (`netsor_reuse_master_theorem`, via the general theorem); the limit covariance is Yang's kernel ([same matrix] E x̃^a x̃^b), incl.
  the cross-input kernel of an MLP on two inputs (`netsor_reuse_limit_kernel`). Gaussian, square n×n matrices, no
  rate; fixed-fan-in inputs are encodable as initial G-vars (fresh matrices, constant φ); 1/√n readouts not covered
- [x] Stage 3, minimal class (`FwdThenBwd`: every matrix used at most once forward, then at most once transposed:
  one forward + one backward pass at init): exact resampling at every n, a transposed use is g = b̂ x̃^s + â e (b̂ x̃^s
  = Yang's Ż term) (`netsor_transpose_resample_law`); limit in probability Z_t = b*_t x̃^s(Z) + a*_t ξ_t, not jointly
  Gaussian, with no nondegeneracy hypothesis (round 3; round 2 assumed `NonDegenerateT`; a zero forward input gives
  b* = 0) (`netsor_transpose_master_theorem`); gradient independence (GIA: independent
  Gaussians) holds when every b* = 0 (proved: e.g. backward seeded by a fresh zero-mean readout), and fails otherwise
  (converse not formalized; numeric: loss ½‖h‖², b* = σ). Single input only (a batch uses each matrix twice forward)
- [x] Stein's lemma (univariate, any v ≥ 0; standard Gaussian vector) and Yang's Ż formula for the FwdThenBwd class:
  b*_t = E[∂x̃^t/∂Ẑ_s] (total derivative; differentiable pseudo-Lipschitz φ, so relu excluded); GIA at t iff that
  expectation vanishes; = 0 for a backward signal not depending on the forward output, = σ_t for loss ½‖h‖²
  (`gaussian_stein`, `netsor_transpose_zdot`)
- [x] K4: the round-2 used-once theorem (`Limits.netsor_master`) is a corollary of the reuse theorem (law equality of
  the nested and flat presentations; limStage diagonal = √progVar) (`netsor_used_once_from_reuse`)
- [x] Stage 3, general NETSOR⊤ part I: exact resampling at every width for any forward and transposed uses in any order
  (only measurable φ) (`netsor_general_resample_law`)
- [x] Stage 3, general NETSOR⊤ part II: master theorem in probability for any forward / transposed uses in any order
  (`netsor_general_master_theorem`), exact row-map identity at every n, limit = a pseudo-Lipschitz map of a standard
  Gaussian with Ż coefficients c*_tk = E[ξ_t res_k(Z)] (not jointly Gaussian when some c* ≠ 0), with no nondegeneracy
  hypothesis (round 3; round 2 assumed `NonDegenerateG`): the moment-free case of NETSOR⊤+, which is rank stable;
  stage 2 is a special case (tr ≡ false) and the FwdThenBwd limit agrees, both as pointwise identities of the limit row
  maps, zero pivots included (`netsor_general_special_cases`);
  satisfiability witnesses incl. a formal GIA failure (`netsor_hypotheses_satisfiable`). The Stein form of c* for
  several correlated uses is not formalized
- [x] NETSOR⊤+ (Moment instructions: scalar averages as coefficients of later instructions): master theorem for
  averages and every moment (`netsor_moment_master_theorem`; φ, ψ jointly pseudo-Lipschitz, so no division by a
  moment without ε; under `RankStableG`, round 3: every use with a ZERO limit pivot has a zero empirical pivot with
  probability → 1, implied by `NonDegenerateG`). `netsor_rank_stability`: rank stability holds whenever the zero-pivot
  uses and the earlier uses of their classes do not read moments (then the relation is exact at every width), so for
  all general NETSOR⊤. `netsor_moment_master_stable` drops the rank hypothesis: φ mean-square stable (`MsStab`:
  Lipschitz, sums, Lipschitz compositions, moment-continuous coefficients, products with a bounded stable factor), ψ
  with stable averages; conclusions for degree-1 test functions and every moment, via the frozen-moment program and
  `program_stability`. Not covered: an input that is a product of two unbounded G-vars (g·g′), degree > 1 tests in the
  stable theorem, and a zero limit pivot with a nonzero empirical one in the rank-stable theorem (the limit still holds
  numerically). First-of-class pivots are nonzero iff the limit input is not a.e. 0 (`netsor_first_use_pivot`);
  Stein form c*_tk = E[∂res_k/∂ξ_t] for any number of correlated uses (`netsor_moment_zdot_stein`; the rewriting into
  Yang's Σ_j x̃^j E[∂/∂Ẑ_j] is numeric only)
- [x] One μP SGD step of an MLP with an n×n hidden matrix (forward, Wᵀ, forward again after the update): the program's
  limit and moments in probability with `NonDegenerateG` proved (`netsor_mlp_sgd_step_limit`; act, act', ℓ' Lipschitz,
  so relu excluded; ∃ y, act' y ≠ 0 and ℓ'(0) ≠ 0; the Ż term at the second forward use is nonzero); the program IS the
  executed SGD step on `Ops.linear` / `Ops.linearT` (gradients by HasDerivAt; `netsor_mlp_sgd_step_executed`); tanh with
  the logistic (or squared, y ≠ 0) loss satisfies every hypothesis and the executed output after the step converges
  (`netsor_mlp_tanh_logistic`; the Gaussian law of the weight arrays is not restated for the network form)
- [x] Later-use pivots: Gram–Schmidt in L², a use depending on a later Gaussian coordinate has a nonzero pivot
  (`netsor_later_use_pivot`); T μP SGD steps of the deep MLP (U, W and v trained; act Lipschitz, bounded, injective):
  nondegeneracy proved, every output f_0..f_T converges (`netsor_mlp_t_steps`); the T-step program is T executed SGD
  steps by induction, so the executed outputs converge (`netsor_mlp_t_steps_executed`; the Gaussian law of the initial
  arrays in network form is not restated)
- [x] Round 3, the MLP programs without round 2's pivot hypotheses (`netsor_mlp_sgd_step_limit_free`,
  `netsor_mlp_t_steps_free`, `netsor_mlp_t_steps_executed_free`): act, act', ℓ' Lipschitz and act' bounded (new) only;
  not assumed: act injective / bounded, act' never 0 / not constant, ℓ' never 0 (or ℓ'(0) ≠ 0), η ≠ 0. Degree-1 test
  averages and every moment converge; the executed output after t ≤ T steps converges (a moment, so the degree-1
  restriction does not apply to it). Discharged in Lean for tanh (gelu / silu satisfy it, not formalized)
- [x] Yang form of the Ż coefficients for any number of correlated uses: dual directions, back substitution,
  Σ_t c*_tk dir_t = Σ_j a_j x̃^j(Z) pointwise, a_j = E[∂res_k/∂Ẑ_j] (`netsor_yang_zdot`)
- [ ] Open: products of two unbounded G-vars in NETSOR⊤+ without rank stability; degree > 1 test functions in the
  stable theorem; the initial-weight law in network form (U, v from the program's arrays have iid N(0, 1) entries) is
  not restated for any MLP instance (SGD, Adam, Muon, relu); almost-sure convergence; non-Gaussian weights
- [x] Stage 4 (training), one-hidden-layer network, fixed input dimension d (`claims/programs.py` training_*): exact
  finite-n steps on the executed ops; one μP SGD step: output and feature change converge in probability to the TP4
  limit (Gaussian (Z^h, Z^h̄) with the input Gram, Z^v independent; also for any Gaussian law with that mean and
  covariance), ms(h̄' − h̄) → (ηχ̊⟨ξ,ξ̄⟩/d)² E φ'(Z^h)² > 0 when ∫ φ'² > 0 (feature learning; φ Lipschitz, relu
  included) (`training_step_mup_limit`); under NTK scaling the feature change vanishes (continuous ℓ', e.g. squared loss)
  (`training_step_ntk_contrast`); T SGD steps by a vector-parameter LLN: χ_t → χ̊_t, output and feature change converge
  to the TP4 recursion (φ, φ' Lipschitz, so relu excluded from step 2) (`training_multistep_mup_limit`); Adam's first
  step (the shipped formula, ε > 0) in μP (`training_adam_step_limit`); a fixed batch of B inputs over T SGD steps
  (`training_batch_sgd_limit`) and T Adam steps (the shipped `_adam` with EMA moments and bias correction,
  `training_adam_multistep_limit`), relu included via a sandwich argument under a no-atom hypothesis at the kink
  (proved at step 0, assumed later), all from one row-program theorem (`rowProg_limit`). The engine's μP SGD / Adam
  rules are these networks in another gauge (tests). Open: no-atom beyond step 0 in these fixed-fan-in theorems (needs
  root counting: there is no fresh Gaussian coordinate to apply Fubini to). Adam / Muon / relu on an n×n hidden matrix
  over T steps: the sections below

## L4 — stability (`claims/stability.py`)
- [x] Gaussian operator norm: an n×n iid N(0, 1) matrix has ‖W/√n‖ ≤ 8 except with probability ≤ (81e^−8)^n at every n
  (ε-net + Chernoff; no hypothesis; the sharp constant is ≈ 2, measured) (`gaussian_matrix_operator_norm`); rectangular
  form in `transpose_reuse_spectral`
- [x] Program stability: two NETSOR⊤ programs on the same matrices with abstract input maps (deterministic given n and
  the earlier G-vars; no regularity assumed): if close earlier G-vars give close inputs (mean square, in probability),
  all G-vars are close; degree-1 pseudo-Lipschitz averages transfer when the first program's mean squared row norm is
  bounded in probability (`program_stability`); quantitative form with factor 64 (`program_stability_quantitative`);
  sufficient conditions: rowwise Lipschitz inputs, a bounded Lipschitz factor times a coordinate under empirical uniform
  integrability, which the master theorem supplies by cutoffs (`program_stability_inputs`). Infrastructure
  (`Proofs/Programs/Outer/*`): a uniform conditional LLN for outer nonlinearities (1/n)Σ_j Q(R_i, R_j) → F(R_i)
  (degree-1 hypothesis), row bounds, elementwise-form regularity. Open: degree p > 1 tests (need higher moments of the
  difference); inputs neither rowwise Lipschitz nor of the product form, case by case

## L4 — non-smooth activations (relu; `claims/nonsmooth.py`)
- [x] No atoms by Fubini over one Gaussian coordinate: a G-var with a nonzero limit pivot is affine in its own ξ_j, so
  its limit law has no atom (`nonsmooth_no_atom`)
- [x] Piecewise master theorem: NETSOR⊤+ with piecewise pseudo-Lipschitz expressions (unit steps 1[κ > 0], relu' as in
  torch, steps nested in preactivations as in training), under `RankStableG` and `KinksOK` (no atom of each kink
  argument under the stage's limit law); averages (also of piecewise tests with no atom at their kinks) and moments
  converge. Direct proof by local regularity (`LocReg`) and an LLN with a random parameter; no smoothing of relu', no
  operator-norm bound (`netsor_piecewise_master_theorem`). GIA programs have a diagonal limit (`netsor_gia_diagonal_limit`)
- [x] Deep relu MLP at init, forward and backward, every hypothesis discharged (s0, σw ≠ 0): kernels s0²(σw²/2)^l and
  (σw²/2)^(j+1), fraction of active units → ½ (`netsor_relu_mlp_init`)
- [x] T μP SGD steps with relu (`netsor_relu_mlp_t_steps`): hypotheses only ℓ' Lipschitz and never 0, η ≠ 0;
  `NonDegenerateG`, the last forward pivot and `KinksOK` are proved (pivots by positive-measure residuals, Fubini;
  kinks by induction from h1_0 = ξ_0); averages, moments and the executed output after t ≤ T steps converge
- Open: no-atom beyond step 0 in the fixed-fan-in Training theorems (above); initial-weight law in network form

## L4 — Adam on n×n matrices (TP IVb; `claims/adam_limit.py`)
- [x] The shipped Adam update of a gradient history is bounded and globally Lipschitz in it (0 < β2 < 1, ε > 0; no
  condition on β1) (`adam_map_bounded_lipschitz`)
- [x] Executed shipped Adam (`EngineOptimizer` free path) on round 2's MLP (U, W n×n, v), μP lr / ε, batch 1, T steps,
  is exactly a GenX program whose events are the finite-n outer averages over the entrywise update history
  (`adam_mlp_t_steps_executed`); the limit outer functions are Lipschitz and consistent (`adam_outer_consistent`)
- [x] Limit (`adam_mlp_t_steps_limit`): act, act', ℓ' Lipschitz, act and act' bounded, 0 < β2 < 1, ε > 0, and nonzero
  pivots of the transposed uses; then the executed output and every degree-1 average of the network's trained
  quantities (h1, act(h1), h2, v, δh2) converge. Pivots discharged for η ≠ 0, act injective, act' never 0 and not
  constant, ℓ' never 0, 0 ≤ β1 < 1 (`adam_transposed_pivots`); tanh + logistic loss needs only the hyperparameter
  ranges (`adam_mlp_tanh_logistic`). ε → 0 (pure sign) is excluded
- Open: relu with Adam (not combined with the piecewise theorem yet); batch > 1; initial-weight law in network form

## L4 — Muon (`claims/muon_limit.py`)
- [x] Newton–Schulz on A C Bᵀ stays A R Bᵀ with R computed from the Gram moments only (`muon_orthogonalise_core`)
- [x] Executed Muon (free path, momentum, Nesterov) on W, μP SGD on U, v, batch 1, T steps = a NETSOR⊤+ program
  (`muon_mlp_t_steps_executed`)
- [x] Limit (`muon_mlp_t_steps_limit`): round 2's act conditions, η ≠ 0, ε0 ≥ 0, μ ≠ −1, nothing on the limit; τ*_w > 0
  and `NonDegenerateG` of a clipped program proved; executed outputs, moments and averages converge. Matches the
  engine's Muon μP exponents (lr and ε width-independent in the multiplier-free gauge). Caveat: the band [0.68, 1.21]
  needs each normalised singular value ≥ 0.0028; at step 1 of the test configuration the second is 0.0084, and
  aligned gradients or longer horizons can leave a direction below the band (engine finding 2)
- Open: initial-weight law in network form; batch > 1 (U and v take SGD steps here)

## L4 — rates (`claims/rates.py`)
- [x] MLP at init, one fixed input, Lipschitz φ (relu, tanh, gelu, ...), Gaussian weights, no biases:
  E(ms(h^l) − q)² ≤ C_l(n)/n and the same for Lipschitz test averages, L¹ forms O(n^−1/2); explicit recursion, C_l
  decreasing in n; loose (geometric in depth, measured slack 2x to 2000x) (`mlp_init_rate`)
- [x] Two inputs through the same weights: cross kernel and pair test functions at O(1/n), for φ bounded and Lipschitz
  (a proof convenience: excludes relu / gelu / silu), n ≥ 2, non-degenerate limit kernels (`mlp_pair_rate`)
- Open: unbounded φ for pairs; more than two inputs; rates for training

## Engine findings (round 3)
Recorded in `docs/findings.md`; listed here so each is traceable to the claim that found it.
1. The softmax backward / delta reading (−keys) assumes spread attention (K_eff ~ K); it under-estimates for
   intermediate p_max (`softmax_derivative`; findings 2026-10-02, now a stated assumption of the primitive).
2. Orthogonal assumes unit singular values; the fixed 5 Newton–Schulz steps give −rank/2 as r → ∞ (irrelevant up to
   ~1.3e5 proved; spectral decay is the practical gap) (`spectral_entry_scale`, `muon_mlp_t_steps_limit`).
3. With `solve.MAX_STREAM_ITERATIONS` = 20, contrived slowly converging streams are misreported (graphs of one
   structure need 40 and 80 sweeps, `slowStream_sweeps_40_80`); the Lean cap is a parameter, raising solve's to 200 is
   planned.
4. The lr-free confinement detector's reference has a −0.44% calibration bias, giving ~0.9% false triggers per check
   instead of 0.135% (`confinement_null_spread`; findings 2026-10-02).
5. SOAP's spread: theory for paired / fresh bases and the flat-spectrum count r² (`rotated_rank_one`); the measured
   (0.75, 0.2) stays a structural input.
