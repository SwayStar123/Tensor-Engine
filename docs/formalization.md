# Formalization checklist

Goal: what the engine implements is what is formally verified. Mechanism (CLAUDE.md, "Reference
material"):
- `tensor_engine/claims/` is the single source, one module per area (sums, linear, norm, attention,
  elementwise, updates, calculus, schedules, solver, composition; registry in `claims/__init__.py`);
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
- **L4:** the Tensor Programs Master Theorem (limits). Partial (round 2): see the L4 section.

## Infrastructure
- [x] Single-source claims, generated statements, freshness / sorry test (`test_claims.py`)
- [x] Negative control: changing a coefficient breaks the proof
- [x] Primitives as pure torch functions (`torch_ops.py`, bit-identical to the executor)
- [x] Executable Lean definitions (`Ops.lean`: linear, linearT, rmsnorm, contract, causal softmax, attend, rope) + bridge lemmas to ℝ (`OpsReal.lean`)
- [x] Ops for act (relu/tanh/sigmoid/silu; gelu has no Float erf), bias, gain, scale, mul, residual, normalized residual, lerp, offset, concat, expand, reshape (`Ops/Elementwise.lean`, differential test ≤ 1.1e-15)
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
  actions, exactly; for an aligned history = one aligned update); routes `rules.forward` (linear, zero init). For
  flat / sign / independent structures, that the accumulated sum acts like one update of that structure is assumed
- [x] bias / add / offset: E[(X+Y)²] = E X² + E Y² (independent, one mean zero); (x+y)² ≤ 2(x²+y²) for deltas (`add_forward`, `add_bound`)
- [x] act — relu: E[relu(z)²] = v/2 exactly (`act_relu_forward`; `constants.act_rms` reads it); tanh / silu / sigmoid: bounds and brackets, Lipschitz deltas, VJPs (gelu: no Float erf, not covered)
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
  (`contract_init_forward`); self-contraction: E[S_qq] = factor d s² (`contract_self_diagonal`, first
  moment only: the rule's `a is b` branch reads the row's largest entry, not its RMS)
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
  at constant scores dS = (dP − mean dP)/(q+1), Σ dS² ≤ Σ dP²/K² (`softmax_derivative`; uniform weights only:
  sharp attention gives O(dP), the rule uses −keys in both regimes)
- [x] attend backward: `Ops.attendBackV/P` (VJP, `attend_vjp`), mean-plus-noise second moments with
  Cauchy–Schwarz bounds (`attend_backward_values`, `attend_backward_probs`)
- [x] mul / gain / residual / expand backward

## L2 — update response (`rules.update_gains`, the optimizer calculus)
- [x] aligned update action: (a xᵀ) x = a ‖x‖² (deterministic)
- [x] independent update: E[(D x)_i²] = k² s² Σ E x_j² (`independent_update_action`)
- [x] sign (Adam) update coherence: Stein's lemma proved (`sign_stein_identity`); exact second moment, exponent reading up to constants (`sign_update_coherence`); coherent
  part ~ P_eff^-1/2 (findings: "Theory of Adam's update coherence")
- [x] flat / orthogonal (Muon): ‖Qx‖² = ‖x‖² − ‖x − QᵀQx‖² (rows orthonormal), the maximum gain on the row space (`flat_update_action`)
- [x] calculus entries (`tensor_engine/calculus.py` computes them from `claims/calculus.py`; statements are about
  the mathematical transforms, with numeric checks against the executed `torch_optim` / `torch_precond` code in
  `tests/test_claims_calculus.py`):
  - [x] Identity: SGD momentum buffer is the exact geometric sum, degree 1 in the gradient (`sgd_momentum`)
  - [x] Elementwise: executed Adam step |m̂|/(√v̂+ε) ≤ a gradient-independent constant (β1² < β2), degree 0
    (`adam_step_bound`, an upper bound only); sign entries ±1, scale-invariant (`sign_step`)
  - [x] Orthogonal: ‖U diag σ Vᵀ‖_F² = Σσ², = r s² when flat (`spectral_entry_scale`: −max/2 or −(fi+fo)/2)
  - [x] Kronecker rank one: cfc f(GGᵀ) G cfc h(GᵀG) = f(λ) h(λ) G, λ = ‖G‖_F², incl. the damped root
    (`kronecker_rank_one`); full rank via the spectral power on the range (`kronecker_singular_map`,
    `gram_eigenvalue`, `flat_singular_value`)
  - [x] Rotated rank one: two-sided SOAP on a rank-one G gives the unit rank-one (a/|a|)(b/|b|)ᵀ
    (`rotated_rank_one`; `spread`, one-sided and full-rank SOAP are not covered and stay unrouted)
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
- [x] sphere random walk: E cos = Π cos e_k exactly, ≤ exp(−Σe²/2) (`sphere_walk_cosine`; independent increments — momentum-correlated steps and concentration not covered)
- [x] confinement null spread: Var/E² = 2Σv²/(Σv)² ≥ 2/D, = 2/D for equal variances (`confinement_null_spread`; torch_optim reads the constant)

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
- [x] The whole evaluation: `Rules/Sweep.lean` models `solve._propagate` and `evaluate`'s stream loop (≤ 20 sweeps);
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
  totals and the flat update's rank derived. Open: concat in the graph-wide lower propagation; concrete corollaries for
  normalized (nGPT) streams and Muon; convergence of the loop (solve reports non-convergence); runs past a violated
  requirement
- Findings acted on (round 2, dump unchanged): norm delta no longer takes a componentwise min of power laws (it
  under-estimates on rays where both axes grow; now the saturated bound unless ordered); lerp backward to the start is
  max(g, g + σ) (was g); dead `gradient_sum_gain` removed

## Nondegeneracy (lower bounds; `claims/positivity.py`, `pairing.py`, `coefficients.py`; `tensor_engine/nondegeneracy.py`)
- [x] At init: per-primitive lower bounds with local side conditions (`positivity.py`: generic non-cancellation for
  nonnegatively correlated sums and strict dominance; softmax Σp² ≥ 1/K for any scores; attend noise; rms / l2 norm
  output (eps ≤ ms); lerp, offset, self-contraction, GLU product, norm and softmax backward at init; Gaussian
  kurtosis) and the ATTAINS table classifying every returned term of every rule (by role) as exact / lower / upper_only (192 entries:
  52 / 29 / 111,
  completeness-tested)
- [x] In training, step 1: descent pairing ⟨G, T(G)⟩ > 0 for every executed transform on unconstrained parameters
  (SGD, sign / Lion, Adam step 1, Newton–Schulz Muon (≥ 0.68‖G‖_* in its band), Shampoo with clamped roots, SOAP step 1,
  grafting); momentum at step ≥ 2 provably need not pair; on a sphere (retraction) a step descends iff ⟨P_T G, u⟩ > 0:
  SGD does, sign / Adam / Lion / Muon steps can ascend (proved counterexample) (`pairing.py`)
- [x] Activations (`act_lower.py`): Gaussian lower bounds (1/4)min(v,1) ≤ E tanh², v/4 ≤ E silu² ≤ v/2, E relu'² = 1/2,
  E tanh'² ≥ 1/√(1+4v), E σ'² ≥ 1/(16√(1+v)), E silu'² ≥ 1/8; moment-only (any L⁴ law) forms; GP kernel stays > 0 for
  any non-zero activation; kernel-checkable rational brackets of seven Gaussian moments (atoms for the certificates)
- [x] Onset ("Θ(1) from step k") by structural zeros, and witness paths from the LP duals (`nondegeneracy.py`); an
  exact zero-init saddle (e.g. two consecutive zero matrices with zero biases) is now rejected by `derive`
- [x] Coefficient certificates (`coefficients.py`, emitter `coefficient_certificates.py`): a Lean checker for exact
  rational interval arithmetic over expression trees (sqrt, π and Gaussian-moment atoms) with a soundness theorem
  (check = true → the box is nonempty and every value lies in its bound, which excludes 0); kernel-checked instances
  for 59 limiting coefficients, nonzero over a box of O(1) constants, onset step 1: MLPs with relu / tanh / silu /
  sigmoid (8 of 9 targets each; SGD exact, Adam lower bounds at step 1, Muon matrices exact given the Newton–Schulz
  gain in its band) and deep transformer + Adam (11 of 29). Validated on CPU (never an input). Lean proves the formula
  is nonzero over the box; that it is the network's limiting coefficient is composed in Python from the per-op claims
  under named assumptions (gp_limit, gradient_independence, value_independence, vanishing_logits,
  elementary_sup_bounds). Not certified (stated reasons): Gaussian-CDF atoms (relu-layer changes through the
  readout), gradients summed over several uses / through norm backward, gelu, fixed-dim norms, assumption-bound rows
  (depth alignment, requirements), steps ≥ 2

## L3 — composition (research; hypotheses stated)
- [x] Two-layer MLP at init (`mlp_init_forward`, `mlp_init_backward`). Assumed: x fixed; entries within each row of
  W1 independent, L², variance s1², symmetric marginals; W2 entries independent (all (i, j) for the backward), mean 0,
  variance s2²; W2 ⟂ W1 as matrices; backward also dy fixed (gradient independence, broken in training) and h_j ≠ 0
  a.s. Proved: W2's row ⟂ relu(W1 x) (IndepFun.comp); E[relu²] = E[h²]/2 from symmetry alone; masked W1 entries ⟂
  Wᵀdy; E[W1_jl² 1[h_j > 0]] = s1²/2 (the per-op CLT lemma does not apply at layer 1: the column is not independent
  of the mask); exact second moments. Non-vacuous: `mlp_init_{forward,backward}_gaussian` discharge every hypothesis
  on an explicit Gaussian product space. The engine's derived exponents for `mlp(1..3)` equal the composed reading
  (interior layer pairs rely on conditioning, not proved)
- [x] Residual stack at init (`residual_depth_bound`, `residual_stream_filtration`): independent branches give
  E[out²] = x0² + L^(1−2α)c²s² exactly, bounded uniformly in L for α ≥ ½ and exceeding every bound for α < ½ (about
  the stack); routes the residual constraint of `rules.forward`. Pre-norm stream with a single-linear branch
  (W_l mutually independent): W_l ⟂ x_l proved by a filtration argument, exact one-step recursion for E ms, upper bound
  E ms(x_L) ≤ ms(x0) + c²k²s²nγ² for α ≥ ½ (equality for eps = 0); Gaussian instance on Measure.infinitePi
  (`residual_stream_filtration_gaussian`). MLP / attention branches not covered
- [x] One SGD step on a two-layer linear net (`claims/steps.py`): exact one-step output change and rank-one VJPs
  (`sgd_step_two_layer`, HasDerivAt; vs torch autograd); after one step W2 and layer 1's output are provably NOT
  independent, E[W2_ij h'_j] = −η1k1²k2|x|²s²dy_i, and the mean of W2 h' grows like fan_in (`sgd_step_correlation`);
  W acting on dx = Wᵀdy: E z = k²ms²dy, Σ E z² = k⁴m((m+p−2)s⁴+μ4)|dy|² (any iid L⁴ law) vs k⁴s⁴mp|dy|² for an
  independent input (`transpose_reuse_action`, `transpose_reuse_mean`): routes `rules.propagation_gain` ('spectral':
  attained by dx = Wᵀdy; 'independent': `linear_init_forward`); Adam's first step on a rank-one gradient is
  sign(a)sign(b)ᵀ (`sign_rank_one_action`, validation only). Open: dy treated as independent of W; the spectral gain
  is proved attained only for dx = Wᵀdy and applied to every input change; linear net only (relu: exact without sign
  flips); one step, one input; Adam beyond step 1, Muon, many steps

## L4 — infinite-width limits (`claims/limits.py`, `claims/gaussian.py`)
- [x] One layer exactly at finite width: Gaussian law of h, E ms(h) = σ²ms(a), Var = 2(σ²ms(a))²/m
  (`mlp_layer_concentration`)
- [x] MLP at init, single fixed input, Gaussian weights, no biases, one σ: ms(h^l) → q_l and (1/n)Σψ(h^l_i) →
  E ψ(√q_l Z) in probability as n → ∞, for continuous polynomially bounded φ, ψ (`mlp_gaussian_process_limit`;
  diagonal kernel only, no rate); exponent reading = `linear_init_forward` iterated (GP init keeps Θ(1))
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
  for pseudo-Lipschitz φ, ψ under `NonDegenerate … k` (up to the horizon k, the limit pivots a later use of the same
  matrix divides by are nonzero: a hypothesis of this proof, not of the theorem; it fails e.g. for a repeated input
  followed by another use, where the stated limit still holds numerically; holds for used-once programs; non-vacuity
  example with one matrix reused at every instruction) (`netsor_reuse_master_theorem`); the limit covariance is Yang's kernel ([same matrix] E x̃^a x̃^b), incl.
  the cross-input kernel of an MLP on two inputs (`netsor_reuse_limit_kernel`). Gaussian, square n×n matrices, no
  rate; fixed-fan-in inputs are encodable as initial G-vars (fresh matrices, constant φ); 1/√n readouts not covered
- [x] Stage 3, minimal class (`FwdThenBwd`: every matrix used at most once forward, then at most once transposed:
  one forward + one backward pass at init): exact resampling at every n, a transposed use is g = b̂ x̃^s + â e (b̂ x̃^s
  = Yang's Ż term) (`netsor_transpose_resample_law`); limit in probability Z_t = b*_t x̃^s(Z) + a*_t ξ_t, not jointly
  Gaussian, under `NonDegenerateT` (`netsor_transpose_master_theorem`); gradient independence (GIA: independent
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
  Gaussian with Ż coefficients c*_tk = E[ξ_t res_k(Z)] (not jointly Gaussian when some c* ≠ 0), under
  `NonDegenerateG … K` (every use whose matrix is used again before K has a nonzero limit pivot: a proof hypothesis);
  stage 2 is a special case (tr ≡ false, proved) and the FwdThenBwd limit agrees (`netsor_general_special_cases`);
  satisfiability witnesses incl. a formal GIA failure (`netsor_hypotheses_satisfiable`). The Stein form of c* for
  several correlated uses is not formalized
- [x] NETSOR⊤+ (Moment instructions: scalar averages as coefficients of later instructions): master theorem for
  averages and every moment (`netsor_moment_master_theorem`; φ, ψ jointly pseudo-Lipschitz, so no division by a
  moment without ε); first-of-class pivots are nonzero iff the limit input is not a.e. 0 (`netsor_first_use_pivot`);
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
- [x] Yang form of the Ż coefficients for any number of correlated uses: dual directions, back substitution,
  Σ_t c*_tk dir_t = Σ_j a_j x̃^j(Z) pointwise, a_j = E[∂res_k/∂Ẑ_j] (`netsor_yang_zdot`)
- [ ] Open: relu in deep nets (needs a no-atom / sandwich argument in the general theorem); Adam on n×n matrices
  (TP IVb outer nonlinearities); removing the proof's nondegeneracy hypotheses (Yang needs none); almost-sure
  convergence and rates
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
  rules are these networks in another gauge (tests). Open: no-atom beyond step 0, Adam on an n×n matrix (TP IVb outer
  nonlinearities), deeper nets beyond one SGD step
