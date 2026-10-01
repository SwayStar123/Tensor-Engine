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
- **L4:** the Tensor Programs Master Theorem (limits). Not planned.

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
- [ ] Weaken independence to pairwise uncorrelated (strictly more general; the proofs only use it)
- [ ] Diluted / fractional sums (K_eff = K^β): the coherent-fraction model as a statement

## L2 — forward rules (`rules.forward`)
- [x] linear, random init: E[(ΣW_j x_j)²] = s²Σx_j²
- [ ] linear, zero init (grown part) — reduces to the update action items below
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
- [ ] calculus eps: Adam / Adafactor (`adam_damping`, degree 1 / 2), Muon (`orthogonal_damping`), Shampoo
  (`kronecker_damping`), grafted done and routed; SOAP's rank-one / one-sided eps (`g + _rotated`) not covered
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

## L3 — composition (research; hypotheses stated)
- [ ] Two-layer MLP at init: forward and backward scales from the per-op lemmas under independence
- [ ] Residual stack at init (CompleteP's 1/L branches): stream scale bounded over depth
- [ ] One SGD/Adam step on a two-layer net: where independence fails (Wᵀ reuse) and what replaces it

## L4
- [ ] (not planned) Tensor Programs Master Theorem
