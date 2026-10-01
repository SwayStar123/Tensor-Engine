# Formalization checklist

Goal: what the engine implements is what is formally verified. Mechanism (CLAUDE.md, "Reference
material"):
- `tensor_engine/claims.py` is the single source;
- the rules compute from it;
- the Lean statements are generated from it;
- proofs live in `formal/`;
- `tests/test_claims.py` fails on a stale statement or any `sorryAx`.

An item is checked off only when **all** of the following hold:
1. the claim is in `claims.py`;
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
- [ ] Ops still missing: act, bias, gain, residual, normalized_residual, l2 norm
- [x] Differential test Lean (Float) vs `torch_ops` (`primcheck`, `test_lean_differential.py`; max |diff| 2.9e-16)
- [ ] Split claims per primitive (`claims/<op>.py`, `formal/TensorEngine/<Op>.lean`) so several agents can work in parallel

## L2 — sums (behind every rule)
- [x] Sum of mean + independent noise: E[(Σ(m+ξ_j))²] = K²m² + Ks² (`sum_gains`, `init_gain`)
- [ ] Weaken independence to pairwise uncorrelated (strictly more general; the proofs only use it)
- [ ] Diluted / fractional sums (K_eff = K^β): the coherent-fraction model as a statement

## L2 — forward rules (`rules.forward`)
- [x] linear, random init: E[(ΣW_j x_j)²] = s²Σx_j²
- [ ] linear, zero init (grown part) — reduces to the update action items below
- [ ] bias: sum of input and vector (independent / one zero)
- [ ] act — relu: E[relu(z)²] = σ²/2 for z ~ N(0, σ²) (exact); gelu / silu / tanh: Gaussian-integral constants as stated bounds (`constants.py`)
- [x] norm (RMSNorm): mean(out²) = g² · ms/(ms+ε) ≤ g² (uniform gain; `rms_norm_output`)
- [ ] norm with a non-uniform gain; l2 norm (entries D^-1/2)
- [ ] gain, scale, reshape: trivial scalings
- [ ] add: sum of two (independent / aligned) tensors
- [ ] mul (SwiGLU): E[(xy)²] = E[x²]E[y²] for independent x, y
- [x] rope: norm preservation and linearity (`rope_rotation`)
- [ ] contract (scores): E[(q·k)²] = d s_q² s_k² for independent mean-zero coordinates
- [ ] softmax: uniform weights 1/T at init (zero scores); bounded otherwise (row sums to 1 proved: `causalSoftmaxRow_sum`; rule still uses a literal)
- [x] attend: E[(Σp v)²] = (Σp)²m² + (Σp²)s² for independent values (`attend_mean_plus_noise`)
- [ ] residual: x + αb (independent / coherent cases)
- [ ] normalized residual (nGPT): output RMS 1 (deterministic, eps stated)
- [ ] lerp, offset, concat, expand (HDiT ops)

## L2 — backward rules (`rules.backward`)
- [ ] linear: E‖Wᵀg‖² = s² n_out ‖g‖² for W independent of g (the init statement; the training case is L3)
- [ ] norm backward: gradient divided by the input RMS
- [ ] contract backward: dq_i = Σ_j dS_ij k_j sums over T keys (the identity that would have caught
  the attention bug); independent: T s², coherent: T² s²
- [ ] softmax backward: dS = P ⊙ (dP − ⟨P, dP⟩) with P = 1/T
- [ ] attend backward (to values): sum over queries; (to probs): sum over value dims
- [ ] mul / gain / residual / expand backward

## L2 — update response (`rules.update_gains`, the optimizer calculus)
- [x] aligned update action: (a xᵀ) x = a ‖x‖² (deterministic)
- [ ] independent update: CLT gain fan_in/2
- [ ] sign (Adam) update coherence: Stein's lemma, E[sign(Σ_p g_p x_p) x] for Gaussian inputs, coherent
  part ~ P_eff^-1/2 (findings: "Theory of Adam's update coherence")
- [ ] flat / orthogonal (Muon): U Vᵀ has unit singular values; ‖UVᵀx‖ ≤ ‖x‖, equality on the row space
- [ ] calculus entries:
  - [ ] Identity
  - [ ] Elementwise (sign entries are ±1)
  - [ ] Orthogonal (entries of a flat r-dimensional semi-orthogonal matrix)
  - [ ] Kronecker rank one ((GGᵀ)^-e G (GᵀG)^-e = λ^-2e G with λ = ‖G‖²)
  - [ ] Rotated rank one
  - [ ] Grafted
- [ ] calculus eps: each transform's damping sits next to a quantity ~ g^p (p read off the transform)
- [ ] Newton–Schulz: the executed quintic converges to the polar factor (or: a bound on the singular
  values after 5 steps) — ties `orthogonalise` to the Orthogonal transform

## L2 — schedules and lr-free (`sde.py`, `torch_optim.py`)
- [ ] momentum_walk closed form: Σ_ij β^|i-j| = tτ − 2β(1−β^t)/(1−β)² (exact)
- [ ] polynomial averaging: the recursion c_t = (r+1)/(t+r) gives weights ∝ rising factorials ~ t^r (state exactly)
- [ ] sde exponents: iso-horizon algebra (lr, wd, 1−β, eps from (e, p))
- [ ] anytime rendering: what `sde.anytime` does (and that the injected noise grows ~ log t: the audit's correction)
- [ ] sphere random walk: cos θ ≈ exp(−Θ²/2) (diffusion on S^{d-1}; probabilistic, harder)
- [ ] confinement null spread: Var(|X|²)/E² = 2/D for a D-dimensional Gaussian

## L1 — solver
- [ ] Per derivation, emit an LP certificate (primal solution + dual multipliers) and check it in
  Lean with rational arithmetic: every constraint satisfied, objective optimal (maximality)
- [ ] Envelope extraction: a piece set reproduces every sampled ray (certificate per derivation)

## L3 — composition (research; hypotheses stated)
- [ ] Two-layer MLP at init: forward and backward scales from the per-op lemmas under independence
- [ ] Residual stack at init (CompleteP's 1/L branches): stream scale bounded over depth
- [ ] One SGD/Adam step on a two-layer net: where independence fails (Wᵀ reuse) and what replaces it

## L4
- [ ] (not planned) Tensor Programs Master Theorem
