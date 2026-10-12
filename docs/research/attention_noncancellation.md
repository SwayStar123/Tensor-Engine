# Attention first-step Adam non-cancellation (external proof, 2026-10-12)

Source: a gpt-6-astra-pro run on the self-contained statement of todo P0 "attention backward at init" (the 7 open
coefficients mu[embed], mu[ln_attn], mu[W_q], mu[W_k], mu[W_v], mu[q_norm], mu[k_norm]). Model: one head, fixed head
dim h, K fixed attended keys, inputs X (K × n) with iid Gaussian columns of covariance S, W_q, W_k, W_v iid N(0, 1/n),
RMS-normed q and k, scores f⟨q̂, k̂⟩, first Adam step s_ε(z) = z/(|z| + ε). Not yet formalized.

## Key idea: condition on the empirical Gram matrix

H = XXᵀ/n. X ↦ XO is a symmetry of the input law, and conditional on X the projections (Q, K, V) have a law that
depends on X only through H. So, given H and the whole head-local state (including D = do, under hypothesis HL: the
law of D given X, W depends only on H, Q, K, V), the input orientation is Haar and independent of everything the head
computed. The softmax dependence is kept exactly; no fixed-signal or leave-one-out argument is needed.

## Results

- Exact identity (Theorem 1): for g = Xᵀb with b head-local, a = H_tt, ω = bᵀHb, χ = (Hb)_t, u = s_ε(g),
  B_ε = gᵀu, R_ε = ‖u‖²:
  E_rot (x_tᵀu)² = (χ²/ω²) E B_ε² + n(a − χ²/ω)/(n − 1) · E[R_ε − B_ε²/(nω)].
  Sign Adam (ε = 0): E_rot (x_tᵀ sign g)² = (1 − 2/π) n a + (2/π) n² χ²/ω.
- Damped (Lemma 2): for ε ≤ δ0 √ω, δ0 = (1 − 2/π)/16: E_rot ≥ c0 (n a + n² χ²/ω), c0 = (1 − 2/π)/8.
- Values (proposed Theorem 3), explicit constants: G_V = D (pᵀX) is rank one. With p_k ≥ α = 1/(1 +
  (K−1)e^{2|f|h}), S entrywise nonnegative, a small-ball condition on D_i given (H, Q, K) and a second-moment
  bound would imply T1 and T2 for n ≥ n0 = max(2, ⌈2(T² + tr S²)/r0²⌉), r0 = α² S_tt / 2.
  **Error in the external write-up:** it then claimed those hypotheses for D = o − y and
  D = W_Uᵀ(W_U o − y) without any hypothesis on y. This is false: y = o makes the former residual identically
  zero, and y = W_U o makes the latter identically zero. Thus neither T1 nor the positive T2 lower bound, nor the
  seven coefficient certificates, follows for the stated residual models. D = σZ satisfies the needed nondegeneracy
  only when σ is bounded away from zero in the conditioning used by the theorem.
- Limit coefficient: lim n^{-2} E(x_tᵀ s_ε(g))² = E[(χ∞²/ω∞) m(ε/√ω∞)²], m(δ) = E Z²/(|Z| + δ). For values at S = I,
  C_V(0) = 2/(πK).
- Queries / keys (S ≻ 0, K ≥ 2, f ≠ 0, h > 2): exact conditional second moments of dS for the three residual models;
  (a_Q)_i ≠ 0 and χ_K ≠ 0 almost surely (polynomial / density arguments); T1 and damped T2 with constants given by
  finite-dimensional Gaussian integrals (existential width threshold). Sign limits at S = I, K = 3:
  C_V = 2/(3π), C_Q = 2/π, C_K = 2/(3π) (simulated 0.2118, 0.6366, 0.2150 at n = 512).
- Upstream (ln_attn / embed): E‖g_x‖² ≥ ((n − r)/n) E[‖a_Q‖² + ‖c_t‖² + p_t² ‖D‖²] (r = rank X): the unobserved
  Gaussian weight components are independent after conditioning, so branch means cannot cancel the variance; also
  through an RMS-norm backward Jacobian.
- Effective uses: the coherent quantity is E[χ²/ω] (average of squared conditional overlaps), not (Eχ)²/Eω. For
  centred D, γ = Cov(x_t, g) = 0 (unconditional P_eff = ∞) although the n² term is positive. The engine's probes
  (`probes.linear_effective_positions`) already average per-realization coherence; the claim-level definition
  P_eff := S_qq w / γ² in `claims/adam_positions.py` is the unconditional one.

## Exclusions and counterexamples

T1 fails with only a conditional covariance bound (D = √n Bernoulli(1/n) Z): a small-ball condition is needed. T2
fails for residuals that select exceptionally small tested inputs. h = 1 gives zero q/k gradients (R = sign); at
h = 2 the q-gradient second moment is infinite; all attended inputs identical gives dS = 0 (the condition is two
distinct input groups, not two unmasked keys); f = 0 kills q/k.

## Scope

HL holds when everything downstream reads X only through Gaussian projections and its Gram matrix (the stated
Gaussian-positions model). Coordinatewise operations on x itself (deeper layers' inputs are activations, not
Gaussian) break exact rotation invariance; extending to the engine's deep graphs needs a Tensor-Programs-style
argument.

## Re-check status

The rotation identity and its sign specialization pass direct spherical-moment algebra. The residual-model error
above blocks the requested value theorem as stated, so it would be unsound to generate a Lean claim for it or use it
to certify the attention coefficients. The query/key and upstream bullets are consequently unverified proposals,
not established results: each depends on a nondegenerate downstream residual law and the upstream result also needs
a quantitative branch-cancellation bound. The existing Gaussian fixed-signal AdamPositions theorems do not fill
that gap because conditioning on a random head-local signal changes the coherent quantity to the conditional square.
