# P487: pivots of the two-step SGD tape of a compiled MLP-class program

Goal: decide which statement makes the master theorem's pivot premise hold for the T = 2 trained tape of every program
in the class below, and prove it. Give complete proofs. Where a claim is false, give a counterexample and the corrected
statement.

## Setting (as formalised)

**Programs.** A compiled program has a list of Gaussian initial vectors v_i (entries N(0,1), base constant κ_i ≠ 0). It
has square matrices W (entries N(0,1)), each used once forward, g = κ_W W x̃ / √n, and at most once transposed. A forward
use comes before the transposed use. The readout rows U_r (r < d) are initial vectors, and the readout is
y_r = (1/n) Σ U_r x̃_L. The loss is cross-entropy (d ≥ 2) or a traced value, so χ = ℓ′(κ_o y) ≠ 0 at every y. Rows are
expressions over G-vars, vectors and constants, built with relu, tanh or silu, their VJPs, + and ×. The backward pass
is seeded by κ_o Σ_r χ_r U_r. There is no add op: a sum of leaves arises only from biases (t + κ_b v_b, the bias passing
its gradient through unchanged) on top of an input layer (κ_i v_i) or a G-var.
- **gaussFwd:** every forward input is F(Σ distinct leaves), with F ∈ {id, relu, tanh, silu}. Each leaf is an earlier
  forward G-var or a column κ_i v_i.
- **bwdOk:** every transposed input is a base, or vjp(base, Gaussian pre-activation). A base is κ_o·seed or an earlier
  bwdOk G-var.
- Under these, every init pivot is positive (proved): forward uses read a Gaussian pre-activation, backward uses lead in
  a fresh coordinate.

**Trained tape, T = 2.** The tape is plain SGD, one example, full batch, μP. At step 1:
- a vector becomes v_i − η_i κ_i grad_i,0, where grad_i,0 is the init gradient row of the tensor its op writes;
- a forward G-var becomes Z(W x̃₁) − η_W κ_W² ⟨x̃₀, x̃₁⟩_n · dg₀, with dg₀ the input of W's transposed use;
- the seed becomes Σ_r χ₁,r U_r − η_o κ_o Σ_r χ₁,r χ₀,r x̃_{L,0}.

The learning rates η_q are nonzero reals. The tape is a NETSOR⊤+ program with moments, such as ⟨x̃₀, x̃₁⟩_n and y_r.
Each class (matrix, orientation) has exactly two uses: step 0 and step 1. The limit is the usual Gaussian-conditioning
row map, with a Cholesky pivot π_u per use.

**Premise to discharge (`pivots`).** For every use u whose matrix is used again later, at least one of these holds:
- (P1) π_u ≠ 0;
- (P2) the empirical pivot of u is nonzero with probability o(n^{-s}), for every s.

Moment stages have φ = 0 and fall under (P2) trivially. The step-0 uses are covered by the init proof. What remains is
the step-1 forward use of each matrix that also has a transposed use. TrainNoKink (no relu VJP at a kink a.s. in the
limit) and polynomial growth of every map at the limit moments are assumed.

**Proved so far.** If a class has exactly one earlier use s with π_s ≠ 0, and π_k = 0, then the input satisfies
x̃_k = c x̃_s a.e. with c = Γ_ks/Γ_ss. Moreover Z_k = c Z_s at every later stage, because the Ż coefficients cancel.

## Counterexample to "every such pivot is positive when η ≠ 0"

The network is: input layer κ_u u, plus a Gaussian bias κ_b b, then relu, then W, relu, readout, cross-entropy (d = 3).
Both vectors' gradient rows are the same d₀ = relu′(h₀)·κ_W Wᵀ dg₀/√n. So h₁ = h₀ − (η_u κ_u² + η_b κ_b²) d₀, and
η_u κ_u² = −η_b κ_b² gives x̃₁ = x̃₀ exactly. Hence π = 0, and (P2) holds because the identity is exact at every n.

## Numeric targets
The quantity is the empirical step-1 forward pivot² of W in the counterexample network, at n = 1000 / 4000, three seeds,
κ_W = κ_o = η_W = η_o = 1 unless stated.
- η_u = 1, η_b = −1, κ_u = κ_b = 1: 0, 0, 0 / 0, 0, −2e-16. Exact cancellation; ms x̃₁ ≈ 1.0.
- κ_u = 2, κ_b = 1, η_u = 0.25, η_b = −1: 0 at both widths (≤ 9e-16).
- All η = 1: 0.476, 0.460, 0.442 / 0.545, 0.471, 0.539.
- All η = 0.3: 0.054, 0.054, 0.049 / 0.062, 0.053, 0.059.
- η_b = −0.5, no cancellation: 0.038, 0.038, 0.035 / 0.044, 0.038, 0.042.

## Questions

(M1) **Positivity under one sign.** Assume every η_q > 0 (or all η_q < 0). Prove π > 0 at the step-1 forward use of
every matrix with a transposed use, or give a counterexample.
- The G-var-leaf case: a leaf g_j with π_{f1,j} > 0 is affine in its own fresh coordinate, and x̃₀ does not read that
  coordinate. Confirm that this case reduces to induction over forward uses.
- The base case is the open one. It is a pre-activation whose step-1 change is −Σ_i η_i κ_i² grad_i,0 over vector
  leaves only.
- With fan-out, grad_i,0 = d₀ + e_i, where e_i is the gradient from other readers of an intermediate tensor in the bias
  chain.
- State and prove the needed lemma: a positive combination of these cotangent rows is nonconstant on a positive-measure
  set in a coordinate (an init transposed-use or readout-row coordinate) that x̃₀ does not read. Or show that two fan-out
  branches can cancel even with one-signed η.

(M2) **Rank stability for moment-reading degenerate uses.** Without the sign premise, prove that π_u = 0 at a step-1
forward use implies an exact finite-n identity x̃_u = c x̃_s, with c read from the tape's moments, outside an event of
probability o(n^{-s}). Or give a program in the class where π_u = 0 but the empirical pivot is nonzero with
non-vanishing probability.
- The known result (degenerate uses reading no moments are exact) does not apply: x̃₁ reads ⟨x̃₀, x̃₁⟩_n and χ₀.

(M3) **Which is true and minimal.** Say which of M1 and M2 holds and which premise set is minimal. Options: one-signed η;
a syntactic check such as "no two vector leaves share a gradient row"; or none. Compare with "π = 0 only on an
algebraic subset of η".

(M4) **T > 2.** At step t ≥ 2 the seed reads U both through χ_t and through x̃_{L,t−1}. Does the induction behind M1 or
M2 extend, with the positive-pivot basis of each class's earlier uses? If it does not, give the extra statement needed.

Confirm or give a counterexample for each item. State the dependence of every constant.
