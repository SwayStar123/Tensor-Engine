# Blind prediction — pre-norm residual MLP, plain SGD

Written **before** model-builder inspection or running the engine. Inputs: case description, CLAUDE.md, project agent instructions and local paper references. This is a scale calculation, not a transfer theorem.

## Model and limit

Take a fixed-dimensional dense input and fixed-dimensional logits (one is enough):
  
    h₀ = U x
    zₗ = gₗ ⊙ N(hₗ₋₁) + bₗ
    uₗ = Aₗ zₗ,   vₗ = φ(uₗ)
    hₗ = hₗ₋₁ + r Bₗ vₗ,      r = L^(−α), ℓ = 1,…,L
    f = V h_L

The stream width is n; the internal width is k n with fixed k>0. N is RMSNorm or LayerNorm (nondegenerate stream, fixed numerical epsilon), φ e.g. ReLU with nonzero active fraction. No weight tying, gates, learned residual scales, dropout, clipping or optimizer state. Take both dense maps biasless and a per-channel pre-norm gain; b may be omitted. I also give predictions for ordinary biases and a possible final affine norm before V so the rows can be selected by graph structure. No learned parameters in bare normalization. Fixed data law, batch and training steps, fixed scale loss with order-one nonzero logit derivative; no averaging over n or L in the loss. Think n→∞ then L→∞, finite training time, not an arbitrary simultaneous-limit proof. All powers below are signed powers, ignoring base ratios/constants.

**Depth choice.** Primary case α=1 to keep both layers' local changes and within-branch interactions live; also predict α=1/2 for maximal random residual signal at initialization. I give the whole family rather than assuming that stability plus first-order maximality picks one endpoint.

**Gauge.** Euclidean stored parameters w, effective W = m w. My main gauge has m=1 everywhere (TP V Table 3 style); the add's r is a separate multiplier applied *once*, not an m per trainable parameter. In abc language m=n^(−a), std(w)=n^(−b), η=n^(−c) with c allowed per group; analogously for L. Thus a=0, b and c are the **negatives** of the init and LR columns below. Plain SGD means w ← w − η(∂loss/∂w + λw), the same as LR-multiplied decoupled decay here. No optimizer ε in any group. λ refers to a nonzero base decay, not a mandate to decay every parameter; a zero base stays zero.

## Derivation

1. **Forward.** Use independent centered fresh weights across indices, layers and maps, independent of the data, with finite moments, for example Gaussian; deterministic gains 1, shifts 0 also allowed. Inputs, normalized features and their nonlinear images have order-one RMS. The conditional coordinate variance of a fresh matrix times its input is its entry variance times the squared input norm. Thus std(U)=Θ(1), std(A)=std(B)=Θ(n^(−1/2)), with no L factors. Gains or biases have order-one natural scale. In particular B centers the branch conditionally, even for a noncentered φ. Independent draws give martingale differences at init, not independent streams. Variance added over L blocks is Θ(L r²), so α≥1/2; α>1/2 still leaves a nondegenerate skip.
2. **Readout.** For a hidden update of coordinate size one, aligned with the readout direction through backpropagation, the contraction is of order n times the readout entry scale. Maximal stable readout init thus takes std(V)=Θ(1/n), not 1/√n. Equivalently for a scalar logit the direct hidden gradient step is parallel to V, so a unit-RMS hidden motion can move the logit by Θ(√n ‖V‖₂). At init the *independent* random logit is only Θ(n^(−1/2)) in RMS (without output bias), allowed to vanish; a learned aligned logit can be Θ(1).
3. **Backward.** Hence stream adjoints are Θ(1/n) per coordinate, not Θ(1) unless rescaled by n. Assume order-one typical forward/backward transport through the stack: the norm Jacobian has bounded scale, its projections don't kill the generic signal, and fixed-depth branch Jacobians preserve RMS order on relevant directions. At initialization the zero-mean random Jacobian perturbations give second-moment factors of order 1+O(r²) on a typical tangent propagated forward (conditioning on the past, B is fresh); their product stays bounded. A generic independent readout then gives the backward scale. For later steps assume the correlated learned parts give bounded transport too, no additional powers or cancellations. Do not assume independence of a weight from its own backprop signal. Each adjoint *inside* the branch carries one extra r. Thus each raw gradient entry for A, B, g or a branch bias is Θ(r/n): outer product with a unit-scale feature, pointwise product with N(h), or just the adjoint, respectively. U and non-branch width-vectors get Θ(1/n), V and a logit bias get Θ(1).
4. **Update geometry.** For one example ΔW_data x = −η δ (xᵀ x) for a linear map with adjoint δ. The inner product is Θ(n) for a wide input, Θ(1) for a fixed input. This is full alignment on a training example, not CLT; assume a fixed batch doesn't cancel it. A channel parameter has no fan-in sum. Locally require Θ(1) output change outside the stack: η_U ∼ n, η_V ∼ 1/n, η_final_gain ∼ n. Within a branch require a direct Θ(1/L) change **after** r. Assume coherent accumulation of learned responses over blocks (shared error through the skip; to first order the same-example loss changes are −η‖gradient‖², all of the same sign). Hence each own-layer change before r should be
   q = 1/(L r) = L^(α−1).
   For either hidden matrix the pre-r feature change is Θ(η r), for a channel Θ(η r/n). Thus η_matrix ∼ L^(2α−1), η_channel ∼ n L^(2α−1). Indeed the squared gradient norm of one matrix is Θ(r²), of one gain Θ(r²/n); multiplying by these LRs gives Θ(1/L) for each. The two r's in the feature-response calculation are forward and backward, not two forward branch scales. Require q=O(1), so α≤1. Within-block cross terms of order r q² are no larger than 1/L; at α=1 they need not disappear. No claim that all α transfer equally well.
5. **Decay criterion (additional choice).** Match the *local action scale* of decay to the data step: ηλ should be Θ(q) inside and Θ(1) outside. For a hidden matrix, shrinking W changes its order-one output by Θ(ηλ), while an SGD step changes it by Θ(q) on its aligned input. Equivalently ‖W‖op is order one, and the rank-one change has norm Θ(n · q/n)=Θ(q). For vectors compare to their natural order-one coordinate, and for V to its order-1/n coordinates (or its order-1/√n operator norm), not the tiny independent initial logit. This gives λ_matrix ∼ L^(−α), λ_branch_vector ∼ n^(−1)L^(−α), and λ ∼ 1/η outside. This is not implied uniquely by stability. Matching **coordinate** magnitudes |λW₀| to |gradient| instead would give n^(−1/2)L^(−α) for hidden matrices (weaker feature action); keeping a constant **fractional shrink per step** would give L^(1−2α) and n^(−1)L^(1−2α) inside. These criteria differ for a reason. With exactly zero-initialized vectors there is no initial shrink; the table uses the nominal unit scale, not a first-step lower bound on decay.

## Frozen predictions

Each pair (p,d) denotes n^p L^d. Std is **stored** entry std (nominal scale for deterministic tensors); a literal constant gains/zeros initializer has zero random std, not unit noise. All rows have optimizer ε **absent**.

| Group (when present) | Init std | Forward m | SGD LR η | WD λ |
|---|---|---|---|---|
| U, input bias | (0,0) | (0,0) | (1,0) | (−1,0) |
| Pre-norm gain gₗ, shift bₗ | (0,0) | (0,0) | (1,2α−1) | (−1,−α) |
| Aₗ up | (−1/2,0) | (0,0) | (0,2α−1) | (0,−α) |
| Bₗ down | (−1/2,0) | (0,0) | (0,2α−1) | (0,−α) |
| Either branch dense bias | (0,0) | (0,0) | (1,2α−1) | (−1,−α) |
| Final norm gain or shift | (0,0) | (0,0) | (1,0) | (−1,0) |
| V, fixed-output projection | (−1,0) | (0,0) | (−1,0) | (1,0) |
| Output bias | (0,0) | (0,0) | (0,0) | (0,0) |
| Branch, not a parameter | — | r = (0,−α) | — | — |

At α=1 the branch LR and WD depth powers are +1 and −1; at α=1/2 they are 0 and −1/2. All other parameter depth powers are zero.

**Equivalent gauges.** For m → s m, w → w/s, preserve m·std, ηm² and ηλ, i.e. std → std/s, η → η/s², λ → s²λ. This follows by applying the chain rule to one SGD step. In particular, Table 8-style V has std (0,0), m (−1,0), η (1,0), λ (−1,0). A fan-in-std V instead has std (−1/2,0), m (−1/2,0), η (0,0), λ (0,0). If r is attached to the down-map output instead of the add, account for it just once. Setting a different *effective* variance is not just changing gauge.

## Source checks in the checkout

- `docs/papers/tp4.md:166–182` (TP IV Table 1) for abc signs; `docs/papers/tp5.md:67–109,177–184` (TP V Tables 3, 8, 9; scaling equivalences; App. J) for the width cross-check, multiplier symmetry and aligned contraction. Variances there are not stds.
- `docs/papers/tp6.md:11–19,29–38,78–109` (TP VI Defs. 6.1–2, Table 1, §9 caveat): hidden raw-gradient SGD LR scales as L^(α−γ) with γ=1−α at maximality, constant at α=1/2. Their block-depth-one analysis does not prove transfer for this two-map pre-norm block.
- `docs/papers/completep.md:53–57,98–109,126`: branch matrix/vector update sizes check, **not** SGD rates; its WD argument is for SignGD-like updates, not an SGD rule. `docs/papers/spectral.md:22–29,51–57` (Condition 1, Parametrization 1) checks the width operator-scale interpretation. The SGD decay criterion and the depth extension here are my assumptions/calculation, not attributed to those tables.
