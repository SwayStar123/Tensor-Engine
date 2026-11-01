"""Two-matrix identity residual blocks: first-step SGD linearization and Gaussian initialization energy.

The non-lazy scale verdict of derive_for is not a lower bound on CompleteP's Taylor remainder.
"""
from .core import Claim, claim_exports

AREA = "BlockDepthTwo"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.BlockDepthTwo.HalfProbability",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")

BLOCK_DEPTH_TWO_HALF_SGD = Claim(
    name="block_depth_two_half_sgd",
    used_by="derive_for(two-matrix identity residual graph, SGD): alpha=1/2, hidden lr eta",
    statement=("At alpha=1/2, the output difference between one coordinate-gradient SGD step on all hidden matrices "
               "and its blockwise linearization tends to zero in probability on growing joint rays satisfying "
               "the explicit Gaussian bounds L q_spec^n -> 0 and L^2 (5 exp(-4))^n -> 0; n=L is included. "
               "The normalized learning rate is eta, residual multiplier c0/sqrt(L), hidden matrices are iid "
               "Gaussian normalized by sqrt(n), and deterministic input/readout have bounded RMS and are fixed. "
               "The loss is differentiable with bounded derivative. Initial interval control and the "
               "within-block product error are derived from the Gaussian law; no gradient or output rate is assumed."),
    terms=(),
    lean_identity="""
∀ (anet t c0 η H K : ℝ), 0 < anet → 2 * anet < 1 → 0 < t →
  0 < c0 → 0 ≤ K → 0 ≤ H →
  ∀ (nN LN : ℕ → ℕ), Tendsto nN atTop atTop → Tendsto LN atTop atTop →
  Tendsto (fun N => (LN N : ℝ) *
    ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0) →
  Tendsto (fun N => (LN N : ℝ) ^ 2 * (5 * Real.exp (-4)) ^ nN N) atTop (𝓝 0) →
  ∀ (ℓ : ℝ → ℝ), Differentiable ℝ ℓ → (∀ f, |deriv ℓ f| ≤ H) →
  ∀ (u v : (N : ℕ) → BlockDepthTwo.Vec (nN N)),
  (∀ N, Programs.ResNet.nrm (u N) ≤ K) → (∀ N, Programs.ResNet.nrm (v N) ≤ K) →
  ∀ ε : ℝ, 0 < ε →
  Tendsto (fun N => Programs.matsLaw (2 * LN N) (nN N)
    {W | ε ≤ BlockDepthTwo.halfLossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0)
""",
)

BLOCK_DEPTH_TWO_SGD_JOINT = Claim(
    name="block_depth_two_sgd_joint",
    used_by="derive_for(two-matrix identity residual graph, SGD): tests/test_claims_block_depth_two.py",
    statement=("At alpha=1, the output difference between one coordinate-gradient SGD step on all hidden matrices, "
               "at learning rate eta L, and its blockwise linearization tends to zero in probability. "
               "Hidden matrices are iid Gaussian, "
               "normalized by sqrt(n); deterministic input and readout are fixed and have bounded RMS. "
               "The scalar loss is differentiable with bounded derivative. Width and depth grow jointly with "
               "L q^n tending to zero for the explicit Gaussian spectral-tail constant q. This proves no "
               "lower bound on total output change, no all-time laziness, and no trained-time stability at alpha=1/2."),
    terms=(),
    lean_identity="""
∀ (anet t c0 η H K : ℝ), 0 < anet → 2 * anet < 1 → 0 ≤ t →
  0 ≤ c0 → 0 ≤ K → 0 ≤ H →
  ∀ (nN LN : ℕ → ℕ), Tendsto nN atTop atTop → Tendsto LN atTop atTop →
  Tendsto (fun N => (LN N : ℝ) *
    ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ nN N) atTop (𝓝 0) →
  ∀ (ℓ : ℝ → ℝ), Differentiable ℝ ℓ → (∀ f, |deriv ℓ f| ≤ H) →
  ∀ (u v : (N : ℕ) → BlockDepthTwo.Vec (nN N)),
  (∀ N, Programs.ResNet.nrm (u N) ≤ K) → (∀ N, Programs.ResNet.nrm (v N) ≤ K) →
  ∀ ε : ℝ, 0 < ε →
  Tendsto (fun N => Programs.matsLaw (2 * LN N) (nN N)
    {W | ε ≤ BlockDepthTwo.lossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0)
""",
)

BLOCK_DEPTH_TWO_INIT_ENERGY = Claim(
    name="block_depth_two_init_energy",
    used_by="derive_for(two-matrix identity residual graph, SGD): forward/backward initialization scale",
    statement=("For iid normalized Gaussian hidden matrices, identity activation and alpha>=1/2, "
               "the expected mean-square forward state and loss-free adjoint at every depth lie between their "
               "boundary energies and exp(c0^2) times those energies. This is initialization stability in "
               "expectation, not a two-sided probability bound or trained-time stability."),
    terms=(),
    lean_identity="""
∀ (n L : ℕ), 0 < n → 0 < L → ∀ (c0 α : ℝ), 1 / 2 ≤ α →
  ∀ (u v : BlockDepthTwo.Vec n) (k : ℕ), k ≤ L →
  let c := c0 * (L : ℝ) ^ (-α)
  (Programs.Stab.ms u ≤ ∫ W, Programs.Stab.ms
    (BlockDepthTwo.netX c (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) u k)
      ∂Programs.matsLaw (2 * L) n) ∧
  (∫ W, Programs.Stab.ms
    (BlockDepthTwo.netX c (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) u k)
      ∂Programs.matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * Programs.Stab.ms u ∧
  (Programs.Stab.ms v ≤ ∫ W, Programs.Stab.ms
    (BlockDepthTwo.netD c L (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) v k)
      ∂Programs.matsLaw (2 * L) n) ∧
  (∫ W, Programs.Stab.ms
    (BlockDepthTwo.netD c L (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) v k)
      ∂Programs.matsLaw (2 * L) n) ≤ Real.exp (c0 ^ 2) * Programs.Stab.ms v
""",
)

BLOCK_DEPTH_TWO_CORRELATION = Claim(
    name="block_depth_two_correlation",
    used_by="the SGD two-layer product in claims/steps.py, instantiated with the executed residual-network adjoint",
    statement=("At Gaussian initialization the squared normalized pairing between the two-matrix branch "
               "and its loss-free downstream adjoint has exact expectation "
               "ms(u) ms(v) (1+c^2)^(L-1)/n. The prefix and suffix are executed network states; "
               "their exclusion of the two local matrices is proved, not an independence premise."),
    terms=(),
    lean_identity="""
∀ (n L : ℕ), 0 < n → ∀ (c : ℝ) (u v : BlockDepthTwo.Vec n) (l : ℕ), l < L →
  (∫ W, BlockDepthTwo.corr (BlockDepthTwo.gaussA W l) (BlockDepthTwo.gaussB W l)
    (BlockDepthTwo.netX c (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) u l)
    (BlockDepthTwo.downstream c L (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) v l) ^ 2
      ∂Programs.matsLaw (2 * L) n)
    = Programs.Stab.ms u * Programs.Stab.ms v * (1 + c ^ 2) ^ (L - 1) / n
""",
)

CLAIMS = (BLOCK_DEPTH_TWO_HALF_SGD, BLOCK_DEPTH_TWO_SGD_JOINT,
          BLOCK_DEPTH_TWO_INIT_ENERGY, BLOCK_DEPTH_TWO_CORRELATION)
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.BlockDepthTwo.HalfWitness",
    "TensorEngine.Proofs.BlockDepthTwo.GenXBridge",
    "TensorEngine.Proofs.BlockDepthTwo.HalfJoint",
)
EXTRA_THEOREMS = (
    "BlockDepthTwo.half_actualSGD_probability_le", "BlockDepthTwo.half_actualSGD_probability_equal_ray",
    "BlockDepthTwo.half_actualSGD_probability_joint",
    "BlockDepthTwo.half_actualSGD_gaussian_network_witness",
    "BlockDepthTwo.actualSGD_probability_le", "BlockDepthTwo.actualSGD_probability_tendsto",
    "BlockDepthTwo.actualSGD_probability_equal_ray", "BlockDepthTwo.actualSGD_eq_trained",
    "BlockDepthTwo.gauss_init_stable_ray", "BlockDepthTwo.gauss_corr_sq",
    "BlockDepthTwo.gaussian_network_witness",
    "BlockDepthTwo.actualSGD_gaussian_network_witness", "BlockDepthTwo.linear_loss_first_block_lazy",
    "BlockDepthTwo.firstBlock_lazy_joint", "BlockDepthTwo.netOut_pair_nonaffine",
    "BlockDepthTwo.netX_eq_GenX", "BlockDepthTwo.trained_eq_GenX",
)
__all__ = claim_exports(globals())
