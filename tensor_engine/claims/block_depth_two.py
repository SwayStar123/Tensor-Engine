"""Two-matrix identity blocks: Gaussian initialization decorrelation and executed SGD.

Initialization decorrelation does not select a depth exponent or diagnose learned-time non-laziness.
"""
from .core import Claim, claim_exports

AREA = "BlockDepthTwo"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.BlockDepthTwo.HalfProbability",
    "TensorEngine.Proofs.BlockDepthTwo.HalfTwoStepLinear",
    "TensorEngine.Proofs.BlockDepthTwo.OneTwoStepRelative",
)
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")

BLOCK_DEPTH_TWO_HALF_SGD = Claim(
    name="block_depth_two_half_sgd",
    used_by="Gaussian initialization decorrelation: first-step blockwise output comparison",
    statement=("Initialization decorrelation yields this first-step comparison, specialized to alpha=1/2. "
               "The output difference between one coordinate-gradient SGD step on all hidden matrices "
               "and its blockwise linearization tends to zero in probability on growing joint rays satisfying "
               "the explicit Gaussian bounds L q_spec^n -> 0 and L^2 (5 exp(-4))^n -> 0; n=L is included. "
               "The normalized learning rate is eta, residual multiplier c0/sqrt(L), hidden matrices are iid "
               "Gaussian normalized by sqrt(n), and deterministic input/readout have bounded RMS and are fixed. "
               "The loss is differentiable with bounded derivative. Initial interval control and the "
               "within-block product error are derived from the Gaussian law; no gradient or output rate is assumed. "
               "The centered pairing and its inverse-square-root-width fluctuation do not select alpha or an lr: "
               "the coefficient-dependent step prefactors remain explicit."),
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
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  Tendsto (fun N => Programs.matsLaw (2 * LN N) (nN N)
    {W | ε ≤ BlockDepthTwo.halfLossSGDGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0)
""",
)

BLOCK_DEPTH_TWO_SGD_JOINT = Claim(
    name="block_depth_two_sgd_joint",
    used_by="Gaussian initialization decorrelation: first-step blockwise output comparison",
    statement=("Initialization decorrelation yields this first-step comparison, specialized to alpha=1. "
               "The output difference between one coordinate-gradient SGD step on all hidden matrices, "
               "at learning rate eta L, and its blockwise linearization tends to zero in probability. "
               "Hidden matrices are iid Gaussian, "
               "normalized by sqrt(n); deterministic input and readout are fixed and have bounded RMS. "
               "The scalar loss is differentiable with bounded derivative. Width and depth grow jointly with "
               "L q^n tending to zero for the explicit Gaussian spectral-tail constant q. The width cancellation "
               "also occurs at other depth exponents with controlled step factors. This is not evidence against "
               "alpha=1 or a statement about non-laziness after learning."),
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
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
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
∀ (n L : ℕ), ∀ (hr_at_least_one_term : 0 < n), ∀ (hr_at_least_one_term : 0 < L), ∀ (c0 α : ℝ), 1 / 2 ≤ α →
  ∀ (u v : BlockDepthTwo.Vec n) (k : ℕ), ∀ (hd_layer_index : k ≤ L),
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
    statement=("At Gaussian initialization the local pairing is centered for every residual coefficient, "
               "before learning-rate factors enter. The squared normalized pairing between the two-matrix branch "
               "and its loss-free downstream adjoint has exact expectation "
               "ms(u) ms(v) (1+c^2)^(L-1)/n. The prefix and suffix are executed network states; "
               "their exclusion of the two local matrices is proved, not an independence premise."),
    terms=(),
    lean_identity="""
∀ (n L : ℕ), ∀ (hr_at_least_one_term : 0 < n), ∀ (c : ℝ) (u v : BlockDepthTwo.Vec n) (l : ℕ), ∀ (hd_block_index : l < L),
  (∫ W, BlockDepthTwo.corr (BlockDepthTwo.gaussA W l) (BlockDepthTwo.gaussB W l)
    (BlockDepthTwo.netX c (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) u l)
    (BlockDepthTwo.downstream c L (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) v l)
      ∂Programs.matsLaw (2 * L) n) = 0 ∧
  (∫ W, BlockDepthTwo.corr (BlockDepthTwo.gaussA W l) (BlockDepthTwo.gaussB W l)
    (BlockDepthTwo.netX c (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) u l)
    (BlockDepthTwo.downstream c L (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) v l) ^ 2
      ∂Programs.matsLaw (2 * L) n)
    = Programs.Stab.ms u * Programs.Stab.ms v * (1 + c ^ 2) ^ (L - 1) / n
""",
)

BLOCK_DEPTH_TWO_HALF_SECOND_SGD = Claim(
    name="block_depth_two_half_second_sgd",
    used_by="block_depth_two_separation: W1, W2 lazy at alpha=1/2 (absolute two-step gap)",
    statement=("At alpha=1/2, after recomputing gradients at the first updated network, the second-step full-output "
               "gap from its blockwise linearization tends to zero in probability on the stated Gaussian joint rays. "
               "The learning rate is eta and residual coefficient c0/sqrt(L). Initial interval bounds imply all "
               "first-trained bounds; no fresh Gaussian independence or posttraining rate is assumed. "
               "The finite good-event error is at most a depth-independent constant divided by sqrt(L). "
               "Boundaries are fixed with bounded RMS, and the scalar loss is differentiable with bounded derivative."),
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
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  Tendsto (fun N => Programs.matsLaw (2 * LN N) (nN N)
    {W | ε ≤ BlockDepthTwo.halfSecondGap c0 η ℓ (u N) (v N) W}) atTop (𝓝 0)
""",
)

BLOCK_DEPTH_TWO_ONE_SECOND_SGD = Claim(
    name="block_depth_two_one_second_sgd",
    used_by=("Derivation.lazy() of the two-matrix identity residual graph (SGD): "
             "no lazy group at alpha=1 (relative two-step gap, one explicit point)"),
    statement=("After two actual SGD steps at alpha=1, a concrete Gaussian model has a nonvanishing "
               "full-output gap from the composed blockwise linearization bounded above and below relative to its "
               "genuine global first-order Taylor term. "
               "Width is L^2, residual multiplier 2^-36/L, normalized learning rate 2^36 L, linear loss and "
               "unit input/readout. The first-order denominator is bounded below with probability tending to one. "
               "This is an asymptotic example with conservative constants, not a practical finite-width guarantee "
               "or a theorem for arbitrary losses and base constants."),
    terms=(),
    lean_identity="""
Tendsto (fun N => Programs.matsLaw (2 * (N + 1)) ((N + 1) ^ 2)
  {W | |BlockDepthTwo.oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
    BlockDepthTwo.oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
    (16777216 / 3 : ℝ) < BlockDepthTwo.oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W})
  atTop (𝓝 0)
""",
)

BLOCK_DEPTH_TWO_LEARNED_MEAN = Claim(
    name="block_depth_two_learned_mean",
    used_by=("Derivation.lazy() of the two-matrix identity residual graph (SGD): "
             "the learned pairing behind the alpha=1 non-laziness"),
    statement=("After one actual SGD step at alpha=1, the mean pairing using recomputed trained prefixes and "
               "adjoints is at most -1/128, eventually uniformly over all layers, on width n=L^4. "
               "The model uses linear loss, unit input equal to readout, residual 2^-36/L, and learning rate 2^36 L. "
               "The proof includes the changed-signal correction and controls rare large matrices using explicit "
               "Gaussian polynomial moments. It does not assume posttraining independence or uniform integrability."),
    terms=(),
    lean_identity="""
∀ (u : (L : ℕ) → BlockDepthTwo.Vec (L ^ 4)),
  (∀ L, 0 < L → Programs.ResNet.nrm (u L) = 1) →
  ∀ᶠ L in atTop, ∀ l < L,
    (∫ W, BlockDepthTwo.learnedCorr ((1 / 68719476736) / L) ((L : ℝ) / (1 / 68719476736)) L id
      (BlockDepthTwo.gaussA W) (BlockDepthTwo.gaussB W) (u L) (u L) l
      ∂Programs.matsLaw (2 * L) (L ^ 4)) ≤ -1 / 128
""",
)

BLOCK_DEPTH_TWO_SEPARATION = Claim(
    name="block_depth_two_separation",
    used_by=("Derivation.lazy() of the two-matrix identity residual graph (SGD): "
             "lazy at alpha=1/2, not lazy at alpha=1 (relative two-step gap, one explicit point)"),
    statement=("On one matched Gaussian family (width L^4, linear loss, unit input and readout, c0 = 2^-36, "
               "c0 eta0 = 1), two executed SGD steps with recomputed gradients, both gaps relative to the true "
               "first-order term (the derivative of the two-step output along the executed second step): with "
               "probability tending to one the alpha=1/2 term has absolute value at least 2^-14 c0^2 eta0 and its "
               "relative gap tends to zero in probability; the alpha=1 term has absolute value at least "
               "(3/2^7) c0^2 eta0 and its relative gap lies in [1/13107200, 2^24/3]. Both sides hold at this one "
               "explicit point; no finite-depth rate is claimed."),
    terms=(),
    lean_identity="""
(∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
  Tendsto (fun N => Programs.matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
    {W | |BlockDepthTwo.halfSecondLinear (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W|
        < 1 / 16384 * (1 / 68719476736) ∨
      ε ≤ BlockDepthTwo.halfSecondRelativeGap (1 / 68719476736) 68719476736 id (fun _ => 1) (fun _ => 1) W})
    atTop (𝓝 0)) ∧
Tendsto (fun N => Programs.matsLaw (2 * (N + 1)) ((N + 1) ^ 4)
  {W | |BlockDepthTwo.oneSecondLinear (1 / 68719476736) 1 (fun _ => 1) W| < 3 / 8796093022208 ∨
    BlockDepthTwo.oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W < 1 / 13107200 ∨
    (16777216 / 3 : ℝ) < BlockDepthTwo.oneSecondRelativeGap (1 / 68719476736) 1 (fun _ => 1) W})
  atTop (𝓝 0)
""",
)

CLAIMS = (BLOCK_DEPTH_TWO_SEPARATION, BLOCK_DEPTH_TWO_HALF_SECOND_SGD, BLOCK_DEPTH_TWO_ONE_SECOND_SGD,
          BLOCK_DEPTH_TWO_LEARNED_MEAN,
          BLOCK_DEPTH_TWO_HALF_SGD, BLOCK_DEPTH_TWO_SGD_JOINT,
          BLOCK_DEPTH_TWO_INIT_ENERGY, BLOCK_DEPTH_TWO_CORRELATION)
AXIOM_IMPORTS = (
    "TensorEngine.Proofs.BlockDepthTwo.HalfWitness",
    "TensorEngine.Proofs.BlockDepthTwo.GenXBridge",
    "TensorEngine.Proofs.BlockDepthTwo.HalfJoint",
    "TensorEngine.Proofs.BlockDepthTwo.OneTwoStepLazy",
    "TensorEngine.Proofs.BlockDepthTwo.RelativeWitness",
)
EXTRA_THEOREMS = (
    "BlockDepthTwo.half_secondSGD_probability_joint",
    "BlockDepthTwo.half_secondSGD_probability_le",
    "BlockDepthTwo.one_secondSGD_gaussian_nonvanishing",
    "BlockDepthTwo.one_secondSGD_relative_gaussian_theta",
    "BlockDepthTwo.one_secondSGD_local_gaussian_nonvanishing",
    "BlockDepthTwo.gauss_corr_mean", "BlockDepthTwo.gauss_sgd_corr_mean",
    "BlockDepthTwo.gauss_sgd_corr_mean_witness_bound",
    "BlockDepthTwo.gauss_sgd_corr_mean_negative_quartic_ray",
    "BlockDepthTwo.gauss_sgd_corr_mean_theta_one_quartic_ray",
    "BlockDepthTwo.gaussian_firstBlock_relative_witness", "BlockDepthTwo.firstBlock_lazy_joint_ray",
    "BlockDepthTwo.secondSGDLinear_hasDerivAt", "BlockDepthTwo.halfSecondLinear_hasDerivAt",
    "BlockDepthTwo.half_secondSGD_linear_quartic_ray",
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
