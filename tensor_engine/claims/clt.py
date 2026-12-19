"""Gaussian limits of executed network statistics and fresh readouts.

Centered hidden-statistic CLTs cover arbitrary fixed depth: single-input Gaussian MLP
energies and statistics, and the Gram matrix of layered programs (k vectors per layer,
continuous polynomial-growth layer maps, nondegenerate kernels; the multi-input MLP is
an instance) jointly with the next layer's statistics, including the propagated
random-kernel covariance term.
Fresh readout Gram limits follow from the NETSOR master theorem. The calculator
samples a conditionally Gaussian fluctuation with empirical Gram; its Monte Carlo
error vanishes with the particle count. The finite-particle witness checks this distinction.
"""
from __future__ import annotations

from fractions import Fraction

from .core import Claim, claim_exports

AREA = "CLT"
LEAN_IMPORTS = (
    'TensorEngine.Proofs.CLT.GramWitness',
    'TensorEngine.Proofs.CLT.Homogeneous',
    'TensorEngine.Proofs.CLT.LayeredVector',
    'TensorEngine.Proofs.CLT.LayeredWitness',
    'TensorEngine.Proofs.CLT.NetsorWitness',
    'TensorEngine.Proofs.CLT.NetworkFinite',
    'TensorEngine.Proofs.CLT.NetworkJointWitness',
    'TensorEngine.Proofs.CLT.NetworkLayer',
    'TensorEngine.Proofs.NetLaw.Transport',
    'TensorEngine.Proofs.ReadoutL2.Reveal',
    'TensorEngine.Proofs.ReadoutL2.SharedMatrix',
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_USED_BY = ("validation (tests/test_claims_clt.py): the Gaussian target and covariance of a fresh fixed-dimensional "
            "readout retained by LimitModel(fluctuations=True); its finite-particle contraction has a random "
            "conditional covariance and need not itself have the Gaussian limiting law")

_NETWORK = """
∀ {M K : ℕ} {β : Type*} [Fintype β] [DecidableEq β]
  (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (F : β → (Fin K → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ →
  (∀ a, ∃ L p, Limits.PseudoLipschitz (F a) L p) →
"""

_READOUT = """
  TendstoInDistribution (CLT.networkReadout mat tr σ φ ψ F) Filter.atTop WithLp.ofLp
    (fun n => (Programs.matsLaw M n).prod (Programs.stdPi n))
    (multivariateGaussian 0 (CLT.readoutCovariance mat tr σ φ ψ F))
"""

_LAYER = """
  ∀ D : ℕ,
  TendstoInDistribution (CLT.networkLayer (D := D) mat tr σ φ ψ F) Filter.atTop WithLp.ofLp
    (fun n => (Programs.matsLaw M n).prod (Programs.stdG (Fin D × Fin n)))
    (multivariateGaussian 0 (CLT.layerCovariance mat tr σ φ ψ F))
"""

def _init_mlp_covariance(_constants, *, activation, feature=1.0):  # boundary: float — numeric quadrature evaluator
    """Evaluate initVariance's two Gaussian moment updates using the shared theoretical quadrature."""
    import math

    from ..constants import gaussian_mean

    q1 = gaussian_mean(lambda z: activation(z) ** 2, feature=feature)
    if q1 == 0:
        return float(activation(0)) ** 2
    rms = math.sqrt(q1)
    return gaussian_mean(lambda z: activation(rms * z) ** 2, feature=feature / rms)


def _layer_statistic(test, sigma, q, v, feature):  # boundary: float — numeric quadrature evaluator
    """psi(sigma sqrt(q) Z): "mean", "fresh" Var, "slope" scaledGaussianSlope E[psi (Z^2-1)]/(2q) and "variance"
    layerStatisticVariance."""
    import math

    from ..constants import gaussian_mean

    scale = sigma * math.sqrt(q)
    mean = gaussian_mean(lambda z: test(scale * z), feature=feature)
    fresh = gaussian_mean(lambda z: (test(scale * z) - mean) ** 2, feature=feature)
    slope = gaussian_mean(lambda z: test(scale * z) * (z * z - 1), feature=feature) / (2 * q)
    return {"mean": mean, "fresh": fresh, "slope": slope, "variance": fresh + slope ** 2 * v}


def _layered_energy(_constants, *, activation, layer,  # boundary: float — numeric quadrature evaluator
                    q0=1.0, sigma=1.0, feature=1.0):
    """The energy as a `_layer_statistic` reading: "mean" postKernel P_l, "variance" layerEnergyVariance V_l."""
    reading = {"mean": q0, "fresh": 0.0, "slope": 0.0, "variance": 0.0}
    for _ in range(layer):
        reading = _layer_statistic(lambda z: activation(z) ** 2, sigma, reading["mean"], reading["variance"], feature)
    return reading


def _layered_statistic(constants, *, activation, test, layer,  # boundary: float — numeric quadrature evaluator
                       q0=1.0, sigma=1.0, feature=1.0):
    """The test's `_layer_statistic` reading at hidden layer l+1."""
    energy = _layered_energy(constants, activation=activation, layer=layer, q0=q0, sigma=sigma, feature=feature)
    return _layer_statistic(test, sigma, energy["mean"], energy["variance"], feature)


def _gram_step(tests, sigma, kernel, hessians=None):  # boundary: float — numeric quadrature evaluator
    """Tests psi_t of rows U ~ N(0, S), S = sigma^2 K, with index pairs (a, b) in row-major order: "mean" E psi_t(U);
    "fresh" gramTestCov; "slope" gramHessSlope sigma^2 ½ E d_a d_b psi_t(U) when the tests' ``hessians`` (callables
    returning (..., k, k)) are given, else gramSlope sigma^2 ½ Cov(psi_t(U), (S^-1 U)_a (S^-1 U)_b)
    (E (S^-1 U)_a (S^-1 U)_b = (S^-1)_ab), which is undefined (None) at a singular S."""
    import numpy as np

    from ..constants import gaussian_mean_vector

    cov = sigma ** 2 * kernel
    k = len(kernel)
    pairs = [(a, b) for a in range(k) for b in range(k)]

    def mean(f):
        return gaussian_mean_vector(f, cov)

    means = np.array([mean(t) for t in tests])
    fresh = np.array([[mean(lambda u, s=s, r=r: s(u) * r(u)) - ms * mr for r, mr in zip(tests, means)]
                      for s, ms in zip(tests, means)])
    reading = {"mean": means, "fresh": fresh, "slope": None}
    if hessians is not None:
        reading["slope"] = np.array([[sigma ** 2 * mean(lambda u, h=h, a=a, b=b: h(u)[..., a, b]) / 2
                                      for a, b in pairs] for h in hessians])
    elif np.linalg.eigvalsh(cov).min() > 1e-12 * np.abs(cov).max():
        inv = np.linalg.inv(cov)

        def white(u, a, b):
            w = u @ inv.T
            return w[..., a] * w[..., b]

        reading["slope"] = np.array([[sigma ** 2 * (mean(lambda u, t=t, a=a, b=b: t(u) * white(u, a, b))
                                                    - mt * inv[a, b]) / 2 for a, b in pairs]
                                     for t, mt in zip(tests, means)])
    return reading


def _product_hessian(activation, derivatives, a, b, k):  # boundary: float — numeric quadrature evaluator
    """The Hessian of phi(u_a) phi(u_b) over the k coordinates."""
    import numpy as np

    first, second = derivatives
    ea, eb = np.eye(k)[a], np.eye(k)[b]

    def hessian(u):
        ua, ub = u[..., a, None, None], u[..., b, None, None]
        return (second(ua) * activation(ub) * np.outer(ea, ea) + activation(ua) * second(ub) * np.outer(eb, eb)
                + first(ua) * first(ub) * (np.outer(ea, eb) + np.outer(eb, ea)))
    return hessian


def _layered_gram(_constants, *, activation, inputs, layer, tests,  # boundary: float — numeric quadrature evaluator
                  sigma=1.0, derivatives=None, test_hessians=None):
    """gramKernel K_l and the Gram variance V_l of the k inputs (rows of ``inputs``), and the tests' `_gram_step` at
    layer l+1 with "covariance" the joint gramStepCovariance [[V, V Jᵀ], [J V, C + J V Jᵀ]]. With the activation's
    ``derivatives`` (phi', phi'') and the tests' Hessians the slope is gramHessSlope (gramVarianceWith (gramHessSlope
    sigma), any kernel); without them it is gramSlope (gramVariance): at a singular kernel it is undefined, which is
    allowed only where V = 0 (J V = 0 whatever J)."""
    import numpy as np

    if (derivatives is None) != (test_hessians is None):
        raise ValueError("the Hessian slope needs both the activation's derivatives and the tests' Hessians")
    x = np.asarray(inputs, dtype=float)
    k = len(x)
    kernel = x @ x.T / x.shape[1]
    variance = np.zeros((k * k, k * k))
    pairs = [(a, b) for a in range(k) for b in range(k)]
    products = [lambda u, a=a, b=b: activation(u[..., a]) * activation(u[..., b]) for a, b in pairs]
    hessians = None if derivatives is None else [_product_hessian(activation, derivatives, a, b, k) for a, b in pairs]

    def propagated(reading):
        """J V, where a missing (singular-kernel) slope is admissible only against V = 0."""
        if reading["slope"] is not None:
            return reading["slope"] @ variance
        if variance.any():
            raise ValueError("the covariance slope at a singular kernel needs the Hessian form (gramHessSlope: pass "
                             "derivatives); only V = 0 is supported there")
        return np.zeros((len(reading["mean"]), k * k))

    for _ in range(layer):
        reading = _gram_step(products, sigma, kernel, hessians)
        jv = propagated(reading)
        variance = reading["fresh"] + (0 if reading["slope"] is None else jv @ reading["slope"].T)
        kernel = reading["mean"].reshape(k, k)
    reading = _gram_step(tests, sigma, kernel, test_hessians)
    cross = propagated(reading).T
    statistics = reading["fresh"] + (0 if reading["slope"] is None else reading["slope"] @ cross)
    joint = np.block([[variance, cross], [cross.T, statistics]])
    return reading | {"kernel": kernel, "variance": variance, "covariance": joint}


def _netsor_cov(_constants, *, sigmas, layers, tests, order=64):  # boundary: float — numeric quadrature evaluator
    """netsorVar, gaussIter of the tests, the top netsorFreshCov and netsorCov after k = len(layers) instructions
    (layers[m] reads the last axis of the m previous G-vars; factor sigmas[m]/sqrt(n)). gaussIter is the nested
    conditional average, last variable innermost, by Gauss-Hermite with ``order`` nodes (smooth layers and tests)."""
    import math

    import numpy as np

    from ..gaussian_quadrature import normal_nodes

    nodes, weights = normal_nodes(order)
    variances = []

    def cond(f, v, weight=lambda z: 1.0):
        """condAvg: u ↦ E f(u, √v z), optionally against a weight of z."""
        def averaged(u):
            shape = u.shape[:-1] + (len(nodes),)
            points = np.concatenate([np.broadcast_to(u[..., None, :], shape + (u.shape[-1],)),
                                     np.broadcast_to(math.sqrt(v) * nodes[:, None], shape + (1,))], axis=-1)
            return np.sum(weights * weight(nodes) * f(points), axis=-1)
        return averaged

    def mean(f, m):
        """gaussIter m (progVar m) f."""
        return float(f(np.zeros((1, 0)))[0]) if m == 0 else mean(cond(f, variances[m - 1]), m - 1)

    for m, (sigma, phi) in enumerate(zip(sigmas, layers)):
        variances.append(sigma ** 2 * mean(lambda u, phi=phi: phi(u) ** 2, m))
        if not variances[-1] > 0:
            raise ValueError(f"netsor_clt needs positive limit variances; instruction {m} has {variances[-1]}")

    def lift(m, f):
        """netsorLift: the conditional mean plus the variance slope times sigma_m^2 phi_m^2."""
        v = variances[m]
        slope = mean(cond(f, v, lambda z: (z * z - 1) / (2 * v)), m)
        return lambda u: cond(f, v)(u) + slope * sigmas[m] ** 2 * layers[m](u) ** 2

    def fresh(m, f, g):
        v = variances[m]
        return mean(lambda u: cond(lambda y: f(y) * g(y), v)(u) - cond(f, v)(u) * cond(g, v)(u), m)

    def cov(m, f, g):
        return 0.0 if m == 0 else fresh(m - 1, f, g) + cov(m - 1, lift(m - 1, f), lift(m - 1, g))

    k = len(layers)
    return {"variance": np.array(variances), "mean": np.array([mean(f, k) for f in tests]),
            "fresh": np.array([[fresh(k - 1, f, g) for g in tests] for f in tests]),
            "covariance": np.array([[cov(k, f, g) for g in tests] for f in tests])}


NETSOR_FIRST_LAYER_JOINT_CLT = Claim(
    name="netsor_first_layer_joint_clt",
    used_by=("formal validation of the executed GenX.netH1 Gaussian input layer: joint fluctuations of its "
             "empirical test statistics; no engine scaling rule computes from this distributional claim"),
    statement=("First layer, iid rows: for the executed Gaussian input layer GenX.netH1 with fixed input dimension two and "
               "an arbitrary finite family of fixed input vectors x_b and pseudo-Lipschitz tests psi_a, the centered "
               "empirical statistics sqrt(n)[n^-1 sum_i psi_a((netH1(U,x_b)_i)_b) - E psi_a(x Z)] converge "
               "jointly to a centered Gaussian. Its full covariance is Cov(psi_a(x Z),psi_b(x Z)), Z standard "
               "Gaussian in dimension two. U has iid standard Gaussian entries; input scaling is carried by x. "
               "Singular covariance is allowed. This covers the actual first layer, whose rows are independent; "
               "it does not assert the same covariance for nonlinear deeper-layer empirical statistics."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} {ι : Type*} [Fintype ι] [DecidableEq ι]
  (x : Fin k → Fin 2 → ℝ) (ψ : ι → (Fin k → ℝ) → ℝ),
  (∀ a, ∃ L p, Limits.PseudoLipschitz (ψ a) L p) →
  TendstoInDistribution
    (fun n (U : Fin n → Fin 2 → ℝ) => WithLp.toLp 2 (fun a => Real.sqrt n *
      ((∑ i, ψ a (fun b => Programs.GenX.netH1 U (x b) i)) / n -
        ∫ z, ψ a (Matrix.mulVec x z) ∂Programs.stdPi 2))) Filter.atTop id
    (fun n => Limits.weightLaw n 2)
    (multivariateGaussian 0 (CLT.testCov (Programs.stdPi 2) (fun a z => ψ a (Matrix.mulVec x z))))
""",
)

NETWORK_JOINT_READOUT_CLT = Claim(
    name="network_joint_readout_clt",
    used_by=_USED_BY,
    statement=("An executed NETSOR⊤+ program with K instructions, iid standard Gaussian matrices, jointly "
               "pseudo-Lipschitz input and moment maps, and RankStableG has a joint CLT for a finite family "
               "of pseudo-Lipschitz row features F_a read through one fresh independent Gaussian vector v: "
               "n^-1/2 sum_i v_i F_a(g_i) converges in distribution to centered Gaussian covariance "
               "E[F_a(Z) F_b(Z)], where Z is the program's zG/thetaStarG recursion. The empirical feature Gram "
               "convergence is proved from the executed-program master theorem, not assumed. Singular covariance "
               "is allowed. This is a fresh-readout CLT, not a centered hidden empirical-statistic CLT."),
    terms=(),
    lean_identity=_NETWORK + "  Programs.GenX.RankStableG mat tr σ φ ψ K →\n" + _READOUT,
)

NETWORK_JOINT_READOUT_CLT_FREE = Claim(
    name="network_joint_readout_clt_free",
    used_by=_USED_BY,
    statement=("For moment-free executed NETSOR⊤ programs with jointly pseudo-Lipschitz maps and a finite family "
               "of pseudo-Lipschitz row features, the fresh independent Gaussian readouts "
               "n^-1/2 sum_i v_i F_a(g_i) converge jointly to centered Gaussian covariance E[F_a(Z) F_b(Z)]. "
               "Z is computed by zG/thetaStarG. MomentFree discharges rank stability: there is no positive-pivot, "
               "nondegeneracy, or empirical covariance convergence hypothesis. Reuse and transposes are allowed; "
               "the fresh readout is independent of the hidden program."),
    terms=(),
    lean_identity=_NETWORK + "  Programs.GenX.MomentFree φ →\n" + _READOUT,
)

NETWORK_LAYER_CLT = Claim(
    name="network_layer_clt",
    used_by=_USED_BY,
    statement=("Under the executed NETSOR⊤+ joint-readout hypotheses, including RankStableG, a fresh Gaussian "
               "linear layer with any fixed number D of output rows has a joint limit across output rows and "
               "row features. Its covariance between (o,a) and (p,b) is 1[o=p] E[F_a(Z) F_b(Z)]. Each output row "
               "uses an independent Gaussian weight vector shared across its feature tests. The finite output "
               "is Ops.linear with multiplier 1/sqrt(n); the hidden empirical Gram limit is derived."),
    terms=(),
    lean_identity=_NETWORK + "  Programs.GenX.RankStableG mat tr σ φ ψ K →\n" + _LAYER,
)

NETWORK_LAYER_CLT_FREE = Claim(
    name="network_layer_clt_free",
    used_by=_USED_BY,
    statement=("For a moment-free executed NETSOR⊤ hidden program, jointly pseudo-Lipschitz input and moment "
               "maps and pseudo-Lipschitz row features suffice for the whole fresh fixed-dimensional Gaussian "
               "output layer to converge jointly. The covariance is 1[o=p] E[F_a(Z) F_b(Z)] from zG/thetaStarG; "
               "rank stability and empirical Gram convergence are proved. Singular covariance is included. "
               "No claim of an exactly Gaussian finite-particle calculator law is made."),
    terms=(),
    lean_identity=_NETWORK + "  Programs.GenX.MomentFree φ →\n" + _LAYER,
)

INIT_MLP_READOUT_CLT = Claim(
    name="init_mlp_readout_clt",
    used_by=_USED_BY,
    statement=("The executed two-hidden-layer muP MLP netOut at input (1,0), with a globally Lipschitz activation "
               "act and independent Gaussian initialization, has sqrt(n) times its output converging in "
               "distribution to N(0,q2) under its native netLawD law: independent iid Gaussian input weights U, "
               "hidden matrix W and readout v. The program initializer's pushforward equals this law exactly. "
               "The variance is computed by "
               "q1 = E act(G)^2 and q2 = E act(sqrt(q1) G)^2 for G standard normal, not a covariance-convergence "
               "hypothesis. This includes a nonlinear hidden layer with dependent finite-width rows."),
    terms=(),
    evaluator=_init_mlp_covariance,
    lean_identity="""
∀ (act : ℝ → ℝ), Programs.GenX.Lip act →
  (CLT.initVariance act = ∫ z,
    act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z) *
      act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z) ∂gaussianReal 0 1) ∧
  TendstoInDistribution
    (fun n (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
      Real.sqrt n * Programs.GenX.netOut act θ.2.1 θ.1 θ.2.2 ![1, 0])
    Filter.atTop (fun z : ℝ => z) (Programs.GenX.netLawD 2)
    (gaussianReal 0 (CLT.initVariance act).toNNReal)
""",
)

SHIFTED_TANH_MLP_READOUT_CLT = Claim(
    name="shifted_tanh_mlp_readout_clt",
    used_by=_USED_BY,
    statement=("The executed two-hidden-layer muP MLP with smooth nonconstant activation act(x)=2+tanh(x) "
               "and independent Gaussian initialization is a nondegenerate witness: sqrt(n) netOut converges "
               "to N(0,q2) with q2=initVariance(shiftedTanh)>0. The theorem has no convergence or rank hypothesis; "
               "its variance is given by the two Gaussian moment updates of init_mlp_readout_clt."),
    terms=(),
    lean_identity="""
0 < CLT.initVariance CLT.shiftedTanh ∧
  TendstoInDistribution
    (fun n (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
      Real.sqrt n * Programs.GenX.netOut CLT.shiftedTanh θ.2.1 θ.1 θ.2.2 ![1, 0])
    Filter.atTop (fun z : ℝ => z) (Programs.GenX.netLawD 2)
    (gaussianReal 0 (CLT.initVariance CLT.shiftedTanh).toNNReal)
""",
)

NETSOR_FIRST_LAYER_SQUARE_CLT = Claim(
    name="netsor_first_layer_square_clt",
    used_by="validation of the Gaussian input layer's empirical energy and its nonzero fluctuation variance",
    statement=("First layer, iid rows: the executed netH1 at input (1,0) has centered empirical-square fluctuation "
               "sqrt(n)[n^-1 sum_i netH1(U,(1,0))_i^2 - 1] converging to N(0,2). "
               "The Gaussian initialization is explicit and there are no additional hypotheses."),
    terms=(),
    lean_identity="""
TendstoInDistribution
  (fun n (U : Fin n → Fin 2 → ℝ) => Real.sqrt n *
    ((∑ i, Programs.GenX.netH1 U ![1, 0] i ^ 2) / n - 1)) Filter.atTop id
  (fun n => Limits.weightLaw n 2) (gaussianReal 0 2)
""",
)

HOMOGENEOUS_ENERGY_CLT = Claim(
    name="homogeneous_energy_clt",
    used_by=("validation of centered empirical activation energy at initialization in the executed Gaussian MLP; "
             "the depth-dependent variance includes propagated fluctuations as well as fresh-layer noise"),
    statement=("For the executed Gaussian MLP Limits.post at any fixed depth l, any fixed input x, scale sigma "
               "and positively homogeneous scalar activation phi, sqrt(n)[ms(post_l)-q_l] converges to N(0,V_l). "
               "Positive homogeneity is the only activation hypothesis; it implies Lipschitz continuity here. "
               "q0=ms(x), g=E phi(G)^2, kappa=Var(phi(G)^2), q_l=q0 sigma^(2l) g^l, and "
               "V_l=(q0 sigma^(2l) g^(l-1))^2 l kappa (natural subtraction at l=0). The proved recursion is "
               "V_(l+1)=(sigma^2 g)^2 V_l+sigma^4 kappa q_l^2. No convergence or rank hypothesis is assumed. "
               "This is a centered energy CLT for actual nonlinear depth, not an iid-row approximation."),
    terms=(),
    lean_identity="""
∀ (φ : ℝ → ℝ), (∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ),
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n l) => Real.sqrt n *
      (Ops.meanSquare (Limits.fanIn d0 n l) (Limits.post d0 n σ φ x l ω) -
        Limits.postKernel σ φ (Ops.meanSquare d0 x) l))
    Filter.atTop id (fun n => Limits.law d0 n l)
    (gaussianReal 0 (CLT.homEnergyVariance σ φ (Ops.meanSquare d0 x) l).toNNReal) ∧
  CLT.homEnergyVariance σ φ (Ops.meanSquare d0 x) (l + 1) =
    (σ ^ 2 * Rates.homG φ) ^ 2 * CLT.homEnergyVariance σ φ (Ops.meanSquare d0 x) l +
      σ ^ 4 * Rates.homKappa φ * (Ops.meanSquare d0 x * σ ^ (2 * l) * Rates.homG φ ^ l) ^ 2
""",
)

LINEAR_CHAIN_ENERGY_CLT = Claim(
    name="linear_chain_energy_clt",
    used_by="validation of accumulated initialization-energy fluctuations through a Gaussian linear stack",
    statement=("At fixed depth l, the executed identity-activation Gaussian MLP with scalar input one and unit "
               "scale has centered energy fluctuation sqrt(n)[ms(post_l)-1] converging to N(0,2l). "
               "The variance is strictly positive for l>0; no empirical convergence hypothesis is assumed."),
    terms=(),
    lean_identity="""
∀ l : ℕ, TendstoInDistribution
  (fun n (ω : Limits.Space 1 n l) => Real.sqrt n *
    (Ops.meanSquare (Limits.fanIn 1 n l) (Limits.post 1 n 1 id (fun _ => 1) l ω) - 1))
  Filter.atTop id (fun n => Limits.law 1 n l) (gaussianReal 0 (2 * (l : ℝ)).toNNReal)
""",
)

RELU_HE_ENERGY_CLT = Claim(
    name="relu_he_energy_clt",
    used_by="validation of initialization-energy fluctuations in the executed He-scaled ReLU MLP",
    statement=("At every fixed depth l, the executed ReLU MLP with scalar input one and Gaussian scale sqrt(2) "
               "has centered empirical energy sqrt(n)[ms(post_l)-1] converging to N(0,5l). "
               "Its nonzero variance for l>0 includes all previous layers' fluctuations. There are no "
               "convergence, rank, or positivity hypotheses."),
    terms=(),
    lean_identity="""
∀ l : ℕ, TendstoInDistribution
  (fun n (ω : Limits.Space 1 n l) => Real.sqrt n *
    (Ops.meanSquare (Limits.fanIn 1 n l)
      (Limits.post 1 n (Real.sqrt 2) Ops.relu (fun _ => 1) l ω) - 1))
  Filter.atTop id (fun n => Limits.law 1 n l) (gaussianReal 0 (5 * (l : ℝ)).toNNReal)
""",
)

MLP_READOUT_TEST_BOUND = Claim(
    name="mlp_readout_test_bound",
    used_by=("validation of the fresh scalar Gaussian readout approximation at finite width; the bound composes "
             "the executed MLP's empirical second-moment MSE with Gaussian variance continuity"),
    statement=("For a fixed-depth executed Gaussian MLP with globally Lphi-Lipschitz activation and positive "
               "limiting feature energy q at layer l+1, every LH-Lipschitz scalar test H satisfies "
               "|E H(n^-1/2 v dot post_(l+1))-E H(sqrt(q)G)|^2 <= "
               "LH^2 postConst(sigma,phi,Lphi,ms(x),1,l+1)/(n q), for n>0 and fresh independent Gaussian v. "
               "The constant is the existing explicit depth recursion evaluated at width one. This is an "
               "O(n^-1/2) bound on scalar Lipschitz expectations, not a multivariate or CDF bound."),
    terms=(),
    lean_identity="""
∀ (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (Lφ : ℝ),
  (∀ y y', |φ y - φ y'| ≤ Lφ * |y - y'|) →
  ∀ (n : ℕ), ∀ (hr_at_least_one_term : 0 < n), ∀ (l : ℕ), 0 < Limits.postKernel σ φ (Ops.meanSquare d0 x) (l + 1) →
  ∀ (H : ℝ → ℝ) (LH : ℝ),
  (∀ y y', |H y - H y'| ≤ LH * |y - y'|) →
  ((∫ p : Limits.Space d0 n (l + 1) × (Fin n → ℝ),
    H (Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
      (Limits.post d0 n σ φ x (l + 1) p.1) 0)
        ∂((Limits.law d0 n (l + 1)).prod (Programs.stdPi n))) -
    Limits.gaussAvg H (Limits.postKernel σ φ (Ops.meanSquare d0 x) (l + 1)).toNNReal) ^ 2
    ≤ LH ^ 2 * Rates.postConst σ φ Lφ (Ops.meanSquare d0 x) 1 (l + 1) /
      (n * Limits.postKernel σ φ (Ops.meanSquare d0 x) (l + 1))
""",
)

LINEAR_MLP_READOUT_TEST_BOUND = Claim(
    name="linear_mlp_readout_test_bound",
    used_by="validation of a finite-width Gaussian readout bound with an explicit useful constant",
    statement=("For the executed two-matrix linear MLP with scalar input one, unit Gaussian initialization, "
               "and n>0, L-Lipschitz tests of the CLT-scaled fresh readout differ from their N(0,1) "
               "expectations by at most sqrt(2)L/sqrt(n). The squared inequality is at most 2L^2/n."),
    terms=(),
    lean_identity="""
∀ n : ℕ, ∀ (hr_at_least_one_term : 0 < n), ∀ (H : ℝ → ℝ) (L : ℝ),
  (∀ x y, |H x - H y| ≤ L * |x - y|) →
  ((∫ p : Limits.Space 1 n 1 × (Fin n → ℝ),
    H (Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => p.2)
      (Limits.pre 1 n 1 id (fun _ => 1) 0 p.1) 0) ∂((Limits.law 1 n 1).prod (Programs.stdPi n))) -
    Limits.gaussAvg H 1) ^ 2 ≤ 2 * L ^ 2 / n
""",
)

ONE_PARTICLE_OUTPUT_NOT_GAUSSIAN = Claim(
    name="one_particle_output_not_gaussian",
    used_by=_USED_BY,
    statement=("The executed two-matrix linear readout with one hidden particle equals the product of two "
               "independent N(0,1) variables. Its variance is one and fourth moment nine, and its law differs "
               "from N(0,1), whose fourth moment is three. Thus matching readout covariance does not make the "
               "calculator's finite-particle contraction an exact Gaussian sample."),
    terms=(),
    lean_identity="""
Var[CLT.oneParticleOutput; (gaussianReal 0 1).prod (gaussianReal 0 1)] = 1 ∧
  (∫ p, CLT.oneParticleOutput p ^ 4 ∂(gaussianReal 0 1).prod (gaussianReal 0 1)) = 9 ∧
  ((gaussianReal 0 1).prod (gaussianReal 0 1)).map CLT.oneParticleOutput ≠ gaussianReal 0 1
""",
)

CORRELATED_NETWORK_READOUT_CLT = Claim(
    name="correlated_network_readout_clt",
    used_by=_USED_BY,
    statement=("A concrete executed NETSOR program with two independent nonconstant Gaussian hidden vectors "
               "has a fresh shared readout on features (g0,g0+g1). Its joint limit covariance is exactly "
               "[[1,1],[1,2]], with determinant one. The same matrix is obtained by the generic program's "
               "readoutCovariance recursion. This supplies a nondegenerate correlated joint witness with no "
               "empirical covariance convergence hypothesis."),
    terms=(),
    lean_identity="""
CLT.readoutCovariance CLT.initMat (fun _ => false) (fun _ => 1) (CLT.initPhi (fun _ => 1)) CLT.initPsi
  CLT.correlatedFeatures = !![1, 1; 1, 2] ∧
  (CLT.readoutCovariance CLT.initMat (fun _ => false) (fun _ => 1) (CLT.initPhi (fun _ => 1)) CLT.initPsi
    CLT.correlatedFeatures).det = 1 ∧
  TendstoInDistribution CLT.correlatedNetworkReadout Filter.atTop WithLp.ofLp
    (fun n => (Programs.matsLaw 3 n).prod (Programs.stdPi n))
    (multivariateGaussian 0 !![1, 1; 1, 2])
""",
)

LAYERED_JOINT_ENERGY_STATISTIC_CLT = Claim(
    name="layered_joint_energy_statistic_clt",
    used_by="formal validation of the cross covariance between a layer's random kernel and its hidden statistics",
    statement=("At every fixed depth l of the actual single-input Gaussian MLP, the energy entering hidden layer l+1 "
               "and the empirical average of a continuous polynomial-growth test psi of its preactivations, each "
               "sqrt(n)-centred at its limit (P_l and E psi(sigma*sqrt(P_l)*G)), converge jointly. "
               "With P_0..P_l positive, the covariance is [[V_l,d*V_l],[d*V_l,V+d^2*V_l]]: V_l the recursive energy "
               "variance of layered_energy_clt, V=Var psi(sigma*sqrt(P_l)*G), d=scaledGaussianSlope at P_l."),
    terms=(),
    lean_identity="""
∀ (φ ψ : ℝ → ℝ) (Cφ Cψ : ℝ) (pφ pψ : ℕ),
  Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) →
  Continuous ψ → (∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ)) →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ),
  (∀ k ≤ l, 0 < Limits.postKernel σ φ (Ops.meanSquare d0 x) k) →
  let q := Limits.postKernel σ φ (Ops.meanSquare d0 x) l
  TendstoInDistribution (CLT.layeredJointStatistic σ φ ψ x l) Filter.atTop id
    (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.twoStageCovariance (CLT.layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
      Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1] (CLT.scaledGaussianSlope ψ σ q)))
""",
)

TWO_LAYER_JOINT_STATISTIC_CLT = Claim(
    name="two_layer_joint_statistic_clt",
    used_by="formal validation of hidden empirical-statistic fluctuations and propagated kernel noise at initialization",
    statement=("The l=1 instance of layered_joint_energy_statistic_clt, with the first-layer energy variance "
               "written out: for the actual two-layer Gaussian MLP, the first feature energy and a second-layer "
               "test average have joint covariance [[kappa,d*kappa],[d*kappa,V+d^2*kappa]], kappa=Var "
               "phi(sigma*sqrt(P_0)*G)^2, V=Var psi(sigma*sqrt(P_1)*G), d=scaledGaussianSlope at P_1. The input "
               "energy P_0 and first feature energy P_1 must be positive."),
    terms=(),
    lean_identity="""
∀ (φ ψ : ℝ → ℝ) (Cφ Cψ : ℝ) (pφ pψ : ℕ),
  Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) →
  Continuous ψ → (∀ z, |ψ z| ≤ Cψ * (1 + |z| ^ pψ)) →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ),
  let q := Limits.postKernel σ φ (Ops.meanSquare d0 x) 1
  0 < Ops.meanSquare d0 x → 0 < q →
  TendstoInDistribution (CLT.layeredJointStatistic σ φ ψ x 1) Filter.atTop id (fun n => Limits.law d0 n 2)
    (multivariateGaussian 0 (CLT.twoStageCovariance
      Var[fun z => φ (σ * Real.sqrt (Ops.meanSquare d0 x) * z) ^ 2; gaussianReal 0 1]
      Var[fun z => ψ (σ * Real.sqrt q * z); gaussianReal 0 1]
      (CLT.scaledGaussianSlope ψ σ q)))
""",
)

SHIFTED_TANH_COS_JOINT_CLT = Claim(
    name="shifted_tanh_cos_joint_clt",
    used_by="nondegenerate executed witness for the hidden-statistic CLT beyond energy and homogeneous activations",
    statement=("With unit scalar input and Gaussian scale, phi=2+tanh and psi=cos, the executed two-layer MLP's "
               "joint centered first-energy and second-statistic fluctuations (two_layer_joint_statistic_clt) are "
               "Gaussian with positive covariance determinant. q=E(2+tanh G)^2>=1 and the mean-response derivative "
               "is d=-exp(-q/2)/2. The propagated variance d^2*Var[(2+tanh G)^2] is strictly positive. "
               "The activation is nonhomogeneous and the test is not energy. No hypotheses are required."),
    terms=(),
    lean_identity="""
0 < (-Real.exp (-CLT.shiftedTanhEnergy / 2) / 2) ^ 2 *
    Var[fun x => CLT.shiftedTanh x ^ 2; gaussianReal 0 1] ∧
  0 < CLT.shiftedTanhCosCovariance.det ∧
  TendstoInDistribution (CLT.layeredJointStatistic 1 CLT.shiftedTanh Real.cos (fun _ : Fin 1 => 1) 1)
    Filter.atTop id (fun n => Limits.law 1 n 2) (multivariateGaussian 0 CLT.shiftedTanhCosCovariance)
""",
)

LAYERED_ENERGY_CLT = Claim(
    name="layered_energy_clt",
    used_by="formal validation of the random-kernel fluctuation recursion for executed Gaussian MLPs",
    statement=("At every fixed depth l of the actual single-input Gaussian MLP, a continuous polynomial-growth "
               "activation has a centered empirical-energy CLT, provided all preceding deterministic energy "
               "kernels are positive. Its variance is computed recursively: V_0=0 and "
               "V_(k+1)=Var[phi(sigma*sqrt(P_k)*G)^2]+d_(phi^2)(P_k)^2*V_k. "
               "P_k is the existing postKernel recursion and d is scaledGaussianSlope. Homogeneity is not "
               "required; the previous layer's CLT and all conditional-noise replacements are proved."),
    terms=(),
    evaluator=_layered_energy,
    lean_identity="""
∀ (φ : ℝ → ℝ) (Cφ : ℝ) (pφ : ℕ),
  Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ),
  (∀ k < l, 0 < Limits.postKernel σ φ (Ops.meanSquare d0 x) k) →
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n l) => Real.sqrt n *
      (Ops.meanSquare (Limits.fanIn d0 n l) (Limits.post d0 n σ φ x l ω) -
        Limits.postKernel σ φ (Ops.meanSquare d0 x) l))
    Filter.atTop id (fun n => Limits.law d0 n l)
    (gaussianReal 0 (CLT.layerEnergyVariance σ φ (Ops.meanSquare d0 x) l).toNNReal)
""",
)

LAYERED_PSEUDOLIPSCHITZ_CLT = Claim(
    name="layered_pseudolipschitz_clt",
    used_by="formal validation of general hidden statistics beyond the first Gaussian MLP layer",
    statement=("For an actual single-input Gaussian MLP at any fixed hidden depth l+1, every pseudo-Lipschitz "
               "scalar test psi has a centered sqrt(n) empirical-statistic CLT. The activation is continuous "
               "with polynomial growth, and deterministic post-activation energies P_0 through P_l are positive. "
               "The variance is Var[psi(sigma*sqrt(P_l)*G)]+d_psi(P_l)^2*V_l, where V_l is the proved "
               "recursive energy-fluctuation variance. No smoothness of psi, assumed CLT, or assumed derivative "
               "is required. Depth, input, activation and scale are fixed as width grows."),
    terms=(),
    evaluator=_layered_statistic,
    lean_identity="""
∀ (φ ψ : ℝ → ℝ) (Cφ L : ℝ) (pφ p : ℕ),
  Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) →
  Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => ψ (u 0)) L p →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ),
  (∀ k ≤ l, 0 < Limits.postKernel σ φ (Ops.meanSquare d0 x) k) →
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n (l + 1)) => Real.sqrt n *
      ((∑ i, ψ (Limits.pre d0 n σ φ x l ω i)) / n -
        Limits.gaussAvg ψ (Limits.kernel σ φ (Ops.meanSquare d0 x) l).toNNReal))
    Filter.atTop id (fun n => Limits.law d0 n (l + 1))
    (gaussianReal 0 (CLT.layerStatisticVariance σ ψ
      (Limits.postKernel σ φ (Ops.meanSquare d0 x) l)
      (CLT.layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)).toNNReal)
""",
)

LAYERED_FINITE_PSEUDOLIPSCHITZ_CLT = Claim(
    name="layered_finite_pseudolipschitz_clt",
    used_by="formal validation of the full covariance of finite families of executed hidden statistics",
    statement=("Under the fixed-depth single-input Gaussian MLP hypotheses, a finite family of pseudo-Lipschitz "
               "tests converges jointly. At hidden layer l+1 the covariance is "
               "K_ij=Cov[psi_i(sigma*sqrt(P_l)*G),psi_j(sigma*sqrt(P_l)*G)]+V_l*d_i*d_j. "
               "The first term is the fresh conditional sampling covariance and the second propagates the "
               "random input kernel through the explicit Gaussian mean derivatives. Singular covariance is "
               "allowed. The tests share a polynomial degree but may have different constants. This is a "
               "hidden-statistic theorem under Limits.law, not a fresh-readout theorem."),
    terms=(),
    lean_identity="""
∀ {ι : Type*} [Fintype ι] [DecidableEq ι]
  (φ : ℝ → ℝ) (ψ : ι → ℝ → ℝ) (Cφ : ℝ) (L : ι → ℝ) (pφ p : ℕ),
  Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) →
  (∀ i, Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => ψ i (u 0)) (L i) p) →
  ∀ (d0 : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) (l : ℕ),
  (∀ k ≤ l, 0 < Limits.postKernel σ φ (Ops.meanSquare d0 x) k) →
  TendstoInDistribution (CLT.layeredStatistics σ φ ψ x l) Filter.atTop id
    (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.layerTestCovariance (gaussianReal 0 1)
      (fun i z => ψ i (σ * Real.sqrt (Limits.postKernel σ φ (Ops.meanSquare d0 x) l) * z))
      (CLT.layerEnergyVariance σ φ (Ops.meanSquare d0 x) l)
      (fun i => CLT.scaledGaussianSlope (ψ i) σ (Limits.postKernel σ φ (Ops.meanSquare d0 x) l))))
""",
)

SHIFTED_TANH_LAYERED_COS_CLT = Claim(
    name="shifted_tanh_layered_cos_clt",
    used_by="nonhomogeneous, non-energy witness for hidden fluctuations at every fixed executed depth",
    statement=("For unit input and scale, activation 2+tanh and test cos, the actual MLP has a nondegenerate "
               "centered hidden-statistic CLT at every fixed depth l+1. Its mean is exp(-P_l/2) and variance "
               "is shiftedTanhLayeredCosVariance(l)>0. The propagated kernel contribution is strictly positive "
               "at every hidden layer beyond the first. All energy positivity hypotheses are discharged; "
               "the theorem has no assumptions."),
    terms=(),
    lean_identity="""
∀ l : ℕ,
  (0 < CLT.scaledGaussianSlope Real.cos 1 (Limits.postKernel 1 CLT.shiftedTanh 1 (l + 1)) ^ 2 *
    CLT.layerEnergyVariance 1 CLT.shiftedTanh 1 (l + 1)) ∧
  0 < CLT.shiftedTanhLayeredCosVariance l ∧
  TendstoInDistribution
    (fun n (ω : Limits.Space 1 n (l + 1)) => Real.sqrt n *
      ((∑ i, Real.cos (Limits.pre 1 n 1 CLT.shiftedTanh (fun _ => 1) l ω i)) / n -
        Real.exp (-Limits.postKernel 1 CLT.shiftedTanh 1 l / 2)))
    Filter.atTop id (fun n => Limits.law 1 n (l + 1))
    (gaussianReal 0 (CLT.shiftedTanhLayeredCosVariance l).toNNReal)
""",
)

LAYERED_GRAM_CLT = Claim(
    name="layered_gram_clt",
    used_by=("formal validation of multi-input hidden Gram fluctuations of layered programs; no engine rule or sampler "
             "computes from it (LimitModel's fluctuation term covers fresh readouts only)"),
    statement=("A layered program carries k vectors per layer: the inputs, then phi_l,a of each unit's k preactivation "
               "coordinates, each layer one fresh Gaussian matrix with factor sigma/sqrt(fan_in). At any fixed depth l "
               "the Gram matrix of the vectors entering layer l+1, sqrt(n)-centred at K_(m+1)=E phi_m(U)phi_m(U)^T, "
               "U~N(0,sigma^2 K_m), converges to a centred Gaussian with covariance gramVariance: V_0=0, "
               "V_(m+1)=C_m+J_m V_m J_m^T, C_m the covariance of the products phi_m,a(U)phi_m,b(U) and "
               "J_m(ab,cd)=sigma^2/2 Cov(phi_m,a(U)phi_m,b(U),(S^-1 U)_c (S^-1 U)_d), S=sigma^2 K_m, the gradient of "
               "the Gaussian mean along the symmetrised covariance (the Gram fluctuation is the vec of a symmetric "
               "matrix with both (c,d) and (d,c) present, so V is singular for k>=2). Needs sigma!=0, K_0..K_(l-1) "
               "positive definite (needed for S^-1: excludes collinear or more than d0 inputs) and continuous "
               "polynomial-growth layer maps (no indicators or sign)."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ),
  σ ≠ 0 → (∀ l a, Continuous (φ l a)) → (∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p)) →
  ∀ (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ),
  (∀ m < l, (CLT.gramKernel σ φ (CLT.gram d0 x) m).PosDef) →
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n l) => (WithLp.toLp 2 fun ab => Real.sqrt n *
      (CLT.gram (Limits.fanIn d0 n l) (CLT.progPost d0 n σ φ x l ω) ab.1 ab.2 -
        CLT.gramKernel σ φ (CLT.gram d0 x) l ab.1 ab.2) : EuclideanSpace ℝ (Fin k × Fin k)))
    Filter.atTop id (fun n => Limits.law d0 n l)
    (multivariateGaussian 0 (CLT.gramVariance σ φ (CLT.gram d0 x) l))
""",
)

LAYERED_GRAM_STATISTIC_JOINT_CLT = Claim(
    name="layered_gram_statistic_joint_clt",
    used_by=("formal validation of multi-input hidden Gram fluctuations of layered programs and their propagation "
             "into the next layer's statistics; no engine rule or sampler computes from it"),
    statement=("For a layered program (layered_gram_clt) at any fixed depth l, the Gram matrix entering layer l+1 and "
               "finitely many continuous polynomial-growth tests psi_t of the layer-(l+1) preactivation rows, each "
               "sqrt(n)-centred (at K_l and E psi_t(N(0,sigma^2 K_l))), converge jointly to a centred Gaussian with "
               "covariance [[V_l, V_l J^T], [J V_l, C + J V_l J^T]]: V_l of layered_gram_clt, C the tests' covariance "
               "under N(0,sigma^2 K_l), J(t,ab)=sigma^2/2 Cov(psi_t(U),(S^-1 U)_a (S^-1 U)_b) the gradient along the "
               "symmetrised covariance. Needs sigma!=0, K_0..K_l positive definite, and continuous polynomial-growth "
               "layer maps and tests."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} {T : Type*} [Fintype T] [DecidableEq T] (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
  (ψ : T → (Fin k → ℝ) → ℝ) (Cψ : ℝ) (pψ : ℕ),
  σ ≠ 0 → (∀ l a, Continuous (φ l a)) → (∀ l a, ∃ C p, ∀ u, |φ l a u| ≤ C * (1 + ‖u‖ ^ p)) →
  (∀ t, Continuous (ψ t)) → (∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ)) →
  ∀ (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ),
  (∀ m ≤ l, (CLT.gramKernel σ φ (CLT.gram d0 x) m).PosDef) →
  let K := CLT.gramKernel σ φ (CLT.gram d0 x) l
  TendstoInDistribution (CLT.layeredGramStatistic σ φ ψ x l) Filter.atTop id
    (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.gramStepCovariance (CLT.gramVariance σ φ (CLT.gram d0 x) l)
      (CLT.gramTestCov σ ψ K) (CLT.gramSlope σ ψ K)))
""",
)

MLP_GRAM_STATISTIC_JOINT_CLT = Claim(
    name="mlp_gram_statistic_joint_clt",
    used_by=("validation (tests/test_claims_clt.py): the executed GraphModel MLP's two-input Gram and next-layer "
             "statistic covariances against this recursion; no engine rule or sampler computes from it"),
    statement=("The actual multi-input Gaussian MLP is the layered program with phi_l,a(u)=phi(u_a). For linearly "
               "independent inputs (positive definite input Gram, so k<=d0), sigma!=0 and a continuous, nonconstant, "
               "polynomial-growth phi, every kernel K_l is positive definite, so for continuous polynomial-growth "
               "tests layered_gram_statistic_joint_clt holds: the executed Gram of post_l over the k inputs and the "
               "tests of the layer-(l+1) preactivations converge jointly with covariance "
               "[[V_l, V_l J^T], [J V_l, C + J V_l J^T]]."),
    terms=(),
    evaluator=_layered_gram,
    lean_identity="""
∀ {k : ℕ} {T : Type*} [Fintype T] [DecidableEq T] (σ : ℝ) (φ : ℝ → ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
  (Cφ Cψ : ℝ) (pφ pψ : ℕ),
  σ ≠ 0 → Continuous φ → (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ)) → (∃ y z, φ y ≠ φ z) →
  (∀ t, Continuous (ψ t)) → (∀ t u, |ψ t u| ≤ Cψ * (1 + ‖u‖ ^ pψ)) →
  ∀ (d0 : ℕ) (x : Fin k → Fin d0 → ℝ), (CLT.gram d0 x).PosDef → ∀ l : ℕ,
  let K := CLT.gramKernel σ (CLT.mlpLayers φ) (CLT.gram d0 x) l
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n (l + 1)) => CLT.gramStepStatistic σ ψ K (Limits.fanIn d0 n l) n
      (fun a => Limits.post d0 n σ φ (x a) l ω.1) ω.2)
    Filter.atTop id (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.gramStepCovariance (CLT.gramVariance σ (CLT.mlpLayers φ) (CLT.gram d0 x) l)
      (CLT.gramTestCov σ ψ K) (CLT.gramSlope σ ψ K)))
""",
)

LINEAR_MLP_GRAM_CLT_WITNESS = Claim(
    name="linear_mlp_gram_clt_witness",
    used_by="nondegenerate executed witness for the multi-input Gram CLT: the propagated term J V J^T is nonzero",
    statement=("For the linear MLP (phi=id, sigma=1) on two orthonormal inputs (x_a = sqrt(2) e_a, input Gram I) the "
               "kernel stays I and the off-diagonal Gram variance is exactly 1 at depth 1 and 2 at depth 2, where the "
               "fresh part is 1: the propagated term is 1. The executed depth-2 Gram converges to N(0, gramVariance at "
               "depth 2), with every hypothesis discharged."),
    terms=(),
    lean_identity="""
(CLT.gramVariance 1 (CLT.mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 1 (0, 1) (0, 1) = 1 ∧
    CLT.gramVariance 1 (CLT.mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2 (0, 1) (0, 1) = 2) ∧
  TendstoInDistribution
    (fun n (ω : Limits.Space 2 n 2) => (WithLp.toLp 2 fun ab => Real.sqrt n *
      (CLT.gram (Limits.fanIn 2 n 2) (fun a => Limits.post 2 n 1 id (CLT.witnessInputs a) 2 ω) ab.1 ab.2 -
        (1 : Matrix (Fin 2) (Fin 2) ℝ) ab.1 ab.2) : EuclideanSpace ℝ (Fin 2 × Fin 2)))
    Filter.atTop id (fun n => Limits.law 2 n 2)
    (multivariateGaussian 0 (CLT.gramVariance 1 (CLT.mlpLayers (id : ℝ → ℝ)) (1 : Matrix (Fin 2) (Fin 2) ℝ) 2))
""",
)

LAYERED_GRAM_STATISTIC_JOINT_CLT_SMOOTH = Claim(
    name="layered_gram_statistic_joint_clt_smooth",
    used_by=("formal validation of multi-input Gram fluctuations of layered programs with singular kernels; no engine "
             "rule or sampler computes from it"),
    statement=("For a layered program whose layer maps and tests are C^2 with the function and its first two "
               "derivatives polynomially bounded, layered_gram_statistic_joint_clt holds for every sigma and every "
               "input set (singular kernels included: more inputs than d0, collinear or repeated inputs), with the "
               "slope J(t,ab) = sigma^2/2 E d_a d_b psi_t(U), U~N(0,sigma^2 K_l) (gramHessSlope; it equals the "
               "covariance form where K_l is positive definite), in the recursion and the cross block."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} {T : Type*} [Fintype T] [DecidableEq T] (σ : ℝ) (φ : ℕ → Fin k → (Fin k → ℝ) → ℝ)
  (ψ : T → (Fin k → ℝ) → ℝ) (Cψ : ℝ) (pψ : ℕ),
  (∀ l a, ∃ C p, CLT.SmoothGrowth (φ l a) C p) → (∀ t, CLT.SmoothGrowth (ψ t) Cψ pψ) →
  ∀ (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ),
  let K := CLT.gramKernel σ φ (CLT.gram d0 x) l
  TendstoInDistribution (CLT.layeredGramStatistic σ φ ψ x l) Filter.atTop id
    (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.gramStepCovariance
      (CLT.gramVarianceWith (CLT.gramHessSlope σ) σ φ (CLT.gram d0 x) l)
      (CLT.gramTestCov σ ψ K) (CLT.gramHessSlope σ ψ K)))
""",
)

MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH = Claim(
    name="mlp_gram_statistic_joint_clt_smooth",
    used_by=("validation (tests/test_claims_clt.py): the executed GraphModel MLP on collinear and on repeated inputs "
             "(singular kernels; for repeated inputs at every layer, with V != 0) against this recursion; no engine "
             "rule or sampler computes from it"),
    statement=("The executed multi-input Gaussian MLP with a C^2 activation (phi, phi', phi'' polynomially bounded) "
               "and C^2 tests: the Gram of post_l over any k inputs (k > d0, collinear or repeated allowed) and the "
               "tests of the layer-(l+1) preactivations converge jointly, for every sigma, with the Hessian-slope "
               "covariance of layered_gram_statistic_joint_clt_smooth."),
    terms=(),
    evaluator=_layered_gram,
    lean_identity="""
∀ {k : ℕ} {T : Type*} [Fintype T] [DecidableEq T] (σ : ℝ) (φ : ℝ → ℝ) (ψ : T → (Fin k → ℝ) → ℝ)
  (Cφ Cψ : ℝ) (pφ pψ : ℕ),
  ContDiff ℝ 2 φ →
  (∀ z, |φ z| ≤ Cφ * (1 + |z| ^ pφ) ∧ |deriv φ z| ≤ Cφ * (1 + |z| ^ pφ) ∧
    |deriv (deriv φ) z| ≤ Cφ * (1 + |z| ^ pφ)) →
  (∀ t, CLT.SmoothGrowth (ψ t) Cψ pψ) →
  ∀ (d0 : ℕ) (x : Fin k → Fin d0 → ℝ) (l : ℕ),
  let K := CLT.gramKernel σ (CLT.mlpLayers φ) (CLT.gram d0 x) l
  TendstoInDistribution
    (fun n (ω : Limits.Space d0 n (l + 1)) => CLT.gramStepStatistic σ ψ K (Limits.fanIn d0 n l) n
      (fun a => Limits.post d0 n σ φ (x a) l ω.1) ω.2)
    Filter.atTop id (fun n => Limits.law d0 n (l + 1))
    (multivariateGaussian 0 (CLT.gramStepCovariance
      (CLT.gramVarianceWith (CLT.gramHessSlope σ) σ (CLT.mlpLayers φ) (CLT.gram d0 x) l)
      (CLT.gramTestCov σ ψ K) (CLT.gramHessSlope σ ψ K)))
""",
)

NETSOR_CLT = Claim(
    name="netsor_clt",
    used_by=("validation (tests/test_claims_clt.py): the executed GraphModel tanh residual stack, a used-once NETSOR "
             "program whose layers read all previous G-vars; no engine rule or sampler computes from it"),
    statement=("History statistics. For a NETSOR program in which every matrix is used once and instruction m "
               "multiplies a fresh Gaussian matrix (factor sigma_m/sqrt(n)) by phi_m of all previous G-vars "
               "(Limits.gvars; the residual stack h_l = h_(l-1) + W_l phi(h_(l-1)) is of this form in law), with "
               "pseudo-Lipschitz phi_m and positive limit "
               "variances, finitely many pseudo-Lipschitz test averages of the G-vars, sqrt(n)-centred at their "
               "Gaussian limits, converge jointly to a centred Gaussian with covariance netsorCov: "
               "netsorCov_(m+1)(psi,chi) = E Cov_z(psi,chi | G_<m+1) + netsorCov_m(L psi, L chi), where L psi is the "
               "conditional mean plus the history-averaged derivative of the mean in the new variance times sigma_m^2 "
               "phi_m^2. The positivity of the limit variances excludes dead G-vars (sigma_m = 0 or phi_m = 0); it is "
               "needed for non-smooth tests (E|N(0,v)| = sqrt(2v/pi) is not differentiable at v = 0)."),
    terms=(),
    evaluator=_netsor_cov,
    lean_identity="""
∀ (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, ∃ L p, Limits.PseudoLipschitz (φ k) L p) →
  ∀ k : ℕ, (∀ m < k, 0 < CLT.netsorVar σ φ m) →
  ∀ {T : Type*} [Fintype T] [DecidableEq T] (ψ : T → (Fin k → ℝ) → ℝ),
  (∀ t, ∃ L p, Limits.PseudoLipschitz (ψ t) L p) →
  TendstoInDistribution
    (fun n (ω : Limits.PSpace n k) => (WithLp.toLp 2 fun t => Real.sqrt n *
      ((∑ i, ψ t (Limits.gvars σ φ n k ω i)) / n - Limits.gaussIter k (Limits.progVar σ φ k) (ψ t)) :
        EuclideanSpace ℝ T))
    Filter.atTop id (fun n => Limits.progLaw n k)
    (multivariateGaussian 0 (Matrix.of fun s t => CLT.netsorCov σ φ k (ψ s) (ψ t)))
""",
)

NETSOR_CLT_WITNESS = Claim(
    name="linear_netsor_clt_witness",
    used_by="nondegenerate witness for netsor_clt: the propagated history term is nonzero",
    statement=("The linear used-once program g0 = W0 1, g1 = W1 g0 (sigma = 1) with test (g1)^2: the fresh "
               "conditional covariance is 2, the lifted history term netsorCov_1(L psi, L psi) = Var((Z0)^2) = 2, "
               "so netsorCov_2 = 4 > 2, and netsor_clt holds with limit N(0, 4), every hypothesis discharged."),
    terms=(),
    lean_identity="""
CLT.netsorFreshCov (fun _ => (1 : ℝ)) CLT.witnessφ 1 CLT.witnessψ CLT.witnessψ = 2 ∧
  CLT.netsorCov (fun _ => (1 : ℝ)) CLT.witnessφ 1 (CLT.netsorLift (fun _ => (1 : ℝ)) CLT.witnessφ 1 CLT.witnessψ)
    (CLT.netsorLift (fun _ => (1 : ℝ)) CLT.witnessφ 1 CLT.witnessψ) = 2 ∧
  CLT.netsorCov (fun _ => (1 : ℝ)) CLT.witnessφ 2 CLT.witnessψ CLT.witnessψ = 4 ∧
  CLT.netsorFreshCov (fun _ => (1 : ℝ)) CLT.witnessφ 1 CLT.witnessψ CLT.witnessψ <
    CLT.netsorCov (fun _ => (1 : ℝ)) CLT.witnessφ 2 CLT.witnessψ CLT.witnessψ ∧
  TendstoInDistribution
    (fun n (ω : Limits.PSpace n 2) => (WithLp.toLp 2 fun _ : Unit => Real.sqrt n *
      ((∑ i, CLT.witnessψ (Limits.gvars (fun _ => (1 : ℝ)) CLT.witnessφ n 2 ω i)) / n -
        Limits.gaussIter 2 (Limits.progVar (fun _ => (1 : ℝ)) CLT.witnessφ 2) CLT.witnessψ) : EuclideanSpace ℝ Unit))
    Filter.atTop id (fun n => Limits.progLaw n 2)
    (multivariateGaussian 0 (Matrix.of fun _ _ => (4 : ℝ)))
""",
)

DUPLICATED_MLP_GRAM_CLT_WITNESS = Claim(
    name="duplicated_mlp_gram_clt_witness",
    used_by="nondegenerate witness for the singular-kernel Gram CLT: singular kernel, nonzero propagated term",
    statement=("The linear MLP (phi=id, sigma=1) on two identical scalar inputs: every kernel is the singular all-ones "
               "matrix; with the Hessian slope the off-diagonal Gram variance is 2 at depth 1 and 4 at depth 2 (2 of it "
               "propagated), and the executed depth-2 Gram converges to N(0, that covariance), every hypothesis "
               "discharged."),
    terms=(),
    lean_identity="""
(CLT.gramVarianceWith (CLT.gramHessSlope 1) 1 (CLT.mlpLayers (id : ℝ → ℝ)) CLT.onesKernel 1 (0, 1) (0, 1) = 2 ∧
    CLT.gramVarianceWith (CLT.gramHessSlope 1) 1 (CLT.mlpLayers (id : ℝ → ℝ)) CLT.onesKernel 2 (0, 1) (0, 1) = 4) ∧
  TendstoInDistribution
    (fun n (ω : Limits.Space 1 n 2) => (WithLp.toLp 2 fun ab => Real.sqrt n *
      (CLT.gram (Limits.fanIn 1 n 2) (CLT.progPost 1 n 1 (CLT.mlpLayers (id : ℝ → ℝ)) CLT.duplicatedInputs 2 ω)
        ab.1 ab.2 - CLT.onesKernel ab.1 ab.2) : EuclideanSpace ℝ (Fin 2 × Fin 2)))
    Filter.atTop id (fun n => Limits.law 1 n 2)
    (multivariateGaussian 0
      (CLT.gramVarianceWith (CLT.gramHessSlope 1) 1 (CLT.mlpLayers (id : ℝ → ℝ)) CLT.onesKernel 2))
""",
)

READOUT_FIRST_CHAOS = Claim(
    name="readout_first_chaos",
    used_by=("research reference, not read by the engine: an L2 criterion for when a readout is affine in the reader's "
             "own Gaussian coordinates (the setting of `network_joint_readout_clt`)"),
    statement=("For f in L2(N(0, I_k)) of xi ~ N(0, I_k), with b = E f, a_j = E[xi_j f], R = f - b - sum_j a_j xi_j: "
               "for every affine c + sum_j e_j xi_j, E(f - c - e.xi)^2 = E R^2 + (b - c)^2 + |a - e|^2, and "
               "Var f = |a|^2 + E R^2. The executed readout Training.out at fixed hidden features (U, xi), with reader "
               "v ~ N(0, I_n) independent of U, is exactly affine in v: b = 0, a_i = m phi(h_i), R = 0, so "
               "Var_v = m^2 sum_i phi(h_i)^2."),
    terms=(),
    lean_identity="""
∀ {k : ℕ} {f : (Fin k → ℝ) → ℝ}, MemLp f 2 (Programs.stdPi k) →
  (∀ (c : ℝ) (e : Fin k → ℝ),
    ∫ ξ, (f ξ - ReadoutL2.aff c e ξ) ^ 2 ∂(Programs.stdPi k)
      = ∫ ξ, ReadoutL2.chaosR f ξ ^ 2 ∂(Programs.stdPi k) + (ReadoutL2.chaosB f - c) ^ 2
        + ∑ j, (ReadoutL2.chaosA f j - e j) ^ 2) ∧
  Var[f; Programs.stdPi k] = ∑ j, ReadoutL2.chaosA f j ^ 2 + ∫ ξ, ReadoutL2.chaosR f ξ ^ 2 ∂(Programs.stdPi k)
∧ ∀ {n d : ℕ} (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ),
  (ReadoutL2.chaosB (fun v => Programs.Training.out φ m U v ξ) = 0 ∧
    ReadoutL2.chaosA (fun v => Programs.Training.out φ m U v ξ)
      = (fun i => m * φ (Programs.Training.hid U ξ i)) ∧
    ∀ v, ReadoutL2.chaosR (fun v => Programs.Training.out φ m U v ξ) v = 0) ∧
  Var[fun v => Programs.Training.out φ m U v ξ; Programs.stdPi n]
    = m ^ 2 * ∑ i, φ (Programs.Training.hid U ξ i) ^ 2
""",
)

READOUT_INIT_SECOND_MOMENT = Claim(
    name="readout_init_second_moment",
    used_by=("validation (tests/test_claims_clt.py::test_engine_readout_init_exponent_is_the_claimed_second_moment_"
             "exponent): exponent equality only: the engine's mu-P readout init exponent is the claim's -1/2"),
    statement=("At every width n, under the engine's iid init `Limits.weightLaw n (d+1)` and readout multiplier "
               "m = 1/n, for measurable phi in L2(N(0, |xi|^2/d)): E f = 0 and E f^2 = (1/n) E_Z phi(Z)^2 with "
               "Z ~ N(0, |xi|^2/d), f = Training.out phi (1/n) (Ue E) (ve E) xi. Exponent reading: at n = N^w, "
               "E f^2 ∝ 1/n = (N^(c w))^2 with c = -1/2, the readout's width exponent."),
    terms=((("width", Fraction(-1, 2)),),),
    lean_identity="""
∀ {n d : ℕ} {φ : ℝ → ℝ}, ∀ (hr_measurable : Measurable φ), ∀ ξ : Fin d → ℝ,
  MemLp φ 2 (gaussianReal 0 (Programs.Training.gram ξ ξ).toNNReal) →
  ∫ E, Programs.Training.out φ (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ
      ∂(Limits.weightLaw n (d + 1)) = 0 ∧
  ∫ E, Programs.Training.out φ (1 / n) (Programs.Training.Ue E) (Programs.Training.ve E) ξ ^ 2
      ∂(Limits.weightLaw n (d + 1))
    = (∫ z, φ z ^ 2 ∂(gaussianReal 0 (Programs.Training.gram ξ ξ).toNNReal)) / n
""",
    lean_scaling="""
∀ (n : ℕ) (N w : ℝ) (hd_scale_base : 0 < N) (hd_width_power : (n : ℝ) = N ^ w),
  (1 : ℝ) / n = (N ^ ({c0_width} * w)) ^ 2
""",
)

TRAINED_READER_TRANSCRIPT = Claim(
    name="trained_reader_transcript",
    used_by=("tp/claim_bridge.py TRAINED_READER_OPEN: for phi = id, after one SGD step the reader norm is observable "
             "from the transcript when eta_u chi |xi|^2/d != 0 (sufficient, not necessary), and under the Gaussian "
             "init law with l' continuous and differentiable at 0 the centred sqrt(n)-scaled training-input output "
             "converges to a Gaussian; beyond that open"),
    statement=("Linear-feature network (phi = id, phi' = 1), m = 1/n, lrU = eta_u n, lrV = eta_v n, h = hid U xi, "
               "chi = l'(f_0(xi)), Q(w) = (1/n) sum w_i^2. The executed one-step output on xi' is "
               "f_1(xi') = f_0(xi') - eta_u chi <xi,xi'>/d Q(v) - eta_v chi (1/n) sum h_i h'_i "
               "+ eta_u eta_v chi^2 <xi,xi'>/d f_0(xi), for n != 0, arbitrary dloss. Hence on the training input "
               "xi' = xi, eta_u chi |xi|^2/d != 0 makes (f_0, f_1) and (U, xi) determine Q(v); at eta_u = 0, readers "
               "with equal f_0 have equal f_1 (algebraic identities, not statements about conditional laws). Under "
               "the init law `Limits.weightLaw n (d+1)`, l' continuous and differentiable at 0, g = |xi|^2/d, "
               "c = l'(0), c2 = l''(0): sqrt(n) (f_1(xi) + (eta_u + eta_v) g c) => N(0, g (1 - (eta_u + eta_v) g c2 "
               "+ eta_u eta_v g c^2)^2 + 2 (eta_u^2 + eta_v^2) g^2 c^2); the second term is the even "
               "fluctuation of (Q(v), Q(h)), absent when c = 0. This is the engine's mu-P (1/n readout) extension "
               "of p24 (3.3), which states z_1 => (1 - eta_u - eta_x) G for a 1/sqrt(n) readout z and loss z^2/2: "
               "z = sqrt(n) f, and SGD at lr eta n on l(f) = f^2/2 is SGD at lr eta on z^2/2, so l = f^2/2 "
               "(c = 0, c2 = 1) and g = 1 recover it."),
    terms=(),
    lean_identity="""
(∀ {n d : ℕ} (hr_at_least_one_term : n ≠ 0)
    (dloss : ℝ → ℝ) (ηu ηv : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ ξ' : Fin d → ℝ),
    Programs.Training.outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) U v ξ ξ'
      = Programs.Training.out id (1 / n) U v ξ'
        - ηu * Programs.Training.chi id dloss (1 / n) U v ξ * Programs.Training.gram ξ ξ' * ReadoutL2.qn v
        - ηv * Programs.Training.chi id dloss (1 / n) U v ξ
          * ((∑ i, Programs.Training.hid U ξ i * Programs.Training.hid U ξ' i) / n)
        + ηu * ηv * Programs.Training.chi id dloss (1 / n) U v ξ ^ 2 * Programs.Training.gram ξ ξ'
          * Programs.Training.out id (1 / n) U v ξ) ∧
(∀ {n d : ℕ} (hr_at_least_one_term : n ≠ 0)
    (dloss : ℝ → ℝ) (ηu ηv : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ),
    ηu * Programs.Training.chi id dloss (1 / n) U v ξ * Programs.Training.gram ξ ξ ≠ 0 →
    ReadoutL2.qn v
      = (Programs.Training.out id (1 / n) U v ξ
          - ηv * Programs.Training.chi id dloss (1 / n) U v ξ * ReadoutL2.qn (Programs.Training.hid U ξ)
          + ηu * ηv * Programs.Training.chi id dloss (1 / n) U v ξ ^ 2 * Programs.Training.gram ξ ξ
            * Programs.Training.out id (1 / n) U v ξ
          - Programs.Training.outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) U v ξ ξ)
        / (ηu * Programs.Training.chi id dloss (1 / n) U v ξ * Programs.Training.gram ξ ξ)) ∧
(∀ {n d : ℕ} (dloss : ℝ → ℝ) (ηv : ℝ) (U : Fin n → Fin d → ℝ) {v v' : Fin n → ℝ} (ξ : Fin d → ℝ),
    Programs.Training.out id (1 / n) U v ξ = Programs.Training.out id (1 / n) U v' ξ →
    Programs.Training.outAfter id (fun _ => 1) dloss (1 / n) 0 (ηv * n) U v ξ ξ
      = Programs.Training.outAfter id (fun _ => 1) dloss (1 / n) 0 (ηv * n) U v' ξ ξ) ∧
(∀ {d : ℕ} {dloss : ℝ → ℝ}, Continuous dloss → DifferentiableAt ℝ dloss 0 → ∀ (ηu ηv : ℝ) (ξ : Fin d → ℝ),
    TendstoInDistribution
      (fun n (E : Fin n → Fin (d + 1) → ℝ) => Real.sqrt n *
        (Programs.Training.outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n)
            (Programs.Training.Ue E) (Programs.Training.ve E) ξ ξ
          + (ηu + ηv) * Programs.Training.gram ξ ξ * dloss 0))
      Filter.atTop id (fun n => Limits.weightLaw n (d + 1))
      (gaussianReal 0 (Programs.Training.gram ξ ξ
          * (1 - (ηu + ηv) * Programs.Training.gram ξ ξ * deriv dloss 0
            + ηu * ηv * Programs.Training.gram ξ ξ * dloss 0 ^ 2) ^ 2
        + 2 * (ηu ^ 2 + ηv ^ 2) * Programs.Training.gram ξ ξ ^ 2 * dloss 0 ^ 2).toNNReal))
""",
)

SHARED_MATRIX_READOUT_SECOND_MOMENT = Claim(
    name="shared_matrix_readout_second_moment",
    used_by=("prose only, not read by a rule: tp/tape.py UNREPRESENTED (the limit reports a contraction of two reads "
             "of one init matrix rather than give it the independent-read variance 1; this moment's limit, "
             "1 + lim d_out/d_in, is the variance it would need, the limit's Gaussianity is not proved), cited by "
             "tests/test_tp_parity.py::"
             "test_one_matrix_applied_to_two_independent_vectors_has_no_lln_term_and_its_clt_is_reported"),
    statement=("W the engine's Gaussian (`normal_`) init array (`Limits.weightLaw m n`, entries scaled by the executed "
               "`Ops.linear` factor 1/sqrt(n); the uniform and orthogonal inits change the 2/n term), u, v ~ N(0, I_n) "
               "independent of it, F = (1/sqrt(m)) sum_i (Wu)_i (Wv)_i, m, n > 0: E F = 0 and "
               "E F^2 = 1 + (m + 1)/n (2 + 1/d for m = n = d). With independent matrices W for u and W' for v: "
               "E F = 0 and E F^2 = 1. The excess (m + 1)/n is the rows' cross covariance (1/n per pair i != j, "
               "(m - 1)/n in all) plus a row's fourth-moment term 2/n. Exact finite-width second moments; the CLT "
               "limit is not claimed."),
    terms=(),
    lean_identity="""
∀ {m n : ℕ}, ∀ (hr_at_least_one_term : 0 < m), ∀ (hr_at_least_one_term : 0 < n),
  (∫ ω, ReadoutL2.sharedReadout m n ω ∂((Limits.weightLaw m n).prod (ReadoutL2.uvLaw n)) = 0 ∧
    ∫ ω, ReadoutL2.sharedReadout m n ω ^ 2 ∂((Limits.weightLaw m n).prod (ReadoutL2.uvLaw n))
      = 1 + ((m : ℝ) + 1) / n) ∧
  (∫ ω, ReadoutL2.freshReadout m n ω
      ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (ReadoutL2.uvLaw n)) = 0 ∧
    ∫ ω, ReadoutL2.freshReadout m n ω ^ 2
      ∂(((Limits.weightLaw m n).prod (Limits.weightLaw m n)).prod (ReadoutL2.uvLaw n)) = 1)
""",
)

CLAIMS = (NETSOR_FIRST_LAYER_JOINT_CLT, NETSOR_FIRST_LAYER_SQUARE_CLT,
          HOMOGENEOUS_ENERGY_CLT, LINEAR_CHAIN_ENERGY_CLT, RELU_HE_ENERGY_CLT,
          NETWORK_JOINT_READOUT_CLT, NETWORK_JOINT_READOUT_CLT_FREE, NETWORK_LAYER_CLT, NETWORK_LAYER_CLT_FREE,
          INIT_MLP_READOUT_CLT, SHIFTED_TANH_MLP_READOUT_CLT, CORRELATED_NETWORK_READOUT_CLT,
          MLP_READOUT_TEST_BOUND, LINEAR_MLP_READOUT_TEST_BOUND, ONE_PARTICLE_OUTPUT_NOT_GAUSSIAN,
          LAYERED_JOINT_ENERGY_STATISTIC_CLT, TWO_LAYER_JOINT_STATISTIC_CLT, SHIFTED_TANH_COS_JOINT_CLT,
          LAYERED_ENERGY_CLT, LAYERED_PSEUDOLIPSCHITZ_CLT, LAYERED_FINITE_PSEUDOLIPSCHITZ_CLT,
          SHIFTED_TANH_LAYERED_COS_CLT, LAYERED_GRAM_CLT, LAYERED_GRAM_STATISTIC_JOINT_CLT,
          MLP_GRAM_STATISTIC_JOINT_CLT, LINEAR_MLP_GRAM_CLT_WITNESS, LAYERED_GRAM_STATISTIC_JOINT_CLT_SMOOTH,
          MLP_GRAM_STATISTIC_JOINT_CLT_SMOOTH, NETSOR_CLT, NETSOR_CLT_WITNESS, DUPLICATED_MLP_GRAM_CLT_WITNESS,
          READOUT_FIRST_CHAOS, READOUT_INIT_SECOND_MOMENT, TRAINED_READER_TRANSCRIPT,
          SHARED_MATRIX_READOUT_SECOND_MOMENT)

EXTRA_THEOREMS = ("CLT.first_layer_joint_clt", "CLT.network_gram_cvp", "CLT.network_gram_cvp_free", "CLT.readoutCovariance_posSemidef",
                  "CLT.networkReadout_eq_mulVec", "CLT.networkLayer_eq_mulVec", "CLT.init_readout_eq",
                  "CLT.initVariance_gaussian_recursion", "CLT.homogeneous_energy_law", "CLT.homEnergyVariance_succ",
                  "CLT.homEnergyVariance_linear", "CLT.gaussian_relu_fourth", "CLT.gaussian_readout_test_bound",
                  "CLT.init_input_hidden_law", "CLT.native_init_law",
                  "CLT.gaussAvg_hasDerivAt", "CLT.shiftedTanh_not_homogeneous",
                  "CLT.layered_statistic_clt", "CLT.layered_finite_statistic_clt",
                  "CLT.shiftedTanh_layered_energy_clt", "CLT.shiftedTanh_layered_cos_propagation_pos",
                  "CLT.multivariateGaussian_eq_withDensity", "CLT.gaussMean_hasGradientAt",
                  "CLT.varying_fderiv_delta_method", "CLT.centered_noise_replacement_within",
                  "CLT.gram_layer_joint_law", "CLT.gaussian_gram_step_joint_clt", "CLT.progPost_mlpLayers",
                  "CLT.gramKernel_mlpLayers_posDef", "CLT.mlp_gram_clt",
                  "CLT.gaussMean_hasGradientWithinAt_smooth", "CLT.gaussHessGrad_eq_gaussCovGrad",
                  "CLT.gaussian_gram_step_joint_clt_of_slope", "CLT.conditional_lyapunov_clt",
                  "ReadoutL2.firstChaos_best", "ReadoutL2.firstChaos_best_iff", "ReadoutL2.firstChaos_criterion",
                  "ReadoutL2.readout_witness", "ReadoutL2.sq_coord_firstChaos",
                  "ReadoutL2.readout_second_moment_witness", "ReadoutL2.reveal_witness")

__all__ = claim_exports(globals())
