"""Gaussian TP4b μ-limits, their Adam specialization and the paper corrections."""

from .core import Claim, claim_exports

AREA = "TP4bMu"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.TP4bLimits.Mu.EpsZeroFrontier",
    "TensorEngine.Proofs.TP4bLimits.Mu.Innovation",
    "TensorEngine.Proofs.TP4bLimits.Mu.Representation",
)
LEAN_OPENS = (
    "MeasureTheory Filter Topology",
    "TensorEngine.Programs",
    "TensorEngine.Programs.OuterAS",
    "TensorEngine.Programs.Mu",
    "TensorEngine.Limits (PseudoLipschitz)",
)
LEAN_UNIVERSES = ("w",)
EXTRA_THEOREMS = ()

_NO_RULE = "No rule consumes this claim"
_MLP = ("For a scalar-output Gaussian μP MLP with H+1 hidden layers and a finite training batch, assume a "
        "differentiable activation with pseudo-Lipschitz derivative and pseudo-Lipschitz maps from training "
        "logits to each error coordinate and from the full gradient history to each entrywise update Q. "
        "Q may depend on the parameter and time. ")
_READOUT = ("For each finite selection of rows with pseudo-Lipschitz kernels at times up to any fixed horizon T, "
            "an exact encoding exists. For every such encoding the empirical mean of each joint "
            "pseudo-Lipschitz test, of any degree, converges to its ket expectation. ")
_MODES = ("Coordinatewise convergence in probability of the initial scalars to a deterministic tuple gives "
          "convergence in probability of each fixed test. On the given space the law "
          "gives almost-sure convergence for all tests on one event when the initial tuple converges a.s., "
          "with the ket evaluated at the realized limit tuple. It also gives convergence in probability on "
          "the given space for each fixed test when the tuple converges in probability to a measurable random "
          "tuple. All forms use the prescribed iid Gaussian matrix and vector law at each width.")
_HISTORY = ("For a matrix-free, scalar-parameter-free μP architecture with Gaussian vector initialization, "
            "differentiable output kernels with jointly pseudo-Lipschitz partials, pseudo-Lipschitz errors and "
            "selection kernels, and a fixed finite horizon T, assume each vector Q used before T is Borel, "
            "polynomially bounded and continuous at almost every limiting history. ")

SHALLOW_MU_LIMIT = Claim(
    name="shallow_mu_limit",
    used_by=_NO_RULE,
    statement=("For one hidden layer with all input columns and the readout trainable, assume a differentiable "
               "activation with pseudo-Lipschitz derivative, pseudo-Lipschitz errors and pseudo-Lipschitz "
               "time- and parameter-specific entrywise Q on full gradient histories. " + _READOUT +
               "With Gaussian initialization the convergence holds in probability and a.s. on the given space. "
               "TP4b Thms 2.5.2 and 2.5.3 [TP4b:949-975,981-1000]."),
    terms=(),
    lean_identity="""
∀ {d B D T : ℕ} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
  (u : Routine 0 (d+1) 0 B) (hu : u.Regular) (q : Selection 0 (d+1) 0 T D)
  (hq : ∀ j, (q j).2.kernels KernelPL), MuLimit.{w} u (fun b => mlpOutput 0 φ (ξ b)) q
""",
)

MLP_MU_LIMIT = Claim(
    name="mlp_mu_limit",
    used_by=_NO_RULE,
    statement=(_MLP + _READOUT + "Both convergence in probability and a.s. on the given space hold, with a "
               "common a.s. event for all tests of that selection. This is the scalar-output Gaussian "
               "MLP form of TP4b Thms 2.7.1 and 2.7.3 [TP4b:1254-1301,1324-1358]."),
    terms=(),
    lean_identity="""
∀ {H d B D T : ℕ} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
  (u : Routine H (d+1) 0 B) (hu : u.Regular) (q : Selection H (d+1) 0 T D)
  (hq : ∀ j, (q j).2.kernels KernelPL), MuLimit.{w} u (fun b => mlpOutput H φ (ξ b)) q
""",
)

MLP_TEST_PREDICTIONS = Claim(
    name="mlp_test_predictions",
    used_by=_NO_RULE,
    statement=(_MLP + "Choose a finite family of held-out input and time pairs, with each time at most T. The "
               "vector of actual predictions (means of the output rows) converges a.s. on the given Gaussian "
               "realization to the vector of ket means. An exact encoding also supplies the empirical "
               "pseudo-Lipschitz test law for the selected neuronal contributions, in probability and a.s. "
               "TP4b Thm 2.7.1 [TP4b:1254-1301, eqn:muP_out_update]."),
    terms=(),
    lean_identity="""
∀ {H d B D T : ℕ} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
  (u : Routine H (d+1) 0 B) (hu : u.Regular) (t : Fin D → Fin (T+1)) (test : Fin D → Fin d → ℝ),
  let o : Outputs H (d+1) 0 B := fun b => mlpOutput H φ (ξ b)
  let q : Selection H (d+1) 0 T D := fun j => (t j, mlpOutput H φ (test j))
  ∃ C : Encoding (selected u o q), ReadoutLaw.{w} u o q C ∧
    ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw H (d+1) n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw H (d+1) n)) →
    ∀ᵐ ω ∂μ, Tendsto (fun n j => (mlpOutput H φ (test j)).mean
      (run u o (initial Fin.elim0 (X n ω)) (t j).val).1)
      atTop (𝓝 (fun j => C.limit (fun z => z j) Fin.elim0))
""",
)

PREDICTION_TRAJECTORY_AE = Claim(
    name="prediction_trajectory_ae",
    used_by=_NO_RULE,
    statement=("For a regular chronological μP routine and smooth representable training outputs, fix a finite "
               "family of test rows with pseudo-Lipschitz kernels at each natural time. On the given space "
               "with the Gaussian one-width laws and a.s.-convergent initial scalar tuple, the vector of "
               "test-row means at each fixed time converges to its ket means at the realized scalar limit. "
               "One event works simultaneously for all times. TP4b Thm 2.9.25 [TP4b:2198-2206]."),
    terms=(),
    lean_identity="""
∀ {M V S B D : ℕ} (u : Routine M V S B) (hu : u.Regular)
  (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
  (test : ℕ → Fin D → Row M V S) (ht : ∀ t j, (test t j).kernels KernelPL),
  let q := fun (t : ℕ) (j : Fin D) => (Fin.last t, test t j)
  ∃ C : (t : ℕ) → Encoding (selected u o (q t)),
    ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ),
    (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) →
    ∀ᵐ ω ∂μ, ∀ t, Tendsto (fun n j => (test t j).mean (run u o (initial (θ n ω) (X n ω)) t).1)
      atTop (𝓝 (fun j => (C t).limit (fun z => z j) (c ω)))
""",
)

ARCHITECTURE_MU_LIMIT = Claim(
    name="architecture_mu_limit",
    used_by=_NO_RULE,
    statement=("Gaussian μP for representable outputs, with differentiable kernels and jointly pseudo-Lipschitz "
               "slot partials, pseudo-Lipschitz errors and pseudo-Lipschitz time- and parameter-specific Q "
               "on full gradient histories. The scalar update uses the error-contracted derivative, correcting "
               "TP4b Thms 2.9.25 and 2.9.30 [TP4b:2198-2252,2284-2327]. " + _READOUT + _MODES),
    terms=(),
    lean_identity="""
∀ {M V S B D T : ℕ} (u : Routine M V S B) (hu : u.Regular)
  (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
  (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL), MuLimit.{w} u o q
""",
)

PRIMITIVE_ARCHITECTURE_MU_LIMIT = Claim(
    name="primitive_architecture_mu_limit",
    used_by=_NO_RULE,
    statement=("For a fixed smooth prefix of a primitive NE⊗OR⊤ program, choose finitely many input and output "
               "slot pairs with shared parameters. At every width and every physical weight assignment the "
               "represented logits equal the program's averages at the chosen slots. For pseudo-Lipschitz "
               "errors and entrywise Q on full gradient histories, the resulting training obeys "
               "`architecture_mu_limit` in probability and a.s. on the given space, for every finite "
               "horizon and pseudo-Lipschitz row selection. TP4b Def. 2.9.1 [TP4b:1765-1779] and "
               "Thms 2.9.25 and 2.9.30 [TP4b:2198-2252,2284-2327]."),
    terms=(),
    lean_identity="""
∀ {M V S d B D T : ℕ} (P : PrimitiveProgram M V (S+d)) (k : ℕ)
  (hs : ∀ j < k, SmoothKernel (instructionKernel P j)) (ξ : Fin B → Fin d → ℝ)
  (out : Fin B → Fin (k+k)) (u : Routine M V S B) (hu : u.Regular)
  (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL),
  (∀ {n} (w : Weights M V S n) (b : Fin B),
    logits (fun a => prefixRows P (ξ a) k (out a)) w b =
      P.avg (fun z => z (out b)) (Fin.append w.scalar (ξ b)) w.toPrimitiveDraw) ∧
    MuLimit.{w} u (fun b => prefixRows P (ξ b) k (out b)) q
""",
)

RANDOM_SCALAR_MU_LIMIT = Claim(
    name="random_scalar_mu_limit",
    used_by=_NO_RULE,
    statement=("For smooth training outputs and a supplied exact encoding of a finite row selection through T, "
               "given the Gaussian matrix and vector law at each width and an a.s.-convergent initial scalar "
               "tuple on that space, the empirical readouts converge a.s. to the encoding's ket expectations "
               "at the realized tuple, simultaneously for all pseudo-Lipschitz tests of any degree. "
               "This includes using one shared independent Gaussian scalar initialization at all widths "
               "(TP4b Thm 2.9.25 and Rem. 2.9.27 [TP4b:2244-2248,2263])."),
    terms=(),
    lean_identity="""
∀ {M V S B D T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
  (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
  {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
  (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
  (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
  (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))),
  ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω)))
""",
)

RANDOM_SCALAR_MU_LIMIT_IN_PROBABILITY = Claim(
    name="random_scalar_mu_limit_in_probability",
    used_by=_NO_RULE,
    statement=("For smooth training outputs and a supplied exact encoding of a finite row selection through T, "
               "given the Gaussian matrix and vector law at each width and convergence in probability of the "
               "initial scalar tuple to a measurable random tuple on the same space, each fixed "
               "pseudo-Lipschitz empirical test of any degree converges in probability to its ket expectation "
               "at the realized tuple. TP4b scalar initialization [TP4b:2244-2248,2263]."),
    terms=(),
    lean_identity="""
∀ {M V S B D T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
  (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
  {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
  (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
  (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
  (hθ : Programs.CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0)
  (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) (hc : Measurable c),
  Programs.CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0
""",
)

SHIPPED_ADAM_MU_LIMIT = Claim(
    name="shipped_adam_mu_limit",
    used_by=("Validation of the Adam μP rules in `adam_mlp_t_steps_limit` for the stated gauge and "
             "the shipped `EngineOptimizer` entrywise Adam direction (`calculus.Elementwise`)"),
    statement=("For a finite-batch Gaussian μP MLP of any finite hidden depth with differentiable activation "
               "and pseudo-Lipschitz derivative and errors, use the bias-corrected Adam direction with fixed "
               "0 ≤ β₁, β₂ < 1 and ε > 0 outside the square root. At every finite horizon, the ket limits of "
               "all pseudo-Lipschitz tests on any finite regular row selection hold in probability and a.s. "
               "on the given space. The finite two-hidden-layer execution bridge is `adam_run_matches` "
               "with the correct activation derivative. This specializes TP4b Thm 2.7.3 "
               "[TP4b:1324-1358] to the engine's damping convention."),
    terms=(),
    lean_identity="""
∀ {H d B D T : ℕ} (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
  (c : AdamMlp.Cfg) (_h₁ : 0 ≤ c.β₁) (_h₁' : c.β₁ < 1)
  (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (he : 0 < c.ε)
  (ε : ℕ → (Fin B → ℝ) → Fin B → ℝ) (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => ε t z b) L p)
  (q : Selection H (d+1) 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL),
  MuLimit.{w} (sharedRoutine c.η ε (fun _ g => AdamMlp.adS c g)) (fun b => mlpOutput H φ (ξ b)) q
""",
)

HISTORY_MU_LIMIT = Claim(
    name="history_mu_limit",
    used_by=_NO_RULE,
    statement=(_HISTORY + "The empirical readouts tend to their population expectations a.s. on the given "
               "space, on one event for all joint pseudo-Lipschitz tests of any degree on the selection "
               "through T. This gives a conditional ε = 0 extension in the direction of TP4b Rem. 2.8.4 "
               "[TP4b:1419-1425]."),
    terms=(),
    lean_identity="""
∀ {V B D T : ℕ} (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
  (ho : ∀ b, (o b).kernels SmoothKernel)
  (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
  (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
  {Ω : Type w} [MeasurableSpace Ω] {ν : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 V n)
  (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 V n)),
  ∀ᵐ ω ∂ν, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    Tendsto (fun n => empirical u o q f Fin.elim0 (X n ω)) atTop (𝓝 (particleLimit u o q f))
""",
)

HISTORY_MU_LIMIT_COMPLETE = Claim(
    name="history_mu_limit_complete",
    used_by=_NO_RULE,
    statement=(_HISTORY + "For each fixed joint pseudo-Lipschitz test of any degree on the selection through T, "
               "the probabilities of deviations from its population expectation are summable over widths at "
               "every positive tolerance. Conditional ε = 0 extension [TP4b:1419-1425]."),
    terms=(),
    lean_identity="""
∀ {V B D T : ℕ} (u : Routine 0 V 0 B) (o : Outputs 0 V 0 B)
  (ho : ∀ b, (o b).kernels SmoothKernel)
  (hε : ∀ t b, ∃ L p, PseudoLipschitz (fun z => u.error t z b) L p)
  (hc : HistoryContinuity u o T) (q : Selection 0 V 0 T D) (hq : ∀ j, (q j).2.kernels KernelPL)
  (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p),
  Rate.CvI Rate.SummableRate (fun n => Limits.weightLaw n V)
    (fun _ x => empirical u o q f Fin.elim0 (x, fun e => Fin.elim0 e.1)) (particleLimit u o q f)
""",
)

NONDEGENERATE_HISTORY_MU_LIMIT = Claim(
    name="nondegenerate_history_mu_limit",
    used_by=_NO_RULE,
    statement=("For a scalar-parameter-free μP architecture with smooth training outputs, a finite row "
               "selection through T and a supplied exact raw encoding with Borel kernels, assume a regular "
               "Gaussian replay: retained population squared pivots strictly clear a positive floor, deleted "
               "finite pivots vanish when prior retained pivots clear the floor, and the replay kernels are "
               "polynomially bounded and continuous almost everywhere at their population slots. Each fixed "
               "joint pseudo-Lipschitz test, of any degree, converges completely under the Gaussian primitive "
               "law to the replay population expectation. Conditional ε = 0 extension [TP4b:1419-1425]."),
    terms=(),
    lean_identity="""
∀ {M V B D T : ℕ} (u : Routine M V 0 B) (o : Outputs M V 0 B)
  (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V 0 T D)
  (C : RawEncoding (selected u o q)) (δ : ℝ) (keep : Fin C.length → Bool)
  (hr : C.toOuterTrace.RegularReplay δ keep)
  (hm : ∀ k : Fin C.length, Measurable (fun z : Slots k (C.order k) => C.kernel k z.1 z.2))
  (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p),
  Rate.CvI Rate.SummableRate (fun n => primitiveLaw M V n)
    (fun _ x => empirical u o q f Fin.elim0 x)
    (∫ x, f (fun j => population (stdPi C.length) (C.toOuterTrace.reads δ keep (C.slot j)) x)
      ∂stdPi C.length)
""",
)

ADAM_EPS0_SHALLOW_PREDICTIONS = Claim(
    name="adam_eps0_shallow_predictions",
    used_by=_NO_RULE,
    statement=("For one hidden layer with all input columns and the readout trainable, assume a differentiable "
               "activation with pseudo-Lipschitz derivative, pseudo-Lipschitz errors and the bias-corrected Adam "
               "direction with ε = 0 and 0 < β₂ < 1, which is not pseudo-Lipschitz. If every coordinate of the "
               "population first backward pass is a.s. nonzero, the vector of held-out predictions at any finite "
               "family of input and time pairs converges a.s. on the given space, under the Gaussian law at each "
               "width, to its population limit. Conditional ε = 0 extension [TP4b:1419-1425]."),
    terms=(),
    lean_identity="""
∀ {B d D T : ℕ} (c : AdamMlp.Cfg) (he : c.ε = 0) (h₂ : 0 < c.β₂) (h₂' : c.β₂ < 1)
  (φ : ℝ → ℝ) (hφ : SmoothActivation φ) (ξ : Fin B → Fin d → ℝ)
  (error : ℕ → (Fin B → ℝ) → Fin B → ℝ) (herr : ∀ t b, ∃ L p, PseudoLipschitz (fun z => error t z b) L p)
  (t : Fin D → Fin (T+1)) (test : Fin D → Fin d → ℝ),
  let u : Routine 0 (d+1) 0 B := sharedRoutine c.η error (fun _ g => AdamMlp.adS c g)
  let o : Outputs 0 (d+1) 0 B := fun b => mlpOutput 0 φ (ξ b)
  let q : Selection 0 (d+1) 0 T D := fun j => (t j, mlpOutput 0 φ (test j))
  (∀ v, ∀ᵐ x ∂stdPi (d+1), population (stdPi (d+1)) ((reverseBatch u o 0 .init).vector v) x ≠ 0) →
  ∀ {Ω : Type w} [MeasurableSpace Ω] {ν : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw 0 (d+1) n),
    (∀ n, MeasurePreserving (X n) ν (primitiveLaw 0 (d+1) n)) →
    ∀ᵐ ω ∂ν, Tendsto (fun n j => (mlpOutput 0 φ (test j)).mean
      (run u o (initial Fin.elim0 (X n ω)) (t j).val).1) atTop
      (𝓝 (fun j => particleLimit u o q (fun z => z j)))
""",
)

ADAM_EPS0_TWO_STEP_COUNTEREXAMPLE = Claim(
    name="adam_eps0_two_step_counterexample",
    used_by=_NO_RULE,
    statement=("Counterexample to the unconditional ε = 0 extension of TP4b's μ-limit. TP4b's printed theorems "
               "assume Assumption 2.3.2 [TP4b:678-691]: “φ′, ε_t and Q^l_t (all l,t) are pseudo-Lipschitz”, "
               "satisfied by “SGD and Adam with ε>0” (`docs/papers/tp4b.md`). Take one Gaussian μP softplus "
               "neuron with unit input, both columns trained by bias-corrected Adam with ε = 0, β₁ = β₂ = 1/2 "
               "and η = 1 on the smooth fixed quartic loss w⁴/4 − m w³/3, m the first-branch mean. On one "
               "nested iid Gaussian sample for all widths the first trained logit converges a.s. to m. The "
               "second converges in distribution to a two-point law with distinct atoms, selected by the sign "
               "of a nondegenerate centered Gaussian, and converges in probability to no random variable."),
    terms=(),
    lean_identity="""
(∀ᵐ ω ∂EpsZeroFrontier.nestedLaw, Tendsto
  (fun n => EpsZeroFrontier.prediction EpsZeroFrontier.exampleCfg 1 n ω) atTop
  (𝓝 (EpsZeroFrontier.center 0 1))) ∧
  EpsZeroFrontier.twoPoint EpsZeroFrontier.exampleCfg 1 <
    EpsZeroFrontier.twoPoint EpsZeroFrontier.exampleCfg (-1) ∧
  TendstoInDistribution (EpsZeroFrontier.prediction EpsZeroFrontier.exampleCfg 2) atTop
    (EpsZeroFrontier.twoPoint EpsZeroFrontier.exampleCfg) (fun _ => EpsZeroFrontier.nestedLaw)
    (EpsZeroFrontier.fluctuationLaw 1) ∧
  ∀ L : (ℕ → Seed 2) → ℝ, ¬ TendstoInMeasure EpsZeroFrontier.nestedLaw
    (EpsZeroFrontier.prediction EpsZeroFrontier.exampleCfg 2) atTop L
""",
)

SIGN_DEGENERATE_READOUT = Claim(
    name="sign_degenerate_readout",
    used_by=_NO_RULE,
    statement=("In the iid Gaussian two-hidden-layer μP tanh MLP with zero-target squared loss, unit rate "
               "and one sign step (β₁ = β₂ = ε = 0), the mean of (v₀−v₁) tanh(h²₀) has no deterministic "
               "limit in probability. This rules out a blanket deterministic extension of the empirical "
               "pseudo-Lipschitz readout law to sign updates. TP4b Rem. 2.8.4 [TP4b:1419-1425] conjectures "
               "a relaxation for the separate §2.8 classification results."),
    terms=(),
    lean_identity="""
∀ a : ℝ,
  ¬ Programs.CvP (fun n => GenX.netLawD 2 n) (fun _ x => AdamMlp.eps0Avg (AdamMlp.eps0Cfg 1 0 0 0) x) a
""",
)

RELU_POSITIVE_PRODUCT_COUNTEREXAMPLE = Claim(
    name="relu_positive_product_counterexample",
    used_by=_NO_RULE,
    statement=("TP4b Lemma 3.1.5 [TP4b:3281-3299] is false as stated. The shipped ReLU is measurable, "
               "nonnegative and strictly positive on positive inputs. On three equiprobable outcomes there "
               "are centered, everywhere nonzero X and Y with E[XY] = 1/3 and "
               "E[ReLU(X) ReLU(Y)] = 0. The corrected criterion for nonnegative integrable products is "
               "positive probability that both transformed values are positive (`positive_product_iff`)."),
    terms=(),
    lean_identity="""
Measurable (Ops.relu : ℝ → ℝ) ∧ (∀ x : ℝ, 0 ≤ Ops.relu x) ∧
  (∀ x : ℝ, 0 < x → 0 < Ops.relu x) ∧
  ∃ X Y : Fin 3 → ℝ, (∀ i, X i ≠ 0 ∧ Y i ≠ 0) ∧ (∑ i, X i) = 0 ∧ (∑ i, Y i) = 0 ∧
    (∑ i, X i * Y i) / 3 = 1/3 ∧ (∑ i, Ops.relu (X i) * Ops.relu (Y i)) / 3 = 0
""",
)

SCALAR_READOUT_GRADIENT = Claim(
    name="scalar_readout_gradient",
    used_by=_NO_RULE,
    statement=("At every positive width, if the logits all read the same trainable scalar c, its gradient "
               "is the sum of the incoming errors over the logits. The scalar update in TP4b Thm 2.9.25 "
               "[TP4b:2232, eqn:muP_scalar_update_general] must apply Q to the error-contracted scalar "
               "Jacobian. The same correction applies to each history entry in Thm 2.9.30 [TP4b:2299-2326]."),
    terms=(),
    lean_identity="""
∀ {M V B n : ℕ} (hn : 0 < n) (w : Weights M V 1 n) (χ : Fin B → ℝ),
  (gradient (fun _ : Fin B => Row.scalar 0) w χ).scalar 0 = ∑ b, χ b
""",
)

CLAIMS = (
    SHALLOW_MU_LIMIT, MLP_MU_LIMIT, MLP_TEST_PREDICTIONS, PREDICTION_TRAJECTORY_AE,
    ARCHITECTURE_MU_LIMIT, PRIMITIVE_ARCHITECTURE_MU_LIMIT,
    RANDOM_SCALAR_MU_LIMIT, RANDOM_SCALAR_MU_LIMIT_IN_PROBABILITY, SHIPPED_ADAM_MU_LIMIT,
    HISTORY_MU_LIMIT, HISTORY_MU_LIMIT_COMPLETE, NONDEGENERATE_HISTORY_MU_LIMIT,
    ADAM_EPS0_SHALLOW_PREDICTIONS, ADAM_EPS0_TWO_STEP_COUNTEREXAMPLE,
    SIGN_DEGENERATE_READOUT, RELU_POSITIVE_PRODUCT_COUNTEREXAMPLE, SCALAR_READOUT_GRADIENT,
)

__all__ = claim_exports(globals())
