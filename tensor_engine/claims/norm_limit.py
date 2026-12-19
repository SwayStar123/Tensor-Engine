"""RMS / L2 normalization in Tensor Programs: forward and backward in the infinite-width limit, at init and in training.

Lean: statements generated into `formal/TensorEngine/Generated/NormLimit.lean`; proofs in
`formal/TensorEngine/Proofs/NormLimit.lean` (lemmas under `formal/TensorEngine/Proofs/NormLimit/`).
Formalization round 4.

The network is the MLP of `netsor_mlp_t_steps` with an RMSNorm (executed `Ops.rmsnormGain`) between the first activation and
the hidden matrix, trained by T muP SGD steps through the executed norm backward (`Ops.rmsnormGainVjp`). The
engine's norm rules (`rms_norm_output`, `rms_norm_backward`, `l2_norm_*` in claims/norm.py) say: the output has the scale
of the gain (exponent gain, here 0: Theta(1)) and the backward gain is 1/sqrt(ms + eps) (g + gain - x). The claims
here show that the finite-width identities of those rules survive the infinite-width limit with every limit exponent as
the rule reads it, at init (step 0) and along training. tests/test_claims_norm_limit.py checks the Lean objects against
torch_ops / torch autograd and the limits numerically.
"""
from __future__ import annotations

from .core import Claim

AREA = "NormLimit"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Real", "TensorEngine.Proofs.NormLimit.L2",
                                 "TensorEngine.Proofs.NormLimit.Limits")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_NET = ("Network (`Programs.NormNet`, single input x0 = (1, 0), |x0| = 1): f = ⟨v, act(W x1/√n)⟩_n with x1 = "
        "`Ops.rmsnormGain ε g` of a = act(h1), h1 = U x (x1_i = g_i a_i / sqrt(ms(a) + ε), ms = mean square, ε inside "
        "the root; a norm placed before the hidden matrix, the pre-norm placement of the engine), U : n × 2, W : n × n, "
        "v : n (`NormNet.netX1`, `netH2N`, `netOutN`: the forward pass by the executed ops, readout multiplier 1/n, μP), "
        "trained by T SGD steps with learning rate η n on U, W and v (`NormNet.stateN`; one step `netStepUN`, `netStepWN`, "
        "`netStepVN`). The backward pass is δh2 = ℓ'(f) v act'(h2), δx1 = `Ops.linearT (1/√n) W δh2`, and through the norm "
        "dA = `Ops.rmsnormGainVjp ε g δx1 a` (the executed norm backward: u/r − a ⟨u, a⟩_n/r³, u = g ⊙ δx1, r = sqrt(ms(a) + ε)); "
        "∂L/∂v_i = ℓ'(f) act(h2_i)/n, ∂L/∂W_ij = δh2_i x1_j/(n√n), ∂L/∂U_ij = act'(h1_i) dA_i x_j/n and "
        "∂L/∂g_j = δx1_j rms(a)_j/n (`netGradGN`) are the coordinate "
        "derivatives of ℓ(f) (`norm_mlp_gradient_is_derivative`). The trained network's gain is frozen at the "
        "constant g = (γ, ..., γ) (`stateN`).")

_PROG = ("NETSOR⊤+ program (`NormNet.phiN`, `psiN`, `GN`; `kN T = 2 + (2T + 7)(T + 1)` instructions; matrix 0 = W_0 used "
         "forward on x1_t at `fI t` and transposed on δh2_t at `bI t` for every t ≤ T, every other instruction has its own "
         "fresh matrix with constant input 1 and hosts a moment; block t = μ_t = ms(act(h1_t)), ⟨x1_r, x1_t⟩ (r < t), the "
         "forward use of W, f_t = ⟨v_t, act(h2_t)⟩_n, ⟨δh2_r, δh2_t⟩ (r < t), the transposed use, τ_t = ⟨γ δx1_t, act(h1_t)⟩_n, "
         "υ_t = ms(γ δx1_t), D_t = ms(dA_t)): the network's U = [g0, 0], v = g1, W = W_0 and every later quantity are "
         "functions of the G-vars of W_0 and of these scalar moments; the norm enters the inputs only through the coefficient "
         "s(μ_t) of the moment μ_t (x1_t = γ act(h1_t) s(μ_t)) and, in h1_(t+1) = h1_t − η act'(h1_t) dA_t, through "
         "dA_t = γ δx1_t s(μ_t) − act(h1_t) τ_t s(μ_t)³.")

NORM_MLP_T_STEPS_LIMIT = Claim(
    name="norm_mlp_t_steps_limit",
    used_by=("validation (tests/test_claims_norm_limit.py::test_limit_numeric): the infinite-width limit of T μP SGD steps "
             "of a network with a normalization layer exists; the engine's width exponents for a norm in a μP network "
             "(output Θ(1), backward gain 1/sqrt(ms + ε)) are limits, not just finite-width bounds "
             "(`norm_mlp_executed_limits`)"),
    statement=(_NET + " " + _PROG + " Hypotheses: act, act' (`dact`) and ℓ' (`dl`) Lipschitz, act' bounded (tanh with the "
               "logistic loss, or the squared loss), and the scale function s : ℝ → ℝ of the program Lipschitz (an abstract "
               "hypothesis here; the norm's own scale, used in `norm_mlp_t_steps_executed` and `norm_mlp_executed_limits`, "
               "is `NormNet.sN ε` m = 1/sqrt(max(m, 0) + ε), Lipschitz for ε > 0, `NormNet.sN_lip`). NOT assumed: any nondegeneracy or pivot "
               "hypothesis (the master theorem for mean-square stable nonlinearities needs none), act injective or "
               "bounded, η ≠ 0, a lower bound on μ_t. Then every degree-1 pseudo-Lipschitz average (1/n) Σ_i f(g^0_i, ..., "
               "g^(K−1)_i) of the G-vars (second moments and inner products of G-vars included) and every moment m_b "
               "(the outputs f_t, μ_t, τ_t, υ_t, D_t, the update inner products) converge in probability to the Gaussian "
               "expectation of the limit row map (`NormNet.zStarN`) and to the limit moment m*_b "
               "(`NormNet.momStarN` = E ψ_b(m*_(<b); Z^(b))). Proof: the inputs are mean-square stable at every moment "
               "vector (`NormNet.msStab_phiN`: h1_t, x1_t, δx1_t, dA_t, h2_t, v_t, δh2_t are built from the G-vars, Lipschitz "
               "compositions, sums, coefficients continuous in the moments (s(μ_t), τ_t s(μ_t)³, q_rt, ℓ'(f_t), ...) and "
               "products with the bounded Lipschitz factor act'(h1_t) / act'(h2_t)), the moment functions have stable "
               "averages (`NormNet.avgStab_psiN`), so "
               "`GenX.netsorGenM_master_frozen` (the master theorem of `netsor_moment_master_stable`) applies. "
               "Not covered: ε = 0 (x/sqrt(ms(x)) is not Lipschitz at 0; the limit needs ms* > 0), a learned or "
               "per-coordinate gain, test functions of degree > 1, relu (act' must be Lipschitz), Adam / Muon (the "
               "hidden matrix is trained by SGD), batch > 1, almost-sure convergence, a rate."),
    terms=(),
    lean_identity="""
∀ (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) → Programs.GenX.Lip s →
  (∀ (f : (Fin (Programs.NormNet.kN T) → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ζ : ℝ) (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n
        {Ws | ζ ≤ |(∑ i, f (Programs.NormNet.GN act dact dl s η γ T Ws i)) / n
          - ∫ ξ, f (Programs.NormNet.zStarN act dact dl s η γ T ξ) ∂(Programs.stdPi (Programs.NormNet.kN T))|})
      Filter.atTop (nhds 0)) ∧
  (∀ b (hd_moment_index : b ≤ Programs.NormNet.kN T) (ζ : ℝ) (hd_positive_tolerance : 0 < ζ),
    Filter.Tendsto (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n
        {Ws | ζ ≤ |Programs.NormNet.MoN act dact dl s η γ T Ws b
          - Programs.NormNet.momStarN act dact dl s η γ T b|}) Filter.atTop (nhds 0))
""",
)

NORM_MLP_T_STEPS_EXECUTED = Claim(
    name="norm_mlp_t_steps_executed",
    used_by=("makes `norm_mlp_executed_limits` a statement about the executed network (`Ops.linear`, `Ops.rmsnormGain`, "
             "`Ops.rmsnormGainVjp`); tests/test_claims_norm_limit.py::test_program_is_executed_sgd checks it against torch "
             "autograd"),
    statement=("Exact, every width n, every weight value. " + _NET + " " + _PROG + " With the program's arrays as weights "
               "(`NormNet.stateN`: U = [g0, 0], W = W_0 (matrix 0), v = g1; the program with the scale s = `sN ε` "
               "(`ε` any real, division as in Lean: 1/0 = 0 on both sides), after t ≤ T executed SGD steps: the output on the "
               "training input is the program's moment f_t, the first layer is h1_t (`NormNet.h1N`), the executed norm output "
               "is x1_t = γ act(h1_t) s(μ_t) (`x1N`), the second layer is h2_t, the readout weights are v_t, the backprop "
               "signals are δh2_t = ℓ'(f_t) v_t act'(h2_t), δx1_t (`dxN`: the G-var of the transposed use of W_0 minus "
               "η Σ_(r<t) q_rt x1_r) and, through the executed norm backward `Ops.rmsnormGainVjp`, dA_t (`dAN`), and "
               "the mean square of the norm's input is the moment μ_t. Proof: induction over t on the invariant "
               "W_t x/√n = W_0 x/√n − η Σ_(s<t) ⟨x1_s, x⟩_n δh2_s and its transpose "
               "(`NormNet.invN_succ`), with the norm's backward identified by `Ops.rmsnormVjp_apply`; the weights of the "
               "step are the gradient formulas of `norm_mlp_gradient_is_derivative`. Not formalized: that U = [A𝟙/√n, 0], "
               "v = C𝟙/√n (row sums of iid N(0, 1) matrices) have iid N(0, 1) entries (the network is initialized from the "
               "program's Gaussian arrays)."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Programs.Idx (Programs.NormNet.kN T + 1) n → ℝ) (t : ℕ)
  (hd_step_index : t ≤ T),
  let st := Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t
  let Rw := fun i => Programs.NormNet.RwN act dact dl (Programs.NormNet.sN ε) η γ T Ws i
  let Mo := Programs.NormNet.MoN act dact dl (Programs.NormNet.sN ε) η γ T Ws
  Programs.NormNet.netOutN act ε (fun _ => γ) st.2.1 st.1 st.2.2 ![1, 0] = Mo (Programs.NormNet.oI T t) ∧
  (∀ i, Programs.GenX.netH1 st.1 ![1, 0] i
    = Programs.NormNet.h1N act dact (Programs.NormNet.sN ε) η γ T (Rw i) Mo t) ∧
  (∀ i, Programs.NormNet.netX1 act ε (fun _ => γ) st.1 ![1, 0] i
    = Programs.NormNet.x1N act dact (Programs.NormNet.sN ε) η γ T (Rw i) Mo t) ∧
  (∀ i, Programs.NormNet.netH2N act ε (fun _ => γ) st.2.1 st.1 ![1, 0] i
    = Programs.NormNet.h2N act dact dl η T (Rw i) Mo t) ∧
  (∀ i, st.2.2 i = Programs.NormNet.vN act dact dl η T (Rw i) Mo t) ∧
  (∀ i, Programs.NormNet.netDelta2N act dact dl ε (fun _ => γ) st.2.1 st.1 st.2.2 ![1, 0] i
    = Programs.NormNet.d2N act dact dl η T (Rw i) Mo t) ∧
  (∀ i, Programs.NormNet.netDx1N act dact dl ε (fun _ => γ) st.2.1 st.1 st.2.2 ![1, 0] i
    = Programs.NormNet.dxN act dact (Programs.NormNet.sN ε) η γ T (Rw i) Mo t) ∧
  (∀ i, Programs.NormNet.netDAN act dact dl ε (fun _ => γ) st.2.1 st.1 st.2.2 ![1, 0] i
    = Programs.NormNet.dAN act dact (Programs.NormNet.sN ε) η γ T (Rw i) Mo t) ∧
  Ops.meanSquare n (Programs.NormNet.netAN act st.1 ![1, 0]) = Mo (Programs.NormNet.muI T t)
""",
)

NORM_MLP_GRADIENT_IS_DERIVATIVE = Claim(
    name="norm_mlp_gradient_is_derivative",
    used_by=("`norm_mlp_t_steps_executed` and `NormAdamExec.AsNet.toIR_run` (Adam): the SGD and Adam steps use the "
             "backward formulas `NormNet.netGradVN`, `netGradWN`, `netGradUN` and (Adam, trained gain) `netGradGN` (δh2, "
             "δx1 = `Ops.linearT`, dA = `Ops.rmsnormGainVjp`); this is that they are the gradient of ℓ ∘ f"),
    statement=(_NET + " For act differentiable with derivative act' and ℓ differentiable with derivative ℓ' (every point), "
               "every width n, gain g, weights W, U, v and input x: the derivative at 0 of t ↦ ℓ(f) with one coordinate of the weight "
               "shifted by t is the formula: ∂/∂v_i = ℓ'(f) act(h2_i)/n (`netGradVN`), ∂/∂W_ij = δh2_i x1_j/(n√n) "
               "(`netGradWN`), ∂/∂g_j = δx1_j rms(a)_j/n (`netGradGN`) and, for n > 0 and ms(a) + ε > 0 (the "
               "square root of the norm is differentiable there: automatic for ε > 0), ∂/∂U_ij = act'(h1_i) dA_i x_j/n (`netGradUN`) with dA = `Ops.rmsnormGainVjp ε g δx1 a`: "
               "the perturbation of U_ij moves a_i only, and the norm couples it to every coordinate of x1 "
               "(`NormNet.hasDerivAt_rmsGain_path`: the Jacobian of the executed norm along a path is "
               "g_k (w_k/r − a_k ⟨a, w⟩/(n r³)), the same expression `rms_norm_backward_adjoint` proves as an adjoint). "
               "Deterministic."),
    terms=(),
    lean_identity="""
∀ (act dact ℓ dl : ℝ → ℝ) (ε : ℝ) {n : ℕ}, (∀ x, HasDerivAt act (dact x) x) → (∀ f, HasDerivAt ℓ (dl f) f) →
  ∀ (g : Fin n → ℝ) (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ),
  (∀ i, HasDerivAt (fun t => ℓ (Programs.NormNet.netOutN act ε g W U (fun k => v k + if k = i then t else 0) x))
      (Programs.NormNet.netGradVN act dl ε g W U v x i) 0) ∧
  (∀ i j, HasDerivAt (fun t => ℓ (Programs.NormNet.netOutN act ε g
      (fun k l => W k l + if k = i ∧ l = j then t else 0) U v x))
      (Programs.NormNet.netGradWN act dact dl ε g W U v x i j) 0) ∧
  (∀ j, HasDerivAt (fun t => ℓ (Programs.NormNet.netOutN act ε (fun k => g k + if k = j then t else 0) W U v x))
      (Programs.NormNet.netGradGN act dact dl ε g W U v x j) 0) ∧
  (∀ (hr_at_least_one_term : 0 < n), 0 < Ops.meanSquare n (Programs.NormNet.netAN act U x) + ε → ∀ (i : Fin n) (j : Fin 2),
    HasDerivAt (fun t => ℓ (Programs.NormNet.netOutN act ε g W
      (fun k l => U k l + if k = i ∧ l = j then t else 0) v x))
      (Programs.NormNet.netGradUN act dact dl ε g W U v x i j) 0)
""",
)

NORM_MLP_INIT_SCALE = Claim(
    name="norm_mlp_init_scale",
    used_by=("`norm_mlp_executed_limits` at t = 0: the init limit q* = lim ms(act(h1_0)) of the norm's input is the Gaussian "
             "second moment E act(Z)²; the norm's output scale is then γ² q*/(q* + ε)"),
    statement=("At initialisation (the moment μ_0 = ms(act(h1_0)) of block 0, any number of steps T, any scale function s, "
               "any η, γ): the limit moment is μ*_0 = E act(Z)² for Z ~ N(0, 1) (`NormNet.momStarN`), act Lipschitz. Proof: "
               "g0 (= h1_0 = U x0) is the first use of its matrix with the constant input 1, so its coordinate of the "
               "limit row map is the standard Gaussian coordinate ξ_0 (`GenX.zG_first_use`, limit pivot 1), and the "
               "marginal of ξ_0 under the product Gaussian is N(0, 1). It is positive unless act = 0 almost everywhere."),
    terms=(),
    lean_identity="""
∀ (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ), Programs.GenX.Lip act →
  Programs.NormNet.momStarN act dact dl s η γ T (Programs.NormNet.muI T 0) = ∫ z, act z * act z ∂(gaussianReal 0 1)
""",
)

NORM_MLP_EXECUTED_LIMITS = Claim(
    name="norm_mlp_executed_limits",
    used_by=("validation (tests/test_claims_norm_limit.py::test_limit_numeric, test_norm_rules_in_the_limit): the engine's "
             "norm rules `rms_norm_output` (output scale = the gain's, exponent 0 here) and `rms_norm_backward` (backward "
             "gain 1/sqrt(ms + ε); the radial correction −τ² (μ + 2ε)/(μ + ε)³) hold at infinite width, at init (t = 0) and "
             "along training (t ≤ T)"),
    statement=(_NET + " " + _PROG + " Hypotheses: act, act', ℓ' Lipschitz, act' bounded, ε > 0 (so the norm's "
               "scale function s = `sN ε` is Lipschitz); any η, γ, T and step t ≤ T. NOT assumed: nondegeneracy, η ≠ 0, "
               "any positivity of the limit moments. Notation: μ*, τ*, υ* the limit moments (`NormNet.momStarN`) of μ_t = "
               "ms(a_t), τ_t = ⟨γ δx1_t, a_t⟩_n, υ_t = ms(γ δx1_t) (a_t = act(h1_t) the norm's input, γ δx1_t the gradient "
               "arriving at the norm's output times the gain, `Ops.rmsnormGainVjp`'s u). Then, with the EXECUTED network "
               "after t steps (`NormNet.stateN`, exactly the program by `norm_mlp_t_steps_executed`): (0) μ* ≥ 0; (1) the "
               "output f_t converges to its limit moment; (2) ms(a_t) → μ*, ms(γ δx1_t) → υ*, ⟨γ δx1_t, a_t⟩_n → τ*; (3) "
               "FORWARD, the norm's output scale: ms(x1_t) → γ² μ*/(μ* + ε) (≤ γ²): the engine's `rms_norm_output` "
               "reading is exact in the limit, the output is Θ(1) in width (exponent: the gain) whatever the input's "
               "scale μ* is, up to the factor μ*/(μ* + ε) = 1 − O(ε/μ*); (4) BACKWARD, the gradient leaving the norm: "
               "ms(dA_t) → D* = υ*/(μ* + ε) − τ*² (μ* + 2ε)/(μ* + ε)³ (`NormNet.dAStar`), which is the limit of "
               "`rms_norm_backward`'s finite-width identity ms(dA) = ms(u)/(ms(a) + ε) − ⟨u, a⟩_n² (2 − ms(a)/(ms(a) + ε))/"
               "(ms(a) + ε)²; the program's own moment D_t has the same limit (`momStarN` of D_t = D*); (5) D* ≤ "
               "υ*/(μ* + ε) with equality iff τ* = 0: the engine's backward rule reads the bound (the gradient's scale is "
               "gain × output gradient / input RMS, exponent g + gain − x with x the exponent of sqrt(μ*), here 0), exact "
               "iff the limit gradient is orthogonal to the input (τ* = 0); the correction is the radial share of the "
               "gradient. At t = 0, μ* = E act(Z)² (`norm_mlp_init_scale`); υ*, τ* are the limit moments of the "
               "transposed use of W_0 (in general not Gaussian-independent of the forward pass: the Ż term; the limit row "
               "map holds them; at t = 0 the Ż term vanishes (c* = 0) and τ*_0 = 0, see `norm_mlp_init_backward_attained`). Proof: `norm_mlp_t_steps_limit` for the moments, `norm_mlp_t_steps_executed` to transfer "
               "them to the network, the finite-width identities `rms_norm_output_identity` and "
               "`rms_norm_backward_identity` (uniqueness of the limit in probability identifies D* with the limit of the "
               "program's moment D_t). Not covered: ε = 0 (the engine's default ε is tiny, 1e-12; the limit needs ms* > 0 "
               "there), the gain as a trained parameter, the L2 norm with a fixed eps (`norm_l2_gauge`)."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η γ ε : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∃ B, ∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl → 0 < ε → ∀ t (hd_step_index : t ≤ T),
  let μs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.muI T t)
  let τs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.tauI T t)
  let υs := Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.upI T t)
  0 ≤ μs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Programs.NormNet.netOutN act ε (fun _ => γ)
      (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.1
      (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
      (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.2 ![1, 0])
    (Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.oI T t)) ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netAN act (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        ![1, 0])) μs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netX1 act ε (fun _ => γ) (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        ![1, 0])) (γ ^ 2 * (μs / (μs + ε))) ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
      Programs.NormNet.netDx1N act dact dl ε (fun _ => γ) (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.2 ![1, 0] j)) υs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => (∑ j, γ *
      Programs.NormNet.netDx1N act dact dl ε (fun _ => γ) (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.2 ![1, 0] j
      * Programs.NormNet.netAN act (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        ![1, 0] j) / n) τs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netDAN act dact dl ε (fun _ => γ) (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws t).2.2 ![1, 0]))
    (Programs.NormNet.dAStar ε υs τs μs) ∧
  Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.dI T t)
    = Programs.NormNet.dAStar ε υs τs μs ∧
  Programs.NormNet.dAStar ε υs τs μs ≤ υs / (μs + ε) ∧
  (Programs.NormNet.dAStar ε υs τs μs = υs / (μs + ε) ↔ τs = 0)
""",
)

NORM_L2_GAUGE = Claim(
    name="norm_l2_gauge",
    used_by=("validation: the L2 gauge's training equals the RMS network's (exponents from `l2_norm_output` / "
             "`l2_norm_backward`)"),
    statement=("For n > 0 and any ε̄: (1) the executed unit-L2 norm `Ops.l2normGain (n ε̄) g x` (x_i/sqrt(Σ x² + n ε̄) g_i; its "
               "entries are n^(-1/2) times those of the RMSNorm) is `Ops.rmsnormGain ε̄ g x` / √n, entrywise, and "
               "(2) its backward map is `Ops.l2normVjp (n ε̄) u x` = `Ops.rmsnormVjp ε̄ u x` / √n. (3) Hence the "
               "L2-normalised network whose hidden layer applies W to the L2 output WITHOUT the 1/√n multiplier (the "
               "L2 norm supplies the √n: h2 = `Ops.linear 1 W (l2normGain (n ε̄) g a)`, `NormNet.netH2L`) has, pointwise "
               "at any weights and gain, exactly the RMS network's second layer h2 (`netH2N`), and its executed backward through "
               "`Ops.l2normGainVjp` of the gradient `Ops.linearT 1 W δh2` at the L2 output (= √n δx1, `NormNet.netDAL`) "
               "is exactly dA (`netDAN`). (4) So the SGD training of the L2 network (`NormNet.stateL`: the executed "
               "L2 "
               "gradients, same init and learning rates) equals the RMS network's `stateN` at every step, and "
               "inherits "
               "`norm_mlp_t_steps_executed` / `norm_mlp_executed_limits` with eps = n ε̄. The gain γ is frozen (not "
               "trained) and "
               "the L2 backward formulas are the executed ops' VJPs written by hand, not proved to be derivatives of "
               "the "
               "L2 loss (unlike the RMS network's `netGrad*N`; (2), (3) tie them to those). "
               "In the engine's reading the L2 output has "
               "exponent gain − size/2 and backward g + gain − size/2 − x; here size/2 is exactly the 1/√n between the "
               "two gauges. Not "
               "covered: the engine's executed L2 norm has a FIXED eps (ε̄ = eps/n → 0 with the width: the ε = 0 "
               "limit of "
               "the RMS network, proved only at init, `norm_mlp_init_eps0`)."),
    terms=(),
    lean_identity="""
(∀ {n : ℕ} (hr_at_least_one_term : 0 < n) (eps : ℝ) (g x : Fin n → ℝ) (i : Fin n),
    Ops.l2normGain (n * eps) g x i = Ops.rmsnormGain eps g x i / Real.sqrt n) ∧
  (∀ {n : ℕ} (hr_at_least_one_term : 0 < n) (eps : ℝ) (u x : Fin n → ℝ) (i : Fin n),
    Ops.l2normVjp (n * eps) u x i = Ops.rmsnormVjp eps u x i / Real.sqrt n) ∧
  (∀ (act dact dl : ℝ → ℝ) (ε : ℝ) {n : ℕ} (hr_at_least_one_term : 0 < n) (g : Fin n → ℝ) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (x : Fin 2 → ℝ) (i : Fin n),
    Programs.NormNet.netH2L act ε g W U x i = Programs.NormNet.netH2N act ε g W U x i ∧
    Programs.NormNet.netDAL act dact dl ε g W U v x i = Programs.NormNet.netDAN act dact dl ε g W U v x i) ∧
  (∀ (act dact dl s : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (hr_at_least_one_term : 0 < n),
    ∀ (Ws : Programs.Idx (Programs.NormNet.kN T + 1) n → ℝ)
    (t : ℕ), Programs.NormNet.stateL act dact dl s ε η γ T Ws t = Programs.NormNet.stateN act dact dl s ε η γ T Ws t)
""",
)


NORM_MLP_INIT_EPS0 = Claim(
    name="norm_mlp_init_eps0",
    used_by=("the ε = 0 case of the norm layer at initialisation (the engine's default eps is 1e-12): forward ms(x1) → γ² "
             "exactly, backward ms(dA) → υ*/μ* − τ*²/μ*²"),
    statement=("The RMSNorm with eps = 0 (x1 = γ a/sqrt(ms(a)); `Ops.rmsnormGain 0`; Lean's 1/0 = 0 where ms(a) = 0) at "
               "INITIALISATION (the T = 0 program, `kN 0` = 9 instructions: only step 0, forward and backward) of the network of `norm_mlp_t_steps_executed` (the executed state after 0 steps: U = [g0, 0], "
               "W = W_0, v = g1, the program's first two G-vars and matrix 0, independent of the program's scale function s "
               "(`NormNet.stateN_zero_indep`), so s is arbitrary here). Hypotheses: act, act', ℓ' Lipschitz, act' bounded, act "
               "not identically 0. Then there are limits μ* = E act(Z)² > 0 (Z ~ N(0, 1): positive because act is continuous "
               "and not 0 everywhere and the Gaussian charges open sets, `NormNet.muStar_pos`), υ*, τ* with: ms(act(h1)) → "
               "μ*; FORWARD ms(x1) → γ² (the output has exactly the gain's scale, no ε correction); the gradient arriving "
               "at the norm, ms(γ δx1) → υ*, ⟨γ δx1, a⟩_n → τ*; BACKWARD ms(dA) → υ*/μ* − τ*²/μ*² (`NormNet.dAStar 0`, the "
               "ε = 0 form of `norm_mlp_executed_limits` (4)). Proof: x/sqrt(ms(x)) is not Lipschitz at 0, but at init the "
               "program reads the scale only at μ_0 = ms(act(h1_0)) → μ* > 0. The program with the truncated scale "
               "s_δ(m) = 1/sqrt(max(m, δ)), δ = μ*/2 (`NormNet.sD`, Lipschitz) has the limits of `norm_mlp_t_steps_limit`, "
               "and coincides with the executed eps = 0 network on the event {μ_0 ≥ δ} (where s_δ(μ_0) = 1/sqrt(μ_0), "
               "`NormNet.stateN_identity`), whose probability tends to 1 (`NormNet.cvp_of_good`). τ* = 0 at init is proved in `norm_mlp_init_backward_attained`. Not covered: steps t ≥ 1 with ε = 0 (needs μ*_t > 0 along training, not derived); the L2 norm with "
               "a fixed eps (ε̄ = eps/n → 0 is this case at init, but the program's eps would depend on n)."),
    terms=(),
    lean_identity="""
∀ (act dact dl s : ℝ → ℝ) (η γ : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → (∃ B, ∀ x, |dact x| ≤ B) →
  Programs.GenX.Lip dl → (∃ x, act x ≠ 0) →
  ∃ μs τs υs : ℝ, μs = ∫ z, act z * act z ∂(gaussianReal 0 1) ∧ 0 < μs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netAN act (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0])) μs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netX1 act 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0])) (γ ^ 2) ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
      Programs.NormNet.netDx1N act dact dl 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.1
        (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.2
        ![1, 0] j)) υs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => (∑ j, γ *
      Programs.NormNet.netDx1N act dact dl 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.1
        (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.2
        ![1, 0] j
      * Programs.NormNet.netAN act (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 ![1, 0] j) / n) τs ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netDAN act dact dl 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.1
        (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.2
        ![1, 0])) (Programs.NormNet.dAStar 0 υs τs μs)
""",
)

NORM_MLP_INIT_BACKWARD_ATTAINED = Claim(
    name="norm_mlp_init_backward_attained",
    used_by=("`rms_norm_backward` at initialisation: the engine reads the bound mean(dx²) ≤ mean(u²)/(ms + ε); in the infinite-width "
             "limit at init it is attained exactly (the radial share of the gradient vanishes)"),
    statement=("At INITIALISATION (step 0 of the network of `norm_mlp_t_steps_executed`) the radial term of "
               "`norm_mlp_executed_limits` (4) vanishes: τ*_0, the limit moment of ⟨γ δx1_0, a_0⟩_n (`norm_mlp_executed_limits` (2)), is 0, so the executed norm backward "
               "satisfies ms(dA_0) → υ*_0/(μ*_0 + ε) (ε > 0, any number of steps T; hypotheses as `norm_mlp_executed_limits`): "
               "the engine's `rms_norm_backward` bound mean(dx²) ≤ mean(u²)/(ms(x) + ε) is attained exactly in the "
               "limit, the gradient scale is gain × (output gradient)/sqrt(ms + ε) with no radial deficit. And, for the RMSNorm with "
               "ε = 0 (T = 0 program, act not identically 0, the scale s arbitrary, hypotheses as `norm_mlp_init_eps0`), there are limits μ* = E act(Z)² > 0 "
               "and υ* with ms(γ δx1_0) → υ* and ms(dA_0) → υ*/μ*. Proof: the transposed use of W_0 at step 0 has limit "
               "coefficient c*_(bI 0, fI 0) = E[ξ_f ℓ'(f*) v act'(h2)] = 0 because v = g1 is a first use, an independent "
               "mean-zero Gaussian coordinate ξ_1 (`NormNet.cStar_zero`; this is the backward being GIA, b* = 0, with the "
               "readout seeding it); h* = 0 always, so its limit G-var is its pivot times its own fresh coordinate "
               "(`NormNet.zG_coord_free`), which is independent of act(ξ_0) (`NormNet.momStarN_tau_zero`: τ*_0 = 0); then "
               "`dAStar ε υ 0 μ = υ/(μ + ε)`. For t ≥ 1 τ* ≠ 0 in general (numerically τ*_1 ≈ −0.05, tests/"
               "test_claims_norm_limit.py::test_limit_numeric), so the bound is not attained along training."),
    terms=(),
    lean_identity="""
(∀ (act dact dl : ℝ → ℝ) (η γ ε : ℝ) (T : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  (∃ B, ∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl → 0 < ε →
  Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.tauI T 0) = 0 ∧
  Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Ops.meanSquare n
      (Programs.NormNet.netDAN act dact dl ε (fun _ => γ)
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws 0).2.1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws 0).1
        (Programs.NormNet.stateN act dact dl (Programs.NormNet.sN ε) ε η γ T Ws 0).2.2 ![1, 0]))
    (Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.upI T 0)
      / (Programs.NormNet.momStarN act dact dl (Programs.NormNet.sN ε) η γ T (Programs.NormNet.muI T 0) + ε))) ∧
  (∀ (act dact dl s : ℝ → ℝ) (η γ : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → (∃ B, ∀ x, |dact x| ≤ B) →
    Programs.GenX.Lip dl → (∃ x, act x ≠ 0) →
    ∃ μs υs : ℝ, μs = ∫ z, act z * act z ∂(gaussianReal 0 1) ∧ 0 < μs ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n (fun j => γ *
        Programs.NormNet.netDx1N act dact dl 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.1
          (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.2
          ![1, 0] j)) υs ∧
    Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN 0 + 1) n) (fun n Ws => Ops.meanSquare n
        (Programs.NormNet.netDAN act dact dl 0 (fun _ => γ) (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.1
          (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).1 (Programs.NormNet.stateN act dact dl s 0 η γ 0 Ws 0).2.2
          ![1, 0])) (υs / μs))
""",
)

NORM_MLP_TANH_LOGISTIC = Claim(
    name="norm_mlp_tanh_logistic",
    used_by=("non-vacuity of `norm_mlp_t_steps_limit`, `norm_mlp_executed_limits`, `norm_mlp_init_eps0`, "
             "`norm_mlp_gradient_is_derivative`, `norm_mlp_init_backward_attained`: tanh with the logistic loss satisfies every hypothesis"),
    statement=("act = tanh, act' = 1 − tanh², ℓ = logistic loss log(1 + e^(−f)) with ℓ' = `GenX.dlogistic`: tanh, tanh' and ℓ' "
               "are Lipschitz, |tanh'| ≤ 1, tanh ≢ 0, and tanh / the logistic loss have these derivatives at every point "
               "(the hypotheses on act, act', ℓ' of the claims listed in used_by; the remaining hypothesis of `norm_mlp_t_steps_limit`, Lipschitz s, is witnessed by the norm's scale `NormNet.sN ε` for every ε > 0, `NormNet.sN_lip`, which `norm_mlp_executed_limits` uses; ε > 0 is the norm's eps, η, γ, T arbitrary); hence for "
               "every η, γ, ε > 0, T and t ≤ T the executed network's output after t steps converges in probability to "
               "its limit moment (the first conjunct of the conclusion of `norm_mlp_executed_limits`; "
               "the rest follows the same way), and for every η, γ, ε > 0, T the limit moment τ*_0 = 0 "
               "(`norm_mlp_init_backward_attained`). The Gaussian law of the initial weights in network form (U = A1/√n, "
               "v = C1/√n) is not restated (as for the other MLP instances)."),
    terms=(),
    lean_identity="""
((∀ x, HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x) ∧ (∀ f, HasDerivAt Programs.GenX.logistic (Programs.GenX.dlogistic f) f) ∧
  Programs.GenX.Lip Real.tanh ∧ Programs.GenX.Lip (fun y => 1 - Real.tanh y ^ 2) ∧
  Programs.GenX.Lip Programs.GenX.dlogistic ∧ (∃ B, ∀ x, |1 - Real.tanh x ^ 2| ≤ B) ∧ (∃ x, Real.tanh x ≠ 0) ∧
  (∀ ε : ℝ, 0 < ε → Programs.GenX.Lip (Programs.NormNet.sN ε))) ∧
  (∀ (η γ ε : ℝ) (T : ℕ), 0 < ε → ∀ t (hd_step_index : t ≤ T),
    Programs.CvP (fun n => Programs.matsLaw (Programs.NormNet.kN T + 1) n) (fun n Ws => Programs.NormNet.netOutN Real.tanh ε (fun _ => γ)
      (Programs.NormNet.stateN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε) ε η γ T Ws t).2.1
      (Programs.NormNet.stateN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε) ε η γ T Ws t).1
      (Programs.NormNet.stateN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε) ε η γ T Ws t).2.2
      ![1, 0])
    (Programs.NormNet.momStarN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε) η γ T
      (Programs.NormNet.oI T t))) ∧
  (∀ (η γ ε : ℝ) (T : ℕ), 0 < ε →
    Programs.NormNet.momStarN Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic (Programs.NormNet.sN ε) η γ T
      (Programs.NormNet.tauI T 0) = 0)
""",
)

CLAIMS: tuple[Claim, ...] = (NORM_MLP_T_STEPS_LIMIT, NORM_MLP_T_STEPS_EXECUTED, NORM_MLP_GRADIENT_IS_DERIVATIVE,
                             NORM_MLP_INIT_SCALE, NORM_MLP_EXECUTED_LIMITS, NORM_MLP_INIT_EPS0, NORM_MLP_INIT_BACKWARD_ATTAINED,
                             NORM_L2_GAUGE, NORM_MLP_TANH_LOGISTIC)
