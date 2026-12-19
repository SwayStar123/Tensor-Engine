"""Universality of the Tensor Programs limits: the same Gaussian limit under non-Gaussian initial weights.

Lean: statements generated into `formal/TensorEngine/Generated/Universality.lean`; proofs in
`formal/TensorEngine/Proofs/Universality.lean` (lemmas under `formal/TensorEngine/Proofs/Programs/Univ/`).

These claims justify `init_law` (`InitLaw.UNIFORM`, `InitLaw.ORTHOGONAL`): which programs keep the Gaussian init's
limit when a hidden matrix is drawn from another law. No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Universality"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Univ.GeneralWitness",
                                 "TensorEngine.Proofs.Programs.Univ.Haar.Witness",
                                 "TensorEngine.Proofs.Programs.Univ.Layered.Nets",
                                 "TensorEngine.Proofs.Programs.Univ.ReluWitness",
                                 "TensorEngine.Proofs.NetLaw.Transport")
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_PROGRAM = ("NETSOR⊤ program of K instructions on M square n x n matrices W_0..W_(M-1) (`Programs.gvarsT`): "
            "instruction k < K computes g^k = `Ops.linear (σ_k/√n) W_(mat k) φ_k(g^0..g^(k-1))` (rowwise: φ_k "
            "applied to the earlier G-vars of each row), `Ops.linearT` (W_(mat k)ᵀ) when tr k; any matrix pattern, "
            "reuse and transposes")

_CONCLUSION = ("test average of ψ over the rows converges in probability to its Gaussian-limit expectation "
               "(`Programs.Univ.MasterConcl`): for every ε > 0, P(|(1/n) Σ_i ψ(g_i) - E ψ(Z)| ≥ ε) → 0 as n → ∞, "
               "Z the Gaussian limit of the G-vars (`Programs.zG` at `Programs.thetaStarG`), P the law of the matrices")

_PSEUDO = ("pseudo-Lipschitz of degree p, |ψ u - ψ v| ≤ L (1 + ‖u‖ + ‖v‖)^p ‖u - v‖ (sup norm, "
           "`Limits.PseudoLipschitz`)")

_STD = ("standardised entry law (`Programs.Univ.Std`: probability, mean 0, variance 1). A law of variance s² is the "
        "standardised one scaled by s; `Ops.linear` is linear in its factor, so s multiplies the factor σ_k/√n of "
        "every instruction using that matrix, i.e. it enters through σ_k (any σ is allowed), not through a separate "
        "theorem. The law μ must not depend on n: low-precision rounding of the draw and width-dependent absolute "
        "truncation are excluded")

_POLY = ("every φ_k smooth with polynomially bounded derivatives (`Programs.Univ.PolySmooth`; formalised for "
         "constants, coordinates, tanh, 1 - tanh² and their compositions, sums and constant multiples; "
         "Ops.silu is also formalised by Blocks.CDC.polySmooth_silu_coord. GELU and softplus remain "
         "paper-only examples here; NOT relu, which is not C^∞)")

_VECTORS = ("Only the n x n matrices are drawn from the law: input maps, readouts and other vector-like parameters "
            "(fan not growing) are not covered and keep the Gaussian law, as the program's constant first input does.")


def _master(hypothesis: str) -> str:
    return f"""
∀ {{μ : Measure ℝ}}, {hypothesis}
  ∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
    (∀ k, Programs.Univ.PolySmooth (φ k)) → ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz ψ L p → Programs.Univ.MasterConcl (Programs.Univ.iidLaw μ M) mat tr σ φ K ψ
"""


NETSOR_GENERAL_MASTER_UNIV = Claim(
    name="netsor_general_master_univ",
    used_by=("`init_law.stated` for `InitLaw.UNIFORM`: smooth programs keep the Gaussian init's limit under any "
             "iid standardised law with every moment finite"),
    statement=(f"A {_PROGRAM}, matrices with i.i.d. {_STD} entries of finite moments of every order "
               f"(`Integrable |x|^k` for all k); {_POLY}; ψ {_PSEUDO} of ANY degree p. Then the {_CONCLUSION} "
               "(the Gaussian entries' limit, `Programs.matsLaw`). Qualitative (convergence in probability, no "
               f"rate). {_VECTORS} Proof: Lindeberg swap of the entries (cubic bound O(1/√n) on smooth test "
               "functions of the program), then the degree-p master theorem by mollification."),
    terms=(),
    lean_identity=_master("""Programs.Univ.Std μ →
    (∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) →"""),
)

NETSOR_GENERAL_MASTER_UNIV_SUBG = Claim(
    name="netsor_general_master_univ_subg",
    used_by=("the sub-Gaussian form of `netsor_general_master_univ` (bounded laws such as the engine's uniform "
             "draw); not cited by `init_law.stated`"),
    statement=("`netsor_general_master_univ` with the moment hypothesis replaced by sub-Gaussianity "
               "(`Programs.Univ.SubG`: some c with E exp(s x) ≤ exp(c s²/2); every bounded mean-0 law is, so is "
               "N(0, 1); sub-Gaussian implies every moment finite). Same conclusion, same exclusions (relu, "
               "vector-like parameters)."),
    terms=(),
    lean_identity=_master("""Programs.Univ.Std μ → Programs.Univ.SubG μ →"""),
)

MASTER_UNIV_MIX = Claim(
    name="master_univ_mix",
    used_by=("the Lean step to the network-law corollaries (`netsor_mlp_t_steps_network_law_univ`: the matrices in S "
             "iid μ, the rest N(0, 1)); no `InitLaw` or `init_law.stated` offers mixed laws"),
    statement=("`netsor_general_master_univ` when only the matrices in a set S of {0..M-1} have i.i.d. μ entries "
               "(`Programs.Univ.mixLaw`: the others are Gaussian), μ standardised with every moment finite. Same "
               "conclusion and exclusions; S = everything is `netsor_general_master_univ`. Also: `mixLaw μ univ` is "
               "`iidLaw μ M` and `mixLaw μ ∅` is the Gaussian law `matsLaw M`, so the mixed laws contain both."),
    terms=(),
    lean_identity="""
(∀ {μ : Measure ℝ}, Programs.Univ.Std μ → (∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) →
  ∀ {M : ℕ} (S : Finset (Fin M)) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ), (∀ k, Programs.Univ.PolySmooth (φ k)) →
    ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      Programs.Univ.MasterConcl (fun n => Programs.Univ.mixLaw μ S n) mat tr σ φ K ψ) ∧
  (∀ {M : ℕ} (μ : Measure ℝ) (n : ℕ),
    Programs.Univ.mixLaw μ (Finset.univ : Finset (Fin M)) n = Programs.Univ.iidLaw μ M n) ∧
  (∀ {M : ℕ} (μ : Measure ℝ) (n : ℕ), Programs.Univ.mixLaw μ (∅ : Finset (Fin M)) n = Programs.matsLaw M n)
""",
)

NETSOR_GENERAL_MASTER_UNIV_LIP = Claim(
    name="netsor_general_master_univ_lip",
    used_by=("`init_law.stated` for `InitLaw.UNIFORM`: Lipschitz nonlinearities including relu, leaky relu and "
             "hard tanh, at test functions of every degree"),
    statement=(f"A {_PROGRAM}, matrices with i.i.d. {_STD} sub-Gaussian entries; every φ_k Lipschitz (relu, leaky "
               f"relu, hard tanh, tanh; no smoothness); ψ pseudo-Lipschitz of ANY degree. Then the {_CONCLUSION}. NOT "
               f"covered: non-smooth φ that is not Lipschitz (e.g. relu²). {_VECTORS} Proof: degree 1 by "
               "mollifying φ_k (PolySmooth within δ) and program stability, the operator norm of a sub-Gaussian "
               "matrix being ≤ 8√c with probability → 1 (`operator_norm_subgaussian`); every degree from uniform "
               "moments of single coordinates (cavity: row and column γ of every matrix zeroed) and the degree "
               "upgrade (`degree_upgrade`, weak-tail form, any law)."),
    terms=(),
    lean_identity="""
∀ {μ : Measure ℝ}, Programs.Univ.Std μ → Programs.Univ.SubG μ →
  ∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
    (∀ k, ∃ L : ℝ, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖) →
    ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      Programs.Univ.MasterConcl (Programs.Univ.iidLaw μ M) mat tr σ φ K ψ
""",
)

NETSOR_LAYERED_UNIV = Claim(
    name="netsor_layered_univ",
    used_by=("`init_law.stated` for `InitLaw.UNIFORM`: the forward pass at init for any pseudo-Lipschitz "
             "nonlinearity (relu, relu²) under any iid standardised law with every moment finite"),
    statement=("A LAYERED program without transposes (`Programs.gvarsR`: g^k = `Ops.linear (σ_k/√n) W_(mat k) "
               "φ_k(g^0..g^(k-1))`; `Programs.Univ.Layered`: φ_k reads only G-vars of matrices with smaller index: "
               "an acyclic matrix read-graph, the init forward pass of a feed-forward net; stronger than \"no matrix "
               "multiplies a vector computed from itself\", which a cross pattern A(B(·)), B(A(·)) would satisfy and "
               "`Layered` excludes) on matrices with i.i.d. standardised entries of "
               "finite moments of every order (`Integrable |x|^k` for all k); every φ_k pseudo-Lipschitz of any "
               "degree (relu included); ψ pseudo-Lipschitz of ANY degree. "
               "Then for every ε > 0, P(|(1/n) Σ_i ψ(g_i) - E ψ(Z)| ≥ ε) → 0, Z = `Programs.mv (Programs.limStage "
               "mat σ φ K)` of a standard Gaussian vector (the limit of the Gaussian init). Init only: with "
               "transposed uses (the backward pass, training) the layered hypothesis fails and this theorem says "
               "nothing; vector-like parameters keep the Gaussian law. The hypotheses are satisfiable by real networks, "
               "with a general input Gram: for any d, L, B, act and batch inputs x_b ∈ ℝ^d, the program with d input "
               "maps (instructions j < d, φ = 1, matrices U_j, so g^{0,j} = σ_j U_j 1/√n) and then L hidden matrices "
               "each used once per input (use (l, b) = instruction d + lB + b; `Programs.Univ.netMat d L B` assigns "
               "matrices) is `Layered` for (a) the depth-L MLP (`Programs.Univ.batchMlpPhi`: use (0, b) is fed "
               "act(Σ_j x_bj g^{0,j}), the first-layer pre-activation, a linear map inside φ; use (l, b) is fed act "
               "of use (l - 1, b)) and (b) the residual-stream network x^{l,b} = x^{l-1,b} + act(h^{l,b}) "
               "(`Programs.Univ.streamPhi`: use (l, b) is fed Σ_j x_bj g^{0,j} + Σ_{l' < l} act of use (l', b)). "
               "The batch's input Gram is that of the x_b (any rank up to d); the input maps are matrices of this "
               "program, so under the law they are drawn from μ, not Gaussian."),
    terms=(),
    lean_identity="""
(∀ {μ : Measure ℝ}, Programs.Univ.Std μ → (∀ k : ℕ, Integrable (fun x => |x| ^ k) μ) →
  ∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ),
    Programs.Univ.Layered mat φ K → (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw μ M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsR mat σ φ n K Ws i)) / n
          - ∫ ξ, ψ (Programs.mv (Programs.limStage mat σ φ K) ξ) ∂(Programs.stdPi K)|}) Filter.atTop (nhds 0)) ∧
  (∀ {d L B : ℕ} [hd_matrix_index : NeZero (d + L)] (act : ℝ → ℝ) (x : ℕ → Fin d → ℝ),
    Programs.Univ.Layered (Programs.Univ.netMat d L B) (Programs.Univ.batchMlpPhi d B x act) (d + L * B) ∧
    Programs.Univ.Layered (Programs.Univ.netMat d L B) (Programs.Univ.streamPhi d B x act) (d + L * B))
""",
)

NETSOR_LAYERED_HAAR = Claim(
    name="netsor_layered_haar",
    used_by=("`init_law.stated` for `InitLaw.ORTHOGONAL`: the layered forward pass at init from Haar-orthogonal "
             "square matrices has the Gaussian init's limit, any pseudo-Lipschitz nonlinearity, every test degree"),
    statement=("A layered program (as `netsor_layered_univ`: no transposes, φ_k reads only G-vars of earlier "
               "matrices) with every φ_k pseudo-Lipschitz of any degree (relu and relu² included) on M independent "
               "Haar-orthogonal n x n matrices "
               "scaled by √n (`Programs.Univ.Haar.haarMats`: entries √n O, entry RMS 1, used with the factor "
               "1/√n; `setup_runtime.orthogonal_` at std s for a square matrix, s entering through σ_k, is exactly "
               "torch.nn.init.orthogonal_: torch multiplies Q by sign(diag R), which is Gram-Schmidt of a Gaussian "
               "matrix with diag(R) > 0). For ψ pseudo-Lipschitz of "
               "any degree p and every ε > 0, P(|(1/n) Σ_i ψ(g_i) - E ψ(Z)| ≥ ε) → 0, Z the Gaussian init's "
               "limit (`Programs.mv (Programs.limStage ..)`). Square matrices only (a rectangular Q is not "
               "covered); with transposed uses the limit differs (`haar_transposed_witness`); vector-like "
               "parameters keep the Gaussian law. Proof: a Gaussian-to-Haar coupling matrix by matrix, the Haar "
               "program being exactly the program on Gaussian matrices with each matrix replaced by the "
               "orthogonal factor of its inputs, mean-square close to the Gaussian one; degree p from bounded "
               "empirical row moments (O x for x independent of O is ‖x‖ times a normalised Gaussian vector)."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ),
  Programs.Univ.Layered mat φ K → (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n : ℕ => Programs.Univ.Haar.haarMats M n {Ws | ε ≤ |(∑ i, ψ (Programs.gvarsR mat σ φ n K Ws i)) / n
        - ∫ ξ, ψ (Programs.mv (Programs.limStage mat σ φ K) ξ) ∂(Programs.stdPi K)|}) Filter.atTop (nhds 0)
""",
)

HAAR_ORTHOGONAL_INIT = Claim(
    name="haar_orthogonal_init",
    used_by=("the model of `setup_runtime.orthogonal_`'s draw (orthogonal, left and right invariant, an isometry at "
             "the engine's scale) under `netsor_layered_haar`; not cited by `init_law.stated`"),
    statement=("The orthogonal init law (`Programs.Univ.Haar.haarLaw n`: the Q of Gram-Schmidt on the columns of an "
               "n x n matrix with i.i.d. N(0, 1) entries, torch's QR with the diag(R) > 0 sign fix) satisfies: "
               "(1) it is supported on the orthogonal group, almost surely; (2) it is left and right invariant, "
               "`haarLaw.map (U * ·) = haarLaw` and `haarLaw.map (· * V) = haarLaw` for every orthogonal U, V; "
               "(3) under `haarMats` (entries √n O) every matrix used with 1/√n has operator norm ≤ 1 almost "
               "surely at every width n (probability of the complement exactly 0, `Programs.Stab.OpNormLe`): "
               "the stability constant is 1 instead of 8√c. Square matrices only. No statement about entry "
               "moments beyond what (1)-(3) imply."),
    terms=(),
    lean_identity="""
(∀ n : ℕ, ∀ᵐ A ∂Programs.Univ.Haar.haarLaw n, A ∈ Matrix.orthogonalGroup (Fin n) ℝ) ∧
  (∀ {n : ℕ} {U : Matrix (Fin n) (Fin n) ℝ} (hd_haar_action : U ∈ Matrix.orthogonalGroup (Fin n) ℝ),
    (Programs.Univ.Haar.haarLaw n).map (U * ·) = Programs.Univ.Haar.haarLaw n) ∧
  (∀ {n : ℕ} {V : Matrix (Fin n) (Fin n) ℝ} (hd_haar_action : V ∈ Matrix.orthogonalGroup (Fin n) ℝ),
    (Programs.Univ.Haar.haarLaw n).map (· * V) = Programs.Univ.Haar.haarLaw n) ∧
  (∀ (M n : ℕ) (w : Fin M), Programs.Univ.Haar.haarMats M n
    {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) 1} = 0)
""",
)

HAAR_TRANSPOSED_WITNESS = Claim(
    name="haar_transposed_witness",
    used_by=("the witness `init_law.stated` mentions for `InitLaw.ORTHOGONAL`: with a transposed use the limit "
             "differs from the Gaussian init's, so `netsor_layered_haar` cannot be extended to training"),
    statement=("The one-matrix program g⁰ = W 1/√n, g¹ = Wᵀ g⁰/√n (σ = 1, W n x n, `Programs.Univ.Haar.witG`; "
               "ms(v) = (1/n) Σ_i v_i², `Programs.Stab.ms`). Under Haar-orthogonal W (`haarMats 1 n`, entries √n O) "
               "g¹ = OᵀO 1 = 1 exactly, so ms(g¹) = 1 almost surely at every width n ≥ 1; under N(0, 1) entries "
               "ms(g¹) → 2 in probability (the transposed master theorem: Z¹ = ξ₁ + 1). So the Haar limit differs "
               "from the Gaussian one once a matrix is used transposed after a forward use. One program, test "
               "function u₁²: not a classification of which programs differ."),
    terms=(),
    lean_identity="""
(∀ {n : ℕ} (hr_at_least_one_term : 0 < n), ∀ᵐ Ws ∂Programs.Univ.Haar.haarMats 1 n,
    Programs.Stab.ms (fun j => Programs.Univ.Haar.witG Ws j 1) = 1) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n : ℕ => Programs.matsLaw 1 n
    {Ws | ε ≤ |Programs.Stab.ms (fun j => Programs.Univ.Haar.witG Ws j 1) - 2|}) Filter.atTop (nhds 0))
""",
)

OPERATOR_NORM_SUBGAUSSIAN = Claim(
    name="operator_norm_subgaussian",
    used_by=("the stability bound behind `netsor_general_master_univ_lip` (cited by `init_law.stated` for "
             "`InitLaw.UNIFORM`): ‖W/√n‖ is bounded for sub-Gaussian entries"),
    statement=("For one n x n matrix with independent entries that are each sub-Gaussian with parameter c "
               "(`ProbabilityTheory.HasSubgaussianMGF id c`; any entry laws, not necessarily identical): the probability that "
               "‖W/√n‖ (Euclidean operator norm, `Programs.Stab.OpNormLe`) exceeds 8√c is at most "
               "(81 e^(-8))^n at every n (`Programs.Univ.prodLaw`); for i.i.d. entries ~ μ it therefore tends to "
               "0 as n → ∞ (`Programs.Univ.iidLaw`). The constant 8 is what the 1/4-net argument gives (the sharp "
               "one is 2√(variance) + o(1)); no claim about the sharp constant."),
    terms=(),
    lean_identity="""
(∀ {M n : ℕ} {c : NNReal} {ν : Programs.Idx M n → Measure ℝ} [hd_probability_space : ∀ e, IsProbabilityMeasure (ν e)],
    (∀ e, ProbabilityTheory.HasSubgaussianMGF id c (ν e)) → ∀ w : Fin M,
      Programs.Univ.prodLaw ν {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n)
        (8 * Real.sqrt c)} ≤ ENNReal.ofReal ((81 * Real.exp (-8)) ^ n)) ∧
  (∀ {M : ℕ} {c : NNReal} {μ : Measure ℝ} [hd_probability_space : IsProbabilityMeasure μ],
    ProbabilityTheory.HasSubgaussianMGF id c μ → ∀ w : Fin M,
    Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw μ M n
      {Ws | ¬ Programs.Stab.OpNormLe (fun i j => Programs.blk Ws w i j / Real.sqrt n) (8 * Real.sqrt c)})
      Filter.atTop (nhds 0))
""",
)

ENTRY_LAWS_STANDARDISED = Claim(
    name="entry_laws_standardised",
    used_by=("`setup_runtime.uniform_` for hidden matrices: its draw U(-√3 std, √3 std) at std 1 is a standardised "
             "sub-Gaussian law, so the theorems apply to it; vector-like parameters, which `uniform_` also draws, are "
             "not covered; not cited by `init_law.stated`"),
    statement=("(1) The uniform law on [-√3, √3] and the Rademacher law (±1, probability 1/2) are standardised "
               "(mean 0, variance 1) and sub-Gaussian; so is the standard Gaussian truncated to [-a, a] and divided "
               "by its standard deviation, for every a > 0. (2) In general, a probability law supported on a "
               "bounded interval with mean 0 divided by √(E x²) is sub-Gaussian, and standardised when E x² > 0. "
               "The uniform law at std s is the √3-uniform law scaled by s; scaling by a constant preserves both "
               "properties but is not stated here."),
    terms=(),
    lean_identity="""
(Programs.Univ.Std (Programs.Univ.uniformLaw (Real.sqrt 3)) ∧ Programs.Univ.SubG (Programs.Univ.uniformLaw (Real.sqrt 3))) ∧
  (Programs.Univ.Std Programs.Univ.rademacher ∧ Programs.Univ.SubG Programs.Univ.rademacher) ∧
  (∀ {a : ℝ} (hd_truncation_level : 0 < a),
    Programs.Univ.Std (Programs.Univ.truncGauss a) ∧ Programs.Univ.SubG (Programs.Univ.truncGauss a)) ∧
  (∀ {μ : Measure ℝ} [hd_probability_space : IsProbabilityMeasure μ] {a b : ℝ},
    (∀ᵐ x ∂μ, x ∈ Set.Icc a b) → ∫ x, x ∂μ = 0 →
    (0 < ∫ x, x ^ 2 ∂μ → Programs.Univ.Std (μ.map (· / Real.sqrt (∫ x, x ^ 2 ∂μ)))) ∧
      Programs.Univ.SubG (μ.map (· / Real.sqrt (∫ x, x ^ 2 ∂μ))))
""",
)

NETSOR_TANH_UNIFORM = Claim(
    name="netsor_tanh_uniform",
    used_by=("non-vacuity of the universality theorems at `InitLaw.UNIFORM`: a concrete program with transposes and "
             "a nonzero limit"),
    statement=("The tanh program (`Programs.Univ.tanhNl`: φ_0 = 1, φ_k = tanh(g^(k-1)); any matrix and transpose "
               "pattern, any σ) on matrices with i.i.d. uniform entries on [-√3, √3] (`Programs.Univ.uniformLaw`, "
               "variance 1): (1) every degree-p pseudo-Lipschitz test function has the Gaussian limit "
               "(`netsor_general_master_univ_subg` instantiated); (2) the same for i.i.d. Rademacher entries (±1); (3) "
               "under the uniform law the first G-var is non-degenerate, (1/n) Σ_i (g⁰_i)² → σ_0² in probability, "
               "which is ≠ 0 for σ_0 ≠ 0, so the limit is not the trivial one. A nonzero limit with two matrices is "
               "`netsor_tanh_two_matrix_witness`."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
    Limits.PseudoLipschitz ψ L p →
      Programs.Univ.MasterConcl (Programs.Univ.iidLaw (Programs.Univ.uniformLaw (Real.sqrt 3)) M) mat tr σ
        Programs.Univ.tanhNl K ψ) ∧
  (∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ),
    Limits.PseudoLipschitz ψ L p →
      Programs.Univ.MasterConcl (Programs.Univ.iidLaw Programs.Univ.rademacher M) mat tr σ Programs.Univ.tanhNl K ψ) ∧
  (∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw (Programs.Univ.uniformLaw (Real.sqrt 3)) M n
      {Ws | ε ≤ |(∑ i, Programs.gvarsT mat tr σ Programs.Univ.tanhNl n 1 Ws i 0 ^ 2) / n - σ 0 ^ 2|})
      Filter.atTop (nhds 0))
""",
)

NETSOR_TANH_TWO_MATRIX_WITNESS = Claim(
    name="netsor_tanh_two_matrix_witness",
    used_by=("non-vacuity of `netsor_tanh_uniform` at a limit that depends on the nonlinearity: a program whose "
             "second G-var has a nonzero, non-trivial limit"),
    statement=("The two-instruction tanh program on two DISTINCT matrices (`Programs.Univ.twoMat`: instruction 0 uses "
               "W_0, instruction 1 uses W_1; no transposes; `Programs.Univ.tanhNl`: φ_0 = 1, φ_1 = tanh(g⁰); any σ): "
               "(1) the Gaussian limit of g¹ (`zG` at `thetaStarG`, K = 2) has E (Z¹)² = σ_1² E tanh(σ_0 ξ)², "
               "ξ ~ N(0, 1) (a computation of the limit row map, `limStage` at K = 2, no estimate); (2) that value "
               "is > 0 whenever σ_0 σ_1 ≠ 0; (3) under i.i.d. uniform entries on [-√3, √3] ms(g¹) = (1/n) Σ_i (g¹_i)² "
               "converges in probability to it. One program and one test function (u₁²): non-vacuity, not a "
               "classification."),
    terms=(),
    lean_identity="""
∀ σ : ℕ → ℝ,
  (∫ ξ, Programs.zG Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.tanhNl 2
      (Programs.thetaStarG Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.tanhNl 2 2) ξ 1 ^ 2
        ∂(Programs.stdPi 2)
    = σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂(ProbabilityTheory.gaussianReal 0 1)) ∧
  (σ 0 ≠ 0 → σ 1 ≠ 0 → 0 < σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂(ProbabilityTheory.gaussianReal 0 1)) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw (Programs.Univ.uniformLaw (Real.sqrt 3)) 2 n
      {Ws | ε ≤ |(∑ i, Programs.gvarsT Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.tanhNl n 2 Ws i 1 ^ 2) / n
        - σ 1 ^ 2 * ∫ x, Real.tanh (σ 0 * x) ^ 2 ∂(ProbabilityTheory.gaussianReal 0 1)|})
      Filter.atTop (nhds 0))
""",
)

NETSOR_RELU_TWO_MATRIX_WITNESS = Claim(
    name="netsor_relu_two_matrix_witness",
    used_by=("non-vacuity of `netsor_general_master_univ_lip`, `netsor_layered_univ` and `netsor_layered_haar`, whose "
             "nonlinearities include relu (not PolySmooth): a relu program with a nonzero limit"),
    statement=("The two-instruction relu program on two distinct matrices (`Programs.Univ.twoMat`, no transposes; "
               "`Programs.Univ.reluNl`: φ_0 = 1, φ_1 = max(g⁰, 0); any σ): (1) the Gaussian limit of g¹ has "
               "E (Z¹)² = σ_1² σ_0² / 2 (E relu(ξ)² = 1/2 by the symmetry of N(0, 1)); (2) it is > 0 whenever "
               "σ_0 σ_1 ≠ 0; (3) under i.i.d. uniform entries on [-√3, √3], ms(g¹) converges in probability to it, "
               "both as an instance of the Lipschitz theorem (`netsor_general_master_univ_lip`, `Programs.gvarsT` "
               "with tr ≡ false) and of the layered theorem (`netsor_layered_univ`, `Programs.gvarsR`: the program is "
               "layered); (4) under independent Haar-orthogonal matrices (`Programs.Univ.Haar.haarMats 2 n`, entries "
               "√n O) ms(g¹) converges in probability to the same value, an instance of `netsor_layered_haar`. One "
               "program and one test function (u₁², degree 1)."),
    terms=(),
    lean_identity="""
∀ σ : ℕ → ℝ,
  (∫ ξ, Programs.zG Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.reluNl 2
      (Programs.thetaStarG Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.reluNl 2 2) ξ 1 ^ 2
        ∂(Programs.stdPi 2)
    = σ 1 ^ 2 * σ 0 ^ 2 / 2) ∧
  (σ 0 ≠ 0 → σ 1 ≠ 0 → 0 < σ 1 ^ 2 * σ 0 ^ 2 / 2) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw (Programs.Univ.uniformLaw (Real.sqrt 3)) 2 n
      {Ws | ε ≤ |(∑ i, Programs.gvarsT Programs.Univ.twoMat (fun _ => false) σ Programs.Univ.reluNl n 2 Ws i 1 ^ 2) / n
        - σ 1 ^ 2 * σ 0 ^ 2 / 2|}) Filter.atTop (nhds 0)) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n : ℕ => Programs.Univ.iidLaw (Programs.Univ.uniformLaw (Real.sqrt 3)) 2 n
      {Ws | ε ≤ |(∑ i, Programs.gvarsR Programs.Univ.twoMat σ Programs.Univ.reluNl n 2 Ws i 1 ^ 2) / n
        - σ 1 ^ 2 * σ 0 ^ 2 / 2|}) Filter.atTop (nhds 0)) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n : ℕ => Programs.Univ.Haar.haarMats 2 n
      {Ws | ε ≤ |(∑ i, Programs.gvarsR Programs.Univ.twoMat σ Programs.Univ.reluNl n 2 Ws i 1 ^ 2) / n
        - σ 1 ^ 2 * σ 0 ^ 2 / 2|}) Filter.atTop (nhds 0))
""",
)

_ZERO_LIMIT = ("At t = 0 the limit is 0 (v is independent and mean zero; not part of this identity); a nonzero "
               "limit after training (t ≥ 1) is not proved here.")

_THETA = ("(Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) "
          "(Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T) "
          "(Programs.GenX.outIdx T t))")

NETSOR_MLP_T_STEPS_EXECUTED_UNIV = Claim(
    name="netsor_mlp_t_steps_executed_univ",
    used_by=("the program form behind `netsor_mlp_t_steps_network_law_univ`, which `init_law.stated` cites"),
    statement=("The executed network of `netsor_mlp_t_steps_executed_free` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n, "
               "T μP SGD steps on x0 = (1, 0), `Programs.GenX.tState`) when the matrices in a set S (indices of "
               "the program's matrices, `Programs.Univ.mixLaw`) are i.i.d. μ and the others Gaussian. "
               "Hypotheses: μ standardised and sub-Gaussian; act, act', ℓ' Lipschitz, act' bounded; act and act' "
               "PolySmooth as functions of one variable (tanh in Lean; GELU, SiLU on paper only; NOT relu). Then for "
               "every t ≤ T the executed output after t steps converges in probability to the SAME limit moment as "
               "under the Gaussian init (`netsor_mlp_t_steps_executed_free`). The blocks in S are i.i.d. μ; U and v "
               "read from blocks outside S are exactly Gaussian (the embedding and readout columns, vector-like, as "
               "in the program). S may also contain those blocks: U and v are then normalised μ-row sums, a "
               "stronger but different statement. " + _ZERO_LIMIT),
    terms=(),
    lean_identity="""
∀ {act dact dl : ℝ → ℝ} {B : ℝ} {μ : Measure ℝ} {η : ℝ} {T : ℕ}, Programs.Univ.Std μ → Programs.Univ.SubG μ →
  Programs.GenX.Lip act → Programs.GenX.Lip dact → (∀ x, |dact x| ≤ B) → Programs.GenX.Lip dl →
  Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => act (u 0)) →
  Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => dact (u 0)) →
  ∀ (S : Finset (Fin (Programs.GenX.tK T + 1))) {t : ℕ} (hd_step_index : t ≤ T),
    ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Programs.Univ.mixLaw μ S n {Ws | ε ≤ |Programs.GenX.netOut act
        (Programs.GenX.tState act dact dl η T Ws t).2.1 (Programs.GenX.tState act dact dl η T Ws t).1
        (Programs.GenX.tState act dact dl η T Ws t).2.2 ![1, 0]
      - ∫ ξ, Programs.GenX.tPsi act dact dl η T (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg """ + _THETA + """ 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.outIdx T t) """ + _THETA + """ ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}) Filter.atTop (nhds 0)
""",
)

_VECTOR_LIKE = ("The vector-like parameters U (embedding) and v (readout), whose fans do not grow, keep the Gaussian "
                "law N(0, 1): their entry law changes the limit (Golikov-Yang Principle 2), so the theorem says "
                "nothing when they are drawn from another law.")


def _network_limit(loss_args: str, act: str, dact: str, loss: str) -> str:
    """The executed-output event of `netsor_mlp_t_steps_executed_free` under `Programs.GenX.netLawMu μ 2 n`."""
    theta = (f"(Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) "
             f"(Programs.GenX.tPhi {loss_args}) (Programs.GenX.tPsi {loss_args}) (Programs.GenX.tK T) "
             f"(Programs.GenX.outIdx T t))")
    run = f"(Programs.GenX.sgdRun {act} {dact} {loss} η θ t)"
    return f"""Filter.Tendsto (fun n => Programs.GenX.netLawMu μ 2 n {{θ | ε ≤ |Programs.GenX.netOut {act}
        {run}.2.1 {run}.1 {run}.2.2 ![1, 0]
      - ∫ ξ, Programs.GenX.tPsi {loss_args} (Programs.GenX.outIdx T t)
          (fun c : Fin (Programs.GenX.outIdx T t) => Programs.GenX.pg {theta} 4 c c)
          (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
            (Programs.GenX.tPhi {loss_args}) (Programs.GenX.outIdx T t) {theta} ξ)
        ∂(Programs.stdPi (Programs.GenX.outIdx T t))|}}) Filter.atTop (nhds 0)"""


_TANH = "Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η T"

NETSOR_MLP_T_STEPS_NETWORK_LAW_UNIV = Claim(
    name="netsor_mlp_t_steps_network_law_univ",
    used_by=("`init_law.stated` for `InitLaw.UNIFORM`: the user's two-layer network (hidden matrix W i.i.d. μ, "
             "other parameters Gaussian) trained by T muP SGD steps, in the network's own parameter law"),
    statement=("The network law `netsor_mlp_t_steps_network_law` with the hidden matrix W (n x n) i.i.d. μ "
               "(`Programs.GenX.netLawMu μ 2 n`: U n x 2 and v i.i.d. N(0, 1), W independent), μ standardised and "
               "sub-Gaussian. Hypotheses: act and act' PolySmooth as functions of one variable (tanh in Lean; GELU, "
               "SiLU on paper only; NOT relu), act, act', ℓ' Lipschitz, act' bounded. Then for every t ≤ T the executed output after t "
               "SGD steps converges in probability to the Gaussian init's limit "
               "(`netsor_mlp_t_steps_executed_univ` transported to the network law). " + _ZERO_LIMIT + " " + _VECTOR_LIKE +
               " Proof: with the program's other blocks Gaussian, the read-off network has law netLawMu "
               "(split off the hidden block)."),
    terms=(),
    lean_identity="""
∀ (μ : Measure ℝ), Programs.Univ.Std μ → Programs.Univ.SubG μ → ∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => act (u 0)) →
  Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => dact (u 0)) →
  Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) →
  ∀ t (hd_step_index : t ≤ T), ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    """ + _network_limit("act dact dl η T", "act", "dact", "dl") + "\n",
)

NETSOR_MLP_TANH_LOGISTIC_UNIV = Claim(
    name="netsor_mlp_tanh_logistic_univ",
    used_by=("the hypotheses of `netsor_mlp_t_steps_network_law_univ` are satisfiable at `InitLaw.UNIFORM` (the limit is "
             "not shown nonzero): tanh with the logistic loss, the uniform law family (not PyTorch's Linear default, "
             "whose variance is 1/(3 fan_in))"),
    statement=("(1) tanh and 1 - tanh² are PolySmooth. (2) The uniform law on [-√3, √3] is standardised and "
               "sub-Gaussian. (3) For tanh with the logistic loss (`Programs.GenX.dlogistic`) every hypothesis of "
               "`netsor_mlp_t_steps_network_law_univ` holds, so for every standardised sub-Gaussian μ (in particular "
               "the uniform law), every η, T and t ≤ T the executed network's output converges in probability "
               "to the Gaussian init's limit. " + _ZERO_LIMIT + " " + _VECTOR_LIKE),
    terms=(),
    lean_identity="""
(Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => Real.tanh (u 0)) ∧
    Programs.Univ.PolySmooth (fun u : Fin 1 → ℝ => 1 - Real.tanh (u 0) ^ 2)) ∧
  (Programs.Univ.Std (Programs.Univ.uniformLaw (Real.sqrt 3)) ∧ Programs.Univ.SubG (Programs.Univ.uniformLaw (Real.sqrt 3))) ∧
  ∀ μ : Measure ℝ, Programs.Univ.Std μ → Programs.Univ.SubG μ → ∀ (η : ℝ) (T t : ℕ) (hd_step_index : t ≤ T),
    ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    """ + _network_limit(_TANH, "Real.tanh", "(fun y => 1 - Real.tanh y ^ 2)", "Programs.GenX.dlogistic") + "\n",
)

CLAIMS: tuple[Claim, ...] = (
    NETSOR_GENERAL_MASTER_UNIV, NETSOR_GENERAL_MASTER_UNIV_SUBG, MASTER_UNIV_MIX, NETSOR_GENERAL_MASTER_UNIV_LIP,
    NETSOR_LAYERED_UNIV, NETSOR_LAYERED_HAAR, HAAR_ORTHOGONAL_INIT, HAAR_TRANSPOSED_WITNESS,
    OPERATOR_NORM_SUBGAUSSIAN, ENTRY_LAWS_STANDARDISED, NETSOR_TANH_UNIFORM, NETSOR_TANH_TWO_MATRIX_WITNESS,
    NETSOR_RELU_TWO_MATRIX_WITNESS, NETSOR_MLP_T_STEPS_EXECUTED_UNIV,
    NETSOR_MLP_T_STEPS_NETWORK_LAW_UNIV, NETSOR_MLP_TANH_LOGISTIC_UNIV)

__all__ = claim_exports(globals())
