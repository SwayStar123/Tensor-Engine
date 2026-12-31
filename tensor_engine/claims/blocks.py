"""The master theorem with dimension classes and fixed-size coordinate blocks (rectangular weights, MLP expansion
ratios, per-head blocks, GQA groups, MoE experts).

Lean: statements generated into `formal/TensorEngine/Generated/Blocks.lean`; proofs in
`formal/TensorEngine/Proofs/Blocks.lean` (lemmas under `formal/TensorEngine/Proofs/Blocks/`, namespace
`TensorEngine.Blocks`); the objects the statements are about (the block program, its embedding into the square
NETSOR⊤+ program of `Programs.GenX`, the limit objects) in `Proofs/Blocks/Defs.lean`, `Embed.lean`, `Block.lean`.

These claims validate reading the hidden vectors of an init-time forward / backward pass (and, with moments,
training steps) of networks with RECTANGULAR weights and per-block nonlinearities as Θ(1) per coordinate with a
deterministic limit, and the Ż term of a transposed use with its ratio-correct coefficient. No rule computes from
them and they have no exponent reading; the engine's rules that read the same quantities (`linear_init_forward`,
`transpose_reuse_action`, the TP calculator's `GaussianMatrix(rho)`) are cross-checked in
tests/test_claims_blocks.py.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Blocks"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.Distributions.Gaussian.Multivariate",
                                 "TensorEngine.Proofs.Blocks.GqaG",
                                 "TensorEngine.Proofs.Blocks.MoeShared", "TensorEngine.Proofs.Blocks.MoeTrainGrad",
                                 "TensorEngine.Proofs.Blocks.MqaG", "TensorEngine.Proofs.Blocks.RandOut",
                                 "TensorEngine.Proofs.Blocks.RandStream",
                                 "TensorEngine.Proofs.Blocks.RectZdot.ClassRay",
                                 "TensorEngine.Proofs.Blocks.RectZdot.OppPair", "TensorEngine.Proofs.Blocks.RectZdot.WitnessT",
                                 "TensorEngine.Proofs.Blocks.TrainAllExec", "TensorEngine.Proofs.Blocks.TrainGrad",
                                 "TensorEngine.Proofs.Blocks.TrainWit2")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

_SETTING = (
    "Block program (`Blocks.Spec D`, executed by `Blocks.bvars`): width m (the growing parameter) and a fixed "
    "block size per vector. A vector with block size d has m d coordinates, stored as a block array (block j, "
    "channel a < d: coordinate a + d j of the flat vector; channels beyond d are padded with 0 up to the global "
    "bound D). Matrix w is a DENSE (m dO w) x (m dI w) matrix with iid N(0, 1) entries (`Blocks.denseLaw`, one "
    "iid family over all entries of all matrices), executed as `Ops.linear (1/√(m dI w))` on the flattened input "
    "or, for a transposed use, `Ops.linearT (1/√(m dI w))` (the fused fan-in factor of the matrix is used in both "
    "orientations, so Wᵀ y has Θ(1) coordinates when y has: its variance carries the ratio dO/dI). Instruction k "
    "applies matrix `mat k` (forward or transposed) to the input σ_k Φ_k(moments; blocks of the earlier vectors) "
    "(a nonlinearity acts per BLOCK: it reads the d channels of every earlier vector at block j, so a per-head "
    "softmax over a fixed number of positions and fixed head_dim is one; coordinatewise nonlinearities are the "
    "channelwise special case); the moments m_b = (1/m) Σ_j Ψ_b(m_(<b); blocks of the first b vectors) average "
    "over the m blocks (NETSOR⊤+). Block size 1 everywhere is the square program of `Programs` "
    "(`netsor_general_master_theorem`, `netsor_moment_master_theorem`).")

_EMBED = (
    "Embedding (`Blocks.emb`): every block instruction k becomes D² square instructions (output channel a, input "
    "channel b), applying the m x m block of the matrix to the channel b of the input with σ' = σ_k/√(dI w) and "
    "the factor 1/√m of the square op (their product is the dense factor); vector t's channel a is the SUM of "
    "its embedded vectors (a, b), b < D (`Blocks.asmRow`); pairs outside the block sizes get the zero input and "
    "contribute 0 whatever their matrix. The block moments are the embedded moments at the stages k D².")

BLOCK_EMBEDDING_EXACT = Claim(
    name="block_embedding_exact",
    used_by=("the exact reduction behind every claim of this area: the dense rectangular executed network IS the "
             "assembled square NETSOR⊤+ program (a statement about the executed ops, every width, every weight "
             "value)"),
    statement=("Exact, every width m, every embedded weight family Ws (an iid-N(0,1)-family's realisation) and "
               "every number k of block instructions, no hypothesis on the nonlinearities. " + _SETTING + " "
               + _EMBED + " Then the assembled embedded program equals the dense executed block program run on the "
               "restricted weights (`Blocks.restrictW`: the dense entry (w, p, q) is the embedded entry of block "
               "(channels of p, q), at block positions (blocks of p, q)): `asmArr (emb Ws k) k = "
               "bvars (restrictW Ws) k`, as arrays over blocks j, vectors t < k and channels. Proof: induction on "
               "k; the embedded columns of block k read the earlier columns only through the assembled blocks "
               "and the embedded moments (`Blocks.momF_asm`: the embedded moment at stage t D² is the block "
               "moment t), and the sum over the input channels of the square block contractions is the dense "
               "contraction (`Blocks.contract_channels`: zero-padded channels outside the block sizes drop out, "
               "`Fin (m d) ≃ Fin m × Fin d`)."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) (m : ℕ) (Ws : Programs.Idx S.Mp m → ℝ) (k : ℕ),
  Blocks.asmArr (Blocks.emb S m Ws k) k = Blocks.bvars S m (Blocks.restrictW S Ws) k
""",
)

BLOCK_RESAMPLE_LAW = Claim(
    name="block_resample_law",
    used_by=("validation (tests/test_claims_blocks.py): the exact finite-width structure of block programs (the "
             "resampling law of the master theorem for rectangular weights and per-block nonlinearities); part (I) "
             "of `block_master_theorem`"),
    statement=("Exact resampling for block programs at EVERY width m (no limit, no nondegeneracy, no regularity "
               "beyond measurability of the block nonlinearities `Blocks.BlockMeas`). " + _SETTING + " " + _EMBED
               + " Then the joint law of the executed block arrays (all m blocks of the first K vectors) equals the "
               "law of the assembled resampled embedded program: `asmArr (GenX.resGen … E) K` for an m x (K D²) "
               "array E of iid N(0, 1) entries, where `GenX.resGen` is the exact resampling of the square NETSOR⊤+ "
               "program (`netsor_general_resample_law` for an abstract measurable input map: within the "
               "instructions of each embedded block matrix the Gram-Schmidt coefficients of the inputs, the "
               "transposed uses revealing the finite-n Ż term). The Gram matrices are those of the per-block-pair "
               "inputs, so the Ż coefficients carry σ' = σ/√dI per pair and a SUM over the dO (resp. dI) channel "
               "pairs: the ratio dO/dI of the dimension classes (`block_zdot_ratio`). Proof: the dense weights are "
               "the restriction of the embedded iid family along an injective index map (`Blocks.restrictW_law`, a "
               "marginal of a product measure), the executed program is a measurable function of the dense "
               "weights (`Blocks.measurable_bvars`), and `block_embedding_exact`."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), ∀ (hr_measurable : Blocks.BlockMeas S), ∀ m K : ℕ,
  (Blocks.denseLaw S m).map (fun Wd => Blocks.bvars S m Wd K)
    = (Limits.weightLaw m (K * (D * D))).map (fun E =>
        Blocks.asmArr (Programs.GenX.resGen (Blocks.eMat S) (Blocks.eTr S)
          (Programs.GenX.xM (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S)) (K * (D * D)) E) K)
""",
)

BLOCK_MASTER_THEOREM = Claim(
    name="block_master_theorem",
    used_by=("validation (tests/test_claims_blocks.py): the Tensor Programs master theorem with transposes (NETSOR⊤+) "
             "for networks with rectangular weights, MLP expansion ratios and per-block (per-head) nonlinearities, "
             "behind reading every hidden vector of a transformer-shaped init-time or training-step program as "
             "Θ(1) per coordinate with a deterministic limit when head_dim and the expansion ratios are fixed and "
             "the number of blocks (heads) grows. Generalizes `netsor_moment_master_theorem` (block size 1: "
             "`block_square_case`)"),
    statement=("Master theorem for block programs (NETSOR⊤+ with dimension classes and fixed-size coordinate "
               "blocks), in probability. " + _SETTING + " " + _EMBED + " Hypotheses: the block nonlinearities Φ_k "
               "(each channel) and moment functions Ψ_k are jointly pseudo-Lipschitz in (moments, blocks) "
               "(`Blocks.BlockPL`; relu, tanh, gelu, silu, products, and a per-head softmax attention output over a "
               "fixed number of positions qualify; a division by a moment does not); the embedded program is rank "
               "stable at K D² (`GenX.RankStableG`, vacuous when no zero limit pivot occurs, implied when the inputs "
               "do not read the moments, `block_master_free`); a test function f of the K block rows that is "
               "pseudo-Lipschitz as a function of its K D channels (`Blocks.blockFlat`). Then for every ε > 0: "
               "P(|(1/m) Σ_j f(block j of the first K vectors) − E f(Z)| ≥ ε) → 0 as m → ∞, where E f(Z) = "
               "`Blocks.blockLimit`: Z is the limit row map of the embedded program (`GenX.zG` at the limit "
               "parameters `GenX.thetaStarG`, ξ ~ N(0, I_(K D²))) with the channels assembled by summing the "
               "embedded vectors (a, b), b < D. Z is a block of d jointly distributed channels per vector; it is "
               "in general not jointly Gaussian (a nonzero Ż coefficient alone does not make it non-Gaussian). Block test functions couple the channels "
               "and the vectors of one block position j only (a test function of two different block positions "
               "is not covered). The limit is the same object as the square theorem's for the embedded program, "
               "so the Z-dot / Stein form (`netsor_moment_zdot_stein`, `netsor_yang_zdot`) applies to it verbatim "
               "(`block_zdot_ratio`). Proof: `block_embedding_exact` and the marginal law of the dense weights "
               "reduce the event to the embedded program's, which `netsor_moment_master_theorem` controls (the "
               "block nonlinearities are the embedded ones composed with coordinate-sum maps, Lipschitz with "
               "constant D: `Blocks.jointPL_eφ`, `Blocks.pl_test`). Gaussian weights; no rate."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ),
  Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) →
  ∀ (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw S m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars S m Wd K j)) / m - Blocks.blockLimit S K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_MOMENTS = Claim(
    name="block_moments",
    used_by=("the moments of `block_master_theorem` (output, loss derivative and update inner products of a "
             "training step of a block program): their limits"),
    statement=("Under the hypotheses of `block_master_theorem` (rank stability at the horizon K D²), every block "
               "moment m_b = (1/m) Σ_j Ψ_b(m_(<b); block j of the first b vectors), b ≤ K, converges in "
               "probability to the limit moment `Blocks.blockMomLimit` (the embedded program's limit moment at "
               "stage b D²: a Gaussian expectation at the earlier limit moments). The block moments are the "
               "embedded moments at the stages b D² (`Blocks.momF_asm`)."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ),
  Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) →
  ∀ {b : ℕ}, ∀ (hd_moment_index : b ≤ K), ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw S m
        {Wd | ε ≤ |Blocks.bmom S m (Blocks.bvars S m Wd K) b - Blocks.blockMomLimit S K b|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_MASTER_FREE = Claim(
    name="block_master_free",
    used_by=("`block_master_theorem` with NO nondegeneracy or rank hypothesis for the programs whose inputs do not "
             "read moments: forward and backward passes at init of a transformer-shaped network (any number of "
             "uses of each matrix, forward and transposed, in any order)"),
    statement=("General NETSOR⊤ for block programs: if the block nonlinearities do not read the moments "
               "(`Blocks.BlockMomentFree`; the moments may still be computed) the conclusion of "
               "`block_master_theorem` holds with no further hypothesis than `Blocks.BlockPL`: degenerate programs "
               "(repeated inputs, zero inputs, x and −x, linear nonlinearities, per-block inputs that coincide) are "
               "included, the embedded program being rank stable (`netsor_rank_stability`: a zero limit pivot "
               "forces an exact linear relation between the inputs at every width)."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → Blocks.BlockMomentFree S → ∀ (K : ℕ)
  (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw S m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars S m Wd K j)) / m - Blocks.blockLimit S K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_SQUARE_CASE = Claim(
    name="block_square_case",
    used_by=("consistency: the square theorems (`netsor_general_resample_law`, `netsor_moment_master_theorem`; area "
             "Programs) are the block theorems at block size 1, so nothing of the square development is lost"),
    statement=("The square NETSOR⊤+ program `(mat, tr, σ, φ, ψ)` (n x n matrices, scalar nonlinearities) is the block "
               "program of block size 1 (`Blocks.squareSpec`: D = 1, dO = dI = 1, Φ_k(m; u) = φ_k(m; u_(·,0))). "
               "(1) The embedded program of the square spec IS the original program: the same matrices, "
               "orientations, scales σ_k (σ' = σ/√1), input nonlinearities and moments (`Blocks.square_eMat` … "
               "`Blocks.square_eψ`; equalities of the data, so the limit objects `zG`, `thetaStarG`, the Ż "
               "coefficients and `netsor_yang_zdot` for it are the square ones, verbatim). (2) The conclusion of the "
               "square master theorem `netsor_moment_master_theorem` at every horizon K (`Blocks.SqMaster`: for "
               "every pseudo-Lipschitz test function F of the K G-vars, the empirical average of F over the n "
               "coordinates converges in probability to E F(Z), Z = `GenX.zG K θ* ξ`) follows from "
               "`block_master_theorem` applied to the square spec (`Blocks.square_master`: the test function and "
               "the rank hypothesis are transported along the reshape of the horizon K · (1 · 1) = K). (3) The "
               "exact resampling law of the square program at every width n and horizon k "
               "(`netsor_general_resample_law` for the abstract input map `xM`) follows from "
               "`block_resample_law` (`Blocks.square_resample_law`: the embedded array is the reshape of the block "
               "array). Hypotheses: φ, ψ jointly pseudo-Lipschitz (jointly measurable in (3))."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  (Blocks.eMat (Blocks.squareSpec mat tr σ φ ψ) = mat ∧ Blocks.eTr (Blocks.squareSpec mat tr σ φ ψ) = tr ∧
    Blocks.eσ (Blocks.squareSpec mat tr σ φ ψ) = σ ∧ Blocks.eφ (Blocks.squareSpec mat tr σ φ ψ) = φ ∧
    Blocks.eψ (Blocks.squareSpec mat tr σ φ ψ) = ψ) ∧
  (Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ K : ℕ, Programs.GenX.RankStableG mat tr σ φ ψ K →
    Blocks.SqMaster mat tr σ φ ψ K) ∧
  (∀ (hr_measurable : Blocks.JointMeas φ), ∀ (hr_measurable : Blocks.JointMeas ψ), ∀ n k : ℕ,
    (Programs.matsLaw M n).map (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n k)
      = (Limits.weightLaw n k).map (Programs.GenX.resGen mat tr (Programs.GenX.xM σ φ ψ) k))
""",
)

BLOCK_ZDOT_RATIO = Claim(
    name="block_zdot_ratio",
    used_by=("validation (tests/test_claims_blocks.py): the Ż coefficient of a transposed use of a RECTANGULAR matrix "
             "carries the ratio n_out / n_in; the TP calculator's `GaussianMatrix(rho)` (variance and Ż coefficient "
             "of Wᵀ y scale with rho = n_out / n_in) and `transpose_reuse_action` (exact m²/p) are the same ratio"),
    statement=("Witness on a growing ray with ratio d ≠ 1 (d = 4: an MLP with expansion 4), for every d ≥ 1. One "
               "dense matrix U with d m rows and m columns (block sizes dO = d, dI = 1; `Blocks.expSpec`) is used "
               "FORWARD on the constant input 1 (the hidden layer g1 = `Ops.linear (1/√m) U 1`, d m coordinates, "
               "iid N(0, 1) exactly) and then TRANSPOSED on its own output (g2 = `Ops.linearT (1/√m) U g1`, m "
               "coordinates: the gradient of ½‖g1‖² at the input; a FwdThenBwd program in which the transposed use "
               "reuses the forward matrix, so its Ż term is the whole effect). (1) The hypotheses of "
               "`block_master_free` hold (`Blocks.BlockPL`, moment-free; the nonlinearities are the constant "
               "1 and a coordinate projection). (2) EXACT adjoint identity at every width m > 0 and every weight "
               "value: (1/m) Σ_j g2_j = d · ms(g1) (⟨Uᵀ g1, 1⟩ = ⟨g1, U 1⟩ and g1 = U 1/√m, so the ratio d = "
               "n_out / n_in is the coefficient). (3) E (ms(g1) − 1)² = 2/(d m) exactly (`Limits.layer_concentration`, "
               "rectangular), hence (1/m) Σ_j g2_j → d in probability, by Chebyshev, with probability bound "
               "2d/(ε² m) (nontrivial from m ≈ 2d/ε²: not an astronomical width). (4) The block master theorem's "
               "limit of the test function 'coordinate of g2' is therefore exactly d (limits in probability are "
               "unique, `Programs.CvP.unique`): `blockLimit (expSpec d) 2 expTest = d`, while the "
               "gradient-independence prediction (a fresh matrix for the transposed use) is 0. For d = 1 this is the "
               "square value (Programs `gia_fails_example`: b* = σ); the Ż coefficient of a rectangular matrix "
               "scales with n_out / n_in. Nondegenerate: nonzero limit, d ≠ 1 allowed, rate explicit."),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hr_block_width : 0 < d),
  Blocks.BlockPL (Blocks.expSpec d hr_block_width) ∧ Blocks.BlockMomentFree (Blocks.expSpec d hr_block_width) ∧
  (∀ (m : ℕ), ∀ (hr_at_least_one_term : 0 < m), ∀ Wd : Blocks.DIdx (Blocks.expSpec d hr_block_width) m → ℝ,
    (∑ j, Blocks.expTest d hr_block_width (Blocks.bvars (Blocks.expSpec d hr_block_width) m Wd 2 j)) / m
      = (d : ℝ) * Ops.meanSquare (m * d) (Blocks.expG1 d m hr_block_width Wd)) ∧
  (∀ (m : ℕ), ∀ (hr_at_least_one_term : 0 < m),
    ∫ Wd, (Ops.meanSquare (m * d) (Blocks.expG1 d m hr_block_width Wd) - 1) ^ 2 ∂(Blocks.denseLaw (Blocks.expSpec d hr_block_width) m)
      = 2 / ((m : ℝ) * d)) ∧
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.expSpec d hr_block_width) m
      {Wd | ε ≤ |(∑ j, Blocks.expTest d hr_block_width (Blocks.bvars (Blocks.expSpec d hr_block_width) m Wd 2 j)) / m - d|})
    Filter.atTop (nhds 0)) ∧
  Blocks.blockLimit (Blocks.expSpec d hr_block_width) 2 (Blocks.expTest d hr_block_width) = d
""",
)

BLOCK_ATTENTION_HEADS = Claim(
    name="block_attention_heads",
    used_by=("validation (tests/test_claims_blocks.py): the init-time forward pass of multi-head (g = 1) and "
             "grouped-query (g > 1, a FIXED group size) causal attention with head_dim FIXED and H = m heads → ∞, "
             "the regime of real transformers; compare the head_dim = n, H fixed regime of `heads_limit`"),
    statement=("Multi-head causal attention at init with fixed head_dim dh and m heads (m g query heads with m key / "
               "value heads for grouped-query attention, group size g fixed), S positions, as a block program "
               "(`Blocks.headsSpec`; one block = one head, resp. one group of g query heads and their shared "
               "key / value head). Model width n = m g dh. Instructions: S position embeddings (iid N(0, 1) stream "
               "vectors, one dense matrix each on the constant 1), the query projection W_Q (n x n), the key and "
               "value projections W_K, W_V (dense, RECTANGULAR for g > 1: n/g x n, one key / value head per group), "
               "each reused at the S positions, and the output projection W_O (n x n) applied to the concatenation "
               "of the heads' outputs; every head computes its scores with `Ops.contract` (fixed scale τ), "
               "`Ops.causalSoftmax` over its S positions and `Ops.attendMap` of its values (`Blocks.headOut`), per "
               "block, so the softmax never sees the other heads. (1) `Blocks.BlockPL` holds: the per-head output "
               "is pseudo-Lipschitz in the block coordinates (the softmax is 2-Lipschitz in the scores, the scores "
               "are bilinear, the values enter linearly: `Blocks.plx_headOut`); the program does not read moments "
               "(`Blocks.BlockMomentFree`). (2) Hence, by `block_master_free`, for every K and every test function "
               "f of the K block rows that is pseudo-Lipschitz in its K D channels, the average of f over the m "
               "head blocks converges in probability to `Blocks.blockLimit`, a deterministic limit, with NO "
               "nondegeneracy or rank hypothesis. Per-head scores are Θ(1) random Gaussian-bilinear quantities in "
               "this limit (a fixed number dh of terms), not concentrated at 0 (shown for the deterministic-input "
               "program of `block_attention_witness`, where the limit of E (w - 1/2)^2 is positive; not "
               "separately computed for this program): the attention weights of a head at init are not uniform "
               "(contrast `attention_limit`, head_dim = n, scale 1/n). Covered: init "
               "forward pass (and any program with transposed uses whose block nonlinearities are "
               "pseudo-Lipschitz: `block_master_free`). NOT covered: multi-query attention / a number of key-value "
               "heads that does not grow with H (its keys and values are fixed-dimensional random vectors: the "
               "master theorem's limit is deterministic, theirs is random), SGD steps through the softmax "
               "attention (the trained limit `heads_t_steps_limit` is for head_dim = n, H fixed)."),
    terms=(),
    lean_identity="""
∀ (S g dh : ℕ) (τ : ℝ) (hr_at_least_one_term : 0 < S) (hr_group_count : 0 < g) (hr_block_width : 0 < dh),
  Blocks.BlockPL (Blocks.headsSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) ∧ Blocks.BlockMomentFree (Blocks.headsSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) ∧
  ∀ (K : ℕ) (f : (Fin K → Fin (g * dh) → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.headsSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars (Blocks.headsSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) m Wd K j)) / m
                    - Blocks.blockLimit (Blocks.headsSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_MOE_EXPERTS = Claim(
    name="block_moe_experts",
    used_by=("validation (tests/test_claims_blocks.py): an expert layer whose number of experts m grows at fixed "
             "expert size (per-expert blocks, smooth gates), the MoE instance of the block master theorem"),
    statement=("Mixture-of-experts layer with m experts as a block program (`Blocks.moeSpec`; one block = one "
               "expert). Model width m ds, expert hidden size df per expert (total hidden m df: the rectangular "
               "expansion ratio df / ds), a scalar router logit per expert, the token's stream vector x (iid N(0, 1)), "
               "dense matrices: router (m x m ds), up (m df x m ds), down (m ds x m df). Instruction 3 reads the "
               "gated expert hidden ĥ_e = gate(r_e) act(u_e), a nonlinearity on the block e of the router and "
               "hidden vectors; the down matrix then sums over ALL experts (a dense matrix: the sum over experts "
               "is the contraction). Hypotheses: act and gate Lipschitz (e.g. tanh / gelu / silu and a sigmoid "
               "gate; the product gate · act is pseudo-Lipschitz). Then `Blocks.BlockPL` and the moment-free "
               "conclusion of `block_master_free` hold. NOT covered: top-k routing (the selected set depends on a "
               "global order statistic of the m router logits, not on one block and not on finitely many "
               "averages; a fixed-threshold gate 1[r_e > t] is a per-block function but discontinuous, covered "
               "only by the piecewise master theorem of the NonSmooth area) and softmax-normalised gates (a "
               "division by an average of the router logits' exponentials: not pseudo-Lipschitz in the moment). Top-k "
               "over a FIXED number N of experts per block is covered by `block_moe_topk`; a nondegenerate "
               "witness for this layer is `block_moe_expert_witness`."),
    terms=(),
    lean_identity="""
∀ (ds df : ℕ) (act gate : ℝ → ℝ) (hr_input_width : 0 < ds) (hr_block_width : 0 < df) (Ca Cg : ℝ), 0 ≤ Ca → 0 ≤ Cg →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) → (∀ x y, |gate x - gate y| ≤ Cg * |x - y|) →
  Blocks.BlockPL (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) ∧
  Blocks.BlockMomentFree (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) ∧
  ∀ (K : ℕ) (f : (Fin K → Fin (max ds df) → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m Wd K j)) / m
                    - Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_ATTENTION_WITNESS = Claim(
    name="block_attention_witness",
    used_by=("validation (tests/test_claims_blocks.py): the per-head attention limit at fixed head dimension is "
             "nondegenerate, so the per-head block theorem is not vacuous"),
    statement=("Nondegeneracy witness for per-head attention at FIXED head dimension dh >= 2 (`Blocks.attnWit`: "
               "m heads, two positions, deterministic orthogonal inputs of norm sqrt(dh), dense Q, K, V matrices "
               "with iid N(0, 1) entries). The six vectors (Q_0, Q_1, K_0, K_1, V_0, V_1) of head j are then exactly "
               "iid N(0, I_dh) across heads at every width m, and the test statistic is the head average of "
               "(w - 1/2)^2, where w is the executed second-position softmax weight "
               "`Ops.causalSoftmax (Ops.contract tau q k)` of that head. The master theorem's limit "
               "(`Blocks.blockLimit`) equals the Gaussian expectation over ONE head, which is strictly positive for "
               "every logit scale tau != 0: the head weights do not concentrate at the uniform value 1/2 as the "
               "number of heads grows. The averaged statistic converges in probability to this positive constant. "
               "Scope: the two-position forward statistic at initialisation with fixed orthogonal inputs; it "
               "witnesses that the fixed-head-dimension limit is a genuine non-trivial Gaussian expectation, not a "
               "trained or backward-pass limit; the nonzero limit says the head weights at init are not uniform in this "
               "regime (contrast `attention_limit` / `heads_init_uniform`, head_dim = n, where they are); the "
               "engine's attention constants (`constants.attend_moments`) "
               "model the scores as iid Gaussian, right at a fixed head_dim up to a relative O(1/head_dim) in "
               "E sum_k p_k^2."),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 2 ≤ dh) (τ : ℝ), τ ≠ 0 →
  Blocks.BlockPL (Blocks.attnWit dh hdh) ∧ Blocks.BlockMomentFree (Blocks.attnWit dh hdh) ∧
  0 < Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.attnTest dh τ) ∧
  ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.attnWit dh hdh) m
        {Wd | ε ≤ |(∑ j, Blocks.attnTest dh τ (Blocks.bvars (Blocks.attnWit dh hdh) m Wd 6 j)) / m
                    - Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.attnTest dh τ)|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_MQA = Claim(
    name="block_mqa_conditional_limit",
    used_by=("validation (tests/test_claims_blocks.py): multi-query attention (ONE key / value head shared by all "
             "m query heads: a FIXED number of key-value heads while the query heads grow) has a RANDOM limit, "
             "conditional on the shared keys, so the deterministic limit of the growing-groups regime "
             "(`block_attention_heads`) does not carry over"),
    statement=("Multi-query attention at initialisation with fixed head dimension dh >= 2 and m query heads "
               "(`Blocks.mqaLaw`: weights of the dense block program of the heads, `Blocks.attnWit` (two positions, "
               "deterministic orthogonal inputs), and of ONE shared key readout W_K, a dh x (m dh) iid N(0, 1) matrix "
               "applied by `Ops.linear (1/√(m dh))` to the same inputs: `Blocks.mqaK`, a fixed-size 2 x dh key array, "
               "exactly iid N(0, 1) at every m: `Blocks.mqaKrows_law`). (1) For EVERY bounded measurable statistic S "
               "of (the shared key array, one head's executed block rows) the head average "
               "(1/m) Σ_j S(K, rows of head j) (`Blocks.mqaAvgG`) minus the conditional limit `Blocks.mqaLimG` "
               "= E_ξ S(K, row ξ) (a Gaussian expectation over ONE head's row, evaluated at the EXECUTED keys K) "
               "tends to 0 in probability (`Blocks.mqa_cvp_bounded`, from the conditional LLN `Blocks.cond_lln`: the rows "
               "of the query matrix are iid and independent of the keys; the proof gives Chebyshev's rate "
               "B² / (m ε²), uniform in everything, but the stated conclusion is the limit). (2) The limit is genuinely random: for the executed "
               "head-weight statistic S = (w − 1/2)², w the softmax weight of key 0 at position 1 "
               "(`Ops.contract τ`, `Ops.causalSoftmax`), and every logit scale τ ≠ 0, the conditional limit "
               "`Blocks.condMean (Blocks.mqaF dh τ)` of the key array is continuous, vanishes at K = 0 (uniform "
               "attention) and is positive at K_0 = e_0, K_1 = 0; hence it is NOT a.e. constant under the "
               "Gaussian key law (`Blocks.condMean_not_ae_const`), and the head average converges in probability "
               "to NO constant (`Blocks.mqa_no_deterministic_limit`). Contrast: with the key-value heads growing "
               "with the query heads (`block_attention_heads`, group size g fixed) the limit is deterministic. "
               "Scope: bounded statistics (the attention weights themselves; an unbounded statistic such as the "
               "head output needs a truncation argument, not done); two positions with deterministic orthogonal "
               "inputs, a single key-value head (a fixed number G > 1 of key-value heads, each shared by m/G "
               "query heads, is the same argument per group and is not stated); forward pass at initialisation "
               "only."),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 2 ≤ dh),
  (∀ (S : Blocks.MqaStat dh), ∀ (hr_measurable : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => S x.1 x.2)),
    ∀ (B : ℝ), (∀ K r, |S K r| ≤ B) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun m => Blocks.mqaLaw dh hdh m
          {w | ε ≤ |Blocks.mqaAvgG dh hdh S m w - Blocks.mqaLimG dh S m w.1|}) Filter.atTop (nhds 0)) ∧
  (∀ (τ : ℝ), τ ≠ 0 →
    (¬ ∃ c : ℝ, ∀ᵐ κ ∂(Programs.stdG (Fin 2 × Fin dh)), Blocks.condMean (Blocks.mqaF dh τ) κ = c) ∧
    ¬ ∃ c : ℝ, ∀ ε > 0, Filter.Tendsto (fun m => Blocks.mqaLaw dh hdh m
          {w | ε ≤ |Blocks.mqaAvgG dh hdh (Blocks.mqaStat dh τ) m w - c|}) Filter.atTop (nhds 0))
""",
)

BLOCK_ATTENTION_BACKWARD = Claim(
    name="block_attention_backward",
    used_by=("validation (tests/test_claims_blocks.py): the BACKWARD pass of multi-head / grouped-query attention at "
             "fixed head_dim (every transposed use of a projection matrix is a Ż term), with a deterministic limit "
             "as the number of heads grows; the backward counterpart of `block_attention_heads`"),
    statement=("Forward and backward pass of multi-head (g = 1) / grouped-query (g > 1, fixed group size) causal "
               "attention at init as ONE block program with transposed matrix uses (`Blocks.backSpec`), loss "
               "L = ½ Σ_p ‖y_p‖² (the gradient at the layer output y_p = W_O o_p is y_p). Instructions: the forward "
               "ones of `block_attention_heads` (y_p = vector 4S + p); W_Oᵀ y_p (the gradient at the head outputs: "
               "the forward matrix W_O used transposed on its own output, the Ż situation, with the rectangular "
               "key / value matrices for g > 1 below); then W_Qᵀ, W_Kᵀ, W_Vᵀ applied to the per-head gradients at the "
               "queries, keys and values, computed per block with the executed backward ops of the head "
               "(`Ops.attendBackP`, `Ops.causalSoftmaxBack`, `Ops.contractBackA`, `Ops.contractBackB`, "
               "`Ops.attendBackV`: `Blocks.headDQ`, `headDK`, `headDV`; for GQA the key / value gradients sum over "
               "the g query heads of the group). The three vectors 6S + p, 7S + p, 8S + p are the contributions "
               "to the gradient at the stream x_p. (1) `Blocks.BlockPL`: the per-head backward is pseudo-Lipschitz "
               "in the block coordinates of (queries, keys, values, incoming gradient): products and sums of "
               "bounded 2-Lipschitz softmax weights, bilinear scores and coordinates (`Blocks.plx_headDS`, "
               "`plx_headDQ`, `plx_headDK`, `plx_headDV`); the program reads no moments (`BlockMomentFree`). "
               "(2) Hence, by `block_master_free`, for every K and every pseudo-Lipschitz test function of the "
               "K block rows (every forward and backward vector of a head: gradients at q, k, v, the stream), "
               "the head average converges in probability to the master theorem's deterministic limit "
               "`Blocks.blockLimit`, with NO nondegeneracy or rank hypothesis. Not shown here: that the Ż "
               "contribution of THIS program is nonzero (the ratio witness `block_zdot_ratio` is the transposed "
               "reuse of one rectangular matrix; no separate computation of this program's limit), "
               "multi-query attention (`block_mqa_conditional_limit`: random limit), SGD steps through the "
               "softmax (training limit not redone at fixed head_dim)."),
    terms=(),
    lean_identity="""
∀ (S g dh : ℕ) (τ : ℝ) (hr_at_least_one_term : 0 < S) (hr_group_count : 0 < g) (hr_block_width : 0 < dh),
  Blocks.BlockPL (Blocks.backSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) ∧ Blocks.BlockMomentFree (Blocks.backSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) ∧
  ∀ (K : ℕ) (f : (Fin K → Fin (g * dh) → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.backSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars (Blocks.backSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) m Wd K j)) / m
                    - Blocks.blockLimit (Blocks.backSpec S g dh τ hr_at_least_one_term hr_group_count hr_block_width) K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_ZDOT_STEIN = Claim(
    name="block_zdot_stein",
    used_by=("validation (tests/test_claims_blocks.py): the Ż coefficients of a block program with rectangular matrices "
             "and per-block nonlinearities in Yang's / Stein's form, with the dimension ratio entering through the "
             "channel sums of the embedding (`block_zdot_ratio` is the explicit instance)"),
    statement=("Stein form of the Ż coefficients for ANY block program (any dimension classes, any number of forward and "
               "transposed uses): the limit Ż coefficient of the embedded square program (`Blocks.emb`, the object "
               "`block_master_theorem` converges to) between an embedded instruction k and an earlier use t of the "
               "opposite orientation of the same embedded matrix block is (1) c*_tk = E[ξ_t res_k(ξ)], res_k the "
               "limit Gram-Schmidt residual of the (embedded) input of k, ξ ~ N(0, I_k); and (2), when every embedded "
               "nonlinearity is differentiable in the row, c*_tk = E[∂res_k/∂ξ_t] (multivariate Stein). This is "
               "`netsor_moment_zdot_stein` instantiated at the embedded data (`Blocks.eMat`, `eTr`, `eσ`, `eφ`, "
               "`eψ`), whose joint pseudo-Lipschitz hypotheses are `Blocks.jointPL_eφ`, `jointPL_eψ` from "
               "`Blocks.BlockPL`; so the block theorem has the same Ż / Stein strength as the square one. The "
               "dimension ratio is NOT a separate coefficient in this statement: it enters through the embedding (the "
               "assembled vector is a sum over the dI input channels of the embedded blocks and the Gram "
               "matrices are those of the per-channel-pair inputs), and the explicit value n_out / n_in is "
               "computed only for the witness `block_zdot_ratio` (adjoint identity), not as a closed form for a "
               "general block program. Excludes non-differentiable nonlinearities in (2). The derivative is total in "
               "ξ_t (as in the square statement)."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ {K k t : ℕ} (hd_instruction_index : t < k),
  ∀ (hd_opposite_use : Programs.cls (Blocks.eMat S) (Blocks.eTr S) t = Programs.oppClass (Blocks.eMat S) (Blocks.eTr S) k),
  Programs.GenX.pg (Programs.GenX.thetaStarG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) K (k + 1)) 2 k t
      = ∫ ξ, ξ ⟨t, hd_instruction_index⟩ * Programs.GenX.resStar (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) K k ξ
          ∂(Programs.stdPi k) ∧
  ((∀ a (v : Fin a → ℝ), Differentiable ℝ (Blocks.eφ S a v)) →
    Programs.GenX.pg (Programs.GenX.thetaStarG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) K (k + 1)) 2 k t
      = ∫ ξ, fderiv ℝ (Programs.GenX.resStar (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) K k) ξ
          (Pi.single ⟨t, hd_instruction_index⟩ 1) ∂(Programs.stdPi k))
""",
)

_TRAIN_NET = (
    "The executed network (`Blocks.eRun`, `Proofs/Blocks/TrainExec.lean`): width n = m dh, H = m heads of FIXED head_dim "
    "dh, S positions; the frozen stream x_p = E_p 1/√m (`Blocks.exX`: the embedding matrices of `Blocks.trainSpec`, "
    "(m dh) x m, iid N(0, 1), on the constant input), dense n x n iid N(0, 1) matrices W_Q, W_K, W_V, W_O (`Blocks.exW0`: "
    "the dense weights of `trainSpec`); q_p = `Ops.linear` (1/√n) W_Q x_p (likewise k_p, v_p), per head j (channels "
    "j dh .. j dh + dh − 1) the executed causal softmax attention of the scores τ q·k (`Blocks.headOut`: `Ops.contract τ`, "
    "`Ops.causalSoftmax`, `Ops.attendMap`), y_p = `Ops.linear` (1/√n) W_O o_p, f_p = `Ops.linear` (1/n) [r] y_p with the "
    "frozen readout r = (1, …, 1), loss Σ_p (f_p − y*_p)²/2; backward with the executed maps (∂L/∂y_p = (f_p − y*_p) r/n, "
    "∂L/∂o_p = `Ops.linearT` (1/√n) W_O ∂L/∂y_p, per head `Blocks.headDQ`, `headDK`, `headDV` = `Ops.contractBackA/B`, "
    "`Ops.causalSoftmaxBack`, `Ops.attendBackP/V`), weight gradients Σ_p (∂L/∂z_p) x_pᵀ/√n and Σ_p (∂L/∂y_p) o_pᵀ/√n, "
    "SGD with learning rate η n on W_Q, W_K, W_V, W_O (`Blocks.eStep`). ")

BLOCK_TRAIN_EXEC = Claim(
    name="block_train_exec",
    used_by=("the reduction behind `block_train_limit`: the block program (`Blocks.trainSpec`, `Blocks.stateAt`, "
             "`Blocks.momSeq`) IS the executed dense SGD run, so the limit theorem is a statement about the executed "
             "network (validation: tests/test_claims_blocks.py::test_training_program_is_executed_sgd checks the same "
             "identity against torch autograd)"),
    statement=(_TRAIN_NET +
               "EXACT identity at every width m > 0, every weight value and every step t ≤ T + 1 (`Blocks.train_exec`): "
               "the block program's moments `Blocks.tsMom t` (= `momSeq` of `trainSpec` with the statistics `trPsi`) are "
               "the executed stream Gram <x_p, x_p'>_n (`Blocks.eGram`) and the executed outputs f_s,p of the steps s < t, "
               "and `Blocks.stateAt` at head j (the block rows of head j and those moments) is the executed per-head state "
               "`Blocks.exState t j`: queries, keys, values at the stream after t steps and W_O,tᵀ r/√n, restricted to head "
               "j. Proof: the adjoint identity f_p = <W_Oᵀ r/√n, o_p>_n (`Blocks.eF_eq`), linearity of the head backward in "
               "its incoming gradient (`Blocks.headDQ_smul`, ...), the outer-product update Z' x_p' = Z x_p' − "
               "η Σ_p (n ∂L/∂z_p) G_pp' (`Blocks.lin_step`), u' = u − η Σ_p (f_p − y*_p) o_p (`Blocks.eU_step`), and the rows of "
               "`trainSpec` are the executed initial projections (`Blocks.ts_row_x`, `ts_row_proj`, `ts_row_u`), by "
               "induction on t (`Blocks.exec_state`, `Blocks.exec_moments`). The SGD update is defined with the executed "
               "backward ops, and they ARE the gradient of the loss (`block_train_grad`)."),
    terms=(),
    lean_identity="""
∀ (S dh T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (hr_block_width : 0 < dh) (m : ℕ) (Wd : Blocks.DIdx (Blocks.trainSpec S dh hr_block_width) m → ℝ),
  ∀ (hr_at_least_one_term : 0 < m), ∀ t : ℕ, ∀ (hd_step_index : t ≤ T + 1),
    (∀ p p', Blocks.tsMom hr_block_width T τ η ys Wd t (Blocks.idxG p p') = Blocks.eGram (Blocks.exX hr_block_width Wd) p p') ∧
    (∀ (s : Fin (T + 1)) (p : Fin S), ∀ (hd_step_index : (s : ℕ) < t),
      Blocks.tsMom hr_block_width T τ η ys Wd t (Blocks.idxF s p) = Blocks.eF S dh m τ (Blocks.exX hr_block_width Wd) (Blocks.exRun hr_block_width τ η ys Wd s) p) ∧
    ∀ j : Fin m, Blocks.stateAt S dh T τ η ys (Blocks.joint (Blocks.tsMom hr_block_width T τ η ys Wd t)
        (Blocks.bvars (Blocks.trainSpec S dh hr_block_width) m Wd (4 * S + 1) j)) t = Blocks.exState hr_block_width τ η ys Wd t j
""",
)

BLOCK_TRAIN_LIMIT = Claim(
    name="block_train_limit",
    used_by=("validation (tests/test_claims_blocks.py::test_training_program_is_executed_sgd, "
             "test_training_limit_numeric_and_nondegenerate): the T-step SGD training of multi-head attention at FIXED "
             "head_dim with H = m heads, the fixed-head_dim counterpart of `heads_t_steps_limit` (head_dim = n)"),
    statement=(_TRAIN_NET +
               "Training of the EXECUTED network for T steps (W_Q, W_K, W_V, W_O trained; stream and readout frozen). "
               "Two exact facts reduce the dynamics to a moment-free base program: (a) the adjoint "
               "identity f_p = <u, o_p>_n with u = W_O^T r/√n (so W_O is used ONCE, transposed on the constant readout, "
               "and W_O's update acts on u through o: u ← u − η Σ_p ℓ_p o_p), (b) every update of Q, K, V is an "
               "outer product of the executed per-head backward vectors with the stream, so Q_t x_p = Q_(t−1) x_p − "
               "η Σ_p' gq_p' G_p'p with the stream Gram moment G_pp' = <x_p, x_p'>_n. The base program (`Blocks.trainSpec`: "
               "x_p, q_p = Q x_p, k_p = K x_p, v_p = V x_p, u = W_O^T r) has NO moment in any matrix input, so "
               "`block_master_stat` applies with no rank, pivot or nondegeneracy hypothesis; the state recursion "
               "`Blocks.stateAt` and the moment statistics `Blocks.trPsi` (the outputs f_t = <u_t, o_t,p>_n) are "
               "pseudo-Lipschitz (`Blocks.plx_state`, `plx_trPsi`), which gives the program-level limit `Blocks.train_limit` "
               "(moments `momSeq` → `momLim`, statistics of the joint vector). `block_train_exec` identifies the program "
               "with the executed run, so (`Blocks.train_exec_limit`): (1) the executed stream Gram converges to its limit "
               "`Blocks.tsGs`, (2) every executed output f_t,p (t ≤ T) converges in probability to the limit recursion "
               "`Blocks.tsLim (t + 1)` (= `momLim` started at the limit stream Gram), (3) for every pseudo-Lipschitz g of the "
               "flattened per-head state (`Blocks.tsVec`: queries, keys, values at the stream, W_O,tᵀ r/√n) the head average "
               "of g at the executed state after t ≤ T + 1 steps converges to the master theorem's expectation of g at "
               "`stateAt` of the limit moments: scores, attention weights, outputs, backward vectors after any number of "
               "steps. Convergence in probability, Gaussian init, no rate. NOT covered here: a trained stream / embedding or "
               "readout for T ≥ 2 steps (the one-step case with every parameter trained is `block_train_all_one`; for T ≥ 2 "
               "the gradient W_Qᵀ δq_t with δq_t a nonlinear function of the loss-derivative moments must be reused by W_Q, "
               "a matrix applied to a moment-dependent vector), several layers, Adam, GQA / MQA training, S → ∞."),
    terms=(),
    lean_identity="""
∀ (S dh T : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (hr_block_width : 0 < dh),
  (∀ p p', Programs.CvP (Blocks.denseLaw (Blocks.trainSpec S dh hr_block_width)) (fun m W => Blocks.eGram (Blocks.exX hr_block_width W) p p') (Blocks.tsGs hr_block_width p p')) ∧
  (∀ (t : ℕ) (hd_step_index : t < T + 1) (p : Fin S), Programs.CvP (Blocks.denseLaw (Blocks.trainSpec S dh hr_block_width))
    (fun m W => Blocks.eF S dh m τ (Blocks.exX hr_block_width W) (Blocks.exRun hr_block_width τ η ys W t) p)
    (Blocks.tsLim hr_block_width T τ η ys (t + 1) (Blocks.idxF ⟨t, hd_step_index⟩ p))) ∧
  ∀ (g : (Fin (S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), Blocks.PLx g → ∀ t, ∀ (hd_step_index : t ≤ T + 1),
    Programs.CvP (Blocks.denseLaw (Blocks.trainSpec S dh hr_block_width)) (fun m W => (∑ j, g (Blocks.tsVec (Blocks.exState hr_block_width τ η ys W t j))) / m)
      (Blocks.blockLimit (Blocks.trainSpec S dh hr_block_width) (4 * S + 1)
        (fun r => g (Blocks.tsVec (Blocks.stateAt S dh T τ η ys (Blocks.joint (Blocks.tsLim hr_block_width T τ η ys t) r) t))))
""",
)

BLOCK_TRAIN_ALL_ONE = Claim(
    name="block_train_all_one",
    used_by=("validation (tests/test_claims_blocks.py::test_train_all_one_program_is_executed_step): one SGD step of "
             "an attention layer at fixed head_dim with EVERY parameter trained (stream / embedding, readout, W_Q, W_K, "
             "W_V, W_O), the Ż terms of the trained stream included; complements `block_train_limit` (T steps, stream and "
             "readout frozen)"),
    statement=("The executed network (`Blocks.aStep`, `Proofs/Blocks/TrainAllExec.lean`): width n = m dh, H = m heads of "
               "FIXED head_dim dh, S positions with distinct tokens; stream x_p = `Ops.linear` (1/√n) E_p b and readout "
               "r = `Ops.linear` (1/√n) R b (E_p, R dense n x n iid N(0, 1), b the basis input √dh e_0 per block, so x_p, r "
               "are iid N(0, 1) vectors), W_Q, W_K, W_V, W_O dense n x n, per-head causal softmax attention (`headOut`), "
               "y_p = W_O o_p/√n, f_p = <r, y_p>_n, loss Σ_p (f_p − y*_p)²/2, the executed backward maps (∂L/∂x_p = Σ_Z "
               "`Ops.linearT` Z ∂L/∂z_p/√n, ∂L/∂r = Σ_p λ_p y_p/n, ...) and SGD with learning rate η n on EVERY parameter "
               "(the embeddings and the readout included). The reuse of a matrix on a moment-dependent vector (W_Q applied "
               "to the trained stream x¹_p, W_Oᵀ to the trained readout r¹) is removed by EXACT linearity: the head backward "
               "is linear in its incoming gradient and the query gradient at p reads only position p's incoming gradient "
               "(`Blocks.headDQ_unit`, `headDK_decomp`, `headDV_decomp`), so n ∂L/∂x_p = λ_p A_p + Σ_p'' λ_p'' (B^(p'')_p + "
               "C^(p'')_p) with A_p = W_Qᵀ hq_p/√n, B = W_Kᵀ hk/√n, C = W_Vᵀ hv/√n of MOMENT-FREE per-head vectors "
               "(`Blocks.aBX_eq`), and W_Q x¹_p = W_Q x_p − η (the same combination of W_Q A_p, W_Q B, W_Q C), "
               "u¹ = W_O,1ᵀ r¹/√n = u − η Σ_p λ_p W_Oᵀ y_p/√n − η <r, r¹>_n Σ_p λ_p o_p (`Blocks.aQ_step`, `aU_step`): the "
               "Ż terms W_Q W_Qᵀ hq_p/n, W_Oᵀ W_O o_p/n are instructions of a moment-free block program (`Blocks.allSpec`, "
               "10 S + 2 + 8 S² instructions), and the moment coefficients (λ_p = f⁰_p − y*_p, the stream Gram, <r, r>_n, the "
               "cross Gram G⁰¹_p'p = <x_p', x¹_p>_n) are a two-level moment recursion (`Blocks.aPsi`). EXACT identity "
               "(every width m > 0, every weight value): the program's moments are the executed ones "
               "(`Blocks.all_exec_moments`) and `Blocks.aSt1` at head j's block rows is the executed per-head state after "
               "the step (`Blocks.all_exec_state`: stream, queries, keys, values at the stream, W_O,1ᵀ r¹/√n). LIMIT "
               "(`Blocks.train_all_exec_limit`): the head average of every pseudo-Lipschitz statistic of the executed "
               "per-head state after the step, the executed outputs f⁰_p before and f¹_p after the step converge in "
               "probability to the master theorem's limits; no rank, pivot or nondegeneracy hypothesis. NOT covered: T ≥ 2 "
               "steps with a trained stream (the backward of step 1 needs W_Qᵀ δq¹ with δq¹ a NONLINEAR function of the "
               "moments λ⁰ through the softmax, so the reuse can no longer be linearised; the available moment-reading "
               "master theorems need rank stability (`block_master_theorem`) or mean-square stability, which fails for the "
               "cubic head backward k·(u·v)·w); repeated tokens (x_p = x_p'); no Lean nondegeneracy witness for this "
               "program (the frozen-stream witness `block_train_witness` covers the Q, K, V, O part)."),
    terms=(),
    lean_identity="""
∀ (S dh : ℕ) (τ η : ℝ) (ys : Fin S → ℝ) (hr_block_width : 0 < dh),
  (∀ (m : ℕ) (Wd : Blocks.DIdx (Blocks.allSpec S dh τ hr_block_width) m → ℝ), ∀ (hr_at_least_one_term : 0 < m),
    Blocks.aMomSeq S dh τ η ys hr_block_width 2 m Wd = Blocks.aExMom S dh τ η ys hr_block_width Wd 2 ∧
    ∀ j : Fin m, Blocks.aSt1 S dh τ η ys (Blocks.joint (Blocks.aMomSeq S dh τ η ys hr_block_width 2 m Wd)
        (Blocks.bvars (Blocks.allSpec S dh τ hr_block_width) m Wd (Blocks.aK S) j))
      = Blocks.aState S dh m (Blocks.aW1 S dh τ η ys hr_block_width Wd) j) ∧
  (∀ (g : (Fin (S * dh + S * dh + S * dh + S * dh + dh) → ℝ) → ℝ), Blocks.PLx g →
    Programs.CvP (Blocks.denseLaw (Blocks.allSpec S dh τ hr_block_width))
      (fun m W => (∑ j, g (Blocks.aVec S dh (Blocks.aState S dh m (Blocks.aW1 S dh τ η ys hr_block_width W) j))) / m)
      (Blocks.blockLimit (Blocks.allSpec S dh τ hr_block_width) (Blocks.aK S)
        (fun r => g (Blocks.aVec S dh (Blocks.aSt1 S dh τ η ys (Blocks.joint (Blocks.aMomLim S dh τ η ys hr_block_width 2) r)))))) ∧
  (∀ p : Fin S, Programs.CvP (Blocks.denseLaw (Blocks.allSpec S dh τ hr_block_width)) (fun m W => Blocks.aF S dh m τ (Blocks.aW0 S dh τ hr_block_width W) p)
    (Blocks.aMomLim S dh τ η ys hr_block_width 2 ⟨p, by simp only [Blocks.aN]; omega⟩)) ∧
  (∀ p : Fin S, Programs.CvP (Blocks.denseLaw (Blocks.allSpec S dh τ hr_block_width))
    (fun m W => Blocks.aF S dh m τ (Blocks.aW1 S dh τ η ys hr_block_width W) p)
    (Blocks.blockLimit (Blocks.allSpec S dh τ hr_block_width) (Blocks.aK S)
      (fun r => Blocks.aOutStat S dh τ p (Blocks.aSt1 S dh τ η ys (Blocks.joint (Blocks.aMomLim S dh τ η ys hr_block_width 2) r)))))
""",
)

BLOCK_TRAIN_GRAD = Claim(
    name="block_train_grad",
    used_by=("the reduction behind `block_train_exec` and `block_train_all_one`: the executed SGD updates are gradient "
             "descent on the loss, not merely updates built from the executed backward ops"),
    statement=("For the executed networks of `block_train_exec` (`Blocks.eStep`: W_Q, W_K, W_V, W_O trained, stream x and "
               "readout r = 1 frozen) and `block_train_all_one` (`Blocks.aStep`: every parameter trained), every width, "
               "every weight value W and every direction D: d/dt Σ_p (f_p(W + t D) − y*_p)²/2 at t = 0 equals the inner "
               "product of the gradient used by the SGD step with D (`Blocks.eStep_grad`, `Blocks.aStep_grad`: "
               "HasDerivAt along the line W + t D). Proof: forward-mode tangents through the executed ops "
               "(`Blocks.head_hasDerivAt`: the per-head output along curves of queries, keys and values, via the "
               "softmax derivative) and the adjoint identities (`Blocks.head_adj`: Σ go·(d headOut) = Σ headDQ·dq + "
               "headDK·dk + headDV·dv, from `AttnNet.back_symm`, `contract_adj`, `attend_adj`; `AttnNet.lin_adj`, "
               "`sum_outer` for the dense matrices, the embeddings and the readout)."),
    terms=(),
    lean_identity="""
(∀ (S dh m : ℕ) (τ : ℝ) (ys : Fin S → ℝ) (W D : Blocks.TWA S (m * dh)),
  HasDerivAt (fun t => Blocks.lossA τ ys (W.line D t)) (Blocks.gradDotA τ ys W D) 0) ∧
(∀ (S dh m : ℕ) (τ : ℝ) (ys : Fin S → ℝ) (x : Fin S → Fin (m * dh) → ℝ) (W D : Blocks.TW (m * dh)),
  HasDerivAt (fun t => Blocks.lossE τ ys x (W.line D t)) (Blocks.gradDotE τ ys x W D) 0)
""",
)

BLOCK_TRAIN_WITNESS = Claim(
    name="block_train_witness",
    used_by=("validation (tests/test_claims_blocks.py::test_training_limit_numeric_and_nondegenerate, "
             "test_training_witness_attention_moves): the trained limit of `block_train_limit` is nondegenerate at fixed "
             "head_dim: after ONE SGD step the value matrices AND the attention weights have moved by Theta(1) (contrast "
             "the head_dim = n regime, `heads_first_step_attention`: the scores are still 0 there)"),
    statement=("Nondegeneracy witness of the training dynamics (`Blocks.trainWit`, the layout of `trainSpec` with "
               "DETERMINISTIC orthogonal inputs x_p(c) = √dh [c = p] to Q, K, V, so the stream Gram is exactly the "
               "identity, and the constant readout r = 1 into W_O^T; S ≤ dh; the unused stream vectors are fed by dh x dh "
               "matrices on the basis input so every matrix has input block size dh). All 4 S + 1 block rows are EXACTLY "
               "iid N(0, 1) across the m heads and the coordinates at every width (`Blocks.twRows_law`), so the master "
               "theorem's limit is the Gaussian expectation over one head's row (`Blocks.twit_blockLimit`). "
               "(0) The limit output of the first forward pass is f*_p = 0 at every position (`Blocks.twMom1_f0`): it is the "
               "Gaussian integral of (1/dh) Σ_c u_c o_p,c, odd under u ↦ −u (the readout adjoint W_Oᵀ r is its own row), and "
               "negating a block of coordinates preserves the standard Gaussian (`Programs.integral_odd_zero`); so the limit "
               "loss gradient is −y*_p, computed, not assumed. (1) For (v¹_(S−1)(0) − v⁰_(S−1)(0))², the squared one-step "
               "change of the last position's value vector, the head average converges in probability to `Blocks.twLimit`, "
               "STRICTLY POSITIVE whenever η ≠ 0 and y*_(S−1) ≠ 0 (probe row u = e_0: (η y*/S)²). (2) Attention itself "
               "learns: for (w¹ − w⁰)², the squared one-step change of the attention weight of the last query on key 0 "
               "(`Blocks.twAttnStat`), the head average converges to `Blocks.twAttnLimit`, STRICTLY POSITIVE whenever "
               "η ≠ 0, τ ≠ 0, y*_(S−1) ≠ 0 and S ≥ 2: at the probe row (queries 0, k_0 = v_0 = u = e_0, `Blocks.twVA`) the keys "
               "do not move, the last query moves by η τ y* (S−1)/S² in channel 0, so the score of key 0 moves by "
               "δ = η τ² y* (S−1)/S² ≠ 0 and the weight e^δ/(e^δ + S − 1) ≠ 1/S (`Blocks.twAttnStat_at`); the statistic is "
               "continuous, integrable and nonnegative. Scope: one step on the deterministic-stream witness (the random "
               "stream of `trainSpec` has the same limit at init, `block_random_stream`, but the trained witness is stated "
               "for the deterministic stream)."),
    terms=(),
    lean_identity="""
∀ (S dh T : ℕ) (hr_block_width : 0 < dh) (hr_at_least_one_term : 0 < S) (hSd : S ≤ dh) (τ η : ℝ) (ys : Fin S → ℝ),
  (∀ p, Blocks.twMom1 S dh hr_block_width T τ η ys (Blocks.idxF (⟨0, Nat.succ_pos T⟩ : Fin (T + 1)) p) = 0) ∧
  (η ≠ 0 → ys ⟨S - 1, by omega⟩ ≠ 0 →
    0 < Blocks.twLimit S dh hr_block_width hr_at_least_one_term T τ η ys ∧
    Programs.CvP (Blocks.denseLaw (Blocks.trainWit S dh hr_block_width)) (fun m W => (∑ j, Blocks.twStat hr_block_width hr_at_least_one_term T τ η ys
        (Blocks.joint (Blocks.momSeq (Blocks.trainWit S dh hr_block_width) (4 * S + 1) (Blocks.momN S T) (Blocks.trPsi S dh T τ η ys)
          (fun m W => Blocks.trMom0 S T (Blocks.twGram S)) 1 m W)
          (Blocks.bvars (Blocks.trainWit S dh hr_block_width) m W (4 * S + 1) j))) / m)
      (Blocks.twLimit S dh hr_block_width hr_at_least_one_term T τ η ys)) ∧
  (2 ≤ S → η ≠ 0 → τ ≠ 0 → ys ⟨S - 1, by omega⟩ ≠ 0 →
    0 < Blocks.twAttnLimit hr_block_width hr_at_least_one_term T τ η ys ∧
    Programs.CvP (Blocks.denseLaw (Blocks.trainWit S dh hr_block_width)) (fun m W => (∑ j, Blocks.twAttnStat hr_at_least_one_term T τ η ys
        (Blocks.joint (Blocks.momSeq (Blocks.trainWit S dh hr_block_width) (4 * S + 1) (Blocks.momN S T) (Blocks.trPsi S dh T τ η ys)
          (fun m W => Blocks.trMom0 S T (Blocks.twGram S)) 1 m W)
          (Blocks.bvars (Blocks.trainWit S dh hr_block_width) m W (4 * S + 1) j))) / m)
      (Blocks.twAttnLimit hr_block_width hr_at_least_one_term T τ η ys))
""",
)

BLOCK_MOE_GROUP = Claim(
    name="block_moe_group_softmax",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_group_softmax_gate_average): mixture of experts whose gate is "
             "the SOFTMAX over a fixed number N of experts, a per-block (pseudo-Lipschitz) nonlinearity; complements "
             "`block_moe_experts` (gate a Lipschitz function of the expert's own logit)"),
    statement=("Mixture of experts with a softmax gate over a FIXED number N of experts per block (`Blocks.moeGroupSpec`; "
               "one block = one group of N experts with their own router: N router logits per block, router N x ds, up "
               "(N df) x ds, down ds x (N df) dense matrices, m groups, the token's stream vector iid N(0, 1)). The input "
               "of the dense down projection at block j, channel (e, c), is softmax_e(r_j) act(u_(e, c)): the softmax is "
               "over the block's N logits (`Ops.causalSoftmaxRow` of the last query: all keys visible), bounded and "
               "2-Lipschitz, a per-block pseudo-Lipschitz nonlinearity (`Blocks.plx_mgGate`). Hypothesis: act Lipschitz. "
               "Then BlockPL and the moment-free conclusion of `block_master_free` hold: every pseudo-Lipschitz per-group "
               "statistic converges. This is the regime of a number of EXPERTS PER GROUP held fixed while the number of "
               "groups (the width) grows. NOT covered: a single router over a fixed number N of experts shared by the "
               "whole layer, whose logits are a fixed-dimensional random vector (a random limit, as multi-query attention, "
               "`block_mqa_conditional_limit`; covered by `block_moe_shared_router`); top-k routing over the N "
               "logits (a "
               "discontinuous selection; covered by `block_moe_topk`, through the piecewise block master theorem "
               "`block_master_piecewise` with the no-tie hypothesis proved for the Gaussian limit logits)."),
    terms=(),
    lean_identity="""
∀ (ds df N : ℕ) (act : ℝ → ℝ) (hr_input_width : 0 < ds) (hr_block_width : 0 < df) (hr_at_least_one_term : 0 < N) (Ca : ℝ), 0 ≤ Ca →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) →
  Blocks.BlockPL (Blocks.moeGroupSpec ds df N act hr_input_width hr_block_width hr_at_least_one_term) ∧
  Blocks.BlockMomentFree (Blocks.moeGroupSpec ds df N act hr_input_width hr_block_width hr_at_least_one_term) ∧
  ∀ (K : ℕ) (f : (Fin K → Fin (ds + N * df + N) → ℝ) → ℝ),
    (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.moeGroupSpec ds df N act hr_input_width hr_block_width hr_at_least_one_term) m
        {Wd | ε ≤ |(∑ j, f (Blocks.bvars (Blocks.moeGroupSpec ds df N act hr_input_width hr_block_width hr_at_least_one_term) m Wd K j)) / m
                    - Blocks.blockLimit (Blocks.moeGroupSpec ds df N act hr_input_width hr_block_width hr_at_least_one_term) K f|})
      Filter.atTop (nhds 0)
""",
)

BLOCK_MOE_NORM = Claim(
    name="block_moe_normalised_gate",
    conditional_on=("M* != 0",),
    used_by=("validation (tests/test_claims_blocks.py::test_moe_normalised_gate_energy): mixture of experts whose gates are "
             "normalised by a MOMENT (a growing number of experts: gate_e / sum_e' gate_e', e.g. sigmoid gates normalised by "
             "their sum, as DeepSeek-V3), covered by the moment-carrying statistics theorem"),
    statement=("Mixture of experts with m experts (`Blocks.moeSpec`, gate a Lipschitz function of the expert's logit, act "
               "Lipschitz) whose gates are normalised by their mean M = (1/m) sum_e gate(r_e), a block moment: the "
               "normalised output is y / M. The matrix inputs of `moeSpec` do not read M (the normalisation acts outside the "
               "matrix uses), so the program is moment free and needs no rank or pivot hypothesis. If the limit mean gate "
               "M* = `blockLimit` (gate(r)) is nonzero, the head average of the normalised output energy (y_c / M)² "
               "converges in probability to A* / M*², A* the limit energy `blockLimit` (y_c²) (continuous mapping of the two "
               "block averages, `Programs.CvP.div`; more general statistics of y / M need the locally pseudo-Lipschitz "
               "statistics theorem `Blocks.block_master_stat_loc`, whose slab hypothesis is the user's to check). NOT "
               "covered: the SOFTMAX normaliser exp(r_e) / sum exp(r_e'): exp is not polynomially bounded, so the "
               "unnormalised input exp(r) act(u) is not pseudo-Lipschitz and the master theorem's hypothesis fails; the "
               "hypothesis M* ≠ 0 is stated, not derived (it holds for strictly positive gates)."),
    terms=(),
    lean_identity="""
∀ (ds df : ℕ) (act gate : ℝ → ℝ) (hr_input_width : 0 < ds) (hr_block_width : 0 < df) (Ca Cg : ℝ), 0 ≤ Ca → 0 ≤ Cg →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) → (∀ x y, |gate x - gate y| ≤ Cg * |x - y|) → ∀ (c : ℕ),
  ∀ (hp_m_0 : Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) 4 (fun r => gate (Blocks.rdc r 1 0)) ≠ 0),
  Programs.CvP (Blocks.denseLaw (Blocks.moeSpec ds df act gate hr_input_width hr_block_width))
    (fun m W => ((∑ j, (Blocks.rdc (Blocks.bvars (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m W 4 j) 3 c) ^ 2) / m)
      / ((∑ j, gate (Blocks.rdc (Blocks.bvars (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m W 4 j) 1 0)) / m) ^ 2)
    (Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) 4 (fun r => (Blocks.rdc r 3 c) ^ 2)
      / (Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) 4 (fun r => gate (Blocks.rdc r 1 0))) ^ 2)
""",
)

BLOCK_GQA_WITNESS = Claim(
    name="block_gqa_witness",
    used_by=("validation (tests/test_claims_blocks.py::test_gqa_shared_keys, group sizes 2 and 3): grouped-query attention at "
             "fixed head_dim with H = m groups: a nondegenerate Lean witness that the heads of a group are NOT independent in "
             "the limit"),
    statement=("Grouped-query attention with a fixed group size g = 2 and m groups (H = m), fixed head_dim dh >= 2, two "
               "positions, the witness `Blocks.attnWit`: every block has six iid N(0, 1) rows (exactly: normalised sums of "
               "disjoint sets of m iid weights, `Blocks.attnRows_law`), read as the position-0 and position-1 queries of "
               "head 1 (rows 0, 1), the SHARED keys (rows 2, 3) and the queries of head 2 (rows 4, 5): `Blocks.gqaStat` is "
               "the squared distance of the executed softmax weight of position 1 on key 0 from 1/2 (`Blocks.gqaW`). The "
               "head-pair statistic (w_1 - 1/2)^2 (w_2 - 1/2)^2 has a DETERMINISTIC limit (`block_master_free`: the head "
               "average converges in probability to `blockLimit`), and for every logit scale tau != 0 this limit is STRICTLY "
               "larger than the product of the two single-head limits: by independence of the two heads' queries and the "
               "keys under the product Gaussian (`Blocks.int_pair`: the pair expectation is the key average of the SQUARE of "
               "the conditional mean h(K) of one head's statistic given the keys, the product of the single-head limits is "
               "the SQUARE of the key average of h) and h is a nonconstant continuous function of the keys (zero at K = 0, "
               "positive at K_0 = e_0, K_1 = 0: `Blocks.hq_not_ae_const`), so E h(K)^2 > (E h(K))^2 (`Blocks.hq_sq_gt`). "
               "So the independent-heads prediction (separate keys for every head, as for multi-head attention) is wrong "
               "for grouped heads, by a Theta(1) amount. Group size 2; any group size g is `block_gqa_groups`."),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 2 ≤ dh) (τ : ℝ), τ ≠ 0 →
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.attnWit dh hdh) m
      {Wd | ε ≤ |(∑ j, (Blocks.gqaStat τ 0 1 (Blocks.bvars (Blocks.attnWit dh hdh) m Wd 6 j)
            * Blocks.gqaStat τ 4 5 (Blocks.bvars (Blocks.attnWit dh hdh) m Wd 6 j))) / m
          - Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (fun r => Blocks.gqaStat τ 0 1 r * Blocks.gqaStat τ 4 5 r)|})
      Filter.atTop (nhds 0)) ∧
  Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.gqaStat τ 0 1)
      * Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.gqaStat τ 4 5)
    < Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (fun r => Blocks.gqaStat τ 0 1 r * Blocks.gqaStat τ 4 5 r)
""",
)

BLOCK_GQA_GROUPS = Claim(
    name="block_gqa_groups",
    used_by=("validation (tests/test_claims_blocks.py::test_gqa_shared_keys, group sizes 2, 3, 4): grouped-query attention "
             "with ANY group size g: the heads of a group are not independent in the limit"),
    statement=("Grouped-query attention with ANY group size g >= 1 (two distinct heads a != b of a group, so g >= 2) and m "
               "groups (H = m g query heads), fixed head_dim dh >= 2, two positions: the block of a group is the witness "
               "`Blocks.attnWit (g dh)` (six exactly iid N(0, 1) rows of g dh channels, `Blocks.attnRows_law`), read as the "
               "position-1 queries of the g heads (channels (h, c) of row 1) and the SHARED keys (channels (h0, c) of rows "
               "2, 3; the GQA key matrix of m key heads of width dh is the submatrix of W_K with rows (j, h0, c), a dense "
               "iid matrix; the other rows of W_K are not read). `Blocks.gqaG_witness`: the head-pair statistic "
               "(w_a - 1/2)^2 (w_b - 1/2)^2 has a deterministic limit (`block_master_free`), the two single-head limits "
               "are equal, and for tau != 0 their product is STRICTLY smaller than the pair limit (`Blocks.int_pair_sel`: "
               "conditional independence given the keys for any disjoint selection of the two query blocks; "
               "`Blocks.hq_sq_gt`: E h(K)^2 > (E h(K))^2). NOT covered: the executed GQA network with a rectangular "
               "(m dh) x n key matrix as its own block program (here it is the read-out submatrix of a square one), "
               "statistics of more than two heads, training."),
    terms=(),
    lean_identity="""
∀ (g dh : ℕ) (hdh : 2 ≤ dh) (hr_group_count : 1 ≤ g) (τ : ℝ), τ ≠ 0 → ∀ (h0 a b : Fin g), ∀ (hd_distinct_indices : a ≠ b),
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.attnWit (g * dh) (by nlinarith)) m
      {Wd | ε ≤ |(∑ j, (Blocks.gqHead dh τ h0 a (Blocks.bvars (Blocks.attnWit (g * dh) (by nlinarith)) m Wd 6 j)
            * Blocks.gqHead dh τ h0 b (Blocks.bvars (Blocks.attnWit (g * dh) (by nlinarith)) m Wd 6 j))) / m
          - Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6
              (fun r => Blocks.gqHead dh τ h0 a r * Blocks.gqHead dh τ h0 b r)|}) Filter.atTop (nhds 0)) ∧
  Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6 (Blocks.gqHead dh τ h0 a)
    = Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6 (Blocks.gqHead dh τ h0 b) ∧
  Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6 (Blocks.gqHead dh τ h0 a)
      * Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6 (Blocks.gqHead dh τ h0 b)
    < Blocks.blockLimit (Blocks.attnWit (g * dh) (by nlinarith)) 6
        (fun r => Blocks.gqHead dh τ h0 a r * Blocks.gqHead dh τ h0 b r)
""",
)

BLOCK_MQA_KEY_GROUPS = Claim(
    name="block_mqa_key_groups",
    used_by=("validation (tests/test_claims_blocks.py::test_mqa_key_groups_random_limit): multi-query attention with a FIXED "
             "number G > 1 of key heads (`block_mqa_conditional_limit` is G = 1); the grouped-query regime with the number "
             "of key heads growing with the width is the deterministic one (`block_gqa_witness`, `block_attention_heads`)"),
    statement=("Multi-query attention with G key heads, each shared by n query heads (G n heads, m = G n), fixed head_dim "
               "dh >= 2 (the witness `Blocks.attnWit` for the heads, G independent key readouts `Blocks.mqaK`, head (g, i) "
               "reading the keys of group g). For every bounded measurable statistic S of (the executed block rows of a "
               "head, the keys of its group), and n -> infinity with G fixed: the head average converges in probability to "
               "the AVERAGE over the G key groups of the conditional limit (the Gaussian expectation over ONE head's row "
               "at the group's executed keys, `Blocks.mqaLimG`), with the union-Chebyshev rate G B^2 / (n epsilon^2) "
               "(`Blocks.mqaG_cvp`). This is a RANDOM limit: for the head-weight statistic (w - 1/2)^2 and tau != 0 it is not "
               "a.e. constant (the limit function of the G key arrays is continuous, zero at the zero keys and positive at "
               "the keys K_0 = e_0, K_1 = 0, and the key arrays are iid N(0, 1)), so no constant is the in-probability limit "
               "(`Blocks.mqaG_no_deterministic_limit`); its spread is Var(h)/G (not proved), shrinking as the number of key "
               "heads grows, so a deterministic limit needs G -> infinity. Heads are assigned to groups in contiguous "
               "blocks of equal size n; the number of heads is G n only."),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 2 ≤ dh) (G : ℕ), ∀ (hr_at_least_one_term : 0 < G),
  (∀ (S : Blocks.MqaStat dh), ∀ (hr_measurable : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => S x.1 x.2)),
    ∀ (B : ℝ), (∀ K r, |S K r| ≤ B) → ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun n => Blocks.mqaGLaw dh hdh G n
      {w | ε ≤ |Blocks.mqaGAvg dh hdh G n S w - Blocks.mqaGLim dh hdh G n S w|}) Filter.atTop (nhds 0)) ∧
  (∀ τ : ℝ, τ ≠ 0 → ¬ ∃ c : ℝ, ∀ ε > 0, Filter.Tendsto (fun n => Blocks.mqaGLaw dh hdh G n
      {w | ε ≤ |Blocks.mqaGAvg dh hdh G n (Blocks.mqaStat dh τ) w - c|}) Filter.atTop (nhds 0))
""",
)

BLOCK_RANDOM_STREAM = Claim(
    name="block_random_stream",
    used_by=("validation (tests/test_claims_blocks.py::test_random_stream_matches_limit): the REAL random-stream attention "
             "layer at initialisation (the initial network of `block_train_limit`, S = 2 positions), whose stream vectors "
             "are random rows of the base program, evaluated as a deterministic function of the stream kernel"),
    statement=("The initial network of `Blocks.trainSpec` with S = 2 positions (`Blocks.Rs`): the stream vectors x_0, x_1 "
               "are rows of the base program (embedding matrices on the constant 1: iid N(0, 1) coordinates, the stream "
               "kernel is the identity), the queries q_p = Q x_p and keys k_p = K x_p are fresh dense matrices applied to "
               "those RANDOM vectors (not to deterministic inputs). `Blocks.cond_gauss`: for fixed stream vectors with "
               "nonsingular Gram G the rows of the queries and keys are EXACTLY Gaussian, the Cholesky factor L of G "
               "applied to iid N(0, 1) coordinates (Gram-Schmidt of the stream, orthonormal coefficient rows, "
               "`Blocks.map_orth_family`), independent over channels and between queries and keys; the stream coordinates "
               "and the Gaussian weights of a head are independent iid N(0, 1) arrays (`Blocks.rs_joint_law`, normalised "
               "sums of disjoint sets of the dense iid family); the empirical stream Gram converges to the identity in "
               "probability (`Blocks.gram_cvp`); the Gaussian integral is continuous in the Cholesky factor "
               "(`Blocks.continuousAt_chol_psi`). Hence (`Blocks.rs_block_limit`) for every bounded continuous H of the "
               "query and key rows whose block statistic is pseudo-Lipschitz, the master-theorem limit "
               "`blockLimit` of the real random-stream network equals the Gaussian integral of H over iid N(0, 1) "
               "coordinates, the limit of a deterministic orthogonal stream with the same (identity) kernel: "
               "`Blocks.rs_attention_limit` identifies it with `blockLimit` of `Blocks.attnWit` for the head weight "
               "statistic, positive for every tau != 0 (`Blocks.rs_attention_limit_pos`). The proof is by the master "
               "theorem (convergence in probability), bounded convergence (the expectations converge to the same limit), "
               "and the explicit conditional-Gaussian evaluation of the expectation. A general (also singular) stream "
               "kernel, any number of positions, the values and the output matrix are covered by "
               "`block_random_stream_general`, `block_random_kernel` and `block_random_out` (program `Blocks.rgSpec`). "
               "NOT covered: unbounded statistics (the bounded convergence step needs boundedness)."),
    terms=(),
    lean_identity="""
∀ (dh : ℕ) (hdh : 2 ≤ dh) (τ : ℝ),
  (∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.trainSpec 2 dh (by omega)) m
      {Wd | ε ≤ |(∑ j, Blocks.rsStat dh τ (Blocks.bvars (Blocks.trainSpec 2 dh (by omega)) m Wd 9 j)) / m
          - Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.attnTest dh τ)|}) Filter.atTop (nhds 0)) ∧
  Blocks.blockLimit (Blocks.trainSpec 2 dh (by omega)) 9 (Blocks.rsStat dh τ)
      = Blocks.blockLimit (Blocks.attnWit dh hdh) 6 (Blocks.attnTest dh τ) ∧
  (τ ≠ 0 → 0 < Blocks.blockLimit (Blocks.trainSpec 2 dh (by omega)) 9 (Blocks.rsStat dh τ))
""",
)

BLOCK_RANDOM_STREAM_GENERAL = Claim(
    name="block_random_stream_general",
    used_by=("validation (tests/test_claims_blocks.py::test_random_stream_general_kernel): the REAL random-stream "
             "attention layer at initialisation with S positions and an arbitrary (also singular) stream kernel, "
             "queries, keys AND values, evaluated as a deterministic function of the kernel"),
    statement=("The random-stream attention layer `Blocks.rgSpec S d dh tau xh` for ANY number S of positions and ANY "
               "input matrix xh (S x d): d embedding matrices E_c on the constant 1 give iid N(0, 1) vectors e_c (rows of "
               "the base program), the stream is x_p = sum_c xh_pc e_c (stream kernel K = xh xh^T, any positive "
               "semidefinite matrix, singular included), the queries, keys and values q_p = W_Q x_p, k_p = W_K x_p, "
               "v_p = W_V x_p are fresh dense matrices applied to those RANDOM vectors, and y_p = W_O o_p with o_p the "
               "executed per-head causal softmax attention (`Blocks.rgOut`). For one head the embedding coordinates and "
               "the head's query / key / value weights are independent iid N(0, 1) arrays (`Blocks.rg_joint_law`); given "
               "the embedding vectors the head's rows are EXACTLY the Cholesky mix of iid N(0, 1) coordinates with the "
               "Cholesky coefficients of the empirical Gram (`Blocks.cond_rows`: two matrices with the same A A^T push "
               "the standard Gaussian to the same law, `Blocks.map_rows_eq` via Mathlib's `multivariateGaussian`; the "
               "Gram is L L^T with the Gram-Schmidt coefficients for ANY vectors, `Blocks.gram_chol`, no nondegeneracy); "
               "the Gram of the e_c tends to the identity and its Cholesky coefficients to the identity in probability "
               "(`Blocks.gramX_cvp`, `Blocks.cholX_cvp`), so by bounded convergence (`Blocks.cond_rows_limit`) and the "
               "master theorem (`Blocks.rg_block_limit`): for every bounded continuous H of one head's query, key and "
               "value rows whose block statistic is pseudo-Lipschitz, blockLimit = E H(xh zeta), zeta iid N(0, 1); "
               "equivalently (`Blocks.rg_block_limit_gauss`) the rows are N(0, I (x) xh xh^T): per (query / key / value, "
               "channel) the rows over the positions are N(0, K), independent otherwise. `Blocks.rg_kernel_limit`: every "
               "positive semidefinite K is the kernel of such a stream (xh xh^T = K, d = S). NOT covered: unbounded "
               "statistics (the bounded convergence step needs boundedness), the output rows (`block_random_out`), "
               "training steps on the random stream."),
    terms=(),
    lean_identity="""
∀ (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hr_block_width : 0 < dh) (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ),
  Continuous H → ∀ (B : ℝ), 0 ≤ B → (∀ y, |H y| ≤ B) →
  (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz
      (Blocks.blockFlat (fun r : Fin (d + 4 * S) → Fin dh → ℝ => H (Blocks.qkvRows r))) L p) →
  Blocks.blockLimit (Blocks.rgSpec S d dh τ xh hr_block_width) (d + 4 * S) (fun r => H (Blocks.qkvRows r))
      = ∫ ζ, H (fun a p b => ∑ c, xh p c * ζ ((a, b), c)) ∂(Programs.stdG (Blocks.RIdx dh × Fin d)) ∧
  Blocks.blockLimit (Blocks.rgSpec S d dh τ xh hr_block_width) (d + 4 * S) (fun r => H (Blocks.qkvRows r))
      = ∫ y, H (fun a p b => WithLp.ofLp y ((a, b), p))
          ∂(multivariateGaussian 0 (Blocks.kronK (ι := Blocks.RIdx dh) (fun p q => ∑ c, xh p c * xh q c)))
""",
)

BLOCK_RANDOM_KERNEL = Claim(
    name="block_random_kernel",
    used_by=("validation (tests/test_claims_blocks.py::test_random_stream_general_kernel): every positive semidefinite "
             "stream kernel is realised by a random stream of the program, with Gaussian N(0, I (x) K) limit rows"),
    statement=("For every positive semidefinite S x S matrix K there is an input matrix xh (S x S) with xh xh^T = K "
               "(Mathlib's C*-algebra factorisation K = B^* B) such that the random-stream layer `Blocks.rgSpec S S dh "
               "tau xh` has, for every bounded continuous statistic H of one head's query, key and value rows with "
               "pseudo-Lipschitz block statistic, the master-theorem limit E H(rows), rows ~ N(0, I (x) K) "
               "(`Blocks.rg_kernel_limit`, from `block_random_stream_general`). NOT covered: unbounded statistics."),
    terms=(),
    lean_identity="""
∀ (S dh : ℕ) (τ : ℝ) (hr_block_width : 0 < dh) (K : Matrix (Fin S) (Fin S) ℝ), K.PosSemidef →
  ∃ xh : Fin S → Fin S → ℝ, (∀ p q, ∑ c, xh p c * xh q c = K p q) ∧
    ∀ (H : (Fin 3 → Fin S → Fin dh → ℝ) → ℝ), Continuous H → ∀ {B : ℝ}, 0 ≤ B → (∀ y, |H y| ≤ B) →
      (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz
          (Blocks.blockFlat (fun r : Fin (S + 4 * S) → Fin dh → ℝ => H (Blocks.qkvRows r))) L p) →
      Blocks.blockLimit (Blocks.rgSpec S S dh τ xh hr_block_width) (S + 4 * S) (fun r => H (Blocks.qkvRows r))
        = ∫ y, H (fun a p b => WithLp.ofLp y ((a, b), p)) ∂(multivariateGaussian 0 (Blocks.kronK (ι := Blocks.RIdx dh) K))
""",
)

BLOCK_RANDOM_OUT = Claim(
    name="block_random_out",
    used_by=("validation (tests/test_claims_blocks.py::test_random_out_matches_limit): the output projection W_O of the "
             "random-stream attention layer (any S, any kernel): its rows are Gaussian with the limit output kernel"),
    statement=("The output rows y_p = W_O o_p of `Blocks.rgSpec S d dh tau xh` (o_p the executed per-head causal "
               "softmax attention output of the random stream, `Blocks.rg_y`). W_O's rows of head j are independent of "
               "everything the attention output reads (`Blocks.ro_joint_law`: the output o depends on the weights only "
               "outside W_O, `Blocks.oF_maskO`), so given the rest the head's output rows are N(0, I (x) G_o) with G_o the "
               "empirical output Gram (1/n)<o_p, o_q> (`Blocks.condX_oFX`, `Blocks.integral_mulVec_stdG`). G_o tends in "
               "probability to K_o = `Blocks.Ko` (the master-theorem limit of the block statistic (1/dh) sum_c o_pc o_qc, "
               "`Blocks.gramO_cvp`, positive semidefinite `Blocks.Ko_posSemidef`), and the Gaussian expectation is "
               "weakly continuous in the covariance over positive semidefinite matrices, singular ones included "
               "(`Blocks.gaussInt_tendsto`, Lévy's continuity theorem with the Gaussian characteristic function). Hence "
               "(`Blocks.rg_out_limit`) for every bounded continuous H of one head's output rows with pseudo-Lipschitz "
               "block statistic, blockLimit = E H(y), y ~ N(0, I (x) K_o). No nondegeneracy hypothesis. NOT covered: K_o "
               "is the master-theorem moment, not evaluated as a closed-form Gaussian integral of the attention output "
               "(that needs the unbounded-statistic version of `block_random_stream_general`); unbounded statistics; "
               "joint statistics of q / k / v and y rows."),
    terms=(),
    lean_identity="""
∀ (S d dh : ℕ) (τ : ℝ) (xh : Fin S → Fin d → ℝ) (hr_block_width : 0 < dh) (H : (Fin S → Fin dh → ℝ) → ℝ),
  Continuous H → ∀ (B : ℝ), 0 ≤ B → (∀ y, |H y| ≤ B) →
  (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz
      (Blocks.blockFlat (fun r : Fin (d + 4 * S) → Fin dh → ℝ => H (Blocks.outRows r))) L p) →
  Blocks.blockLimit (Blocks.rgSpec S d dh τ xh hr_block_width) (d + 4 * S) (fun r => H (Blocks.outRows r))
      = ∫ y, H (fun p b => WithLp.ofLp y (b, p))
          ∂(multivariateGaussian 0 (Blocks.kronK (ι := Fin dh) (Blocks.Ko S d dh τ xh hr_block_width))) ∧
  (Blocks.Ko S d dh τ xh hr_block_width).PosSemidef ∧
  ∀ p q : Fin S, ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.rgSpec S d dh τ xh hr_block_width) m
      {W | ε ≤ |Blocks.gramO W p q - Blocks.Ko S d dh τ xh hr_block_width p q|}) Filter.atTop (nhds 0)
""",
)

BLOCK_CLASS_ZDOT = Claim(
    name="block_class_zdot",
    used_by=("validation (tests/test_claims_blocks.py::test_class_adjoint_identity_exact_general_program, "
             "test_class_zdot_expansion_activation): the Ż coefficient of a block program at the DIMENSION-CLASS level, "
             "for any program and any pair of a forward and a transposed use of one matrix, tied to the engine's "
             "`TRANSPOSE_REUSE_ACTION` coherent term k² fan_in s²"),
    statement=("Class-level Ż identity for ANY block program (`Blocks.Spec`, any dimension classes dO, dI, any "
               "nonlinearities, any number of uses; no hypothesis): a forward use t and a later transposed use k of the "
               "same dense matrix W ((m dO) x (m dI), both executed with the same fused factor 1/√(m dI)). EXACTLY at "
               "every width and for every weight array, sum_j sum_(b < dI) y~_k(j, b) x~_t(j, b) = sum_j sum_(a < dO) "
               "x~_k(j, a) y~_t(j, a): the transposed output against the forward input over the dI input-side channels "
               "equals the transposed input against the forward output over the dO output-side channels (the adjoint "
               "identity <W^T y, x> = <y, W x>; the ratio dO / dI appears only through the channel counts). Under "
               "BlockPL and BlockMomentFree (inputs do not read moments) the two block averages converge "
               "(`block_master_free`) to the same limit: `blockLimit` of the left test function equals `blockLimit` of the "
               "right one. This is the general class-level statement; it is an identity between the two sides, not a "
               "closed-form coefficient. The closed form for a general program is `block_rect_zdot` (the class-filtered "
               "Gaussian projection coefficient, aspect ratio included); the explicit form is `block_class_zdot_expansion` "
               "for the activation-expansion family."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) (m : ℕ) (W : Blocks.DIdx S m → ℝ) {t k K : ℕ} (hd_instruction_index : t < K) (hd_program_index : k < K),
  ∀ (hd_opposite_use : S.mat t = S.mat k), ∀ (hd_opposite_use : S.tr t = false), ∀ (hd_opposite_use : S.tr k = true),
  (∑ j : Fin m, ∑ b : Fin (S.dI (S.mat k)), Blocks.bvars S m W K j ⟨k, hd_program_index⟩ (Fin.castLE (S.hI (S.mat k)) b)
        * Blocks.binp S m (Blocks.bvars S m W t) j (Fin.castLE (S.hI (S.mat k)) b)
      = ∑ j : Fin m, ∑ a : Fin (S.dO (S.mat k)), Blocks.binp S m (Blocks.bvars S m W k) j (Fin.castLE (S.hO (S.mat k)) a)
        * Blocks.bvars S m W K j ⟨t, hd_instruction_index⟩ (Fin.castLE (S.hO (S.mat k)) a)) ∧
  (Blocks.BlockPL S → Blocks.BlockMomentFree S →
    Blocks.blockLimit S K (Blocks.zLeft (S := S) t k hd_instruction_index.le hd_program_index)
      = Blocks.blockLimit S K (Blocks.zRight (S := S) t k hd_instruction_index hd_program_index.le))
""",
)

BLOCK_CLASS_ZDOT_EXPANSION = Claim(
    name="block_class_zdot_expansion",
    used_by=("validation (tests/test_claims_blocks.py::test_class_zdot_expansion_activation, "
             "test_transpose_reuse_rectangular): the class-level Ż / Stein coefficient d E[act'] in closed form, and its "
             "identity with the engine's coherent term (`transpose_reuse_action`: E[z_i] = k² fan_in s² dy_i)"),
    statement=("The explicit class-level Ż coefficient with the dimension ratio (`Blocks.expActSpec`): one dense matrix U "
               "((m d) x m, iid N(0, 1)) used forward on the constant 1 (hidden layer g1 = U 1/√m, whose entries are "
               "EXACTLY iid N(0, 1): normalised sums of disjoint sets of m iid weights, `Blocks.eaRows_law`), the "
               "activation act (Lipschitz) applied channelwise, and U used TRANSPOSED on act(g1) (the backward pass "
               "through the up projection, dI = 1, dO = d). The limit of the head average of the transposed output "
               "g2 (`Blocks.zLeft`) is d E[ξ act(ξ)] (ξ ~ N(0, 1)): the class-level adjoint identity "
               "(`block_class_zdot`) moves it to sum_a act(g1_a) g1_a, whose block average is a row average of an exactly "
               "iid array (law of large numbers, `Blocks.ea_cvp`). By Stein's lemma (act differentiable, derivative "
               "bounded) it is d E[act'(ξ)] = (dO / dI) E[act']: the Ż coefficient is the ratio times the Stein "
               "coefficient. For the identity activation it is d, and then the program is exactly the engine's pattern "
               "z = k² W W^T dy of `transpose_reuse_action` with W = U^T (fan_in m d, fan_out m, k = 1/√m, dy = 1): the "
               "mean of g2 is, at EVERY width, k² fan_in s² dy = (1/m)(m d) = d (`transpose_reuse_mean` at the dense "
               "weights), so the engine's coherent coefficient is the class-level one with ρ = dO / dI read as "
               "fan_in(W) k² (in the unnormalised engine form the ratio is m²/p for the squared RMS gain, "
               "`transpose_reuse_rectangular`). NOT covered: a general (non-exchangeable) program in closed form, "
               "several transposed uses, or an activation that is not Lipschitz."),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hr_block_width : 0 < d) (act : ℝ → ℝ) (Ca : ℝ), 0 ≤ Ca → (∀ x y, |act x - act y| ≤ Ca * |x - y|) →
  (Blocks.blockLimit (Blocks.expActSpec d hr_block_width act) 2
      (Blocks.zLeft (S := Blocks.expActSpec d hr_block_width act) 0 1 (by norm_num) (by norm_num))
    = d * ∫ x, act x * x ∂(ProbabilityTheory.gaussianReal 0 1)) ∧
  (∀ act' : ℝ → ℝ, (∀ x, HasDerivAt act (act' x) x) → (∀ x, |act' x| ≤ Ca) →
    Blocks.blockLimit (Blocks.expActSpec d hr_block_width act) 2
      (Blocks.zLeft (S := Blocks.expActSpec d hr_block_width act) 0 1 (by norm_num) (by norm_num))
    = d * ∫ x, act' x ∂(ProbabilityTheory.gaussianReal 0 1)) ∧
  Blocks.blockLimit (Blocks.expActSpec d hr_block_width id) 2
      (Blocks.zLeft (S := Blocks.expActSpec d hr_block_width id) 0 1 (by norm_num) (by norm_num)) = d ∧
  (∀ m : ℕ, ∀ (hr_at_least_one_term : 0 < m), ∀ j : Fin m,
    ∫ W, Blocks.bvars (Blocks.expActSpec d hr_block_width id) m W 2 j ⟨1, by norm_num⟩ ⟨0, hr_block_width⟩
        ∂(Blocks.denseLaw (Blocks.expActSpec d hr_block_width id) m)
      = (1 / Real.sqrt ((m * 1 : ℕ) : ℝ)) ^ 2 * (((m * d : ℕ) : ℝ) * 1 ^ 2) * 1)
""",
)

BLOCK_MASTER_PIECEWISE = Claim(
    name="block_master_piecewise",
    used_by=("the limit theorem behind `block_moe_topk` (top-k routing): per-block nonlinearities with discontinuities "
             "(steps, top-k selections, relu', sign) in the block master theorem; validation in tests/test_claims_blocks.py "
             "through the top-k MoE tests"),
    statement=("The master theorem for block programs with PIECEWISE pseudo-Lipschitz block nonlinearities. " + _SETTING
               + " The block nonlinearities and moment functions are given by piecewise expressions (`Blocks.BlockPW`: "
               "`NonSmooth.PExpr` over (moments, channels of the earlier blocks), whose nodes are pseudo-Lipschitz functions and "
               "unit steps 1[κ > 0], relu'(0) = 0 as torch). (1) EXACT: the embedded square program's nonlinearity of every "
               "square instruction is the block expression with the coordinate-sum map substituted (`Blocks.eE`, "
               "`Blocks.pwFun_eE`: equal to the embedded `eφ` as functions). (2) The block-level no-atom hypothesis "
               "(`Blocks.BlockKinksOK`: for every block instruction k < K, input channel b < dI and every block moment k <= K, "
               "every step of the expression has P(κ = 0) = 0 when evaluated at the limit block moments and the limit block rows "
               "`Blocks.blockPt`, under ξ ~ N(0, I)) implies the embedded no-atom hypothesis `NonSmooth.KinksOK` (marginals of the "
               "limit row map, `NonSmooth.kink_lift`; the coordinate-sum map of the evaluation point is the limit block point, "
               "`Blocks.asmMap_ptAt`). (3) Under rank stability of the embedded program and (2): for every well-formed piecewise "
               "test expression f of the K block rows (flat, `Blocks.flatB`) without atoms at its kinks under the limit law, "
               "(1/m) Σ_j f(block j) → E f(blockZ) in probability (from `netsor_piecewise_master_theorem` on the embedded "
               "program and `block_embedding_exact`). Hypotheses that can fail: rank stability (discharged with no hypothesis "
               "for single-use programs, `block_single_use`); the no-atom condition (fails e.g. for steps of a quantity with a "
               "Gaussian atom, such as ties of identical logits). Convergence in probability, no rate."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) (P : Blocks.BlockPW S) (K : ℕ),
  Programs.GenX.NonSmooth.pwFun (Blocks.eE P) = Blocks.eφ S ∧
  (Blocks.BlockKinksOK P K →
    Programs.GenX.NonSmooth.KinksOK (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eE P) (Blocks.eEψ P)
      (K * (D * D))) ∧
  (Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) →
    Blocks.BlockKinksOK P K →
    ∀ (f : Programs.GenX.NonSmooth.PExpr (K * D)), f.WF →
      f.NoKinkAtom (Programs.stdPi (K * (D * D))) (fun ξ => Blocks.flatB (Blocks.blockZ S K ξ)) →
      ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
      Filter.Tendsto (fun m => Blocks.denseLaw S m
          {Wd | ε ≤ |(∑ j, f.eval (Blocks.flatB (Blocks.bvars S m Wd K j))) / m
            - ∫ ξ, f.eval (Blocks.flatB (Blocks.blockZ S K ξ)) ∂(Programs.stdPi (K * (D * D)))|})
        Filter.atTop (nhds 0))
""",
)

BLOCK_SINGLE_USE = Claim(
    name="block_single_use",
    used_by=("the hypotheses of `block_master_piecewise` for forward passes with distinct weights (`block_moe_topk`, "
             "`block_moe_expert_witness`): rank stability and the explicit limit row map"),
    statement=("Single-use block programs (`Blocks.SingleUse S K`: labels injective on all channel pairs as `Spec.mk'`, "
               "block instructions before the horizon K use pairwise distinct matrices, each in one orientation, forward or "
               "transposed; a layer's forward pass with distinct weights at init, plus readout adjoints Wᵀ r) without moments "
               "(Ψ = 0). (1) The embedded program uses no square matrix "
               "twice before K D², so it is rank stable with no hypothesis (`Blocks.singleUse_rankStable`). (2) Its limit row "
               "map is DIAGONAL (Yang's gradient-independence form, `NonSmooth.zG_star_diag`): Z_c = ℓ_c ξ_c with ℓ_c = "
               "`Blocks.bell S c` = √(E (σ_c φ_c(0; ℓ_0 ξ_0, ..., ℓ_(c-1) ξ_(c-1)))²), defined by recursion on c, for ANY "
               "nonlinearities (piecewise ones included; the statement is about the limit parameters). (3) No ties in a "
               "diagonal limit row (`Blocks.diag_noTie`): two channels e' ≠ e of block row t differ by an affine function of "
               "the coordinate t D² + D e' with slope ℓ_(t D² + D e'), so if that ℓ is nonzero they tie with probability 0 "
               "(Fubini along that coordinate)."),
    terms=(),
    lean_identity="""
(∀ {D : ℕ} (S : Blocks.Spec D) (K : ℕ), Blocks.SingleUse S K → (∀ k m u, S.Ψ k m u = 0) →
  Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) ∧
  ∀ k (hd_program_prefix : k ≤ K * (D * D)), ∀ ξ, Programs.GenX.zG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) k
      (Programs.GenX.thetaStarG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S)
        (K * (D * D)) k) ξ
    = Programs.GenX.NonSmooth.diagRow (Blocks.bell S) ξ) ∧
(∀ {D : ℕ} (ℓ : ℕ → ℝ) {n : ℕ} (t : ℕ) (e e' : Fin D), ∀ (hd_distinct_indices : e' ≠ e), ∀ (hd_channel_index : t * (D * D) + D * e' < n),
  ℓ (t * (D * D) + D * e') ≠ 0 →
  Programs.stdPi n {ξ | Blocks.asmRow D (Programs.GenX.NonSmooth.diagRow ℓ ξ) t e'
      + (-1) * Blocks.asmRow D (Programs.GenX.NonSmooth.diagRow ℓ ξ) t e = 0} = 0)
""",
)

BLOCK_TOPK_GATES = Claim(
    name="block_topk_gates",
    used_by=("the piecewise expressions of top-k routing in `block_moe_topk`; the gate families' regularity hypothesis"),
    statement=("Top-k selection and gates as piecewise expressions. `Blocks.topCnt r e` = #{e' : r_e < r_e'}, `Blocks.topSet k r` "
               "= {e : topCnt r e < k} (the top k when the logits have no ties; torch's `topk` agrees whenever there are no "
               "ties), `Blocks.selInd` its indicator. (1) EXACT for every r: the expression "
               "s_e = 1[k - 1/2 - Σ_(e' ≠ e) 1[lg_e' - lg_e > 0] > 0] (`Blocks.selE`) evaluates to the selection indicator, and "
               "the gate expression Σ_A χ_A(s) h(A, e, r) (`Blocks.gateE`, χ_A(s) = Π_(a ∈ A) s_a Π_(a ∉ A)(1 - s_a), a "
               "polynomial) evaluates to the top-k gate h(topSet k r, e, r), for any gate family h. The only kinks are the "
               "pairwise steps (no atom iff no ties) and the outer step, whose argument k - 1/2 - (integer) never vanishes. "
               "(2) The gate families are Lipschitz in the logits: the normalised gate w(r_e) / Σ_(a ∈ A) w(r_a) "
               "(`Blocks.normGate`) with constant 2 e c for every positive w with log w c-Lipschitz (proved from "
               "w(r'_a) <= e^(c δ) w(r_a), no derivatives), instantiated for w = exp (softmax over the selected logits, "
               "`torch_ops.route(softmax(r), normalize=True)`, Mixtral) and w = sigmoid (normalised sigmoid scores, "
               "DeepSeek-V3); the unnormalised gate w(r_e) (`Blocks.plainGate`) for Lipschitz w."),
    terms=(),
    lean_identity="""
(∀ {N d : ℕ} (k : ℕ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N) (v : Fin d → ℝ),
  (Blocks.selE k lg e).eval v = Blocks.selInd k (fun a => lg a v) e) ∧
(∀ {N d : ℕ} (k : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N)
  (v : Fin d → ℝ), (Blocks.gateE k h lg e).eval v = h (Blocks.topSet k (fun a => lg a v)) e (fun a => lg a v)) ∧
(∀ {N : ℕ} (A : Finset (Fin N)) (e : Fin N) (r r' : Fin N → ℝ),
  |Blocks.normGate Real.exp A e r - Blocks.normGate Real.exp A e r'| ≤ Real.exp 1 * (2 * 1) * ‖r - r'‖) ∧
(∀ {N : ℕ} (A : Finset (Fin N)) (e : Fin N) (r r' : Fin N → ℝ),
  |Blocks.normGate Blocks.sigm A e r - Blocks.normGate Blocks.sigm A e r'| ≤ Real.exp 1 * (2 * 1) * ‖r - r'‖) ∧
(∀ {N : ℕ} (w : ℝ → ℝ) {C : ℝ}, 0 ≤ C → (∀ x y, |w x - w y| ≤ C * |x - y|) → ∀ (A : Finset (Fin N)) (e : Fin N)
  (r r' : Fin N → ℝ), |Blocks.plainGate w A e r - Blocks.plainGate w A e r'| ≤ C * ‖r - r'‖)
""",
)

BLOCK_MOE_TOPK = Claim(
    name="block_moe_topk",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_topk_selection_frequency): mixture of experts with TOP-k "
             "routing over a fixed number N of experts per block; extends `block_moe_group_softmax` (dense softmax gate)"),
    statement=("Top-k MoE layer at init (`Blocks.moeTopSpec ds df N k h act`): m blocks (the growing width), each a group of N "
               "experts with its own router (N logits per block); stream x = W_0 1 (ds per block), router logits r = R x, "
               "hidden pre-activations u = W_up x (df per expert), output y = W_down ĝ with ĝ_(e, c) = gate_e(r) act(u_(e, c)) "
               "and gate_e(r) = h(topSet k r, e, r) (unselected experts get 0, so y sums the expert outputs over the selected "
               "experts only); h any gate family Lipschitz in r (`block_topk_gates`), act Lipschitz. Every hypothesis of "
               "`block_master_piecewise` is DISCHARGED: the layer is a piecewise block program (`Blocks.moeTopPW`), single use "
               "(`block_single_use`, so rank stable), and the block-level no-atom hypothesis holds (`Blocks.moeTop_kinks`) "
               "because the limit logits of a block are independent Gaussians with standard deviation √(1/ds) "
               "(`Blocks.bell_router`, computed from the diagonal limit row map), so no two tie with positive probability "
               "(`Blocks.moeTop_noTie`; proved, not assumed). Conclusion: for every well-formed piecewise test statistic f of "
               "the block rows without atoms at its kinks under the limit law (every pseudo-Lipschitz statistic, "
               "`Blocks.moe_topk_limit_pl`, and the selection indicators themselves), (1/m) Σ_j f(block j) → E f(blockZ) in "
               "probability. NOT covered: a router shared by the whole layer over a fixed N (random limit, "
               "`block_moe_shared_router`); training steps; ties in the executed logits break by index in torch, which the "
               "definition `topSet` does not model (irrelevant: no ties a.s. in the limit)."),
    terms=(),
    lean_identity="""
∀ (ds df N kk : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (act : ℝ → ℝ) (hr_input_width : 0 < ds)
  (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (Ca : ℝ) (hCa : 0 ≤ Ca)
  (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|),
  Blocks.BlockKinksOK (Blocks.moeTopPW ds df N kk hr_input_width hh Ca hCa ha) 4 ∧
  (∀ e e' : Fin N, ∀ (hd_distinct_indices : e' ≠ e), Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))
      {ξ | Blocks.lgLim ds df N (Blocks.moeTopSpec ds df N kk h act hr_input_width) ξ e'
        + (-1) * Blocks.lgLim ds df N (Blocks.moeTopSpec ds df N kk h act hr_input_width) ξ e = 0} = 0) ∧
  ∀ (f : Programs.GenX.NonSmooth.PExpr (4 * (ds + N * df + N))), f.WF →
    f.NoKinkAtom (Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => Blocks.flatB (Blocks.blockZ (Blocks.moeTopSpec ds df N kk h act hr_input_width) 4 ξ)) →
    ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε),
    Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.moeTopSpec ds df N kk h act hr_input_width) m
        {Wd | ε ≤ |(∑ j, f.eval (Blocks.flatB (Blocks.bvars (Blocks.moeTopSpec ds df N kk h act hr_input_width) m Wd 4 j))) / m
          - ∫ ξ, f.eval (Blocks.flatB (Blocks.blockZ (Blocks.moeTopSpec ds df N kk h act hr_input_width) 4 ξ))
              ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))|}) Filter.atTop (nhds 0)
""",
)

BLOCK_MOE_TOPK_WITNESS = Claim(
    name="block_moe_topk_witness",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_topk_selection_frequency): a nondegenerate Lean witness that "
             "the top-k selection is visible in the limit of `block_moe_topk`"),
    statement=("For the top-k MoE layer of `block_moe_topk` with 1 <= k < N and any expert e0: the fraction of blocks in which "
               "expert e0 is SELECTED (the executed router logits of the block, `Blocks.selInd`) converges in probability to "
               "the Gaussian probability that e0's limit logit is among the top k of its block (`Blocks.lgLim`), and this limit "
               "is STRICTLY between 0 and 1 (`Blocks.moeTop_sel_strict`: with positive probability e0's limit logit is the "
               "strict maximum of its block, hence selected, and with positive probability the strict minimum, beaten by "
               "N - 1 >= k experts; open sets of positive Gaussian measure around the points with a single nonzero router "
               "coordinate). The dense mixture (k = N, every expert active) has frequency 1. (By exchangeability the limit "
               "is k/N; that value is checked numerically, not proved.)"),
    terms=(),
    lean_identity="""
∀ (ds df N kk : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (act : ℝ → ℝ) (hr_input_width : 0 < ds),
  (∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) → ∀ (Ca : ℝ), 0 ≤ Ca →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) → 1 ≤ kk → kk < N → ∀ (e0 : Fin N),
  (∀ (ε : ℝ) (hd_positive_tolerance : ε > 0), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.moeTopSpec ds df N kk h act hr_input_width) m
      {Wd | ε ≤ |(∑ j, Blocks.selInd kk (fun e => Blocks.rdc (Blocks.bvars (Blocks.moeTopSpec ds df N kk h act hr_input_width)
            m Wd 4 j) 1 e) e0) / m
        - ∫ ξ, Blocks.selInd kk (Blocks.lgLim ds df N (Blocks.moeTopSpec ds df N kk h act hr_input_width) ξ) e0
            ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))|}) Filter.atTop (nhds 0)) ∧
  0 < ∫ ξ, Blocks.selInd kk (Blocks.lgLim ds df N (Blocks.moeTopSpec ds df N kk h act hr_input_width) ξ) e0
      ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) ∧
  ∫ ξ, Blocks.selInd kk (Blocks.lgLim ds df N (Blocks.moeTopSpec ds df N kk h act hr_input_width) ξ) e0
      ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))) < 1
""",
)

BLOCK_MOE_SHARED_ROUTER = Claim(
    name="block_moe_shared_router",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_shared_router_random_limit): one router shared by the whole "
             "layer over a FIXED number N of experts, the token count growing: the MoE analogue of multi-query attention"),
    statement=("Shared router over a fixed number N of experts, m tokens (the growing index), fixed feature dimension d: token j "
               "has features x_j (the rows of a Gaussian embedding table for m distinct tokens, iid N(0, I_d)), the router "
               "R (N x d, iid N(0, 1), `Programs.stdG`) is shared by every token, the logits are the executed "
               "`Ops.linear (1/√d) R x_j` (`Blocks.srLogits`); joint law `Blocks.srLaw`. (1) Conditional limit: for every "
               "bounded (|F| <= B) measurable token statistic F(R, x) (selections, gates, gated outputs; shared expert weights "
               "enter `cond_lln` in the same way) the token average minus E_x F(R, x) tends to 0 in probability with rate "
               "B² / (m ε²) (`Blocks.sr_cond_limit`). (2) The limit is RANDOM: for the routing statistic `Blocks.srStat` = "
               "1[e0 among the top k] 1[r_e0 > 0] and 1 <= k < N, d >= 1, the conditional mean is continuous at the router "
               "R* (row e0 = e_0, the others -e_0; value 1/2) and at R** (the others 2 e_0; value 0) (dominated convergence; "
               "the statistic is locally constant in R off the null set x_0 = 0), so it is not a.e. constant "
               "(`Blocks.sr_condMean_not_ae_const`), and (3) the token average converges in probability to NO constant "
               "(`Blocks.sr_no_deterministic_limit`). So expert loads at init depend on the router draw and do not "
               "concentrate with more tokens at fixed d. (Not proved: the regime d -> infinity with the tokens, where the "
               "conditional law of the logits N(0, R Rᵀ / d) concentrates.)"),
    terms=(),
    lean_identity="""
(∀ {N d : ℕ} {F : (Fin N × Fin d → ℝ) → (Fin d → ℝ) → ℝ}, ∀ (hr_measurable : Measurable (Function.uncurry F)), ∀ {B : ℝ},
  (∀ R x, |F R x| ≤ B) → ∀ {m : ℕ}, ∀ (hr_at_least_one_term : 0 < m), ∀ {ε : ℝ}, ∀ (hd_positive_tolerance : 0 < ε),
  Blocks.srLaw N d m {w | ε ≤ |Blocks.srAvg F w - Blocks.condMean F w.1|} ≤ ENNReal.ofReal (B ^ 2 / (m * ε ^ 2))) ∧
(∀ {N d k : ℕ}, 1 ≤ k → k < N → ∀ (e0 : Fin N), ∀ (hr_at_least_one_term : 0 < d),
  ¬ ∃ c : ℝ, ∀ᵐ R ∂(Programs.stdG (Fin N × Fin d)), Blocks.condMean (Blocks.srStat k e0) R = c) ∧
(∀ {N d k : ℕ}, 1 ≤ k → k < N → ∀ (e0 : Fin N), ∀ (hr_at_least_one_term : 0 < d),
  ¬ ∃ c : ℝ, ∀ ε > 0, Filter.Tendsto (fun m => Blocks.srLaw N d m {w | ε ≤ |Blocks.srAvg (Blocks.srStat k e0) w - c|})
    Filter.atTop (nhds 0))
""",
)

BLOCK_MOE_EXPERT_WITNESS = Claim(
    name="block_moe_expert_witness",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_expert_energy_positive): a nondegenerate Lean witness for "
             "`block_moe_experts` (a growing number of experts, one block each)"),
    statement=("Mixture of experts with m experts (`Blocks.moeSpec`: one block = one expert of fixed hidden size df, a scalar "
               "router logit per expert, gate and act Lipschitz). If the gate and the activation are not identically zero, "
               "the block average of the output energy y_0² converges in probability (`block_master_free`) to a STRICTLY "
               "POSITIVE limit: the program is single use without moments, its limit row map is diagonal "
               "(`block_single_use`), the standard deviation of the output's limit G-var is √(E (gate(r) act(u))² / df) "
               "> 0 (`Blocks.moe_bell_out_pos`: r and u are the expert's own limit logit and pre-activation with standard "
               "deviation √(1/ds), and gate(r) act(u) is nonzero at a point and continuous), and the limit energy is the "
               "Gaussian integral of a nonzero continuous square."),
    terms=(),
    lean_identity="""
∀ (ds df : ℕ) (act gate : ℝ → ℝ) (hr_input_width : 0 < ds) (hr_block_width : 0 < df) (Ca Cg : ℝ), 0 ≤ Ca → 0 ≤ Cg →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) → (∀ x y, |gate x - gate y| ≤ Cg * |x - y|) →
  (∃ x, gate x ≠ 0) → (∃ y, act y ≠ 0) →
  (∀ (ε : ℝ) (hd_positive_tolerance : ε > 0), Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m
      {Wd | ε ≤ |(∑ j, (Blocks.rdc (Blocks.bvars (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) m Wd 4 j) 3 0) ^ 2) / m
        - Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) 4 (fun r => (Blocks.rdc r 3 0) ^ 2)|})
      Filter.atTop (nhds 0)) ∧
  0 < Blocks.blockLimit (Blocks.moeSpec ds df act gate hr_input_width hr_block_width) 4 (fun r => (Blocks.rdc r 3 0) ^ 2)
""",
)

BLOCK_MASTER_STAT_PIECEWISE = Claim(
    name="block_master_stat_piecewise",
    used_by=("statistics of trained states whose kinks move with the moments (a top-k selection of logits moved by a "
             "moment-dependent training step; a threshold given by a converging statistic); extends `block_master_piecewise`"),
    statement=("Piecewise statistics that read moments, with MOMENT-DEPENDENT kinks. Block program with piecewise "
               "nonlinearities (`Blocks.BlockPW`), rank stable embedded program, block-level kinks without atoms "
               "(`Blocks.BlockKinksOK`). Moments: measurable functions Mm m of the K block rows (e.g. block averages of earlier "
               "statistics) that converge in probability to μ*. Fh: a well-formed piecewise expression of the joint vector "
               "(moments, block rows) (`Blocks.joint`) whose kinks have no atom at (μ*, blockZ) under the limit law. Then the "
               "block average of Fh at the executed moments converges in probability to E Fh(μ*, blockZ). Proof: exact "
               "resampling of the executed rows (`Blocks.dense_rows_law`), the joint parameter (θ̂, moments) → (θ*, μ*) "
               "(`thetaHatPW_cvp`, the moment hypothesis transported by the same resampling), local regularity of the "
               "statistic in the joint parameter (`NonSmooth.LocReg.eval`, `locReg_stGM`), the LLN with a random parameter "
               "(`NonSmooth.lln_param_reg`). Convergence in probability, no rate."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D) (P : Blocks.BlockPW S) (K N : ℕ),
  Programs.GenX.RankStableG (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) →
  Blocks.BlockKinksOK P K →
  ∀ (Fh : Programs.GenX.NonSmooth.PExpr (N + K * D)), Fh.WF → ∀ (μs : Fin N → ℝ),
  Fh.NoKinkAtom (Programs.stdPi (K * (D * D))) (fun ξ => Blocks.joint μs (Blocks.blockZ S K ξ)) →
  ∀ (Mm : ∀ m, (Fin m → Fin K → Fin D → ℝ) → Fin N → ℝ), ∀ (hr_measurable : (∀ m, Measurable (Mm m))),
  (∀ i, Programs.CvP (Blocks.denseLaw S) (fun m W => Mm m (Blocks.bvars S m W K) i) (μs i)) →
  Programs.CvP (Blocks.denseLaw S) (fun m W => (∑ j, Fh.eval (Blocks.joint (Mm m (Blocks.bvars S m W K)) (Blocks.bvars S m W K j))) / m)
    (∫ ξ, Fh.eval (Blocks.joint μs (Blocks.blockZ S K ξ)) ∂(Programs.stdPi (K * (D * D))))
""",
)

_MT_SETTING = (
    "One SGD step of a top-k MoE layer. `Blocks.mtSpec ds df N`: m groups (the growing width), each N experts "
    "with its own router (N logits per group) and hidden size df per expert; frozen stream x = W_0 1/√m (ds per group), "
    "dense router R (m N x m ds), W_up (m N df x m ds), W_down (m ds x m N df), iid N(0, 1), fused factors of "
    "`Ops.linear`. Forward: logits r = R x, pre-activations u = W_up x, gate g_e = softmax of the logits over the "
    "selected set `topSet k r` (0 off it), ĝ = g act(u), y = W_down ĝ, readout f = (1/n) Σ y (n = m ds); loss "
    "(f − y*)²/2; one SGD step with learning rate η n on R, W_up and W_down (stream and readout frozen), backward with "
    "the selection held fixed (`Blocks.mxStep`, as torch's autograd). Step-0 block rows: x, r0, u0 and the readout "
    "adjoint a = W_downᵀ 1/√(m N df); moments c_x = (1/n) Σ x² and f0. Step-1 block maps (`Blocks.r1v`, `u1v`, `a1v`, "
    "`g1v`, `f1v`): r1 = r0 − η (f0 − y*) c_x J0ᵀ w (J0 the softmax-on-the-selected-set Jacobian `jacN`, w_e = "
    "Σ_c a act(u0)), u1 = u0 − η (f0 − y*) c_x a g0 act'(u0), a1 = a − η (f0 − y*) (ds/(N df)) g0 act(u0), f1 = (1/m) "
    "Σ_j (1/ds) Σ a1 g1 act(u1) with g1 the top-k gate of r1. "
)

BLOCK_MOE_TRAIN_STEP = Claim(
    name="block_moe_train_step",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_train_step_limit): the infinite-width limit of one "
             "training step of a top-k MoE layer, the selection moved by training; extends `block_moe_topk` (init only)"),
    statement=(_MT_SETTING + "Block-local level: if df ≥ 1, act is Lipschitz with a Lebesgue-null zero set and act' is "
               "Lipschitz, then (i) for EVERY moment value μ the step-1 logits of a group have no ties under the limit law "
               "(`Blocks.mt_r1_noTie`: proved, not assumed; a tie is a nonconstant affine equation in the Gaussian "
               "coordinate of an expert's own router row, or, where the step-0 selection is a singleton or excludes the "
               "expert, in its step-0 logit), so every kink of the step-1 selection is atom-free; (ii) the block average of "
               "f1v at the executed moments converges in probability to E f1v(μ*, blockZ) (`Blocks.moe_train_f1_limit`); "
               "(iii) the fraction of groups whose step-1 top-k contains expert e0 converges in probability "
               "(`Blocks.moe_train_sel_limit`). Both by `block_master_stat_piecewise` with every hypothesis discharged "
               "(single use, so rank stable; step-0 ties null by `Blocks.mt_r0_noTie`; the moment hypothesis by "
               "`Blocks.mtMom_bcvp`). Convergence in probability, no rate; one step only."),
    terms=(),
    lean_identity="""
∀ (ds df N kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ) (hr_input_width : 0 < ds), ∀ (hr_at_least_one_term : 0 < df), ∀ (Ca Cd : ℝ), 0 ≤ Ca →
  (∀ x y, |act x - act y| ≤ Ca * |x - y|) → MeasureTheory.volume {x : ℝ | act x = 0} = 0 → 0 ≤ Cd →
  (∀ x y, |act' x - act' y| ≤ Cd * |x - y|) →
  (∀ μv : Fin 2 → ℝ, Blocks.R1NoTie df (N := N) kk η ys (act := act) (Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
    (fun ξ => Blocks.joint μv (Blocks.blockZ (Blocks.mtSpec ds df N hr_input_width) 4 ξ))) ∧
  Programs.CvP (Blocks.denseLaw (Blocks.mtSpec ds df N hr_input_width)) (fun m W => (∑ j, Blocks.f1v (ds := ds) df N kk η ys act act'
      (Blocks.joint (Blocks.mtMom df N kk act m (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m W 4)) (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m W 4 j))) / m)
    (∫ ξ, Blocks.f1v (ds := ds) df N kk η ys act act' (Blocks.joint (Blocks.mtMomLim hr_input_width df N kk act) (Blocks.blockZ (Blocks.mtSpec ds df N hr_input_width) 4 ξ))
      ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) ∧
  ∀ e0 : Fin N, Programs.CvP (Blocks.denseLaw (Blocks.mtSpec ds df N hr_input_width)) (fun m W => (∑ j, Blocks.selInd kk (Blocks.r1v df N kk η ys act
      (Blocks.joint (Blocks.mtMom df N kk act m (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m W 4)) (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m W 4 j))) e0) / m)
    (∫ ξ, Blocks.selInd kk (Blocks.r1v df N kk η ys act (Blocks.joint (Blocks.mtMomLim hr_input_width df N kk act)
      (Blocks.blockZ (Blocks.mtSpec ds df N hr_input_width) 4 ξ))) e0 ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N)))))
""",
)

BLOCK_MOE_TRAIN_EXEC = Claim(
    name="block_moe_train_exec",
    used_by=("validation (tests/test_claims_blocks.py::test_moe_train_exec_matches_torch): the executed one-step top-k MoE "
             "run IS the block-local recursion of `block_moe_train_step`, so the executed step-1 output and the executed "
             "trained router's selection frequency converge"),
    statement=(_MT_SETTING + "Exact, every width m > 0 and every weight value: the executed step-1 logits of group j "
               "(`Blocks.mxR` after `Blocks.mxStep`) are r1v at (the executed moments, block row j) (`Blocks.mt_exec_r1`; "
               "likewise the pre-activations `mt_exec_u1` and the readout adjoint `mt_exec_a1`), and the executed step-1 "
               "output `Blocks.mxF` is (1/m) Σ_j f1v (`Blocks.mt_exec_f1`, by the adjoint identity f = (1/n) ⟨W_downᵀ "
               "1/√(m N df), ĝ⟩). Hence, with the hypotheses of `block_moe_train_step` and N ≥ 1, the EXECUTED step-1 output "
               "converges in probability to E f1v(μ*, blockZ) (`Blocks.moe_train_exec_f1`) and the fraction of groups "
               "whose executed trained logits put e0 in the top k converges (`Blocks.moe_train_exec_sel`). The executed "
               "backward is the gradient a.s.: `block_moe_train_grad`."),
    terms=(),
    lean_identity="""
∀ (ds df N kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ) (hr_input_width : 0 < ds),
  (∀ (m : ℕ) (Wd : Blocks.DIdx (Blocks.mtSpec ds df N hr_input_width) m → ℝ), ∀ (hr_at_least_one_term : 0 < m),
    (∀ (j : Fin m) (e : Fin N),
      Blocks.mxR (Blocks.mtX hr_input_width Wd) (Blocks.mxStep kk η ys act act' (Blocks.mtX hr_input_width Wd) (Blocks.mtW0 hr_input_width Wd))
          (finProdFinEquiv (j, e))
        = Blocks.r1v df N kk η ys act (Blocks.joint (Blocks.mtMom df N kk act m (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m Wd 4))
            (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m Wd 4 j)) e) ∧
    (∀ (hr_at_least_one_term : 0 < N * df), Blocks.mxF kk act (Blocks.mtX hr_input_width Wd) (Blocks.mxStep kk η ys act act' (Blocks.mtX hr_input_width Wd) (Blocks.mtW0 hr_input_width Wd))
        = (∑ j, Blocks.f1v (ds := ds) df N kk η ys act act' (Blocks.joint (Blocks.mtMom df N kk act m (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m Wd 4))
            (Blocks.bvars (Blocks.mtSpec ds df N hr_input_width) m Wd 4 j))) / m)) ∧
  (∀ (hr_at_least_one_term : 0 < df), ∀ (hr_at_least_one_term : 0 < N), ∀ (Ca Cd : ℝ), 0 ≤ Ca → (∀ x y, |act x - act y| ≤ Ca * |x - y|) →
    MeasureTheory.volume {x : ℝ | act x = 0} = 0 → 0 ≤ Cd → (∀ x y, |act' x - act' y| ≤ Cd * |x - y|) →
    Programs.CvP (Blocks.denseLaw (Blocks.mtSpec ds df N hr_input_width)) (fun m W => Blocks.mxF kk act (Blocks.mtX hr_input_width W) (Blocks.mxStep kk η ys act act' (Blocks.mtX hr_input_width W) (Blocks.mtW0 hr_input_width W)))
      (∫ ξ, Blocks.f1v (ds := ds) df N kk η ys act act' (Blocks.joint (Blocks.mtMomLim hr_input_width df N kk act) (Blocks.blockZ (Blocks.mtSpec ds df N hr_input_width) 4 ξ))
        ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) ∧
    ∀ e0 : Fin N, Programs.CvP (Blocks.denseLaw (Blocks.mtSpec ds df N hr_input_width)) (fun m W => (∑ j, Blocks.selInd kk
        (Blocks.mxRB (Blocks.mtX hr_input_width W) (Blocks.mxStep kk η ys act act' (Blocks.mtX hr_input_width W) (Blocks.mtW0 hr_input_width W)) j) e0) / m)
      (∫ ξ, Blocks.selInd kk (Blocks.r1v df N kk η ys act (Blocks.joint (Blocks.mtMomLim hr_input_width df N kk act)
        (Blocks.blockZ (Blocks.mtSpec ds df N hr_input_width) 4 ξ))) e0 ∂(Programs.stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))))
""",
)

BLOCK_MOE_TRAIN_GRAD = Claim(
    name="block_moe_train_grad",
    used_by=("the executed top-k MoE step of `block_moe_train_exec` is gradient descent on the loss (almost surely), so the "
             "limit is the limit of real SGD, not of a surrogate update"),
    statement=("The executed SGD step of the top-k MoE layer (`Blocks.mxStep`: W − η n `Blocks.mxGrad`, the backward pass "
               "with the selection held fixed) is gradient descent on the loss (f − y*)²/2 (`Blocks.lossM`). Deterministic, "
               "every width, every stream x and weights W: if no two logits of a group tie and act has derivative act' at "
               "every executed pre-activation, then for every direction D in (R, W_up, W_down), d/dt loss(W + t D) at t = 0 "
               "is ⟨mxGrad, D⟩ (`Blocks.mxStep_grad`; the selection is locally constant near a tie-free point, "
               "`Blocks.topSet_eventually`, and the softmax over a fixed set differentiates to `jacN`, "
               "`Blocks.normGate_hasDerivAt`). Almost surely under the dense Gaussian law of `Blocks.mtSpec`, at every width "
               "m > 0, no two step-0 logits of a group tie and no pre-activation is 0 (`Blocks.mt_tie_null`, "
               "`Blocks.mt_preact_null`: each is the zero set of a function affine in one router / W_up entry with slope "
               "∝ x_0, and x_0 ≠ 0 a.s.), so for an activation differentiable away from 0 (ReLU, GELU, SiLU, tanh) the "
               "executed step is gradient descent for almost every initialisation (`Blocks.moe_step_grad_ae`)."),
    terms=(),
    lean_identity="""
(∀ {m ds df N : ℕ} (kk : ℕ) (η ys : ℝ) (act act' : ℝ → ℝ) (x : Fin (m * ds) → ℝ) (W : Blocks.MW m ds df N),
  Blocks.mxStep kk η ys act act' x W
    = ⟨fun a i => W.R a i - η * ((m * ds : ℕ) : ℝ) * (Blocks.mxGrad kk ys act act' x W).R a i,
       fun a i => W.U a i - η * ((m * ds : ℕ) : ℝ) * (Blocks.mxGrad kk ys act act' x W).U a i,
       fun i q => W.W i q - η * ((m * ds : ℕ) : ℝ) * (Blocks.mxGrad kk ys act act' x W).W i q⟩) ∧
(∀ {m ds df N : ℕ} (kk : ℕ) (ys : ℝ) (act act' : ℝ → ℝ) (x : Fin (m * ds) → ℝ) (W D : Blocks.MW m ds df N),
  (∀ j e e', e ≠ e' → Blocks.mxRB x W j e ≠ Blocks.mxRB x W j e') →
  (∀ q, HasDerivAt act (act' (Blocks.mxU x W q)) (Blocks.mxU x W q)) →
  HasDerivAt (fun t => Blocks.lossM kk ys act x (W.line D t)) ((Blocks.mxGrad kk ys act act' x W).dot D) 0) ∧
(∀ {ds df N : ℕ} (hr_input_width : 0 < ds) {m : ℕ} (kk : ℕ) (ys : ℝ) (act act' : ℝ → ℝ), ∀ (hr_at_least_one_term : 0 < m),
  (∀ u, u ≠ 0 → HasDerivAt act (act' u) u) →
  ∀ᵐ W ∂(Blocks.denseLaw (Blocks.mtSpec ds df N hr_input_width) m), ∀ D : Blocks.MW m ds df N,
    HasDerivAt (fun t => Blocks.lossM kk ys act (Blocks.mtX hr_input_width W) ((Blocks.mtW0 hr_input_width W).line D t))
      ((Blocks.mxGrad kk ys act act' (Blocks.mtX hr_input_width W) (Blocks.mtW0 hr_input_width W)).dot D) 0)
""",
)

BLOCK_RECT_ZDOT = Claim(
    name="block_rect_zdot",
    used_by=("`propagation_zdot` (its coherent gain is bounded through these coefficients); the class-level Ż of a rectangular use, generalising `block_class_zdot` and `block_class_zdot_expansion`"),
    statement=("Class-level Ż of a rectangular use k of ANY block program (`Blocks.Spec`, dimension classes dO, dI of any "
               "ratio; BlockPL, injective labels), in the embedded LIMIT program (not the executed network at finite "
               "width): w is (m dO) x (m dI) with factor 1/√(m dI), and t ranges over the earlier uses of w in the other "
               "orientation. `bZdot`, the Ż term of output channel a, is that of the Gram-Schmidt residual (innovation) of "
               "k's input (earlier same-class uses carry their own Ż): Σ_t c_t(a) D_t(a) over those uses (no "
               "nondegeneracy), c_t(a) the class-filtered Gaussian projection coefficient Σ_b E[ξ_(t; b, a) res_k(b)] / "
               "√(dI w) of the input's Gram-Schmidt residual on the opposite class's Gaussians (`rect_zdot_coef`; "
               "`rect_res_channel`: the embedded residual of (k; a, b) is res_k(b) / √(dI w) for every a). The "
               "class-normalised recursion (`rect_zdot_class`, `rect_class_gs`) writes the same term with one coefficient "
               "set for all outD channels (class directions orthonormal for (1/outD) Σ_a E, class Gaussians standard and "
               "uncorrelated) when the earlier class pivots are nonzero."),
    terms=(),
    lean_identity="""
(∀ {D : ℕ} (S : Blocks.Spec D) (hPL : Blocks.BlockPL S) (hlab : Blocks.LabInj S) {K k : ℕ} (hd_program_index : k < K) (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ),
   Programs.GenX.resStar (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D)) (Blocks.eIdx k (S.chO k a) (S.chI k b))
         (fun i => ξ (Fin.castLE (Blocks.eIdx_lt hd_program_index _ _).le i))
       = Blocks.bRes S K k (S.chI k b) ξ / Real.sqrt (S.dI (S.mat k)))
∧
(∀ {D : ℕ} (S : Blocks.Spec D) (hPL : Blocks.BlockPL S) (hlab : Blocks.LabInj S) {K k : ℕ} (hd_program_index : k < K) (a : Fin (S.outD k)),
   (∀ ξ : Fin (K * (D * D)) → ℝ, Blocks.bZdot S K k (S.chO k a) ξ
       = ∑ t : Fin k, if Blocks.OppUse S t k then Blocks.bZdotC S K k t (S.chO k a) * Blocks.bDir S K (S.chO k a) ξ t else 0) ∧
     ∀ t : ℕ, ∀ (hd_instruction_index : t < k), ∀ (hd_opposite_use : Blocks.OppUse S t k),
       Blocks.bZdotC S K k t (S.chO k a)
         = (∑ b : Fin (S.inD k), Blocks.bProj S K k t (S.chO k a) (S.chI k b)) / Real.sqrt (S.dI (S.mat k)))
∧
(∀ {D : ℕ} (S : Blocks.Spec D) (hPL : Blocks.BlockPL S) (hlab : Blocks.LabInj S) {K k : ℕ} (hd_program_index : k < K) (hpiv : ∀ t < k, Blocks.OppUse S t k → Blocks.cChol S K k t t ≠ 0),
   ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), Blocks.bZdot S K k (S.chO k a) ξ
       = ∑ t : Fin k, if Blocks.OppUse S t k then Blocks.cZdotC S K k t * Blocks.cDir S K k (S.chO k a) ξ t else 0)
∧
(∀ {D : ℕ} (S : Blocks.Spec D) (hPL : Blocks.BlockPL S) (hlab : Blocks.LabInj S) {K k : ℕ} (hd_program_index : k < K),
   (∀ t u : Fin k, ∀ (hd_opposite_use : Blocks.OppUse S t k), ∀ (hd_opposite_use : Blocks.OppUse S u k),
       (∑ a : Fin (S.outD k), ∫ ξ, Blocks.cDir S K k (S.chO k a) ξ t * Blocks.cDir S K k (S.chO k a) ξ u ∂(Programs.stdPi (K * (D * D))))
           / S.outD k = if t = u ∧ Blocks.cChol S K k t t ≠ 0 then 1 else 0) ∧
     (∀ (b : Fin (S.inD k)) (t u : Fin k), ∀ (hd_opposite_use : Blocks.OppUse S t k), ∀ (hd_opposite_use : Blocks.OppUse S u k),
       ∫ ξ, Blocks.cXi S K k (S.chI k b) ξ t * Blocks.cXi S K k (S.chI k b) ξ u ∂(Programs.stdPi (K * (D * D)))
         = if t = u ∧ Blocks.cChol S K k t t ≠ 0 then 1 else 0))
""",
)

BLOCK_RECT_ZDOT_WITNESS = Claim(
    name="block_rect_zdot_witness",
    used_by=("validation that `block_rect_zdot` and `propagation_zdot`'s gain constant are attained (by a forward and a transposed use) and ratio-dependent, not vacuous"),
    statement=("Four block programs satisfying every hypothesis of `block_rect_zdot` and the bounds of `propagation_zdot`. "
               "`rzSpec dO dI` (any dO, dI >= 1, dO ≠ dI allowed): W transposed on the constant 1, then forward on its output; the class "
               "coefficient is 1, the Ż term of every output channel is 1, the residual is wholly built so the gain bound "
               "holds with equality, and the limit of the forward output summed over its dO channels is dO (gradient "
               "independence predicts 0). `prSpec` (dO = 2, profile (1, 2)): channel pivots 1 and 2, class pivot √(5/2), Ż "
               "term of channel a the profile c_a. `pr2Spec`: two correlated opposite uses, class Gram [[5/2, 5/2], "
               "[5/2, 7/2]], Cholesky entries √(5/2), √(5/2), 1, Ż coefficients (cZdotC) √10 and 1, Ż term 2 c_a + g_a, "
               "limit 2 c_a. `rtSpec dO dI`: the transposed twin of `rzSpec` (W forward on 1, then transposed): class pivot 1, "
               "class coefficient and Ż term dO / dI, gain bound with equality at inD / dI = dO / dI, summed limit dO."),
    terms=(),
    lean_identity="""
(∀ (dO dI : ℕ) (hr_block_width : 0 < dO) (hr_input_width : 0 < dI),
   Blocks.BlockPL (Blocks.rzSpec dO dI hr_block_width) ∧ Blocks.BlockMomentFree (Blocks.rzSpec dO dI hr_block_width) ∧ Blocks.LabInj (Blocks.rzSpec dO dI hr_block_width) ∧
     Blocks.cChol (Blocks.rzSpec dO dI hr_block_width) 2 1 0 0 = 1 ∧ (Blocks.rzSpec dO dI hr_block_width).outD 1 = dO ∧ (Blocks.rzSpec dO dI hr_block_width).inD 1 = dI ∧
     Blocks.cZdotC (Blocks.rzSpec dO dI hr_block_width) 2 1 0 = 1 ∧
     (∀ (a : Fin ((Blocks.rzSpec dO dI hr_block_width).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
       Blocks.bZdot (Blocks.rzSpec dO dI hr_block_width) 2 1 ((Blocks.rzSpec dO dI hr_block_width).chO 1 a) ξ = 1) ∧
     ∑ b : Fin ((Blocks.rzSpec dO dI hr_block_width).inD 1), Blocks.bBuilt (Blocks.rzSpec dO dI hr_block_width) 2 1 ((Blocks.rzSpec dO dI hr_block_width).chI 1 b) = dO ∧
     ∑ b : Fin ((Blocks.rzSpec dO dI hr_block_width).inD 1),
       ∫ ξ, Blocks.bRes (Blocks.rzSpec dO dI hr_block_width) 2 1 ((Blocks.rzSpec dO dI hr_block_width).chI 1 b) ξ ^ 2 ∂(Programs.stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
     (∑ a : Fin ((Blocks.rzSpec dO dI hr_block_width).outD 1), ∫ ξ, Blocks.bZdot (Blocks.rzSpec dO dI hr_block_width) 2 1 ((Blocks.rzSpec dO dI hr_block_width).chO 1 a) ξ ^ 2
         ∂(Programs.stdPi (2 * ((dO + dI) * (dO + dI))))) / dO
       = (dI : ℝ) / dI * ((dI : ℝ) / dO)
         * ((∑ b : Fin ((Blocks.rzSpec dO dI hr_block_width).inD 1), Blocks.bBuilt (Blocks.rzSpec dO dI hr_block_width) 2 1 ((Blocks.rzSpec dO dI hr_block_width).chI 1 b)) / dI) ∧
     Blocks.blockLimit (Blocks.rzSpec dO dI hr_block_width) 2
       (fun r => ∑ a : Fin ((Blocks.rzSpec dO dI hr_block_width).outD 1), r 1 ((Blocks.rzSpec dO dI hr_block_width).chO 1 a)) = dO)
∧
(∀ (dI : ℕ) (hr_input_width : 0 < dI),
   Blocks.BlockPL (Blocks.prSpec dI) ∧ Blocks.BlockMomentFree (Blocks.prSpec dI) ∧ Blocks.LabInj (Blocks.prSpec dI) ∧ (Blocks.prSpec dI).outD 1 = 2 ∧
     (∀ (a : Fin ((Blocks.prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
       Blocks.bInp (Blocks.prSpec dI) 2 0 ((Blocks.prSpec dI).chO 1 a) ξ = Blocks.prc a) ∧
     Blocks.bChol (Blocks.prSpec dI) 2 ⟨0, by omega⟩ 0 0 = 1 ∧ Blocks.bChol (Blocks.prSpec dI) 2 ⟨1, by omega⟩ 0 0 = 2 ∧
     Blocks.cChol (Blocks.prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) ∧ Blocks.cZdotC (Blocks.prSpec dI) 2 1 0 = Real.sqrt (5 / 2) ∧
     (∀ (a : Fin ((Blocks.prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
       Blocks.bZdot (Blocks.prSpec dI) 2 1 ((Blocks.prSpec dI).chO 1 a) ξ = Blocks.prc a) ∧
     ∀ a : Fin ((Blocks.prSpec dI).outD 1), Blocks.blockLimit (Blocks.prSpec dI) 2 (fun r => r 1 ((Blocks.prSpec dI).chO 1 a)) = Blocks.prc a)
∧
(∀ (dI : ℕ) (hr_input_width : 0 < dI),
   Blocks.BlockPL (Blocks.pr2Spec dI) ∧ Blocks.BlockMomentFree (Blocks.pr2Spec dI) ∧ Blocks.LabInj (Blocks.pr2Spec dI) ∧ (Blocks.pr2Spec dI).outD 3 = 2 ∧
     Blocks.cChol (Blocks.pr2Spec dI) 4 3 1 1 = Real.sqrt (5 / 2) ∧ Blocks.cChol (Blocks.pr2Spec dI) 4 3 2 1 = Real.sqrt (5 / 2) ∧
     Blocks.cChol (Blocks.pr2Spec dI) 4 3 2 2 = 1 ∧ Blocks.cZdotC (Blocks.pr2Spec dI) 4 3 1 = Real.sqrt 10 ∧ Blocks.cZdotC (Blocks.pr2Spec dI) 4 3 2 = 1 ∧
     (∀ (a : Fin ((Blocks.pr2Spec dI).outD 3)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ),
       Blocks.bZdot (Blocks.pr2Spec dI) 4 3 ((Blocks.pr2Spec dI).chO 3 a) ξ
         = Blocks.bInp (Blocks.pr2Spec dI) 4 1 ((Blocks.pr2Spec dI).chO 3 a) ξ + Blocks.bInp (Blocks.pr2Spec dI) 4 2 ((Blocks.pr2Spec dI).chO 3 a) ξ) ∧
     ∀ a : Fin ((Blocks.pr2Spec dI).outD 3),
       Blocks.blockLimit (Blocks.pr2Spec dI) 4 (fun r => r 3 ((Blocks.pr2Spec dI).chO 3 a)) = 2 * Blocks.prc a)
∧
(∀ (dO dI : ℕ) (hr_block_width : 0 < dO) (hr_input_width : 0 < dI),
   Blocks.BlockPL (Blocks.rtSpec dO dI hr_block_width) ∧ Blocks.BlockMomentFree (Blocks.rtSpec dO dI hr_block_width) ∧ Blocks.LabInj (Blocks.rtSpec dO dI hr_block_width) ∧
     Blocks.cChol (Blocks.rtSpec dO dI hr_block_width) 2 1 0 0 = 1 ∧ (Blocks.rtSpec dO dI hr_block_width).outD 1 = dI ∧ (Blocks.rtSpec dO dI hr_block_width).inD 1 = dO ∧
     Blocks.cZdotC (Blocks.rtSpec dO dI hr_block_width) 2 1 0 = (dO : ℝ) / dI ∧
     (∀ (a : Fin ((Blocks.rtSpec dO dI hr_block_width).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
       Blocks.bZdot (Blocks.rtSpec dO dI hr_block_width) 2 1 ((Blocks.rtSpec dO dI hr_block_width).chO 1 a) ξ = (dO : ℝ) / dI) ∧
     ∑ b : Fin ((Blocks.rtSpec dO dI hr_block_width).inD 1), Blocks.bBuilt (Blocks.rtSpec dO dI hr_block_width) 2 1 ((Blocks.rtSpec dO dI hr_block_width).chI 1 b) = dO ∧
     ∑ b : Fin ((Blocks.rtSpec dO dI hr_block_width).inD 1),
       ∫ ξ, Blocks.bRes (Blocks.rtSpec dO dI hr_block_width) 2 1 ((Blocks.rtSpec dO dI hr_block_width).chI 1 b) ξ ^ 2 ∂(Programs.stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
     (∑ a : Fin ((Blocks.rtSpec dO dI hr_block_width).outD 1), ∫ ξ, Blocks.bZdot (Blocks.rtSpec dO dI hr_block_width) 2 1 ((Blocks.rtSpec dO dI hr_block_width).chO 1 a) ξ ^ 2
         ∂(Programs.stdPi (2 * ((dO + dI) * (dO + dI))))) / dI
       = (dO : ℝ) / dI * ((dO : ℝ) / dI)
         * ((∑ b : Fin ((Blocks.rtSpec dO dI hr_block_width).inD 1), Blocks.bBuilt (Blocks.rtSpec dO dI hr_block_width) 2 1 ((Blocks.rtSpec dO dI hr_block_width).chI 1 b)) / dO) ∧
     Blocks.blockLimit (Blocks.rtSpec dO dI hr_block_width) 2
       (fun r => ∑ a : Fin ((Blocks.rtSpec dO dI hr_block_width).outD 1), r 1 ((Blocks.rtSpec dO dI hr_block_width).chO 1 a)) = dO)
""",
)

BLOCK_RAY_WITNESS = Claim(
    name="block_ray_witness",
    used_by=("validation, on two witness programs, that the class-level coefficient is also the limit at inexact and irrational size ratios (not a general transfer: `block_ray_transfer`)"),
    statement=("Two witnesses for any sizes with proportional growth (n_O / n_I -> ρ ∈ (0, ∞), irrational ρ included; rays where fans grow at different rates are not covered), with no block structure assumed. (1) `rect_ray_witness`: U an n_O x n_I matrix of iid N(0, 1), used forward on 1 and transposed on act(U 1/√n_I) (act Lipschitz), both with factor 1/√n_I. Exactly, the mean of the transposed output over its n_I coordinates is (n_O / n_I) times the mean of act(g1) g1 over g1's n_O coordinates; for any sizes with n_I -> ∞ and n_O / n_I -> ρ > 0 it converges in probability to ρ E[ξ act(ξ)]. (2) `class_ray_witness` (`rayP`: W, n_0 x n_1, forward on 1 then transposed on its output): exactly, the class-1 mean of vector 1 is (n_0 / n_1) times the class-0 mean square of vector 0, and for any sizes with n_c(N) / N -> ρ_c > 0 it converges in probability to ρ_0 / ρ_1, nonzero and ratio-dependent."),
    terms=(),
    lean_identity="""
(∀ (nO nI : ℕ → ℕ) (ρ : ℝ) (hρ : 0 < ρ) (hI : Filter.Tendsto nI Filter.atTop Filter.atTop) (hr : Filter.Tendsto (fun n => (nO n : ℝ) / nI n) Filter.atTop (nhds ρ)) (act : ℝ → ℝ) (Ca : ℝ) (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|),
   (∀ n (U : Fin (nO n) → Fin (nI n) → ℝ),
       (∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
           (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
         = (nO n : ℝ) / nI n * ((∑ i, act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)
             * Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i) / nO n)) ∧
     ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun n => Limits.weightLaw (nO n) (nI n)
       {U | ε ≤ |(∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
           (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
         - ρ * ∫ x, act x * x ∂(gaussianReal 0 1)|}) Filter.atTop (nhds 0))
∧
(∀ (n : ℕ → Fin Blocks.rayP.C → ℕ) (ρ : Fin Blocks.rayP.C → ℝ) (hρ : ∀ c, 0 < ρ c) (hn : ∀ c, Filter.Tendsto (fun N => (n N c : ℝ) / N) Filter.atTop (nhds (ρ c))),
   (∀ N (W : Blocks.CIdx Blocks.rayP (n N) → ℝ), Blocks.cAvg Blocks.rayP (n N) W 2 1 (fun r => r 1)
       = (n N 0 : ℝ) / n N 1 * ((∑ i : Fin (n N 0), Blocks.cvars Blocks.rayP (n N) W 2 0 i ^ 2) / n N 0)) ∧
     ∀ (ε : ℝ) (hd_positive_tolerance : 0 < ε), Filter.Tendsto (fun N => Blocks.cLaw Blocks.rayP (n N)
       {W | ε ≤ |Blocks.cAvg Blocks.rayP (n N) W 2 1 (fun r => r 1) - ρ 0 / ρ 1|}) Filter.atTop (nhds 0))
""",
)

BLOCK_RAY_TRANSFER = Claim(
    name="block_ray_transfer",
    used_by=("the block limits describe class-size programs: (1) rational limit ratios with inexact sizes, (2) real ratios for bounded Lipschitz nonlinearities and test functions, (3) the limit object of (1) for the `block_ray_witness` program"),
    statement=("Transfer of the block limit to dimension-class programs (`Blocks.CSpec`: classes of sizes n_c, matrices dense n_(rowC) x n_(colC) iid N(0, 1)). (1) `class_ray_transfer`: with Lipschitz nonlinearities and class sizes n_c(N) = d_c m(N) + o(m(N)), m(N) -> ∞, the class-c average of any pseudo-Lipschitz (degree 1) test function converges in probability to the limit of the block program of exact sizes d_c m (`toBlock`). (2) `class_ray_transfer_real`: for bounded Lipschitz nonlinearities and test functions and any real ratios n_c(N) / N -> ρ_c > 0 the class average converges in probability to a deterministic L, and L is the limit of the block limits of every rational approximation d_c(j) / q(j) -> ρ_c. (3) `class_ray_witness_block`: the block program of `rayP` (`block_ray_witness`) at exact sizes d has the class-1 limit d_0 / d_1, the limit object of (1) for that witness. Programs with an unbounded nonlinearity are covered by (1) at rational ratios only. The nonzero instances on irrational ratios are the witnesses of `block_ray_witness` (unbounded test functions and transposed outputs), outside (2)'s bounded hypotheses; a bounded nonzero witness of (2) is open."),
    terms=(),
    lean_identity="""
(∀ (P : Blocks.CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hr_at_least_one_term : 0 < D) (hd_block_padding : ∀ c, d c ≤ D) (hr_block_width : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (n : ℕ → Fin P.C → ℕ) (m : ℕ → ℕ) (hm : Filter.Tendsto m Filter.atTop Filter.atTop) (hn : ∀ c, Filter.Tendsto (fun N => ((n N c : ℝ) - d c * m N) / m N) Filter.atTop (nhds 0)) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : Limits.PseudoLipschitz f L 1) (ε : ℝ) (hd_positive_tolerance : 0 < ε),
   Filter.Tendsto (fun N => Blocks.cLaw P (n N)
       {W | ε ≤ |Blocks.cAvg P (n N) W K c f - Blocks.blockLimit (Blocks.toBlock P d hr_at_least_one_term hd_block_padding) K (Blocks.classTest P d hd_block_padding c f)|})
       Filter.atTop (nhds 0))
∧
(∀ (P : Blocks.CSpec) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k)) (hφb : ∀ k, ∃ B : ℝ, ∀ u, |P.φ k u| ≤ B) (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hρ : ∀ c, 0 < ρ c) (hn : ∀ c, Filter.Tendsto (fun N => (n N c : ℝ) / N) Filter.atTop (nhds (ρ c))) (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (hfb : ∃ B : ℝ, ∀ u, |f u| ≤ B),
   ∃ L : ℝ, (∀ ε : ℝ, 0 < ε →
         Filter.Tendsto (fun N => Blocks.cLaw P (n N) {W | ε ≤ |Blocks.cAvg P (n N) W K c f - L|}) Filter.atTop (nhds 0)) ∧
       ∀ (D : ℕ → ℕ) (d : ℕ → Fin P.C → ℕ) (q : ℕ → ℕ) (hD : ∀ j, 0 < D j) (hdD : ∀ j c, d j c ≤ D j),
         (∀ c, Filter.Tendsto (fun j => (d j c : ℝ) / q j) Filter.atTop (nhds (ρ c))) →
         Filter.Tendsto (fun j => Blocks.blockLimit (Blocks.toBlock P (d j) (hD j) (hdD j)) K (Blocks.classTest P (d j) (hdD j) c f))
           Filter.atTop (nhds L))
∧
(∀ (d : Fin Blocks.rayP.C → ℕ) (hr_block_width : ∀ c, 0 < d c) {D : ℕ} (hr_at_least_one_term : 0 < D) (hd_block_padding : ∀ c, d c ≤ D),
   Blocks.blockLimit (Blocks.toBlock Blocks.rayP d hr_at_least_one_term hd_block_padding) 2 (Blocks.classTest Blocks.rayP d hd_block_padding 1 (fun r : Fin 2 → ℝ => r 1)) = (d 0 : ℝ) / d 1)
""",
)

CLAIMS: tuple[Claim, ...] = (BLOCK_EMBEDDING_EXACT, BLOCK_RESAMPLE_LAW, BLOCK_MASTER_THEOREM, BLOCK_MOMENTS,
                             BLOCK_MASTER_FREE, BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO, BLOCK_ATTENTION_HEADS,
                             BLOCK_MOE_EXPERTS, BLOCK_ATTENTION_WITNESS, BLOCK_MQA,
                             BLOCK_ATTENTION_BACKWARD, BLOCK_ZDOT_STEIN, BLOCK_TRAIN_EXEC, BLOCK_TRAIN_LIMIT, BLOCK_TRAIN_ALL_ONE, BLOCK_TRAIN_GRAD, BLOCK_TRAIN_WITNESS,
                             BLOCK_MOE_GROUP, BLOCK_MOE_NORM, BLOCK_CLASS_ZDOT, BLOCK_CLASS_ZDOT_EXPANSION, BLOCK_GQA_WITNESS, BLOCK_GQA_GROUPS, BLOCK_MQA_KEY_GROUPS, BLOCK_RANDOM_STREAM,
                             BLOCK_RANDOM_STREAM_GENERAL, BLOCK_RANDOM_KERNEL, BLOCK_RANDOM_OUT,
                             BLOCK_MASTER_PIECEWISE, BLOCK_SINGLE_USE, BLOCK_TOPK_GATES, BLOCK_MOE_TOPK,
                             BLOCK_MOE_TOPK_WITNESS, BLOCK_MOE_SHARED_ROUTER, BLOCK_MOE_EXPERT_WITNESS,
                             BLOCK_MASTER_STAT_PIECEWISE, BLOCK_MOE_TRAIN_STEP, BLOCK_MOE_TRAIN_EXEC,
                             BLOCK_MOE_TRAIN_GRAD, BLOCK_RECT_ZDOT, BLOCK_RECT_ZDOT_WITNESS, BLOCK_RAY_WITNESS,
                             BLOCK_RAY_TRANSFER)

# further Lean theorems (the lemmas the claims are built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Blocks.emb_eq_dense", "Blocks.momF_asm", "Blocks.contract_channels", "Blocks.restrictW_law",
    "Blocks.kap_injective", "Blocks.pi_map_comp_inj", "Blocks.jointPL_eφ", "Blocks.jointPL_eψ", "Blocks.pl_test",
    "Blocks.pl_comp_lin", "Blocks.measurable_bvars", "Blocks.dense_event", "Blocks.denseLaw_map_wblk",
    "Programs.CvP.unique", "Blocks.plx_headOut", "Blocks.headOut_eq", "Blocks.plx_rdc",
    "Blocks.plx_attnIn", "Blocks.PLx.comp_lip", "Blocks.PLx.mul", "Blocks.PLx.add",
    "Blocks.attnRows_law", "Blocks.attnWit_cvp", "Blocks.attnWit_blockLimit", "Blocks.attnW_R0",
    "Blocks.attnTest_integral_pos", "Blocks.plx_attnTest", "Blocks.cond_lln", "Blocks.mqaKrows_law",
    "Blocks.mqaK_eq", "Blocks.mqa_cvp", "Blocks.plx_headDS", "Blocks.plx_headDQ", "Blocks.plx_headDK",
    "Blocks.plx_headDV", "Blocks.plx_dqIn", "Blocks.block_master_stat", "Blocks.momSeq_bcvp", "Blocks.plx_state",
    "Blocks.plx_trPsi", "Blocks.twRows_law", "Blocks.twit_blockLimit", "Blocks.twStat_at", "Blocks.map_sel_sum_var", "Blocks.condMean_pos", "Blocks.mqaLaw_lim_set",
    "Blocks.cond_gauss", "Blocks.rs_joint_law", "Blocks.rs_block_limit", "Blocks.gram_cvp", "Blocks.map_orth_family",
    "Blocks.pi_map_inj", "Blocks.int_pair", "Blocks.hq_not_ae_const", "Blocks.hq_sq_gt", "Blocks.mqaG_keys_law", "Blocks.group_bound",
    "Blocks.class_adjoint", "Blocks.class_zdot_limit", "Blocks.ea_blockLimit_zRight", "Blocks.eaRows_law", "Blocks.stdG_coord_mul",
    "Blocks.train_limit", "Blocks.exec_state", "Blocks.exec_moments", "Blocks.eF_eq", "Blocks.lin_step", "Blocks.eU_step",
    "Blocks.headDQ_smul", "Blocks.ts_row_x", "Blocks.ts_row_proj", "Blocks.ts_row_u", "Blocks.train_exec_limit",
    "Programs.integral_odd_zero", "Blocks.twMom1_f0", "Blocks.twAttnStat_at", "Blocks.twit_attn_positive",
    "Blocks.twit_value_positive", "Blocks.train_all_program_limit", "Blocks.all_exec_state", "Blocks.all_exec_moments",
    "Blocks.aBX_eq", "Blocks.aQ_step", "Blocks.aU_step", "Blocks.aX_step", "Blocks.aRo_step", "Blocks.headDQ_unit",
    "Blocks.headDK_decomp", "Blocks.headDV_decomp", "Blocks.allSpec_blockPL", "Blocks.ar_Z", "Blocks.ar_B",
    "Blocks.head_hasDerivAt", "Blocks.head_adj", "Blocks.adjointA", "Blocks.adjointE",
    "Blocks.rows_gauss", "Blocks.map_rows_eq", "Blocks.gram_chol", "Blocks.integral_mulVec_stdG", "Blocks.gaussInt_tendsto",
    "Blocks.cond_rows", "Blocks.cond_rows_limit", "Blocks.gramX_cvp", "Blocks.cholX_cvp", "Blocks.chol_idG",
    "Rate.CvI.comp_pi_within", "Programs.CvP.nonneg", "Blocks.rg_joint_law", "Blocks.rg_rows",
    "Blocks.rg_qkv", "Blocks.rg_block_integral", "Blocks.rg_block_limit", "Blocks.rg_block_limit_gauss",
    "Blocks.rg_kernel_limit", "Blocks.rg_y", "Blocks.oF_maskO", "Blocks.ro_joint_law", "Blocks.ro_rows",
    "Blocks.condX_oFX", "Blocks.ro_block_integral", "Blocks.gramO_cvp", "Blocks.Ko_posSemidef", "Blocks.kronK_posSemidef",
    "Blocks.rg_out_limit", "Blocks.int_pair_sel", "Blocks.gqaG_witness", "Blocks.plx_gqHead",
    "Blocks.block_master_pw", "Blocks.kinksOK_of_block", "Programs.GenX.NonSmooth.kink_lift", "Blocks.asmMap_ptAt",
    "Blocks.pwFun_eE", "Blocks.pwFun_eEψ", "Blocks.eval_psubst", "Blocks.noKink_psubst", "Blocks.zG_singleUse",
    "Blocks.singleUse_rankStable", "Blocks.diag_noTie", "Blocks.bell_embed", "Blocks.bell_router",
    "Blocks.gateMix_sel", "Blocks.chiA_ind", "Blocks.normGate_lip", "Blocks.log_sigm_lip", "Blocks.moeTop_kinks",
    "Blocks.moeTop_noTie", "Blocks.moe_topk_limit", "Blocks.moe_topk_limit_pl", "Blocks.moeTop_sel_strict",
    "Blocks.moe_topk_witness", "Blocks.sr_cond_limit", "Blocks.sr_condMean_not_ae_const",
    "Blocks.sr_no_deterministic_limit", "Blocks.continuousAt_srCond", "Blocks.eq_of_ae_const_continuousAt",
    "Blocks.moe_bell_out_pos", "Blocks.moe_expert_witness", "Blocks.block_master_stat_pw", "Blocks.dense_rows_law",
    "Blocks.mt_r1_noTie", "Blocks.mt_r0_noTie", "Blocks.moe_train_f1_limit", "Blocks.moe_train_sel_limit",
    "Blocks.mt_exec_r1", "Blocks.mt_exec_u1", "Blocks.mt_exec_a1", "Blocks.mt_exec_f1", "Blocks.moe_train_exec_f1",
    "Blocks.moe_train_exec_sel", "Blocks.mx_r1", "Blocks.mx_u1", "Blocks.mx_a1", "Blocks.mx_f",
    "Blocks.topSet_eventually", "Blocks.normGate_hasDerivAt", "Blocks.adjointM", "Blocks.mxStep_grad",
    "Programs.GenX.NonSmooth.pi_null_of_sections", "Blocks.mt_tie_null", "Blocks.mt_preact_null", "Blocks.moe_step_grad_ae",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
