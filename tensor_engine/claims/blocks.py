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

from .core import Claim

AREA = "Blocks"
LEAN_IMPORTS = ("TensorEngine.Proofs.Blocks.Witness",)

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
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockMeas S → ∀ m K : ℕ,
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
               "NOT jointly Gaussian when a Ż coefficient is nonzero. Block test functions couple the channels "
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
  ∀ (ε : ℝ), 0 < ε →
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
  ∀ {b : ℕ}, b ≤ K → ∀ (ε : ℝ), 0 < ε →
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
  ∀ (ε : ℝ), 0 < ε →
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
  (Blocks.JointMeas φ → Blocks.JointMeas ψ → ∀ n k : ℕ,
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
               "unique, `Blocks.prob_limit_unique`): `blockLimit (expSpec d) 2 expTest = d`, while the "
               "gradient-independence prediction (a fresh matrix for the transposed use) is 0. For d = 1 this is the "
               "square value (Programs `gia_fails_example`: b* = σ); the Ż coefficient of a rectangular matrix "
               "scales with n_out / n_in. Nondegenerate: nonzero limit, d ≠ 1 allowed, rate explicit."),
    terms=(),
    lean_identity="""
∀ (d : ℕ) (hd : 0 < d),
  Blocks.BlockPL (Blocks.expSpec d hd) ∧ Blocks.BlockMomentFree (Blocks.expSpec d hd) ∧
  (∀ (m : ℕ), 0 < m → ∀ Wd : Blocks.DIdx (Blocks.expSpec d hd) m → ℝ,
    (∑ j, Blocks.expTest d hd (Blocks.bvars (Blocks.expSpec d hd) m Wd 2 j)) / m
      = (d : ℝ) * Ops.meanSquare (m * d) (Blocks.expG1 d m hd Wd)) ∧
  (∀ (m : ℕ), 0 < m →
    ∫ Wd, (Ops.meanSquare (m * d) (Blocks.expG1 d m hd Wd) - 1) ^ 2 ∂(Blocks.denseLaw (Blocks.expSpec d hd) m)
      = 2 / ((m : ℝ) * d)) ∧
  (∀ (ε : ℝ), 0 < ε → Filter.Tendsto (fun m => Blocks.denseLaw (Blocks.expSpec d hd) m
      {Wd | ε ≤ |(∑ j, Blocks.expTest d hd (Blocks.bvars (Blocks.expSpec d hd) m Wd 2 j)) / m - d|})
    Filter.atTop (nhds 0)) ∧
  Blocks.blockLimit (Blocks.expSpec d hd) 2 (Blocks.expTest d hd) = d
""",
)

CLAIMS: tuple[Claim, ...] = (BLOCK_EMBEDDING_EXACT, BLOCK_RESAMPLE_LAW, BLOCK_MASTER_THEOREM, BLOCK_MOMENTS,
                             BLOCK_MASTER_FREE, BLOCK_SQUARE_CASE, BLOCK_ZDOT_RATIO)

# further Lean theorems (the lemmas the claims are built from) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = (
    "Blocks.emb_eq_dense", "Blocks.momF_asm", "Blocks.contract_channels", "Blocks.restrictW_law",
    "Blocks.kap_injective", "Blocks.pi_map_comp_inj", "Blocks.jointPL_eφ", "Blocks.jointPL_eψ", "Blocks.pl_test",
    "Blocks.pl_comp_lin", "Blocks.measurable_bvars", "Blocks.dense_event", "Blocks.denseLaw_map_wblk",
    "Blocks.prob_limit_unique",
)

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
