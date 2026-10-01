"""Optimizer calculus (`tensor_engine/calculus.py`): each transform's entry scale and where its damping sits.

Every claim here is about the *mathematical* transform (plain Mathlib matrices, sums, square roots, the
continuous functional calculus), not about an executable Lean op: the transforms are executed by
`torch_optim.py` / `torch_precond.py`, and the Newton-Schulz iteration behind Muon belongs to the Updates area.
Where a claim restates an executed recursion (Adam's moments, Lion's momentum, SGD momentum) the recursion is
the one of the executed code (zero-initialised EMAs, bias correction by 1 - beta^t).

Notation: a gradient block G has fan_out rows and fan_in columns, entries of scale N^g. The engine's exponent
rules read each claim through `Claim.exponent` (see `tensor_engine/calculus.py`).

Lean: statements generated into `formal/TensorEngine/Generated/Calculus.lean`; proofs in
`formal/TensorEngine/Proofs/Calculus.lean`."""
from __future__ import annotations

from fractions import Fraction

from .core import F, Claim, PROBABILITY  # noqa: F401

AREA = "Calculus"

# Hypotheses and recursions shared by the statements about Adam's moments (executed in
# `torch_optim.EngineOptimizer._direction` / `torch_precond.chain_direction`): zero-initialised EMAs
# m_t = b1 m + (1 - b1) g, v_t = b2 v + (1 - b2) g^2, step m_t / (1 - b1^t) / (sqrt(v_t / (1 - b2^t)) + eps).
_ADAM_BETAS = "0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1"


def _adam_moments(g: str, m: str, v: str) -> str:
    return (f"{m} 0 = 0 → {v} 0 = 0 → (∀ t, {m} (t + 1) = b1 * {m} t + (1 - b1) * {g} t) → "
            f"(∀ t, {v} (t + 1) = b2 * {v} t + (1 - b2) * {g} t ^ 2)")


# ------------------------------------------------------------------------------------------------ Frobenius

RANK_ONE_FROBENIUS = Claim(
    name="rank_one_frobenius",
    used_by=("calculus.Orthogonal.eps (the quantity Muon's damping is added to, ||G||_F), calculus.Kronecker._lam "
             "(lambda = ||G||_F^2), calculus.Grafted.eps (||Q2(G)||_F)"),
    statement=("A rank-one block G = a b^T (a gradient delta x^T of one example), a in R^m with RMS alpha and "
               "b in R^n with RMS beta, has entries of RMS alpha*beta and squared Frobenius norm "
               "||G||_F^2 = sum_ij (a_i b_j)^2 = m n (alpha beta)^2 (exact). With m = N^fan_out, n = N^fan_in "
               "and entry scale N^entry: ||G||_F = N^(entry + (fan_in + fan_out)/2). Statement about the "
               "mathematical matrix a b^T (Mathlib `Matrix.vecMulVec`), not an executable op; the engine's "
               "assumption that the gradient is rank-one-like is a hypothesis of the rule, not of this identity."),
    terms=((("entry", F(1)), ("fan_in", F(1, 2)), ("fan_out", F(1, 2))),),
    lean_identity="""
∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ) (α β : ℝ),
  ∑ i, a i ^ 2 = m * α ^ 2 → ∑ j, b j ^ 2 = n * β ^ 2 →
  ∑ i, ∑ j, (Matrix.vecMulVec a b i j) ^ 2 = m * n * (α * β) ^ 2
""",
    lean_scaling="""
∀ (N g fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ fo * N ^ fi * (N ^ g) ^ 2)
    = N ^ ({c0_entry} * g + {c0_fan_in} * fi + {c0_fan_out} * fo)
""",
)

# ------------------------------------------------------------------------------------------------ Orthogonal

SPECTRAL_ENTRY_SCALE = Claim(
    name="spectral_entry_scale",
    used_by=("calculus.Orthogonal.entry (Muon: U V^T, singular values 1, rank r = min(R, fan_in, fan_out) with R the "
             "rank of the orthogonalised gradient: 'full' R >= every fan, 'one' R = 1, or a Mono), "
             "calculus.Kronecker.entry (full rank: singular values s^(1-2e)), calculus.Rotated.entry "
             "(two-sided SOAP, full rank: U V^T)"),
    statement=("A matrix Q = U diag(sigma) V^T with U (m x r) and V (n x r) having orthonormal columns "
               "(U^T U = V^T V = 1) has ||Q||_F^2 = sum_k sigma_k^2 (exact); for equal singular values s it is "
               "r s^2, so the RMS of the m n entries is s sqrt(r / (m n)). Muon's Q = U V^T has s = 1; the "
               "'flat' assumption of the rule is that the entries are all of this RMS scale (the identity "
               "fixes only the RMS). With m = N^fan_out, n = N^fan_in, r = N^rank and s = N^sing the entry "
               "exponent is sing + (rank - fan_in - fan_out)/2: for r = min(fan_in, fan_out) this is "
               "sing - max(fan_in, fan_out)/2, for r = 1 it is sing - (fan_in + fan_out)/2. For r = min(R, "
               "min(fan_in, fan_out)) the entry N^((r - fan_in - fan_out)/2) is increasing in r, so it is the min of "
               "this reading at rank = R and at rank = min(fan_in, fan_out): the rule applies the claim to each and "
               "takes the min (one power law when R and the fans are ordered on every axis, else an Envelope). About "
               "the mathematical matrix (Mathlib `Matrix`), not an executable op."),
    terms=((("sing", F(1)), ("rank", F(1, 2)), ("fan_in", F(-1, 2)), ("fan_out", F(-1, 2))),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ),
  Matrix.transpose U * U = 1 → Matrix.transpose V * V = 1 →
  (∑ i, ∑ j, (U * Matrix.diagonal σ * Matrix.transpose V) i j ^ 2 = ∑ k, σ k ^ 2) ∧
  (∀ s : ℝ, (∀ k, σ k = s) →
    ∑ i, ∑ j, (U * Matrix.diagonal σ * Matrix.transpose V) i j ^ 2 = r * s ^ 2)
""",
    lean_scaling="""
∀ (N s r fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ r * (N ^ s) ^ 2 / (N ^ fi * N ^ fo))
    = N ^ ({c0_sing} * s + {c0_rank} * r + {c0_fan_in} * fi + {c0_fan_out} * fo)
""",
)

FLAT_SINGULAR_VALUE = Claim(
    name="flat_singular_value",
    used_by="calculus._singular (full-rank block: ||G||_F spread over r = min(b_in, b_out) comparable singular values)",
    statement=("If G = U diag(s, ..., s) V^T with r orthonormal columns in U and V (all r singular values "
               "equal, the 'comparable singular values' assumption), then s = ||G||_F / sqrt(r) (exact; "
               "this is `spectral_entry_scale` read the other way). Exponent: sing = frob - rank/2. The "
               "equal-singular-value hypothesis is an assumption of the rule: the identity says nothing "
               "about a general spectrum. About the mathematical matrix, not an executable op."),
    terms=((("frob", F(1)), ("rank", F(-1, 2))),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : ℝ),
  0 < r → Matrix.transpose U * U = 1 → Matrix.transpose V * V = 1 →
  Real.sqrt ((∑ i, ∑ j, (U * Matrix.diagonal (fun _ : Fin r => s) * Matrix.transpose V) i j ^ 2) / r) = |s|
""",
    lean_scaling="""
∀ (N Fr r : ℝ), 0 < N →
  Real.sqrt ((N ^ Fr) ^ 2 / N ^ r) = N ^ ({c0_frob} * Fr + {c0_rank} * r)
""",
)

# ------------------------------------------------------------------------------------------------ Kronecker

GRAM_EIGENVALUE = Claim(
    name="gram_eigenvalue",
    used_by="calculus.Kronecker._lam, calculus.Kronecker.eps (Shampoo's L = G G^T, R = G^T G have eigenvalues sigma^2)",
    statement=("For G = U diag(sigma) V^T with orthonormal columns in U and V, the Gram matrices act as "
               "(G G^T) U = U diag(sigma^2) and (G^T G) V = V diag(sigma^2) (exact): on the range of G the "
               "eigenvalue of L = G G^T and of R = G^T G is the squared singular value. For a rank-one G = a b^T "
               "the only singular value is ||G||_F = |a||b| (`kronecker_rank_one`). Exponent: eigenvalue = "
               "2 * singular value. About mathematical matrices, not an executable op."),
    terms=((("sing", F(2)),),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ),
  Matrix.transpose U * U = 1 → Matrix.transpose V * V = 1 →
  ((U * Matrix.diagonal σ * Matrix.transpose V) * Matrix.transpose (U * Matrix.diagonal σ * Matrix.transpose V) * U
      = U * Matrix.diagonal (fun k => σ k ^ 2)) ∧
  (Matrix.transpose (U * Matrix.diagonal σ * Matrix.transpose V) * (U * Matrix.diagonal σ * Matrix.transpose V) * V
      = V * Matrix.diagonal (fun k => σ k ^ 2))
""",
    lean_scaling="""
∀ (N s : ℝ), 0 < N → (N ^ s) ^ 2 = N ^ ({c0_sing} * s)
""",
)

KRONECKER_RANK_ONE = Claim(
    name="kronecker_rank_one",
    used_by="calculus.Kronecker.entry (rank one: Q(G) = lambda^-(e_left + e_right) G, lambda = ||G||_F^2)",
    statement=("For a rank-one G = a b^T (a, b nonzero) with lambda = ||G||_F^2 = sum_ij G_ij^2, and ANY "
               "functions f, h of the eigenvalues (the matrix function is Mathlib's continuous functional "
               "calculus `cfc` of the symmetric matrices L = G G^T and R = G^T G, equal to the spectral "
               "function on the spectrum {0, lambda}): f(L) G h(R) = f(lambda) h(lambda) G (exact; "
               "f(0), h(0) drop out because G lives on the eigenvalue-lambda eigenspaces). With "
               "f(x) = (x + eps)^-e_left, h(x) = (x + eps)^-e_right (Shampoo's damped inverse roots, "
               "eps >= 0, executed as `torch_precond._inverse_root`) this gives "
               "Q(G) = (lambda + eps)^-(e_left + e_right) G. Entry exponent (eps = 0): entry - e lambda with "
               "e = e_left + e_right and lambda's exponent as in `gram_eigenvalue` read for the singular "
               "value ||G||_F (the rule passes lam_power = e * lambda's exponent). Matrix powers are "
               "Mathlib's `cfc`, a mathematical transform, not an executable op. The executed Shampoo accumulates "
               "L, R as EMAs of G G^T over steps (`stat_beta`), which is rank one only for one example / step: "
               "that the statistics are rank one is the rule's assumption (Qiu et al.), the identity is about "
               "L = G G^T itself."),
    terms=((("entry", F(1)), ("lam_power", F(-1))),),
    lean_identity="""
∀ (m n : ℕ) (a : Fin m → ℝ) (b : Fin n → ℝ), a ≠ 0 → b ≠ 0 →
  ∀ (G : Matrix (Fin m) (Fin n) ℝ) (lam : ℝ), G = Matrix.vecMulVec a b → lam = ∑ i, ∑ j, G i j ^ 2 →
    (∀ f h : ℝ → ℝ,
      cfc f (G * Matrix.transpose G) * G * cfc h (Matrix.transpose G * G) = (f lam * h lam) • G) ∧
    (∀ ε eL eR : ℝ, 0 ≤ ε →
      cfc (fun x => (x + ε) ^ (-eL)) (G * Matrix.transpose G) * G
          * cfc (fun x => (x + ε) ^ (-eR)) (Matrix.transpose G * G)
        = (lam + ε) ^ (-(eL + eR)) • G)
""",
    lean_scaling="""
∀ (N g ℓ e : ℝ), 0 < N →
  N ^ g * (N ^ ℓ) ^ (-e) = N ^ ({c0_entry} * g + {c0_lam_power} * (e * ℓ))
""",
)

KRONECKER_SINGULAR_MAP = Claim(
    name="kronecker_singular_map",
    used_by="calculus.Kronecker.entry (full rank: Q maps every singular value s to s^(1 - 2e), e = e_left + e_right)",
    statement=("For G = U diag(sigma) V^T with orthonormal columns in U and V and all sigma_k > 0, define the "
               "matrix powers on the range of L = G G^T = U diag(sigma^2) U^T and R = G^T G spectrally: "
               "L^-e_left := U diag((sigma^2)^-e_left) U^T (likewise R). Then L^-e_left G R^-e_right = "
               "U diag(sigma^(1 - 2 e_left - 2 e_right)) V^T (exact): Q maps singular value s to "
               "s^(1-2e). (For rank one this agrees with `kronecker_rank_one` at eps = 0; the spectral "
               "definition here is a definition, not Mathlib's cfc, and damping eps is not included.) "
               "Exponent: s - e * lambda with lambda = 2 s (`gram_eigenvalue`); the rule passes "
               "lam_power = e * lambda's exponent. About mathematical matrices, not an executable op."),
    terms=((("sing", F(1)), ("lam_power", F(-1))),),
    lean_identity="""
∀ (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (σ : Fin r → ℝ) (eL eR : ℝ),
  Matrix.transpose U * U = 1 → Matrix.transpose V * V = 1 → (∀ k, 0 < σ k) →
  (U * Matrix.diagonal (fun k => (σ k ^ 2) ^ (-eL)) * Matrix.transpose U)
      * (U * Matrix.diagonal σ * Matrix.transpose V)
      * (V * Matrix.diagonal (fun k => (σ k ^ 2) ^ (-eR)) * Matrix.transpose V)
    = U * Matrix.diagonal (fun k => σ k ^ (1 - 2 * eL - 2 * eR)) * Matrix.transpose V
""",
    lean_scaling="""
∀ (N s ℓ e : ℝ), 0 < N →
  N ^ s * (N ^ ℓ) ^ (-e) = N ^ ({c0_sing} * s + {c0_lam_power} * (e * ℓ))
""",
)

# ------------------------------------------------------------------------------------------------ Elementwise

ADAM_STEP_BOUND = Claim(
    name="adam_step_bound",
    used_by="calculus.Elementwise.entry (Adam / Adafactor with damping: entries of Q(G) are O(1), exponent 0)",
    statement=("The executed Adam step u_t = (m_t / (1 - b1^t)) / (sqrt(v_t / (1 - b2^t)) + eps) with zero-initialised "
               "EMAs m_t = b1 m + (1 - b1) g, v_t = b2 v + (1 - b2) g^2 (0 <= b1 < 1, 0 < b2 < 1, eps >= 0) "
               "satisfies, for t = n + 1 updates, |u_t| <= (1 - b1)/(1 - b1^t) * sqrt((1 - b2^t)/(1 - b2)) * "
               "sum_{k<t} (b1/sqrt(b2))^k, a number depending on (b1, b2, t) only, not on the gradients "
               "(equality 1 at t = 1; tends to (1 - b1)/sqrt(1 - b2) / (1 - b1/sqrt b2) as t grows if "
               "b1 < sqrt(b2)). So the entry is O(1) whatever the gradient's scale, and it is homogeneous of "
               "degree 0: scaling every gradient by c = N^gamma and eps by c leaves the step unchanged "
               "(scaling reading, entry exponent 0). The bound is an upper bound: it shows the entries are "
               "at most O(1), not that they are of order 1 (a sign-like gradient makes them order 1; the "
               "coherence of Adam's update is a separate matter, see the update-coherence item). It is about "
               "the per-entry recursion; Adafactor's factored second moment is not covered by the bound "
               "(only by the degree-0 homogeneity of the damped ratio)."),
    terms=((("grad", F(0)),),),
    lean_identity=f"""
∀ (b1 b2 ε : ℝ), {_ADAM_BETAS} → 0 ≤ ε →
  ∀ (g m v : ℕ → ℝ), {_adam_moments('g', 'm', 'v')} →
    ∀ n : ℕ,
      |m (n + 1) / (1 - b1 ^ (n + 1))| / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε)
        ≤ (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
            * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k
""",
    lean_scaling=f"""
∀ (b1 b2 ε : ℝ), {_ADAM_BETAS} →
  ∀ (N γ : ℝ), 0 < N →
    ∀ (g m v m' v' : ℕ → ℝ), {_adam_moments('g', 'm', 'v')} →
      {_adam_moments('(fun t => N ^ γ * g t)', "m'", "v'")} →
      ∀ n : ℕ,
        (m' (n + 1) / (1 - b1 ^ (n + 1))) / (Real.sqrt (v' (n + 1) / (1 - b2 ^ (n + 1))) + N ^ γ * ε)
          = N ^ ({{c0_grad}} * γ)
              * ((m (n + 1) / (1 - b1 ^ (n + 1))) / (Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) + ε))
""",
)

SIGN_STEP = Claim(
    name="sign_step",
    used_by="calculus.Elementwise.entry (sign descent / Lion, undamped: entries are exactly +-1 off zero, exponent 0)",
    statement=("sign(x) has absolute value exactly 1 for x != 0 (and 0 at 0), and sign(c x) = sign(x) for c > 0 "
               "(degree-0 homogeneity). Lion's step is sign(b1 m + (1 - b1) g) with the executed momentum "
               "m_{t+1} = b2 m_t + (1 - b2) g_t: the argument is linear in the gradient sequence, so scaling "
               "every gradient by c = N^gamma leaves the step unchanged (entry exponent 0, no damping)."),
    terms=((("grad", F(0)),),),
    lean_identity="""
(∀ x : ℝ, x ≠ 0 → |((SignType.sign x : SignType) : ℝ)| = 1) ∧
(∀ x c : ℝ, 0 < c → SignType.sign (c * x) = SignType.sign x)
""",
    lean_scaling="""
∀ (b1 b2 N γ : ℝ), 0 < N →
  ∀ (g m m' : ℕ → ℝ), m 0 = 0 → m' 0 = 0 →
    (∀ t, m (t + 1) = b2 * m t + (1 - b2) * g t) →
    (∀ t, m' (t + 1) = b2 * m' t + (1 - b2) * (N ^ γ * g t)) →
    ∀ t : ℕ,
      ((SignType.sign (b1 * m' t + (1 - b1) * (N ^ γ * g t)) : SignType) : ℝ)
        = N ^ ({c0_grad} * γ) * ((SignType.sign (b1 * m t + (1 - b1) * g t) : SignType) : ℝ)
""",
)

# ------------------------------------------------------------------------------------------------ Identity

SGD_MOMENTUM = Claim(
    name="sgd_momentum",
    used_by="calculus.Identity.entry (SGD: Q(G) = G, entry g; the update is homogeneous of degree 1 in the gradient)",
    statement=("The executed SGD momentum buffer m_{t+1} = b m_t + g_t (zero-initialised) is the exact weighted "
               "sum m_t = sum_{j<t} b^(t-1-j) g_j, so the update is linear: scaling every gradient by "
               "c = N^gamma scales the update by c (degree 1, entry exponent = gradient exponent, "
               "`noise_powers` e = 1), unlike the normalising transforms (degree 0)."),
    terms=((("grad", F(1)),),),
    lean_identity="""
∀ (b : ℝ) (g m : ℕ → ℝ), m 0 = 0 → (∀ t, m (t + 1) = b * m t + g t) →
  ∀ t : ℕ, m t = ∑ j ∈ Finset.range t, b ^ (t - 1 - j) * g j
""",
    lean_scaling="""
∀ (b N γ : ℝ), 0 < N →
  ∀ (g m m' : ℕ → ℝ), m 0 = 0 → m' 0 = 0 →
    (∀ t, m (t + 1) = b * m t + g t) →
    (∀ t, m' (t + 1) = b * m' t + N ^ γ * g t) →
    ∀ t : ℕ, m' t = N ^ ({c0_grad} * γ) * m t
""",
)

# ------------------------------------------------------------------------------------------------ eps

ADAM_DAMPING = Claim(
    name="adam_damping",
    used_by=("calculus.Elementwise.eps (Adam: eps is added to sqrt(v), exponent = gradient's; Adafactor: added to "
             "v, twice that)"),
    statement=("The quantity Adam's eps is added to, sqrt(v_t/(1 - b2^t)) with the executed zero-initialised "
               "second-moment EMA v_t = b2 v + (1 - b2) g^2, is homogeneous of degree 1 in the gradient "
               "sequence: scaling every gradient by c = N^gamma scales it by c (scaling reading, exponent "
               "= the gradient's). The bias-corrected second moment under the root, v_t/(1 - b2^t), is "
               "homogeneous of degree 2 (exact, the identity; Adafactor adds its eps1 to this quantity, so "
               "`Elementwise.eps` multiplies the exponent by `power` = 2 there; its factored "
               "row/column second moment is also degree 2 but is not executed here, the identity is "
               "for the unfactored one). So eps must be of the same order as the gradient for the damped "
               "ratio to be scale-free (`adam_step_bound`'s scaling reading)."),
    terms=((("grad", F(1)),),),
    lean_identity=f"""
∀ (b2 : ℝ), 0 < b2 → b2 < 1 →
  ∀ (c : ℝ), 0 < c →
    ∀ (g v v' : ℕ → ℝ), v 0 = 0 → v' 0 = 0 →
      (∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) →
      (∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (c * g t) ^ 2) →
      ∀ t : ℕ, v' t / (1 - b2 ^ t) = c ^ 2 * (v t / (1 - b2 ^ t))
""",
    lean_scaling=f"""
∀ (b2 : ℝ), 0 < b2 → b2 < 1 →
  ∀ (N γ : ℝ), 0 < N →
    ∀ (g v v' : ℕ → ℝ), v 0 = 0 → v' 0 = 0 →
      (∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) →
      (∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (N ^ γ * g t) ^ 2) →
      ∀ t : ℕ, Real.sqrt (v' t / (1 - b2 ^ t)) = N ^ ({{c0_grad}} * γ) * Real.sqrt (v t / (1 - b2 ^ t))
""",
)

ORTHOGONAL_DAMPING = Claim(
    name="orthogonal_damping",
    used_by=("calculus.Orthogonal.eps (Muon: x = G / (||G||_F + eps) before Newton-Schulz, `torch_optim.orthogonalise`), "
             "calculus.Grafted.eps (the grafting damping normalises ||Q2(G)||_F)"),
    statement=("The executed Muon input normalisation X = G / (||G||_F + eps) is invariant under "
               "G -> c G, eps -> c eps for c > 0 (entrywise c G_ij / (||c G||_F + c eps) = G_ij / (||G||_F + eps)); "
               "||G||_F = sqrt(sum_ij G_ij^2) is homogeneous of degree 1, so eps tracks the Frobenius norm, "
               "whose exponent for a rank-one G is `rank_one_frobenius`. Scaling reading: if ||G||_F scales by "
               "N^frob and eps by N^(frob), the damped norm ||G||_F + eps scales by N^frob. About the "
               "mathematical normalisation, not an executable op (the executed `orthogonalise` also runs "
               "Newton-Schulz, a separate item)."),
    terms=((("frob", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (G : Fin m → Fin n → ℝ) (c ε : ℝ), 0 < c → 0 ≤ ε →
  ∀ i j, c * G i j / (Real.sqrt (∑ i', ∑ j', (c * G i' j') ^ 2) + c * ε)
    = G i j / (Real.sqrt (∑ i', ∑ j', G i' j' ^ 2) + ε)
""",
    lean_scaling="""
∀ (N Fr x ε₀ : ℝ), 0 < N →
  N ^ Fr * x + N ^ ({c0_frob} * Fr) * ε₀ = N ^ Fr * (x + ε₀)
""",
)

KRONECKER_DAMPING = Claim(
    name="kronecker_damping",
    used_by=("calculus.Kronecker.eps (Shampoo: eps is added to the eigenvalues of L and R, `torch_precond._inverse_root`; "
             "exponent = lambda's)"),
    statement=("Shampoo's damped inverse root of an eigenvalue is f(lambda) = (lambda + eps)^-e. The eigenvalue "
               "lambda = sigma^2 is homogeneous of degree 2 in the gradient (`gram_eigenvalue`), so eps must be "
               "of degree 2 as well: scaling G by c and eps by c^2 gives f_{c^2 eps}(c^2 lambda) = c^-2e "
               "f_eps(lambda) (exact, lambda, eps >= 0, c > 0), i.e. the damped step Q(c G) = c^(1 - 2e) Q(G) "
               "is the undamped one's scaling. Scaling reading: if lambda scales by N^lam and eps by "
               "N^lam, lambda + eps scales by N^lam."),
    terms=((("lam", F(1)),),),
    lean_identity="""
∀ (c lam ε e : ℝ), 0 < c → 0 ≤ lam → 0 ≤ ε →
  (c ^ 2 * lam + c ^ 2 * ε) ^ (-e) = (c ^ 2) ^ (-e) * (lam + ε) ^ (-e)
""",
    lean_scaling="""
∀ (N ℓ x ε₀ : ℝ), 0 < N →
  N ^ ℓ * x + N ^ ({c0_lam} * ℓ) * ε₀ = N ^ ℓ * (x + ε₀)
""",
)

GRAFT_NORM = Claim(
    name="graft_norm",
    used_by="calculus.Grafted.entry (Q1#Q2: the step has the direction of Q2 and the Frobenius norm of Q1)",
    statement=("Grafting rescales the direction B = Q2(G) (nonzero) to the Frobenius norm of A = Q1(G): the step "
               "S = (||A||_F / ||B||_F) B has ||S||_F = ||A||_F exactly. So the RMS of S's entries is the RMS "
               "of A's: with entries of scale N^norm_entry for Q1 the grafted step's entry scale is the same "
               "(`Grafted.entry` = Q1's). This is the Frobenius (RMS-entry) statement; that the spectral "
               "norm, which sets the lr, has the same scale needs the low-stable-rank assumption of the rule "
               "(Qiu et al. B.4), which is not part of this identity. About mathematical matrices, not an "
               "executable op."),
    terms=((("norm_entry", F(1)),),),
    lean_identity="""
∀ (m n : ℕ) (A B : Fin m → Fin n → ℝ), ∑ i, ∑ j, B i j ^ 2 ≠ 0 →
  Real.sqrt (∑ i, ∑ j, (Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) * B i j) ^ 2)
    = Real.sqrt (∑ i, ∑ j, A i j ^ 2)
""",
    lean_scaling="""
∀ (N s fi fo : ℝ), 0 < N →
  Real.sqrt (N ^ fo * N ^ fi * (N ^ s) ^ 2 / (N ^ fo * N ^ fi)) = N ^ ({c0_norm_entry} * s)
""",
)

ROTATED_RANK_ONE = Claim(
    name="rotated_rank_one",
    used_by=("calculus.Rotated.entry (SOAP, two-sided, rank one, spread 0: Q(G) = u v^T with unit u, v, so its "
             "entries are the r = 1, sing = 1 case of `spectral_entry_scale`)"),
    statement=("SOAP (Adam in the eigenbasis of L = G G^T and R = G^T G) on a rank-one G = a b^T (a, b nonzero), "
               "with eigenbases QL, QR (orthogonal) whose leading eigenvectors are a/|a| and b/|b|: the rotated "
               "gradient QL^T G QR has the single nonzero entry |a||b| at (0, 0) (exact); its entrywise sign "
               "(Adam's first step at eps = 0, and sign descent's step) is the single entry 1; rotating back, "
               "QL (sign) QR^T = (a/|a|)(b/|b|)^T, a rank-one matrix with unit singular value, whose Frobenius "
               "norm is 1 (`spectral_entry_scale`, r = 1, sigma = 1). This is the model of the rule with "
               "spread 0 on both sides; the rule's `spread` (full-rank EMA statistics spread the rotated gradient "
               "over more coordinates) and the one-sided and full-rank variants are structural inputs the "
               "theory does not fix, not covered by this identity. About mathematical matrices, not an "
               "executable op."),
    terms=(),
    lean_identity="""
∀ (m n : ℕ) (a : Fin (m + 1) → ℝ) (b : Fin (n + 1) → ℝ), a ≠ 0 → b ≠ 0 →
  ∀ (QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) (QR : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ),
    Matrix.transpose QL * QL = 1 → Matrix.transpose QR * QR = 1 →
    (∀ i, QL i 0 = a i / Real.sqrt (dotProduct a a)) →
    (∀ j, QR j 0 = b j / Real.sqrt (dotProduct b b)) →
    ∀ G : Matrix (Fin (m + 1)) (Fin (n + 1)) ℝ, G = Matrix.vecMulVec a b →
      (∀ i j, (Matrix.transpose QL * G * QR) i j
          = if i = 0 ∧ j = 0 then Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b) else 0) ∧
      (∀ i j, ((SignType.sign ((Matrix.transpose QL * G * QR) i j) : SignType) : ℝ)
          = if i = 0 ∧ j = 0 then 1 else 0) ∧
      (∀ i j, (QL * Matrix.of (fun k l => ((SignType.sign ((Matrix.transpose QL * G * QR) k l) : SignType) : ℝ))
          * Matrix.transpose QR) i j
        = a i / Real.sqrt (dotProduct a a) * (b j / Real.sqrt (dotProduct b b)))
""",
)

ROTATED_DAMPING = Claim(
    name="rotated_damping",
    used_by=("calculus.Rotated.eps (SOAP, rank one: eps is added to the rotated entry, g + the rotated sides' "
             "fans / 2) and calculus.Rotated._rotated (the norm a rotation collects into one coordinate)"),
    statement=("SOAP's first step as executed (`torch_precond.chain_direction('soap')` at t = 1: zero-initialised "
               "EMAs, so the bias-corrected first moment is G and the second moment the squared rotated gradient "
               "R*R; step QL (R / (sqrt(R^2) + eps)) QR^T entrywise; the eigenbases do not depend on the eps "
               "added to L and R before `eigh`) on a rank-one G = a b^T (a, b nonzero), eigenbases whose leading "
               "vectors are a/|a| and b/|b| (`rotated_rank_one`), eps > 0. Two-sided: the step is exactly "
               "(|a||b| / (|a||b| + eps)) (a/|a|)(b/|b|)^T: eps is compared with the single rotated entry "
               "|a||b| = ||G||_F. One-sided (left rotation only, the right side unrotated): the rotated gradient "
               "QL^T G has the single nonzero row |a| b, and the step's entry (i, j) is exactly "
               "(a_i/|a|) |a| b_j / (|a| |b_j| + eps): eps is compared with |a| |b_j|, the gradient's entry "
               "times the rotated side's collected norm (right-only is the transpose). Exponent reading (eps "
               "must track the quantity it is added to): |a| = sqrt(m) alpha, |b| = sqrt(n) beta with entry "
               "scale g = alpha beta give grad + rotated_out/2 + rotated_in/2, with rotated_out = fan_out "
               "(rotated left side) or 0 (unrotated), likewise rotated_in. The rule also passes the rotated fans "
               "scaled by (1 - spread) for SOAP with full-rank EMA statistics (`Rotated.spread`): that "
               "reduction is an assumption, not covered (the identity is the spread-0, rank-one case). The "
               "full-rank two-sided case (eps on the singular values) is not this claim. About the mathematical "
               "transform (Mathlib matrices); tests/test_claims_calculus.py compares the two-sided formula with "
               "the executed `torch_precond` code (the one-sided variant is not executed anywhere). Blocked "
               "SOAP (the rule passes block sizes: rotated_out = the block's fan) is covered by applying the "
               "identity per block (each block is its own rank-one problem with its own bases). The claim is "
               "about step 1 (zero EMAs, fresh bases); that the same reading holds at every later step (EMA "
               "statistics, stale bases) is an assumption. torch's `eigh` orders the eigenvectors differently "
               "(ascending eigenvalues) and with arbitrary signs; the step is invariant under reordering and "
               "sign flips of the basis vectors, which is checked numerically only (not proved: the executed "
               "step matches the formula in test_executed_soap_first_step_damping)."),
    terms=((("grad", F(1)), ("rotated_out", F(1, 2)), ("rotated_in", F(1, 2))),),
    lean_identity="""
∀ (m n : ℕ) (a : Fin (m + 1) → ℝ) (b : Fin (n + 1) → ℝ), a ≠ 0 → b ≠ 0 → ∀ ε : ℝ, 0 < ε →
  ∀ (QL : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) (QR : Matrix (Fin (n + 1)) (Fin (n + 1)) ℝ),
    Matrix.transpose QL * QL = 1 → Matrix.transpose QR * QR = 1 →
    (∀ i, QL i 0 = a i / Real.sqrt (dotProduct a a)) →
    (∀ j, QR j 0 = b j / Real.sqrt (dotProduct b b)) →
    ∀ G : Matrix (Fin (m + 1)) (Fin (n + 1)) ℝ, G = Matrix.vecMulVec a b →
      (∀ i j, (QL * Matrix.of (fun k l => (Matrix.transpose QL * G * QR) k l
            / (Real.sqrt ((Matrix.transpose QL * G * QR) k l ^ 2) + ε)) * Matrix.transpose QR) i j
        = Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b)
            / (Real.sqrt (dotProduct a a) * Real.sqrt (dotProduct b b) + ε)
          * (a i / Real.sqrt (dotProduct a a) * (b j / Real.sqrt (dotProduct b b)))) ∧
      (∀ i j, (QL * Matrix.of (fun k l => (Matrix.transpose QL * G) k l
            / (Real.sqrt ((Matrix.transpose QL * G) k l ^ 2) + ε))) i j
        = a i / Real.sqrt (dotProduct a a)
          * (Real.sqrt (dotProduct a a) * b j / (Real.sqrt (dotProduct a a) * |b j| + ε)))
""",
    lean_scaling="""
∀ (N α β fo fi : ℝ), 0 < N →
  Real.sqrt (N ^ fo * (N ^ α) ^ 2) * Real.sqrt (N ^ fi * (N ^ β) ^ 2)
    = N ^ ({c0_grad} * (α + β) + {c0_rotated_out} * fo + {c0_rotated_in} * fi)
""",
)

CLAIMS: tuple[Claim, ...] = (
    RANK_ONE_FROBENIUS, SPECTRAL_ENTRY_SCALE, FLAT_SINGULAR_VALUE, GRAM_EIGENVALUE, KRONECKER_RANK_ONE,
    KRONECKER_SINGULAR_MAP, ADAM_STEP_BOUND, SIGN_STEP, SGD_MOMENTUM, ADAM_DAMPING, ORTHOGONAL_DAMPING,
    KRONECKER_DAMPING, GRAFT_NORM, ROTATED_RANK_ONE, ROTATED_DAMPING,
)

# further Lean theorems (e.g. bridge lemmas about this area's ops) whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# the claims, exported by name from `tensor_engine.claims`
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
