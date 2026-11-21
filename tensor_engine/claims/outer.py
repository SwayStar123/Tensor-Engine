"""NE⊗OR⊤ programs (Tensor Programs IVb, Thm 2.6.10 [TP4b:1219-1239]): outer nonlinearities of every order.

Lean: statements generated into `formal/TensorEngine/Generated/Outer.lean`; proofs in
`formal/TensorEngine/Proofs/Outer.lean` link to `Programs.Outer` and `Programs.OuterAS`. G10 covers Gaussian
PL readouts in probability, almost surely on the given space, and completely (P73), with moment bounds by
clipping (P71) and a Gaussian concentration upgrade (P68). Empirical Wasserstein convergence, the non-Gaussian
case and P74's Õ(n^-1/2) rate remain open. No rule consumes these claims.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Outer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Outer.Master",
                                 "TensorEngine.Proofs.Programs.Outer.Witness",
                                 "TensorEngine.Proofs.Programs.OuterAS.Master",
                                 "TensorEngine.Proofs.Programs.OuterAS.Counterexample")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = ()

_PROGRAM = ("NE⊗OR⊤ program in G-var form (`Programs.Outer.xO r ψ σ`, executed as `Programs.GenX.gvarsT mat tr`): "
            "M square n x n matrices with iid N(0, 1) entries (`Programs.matsLaw`); line b holds a register h^b and "
            "the G-var g^b = W_(mat b) (σ_b h^b)/√n (Wᵀ when `tr b`), any reuse and order of forward and transposed "
            "uses; the register is an outer nonlinearity of order r_b of the rows R_α = (g_α^(<b), h_α^(<b)): "
            "h^b_α = n^(-r_b) Σ_(β ∈ [n]^(r_b)) ψ_b(R_α; R_β₁, …, R_β_(r_b)), diagonals included "
            "(`Programs.Outer.reg`). Nonlin is order 0, Avg an order-1 register ignoring R_α (scalars are constant "
            "vectors), initial Gaussian vectors are G-vars of a fresh matrix on a constant register. "
            "`Programs.Outer.KernPL r ψ`: every ψ_b is pseudo-Lipschitz jointly in (outer row, summed rows). ")

NEXORT_LANGUAGE = Claim(
    name="nexort_language",
    used_by=("No rule reads it: research on the NE⊗OR⊤ language (an outer program is a general NETSOR⊤ program with "
             "an abstract input map, exact resampling holds; NETSOR⊤⁺ is a special case)"),
    statement=(_PROGRAM + "(0) With measurable kernels (`Programs.Outer.KernMeas`), the law of the G-vars at every "
               "width is that of the resampled program (`Programs.GenX.resampleGen_law`), no rank hypothesis. "
               "(1)-(3) NETSOR⊤⁺ is the special case of order-1 registers that ignore the outer row (P73 §7): the "
               "NETSOR⊤⁺ program `Programs.GenX.xM σ φ ψ` with K G-vars runs as the outer program with 2K lines "
               "(`Programs.Outer.kernM`, orders `ordM`, matrices `matM`, orientations `trM`, scales `sigM`): line 2c "
               "is the moment m_c (σ = 0, so its G-var is 0, (2)), line 2c + 1 the input of G-var c, whose G-var is "
               "G-var c of the NETSOR⊤⁺ program (1), and register 2b is the moment m_b (3); exactly, at every width "
               "and every draw of the matrices."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool),
  (∀ (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Programs.Outer.Kern r), Programs.Outer.KernMeas r ψ → ∀ n k : ℕ,
    (Programs.matsLaw M n).map (Programs.GenX.gvarsT mat tr (Programs.Outer.xO r ψ σ) n k)
      = (Limits.weightLaw n k).map (Programs.GenX.resGen mat tr (Programs.Outer.xO r ψ σ) k)) ∧
  ∀ (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (n : ℕ) (Ws : Programs.Idx M n → ℝ),
    (∀ (c K' K'' : ℕ) (h' : 2 * c + 1 < K') (h'' : c < K'') (γ : Fin n),
      Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
          (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n K' Ws γ
          ⟨2 * c + 1, h'⟩
        = Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K'' Ws γ ⟨c, h''⟩) ∧
    (∀ (c K' : ℕ) (h : 2 * c < K') (γ : Fin n),
      Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
          (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n K' Ws γ
          ⟨2 * c, h⟩ = 0) ∧
    (∀ (K b : ℕ), b ≤ K → ∀ γ : Fin n,
      Programs.Outer.reg Programs.Outer.ordM (Programs.Outer.kernM φ ψ)
          (Programs.GenX.gvarsT (Programs.Outer.matM mat) (Programs.Outer.trM tr)
            (Programs.Outer.xO Programs.Outer.ordM (Programs.Outer.kernM φ ψ) (Programs.Outer.sigM σ)) n (2 * K) Ws)
          (2 * b) γ
        = Programs.GenX.momF ψ (Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws) b)
""",
)

_EX = "Programs.Outer.exG mat tr σ r ψ n {k} Ws"
_FR = "Programs.Outer.frG mat tr σ r ψ K n {k} Ws"

NEXORT_MASTER = Claim(
    name="nexort_master",
    used_by=("No rule reads it: research on TP IVb's NE⊗OR⊤ master theorem (Thm 2.6.10, Gaussian setup) in "
             "probability, every test degree"),
    statement=(_PROGRAM + "The limit: frozen registers H_b(u) = ∫ ψ_b(rowF u; rowF(Z ξ₁), …) dξ, ξ_l iid "
               "N(0, I_b) (`Programs.Outer.frz`, by `Programs.Outer.vlim`), rowF u = (u, H_c(u^(<c)))_(c<b), Z the "
               "limit G-var row map of the moment-free NETSOR⊤ program with inputs σ_a H_a "
               "(`Programs.Outer.zRow`); the limit ket of the K lines is (Z, H(Z)) (`Programs.Outer.ket`), the "
               "executed ket rows (g_α, h_α) (`Programs.Outer.exRows`), the frozen program `Programs.Outer.frG`. "
               "Hypothesis: KernPL only; no rank, nondegeneracy, orientation or moment hypothesis. (0) The executed "
               "G-vars have bounded empirical moments of every order in probability (`Programs.NoRank.MomBdd`; P71 "
               "Prop 9's clipping proof). (1) Every G-var and every register stays o(1) close in mean square to the "
               "frozen program (P73 §5). (2) The ket rows "
               "obey the master theorem (`Programs.GenX.Good`): the ket has pseudo-Lipschitz coordinates and every "
               "pseudo-Lipschitz average, any degree, converges in probability to its expectation under the ket. "
               "Gaussian weights, deterministic kernels (initial scalars absorbed), no rate."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Programs.Outer.Kern r) (K : ℕ),
  Programs.Outer.KernPL r ψ →
    Programs.NoRank.MomBdd (fun n Ws => {_EX.format(k="K")}) ∧
    (∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws α => {_FR.format(k="K")} α s - {_EX.format(k="K")} α s)) ∧
    (∀ c < K, Programs.Stab.MsToZero (fun n Ws α =>
      Programs.Outer.frz mat tr σ r ψ K c ({_FR.format(k="c")} α)
        - Programs.Outer.reg r ψ ({_EX.format(k="c")}) c α)) ∧
    Programs.GenX.Good (Programs.Outer.exRows mat tr σ r ψ K) (Programs.Outer.ket mat tr σ r ψ K K)
""",
)

_W = "(fun _ => (0 : Fin 1)) (fun b => decide (b = 1)) (fun _ => 1) Programs.Outer.ordW Programs.Outer.kernW"

NEXORT_WITNESS = Claim(
    name="nexort_witness",
    used_by="showing that `nexort_master` has nondegenerate instances whose registers couple every pair of rows",
    statement=("A witness (`Programs.Outer.ordW`, `kernW`): one matrix W (M = 1) used forward, transposed, forward, "
               "σ ≡ 1, K = 3, κ(t) = 1/(1 + t²): h⁰ = 1, g⁰ = W h⁰/√n; h¹_α = n⁻¹ Σ_β κ(g⁰_α − g⁰_β), "
               "g¹ = Wᵀ h¹/√n; h²_α = n⁻² Σ_(β,γ) κ(g¹_α − g¹_β) κ(g⁰_β − g¹_γ), g² = W h²/√n. (1) The kernels are "
               "pseudo-Lipschitz (degree 0). (2) Registers 1 and 2 are exactly these sums (rd u i is coordinate i). "
               "(3) Every frozen register lies in (0, 1], so the limit ket's registers are positive. (4) The ket rows "
               "obey the master theorem of `nexort_master`."),
    terms=(),
    lean_identity=f"""
Programs.Outer.KernPL Programs.Outer.ordW Programs.Outer.kernW ∧
  (∀ (n a : ℕ) (G : Fin n → Fin a → ℝ), 1 ≤ a → ∀ α : Fin n,
    Programs.Outer.reg Programs.Outer.ordW Programs.Outer.kernW G 1 α
      = (∑ β, 1 / (1 + (Programs.Outer.rd (G α) 0 - Programs.Outer.rd (G β) 0) ^ 2)) / n) ∧
  (∀ (n a : ℕ) (G : Fin n → Fin a → ℝ), 2 ≤ a → ∀ α : Fin n,
    Programs.Outer.reg Programs.Outer.ordW Programs.Outer.kernW G 2 α
      = (∑ β, ∑ γ, 1 / (1 + (Programs.Outer.rd (G α) 1 - Programs.Outer.rd (G β) 1) ^ 2)
          * (1 / (1 + (Programs.Outer.rd (G β) 0 - Programs.Outer.rd (G γ) 1) ^ 2))) / n ^ 2) ∧
  (∀ (K b : ℕ) (u : Fin b → ℝ),
    0 < Programs.Outer.frz {_W} K b u ∧ Programs.Outer.frz {_W} K b u ≤ 1) ∧
  Programs.GenX.Good (Programs.Outer.exRows {_W} 3) (Programs.Outer.ket {_W} 3 3)
""",
)

NEXORT_DETERMINISTIC = Claim(
    name="nexort_deterministic",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed Gaussian matrix-encoded NE⊗OR⊤ program with jointly pseudo-Lipschitz (PL) kernels of any "
        "order and degree, any matrix reuse and transposes, and no rank hypothesis, take deterministic initial "
        "scalars converging to a fixed vector at any speed. For each PL empirical readout of the G-vars and "
        "registers, including Avg scalars, the probability of each fixed positive deviation from the frozen ket "
        "expectation is O(n⁻²). This bounds fixed-tolerance events, while the Õ(n^-1/2) readout error rate and "
        "empirical Wasserstein convergence remain open."
    ),
    terms=(),
    lean_identity="""
∀ {M d K : ℕ} (P : Programs.OuterAS.ScalarProgram M d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    {c₀ : Fin d → ℝ}, Limits.PseudoLipschitz f L p → ∀ {s : ℕ → Fin d → ℝ},
    Tendsto s atTop (𝓝 c₀) →
    Rate.CvI Rate.InvSqRate (fun n => Programs.matsLaw M n) (fun n W => P.avg f (s n) n W) (P.ketAvg f c₀)
""",
)

NEXORT_TIGHT_MOMENTS = Claim(
    name="nexort_tight_moments",
    used_by="No rule consumes this claim",
    statement=(
        "For Gaussian matrix-encoded NE⊗OR⊤ programs with jointly PL kernels of any order and degree and no rank "
        "hypothesis, tight initial scalar norms imply tight empirical row moments of every nonnegative integer "
        "order for any fixed prefix. Here the moment is the row average of (1 + ‖row‖)^q over G-vars and "
        "registers. Matrix reuse, transposes, and dependence of the scalars on the weights are allowed. This is "
        "boundedness in probability. It supplies neither an expectation bound for the random-input moments nor "
        "convergence of their values under tightness alone."
    ),
    terms=(),
    lean_identity="""
∀ {M d : ℕ} (P : Programs.OuterAS.ScalarProgram M d)
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {W : ∀ n, Ω n → Programs.Idx M n → ℝ} {θ : ∀ n, Ω n → Fin d → ℝ},
    (∀ n, MeasurePreserving (W n) (μ n) (Programs.matsLaw M n)) →
    Programs.Tight μ (fun n ω => ‖θ n ω‖) → ∀ K q : ℕ,
    Programs.Tight μ (fun n ω => Programs.Outer.momA q (P.rows K (θ n ω) n (W n ω)))
""",
)

NEXORT_IN_PROBABILITY = Claim(
    name="nexort_in_probability",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed Gaussian matrix-encoded NE⊗OR⊤ program with jointly PL kernels of any order and degree, "
        "arbitrary reuse and transposes, and no rank hypothesis, coordinatewise convergence in probability of "
        "the initial scalars to a fixed vector gives convergence in probability of each PL empirical readout "
        "(including Avg scalars) to its frozen ket expectation. Initial scalars may depend on the weights. "
        "This is P73 Thm 1.1(i)'s PL readout clause in the matrix encoding. Empirical Wasserstein convergence is open."
    ),
    terms=(),
    lean_identity="""
∀ {M d K : ℕ} (P : Programs.OuterAS.ScalarProgram M d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    {c₀ : Fin d → ℝ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {W : ∀ n, Ω n → Programs.Idx M n → ℝ} {θ : ∀ n, Ω n → Fin d → ℝ},
    Limits.PseudoLipschitz f L p →
    (∀ n, MeasurePreserving (W n) (μ n) (Programs.matsLaw M n)) →
    (∀ i, Programs.CvP μ (fun n ω => θ n ω i) (c₀ i)) →
    Programs.CvP μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀)
""",
)

NEXORT_COMPLETE = Claim(
    name="nexort_complete",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed Gaussian matrix-encoded NE⊗OR⊤ program with jointly PL kernels of any order and degree, "
        "arbitrary reuse and transposes, and no rank hypothesis, coordinatewise complete convergence of the "
        "initial scalars to a fixed vector gives complete convergence of each PL empirical readout, including "
        "Avg scalars, to its frozen ket expectation. For each fixed positive tolerance the readout deviation "
        "probabilities are summable. The scalars may depend on the weights. This is P73 Thm 1.1(iii)'s PL "
        "readout clause in the matrix encoding. Empirical Wasserstein convergence is open."
    ),
    terms=(),
    lean_identity="""
∀ {M d K : ℕ} (P : Programs.OuterAS.ScalarProgram M d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    {c₀ : Fin d → ℝ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {W : ∀ n, Ω n → Programs.Idx M n → ℝ} {θ : ∀ n, Ω n → Fin d → ℝ},
    Limits.PseudoLipschitz f L p →
    (∀ n, MeasurePreserving (W n) (μ n) (Programs.matsLaw M n)) →
    (∀ i, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω i) (c₀ i)) →
    Rate.CvI Rate.SummableRate μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀)
""",
)

NEXORT_AE = Claim(
    name="nexort_ae",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed NE⊗OR⊤ program with independent Gaussian initial vectors and matrices at each width, "
        "jointly PL kernels of any order and degree, arbitrary matrix reuse and transposes, and no rank "
        "hypothesis, almost-sure convergence of the initial scalars to a fixed vector gives almost-sure "
        "convergence of the PL empirical readouts (including Avg scalars) to their frozen ket expectations on "
        "the given space. For each fixed prefix, the almost-sure event works simultaneously for all PL tests. "
        "Scalars may depend on the draws, and widths may be dependent. This covers the Gaussian scalar "
        "conclusion of TP4b Thm 2.6.10 [TP4b:1219-1239] and the PL readouts of P73 Thm 1.1(ii). "
        "Empirical Wasserstein convergence, non-Gaussian L^p convergence and the Õ(n^-1/2) rate remain open."
    ),
    terms=(),
    lean_identity="""
∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) (K : ℕ)
    {S : Type*} [MeasurableSpace S] {ν : Measure S}
    {X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n},
    (∀ n, MeasurePreserving (X n) ν (Programs.OuterAS.primitiveLaw M V n)) →
    ∀ {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ},
    (∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) →
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀))
""",
)

NEXORT_AE_EVERY_COUPLING = Claim(
    name="nexort_ae_every_coupling",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed NE⊗OR⊤ program with independent Gaussian initial vectors and matrices at each width, "
        "jointly PL kernels of any order and degree, arbitrary reuse and transposes, and no rank hypothesis, "
        "coordinatewise complete convergence of the initial scalars gives almost-sure convergence to the frozen "
        "ket expectations under every coupling of the full one-width draws. For each prefix this holds "
        "simultaneously for all PL empirical readouts, including Avg scalars. Each coupling preserves the "
        "one-width joint law, including any dependence between the scalars and Gaussian data. This is the "
        "readout consequence of P73 Thm 1.1(iii). Empirical Wasserstein convergence is open."
    ),
    terms=(),
    lean_identity="""
∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) (K : ℕ)
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → Programs.OuterAS.PrimitiveDraw M V n},
    (∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterAS.primitiveLaw M V n)) →
    ∀ {θ : ∀ n, Ω n → Fin d → ℝ} {c₀ : Fin d → ℝ},
    (∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {S : Type*} [MeasurableSpace S] (ν : Measure S) (U : ∀ n, S → Ω n),
    (∀ n, MeasurePreserving (U n) ν (μ n)) →
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n (U n ω)) (X n (U n ω))) atTop (𝓝 (P.encoded.ketAvg f c₀))
""",
)

NEXORT_AS_INIT_NOT_COMPLETE = Claim(
    name="nexort_as_init_not_complete",
    used_by="No rule consumes this claim",
    statement=(
        "A Gaussian NE⊗OR⊤ copy program refutes complete convergence of PL readouts under the almost-sure "
        "initial-scalar hypothesis (P73 and P70 §4). A single uniform U, independent of the Gaussian arrays, "
        "gives the scalar 1{0 < U ≤ 1/(n+1)}, which tends to zero almost surely. An order-zero register broadcasts "
        "it, and the Lipschitz coordinate test averages it back. Deviations from the zero ket limit have "
        "probability 1/(n+1) at tolerance 1/2 for n ≥ 1. The readout still converges almost surely on this space."
    ),
    terms=(),
    lean_identity="""
Limits.PseudoLipschitz Programs.OuterAS.copyTest 1 0 ∧
  (∀ n, MeasurePreserving (fun ω : Programs.OuterAS.CopySpace => ω.2 n) Programs.OuterAS.copyLaw
    (Programs.OuterAS.primitiveLaw 1 0 n)) ∧
  (∀ᵐ ω ∂Programs.OuterAS.copyLaw, Tendsto (fun n => Programs.OuterAS.copyParam n ω) atTop (𝓝 0)) ∧
  ¬ Rate.CvI Rate.SummableRate (fun _ => Programs.OuterAS.copyLaw) Programs.OuterAS.copyAvg
    ((Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0)
""",
)

NEXORT_COPY_PRODUCT_DIVERGES = Claim(
    name="nexort_copy_product_diverges",
    used_by="No rule consumes this claim",
    statement=(
        "Independently recouple the full one-width draws of `nexort_as_init_not_complete`. The same PL copy "
        "readout has no real limit almost surely, since both zero and one recur infinitely often. This refutes "
        "almost-sure convergence under arbitrary recouplings when the initial scalars converge almost surely "
        "only on the original space. The one-width laws still give convergence in probability."
    ),
    terms=(),
    lean_identity="""
∀ᵐ ω ∂(Measure.infinitePi fun _ : ℕ => Programs.OuterAS.copyLaw), ¬ ∃ c : ℝ,
  Tendsto (fun n => Programs.OuterAS.copyAvg n (ω n)) atTop (𝓝 c)
""",
)

CLAIMS: tuple[Claim, ...] = (
    NEXORT_LANGUAGE, NEXORT_MASTER, NEXORT_WITNESS,
    NEXORT_DETERMINISTIC, NEXORT_TIGHT_MOMENTS, NEXORT_IN_PROBABILITY, NEXORT_COMPLETE,
    NEXORT_AE, NEXORT_AE_EVERY_COUPLING, NEXORT_AS_INIT_NOT_COMPLETE, NEXORT_COPY_PRODUCT_DIVERGES,
)

__all__ = claim_exports(globals())
