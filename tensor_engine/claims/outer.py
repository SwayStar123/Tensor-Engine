"""NE⊗OR⊤ programs (Tensor Programs IVb, Thm 2.6.10 [TP4b:1219-1239]): outer nonlinearities of every order.

Lean: statements generated into `formal/TensorEngine/Generated/Outer.lean`; proofs in
`formal/TensorEngine/Proofs/Outer.lean` link to the program proofs. P73 covers readout and empirical
Wasserstein convergence. P74 gives Gaussian coupled-row rates and scalar rate replacements.
Setup 2.6.4 also has finite-real-order L^p convergence. No rule consumes these claims.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Outer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.OuterAS.Counterexample",
                                 "TensorEngine.Proofs.Programs.OuterNG.RateReplacements",
                                 "TensorEngine.Proofs.Programs.OuterNG.Setup",
                                 "TensorEngine.Proofs.Programs.OuterNG.Transport",
                                 "TensorEngine.Proofs.Programs.OuterRate.ShiftedAvg",
                                 "TensorEngine.Proofs.Programs.OuterRate.Witness")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.OuterAS.copy_values",
    "Programs.OuterAS.complete_inputs_of_all_programs",
    "Programs.OuterAS.nexort_as_init_not_complete",
    "Programs.OuterAS.nexort_copy_product_diverges",
)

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
        "expectation is O(n⁻²). The moving-threshold bound in `nexort_scalar_rate` requires a complete "
        "Õ(n^-1/2) rate for the initial scalars around zero."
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
        "For a fixed NE⊗OR⊤ program with Gaussian initial vectors and matrices with jointly PL kernels of any order and degree, "
        "arbitrary reuse and transposes, and no rank hypothesis, coordinatewise convergence in probability of "
        "the initial scalars to a fixed vector gives convergence in probability of each PL empirical readout "
        "(including Avg scalars) to its frozen ket expectation. Initial scalars may depend on the Gaussian draws. "
        "This is P73 Thm 1.1(i)'s PL readout clause in Setup 2.6.3."
    ),
    terms=(),
    lean_identity="""
∀ {M V d K : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    {c₀ : Fin d → ℝ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → Programs.OuterAS.PrimitiveDraw M V n} {θ : ∀ n, Ω n → Fin d → ℝ},
    Limits.PseudoLipschitz f L p →
    (∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ i, Programs.CvP μ (fun n ω => θ n ω i) (c₀ i)) →
    Programs.CvP μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀)
""",
)

NEXORT_COMPLETE = Claim(
    name="nexort_complete",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed NE⊗OR⊤ program with Gaussian initial vectors and matrices with jointly PL kernels of any order and degree, "
        "arbitrary reuse and transposes, and no rank hypothesis, coordinatewise complete convergence of the "
        "initial scalars to a fixed vector gives complete convergence of each PL empirical readout, including "
        "Avg scalars, to its frozen ket expectation. For each fixed positive tolerance the readout deviation "
        "probabilities are summable. The scalars may depend on the Gaussian draws. This is P73 Thm 1.1(iii)'s PL "
        "readout clause in Setup 2.6.3."
    ),
    terms=(),
    lean_identity="""
∀ {M V d K : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    {c₀ : Fin d → ℝ} {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → Programs.OuterAS.PrimitiveDraw M V n} {θ : ∀ n, Ω n → Fin d → ℝ},
    Limits.PseudoLipschitz f L p →
    (∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ i, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω i) (c₀ i)) →
    Rate.CvI Rate.SummableRate μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀)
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
        "`nexort_scalar_rate_as` gives the Gaussian rate when the initial scalars have the paper's a.s. "
        "Õ(n^-1/2) rate."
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
        "readout consequence of P73 Thm 1.1(iii)."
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
        "gives the scalar 1{0 < U ≤ 1/(n+1)}, which vanishes eventually and satisfies the a.s. Õ(n^-1/2) rate. An order-zero register broadcasts "
        "it, and the Lipschitz coordinate test averages it back. Deviations from the zero ket limit have "
        "probability 1/(n+1) at tolerance 1/2 for n ≥ 1. The readout still converges almost surely on this space."
    ),
    terms=(),
    lean_identity="""
Limits.PseudoLipschitz Programs.OuterAS.copyTest 1 0 ∧
  (∀ n, MeasurePreserving (fun ω : Programs.OuterAS.CopySpace => ω.2 n) Programs.OuterAS.copyLaw
    (Programs.OuterAS.primitiveLaw 1 0 n)) ∧
  (∀ᵐ ω ∂Programs.OuterAS.copyLaw, Tendsto (fun n => Programs.OuterAS.copyParam n ω) atTop (𝓝 0)) ∧
  Programs.OuterRate.ASRootRate Programs.OuterAS.copyLaw (fun n ω => ‖Programs.OuterAS.copyParam n ω‖) ∧
  (∀ᵐ ω ∂Programs.OuterAS.copyLaw, Tendsto (fun n => Programs.OuterAS.copyAvg n ω) atTop
    (𝓝 ((Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0))) ∧
  (∀ n, 1 ≤ n → Programs.OuterAS.copyLaw {ω | (1 / 2 : ℝ) ≤ |Programs.OuterAS.copyAvg n ω -
    ((Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0)|} = ENNReal.ofReal (1 / ((n : ℝ) + 1))) ∧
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

_RATE_LAWS = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)
    {μ : ∀ n, Measure (Programs.OuterRate.VectorInput M V d n)},
    (∀ n, (μ n).map Prod.fst = Programs.OuterAS.primitiveLaw M V n) → Programs.OuterRate.RootRate μ (fun _ x => ‖x.2‖) →"""

_RATE_SPACE = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)
    {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Programs.OuterRate.VectorInput M V d n), (∀ n, Measurable (X n)) →
    (∀ n, (ρ.map (X n)).map Prod.fst = Programs.OuterAS.primitiveLaw M V n) →
    Programs.OuterRate.ASRootRate ρ (fun n ω => ‖(X n ω).2‖) →"""

_RATE_PROGRAM = ("Fix a NE⊗OR⊤ program with Gaussian initial vectors and matrices, jointly PL kernels of any "
                 "order and degree, and arbitrary matrix reuse and transposes. Setup 2.6.3 [TP4b:1058-1071] "
                 "centres initial scalars at zero WLOG by using θ−c₀ and translating every scalar argument by c₀. ")
_RATE_TEST = "∀ (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}, Limits.PLn f L p →"

NEXORT_SCALAR_RATE = Claim(
    name="nexort_scalar_rate",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM +
               "If the initial scalar norm has the complete Õ(n^-1/2) rate around zero, then each jointly PL "
               "average of the scalars and executed rows has that rate around its frozen ket expectation. "
               "For every ε, δ > 0 the probabilities of absolute error at least δ n^(-1/2+ε) sum to a finite "
               "value over positive widths. The scalars may depend on the matrices."),
    terms=(),
    lean_identity=f"""
{_RATE_LAWS}
    {_RATE_TEST}
    Programs.OuterRate.RootRate μ fun n x =>
      P.avg (fun u => f (x.2, u)) x.2 x.1 - P.encoded.ketAvg (fun u => f (0, u)) 0
""",
)

NEXORT_VECTOR_RATE = Claim(
    name="nexort_vector_rate",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM +
               "If the initial scalar norm has the complete Õ(n^-1/2) rate around zero, then at each width the "
               "executed trace of any fixed prefix couples to n iid rows with the joint ket law of its G-vars "
               "and registers. The Frobenius distance divided by √n has the same complete rate across widths. "
               "This is the Gaussian vector comparison of TP4b Thm 4.7.2 and Lemma 4.8.2."),
    terms=(),
    lean_identity=f"""
{_RATE_LAWS}
    ∀ K : ℕ, ∃ π : ∀ n, Measure (Programs.OuterRate.Rows n (K + K) × Programs.OuterRate.Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (fun x => P.rows K x.2 x.1)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => Programs.OuterRate.ketLaw P.encoded K) ∧
      Programs.OuterRate.RootRate π (fun _ v => Programs.OuterRate.traceDistance v.1 v.2)
""",
)

NEXORT_SCALAR_RATE_AS = Claim(
    name="nexort_scalar_rate_as",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM +
               "On the given probability space, suppose the initial scalar norm is Õ(n^-1/2) almost surely "
               "in TP4b Def 1.2.5's sense. For each fixed prefix and jointly PL readout, n^(1/2−ε) times "
               "the difference between its executed average and frozen ket expectation tends to zero almost "
               "surely for every ε > 0. Widths may be dependent. This is the rate clause of Thm 2.6.10 "
               "in Setup 2.6.3."),
    terms=(),
    lean_identity=f"""
{_RATE_SPACE}
    {_RATE_TEST}
    Programs.OuterRate.ASRootRate ρ fun n ω =>
      P.avg (fun u => f ((X n ω).2, u)) (X n ω).2 (X n ω).1 - P.encoded.ketAvg (fun u => f (0, u)) 0
""",
)

NEXORT_VECTOR_RATE_AS = Claim(
    name="nexort_vector_rate_as",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM +
               "If the initial scalar norm is Õ(n^-1/2) almost surely on the given space, then for each fixed "
               "prefix an extension of that space carries comparison rows with the iid joint ket law at each "
               "width. The extension preserves the entire original sample, and the Frobenius distance from "
               "the executed trace divided by √n is Õ(n^-1/2) almost surely. The conclusion allows dependence "
               "across widths."),
    terms=(),
    lean_identity=f"""
{_RATE_SPACE}
    ∀ K : ℕ, ∃ Q : Measure (Ω × (∀ n, Programs.OuterRate.Rows n (K + K))), Q.map Prod.fst = ρ ∧
      (∀ n, Q.map (fun z => z.2 n) = Measure.pi fun _ : Fin n => Programs.OuterRate.ketLaw P.encoded K) ∧
      Programs.OuterRate.ASRootRate Q
        (fun n z => Programs.OuterRate.traceDistance (P.rows K (X n z.1).2 (X n z.1).1) (z.2 n))
""",
)

NEXORT_SCALAR_RATE_WITNESS = Claim(
    name="nexort_scalar_rate_witness",
    used_by="No rule consumes this claim",
    statement=(
        "Avg of one initial vector with iid standard Gaussian entries satisfies the complete Õ(n^-1/2) rate "
        "around zero. At every positive width n, √n times this same executed average has law N(0, 1). "
        "For every η > 0 the complete order −1/2−η fails."
    ),
    terms=(),
    lean_identity="""
Programs.OuterRate.RootRate Programs.OuterRate.gaussianMeanLaw Programs.OuterRate.gaussianMean ∧
  (∀ n : ℕ, 0 < n → (Programs.OuterRate.gaussianMeanLaw n).map
    (fun x => Real.sqrt n * Programs.OuterRate.gaussianMean n x) = ProbabilityTheory.gaussianReal 0 1) ∧
  ∀ η : ℝ, 0 < η → ¬ Programs.OuterRate.CompleteOrder Programs.OuterRate.gaussianMeanLaw
    (-(1 / 2 : ℝ) - η) Programs.OuterRate.gaussianMean
""",
)

NEXORT_SHIFTED_AVG_RATE_WITNESS = Claim(
    name="nexort_shifted_avg_rate_witness",
    used_by="No rule consumes this claim",
    statement=(
        "The order-one register averages a supplied Gaussian vector and adds (1+U)/√n, with one shared uniform "
        "U on [0,1]. It feeds a MatMul. The scalar input norm and the executed register average centred at its "
        "frozen ket expectation both have the a.s. Õ(n^-1/2) rate on the original space."
    ),
    terms=(),
    lean_identity="""
Programs.OuterRate.shiftedAvgProgram.order 1 = 1 ∧
  Programs.OuterRate.ASRootRate Programs.OuterRate.shiftLaw (fun n ω => ‖(Programs.OuterRate.shiftInput n ω).2‖) ∧
  Programs.OuterRate.ASRootRate Programs.OuterRate.shiftLaw (fun n ω =>
    Programs.OuterRate.shiftedAvgProgram.avg Programs.OuterRate.shiftTest
      (Programs.OuterRate.shiftInput n ω).2 (Programs.OuterRate.shiftInput n ω).1 -
    Programs.OuterRate.shiftedAvgProgram.encoded.ketAvg Programs.OuterRate.shiftTest 0)
""",
)


_NG_SETUP = (
    "Fix an NE⊗OR⊤ program prefix whose kernels are jointly polynomially smooth in their scalar and row "
    "arguments. Its initial vectors have independent standard Gaussian entries, independent of the matrix "
    "entries. The matrix entries are independent, centred, of variance 1/n after normalization, and have "
    "one width- and entry-uniform bound at each absolute moment order after √n rescaling. Entry laws may "
    "vary with the entry and width. Initial scalars may depend on the draw. Setup 2.6.4 [TP4b:1073-1090]. "
)
_NG_READOUT = "For a fixed polynomially smooth row test, the target is its ket expectation at the limiting scalars. "
_NG_MOMENTS = "The scalar tuple is a.e. measurable at each width and has uniform moments of every order over positive widths. "
_NG_MASTER_SOURCE = "Thm 2.6.10 [TP4b:1219-1239]."
_NG_SCALAR = """∀ {M V d K : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)
    (E : Programs.OuterNG.EntryLaws M) {f : (Fin (K + K) → ℝ) → ℝ} {c₀ : Fin d → ℝ}"""
_WIDTH_SPACES = """{Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → Programs.OuterAS.PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ}"""
_NG_SPACE = """{S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ}"""
_SMOOTH_READOUT = """Programs.OuterNG.SmoothPrefix P.encoded K → Programs.Univ.PolySmooth f"""
_NG_WIDTH_LAW = """(∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterNG.drawLaw E V n))"""
_NG_GIVEN_LAW = """(∀ n, MeasurePreserving (X n) μ (Programs.OuterNG.drawLaw E V n))"""
_SCALAR_AE_INPUT = """(∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀))"""
_SCALAR_AE_OUTPUT = """∀ᵐ ω ∂μ, Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀))"""

NONGAUSSIAN_MASTER = Claim(
    name="nongaussian_master",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT + _NG_MOMENTS +
               "If the initial scalars converge a.s. on the given space, so does the readout. It belongs "
               "to L^p at each width and converges in L^p for every finite real p ≥ 1. If the scalar error "
               "norm also has the a.s. Õ(n^-1/2) rate, the readout error inherits it on the given space. "
               + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_NG_SPACE},
    {_SMOOTH_READOUT} → {_NG_GIVEN_LAW} →
    (∀ n, AEMeasurable (θ n) μ) → Programs.OuterNG.ScalarMoments (fun _ => μ) θ → {_SCALAR_AE_INPUT} →
    ({_SCALAR_AE_OUTPUT}) ∧
    (∀ p : ℝ, 1 ≤ p →
      (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) μ) ∧
      Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
        (ENNReal.ofReal p) μ) atTop (𝓝 0)) ∧
    (Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
      Programs.OuterRate.ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀))
""",
)

NONGAUSSIAN_SCALAR_IN_PROBABILITY = Claim(
    name="nongaussian_scalar_in_probability",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT +
               "Coordinatewise convergence in probability of the input scalars gives convergence in "
               "probability of the readout. Extends P73 Thm 1.1(i) and " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_WIDTH_SPACES},
    {_SMOOTH_READOUT} → {_NG_WIDTH_LAW} →
    (∀ a, Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)) →
    Programs.CvP μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀)
""",
)

NONGAUSSIAN_SCALAR_COMPLETE = Claim(
    name="nongaussian_scalar_complete",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT +
               "Coordinatewise complete convergence of the input scalars gives complete convergence of "
               "the readout, with summable outer deviation probabilities at each fixed positive tolerance. "
               "Extends P73 Thm 1.1(iii) and " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_WIDTH_SPACES},
    {_SMOOTH_READOUT} → {_NG_WIDTH_LAW} →
    (∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)) →
    Rate.CvI Rate.SummableRate μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀)
""",
)

NONGAUSSIAN_SCALAR_AE = Claim(
    name="nongaussian_scalar_ae",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT +
               "Almost-sure convergence of the initial scalar tuple gives a.s. convergence of the "
               "readout on the given space. Widths may be dependent. P73 E1 and " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_NG_SPACE},
    {_SMOOTH_READOUT} → {_NG_GIVEN_LAW} → {_SCALAR_AE_INPUT} →
    {_SCALAR_AE_OUTPUT}
""",
)

NONGAUSSIAN_SCALAR_LP = Claim(
    name="nongaussian_scalar_lp",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT + _NG_MOMENTS +
               "With coordinatewise input convergence in probability, for every finite real p ≥ 1 "
               "the readout belongs to L^p at each width and its L^p error norm tends to zero, even on "
               "width-dependent probability spaces. The L^p clause of " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_WIDTH_SPACES},
    {_SMOOTH_READOUT} → {_NG_WIDTH_LAW} →
    (∀ n, AEMeasurable (θ n) (μ n)) → Programs.OuterNG.ScalarMoments μ θ →
    (∀ a, Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {{p : ℝ}}, 1 ≤ p →
    (∀ n, MemLp (fun ω => P.avg f (θ n ω) (X n ω)) (ENNReal.ofReal p) (μ n)) ∧
    Tendsto (fun n => eLpNorm (fun ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
      (ENNReal.ofReal p) (μ n)) atTop (𝓝 0)
""",
)

NONGAUSSIAN_SCALAR_RATE_AS = Claim(
    name="nongaussian_scalar_rate_as",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT +
               "If n^(1/2−ε) times the initial scalar error norm tends to zero a.s. for every ε > 0, "
               "the corresponding scaled readout error tends to zero a.s. on the given space. "
               "P74 §8 and the rate clause of " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_NG_SPACE},
    {_SMOOTH_READOUT} → {_NG_GIVEN_LAW} →
    Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
    Programs.OuterRate.ASRootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
""",
)

NONGAUSSIAN_SCALAR_RATE = Claim(
    name="nongaussian_scalar_rate",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_READOUT +
               "If the initial scalar error norm has the complete Õ(n^-1/2) rate, so does the readout "
               "error. For every ε, δ > 0 the outer probabilities of errors at least δ n^(-1/2+ε) "
               "sum over positive widths. Extends P74 (CR), §8 and " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_SCALAR} {_WIDTH_SPACES},
    {_SMOOTH_READOUT} → {_NG_WIDTH_LAW} →
    Programs.OuterRate.RootRate μ (fun n ω => ‖θ n ω - c₀‖) →
    Programs.OuterRate.RootRate μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
""",
)

_EMPIRICAL_PREFIX = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)"""
_NG_EMPIRICAL_PREFIX = """(E : Programs.OuterNG.EntryLaws M) (K : ℕ) {c₀ : Fin d → ℝ}"""
_EMPIRICAL_DISTANCE = """(fun n ω => Programs.OuterNG.empiricalKetDistance P K q c₀ (θ n ω) (X n ω))"""
_EMPIRICAL_AE = """∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q →
      Tendsto (fun n => Programs.OuterNG.empiricalKetDistance P K q c₀ (θ n ω) (X n ω)) atTop (𝓝 0)"""
_GAUSSIAN_SETUP = (
    "Fix an NE⊗OR⊤ program prefix with jointly pseudo-Lipschitz kernels, independent Gaussian initial "
    "vectors with standard Gaussian entries and independent Gaussian matrix entries of variance 1/n after "
    "normalization. Initial scalars may depend on the draw. Setup 2.6.3 [TP4b:1058-1071]. "
)
_EMPIRICAL_TARGET = (
    "Compare the empirical law of all executed rows in the prefix to the population joint ket law at the "
    "limiting scalars in Euclidean W_q. P73 §1 and §2.4 extend Thm 2.6.10 [TP4b:1219-1239] and the "
    "Gaussian vector comparison Thm 4.7.2 / Lemma 4.8.2 [TP4b:thm:scalarless_vMT,lem:otimes_tp_comparison]. "
)
_EMPIRICAL_PROBABILITY = (
    "Coordinatewise convergence in probability of the initial scalars gives empirical convergence in "
    "probability for each fixed finite real q ≥ 1."
)
_EMPIRICAL_COMPLETE = (
    "Coordinatewise complete convergence of the initial scalars gives summable outer probabilities of "
    "empirical deviations at every fixed positive tolerance, for each fixed finite real q ≥ 1."
)
_EMPIRICAL_GIVEN_SPACE = (
    "Almost-sure convergence of the initial scalar tuple gives empirical convergence a.s. on the given space, "
    "on one event for all finite real q ≥ 1. Widths may be dependent. P73 E1."
)

GAUSSIAN_EMPIRICAL_PROBABILITY = Claim(
    name="gaussian_empirical_probability",
    used_by="No rule consumes this claim",
    statement=_GAUSSIAN_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_PROBABILITY,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} (K : ℕ) {_WIDTH_SPACES} {{c₀ : Fin d → ℝ}},
    (∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ a, Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {{q : ℝ}}, 1 ≤ q →
      Programs.OuterNG.TransportConvergence Rate.ProbRate μ {_EMPIRICAL_DISTANCE}
""",
)

GAUSSIAN_EMPIRICAL_COMPLETE = Claim(
    name="gaussian_empirical_complete",
    used_by="No rule consumes this claim",
    statement=_GAUSSIAN_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_COMPLETE,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} (K : ℕ) {_WIDTH_SPACES} {{c₀ : Fin d → ℝ}},
    (∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {{q : ℝ}}, 1 ≤ q →
      Programs.OuterNG.TransportConvergence Rate.SummableRate μ {_EMPIRICAL_DISTANCE}
""",
)

GAUSSIAN_EMPIRICAL_AE = Claim(
    name="gaussian_empirical_ae",
    used_by="No rule consumes this claim",
    statement=_GAUSSIAN_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_GIVEN_SPACE,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} (K : ℕ) {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}}
    {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}},
    (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) →
    ∀ {{θ : ℕ → S → Fin d → ℝ}} {{c₀ : Fin d → ℝ}}, {_SCALAR_AE_INPUT} →
    {_EMPIRICAL_AE}
""",
)

NONGAUSSIAN_EMPIRICAL_PROBABILITY = Claim(
    name="nongaussian_empirical_probability",
    used_by="No rule consumes this claim",
    statement=_NG_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_PROBABILITY,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} {_NG_EMPIRICAL_PREFIX} {_WIDTH_SPACES},
    Programs.OuterNG.SmoothPrefix P.encoded K → {_NG_WIDTH_LAW} →
    (∀ a, Programs.CvP μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {{q : ℝ}}, 1 ≤ q →
      Programs.OuterNG.TransportConvergence Rate.ProbRate μ {_EMPIRICAL_DISTANCE}
""",
)

NONGAUSSIAN_EMPIRICAL_COMPLETE = Claim(
    name="nongaussian_empirical_complete",
    used_by="No rule consumes this claim",
    statement=_NG_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_COMPLETE,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} {_NG_EMPIRICAL_PREFIX} {_WIDTH_SPACES},
    Programs.OuterNG.SmoothPrefix P.encoded K → {_NG_WIDTH_LAW} →
    (∀ a, Rate.CvI Rate.SummableRate μ (fun n ω => θ n ω a) (c₀ a)) →
    ∀ {{q : ℝ}}, 1 ≤ q →
      Programs.OuterNG.TransportConvergence Rate.SummableRate μ {_EMPIRICAL_DISTANCE}
""",
)

NONGAUSSIAN_EMPIRICAL_AE = Claim(
    name="nongaussian_empirical_ae",
    used_by="No rule consumes this claim",
    statement=_NG_SETUP + _EMPIRICAL_TARGET + _EMPIRICAL_GIVEN_SPACE,
    terms=(),
    lean_identity=f"""
{_EMPIRICAL_PREFIX} {_NG_EMPIRICAL_PREFIX},
    Programs.OuterNG.SmoothPrefix P.encoded K →
    ∀ {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}} [IsProbabilityMeasure μ]
      {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}},
    {_NG_GIVEN_LAW} →
    ∀ {{θ : ℕ → S → Fin d → ℝ}}, {_SCALAR_AE_INPUT} →
    {_EMPIRICAL_AE}
""",
)


_P74_RATE_SOURCE = (
    "P74 §8, building on TP4b Def. 1.2.5 [TP4b:433], says to “budget arbitrarily small powers”. "
)
_P74_VECTOR_SOURCE = (
    "P74 (V) couples to iid comparison rows with the “joint law of all the vector kets” "
    "(TP4b Thm 4.7.2 / Lemma 4.8.2 [TP4b:thm:scalarless_vMT,lem:otimes_tp_comparison], "
    "Remark 2.6.11 [TP4b:1241-1246]). "
)

COMPLETE_ORDER_IFF_SUBPOWER_ENVELOPE = Claim(
    name="complete_order_iff_subpower_envelope",
    used_by="No rule consumes this claim",
    statement=(_P74_RATE_SOURCE +
               "At any real order a, complete order n^a is equivalent to a single sequence of measurable "
               "exception sets with summable probabilities and a deterministic positive envelope u(n). "
               "Outside these sets, |X_n| ≤ n^a u(n) at every positive width, with n^(-ε) u(n) → 0 "
               "for every ε > 0."),
    terms=(),
    lean_identity="""
∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] (a : ℝ) (X : ∀ n, Ω n → ℝ),
    Programs.OuterRate.CompleteOrder μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ Rate.SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n
""",
)

LOG_COPY_SCALED_MOMENTS = Claim(
    name="log_copy_scaled_moments",
    used_by="No rule consumes this claim",
    statement=(
        "P74 §8 gives a logarithmic copy witness for the rate of TP4b Def. 1.2.5 [TP4b:433] and states "
        "“Even deleting summable-probability events cannot fix this.” With a measurable amplitude in [1,2] "
        "a.s., the executed Gaussian-program Avg copies the amplitude times log(n+1)/√n at positive widths "
        "and has the complete Õ(n^-1/2) rate. Every positive integer absolute moment of its √n-scaled "
        "value still tends to infinity when integrated outside any measurable summable deletion."
    ),
    terms=(),
    lean_identity="""
∀ (amplitude : Programs.OuterAS.CopySpace → ℝ), Measurable amplitude →
    (∀ᵐ ω ∂Programs.OuterAS.copyLaw, amplitude ω ∈ Set.Icc (1 : ℝ) 2) →
    Programs.OuterRate.RootRate (fun _ => Programs.OuterAS.copyLaw) (Programs.OuterNG.logCopy amplitude) ∧
    ∀ (k : ℕ), 0 < k → ∀ B : ℕ → Set Programs.OuterAS.CopySpace, (∀ n, MeasurableSet (B n)) →
      Rate.SummableRate (fun n => Programs.OuterAS.copyLaw (B n)) →
      Tendsto (fun n : ℕ => ∫ ω in (B n)ᶜ, |Real.sqrt n * Programs.OuterNG.logCopy amplitude n ω| ^ k
        ∂Programs.OuterAS.copyLaw) atTop atTop
""",
)

WASSERSTEIN_SAMPLING_COMPARISON = Claim(
    name="wasserstein_sampling_comparison",
    used_by="No rule consumes this claim",
    statement=(_P74_VECTOR_SOURCE +
               "For any two arrays with the same shape and any target row probability law, the first "
               "array's empirical W₂ error to that law is bounded by the normalized Frobenius distance "
               "between paired rows plus the second array's empirical W₂ error to the law."),
    terms=(),
    lean_identity="""
∀ {j n : ℕ} (A B : Fin n → Fin j → ℝ) (ν : Measure (Fin j → ℝ)) [IsProbabilityMeasure ν],
    Programs.OuterNG.wasserstein 2 (Programs.OuterNG.empiricalLaw A) ν ≤
      ENNReal.ofReal (Programs.OuterRate.traceDistance A B) +
        Programs.OuterNG.wasserstein 2 (Programs.OuterNG.empiricalLaw B) ν
""",
)

GAUSSIAN_QUANTIZATION_FLOOR = Claim(
    name="gaussian_quantization_floor",
    used_by="No rule consumes this claim",
    statement=(_P74_VECTOR_SOURCE +
               "For any n rows in dimension d, with n,d > 0, the empirical W_q distance to N(0,I_d) "
               "is at least (1/4)n^(-1/d) for every finite real q ≥ 1. This lower bound holds for "
               "every array, including each realization of the iid Gaussian comparison."),
    terms=(),
    lean_identity="""
∀ {d n : ℕ}, 0 < d → 0 < n → ∀ (A : Fin n → Fin d → ℝ) {q : ℝ}, 1 ≤ q →
    ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤
      Programs.OuterNG.wasserstein q (Programs.OuterNG.empiricalLaw A) (Programs.stdPi d)
""",
)

GAUSSIAN_INPUT_SAMPLING_FLOOR = Claim(
    name="gaussian_input_sampling_floor",
    used_by="No rule consumes this claim",
    statement=(_P74_VECTOR_SOURCE +
               "Three actual Gaussian input columns already have iid N(0,I₃) rows "
               "[TP4b:1101-1105]. Pairing these rows with themselves gives zero paired error. At every "
               "positive width their empirical W₂ distance to N(0,I₃) is at least (1/4)n^(-1/3), "
               "so a paired-row root rate alone cannot give a population empirical W₂ root rate."),
    terms=(),
    lean_identity="""
∀ (M : ℕ) {n : ℕ}, 0 < n →
    MeasurePreserving (Prod.fst : Programs.OuterAS.PrimitiveDraw M 3 n → _)
      (Programs.OuterAS.primitiveLaw M 3 n) (Measure.pi fun _ : Fin n => Programs.stdPi 3) ∧
    ∀ x : Programs.OuterAS.PrimitiveDraw M 3 n, Programs.OuterRate.traceDistance x.1 x.1 = 0 ∧
      ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / 3 : ℝ))) ≤
        Programs.OuterNG.wasserstein 2 (Programs.OuterNG.empiricalLaw x.1) (Programs.stdPi 3)
""",
)

CLAIMS: tuple[Claim, ...] = (
    NEXORT_LANGUAGE, NEXORT_MASTER, NEXORT_WITNESS,
    NEXORT_DETERMINISTIC, NEXORT_TIGHT_MOMENTS, NEXORT_IN_PROBABILITY, NEXORT_COMPLETE,
    NEXORT_AE, NEXORT_AE_EVERY_COUPLING, NEXORT_AS_INIT_NOT_COMPLETE, NEXORT_COPY_PRODUCT_DIVERGES,
    NEXORT_SCALAR_RATE, NEXORT_VECTOR_RATE, NEXORT_SCALAR_RATE_AS, NEXORT_VECTOR_RATE_AS,
    NEXORT_SCALAR_RATE_WITNESS, NEXORT_SHIFTED_AVG_RATE_WITNESS,
    NONGAUSSIAN_MASTER, NONGAUSSIAN_SCALAR_IN_PROBABILITY, NONGAUSSIAN_SCALAR_COMPLETE,
    NONGAUSSIAN_SCALAR_AE, NONGAUSSIAN_SCALAR_LP, NONGAUSSIAN_SCALAR_RATE_AS, NONGAUSSIAN_SCALAR_RATE,
    GAUSSIAN_EMPIRICAL_PROBABILITY, GAUSSIAN_EMPIRICAL_COMPLETE, GAUSSIAN_EMPIRICAL_AE,
    NONGAUSSIAN_EMPIRICAL_PROBABILITY, NONGAUSSIAN_EMPIRICAL_COMPLETE, NONGAUSSIAN_EMPIRICAL_AE,
    COMPLETE_ORDER_IFF_SUBPOWER_ENVELOPE, LOG_COPY_SCALED_MOMENTS, WASSERSTEIN_SAMPLING_COMPARISON,
    GAUSSIAN_QUANTIZATION_FLOOR, GAUSSIAN_INPUT_SAMPLING_FLOOR,
)

__all__ = claim_exports(globals())
