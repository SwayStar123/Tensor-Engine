"""NE⊗OR⊤ programs (Tensor Programs IVb, Thm 2.6.10 [TP4b:1219-1239]): outer nonlinearities of every order.

Lean: statements generated into `formal/TensorEngine/Generated/Outer.lean`; proofs in
`formal/TensorEngine/Proofs/Outer.lean` link to the program proofs. P73 covers readout and empirical
Wasserstein convergence. P74 gives Gaussian coupled-row rates. A quantization floor bounds empirical W_q below.
Thm 2.6.10's scalar conclusions hold with Avg feedback: a.s. and the a.s. root rate in both setups, every
finite real L^p (p ≥ 1) in Setup 2.6.4. Rem 2.6.11's W_q rate holds for smooth-kernel scalars under an L^p initial
rate and fails under the a.s. one; for vectors it holds on Setup 2.6.3, and on 2.6.4 for staged programs.
Lemmas 4.9.2-3's partial bounds hold with Avg feedback, initial scalars fixed.
No rule consumes these claims.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "Outer"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.OuterNG.Rademacher",
                                 "TensorEngine.Proofs.Programs.OuterNG.Staged.Headline",
                                 "TensorEngine.Proofs.Programs.OuterNG.General.Headline",
                                 "TensorEngine.Proofs.Programs.OuterRate.ShiftedAvg",
                                 "TensorEngine.Proofs.Programs.OuterRate.Witness")
LEAN_OPENS = ("MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Programs.OuterAS.copy_values",
    "Programs.OuterAS.complete_inputs_of_all_programs",
    "Programs.OuterAS.nexort_as_init_not_complete",
    "Programs.OuterAS.nexort_copy_product_diverges",
    "Programs.OuterNG.Nexort.compile_exec",
    "Programs.OuterNG.copied_entry_partial",
    "Programs.OuterNG.logCopy_scaled_moments",
    "Programs.OuterNG.wasserstein_sampling_comparison",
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
        "the external scalars to a fixed vector gives convergence in probability of each PL empirical readout "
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

_FEEDBACK_SPACE = """∀ {M V d r : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}"""

NEXORT_AE = Claim(
    name="nexort_ae",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed Gaussian NE⊗OR⊤ program, Avg registers join the scalar tuple read by later jointly PL "
        "kernels on the same draw. If its initial scalars converge a.s. on the given space, all PL readouts "
        "of a fixed terminal prefix converge on one event to their ket expectations at the recursively "
        "computed scalar limits. This covers the Gaussian a.s. scalar clause of TP4b Thm 2.6.10 "
        "[TP4b:1219-1239] and P73 Thm 1.1(ii)."
    ),
    terms=(),
    lean_identity=f"""
{_FEEDBACK_SPACE}
    (H : Programs.OuterNG.ScalarHistory M V d r) (P : Programs.OuterAS.PrimitiveProgram M V r) (K : ℕ),
    (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) →
    ∀ᵐ ω ∂μ, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)) atTop
        (𝓝 (P.encoded.ketAvg f (H.limit c₀)))
""",
)

NEXORT_AE_EVERY_COUPLING = Claim(
    name="nexort_ae_every_coupling",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed NE⊗OR⊤ program with independent Gaussian initial vectors and matrices at each width, "
        "jointly PL kernels of any order and degree, arbitrary reuse and transposes, and no rank hypothesis, "
        "coordinatewise complete convergence of the external scalars gives almost-sure convergence to the frozen "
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
  (∀ᵐ ω ∂Programs.OuterAS.copyLaw,
    Tendsto (fun n => Programs.OuterAS.copyParam Programs.OuterAS.harmonicCutoff n ω) atTop (𝓝 0)) ∧
  Programs.OuterRate.ASRootRate Programs.OuterAS.copyLaw
    (fun n ω => ‖Programs.OuterAS.copyParam Programs.OuterAS.harmonicCutoff n ω‖) ∧
  (∀ᵐ ω ∂Programs.OuterAS.copyLaw,
    Tendsto (fun n => Programs.OuterAS.copyAvg Programs.OuterAS.harmonicCutoff n ω) atTop
    (𝓝 ((Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0))) ∧
  (∀ n, 1 ≤ n → Programs.OuterAS.copyLaw
    {ω | (1 / 2 : ℝ) ≤ |Programs.OuterAS.copyAvg Programs.OuterAS.harmonicCutoff n ω -
    ((Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0)|} = ENNReal.ofReal (1 / ((n : ℝ) + 1))) ∧
  ¬ Rate.CvI Rate.SummableRate (fun _ => Programs.OuterAS.copyLaw)
    (Programs.OuterAS.copyAvg Programs.OuterAS.harmonicCutoff)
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
  Tendsto (fun n => Programs.OuterAS.copyAvg Programs.OuterAS.harmonicCutoff n (ω n)) atTop (𝓝 c)
""",
)

_RATE_LAWS = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) {I : Programs.OuterRate.TailIdeal}
    {μ : ∀ n, Measure (Programs.OuterRate.VectorInput M V d n)},
    (∀ n, (μ n).map Prod.fst = Programs.OuterAS.primitiveLaw M V n) → Programs.OuterRate.RootRate I μ (fun _ x => ‖x.2‖) →"""

_RATE_SPACE = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)
    {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Programs.OuterRate.VectorInput M V d n), (∀ n, Measurable (X n)) →
    (∀ n, (ρ.map (X n)).map Prod.fst = Programs.OuterAS.primitiveLaw M V n) →
    Programs.OuterRate.ASRootRate ρ (fun n ω => ‖(X n ω).2‖) →"""

_RATE_PROGRAM = ("Fix a NE⊗OR⊤ program with Gaussian initial vectors and matrices, jointly PL kernels of any "
                 "order and degree, external scalar slots, and arbitrary matrix reuse and transposes. Setup 2.6.3 [TP4b:1058-1071] "
                 "centres initial scalars at zero WLOG by using θ−c₀ and translating every scalar argument by c₀. ")
_TAIL_IDEAL = ("I is any tail ideal (`TailIdeal`): a rate ideal of some order (`Rate.RateIdeal`), i.e. a class of "
               "null tail-probability sequences closed under domination and sums that contains C/(n+1)^order, e.g. "
               "summable sequences (complete convergence) or O(n^-s) for any s ≥ 1. "
               "The rate in I means: for every ε, δ > 0 the probabilities of absolute error at least δ n^(-1/2+ε) at "
               "positive widths form a sequence in I. ")
_RATE_TEST = "∀ (K : ℕ) {f : (Fin d → ℝ) × (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}, Limits.PLn f L p →"

NEXORT_SCALAR_RATE = Claim(
    name="nexort_scalar_rate",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM + _TAIL_IDEAL +
               "If the initial scalar norm has the Õ(n^-1/2) rate in I around zero, then each jointly PL "
               "average of the scalars and executed rows has that rate around its frozen ket expectation. "
               "The scalars may depend on the matrices."),
    terms=(),
    lean_identity=f"""
{_RATE_LAWS}
    {_RATE_TEST}
    Programs.OuterRate.RootRate I μ fun n x =>
      P.avg (fun u => f (x.2, u)) x.2 x.1 - P.encoded.ketAvg (fun u => f (0, u)) 0
""",
)

NEXORT_VECTOR_RATE = Claim(
    name="nexort_vector_rate",
    used_by="No rule consumes this claim",
    statement=(_RATE_PROGRAM + _TAIL_IDEAL +
               "If the initial scalar norm has the Õ(n^-1/2) rate in I around zero, then at each width the "
               "executed trace of any fixed prefix couples to n iid rows with the joint ket law of its G-vars "
               "and registers. The Frobenius distance divided by √n has the same rate in I across widths. "
               "This is the Gaussian vector comparison of TP4b Thm 4.7.2 and Lemma 4.8.2."),
    terms=(),
    lean_identity=f"""
{_RATE_LAWS}
    ∀ K : ℕ, ∃ π : ∀ n, Measure (Programs.OuterRate.Rows n (K + K) × Programs.OuterRate.Rows n (K + K)),
      (∀ n, (π n).map Prod.fst = (μ n).map (fun x => P.rows K x.2 x.1)) ∧
      (∀ n, (π n).map Prod.snd = Measure.pi fun _ : Fin n => Programs.OuterRate.ketLaw P.encoded 0 K) ∧
      Programs.OuterRate.RootRate I π (fun _ v => Programs.OuterRate.traceDistance v.1 v.2)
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
               "for readouts with external scalars in Setup 2.6.3."),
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
      (∀ n, Q.map (fun z => z.2 n) = Measure.pi fun _ : Fin n => Programs.OuterRate.ketLaw P.encoded 0 K) ∧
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
Programs.OuterRate.RootRate .summable Programs.OuterRate.gaussianMeanLaw Programs.OuterRate.gaussianMean ∧
  (∀ n : ℕ, 0 < n → (Programs.OuterRate.gaussianMeanLaw n).map
    (fun x => Real.sqrt n * Programs.OuterRate.gaussianMean n x) = ProbabilityTheory.gaussianReal 0 1) ∧
  ∀ η : ℝ, 0 < η → ¬ Programs.OuterRate.CompleteOrder .summable Programs.OuterRate.gaussianMeanLaw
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

NEXORT_FEEDBACK_RATE_AS = Claim(
    name="nexort_feedback_rate_as",
    used_by="No rule consumes this claim",
    statement=(
        "For a fixed Gaussian NE⊗OR⊤ program in Setup 2.6.3 [TP4b:1058-1071], Avg registers join the scalar "
        "tuple read by later jointly PL kernels on the same draw. If the initial scalars are a.e. measurable "
        "and their error to a fixed vector is a.s. Õ(n^-1/2) on the given space (TP4b Def 1.2.5 [TP4b:433]), "
        "every PL readout of a fixed terminal prefix has an a.s. Õ(n^-1/2) error to its ket expectation at "
        "the recursively computed scalar limits. This is the Gaussian rate clause of TP4b Thm 2.6.10 "
        "[TP4b:1228-1233]. Each Avg reuses `nexort_scalar_rate_as` after translating the kernels' scalar "
        "slots by the limit. `gaussian_feedback_rate_witness` instantiates it with a nonzero fed-back limit."
    ),
    terms=(),
    lean_identity=f"""
{_FEEDBACK_SPACE}
    (H : Programs.OuterNG.ScalarHistory M V d r) (P : Programs.OuterAS.PrimitiveProgram M V r) (K : ℕ),
    (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) →
    (∀ n, AEMeasurable (θ n) μ) → Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
    ∀ {{f : (Fin (K + K) → ℝ) → ℝ}} {{L : ℝ}} {{p : ℕ}}, Limits.PseudoLipschitz f L p →
      Programs.OuterRate.ASRootRate μ (fun n ω => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω) -
        P.encoded.ketAvg f (H.limit c₀))
""",
)

GAUSSIAN_FEEDBACK_RATE_WITNESS = Claim(
    name="gaussian_feedback_rate_witness",
    used_by="No rule consumes this claim",
    statement=("The program of `rademacher_feedback_witness` on Gaussian primitives (independent N(0,1) "
               "matrix entries at each width, product over widths) with constant zero initial scalar: the "
               "fed-back average c = Avg(1 + g²) has limit 2, and Avg(h²) for h = s B((1+c)1)/√n is within "
               "Õ(n^-1/2) of 9s² a.s. (`nexort_feedback_rate_as`)."),
    terms=(),
    lean_identity="""
∀ s : ℝ, Programs.OuterNG.signHistory.limit 0 0 = 2 ∧
    Programs.OuterRate.ASRootRate Programs.OuterNG.gaussLaw
      (fun n ω => Programs.OuterNG.signEnergy s n (ω n) - 9 * s ^ 2)
""",
)


_NG_SETUP = (
    "Fix an NE⊗OR⊤ program prefix whose kernels are jointly polynomially smooth in their scalar and row "
    "arguments. Its initial vectors have independent standard Gaussian entries, independent of the matrix "
    "entries. The matrix entries are independent, centred, of variance 1/n after normalization, and have "
    "one width- and entry-uniform bound at each absolute moment order after √n rescaling. Entry laws may "
    "vary with the entry and width. The primitive program also bundles a PL certificate for each kernel. "
    "Initial scalars may depend on the draw. Setup 2.6.4 [TP4b:1073-1090]. "
)
_NG_READOUT = "Per readout, with external scalars and a fixed polynomially smooth row test, the target is its ket expectation at the limiting scalars. "
_NG_MOMENTS = ("For the L^p clause only, the initial scalar tuple is a.e. measurable at each width and has "
               "uniform moments of every order over positive widths. ")
_NG_MASTER_SOURCE = "Thm 2.6.10 [TP4b:1219-1239]."
_NG_SCALAR = """∀ {M V d K : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)
    (E : Programs.OuterNG.EntryLaws M) {f : (Fin (K + K) → ℝ) → ℝ} {c₀ : Fin d → ℝ}"""
_WIDTH_SPACES = """{Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → Programs.OuterAS.PrimitiveDraw M V n}
    {θ : ∀ n, Ω n → Fin d → ℝ}"""
_NG_FEEDBACK_SPACE = """∀ {M V d r K : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}
    [IsProbabilityMeasure μ]"""
_SMOOTH_READOUT = """Programs.OuterNG.SmoothPrefix P.encoded K → Programs.Univ.PolySmooth f"""
_NG_WIDTH_LAW = """(∀ n, MeasurePreserving (X n) (μ n) (Programs.OuterNG.drawLaw E V n))"""
_NG_GIVEN_LAW = """(∀ n, MeasurePreserving (X n) μ (Programs.OuterNG.drawLaw E V n))"""
_SCALAR_AE_INPUT = """(∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀))"""

NONGAUSSIAN_MASTER = Claim(
    name="nongaussian_master",
    used_by="No rule consumes this claim",
    statement=(_NG_SETUP + _NG_MOMENTS +
               "Each Avg appends its executed value to the scalar inputs available to later kernels on the "
               "same draw. The limiting register file appends the corresponding ket expectation. A.s. "
               "convergence of the initial tuple gives a.s. convergence of each smooth readout on that space. "
               "An a.s. Õ(n^-1/2) initial error gives the same rate for the readout. With the moment "
               "hypotheses the readout is in L^p at every width and converges in L^p for every finite real "
               "p ≥ 1. " + _NG_MASTER_SOURCE),
    terms=(),
    lean_identity=f"""
{_NG_FEEDBACK_SPACE}
    (H : Programs.OuterNG.ScalarHistory M V d r) (P : Programs.OuterAS.PrimitiveProgram M V r)
    (E : Programs.OuterNG.EntryLaws M) {{f : (Fin (K + K) → ℝ) → ℝ}},
    H.Smooth → {_SMOOTH_READOUT} → {_NG_GIVEN_LAW} → {_SCALAR_AE_INPUT} →
    let y := fun n ω => P.avg f (H.eval (X n ω) (θ n ω)) (X n ω)
    let a := P.encoded.ketAvg f (H.limit c₀)
    (∀ᵐ ω ∂μ, Tendsto (fun n => y n ω) atTop (𝓝 a)) ∧
    (Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
      Programs.OuterRate.ASRootRate μ (fun n ω => y n ω - a)) ∧
    ((∀ n, AEMeasurable (θ n) μ) → Programs.OuterNG.ScalarMoments (fun _ => μ) θ → ∀ p : ℝ, 1 ≤ p →
      (∀ n, MemLp (y n) (ENNReal.ofReal p) μ) ∧
        Tendsto (fun n => eLpNorm (fun ω => y n ω - a) (ENNReal.ofReal p) μ) atTop (𝓝 0))
""",
)

RADEMACHER_FEEDBACK_WITNESS = Claim(
    name="rademacher_feedback_witness",
    used_by="No rule consumes this claim",
    statement=("With independent sign entries B, let g = B1/√n and c = Avg(1 + g²), whose limit is 2. Reuse B "
               "to compute h = s B((1+c)1)/√n. Its ket coordinate is 3|s|ξ for standard normal ξ (|s|ξ with the "
               "feedback removed). On the product space Avg(h²) converges to 9s² a.s. and in every finite "
               "real L^p, p ≥ 1."),
    terms=(),
    lean_identity="""
∀ s : ℝ, Programs.OuterNG.signHistory.limit 0 0 = 2 ∧
    (∀ ξ, Programs.OuterNG.signColumn ((Programs.OuterNG.signMatMul (0 : Fin 2) s).encoded.ketRow
      (Programs.OuterNG.signHistory.limit 0) 1 1 ξ) = 3 * |s| * ξ 0) ∧
    (∀ᵐ ω ∂Programs.OuterNG.signLaw,
      Tendsto (fun n => Programs.OuterNG.signEnergy s n (ω n)) atTop (𝓝 (9 * s ^ 2))) ∧
    ∀ p : ℝ, 1 ≤ p →
      (∀ n, MemLp (fun ω => Programs.OuterNG.signEnergy s n (ω n)) (ENNReal.ofReal p) Programs.OuterNG.signLaw) ∧
      Tendsto (fun n => eLpNorm (fun ω => Programs.OuterNG.signEnergy s n (ω n) - 9 * s ^ 2)
        (ENNReal.ofReal p) Programs.OuterNG.signLaw) atTop (𝓝 0)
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
    Programs.OuterRate.RootRate .summable μ (fun n ω => ‖θ n ω - c₀‖) →
    Programs.OuterRate.RootRate .summable μ (fun n ω => P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀)
""",
)

_EMPIRICAL_PREFIX = """∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d)"""
_NG_EMPIRICAL_PREFIX = """(E : Programs.OuterNG.EntryLaws M) (K : ℕ) {c₀ : Fin d → ℝ}"""
_EMPIRICAL_DISTANCE = """(fun n ω => Programs.OuterNG.empiricalKetDistance P K q c₀ (θ n ω) (X n ω))"""
_GAUSSIAN_SETUP = (
    "Fix an NE⊗OR⊤ program prefix with jointly pseudo-Lipschitz kernels, independent Gaussian initial "
    "vectors with standard Gaussian entries and independent Gaussian matrix entries of variance 1/n after "
    "normalization. Initial scalars may depend on the draw. Setup 2.6.3 [TP4b:1058-1071]. "
)
_EMPIRICAL_TARGET = (
    "Compare the empirical law of all executed rows in the prefix to the population joint ket law at the "
    "limiting scalars in Euclidean W_q. P73 §1 and §2.4 extend Thm 2.6.10 [TP4b:1219-1239] and the "
    "Gaussian vector comparison Thm 4.7.2 / Lemma 4.8.2 [TP4b:5026,5340]. "
)
_EMPIRICAL_PROBABILITY = (
    "With external scalars, coordinatewise convergence in probability gives empirical convergence in "
    "probability for each fixed finite real q ≥ 1."
)
_EMPIRICAL_COMPLETE = (
    "With external scalars, coordinatewise complete convergence gives summable outer probabilities of "
    "empirical deviations at every fixed positive tolerance, for each fixed finite real q ≥ 1."
)
_EMPIRICAL_GIVEN_SPACE = (
    "Avg registers join the scalar tuple read by later kernels on the same draw; the target uses the "
    "recursively computed scalar limits. Almost-sure convergence of the initial scalar tuple gives empirical "
    "convergence a.s. on the given space, on one event for all finite real q ≥ 1. Widths may be dependent. "
    "P73 E1."
)
_FEEDBACK_EMPIRICAL_AE = """∀ᵐ ω ∂μ, ∀ q : ℝ, 1 ≤ q → Tendsto (fun n =>
      Programs.OuterNG.empiricalKetDistance P K q (H.limit c₀) (H.eval (X n ω) (θ n ω)) (X n ω)) atTop (𝓝 0)"""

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
{_FEEDBACK_SPACE}
    (H : Programs.OuterNG.ScalarHistory M V d r) (P : Programs.OuterAS.PrimitiveProgram M V r) (K : ℕ),
    (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) → {_SCALAR_AE_INPUT} →
    {_FEEDBACK_EMPIRICAL_AE}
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
{_FEEDBACK_SPACE}
    [IsProbabilityMeasure μ]
    (H : Programs.OuterNG.ScalarHistory M V d r) (P : Programs.OuterAS.PrimitiveProgram M V r)
    (E : Programs.OuterNG.EntryLaws M) (K : ℕ),
    H.Smooth → Programs.OuterNG.SmoothPrefix P.encoded K → {_NG_GIVEN_LAW} → {_SCALAR_AE_INPUT} →
    {_FEEDBACK_EMPIRICAL_AE}
""",
)


_P74_RATE_SOURCE = (
    "P74 §8, building on TP4b Def. 1.2.5 [TP4b:433], says to “budget arbitrarily small powers”. "
)
_P74_VECTOR_SOURCE = (
    "P74 (V) couples to iid comparison rows with the “joint law of all the vector kets” "
    "(TP4b Thm 4.7.2 / Lemma 4.8.2 [TP4b:5026,5340], "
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
    Programs.OuterRate.CompleteOrder .summable μ a X ↔ ∃ (u : ℕ → ℝ) (B : ∀ n, Set (Ω n)),
      (∀ n, 0 < u n) ∧ (∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε) * u n) atTop (𝓝 0)) ∧
      (∀ n, MeasurableSet (B n)) ∧ Rate.SummableRate (fun n => μ n (B n)) ∧
      ∀ n, 0 < n → ∀ ω ∉ B n, |X n ω| ≤ (n : ℝ) ^ a * u n
""",
)

GAUSSIAN_QUANTIZATION_FLOOR = Claim(
    name="gaussian_quantization_floor",
    used_by="No rule consumes this claim",
    statement=(_P74_VECTOR_SOURCE +
               "For any n rows in dimension d, with n,d > 0, the empirical W_q distance to N(0,I_d) "
               "is at least (1/4)n^(-1/d) for every finite real q ≥ 1. This lower bound holds for "
               "every array. At d=3 even iid Gaussian rows paired with themselves have a population W₂ "
               "error at least (1/4)n^(-1/3). The bound supplies no matching upper rate."),
    terms=(),
    lean_identity="""
∀ {d n : ℕ}, 0 < d → 0 < n → ∀ (A : Fin n → Fin d → ℝ) {q : ℝ}, 1 ≤ q →
    ENNReal.ofReal ((1 / 4 : ℝ) * (n : ℝ) ^ (-(1 / (d : ℝ)))) ≤
      Programs.OuterNG.wasserstein q (Programs.OuterNG.empiricalLaw A) (Programs.stdPi d)
""",
)

_NEXORT_EXEC = "(N.exec (X n ω) (θ n ω)).2"

NEXORT_MASTER_THEOREM = Claim(
    name="nexort_master_theorem",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Thm 2.6.10 [TP4b:1219-1239] for programs in Def 2.6.1's syntax [TP4b:1020-1046] "
        "(`Programs.OuterNG.Nexort`, ψ reading all current vectors and scalars: tp4b 9a#7), run by `Nexort.exec` on "
        "draws of Setup 2.6.3 or 2.6.4 [TP4b:1058-1090] under any coupling of the widths, with initial scalars θ → "
        "c₀ a.s. (c₀ = 0 is the paper's case), and c̊ defined by Def 2.6.5 [TP4b:1097-1130]: `(N.hist "
        "_).KetLimit c₀ v` says each Avg entry of v is E of its slot under some hats and kets, on any probability "
        "space in `Type`, satisfying the clauses (`nexort_ket_law`: Dot read as Rem 2.6.6's normal equations, which "
        "eqn:dotket's E ∂ coefficients solve under a differentiable PL unwinding, so eqn:dotket systems without "
        "such an unwinding are not covered; Init implied by Hat and OuterNonlin) of its compiled prefix `Nexort.prog` "
        "at the earlier entries. The clauses are stated on the compiled program (equal to Def 2.6.1's execution by "
        "`Nexort.compile_exec`): Def 2.6.1's vectors plus a constant-one register per initial vector and a copying "
        "register per MatMul. Such a v exists (it is `(N.hist _).limit c₀`), and for every such v: in both setups "
        "the scalars converge to v a.s., and an a.s. Õ(n^-1/2) initial error (Def 1.2.5 [TP4b:433]) gives the same "
        "for the scalars (Gaussian: θ a.e. measurable). Setup 2.6.4 needs only polynomially smooth ψ; with "
        "a.e.-measurable initial scalars of uniform moments every scalar converges in each real L^p, p ≥ 1, and is "
        "in L^p at positive widths."
    ),
    terms=(),
    lean_identity=f"""
∀ {{M V d a b : ℕ}} {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}}
    {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}} {{θ : ℕ → S → Fin d → ℝ}} {{c₀ : Fin d → ℝ}}
    (N : Programs.OuterNG.Nexort M V d a b), {_SCALAR_AE_INPUT} →
    (∀ hN : N.PL, ∃ v, (N.hist hN).KetLimit c₀ v) ∧ ∀ v : Fin b → ℝ,
    (∀ hN : N.PL, (N.hist hN).KetLimit c₀ v →
      (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) →
      (∀ᵐ ω ∂μ, Tendsto (fun n => {_NEXORT_EXEC}) atTop (𝓝 v)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        Programs.OuterRate.ASRootRate μ (fun n ω => ‖{_NEXORT_EXEC} - v‖))) ∧
    (∀ (E : Programs.OuterNG.EntryLaws M) (hS : N.Smooth), (N.hist hS.pl).KetLimit c₀ v → {_NG_GIVEN_LAW} →
      (∀ᵐ ω ∂μ, Tendsto (fun n => {_NEXORT_EXEC}) atTop (𝓝 v)) ∧
      (Programs.OuterRate.ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        Programs.OuterRate.ASRootRate μ (fun n ω => ‖{_NEXORT_EXEC} - v‖)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → Programs.OuterNG.ScalarMoments (fun _ => μ) θ → ∀ p : ℝ, 1 ≤ p →
        ∀ i : Fin b, (∀ n, 0 < n → MemLp (fun ω => {_NEXORT_EXEC} i) (ENNReal.ofReal p) μ) ∧
          Tendsto (fun n => eLpNorm (fun ω => {_NEXORT_EXEC} i - v i) (ENNReal.ofReal p) μ) atTop (𝓝 0)))
""",
)

NEXORT_KET_CLAUSES = Claim(
    name="nexort_ket_clauses",
    used_by=("No rule consumes this claim; the c̊ of `nexort_ae`, `nexort_feedback_rate_as` and "
             "`nongaussian_master` averages this ket (`ketAvg` at `H.limit c₀`)"),
    statement=(
        "For every primitive NE⊗OR⊤ program P, scalars c and horizon K, the ket row `P.encoded.ketRow c K K ξ`, "
        "ξ ~ N(0, I_K), satisfies each clause of TP4b Def 2.6.5 [TP4b:1097-1130]. Hat (eqn:hatketcovar): some linear "
        "ẑ = zHat ξ is centred Gaussian, E ẑ_i ẑ_j = [same symbol] E x̃^i x̃^j, independent across symbols "
        "(Wᵀ distinct from W, TP4 Def 7.3 [TP4:1473-1508]). Dot (Rem 2.6.6 [TP4b:1147-1170]): line k's normal "
        "equations are solvable, and every solution gives Z_k = ẑ_k + Σ_t a_t x̃^t. A differentiable PL unwinding "
        "x̃^k = Φ(ẑ_<k) exists for order-0 differentiable kernels, so there `nexort_ket_law`'s bridge makes "
        "eqn:dotket's coefficients solve the normal equations; otherwise Dot rests on the normal equations. Init: an "
        "input line has x̃ = 1 and Z = ẑ ~ N(0, 1). OuterNonlin: stage kets are consistent and H_k is `Outer.vlim` "
        "of ψ_k. Avg holds by definition (`ketAvg`). These are the pointwise forms on Lean's latent space; "
        "`nexort_ket_law` states the clauses on any probability space and proves that they fix the kets' law."
    ),
    terms=(),
    lean_identity="""
∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ),
  (∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ), P.HatKet c zHat ∧ ∀ k : Fin K,
    P.DotKet c zHat k ∧
    ((∀ a ≤ (k : ℕ), P.order a = 0 ∧ ∀ w, Differentiable ℝ (fun x => P.lineKernel c a x w)) →
      ∃ Φ, P.Unwinding c zHat k Φ) ∧ P.InitKet c zHat k) ∧
  P.encoded.StageConsistent c K ∧ P.encoded.OuterNonlinKet c K
""",
)

NEXORT_KET_LAW = Claim(
    name="nexort_ket_law",
    used_by="No rule consumes this claim; `nexort_master_theorem` reads its clauses through `KetLimit`",
    statement=(
        "TP4b Def 2.6.5 [TP4b:1097-1130] fixes the kets' law, for every primitive NE⊗OR⊤ program P, scalar tuple "
        "c and horizon K. `P.KetClauses c μ zh Z H` states the clauses for random hats ẑ, G-var kets Z and "
        "register kets H of the lines < K on any probability space, x̃^k = σ_k H_k being the vector line k "
        "multiplies. Hat (eqn:hatketcovar): ẑ is jointly Gaussian and centred, E ẑ_i ẑ_j = [same symbol] E "
        "x̃^i x̃^j (Wᵀ a symbol distinct from W, TP4 Def 7.3 [TP4:1473-1508]). Dot: some solution a of Rem "
        "2.6.6's normal equations [TP4b:1147-1170] gives Z_k = ẑ_k + Σ_t a_t x̃^t a.s. OuterNonlin: H_k = "
        "f(row_k) a.s., f(y) = ∫ ψ_k(y, w) dν^⊗r, ν the law of row_k = (Z_<k, H_<k). Avg: c̊ = E f(Z, H). "
        "Lean's ket (ξ ~ N(0, I_K), ẑ = zHat ξ) satisfies the clauses, and any solution is a.e. measurable with the "
        "joint law of (zHat ξ, `P.encoded.ketRow c K K ξ`), so every Avg of a measurable f equals Lean's `ketAvg f c`. If line "
        "k's x̃ is a.s. Φ(ẑ_<k) with Φ differentiable and PL, eqn:dotket's coefficients a_t = E ∂Φ/∂ẑ_t "
        "solve the normal equations (Stein's lemma), so an eqn:dotket system with such an unwinding satisfies Dot. "
        "Differences from the paper: Dot is read as Rem 2.6.6's normal equations with x the vectors multiplied by "
        "Wᵀ before line k (line k computing Wx), any solution accepted, and eqn:dotket systems are covered only "
        "through that form: those without a differentiable PL unwinding are not covered. Init is not a clause: in the "
        "compiled encoding an initial vector is the hat line of a constant-one register with its own symbol, so Hat "
        "and OuterNonlin give x̃ = 1 and Z = ẑ ~ N(0, 1). The iid copies are a product measure; c is any tuple "
        "(the paper's initial c̊ = 0 is one case); no measurability or moment hypothesis is put on Z or H."
    ),
    terms=(),
    lean_identity="""
∀ {M V d : ℕ} (P : Programs.OuterAS.PrimitiveProgram M V d) (c : Fin d → ℝ) (K : ℕ),
  (∃ zHat : (Fin K → ℝ) →L[ℝ] (Fin K → ℝ),
    P.KetClauses c (Programs.stdPi K) zHat (fun ξ k => P.encoded.ketRow c K K ξ (Fin.castAdd K k))
      (fun ξ k => P.encoded.ketRow c K K ξ (Fin.natAdd K k)) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
      P.KetClauses c μ zh Z H →
        μ.map (fun ω => (zh ω, Fin.append (Z ω) (H ω))) =
          (Programs.stdPi K).map (fun ξ => (zHat ξ, P.encoded.ketRow c K K ξ)) ∧
        AEMeasurable (fun ω => (zh ω, Fin.append (Z ω) (H ω))) μ ∧
        ∀ f : (Fin (K + K) → ℝ) → ℝ, Measurable f →
          ∫ ω, f (Fin.append (Z ω) (H ω)) ∂μ = P.encoded.ketAvg f c) ∧
  ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (zh Z H : Ω → Fin K → ℝ),
    P.HatClauses μ zh H → ∀ (k : Fin K) (Φ : (Fin k → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz Φ L p → Differentiable ℝ Φ →
      (∀ᵐ ω ∂μ, P.xt (H ω) k = Φ fun j => zh ω (j.castLE k.isLt.le)) →
      P.KetDotSum μ zh Z H k
        (fun t => ∫ ω, fderiv ℝ Φ (fun j => zh ω (j.castLE k.isLt.le)) (Pi.single t 1) ∂μ) →
      P.DotClause μ zh Z H k
""",
)

_REM_2_6_11 = (
    "TP4b Rem 2.6.11 [TP4b:1241-1246] says the laws of the scalars “almost” converge to δ at c̊ in Wasserstein "
    "distance at rate Õ(n^-1/2) when the initial scalars are Õ(n^-1/2); §sec:Wasserstein_dequiv [TP4b:4413-4423] "
    "calls this moral, since W_2 measures expected movement and Õ (Def 1.2.5 [TP4b:433]) is almost sure, and says "
    "Õ via expectations would sidestep it. The remark is about laws, not empirical measures. "
)
_LP_RATE = "Programs.OuterNG.LpRootRate"
_COPY_KET = "(Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded.ketAvg (K := 1) Programs.OuterAS.copyTest 0"

NEXORT_WASSERSTEIN_WITNESS = Claim(
    name="nexort_wasserstein_witness",
    used_by="No rule consumes this claim",
    statement=(_REM_2_6_11 +
               "Under Def 1.2.5 the rate fails (tp4b 9a#30). In the Gaussian copy program of "
               "`nexort_as_init_not_complete` (PL and polynomially smooth test, smooth prefix, Setup 2.6.3 draws) "
               "the bounded initial scalar 1{0 < U ≤ 1/log(n+3)} and its Avg are a.s. Õ(n^-1/2), yet for every "
               "finite real q ≥ 1 and n ≥ 1 the Avg's law is at W_q distance exactly log(n+3)^(-1/q) from δ at its "
               "ket value, and n^ε log(n+3)^(-1/q) → ∞ for every ε > 0: no power rate holds. The program is the pure "
               "copy program: it refutes the literal a.s.-Õ reading, not the rate for an interacting program."),
    terms=(),
    lean_identity=f"""
Limits.PseudoLipschitz Programs.OuterAS.copyTest 1 0 ∧
  Programs.OuterNG.SmoothPrefix (Programs.OuterAS.copyProgram 1 0 (0 : Fin 1)).encoded 1 ∧
  Programs.Univ.PolySmooth Programs.OuterAS.copyTest ∧
  (∀ n, MeasurePreserving (fun ω : Programs.OuterAS.CopySpace => ω.2 n) Programs.OuterAS.copyLaw
    (Programs.OuterAS.primitiveLaw 1 0 n)) ∧
  Programs.OuterRate.ASRootRate Programs.OuterAS.copyLaw
    (fun n ω => ‖Programs.OuterAS.copyParam Programs.OuterNG.logCutoff n ω‖) ∧
  Programs.OuterRate.ASRootRate Programs.OuterAS.copyLaw
    (fun n ω => Programs.OuterAS.copyAvg Programs.OuterNG.logCutoff n ω - {_COPY_KET}) ∧
  ∀ q : ℝ, 1 ≤ q →
    (∀ n, 1 ≤ n → Programs.OuterNG.wasserstein q
        (Programs.OuterAS.copyLaw.map fun ω (_ : Fin 1) => Programs.OuterAS.copyAvg Programs.OuterNG.logCutoff n ω)
        (Measure.dirac fun _ => {_COPY_KET}) =
      ENNReal.ofReal (Real.log ((n : ℝ) + 3) ^ (-(1 / q)))) ∧
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ℝ) ^ ε * Real.log ((n : ℝ) + 3) ^ (-(1 / q))) atTop atTop
""",
)

_W_WITNESS = (
    " Witness for the program hypotheses: nexort_vector_wasserstein_nongaussian_witness's `tanhMlp` (polynomially "
    "smooth, hence PL by `Nexort.Smooth.pl`; a fed-back Avg; θ = 1 + n^-1/2 at an L^p root rate; KetLimit at "
    "`hist.limit 1`)")

NEXORT_SCALAR_WASSERSTEIN = Claim(
    name="nexort_scalar_wasserstein",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Rem 2.6.11 [TP4b:1241-1246] (see nexort_wasserstein_witness) with Õ read in every L^p, one reading of the "
        "expectation-based Õ the paper suggests [TP4b:4420-4421] (`LpRootRate`: n^(1/2-ε) ‖·‖_p → 0 for all real p ≥ 1, ε > 0), for scalars: for a polynomially smooth "
        "Def 2.6.1 program (Avg feedback included) on Setup 2.6.4 draws (which contain Setup 2.6.3), under any "
        "coupling of the widths and of scalars and draw, with a.e.-measurable initial scalars Õ(n^-1/2) around c₀ "
        "and any v satisfying Def 2.6.5's clauses at c₀ (`KetLimit`, inhabited by nexort_ket_clauses / nexort_master_theorem), the scalars are Õ(n^-1/2) "
        "around v and their law is within Õ(n^-1/2) of δ_v in W_q for every finite real q ≥ 1. Differences: every "
        "W_q, not only W_2; the L^p hypothesis replaces Def 1.2.5's a.s. Õ (some strengthening is needed: "
        "nexort_wasserstein_witness); kernels are polynomially smooth (PL kernels on Setup 2.6.3: "
        "nexort_pl_wasserstein; vectors: nexort_vector_wasserstein)." + _W_WITNESS + ", on Setup 2.6.4's "
        "`rademacherEntries`."),
    terms=(),
    lean_identity=f"""
∀ {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}} {{M V d : ℕ}} (E : Programs.OuterNG.EntryLaws M)
    {{c₀ : Fin d → ℝ}} [IsProbabilityMeasure μ] {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}}
    {{θ : ℕ → S → Fin d → ℝ}} {{a b : ℕ}} (N : Programs.OuterNG.Nexort M V d a b) (hS : N.Smooth),
    {_NG_GIVEN_LAW} → (∀ n, AEMeasurable (θ n) μ) → {_LP_RATE} μ (fun n ω => ‖θ n ω - c₀‖) →
    ∀ {{v : Fin b → ℝ}}, (N.hist hS.pl).KetLimit c₀ v →
      {_LP_RATE} μ (fun n ω => ‖{_NEXORT_EXEC} - v‖) ∧
        ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) *
          Programs.OuterNG.wasserstein q (μ.map fun ω => {_NEXORT_EXEC}) (Measure.dirac v)) atTop (𝓝 0)
""",
)

_PL_GIVEN = f"""∀ {{M V d : ℕ}} {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}} [IsProbabilityMeasure μ]
    {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}} {{θ : ℕ → S → Fin d → ℝ}} {{c₀ : Fin d → ℝ}} {{a b : ℕ}}
    (N : Programs.OuterNG.Nexort M V d a b) (hN : N.PL),
    (∀ n, MeasurePreserving (X n) μ (Programs.OuterAS.primitiveLaw M V n)) → (∀ n, AEMeasurable (θ n) μ) →
    {_LP_RATE} μ (fun n ω => ‖θ n ω - c₀‖) → ∀ {{v : Fin b → ℝ}}, (N.hist hN).KetLimit c₀ v →"""

NEXORT_PL_WASSERSTEIN = Claim(
    name="nexort_pl_wasserstein",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Rem 2.6.11 [TP4b:1241-1246] for the scalars of PL programs, with Õ read in every L^p as the paper's "
        "fix [TP4b:4420-4421] (`LpRootRate`): for a Def 2.6.1 program with PL kernels (Avg feedback included) on "
        "Setup 2.6.3 draws under any coupling of the widths, with a.e.-measurable initial scalars Õ(n^-1/2) around "
        "c₀ and any v satisfying Def 2.6.5's clauses at c₀ (`KetLimit`), the scalars are Õ(n^-1/2) around v and "
        "their law is within Õ(n^-1/2) of δ_v in W_q for every finite real q ≥ 1. Differences: (+) every W_q, not "
        "only W_2; (+) any coupling of scalars and draw; (=) Õ is n^(-1/2+ε) for every ε > 0; (=) "
        "Setup 2.6.4 (polynomially smooth kernels) is nexort_scalar_wasserstein; (−) the initial Õ is read in L^p, "
        "not Def 1.2.5's a.s. sense (needed: nexort_wasserstein_witness)." + _W_WITNESS + "."),
    terms=(),
    lean_identity=f"""
{_PL_GIVEN}
      {_LP_RATE} μ (fun n ω => ‖{_NEXORT_EXEC} - v‖) ∧
        ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε → Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) *
          Programs.OuterNG.wasserstein q (μ.map fun ω => {_NEXORT_EXEC}) (Measure.dirac v)) atTop (𝓝 0)
""",
)

NEXORT_VECTOR_WASSERSTEIN = Claim(
    name="nexort_vector_wasserstein",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Rem 2.6.11's vector half [TP4b:1244-1246] in its Wasserstein reading [TP4b:4413-4423], with "
        "Õ read in every L^p as the paper's fix [TP4b:4420-4421]: for a Def 2.6.1 program with PL kernels (Avg "
        "feedback included) on Setup 2.6.3 draws under any coupling of the widths, with a.e.-measurable initial "
        "scalars Õ(n^-1/2) around c₀, any v satisfying Def 2.6.5's clauses at c₀ (`KetLimit`) and any hats and kets "
        "ẑ, Z, H satisfying the clauses of the compiled program at v on any probability space (`KetClauses`, "
        "nexort_ket_law), the law of the n × a array of executed vectors is within Õ(n^-1/2) of n iid copies of "
        "the kets' joint law (each vector's G-var or register ket, `Nexort.col`) in W_q for the metric "
        "√⟨‖x_α − y_α‖²⟩_α (`tensorWasserstein`), for every finite real q ≥ 1. Differences: (+) every W_q, not only "
        "W_2; (+) any coupling of scalars and draw; (=) Õ is n^(-1/2+ε) for every ε > 0; (−) the "
        "initial Õ is read in L^p (as for the scalars); (−) Setup 2.6.4 only for staged programs "
        "(nexort_vector_wasserstein_nongaussian)." + _W_WITNESS + "."),
    terms=(),
    lean_identity=f"""
{_PL_GIVEN}
      ∀ {{Ω : Type*}} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ] {{zh Z H : Ω → Fin a → ℝ}},
      (N.prog hN).KetClauses v ρ zh Z H → ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * Programs.OuterNG.tensorWasserstein q
          (μ.map fun ω => (N.exec (X n ω) (θ n ω)).1)
          (Measure.pi fun _ : Fin n => ρ.map fun ω j => Fin.append (Z ω) (H ω) (N.col j))) atTop (𝓝 0)
""",
)

_STAGED = (
    "staged programs (`Nexort.Staged`): each matrix is used by consecutive MatMuls (Avgs may interleave), in one "
    "orientation, on vectors computed before its first use; reuse on its own outputs, both orientations, tied weights "
    "and backward passes are excluded (tp4b 9a#31), and so are uses separated by another vector instruction")

NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN = Claim(
    name="nexort_vector_wasserstein_nongaussian",
    used_by="No rule consumes this claim",
    statement=(
        "nexort_vector_wasserstein on Setup 2.6.4 [TP4b:1073-1090] (TP4b Rem 2.6.11's vector half [TP4b:1244-1246] "
        "in its Wasserstein reading [TP4b:4413-4423], Õ read in every L^p, one reading of the expectation-based Õ the paper suggests "
        "[TP4b:4420-4421]), for " + _STAGED + ". "
        "For a staged Def 2.6.1 program with polynomially smooth kernels (Avg feedback included) on Setup 2.6.4 draws "
        "(`EntryLaws`, `drawLaw`) under any coupling of the widths, with a.e.-measurable initial scalars Õ(n^-1/2) "
        "around c₀, any v satisfying Def 2.6.5's clauses at c₀ (`KetLimit`) and any ẑ, Z, H satisfying the compiled "
        "program's clauses at v (`KetClauses`), the law of the n × a array of executed vectors is within Õ(n^-1/2) "
        "of n iid copies of the kets' joint law (`Nexort.col`) in the tensor W_q (`tensorWasserstein`), for every "
        "finite real q ≥ 1. TP4b does not prove it (tp4b 9a#31). Differences: (+) every W_q, not only W_2; (+) any coupling of scalars and draw; "
        "(=) Õ is n^(-1/2+ε) for every ε > 0; (=) polynomially smooth kernels, Setup 2.6.4's own (4*); (−) the "
        "initial Õ is read in L^p (as for the scalars); (−) staged programs only (non-vacuous: "
        "nexort_vector_wasserstein_nongaussian_witness)."),
    terms=(),
    lean_identity=f"""
∀ {{M V d : ℕ}} {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}} [IsProbabilityMeasure μ]
    {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}} {{θ : ℕ → S → Fin d → ℝ}} {{c₀ : Fin d → ℝ}} {{a b : ℕ}}
    (N : Programs.OuterNG.Nexort M V d a b) (hS : N.Smooth), N.Staged → ∀ (E : Programs.OuterNG.EntryLaws M),
    {_NG_GIVEN_LAW} → (∀ n, AEMeasurable (θ n) μ) → {_LP_RATE} μ (fun n ω => ‖θ n ω - c₀‖) →
    ∀ {{v : Fin b → ℝ}}, (N.hist hS.pl).KetLimit c₀ v →
      ∀ {{Ω : Type*}} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ] {{zh Z H : Ω → Fin a → ℝ}},
      (N.prog hS.pl).KetClauses v ρ zh Z H → ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * Programs.OuterNG.tensorWasserstein q
          (μ.map fun ω => (N.exec (X n ω) (θ n ω)).1)
          (Measure.pi fun _ : Fin n => ρ.map fun ω j => Fin.append (Z ω) (H ω) (N.col j))) atTop (𝓝 0)
""",
)

_TANH_MLP = "Programs.OuterNG.tanhMlp"

NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_WITNESS = Claim(
    name="nexort_vector_wasserstein_nongaussian_witness",
    used_by="No rule consumes this claim",
    statement=(
        "Non-vacuity of nexort_vector_wasserstein_nongaussian, the 2-layer tanh MLP witness (`tanhMlp`): one "
        "Gaussian input vector x and one initial scalar θ (d = 1); h₁ = W₀x; the Avg of h₁ fed back as a scalar; "
        "h₂ = tanh(h₁ + Avg h₁ + θ); then W₁ᵀh₂ and W₁ᵀh₁ (W₁ used twice, in one orientation (transposed), consecutively). It is polynomially smooth "
        "and staged, and with independent Rademacher sign entries (`rademacherEntries`) on the product of the width "
        "laws and θ = 1 + n^-1/2 (→ c₀ = 1 at an L^p root rate) its executed vectors are within Õ(n^-1/2) of n iid "
        "copies of Lean's ket law (`ketLaw`) at the scalars' limit in the tensor W_q for every finite real q ≥ 1. "
        "Not instantiated: a random initial scalar, a matrix in both orientations or reused on its own outputs."),
    terms=(),
    lean_identity=f"""
{_TANH_MLP}.Smooth ∧ {_TANH_MLP}.Staged ∧ ∀ (h : {_TANH_MLP}.PL) (q : ℝ), 1 ≤ q → ∀ ε : ℝ, 0 < ε →
  Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * Programs.OuterNG.tensorWasserstein q
    ((Measure.infinitePi fun n => Programs.OuterNG.drawLaw (Programs.OuterNG.rademacherEntries 2) 1 n).map
      fun x => ({_TANH_MLP}.exec (x n) fun _ => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))).1)
    (Measure.pi fun _ : Fin n =>
      (Programs.OuterRate.ketLaw ({_TANH_MLP}.prog h).encoded (({_TANH_MLP}.hist h).limit 1) 5).map
        fun u j => u ({_TANH_MLP}.col j))) atTop (𝓝 0)
""",
)

_PARTIALS_SETUP = (
    "for a family of Def 2.6.1 programs N t of one shape (instructions, matrices, transposes, read vectors, "
    "OuterNonlin arities; Avg feedback included) whose OuterNonlins share one smoothness profile "
    "(`Nexort.SmoothFam`: one polynomial bound per derivative order, common to every label t; e.g. an OuterNonlin "
    "dilated by every s ∈ [0, 1], `Nexort.SmoothFam.dilate`, `PolySmooth.dilate`), with fixed initial scalars c. "
    "The draw is the entry array Idx((M+1)+V) n: the M matrices, a dummy matrix at index M that `readDraw` "
    "discards, and the V blocks whose row sums are the initial vectors. `spd es` takes √n ∂/∂W̃ along each listed "
    "entry of the standardized array (the paper's ∂/∂W for variance-1/n entries), total derivatives through every "
    "fed-back scalar. For each jet order R and moment order q there are C, D such that for every label t, every "
    "width n, every independent entry law in the moment class m (`InClass`, variance ≤ 1), every c")
_PARTIALS_DIFFS = (
    "(+) derivatives also along initial-vector blocks of any class-m law; (+) an explicit polynomial in c, every "
    "width; (=) ν₂ = 1 (general ν₂ by rescaling, sketched); (=) obliviousness [TP4b:5469,5495] (nongaussian_tp "
    "Def J.1) items 1 and 2; (−) item 3b only for C^∞ families with one all-order profile, 3a only through the whole "
    "moment sequence, 3d not shown; (−) natural moment orders (real p by Lyapunov); (−) initial scalars held fixed "
    "(a scalar reading a matrix entry breaks Lemma 4.9.3: tp4b 9a#27, `copied_entry_partial`).")
_PARTIALS_SPACE = """∀ {M V d a b : ℕ} {τ : Type} {N : τ → Programs.OuterNG.Nexort M V d a b},
    Programs.OuterNG.Nexort.SmoothFam N →"""
_PARTIALS_LAWS = """∃ (C : ℝ) (D : ℕ), ∀ (t : τ) n (ν : Programs.Idx ((M + 1) + V) n → Measure ℝ),
      (∀ e, Programs.Univ.InClass m (ν e)) →"""

NEXORT_SCALAR_PARTIALS = Claim(
    name="nexort_scalar_partials",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Lemma 4.9.3 [TP4b:5484-5498] (E|∂^𝒫 c|^p = O(n^-p) for nonempty 𝒫 and every scalar c) "
        + _PARTIALS_SETUP + " and every entry list es of length ≤ R, every scalar's jet along es has q-th absolute "
        "moment ≤ C(1+‖c‖)^D, and its jet along e :: es at most C(1+‖c‖)^D/n^q (trivial for an initial scalar, "
        "whose entry derivatives vanish). Proof: by induction over the program (`Nexort.SmoothFam.regular`), every "
        "scalar is a tame family of c whose n-scaled entry derivatives are tame, closed under Avg by the rows' "
        "pull. Differences: " + _PARTIALS_DIFFS),
    terms=(),
    lean_identity=f"""
{_PARTIALS_SPACE} ∀ (m : ℕ → ℝ) (i : Fin b) (R q : ℕ),
    {_PARTIALS_LAWS}
      ∀ (c : Fin d → ℝ) (es : List (Programs.Idx ((M + 1) + V) n)), es.length ≤ R →
        Programs.Univ.MomLe (Programs.Univ.prodLaw ν)
            (Programs.Univ.spd es (fun W => ((N t).exec (Programs.OuterNG.readDraw W) c).2 i)) q
            (C * (1 + ‖c‖) ^ D) ∧
          ∀ e, Programs.Univ.MomLe (Programs.Univ.prodLaw ν)
            (Programs.Univ.spd (e :: es) (fun W => ((N t).exec (Programs.OuterNG.readDraw W) c).2 i)) q
            (C * (1 + ‖c‖) ^ D / (n : ℝ) ^ q)
""",
)

NEXORT_VECTOR_PARTIALS = Claim(
    name="nexort_vector_partials",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Lemma 4.9.2 [TP4b:5460-5474] (sup over α ∈ [n]^r of E|∂^𝒫 ψ(g_α₁; …; g_α_r; c)|^p = O(1) for "
        "polynomially smooth ψ) " + _PARTIALS_SETUP + ", every multi-index α ∈ [n]^r (diagonals included) and every "
        "entry list of length ≤ R, the jet of ψ t (x_α₁; …; x_α_r; scalars) (`outerArg`: every vector's row, then the "
        "program's scalars), ψ t sharing the profile too (`PolySmoothFam`), has q-th absolute moment ≤ C(1+‖c‖)^D. "
        "Proof: every vector is row-regular (`Nexort.SmoothFam.regular`: `regular_matvec`, and `regular_outer`, "
        "whose Avg-feedback pull term is an average times a scalar's gain). Differences: " + _PARTIALS_DIFFS),
    terms=(),
    lean_identity=f"""
∀ {{M V d r a b : ℕ}} {{τ : Type}} {{N : τ → Programs.OuterNG.Nexort M V d a b}}, Programs.OuterNG.Nexort.SmoothFam N →
  ∀ {{ψ : τ → (Fin (r * a + b) → ℝ) → ℝ}}, Programs.Univ.PolySmoothFam ψ → ∀ (m : ℕ → ℝ) (R q : ℕ),
    {_PARTIALS_LAWS}
      ∀ (c : Fin d → ℝ) (α : Fin r → Fin n) (es : List (Programs.Idx ((M + 1) + V) n)), es.length ≤ R →
        Programs.Univ.MomLe (Programs.Univ.prodLaw ν) (Programs.Univ.spd es (fun W =>
          ψ t (Programs.OuterNG.outerArg (fun s => ((N t).exec (Programs.OuterNG.readDraw W) c).1 (α s))
            ((N t).exec (Programs.OuterNG.readDraw W) c).2))) q (C * (1 + ‖c‖) ^ D)
""",
)

_JET_LINTEGRAL = """∫⁻ z, ENNReal.ofReal (|Programs.Univ.spd {jet} (fun W => ((N t).exec (Programs.OuterNG.readDraw W) z.1).2 i) z.2| ^ q)
            ∂ρ.prod (Programs.Univ.prodLaw ν)"""

NEXORT_SCALAR_PARTIALS_RANDOM = Claim(
    name="nexort_scalar_partials_random",
    used_by="No rule consumes this claim",
    statement=(
        "nexort_scalar_partials with random initial scalars θ independent of the draw: ρ is any measure on the "
        "initial scalars (not necessarily a probability, no s-finiteness), integrated against ρ.prod (entry laws). "
        "For each R, q there are C, D such that every jet of length ≤ R of every scalar has ∫|jet|^q ≤ "
        "C ∫(1+‖θ‖)^D dρ, and ≤ C ∫(1+‖θ‖)^D dρ / n^q after one more entry, as lower Lebesgue integrals: the bound "
        "may be ∞; no integrability is assumed. The integrand is jointly measurable (smooth in (θ, W)); the proof "
        "is Tonelli's inequality for Mathlib's product, which needs neither that nor s-finiteness of ρ (only of the "
        "probability entry law). The constant depends on the initial scalars only through one moment, item 3c of "
        "nongaussian_tp Def J.1 (TP4b: Defn I.1), uniformly over the program family. Differences from Lemma 4.9.3 as "
        "for nexort_scalar_partials except the last item (initial scalars held fixed); θ "
        "independent of the matrices is the reading under which the lemma holds (tp4b 9a#27)."),
    terms=(),
    lean_identity=f"""
{_PARTIALS_SPACE} ∀ (m : ℕ → ℝ) (i : Fin b) (R q : ℕ),
    {_PARTIALS_LAWS}
      ∀ (ρ : Measure (Fin d → ℝ)) (es : List (Programs.Idx ((M + 1) + V) n)), es.length ≤ R →
        {_JET_LINTEGRAL.format(jet="es")} ≤
            ENNReal.ofReal C * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ ∧
        ∀ e, {_JET_LINTEGRAL.format(jet="(e :: es)")} ≤
            ENNReal.ofReal (C / (n : ℝ) ^ q) * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ
""",
)

NEXORT_VECTOR_PARTIALS_RANDOM = Claim(
    name="nexort_vector_partials_random",
    used_by="No rule consumes this claim",
    statement=(
        "nexort_vector_partials with random initial scalars θ independent of the draw, as nexort_scalar_partials_random "
        "(ρ any measure, lower Lebesgue integrals against ρ.prod (entry laws), Tonelli): every jet of length ≤ R of "
        "ψ t (x_α₁; …; x_α_r; scalars) has ∫|jet|^q ≤ C ∫(1+‖θ‖)^D dρ, for every multi-index α. The bound may be ∞: no integrability of "
        "θ's D-th moment is assumed, and ρ need not be a probability. C, D depend only on (R, q) and the family's profile, "
        "not on ρ, n, α or t; the initial scalars enter only through one moment (Def J.1 item 3c). No "
        "non-vacuity witness; the conclusion is vacuous for ρ without a D-th moment."),
    terms=(),
    lean_identity=f"""
∀ {{M V d r a b : ℕ}} {{τ : Type}} {{N : τ → Programs.OuterNG.Nexort M V d a b}}, Programs.OuterNG.Nexort.SmoothFam N →
  ∀ {{ψ : τ → (Fin (r * a + b) → ℝ) → ℝ}}, Programs.Univ.PolySmoothFam ψ → ∀ (m : ℕ → ℝ) (R q : ℕ),
    {_PARTIALS_LAWS}
      ∀ (ρ : Measure (Fin d → ℝ)) (α : Fin r → Fin n) (es : List (Programs.Idx ((M + 1) + V) n)), es.length ≤ R →
        ∫⁻ z, ENNReal.ofReal (|Programs.Univ.spd es (fun W => ψ t (Programs.OuterNG.outerArg
          (fun s => ((N t).exec (Programs.OuterNG.readDraw W) z.1).1 (α s))
          ((N t).exec (Programs.OuterNG.readDraw W) z.1).2)) z.2| ^ q) ∂ρ.prod (Programs.Univ.prodLaw ν) ≤
            ENNReal.ofReal C * ∫⁻ θ, ENNReal.ofReal ((1 + ‖θ‖) ^ D) ∂ρ
""",
)

_TRANSCRIPT = "Programs.OuterNG.Transcript"
_OUTER_NG = "Programs.OuterNG"
_FROZEN_PREFIX = f"""∀ {{M V d : ℕ}} (P : Programs.OuterAS.PrimitiveProgram M V d) {{K : ℕ}},
  {_OUTER_NG}.SmoothPrefix P.encoded K → ∀ (E : {_OUTER_NG}.EntryLaws M) (c : Fin d → ℝ),
  {_OUTER_NG}.NonDegenerateKets P K c →"""

TRANSCRIPT_THEOREM_B = Claim(
    name="transcript_theorem_B",
    used_by="The conditional and marked trace-cost statements",
    statement=(
        "Theorem B: for a fixed nondegenerate smooth prefix, the original non-Gaussian and Gaussian MatMul "
        "transcripts admit couplings with the same initial Gaussian input on both sides and the exact two marked "
        "marginals. The normalized trace cost is O(n^(-1/2+δ)) in every real L^p, p ≥ 1, for every δ > 0."),
    terms=(),
    lean_identity=f"""
{_FROZEN_PREFIX} ∀ {{p δ : ℝ}}, 1 ≤ p → 0 < δ →
  {_TRANSCRIPT}.MarkedRate V K (fun n => {_TRANSCRIPT}.markedOutputs P K c ({_OUTER_NG}.drawLaw E V n))
    (fun n => {_TRANSCRIPT}.markedOutputs P K c (Programs.OuterAS.primitiveLaw M V n)) p δ
""",
)

TRANSCRIPT_THEOREM_T = Claim(
    name="transcript_theorem_T",
    used_by="Replay against the coupled MatMul outputs",
    statement=(
        "Theorem T, marked form: at fixed scalars, a smooth nondegenerate prefix has one law of the shared initial "
        "input and two MatMul transcripts. Its two marked marginals are exact at every width, and its normalized "
        "trace distance has L^p norm O(n^(-1/2+δ)) for any real p ≥ 1 and any δ > 0."),
    terms=(),
    lean_identity=f"""
{_FROZEN_PREFIX} ∀ {{p δ : ℝ}}, 1 ≤ p → 0 < δ →
  ∃ (π : ∀ n, Measure ((Fin n → Fin V → ℝ) × Programs.OuterRate.Rows n K × Programs.OuterRate.Rows n K))
      (C : ℝ),
    (∀ n, IsProbabilityMeasure (π n)) ∧
    (∀ n, (π n).map (fun z => (z.1, z.2.1)) =
      ({_OUTER_NG}.drawLaw E V n).map fun x => (x.1, {_OUTER_NG}.matMulOutputs P K c x)) ∧
    (∀ n, (π n).map (fun z => (z.1, z.2.2)) =
      (Programs.OuterAS.primitiveLaw M V n).map fun x => (x.1, {_OUTER_NG}.matMulOutputs P K c x)) ∧
    (∀ᶠ n in atTop, eLpNorm (fun z => Programs.OuterRate.traceDistance z.2.1 z.2.2) (ENNReal.ofReal p) (π n) ≤
      ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)))
""",
)

TRANSCRIPT_THEOREM_T_COND = Claim(
    name="transcript_theorem_T_cond",
    used_by="No rule consumes this claim",
    statement=(
        "Theorem T, conditional form: at fixed scalars, outside a measurable set of initial Gaussian inputs "
        "with probability O(n^-M) for any chosen natural M, the conditional non-Gaussian and Gaussian MatMul "
        "transcript laws of a smooth nondegenerate prefix are at tensor W_q distance at most O(n^(-1/2+δ)) "
        "for any real q ≥ 1 and δ > 0. The exceptional set may depend on these parameters."),
    terms=(),
    lean_identity=f"""
{_FROZEN_PREFIX} ∀ {{q δ : ℝ}}, 1 ≤ q → 0 < δ → ∀ M_pow : ℕ,
  ∃ (B : ∀ n, Set (Fin n → Fin V → ℝ)) (C_B C : ℝ),
    (∀ n, MeasurableSet (B n)) ∧
    (∀ᶠ n in atTop, (Measure.pi fun _ : Fin n => Programs.stdPi V) (B n) ≤
      ENNReal.ofReal (C_B * (n : ℝ) ^ (-(M_pow : ℝ)))) ∧
    (∀ᶠ n in atTop, ∀ x₀ ∉ B n, {_OUTER_NG}.tensorWasserstein q
      ((Programs.Univ.prodLaw (E.law n)).map fun W => {_OUTER_NG}.matMulOutputs P K c (x₀, W))
      ((Programs.matsLaw M n).map fun G => {_OUTER_NG}.matMulOutputs P K c (x₀, G)) ≤
        ENNReal.ofReal (C * (n : ℝ) ^ (-(1 / 2 : ℝ) + δ)))
""",
)

NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_GENERAL = Claim(
    name="nexort_vector_wasserstein_nongaussian_general",
    used_by="No rule consumes this claim",
    statement=(
        "TP4b Remark 2.6.11, vector half, for every smooth program of Definition 2.6.1 with Setup 2.6.4 draws. "
        "Matrix reuse, including both orientations and use on its own outputs, is unrestricted. For a.e.-measurable "
        "initial scalars at an L^p root rate around c₀, the executed vectors' law is within Õ(n^-1/2) in tensor "
        "W_q of the product of the selected joint ket law, for every finite real q ≥ 1. Widths and scalars may "
        "be coupled arbitrarily. The ket clauses and the polynomial smoothness condition are explicit."),
    terms=(),
    lean_identity=f"""
∀ {{M V d : ℕ}} {{S : Type*}} [MeasurableSpace S] {{μ : Measure S}} [IsProbabilityMeasure μ]
    {{X : ∀ n, S → Programs.OuterAS.PrimitiveDraw M V n}} {{θ : ℕ → S → Fin d → ℝ}} {{c₀ : Fin d → ℝ}} {{a b : ℕ}}
    (N : {_OUTER_NG}.Nexort M V d a b) (hS : N.Smooth) (E : {_OUTER_NG}.EntryLaws M),
    {_NG_GIVEN_LAW} → (∀ n, AEMeasurable (θ n) μ) → {_LP_RATE} μ (fun n ω => ‖θ n ω - c₀‖) →
    ∀ {{v : Fin b → ℝ}}, (N.hist hS.pl).KetLimit c₀ v →
      ∀ {{Ω : Type*}} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ] {{zh Z H : Ω → Fin a → ℝ}},
      (N.prog hS.pl).KetClauses v ρ zh Z H → ∀ q : ℝ, 1 ≤ q → ∀ ε : ℝ, 0 < ε →
        Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * {_OUTER_NG}.tensorWasserstein q
          (μ.map fun ω => (N.exec (X n ω) (θ n ω)).1)
          (Measure.pi fun _ : Fin n => ρ.map fun ω j => Fin.append (Z ω) (H ω) (N.col j))) atTop (𝓝 0)
""",
)

_TANH_BACKPROP = f"{_OUTER_NG}.tanhBackprop"

NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_GENERAL_WITNESS = Claim(
    name="nexort_vector_wasserstein_nongaussian_general_witness",
    used_by="No rule consumes this claim",
    statement=(
        "A nonstaged witness for the unrestricted tensor W_q rate: h = Wx, scalar Avg h, u = tanh(h + θ + Avg h), "
        "then Wᵀu and Wu, all using one matrix W with independent Rademacher entries and Gaussian vector x. "
        "At θ = 1 + n^-1/2 the vector array is within Õ(n^-1/2) of iid ket rows in every finite tensor W_q, q ≥ 1."),
    terms=(),
    lean_identity=f"""
{_TANH_BACKPROP}.Smooth ∧ ¬ {_TANH_BACKPROP}.Staged ∧
  ∀ (h : {_TANH_BACKPROP}.PL) (q : ℝ), 1 ≤ q → ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * {_OUTER_NG}.tensorWasserstein q
      ((Measure.infinitePi fun n => {_OUTER_NG}.drawLaw ({_OUTER_NG}.rademacherEntries 1) 1 n).map
        fun x => ({_TANH_BACKPROP}.exec (x n) fun _ => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))).1)
      (Measure.pi fun _ : Fin n =>
        (Programs.OuterRate.ketLaw ({_TANH_BACKPROP}.prog h).encoded (({_TANH_BACKPROP}.hist h).limit 1) 5).map
          fun u j => u ({_TANH_BACKPROP}.col j))) atTop (𝓝 0)
""",
)

NONDEGENERATE_ROWS_NONGAUSSIAN = Claim(
    name="nondegenerate_rows_nongaussian",
    used_by="Frozen G10 before removing the nondegeneracy hypothesis",
    statement=(
        "At fixed scalars, any columns selected from the rows of a smooth nondegenerate prefix are within "
        "Õ(n^-1/2) in tensor W_q between the Gaussian and non-Gaussian draws, for every finite real q ≥ 1."),
    terms=(),
    lean_identity=f"""
{_FROZEN_PREFIX} ∀ {{m : ℕ}} (σ : Fin m → Fin (K + K)) {{q ε : ℝ}}, 1 ≤ q → 0 < ε →
  Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * {_OUTER_NG}.tensorWasserstein q
    (({_OUTER_NG}.drawLaw E V n).map fun x α j => P.rows K c x α (σ j))
    ((Programs.OuterAS.primitiveLaw M V n).map fun x α j => P.rows K c x α (σ j))) atTop (𝓝 0)
""",
)

FROZEN_G10 = Claim(
    name="frozen_g10",
    used_by="Row comparison for arbitrary smooth programs with frozen scalars",
    statement=(
        "Corollary G10 at fixed scalars: for every smooth prefix and every selection of columns, the row laws "
        "under Setup 2.6.3 and Setup 2.6.4 are within Õ(n^-1/2) in tensor W_q for all finite real q ≥ 1. No "
        "nondegeneracy or matrix staging hypothesis is required."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (E : {_OUTER_NG}.EntryLaws M) (V d K : ℕ), {_OUTER_NG}.FrozenG10 E V d K
""",
)

NEXORT_ROWS_NONGAUSSIAN = Claim(
    name="nexort_rows_nongaussian",
    used_by="Unrestricted non-Gaussian vector Wasserstein comparison",
    statement=(
        "The frozen-scalar row comparison for arbitrary smooth NE⊗OR⊤ programs: the Gaussian and non-Gaussian "
        "executed row laws have tensor W_q distance Õ(n^-1/2) at every finite real q ≥ 1."),
    terms=(),
    lean_identity=f"""
∀ {{M V d a b : ℕ}} (N : {_OUTER_NG}.Nexort M V d a b) (hS : N.Smooth)
    (E : {_OUTER_NG}.EntryLaws M) (c : Fin b → ℝ) {{q ε : ℝ}}, 1 ≤ q → 0 < ε →
  Tendsto (fun n : ℕ => (n : ENNReal) ^ ((1 / 2 : ℝ) - ε) * {_OUTER_NG}.tensorWasserstein q
    (({_OUTER_NG}.drawLaw E V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))
    ((Programs.OuterAS.primitiveLaw M V n).map fun x α j => (N.prog hS.pl).rows a c x α (N.col j))) atTop (𝓝 0)
""",
)

CLAIMS: tuple[Claim, ...] = (
    NEXORT_LANGUAGE, NEXORT_MASTER, NEXORT_WITNESS,
    NEXORT_DETERMINISTIC, NEXORT_TIGHT_MOMENTS, NEXORT_IN_PROBABILITY, NEXORT_COMPLETE,
    NEXORT_AE, NEXORT_AE_EVERY_COUPLING, NEXORT_AS_INIT_NOT_COMPLETE, NEXORT_COPY_PRODUCT_DIVERGES,
    NEXORT_SCALAR_RATE, NEXORT_VECTOR_RATE, NEXORT_SCALAR_RATE_AS, NEXORT_VECTOR_RATE_AS,
    NEXORT_SCALAR_RATE_WITNESS, NEXORT_SHIFTED_AVG_RATE_WITNESS, NEXORT_FEEDBACK_RATE_AS,
    GAUSSIAN_FEEDBACK_RATE_WITNESS,
    NONGAUSSIAN_MASTER, NONGAUSSIAN_SCALAR_IN_PROBABILITY, NONGAUSSIAN_SCALAR_COMPLETE,
    NONGAUSSIAN_SCALAR_RATE, RADEMACHER_FEEDBACK_WITNESS,
    GAUSSIAN_EMPIRICAL_PROBABILITY, GAUSSIAN_EMPIRICAL_COMPLETE, GAUSSIAN_EMPIRICAL_AE,
    NONGAUSSIAN_EMPIRICAL_PROBABILITY, NONGAUSSIAN_EMPIRICAL_COMPLETE, NONGAUSSIAN_EMPIRICAL_AE,
    COMPLETE_ORDER_IFF_SUBPOWER_ENVELOPE, GAUSSIAN_QUANTIZATION_FLOOR,
    NEXORT_MASTER_THEOREM,
    NEXORT_KET_CLAUSES,
    NEXORT_KET_LAW,
    NEXORT_WASSERSTEIN_WITNESS, NEXORT_SCALAR_WASSERSTEIN, NEXORT_PL_WASSERSTEIN, NEXORT_VECTOR_WASSERSTEIN,
    NEXORT_SCALAR_PARTIALS, NEXORT_SCALAR_PARTIALS_RANDOM, NEXORT_VECTOR_PARTIALS_RANDOM, NEXORT_VECTOR_PARTIALS,
    NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN, NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_WITNESS,
    TRANSCRIPT_THEOREM_B, TRANSCRIPT_THEOREM_T, TRANSCRIPT_THEOREM_T_COND,
    NONDEGENERATE_ROWS_NONGAUSSIAN, FROZEN_G10, NEXORT_ROWS_NONGAUSSIAN,
    NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_GENERAL, NEXORT_VECTOR_WASSERSTEIN_NONGAUSSIAN_GENERAL_WITNESS,
)

__all__ = claim_exports(globals())
