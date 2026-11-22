"""Tensor Programs master theorem with almost-sure convergence (Yang's mode), via complete convergence.

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsAS.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsAS.lean` (lemmas under `formal/TensorEngine/Proofs/ProgramsAS/`, the rate-ideal
infrastructure under `formal/TensorEngine/Proofs/Programs/Rate/`).

Every limit of area Programs is in probability; Yang states the master theorem almost surely over the product of the
per-width probability spaces (docs/papers/tp2.md §2.15 [N:373-384]). These claims strengthen the in-probability
theorems (the bridge to the engine: `netsor_general_master_theorem`, `netsor_moment_master_theorem`,
`netsor_rank_stability`, the training corollaries of area Programs and `block_master_theorem`) to bad-event
probabilities in a rate ideal: O(n⁻²), hence summable, hence a.s. under EVERY coupling of the widths and, under the
product coupling, equivalent to a.s. Yang's nonlinearities and test functions are polynomially bounded; ours are
jointly pseudo-Lipschitz nonlinearities and pseudo-Lipschitz tests (inherited from area Programs). n⁻² is the rate of
this proof (fourth-moment LLN), not the sharp one: O(n^-q) for every q is expected (Marcinkiewicz–Zygmund), not
proved, and TP IVb's a.s. rate (c − c̊ = Õ(n^-1/2), i.e. n^(1/2−δ)(c − c̊) → 0 a.s., docs/papers/tp4b.md Thm 2.6.10
[tex: TP4b.tex:1219-1239]) is not covered. No rule computes from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsAS"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.ProductMeasure", "TensorEngine.Proofs.Blocks.Block",
                                 "TensorEngine.Proofs.NetLaw.Transport",
                                 "TensorEngine.Proofs.Programs.Degenerate.FrozenDefs",
                                 "TensorEngine.Proofs.ProgramsAS.StableDefs",
                                 "TensorEngine.Proofs.ProgramsAS.WitnessDefs",
                                 "TensorEngine.Proofs.ProgramsAS.YangDefs",
                                 "TensorEngine.Proofs.Programs.Initial.BPLikeDefs",
                                 "TensorEngine.Proofs.ProgramsAS.ScalarDefs",
                                 "TensorEngine.Proofs.Programs.BPLikePlus.Square")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory", "scoped MatrixOrder")
EXTRA_THEOREMS: tuple[str, ...] = ()

_IDEAL = ("A rate ideal (`Rate.RateIdeal`) is a class of null sequences of bad-event probabilities closed "
          "under domination by any smaller sequence and under sums, containing C/(n+1)² for every finite C; "
          "instances `ProbRate` (→ 0), `SummableRate` (∑ < ∞) and `InvSqRate` (∃ C < ∞, ∀ n >= 1, "
          "a_n <= C/n²). ")
_COUPLING_NOTE = ("A.s. is over ANY coupling of the widths (any probability space with measurable maps W_n of law "
                  "`matsLaw M n`; no independence across n), including Yang's product coupling (`as_coupling`), and "
                  "for each fixed test function (the null set depends on it, as in Yang's statement). ")
_RATE_PROOF = ("Proof: `thetaHatGM_cvI_deg`, `netsorGenM_master_I`, `netsorGenM_moments_I`, of which the "
               "in-probability theorems (`thetaHatGM_cvp_deg`, `netsorGenM_master_deg`, `netsorGenM_moments_deg`) are "
               "the instances I = `ProbRate`: they only use exact law identities (every n) and unions of finitely "
               "many bad events, and the LLN for pseudo-Lipschitz functions of iid Gaussian rows is the "
               "fourth-moment LLN, rate O(n⁻²) (`Programs/Rate/Fourth.lean`). ")


def _prog(mat: str, tr: str, sig: str, phi: str, psi: str, K: str) -> dict[str, object]:
    """Lean expressions of a NETSOR⊤+ program: executed G-vars, test average, moments and their limits."""
    def gv(ws):
        return f"Programs.GenX.gvarsT {mat} {tr} (Programs.GenX.xM {sig} {phi} {psi}) n {K} {ws}"

    def theta(b):
        return f"Programs.GenX.thetaStarG {mat} {tr} {sig} {phi} {psi} {K} {b}"

    return {
        "avg": lambda ws: f"(∑ i, f ({gv(ws)} i)) / n",
        "lim": (f"∫ ξ, f (Programs.GenX.zG {mat} {tr} {sig} {phi} {K}\n        ({theta(K)}) ξ)"
                f"\n        ∂(Programs.stdPi {K})"),
        "mom": lambda ws: f"Programs.GenX.momF {psi}\n        ({gv(ws)}) b",
        "mlim": lambda b: (f"∫ ξ, {psi} {b}\n        (fun c : Fin {b} => Programs.GenX.pg ({theta(b)}) 4 c c)"
                           f"\n        (Programs.GenX.zG {mat} {tr} {sig} {phi} {b} ({theta(b)}) ξ)"
                           f"\n        ∂(Programs.stdPi {b})"),
    }


def _in_ideal(M: str, event: str) -> str:
    return f"I (fun n => Programs.matsLaw {M} n {{Ws | {event}}})"


def _inv_sq_of(law: str, var: str, event: str) -> str:
    return (f"∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →\n      {law} {{{var} | {event}}}"
            f" ≤ C / (n : ENNReal) ^ 2")


def _inv_sq(M: str, event: str) -> str:
    return _inv_sq_of(f"Programs.matsLaw {M} n", "Ws", event)


def _test_binder(K: str, deg1: bool) -> str:
    """Quantifier over the test function: any pseudo-Lipschitz degree p, or degree 1."""
    return (f"∀ (f : (Fin {K} → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1" if deg1 else
            f"∀ (f : (Fin {K} → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p")


def _rate_concl(p: dict, M: str, K: str, bound=_in_ideal, deg1: bool = False) -> str:
    """Test averages and moments with bad events bounded by ``bound`` (in the rate ideal I, or C/n²)."""
    avg = bound(M, f"ε ≤ |{p['avg']('Ws')}\n      - {p['lim']}|")
    mom = bound(M, f"ε ≤ |{p['mom']('Ws')}\n      - {p['mlim']('b')}|")
    return f"""({_test_binder(K, deg1)} → ∀ (ε : ℝ), 0 < ε →
    {avg}) ∧
  (∀ b ≤ {K}, ∀ (ε : ℝ), 0 < ε →
    {mom})"""


def _as_concl(p: dict, K: str, deg1: bool = False) -> str:
    """A.s. convergence of the test averages (each f) and of all moments, under the coupling W."""
    return f"""({_test_binder(K, deg1)} →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {p["avg"]("(W n ω)")}) Filter.atTop
        (nhds ({p["lim"]}))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ {K}, Filter.Tendsto (fun n => {p["mom"]("(W n ω)")}) Filter.atTop
      (nhds ({p["mlim"]("b")}))"""


def _coupling(M: str) -> str:
    return (f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx {M} n → ℝ),\n"
            f"    (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw {M} n) →")


def _net_coupling() -> str:
    """A coupling of iid N(0, 1) networks (U n x 2, W n x n, v n)."""
    return ("∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)\n"
            "      (Θ : ∀ n, Ω → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)),\n"
            "    (∀ n, Measurable (Θ n)) → (∀ n, P.map (Θ n) = Programs.GenX.netLawD 2 n) →")


_GEN = _prog("mat", "tr", "σ", "φ", "ψ", "K")
_MLP = _prog("Programs.GenX.mlpMat", "Programs.GenX.mlpTr", "(fun _ => 1)", "(Programs.GenX.mlpPhi act dact dl ρ s η)",
             "(Programs.GenX.mlpPsi act dact dl ρ s η)", "7")
_TS = _prog("(Programs.GenX.tMat T)", "(Programs.GenX.tTr T)", "(fun _ => 1)", "(Programs.GenX.tPhi act dact dl η T)",
            "(Programs.GenX.tPsi act dact dl η T)", "(Programs.GenX.tK T)")
_HEAD = ("∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) "
         "(φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),\n"
         "  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ),")


def _run_out(act: str, run: str, x: str) -> str:
    """The output on x of the network after an executed SGD run."""
    return f"Programs.GenX.netOut {act} {run}.2.1 {run}.1 {run}.2.2 {x}"


_TANH_ACT = "Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic"


def _t_out(th: str, t: str) -> str:
    return _run_out("act", f"(Programs.GenX.sgdRun act dact dl η {th} {t})", "![1, 0]")


def _tanh_out(th: str) -> str:
    return _run_out("Real.tanh", f"(Programs.GenX.sgdRun {_TANH_ACT} η {th} 1)", "![ρ, s]")


_TANH_LIM = _prog("Programs.GenX.mlpMat", "Programs.GenX.mlpTr", "(fun _ => 1)",
                  f"(Programs.GenX.mlpPhi {_TANH_ACT} ρ s η)", f"(Programs.GenX.mlpPsi {_TANH_ACT} ρ s η)",
                  "7")["mlim"]("7")
_T_LIM = _TS["mlim"]("(Programs.GenX.outIdx T t)")
_T_HYPS = ("Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → η ≠ 0 → "
           "Function.Injective act →\n  (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) → "
           "(∃ B, ∀ x, |act x| ≤ B) →")
_NET_LAW = ("The networks start from iid N(0, 1) weights (`Programs.GenX.netLawD 2 n`: U n x 2, W n x n, v n, all "
            "entries independent), the law of the claims of area NetLaw; part (2) is a.s. over ANY coupling of the "
            "widths (measurable Θ_n of that law). ")

AS_RATE_IDEALS = Claim(
    name="as_rate_ideals",
    used_by=("the rate ideals every other claim of the area is stated in (non-vacuity of `Rate.RateIdeal`); "
             "`ProbRate` recovers the in-probability theorems of area Programs"),
    statement=(_IDEAL + "Each of the three instances is a rate ideal, and every rate ideal sits between them: for a "
               "sequence bounded by 1, O(n⁻²) implies membership in I, and membership in I implies → 0 (so "
               "`InvSqRate` is the smallest and `ProbRate` the largest; with I = `SummableRate`, O(n⁻²) "
               "probabilities are summable)."),
    terms=(),
    lean_identity="""
Rate.RateIdeal Rate.ProbRate ∧ Rate.RateIdeal Rate.SummableRate ∧
  Rate.RateIdeal Rate.InvSqRate ∧
  ∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I → ∀ a : ℕ → ENNReal, (∀ n, a n ≤ 1) →
    (Rate.InvSqRate a → I a) ∧ (I a → Rate.ProbRate a)
""",
)

AS_COUPLING = Claim(
    name="as_coupling",
    used_by=("turns the summable bad-event bounds of this area into a.s. convergence (part 1), and shows that this "
             "is exactly Yang's a.s. statement over the product of the per-width spaces (docs/papers/tp2.md "
             "§2.15 [N:373-384]) (part 2)"),
    statement=("(1) First Borel–Cantelli under any coupling: if X_n on (Ω_n, μ_n) has ∑_n μ_n(|X_n − c| >= ε) < ∞ "
               "for every ε > 0, then for every space (Ω', P) with measurable W_n : Ω' → Ω_n of law μ_n (no "
               "independence across n, X_n need not be measurable), X_n(W_n ω) → c for P-a.e. ω. (2) Under the "
               "independent product coupling (`Measure.infinitePi`, μ_n probability measures, X_n measurable) a.s. "
               "convergence is EQUIVALENT to that summability (second Borel–Cantelli on the independent coordinate "
               "events). So complete convergence is the coupling-free form of Yang's a.s. statement, not a stronger "
               "one."),
    terms=(),
    lean_identity="""
(∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (c : ℝ),
  (∀ (ε : ℝ), 0 < ε → ∑' n, μ n {x | ε ≤ |X n x - c|} ≠ ⊤) →
  ∀ {Ω' : Type*} [MeasurableSpace Ω'] (P : Measure Ω') (W : ∀ n, Ω' → Ω n), (∀ n, Measurable (W n)) →
    (∀ n, P.map (W n) = μ n) → ∀ᵐ ω ∂P, Filter.Tendsto (fun n => X n (W n ω)) Filter.atTop (nhds c)) ∧
(∀ {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) [∀ n, IsProbabilityMeasure (μ n)]
  (X : ∀ n, Ω n → ℝ) (c : ℝ), (∀ n, Measurable (X n)) →
  ((∀ᵐ ω ∂(Measure.infinitePi μ), Filter.Tendsto (fun n => X n (ω n)) Filter.atTop (nhds c)) ↔
    ∀ (ε : ℝ), 0 < ε → ∑' n, μ n {x | ε ≤ |X n x - c|} ≠ ⊤))
""",
)

_GEN_LIM = ("∫ ξ, ψ (Programs.zG mat tr σ φ K (Programs.thetaStarG mat tr σ φ K K) ξ) ∂(Programs.stdPi K)")

NETSOR_GENERAL_MASTER_AS = Claim(
    name="netsor_general_master_as",
    used_by=("reading every hidden vector of an init-time forward or backward pass (batches, weight tying with "
             "transposes) as Θ(1) per coordinate with a deterministic limit, the premise of the engine's "
             "stability-at-init exponents, now a.s. and with O(n⁻²) bad events: strengthens "
             "`netsor_general_master_theorem` (same program, hypotheses and limit)"),
    statement=("General NETSOR⊤ (the program, hypotheses and limit Z of `netsor_general_master_theorem`: φ_k "
               "pseudo-Lipschitz, no nondegeneracy, degenerate programs included). For every pseudo-Lipschitz test "
               "function ψ and ε > 0 there is C < ∞ (depending on the program, ψ and ε) with "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(K-1)_i) − E ψ(Z)| >= ε) <= C/n² for every n >= 1; hence the average "
               "converges to E ψ(Z) a.s. " + _COUPLING_NOTE + "Proof: the moment-free case of "
               "`netsor_moment_master_rate` with I = `InvSqRate` (rank stability in every rate ideal: the zero-pivot "
               "uses are exact at every width, `netsor_rank_stability_rate`), then `as_rate_ideals` and "
               "`as_coupling`. Contains the reuse and FwdThenBwd classes with their limits "
               "(`netsor_general_special_cases`). C is not explicit and may be large; Gaussian weights, square n x n "
               "matrices."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
    (∀ (ε : ℝ), 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
      Programs.matsLaw M n {{Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n
          - {_GEN_LIM}|}}
        ≤ C / (n : ENNReal) ^ 2) ∧
    ({_coupling("M")}
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K (W n ω) i)) / n) Filter.atTop
        (nhds ({_GEN_LIM})))
""",
)

_BP_L = "Programs.limStage (Programs.cls mat tr) σ φ K"
_BP_LIM = f"∫ ξ, ψ (Programs.mv ({_BP_L}) ξ) ∂(Programs.stdPi K)"

NETSOR_BPLIKE_MASTER_AS = Claim(
    name="netsor_bplike_master_as",
    used_by=("the gradient-independence assumption behind the engine's backward rules at init, now for BP-like "
             "programs (TP2's NETSOR⊤ master theorem) with pseudo-Lipschitz φ (not relu backprop, whose step φ′ is "
             "not PL; not readouts or embeddings tied to forward weights): `netsor_general_master_as` with its Ż "
             "terms shown to vanish; previously only the FwdThenBwd class (`netsor_transpose_master_theorem` (2))"),
    statement=("TP2's NETSOR⊤ master theorem (docs/papers/tp2.md `thm:netsorTMasterTheoremFormal`). Program, φ_k "
               "pseudo-Lipschitz and coupling as in `netsor_general_master_as`; `Programs.BPLike` with readout "
               "matrices rd, a sufficient G-var-level form of `defn:BPlike`: as an identity of φ_k on all of ℝ^k, "
               "negating the odd G-vars (readouts, transposed uses) jointly negates each transposed use's input and "
               "fixes each forward use's input; readout matrices only forward. Then "
               "(1) every Ż coefficient c* of the limit is 0, by the sign symmetry of the readouts; (2) the limit "
               "is Z = L ξ, L = `limStage (cls mat tr)`, a centred Gaussian with E Z_a Z_b = σ_aσ_b E φ_a φ_b(Z) "
               "for uses of one matrix in one orientation and 0 otherwise (Wx, Wᵀy independent): TP2's "
               "`eqn:extendedMuSigma`; (3) the O(n⁻²) and a.s. convergence of `netsor_general_master_as` to "
               "E ψ(Z). For Gaussian initial G-vars see `netsor_bplike_inputs`. For executed parity with PL "
               "feedback see `netsor_bplike_plus_master_as`. Gaussian identification for general Borel "
               "polynomially bounded maps is open (G5a)."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (rd : Fin M → Bool),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) →
  ∀ (K : ℕ), Programs.BPLike mat tr φ rd K →
    (∀ s t, Programs.pg (Programs.thetaStarG mat tr σ φ K K) 2 s t = 0) ∧
    (∀ a b : Fin K, ∫ ξ, Programs.mv ({_BP_L}) ξ a * Programs.mv ({_BP_L}) ξ b ∂(Programs.stdPi K)
      = if Programs.cls mat tr a = Programs.cls mat tr b then Programs.limGram σ φ ({_BP_L}) a b else 0) ∧
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz ψ L p →
      (∀ (ε : ℝ), 0 < ε → ∃ C : ENNReal, C ≠ ⊤ ∧ ∀ n : ℕ, 1 ≤ n →
        Programs.matsLaw M n {{Ws | ε ≤ |(∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n - {_BP_LIM}|}}
          ≤ C / (n : ENNReal) ^ 2) ∧
      ({_coupling("M")}
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K (W n ω) i)) / n) Filter.atTop
          (nhds ({_BP_LIM})))
""",
)

NETSOR_BPLIKE_PLUS_MASTER_AS = Claim(
    name="netsor_bplike_plus_master_as",
    used_by="No rule consumes this claim",
    statement=(
        "Corrected square BP-like NETSOR⊤⁺ (TP2 [F:270-294], erratum 9a#22). Gaussian initial rows admit nonzero "
        "means and singular covariance, with centered readouts independent of the other inputs. Flipping the "
        "readouts at fixed matrices and recomputing the moments fixes forward inputs and negates transposed "
        "inputs almost surely at each width. With jointly pseudo-Lipschitz input and moment maps and no rank "
        "hypothesis, the G-row limit is Gaussian with TP2's extended covariance and each computed moment has "
        "its recursive expectation limit. Pseudo-Lipschitz row tests, jointly pseudo-Lipschitz tests of the row "
        "and computed moments, and the moments themselves have O(n⁻²) bad-event probabilities and converge "
        "almost surely under every coupling. External parameters, initial scalars and the general "
        "polynomially bounded test class are outside its scope."
    ),
    terms=(),
    lean_identity="""
∀ {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)
  (ro : Fin d → Bool), S.PosSemidef →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) →
  Programs.IV.JointPLV φ → Programs.IV.JointPLV ψ → Programs.IV.BPLikeFeedback mat tr σ φ ψ μ S ro K →
  let α := Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K
  let G := Programs.IV.gvarsV mat tr σ φ ψ
  ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ,
    Programs.IV.ExtendedCovariance mat tr σ φ μ S K α cov ∧
    (∀ b (hb : b ≤ K), α b = ∫ u, ψ b (fun j => α j) (Programs.IV.rowPrefix hb u)
      ∂(Programs.IV.ivRow (Fin.append μ 0) cov)) ∧
    (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
        (fun n q => (∑ j, f (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
        (∫ u, f u ∂(Programs.IV.ivRow (Fin.append μ 0) cov))) ∧
    (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
        f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
      Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
        (fun n q => (∑ j, f (fun b => Programs.IV.momV ψ q.1 (G n q.1 K q.2) b)
          (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
        (∫ u, f (fun b => α b) u ∂(Programs.IV.ivRow (Fin.append μ 0) cov))) ∧
    (∀ b ≤ K, Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
      (fun n q => Programs.IV.momV ψ q.1 (G n q.1 K q.2) b) (α b)) ∧
    ∀ {Ω : Type} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ j, f (Fin.append ((q n ω).1 j)
          (G n (q n ω).1 K (q n ω).2 j))) / n) Filter.atTop
          (nhds (∫ u, f u ∂(Programs.IV.ivRow (Fin.append μ 0) cov)))) ∧
      (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
        Limits.PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
          f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n =>
          let V := (q n ω).1
          let g := G n V K (q n ω).2
          (∑ j, f (fun b => Programs.IV.momV ψ V g b) (Fin.append (V j) (g j))) / n) Filter.atTop
          (nhds (∫ u, f (fun b => α b) u ∂(Programs.IV.ivRow (Fin.append μ 0) cov)))) ∧
      ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto
        (fun n => Programs.IV.momV ψ (q n ω).1 (G n (q n ω).1 K (q n ω).2) b)
        Filter.atTop (nhds (α b))
""",
)

NETSOR_BPLIKE_WITNESS = Claim(
    name="netsor_bplike_witness",
    used_by="non-vacuity of `netsor_bplike_master_as` beyond `netsor_transpose_master_theorem`",
    statement=("Two `Programs.BPLike` programs outside FwdThenBwd with pseudo-Lipschitz nonlinear φ. (1) A forward "
               "use of W after its transposed use on an input that reads the transposed output (even in, not "
               "independent of, v): h = W_in 1, h² = W tanh h, v = W_r 1 (readout), g³ = Wᵀ(tanh′(h²) v), "
               "g⁴ = W(tanh h + (g³)²) (`Programs.witMat`, `witTr`, `witPhi`, `witRd`). (2) BP-like in TP2's "
               "literal reading (forward inputs independent of v): v = W_r 1, Wᵀ v, h = W_in 1, W tanh h "
               "(`Programs.wit2Mat`, `wit2Tr`, `wit2Phi`, readout W_r)."),
    terms=(),
    lean_identity="""
Programs.BPLike Programs.witMat Programs.witTr Programs.witPhi Programs.witRd 5 ∧
  ¬ Programs.FwdThenBwd Programs.witMat Programs.witTr 5 ∧
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Programs.witPhi k) L p) ∧
  Programs.BPLike Programs.wit2Mat Programs.wit2Tr Programs.wit2Phi Programs.witRd 4 ∧
  ¬ Programs.FwdThenBwd Programs.wit2Mat Programs.wit2Tr 4 ∧
  ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Programs.wit2Phi k) L p
""",
)

NETSOR_MOMENT_MASTER_RATE = Claim(
    name="netsor_moment_master_rate",
    used_by=("reading the hidden vectors, outputs, loss derivatives and update inner products of finite-width SGD "
             "training steps (NETSOR⊤+) as converging to their μP limits a.s.: strengthens "
             "`netsor_moment_master_theorem`; with I = `ProbRate` part (1) is that theorem, I = `InvSqRate` gives "
             "O(n⁻²) and I = `SummableRate` a.s. convergence"),
    statement=("NETSOR⊤+ (the program, test functions and limits of `netsor_moment_master_theorem`; φ, ψ jointly "
               "pseudo-Lipschitz). (1) For every rate ideal I (`as_rate_ideals`): if the zero-limit-pivot events "
               "lie in I (`Rate.RankStableI I`: every use of a matrix used again before K whose limit pivot "
               "is 0 has a nonzero empirical pivot only with probabilities in I) then for every pseudo-Lipschitz f and "
               "ε > 0 the bad-event probabilities P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) and, for every b <= K, "
               "P(|m_b − m*_b| >= ε) lie in I. (2) With I = `SummableRate` the averages and all moments converge "
               "a.s. " + _COUPLING_NOTE + "The rank hypothesis holds in every I under `NonDegenerateG` or "
               "`DegMomentFree` (`netsor_rank_stability_rate`). Under the product coupling, `RankStableI "
               "SummableRate` is the zero-pivot part of Yang's a.s. rank stability (`assm:asRankStab`, "
               "docs/papers/tp2.md [F:390-394]; equivalent by `as_coupling`, implied by it: `netsor_asrankstab_bridge`); (2) holds under it for jointly "
               "pseudo-Lipschitz nonlinearities and pseudo-Lipschitz tests (Yang's classes are polynomially bounded "
               "and broader). It is strictly stronger than `RankStableG` (`rank_stability_witness`: summability of "
               "the zero-pivot events is not needed for the a.s. limit there, but some rank condition is needed in "
               "general, TP2 [F:395-402]). "
               "Without any rank hypothesis `netsor_moment_master_stable_as` gives O(n⁻²) and a.s. for the "
               "`StableLipAt` class (degree-1 tests). Without a rank hypothesis at every test degree and for "
               "every jointly pseudo-Lipschitz program (a class incomparable with `StableLipAt`) see "
               "`netsor_moment_master_complete`. " + _RATE_PROOF),
    terms=(),
    lean_identity=f"""
{_HEAD}
  (∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I → Rate.RankStableI I mat tr σ φ ψ K →
    {_rate_concl(_GEN, "M", "K")}) ∧
  (Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K →
    {_coupling("M")}
    {_as_concl(_GEN, "K")})
""",
)

_STAB_MS = "Programs.GenX.momStar mat tr σ φ ψ K"

NETSOR_MOMENT_MASTER_STABLE_AS = Claim(
    name="netsor_moment_master_stable_as",
    used_by=("NETSOR⊤+ with NO rank or nondegeneracy hypothesis, almost surely and with O(n⁻²) bad events, for "
             "Lipschitz-stable nonlinearities: the rate / a.s. analogue of `netsor_moment_master_stable` with "
             "MsStab/AvgStab replaced by StableLipAt (degree-1 tests). It covers degenerate programs "
             "`netsor_moment_master_rate` excludes (zero-limit-pivot uses that read moments with non-summable or "
             "probability-one pivot events), e.g. ℓ'(f*_t) = 0 at a later limit output (t >= 1; the squared loss with "
             "target 0 is only the frozen case f*_0 = 0), and formally `rank_stability_witness` (`witness_strict`: "
             "`RankStableG` holds, `RankStableI SummableRate` fails; `witness_rank_fails`: `RankStableG` fails; "
             "both inside the `StableLipAt` class)"),
    statement=("The program, degree-1 test functions and limits of `netsor_moment_master_stable` (no joint regularity "
               "of φ, ψ in the moments). Hypotheses: every input φ_k (k < K) is `ProgramsAS.StableLipAt 0` and every "
               "moment map ψ_b (b <= K) is `StableLipAt 1` at the limit moments m* (`momStar`): for some r > 0, L, p "
               "and all m with |m − m*| <= r and rows u, u' (sup norms), |h(m; u) − h(m*; u')| <= L (1 + |u| + "
               "|u'|)^q (|u − u'| + (1 + |u'|)^p min(1, |m − m*| + |u − u'|)). The class contains Lipschitz "
               "functions of the row, coefficients Lipschitz at m*, sums, Lipschitz compositions, products with a "
               "factor bounded near m* and, for q = 1, products of two q = 0 members (v·act(h)); q = 0 contains "
               "ℓ'(m) v act'(h) with act' bounded Lipschitz. Members: the inputs and moments of one and of T μP SGD "
               "steps (`stableLipAt_mlpPhi`/`mlpPsi`, `stableLipAt_tPhi`/`tPsi`), the witness "
               "relu(relu(m1)² − |m2|)·1 of `rank_stability_witness`. The hypothesis is at m* = `momStar`; for the "
               "MLP programs it holds at every m0, so no m* is needed; in general a moment coefficient is checked at "
               "m*. It excludes inputs x = g g' (two unbounded G-vars), "
               "coefficients only continuous at m*, and divisions by a moment with limit 0. NO rank or "
               "nondegeneracy hypothesis. "
               "(1) For every f pseudo-Lipschitz of degree 1 and ε > 0, P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) <= C/n² "
               "(n >= 1, C < ∞ depending on the program, f and ε), and the same for every moment m_b (b <= K) "
               "against m*_b; (2) the averages and all moments converge a.s. " + _COUPLING_NOTE + "Proof: the frozen "
               "program (moments replaced by m*) is moment-free, so its master theorem holds at every stage with "
               "bad events O(n⁻²) (`Rate.good_frozen_I`, rank stability exact) and has the same limit "
               "(`thetaStar_frozen`). On the same matrices, off an operator-norm event of probability <= (81e⁻⁸)ⁿ, "
               "ms(g^k − g^k_frozen) <= 64 ms(x^k − x^k_frozen), and the hypothesis gives ms(x^k − x^k_frozen) <= "
               "2σ_k²L²(D + Δ W₂ + √W₄ √D), D the earlier G-var distance, Δ the moment error, W_j frozen averages "
               "of (1 + |u|)^(jp) (`ProgramsAS.ms_stableLip_le`); these converge at O(n⁻²), by induction over "
               "instructions with the moments (q = 1 by Cauchy–Schwarz, `avg_stableLip_le`; `frozen_close_I`), and "
               "degree-1 tests transfer by `Stab.avg_diff_sq_le`. Not covered: tests of degree > 1 and inputs of "
               "degree >= 1 in the row (g g'), which need higher-moment closeness of the executed and frozen "
               "G-vars (open, see `netsor_moment_master_rate`). Gaussian weights, square n x n matrices; the "
               "constant C is not explicit."),
    terms=(),
    lean_identity=f"""
∀ {{M : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (K : ℕ),
  (∀ k < K, ProgramsAS.StableLipAt 0 (φ k) (fun c : Fin k => {_STAB_MS} c)) →
  (∀ b ≤ K, ProgramsAS.StableLipAt 1 (ψ b) (fun c : Fin b => {_STAB_MS} c)) →
  ((∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
      {_inv_sq("M", f"ε ≤ |{_GEN['avg']('Ws')}{chr(10)}      - {_GEN['lim']}|")}) ∧
   (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      {_inv_sq("M", f"ε ≤ |{_GEN['mom']('Ws')}{chr(10)}      - {_STAB_MS} b|")})) ∧
  ({_coupling("M")}
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_GEN['avg']('(W n ω)')}) Filter.atTop
        (nhds ({_GEN['lim']}))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun n => {_GEN['mom']('(W n ω)')}) Filter.atTop
      (nhds ({_STAB_MS} b)))
""",
)

_COMPLETE_MS = "fun c : Fin K => Programs.GenX.momStar mat tr σ φ ψ K c"
_COMPLETE_G = "Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K"
_COMPLETE_Z = ("Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K) ξ")
_COMPLETE_H = ("Limits.PseudoLipschitz (fun v : Fin (K + K) → ℝ => h (fun b => v (Fin.castAdd K b)) "
               "(fun c => v (Fin.natAdd K c))) L p")


def _complete_hvar(ws: str) -> str:
    """The H-var test average: h(moments, row) averaged over the rows of the executed G-vars."""
    return (f"(∑ i, h (fun c : Fin K => Programs.GenX.momF ψ ({_COMPLETE_G} {ws}) c) ({_COMPLETE_G} {ws} i)) / n")


_COMPLETE_HLIM = f"∫ ξ, h ({_COMPLETE_MS})\n        ({_COMPLETE_Z})\n        ∂(Programs.stdPi K)"

NETSOR_MOMENT_MASTER_COMPLETE = Claim(
    name="netsor_moment_master_complete",
    used_by=("the NETSOR⊤+ master theorem for EVERY jointly pseudo-Lipschitz program with no rank, pivot or "
             "orientation hypothesis, with O(n⁻²) bad events and almost surely under every coupling, at every test "
             "degree, for G-var tests, H-var (moment and row) tests and moments: the a.s. form of "
             "`netsor_moment_master_joint_pl`, complementing `netsor_moment_master_stable_as`: the classes are "
             "incomparable (`StableLipAt` admits divisions by a moment with nonzero limit, e.g. ε-free RMSNorm "
             "when m* > 0, which joint pseudo-Lipschitz excludes; joint pseudo-Lipschitz admits g·g', which "
             "`StableLipAt` excludes), and this holds at every test degree. No rule reads it: it upgrades the mode of "
             "convergence to the limit the TP calculator samples (read from `netsor_moment_master_joint_pl`), not "
             "the limit"),
    statement=("The program, test functions and limits of `netsor_moment_master_joint_pl`; φ, ψ jointly "
               "pseudo-Lipschitz; NO rank, pivot or nondegeneracy hypothesis; no initial data (Gaussian initial "
               "vectors: `netsor_initial_vectors`). "
               "(a) For every pseudo-Lipschitz f of any degree p, every h with (v ↦ h(v_<K, v_>=K)) pseudo-Lipschitz "
               "on Fin (K + K) → ℝ (a jointly pseudo-Lipschitz test of (moments, row), the H-var tests) and "
               "every moment m_b (b <= K), and every ε > 0, the bad event |average − limit| >= ε has probability "
               "<= C/n² (n >= 1, C < ∞ depending on the program, test and ε), the limit of the averages being E f(Z), "
               "E h(m*, Z) and m*_b (`Programs.GenX.momStar`). (b) The three families converge a.s. "
               + _COUPLING_NOTE + "Proof (P68, execution stability): bounded moments "
               "(`netsor_moment_master_joint_pl`) and the in-probability master theorem make a typical set "
               "(every matrix operator norm <= 8, (1/n) Σ_i |g_i|^(8D) <= n, moments within 1 of m*) of "
               "probability -> 1; on it the executed statistic moves by at most C n^(-1/4) on the Euclidean "
               "n^δ-neighbourhood of the executed rows (`ExecStable`, with Gaussian distance moments by the Poincaré "
               "inequality in `DistMoment` / `Concentrate`, `ExecL2`), and the in-probability statement upgrades to "
               "bad events O(n⁻²) (`ProgramsAS.master_complete_of_momBdd`), hence a.s. under every coupling "
               "(`ProgramsAS.master_as_of_momBdd`). Not covered: random initial scalars θ → θ̊ a.s. (complete "
               "convergence can fail there, P70 §4; a.s. on the given space is open), A3(1) parameter-only "
               "moments, non-pseudo-Lipschitz classes. Gaussian weights, square n x n matrices; the constant C is "
               "non-effective (it depends on the threshold N_ε of the in-probability statement): the rate serves "
               "summability, not a quantitative bound."),
    terms=(),
    lean_identity=f"""
{_HEAD}
  ((∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
      {_inv_sq("M", f"ε ≤ |{_GEN['avg']('Ws')}{chr(10)}      - {_GEN['lim']}|")}) ∧
   (∀ (h : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), {_COMPLETE_H} → ∀ (ε : ℝ), 0 < ε →
      {_inv_sq("M", f"ε ≤ |{_complete_hvar('Ws')}{chr(10)}      - ({_COMPLETE_HLIM})|")}) ∧
   (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      {_inv_sq("M", f"ε ≤ |{_GEN['mom']('Ws')}{chr(10)}      - {_STAB_MS} b|")})) ∧
  ({_coupling("M")}
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_GEN['avg']('(W n ω)')}) Filter.atTop
        (nhds ({_GEN['lim']}))) ∧
    (∀ (h : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), {_COMPLETE_H} →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_complete_hvar('(W n ω)')}) Filter.atTop
        (nhds ({_COMPLETE_HLIM}))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun n => {_GEN['mom']('(W n ω)')}) Filter.atTop
      (nhds ({_STAB_MS} b)))
""",
)

NETSOR_MOMENT_NORM_COMPLETE = Claim(
    name="netsor_moment_norm_complete",
    used_by=("complete convergence of the real-power empirical moments (1/n) Σ_i |g_i|^q of the executed G-vars, "
             "q > 0 not necessarily an integer: the rate strengthening of the bounded-moment statement of "
             "`netsor_moment_master_joint_pl`. No rule reads it"),
    statement=("The program and limits of `netsor_moment_master_joint_pl` (sup norm on Fin K → ℝ); φ, ψ jointly "
               "pseudo-Lipschitz; no rank hypothesis. For every real q > 0 and ε > 0, P(|(1/n) Σ_i |g_i|^q − "
               "E |Z|^q| >= ε) <= C/n² (n >= 1, C < ∞ depending on the program, q and ε; non-effective, through the "
               "threshold N_ε of the in-probability statement, so the rate serves summability). Proof (P68 (39)): "
               "`ProgramsAS.normRpow_complete`, which approximates |u|^q by pseudo-Lipschitz averages of "
               "`netsor_moment_master_complete` (a) and truncates by the bounded moments of "
               "`netsor_moment_master_joint_pl`."),
    terms=(),
    lean_identity=f"""
{_HEAD}
  ∀ q : ℝ, 0 < q → ∀ (ε : ℝ), 0 < ε →
    {_inv_sq("M", f"ε ≤ |(∑ i, ‖{_COMPLETE_G} Ws i‖ ^ q) / n{chr(10)}      - ∫ ξ, ‖{_COMPLETE_Z}‖ ^ q ∂(Programs.stdPi K)|")}
""",
)

NETSOR_RANK_STABILITY_RATE = Claim(
    name="netsor_rank_stability_rate",
    used_by=("the rank hypothesis `RankStableI` of `netsor_moment_master_rate`, discharged as "
             "`netsor_rank_stability` discharges `RankStableG`"),
    statement=("NETSOR⊤+ with φ, ψ jointly pseudo-Lipschitz, horizon K. (0) `RankStableI ProbRate` is "
               "`RankStableG` (definitional). For every rate ideal I: (1) `NonDegenerateG` implies `RankStableI I` "
               "(immediate: no zero limit pivot to constrain); (2) `DegMomentFree` implies it: each "
               "zero-limit-pivot use is an exact fixed linear combination of the earlier inputs of its class at "
               "every width (`netsor_rank_stability` (2)), so its empirical pivot is 0 surely and the pivot events "
               "have probability 0; (3) `MomentFree φ` (general NETSOR⊤) implies it; (4) `RankStableI I` implies "
               "`RankStableG` (immediate: rate ideals are null). So NETSOR⊤ and NETSOR⊤+ programs whose degenerate "
               "uses do not read the moments get O(n⁻²) and a.s. with no rank hypothesis."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ),
  (Rate.RankStableI Rate.ProbRate mat tr σ φ ψ K ↔ Programs.GenX.RankStableG mat tr σ φ ψ K) ∧
  ∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I →
    (Programs.GenX.NonDegenerateG mat tr σ φ ψ K → Rate.RankStableI I mat tr σ φ ψ K) ∧
    (Programs.GenX.DegMomentFree mat tr σ φ ψ K → Rate.RankStableI I mat tr σ φ ψ K) ∧
    (Programs.GenX.MomentFree φ → Rate.RankStableI I mat tr σ φ ψ K) ∧
    (Rate.RankStableI I mat tr σ φ ψ K → Programs.GenX.RankStableG mat tr σ φ ψ K)
""",
)

NETSOR_ASRANKSTAB_BRIDGE = Claim(
    name="netsor_asrankstab_bridge",
    used_by=("discharging the rank hypotheses `RankStableG` (`netsor_moment_master_theorem`, the piecewise and block "
             "theorems) and `RankStableI SummableRate` (`netsor_moment_master_rate` part 2) from Yang's assumption "
             "(docs/formalization.md, L4 coverage, G4)"),
    statement=("NETSOR⊤+, φ, ψ jointly pseudo-Lipschitz, horizon K; H: the executed inputs of uses t <= u < K of "
               "the class of u. (1) TP3's form (`ProgramsAS.YangRankStable`, "
               "`assm:asRankStab` [A:103]: a.s. for large n, rank H = rank of the limit Gram matrix (E Z^a Z^b)) "
               "gives `RankStableG` under any coupling of the widths and `RankStableI SummableRate` under the "
               "independent product coupling. (2) TP1/TP2's conditional form (`ProgramsAS.YangRankStableCond`: if "
               "(1/n) HᵀH -> C̊ a.s. then a.s. for large n rank H = rank C̊) gives `RankStableI SummableRate` under "
               "the product coupling. Proof: a zero limit pivot keeps the limit Gram rank when u is added, so "
               "x̃^u is in the span of the earlier ones, its empirical pivot 0 a.s. for large n; then a.s. eventually "
               "-> in probability, and second Borel–Cantelli (`as_coupling`). (2) by induction over u: summable "
               "earlier pivots give summable, hence a.s., Gram convergence, the premise with C̊ = the limit Gram. "
               "Z is Lean's (G3). Not vacuous beyond `DegMomentFree` and `NonDegenerateG`: "
               "`netsor_asrankstab_witness`."),
    terms=(),
    lean_identity="""
∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ),
  (∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P] (W : ∀ n, Ω → Programs.Idx M n → ℝ),
    (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw M n) →
    ProgramsAS.YangRankStable mat tr σ φ ψ P W K → Programs.GenX.RankStableG mat tr σ φ ψ K) ∧
  (ProgramsAS.YangRankStable mat tr σ φ ψ (Measure.infinitePi fun n => Programs.matsLaw M n) (fun n ω => ω n) K →
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K) ∧
  (ProgramsAS.YangRankStableCond mat tr σ φ ψ (Measure.infinitePi fun n => Programs.matsLaw M n) (fun n ω => ω n) K →
    Rate.RankStableI Rate.SummableRate mat tr σ φ ψ K)
""",
)

_YW = "ProgramsAS.ywMat ProgramsAS.ywTr ProgramsAS.ywSig ProgramsAS.ywPhi ProgramsAS.ywPsi"

NETSOR_ASRANKSTAB_WITNESS = Claim(
    name="netsor_asrankstab_witness",
    used_by="non-vacuity of `netsor_asrankstab_bridge` beyond `DegMomentFree` and `NonDegenerateG`",
    statement=("One matrix W used forward four times on x̃⁰ = x̃¹ = x̃³ = 1 and x̃² = (1 + m²) 1, m = (1/n) Σ_i (g⁰_i)² "
               "(`ProgramsAS.ywMat`, `ywTr`, `ywSig`, `ywPhi`, `ywPsi`; φ, ψ jointly pseudo-Lipschitz). Use 2 has a "
               "zero limit pivot, reads a random moment and is used again, so the program is neither "
               "`DegMomentFree` nor `NonDegenerateG`. Every input is a multiple >= 1 of the ones vector at every "
               "width and in the limit, so both of Yang's forms hold exactly under every coupling and horizon, and "
               "the bridge gives `RankStableG` and `RankStableI SummableRate`."),
    terms=(),
    lean_identity=f"""
¬ Programs.GenX.DegMomentFree {_YW} 4 ∧ ¬ Programs.GenX.NonDegenerateG {_YW} 4 ∧
  Programs.GenX.JointPL ProgramsAS.ywPhi ∧ Programs.GenX.JointPL ProgramsAS.ywPsi ∧
  (∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx 1 n → ℝ) (K : ℕ),
    ProgramsAS.YangRankStable {_YW} P W K ∧ ProgramsAS.YangRankStableCond {_YW} P W K) ∧
  Programs.GenX.RankStableG {_YW} 4 ∧ Rate.RankStableI Rate.SummableRate {_YW} 4
""",
)

NETSOR_MLP_SGD_STEP_RATE = Claim(
    name="netsor_mlp_sgd_step_rate",
    used_by=("the engine's SGD μP exponents (lr ∝ n on the input layer, Θ(1) on the hidden matrix, ∝ 1/n on the "
             "readout) give a deterministic O(1) limit, a.s., of one SGD step of an MLP (output after the step, "
             "feature changes): strengthens `netsor_mlp_sgd_step_limit` (its program is the executed step, "
             "`netsor_mlp_sgd_step_executed`)"),
    statement=("The program and hypotheses of `netsor_mlp_sgd_step_limit` (act, act', ℓ' Lipschitz, act ≢ 0, "
               "act' ≢ 0, ℓ'(0) ≠ 0). (1) Every pseudo-Lipschitz average of the seven G-vars and every moment "
               "(b <= 7; the output after the step is m_7) has bad-event probabilities <= C/n² for n >= 1 (C "
               "depending on the test function and ε, not explicit). (2) They converge a.s. " + _COUPLING_NOTE +
               "The rank hypothesis is discharged exactly: `NonDegenerateG` holds (`netsor_mlp_sgd_step_limit`), so "
               "`RankStableI I` holds in every I. The degenerate case (e.g. ℓ'(0) = 0, the squared loss with "
               "target 0) is `netsor_mlp_sgd_step_free_as`, for degree-1 tests."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ x, act x ≠ 0) → (∃ y, dact y ≠ 0) → dl 0 ≠ 0 →
  {_rate_concl(_MLP, "5", "7", _inv_sq)} ∧
  ({_coupling("5")}
    {_as_concl(_MLP, "7")})
""",
)

NETSOR_MLP_T_STEPS_AS = Claim(
    name="netsor_mlp_t_steps_as",
    used_by=("the engine's SGD μP exponents give a deterministic O(1) limit, a.s., of T SGD steps of an MLP (the "
             "outputs f_0, ..., f_T along training): strengthens `netsor_mlp_t_steps`"),
    statement=("The T-step program and hypotheses of `netsor_mlp_t_steps` (act, act', ℓ' Lipschitz; act injective "
               "and bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0). tanh with the logistic loss "
               "qualifies; excluded: the squared loss for every target (ℓ'(f) = f − y vanishes at f = y), and relu, "
               "gelu, silu (not injective, or act' has a zero). (1) Every pseudo-Lipschitz average of the G-vars "
               "and every moment (the outputs f_t, the update inner products) has bad-event probabilities <= C/n² "
               "for n >= 1 (C not explicit). (2) They converge a.s. " + _COUPLING_NOTE +
               "The rank hypothesis is discharged exactly (`NonDegenerateG`, `netsor_mlp_t_steps`). The hypotheses of "
               "`netsor_mlp_t_steps_free` (which include the squared loss) are `netsor_mlp_t_steps_free_as`, for "
               "degree-1 tests."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  {_T_HYPS}
  {_rate_concl(_TS, "(Programs.GenX.tK T + 1)", "(Programs.GenX.tK T)", _inv_sq)} ∧
  ({_coupling("(Programs.GenX.tK T + 1)")}
    {_as_concl(_TS, "(Programs.GenX.tK T)")})
""",
)

NETSOR_MLP_T_STEPS_EXECUTED_AS = Claim(
    name="netsor_mlp_t_steps_executed_as",
    used_by=("the EXECUTED network's outputs from iid N(0, 1) initial weights along T μP SGD steps (the engine's "
             "SGD μP exponents) converge a.s. and with O(n⁻²) bad events: strengthens "
             "`netsor_mlp_t_steps_executed` (2)"),
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "μP SGD steps on x0 = (1, 0), `Programs.GenX.sgdRun`), hypotheses of `netsor_mlp_t_steps`. " + _NET_LAW +
               "(1) For t <= T and ε > 0, the output after t steps is at distance >= ε from the limit moment f*_t "
               "with probability <= C/n² for n >= 1 (C not explicit). (2) A.s. the outputs after every t <= T steps "
               "converge to f*_t simultaneously. Proof: U's second column is never read at x0 "
               "(`network_unused_input_column_run`), so `netLawD 2` and the program's arrays (`tState`, the network "
               "read from blocks 0, 1, 2, U's unused second column from block 3) give the same bad-event "
               "probabilities (`matsLaw_map_blockNetworkD`, `tState_eq_sgdRun`); at every width the output is the "
               "program moment f_t (`netsor_mlp_t_steps_executed` (1)), so the bad events are those of "
               "`netsor_mlp_t_steps_as`. Incomparable with `netsor_mlp_t_steps_executed_free_as`: that one needs "
               "act' bounded, this one act bounded injective, act' ≠ 0, ℓ' ≠ 0."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  {_T_HYPS}
  (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    {_inv_sq_of("Programs.GenX.netLawD 2 n", "θ", f"ε ≤ |{_t_out('θ', 't')}{chr(10)}      - {_T_LIM}|")}) ∧
  ({_net_coupling()}
    ∀ᵐ ω ∂P, ∀ t ≤ T, Filter.Tendsto (fun n => {_t_out('(Θ n ω)', 't')}) Filter.atTop
      (nhds ({_T_LIM})))
""",
)

NETSOR_MLP_TANH_LOGISTIC_AS = Claim(
    name="netsor_mlp_tanh_logistic_as",
    used_by=("a concrete executed network (tanh, logistic loss) whose output after one μP SGD step (the engine's SGD "
             "μP exponents) from iid N(0, 1) weights converges a.s. and with O(n⁻²) bad events: strengthens the limit "
             "part of `netsor_mlp_tanh_logistic`"),
    statement=("act = tanh, the logistic loss; the executed output after one μP SGD step on x0 = (1, 0) "
               "(`Programs.GenX.sgdRun`), evaluated on x̄ = (ρ, s). " + _NET_LAW + "(1) The output is at distance >= ε "
               "from the limit m*_7 with probability <= C/n² for n >= 1 (C not explicit). (2) A.s. it converges to "
               "m*_7. No hypothesis is left: tanh and the logistic loss satisfy those of "
               "`netsor_mlp_step_executed_free_as` "
               "(tanh' = 1 − tanh² is bounded by 1 and Lipschitz, `tanh_sq_le_one`, `lip_tanh`, `lip_dtanh`; "
               "ℓ' = the logistic derivative is Lipschitz, `lip_dlogistic`). Proof: an instance of `netsor_mlp_step_executed_free_as`."),
    terms=(),
    lean_identity=f"""
∀ (ρ s η : ℝ),
  (∀ (ε : ℝ), 0 < ε →
    {_inv_sq_of("Programs.GenX.netLawD 2 n", "θ", f"ε ≤ |{_tanh_out('θ')}{chr(10)}      - {_TANH_LIM}|")}) ∧
  ({_net_coupling()}
    ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_tanh_out('(Θ n ω)')}) Filter.atTop (nhds ({_TANH_LIM})))
""",
)

_FREE_HYPS = "Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) →"
_FREE_NEW = ("NO nondegeneracy hypothesis: act ≢ 0, act' ≢ 0, ℓ'(0) ≠ 0 are not assumed, so degenerate cases are "
             "covered: ℓ'(0) = 0 (the squared loss with target 0, where the limit dynamics stay frozen at init, "
             "f*_0 = 0) and ℓ'(f*_t) = 0 at a later limit output (t >= 1, the nontrivial case; the limit pivot of "
             "Wᵀ is then 0 and the empirical one is not). tanh, sigmoid, gelu, silu, softplus qualify (act' bounded "
             "Lipschitz); relu does not. ")


def _free_proof(phi: str, psi: str, how: str = "") -> str:
    return (f"Proof: the inputs and moments of the program are `ProgramsAS.StableLipAt` (degree 0 and 1) at every "
            f"moment vector (`{phi}`, `{psi}`{how}), so `netsor_moment_master_stable_as` applies; its limits are "
            f"those written here (`momStar` unfolds to the moment limit).")


NETSOR_MLP_SGD_STEP_FREE_AS = Claim(
    name="netsor_mlp_sgd_step_free_as",
    used_by=("the engine's SGD μP exponents (lr ∝ n on the input layer, Θ(1) on the hidden matrix, ∝ 1/n on the "
             "readout) give a deterministic O(1) limit, a.s., of one SGD step of an MLP (output after the step, "
             "feature changes) with no nondegeneracy assumption: strengthens `netsor_mlp_sgd_step_limit_free` to "
             "O(n⁻²) and a.s., and extends `netsor_mlp_sgd_step_rate` to the degenerate cases"),
    statement=("The program and hypotheses of `netsor_mlp_sgd_step_limit_free` (one μP SGD step; act, act' and ℓ' "
               "Lipschitz, act' bounded; any Lipschitz ℓ', the logistic and the squared loss included). " + _FREE_NEW +
               "(1) Every degree-1 pseudo-Lipschitz average of the seven G-vars and every moment (b <= 7; the output "
               "after the step is m_7) has bad-event probabilities <= C/n² for n >= 1 (C depending on the test "
               "function and ε). "
               "(2) They converge a.s. " + _COUPLING_NOTE +
               _free_proof("stableLipAt_mlpPhi", "stableLipAt_mlpPsi") + " Degree-1 tests as in "
               "`netsor_mlp_sgd_step_limit_free`; `netsor_mlp_sgd_step_rate` has every degree under its hypotheses."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), {_FREE_HYPS}
  {_rate_concl(_MLP, "5", "7", _inv_sq, True)} ∧
  ({_coupling("5")}
    {_as_concl(_MLP, "7", True)})
""",
)

NETSOR_MLP_T_STEPS_FREE_AS = Claim(
    name="netsor_mlp_t_steps_free_as",
    used_by=("the engine's SGD μP exponents give a deterministic O(1) limit, a.s., of T SGD steps of an MLP (the "
             "outputs f_0, ..., f_T along training) with no nondegeneracy assumption: strengthens "
             "`netsor_mlp_t_steps_free` to O(n⁻²) and a.s., and extends `netsor_mlp_t_steps_as` to the squared "
             "loss and the degenerate cases with act' bounded (degree-1 tests)"),
    statement=("The T-step program and hypotheses of `netsor_mlp_t_steps_free` (act, act' and ℓ' Lipschitz, act' "
               "bounded). " + _FREE_NEW + "Also not assumed: act injective and bounded, act' never 0 and not "
               "constant, ℓ' never 0, η ≠ 0. (1) Every degree-1 pseudo-Lipschitz average of the G-vars and every "
               "moment (the outputs f_t, the update inner products) has bad-event probabilities <= C/n² for n >= 1. "
               "(2) They converge a.s. " + _COUPLING_NOTE +
               _free_proof("stableLipAt_tPhi", "stableLipAt_tPsi", ", by induction over the steps")),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), {_FREE_HYPS}
  {_rate_concl(_TS, "(Programs.GenX.tK T + 1)", "(Programs.GenX.tK T)", _inv_sq, True)} ∧
  ({_coupling("(Programs.GenX.tK T + 1)")}
    {_as_concl(_TS, "(Programs.GenX.tK T)", True)})
""",
)

NETSOR_MLP_T_STEPS_EXECUTED_FREE_AS = Claim(
    name="netsor_mlp_t_steps_executed_free_as",
    used_by=("the EXECUTED network's outputs from iid N(0, 1) weights along T μP SGD steps converge a.s. and with "
             "O(n⁻²) bad events with no nondegeneracy assumption (the engine's SGD μP exponents, squared loss "
             "included): strengthens `netsor_mlp_t_steps_executed_free` and `netsor_mlp_t_steps_network_law` (exactly "
             "its hypotheses, law and event, now with O(n⁻²) and a.s.)"),
    statement=("The executed network of `netsor_mlp_t_steps_executed_as` (`Programs.GenX.sgdRun` on x0 = (1, 0)) "
               "under the hypotheses of `netsor_mlp_t_steps_executed_free` (act, act' and ℓ' Lipschitz, act' "
               "bounded). " + _NET_LAW + _FREE_NEW + "(1) For t <= T and ε > 0 the output after t steps is at "
               "distance >= ε from the limit moment f*_t with probability <= C/n² for n >= 1 (C not explicit). "
               "(2) A.s. the outputs after every t <= T steps converge to f*_t simultaneously. Incomparable with "
               "`netsor_mlp_t_steps_executed_as` (that one needs act bounded injective, act' ≠ 0, ℓ' ≠ 0; this one "
               "act' bounded). Proof: `netsor_mlp_t_steps_free_as` for the moments f_t, transferred to `netLawD 2` "
               "exactly as in `netsor_mlp_t_steps_executed_as`."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ), {_FREE_HYPS}
  (∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    {_inv_sq_of("Programs.GenX.netLawD 2 n", "θ", f"ε ≤ |{_t_out('θ', 't')}{chr(10)}      - {_T_LIM}|")}) ∧
  ({_net_coupling()}
    ∀ᵐ ω ∂P, ∀ t ≤ T, Filter.Tendsto (fun n => {_t_out('(Θ n ω)', 't')}) Filter.atTop
      (nhds ({_T_LIM})))
""",
)

_MLP_LIM = _MLP["mlim"]("7")


def _step_out(th: str) -> str:
    return _run_out("act", f"(Programs.GenX.sgdRun act dact dl η {th} 1)", "![ρ, s]")


NETSOR_MLP_STEP_EXECUTED_FREE_AS = Claim(
    name="netsor_mlp_step_executed_free_as",
    used_by=("the EXECUTED network's output after one μP SGD step (the engine's SGD μP exponents) from iid N(0, 1) "
             "weights, for any activation, derivative and loss satisfying the `_free` hypotheses, converges a.s. and "
             "with O(n⁻²) bad events: the general form of `netsor_mlp_tanh_logistic_as` (tanh with the logistic loss "
             "is an instance)"),
    statement=("The executed one-step network of `netsor_mlp_tanh_logistic_as` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n, one μP "
               "SGD step on x0 = (1, 0), `Programs.GenX.sgdRun`) for ANY act, act', ℓ' with the hypotheses of "
               "`netsor_mlp_sgd_step_free_as` (act, act', ℓ' Lipschitz, act' bounded), evaluated on x̄ = (ρ, s). " +
               _NET_LAW + _FREE_NEW + "(1) The output is at distance >= ε from the limit m*_7 with probability <= C/n² "
               "for n >= 1 (C not explicit). (2) A.s. it converges to m*_7. Proof: the program's first three G-vars "
               "are the Gaussian columns of blocks 0, 1, 2 and W is block 3, so the network read as U = [g0, g1], W, "
               "v = g2 has exactly the law `netLawD 2` (`netLawD_apply_blocks`, `matsLaw_map_blockNetworkD`) and its "
               "output is the moment m_7 at every width (`net_out_after`), so the bad events are those of "
               "`netsor_mlp_sgd_step_free_as`."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), {_FREE_HYPS}
  (∀ (ε : ℝ), 0 < ε →
    {_inv_sq_of("Programs.GenX.netLawD 2 n", "θ", f"ε ≤ |{_step_out('θ')}{chr(10)}      - {_MLP_LIM}|")}) ∧
  ({_net_coupling()}
    ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_step_out('(Θ n ω)')}) Filter.atTop (nhds ({_MLP_LIM})))
""",
)

_W = "ProgramsAS.Witness."


def _w_prog(mat: str, phi: str) -> str:
    return f"{_W}{mat} {_W}wTr {_W}wSig {_W}{phi} {_W}wPsi 5"


def _w_stable(mat: str, phi: str) -> str:
    """The `netsor_moment_master_stable_as` hypotheses of a witness program at its limit moments."""
    ms = f"Programs.GenX.momStar {_w_prog(mat, phi)}"
    return (f"(∀ k < 5, ProgramsAS.StableLipAt 0 ({_W}{phi} k) (fun c : Fin k => {ms} c)) ∧\n"
            f"    (∀ b ≤ 5, ProgramsAS.StableLipAt 1 ({_W}wPsi b) (fun c : Fin b => {ms} c))")


RANK_STABILITY_WITNESS = Claim(
    name="rank_stability_witness",
    used_by=("shows that `RankStableI SummableRate` (`netsor_moment_master_rate`) is strictly stronger than "
             "`RankStableG` (`netsor_moment_master_theorem`), and that `RankStableG` itself can fail, on programs "
             "covered by `netsor_moment_master_stable_as`"),
    statement=("Two concrete NETSOR⊤+ programs (`ProgramsAS.Witness`, K = 5; Gaussian G-vars g0, g1, g2, moments "
               "m1 = ⟨g0⟩, m2 = ⟨g1⟩, and a degenerate pair of uses of one matrix, the earlier fed the input 1). "
               "(1) `wPhi` (x3 = relu(relu(m1)² − |m2|)·1): `RankStableG` holds, `RankStableI SummableRate` fails, "
               "and the `StableLipAt` hypotheses of `netsor_moment_master_stable_as` hold at its limit moments. The "
               "limit moments vanish, so the limit pivot of g3 is 0, while the empirical pivot is nonzero with "
               "probability between c/√n and a quantity → 0, not summable. (2) `vPhi` (x3 = 1 + relu(m1)·g0): "
               "`RankStableG` FAILS and the `StableLipAt` hypotheses hold; the limit pivot is 0 (m*_1 = 0) while "
               "P(empirical pivot ≠ 0) >= N(0, 1)((1, 2)) for n >= 2, so not even in-probability rank stability "
               "holds, yet the rank-free a.s. theorem applies. The nonzero limit shown, E Z_3² = 1, is that of "
               "the G-var of the degenerate use itself (instruction 3): its limit pivot is 0 and its coefficient on "
               "the earlier use is 1, so Z_3 = ξ_2. So summability of the zero-pivot events is not needed for the "
               "a.s. limit in general, and `RankStableG` is not necessary for it either."),
    terms=(),
    lean_identity=f"""
(Programs.GenX.RankStableG {_w_prog("wMat", "wPhi")} ∧
  ¬ Rate.RankStableI Rate.SummableRate {_w_prog("wMat", "wPhi")} ∧
  {_w_stable("wMat", "wPhi")}) ∧
(¬ Programs.GenX.RankStableG {_w_prog("vMat", "vPhi")} ∧
  ({_w_stable("vMat", "vPhi")}) ∧
  ∫ ξ, (Programs.GenX.zG {_W}vMat {_W}wTr {_W}wSig {_W}vPhi 5
      (Programs.GenX.thetaStarG {_w_prog("vMat", "vPhi")} 5) ξ ⟨3, by norm_num⟩) ^ 2 ∂(Programs.stdPi 5) = 1)
""",
)

_BLOCK_AVG = "(∑ j, f (Blocks.bvars S m {} K j)) / m"
_BLOCK_MOM = "Blocks.bmom S m (Blocks.bvars S m {} K) b"
_BLOCK_EMB = "(Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S) (Blocks.eψ S) (K * (D * D))"
_BLOCK_TEST = ("∀ (f : (Fin K → Fin D → ℝ) → ℝ), "
               "(∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →")

BLOCK_MASTER_RATE = Claim(
    name="block_master_rate",
    used_by=("reading the hidden vectors of transformer-shaped programs (rectangular weights, MLP expansion "
             "ratios, per-head nonlinearities; head_dim fixed, number of blocks m growing) as converging a.s., "
             "with bad events in every rate ideal: strengthens `block_master_theorem`, `block_moments` and "
             "`block_master_free`"),
    statement=("Block programs (the setting, test functions and limits of `block_master_theorem` and "
               "`block_moments`; `Blocks.BlockPL`). (1) For every rate ideal I: if the block nonlinearities do not "
               "read the moments (`Blocks.BlockMomentFree`), or the embedded program is rank stable at K D² with "
               "rate I (`Rate.RankStableI I`), then every block test average and every block moment b <= K "
               "has bad events in I. (2) Under `BlockMomentFree` or `RankStableI SummableRate`, they converge a.s. "
               "under any coupling of the dense weights (measurable W_m of law `Blocks.denseLaw S m`), for each "
               "fixed test function. Proof: each block event has, at every width, the probability of an event of "
               "the embedded square program (`Blocks.dense_event`), so `netsor_moment_master_rate` and "
               "`netsor_rank_stability_rate` transfer; (2) by `as_coupling`. The rank-free (`StableLipAt`) block "
               "analogue is open."),
    terms=(),
    lean_identity=f"""
∀ {{D : ℕ}} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ),
  (∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I →
    (Blocks.BlockMomentFree S ∨ Rate.RankStableI I {_BLOCK_EMB}) →
    ({_BLOCK_TEST} ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m {{Wd | ε ≤ |{_BLOCK_AVG.format("Wd")} - Blocks.blockLimit S K f|}})) ∧
    (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m {{Wd | ε ≤ |{_BLOCK_MOM.format("Wd")} - Blocks.blockMomLimit S K b|}}))) ∧
  ((Blocks.BlockMomentFree S ∨ Rate.RankStableI Rate.SummableRate {_BLOCK_EMB}) →
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ m, Ω → Blocks.DIdx S m → ℝ),
    (∀ m, Measurable (W m)) → (∀ m, P.map (W m) = Blocks.denseLaw S m) →
    ({_BLOCK_TEST}
      ∀ᵐ ω ∂P, Filter.Tendsto (fun m => {_BLOCK_AVG.format("(W m ω)")}) Filter.atTop
        (nhds (Blocks.blockLimit S K f))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun m => {_BLOCK_MOM.format("(W m ω)")}) Filter.atTop
      (nhds (Blocks.blockMomLimit S K b)))
""",
)

_IV_G = "Programs.IV.gvarsV mat tr σ φ ψ n {0}.1 K {0}.2"
_IV_AVG = "(∑ j, f (Fin.append ({0}.1 j) ({1} j))) / n"
_IV_MOM = "Programs.IV.momV ψ {0}.1 ({1}) b"
_IV_LIM = "∫ ξ, f (Programs.IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(Programs.stdPi (d + K))"
_IV_MLIM = "Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K b"
_IV_TEST = "∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →"
_IV_HTEST = ("∀ (h : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz "
             "(fun w : Fin (K + (d + K)) → ℝ => h (fun b => w (Fin.castAdd (d + K) b)) (fun c => w (Fin.natAdd K c))) "
             "L p →")
_IV_HAVG = "(∑ j, h (fun c : Fin K => Programs.IV.momV ψ {0}.1 ({1}) c) (Fin.append ({0}.1 j) ({1} j))) / n"
_IV_HLIM = ("∫ ξ, h (fun c : Fin K => Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K c) "
            "(Programs.IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ) ∂(Programs.stdPi (d + K))")
_IV_LAW = "Programs.IV.ivLaw M n μ S"


def _iv(form: str, q: str) -> str:
    return form.format(q, _IV_G.format(q))


NETSOR_INITIAL_VECTORS = Claim(
    name="netsor_initial_vectors",
    used_by=("TP IV Setup 7.2's initial vectors (inputs, embeddings, biases with iid Gaussian rows of any mean and "
             "covariance) in the master theorem: TP4 Thm 7.4 for jointly pseudo-Lipschitz programs that read them, "
             "with no rank hypothesis, O(n⁻²) bad events and a.s. under every coupling (extends "
             "`netsor_moment_master_complete`). No rule reads it: the TP calculator's Gaussian-matrix rules read only "
             "`netsor_moment_master_joint_pl`, which has no initial vectors"),
    statement=("NETSOR⊤+ with d initial vectors (`Programs.IV.gvarsV`): rows v_j iid N(μ, S) (Mathlib's "
               "`multivariateGaussian`; S positive semidefinite, otherwise Mathlib's junk value, the point mass at "
               "μ) independent of the M matrices (`IV.ivLaw`); inputs σ_k φ_k(m; v_j, g_j), moments ψ_b(m; v_j, "
               "g_j). (1) Exactly at every n: the encoding (d fresh matrices on the input 1, then v = μ + √S ξ "
               "inside φ, ψ) has G-vars (ξ, g), and (μ + √S ξ, first M matrices) has law `ivLaw`. (2) The limit row "
               "`IV.zV` (ξ ~ N(0, I)) has v = μ + √S ξ_(<d) and reads ξ_(<d) only through it "
               "(TP IV Def 7.3). (3) φ, ψ jointly pseudo-Lipschitz in (moments, v, g) (`IV.JointPLV`), NO rank, "
               "pivot or nondegeneracy hypothesis: for every pseudo-Lipschitz test f of (v_j, g_j), every h with "
               "(moments, v_j, g_j) ↦ h jointly pseudo-Lipschitz, every moment m_b (b <= K) and ε > 0, the bad "
               "event |average − limit| >= ε has probability <= C/n² (n >= 1; C < ∞ depends on the program, test "
               "and ε and is non-effective), against E f(Z), E h(m*, Z) (m*_b = `IV.momLimV`) and m*_b; and the "
               "three converge a.s. under any coupling of law `ivLaw`. Proof: `IV.gvarsT_enc`, `IV.map_encSplit` "
               "(orthonormal linear map), `IV.zV_congr`; the encoding is jointly pseudo-Lipschitz "
               "(`IV.jointPL_encPhi`), so `netsor_moment_master_complete` holds for it "
               "(`ProgramsAS.iv_master_complete`), and its bad events are the program's (`ProgramsAS.cvI_ivLaw`, "
               "`IV.avg_enc`, `IV.mom_enc`)."),
    terms=(),
    lean_identity=f"""
∀ {{M d : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ),
  (∀ n, (Programs.matsLaw (M + d) n).map
      (fun Ws => (Programs.IV.vOf μ (CFC.sqrt S) Ws, Programs.IV.restr Ws)) = Programs.IV.ivLaw M n μ S) ∧
  (∀ n (Ws : Programs.Idx (M + d) n → ℝ), Programs.GenX.gvarsT (Programs.IV.encMat mat d) (Programs.IV.encTr tr d)
      (Programs.GenX.xM (Programs.IV.encSig σ d) (Programs.IV.encPhi μ (CFC.sqrt S) φ)
        (Programs.IV.encPsi μ (CFC.sqrt S) ψ)) n (d + K) Ws
    = fun j => Fin.append (Programs.IV.xiOf Ws j)
        (Programs.IV.gvarsV mat tr σ φ ψ n (Programs.IV.vOf μ (CFC.sqrt S) Ws) K (Programs.IV.restr Ws) j)) ∧
  (∀ (ξ : Fin (d + K) → ℝ) (i : Fin d), Programs.IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ (Fin.castAdd K i)
    = μ i + ∑ l, CFC.sqrt S i l * ξ (Fin.castAdd K l)) ∧
  (∀ ξ ξ' : Fin (d + K) → ℝ, (∀ i : Fin K, ξ (Fin.natAdd d i) = ξ' (Fin.natAdd d i)) →
    Matrix.mulVec (CFC.sqrt S) (fun l => ξ (Fin.castAdd K l))
      = Matrix.mulVec (CFC.sqrt S) (fun l => ξ' (Fin.castAdd K l)) →
    Programs.IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ = Programs.IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ') ∧
  (Programs.IV.JointPLV φ → Programs.IV.JointPLV ψ →
    (({_IV_TEST} ∀ (ε : ℝ), 0 < ε →
        {_inv_sq_of(_IV_LAW, "q", f"ε ≤ |{_iv(_IV_AVG, 'q')} - {_IV_LIM}|")}) ∧
      ({_IV_HTEST} ∀ (ε : ℝ), 0 < ε →
        {_inv_sq_of(_IV_LAW, "q", f"ε ≤ |{_iv(_IV_HAVG, 'q')} - ({_IV_HLIM})|")}) ∧
      (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
        {_inv_sq_of(_IV_LAW, "q", f"ε ≤ |{_iv(_IV_MOM, 'q')} - {_IV_MLIM}|")})) ∧
    (∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω)
        (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      ({_IV_TEST}
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_iv(_IV_AVG, "(q n ω)")}) Filter.atTop (nhds ({_IV_LIM}))) ∧
      ({_IV_HTEST}
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_iv(_IV_HAVG, "(q n ω)")}) Filter.atTop (nhds ({_IV_HLIM}))) ∧
      ∀ᵐ ω ∂P, ∀ b ≤ K,
        Filter.Tendsto (fun n => {_iv(_IV_MOM, "(q n ω)")}) Filter.atTop (nhds ({_IV_MLIM}))))
""",
)

_BPI_Z = "Programs.IV.zBP mat tr σ φ μ (CFC.sqrt S) K"
_BPI_G = "Programs.IV.gvarsV mat tr σ (Programs.IV.liftV φ) Programs.IV.zeroV n {0}.1 K {0}.2"
_BPI_LIM = f"∫ ξ, f ({_BPI_Z} ξ) ∂(Programs.stdPi (d + K))"


def _bpi_avg(q: str) -> str:
    return _IV_AVG.format(q, _BPI_G.format(q))


NETSOR_BPLIKE_INPUTS = Claim(
    name="netsor_bplike_inputs",
    used_by=("TP2's BP-like master theorem as stated (input G-vars N(μ, Σ), readouts, `eqn:extendedMuSigma`) and "
             "TP1's NETSOR limit N(μ, Σ) with Gaussian inputs of any mean: `netsor_initial_vectors` composed with "
             "the BP-like Gaussian limit of `netsor_bplike_master_as`"),
    statement=("TP2's BP-like NETSOR⊤ master theorem with input G-vars (docs/papers/tp2.md "
               "`thm:netsorTMasterTheoremFormal`, `defn:BPlike`, `eqn:extendedMuSigma`). Inputs: d G-vars with "
               "iid N(μ, S) rows, S ⪰ 0, independent of the M matrices (`IV.ivLaw`); readouts marked by ro, mean 0, "
               "S_ij = 0 if exactly one of i, j is a readout. Program `IV.gvarsV` with φ_k(v_j, g_j) "
               "pseudo-Lipschitz. BP-like in the user's φ (`IV.BPLikeV`): as an identity on all of ℝ^(d+k), "
               "negating the readouts and the transposed uses negates φ_k of a transposed use and fixes φ_k of a "
               "forward use. Then the limit row Z = `IV.zBP` is (μ, 0) + Bξ, ξ ~ N(0, I); "
               "Cov Z^v = S; Z^v uncorrelated with Z^g; E Z^g_s Z^g_t = σ_sσ_t E φ_s φ_t(Z) for uses of one matrix "
               "in one orientation, else 0; PL test averages of (v_j, g_j) have bad events in every rate ideal and "
               "converge a.s. under any coupling. (0) Transpose-free programs (TP1 NETSOR) are BP-like with no "
               "readouts. This claim requires parity on all G-var values and PL φ, ψ. "
               "`netsor_bplike_plus_master_as` uses parity on the executed program with moment feedback."),
    terms=(),
    lean_identity=f"""
(∀ {{d : ℕ}} (tr : ℕ → Bool) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) (K : ℕ), (∀ k, tr k = false) →
  Programs.IV.BPLikeV tr φ (fun _ => false) K) ∧
∀ {{M d : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (ro : Fin d → Bool) (K : ℕ),
  (∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) → S.PosSemidef →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) → Programs.IV.BPLikeV tr φ ro K →
  (∃ B : Fin (d + K) → Fin (d + K) → ℝ, ∀ ξ, {_BPI_Z} ξ = Fin.append μ 0 + Programs.mv B ξ) ∧
  (∀ i j : Fin d, ∫ ξ, ({_BPI_Z} ξ (Fin.castAdd K i) - μ i) * ({_BPI_Z} ξ (Fin.castAdd K j) - μ j)
    ∂(Programs.stdPi (d + K)) = S i j) ∧
  (∀ (i : Fin d) (t : Fin K), ∫ ξ, ({_BPI_Z} ξ (Fin.castAdd K i) - μ i) * {_BPI_Z} ξ (Fin.natAdd d t)
    ∂(Programs.stdPi (d + K)) = 0) ∧
  (∀ s t : Fin K, ∫ ξ, {_BPI_Z} ξ (Fin.natAdd d s) * {_BPI_Z} ξ (Fin.natAdd d t) ∂(Programs.stdPi (d + K))
    = if mat s = mat t ∧ tr s = tr t then σ s * σ t
      * ∫ ξ, φ s (fun c => {_BPI_Z} ξ (Fin.castLE (Nat.add_le_add_left s.isLt.le d) c))
        * φ t (fun c => {_BPI_Z} ξ (Fin.castLE (Nat.add_le_add_left t.isLt.le d) c)) ∂(Programs.stdPi (d + K))
      else 0) ∧
  (∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I → {_IV_TEST} ∀ (ε : ℝ), 0 < ε →
    I (fun n => Programs.IV.ivLaw M n μ S {{q | ε ≤ |{_bpi_avg("q")} - {_BPI_LIM}|}})) ∧
  ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω)
    (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
    (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
    {_IV_TEST} ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_bpi_avg("(q n ω)")}) Filter.atTop (nhds ({_BPI_LIM}))
""",
)

_S_X = "(ProgramsAS.xS σ φ ψ c)"
_S_P = "mat tr σ (ProgramsAS.atS φ c₀) (ProgramsAS.atS ψ c₀) K"
_S_AVG = "(∑ i, f (Programs.GenX.gvarsT mat tr " + _S_X + " n K {0} i)) / n"
_S_MOM = "Programs.GenX.momF (ProgramsAS.atS ψ (c n)) (Programs.GenX.gvarsT mat tr " + _S_X + " n K {0}) b"
_S_LIM = ("∫ ξ, f (Programs.GenX.zG mat tr σ (ProgramsAS.atS φ c₀) K (Programs.GenX.thetaStarG " + _S_P + " K) ξ) "
          "∂(Programs.stdPi K)")
_S_MLIM = "Programs.GenX.momStar " + _S_P + " b"

NETSOR_INITIAL_SCALARS = Claim(
    name="netsor_initial_scalars",
    used_by=("TP IV Setup 7.2's initial scalars in the rank-free master theorem: width-dependent coefficients c n "
             "→ c₀ (products of n^-a factors with a nonzero limit, schedules); extends "
             "`netsor_moment_master_stable_as`"),
    statement=("NETSOR⊤+ whose inputs and moments read r deterministic scalars c n at width n "
               "(`ProgramsAS.xS`: σ_k φ_k(c n; m; g_j), ψ_b(c n; m; g_j)) with c n → c₀. Hypotheses: (scalars, "
               "moments) as one coefficient vector (`joinS`) is `StableLipAt 0` for the inputs and `StableLipAt 1` "
               "for the moments at (c₀, m*), m* the limit moments of the program at c₀ (`atS`). No rank hypothesis. "
               "(0) Witness: c_i · g(u), g PL of degree q, is `StableLipAt q` at every point. (1) For every rate "
               "ideal I, degree-1 test averages and every moment have bad events in I against the limits of the "
               "program at c₀; (2) a.s. under any coupling. Proof: `scalar_close_I` (`frozen_close_I` is its "
               "scalar-free case). On the JointPL route the in-probability case, random scalars included, is "
               "`netsor_moment_random_scalars`; rates and a.s. on the JointPL route are open. Not covered: initial "
               "vectors on this route."),
    terms=(),
    lean_identity=f"""
(∀ {{r : ℕ}} (i : Fin r) (g : (k : ℕ) → (Fin k → ℝ) → ℝ) (k q : ℕ) (L : ℝ), Limits.PseudoLipschitz (g k) L q →
  ∀ m0 : Fin (r + k) → ℝ, ProgramsAS.StableLipAt q (ProgramsAS.joinS (fun k c _ u => c i * g k u) k) m0) ∧
∀ {{M r : ℕ}} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin r → ℝ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (c : ℕ → Fin r → ℝ) (c₀ : Fin r → ℝ) (K : ℕ),
  Filter.Tendsto c Filter.atTop (nhds c₀) →
  (∀ k < K, ProgramsAS.StableLipAt 0 (ProgramsAS.joinS φ k)
    (Fin.append c₀ fun b : Fin k => Programs.GenX.momStar {_S_P} b)) →
  (∀ b ≤ K, ProgramsAS.StableLipAt 1 (ProgramsAS.joinS ψ b)
    (Fin.append c₀ fun b' : Fin b => Programs.GenX.momStar {_S_P} b')) →
  (∀ (I : (ℕ → ENNReal) → Prop), Rate.RateIdeal I →
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 → ∀ (ε : ℝ), 0 < ε →
      I (fun n => Programs.matsLaw M n {{Ws | ε ≤ |{_S_AVG.format("Ws")} - {_S_LIM}|}})) ∧
    (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      I (fun n => Programs.matsLaw M n {{Ws | ε ≤ |{_S_MOM.format("Ws")} - {_S_MLIM}|}}))) ∧
  ({_coupling("M")}
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1 →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_S_AVG.format("(W n ω)")}) Filter.atTop (nhds ({_S_LIM}))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun n => {_S_MOM.format("(W n ω)")}) Filter.atTop (nhds ({_S_MLIM})))
""",
)

CLAIMS: tuple[Claim, ...] = (AS_RATE_IDEALS, AS_COUPLING, NETSOR_GENERAL_MASTER_AS, NETSOR_BPLIKE_MASTER_AS,
                             NETSOR_BPLIKE_PLUS_MASTER_AS, NETSOR_BPLIKE_WITNESS, NETSOR_MOMENT_MASTER_RATE,
                             NETSOR_MOMENT_MASTER_STABLE_AS, NETSOR_MOMENT_MASTER_COMPLETE,
                             NETSOR_MOMENT_NORM_COMPLETE, NETSOR_RANK_STABILITY_RATE, NETSOR_ASRANKSTAB_BRIDGE,
                             NETSOR_ASRANKSTAB_WITNESS,
                             NETSOR_MLP_SGD_STEP_RATE,
                             NETSOR_MLP_T_STEPS_AS, NETSOR_MLP_SGD_STEP_FREE_AS, NETSOR_MLP_T_STEPS_FREE_AS,
                             NETSOR_MLP_T_STEPS_EXECUTED_AS, NETSOR_MLP_T_STEPS_EXECUTED_FREE_AS,
                             NETSOR_MLP_TANH_LOGISTIC_AS, NETSOR_MLP_STEP_EXECUTED_FREE_AS,
                             RANK_STABILITY_WITNESS, BLOCK_MASTER_RATE, NETSOR_INITIAL_VECTORS,
                             NETSOR_BPLIKE_INPUTS, NETSOR_INITIAL_SCALARS)

__all__ = claim_exports(globals())
