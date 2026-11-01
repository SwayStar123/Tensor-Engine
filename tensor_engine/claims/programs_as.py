"""Tensor Programs master theorem with almost-sure convergence (Yang's mode), via complete convergence.

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsAS.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsAS.lean` (lemmas under `formal/TensorEngine/Proofs/ProgramsAS/`).

Every limit of area Programs is in probability; Yang states the master theorem almost surely over the product of the
per-width probability spaces (docs/papers/tp2.md §2.15 [N:373-384]). These claims strengthen the in-probability
theorems (the bridge to the engine: `netsor_general_master_theorem`, `netsor_moment_master_theorem`,
`netsor_rank_stability`, the training corollaries of area Programs and `block_master_theorem`) to bad-event
probabilities in a rate ideal: O(n⁻²), hence summable, hence a.s. under EVERY coupling of the widths and, under the
product coupling, equivalent to a.s. Yang's test functions are polynomially bounded; ours are pseudo-Lipschitz
(inherited from area Programs). n⁻² is the rate of this proof (fourth-moment LLN), not the sharp one: O(n^-q) for every
q is expected (Marcinkiewicz–Zygmund), not proved, and TP IVb's a.s. rate (c − c̊ = Õ(n^-1/2), i.e.
n^(1/2−δ)(c − c̊) → 0 a.s., docs/papers/tp4b.md Thm 2.6.10 [tex: TP4b.tex:1219-1239]) is not covered. No rule computes
from them and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsAS"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.ProductMeasure", "TensorEngine.Proofs.Blocks.Block",
                                 "TensorEngine.Proofs.NetLaw.Transport",
                                 "TensorEngine.Proofs.Programs.Degenerate.FrozenDefs",
                                 "TensorEngine.Proofs.ProgramsAS.StableDefs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_IDEAL = ("A rate ideal (`ProgramsAS.RateIdeal`) is a class of null sequences of bad-event probabilities closed under "
          "eventual domination of a sequence bounded by 1 and under sums, containing C/(n+1)² for every finite C; "
          "instances `ProbRate` (→ 0), `SummableRate` (∑ < ∞) and `InvSqRate` (∃ C < ∞, ∀ n >= 1, a_n <= C/n²). ")
_COUPLING_NOTE = ("A.s. is over ANY coupling of the widths (any probability space with measurable maps W_n of law "
                  "`matsLaw M n`; no independence across n), including Yang's product coupling (`as_coupling`), and "
                  "for each fixed test function (the null set depends on it, as in Yang's statement). ")
_RATE_PROOF = ("Proof: `thetaHatGM_cvI_deg`, `netsorGenM_master_I`, `netsorGenM_moments_I`, of which the "
               "in-probability theorems (`thetaHatGM_cvp_deg`, `netsorGenM_master_deg`, `netsorGenM_moments_deg`) are "
               "the instances I = `ProbRate`: they only use exact law identities (every n) and unions of finitely "
               "many bad events, and the LLN for pseudo-Lipschitz functions of iid Gaussian rows is the "
               "fourth-moment LLN, rate O(n⁻²) (`ProgramsAS/Fourth.lean`). ")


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


def _test_binder(deg1: bool) -> str:
    """Quantifier over the test function: any pseudo-Lipschitz degree p, or degree 1."""
    return ("∀ (f : (Fin {K} → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L 1" if deg1 else
            "∀ (f : (Fin {K} → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p")


def _rate_concl(p: dict, M: str, K: str, bound=_in_ideal, deg1: bool = False) -> str:
    """Test averages and moments with bad events bounded by ``bound`` (in the rate ideal I, or C/n²)."""
    avg = bound(M, f"ε ≤ |{p['avg']('Ws')}\n      - {p['lim']}|")
    mom = bound(M, f"ε ≤ |{p['mom']('Ws')}\n      - {p['mlim']('b')}|")
    return f"""({_test_binder(deg1).format(K=K)} → ∀ (ε : ℝ), 0 < ε →
    {avg}) ∧
  (∀ b ≤ {K}, ∀ (ε : ℝ), 0 < ε →
    {mom})"""


def _as_concl(p: dict, K: str, deg1: bool = False) -> str:
    """A.s. convergence of the test averages (each f) and of all moments, under the coupling W."""
    return f"""({_test_binder(deg1).format(K=K)} →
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
    used_by=("the rate ideals every other claim of the area is stated in (non-vacuity of `ProgramsAS.RateIdeal`); "
             "`ProbRate` recovers the in-probability theorems of area Programs"),
    statement=(_IDEAL + "Each of the three instances is a rate ideal, and every rate ideal sits between them: for a "
               "sequence bounded by 1, O(n⁻²) implies membership in I, and membership in I implies → 0 (so "
               "`InvSqRate` is the smallest and `ProbRate` the largest; with I = `SummableRate`, O(n⁻²) "
               "probabilities are summable)."),
    terms=(),
    lean_identity="""
ProgramsAS.RateIdeal ProgramsAS.ProbRate ∧ ProgramsAS.RateIdeal ProgramsAS.SummableRate ∧
  ProgramsAS.RateIdeal ProgramsAS.InvSqRate ∧
  ∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I → ∀ a : ℕ → ENNReal, (∀ n, a n ≤ 1) →
    (ProgramsAS.InvSqRate a → I a) ∧ (I a → ProgramsAS.ProbRate a)
""",
)

AS_COUPLING = Claim(
    name="as_coupling",
    used_by=("turns the summable bad-event bounds of this area into a.s. convergence (part 1), and shows that this "
             "is exactly Yang's a.s. statement over the product of the per-width spaces (docs/papers/tp2.md §2.15 [N:373-384]) (part 2)"),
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

NETSOR_MOMENT_MASTER_RATE = Claim(
    name="netsor_moment_master_rate",
    used_by=("reading the hidden vectors, outputs, loss derivatives and update inner products of finite-width SGD "
             "training steps (NETSOR⊤+) as converging to their μP limits a.s.: strengthens "
             "`netsor_moment_master_theorem`; with I = `ProbRate` part (1) is that theorem, I = `InvSqRate` gives "
             "O(n⁻²) and I = `SummableRate` a.s. convergence"),
    statement=("NETSOR⊤+ (the program, test functions and limits of `netsor_moment_master_theorem`; φ, ψ jointly "
               "pseudo-Lipschitz). (1) For every rate ideal I (`as_rate_ideals`): if the zero-limit-pivot events "
               "lie in I (`ProgramsAS.RankStableI I`: every use of a matrix used again before K whose limit pivot is "
               "0 has a nonzero empirical pivot only with probabilities in I) then for every pseudo-Lipschitz f and "
               "ε > 0 the bad-event probabilities P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) and, for every b <= K, "
               "P(|m_b − m*_b| >= ε) lie in I. (2) With I = `SummableRate` the averages and all moments converge "
               "a.s. " + _COUPLING_NOTE + "The rank hypothesis holds in every I under `NonDegenerateG` or "
               "`DegMomentFree` (`netsor_rank_stability_rate`). Under the product coupling, `RankStableI "
               "SummableRate` is the zero-pivot part of Yang's a.s. rank stability (`assm:asRankStab`, "
               "docs/papers/tp2.md [F:390-394]; equivalent by `as_coupling`), so (2) covers Yang's hypothesis "
               "class. It is strictly stronger than `RankStableG` (findings 2026-10-31, witness not formalized: "
               "there summability of the zero-pivot events is not needed for the a.s. limit, but some rank condition "
               "is needed in general, TP2 [F:395-402]). "
               "Without any rank hypothesis `netsor_moment_master_stable_as` gives O(n⁻²) and a.s. for the "
               "`StableLipAt` class (degree-1 tests). Open: a.s. under `RankStableG` alone for jointly "
               "pseudo-Lipschitz programs outside that class, and tests of degree > 1; the first missing lemma is "
               "rated higher-moment closeness of the executed and frozen G-vars: for every r, (1/n) Σ_i |P_i − F_i|^(2r) "
               "→ 0 with bad events in I. " + _RATE_PROOF),
    terms=(),
    lean_identity=f"""
{_HEAD}
  (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I → ProgramsAS.RankStableI I mat tr σ φ ψ K →
    {_rate_concl(_GEN, "M", "K")}) ∧
  (ProgramsAS.RankStableI ProgramsAS.SummableRate mat tr σ φ ψ K →
    {_coupling("M")}
    {_as_concl(_GEN, "K")})
""",
)

_STAB_MS = "Programs.GenX.momStar mat tr σ φ ψ K"

NETSOR_MOMENT_MASTER_STABLE_AS = Claim(
    name="netsor_moment_master_stable_as",
    used_by=("NETSOR⊤+ with NO rank or nondegeneracy hypothesis, almost surely and with O(n⁻²) bad events, for "
             "Lipschitz-stable nonlinearities: strengthens `netsor_moment_master_stable` on that class and covers "
             "the degenerate programs `netsor_moment_master_rate` excludes (zero-limit-pivot uses that read moments "
             "with non-summable or probability-one pivot events, e.g. the squared loss with target 0)"),
    statement=("The program, degree-1 test functions and limits of `netsor_moment_master_stable` (no joint regularity "
               "of φ, ψ in the moments). Hypotheses: every input φ_k (k < K) is `ProgramsAS.StableLipAt 0` and every "
               "moment map ψ_b (b <= K) is `StableLipAt 1` at the limit moments m* (`momStar`): for some r > 0, L, p "
               "and all m with |m − m*| <= r and rows u, u' (sup norms), |h(m; u) − h(m*; u')| <= L (1 + |u| + "
               "|u'|)^q (|u − u'| + (1 + |u'|)^p min(1, |m − m*| + |u − u'|)). The class contains Lipschitz "
               "functions of the row, coefficients Lipschitz at m*, sums, Lipschitz compositions, products with a "
               "factor bounded near m* and, for q = 1, products of two q = 0 members: ℓ'(m) v act'(h) with act' "
               "bounded Lipschitz, the inputs and moments of one μP SGD step, the findings witness "
               "relu(relu(m1)² − |m2|)·1. It excludes inputs x = g g' (two unbounded G-vars), coefficients only "
               "continuous at m*, and divisions by a moment with limit 0. NO rank or nondegeneracy hypothesis. "
               "(1) For every f pseudo-Lipschitz of degree 1 and ε > 0, P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) <= C/n² "
               "(n >= 1, C < ∞ depending on the program, f and ε), and the same for every moment m_b (b <= K) "
               "against m*_b; (2) the averages and all moments converge a.s. " + _COUPLING_NOTE + "Proof: the frozen "
               "program (moments replaced by m*) is moment-free, so its master theorem holds at every stage with "
               "bad events O(n⁻²) (`ProgramsAS.good_frozen_I`, rank stability exact) and has the same limit "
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
  (ProgramsAS.RankStableI ProgramsAS.ProbRate mat tr σ φ ψ K ↔ Programs.GenX.RankStableG mat tr σ φ ψ K) ∧
  ∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
    (Programs.GenX.NonDegenerateG mat tr σ φ ψ K → ProgramsAS.RankStableI I mat tr σ φ ψ K) ∧
    (Programs.GenX.DegMomentFree mat tr σ φ ψ K → ProgramsAS.RankStableI I mat tr σ φ ψ K) ∧
    (Programs.GenX.MomentFree φ → ProgramsAS.RankStableI I mat tr σ φ ψ K) ∧
    (ProgramsAS.RankStableI I mat tr σ φ ψ K → Programs.GenX.RankStableG mat tr σ φ ψ K)
""",
)

NETSOR_MLP_SGD_STEP_RATE = Claim(
    name="netsor_mlp_sgd_step_rate",
    used_by=("the engine's SGD μP exponents (lr ∝ n on the input layer, Θ(1) on the hidden matrix, ∝ 1/n on the "
             "readout) give an a.s. Θ(1) limit of one SGD step of an MLP (output after the step, feature changes): "
             "strengthens `netsor_mlp_sgd_step_limit` (its program is the executed step, "
             "`netsor_mlp_sgd_step_executed`)"),
    statement=("The program and hypotheses of `netsor_mlp_sgd_step_limit` (act, act', ℓ' Lipschitz, act ≢ 0, "
               "act' ≢ 0, ℓ'(0) ≠ 0). (1) Every pseudo-Lipschitz average of the seven G-vars and every moment "
               "(b <= 7; the output after the step is m_7) has bad-event probabilities <= C/n² for n >= 1 (C "
               "depending on the test function and ε). (2) They converge a.s. " + _COUPLING_NOTE + "The rank "
               "hypothesis is discharged exactly: `NonDegenerateG` holds (`netsor_mlp_sgd_step_limit`), so "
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

NETSOR_MLP_T_STEPS_RATE = Claim(
    name="netsor_mlp_t_steps_rate",
    used_by=("the engine's SGD μP exponents give an a.s. Θ(1) limit of T SGD steps of an MLP (the outputs f_0, "
             "..., f_T along training): strengthens `netsor_mlp_t_steps`"),
    statement=("The T-step program and hypotheses of `netsor_mlp_t_steps` (act, act', ℓ' Lipschitz; act injective "
               "and bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0). tanh with the logistic loss "
               "qualifies; excluded: the squared loss for every target (ℓ'(f) = f − y vanishes at f = y), and relu, "
               "gelu, silu (not injective, or act' has a zero). (1) Every pseudo-Lipschitz average of the G-vars "
               "and every moment (the outputs f_t, the update inner products) has bad-event probabilities <= C/n² "
               "for n >= 1. (2) They converge a.s. " + _COUPLING_NOTE + "The rank hypothesis is discharged exactly "
               "(`NonDegenerateG`, `netsor_mlp_t_steps`). The hypotheses of `netsor_mlp_t_steps_free` (which include the "
               "squared loss) are `netsor_mlp_t_steps_free_as`, for degree-1 tests."),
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
    used_by=("the EXECUTED network's outputs from iid N(0, 1) initial weights along T μP SGD steps (the engine's SGD μP "
             "exponents) converge a.s. and with O(n⁻²) bad events: strengthens `netsor_mlp_t_steps_executed` (2) and "
             "`netsor_mlp_t_steps_network_law`"),
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "μP SGD steps on x0 = (1, 0), `Programs.GenX.sgdRun`), hypotheses of `netsor_mlp_t_steps`. " + _NET_LAW +
               "(1) For t <= T and ε > 0, the output after t steps is at distance >= ε from the limit moment f*_t "
               "with probability <= C/n² for n >= 1. (2) A.s. the outputs after every t <= T steps converge to f*_t "
               "simultaneously. Proof: U's second column is never read at x0 (`network_unused_input_column_run`), so "
               "`netLawD 2` and the program's arrays (`tState`, the network read from blocks 0, 1, 2, U's unused "
               "second column from block 3) give the same bad-event probabilities (`matsLaw_map_blockNetworkD`, `tState_eq_sgdRun`); at every width the output "
               "is the program moment f_t (`netsor_mlp_t_steps_executed` (1)), so the bad events are those of "
               "`netsor_mlp_t_steps_rate`. The hypotheses of `netsor_mlp_t_steps_executed_free` are `netsor_mlp_t_steps_executed_free_as`."),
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
               "from the limit m*_7 with probability <= C/n² for n >= 1. (2) A.s. it converges to m*_7. No "
               "hypothesis is left: tanh and the logistic loss satisfy those of `netsor_mlp_sgd_step_rate` "
               "(`netsor_mlp_tanh_logistic`). Proof: the program's first three G-vars are the Gaussian columns of "
               "blocks 0, 1, 2 and W is block 3, so the network read as U = [g0, g1], W, v = g2 has exactly the law "
               "`netLawD 2` (`matsLaw_map_blockNetworkD`); the output is the moment m_7 at every width "
               "(`netsor_mlp_sgd_step_executed`), so the bad events are those of `netsor_mlp_sgd_step_rate`."),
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
_FREE_NEW = ("NO nondegeneracy hypothesis: act ≢ 0, act' ≢ 0, ℓ'(0) ≠ 0 are not assumed, so the degenerate cases "
             "where rank stability FAILS are covered, e.g. the squared loss with target 0 (ℓ'(f) = f: the limit "
             "pivot of Wᵀ is 0 and its empirical pivot is not). ")


def _free_proof(phi: str, psi: str, how: str = "") -> str:
    return (f"Proof: the inputs and moments of the program are `ProgramsAS.StableLipAt` (degree 0 and 1) at every "
            f"moment vector (`{phi}`, `{psi}`{how}), so `netsor_moment_master_stable_as` applies; its limits are "
            f"those written here (`momStar` unfolds to the moment limit).")


NETSOR_MLP_SGD_STEP_FREE_AS = Claim(
    name="netsor_mlp_sgd_step_free_as",
    used_by=("the engine's SGD μP exponents (lr ∝ n on the input layer, Θ(1) on the hidden matrix, ∝ 1/n on the "
             "readout) give an a.s. Θ(1) limit of one SGD step of an MLP (output after the step, feature changes) "
             "with no nondegeneracy assumption: strengthens `netsor_mlp_sgd_step_limit_free` to O(n⁻²) and a.s., "
             "and extends `netsor_mlp_sgd_step_rate` to the degenerate cases"),
    statement=("The program and hypotheses of `netsor_mlp_sgd_step_limit_free` (one μP SGD step; act, act' and ℓ' "
               "Lipschitz, act' bounded; the logistic or the squared loss). " + _FREE_NEW + "(1) Every degree-1 "
               "pseudo-Lipschitz average of the seven G-vars and every moment (b <= 7; the output after the step is "
               "m_7) has bad-event probabilities <= C/n² for n >= 1 (C depending on the test function and ε). "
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
    used_by=("the engine's SGD μP exponents give an a.s. Θ(1) limit of T SGD steps of an MLP (the outputs f_0, "
             "..., f_T along training) with no nondegeneracy assumption: strengthens `netsor_mlp_t_steps_free` to "
             "O(n⁻²) and a.s., and extends `netsor_mlp_t_steps_rate` to the squared loss and every degenerate case"),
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
             "included): strengthens `netsor_mlp_t_steps_executed_free` and extends `netsor_mlp_t_steps_executed_as`"),
    statement=("The executed network of `netsor_mlp_t_steps_executed_as` (`Programs.GenX.sgdRun` on x0 = (1, 0)) "
               "under the hypotheses of `netsor_mlp_t_steps_executed_free` (act, act' and ℓ' Lipschitz, act' "
               "bounded). " + _NET_LAW + _FREE_NEW + "(1) For t <= T and ε > 0 the output after t steps is at "
               "distance >= ε from the limit moment f*_t with probability <= C/n² for n >= 1. (2) A.s. the outputs "
               "after every t <= T steps converge to f*_t simultaneously. Proof: `netsor_mlp_t_steps_free_as` for "
               "the moments f_t, transferred to `netLawD 2` exactly as in `netsor_mlp_t_steps_executed_as`."),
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
               "rate I (`ProgramsAS.RankStableI I`), then every block test average and every block moment b <= K "
               "has bad events in I. (2) Under `BlockMomentFree` or `RankStableI SummableRate`, they converge a.s. "
               "under any coupling of the dense weights (measurable W_m of law `Blocks.denseLaw S m`), for each "
               "fixed test function. Proof: each block event has, at every width, the probability of an event of "
               "the embedded square program (`Blocks.dense_event`), so `netsor_moment_master_rate` and "
               "`netsor_rank_stability_rate` transfer; (2) by `as_coupling`."),
    terms=(),
    lean_identity=f"""
∀ {{D : ℕ}} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ),
  (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
    (Blocks.BlockMomentFree S ∨ ProgramsAS.RankStableI I {_BLOCK_EMB}) →
    ({_BLOCK_TEST} ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m {{Wd | ε ≤ |{_BLOCK_AVG.format("Wd")} - Blocks.blockLimit S K f|}})) ∧
    (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m {{Wd | ε ≤ |{_BLOCK_MOM.format("Wd")} - Blocks.blockMomLimit S K b|}}))) ∧
  ((Blocks.BlockMomentFree S ∨ ProgramsAS.RankStableI ProgramsAS.SummableRate {_BLOCK_EMB}) →
    ∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ m, Ω → Blocks.DIdx S m → ℝ),
    (∀ m, Measurable (W m)) → (∀ m, P.map (W m) = Blocks.denseLaw S m) →
    ({_BLOCK_TEST}
      ∀ᵐ ω ∂P, Filter.Tendsto (fun m => {_BLOCK_AVG.format("(W m ω)")}) Filter.atTop
        (nhds (Blocks.blockLimit S K f))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun m => {_BLOCK_MOM.format("(W m ω)")}) Filter.atTop
      (nhds (Blocks.blockMomLimit S K b)))
""",
)

CLAIMS: tuple[Claim, ...] = (AS_RATE_IDEALS, AS_COUPLING, NETSOR_GENERAL_MASTER_AS, NETSOR_MOMENT_MASTER_RATE,
                             NETSOR_MOMENT_MASTER_STABLE_AS, NETSOR_RANK_STABILITY_RATE, NETSOR_MLP_SGD_STEP_RATE,
                             NETSOR_MLP_T_STEPS_RATE, NETSOR_MLP_SGD_STEP_FREE_AS, NETSOR_MLP_T_STEPS_FREE_AS,
                             NETSOR_MLP_T_STEPS_EXECUTED_AS, NETSOR_MLP_T_STEPS_EXECUTED_FREE_AS,
                             NETSOR_MLP_TANH_LOGISTIC_AS, BLOCK_MASTER_RATE)

__all__ = claim_exports(globals())
