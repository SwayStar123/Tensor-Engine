"""Tensor Programs master theorem with almost-sure convergence (Yang's mode), via complete convergence.

Lean: statements generated into `formal/TensorEngine/Generated/ProgramsAS.lean`; proofs in
`formal/TensorEngine/Proofs/ProgramsAS.lean` (lemmas under `formal/TensorEngine/Proofs/ProgramsAS/`; definitions:
`ProgramsAS/Defs.lean`: `RateIdeal`, `ProbRate`, `SummableRate`, `InvSqRate`, `RankStableI`).

Every limit of area Programs is in probability. TP II §2.15 states the master theorem almost surely over the product of
the per-width probability spaces. These claims strengthen the in-probability theorems (the bridge to the engine:
`netsor_general_master_theorem`, `netsor_moment_master_theorem`, `netsor_rank_stability`, the training corollaries
of area Programs and `block_master_theorem`) to bad-event probabilities in a rate ideal: O(n⁻²), hence summable, hence
a.s. under EVERY coupling of the widths and, under the product coupling, equivalent to a.s. No rule computes from them
and they have no exponent reading.
"""
from __future__ import annotations

from .core import Claim, claim_exports

AREA = "ProgramsAS"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.ProductMeasure", "TensorEngine.Proofs.Blocks.Block",
                                 "TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.ProgramsAS.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = ()

_IDEAL = ("A rate ideal (`ProgramsAS.RateIdeal`) is a class of null sequences of bad-event probabilities closed under "
          "eventual domination of a sequence bounded by 1 and under sums, containing C/(n+1)² for every finite C; "
          "instances `ProbRate` (→ 0), `SummableRate` (∑ < ∞) and `InvSqRate` (∃ C < ∞, ∀ n >= 1, a_n <= C/n²) "
          "(`as_rate_ideals`). ")
_COUPLING_NOTE = ("A.s. is over ANY coupling of the widths (any probability space with measurable maps W_n of law "
                  "`matsLaw M n`; no independence across n), including Yang's product coupling (`as_coupling`). ")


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


def _rate_concl(p: dict, M: str, K: str) -> str:
    """Test averages and moments with bad events in the rate ideal I."""
    return f"""(∀ (f : (Fin {K} → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ (ε : ℝ), 0 < ε →
    I (fun n => Programs.matsLaw {M} n {{Ws | ε ≤ |{p["avg"]("Ws")}
      - {p["lim"]}|}})) ∧
  (∀ b ≤ {K}, ∀ (ε : ℝ), 0 < ε →
    I (fun n => Programs.matsLaw {M} n {{Ws | ε ≤ |{p["mom"]("Ws")}
      - {p["mlim"]("b")}|}}))"""


def _coupling(M: str) -> str:
    return (f"∀ {{Ω : Type*}} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx {M} n → ℝ),\n"
            f"    (∀ n, Measurable (W n)) → (∀ n, P.map (W n) = Programs.matsLaw {M} n) →")


_GEN = _prog("mat", "tr", "σ", "φ", "ψ", "K")
_MLP = _prog("Programs.GenX.mlpMat", "Programs.GenX.mlpTr", "(fun _ => 1)", "(Programs.GenX.mlpPhi act dact dl ρ s η)",
             "(Programs.GenX.mlpPsi act dact dl ρ s η)", "7")
_TS = _prog("(Programs.GenX.tMat T)", "(Programs.GenX.tTr T)", "(fun _ => 1)", "(Programs.GenX.tPhi act dact dl η T)",
            "(Programs.GenX.tPsi act dact dl η T)", "(Programs.GenX.tK T)")
_HEAD = ("∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) "
         "(φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),\n"
         "  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ),")


def _t_out(ws: str) -> str:
    st = f"(Programs.GenX.tState act dact dl η T {ws} t)"
    return f"Programs.GenX.netOut act {st}.2.1 {st}.1\n        {st}.2.2 ![1, 0]"


def _tanh_out(ws: str) -> str:
    a = "Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic"
    g = f"Programs.GenX.mlpG {a} ρ s η {ws}"
    args = f"(Programs.blk {ws} 3) (Programs.GenX.mlpNetU ({g}))\n          (Programs.GenX.mlpNetV ({g})) ![1, 0]"
    return (f"Programs.GenX.netOut Real.tanh\n        (Programs.GenX.netStepW {a} η {args})"
            f"\n        (Programs.GenX.netStepU {a} η {args})"
            f"\n        (Programs.GenX.netStepV Real.tanh Programs.GenX.dlogistic η {args}) ![ρ, s]")


_TANH_LIM = _prog("Programs.GenX.mlpMat", "Programs.GenX.mlpTr", "(fun _ => 1)",
                  "(Programs.GenX.mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η)",
                  "(Programs.GenX.mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic ρ s η)",
                  "7")["mlim"]("7")
_T_LIM = _TS["mlim"]("(Programs.GenX.outIdx T t)")
_T_HYPS = ("Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl → η ≠ 0 → "
           "Function.Injective act →\n  (∀ x, dact x ≠ 0) → (∃ y1 y2, dact y1 ≠ dact y2) → (∀ f, dl f ≠ 0) → "
           "(∃ B, ∀ x, |act x| ≤ B) →")

AS_RATE_IDEALS = Claim(
    name="as_rate_ideals",
    used_by=("the rate ideals every other claim of the area is stated in (non-vacuity of `ProgramsAS.RateIdeal`); "
             "`ProbRate` recovers the in-probability theorems of area Programs"),
    statement=(_IDEAL + "Each of the three instances is a rate ideal, and an O(n⁻²) sequence of probabilities is "
               "summable."),
    terms=(),
    lean_identity="""
ProgramsAS.RateIdeal ProgramsAS.ProbRate ∧ ProgramsAS.RateIdeal ProgramsAS.SummableRate ∧
  ProgramsAS.RateIdeal ProgramsAS.InvSqRate ∧
  ∀ a : ℕ → ENNReal, (∀ n, a n ≤ 1) → ProgramsAS.InvSqRate a → ProgramsAS.SummableRate a
""",
)

AS_COUPLING = Claim(
    name="as_coupling",
    used_by=("turns the summable bad-event bounds of this area into a.s. convergence (part 1), and shows that this "
             "is exactly Yang's a.s. statement over the product of the per-width spaces (TP II §2.15) (part 2)"),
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
    used_by=("strengthens `netsor_general_master_theorem` (same program, hypotheses and limit) from in probability "
             "to O(n⁻²) bad events and a.s. convergence: init-time forward and backward passes, batches, weight "
             "tying with transposes"),
    statement=("General NETSOR⊤ (the program, hypotheses and limit Z of `netsor_general_master_theorem`: φ_k "
               "pseudo-Lipschitz, no nondegeneracy, degenerate programs included). For every pseudo-Lipschitz test "
               "function ψ and ε > 0 there is C < ∞ (depending on the program, ψ and ε) with "
               "P(|(1/n) Σ_i ψ(g^0_i, ..., g^(K-1)_i) − E ψ(Z)| >= ε) <= C/n² for every n >= 1; hence the average "
               "converges to E ψ(Z) a.s. " + _COUPLING_NOTE + "Proof: the moment-free case of "
               "`netsor_moment_master_rate` with I = `InvSqRate` (rank stability in every rate ideal: the zero-pivot "
               "uses are exact at every width, `netsor_rank_stability_rate`), then `as_rate_ideals` and "
               "`as_coupling`. C is not explicit and may be large; Gaussian weights, square n x n matrices."),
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
    used_by=("strengthens `netsor_moment_master_theorem` (NETSOR⊤+: SGD training steps at finite width): with "
             "I = `ProbRate` part (1) is that theorem, I = `InvSqRate` gives O(n⁻²) and I = `SummableRate` a.s. "
             "convergence"),
    statement=("NETSOR⊤+ (the program, test functions and limits of `netsor_moment_master_theorem`; φ, ψ jointly "
               "pseudo-Lipschitz). (1) For every rate ideal I (`as_rate_ideals`): if the zero-limit-pivot events lie in I "
               "(`ProgramsAS.RankStableI I`: every use of a matrix used again before K whose limit pivot is 0 has a "
               "nonzero empirical pivot only with probabilities in I) then for every pseudo-Lipschitz f and ε > 0 "
               "the bad-event probabilities P(|(1/n) Σ_i f(g_i) − E f(Z)| >= ε) and, for every b <= K, "
               "P(|m_b − m*_b| >= ε) lie in I. (2) With I = `SummableRate` the averages and all moments converge "
               "a.s. " + _COUPLING_NOTE + "The rank hypothesis holds in every I under `NonDegenerateG` or "
               "`DegMomentFree` (`netsor_rank_stability_rate`). Not covered: programs that are rank stable only in "
               "probability (`RankStableG` without a rate); whether a.s. holds there is open (pivot events that "
               "are not summable happen infinitely often a.s. under the product coupling, and on them the empirical "
               "Cholesky quotients are not controlled). Proof: the in-probability proof (`thetaHatGM_cvp_deg`, "
               "`netsorGenM_master_deg`, `netsorGenM_moments_deg`) mirrored for convergence with bad events in I: "
               "it only uses exact law identities (every n), unions of finitely many bad events and the LLN for "
               "pseudo-Lipschitz functions of iid Gaussian rows, which has rate O(n⁻²) by the fourth-moment "
               "Markov bound."),
    terms=(),
    lean_identity=f"""
{_HEAD}
  (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I → ProgramsAS.RankStableI I mat tr σ φ ψ K →
    {_rate_concl(_GEN, "M", "K")}) ∧
  (ProgramsAS.RankStableI ProgramsAS.SummableRate mat tr σ φ ψ K →
    {_coupling("M")}
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_GEN["avg"]("(W n ω)")}) Filter.atTop
        (nhds ({_GEN["lim"]}))) ∧
    ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto (fun n => {_GEN["mom"]("(W n ω)")}) Filter.atTop
      (nhds ({_GEN["mlim"]("b")})))
""",
)

NETSOR_RANK_STABILITY_RATE = Claim(
    name="netsor_rank_stability_rate",
    used_by=("the rank hypothesis `RankStableI` of `netsor_moment_master_rate`, discharged as "
             "`netsor_rank_stability` discharges `RankStableG`"),
    statement=("NETSOR⊤+ with φ, ψ jointly pseudo-Lipschitz, horizon K. `RankStableI ProbRate` is `RankStableG`, "
               "and for every rate ideal I: (1) `NonDegenerateG` implies `RankStableI I` (no zero limit pivot to "
               "constrain); (2) `DegMomentFree` implies it: each zero-limit-pivot use is an exact fixed linear "
               "combination of the earlier inputs of its class at every width (`netsor_rank_stability` (2)), so its "
               "empirical pivot is 0 surely and the pivot events have probability 0; (3) `MomentFree φ` (general "
               "NETSOR⊤) implies it; (4) `RankStableI I` implies `RankStableG` (rate ideals are null). So NETSOR⊤ "
               "and NETSOR⊤+ programs whose degenerate uses do not read the moments get O(n⁻²) and a.s. with no "
               "rank hypothesis."),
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
    used_by=("strengthens `netsor_mlp_sgd_step_limit` (one μP SGD step of an MLP; its program is the executed step, "
             "`netsor_mlp_sgd_step_executed`) to bad events in every rate ideal: O(n⁻²) and a.s."),
    statement=("The program and hypotheses of `netsor_mlp_sgd_step_limit` (act, act', ℓ' Lipschitz, act ≢ 0, "
               "act' ≢ 0, ℓ'(0) ≠ 0). For every rate ideal I, every pseudo-Lipschitz average of the seven G-vars "
               "and every moment (b <= 7; the output after the step is m_7) has bad events in I, so (`InvSqRate`) "
               "O(n⁻²) and (`SummableRate`, `as_coupling`) a.s. under any coupling. The rank hypothesis is "
               "discharged exactly: `NonDegenerateG` holds (`netsor_mlp_sgd_step_limit`), so `RankStableI I` holds "
               "for every I. Not covered: the degenerate case of `netsor_mlp_sgd_step_limit_free` (e.g. ℓ'(0) = 0, "
               "the squared loss with target 0), which rests on the in-probability stability route."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (ρ s η : ℝ), Programs.GenX.Lip act → Programs.GenX.Lip dact → Programs.GenX.Lip dl →
  (∃ x, act x ≠ 0) → (∃ y, dact y ≠ 0) → dl 0 ≠ 0 →
  ∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
  {_rate_concl(_MLP, "5", "7")}
""",
)

NETSOR_MLP_T_STEPS_RATE = Claim(
    name="netsor_mlp_t_steps_rate",
    used_by=("strengthens `netsor_mlp_t_steps` (T μP SGD steps of an MLP, the outputs f_0, ..., f_T along "
             "training) to bad events in every rate ideal: O(n⁻²) and a.s."),
    statement=("The T-step program and hypotheses of `netsor_mlp_t_steps` (act, act', ℓ' Lipschitz; act injective "
               "and bounded; act' never 0 and not constant; ℓ' never 0; η ≠ 0; tanh with the logistic loss "
               "qualifies). For every rate ideal I, every pseudo-Lipschitz average of the G-vars and every moment "
               "(the outputs f_t, the update inner products) has bad events in I. The rank hypothesis is discharged "
               "exactly (`NonDegenerateG`, `netsor_mlp_t_steps`). Not covered: the hypotheses of "
               "`netsor_mlp_t_steps_free` (that route is in probability only)."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  {_T_HYPS}
  ∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
  {_rate_concl(_TS, "(Programs.GenX.tK T + 1)", "(Programs.GenX.tK T)")}
""",
)

NETSOR_MLP_T_STEPS_EXECUTED_AS = Claim(
    name="netsor_mlp_t_steps_executed_as",
    used_by=("strengthens `netsor_mlp_t_steps_executed` (2): the EXECUTED network's outputs along T μP SGD steps "
             "converge a.s. and with O(n⁻²) bad events"),
    statement=("The executed network of `netsor_mlp_t_steps_executed` (x ↦ ⟨v, act(W act(U x)/√n)⟩_n trained for T "
               "μP SGD steps on x0 = (1, 0) from the program's arrays, `Programs.GenX.tState`), hypotheses of "
               "`netsor_mlp_t_steps`. (1) For every rate ideal I and t <= T the bad events of the output after t "
               "steps (distance >= ε from the limit moment f*_t) lie in I. (2) A.s. under any coupling, the outputs "
               "after every t <= T steps converge to f*_t simultaneously. Proof: the output is the program moment "
               "f_t at every width (`netsor_mlp_t_steps_executed` (1)) and `netsor_mlp_t_steps_rate`. Not covered: "
               "the hypotheses of `netsor_mlp_t_steps_executed_free`."),
    terms=(),
    lean_identity=f"""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ),
  {_T_HYPS}
  (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I → ∀ t ≤ T, ∀ (ε : ℝ), 0 < ε →
    I (fun n => Programs.matsLaw (Programs.GenX.tK T + 1) n {{Ws | ε ≤ |{_t_out("Ws")}
      - {_T_LIM}|}})) ∧
  ({_coupling("(Programs.GenX.tK T + 1)")}
    ∀ᵐ ω ∂P, ∀ t ≤ T, Filter.Tendsto (fun n => {_t_out("(W n ω)")}) Filter.atTop
      (nhds ({_T_LIM})))
""",
)

NETSOR_MLP_TANH_LOGISTIC_AS = Claim(
    name="netsor_mlp_tanh_logistic_as",
    used_by=("strengthens the limit part of `netsor_mlp_tanh_logistic`: a concrete executed network whose output "
             "after one μP SGD step converges a.s. and with O(n⁻²) bad events"),
    statement=("act = tanh, the logistic loss; the executed output after one μP SGD step on x̄ = (ρ, s) (weights "
               "from the iid N(0, 1) matrices as in `netsor_mlp_sgd_step_executed`). (1) For every rate ideal I and "
               "ε > 0 its bad events (distance >= ε from the limit m*_7) lie in I. (2) It converges to m*_7 a.s. "
               "under any coupling. No hypothesis is left: tanh and the logistic loss satisfy those of "
               "`netsor_mlp_sgd_step_rate` (`netsor_mlp_tanh_logistic`), and the output is the moment m_7 at every "
               "width (`netsor_mlp_sgd_step_executed`)."),
    terms=(),
    lean_identity=f"""
∀ (ρ s η : ℝ),
  (∀ (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I → ∀ (ε : ℝ), 0 < ε →
    I (fun n => Programs.matsLaw 5 n {{Ws | ε ≤ |{_tanh_out("Ws")}
      - {_TANH_LIM}|}})) ∧
  ({_coupling("5")}
    ∀ᵐ ω ∂P, Filter.Tendsto (fun n => {_tanh_out("(W n ω)")}) Filter.atTop
      (nhds ({_TANH_LIM})))
""",
)

BLOCK_MASTER_RATE = Claim(
    name="block_master_rate",
    used_by=("strengthens `block_master_theorem`, `block_moments` and `block_master_free` (rectangular weights, "
             "per-head nonlinearities, block size fixed, number of blocks m growing) to bad events in every rate "
             "ideal: O(m⁻²) and a.s."),
    statement=("Block programs (the setting, test functions and limits of `block_master_theorem` and "
               "`block_moments`; `Blocks.BlockPL`). For every rate ideal I: if the block nonlinearities do not read "
               "the moments (`Blocks.BlockMomentFree`), or the embedded program is rank stable at K D² with rate I "
               "(`ProgramsAS.RankStableI I`), then every block test average and every block moment b <= K has bad "
               "events in I. Proof: each block event has, at every width, the probability of an event of the "
               "embedded square program (`Blocks.dense_event`), so `netsor_moment_master_rate` and "
               "`netsor_rank_stability_rate` transfer."),
    terms=(),
    lean_identity="""
∀ {D : ℕ} (S : Blocks.Spec D), Blocks.BlockPL S → ∀ (K : ℕ) (I : (ℕ → ENNReal) → Prop), ProgramsAS.RateIdeal I →
  (Blocks.BlockMomentFree S ∨ ProgramsAS.RankStableI I (Blocks.eMat S) (Blocks.eTr S) (Blocks.eσ S) (Blocks.eφ S)
      (Blocks.eψ S) (K * (D * D))) →
  (∀ (f : (Fin K → Fin D → ℝ) → ℝ), (∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (Blocks.blockFlat f) L p) →
    ∀ (ε : ℝ), 0 < ε →
      I (fun m => Blocks.denseLaw S m {Wd | ε ≤ |(∑ j, f (Blocks.bvars S m Wd K j)) / m - Blocks.blockLimit S K f|})) ∧
  (∀ b ≤ K, ∀ (ε : ℝ), 0 < ε →
    I (fun m => Blocks.denseLaw S m
      {Wd | ε ≤ |Blocks.bmom S m (Blocks.bvars S m Wd K) b - Blocks.blockMomLimit S K b|}))
""",
)

CLAIMS: tuple[Claim, ...] = (AS_RATE_IDEALS, AS_COUPLING, NETSOR_GENERAL_MASTER_AS, NETSOR_MOMENT_MASTER_RATE,
                             NETSOR_RANK_STABILITY_RATE, NETSOR_MLP_SGD_STEP_RATE, NETSOR_MLP_T_STEPS_RATE,
                             NETSOR_MLP_T_STEPS_EXECUTED_AS, NETSOR_MLP_TANH_LOGISTIC_AS, BLOCK_MASTER_RATE)

__all__ = claim_exports(globals())
