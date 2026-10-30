"""Program stability and the stable master theorem for test functions of degree p > 1.

Lean: statements generated into `formal/TensorEngine/Generated/StableDegree.lean`; proofs in
`formal/TensorEngine/Proofs/StableDegree.lean` (lemmas under `formal/TensorEngine/Proofs/StableDegree/`: `Defs`
(clip, empirical tail, `TailUI`, `ConvDeg`), `Clip`, `Transfer`, `Upgrade`, `Stable`). Formalization round 4.

Convention (`Limits.PseudoLipschitz f L p`): |f(u) - f(u')| <= L (1 + |u| + |u'|)^p |u - u'|, so a test function of
degree p grows like |u|^(p+1). Degree 1 already contains ms(h) = (1/n) sum_i h_i^2, inner products <x, y>_n, |u|^2,
and so the feature change ms(h_t - h_0): those were proved in round 3. Degree 2 starts at cubic growth and degree 3
contains the fourth moments (1/n) sum_i h_i^4 (kurtosis) and products of four G-vars.

These claims close the gap "degree p > 1 tests in the stable theorem". They show that the gap is exactly empirical
uniform integrability of the (p+1)-th powers of the executed rows: mean-square closeness of two programs controls no
higher moment of their difference, and the theorems below say what is needed instead. No rule computes from them and
they have no exponent reading.
"""
from __future__ import annotations

from .adam_limit import PIVOT
from .core import Claim, claim_exports

AREA = "StableDegree"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.Programs.Adam.Limit",
                                 "TensorEngine.Proofs.Programs.General.X.MlpTDefs",
                                 "TensorEngine.Proofs.StableDegree.Defs")
EXTRA_THEOREMS: tuple[str, ...] = ()

_DEFS = ("Notation. M square n x n matrices with iid N(0, 1) entries (`Programs.matsLaw`); a \"width-indexed array\" "
         "is a function of n and of the matrices to n rows of length k (rows G_i in R^k, sup norm |.|). "
         "\"In probability\" is stated with the (outer) measure of the bad set: P(bad) -> 0 as n -> infinity. "
         "`Programs.StableDeg.tailPow q R G` = (1/n) sum_i |G_i|^q 1{|G_i|^q > R}, the empirical tail of the q-th "
         "power of the row norm; `Programs.StableDeg.TailUI q G` (empirical uniform integrability of the q-th powers "
         "in probability): for every eta > 0 there is a level R with P(tailPow q R (G) >= eta) -> 0; "
         "`Programs.StableDeg.ConvDeg p G Z` (Z : R^j -> R^k the limit row map, xi ~ N(0, I_j)): for every f "
         "pseudo-Lipschitz of degree p (|f u - f u'| <= L (1 + |u| + |u'|)^p |u - u'|, growth |u|^(p+1)) and every "
         "eps > 0, P(|(1/n) sum_i f(G_i) - E f(Z(xi))| >= eps) -> 0. `Programs.StableDeg.WeakTailUI q G` (tightness of the "
         "tails, weaker than TailUI): for every eta > 0 and delta > 0 there is a level R with P(tailPow q R (G) >= eta) "
         "<= delta for all large n; a bounded 2q-th empirical moment in probability implies it. "
         "`Programs.StableDeg.clip R u` clips every coordinate of u to [-R, R].")

DEGREE_TRANSFER = Claim(
    name="degree_transfer",
    used_by=("transferring degree-p averages (growth |u|^(p+1), p >= 2: cubic and fourth-moment tests) between a "
             "program and a stable perturbation of it; `degree_upgrade` and the stable theorems of this area reduce "
             "to the same clipping estimate"),
    statement=(_DEFS + " (1) Two width-indexed arrays G, G' (K columns) whose columns are close in mean square in "
               "probability (P(ms(G_s - G'_s) >= eps) -> 0 for each column s, ms(V) = (1/n) sum_i V_i^2) and both "
               "with TailUI (p + 1), have the same degree-p averages up to o(1) in probability: for every f "
               "pseudo-Lipschitz of degree p, P(|(1/n) sum_i f(G'_i) - (1/n) sum_i f(G_i)| >= eps) -> 0. No other "
               "hypothesis (no program structure, no master theorem, no bound on the second moment beyond what "
               "TailUI (p + 1) gives; for p = 1 round 3's `program_stability` (2) needs only the first array's "
               "mean squared row norm to be bounded). Motivation (heuristic, not a Lean statement): mean-square closeness "
               "controls no higher moment of the difference; a single row of size n^(1/(p+1)) changes (1/n) sum |G_i|^(p+1) "
               "by Theta(1) and ms by n^(2/(p+1) - 1) -> 0 when p >= 2. That the uniform integrability hypothesis cannot "
               "be dropped from degree-p statements is the proved converse `degree_upgrade` (2). Proof: f = f o clip_R + (f - f o clip_R). "
               "(2) The clip is 1-Lipschitz in the sup norm. (3) For f pseudo-Lipschitz of degree p with constant "
               "L, R >= 1: |f(u) - f(clip_R u)| <= |L| 3^p |u|^(p+1) 1{|u| > R} (and 0 on |u| <= R), and f o clip_R is "
               "Lipschitz with constant |L| (1 + 2R)^p, so |avg f(G') - avg f(G)| <= |L| (1 + 2R)^p (1/n) sum_i "
               "|G_i - G'_i| + |L| 3^p (tail(G) + tail(G')) with tail = `tailPow (p+1) (R^(p+1))`, and "
               "((1/n) sum |G_i - G'_i|)^2 <= sum_s ms(G_s - G'_s) (Cauchy-Schwarz); choose R from TailUI, then the "
               "mean-square smallness."),
    terms=(),
    lean_identity="""
(∀ {M K : ℕ} (G G' : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin K → ℝ),
  (∀ s : Fin K, Programs.Stab.MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) → ∀ p : ℕ,
  Programs.StableDeg.TailUI (p + 1) G → Programs.StableDeg.TailUI (p + 1) G' →
  ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), Limits.PseudoLipschitz f L p → ∀ ε : ℝ, 0 < ε →
    Filter.Tendsto (fun n => Programs.matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n|}) Filter.atTop (nhds 0)) ∧
(∀ {K : ℕ} (R : ℝ) (u u' : Fin K → ℝ),
  ‖Programs.StableDeg.clip R u - Programs.StableDeg.clip R u'‖ ≤ ‖u - u'‖) ∧
(∀ {K : ℕ} (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p → ∀ R : ℝ, 1 ≤ R →
  ∀ u : Fin K → ℝ, |f u - f (Programs.StableDeg.clip R u)|
    ≤ if R < ‖u‖ then |L| * 3 ^ p * ‖u‖ ^ (p + 1) else 0)
""",
)

DEGREE_UPGRADE = Claim(
    name="degree_upgrade",
    used_by=("`stable_master_degree`, `mlp_t_steps_degree` and any other round-3 theorem whose conclusion is "
             "convergence of degree-1 averages (Adam, Muon, the SGD programs): the upgrade to degree p needs only "
             "TailUI of the executed rows"),
    statement=(_DEFS + " (1) Upgrade: for a width-indexed array G and a limit row map Z : R^j -> R^k with "
               "pseudo-Lipschitz coordinates (each Z(.)_c is pseudo-Lipschitz in xi, any degree), if `ConvDeg 1 G Z` "
               "(degree-1 averages converge, e.g. by any master theorem or round 3's stable theorem) and "
               "`TailUI (p + 1) G`, then `ConvDeg p G Z`. (2) Converse: if `ConvDeg p G Z` then `TailUI (p + 1) G`. So "
               "for such arrays degree-p convergence and empirical uniform integrability of the (p+1)-th powers of "
               "the rows are equivalent, given degree 1; in particular the uniform integrability hypothesis cannot be "
               "dropped from a degree-p statement. (3) Limit side: for such Z, |Z(xi)|^(q+1) is integrable under "
               "N(0, I_j) for every q (pseudo-Lipschitz coordinates have polynomial growth) and the Gaussian tail "
               "E |Z|^(q+1) 1{|Z| > R} -> 0 as R -> infinity (dominated convergence). (4) u -> |u|^(q+1) and u -> "
               "max(|u|^(q+1) - R^(q+1), 0) are pseudo-Lipschitz of degree q (constant q + 1). (6) The upgrade of (1) already "
               "holds under `WeakTailUI (p + 1) G`, and a bounded (2(p+1))-th empirical moment in probability, "
               "(1/n) sum_i |G_i|^(2(p+1)) (for every delta a bound B with P(moment > B) <= delta for large n), "
               "implies `WeakTailUI (p + 1) G` (Markov: the tail at level R is at most the moment divided by R), so "
               "degree 1 and a bounded 2(p+1)-th empirical moment give degree p. (5) Domination: if every row "
               "of an array A is bounded by C (1 + |row of H|) (C > 0, deterministically) and TailUI q H, then TailUI q A "
               "(tail of A at level R <= K tail of H at level R / K, K = (2C)^q, for R >= K). Proof of (1): f = f o "
               "clip_R + (f - f o clip_R); f o clip_R is Lipschitz, hence degree 1, and converges by hypothesis; "
               "the remainder is bounded by |L| 3^p |u|^(p+1) 1{|u| > R}: its empirical average by "
               "`tailPow (p+1) (R^(p+1))` (small in probability by TailUI at a level R beyond the TailUI level), "
               "its limit by the Gaussian tail (small for large R by (3)). (2): E max(|Z|^q - R^q, 0) -> 0 and the "
               "averages of the degree-p test max(|u|^q - R^q, 0) converge to it, and the tail beyond 2 R^q is at "
               "most twice that average."),
    terms=(),
    lean_identity="""
(∀ {M k j : ℕ} (G : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ),
  (∀ c, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun ξ => Z ξ c) L p) →
  Programs.StableDeg.ConvDeg 1 G Z → ∀ p : ℕ, Programs.StableDeg.TailUI (p + 1) G →
    Programs.StableDeg.ConvDeg p G Z) ∧
(∀ {M k j : ℕ} (G : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ),
  (∀ c, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun ξ => Z ξ c) L p) →
  ∀ p : ℕ, Programs.StableDeg.ConvDeg p G Z → Programs.StableDeg.TailUI (p + 1) G) ∧
(∀ {k j : ℕ} (Z : (Fin j → ℝ) → Fin k → ℝ),
  (∀ c, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun ξ => Z ξ c) L p) → ∀ q : ℕ,
  MeasureTheory.Integrable (fun ξ => ‖Z ξ‖ ^ (q + 1)) (Programs.stdPi j) ∧
  Filter.Tendsto (fun R : ℝ => ∫ ξ, (if R < ‖Z ξ‖ then ‖Z ξ‖ ^ (q + 1) else 0) ∂(Programs.stdPi j))
    Filter.atTop (nhds 0)) ∧
(∀ {k : ℕ} (q : ℕ) (R : ℝ),
  Limits.PseudoLipschitz (fun u : Fin k → ℝ => ‖u‖ ^ (q + 1)) (q + 1) q ∧
  Limits.PseudoLipschitz (fun u : Fin k → ℝ => max (‖u‖ ^ (q + 1) - R ^ (q + 1)) 0) (q + 1) q) ∧
(∀ {M k k' : ℕ} (q : ℕ) (A : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k' → ℝ) (C : ℝ), 0 < C →
  (∀ n Ws i, ‖A n Ws i‖ ≤ C * (1 + ‖H n Ws i‖)) → Programs.StableDeg.TailUI q H → Programs.StableDeg.TailUI q A) ∧
(∀ {M k j : ℕ} (G : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ) (Z : (Fin j → ℝ) → Fin k → ℝ),
  (∀ c, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (fun ξ => Z ξ c) L p) →
  Programs.StableDeg.ConvDeg 1 G Z → ∀ p : ℕ, Programs.StableDeg.WeakTailUI (p + 1) G →
    Programs.StableDeg.ConvDeg p G Z) ∧
(∀ {M k : ℕ} (q : ℕ) (G : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ),
  Programs.Stab.BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ (2 * q)) / n) → Programs.StableDeg.WeakTailUI q G)
""",
)

_STABLE = ("∀ (K : ℕ), "
           "(∀ k < K, Programs.GenX.MsStab (φ k) (fun c : Fin k => Programs.GenX.momStar mat tr σ φ ψ K c)) → "
           "(∀ b ≤ K, Programs.GenX.AvgStab (ψ b) (fun c : Fin b => Programs.GenX.momStar mat tr σ φ ψ K c))")

STABLE_MASTER_DEGREE = Claim(
    name="stable_master_degree",
    used_by=("the NETSOR⊤+ master theorem for test functions of degree p > 1 without rank stability: the products "
             "and powers of G-vars of growth |u|^(p+1) (fourth moments, cubic tests); `mlp_t_steps_degree`"),
    statement=(_DEFS + " Program and hypotheses of `netsor_moment_master_stable` (NETSOR⊤+ program with input maps "
               "φ_k and moment nonlinearities ψ_b: every φ_k (k < K) mean-square stable "
               "at the limit moments `momStar`; every ψ_b (b <= K) with stable averages; no rank or "
               "nondegeneracy hypothesis; Gaussian square n x n matrices; the executed program's G-vars "
               "`Programs.GenX.gvarsT`, the limit row map `Programs.GenX.zG` at the limit parameters). (1) For every "
               "p: ALL degree-p averages of the executed program's G-vars converge in probability to the limit "
               "row map's Gaussian expectation (`ConvDeg p`) IF AND ONLY IF the (p+1)-th powers of the executed "
               "rows are empirically uniformly integrable in probability (`TailUI (p+1)`). So `netsor_moment_master_stable` "
               "(degree 1: ms, inner products, |u|^2) extends to every degree exactly when this one property holds; "
               "it is NOT proved here for a program that is not rank stable (a hypothesis of (1); the "
               "empirical GS coefficients, which divide by possibly tiny pivots, give no bound on the "
               "q-th moments and mean-square closeness to the frozen program controls none), and it is checked "
               "numerically on the trained networks (tests/test_claims_stable_degree.py). Proof: round 3's "
               "`netsor_moment_master_stable` is the degree-1 case and the frozen program supplies the "
               "pseudo-Lipschitz limit row map; apply `degree_upgrade`. (2) If φ and ψ are jointly pseudo-Lipschitz "
               "and the program is rank stable (`Programs.GenX.RankStableG`), then TailUI (p+1) holds for every p. "
               "This is proved from the all-degree conclusion of `netsor_moment_master_theorem` for the program itself "
               "(its hypotheses are exactly these); it is NOT shown that MsStab / AvgStab hold for such a program, so (2) "
               "does not by itself put a rank-stable program under (1). (3) TailUI (p + 1) is automatic for p <= 1 under the "
               "hypotheses of (1) (round 3's degree 1 plus the converse of `degree_upgrade`), so the extra "
               "hypothesis only starts at p = 2 (cubic and higher tests). A sufficient condition checkable on the executed rows (`degree_upgrade` (6)): the "
               "2(p+1)-th empirical moment (1/n) sum_i |G_i|^(2(p+1)) of the executed G-vars is bounded in probability."),
    terms=(),
    lean_identity="""
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  """ + _STABLE + """ → ∀ p : ℕ,
    (Programs.StableDeg.ConvDeg p (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)
        (Programs.GenX.zG mat tr σ φ K (Programs.GenX.thetaStarG mat tr σ φ ψ K K))
      ↔ Programs.StableDeg.TailUI (p + 1)
        (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws))) ∧
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  Programs.GenX.JointPL φ → Programs.GenX.JointPL ψ → ∀ (K : ℕ), Programs.GenX.RankStableG mat tr σ φ ψ K →
  ∀ p : ℕ, Programs.StableDeg.TailUI (p + 1)
    (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws)) ∧
(∀ {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ),
  """ + _STABLE + """ → ∀ p : ℕ, p ≤ 1 → Programs.StableDeg.TailUI (p + 1)
    (fun n Ws => Programs.GenX.gvarsT mat tr (Programs.GenX.xM σ φ ψ) n K Ws))
""",
)

MLP_T_STEPS_DEGREE = Claim(
    name="mlp_t_steps_degree",
    used_by=("T muP SGD steps of the MLP of `netsor_mlp_t_steps_free` for test functions of degree p > 1 "
             "(fourth moments of the trained hidden pre-activations, cubic tests)"),
    statement=(_DEFS + " The program of `netsor_mlp_t_steps_free` (T muP SGD steps of x -> <v, act(W act(U x)/sqrt(n))>_n, "
               "U, W and v trained, `Programs.GenX.tPhi`, `tPsi`), under its hypotheses only: act, act' (`dact`) and "
               "ℓ' (`dl`) Lipschitz and act' bounded (round 3: no pivot hypothesis, e.g. tanh with the logistic loss). "
               "Then for every p, every degree-p average of the program's G-vars converges in probability to the "
               "limit row map's expectation if and only if the (p+1)-th powers of the executed program's rows are "
               "empirically uniformly integrable in probability. Instance of `stable_master_degree` (1) with "
               "`msStab_tPhi`, `avgStab_tPsi`; the uniform integrability is not proved for this program (see "
               "`stable_master_degree`), only checked numerically."),
    terms=(),
    lean_identity="""
∀ (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) (p : ℕ), Programs.GenX.Lip act → Programs.GenX.Lip dact →
  Programs.GenX.Lip dl → (∃ B, ∀ x, |dact x| ≤ B) →
  (Programs.StableDeg.ConvDeg p (fun n Ws => Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T)
      (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T))
      n (Programs.GenX.tK T) Ws)
    (Programs.GenX.zG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1) (Programs.GenX.tPhi act dact dl η T)
      (Programs.GenX.tK T) (Programs.GenX.thetaStarG (Programs.GenX.tMat T) (Programs.GenX.tTr T) (fun _ => 1)
        (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T) (Programs.GenX.tK T)
        (Programs.GenX.tK T)))
  ↔ Programs.StableDeg.TailUI (p + 1) (fun n Ws => Programs.GenX.gvarsT (Programs.GenX.tMat T) (Programs.GenX.tTr T)
      (Programs.GenX.xM (fun _ => 1) (Programs.GenX.tPhi act dact dl η T) (Programs.GenX.tPsi act dact dl η T))
      n (Programs.GenX.tK T) Ws))
""",
)

ADAM_NET_AVG_DEGREE = Claim(
    name="adam_net_avg_degree",
    used_by=("the executed Adam network (`adam_mlp_t_steps_limit`): degree p > 1 averages of its trained quantities "
             "(fourth moments of the hidden pre-activation h2_t, cubic tests), and what they need beyond round 3's "
             "feature-change result ms(h1_t - h1_0), which is already a degree-1 average"),
    statement=(_DEFS + " The network, trained quantities and hypotheses of `adam_mlp_t_steps_limit` (μP Adam, T steps "
               "of the shipped update; Reg c: act, act', ℓ' Lipschitz, act and act' bounded, 0 < β₂ < 1, ε > 0; no pivot "
               "condition). Let sel "
               "select D of the trained quantities q in {h1_t, act(h1_t), h2_t, v_t, δh2_t : t ≤ T} (`netQ` of the "
               "executed network after t steps; `trainQ` at the limit rows (`uStar`, `zStar`)). (1) For every p, ALL "
               "degree-p averages (1/n) sum_i f(q_sel(i)) of the executed network converge in probability to E f(q_sel "
               "at the limit row) IF AND ONLY IF the (p+1)-th powers of the selected quantities' row norms are "
               "empirically uniformly integrable in probability. Degree 1 (ms of any of them, ms(h2_t - h2_0), inner "
               "products) needs no such hypothesis (`adam_mlp_t_steps_limit`); degree p >= 2 (|h2|^4, cubic tests) "
               "needs it. It is proved for h1_t, act(h1_t), v_t and δh2_t, which are dominated by a loss scalar times the "
               "Gaussian first two G-vars (`adam_net_avg_degree_free`), and for h2_t under a pivot hypothesis "
               "(`adam_net_avg_all_degrees`); h2_t without it is open: the executed network is only close to the frozen "
               "ideal program (moment-free, hence rank stable, `stable_master_degree` (2)) in mean square, which controls no "
               "higher moment, and h2_t involves W_0 applied to vectors that depend on W_0. "
               "The hypothesis is checked numerically (tests/test_claims_stable_degree.py). tanh with the logistic loss satisfies Reg c "
               "(`adam_mlp_tanh_logistic`), so (1) holds for it. Proof: `degree_upgrade` with `adam_net_avg_limit` (degree 1) and "
               "pseudo-Lipschitz limit coordinates (the limit rows are pseudo-Lipschitz in the Gaussian row, "
               "`AdamMlp.plx_uStar`, `AdamMlp.plx_zStar`)."),
    terms=(),
    lean_identity="""
(∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c →
  ∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ p : ℕ,
    (Programs.StableDeg.ConvDeg p (fun n Ws i d => Programs.AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
        (fun ξ d => Programs.AdamMlp.trainQ c (sel d).1 (sel d).2
          (Programs.AdamMlp.uStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ)
          (Programs.AdamMlp.zStar c T (Programs.AdamMlp.Fstar c T) (Programs.AdamMlp.Gstar c T) ξ))
      ↔ Programs.StableDeg.TailUI (p + 1)
        (fun n Ws i d => Programs.AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)))
""",
)

_TANH_CFG = "(Programs.AdamMlp.Cfg.mk Real.tanh (fun y => 1 - Real.tanh y ^ 2) Programs.GenX.dlogistic η β₁ β₂ e0)"

_ADAM_SEL = """(fun n Ws i d => Programs.AdamMlp.netQ {c} T Ws (sel d).1 (sel d).2 i)
        (fun ξ d => Programs.AdamMlp.trainQ {c} (sel d).1 (sel d).2
          (Programs.AdamMlp.uStar {c} T (Programs.AdamMlp.Fstar {c} T) (Programs.AdamMlp.Gstar {c} T) ξ)
          (Programs.AdamMlp.zStar {c} T (Programs.AdamMlp.Fstar {c} T) (Programs.AdamMlp.Gstar {c} T) ξ))"""

ADAM_NET_AVG_DEGREE_FREE = Claim(
    name="adam_net_avg_degree_free",
    used_by=("the executed Adam network (`adam_mlp_t_steps_limit`): every-degree averages of the first-layer "
             "pre-activation h1_t, act(h1_t), the readout weights v_t and the backprop signal δh2_t, e.g. the first-layer "
             "feature change (1/n) sum_i (h1_t - h1_0)_i^4, with no uniform integrability hypothesis (the Reg c hypothesis of `adam_mlp_t_steps_limit` remains)"),
    statement=(_DEFS + " The network and notation of `adam_net_avg_degree`. (1) UNCONDITIONAL (no hypothesis on the "
               "configuration c or on T; the only part of this claim with no hypothesis): the first two executed G-vars, "
               "h1_0 = g^0 and v_0 = g^1 (`Programs.AdamMlp.aA` at 0, 1), are empirically uniformly integrable at every order: they are the G-vars of a two-instruction program with constant inputs "
               "(two independent matrices applied to the vector 1, exact N(0, 1) row sums), which is rank "
               "stable, so `netsor_moment_master_theorem` (every degree) and `degree_upgrade` give it. (2) UNDER the "
               "hypothesis of `adam_mlp_t_steps_limit` (Reg c; it is used for the degree-1 convergence, only the "
               "integrability hypothesis is removed; no pivot condition), and any "
               "selection sel of quantities among h1_t, act(h1_t), v_t, δh2_t (quantity indices 0, 1, 3, 4) and h2_0 "
               "(index 2 at t = 0), i.e. NO h2_t with t >= 1, "
               "every degree-p average of the executed network converges in probability to its expectation under the "
               "limit rows, for every p. Proof: Adam's update is bounded by one constant B (`adam_map_bounded_lipschitz`), "
               "so |h1_t - h1_0| <= t η B and |v_t - v_0| <= t η B, and |act| <= B_act, |act'| <= B_act'; hence h1_t, "
               "act(h1_t), v_t are dominated, |row_i| <= C (1 + |(h1_0, v_0)_i|), and δh2_t = ℓ'(f_t) v_t act'(h2_t) by "
               "|ℓ'(f_t)| C (1 + |(h1_0, v_0)_i|), where ℓ'(f_t) exceeds one fixed threshold only with vanishing probability "
               "(`adam_loss_scalar_bound`: the executed output converges and ℓ' is Lipschitz); so the (p+1)-th powers are uniformly "
               "integrable (domination: tail of the dominated array <= K times tail of the dominating one, "
               "`tailui_algebra`) and `adam_net_avg_degree` applies. h2_0 = W_0 act(h1_0)/√n is the first use of W: "
               "`adam_net_avg_all_degrees`, whose pivot hypothesis only concerns h2_t with t >= 1. "
               "tanh with the logistic loss satisfies Reg c (`adam_mlp_tanh_logistic`). Not covered here: h2_t with t >= 1 "
               "(`adam_net_avg_all_degrees`)."),
    terms=(),
    lean_identity="""
(∀ (c : Programs.AdamMlp.Cfg) (T p : ℕ), Programs.StableDeg.TailUI (p + 1)
    (fun n Ws i (j : Fin 2) => Programs.AdamMlp.aA c T Ws i (j : ℕ))) ∧
(∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c →
  ∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → (∀ d, (sel d).1 = 2 → (sel d).2 = 0) → ∀ p : ℕ,
    Programs.StableDeg.ConvDeg p """ + _ADAM_SEL.format(c="c") + """)
""",
)

ADAM_NET_AVG_ALL_DEGREES = Claim(
    name="adam_net_avg_all_degrees",
    used_by=("the polynomial-moment form of \"activations Θ(1)\" (recipe step 2) after T μP Adam steps of the executed "
             "network (`adam_mlp_t_steps_limit`): fourth moments and cubic tests of h2_t, δh2_t, h1_t, v_t are "
             "width-independent and equal their limit-row expectations, so the engine's Θ(1) exponents hold for "
             "polynomial statistics, not only for mean squares"),
    statement=(_DEFS + " The network and notation of `adam_net_avg_degree`. (1) Under `Reg c`, for every selection sel "
               "of D trained quantities (h1_t, act(h1_t), h2_t, v_t, δh2_t, t <= T) such that, for every selected h2_t, "
               "the limit pivots of the transposed uses bI s of W (s < t) are nonzero (the hypothesis `hpiv`, the "
               "predicate of `adam_transposed_pivots`; no hypothesis for the other quantities, nor for h2_0), and for "
               "every p, ALL degree-p averages (1/n) sum_i f(q_sel(i)) of the executed network converge in probability to "
               "E f(q_sel at the limit row). (2) Non-vacuity: tanh with the logistic loss (η ≠ 0, 0 ≤ β₁ < 1, 0 < β₂ < 1, "
               "ε > 0) satisfies `Reg c` and every `hpiv` (`adam_mlp_tanh_logistic`), so (1) holds for every selection and "
               "every p. `hpiv` is a PROOF DEVICE and is not known to be necessary; its only discharge here is an injective act "
               "with act' ≠ 0 (`adam_transposed_pivots`), so relu, SiLU and GELU are not covered. The statement without "
               "`hpiv` is OPEN: its missing lemma is `adam_fwd_gvar_mom`, the boundedness in probability of the "
               "empirical 2r-th moment (1/n) sum_i |g^(fI t)_i|^(2r) of the forward G-var g^(fI t) = W_0 x1_t/√n with no "
               "bound on the inverse empirical pivots of the transposed uses (when a limit pivot vanishes the "
               "executed Gram-Schmidt direction is a normalised o(1) residual of unknown shape, and a spiky direction "
               "breaks the moment bound). Proof: `degree_upgrade` (6) reduces degree p to a bounded "
               "2(p+1)-th empirical moment of the selected rows, with degree 1 from `adam_mlp_t_steps_limit`. In every "
               "quantity except h2_t the moment is bounded by domination (`adam_net_avg_degree_free`: Adam's update, act and "
               "act' bounded, the loss scalar bounded with probability → 1, and the Gaussian first two G-vars). h2_t = "
               "g^(fI t) - η yF_t with |yF_t| <= t B ‖act‖. In the exact resampling law of the executed program "
               "(`netsor_general_resample_law`, valid for the executed Adam program since its input map is measurable), the "
               "G-var g^(fI t) is a combination, with coefficients of order 1 (Cholesky coefficients of the empirical Gram "
               "matrix, at most the row norm of the input), of iid N(0, 1) columns projected off earlier directions and of "
               "the unit Gram-Schmidt directions of the earlier transposed uses; the directions of the forward class do "
               "not enter, so the moment bound needs only the moments of the transposed directions. These are bounded "
               "because their inputs δh2_s have bounded moments (domination) and the inverse empirical pivots are "
               "bounded: the empirical Gram matrix of the executed inputs converges to the limit Gram matrix (the "
               "closeness of the executed and the ideal program, `adam_mlp_t_steps_limit`) and a nonzero limit pivot "
               "gives a bounded inverse (continuity of the Cholesky recursion in probability)."),
    terms=(),
    lean_identity="""
(∀ (c : Programs.AdamMlp.Cfg) (T : ℕ), Programs.AdamMlp.Reg c →
  ∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) →
    (∀ d, (sel d).1 = 2 → ∀ t < (sel d).2, """ + PIVOT + """) → ∀ p : ℕ,
    Programs.StableDeg.ConvDeg p """ + _ADAM_SEL.format(c="c") + """) ∧
(∀ (η β₁ β₂ e0 : ℝ) (T : ℕ), 0 < β₂ → β₂ < 1 → 0 < e0 → η ≠ 0 → 0 ≤ β₁ → β₁ < 1 →
  ∀ {D : ℕ} (sel : Fin D → Fin 5 × ℕ), (∀ d, (sel d).2 ≤ T) → ∀ p : ℕ,
    Programs.StableDeg.ConvDeg p """ + _ADAM_SEL.format(c=_TANH_CFG) + """)
""",
)


ADAM_LOSS_SCALAR_BOUND = Claim(
    name="adam_loss_scalar_bound",
    used_by=("TailUI products containing the executed Adam loss derivative"),
    statement=("Under `Reg c` and `t ≤ T`, the executed loss derivative exceeds some fixed threshold with "
               "probability tending to zero (the executed output converges, `adam_mlp_t_steps_limit`)."),
    terms=(),
    lean_identity="""
∀ (c : Programs.AdamMlp.Cfg) (T t : ℕ), Programs.AdamMlp.Reg c → t ≤ T →
  ∃ C : ℝ, 0 < C ∧ Filter.Tendsto
    (fun n => Programs.matsLaw (Programs.AdamMlp.K T + 1) n
      {Ws | C < |c.dl (Programs.GenX.netOut c.act (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).W
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).U
        (Programs.AdamMlp.run c (Programs.AdamMlp.init c T Ws) t).v Programs.AdamMlp.x0)|})
    Filter.atTop (nhds 0)
""",
)

TAILUI_ALGEBRA = Claim(
    name="tailui_algebra",
    used_by=("finite executed-row expansions whose random scalar coefficients have a deterministic uniform bound or "
             "exceed one fixed threshold only with vanishing probability"),
    statement=("TailUI is preserved by uniformly bounded scalar multiplication, scalar multiplication "
               "outside a fixed-threshold event of vanishing probability, and addition of arrays dominated by one "
               "TailUI array."),
    terms=(),
    lean_identity="""
(∀ {M k q : ℕ} (H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (a : (n : ℕ) → (Programs.Idx M n → ℝ) → ℝ) (C : ℝ), 0 < C →
    (∀ n Ws, |a n Ws| ≤ C) → Programs.StableDeg.TailUI q H →
      Programs.StableDeg.TailUI q (fun n Ws i s => a n Ws * H n Ws i s)) ∧
(∀ {M k k' q : ℕ}
    (A B : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k' → ℝ) (CA CB : ℝ),
    0 ≤ CA → 0 ≤ CB →
    (∀ n Ws i, ‖A n Ws i‖ ≤ CA * (1 + ‖H n Ws i‖)) →
    (∀ n Ws i, ‖B n Ws i‖ ≤ CB * (1 + ‖H n Ws i‖)) → Programs.StableDeg.TailUI q H →
      Programs.StableDeg.TailUI q (fun n Ws i s => A n Ws i s + B n Ws i s)) ∧
(∀ {M k q : ℕ} (H : (n : ℕ) → (Programs.Idx M n → ℝ) → Fin n → Fin k → ℝ)
    (a : (n : ℕ) → (Programs.Idx M n → ℝ) → ℝ) (C : ℝ), 0 < C →
    Filter.Tendsto (fun n => Programs.matsLaw M n {Ws | C < |a n Ws|}) Filter.atTop (nhds 0) →
    Programs.StableDeg.TailUI q H →
      Programs.StableDeg.TailUI q (fun n Ws i s => a n Ws * H n Ws i s))
""",
)

CLAIMS: tuple[Claim, ...] = (DEGREE_TRANSFER, DEGREE_UPGRADE, STABLE_MASTER_DEGREE, MLP_T_STEPS_DEGREE,
                             ADAM_NET_AVG_DEGREE, ADAM_NET_AVG_DEGREE_FREE, ADAM_NET_AVG_ALL_DEGREES, ADAM_LOSS_SCALAR_BOUND,
                             TAILUI_ALGEBRA)

__all__ = claim_exports(globals())
