I need the width limit of trained top-k routing when the router's initial scores vanish with width, so that the leading-order limit ties and the selection is decided one scale down. A scaling engine's default router parametrisation (row 2 below) has this property; we found that training does not break the tie, so the boundary-avoidance theorem that certifies the other rows fails for it. The result decides whether the engine may certify row 2 after training (through a two-scale limit), must state it as an assumption, or must refuse it. It will be formalised in Lean 4 + Mathlib.

Give the complete end-goal result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, and use named lemmas with explicit hypotheses. If the target is false, give the counterexample and the strongest true replacement. Then go further: generalise, harden, or state the most valuable next result.

## Setting
Width d → ∞; E experts, top-k, 1 ≤ k ≤ E − 2, T tokens and N training steps fixed. Scores s_t = d^{−1}W h_t (W ∈ ℝ^{E×d} entries N(0,1); h_t ∈ ℝ^d the token's stream, ‖h_t‖² = Θ(d)); selection S_t = top-k(s_t); gates p_e = 1{e ∈ S_t} e^{s_e}/Σ_{j∈S_t} e^{s_j}; output y_t = Σ_e p_e F_e(h_t), experts F_e wide MLPs; a smooth loss of the outputs. The router is trained at the maximal-update rate (SGD lr dη, or Adam lr η), so trained score changes are Θ(1) while the initial scores are d^{−1/2}G_t with G a nondegenerate Gaussian. Router parametrisations:
| Row | Multiplier | Init entry SD | Init score scale | SGD lr | normalised-Adam lr |
|---|---|---|---|---|---|
| 1 | d^{−1/2} | 1 | 1 | 1 | d^{−1/2} |
| 2 | d^{−1} | 1 | d^{−1/2} | d | 1 |
| 3 | d^{−1} | d^{1/2} | 1 | d | 1 |
Stream and experts: first fixed (h_t, F_e given, convergent Gram statistics), then trained.

## Take as given (proved; quote, do not re-derive)
- **Finite-step transfer** (Theorem 1 of your previous answer; checked by us). If all frozen-selection-history programs converge jointly (F1) and every visited limiting cutoff margin Γ_j = r_{j,(k)} − r_{j,(k+1)} is positive almost surely (F2), the selection history and loss converge jointly in law, and in expectation under sup_d E|L_d|^p < ∞, p > 1; quantitatively P(|L_d − L| > a) ≤ q_d(ε, a) + Σ_j P(Γ_j ≤ 2ε). F2 is sufficient, not necessary: a zero leading margin may be resolved by a smaller-scale fluctuation.
- **Analytic certificate** (Theorem 3 with Lemmas 2 and 6, proved; checked by us). If every frozen contrast f_α(g, η) is jointly real-analytic in a standard Gaussian seed g ∈ ℝ^m and the lr η on an interval I, and not identically zero, the bad lr set is relatively closed and locally finite in I, and margins are a.s. positive off it. A contrast aᵀg + c + D(g) with a ≠ 0 and sup_g|D| < ∞ (a global bound; tightness is not enough) is not identically zero.
- **Rows 1 and 3** (Theorem 7, proved; checked by us). Fixed streams and experts, SGD at the listed rate, no score regulariser: every visited margin is a.s. positive at every η, with loss transfer and continuity in η.
- **Row 2 at init** (Counterexample 13, proved). s_0 ⇒ 0, so the initial limiting margin is 0 at every η. Non-commuting limits (G4B, proved earlier): E = 3, k = 2, h = 𝟙_d, fixed experts F_e = e·𝟙_d, task loss ½‖y‖², router SGD lr dη: lim_{η↓0} R(η) = 17/12 ≠ R(0) = 25/12.
- **Unselected ties survive training** (found by us: derived, and measured; not proved formally). ∂L/∂s_{t,e} = 0 for e ∉ S_t, so a router row moves only through tokens that select it; an expert never selected keeps its scores d^{−1/2}G_{t,e} → 0. With E ≥ k + 2, when trained scores push selected members below 0, the k-th slot is contested by two never-selected members with limiting score 0: the leading-order gap is 0 surely at every η > 0 on that event. Its fixed-T probability is roughly ≥ C(E,2)(C(E−2,k)/C(E,k))^T (heuristic). Measured: the median finite-width gap scales as d^{−1/2} (log-log slopes −0.46, −0.50; nulls ≈ 0).

## Target
1. **Two-scale limit.** Prove the expansion s_{n,t} = s^{(0)}_{n,t} + d^{−1/2}s^{(1)}_{n,t} + o_P(d^{−1/2}) on every frozen history, with joint convergence of the coarse limit s^{(0)} and the fine field s^{(1)} (a Gaussian field plus drift; for never-selected rows it is a fresh-reader readout of the stream, since the row enters the computation only through selection decisions). Show the selection converges to lexicographic top-k on (s^{(0)}, s^{(1)}) and give the loss limit, for fixed streams and experts, SGD and Adam.
2. **Fine boundary avoidance.** Conditions under which every visited lexicographic margin is a.s. positive, with a modulus P(fine gap ≤ u) ≤ Mu^β; the conditioning of the fine field on the selection history it caused (truncated Gaussians) must be handled.
3. **Continuity in η.** Is the limiting expected loss continuous on η > 0? Characterise the jump at η ↓ 0 and whether row 2's limit differs from rows 1/3.
4. **Trained stream.** With h_t and experts trained: prove the fine contrast between two never-selected members is not identically zero (non-identity) given the history, or give the collapse mechanism.
5. **Engine rule.** What the engine should state, certify or refuse for row 2 after training.

Beyond these: the selection-only sign-rule bias b_e ← b_e + γ sign(target − load_e) when T grows with d, where loads concentrate on the target and a fluctuation theorem is needed.
