# Referee: `results/pro_answers/hdepthT-fable.txt` (HDEPTH after T steps)

Scripts and raw output: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_hdepth/`
(`limit.py`: the exact width-limit system of §1, built independently with symbols, block-diagonal PSD form and θ/ϑ
coefficients; `finite.py`: finite width, SGD/Adam, id/tanh; `out_*.txt`).

## Verdicts

| Claim | Verdict |
|---|---|
| Limit system (LIN) §1 | **Correct.** The Ż sums are right: forward over s < t, backward over s ≤ t (the ϑ_{t,t} term). It reproduces finite width: at n = 512, 3 seeds, κ_Q = 1.30±.03 / 1.40±.07 at L = 8 / 32 vs the limit's 1.341 / 1.397. |
| Theorem B, ⇐ (α ≥ ½) | **Proved.** I checked (1), (2), (3), C₁, C₂, E₀, the backward stage and E_{l+1} ≤ (1 + (C₁+C₂)/L)E_l line by line. The only hidden use: n_l ≥ 1 absorbs the new symbol's coefficient c. |
| Theorem B, ⇒ (α < ½) | **Correct but trivial.** ‖x_L⁰‖² = (1+c²)^L ≥ 1 + q at T = 0. This is init instability, not a multi-step effect; the answer says so. |
| Corollary C (a)–(d) | **Proved.** The absolute bound (d) needs no floor. |
| Corollary C (e) | **Correct arithmetic, wrong object** (below). The floor is an explicit hypothesis of (e), but it is dropped in §0.5 and §7 ("no longer a hypothesis"). |
| Theorem B′ (Adam, ε̄ > 0) | **Plausible, not proved.** Only a diff against B's proof is given (below). |
| Lemma W (p = 2) | **Correct conditional lemma**, with a statement gap. It moves the difficulty into its tangent hypothesis, which is the open hierarchy. |
| §7 engine tie | **Overstated** (below). |
| ρ "allowed / forced" | "Allowed" is trivial (q ≤ 1). "Forced" is plausible: it needs v_min > 0 (assumed) and small lr at α = 1. The numbers match. I did not check the link to `p134c.md`. |

## Theorem B: the TP hypothesis (H-TP)

The answer leaves (H-TP) as a hypothesis and points to task 136. Much of it is already in the repo's Lean:
- the square NETSOR⊤⁺ program with moments: `netsor_moment_master_joint_pl` (in probability, JointPL, no rank hypothesis);
- Gaussian u, v: `netsor_initial_vectors`;
- θ and ϑ as Yang's Ż: `netsor_zdot_identification`;
- Adam (B′): `nexort_master` (NE⊗OR⊤, PL kernels).

The LIN-SGD program at fixed L, T is therefore covered when ℓ′ is pseudo-Lipschitz (squared or logistic loss). Merely C¹
ℓ, as the answer states it, needs continuous parameter-only moments (TP4 A3(1)). That holds on paper and is open in
Lean (G1). Not done anywhere: the encoding of this program as `GenX`, and the identification of its limit with §1's
coefficient system.

## Corollary C (e) and the floor

1. **Wrong object.** HDEPTH, as the engine and Lean read it, is a ratio over the init-map channel only:
   - `PNHalf0`: E ms(Σ dB_P) ≤ κ Σ E ms dB_P, with dB_P = k W0 (Δh);
   - `Prefix`: k² ms(Σv) ≤ (K/L) Σ ms s_l.

   That channel is Q_l, not P_l = Q_l + G_l. From (a) and (b) with ‖Q_l‖ ≥ cD_l − c²TK^{3/2}, under the floor, I get
   κ_Q ≤ (32/9)[1 + (m/L) q T²K³/d²]. This is depth-uniform for **every** α ∈ [½, 1]. The L^(2α−1) in (e) belongs to the
   grown part, which the engine reads ALIGNED anyway. In the limit system, κ_Q at α = 1 is 1.09 → 1.004 for L = 8 → 256,
   while κ_P grows as allowed (3.2 at L = 256, t = 4; 156 at a = 1).
2. **The floor is not needed for the exponent the engine reads.** (d) gives ‖Σ_{l<m} Q_l‖ = O(L^(½−α)) absolutely. That
   is exactly the INDEPENDENT reading √L · c · O(1), including α = 1's depth^-½ (formalization.md's open "prop at α = 1
   for gradient histories"). The floor matters only for the ratio forms that Lean consumes.
3. **Is the floor checkable?** At a fixed L, yes: the limit recursion is deterministic. Uniformly in L, it is an
   unproved hypothesis.
   - It is derivable at T = 1: the 𝔙-family is orthogonal to everything else, so D_l ≥ |[Δx_l]_𝔙|. That coefficient
     obeys y_{l+1} = (1+c²)y_l − (a/L)χ⁰(1+c²)^l with y_0 = −a_E χ⁰, so it never changes sign, and D_l ≥ a_E|ℓ′(0)|.
     Numerically D_min(t=1) = 0.1503 ≥ 0.15.
   - At T ≥ 2, χ^s can change sign and the argument fails.
   - With a_E = 0, D_0 = 0, so (e) is vacuous. Yet κ_Q stays flat (1.29–1.40, L ≤ 256, T = 6). The floor is a proof
     artifact here.
   - The κ = Θ(L) witness in `hdepth_one_step.md` (L-dependent, init-dependent loss, D ∼ e^(−L²)/L) shows that some
     non-degeneracy is needed in general.

## Theorem B′: gaps specific to Adam

- **Checked:** |∂Ψ/∂y_s| ≤ C/ε̄ (the quotient-rule terms are w_s/ε̄ and √u_s/ε̄ because √v̂ ≥ √u_s|y_s|). Ψ is C¹ at y = 0
  for ε̄ > 0, so the tangents are classical. The Stein identity replacing (3) is right, given that the families are
  independent.
- **Not written:**
  - the sup-norm tangent induction itself (the claim that "the sup-norm closes" is asserted);
  - A_T's (β₁²/β₂)^(T/2) growth (it needs β₂ > 0);
  - weight decay (the engine's AdamW) is absent;
  - every constant carries 1/ε̄, so neither practical small ε nor ε = 0 is covered (the answer says so);
  - the matched ε ∝ L^-α/n is asserted to be the engine's ε rule; I did not check it here.

## Lemma W

The statement must add that the 𝔤-family is jointly Gaussian and independent of every other symbol δ depends on: Stein's
lemma needs that, not just independence over l. With that added, the proof and the constants are right. The
hypothesis ‖D D(δ_l δ_k)‖₁ ≤ 4M²c² is the open second-order tangent bound.

## Engine tie: what it would discharge

**Would discharge:** in the width-first limit (n → ∞ at fixed L, T), for the single-matrix *linear* stack (one input,
an L-independent loss with ℓ′ pseudo-Lipschitz, SGD at the matched rates), `rules.depth_coherence`'s PROP → INDEPENDENT
holds as an exponent-level upper bound at every α ∈ [½, 1]. The constant is off by a factor 1 + O(q): I measured
κ_Q − 1 ≈ 0.9q at small q, independent of lr and t. Under the floor, the Q-only ratio HDEPTH also holds. PROP_GROWN →
ALIGNED is an upper bound by the triangle inequality: nothing new there.

**Does not discharge any shipped hypothesis.** `PNHalf0`'s HDEPTH (`prenorm_adam_trained_alpha_half`) is:
- finite-width and event-truncated, for every N;
- about two-matrix pre-norm ReLU blocks under Adam.

The transfer needs a depth-uniform Gram error (open; a 1/n rate is false). The closest Lean consumer,
`prefix_linear_one_step_alpha_half`, is finite-width, one step and first order in lr: it is not implied.

**Still stated:**
- nonlinear blocks (§6 is a programme);
- pre-norm (claimed "same proof", not written);
- the engine's two-matrix blocks, attention and gains;
- several inputs (claimed);
- ε = 0 and Muon;
- T growing with L, and L ≍ n;
- HORTH (an init hypothesis, untouched);
- `assumptions.DEPTH_COHERENCE`'s text stays as it is.

## Numerics (rerun)

All the answer's table entries reproduce within seed noise, and in the exact limit:

| Setting | κ_Q | Answer's κ_Q |
|---|---|---|
| α = ½, a = 0.15, L = 8 / 32 / 128 / 256 (limit) | 1.341 / 1.394 / 1.407 / 1.409 | 1.33 / 1.44 / 1.42 |
| tanh SGD, a = 0.3, n = 256, L = 8 / 32 / 128 | 1.18 / 1.24 / 1.23 | — |
| LIN Adam, n = 128, L = 8 / 32 | 1.18 / 1.40 (±0.15) | — |
| tanh Adam, n = 128, L = 8 / 32 | 1.09 / 1.22 | — |

Other quantities:
- κ_U at α = 1, L = 128: 10.8 (answer: 10.4).
- ρ_T at α = 1: about 0.077 as L → ∞.
- L·⟨x, c𝔷⟩ stays bounded: HORTH fails after training at O(1/L), as (3) says.
- At a = 1, α = ½, the energy blows up in time (10²³⁹ at L = 8, 10⁷ at L = 128): uniform in L, with an enormous K_T,
  as the remark predicts.

## Worth formalising now, and the Lean route

The Lean pieces exist:
- `gronwall_discrete` (`formal/TensorEngine/Proofs/DiscreteGronwall.lean`, `TensorEngine.Rules`);
- `gronwall_sum` (`Proofs/TrainedDeep/Basic.lean`);
- the cited consumers, as `*_identity` claims (`alpha_half_prefix_from_cross`, `prenorm_transformer_alpha_half_trained`,
  `prefix_linear_one_step_alpha_half`, `gaussian_conditioning_two_sided`).

**Worth formalising: yes, but only as one unit with its TP bridge.** On its own, the LIN limit system is a separate model
and does not meet the "formal work verifies the engine" bar. The order:
1. Theorem B and Corollary C(a), (b), (d): finite-dimensional PSD-form algebra plus `gronwall_discrete`, small.
2. The Q-only ratio under the floor.
3. The T = 1 floor lemma, so the result has a non-vacuous instance.
4. The bridge: the LIN-SGD program as `GenX`, with `netsor_moment_master_joint_pl`, `netsor_initial_vectors` and
   `netsor_zdot_identification`. This step ties the result to the executed linear network.

Defer the full-channel (e), B′ (write it out first) and Lemma W (needs the hierarchy).
