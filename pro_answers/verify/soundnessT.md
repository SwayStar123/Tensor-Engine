# Referee: engine soundness beyond one step (`results/pro_answers/soundnessT-fable.txt`, task 43)

Scripts (numpy only) and their output:
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_soundT/`
(`ce.py`: CE1 to CE4; `g12.py`: the φ = id claim G_12 > 0; `adam_b2zero.py`: the gap in Theorem A found below). They
were written independently of the answer's `scratchpad/math/soundT/` scripts. Lean read: `Soundness/Defs.lean`,
`Statement.lean`, `Stable.lean`, `StableBasic.lean` (declarations), `Shipped.lean` (declarations),
`Proofs/Programs/Training/{Defs,Multi}.lean`. Every Lean name the answer cites exists except
`residual_step_alpha1_uniform`, which is a claim name.

## Verdict

| claim | verdict |
|---|---|
| (M) is false for all constants | **Correct.** CE1, CE2 and CE3 check exactly and fall inside the shipped setting. All of them sit on a codim ≥ 1 set of constants. |
| CE4 | **Numbers correct.** It refutes the sign-induction *route* and a per-step-constant (schedule) version of (M), not (M) with fixed constants. It runs on the Stage-1 normalised step, not the shipped lr. |
| Theorem A | **Correct for SGD (± momentum), shipped Adam and normalised SGD**, and deterministic as claimed. **One false clause:** normalised Adam with β2 = 0 < β1 is not T-step stable (counterexample below). It needs β2 > 0 or β1 = 0. |
| Theorem B | **Correct and nearly trivial**: LexMax restricted to a subset that still contains the point. Its only T-step content is Theorem A. Not a headline (see the statement quality notes). |
| Lemma P | **Correct** (chain rule plus Cauchy–Schwarz). First order only; it verifies no engine computation by itself. |
| Theorem C | **Plausible proved-outline.** The truncation / uniform-integrability step is the real work, as the answer says. |
| Theorem D | **Correct.** I rederived the exact action formula and the one-signed lower bound. NV_T stays a heuristic premise. |
| §6.3 (shipped SGD: MaximalT ⟺ gradient exponent attained at every t) | **Correct** for SGD without momentum, per layer. |
| Theorem G | Heuristic, labelled as such; the blockers stated are real. |
| Residual α = 1 "proved, uniform in L" (§2) | Downgrade to **proved-outline**: the per-block lr / Frobenius bound under the engine's depth rules is not checked. |

## 1. Counterexamples

**CE2 by hand** (k = 1, d = 1, x = 1, φ = id, α = γ = c_u = c_v = 1, y = 1, shipped lr c n on W_in and c/n on W_out,
V = n W_out). The updates are Δh = −c_u χ V and ΔV = −c_v χ h.
- Step 0: χ_0 = −1, so h_1 = h_0 + V_0 and V_1 = V_0 + h_0.
- f_1 = E[(V_0 + h_0)(h_0 + V_0)] = 2, so χ_1 = 1.
- Step 1: h_2 = h_1 − V_1 = 0 and V_2 = V_1 − h_1 = 0, so f_2 = 0.

So f = 0, 2, 0. χ_2 = −1, but every gradient (χV, χh) and every local action at t = 2 is 0 in the limit. At finite n
the state is O(n^-1/2). It is the origin saddle, which then grows geometrically, so it stays o(1) at every fixed T.

Mapped onto `Training.traj` (TP4 gauge: m = 1/n, lr η n, η = 1, ξ = 1, gram = 1), thetaStar = −1, 1, −1. That gauge
equals the engine's shipped x* step: ΔW_in = −c χ V φ′ and ΔW_out = −c χ φ / n in both.

Numerics (`ce.py`) agree:

| check | n | result |
|---|---|---|
| CE2: rms(W_in,2), then rms(act) at t = 2 | 10³ | 0.081, then 0.08 |
| | 10⁴ | 0.031 |
| | 10⁵ | 0.0072 |
| | 10⁶ | 0.0010, then 0.001 |
| CE1 (tanh, α = γ = 1, u_0 = 1): χ_1 | 10³ | 0.013 |
| | 10⁶ | 6e-4 (∝ n^-1/2) |
| CE3 (β = 0.9): readout action at t = 1 | 10⁴ | 0.014 |
| | 10⁶ | 0.0020 (0.40 without momentum) |

- **CE2:** f_t ≈ 0, 2, 0.
- **CE1:** F(1) = 0.7082 and F′(0) = 0.8587, matching c_v Eφ² + c_u γ² Eφ′². Both actions at t = 1 are ∝ n^-1/2.
- **CE3:** χ_1 = β/2. The result is the same with momentum on both layers, and also holds at β = 0.5. W_in still moves
  Θ(1).
- **CE4:** reproduced to every printed digit, with quadrature at 160² nodes and n = 10⁶:
  - cos(a_1, a_2) = −0.0172 and cos(a_2, a_3) = −0.4586;
  - f_3 − f_2 = 0.2647 − 0.0394 c, so the zero is at c = 6.73.
- **φ = id, G_12 > 0:** over 2·10⁵ random constants the smallest cos(a_1, a_2) was +0.003, with about 1.4·10⁵ sign
  flips. Consistent with the proof.

**Setting.** These are about membership of x*, not the order.
- **Inside:** CE1, CE2 and CE3 satisfy `Hyp` and use the shipped `derive_for` lr (μ − gradExp: lr n, 1, 1/n). Their
  constants are positive and O(1).
- **Codimension:** each is exceptional. CE1 needs η K̊ = 1 against the target (codim 1). CE2 needs η K̊ = 2 and
  c_u c_v y² = 1 (codim 2). CE3 needs c_v = β/2 (codim 1).
- **CE1 in plain terms:** the single-sample regression is solved in one step. Any T-step Θ(1) claim must exclude it.
- **Outside:** CE4 (normalised step, schedule).
- **Exponent drop:** every one is a coefficient that vanishes, not a wrong exponent. At those constants the quantity
  falls from n^0 to the CLT remainder n^-1/2.

## 2. Theorem A

**Deterministic, as claimed.** The only probabilistic inputs are at t = 0:
- the hidden operator-norm event (`opNorm_hidden`, OpNormLe(Z/√n, 8));
- `cvP_rms_out` and `cvP_rms_in`.

After that, every bound is a fixed continuous function of those. Each step is deterministic:
- ‖W_{t+1}‖_op ≤ ‖W_t‖_op + n·layerRms(Δ_t), and the same for rms(n W_out);
- the forward / backward recursions (`rms_phi_le`, `rms_bpR_*` with θ_t in place of θ_0);
- |f_t| ≤ rms(n W_out,t)·rms(φ(h^{k−1}_t)), which replaces `f0_tail`, the only Gaussian-tail lemma `stable_of_step`
  uses;
- |ℓ′(f_t)| bounded by continuity of ℓ′.

The shipped-SGD increment is lr·|ℓ′| rms(bp) rms(a) = O_P(n^μ). Momentum is a finite sum of such increments.

**Adam's T-step state.** It needs nothing Stage 1 lacks, only the entrywise bound:
- β2 > 0: K_T by Cauchy–Schwarz on bias-corrected moments;
- shipped ε = ε₀ n^g: |m̂|/ε.

**The gap: normalised Adam with β2 = 0 < β1.** Here the denominator is |g_t| + ε₀ rms(g_t). When g_t is small next to
g_{t−1}, m̂_t/denominator is unbounded. The CE1 mechanism (IVT on the first-step output, which is scale-free in χ)
makes χ_1 = O_P(n^-1/2). Then:

| | n = 10⁴ | n = 10⁵ | n = 10⁶ |
|---|---|---|---|
| rms ΔW_in at t = 1, β1 = 0.9, β2 = 0 (`adam_b2zero.py`) | 14.7 | 61 | 678 |
| the same, β2 = 0.999 | 0.62 | 0.65 | 0.67 |

So T-step stability of x* fails there. This matters because Theorem B's Adam case runs on the normalised trajectory.
The T-step `Setup` needs β fields, with `Hyp` asking β2 > 0 ∨ β1 = 0. Shipped Adam is unaffected.

## 3. Theorem B

**Correct.** Monotonicity of `LexMax` in the set, given membership:
- StableT T ⊆ Stable holds because step 0 of the normalised trajectory is `S.step`;
- B.1 is `Stage1At`'s second conjunct plus Theorem A;
- B.2 adds Stage 1's `Desired x*`;
- B.3 is immediate.

**Is the "desiderata read at step 0" reading what the engine encodes?**
- `_objective_order` fixes only the order: σ then μ per parameter in `canonical_ops`, as `order k` reads it, and
  test-tied.
- The feasible set comes from the solve's constraints, which are per-step exponents at onset's fixed point. The
  desiderata `non_lazy` and `nondegenerate` are meant at every step.
- So step-0 desiderata are weaker than the engine's intent, and the faithful per-step version is exactly B.3
  (membership).
- For the bias-free MLP, step-0 exponents equal the steady ones, so step 0 is exponent-faithful there.
- It does not generalise to the `EndGoal` schema. Where onset delays attainment (attention: W_Q / W_K reach their
  envelope at step 2, round 4 item 9, round 5 item 17), the step-0 desiderata fail at the exponent level. The schema
  must read the desiderata at the step the engine reads, not at step 0.

**A stronger statement is reachable without a stated assumption.** Quantify the constants the way the engine does
(the user tunes them):
- **Upper half:** if p ∈ StableT at *some* constants, Stage 1 at those constants caps p. So x* bounds
  ⋃_c SemST_c T from above.
- **Membership:** x* lies in that union by Theorem C (small c).

So: **x* is the lexicographic maximum of the exponents that are T-step stable and T-step desired, per step, for some
admissible constants.** This, together with B.1 at every constant, is the right headline. B.2 alone fails the statement
quality bar, because its upper half is literally the 1-step theorem.

## 4. What the engine should claim at T steps; the premise

**Claim:**
- (i) Theorem A at every constant (stability of every probe);
- (ii) the ∃-constants lex statement above;
- (iii) per-step maximality at the user's constants, under a stated assumption.

**"Gradient exponent attained at each step" as that premise:**

| setting | is it the right premise? |
|---|---|
| shipped SGD, no momentum | Minimal and exact for MaximalT (§6.3 checks). |
| shipped SGD, DesiredT | Not shown sufficient. The change clauses can still cancel across layers: CE4 does it with every gradient Θ(1), via a schedule; no fixed-constant shipped instance is known. |
| momentum / Adam β1 > 0 | **Insufficient.** In CE3 the gradient is Θ(1) and the numerator m_1 = −0.45 h_0 + 0.45 V_0 has rms 0.64, yet its contraction with the current input a_1 is 0. |
| Adam (β1 = 0) / normalised steps | Wrong premise. These are scale-free: what is needed is rms(a_t) ≳ 1 plus ε not dominating. |

**Existing equivalents in `assumptions.py`.** None exists for this graph.
- `UNIT_LOSS_GRADIENT` is the χ part (CE1 violates it). It is stated only when the loss input has a scaled dim
  (`solve.py:3311`), so never for the scalar MLP.
- `MOMENTUM_NONCANCELLATION` concerns the numerator's size, which CE3 does not violate. It is also stated only by
  `step_damping`.
- `ATTAINED_STEP_MAGNITUDE` covers normalised / sign steps only.
- `UPDATE_INPUT_ALIGNMENT` is the closest in spirit (CE3 is its coefficient-level failure: the action falls to CLT
  size). It is exponent-level and rule-local.
- `PEAK_STEP_ONSET` and `TRAINED_ALIGNMENT` are exponent-level onset statements.

**Recommendation:** one global `Stated` in place of the gradient-only wording: *"nondegenerate trajectory: at every
step the O(1) coefficients the derivation reads as Θ(1) do not vanish, for every trained parameter."* Those
coefficients are ℓ′(f_t), rms of activations and backprop, and each update numerator contracted with its current
input. Its text should say:
- true for small base constants (Theorem C);
- conjecturally off a null set (Theorem G);
- false on exceptional sets (CE1 to CE3).

## 5. Formalisation plan (priority order)

1. **`DefsT` + `stable_of_steps`.** Generalise `StableBasic`'s lemmas from `S.init p z` to an arbitrary θ in place,
   with init as the corollary, rather than restating them. CLAUDE.md forbids duplication. Prove one deterministic
   state-bound lemma Φ_t(init event) plus one `tight_of_le_on`. Replace `stable_of_step` by its T = 1 instance. Add β
   to `Setup`, and to `Hyp` the condition β2 > 0 ∨ β1 = 0 for normalised Adam. Instances: normalised SGD / Adam,
   shipped SGD ± momentum, shipped Adam. Likely below the estimated 650 lines when done in place.
2. **`StatementT`:** `lexMax_mono`, B.1, B.3, and the ∃-constants statement (with C as a hypothesis until item 5).
   Claim text: the upper half is inherited from Stage 1; the T-step content is membership.
3. **Negative controls CE2 (closed form) and CE1 (φ = id, η K̊ = 1)**, stated on `Soundness.Setup`'s shipped trajectory.
   If they are proved on `Training.traj` instead, they need a gauge-bridge lemma; otherwise they verify a separate
   model. Also the normalised-Adam β2 = 0 instability, which justifies the `Hyp` clause. CE3 needs the momentum row
   program.
4. **Theorem D and §6.3's exact action formulas** (`action_sgd_eq`, the one-signed `AboveP`, and MaximalT ⟺ attained
   gradient for shipped SGD). This is the formal content of the stated assumption.
5. **Theorem C** (truncation modulus and transported fourth moments), with Lemma P as its component.
6. **Theorem G at k = 1** with a schedule.

Separately, in Python, add the stated assumption from §4, derived per trained parameter, so `Derivation.stated`
carries it.
