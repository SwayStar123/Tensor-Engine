# Referee: `row0-fable.txt` (position-0 score law of the shipped delta head; PR #289), 2026-11-20

My scripts and logs (numpy / scipy only, none of the answer's scripts reused):
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_row0/`
(`law.py`, `conv_exact.py`, `thm3.py`, `seq.py`, `*.log`).

## Verdicts

| Claim | Verdict |
|---|---|
| Th. 1: law of c as a d-fold sum of (uw, u², w²); Gil-Pelaez / Fourier-Laplace functionals | **Correct** (re-derived (b), (c): √A = π^-½∫A e^{-λA}λ^-½dλ, inversion signs). "No closed form" is an observation, not a theorem. |
| Never even, E c > 0 | **Correct.** ς(x) + ς(−x) = x tanh(x/2), so ς(\|x\|) > \|ς(−\|x\|)\|; y/√(y²+S) is odd and increasing; E c = d (E û₁)(E ŵ₁). It also holds given the taps. MC: E c = 0.0141 / 0.0341 / 0.0784. |
| Numbers at d_k = 64 | **Reproduced** (table below). |
| Taps alone: p(0) +4.1% | **Correct.** I conditioned on the k-side Gaussian along D_b v (an exact formula with no window): 3.28382 ± 0.0004. The sphere control gives 3.15353 ± 0.0004. |
| Th. 2: coefficient ×1.092 / 1.153 / 1.198 | **Correct.** These are the ratios 3.4429 / 3.6363 / 3.7790 over 3.15397. Lemma K²'s three moments match quadrature to 1e-12. |
| Th. 3: gate gain Θ(ε ln 1/ε) | **Correct** (re-derived: asinh X − X/√(1+X²), and the β rescaling of Λ). Against quadrature on an analytic m with an even part, the relative error is 2.5e-4 / 2.4e-6 at ε = 1e-4 / 1e-6, and the explicit \|R\| bound holds. "Confirmed to 4 digits" is overstated: the MC error is 1%. |
| Second defect (W_q ↦ −W_q cancels nothing) | **Correct algebra; the scope is mis-aimed** (§2). |
| Quenched taps, ~1% two-row excess | **Correct.** The sd over heads of p(0 \| taps) is 11.1% of the mean, so the excess is 1.2%. |
| Jet per-particle rule | **Feasible and op-general. Its premise is misdescribed** (§3). |
| Frozen-background assumption | **Statable, but only after rewriting** (§3). |
| "SP arm has θ = 0.2887" | **Wrong arm.** 0.2887 is the Engine arm's value (§4). |

## 1. Numbers (`law.log`, 4e6 annealed draws; `conv_exact.log`)

| head | θ | E sign(c) | p(0) (Richardson window) | p′(0) | J = E[cK_ε(c)] at ε = 1e-4 / 1e-5 / 1e-6 |
|---|---|---|---|---|---|
| linear | – | −0.0006 ± 0.0005 | 3.145 ± 0.013 | 0.6 ± 0.4 | 0 within 6e-5 |
| conv | any | 0.0002 ± 0.0005 | 3.304 ± 0.014 (exact-conditional 3.2838 ± 0.0004) | 0.0 ± 0.5 | 0 |
| conv + silu | 0.2887 | 0.0554 ± 0.0005 | 3.443 ± 0.014 | −0.34 ± 0.46 | 5e-5 ± 6e-5 (0) |
| conv + silu | 0.5 | 0.1598 ± 0.0005 | 3.640 ± 0.014 | 1.46 ± 0.48 | 1.05e-3 ± 6e-5 |
| conv + silu | 1 | 0.4614 ± 0.0004 | 3.784 ± 0.015 | 14.1 ± 0.5 | 6.65e-3 / 9.67e-4 / 1.06e-4 (± 6e-5 / 3.4e-5 / 1.9e-5) |

All rows agree with the answer's Fourier values within 1.3σ.

At θ = 1:
- The ε-slope of J/ε, (96.7 − 66.5)/ln 10 = 13.1 ± 1.5, matches p′(0) = 13.97.
- Λ = J/ε − p′(ln(4/ε) − 2) = −53.6 ± 0.6. The answer's value is −54.1.

At the engine's θ = 0.2887, J is below MC resolution, and Th. 3 gives \|gain\| ≈ 3e-6 at ε = 1e-6.

## 2. The second defect

**Algebra.**
- o_t is linear in q_t, and rms_norm is odd. So W_q ↦ −W_q flips s_H and s_T together. The integrand K(s_H)s_H ψ(G) is invariant under this flip. Checked on samples: the difference is exactly 0.
- The involution that cancels flips s_H alone: the Householder reflection of W_q along z_H. It is valid iff z_H ⟂ every input the step reads.

**Numerics (`seq.py`).** One position, the linear head, so `Angle` is the exact marginal. ε = 1e-4.

| held/step input correlation ρ | J | J's ε-slope | m′(0) = p(0)·slope of E[sign s_T \| s_H] |
|---|---|---|---|
| 0 | −3e-5 ± 5.5e-5 (0) | – | – |
| 0.5 | 2.45e-3 ± 5.5e-5 (44σ) | 5.9 | 5.6 |

So the gain is not 0 even for the linear head. Th. 3 is the general statement.

**Scope: the in-scope case is correlated rows at one position, not sequences.**
- On #289, `DeltaRule.degenerate_rows` gives β the gate kind (so `ROW0_REGULAR_JOINT` applies) only when `positions == 1` (last = 0). At ≥ 2 positions, q and k are open (refused).
- So the in-scope failure is correlated inputs at one position:
  - the dense-input arm (`tokens=False`) of `test_tp_kappa_row0.py`, whose 8-dim dense inputs correlate;
  - deeper delta layers, whose distinct-token streams correlate through silu means.
- Token inputs at one position are exact: distinct W_in columns.

**The answer's sequence claim needs a correction.** "The conv window at t = 1 reads g₀" alone does not break parity at T = 2:
- The tap flip (g₀, a₁) ↦ (−g₀, −a₁) flips s₀ and fixes position 1.
- Numerically at T = 2, the tap average of E[s₀(q₁·k₀) \| taps] is −6e-5 ± 7e-5. The per-head sd is 2e-3, so the dependence is quenched only.
- From T ≥ 3 no sign involution exists (the sign constraints are inconsistent). Annealed, E[s₀ Σ_i k₀ᵢq₁ᵢ²q₂ᵢ] = 1.18e-4 ± 5e-7.
- None of this reaches #289's wiring.

## 3. `tp.row0` and the proposed rule

**What #289's `tp.row0` reaches today.** `Angle`, `independent`, `curvature` and `pair` are called only from tests. The engine imports only `value_moment` (in `_row_verdict`).
- Transverse groups are refused ("the quadrature over s … not run by the particle program").
- So no shipped coefficient uses the wrong law. The engine-facing defect is text: `ROW0_REGULAR_JOINT` and `_row_verdict`'s docstring say "exactly 0 off coincidence".
- Every `tp.row0` integrand reads only the even part of the law, as the answer says (K, K²ψ², and the pair's |s₂| threshold).

**Feasibility.** Yes.
- `taylor.integrate` halves pieces until certified. A missed root therefore costs time, not soundness.
- `Jet` has no exp, but silu fits `Jet.compose` the way `Angle.mass` does.
- The cost is one certified 1-D integral per head particle (vectorisable).

**Generality.** The op handling is general: integrating one source coordinate through the graph's own ops is legal for any chain. Two things in the answer are chain-specific:
- The breakpoint recipe ("at most two roots", the fold at −1.278) is silu's. A general chain needs certified root isolation of s(g) (interval bisection on the Jet).
- The per-particle Kac-Rice value has 1/|ς′| at the fold. Its second moment across particles grows like ln(1/ε).

**Premise.** Step 4 calls g_j's independence of the rest "the graph statement of step 1". It is not.
- It fails wherever another row or position the integrand reads has a source correlated with g_j:
  - conv windows (positions ≥ 1);
  - correlated inputs (dense inputs, deeper layers);
  - shared tokens at other positions.
- Step 6 names only the conv window.

**The frozen-background statement.** It can be stated honestly if it:
- names every channel above;
- says its size is not derived (the "O(1/d_k)" is heuristic until the Lipschitz lemma);
- attaches only where a channel exists.

The exact replacement is Gaussian regression: g_j(z) = (z·z₀/|z₀|²) g_j(z₀) + an independent part, with the Jet carried through every op that reads those sources.

## 4. θ in the arms (`experiments/release/arms.py`, `frontend.Traced.init_`, PROTOCOL "Arms")

- **Engine arm (arm (d)'s side): θ = 0.2887 at every width.** The trace records nn.Linear's std 1/√(3n) as a "normal" base law. The init_std n^-½ rule keeps it, redrawn Gaussian (`InitLaw.GAUSSIAN`), so H1 is exact. The taps stay N(0, ¼) (init_std 1). The pre-norm z has unit RMS.
- **SP arm: N(0, 0.02) on every ≥2-D weight, the 3-D taps included.** So θ_SP = 0.02 · 0.02√n = 4e-4√n, i.e. 0.006–0.018 at widths 256–2048.
- **Arm (d) never reaches this row.** Its export traces at `TRACE_SEQ = 32` positions, so the position-0 gate theory does not apply to it on #289.
- **The relevant factors are θ = 0.2887's:** ×1.092 on the ε^-½ coefficient, E sign 0.055, and a gate term ≈ 0.

## 5. What #289 must change before merge

1. **`ROW0_REGULAR_JOINT`.**
   - Drop "each score's law is even given the head's other variables … exactly 0 off coincidence".
   - State instead: off coincidence the gate's held gain is Th. 3's ε u^-3/2 β^-2 [m′(0)(ln(4uβ²/ε) − 2) + Λ] + O(ε² ln 1/ε). The verdict neglects it, which is an approximation and must be stated as one.
   - Exactly 0 holds only under a derived certificate: an odd op chain from the Gaussian source to s, and the held input orthogonal to every step input. Token inputs at one position qualify; the test's dense arm does not.
   - Keep the bounded-joint-density clause.
2. **`_row_verdict` docstring.** Remove "A gate: exactly 0 off coincident rows" to match item 1.
3. **`tp.row0` module docstring and `Angle`.** Scope `Angle` to q, k = normalize(Gaussian linear), where it is exact. Say it is not the shipped normalize(silu(short_conv(linear))) law: p(0) is +4.1% from the taps and +9–20% with silu, and E sign is 0.055–0.46.
   - Wiring the quadrature into the estimator is blocked until the per-particle source-coordinate rule exists, with its stated frozen background (§3).
4. **`value_moment`.** Say it is the law for a Gaussian v. The guard threshold p < d_v/2 also holds for silu(conv) v, but only as the answer's sketch.

No change to #289's refusals or to any coefficient is needed. The engine already refuses everything the wrong law would set.
