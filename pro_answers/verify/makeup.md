# Makeup referee: is the depth-free stream makeup provable? (Fable 5.2 answer, `makeup-fable.txt`)

Sources: the answer; givens `verify/p134{c,d}.md`; `origin/cl-attnres-depth-rule:tensor_engine/depth_law.py` and the PR's
findings text; `origin/cl-stream-share-depth:research/stream_share_depth/PREREG.md` (`0f11ef0bc`);
`origin/cl-branch-depth-exponent:research/branch_depth_exponent/{REPORT.md,train.py}`;
`origin/cl-rho-width-batch:research/rho_width_batch/REPORT.md`. Own numpy code, written independently of the answer's
script: `scratchpad/ref_makeup/{sim,sim2,cone,adam_pi}.py`. Nothing was trained.

## 1. The mathematics

| claim | verdict |
|---|---|
| Lemma 1: σ° = ‖B‖² cos φ/(⟨B,ŷ⟩ sin φ), value √(cos²φ + sin²φ χ²), ‖B‖/σ° = tan φ χ | **CORRECT.** Re-derived. f′ ∝ aC − bσ, so the maximiser is unique for b > 0. |
| Lemma 2 (exchange of maxima) and Theorem 1: s\* = tan φ χ_T, α\* = ½ d log Q̃_T − d log χ_T | **CORRECT under box-optimal training.** c\* = s\*/‖B̃_T‖ is an identity of the gauge, so no model is needed for "the factor is Q̃^-½ iff the makeup is depth-free". The model only adds the purity reading. KKT form σ\* = cos φ (Σ_Bd τ_j² + ‖A₀‖²)/Σ_Bd τ_j y_j re-derived. |
| Model I closed form: c\* = τ√ρ tan φ/(a₀² + τ²(1+(L−1)ρ)), α\* = Lρ/(1+(L−1)ρ+a₀²/τ²), share = ½ + ½ α\* | **CORRECT.** Sign descent (400 steps, warmup + cosine): σ\* equals the formula at all L = 4…64, s\* equals tan φ χ to 3 decimals, secants 0.331, 0.496, 0.662, 0.795. Under Adam (0.9, 0.99), σ\* is 3–22 % low and s\* is ≈ 10 % below tan φ χ, as stated. |
| Model II: c\* ∝ L^-½, s\* depth-free | **CORRECT** (ψ = 45° is implicit; s\* = 0.949, the answer's numerics 0.957). Sign: σ\* = 1.768√L exactly, slope 0.500. Adam: s\* = 0.845 → 0.876 (log slope +0.012), secant 0.50. |
| Corollary (non-identifiability) | **Conclusion CORRECT, witness WRONG.** Model I given Model II's optimum writes (τ′² = a² + τ², ρ′ = a²/(a² + τ²)) writes exactly Model II's vectors. Then κ² = K²/(K² + τ²) is depth-free, the "difference d log κ" is 0, and both exponents are ½ (simulated: secants 0.500). A valid witness is the cone class: one rigid B, different targets. ψ = 0 vs 88° give secants 0.33 vs 0.82 (L = 4→8) on identical Grams. It is also not new: p134c combined statement 3 (answer B). |
| Bracket α\* ∈ [κ², ½ + κ²] | **CORRECT only with init writes; mis-stated as "no init writes".** At a₀ = 0 the problem is scale-free: every σ ≤ σ\* reaches the same loss (simulated plateau). The optimum is then set-valued, and the bracket describes only its edge. With a₀ > 0 it holds with κ̃² = Lρτ²/(a₀² + τ²(1+(L−1)ρ)), the Gram with init writes included. Simulated secants for ψ = 0…88° match the formula to 3 decimals and lie in [κ̃², ½ + κ̃²]. **The upper edge exceeds 1** (1.26 at ψ = 88°, L = 32→64). Over unknown ρ the union is (0, 3/2). |
| "b_meas − b_S = d log₂ Π / d log₂ L" (§4 identity) | **WRONG by a factor 1/e_s.** Share matching moves along s(L, k), so k\* − k_S = Δ log₂ s\*/e_s, with e_s = d log₂ s/dk the travel-bound fraction. The answer itself says e_s < 1 (pre-norm final-change elasticity 0.89 → 0.57). The identity is exact only in Model I (e_s = 1). |
| Box-optimality via pseudo-concavity | Correct as stated (linear over convex). "Sign flow ends there" is a sketch, labelled. |

## 2. Faithfulness to the engine's setting (pre-norm, normed reads, Adam)

Class S has one normed read at the end, B ⟂ ê, fixed features M, frozen init writes A₀, a frozen embedding, a fixed
cosine target and sign flow. The deviations, in order of weight:
- **Intermediate reads (pre-norm).** Every block reads RMSNorm of a partial stream. Moving σ changes every block's input
  composition, and so M. The purity law is then per read (H). Evidence that the writes respond to k: e_s ≈ 0.57–0.89.
- **AttnRes.** The final read is a learned depth-attention mix, not a sum. Its n_eff/n falls as L^-0.09 at k\*(L).
- **Lazy features.** A₀ is not frozen under μP (init weights on moving inputs). The target y is fixed, and a CE loss with
  a trained head is not a cosine with a fixed y.
- **Adam.** Box-optimality fails by ≈ 10 % in level. In both toys the depth slope of Π (= tan φ χ_T) tracks the slope
  of s\* within 0.01 (I: 0.221 vs 0.217; II: 0.000 vs 0.012).
- **Rigidity** is the counterexample's mechanism. It is plausible as a model of Adam's noise writes, but not derived.

**Does it matter?** For the existence claims (no theorem from the gauge and Grams; non-identifiability), no: a toy
suffices. For the quantitative bracket, the Model-I numbers and the E1/E2 columns, yes: they hold in class S only.

## 3. Data readings

- AttnRes −0.74 ± 0.06, pre-norm +0.34 ± 0.12 (val; test +0.05 ± 0.17, L = 4 surface flagged flat), pilot share
  forecasts −0.697 ± 0.065 / +0.590 ± 0.088 / −0.526 ± 0.087, e_s values, per-step ρ 0.28–0.43: **all match the
  reports.**
- **"Model I refuted, 5.8 SE": OVERSTATED.** 2·0.697 − 1 carries SE 2·0.065 = 0.13. With SE_c, z = (0.74 − 0.39)/0.14 =
  **2.4**. The purity-edge version, using AttnRes's recorded pair cosines, gives 2.6. Both rest on class S and constant
  ρ. Read it as "disfavoured at ≈ 2.5 SE in class S".
- Purity slopes: −0.04 ± 0.09 (AttnRes) and −0.25 ± 0.15 (pre-norm) are correct as b-differences. As purity slopes
  they need × e_s: pre-norm then gives ≈ −0.14 … −0.22, inside the bracket edge, not "just outside".
- **"ρ_T = 0.109, 0.092, 0.074, 0.067" are mean pair cosines** of accumulated writes at k = −1. They are not the
  norm-weighted Gram ratio that p134c and `RUN_DEPTH_COHERENCE` prescribe, and they exclude init writes. The
  equal-norm Gram reading of the sum ratios is 0.147, 0.106, 0.079, 0.067. Edges: pair cos −0.19 … +0.18 (answer
  −0.17 … +0.18), Gram −0.16 … +0.13.
- **"ρ_T not recorded for AttnRes"** holds for the pilot only. The prior REPORT records 0.141, 0.103, 0.098, 0.143
  (k = +2).
- **"Measured drift L^-0.10" of the per-block write norm: MISATTRIBUTED.** The only L^-0.10 in the REPORT is AttnRes
  read/source RMS at k\*(L).

## 4. E1 / E2 forecasts against the frozen PREREG

- **Inputs.** The S, P and Δb columns are the PREREG's own probe-only numbers and are correctly copied (+0.59 ± 0.09,
  +0.08; −0.526 ± 0.087, −0.92; +0.171 ± 0.109, 0). The Model-I and bracket columns use only probes and closed forms.
  **No tuned optimum is used.**
- **Errors:**
  - E2's bracket "≈ −0.70 … −0.05" is wrong. From the constant-ρ identity, κ² = 2·0.526 − 1 = 0.052, so the bracket
    is b(100) ∈ [−0.55, −0.05].
  - E1 builds its Model-I entry from the drift-ρ purity edge (+0.18), while E2 uses the constant-ρ identity. The
    identity applied to pre-norm gives α_S = 0.41 < ½, outside class S unless the per-unit write norm falls with L.
  - Every bracket in b needs the 1/e_s factor.
- **Decision rules.**
  - "Inside ±2 SE_c" is the PREREG's S rule, renamed.
  - "Outside ±2 SE_c but inside the bracket: share stands, premise false" is not a test. Without the makeup premise,
    the share account reduces to the identity c\* = s\*/‖B̃‖, so this outcome has to be reported as **S fails** (the
    PREREG's S *is* the makeup premise).
  - The rule "below −0.75 refutes" carries no SE.
  - These rules are new decision rules. They can only be a separately committed addendum, timestamped before E1/E2
    results, and they never change the PREREG verdicts.
- **The proposed Π "corrected forecast" is not a probe-only forecast.** λ° is the held-out-optimal rescale of the
  branch outputs. Where writes are travel-bound it equals 2^(k\* − k) exactly, so b_S + d log Π is close to reading
  the optimum. Report it as an envelope / consistency check.

## 5. Engine consequence for PR #350

**Premise text.** Do not rename it to "purity depth-free": purity exists only in class S. Do not rename it to "Π flat
in L" either: Π at a fixed k is a proxy, and measuring it is a held-out-loss λ scan, i.e. a tuning helper the engine
must not ship. Keep the premise on the tuned optimum, the quantity the factor actually uses, and make it exact:

```
DEPTH_FREE_MAKEUP = Stated("depth-free stream makeup",
  "At the tuned branch factor and the tuning horizon, the trained stream's makeup (norm of the branch part, init and "
  "accumulated writes, over the embedding part of the stream the final norm reads) is the same at every depth. Under "
  "normed reads and a scale-invariant step the factor is then Q_T^-1/2 exactly. It is not implied by rho_T or any Gram "
  "of the writes, and fails in solvable single-read models. A property of the trained run: supplied, never derived.")
```

Also add to `RUN_DEPTH_COHERENCE`: Σ_l ‖U_l‖² ∝ L, i.e. each depth unit's write norm per unit factor is depth-free, read
at the tuned factor. [L(1 + (L−1)ρ_T)]^-½ needs this, and neither premise states it now. Drop "heuristic" from the
findings line and cite this note. Record Π = λ°·s as the user-side check in findings, not in the engine.

**No-assertion report.** Keep the current bounds, the ρ = 0 and ρ = 1 ratios (α ∈ [½, 1]), and label them in the
`DepthFactor` docstring and the report as resting on the makeup premise. They already list it in `rests_on`. **Do not
report [κ², ½ + κ²].**
- With ρ unasserted, κ² is unknown, and the bracket's union is (0, 3/2): no information.
- It is proved only for rigid, single-read, lazy, box-optimal writes with init writes.
- Its upper edge exceeds 1.

Without the makeup premise the factor is **undetermined**. State that; do not ship a bound.

## Bottom line

The core is right and reproduces:
- Lemma 1, the envelope, the makeup ⇔ purity law in class S;
- the Model I and II closed forms (sign descent exact, Adam ≈ 10 % in level);
- the premise is not a theorem of the gauge plus Grams.

What is wrong:
- The corollary's witness is broken (it gives equal exponents); the conclusion survives on the cone witness.
- The bracket needs init writes.
- The b ↔ purity identity misses 1/e_s.
- "Model I refuted, 5.8 SE" is 2.4 SE.
- The E2 bracket edge −0.70 should be −0.55.
- ρ_T is mean pair cosine, not Gram.
- The L^-0.10 is misattributed.
- The post-hoc "inside bracket" reading would turn an S failure into a pass.

For PR #350: sharpen the premise text, add the per-unit write-norm premise, and keep [½, 1] as the conditional
no-assertion report.
