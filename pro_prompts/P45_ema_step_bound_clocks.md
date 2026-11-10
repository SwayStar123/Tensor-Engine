# Uniform step bounds for Adam-type numerators along moving β clocks, and AdEMAMix's slow EMA

Please give complete proofs or explicit counterexamples. Label each part PROVED, REFUTED (with the counterexample), or
OPEN (with what you could show). State every extra hypothesis you need. Constants must be explicit.

## Setting

One coordinate of a parameter receives gradients g_0, g_1, … ∈ ℝ (an arbitrary real sequence: no distributional
assumption anywhere in this problem). For 0 ≤ β1 < 1, 0 < β2 < 1, ε ≥ 0 and t ≥ 1 (zero-initialised EMAs, bias
corrected, as executed by PyTorch's Adam and by the repository's `Rules.Actions.adamDir`):

  m_t = (1 − β1) Σ_{k<t} β1^{t−1−k} g_k,  v_t = (1 − β2) Σ_{k<t} β2^{t−1−k} g_k²,
  a_t = (m_t/(1 − β1^t)) / (√(v_t/(1 − β2^t)) + ε)   (x/0 := 0).

Write m_t/(1 − β1^t) = Σ_k w_k g_k and v_t/(1 − β2^t) = Σ_k u_k g_k² and define

  S_t(β1, β2) = (Σ_{k<t} w_k²/u_k)^{1/2},  so S_t² = ((1 − β1)²(1 − β2^t)) / ((1 − β1^t)²(1 − β2)) · Σ_{j<t} (β1²/β2)^j.

**Clocks.** In the engine, training duration and batch size move the betas: 1 − β = h → 0 with a declared memory class.
Write 1 − β1 = h and 1 − β2 = κh with κ > 0 (κ = 1 is β1 = β2; κ fixed while h → 0 is "b2 moves with the duration
rules and b1 differs from it").

**AdEMAMix** (arXiv 2409.03137, transcribed in the repository's docs/papers/ademamix.md, anchors into the paper's
main.tex): the step is (m̂_1 + α m_2)/(√v̂ + ε) with the slow EMA m_2^{(t)} = β3 m_2^{(t−1)} + (1 − β3) g^{(t)}
**without** bias correction [L:299, L:306]; m̂_1, v̂ as in Adam [L:298, L:300]. Defaults: β1 = 0.9, β2 = 0.999,
β3 = 0.9999 [L:304], α ∈ [4, 10] (code default α = 5) [L:304, L:533-539]; schedulers α(t) = min(tα/T_α, α) and
β3(t) = min(exp(ln β_start ln β3 / ((1 − t/T_β3) ln β3 + (t/T_β3) ln β_start)), β3) with β_start = β1 and
T_α = T_β3 = T, the total number of iterations [L:309-312]. The engine models the slow EMA on the first-moment clock:
1 − β3 = (1 − β1)/μ with memory μ ≥ 1 (the paper's defaults are μ = 1000).

## Given results (you may use them)

- **Fixed-t Cauchy–Schwarz bound (Lean, claim `adam_direction_bound` (b)).** |a_t| ≤ S_t for every t ≥ 1, every
  sequence and ε ≥ 0, with no relation between the betas.
- **Equal betas (Lean, `adam_direction_bound` (c)).** β1 = β2 gives S_t = 1 for every t.
- **Uniform ℓ1 bound (Lean, `adam_direction_bound` (a)).** For β1² < β2: |a_t| ≤ (1 − β1)/((1 − β1/√β2)√(1 − β2)) for all
  t. Along a clock this constant grows like h^{−1/2} (2/√h at β1 = β2), so it is not a duration-uniform bound.
- **Hand calculation (not proved).** S_t → 1/√(κ(2 − κ)) as t → ∞ and then h → 0, for 1 − β2 = κ(1 − β1).

## Questions

1. **Exactness.** Prove sup over sequences of |a_t| at ε = 0 equals S_t, attained by g_k ∝ (β1/β2)^{t−1−k}, and that
   for ε > 0 the supremum is S_t as well (approached by scaling the sequence up). So S_t is the exact constant.

2. **Uniform bound along clocks (theorem C0).** Let 0 < κ_− ≤ κ_+ < 2 and h_0 > 0 with κ_+ h_0 < 1. Prove

     sup { S_t(1 − h, 1 − κh) : t ≥ 1, h ∈ (0, h_0], κ ∈ [κ_−, κ_+] } ≤ B(κ_−, κ_+, h_0) < ∞,

   with B explicit, and compute lim_{h→0} sup_{t≥1} S_t(1 − h, 1 − κh) (is the supremum over t attained as t → ∞, or at
   an intermediate t ~ c/h? Give the limit profile of S_{⌊τ/h⌋} as a function of τ). Show both ends are sharp:
   κ ≥ 2 gives sup_t S_t = ∞ for every small h; κ → 0 gives B ~ κ^{−1/2}.

3. **Time-varying betas.** For schedules β1,t, β2,t (each step uses the current betas in its EMA update and bias
   corrections by the products Π(β)), write the exact Cauchy–Schwarz constant S_t and give a sufficient condition for a
   bound uniform in t and in the clock (for example (1 − β1,t)² ≤ C(1 − β2,t)(1 − β1,t²/β2,t) with slowly varying
   betas; find the right condition). Cover warmups of β2 and β1 that move monotonically to their targets.

4. **AdEMAMix's slow moment.** (a) Prove the exact constant of the slow term: at ε = 0, sup over sequences of
   α|m_2^{(t)}|/√v̂_t = α S^{(3)}_t with S^{(3)}_t² = (1 − β3)²(1 − β2^t)/(1 − β2) · Σ_{j<t} (β3²/β2)^j, and of the whole
   numerator, sup |(m̂_1 + α m_2)/√v̂| = (Σ_k (w_k + α w^{(3)}_k)²/u_k)^{1/2}.
   (b) On the engine's clocks 1 − β3 = h/μ, 1 − β2 = κh: prove sup_t S^{(3)}_t is bounded uniformly in small h iff
   μκ < 2, with limit 1/√(μκ(2 − μκ)) (or the correct value). At the paper's defaults, μκ = 1000 · 0.01 = 10 and
   β3² = 0.99980001 > β2 = 0.999: confirm that sup_t S^{(3)}_t = ∞ there, and give the gradient sequence (it decays
   geometrically into the past) that makes α|m_2|/√v̂ exceed any bound at ε = 0, and the bound α|m_2|/ε with ε > 0.
   (c) With the paper's schedulers (α(t), β3(t) ramped over T_α = T_β3 = T, β_start = β1), is
   sup_{t≤T} α(t)|m_2^{(t)}|/√v̂_t bounded uniformly in T at the default betas? Decide (research; OPEN acceptable).

## What it discharges

- **Engine assumptions:** `MOVING_BETA_STEP_BOUND` ("moving-beta step bound", `tensor_engine/assumptions.py`: today
  proved only for b1 = b2) becomes proved for 1 − β2 = κ(1 − β1) with κ in a compact subset of (0, 2), and refuted
  outside it (the engine then refuses the configuration instead of stating it); `ADEMAMIX_SLOW_BOUND` ("ademamix
  slow-moment bound", `tensor_engine/filter_transforms.py`) becomes proved for μκ < 2 and refused for μκ ≥ 2, which
  includes the paper's defaults (a latent error the triage found: it is stated today where it is false).
- **Shipped rule / claim tied:** `adam_direction_bound` (read by `adam_actions`, `lion_actions`, `sgd_actions`) and
  `adam_step_bound` (the exponent-0 reading of Adam-family steps along the duration and batch axes, `sde.schedule`);
  the `AdEMAMix` transform's degree-0 entries.
- **Reach:** reach-0 families today (they are stated by the sde schedules and the AdEMAMix transform, outside the
  measured golden models), but every duration- and batch-transfer rule for an Adam-family optimizer with β1 ≠ β2 rests
  on the moving-beta bound.
