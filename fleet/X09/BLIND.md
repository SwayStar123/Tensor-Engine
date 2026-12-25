# F200-X09 blind hand derivation (written before any engine output was read)

Convention: effective weight `W = n^-a · w`, `w ~ N(0, n^-2b)`, Adam lr `η·n^-c` (ε negligible). Adam is invariant
under `(a, b, c) → (a+θ, b−θ, c−θ)`, so the comparison uses the gauge-free pair
**I_init = a+b** (effective init std exponent) and **I_upd = a+c** (effective per-entry update exponent).
The table also gives one concrete gauge (multiplier 1 where possible). Rule used: activations Θ(1) entries; an
input-independent matrix contracts like √fan_in (CLT); an Adam update has Θ(lr) entries and, being correlated with
its input, contracts like fan_in (LLN); each layer's update moves its output by Θ(1).

| # | Case | Parameter | init std | multiplier | Adam lr | I_init | I_upd |
|---|------|-----------|----------|------------|---------|--------|-------|
| 1 | tied embedding (one matrix W, V×n, V fixed) | W, read as embedding | n^0 | n^0 | n^0 | 0 | 0 |
| 1 | | W, read as unembedding (same tensor) | n^0 | **n^-1** | n^0 | 1 | 1 |
| 2 | untied, vocab V an axis | embedding E (V×n) | n^0 V^0 | n^0 V^0 | n^0 V^0 | 0, 0 | 0, 0 |
| 2 | | unembedding U (n×V) | n^-1 V^0 | n^0 V^0 | n^-1 V^0 | 1, 0 | 1, 0 |
| 3 | LoRA `W0 + γ·B·A`, rank r an axis | A (r×n), random | n^-1/2 r^0 | 1 | n^-1 r^0 | ½, 0 | 1, 0 |
| 3 | | B (n×r), zero | 0 | γ = r^-1 | n^0 r^0 | — | 0 (n), 1 (r) incl. γ |
| 4 | InfoNCE learned temperature (scalar, cosine similarities) | logit scale s | n^0 | n^0 | n^0 | 0 | 0 |
| 5 | regression head + MSE | W_out (n→k) | n^-1 (or 0) | n^0 | n^-1 | ≥1 | 1 |
| 5 | classification head + CE | W_out (n→k) | n^-1 (or 0) | n^0 | n^-1 | ≥1 | 1 |

## Arguments

1. **Tied.** One tensor has one init and one lr, so the two roles can only differ by multiplier. Embedding read:
   one-hot, fan_in 1 → entries Θ(1), update Θ(lr) → I_init = I_upd = 0. Output read: Δlogit = m_out·n·lr (LLN) → m_out
   = n^-1 relative to the embedding read. Init logits m_out·σ·√n = n^-1/2 → 0 for tokens independent of h, but Θ(1)
   for a token whose own embedding sits in the residual stream (W_v·W_v/n, LLN not CLT). Both gradient paths into W
   are the same order (m_in/n per entry), so Adam's normalisation does not starve either role.
2. **Untied + V.** Embedding: a lookup row has fan_in 1 whatever V is; forward, init, per-step update all V^0. Caveat:
   a row is hit with probability ~B·T/V, which is a data-exposure (batch/duration clock) effect, not a width-type
   exponent. Unembedding: each logit has fan_in n, V independent; backward `Σ_v U_v (p−y)_v` is ℓ1-bounded by 2, so no
   V factor; Adam moves every row by lr regardless of |p_v−y_v| → V^0. (ε must track the gradient scale ~1/V; not asked.)
3. **LoRA.** A·x Θ(1) needs σ_A = n^-1/2. ΔB entries lr_B, correlated with A·x over r coordinates: γ·lr_B·r = 1.
   ΔA·x = lr_A·n = 1. So lr_A = n^-1, γ·lr_B = r^-1 (γ = 1/r, lr_B = 1; this is the Adam answer — rsLoRA's r^-1/2 is
   the SGD answer). lr_B/lr_A = n (LoRA+). Gauge-free for A: I_init = ½, I_upd = 1 in n; r^0.
4. **Temperature.** Scalar, fan_in 1, multiplies a Θ(1) cosine: everything n^0. (If the similarity were an
   un-normalised dot product over a width-d embedding, the 1/d belongs to a fixed multiplier, not to s's lr.)
5. **MSE vs CE.** Same width exponents: Adam is gradient-scale invariant and dL/df is Θ(1) for both anyway. Init must
   be ≤ n^-1: Δh is Θ(1) per entry and aligned with W_out, so W_out·Δh = n·σ. Expected differences only in ε /
   reduction constants, none in init / multiplier / lr width exponents.

Predicted engine disagreements: none in the gauge-free pair, unless the engine puts a V-dependence on case 2 or
treats the tied matrix's two reads differently.
