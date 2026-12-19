# Blind prediction — pre-LN ViT with Lion

**Step 1, before opening implementation, graph builders, tests or derivations.**
I used the problem, CLAUDE.md and the local paper transcriptions cited below. This is a conditional scaling argument, not a transfer theorem or a fit.

## Model and limit

* A fixed number S > 1 of fixed-size dense patches of dimension P, not a growing image or a wider patch, with nonzero O(1) RMS. A shared linear map P → n, optionally an additive positional table and/or learned class token. L distinct blocks, each
  `y = x + r Attn(LN_a(x)); x' = y + r W₂ GELU(W₁ LN_m(y))`.
  Attn = separate Q, K, V projections, full row-softmax of the per-head dot products times a score multiplier, mixing V across positions, concatenation and an O projection. MLP expansion fixed; H heads of size d, Hd ∝ n. Final LN then a fixed token selection or fixed mean and an untied linear map to C fixed classes. No other width/depth factors in the loss. A per-token readout on a fixed sequence is equivalent for these exponents. LN has per-channel gain and optionally shift. All linear maps can be bias-free; I give the bias rules separately. No dropout scaling, tying between layers, gates, extra norms or trainable temperatures.
* Primary width path: d fixed, H ∝ n. Also give H fixed, d ∝ n (in general write d ∝ n^ρ). Fixed S, P, C, batch, training steps, Lion memories and shape ratios. Vary n and L separately; no special n:L relation, no simultaneous-limit theorem. Generic distinct tokens, nonconstant value vectors across tokens, nondegenerate classifier error, fixed-size pooling with nonvanishing RMS, bounded activation moments, nonzero LN denominator. No exact gradient cancellations except those noted below.
* **Notation/gauge:** `(p,q)` means multiply by `(n/n₀)^p (L/L₀)^q`, not by its reciprocal. Init is **stored std**, not variance. Write effective weights as Aθ, stored std B and LR η (abc notation A = n^−a, B = n^−b, η = n^−c, analogously for L). Choose the TP V Table 8-style gauge: fan-in std in the hidden matrices, constant stored readout std and explicit inverse-width readout, no depth powers absorbed into parameters. Input and hidden A = 1. No learned scalar factor is implied by A. r = L^−α is separate, once per residual addition, not once per matrix. I use α = 1/2 for a non-vanishing random residual stream contribution, and also predict α = 1 and every fixed α in [1/2,1]. For fixed depth just ignore the second coordinate.
* Matrix initialization is centered independent across entries and distinct draws, independent of upstream features, e.g. Gaussian; in particular independent Q and K, and no zero init of Q or classifier. LN scale = 1, shifts/biases normally zero; those exact constants have zero random std, not a nonzero power law. A listed exponent 0 for such an init means no rescaling of its base init, equivalently a width/depth-independent scale if randomized. Optional position and class vectors use O(1) independent entries. No systematic nonzero-mean addition across residuals at init.

## Power counting

1. **Forward.** In a row with fan-in F and order-one inputs, conditional init variance is (AB)² times the input squared norm, hence RMS ∼ AB√F. Set AB ∼ F^−1/2 for a hidden feature. F = P is fixed for patches and F ∝ n for Q/K/V/O and both MLP matrices. GELU preserves order-one RMS at nondegenerate inputs. LN centers and rescales by order-one numbers; an individual affine gain/shift has no fan-in sum. Fixed-token averaging and the softmax value mixture have no growing contraction. Centered fresh O and W₂ give conditionally centered residual increments with order-one variance before r. The accumulated random variance scales like Lr², bounded for α ≥ 1/2. For α > 1/2 this noise vanishes with depth; the initial patch stream remains order one. I assume well-conditioned propagation on the relevant directions (skip paths, order-one RMS block Jacobian action, no cumulative amplification beyond the stated depth counting).
2. **Readout and scores.** At init the raw stored classifier dot product has RMS ∼ √n. On a correlated feature after learning it can be ∼ n. Use the maximal scale keeping even the coherent read bounded with order-one stored entries: A ∼ 1/n. Logits can start at n^−1/2; the target is bounded logits, not nonzero limiting logit variance at init. This also seeds feature gradients at order 1/n per coordinate for fixed-class order-one loss derivatives. Similarly independent q,k give per-head dot RMS √d at init but allow order-d correlation after learning: choose 1/d, i.e. (−ρ,0), up to a base constant. For fixed d even 1/√d differs only by a constant. For growing d rely on nondegenerate *differences* of learned scores (not a softmax-invisible common shift); e.g. a signed q update can correlate with a key contrast. Neither this nor the classifier scaling follows from init alone.
3. **Lion.** With m initially zero, c = β₁m + (1−β₁)g, θ ← θ − η(sign(c) + λθ), m ← β₂m + (1−β₂)g. No denominator, no optimizer ε; LN's numerical ε can stay fixed and is unrelated. Multiplying the gradient history by a common positive scale multiplies the momentum by that scale but leaves the step direction unchanged. Assume active coordinates have a nonvanishing fraction of nonzero signs and useful correlations survive momentum, token/batch summation and training. Gradients need not have unit RMS. In particular neither the 1/n upstream gradient nor r warrants an inverse-gradient LR correction.
4. **Alignment and maximality.** For one example and a single affine use, gᵢⱼ = Aδᵢxⱼ. Then the signed first update contracts against the same x as sign(δᵢ) Σⱼ|xⱼ|, of order F, not √F. For shared uses and later steps assume the analogous nonzero limiting signed overlap on relevant inputs, not independence of updates and features. Assume order-one sensitivity through GELU, LN and attention in the moving directions; no unmodeled coherent amplification by downstream weights. In particular Q/K movements of RMS u can change a normalized score by O(u) via (Δq·k + q·Δk)/d, with that order attained under alignment (or generic fixed d); V, O and MLP also preserve the local order. Terms quadratic in u do not increase the power for u ≤ O(1).
   
   Use a local output-change target t = 1 outside the stack. Inside, assume the learned changes have a coherent component across L blocks (shared loss/backward signal, not a second init random walk); require r t ∼ 1/L per residual contribution. Thus t = L^(α−1), bounded for α ≤ 1. This is a per-block feature movement criterion; not a claim that every possible parameter separately moves the scalar loss by a nonzero limit. Order-one signed steps give
   **A η F ∼ t** for a matrix. For a table lookup, additive vector, individual gain or shift use F = 1. Thus the patch map has η ∼ 1; each hidden matrix η ∼ t/n; pre-LN affine parameters η ∼ t; the final LN η ∼ 1 since it is outside the repeated branch. The classifier has A F ∼ 1, hence η ∼ 1. Changes in any one layer cannot be enlarged in powers while preserving these local targets under the assumed alignment.
5. **Decoupled decay.** Report λ *inside* the LR in the Lion equation. My criterion is parity of the local **feature** change, not entrywise equality to the sign vector: decay moves an order-one affine contribution z by −ηλz. Require ηλ ∼ t. For the classifier use its learned scale, not its smaller initial noise. Thus λ ∼ n for hidden matrices (no depth power), ∼ 1 for the other groups in this gauge. E.g. matching individual hidden entries at init instead would give λ ∼ √n and a feature decay smaller than the aligned change by √n. Fixing fractional shrinkage over training instead would add L^(1−α) inside blocks. Those are different criteria. This is a scaling for a *nonzero* decay if applied, not an instruction to regularize norms or biases. For zero-initialized offsets the order-one reference is the affine feature scale: decay is zero initially and can remain subleading when t → 0. No unique λ follows from balancing a literal zero. With base λ = 0 there is no measurable exponent.

## Predictions by parameter

Let Z = (0,0), s = α−1 (= −1/2 or 0 at the endpoints). Forward A excludes residual and score operators. WD is λ, not ηλ.

| Group (every copy) | Init std B | Forward A | Lion η | Optimizer ε | WD λ if used |
|---|---:|---:|---:|---:|---:|
| patch projection | Z | Z | Z | — | Z |
| patch bias; position table; class token if present | Z | Z | Z | — | Z |
| pre-attention LN gain/shift | Z | Z | (0,s) | — | Z |
| Q matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| K matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| V matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| O matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| pre-MLP LN gain/shift | Z | Z | (0,s) | — | Z |
| MLP up matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| MLP down matrix | (−1/2,0) | Z | (−1,s) | — | (1,0) |
| Q/V/O and MLP biases if present | Z | Z | (0,s) | — | Z |
| final LN gain/shift | Z | Z | Z | — | Z |
| classifier matrix | Z | (−1,0) | Z | — | Z |
| optional classifier bias added **after** scaling | Z | Z | Z | — | Z |

* Ordinary shared key bias (no position-dependent transformation of k) adds the same score shift across each softmax row: exact null direction. Omit it; no identified data LR or decay for that bias. Fused QKV has the same matrix powers; its K-bias slice, if any, is still null.
* Both residual operators: (0,−α). Score factor on raw q·k: (−ρ,0). All other fixed multipliers: Z. A fixed-depth nonrepeated first or last norm has the final-LN row.
* **Gauge check.** For any positive scale h, set A' = hA, θ' = θ/h, B' = B/h, η' = η/h, λ' = hλ. Since g' = hg and the sign is unchanged, this preserves the effective trajectory including shrinkage. Compare AB, Aη, ηλ. E.g. with no readout multiplier the classifier row instead has B and η both (−1,0), A = Z, λ = (1,0). If using a shared multiplier on a bias as well, transform that row too. This is not a physical disagreement.

## Local sources checked (relative to /home/user/Tensor-Engine/docs/papers)

* `lion.md` §§1, 4.1 (Chen et al., release.tex 1121–36, also 247–54, 552): update order, decoupled λ, sign and lack of ε. No Lion scaling theorem assumed.
* `tp5.md` Def. 4.1 (519–523), §3 (2336, 2380, 2441–49), §4 Table 8 (1033–61), App. B (1124–1204), scaling-equivalence lemma (2470–88): coordinate stability vs bounded outputs, CLT/LLN, attention and the width gauge. The Lion and λ transformation here follows directly from its equation, not an attribution of a Lion rule to TP V.
* `tp6.md` §4 (main.tex 145–58, 170, 528–49) for random init vs correlated depth counting; `completep.md` §§3, 4.1, 4.3, 6 (main 168–243, app 51–82, 109–184) for the pre-LN residual family and feature-scale SignGD decay argument. The latter table's final-LN LR and its app 135–137 differ for α ≠ 1; I use the outside-stack argument. I do not import AdamW ε, nor assert a theorem for multistage Lion blocks.
* `multihead_limits.md` §§1–2.1 (N:195–224): separate head-count vs head-width limits and fixed-position pooling as architecture context.
