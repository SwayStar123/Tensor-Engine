# P180 w4-llama-bd-muon (Llama, Muon on hidden matrices + AdamW elsewhere, with B and D): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value, written as a
monomial in n, L, B, D (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init, whose std is
exactly 0). The question has one optimizer recipe (its Table 1): Muon on the seven `blocks.*.mixer.w{q,k,v,o}` and
`blocks.*.mlp.w{1,2,3}` matrices, AdamW on the other five tensors. Every source gives every block index the same value,
so rows use the `blocks.*` wildcard. 12 rows × 8 quantities.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, `m̂ / (√v̂ + ε)`; an ε tracking gradient entries of scale s scales as s. All three
  answers already use it: no conversion.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three keep ηλ·S fixed (total shrinkage), so no convention
  conversion was needed.
- **Muon lr:** multiplies the question's U = 0.2·√max(fan_out, fan_in)·O. All three use this U; every Muon matrix has a fixed
  aspect ratio, so no shape conversion arises.
- **Muon ε column:** the Newton–Schulz normaliser ε in `N / (‖N‖_F + ε)` (Frobenius-norm units), labelled `NS:`.
- **β:** AdamW rows: 1 − β1 and 1 − β2. Muon rows: the 1 − β1 column holds 1 − β of the Nesterov momentum; 1 − β2 is `N/A`
  (no second moment). `1` = fixed.
- **Crossover factor F (used by one answer).** With the question's A = c·σ·D^-1/2 (c fixed), the step signal-to-noise
  ratio is q = A / (σ/√B) = |c| (B/D)^1/2. Write F = (1 + c² B/D)^1/2 = (1 + q²)^1/2: F → 1 for q ≪ 1 (the reference
  side), F → q = |c| B^1/2 D^-1/2 for q ≫ 1. Exact identity from S = D/(32B): q² = q_0² · S_0/S (q_0 the reference value,
  S_0 = 4096), so q ≫ 1 needs S ≪ q_0² S_0.
- `undet.` = undetermined; `cond.` = a value the answer gives only under extra conditions it names.

## Conversion rules

### 1. Residual-branch multiplier 1/L on each branch exit (used by two answers: R1 and R2)

R1 and R2 write `x ← x + L^-1 · mixer(attn_norm(x))` and `x ← x + L^-1 · mlp(mlp_norm(x))`. Each branch output is exactly the
output of one bias-free matrix: `mixer(·) = wo(y)` and `mlp(·) = w2(h)`. So `x + L^-1 · W_B(y) = x + W(y)` with the
canonical matrix W = L^-1 W_B (for W_B = `wo`, `w2`, hyperparameters σ_B, η_B, ε_B, λ_B). The network function is identical:
f_R(θ, W_B) = f_canonical(θ, L^-1 W_B).

- **Gradients.** ∂L/∂W_B = L^-1 ∂L/∂W at every step.
- **Muon.** The momentum is linear in the gradient (M_0 = 0), so M_B = L^-1 M and N_B = L^-1 N exactly. The normalised input
  N_B / (‖N_B‖_F + ε_B) = N / (‖N‖_F + L ε_B), so the Newton–Schulz iterate, O and U = 0.2·√max(fan)·O are identical in both
  gauges when **ε = L ε_B**. Then ΔW = L^-1 ΔW_B = −(L^-1 η_B) U: **η = L^-1 η_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.
- **Init.** σ = L^-1 σ_B.
- **Everything else.** The function, and therefore the whole trajectory, is identical, so every other parameter's gradient
  (the branch interiors `wq`, `wk`, `wv`, `w1`, `w3`, the norm gains, `tok`, `out`) is identical in the two gauges at every
  step; their hyperparameters, Adam ε and Muon normaliser ε included, carry over unchanged. The L^-1 that the multiplier puts
  on the branch-interior gradients in R1's and R2's gauge is, canonically, carried by the trained exit matrix W = L^-1 W_B.
- **Exactness.** Exact through training for Muon (with the ε map above), decoupled decay, and any momentum. It holds because
  the multiplier sits on the output of a single matrix; no other cell needed conversion.

Applied to `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` of R1 and R2: σ n^-1/2 → **n^-1/2 L^-1**; every η
monomial × L^-1; every λ monomial × L; R2's normaliser ε L^-1 B^-1/2 → **B^-1/2**; "irrelevant" and "undetermined" stay as
they are. Both answers note the multiplier leaves the reference model (L = 1) unchanged, so base constants carry over.

### 2. Separate n, L and B, D tables (one answer: R1)

R1 gives (n, L) exponents per tensor and, separately, B, D factors per optimizer that "multiply the AdamW columns"; the
canonical cell is their product. R1's AdamW B, D factors are the closed forms
f_η ∝ (B/D)(D/B + c²)^1/2 = B^1/2 D^-1/2 F, f_ε ∝ (1/B + c²/D)^1/2 = B^-1/2 F, f_λ ∝ (D/B + c²)^-1/2 = B^1/2 D^-1/2 F^-1
(identities checked by expanding each). R1 also lists the two limits as separate rows: q ≪ 1: η B^1/2 D^-1/2, ε B^-1/2,
λ B^1/2 D^-1/2; q ≫ 1: η B D^-1, ε D^-1/2, λ 1. Cells keep the closed form.

### 3. Equivalent notations unified

Exponent tuples over (n, L) or (n, L, B, D) written as monomials; "init to ones", "zero std, gain 1", and an init `1` on a
constant gain → `const Θ(1)`; an init `1` / (0,0) on the randomly initialised embedding → `1` (order-one entries);
"fixed β = 0.95", "fixed" → `1`.

No answer's parameterisation failed to map to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | AdamW η, ε, λ of `tok`, `attn_norm`, `mlp_norm`, `norm`, `out` (15 cells) | closed form with F (η B^1/2 D^-1/2 F, ε B^-1/2 F, λ B^1/2 D^-1/2 F^-1, times the n, L part) | single monomial (F → 1) | single monomial (F → 1) | Substantive: treatment of the signal-to-noise crossover along B, D. The n, L exponents agree in all 15 cells, and R1's q ≪ 1 limit equals R2 and R3 exactly. R1's reason: the noise-dominated reference fixes which side of the crossover the reference is on, not that every feasible (B, D) stays there. R2's reason (for the denominator): for feasible runs (S ≥ 1) at fixed c, (1/B + c²/D) ≍ 1/B. R3 gives no crossover. |
| 2 | Muon η of the seven matrices (7 cells) | n^-1/2 (× L^-1 on `wo`, `w2`) determined; B, D undetermined; cond. B, D: B^1/2 D^-1/2 (net displacement, short-correlated updates, q ≪ 1) or B D^-1 (path length with B, D-independent update entries; also net displacement at q ≫ 1) | whole cell undetermined in the joint limit; cond. n^-1/2 (× L^-1 on `wo`, `w2`) × B^1/2 D^-1/2 (displacement) or × B D^-1 (path length) | whole cell undetermined | Substantive (partial): all three leave the B, D part undetermined, and R1's and R2's conditional values coincide. They differ on the n, L part. R1 gives n^-1/2 under the assumption that the orthogonalised update has an order-one singular value on the trained feature directions, while noting that a fixed number of Newton–Schulz steps on a flat spectrum of growing rank gives a rank-dependent gain. R2 treats that same fixed-iteration gain as making the n part undetermined too, and gives n^-1/2 only under order-one aligned gain. R3 prints no n, L part. Its reason: the B, D response of the momentum-filtered normalised update (mean response and accumulated noise) is not derived. |
| 3 | Muon λ of the seven matrices (7 cells) | n^1/2 (× L on `wo`, `w2`) × undetermined B, D (λ ∝ (B/D)/(η's B, D factor)); cond. B^1/2 D^-1/2 or 1 | whole cell undetermined in the joint limit; cond. n^1/2 (× L) × B^1/2 D^-1/2 or × 1; exact rule λ = (1 − e^{−κ/S})/η | whole cell undetermined | Same structure as #2 (λ follows from η at fixed total shrinkage in R1 and R2). |
| 4 | Muon normaliser ε of the seven matrices (7 cells) | irrelevant (exact polar factor; for finite Newton–Schulz use zero with a guard or keep ε ≪ ‖N‖_F; a fixed positive floor can eventually dominate as L grows) | NS: L^-1 B^-1/2 on `wq`, `wk`, `wv`, `w1`, `w3`, B^-1/2 on `wo`, `w2` (canonical), for the literal iteration, tracking the RMS Frobenius norm of N; irrelevant for an exact polar factor | undetermined (same reason as #2) | Substantive: whether the normaliser ε matters and how it scales. |

Every other cell agrees: every update assignment (all three follow the question's), init, multiplier, both AdamW β
exponents, and the fixed Muon momentum. R2 and R3 agree on every AdamW cell. R1 and R2 agree on every conditional Muon
value.

## AGREE counts (12 parameter rows per quantity: 5 AdamW, 7 Muon)

| table | quantity | AGREE | DIFF | not comparable | n, L exponents alone |
|---|---|---|---|---|---|
| Table 1 | update | 12 | 0 | 0 | — |
| Table 1 | init std σ | 12 | 0 | 0 | 12 agree |
| Table 1 | forward multiplier μ | 12 | 0 | 0 | 12 agree |
| Table 1 | learning rate η | 0 | 12 | 0 | AdamW 5 agree; Muon: R1 states, R2 conditional (equal to R1), R3 none |
| Table 1 | ε (Adam: added to √v̂; Muon: NS normaliser) | 0 | 12 | 0 | AdamW 5 agree; Muon 7 differ (#4) |
| Table 1 | weight decay λ | 0 | 12 | 0 | AdamW 5 agree; Muon as η |
| Table 1 | 1-β1 (Muon rows: 1-β momentum) | 12 | 0 | 0 | 12 agree |
| Table 1 | 1-β2 | 5 | 0 | 7 (N/A, Muon rows) | 5 agree |

## Raw DIFF cells

| parameter | update | quantity | R1 | R2 | R3 |
|---|---|---|---|---|---|
| `tok.weight` | AdamW | η | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `blocks.*.attn_norm.weight` | AdamW | η | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `blocks.*.mlp_norm.weight` | AdamW | η | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `norm.weight` | AdamW | η | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `out.weight` | AdamW | η | n^-1 B^1/2 D^-1/2 F | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 |
| `tok.weight` | AdamW | ε | n^-1 B^-1/2 F | n^-1 B^-1/2 | n^-1 B^-1/2 |
| `blocks.*.attn_norm.weight` | AdamW | ε | n^-1 L^-1 B^-1/2 F | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 |
| `blocks.*.mlp_norm.weight` | AdamW | ε | n^-1 L^-1 B^-1/2 F | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 |
| `norm.weight` | AdamW | ε | n^-1 B^-1/2 F | n^-1 B^-1/2 | n^-1 B^-1/2 |
| `out.weight` | AdamW | ε | B^-1/2 F | B^-1/2 | B^-1/2 |
| `tok.weight` | AdamW | λ | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `blocks.*.attn_norm.weight` | AdamW | λ | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `blocks.*.mlp_norm.weight` | AdamW | λ | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `norm.weight` | AdamW | λ | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 |
| `out.weight` | AdamW | λ | n B^1/2 D^-1/2 F^-1 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 |
| `blocks.*.mixer.wq.weight` | Muon | η | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. |
| `blocks.*.mixer.wk.weight` | Muon | η | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. |
| `blocks.*.mixer.wv.weight` | Muon | η | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. |
| `blocks.*.mixer.wo.weight` | Muon | η | n^-1/2 L^-1 · undet.(B, D) | undet.; cond. n^-1/2 L^-1 B^1/2 D^-1/2 or n^-1/2 L^-1 B D^-1 | undet. |
| `blocks.*.mlp.w1.weight` | Muon | η | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. |
| `blocks.*.mlp.w3.weight` | Muon | η | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. |
| `blocks.*.mlp.w2.weight` | Muon | η | n^-1/2 L^-1 · undet.(B, D) | undet.; cond. n^-1/2 L^-1 B^1/2 D^-1/2 or n^-1/2 L^-1 B D^-1 | undet. |
| `blocks.*.mixer.wq.weight` | Muon | ε | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mixer.wk.weight` | Muon | ε | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mixer.wv.weight` | Muon | ε | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mixer.wo.weight` | Muon | ε | NS: irrelevant | NS: B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mlp.w1.weight` | Muon | ε | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mlp.w3.weight` | Muon | ε | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mlp.w2.weight` | Muon | ε | NS: irrelevant | NS: B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. |
| `blocks.*.mixer.wq.weight` | Muon | λ | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. |
| `blocks.*.mixer.wk.weight` | Muon | λ | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. |
| `blocks.*.mixer.wv.weight` | Muon | λ | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. |
| `blocks.*.mixer.wo.weight` | Muon | λ | n^1/2 L · undet.(B, D) | undet.; cond. n^1/2 L B^1/2 D^-1/2 or n^1/2 L | undet. |
| `blocks.*.mlp.w1.weight` | Muon | λ | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. |
| `blocks.*.mlp.w3.weight` | Muon | λ | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. |
| `blocks.*.mlp.w2.weight` | Muon | λ | n^1/2 L · undet.(B, D) | undet.; cond. n^1/2 L B^1/2 D^-1/2 or n^1/2 L | undet. |

R1's conditional B, D factors for the Muon rows (cells say `undet.(B, D)`): η B^1/2 D^-1/2 (net displacement,
short-correlated updates, drift ∝ q ≪ 1) or B D^-1 (path length with B, D-independent update entries; net displacement with
order-one coherent drift at q ≫ 1); λ correspondingly B^1/2 D^-1/2 or 1.

## Full canonical cell tables (Table 1: Muon on the seven hidden matrices, AdamW elsewhere)

### update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wk.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wv.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mixer.wo.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.w3.weight` | Muon | Muon | Muon | AGREE |
| `blocks.*.mlp.w2.weight` | Muon | Muon | Muon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### init std σ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1/2 | n^-1/2 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1/2 L^-1 | n^-1/2 L^-1 | AGREE |
| `norm.weight` | const Θ(1) | const Θ(1) | const Θ(1) | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

(`out.weight`: R1 and R2 both say the source default, std ∝ n^-1/2, must change to n^-1; R3 gives n^-1. `wo`, `w2`: in the
canonical gauge all three differ from the source default, which has no L factor.)

### forward multiplier μ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.mixer.wq.weight` | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. | DIFF |
| `blocks.*.mixer.wk.weight` | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 · undet.(B, D) | undet.; cond. n^-1/2 L^-1 B^1/2 D^-1/2 or n^-1/2 L^-1 B D^-1 | undet. | DIFF |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.mlp.w1.weight` | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. | DIFF |
| `blocks.*.mlp.w3.weight` | n^-1/2 · undet.(B, D) | undet.; cond. n^-1/2 B^1/2 D^-1/2 or n^-1/2 B D^-1 | undet. | DIFF |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 · undet.(B, D) | undet.; cond. n^-1/2 L^-1 B^1/2 D^-1/2 or n^-1/2 L^-1 B D^-1 | undet. | DIFF |
| `norm.weight` | B^1/2 D^-1/2 F | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `out.weight` | n^-1 B^1/2 D^-1/2 F | n^-1 B^1/2 D^-1/2 | n^-1 B^1/2 D^-1/2 | DIFF |

### ε (AdamW rows: Adam ε added to √v̂; Muon rows: Newton–Schulz normaliser ε)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 B^-1/2 F | n^-1 B^-1/2 | n^-1 B^-1/2 | DIFF |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 B^-1/2 F | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | DIFF |
| `blocks.*.mixer.wq.weight` | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mixer.wk.weight` | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mixer.wv.weight` | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mixer.wo.weight` | NS: irrelevant | NS: B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 B^-1/2 F | n^-1 L^-1 B^-1/2 | n^-1 L^-1 B^-1/2 | DIFF |
| `blocks.*.mlp.w1.weight` | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mlp.w3.weight` | NS: irrelevant | NS: L^-1 B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `blocks.*.mlp.w2.weight` | NS: irrelevant | NS: B^-1/2 (literal iteration; irrelevant for exact polar) | NS: undet. | DIFF |
| `norm.weight` | n^-1 B^-1/2 F | n^-1 B^-1/2 | n^-1 B^-1/2 | DIFF |
| `out.weight` | B^-1/2 F | B^-1/2 | B^-1/2 | DIFF |

### weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.attn_norm.weight` | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.mixer.wq.weight` | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. | DIFF |
| `blocks.*.mixer.wk.weight` | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. | DIFF |
| `blocks.*.mixer.wo.weight` | n^1/2 L · undet.(B, D) | undet.; cond. n^1/2 L B^1/2 D^-1/2 or n^1/2 L | undet. | DIFF |
| `blocks.*.mlp_norm.weight` | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `blocks.*.mlp.w1.weight` | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. | DIFF |
| `blocks.*.mlp.w3.weight` | n^1/2 · undet.(B, D) | undet.; cond. n^1/2 B^1/2 D^-1/2 or n^1/2 | undet. | DIFF |
| `blocks.*.mlp.w2.weight` | n^1/2 L · undet.(B, D) | undet.; cond. n^1/2 L B^1/2 D^-1/2 or n^1/2 L | undet. | DIFF |
| `norm.weight` | B^1/2 D^-1/2 F^-1 | B^1/2 D^-1/2 | B^1/2 D^-1/2 | DIFF |
| `out.weight` | n B^1/2 D^-1/2 F^-1 | n B^1/2 D^-1/2 | n B^1/2 D^-1/2 | DIFF |

### 1-β1 (Muon rows: 1-β of the Nesterov momentum)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wk.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wv.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wo.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w3.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w2.weight` | 1 | 1 | 1 | AGREE |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |

### 1-β2

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.attn_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mixer.wk.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mixer.wv.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mixer.wo.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mlp_norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mlp.w3.weight` | N/A | N/A | N/A | n/c |
| `blocks.*.mlp.w2.weight` | N/A | N/A | N/A | n/c |
| `norm.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
| `out.weight` | B D^-1 | B D^-1 | B D^-1 | AGREE |
