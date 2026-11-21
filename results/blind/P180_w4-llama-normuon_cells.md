# P180 w4-llama-normuon (Llama, NorMuon / AdaMuon on hidden matrices + AdamW elsewhere): canonical cell comparison

Three answers, R1, R2 and R3. Every value is the scaling of a quantity relative to its tuned base value (reference n = 256,
L = 1), written as a monomial in n and L (`1` = no scaling, `0` = zero init, `const Θ(1)` = deterministic order-one init,
whose std is exactly 0). The question has two optimizer recipes: Table 1 = NorMuon on the seven `blocks.*.mixer.w{q,k,v,o}`
and `blocks.*.mlp.w{1,2,3}` matrices, AdamW on the other five tensors; Table 2 = AdaMuon on the same seven, AdamW on the same
five. Every answer gives every block index the same value, so rows use the `blocks.*` wildcard. 12 rows × 8 quantities per
table.

## Canonical gauge and conventions

- **Gauge:** every forward multiplier μ = 1, no residual-branch multiplier: the forward pass exactly as in the source.
- **Adam ε:** the question's convention, `m̂ / (√v̂ + ε)`; an ε tracking gradient entries of scale s scales as s. All three
  answers already use it: no conversion.
- **NorMuon / AdaMuon ε:** the question's one ε, which serves both places: the Newton–Schulz normalisation `X / (‖X‖_F + ε)`
  (X = M for NorMuon, X = sign(M) for AdaMuon) and the second-moment denominator `O / (√V + ε)`. All three answers report
  this single ε: no unit conversion.
- **Weight decay:** decoupled, `W ← (1 − ηλ) W − η U`. All three keep ηλ fixed (λ exponent = −(η exponent)), so no
  convention conversion was needed.
- **Matrix lr:** multiplies the question's U = 0.2·Ô / RMS(Ô) (entry RMS exactly 0.2). All three use this U; no shape
  conversion arises.
- **β:** AdamW rows: 1 − β1 and 1 − β2. Matrix rows: the 1 − β1 column holds 1 − β of the momentum (0.95), the 1 − β2
  column 1 − the second-moment coefficient (0.95). `1` = fixed.
- **update:** the update each answer applies to the row; the question fixes it (NorMuon / AdaMuon on the seven matrices,
  AdamW on the rest).

## Conversion rules

### 1. Residual-branch multiplier 1/L on each branch exit (used by two answers: R2 and R3)

R2 and R3 write `x ← x + L^-1 · mixer(attn_norm(x))` and `x ← x + L^-1 · mlp(mlp_norm(x))`. Each branch output is exactly
the output of one bias-free matrix: `mixer(·) = wo(y)` and `mlp(·) = w2(h)`. So `x + L^-1 · W_B(y) = x + W(y)` with the
canonical matrix W = L^-1 W_B (for W_B = `wo`, `w2`, hyperparameters σ_B, η_B, ε_B, λ_B). The network function is
identical: f_R(θ, W_B) = f_canonical(θ, L^-1 W_B). Both answers note the multiplier is 1 at the reference L = 1.

- **Gradients and momentum.** ∂L/∂W_B = L^-1 ∂L/∂W at every step. Both momenta (EMA M ← βM + (1 − β)G and heavy-ball
  M ← βM + G, M_0 = 0) are linear in G, so M_B = L^-1 M exactly.
- **Init.** σ = L^-1 σ_B.
- **Step and lr.** Given the same O and the same Ô (see the ε rules below), U = 0.2·Ô / RMS(Ô) is identical in both gauges,
  and ΔW = L^-1 ΔW_B = −(L^-1 η_B) U: **η = L^-1 η_B**.
- **Decay.** W_B ← (1 − η_B λ_B) W_B maps to W ← (1 − η_B λ_B) W, so ηλ = η_B λ_B: **λ = L λ_B**.

#### 1a. AdaMuon ε (Table 2): exact, unchanged

sign(M_B) = sign(L^-1 M) = sign(M) for L > 0 (sign(0) = 0 on both sides), so the Newton–Schulz input S / (‖S‖_F + ε), its
output O, the second moment V ← 0.95 V + 0.05 O² and Ô = O / (√V + ε) are identical in both gauges with the same ε:
**ε = ε_B** at both sites. The map is exact through training (with η, λ, σ as above).

#### 1b. NorMuon ε (Table 1): not exactly convertible for `wo`, `w2`

The Newton–Schulz input is M_B / (‖M_B‖_F + ε_B) = M / (‖M‖_F + L ε_B), so its site needs ε = L ε_B. O, and hence
V_i ← 0.95 V_i + 0.05 mean_j O_ij², are then identical, so the second site O / (√V + ε) needs ε = ε_B. The canonical image
of R2's and R3's run is therefore a NorMuon step with two different ε (L ε_B at the Newton–Schulz site, ε_B at √V), which
the question's single ε reproduces only at L = 1 or ε_B = 0. The two `wo` / `w2` ε cells of R2 and R3 are marked
`n/c (§1b)`. Their two-site image of min(n^-1, L^-1): **Newton–Schulz site L·min(n^-1, L^-1) = min(L n^-1, 1); √V site
min(n^-1, L^-1)**. For reference, the scales both answers state for these sites in their gauge (‖M_B‖_F = Θ(L^-1),
√V_i = Θ(n^-1)) map exactly to ‖M‖_F = Θ(1) and √V_i = Θ(n^-1) for `wo`, `w2` in the canonical gauge (‖M‖_F = L ‖M_B‖_F;
V unchanged). No cell is filled from this.

The η, λ and σ maps of `wo`, `w2` stay exact in Table 1 (they do not involve ε).

#### 1c. Everything else

The function, and therefore the whole trajectory, is identical (in Table 1 with the two-site ε of §1b), so every other
parameter's gradient (`wq`, `wk`, `wv`, `w1`, `w3`, the norm gains, `tok`, `out`) is identical in the two gauges at every
step; their hyperparameters, Adam ε and the matrix ε included, carry over unchanged. The L^-1 that the multiplier puts on
the branch-interior gradients in R2's and R3's gauge is, canonically, carried by the trained exit matrix W = L^-1 W_B. None
of the five AdamW tensors is an exit matrix, so no AdamW cell changes.

Applied to `blocks.*.mixer.wo.weight` and `blocks.*.mlp.w2.weight` of R2 and R3: σ n^-1/2 → **n^-1/2 L^-1**; Table 1 η
n^-1 → **n^-1 L^-1**, λ n → **n L**, ε → `n/c (§1b)`; Table 2 η n^-1 → **n^-1 L^-1**, λ n → **n L**, ε n^-1 → **n^-1**.

R1 already uses the canonical gauge (every multiplier 1, no branch multiplier): no conversion.

### 2. Equivalent notations unified

Exponent pairs (a, b) of N^a L^b or r^a L^b with N = r = n/256 written as monomials in n, L (the 256 only fixes the
reference point; exponents are unchanged); the named matrix ε "min(r^-1, L^-1) times its reference value" →
`min(n^-1, L^-1)`; "Ones", "Exactly zero, all ones" and an init `1` on an RMSNorm gain → `const Θ(1)`; an init `1` / (0, 0)
on the randomly initialised embedding → `1` (order-one entries); "keep β at 0.95 / 0.9", "exponents (0, 0)" → `1`.

Every cell except the two of §1b mapped exactly to the canonical gauge.

## DIFF list (classified, not judged)

| # | cells | R1 | R2 | R3 | kind |
|---|---|---|---|---|---|
| 1 | Table 1, `wk` and `wv`: η, ε, λ (6 cells) | η n^-1/2, ε min(n^-1/2, L^-1), λ n^1/2 | η n^-1, ε min(n^-1, L^-1), λ n (as for the other five matrices) | as R2 | Substantive: the NorMuon step size of the two key/value matrices, the only two of the seven whose fan_out is n/4 (n/256 heads × 64); fan_in is n for both. R2 and R3 give all seven matrices one rule. Their reason: U has entry RMS 0.2, so ‖U‖_F = Θ(n), and assuming an updated row keeps an order-one correlation with the relevant input features, (Uz)_i = Θ(n), so η ∝ n^-1; the ε keeps it at most comparable to both site scales (‖M‖_F = Θ(L^-1) before Newton–Schulz, √V_i = Θ(n^-1) after). R1 gives no written per-row reason; its per-parameter update description reads the `wk` and `wv` steps as full rank and the `wq`, `wo`, `w1`, `w2`, `w3` steps as rank one, and its `wk`, `wv` ε has n^-1/2 where the other five have n^-1. In all three λ follows η (ηλ fixed). |
| 2 | Table 2, all seven AdaMuon matrices: η, ε, λ (21 cells) | η n^-1/2 (× L^-1 on `wo`, `w2`), ε n^-1/2, λ n^1/2 (× L on `wo`, `w2`) | η n^-1 (× L^-1 on `wo`, `w2`), ε n^-1, λ n (× L on `wo`, `w2`) | as R2 | Substantive: the size and rank of the Newton–Schulz output of sign(M). R2 and R3: a fixed number of quintic iterations maps each singular value s of the normalised sign matrix by a polynomial with p(s)/s bounded above and away from zero, so ‖O‖_F = Θ(1) although sign(M) has growing rank; O's entry RMS and √V are then Θ(n^-1), so ε ∝ n^-1. Both note that an exact full-rank polar factor of the sign matrix would instead give ‖O‖_F = Θ(√n) and a different calculation. Their η ∝ n^-1 is the same entry-RMS argument as #1, with alignment after the entrywise sign and second-moment steps stated as an assumption. R1: its listed assumptions read the Newton–Schulz output of sign(M) as having order-one singular values in all min(fan_in, fan_out) directions once M holds two or more rank-one terms (a full-rank step); its ε is n^-1/2 and its η n^-1/2 (× L^-1 on `wo`, `w2`). In all three λ follows η (ηλ fixed). |
| 3 | Table 1, `wo` and `w2`: ε (2 cells) | n^-1 | `n/c (§1b)` | `n/c (§1b)` | Convention, not convertible: R2 and R3 set this ε in a gauge with a 1/L multiplier on these matrices' outputs, and NorMuon's shared ε has no exact single-ε image (§1b). R2's and R3's ε for the other five matrices, min(n^-1, L^-1), is the value R1 gives for `wq`, `w1`, `w3`. |

No scope DIFF: all three apply the question's update assignment in both tables (NorMuon / AdaMuon on the seven matrices,
AdamW on the five others). No extraction DIFF: the one malformed row (an extra column in one answer's Table 2 `norm.weight`
row) is resolved by that answer's own explicit correction, which matches its Table 1 row.

Every other cell agrees: every init (`out.weight` n^-1 in all three; `wo`, `w2` n^-1/2 L^-1 after §1), every multiplier,
every AdamW cell of both tables, every Table 1 cell of `wq`, `w1`, `w3`, the Table 1 η, λ and σ of `wo`, `w2`, and every
β. R2 and R3 agree with each other on every cell.

## AGREE counts (12 parameter rows per quantity)

| table | quantity | AGREE | DIFF | not comparable |
|---|---|---|---|---|
| Table 1 (NorMuon + AdamW) | update | 12 | 0 | 0 |
| Table 1 (NorMuon + AdamW) | init std σ | 12 | 0 | 0 |
| Table 1 (NorMuon + AdamW) | forward multiplier μ | 12 | 0 | 0 |
| Table 1 (NorMuon + AdamW) | learning rate η | 10 | 2 | 0 |
| Table 1 (NorMuon + AdamW) | ε (AdamW: added to √v̂; NorMuon: its one ε, both sites) | 8 | 2 | 2 |
| Table 1 (NorMuon + AdamW) | weight decay λ | 10 | 2 | 0 |
| Table 1 (NorMuon + AdamW) | 1-β1 (matrices: 1 − momentum β) | 12 | 0 | 0 |
| Table 1 (NorMuon + AdamW) | 1-β2 (matrices: 1 − second-moment coefficient) | 12 | 0 | 0 |
| Table 2 (AdaMuon + AdamW) | update | 12 | 0 | 0 |
| Table 2 (AdaMuon + AdamW) | init std σ | 12 | 0 | 0 |
| Table 2 (AdaMuon + AdamW) | forward multiplier μ | 12 | 0 | 0 |
| Table 2 (AdaMuon + AdamW) | learning rate η | 5 | 7 | 0 |
| Table 2 (AdaMuon + AdamW) | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | 5 | 7 | 0 |
| Table 2 (AdaMuon + AdamW) | weight decay λ | 5 | 7 | 0 |
| Table 2 (AdaMuon + AdamW) | 1-β1 (matrices: 1 − momentum β) | 12 | 0 | 0 |
| Table 2 (AdaMuon + AdamW) | 1-β2 (matrices: 1 − second-moment coefficient) | 12 | 0 | 0 |

## Raw DIFF cells

| table | parameter | quantity | R1 | R2 | R3 | |
|---|---|---|---|---|---|---|
| 1 | `blocks.*.mixer.wk.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 1 | `blocks.*.mixer.wv.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 1 | `blocks.*.mixer.wk.weight` | ε (AdamW: added to √v̂; NorMuon: its one ε, both sites) | min(n^-1/2, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | DIFF |
| 1 | `blocks.*.mixer.wv.weight` | ε (AdamW: added to √v̂; NorMuon: its one ε, both sites) | min(n^-1/2, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | DIFF |
| 1 | `blocks.*.mixer.wo.weight` | ε (AdamW: added to √v̂; NorMuon: its one ε, both sites) | n^-1 | n/c (§1b) | n/c (§1b) | n/c |
| 1 | `blocks.*.mlp.w2.weight` | ε (AdamW: added to √v̂; NorMuon: its one ε, both sites) | n^-1 | n/c (§1b) | n/c (§1b) | n/c |
| 1 | `blocks.*.mixer.wk.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 1 | `blocks.*.mixer.wv.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mixer.wq.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wk.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wv.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wo.weight` | learning rate η | n^-1/2 L^-1 | n^-1 L^-1 | n^-1 L^-1 | DIFF |
| 2 | `blocks.*.mlp.w1.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mlp.w3.weight` | learning rate η | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mlp.w2.weight` | learning rate η | n^-1/2 L^-1 | n^-1 L^-1 | n^-1 L^-1 | DIFF |
| 2 | `blocks.*.mixer.wq.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wk.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wv.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wo.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mlp.w1.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mlp.w3.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mlp.w2.weight` | ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites) | n^-1/2 | n^-1 | n^-1 | DIFF |
| 2 | `blocks.*.mixer.wq.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mixer.wk.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mixer.wv.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mixer.wo.weight` | weight decay λ | n^1/2 L | n L | n L | DIFF |
| 2 | `blocks.*.mlp.w1.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mlp.w3.weight` | weight decay λ | n^1/2 | n | n | DIFF |
| 2 | `blocks.*.mlp.w2.weight` | weight decay λ | n^1/2 L | n L | n L | DIFF |

## Full canonical cell tables

### Table 1 (NorMuon + AdamW): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mixer.wk.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mixer.wv.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mixer.wo.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mlp.w3.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `blocks.*.mlp.w2.weight` | NorMuon | NorMuon | NorMuon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### Table 1 (NorMuon + AdamW): init std σ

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

### Table 1 (NorMuon + AdamW): forward multiplier μ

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

### Table 1 (NorMuon + AdamW): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w3.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 1 (NorMuon + AdamW): ε (AdamW: added to √v̂; NorMuon: its one ε, both sites)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | min(n^-1, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | AGREE |
| `blocks.*.mixer.wk.weight` | min(n^-1/2, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | DIFF |
| `blocks.*.mixer.wv.weight` | min(n^-1/2, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1 | n/c (§1b) | n/c (§1b) | n/c |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | min(n^-1, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | AGREE |
| `blocks.*.mlp.w3.weight` | min(n^-1, L^-1) | min(n^-1, L^-1) | min(n^-1, L^-1) | AGREE |
| `blocks.*.mlp.w2.weight` | n^-1 | n/c (§1b) | n/c (§1b) | n/c |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 1 (NorMuon + AdamW): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n | n | n | AGREE |
| `blocks.*.mixer.wk.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mixer.wo.weight` | n L | n L | n L | AGREE |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w3.weight` | n | n | n | AGREE |
| `blocks.*.mlp.w2.weight` | n L | n L | n L | AGREE |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 1 (NorMuon + AdamW): 1-β1 (matrices: 1 − momentum β)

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

### Table 1 (NorMuon + AdamW): 1-β2 (matrices: 1 − second-moment coefficient)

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

### Table 2 (AdaMuon + AdamW): update

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.attn_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mixer.wq.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mixer.wk.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mixer.wv.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mixer.wo.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mlp_norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `blocks.*.mlp.w1.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mlp.w3.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `blocks.*.mlp.w2.weight` | AdaMuon | AdaMuon | AdaMuon | AGREE |
| `norm.weight` | AdamW | AdamW | AdamW | AGREE |
| `out.weight` | AdamW | AdamW | AdamW | AGREE |

### Table 2 (AdaMuon + AdamW): init std σ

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

### Table 2 (AdaMuon + AdamW): forward multiplier μ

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

### Table 2 (AdaMuon + AdamW): learning rate η

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1/2 L^-1 | n^-1 L^-1 | n^-1 L^-1 | DIFF |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp.w2.weight` | n^-1/2 L^-1 | n^-1 L^-1 | n^-1 L^-1 | DIFF |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n^-1 | n^-1 | n^-1 | AGREE |

### Table 2 (AdaMuon + AdamW): ε (AdamW: added to √v̂; AdaMuon: its one ε, both sites)

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `blocks.*.attn_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wk.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wv.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mixer.wo.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp_norm.weight` | n^-1 L^-1 | n^-1 L^-1 | n^-1 L^-1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp.w3.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `blocks.*.mlp.w2.weight` | n^-1/2 | n^-1 | n^-1 | DIFF |
| `norm.weight` | n^-1 | n^-1 | n^-1 | AGREE |
| `out.weight` | 1 | 1 | 1 | AGREE |

### Table 2 (AdaMuon + AdamW): weight decay λ

| parameter | R1 | R2 | R3 | |
|---|---|---|---|---|
| `tok.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.attn_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mixer.wq.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mixer.wk.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mixer.wv.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mixer.wo.weight` | n^1/2 L | n L | n L | DIFF |
| `blocks.*.mlp_norm.weight` | 1 | 1 | 1 | AGREE |
| `blocks.*.mlp.w1.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mlp.w3.weight` | n^1/2 | n | n | DIFF |
| `blocks.*.mlp.w2.weight` | n^1/2 L | n L | n L | DIFF |
| `norm.weight` | 1 | 1 | 1 | AGREE |
| `out.weight` | n | n | n | AGREE |

### Table 2 (AdaMuon + AdamW): 1-β1 (matrices: 1 − momentum β)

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

### Table 2 (AdaMuon + AdamW): 1-β2 (matrices: 1 − second-moment coefficient)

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

