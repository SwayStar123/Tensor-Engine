# P310-wE-lora-muon canonical cell comparison

Table 1 compares the three answers on the question’s adapter-only Muon fine-tuning. AdamW is used to create the pretrained checkpoint. The question requests eight adapter roles and no frozen-base rows. `h.*` represents every block index. The reference sizes are \((n,L,r)=(64,1,8)\).

## Canonical gauge and conventions

- Each parameter has \(\mu=1\), with unit gain on both residual branches. The checkpoint enters the canonical forward as stored.
- The axes are \(n\), \(L\), and \(r\), in that order where all occur. Omitted axes have exponent zero. `1` denotes no scaling, `0` denotes exact zero initialization, `const Θ(1)` denotes deterministic order-one initialization, and `N/A` denotes an inapplicable quantity. Monomials give exact powers up to size-independent prefactors. Both terms of each `min` or `max` are retained.
- `NS:` denotes \(\epsilon\) in \(N/(\|N\|_F+\epsilon)\), where \(N=G+\beta M\) uses the updated momentum. In AdamW pretraining, \(\epsilon\) is added to \(\sqrt{\hat v}\) and has gradient units.
- Decay is decoupled, \(W\leftarrow(1-\eta\lambda)W-\eta U\). The reported \(\lambda\) formulas preserve reference shrinkage per step. R1 and R3 also say the feature-update criterion alone leaves \(\lambda\) undetermined.
- For Muon, \(U=0.2\sqrt{\max(\mathrm{fan}_{\mathrm{out}},\mathrm{fan}_{\mathrm{in}})}\,O\) uses the adapter’s own fans and the specified fixed Newton–Schulz iterations for \(O\). The `1−β1` column records the scaling of \(1-\beta\) for Muon’s one momentum coefficient, fixed at \(0.95\). The `1−β2` column records whether a second coefficient applies.

## Conversion rules

### Whole residual branch gain

R1 and R3 use \(s=L^{-1}\) immediately before each skip addition in both pretraining and fine-tuning. At either branch exit (`c_proj`, `c_out`), let \(W_s,b_s\) be the base projection’s weight and bias and let \(A_s,B_s\) be its adapters. With exit input \(z\), set \(W=sW_s\), \(b=sb_s\), \(B=sB_s\), and \(A=A_s\). Then

\[
s\big(W_s z+b_s+B_s(A_s z)\big)=Wz+b+B(Az).
\]

The skip input is the same on both sides. All parameters outside these exit weights, biases, and B matrices keep their coordinates. The identity holds for every input at every block, so the full forward and loss agree. For each mapped parameter \(P=sP_s\) the chain rule gives \(G_s=sG\). Gradients and optimizer states on the unchanged parameters agree by induction through the steps.

- **Pretraining with AdamW.** Begin with the scaled exit initializations (including scaled bias values) and corresponding initial optimizer states. The mapped moments obey \(\hat m_s=s\hat m\) and \(\hat v_s=s^2\hat v\), with the same betas and bias correction. Thus \(\hat m_s/(\sqrt{\hat v_s}+\epsilon_s)=\hat m/(\sqrt{\hat v}+\epsilon_s/s)\). Use \(\eta=s\eta_s\), \(\epsilon=\epsilon_s/s\), and \(\lambda=\lambda_s/s\). The gradient step then maps under \(P=sP_s\), and \(\eta\lambda=\eta_s\lambda_s\) gives the same shrinkage. This applies to all three mapped exit tensors if trained, including the bias. All other initializations and hyperparameters, including Adam’s \(\epsilon\), carry over.
- **Freeze and reset.** Freeze the resulting canonical base, including its mapped exit weights and biases. Reset the adapters at fine-tuning as specified. Exit A has the same reset distribution, and multiplying exit B’s reset zero by \(s\) gives zero. The two paired checkpoints give the same function at reset and thereafter under the mapped updates. This map starts from pretraining. If the numeric checkpoint is instead held fixed across the two forwards, a B-only rescaling with \(B=0\) leaves \(Wz+b\) where the scaled forward has \(s(Wz+b)\). Those fixed-checkpoint forwards differ wherever \(s\ne 1\) and the exit contributes a nonzero value.
- **Fine-tuning with Muon.** On exit B, the momentum and Nesterov direction satisfy \(M_s=sM\), \(N_s=sN\). Hence \(N_s/(\|N_s\|_F+\epsilon_s)=N/(\|N\|_F+\epsilon_s/s)\) exactly. Every Newton–Schulz iterate agrees, as does the shape prefactor. Use \(\eta=s\eta_s\), \(\epsilon=\epsilon_s/s\), and \(\lambda=\lambda_s/s\), with the same momentum. These choices map both the gradient update and the decay. Exit B initialization scales by \(s\) and stays zero. Every other adapter’s gradient, momentum, and hyperparameters carry over, including its NS \(\epsilon\).

In the adapter table this multiplies only the `c_proj.B.weight` and `c_out.B.weight` rates by `L^-1` and their NS \(\epsilon\) and decay by `L`. The \(\epsilon\) rule also applies to conditional formulas for those rows. A value that was gradient-dependent remains gradient-dependent in the mapped gradient units.

### Shape, normalizer, and notation

All three answers use the question’s Muon update on every adapter. For A, \(\max(\mathrm{fan}_{\mathrm{out}},\mathrm{fan}_{\mathrm{in}})=d_{\rm in}\) since \(r<n\). For B it is \(d_{\rm out}\). The exact pairs \((d_{\rm in},d_{\rm out})\) are \((n,3n)\), \((n,n)\), \((n,4n)\), and \((4n,n)\) for `c_attn`, `c_proj`, `c_fc`, and `c_out`, respectively. Each shape factor has scaling `n^1/2` and each is already included in the update that \(\eta\) multiplies. All reported adapter \(\epsilon\) values use Frobenius-norm units. The conversion above is a gradient rescaling within the same convention.

Exponent triples are rendered as monomials. R1’s table uses \(k\) for the effective number of active singular directions and \(g_A,g_B\) for the Newton–Schulz gains there. Those factors are retained because the table leaves their size dependence conditional. The canonical β2 entries are `N/A` because the Muon update has one momentum coefficient. This includes the rows with a raw `1` in the second-beta slot.

## DIFF list

| Cells | Class | Difference |
|---|---|---|
| Whole-branch gain before skip addition | Convention | R1 and R3 use `L^-1` on the branch, including the frozen projection and its bias. R2 uses unit gain. The paired pretraining and fine-tuning map above resolves the gauge difference. |
| A initialization (4) | Substantive | R1 and R3 report `n^-1/2` for order-one initial \(Ax\) on independent order-one inputs. R2 reports `n^-1` and conditions its initial A reading on coherent action on input changes. R3 additionally gives `n^-1 r^1/2` in the prose for a uniform bound over input directions, with vanishing first B feature change as \(r/n\to0\). The primary table supplies the scored initialization. |
| η (8) | Substantive | R1 targets a local update on active batch directions and keeps \(k\) and the Newton–Schulz gains where they enter. R2 gives minima and conditions the rates on comparable active singular values, sufficiently large gains after Newton–Schulz, and sufficient overlap with inputs. It assumes full gradient rank in its scaling calculation and leaves maximality unchecked for A. R3 calibrates the largest possible local RMS change under an order-one top output singular value, with separate rates for a realized batch. |
| NS ε (8) | Substantive | R1 gives an early reference floor, on B’s first update and A’s first active update. R2 gives definite formulas conditional on its gradient assumptions. R3 leaves the general floor dependent on the gradient and momentum, with conditional early-step scales below. For B, R1’s reference scale and R3’s conditional scale with source A initialization have `n^-1/2`, while R2 has `n^-1`. Their depth powers agree after conversion. For A, the common monomial `n^1/2 L^-1 r^-1/2` carries a factor `k^1/2` in R1 and an error-overlap factor in R3’s conditional scale. |
| λ (8) | Substantive, inherited from η | All three use reciprocal rates to preserve reference shrinkage. The disagreement in η gives the corresponding disagreement in λ. |
| Apparent second β (8 raw entries) | Extraction | R2 prints `1` in this slot. R1 and R3 only supply a fixed Muon momentum, and the stated Muon updates have no second moment. The canonical slot is `N/A` for all three. |

- **R1’s LR conditions.** The local A rate uses the active rank \(k\). For \(k=r\) and ideal polar gains it has width scaling `n^-1` and no rank power. R1 also gives examples with smaller Newton–Schulz gains. It leaves a full-run guarantee undetermined, citing possible amplification when trained adapters align across layers.
- **R3’s batch LR conditions.** With \(m=256\), the supplementary rates are \(\sqrt{rm}/(0.2\sqrt{d_{\rm in}}\,\|O_A X\|_F)\) and \(\sqrt{d_{\rm out}m}/(0.2\sqrt{d_{\rm out}}\,\|O_B H\|_F)\), where \(X\) collects the token inputs and \(H=AX\). For A, R3 gives \(\sqrt{m}/d_{\rm in}\) when \(X^\top X\asymp d_{\rm in} I_m\) and the first active gradient has rank \(r\). It gives \(\sqrt{r}/d_{\rm in}\) when the inputs occupy at most \(r\) directions and the gradient covers them. The supplementary B rate acquires `L^-1` at the two exits under the map. R3 leaves a full-run guarantee dependent on realized alignment.
- **R3’s conditional ε.** With source A initialization, R3 gives raw `NS: n^-1/2 L^-1 r^1/2` for the first B step given its gradient and token-direction assumptions. Its uniform-direction A initialization gives raw `NS: n^-1 L^-1 r`. The canonical `c_proj.B.weight` and `c_out.B.weight` forms are `NS: n^-1/2 r^1/2` and `NS: n^-1 r`, respectively. At A’s first active step the conditional scale remains `NS: n^1/2 L^-1 r^-1/2` times the fraction of the current error Frobenius norm captured by the learned B column space. The monomial alone assumes that fraction is order one. The table retains the primary gradient-dependent entries. R1 also leaves the run-wide floor undetermined. Both R1 and R3 discuss A’s exact zero first-step gradient, with positive ε or a zero-gradient guard needed to handle the zero direction.
- **Rank range.** R1 and R3 flag that the stated `r < 256` bound prevents a literal unbounded rank limit. Their conditional powers are recorded as given.
- **Scope check.** All eight adapter roles are on the question’s Muon update in all three answers. The frozen base has no active fine-tuning update. There is no scope DIFF in the per-parameter update assignment.

## AGREE counts

Each quantity has eight wildcard parameter rows. `AGREE` includes structural agreement on `N/A`. `DIFF` compares the reported expressions and their conditions. Conditional coincidences are described in the DIFF list. The whole-branch gain is audited above, outside the per-tensor counts.

| Table | Quantity | AGREE | DIFF | n/c |
| --- | --- | --- | --- | --- |
| 1 · Muon | update | 8 | 0 | 0 |
| 1 · Muon | init σ | 4 | 4 | 0 |
| 1 · Muon | μ | 8 | 0 | 0 |
| 1 · Muon | η | 0 | 8 | 0 |
| 1 · Muon | ε | 0 | 8 | 0 |
| 1 · Muon | λ | 0 | 8 | 0 |
| 1 · Muon | 1−β1 | 8 | 0 | 0 |
| 1 · Muon | 1−β2 | 8 | 0 | 0 |
| Total |  | 36 | 28 | 0 |

## Raw DIFF cells

Values below retain the source gauge, with common notation. This includes resolved convention and extraction differences. `N/A` in the raw `1−β2` slot means the answer supplied no second Muon coefficient.

| Parameter or branch | Quantity | R1 | R2 | R3 |
| --- | --- | --- | --- | --- |
| Attention and MLP branches before skip addition | Branch gain | L^-1 | 1 | L^-1 |
| `h.*.c_attn.A.weight` | init σ | n^-1/2 | n^-1 | n^-1/2 |
| `h.*.c_attn.A.weight` | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 |
| `h.*.c_attn.A.weight` | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) |
| `h.*.c_attn.A.weight` | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 |
| `h.*.c_attn.A.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_attn.B.weight` | η | r^-1/2 / g_B | min(n^1/2 r^-1, r^-1/2) | r^-1/2 |
| `h.*.c_attn.B.weight` | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 L^-1 r^1/2 | NS: undetermined (depends on N) |
| `h.*.c_attn.B.weight` | λ | r^1/2 g_B | max(r^1/2, n^-1/2 r) | r^1/2 |
| `h.*.c_attn.B.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_proj.A.weight` | init σ | n^-1/2 | n^-1 | n^-1/2 |
| `h.*.c_proj.A.weight` | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 |
| `h.*.c_proj.A.weight` | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) |
| `h.*.c_proj.A.weight` | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 |
| `h.*.c_proj.A.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_proj.B.weight` | η | r^-1/2 / g_B | min(n^1/2 L^-1 r^-1, L^-1 r^-1/2) | r^-1/2 |
| `h.*.c_proj.B.weight` | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 r^1/2 | NS: undetermined (depends on N) |
| `h.*.c_proj.B.weight` | λ | r^1/2 g_B | max(L r^1/2, n^-1/2 L r) | r^1/2 |
| `h.*.c_proj.B.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_fc.A.weight` | init σ | n^-1/2 | n^-1 | n^-1/2 |
| `h.*.c_fc.A.weight` | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 |
| `h.*.c_fc.A.weight` | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) |
| `h.*.c_fc.A.weight` | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 |
| `h.*.c_fc.A.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_fc.B.weight` | η | r^-1/2 / g_B | min(n^1/2 r^-1, r^-1/2) | r^-1/2 |
| `h.*.c_fc.B.weight` | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 L^-1 r^1/2 | NS: undetermined (depends on N) |
| `h.*.c_fc.B.weight` | λ | r^1/2 g_B | max(r^1/2, n^-1/2 r) | r^1/2 |
| `h.*.c_fc.B.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_out.A.weight` | init σ | n^-1/2 | n^-1 | n^-1/2 |
| `h.*.c_out.A.weight` | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 |
| `h.*.c_out.A.weight` | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) |
| `h.*.c_out.A.weight` | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 |
| `h.*.c_out.A.weight` | 1−β2 | N/A | 1 | N/A |
| `h.*.c_out.B.weight` | η | r^-1/2 / g_B | min(n^1/2 L^-1 r^-1, L^-1 r^-1/2) | r^-1/2 |
| `h.*.c_out.B.weight` | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 r^1/2 | NS: undetermined (depends on N) |
| `h.*.c_out.B.weight` | λ | r^1/2 g_B | max(L r^1/2, n^-1/2 L r) | r^1/2 |
| `h.*.c_out.B.weight` | 1−β2 | N/A | 1 | N/A |

## Full canonical cell table

### Table 1 · Muon

| Parameter | Update in question | Quantity | R1 | R2 | R3 | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `h.*.c_attn.A.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_attn.A.weight` | Muon | init σ | n^-1/2 | n^-1 | n^-1/2 | DIFF |
| `h.*.c_attn.A.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.A.weight` | Muon | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 | DIFF |
| `h.*.c_attn.A.weight` | Muon | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) | DIFF |
| `h.*.c_attn.A.weight` | Muon | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 | DIFF |
| `h.*.c_attn.A.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.A.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_attn.B.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_attn.B.weight` | Muon | init σ | 0 | 0 | 0 | AGREE |
| `h.*.c_attn.B.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.B.weight` | Muon | η | r^-1/2 / g_B | min(n^1/2 r^-1, r^-1/2) | r^-1/2 | DIFF |
| `h.*.c_attn.B.weight` | Muon | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 L^-1 r^1/2 | NS: undetermined (depends on N) | DIFF |
| `h.*.c_attn.B.weight` | Muon | λ | r^1/2 g_B | max(r^1/2, n^-1/2 r) | r^1/2 | DIFF |
| `h.*.c_attn.B.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_attn.B.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_proj.A.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_proj.A.weight` | Muon | init σ | n^-1/2 | n^-1 | n^-1/2 | DIFF |
| `h.*.c_proj.A.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | Muon | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 | DIFF |
| `h.*.c_proj.A.weight` | Muon | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) | DIFF |
| `h.*.c_proj.A.weight` | Muon | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 | DIFF |
| `h.*.c_proj.A.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.A.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_proj.B.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_proj.B.weight` | Muon | init σ | 0 | 0 | 0 | AGREE |
| `h.*.c_proj.B.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.B.weight` | Muon | η | L^-1 r^-1/2 / g_B | min(n^1/2 L^-1 r^-1, L^-1 r^-1/2) | L^-1 r^-1/2 | DIFF |
| `h.*.c_proj.B.weight` | Muon | ε | NS: n^-1/2 r^1/2 | NS: n^-1 r^1/2 | NS: undetermined (depends on N) | DIFF |
| `h.*.c_proj.B.weight` | Muon | λ | L r^1/2 g_B | max(L r^1/2, n^-1/2 L r) | L r^1/2 | DIFF |
| `h.*.c_proj.B.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_proj.B.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_fc.A.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_fc.A.weight` | Muon | init σ | n^-1/2 | n^-1 | n^-1/2 | DIFF |
| `h.*.c_fc.A.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.A.weight` | Muon | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 | DIFF |
| `h.*.c_fc.A.weight` | Muon | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) | DIFF |
| `h.*.c_fc.A.weight` | Muon | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 | DIFF |
| `h.*.c_fc.A.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.A.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_fc.B.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_fc.B.weight` | Muon | init σ | 0 | 0 | 0 | AGREE |
| `h.*.c_fc.B.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.B.weight` | Muon | η | r^-1/2 / g_B | min(n^1/2 r^-1, r^-1/2) | r^-1/2 | DIFF |
| `h.*.c_fc.B.weight` | Muon | ε | NS: n^-1/2 L^-1 r^1/2 | NS: n^-1 L^-1 r^1/2 | NS: undetermined (depends on N) | DIFF |
| `h.*.c_fc.B.weight` | Muon | λ | r^1/2 g_B | max(r^1/2, n^-1/2 r) | r^1/2 | DIFF |
| `h.*.c_fc.B.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_fc.B.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_out.A.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_out.A.weight` | Muon | init σ | n^-1/2 | n^-1 | n^-1/2 | DIFF |
| `h.*.c_out.A.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | Muon | η | n^-1 r^1/2 k^-1/2 / g_A | min(n^-1 r^1/2, n^-1/2) | n^-1 r^1/2 | DIFF |
| `h.*.c_out.A.weight` | Muon | ε | NS: n^1/2 L^-1 r^-1/2 k^1/2 | NS: n^1/2 L^-1 r^-1/2 | NS: irrelevant on step one with zero-gradient guard. Then undetermined (depends on N) | DIFF |
| `h.*.c_out.A.weight` | Muon | λ | n r^-1/2 k^1/2 g_A | max(n r^-1/2, n^1/2) | n r^-1/2 | DIFF |
| `h.*.c_out.A.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_out.A.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
| `h.*.c_out.B.weight` | Muon | update | Muon | Muon | Muon | AGREE |
| `h.*.c_out.B.weight` | Muon | init σ | 0 | 0 | 0 | AGREE |
| `h.*.c_out.B.weight` | Muon | μ | 1 | 1 | 1 | AGREE |
| `h.*.c_out.B.weight` | Muon | η | L^-1 r^-1/2 / g_B | min(n^1/2 L^-1 r^-1, L^-1 r^-1/2) | L^-1 r^-1/2 | DIFF |
| `h.*.c_out.B.weight` | Muon | ε | NS: n^-1/2 r^1/2 | NS: n^-1 r^1/2 | NS: undetermined (depends on N) | DIFF |
| `h.*.c_out.B.weight` | Muon | λ | L r^1/2 g_B | max(L r^1/2, n^-1/2 L r) | L r^1/2 | DIFF |
| `h.*.c_out.B.weight` | Muon | 1−β1 | 1 | 1 | 1 | AGREE |
| `h.*.c_out.B.weight` | Muon | 1−β2 | N/A | N/A | N/A | AGREE |
