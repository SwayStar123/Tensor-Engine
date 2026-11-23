# Completed Hyperparameter Transfer across Modules, Width, Depth, Batch & Duration
arXiv 2512.22382v1 · Bruno Mlodozeniec, Pierre Ablin, Louis Béthune, Dan Busbridge, Michal Klein, Jason Ramapuram, Marco Cuturi (Apple) · source: references/papers/complete_d_p/main.tex (includes `document_contents.tex` -> `sections/intro`, `sections/completedp` (+ `completedp_table.tex`), `sections/investigating_per_module_transfer`, `sections/discussion`, `sections/appendix`, `sections/appendix_related_work`; abstract in `sections/abstract.tex`)

Anchor key (paths relative to `references/papers/complete_d_p/`): `[abs:N]` = sections/abstract.tex, `[intro:N]` = sections/intro.tex, `[cdp:N]` = sections/completedp.tex, `[tab:N]` = completedp_table.tex, `[pm:N]` = sections/investigating_per_module_transfer.tex, `[disc:N]` = sections/discussion.tex, `[app:N]` = sections/appendix.tex, `[rw:N]` = sections/appendix_related_work.tex.

## 1. Scope and setting

- Architecture: decoder-only transformer, pre-normalisation, Query-Key norms, cross-entropy plus Z-loss, RedPajama data, always cosine LR schedule; metric is final validation loss [cdp:10-14]. Width is scaled by increasing the number of heads at fixed head dimension (stated for the QK-norm argument, [cdp:37-38], [app:156-158]).
- Optimizer: AdamW (PyTorch convention, decay multiplied by the LR) [cdp:108-109]; AdamLH (original Loshchilov-Hutter) discussed for the batch rule [cdp:108-110].
- Scaling axes: width $m_N$, depth $m_L$, batch size $m_B$, token count $m_D$ [tab:19]. Plus per-module hyperparameters.
- What is derived: width/depth rules are justified from $\mu$P facts (informal, Appendix B) [app:148-186]; the batch rule is a heuristic SDE argument on a simplified RMSProp model [cdp:86-106]; the token-horizon rule is an empirical observation plus a hypothesis ("we hypothesise") [cdp:147-155]. No theorems or lemmas.
- Rest of paper: per-module HP landscape, a trust-region random search and its transfer (empirical) [pm:1-69].

## 2. Notation and definitions

- $m_N,m_L,m_B,m_D$: ratios of width, depth, batch size, token count/data size to the base configuration [tab:19]. Subscript $\texttt{b}$ (macro `\t{b}` = `\texttt{b}`, preamble.tex:49) = base value: $\sigma_\texttt{b}^2$ init variance, $\eta_\texttt{b}$, $\epsilon_\texttt{b}$, $\lambda_\texttt{b}$, $(1-\beta_{1,\texttt b})$, $(1-\beta_{2,\texttt b})$ [tab:33, 40, 47, 53, 58, 59].
- Macros: `\completedp` = Complete$^{\textbf{(d)}}$P, `\completed` = Complete$^{\textbf{(d)}}$ (preamble.tex:90-91); `\rev{x}` = x (preamble.tex:22, a revision highlight, no content change). `\mNmone,\mNmtwo,\mNN,\mLalphamone,\mLmalpha,\mBB,\mDD` are $m_N^{-1},m_N^{-2},m_N,m_L^{\alpha-1},m_L^{-\alpha},m_B,m_D$ (colour only) [tab:7-13].
- Residual form [cdp:50-52]:
$$\mathbf h^{\ell+1}=\mathbf h^\ell+m_L^{-\alpha}\mathcal F_\ell(\mathbf h^\ell),\quad\ell\in\{1,\dots,L\},\quad\alpha\in[0.5,1].$$
- "$\mu$P (Table 3)" in the table is the Tensor Programs V Table 3 variant "without an output layer multiplier" [app:184].
- AdamW multiplier equivalence stated in the paper [app:182]: a weight multiplier $m_N^\gamma$ "has the same effect throughout training (bar the finite-precision arithmetic effects) as: 1) multiplying the initialisation variance by $m_N^{2\gamma}$, 2) multiplying the learning rate by $m_N^{\gamma}$, 3) and multiplying the AdamW $\epsilon$ parameter by $m_N$" (as printed; see 9a).
- Depth-Kronecker per-module parameterisation [pm:26-39]: modules $m\in\mathcal M$, depth index $\ell\in\{1,\dots,L\}$, hyperparameter $\zeta_{m,\ell}\in\{\eta,\lambda,(1-\beta_1),(1-\beta_2),\epsilon\}$:
$$\log\zeta_{m,\ell}(T,N,L,B)=\underbrace{\log\zeta^{\text{type}}_m}_{\text{type}}+\underbrace{\log\zeta^{\text{depth}}_\ell(L)}_{\text{depth}}+\underbrace{\log\mathrm{SDE}(T,B)}_{\text{SDE batch/horizon}}+\underbrace{\log\mathrm{CP}_m(N,L)}_{\text{CompleteP}^\ast}.$$
$\mathrm{SDE}(T;B)$ "carries all training-horizon $T$ and batch-size $B$ dependence via the AdamW SDE transfer rules", $\mathrm{CP}_g(N,L)$ is the Complete(d)P width/depth adjustment (table), and $\zeta^{\text{type}}_m,\zeta^{\text{depth}}_\ell$ are "dimensionless, time-invariant multipliers" optimised at a given width and depth [pm:36]. Free multipliers reduce from $|\mathcal M|L$ to $|\mathcal M|+L$ [pm:37]. (Note: the equation's text uses $\mathrm{CP}_m$ while the following sentence says $\mathrm{CP}_g$; as printed.)
- Simplified RMSPropW model, Eq. `eq:simple_rms_prop` [cdp:89-96]: gradients $\boldsymbol g^k=\boldsymbol g+\sigma\boldsymbol e^k$, $\boldsymbol e^k$ i.i.d. standard Gaussian vectors,
$$\boldsymbol\theta^{k+1}=\boldsymbol\theta^k-\eta\Big(\frac{\boldsymbol g^k}{\sigma}+\lambda\boldsymbol\theta^k\Big)=\boldsymbol\theta^k-\frac\eta\sigma\big(\boldsymbol g+\lambda\sigma\boldsymbol\theta^k\big)-\eta\boldsymbol e^k.$$

## 3. Assumptions

None are labelled. Conditions the rules rest on:
- $\mu$P facts used for width/depth [app:152]: under $\mu$P all forward hidden (pre-)activations have entries $\Theta(1)$ (their ref: Definition N.2 of TP4), the backpropagated gradients w.r.t. hidden (pre-)activations have entries $\Theta(1/N)$, and the (pre-)activations and back-propagated gradients "approach i.i.d. in the infinite-width limit".
- "The scale of the AdamW $\epsilon$ should match the scale of the gradient" (their ref: TP4b) [app:169, app:179, app:185].
- Width is scaled by number of heads at fixed head dimension, so QK-norm parameters are shared across a width-scaled axis ($N_\texttt{heads}=\Theta(N)$) [cdp:37-38, app:155-158].
- Batch rule: small-step (noise-dominated) limit $\sigma\gg\|\boldsymbol g\|$ as batch shrinks [cdp:90]; valid "provided the 'effective step size' remains small enough for the discretisation to remain valid" [cdp:84]. Expected to break at large batch where the discretisation is too coarse [cdp:173].
- Token-horizon rule: may be specific to the fixed cosine schedule [cdp:175], [disc:11-12].
- The transfer is asymptotic; "one would expect it to start degrading at smaller scales" [app:34].

## 4. Rules / parameterization tables

### 4.1 Table `tab:param_comparison` (Parameterisation Comparison) [tab:16-65]

Caption [tab:19]: "Parameterisation Comparison as a function of width ($m_N$), depth ($m_L$), batch size ($m_B$) and token count/data size ($m_D$) ratios. For Complete(d)P, differences to CompleteP (Dey et al.) for width & depth scaling are shown alongside in gray." Columns [tab:21-23]: group label | row name | base value (multirow) | $\mu$P (Table 3) | Complete(d)P (value) | Complete(d)P (batch/token factor, multirow). Blank cells mean "no change from the base value". Bracketed "[CompleteP: ...]" below are the gray annotations. The table is AdamW; no SGD column.

**Multipliers** [tab:25-28] (no base value column)

| Row | $\mu$P (Table 3) | Complete(d)P | CompleteP gray note |
|---|---|---|---|
| MHA Residual [26] | $\mathbf x+\texttt{MHA Block}(\mathbf x)$ | $\mathbf x+m_L^{-\alpha}\texttt{MHABlock}(\mathbf x)$ | none |
| MLP Residual [27] | $\mathbf x+\texttt{MLPBlock}(\mathbf x)$ | $\mathbf x+m_L^{-\alpha}\texttt{MLPBlock}(\mathbf x)$ | none |
| Unemb. Fwd [28] | Unaugmented | Unaugmented | [$\times m_N^{-1}$] |

**Init. variances** [tab:32-37]: base value $\sigma_\texttt{b}^2$ for all five rows (multirow). No batch/token factor.

| Row | $\mu$P (Table 3) | Complete(d)P | CompleteP gray note |
|---|---|---|---|
| Input Emb. [33] | (blank = $\sigma_\texttt{b}^2$) | (blank) | none |
| Hidden weights [34] | $\times m_N^{-1}$ | $\times m_N^{-1}$ | none |
| Hidden biases/norms [35] | (blank) | (blank) | none |
| Unemb. LN [36] | (blank) | (blank) | none |
| Unemb. Weights [37] | $\times m_N^{-2}$ | $\times m_N^{-2}$ | [$\times1$] |

**Learning rates** [tab:39-44]: base value $\eta_\texttt{b}$ for all five rows (multirow); batch/token factor $\times\sqrt{m_B/m_D}$ (multirow over all five rows).

| Row | $\mu$P (Table 3) | Complete(d)P width/depth | batch/token factor | CompleteP gray note |
|---|---|---|---|---|
| Input Emb. [40] | (blank) | (blank) | $\times\sqrt{m_B/m_D}$ | none |
| Hidden weights [41] | $\times m_N^{-1}$ | $\times m_N^{-1}\times m_L^{\alpha-1}$ | same | none |
| Hidden biases/norm [42] | (blank) | $\times m_L^{\alpha-1}$ | same | none |
| Unemb. LN [43] | (blank) | (blank) | same | none |
| Unemb. weights [44] | $\times m_N^{-1}$ | $\times m_N^{-1}$ | same | [$\times1$] |

**AdamW $\epsilon$** [tab:46-50]: base value $\epsilon_\texttt{b}$ for all four rows (multirow); batch/token factor $\times\sqrt{m_D/m_B}$ (multirow over all four rows).

| Row | $\mu$P (Table 3) | Complete(d)P width/depth | batch/token factor | CompleteP gray note |
|---|---|---|---|---|
| Hidden weights/biases/norms [47] | $\times m_N^{-1}$ | $\times m_N^{-1}\times m_L^{-\alpha}$ | $\times\sqrt{m_D/m_B}$ | none |
| QK norms [48] | NA | $\times m_L^{-\alpha}$ | same | [NA] |
| Input Emb. [49] | $\times m_N^{-1}$ | $\times m_N^{-1}$ | same | [$\times1$] |
| Output weights/biases/norms [50] | (blank) | (blank) | same | none |

**Weight decay** [tab:52-55]: base value $\lambda_\texttt{b}$ for the three rows (multirow); batch/token factor $\times\sqrt{m_B/m_D}$ (multirow over all three rows).

| Row | $\mu$P (Table 3) | Complete(d)P width/depth | batch/token factor | CompleteP gray note |
|---|---|---|---|---|
| Hidden weights [53] | $\times m_N$ | $\times m_N$ | $\times\sqrt{m_B/m_D}$ | none |
| Unemb. weights [54] | $\times m_N$ | $\times m_N$ | same | none |
| Rest [55] | $\times1$ | $\times1$ | same | none |

**Adam momenta** [tab:58-59]: base value $(1-\beta_{1,\texttt b})$ and $(1-\beta_{2,\texttt b})$ in the base/$\mu$P columns; Complete(d)P factor $\times\frac{m_B}{m_D}$ on each. **Training iterations** $\propto\frac{m_D}{m_B}$ [tab:61].

Structure notes (exact): in the table source the cells for the QK-norm row of LR/init/WD do not exist; QK-norm gets an explicit row only for $\epsilon$. The $\epsilon$ group has no depth factor in any row for "Output weights/biases/norms", "Input Emb." or $\mu$P. Complete(d)P has no depth factor in any init-variance or weight-decay row. Gray notes exist only for: Unemb. Fwd, Unemb. init, Unemb. LR, QK-norm $\epsilon$, Input-Emb. $\epsilon$.

### 4.1a Literal TeX rows of the table

Verbatim lines of `completedp_table.tex` (runs of spaces collapsed; `% [tab:N]` is the line number, not TeX). Cells are `&`-separated; a `\multirow{n}{*}` cell holds the value of the next n rows of its group; an empty cell leaves the group's base value unchanged. Macros are those of [tab:7-13].

```tex
& Input Emb. & \multirow{5}{*}{$\sigma^2_\t{b}$} & & \\ % [tab:33]
& Hidden weights & & $ \times \mNmone$ & $ \times \mNmone$ \\ % [tab:34]
& Hidden biases/norms & & & \\ % [tab:35]
& Unemb. LN & & & \\ % [tab:36]
& Unemb. Weights & & $ \times \mNmtwo$ & $ \times \mNmtwo$ \completepprevious{$\times 1$}\\ % [tab:37]
& Input Emb. & \multirow{5}{*}{$\eta_\t{b}$} & & & \multirow{5}{*}{$\times \sqrt{\frac{\mBB}{\mDD}}$} \\ % [tab:40]
& Hidden weights & & $ \times \mNmone$ & $ \times \mNmone \times \mLalphamone$ \\ % [tab:41]
& Hidden biases/norm & & & $ \times \mLalphamone$ \\ % [tab:42]
& Unemb. LN & & & \\ % [tab:43]
& Unemb. weights & & $ \times \mNmone$ & $ \times \mNmone$ \completepprevious{$\times 1$}\\ % [tab:44]
& Hidden weights/biases/norms &\multirow{4}{*}{$\epsilon_\t{b}$} & $ \times \mNmone$ & $ \times \mNmone \times \mLmalpha$ & \multirow{4}{*}{$\times \sqrt{\frac{\mDD}{\mBB}}$} \\ % [tab:47]
& QK norms & & NA & $ \times \mLmalpha$ \completepprevious{NA} & \\ % [tab:48]
& Input Emb. & & $ \times \mNmone$ & $ \times \mNmone$ \completepprevious{$\times 1$} & \\ % [tab:49]
& Output weights/biases/norms & & & & \\ % [tab:50]
& Hidden weights & \multirow{3}{*}{$\lambda_\t{b}$} & $\times \mNN$ & $\times \mNN$ & \multirow{3}{*}{$\times \sqrt{\frac{\mBB}{\mDD}}$} \\ % [tab:53]
& Unemb. weights & & $\times \mNN$ & $\times \mNN$ \\ % [tab:54]
& Rest & & $\times 1$ & $\times 1$ \\ % [tab:55]
\multicolumn{2}{l}{\textit{AdamW $(1-\beta_1)$}} & \multicolumn{2}{l}{$(1-\beta_{1,\t{b}})$} & & $\times \frac{\mBB}{\mDD}$ \\ % [tab:58]
\multicolumn{2}{l}{\textit{AdamW $(1-\beta_2)$}} & \multicolumn{2}{l}{$(1-\beta_{2,\t{b}})$} & & $\times \frac{\mBB}{\mDD}$ \\ % [tab:59]
\multicolumn{6}{c}{\textit{Training iterations} $\propto\frac{\mDD}{\mBB}$} \\ % [tab:61]
```

### 4.2 Which cells depend on depth ($m_L$) / on width / on batch and tokens

- Depth factors appear only in the Complete(d)P column: MHA/MLP residual $m_L^{-\alpha}$; Hidden weights LR $m_L^{\alpha-1}$ (with $m_N^{-1}$); Hidden biases/norm LR $m_L^{\alpha-1}$; $\epsilon$ for Hidden weights/biases/norms $m_N^{-1}m_L^{-\alpha}$; $\epsilon$ for QK norms $m_L^{-\alpha}$. For $\alpha=1$: LR factors have no depth dependence ($m_L^{0}$), residual multiplier $m_L^{-1}$, $\epsilon$ factor $m_L^{-1}$. For $\alpha=\tfrac12$: LR $m_L^{-1/2}$, residual $m_L^{-1/2}$, $\epsilon$ $m_L^{-1/2}$.
- Width factors (Complete(d)P): init var: hidden $m_N^{-1}$, unemb weights $m_N^{-2}$; LR: hidden $m_N^{-1}$, unemb weights $m_N^{-1}$; $\epsilon$: hidden $m_N^{-1}$, input emb $m_N^{-1}$, QK norm none, output none; WD: hidden and unemb weights $m_N$.
- Batch/token factors apply to every row of the LR, $\epsilon$, WD groups uniformly, and to $(1-\beta_{1,2})$; none to init variances or multipliers.

### 4.3 Text-level rules

- Batch-size rule (SDE, from Eq. `eq:simple_rms_prop`) [cdp:99-104]: multipliers that keep iterate distributions fixed, $\boldsymbol\theta(k;\eta,\lambda,\sigma)=\boldsymbol\theta(m_kk;m_\eta\eta,m_\lambda\lambda,m_\sigma\sigma)$, "should verify $m_km_\eta^2=1$, $m_\eta m_\sigma=1$, and $m_\lambda=m_\eta$". For batch multiplied by $\kappa$, $m_\sigma=\kappa^{-1/2}$ and (Eq. `eq:multipliers_bs`)
$$\eta'=\sqrt\kappa\,\eta,\quad k'=\kappa k,\quad\lambda'=\sqrt\kappa\,\lambda.$$
(The printed $k'=\kappa k$ conflicts with $m_km_\eta^2=1$; see 9a.)
- AdamLH [cdp:109]: simplified iteration $\boldsymbol\theta^{k+1}=\boldsymbol\theta^k-\eta\frac{\boldsymbol g^k}{\sigma}-\lambda\boldsymbol\theta^k$; multipliers "are the same as for AdamW, except that $m_\lambda=m_\eta^2$: doubling the batch-size means that the weight decay should now be doubled."
- Token horizon: optimal LR decays $\propto1/\sqrt\kappa$ for $\kappa\times$ more iterations at fixed batch [cdp:147]. "SDE iso-horizon scaling rule": scale the LR by $1/\sqrt\kappa$ at constant batch ("reducing the signal-to-noise ratio in the SDE, while keeping the time horizon constant"), equivalent to scaling tokens by raising batch with fixed iterations and no HP change [cdp:151-154]. Combined with the batch rule this yields the table's $m_B,m_D$ factors ("suggests how to scale all HPs across token horizons, while choosing the batch-size freely") [cdp:173-174]. The $\epsilon$ and $\beta$ batch/token factors are not derived in the text; they appear only in the table (and the related-work remark that the rule covers "learning rate, weight-decay, AdamW momenta and AdamW $\epsilon$" [rw:24]).
- Per-module depth multipliers transfer to a larger depth $L'$ by linear interpolation in $\ell/L$ [pm:40-41].
- Search algorithm [app:198-216]: trust region $\{\mathbf x:\|\mathbf x-\mathbf x^{\text{opt}}_t\|_\infty\le r\}$ around the current best, log$_2$ space, uniform sampling; $r$ initial 1 (multiply best by $2^x$, $x\sim U[-1,1]$), decay $r$ by 0.7 if no improvement in 100 trials, up to 100 simultaneous trials [app:208-209].

## 5. Theorems, lemmas, propositions, corollaries

None in the source. The "highlightbox" claims are empirical:
- "Complete(d)P with $\alpha=\frac12$ and $\alpha=1$ permits hyperparameter transfer across depth." [cdp:54-56]
- "The SDE iso-horizon scaling rule empirically permits transfer across training horizon." [cdp:158-160]

Derivation arguments (Appendix B, [app:148-186]):
- **QK-norm multipliers** [app:154-170]. Standard QK norm applies $\hat q_{ij}:=m_jq_{i,j}+b_j$ with parameters shared over $i=1,\dots,N_\texttt{heads}=\Theta(N)$. Under $\mu$P, $\mathbf q_{:,j}$ has $\Theta(1)$ entries; $\partial\mathcal L/\partial\hat{\mathbf q}_{:,j}$ has $\Theta(1/N)$ entries. Gradient w.r.t. $m_j$: $\sum_{i}[\partial\mathcal L/\partial\hat{\mathbf q}_{:,j}]_i\mathbf q_i=\frac1N\sum_iN[\partial\mathcal L/\partial\hat{\mathbf q}_{:,j}]_i\mathbf q_i$.
  Proof idea: rescaled summands $N[\cdot]_i\mathbf q_i$ are $\Theta(1)$ and "approach i.i.d." (TP4), so the sum has "Strong Law of Large Numbers like behaviour" and the gradient is $\Theta(1)$ in width; $\epsilon$ must match the gradient scale so it is $\Theta(1)$ in width. "A near-identical argument follows for the bias terms." Uses: $\mu$P facts, $\epsilon\sim$ gradient scale.
- **Embedding $\epsilon$** [app:176-179]. Gradients w.r.t. the embedding output are $\Theta(1/N)$ and inputs are constant with width, so gradient entries are $\Theta(1/N)$ and $\epsilon\propto1/N$.
- **Unembedding weight** [app:181-186]. Multiplier equivalence (Section 2). They re-parameterise with (1) and (2) but "don't change AdamW $\epsilon$ as it appears to have been derived incorrectly" in CompleteP. Reason: with the Table 3 $\mu$P variant (no output multiplier) the unembedding gradients are $\Theta(1)$ in width, so $\epsilon$ should be $\Theta(1)$; "After reparameterisation to a $m_N^{-1}$ output layer multiplier --- as is done in CompleteP --- the $\epsilon$ would also have to had to be scaled as $m_N^{-1}$ to match the reparameterised gradients."
- **Batch/SDE** [cdp:86-106]: the SDE for the simplified RMSPropW is $d\Theta_t=\frac1{\eta\sigma}(\boldsymbol g+\lambda\sigma\Theta_t)dt+dW_t$ with step size $\eta^2$, $\boldsymbol\theta^k\simeq\Theta_{k\eta^2}$ (printed without a minus on the drift; see 9a). Matching $\sigma\mapsto m_\sigma\sigma$ etc. gives $m_km_\eta^2=1,\ m_\eta m_\sigma=1,\ m_\lambda=m_\eta$ [cdp:99].
- Compatibility with Wang & Aitchison 2025 [rw:17-19]: $\tau_\texttt{EMA}=\frac{B}{\gamma\lambda D}$; with $\gamma(B)\propto\sqrt B$, $\lambda(B)\propto\sqrt B$ the paper gets $\tau_\texttt{EMA}\propto1$.

## 6. Derivation logic / heuristics

1. Start from $\mu$P/CompleteP structure; the table is CompleteP's width/depth rules with three changes [cdp:36-45]: (a) extension to QK-norm layers (weights shared across heads, "different scaling considerations" [cdp:39]); (b) correction of the input-embedding AdamW $\epsilon$ ("minor, but ... sufficient to break a thorough sweep of the coordinate checks" [cdp:42]); (c) elimination of the explicit output multiplier by reparameterising it into LR and init scale, to allow memory-efficient kernels such as Cut Cross-Entropy [cdp:44-45].
2. Rule for $\epsilon$ per tensor: scale of that tensor's gradient entries, computed from $\mu$P facts (Section 5).
3. Batch and duration via SDE matching (Section 4.3). Token horizon by observation ($1/\sqrt\kappa$ LR decay), then interpreted as an SNR-only change of the AdamW SDE, validated by scaling tokens through batch size [cdp:147-155].
4. Per-module HPs enter as a factorised multiplier on top of the table (Section 2) [pm:26-41]. Depth limit motivation for interpolation: "the depth-SDE ($\alpha=\frac12$) or depth-ODE limits ($\alpha\in(\frac12,1]$) should still exist if the base hyperparameters ... vary continuously with sufficient regularity across depth $t\in[0,1]$" [pm:41].

## 7. Empirical claims

Setup details not in the TeX: architecture sizes (widths/depths per transfer grid), base HP values, number of tokens per width/depth grid, and sections referred to by "see Appendix experimental details" [cdp:14] are only partly given; `sections/appendix.tex:219-280` contains the LR-annealing study, the baseline global sweep, and the per-module search. Figures themselves are PDFs (not transcribed).

- **Width and depth transfer of global LR** (Fig. `completedp-global-lr-hparam-transfer`, [cdp:29-35, cdp:50-59]): "three independent seeds" per setting. Claim: Complete(d)P transfers for $\alpha=\frac12$ and $\alpha=1$. Contrasts with Dey et al., who "notice a degradation of transfer for $\alpha=0.5$" [cdp:57]. QK-norms improve stability but removing them "does not lead to the breakdown of transfer reported by" Dey et al. [cdp:58] (Fig. `completedp-transfer-no-qk-norms`, [app:59-89]). Claim [cdp:58]: Dey et al.'s public reference implementation "apply the same AdamW's $\epsilon$ to all weights (including embeddings), against their own recommendation." Claim [cdp:59]: optimal loss slightly better for the largest model at $\alpha=\frac12$.
- **Batch-size LR transfer** (Fig. `hp-transfer-batch-size`, [cdp:113-124]): square-root rule transfers LR; without adjustment fails; three seeds. **Weight decay** (Fig. `hp-transfer-weight-decay`, [cdp:127-133]): fails without adjustment; effective $\lambda/\sqrt\kappa$ transfers; "the effective weight decay transfers when rescaling all hyperparameters following our AdamW SDE scaling rule".
- **Token horizon**: Fig. `hp-non-transfer-num-iter` [cdp:137-143] (fixed batch, more iterations: LR does not transfer; effective LR $\eta_\texttt{opt}/\sqrt\kappa$ aligns "almost perfectly" [cdp:148]); additional sizes at [app:98-114]; Bjorck et al.'s fitted exponents $\beta\in0.3$-$0.7$ "appears congruent" [cdp:149]; scaling by batch size at fixed iterations gives "near-perfect learning rate transfer" (Fig. `token-horizon-transfer-by-batch-size`, 250M model, [app:91-96], [cdp:154]). Scaling-law comparison (Fig. `scaling-law-sde-vs-no-sde`, [cdp:162-172]): CompleteP (with $\epsilon$ and QK-norm fixes) vs full Complete(d)P; the token-horizon rule gives "a better lower bound coefficient of the scaling law" [cdp:168].
- **LR schedules** (Fig. `stairsLR`, [cdp:179-190], [app:224-225]): 121M GPT-2; non-increasing piecewise-constant schedules over $\{0.0015/2.5^k\mid0\le k\le4\}$, 16 intervals of 77M tokens, 4,842 schedules, five token horizons (155M, 310M, 621M, 932M, 1.24B); the best short-horizon schedule is never a prefix of the best long-horizon schedule; compute under 7,000 A100 GPU-hours [app:225].
- **Per-module landscape** [pm:9-22]: close to invex; module-dependent instability thresholds differ by multiple orders of magnitude; instability boundary complex; random search and standard BO struggle; trust-region search used. Fig. `2d-lr-loss-boundaries` [pm:16-22].
- **Per-module findings** [pm:43-69]: the majority of gain comes from different module types within residual blocks getting different LRs; per-depth multipliers still give notable benefit [pm:49-50]; fully uncoupled per-layer LRs give "virtually no improvement" over Kronecker [pm:53]; optimal per-module LRs transfer across width and depth [pm:60-62] (Fig. `transfer-of-optimal-per-module-across-scale`, [app:22-28], three seeds). Joint search over per-module LR, WD, $\epsilon$, $\beta_1,\beta_2$, init scale and residual multipliers at 50M/1.6B tokens; transferred to 1.3B/26B tokens ($420\times$ compute) gives a "27% speed-up to reach equivalent loss" [pm:68-69]; Fig. 1 [intro:4-10]: 50M/1.6B per-module vs global: global HPs require "$2.3\times$ longer training"; transfer to "$\sim600\times$ larger FLOP budget" gives "$1.32\times$ speed-up" at 7.2B/143B tokens [intro:7-9], [app:9]. Benchmarks: [app:5-19].
- **Search details** [app:269-280]: 5000 trials, 100 parallel, different random seed per trial; optimised $\eta,\lambda,\epsilon,(1-\beta_1),(1-\beta_2)$, init std, one multiplier per module type, plus two residual multipliers per block (79 hyperparameters total); small-scale search took 6730 A100 GPU-hours, 99% of loss gains within the first 3168 GPU-hours [app:277-279]. Fig. 1 caption: 13 module types [intro:6].
- **Baseline global sweep** [app:227-237]: 2048 random trials, 50M model ($d_\text{model}=512$, $L=4$), 1.64B tokens (33 tokens/parameter). Grids: LR $\{10^{-4},3\cdot10^{-4},4\cdot10^{-4},10^{-3},3\cdot10^{-3},4\cdot10^{-3},10^{-2},2\cdot10^{-2},3\cdot10^{-2},10^{-1}\}$; $\epsilon\in\{10^{-14},10^{-12},10^{-10},10^{-8},3\cdot10^{-8},4\cdot10^{-8},10^{-7}\}$; $\beta_1\in\{0.8,0.85,0.9,0.95,0.999\}$; $\beta_2\in\{0.9,0.95,0.98,0.99,0.999\}$; WD $\in\{10^{-4},10^{-3},10^{-2},10^{-1},0.2,0.4\}$. Best validation NLL 3.34 nats [app:237].
- **Proxy size** [app:30-54] (Fig. `suboptimality-of-lr-transfer`): global LR optimised at smaller models, evaluated on 483M; 58M proxy incurs a small penalty, 136M and above "virtually no penalty"; 3 seeds [app:38-39, app:50].
- CMA-ES comparison: trust-region random search outperforms the CMA-ES variant [app:213-215]. Trust-region plots: [app:116-144].
- Limitations stated [disc:3-16]: search efficiency; one training setup; one (cosine) schedule; per-module speed-ups "diminish slowly with model and data size".

## 8. Reference code pointers

- No code released by this paper; the paper says Dey et al.'s reference implementation applies one $\epsilon$ to all weights [cdp:58]. No pseudocode in the paper.
- Referenced prior work used as sources of rules: Yang et al. TP4b (adaptive optimizers, for $\epsilon$-scale matching), Malladi et al. 2022 (SDE rules for Adam), Wang et al. 2025 (WD/$\tau_\texttt{EMA}$), Bjorck et al. 2025 (horizon).

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, batch-size step rule sign.** [cdp:103] Eq. `eq:multipliers_bs` prints $k'=\kappa k$, but [cdp:99] requires $m_km_\eta^2=1$, and with $m_\eta=\sqrt\kappa$ (from the same equation) this gives $m_k=1/\kappa$, i.e. $k'=k/\kappa$. The table's "Training iterations $\propto m_D/m_B$" [tab:61] also matches $k'=k/\kappa$.
2. **VERIFIED, SDE drift sign.** [cdp:98] prints $d\Theta_t=\frac1{\eta\sigma}(\boldsymbol g+\lambda\sigma\Theta_t)dt+dW_t$ as the continuum limit of the iteration at [cdp:96], which has $-\frac\eta\sigma(\boldsymbol g+\lambda\sigma\boldsymbol\theta^k)$. The drift needs a minus sign.
3. **VERIFIED, $\epsilon$ multiplier equivalence.** [app:182] says a weight multiplier $m_N^\gamma$ corresponds to "multiplying the AdamW $\epsilon$ parameter by $m_N$" (no $\gamma$) while the init variance and LR factors carry $m_N^{2\gamma}$ and $m_N^\gamma$. For Adam, a multiplier $c$ on a weight scales the gradient by $c$, so $\epsilon$ must scale by $c=m_N^\gamma$; and [app:186] itself uses the exponent $-1=\gamma$ for $\epsilon$ ("would also have to ... be scaled as $m_N^{-1}$"). So "$m_N$" is likely meant as $m_N^\gamma$.
4. **SUSPECTED, no derivation for output biases/norms $\epsilon$.** The table row "Output weights/biases/norms" [tab:50] gives $\epsilon_\texttt{b}$ (no width factor) for all, but the appendix argument [app:184-185] covers only the unembedding weights; no argument is given for the output norm gains or biases (see tests/references.py note in 9b).
5. **DIFFERING CONVENTION (eps cell not derived in the paper), SUSPECTED ($\beta$): batch rules not derived.** [tab:47, tab:58-59] give $\sqrt{m_D/m_B}$ for $\epsilon$ and $m_B/m_D$ for $(1-\beta)$, but the text derives only $\eta,k,\lambda$ [cdp:99-104], on a simplified iteration without $\epsilon$ [cdp:96]; the claim that the rule covers $\epsilon$ and momenta [rw:24] has no derivation in this paper. The $\eta$, $\epsilon$, $\beta$ and step cells [tab:40, 47, 58-59, 61] are Malladi's batch rule (`docs/papers/adaptive_sde.md` [sqrt_scaling:8-10]) with $\kappa=m_B/m_D$ (no change when $B$ and $D$ grow together, [cdp:151-154]). The paper argues "$\epsilon$ matches the gradient scale" for width [app:169, 179, 185]; its token-horizon rule deliberately changes the SNR [cdp:151-154]; extending the width argument to $D$ is the engine's assumption, not a stated principle. Under the engine's convention (keep $\epsilon/\sqrt{\hat v}$) the $\sqrt{m_D}$ factor keeps that ratio only if the compared root second moment grows as $\sqrt D$. Known: $\sqrt v$ has no explicit $D$ dependence at a given state, and stayed flat along $D$ at fixed loss on one toy (below); a longer or differently paced run can visit states of other noise scale, so neither is a theorem. Adam's step is exactly invariant under $(g,\epsilon)\to(cg,c\epsilon)$ (claim `adam_sde_scale_invariance`): that is the $\epsilon$ half. A batch change rescales only the noise [sqrt_scaling:39-47] (gradient RMS $\sqrt{A^2+\sigma^2/B}$), so the $\eta$ and step halves are Malladi's weak SDE limit, for Adam from matched states after a warm start [sqrt_scaling:14-38, 48-55]. On the family where its LR rule is a match (mean gradient $\propto D^{-1/2}$ at fixed one-sample noise) that limit under the engine's convention gives $D^0$. Not shown: that the factor loses loss in the paper's regime. Along $D$ on a fixed problem neither rule is a proved optimum, and the two are indistinguishable while $(\epsilon/\sqrt v)\sqrt{m_D}\ll1$ (its $\epsilon_b$ sweep spans $10^{-14}$-$10^{-7}$ [app:227-237]). Measured on the shipped path: $\sqrt v$ moves $-0.39$ to $-0.47$ octaves per batch doubling and $+0.01$ to $+0.07$ per token doubling (`docs/findings_log.md` 2026-10-29, 2026-11-23, `tests/test_rule_findings.py`). Both agree at fixed $D$.
6. **SUSPECTED, WD rule for unembedding unmarked.** The unembedding-weight WD factor $m_N$ [tab:54] and the unembedding LR factor $m_N^{-1}$ are in the "Unemb. weights" rows; the WD row carries no gray note, and CompleteP's table (with a 1/$m_N$ forward multiplier, LR $\times1$) has no unembedding WD row. The paper gives no derivation of the unembedding WD rule.
7. Cosmetic: "Concretetely" [app:152]; "would also have to had to be" [app:186]; "he search is initialised" [app:133]; the LR-grid caption of Fig. `suboptimality-of-lr-transfer` has garbled set elements ("$3.3\times,10^{-4}$") [app:48]; two figures share the label `fig:baseline-num-trials-vs-ce` [app:244, 251]; `\textcolor{gray}` with no argument [app:113]; the equation at [pm:33] uses $\mathrm{CP}_m$ while [pm:36] says $\mathrm{CP}_g$.
8. **SUSPECTED, WD rule inherited without re-derivation.** The table's weight-decay rule ($lambdapropto m_N$ for hidden and unembedding weights, PyTorch-style coupled decay) is inherited from CompleteP without a derivation in this paper; the paper only states the AdamW convention at [cdp:108-109].

### 9b. Discrepancies between this paper and our files

Compared with `docs/research/complete_d_p.md` (note) and `tests/references.py`.

2. **`docs/research/complete_d_p.md`, content "| Hidden biases / norms (incl. QK-norm) | ×1 | ×m_L^{α−1} |"** lists "Hidden biases / norms (incl. QK-norm)" for the LR row. The paper's table has no QK-norm row for LR, init or WD (only $\epsilon$, [tab:48]); including QK-norm in the hidden biases/norms LR row is the note's inference. `COMPLETE_D_P_TRANSFORMER` in `tests/references.py` therefore records no q_norm LR; its q_norm $\epsilon$ is the width part of [tab:48] (no $m_N$ factor), argued at [app:168-169].
3. **`docs/research/complete_d_p.md`, content "This is Euler–Maruyama for dΘ_t = −(1/(ησ))(g + λσΘ_t)dt + dW_t with step η² (θ_k ≈ Θ_{kη²})."** writes the SDE as $d\Theta_t=-\frac1{\eta\sigma}(\dots)dt+dW_t$; the paper prints no minus sign [cdp:98] (the note silently corrected it; see 9a item 2). `docs/research/complete_d_p.md`, content "the paper prints $k' = \kappa k — clearly a typo" correctly flags $k'=\kappa k$ as a typo (9a item 1).
4. **`docs/research/complete_d_p.md`, content "From Malladi et al.: 1−β ∝ κ, and ε ∝ σ ∝ κ^{-1/2}."**: "From Malladi et al.: $1-\beta\propto\kappa$, and $\epsilon\propto\sigma\propto\kappa^{-1/2}$." These batch rules for $\epsilon$ and $\beta$ are not derived in this paper's text (9a item 5; the $\epsilon$ rule is not derived and differs from the engine's convention there); they are consistent with the table [tab:47, tab:58]. `docs/research/complete_d_p.md`, content "The paper does not derive the $\epsilon$ or $\beta$ batch rules" acknowledges that only the table states them.
5. **`docs/research/complete_d_p.md`, content "init variance × c², LR × c, ε × c."**: "(multiplier $c$) $\equiv$ (init std $\times c$, LR $\times c$, $\epsilon\times c$)". The paper's wording is init variance $\times m_N^{2\gamma}$, LR $\times m_N^\gamma$, $\epsilon\times m_N$ [app:182]; the note's version assumes the $\epsilon$ factor is $m_N^\gamma$ (9a item 3).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`complete_d_p/sections/appendix.tex`:

```tex
As such, we effectively have that the gradient with respect to the width-shared parameters is also $\Theta(1)$ with width. % [app:168]
The scale of the AdamW $\epsilon$ should match the scale of the gradient \citep{yang2023tensorprogramsivbadaptive}, and so we have that the AdamW $\epsilon$ parameter for the width-shared multipliers should also be scaled as $\Theta(1)$ with width. % [app:169]
```
