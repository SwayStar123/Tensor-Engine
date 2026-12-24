# Extending μP: Spectral Conditions for Feature Learning Across Optimizers
arXiv 2602.20937v1 · Akshita Gupta, Marieme Ngom, Sam Foreman, Venkatram Vishwanath (the TeX uses the ICLR 2026 style with `\iclrfinalcopy`) · source: `references/papers/spectral_optimizers/iclr2026_preprint.tex` (the only TeX file with content; `math_commands.tex` holds macros). Lines 749-1086 are ICLR template boilerplate inside `comment`.

Anchor convention: `[P:N]` = line N of `iclr2026_preprint.tex`.

| What | Status in the paper |
|---|---|
| lr width laws (AdamW, LAMB, Sophia, Shampoo, Muon) | derived from one step, batch 1, linear MLP; AdamW/Sophia/LAMB with $\beta_1=\beta_2=\epsilon=0$ and weight decay dropped [P:507, P:626] |
| AdamW $\epsilon$, $\lambda$ | derived (norm matching) [P:531, P:534]; other optimizers by assertion [P:571, P:645] |
| depth | empirical only, no rule stated [P:1258] |

## 1. Scope and setting
- Model: linear MLP $\mathbf h_l=\mathbf W_l\mathbf h_{l-1}$, $\mathbf W_l\in\mathbb R^{n_l\times n_{l-1}}$, batch size 1 [P:197-203]; $n_{l-1}=1$ for input weights, $n_l=1$ for output weights [P:423]. Width is the only derived axis.
- Optimizers: AdamW, ADOPT, LAMB, Sophia, Shampoo, Muon [P:125].

## 2. Notation and definitions
- Update $\mathbf W^{(t+1)}=\mathbf W^{(t)}-\eta^{(t+1)}\Psi$ [P:209]; $\Psi$ per optimizer in Table `tab:Psi_table` [P:226-230].
- AdamW: $\Psi=\hat{\mathbf m}/(\sqrt{\hat{\mathbf v}}+\epsilon)+\lambda\mathbf W$: $\epsilon$ outside the root; $\lambda$ inside the parentheses, so decoupled from the moments and multiplied by $\eta$ (step $\eta\lambda\mathbf W$); $\beta_1,\beta_2$ are the retention factors, bias-corrected [P:493, P:499-500]. ADOPT: taken as AdamW up to update order [P:1153].
- LAMB: $\Psi=\frac{\phi(\|\mathbf W\|_F)}{\|\mathbf r+\lambda\mathbf W\|_F}(\mathbf r+\lambda\mathbf W)$, $\mathbf r=\hat{\mathbf m}/(\sqrt{\hat{\mathbf v}}+\epsilon)$; $\lambda$ inside the normalised direction [P:550-554]. $\phi$ is not specified; the derivation takes $\phi(x)=x$ [P:556].
- Sophia: $\text{clip}(\mathbf m/\max\{\gamma\mathbf h,\epsilon\},1)$ plus decoupled $\eta\lambda\mathbf W$; $\mathbf h$ a momentum estimate of the Hessian diagonal [P:615-620].
- Shampoo: $\mathbf L^{-1/4}\nabla\mathbf R^{-1/4}$, $\mathbf L,\mathbf R$ cumulative Gram sums from $\delta\mathbf I$; no weight decay [P:691-697].
- Muon: $\eta\sqrt{n_l/n_{l-1}}\,\mathbf O$, $\mathbf O=$ NewtonSchulz$(\mathbf B)$, $\mathbf B=\mu\mathbf B+\nabla$; no weight decay, no $\epsilon$ [P:1201-1207].
- $\mu$P as abc-parametrisation: $\mathbf W_l=n^{-a_l}[w]$, $w\sim\mathcal N(0,n^{-2b_l}\sigma^2)$, $\Delta\mathbf W_l=-\eta n^{-c}\Psi$ [P:244-246]. The derivation takes $b_l=0$, $\mathbf W_l=\sigma_l\tilde{\mathbf W}_l$ [P:339].

## 3. Assumptions
- Spectral conditions $\|\mathbf W_l\|_*,\|\Delta\mathbf W_l\|_*=\Theta(\sqrt{n_l/n_{l-1}})$ (C.2) [P:272-273], from Yang et al.'s spectral paper.
- A1 updates do not cancel [P:284-289]. A2 activations preserve the order of norms [P:294-298]. A3 $B=\Theta(1)$ with a $1/B$ per-sample alignment statement [P:303-307]; with larger batch at larger width they suggest the linear or square-root lr rule as heuristics [P:314].
- Remark 1: the batch-1 gradient is rank one, so $\|\nabla\|_*=\|\nabla\|_F$ [P:429]. Remark 2: $\|\nabla_{\mathbf W_l}\mathcal L\|_*=\Theta(\sqrt{n_{l-1}/n_l})$, $\|\nabla_{\mathbf h_l}\mathcal L\|_2=\Theta(1/\sqrt{n_l})$ [P:434].

## 4. Rules

### 4.1 Table `tab:MuP_table` [P:358-366] (black: this paper; red: Tensor Programs, TP5 Table 3)
| Row | Input | Output | Hidden | Cell is |
|---|---|---|---|---|
| Init. var. [P:360] | $1$ (red $1/n_{l-1}$) | $1$ (red $1/n_{l-1}^2$) | $1$ (red $1/n_{l-1}$) | variance of stored entries |
| Multiplier [P:361] | $1/\sqrt{n_{l-1}}$ (1) | $1/n_{l-1}$ (1) | $1/\sqrt{n_{l-1}}$ (1) | weight multiplier |
| AdamW / ADOPT [P:362] | $1$ (1) | $1/n_{l-1}$ (same) | $1/n_{l-1}$ (same) | lr |
| Sophia [P:363] | $1$ | $1/n_{l-1}$ | $1/n_{l-1}$ | lr |
| LAMB [P:364] | $1$ | $1$ | $1$ | lr |
| Shampoo [P:365] | $\sqrt{n_l}$ | $1/\sqrt{n_{l-1}}$ | $\sqrt{n_l/n_{l-1}}$ | lr |
| Muon (hidden only) [P:366] | NA | NA | $1$ | lr (with the $\sqrt{n_l/n_{l-1}}$ of $\Psi$ outside it) |

### 4.2 Result box [P:404-424]
$\sigma_l=\Theta\big(n_{l-1}^{-1/2}\min\{1,\sqrt{n_l/n_{l-1}}\}\big)$ for all. $\eta$: AdamW, ADOPT, Sophia $\Theta(1/n_{l-1})$ [P:411]; LAMB, Muon $\Theta(1)$ [P:416]; Shampoo $\Theta(\sqrt{n_l/n_{l-1}})$ [P:421].

### 4.3 $\epsilon$, $\lambda$, $\beta$, $\delta$
| HP | Rule | Anchor |
|---|---|---|
| AdamW $\beta_1,\beta_2$ | $\Theta(1)$, no scaling | [P:531] |
| AdamW $\epsilon$ | factor $1/n_l$ (match $\|\epsilon\mathbf 1\|_*$ to $\|\sqrt{\hat v}\|_*$); "no scaling if fixed at a very small value" | [P:531] |
| AdamW $\lambda$ | factor $n_{l-1}$ (match $\lambda\|\mathbf W\|_*$ to the sign step's $\Theta(\sqrt{n_ln_{l-1}})$); "consistent with Table 1" of CompleteP | [P:534] |
| LAMB $\epsilon,\lambda$ | as AdamW | [P:571] |
| Sophia $\epsilon,\lambda$ (and $\beta$: none) | as AdamW | [P:645] |
| Shampoo $\delta$ | $\Theta(1)$, "doesn't require any further scaling" | [P:721] |

## 5. Theorems
No theorem or lemma; one boxed Result (4.2).

## 6. Derivation logic
- AdamW: $\Delta\mathbf W$ reduces to signSGD; $\|\text{sign}\nabla\|_*\approx\|\cdot\|_F=\sqrt{n_ln_{l-1}}$, so $c_1=0,c_2=1$ [P:508-522].
- LAMB: $\|\mathbf W\|_F\approx\|\mathbf W\|_*$, $\|\mathbf r+\lambda\mathbf W\|_F=\Theta(\sqrt{n_ln_{l-1}})$, ratio $1/n_{l-1}$, then $c_1=c_2=0$ [P:556-571]. Insight: LAMB is "implicitly independent of width scaling" [P:574].
- Sophia: clip bounds each entry by 1, giving an upper bound $\frac1\gamma\Theta(\sqrt{n_ln_{l-1}})$, then as AdamW [P:636-644].
- Shampoo: sub-multiplicativity with $\delta=0$ on the rank-one gradient, $c_1=-1/2$, $c_2=1/2$ [P:704-719] (detail [P:1170-1192]).
- Muon: $\|\mathbf O\|_*=1$, so the built-in $\sqrt{n_l/n_{l-1}}$ already meets C.2, $c_1=c_2=0$ [P:1210-1219]; Jordan's original Muon (no factor) scales as Shampoo [P:1221].

## 7. Empirical claims (fitted / observed, not derived)
- NanoGPT, Tiny Shakespeare, width 128-2048, depth 8, batch 2, early stopping, AdamW/ADOPT/LAMB/Sophia/Shampoo, lr grid [P:1277-1300]. Minimum-loss lr by width 128/256/512/1024/2048: AdamW 2e-1, 2e-1, 2e-1, 2e-2, 2e-1 [P:1355-1357]; ADOPT 2e-2 then 7e-2 ×4 [P:1479-1481]; Shampoo 5e-3, 5e-3, 9e-3, 5e-3, 5e-3, with validation loss rising with width (2.63 to 3.36) [P:1843-1851]; Sophia 2e-2 throughout [P:1605]; LAMB 2e-2 then 2e-3 ×4 [P:1720-1722].
- Llama2, Wikitext-103, width 128-2048, depth 16, batch 192, 1026 steps, weight decay 0.1 [P:1930-1950] (the setup says width "256 (scaled to 2048)" [P:1933]; the tables start at 128). LAMB's minimum is 1e-2 at every width, its loss rising from 5.56 (width 512) to 6.01 (2048) [P:2105]; ADOPT 3e-1 at every width [P:2062]; Sophia 1e-1 [P:2148].
- Depth (NanoGPT, width 256, depth 2-64, "the implementation suggested in" TP6 and CompleteP [P:1257]): optimal lr stable for AdamW and Sophia only [P:1272].
- Whether $\epsilon$ or $\lambda$ were scaled with width in the experiments is not stated.

## 8. Reference code
None linked.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies
1. **VERIFIED, LAMB hidden lr.** The derivation takes $\|\mathbf W\|_F\approx\|\mathbf W\|_*$ [P:556], but at the paper's Gaussian init a hidden $n\times n$ matrix has $\|\mathbf W\|_*=\Theta(1)$, $\|\mathbf W\|_F=\Theta(\sqrt n)$. In the gradient-dominated regime it analyses ($\beta=\epsilon=0$, decay negligible) $\Psi_r=\text{sign}\nabla$ has rank one at batch 1, so $\|\Delta\mathbf W\|_*=\eta\|\mathbf W\|_F\|\Psi_r\|_*/\|\Psi_r\|_F=\eta\sqrt n$ and C.2 needs $\eta=\Theta(n^{-1/2})$, not $\Theta(1)$ [P:364, P:416]. This holds in the gradient-dominated regime ($\lambda$ below $\sqrt n$) only. Under the paper's own $\lambda\sim n_{l-1}$ in the trust ratio the hidden $\Theta(1)$ is correct, because the two false intermediates [P:556, P:559] cancel ($\|\mathbf W\|_F$ and $\|\mathbf r+\lambda\mathbf W\|_F$ are each too small by $\sqrt n$). Input ($n\times1$) and output ($1\times n$) weights have rank one, so their cells stand. `docs/papers/spectral.md:91` records the same $\sqrt{\min(n_l,n_{l-1})}$ correction for LARS-type ratios.
2. **VERIFIED, LAMB weight decay.** With $\lambda\propto n_{l-1}$ [P:534, P:571] a hidden layer has $\|\lambda\mathbf W\|_F=n^{3/2}\gg\|\mathbf r\|_F=n$, so $\|\mathbf r+\lambda\mathbf W\|_F=\Theta(\sqrt{n_ln_{l-1}})$ [P:559] is false ($n^{3/2}$ for hidden). The step is $\approx-\eta\mathbf W-(\eta/n)\mathbf r$: the gradient part is subleading only in Frobenius norm; its spectral norm is $\eta$, which meets C.2.
3. **SUSPECTED, table multiplier.** The lr cells size $\Delta$ of the effective $\mathbf W=\sigma\tilde{\mathbf W}$ [P:246, P:339, P:346], but the table lists $\sigma$ as a "multiplier" [P:361] with unit-variance stored weights. If the optimizer steps $\tilde{\mathbf W}$, as a multiplier implies, an Adam step of lr $1/n$ moves hidden $\mathbf W$ by $n^{-3/2}$ per entry instead of $1/n$. The cells are consistent with multiplier 1 and variance $\sigma_l^2$ (offered at [P:374]).
4. **VERIFIED, Shampoo $\delta$.** The nonzero eigenvalue of the one-step Gram sums is $\|\nabla\|_F^2=\Theta(n_{l-1}/n_l)$ ([P:434]); for input weights that is $1/n$, so a width-free $\delta$ [P:721] dominates it, the step tends to SGD's and the $\sqrt{n_l}$ lr [P:365] no longer meets C.2. Damping must scale as $n_{l-1}/n_l$ (Ishikawa-Karakida $d_{L,R}=1,0,-1$, `docs/papers/second_order_mup.md:59`). Only input weights are affected (the output is harmless, hidden agrees).
5. **VERIFIED, Sophia $\epsilon$ is not AdamW's** [P:645]. $\epsilon$ is compared with $\gamma\mathbf h$ [P:616], a curvature. For a linear MLP with squared loss a hidden Hessian diagonal entry is $(\partial h_L/\partial h_{l,i})^2h_{l-1,j}^2=\Theta(n^{-2})$, and likewise for input weights, so AdamW's $\epsilon\propto n^{-1}$ dominates $\gamma h$ at large width and $\mathbf h$ drops out. Only the output cell ($h=\Theta(1)$) agrees.
6. **VERIFIED, Sophia clipping.** "When $\gamma=1$, all the elements ... are clipped to 1" [P:649] does not follow from clip: an entry with $|m|<h$ stays below 1. The $1/\gamma$ in the bound [P:642] has no source either (clip bounds entries by 1 [P:637]); it is harmless at $\gamma=\Theta(1)$.
7. **VERIFIED, Muon scope.** The table marks input and output NA, "designed for hidden layers only" [P:366]; the result box gives Muon $\eta=\Theta(1)$ with $n_{l-1}=1$, $n_l=1$ included [P:414-423].
8. **VERIFIED (typos).** A3 applies $\Delta\mathbf W_l$ to $\mathbf h_l$, not $\mathbf h_{l-1}$ [P:306]. The Sophia spectral condition has $-\lambda\mathbf W$ inside the norm against $+\lambda\mathbf W$ in $\Psi$ [P:624, P:227]. The Llama2 AdamW table labels two rows $1\times10^{-1}$ [P:2024, P:2028].
9. **VERIFIED, lr stability claim.** "For AdamW ... the optimal learning rate stabilizes after a width of 128" [P:1267], but the NanoGPT minimum at width 1024 is at 2e-2 against 2e-1 elsewhere [P:1355-1357].

Checked and correct: AdamW lr $c=(0,1)$, $\epsilon\propto1/n_l$ and $\lambda\propto n_{l-1}$ by spectral-norm matching [P:522, P:531, P:534]; Shampoo lr (for rank-one $G=uv^\top$ and pseudo-inverse roots, $L^{-1/4}GR^{-1/4}=\hat u\hat v^\top$, so the upper bound is attained) [P:719]; Muon $c=0$ [P:1219].

### 9b. Against our files
Agreements:
- AdamW lr $1/n_{l-1}$ [P:362] and $\epsilon\propto1/n_l$ [P:531] equal Qiu et al.'s Adam column (`tests/references.py:551`: lr $(1,n^{-1},n^{-1})$, $\epsilon$ $(n^{-1},n^{-1},1)$); `CLAUDE.md:24-25` (ε tracks what it is added to).
- $\lambda\propto n_{l-1}$ with $\eta\propto1/n_{l-1}$ [P:534] keeps $\eta\lambda$ width-free, the engine's decay principle (`CLAUDE.md:26`; `tensor_engine/calculus.py:308-332`, written for coupled decay); CompleteP's hidden $\lambda\propto n$ is `tests/references.py:70`.
- Shampoo lr $\sqrt{n_l/n_{l-1}}$ [P:365] equals `tests/references.py:553` and `docs/papers/second_order_mup.md:52`.
- Muon's total coefficient $\sqrt{n_l/n_{l-1}}$ on $\mathbf O$ [P:1201, P:416] equals `tests/references.py:99-101` (`MUON_SPECTRAL`) and, for hidden, `:109`.

Engine run (compiled core; `parameterize(derive_for(mlp(biases=False), OPT), OPT)`; tuples are input, hidden, output): Adam lr $(1,n^{-1},n^{-1})$, $\epsilon$ $(n^{-1},n^{-1},1)$, wd $(1,n,n)$, init $(1,n^{-1/2},n^{-1})$; Shampoo lr $(n^{1/2},1,n^{-1/2})$ (preset and rank-one); Muon coefficient on $\mathbf O$ $(n^{1/2},1,n^{-1/2})$; LAMB lr $(1,n^{-1/2},1)$. All Adam, Shampoo-lr and Muon width cells agree.

Mismatches:
- LAMB lr: paper $\Theta(1)$ everywhere [P:364]; the engine derives hidden $n^{-1/2}$ (`tests/test_relative.py:90`), as in 9a.1 (gradient-dominated, $\lambda$ below $n^{1/2}$). Above that crossover decay dominates hidden weights and the paper's step is AdamW-$\mu$P (9a.1), a differing executed rule (next bullet).
- LAMB decay: the paper's sits inside the normalised direction with $\lambda$ as AdamW [P:550, P:571]; the engine decouples it and takes lr·wd = lr² (`tensor_engine/relative.py:30-33`), so wd follows the lr (`tests/test_relative.py:86`; premise `tensor_engine/relative.py:26-33`). A different executed rule.
- Shampoo damping: paper width-free $\delta$ [P:721]; Qiu et al. $(n^{-1},1,n)$ (`tests/references.py:553`, `docs/papers/precond_transfer.md:90`); the engine's damping follows the eigenvalue (`tensor_engine/calculus.py:2713-2715`): the rank-one engine $\epsilon$ $(n^{-1},1,n)$ equals Qiu; the full-rank preset's $(n^{-1},n^{-1},n)$ is outside the paper's batch-1 setting.
- Sophia and ADOPT: the engine has neither transform, so nothing is compared (Sophia $\epsilon$: 9a.5).
- Batch: the paper's linear / square-root heuristics [P:314] are not derived; the engine's batch rules come from its SDE factors (`CLAUDE.md:27`).

Resolution (independent derivation, 2026-12-24): Adam, Shampoo-lr and Muon width cells agree; LAMB lr is a paper error in the gradient-dominated regime and, under the paper's decay-dominated $\lambda$, a differing executed rule (engine decouples decay; crossover $\lambda\sim n^{1/2}$); width-free Shampoo $\delta$ is a paper error for input weights only; Sophia and ADOPT are out of scope.

## Literal TeX excerpts
`iclr2026_preprint.tex`:
```tex
AdamW / ADOPT & $\dfrac{\hat{\vecm}^{(t)}}{\sqrt{\hat{\vecv}^{(t)}} + \epsilon} + \lambda \matW_l^{(t)}$ \\ % [P:226]
Sophia & $\text{clip}\!\left(\dfrac{\vecm^{(t)}}{\max\{ \gamma \vech^{(t)}, \epsilon \}}, 1\right) + \lambda \matW_l^{(t)}$ \\ % [P:227]
LAMB & $\dfrac{\phi(||\matW_l^{(t)}||_\annot{F})}{||\vecr_l^{(t)} + \lambda \matW_l^{(t)}||_\annot{F}}\left(\vecr_l^{(t)} + \lambda \matW_l^{(t)}\right)$ \\ % [P:228]
Shampoo & $( \matL^{(t)} )^{-1/4} \; \nabla_{\matW_l^{(t)}} \mathcal{L} \; ( \matR^{(t)})^{-1/4}$ \\ % [P:229]
Muon & $\sqrt{\frac{n_l}{n_{l-1}}} \matO_l^{(t)}$\\ % [P:230]
    \item Scale the learning rate such that $\Delta \matW_l = - \eta \; n^{-c} \; \Psi( \{ \nabla_{\matW_l} \mathcal{L} \} )$ % [P:246]
    || \matW_l ||_{*} = \Theta \left( \sqrt{ \frac{n_l}{n_{l-1}} } \right) \quad \text{ and } \quad || \Delta \matW_l ||_{*} = \Theta \left( \sqrt{ \frac{n_l}{n_{l-1}} } \right), \quad \text{ for } \quad l = 1, 2, \hdots, L. % [P:272]
        \left\Vert \Delta \matW_l \vech_l( \vecx_i ) \right\Vert_2 = \Theta \left( \left\Vert \frac{1}{B} \Delta \matW_l^{(i)} \vech_l(\vecx_i) \right\Vert_2 \right). % [P:306]
Init. Var. & $1 \; \color{red}{(\tfrac{1}{n_{l-1}})}$ & $1 \; \color{red}{(\tfrac{1}{n^2_{l-1}})}$ & $1 \; \color{red}{(\tfrac{1}{n_{l-1}})}$ \\[0.2cm] % [P:360]
Multiplier & $\tfrac{1}{\sqrt{n_{l-1}}} \; \color{red}{(1)}$ & $\tfrac{1}{n_{l-1}} \; \color{red}{(1)}$ & $\tfrac{1}{\sqrt{n_{l-1}}} \; \color{red}{(1)}$ \\[0.2cm] % [P:361]
AdamW / ADOPT & $1 \; \color{red}{(1)}$ & $\tfrac{1}{n_{l-1}} \; \color{red}{(\tfrac{1}{n_{l-1}})}$ & $\tfrac{1}{n_{l-1}} \; \color{red}{(\tfrac{1}{n_{l-1}})}$ \\[0.2cm] % [P:362]
Sophia LR & $1 \; \color{red}{(-)}$ & $\tfrac{1}{n_{l-1}} \; \color{red}{(-)}$ & $\tfrac{1}{n_{l-1}} \; \color{red}{(-)}$ \\[0.2cm] % [P:363]
LAMB LR & $1 \; \color{red}{(-)}$ & $1 \; \color{red}{(-)}$ & $1 \; \color{red}{(-)}$ \\[0.2cm] % [P:364]
Shampoo LR & $\sqrt{n_l} \; \color{red}{(-)}$ & $\tfrac{1}{\sqrt{n_{l-1}}} \; \color{red}{(-)}$ & $\sqrt{\tfrac{n_l}{n_{l-1}}} \; \color{red}{(-)}$\\ % [P:365]
Muon LR (designed for hidden layers only) & NA & NA & $1 \; \color{red}{(-)}$\\ % [P:366]
\sigma_l = \Theta \left( \frac{1}{\sqrt{n_{l-1}}} \min \left\{ 1, \sqrt{\frac{n_l}{n_{l-1}}}\right\} \right); \quad \quad \quad \eta = \Theta \left( \frac{1}{n_{l-1}} \right), % [P:411]
\sigma_l = \Theta \left( \frac{1}{\sqrt{n_{l-1}}} \min \left\{ 1, \sqrt{\frac{n_l}{n_{l-1}}}\right\} \right); \quad \quad \quad \eta = \Theta \left( 1 \right), % [P:416]
\sigma_l = \Theta \left( \frac{1}{\sqrt{n_{l-1}}} \min \left\{ 1, \sqrt{\frac{n_l}{n_{l-1}}}\right\} \right); \quad \quad \quad \eta = \Theta \left( \sqrt{ \frac{n_l}{n_{l-1}} }\right), % [P:421]
where $n_{l-1} = 1$ for input weights and $n_l = 1$ for output weights. % [P:423]
For a linear MLP trained with a batch size of $1$, it can be shown using first order Taylor series expansion that $|| \nabla_{\matW_l} \mathcal{L}||_* = \Theta( \sqrt{\frac{n_{l-1}}{n_l}} )$ \citep[p. 9]{yang2023spectral}. Further, since $\nabla_{\matW_l} \mathcal{L}$ is a rank one matrix, $|| \nabla_{\matW_l} \mathcal{L}||_* = || \nabla_{\vech_l} \mathcal{L} ||_2 || \vech_{l-1} ||_2 = || \nabla_{\vech_l} \mathcal{L} ||_2 \Theta(\sqrt{n_{l-1}})$, using property (\ref{eqn:spec_frob_rank1}) and condition (\ref{eqn:feature_vec_mup}). Then, $|| \nabla_{\vech_l} \mathcal{L} ||_2 = \Theta(1/\sqrt{n_l})$. % [P:434]
\matW_l^{(t+1)} = \matW_l^{(t)} - \eta^{(t+1)} \left( \frac{\hat{\vecm}^{(t)}}{\sqrt{ \hat{\vecv}^{(t)} } + \epsilon} + \lambda \matW_l^{(t)} \right) % [P:493]
By fixing $c_1 = 0$ and $c_2 = 1$, the spectral scaling condition in eq.(\ref{eqn:LR_condition}) is satisfied. Therefore, the learning rate for AdamW should be scaled by a factor of $1/n_{l-1}$. Observe that this scaling is consistent with the $\mu$P derived using the tensor programming approach \citep[Table 3]{yang2021tuning}, and this equivalence is highlighted in Table \ref{tab:MuP_table}. Fig. \ref{fig:adamw_cc_loss} further validates our derivation via the coordinate check plots and the \enquote{wider is better} phenomenon observed in the plot on the right. \revised{Since the update rule of ADOPT is similar to AdamW, we discuss $\mu$P for ADOPT in Appendix \ref{sec:app_MuP_derivations}.} % [P:522]
Typically, HPs like $\beta_1$ and $\beta_2$ are width-independent and have $\Theta(1)$ order of magnitude. Thus, these parameters are not dominant when analyzing the momentum terms and do not require separate scaling rules. Similarly, the adaptive noise term $\epsilon$ requires no scaling if it is fixed at a very small value. However, empirical studies show that $\epsilon$ may affect the performance of $\mu$P under certain training regimes \citep{blake2025umup, dey2025don}. In such cases the scaling law for $\epsilon$ can be derived as follows. From (\ref{eqn:adamw_rule}), we observe that for the above scaling law to hold, the spectral norm of $\epsilon$ should have the same order of magnitude as the spectral norm of $\sqrt{ \hat{v}}$. Now, $|| \sqrt{\hat{v}} ||_* = || \nabla_{\matW_l} \mathcal{L} ||_* = \Theta( \sqrt{n_{l-1}/n_l} )$ and $|| \epsilon \mathbf{1}_{n_l \times n_{l-1}} ||_* \approx \epsilon || \mathbf{1}_{n_l \times n_{l-1}} ||_\annot{F} = \epsilon \Theta( \sqrt{n_l n_{l-1}} )$. Therefore, a factor of $\frac{1}{n_l}$ scales $\epsilon$ to the appropriate order of magnitude. % [P:531]
\revised{On the other hand, }for the derived $\mu$P scaling to hold for (\ref{eqn:adamw_rule}), the spectral norm of the weight decay term, $|| \lambda \matW_l ||_*$, must have the same order of magnitude as the spectral norm of the gradient term, which is $\Theta( \sqrt{n_l n_{l-1}} )$. Since, $|| \lambda \matW_l ||_* = \lambda || \matW_l ||_* = \lambda \Theta( \sqrt{n_l / n_{l-1}} )$, where the last equality follows from condition (\ref{eqn:spectral_cond}), then $\lambda$ should be scaled by a factor of $n_{l-1}$. The above results are consistent with Table 1 in \citep{dey2025don}. % [P:534]
From condition (\ref{eqn:spectral_cond}), we know $|| \matW_l ||_\annot{F} \approx || \matW_l ||_* = \Theta \left( \sqrt{ \frac{n_l }{n_{l-1}} } \right)$. Observe that the term in the denominator is the update rule for (\ref{eqn:adamw_rule}) and we can use the result in (\ref{eqn:adam_lamb_scale}) to determine its order of magnitude. Therefore, % [P:556]
|| \vecr_l + \lambda \matW_l ||_\annot{F} = \Theta \left( \sqrt{n_l n_{l-1}} \right) \quad \quad \text{ and } \quad \quad \frac{|| \matW_l ||_\annot{F}}{|| \vecr_l + \lambda \matW_l ||_\annot{F}} = \Theta\left( \frac{1}{n_{l-1}} \right). % [P:559]
where the second equality follows using the same reasoning as for AdamW. Then condition (\ref{eqn:LR_condition}) holds if $c_1 = c_2 = 0$.} \revised{Note that by invoking result (\ref{eqn:adam_lamb_scale}) from AdamW's analysis to determine the order of magnitude of $||\vecr_l + \lambda \matW_l ||_\annot{F}$ in (\ref{eqn:lamb_scale_intermediate}), we implicitly assume that the HPs $\lambda$ and $\epsilon$ have been appropriately scaled following the analysis in Section \ref{sec:MuP_Adamw}. Therefore, the HPs in (\ref{eqn:lamb}) follow the same scaling rule as (\ref{eqn:adamw_rule}). } % [P:571]
The above derivation suggests that the update rule for LAMB is implicitly independent of width scaling. Intuitively, this result holds because the layerwise gradient scaling in (\ref{eqn:lamb}) causes the effective learning rate to be different for each layer. % [P:574]
\frac{\vecm^{(t)}}{ \max{ \{ \gamma \vech^{(t)}, \epsilon \} } }, 1 \right) - \eta^{(t)} \lambda \matW_l^{(t)} % [P:616]
   \frac{\vecm^{(t)}}{ \max{ \{ \gamma \vech^{(t)}, \epsilon \} } }, 1 \right)  - \lambda \matW_l^{(t)} \right\Vert_* = \Theta \left( \sqrt{\frac{n_l}{n_{l-1}}} \right). % [P:624]
Observe that the clip$(\cdot, 1)$ bounds the coordinate-wise weight updates as, $| [ \Delta \matW_l ]_\annot{i, j} | \le 1$. Therefore, we can compute an upper bound for the Frobenius norm and get % [P:637]
   &\le \eta (n_l)^{-c_1} (n_{l-1})^{-c_2} \frac{1}{\gamma} \Theta( \sqrt{n_l n_{l-1}} ). % [P:642]
Then, eq. (\ref{eqn:LR_condition}) is satisfied by fixing $c_1 = 0$ and $c_2 = 1$, resulting in the same $\mu$P scaling as AdamW. % [P:644]
\revised{Note that the momentum terms $\beta_1$ and $\beta_2$ do not require any additional scaling because they have $\Theta(1)$, width-indepedent order of magnitude, where as the HPs $\lambda$ and $\epsilon$ follow the same scaling as the HPs of AdamW because Sophia and AdamW have the same $\mu$P scaling.} % [P:645]
Additionally, when $\gamma = 1$, all the elements in the weight update are clipped to $1$, and the upper bound holds exactly. Thus, we get the same scaling as AdamW. % [P:649]
\matW_l^{(t+1)} = \matW_l^{(t)} - \eta^{(t+1)} \left( \matL_l^{(t)} \right)^{-1/4} \nabla_{\matW_l} \mathcal{L} \left( \matR_l^{(t)} \right)^{-1/4} % [P:691]
\text{where for some } \delta>0, \quad \matL_l^{(t)} &= \matL_l^{(t-1)} + \nabla_{\matW_l} \mathcal{L} \cdot \nabla_{\matW_l} \mathcal{L}^\annot{T} \quad ; \quad \matL_l^{(0)} = \delta \matI \in \real^{n_l \times n_l} \\ % [P:696]
\quad \matR_l^{(t)} &= \matR_l^{(t-1)} + \nabla_{\matW_l} \mathcal{L}^\annot{T} \cdot \nabla_{\matW_l} \mathcal{L} \quad ; \quad \matR_l^{(0)} = \delta \matI \in \real^{ n_{l-1} \times n_{l-1} } % [P:697]
Note that the $\delta$ HP in (\ref{eqn:shampoo}) is akin to the momentum HPs in (\ref{eqn:adamw_rule}) and have a $\Theta(1)$ order of magnitude. Therefore, $\delta$ doesn't contribute to the calculations of $\matL_l$ and $\matR_l$, and it doesn't require any further scaling. % [P:721]
\matW_l^{(t+1)} = \matW_l^{(t)} - \eta^{(t+1)} \sqrt{\frac{n_l}{n_{l-1}}} \matO_l^{(t)} % [P:1201]
Then condition (\ref{eqn:LR_condition}) holds if $c_1 = c_2 = 0$. Fig. \ref{fig:app_muon_figs} demonstrates the zero-shot learning rate transfer as well as the "wider is better" phenomenon for Muon. % [P:1219]
Weight decay & 0.1 \\ % [P:1950]
```
