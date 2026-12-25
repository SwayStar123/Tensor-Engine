# Hyperparameter Scaling Laws Across MoE Sparsity
arXiv 2609.08690v1 · Changxin Tian, Kunlong Chen, Jia Liu, Ziqi Liu, Zhiqiang Zhang, Jun Zhou (Ling Team, Ant Group) · source: references/papers/moe_sparsity/main.tex (+ `sections/*.tex`)

Anchor convention: `[main:N]` = `main.tex:N`, `[intro:N]` = `sections/1-intro.tex:N`, `[meth:N]` = `sections/2-method.tex:N`, `[exp:N]` = `sections/3-experiments.tex:N`, `[app:N]` = `sections/8-appendix.tex:N`, `[concl:N]` = `sections/6-conclusion.tex:N`, all relative to `references/papers/moe_sparsity/`.

## 1. Scope and setting

- Question: how the optimal peak learning rate $\eta^*$ and global token batch $B^*$ of MoE pre-training move with scale and activation ratio [meth:18, meth:28-30].
- Backbone: hybrid linear-attention/MLA MoE, SwiGLU, RMSNorm with QK layer norm, sigmoid auxiliary-loss-free routing [app:25-28, app:34]; top-2 routing in the sweep [app:42].
- Fixed: Muon; init std 0.006 with chunk initialization $\alpha=3.0$; WSD schedule (1% warmup, final 10% exponential decay); weight decay 0.1 including normalization parameters; global-norm clipping 1.0; 4,096-token sequences [app:23, app:29-33]. Muon variant, betas, Adam $\epsilon$ and whether decay is decoupled are not stated; no muP multipliers or width-dependent init or lr are mentioned.
- Every law is an empirical fit; the appendix model explains only signs and the shared $B$ exponent [app:288].

## 2. Notation and definitions

- $N$ non-embedding parameters activated per token; $N_\text{tot}$ all non-embedding parameters; $D$ training tokens; $M$ analytic non-embedding forward+backward FLOPs per token [meth:9, app:43].
- $A=E_\text{act}/E_\text{tot}$ (experts activated per token over total experts), $C=MD$, not $6ND$ [meth:11-16].
- $\eta$ peak lr; $B$ global tokens per optimizer update [meth:18].
- Optimum: $\arg\min$ of validation cross-entropy over $(\eta,B)$ [meth:18, meth:28-30]; near-optimal = grid points within 0.1% of the minimum [exp:9, meth:33].

## 3. Assumptions

- Power law $h^*=aX^b$, assumed following prior work [meth:35-38].
- Shared base exponent across $A$ and a separable factor $A^{\delta_h}$: a working hypothesis selected by grouped cross-validation [meth:240, exp:69].
- Appendix model: balanced routing, independent samples, local noise model [app:217, app:288].

## 4. Rules / parameterization tables

Fitted laws, $h^*=k_hX^{\gamma_h}A^{\delta_h}$ [meth:223], least squares in log space on near-optimal points [exp:9]; $C$ in non-embedding training FLOPs, $D$, $B$ in tokens [exp:26].

| quantity | $X$ | $k_h$ | $\gamma_h$ | $\delta_h$ | RMSE / $R^2$ (base-2 log, in-sample) | status |
|---|---|---|---|---|---|---|
| $\eta^*$ (Muon peak lr) | $C$ | 0.8343 | $-0.1385$ | $+0.1361$ | 0.2463 / 0.7188 [app:201] | fit [exp:20] |
| $B^*$ (tokens) | $D$ | 6.4765 | $+0.5181$ | $-0.0841$ | 0.2765 / 0.7630 [app:203] | fit [exp:21] |

- Fit range: $A\in\{1,1/4,1/16,1/32\}$, six scales $N=$ 10M to 324M, $N_\text{tot}$ up to 6.2B, $D=$ 4.6B to 52.9B, $C=3\times10^{17}$ to $10^{20}$; 24 (scale, $A$) configurations, one $D$ per scale [app:42, app:76-109].
- Grid: $\eta\in\{5,7,10,14,20,28,40,56\}\times10^{-4}$, $B\in\{2^{17},\dots,2^{23}\}$; clearly poor runs are stopped early, so surfaces need not be full [app:42].
- Runs: 1,800 pre-training runs, about $2\times10^{13}$ tokens, 200,000 H800 GPU-hours [intro:28]; no repeated seeds of the full grid [concl:8].
- Held out: $N=324$M, $N_\text{tot}=12$B (12.2B in the grid table [app:111]), $A=1/64$, $D=159$B, $C=3\times10^{20}$, grid $\eta\in\{3.6,\dots,20\}\times10^{-4}$, $B\in\{2^{19},\dots,2^{23}\}$ [exp:80, app:42].
- Grouped out-of-fold errors (mean over held-out groups of the median $|\log_2|$ ratio [exp:35]), LONO / LOAO: multiplicative BS 0.282/0.221, LR 0.176/0.153 [exp:63]; scale-only BS 0.295/0.271, LR 0.316/0.355 [exp:59].

| other rule | value | status |
|---|---|---|
| base lr variable | $C$, "nearly unchanged" across $M/D$ splits at fixed $C$ [meth:147] | empirical; splits and run counts not listed |
| base batch variable | $D$, not $C$ or $N$ [meth:153] | empirical |
| expert granularity at fixed $A$ | $(2,64,384)\to(4,128,192)$: optima unchanged [exp:149, exp:152] | one comparison, $D=4.56$B |
| init std, weight decay | 0.006, 0.1 at every scale [app:29, app:32] | fixed, not studied |
| warmup, decay | 1%, 10% fractions of the run [app:31] | fixed, not studied |

Appendix model (derivation of signs, not of coefficients):

| statement | form | status |
|---|---|---|
| expert gradient noise | $\mathrm{Var}(\hat g_e)\propto1/(AB)$: each expert sees about $AB$ tokens [app:217-220] | assumed |
| loss model | $\Delta\mathcal L\simeq c_\text{step}(B/D)^p+c_\text{shared}B^{-q}+c_\text{expert}(AB)^{-q}$, all constants positive [app:227-229] | posited |
| batch | $B^*\propto D^{p/(p+q)}$, $\gamma_B=p/(p+q)$ [app:237-245]; $-1<\delta_B(A)=-\frac{q}{p+q}\frac{c_\text{expert}A^{-q}}{c_\text{shared}+c_\text{expert}A^{-q}}<0$ [app:251-254] | derived from the posited loss |
| lr | $\eta^*\propto(AB^*)^\rho$, $0<\rho\le1$, so $\delta_\eta=\rho(1+\delta_B)>0$ [app:269-270, app:283] | posited, $\rho$ undetermined |

## 5. Theorems, lemmas, propositions, corollaries

None.

## 6. Derivation logic / heuristics

- Controlled comparisons show minima still move with $A$ at matched $N$ or $N_\text{tot}$ [meth:78], and $B^*$ moves with $A$ at fixed $D$, $N$, $C$ [meth:80].
- Variable selection by figures: $C$ for lr, $D$ for batch [meth:147, meth:153]; then per-$A$ slice fits whose exponents scatter around a mean [meth:171-174].
- Appendix B.1: minimising the posited loss over $B$ gives $B^{*\,p+q}\propto(c_\text{shared}+c_\text{expert}A^{-q})D^p$ [app:237-242] (checked: it follows). B.2: lr from the noise scale $\eta/(AB)$ [app:264].
- Base lr scaling in $C$ is left empirical [app:288].

## 7. Empirical claims

- Held-out predictions [exp:122-136]: ours $\eta=6.92\times10^{-4}$, $B=5.84\times10^6$; training-loss gaps vs ours (per mille) DeepSeek 7.22 published / 1.37 refitted, Step Law 9.02 / 1.03. Same-sample refits: DeepSeek $\eta=1.6763C^{-0.1619}$, $B=182.9951C^{0.2038}$; Step $\eta=0.0638N_\text{tot}^{-0.1743}D^{-0.0084}$, $B=5.2828D^{0.5345}$. All ten predicted values reproduce from the printed formulas to rounding (ours lr gives 6.91).
- Other families (full fit) [app:182-196]: scale only $\eta=0.8704C^{-0.1463}$, $B=1.4827D^{0.5894}$; additive and log-interaction coefficients in the appendix table. Additive is best in-sample [app:170].
- Sparsity control $A:1/32\to1/16$ (active experts 2 to 4): both optima reported to move down [exp:152].

## 8. Reference code pointers

None; only Megatron-LM is linked [app:11].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. VERIFIED. The sparsity control's lr direction contradicts the law. The text says raising $A$ from $1/32$ to $1/16$ lowers both $\eta^*$ and $B^*$, "consistent with" the laws [exp:152]; $\delta_\eta=+0.1361$ raises $\eta^*$ by $2^{0.1361}=1.099$. The extra active experts also raise $C=MD$: taking $M$ up by at most the activated-parameter ratio, $\le1.59$ (about 10M plus two experts of $10\cdot3\cdot256\cdot384=2.95$M each [app:54]; assumes the non-expert part costs no fewer FLOPs per parameter), the net is $1.099\cdot1.59^{-0.1385}=1.03>1$; a fall needs $M$ up by more than $2^{0.1361/0.1385}=1.98$. The $B$ direction ($\times0.94$) agrees.
2. VERIFIED (collinearity). In the listed grid $\log D$ and $\log C$ (and $N$) move together: over the six budgets [app:76, app:82, app:88, app:94, app:100, app:106] corr$(\log C,\log D)=0.9997$, $D\propto C^{0.419}$ to $0.051$ in $\log_2$ (rounded table values), so $B\propto D^{0.518}$ and $B\propto C^{0.217}$ differ by under 3%. The preference of $D$ over $C$ for $B$, and of $C$ over $D$ for $\eta$, must rest on the $M/D$ variation [meth:146], whose configurations are not tabulated.
3. VERIFIED (contradiction). The optimum is defined on validation loss [meth:18, concl:5], but the held-out grid search and the reported gaps use training loss [exp:102, exp:107].
4. VERIFIED (wording). "Outperforms alternative functional forms" [main:54]: log interaction is better for LOAO lr (0.150 vs 0.153) [exp:61-63] and additive is better in-sample [app:170].
5. SUSPECTED. Read across $D$, $\eta^*\propto(AB^*)^\rho$ with $B^*\propto D^{p/(p+q)}$ [app:242, app:269] makes $\eta^*$ grow with $D$, opposite to the fitted $C^{-0.1385}$; it can only be meant at fixed $D$ (the paper leaves $C$ scaling empirical [app:288]). With $\delta_B=-0.0841$, $\delta_\eta=0.1361$ needs $\rho=0.149$.
6. SUSPECTED. The tabulated grids give at most $24\cdot56+30+3\cdot56=1542$ (controls taken on the main grid) runs against 1,800 [app:42, app:121]; the rest may be untabulated runs, e.g. $M/D$ splits or the 80M, $A=1/64$, 20B-token comparison [intro:18].
7. SUSPECTED (omission). How near-optimal points are reduced to fit targets is not specified, and the additive family cannot be fitted by the stated log-linear least squares [exp:9].

### 9b. Discrepancies between this paper and our files

- `tensor_engine/` and `docs/research/` do not cite the paper.
- `docs/papers/complete_mue.md:181` and `:200` (Complete-muE: lr correction across activated-expert counts cancels, LR/WD optima stay aligned) vs $\eta^*\propto A^{0.136}$ here [exp:20]. Different variation: this paper's fit changes $E_\text{tot}$ at $E_\text{act}=2$ [app:42].
- `CLAUDE.md` recipe step 7 (experts see $B\cdot a/N$) matches the exposure $AB$ [app:217].
- `docs/papers/power_lines.md:59` ($B_\text{opt}\propto D^{0.383}$, AdamW) vs $D^{0.518}$ here (Muon) [exp:21].
- Engine comparison (`MOE_SPARSITY`, `tests/test_optimizer_references.py::test_moe_expert_exposure`): the appendix premise that an expert sees $AB$ tokens [app:217] is the engine's routed exposure $k/N$ (experts$^{-1}$ at fixed $k$). The fitted global laws are not coefficients: the batch is an engine input axis, and one global lr mixes shared groups (no $A$ dependence) with routed ones; the posited $\rho\in(0,1]$ [app:269-270] is $\tfrac12$ per routed group on the engine's noise-dominated family, against a fitted global $\delta_\eta/(1+\delta_B)\approx0.149$ (our arithmetic), between the two groups' values. Not a test.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`moe_sparsity/main.tex`:
```tex
\abstract{Mixture-of-Experts (MoE) models expand model capacity without a proportional increase in training compute, but increasing sparsity makes reliable hyperparameter transfer challenging. In this work, we show that conventional hyperparameter scaling laws are insufficient for ultra-sparse MoEs: the optimal learning rate and batch size vary with activation ratio, and these shifts cannot be explained by either total or activated parameter count alone. To characterize this dependence, we conduct {1,800 pre-training runs} spanning six activated-parameter scales and models with up to 6B total non-embedding parameters, processing approximately 20 trillion tokens at a cost of {200,000 equivalent H800 GPU-hours}. % [main:52]
Our results reconcile conflicting findings in prior work by revealing two scaling regimes. At fixed sparsity, the optimal batch size follows a power-law relationship with training tokens $D$, whereas the optimal learning rate scales with training compute $C$ and remains robust to the allocation between model size and data. Across sparsity levels, the activation ratio $A$ enters both relationships as an additional multiplicative power-law factor. These observations lead to unified hyperparameter scaling laws that transfer across MoE sparsity levels. % [main:53]
Large-scale evaluation shows that the scaling form outperforms alternative functional forms. On a held-out ultra-sparse MoE with 12B total parameters and only 1/64 of its experts activated, the predicted hyperparameters remain close to the observed optima, supporting joint extrapolation across model scale and sparsity. Further experiments demonstrate transfer across expert granularities and isolate the effect of activation ratio from that of total expert count. % [main:54]
```
`moe_sparsity/sections/1-intro.tex`:
```tex
\caption{Sparsity-dependent hyperparameter shifts and our unified hyperparameter scaling laws for MoE. (a) At 80M activated parameters and 20B training tokens, the dense model and the $A=1/64$ MoE prefer different learning rates and batch sizes. (b) Our laws predict the optimal learning rate from $(C,A)$ and batch size from $(D,A)$.} % [intro:18]
To address this gap, we conduct \textbf{1,800 pre-training runs}, systematically varying the activated non-embedding parameter count $N$, total non-embedding parameter count $N_{\mathrm{tot}}$, activation ratio $A$, and number of training tokens $D$. The experiments span six activated-parameter scales from approximately 10M to 324M and reach 6B total non-embedding parameters, processing approximately 20 trillion tokens at a cost of \textbf{200,000 equivalent H800 GPU-hours}. For each configuration, we analytically compute the non-embedding FLOPs per token $M$ and define training compute as $C=MD$. At fixed sparsity, the optimal batch size and learning rate follow power laws in $D$ and $C$, respectively. Across sparsity levels, $A$ modifies their prefactors through a multiplicative power law. These findings yield the unified form $h^*(X,A)=k_hX^{\gamma_h}A^{\delta_h}$, which we compare with alternative forms using large-scale experimental data. On a frozen target with 324M activated parameters and 12B total parameters, the law jointly extrapolates beyond the fitting ranges in $A$, $D$, and $C$, outperforming existing scaling laws~\citep{bi2024deepseek, li2025predictable} and predicting the hyperparameters closest to the observed optima. % [intro:28]
```
`moe_sparsity/sections/2-method.tex`:
```tex
We formalize optimal hyperparameter selection for MoEs across sparsity levels. Let $N$ denote the number of non-embedding parameters activated per token, $N_{\mathrm{tot}}$ the total number of non-embedding parameters, $D$ the number of training tokens, and $M$ the analytically computed non-embedding FLOPs per token for each architecture. We further denote the number of experts activated per token and the total number of experts by $E_{\mathrm{act}}$ and $E_{\mathrm{tot}}$, respectively, and define % [meth:9]
A \equiv \frac{E_{\mathrm{act}}}{E_{\mathrm{tot}}}, % [meth:11]
C \equiv MD, % [meth:13]
where a smaller $A$ indicates a sparser model. Following previous studies~\citep{deepseekai2024deepseekv3technicalreport,tian2026towards}, we compute training compute as $C=MD$ rather than using the approximation $C\approx6ND$~\citep{kaplan2020scaling}. Thus, $C$ denotes the analytically computed non-embedding training FLOPs, while $N$ remains a parameter-scale descriptor and candidate predictive variable. % [meth:16]
Let $\eta$ denote the peak learning rate under a fixed schedule and $B$ the global number of tokens processed per optimizer update. Holding the architecture family, data distribution, and all remaining training choices fixed, we write the validation cross-entropy after training on $D$ tokens as % [meth:18]
\operatorname*{arg\,min}_{\eta,\,B} % [meth:28]
\mathcal{L}\!\left(\eta,B % [meth:29]
\mid N,N_{\mathrm{tot}},M,D,A\right). % [meth:30]
Equation~\eqref{eq:optimal-moe-hyperparameters} defines the conceptual joint optimum over the two-dimensional LR--BS space. Because a finite grid does not directly reveal the continuous optimum, subsequent quantitative analyses consider both the observed optimum and the near-optimal set to reduce the effect of noise. Following prior work~\citep{bi2024deepseek}, we prespecify a default threshold of 0.1\% and regard the hyperparameters of model configurations whose generalization error is no more than this threshold above the minimum as near-optimal. This formulation extends standard hyperparameter-scaling setups~\citep{li2025predictable,ludziejewski2025joint,zhou2026set} by making MoE sparsity explicit. It does not assume in advance which scale variables best explain variation in $(\eta^*,B^*)$; we compare the predictive power of the candidate variables empirically in Section~\ref{sec:hyperparameter-scaling-laws}. % [meth:33]
Following the power-law assumption adopted in prior hyperparameter-scaling studies~\citep{bi2024deepseek,li2025predictable,ludziejewski2025joint,tian2026towards}, we model the relation between an optimal hyperparameter $h^*$ and its corresponding scale variable $X$ as % [meth:35]
h^*(X)=aX^b, % [meth:37]
{To isolate the effects of model scale, training horizon, and sparsity, we construct six model scales and systematically vary $N$, $N_{\mathrm{tot}}$, $D$, and $A\in\{1,1/4,1/16,1/32\}$. The main scaling sweep uses the same mixed pre-training data, 4,096-token sequences, a hybrid linear-attention/MLA backbone~\citep{qin2023transnormerllm,deepseekai2024deepseekv3technicalreport,li2026ling}, and the Muon optimizer~\citep{liu2025muon}. Further details are provided in Appendix~\ref{sec:additional-experimental-details}.} % [meth:45]
{For each experimental group, we search the peak learning rate $\eta$ and global token batch size $B$. Here, $B$ denotes the number of tokens processed per optimizer update. All fitting scales and activation ratios share the main grid listed in Table~\ref{tab:model-scale-grid}, while the final held-out configuration uses a separate search grid. Training follows a warmup--stable--decay (WSD) schedule~\citep{hu2024minicpm}: after a 1\% warmup, the learning rate remains at its peak before a final 10\% exponential decay. The complete model grid, compute budgets, and implementation controls are reported in Section~\ref{sec:model-configurations}.} % [meth:47]
Existing studies agree that model scale affects the optimal learning rate, but disagree on whether the relevant scale is the activated parameter count~\citep{ludziejewski2025joint} or the total parameter count~\citep{li2025predictable}. We first fix the batch size and test whether alignment by either parameter count removes the learning-rate shifts across sparsity levels. As shown in Figure~\ref{fig:parameter-count-learning-rate}, the curve minima still shift across activation ratios at matched activated parameter count $N$ (left). Alignment by total parameter count $N_{\mathrm{tot}}$ likewise fails to remove the shift (right). Thus, neither parameter count alone explains the variation in the optimal learning rate. % [meth:78]
The appropriate scale variable for predicting the optimal batch size is similarly unsettled: some studies model it as a function of compute $C$~\citep{bi2024deepseek,team2025every}, while others tie it primarily to the number of training tokens $D$~\citep{li2025predictable}. Figure~\ref{fig:parameter-count-batch-size} shows that, at a fixed learning rate, neither variable provides a unified explanation of the optimal batch size across sparsity levels. Even when $D$, $N$, and total training compute $C=MD$ are held fixed, $B^*$ still varies with $A$ (left). Thus, neither training tokens nor compute alone explains the optimal batch size. Alignment by total parameter count $N_{\mathrm{tot}}$ leads to the same conclusion (right). % [meth:80]
At fixed sparsity, existing studies make different assumptions about the base scale of the optimal learning rate: some model it jointly with $N$ and $D$~\citep{bjorck2025scaling,li2025predictable}, whereas others use training compute $C$ directly~\citep{bi2024deepseek,team2025every}. Under our definition $C=MD$, the key question is whether $\eta^*$ remains sensitive to the allocation between per-token compute $M$ and training duration $D$ at fixed $C$. We retain $N$ as a parameter-count baseline, compare $N$, $D$, and $C$ as explanatory variables, and vary the $M/D$ allocation while holding $C$ fixed. % [meth:146]
Figure~\ref{fig:lr-variable-comparison} shows that neither $N$ nor $D$ alone organizes the optimal learning rates across configurations, whereas $C$ provides a clearer relation. Moreover, at the same $C$, the optimal learning rate remains nearly unchanged despite large differences in the allocation of $M$ and $D$. As shown in Figure~\ref{fig:lr-compute-power-law}, $\eta^*$ follows a stable power law in $C$ on the representative $A=1/32$ slice. Using $C$ in place of the separate variables $N$ and $D$ reduces the model degrees of freedom, making the scaling relation more stable and easier to fit. % [meth:147]
Figure~\ref{fig:bs-variable-comparison} shows that $B^*$ is organized primarily by $D$, while neither $N$ nor $C$ yields a comparably stable relation. On the representative $A=1/32$ slice, $B^*$ follows a stable power law in $D$, as shown in Figure~\ref{fig:bs-data-power-law}. Thus, longer training horizons favor larger global token batches, consistent with prior observations~\citep{li2025predictable,bergsma2026power}. % [meth:153]
To characterize how sparsity modifies these relations, we fit a separate scaling curve at each observed slice $A\in\{1,1/4,1/16,1/32\}$, compare the fitted coefficients, and analyze how the estimated optimal hyperparameters vary with $A$ at fixed $C$ or $D$. % [meth:171]
Figure~\ref{fig:sparsity-dependencies-lr} summarizes the fitted coefficients across activation ratios. The learning-rate exponents $b_\eta(A)$ fluctuate around their mean, while at fixed $C$, $\log\eta^*$ is approximately linear in $\log_2 A$, equivalently $\eta^*\propto A^{\delta_\eta}$. Appendix Figure~\ref{fig:appendix-lr-sparsity-slices} shows the corresponding relationship across three additional fixed-compute slices. These descriptive results suggest that sparsity may act primarily through a multiplicative prefactor correction. Because a smaller $A$ yields a lower optimal learning rate, the candidate multiplicative model has $\delta_\eta>0$. % [meth:173]
Batch size exhibits the same pattern but shifts in the opposite direction. In Figure~\ref{fig:sparsity-dependencies-bs}, the fitted exponents $b_B(A)$ likewise fluctuate around their mean, while at fixed $D$, $\log B^*$ is approximately linear in $\log_2 A$, equivalently $B^*\propto A^{\delta_B}$. Because a smaller $A$ yields a larger optimal batch size, the candidate multiplicative model has $\delta_B<0$. Appendix Figure~\ref{fig:appendix-bs-sparsity-slices} shows the corresponding relationship across three fixed-token slices. This trend is qualitatively consistent with prior observations~\citep{team2025every,ludziejewski2025joint}. % [meth:174]
= k_h X^{\gamma_h} A^{\delta_h}, % [meth:223]
\eta^*(C,A) &= k_\eta C^{\gamma_\eta} A^{\delta_\eta}, % [meth:235]
B^*(D,A) &= k_B D^{\gamma_B} A^{\delta_B}. % [meth:237]
These formulations clearly separate the base power laws at fixed sparsity from the multiplicative sparsity corrections. The exponents $\gamma_\eta$ and $\gamma_B$ describe scaling with compute and training tokens, respectively, while $\delta_\eta$ and $\delta_B$ measure sensitivity to the activation ratio. The shared-exponent assumption is motivated by the preceding slice trends rather than established by the plots alone. Subsequent analysis compares it with a more flexible interaction form and uses grouped out-of-fold prediction to determine which functional form is better supported by the experimental results. % [meth:240]
```
`moe_sparsity/sections/3-experiments.tex`:
```tex
The formal analysis uses only development data at $A\in\{1,1/4,1/16,1/32\}$ across the six activated-parameter scales. Functional-family selection, grouped cross-validation, and final coefficient fitting are all restricted to this set. Throughout fitting, cross-validation, fixed-$C$ slicing, and held-out evaluation, compute is obtained from the configuration-specific analytical value as $C=MD$. Following prior work, we prespecify a default threshold of $0.1\%$ and define the near-optimal set for each LR--BS loss surface as the observed grid points whose losses are no more than this threshold above the observed minimum, reducing sensitivity to noise in any single grid optimum. We transform each power law into a linear form in log space and fit its parameters by least squares. Appendix~\ref{sec:model-configurations} provides the complete experimental design. % [exp:9]
Learning rate $\eta$ & $(C,A)$ & $0.8343$ & $-0.1385$ & $0.1361$ \\ % [exp:20]
Batch size $B$ & $(D,A)$ & $6.4765$ & $0.5181$ & $-0.0841$ \\ % [exp:21]
Table~\ref{tab:fitted-law-coefficients} summarizes the fitted coefficients of the two laws. Here, $C=MD$ is measured in non-embedding training FLOPs, while $D$ and $B$ are measured in tokens; the coefficient values therefore depend on these units. The multiplicative sparsity exponents $\delta_\eta>0$ and $\delta_B<0$ show that decreasing $A$ lowers the optimal learning rate and increases the optimal batch size. % [exp:26]
The purpose of LOAO and LONO is to evaluate which candidate functional family best captures the scaling of the estimated optimal hyperparameter coordinates, rather than to predict validation loss. We therefore use the absolute log-ratio errors in LR and BS as the primary metrics, while practical loss differences are evaluated separately on the final held-out target in Section~\ref{sec:heldout-extrapolation}. To prevent information leakage, we construct each fold at the loss-surface level and use only the training split to extract optima and estimate coefficients. For each hyperparameter $h$, let $\mathcal G$ denote the set of held-out groups and $s$ index the eligible loss surfaces. We define the overall error as the equally weighted mean of the median absolute $\log_2$-ratio error within each group: % [exp:35]
Scale only & $kX^\gamma$ & 2 & $0.295/0.271$ & $0.316/0.355$ \\ % [exp:59]
Log interaction & $kX^{\beta_X+\beta_{XA}\log_2 A}A^{\beta_A}$ & 4 & $0.307/{0.238}$ & $0.205/\mathbf{0.150}$ \\ % [exp:61]
Multiplicative (Ours, selected) & $kX^\gamma A^\delta$ & 3 & $\mathbf{0.282}/\mathbf{0.221}$ & $\mathbf{0.176}/0.153$ \\ % [exp:63]
To validate the functional form in Equation~\eqref{eq:symbolic-hyperparameter-law}, Table~\ref{tab:candidate-functional-families} compares four candidate families, scale only, additive, log interaction, and multiplicative, using identical target loss surfaces and grouped folds. The log-interaction family allows the scaling exponent to vary with $A$. For LR, all three $A$-aware families outperform the scale-only law under both cross-validation schemes; for BS, the differences among candidate families are smaller and vary with the grouping scheme. The multiplicative law has the lowest point estimate on three of the four error measures, while log interaction is marginally lower for LR under LOAO ($0.150$ versus $0.153$), indicating similar predictive performance. The left and middle columns of Figure~\ref{fig:joint-law-validation} show the held-out $A=1/32$ LOAO fold and the held-out 158M LONO fold, respectively; the right column summarizes the out-of-fold errors and conditional 95\% paired surface-cluster bootstrap intervals for all four families. Given their comparable predictive performance, we select the multiplicative law as our working model because it uses one fewer parameter and offers a simpler interpretation. Fitted coefficients for the three $A$-aware candidate families are reported in Appendix~\ref{sec:appendix-extrapolation-ablation}. % [exp:69]
The final held-out target has $N=324\mathrm{M}$ activated parameters and $N_{\mathrm{tot}}=12\mathrm{B}$ total parameters, with $A=1/64$ and $D=159\mathrm{B}$ training tokens. Its analytical $M$ gives a training compute of $C=MD=3\times10^{20}$ FLOPs. While $N$ is the largest scale observed in the fitting set, $A$, $D$, and $C$ all lie beyond their fitting ranges. The target losses are excluded from functional-family selection, cross-validation, and coefficient fitting until the prediction coordinates are frozen. The pre-specified grid in the holdout row of Appendix Table~\ref{tab:model-scale-grid} serves as the search reference. % [exp:80]
\caption{Training and validation loss surfaces for the held-out joint-extrapolation target. The left panel shows the training loss used for the grid search, and the right panel shows the validation loss. All predictions are frozen before inspection of the held-out losses: the star marks our prediction, and the other markers show predictions from the comparison laws.} % [exp:102]
Table~\ref{tab:heldout-12b-comparison} reports each method's exact predicted settings, frozen before inspection of the held-out losses, together with their gaps relative to our predicted setting. Figure~\ref{fig:hold-out} shows where these predictions lie on the training and validation loss surfaces. For method $m$, the relative training loss gap in per mille is defined as $1000(\widehat{\mathcal L}_m-\widehat{\mathcal L}_{\mathrm{ours}})/\widehat{\mathcal L}_{\mathrm{ours}}$. Results are reported separately for published-coefficient transfer and for refitting on the same samples used by our method. Further limitations are discussed in Section~\ref{sec:limitations}. % [exp:107]
& \makecell[l]{$\eta^*=0.3118C^{-0.1250}$\\$B^*=0.2920C^{0.3271}$} % [exp:121]
& $8.59\times10^{-4}$ & $1.46\times10^6$ & 7.22 \textperthousand \\ % [exp:122]
& \makecell[l]{$\eta^*=1.6763C^{-0.1619}$\\$B^*=182.9951C^{0.2038}$} % [exp:124]
& $8.11\times10^{-4}$ & $2.73\times10^6$ & 1.37 \textperthousand \\ % [exp:125]
& \makecell[l]{$\eta^*=1.7900N_{\mathrm{tot}}^{-0.7130}D^{0.3070}$\\$B^*=0.5800D^{0.5710}$} % [exp:128]
& $3.20\times10^{-4}$ & $1.44\times10^6$ & 9.02 \textperthousand \\ % [exp:129]
& \makecell[l]{$\eta^*=0.0638 N_{\mathrm{tot}}^{-0.1743}D^{-0.0084}$\\$B^*=5.2828D^{0.5345}$} % [exp:131]
& $8.99\times10^{-4}$ & $5.13\times10^6$ & 1.03 \textperthousand \\ % [exp:132]
& \makecell[l]{$\eta^*=0.8343 C^{-0.1385} A^{0.1361}$\\$B^*=6.4765 D^{0.5181} A^{-0.0841}$} % [exp:135]
& $6.92\times10^{-4}$ & $5.84\times10^6$ & -- \\ % [exp:136]
All three configurations share the backbone of the approximately 10M-activated-parameter configuration in the main sweep and are trained on $D=4.56\mathrm{B}$ tokens. Here, ``10M'' labels the backbone configuration rather than an exactly matched activated parameter count across the three controls. The reference configuration is $(E_{\mathrm{act}},E_{\mathrm{tot}},h_{\mathrm{MoE}})=(2,64,384)$, corresponding to $A=1/32$. The expert-granularity control uses $(4,128,192)$: it keeps $A=1/32$ while doubling the active and total expert counts and halving the expert width, thereby matching activated and total capacity. The sparsity control uses $(4,64,384)$: relative to the reference, it keeps the total expert count, expert width, $N_{\mathrm{tot}}$, and total routed capacity fixed while increasing $A$ to $1/16$. Apart from these MoE expert settings, all three configurations share the remaining training settings and LR--BS search grid. Complete configurations are provided in Appendix~\ref{sec:appendix-granularity-controlled-configuration}. % [exp:149]
We first compare the left and middle panels of Figure~\ref{fig:expert-granularity-controls} to test transfer across expert granularities. The two capacity-matched configurations at fixed $A$ have similar near-optimal validation-loss regions and LR--BS optimum locations. Thus, doubling both the active and total expert counts does not materially change the optimal hyperparameters, supporting transfer of the activation-ratio relation across the tested expert granularities. We then compare the left and right panels. Holding the total expert count, expert width, $N_{\mathrm{tot}}$, and total capacity fixed while increasing $A$ from $1/32$ to $1/16$ shifts both the optimal learning rate and batch size downward, consistent with the direction predicted by our scaling laws. Together, these controls show that the sparsity effect captured by $A$ cannot be attributed solely to any single absolute expert count or to total capacity. % [exp:152]
```
`moe_sparsity/sections/6-conclusion.tex`:
```tex
Our evidence comes from a single hybrid linear-attention/MLA backbone, data mixture, Muon optimizer, and sigmoid auxiliary-loss-free routing setup, while the expert-granularity and sparsity controls cover only three configurations. Transfer to other model scales, architectures, optimizers, training schedules, routing mechanisms, and broader expert configurations therefore requires further validation. We also define optimal hyperparameters using validation loss, whose improvements may not translate uniformly to downstream capabilities~\citep{gadre2025language,isik2025scaling,sun2026supervalid}. Capability-oriented objectives and data- and efficiency-scaling laws for ultra-sparse MoEs remain important directions for future work. % [concl:5]
The grouped-cross-validation intervals overlap, and the number of available groups is limited; the current evidence therefore neither establishes a significant advantage for the no-interaction model nor rules out variation of the scaling exponent with activation ratio. The joint-extrapolation evaluation also contains only one target beyond the fitting ranges in $A$, $D$, and $C$, so it cannot isolate extrapolation along each variable. Although this study includes 1,800 pre-training runs, the cost of large-scale training prevents us from repeating the complete grid across multiple random seeds, as is common in lower-cost conventional machine-learning experiments. This resource constraint is broadly shared by large-scale scaling-law studies~\citep{kaplan2020scaling,hoffmann2022training,ludziejewski2025joint,tian2026towards}. Consequently, each exact prediction is evaluated once against the minimum of noisy grid observations, making the observed loss gaps descriptive point estimates. These results do not guarantee applicability to arbitrary out-of-range targets or quantify predictive uncertainty beyond the observed domain. % [concl:8]
```
`moe_sparsity/sections/8-appendix.tex`:
```tex
{Table~\ref{tab:fixed-training-controls} summarizes the training framework, tokenizer, backbone, optimization, and routing settings. All experiments use Megatron\footnote{\url{https://github.com/NVIDIA/Megatron-LM}}, 4,096-token sequences, and the same internal mixture of web, book, and code data. Engineering settings such as numerical precision and parallelism strategy are held fixed across experiments and are not treated as study variables, so they are not listed separately.} % [app:11]
Sequence length & 4,096 tokens \\ % [app:23]
Normalization & RMSNorm with QK layer normalization\\ % [app:25]
FFN activation & SwiGLU~\citep{shazeer2020glu} \\ % [app:26]
Backbone & Hybrid linear attention and multi-latent attention (MLA)~\citep{li2026ling} \\ % [app:27]
Position encoding & RoPE~\citep{su2024roformer} \\ % [app:28]
Initialization & Standard deviation 0.006; chunk initialization with $\alpha=3.0$ \\ % [app:29]
Optimizer & Muon~\citep{liu2025muon} \\ % [app:30]
LR schedule & WSD: 1\% warmup and final 10\% exponential decay~\citep{hu2024minicpm} \\ % [app:31]
Weight decay & 0.1, including normalization parameters \\ % [app:32]
Gradient clipping & Global norm 1.0 \\ % [app:33]
MoE routing & Sigmoid routing with Auxiliary-Loss-Free load balancing strategy~\citep{deepseekai2024deepseekv3technicalreport} \\ % [app:34]
Table~\ref{tab:model-scale-grid} summarizes the model configurations and search grid used for formal functional-family selection and coefficient fitting, together with the final held-out target with 324M activated and 12B total parameters. The formal analysis, family selection, cross-validation, and coefficient fitting use only $A\in\{1,1/4,1/16,1/32\}$ at the six activated-parameter scales, with main-grid compute budgets from $3\times10^{17}$ to $10^{20}$ FLOPs. The main grid searches $\eta\in\{5,7,10,14,20,28,40,56\}\times10^{-4}$ and $B\in\{2^{17},2^{18},\ldots,2^{23}\}$; the held-out configuration instead searches $\eta\in\{3.6,5,7,10,14,20\}\times10^{-4}$ and $B\in\{2^{19},2^{20},\ldots,2^{23}\}$. Every compute budget and Target FLOPs entry is obtained as $C=MD$ using the analytical non-embedding FLOPs/token of the corresponding configuration. All fitting scales and activation ratios share the main grid. The final target retains the observed boundary scale $N=324\mathrm{M}$, but its $A=1/64$, $D=159\mathrm{B}$, and $C=3\times10^{20}$ all lie beyond the fitting ranges, making it a single joint-extrapolation target in these three variables; this held-out configuration uses the separately specified search grid. Its losses remain uninspected until the prediction coordinates are frozen, and it enters none of the preceding operations. Under fixed top-2 routing, the five activation ratios correspond to 2, 8, 32, 64, and 128 total experts, respectively. To improve resource efficiency, we stop selected grid runs when intermediate results show that they are clearly outside the near-optimal region and unlikely to provide additional information. Accordingly, the loss surfaces in this paper denote the observed two-dimensional grids for each configuration and do not necessarily cover the full Cartesian product of the pre-specified LR--BS grid. % [app:42]
Compute is calculated analytically for each hybrid linear-attention/MLA MoE configuration. Specifically, $M$ counts non-embedding forward-and-backward FLOPs per token for that architecture and $C=MD$ gives non-embedding training FLOPs. The reported fits, grouped validation, fixed-$C$ slices, held-out compute, and Target FLOPs entries all use this same accounting. % [app:43]
10M & 10 & 256 & 4 & 384 & 2/8 \\ % [app:54]
& \multirow[c]{4}{*}{10M} & $1$ & $2$ & $2$ & 10M & \multirow[c]{4}{*}{4.6B} & \multirow[c]{4}{*}{$3\!\times\!10^{17}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:76]
& \multirow[c]{4}{*}{20M} & $1$ & $2$ & $2$ & 20M & \multirow[c]{4}{*}{7.8B} & \multirow[c]{4}{*}{$1\!\times\!10^{18}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:82]
& \multirow[c]{4}{*}{40M} & $1$ & $2$ & $2$ & 40M & \multirow[c]{4}{*}{11.6B} & \multirow[c]{4}{*}{$3\!\times\!10^{18}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:88]
& \multirow[c]{4}{*}{80M} & $1$ & $2$ & $2$ & 80M & \multirow[c]{4}{*}{19.6B} & \multirow[c]{4}{*}{$1\!\times\!10^{19}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:94]
& \multirow[c]{4}{*}{158M} & $1$ & $2$ & $2$ & 158M & \multirow[c]{4}{*}{31.7B} & \multirow[c]{4}{*}{$3\!\times\!10^{19}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:100]
& \multirow[c]{4}{*}{324M} & $1$ & $2$ & $2$ & 324M & \multirow[c]{4}{*}{52.9B} & \multirow[c]{4}{*}{$1\!\times\!10^{20}$} & \multirow[c]{4}{*}{\textbf{Fit}} \\ % [app:106]
& & $1/32$ & $2$ & $64$ & 6.2B & & & \\ % [app:109]
324M & 324M & $1/64$ & $2$ & $128$ & 12.2B & 159.0B & $3\!\times\!10^{20}$ & \textbf{Holdout} \\ % [app:111]
The validation uses three configurations that share the approximately 10M-activated-parameter backbone, each trained on $D=4.56\mathrm{B}$ tokens. Here, ``10M'' labels the backbone configuration rather than an exactly matched activated parameter count across all three configurations. The reference $(E_{\mathrm{act}},E_{\mathrm{tot}},h_{\mathrm{MoE}})=(2,64,384)$ and the expert-granularity control $(4,128,192)$ share $A=1/32$ and match activated and total capacity. The sparsity control $(4,64,384)$ matches the reference in total expert count, expert width, $N_{\mathrm{tot}}$, and total routed capacity, but uses $A=1/16$. All configurations are excluded from coefficient estimation and functional-family selection. % [app:121]
{Table~\ref{tab:appendix-extrapolation-ablation} reports the full-development-set coefficients and log-space fit metrics for all four candidate families. RMSE and $R^2$ are computed from base-2 log residuals on the same target-aligned surfaces, with lower RMSE and higher $R^2$ indicating better in-sample fit. These descriptive metrics are distinct from the grouped out-of-fold errors used for model selection in the main text. Although the additive family achieves the best in-sample metrics, the multiplicative law is selected because its grouped predictive performance is comparable while using one fewer parameter and admitting a simpler interpretation.} % [app:170]
& $k=0.8704,\ \gamma=-0.1463$ & 0.3634 & 0.3879 \\ % [app:182]
& $k=1.4827,\ \gamma=0.5894$ & 0.3057 & 0.7104 \\ % [app:184]
& $k_X=1.7579\!\times\!10^8,\ \gamma=-0.6362,\ k_A=1.9358\!\times\!10^{-3},\ \delta=0.1808$ & \textbf{0.2358} & \textbf{0.7422} \\ % [app:188]
& $k_X=0.0197,\ \gamma=0.7651,\ k_A=1.1802\!\times\!10^5,\ \delta=-0.3412$ & \textbf{0.2644} & \textbf{0.7834} \\ % [app:190]
& $k=0.3173,\ \beta_X=-0.1155,\ \beta_A=-0.1434,\ \beta_{XA}=0.0046$ & 0.2452 & 0.7214 \\ % [app:194]
& $k=0.1271,\ \beta_X=0.6896,\ \beta_A=-1.1308,\ \beta_{XA}=0.0319$ & 0.2661 & 0.7805 \\ % [app:196]
& $k=0.8343,\ \gamma=-0.1385,\ \delta=0.1361$ & 0.2463 & 0.7188 \\ % [app:201]
& $k=6.4765,\ \gamma=0.5181,\ \delta=-0.0841$ & 0.2765 & 0.7630 \\ % [app:203]
Consider an MoE layer with global token batch size $B$. Under balanced routing, each expert receives approximately $AB$ tokens on average. Under an independent-sample approximation, the variance of its gradient estimate is inversely proportional to this effective batch size: % [app:217]
\propto \frac{1}{AB}. % [app:220]
c_{\mathrm{step}}\left(\frac{B}{D}\right)^p % [app:227]
+c_{\mathrm{shared}}B^{-q} % [app:228]
+c_{\mathrm{expert}}(AB)^{-q}, % [app:229]
\left[ % [app:237]
\frac{q\left(c_{\mathrm{shared}} % [app:238]
+c_{\mathrm{expert}}A^{-q}\right)} % [app:239]
{p\,c_{\mathrm{step}}} % [app:240]
\right]^{\frac{1}{p+q}} % [app:241]
D^{\frac{p}{p+q}}. % [app:242]
In this model, the training-token exponent is $\gamma_B=p/(p+q)$ and does not depend on $A$, consistent with the shared-exponent form used in the main text. The local elasticity with respect to $A$ is % [app:245]
-\frac{q}{p+q} % [app:251]
\frac{c_{\mathrm{expert}}A^{-q}} % [app:252]
{c_{\mathrm{shared}}+c_{\mathrm{expert}}A^{-q}}, % [app:253]
\qquad -1<\delta_B(A)<0. % [app:254]
\mathcal{T}_e \propto \frac{\eta}{AB}, % [app:264]
\eta^*\propto (AB^*)^\rho, % [app:269]
\qquad 0<\rho\leq 1. % [app:270]
=\rho\bigl(1+\delta_B(A)\bigr)>0. % [app:283]
The analysis relies on simplifying assumptions, including balanced routing, independent samples, and a local noise model. It explains the empirical signs $\delta_B<0$ and $\delta_\eta>0$ and the approximately shared base exponent for batch size across sparsity levels; it does not derive the fitted coefficients from first principles or require the sparsity exponents to be exactly constant. In particular, the base scaling of the learning rate with compute $C$ remains determined empirically in the main text. % [app:288]
```
