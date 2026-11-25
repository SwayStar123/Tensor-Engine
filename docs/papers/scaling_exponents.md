# Scaling Exponents Across Parameterizations and Optimizers
arXiv 2407.05872v2 · Katie Everett, Lechao Xiao, Mitchell Wortsman, Alexander A. Alemi, Roman Novak, Peter J. Liu, Izzeddin Gur, Jascha Sohl-Dickstein, Leslie Pack Kaelbling, Jaehoon Lee, Jeffrey Pennington (ICML 2024 format) · source: references/papers/scaling_exponents/main.tex. main.tex is the only `\documentclass` file and contains the main text (lines 132-955) and the whole appendix inline (lines 967-2095); line 958 has `% \include{icml2024/main_appendix}` commented out. `main_appendix.tex` is a duplicate of lines 967-2094 (appendix line = main.tex line minus 959; a `diff` shows only whitespace differences in the table `tab:compute_opt_exponents` at main.tex:1904-1908, plus two extra blank lines and the trailing `\end{document}` at main.tex:2091-2092), so it is not used separately.

Anchor convention: `[main:N]` = line N of `main.tex`, relative to `references/papers/scaling_exponents/`. Paper numbering: Table 1 = `tab:common_parameterizations` [main:256-318], Table 2 = `tab:stability_training_constraints` [main:466-487] (repeated as `tab:app_stability_training_constraints` [main:1312-1335]). `\cref{app:...}`-style labels are given in backticks.

## 1. Scope and setting

- Subject: width-scaling parameterizations (init variance, parameter multiplier, learning rate) of four named parameterizations, for three optimizer families, with an explicit parametrization of how much "alignment" between parameters and activations is assumed [main:173, main:408].
- Parameterizations: standard (SP/STP), NTK, $\mu$P, mean-field (MFP) [main:369]. Optimizers: SGD, Adam, Adafactor (updates $\propto$ LR $\times$ gradient; $\propto$ LR; $\propto$ LR $\times$ parameter scale) [main:371]. Adam + parameter scaling ("Adam+PS") is used in experiments as the Adafactor-family representative [main:748-750].
- Theory model: width-$n$ MLP with $L$ hidden layers, constant input/output dimension $d$, batch size one, $O(1)$ training steps $T$, nonlinearity treated as identity (bounded derivative) [main:412-437, main:1052-1066]. Scaling axis is width only; depth, batch size, training horizon, weight decay are held fixed [main:437, main:932].
- Layer groups: embedding, hidden, readout. In the Transformer experiments "embedding" includes token embedding, positional embedding and the LayerNorm scale; "hidden" includes MLP layers and Q/K/V/output projections; "readout" is the readout layer [main:1470].
- Proved vs empirical: the constraints are derived heuristically as exponent arithmetic under stated assumptions (no theorem environments); they are tested in Transformer language-model experiments (C4, up to 26.8B parameters) [main:598-603].
- Headline claims [main:173, main:337-349]: alignment assumptions of prior work (TP4/TP4b) may be overly conservative; all four parameterizations can transfer hyperparameters across width with the right per-layer LR exponents; for Adam the best result is standard parameterization with embedding LR $O(1)$ and hidden/readout LR $O(1/n)$, which beats $\mu$P; Adam's $\epsilon$ must scale per layer or be small to avoid underflow; Adam-atan2 removes $\epsilon$.

## 2. Notation and definitions

- $n$: hidden width; $d$: input = output dimension; $L$: number of hidden layers; $b$: base model dimension (1024 in experiments) [main:412, main:672]. Layers: $W_1\in\mathbb R^{n\times d}$ embedding; $W_2,\dots,W_L\in\mathbb R^{n\times n}$ hidden; $W_{L+1}\in\mathbb R^{d\times n}$ readout [main:414-416].
- Parameterization of layer $l$ by $\{a_l,b_l,c_l\}$ [main:419-424]: multiplier $n^{-a_l}$; init $W_l\sim\mathcal N(0,n^{-2b_l})$ (so init std $n^{-b_l}$, variance $n^{-2b_l}$); learning rate $\eta_l\propto n^{-c_l}$ with a width-independent constant omitted.
- Forward pass [main:426-432]: $z_1=\phi(n^{-a_1}W_1x)$; $z_l=\phi(n^{-a_l}W_lz_{l-1})$, $l\in[2,L]$; logits $z_{L+1}=n^{-a_{L+1}}W_{L+1}z_L$. $\Delta W^t_l,\Delta z^t_l$: change between initialization and step $t$ [main:435]. Note [main:1062]: $\Delta\bullet^t\coloneqq\bullet^t-\bullet^0$.
- **Scale** (Definition A.1, [main:1033-1047]): a quantity $U$ has scale $n^v$ if $v=\lim_{n\to\infty}\log_n\|U\|_{RMS}$; $U=\Theta(n^v)$ or $U\sim n^v$ if equality, $U=O(n^v)$ if $v\ge\lim\log_n\|U\|_{RMS}$, $U=\Omega(n^v)$ if $v\le\lim\log_n\|U\|_{RMS}$. Norms are RMS norms unless stated [main:1064].
- **Gradient exponent** (Def. [main:1097-1099]): $g^t_l=-\lim_{n\to\infty}\log_n\|\partial\mathcal L/\partial W^t_l\|$, so $\partial\mathcal L/\partial W_l=\Theta(n^{-g_l})$. In the table it is the "Gradient" column.
- **Feature-learning residual** (Def. [main:1146-1148]): $r_l\coloneqq-\lim_{n\to\infty}\log_n\|\Delta z_l\|$ for $l\in[1,L]$, so $\Delta z_l\sim n^{-r_l}$. Stability requires $r_l\ge0$; feature learning is $r_L=0$ exactly [main:507].
- **Alignment variables** (Def. [main:1164-1170]; also [main:499-505]):
$$\alpha_l=\lim_{n\to\infty}\log_n\frac{\|\Delta W_lz_{l-1}\|}{\|\Delta W_l\|\|z_{l-1}\|},\quad\omega_l=\lim_{n\to\infty}\log_n\frac{\|W_l\Delta z_{l-1}\|}{\|W_l\|\|\Delta z_{l-1}\|},\quad u_l=\lim_{n\to\infty}\log_n\frac{\|\Delta W_l\Delta z_{l-1}\|}{\|\Delta W_l\|\|\Delta z_{l-1}\|}.$$
  Positive exponents in $[0,1]$ [main:1178]; time-dependent ($\alpha^t_l$ etc.) [main:1172-1176]. $\alpha_l=\tfrac12$: no alignment in that term; $\alpha_l=1$: high alignment [main:505]. (The text and 1166 write norms as RMS norms.)
- **Log alignment ratio** (Definition, [main:591-593]): for a layer with $W^t_l\in\mathbb R^{\text{fan-out}\times\text{fan-in}}$ and $z^t_{l-1}\in\mathbb R^{\text{fan-in}}$,
$$A^t_l=\log_{\text{fan-in}}\frac{\|W^t_lz^t_{l-1}\|_{RMS}}{\|W^t_l\|_{RMS}\|z^t_{l-1}\|_{RMS}}\in\mathbb R,$$
  footnote: equivalent Frobenius form $A^t_l=1+\log_{\text{fan-in}}\frac{\|W^t_lz^t_{l-1}\|_F}{\|W^t_l\|_F\|z^t_{l-1}\|_F}$. Defined at finite size so it can be measured [main:595].
- **Stability** (Def. [main:1074-1076]): a parameterization is stable if activations have exactly constant scale, $z^t_l=\Theta(1)$ for all $l\in[1,L]$, and logits at most constant scale, $z_{L+1}=O(1)$, at all $0\le t\le T$. **Nontriviality** (Def. [main:1077-1079]): $z^t_{L+1}-z^0_{L+1}=\Omega(1)$ for some $0\le t\le T$. Remark [main:1080]: requiring exactly-constant activations and at-most-constant logits is "a design choice from which theoretical results follow".
- **Feature learning** (prior-work definition recalled [main:383]): constant-scale change after initialization in the activations directly before the readout layer.
- **Equivalence-class symmetry** [main:443-452], with $\theta\in\mathbb R$: $a_l\leftarrow a_l+\theta$, $b_l\leftarrow b_l-\theta$ (forward pass preserved), with LR correction SGD: $c_l\leftarrow c_l-2\theta$; Adam: $c_l\leftarrow c_l-\theta$; Adafactor: $c_l\leftarrow c_l$.
- **Optimizer update models** used in derivations [main:1122-1126] (momentum, schedules, clipping, WD, low-rank factoring omitted [main:1120]; the signs are printed as $+$ in the TeX): SGD $\Delta W_l=\eta_l\nabla_{W_l}\mathcal L$; Adam $\Delta W_l=\eta_l\frac{\nabla_{W_l}\mathcal L}{\|\nabla_{W_l}\mathcal L\|}$; Adafactor $\Delta W_l=\eta_l\|W_l\|\frac{\nabla_{W_l}\mathcal L}{\|\nabla_{W_l}\mathcal L\|}$ (norms RMS).
- **Per-layer LR and $\epsilon$ recipes in experiments:** $\eta_l=\beta_n\cdot\gamma_l\cdot(n/b)^{-c_l}$ with sweep variable $\beta_n$ and per-type constants $\gamma_1$ (embedding), $\gamma_h$ (hidden), $\gamma_{L+1}$ (readout); default $\gamma=1$ [main:668-672]. Global LR: $c_l=0$ for all $l$ [main:670]. Per-layer $\epsilon$: $\epsilon_l=\text{base epsilon}\cdot(n/b)^{-g_l}$ [main:836-840].
- **Alignment settings** [main:315, main:558]: "full alignment": $\alpha_l=u_l=1$, $\omega_l=\tfrac12$ for all layers; "no alignment": $\alpha_l=\omega_l=u_l=\tfrac12$ for all layers. Appendix restates [main:1350]: full alignment $\alpha_l=u_l=1$, no alignment $\alpha_l=u_l=\tfrac12$ for $l\in[2,L+1]$, and $\omega_l=\tfrac12$ for $l\in[2,L+1]$ in both.
- **Adam-atan2** [main:1559]: replace `m / (sqrt(v + eps_root) + eps)` by `a * arctan2(m, b * sqrt(v))`. See Section 8.

## 3. Assumptions

Stated in appendix [main:1052-1066] ("We will assume the following"), exactly:

- input data is $\Theta(1)$; number of layers $L=O(1)$; number of training steps $T=O(1)$; batch size is one; input and output dimensionality $d=O(1)$.
- the nonlinearity $\phi$ has bounded (weak) derivative, so it does not contribute to the exponent; treated as the identity.
- $\nabla_{z_{L+1}}\mathcal L=\Theta(1)$ (holds for many common losses since $d=O(1)$).
- infinite precision (real numbers), "despite possible effects from finite precision in practice".
- $\eta_l\propto n^{-c_l}$, constant of proportionality omitted ($\eta_l=n^{-c_l}$ in derivations).
- Norms are RMS norms unless otherwise stated.

Also: for the SGD learning-rate derivation and induction over steps, "it is essential that we assumed the number of training steps $T$ is $O(1)$" [main:1283]. The paper discusses that this contradicts compute-optimal training, where steps grow like $n^2$ [main:1888].

Alignment assumptions (choices, not assumed true):
- Prior work (TP4, TP4b) is recovered "if and only if" $\alpha_l=1\ \forall l\in[2,L+1]$, $\omega_l=\tfrac12\ \forall l\in[2,L]$, $\omega_{L+1}=1$ [main:533-537, main:1345]; no assumption on $u_l$ is implied since $\alpha_l=1\ge u_l$ [main:1345].
- Paper's two settings: full alignment and no alignment, with $\omega_{L+1}=\tfrac12$ (relaxing $\omega_{L+1}=1$) [main:556-558]. It assumes "alignment between parameters in different layers stays small" [main:556] (this is the $\omega$ choice).
- Footnote on $\epsilon$ [main:542]: the TP4b correspondence "holds if we assume what they call faithfulness, which is equivalent to setting epsilon following the per-layer epsilon prescription we implement", or if $\epsilon$ is taken as zero.

## 4. Rules / parameterization tables

### 4.1 Table 1 `tab:common_parameterizations` [main:255-318] (repeated at [main:1361-1423])

Caption [main:315]: "Summary of parameterizations, their gradients and the learning rates derived in Section 3. Left: Parameterizations and gradients at initialization for width $n$. Middle: Max stable per-layer learning rate scaling for each optimizer assuming 'full alignment' where $\alpha_l=u_l=1,\omega_l=1/2$ for all layers $l$. Right: Max stable learning rates assuming 'no alignment' where $\alpha_l=\omega_l=u_l=1/2$ for all layers." The appendix repeat's caption [main:1362] reads "Middle: ... assuming $\alpha_l=1,\omega_l=1/2$ for all layers $l$. Right: ... $\alpha_l=\omega_l=u_l=1/2$". Every cell is a power of $n$ (the width), exactly as printed; "Init Var." = initialization variance, "Mult." = parameter multiplier, "Grad" = gradient scale at initialization.

Columns: Init. Var. | Param. Mult. | Gradient | SGD LR (Full) | Adam LR (Full) | Adafactor LR (Full) | SGD LR (No) | Adam LR (No) | Adafactor LR (No).

| Param. | Layer | Init Var | Mult. | Grad | SGD Full | Adam Full | Adaf. Full | SGD No | Adam No | Adaf. No |
|---|---|---|---|---|---|---|---|---|---|---|
| Standard [274-280] | Embedding | $1$ | $1$ | $1/\sqrt n$ | $\sqrt n$ | $1$ | $1$ | $\sqrt n$ | $1$ | $1$ |
| Standard | Hidden | $1/n$ | $1$ | $1/\sqrt n$ | $1/\sqrt n$ | $1/n$ | $1/\sqrt n$ | $1$ | $1/\sqrt n$ | $1$ |
| Standard | Readout | $1/n$ | $1$ | $1$ | $1/n$ | $1/n$ | $1/\sqrt n$ | $1/\sqrt n$ | $1/\sqrt n$ | $1$ |
| NTK [284-290] | Embedding | $1$ | $1$ | $1/\sqrt n$ | $\sqrt n$ | $1$ | $1$ | $\sqrt n$ | $1$ | $1$ |
| NTK | Hidden | $1$ | $1/\sqrt n$ | $1/n$ | $\sqrt n$ | $1/\sqrt n$ | $1/\sqrt n$ | $n$ | $1$ | $1$ |
| NTK | Readout | $1$ | $1/\sqrt n$ | $1/\sqrt n$ | $1$ | $1/\sqrt n$ | $1/\sqrt n$ | $\sqrt n$ | $1$ | $1$ |
| $\mu$P [294-300] | Embedding | $1/n$ | $\sqrt n$ | $1/\sqrt n$ | $1$ | $1/\sqrt n$ | $1$ | $1$ | $1/\sqrt n$ | $1$ |
| $\mu$P | Hidden | $1/n$ | $1$ | $1/n$ | $1$ | $1/n$ | $1/\sqrt n$ | $\sqrt n$ | $1/\sqrt n$ | $1$ |
| $\mu$P | Readout | $1/n$ | $1/\sqrt n$ | $1/\sqrt n$ | $1$ | $1/\sqrt n$ | $1$ | $1$ | $1$ | $1$ |
| Mean Field [304-310] | Embedding | $1$ | $1$ | $1/n$ | $n$ | $1$ | $1$ | $n$ | $1$ | $1$ |
| Mean Field | Hidden | $1$ | $1/\sqrt n$ | $1/n^{1.5}$ | $n$ | $1/\sqrt n$ | $1/\sqrt n$ | $n^{1.5}$ | $1$ | $1$ |
| Mean Field | Readout | $1$ | $1/n$ | $1/n$ | $n$ | $1$ | $1$ | $n$ | $\sqrt n$ | $1$ |

(Cells taken from the TeX rows [main:274, 277, 280, 284, 287, 290, 294, 297, 300, 304, 307, 310]; the `\hphantom` spacing macros are layout only.) In the $\mu$P embedding row the paper's multiplier is $\sqrt n$ and the init variance $1/n$, so the effective embedding init std is $\Theta(1)$ ($a_1+b_1=0$). The $\mu$P variant is "the variant of muP originally proposed by TP4, also presented in Table 9 of TP5" [main:1472].

Parameter-type mapping [main:1470]: embedding row applies to token embeddings, positional embeddings, LayerNorm scale; hidden row to MLP layers, Q, K, V and attention output projection; readout row to the readout layer. For constant embedding init exponents, init std 0.01 is used [main:1474]. Attention logit normalisation [main:1476]: $1/\sqrt h$ for standard and NTK, $1/h$ for $\mu$P and mean-field (head dim $h=128$ is fixed, so "only a constant factor").

Observations stated by the paper about this table: standard/NTK form one equivalence class, $\mu$P/MFP the other (they differ by the readout shift $a_{L+1}+b_{L+1}=\tfrac12$ vs $1$) [main:454]; with Adam+PS no-alignment all LRs are $O(1)$ (so equal to a global LR) [main:754]; "max stable LR vs optimal LR exponents need not coincide" [main:1427].

### 4.2 Table 2 `tab:stability_training_constraints` [main:466-487] (and [main:1312-1335])

Caption [main:484]: "Constraints for stable parameterizations at initialization and during training." (The appendix version adds a Nontriviality block and the caption [main:1333] "Summary of stability and nontriviality constraints for our alignment-general space of parameterizations".) Columns: SGD | Adam | Adafactor.

- Stability at initialization (all optimizers, merged cells) [main:472-474]: $a_1+b_1=0$; $a_l+b_l=\tfrac12$ for $l\in[2,L]$; $a_{L+1}+b_{L+1}\ge\tfrac12$.
- Stable activations during training, embedding [main:475]: SGD $r_1\coloneqq g_1+a_1+c_1\ge0$; Adam $r_1\coloneqq a_1+c_1\ge0$; Adafactor $r_1\coloneqq c_1\ge0$.
- Stable activations during training, hidden $l$ [main:476]:
  - SGD: $r_l\coloneqq\min\{g_l+a_l+c_l-\alpha_l,\ \ g_l+a_l+c_l+r_{l-1}-u_l,\ \ \tfrac12+r_{l-1}-\omega_l\}\ge0$.
  - Adam: $r_l\coloneqq\min\{a_l+c_l-\alpha_l,\ \ a_l+c_l+r_{l-1}-u_l,\ \ \tfrac12+r_{l-1}-\omega_l\}\ge0$.
  - Adafactor: $r_l\coloneqq\min\{\tfrac12+c_l-\alpha_l,\ \ \tfrac12+c_l+r_{l-1}-u_l,\ \ \tfrac12+r_{l-1}-\omega_l\}\ge0$.
- Extra rows [main:477-478]: SGD column "where $g_i\coloneqq\max(a_{L+1}+b_{L+1},\,2a_{L+1}+c_{L+1})+a_i$"; Adafactor column "$c_l\ge0$".
- Stable logits during training [main:479-480]:
  - SGD: $\min\{a_{L+1}+b_{L+1}+r_L-\omega_{L+1},\ \ 2a_{L+1}+c_{L+1}-\alpha_{L+1},\ \ 2a_{L+1}+c_{L+1}+r_L-u_{L+1}\}\ge0$.
  - Adam: $\min\{a_{L+1}+b_{L+1}+r_L-\omega_{L+1},\ \ a_{L+1}+c_{L+1}-\alpha_{L+1},\ \ a_{L+1}+c_{L+1}+r_L-u_{L+1}\}\ge0$.
  - Adafactor: $\min\{a_{L+1}+b_{L+1}+r_L-\omega_{L+1},\ \ a_{L+1}+b_{L+1}+c_{L+1}-\alpha_{L+1},\ \ a_{L+1}+b_{L+1}+c_{L+1}+r_L-u_{L+1}\}\ge0$; and additionally $c_{L+1}\ge0$.
- Nontriviality [main:1327-1329] (appendix table only; derivation [main:1287-1301]): one of the three logit terms holds with equality ("$=0$"), same three expressions as the logit-stability rows, for each optimizer: SGD $a_{L+1}+b_{L+1}+r_L-\omega_{L+1}=0$ or $2a_{L+1}+c_{L+1}-\alpha_{L+1}=0$ or $2a_{L+1}+c_{L+1}+r_L-u_{L+1}=0$; Adam: same with $a_{L+1}+c_{L+1}$ in place of $2a_{L+1}+c_{L+1}$; Adafactor: with $a_{L+1}+b_{L+1}+c_{L+1}$.
- Gradient exponents at initialization (appendix [main:1112-1116]): $g_l=a_l+a_{L+1}+b_{L+1}$ for $l\in[1,L]$; $g_{L+1}=a_{L+1}$; general chain-rule form [main:1109]: $g_l=a_{L+1}+b_{L+1}+\big(\sum_{i=l+1}^{L}(a_i+b_i-\tfrac12)\big)+a_l$.

### 4.3 Second-forward-pass derivation tables [main:1197-1204, 1219-1229, 1243-1255]

Embedding [main:1200-1203] (columns SGD | Adam | Adafactor):
- $\Delta W^1_1\sim$: $n^{-a_{L+1}-b_{L+1}-a_l-c_l}$ (index printed as $l$) | $n^{-c_1}$ | $n^{-b_1-c_1}$.
- $\Delta z^1_1=n^{-a_1}\Delta W^1_1x\sim$: $n^{-a_{L+1}-b_{L+1}-2a_1-c_1}$ | $n^{-a_1-c_1}$ | $n^{-a_1-b_1-c_1}$.
- $\Delta z^1_1=O(1)\Leftrightarrow$: $a_{L+1}+b_{L+1}+2a_1+c_1\ge0$ | $a_1+c_1\ge0$ | $c_1\ge0$ (since $a_1+b_1=0$).

Hidden layers [main:1225-1228] (one row per term): $n^{-a_l}W^0_lz^0_{l-1}$: no constraint ($a_l+b_l-\tfrac12=0$); $n^{-a_l}W^0_l\Delta z^1_{l-1}$: $\tfrac12+r_{l-1}-\omega_l\ge0$ (all optimizers); $n^{-a_l}\Delta W^1_lz^0_{l-1}$: SGD $a_{L+1}+b_{L+1}+2a_l+c_l-\alpha_l\ge0$, Adam $a_l+c_l-\alpha_l\ge0$, Adafactor $\tfrac12+c_l-\alpha_l\ge0$; $n^{-a_l}\Delta W^1_l\Delta z^1_{l-1}$: SGD $a_{L+1}+b_{L+1}+2a_l+c_l+r_{l-1}-u_l\ge0$, Adam $a_l+c_l+r_{l-1}-u_l\ge0$, Adafactor $\tfrac12+c_l+r_{l-1}-u_l\ge0$.

Readout [main:1250-1253]: $n^{-a_{L+1}}W^0_{L+1}z^0_L$: no constraint ($a_{L+1}+b_{L+1}-\tfrac12\ge0$); $n^{-a_{L+1}}W^0_{L+1}\Delta z^1_L$: $a_{L+1}+b_{L+1}+r_L-\omega_{L+1}\ge0$; $n^{-a_{L+1}}\Delta W^1_{L+1}z^0_L$: SGD $2a_{L+1}+c_{L+1}-\alpha_{L+1}\ge0$, Adam $a_{L+1}+c_{L+1}-\alpha_{L+1}\ge0$, Adafactor $a_{L+1}+b_{L+1}+c_{L+1}-\alpha_{L+1}\ge0$; $n^{-a_{L+1}}\Delta W^1_{L+1}\Delta z^1_L$: SGD $2a_{L+1}+c_{L+1}+r_L-u_{L+1}\ge0$, Adam $a_{L+1}+c_{L+1}+r_L-u_{L+1}\ge0$, Adafactor $a_{L+1}+b_{L+1}+c_{L+1}+r_L-u_{L+1}\ge0$.

First-backward-pass update scales [main:1132-1140]: SGD $\Delta W_l\sim n^{-c_l-g_l}$, i.e. $n^{-a_{L+1}-b_{L+1}-a_l-c_l}$ for $l\le L$ and $\Delta W_{L+1}\sim n^{-a_{L+1}-c_{L+1}}$; Adam $\Delta W_l\sim n^{-c_l}$; Adafactor $\Delta W_l\sim n^{-c_l-b_l}$.

### 4.4 Optimal per-layer LR constants `tab:optimal_per_layer_multipliers` [main:1512-1544]

Caption [main:1513]: optimal multipliers $(\gamma_1,\gamma_h,\gamma_{L+1})$ from a three-dimensional Bayesian-optimization search at base model dim $b=1024$ for each optimizer and parameterization. Cell by cell (Embedding | Hidden | Readout):

| Optimizer | Param. | Embedding | Hidden | Readout |
|---|---|---|---|---|
| SGD | STP | 10.426 | 5.404 | 0.092 |
| SGD | NTK | 0.034 | 53.176 | 0.232 |
| SGD | muP | 1398.861 | 5.532 | 0.020 |
| SGD | MFP | 1.325 | 6.506 | 0.504 |
| Adam | STP | 5.357 | 1.133 | 2.596 |
| Adam | NTK | 0.144 | 0.886 | 2.095 |
| Adam | muP | 5.303 | 1.258 | 11.723 |
| Adam | MFP | 0.351 | 0.939 | 2.814 |
| Adam+PS | STP | 2.598 | 1.845 | 0.838 |
| Adam+PS | NTK | 1.224 | 0.881 | 0.591 |
| Adam+PS | muP | 0.503 | 0.794 | 0.914 |
| Adam+PS | MFP | 2.339 | 1.060 | 0.516 |
| Adafactor | STP | 0.918 | 1.048 | 0.703 |
| Adafactor | NTK | 0.837 | 0.955 | 0.765 |
| Adafactor | muP | 0.784 | 1.170 | 0.668 |
| Adafactor | MFP | 1.879 | 0.928 | 0.646 |

Search [main:1506-1510]: 800 trials, at most 100 in parallel, each constant in $[10^{-2},10^{2}]$ (range extended to $0.01\times$ and $100\times$ the found value if an optimum is at an edge and repeated); trials within $0.1\%$ relative eval loss of the best count as equivalent and the optimal constant is their average per constant.

### 4.5 Other recipes

- Parameter-free $\epsilon$ rules [main:832-848, 876-878]: constant $\epsilon$ ("typically around 1e-8"; defaults used 1e-9), small constant $\epsilon=10^{-15}$, per-layer $\epsilon_l=\text{base}\cdot(n/b)^{-g_l}$ with base $10^{-12}$, or Adam-atan2 ($a=b=1$). Recommendations [main:878]: for standard parameterization up to a billion parameters 1e-8 "likely acceptable" but 1e-12 or 1e-15 may be preferable; larger models or other parameterizations need smaller constants or per-layer $\epsilon$.
- Default optimizer hyperparameters `tab:optim_hyperparameters` [main:1486-1502] (columns SGD | Adam | Adam+PS | Adafactor): Momentum/Beta1: 0.9 | 0.9 | 0.9 | 1.0; Beta2: (blank) | 0.98 | 0.98 | 0.8; Epsilon: (blank) | 1e-9 | 1e-9 | 1e-30; Parameter Scaling: (blank) | False | True | True; Factored Gradient RMS: (blank) | False | False | True; Update Clipping (by block RMS): (blank) | None | None | 1.0. Adafactor uses the Optax defaults [main:1482].
- Base-width LR scheme: $\eta_l=\beta_n\gamma_l(n/b)^{-c_l}$, $b=1024$ [main:668-672]. LR sweep granularity $2^{0.25}$ or $2^{0.5}$ [main:1439].
- Weight decay: none except cross-check with decoupled WD $10^{-4}$ [main:1484, 1830]. Schedule: 1000 warmup steps then cosine decay, initial and final LR 0 [main:603, 1484].
- Not in the source: depth, batch-size, training-horizon or weight-decay *rules* (only the empirical compute-optimal exponents in 7).

## 5. Theorems, lemmas, propositions, corollaries

The paper has no theorem environments (only `appendixdef` definitions). Its derived results, as statements:

- **Stability at initialization** [main:513-519, main:1082-1091]: for input $x=\Theta(1)$, $z_l=\Theta(1)$ and logits $O(1)$ at the first forward pass iff $a_1+b_1=0$; $a_l+b_l=\tfrac12$ ($l\in[2,L]$); $a_{L+1}+b_{L+1}\ge\tfrac12$. Proof idea: induction over $O(1)$ layers, with the random $W_l$ independent of $z_{l-1}$ so a layer contributes $n^{-a_l-b_l}\cdot\sqrt n$ (CLT).
- **Gradients at initialization** [main:1112-1116], formula above. Proof idea: chain rule with $\partial z_{L+1}/\partial z_L=\Theta(1)$ (assumed), $\partial z_l/\partial z_{l-1}\sim n^{-a_l-b_l}$ per layer [main:1105] and $\partial z_l/\partial W_l\sim n^{-a_l}$; sum cancels under the stability constraints. (The printed text of [main:1105] omits the $+\tfrac12$ that appears in the sum of [main:1109].)
- **Equivalence classes** [main:441-457, 1015-1027]: the symmetry of Section 2 preserves the forward pass and, with the stated LR correction, the backward effect; "standard and NTK are equivalent and muP and mean-field parameterization are equivalent". Under it, standard/NTK have $a_{L+1}+b_{L+1}=\tfrac12$ (constant-scale logits at init); $\mu$P/MFP have $a_{L+1}+b_{L+1}=1$ (logits $\sim1/\sqrt n$). Fig. `equivalence_classes` [main:400-405]. The Adafactor equivalence is "proposed" by this paper [main:457]. Holds only under infinite precision [main:457, main:902].
- **Stability during training** (Table 2) [main:522-530, 1183-1283]: second forward pass: plug the first-update scales into the expanded product $n^{a_l}(W_l+\Delta W_l)(z_{l-1}+\Delta z_{l-1})$ and bound each of four terms to scale $O(1)$ ($r_l\ge0$), the max term dominating the exponent. Third forward pass [main:1258-1281]: only the readout can have an update exceeding its init, which changes the gradient exponent for SGD (replacing $g^0_l=a_{L+1}+b_{L+1}+a_l$ by $g^1_l=\max(a_{L+1}+b_{L+1},2a_{L+1}+c_{L+1})+a_l$ as printed, [main:1262]); for Adam the update scale does not depend on gradient scale so nothing changes; for Adafactor an extra $c_l\ge0$ is needed "to avoid exponential growth as $n^{-c_l t}$" [main:1281]. By induction over steps ($T=O(1)$) the constraints hold for all $t\le T$ [main:1283].
- **Single-quantity form of the $\alpha,u$ constraints** [main:558]: constraints pair as $\max(\alpha_l,u_l-r_{l-1})$; with maximal LR in earlier layers ($r_{l-1}=0$) the exponent is set by $\max(\alpha_l,u_l)$.
- **Prior work as a special case** [main:532-537, 1343-1345]: exactly recovers TP4 (SGD) and TP4b (Adam) constraints iff $\alpha_l=1\ \forall l\in[2,L+1]$, $\omega_l=\tfrac12\ \forall l\in[2,L]$, $\omega_{L+1}=1$.
- **No feature learning for STP/NTK if $\omega_{L+1}=1$** [main:546]: the logit constraint $a_{L+1}+b_{L+1}+r_L-\omega_{L+1}\ge0$ with $a_{L+1}+b_{L+1}=\tfrac12$ forces $r_L\ge\tfrac12>0$; $\mu$P/MFP ($a_{L+1}+b_{L+1}=1$) can reach $r_L=0$.
- **Maximum stable LR exponents** [main:548-560, 1348-1354]: plug $\alpha_l,\omega_l,u_l$ and solve for the minimal $c_l$ (maximal LR) satisfying the layer constraints. Stated outcome: for all parameterizations/optimizers in both alignment settings this gives $r_l=0$ for $l\in[2,L+1]$ (all layers update maximally, feature-learning limit) [main:1352]. For standard/NTK the full-alignment prescriptions differ from prior work; for $\mu$P/MFP the full-alignment rows coincide with TP4/TP4b because $\omega_{L+1}$ does not constrain embedding/hidden LRs there [main:560, 1354]. No-alignment prescriptions differ from prior work that assumed $\alpha_l=1$ [main:560].
- **Adam-atan2 scale invariance** [main:1567]: $\text{Adam-atan2}(\lambda g)=\operatorname{atan2}(\lambda m,\lambda\sqrt v)=\text{Adam-atan2}(g)$ whereas $\text{Adam}(\lambda g)=\frac{\lambda m}{\lambda\sqrt v+\epsilon}\ne\frac m{\sqrt v+\epsilon}$.

## 6. Derivation logic / heuristics

1. Alignment motivation [main:386-393]: a matrix multiplication summing over inner dimension $n$ scales as $O(\sqrt n)$ if the two factors are independent (zero-mean, CLT) and $O(n)$ if correlated (LLN); alignment at init is absent (random init), but after the first update $\Delta W$ is a function of the data. Alignment between layers can also arise because backpropagated gradients depend on later-layer weights. The LR must "counteract" the $O(\sqrt n)$ or $O(n)$ term, so maximal stable LRs can be smaller by $O(\sqrt n)$ with significant alignment [main:393].
2. Exponents of the model: $\{a_l,b_l,c_l\}$ and the "scale" of each quantity [main:419, 1033].
3. Stability at init gives $a+b$ constraints [main:1082].
4. Gradient exponents from the chain rule [main:1093-1116].
5. Optimizer-specific update scales: SGD $\propto$ LR $\times$ gradient, Adam $\propto$ LR, Adafactor $\propto$ LR $\times$ parameter scale [main:1118-1141].
6. Four-term expansion of $z_l$ and alignment variables for the three terms with possible alignment [main:1156-1170]; $r_l$ as the min over the three terms' margins [main:530].
7. Choose alignment settings: assume cross-layer alignment small ($\omega_l=\tfrac12$ incl. readout), take the two extremes for parameter-to-data alignment ($\alpha_l=u_l\in\{\tfrac12,1\}$); intermediate values left for future work because practical sizes "may not have sufficient resolution" [main:556-558].
8. Solve for minimal $c_l$ per layer [main:1352]. Caveat [main:1427]: max stable LR and optimal LR need not scale with the same exponents.
9. Adam $\epsilon$: gradients shrink with width as in the Gradient column; $\epsilon$ should be proportional to the layer's gradient scale (TP4b's per-layer $\epsilon$) [main:832]; mean-field hidden gradients scale as $1/n^{1.5}$, so MFP underflows first [main:845].
10. Parameter scaling: multiplying normalized updates by the parameter norm makes each layer's update match its parameter scale, so every layer can use a constant-scale LR (no-alignment column all $1$) [main:754].

## 7. Empirical claims

Setup [main:598-603, 1432-1439, 1484]: decoder-only NanoDO Transformer, learned positional embeddings, pre-LN (learnable scale), GeLU, no biases (weights or LN), no dropout, untied embedding/readout; C4, T5 SentencePiece tokenizer with BOS, vocab $V=32001$ (effective vocabulary dimension 32101); sequence-packed training; batch size 256, context length 512, depth $L=8$ blocks, head dim $h=128$, $D=H\times h$, MLP width $F=4D$; $L\times12D^2+2VD$ parameters; 50,000 training steps, 1000 warmup steps then cosine decay to 0, no weight decay (unless stated). JAX/Flax/Optax, ZeRO3 FSDP (not usable with factored Adafactor). Fourteen widths $D\in\{128,256,512,768,1024,1536,2048,2560,3072,4096,6144,8192,12288,16384\}$ ($H=1,2,4,6,8,12,16,20,24,32,48,64,96,128$), total parameters 9,858,432 up to 26,830,356,480 (`tab:model_sizes` [main:1441-1467]; non-embedding 5,749,504 up to 26,304,413,696). LR sweep steps $2^{0.25}$ or $2^{0.5}$; "unstable" if beyond the optimum the eval loss exceeds the minimum by $>20\%$ or NaNs; the gap between the largest plotted and smallest unstable LR is at most $2^{0.5}$ [main:1439]. The number of seeds per point is not stated.

- **Alignment measurements** (Fig. `fig:alignment` [main:575-581], appendix [main:1651-1720]): three model sizes (167M, 535M, 1.9B; $D=1024,2048,4096$), global LR near optimal, batch 256. Claims [main:628-632, 641-645]: alignment starts at 0.5 (independent init); is dynamic and parameterization/layer dependent; similar across the three sizes; SGD results unstable ("NTK and MFP have almost no alignment and STP and muP have low amounts"); Adam and Adafactor match: readout peak alignment above 0.9 for $\mu$P and MFP, 0.7-0.8 for standard and NTK; MLP layers moderate, at most 0.8. Interpretation: prior alignment assumptions may be overly conservative [main:645].
- **Adam per-layer LR ablation, Fig. `adam_additive_interventions`** [main:634-639, 668-708]: panels (a) global LR + default constants, (b) per-layer full-align + default constants, (c) per-layer full-align + optimal constants, (d) per-layer no-align + optimal constants. Claims: per-layer LRs improve STP, $\mu$P, MFP; NTK is worse in (b); tuned constants improve all sizes (MFP constants may not transfer above 2B parameters, attributed to $\epsilon$ underflow); no-align gives slight improvements for NTK, $\mu$P, MFP but its fitted optimal-LR exponents are in $[-0.69,-0.58]$ for STP, NTK, $\mu$P [main:720] (so not scale-invariant).
- **Hyperparameter transfer, Fig. `fig:adam_hyperparameter_transfer`** [main:660-666, 710]: Adam, full-align, optimal constants; fitted power-law exponent of optimal base LR vs model dim: standard $-0.05$, NTK $-0.02$, $\mu$P $-0.06$, mean-field $0.26$.
- **Table 3 `tab:eval_losses_26B`** [main:676-705]: best eval losses at 26.8B parameters; columns Global LR + default | Per-layer (full align) + default | Per-layer (full align) + optimal | Per-layer (no align) + optimal:

| Opt. | Param. | Global+default | Full+default | Full+optimal | No+optimal |
|---|---|---|---|---|---|
| SGD | STP | 3.657 | 3.510 | 3.385 | **3.318** |
| SGD | NTK | 3.732 | 3.627 | **3.313** (red) | 3.324 |
| SGD | muP | 4.224 | 4.184 | **3.809** | 4.222 |
| SGD | MFP | 4.092 | 4.319 | 4.092 | **3.898** |
| Adam | STP | 2.625 | 2.576 | **2.572** (red) | 2.575 |
| Adam | NTK | 2.592 | 2.615 | 2.591 | **2.581** |
| Adam | muP | 2.727 | 2.646 | 2.599 | **2.590** |
| Adam | MFP | 2.638 | **2.630** | 2.633 | 2.638 |
| Adam+PS | STP | 2.580 | 2.613 | 2.675 | **2.577** |
| Adam+PS | NTK | 2.570 | 2.623 | 2.667 | **2.566** (red) |
| Adam+PS | muP | **2.574** | 2.655 | 2.606 | 2.575 |
| Adam+PS | MFP | 2.624 | 2.640 | 2.772 | **2.623** |

  Caption [main:703]: best per optimizer x parameterization in bold, best parameterization+setting per optimizer in red; for Adam the best is STP with full-align + optimal constants (embedding LR $O(1)$, hidden/readout $O(1/n)$); for Adam+PS it is NTK per-layer no-align + optimal constants (all LRs $O(1)$). The full six-largest-size table (`tab:appendix_table`, 1.1B-26.8B, including per-layer-$\epsilon$ columns) is at [main:1744-1753] and is not transcribed here.
- **Comparison with muTransfer** [main:730]: the second-largest STP model (15.3B parameters, 57% of the parameters) outperforms the largest $\mu$P model (26.8B) in the full-align + optimal constants setting; recommendation: STP with embedding LR $O(1)$ and hidden/readout LRs $O(1/n)$ for Adam. The paper argues the TP5 $\mu$P-vs-SP comparison conflated per-layer LRs and tuned constants with the parameterization [main:730].
- **SGD + momentum and Adam+PS, Fig. `sgd_adam_ps_additive_interventions`** [main:735-742, 744-776]: SGD much worse and noisy; the impact of exponents on SGD is hard to separate from noise, optimal constants help visibly. Adam+PS: no-align exponents equal the global LR; best across all (parameterization, optimizer) is Adam+PS + NTK + no-align; no-align preferred over full-align for Adam+PS for three reasons (lower eval loss with growing gap; full-align has high LR sensitivity and an optimum near the max stable LR; optimal constants transfer positively for no-align and negatively for full-align) [main:761]; fitted exponents for optimal LR in all Adam+PS settings lie in $[-0.29,0.05]$ [main:763]; optimal constants for Adam+PS lie in $[0.5,2.6]$ vs Adam $[0.15,11.7]$ [main:774]. Recommendation for parameter-scaled optimizers: no-align (equivalently global LR) exponents; per-layer constants "should not be considered essential" [main:776].
- **Epsilon** (Fig. `epsilon_constants` [main:795-801], `epsilon_mitigations` [main:850-858], appendix heatmaps [main:1780-1822]): mean-field is most sensitive; mitigations (const $10^{-15}$, per-layer base $10^{-12}$, Adam-atan2) compared against baseline $10^{-9}$ all improve NTK modestly and MFP substantially, none changes STP and $\mu$P in the tested sizes; after mitigation the equivalent pairs (STP+NTK, $\mu$P+MFP) perform approximately equally; the STP class beats the $\mu$P class for Adam, attributed to the $1/\sqrt n$ logits at init [main:902-904]. Appendix [main:1786]: constant $\epsilon=10^{-30}$ is too small for the 26.8B model for all parameterizations; per-layer base $10^{-4}$ too large; $\mu$P tolerates large $\epsilon$ better and is harmed more by tiny ones; NTK is slightly harmed by default 1e-9. Optimal constant $\epsilon$ showed no scale dependence at the tested sizes [main:878].
- **Weight decay** [main:1826-1860]: decoupled WD $10^{-4}$ improves eval loss for all parameterizations and sizes with similar LR scaling (Adam, full-align, default constants).
- **Adafactor vs Adam+PS** [main:1863-1880]: minor differences, same scaling behavior up to 4B parameters.
- **Fixed-step vs compute-optimal** [main:1884-1921], `tab:compute_opt_exponents` [main:1896-1916]: global LR, default constants; compute-optimal horizon = 20x non-embedding parameters tokens. Fitted power-law exponents of the optimal LR vs model dim (Fixed Step (50k) | Compute Optimal): SGD STP $-0.38$ | $-1.27$; NTK $0.56$ | $0.04$; muP $-0.17$ | $-0.85$; MFP $0.31$ | $-0.41$; Adam STP $-0.95$ | $-1.18$; NTK $-0.66$ | $-0.67$; muP $-1.09$ | $-1.38$; MFP $-0.16$ | $-0.45$; Adafactor STP $-0.12$ | $-0.55$; NTK $-0.10$ | $-0.52$; muP $-0.15$ | $-0.66$; MFP $-0.09$ | $-0.57$. Claim: the exponent is smaller (LR must fall faster with width) in every setting; median difference 0.46, range 0.01 to 0.89, versus the naive worst-case difference of 2; recommendation to run LR search at the compute-optimal horizon for smaller models [main:1919-1921].
- Weight decay and other sweeps' LR-sweep figures: [main:1969-2093] (figures only).

## 8. Reference code pointers

- No repository is named. The only code is the Adam-atan2 change [main:1550-1562], JAX-numpy:
  - default: `lambda m, v: m / (jnp.sqrt(v + eps_root) + eps)`
  - Adam-atan2: `lambda m, v: a * jnp.arctan2(m, b * jnp.sqrt(v))`
  - with $a=b=1$ in all experiments.
- Constants table `tab:arctan_constants` [main:1583-1595]: ($b$ | $a$ if $m\ll\sqrt v$ | $a$ if $m\sim\sqrt v$): (1 | 1 | $1/\arctan(1)=1.27$), (2 | 2 | $1/\arctan(\tfrac12)=2.16$), (4 | 4 | $1/\arctan(\tfrac14)=4.08$), (8 | 8 | $1/\arctan(\tfrac18)=8.04$), (16 | 16 | $1/\arctan(\tfrac1{16})=16.02$), (32 | 32 | $1/\arctan(\tfrac1{32})=32.01$). Text [main:1602-1604]: $b>1$ extends the small-angle region; $a=b$ matches $x/y$ for $m\ll\sqrt v$; $a=1/\arctan(1/b)$ matches when $m\sim\sqrt v$; for $b=1$, $a=4/\pi\approx1.27$; changing $a$ rescales the effective LR. Suggestion in acknowledgements: scale arctangent as $\lambda\cdot\operatorname{atan2}(x,\lambda y)$ [main:949].
- Per-layer LR/$\epsilon$ implementation is described in text only ([main:668-672, 832-840]); a "small library used for reparameterization and gradient scaling" is mentioned without a link [main:981].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, `max` vs `min` in the third-forward-pass gradient exponent.** [main:1262] derives $W^1_{L+1}\sim n^{\max(-b_{L+1},\,-a_{L+1}-c_{L+1})}$ (largest scale = largest exponent), so the effective readout $n^{-a_{L+1}}W^1_{L+1}$ has scale exponent $\max(-a_{L+1}-b_{L+1},\,-2a_{L+1}-c_{L+1})$, and the gradient exponent (negative exponent, [main:1098]) is $g^1_l=\min(a_{L+1}+b_{L+1},\,2a_{L+1}+c_{L+1})+a_l$. The paper prints $\max(\cdot)$ in [main:1262, 1273-1275, 478, 1324] (Table 2). A larger readout update can only increase the gradient reaching earlier layers, i.e. decrease $g$, which `max` cannot do. Table 1 is consistent with `min`/$g^0$ and not with the printed `max`: standard + SGD, hidden, full alignment: $a_{L+1}=0,b_{L+1}=\tfrac12$, readout $c_{L+1}=1$, so $2a_{L+1}+c_{L+1}=1>a_{L+1}+b_{L+1}=\tfrac12$; printed `max` gives $g^1=1$ and $c_l=\alpha-g-a_l=0$ (LR $1$), but Table 1 [main:277] lists $1/\sqrt n$ (which is $g=\tfrac12$). (Audit se-9a-1, arXiv 2407.05872v2; Adam results unaffected.)
2. **VERIFIED, two SGD no-alignment readout cells do not solve the printed constraints.** With $\alpha_{L+1}=u_{L+1}=\tfrac12,\ r_L=0$ the printed SGD logit constraint $2a_{L+1}+c_{L+1}-\alpha_{L+1}\ge0$ gives minimal $c_{L+1}=\tfrac12-2a_{L+1}$: $\mu$P ($a=\tfrac12$) $c=-\tfrac12$ (LR $\sqrt n$), MFP ($a=1$) $c=-\tfrac32$ (LR $n^{1.5}$); Table 1 [main:300, 310] lists $1$ and $n$. The other 6 of the 8 SGD readout cells (full and no alignment) are reproduced by the printed constraints: e.g. $\mu$P full $c=1-1=0$, NTK no-align $c=\tfrac12-1=-\tfrac12$ ($\sqrt n$, matches [main:290]). The listed $\mu$P/MFP values are what one gets by also requiring $2a_{L+1}+c_{L+1}\ge a_{L+1}+b_{L+1}$ (readout update no larger than readout init), a condition the paper does not state. SUSPECTED explanation: with the (min-form) $g^1$, a readout update larger than its init raises the earlier layers' gradient and would make the listed hidden LRs unstable (e.g. $\mu$P hidden $c=-\tfrac12$ would need $c\ge0$), so the table silently resolves the coupling. This undermines "maximum stable LR for each layer" being independent per layer [main:560]. (Audit se-9a-2: an inconsistency; the listed values follow if the readout update is also kept no larger than its init, a condition the text does not state. arXiv 2407.05872v2.)
3. **VERIFIED, index typo.** [main:1201] writes the SGD embedding update scale as $n^{-a_{L+1}-b_{L+1}-a_l-c_l}$ with $l$ (it is layer 1: the next row [main:1202] uses $2a_1$).
4. **VERIFIED, incomplete Jacobian scale in text.** [main:1105] states $\partial z_l/\partial z_{l-1}\sim n^{-a_l}\cdot n^{-b_l}$ but the sum in [main:1109] has $(a_i+b_i-\tfrac12)$, i.e. the extra $\sqrt n$ of a random $n\times n$ operator; the final formula is consistent with the latter.
5. **VERIFIED, cosmetic.** Sign typo: [main:494-495] writes $z_l=n^{a_l}(\dots)$ whereas the model [main:426-432, 1009-1011] and [main:1159] use $n^{-a_l}$. Stray dot in $W_l\cdot z_{l-1}+\cdot W_l\Delta z_{l-1}$ [main:1159]; "to is" [main:524]; "in in" [main:603]; update rules printed with $+\eta\nabla$ (no descent sign) [main:1123-1125]; "$0.15$" [main:774] vs the table minimum $0.144$ [main:1528]; the column header "perf align" [main:1750] presumably means "full align".
6. **SUSPECTED, "tens of thousands of models" and "single seed".** The paper reports no seed counts or error bars for LR-sweep results; differences of $\sim0.001$-$0.01$ in eval loss between settings (e.g. STP Adam 2.572 vs 2.575, [main:691]) are not accompanied by noise estimates. The paper itself notes SGD results are "quite noisy" [main:745].
7. **VERIFIED, consistency checks that passed (recomputed).** Every Table 1 Adam and Adafactor LR cell, every gradient cell, and every SGD cell except the two above follow from the constraints with $c_l=\alpha-g_l-a_l$ (SGD hidden/embedding using $g^0$), $c_l=\alpha-a_l$ (Adam), $c_l=\alpha-\tfrac12$ resp. $c_{L+1}=\max(0,\alpha-a_{L+1}-b_{L+1})$ (Adafactor). The median/range claims in [main:1919] (0.46; 0.01-0.89) and the 57% claim [main:730] recompute correctly from `tab:compute_opt_exponents` and `tab:model_sizes`.

### 9b. Discrepancies between this paper and our files

The paper is mentioned in `docs/research/preconditioned_transfer.md:149` only ("Everett et al."), and `tests/references.py` records no table from this paper. Comparisons that can be made:

1. `tests/references.py:20-25` (`TP5_TABLE3`, TP5 Table 3 $\mu$P) vs this paper's $\mu$P rows. The paper's $\mu$P is in a different gauge (embedding multiplier $\sqrt n$, var $1/n$; readout multiplier $1/\sqrt n$, var $1/n$) and gives embedding Adam LR $1/\sqrt n$ and readout Adam LR $1/\sqrt n$ [main:294, 300], vs `TP5_TABLE3` input Adam LR $1$ and output Adam LR $1/n$ (references.py:24). Applying the paper's own symmetry [main:443-451] with $\theta=\tfrac12$ (embedding) and $\theta=-\tfrac12$ (readout) maps them to $(1,\ 1/n)$, hence they agree; SGD likewise ($c\leftarrow c-2\theta$: embedding $1\to n$, readout $1\to1/n$, matching references.py:23). Hidden Adam $1/n$ and SGD $1$ agree directly. No mismatch, but note that comparing raw cells across papers requires this gauge conversion.
2. `tests/references.py:30-33` (`COMPLETE_D_P_EPS`: input $\epsilon\propto n^{-1}$, hidden $n^{-1}$, output $1$). This paper's per-layer $\epsilon_l\propto n^{-g_l}$ with the Gradient column at init [main:836-840]: in its $\mu$P gauge embedding $\epsilon\propto n^{-1/2}$, hidden $n^{-1}$, readout $n^{-1/2}$ [main:294-300]. Under the same gauge shifts as item 1 (a gauge shift $\theta$ multiplies the layer's gradient by $n^{-\theta}$), embedding becomes $n^{-1}$ and readout $n^{0}$, matching the Complete(d)P values in references.py. (Our computation, not a statement of the paper.) The paper itself says the per-layer $\epsilon$ prescription "has not been empirically validated" [main:840].
3. `docs/research/preconditioned_transfer.md:148-150`: "slow downward drift of optimal LR with scale in compute-optimal runs (possibly horizon effect, Everett et al.)". Paper: the optimal-LR exponent in the compute-optimal horizon is smaller (more negative) than at a fixed 50k steps in all 12 optimizer x parameterization settings, median difference 0.46 [main:1919]. Consistent with the note; the paper's measurement is for a global LR with default constants and is not a statement about the paper's own per-layer exponents.
4. CLAUDE.md (recipe step 3) states "Alignment is a stated assumption, not a hard-coded truth" and that CLT vs LLN scaling follows from it. This paper's $\alpha_l,\omega_l,u_l$ are three separate knobs per layer (parameter-data, parameter-parameter, and mixed), with $\omega_l$ the cross-layer one; the engine's single "alignment" knob corresponds to $\alpha_l=u_l$ (full vs no alignment) only, per [main:556-558]. The paper's empirical finding that realized alignment is intermediate and dynamic [main:645] is not recorded in our files.
5. `docs/research/function_space_lr.md:127` says depth-splitting exponent "encodes an alignment assumption and should be an engine parameter"; no corresponding statement in this paper (width only [main:437]).
