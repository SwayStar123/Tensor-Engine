# On the Parameterization of Second-Order Optimization Effective Towards the Infinite Width
arXiv 2312.12226v2 · Satoki Ishikawa, Ryo Karakida · source: references/papers/second_order_mup/main.tex (single content file, `\input{math_commands.tex}` only defines notation [L:6]; `\iclrfinalcopy` [L:143] and `iclr2024_conference` style, so this is the camera-ready ICLR 2024 text)

Anchor convention: `[L:N]` = `[tex: main.tex:N]`, relative to `references/papers/second_order_mup/`. Lines starting with `%` in the TeX are commented out and are not part of the paper; they are not transcribed. Paper labels are given as `label`. The macros `\com`, `\comk`, `\comn` only wrap text in black `\textcolor` [L:67-69] and are dropped. In the appendix the paper drops bold for vectors and matrices [L:716].

## 1. Scope and setting

- Architecture: $L$-layer fully connected network $u_l=W_lh_{l-1}+b_l$, $h_l=\phi(u_l)$, hidden width $M_l=M$ for $l=1,\dots,L-1$ (the analysis is stated to hold if $M_l=\alpha_lM$ with constants $\alpha_l>0$ [L:720-721]); $\phi$ differentiable and polynomially bounded; mean squared loss with a one-dimensional target; multi-dimensional targets and cross entropy are extensions [L:1189-1228]. CNNs/ResNets are treated empirically with "width" meaning number of channels [L:417-418].
- Optimizers: K-FAC (exponents $e_A,e_B$, with $e_A=e_B=1$ standard), Shampoo (exponent $e$ on each side halved: $-e/2$), and as special cases FOOF ($e_A=1,e_B=0$) and, in an appendix, layer-wise Gauss-Newton [L:240-260, L:1152-1187, L:1616-1626]. SGD is the $e_A=e_B=0$ case [L:1060].
- Scaling axis: width only. Depth is explicitly left open [L:668]. No batch-size, duration, weight-decay or momentum rules. Momentum and exponential moving averages are ignored in the derivation and checked empirically [L:1442-1446].
- Rules produced: abc-parameterization ($a_l,b_l,c_l$), and damping exponents $d_X$ with $\rho_X=\rho'_X/M^{d_X}$ for $X\in\{A,B,L,R\}$.
- Derived vs empirical: the rules follow from a one-step update from initialization (perturbation in the learning rate) under stated assumptions; the paper calls Proposition 4.1's derivation a "rough sketch" in the main text and gives the derivation in Appendix A [L:344-367, L:699-1150]. It says "mathematically rigorous evaluation of feature learning in general steps is curious as well", Tensor Programs "currently not applicable to the second-order parameterization" [L:671]. $t>1$ is verified empirically [L:370-371].

## 2. Notation and definitions

- Layers [L:215-219]: $\boldsymbol u_l=\boldsymbol W_l\boldsymbol h_{l-1}+\boldsymbol b_l$, $\boldsymbol h_l=\phi(\boldsymbol u_l)$ ($l=1,\dots,L$); $\boldsymbol W_l\in\mathbb R^{M_l\times M_{l-1}}$, $\boldsymbol h_l\in\mathbb R^{M_l}$. Loss [L:222-224]: $\mathcal L(\boldsymbol\theta)=\frac1n\sum_{i=1}^n\|y_i-f_{\boldsymbol\theta}(\boldsymbol x_i)\|^2$, $f_{\boldsymbol\theta}=u_L$.
- Generic second-order update [L:231]: $\boldsymbol\theta_{t+1}=\boldsymbol\theta_t-\eta\big(\boldsymbol C(\boldsymbol\theta_t)+\rho\boldsymbol I\big)^{-1}\nabla_{\boldsymbol\theta_t}\mathcal L(\boldsymbol\theta_t)$, $\boldsymbol C$ curvature matrix, $\rho$ damping.
- K-FAC [L:240-242]: $\boldsymbol W_{l,t+1}=\boldsymbol W_{l,t}-\eta(\boldsymbol B_l+\rho_{B_l}\boldsymbol I)^{-e_B}\nabla_{\boldsymbol W_l}\mathcal L(\boldsymbol\theta_t)(\boldsymbol A_{l-1}+\rho_{A_{l-1}}\boldsymbol I)^{-e_A}$ with $e_A=e_B=1$; $\boldsymbol B_l=\mathbb E[\boldsymbol\delta_l\boldsymbol\delta_l^\top]$, $\boldsymbol A_l=\mathbb E[\boldsymbol h_l\boldsymbol h_l^\top]$, $\boldsymbol\delta_l=\nabla_{\boldsymbol u_l}f_{\boldsymbol\theta}$, $\mathbb E$ an average over training samples. General exponents are introduced because some work uses only a part of the preconditioners, e.g. $(e_A,e_B)=(1,0)$ [L:243-244].
- Shampoo [L:251-259]: $\boldsymbol W_{l,t+1}=\boldsymbol W_{l,t}-\eta(\boldsymbol L_l+\rho_{L_l}\boldsymbol I)^{-e/2}\nabla_{\boldsymbol W_l}\mathcal L(\boldsymbol\theta_t)(\boldsymbol R_{l-1}+\rho_{R_{l-1}}\boldsymbol I)^{-e/2}$, with $\boldsymbol L_l=\mathbb E[\boldsymbol\delta_l\boldsymbol h_{l-1}^\top\boldsymbol h_{l-1}\boldsymbol\delta_l^\top]$, $\boldsymbol R_l=\mathbb E[\boldsymbol h_{l-1}\boldsymbol\delta_l^\top\boldsymbol\delta_l\boldsymbol h_{l-1}^\top]$, $\boldsymbol\delta_l=\nabla_{\boldsymbol u_l}\mathcal L$ (note: here $\delta_l$ is the gradient of the loss, in K-FAC the gradient of $f$). "In Shampoo, $e=1/2$ is applied" [L:260].
- Appendix definitions of the same [L:1363-1423]: NGD $\theta_{t+1}=\theta_t-\eta_t(F(\theta_t)+\rho I)^{-e}\nabla\mathcal L$ [L:1368]; K-FAC $F_l+\rho I\approx(B_l+\rho_BI)\otimes(A_{l-1}+\rho_AI)$, exponential moving averages $A_l^{(t+1)}=\xi A_l^{(t)}+(1-\xi)\mathbb E[h_lh_l^\top]$ (same for $B_l$) [L:1383-1390]; Shampoo $F^\mathrm{batch}_\mathrm{emp}+\rho I\approx(R_l+\rho_RI)\otimes(L_{l-1}+\rho_LI)$ [L:1403], with summation $L_l^{(t+1)}=L_l^{(t)}+\mathbb E[\delta_lh_{l-1}^\top h_{l-1}\delta_l^\top]$, $R_l^{(t+1)}=R_l^{(t)}+\mathbb E[h_{l-1}\delta_l^\top\delta_lh_{l-1}^\top]$ [L:1413-1422] ("ensures stable learning even at an infinite width limit" [L:1423]).
- abc-parameterization [L:266]: $\boldsymbol W_l=\boldsymbol w_l/M^{a_l}$, $\boldsymbol w_l\sim\mathcal N(0,\sigma'^2/M^{2b_l})$, $\eta_l=\eta'_l/M^{c_l}$. Invariance [L:285-288]: "scale-invariant to the constant shift $(a,b,c)\leftarrow(a,b,c)+(k,-k,-2k)$"; for second-order optimization "also has this indeterminacy and we can eliminate it by $a_l=0$"; all rules use $a_l=0$.
- Feature learning [L:271-274]: $\Delta\boldsymbol h_l:=\boldsymbol h_{l,t}-\boldsymbol h_{l,0}=\Theta(1)$ (eq. `eq:fl`); footnote [L:272]: "feature learning (Definition H.9) especially satisfying a stability condition (Theorem H.6) in (Yang and Hu 2021)"; coordinate size: $v=\Theta(M^a)$ means $\sqrt{\|v\|^2/M}=\Theta(M^a)$ for $v\in\mathbb R^M$. Lazy regime: $\Delta h_l=o(1)$ in hidden layers [L:276]. $W_l$ updated maximally: $\Delta\boldsymbol W_l\boldsymbol h_{l-1}=\Theta(1)$ [L:279-281].
- Damping scales [L:318-322]: $\rho_X=\rho'_X/M^{d_X}$ (eq. `eq:damp`), $X\in\{A,B,L,R\}$, $\rho'_X$ a positive constant.
- **Definition (Valid second-order optimization)** [L:967-972]: "Suppose that each preconditioning matrix $X$ has a damping term $\rho_X$ as $X+\rho_XI$. We define the second-order optimization as *valid* if the eigenvalues of $X$ have an equal width-dependent scale to the damping term, that is, $\rho_X=\Theta(\|X\|_2)$." Rationale [L:973]: it prevents the effect of the preconditioner from vanishing in the infinite-width limit and avoids damping going to zero faster, which could cause numerical instability for rank-deficient preconditioners.
- **Condition A.1** ($W_l$ updated maximally, `cond1`) [L:726-732]: $\Delta W_{l,t}h_{l-1,t}=\Theta(1)$, $\Delta W_{l,t}:=W_{l,t}-W_{l,0}$.
- **Condition A.2** ($W_L$ initialized maximally, `cond2`) [L:740-745]: $W_{L,0}\Delta u_{L-1,t}=\Theta(1)$. Combined with A.1: $f_t-f_0=\Delta W_{L,t}h_{L-1,t}+W_{L,0}\Delta h_{L-1,t}=\Theta(1)$ [L:747-748].
- One-step setup [L:785-797]: $\Delta W_{l,1}=\frac{\eta'}{M^{2a_l+c_l}}G_l$, $G_l:=P_A\nabla_{w_l}\mathcal L_0P_B$ with preconditioners $P_A,P_B$ (eq. `eqS:Prec`); $W_{l,1}h_{l-1,1}=(W_{l,0}+\frac{\eta'}{M^{2a_l+c_l}}G_l)\phi(u_{l-1,1}(\eta))$.
- Gradient and kernels [L:858-886]: $G_l=\delta_l\mathrm{diag}(\chi)h_{l-1}^\top$ with $h_l,\delta_l\in\mathbb R^{M_l\times n}$ (columns indexed by samples); $\delta_l=\phi'(u_l)\circ(W_{l+1}^\top\delta_{l+1})$ for $l<L-1$ [L:864], $\delta_L=e_n=(1,\dots,1)\in\mathbb R^n$; error vector $\chi:=y-f\in\mathbb R^n$; $G_lh_{l-1,0}=\delta_l\mathrm{diag}(\chi)(h_{l-1}^\top h_{l-1})$; $K^A_l:=h_l^\top h_l/M$, $K^B_l:=\delta_l^\top\delta_l$ (eq. `eqS:20`).
- K-FAC matrices in the appendix [L:991]: $A_l:=h_lh_l^\top$, $B_l:=\delta_l\delta_l^\top$ (without $\mathbb E$, one batch). Technical remark [L:993-995]: $B_l$ is defined with $\delta_l=\nabla_{u_l}f_\theta$; if defined via the derivative on $w_l$, multiply by $1/M^{a_l}$.
- $\mathrm{tr}(\cdot)$-based "rescaled damping" and heuristic damping: Section 4.

## 3. Assumptions

- **Assumption `ass_hu0`** [L:753-756]: $u_{l,0},h_{l,0}=\Theta(1)$ ($l<L$), $f_0=u_{L,0}=O(1)$. Consequence [L:759-765]: $a_1+b_1=0$, $a_l+b_l=1/2$ ($1<l<L$), $a_L+b_L\ge1/2$ (Theorem H.6 of Yang and Hu).
- **Assumption `ass_abL`** [L:767-770]: for feature learning $a_L+b_L>1/2$ (Assumption H.23 of Yang and Hu). Rationale [L:771]: for $a_L+b_L>1/2$, $f_0\to0$, while $a_L+b_L=1/2$ gives a Gaussian process with nonzero variance; the assumption makes the backpropagated error converge to a deterministic constant ($y-f_0\to y$), avoiding correlation between the error and trained features.
- **Assumption `ass:batch`** [L:961-964]: the gradient $\nabla_\theta\mathcal L$ and the preconditioners $P_A,P_B$ are calculated on the same batch of training samples at the first step. Used for the push-through identity [L:997].
- Valid second-order optimization (Definition above) is assumed throughout the derivation of Proposition 4.1 [L:323-324, L:966]; outside it "unusual switching between the first and second-order optimization is outside the scope" [L:372].
- One-step, infinitesimal perturbation in the learning rate [L:780-784, L:828-845]; momentum and exponential moving averages are not covered by the derivation (push-through identity is not available with an EMA) [L:1443].
- $\Theta(1)$ batch/dataset quantities: the matrices $K^A_l$, $K^B_l$ become deterministic constants as $M\to\infty$ for polynomially bounded $\phi$ and derivatives (via Tensor Programs, "almost sure convergence of the moments" [L:883-885]). The width-$M_0$ of the input is constant [L:919].
- Cross-entropy and multi-class: "easily obtain the same $\mu$P"; K-FAC's Fisher backward part becomes $B_l=\tilde\delta_l\Lambda\tilde\delta_l^\top$ with $\Lambda$ depending only on $f$ (width independent) [L:1217-1228].

## 4. Rules / parameterization tables

### 4.1 Table `table: abc-parametrization` ($\mu$P for K-FAC and Shampoo) [L:297-312]

Columns: Input weights & all biases | Output weights | Hidden weights. Each cell gives $(b,c)$ with $a_l=0$; $b$: init variance $\sigma'^2/M^{2b}$; $c$: learning rate $\eta'/M^{c}$.

| Row | Input weights & all biases | Output weights | Hidden weights |
|---|---|---|---|
| SP [L:305] | $b=0,\ c=0$ | $b=1/2,\ c=0$ | $b=1/2,\ c=0$ |
| SGD $(e=0)$ [L:306] | $b=0,\ c=-1$ | $b=1,\ c=1$ | $b=1/2,\ c=0$ |
| Shampoo $(e=\frac12)$ [L:307] | $b=0,\ c=-1/2$ | $b=1,\ c=1/2$ | $b=1/2,\ c=0$ |
| K-FAC $(e_{A,B}=1)$ [L:308] | $b=0,\ c=0$ | $b=1,\ c=0$ | $b=1/2,\ c=0$ |

(No $a$ row; all have $a_l=0$ [L:339].) The table has no damping column; damping scalings are in Proposition 4.1.

### 4.2 Proposition 4.1 (`prop4-1`) rules [L:326-341]

$$d_{A_l}=\begin{cases}-1&1<l\le L\\0&l=1\end{cases},\quad d_{B_l}=\begin{cases}0&l=L\\1&1\le l<L\end{cases},\quad d_{L_l},d_{R_l}=\begin{cases}1&l=1\\0&1<l<L\\-1&l=L\end{cases}\quad[L:329-331],$$
$$b_l=\begin{cases}0&l=1\\1/2&1<l<L\\1&l=L\end{cases},\qquad c_l=\begin{cases}e_B-1&l=1\\e_B-e_A&1<l<L\\1-e_A&l=L\end{cases},\quad a_l=0\quad[L:335-339],$$
"where we set $a_l=0$ and setting $e_A=e_B=e$ corresponds to Shampoo." In words [L:376-377]: $b_L=1$ for every method; "just by setting $b_L=1$, K-FAC with $\mu$P works for $c_l=0$. That is, K-FAC does not require scaling of the learning rate in contrast to the first-order gradient (SGD) ... unique to the K-FAC ($e=1$)".

### 4.3 General conditions from which the table follows

- First-order (SGD) conditions [L:946-955]:
$$2a_1+c_1+(a_L+b_L)=0,\quad2a_l+c_l-1+(a_L+b_L)=0,\quad2a_L+c_L-1=0,\quad a_L+b_L-1=0.$$
  Layer-wise decay exponents [L:903-916]: $\partial_{\eta'}(\Delta W_{l,1}h_{l-1,1})|_{\eta'=0}=\frac1{M^{2a_l+c_l-1}}\delta_l\mathrm{diag}(\chi)A_{l-1}=\Theta(1/M^{r_l})$, with $r_1=2a_1+c_1+(a_L+b_L)$, $r_l=2a_l+c_l-1+(a_L+b_L)$ ($1<l<L$), $r_L=2a_L+c_L-1$. Backward coordinate size [L:889-898]: $\delta_{L-1}=\Theta(W_L)=\Theta(1/M^{a_L+b_L})$, $(K^B_l)_{nn'}=\Theta(1/M^{2(a_L+b_L)-1})$, $\delta_l=\Theta(M^{-(a_L+b_L)})$ for $1\le l<L$. Condition A.2' output [L:940]: $\Theta(1/M^{a_L+b_L-1+r_{L-1}})$.
- K-FAC conditions [L:1047-1057] (equivalently main text [L:360-365]):
$$2a_1+c_1+e_B-(2e_B-1)(a_L+b_L)=0,\quad2a_l+c_l+e_A+e_B-1-(2e_B-1)(a_L+b_L)=0,\quad2a_L+c_L+e_A-1=0,\quad a_L+b_L-1=0.$$
  Exponents: $r_l=2a_l+c_l+e_A+e_B-1-(2e_B-1)(a_L+b_L)$ ($1<l<L$) [L:1016]; $r_L=2a_L+c_L+e_A-1$ [L:1021]; $r_1=2a_1+c_1+e_B-(2e_B-1)(a_L+b_L)$ [L:1029]; Condition A.2': $a_L+b_L-1+r_{L-1}=0$ [L:1044]. Valid damping from the derivation: $d_{A_l}=-1$, $d_{B_l}=2(a_L+b_L)-1$ for hidden layers [L:1008-1010]; $d_{A_l}=-1$, $d_{B_L}=0$ for $l=L$ [L:1019]; for $l=1$ [L:1027]: "$d_{A_l}=-1$, $d_{B_L}=2(a_L+b_L)-1$" as printed (see 9a).
- Shampoo conditions, general $e>0$ [L:1140-1150]:
$$2a_1+c_1+e-(2e-1)(a_L+b_L)=0,\quad2a_l+c_l+2e-1-(2e-1)(a_L+b_L)=0,\quad2a_L+c_L+e-1=0,\quad a_L+b_L-1=0;$$
  $r_l=2a_l+c_l+2e-1-(2e-1)(a_L+b_L)$ [L:1124], $r_1=2a_1+c_1+e-(2e-1)(a_L+b_L)$, $r_L=2a_L+c_L+e-1$ [L:1130-1131]; Condition A.2': $a_L+b_L-1+r_{L-1}=0$ [L:1137].
- Setting $e_A=e_B=0$ recovers the first-order case [L:1060].
- Matrix-form note (Shampoo, hidden layers) [L:1105-1107]: $\|h_{l-1}\mathrm{diag}(\chi)\delta_l^\top\delta_l\mathrm{diag}(\chi)h_{l-1}^\top\|_2=\Theta(1/M^{2(a_L+b_L)-2})$.

### 4.4 Damping rules

- **Heuristic damping used in practice for K-FAC** (eq. `eq: heuristics-damping`) [L:423-429]:
$$\rho_{A_{l-1}}\ (=1/\rho_{B_l}):=\sqrt{\frac{\mathrm{tr}(\boldsymbol A_{l-1})}{M}\frac{M}{\mathrm{tr}(\boldsymbol B_l)}\rho'}=O\big(\sqrt{M\cdot M^{2(a_L+b_L)-1}}\big),$$
  "that is $O(M)$ for the $\{a,b,c\}$ given in Proposition 4.1". Claimed consistent with the valid damping scales in hidden layers "but not in the input and output layers" [L:430]; causes $\Delta h_l$ to decay [L:431].
- **Rescaled damping proposed for K-FAC** (eq. `eq:damping-mup-trace`) [L:433-438]:
$$\rho_A^{Re}:=\rho'\,\mathrm{tr}(\boldsymbol h_{l-1}^\top\boldsymbol h_{l-1}),\qquad\rho_B^{Re}:=\rho'\,\mathrm{tr}(\boldsymbol\delta_l^\top\boldsymbol\delta_l).$$
  In the experiments the implementation is $\rho_A^{Re}=\frac{\rho}{M_{l-1}}\mathrm{tr}(\boldsymbol h_{l-1}^\top\boldsymbol h_{l-1})$, $\rho_B^{Re}=\frac{\rho}{M_l}\mathrm{tr}(\boldsymbol\delta_l^\top\boldsymbol\delta_l)$, with $\rho$ the proportionality constant [L:1294-1296].
- **Shampoo's standard heuristic** (a constant multiple of the largest eigenvalue of $L_l,R_l$) "is consistent with the $\mu$P in Proposition 4.1 and requires no modification" [L:442]; reason [L:1250-1261]: $L_l+\rho I$, $R_l+\rho I$ and $K_l+\rho I$ ($K_l=h_{l-1}^\top h_{l-1}\delta_l^\top\delta_l$, whose size is independent of width) share the largest eigenvalue, so max and mean eigenvalue of $K_l$ are of the same order.

### 4.5 FOOF [L:1616-1626]
$$b_l=\begin{cases}0&l=1\\1/2&1<l<L\\1&l=L\end{cases},\quad c_l=\begin{cases}-1&l=1\\-1&1<l<L\\0&l=L\end{cases},\quad d^A_l=\begin{cases}-1&1<l\le L\\0&l=1\end{cases}$$
"The $\mu$P for FOOF is immediately derived from Proposition 4.1" (with $e_A=1,e_B=0$).

### 4.6 Layer-wise Gauss-Newton [L:1152-1187]
$$b_l=\begin{cases}0&l=1\\1/2&1<l<L\\1&l=L\end{cases},\quad c_l=0,\quad d_l=\begin{cases}1&l=1\\0&1<l<L\\-1&l=L\end{cases},\quad\rho_l=\rho'_l/M^{d_l}\ [L:1180-1185].$$
"Thus $b_l$ and $c_l$ are the same as in K-FAC and $\rho_l$ is the same as in Shampoo" [L:1186]. Basis: $\nabla_{w_l}\mathcal L=\delta_l\mathrm{diag}(\tilde\chi_l)h_{l-1}^\top$ with $\tilde\chi_l=(\mathrm{diag}(\chi^2)J_lJ_l^\top+\rho_lI)^{-1}\chi$, $J_lJ_l^\top=(\delta_l\delta_l^\top)\circ(h_{l-1}h_{l-1}^\top)$ the layer-$l$ NTK matrix, which is $\Theta(1)$ for $1<l<L$, $\Theta(1/M)$ for $l=1$ and $\Theta(M)$ for $l=L$ (using $a_L+b_L=1$) [L:1163-1178].

### 4.7 Lazy-regime parameterization (Appendix `sec:A-5`) [L:1888-1954]

Uniform parameterization with $r_{l<L}=r$, $W_L$ satisfying conditions A.1, A.2; for K-FAC [L:1894-1903]:
$$2a_1+c_1-e_B(2r-1)=2r-1,\quad2a_l+c_l+e_A-e_B(2r-1)=2r,\quad2a_L+c_L+e_A-1=0,\quad a_L+b_L=1-r.$$
With $r=1/2$ (NTK parameterization) and $a_l=0$: $c_1=0$, $c_{l>1}=1-e_A$, $b_1=0$, $b_{l>1}=1/2$ [L:1905-1913]. Shampoo: $c_1=0$, $c_{l>1}=1-e$, $b_1=0$, $b_{l>1}=1/2$ [L:1921-1929]. Table `table:abc-parametrization-lazy` [L:1941-1954]:

| | Input weights & all biases | Output weights | Hidden weights |
|---|---|---|---|
| SGD [L:1948] | $b=0,\ c=0$ | $b=1/2,\ c=1$ | $b=1/2,\ c=1$ |
| Shampoo [L:1949] | $b=0,\ c=0$ | $b=1/2,\ c=1/2$ | $b=1/2,\ c=1/2$ |
| K-FAC [L:1950] | $b=0,\ c=0$ | $b=1/2,\ c=0$ | $b=1/2,\ c=0$ |
| FOOF [L:1951] | $b=0,\ c=0$ | $b=1/2,\ c=0$ | $b=1/2,\ c=0$ |

Consequences stated [L:1914-1917]: K-FAC in SP achieves the lazy regime for constant learning rates $\Theta(1)$; first-order ($e_A=0$) in SP requires $\Theta(1/M)$ learning rates for the lazy regime; "K-FAC is more likely to suffer from the lazy regime compared to (S)GD"; consistent with the parameterization of Karakida and Osawa 2020 (K-FAC in the NTK regime).

### 4.8 Batch size, duration, depth, weight decay, momentum

None in the source (depth listed as future work [L:668]).

## 5. Theorems, lemmas, propositions, corollaries

- **Proposition 4.1** ($\mu$P of second-order parameterization, `prop4-1`) [L:326-341]: "Consider the first one-step update of K-FAC and Shampoo in the infinite width limit. The second-order optimization becomes valid for [$d_A,d_B,d_L,d_R$ as in 4.2]. It admits the $\mu$P for feature learning at [$b_l,c_l$ as in 4.2] where we set $a_l=0$ and setting $e_A=e_B=e$ corresponds to Shampoo." Proof idea [L:344-367, L:983-1059, L:1063-1150]: (i) reduce $\mu$P to Conditions A.1', A.2' (below) by expanding to first order in $\eta'$; (ii) use the push-through identity (assumption `ass:batch`) so that the inverse acts on a width-independent $n\times n$ matrix: $\Delta W_lh_{l-1}=M^{-(2a+c)}\,\delta(\delta^\top\delta+\rho_BI)^{-e_B}\mathrm{diag}(\chi)(h^\top h+\rho_AI)^{-e_A}h^\top h$ (eq. `eq: push-through-dwu`); (iii) read off orders: $K^A$ is $\Theta(1)$ so valid damping is $d_A=-1$ in hidden layers; $K^B=\Theta(M^{-(2(a_L+b_L)-1)})$ gives $d_B=2(a_L+b_L)-1$; input and output layers handled separately ($h_0$ has $\Theta(1)$ coordinates; $\delta_L=\Theta(1)$); (iv) set the exponents $r_l=0$ and the Condition A.2' exponent to zero; fix $a_l=0$. For Shampoo the same with $g(XY)X=Xg(YX)$ applied to the matrix power, after choosing the damping so that a convergent matrix series expansion exists [L:1107].
- **Lemma (push-through identity, `lem:A6`, "e.g. Petersen and Pedersen 2008")** [L:1089-1094]: for any analytic function $g$ and real matrices $X,Y$, $g(XY)X=Xg(YX)$. For K-FAC with $e_A,e_B\in\{0,1\}$ the version $(I+XY)^{-1}X=X(I+YX)^{-1}$ is used [L:997].
- **Conditions A.1, A.2** and **Definition (valid)** as in Sections 2 and 3.
- **Perturbation reduction** [L:780-845]: with $\partial_{\eta'}$ at $\eta'=0$, $\partial_{\eta'}h_{l,1}|_{\eta'=0}=\phi'(u_l)\circ\frac1{M^{2a_l+c_l}}G_lh_{l-1,0}+\sum_{k=1}^{l-1}\frac{\partial h_{l,0}}{\partial u_{l-k}}\circ v(l,k)$ for $l<L$ [L:806-808], $\partial_{\eta'}f_{t=1}|_{\eta'=0}=\frac1{M^{2a_L+c_L}}G_Lh_{L-1,0}+W_{L,0}\partial_{\eta'}h_{L-1,1}|_{\eta'=0}$ [L:812], $v(l,k):=\frac1{M^{2a_{l-k}+c_{l-k}}}G_{l-k}h_{l-k-1,0}$ [L:817]; conditions become **Condition A.1'** $\frac1{M^{2a_l+c_l}}G_lh_{l-1,0}=\Theta(1)$ [L:833] and **Condition A.2'** $W_{L,0}\partial_{\eta'}h_{L-1,1}|_{\eta'=0}=\Theta(1)$ [L:839]. "If Conditions A.1' and A.2' hold, it implies [the derivatives] of $\Theta(1)$ and then the feature learning appears" [L:844].
- **Implicit bias of K-FAC at zero last-layer initialization** (informal, Section 4.3) [L:445-492, L:1461-1582]: with zero last-layer init ($b_L=\infty$), SGD's one-step weight is $W_{L,t=1}=\eta_Lh_{L,0}y$ ($\Theta(1/M)$, "regarded as weights initialized by $\mu$P", feature learning starts at the second step; also true for $b_L>1$ [L:462-471]); K-FAC's one-step weight is $W_{L,t=1}=\eta_L(h_{L-1,0}h_{L-1,0}^\top+\rho_AI)^{-1}h_{L,0}y$ [L:474-476], "an NNGP solution (Lee et al. 2017)"; "when the batch size is close to the full batch size or the learning rate is set considerably low, moving away from the NNGP solution becomes challenging and does not incur feature learning" [L:478-481]. No theorem.
- **Heuristic damping fails for K-FAC** (derivation in Appendix `sec:A-6`, informal) [L:1232-1248]: the heuristic gives for the input layer $\rho_{A_{l-1}}(=1/\rho_{B_l}):=\sqrt{\frac M{\mathrm{tr}(B_l)}\rho}=\Theta(M^{(a_L+b_L)-1/2})$ (eq. `eq: heuristics-damping-input` [L:1237-1239]); the appropriate scales per eq. `eq:damp_d` are $\rho_A=\Theta(1)$, $\rho_B=\Theta(1/M^{2(a_L+b_L)-1})$ [L:1241]; both heuristic dampings are larger than appropriate and $\rho_A\rho_B=1$, so $\Delta W_1h_0$ has the order of SGD [L:1242-1243]: $\partial_{\eta'}(\Delta W_{1,1}h_{0,1})|_{\eta'=0}=\Theta(1/M^{2a_1+c_1+a_L+b_L})$ [L:1246], so $\Delta h_1$ decays when $c_1=0$ and $b_L\ge0$ [L:1248].

## 6. Derivation logic / heuristics

1. $\mu$P conditions as in Tensor Programs: feature learning $\Delta h_l=\Theta(1)$ via Conditions A.1 and A.2 [L:268-283, L:707-750]. Only the first gradient step is analysed [L:283, L:370].
2. Expand in the learning rate $\eta'$ at $\eta'=0$ (Appendix `sec:A-2`) so that A.1, A.2 become explicit expressions A.1', A.2' [L:776-845]. Remark: this is the same argument as Section H.7 of Yang and Hu but evaluating $h_{l,1}$ directly instead of the feature kernel $\|h_{l,1}\|^2$ [L:781-783].
3. First-order exercise [L:849-955]: $G_lh_{l-1}=\delta_l\mathrm{diag}(\chi)(h_{l-1}^\top h_{l-1})$; $K^A=\Theta(1)$, $K^B=\Theta(M^{-(2(a_L+b_L)-1)})$; derive $r_l$; $\chi=\Theta(1)$ under Assumption `ass_abL`; $r_1$ lacks the $-1$ because $M_0=\Theta(1)$ [L:919]; $r_L$ lacks $a_L+b_L$ because $\delta_L=\Theta(1)$ [L:920].
4. Second-order [L:958-1150]: define valid damping; use push-through to move the inverse to the sample ($n\times n$) space; compute orders of $K^A_{l-1}$, $K^B_l$ to fix $d_A,d_B$; condition on $r_l=0$ yields the $c_l$; $a_L+b_L=1$ from A.2'. Fix $a_l=0$.
5. Explanation of K-FAC needing no LR scaling (K-FAC's preconditioning "effectively achieves the $\mu$P's scaling of learning rates of the first-order gradient" [L:377]).
6. Damping: heuristic damping (average eigenvalue style) vs valid damping ($\rho_X=\Theta(\|X\|_2)$); use traces to build unified rescaled damping for all layers, and "provides the heuristic scales of the preconditioners (i.e., trace) as proportional coefficients" [L:433-439]. In practice the paper chooses damping by the rescaled trace form rather than by `eq:damp` because the optimal $\rho'_A$ and $\rho'_B$ differ (one extra HP) and the eigenvalues change over training [L:1846-1861].

## 7. Empirical claims

General setup: second-order optimizers implemented on the ASDL library [L:1293]; "width" for CNN/ResNet = channels. Coordinate checks and LR/damping transfer figures are in `figures/`/`appendix_figure/` (PDFs, not TeX; their data are not reproduced).

- **Coordinate checks** (Fig. `fig: coordinate` [L:382-395], setup [L:1299-1304]): $\Delta h_l$ at iteration 10, 3-layer MLP on MNIST and Myrtle-5 on CIFAR10, cross entropy, training set reduced to 256 samples, full batch, no augmentation. Claim: $\Delta h_l$ in $\mu$P is width independent; in SP it depends on width; for K-FAC the default damping heuristic breaks it and the rescaled damping fixes it (3rd column). Independent of EMA and activation (Fig. `fig:ema-decay-dh` [L:1430-1440], Fig. `fig:dh-mlp-tanh` [L:1448-1455]; 3-layer MLP on CIFAR10 and MNIST).
- **Preconditioner order stays constant in training** (Fig. `fig: k-fac-precond` [L:397-412], setup [L:1306-1309]): 3-layer MLP on FashionMNIST, $\eta=0.001$, $\rho=1$; K-FAC curvature order unchanged; input-layer curvature $\propto M$, output layer $\propto1/M$.
- **NNGP implicit bias** (Fig. `fig:nngp` [L:448-456], setup [L:1311-1322]): 3-layer CNN on FashionMNIST, MSE, dataset reduced to 1024, full batch, 50 epochs; only $b_L$ varied from $\mu$P; LR grid $2^z$, $z\in\{1,0,-1,\dots,-20\}$; damping $\rho=1$ for K-FAC, $10^{-3}$ for Shampoo. Claim: K-FAC accuracy highest only at $b_L=1$; SGD and Shampoo have almost the same accuracy for $b_L=1$ and $b_L\gg1$ [L:488]. Table `table: b-output-k-fac` [L:494-517] (test accuracy, 3-layer CNN, FashionMNIST, dataset 1024, LR tuned per batch size; bold = best in the TeX):

| Optimizer | $b_L$ | bs 4 | bs 16 | bs 64 | bs 256 | bs 1024 |
|---|---|---|---|---|---|---|
| SGD | 0.5 | 82.60 | 80.91 | 78.86 | 74.50 | 66.83 |
| SGD | 1.0 | 83.62 | 83.61 | 82.10 | 77.99 | 73.40 |
| SGD | 64.0 | **83.98** | **83.82** | **82.60** | **79.53** | **74.63** |
| K-FAC | 0.5 | 83.18 | **84.17** | 83.75 | 84.07 | 80.25 |
| K-FAC | 1.0 | **83.84** | 84.16 | **84.29** | **84.33** | **83.21** |
| K-FAC | 64.0 | 81.56 | 82.72 | 82.63 | 79.51 | 75.37 |

  Claims [L:489-491]: $b_L=1$ is consistently better than $b_L=0.5$ and $b_L=64$ for K-FAC but not for SGD; the gap between $b_L=1$ and $64$ decreases as batch size decreases. Appendix [L:1461-1582]: same under cross entropy (Fig. [L:1488-1496]), several architectures (Fig. [L:1506-1517]: MLPs on MNIST, others on FashionMNIST, 1024 samples; MLP and CNN full batch, Myrtle and ResNet18 minibatch 128), without momentum (Fig. [L:1521-1552]: K-FAC $b_L=1$ best or near-best, $b_L=64$ lower; the table there reports training accuracy [L:1535] and gives K-FAC $b=64$ 75.94-77.28 vs $b=1$ 79.10-83.92 across batch sizes 4-1024). In ResNet-18 the maximum "appears to be obtained at $b_L=2$, but this may be due to the constant factor rather than order" [L:1504]. Optimal LR for $b=64$ is smaller because the NNGP solution is "a sharp local solution" [L:1469-1470]. Word2Vec (Fig. [L:1561-1569], HP grid [L:1576-1578]): K-FAC accurate only around $b_L=1$, Shampoo around 40% accuracy over a wide range of $b_L$.
- **Wider is better** (Fig. `fig:training_curve` [L:528-548]; setup [L:1324-1333]): CBOW on WikiText2 with Shampoo $\eta=0.1$, $\rho=10^{-6}$, $\tau=0.1$ (word-analogy accuracy on WordSim353, words appearing more than 128 times); ResNet18 on CIFAR100 with K-FAC $\eta=0.003$, $\rho=10$, $\tau=0.5$, cross entropy with label smoothing, augmentations RandomCrop, RandomHorizontalFlip, AutoAugment, Cutout. In SP the embedding stays at initialization in the infinite-width limit and accuracy decreases with width; in $\mu$P wider models match or outperform narrower ones, most evident early in training [L:556-559, L:600-602].
- **Test accuracy vs width** (Table `table: resnet-val-acc` [L:562-582]; training 300 epochs for VGG19 and ResNet18 on CIFAR100, 55 epochs for ResNet50 on ImageNet; $\eta=0.01$ for VGG19 K-FAC, $\eta=0.001$ for ResNet18 Shampoo, $\eta=0.2$ for ResNet50 K-FAC, $\eta=0.003$ otherwise [L:1360-1361]; learning rate "slightly small to enlarge the effect of infinite width" [L:577]; SP columns = absolute accuracy, $\mu$P columns = difference from SP; "-" not run):

| width | VGG19 K-FAC SP | $\mu$P | VGG19 Shampoo SP | $\mu$P | ResNet18 K-FAC SP | $\mu$P | ResNet18 Shampoo SP | $\mu$P | ResNet50 (ImageNet) K-FAC SP | $\mu$P |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 64.96 | +0.31 | 63.86 | -0.28 | 66.81 | +0.23 | 66.42 | +0.03 | 61.94 | +0.17 |
| 2 | 72.08 | +0.65 | 70.55 | -0.66 | 72.16 | +0.28 | 69.99 | +0.22 | 62.00 | +0.12 |
| 4 | 76.38 | +0.22 | 74.61 | +0.80 | 74.38 | +0.88 | 73.85 | +0.42 | 75.64 | +0.26 |
| 8 | 78.27 | +0.31 | 76.83 | +0.65 | 74.96 | +1.98 | 76.11 | +1.04 | 78.63 | +0.13 |
| 16 | - | - | 78.11 | +0.56 | 74.26 | +4.00 | 77.91 | +0.61 | - | - |

  Original models correspond to width 4 [L:596]. Appendix [L:1707-1782]: ResNet18 on CIFAR10 (Table [L:1716-1735], 100/200/300 epochs, K-FAC and Shampoo, $\eta=0.003$, $\rho'=10$, e.g. width 16, 300 epochs: K-FAC 95.31 SP vs +0.72 $\mu$P; Shampoo 96.49 vs +0.24); ResNet50 on CIFAR100 (Table [L:1737-1757], e.g. width 8, 300 epochs: K-FAC 68.56 SP vs +12.09 $\mu$P; Shampoo 78.08 vs +1.74; K-FAC width-1 last-layer std tuned to 1/16 of the SP default [L:1754]); mean over 5 seeds with std (Table [L:1764-1782], e.g. ResNet18 K-FAC width 16: SP $74.29_{(0.41)}$, $\mu$P $78.12_{(0.25)}$; the TeX table headers read "VGG19 (C100) Shampoo / ResNet18 (C100) K-FAC / ResNet18 (C100) Shampoo"). Fig. `fig:k-fac-mup-lr` (ResNet50 on ImageNet, K-FAC $\rho=0.001$, $\tau=0.05$, label smoothing, gradient clipping of Grosse and Martens 2016): $\mu$P higher accuracy than SP for any fixed learning rate, especially small ones [L:604-606, L:1335-1340].
- **LR transfer** (Fig. `fig:zero-transfer` [L:621-636]; setup [L:1342-1353]): MSE, 1024 samples. MLP on MNIST 20 epochs (K-FAC $\rho=0.001$ heuristic damping, $\rho=1$ rescaled); CNN on FashionMNIST 50 epochs ($\rho=1$ heuristic, $\rho=100$ rescaled); ResNet18 on FashionMNIST 20 epochs ($\rho=10$ both). Claim: in $\mu$P (K-FAC, rescaled damping) the optimal LR $\eta'$ is fixed with width and wider is better; in SP for SGD the optimal LR decreases with width; with SP K-FAC and heuristic damping the optimum shifts; "if MLP is trained with SP in K-FAC, test accuracy at width $=16384$ is lower than width $=512$" [L:618]. Also holds for the full dataset (Fig. [L:1655-1664], MLP and CNN on FashionMNIST), Shampoo (Fig. [L:1592-1614]; "In Shampoo, the learning rate is stable even in SP while in $\mu$P, the wider model achieves higher accuracy over a wide range of learning rates" [L:1589]), FOOF (Fig. [L:1632-1645]; "SP for FOOF is a stable parameterization"), activation tanh and cross-entropy (Fig. [L:1690-1700]). ResNet50 on ImageNet (Table `table: imagenet-lr-width` [L:1667-1687], width 0.5/1.0/2.0, LR 0.025-0.4): best at LR 0.2 for all widths (70.56, 75.92, 78.79; at LR 0.4 width 2.0 gives 47.64) [L:1672-1677]. UP (uniform/lazy parameterization) transfers the learning rate but accuracy is lower than $\mu$P (Fig. [L:1932-1939]; "in K-FAC SP is equal to the UP").
- **Damping transfer** (Fig. `fig:k-fac-damping-transfer` [L:641-658]; setup [L:1355-1357]): 3-layer CNN on FashionMNIST, 50 epochs, $\eta=0.003$, MSE, 1024 samples; under heuristic damping the optimal damping increases with width, under rescaled damping it is width independent; same for MLP (Fig. [L:1866-1880]: MNIST 1024 samples and FashionMNIST full dataset; "the maximum damping value that does not diverge increases as the width increases" with heuristics). Fixed-scaling check (Fig. `fig:k-fac-d-scale` [L:1817-1829], grid [L:1850-1854]: 3-layer MLP on MNIST, K-FAC, 1024 samples, MSE, LR 0.01, $\rho'_A=2^z$ for $z\in\{0,\dots,10\}$ and $\rho'_B=2^z$ for $z\in\{0,-1,\dots,-10\}$): best validation accuracy at $(d_A,d_B)=(-1,1)$ [L:1855-1856]. Mean eigenvalues of $A_l,B_l$ change during training and both damping forms track them (Fig. [L:1831-1844]; ResNet18 on CIFAR10 and CIFAR100 with K-FAC).
- **Distance from initial weights** (Fig. `fig:distance-from-initial-weight` [L:1785-1810]): $\Delta W/|W|$ in early training is $\approx0$ for longer in wider SP models (VGG19 and ResNet50 on CIFAR100 with K-FAC); under $\mu$P the point where weights leave initialization is width independent.

## 8. Reference code pointers

- Implementation: ASDL library (Osawa et al. 2023) [L:1293]. No repository link of the authors in the TeX. ResNet CIFAR10 code: https://github.com/uoguelph-mlrg/Cutout [L:1279]; ImageNet models from PyTorch Image Models (timm) [L:1280]; gradient clipping from Grosse and Martens 2016 [L:1339].
- No pseudocode in the paper.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, input-layer damping exponent in the K-FAC derivation contradicts Proposition 4.1.** Proposition 4.1 gives $d_{A_l}=0$ for $l=1$ [L:329] and the derivation reasons $(h_0^\top h_0+\rho_AI)^{-e_A}h_0^\top=\Theta(1)$ (the Gram matrix of a constant-size input is $\Theta(1)$) [L:1026], which implies $d_A=0$; yet the line after prints "$d_{A_l}=-1$, $d_{B_L}=2(a_L+b_L)-1$" for the $l=1$ case [L:1027]. For $l=1$ the damping that is meant is $d_{B_1}=2(a_L+b_L)-1$ ($=1$, Proposition [L:330]); "$d_{B_L}$" is a typo for $d_{B_1}$ and "$d_{A_l}=-1$" contradicts $d_{A_1}=0$.
2. **VERIFIED, typo: damping set equal to an exponent.** [L:1107] "By setting $\rho_{R_{l-1}}=(a_L+b_L)-1$ and taking a certain constant $\rho'_{R_{l-1}}$ ..." equates a damping with an exponent; by the definition [L:320] the damping is $\rho_R=\rho'_R/M^{d_R}$, so the sentence mixes $\rho_R$ and the exponent $d_R$. The norm computed at [L:1105] is $\Theta(M^{-(2(a_L+b_L)-2)})=\Theta(1)$ for $a_L+b_L=1$, matching $d_{R_l}=0$ for hidden layers in [L:331].
3. **VERIFIED by recomputation, exponent in the input-layer heuristic damping.** Recomputing from the paper's own scales [L:889-898]: $\mathrm{tr}(B_l)=\|\delta_l\|_F^2=\Theta(M\cdot M^{-2(a_L+b_L)})$, so $M/\mathrm{tr}(B_l)=\Theta(M^{2(a_L+b_L)})$ and $\sqrt{M\rho/\mathrm{tr}(B_l)}=\Theta(M^{a_L+b_L})$ ($=O(M)$ for $a_L+b_L=1$, as the main text says [L:429]), whereas [L:1238] prints $\Theta(M^{(a_L+b_L)-1/2})$. With $M^{a_L+b_L}$ and the paper's appropriate scale $\rho_B=\Theta(M^{-(2(a_L+b_L)-1)})$ [L:1241], the heuristic $\rho_B=1/\rho_A=M^{-(a_L+b_L)}$ equals the appropriate $\rho_B$ at $a_L+b_L=1$ and only $\rho_A$ would be too large, contradicting the statement that "$\rho_A$ and $\rho_B$ are both larger than the appropriate damping scale" [L:1242]. With the printed $-1/2$ both are larger. The exponent difference of $1/2$ is not explained. The qualitative conclusion for the output layer ($\rho_B$ should be $\Theta(1)$ [L:331] but heuristic gives $\rho_B=1/\rho_A\sim1/M$) is not affected.
4. **VERIFIED, loose index labelling.** $d_{A_l}$ in Proposition 4.1 is indexed by the layer whose update it damps ($\rho_{A_{l-1}}=\rho'/M^{d_{A_l}}$), while the matrices carry index $l-1$ [L:240, L:329]; Shampoo's $d_{L_l},d_{R_l}$ likewise. Also [L:1128] says "carefully handling $R_L$ for $l=L$ and $L_0$ for $l=0$" where $l=1$ is meant.
5. **VERIFIED, minor inconsistencies.** [L:1173] has `Section \label{sec:A-2-1}` where `\ref` is meant; the caption of the ResNet18 CIFAR10 table says "Test Accuracies of ResNet18 on CIFAR10. We trained ResNet18 on CIFAR100 with $\eta=0.003,\rho'=10$" [L:1730-1732]; the symbol $\tau$ appears in the training settings [L:1325, L:1330, L:1336] and is never defined; Table `table: wo-momentum-b-output-k-fac` is a `tabular` inside a `figure` environment and is referenced as a Figure [L:1531-1554]. None affects the rules.
6. **SUSPECTED, Shampoo exponent convention.** Shampoo is written with exponent $-e/2$ on each side [L:251] and "$e=1/2$ is applied" [L:260], but Proposition 4.1 sets "$e_A=e_B=e$" for Shampoo [L:339] and Table `table: abc-parametrization` uses $e=1/2$ in $c=e-1$, $1-e$ [L:307]. The Shampoo derivation [L:1140-1150] uses $e$ directly in the conditions, so $e$ in the conditions plays the role of the sum of the left and right exponents, i.e. $e_A=e_B=e$ is not the exponent on each side ($e/2$). Consistent as derived, but the phrase "$e_A=e_B=e$" and the K-FAC-style update [L:240] do not say so; the conditions for Shampoo [L:1144-1147] coincide with the K-FAC conditions [L:1051-1054] at $e_A=e_B=e$ because $L_l,R_l$ are quadratic in the gradient (eigenvalue $\propto(h^\top h)(\delta^\top\delta)$).

### 9b. Discrepancies between this paper and our files

No `docs/research/` note is devoted to this paper, and `tests/references.py` does not record its rules (searched `docs/research/*.md` and `tests/references.py` for "Ishikawa", "Karakida", "K-FAC", "KFAC", "damping", "second-order"). The only citation is `docs/research/preconditioned_transfer.md:39` ("Unblocked Shampoo ... (reproduces Ishikawa & Karakida)"), which repeats the claim in the matrix-preconditioning paper [precond_transfer L:392].

Check of that claim against this paper's rules (our computation, not either paper's statement): this paper's Shampoo with $e_A=e_B=e$ gives $c_1=e-1$ (input, $d_\mathrm{in}=\Theta(1)$, $d_\mathrm{out}=M$), $c_l=0$ (hidden), $c_L=1-e$ (output, $d_\mathrm{in}=M$, $d_\mathrm{out}=\Theta(1)$) [L:336], with $\eta=\eta'/M^c$, so $\eta\propto M^{1-e},1,M^{-(1-e)}$, which is $(d_\mathrm{out}/d_\mathrm{in})^{1-e}$ in each case. The matrix-preconditioning paper's unblocked cell is $(d_\mathrm{out}/d_\mathrm{in})^{1-(e_L+e_R)}$ [precond_transfer L:303, L:943]. They coincide when $e=e_L+e_R$, which is consistent with Shampoo exponent $e/2$ per side [L:251] (9a item 6). SGD ($e=0$): $\eta\propto d_\mathrm{out}/d_\mathrm{in}$ in both [L:306; precond_transfer L:830]. Damping: this paper's Shampoo $d_{L_l},d_{R_l}=1,0,-1$ [L:331] gives $\rho\propto1/M,1,M$ for input/hidden/output, which is $\propto d_\mathrm{in}/d_\mathrm{out}$, equal to the matrix-preconditioning paper's width-only Shampoo damping $\epsilon_{L,R}=\Theta(d_\mathrm{in}/d_\mathrm{out})$ [precond_transfer L:386, L:1644 with $L=1$]. No mismatch found. The note's statement is consistent with both sources; the note does not discuss K-FAC, FOOF, damping heuristics or the zero-init NNGP effect, which this paper adds.
