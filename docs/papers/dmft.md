# Self-Consistent Dynamical Field Theory of Kernel Evolution in Wide Neural Networks
arXiv 2205.09653v3 · Blake Bordelon, Cengiz Pehlevan · source: references/papers/dmft/neurips_2022.tex (the only `.tex` file; `\documentclass{article}` [D:1], loads `neurips_2022.sty`, bibliography `neurips_2022.bbl`; no `\input`/`\include`).

Anchor convention: `[D:n]` = `neurips_2022.tex:n`, relative to `references/papers/dmft/`. TeX comments (`%`) are not part of the paper and are not transcribed.

## 1. Scope and setting

- Architecture [D:254-257]: fully-connected network, $L$ hidden layers, equal width $N$ (unequal widths in App. `app:vary_width_init`); convolutional (infinitely many channels) in App. `app:cnn`. Twice-differentiable activation $\phi$. Output multiplier $1/\gamma$, "NTK-parameterization" form with unit-variance Gaussian weights, equivalent to $\mu$P (App. `app:equiv_par`).
- Optimizer: gradient flow $\frac d{dt}\bm\theta=-\gamma^2\nabla_{\bm\theta}\mathcal L$ [D:258]; extensions to momentum [D:1633-1652], discrete time [D:1654-1710], weight decay [D:399, D:1421-1437], Langevin/Bayesian [D:1465-1632]. No Adam.
- Scaling axes: width $N\to\infty$ with $\gamma_0=\gamma/\sqrt N=\mathcal O_N(1)$ [D:278]; $t,P=\mathcal O_N(1)$ (time and number of samples fixed) [D:284, D:495]. Depth $L$ is fixed, not scaled (the depth dependence is studied only as a function of $L$ at finite $L$: kernel changes grow with $L$). Batch size and training duration are not parameterized.
- Proved vs empirical: derivations use the Martin-Siggia-Rose-De Dominicis-Janssen path integral and a saddle point, "not entirely rigorous and relies on heuristic physics techniques" [D:495]. Experiments check the theory on tanh MLPs, deep linear networks, ReLU networks with weight decay, and CIFAR CNNs [D:345-483].
- Main claims [D:203-210]: a DMFT for infinite-width feature learning with a scalar $\gamma_0$ interpolating lazy ($\gamma_0\to0$) and rich regimes; at $\gamma_0=1$ the saddle-point stochastic process equals the Tensor Programs process of Yang & Hu; a polynomial-time alternating Monte-Carlo solver; comparison with perturbation theory and with the gradient independence ansatz.

## 2. Notation and definitions

Macros [D:49-107]: `\x`=$\bm x$, `\w`=$\bm w$, `\W`=$\bm W$, `\h`=$\bm h$, `\g`=$\bm g$, `\r`=$\bm r$ (defined three times, [D:64, D:67, D:100]; the last, [D:100], is `\bm r`), `\u`=$\bm u$, `\z`=$\bm z$, `\y`=$\bm y$ (defined at [D:65] as `\mathbf y` and redefined at [D:102] as `\bm y`), `\K`=$\bm K$, `\H`=$\bm H$, `\G`=$\bm G$, `\A`=$\bm A$, `\B`=$\bm B$, `\C`=$\bm C$, `\D`=$\bm D$, `\I`=$\mathbf I$, `\Q`=$\bm Q$, `\E`=$\bm E$, `\X`=$\bm X$, `\F`=$\bm F$, `\Z`=$\bm Z$, `\R`=$\mathbf R$, `\bmFh`=$\hat{\bm F}$, `\bmGh`=$\hat{\bm G}$, `\hbf`=$\hat{\bm f}$, `\hbg`=$\hat{\bm g}$, `\Ddotphi`=$\mathcal D_{\dot\phi}$; `\widefbox` is a boxed-equation helper [D:49].

- Network [D:256]: $f_\mu=\frac1{\gamma\sqrt N}\mathbf w^L\cdot\phi(\mathbf h^L_\mu)$, $\mathbf h^{\ell+1}_\mu=\frac1{\sqrt N}\mathbf W^\ell\phi(\mathbf h^\ell_\mu)$, $\mathbf h^1_\mu=\frac1{\sqrt D}\mathbf W^0\mathbf x_\mu$. Trainable $\bm\theta=\mathrm{Vec}\{\mathbf W^0,\dots,\mathbf w^L\}$; all initialised $W^\ell_{ij}\sim\mathcal N(0,1)$ [D:258]. Input $\mathbf x_\mu\in\mathbb R^D$; $P$ samples indexed $\mu,\alpha$.
- Flow [D:258]: $\frac d{dt}\bm\theta=-\gamma^2\nabla_{\bm\theta}\mathcal L$; "The choice of learning rate $\gamma^2$ causes $\frac d{dt}\mathcal L|_{t=0}$ to be independent of $\gamma$."
- Backward variables [D:258]: $\mathbf g^\ell_\mu=\gamma\sqrt N\frac{\partial f_\mu}{\partial\mathbf h^\ell_\mu}=\dot\phi(\mathbf h^\ell_\mu)\odot\mathbf z^\ell_\mu$, pre-gradient $\mathbf z^\ell_\mu=\frac1{\sqrt N}\mathbf W^{\ell\top}\mathbf g^{\ell+1}_\mu$.
- Kernels [D:267]: $\Phi^\ell_{\mu\alpha}(t,s)=\frac1N\phi(\mathbf h^\ell_\mu(t))\cdot\phi(\mathbf h^\ell_\alpha(s))$, $G^\ell_{\mu\alpha}(t,s)=\frac1N\mathbf g^\ell_\mu(t)\cdot\mathbf g^\ell_\alpha(s)$. Base cases [D:274]: $G^{L+1}_{\mu\alpha}(t,s)=1$, $\Phi^0_{\mu\alpha}(t,s)=K^x_{\mu\alpha}=\frac1D\mathbf x_\mu\cdot\mathbf x_\alpha$.
- NTK [D:270-272]: $K^{NTK}_{\mu\alpha}(t,s)=\nabla_\theta f_\mu(t)\cdot\nabla_\theta f_\alpha(s)=\sum_{\ell=0}^LG^{\ell+1}_{\mu\alpha}(t,s)\Phi^\ell_{\mu\alpha}(t,s)$; $\frac d{dt}f_\mu(t)=\sum_{\alpha=1}^PK^{NTK}_{\mu\alpha}(t,t)\Delta_\alpha(t)$, $\Delta_\mu(t)=-\frac{\partial\mathcal L}{\partial f_\mu}|_{f_\mu(t)}$.
- Mean-field limit [D:278]: $N,\gamma\to\infty$ with $\gamma_0=\gamma/\sqrt N=\mathcal O_N(1)$; "the only $N$-scaling which allows feature learning as $N\to\infty$" (shown in App. `app:equiv_par`) [D:280]. $\gamma_0=0$ is the NTK limit [D:280]. Learning rate in experiments $\eta=\eta_0\gamma^2=\eta_0\gamma_0^2N$ [D:723, D:760].
- Initial-weight fields [D:295]: $\bm\chi^{\ell+1}_\mu(t)=\frac1{\sqrt N}\mathbf W^\ell(0)\phi(\mathbf h^\ell_\mu(t))$, $\bm\xi^\ell_\mu(t)=\frac1{\sqrt N}\mathbf W^\ell(0)^\top\mathbf g^{\ell+1}_\mu(t)$.
- Response/correlation order parameters $A^\ell,B^\ell$: [D:332] $A^\ell_{\mu\alpha}(t,s)=\gamma_0^{-1}\langle\frac{\delta\phi(h^\ell_\mu(t))}{\delta r^\ell_\alpha(s)}\rangle$, $B^\ell_{\mu\alpha}(t,s)=\gamma_0^{-1}\langle\frac{\delta g^{\ell+1}_\mu(t)}{\delta u^{\ell+1}_\alpha(s)}\rangle$.
- Alignment [D:363]: $A(\bm\Phi^{DMFT},\bm\Phi^{NN})=\frac{\mathrm{Tr}\,\bm\Phi^{DMFT}\bm\Phi^{NN}}{|\bm\Phi^{DMFT}||\bm\Phi^{NN}|}$.
- Vectorization [D:384]: $\mathbf h^\ell=\mathrm{Vec}\{h^\ell_\mu(t)\}_{\mu\in[P],t\in\mathbb R_+}$, kernels as $PT\times PT$ matrices, inner product $\mathbf a\cdot\mathbf b=\int_0^\infty dt\sum_\mu a_\mu(t)b_\mu(t)$.
- Abc family [D:1714-1723]: $\mathbf h^1=D^{-a_0}\mathbf W^0\mathbf x_\mu$, $W^0_{ij}\sim\mathcal N(0,D^{-b_0})$; $\mathbf h^{\ell+1}=N^{-a_\ell}\mathbf W^\ell\phi(\mathbf h^\ell)$, $W^\ell_{ij}\sim\mathcal N(0,N^{-b})$; $f=\frac1\gamma h^{L+1}$, $h^{L+1}=N^{-a_L}\mathbf w^L\cdot\phi(\mathbf h^L)$, $w^L_i\sim\mathcal N(0,N^{-b})$; $\gamma=\gamma_0N^d$; $\eta=\gamma^2N^{-c}$ [D:1714].

## 3. Assumptions

- $t,P=\mathcal O_N(1)$ [D:284, D:495]; other regimes ($P/N$, $T/\log N$ of order one) not covered [D:495].
- $\phi$ twice differentiable [D:256]. Unit-variance Gaussian initial weights [D:258].
- Kernels concentrate over initialisations at infinite width; each neuron's $h^\ell_i,z^\ell_i$ becomes an i.i.d. draw from a distribution fixed by $\{\Phi^\ell,G^\ell,A^\ell,B^\ell\}$ [D:284-288]. Derived (not assumed) from the path integral.
- Saddle-point/stationary-action argument: as $N\to\infty$ "$Z$ is exponentially dominated by the saddle point of $S$" [D:318]; the derivation is physics-level [D:495].
- Full-batch gradient flow on $P$ fixed training points; the theory also gives predictions on points outside the set [D:274].
- Lazy limit $\gamma_0\to0$: fields tend to Gaussian processes $h^\ell\to u^\ell$, $z^\ell\to r^\ell$ [D:332].
- Gradient independence ansatz (an approximation studied, not assumed by the DMFT) [D:413]: $A^\ell=B^\ell=0$, equivalent to treating $\mathbf W^\ell(0)$ in the forward pass and $\mathbf W^\ell(0)^\top$ in the backward pass as independent Gaussian matrices.
- Perturbation theory in $\gamma_0$ assumes the kernels concentrate and ignores finite-width fluctuations [D:1831].

## 4. Rules / parameterization tables

### 4.1 Parameterization (no table)

There is no rule table. The parameterization is the definition [D:256-258, D:278]: forward multipliers $1/\sqrt N$ (and $1/\sqrt D$) on every weight matrix, unit-variance initialisation $\mathcal N(0,1)$, output multiplier $1/(\gamma\sqrt N)$ with $\gamma=\gamma_0\sqrt N$ (so output $1/(\gamma_0N)$, written $\frac1{\gamma_0N}\mathbf w^L\cdot\phi$ in the CNN and discrete-time sections [D:1325, D:1658], and $f=\frac1\gamma h^{L+1}$ in [D:792]), learning rate $\eta=\gamma^2=\gamma_0^2N$ (times a base $\eta_0$ in experiments [D:723, D:760]). The loss in the CNN experiments is $\ell(\gamma_0^{-1}f,y)$ [D:760].

### 4.2 Equivalent parameterizations, App. `app:equiv_par` [D:1712-1786]

The abc family of 2 above, with the three conditions derived there:

1. Predictions evolve in $\mathcal O_N(1)$ time [D:1727-1742]: $N^{1-c-2a_\ell}=\mathcal O_N(1)$ for $\ell\in\{1,\dots,L\}$ and $N^{-c}D^{1-2a_0}=\mathcal O_N(1)$ [D:1738-1740]; "If $D\sim\mathcal O_N(N)$ ... $c=2a_\ell-1$ for all $\ell\in\{0,\dots,L\}$" [D:1742] (sign as printed; see 9a item 5).
2. Fields $\mathcal O_N(1)$ [D:1743-1764]: $2a_\ell+b_\ell=1$; "standard parameterization $a_\ell=0,b_\ell=1$ will also preserve" this [D:1750].
3. $\mathcal O_N(1)$ feature evolution [D:1766-1773]: $\frac d{dt}\mathbf W^\ell=\gamma_0N^{d-c-a_\ell-\frac12}\sum_\mu\Delta_\mu\mathbf g^{\ell+1}_\mu\bm\phi^{\ell\top}_\mu$ and $\mathbf h^{\ell+1}_\mu(t)=\bm\chi^{\ell+1}_\mu(t)+\gamma_0N^{d-c-2a_\ell+\frac12}\sum_\alpha\int_0^tds\,\Delta_\alpha(s)\mathbf g^{\ell+1}_\alpha(s)\Phi^\ell_{\mu\alpha}(t,s)$ [D:1769-1771]; necessary and sufficient $d-c-2a_\ell+\frac12=0$.

Combined [D:1776-1782]: (1) $2a_\ell+b_\ell=1$; (2) $c+2a_\ell=1$; (3) $d=c+2a_\ell-\frac12=\frac12$. "The quite general requirement for feature learning that $d=\frac12$ indicates that $\gamma=\gamma_0\sqrt N$ for any choice of $a_\ell,b_\ell,c$." The solutions form the one-parameter family $(a_\ell,b_\ell,c)=(a_\ell,1-2a_\ell,1-2a_\ell)$, $a_\ell\in\mathbb R$, $d=\frac12$ [D:1782]; the paper's own parameterization is $d=\frac12,a_\ell=\frac12,b_\ell=0,c=0$ [D:1782].
$\mathcal O_N(1)$ learning rate [D:1784-1785]: $\gamma^2N^{-c}=\mathcal O_N(N^{2d-c})=\mathcal O_N(1)\implies c=2d=1$, hence $a_\ell=0$, $b_\ell=1$: "standard parameterization, modified by $\gamma=\gamma_0\sqrt N$ in the last layer", learning rate $\eta=\gamma^2N^{-c}=\gamma_0^2$; "This is equivalent to the $\mu$P parameterization of Yang and Hu".

### 4.3 Varying widths and init variances [D:1107-1176]

Widths $N^\ell=a_\ell N$ (here $a_\ell$ is a width ratio, not the abc exponent), $N^L=N$; kernels normalised by $N^\ell$ [D:1109-1111]; $\mathbf g^\ell=\sqrt{N^\ell}\,\partial h^{L+1}/\partial\mathbf h^\ell$, $\mathbf z^\ell=\frac1{\sqrt{N^{\ell+1}}}\mathbf W^\ell(t)^\top\mathbf g^{\ell+1}$ [D:1113-1115]; $\frac d{dt}\mathbf W^\ell=\frac\gamma{\sqrt{N^\ell}\sqrt{N^{\ell+1}}}\sum_\mu\Delta_\mu\mathbf g^{\ell+1}_\mu\phi(\mathbf h^\ell_\mu)^\top$ [D:1121]; initial variance $\sigma^2_\ell$ [D:1134]. Result [D:1172-1174]:
$$h^\ell_\mu(t)=u^\ell_\mu(t)+\tfrac{\gamma_0}{\sqrt{a_\ell}}\int_0^\infty\sum_\alpha\big[\sigma^2_{\ell-1}\tilde A^{\ell-1}_{\mu\alpha}(t,s)+\Theta(t-s)\Phi^{\ell-1}_{\mu\alpha}(t,s)\big]\dot\phi(h^\ell_\alpha(s))z^\ell_\alpha(s),$$
$$z^\ell_\mu(t)=r^\ell_\mu(t)+\tfrac{\gamma_0}{\sqrt{a_\ell}}\int_0^\infty\sum_\alpha\big[\sigma^2_\ell\tilde B^\ell_{\mu\alpha}(t,s)+\Theta(t-s)G^{\ell+1}_{\mu\alpha}(t,s)\big]\phi(h^\ell_\alpha(s)),$$
with $\tilde A^\ell=\frac{\sqrt{a_\ell}}{\gamma_0}A^\ell$, $\tilde B^\ell=\frac{\sqrt{a_{\ell+1}}}{\gamma_0}B^\ell$ [D:1169], $u^\ell\sim\mathcal{GP}(0,\sigma^2_{\ell-1}\bm\Phi^{\ell-1})$, $r^\ell\sim\mathcal{GP}(0,\sigma^2_\ell\mathbf G^{\ell+1})$ [D:1163]. Paper's reading [D:1169, D:1176]: "the evolution of the scalar fields in a given layer is set by the parameter $\gamma_0/\sqrt{a_\ell}$, indicating that relatively wider layers evolve less and contribute less of a change to the overall NTK"; a very wide layer has fields close to the Gaussian processes; "in a realistic CNN architecture where the number of channels increases across layers, this result would predict that more feature learning ... in the early layers" (a prediction, left to future work).

### 4.4 Other prescriptions

- Weight decay [D:399, D:1423, D:1433-1435]: $\frac d{dt}\bm\theta=-\gamma^2\nabla_\theta\mathcal L-\lambda\bm\theta$; fields $h^\ell_\mu(t)=e^{-\lambda t}\chi^\ell_\mu(t)+\gamma_0\int_0^tds\,e^{-\lambda(t-s)}\sum_\alpha\Delta_\alpha(s)g^\ell_\alpha(s)\Phi^{\ell-1}_{\mu\alpha}(t,s)$, $z^\ell_\mu(t)=e^{-\lambda t}\xi^\ell_\mu(t)+\gamma_0\int_0^tds\,e^{-\lambda(t-s)}\sum_\alpha\Delta_\alpha(s)\phi(h^\ell_\alpha(s))G^{\ell+1}_{\mu\alpha}(t,s)$. Homogeneous networks $f(c\bm\theta)=c^\kappa f(\bm\theta)$: $\frac d{dt}f(\mathbf x,t)=\sum_\alpha\Delta_\alpha K^{NTK}(\mathbf x,\mathbf x_\alpha,t)-\lambda\kappa f(\mathbf x,t)$ [D:1425]; ReLU degree $\kappa=L+1$, $\phi=\max(0,h)^q$ gives $\kappa=\frac{q^{L+1}-1}{q-1}$ [D:1427]; fixed point $f(\mathbf x)=\mathbf k(\mathbf x)^\top[\mathbf K+\lambda\kappa\mathbf I]^{-1}\mathbf y$ with the final NTK [D:399, D:1429]. "The effective regularization $\lambda\kappa$ increases with depth $L$" [D:399]. In NTK parameterization the fixed point is trivial ($K\to0$, $f\to0$) at infinite width; increasing $\gamma_0$ gives a nontrivial fixed point [D:399, D:1431].
- Momentum [D:1639-1651]: $\partial_t\mathbf W^\ell=\mathbf Q^\ell$, $\tau\,d_t\mathbf Q^\ell=-\mathbf Q^\ell+\frac\gamma N\sum_\mu\Delta_\mu\mathbf g^{\ell+1}_\mu\phi(\mathbf h^\ell_\mu)^\top$; fields have the extra kernel $\frac{\gamma_0}\tau\int_0^tdt'\int_0^{t'}dt''e^{-(t'-t'')/\tau}[\cdots](t'')$ replacing $\gamma_0\int_0^t ds[\cdots](s)$ [D:1649-1650]; $\tau\to0$ recovers gradient descent.
- Trainable bias [D:1362-1380]: $\mathbf h^{\ell+1}_\mu=\frac1{\sqrt N}\mathbf W^\ell\phi(\mathbf h^\ell_\mu)+\mathbf b^\ell$, $\frac d{dt}\mathbf b^\ell=\gamma_0\sum_\alpha\Delta_\alpha\mathbf g^\ell_\alpha$, $b^\ell_i(0)\sim\mathcal N(0,1)$; the $u$ process covariance becomes $\bm\Phi^{\ell-1}+\mathbf 1\mathbf 1^\top$ and an extra term $\gamma_0\int_0^tds\sum_\alpha\Delta_\alpha(s)g^\ell_\alpha(s)$ appears in $h^\ell_\mu(t)$ [D:1374-1377].
- Multiple outputs ($C=\mathcal O_N(1)$ classes) [D:1381-1411]: $K^{NTK}_{\mu\alpha}=\Phi^L_{\mu\alpha}\mathbf I+\sum_{\ell=1}^{L-1}\mathbf G^{\ell+1}_{\mu\alpha}\Phi^\ell_{\mu\alpha}+\mathbf G^1_{\mu\alpha}K^x_{\mu\alpha}$ ($C\times C$), $\mathbf A,\mathbf B\in\mathbb R^C$ [D:1396-1410].
- CNN [D:1319-1360]: replace sample indices by (sample, spatial) pairs, $P\to P|\mathcal S|$; time complexity $\mathcal O(P^3|\mathcal S|^3T^3)$ [D:1360].

## 5. Theorems, lemmas, propositions, corollaries

None in the source: no theorem environments. The results below are the paper's derived equations, with the paper's own derivation sketches.

### 5.1 Final DMFT equations (boxed), `app:final_dmft_result` [D:1070-1104]; main-text form [D:325-332]

Main text [D:326-332] (after rescaling $A\to A/\gamma_0$, $B\to B/\gamma_0$; Gaussian processes $u^\ell\sim\mathcal{GP}(0,\bm\Phi^{\ell-1})$, $r^\ell\sim\mathcal{GP}(0,\mathbf G^{\ell+1})$):
$$h^\ell_\mu(t)=u^\ell_\mu(t)+\gamma_0\int_0^tds\sum_{\alpha=1}^P\big[A^{\ell-1}_{\mu\alpha}(t,s)+\Delta_\alpha(s)\Phi^{\ell-1}_{\mu\alpha}(t,s)\big]z^\ell_\alpha(s)\dot\phi(h^\ell_\alpha(s)),$$
$$z^\ell_\mu(t)=r^\ell_\mu(t)+\gamma_0\int_0^tds\sum_{\alpha=1}^P\big[B^\ell_{\mu\alpha}(t,s)+\Delta_\alpha(s)G^{\ell+1}_{\mu\alpha}(t,s)\big]\phi(h^\ell_\alpha(s)),$$
$g^\ell_\mu=\dot\phi(h^\ell_\mu)z^\ell_\mu$, with $\Phi^0=K^x$, $G^{L+1}=1$, $A^0=B^L=0$; self-consistency $\Phi^\ell_{\mu\alpha}(t,s)=\langle\phi(h^\ell_\mu(t))\phi(h^\ell_\alpha(s))\rangle$, $G^\ell_{\mu\alpha}(t,s)=\langle g^\ell_\mu(t)g^\ell_\alpha(s)\rangle$, $A,B$ as in Section 2, and the saddle-point conditions $\hat\Phi^\ell=\hat G^\ell=0$ [D:332]. Appendix form [D:1075-1081]: $h^\ell_\mu(t)=\chi^\ell_\mu(t)+\gamma_0\int_0^tds\sum_\alpha\Delta_\alpha(s)\Phi^{\ell-1}_{\mu\alpha}(t,s)z_\alpha(s)\dot\phi(h^\ell_\alpha(s))$ and $z^\ell_\mu(t)=\xi^\ell_\mu(t)+\gamma_0\int_0^tds\sum_\alpha\Delta_\alpha(s)G^{\ell+1}_{\mu\alpha}(t,s)\phi(h^\ell_\alpha(s))$ (each equal to the $u$/$r$ form above); outputs $\frac{\partial f_\mu}{\partial t}=\sum_\alpha\Delta_\alpha(t)\big[\sum_\ell G^{\ell+1}_{\mu\alpha}(t,t)\Phi^\ell_{\mu\alpha}(t,t)\big]$ [D:1104].
Facts: lazy limit $\gamma_0\to0$ gives Gaussian $h^\ell=u^\ell$, $z^\ell=r^\ell$ and static kernels [D:332, D:419]; $A,B=\mathcal O(\gamma_0)$-correlations from coupling feedforward and feedback signals [D:332]; the non-Gaussian corrections to the fields are $\mathcal O(\gamma_0)$ [D:1071].

Proof idea (Section "Path Integral Construction" [D:292-315], App. `app:dmft_derivation` [D:784-1106]): (1) from the field recursion $\mathbf h^{\ell+1}_\mu(t)=\bm\chi^{\ell+1}_\mu(t)+\frac\gamma{\sqrt N}\int_0^tds\sum_\nu\Delta_\nu(s)\mathbf g^{\ell+1}_\nu(s)\Phi^\ell_{\nu\mu}(s,t)$ (and the $z$ analogue) [D:828-830], where the weights are $\mathbf W^\ell(t)=\mathbf W^\ell(0)+\frac\gamma N\int_0^tds\sum_\mu\Delta_\mu\mathbf g^{\ell+1}_\mu\phi(\mathbf h^\ell_\mu)^\top$ [D:824]; with $\gamma=\gamma_0\sqrt N$ the feature evolution is $\mathcal O_N(1)$ [D:838]; (2) form the MGF $Z$ of $(\bm\chi,\bm\xi)$ [D:297-299], enforce their definitions with $\delta$-function integral representations [D:303], average over the Gaussian initial weights, and introduce order parameters $\{\Phi,\hat\Phi,G,\hat G,A,B\}$ so that $Z\propto\int e^{NS}$ with action $S=\sum_{\ell\mu\alpha}\int\int[\Phi\hat\Phi+G\hat G-AB]+\ln\mathcal Z$ [D:307-314]; (3) saddle point $\delta S=0$ gives the kernel definitions and the single-site processes [D:318-332]; the Hubbard trick turns $\mathcal Z$ into the stochastic process [D:1034]; (4) at $L=1$ the process is a differential equation since $\chi,\xi$ are independent and constant [D:1179-1181].

### 5.2 Deep linear networks, closed form [D:384-391, D:1206-1231]

For $\phi(h)=h$: $\mathbf h^\ell=\mathbf u^\ell+\gamma_0\mathbf C^\ell\mathbf g^\ell$, $\mathbf g^\ell=\mathbf r^\ell+\gamma_0\mathbf D^\ell\mathbf h^\ell$ [D:1213], i.e. $(\mathbf I-\gamma_0^2\mathbf C^\ell\mathbf D^\ell)\mathbf h^\ell=\mathbf u^\ell+\gamma_0\mathbf C^\ell\mathbf r^\ell$, $(\mathbf I-\gamma_0^2\mathbf D^\ell\mathbf C^\ell)\mathbf g^\ell=\mathbf r^\ell+\gamma_0\mathbf D^\ell\mathbf u^\ell$ [D:384]; causal operators $C^\ell_\mu(t,s)=\sum_\alpha[A^{\ell-1}_{\mu\alpha}(t,s)+\Theta(t-s)H^{\ell-1}_{\mu\alpha}(t,s)]\Delta_\alpha(s)$, $D^\ell_\mu(t,s)=[B^\ell_\mu(t,s)+\Theta(t-s)G^{\ell+1}(t,s)]\Delta_\mu(s)$ [D:1215]. Kernels [D:388-390, D:1225-1227]:
$$\mathbf H^\ell=(\mathbf I-\gamma_0^2\mathbf C^\ell\mathbf D^\ell)^{-1}[\mathbf H^{\ell-1}+\gamma_0^2\mathbf C^\ell\mathbf G^{\ell+1}\mathbf C^{\ell\top}]\big[(\mathbf I-\gamma_0^2\mathbf C^\ell\mathbf D^\ell)^{-1}\big]^\top,$$
$$\mathbf G^\ell=(\mathbf I-\gamma_0^2\mathbf D^\ell\mathbf C^\ell)^{-1}[\mathbf G^{\ell+1}+\gamma_0^2\mathbf D^\ell\mathbf H^{\ell-1}\mathbf D^{\ell\top}]\big[(\mathbf I-\gamma_0^2\mathbf D^\ell\mathbf C^\ell)^{-1}\big]^\top,$$
$\mathbf A^\ell=(\mathbf I-\gamma_0^2\mathbf C^\ell\mathbf D^\ell)^{-1}\mathbf C^\ell$, $\mathbf B^{\ell-1}=(\mathbf I-\gamma_0^2\mathbf D^\ell\mathbf C^\ell)^{-1}\mathbf D^\ell$ [D:1229]. Solved iteratively in $\sim5$-$10$ steps [D:1231].
Two-layer linear, any data [D:1237-1254]: $\partial_t\mathbf h=\gamma_0g\mathbf K^x\bm\Delta$, $\partial_tg=\gamma_0\bm\Delta\cdot\mathbf h$; $\partial_t\mathbf H=\gamma_0^2\mathbf K^x\bm\Delta(\mathbf y-\bm\Delta)^\top+\gamma_0^2(\mathbf y-\bm\Delta)\bm\Delta^\top\mathbf K^x$, $\partial_tG=2\gamma_0^2(\mathbf y-\bm\Delta)\cdot\bm\Delta$, $\partial_t\bm\Delta=-[\mathbf H+G\mathbf K^x]\bm\Delta$, $\mathbf H(0)=\mathbf I$, $G(0)=1$, $\bm\Delta(0)=\mathbf y$.
Whitened ($\mathbf K^x=\mathbf I$) [D:1258-1293, D:395]: $\Delta(t)=|\bm\Delta|$, $y=|\mathbf y|$, $H_y=\frac1{y^2}\mathbf y^\top\mathbf H\mathbf y$: $\partial_tH_y=\partial_tG=2\gamma_0^2\Delta(y-\Delta)$, $\partial_t\Delta=-[H_y+G]\Delta$; $H_y=G$ ("automatic balancing"), conservation law $H_y^2-\gamma_0^2(y-\Delta)^2=1$ [D:1273-1275]; $\partial_t\Delta=-2\sqrt{1+\gamma_0^2(y-\Delta)^2}\,\Delta$, equivalently $\partial_tf=2\sqrt{1+\gamma_0^2f^2}(y-f)$, $f=y-\Delta$ [D:395, D:1277]; final kernel $\lim_{t\to\infty}\mathbf H=\mathbf I+\frac1{y^2}[\sqrt{1+\gamma_0^2y^2}-1]\mathbf y\mathbf y^\top$ [D:395, D:1275]; time to reach output level $f$: $2t=\int_0^f\frac{ds}{(y-s)\sqrt{1+\gamma_0^2s^2}}$ in closed form [D:1280-1284]; $\gamma_0\to0$: $\Delta\sim e^{-2t}$; $\gamma_0\to\infty$: $\partial_t\Delta\sim-2\gamma_0(y-\Delta)\Delta$ (logistic) with timescale $\sim1/\gamma_0$ [D:1287-1293]. Deep whitened [D:1305-1317]: $\partial_t\Delta=-\sum_{\ell=0}^LG^{\ell+1}(t,t)H^\ell_y(t,t)\Delta$ [D:1315].

### 5.3 Gradient independence ansatz [D:413, D:1809-1817]

Treating the backward-pass weights as an independent copy $\tilde{\mathbf W}^\ell(0)$ makes $\chi,\xi$ independent Gaussians $\mathcal{GP}(0,\bm\Phi^\ell)$, $\mathcal{GP}(0,\mathbf G^{\ell+1})$, i.e. $A=B=0$ in the DMFT. Paper's claim: works near $\gamma_0\approx0$ (since $\frac{d\mathbf h}{d\mathbf r},\frac{d\mathbf z}{d\mathbf u}\sim\mathcal O(\gamma_0)$) or near $t\approx0$, fails at larger $\gamma_0,t$ [D:413].

### 5.4 Perturbation theory in $\gamma_0$ [D:417-453, D:1820-2109]

Claim [D:419]: kernels have expansions $\bm\Phi=\bm\Phi^0+\gamma_0^2\bm\Phi^2+\mathcal O(\gamma_0^4)$, $\mathbf G=\mathbf G^0+\gamma_0^2\mathbf G^2+\mathcal O(\gamma_0^4)$ ($\mathcal O(\gamma_0)$ and $\mathcal O(\gamma_0^3)$ vanish). Deep linear [D:447-450], with $v_\alpha(t)=\int_0^tds\,\Delta^0_\alpha(s)$, $v_{\alpha\beta}(t)=\int_0^tds\,\Delta^0_\alpha(s)\int_0^sds'\Delta^0_\beta(s')$ [D:419]:
$$K^{NTK}_{\mu\nu}(t,s)=(L+1)K^x_{\mu\nu}+\gamma_0^2\tfrac{L(L+1)}2K^x_{\mu\nu}\sum_{\alpha\beta}K^x_{\alpha\beta}[v_{\alpha\beta}(t)+v_{\beta\alpha}(s)+v_\alpha(t)v_\beta(s)]$$
$$\qquad+\gamma_0^2\tfrac{L(L+1)}2\Big[\sum_{\alpha\beta}K^x_{\mu\alpha}K^x_{\nu\beta}[v_{\alpha\beta}(t)+v_{\beta\alpha}(s)]+\sum_{\alpha\beta}K^x_{\mu\alpha}K^x_{\nu\beta}v_\alpha(t)v_\beta(s)\Big]+\mathcal O(\gamma_0^4).$$
Relative NTK change $|\mathbf K^{NTK}-\mathbf K^{NTK}(0)|/|\mathbf K^{NTK}(0)|\sim\mathcal O(\gamma_0^2L)=\mathcal O(\gamma^2L/N)$ [D:419, D:453, D:2109]. Appendix: $H^\ell_{\mu\nu}=K^x_{\mu\nu}+\ell\gamma_0^2\sum_{\alpha\beta}K^x_{\mu\alpha}K^x_{\nu\beta}[v_{\alpha\beta}(t)+v_{\beta\alpha}(s)]+\ell\gamma_0^2\sum_{\alpha\beta}K^x_{\mu\alpha}K^x_{\nu\beta}v_\alpha(t)v_\beta(s)$, $G^\ell(t,s)=1+\gamma_0^2(L+1-\ell)\sum_{\alpha\beta}K^x_{\alpha\beta}[v_{\alpha\beta}(t)+v_{\beta\alpha}(s)+v_\alpha(t)v_\beta(s)]$ [D:1862-1864]. Nonlinear: $\Phi^{\ell,2}\sim\mathcal O(\ell)$ accumulates on the forward pass, $G^{\ell,2}\sim\mathcal O(L+1-\ell)$ on the backward pass, $\mathbf K^{NTK,2}=\bm\Phi^{L,2}+\sum_{\ell=1}^{L-1}\mathbf G^{\ell,0}\bm\Phi^{\ell,2}+\sum_{\ell=1}^{L-1}\mathbf G^{\ell,2}\bm\Phi^{\ell,0}+\mathbf G^{1,2}\odot(\mathbf K^x\otimes\mathbf 1\mathbf 1^\top)$ [D:2107], scale $\sim L(L-1)/2$ against $\mathbf K^{NTK,0}\sim L$ [D:2109]. The temporal dependence at leading order is through $P(P+1)$ functions $v_\alpha,v_{\alpha\beta}$, consistent with a truncated Neural Tangent Hierarchy [D:419]. Proof: expand $h,z$ in powers of $\gamma_0$ [D:1825-1828], deep linear from the closed equations [D:1835-1872], nonlinear via $\phi(\mathbf u+\gamma_0\mathbf C\mathbf g)$ expansions [D:2046-2104].

### 5.5 Finite-width corrections [D:465, D:2111-2217]

The action defines a Gibbs measure $\propto e^{NS[\bm k]}$ over $\bm k=\mathrm{Vec}\{\bm\Phi^\ell,\mathbf G^\ell,\mathbf A^\ell,\mathbf B^\ell\}$; near infinite width observables are dominated by a $1/\sqrt N$ neighbourhood of $\bm k^*$, $\bm k\sim\mathcal N(\bm k^*,-\frac1N[\nabla^2S(\bm k^*)]^{-1})$ [D:465]; systematic expansion $\langle O(\bm k)\rangle=\langle O(\bm k^*+\epsilon\bm\delta)\rangle_0-[\ldots]+\ldots$, $\epsilon=N^{-1/2}$ [D:2113-2143]. The Hessian components "include four point correlations of fields" [D:465]. Section `app:action_hessian` [D:2166] computes the Hessian.

### 5.6 Equivalence with Tensor Programs at $\gamma_0=1$ [D:1788-1807]

Substitution table [D:1800-1802] (DMFT $\to$ TP): $h(t)\to Z^{h_t}$; $\chi(t)\to Z^{Wx_t}$; $g(t)\to Z^{dx_t}$; $\xi(t)\to Z^{W^\top dh_t}$; $\Phi^\ell(t,s)\to\mathbb E[Z^{x_t}Z^{x_s}]$; $G^\ell(t,s)\to\mathbb E[Z^{dh_t}Z^{dh_s}]$; $A^\ell,B^\ell\to\theta_{ts}$; $\Delta(t)\to-\chi_t$ (also $\hat Z^{Wx_t}\to u(t)$, $\dot Z^{Wx}\to\sum_s\Delta(s)A(t,s)$ [D:1795]). TP one-pass SGD [D:1791-1793]: $Z^{h_t}=\hat Z^{Wx_t}+\dot Z^{Wx_t}-\sum_{s<t}\chi_sZ^{dh_s}\mathbb E[Z^{x_s}Z^{x_t}]$, $Z^{dx_t}=\hat Z^{W^\top dh_t}+\dot Z^{W^\top dh_t}-\sum_{s<t}\chi_sZ^{x_s}\mathbb E[Z^{dh_t}Z^{dh_s}]$. Claim [D:1807]: after these substitutions these match the one-pass-SGD version of the discrete-time DMFT; "both Tensor Programs and DMFT, though alternative derivations, give identical descriptions of the stochastic processes induced by random initializations + GD in infinite neural networks."

### 5.7 Discrete-time DMFT [D:1654-1710]

$f_\mu(t)=\frac1{N\gamma_0}\mathbf w^L(t)\cdot\phi(\mathbf h^L_\mu(t))$ with $\mathbf w^L(t)=\mathbf w^L(0)+\gamma_0\sum_{s<t}\sum_\alpha\Delta_\alpha(s)\phi(\mathbf h^L_\alpha(s))$ [D:1658]. DMFT [D:1698-1708]: $f_\mu(t)=\sum_{s<t}\sum_\alpha\Phi^L_{\mu\alpha}(t,s)\Delta_\alpha(s)+\sum_{\alpha s}A^L_{\mu\alpha}(t,s)$; $h^\ell_\mu(t)=u^\ell_\mu(t)+\gamma_0\sum_{\alpha s}[A^{\ell-1}_{\mu\alpha}(t,s)+\Theta(t-s)\Delta_\alpha(s)\Phi^{\ell-1}_{\mu\alpha}(t,s)]g^\ell_\alpha(s)$ (as printed); $z^\ell_\mu(t)=r^\ell_\mu(t)+\gamma_0\sum_{\alpha s}[B^\ell_{\mu\alpha}(t,s)+\Theta(t-s)\Delta_\alpha(s)G^{\ell+1}_{\mu\alpha}(t,s)]\phi(h^\ell_\alpha(s))$; $B^L=0$, $A^L=\gamma_0^{-1}\langle\partial\phi(h^L_\mu(t))/\partial r^L_\alpha(s)\rangle$. "We leave it to future work to verify that a continuous time limit of the above DMFT recovers function evolution governed by the NTK" [D:1710].

### 5.8 Langevin/Bayesian networks (summary) [D:1465-1632]

Dynamics $d\bm\theta=-\gamma^2\nabla L\,dt-\lambda\beta^{-1}\bm\theta\,dt+\sqrt{2\beta^{-1}}d\bm\epsilon$ [D:1467]; Brownian fluctuations of $f$ are $\mathcal O(N^{-1/2})$; weak feature learning/long time: fields equilibrate to Gaussian processes with the NNGP recursions at initialization variance $C_{\lambda,\beta}(0)=\lambda^{-1}$ [D:1564-1584]; equilibrium posterior $p(\bm\theta|\mathcal D)\propto\exp(-\beta\gamma^2L-\frac\lambda2\|\bm\theta\|^2)$ and $f_\mu=\frac\beta\lambda\sum_\alpha\Phi^L_{\mu\alpha}\Delta_\alpha$ at the fixed point [D:1586-1632]. Not summarised beyond this.

## 6. Derivation logic / heuristics

1. Choose the parameterization so that at initialization $\frac d{dt}\mathcal L$ is independent of $\gamma$: learning rate $\gamma^2$ [D:258, D:800]. The NTK is $\mathcal O_\gamma(1)$ at initialization, so $\eta=\gamma^2$ gives $\mathcal O_\gamma(1)$ output evolution [D:800].
2. Express dynamics in features: weights $\mathbf W^\ell(t)=\mathbf W^\ell(0)+\frac\gamma N\int_0^tds\sum_\mu\Delta_\mu\mathbf g^{\ell+1}_\mu\phi(\mathbf h^\ell_\mu)^\top$, so fields change by a term with prefactor $\gamma/\sqrt N$ [D:824-838]. "If $\gamma=\mathcal O_N(1)$ then we recover static NTK ... However, if $\gamma=\mathcal O_N(\sqrt N)$ then we obtain $\mathcal O_N(1)$ evolution of our features and we reach a new rich regime" [D:838]. Hence $\gamma=\gamma_0\sqrt N$.
3. Path integral and saddle point as in 5.1.
4. The abc family argument (4.2): finite fields give $2a+b=1$; $\mathcal O_N(1)$ prediction evolution gives $c+2a=1$; $\mathcal O_N(1)$ feature evolution gives $d=\frac12$; $\mathcal O_N(1)$ learning rate pins $c=1,a=0,b=1$, i.e. $\mu$P.
5. Perturbation theory: expand about the lazy NTK limit and show the leading correction is $\mathcal O(\gamma_0^2)$ and grows with depth like $L$ in relative NTK change [D:419, D:2109].
6. Compare approximations: gradient independence fails at large $\gamma_0$ and large $t$; perturbation theory fails at large $\gamma_0$ and large $L$ [D:413, D:453, D:455-463].

## 7. Empirical claims

Setup [D:720-760]: JAX gradient descent, fixed learning rate; MLP experiments use full-batch GD, $W^\ell_{ij}\sim\mathcal N(0,1)$, $\eta=\eta_0\gamma^2=\eta_0\gamma_0^2N$ [D:723]. No tuned base hyperparameters are tabulated except the CNN's $\eta_0=2.0\times10^{-4}$, batch size 250, MSE loss with output $\gamma_0^{-1}f$ [D:760]. Seeds: 10 repeats for the alignment-vs-$N$ error bars [D:357]; no other seed counts.

- Fig. `fig:deep_tanh_visual_kernels` [D:345-359]: depth-4 ($L=3$, $N=2500$) tanh MLP, $P=10$ CIFAR-10 points, MSE. (a) increasing $\gamma_0$ accelerates training; (b)-(c) initial/final preactivation densities match DMFT; (d)-(e) final $\Phi^\ell$ (at $t=100$) and sample-traced $\Phi^\ell(t,s)$ match; (f) alignment of DMFT with width-$N$ networks at fixed $\gamma_0$: "Around $N\sim500$ DMFT begins to show near perfect agreement"; (g)-(i) same for $G^\ell$; finite-width effects for $\Phi^\ell$ larger in later layers, for $G^\ell$ in early layers [D:357].
- Fig. `fig:deep_linear_fig` [D:372-380]: deep linear: loss vs $L$; $L=5$, $N=1000$, $P=20$ kernels $H^\ell$ at end of training match theory; "for equal values of $\gamma_0$, deeper networks exhibit larger changes to their features" [D:378].
- Fig. `fig:weight_decay` [D:400-406]: width $N=1000$ ReLU, $L=1$, $\lambda=1$: nontrivial fixed point for $\gamma_0>0$; final loss decreasing in $\gamma_0$; final kernel more aligned with the target as $\gamma_0$ grows [D:404].
- Fig. `fig:approx_comparisons` [D:455-463]: $L=5$ hidden, $N=1000$ linear network, $\gamma_0=1.0$, $P=100$: loss of the approximations does not track the true trajectory at large $\gamma_0$; "Only the non-perturbative DMFT is accurate over a wide range of $\gamma_0$"; all predictions coincide at $\gamma_0=0$ [D:461].
- Fig. `fig:cifar_gamma_sweep` [D:473-483]: depth-5 ($L=4$) CNNs, first two CIFAR classes (boat vs plane), channels $N\in\{250,500\}$ at fixed $\gamma_0=\gamma/\sqrt N$: test loss, error, alignment dynamics largely independent of $N$ at fixed $\gamma_0$; larger $\gamma_0$ trains faster with larger kernel-alignment change [D:469, D:481]. Claim: dynamics invariant under $N\to RN$, $\gamma\to\gamma/\sqrt R$ [D:469].
- Table `tab:compute_comparison` [D:499-510] (as printed):

| Requirements | Width-$N$ NN | Static NTK | Perturbative | Full DMFT |
|---|---|---|---|---|
| Memory for Kernels | $\mathcal O(N^2)$ | $\mathcal O(P^2)$ | $\mathcal O(P^4T)$ | $\mathcal O(P^2T^2)$ |
| Time for Kernels | $\mathcal O(PN^2T)$ | $\mathcal O(P^2)$ | $\mathcal O(P^4T)$ | $\mathcal O(P^3T^3)$ |
| Time for Final Outputs | $\mathcal O(PN^2T)$ | $\mathcal O(P^3)$ | $\mathcal O(P^4)$ | $\mathcal O(P^3T^3)$ |

  Caption [D:508]: DMFT is cheaper than a width-$N$ network only if $N\gg PT$; DMFT kernels are cheaper than leading-order perturbation theory when $T\ll\sqrt P$.
- Solver [D:716]: $\beta=0.6$ recency weighting; convergence in $\sim15$ iterations for a depth-4 tanh network.
- Additional figures in the appendix: `fig:two_layer_relu`, `fig:dmft_tanh_depth_4`, `fig:err_H_dynamics_2layer`, `fig:grad_indep_fig` [D:620-680].

## 8. Reference code pointers

- "provided jupyter notebooks" reproduce the MLP experiments [D:723]; no repository name is given in the TeX.
- Algorithm `alg:MC_DMFT` ("Alternating Monte-Carlo Solution to Saddle Point Equations") [D:688-715]: inputs $\mathbf K^x,\mathbf y$, initial kernels $\{\bm\Phi^\ell,\mathbf G^\ell\}_{\ell=1}^L$, $\{\mathbf A^\ell,\mathbf B^\ell\}_{\ell=1}^{L-1}$, sample count $\mathcal S$, update speed $\beta$. Loop until converged: compute $\mathbf K^{NTK}(t,t)$ and solve $\frac d{dt}f_\mu=\sum_\alpha\Delta_\alpha K^{NTK}_{\mu\alpha}(t,t)$; for $\ell=1..L$: draw $\mathcal S$ samples $u^\ell\sim\mathcal{GP}(0,\bm\Phi^{\ell-1})$, $r^\ell\sim\mathcal{GP}(0,\mathbf G^{\ell+1})$; solve Eq. (`eq:dmft_stoch_process`) per sample for $h^\ell,z^\ell$; estimate $\tilde\Phi^\ell_{\mu\alpha}(t,s)=\frac1{\mathcal S}\sum_n\phi(h^\ell_{\mu,n}(t))\phi(h^\ell_{\alpha,n}(s))$, $\tilde G^\ell=\frac1{\mathcal S}\sum_ng^\ell_{\mu,n}(t)g^\ell_{\alpha,n}(s)$; compute per-sample Jacobians $\partial\phi(\mathbf h^\ell_n)/\partial\mathbf r^{\ell\top}_n$, $\partial\mathbf g^\ell_n/\partial\mathbf u^{\ell\top}_n$ and average to $\tilde{\mathbf A}^\ell,\tilde{\mathbf B}^{\ell-1}$; then update $\bm\Phi^\ell\gets(1-\beta)\bm\Phi^\ell+\beta\tilde{\bm\Phi}^\ell$ (same for $\mathbf G,\mathbf A,\mathbf B$).
- JAX CNN listing [D:729-758], exact:

```
def initialize_cnn(L, N, seed=0):
    key = random.PRNGKey(seed)
    params = [] # creates list of L+1 weights
    params += [ random.normal(key, (3,3,3,N)) ] # HWIO
    for l in range(L-1):
        key,_ = random.split(key)
        params += [random.normal(key, (3,3,N,N))]
    params += [ random.normal(key, (N,))]
    return params
nonlin_fn = lambda h: (h>0.0) * h # ReLU activation
def cnn(params,X):
    L = len(params)-1 # number of hidden layers
    N = params[0].shape[-1] # width
    h = lax.conv_general_dilated(X, params[0],(1,1),'SAME', (1,1),(1,1),dn) # h1
    phi = nonlin_fn(h) # phi(h1)
    for i in range(1,L-1):
        h = 1/jnp.sqrt(N) * lax.conv_general_dilated(phi, params[i], (1,1),'SAME', (1,1),(1,1),dn)
        phi = nonlin_fn(h)
    phi = phi.mean(axis = (1,2)) # global average pooling
    w = params[-1]
    f = 1/N * phi @ w # Mean-field parameterization
    return f
```

(the line-continuation whitespace of the original is normalised here).

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, $A,B$ definitions swapped in the discrete-time section.** [D:1708] defines $A^\ell=\gamma_0^{-1}\langle\partial\phi(h^\ell_\mu(t))/\partial u^\ell_\alpha(s)\rangle$ and $B^\ell=\gamma_0^{-1}\langle\partial g^{\ell+1}_\mu(t)/\partial r^{\ell+1}_\alpha(s)\rangle$, while the main text [D:332], final equations [D:1085], CNN section [D:1358] and the paper's own saddle-point derivation [D:1694-1696, which derives $A^L\propto\langle\phi/\partial r^L\rangle$] have $A=\gamma_0^{-1}\langle\delta\phi(h)/\delta r\rangle$ and $B=\gamma_0^{-1}\langle\delta g^{\ell+1}/\delta u^{\ell+1}\rangle$. The multiple-output section [D:1409] has $\mathbf B^\ell=\gamma_0^{-1}\langle\delta\mathbf g^\ell/\delta u^\ell\rangle$ (index $\ell$, not $\ell+1$).
2. **VERIFIED, $c$ constraint sign.** [D:1738] gives $N^{1-c-2a_\ell}=\mathcal O_N(1)$, i.e. $c=1-2a_\ell$, and [D:1779] states $c+2a_\ell=1$; [D:1742] says "$c=2a_\ell-1$". Counterexample inside the paper: its $\mu$P at [D:1785] has $a_\ell=0$, $c=1$, which satisfies $c+2a_\ell=1$, while $c=2a_\ell-1$ would give $-1$.
3. **Cosmetic.** The leading-order NTK is $(L+1)K^x$ at [D:448] and [D:1870] (sum over $\ell=0..L$), while [D:1842] writes "$\mathbf K^{NTK}\sim L\mathbf H^0$" with $\mathbf H^0=\mathbf K^x\otimes\mathbf 1\mathbf 1^\top$; a loose "$\sim$" scaling statement, not a contradiction. The relative-change estimate is unaffected.
4. **VERIFIED, typo in $G^\ell$ perturbation.** [D:1857] has $K^x_{\mu\alpha}[\int\Delta_\alpha][\int\Delta_\alpha]$ with a free index $\mu$ on a kernel $G$ that carries no sample index, and both time integrals indexed $\Delta_\alpha$ where $\alpha,\beta$ is meant; [D:1864] gives $\sum_{\alpha\beta}K^x_{\alpha\beta}v_\alpha(t)v_\beta(s)$.
5. **VERIFIED, code listing uses one fewer hidden layer than documented.** In `initialize_cnn` the list has one input conv, $L-1$ further convs and the readout $w$, i.e. $L$ convs at indices $0..L-1$ plus $w$ [D:736-741]; in `cnn`, $L=\text{len(params)}-1$ and the loop is `range(1, L-1)`, so indices $1..L-2$ are used and `params[L-1]` is never applied [D:747-753]. Also the first conv has no $1/\sqrt{D}$ factor (the paper's formula has $1/\sqrt D$ [D:256]) [D:749], and the readout is $\frac1N\phi\cdot w$ without the explicit $\gamma_0$ (the loss is rescaled instead [D:760]).
6. **VERIFIED, cosmetic.** [D:1696] "$\phi(h^L)/\partial r^L$" lacks a $\delta$; [D:1650] a stray $dt''$ inside the sum; [D:1232-1236] the two-layer linear derivation writes $\Delta_\alpha$ before $\bm\Delta$; [D:1161] defines $\mathbf B^\ell$ with $\sqrt{a_{\ell+1}/a_\ell}$ and then redefines it in the next sentence [D:1163]; [D:1754] uses $a_\ell,b_\ell$ where $a_L,b_L$ is meant.

### 9b. Discrepancies between this paper and our files

Compared with `docs/papers/depthwise.md`, `docs/papers/completep.md`, `docs/papers/tp6.md`; no `docs/research/*.md` note and nothing in `tests/references.py` records this paper's rules (grep for "2205.09653", "DMFT", "Self-Consistent" in `docs/research` and `tests/references.py` finds nothing relevant; `docs/todo.md` and `docs/findings_log.md` mention DMFT only in passing and are not rule records).

1. `docs/papers/depthwise.md` 5.1 (the "Finite-$L$, $N\to\infty$ DMFT (boxed)" block) cites this paper [L:1174] as agreeing "up to the skip connections and the $\frac1{\sqrt L}$ factors". Compared against 5.1 here: the $A^\ell,B^\ell$ definitions match ($A^\ell=\langle\delta\phi(h^\ell)/\delta r^\ell\rangle$, $B^\ell=\langle\delta g^{\ell+1}/\delta u^{\ell+1}\rangle$, here with the extra $\gamma_0^{-1}$ factor [D:332]; depthwise writes the rescaled objects without it). No discrepancy found.
2. Learning-rate/width rules: `docs/papers/depthwise.md` 4.1 has LR $\eta=\eta_0\gamma_0^2N$ for SGD and output scale $\gamma=\gamma_0\sqrt N$; this paper has $\eta=\gamma^2=\gamma_0^2N$ [D:258, D:723] (with $\eta_0$ in the experiments) and the equivalence to the standard-parameterization $\mu$P with $\eta=\gamma_0^2$ [D:1785]. Consistent; the two statements differ only by the gauge (unit-variance weights with $1/\sqrt N$ multipliers vs $\mathcal N(0,1/N)$ weights with a width-independent learning rate).
3. CompleteP's appendix cites this paper (`bordelon2022self`) for the backward-pass variable (`references/papers/completep/appendix.tex:159`, "Equation 16"). The pre-gradient recursion $\mathbf z^\ell=\frac1{\sqrt N}\mathbf W^{\ell\top}\mathbf g^{\ell+1}$ is at [D:258] and [D:806]; the equation number was not checked (it needs a compiled numbering).
4. `docs/papers/tp6.md` and `docs/papers/depthwise.md` contain no statement of this paper's perturbative result ($\Delta K^{NTK}/K^{NTK}\sim\gamma_0^2L$ [D:419]); no comparison possible.
