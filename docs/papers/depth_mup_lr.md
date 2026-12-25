# Depth Dependence of $\mu$P Learning Rates in ReLU MLPs
arXiv 2305.07810v1 · Samy Jelassi, Boris Hanin, Ziwei Ji, Sashank J. Reddi, Srinadh Bhojanapalli, Sanjiv Kumar · source: references/papers/depth_mup_lr/main.tex (single file; the TeX is gitignored).

Anchor convention: `[main:N]` = `main.tex:N`, relative to `references/papers/depth_mup_lr/`.

## 1. Scope and setting

- Random fully connected ReLU networks, width $n$, depth $L$, "mean-field" init; question: how the maximal-update ($\mu$P) learning rate depends on $n$ and $L$ [main:130].
- One step of plain GD on a single example, half squared error [main:160-163, main:247-249]. No momentum, weight decay, Adam, biases or multipliers appear.
- One theorem with proof, finite width and depth with $L/n<c_1$ [main:174]; no experiments. Whether the depth law gives learning-rate transfer is left to future work [main:436].
- Residual networks, skip connections and other depth exponents are not mentioned anywhere.

## 2. Notation and definitions

- $z^{(1)}=W^{(1)}x$, $z^{(\ell+1)}=W^{(\ell+1)}\sigma(z^{(\ell)})$ for $\ell\ge1$, $\sigma(t)=\max\{0,t\}$; output $z^{(L+1)}$ [main:137-141]. Input, hidden and output dimensions are all $n$ [main:137].
- Proof setting: widths $n_\ell$, $\ell=0,\dots,L+1$, and per-parameter learning rates $\eta_\mu$, later specialised to one $\eta$ [main:189-197, main:428].
- Loss $\mathcal L_{\mathcal B}=\frac12\|z^{(L+1)}(x;\theta)-y\|^2$, $|\mathcal B|=1$ [main:160-163]; $\Delta^{\mathcal B}z_i^{(\ell)}$ = change in $z_i^{(\ell)}$ after the first GD step [main:166].
- **$\mu$P criterion**: $\eta^*$ is the learning rate for which $\mathbb E[(\Delta^{\mathcal B}z_i^{(\ell)}(x))^2]=1$, average over initialization [main:170-172]. In words: the largest change in hidden pre-activations after one step that does not diverge at large $n$ [main:156].
- $A^{(\ell)},B^{(\ell)}$: the parts of $\mathbb E[(\Delta z_i^{(\ell)})^2]$ with and without the $(z^{(L+1)})^2$ factor [main:270-271]. $C^{(\ell)},\tilde C^{(\ell)},\tilde B^{(\ell)}$: auxiliary kernel moments [main:343-344, main:390].

## 3. Assumptions

- Mean-field init (4) [main:143-147]; ReLU; no biases in the model (the theorem's text mentions them [main:178]).
- $\mathcal B$ is one "normalized" example independent of the weights with $\mathbb E\|x\|^2/n=1$, $\mathbb E\|y\|^2=1$ [main:178-180]. The proof uses $\mathbb E_y(z_1^{(L+1)}-y)^2=(z_1^{(L+1)})^2+1$ [main:262-263].
- $L/n<c_1$ (theorem) [main:174]; $\sum_{\ell\le L}1/n_\ell\le c_1$ (variable widths) [main:317]. No limit is taken in an order: the bound is at finite $n,L$, with a supremum over $n$ [main:176].
- The change after one step is written as its first-order chain rule, as an equality [main:244].
- Fourth-moment bound $\mathbb E\,\frac1{n_\ell}\sum_j(z_j^{(\ell)})^4=\Theta(\|x\|^4/n_0^2)$, cited from Hanin 2018 [main:321, main:327].

## 4. Rules / parameterization tables

The paper has no parameterization table; all rules below are from the text. Variances, not standard deviations.

| role | quantity | rule | status | anchor |
|---|---|---|---|---|
| input $W^{(1)}$, hidden $W^{(2..L)}$ | init variance | $2/n$ (proof: $2/n_{\ell}$ = 2/fan-in) | chosen (mean-field, He) | [main:145, main:218] |
| readout $W^{(L+1)}$ | init variance | $1/n^2$ (proof: $1/n_L^2$) | chosen | [main:146, main:217] |
| all | forward multipliers, biases, residual factors | none | - | [main:139-140] |
| all | learning rate (SGD) | one global $\eta_\mu=\eta$ | chosen | [main:197, main:428] |
| global $\eta$ | depth | $\eta^*=\mathrm{const}\cdot L^{-3/2}$ | derived (Theorem) | [main:185] |
| global $\eta$ | width, $L/n<c_1$ | independent of $n$ (the bound has no $n$) | derived (Theorem) | [main:176] |
| hidden vs first / last layer | width | "$n$-independent" hidden, "$n$-dependent" first and last | cited (Yang, Table 3); not derived here | [main:154] |
| any | Adam $\epsilon$, betas, momentum, weight decay, batch size, duration | no rule; batch 1, one step, plain GD | - | [main:160-163] |

- Layer-resolved form (proof, variable widths and rates): $C^{(\ell)}=\Theta\big(\frac{\|x\|^4}{2n_0^2}\sum_{\ell'\le\ell}\eta_W^{(\ell')}n_{\ell'-1}/n_L\big)$ [main:422]; a layer's own update contributes $\Theta\big((\eta_W^{(\ell)})^2n_{\ell-1}^2/(n_Ln_\ell)\big)$ to $B^{(\ell)}$ [main:336].
- Uniform width, global rate: $C^{(\ell)}=\Theta(\eta\ell)$, $\tilde B^{(\ell)}/n=\Theta(\eta^2\ell^2)$, $B^{(\ell)}=\Theta(\eta^2L^3)(1+O(L^{-1}))$ as printed [main:430-431].

## 5. Theorems, lemmas, propositions

- **Theorem** (`thm:main`) [main:173-182]: for each $c_1>0$ there exist $c_2,c_3>0$ such that for width $n$, depth $L$ with $L/n<c_1$ and $\mathcal B$ as in section 3:
  $\sup_{n\ge1}\big|\mathbb E[(\Delta^{\mathcal B}z_i^{(\ell)}(x))^2]-c_2\eta^2\ell^3\big|\le c_3\eta^2\ell^2$. Consequence: $\eta^*(L)=\mathrm{const}\cdot L^{-3/2}$ [main:183-186].
- **Lemma 1** [main:225-239]: for $\ell\le L$, $\mathbb E[(\Delta z_i^{(\ell)})^2]=A^{(\ell)}+B^{(\ell)}$. **Lemma 2** [main:280-281]: $A^{(\ell)}=O(n^{-1})$.
- **Lemma** (`lem:lemmatwoprime`) [main:289-292]: $B^{(\ell)}$ involves only layers $\le\ell$ (weights above integrated out).
- **Proposition** (`prop:relu-4`) [main:314-325]: the cited fourth-moment bound.
- **Lemma** $B$ [main:334-340]: $B^{(\ell)}=\Theta\big(\frac{(\eta_W^{(\ell)})^2n_{\ell-1}^2}{n_Ln_\ell}\frac{\|x\|^4}{n_0^2}\big)+\frac{\eta_W^{(\ell)}n_{\ell-1}}{n_\ell}C^{(\ell-1)}+\frac1{n_\ell}\tilde B^{(\ell-1)}+(1+\frac1{n_\ell})B^{(\ell-1)}$.
- **Lemma** $\tilde B$ [main:369-375]: $\frac1{n_\ell}\tilde B^{(\ell)}$ = same first two terms $+\frac{n_{\ell-1}}{n_\ell}\frac1{n_{\ell-1}}\tilde B^{(\ell-1)}+\frac2{n_\ell^2}B^{(\ell-1)}$.
- **Lemmas** $C,\tilde C$ [main:383-387, main:410-412]: $C^{(\ell)}=\Theta(\eta_W^{(\ell)}\frac{n_{\ell-1}}{n_L}\frac{\|x\|^4}{n_0^2})+\frac1{n_\ell}C^{(\ell-1)}+(1+\frac1{n_\ell})\tilde C^{(\ell-1)}$; $\tilde C^{(\ell)}$: first term divided by $n_\ell$, then the same two terms.
- **Lemma** [main:418-424]: $\tilde C^{(\ell)}=O(n^{-1})$ and $C^{(\ell)}$ as in section 4.

## 6. Derivation logic

1. Chain rule plus one GD step: $\Delta z^{(\ell)}=\sum_{\mu\le\ell}\eta_\mu\,\partial_\mu z^{(\ell)}\,\partial_\mu z^{(L+1)}(y-z^{(L+1)})$ [main:244-253].
2. Average over $y$, integrate out $W^{(L+1)}$; drop $A$ (extra $1/n_L$) [main:262-287].
3. Integrate out layers $\ell+1..L$; split $\mu_1,\mu_2$ by whether they sit in layer $\ell$: own-own $\sim\eta^2$, own-earlier $\sim\eta C^{(\ell-1)}$, earlier-earlier $\sim B^{(\ell-1)}+\tilde B^{(\ell-1)}/n$ [main:349-361].
4. $C\sim\eta\ell$, hence $\tilde B/n\sim\eta^2\ell^2$, hence $B\sim\eta^2\ell^3$ [main:428-433].

## 7. Empirical claims

None of its own (validation of transfer left to future work [main:436]). Cited: at fixed depth the best one-epoch learning rate is nearly constant in $n$ under $\mu$P [main:154].

## 8. Reference code pointers

None.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

Exact recomputation used in 1 and 5 (ours): $\eta=1$, $\|x\|^2=n$, $K_{ij}=\sum_{\mu\le\ell}\partial_\mu z_i^{(\ell)}\partial_\mu z_j^{(\ell)}$, so $K'=|\sigma(z)|^2I+WDKDW^\top$, $z'=W\sigma(z)$, $D=\mathrm{diag}\,1[z>0]$. Sign-flip symmetry makes $D$ i.i.d. Bernoulli(1/2) independent of $(|z|,|K|)$, so the moments of $|z|^4$, $|z|^2\mathrm{tr}K$, $(\mathrm{tr}K)^2$, $\|K\|_F^2$, $z^\top Kz$, $\sum z_i^4$, $\sum z_i^2K_{ii}$, $\sum K_{ii}^2$ obey a closed linear recursion at finite $n$ (agrees with direct sampling at $(n,\ell)=(4,3),(8,4),(32,8)$). The term the model produces, readout on $\sigma(z^{(\ell)})$ ($L=\ell$), is $B=\mathbb E\|K\|_F^2/(2n^3)$ (twice that as printed with $z^{(L)}$ [main:237]).

1. **VERIFIED, the theorem as stated is false.** It asserts one $c_2$, depending only on $c_1$, with $|\mathbb E(\Delta z^{(\ell)})^2/(\eta^2\ell^3)-c_2|\le c_3/\ell$ whenever $L/n<c_1$ [main:174-176]; this allows no correction in $\ell/n$. At $n\to\infty$, $B/\ell^3\to1/3$, which fixes $c_2$. At fixed $\lambda=\ell/n$ and $\ell=16384$, $B/\ell^3=0.369,0.463,1.49,9.6$ for $\lambda=0.04,0.125,0.5,1$ (stable from $\ell=2048$), and $0.334,0.342$ at $\lambda=0.001,0.01$, so small $c_1$ does not help. The other term $A$ is non-negative, so $c_3$ would have to grow like $\ell$. The proof's inputs are $\Theta$ bounds [main:321, main:336, main:395], which give no asymptotic constant. What the computation supports: $\Theta(\eta^2\ell^3)$ at bounded $\ell/n$, hence $\eta^*=\Theta(L^{-3/2})$, not one "const" [main:185] across widths.
2. **VERIFIED, the bound can only concern the linearised change.** From $\ell=2$ the exact $\Delta z$ contains $\Delta W^{(2)}\Delta\sigma(z^{(1)})=O(\eta^2)$, so its second moment has $\eta^4$ terms that no $c_3\eta^2\ell^2$ bounds for all $\eta$; [main:244] states the first-order expansion as an equality with no remainder.
3. **VERIFIED, $\tilde B$ definition** has an extra $1/n_{\ell+1}$ [main:343]. Own count: $\sum_\mu\eta(\partial_\mu z_j^{(\ell)})^2=\Theta(\eta n\ell)$, so $\tilde B$ without that factor is $\frac1n\Theta(\eta^2n^2\ell^2)$ and $\tilde B/n=\Theta(\eta^2\ell^2)$, as [main:431] needs; with it $\tilde B/n=\Theta(\eta^2\ell^2/n)$ and the $\ell^3$ is lost.
4. **VERIFIED, $C$ recursion swaps $C$ and $\tilde C$**: the lemma has $\frac1{n}C+(1+\frac1n)\tilde C$ [main:385], its proof $C^{(\ell-1)}+\frac1n\tilde C^{(\ell-1)}$ [main:401]. Only the latter accumulates to $\eta\ell$.
5. **VERIFIED, $\tilde C^{(\ell)}=O(n^{-1})$ [main:421] is wrong uniformly in $\ell$, as is its reason** [main:425]: $\tilde C$ and $C$ have the same $1/n_L$ prefactor [main:344, main:390]. Exactly, $\tilde C=\mathbb E[z^\top Kz]/n^3$, $C=\mathbb E[|z|^2\mathrm{tr}K]/n^3$, and at $\ell=n$, $\tilde C/C\to0.63$ ($n=64$ to $4096$).
6. **VERIFIED, the proof treats a scalar output.** The model has $n$ outputs [main:137], but [main:257] keeps only $k=1$ of the sum in [main:253] and [main:263] takes $\mathbb Ey_1^2=1$ (and $\mathbb Ey_1=0$, unstated), while the theorem sets $\mathbb E\|y\|^2=1$ [main:180], i.e. $1/n$ per output by symmetry. The $n$-output sum is not carried out; with unit variance per output $\Delta z_i$ would be $\Theta(\eta\sqrt n)$ (count), so width independence depends on the output normalization.
7. **VERIFIED, factor 2**: $W^{(1)}$ has variance $2/n$ on raw $x$ [main:140, main:145], so $\mathbb E\|z^{(\ell)}\|^2=2\|x\|^2$, not $\|x\|^2$ [main:150, main:158].
8. **Unsupported claim**: "independent of $n$ for all but the first and last layer weights" [main:130] is not derived: the theorem uses one $\eta$ with $n_0=n$, and the readout's update does not enter $\Delta z^{(\ell)}$, $\ell\le L$ [main:244]. The criterion also names no layer: $\eta^*\propto L^{-3/2}$ takes $\ell=L$, and layer $\ell$ then changes by $(\ell/L)^3$.
9. Typos: $W^{(\ell)}$, $n_{\ell-1}$ for $W^{(\ell+1)}$, $n_\ell$ [main:212]; $z^{(L)}$ for $\sigma(z^{(L)})$ in Lemma 1 (constant only) [main:236-237]; $n_{L=1}$ [main:307]; $z^{(\alpha)}$ for $z^{(\ell)}$ [main:321]; $\|x\|^2$ for $\|x\|^4$ [main:351]; factor 2 dropped [main:355]; $\eta^2L^3$ for $\eta^2\ell^3$ [main:431].

### 9b. Discrepancies between this paper and our files

The law is cited by author in our files:

- `docs/papers/tp6.md:59` ($\mathrm{depth}^{-3/2}$ for MLPs without skips, "not suitable" for residual connections): the exponent agrees; this paper itself says nothing about residual networks or steps beyond the first.
- `docs/papers/am_mup.md:45` cites the MLP law as this paper's; `am_mup.md:59` states the same $\Theta(\eta^2\ell^3)$ for a ResNet, which `am_mup.md:86` (9a.1 there) refutes ($L^{-1}$) while its plain-ReLU Monte Carlo (slopes 2.73, 3.07) agrees with $\ell^3$ here; `tests/references.py:753-755` (`AM_MUP`) and its disagreement note (`:822`, "$L^{-3/2}$ is the plain chain's exponent") agree.
- `docs/papers/merge_calculus.md:81, 109, 126` use the plain-chain $L^{-3/2}$; `tests/references.py:751-752` records it for that paper (`MERGE_CALCULUS`), and `merge_calculus.md:127` says it has no engine coefficient (no depth axis without a residual stream).
- `docs/papers/feature_speed.md:60-61` attributes to Jelassi et al. per-layer μP rates with width factors (`:100` inverts them); this paper states one global $\eta$ [main:428] and only cites per-layer width rules to Yang [main:154].
- `tests/references.py:788-791` (`DEPTH_MUP_LR`: hidden std $n^{-1/2}$, readout std $n^{-1}$, one SGD lr $L^{-3/2}$) agrees; its note (`:853-854`) says the engine has no coefficient for the lr.
- Engine comparison (`DEPTH_MUP_LR`, `tests/test_mlp_width.py`): hidden and readout init variances [main:145-146] are the engine's multiplier-free values. The $L^{-3/2}$ global lr [main:185] has no engine coefficient: the engine has no depth axis on a chain without a residual stream and derives per-layer rates, not one shared lr.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. `tests/references.py` points every sourced value here.

`main.tex`:

```tex
In this short note we consider random fully connected ReLU networks of width $n$ and depth $L$ equipped with a mean-field weight initialization. Our purpose is to study the dependence on $n$ and $L$ of the maximal update ($\mu$P) learning rate, the largest learning rate for which the mean squared change in pre-activations after one step of gradient descent remains uniformly bounded at large $n,L$. As in prior work on $\mu$P \cite{yang2022tensor}, we find that this maximal update learning rate is independent of $n$ for all but the first and last layer weights. However, we find that it has a non-trivial dependence of $L$, scaling like $L^{-3/2}.$ % [main:130]
We study learning rates in the simple setting of depth $L$ fully connected neural networks with ReLU activations and a uniform value $n$ for the input dimension and the hidden layers widths.\footnote{Our computations readily generalize to the case of variable layer widths. Indeed, we carry out the proof of Theorem \ref{thm:main} in this context.} In such a network, by definition, each input $x\in \R^{n}$ produces an output $z^{(L+1)}(x)\in \R^n$ through a sequence of pre-activations $z^{(\ell)}(x)\in \R^n$ given by % [main:137]
\label{eq:z-def} z^{(\ell+1)}(x)&=\begin{cases}W^{(\ell+1)}\sigma\lr{z^{(\ell)}(x)},&\quad \ell \geq 1\\ % [main:139]
W^{(1)}x,&\quad \ell = 0 % [main:140]
\label{eq:W-def} W_{ij}^{(\ell)} \sim \begin{cases}\mathcal N\lr{0,2/n},&\quad \ell =1,\ldots, L\\ % [main:145]
\mathcal N\lr{0,1/n^2},&\quad \ell = L+1\end{cases}. % [main:146]
\E{\norm{z^{{(\ell)}}(x)}^2} = \norm{x}^2,\quad \forall \ell =1, \ldots, L. % [main:150]
A key contribution of \cite{yang2022tensor} is that the initialization \eqref{eq:W-def} not only leads to feature learning at large $n$ but also allows for zero-shot learning rate transfer with respect to variable width. This means that, empirically, for a fixed depth $L$ the learning rate at small $n$ that leads to the smallest training loss after one epoch is close to constant as one varies $n$\footnote{Strictly speaking, the $\mu$P prescription gives $n$-dependent learning rates for weights in the first and last layer and $n$-independent learning rates for weights in other layers (see Table 3 of \cite{yang2022tensor}).}. Hence, in practice, one may do logarithmic grid search for good learning rates in relatively small models (with small $n$) and then simply re-use the best learning rate for wider networks. % [main:154]
\E{\lr{z_i^{(\ell)}(x)}^2} = \frac{1}{n}\norm{x}^2,\qquad i=1,\ldots, n,\quad \ell = 1,\ldots, L, % [main:158]
\mathcal L_{\mathcal B}(\theta):=\frac{1}{2} \norm{z^{(L+1)}(x;\theta)-y}^2, % [main:162]
\mu\text{P learning rate } \eta^*:= \text{learning rate for which } \E{\lr{\Delta^{\mathcal B} z_i^{(\ell)}(x)}^2} = 1, % [main:170]
\end{equation} % [main:171]
For each $c_1>0$ there exists $c_2,c_3>0$ with the following property. Fix a network width $n$ and depth $L$ so that $L/n < c_1$. Then, % [main:174]
\begin{equation}\label{eq:update-size} % [main:175]
\sup_{n\geq 1}\abs{\E{\lr{\Delta^{\mathcal B} z_i^{(\ell)}(x)}^2} - c_2 \eta^2 \ell^3}\leq c_3\eta^2 \ell^2, % [main:176]
where $\mathcal B=\set{(x,y)}$ is any batch of size one consisting of a normalized datapoint $(x,y)$ sampled independent of network weights and biases with: % [main:178]
\E{\frac{1}{n}\norm{x}^2} = 1,\qquad \E{\norm{y}^2} = 1. % [main:180]
\eta^*(L) = \text{const}\cdot L^{-3/2}. % [main:185]
At the end we will restrict to the case where $\eta_\mu =\eta$ is independent of $\mu$. Moreover, in order to state our proof most efficiently, we introduce some notation. Namely, we will write $x_\alpha\in \R^{n_0}$ for the network input at which we study both the forward and backward pass and will denote for brevity % [main:197]
\sum_{j=1}^{n_{\ell-1}} W_{ij}^{(\ell)} \sigma\lr{z_{j;\alpha}^{(\ell)}},&\quad \ell = 1,\ldots, L\end{cases} % [main:212]
\mathcal N\lr{0,\frac{1}{n_L^2}},&\quad \ell = L\\ % [main:217]
\mathcal N\lr{0,\frac{2}{n_{\ell}}},&\quad \ell=0,\ldots, L-1 % [main:218]
&\qquad \qquad \times \left.\frac{1}{n_L^2}\sum_{j_1,j_2=1}^{n_L}\left\{\partial_{\mu_1}z_{j_1;\alpha}^{(L)}\partial_{\mu_2}z_{j_1;\alpha}^{(L)}\lr{z_{j_2;\alpha}^{(L)}}^2+2z_{j_1;\alpha}^{(L)}\partial_{\mu_1}z_{j_1;\alpha}^{(L)}z_{j_2;\alpha}^{(L)}\partial_{\mu_2}z_{j_2;\alpha}^{(L)}\right\}\right],\notag\\ % [main:236]
B^{(\ell)}&:=\E{\frac{1}{n_L}\sum_{\mu_1,\mu_2\leq \ell}\eta_{\mu_1}\eta_{\mu_2} \partial_{\mu_1}z_{1;\alpha}^{(\ell)}\partial_{\mu_2}z_{1;\alpha}^{(\ell)} \frac{1}{n_L}\sum_{j=1}^{n_L} \partial_{\mu_1}z_{j;\alpha}^{(L)}\partial_{\mu_2}z_{j;\alpha}^{(L)}}.\label{label:Blinit} % [main:237]
\Delta z_{i;\alpha}^{(\ell)}= \sum_{\mu\leq \ell} \cdot\partial_\mu z_{i;\alpha}^{(\ell)}\Delta \mu, % [main:244]
\Delta \mu = - \eta_\mu \partial_\mu \left\{\frac{1}{2}\norm{z_\alpha^{(L+1)}-y_\alpha}^2\right\} = -\eta_\mu \sum_{k=1}^{n_{L+1}} \partial_\mu z_{k;\alpha}^{(L+1)} \lr{z_{k;\alpha}^{(L+1)} - y_{k;\alpha}}. % [main:248]
\end{align} % [main:253]
=& \E{\lr{\sum_{\mu \leq \ell}\eta_\mu \partial_\mu z_{1;\alpha}^{(\ell)}\partial_\mu z_{1;\alpha}^{(L+1)}\lr{z_{1;\alpha}^{(L+1)}-y_{1;\alpha}}}^2}\notag \\ % [main:257]
\end{align} % [main:263]
\label{E:A-def} A^{(\ell)} &= \E{\sum_{\mu_1,\mu_2\leq \ell} \eta_{\mu_1}\eta_{\mu_2} \partial_{\mu_1}z_{1;\alpha}^{(\ell)}\partial_{\mu_2}z_{1;\alpha}^{(\ell)}\partial_{\mu_1}z_{1;\alpha}^{(L+1)}\partial_{\mu_2}z_{1;\alpha}^{(L+1)}\lr{z_{1;\alpha}^{(L+1)}}^2}\\ % [main:270]
\label{E:B-def} B^{(\ell)} &= \E{\sum_{\mu_1,\mu_2\leq \ell} \eta_{\mu_1}\eta_{\mu_2} \partial_{\mu_1}z_{1;\alpha}^{(\ell)}\partial_{\mu_2}z_{1;\alpha}^{(\ell)}\partial_{\mu_1}z_{1;\alpha}^{(L+1)}\partial_{\mu_2}z_{1;\alpha}^{(L+1)}}. % [main:271]
\frac{1}{n_1}+\cdots +\frac{1}{n_L}\leq c_1 % [main:317]
\E{\frac{1}{n_\ell}\sum_{j=1}^{n_{\ell}}\lr{z_{j;\alpha}^{(\alpha)}}^4} = \Theta\lr{\frac{1}{n_0^2}\norm{x_\alpha}^4}, % [main:321]
\Theta\lr{\frac{(\eta_W^{(\ell)})^2n_{\ell-1}^2}{n_Ln_\ell}\frac{1}{n_0^2}\norm{x_\alpha}^4 }+\frac{\eta_W^{(\ell)}n_{\ell-1}}{n_\ell}C^{(\ell-1)} % [main:336]
+\frac{1}{n_\ell}\twiddle{B}^{(\ell-1)}+\lr{1+\frac{1}{n_\ell}}B^{(\ell-1)}, % [main:338]
\label{E:twiddleB-form}\twiddle{B}^{(\ell)}&:=\frac{1}{n_{\ell+1}}\E{\frac{1}{n_L}\sum_{\mu_1,\mu_2\leq \ell} \eta_{\mu_1}\eta_{\mu_2} \frac{1}{n_{\ell}^2}\sum_{j_1,j_2=1}^{n_{\ell}}\lr{\partial_{\mu_1}z_{j_1;\alpha}^{(\ell)}\partial_{\mu_2}z_{j_2;\alpha}^{(\ell)}}^2},\\ % [main:343]
\label{E:C-form}C^{(\ell)}&:=\E{ \frac{1}{n_L}\sum_{\mu\leq \ell}\eta_{\mu} \frac{1}{n_{\ell}^2}\sum_{j_1,j_2=1}^{n_{\ell}} \lr{z_{j_1;\alpha}^{(\ell)}\partial_{\mu}z_{j_2;\alpha}^{(\ell)}}^2}.%\\ % [main:344]
\hspace{-.6cm} \frac{(\eta_W^{(\ell)})^2n_{\ell-1}^2}{n_Ln_\ell}\E{\frac{1}{n_{\ell-1}^2}\sum_{j_1,j_2=1}^{n_\ell-1} \lr{\sigma_{j_1}^{(\ell-1)}\sigma_{j_2}^{(\ell-1)}}^2}=\frac{(\eta_W^{(\ell)})^2n_{\ell-1}^2}{n_Ln_\ell}\Theta\lr{\frac{1}{n_0^2}\norm{x_\alpha}^2} %e^{5\sum_{\ell'=1}^{\ell-2}\frac{1}{n_{\ell'}}}}. % [main:351]
\hspace{-1cm} 2\frac{\eta_W^{(\ell)}n_{\ell-1}}{n_\ell}\E{ \frac{1}{n_L}\sum_{\mu_1\leq \ell-1}\eta_{\mu_1} \frac{1}{n_{\ell-1}}\sum_{k=1}^{n_{\ell-1}} \lr{\sigma_k^{(\ell-1)}}^2 \frac{1}{n_\ell}\sum_{j=1}^{n_\ell}\lr{\partial_{\mu_1}z_j^{(\ell)}}^2} = \frac{\eta_W^{(\ell)}n_{\ell-1}}{n_\ell} C^{(\ell-1)}. % [main:355]
&\hspace{-1.3cm}= \lr{1+\frac{1}{n_\ell}}B^{(\ell-1)}+\frac{1}{n_\ell}\twiddle{B}^{(\ell-1)}. % [main:360]
\frac{1}{n_\ell}\twiddle{B}^{(\ell)} &= \Theta\lr{\frac{(\eta_{W}^{(\ell)})^2n_{\ell-1}^2}{n_Ln_\ell}\frac{\norm{x_\alpha}^4}{n_0^2}}+\frac{\eta_{W}^{(\ell)}n_{\ell-1}}{ n_\ell}C^{(\ell-1)}+\frac{n_{\ell-1}}{n_\ell}\frac{1}{n_{\ell-1}}\twiddle{B}^{(\ell-1)}+\frac{2}{n_\ell^2}B^{(\ell-1)}. % [main:371]
\Theta\lr{\eta_W^{(\ell)} \frac{n_{\ell-1}}{n_L} \frac{\norm{x_\alpha}^4}{n_0^2}} +\frac{1}{n_\ell}C^{(\ell-1)} +\lr{1+\frac{1}{n_\ell}} \twiddle{C}^{(\ell-1)}, % [main:385]
\twiddle{C}^{(\ell)} := \frac{1}{n_L}\E{\sum_{\mu\leq \ell}\eta_\mu \frac{1}{n_{\ell}^2}\sum_{j_1,j_2=1}^{n_{\ell}} \partial_\mu z_{j_1}^{(\ell)} z_{j_1}^{(\ell)} \partial_\mu z_{j_2}^{(\ell)} z_{j_2}^{(\ell)}}. % [main:390]
\eta_W^{(\ell)} \frac{n_{\ell-1}}{n_L} \E{\frac{1}{n_{\ell-1}^2}\sum_{j_1,j_2=1}^{n_{\ell-1}}\lr{z_{j_1}^{(\ell-1)}z_{j_2}^{(\ell-1)}}^2} =\eta_W^{(\ell)} \Theta\lr{\frac{n_{\ell-1}}{n_L}\frac{\norm{x_\alpha}^4}{n_0^2}}%\eta_W^{(\ell)} \Theta\lr{\frac{n_{\ell-1}}{n_L}\frac{\norm{x_\alpha}^4}{n_0^2}e^{5\sum_{\ell'=1}^{\ell-1}\frac{1}{n_{\ell'}}}}. % [main:395]
=& C^{(\ell-1)}+\frac{1}{n_\ell} \twiddle{C}^{(\ell-1)}. % [main:401]
\twiddle{C}^{(\ell)}=\Theta\lr{\frac{\eta_W^{(\ell)} n_{\ell-1}}{n_\ell n_L} \frac{\norm{x_\alpha}^4}{n_0^2}}+ \frac{1}{n_\ell}C^{(\ell-1)}+\lr{1+\frac{1}{n_\ell}}\twiddle{C}^{(\ell-1)}.%\Theta\lr{\frac{\eta_W^{(\ell)} n_{\ell-1}}{n_\ell n_L} \frac{\norm{x_\alpha}^4}{n_0^2}e^{5\sum_{\ell'=1}^{\ell-1}\frac{1}{n_{\ell'}}}}+ \frac{1}{n_\ell}C^{(\ell-1)}+\lr{1+\frac{1}{n_\ell}}\twiddle{C}^{(\ell-1)}. % [main:411]
\twiddle{C}^{(\ell)}&=O(n^{-1}),\\ C^{(\ell)} &= %\Theta\lr{\frac{\norm{x_\alpha}^4}{2n_0^2}\sum_{\ell'=1}^{\ell} \frac{\eta_W^{(\ell')}n_{\ell'-1}}{n_L} \exp\left[5\sum_{\ell''=1}^{\ell'}\frac{1}{n_{\ell''}}\right]} % [main:421]
\Theta\lr{\frac{\norm{x_\alpha}^4}{2n_0^2}\sum_{\ell'=1}^{\ell} \frac{\eta_W^{(\ell')}n_{\ell'-1}}{n_L} }\label{eq:penCl} % [main:422]
We now specialize to the setting of uniform layer width $n_\ell = n$ and a global learning rate $\eta_\mu = \eta$ to obtain % [main:428]
C^{(\ell)} &= \Theta\lr{\eta\ell}\quad \Longrightarrow\quad % [main:430]
\frac{1}{n}\twiddle{B}^{(\ell)} = \Theta\lr{\eta^2\ell^2}\quad \Longrightarrow \quad B^{(\ell)} = \Theta\lr{\eta^2L^3}\lr{1+O(L^{-1})}, % [main:431]
```
