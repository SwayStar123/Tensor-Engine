# The Feature Speed Formula: a flexible approach to scale hyper-parameters of deep neural networks
arXiv 2311.18718v4 · Lénaïc Chizat, Praneeth Netrapalli · source: references/papers/feature_speed/main.tex (macros in shortcuts.tex; the `\iffalse` checklist [main:842-1061] is not part of the paper).

Anchor convention: `[main:N]` = line N of `references/papers/feature_speed/main.tex`.

## 1. Scope and setting

- Sequential net $f_\ell=T_\ell(f_{\ell-1},w_\ell)$, $\ell\in[1:L]$, loss on $f_L$; tensors flattened, so $m_0$ can include batch or context [main:251-255].
- Optimizer: one GD step with layerwise LR $\eta_\ell\,\delta t$, infinitesimal $\delta t$, at any training time [main:255-259]. No momentum, weight decay, biases or Adam $\epsilon$. The paper says the formula covers only (S)GD and only "cut nodes" [main:625].
- Scaling: width $m$ then depth $L$ ("large width-then-depth") [main:200], at random initialization, single input (batch size 1) [main:242, main:395-397]. Batch size and duration are not scaled.
- MLP (ReLU) [main:397-401] and ResNet $f_\ell=\sqrt{1-\beta^2}f_{\ell-1}+\beta W_\ell\phi(f_{\ell-1})$, $\beta\in[0,1]$; theory only for $\phi=$ identity, $\beta=O(1/\sqrt L)$ [main:422-433].

## 2. Notation and definitions

- $\|x\|_{\rm rms}=m^{-1/2}\|x\|_2$ [main:247]. $b_\ell=(\partial\mathcal L/\partial f_\ell)^\top$; $\dot x=\lim\delta x/\delta t$, $\dot w_\ell=-\eta_\ell\nabla_\ell\mathcal L$ [main:255-259].
- BFA $\theta_v$: non-oriented angle between $\dot f_v$ and $-b_v$ [main:263].
- $\dot{\mathcal L}_{\le v}:=\sum_{\ell\le v}\eta_\ell\|\nabla_\ell\mathcal L\|_2^2$, "contribution to the loss decrease"; sensitivity $S_v=\|\dot f_v\|_{\rm rms}/\dot{\mathcal L}_{\le v}$, laziness $1/S_v$ [main:281-285].
- BFK $K_v=\sum_{\ell\le v}\eta_\ell(\partial f_v/\partial w_\ell)(\partial f_v/\partial w_\ell)^\top$, $\dot f_v=-K_vb_v$; $K_L$ is the NTK [main:292-299].
- Properties: (SP) $\|f_v\|_{\rm rms}=\Theta(1)$, $v<L$; (FL) $\|\dot f_{L-1}\|_{\rm rms}=\Theta(1)$; (LD) $-\dot{\mathcal L}=\Theta(1)$; (BC) $\eta_\ell\|\nabla_\ell\mathcal L\|_2^2$ of the same order for all $\ell$ [main:334-337].
- (S) gradient stability $\|\tfrac d{dt}\nabla_\ell\mathcal L\|/\|\nabla_\ell\mathcal L\|=O(1)$, replaced by (FS) $\|\dot g_{\ell-1}\|/\|g_{\ell-1}\|=O(1)$ and (BS) $\|\dot b_\ell\|/\|b_\ell\|=O(1)$ [main:567-580]; (RFL) $\|\dot f_{L-1}\|_2/\|f_{L-1}\|_2=\Theta(1)$ [main:609].
- Settings: **dense** $\|x\|_2=\sqrt d$, $\|b_L\|_2=1/\sqrt k$ (loss $\|f_L-y\|^2/k$); **sparse** $\|x\|_2=1$, $\|b_L\|_2=1$ (one-hot input, cross-entropy) [main:474-475].

## 3. Assumptions

- (H1) $W_\ell$ iid $\mathcal N(0,\sigma_\ell^2)$; (H2) $k=\Theta(1)$ or the loss is linear [main:405-406]. $\Theta$ is uniform in $d,m,k,L,\|x\|,\|b_L\|$, in probability [main:410].
- MLP: $\sigma_\ell=\sqrt{2/m_{\ell-1}}$ for $\ell<L$ [main:413]. Linear ResNet: $\sigma_\ell=\Theta(1/\sqrt{m_{\ell-1}})$, $\ell<L$ [main:433].
- Thm 2 limit: $b_v$ Gaussian, independent of $K_v$, bounded moment ratios; claimed to hold at init when a weight multiplication follows $f_v$ [main:302-307, main:327].
- MLP BFA rests on the computation of Jelassi et al. 2023 [main:410, main:666]; linear ResNet on Marion et al. Lem. 3 [main:714-715].

## 4. Rules / parameterization tables

No forward multipliers (all scale is in the init **std** $\sigma_\ell$); $\eta_\ell$ multiplies a common step $\delta t$; GD only. $d$ = input width, $m$ = hidden width, $k$ = output width, $L$ = number of weight layers.

### 4.1 Architecture-independent rules (derived)

| quantity | rule | anchor |
|---|---|---|
| feature speed | $\|\dot f_v\|_2=\sum_{\ell\le v}\eta_\ell\|\nabla_\ell\mathcal L\|_2^2/(\cos\theta_v\|b_v\|_2)$ | [main:263-265] |
| RMS form | $\|\dot f_v\|_{\rm rms}/\dot{\mathcal L}_{\le v}=1/(\cos\theta_v\,m_v\|b_v\|_{\rm rms})=S_v$ | [main:283] |
| backward scale ((FL)+(LD)+(BC)) | $\|b_{L-1}\|_{\rm rms}=\Theta(1/(m_{L-1}\cos\theta_{L-1}))$, set by a factor between $f_{L-1}$ and $f_L$ | [main:346, main:366] |
| LR, GD | $\eta_\ell=\Theta(1/(L\|\nabla_\ell\mathcal L\|_2^2))$ (layerwise Polyak; degree $-2$ in the gradient) | [main:350, main:388] |
| LR, normalized-gradient update $\delta W=-\tilde\eta\,\nabla/\|\nabla\|_{\rm rms}$ | $\tilde\eta_\ell=\Theta(\|\nabla_\ell\|_{\rm rms}/(L\|\nabla_\ell\|_2^2))$ (suggested for Adagrad/Adam, not analysed) | [main:380-386] |

### 4.2 Scales and angles at init

| architecture | forward | backward | $\cos\theta_v$ under (BC) | source |
|---|---|---|---|---|
| ReLU MLP | $\|f_v\|_{\rm rms}=\Theta(\|x\|_{\rm rms})$ | $\|b_v\|_2=\Theta(\sqrt m\,\sigma_L\|b_L\|_2)$ | $\Theta(v^{-1/2})$ | derived from cited results [main:415-418] |
| linear ResNet, $\beta=O(L^{-1/2})$ | same | same | $\Theta(1)$ | derived from cited results [main:433-438] |
| ReLU ResNet, $\beta=c/\sqrt L$ | - | - | tends to $\varphi(c)$; $\cos\varphi(c)\approx c^{-1/2}$ for $c\gg1$ | numerical conjecture [main:444] |

Forward–backward angle (ReLU MLP): $\cos\tilde\theta_v=\Theta((L-v)^{-1/2})$ [main:691] (main text prints $\sqrt{L-v}$ [main:594], see 9a).

### 4.3 ReLU MLP scalings, GD (dense; sparse: replace $k,d$ by 1) [main:493]

| scaling | quantity | input | hidden | output | anchors | satisfies |
|---|---|---|---|---|---|---|
| FSC (derived) | $\sigma_\ell$ | $1/\sqrt d$ | $\sqrt{2/m}$ | $\sqrt{kL}/m$ | [main:502] | SP, BC, LD, FL (iff) [main:485] |
| FSC | $\eta_\ell$ | $m/(L^2d)$ | $1/L^2$ | $k/(Lm)$ | [main:504] | |
| MF+μP (from Jelassi et al. [main:469]) | $\sigma_\ell$ | $1/\sqrt d$ | $\sqrt{2/m}$ | $\sqrt k/m$ | [main:506] | SP, BC, FL, not LD [main:483] |
| MF+μP | $\eta_\ell$ | $m/(L^{3/2}d)$ | $L^{-3/2}$ | $k/(L^{3/2}m)$ | [main:508] | |
| NTK (init cited, LRs set by the paper for LD, BC [main:468]) | $\sigma_\ell$ | $1/\sqrt d$ | $\sqrt{2/m}$ | $1/\sqrt m$ | [main:510] | SP, BC, LD, not FL [main:484] |
| NTK | $\eta_\ell$ | $1/(Ld)$ | $1/(Lm)$ | $k/(Lm)$ | [main:512] | |

- Only the hidden "2" is exact; all else up to $\Theta(1)$. At fixed $L$, MF+μP and FSC are μP [main:493]. The $k$ factors of NTK and MF+μP are the paper's additions [main:477].
- Zero output init (derived, linear loss): the first step uses $\eta_L(0)=\Theta(\sqrt L/(m\|b_L(0)\|_2^2))$ so that the second step satisfies SP, FL, LD, BC [main:783-799].

### 4.4 ResNet scaling, GD, $\beta=O(1/\sqrt L)$ (FSC; iff SP, BC, LD, FL) [main:521-523]

| quantity | input | hidden | output | anchor |
|---|---|---|---|---|
| $\sigma_\ell$ | $1/\sqrt d$ | $1/\sqrt m$ | $\sqrt k/m$ | [main:536] |
| $\eta_\ell$ | $m/(Ld)$ | $1/(\beta^2L)$ | $k/(Lm)$ | [main:537] |

- $\beta$ is a forward multiplier in the recursion (with $\sqrt{1-\beta^2}$ on the skip), not part of $\sigma_\ell$ [main:424]. $L$ counts weight layers: $W_1$, $L-2$ one-weight blocks, $W_L$. $\eta_{\rm hid}$ is the LR of each hidden $W_\ell$, $\ell\in[2:L-1]$ [main:466, main:523].
- The section does not name a setting; $\sigma_L=\sqrt k/m$ corresponds to the dense one ($\|b_L\|_2=1/\sqrt k$) [main:474, main:536].
- Branch scale $\beta$ is free within $O(1/\sqrt L)$, the hidden LR compensating; $\beta=\Theta(L^{-1/2})$, $k=d=\Theta(1)$ gives "depth μP" [main:528]. Derived for linear blocks, assuming Prop. linear-resnet [main:523].

### 4.5 Minimal desiderata, ReLU MLP (RFL, LD, FS, BS; $\|b_L\|_2=\|g_0\|_{\rm rms}=1$, linear loss)

- Iff $(\sqrt d\sigma_1)(\sqrt{m/2}\,\sigma_{\rm hid})^{L-2}\sigma_L=\Theta(\sqrt L/m)$, $C_1+C_{\rm hid}=\Theta(1)$, $C_L=O(1)$, with $C_1=\eta_1\|\nabla_1\|^2$, $C_{\rm hid}=\sum_{\ell=2}^{L-1}\eta_{\rm hid}\|\nabla_\ell\|^2$, $C_L=\eta_L\|\nabla_L\|^2$ [main:617-620]. Only the product of the scales matters, given scale-invariant LRs [main:600-601].

## 5. Theorems, lemmas, propositions, corollaries

- Thm 1 (feature speed) [main:262-267]: if $\sum_{\ell\le v}\eta_\ell\|\nabla_\ell\|^2=0$ then $\dot f_v=0$; else $\theta_v\in[0,\pi/2[$ and the formula of 4.1. Proof: $-b_v^\top\dot f_v=\sum_{\ell\le v}\eta_\ell\|\nabla_\ell\|^2$ [main:276].
- Thm 2 (BFA spectrum) [main:300-307]: $\lambda_{\min}/\lambda_{\max}\le\cos\theta_v\le1$; under the Gaussian/independence assumption $\cos\theta_v\to M_1/\sqrt{M_2}$, $M_p=\frac1{m_v}\sum\lambda_i^p$.
- Lemma (isotropic) [main:321-325]: $a\sim\mathcal N(0,I/m)$: $\mathbb E\|Ka\|^2=M_2$, ${\rm Var}=\frac2mM_4$.
- Prop (backward criterion) [main:343-352]: FL, LD, BC iff the $b_{L-1}$ and $\eta_\ell$ rules of 4.1.
- Prop (MLP) [main:412-419]; Prop (linear ResNet) [main:432-439]; Prop (MLP scalings) [main:480-486]; Prop (ResNet scalings) [main:522-524].
- Prop (backward speed) [main:582-587], as printed (sign issue in 9a): $f_v\mapsto f_L$ 1-homogeneous, $\tilde\theta_v\in[0,\pi/2[$ the angle between $f_v$ and $\dot b_v$, $\|\dot b_v\|_2=(-f_L^\top\nabla^2{\rm loss}\,\dot f_L+\sum_{\ell>v}\eta_\ell\|\nabla_\ell\|^2)/(\|f_v\|_2\cos\tilde\theta_v)$.
- Prop (block rescaling) [main:600-601]: separately 1-homogeneous blocks, $\prod\sigma_\ell=1$, matched $\eta_\ell\|\nabla_\ell\|^2$: iterates stay $\sigma\odot\theta(t)$.
- Thm (minimal desiderata) [main:614-621]: 4.5; FSC satisfies them.
- Lemma (MLP spectra) [main:683-692]: $\cos\theta_v=\Theta(v^{-1/2})$, $\cos\tilde\theta_v=\Theta((L-v)^{-1/2})$.
- Prop (reparameterization) [main:823-825]: GD invariant to block reparameterization iff $\eta_\ell$ is $(-2)$-homogeneous in $\nabla_\ell$ and $0$-homogeneous in the other blocks.

## 6. Derivation logic / heuristics

- Method: fix scales by forward normalization (SP), the output scale by "backward normalization" (FL), LRs from each gradient norm (BC, LD): "FSC" = Forward, Sensitivities, Contributions [main:364-372]. $2L$ constraints for $2L$ HPs [main:340].
- Per layer $\|\nabla_\ell\|_F=\|b_\ell\|\,\|g_{\ell-1}\|$ [main:731]; the tables follow from 4.2 and 4.1.
- MLP angle: from Jelassi et al.'s $\sigma_L=1/m$, $\eta=\Theta(L^{-3/2})$, $\|\dot g_{L-1}\|_{\rm rms}=\Theta(1)$, inverted through Thm 1 [main:666-678].

## 7. Empirical claims

- One GD step of the ReLU ResNet/MLP, $W_1$ untrained, $d=10$, $k=1$, $\delta t=0.001$, width 200: BFA stabilizes after a few layers; output BFA is asymptotically depth-independent, with a non-trivial angle only for $\beta\propto1/\sqrt L$ [main:444, main:460].
- Sensitivity $S_{L-1}$ (width 400, $\delta t=0.01$, one input): NTK "$\Theta(1/\sqrt m)$", MF+μP $\Theta(\sqrt L)$, FSC $\Theta(1)$; ResNet sensitivity stable [main:552].
- The authors call large-depth MLP scalings "mostly of theoretical interest" (multi-input degeneracy) [main:488].

## 8. Reference code pointers

- Julia: `https://github.com/lchizat/2023-BAFU` [main:443] (not fetched or checked).

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

- VERIFIED (NTK row, $k\gg1$): with $\sigma_L=1/\sqrt m$, dense, $\|b_\ell\|^2=m\sigma_L^2/k=1/k$, so (BC) needs $\eta_1=k/(Ld)$, $\eta_{\rm hid}=k/(Lm)$; the table's $1/(Ld)$, $1/(Lm)$ [main:512] give contributions $1/(Lk)$ against $1/L$ at the output, contradicting Prop (ii) [main:484]; for $L,k\gg1$, $-\dot{\mathcal L}=\Theta(1/L+1/k)$, so (LD) fails too. The printed LRs would fit $\sigma_L=\sqrt{k/m}$. Correct at $k=\Theta(1)$.
- VERIFIED (figure caption): NTK sensitivity is not $\Theta(1/\sqrt m)$ constant in depth [main:552]; $S=1/(\cos\theta\,m\|b\|_{\rm rms})$ [main:283] with $\cos=\Theta(L^{-1/2})$, $\|b\|_{\rm rms}=m^{-1/2}$ gives $\Theta(\sqrt{L/m})$, as [main:737] implies.
- VERIFIED: $\cos\tilde\theta_v=\Theta(\sqrt{L-v})$ [main:594] exceeds 1; it is $(L-v)^{-1/2}$ [main:691].
- VERIFIED (sign): $\dot W_\ell=-\eta_\ell b_\ell g_{\ell-1}^\top$ gives $\dot b_v=-\sum_{\ell>v}\eta_\ell\|b_\ell\|^2(\ldots)^\top g_{\ell-1}$; [main:592] lacks the minus. The proof's angle is with $-\dot b_v$ [main:761, main:691], not $\dot b_v$ [main:583].
- VERIFIED (Prop backward speed false for non-linear loss): the numerator can be negative. $f=Wx$, $L=v=1$, loss $\|f-y\|^2/2$, $y=2f$: $\dot b_1=\dot f=\eta\|x\|^2f$, numerator $-\eta\|x\|^2\|f\|^2<0$, so the angle with $-\dot b_1$ is $\pi$ and the formula with the printed angle has the wrong sign. A zero numerator gives only $\dot b_v^\top f_v=0$ [main:759], not $\dot b_v=0$. Linear loss: holds with $-\dot b_v$.
- VERIFIED (missing hypothesis): Thm 2's limit needs isotropic $b_v$, not just "Gaussian" [main:302] (used at [main:318]): $K={\rm diag}(I_{m/2},0)$, $b$ Gaussian supported on its range gives $\cos=1$, $M_1/\sqrt{M_2}=1/\sqrt2$.
- VERIFIED: $\sigma_{\rm hid}=2/\sqrt m$ [main:802] does not satisfy (SP) under ReLU ($\sigma^2m/2=2$ per layer); it is $\sqrt{2/m}$.
- VERIFIED: cross-entropy $\|b_L\|_2$ is not $\Theta(\log k)$ [main:475]: $\|p-e_y\|_2\le\sqrt2$. The sparse rules use $\|b_L\|_2=1$ and are unaffected.
- VERIFIED (gap, harmless): the ResNet BFK proof drops the $\ell=1$ term in an equality [main:720]; under the FSC LRs it contributes $\eta_1\|x\|^2=m/L$, the size of one hidden layer, with the same singular-value bounds.
- Scope: the dense setting with squared loss and $k\gg1$ violates (H2) [main:406, main:474], so the $k$ exponents of the dense tables are covered only for a linear loss with that $\|b_L\|$.
- Typos: "$\sum_{\ell\le L}$" for $\le L-1$ [main:677]; $\dot{\mathcal L}_{\le v}$ is defined positive while $-\dot{\mathcal L}$ is the decrease [main:281, main:336].

- VERIFIED (against `docs/papers/depthwise.md:51`): the ResNet table does not coincide with depth-$\mu$P as its caption says [main:528]. Bordelon et al. use one $\eta=\eta_0\gamma_0^2N$ for every layer, with no $1/L$ on the read-in and readout; the table's input and output lr carry $1/L$ [main:537].

### 9b. Discrepancies between this paper and our files

- `docs/papers/fslr.md:124` only names "Chizat et al. feature speed" as related work; the Chizat cited at `docs/papers/spectral_width_depth.md:80` is a different paper (arXiv 2509.10167, per that paper's bibliography).
- Engine comparison (`FEATURE_SPEED_RESNET`, `tests/test_optimizer_references.py::test_feature_speed_resnet_table`): on a one-weight-block stack with branch multiplier $\beta\propto L^{-1/2}$ (pre-norm in the engine, none in the paper) init std agrees for all three roles and the hidden GD lr $1/(\beta^2L)=L^0$ agrees; at $\beta\propto L^{-1}$ it is $L^1$, the engine's value on its derived $L^{-1}$ branch (probed, not a test). Input and output lr carry the paper's $1/L$ (equal share of the feature speed per layer [main:350]) where the engine has $L^0$: a differing desideratum, the paper's choice leaving those two layers' updates vanishing in depth. The MLP rows have no engine coefficient (no depth axis without a stream).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated.

`feature_speed/main.tex`:

```tex
For integers $a,b\in \ZZ$, we write $[a\:b]=\{a,\dots,b\}$. For any vector $x\in \RR^{m}$ we denote by $\Vert x\Vert_\RMS\coloneqq m^{-\nicefrac12}\Vert x\Vert_2$ its root mean-square (RMS) norm. We use this as a proxy for the typical entry size of a vector, which is justified as long as that vector is dense. % [main:247]
f_0\in \RR^{m_0},&& f_{\ell}=T_\ell(f_{\ell-1},w_\ell)\in \RR^{m_\ell},&&\Ll=\text{loss}(f_L)\in \RR % [main:253]
where $w_\ell\in \RR^{p_\ell}$ are trainable parameters and we assume that the maps $T_\ell:\RR^{m_{\ell-1}}\times \RR^{p_\ell}\to \RR^{m_\ell}$ admit elementary (log-exp) selections\footnote{This is a technical assumption that covers virtually all functions of interest in deep learning. In particular, the maps $T_\ell$ admit \emph{selection derivatives} that are compatible with the chain rule~\citep[Prop.~4]{bolte2020mathematical} and that coincide almost everywhere with standard derivatives~\citep[Prop.~3]{bolte2020mathematical}. To simplify our exposition, we always implicitly assume that we are at a differentiability point of the maps $T_\ell$.}~\citep{bolte2020mathematical}. By flattening the tensors, one can encode most practical NN architectures in Eq.~\eqref{eq:NN-general}. For instance, $m_0$ is typically the product of batch-size (or context length) with input dimension. We denote by $b_\ell = \big(\frac{\partial \Ll}{\partial f_\ell}\big)^\top \in \RR^{m_{\ell}}$ the vectors of the backward pass. A gradient descent (GD) step with layerwise learning-rate (LR) $\eta_\ell \cdot \delta t>0$ for $\ell\in [1:L]$ consists in adding to each $w_\ell$ the update % [main:255]
\delta w_\ell = -\eta_\ell \cdot \delta t\cdot \nabla_\ell \Ll = -\eta_\ell \cdot \delta t \cdot \Big(\frac{\partial \Ll}{\partial w_\ell}\Big)^\top. % [main:257]
Let $v\in [1\:L]$. If $\sum_{\ell\leq v} \eta_\ell \Vert \nabla_\ell \Ll\Vert_2^2=0$ then $\dot f_v=0$. Otherwise, the (non-oriented) angle $\theta_v$ between $\dot f_v$ and $-b_v$ is well defined in $[0,\nicefrac{\pi}{2}[$ and it holds % [main:263]
\Vert \dot{f_v} \Vert_2 = \frac{\sum_{\ell\leq v} \eta_\ell \Vert \nabla_\ell \Ll\Vert_2^2}{\cos(\theta_v)\cdot \Vert b_v\Vert_2}. % [main:265]
\frac{\Vert \dot f_v\Vert_\RMS}{\dot \Ll_{\leq v}} = \frac{1}{\cos(\theta_v)\cdot m_v\cdot \Vert b_v\Vert_\RMS} \eqqcolon S_v. % [main:283]
K_{v} \coloneqq \sum_{\ell\leq v} \eta_\ell \Big(\frac{\partial f_v}{\partial w_\ell}\Big) \Big(\frac{\partial f_v}{\partial w_\ell}\Big)^\top % [main:294]
\frac{\lambda_{m_v}}{\lambda_1} \leq \cos(\theta_v)\leq 1$. Moreover, if $b_v$ is Gaussian and independent from $K_v$, then as $m_v\to \infty$, % [main:302]
\cos(\theta_v) \overset{pr.}{\to}\frac{M_1}{\sqrt{M_2}}. % [main:304]
\item[(SP)] \textbf{Signal propagation.} It holds $\Vert f_v\Vert_\RMS=\Theta(1)$ for $v\in [1\: L-1]$. % [main:334]
\item[(FL)] \textbf{Feature learning.} It holds $\Vert \dot f_{L-1}\Vert_\RMS = \Theta(1)$. % [main:335]
\item[(LD)] \textbf{Loss decay.} It holds $- \dot \Ll = \Theta(1)$. % [main:336]
\item[(BC)] \textbf{Balanced contributions.} It holds $\eta_\ell \Vert \nabla_\ell \Ll\Vert_2^2=\Theta(\eta_{\ell'} \Vert \nabla_{\ell'} \Ll\Vert_2^2)$ for any $\ell,\ell'\in [1\: L]$. % [main:337]
\Vert b_{L-1}\Vert_\RMS = \Theta\Big(\frac{1}{m_{L-1}\cdot \cos(\theta_{L-1})}\Big) % [main:346]
\forall \ell \in [1\:L],\; \eta_\ell = \Theta\Big(\frac{1}{L\Vert \nabla_\ell \Ll\Vert_2^2}\Big). % [main:350]
\item \textbf{(FL): Backward layer normalization.} Provided $\theta_{L-1}$ is known or measured, Eq.~\eqref{eq:FL} can be enforced via a \emph{backward} analog to layer normalization: one inserts a scaling factor in the forward pass between $f_{L-1}$ and $f_L$, adjusted so that Eq.~\eqref{eq:FL} holds. % [main:366]
\delta W_\ell = - \tilde \eta_\ell \cdot \frac{\nabla_{\ell}\Ll }{\Vert \nabla_{\ell}\Ll \Vert_\RMS}. % [main:382]
\tilde \eta_\ell =\Theta( \frac{ \Vert \nabla_{\ell} \Ll \Vert_\RMS}{L\cdot \Vert \nabla_{\ell} \Ll \Vert^2_2}) % [main:385]
$, in place of Eq.~\eqref{eq:BC}. % [main:386]
\item \textbf{Scale invariance and ${-2}$ homogeneity.} These LRs arise naturally when one wants to make the gradient descent invariant to how scale is enforced (via initialization scale or via scaling factors). We show in App.~\ref{app:reparam-LR} that any choice of LR that leads to this invariance must be a positively homogeneous function of the layer-wise gradient of degree $-2$, as in Eq.~\eqref{eq:BC}. We also show in Prop.~\ref{prop:scale-invariance} that these LRs make homogeneous architectures invariant to the choice of layer-wise scalings $\sigma_1,\dots,\sigma_L$, given a fixed global scale $\prod_{\ell=1}^L \sigma_\ell$. % [main:388]
f_{\ell} = W_\ell g_{\ell-1},&& g_{\ell}= \phi(f_\ell), && f_L=W_Lg_{L-1},&& \Ll=\mathrm{loss}(f_L) % [main:399]
where $\phi(u)=\max\{0,u\}$ is the ReLU nonlinearity and acts entrywise on vectors. The architecture HPs are the input width $m_0=d$, the widths of the hidden layers $m_1=\dots = m_{L-1}=m$ (assumed equal), the output width $m_L=k$. The trainable parameters are $\forall \ell \in [1\:L],\; W_{\ell}\in \RR^{m_{\ell}\times m_{\ell-1}}$. % [main:401]
\item[(H1)] the weights $W_\ell$ are independent $\Nn(0,\sigma_\ell^2)$ random variables for $\ell \in [1 \: L]$. % [main:405]
\item[(H2)] either $k = \Theta(1)$ or the loss is linear. % [main:406]
Assume (H1-2) and for $\ell \in [1\: L-1]$, let $\sigma_{\ell}=\sqrt{2/m_{\ell-1}}$. As $m\to \infty$, it holds % [main:413]
\Vert f_v\Vert_\RMS = \Theta(\Vert x\Vert_\RMS), && % [main:415]
\Vert b_v\Vert_2 = \Theta(\sqrt{m}\, \sigma_L\, \Vert b_L\Vert_2). % [main:416]
Moreover, if (BC) holds then $\cos(\theta_v) = \Theta(v^{-1/2})$. % [main:418]
Consider now a ResNet with a \emph{branch scale} parameter $\beta\in [0,1]$, as in~\cite{li2021future}: with a single input $x = f_0 \in \RR^{d}$, the forward pass is given, for $\ell\in [2:L-1]$, by % [main:422]
f_{1} = W_1x, && f_{\ell} =\sqrt{1-\beta^2} f_{\ell-1}+\beta W_\ell \phi( f_{\ell-1}),&& % [main:424]
f_{L} =W_Lf_{L-1},&& % [main:425]
where $\phi(u)=u$ in our theoretical results. The architecture HPs are the input width $m_0=d$, the widths of the hidden layers $m_1=\dots = m_{L-1}=m$, the output width $m_L=k$. The trainable parameters are $\forall \ell \in [1\:L],\; W_{\ell}\in \RR^{m_{\ell}\times m_{\ell-1}}$. When $\beta=1$, we recover a MLP. % [main:428]
Assume (H1-2), let $\phi(x)=x$, $\beta = O(1/\sqrt{L})$ and for $\ell \in [1:L-1]$, let $\sigma_{\ell}=\Theta(1/\sqrt{m_{\ell-1}})$. As $m \to \infty$ it holds: % [main:433]
\Vert f_\ell\Vert_\RMS = \Theta( \Vert x\Vert_\RMS), && % [main:435]
\Vert b_\ell\Vert_2 = \Theta\Big(\sqrt{m}\sigma_L \Vert b_L\Vert_2\Big). % [main:436]
Moreover, if (BC) holds then $\cos(\theta_v) = \Theta(1)$. % [main:438]
one GD step in the model~\eqref{eq:resnet} with ReLU nonlinearity, without training $W_1$ (input dimension $d=10$, output dimension $k=1$, master LR $\delta t=0.001$). Fig.~\ref{fig:alignment}, represent BFA, computed via $\theta_v \approx \arccos(-b_v^\top \delta f_v)$ where $\delta f_v$ is the change of feature $f_v$ after one GD step. The results are consistent with Prop.~\ref{prop:scales-RELU-MLP} and~\ref{prop:scales-linear-resnet}. Interestingly, the last plot suggests that there exists a function $\varphi:\RR_+\to {]0,\pi/2[}$ such that for a branch scale $\beta = c/\sqrt{L}$, the BFA converges to $\varphi(c)$ (it can be conjectured numerically that $\cos(\varphi(c))\approx c^{-1/2}$ for $c\gg 1$). % [main:444]
Let us now discuss specific choices of HP scalings for single-input MLP architectures as in Eq.~\eqref{eq:MLP} (or Eq.~\eqref{eq:resnet} with $\beta=1$) and at initialization. We consider $6$ HPs: the scale of initialization $\sigma_1$ and LR $\eta_1$ of the input layer, the scale $\sigma_{\hid} \coloneqq \sigma_2=\dots=\sigma_{L-1}$ and LRs $\eta_{\hid}\coloneqq \eta_2=\dots=\eta_{L-1}$ of the hidden layers, and the scale $\sigma_L$ and LR $\eta_L$ of the output layer. The HP scalings mentioned in the next theorem are the following (see Table~\ref{tab:scalings-MLP}): % [main:466]
\item \textbf{NTK}: the standard scaling with LRs adjusted to satisfy (LD) and (BC)~\citep{jacot2018neural}; % [main:468]
\item \textbf{MF+$\mu$P}: the scaling proposed in~\citep{jelassi2023depth} constructed by imposing the so-called ``mean-field'' output scale $\sigma_L\propto 1/m$ and then enforcing (FL) by adjusting the learning rates; % [main:469]
\item (Dense) Where $\Vert x\Vert_2 =\sqrt{d}$ and $\Vert b_L\Vert_2=\frac{1}{\sqrt{k}}$. This is representative of a dense whitened input and a RMS loss $\loss(f_L) = \Vert f_L-y\Vert^2_2/k$ for some dense signal $y\in \RR^k$ with $\Vert y\Vert_\RMS =\Theta(1)$ as, e.g., in image generation applications. % [main:474]
\item (Sparse) Where $\Vert x\Vert_2 =1$ and $\Vert b_L\Vert_2=1$. This is representative of a one-hot encoding input and the multiclass logistic loss (aka cross-entropy where $\Vert b_L\Vert_2=\Theta(\log(k))$). This setting is typical of natural language processing tasks. % [main:475]
\caption{HP scalings for MLPs under the \emph{dense} setting (for the \emph{sparse} setting, replace $k$ and $d$ by $1$). For $L$ fixed, both \textbf{MF+$\mu$P} and \textbf{FSC} coincide with $\mu$P. Values in red are exact, the others are up to a multiplicative factor in $\Theta(1)$. % [main:493]
& & Input & Hidden & Output \\ % [main:500]
\multirow{2}{*}{\rotatebox{90}{FSC}} & init.~std. $\sigma_\ell$ & $\nicefrac{1}{\sqrt{d}}$ & $\sqrt{\nicefrac{{\color{red}2}}{m}}$ & $\nicefrac{\sqrt{k L}}{m}$\\ % [main:502]
& LR $\eta_\ell$ & $\nicefrac{m}{L^2d}$ & $\nicefrac{1}{L^2}$ & $\nicefrac{k}{Lm}$\\ % [main:504]
\multirow{2}{*}{\rotatebox{90}{MF+$\mu$P}} & init.~std. $\sigma_\ell$ & $\nicefrac{1}{\sqrt{d}}$ & $\sqrt{\nicefrac{{\color{red}2}}{m}}$ & $\nicefrac{\sqrt{k}}{m}$\\ % [main:506]
& LR $\eta_\ell$ & $\nicefrac{m}{L^{3/2}d}$ & $\nicefrac{1}{L^{3/2}}$ & $\nicefrac{k}{L^{3/2}m}$\\ % [main:508]
\multirow{2}{*}{\rotatebox{90}{NTK}} & init.~std. $\sigma_\ell$ & $\nicefrac{1}{\sqrt{d}}$ & $\sqrt{\nicefrac{{\color{red}2}}{m}}$ & $\nicefrac{1}{\sqrt{m}}$\\ % [main:510]
& LR $\eta_\ell$ & $\nicefrac{1}{Ld}$ & $\nicefrac{1}{Lm}$ & $\nicefrac{k}{Lm}$\\ % [main:512]
We now discuss HP scalings for single-input ResNets (Eq.~\eqref{eq:resnet}) with $\beta=O(1/\sqrt{L})$. % [main:521]
Take $\beta=O(1/\sqrt{L})$, consider the same $6$ degrees of freedom as in the previous section and assume that the conclusions of Prop.~\ref{prop:scales-linear-resnet} holds. Then properties (SP), (BC), (LD) and (FL) hold at initialization if and only if the scalings are those given in Table~\ref{tab:scalings-ResNets}. % [main:523]
\caption{\textbf{FSC} scalings identified in Prop.~\ref{prop:resnet-scalings} for ResNets. All HPs are specified up to a multiplicative factor in $\Theta(1)$. When $\beta=\Theta(L^{-\nicefrac12})$ and $k=d=\Theta(1)$, these scalings coincide with the so-called ``depth $\mu$P'' introduced in~\citep{bordelon2023depthwise} and also studied in~\cite{yang2023feature}.}\label{tab:scalings-ResNets} % [main:528]
& Input & Hidden & Output \\ % [main:534]
init.~std. $\sigma_\ell$ & $\nicefrac{1}{\sqrt{d}}$ & $\nicefrac{1}{\sqrt{m}}$ & $\nicefrac{\sqrt{k}}{m}$\\ % [main:536]
LR $\eta_\ell$ & $\nicefrac{m}{Ld}$ & $\nicefrac{1}{\beta^2 L}$ & $\nicefrac{k}{Lm}$\\ % [main:537]
\caption{Sensitivities $S_{L-1}$ (see Eq.~\eqref{eq:MLP-aligned-update}) of the last layer of activations ($g_{L-1}$ in the MLP and $f_{L-1}$ in the ResNet) computed via the formula $\Vert \delta f_{L-1}\Vert_\RMS/\vert \delta \Ll\vert$ where $\delta$ denotes the change after one GD step (master learning rate $\delta t=0.01$, $d=10$, $n=1$ input sample on the unit sphere and $k=1$). (a) ReLU MLP of width $m=400$. From our theory we have for \textbf{NTK}, $S=\Theta(1/\sqrt{m})$ (close to $0$ and constant with depth); for \textbf{MF+$\mu$P} $S=\Theta(\sqrt{L})$ and for the \textbf{FSC} $S=\Theta(1)$ (b) ReLU ResNet of width $m=400$: for both choices of branch scale, the sensitivities is stable around a nonzero value.}\label{fig:sensitivities} % [main:552]
Consider a general architecture of the form~\eqref{eq:NN-general}, take $v\in [1\: L]$ and assume that the map $f_v\to f_L$ is positively $1$-homogeneous\footnote{For Euler's identity to hold, we also assume that its selection~\citep{bolte2020mathematical} is $0$-homogeneous.}. If $- f_L^\top \nabla^2 \mathrm{loss}[f_L] \dot f_L+ \sum_{\ell>v} \eta_\ell \Vert \nabla_\ell \Ll\Vert_2^2=0$ then $\dot b_v=0$. Otherwise, the (non-oriented) angle $\tilde \theta_v$ between $f_v$ and $\dot b_v$ is well defined in ${[0,\nicefrac{\pi}{2}[}$ and it holds % [main:583]
$$ % [main:586]
\dot b_v =\sum_{\ell>v} \eta_\ell \Big(\frac{\partial g_{\ell-1}}{\partial f_v}\Big)^\top g_{\ell-1} b_\ell^\top b_\ell = \sum_{\ell>v} \eta_\ell \Vert b_\ell\Vert_2^2 \Big(\frac{\partial g_{\ell-1}}{\partial f_v}\big)^\top \Big(\frac{\partial g_{\ell-1}}{\partial f_v}\Big) f_v = \tilde K_v f_v % [main:592]
where the last expression defines $\tilde K_v$. Reasoning as in Thm.~\eqref{thm:BFA-spectrum}, since $f_v$ is Gaussian at initialization and noticing that $\tilde K_v$ has a structure similar to that of $K_{L-v}$, we have that $\cos (\tilde \theta_v)=\Theta(\sqrt{L-v})$, see the details in Lem.~\ref{lem:spectra-MLP}. We can thus estimate $\dot b_v$ just as well as $\dot f_v$. % [main:594]
(\sqrt{d}\sigma_1)\cdot (\sqrt{m/2}\sigma_{\hid})^{L-2}\cdot \sigma_L = \Theta(\sqrt{L}/m), && % [main:617]
C_1+C_\hid=\Theta(1)&&\text{and}&& C_L=O(1), % [main:618]
where $C_1 = \eta_1\Vert \nabla_1\Ll\Vert_2^2$, $C_\hid = \sum_{\ell=2}^{L-1} \eta_\hid \Vert \nabla_\ell \Ll\Vert_2^2$ and $C_L=\eta_L\Vert \nabla_L \Ll\Vert_2^2$. In particular, the scaling \textbf{FSC} (Table~\ref{tab:scalings-MLP}) satisfies these desiderata. % [main:620]
Starting from the feature speed formula, our approach allows to conveniently recover and characterize in an elementary fashion certain properties of existing HP scalings and to discover new ones, with essentially all the technical difficulty contained in the estimation of the BFA. The limitations of our approach are related to the blind spots of Thm.~\eqref{thm:main}: it can only quantify feature speed for (S)GD (and does not apply to variants in its current form) and at ``cut nodes'' in the NN architecture, where all the signal goes through (in particular, it does not apply inside the blocks of a ResNet). % [main:625]
Consider also, for a linear loss, the kernel $\tilde K_v$ such that $\dot b_v=\tilde K_vf _v$ (see Eq.~\eqref{eq:backward-kernel}) and $\tilde \theta_v$ the (non-oriented) angle between $f_v$ and $-\dot b_v$. Then it holds, as hidden width diverges, $\cos(\tilde \theta_v) =\Theta \big(M_1(\tilde K_v)/\sqrt{M_2(\tilde K_v)} \big)=\Theta((L-v)^{-1/2})$. % [main:691]
&= \sum_{\ell=2}^v \eta_\ell \Vert g_{\ell-1}\Vert_2^2 \Big(\frac{\partial f_v}{\partial h_\ell}\Big) \Big(\frac{\partial f_v}{\partial h_\ell}\Big)^\top % [main:720]
\Vert \dot f_{L-1}\Vert_\RMS = \Theta\Big(\frac{1}{\cos(\theta_v)\cdot m\cdot \Vert b_{L-1}\Vert_\RMS}\Big) = \Theta\Big(\frac{1}{\cos(\theta_{L-1})\cdot \sqrt{m} }\Big). % [main:737]
-\dot b_v^\top f_v = - f_L^\top \nabla^2 \mathrm{loss}[f_L] \dot f_L + \sum_{\ell>v} \eta_\ell \Vert \nabla_\ell \Ll\Vert_2^2. % [main:759]
We conclude by writing $-\dot b_v^\top f_v =\Vert \dot b_v\Vert_2 \Vert f_v\Vert_2 \cos(\tilde \theta_v)$ and rearranging. % [main:761]
\delta W_L(0)=- \eta_L(0) \cdot b_L(0) g_{L-1}^\top(0). % [main:785]
m \Vert z_{L-1}(1)\Vert_\RMS = \Theta(\sqrt{L}) &&\Leftrightarrow && \eta_L(0) =\Theta\Big(\frac{\sqrt{L}}{m\Vert b_L(0)\Vert_2^2}\Big). % [main:797]
Prop.~\ref{prop:scale-invariance} shows that in fact only the product $\sigma_{1}\cdot \sigma_{h}^{L-2}\cdot \sigma_L$ is a relevant degree of freedom of scale. We can thus fix (arbitrarily) $\sigma_1=1/\sqrt{d}$ and $\sigma_\hid=2/\sqrt{m}$ so that (SP) is satisfied; we then have $\Vert b_v\Vert_2\Vert f_v\Vert_2 = \Theta(m\sigma_L)$ for $v\in [1\: L-1]$. Desideratum (RFL) requires % [main:802]
```
