# Towards a Principled Muon under μP: Ensuring Spectral Conditions throughout Training
arXiv 2601.01306v2 · John Zhao · source: references/papers/muon_mup/main.tex (single content file; `hhh.sty` holds the macros, `ref.bib` the bibliography)

Anchor convention: `[main:N]` = `main.tex:N`, relative to `references/papers/muon_mup/`. Paper labels in backticks. $\|\cdot\|$ is the spectral norm, $\|\cdot\|_*$ the nuclear norm [main:95].

## 1. Scope and setting

- Optimizer: Muon under $\mu$P; proposes Muon++, which keeps the spectral condition by controlling the update only, with no spectral normalisation of the weights "for moderately large models" [main:62, main:73].
- $\mu$P as used: fixed step $t$ and fixed depth $L$, width $n\to\infty$; features, their one-step change and the one-step loss change are $\Theta_n(1)$ (`eq:mup-feature-speed-formula`) [main:108-111].
- Matrix-shaped parameters only; "Vector-like parameters, including embeddings, normalization layers, and language model heads, are typically optimized by AdamW" (said of Muon) [main:149].
- No depth, batch-size, head or expert scaling. Training duration appears only in the correlation discussion and an Adam-$\mu$P heuristic, where batch size only converts steps to tokens [main:256, main:520-526]. No experiments.

## 2. Notation and definitions

- $W\in\mathbb R^{n_\ell\times n_{\ell-1}}$ (fan-out $\times$ fan-in) [main:157]; $S:=\sqrt{n_\ell/n_{\ell-1}}$ [main:158-159].
- $\mathrm{msign}(W):=UV^\top$ for "singular value decomposition" $U,\Sigma,V^\top=\mathrm{SVD}(W)$ [main:200].
- Muon background [main:144-149]: $M_t=\mu M_t+\nabla f(X_t,\xi_t)$, $O_t=\mathrm{NewtonSchulz}(M_t)$, $X_{t+1}=X_t-\eta_tO_t$, $\mu\in(0,1)$; a Nesterov-style $\mu M_t+\nabla f$ is "usually used" in practice [main:149]. Moonlight's update rescale is cited as $0.2\sqrt{\max(m,n)}$ [main:151].
- $\rho$-correlated weight (`def:corr`): $W_{ij}\sim\mathcal N(0,\sigma^2)$, pairwise correlation $\rho$ for distinct entries [main:270-272]; represented as $\sigma(\sqrt\rho Z J+\sqrt{1-\rho}\,\Phi)$, $J=1_m1_n^\top$ (`eq:identification`) [main:273-276]; $m=n_\ell$, $n=n_{\ell-1}$ [main:271].

## 3. Assumptions

- Desideratum `con:feature-learning`: $\|h_\ell\|_2=\Theta(\sqrt{n_\ell})$, $\|\Delta h_\ell\|_2=\Theta(\sqrt{n_\ell})$, $\ell=1..L-1$ [main:119-123].
- Condition `con:spectral-scaling` ("spectral norms of $W^\ell$ and $\Delta W^\ell$"): $\|W^\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$, $\|\Delta W^\ell\|_*=\Theta(\sqrt{n_\ell/n_{\ell-1}})$, $\ell=1..L$, printed with the nuclear-norm symbol [main:126-131] (9a.1).
- Current step already has $\|W\|=S$, "by $\mu$P initialization (with high probability) or explicit normalization" [main:157-161] (9a.9).
- $\sigma_1(W)$ unique and $\eta S\le S-\sigma_2(W)$ [main:173]; the paper says the second holds "with high probability" for a "sufficiently small effective learning rate", so that `alg:tbd` suffices at moderately large width, "e.g." hidden size $\le4096$ [main:221].
- `assump:fixed-ratio`: $m/n\equiv c\in(0,1]$ [main:278-280]. `desi:spectral-corr`: $\|W\|=\Theta_{\mathbb P}(1)$ [main:282-284]. $\rho\ge0$ [main:286].

## 4. Rules / parameterization tables

### 4.1 Problem and algorithms

One-step problem (`eq:P`): $\max_{\|\Delta\|\le1}\langle G,\Delta\rangle$ s.t. $\|W-\eta S\Delta\|=S$, $G$ usually a momentum estimator, $\eta>0$ "a constant step size that does not scale with the model size" [main:162-168]. Sufficient constraints: $u_1^\top\Delta=0$, $\Delta v_1=0$ [main:174-176]; solution $\Delta=\mathrm{msign}(P_{U^\perp}GP_{V^\perp})$ [main:192-198].

**Muon++** (`alg:tbd`) [main:201-218]:

| step | operation | anchor |
|---|---|---|
| input | $W_0$, $\mu$, $\{\eta_t\}$ | [main:206] |
| init | $W_1\leftarrow W_0$ "initialized following Parametrization 1" of Yang et al. 2023 (cited, not restated), $M_0=0$ | [main:207] |
| 1 | $G_t=\nabla f_t(W_t)$ | [main:209] |
| 2 | $M_t=\mu M_{t-1}+G_t$ (no dampening, no Nesterov) | [main:210] |
| 3 | top singular pair $u_{1,t},v_{1,t}$ of the **weight** $W_t$ | [main:211] |
| 4 | $P_{U_t^\perp}=I-u_{1,t}u_{1,t}^\top$, $P_{V_t^\perp}=I-v_{1,t}v_{1,t}^\top$ | [main:212] |
| 5 | $\Delta_t=\mathrm{msign}(P_{U_t^\perp}M_tP_{V_t^\perp})$ (update normalised: unit spectral norm) | [main:213] |
| 6 | $W_{t+1}=W_t-\eta_tS\Delta_t$ (weight not renormalised; the rescale line is commented out in the TeX) | [main:214-215] |

**Muon++ with Direct Rescaling** (`alg:retraction`) [main:225-242]: the same, then $W_{t+\frac12}=W_t-\eta_tS\Delta_t$ [main:238], $W_{t+1}=S\,W_{t+\frac12}/\|W_{t+\frac12}\|$ [main:239] (weight normalised to spectral norm $S$). Offered for $n_\ell\wedge n_{\ell-1}\gg1$, where $\sigma_1\approx\sigma_2$; equivalent to `alg:tbd` if $\eta_tS\le S-\sigma_2(W_t)$ or $\|W_{t+\frac12}\|=S$; if $\|W_{t+\frac12}\|$ exceeds $\|W_t\|$ by a non-negligible margin, the rescaling may make $\|W_{t+1}-W_t\|$ smaller than $\sqrt{n_\ell/n_{\ell-1}}$ [main:244].

The SP scheme it criticises (`eq:cascade`, from Yang et al.): $\Delta=\nabla L/\|\nabla L\|$, $W_{t+\frac12}=W_t-\eta S\Delta$, $W_{t+1}=\sigma S\,W_{t+\frac12}/\|W_{t+\frac12}\|$ [main:137-141].

### 4.2 Scaling rules stated

| quantity | rule | optimizer | status | anchor |
|---|---|---|---|---|
| matrix step | $\eta_tS$ times a unit-spectral-norm direction, $S=\sqrt{n_\ell/n_{\ell-1}}$, $\eta$ width-independent | Muon++ | cited spectral condition, imposed | [main:159, main:168, main:214] |
| Moonlight update rescale (background) | $0.2\sqrt{\max(m,n)}$ | Muon | cited | [main:151] |
| weight spectral norm | $\Theta(S)$ | any | cited | [main:130] |
| update spectral norm | $\Theta(S)$ | any | cited | [main:130] |
| init | "Parametrization 1"; no std written in the algorithm | Muon++ | cited | [main:207] |
| init std (correlation heuristic for Adam) | $\mathtt{initializer\_range}/\sqrt n$, $n$ = input dimension | AdamW-$\mu$P proxy | stated | [main:522, main:524] |
| per-entry step (same heuristic) | $0.5\eta\,\mathtt{base\_width}/n$ averaged over the schedule, peak lr $\eta$ | AdamW as SignSGD, no decay | heuristic | [main:522, main:524] |
| duration at which updates dominate init | $T\ge 2\eta^{-1}\sqrt n\cdot\mathtt{initializer\_range}/\mathtt{base\_width}$; tokens: times `batch_size` | same | derived from the two rows above, assuming updates share a direction | [main:524, main:526] |
| weight decay | no rule; "not discussed"; decoupled decay gives the factor $(1-\eta_t\lambda)$ and is not necessarily redundant | - | remark | [main:346] |
| $\mu$, $\epsilon$, $\beta$s, batch, depth | no scaling rule (the algorithm has no $\epsilon$) | - | - | [main:206] |

The sufficient condition reads $\eta\le1-\sigma_2/\sigma_1$, whose right side vanishes with width for iid weights of fixed aspect ratio [main:401], so a width-independent $\eta$ [main:168] cannot meet it at large width; the paper says so and offers `alg:retraction` [main:221, main:244].

Substituting widths into $S$ (ours): input (fan-in fixed, fan-out $n$) $n^{1/2}$; hidden $n^0$; output (fan-in $n$) $n^{-1/2}$. The paper's algorithms take any $n_\ell\times n_{\ell-1}$ matrix [main:206] and do not tabulate these.

### 4.3 Correlated-weight model (init std at width $n$, $m=cn$)

Target $\|W\|=\Theta_{\mathbb P}(1)$ [main:283]. All derived; a phenomenological model, not used by `alg:tbd`.

| regime | required std | anchor |
|---|---|---|
| $\rho_n\asymp1$ | $\sigma_n\asymp n^{-1}$ (`eq:non-vanishing-corr`) | [main:294-296] |
| $n^{-1}\ll\rho_n\ll1$ | $\sigma_n\asymp n^{-1}\rho_n^{-1/2}$ (`eq:key-diff`); stable rank $\Theta_{\mathbb P}(\rho_n^{-1})$ | [main:314-318] |
| $\rho_n\lesssim n^{-1}$ | $\sigma_n\asymp n^{-1/2}$ | [main:318] |

Estimator: $\hat\rho_n=(mn\overline W^2-\hat\sigma_n^2)/((mn-1)\hat\sigma_n^2)$, $\hat\sigma_n^2$ the mean square [main:323-327]. Proposed use: the first time $\hat\rho^{(t)}>C(n^{-1/2}+m^{-1/2})$, scale $W_t$ by $\sqrt{\hat\rho^{(t-1)}/\hat\rho^{(t)}}$; or fit $\log\hat\rho_n$ against $\log n$ across widths [main:329]. Both unevaluated.

## 5. Theorems, lemmas, propositions, corollaries

- `prop:justification` [main:382-384]: if $S=\sigma_1>\sigma_2$, $\|\Delta\|=1$, $u_1^\top\Delta=0$, $\Delta v_1=0$, $|\eta S|\le\sigma_1-\sigma_2$, then $\|W-\eta S\Delta\|=S$. Proof [main:385-396]. One step only.
- Appendix claim: step $t+1$ of `alg:tbd` satisfies the constraint "if and only if" $\eta_tS\le\sigma_1(W_t)-\sigma_2(W_t)$ [main:354]; counterexample shows $\eta S<\sigma_1$ is not enough [main:356-378].
- `fact:gap-vanish` (cited): iid entries with finite fourth moment, $W=n^{-1/2}A$, $m/n=c$: $\sigma_1-\sigma_2\to0$ a.s. [main:400-402].
- `prop:F-norm-vanishing-corr`: $\rho_n\ll1\Rightarrow\|W\|_F/(\sigma_n\sqrt{mn})\to1$ a.s. [main:297-299].
- `prop:spectral-norm-vanishing-corr` [main:301-312]: $\rho_n\ll n^{-1}$: $\|W\|/(\sigma_n(\sqrt m+\sqrt n))\to1$; $\rho_n\gg n^{-1}$: $\|W\|/(\sigma_n\sqrt{mn\rho_n})\to|Z|$; $\rho_n\asymp n^{-1}$: $O_{\mathbb P}(1)$, and for $n\rho_n\to\tau$ the limit is 1 if $Z^2\tau\sqrt c\le1$, else $\sqrt{(Z^2\tau+1)(Z^2\tau c+1)}/(|Z|(1+\sqrt c)\sqrt\tau)$.
- No theorem that the conditions hold over a horizon of more than one step; the throughout-training statements are prose [main:74, main:221, main:337].
- Facts `nuclear-subdiff`, `spectral-subdiff` [main:441-454].

## 6. Derivation logic / heuristics

1. $\mu$P is data-independent, so it does not by itself keep the spectral condition over the training horizon [main:134].
2. In `eq:cascade` renormalising the weight also rescales the already normalised update [main:141].
3. Keep the top singular direction of $W$ untouched and orthogonalise in its complement: then $\sigma_1(W)$ stays $S$ while the other singular values are perturbed [main:173-198].
4. Dual alternative (`app:strong-duality`): relax to $u_1^\top\Delta v_1=0$, $\Delta=\mathrm{msign}(G+\nu u_1v_1^\top)$, $\nu$ by subgradient descent on $\|G+\nu u_1v_1^\top\|_*$ [main:408-431]. Called a proxy [main:434]; (ours) it matches the norm constraint only to first order in $\eta$.
5. Late training ($T\gtrsim\mathrm{poly}(n_\ell\wedge n_{\ell-1})$): weight entries may become dependent and activations may correlate with weights, breaking the derivation of the spectral conditions [main:256-266]; only the first is modelled [main:267].

## 7. Empirical claims

None of the paper's own: no experiments, tables or figures. Cited or asserted: hidden size $\le4096$ is moderate enough for `alg:tbd` [main:221]; rescaling in `alg:retraction` is "not likely" to trigger often after early training [main:247].

## 8. Reference code pointers

None.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. VERIFIED (line contradiction): the spectral condition is written with $\|\cdot\|_*$ [main:130], which [main:95] defines as the nuclear norm; the text calls them spectral norms [main:128] and the algorithm uses $\|\cdot\|$ [main:159]. A nuclear norm $\Theta(1)$ for square matrices would be a different, much stronger condition.
2. VERIFIED (counterexample): "provably satisfies ... throughout training" [main:74], i.e. the exact constraint of `eq:P` [main:165], does not follow. $W_1=\mathrm{diag}(1,0.2)$, $S=1$, $\eta=0.5$, constant $G=\mathrm{diag}(0,-1)$, any $\mu$: `alg:tbd` gives $W_2=\mathrm{diag}(1,0.7)$, $W_3=\mathrm{diag}(1,1.2)$, $\|W_3\|=1.2\ne S$. Since $u_1^\top\Delta=0$ and $\Delta v_1=0$, $(W_t-\eta S\Delta_t)v_1=\sigma_1u_1$: under `alg:tbd` $\|W_t\|$ never decreases, so an overshoot is permanent.
3. SUSPECTED (ambiguity): "if and only if" [main:354] holds only when read over all feasible $\Delta$. For a given $\Delta$ necessity fails: $W=\mathrm{diag}(1,0.2)$, $\Delta=\mathrm{diag}(0,1)$, $\eta=1>0.8$ gives $\mathrm{diag}(1,-0.8)$, norm $1=S$.
4. VERIFIED (counterexample): $\mathrm{msign}$ as $UV^\top$ of an SVD [main:200] is ambiguous on the always rank-deficient $PMP$ of [main:213]: for $PMP=\mathrm{diag}(0,1)$ (from $W=\mathrm{diag}(1,0.2)$) a full SVD allows $UV^\top=\mathrm{diag}(-1,1)$, giving $u_1^\top\Delta\ne0$ and $\|W-\eta S\Delta\|=1+\eta$ at $\eta=0.5$, $S=1$. The compact SVD (non-zero singular values only) is needed.
5. VERIFIED (line contradiction): the proof's threshold $|Z|c^{1/4}\tau$ [main:514-515] should be $|Z|c^{1/4}\sqrt\tau$, as in the statement's $Z^2\tau\sqrt c$ [main:310]; at $|Z|c^{1/4}\sqrt\tau=1$ the statement's two branches agree (both 1).
6. VERIFIED (recomputation): the rescaling trigger $\hat\rho>C(n^{-1/2}+m^{-1/2})$ [main:329] does not match the theory's boundary $\rho\asymp n^{-1}$ [main:314-318]: $\rho_n=n^{-3/4}$, $\sigma_n=n^{-1/2}$ gives $\|W\|\approx\sigma_n n\sqrt{c\rho_n}|Z|\asymp n^{1/8}$, unbounded, while $\rho_n$ stays below the trigger.
7. SUSPECTED: the factor $\sqrt{\hat\rho^{(t-1)}/\hat\rho^{(t)}}$ [main:329] is a one-step ratio applied "for the first time", so it does not remove growth accumulated before the trigger.
8. VERIFIED (derivation): $\hat\rho_n$ [main:325] from one matrix is not consistent for $\rho_n$. Under `eq:identification` $\overline W/\sigma\approx\sqrt\rho Z$, so for $n^{-2}\ll\rho_n\ll1$, $\hat\rho_n/\rho_n\to Z^2$, a random factor.
9. VERIFIED (distributional fact): random $\mu$P init cannot give $\|W\|=S$ exactly, as [main:159-161] says it does with high probability; it gives $\Theta(S)$. `alg:tbd` then preserves $\sigma_1(W_1)$, not $\sqrt{n_\ell/n_{\ell-1}}$.
10. SUSPECTED: the Adam heuristic calls $\mathtt{initializer\_range}$ the proxy model's init std [main:522] but uses std $\mathtt{initializer\_range}/\sqrt n$ at width $n$ [main:524], which at $n=\mathtt{base\_width}$ is not the proxy's. If the proxy std is $\mathtt{initializer\_range}$, $\mu$P gives $\mathtt{initializer\_range}\sqrt{\mathtt{base\_width}/n}$ and $T\ge2\eta^{-1}\mathtt{initializer\_range}\sqrt{n/\mathtt{base\_width}}$: same $\sqrt n$, constant $\sqrt{\mathtt{base\_width}}$ times larger. It is also stated for an "arbitrary" $W$, but input and output weights have other $\mu$P exponents (output init $n^{-1}$ under the cited Parametrization 1).
11. VERIFIED (counterexample): `def:corr` calls the entries iid while correlating them [main:271], and its "if and only if" [main:273] needs joint Gaussianity: $X$ and $sX$ with an independent random sign $s$ are both $\mathcal N(0,1)$, uncorrelated, not independent.
12. Typos: $M_t=\mu M_t+\ldots$ for $\mu M_{t-1}$ [main:146]; SVD written $U\Sigma V$ without transpose [main:149]; "if and only iff" [main:294]; "The the" [main:200]; the counterexample's "$\forall\delta>0$" needs $\delta<0.2$ for $\eta S<\sigma_1$ [main:359-371].

### 9b. Discrepancies between this paper and our files

- Nothing in `docs/`, `tests/references.py` or `tensor_engine/` cites arXiv 2601.01306 or Muon++. The same $\sqrt{n_\ell/n_{\ell-1}}$ Muon step is recorded from Scion as `MUON_SPECTRAL` (`tests/references.py:97-101`; input $n^{1/2}$, hidden $n^0$, output $n^{-1/2}$), matching the substitution in §4.2 [main:159, main:214]; Parametrization 1 is recorded as `SPECTRAL_PZN` (`tests/references.py:111-117`), which this paper cites for init [main:207] without restating.
- Engine comparison (`MUON_MUP`, `tests/test_mlp_width.py`): the step coefficient $\eta S$, $S=\sqrt{n_\ell/n_{\ell-1}}$ [main:159, main:214], is the engine's Muon lr for input, hidden and output weights ($n^{1/2},1,n^{-1/2}$). No disagreement; the 9a items concern the paper's training-time claims, on which the engine states nothing.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX.

`muon_mup/main.tex`:

```tex
Building on this insight, we introduce a variant of Muon, namely \algname{}, a modified Muon optimizer that provably satisfies the $\mup$-required spectral conditions throughout training. Our approach bridges the gap between the theoretical guarantees of $\mup$ and the practical deployment of matrix-based optimizers in LLM training. % [main:74]
\paragraph{Notation} Bold lowercase letters are reserved for vectors. Matrices are denoted by bold capital letters $\Wb, \Xb$, etc. $\dotp{\Ab}{\Bb} \coloneqq \tr(\Ab^\top \Bb)$ for any $\Ab, \Bb$ with compatible dimensions. For a matrix $\Mb $, $\|\Mb\|=\max_{\xb\ne\mathbf{0}}{\|\Mb\xb\|_2} / {\|\xb\|_2}$ denotes its spectral norm, $\|\Mb\|_F=\sqrt{\dotp{\Mb}{\Mb}}$ denotes the Frobenius norm, and $\|\Mb\|_*=\tr(\sqrt{\Mb^\top\Mb})=\max_{\|\Wb\|\le 1}\langle \Mb,\Wb\rangle$ is the nuclear norm. We use $a \wedge b$ (resp. $a \vee b$) to denote the minimum (resp. maximum) of $a$ and $b$. We use standard asymptotic notations including $o(\cdot), O(\cdot), \Omega(\cdot), \Theta(\cdot)$; and write $a_n \ll b_n$ (resp. $a_n \gg b_n$) for $a_n = o(b_n)$ (resp. $b_n = o(a_n)$), $a_n \lesssim b_n$ (resp. $a_n \gtrsim b_n$) for $a_n = O(b_n)$ (resp. $a_n = \Omega(b_n)$), and $a_n \asymp b_n$ for $a_n = \Theta(b_n)$. We put $X_n \stackrel{\mathrm{a.s.}}{\longrightarrow} X$ for random variables $X$ and $\{X_n\}_{n\geq1}$ if $\PP(X_n \to X) = 1$. % [main:95]
$\mup$~\citep{yang2021tensor} refers to scaling paradigms for weight initialization and optimizer configurations such that for any \emph{fixed} training step $t$ and \emph{fixed} model depth $L$, as the model width $n \to \infty$, $\forall \ell \in [L]$, % [main:108]
\hb_{\ell,t} = \Theta_n(1), \hb_{\ell,t+1} - \hb_{\ell,t} = \Theta_n(1), \cL_{t+1}(\hb_{L, t+1}) - \cL_{t}(\hb_{L, t}) = \Theta_n(1); % [main:110]
\|\hb_\ell\|_2=\Theta(\sqrt{n_\ell})\text{ and }\|\Delta\hb_\ell\|_2=\Theta(\sqrt{n_\ell}),\text{ at layers }\ell=1,\cdots,L-1. % [main:122]
Consider applying update $\Delta\Wb^\ell\in\mathbf{R}^{n_{\ell}\times n_{\ell-1}}$ to the weight matrix $\Wb^\ell\in\mathbf{R}^{n_{\ell}\times n_{\ell-1}}$ in $\ell$-th layer. The spectral norms of $\Wb^\ell$ and $\Delta\Wb^\ell$ should satisfy: % [main:128]
\|\Wb^\ell\|_*=\Theta \left( \sqrt{\frac{n_\ell}{n_{\ell-1}}} \right),~\|\Delta\Wb^\ell\|_*=\Theta \left(\sqrt{\frac{n_\ell}{n_{\ell-1}}} \right),~\textnormal{at layers }\ell=1,\ldots,L. % [main:130]
\mathbf{O}_t &= \text{NewtonSchulz}\left(\Mb_t\right),\\ % [main:146]
\Xb_{t+1} &= \Xb_t-\eta_t\mathbf{O}_t. % [main:147]
Here, $\Xb_t\in \RR^{m\times n}$ is the parameter matrix, and $\Mb_t$ represents the momentum matrix. The core of the update relies on the Newton-Schulz iteration \citep{bernstein2024old}, which is employed to approximate the polar factor $\Ub_t \Vb_t$, where $\Ub_t \bSigma_t \Vb_t$ is the Singular Value Decomposition (SVD) of $\Mb_t$. Moreover, instead of the original momentum $\Mb_t$, a Nesterov-style term $\mu\Mb_t+\nabla f(\Xb_{t},\bxi_{t})$ is usually used in Newton-Schulz iteration in practice. It is worth noting that Muon is designed only for matrix-shaped parameters. Vector-like parameters, including embeddings, normalization layers, and language model heads, are typically optimized by AdamW. % [main:149]
However, empirical studies \citep{yuan2024mars,semenov2025benchmarking} have reported that the original Muon formulation yields unsatisfactory performance in large-scale language modeling tasks.~\citet{liu2025muon} identified the source of this suboptimal performance as a mismatch between the update magnitudes applied to the different parameter types. To address this disparity, they proposed a variant that rescales the Muon update to match this magnitude with a factor of $0.2\sqrt{\max(m,n)}$ for the weight $\Xb_t \in \RR^{m \times n}$. And this corrected version has demonstrated strong empirical performance on several benchmarks \citep{semenov2025benchmarking,wen2025fantastic}. % [main:151]
Suppose $\Wb \in \RR^{n_{\ell} \times n_{\ell-1}}$ for the current step with a spectral norm in compliance with its spectral condition, i.e., % [main:157]
\begin{align*} % [main:158]
\norm{\Wb} = S \textcolor{red}{\coloneqq} \sqrt{n_\ell / n_{\ell-1}}, % [main:159]
which can be achieved either by $\mup$ initialization (with high probability) or explicit normalization. Then our formulation is % [main:161]
\max_{\bDelta: \norm{\bDelta} \leq 1} \dotp{\Gb}{\bDelta} \\ % [main:164]
\text{ subject to } \norm{ \Wb - \eta \cdot S\cdot\bDelta } = S, % [main:165]
where $\Gb$ is usually replaced by a momentum estimator and $\eta>0$ is a constant step size that does not scale with the model size. %\footnote{Refer to, e.g., \citet[Muon in four steps]{bernstein2025deriving} for an intuitive introduction of these multiplicative factors.} % [main:168]
For the optimization problem in~\eqref{eq:P}, suppose the top singular value $S \coloneqq \sigma_1(\Wb)$ is unique, with the corresponding left and right singular vectors $\ub_1,\vb_1$; which holds almost surely for typical random weights with finite $n_{\ell} \vee n_{\ell-1}$. When the step size $\eta$ satisfies $\eta \cdot S \leq S - \sigma_2(\Wb)$, $\bDelta$ \emph{does not disturb} the top singular direction of $\Wb$, the constraint $\norm{ \Wb - \eta\cdot S\cdot\bDelta }=S$ is satisfied automatically; which is rigorously justified in \Cref{sec:justification}. To ensure this property, it is sufficient (\Cref{prop:justification}) to have the following constraints: % [main:173]
\quad \ub_1^{\top} \bDelta = 0, \quad \bDelta \vb_1 = 0.\label{eq:no-disturb} % [main:175]
\bDelta = \Pb_{\Ub^{\perp}} \bDelta \Pb_{\Vb^{\perp}}.\label{eq:ortho-subspace} % [main:179]
\begin{equation}\label{eq:P-reduce-compact} % we only need one equation number for this block. % [main:193]
\max_{\bDelta: \norm{\bDelta} \leq 1} \dotp{\hat{\Gb}}{\bDelta}. % [main:195]
And the optimal update is $\bDelta=\hat{\Ub}\hat{\Vb}^\top$, where $\hat{\Ub}\hat{\bSigma}\hat{\Vb}^\top=\text{SVD}(\hat{\Gb})$ is the SVD decomposition of the projected gradient matrix. % [main:198]
The the analysis above yields \algname{} as shown in Algorithm~\ref{alg:tbd}, where $\mathrm{msign}(\Wb)$ for some matrix $\Wb$ with singular value decomposition of $\Ub,\bSigma,\Vb^\top=\text{SVD}(\Wb)$ is the matrix sign function defined as $\mathrm{msign}(\Wb):=\Ub\Vb^\top$~\citep{roberts1980linear,denman1976matrix}. % [main:200]
\STATE \textbf{input:} $\Wb_0\in\mathbb{R}^{n_{\ell}\times n_{\ell-1}},\mu,\{\eta_t\}_{\geq1}$ % [main:206]
\STATE Set $\Wb_1\leftarrow\Wb_0$ (initialized following \cite[Parametrization~1]{yang2023spectral}), $\Mb_0\leftarrow\mathbf{0}$ % [main:207]
\STATE Compute gradient $\Gb_t=\nabla f_t(\Wb_t)$ % [main:209]
\STATE $\Mb_t=\mu\Mb_{t-1}+\Gb_t$ % [main:210]
\STATE Compute the top left singular vector $\ub_{1,t}$ and right singular vector $\vb_{1,t}$ of $\Wb_t$ % [main:211]
\STATE $\Pb_{\Ub_t^\perp}=\Ib-\ub_{1,t}\ub_{1,t}^\top$, $\Pb_{\Vb_t^\perp}=\Ib-\vb_{1,t}\vb_{1,t}^\top$ % [main:212]
\STATE $\bDelta_t=\mathrm{msign}(\Pb_{\Ub_t^\perp}\Mb_t\Pb_{\Vb_t^\perp})$ % [main:213]
\STATE $\Wb_{t+1}=\Wb_t-\eta_t\cdot S\cdot\bDelta_t$ % [main:214]
For a sufficiently small effective learning rate $\eta$, the condition $\eta S\le S-\sigma_2(\Wb)$ can be satisfied with high probability. Therefore, \Cref{alg:tbd} is solid enough for training with moderately large width \emph{without} explicit spectral-norm normalization, e.g., $\mathtt{hidden\_size} \leq 4096$. However, for weight $\Wb$ with prohibitively large size, $S-\sigma_2(\Wb)$ may vanish to zero, which motivates some practical alleviations discussed below. % [main:221]
\STATE Set $\Wb_1\leftarrow\Wb_0$ (initialized following \cite[Parametrization~1]{yang2023spectral}), $\Mb_0\leftarrow\mathbf{0}$ % [main:231]
\STATE $\Wb_{t+\frac{1}{2}}=\Wb_t-\eta_t\cdot S\cdot\bDelta_t$ \label{line:retraction:t+1/2} % [main:238]
\STATE $\Wb_{t+1} \leftarrow S \cdot \Wb_{t+\frac{1}{2}} / \norm{\Wb_{t+\frac{1}{2}}}$ \label{line:ad-hoc-rescaling-alg2} % [main:239]
Given \Cref{fact:gap-vanish} that $\sigma_1 \approx \sigma_2$ for some ultra high-dimensional weight matrices under $\mup$ scaling, \Cref{alg:retraction} may serve as an approximate relief when $n_{\ell} \wedge n_{\ell-1} \gg 1$, leveraging a direct spectral rescaling in \Cref{line:ad-hoc-rescaling-alg2}. It is worth noting that \Cref{alg:retraction} is equivalent to \Cref{alg:tbd} if $\eta_t S\leq S - \sigma_2(\Wb_{t})$ or $\norm{\Wb_{t+1/2}} = S$ (in \Cref{line:retraction:t+1/2}), due to spectral cancelations between $\bDelta_{t}$ and $\Wb_{t}$. Even when it is the case, if $\norm{\Wb_{t+1/2}}$ dominates $\norm{\Wb_{t}}$ by a non-negligible margin, the direct rescaling in \Cref{alg:retraction} might make $\norm{\Wb_{t+1} - \Wb_{t}}$ smaller than the desired norm of $\sqrt{n_{\ell} / n_{\ell-1}}$ in the spectral condition of the neat update, which is not likely to hinder the training stability but may affect the perfectness of hyperparameter transfer. Therefore, \Cref{alg:retraction} can be served as an appropriate compromise between ideal principles and efficient implementations when the width is prohibitively large. % [main:244]
Although \Cref{fact:gap-vanish} implies that $\sigma_1 - \sigma_2$ may be small for certain $\Wb$ with a stable rank of $\Omega(n_{\ell} \wedge n_{\ell-1})$ and large enough $n_{\ell} \wedge n_{\ell-1}$, it is worth noting that around the late stage of training (e.g., for $t > T/2$), (1) many relevant weights may have smaller stable ranks compared to their initialization (and thus $\sigma_1 - \sigma_2$ becomes larger with high probability), and (2) $\eta_t$ will be super small if following practically favorable learning rate schedulers~\citep{loshchilov2016sgdr,hu2024minicpm,bergsma2025straight}. Therefore, \Cref{line:ad-hoc-rescaling-alg2} in \Cref{alg:retraction} is not likely to take place too frequently after the very first portion of the training procedure. % [main:247]
The $S$ in~\Cref{eq:P} is originally deemed to be time-independent because it is widely \textbf{believed} that the spectral condition $S = \sqrt{n_\ell / n_{\ell-1}}$ for $\Wb$ is crucial for preserving the norm of the feature vectors as well as their update scales~\citep{yang2021tensor,yang2023spectral}. However, for the \textbf{late}\footnote{See \Cref{sec:adamw+mup:cumulative} for an example of the late stage in LLM training (even with, e.g., Adam under $\mup$).} stage of training, e.g., when the number of training steps $T$ satisfies $T \gtrsim \mathrm{poly}(n_{\ell} \wedge n_{\ell-1})$, % [main:256]
To inspire future work on the refinement of spectral conditions, we initiate an effort \emph{on top of \Cref{alg:tbd}} towards a principled treatment of \ref{point:corr}. In detail, we introduce a minimalist correlation model for $\Wb$, which is promising to estimate \emph{on the fly} (i.e., during the normal training procedure) efficiently. % [main:267]
$\Wb \in \RR^{m \times n}$ is\footnote{We denote $m = n_{\ell}$ and $n = n_{\ell-1}$ in the presentation below to avoid notation clutter.} a $\rho$-correlated weight if $\{W_{i,j}\}_{(i,j) \in [m] \times [n]}\iidsim \cN(0, \sigma^2)$ and $\mathrm{corr}(W_{i,j}, W_{k,\ell}) = \rho$ for any $i\neq j$ or $k \neq \ell$. % [main:271]
Given $\rho \geq 0$, $Z \sim \cN(0, 1)$, $\bPhi \in \RR^{m\times n}$ with $\iid$ standard Gaussian entries, and $\Jb \coloneqq \one_{m}\one_{n}^\top$, we have $\sigma^{-1}\Wb \stackrel{\mathrm{d}}{=} \sqrt{\rho}Z\Jb + \sqrt{1 - \rho} \bPhi$ if and only if $\Wb$ is a $\rho$-correlated weight. Thus, we identify % [main:273]
$m/n \equiv c$, where $c \in (0, 1]$ is a constant; i.e., the ratio between the input and output dimensions of $\Wb$ is fixed. % [main:279]
For the $\rho$-correlated weight $\Wb$, $\norm{\Wb} = \Theta_{\PP}(1)$. % [main:283]
\rho_n \asymp 1 \Longrightarrow\quad \text{ \Cref{desi:spectral-corr} is satisfied if and only iff } \sigma_n \asymp n^{-1}, \label{eq:non-vanishing-corr} % [main:294]
Under \Cref{assump:fixed-ratio}, if $\rho_n \ll 1$, $ { \norm{\Wb}_{F} } / \big({ \sigma_n \sqrt{mn} }\big) \xrightarrow[n\to\infty]{\text{a.s.}} 1$. % [main:298]
\rho_n \ll n^{-1} &\Longrightarrow\quad \frac{\norm{\Wb}}{\sigma_n(\sqrt{m} + \sqrt{n})} \xrightarrow[n\to\infty]{\text{a.s.}} 1, \label{eq:spectral-ll}\\ % [main:304]
\rho_n \gg n^{-1} &\Longrightarrow\quad \frac{\norm{\Wb}}{\sigma_n\sqrt{mn\rho_n}} \xrightarrow[n\to\infty]{\text{a.s.}} |Z| = \Theta_\PP(1), \label{eq:spectral-gg}\\ % [main:305]
\rho_n \asymp n^{-1} &\Longrightarrow\quad \frac{\norm{\Wb}}{\sigma_n(\sqrt{m} + \sqrt{n})} = O_\PP(1), \label{eq:spectral-asymp-Op} % [main:306]
\frac{\norm{\Wb}}{ \sigma_n(\sqrt{m} + \sqrt{n})} \xrightarrow[n\to\infty]{\text{a.s.}} \ind{\{Z^2\tau\sqrt{c} \leq 1\}} + \ind{\{Z^2\tau\sqrt{c} > 1\}} \cdot \frac{\sqrt{(Z^2\tau + 1)(Z^2\tau c + 1)}}{|Z|\big( 1 + \sqrt{c} \big) \sqrt{\tau}} = \Theta_\PP(1). \label{eq:spectral-asymp-exact} % [main:310]
\textcolor{red}{\sigma_n \asymp n^{-1}\rho_n^{-1/2}} \label{eq:key-diff} % [main:316]
to achieve \Cref{desi:spectral-corr}; and $\mathrm{srank}(\Wb) = \Theta_\PP(\rho_n^{-1})$ in this case, which is smaller than the common $\mathrm{srank} \sim mn / (\sqrt{m} + \sqrt{n})^2$ in the $\mup$ literature. In contrast, in regimes of $\rho_n \lesssim n^{-1}$, \Cref{prop:spectral-norm-vanishing-corr} indicates that the commonly used $\sigma_n \asymp n^{-1/2}$ is necessary and sufficient for \Cref{desi:spectral-corr}. Therefore, as long as we can efficiently estimate $\rho_n$ or its scaling exponent w.r.t. $n$ on the fly, we may be able to {adapt} $\Wb$ to its current \emph{correlation status}. % [main:318]
\hat{\rho}_{n}^{\mathrm{MoM}} \leftarrow \frac{mn \overline{W}^2 - \hat{\sigma}_n^2}{(mn-1)\hat{\sigma}_n^2}, \label{eq:MoM} % [main:325]
Under the belief of $\rho_n = 1 / \poly(n)$, it is possible to fit a linear regression for $\log \hat{\rho}_n$ v.s. $\log n$ across different model widths to determine the scaling exponent of $\rho_n$. Moreover, our analysis \Cref{eq:key-diff} above suggests that it is viable to introduce a threshold $C$ such that when the estimator $\hat{\rho}_{n}^{\mathrm{MoM}, (t)}$ \Cref{eq:MoM} for the current step $t$ exceeds $C \cdot (n^{-1/2} + m^{-1/2})$ for the first time, we scale $\Wb_{t}$ by a factor of $\sqrt{\hat{\rho}_{n}^{\mathrm{MoM}, (t-1)} / \hat{\rho}_{n}^{\mathrm{MoM}, (t)}}$. % [main:329]
Our projection-based \algname{} algorithm enforces the required spectral properties of weight matrices throughout the training process in an on-the-fly manner, without imposing overly rigid structural constraints (e.g., orthogonal rows or columns~\citep{modula-docs}). Instead, it allows learned representations to be encoded through correlated features, while still satisfying \Cref{desi:spectral-corr} at each optimization step, even in the late stages of training. % [main:337]
\paragraph{Limitations.} For \algname{}, we still need explicit spectral normalization for super large-width cases in \Cref{alg:retraction}. Also, the modeling framework in \Cref{subsec:perspective-corr} for alleviating \Cref{point:corr} is far from comprehensive, and a neat and sound mitigation of \Cref{point:alignment-issue} is left as a future work. % [main:343]
It is worth noticing that our norm constraint \Cref{eq:P} never rules out the necessity of weight decay (which is not discussed in the current manuscript), namely, weight decay is not necessarily redundant even under explicit weight magnitude normalization: projected gradient methods alone will converge to stationary points if certain stationary points satisfy the norm constraints, but decoupled weight decay introduces a ``shrinkage factor'' $(1 - \eta_t \lambda)$, which may pull the model away from any stationary points during pre-training even when the momentum is already near-vanishing. % [main:346]
In this section, we demonstrate that, the next step $t+1$ of \Cref{alg:tbd} automatically satisfies the constraint in \Cref{eq:P} if and only if $\eta_t \cdot S \leq \sigma_1(\Wb_{t}) - \sigma_2(\Wb_t)$ for the current step $t$. % [main:354]
Let $\Wb \in \RR^{n_{\ell} \times n_{\ell-1}}$ have its SVD $\Ub \bSigma \Vb^\top$, where $\Ub = [\ub_1, ...]$, $\Vb = [\vb_1, ....]$, and $\bSigma = \mathrm{diag}(\sigma_1, \sigma_2, ...)$ with $S \coloneqq \sigma_1 > \sigma_2$. Suppose $\norm{ \bDelta } = 1$, $\ub_1^\top \bDelta = \zero_{n_{\ell-1}}$, $ \bDelta \vb_1 = \zero_{n_{\ell}}$ and $|\eta S| \leq \sigma_1 - \sigma_2$, then $\norm{ \Wb - \eta \cdot S \cdot\bDelta } = S$. % [main:383]
Let $\Ab = (A_{ij})_{(i,j) \in [m] \times [n]}$ be a random matrix with $\iid$ real entries such that $\EE A_{11} = 0$, $\EE A_{11}^2 = 1$, and $\EE A_{11}^4 < \infty$; suppose $m/n \equiv c$ as $n \to \infty$, i.e., $m/n$ is always a constant $c$ that does not vary with $n$; let $\Wb \coloneqq n^{-1/2}\Ab$ and $\sigma_{k} \coloneqq \sigma_k(\Wb)$ be the $k$-th singular value of $\Wb$, then as $n \to \infty$, $(\sigma_1 - \sigma_2) \stackrel{\mathrm{a.s.}}{\longrightarrow} 0$. % [main:401]
&\text{ subject to } \ub_1^\top\bDelta\vb_1=0. % [main:412]
\Cref{eq:P-relaxed} is another proxy primal problem of \Cref{eq:P}, which can also be interpreted through the aspect of subgradient approximation. In particular, the convexity of $\eta S \mapsto \norm{\Wb - \eta \cdot S \cdot\bDelta}$ implies $\norm{\Wb - \eta \cdot S \cdot \bDelta} \geq \norm{\Wb} - \eta S\dotp{\ub_1\vb_1^\top}{\bDelta}$, where we utilize $(\ub_1\vb_1^\top) \in \partial \norm{\Wb}$ following \Cref{fact:spectral-subdiff}. The induction hypothesis $\norm{\Wb} = S$ and the constraint $\norm{\Wb - \eta \cdot S \cdot \bDelta} = S$ then indicate $\ub_1^\top\bDelta \vb_1 \geq 0$; and thus \Cref{eq:P-relaxed} can be viewed as an approximate relaxation of \Cref{eq:P} under the belief that the subgradient approximation is nearly an equality (which is convincing when, e.g., $\eta$ is relatively small). % [main:434]
1, & |Z|c^{1/4}\tau \leq 1, \\ % [main:514]
\frac{\sqrt{(Z^2\tau + 1)(Z^2\tau c + 1)}}{|Z|\big( 1 + \sqrt{c} \big) \sqrt{\tau}}, & |Z|c^{1/4}\tau > 1; % [main:515]
Recall that \href{https://huggingface.co/docs/transformers/main/model_doc/nanochat#transformers.NanoChatConfig.initializer_range}{\texttt{initializer\_range}} controls the standard deviation of weight initialization (which can be, e.g., $0.02$ in certain open-source libraries) of the proxy model for AdamW under $\mup$, and $n$ is the width, i.e., the input dimension of an arbitrary two-dimensional weight $\Wb$. For Adam under $\mup$, if we ignore weight decay and approximate Adam using the vanilla SignSGD, and assume that $\{\bDelta_t\}_{t=1}^{T}$ are roughly in the same direction (or from similar distributions). Suppose $\eta / 2 \approx T^{-1}\sum_{t=1}^{T} \eta_t$ (like cosine \texttt{lr} scheduler), where $\eta$ is the peak \texttt{lr}. Under these simplifications, the cumulative neat update will dominate the initialization if the total number of updates, $T$, satisfies % [main:522]
\frac{\mathtt{initializer\_range}}{\sqrt{n}} \leq 0.5\eta \frac{\mathtt{base\_width}}{n} \cdot T \Longleftrightarrow T \geq 2\eta^{-1} \sqrt{n} \cdot \frac{\mathtt{initializer\_range}}{\mathtt{base\_width}}. % [main:524]
Therefore, the dominating token budget threshold (ignoring gradient accumulation, etc.) is roughly $\mathtt{batch\_size} \cdot 2\eta^{-1} \sqrt{n} \cdot \frac{\mathtt{initializer\_range}}{\mathtt{base\_width}}$ for Adam under $\mup$. The heuristics in this section ignores the impact of weight decay, which is itself a tricky factor in practice~\citep{fan2025robust,kosson2025weight}; and is thus left as another interesting future direction. % [main:526]
```
