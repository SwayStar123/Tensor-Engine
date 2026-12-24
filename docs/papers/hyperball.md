# Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization

arXiv 2606.16899v2 · Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, Percy Liang (Stanford, Princeton, Tsinghua) · source: references/papers/hyperball/main.tex, which `\input`s `sections/*.tex`

Anchors, relative to `references/papers/hyperball/sections/`: `[abs:N]` = `abstract.tex`, `[int:N]` = `S1_introduction.tex`, `[met:N]` = `S4_hyperball.tex`, `[exp:N]` = `S5_experiments.tex`, `[th:N]` = `S3_mechanism.tex`, `[con:N]` = `S6_conclusion.tex`. Figures are images; only captions and surrounding text are transcribed. `S2_background.tex` holds only the "Method" heading; related work and acknowledgments are not transcribed.

## Fitted vs derived, at a glance

| Item | Status |
|---|---|
| Hyperball update, $R=\|W_0\|_F$ | definition [met:6-12] |
| Equilibrium radius and angular step under decoupled weight decay | derived under isotropic i.i.d. Gaussian "gradients" and a stationarity ansatz [th:100-125, th:421-426] |
| One learning rate transfers across width and depth | heuristic (one sentence) [exp:54-55] plus sweeps [exp:70, exp:82] |
| Speedups, Track 3 steps, overtrained fit | empirical [exp:15-102] |

## 1. Scope and setting

- Hyperball is an optimizer wrapper: it fixes the Frobenius norm of a weight matrix and of its update direction [int:8, int:20-30]. Named variants: AdamH, MuonH (base Adam, Muon) [int:46]; Track 3 also reports NorMuonH and KL-SOAP-H [exp:48].
- Constrained: attention and MLP weight matrices of a pre-norm Transformer. Embeddings, normalization gains and other scalars use a standard optimizer (Adam) [met:43-44].
- Theory: why decoupled weight decay acts as an angular step controller on scale-invariant blocks [int:51-56, th:24-29].
- No width, depth, batch or duration scaling rule for $\eta$, $\lambda$ or $R$ is derived.

**Overlap with hyperp.md.** The update is the one `hyperp.md` §2 records as MuonH / AdamH (HyperP's $c_W=c_G=\|W_0\|_F$, `hyperp.md` [tex:188, tex:191]). New here: the wrapper for any base optimizer, the stationary radius / angular-step analysis (§5), the Muon sign autocorrelation $\kappa_{p,q}$, and lr sweeps over width and depth (to $L=512$). HyperP has, and this paper lacks, width and depth theorems, an empirical data-scaling law and MoE rules. `ngpt.md` differs (row / column unit norms, raw Adam step then renormalisation); `rotational_equilibrium.md` has the per-neuron version of §5's equilibrium.

## 2. Notation and definitions

- $W_t\in\mathbb R^{d_{out}\times d_{in}}$, $u_t$ base-optimizer update, $\eta_t$ learning rate, $\lambda$ weight decay, $\mathrm{Normalize}(X)=X/\|X\|_F$ [int:10, int:22-23].
- Decoupled weight decay baseline: $W_{t+1}=(1-\eta_t\lambda)W_t-\eta_t u_t$ [int:13]; $\alpha_t:=1-\eta_t\lambda$ [th:32, th:36].
- Hyperball update [met:8-12] (Eq. `eq:hyperball-update`):
  $$W_{t+1}=R\cdot\mathrm{Normalize}\big(W_t-\eta_t\,R\cdot\mathrm{Normalize}(u_t)\big).$$
  No weight-decay term. Algorithm: base step $u_t$, normalise, step of norm $\eta_tR$, project to radius $R$ [met:33-36].
- Initialisation: entries of $W_0$ with standard deviation $1/\sqrt{d_{in}}$; $R=\|W_0\|_F$, set once [met:6].
- AdamW: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^{\odot2}$, $u_t=\hat m_t/(\sqrt{\hat v_t}+\epsilon)$, bias corrected, $\epsilon$ outside the root [th:66-73].
- Muon: $M_t=\beta_1M_{t-1}+(1-\beta_1)g_t$, $u_t=s_\mu\,\mathrm{msign}(M_t)$, $\mathrm{msign}(P\Sigma Q^\top)=PQ^\top$ (exact SVD), $s_\mu=\max(1,\sqrt{d_{out}/d_{in}})$ [th:76-90]; Moonlight: $s_{moon}=0.2\sqrt{\max(d_{in},d_{out})}$ [th:91-94].
- Angular step $\eta^{ang}_t=\|\widehat W_{t+1}-\widehat W_t\|_F$, relative update $\rho_t=\|u_t\|_F/\|W_t\|_F$ [th:42, th:47].
- $p=d_{out}$, $q=d_{in}$, $r=\min(p,q)$ [th:117]; $\kappa_{p,q}(\rho)=\frac1r\mathbb E\langle\mathrm{msign}(X),\mathrm{msign}(\rho X+\sqrt{1-\rho^2}Z)\rangle$, $X,Z$ i.i.d. standard Gaussian matrices [th:157-161].
- Stable rank $\mathcal R(W)=\|W\|_F^2/\|W\|_{op}^2$ [met:60].

## 3. Assumptions

- Scale invariance of the block, $L(cW)=L(W)$ for $c>0$; many LLM matrices are "only approximately" so [th:27-29].
- Infinite history: gradients, optimizer states and (at constant $\eta$) weights run from $t=-\infty$ [th:100-111].
- Isotropic stationary gradients: $g_t\sim\mathcal N(0,\sigma^2I_{pq})$ independent over $t$ [th:115-124]; ignores anisotropy and the signal $\mathbb E[g_t]$ [th:127-129].
- AdamW's denominator replaced by $\sigma$, no bias correction: $u_t=m_t/\sigma$ [th:142-148]. Muon is the exact SVD map [th:84].
- Constant $\eta,\lambda$ with $0<\alpha=1-\eta\lambda<1$ [th:275-276].
- Expressivity argument: the matrix is a linear map after a norm with a trainable gain [th:10-20].

## 4. Rules

One optimizer rule; every other row is a statement about what is fixed. Quantities: $\eta$ = relative learning rate, $R$ = Frobenius radius.

| Axis | $R$ | $\eta$ | wd | Source |
|---|---|---|---|---|
| definition | $\|W_0\|_F$ ($\approx\sqrt{d_{out}}$ from the init; our arithmetic) | schedule $\{\eta_t\}$ | none | [met:6-12, met:32] |
| width ($d\in128..2048$, $L=4$) | as above | heuristic "approximately scale invariant"; measured drift $\approx1.4\times$ (one $\sqrt2$ grid step) | none | [exp:12, exp:55, exp:82] |
| depth ($L\in4..512$, $d=128$) | as above | same heuristic; measured drift $\approx1.4\times$ (one $\sqrt2$ grid step) | none | [exp:12, exp:55, exp:70] |
| training tokens | as above | swept per budget; no law stated | none | [exp:88] |
| batch | not studied | not studied | | |

No residual-branch multiplier, depth lr factor or embedding / gain scaling is stated.

## 5. Theorems and lemmas

The correlation, radius and angle statements are second moments of the ansatz of §3, not of a training run.

**Expressivity** (no environment) [th:11-20]: $f(h;W,\gamma)=W(\gamma\odot\mathrm{RMSNorm}(h))$ satisfies $f(h;cW,\gamma/c)=f(h;W,\gamma)$.

**Lemma `lem:update-norm`** [th:164-192], proved [th:194-240]: $\mathbb E\|u_t\|_F^2=U^2$, $\mathbb E\langle u_t,u_{t-h}\rangle=U^2c_h$ with

| | $U$ | $c_h$ ($h\ge1$) |
|---|---|---|
| idealized AdamW | $\sqrt{\frac{1-\beta_1}{1+\beta_1}}\sqrt{pq}$ | $\beta_1^h$ |
| SVD Muon | $\sqrt p$ | $\kappa_{p,q}(\beta_1^h)$ |
| Moonlight | $0.2\sqrt{pq}$ | $\kappa_{p,q}(\beta_1^h)$ |

**Kernel bound** [th:253-269]: $\kappa_{p,q}(\rho)=\sum_{k\ge1}a_k\rho^k$, $a_k\ge0$, $\sum a_k=1$, hence $0\le\kappa\le\rho$ on $[0,1]$.

**Lemma `lem:gamma-stationary`** [th:278-293]: $\gamma=\mathbb E\langle W_t,u_t\rangle/U^2=-\eta C_\alpha$, $C_\alpha=\sum_{h\ge1}\alpha^{h-1}c_h$; AdamW: $C_\alpha=\beta_1/(1-\alpha\beta_1)$ [th:322]. Proof: unroll $W_t=-\eta\sum_h\alpha^{h-1}u_{t-h}$ [th:299].

**Radius** [th:345-369]: from $S_{t+1}=\alpha^2S_t+\eta^2U^2-2\alpha\eta\gamma U^2$ ($S=\mathbb E\|W\|_F^2$),
$$R_\star=\eta U\sqrt{\frac{1+2\alpha C_\alpha}{1-\alpha^2}},\qquad R_\star^{Adam}=\eta U\sqrt{\frac{1+\alpha\beta_1}{(1-\alpha^2)(1-\alpha\beta_1)}},$$
and $R_\star=\Theta(U\sqrt{\eta/\lambda})$ (up to $\sqrt{1+2\alpha C_\alpha}$) for small $\eta\lambda$, fixed $\beta_1$ [th:369].

**Corollary `cor:cos-eq`** [th:372-395], proved [th:397-419]:
$$\cos_\star=-C_\alpha\sqrt{\tfrac{1-\alpha^2}{1+2\alpha C_\alpha}},\quad(\eta^{ang})^2=\frac{2(1-\alpha)(1-(1-\alpha)C_\alpha)}{1+2\alpha C_\alpha},\quad\eta^{ang}_{Adam}=\sqrt{\frac{2\eta\lambda(1-\beta_1)}{1+(1-\eta\lambda)\beta_1}}.$$

**Theorem `prop:etaang_stable`** [th:421-426]: under the two assumptions the weight "will converge" to $R_\star$; the angular step there is the corollary's; the base optimizer enters only through $U$ and $C_\alpha$.

**Lemma `lem:gradient-scale`** [th:470-488] (no noise assumption): scale invariance gives $\nabla L(cW)=\nabla L(W)/c$. Hence $\|\nabla L(W_t)\|_F=\|\nabla L(\widehat W_t)\|_F/R_t$ [th:493-495] and, with $R_\star\propto\sqrt{\eta/\lambda}$, $\|\nabla L\|_F\propto\sqrt{\lambda/\eta_t}$ at fixed direction [th:497].

## 6. Derivation logic / heuristics

1. Weight decay balances stochastic norm growth, so the radius forgets its start and is set by $\eta$, $\lambda$, $U$ and momentum; the angular step then depends mainly on $\eta\lambda$ [int:54-55, th:513].
2. Hyperball fixes radius and update norm directly instead [th:514].
3. Frobenius rather than spectral norm: $O(N^2)$ vs SVD $O(N^3)$; when $\mathcal R(W)=\Omega(\min(d_{in},d_{out}))$ the two "behave similarly"; a spectral variant is left open [met:54-64, con:8].
4. Transfer: with $\|W\|=R$ and unit update directions, $\eta_t$ is the relative update length, so its optimum "should therefore be approximately scale invariant" [exp:54-55]. No width or depth argument beyond this.

## 7. Empirical claims

- Setup: Qwen3-style decoder with QK-Norm; DCLM-baseline + StarCoder + ProofPile 2 (FineWeb-Edu for some runs) [exp:9]. Speedup = AdamW tokens needed for the same loss over method tokens, from an AdamW scaling law over Chinchilla ratios 1-8× [exp:11]. No seeds or error bars are stated.
- 1.2B: MuonW ≈10%, MuonH 20-30% speedup, gap grows with duration [exp:18-19]. Marin speedrun: AdamH / MuonH match ≈10% larger WD baselines [exp:21]; 8B MuonH is 0.04 below AdamW, hyperparameters chosen by hand [exp:22].
- Track 3 (steps to average val loss): AdamW 3.2790 / 5625, MuonW 3.2790 / 3325, NorMuonW 3.2789 / 3250, AdamH 3.2741 / 4875, MuonH 3.2782 / 3325, NorMuonH 3.2778 / 3250, KL-SOAP-H 3.2780 / 3125 [exp:47-48].
- Transfer: lr grid of ratio $\sqrt2$, 10B tokens per run, hybrid-norm variant with QK-Norm; drift $=\max_s\eta^\star(s)/\min_s\eta^\star(s)$ [exp:12, exp:56-57]. Depth ($d=128$, $L$ 4-512): ≈1.4× (AdamH, MuonH) vs ≈3× AdamW, ≈4× MuonW [exp:70]. Width ($L=4$, $d$ 128-2048): ≈1.4× for both Hyperball variants [exp:82].
- Overtrained 130M, 1-128B tokens: MuonH below MuonW at every budget; fit $L=L_\infty+AN^{-\alpha}$, $L_\infty=3.065$ vs 3.079 [exp:88-91].
- Theory checks on AdamW: Q/K/V norms follow the schedule and gradient norms move inversely [th:523, th:528]; $(\eta,\lambda)=(0.002,0.2)$ and $(0.004,0.1)$ give nearly equal train loss, Q/K norms about doubled [th:546]; WD starts worse and ends better than no WD [th:559-565].
- Cited, not tested here: transfer is often less sensitive to the initial weight scale than to how weight decay is scaled [th:580].

## 8. Reference code pointers

None in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors / inconsistencies

- SUSPECTED (imprecise wording): "The weight norm and update norm are held constant by construction" [int:38, int:44]. Only the pre-projection step has norm $\eta R$ [met:13]; the displacement [met:18-25] does not: $\hat u=\widehat W$ gives zero displacement. So $\eta$ is the relative update length [exp:54] only to first order and only for $\hat u\perp\widehat W$.
- VERIFIED: the interpretation says $R_\star$ and $\eta^{ang}$ "only depend on optimizer choices and hyperparameters" [th:508], but $R_\star$ is linear in $U$ [th:359], which is $\sqrt{pq}$ or $\sqrt p$ [th:171-173], and Muon's $C_\alpha$ uses $\kappa_{p,q}$ [th:329]: both depend on the shape.
- SUSPECTED: Theorem `prop:etaang_stable` says the weight "will converge" [th:423]; its $\gamma=-\eta C_\alpha$ is taken from the solution run from the infinite past [th:299], already stationary, so convergence from a given $W_0$ is not shown (momentum correlation with $W_0$ is dropped).
- SUSPECTED: the expressivity argument covers a matrix that follows a norm with a gain [th:10-20], while every attention and MLP matrix is constrained [met:43]. A pre-norm block's output projections follow attention values or a gated product, with no gain that absorbs their scale.
- SUSPECTED (overstated): the Track 3 caption says Hyperball variants "improve the matched weight decay baselines" [exp:42]; MuonH and NorMuonH take the same step counts as MuonW and NorMuonW, with losses lower by about 0.001 [exp:47-48].

Checked and correct (recomputed): the three $U$ and both moment identities; $0\le\kappa\le\rho$; $\gamma$, $R_\star$ and its Adam form; $\cos_\star$; $(\eta^{ang})^2$ and its Adam form; inverse gradient scaling; $R_\star\propto c$ under $(\eta,\lambda)\to(c\eta,\lambda/c)$.

### 9b. Discrepancies with our files

Agreements (checked):
- `tensor_engine/torch_optim.py:479-480` (normalised-step group: update rescaled to the radius) with `:458-459` (step $\eta$, retract) is Eq. `eq:hyperball-update` [met:10-11]; `:447-448` takes the radius from the norm at the first step, as [met:6].
- No decay on the sphere: `CLAUDE.md` recipe item 6, `tensor_engine/torch_optim.py:297-300`, `tensor_engine/calculus.py:3993-3997`; the paper's update has none [met:11], for the reason in [th:513-514].
- `docs/findings_log.md:9504-9511` (equilibrium $\|W\|^2$ is $K_a=(1+a\beta)/(1-a\beta)$ times the orthogonal-step value) equals $1+2\alpha C_\alpha$ [th:322, th:359] at $a=\alpha$: same result. Claim `weight_decay_equilibrium` (`tensor_engine/claims/schedules.py:380`): part (a) assumes $\langle W,u\rangle=0$, part (d) (`:402-410`) covers correlated steps, as the paper's $\gamma=-\eta C_\alpha$ [th:291] needs.
- $\eta^{ang}_{Adam}$ [th:393] tends to `rotational_equilibrium.md:68`'s $\sqrt{2\eta\lambda(1-\beta_1)/(1+\beta_1)}$ as $\eta\lambda\to0$.
- MuonH width: `tests/test_sphere.py:11-18` checks that the engine derives a width-independent relative lr for every matrix under `Sphere(MUON)`; the paper measures ≈1.4× drift, one grid step, over 16× width [exp:82] (on its hybrid-norm architecture [exp:57]).

Mismatches:
- AdamH width: `tests/test_sphere.py:31-35` (and `docs/findings_log.md` 2026-09-30 "Hypersphere optimizers") has hidden matrices under `Sphere(ADAM)` at $\eta\propto n^{-1/2}$, i.e. 4× over $d$ 128-2048; the paper reports ≈1.4× for AdamH [exp:82]. The executed update has matching units (`tensor_engine/torch_optim.py:448,458,480` vs [met:10-11]). Differing assumption: the output change is $\eta\sqrt{1+f^2n}$ with $f$ the coherent share of the unit Adam update. The engine takes $f=\Theta(1)$ (attained alignment, the premise behind $\mu$P Adam's $1/n$), giving $n^{-1/2}$; the paper's isotropic ansatz [th:118-124] has $f\lesssim n^{-1/2}$, giving $n^0$; its 1.4× needs $f\approx0.02$. Consistent with the HDiT relative exponent ≈-0.19 (`docs/findings_log.md:13179-13197`); the same CLT-vs-LLN crossover as `wd_vs_mup.md`. MuonH agrees in both.
- Shipped presets: none puts AdamH on hidden matrices under a normalised step, but `HYPERP` and `SYNTHESIS` put it on matrices without both fans growing, e.g. the head (`tensor_engine/geometry.py:37-38,43`), where the engine gives width$^0$.
- Depth: `tests/test_sphere.py:21-28` derives $\eta\propto L^{-1/2}$ for MuonH only at an imposed $L^{-1/2}$ branch scale (HyperP's depth theorem, an upper bound), 11× over $L$ 4-512; the paper reports ≈1.4× [exp:70]. At its own derived $L^{-1}$ branch (`derive_for(deep_transformer(), Sphere(MUON))`) the engine gives depth$^0$. The paper states no residual multiplier and does not define its hybrid-norm architecture [exp:57], so its branch is unknown and the comparison is ill-posed.

Resolution (independent derivation, 2026-12-24): units match; AdamH width is a differing assumption (coherent share of the update); MuonH width agrees; depth is out of scope (residual multiplier and hybrid-norm graph unstated [exp:57]; no multiplier is infeasible); 9a recomputed OK.

## Literal TeX excerpts

Verbatim lines (runs of spaces collapsed; blank and comment lines omitted), each with its anchor.

`abstract.tex`

```tex
Given a base optimizer such as Adam or Muon, Hyperball sets the Frobenius norms of weight matrices and their corresponding optimizer updates to fixed constants. % [abs:4]
Hyperball also improves learning rate transfer across widths and depths compared to decoupled weight decay. % [abs:6]
This method is motivated by prior theory showing that training with weight decay leads to an equilibrium weight norm that only depends on the training hyperparameters. Through this mechanism, the weight decay then decides the angular learning rate, i.e. how fast the direction of the weight matrix changes. % [abs:7]
```

`S1_introduction.tex`

```tex
W_{t+1} = (1-\lr_t\wdc)\,W_t - \lr_t\,u_t. % [int:13]
\[ % [int:25]
W_{t+1} % [int:26]
\;=\; % [int:27]
R\cdot % [int:28]
\Normalize{\Big(W_t - \lr_t\, R\cdot \Normalize{u_t}\Big)}. % [int:29]
\] % [int:30]
The weight norm and update norm are held constant by construction. % [int:38]
This keeps the norm of the weights and updates constant, so the optimizer navigates primarily through weight directions. % [int:44]
```

`S4_hyperball.tex`

```tex
For each constrained matrix $W_0 \in \R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, we initialize entries with standard deviation $1/\sqrt{d_{\mathrm{in}}}$ and set the radius once as $R=\norm{W_0}_\F$. % [met:6]
\begin{equation} % [met:8]
\label{eq:hyperball-update} % [met:9]
W_{t+1} \;=\; R \cdot % [met:10]
\Normalize{\Big(W_t - \lr_t\, R \cdot \Normalize{u_t}\Big)}. % [met:11]
\end{equation} % [met:12]
Thus Hyperball takes an unconstrained optimizer step with norm $\lr_t R$, followed by radial renormalization to radius $R$ (\cref{alg:hyperball}, \cref{fig:hyperball-schematic}). % [met:13]
We apply Hyperball to attention and MLP weight matrices in a prenorm Transformer~\citep{vaswani2017attention,xiong2020layer}. % [met:43]
Embeddings, normalization gains, and other scalar parameters are updated with a standard optimizer (Adam in our experiments), since for these parameters the norm can carry semantic information. % [met:44]
```

`S3_mechanism.tex`

```tex
g_t\sim\mathcal N(0,\sigma^2 I_d), % [th:121]
\sqrt{\dfrac{1-\beta_1}{1+\beta_1}}\,\sqrt{pq} & \text{(idealized AdamW)},\\[0.7em] % [th:171]
\sqrt{p} & \text{(SVD Muon)},\\[0.25em] % [th:172]
0.2\sqrt{pq} & \text{(Moonlight scaled SVD Muon)}, % [th:173]
0\le\kappa_{p,q}(\rho)\le\rho. % [th:268]
\frac{\beta_1}{1-\alpha\beta_1}. % [th:322]
\lr U\sqrt{\frac{1+2\alpha C_\alpha}{1-\alpha^2}}. % [th:359]
\lr U\sqrt{\frac{1+\alpha\beta_1}{(1-\alpha^2)(1-\alpha\beta_1)}}. % [th:366]
In all cases, when $\lr\wdc$ is small and $\beta_1$ is fixed, $R_\star=\Theta(U\sqrt{\lr/\wdc})$ up to the autocorrelation factor $\sqrt{1+2\alpha C_\alpha}$. % [th:369]
(\etaang)^2 % [th:382]
\frac{2(1-\alpha)\bigl(1-(1-\alpha)C_\alpha\bigr)}{1+2\alpha C_\alpha}. % [th:384]
\sqrt{\frac{2\lr\wdc(1-\beta_1)}{1+(1-\lr\wdc)\beta_1}}. % [th:393]
Under \cref{ass:infinite-history,ass:noise} and constant hyperparameter training with $\alpha=1-\lr\wdc$, the weight in the decoupled weight decay update \eqref{eq:wd-update} will converge to the equilibrium radius \eqref{eq:Rstar}. % [th:423]
\item \Cref{lem:gamma-stationary,prop:etaang_stable} show that (1) weight converges to an equilibrium radius $R_\star$ and (2) the angular learning rate converge to a constant $\etaang$ and both constant only depend on optimizer choices and hyperparameters. % [th:508]
This is the mechanism that Hyperball makes explicit: instead of letting weight decay indirectly determine both the matrix norm and the relative update length, Hyperball fixes the norm and the normalized update length directly. % [th:514]
```

`S5_experiments.tex`

```tex
For learning rate transfer, we sweep a multiplicative grid (ratio $\sqrt{2}$) at each scale $s$, define $\lr^\star(s) := \arg\min_{\lr_k}\ \mathrm{ValLoss}(s, \lr_k; T)$, and report $\mathrm{Drift} := \max_s \lr^\star(s) \,/\, \min_s \lr^\star(s)$. % [exp:12]
MuonH instead sustains $20$--$30\%$ speedup, and the gap \emph{grows} with training duration (\cref{fig:speedup-1p2b}). % [exp:19]
Hyperball variants improve the matched weight decay baselines in this comparison, and KL-SOAP-H, which denotes KL-SOAP~\citep{lin2026klshampoo} combined with Hyperball, reaches average validation loss $3.2780$ in $3125$ steps. % [exp:42]
On the public modded-nanogpt Track~3 optimization benchmark, which fixes the model and data and measures optimizer progress by step count, the corresponding WD baselines reach average validation loss $3.2790$ in $5625$ steps for the single run AdamW baseline, $3.2790$ in $3325$ steps for MuonW (tuned), and $3.2789$ in $3250$ steps for NorMuonW~\citep{li2025normuon}. % [exp:47]
AdamH reaches average validation loss $3.2741$ in $4875$ steps. MuonH reaches average validation loss $3.2782$ in $3325$ steps, NorMuonH reaches average validation loss $3.2778$ in $3250$ steps, and KL-SOAP-H~\citep{lin2026klshampoo} reaches average validation loss $3.2780$ in $3125$ steps (\cref{fig:track3-optimization})~\citep{modded-nanogpt-track3}. % [exp:48]
By construction, Hyperball fixes $\norm{W_t}_\F=R$ and uses unit Frobenius update directions, so $\lr_t$ directly sets the relative update length. % [exp:54]
The optimal learning rate should therefore be approximately scale invariant. % [exp:55]
These transfer runs use a hybrid normalization architecture variant~\citep{zhuo2025hybridnorm}, with QK-Norm enabled. % [exp:57]
For depth scaling at fixed hidden dimension $d=128$ and $L \in \{4, \dots, 512\}$, the maximal drift of the optimal learning rate is $\approx 1.4\times$ for AdamH and MuonH, versus $\approx 3\times$ for AdamW and $\approx 4\times$ for MuonW even at $L=512$ (\cref{fig:depth-scaling}). % [exp:70]
For width scaling at fixed depth $L=4$ and $d \in \{128, \dots, 2048\}$, the same $\approx 1.4\times$ drift holds for both Hyperball variants (\cref{fig:width-scaling}). % [exp:82]
Fitting $L(N)=L_\infty + A N^{-\alpha}$ to the best loss curve gives $L_\infty=3.065$ for MuonH versus $3.079$ for MuonW. % [exp:91]
```
