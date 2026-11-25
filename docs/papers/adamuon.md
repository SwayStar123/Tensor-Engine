# AdaMuon: Adaptive Muon Optimizer
arXiv 2507.11005v3 · Chongjie Si, Debing Zhang, Wei Shen (Shanghai Jiao Tong University; Xiaohongshu) [main:49-51] · source: references/papers/adamuon/main.tex, which `\input`s `sec/0.abstract` ... `sec/6.conclusion` ([main:73-85]) and `sec/appendix` ([main:93]); `main.bbl` / `iclr2025_conference.bib` are the bibliography

Anchor convention: `[N:L]` = `[tex: sec/<file>:L]` relative to `references/papers/adamuon/`, with N one of `0`=sec/0.abstract.tex, `1`=sec/1.intro.tex, `2`=sec/2.related.tex (Section "Preliminary"), `3`=sec/3.method.tex, `4`=sec/4.experiment.tex, `5`=sec/5.further.tex, `6`=sec/6.conclusion.tex, `A`=sec/appendix.tex, `main`=main.tex. Paper labels are given as `label`. Lines starting with `%` are commented out and not transcribed. The algorithm box (`alg:adamuon`) is in sec/1.intro.tex, not in the method section.

## 1. Scope and setting

- Optimizer paper: Muon with (1) an element-wise second-moment estimator on the orthogonalised update, (2) a sign pre-map on the momentum before orthogonalisation, (3) RMS-aligned rescaling to Adam's update RMS $\approx0.2$ "allowing direct reuse of existing learning rate schedules without extra tuning" [0:2-5].
- Muon (hence AdaMuon) is for 2D weights; "Muon operates only on matrices and applies a separate Adam optimizer for the remaining parameters", and "we set the learning rates of both optimizers to be the same" [4:10]. One-dimensional parameters (biases) use Adam [2:34]. The TeX does not say whether embeddings / the output head are in the Adam group.
- Scales: GPT-2 Small 125M, Medium 355M, Large 770M, XL 1.5B (OpenWebText, 49.2B tokens, 100K steps); Qwen2.5 1.5B (100B tokens) and 7B (235B tokens); DeepSeek-V3-style MoE 1.3B total / 0.11B active [4:17, 4:30-31, A:373].
- Theory: smooth non-convex convergence analysis under a stated alignment assumption (Appendix `sec:convergence`) and a characterisation of the sign map (Theorem `theorem f`). No width / depth / batch scaling rule; the only transfer-like claim is reuse of Muon's / AdamW's lr and $\beta$ (Section 7).

## 2. Notation and definitions

- $\mathbf W_t\in\mathbb R^{n\times m}$ weights [2:6], $\mathbf G_t$ gradient, $\mathbf M_t$ first momentum, $\mathbf V_t$ second momentum, $\beta$ momentum, $\eta$ lr, $\lambda$ weight decay, $T$ Newton-Schulz steps, $\varepsilon$ "small constant" [1:30]. $\mathbf M_0=\mathbf V_0=\mathbf 0$ [1:33]. $\odot$ Hadamard product, $\oslash$ element-wise division, $\mathbf 1$ the all-ones matrix [3:23, 3:31].
- Muon (Eq. `eq muon`) [2:7-14]: $\mathbf M_t=\beta\mathbf M_{t-1}+\mathbf G_t$, $\mathbf O_t=\text{Newton-Schulz}(\mathbf M_t,T)$, $\mathbf W_{t+1}=\mathbf W_t-\eta\mathbf O_t$. $\mathbf O_t=\mathbf U\mathbf V^{\mathsf T}$ for $\mathbf M_t=\mathbf U\mathbf S\mathbf V^{\mathsf T}$ [2:16]; $=(\mathbf M_t\mathbf M_t^{\mathsf T})^{-1/2}\mathbf M_t=\mathbf M_t(\mathbf M_t^{\mathsf T}\mathbf M_t)^{-1/2}$ [2:53].
- Newton-Schulz: $\mathbf X_0=\mathbf M_t/\|\mathbf M_t\|_F$, $\mathbf X_k=a\mathbf X_{k-1}+b(\mathbf X_{k-1}\mathbf X_{k-1}^{\mathsf T})\mathbf X_{k-1}+c(\mathbf X_{k-1}\mathbf X_{k-1}^{\mathsf T})^2\mathbf X_{k-1}$, output $\mathbf X_T$ [2:20-25]. "Convergence requires tuning $a,b,c$ so that $f(x)=ax+bx^3+cx^5$ has a fixed point close to 1" [2:26].
- Kimi-variant Muon (Eq. `eq: kimi muon`) [2:36-41]: $\gamma=0.2\sqrt{\max(m,n)}$, $\mathbf W_{t+1}=\mathbf W_t-\eta(\gamma\mathbf O_t+\lambda\mathbf W_t)$.
- $\mathrm{polar}(\cdot)=g(\cdot)$, scale-invariant: $g(c\mathbf M)=g(\mathbf M)$ for $c>0$ [3:46-48]; $f$ an element-wise map applied to $\mathbf M_t$ before $g$ [3:44-50].

## 3. Assumptions

- Assumption `asm:smooth` ($L$-smooth) [A:94-98]; `asm:stoch` (unbiased stochastic gradient, $\mathbb E[\widehat G_t\mid W_t]=G_t$) [A:100-103]; `asm:alignment` (Directional alignment after normalisation): "There exists $\alpha\in(0,1]$ such that, for all $t$, $\langle G_t,\widehat O_t\rangle\ge\alpha\|G_t\|_F$" [A:105-109], described as "a positive cosine between the AdaMuon step direction and the true gradient", accounting for the sign map, the polar factor and the element-wise normalisation; "the Newton-Schulz approximation error can be absorbed into a slightly smaller $\alpha$" [A:112-114]. Optional stronger: $\langle G_t,\widehat O_t\rangle\ge\kappa\|G_t\|_F^2$ [A:322-325]. PL (`asm:pl`): $\tfrac12\|G_t\|_F^2\ge\mu(\mathcal L(W_t)-\mathcal L_\star)$ [A:234-236].
- Convergence analysis sets $\lambda=0$ [A:67], uses $O_t=\mathrm{polar}(\mathrm{Sign}(M_t))$ (exact polar) with $r=\min\{m,n\}$, $\|O_t\|_2=1$, $\|O_t\|_F^2=r$ [A:75-77, A:92], and $c_{\mathrm{rms}}=0.2$ ("any fixed positive constant works") [A:88].
- Heuristic assumption behind the sign map: "gradients are unstable and may undergo large fluctuations" early, so $\mathbf M_t$, hence $\mathbf O_t$, fluctuate element-wise [3:38-41].

## 4. Rules / parameterization tables

**Algorithm `alg:adamuon`** [1:26-44]. Input: 2D weights $\mathbf W_0\in\mathbb R^{n\times m}$, loss $\mathcal L$, $\eta$, $\lambda$, momentum $\beta$, NS steps $T$, $\varepsilon$ [1:30].

| step | rule | anchor |
|---|---|---|
| init | $\mathbf M_0\leftarrow\mathbf 0$, $\mathbf V_0\leftarrow\mathbf 0$ | [1:33] |
| grad | $\mathbf G_t=\nabla_{\mathbf W_t}\mathcal L(\mathbf W_t)$ | [1:35] |
| first momentum | $\mathbf M_t=\beta\mathbf M_{t-1}+\mathbf G_t$ (non-EMA) | [1:36] |
| direction | $\mathbf O_t=\text{Newton-Schulz}(\mathrm{Sign}(\mathbf M_t),T)$ | [1:37] |
| second momentum | $\mathbf V_t=\beta\mathbf V_{t-1}+(1-\beta)\mathbf O_t\odot\mathbf O_t$ (element-wise EMA of the orthogonalised update) | [1:38] |
| normalise | $\hat{\mathbf O}_t=\mathbf O_t\oslash(\sqrt{\mathbf V_t}+\varepsilon\cdot\mathbf 1)$ | [1:39] |
| RMS-align | $\gamma_t=0.2\sqrt{mn}/\|\hat{\mathbf O}_t\|_F$ | [1:40] |
| update | $\mathbf W_{t+1}=\mathbf W_t-\eta(\gamma_t\hat{\mathbf O}_t+\lambda\mathbf W_t)$ | [1:41] |

Method text. Second moment is accumulated on $\mathbf O_t$, "rather than on the raw gradient $\mathbf G_t$ or the momentum buffer $\mathbf M_t$" [3:11]; "The coefficient $\beta$ is inherited directly from Muon's momentum parameter, ensuring that AdaMuon does not introduce any additional hyper-parameters" [3:25]; $\varepsilon$ "is a small positive constant added to prevent the denominator from being 0" [3:31]. Sign map: $\mathbf O_t=g(f(\mathbf M_t))$, $f(x)=\mathrm{sign}(x)$ [3:45-47, 3:70]. RMS alignment: $\gamma_t=0.2/\mathrm{RMS}(\widehat{\mathbf O}_t)=0.2\sqrt{mn}/\|\widehat{\mathbf O}_t\|_F$, "to match Adam's empirical RMS value of $\approx0.2$" (citing Liu et al.) [3:78-81]; $\mathbf W_{t+1}=\mathbf W_t-\eta(\gamma_t\widehat{\mathbf O}_t+\lambda\mathbf W_t)$ [3:84]. No bias correction of $\mathbf V_t$ or $\mathbf M_t$ (justified in Appendix `sec adamuon`, Section 6) [A:25, A:54].

**Defaults and experimental hyperparameters:**

| Item | Value | Anchor |
|---|---|---|
| NS coefficients, steps | $a=3.4445$, $b=-4.7750$, $c=2.0315$, $T=5$ ("Following Jordan") | [2:27] |
| $\beta$ (Muon, AdaMuon) | 0.95; AdamW $(\beta_1,\beta_2)=(0.9,0.95)$ | [4:11] |
| $\varepsilon$ (AdaMuon) | $10^{-8}$ | [4:11] |
| weight decay $\lambda$ | 0.1 for all three optimizers | [4:12] |
| lr shared by Muon / AdamW | "we set the learning rates of both optimizers to be the same" (Muon + its Adam for the remaining parameters) | [4:10] |
| GPT-2 lr | $6\times10^{-4}$ and $1\times10^{-3}$ (Table `tab:accelerate`) | [4:60, 4:69] |
| GPT-2 schedule | 2K warmup steps, then constant (warmup-stable, no decay) | [4:19, 4:30] |
| GPT-2 batch | effective 60 sequences, context 1024 | [4:30, 4:36] |
| Qwen2.5-1.5B | lr $6\times10^{-4}$, 100B tokens, 8.4B warmup tokens, context 8196, gbs 512 | [4:31-32, 4:38] |
| Qwen2.5-7B | 235B tokens, 16.8B warmup tokens, gbs 1024; lr not stated ("All the other hyper-parameters follow the respective official configurations") | [4:31-33, 4:38] |
| DSv3-style MoE | lr $4.2\times10^{-4}$, batch 1024, sequence 8192, 16.8B warmup tokens, 300B tokens | [A:375-377] |
| Muon baseline | "specifically the Kimi-variant" | [4:9] |
| Shampoo, Lion baselines | authors' recommended defaults, no tuning | [A:397] |
| $\beta$ sensitivity | $\beta$ is "the first- and second-momentum coefficient"; "AdaMuon can directly reuse Muon's default $\beta$ (0.95)" | [5:88-90] |

Vectors, embeddings, head: not specified beyond the Adam-for-the-rest statements above [2:34, 4:10]. Width / depth / batch / duration scaling of lr, $\varepsilon$, $\beta$ or $\lambda$: none stated.

## 5. Theorems, lemmas, propositions, corollaries

**Theorem `theorem f`** (Characterization of admissible element-wise transformations) [3:52-66]: $f:\mathbb R\to\mathbb R$ applied element-wise to $\mathbf M_t$ before $g=\mathrm{polar}$. Suppose (1) scale invariance $f(cx)=f(x)$, $c>0$; (2) sign consistency $\mathrm{sign}(f(x))=\mathrm{sign}(x)$ for $x\ne0$; (3) odd symmetry $f(-x)=-f(x)$; (4) bounded range $|f(x)|\le C<\infty$. Then $f(x)=c\cdot\mathrm{sign}(x)$, $c>0$; "since $g$ is globally scale-invariant, the multiplicative constant $c$ is immaterial, and the unique canonical choice is $f(x)=\mathrm{sign}(x)$". Proof [A:12-18]: (2),(3) give $f=h(|x|)\mathrm{sign}(x)$; (1) gives $h(c|x|)=h(|x|)$ so $h\equiv\kappa$ on $(0,\infty)$; (4) makes $\kappa$ finite.

**Lemma `lem:precon`** (Preconditioner bounds) [A:117-136]: entrywise $0\le(V_t)_{ij}\le1$, hence $\varepsilon\le\sqrt{V_{t,ij}}+\varepsilon\le1+\varepsilon$, $\|\widehat O_t\|_F\le\sqrt r/\varepsilon$, and $\gamma_t\ge c_{\mathrm{rms}}\sqrt{mn/r}\,\varepsilon=:\underline\gamma$. Proof [A:139-142]: $O_t\odot O_t\in[0,1]^{n\times m}$, $V_0=0$, induction.

**Lemma `lem:rms`** [A:145-148]: $\|\gamma_t\widehat O_t\|_F=c_{\mathrm{rms}}\sqrt{mn}$ for all $t$ (immediate from the definition).

**Proposition `prop:onestep`** [A:155-175]: under smoothness, $\mathcal L(W_{t+1})\le\mathcal L(W_t)-\eta_t\gamma_t\langle G_t,\widehat O_t\rangle+\frac L2\eta_t^2\|\gamma_t\widehat O_t\|_F^2$; with alignment, $\mathcal L(W_t)-\mathcal L(W_{t+1})\ge\alpha\underline\gamma\eta_t\|G_t\|_F-\frac L2c_{\mathrm{rms}}^2mn\,\eta_t^2$ (Eq. `eq:master`).

**Theorem `thm:nonconvex-diminish`** ($\eta_t=\eta_0/\sqrt t$) [A:201-214]: $\min_{1\le t\le T}\mathbb E\|\nabla\mathcal L(W_t)\|_F\le\frac{\Delta_0}{\alpha\underline\gamma\sum\eta_t}+\frac{K\sum\eta_t^2}{\alpha\underline\gamma\sum\eta_t}=O(\log T/\sqrt T)$, $K=\frac L2c_{\mathrm{rms}}^2mn$ [A:199].

**Theorem `thm:nonconvex-const`** ($\eta_t\equiv\eta$) [A:216-228]: $\frac1T\sum_t\mathbb E\|\nabla\mathcal L(W_t)\|_F\le\frac{\Delta_0}{\alpha\underline\gamma T\eta}+\frac{K}{\alpha\underline\gamma}\eta\to\frac K{\alpha\underline\gamma}\eta$.

**PL results.** Recursion $x_{t+1}\le x_t-a\sqrt{x_t}+b$, $a=\alpha\underline\gamma\eta\sqrt{2\mu}$, $b=K\eta^2$ [A:248-255]; Lemma `lem: limit superior bound`: $\limsup x_t\le(b/a)^2$ [A:257-262]; hence $\limsup\mathbb E[\mathcal L(W_t)-\mathcal L_\star]\le\frac{K^2}{2\mu\alpha^2\underline\gamma^2}\eta^2$, "AdaMuon converges to an $O(\eta^2)$ neighborhood" [A:281-285]; hitting time $\mathcal O(1/(\delta\eta^2))$ [A:304-316]. Under the stronger alignment (Eq. `eq:strong-align`) and $\eta\le\eta_{\max}=1/(2\mu\kappa\underline\gamma)$: $\mathbb E[\mathcal L(W_{t+1})-\mathcal L_\star]\le(1-\rho)\mathbb E[\mathcal L(W_t)-\mathcal L_\star]+K\eta^2$, $\rho=2\kappa\underline\gamma\mu\eta$, giving $(1-\rho)^t(\mathcal L(W_1)-\mathcal L_\star)+\frac K\rho\eta^2$ and "linear convergence to an $\mathcal O(\eta^2)$ neighborhood" [A:322-349].

## 6. Derivation logic / heuristics

1. Muon's polar factor encodes row-column second-order interactions (Shampoo-like) but not element-wise variance; "Applying a uniform update magnitude... risks overshooting in noisy coordinates and under-updating informative but low-variance ones" [2:51-60].
2. Two design challenges: which quantity to accumulate ($\mathbf G_t$, $\mathbf M_t$ or $\mathbf O_t$), and getting an Adam-like normalisation when $\mathbf M_t$ fluctuates early and mid training [2:66-74]. Choice: $\mathbf O_t$, because $\mathbf G_t$ carries "ill-conditioned scaling and directional noise", $\mathbf M_t$ is element-wise unstable, and the update direction is derived from $\mathbf O_t$ [3:11-16].
3. Sign pre-map: $g$ is globally scale-invariant but does not stabilise element-wise fluctuation; $f$ is to "preserve coordinate-level orientation while mitigating volatility" [3:48-50]; conditions (1)-(4) force $f=\mathrm{sign}$ [3:52-72].
4. RMS alignment to Adam's $\approx0.2$ so Muon-type updates share Adam's lr [3:78].
5. Omitting bias correction (Appendix `sec adamuon`) [A:22-59]: if $\mathbf V_t\approx c\cdot\mathbf V_t^{\text{original}}$ then $\widehat{\mathbf O}_t\propto1/\sqrt c$ and $\gamma\propto\sqrt c$, "the scaling factor $\gamma$ cancels the bias exactly" [A:46-51]; the first momentum's bias is removed by $\mathrm{polar}(c\mathbf M_t)=\mathrm{polar}(\mathbf M_t)$ [A:54-59].
6. Convergence: one-step descent from smoothness, step norm fixed at $c_{\mathrm{rms}}\sqrt{mn}$ by RMS alignment, progress from the alignment assumption with the lower bound $\underline\gamma\propto\varepsilon$ on $\gamma_t$ [A:117-185].

## 7. Empirical claims

- Abstract [0:6] / intro [1:17]: "improve training efficiency by more than 40% compared to Adam in large-scale scenarios"; conclusion [6:5]: "up to 40% gains in training efficiency".
- Metric [4:97-101]: tokens needed to reach the loss Adam reaches after $a$ tokens; improvement $(a-b)/a$.
- **Table `tab:accelerate`** (GPT-2, improvement over AdamW, 49.2B-token AdamW baseline; Train / Val %, per size Small, Medium, Large, XL) [4:46-81]:

| lr | optimizer | Small | Medium | Large | XL | anchor |
|---|---|---|---|---|---|---|
| $6\times10^{-4}$ | Muon | 25.46 / 21.57 | 22.10 / 23.34 | 28.56 / 24.71 | 27.32 / 28.24 | [4:60] |
| $6\times10^{-4}$ | AdaMuon | 34.25 / 33.73 | 30.63 / 31.96 | 37.33 / 31.34 | 35.82 / 31.04 | [4:62] |
| $1\times10^{-3}$ | Muon | 27.65 / 25.46 | 34.11 / 35.26 | 42.14 / 35.87 | 49.60 / 43.72 | [4:69] |
| $1\times10^{-3}$ | AdaMuon | 37.33 / 38.81 | 40.07 / 39.84 | 48.32 / 42.22 | 51.76 / 46.36 | [4:71] |

  Claims: AdaMuon highest "regardless of model size or learning rate"; for XL at $10^{-3}$ "AdamW exhibits unstable training with multiple loss spikes, whereas Muon and AdaMuon remain stable" [4:122-123].
- Qwen2.5 (Figure `fig:qwen`): AdaMuon "shortens the wall-clock time needed to reach the same loss by 30.8% compared to Adam and by 2.9% compared to Muon" [4:140]. Table `tab:qwen eval` (15 benchmarks, after 100B tokens [4:141]; average over benchmarks) [4:146-209]: 1.5B AdamW 29.76, Muon 31.60, AdaMuon 32.64 [4:187-193]; 7B AdamW 33.61, Muon 36.17, AdaMuon 37.38 [4:197-203]. Claim "consistently outperform... across all evaluation metrics" [4:142]; individual cells show Muon or AdamW best in several (e.g. 7B PIQA 76.52 Muon vs 72.90 AdaMuon [4:199, 4:203]).
- Ablation (GPT-2 Small, Qwen2.5-1.5B training loss, Figure `fig:ablation`) [5:16-21]: sign only beats Muon; second moment only does not (Muon better); both is best.
- Training behaviour (GPT-2 1.5B, lr $6\times10^{-4}$) [5:27-47]: gradient norm smoother than AdamW; smaller parameter norm than Muon and Adam; max attention logits settle lower than AdamW in deep layers. Claim that Muon does not raise max attention logits under standard MHA, unlike the cited MLA setting [5:58-62].
- **Sensitivity** (Table `tab:sensitivity`, GPT2-small, lr $6\times10^{-4}$, final training loss) [5:76-86]: $\beta=0.8,0.9,0.95,0.99\to2.96107,\,2.95735,\,2.95521,\,2.95487$ [5:78-81]; "low sensitivity" so "no special tuning is required" [5:89-90].
- MoE (DSv3-style, 1.3B / 0.11B active): "AdaMuon also performs well" vs AdamW (Figure `fig:dsv3`) [A:370-379]. More baselines (GPT2-Small, lr $6\times10^{-4}$): Shampoo slightly stronger than Muon, AdaMuon ahead of Shampoo and all others [A:394-400].
- Stated limitations: one extra second-moment buffer (compute and memory), minor per-step overhead from NS and the variance EMA [6:11-14].
- No lr sweep (two lrs for GPT-2, one for Qwen-1.5B) and no direct test of whether the optimal lr is shared by AdamW, Muon and AdaMuon or across model sizes; seeds are not stated.

## 8. Reference code pointers

- No repository URL in the TeX. Baseline Muon: the Kimi variant of Liu et al. [4:9]; GPT-2 from nanoGPT with RoPE replacing the learned positional embedding and a warmup-stable schedule [4:16-19].

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

- VERIFIED (internal): Appendix `sec adamuon` displays the normalised update without the square root, $\widehat{\mathbf O}_t=\mathbf O_t\oslash(\mathbf V_t+\varepsilon\mathbf 1)$ [A:38], while the algorithm and Eq. `eq second momentum` use $\sqrt{\mathbf V_t}+\varepsilon\mathbf 1$ [1:39, 3:28]. Typo: the conclusion (bias cancels, $\gamma$ rescales to a fixed RMS) holds either way; only the displayed exponents ($\widehat{\mathbf O}_t\propto1/\sqrt c$, $\gamma\propto\sqrt c$ [A:48-49]) need the square root (with [A:38] it would be $1/c$).
- VERIFIED (internal): the linear-rate result states convergence to "an $\mathcal O(\eta^2)$ neighborhood" [A:344], but its bound is $(1-\rho)^t(\cdot)+\frac K\rho\eta^2$ [A:346-348] with $\rho=2\kappa\underline\gamma\mu\eta$ [A:342], so $\frac K\rho\eta^2=\frac{K}{2\kappa\underline\gamma\mu}\eta=O(\eta)$. (The sublinear PL result [A:281-283] is $O(\eta^2)$: $(b/a)^2=\bigl(K\eta/(\alpha\underline\gamma\sqrt{2\mu})\bigr)^2$.) (audit adamuon-9a-2, arXiv 2507.11005v3)
- VERIFIED (internal): Assumption `asm:alignment` is described as "a positive cosine" [A:112] but is stated as $\langle G_t,\widehat O_t\rangle\ge\alpha\|G_t\|_F$ [A:108], with no normalisation by $\|\widehat O_t\|_F$, so it is not a cosine; a cosine bound $\langle G_t,\widehat O_t\rangle\ge\alpha\|G_t\|_F\|\widehat O_t\|_F$ would be stronger by a factor $\|\widehat O_t\|_F\ge\sqrt r/(1+\varepsilon)$ (from [A:121-122] and $\|O_t\|_F=\sqrt r$ [A:92]).
- AMBIGUITY (headline wording): the abstract-level claim is "more than 40%" [0:6, 1:17] but the conclusion says "up to 40%" [6:5]. AdaMuon's figures in Table `tab:accelerate` exceed 40% only at lr $10^{-3}$ (Medium train 40.07, Large, XL), and the table's largest figures reach 51.76% and 48.32% [4:71] (so the conclusion's "up to 40%" understates it); at $6\times10^{-4}$ the largest is 37.33 [4:62]. The 40% figures are relative to the AdamW baseline (49.2B tokens, [4:50]); the TeX does not state that baseline's lr per column, only AdamW unstable at XL with lr $10^{-3}$ [4:123].
- AMBIGUITY: the bias-correction argument treats the bias as "a constant factor $c$" [A:46]. The actual bias of the EMA is $1-\beta^t$ [A:33], uniform over entries at a given step but changing with $t$; the cancellation by $\gamma_t$ is then per-step and exact only if $\varepsilon=0$ ($\varepsilon$ is added after the scaling, [3:28]). With $\varepsilon=10^{-8}$ [4:11] and $|O_{ij}|$ of order $1/\sqrt{\max(m,n)}$ the effect is negligible, but the paper does not say so.
- AMBIGUITY: Lemma `lem:precon`'s $0\le V\le1$ uses $O_t\odot O_t\in[0,1]$ [A:139], true for an exact polar factor ($\|O_t\|_2=1$ [A:92]) but the algorithm applies Newton-Schulz with the quintic coefficients of [2:27], whose singular values land in a band around 1 rather than exactly 1 (the paper itself says "fixed point close to 1" [2:26]; the alignment discussion absorbs NS error into $\alpha$ [A:114] but the lemma does not). Also $\|O_t\|_F^2=r$ [A:92] needs $\mathrm{Sign}(M_t)$ of full rank $r$; for a rank-deficient sign matrix it is the rank $\le r$, so only the equality fails and the upper bound $\|\widehat O_t\|_F\le\sqrt r/\varepsilon$ (its only use) still holds.
- AMBIGUITY: the constant-step bound [A:222-226] scales as $K\eta/(\alpha\underline\gamma)$ with $\underline\gamma\propto\varepsilon$ [A:133], i.e. $\propto\eta/\varepsilon$; at the used $\varepsilon=10^{-8}$ [4:11] it is vacuous. The $\varepsilon$-independent step norm [A:147] is what the analysis uses, while descent is bounded through the $\varepsilon$-dependent $\underline\gamma$.
- AMBIGUITY: Theorem `theorem f` is close to a restatement of its hypotheses: condition (1) already forces $h$ constant on $(0,\infty)$ [A:14], and (4) is then automatic for real-valued $f$ ($|f|=\kappa$), so (4) is redundant [A:15]. The choice of sign over other maps rests on imposing $f(cx)=f(x)$ per coordinate [3:56]; the paper's evidence that sign helps is empirical only [5:16-21].
- AMBIGUITY: the sensitivity claim [5:89-90] rests on one run per $\beta$ at final-step loss, differences of $\le0.006$ [5:81], with no seed variance; $\beta$ is varied jointly for the first and second momentum [5:88], so it does not separate them, and the first momentum is non-EMA [1:36] while the second is an EMA [1:38] (the same $\beta$ means different time scales: sign makes the first momentum's scale irrelevant).
- Minor: $\mathbf W\in\mathbb R^{n\times m}$ [2:6, 1:30] but $\gamma_t$ is symmetric in $(m,n)$, as is $r=\min\{m,n\}$ [A:92]; the Kimi $\gamma=0.2\sqrt{\max(m,n)}$ [2:36] is a different, shape-based rescaling than AdaMuon's measured-norm $\gamma_t$ [3:80], and the intro calls both "RMS-aligned" with the same 0.2. Appendix B cites "line 8" of the algorithm [A:25], whose lines are unnumbered.

### 9b. Discrepancies with our files

- `docs/papers/precond_transfer.md:38` describes AdaMuon as "simply applies Adam on top of Muon's orthogonalized gradient" (that paper's own words), with no sign pre-map; the original has $\mathrm{Sign}(\mathbf M_t)$ before Newton-Schulz [1:37], a second moment with the same $\beta=0.95$ as the momentum and no bias correction [3:25, A:25-52], and $\varepsilon=10^{-8}$ [4:11]. The same note records the RMS alignment [L:1805 there] matching [3:80-84].
- `docs/research/preconditioned_transfer.md:35` gives AdaMuon lr $1/d_{in}$ and $\varepsilon\sqrt{1/(d_{in}d_{out})}$ (from `precond_transfer.md`, a different paper's derivation for Adam on the orthogonalised gradient, with $\epsilon$ scaled by the entry size of $O$). This paper's $\varepsilon$ is a fixed $10^{-8}$ [4:11] and its lr is shared with AdamW without any width rule [4:10]; no width scaling of either is stated here. Whether the sign pre-map [1:37] changes the entry scale analysis of `precond_transfer.md` is examined in neither file.
- `docs/research/preconditioned_transfer.md:102` lists AdaMuon among Frobenius/RMS-normalised optimizers needing low stable rank; this paper's RMS alignment normalises after the element-wise second-moment step [3:78-80], consistent.
- Engine: `update_norms.UnitRMS(by="actual", gamma=0.2)` divides by the measured RMS of the inner update: AdaMuon's $\gamma_t$ [3:80] has this form (with the inner transform being element-wise-normalised sign-Muon), whereas Moonlight's rule is `by="shape"` (`docs/papers/muon_scalable.md` [2:79-81]). The AdaMuon inner transform is `update_norms.SignOrthogonal` with `PostSecondMoment(block=SecondMoment.ENTRY, beta=None)` (`ADAMUON`); `tests/references.py` `ADAMUON_LR` records the shared lr of the matrices' optimizer and its Adam [4:10].
- The TeX never states that AdaMuon's lr equals AdamW's: [0:5, 3:78] say only that the update RMS is aligned to Adam's so that Adam's lr schedules can be reused, and [4:10] sets Muon's lr equal to its own Adam's. Not a record.
- NS constants and steps [2:27] equal the engine's (`tensor_engine/newton_schulz.py:27-28`).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Prefix `0` = `sec/0.abstract.tex`, `1` = `sec/1.intro.tex` (algorithm box), `2` = `sec/2.related.tex`, `3` = `sec/3.method.tex`, `4` = `sec/4.experiment.tex`, `A` = `sec/appendix.tex`.

`adamuon/sec/0.abstract.tex`:

```tex
In addition, AdaMuon employs an RMS-aligned rescaling strategy to match the root-mean-square update magnitude to Adam, allowing direct reuse of existing learning rate schedules without extra tuning. % [0:5]
```

`adamuon/sec/1.intro.tex`:

```tex
\STATE {\bfseries Input:} Initial 2D-weights $\mathbf{W}_0\in \mathbb{R}^{n\times m}$, loss function $\mathcal{L}$, learning rate $\eta$, weight decay $\lambda$, momentum $\beta$, Newton--Schulz steps $T$, small constant $\varepsilon$ % [1:30]
\STATE Initialize first momentum $\mathbf{M}_0 \leftarrow \mathbf{0}$, second momentum $\mathbf{V}_0 \leftarrow \mathbf{0}$ % [1:33]
\STATE Update first momentum: $\mathbf{M}_t = \beta \cdot \mathbf{M}_{t-1} + \mathbf{G}_t$ % [1:36]
\STATE Compute sign-stabilized orthogonal direction: $\mathbf{O}_t = \text{Newton--Schulz}({\rm Sign} (\mathbf{M}_t), T)$ % [1:37]
\STATE Update second momentum: $\mathbf{V}_t = \beta \cdot \mathbf{V}_{t-1} + (1 - \beta) \cdot \mathbf{O}_t \odot \mathbf{O}_t$ % [1:38]
\STATE Apply second momentum update: $\hat{\mathbf{O}}_t= \mathbf{O}_t \oslash (\sqrt{\mathbf{V_t}} + \varepsilon \cdot \mathbf{1})$. % [1:39]
\STATE RMS-aligned: $\gamma_t ={0.2\cdot \sqrt{mn}}/\|\hat{\mathbf{O}}_t\|_F $ % [1:40]
\STATE Update weights: $\mathbf{W}_{t+1} = \mathbf{W}_t - \eta (\gamma_t\hat{\mathbf{O}}_t + \lambda\mathbf{W}_t)$ % [1:41]
```

`adamuon/sec/2.related.tex`:

```tex
Following \citet{jordan2024muon}, we adopt $a = 3.4445$, $b = -4.7750$, $c = 2.0315$, and $T=5$, which accelerate convergence for small singular values while maintaining stability. % [2:27]
\mathbf{W}_{t+1} = \mathbf{W}_t - \eta \cdot (\gamma  \mathbf{O}_t+\lambda \mathbf{W}_t), % [2:39]
```

`adamuon/sec/3.method.tex`:

```tex
\mathbf{V}_t = \beta \cdot \mathbf{V}_{t-1} + (1 - \beta) \cdot \mathbf{O}_t\odot\mathbf{O}_t, % [3:21]
The coefficient $\beta$ is inherited directly from Muon’s momentum parameter, ensuring that AdaMuon does not introduce any additional hyper-parameters. % [3:25]
\widehat{\mathbf{O}}_t = {\mathbf{O}_t} \oslash({\sqrt{\mathbf{V}_t} + \varepsilon\cdot \mathbf{1}}), % [3:28]
\mathbf{O}_t = g(f(\mathbf{M}_t)), \ g(\cdot)=\mathrm{polar}(\cdot). % [3:46]
To maintain compatibility with Adam's learning rate schedules, we scale the RMS norm of AdaMuon’s update $\widehat{\mathbf{O}}_t$ (after second momentum estimation in Eq. (\ref{eq second momentum})) to match Adam's empirical RMS value of $\approx 0.2$ \citep{liu2025muon}, yielding % [3:78]
\gamma_t = \frac{0.2}{{\rm RMS}(\widehat{\mathbf{O}}_t)} = \frac{0.2\sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F}. % [3:80]
\mathbf{W}_{t+1} = \mathbf{W}_t - \eta \big(\gamma_t \widehat{\mathbf{O}}_t + \lambda \mathbf{W}_t\big), % [3:84]
```

`adamuon/sec/4.experiment.tex`:

```tex
Since Muon operates only on matrices and applies a separate Adam optimizer for the remaining parameters, we set the learning rates of both optimizers to be the same. % [4:10]
For AdamW, the first and second momentum coefficients are set to 0.9 and 0.95, respectively; Muon uses $\beta=0.95$, and AdaMuon uses $\beta=0.95$ and $\epsilon = 10^{-8}$. % [4:11]
The weight decay $\lambda$ for these optimizers are set to 0.1. % [4:12]
```

`adamuon/sec/appendix.tex`:

```tex
\widehat{\mathbf{O}}_t = {\mathbf{O}_t}\oslash({\mathbf{V}_t + \varepsilon\mathbf{1}}) % [A:38]
\tilde{\mathbf{O}}_t = \gamma\,\widehat{\mathbf{O}}_t, % [A:42]
\quad \gamma = \frac{0.2 \cdot \sqrt{mn}}{\|\widehat{\mathbf{O}}_t\|_F}, % [A:43]
```
