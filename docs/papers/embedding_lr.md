# Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size
arXiv 2506.15025v1 · Soufiane Hayou, Liyuan Liu · source: references/papers/embedding_lr/main_arxiv.tex, which `\input`s `arxiv/{introduction,setup,theory,exps,discussion,add_theory,proofs,add_exps}.tex` (`add_exps` `\input`s `tables/model.tex`)

Anchor convention: `[X:N]` = line N of a file under `references/papers/embedding_lr/`: `m` = `main_arxiv.tex`; `i`, `s`, `t`, `e`, `d`, `a`, `p`, `x` = `arxiv/` `introduction.tex`, `setup.tex`, `theory.tex`, `exps.tex`, `discussion.tex`, `add_theory.tex`, `proofs.tex`, `add_exps.tex`. Commented-out text is not transcribed: a toy model [t:145-258], a gradient-descent analysis [a:1-45], two second-moment lemmas [p:360-569].

## 1. Scope and setting

- Question: the embedding learning rate under width scaling when the vocabulary is not fixed [m:105; i:8].
- Model in view: decoder-only transformer of depth $L$, width $d$, embedding $E\in\mathbb R^{m\times d}$, projection $W\in\mathbb R^{d\times m}$, vocabulary $m$, one-hot input [s:6-14].
- Model analysed: linear embedding + projection, $f(x)=x^\top EW$ [t:22-29]; square loss $(2m)^{-1}\|z-z'\|^2$; infinite-batch limit [t:31, t:46-50]; one step of SignSGD as a stand-in for Adam [t:53-61; d:7].
- Extension to transformers: an expectation via the residual stream, not proved [t:142].
- Scaling axes: width $d$, vocabulary $m$. No depth, batch or duration rule (step count "fixed" expected, "$t$ free" open [d:7]).
- Empirical: small transformers and a 1B model (§7).

## 2. Notation and definitions

- $\Theta,\mathcal O$ in $d$; for random variables in $L_2$ [s:16].
- Maximal feature learning: $\Delta_tY=Y_{t+1}-Y_t=\Theta_d(1)$ for every neuron [s:23-27]; after one step, output of token $i$ changes by $-\delta^i_W-\delta^i_E+\delta^i_{W,E}$, and one wants $\delta^i_W,\delta^i_E=\Theta_d(1)$ element-wise [t:63-69]:
  $\delta^i_W=\eta_W E_{i,0}\,\mathcal S(E_0^\top D_\alpha(E_0W_0-Z))$, $\delta^i_E=\eta_E\,\mathcal S((E_{i,0}W_0-Z)W_0^\top)W_0$ [t:65-66].
- $\mathcal S$: element-wise sign [t:56, t:61].
- $\alpha_i$: probability of token $i$, $\sum_i\alpha_i=1$; $D_\alpha=\mathrm{Diag}(\alpha)$ [t:36-40, t:51].
- $\bar\delta^i=(m^{-1}\mathbb E\|\delta^i\|^2)^{1/2}$; $\bar\alpha^2=m^{-1}\sum_k\alpha_k^2$ [t:78-80].
- Updates: $E_{t+1}=E_t-\eta_E\,\mathcal S(D_\alpha(E_tW_t-Z)W_t^\top)$, $W_{t+1}=W_t-\eta_W\,\mathcal S(E_t^\top D_\alpha(E_tW_t-Z))$ [t:58-59].

## 3. Assumptions

- $W\sim\mathcal N(0,\sigma_W^2)$, $E\sim\mathcal N(0,\sigma_E^2)$ iid [t:77].
- `assumption:random_signal_at_initialization`: $(EW-Z)_{ij}\sim\mathcal N(0,1)$ iid [p:7-10]. The proofs further take the error independent of the matrix it is contracted with: $v\perp W$ [p:46], $M=D_\alpha(EW-Z)\perp E$ [p:211-212].
- `assump:zipflaw` ("Zipf-Mandelbrot"): tokens ranked by frequency, $\alpha_i\propto i^{-a_m}$, $a_m>0$ [t:105-107]; "usually close to 1" [t:108]. The lemma and LV theorem take $a_m\in[\underline a,\bar a]$ with $\underline a,\bar a>1/2$ [t:110, t:123].
- Batch $\gg$ sequence length, so every token's gradient is weighted by $\alpha_i$ [t:16-19]; then $N\to\infty$ [t:46].

## 4. Rules

`tab:mup` (Adam) [s:28-38] is the $\mu$P rows below.
`tab:params`, "initialization variance and learning rate (Adam)" [e:4-22]:

| Param | HP | Embedding | Output | Hidden | anchor |
|---|---|---|---|---|---|
| SP | init var | $1$ | $d^{-1}$ | $d^{-1}$ | [e:10] |
| SP | LR | $\eta$ | $\eta$ | $\eta$ | [e:12] |
| $\mu$P | init var | $1$ | $d^{-2}$ | $d^{-1}$ | [e:13; s:34] |
| $\mu$P | LR | $\eta$ | $\eta d^{-1}$ | $\eta d^{-1}$ | [e:15; s:35] |
| LVP (ours) | init var | $d^{-1}$ | $d^{-1}$ | $d^{-1}$ | [e:16] |
| LVP (ours) | LR | $\eta d^{-1/2}$ | $\eta d^{-1}$ | $\eta d^{-1}$ | [e:18] |

- "$\sqrt d$-rule": for $m\gg d$ set $\eta_E/\eta_W=\sqrt d$; $\eta_W$ is the hidden and projection LR [e:2].
- General form: $\eta_E/\eta_W=\Theta(\tfrac{\sigma_E}{\sigma_W}\sqrt d)$, $=\Theta(\sqrt d)$ at $\sigma_W=\sigma_E=d^{-1/2}$, which was chosen empirically [t:131]; $\mu$P's ratio is $\Theta(d)$ [t:131; i:14].
- Not specified: Adam $\epsilon$, betas, weight decay, biases/norms, attention, depth, batch, duration, any $m$-dependence of a rate (none appears in `tab:params`).

## 5. Theorems

**`thm:signsgd_asymptotics`** [t:74-87; p:12-25], under §3's init and random-signal assumptions, all $i\in[m]$:
$$\bar\delta^i_E=\Theta_{m,d}\Big(\eta_E\sigma_W\sqrt{d+\tfrac{2d(d-1)}{\pi m}}\Big),\qquad\bar\delta^i_W=\Theta_{m,d}\Big(\eta_W\sigma_E\sqrt{d+\tfrac{\alpha_i^2}{\bar\alpha^2}\tfrac{2d(d-1)}{\pi m}}\Big).$$
(Printed with a stray ")" after $\pi m$ [t:84-85].) Proof: the two results below [p:27-31].

**`thm:indep`** [p:90-100]: for $W\in\mathbb R^{d\times m}$ with iid $\mathcal N(0,1)$ entries ($\sigma_W$ set to 1 [p:108]), $v\sim\mathcal N(0,I_m)$ independent, $S_j=\mathrm{sign}\langle v,W_j\rangle$, $X=SW$: $\mathbb E X=0$, $\mathrm{Cov}(X)=(d+\frac{2}{\pi m}d(d-1))I_m$. Proved by Stein's lemma $\mathbb E[\mathrm{sign}(Z)G]=\sqrt{2/\pi}\rho$ [p:55-65] and total covariance [p:102-193].

**`thm:sign_hetero`** [p:200-247]: $E\in\mathbb R^{m\times d}$ iid $\mathcal N(0,1)$, $M\in\mathbb R^{m\times m}$ independent with row $j$ iid $\mathcal N(0,\alpha_j^2)$, $X=E_i\,\mathrm{sign}(E^\top M)$: $\mathrm{Cov}(X)=(d+\frac2\pi\frac{\alpha_i^2}{\bar\alpha^2}\frac{d(d-1)}{m})I_m$. Proof given [p:249-353] (see 9a1).

**`lemma:alpha_asymptotics`** [t:109-117]: under Zipf with $a_m\in[\underline a,\bar a]$, $\underline a>1/2$: "$\bar\alpha=m^{-1}\sum_i i^{-2a_m}=\Theta_m(m^{-1})$".

**`thm:large_vocab_regime`** [t:122-128] (Zipf, $a_m$ as above, fixed $k$, $i\le k$):
$$\bar\delta^i_E=\Theta\Big(\eta_E\sigma_W\sqrt{d+\tfrac{2d(d-1)}{\pi m}}\Big),\qquad\bar\delta^i_W=\Theta\Big(\eta_W\sigma_E\sqrt{d+\tfrac2\pi d(d-1)}\Big).$$
Stated as a corollary of the theorem and lemma [p:34-35].

## 6. Derivation logic

- $\mu$P recovery: fixed $m$ gives $\bar\delta_E=\Theta(\eta_E\sigma_W d)$, $\bar\delta_W=\Theta(\eta_W\sigma_Ed)$ [t:91].
- Interpolation: as $m$ grows, $\bar\delta_E$ goes from $d$ to $\sqrt d$ while head-token $\bar\delta_W$ stays $d$; the LV regime has $\bar\delta_E=\Theta(\eta_E\sigma_W\sqrt d)$ [t:129-131, t:139].
- The frequency $\alpha_i$ drops out of $\delta_E$ (the sign erases the row's scale) and stays in $\delta_W$ [t:84-85].
- Low-frequency tokens: for $\alpha_{i_m}^2=\Theta(m^{-\beta})$, $\bar\delta_W=\Theta(\eta_W\sigma_E\sqrt{d+m^{-\beta+1}\tfrac{2d(d-1)}{\pi m}})$; rules are tuned to frequent tokens [t:135].
- $\delta_E,\delta_W=\Theta(1)$ "implies" $\delta_{W,E}=\Theta(1)$: asserted [t:69].
- Caveat in the paper: the rule is about feature learning; whether this scaling's limit is optimal (hence transfers) is unclear [d:5].

## 7. Empirical claims

- Sweep at $m=32768$, $d\in\{256,\dots,4096\}$, Adam, 2 hidden layers, sweeping all three LRs and the embedding and output inits (hidden init fixed at $d^{-1/2}$), 2 seeds [x:4-18; s:67]: best performance "generally" with one init and LR for hidden and output; optimal $\eta_E$ falls sublinearly in $d$, "confirming" $d^{-1/2}$ [s:67-69].
- Joint scaling $(d,m)=(2^k,2^{k+3})$, $k=8..12$, $\eta_H=\eta_W=0.2/d$, all inits $d^{-1/2}$, $10^4$ Adam steps, sweep $\eta_E$, 3 seeds [x:23-36; e:53]: $\eta_E=\Theta(d^{-1/2})$ near-optimal, with significant variance around the line [e:57-58]. Here $m=8d$, chosen so $d(d-1)/m$ is comparable to $d$ [e:55].
- 1B model: 24 layers, $d=2048$, vocab 32064, 1.75T tokens [e:63-67; `tables/model.tex`]; $\eta_E/\eta_W=\sqrt d\approx45.3$ against ratio 1: lower training and Wikitext test perplexity; larger ratios only marginal [e:69-73, e:91]; ratio sweep on 65B tokens [e:87]. No numbers beyond figures.
- $\mu$P's hidden and projection LR scaling is reported to transfer [e:53].
- Zipf law shown on BPE-tokenised Wikitext2 at $m\in\{8192,32768\}$ [t:101, t:108].

## 8. Reference code

None given.

## 9. Notes (ours, not the paper's)

### 9a. Errors and inconsistencies

1. **VERIFIED, `thm:sign_hetero`'s variance is wrong for unequal $\alpha$.** The proof needs $\mathbb E\rho_i^2$, $\rho_i^2=\alpha_i^2g_i^2/\sum_j\alpha_j^2g_j^2$, and claims permutation invariance gives $\alpha_i^2/\sum_j\alpha_j^2$ [p:322-330]; the denominator is not permutation invariant in $g$. At $m=2$, $\mathbb E[a^2\cos^2\theta/(a^2\cos^2\theta+b^2\sin^2\theta)]=a/(a+b)$ for uniform $\theta$: with $\alpha=(2,1)$, $\mathbb E\rho_1^2=2/3$, not $4/5$. So the boxed formula [p:227-238] (hence [t:85]) is exact only for equal $\alpha$. Under the paper's Zipf assumption the orders survive: $\sum_j\alpha_j^2g_j^2/\alpha_1^2$ is $\Theta(1)$ in law, so $\mathbb E\rho_i^2=\Theta(\alpha_i^2/\sum\alpha_j^2)$. `thm:signsgd_asymptotics` has no law hypothesis, and without one its order can fail: with one token at $1/2$ and the rest uniform, a tail token's $\mathbb E\rho_i^2$ exceeds $\alpha_i^2/\sum\alpha_j^2$ by $\Theta(\sqrt m)$ (the $d^2$ term then differs, e.g. at $d=m^2$).
2. **VERIFIED, `lemma:alpha_asymptotics` ignores normalisation** (and writes $\bar\alpha$ for $\bar\alpha^2$). With $\sum\alpha_i=1$, $\bar\alpha^2=m^{-1}\sum i^{-2a}/(\sum i^{-a})^2$, which is $\Theta(1/(m\log^2m))$ at $a=1$ and $\Theta(m^{2a-3})$ for $a\in(1/2,1)$, not $\Theta(1/m)$ [t:110-112]; the prose also says $\bar\alpha^2$ grows as $\Theta(m)$ [t:108]. The LV theorem is unaffected: it reads only $\alpha_i^2/\bar\alpha^2=\Theta(m)$ for head tokens.
3. **VERIFIED, wrong $\sigma_W$ for the $\mu$P check** [t:91]: $\sigma_W=\Theta(d^{-1/2})$, $\eta_E=1$ gives $\bar\delta_E=\Theta(\sqrt d)$, not $\Theta(1)$. $\mu$P's output std is $d^{-1}$ (variance $d^{-2}$ [s:34]; [t:131]).
4. **VERIFIED, LVP does not meet the paper's absolute $\delta=\Theta(1)$, but this is a scale convention, not a wrong ratio.** With $m\gtrsim d$, $\sigma=d^{-1/2}$, $\eta_E=d^{-1/2}$, $\eta_W=d^{-1}$ [e:16-18]: $\bar\delta_E=\bar\delta_W=d^{-1/2}$, while the theorem's $\Theta(1)$ solution is $\eta_E=\Theta(1)$, $\eta_W=\Theta(d^{-1/2})$. LVP's embedding activations and logits are themselves $\Theta(d^{-1/2})$, so the relative change is $\Theta(1)$ and the gauge-invariant ratio holds (9b). The paper does not argue this.
5. **VERIFIED, ratio with the wrong sign**: LR$_{emb}$/LR$_{hidden}=\Theta(d^{-1/2})$ [s:62], against $\Theta(\sqrt d)$ [i:14; e:2].
6. **VERIFIED, SP embedding init.** $\sigma_W=\sigma_E=d^{-1/2}$ is called SP's init [t:131]; `tab:params` gives SP embedding variance $1$ [e:10]; likewise LVP "uses the same initialization as SP" [e:2] but has embedding variance $d^{-1}$ [e:16].
7. **VERIFIED, low-frequency direction**: for $\beta>1$ the $d^2$ term $m^{-\beta}d^2$ is said to be "amplified in contrast to" the head tokens [t:135]; it is suppressed (head: $d^2$).
8. **VERIFIED, sign definition**: the footnote gives $\mathrm{sign}\in\{1,0\}$ [t:61]; the proofs use $\{\pm1\}$ [p:50, p:215].
9. **SUSPECTED, independence is assumed, not implied**: $v=(E_iW-z_i)$ depends on $W$, and $M$ on $E$; `assumption:random_signal_at_initialization` [p:7-10] states only the error's law, while the proofs need independence [p:46, p:211-212].

### 9b. Our files

- **$\mu$P table AGREES**: Adam LRs $1,d^{-1},d^{-1}$, init variances $1,d^{-2},d^{-1}$ [s:34-35] (`tests/references.py:23-28`, `TP5_TABLE3`).
- **Raw "$\sqrt d$ rule" DISAGREES: differing assumption.** At $V\propto n$ the engine (`derive_for` + `parameterize`, Adam, embed → head, cross-entropy) gives $\eta_E/\eta_W=n$. LVP is the engine's rules with a $d^{-1/2}$ embedding multiplier (embedding activations and logits $\Theta(d^{-1/2})$), not an Adam abc-symmetry partner; the two are equal only if a norm reads the embedding alone. Stated as a fixed $d^{-1/2}$ logit scale and folded into the embedding by hand (ReLU homogeneity, Adam's scale invariance), the engine's rules are every LVP cell (`tests/test_mlp_width.py::test_lvp_is_the_engine_rule_at_a_stated_logit_scale`).
- **Gauge-invariant form AGREES**: $\rho=(\eta_E/\sigma_E)/(\eta_W/\sigma_W)$ is $\Theta(\sqrt d)$ for $m\gg d$ and $\Theta(1)$ at fixed $m$ [t:131, t:91]; the engine's head init switches $n^{-1}\to n^{-1/2}$ exactly where the paper's $\delta_E$ falls.
- **Open (both derivations).** The head's update coherence depends on the target-spread law ($K_{\rm eff}$) and the token law; the engine's $V\propto n$ premises (uniform ids, unit loss gradient) do not state it.
- **`UNIFORM_GROWTH` text is wrong at Zipf $s=1$** (`tensor_engine/assumptions.py:2770-2773`): the top row's share falls as $1/\log V$ and is fixed only for $s>1$; the paper's LV setting is $a\approx1$ [t:105-108].
- **u-$\mu$P** has LVP's effective LR exponents but other inits (`docs/papers/u_mup.md:154`); the engine derives a constant embedding LR, a recorded disagreement (`tests/references.py`, `("U_MUP", "input", "unit_adam_lr")`).

Engine comparison (adjudicated 2026-12-24): invariant ratio AGREES; raw LR ratio DISAGREES (differing assumption). Recorded as `EMBEDDING_LVP` in `tests/references.py`.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`embedding_lr/arxiv/theory.tex`:

```tex
\paragraph{Interpolation between regimes.} As $m$ grows, the asymptotics interpolate between the $\mu$P regime where $d$ term dominates in both $\bar{\delta}_E^i$ and $\bar{\delta}_W^i$, and the Large Vocabulary (LV) regime where $\sqrt{d}$ term dominates in $\bar{\delta}_E^i$ and $d$ term dominates in $\bar{\delta}_W^i$. In the latter, $\bar{\delta}_E^i$ becomes asymptotically $\Theta(\eta_E \sigma_W \sqrt{d})$, which differs from $\mu$P regime. In the LV regime, $\mu$P is no longer optimal. Empirically, we found that the best initialization in the LV regime is $\sigma_W = \sigma_E = d^{-1/2}$ which is the initialization used in standard parametrization (SP), which differs from $\mu$P's $\sigma_W=d^{-1}$ and $\sigma_E = 1$. This leads to $\eta_E/\eta_W = \Theta(\frac{\sigma_E}{\sigma_W} \sqrt{d}) = \Theta(\sqrt{d})$ unlike the $\Theta(d)$ ratio predicted by $\mu$P. Note that SP initialization was also found to lead to HP transfer in \cite{everett2024scalingexponentsparameterizationsoptimizers}, provided that the learning rates exponents are adapted accordingly. % [t:131]
```

`embedding_lr/arxiv/exps.tex`:

```tex
LVP (ours) & Init. Var. & $d^{-1}$ & $d^{-1}$ & $d^{-1}$ \\ % [e:16]
& LR (Adam) & $\eta d^{-1/2}$ & $\eta d^{-1}$ & $\eta d^{-1}$ % [e:18]
```
