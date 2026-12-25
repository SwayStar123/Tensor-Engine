# Surge Phenomenon in Optimal Learning Rate and Batch Size Scaling
arXiv 2405.14578v5 · Shuaipeng Li, Penghao Zhao, Hailin Zhang, Xingwu Sun, Hao Wu, Dian Jiao, Weiyan Wang, Chengjun Liu, Zheng Fang, Jinbao Xue, Yangyu Tao, Bin Cui, Di Wang · source: references/papers/surge/neurips_2024.tex (NeurIPS `final`; `\input`s `src/*.tex` [root:85-113])

Anchor convention: `[root:N]` = `neurips_2024.tex:N`; `[intro:N]`, `[thy:N]`, `[exp:N]` = `src/{introduction,theory,experiments}.tex:N`; `[sign:N]`, `[lem:N]`, `[t2:N]`, `[t3:N]`, `[t4:N]`, `[t5:N]`, `[esti:N]` = `src/appendix_{sign,lem1,the2,the3,the4,the5,esti}.tex:N`; `[disc:N]` = `src/discussion.tex:N`.

## 1. Scope and setting

- Optimizer: "Adam-style" reduced to the sign step $\theta_{i+1}=\theta_i-\epsilon\cdot sign(G_{est})$ [thy:16]. Here $\epsilon$ is the learning rate (Adam's epsilon is $\epsilon_{Adam}$, ignored [sign:36]).
- Axis: batch size $B$ only (tokens per batch in NLP [exp:34]), plus training progress through $\mathcal B_{noise}$. No width, depth, head, expert or per-parameter rule; one scalar $\epsilon$ for all parameters; no init, multiplier or weight-decay rule (weight decay and clipping are declared out of scope [disc:18]).
- "Optimal" = maximises the expected one-step loss decrease of a quadratic model at a given point [thy:25, lem:17].

## 2. Notation and definitions

- $G$ true gradient, $H$ true Hessian, $V$ the update direction [thy:30]; $G_{est}$ the mini-batch gradient [thy:18].
- Per sample, gradient of parameter $i$ is Gaussian with mean $\mu_i$, variance $\sigma_i^2$ [thy:58]; $G_{est}(\theta_i)\sim\mathcal N(\mu_i,\sigma_i^2/B)$ [t2:37-38].
- $\mathcal E_i(B)=\mathrm{erf}(\sqrt{B/2}\,\mu_i/\sigma_i)=\mathbb E\,sign(G_{est,i})$ [t2:75], approximated by $\frac{\mu_i/\sigma_i}{\sqrt{\pi/(2B)+(\mu_i/\sigma_i)^2}}$ [thy:83].
- Small / large batch: $B\ll$ / $\gg\frac{\pi\sigma_i^2}{2\mu_i^2}$ [thy:109, thy:167].
- $\mathcal B_{noise}$: defined for the sign step by `eq:b_noise` [thy:127-139]; $B_{peak}=\mathcal B_{noise}$ [thy:145]. $\mathcal B_{crit}=E_{min}/S_{min}$; $S$ steps and $E$ examples to a given performance [thy:228, thy:234].

## 3. Assumptions

- Adam ≈ $sign(G_{est})$: justified at $\beta_1,\beta_2\to0$ (exact with $\epsilon_{Adam}$ ignored) and argued for $\beta_1,\beta_2\to1$ at small variance over iterations [sign:36-68].
- Second-order Taylor expansion of the loss [lem:10]; "we adopt the equal sign" [thy:48].
- Per-sample gradients Gaussian (CLT; checked empirically) [thy:53-54]; $G_{est}$ has mean $\mu_i$, variance $\sigma_i^2/B$ [t2:38].
- $cov(sign(G_{est}))$ is diagonal, $1-\mathcal E_i^2$ [t2:54-58] (stated only through the matrix; 9a.1).
- $\mathcal B_{noise}>0$ and $\epsilon_{max}>0$, hence $\sum_iH_{ii}>0$ and $\sum_{i\ne j}\frac{\mu_i\mu_j}{\sigma_i\sigma_j}H_{ij}>0$ [t3:73-80].

## 4. Rules / parameterization tables

| quantity | optimizer, regime | rule | status | anchor |
|---|---|---|---|---|
| optimal lr | SGD, all $B$ | $\epsilon_{max}/(1+\mathcal B_{noise}/B)$ | cited (McCandlish) | [intro:27-33] |
| optimal lr | SGD, $B\ll\mathcal B_{noise}$ | $\approx\epsilon_{max}B/\mathcal B_{noise}$ ($\propto B^1$) | limit of the cited law | [intro:82] |
| optimal lr | sign/Adam, any $B$ | $\sum_i\mathcal E_i\mu_i\,/\,[\sum_i(1-\mathcal E_i^2)H_{ii}+\sum_{ij}\mathcal E_i\mathcal E_jH_{ij}]$ | derived | [thy:70-75] |
| optimal lr | sign/Adam, $B\ll\pi\sigma_i^2/2\mu_i^2$ | $\epsilon_{max}\big/\tfrac12\big(\sqrt{\mathcal B_{noise}/B}+\sqrt{B/\mathcal B_{noise}}\big)$ | derived | [thy:112-118, t3:63-69] |
| optimal lr | sign/Adam, $B\ll\mathcal B_{noise}$ | $\approx2\epsilon_{max}\sqrt{B/\mathcal B_{noise}}$ ($\propto B^{1/2}$) | limit of the above | [intro:87] |
| optimal lr | sign/Adam, $B\gg\mathcal B_{noise}$ within the small-batch regime | $\approx2\epsilon_{max}\sqrt{\mathcal B_{noise}/B}$ ($\propto B^{-1/2}$) | our reading of the row two above | [thy:113] |
| optimal lr | sign/Adam, $B\gg\pi\sigma_i^2/2\mu_i^2$ | $\sum_i\lvert\mu_i\rvert\,/\,\sum_{ij}sign(\mu_i)sign(\mu_j)H_{ij}$ ($\propto B^0$) | derived | [thy:172-173] |
| noise batch | sign/Adam | $\mathcal B_{noise}=\pi\sum_iH_{ii}\,/\,\big(2\sum_{i\ne j}\frac{\mu_i\mu_j}{\sigma_i\sigma_j}H_{ij}\big)$ | derived | [thy:129-138] |
| peak lr | sign/Adam | $\epsilon_{max}=\sqrt{\mathcal B_{noise}/2\pi}\,\sum_i(\mu_i^2/\sigma_i)/\sum_iH_{ii}$, at $B_{peak}=\mathcal B_{noise}$ | derived | [thy:145, thy:150-152] |
| peak lr, no $\mathcal B_{noise}$ | sign/Adam | $\sum_i(\mu_i^2/\sigma_i)\,/\,\big(2\sqrt{\sum_{i\ne j}\frac{\mu_i\mu_j}{\sigma_i\sigma_j}H_{ij}}\sqrt{\sum_iH_{ii}}\big)$ | derived | [t3:105-117] |
| per-step loss gain | sign/Adam, small $B$ | $\Delta L_{opt}=\Delta L_{max}/(1+\mathcal B_{noise}/B)$ | derived | [thy:196] |
| steps vs examples | both, run level | $(S/S_{min}-1)(E/E_{min}-1)=1$; $\mathcal B_{noise}\approx\mathcal B_{crit}=E_{min}/S_{min}\approx B_*/L^{1/\alpha_B}$ | cited, asserted to carry over | [thy:226, thy:234, thy:238] |
| prior Adam law (comparison baseline) | Adam, McCandlish | $\epsilon_*/(1+\mathcal B_{noise}/B)^{0.5}$ (SGD: power 1) | cited; the paper rejects the Adam form [thy:102] | [exp:95] |
| $\mathcal B_{noise}$ over training | sign/Adam | grows as the loss $L$ falls | from the cited $B_*/L^{1/\alpha_B}$; checked empirically | [thy:242] |

- Held fixed: the batch law is at one state (one step, fixed $H,\mu,\sigma$), not at fixed tokens, epochs or step count. No per-token or duration exponent for lr is stated.
- $\beta_1,\beta_2$, $\epsilon_{Adam}$: no scaling rule. Tested $(\beta_1,\beta_2)\in\{(0,0),(0.9,0.999)\}$ [exp:60].

## 5. Theorems, lemmas, propositions, corollaries

- **Lemma `theorem:opt:grad`** [thy:28-44]: $\epsilon_{opt}=\frac{G^T\mathbb E[V]}{tr[H\,cov(V)]+\mathbb E[V]^TH\,\mathbb E[V]}$, $\Delta L_{opt}=\frac{G^T\mathbb E[V]}2\epsilon_{opt}$.
- **Theorem `theorem:optlr:gaussian`** [thy:57-87]: the $\epsilon_{opt}$ of §4 and $\Delta L_{opt}=\frac12\frac{\sum_{ij}\mathcal E_i\mathcal E_j\mu_i\mu_j}{\sum_i(1-\mathcal E_i^2)H_{ii}+\sum_{ij}\mathcal E_i\mathcal E_jH_{ij}}$ [thy:59-65].
- **Theorem `theorem:optlr:smallbatchsize`** [thy:107-157]: `eq:adam_optimal_lr_s_Bs`, $\mathcal B_{noise}$, $B_{peak}$, $\epsilon_{max}$ of §4. Proof adds $\epsilon_{max}\ge\sum_i\frac{\mu_i^2}{\sigma_i}\big/\big(\sum_{i\ne j}\frac{\mu_i\mu_j}{\sigma_i\sigma_j}H_{ij}+\sum_iH_{ii}\big)$ by AM-GM [t3:118-131].
- **Theorem `theorem:optlr:largebatchsize`** [thy:164-177]: the large-batch row of §4 ($\mathcal E_i=sign(\mu_i)$ [t4:11]).
- **Theorem `theorem:optloss:batchsize`** [thy:192-217]: small $B$, with $\Delta L_{max}=\sum_{ij}\frac{\mu_i^2\mu_j^2}{\sigma_i\sigma_j}\big/\big(2\sum_{i\ne j}\frac{\mu_i\mu_j}{\sigma_i\sigma_j}H_{ij}\big)$ [thy:203-212]. Proof: $S=\int(1+\mathcal B_{noise}/B)ds$, $E=\int(\mathcal B_{noise}+B)ds$, $S_{min}=\int ds$, $E_{min}=\int\mathcal B_{noise}ds$ [t5:50-62].

## 6. Derivation logic / heuristics

1. Maximise $\epsilon G^T\mathbb E V-\frac{\epsilon^2}2\mathbb E[V^THV]$ [lem:17].
2. $\mathbb E\,sign=\mathrm{erf}$, $var=1-\mathrm{erf}^2$ [t2:22, t2:30]: both the numerator and denominator depend on $B$; schematically $\beta f/(f^2+\gamma)$ [thy:96-97], not $\epsilon_*/(1+\mathcal B_{noise}/B)^\alpha$ [thy:102].
3. Linearise $\mathcal E_i\approx\sqrt{2B/\pi}\,\mu_i/\sigma_i$ [t3:9] to get the $\sqrt B/(1+B/\mathcal B_{noise})$ form [t3:44-46].
4. Saturate $\mathcal E_i=sign(\mu_i)$ for the limit [t4:11].
5. Text claims: if $\mu_i/\sigma_i\approx sign(\mu_i)$ the peak exceeds the limit; late in training (small variance) the limit "is more likely to exceed the local maximum" [thy:182-183].

## 7. Empirical claims

| workload | $(\beta_1,\beta_2)$ | lr start / stop / step | batch start / stop / step | round (column as printed) | anchor |
|---|---|---|---|---|---|
| 5-layer CNN, Fashion-MNIST | 0.9, 0.999 | 1e-4 / 1e-3 / 1e-4 | 1 / 12 / 1 | 100 | [exp:46] |
| same, large $B$ | 0.9, 0.999 | 1e-4 / 1e-3 / 1e-4 | 64 / 1164 / 100 | 100 | [exp:47] |
| DistilGPT2 (simplified), ELI5-Category | 0.9, 0.999 | 1e-5 / 1.09e-3 / 1.2e-4 | 4 / 114 / 10 | 30 | [exp:48] |
| same | 0, 0 | 1e-5 / 5.5e-4 / 6e-5 | 4 / 114 / 10 | 30 | [exp:49] |
| ResNet-18, Tiny-ImageNet | 0, 0 | 1e-4 / 7.876e-4 / 7.65e-5 | 16 / 376 / 33 | 100 | [exp:50] |
| MoE, RedPajama-v2 | 0.9, 0.999 | 2e-6 / 6e-5 / 2e-6 | 192k / 12M / 1.2M | 10 | [exp:51] |

- Protocol: train from scratch per (lr, $B$), record $S,E$ to reach a training loss, fit $1/S=-\mathcal B_{noise}/E+1/S_{min}$ [exp:83, exp:114, esti:13]; then continue a fixed number of steps and take the lr with the largest further loss drop per $B$ [exp:118-122]: 10 steps (CNN) [exp:145], 50 (ResNet, DistilGPT2) [exp:156, exp:202], 300 (MoE) [exp:214]. So comparisons across $B$ are at equal steps, not equal tokens.
- $\epsilon_{max}$ is fitted: mean of $\frac{\epsilon_{opt}}2(\sqrt{\mathcal B_{noise}/B}+\sqrt{B/\mathcal B_{noise}})$ [exp:88]; baselines $\mathbb E[\epsilon_{opt}(1+\mathcal B_{noise}/B)^\alpha]$, $\alpha\in\{0.5,1\}$ [exp:92-95]. $\mathcal B_{noise}$ is never computed from `eq:b_noise`.
- Proposed transfer without grid search: take $\mathcal B_{noise}\approx B_*/L^{1/\alpha}$, then one (batch, optimal lr) pair fixes $\epsilon_{max}$ [exp:99].
- CNN: the bound $\pi\sigma_i^2/2\mu_i^2$ is "around 800" (histogram) [exp:147]; declining range at small $B$, saturation at large $B$ [exp:153]. No fitted $\mathcal B_{noise}$ or $\epsilon_{max}$ value is printed; results are figures only.
- ResNet: the optimal lr mostly decreases once $B$ exceeds $\mathcal B_{noise}$; $\mathcal B_{noise}$ grows as training loss falls [exp:160, exp:164]. DistilGPT2: SGD form with $\alpha=0.5$ also fits [exp:208].

## 8. Reference code pointers

- No code URL in the TeX (checklist answers "NA" to open access of data and code, `src/checklist.tex:99`).

## 9. Notes (ours, not the paper's)

Below, $x_i=\mu_i/\sigma_i$, $D=\sum_iH_{ii}$, $A=\sum_{i\ne j}sign(\mu_i\mu_j)H_{ij}$, and "uniform" means $\lvert x_i\rvert=x$.

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, independence across parameters is assumed without saying so.** $cov(V)$ is diagonal [t2:54-58] while the premise is only a per-parameter Gaussian marginal [thy:58]; for correlated $G_{est,i},G_{est,j}$ the sign covariance is nonzero and enters $tr[H\,cov(V)]$.
2. **VERIFIED (uniform), the surge needs $A>D$, which no theorem states.** Uniform: `eq:adam_optimal_lr` is $\mathcal E\sum\lvert\mu\rvert/(D+\mathcal E^2A)$ with $\mathcal E\in[0,1]$, which peaks inside the range only at $\mathcal E^2=D/A<1$; for $0<A\le D$ it increases monotonically in $B$. The small-batch form peaks at $\mathcal B_{noise}=\pi D/(2x^2A)$ for any $A>0$ [thy:129], but that lies in its regime $B\ll\pi/(2x^2)$ [thy:109] only if $A\gg D$. Outside that, the exact peak is at $\mathrm{erf}^2(x\sqrt{B/2})=D/A$ (under [thy:83]: $B=\pi D/(2x^2(A-D))$), not at $\mathcal B_{noise}$.
3. **VERIFIED (uniform), peak vs large-batch limit.** For $A>0$, $\epsilon_{max}=\sum\lvert\mu\rvert/(2\sqrt{AD})$ (also the exact formula's maximum when $A\ge D$) $\ge\sum\lvert\mu\rvert/(A+D)$ = limit (AM-GM), at every $x$. So small variance (large uniform $x$) does not make the limit exceed the peak, against the argument of [thy:183]. Heterogeneous $x_i$ can (item 4).
4. **VERIFIED, the final re-ascent is not derived.** The schematic rise, fall, then gradual ascent to a limit [intro:52] has no theorem behind its third part (only two limits, [thy:109, thy:167]); uniform $x$ gives a monotone fall from the peak. It does occur for heterogeneous $x_i$ (our numeric example of [thy:70-75] with [t2:46]): $x=(.05,.4,3)$, $\sigma=(.1,.15,1)$, $H$ rows $(.37,-.38,-.43)$, $(-.38,1.13,.41)$, $(-.43,.41,.96)$ (positive definite) gives a peak 1.13 at $B\approx0.77$, a minimum 1.04 at $B\approx15$, limit 1.85.
5. **VERIFIED, the $\beta\to1$ limit does not give $sign(G_{est})$ of the current batch.** `eq:adam_final_updates_1` is the sign of the average over iterations $\mathbb E_t[G_{est}]$ [sign:50-56], damped by $(1+var_t/\mathbb E_t^2)^{-1/2}$; [sign:58, sign:68] then read it as $sign(G_{est})$. The $\mathcal B/B$ statistics of §4 are for the current batch only, so default $\beta$s are not covered.
6. **SUSPECTED, "consistent with" McCandlish's $\mathcal B_{noise}$** [intro:72]. That is $tr(H\Sigma)/G^THG$ (`docs/papers/mccandlish.md:18-19`); `eq:b_noise` is a different functional (per-coordinate $x_i$, numerator $tr H$ free of $\sigma$, off-diagonal denominator). The identification with $\mathcal B_{crit}$ rests on the shared $1/(1+\mathcal B/B)$ form of $\Delta L$, not on equal values.
7. **SUSPECTED, growth of $B_{peak}$ with training** is not derived from `eq:b_noise`; it imports the empirical $B_*/L^{1/\alpha_B}$ [thy:234, thy:242] through 6, although the abstract lists it with the proved law.
8. NITs: $\theta_t$ for $\theta_i$ [thy:18]; "formular" [intro:59]; "Deekseek" (`appendix_exp.tex:20`); $\Delta L_{max}$ [thy:201-213] is the $B\to\infty$ value of a small-batch form, not the large-batch gain $(\sum\lvert\mu\rvert)^2/(2(A+D))$.

Checked and consistent: the lemma's maximiser and $\Delta L_{opt}$; $\mathbb E$ and $var$ of $sign$ for a Gaussian; the small-$B$ chain [t3:15-70]; $\epsilon_{max}$ without $\mathcal B_{noise}$ and the AM-GM bound [t3:84-127]; $\Delta L_{opt}(B)$ [t5:9-48]; [t5:50-62] implies the hyperbola for constant $\mathcal B_{noise}$ and $B$; [esti:9-13].

### 9b. Discrepancies between this paper and our files

1. `docs/papers/power_lines.md:136` cites it (li2024surge) as "surge/decrease above $B_{crit}$": consistent with §4 given $\mathcal B_{noise}\approx\mathcal B_{crit}$ [thy:234].
2. `docs/findings.md:14` ("Adam's $\sqrt B$ batch lr holds while $B<B_{simple}$ at both ends"): agrees with [intro:87] below $\mathcal B_{noise}$; the paper's noise scale is `eq:b_noise`, not $B_{simple}$ (9a.6), and above it the paper has $B^{-1/2}$ then $B^0$.
3. `docs/papers/mccandlish.md:18-20` records the SGD law the paper quotes; the lemma with $V=G_{est}$ reproduces it.
- Engine comparison (`SURGE`, `tests/test_optimizer_references.py::test_surge_small_batch_sign_lr`): a recorded disagreement (differing objective, no engine bug). The paper's $\sqrt B$ is the greedy per-step optimum at a fixed gradient state [intro:87], compared across $B$ at equal steps [exp:118-122]; the engine's is a matched-trajectory schedule, whose Adam lr $B^{1/2}D^{-1/2}$ on its noise-dominated family is $B^0$ at equal steps. Its $\sqrt B$ at equal tokens answers a different question (the family's state $A/\sigma\propto D^{-1/2}$ is then fixed) and is not an agreement. With the mean gradient dominating the engine has $B\,D^{-1}$, also $B^0$ at equal steps; the paper's plateau [thy:181] is a formula, not an exponent, and is not recorded. A crossover inside the stated ranges is Undetermined.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`surge/src/introduction.tex`:

```tex
\begin{equation}\label{eq:sgd} % [intro:27]
\epsilon_{opt}(B) = \frac{ % [intro:28]
\epsilon_{max} % [intro:29]
}{ % [intro:30]
1 + \frac{\mathcal{B}_{noise}}{B} % [intro:31]
} % [intro:32]
\end{equation} % [intro:33]
\begin{equation}\label{eq:adam} % [intro:60]
\epsilon_{opt}(B) = \frac{ % [intro:61]
\epsilon_{max} % [intro:62]
}{ % [intro:63]
\frac{1}{2}\left( % [intro:64]
\sqrt{\frac{\mathcal{B}_{noise}}{B}} + % [intro:65]
\sqrt{\frac{B}{\mathcal{B}_{noise}}} % [intro:66]
\right) % [intro:67]
}, % [intro:68]
\end{equation} % [intro:69]
\begin{equation}\label{eq:sgd_approx} % [intro:81]
\epsilon_{opt}(B) \approx \frac{\epsilon_{max}}{\mathcal{B}_{noise}}B; % [intro:82]
\end{equation} % [intro:83]
\begin{equation}\label{eq:adam_approx} % [intro:86]
\epsilon_{opt}(B) \approx \frac{2 \epsilon_{max}}{\sqrt{\mathcal{B}_{noise}}}\sqrt{B}. % [intro:87]
\end{equation} % [intro:88]
```

`surge/src/theory.tex`:

```tex
\begin{equation}\label{eq:adam_updates} % [thy:15]
\theta_{i+1} = \theta_{i} - \epsilon \cdot sign(G_{est}), % [thy:16]
\end{equation} % [thy:17]
where $\theta_t$ is the parameter at time $t$, \(G_{est}\) is the gradient estimated via mini-batch, and \(\epsilon\) is the learning rate. % [thy:18]
\begin{equation}\label{eq:optimal_lr} % [thy:33]
\begin{aligned} % [thy:34]
= \frac{G^T \mathbb{E}[V]}{tr[H \cdot cov(V)] + \mathbb{E}[V]^T H \mathbb{E}[V]}, % [thy:37]
\end{aligned} % [thy:38]
\begin{equation}\label{eq:optimal_loss_improvement} % [thy:41]
\Delta L_{opt} = \frac{G^T \mathbb{E}[V]}{2} \epsilon_{opt}. % [thy:42]
\end{equation} % [thy:43]
Suppose the gradient of parameter $i$ for each sample follows a Gaussian distribution with mean \(\mu_{i}\) and variance \(\sigma_{i}^2\), the expected loss improvement is: % [thy:58]
\begin{equation}\label{eq:adam_optimal_loss_improvement} % [thy:59]
\Delta L_{opt} = \frac{1}{2}\frac{ % [thy:60]
\sum_{i}\sum_{j}\mathcal{E}_{i}\mathcal{E}_{j} \mu_{i} \mu_{j} % [thy:61]
}{ % [thy:62]
\sum_{i}(1 - \mathcal{E}_{i}^2) H_{i,i} + % [thy:63]
\sum_{i}\sum_{j}\mathcal{E}_{i}\mathcal{E}_{j} H_{i, j} % [thy:64]
}, % [thy:65]
\begin{equation}\label{eq:adam_optimal_lr} % [thy:68]
\begin{aligned} % [thy:69]
\epsilon_{opt} = \frac{ % [thy:70]
\sum_{i} \mathcal{E}_{i} \mu_i % [thy:71]
}{ % [thy:72]
\sum_{i}(1 - \mathcal{E}_{i}^2) H_{i,i} + % [thy:73]
\sum_{i}\sum_{j}\mathcal{E}_{i}\mathcal{E}_{j} H_{i, j} % [thy:74]
}, % [thy:75]
\end{aligned} % [thy:76]
\end{equation} % [thy:77]
where \(\mathcal{E}_{i}\) is a function (derived from the Gauss error function) with respect to the batch size \(B\): % [thy:78]
\begin{equation}\label{eq:E_i} % [thy:79]
\begin{aligned} % [thy:80]
\mathcal{E}_{i}(B) % [thy:81]
= \frac{2}{\sqrt{\pi}} \int_{0}^{\sqrt{\frac{B}{2}}\frac{\mu_i}{\sigma_i}} e^{-t^2} dt % [thy:82]
\approx \frac{\frac{\mu_i}{\sigma_i}}{\sqrt{\frac{\pi}{2B} + \left(\frac{\mu_i}{\sigma_i}\right)^2}}. % [thy:83]
\end{aligned} % [thy:84]
= \frac{\beta f(B)}{f(B)^2 + \gamma} % [thy:96]
= \frac{\beta}{f(B) + \frac{\gamma}{f(B)}} % [thy:97]
When \(B \ll \frac{\pi \sigma_{i}^2}{2 \mu_{i}^2}\), the optimal learning rate is a function with respect to batch size \(B\): % [thy:109]
\begin{equation}\label{eq:adam_optimal_lr_s_Bs} % [thy:110]
\begin{aligned} % [thy:111]
\epsilon_{opt}(B) &\approx \frac{1}{ % [thy:112]
\frac{1}{2}\left(\sqrt{\frac{\mathcal{B}_{noise}}{B}} + \sqrt{\frac{B}{\mathcal{B}_{noise}}}\right) % [thy:113]
} \frac{ % [thy:114]
\sqrt{\frac{\mathcal{B}_{noise}}{2\pi}}\sum_{i}\frac{\mu_{i}^2}{\sigma_{i}} % [thy:115]
}{ % [thy:116]
\sum_{i}H_{i,i} % [thy:117]
} % [thy:118]
\le \frac{ % [thy:119]
\sqrt{\frac{\mathcal{B}_{noise}}{2\pi}}\sum_{i}\frac{\mu_{i}^2}{\sigma_{i}} % [thy:120]
}{ % [thy:121]
\sum_{i}H_{i,i} % [thy:122]
} % [thy:123]
\end{aligned}, % [thy:124]
\end{equation} % [thy:125]
where \(\mathcal{B}_{noise}\) is a variable unrelated to batch size \(B\): % [thy:126]
\begin{equation}\label{eq:b_noise} % [thy:127]
\begin{aligned} % [thy:128]
\mathcal{B}_{noise} &= \frac{ % [thy:129]
\pi \sum_{i} H_{i,i} % [thy:130]
}{ % [thy:131]
2 \sum_{i}\sum_{j} % [thy:132]
\begin{cases} % [thy:133]
\frac{\mu_{i}\mu_{j}}{\sigma_{i}\sigma_{j}} & i \neq j \\ % [thy:134]
0 & i = j % [thy:135]
\end{cases} % [thy:136]
H_{i,j} % [thy:137]
} % [thy:138]
\end{aligned}. % [thy:139]
\begin{equation}\label{eq:b_peak} % [thy:144]
B_{peak} = \mathcal{B}_{noise}. % [thy:145]
\end{equation} % [thy:146]
The peak value is: % [thy:147]
\begin{equation}\label{eq:epsilon_max} % [thy:148]
\epsilon_{max} = \frac{ % [thy:149]
\sqrt{\frac{\mathcal{B}_{noise}}{2\pi}}\sum_{i}\frac{\mu_{i}^2}{\sigma_{i}} % [thy:150]
}{ % [thy:151]
\sum_{i}H_{i,i} % [thy:152]
}. % [thy:153]
\end{equation} % [thy:154]
When \(B \gg \frac{\pi \sigma_{i}^2}{2 \mu_{i}^2}\), the optimal learning rate becomes: % [thy:167]
\begin{equation}\label{eq:adam_optimal_lr_l_Bs} % [thy:168]
\begin{aligned} % [thy:169]
\epsilon_{opt} = \frac{ % [thy:170]
\sum_{i} |\mu_i| % [thy:171]
}{ % [thy:172]
\sum_{i}\sum_{j}sign(\mu_i)sign(\mu_j) H_{i,j} % [thy:173]
} % [thy:174]
\end{aligned}. % [thy:175]
\end{equation} % [thy:176]
Therefore, when B increases infinitely, the optimal learning rate will eventually converge to a non-zero value. % [thy:181]
However, considering that the variance of the gradient in the later stages of training is very small, which makes the above conclusion \(\frac{\mu_i}{\sigma_i} \approx sign(\mu_i)\) difficult to establish, so the stable value in the later stages of training is more likely to exceed the local maximum. % [thy:183]
When \(B \ll \frac{\pi \sigma_{i}^2}{2 \mu_{i}^2}\), % [thy:193]
the derived loss improvement with respect to the batch size is % [thy:194]
\begin{equation}\label{eq:adam_loss_improvement} % [thy:195]
\Delta L_{opt}(B) = \frac{\Delta L_{max}}{ % [thy:196]
1 + \frac{\mathcal{B}_{noise}}{B} % [thy:197]
}, % [thy:198]
\end{equation} % [thy:199]
where \(\Delta L_{max}\) is defined as % [thy:200]
\begin{equation}\label{eq:delta_l_max} % [thy:201]
\begin{aligned} % [thy:202]
\Delta L_{max} = \frac{ % [thy:203]
\sum_{i}\sum_{j} % [thy:204]
\frac{\mu_{i}^2\mu_{j}^2}{\sigma_{i}\sigma_{j}} % [thy:205]
}{ % [thy:206]
2\sum_{i}\sum_{j}\begin{cases} % [thy:207]
\frac{\mu_{i}\mu_{j}}{\sigma_{i}\sigma_{j}} & i \neq j \\ % [thy:208]
0 & i = j % [thy:209]
\end{cases} % [thy:210]
H_{i,j} % [thy:211]
} % [thy:212]
\end{aligned}, % [thy:213]
\end{equation} % [thy:214]
\left(\frac{S}{S_{min}} - 1\right)\left(\frac{E}{E_{min}} - 1\right) = 1. % [thy:226]
\begin{equation}\label{eq:b_crit} % [thy:233]
\mathcal{B}_{noise} \approx \mathcal{B}_{crit} = \frac{E_{min}}{S_{min}} \approx \frac{B_{*}}{L^{\frac{1}{\alpha_{B}}}}. % [thy:234]
Since in Adam optimizer we arrive at the same Eq~\ref{eq:adam_loss_improvement} as in SGD optimizer, the above equations~\ref{eq:traing_speed_and_data_efficiency} and~\ref{eq:b_crit} still hold. % [thy:238]
Moreover, as training progresses and the loss decreases, according to Eq~\ref{eq:b_crit}, $B_{peak}$ will gradually becomes larger. % [thy:242]
```

`surge/src/experiments.tex`:

```tex
In NLP tasks, the term "batch size" refers to the number of tokens in a batch, as practiced in related works~\cite{kaplan2020scaling}. % [exp:34]
CNN & 0.9 & 0.999 & 1e-4 & 1e-3 & 1e-4 & 1 & 12 & 1 & 100 \\ % [exp:46]
CNN & 0.9 & 0.999 & 1e-4 & 1e-3 & 1e-4 & 64 & 1164 & 100 & 100 \\ % [exp:47]
DistilGPT2 & 0.9 & 0.999 & 1e-5 & 1.09e-3 & 1.2e-4 & 4 & 114 & 10 & 30 \\ % [exp:48]
DistilGPT2 & 0.0 & 0.0 & 1e-5 & 5.5e-4 & 6e-5 & 4 & 114 & 10 & 30 \\ % [exp:49]
ResNet18 & 0.0 & 0.0 & 1e-4 & 7.876e-4 & 7.65e-5 & 16 & 376 & 33 & 100 \\ % [exp:50]
MoE & 0.9 & 0.999 & 2e-6 & 6e-5 & 2e-6 & 192k & 12M & 1.2M & 10 \\ % [exp:51]
We experiment on both the "sign of gradient" configuration ($\beta_1 = 0$, $\beta_2 = 0$) and the default hyper-parameters ($\beta_1 = 0.9$, $\beta_2 = 0.999$), as shown in Table~\ref{tab:gridsearch}. % [exp:60]
\frac{1}{S} = -\mathcal{B}_{noise}\frac{1}{E} + \frac{1}{S_{min}} % [exp:83]
\mathbb{E}[\epsilon_{max}]_{Adam} = \mathbb{E}\left[\frac{\epsilon_{opt}}{2} \left(\sqrt{\frac{\mathcal{B}_{noise}}{B}} + \sqrt{\frac{B}{\mathcal{B}_{noise}}}\right)\right] % [exp:88]
\mathbb{E}[\epsilon_{max}]_{SGD} = \mathbb{E}\left[\epsilon_{opt}\left(1 + \frac{\mathcal{B}_{noise}}{B}\right)^{\alpha}\right] % [exp:92]
Previous research~\cite{mccandlish2018empirical} represents the SGD optimizer and the Adam optimizer using Eq~\ref{eq:lr_max_parameter_estimation_sgd} with $\alpha=1$ and $\alpha=0.5$, respectively. % [exp:95]
While we use grid search to estimate the value of $\mathcal{B}_{noise}$, in practice we can efficiently approximate it using the scaling law from previous studies~\cite{mccandlish2018empirical,kaplan2020scaling}, where $\mathcal{B}_{noise}\approx B_{crit}=\frac{B_*}{L^{1/\alpha}}$. With this approximation, we only need a simple search for a pair of (batch size, optimal learning rate) to determine the final hyperparameter $\epsilon_{max}$. Therefore, the costly grid-search can be avoided. % [exp:99]
For the CNN-FashionMNIST workload, we train exactly 10 more step after achieving the desired training loss. % [exp:145]
As shown in Figure~\ref{fig:cnn-fashionmnist.a}, the batch size bound $\frac{\pi \sigma_{i}^2}{2 \mu_{i}^2}$ for Theorem~\ref{theorem:optlr:smallbatchsize} is around 800 in this task. % [exp:147]
For the ResNet18-TinyImageNet workload, we train 50 more steps after achieving the desired training loss. % [exp:156]
For the DistilGPT2-Eli5Category workload, we train 50 more steps after achieving the desired training loss. % [exp:202]
For the sparse MoE model using the RedPajama-v2 dataset, we train 300 more steps after achieving the desired training loss. % [exp:214]
```

`surge/src/appendix_sign.tex`:

```tex
After ignoring the role of \(\epsilon_{Adam}\), when \(\beta_1 \to 1\) and \(\beta_2 \to 1\), Eq~\ref{eq:adam_final_updates} transforms to % [sign:36]
= \frac{sign(\mathbb{E}_{t}[G_{est}])}{ % [sign:50]
\sqrt{1 + \frac{var_{t}(G_{est})}{\mathbb{E}_{t}[G_{est}]^2}} % [sign:51]
Obviously, when the variance of \(G_{est}\) is small, the update amount is approximately \(sign(G_{est})\). % [sign:58]
Therefore, we can approximate the parameter update amount of the Adam optimizer as \(sign(G_{est})\), without affecting the theoretical conclusion. % [sign:68]
```

`surge/src/appendix_lem1.tex`:

```tex
\mathbb{E}[\Delta L] % [lem:15]
= \mathbb{E}[L(\theta) - L(\theta - \epsilon \cdot V)] % [lem:16]
\approx \epsilon G^T \mathbb{E}[V] - \frac{1}{2} \epsilon^2 \mathbb{E}[V^T H V]. % [lem:17]
```

`surge/src/appendix_the2.tex`:

```tex
G_{est}(\theta_i) = \frac{1}{B}\sum^{B} G_{x}(\theta_i) % [t2:37]
\sim \mathcal{N}\left(\mu_{i}, \frac{\sigma_{i}^2}{B}\right). % [t2:38]
\mathbb{E}[V] = \begin{pmatrix} % [t2:44]
\vdots \\ % [t2:45]
erf\left(\sqrt{\frac{B}{2}}\frac{\mu_i}{\sigma_i}\right) \\ % [t2:46]
\vdots % [t2:47]
\end{pmatrix} % [t2:48]
\end{aligned}, % [t2:49]
\end{equation} % [t2:50]
and the covariance matrix % [t2:51]
\begin{equation}\label{eq:cov_sign_g_est} % [t2:52]
\begin{aligned} % [t2:53]
cov(V) = \begin{pmatrix} % [t2:54]
\ddots & & 0 \\ % [t2:55]
& 1 - erf\left(\sqrt{\frac{B}{2}}\frac{\mu_{i}}{\sigma_{i}}\right)^2 & \\ % [t2:56]
0& & \ddots \\ % [t2:57]
\end{pmatrix} % [t2:58]
\end{aligned}. % [t2:59]
\end{equation} % [t2:60]
= erf\left(\sqrt{\frac{B}{2}}\frac{\mu_i}{\sigma_i}\right) % [t2:75]
```

`surge/src/appendix_the3.tex`:

```tex
\begin{equation}\label{eq:E_i_s_Bs} % [t3:8]
\mathcal{E}_{i}(B) \approx \sqrt{\frac{2B}{\pi}}\frac{\mu_{i}}{\sigma_{i}}. % [t3:9]
\end{equation} % [t3:10]
&= \frac{ % [t3:63]
\epsilon_{max} % [t3:64]
}{ % [t3:65]
\frac{1}{2} % [t3:66]
\left(\sqrt{\frac{\mathcal{B}_{noise}}{B}} + % [t3:67]
\sqrt{\frac{B}{\mathcal{B}_{noise}}}\right) % [t3:68]
} \le \epsilon_{max}. % [t3:69]
&= \frac{ % [t3:105]
\sum_{i}\frac{\mu_i^2}{\sigma_i} % [t3:106]
}{ % [t3:107]
2 \sqrt{\sum_{i}\sum_{j} % [t3:108]
\begin{cases} % [t3:109]
\frac{\mu_{i}\mu_{j}}{\sigma_{i}\sigma_{j}} & i \neq j \\ % [t3:110]
0 & i = j % [t3:111]
\end{cases} % [t3:112]
H_{i,j} % [t3:113]
} % [t3:114]
\cdot % [t3:115]
\sqrt{\sum_{i} H_{i,i}} % [t3:116]
} \\ % [t3:117]
```

`surge/src/appendix_the4.tex`:

```tex
\mathcal{E}_{i} = sign\left(\frac{\mu_i}{\sigma_i}\right) = sign(\mu_i) % [t4:11]
```

`surge/src/appendix_the5.tex`:

```tex
\begin{equation}\label{eq:S_and_E} % [t5:50]
\begin{aligned} % [t5:51]
S &= \int \left(1 + \frac{\mathcal{B}_{noise}}{B}\right) ds \\ % [t5:52]
E &= \int (\mathcal{B}_{noise} + B) ds % [t5:53]
\end{aligned} % [t5:54]
\end{equation} % [t5:55]
Therefore the conclusion in~\cite{mccandlish2018empirical} % [t5:56]
\begin{equation}\label{eq:e_min_and_s_min} % [t5:57]
\begin{aligned} % [t5:58]
S_{min} &= \int ds \\ % [t5:59]
E_{min} &= \int \mathcal{B}_{noise} ds % [t5:60]
\end{aligned} % [t5:61]
\end{equation} % [t5:62]
```
