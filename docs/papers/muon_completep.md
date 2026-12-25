# Hyperparameter Transfer for Muon under CompleteP: Width, Depth, and Training Length at Small Scale
arXiv 2612.32809v1 · Shane Tarlton · source: references/papers/muon_completep/paper.tex (single content file; `refs.bib` is the bibliography, `figures/` the plots)

Anchor convention: `[P:N]` = `paper.tex:N`, relative to `references/papers/muon_completep/`. $m_d=d/d_\text{base}$, $L_m=L/L_\text{base}$ [P:14-15, P:94-95].

## 1. Scope and setting

- Empirical test of CompleteP transfer with a Muon (hidden matrices) / AdamW (rest) hybrid; 1,242 runs, GPT-style 1.5M-59M parameters, FineWeb-edu [P:26-28]. Small scale: 4M-66M tokens per run [P:88-89].
- Model: nanoGPT, pre-LayerNorm, GELU MLPs with $4\times$ expansion, head dimension 64, tied input/output embeddings, context 128 [P:125-126]. Vocabulary 8,192 [P:128].
- Base shape width 128, depth 2; width sweeps at depth 4, widths 128-1024; depth sweeps at width 128, depths 2-32 [P:158-159].
- Training: 8 base lrs $2^{-10}..2^{-3}$, 1,000 steps unless stated, 2-3 seeds sharing data order for key comparisons [P:159-160]; batch 32 sequences (4,096 tokens), 10% linear warmup then cosine to $0.1\times$ peak, gradient clipping at norm 1.0 [P:137-138].
- The rules are taken from $\mu$P, CompleteP and others and tested; the only derivation is the one-line spectral heuristic, the only fitted law is the width / training-length one [P:413-417].

## 2. Notation and definitions

- Muon/Kimi update for hidden $W\in\mathbb R^{m\times n}$ (`eq:muon`) [P:106-112]: $M_t=\beta M_{t-1}+G_t$, $O_t=\mathrm{NS}_5(G_t+\beta M_t)$, $W_{t+1}=W_t-\eta_t(0.2\sqrt{\max(m,n)}\,O_t+\lambda W_t)$; $\beta=0.95$; NS$_5$ = five quintic Newton-Schulz iterations. The factor gives the update RMS about 0.2, "comparable to AdamW" [P:112-113].
- **Muon-paper rule**: hidden lr $\propto1/m_d$; **spectral rule**: $\propto1/\sqrt{m_d}$ [P:119-120].
- Optimal lr: minimum of a quadratic fit in $\log_2\eta$ through the best grid point and its two neighbours. **Drift**: slope of optimal $\log_2\eta$ against $\log_2$ size (octaves per doubling). **Regret**: val-loss increase from using the smallest model's optimal lr [P:163-167]. Regret includes the base size, a fit artifact of up to 0.008 [P:167]. Success: $|\text{drift}|<0.25$ and mean regret $<0.01$ nats, "conventions, not significance tests" [P:168-169].

## 3. Assumptions

- Spectral heuristic (cited): with full-rank $O_t$, $\|O_t\|_\text{op}\approx1$, so $\|\Delta W\|_\text{op}=\Theta(1)$ for square hidden matrices "suggests" $\eta\propto1/\sqrt{m_d}$ [P:115-117].
- $\mu$P as summarised: hidden init variance $\propto1/m_d$, output logits $\times1/m_d$, attention scaling $1/d_\text{head}$, Adam hidden lr $\times1/m_d$ [P:95-97].
- Converting drift to an implied exponent assumes the hidden-matrix lr dominates [P:604-605].

## 4. Rules / parameterization tables

### 4.1 Displayed CompleteP rules (cited from Dey et al.) [P:98-104]

| quantity | rule | anchor |
|---|---|---|
| residual branch | $h_{\ell+1}=h_\ell+L_m^{-\alpha}f_\ell(h_\ell)$ | [P:99] |
| hidden lr (AdamW) | $\eta_\text{base}\,m_d^{-1}L_m^{\alpha-1}$ | [P:100] |
| hidden Adam $\epsilon$ | $\epsilon_\text{base}\,m_d^{-1}L_m^{-\alpha}$ | [P:101] |
| $\alpha$ | $1$ ("CompleteP") or $\tfrac12$ | [P:104] |

### 4.2 Optimizer groups, `tab:groups` (the parameterization tested) [P:140-156]

$w(m_d)=1/m_d$ (Muon-paper) or $1/\sqrt{m_d}$ (spectral) [P:142-143]; multipliers relative to the base model. "AdamW rows follow the CompleteP reference implementation exactly" [P:143].

| parameter role | optimizer | lr | weight decay $\lambda$ | Adam $\epsilon$ | anchor |
|---|---|---|---|---|---|
| embeddings (tied with unembedding) | AdamW | $\eta$ | $\lambda$ | $\epsilon/m_d$ | [P:150] |
| hidden weights (attention, MLP) | Muon | $\eta\,w(m_d)L_m^{\alpha-1}$ | $\lambda/w(m_d)$ | none | [P:151] |
| hidden LayerNorm gains, biases | AdamW | $\eta L_m^{\alpha-1}$ | 0 | $\epsilon\,m_d^{-1}L_m^{-\alpha}$ | [P:152] |
| final LayerNorm | AdamW | $\eta$ | 0 | $\epsilon/m_d$ | [P:153] |

- Muon set: attention Q/K/V, attention output, both MLP matrices; Q, K, V orthogonalised as separate blocks; embeddings, LN gains and biases use AdamW with $\beta=(0.9,0.95)$ [P:134-135].
- Weight decay: decoupled, i.e. multiplied by the lr (`eq:muon` [P:109]; `tab:wd` calls this "coupled" [P:368]), $\lambda_\text{base}=0.1$, "scaled so that $\eta\lambda$ is constant in width" [P:136-137]. So (our product of [P:151]) hidden $\eta\lambda\propto L_m^{\alpha-1}$.
- Init and forward (background summary of $\mu$P / CompleteP; the setup does not restate them): hidden init variance $\propto1/m_d$, logits $\times1/m_d$, $1/d_\text{head}$ [P:95-97]; residual $L_m^{-\alpha}$ [P:99].

### 4.3 Width rules compared, per role

Only $w(m_d)$ differs; all AdamW groups are identical under both rules [P:457-458]. Arithmetic of the resulting Muon step is in 9b.

| rule | hidden Muon lr | status / source |
|---|---|---|
| Muon-paper ("AdamW $\mu$P width table") | $\propto1/m_d$ | cited (Essential AI) [P:119-120]; recommended [P:626] |
| spectral | $\propto1/\sqrt{m_d}$ | cited (Zheng et al.; heuristic [P:115-118]) |
| standard parameterization | unscaled | control [P:201-202] |

### 4.4 Depth rules compared (hidden Muon lr, residual)

| variant | residual | Muon lr depth factor | anchor |
|---|---|---|---|
| CompleteP $\alpha=1$ | $L_m^{-1}$ | none | [P:249-250] |
| $\alpha=\tfrac12$ | $L_m^{-1/2}$ | $L_m^{-1/2}$ | [P:104, P:251] |
| "$\mu$P only ($\alpha=0$)" | no residual scaling | none | [P:252-254] |

Proxy: "tune on a proxy with at least 4 layers" [P:261-262], an empirical recommendation.

### 4.5 Training length (measured / fitted, not a rule of the parameterization)

- Fitted law per width rule, $m=\text{width}/128$, $t=\log_2(T/1000)$ [P:416-417]: $\log_2\eta^*=a+bt+qt^2+(d+st)\log_2m$. Fit to seed-level optima at depth 4, 28 per rule [P:413-414]. $a$ is not reported.
- Coefficients, `tab:law`, 90% bootstrap intervals [P:440-443]:

| coefficient | Muon-paper | spectral |
|---|---|---|
| $b$ | $-1.02$ [$-1.12,-0.77$] | $-1.13$ [$-1.36,-0.89$] |
| $q$ | $+0.049$ [$-0.001,0.079$] | $+0.071$ [$0.016,0.118$] |
| $d$ (width drift at 1k) | $+0.05$ [$0.00,0.20$] | $-0.35$ [$-0.47,-0.11$] |
| $s$ (drift per doubling of steps) | $+0.015$ [$-0.049,0.052$] | $+0.096$ [$0.004,0.155$] |

- No batch, token, heads or experts rule. A tokens-per-parameter form fits equally well [P:426-427].

## 5. Theorems, lemmas, propositions, corollaries

None.

## 6. Derivation logic / heuristics

1. $\|\Delta W\|_\text{op}=\Theta(1)$ with unit-norm $O_t$ and Kimi scaling $\sqrt{\max(m,n)}$ gives $\eta\propto1/\sqrt{m_d}$ [P:115-118]; the paper contrasts this with the $1/m_d$ used by Essential AI up to four billion parameters [P:119].
2. Cited rivals: Qiu et al. report that Kimi scaling with the Adam $\mu$P factor $1/m_d$ transfers poorly [P:118] and prescribe $\eta\propto\sqrt{d_\text{out}/d_\text{in}}$ with independent decay [P:581] (width-free for hidden matrices; the paper does not say which update it multiplies); Zheng et al. give $1/\sqrt{m_d}$ [P:117].
3. Implied exponent $x$ in $\eta_\text{hidden}\propto m_d^x$: rule exponent plus drift; $x\approx-0.91$ at 1k steps [P:210-211]; $-0.88$ vs $-0.61$ (the two rules) at 4k [P:605-606].
4. Proposed mechanism: hidden matrices tolerate relatively larger lrs at width as training lengthens [P:457-460]; the transaction data "weakly argues against" it [P:461, P:527-528].

## 7. Empirical claims (all measured; FineWeb-edu unless stated)

Coordinate check, mean $|h|$ after 9 updates at lr $2^{-6}$, width exponent at depth 2 up to width 2048 [P:179-192]: no $\mu$P $+0.92$; CompleteP+Muon $-0.17$ (Muon-paper), $0.00$ (spectral). Depth exponent at width 128: $\mu$P without residual scaling $+0.96$, $\alpha=\tfrac12$ $-0.04$, $\alpha=1$ $-0.05$; branch outputs under $\alpha=\tfrac12$ $-0.33$ (attention), $-0.44$ (MLP) [P:183-186].

**Width, 1k steps, depth 4** (`tab:transfer` [P:233-236]; Muon rules widths 128-1024 with 2 seeds, others 128-512 with 1 seed [P:224-225]):

| variant | drift | mean regret | worst | anchor |
|---|---|---|---|---|
| CompleteP+Muon, $1/m_d$ | $+0.03$ (seeds $+0.03,+0.05$) | 0.006 | 0.008 | [P:233, P:680-681] |
| CompleteP+Muon, $1/\sqrt{m_d}$ | $-0.35$ (seeds $-0.39,-0.32$) | 0.011 | 0.024 | [P:234, P:682-683] |
| standard param. + Muon | $-0.58$ | 0.073 | 0.170 | [P:235] |
| CompleteP + AdamW (control) | $+0.06$ | 0.000 | 0.000 | [P:236] |

- Spectral optimum $-5.34\to-6.32$ in $\log_2\eta$, widths 128 to 1024 [P:206]. No $\mu$P: $-6.27,-7.33,-7.43$ at 128, 256, 512; tuned per width it reaches 4.687 vs CompleteP's 4.703 at width 512 [P:201-203]. Gap in $|\text{drift}|$ 0.32 vs seed spread 0.034 [P:208].

**Depth, width 128, 1k steps**, scored from 4 layers, depths 4-32 (`tab:transfer` [P:238-241]; 2 seeds Muon, 1 AdamW):

| variant | drift | mean regret | worst | per seed |
|---|---|---|---|---|
| $\alpha=1$ + Muon | $+0.04$ | 0.004 | 0.006 | $+0.01,+0.08$ [P:697-698] |
| $\mu$P only + Muon | $+0.04$ | 0.006 | 0.008 | $+0.03,+0.06$ [P:699-700] |
| $\alpha=\tfrac12$ + Muon | $+0.25$ | 0.008 | 0.020 | $+0.23,+0.28$ [P:701-702] |
| $\alpha=1$ + AdamW | $+0.17$ | 0.016 | 0.050 | [P:241] |

- From a 2-layer base $\alpha=1$: mean regret 0.009, worst 0.014 [P:260]. Block change $\|f_\ell(\theta_T)-f_\ell(\theta_0)\|/\|f_\ell(\theta_0)\|$ falls as $L^{-0.97}$ ($\alpha=\tfrac12$) and $L^{-0.24}$ ($\alpha=1$), 1 seed [P:264-267].
- Zero-shot 512w x 16L, 2k steps, lr tuned at 128w x 2L [P:293]: transferred lr 4.238, half 4.261, double 4.318; standard param.+Muon 4.52, CompleteP+AdamW 4.69 [P:284-287].

**Training length** [P:303-341]:

- Optimal $\log_2\eta$ at width 128: $-5.35$ (1k), $-7.29$ (4k), $-7.93$ (8k), $-8.37$ (11k): about $-0.86$ octaves per doubling of steps [P:306-307].
- Drift 1k to 4k: Muon-paper $+0.01\to+0.12$ ($+0.11\pm0.04$), spectral $-0.32\to-0.11$ ($+0.21\pm0.06$) [P:310-311]. Pooled slope per doubling of steps $+0.080\pm0.021$ (1k-4k, 10 fits), $+0.057\pm0.019$ with 8k (12 fits); SEs "optimistic" [P:312-314].
- Widths 128-256 only, to 11k (3 seeds at 8k, 2 at 11k): slope $+0.04\pm0.03$ (1k-4k), $+0.01\pm0.07$ (4k-11k), no trend [P:319-321].
- Best loss, spectral minus Muon-paper: $+0.037$ (1k, w512, 2 seeds), $-0.002$ (4k, w512; seeds $+0.002..-0.007$), $-0.009$ (8k, w512, 1 seed), $-0.004$ (8k, w256), $-0.007$ (11k, w256); 6 of 6 seed pairs favour spectral at 8k-11k by 0.00005-0.0097; seed-to-seed 0.003-0.005 [P:326-333]. "Suggestive rather than established" [P:333].
- Leave-one-seed-out error of the law 0.084 (Muon-paper), 0.120 (spectral) octaves; spectral drift reaches 0 near 12k steps [P:422-426].

**Weight-decay coupling**, 1k steps, widths 128-512, 2 seeds (`tab:wd` [P:368-371]); independent decay $\lambda_0/m_d$, $\lambda_0$ matched at the base lr [P:351-353]:

| rule | decay | drift | loss w512 |
|---|---|---|---|
| Muon-paper | $\eta\lambda$ const | $+0.01$ | 4.703 |
| Muon-paper | independent | $-0.04$ | 4.727 |
| spectral | $\eta\lambda$ const | $-0.32$ | 4.740 |
| spectral | independent | $-0.45$ | 4.750 |

**Variants** (2-3 seeds; tuned NorMuon comparison at width 256, 1k steps [P:295-296]) [P:396-408]: width drift NorMuon $+0.07$, Polar Express $0.00$; depth $+0.01,+0.04$. Tuned NorMuon minus Muon at depth 4 / 8 / 16 / 32: $+0.004\pm0.001$, $-0.010\pm0.002$, $-0.015\pm0.003$, $-0.007\pm0.007$ (2 seeds).

**TabFormer** (synthetic transactions, 290 runs, widths 128-1024, depths 4-16, 1k-16k steps [P:472-473]; 2 seeds, some cells 1 [P:599-600]). Registered (held-out users): 3 of 8 predictions held [P:476-497]; Muon-paper width drift $-0.03,+0.58,+0.32,+2.69$ (1k-16k) [P:490], on a metric that locates optima only to about an octave [P:503-505]. Exploratory (training users) [P:516-523]: Muon-paper per-seed $-0.02,-0.17$ (1k), $-0.09,+0.05$ (4k); spectral $-0.38,-0.36$ (1k); $\alpha=1$ depth $-0.03$; $b=-1.38\pm0.15$, spectral $s=+0.03\pm0.05$.

**AdamW control tuning**: warmup 25%, $\beta_2=0.99$ [P:650-651]. Telescoping $(\eta,\lambda)$ search did not converge [P:664-667].

## 8. Reference code pointers

- https://github.com/starlton/muon-completep-transfer, library `cpmuon` (`pip install cpmuon`), `paper/make_figures.py`, `paper/fit_law.py`, `paper/analyze_v8.py` [P:636-639]. No code in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

- VERIFIED (label vs formula): "$\mu$P only ($\alpha=0$)" [P:239] applies no depth factor to the hidden lr [P:253-254], but $\alpha=0$ in $L_m^{\alpha-1}$ [P:100, P:151] gives $L_m^{-1}$. The formulas are offered for $\alpha\in\{1,\tfrac12\}$ only [P:104]; the variant is not a member of `tab:groups`, and its LN lr and $\epsilon$ depth factors are unstated.
- VERIFIED (contradiction): the depth 3-4 optima are said to be "$-5.2$ to $-5.4$" [P:258-259]; at depth 3 five of six per-seed values lie outside (all but $-5.37$; seed means $-5.54,-5.47,-5.54$; full depth 3-4 range $-5.71$ to $-5.09$) [P:697-702].
- VERIFIED (recomputation): "our 1k-4k drift slope" is said to give $x\approx-0.65$ to $-0.54$ [P:344-345]; $-0.91+4.6\times0.080=-0.54$, but $-0.65$ needs $0.057$, the slope including the 8k point [P:313-314].
- SUSPECTED (scope): Muon-paper drift within $\pm0.2$ "at every training length we tested" [P:376] holds for FineWeb only; TabFormer's registered metric gives $+2.69$ [P:490], itself unresolved [P:503-505].
- SUSPECTED (tension): "the width drift of both rules rises with training length" [P:310] vs the law's Muon-paper $s=+0.015$, not detectably nonzero [P:420-421] (1k-4k vs 1k-11k data).

### 9b. Discrepancies between this paper and our files

- Effective Muon step (our arithmetic from [P:109, P:151]), coefficient of $O_t$: $c=0.2\sqrt{\max(m,n)}\,\eta_\text{base}\,w(m_d)L_m^{\alpha-1}$. For every hidden matrix $\max(m,n)\propto d$ ($d$ for the attention blocks, $4d$ for the MLP), independent of depth. Muon-paper rule: $c\propto m_d^{-1/2}L_m^{\alpha-1}$, entry RMS $0.2\eta\propto m_d^{-1}$ (as AdamW $\mu$P). Spectral rule: $c\propto m_d^{0}L_m^{\alpha-1}$, entry RMS $\propto m_d^{-1/2}$. With full-rank $O_t$, $c=\|\Delta W\|_\text{op}$, so only the spectral rule meets [P:116-117]; the Muon-paper rule's step shrinks as $m_d^{-1/2}$.
- `tests/references.py:98-101` (`MUON_SPECTRAL`, coefficient of $UV^\top$: hidden width exponent 0) agrees with $c\propto m_d^0$ of the spectral rule; `tests/references.py:103-106, 170-175` records the Kimi/Moonlight factor at fixed $\eta$ and the disagreement this paper's two rules bear on.
- `docs/findings.md:584-588` and `:617` say the engine wants RMS-matched Muon's hidden lr $\propto n^{-1/2}$ (the spectral rule); the paper measures the $1/m_d$ rule transferring better at 1k steps and the gap closing with training length [P:326-335]. Differing regime (finite horizon), not yet a resolved disagreement.
- `docs/research/preconditioned_transfer.md:134` and `docs/papers/precond_transfer.md:209` record that Kimi scaling with "Adam $\mu$P for Muon" ($1/d_\text{in}$) fails to transfer; this paper finds it transfers (measured at 1k [P:199-200]; claimed to 11k [P:376-377, P:421-422]).
- `docs/papers/completep.md` §4.1: the AdamW rows of `tab:groups` match its lr and $\epsilon$ cells; differences: tied embeddings here (untied there), a final-LN $\epsilon/m_d$ row with no counterpart there, and $\lambda$ on embeddings stated here.
- Gaps (unstated in the TeX): embedding init variance and $\sigma_\text{base}$; $\epsilon_\text{base}$; weight decay of the AdamW-control hidden weights; whether Q/K/V blocks are per head or $d\times d$ [P:135]; depth factors of the "$\mu$P only" variant; effect of the gradient clip [P:138] on transfer.
- No file of ours cites arXiv 2612.32809.
- Engine comparison (`MUON_COMPLETEP_SPECTRAL`, `MUON_COMPLETEP_MUON_PAPER`, `tests/test_mlp_width.py`): the engine's hidden Muon coefficient on $O_t$ is $n^0$, i.e. a written lr $\propto m_d^{-1/2}$ in front of $0.2\sqrt{\max(m,n)}$: the spectral rule agrees. The Muon-paper rule ($1/m_d$) disagrees by $n^{-1/2}$: an empirical short-horizon preference (differing regime), not derived; the paper's own fit has the gap closing with steps [P:440-443]. $\alpha=1$ with no depth factor on Muon's lr [P:249-250] is the engine's derived branch (`SPECTRAL_WD` tests the same cell).

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`muon_completep/paper.tex`:

```tex
\newcommand{\md}{m_d} % [P:14]
\newcommand{\Lm}{L_m} % [P:15]
\paragraph{Width and depth parameterization.} Let $\md = d/d_{\text{base}}$ be the width multiplier and % [P:94]
$\Lm = L/L_{\text{base}}$ the depth multiplier. $\mu$P~\citep{yang2022tp5} initializes hidden weights with variance % [P:95]
$\propto 1/\md$, multiplies output logits by $1/\md$, uses $1/d_{\text{head}}$ attention scaling, and, for Adam, scales % [P:96]
hidden learning rates by $1/\md$. CompleteP~\citep{dey2025completep} adds a residual multiplier and depth factors: % [P:97]
h_{\ell+1} = h_\ell + \Lm^{-\alpha} f_\ell(h_\ell), \qquad % [P:99]
\eta_{\text{hidden}} = \eta_{\text{base}}\, \md^{-1} \Lm^{\alpha-1}, \qquad % [P:100]
\epsilon_{\text{hidden}} = \epsilon_{\text{base}}\, \md^{-1} \Lm^{-\alpha}, % [P:101]
with $\alpha=1$ (``CompleteP'') or $\alpha=\tfrac12$ (the $\sqrt{L}$ scaling of earlier depth-$\mu$P work). % [P:104]
M_t = \beta M_{t-1} + G_t,\quad O_t = \mathrm{NS}_5(G_t + \beta M_t),\quad % [P:108]
W_{t+1} = W_t - \eta_t\big(0.2\sqrt{\max(m,n)}\, O_t + \lambda W_t\big), % [P:109]
where $\mathrm{NS}_5$ is five quintic Newton--Schulz iterations approximating the orthogonal polar factor, $\beta=0.95$, % [P:112]
and the factor $0.2\sqrt{\max(m,n)}$ gives the update an RMS of about 0.2, comparable to AdamW~\citep{liu2025muonscalable}. % [P:113]
\paragraph{Which width rule for Muon?} Under~\eqref{eq:muon} with a full-rank $O_t$, $\|O_t\|_{\text{op}}\approx 1$, so the % [P:115]
spectral condition for feature learning~\citep{yang2023spectral}, $\|\Delta W\|_{\text{op}} = \Theta(1)$ for square hidden % [P:116]
matrices, suggests $\eta \propto 1/\sqrt{\md}$. \citet{zheng2026spectral} derive exactly this for Kimi-scaled Muon, and % [P:117]
\citet{qiu2025matrix} report that Kimi scaling combined with the Adam $\mu$P factor $1/\md$ transfers poorly. In contrast, % [P:118]
\citet{essential2025muon} combine Kimi-scaled Muon with $\mu$P successfully at up to four billion parameters. We call these the % [P:119]
\emph{Muon-paper rule} ($1/\md$) and the \emph{spectral rule} ($1/\sqrt{\md}$) and compare them directly. % [P:120]
\paragraph{Optimizer.} Hidden matrices (attention Q/K/V, attention output, both MLP matrices) use Muon~\eqref{eq:muon}, with % [P:134]
Q, K and V orthogonalized as separate blocks; embeddings, LayerNorm gains and biases use AdamW with $\beta=(0.9,0.95)$. % [P:135]
\Cref{tab:groups} lists every group's multipliers. Weight decay is decoupled with $\lambda_{\text{base}}=0.1$, scaled so that % [P:136]
$\eta\lambda$ is constant in width. The schedule is 10\% linear warmup then cosine decay to $0.1\times$ the peak; batch % [P:137]
\caption{Optimizer groups and their multipliers relative to the base model. $w(\md)$ is $1/\md$ (Muon-paper rule) or % [P:142]
$1/\sqrt{\md}$ (spectral rule). AdamW rows follow the CompleteP reference implementation exactly.} % [P:143]
Embeddings (tied with unembedding) & AdamW & 1 & $\lambda$ & $\epsilon/\md$ \\ % [P:150]
Hidden weights (attention, MLP) & Muon & $w(\md)\,\Lm^{\alpha-1}$ & $\lambda / w(\md)$ & -- \\ % [P:151]
Hidden LayerNorm gains, biases & AdamW & $\Lm^{\alpha-1}$ & 0 & $\epsilon\,\md^{-1}\Lm^{-\alpha}$ \\ % [P:152]
Final LayerNorm & AdamW & 1 & 0 & $\epsilon/\md$ \\ % [P:153]
the mean over all sizes (including the base size, where it is a small fit artifact of up to 0.008) and the worst case. % [P:167]
Optima on the edge of the grid are flagged and excluded from fits. We treat $|\text{drift}| < 0.25$ and mean regret % [P:168]
$< 0.01$ nats as successful transfer; these thresholds are conventions, not significance tests. % [P:169]
The spectral rule drifts by $-0.35$: its optimum falls from $-5.34$ to $-6.32$ in $\log_2\eta$ between widths 128 and 1024. % [P:206]
for the spectral rule; the gap in $|\text{drift}|$ is $0.32$, against a seed-to-seed spread of $0.034$ (two seeds per rule, % [P:208]
worst 0.024. If both rules are read as measurements of the same underlying exponent $x$ in % [P:210]
$\eta_{\text{hidden}}\propto \md^{x}$, the data imply $x\approx -0.91$ at 1{,}000 steps. \Cref{sec:length} shows that this % [P:211]
Width & CompleteP + Muon, Muon-paper rule ($1/\md$) & $+0.03$ & 0.006 & 0.008 \\ % [P:233]
& CompleteP + Muon, spectral rule ($1/\sqrt{\md}$) & $-0.35$ & 0.011 & 0.024 \\ % [P:234]
& Standard parameterization + Muon & $-0.58$ & 0.073 & 0.170 \\ % [P:235]
& CompleteP + AdamW (control) & $+0.06$ & 0.000 & 0.000 \\ % [P:236]
Depth & CompleteP $\alpha=1$ + Muon & $+0.04$ & 0.004 & 0.006 \\ % [P:238]
& $\mu$P only ($\alpha=0$) + Muon & $+0.04$ & 0.006 & 0.008 \\ % [P:239]
& CompleteP $\alpha=\tfrac12$ + Muon & $+0.25$ & 0.008 & 0.020 \\ % [P:240]
& CompleteP $\alpha=1$ + AdamW (control) & $+0.17$ & 0.016 & 0.050 \\ % [P:241]
\Cref{fig:depth}a shows the optimal learning rate against depth for two seeds. With CompleteP $\alpha=1$ and no depth factor % [P:249]
on Muon's learning rate, the optimum is flat from 4 to 32 layers (per-seed drift $+0.01$ and $+0.08$; mean regret 0.004). % [P:250]
With $\alpha=\tfrac12$, whose hidden learning rate is scaled by $\Lm^{-1/2}$, the optimum rises steadily % [P:251]
($+0.23$ and $+0.28$ per doubling), though its regret stays small at these depths (mean 0.008, worst 0.020). $\mu$P without % [P:252]
residual scaling ($\alpha=0$) also transfers the learning rate ($+0.03$, $+0.06$); like $\alpha=1$, it applies no depth % [P:253]
factor to the hidden learning rate. This is consistent with the hidden-learning-rate depth factor deciding transfer for % [P:254]
All variants share a shift of about half an octave between depth 2 and depth 3--4 (\cref{fig:depth}a, shaded): a 2-layer % [P:258]
model's optimum ($-5.8$) sits below the deeper models' ($-5.2$ to $-5.4$). The AdamW control shows the same shift. Scored % [P:259]
First, the optimal learning rate falls with training length: at width 128 it moves from $-5.35$ (1k steps) to $-7.29$ (4k) % [P:306]
$-7.93$ (8k) and $-8.37$ (11k), about 0.86 octaves per doubling of steps (\cref{fig:length}b). For CompleteP + Muon, a learning rate % [P:307]
Second, the width drift of both rules rises with training length (\cref{fig:length}a). From 1k to 4k steps the Muon-paper % [P:310]
rule moves from $+0.01$ to $+0.12$ ($+0.11 \pm 0.04$) and the spectral rule from $-0.32$ to $-0.11$ ($+0.21 \pm 0.06$). % [P:311]
Fitting $\text{drift} = s \log_2(\text{steps}) + c_{\text{rule}}$ with a separate offset per rule gives % [P:312]
$s = +0.080 \pm 0.021$ per doubling of steps over 1k--4k (10 fits), and $s = +0.057 \pm 0.019$ including the % [P:313]
8k point (12 fits). These standard errors are optimistic: each drift comes from three widths, the width-128 runs are % [P:314]
1k-step runs. If our 1k--4k drift slope continued unchanged, 4.6 more doublings from $x\approx-0.91$ at 1k steps would % [P:344]
give $x\approx-0.65$ to $-0.54$, close to their $-0.5$. Our 11k-step runs, about 11$\times$ our shortest, already favour % [P:345]
Muon-paper ($1/\md$) & coupled ($\eta\lambda$ constant) & $+0.01$ ($-0.03$, $+0.05$) & 4.703 \\ % [P:368]
Muon-paper ($1/\md$) & independent ($\propto 1/\md$) & $-0.04$ ($-0.06$, $-0.03$) & 4.727 \\ % [P:369]
Spectral ($1/\sqrt{\md}$) & coupled ($\eta\lambda$ constant) & $-0.32$ ($-0.28$, $-0.37$) & 4.740 \\ % [P:370]
Spectral ($1/\sqrt{\md}$) & independent ($\propto 1/\md$) & $-0.45$ ($-0.38$, $-0.52$) & 4.750 \\ % [P:371]
For practitioners: the Muon-paper rule's per-seed drift stayed within about $\pm0.2$ at every training length we tested, so % [P:376]
\log_2\eta^*(m,T) = a + b\,t + q\,t^2 + (d + s\,t)\log_2 m, \qquad t=\log_2(T/1000),\quad m = \text{width}/128 . % [P:416]
change in that drift per doubling of steps (\cref{tab:law}, \cref{fig:law}). For the Muon-paper rule, $s=+0.015$ (90\% % [P:420]
bootstrap interval $-0.049$ to $0.052$): its width drift does not detectably change with training length, so it transfers % [P:421]
$d$ (width drift at 1k) & $+0.05$ & $0.00$ to $0.20$ & $-0.35$ & $-0.47$ to $-0.11$ \\ % [P:442]
$s$ (drift change per doubling) & $+0.015$ & $-0.049$ to $0.052$ & $+0.096$ & $0.004$ to $0.155$ \\ % [P:443]
P1 & 1/$\md$ rule: $|$width drift$|<0.25$ at every length & $-0.03$, $+0.58$, $+0.32$, $+2.69$ (1k--16k) & refuted \\ % [P:490]
$\eta\propto\sqrt{d_{\text{out}}/d_{\text{in}}}$ with independent weight decay; \citet{zheng2026spectral} derive spectral % [P:581]
the AdamW $\mu$P width table for Muon's hidden learning rate (with Kimi update scaling), use $\alpha=1$ with no depth factor % [P:626]
```
