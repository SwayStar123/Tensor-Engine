# Scaling Optimal LR Across Token Horizons
arXiv 2409.19913v3 · Johan Bjorck, Alon Benhaim, Vishrav Chaudhary, Furu Wei, Xia Song · source: references/papers/token_horizons/main.tex (the only `\documentclass` file; it `\input`s `text/abstract`, `intro`, `background`, `experiments1`..`experiments4`, `related`, `discussion` at main.tex:58-67 and `text/appendix` at main.tex:72; ICLR 2025 style, `\iclrfinalcopy` main.tex:54)

Anchor convention: `[X:N]` = `references/papers/token_horizons/text/X.tex:N` (e.g. `[experiments1:98]`); `[main:N]` = `main.tex:N`. Macros (main.tex:19-22): `\scinot{a}{b}` $=a\times10^{b}$; `\scinotmath` the same in math mode; `\optlr` $=LR^*$; `\e{a}{b}` $=a\times10^{b}$. `\johan`, `\alon`, `\later` are no-ops (comments in the source).

Fitted vs derived, at a glance:

| item | status |
|---|---|
| $LR^*(D)=B\,D^{-\beta}$ per model | fitted (least squares in log-log to the quadratic-fit minimisers) |
| $LR^*(N,D)=C\,N^{-\alpha}D^{-\beta}$ with $C\sim1.55\times10^{-3}$, $\alpha\sim0.23$, $\beta\sim0.32$ | fitted (Huber loss, BFGS, models $\ge$760M); the *functional form* is "mathematically derived" from the observation that log-log lines are parallel in both $N$ and $D$ (appendix) |
| rule of thumb $LR^*(D_2)\approx LR^*(D_1)(D_2/D_1)^{-0.32}$ | fitted exponent (the $\beta$ above) |
| Llama-1 case study $B=8.29\times10^{-4}$, $\beta=0.3$ | fitted |
| depth variant $LR^*(n_\text{layer},D)=C\,n_\text{layer}^{-\alpha}D^{-\beta}$ | proposed (substitution $N\propto n_\text{layer}d_\text{model}^2$), not tested |
| $LR(BS,D)=f(BS)\,D^{-\beta}$ | suggested by two batch sizes, "roughly parallel" fits |

No theorem or proof of any scaling law exists in the paper; everything is empirical.

## 1. Scope and setting

- Architecture: GPT-3 family (Table 2.1 of Brown et al. 2020) of sizes 50M, 125M, 350M, 760M, 1.3B, 2.7B [experiments1:16]; with qk-norm (Dehghani et al.) [experiments1:16]. Extra: Llama-1 architecture (RMSNorm, RoPE, ...) on the 50M model and a 7B Llama-1 model [experiments1:105, experiments4:6, appendix:128, 194]. A $\mu$P parameterization of the 50M model [experiments2:6].
- Data/codebase: RefinedWeb ($\approx600$B tokens), Megatron [experiments1:16].
- Optimizer: Adam, $\beta_1=0.9$, $\beta_2=0.95$, weight decay $0.1$, grad clip $1.0$, cosine decay to $0.1\times$ max LR, warmup $\max(1000,0.01\times\text{train iters})$, context $2048$, batch $524288$ tokens (Table `table:hps_appendix`, section 4.3).
- Scaling axis: token horizon $D$ (total tokens seen, "some of which might be duplicate" [background:5]); model size $N$ secondarily ("only present some preliminary results" [intro:19]); batch size in one two-point experiment. "LR" means the largest LR of the run (a schedule is used) [experiments1:16].
- All empirical. Over $250$ training runs [intro:19]. The paper does not derive any exponent from theory.

## 2. Notation and definitions

- $D$: token horizon; $N$: model size (parameter count) (notation from Kaplan et al.) [background:5].
- $LR^*(D)$: optimal LR for token horizon $D$ for a fixed architecture and training recipe [experiments1:95]; $LR^*(N,D)$ in the joint law.
- Power laws are of the form $F(X)=A\,X^{\alpha}$ with $\alpha,A$ fitted [background:5]. Goodness of fit: $R^2$ [background:5].
- $BS$: batch size (tokens) [experiments2:61]. In the Llama case study and Eq. 1, $B$ is the *prefactor* of the power law (not batch size): $LR^*(D)=B\,D^{-\beta}$.
- Quadratic fit (per horizon): "a second-degree polynomial in $\log(LR)$" of final validation loss; $LR^*$ is its minimiser [experiments1:54].
- $C$ (joint law): "the ideal learning rate for a model of size $1B$ and token horizon $1B$", may depend on batch size, vocabulary and tokenization [experiments3:28].
- $\mu(LR^*),\sigma(LR^*)$: bootstrap mean and standard deviation [experiments2:25, 45-47].

## 3. Assumptions

- Functional form assumed for each architecture/recipe: constants $B,\beta$ "independent of $D$" [experiments1:100].
- Joint law derivation assumes (from the log-log plots) that the slope in $\log D$ is independent of $N$, and the slope in $\log N$ is independent of $D$ [appendix:286-288].
- Validity range: joint law "valid in the regime of large models ($\ge$ 760M parameters)" because the smaller models (mainly 50M, 125M) show larger $\beta$ [experiments3:33].
- Held-out evaluation of transfer: constants fitted on horizons 25B, 50B, 100B and used to predict longer horizons [experiments1:107].
- Fixed batch size $0.5$M tokens for all models unless stated [experiments1:16]; the optimum depends on batch size [experiments2:61].
- Limitations stated [discussion:7]: horizons only to about 800B tokens; model-size dependence only scratched; MoE, width vs depth, attention variants, SSMs, repeated tokens, weight decay, LR schedules and multimodality not studied.

## 4. Rules / scaling-law tables

### 4.1 Per-model law

$$LR^*(D)=B\,D^{-\beta}\qquad[\text{experiments1:98, eq:powerlaw}]$$
$$\log\big[LR^*(D)\big]=\log B-\beta\log D\qquad[\text{experiments1:103, eq:logpowerlaw}]$$
fitted by least squares on the quadratic-fit minimisers $LR^*$ at each horizon [experiments1:105]. Fitted $\beta$ and $R^2$ per model size, Table `table:r2_scaling` [appendix:59-76]:

| Model size | $R^2$ | $\beta$ |
|---|---|---|
| 2.7b | 0.9973 | 0.4184 |
| 1.3b | 0.9898 | 0.3171 |
| 760m | 0.9763 | 0.3155 |
| 350m | 0.9607 | 0.3799 |
| 125m | 0.9895 | 0.6531 |
| 50m | 0.9977 | 0.7029 |

Caption: "The $\beta$s are relatively similar for models $\ge$ 350m, but are larger for the smallest models." The intermediate prefactors $B$ per model are not tabulated (only plotted). Fixed-token (repeated-data) variant: same scaling slope observed on the 50M model with 25B unique tokens [appendix:136-150].

Llama-1 architecture (7B-model small-scale experiments, horizons 25B, 50B, 100B): $B=8.29\times10^{-4}$ and $\beta=0.3$ [experiments4:6]; table `table:7b_fit` [appendix:213-229]:

| Token horizon | Optimal LR |
|---|---|
| 25B | $3.4\times10^{-4}$ |
| 50B | $2.8\times10^{-4}$ |
| 100B | $2.3\times10^{-4}$ |
| 1T (using Eq. 1) | $1.15\times10^{-4}$ |
| 1T (using Eq. 3) | $1.1\times10^{-4}$ |

Real Llama-1 LR $3\times10^{-4}$; "too large by a factor of $>2.5$"; the estimated penalty $\Delta L=L(D{=}100\text{B},LR^*)-L(D{=}100\text{B},2.6\,LR^*)=0.027$ is an upper bound [experiments4:6]. (The "$2.6\,LR^*$" matches $3\times10^{-4}/1.15\times10^{-4}=2.61$; with $LR^*=1.04\times10^{-4}$ it would be $2.88$, see 9a item 2.)

### 4.2 Joint law in $N$ and $D$ (Eq. 3)

$$LR^*(N,D)=C\,N^{-\alpha}D^{-\beta}\qquad[\text{experiments3:26, eq:scaling\_law}]$$
Fitted to the 760m, 1.3B, 2.7B models with the 7B Llama-1 model as held-out validation; Huber loss with $\delta=1\times10^{-3}$, BFGS, "similar to Hoffmann et al."; RMSE $=2.2\times10^{-5}$, validation $R^2=0.978$ [experiments3:28]:
$$C\sim1.55\times10^{-3},\qquad\alpha\sim0.23,\qquad\beta\sim0.32\qquad[\text{experiments3:31, eq:final\_numbers}]$$
Units: $C$ is the LR at $N=D=1$B, so $N,D$ enter in billions [experiments3:28]. Note [experiments3:47]: the 7B model uses the Llama architecture and the other points GPT-3; the experiment "demonstrates that the scaling laws have predictive power across model architectures".

### 4.3 Rule of thumb and depth variant [discussion:19-23]

For models $\gtrsim760\text{M}$ use $\beta=0.32$: with the optimal LR $LR^*(D_2)$ found at a short horizon $D_2$ and a long horizon $D_1$,
$$LR^*(D_2)\approx LR^*(D_1)\Big(\frac{D_2}{D_1}\Big)^{-0.32}\qquad[\text{discussion:21}]$$
"this methodology has no overhead over current practices". With ample compute, fit the constants of Eq. 1 from several short horizons with quadratic fits. For methods with zero-shot width transfer ($\mu$P, Everett et al.), "we recommend using an adjustment of Eq. 3 ($N\propto n_\text{layer}d_\text{model}^2$) which yields the formula $LR^*(n_\text{layer},D)=C\,n_\text{layer}^{-\alpha}D^{-\beta}$. Then $C$ needs to be found using the usual $\mu$P sweep for LR with small width, depth and horizon. This allows hyperparameter transfer of LR across depth." [discussion:23].

### 4.4 Setup tables (exact)

Table `table:hps_appendix` [appendix:7-27]: weight decay $0.1$; grad clip norm $1.0$; LR schedule cosine; Adam $\beta_1=0.9$; Adam $\beta_2=0.95$; context length $2048$; batch size (tokens) $524288$; warmup steps $\max(1000,0.01\times\text{train iters})$; min LR $0.1\times$ max LR. "Hyperparameters not listed here follow defaults in the Megatron codebase."

Table `table:param` [appendix:29-49] (GPT-3 architectures and base LRs):

| Model | params | layers | $d_\text{model}$ | heads | Base LR |
|---|---|---|---|---|---|
| Tiny | 50M | 8 | 512 | 8 | $8\times10^{-4}$ |
| Small | 125M | 12 | 768 | 12 | $6\times10^{-4}$ |
| Medium | 350M | 24 | 1024 | 16 | $3\times10^{-4}$ |
| Large | 760M | 24 | 1536 | 16 | $2.5\times10^{-4}$ |
| 1.3B | 1.3B | 24 | 2048 | 16 | $2\times10^{-4}$ |
| 2.7B | 2.7B | 32 | 2560 | 32 | $1.6\times10^{-4}$ |
| 6.7B | 6.7B | 32 | 4096 | 32 | $1.2\times10^{-4}$ |

LR grids: base LR $\times\{0.25,0.5,1,2,4\}$ [experiments1:54, 58]; 350m: $\{7.5\text{e-}5,1.5\text{e-}4,3\text{e-}4,6\text{e-}4,1.2\text{e-}3\}$, with two rounds of refinement at midpoints around the optimum [experiments1:54].

## 5. Theorems, lemmas, propositions, corollaries

None in the source (no theorem environments). The appendix section "Derivation" [appendix:266-298] is a functional-form argument, summarised:

- Empirically $LR^*(N,D)=B(N)D^{-\beta(N)}$ for given $N$ (Eq. `eq:lrd`) and $=A(D)N^{-\alpha(D)}$ for given $D$ (Eq. `eq:lrn`) [appendix:269-277]; requirement `eq:match`: $B(N)D^{-\beta(N)}=A(D)N^{-\alpha(D)}$ [appendix:281-283].
- From the parallel lines in `fig:opt_lr_d_n` and `fig:opt_lr_n_d`: $\beta(N)=\beta$ and $\alpha(D)=\alpha$ constants [appendix:286, 288].
- Then $B(N)N^{\alpha}=A(D)D^{\beta}$ (Eq. `eq:match_const`) [appendix:291]; LHS depends only on $N$, RHS only on $D$, so both equal a constant $C$, giving $A(D)=CD^{-\beta}$, $B(N)=CN^{-\alpha}$ [appendix:294-297], hence $LR^*(N,D)=CN^{-\alpha}D^{-\beta}$.

## 6. Derivation logic / heuristics

1. Observation: optimal LR decreases with token horizon in every model, also under $\mu$P [experiments1:54, 58; experiments2:6].
2. Per model, estimate $LR^*$ at each horizon from a quadratic fit of final loss in $\log LR$ (chosen "as it provides an excellent fit and is the simplest polynomial with a well-defined minimum") [experiments1:54], then fit a power law in $D$ [experiments1:95-105].
3. Test predictive power by holding out horizons (fit on 25B, 50B, 100B; predict 200B-800B) [experiments1:107].
4. Add $N$: observe straight lines in $\log LR^*$ vs $\log N$ and vs $\log D$, assume both slopes constant, derive the product form (section 5) and fit [experiments3:23-31].
5. Practical rule: use $\beta=0.32$; for depth transfer replace $N^{-\alpha}$ with a layer-count factor [discussion:19-23].
6. No mechanism for the exponent is proposed; the related-work paragraph notes that $\mu$P and Everett et al. assume a fixed training horizon in the derivations [related:5].

## 7. Empirical claims

- 350M, horizons $\{25,50,100,200,400\}$B, LR grid as above: $LR^*$ decreases with horizon; quadratic fit $R^2\ge0.995$ [experiments1:54]. Table `table:r2_each` [appendix:79-95]: $R^2$ $=1-6.68\times10^{-4}$ (25B), $1-7.59\times10^{-4}$ (50B), $1-4.68\times10^{-3}$ (100B), $1-2.85\times10^{-3}$ (200B), $1-1.76\times10^{-3}$ (400B).
- Other sizes [experiments1:58]: 50m and 125m up to 800B tokens, 760m and 1.3B up to 200B, 2.7B up to 100B (larger sizes without refinement around the minimiser); two runs (50m, 125m at 800B, highest LR) diverged and were removed. 1.3B shown in appendix `fig:1bmodel_firstimg`.
- Scaling law fits: $R^2$ range $0.96$-$0.99$ for the four plotted models [experiments1:105]; Table `table:r2_scaling` (4.1).
- Simulated transfer, Table `table:simulated_transfer` (50m) [experiments1:111-127]:

| | 25B | 50B | 100B | 200B | 400B | 800B |
|---|---|---|---|---|---|---|
| Optimal LR | $1.54\times10^{-3}$ | $9.79\times10^{-4}$ | $6.06\times10^{-4}$ | $3.33\times10^{-4}$ | $2.14\times10^{-4}$ | $1.71\times10^{-4}$ |
| Predicted LR | | | | $3.81\times10^{-4}$ | $2.39\times10^{-4}$ | $1.50\times10^{-4}$ |
| Ratio | | | | 0.873 | 0.894 | 1.14 |

Caption: relative error $10$-$15\%$ when scaling the horizon to 800B; using the best LR at 100B for 800B has relative error $>250\%$.
- 125m, Table `table:simulated_transfer_second` [appendix:233-244]:

| | 25B | 50B | 100B | 200B | 400B | 800B |
|---|---|---|---|---|---|---|
| Optimal LR | $1.34\times10^{-3}$ | $1.02\times10^{-3}$ | $6.60\times10^{-4}$ | $4.12\times10^{-4}$ | $2.51\times10^{-4}$ | $1.98\times10^{-4}$ |
| Predicted LR | | | | $4.77\times10^{-4}$ | $3.35\times10^{-4}$ | $2.35\times10^{-4}$ |
| Ratio | | | | 0.864 | 0.749 | 0.843 |

- $\mu$P (50m, horizons $\{25,50,100\}$B, LR multipliers $\{0.25,0.5,1,2,4\}$): optimal LR still decreases with horizon, "the optimal LR does not transfer across token horizons with $\mu$P" [experiments2:6].
- Variance: bootstrap (350m, remove $20\%$ of the points, 1000 repeats) Table `table:bootstrap_stds` [experiments2:39-54]:

| | 25B | 50B | 100B | 200B | 400.0 |
|---|---|---|---|---|---|
| $\mu(LR^*)$ | $7.04\times10^{-4}$ | $5.96\times10^{-4}$ | $5.07\times10^{-4}$ | $3.45\times10^{-4}$ | $2.44\times10^{-4}$ |
| $\sigma(LR^*)$ | $1.28\times10^{-5}$ | $9.12\times10^{-6}$ | $1.96\times10^{-5}$ | $4.07\times10^{-6}$ | $4.31\times10^{-6}$ |
| $\sigma/\mu$ | $1.82\times10^{-2}$ | $1.53\times10^{-2}$ | $3.88\times10^{-2}$ | $1.18\times10^{-2}$ | $1.76\times10^{-2}$ |

(column header "400.0" is as printed [experiments2:43]). Bootstrap of the fit quality, Table `table:bootstrap_stds_appendix` [appendix:246-260]: $R^2$: $\mu=0.961$, $\sigma=8.85\times10^{-3}$, $\sigma/\mu=9.21\times10^{-3}$; $\beta$: $\mu=0.384$, $\sigma=7.78\times10^{-3}$, $\sigma/\mu=2.03\times10^{-2}$ (caption: relative deviation of $\beta$ "roughly 10\%" [appendix:258]).
- Seeds (350m, 100B, three LRs, two extra seeds) Table `table:seed_stds` [appendix:174-188]: $\arg\min L=5.81\times10^{-4},5.76\times10^{-4},5.47\times10^{-4}$ for seeds 1-3 (losses at $1.5\text{e-}4,3\text{e-}4,6\text{e-}4$: seed 1 2.940372, 2.919948, 2.913585; seed 2 2.941199, 2.919131, 2.912387; seed 3 2.941648, 2.920779, 2.915190); relative std $\sigma/\mu=2.63\times10^{-2}$ [experiments2:28].
- Batch size (1.3B, batch $0.5$M vs $1$M tokens, horizons 25B and 50B): optimal LR higher with the larger batch; the two linear log-log fits are "roughly parallel", suggesting $LR(BS,D)=f(BS)D^{-\beta}$ [experiments2:61]. No numeric values or exponent for $f(BS)$ are given in the text (figures `fig:curves_bs`, `fig:bs_main`).
- Joint law validation: RMSE $2.2\times10^{-5}$, validation $R^2=0.978$ on the 7B Llama-1 points [experiments3:28, 47]; figures `fig:opt_lr_d_n`, `fig:opt_lr_n_d` [experiments3:15].
- Llama-1 case study [experiments4:6]: extrapolated optimal LR at 1T tokens $1.15\times10^{-4}$ (Eq. 1) vs $3\times10^{-4}$ used by Llama-1; 7B model experiment uses batch size $4$M tokens [appendix:194].
- Architecture transfer of $\beta$: 50m Llama-1 architecture shows the same $\beta$ as GPT-3 (fig `fig:gated_both`) [experiments1:105, appendix:128].
- Single-seed except where stated: "Unless mentioned we will use the same seed for all runs" [experiments1:16].

## 8. Reference code pointers

None named for the authors' own code. Uses the Megatron codebase (Shoeybi et al. 2019) [experiments1:16]; curve fitting with NumPy and SciPy [experiments1:16]. No pseudocode.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **APPENDIX OVERSTATEMENT** (not a main-text contradiction). The appendix derivation takes the slopes $\beta(N)$ to be independent of $N$ because "the lines are parallel for any given $N$" [appendix:286], but Table `table:r2_scaling` [appendix:59-76] gives $\beta=0.7029,0.6531$ (50m, 125m) vs $0.3155,0.3171$ (760m, 1.3B) and $0.4184$ (2.7B). The text restricts the joint law to $\ge760$M [experiments3:33], the paper itself says small models have larger $\beta$ [experiments3:31-33], so the derivation is a statement about that range only, and only the unqualified appendix sentence [appendix:286] overstates; the 2.7B value $0.4184$ also deviates from the fitted $\beta=0.32$.
2. **SUSPECTED, Llama-1 case study constants.** $B=8.29\times10^{-4}$, $\beta=0.3$ give, for $D=1000$ (billions, the units of the joint law; units of $D$ in Eq. 1 are not stated), $LR^*=8.29\times10^{-4}\cdot1000^{-0.3}=1.04\times10^{-4}$, not the stated $1.15\times10^{-4}$ [experiments4:6]. The stated value is reproduced with $\beta\approx0.286$ ($8.29\times10^{-4}\cdot1000^{-0.286}=1.15\times10^{-4}$); the table points $3.4,2.8,2.3\times10^{-4}$ at 25B/50B/100B [appendix:219-221] have log-log slope $0.282$. So "$\beta=0.3$" is probably a rounding of $\approx0.28$-$0.29$.
3. **AMBIGUITY, validation point at a different batch size (audit token_horizons-9a-3).** The 7B Llama-1 held-out points use batch size $4$M tokens [appendix:194] while the points the law is fitted on use $0.5$M [experiments1:16], and the paper states that $C$ "may depend on the batch size" [experiments3:28] and that the optimal LR rises with batch size [experiments2:61]. The validation $R^2=0.978$ [experiments3:28] therefore mixes batch sizes (and architecture); how $C$ was matched is not stated.
4. **SUSPECTED, "$R^2$ range 0.99-0.96".** [experiments1:84, 105] vs Table `table:r2_scaling`: for the four plotted models (file names `fit_30m`, `fit_125m`, `fit_350m`, `fit_700m` [experiments1:69-81]) the values would be $0.9977$ ($50$m), $0.9895$, $0.9607$, $0.9763$ ($760$m): range $0.96$-$0.998$. The figure file names say 30m/700m while the text and table say 50m/760m (NIT).
5. NIT: `table:simulated_transfer_second` caption says "The setup follows Table `table:simulated_transfer_second`" (self-reference; should be `table:simulated_transfer`) [appendix:242]. Ratio rows are Optimal/Predicted (e.g. $3.33/3.81\approx0.873$); the 125m case has error up to $25\%$ (ratio $0.749$), while the main text states $10$-$15\%$ for 50m only [experiments1:107]. [appendix:273] "linear relationship between $\log N$ and $\optlr$" should read $\log LR^*$. [discussion:25] "We argue thus argue".
6. NIT: Eq. 1 uses $B$ for the prefactor while batch size is $BS$; the 7B model "batch size of $4M$" [appendix:194] has no relation to Eq. 1's $B$.

### 9b. Discrepancies between this paper and our files

Compared with `docs/research/complete_d_p.md`, `docs/research/hyperp.md`, `docs/research/lr_large_scale.md` and `tensor_engine/sde.py` (`tests/references.py` has no entry for this paper).

1. **Exponent range quoted.** `docs/research/complete_d_p.md:105` says "Bjorck et al. fit exponents 0.3-0.7 — consistent" with the $\rho^{-1/2}$ iso-horizon rule; `docs/research/lr_large_scale.md:25-26` repeats "Bjorck et al.'s 0.3-0.7 range". The paper's per-model $\beta$ are $0.7029$ and $0.6531$ only for 50m/125m, and $0.3155$-$0.4184$ for $\ge350$M [appendix:59-76] (the 350m value is $0.3799$); the paper's own recommendation for models $\ge760$M is the fitted $\beta=0.32$, not $0.5$ [experiments3:31, discussion:19]. The value $1/2$ lies inside the range only because of the small models; none of the $\ge$760M fits is $0.5$, and the bootstrap standard deviation of $\beta$ (350m) is $7.78\times10^{-3}$ [appendix:253]. These notes should say that the $\ge$760M exponent is $\approx0.32$, closer to `hyperp.md`'s $T^{-0.32}$ than to $T^{-1/2}$.
2. **`tensor_engine/sde.py:431, 435` and `claims/schedules.py:21-26, 35-45, 134-141`** (the claims `sde_steps`, `sde_gradient_noise`, `sde_horizon_response`: $\eta=K^{-1/2}\sigma^{-1}s$, no $N$ dependence) give $\eta\propto K^{-1/2}$, i.e. $\propto D^{-1/2}$ at fixed batch for normalising optimizers in the noise regime, independent of model size. The paper's measured exponent depends on size (0.70 at 50m to 0.32 at $\ge760$M, section 4.1), uses cosine decay, a fixed $0.5$M batch and Adam, and offers no theory. No measured exponent in the paper equals $0.5$ ($0.65$-$0.70$ at 50m/125m, $0.32$-$0.42$ for $\ge350$M), and the paper does not support a size-independent $1/2$.
3. **`docs/research/hyperp.md:9, 19, 78-86, 210-216`.** `hyperp.md:9` cites "Bjorck et al. 2025 (LR vs token horizon, exponent 0.32 for AdamW)": consistent with the paper's $\beta=0.32$ (arXiv v3, ICLR 2025) [experiments3:31]. `hyperp.md:19` "same exponent as reported for AdamW" is consistent. `hyperp.md:215-216` asks whether $\eta^*(B)\sim B^{0.56}$ and $\eta^*(T)\sim T^{-0.32}$ reduce to one step-count law; the paper offers one datum: with batch $0.5$M vs $1$M at 25B and 50B tokens the $\log LR^*$-vs-$\log D$ lines are "roughly parallel", i.e. $LR(BS,D)=f(BS)D^{-\beta}$ with $D$ in tokens [experiments2:61]. It gives no exponent for $f(BS)$, and two batch sizes with two horizons cannot separate a token-count from a step-count formulation, so it does not resolve that question.
4. **Joint law not recorded.** `lr_large_scale.md:23-28` records Zhou et al.'s $\eta^*=38.4588\,N^{-0.2219}D^{-0.3509}$ but not this paper's $C=1.55\times10^{-3}$, $\alpha=0.23$, $\beta=0.32$ ($N,D$ in billions, dense GPT-3-style models $\ge760$M) [experiments3:31]; the model-size exponent $0.23$ (in total parameters) is close to Zhou et al.'s $0.2219$ and the data exponents differ ($0.32$ vs $0.3509$). Neither note's "N exponent" has a derivation; the paper's depth-only variant $n_\text{layer}^{-\alpha}$ [discussion:23] is not in our notes.
5. **Engine axes.** The paper's depth rule substitutes $N\propto n_\text{layer}d^2_\text{model}$ and assumes width is handled by $\mu$P-type transfer: LR $\propto n_\text{layer}^{-0.23}$, which is not the depth rule $m_L^{\alpha-1}$ of CompleteP-family parameterizations and is untested here ("proposed"). No note in `docs/research/` records it.
