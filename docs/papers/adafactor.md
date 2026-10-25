# Adafactor: Adaptive Learning Rates with Sublinear Memory Cost
arXiv 1804.04235v1 · Noam Shazeer, Mitchell Stern (Google Brain; UC Berkeley) [A:62-67] · source: references/papers/adafactor/main.tex (the only TeX file; ICML 2018 style). Lines [A:576-604], after `\end{document}` [A:574], are not compiled: an older draft of the algorithms (see 9a item 1).

Anchor convention: `[A:N]` = line N of main.tex, relative to `references/papers/adafactor/`. Algorithms: Adam [A:120-135], factored Adam [A:192-206], Adam with decay-rate bias correction [A:339-353], Adafactor matrices [A:447-464], vectors [A:466-480], proposed hyperparameters [A:482-492]; results table [A:393-437].

## 1. Scope and setting

- Memory-saving Adam variant: keep only per-row and per-column sums of the second-moment accumulator of a matrix parameter (memory $O(n+m)$ instead of $O(nm)$) [A:107]; drop momentum [A:111, 223]; clip the update [A:292-298]; increase the decay rate with $t$ [A:363]; scale the step by the parameter scale [A:445].
- Parameters are matrices $X\in\mathbb R^{n\times m}$ or vectors/scalars handled as special cases [A:208]; "the steps can be performed in parallel for each matrix individually" [A:208]. Nothing on tensors of order above 2.
- Experiments only on a Transformer for WMT 2014 En-De (BLEU) [A:543-547]; no width, depth, batch or duration theory; no weight decay anywhere in the algorithms.

## 2. Notation and definitions

- $G_t=\nabla f_t(X_{t-1})$; $1_\ell$ all-ones column vector of length $\ell$; $R_t\in\mathbb R^n$, $C_t\in\mathbb R^m$ running averages of row and column sums of $G_t^2$ [A:198-199, 454-455]; $\hat V_t=R_tC_t/1_n^\top R_t$ [A:456]; $U_t$ unscaled update; $\hat U_t$ clipped update [A:457-458].
- $\mathrm{RMS}(U_t)=\sqrt{\mathrm{Mean}_{x\in X}(g_{xt}^2/\hat v_{xt})}$ over all entries of one matrix or vector [A:243-249]. Parameter scale of $X$: its RMS, lower-bounded by $\epsilon_2$ [A:445].
- $\rho_t$ relative step size; $\alpha_t=\max(\epsilon_2,\mathrm{RMS}(X_{t-1}))\rho_t$ absolute step [A:452]; $\hat\beta_{2t}$ the time-varying decay [A:363].

## 3. Assumptions

- Stationary (or slowly varying) gradient second moments for the unbiasedness of $v_t$ under the $1-t^{-c}$ schedule [A:375] ("as in Kingma and Ba").
- Rank-1 factored second moment is a good estimate of $V$; shown optimal under generalized KL divergence among rank-1 nonnegative factorizations [A:159-187] and exact if $V$ is rank 1 [A:189]; otherwise validated empirically [A:217-219].

## 4. Rules

### 4.1 Adafactor, matrices [A:447-464] and vectors [A:466-480]

Inputs: $X_0$, $\{\rho_t\}$, $\{\hat\beta_{2t}\}$ with $\hat\beta_{21}=0$, $\epsilon_1,\epsilon_2$, clipping threshold $d$. For each $t$:

$$\alpha_t=\max(\epsilon_2,\mathrm{RMS}(X_{t-1}))\rho_t\ [A:452];\quad R_t=\hat\beta_{2t}R_{t-1}+(1-\hat\beta_{2t})(G_t^2+\epsilon_11_n1_m^\top)1_m\ [A:454];\quad C_t=\hat\beta_{2t}C_{t-1}+(1-\hat\beta_{2t})1_n^\top(G_t^2+\epsilon_11_n1_m^\top)\ [A:455];$$
$$\hat V_t=R_tC_t/1_n^\top R_t\ [A:456];\quad U_t=G_t/\sqrt{\hat V_t}\ [A:457];\quad \hat U_t=U_t/\max(1,\mathrm{RMS}(U_t)/d)\ [A:458];\quad X_t=X_{t-1}-\alpha_t\hat U_t\ [A:459].$$

- **Where $\epsilon_1$ sits:** added to $G_t^2$ entrywise before the row and column sums [A:454-455], so it enters $\hat V_t$ (degree-2 in $G$); there is no $\sqrt{\hat v}+\epsilon$ and no bias correction (the schedule has $\hat\beta_{21}=0$, [A:449]). "$\epsilon_1$ exists just to prevent division by zero" is a commented remark [A:484].
- **Vectors** (unfactored): $\hat V_t=\hat\beta_{2t}\hat V_{t-1}+(1-\hat\beta_{2t})(G_t^2+\epsilon_11_n)$, then the same $U_t,\hat U_t,X_t$ with the same relative step and clipping [A:470-475].
- **No momentum:** $\beta_1=0$ throughout ([A:204, 223], tables rows with $\hat\beta_{1t}=0$ [A:405-425]); "First moments can be included as in Adam without modification if desired" [A:208]; row (P) with $\beta_1=0.9$ [A:425].
- **Hyperparameters** (Algorithm "Proposed hyperparameters for Adafactor", [A:482-492]): $\epsilon_1=10^{-30}$, $\epsilon_2=10^{-3}$, $d=1$, $\rho_t=\min(10^{-2},1/\sqrt t)$, $\hat\beta_{2t}=1-t^{-0.8}$.
- **Decay schedule family:** $\hat\beta_{2t}=1-1/t^{c}$, $c>0$, starting at 0 at $t=1$ [A:363-365]; need $c\le1$ for past gradients to be forgotten, and for $c=1$, $v_t=\sum_{i\le t}g_i^2/t$ (an arithmetic mean) [A:390]. Adam's bias correction is the same as $\hat\beta_{2t}=\beta_2(1-\beta_2^{t-1})/(1-\beta_2^t)$ [A:324, 359]. Experiments $c\in\{0.5,0.8,1.0\}$ [A:419-421].

### 4.2 Factored second moment (no $\epsilon$) [A:192-206]

$R_t=\beta_2R_{t-1}+(1-\beta_2)(G_t^2)1_m$, $C_t=\beta_2C_{t-1}+(1-\beta_2)1_n^\top(G_t^2)$, $\hat V_t=(R_tC_t/1_n^\top R_t)/(1-\beta_2^t)$, $X_t=X_{t-1}-\alpha_tG_t/(\sqrt{\hat V_t}+\epsilon)$ [A:198-201]. The normaliser $1_n^\top R_t$ equals $C_t1_m$ [A:210]. Row and column sums are linear in $V$, hence compatible with exponential smoothing [A:189].

## 5. Theorems, lemmas

**Lemma** [A:169-171]: for $k=1$ the solution set of the I-divergence problem $\min\sum_{ij}d(V_{ij},[RS]_{ij})$, $R,S\ge0$, $d(p,q)=p\log(p/q)-p+q$ [A:159-166], is all feasible $(R,S)$ with $RS=V1_m1_n^\top V/1_n^\top V1_m$. Proof [A:173-187]: stationarity gives $R_i=\sum_jV_{ij}/\sum_jS_j$, $S_j=\sum_iV_{ij}/\sum_iR_i$; fix the scale symmetry by $\sum_iR_i=\sum_{ij}V_{ij}$ to get $R=V1_m$, $S=1_n^\top V/1_n^\top V1_m$. The proof sets derivatives to zero and does not check that this is a minimum (see 9a item 4).

Unnumbered: the $1-t^{-c}$ schedule gives $\sum_i(1-\hat\beta_{2i})\prod_{j>i}\hat\beta_{2j}=1$ by induction for any schedule with $\hat\beta_{21}=0$ [A:375-383]; the past-weight limit is zero iff $\sum_j j^{-c}$ diverges, i.e. $c\le1$ [A:385-390].

## 6. Derivation logic / heuristics

1. Cost: Adam keeps two extra values per parameter, "tripling the memory" [A:105]. Factor $V$; remove $\beta_1$ [A:107-111].
2. Instability of slow decay (high $\beta_2$): the second moment is out of date, giving larger- or smaller-than-intended updates; diagnosed by $\mathrm{RMS}(U_t)$ which should be about 1 if $\hat v\approx g^2$ [A:243-251]; slow decay makes it fluctuate [A:273]. Fix 1: clip, $\hat U_t=U_t/\max(1,\mathrm{RMS}(U_t)/d)$ [A:292-298]; "we cap the norm of the actual update rather than just the gradient" [A:301]. Fix 2: increasing $\hat\beta_{2t}$ [A:320].
3. Relative step: "relative change in the parameters is more relevant", so scale the update by the parameter RMS [A:113, 445]; $\epsilon_2$ lets zero-initialised parameters escape 0 [A:445]; motivated by parameter-scale-agnostic embeddings [A:508] and Hinton's remark that updates should be $10^{-2}$ to $10^{-3}$ of the parameter magnitude [A:569].
4. Row mean alone works for the shared embedding/softmax matrix, column mean alone fails [A:219]; the paper suspects it is because rows of frequent tokens have much larger gradients [A:219].

## 7. Empirical claims

All BLEU on newstest2013 dev, beam 4, $\alpha=0.6$ [A:552]; 100k steps, ~4k-token batches [A:545]; schedules: with warmup $s_t=\min(10^{-6}t,1/\sqrt t)$, without $s_t=\min(10^{-2},1/\sqrt t)$, $\alpha_t=0.1s_t$ (relative runs: $\rho_t=s_t$) [A:394, 547].

- Factoring does not hurt: (A) 25.6/0.1 vs (C) factored 25.4/0.2; row-mean (D) 25.2/0.3; col-mean (E) 0.3/0.5 (with warmup / no warmup) [A:405-410].
- Slow vs fast decay: $\beta_2=0.999$ 25.6 / 0.1; $\beta_2=0.9$ 18.4 / 15.6 [A:263-264, 412-413].
- Update clipping: $d=1$ rescues the no-warmup run (H) 21.5, (J) factored 22.4; $d=2$ does not (I) 0.2 [A:415-417, 304].
- Schedule $1-t^{-0.5}$ 21.1 no-warmup, $-0.8$ and $-1.0$: 0.1; with clipping $d=1$ and $-0.8$: (N) 25.9 / 22.4 [A:419-422, 441].
- Relative step with factoring, clipping, $1-t^{-0.8}$: (O) 25.0 / 25.5, (P) $\beta_1=0.9$: 24.9 / 25.3 [A:424-425]. Embedding initialisation sensitivity (Adam vs Adafactor BLEU): 26.4/26.6, 25.8/26.4, 24.2/25.4 [A:522-524].
- SGD baseline much worse and lr-sensitive [A:427-432, 560]; no momentum is unstable without warmup (0.1 vs 23.1) [A:229].

## 8. Reference code pointers

- "Code for running Adafactor is available in the open-source Tensor2Tensor library" [A:566]; model from Tensor2Tensor too [A:543]. No repo URL in the TeX.

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, dead draft after `\end{document}` disagrees with the algorithms.** [A:576-604] takes steps `ClipNorm(x_{t-1}/sqrt(v_t), d)` (parameters $x_{t-1}$ in the numerator instead of the gradient), has no $\epsilon_1$, no relative step, and labels the matrix algorithm with the label `alg:adam-factored-matrix` that [A:205] already uses. Not compiled; treat [A:447-480] as the paper's rule.
2. **VERIFIED, wrong name for the remedy.** [A:556] "gradient clipping (H)" for the row that is update clipping with $d=1$ [A:415]; the paper distinguishes the two [A:301].
3. **SUSPECTED (proof gap, not a wrong result), the lemma proof checks only stationarity** [A:181-186]. The stationary point is a global minimum (the objective is convex in $(\log R,\log S)$), but the paper does not say so; the conclusion is the classical rank-1 I-divergence solution.
4. **SUSPECTED, stationarity assumption** [A:375]: the unbiasedness argument needs $\mathbb E[g_i^2]-\mathbb E[g_t^2]$ "sufficiently small", with no quantitative statement, while the paper's own motivation (out-of-date second moments, [A:243]) is the non-stationary regime.
5. Reading note, not an error: [A:454-455] adds $\epsilon_11_n1_m^\top$ before the row and column sums, so at $G=0$ $R_i=m\epsilon_1$, $C_j=n\epsilon_1$ and $\hat V=\epsilon_1$ after the division by $1_n^\top R$; the vector rule [A:472] adds $\epsilon_1$ to $\hat V$ directly.

### 9b. Discrepancies between this paper and our files

Engine descriptor: `ADAFACTOR = Chain(Elementwise(power=2), "adafactor")` (`tensor_engine/calculus.py:1377`); class `Elementwise` (`calculus.py:466-...`). Adafactor is declared not executed (`calculus.py:472, 527-529` `executable` is `power == 1`; `first_step` raises, `calculus.py:586-587`); `README.md:98, 227` list it among the optimizers.

1. **$\epsilon_1$ placement: matches.** Engine "v + eps1, power 2" (`calculus.py:469-471`, `eps` multiplies the exponent by `power`, `calculus.py:538-545`, `claims/calculus.py:346-352`, `tests/test_calculus.py:112`) is the paper's $G^2+\epsilon_1$ [A:454-455, 472]: $\epsilon_1$ has the degree of $G^2$. Difference of meaning: the paper's $\epsilon_1=10^{-30}$ is only "to prevent division by zero" [A:484]; the engine treats $\epsilon_1$ as a damping that tracks the squared gradient (`claims/calculus.py:352`). At the paper's default $\epsilon_1\ll g^2$ the update is undamped, i.e. closer to the engine's `damped=False` regime than to its damped one; the engine attaches `ADAM_EPS_ABOVE_NOISE` only to `power == 1` (`calculus.py:511-515`).
2. **Factoring: engine entrywise, paper factored; unproven bridge.** The engine's model is entrywise (`calculus.py:477` comment; `claims/calculus.py:251`: "factored second moment is not covered by the bound"), while the paper's $\hat V=RC/1^\top R$ [A:456] equals $V$ only if $V$ is rank 1 [A:189]. Hand check (not run): $V=\mathrm{diag}(1,\dots,1)\in\mathbb R^{n\times n}$ gives $R=C=1$, $\hat V=\tfrac1n11^\top$, and for $G=I$, $U_{ii}=\sqrt n$ while $\mathrm{RMS}(U)=1$. So entries of $U$ need not be $O(1)$ in width: `claims/calculus.py:240` ("Adam / Adafactor ... entries of Q(G) are O(1)") holds for Adafactor only when $G^2$ is close to rank 1 (a single-example gradient is exactly rank 1; a batch of $\gtrsim n$ examples need not be). Neither the paper nor the engine states this assumption.
3. **Relative step size: not modelled; different update geometry.** The paper's step is $\alpha_t=\max(\epsilon_2,\mathrm{RMS}(X_{t-1}))\rho_t$ [A:452]; the engine's Adafactor has an absolute lr with Adam's exponents (`tests/test_calculus.py:112` lr exponent $-$fan_in; `Elementwise.entry` exponent 0, `calculus.py:534-536`). By [A:458, 486] $\mathrm{RMS}(\hat U)\le d=1$, so the entrywise update is of order $\mathrm{RMS}(X_{t-1})\rho_t$: it follows the current parameter scale, a state, not a width exponent. Our reading (not in the paper): with CLT initialisation $\mathrm{RMS}(X)=\Theta(\mathrm{fan\_in}^{-1/2})$ for a hidden matrix, so the engine's entry update $\Theta(1/\mathrm{fan\_in})$ needs $\rho_t\propto\mathrm{fan\_in}^{-1/2}$ there, a different exponent than the engine's lr; for a zero-initialised or $\mathrm{RMS}<\epsilon_2=10^{-3}$ parameter the floor makes the step absolute, $\epsilon_2\rho_t$ [A:445, 485], so which exponent applies depends on width through $\mathrm{RMS}(X)$ versus $10^{-3}$. The engine's lr exponent for Adafactor is therefore for an absolute-step variant, not the paper's algorithm.
4. **Update clipping: not modelled; breaks entrywise structure.** $\hat U=U/\max(1,\mathrm{RMS}(U)/d)$ [A:458] couples all entries of a tensor through one scalar; the engine declares `entrywise = True` (`calculus.py:476`). Exponents survive only while $\mathrm{RMS}(U)=\Theta(1)$ (which is what clipping targets, [A:251]); the engine has no update-clipping transform (`calculus.py` classes: Identity, Elementwise, Orthogonal, Kronecker, Rotated, Grafted; `README.md:227` lists update-RMS matching, which sets rather than caps the RMS; not checked further).
5. **Decay schedule: not modelled.** Paper: $1-\hat\beta_{2t}=t^{-c}$, $c=0.8$ [A:363, 488], time-varying with horizon $t^{c}$ and $c\le1$ [A:390]; engine: constant betas with a declared memory class (`calculus.py:164-168`; `Elementwise` default SLOW when damped, `calculus.py:479-483`) whose $1-\beta_2$ follows the duration rule. Whether $1-t^{-0.8}$ is SLOW is not derived in either place.
6. **No momentum default.** Paper $\beta_1=0$ [A:204, 223, hyperparameters list has none, 484-488]; the engine's damped `momentum_filter` uses `betas[0]` (`calculus.py:599-601`) and its Adam-style `execute` branch has a first moment (`calculus.py:564-568`); the engine would need `b1 = 0` for the paper default (not checked: Adafactor is not executable).
7. **Vectors: matches.** `calculus.py:471-472, 547-548` and `tests/test_calculus.py:340` run vectors unfactored with the damping on $v$, as [A:466-480]; vectors also get the relative step and clipping in the paper (not modelled, items 3-4).
8. **Bias correction.** The paper has none for Adafactor ($\hat\beta_{21}=0$, [A:449, 456]); the engine's Adam path executes bias-corrected moments (`calculus.py:565-568`). There is no Adafactor `execute`, so no conformance test of `tensor_engine` against [A:454-459] exists (`tests/` only builds the descriptor: `test_calculus.py:112, 331-344`).
9. **No weight decay in the paper.** The Lion paper's Adafactor baselines use decoupled weight decay [lion.md L:1017, 1566-1569]; that is not part of [A:447-492].
