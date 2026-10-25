# Symbolic Discovery of Optimization Algorithms (Lion)
arXiv 2302.06675v4 · Xiangning Chen, Chen Liang, Da Huang, Esteban Real, Kaiyuan Wang, Yao Liu, Hieu Pham, Xuanyi Dong, Thang Luong, Cho-Jui Hsieh, Yifeng Lu, Quoc V. Le (Google; UCLA) [L:144-170] · source: references/papers/lion/release.tex (the only TeX file; no `\input`). Figures are `figs/*.png`.

Anchor convention: `[L:N]` = line N of release.tex, relative to `references/papers/lion/`. Appendix A (pseudocode) starts at [L:1095]; hyperparameter table at [L:1505-1576]. `interp(x, y, a)` is defined as `(1 - a) * x + a * y` [L:393].

## 1. Scope and setting

- Program search over optimizer update programs (`train(w, g, m, v, lr)` returning an update and new state, [L:313-320, 378-384]); the search finds Lion ("EvoLved Sign Momentum") [L:290]. The search machinery (mutations, funnel, proxy tasks) is [L:375-535] and not transcribed here.
- Optimizer: Lion only needs the momentum (one state per parameter); update has the same magnitude per entry through `sign` [L:189, 292].
- No width, depth, batch or duration theory; no parameterization rules. Everything below the update rule is empirical tuning advice (Sections 7, `sec:tuning`).
- Elementwise: every operation is entrywise on the parameter, so shape or layer role plays no part in the rule.

## 2. Notation and definitions

- $g_t$ gradient at $\theta_{t-1}$; $m_t$ momentum (EMA of $g$), $m_0=0$ [L:1124-1126]; $\eta_t$ learning rate (schedule value); $\lambda$ decoupled weight decay strength [L:246, 1123]; $\beta_1$ interpolation weight, $\beta_2$ EMA factor of the momentum [L:547].
- $c_t$: the interpolated direction fed to the sign [L:1128].

## 3. Assumptions

None stated: no probabilistic or alignment assumption. The sign argument is justified empirically ("intuitively, the sign operation adds noise ... regularization", [L:541]); no theory.

## 4. Rules

### 4.1 The update (Algorithm "Lion Optimizer (ours)", [L:1121-1136])

$$c_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\qquad \theta_t=\theta_{t-1}-\eta_t\big(\mathrm{sign}(c_t)+\lambda\theta_{t-1}\big),\qquad m_t=\beta_2 m_{t-1}+(1-\beta_2)g_t.$$

Order within a step: update parameters first from $m_{t-1}$ and $g_t$, then update $m$ [L:1127-1131]. The program form [L:247-254] is identical: `update = interp(gradient, momentum, β1)` $=(1-\beta_1)g+\beta_1 m$; `update = sign(update)`; `momentum = interp(gradient, momentum, β2)`; then `update += weight * λ` (the two gray lines: "the standard decoupled weight decay"); `update *= lr`. No bias correction: "the bias correction is no longer needed, as it does not change the direction" [L:530]; no $\epsilon$ and no factorization hyperparameters [L:552].

AdamW for comparison [L:1097-1117]: $m_t,v_t$ EMAs with $\beta_1,\beta_2$, bias-corrected, $\theta_t=\theta_{t-1}-\eta_t(\hat m_t/(\sqrt{\hat v_t}+\epsilon)+\lambda\theta_{t-1})$ [L:1112].

### 4.2 Defaults and tuning relations

| Item | Value | Anchor |
|---|---|---|
| Lion defaults | $\beta_1=0.9$, $\beta_2=0.99$ ("derived from Program `lst:p2`") | [L:245, 998] |
| AdamW defaults | $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ | [L:998] |
| Language-model settings | Lion $\beta_1=0.95,\ \beta_2=0.98$; AdamW $0.9,\ 0.99$; AdamW $\epsilon=10^{-6}$ | [L:999-1003, 1560-1573] |
| Update magnitude | with weight decay omitted, an element-wise binary $\pm1$, "larger norm than those produced by other optimizers like SGD and adaptive algorithms" | [L:552, 1006] |
| Learning rate | "a suitable learning rate for Lion is typically 3-10x smaller than that for AdamW"; initial, peak and end values change "simultaneously with the same ratio"; schedule, gradient and update clipping unchanged | [L:1007-1009] |
| Weight decay | effective decay is `lr * λ` (`update += w * λ; update *= lr`), so "the value of λ used for Lion is 3-10x larger than that for AdamW in order to maintain a similar strength" | [L:553, 1011-1012] |
| Examples | ViT-B/16 (strong aug): Lion lr 1e-4, λ 10.0 vs AdamW 1e-3, 1.0; diffusion: 3e-5, 0.1 vs 3e-4, 0.01; 7.5B LM: 1e-4, 0.01 vs Adafactor 1e-3, 0.001 | [L:1015-1017] |
| Momentum memory | $\beta_2=0.99$ remembers a "$\sim$10x longer history" than 0.9; $\beta_1=0.9$ puts more weight on the current gradient in the update | [L:547-548] |
| Momentum storage | `bfloat16` | [L:595] |

Per-task values (Lion vs AdamW/Adafactor lr, λ, betas): table [L:1505-1576].

## 5. Theorems, lemmas, propositions

None. The paper has no formal statement.

## 6. Derivation logic / heuristics

1. Search finds Program `lst:p2` [L:340-355] from the raw program [L:1363-1387] after removing redundant statements by abstract execution [L:505-531].
2. Simplification [L:526-531]: `cosh` removed (m reassigned next step); `arcsin` and `clip` removed (no quality drop); the three red statements are one `sign`; `v` only changes how momentum is updated: "two `interp` functions with constants $\sim$0.9 and $\sim$1.1 is equivalent to one with $\sim$0.99" [L:529]; bias correction dropped [L:530].
3. Two betas are both needed: ablation `m = interp(g, m, β); update = sign(m)` with $\beta\in\{0.9,0.99\}$ is worse than all baselines [L:963-967]; the pair lets Lion remember a longer history while weighting the current gradient more [L:548, 967].
4. Larger update norm forces smaller lr and larger λ at the same `lr * λ` [L:552-553, 1006-1012].
5. Related optimizers [L:576-581]: signSGD's momentum variant "has a different momentum update rule"; NAdam combines the updated first moment and gradient, but Lion "decouples the momentum tracking and how it is applied to the update through $\beta_2$".

## 7. Empirical claims

- Gains over AdamW on ViT ImageNet (up to 2%), JFT pre-training compute (up to 5x), BASIC zero-shot 88.3% and fine-tuning 91.1%, diffusion (FID, up to 2.3x less compute); similar or better on language modeling [L:190, 294-295, 651-658, 768].
- Batch size: optimal batch for ViT-B/16 is 256 (AdamW) vs 4,096 (Lion); Lion still robust at 64; at 32K Lion leads by 2.5% (77.9% vs 75.4%) [L:977-981]. The gain "grows with the training batch size" [L:190, 555].
- Hyperparameter robustness: ViT-B/16 sweeps over lr and λ [L:985-992]; "Lion is more robust to different hyperparameter choices".
- Limitations [L:1053-1060]: small gap on ResNets; gain decreases with strong augmentation; no significant difference on Imagen base, large-scale LM perplexity, C4 masked LM [L:1056-1058].

## 8. Reference code pointers

- Official implementation: `github.com/google/automl/tree/master/lion` [L:190, footnote]. Hyperparameter baselines use Optax defaults [L:932]. Pseudocode: Appendix A [L:1095-1137]; Programs [L:245-254, 325-336, 340-355, 1363-1387].

## 9. Notes (ours, not the paper's)

### 9a. Errors/typos/inconsistencies in the paper

1. **VERIFIED, printed constants do not give 0.99.** [L:344, 346] `m = interp(g, v, 0.899)`, `v = interp(g, m, 1.109)` give $v_{new}=(1-1.109)g+1.109(0.101g+0.899v)=0.003g+0.997v$, an EMA factor 0.997 (raw program [L:1371-1373]: $1.109133\cdot0.9=0.9982$), not the $\sim$0.99 of [L:245, 529]. The default $\beta_2=0.99$ is therefore not literally derived from the printed program; $\beta_1\approx0.899$ does match.
2. **VERIFIED, "3-10x" is not what the table shows.** [L:1007] lr 3-10x smaller; table: ViT-g/14 Adafactor 8e-4 vs Lion 3e-5 = 26.7x [L:1542-1543]; BASIC-L 5e-4 vs 2e-4 = 2.5x [L:1550-1551]; ViT-B/16 JFT 6e-4 vs 1e-4 = 6x [L:1536-1537].
3. **VERIFIED, `lr * λ` is not held fixed in every row** [L:1012 says "similar strength"]: ViT-H/14 JFT 3e-4·0.1 = 3e-5 vs 3e-5·0.3 = 9e-6 [L:1540-1541]; ViT-g/14 8e-4·0.03 = 2.4e-5 vs 3e-5·0.3 = 9e-6 [L:1542-1543]. Examples in the text do hold it (e.g. 1e-4·10 = 1e-3·1 [L:1015]).
4. **SUSPECTED, the tuning ratios are experience, not derivation**: "Based on our experience" [L:1007]; the paper has no argument for 3 or 10 (the sign-update norm argument [L:1006] gives a direction, not a factor, and no width dependence).
5. The Lion LM baselines in the hyperparameter table are Adafactor with $\beta_1=0.9,\beta_2=0.99$ [L:1566-1569], not Adafactor's own recommended $\beta_1=0$, $\hat\beta_{2t}=1-t^{-0.8}$ (see `adafactor.md`).
6. Cosmetic: "redundent" [L:1363]; Program `lst:p2` is captioned "Some variables are renamed for clarity" [L:340], and the text's `v` [L:529] is the state the program names `m`/`v` interchangeably [L:344-346].

### 9b. Discrepancies between this paper and our files

Engine descriptor: `LION = Chain(Elementwise(damped=False), "lion")` (`tensor_engine/calculus.py:1376`); executed in `Elementwise.execute` (`calculus.py:550-562`).

1. **Update rule: matches.** `calculus.py:559-560` computes `sign(m*b1 + g*(1-b1))` then `m <- b2 m + (1-b2) g`, the order of [L:1128-1131]; `claims/pairing.py:96, 149` and `claims/update_actions.py:120` restate the same recursion. Sign convention `sign(0)=0` is torch's; the paper does not say.
2. **Momentum filter: matches.** `calculus.py:603` returns `(1-b1, b1(1-b2)/b2, b2)`: weight on $g_t$ is $1-\beta_1$, on $g_{t-1-j}$ is $\beta_1(1-\beta_2)\beta_2^{j}$, as follows by expanding [L:1128, 1131]. `docs/research/adam_clock_rule.md:87` (w0 = 1-u, wj = u(1-v)v^{j-1}) agrees. `docs/research/munit_scaling.md:172` ("different β for the momentum update than for the interpolation") agrees with [L:1128-1131].
3. **No bias correction: matches, but dead call.** The paper has none ($m_0=0$, [L:1124, 530]); the engine's returned update has none, yet `calculus.py:561` still calls `_bias_correction(state, "m", b2)` and discards the result (the `*_beta_product` state keys are read nowhere else). Not a paper mismatch; the call is dead code in the executed Lion path.
4. **Weight decay: matches.** `torch_optim.py:575-579` applies `p *= 1 - lr*wd` before the sign step; since `sign(c_t)` does not depend on $\theta$, the net step equals $\theta_{t-1}-\eta(\mathrm{sign}(c_t)+\lambda\theta_{t-1})$ [L:1129]. The docstring word "coupled" (`torch_optim.py:16`) means tied to lr, not L2 into the gradient (that is `gradient_coupled_l2`, `torch_optim.py:576-577`).
5. **lr / weight-decay ratio to AdamW: engine silent by design.** The engine derives only exponents: `SIGN_STEP` entry exponent 0 (`calculus.py:534-536`, `claims/calculus.py:298`), the same as Adam's (`claims/calculus.py:240`). The paper's 3-10x [L:1007, 1012] is an O(1) base-constant statement, "undetermined" in this engine's sense and empirical in the paper (9a items 2-4); no engine file states or contradicts it (grep for "3-10" finds none).
6. **Default betas.** `torch_optim.py:139` defaults to `betas=(0.9, 0.99)` for every transform; those are Lion's defaults [L:245, 998], while AdamW's are 0.9/0.999 [L:998]. Not a discrepancy for Lion; a user running ADAM with the default gets Lion's betas.
7. **Batch scaling.** The paper gives only the empirical observation that Lion's optimal batch is larger [L:977-981]; the engine's Lion batch/duration rules (`docs/research/adam_clock_rule.md:273-278`, $\eta,\lambda\propto\sqrt{B/D}$ for centred weak noise and fixed filter, with Lion stated as underived beyond that, `:320, 353`) are the engine's own derivation, not the paper's.
8. **Sign descent / ablation: covered.** The ablation `m = interp(g, m, β); update = sign(m)` [L:963] is the paper's rule at $\beta_1=\beta_2=\beta$ ($c_t=\beta m_{t-1}+(1-\beta)g_t=m_t$); the engine's filter at `b1=b2=β` is `(1-β, 1-β, β)`, a plain EMA (`calculus.py:603`), so `LION` ("also sign descent", `calculus.py:1376`) covers it with no mismatch.
