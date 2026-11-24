# Cluster opt_a: paper-error audit (LAMB, LARS, Adam-mini, Adafactor, AdEMAMix, MARS, Lion, Shampoo, SOAP)

Sources fetched to `references/arxiv/<id>vN/` (all gzipped tarballs). For every paper the version cited in
`docs/papers/sources.txt` is the latest on arXiv (checked from the abs page history on 2026-11-24): LAMB 1904.00962v5,
LARS 1708.03888v3, Adam-mini 2406.16793v7, Adafactor 1804.04235v1, AdEMAMix 2409.03137v2, MARS 2411.10438v4, Lion
2302.06675v4, Shampoo 1802.09568v2, SOAP 2409.11321v2. So "Fixed in latest?" is "no" throughout unless stated. Line
numbers are in the downloaded files and match our anchors (LAMB: `iclr2020_conference/experiments/prelims/algorithms/
appendix.tex` = main/exp/pre/alg/app; LARS `main.tex`; Adam-mini M/C/P/X/E as in `docs/papers/adam_mini.md`; Adafactor
`main.tex`; AdEMAMix `main.tex`; MARS `main.tex`; Lion `release.tex`; Shampoo `adamoo.tex`; SOAP `main.tex`).
No Lean claim names one of these papers as wrong; `ademamix_slow_moment` is audited with its finding. No §9b entry
says one of these papers is wrong. dnm = do not mention.

| ID | Paper | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| lamb-9a-1 | LAMB 1904.00962 v5 | abstract 32868 vs 32768 (lamb.md 9a.1) | main:132 "batch sizes of 32868"; exp:88 "batch size of 32768" | typo | no | dnm | The abstract's 32868 is the 32K = 32768 batch used in the experiments. |
| lamb-9a-2 | LAMB | F1 91.460 vs 91.475 (9a.2) | exp:88 "F1 score of 91.460"; exp:64 "32k & 15625 & 91.475" | typo | no | dnm | Text and table report 91.460 and 91.475 for the same 32K run. |
| lamb-9a-3 | LAMB | 100.2% vs 101.8% efficiency (9a.3) | exp:112 "(100.2\% efficiency)"; app:383 "101.8\% scaling efficiency" | typo | no | dnm | Main text and appendix give different efficiencies for the mixed-batch run. |
| lamb-9a-4 | LAMB | AdamW best 88.1 vs table 88.540; target 90.4/90.5 (9a.4) | exp:119 "(88.1 vs 90.4)"; app:341 "0.0002 ... 88.540"; app:322 "target F1 score is 90.5" | typo | no | dnm | The quoted best AdamW score at 16K is a non-best table row. |
| lamb-9a-5 | LAMB | SGD decay sign (9a.5) | pre:31 "x_{t+1} = x_t - \eta_t \frac{1}{\|S_t\|}\sum\nabla\ell + \lambda x_t" vs pre:11 "+\frac{\lambda}{2}\|x\|^2" | typo (sign) | no | medium | The displayed SGD step adds +λx_t (no η) where the objective's L2 term requires −η_tλx_t. |
| lamb-9a-6 | LAMB | sign flip in proof (9a.6) | app:88 "+ \eta_t \sum ... \alpha_u ..."; app:90 "- \eta_t \sum ... \mathbb{P}(...)"; app:94 "+ \eta_t\alpha_u" | typo | no | dnm | One line of the LAMB proof flips the sign of the sign-mismatch term; the next bound restores it. |
| lamb-9a-7 | LAMB | adam-correction factor (9a.7) | app:201 "\eta_t * \sqrt{(1 - \beta_2^t) / (1 - \beta_1^t)}" | genuine error | no | high | Adam's bias correction rescales the step by √(1−β2^t)/(1−β1^t); the appendix puts 1−β1^t under the root. |
| lamb-9a-8 | LAMB | correction kept in Alg., removed per appendix (9a.8) | alg:57-58 "m_t = m_t/(1-\beta_1^t)"; app:202 "we can remove adam-correction from the LAMB optimizer" | ambiguity | no | dnm | The appendix drops bias correction that Algorithm 2 keeps; which version the experiments ran is unstated. |
| lamb-9a-9 | LAMB | correction cancels in trust ratio (9a.9, SUSPECTED) | alg:60 "\frac{\phi(\|x\|)}{\|r_t + \lambda x_t\|}(r_t + \lambda x_t)"; app:201 "It has an impact on the learning rate" | genuine error | no | medium | Because LAMB normalises r+λx per layer, a scalar rescaling of r (bias correction) cancels when λ=0 (up to ε), so it acts as a learning-rate warmup only through λx's share. |
| lamb-9a-10 | LAMB | "lr scaled by √d" (9a.10) | alg:81 "Sign SGD where the learning rate is scaled by square root of the layer dimension" | ambiguity | no | dnm | At β1=β2=0 the step is ηφ·sign(g)/√d_i, i.e. divided by √d_i. |
| lamb-9a-11 | LAMB | gradient bound indices (9a.11) | pre:25 "[\nabla l(x,s)]_j \leq G for all i \in [d]" | typo | no | dnm | The bound should read \|[∇ℓ]_j\| ≤ G for all j. |
| lamb-9a-12 | LAMB | proof ignores ε, bias correction (9a.12) | app:78 "\|r_t^{(i)}\| \leq \sqrt{d_i/(1-\beta_2)} and \sqrt{v_t} \leq G" | ambiguity | no | dnm | Proof sketch steps (β2=0 case, sign-probability bound, σ_{i,j}) are left implicit; see Corrections on bias correction. |
| lamb-9a-13 | LAMB | ψ exponents in LARS-vs-SGD comparison (9a.13) | app:119-121 defs; app:125 "\frac{\psi_L}{\psi_g^2} ... \frac{\psi_\sigma^2}{\psi_g^2}"; app:127 "\psi_\sigma \ll \psi_g^2" | genuine error | no | medium | Substituting the appendix's own ψ definitions into the LARS bound gives √ψ_L/ψ_g and ψ_σ/ψ_g, and the stated noise condition matches neither form. |
| lamb-9a-14 | LAMB | φ, exemptions, 64K LR unstated (9a.14) | alg:20 "\phi(z) = \min\{\max\{z,\gamma_l\},\gamma_u\}"; exp:6 "very minimal hyperparameter tuning" | ambiguity | no | dnm | The clip bounds of φ and some settings are not reported. |
| lamb-9a-15 | LAMB | Alg. LARS differs from original (9a.15) | alg:26 "m_t = \beta_1 m_{t-1} + (1-\beta_1)(g_t + \lambda x_t)" | differing convention | n/a | dnm | LAMB's LARS box is an EMA/trust-ratio variant of the original LARS. |
| lamb-9a-16 | LAMB | warmup/√B LR rules not derived (9a.16) | exp:199 "square root LR scaling and linear-epoch warmup" | differing convention | n/a | dnm | Heuristic schedule rules, stated not derived. |
| lars-9a-1 | LARS 1708.03888 v3 | η missing from Alg. (9a.1) | L:252 "LARS coefficient $\eta$"; L:257 "\lambda^l \gets \frac{\|w_t^l\|}{\|g_t^l\| + \beta\|w_t^l\|}" vs L:246 "\eta \times \frac{\|w\|}{...}" | typo (omission) | no | medium | The algorithm box lists the trust coefficient η but its local-LR line omits it, unlike Eq. (6). |
| lars-9a-2 | LARS | γ_t vs γ_{t+1} (9a.2) | L:256 "\gamma_t \gets"; L:258 "\gamma_{t+1} * \lambda^l" | typo | no | dnm | Index slip in the momentum line. |
| lars-9a-3 | LARS | norm-sum denominator "inconsistent" (9a.3) | L:246 "\|\nabla L\| + \beta*\|w\|"; L:258 "(g_t^l + \beta w_t^l)" | our misreading | n/a | dnm | Since ‖g+βw‖ ≤ ‖g‖+β‖w‖, the step is bounded by γ‖w‖; the paper never claims equality. |
| lars-9a-4 | LARS | "without accuracy loss" vs −0.7% / ~2.6% (9a.4) | L:98 "trained Alexnet-BN and Resnet-50 with B=32K without accuracy loss"; L:84 "Resnet-50 to a batch size of 32K without loss in accuracy"; L:299 "B=32K lost ~2.6\%"; L:387 "(-0.7\%)" | genuine error (overclaim) | no | medium | The intro's "no accuracy loss at 32K" conflicts with the paper's own −2.6% (AlexNet-BN) and −0.7% (ResNet-50). |
| lars-9a-5 | LARS | 2.6 vs 2.4 (9a.5) | L:299 "~2.6\%"; L:334 "60.2"; L:338 "32K & 22 & 57.8" | typo | no | dnm | 60.2 − 57.8 = 2.4. |
| lars-9a-6 | LARS | AlexNet baselines 57.6/58/58.8/58.7 (9a.6) | L:96 "57.6\% ( for B=256)"; L:132 "58\% (averaged over last 5 epochs)"; L:151 "58.8" | ambiguity | no | dnm | Different batch sizes, LRs and averaging; not a clean inconsistency. |
| lars-9a-7 | LARS | "recovered completely" vs 59.9 (9a.7) | L:390 "recovered completely by just training longer"; L:404 "200 & 59.9" | genuine error (minor overclaim) | no | dnm | 200 epochs reach 59.9 vs 60.2. |
| lars-9a-8 | LARS | notation overload (9a.8) | L:104, L:230 λ global then local LR | typo/notation | no | dnm | Notation only. |
| adam_mini-9a-1 | Adam-mini 2406.16793 v7 | baseline boxes decay by gradient (9a.1) | P:40 "param = param - $\eta_t * \lambda * $ g" (AdamW); P:20-22 Adam adds λ·param then same line; C:16 "param - $\eta_t*\lambda*$ param" | typo | no | medium | The appendix AdamW/Adam/LAMB boxes write decay as −ηλg; decoupled decay is −ηλ·param, as in the Adam-mini box. |
| adam_mini-9a-2 | Adam-mini | ~20× vs 26.2 tokens/param (9a.2) | M:925 "about $20 * n_{param}$ tokens"; E:102-107 ratios 26.15-26.27 | typo | no | dnm | Runs used ~26 tokens per parameter. |
| adam_mini-9a-3 | Adam-mini | ~20B vs 26B (9a.3) | X:77 "training on $~$20B tokens"; X:84 "on 26B tokens" | typo | no | dnm | Same run, two token counts. |
| adam_mini-9a-4 | Adam-mini | "same hyperparameters" vs ReMax lr (9a.4) | M:1013 "In all our experiments, Adam-mini performs well using the same hyperpara[meters]"; E:45 "AdamW uses 1e-6 while Adam-mini selects 5e-7" | genuine error (inconsistency) | no | medium | In the ReMax run Adam-mini's selected peak lr is half of AdamW's, an exception to the "same hyperparameters" statement. |
| adam_mini-9a-5 | Adam-mini | tuning protocol (9a.5) | M:833 "We tune the learning rate for all methods"; E:13 "use the same learning rate as the recommended ones of AdamW" | ambiguity | no | dnm | Two descriptions of the LR protocol. |
| adam_mini-9a-6 | Adam-mini | "Line 9" is line 8 (9a.6) | C:94 "In Line 9 of Algorithm"; M:498 mean on line 8 of `[1]`-numbered box | typo | no | dnm | Off-by-one line reference. |
| adam_mini-9a-7 | Adam-mini | layout dependence (9a.7) | C:51 "param_blocks[name+i]=param[i]"; E:178 "some extra re-ordering is needed" | ambiguity | no | dnm | Implementation detail. |
| adam_mini-9a-8 | Adam-mini | substring matching (9a.8) | C:58 "'value', 'attn.proj', or 'mlp' in name" | ambiguity | no | dnm | Bias handling unstated. |
| adam_mini-9a-9 | Adam-mini | which value partition ran (9a.9) | M:656; X:237 "recommend using strategy (I) when ... large, and ... (II) if otherwise" | ambiguity | no | dnm | Unstated variant. |
| adam_mini-9a-10 | Adam-mini | "9 tunable hyperparameters" (9a.10) | M:1013 "there are 9 tunable hyperparameters in Adafactor" | ambiguity | no | dnm | Count depends on the implementation counted. |
| adam_mini-9a-11 | Adam-mini | "by layers" vs per tensor (9a.11) | M:287 "partitioning by layers"; C:30-32 "param_blocks[name]=param" | ambiguity | no | dnm | Terminology. |
| adam_mini-9a-12 | Adam-mini | intro box lacks bias correction (9a.12) | M:261 boxed "v_b = (1 - \beta_2) * mean(g_b \odot g_b) + \beta_2 * v_b" | our misreading | n/a | dnm | The box shows only the v recursion; nothing is inconsistent. |
| adafactor-9a-1 | Adafactor 1804.04235 v1 | 23.6/23.4 vs 25.6/25.4 (9a.1) | main:227 "(BLEU = 23.6 vs.\ 23.4)"; main:405-406 "25.6", "25.4" | typo | no | dnm | Text quotes 23.6/23.4 for table cells 25.6/25.4. |
| adafactor-9a-2 | Adafactor | row (N) not sublinear (9a.2) | main:558 "Rows (J) and (N) demonstrate algorithms with sub-linear additional memory"; main:422 "(N)& & 0 & $1-t^{-0.8}$" (Factored blank) | typo | no | dnm | Row (N) is unfactored; the sublinear factored rows are (J), (O), (P). |
| adafactor-9a-3 | Adafactor | "gradient clipping (H)" (9a.3) | main:556 "gradient clipping (H)"; main:415 "(H) ... $1.0$" (update clipping d) | typo | no | dnm | Row (H) is update clipping. |
| adafactor-9a-4 | Adafactor | TeX after \end{document} (9a.4) | main:574 "\end{document}" then boxes main:578-603 | n/a (unrendered) | n/a | dnm | Not part of the paper. |
| adafactor-9a-5 | Adafactor | no R_0, C_0 (9a.5) | main:449 "such that $\hat{\beta_2}_1=0$" | ambiguity | no | dnm | Consistent; initial values irrelevant. |
| adafactor-9a-6 | Adafactor | ε1 inside factored sums (9a.6) | main:454 "(G_t^2 + \epsilon_1 1_n 1_m^\top) 1_m" | differing convention (observation) | n/a | dnm | Paper makes no claim this violates. |
| adafactor-9a-7 | Adafactor | Lemma proof only stationarity (9a.7) | main:181-186 "Setting the derivatives ... equal to 0" | ambiguity (proof gap) | no | dnm | Objective is convex in (log R, log S), so the gap is closable. |
| adafactor-9a-8 | Adafactor | "sufficiently small" unquantified (9a.8) | main:375 "errors ... are sufficiently small" | ambiguity | no | dnm | Heuristic assumption. |
| ademamix-9a-1 | AdEMAMix 2409.03137 v2 | ν_1 undefined (9a.1) | L:328 "\hat{\vnu}_1^{(t)} \leftarrow \frac{\vnu_1^{(t)}}{1-\beta_2^t}" | typo | no | dnm | Subscript slip. |
| ademamix-9a-2 | AdEMAMix | 51% / 96M tokens (9a.2) | L:405 "770k steps is on par with ... 1.5M iterations---reaching the same performance with $51\%$ fewer tokens (an economy of $96$M tokens)"; L:378 "1{,}024 tokens", batch 128 | genuine error (arithmetic) | no | medium | At 131,072 tokens/step, 770k vs 1.5M steps is 48.7% fewer tokens, a saving of about 96B (not 96M) tokens. |
| ademamix-9a-3 | AdEMAMix | x0 sign (9a.3) | L:1130 "(0.3, 1.5)"; L:1142 "[0.3,-1.5]" | typo | no | dnm | Caption vs text sign. |
| ademamix-9a-4 | AdEMAMix | T=0 undefined (9a.4) | L:309 "\min(\frac{t\alpha}{T_\alpha}, \alpha)"; L:536-537 "T_beta3=0, T_alpha=0" | ambiguity | no | dnm | The T=0 convention is implicit. |
| ademamix-9a-5 | AdEMAMix | count_m2 vs count_mu2 (9a.5) | L:613 "count_m2"; L:649 "count_mu2=" | typo | no | dnm | Code-skeleton field name. |
| ademamix-9a-6 | AdEMAMix | bias-correction clock after switch (9a.6) | L:411 "replace $t$ by $t-t_{switch}$ in the scheduler equations" | ambiguity | no | dnm | Unstated. |
| ademamix-9a-7 | AdEMAMix | α reused (9a.7) | L:1407 | typo/notation | no | dnm | Notation. |
| mars-9a-1 | MARS 2411.10438 v4 | text v_t unclipped vs alg clipped (9a.1) | L:405 "(1 - \beta_2) \mathbf{c}_t^2"; L:468 "(1-\beta_2) \Tilde{\mathbf{c}}_t^2" | ambiguity | no | dnm | Section 3 presents the unclipped form (m too, L:403). |
| mars-9a-2 | MARS | proof uses unclipped m, clipped v (9a.2) | L:809 "Theorem ... In Algorithm~\ref{varga_meta}"; L:297 clip line; L:1405-1406 "By the definition of $\mb_t$ in Algorithm varga_meta ... (\nabla f(\xb_{t+1},\bxi_{t+1})+\gamma ...)"; L:1379 "$\Tilde{\mathbf{c}}_t$ is the clipped" | genuine error (proof covers a different algorithm) | no | medium | The convergence proof treats m_t as an EMA of the unclipped c_t while bounding v_t with the clipped c̃_t, so it covers neither stated algorithm exactly. |
| mars-9a-3 | MARS | Shampoo variant has no clip (9a.3) | L:582-589 (no clip line) | ambiguity | no | dnm | Variants differ. |
| mars-9a-4 | MARS | H_t for Adam (9a.4) | L:357 "[H_t]_{ii} = \beta[H_{t-1}]_{ii} + (1-\beta)[\nabla f]_i^2"; L:360 "/[\Hb_t]_{ii}" | typo | no | dnm | Missing square root. |
| mars-9a-5 | MARS | x_{t+} and F (9a.5) | L:887-888 "\nabla F(\xb_{t+}) ... F(\xb_{t})-\mb_{t}" | typo | no | dnm | Should be ∇F(x_{t+1}) and ∇F(x_t). |
| mars-9a-6 | MARS | "fine-tuning" (9a.6) | L:121 "GPT-2 fine-tuning tasks" | typo (wording) | no | dnm | Experiments are pre-training. |
| mars-9a-7 | MARS | exact vs approx tension (9a.7) | L:430 "only marginal improvements"; L:1870 "the exact version is recommended" | ambiguity | no | dnm | Recommendation wording. |
| mars-9a-8 | MARS | M_{t+1} ≥ 0 "always" (9a.8) | L:838 "the term $M_{t+1}$ is always greater or equal to $0$"; L:868-874 "M = E\|Δ\|^2(A^2 - (\beta(1-\gamma) - A)^2)" | genuine error | no | medium | From the paper's formula, M_{t+1} has the sign of A²−(β(1−γ)−A)², e.g. β(2A−β)<0 at γ=0 when A<β/2; it is nonnegative only for γ near the lemma's choice. |
| mars-9a-9 | MARS | H ≻ ρI not implied (9a.9) | L:805 "implicitly satisfied ... since we add a small $\epsilon$"; L:489 "\Hb_t := \sqrt{diag(\mb_t^2)}" | ambiguity | no | dnm | Lion's H has no ε. |
| mars-9a-10 | MARS | rate with/without log (9a.10) | L:341 "O(T^{-1/3})"; L:837 "O(\log(T)/T^{1/3})" | typo | no | dnm | Log factor dropped once. |
| mars-9a-11 | MARS | full-rank Shampoo identity (9a.11) | L:568 "(\mb_t\mb_t^\top)^{-1/4}\mb_t(\mb_t^\top\mb_t)^{-1/4}" | ambiguity | no | dnm | Needs full rank or pseudo-inverse. |
| mars-9a-12 | MARS | Muon lr outside grid (9a.12) | L:2119 grid to 6e-3; L:2184 "2e-2" | ambiguity | no | dnm | Grid likely for AdamW/MARS only. |
| mars-9a-13 | MARS | M_t/m_t overload (9a.13) | L:547, L:601 | typo/notation | no | dnm | Notation. |
| lion-9a-1 | Lion 2302.06675 v4 | program constants give 0.997 not 0.99 (9a.1) | L:344 "m = interp(g, v, 0.899)"; L:346 "v = interp(g, m, 1.109)"; L:1371-1373 raw "0.8999999761581421", "1.109133005142212"; L:245 "$\beta_2=0.99$ by default are derived from Program"; L:529 "~0.9 and ~1.1 is equivalent to one with ~0.99" | genuine error | no | high | With interp(x,y,a)=(1−a)x+ay, the discovered program's momentum EMA factor is 1.109×0.899 ≈ 0.997 (raw constants 0.998), not the 0.99 quoted as derived from it. |
| lion-9a-2 | Lion | 3-10x holds vs AdamW (9a.2) | L:1007 "3-10x smaller than that for AdamW"; L:1542-1543 Adafactor 8e-4 vs 3e-5 | no error (note agrees) | n/a | dnm | All AdamW rows lie in 3-10x. |
| lion-9a-3 | Lion | lr·λ not fixed (9a.3) | L:1012 "λ ... 3-10x larger ... to maintain a similar strength"; L:1540-1541 ViT-H/14 | our misreading (overstated) | n/a | dnm | ViT-H/14's λ is 3x larger, inside the stated range; see Corrections. |
| lion-9a-4 | Lion | ratios from experience (9a.4) | L:1007 "Based on our experience" | ambiguity | n/a | dnm | Stated as experience. |
| lion-9a-5 | Lion | Adafactor baselines with β1=0.9 (9a.5) | L:1566-1569 | differing convention | n/a | dnm | Baseline choice. |
| lion-9a-6 | Lion | "redundent" (9a.6) | L:1363 | typo | no | dnm | Spelling. |
| shampoo-9a-1 | Shampoo 1802.09568 v2 | R_T sums from t=0 (9a.1) | adamoo:505-506 "L_T = \eps I_m + \sum_{t=1}^T ..., R_T = \eps I_n + \sum_{t=0}^T" | typo | no | dnm | Should start at t=1. |
| shampoo-9a-2 | Shampoo | theorem silent on η (9a.2) | adamoo:741 "choosing $\eta = D/\sqrt{2r}$"; adamoo:710 "M_t = \sum_{s=1}^t g_t g_t\tr" | ambiguity (+ typo) | no | dnm | Standard oracle-step-size convention in online learning; D is fixed once iterates are projected (adamoo:524-528). |
| shampoo-9a-3 | Shampoo | H_0=0 vs L_0=εI (9a.3) | adamoo:691 "and $H_0 = 0$"; adamoo:193 "L_0 = \epsilon I_m" | differing convention | n/a | dnm | H_0=0 is the analysis convention; the bound is unaffected. |
| shampoo-9a-4 | Shampoo | O(T^{1/4}) conditional (9a.4) | adamoo:516-520 "fix $\eps=0$ for simplicity"; adamoo:524-528 "can be easily addressed ... projected" | our misreading | n/a | dnm | The paper states both conditions and the projection fix itself. |
| shampoo-9a-5 | Shampoo | default η=1.0 vs swept baselines (9a.5) | adamoo:1084 "we simply used the default learning rate of $\eta=1.0$" | differing convention | n/a | dnm | Methodology, not an error. |
| shampoo-9a-6 | Shampoo | invertibility, H_0 undefined (9a.6) | adamoo:193, 386 | typo | no | dnm | Cosmetic. |
| soap-9a-1 | SOAP 2409.11321 v2 | G = −∇ then W − η·(…) (9a.1) | L:253 "G_{t} ... \gets -\nabla_W \phi_{B_t}(W_t)"; L:257 "W_t \gets W_{t-1} - \eta \hat{H}^{-1/2}G_{t}"; L:312, L:321 same in Alg. 3 | typo (sign) | no | medium | All three boxes define G as the negative gradient and then subtract η·precond(G), an ascent step; one sign should flip. |
| soap-9a-2 | SOAP | 1_m vs 1_n (9a.2) | L:275 "\E_{B}[G'_{B} \odot G'_{B}] \mathbf{1}_m"; L:276 "\mathbf{1}_n^\top"; L:277 "\mathbf{1}_n^\top A"; L:295 | typo | no | dnm | The all-ones vectors' sizes are swapped. |
| soap-9a-3 | SOAP | AC^T ill-typed (9a.3) | L:277 "\frac{A C^T}{\mathbf{1}_n^\top A}" | typo | no | dnm | Should be AC. |
| soap-9a-4 | SOAP | V̂_t, t undefined in Alg. 3 (9a.4) | L:318 "\sqrt{\hat{V}_t}"; L:325 "t \% f == 0" | typo | no | dnm | Caption says bias correction omitted. |
| soap-9a-5 | SOAP | Claim needs ε=0 (9a.5) | L:278 "\sqrt{\hat{V}_t} + \epsilon"; L:285 "are equivalent" | ambiguity | no | dnm | Equivalence holds at ε=0. |
| soap-9a-6 | SOAP | u_i, v_j undefined (9a.6) | L:297-300 | ambiguity | no | dnm | Inferred eigenvectors; proof is otherwise right (we re-derived A_i=λ_i). |
| soap-9a-7 | SOAP | "256 batch size" (9a.7) | L:612 "with 256 batch size"; L:611 "256k batch size" | typo | no | dnm | 256k tokens. |
| soap-9a-8 | SOAP | two Discussion sections (9a.8) | L:531, L:539 | typo | no | dnm | Leftover section. |
| ademamix-ref-one_minus_beta3 | AdEMAMix | ADEMAMIX_CLOCKS (references.py:555) | L:365 β3=0.9999; L:1118 "\beta_3=0.999 ... better" at fewer iterations | differing assumption | n/a | dnm | The paper fixes β3; its own short-run study favours a smaller β3, the engine's direction. |
| adafactor-ref-eps1 | Adafactor | ADAFACTOR_HP eps1 input/hidden (references.py:561) | main:484 "\epsilon_1 = 10^{-30} % exists just to prevent division by zero" | differing assumption | n/a | dnm | A guard constant vs a scaled damping; same step in practice. |
| adafactor-ref-box-beta1 | Adafactor | ADAFACTOR_BOX one_minus_beta1 (references.py:566) | main:223 momentum off | differing assumption | n/a | dnm | Design choice. |
| adafactor-ref-beta2-last | Adafactor | ADAFACTOR_BOX one_minus_beta2_last_step (references.py:570) | main:488 "\hat{\beta_2}_t = 1-t^{-0.8}" | differing assumption | n/a | dnm | Increasing-memory schedule vs fixed per-run clock. |
| adafactor-ref-relative_step | Adafactor | ADAFACTOR_HP hidden relative_step (references.py:575) | main:487 "\rho_t = \min(10^{-2}, 1/\sqrt{t})" | differing assumption | n/a | dnm | One ρ at one width; no width rule claimed. |
| ademamix-find-1 / ademamix-lean-ademamix_slow_moment | AdEMAMix | defaults "unbounded" (findings_log 2026-11-10; claims/update_actions.py:241) | L:304 "we often use $\beta_3=0.9999$"; L:305 "models using a large $\beta_3$ would diverge early" | differing assumption (not a paper error) | n/a | dnm | At ε=0 and worst-case gradient histories the slow term is unbounded when β3² ≥ β2 (0.9998 > 0.999); the paper reports early divergence and adds warmups for it. |
| adafactor-find-1 | Adafactor | "Adafactor disagree" (findings_log 2026-10-25) | n/a | differing assumption (our modelling, superseded) | n/a | dnm | Not a paper claim. |

Counts (91 rows): genuine error 10, typo/notation 36, ambiguity 26, differing assumption/convention 13, our misreading 4,
no error 1, unrendered 1. Safety: high 2, medium 11, do not mention 78.

## Corrections to our files

- `docs/papers/lars.md` 9a.3: not an inconsistency. ‖g+βw‖ ≤ ‖g‖+β‖w‖, so the denominator bounds the step by γη‖w‖ and the
  paper never claims equality. Reword as an observation that the step is at most, not exactly, γη‖w‖.
- `docs/papers/lars.md` 9a.6: the four AlexNet numbers come from different batches (256 vs 512), LRs and averaging
  ("averaged over last 5 epochs", L:132). Downgrade from VERIFIED inconsistency to "different settings".
- `docs/papers/lamb.md` 9a.12: bias correction does not break the bounds used: v̂ ≥ v keeps both ‖r‖ ≤ √(d_i/(1−β2)) and
  √v̂ ≤ G. Only ε matters, turning G into G+ε in the lower bound. Drop "and bias correction".
- `docs/papers/lamb.md` 9a.9: can become VERIFIED. At λ=0 (the setting of both theorems, alg:67, alg:83) bias correction is a
  per-step scalar on r, and it cancels in r/‖r‖ (exactly at ε=0).
- `docs/papers/lion.md` 9a.3: overstated and aimed at the wrong row. The rule is "λ 3-10x larger" (L:1012), and ViT-H/14
  meets it (0.1 → 0.3, 3x). The rows outside the range are CoAtNet-1/-3, where λ goes from 0.05 to 1.0, 20x (L:1524-1527).
  Several rows change lr·λ by 3-4x (Mixer-B/16, CoAtNet, ImageNet-21K ViT-B/16), so "similar strength" is loose rather
  than violated by one row.
- `docs/papers/shampoo.md` 9a.3: says "VERIFIED" for something the note itself shows is harmless. H_0=0 is the standard
  analysis convention, so this is not an error. 9a.4: the paper itself gives the ε=0 simplification and the projection fix
  for D (adamoo:516-528), so this is not a suspected error.
- `docs/papers/adafactor.md` 9a.6 (ε1 inside the factored sums): the computation is correct, but the paper makes no claim
  it contradicts. Move it to an observation.
- `docs/papers/adam_mini.md` last 9a bullet: not an inconsistency, because the box shows only the v recursion. Remove it.
- `docs/papers/mars.md` 9a.1: the Section 3 text leaves m_t unclipped as well (L:403), not only v_t.
- `docs/findings.md:805` / findings_log 2026-11-10 title "AdEMAMix's defaults are unbounded": add "at ε=0, worst case over
  gradient histories". The claim statement (`ademamix_slow_moment` (d)) already says so. This is consistent with the
  paper's own report of early divergence at large β3 (L:305), not a paper error.
- Unrecorded slip found while auditing (not in our files): SOAP Algorithms 1-2 compute G_t at W_t, then set
  W_t ← W_{t−1} − … (L:253, 257, 267, 280). This is an index slip. Do not mention it publicly.

## Top 3 most mentionable

1. **Lion's β2 = 0.99 does not follow from the printed program (lion-9a-1, high).** The paper uses interp(x, y, a) =
   (1−a)x + a·y. Adam's m = interp(g, m, 0.9) at L:328 fixes this convention. Program 2 (L:344, 346) sets
   m = interp(g, v, 0.899) = 0.101g + 0.899v, then v = interp(g, m, 1.109) = −0.109g + 1.109m = 0.00301g + 0.99699v. So the
   tracked momentum is an EMA with factor 0.997. The raw program (L:1371-1373: 0.8999999761581421, 1.109133005142212) gives
   1.109133·0.9 = 0.99822. The paper says β2 = 0.99 "by default are derived from Program" (L:245) and that "~0.9 and ~1.1
   is equivalent to one with ~0.99" (L:529). That holds only after rounding 1.109 to 1.1. The rounding is not harmless,
   because 1−β2 moves from 0.0018 (raw) to 0.01, a memory about 5.6x shorter. β1 ≈ 0.9 does match. The default β2 = 0.99
   may well be a good tuned choice; the point is only that the stated derivation does not produce it.
2. **LAMB's bias-correction note (lamb-9a-7 high, lamb-9a-9 medium).** app:201 says Adam's correction changes the
   learning rate by √((1−β2^t)/(1−β1^t)). With m̂ = m/(1−β1^t) and v̂ = v/(1−β2^t), the step is
   m̂/√v̂ = (m/√v)·√(1−β2^t)/(1−β1^t), Kingma and Ba's α_t. The first factor is not under the root. Separately, LAMB's step
   (alg:60) is φ(‖x‖)(r+λx)/‖r+λx‖. A per-step scalar c_t on r (bias correction at ε=0) then cancels exactly when λ=0, the
   case both theorems analyse (alg:67, alg:83). In general the scalar changes the step only through the relative weight of r
   and λx (and ε). So in LAMB the correction is not a learning-rate rescaling, and "same effect as learning rate warmup"
   (app:202) can only work through weight decay.
3. **MARS's convergence proof analyses a different momentum than the algorithm it names (mars-9a-2, medium).**
   Theorem `thm:no-weight-decay` is stated "In Algorithm varga_meta" (L:809). That algorithm clips c_t to unit norm and
   averages the clipped c̃_t into m_t (L:297-298). The proof of Lemma `lem:recursion` (L:1405-1406) expands m_{t+1} "by
   the definition of m_t in Algorithm varga_meta" with the unclipped c_{t+1}. That gives the exact variance-reduction
   identity, which clipping breaks whenever ‖c_t‖ > 1; the threshold is 1.0 in the experiments (L:2159). Meanwhile Lemma
   `lem:v_bound` (L:1379) uses ‖c̃_t‖ ≤ 1 to bound v_t. The bound therefore holds for unclipped m with clipped v, and
   covers neither stated algorithm. A fix would analyse the clipped m_t with a clipping-bias term, or state the theorem
   for the unclipped variant. Runners-up: LARS's abstract and intro claim "no accuracy loss" at 32K against its own
   −0.7% / −2.6% (lars-9a-4), and AdEMAMix's "96M tokens" for about 96B (ademamix-9a-2).
