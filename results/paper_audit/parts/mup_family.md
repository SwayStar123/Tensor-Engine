# Paper-error audit: cluster `mup_family`

Papers: CompleteP 2505.01618, Complete(d)P 2512.22382, Complete-μE 2605.23893, HyperP 2603.28743, GQA-μP 2605.15290,
u-μP 2407.17465, μnit Scaling 2502.05967, Unit Scaling 2303.11257, Scaling Exponents (Everett et al.) 2407.05872.
For every paper the cited version (`docs/papers/sources.txt`) is the latest on arXiv as of 2026-11-24 (checked on the abs
pages), so one TeX tree per paper was read: `references/arxiv/<id>vN/`. CompleteP v1, v2 and v3 were also fetched to
check the history of the Emb./Unemb. ε row. All sources are gzipped tarballs with TeX; none are PDF-only. Quotes use
paths relative to `references/arxiv/<id>vN/`. No Lean claim (`tensor_engine/claims`, `formal/.../Proofs`) names any
of these papers as wrong (grepped), so there are no `-lean-` rows.

Class key: GE = genuine error, TY = typo/notation slip, DA = differing assumption/convention (not an error), AM =
ambiguity, MR = our misreading. Safety: H = high, M = medium, DNM = do not mention.

## Table

| ID | Paper (arXiv, versions) | Our claim (where) | Source quote (file:line) | Class | Fixed in latest? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| completep-9a-1 | CompleteP 2505.01618 v4 (=latest) | D2 text says η=Θ(L^{1-α}); everywhere else L^{α-1} (completep.md:200) | main.tex:410 "$\eta^\ell =\Theta(L^{\alpha -1})$"; main.tex:454 "learning rate in AdamW to be $\eta = \Theta(L^{1-\alpha})$" | TY | No | M | One sentence of CompleteP gives the AdamW depth exponent as L^{1-α}; its table and derivations use L^{α-1}. |
| completep-9a-2 | CompleteP v4 | Final-LN LR: table has no depth factor, appendix gives L^{α-1} (completep.md:201) | main.tex:220-222 Final-LN LR "$\eta_{\text{base}}$"; appendix.tex:135-136 "$\Delta g_i=\Theta(L^{\alpha-1})$ ... $\ell \in \{0,L\}$" | TY | No | M | CompleteP's appendix assigns the final LayerNorm the in-stream update size Θ(L^{α-1}); its Table 1 and its own D2 (non-residual layers move by Θ(1)) give no depth factor. |
| completep-9a-3 | CompleteP v4 | η_base "2E-08" in experiment table (completep.md:202) | appendix.tex:303 "& 2E-08"; appendix.tex:327 "$\eta_\text{base}=0.0039$" | TY | No | DNM | (Table nit: 2^{-8} printed as 2E-08.) |
| completep-9a-4 | CompleteP v4 | D2 written on the squared norm Θ(1/L) while derivations use entrywise Θ(1/L) (completep.md:203) | main.tex:450 "$\frac{1}{N}\| \Delta_{\bm \theta^{\ell}} \mathbf h^{\ell+1} \|^2_2 \in \Theta( 1/L )$"; appendix.tex:79-84 coherent sum of L terms to Θ(1) | TY | No | M | CompleteP's Desideratum 2 bounds the mean squared block change by Θ(1/L), whereas its derivation (and its LR rule) needs a per-entry change Θ(1/L), i.e. mean square Θ(1/L²). |
| completep-9a-5 | CompleteP v4 | FLOP-savings formula has exponent −1/b, giving negative savings (completep.md:204) | appendix.tex:405 "$1 - (1 - (d_{\mu P} - d_{\alpha=1}))^{-1/b}$"; appendix.tex:403 "$F(X) = aX^{-\frac{1}{b}}$" | TY | No | M | With F=aX^{-1/b}, the printed savings 1−(1−Δd)^{−1/b} is negative for Δd>0; the intended formula is 1−(1−Δd)^{1/b} (equivalently 1−(1+Δd)^{−1/b} to first order). |
| completep-9a-6 | CompleteP v4 | "Defintion", "ComplteP", "pre-multipy" (completep.md:205) | appendix.tex:226 "Defintion"; :256 "ComplteP"; :224 "pre-multipy" | TY | No | DNM | (Spelling.) |
| completep-ref-unembed | CompleteP v4 | unembed init/mult/lr/eps differ from engine (references.py:170-177) | main.tex:230 "$\cdot m_N^{-1}$" | DA | n/a | DNM | (Gauge choice; equivalent under Adam once ε moves with the multiplier.) |
| completep-ref-wd | CompleteP v4 | α=½ hidden WD has no depth factor; engine wants lr·λ const (references.py:179-184) | appendix.tex:182 "show no additional depth correction to the weight decay parameter $\lambda$ is required" | DA | n/a | DNM | (Differing decay desideratum; references.py already says so.) |
| completep-ref-score | CompleteP v4 | literal Q^TK/N with fixed d_head (references.py:186-195) | main.tex:156 "$d_\text{head}=64$ ... we use $\QB^\top\KB / N$" | AM | No | DNM | (Likely 1/d_head meant; not an error claim.) |
| completep-ref-b_k | CompleteP v4 | key-bias lr never acts (references.py:197-201) | main.tex:203 Hidden Bias LR row (all hidden biases) | DA | n/a | DNM | (True but harmless: a zero-gradient parameter's lr is irrelevant.) |
| completep-cdp-emb_eps | CompleteP v1-v4 (claim by Complete(d)P) | CompleteP's table had constant emb. ε; should be 1/n (references.py:31-32; complete_d_p.md 4.1) | v3 main.tex:237-239 Emb.&Unemb. ε "$\epsilon_{\text{base}}$" in all columns; v3 appendix.tex:212 "$\epsilon^\ell = \epsilon_0 N^{-1} , \ell \in \{ 0, L \}$"; v4 main.tex:237-239 "$\epsilon_{\text{base}}\cdot m_N^{-1}$"; v4 main.tex:166 thanks Complete(d)P "for finding typos" | GE (table typo; appendix derivation was right) | Yes, v4 (Jan 2026) | H (credit Complete(d)P) | Versions 2-3 of CompleteP's Table 1 gave the embedding and unembedding Adam ε no width factor, contradicting its own appendix (ε ∝ 1/N); Complete(d)P pointed this out and v4 corrected the table. |
| cdp-9a-1 | Complete(d)P 2512.22382 v1 (=latest) | k'=κk should be k'=k/κ (complete_d_p.md:182) | sections/completedp.tex:99 "$m_km_\eta^2 = 1$"; :103 "$\eta' = \sqrt{\kappa}\eta, \enspace k' =\kappa k$" | TY | No | M | Complete(d)P's batch rule prints k′=κk, but its own condition m_k m_η²=1 with m_η=√κ gives k′=k/κ (fewer steps at larger batch, as the table's "iterations ∝ m_D/m_B" says). |
| cdp-9a-2 | Complete(d)P v1 | SDE drift lacks a minus sign (complete_d_p.md:183) | completedp.tex:96 "$- \frac{\eta}{\sigma}\left(\boldsymbol{g} + \lambda\sigma\boldsymbol{\theta}^{k}\right)$"; :98 "$d\Theta_t = \frac{1}{\eta\sigma}(\boldsymbol{g} + \lambda\sigma\Theta_t)dt$" | TY | No | DNM | (Sign slip.) |
| cdp-9a-3 | Complete(d)P v1 | "ε by m_N" should be m_N^γ (complete_d_p.md:184, 9b.5) | appendix.tex:182 "multiplying the AdamW $\epsilon$ parameter by $m_N$"; :186 "scaled as $m_N^{-1}$" | MR | n/a | DNM | (The paper is right for the case it treats: moving a multiplier c into the weight scales ε by 1/c = m_N for γ=−1.) |
| cdp-ref-ln_f_eps | Complete(d)P v1 | Final-norm ε should be ∝1/n, table gives width-free (references.py:217-226; complete_d_p.md:185; findings.md:568; findings_log 2026-09-30) | completedp_table.tex:50 "Output weights/biases/norms" (blank = $\epsilon_\t{b}$); :47 hidden norms "$\times \mNmone$"; appendix.tex:276 "output layer norm multipliers"; appendix.tex:161 "loss gradients for any hidden (pre-)activation ... $\Theta(1 / N)$"; appendix.tex:169 "$\epsilon$ should match the scale of the gradient" | GE | No | H | Complete(d)P's table gives the final (output) LayerNorm gain a width-independent Adam ε, but its gradient is a hidden-activation gradient (Θ(1/N) by the paper's own appendix) times a unit normalised input, so the paper's ε-matches-gradient rule gives ε ∝ 1/N, as for its hidden norms. |
| cdp-ref-schedule_eps | Complete(d)P v1 | ε ∝ √(D/B) is a "Paper error" (references.py:369-375; complete_d_p.md:186; findings_log 2026-10-29; findings.md:569) | completedp_table.tex:47 "$\times \sqrt{\frac{\mDD}{\mBB}}$"; completedp.tex:153 "only adjusting the signal-to-noise parameter in the AdamW SDE, while keeping all other terms constant"; :154 "scale the number of tokens by increasing batch-size only"; appendix_related_work.tex:24 "AdamW $\epsilon$ on the grounds of the proposed SDE principles" | DA / AM (internal tension, underived) | No | M (not "paper error") | Complete(d)P's ε ∝ √(D/B) follows from applying its empirical iso-horizon rule (all hyperparameters fixed when B and D grow together) to ε as well, but it is not derived, and at fixed batch it grows ε as √D while the per-step gradient noise ε is meant to match does not change. |
| cdp-9a-5b | Complete(d)P v1 | (1−β) ∝ B/D not derived (complete_d_p.md:186) | completedp_table.tex:58-59 "$\times \frac{\mBB}{\mDD}$" | AM | No | DNM | (Consistent with Malladi at fixed D plus iso-horizon; only the derivation is missing.) |
| cdp-ref-qk_norm_eps | Complete(d)P v1 | QK-norm ε width-free vs engine n^-1/2 (references.py:244-253) | appendix.tex:166-169 "approach \textit{i.i.d.} ... should also be scaled as $\Theta(1)$" | DA | n/a | DNM | (Trained-gradient vs init-gradient desideratum.) |
| cdp-9a-6/8 | Complete(d)P v1 | WD rules inherited, unembedding WD unmarked (complete_d_p.md:187,189) | completedp_table.tex:53-54 "$\times \mNN$" | AM | No | DNM | (Omission, not an error.) |
| cdp-9a-7 | Complete(d)P v1 | cosmetic typos, duplicate label (complete_d_p.md:188) | appendix.tex:152 "Concretetely"; :186 "would also have to had to be"; :133 "he search"; :244,:251 duplicate `fig:baseline-num-trials-vs-ce` | TY | No | DNM | (Spelling.) |
| mue-9a-1 | Complete-μE 2605.23893 v2 (=latest) | no ε rule for new multipliers (complete_mue.md:231) | L:232 "gradient-magnitude-normalized regime" | DA | n/a | DNM | (ε→0 regime is stated.) |
| mue-9a-2 | Complete-μE v2 | H_tot = a Σ_g h_g inconsistent with `128e8a4g1s`, 4608 (complete_mue.md:232) | L:1423 "$H_{\mathrm{tot}}=a\sum_{g=1}^{G} h_g$"; L:766 "\texttt{128e8a4g1s} with per-expert width $512$ and total active FFN width $4608$"; L:950 "$a$ & number of activated experts per token"; L:1425 "one global route scale $r=a$" | AM (inconsistent meaning of a) | No | M | For grouped MoE, Complete-μE's H_tot = aΣ_g h_g reproduces its stated active width only if a is the per-group count, while its route scale r=a and its notation table use a as the total number of activated experts. |
| mue-9a-3 | Complete-μE v2 | router treated with hidden rule (complete_mue.md:233) | L:383-388 W_gate std $\rho_d^{-1/2}$, LR $\rho_d^{-1}$ | DA | n/a | DNM | (Readout vs hidden classification depends on whether N scales.) |
| mue-9a-4 | Complete-μE v2 | large-run LRs vs proxy (complete_mue.md:234) | L:674, L:768 | AM | n/a | DNM | (Unexplained, not wrong.) |
| mue-9a-5/6/7 | Complete-μE v2 | sigmoid wording; symbol/typo nits; scope (complete_mue.md:235-237) | L:267, L:1389, L:900 "bridget" | TY/AM | No | DNM | (Minor.) |
| hyperp-9a-1 | HyperP 2603.28743 v2 (=latest) | CEL caption says "than the MuonH baseline" (hyperp.md:137) | neurips_2023.tex:668 "1.58$\times$ CEL than the MuonH baseline"; :683 "1.58\times ... over the Muon baseline" | TY | No | DNM | (Caption slip.) |
| hyperp-9a-2 | HyperP v2 | "within 0.001" vs spread 0.0014 (hyperp.md:138) | :561 "within a 0.001 difference"; :1301-1303 2.4711, 2.4697, 2.4700 | TY | No | DNM | (Rounding nit.) |
| hyperp-9a-3 | HyperP v2 | unrolled sum index (hyperp.md:139) | :1068-1075 "\sum_{l=1}^{L} \left(\prod_{k=l+1}^{L-1} A_k\right)b_l" | TY | No | DNM | (Index slip.) |
| hyperp-9a-4..9 | HyperP v2 | L↔2d, L∝d, isotropy, T^{-0.32} rows, head mult., η₀ (hyperp.md:140-145) | Table 1 :351-389 | AM | No | DNM | (Unstated assumptions, not errors.) |
| gqa-9a-1 | GQA-μP 2605.15290 v1 (=latest) | "Init. Var." row holds std 1/√n (gqa_mup.md:172) | sections/02_spectral_feature_learning.tex:140,143 "Init. Var." "$1/\sqrt{\text{n}}$"; :229 "$(r\times \frac{n}{r}\times n\times \sigma^2)^{\frac{1}{2}}$"; :261 "$\sigma = \frac{1}{\sqrt{n}}\sigma_0$"; appen/01_detailed_math.tex:105 "$\sigma$ is the variance" | TY | No | M | GQA-μP's Table 1 labels its 1/√n entries as initialisation variance, while its derivation uses them as the standard deviation (variance ∝ 1/n). |
| gqa-9a-2 | GQA-μP v1 | Lemma 1 shapes transposed (gqa_mup.md:173) | appen/01_detailed_math.tex:44 "$A \in \bm{R}^{n \times \frac{n}{r}}$" vs main :210 "$\R^{\frac{n}{r}\times n}$" | TY | No | DNM | (Result unaffected.) |
| gqa-9a-3 | GQA-μP v1 | index typos (gqa_mup.md:174) | 02_...tex:70 "$\sum_{k=1}^t\Delta \bm{W}_t^\ell$" | TY | No | DNM | (Index slip.) |
| gqa-9a-4 | GQA-μP v1 | K/V LR compares update to W₀'s spectral norm, init to expected norm (gqa_mup.md:175) | 02_...tex:235 "Bai-Yin"; :248 "we require $\norm{\Delta \bm{W}_t}=\Theta(\norm{\bm{W}_0})$"; :257 "$\Theta\left(\frac{\eta n}{\sqrt{r}}\right)$" | AM | No | DNM | (Unjustified step; at fixed r it only sets a constant the paper validates empirically.) |
| gqa-9a-5 | GQA-μP v1 | output LR/WD table vs text (gqa_mup.md:176) | :149-163 Unemb. mult. $1/n$, LR 1, WD 1; :188 "hidden and output Layers ... $\lambda^\ell = \Theta(n)$" | DA (gauge) | n/a | DNM | (Consistent once the 1/n multiplier is folded in.) |
| gqa-9a-6 | GQA-μP v1 | depth induction drops ℓβ² (gqa_mup.md:177) | 02_...tex:341-346 "the higher-order term $\ell\beta^2$ is dominated by the linear terms ... $\leq \Theta(1 + (\ell + 1)\beta)$"; :349 "$\norm{\overline{G}_t^L} = \Theta(1 + L\beta)$" | GE (invalid step; conclusion β=Θ(1/L) survives) | No | M | GQA-μP's depth induction drops an ℓβ² term at each of L steps; the recursion itself gives (1+β)^L, which agrees with 1+Lβ up to a constant only when β=O(1/L) (e.g. g=I, β=½, L=16 gives 657, not 9). |
| gqa-9a-7 | GQA-μP v1 | argument excludes α<1 (gqa_mup.md:178) | :352-355 "it must shrink in exact proportion to the total depth" | DA (worst-case coherent bound) | n/a | DNM | (Differs from CompleteP's α∈[½,1] by assumption.) |
| gqa-9a-8 | GQA-μP v1 | "coupled"/"decoupled" terminology (gqa_mup.md:179) | :172 "We focus on \textbf{coupled} weight decay, which is the type ... in PyTorch" | DA (terminology) | n/a | DNM | (Naming.) |
| gqa-9a-9/10/11 | GQA-μP v1 | batch formula ~1.5× off table; identical Var. Loss; "Complete-P depth and WD" claim (gqa_mup.md:180-182) | appen/06_extended_experimental.tex:9 "$B = 0.000733 \times \sqrt{n_{tokens}}$" vs :60 "32"; :134-135 "$4.87\times 10^{-1}$" twice | AM | No | DNM | (Unexplained, not shown wrong.) |
| gqa-9a-12/13 | GQA-μP v1 | `\bm{R}`; r=5 with 12 heads (gqa_mup.md:183-184) | 02_...tex:267 "$r \in \{1,2,3,4,5,6,12\}$" | TY | No | DNM | (r=5 cannot divide 12 heads.) |
| gqa-ref-kv | GQA-μP v1 | K/V init/lr wrong when r ∝ n (references.py:377-394; findings.md:597) | 02_...tex:268-270 "in practice, $r$ is not scaled to infinity ... this particular infinite limit is not a realistic scenario"; "Our derivations remain valid in the asymptotic limit" | DA (regime the paper does not target) | n/a | DNM | (Outside the paper's fixed-r regime.) |
| umup-9a-1 | u-μP 2407.17465 v3 (=latest) | text says backward 1/√fan_in, footnote 1/√fan_out (u_mup.md:307) | arXiv/sections/4_...tex:29 "we apply the desired $\leftarrow 1/\sqrt{\fanin}$ factor"; :65 "$ 1 / \sqrt{\fanout}$ scaling in the backward pass"; F_...tex:91 "$\sum_{i=0}^l$" | TY | No | DNM | (Footnote and op table are right.) |
| umup-9a-2..8 | u-μP v3 | undefined s; HP names; τ_l; depth meaning; k≥0; attribution; abc ε (u_mup.md:308-314) | B_...tex:27 "$\sqrt{\frac{\log(s)}{s}}$"; F_...tex:101 "$\tau_l$"; 2_background.tex:34 "invariant to changes of the kind" | TY/AM | No | DNM | (Notation and scope.) |
| umup-ref-emb_lr | u-μP v3 | 1/√fan_out embedding LR from sweeps (references.py:152-156) | 4_...tex:203 "We offer no theoretical justification for our rule" | DA | n/a | DNM | (Paper states it is empirical.) |
| munit-9a-1/3 | μnit 2502.05967 v3 (=latest) | ‖c‖₂ for variance; sign(c)=c/c² (munit.md:199,201) | example_paper.tex:237 "$\sigma^2_{\mathbf{a}(k)} = \|\mathbf{c}\|_2$"; :666 "$\text{sign}(c_t)$ as $c_t / c_t^2$" | TY | No | DNM | (Missing square / square root.) |
| munit-9a-2 | μnit v3 | unit-weight linear output called χ²_k (munit.md:200) | :573 "our outputs will be $\chi^2$ random variables with $k$ degrees of freedom" | GE (misstatement; conclusion unaffected) | No | DNM | (Σx_iw_i has mean 0, variance k; not χ².) |
| munit-9a-4/5/6 | μnit v3 | Adam/Lion numerator; LN LR; TPR column (munit.md:202-204) | :661-674; :371-378; :432-435 | AM/TY | No | DNM | (Undefined symbols; rounding.) |
| munit-9a-7 | μnit v3 | "∝ 1/k" vs e/k (munit.md:205) | :196 "$\sigma^2_{\mathbf{a}} \propto \frac{1}{k}$"; :226 "$\frac{e}{k} - \frac{e-1}{k^2}$" | MR | n/a | DNM | (e/k is ∝ 1/k; no inconsistency.) |
| us-9a-1..4 | Unit Scaling 2303.11257 v2 (=latest) | xent sign; τ vs √τ; FP range endpoints swapped; missing comma (unit_scaling.md:354-357) | sections/appendix.tex:431 "$= \log \mathrm{softmax}(x)_t$" vs :358 "$-\log$"; :491 "$\tau \, \hat{f}(\hat{x})$"; :45 "$\left[2^{2^{E-1}}, 2^{2-2^{E-1}}\right]$"; :528 "$x_{\textrm{seg}}x_{\textrm{pos}}$" | TY | No | DNM | (Typos; scaling factors unaffected.) |
| us-9a-5/6 | Unit Scaling v2 | sigmoid last digit, GELU constant; SNR rounding mode (unit_scaling.md:358-359) | app:342 empirically computed; app:74 | TY/AM | No | DNM | (Sampling noise / unstated rounding.) |
| us-9a-7/8/9 | Unit Scaling v2 | Prop 5.1 stated for any first-order optimiser; Thm 5.2 proof scope; softmax approx (unit_scaling.md:360-362) | us:39 "a first-order optimiser"; app:346-354 | AM/DA | No | DNM | (Statement broader than proof; stated approximation.) |
| se-9a-1 | Scaling Exponents 2407.05872 v2 (=latest) | g¹ should use min, not max (scaling_exponents.md:221) | main.tex:1097 "$g_l^t = -\lim_{n \rightarrow \infty} \log_n \norm{\frac{\partial \mathcal{L}}{\partial W_l^t}}$"; :1262 "$W_{L+1}^1 \sim \max(-b_{L+1}, -a_{L+1} - c_{L+1})$ ... $g_l^1 = \max(a_{L+1} + b_{L+1}, 2a_{L+1} + c_{L+1}) + a_l$"; also :478, :1273-1275, :1324 | GE | No | M | In the SGD third-forward-pass analysis of Everett et al., the readout's larger scale (a max of scale exponents) should lower the gradient's negative exponent, giving g¹ = min(a+b, 2a+c) + a_l rather than the printed max; Table 1's SGD cells agree with the min form. |
| se-9a-2 | Scaling Exponents v2 | μP/MFP SGD no-align readout LRs not the printed constraints' max (scaling_exponents.md:222) | :1252 "$2a_{L+1} + c_{L+1} - \alpha_{L+1} \geq 0$"; Table 1 :300 μP readout SGD No-Align "1", :310 MFP "$n$"; caption :314 "assuming ``no alignment'' where $\alpha_l = \omega_l = u_l = 1/2$" | GE (inconsistency) | No | M | Under no alignment the printed SGD readout constraint allows LR √n for μP and n^{1.5} for mean-field, while Table 1 lists 1 and n; the listed values follow if the readout update is also kept no larger than its initialisation, a condition the text does not state. |
| se-9a-3..5 | Scaling Exponents v2 | index/sign/Jacobian typos, cosmetic (scaling_exponents.md:223-225) | :1201 "$n^{-a_{L+1}-b_{L+1} - a_l - c_l}$"; :1105 "$\sim n^{-a_{l}} \cdot n^{-b_{l}}$"; :494 "$z_l = n^{a_l}$" | TY | No | DNM | (Typos.) |
| se-9a-6 | Scaling Exponents v2 | no seed counts / error bars (scaling_exponents.md:226) | :745 "quite noisy" | AM | n/a | DNM | (Reporting, not an error.) |

Notes: (1) `se-9a-7` (checks that passed) and Complete(d)P 9b items are not error claims and have no row. (2) For
`completep-cdp-emb_eps`: v1 Table 1 had no Emb./Unemb. ε row at all (v1 main.tex:227-230); v2 and v3 printed it width-free
while every version's appendix (`eqn:adam_eps`, v1 appendix.tex:212, v4 appendix.tex:219-222) already had ε₀N^{-1} for
ℓ∈{0,L}. Complete(d)P's wording "mistakenly derived the wrong scaling" (completedp.tex:42) overstates it: the
derivation was right and the table was wrong, which is what CompleteP v4 calls "typos" (main.tex:166).

## Corrections to our files

1. `tests/references.py:369-375` (`COMPLETE_D_P_SCHEDULE`, "eps"): "Paper error (inconsistent with their own principle)"
   overstates. It should say the factor is not derived. It follows from applying their iso-horizon rule, "all HPs fixed
   when B and D grow together" (completedp.tex:151-154), to ε. It is in tension with their ε-matches-gradient principle,
   which they state for width (app:169,179,185): at fixed B, ε grows as √D. It is a differing assumption about whether
   ε counts among the "other terms" held fixed. The same change is needed in `docs/findings_log.md` 2026-10-29 ("a
   paper error") and `docs/papers/complete_d_p.md:186` ("PAPER ERROR (eps)"). `docs/findings_log.md` 2026-09-30 ("rests
   on their empirical 'no change when B and D grow together' claim") was the accurate reading.
2. `docs/papers/complete_d_p.md:184` (9a.3) and `:198` (9b.5): our misreading. If a multiplier c is moved into the
   stored weight, the gradient scales by 1/c, so ε scales by 1/c = m_N^{-γ}. For CompleteP's γ=−1 that is m_N, as the
   paper says (app:182). `docs/research/complete_d_p.md:82` and `:136` ("ε × c") have the direction wrong. The engine's
   `GAUGE_SIGN` (eps −1, `tests/references.py:276`) is right.
3. `tests/references.py:217-226` (ln_f ε): drop or mark as unverified the sentence on CompleteP's reference code
   ("after its Jan 2026 epsilon fix gives ln_f eps/m_N"). `docs/findings_log.md` 2026-09-30 already says that code was
   not transcribed. The paper-side argument should cite app:161 and app:276 (the row covers output layer-norm
   multipliers, and hidden-activation gradients are Θ(1/N)).
4. `tests/references.py:31-32`: add that CompleteP v2-v3 printed the width-free ε row, v1 had no such row, and v4
   fixed it (main.tex:166, 237-239). The appendix always had ε ∝ 1/N, so this was a table typo, not a derivation error.
5. `docs/findings.md:597` ("GQA-muP's K / V init n^-1/2 breaks at width ~ 1/b"): restrict it to fixed KV heads with
   r ∝ n. GQA-μP says it does not target that regime (02_spectral_feature_learning.tex:268-270). At fixed r the engine
   and the paper agree (references.py:378-379).
6. `docs/papers/munit.md:205` (9a.7): not an inconsistency. e/k − (e−1)/k² is ∝ 1/k for large k, so "∝ 1/k" is correct.
7. `docs/papers/complete_d_p.md:185` (9a.4): the output biases are fine, since a logit bias's gradient is Θ(1). Only
   the output norms are wrong (row `cdp-ref-ln_f_eps`), so the item should name the final norm specifically.

## Top 3 most mentionable

**1. Complete(d)P: the final LayerNorm's Adam ε (cdp-ref-ln_f_eps, high).** Complete(d)P Table 1 (completedp_table.tex:50)
lists "Output weights/biases/norms" with an empty cell, which means ε_b with no width factor. The appendix
(appendix.tex:276) names "output layer norm multipliers" as a module type, so the row covers the final norm. The
paper's parameterisation has no output multiplier: unembedding init variance ×m_N^{-2} and LR ×m_N^{-1} (tab:37,44), so
the unembedding entries are Θ(1/N) throughout training. The gradient reaching the final-norm output is W_unembᵀ ∂L/∂logits,
which is Θ(1/N) per entry for a fixed vocabulary. This is the paper's own statement that hidden-activation gradients
are Θ(1/N) (appendix.tex:161). The gain's gradient is that times the unit-scale normalised input, so Θ(1/N). The
paper's rule "ε should match the scale of the gradient" (appendix.tex:169, 179, 185) then gives ε ∝ 1/N, which is exactly
what the table assigns to hidden norms (tab:47 "×m_N^{-1}"). The same holds in CompleteP's multiplier gauge. A
width-free ε therefore exceeds the gradient by a factor of order N, so at large width that gain's update is damped
towards zero. Our measurement (grad·width constant at 0.044 for widths 128-8192, findings_log 2026-09-30) supports this
but is not needed for the argument. The paper's appendix argues only for the unembedding weights (app:184-185).

**2. Everett et al.: max vs min in the SGD readout-feedback exponent (se-9a-1, medium).** The definition (main.tex:1097)
makes g the negative exponent of the gradient scale. After one SGD step the readout is W¹ ∼ n^{max(−b, −a−c)}
(main.tex:1262), so the effective readout n^{−a}W¹ has scale exponent max(−a−b, −2a−c). The gradient reaching earlier
layers therefore has g¹ = −max(−a−b, −2a−c) + a_l = min(a+b, 2a+c) + a_l. The paper prints max (main.tex:1262, 1273-1275,
478, 1324). Under max, a larger readout update would raise g and loosen the constraints, the opposite of the
section's stated purpose. Check: in standard parameterisation with SGD and full alignment, a=0 and b=½ give readout
c=1 (Table 1, 1/n), so 2a+c=1 > a+b=½. Printed max gives g¹=1 and a hidden LR exponent c=α−g=0 (LR 1). Table 1
(main.tex:277) lists 1/√n, which is the min/g⁰ value. The Adam results are unaffected, as the paper notes at :1279.

**3. GQA-μP: depth induction (gqa-9a-6, medium).** At 02_spectral_feature_learning.tex:341-346 the bound
‖Ḡ^{ℓ+1}‖ ≤ (1+ℓβ)(1+β) = 1+(ℓ+1)β+ℓβ² is simplified to Θ(1+(ℓ+1)β) by dropping ℓβ², which is "dominated" since β<1.
Inside a Θ that is iterated L times, the hidden constants compound. The exact solution of the recursion is (1+β)^L. A
counterexample within Assumption 2 is g^ℓ = I (full rank, operator norm 1) with β=½: then Ḡ^L = (3/2)^L I, so L=16 gives
657, while the claimed Θ(1+Lβ) gives 9. The conclusion that β=Θ(1/L) is needed for a depth-independent worst-case bound
still holds, because (1+c/L)^L ≤ e^c. Only the intermediate claim ‖Ḡ^L‖ = Θ(1+Lβ) for any β<1 is wrong. Mention it
only as a proof-step correction.

Not in the top 3, but notable and safe to cite with credit: CompleteP v2-v3's width-free Emb./Unemb. ε row, found by
Complete(d)P and fixed in CompleteP v4 (completep-cdp-emb_eps). Complete(d)P's ε ∝ √(D/B) is the most visible of our
recorded claims, and it should **not** be called a paper error in public. It is at most an underived factor in tension
with the paper's own ε principle (cdp-ref-schedule_eps).
