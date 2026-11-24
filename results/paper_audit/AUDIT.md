# Paper-error source-quote audit

Every paper error the project records (`docs/papers/*.md` §9a, `tests/references.py` `KNOWN_DISAGREEMENTS`,
`docs/findings*.md`, Lean claims, TP PRs #408 #411 #413 #414 #415 #417 #419 #428) was checked against the arXiv TeX,
fetched into `references/arxiv/` (gitignored). For each paper the cited version was compared with the latest one.
Brief: `BRIEF.md`. Adversarial referee (Fable) on the five most mentionable claims: `REFEREE.md`.

## Summary

- **605 rows** over 72 papers. Safety: **18 high**, 67 medium, 520 do not mention. Most rows are typos, notation
  slips, arithmetic nits in experiment tables, or ambiguities. About 80 are genuine errors, about 45 are our misreadings
  or not errors at all, and about 55 are differing assumptions or conventions.
- **Fixed upstream:** only CompleteP's embedding ε (v4, crediting Complete(d)P) and one nit in hybrid_ssm_transfer
  (v2). Every other cited version is the latest.
- **Referee:** all 5 confirmed, 2 with caveats.
- **Overstated in our files:** each part's "Corrections to our files" section lists them; nothing was edited. The
  ones that matter most:
  - `tests/references.py:369`: Complete(d)P's ε ∝ √(D/B) is labelled "Paper error". It follows from their iso-horizon
    rule and conflicts with their own ε principle: an inconsistency or differing assumption, never "paper error" in
    public.
  - `tests/references.py` / `docs/papers/complete_d_p.md`: their "ε × m_N" is correct, and so is μnit's "∝ 1/k"
    (our misreadings).
  - TP4 9a-1 (the SGD symmetry, PR #408) is an ambiguity: the single-layer reading is false, but the shared-shift
    reading is right.
  - `docs/papers/tp2.md` #14 is not an error. tp2 #21 and tp2b #7 are ambiguities.
  - Misreadings or overstatements in token_horizons 9a.1, second_order_mup 9a.3, precond_transfer 9a.2,
    hybrid_ssm 9a.5/8/12, muon_scalable (full rank), nGPT "≤0.3%", adaptive_sde 9a.10, spectral's `\width` caption,
    LARS 9a.3/9a.6, LAMB 9a.12, Lion 9a.3, Shampoo 9a.3/9a.4, the AdEMAMix finding's title ("unbounded" holds only at
    ε=0), and attnres (the paper's own §7 gives the right O(LN)).
  - Several line anchors have drifted (TP2b, TP4b, attnres).

Legend: Class GE = genuine error, TY = typo/notation, and so on. Safety H/high, M/medium, X/DNM = do not mention.
Theorem and lemma numbers were partly inferred from TeX counters: check them against the PDF before printing.

## High-safety claims (blog candidates)

| ID | Paper | Class | Referee | Footnote sentence |
|---|---|---|---|---|
| completep-cdp-emb_eps | CompleteP v1-v4 (claim by Complete(d)P) | GE (table typo; appendix derivation was right) | CONFIRMED: v2/v3 only (v1 has no such row); v4 fixed it and thanks Complete(d)P; the appendix was right in every version | Versions 2-3 of CompleteP's Table 1 gave the embedding and unembedding Adam ε no width factor, contradicting its own appendix (ε ∝ 1/N); Complete(d)P pointed this out and v4 corrected the table. |
| cdp-ref-ln_f_eps | Complete(d)P v1 | GE | CONFIRMED-WITH-CAVEAT: call it an inconsistency with the paper's own ε principle, not an error; rests on reading 'norms' in the output row as the final LayerNorm | Complete(d)P's table gives the final (output) LayerNorm gain a width-independent Adam ε, but its gradient is a hidden-activation gradient (Θ(1/N) by the paper's own appendix) times a unit normalised input, so the paper's ε-matches-gradient rule gives ε ∝ 1/N, as for its hidden norms. |
| tp1-9a-12 | tp1 | genuine error | not refereed | The NETSOR⁺ Master Theorem allows discontinuous (parameter-controlled) test functions, and rank stability does not exclude programs such as g² = (1+m)g¹ with m → 0, where 𝟏{g¹ ≠ g²} averages to 1 but its limit is 0; restricting the tests to pseudo-Lipschitz functions gives a correct statement. |
| tp2-9a-22 | tp2 | genuine error | not refereed | As in TP1, the NETSOR⊤⁺ Master Theorem fails for discontinuous polynomially bounded tests under rank stability (the remark's example {𝟏, (1+1/n)𝟏} consists of parallel vectors and satisfies the assumption); pseudo-Lipschitz tests give the correct statement. |
| tp3-9a-9 (+PR411) | TP3 (v3) | GE | CONFIRMED | Since JᵀJ contains each gate D^l twice, the limit spectrum involves the law of φ′(Z)², not φ′(Z); the two coincide for ReLU but not, e.g., for tanh or φ(z)=2z. |
| tp3-PR411-17 | TP3 (v3) | GE | not refereed | Diagonal matrices commute, so independent non-constant diagonal groups are classically independent (joint moments factor), never free; only the weights' freeness from the diagonals holds. |
| tp4b-9a-1 (+PR414,PR417) | TP4b (v2) | GE | CONFIRMED-WITH-CAVEAT: the lemma is false as stated; do not imply the dependent theorem fails | The lemma fails already for X = Y = −1 (or centred examples), since EXY ≥ 0 does not force joint positivity; it holds for centred jointly Gaussian pairs, but the proof of Thm 3.1.3 applies it to non-Gaussian pairs, leaving a gap. |
| tp4b-9a-2 | TP4b (v2) | GE | not refereed | GELU takes negative values (and has negative slope below ≈ −0.75), so the dichotomy theorems' assumption excludes it; softplus-type smooth ReLUs satisfy it. |
| tp4b-PR417-24 | TP4b (v2) | GE | not refereed | Dividing the update by min(‖Q‖, θ) normalises small updates to unit norm and amplifies large ones to ‖Q‖/θ; clipping needs division by max(1, ‖Q‖/θ). |
| spectral-9a-1 | 2310.17813 v2 | genuine error | CONFIRMED: appendix-only slip, v1 = v2 | For A ∈ ℝ^{m×n} between RMS-normed spaces the induced norm is √(n/m)‖A‖_*, the reciprocal of App. E's printed factor; only √(n/m) makes Condition 1′ equivalent to Condition 1. |
| idd-9a-1 | 2512.21075 v3 | genuine error (main text; appendix right) | not refereed | Because h₀ = Ux/√d is not passed through φ, the input-layer kernel in the NFD boundary condition for H₀ is ⟨x⁽ⁱ⁾,x⁽ᵏ⁾⟩/d (as in the appendix), not E[φ(H₀⁽ⁱ⁾)φ(H₀⁽ᵏ⁾)] as in the main-text definition. |
| lamb-9a-7 | LAMB | genuine error | not refereed | Adam's bias correction rescales the step by √(1−β2^t)/(1−β1^t); the appendix puts 1−β1^t under the root. |
| lion-9a-1 | Lion 2302.06675 v4 | genuine error | not refereed | With interp(x,y,a)=(1−a)x+ay, the discovered program's momentum EMA factor is 1.109×0.899 ≈ 0.997 (raw constants 0.998), not the 0.99 quoted as derived from it. |
| adamuon-9a-2 | AdaMuon v3 | genuine error | not refereed | In the optional linear-rate result, the residual K eta^2/rho with rho proportional to eta is O(eta), so the neighbourhood is O(eta), not the stated O(eta^2) (the PL-limsup result at :285 is O(eta^2)). |
| critical_batch-9a-1 | Zhang+ 2410.21676 v4 | genuine error (units) | not refereed | With D in billions the stated law gives B*≈113 at 30B tokens, but the paper's forecast table lists 2833; the table is reproduced (to ≈1%) only with D in millions of tokens. |
| critical_batch-9a-3 | same | genuine error | not refereed | In the variance-dominated regime b>a the formal corollary gives c = 1−a/min{b,2a+1}, which exceeds 1/2 whenever b>2a (e.g. a=2, b=10 gives c=0.6), so the informal range 0<c<1/2 holds only for a<b<2a; the general range is 0<c≤(a+1)/(2a+1)<2/3. |
| mup_lr_proof-9a-4 | same | genuine error (proof gap; conclusion not refuted for the frozen-endpoint setting) | not refereed | Under SP (V ∼ N(0,1/n)) the paper's own formula gives a first one-step coefficient of order n, not √n, matching its observed n⁻¹ decay of the optimal LR; the SP lemma's hypothesis (a₁/√n → nonzero constant) therefore fails and the no-transfer proof needs a different scaling. |
| commutative_width_depth-9a-1 | 2310.01683 v1 | genuine error (false for every nonzero ζ; fix: $t=1$, or sup over $t\ge t_0$ with tail from $\lfloor t_0L\rfloor$) | not refereed | Theorem 1 bounds the kernel gap uniformly over $t\in(0,1]$, but its proof, and its truth, cover only the final layer $t=1$ (or $t\ge t_0$ with a $t_0$-dependent tail). |

For the five refereed claims use the referee's rewritten footnotes in `REFEREE.md`.

## Per-cluster tables (every claim, with source quotes)

<!-- part: mup_family -->
### Paper-error audit: cluster `mup_family`

Papers: CompleteP 2505.01618, Complete(d)P 2512.22382, Complete-μE 2605.23893, HyperP 2603.28743, GQA-μP 2605.15290,
u-μP 2407.17465, μnit Scaling 2502.05967, Unit Scaling 2303.11257, Scaling Exponents (Everett et al.) 2407.05872.
For every paper the cited version (`docs/papers/sources.txt`) is the latest on arXiv as of 2026-11-24 (checked on the abs
pages), so one TeX tree per paper was read: `references/arxiv/<id>vN/`. CompleteP v1, v2 and v3 were also fetched to
check the history of the Emb./Unemb. ε row. All sources are gzipped tarballs with TeX; none are PDF-only. Quotes use
paths relative to `references/arxiv/<id>vN/`. No Lean claim (`tensor_engine/claims`, `formal/.../Proofs`) names any
of these papers as wrong (grepped), so there are no `-lean-` rows.

Class key: GE = genuine error, TY = typo/notation slip, DA = differing assumption/convention (not an error), AM =
ambiguity, MR = our misreading. Safety: H = high, M = medium, DNM = do not mention.

#### Table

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

#### Corrections to our files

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

#### Top 3 most mentionable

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


<!-- part: tp_a -->
### Cluster tp_a: TP1, TP2, TP2b

Sources fetched to `references/arxiv/<id>vN/x/` (all gzip tarballs with TeX). The latest arXiv versions are the cited
ones, so "Fixed in latest?" is "no" throughout (no erratum found):
- tp1 = 1910.12478v3 (latest v3): `GP4A.tex` (= [L:]).
- tp2 = 2006.14548v4 (latest v4): `maintext.tex` [M:], `netsortFormal.tex` [F:], `examples.tex` [E:].
- tp2b = 2105.03703v1 (only version): `ICML_draft.tex` [T:].

Coverage: §9a of `docs/papers/tp1.md`, `tp2.md`, `tp2b.md` (master and PR #415 head `tp3b-cor-gp`, which adds tp2 #23,
tp2b #13 and rewrites tp1 #13, tp2b #7). `tests/references.py`: no entry for these papers. `docs/findings*.md`: no
entry calls them wrong (findings_log 4255 cites TP2 [F:395-402] only as a rank-condition remark). Lean claims on master
naming them wrong: none; PR #415 adds `quadratic_gate_covariance_index` (tp2 #23), `no_deterministic_ntk` (tp2b #13),
`independent_widths_no_output_limit` (tp2b #7). PRs #408 #411 #413 #414 #417 #419 #428 hold no errors about these papers.
`docs/formalization.md:1049-1107` repeats tp1 #12/#13, tp2 #22 (same verdicts as below).

Safety key: H = high, M = medium, X = do not mention.

| ID | Paper | Our claim | Source quote | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp1-9a-1 | tp1 1910.12478 v3 | MLP kernel box omits σ_b² at layer 1 | GP4A:1159 `h^{1i} := W^1 x^{i} + b^1`; :1302 `\KK_{ij} \gets \sigma_w^2 x^i{}^\trsp x^j /m` | genuine error (minor; box only) | no | M | The MLP kernel recipe initialises K = σ_w² xᵀx'/m, but the program it summarises has a first-layer bias, so the first step should read K = σ_w² xᵀx'/m + σ_b². |
| tp1-9a-2 | tp1 | LinComb sums to n not k | :290 `\sum_{i=1}^n a_i x^i` for `x^1,\ldots,x^k` | typo | no | X | — |
| tp1-9a-3 | tp1 | transformer list says W^{l2}, equations use W^{l1} | :3229 `base $W^{l2} h^l_i$`; :3212 `+ W^{l1} h^l_i` | typo | no | X | — |
| tp1-9a-4 | tp1 | `W^2: \Gtype(n)` used as matrix; `\G` undefined | :2793 `\Require $W^2: \Gtype(n)$`; :2794 `$v: \G(n)$` | typo | no | X | — |
| tp1-9a-5 | tp1 | missing mean in Gaussian | :3766 `\Gaus(\sigma_W^2/m)` | typo | no | X | — |
| tp1-9a-6 | tp1 | σ̊ for σ̊² | :4723 `= \mathring \sigma$` vs :4287 `\mathring \sigma^2 \defeq` | typo | no | X | — |
| tp1-9a-7 | tp1 | moment bound n^{2k-1} gives only n^{-1}, not summable | :4805 `\f {D n^{2k-1}} {n^{2k}} \cdot` … `\defeq \f D n U`; :3829 `\le c n^{-1-\rho}` | genuine error (proof step; theorem unaffected) | no | M | In the proof of the NETSOR Master Theorem, the 2k-th moment bound is stated as O(n⁻¹) for every k, which does not meet the summability the Borel–Cantelli lemma needs; counting only index tuples whose indices each appear at least twice gives O(n⁻ᵏ), which closes the argument for k ≥ 2. |
| tp1-9a-8 | tp1 | cites ∘⁺ theorem for a ⁺ corollary (our note: not an error) | :2756 | not an error (agree) | n/a | X | — |
| tp1-9a-9 | tp1 | "polynomially bounded" where "controlled" assumed | :4296 `Because $\phi$ is polynomially-bounded` | typo/loose wording | no | X | — |
| tp1-9a-10 | tp1 | b ∈ ℝⁿ for ℝᵐ; `Eh`; α clash; conditioning mean sign; Qᵀ vs Q⁺ | :3954 `b \in \R^n`; :3860 `\mu_1 - K_{12} K_{22}^+ (x_2 - \mu_2)`; :4015 `Q^\trsp]` vs :4019 `Q^+]` | typos | no | X | — |
| tp1-9a-11 | tp1 | var-dim A-term proof not redone | :3811 `Essentially the same proof … goes through` | ambiguity (unproved extension) | no | X | — |
| tp1-9a-12 | tp1 | NETSOR⁺ and self-param. Master Theorems false under rank stability (test 𝟏{x≠y}) | :2457-2461 `assm:asRankStab`; :2471-2474 "for any ψ … parameter-controlled"; :2448 step example | genuine error | no | **H** | The NETSOR⁺ Master Theorem allows discontinuous (parameter-controlled) test functions, and rank stability does not exclude programs such as g² = (1+m)g¹ with m → 0, where 𝟏{g¹ ≠ g²} averages to 1 but its limit is 0; restricting the tests to pseudo-Lipschitz functions gives a correct statement. |
| tp1-9a-13 | tp1 | var-dim a.s. claim "only requires the minimum dimension → ∞" false | :3772-3774 "as all dimensions … tend to infinity" + footnote "we do not require … convergent … ratio"; :3811; :4104 product space | genuine error under the product coupling (var-dim coupling never stated) | no | M | With independent draws along a schedule whose smallest width grows like log m, deviations at small widths recur infinitely often, so the variable-dimension NETSOR theorem holds almost surely only under a summability condition on the schedule (or a shared coupling), and in probability in general. |
| tp2-9a-1 | tp2 2006.14548 v4 | "covariance ‖dhᵀdh̄‖²/n" | M:241 `covariance $\|dh^{l+1\trsp} d \bar h^{l+1}\|^2/n^{l+1}$` | typo | no | X | — |
| tp2-9a-2 | tp2 | Σin(g,g′) with undefined g′ | F:185 `\Sigmain(g,g')`; F:327, F:603 condition `$g, g'$ are inputs` | typo | no | X | — |
| tp2-9a-3 | tp2 | missing mean | F:514 `\Gaus(\sigma_W^2/m)` | typo | no | X | — |
| tp2-9a-4 | tp2 | "input G-var W̄" for A-var | F:335 `for some input G-var $\bar W$` | typo | no | X | — |
| tp2-9a-5 | tp2 | Eφ(ζ) for Eφ(ζ)²; σ_{W²} for σ²_{W²} | E:475 `\phi(\zeta) = \f{\|x\|^2}{4m} + \f 3 4`; E:441 `\sigma_{W^2}\EV` | typo | no | X | — |
| tp2-9a-6 | tp2 | GRU backprop applies σ′ twice | E:112 `W_{r}^{\trsp}\left(\sigma'(\rho^{t})\odot d\rho^{t}\right)`; E:117 `d\rho^{t} =dr^{t}\odot\sigma'(\rho^{t})` | typo | no | X | — |
| tp2-9a-7 | tp2 | RNN D-recursion drops σ_W² | E:647 `D^{s^{t},\bar{s}^{r}} =D^{s^{t+1},\bar{s}^{r+1}}\EV\phi'\phi'`; E:648 `=\sigma_{W}^{-2}D^{s^{t-1},\bar{s}^{r-1}}` | genuine error (minor; σ_W = 1 case right) | no | M | In the general-variance RNN recursion, combining dg = φ′ ⊙ ds with ds = Wᵀdg gives D^{s^t} = σ_W² Eφ′φ′ D^{s^{t+1}}; the printed recursion omits σ_W², which matters only when σ_W ≠ 1. |
| tp2-9a-8 | tp2 | AvgPool RNN NTK: v-term and D source wrong | E:672 `D^{s^{T},\bar{s}^{r}}=D^{s^{t},\bar{s}^{\bar{T}}}=\sigma_{v}^{2},\quad\forall r,t`; E:685 `+C^{s^{T},\bar{s}^{T}}` | genuine error | no | M | For the average-pooled RNN output f = (1/T)Σ_t vᵀsᵗ/√n, the readout contributes (1/TT̄)Σ_{t,r} C^{sᵗ,s̄ʳ} to the NTK and every Dˢᵗ˒ˢ̄ʳ receives a direct σ_v²/(TT̄) term, rather than the last-state term and boundary values σ_v² printed. |
| tp2-9a-9 | tp2 | variance convention implicit | M:341, M:659 | not an error (convention) | n/a | X | — |
| tp2-9a-10 | tp2 | Σ′_ij = EZ^{x¹}Z^{x^B} | E:847 | typo | no | X | — |
| tp2-9a-11 | tp2 | missing parentheses; dz^L; aibi | E:1013, E:1098, E:1119 | typo | no | X | — |
| tp2-9a-12 | tp2 | missing 𝒩(0,·); repeated quantity | E:725, E:749, E:765 | typo | no | X | — |
| tp2-9a-13 | tp2 | σ ≥ 0 vs σ² > 0 | M:659 `\sigma_\omega, \sigma_b \ge 0`; F:195 `\sigma_W^2 > 0` | ambiguity (zero weights trivial) | no | X | — |
| tp2-9a-14 | tp2 | layernorm ε = 0 not justified | E:997 `Assume Layernorm $\epsilon=0$`; E:75 batchnorm footnote | our misreading (no error) | n/a | X | — |
| tp2-9a-15 | tp2 | l ∈ [2,L] vs sum from 1; C⁰ undefined | M:262, M:267, M:271 | notation nit | no | X | — |
| tp2-9a-16 | tp2 | NETSOR⊤ title on ⁺ theorem | F:451 | typo | no | X | — |
| tp2-9a-17 | tp2 | std(Z^z) for std(Z^y) | E:1083 `/std(Z^{y_{i}^{l}})` vs E:1098 `/std(Z^{z_{i}^{l}})` | typo | no | X | — |
| tp2-9a-18 | tp2 | missing bars | M:503 `Z^{du^{r+1}}`; M:199 `dh^{l\trsp}dh^{l}` | typo | no | X | — |
| tp2-9a-19 | tp2 | stray index i | E:1139-1140 `Corr(C^{y_{i}^{l}})` | typo | no | X | — |
| tp2-9a-20 | tp2 | attention 1/n scaling (note) | E:176 `q^{i\trsp}k^{j}/n` | not an error | n/a | X | — |
| tp2-9a-21 | tp2 | `defn:BPlike` wrong as written | F:160 "fixing all other G-vars"; F:162 "$z$ cannot depend on any of $v^1, \ldots, v^k$" | ambiguity | no | M | The BP-like conditions must be read with each vector viewed as a function of the program's input vectors: read literally at the level of named G-vars, condition 1 excludes ordinary backpropagation and condition 2 admits v, Wᵀv, W(Wᵀv), whose limit differs from the Master Theorem's formula. |
| tp2-9a-22 | tp2 | BP-like NETSOR⊤⁺ part 1 false for polynomially bounded ψ; remark calls parallel vectors independent | F:279 "for any polynomially bounded $\psi$"; F:397 "$\Ss = \{1, 1+1/n\}$ … which are linearly independent for any finite $n$" | genuine error | no | **H** | As in TP1, the NETSOR⊤⁺ Master Theorem fails for discontinuous polynomially bounded tests under rank stability (the remark's example {𝟏, (1+1/n)𝟏} consists of parallel vectors and satisfies the assumption); pseudo-Lipschitz tests give the correct statement. |
| tp2-PR415-1 (= 9a-23) | tp2 | warm-up gate covariance uses C^l, should be C^{l−1}+1 | M:254-257 `C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})` … `+1`; M:213-218 C^l from C^{l−1}+1 | typo (index) | no | X | — |
| tp2b-9a-1 | tp2b 2105.03703 v1 | "L_t continuous" but L_t′ used | T:596 `Suppose $\loss_t$ is continuous for all $t$.`; T:1082 "loss function whose derivative is continuous" | typo (hypothesis on wrong object) | no | M | The main theorem's hypothesis should be that each loss derivative ℒ_t′ is continuous (as the appendix says), since the dynamics are stated in terms of ℒ_t′. |
| tp2b-9a-2 | tp2b | sign flip in eqn:Zdeltatildeg | T:1329 `- \chi_t\sum`; T:1434 `+\chi_t\sum` | typo | no | X | — |
| tp2b-9a-3 | tp2b | extra −χ_t | T:1569 `&=-\chi_t\EV\big[Z^vZ^{\delta\tilde{x}_{t+1}}\big]` vs T:1502 `= \EV Z^v Z^{\delta\tilde{x}_{t+1}}` | typo | no | X | — |
| tp2b-9a-4 | tp2b | q≅q; backtick; duplicate; W(x+y) | T:1502, T:1528, T:1389, T:893, T:1309/1312, T:1039 | typo | no | X | — |
| tp2b-9a-5 | tp2b | Taylor sign | T:213 `f(\xi,w_0 - \delta w) - f(\xi;w_0) \approx \langle\nabla_wf(\xi,w_0),\delta w\rangle` | typo (w₀−δw should be w₀+δw) | no | X | — |
| tp2b-9a-5b | tp2b | doubled prefactor in 2-layer example; φ′(Z^{h_t}) for φ′(Z^{h̃_t}) | T:419; T:446; T:918 `- \EV\big[\phi'(Z^{h_t})Z^{W\delta \tilde{z}_{t+1}}Z^v\big]` | typo (informal section) | no | X | — |
| tp2b-9a-6 | tp2b | μ uses v not v̄; X⁺ shape | T:1170 `\mu = \frac{X^\top v}{n}`; T:1168 `X^+ = \frac{1}{n}X(\frac{X^\top X}{n})^{+}` | typo | no | X | — |
| tp2b-9a-7 (PR415) | tp2b | a.s. convergence of f_t false on independent widths | T:597 "$f_t(\xi)$ converges almost surely to a random variable"; T:1160 f "converges non-trivially to a GP" | ambiguity (coupling unstated) | no | X | — |
| tp2b-9a-8 | tp2b | γ/fanin multiplier | T:610 `the multipliers $\gamma/fanin$` | typo | no | X | — |
| tp2b-9a-9 | tp2b | trained biases not discussed | T:1132 "as well as biases are not trained" | ambiguity | no | X | — |
| tp2b-9a-10 | tp2b | normalisation of ⟨·,·⟩ unstated | T:691, T:704 | notation nit | no | X | — |
| tp2b-9a-11 | tp2b | index / stacking nits | T:1237, T:1280, T:1161, T:1355 | typo | no | X | — |
| tp2b-9a-12 | tp2b | cited TP2 theorem vs setup | T:577-579 | ambiguity | no | X | — |
| tp2b-PR415-13 | tp2b | NTK-at-init limit fails for a Lipschitz gate reading a Moment | T:578 "has a well-defined infinite-width limit"; T:582 "polynomially bounded derivatives"; T:583 footnote "any pseudo-Lipschitz function" | genuine error under the footnote / first-derivative reading (ambiguous hypothesis) | no | M | With scalar moments in the program, bounds on a nonlinearity's first derivative do not suffice for a deterministic infinite-width NTK, because the derivative used in backpropagation may oscillate in the moment; continuity of that derivative in its parameters is needed. |

#### Corrections to our files

- `docs/papers/tp2.md` 9a-14: the suspicion is unfounded. Layernorm's variance is an n-average with a positive limit,
  so 1/√θ is parameter-controlled at θ̊ > 0; the batchnorm footnote [E:74-76] concerns a fixed-B Jacobian singularity.
  It should say "not an error".
- `docs/papers/tp2.md` 9a-21: "VERIFIED (error) … wrong as written" overstates it. This is an ambiguity: the semantic
  reading (functions of the input G-vars) works, and the G-var reading fails both ways. Keep the witness, change the
  label.
- `docs/papers/tp2.md` 9a-2: at [F:327] and [F:603] the entry is already `\Sigmain(g, \bar g)`; only the condition says
  g′. Only [F:185] has `\Sigmain(g,g')`.
- `docs/papers/tp2.md` 9a-17: the anchor [E:1093] should be [E:1083]. 9a-19: [E:1141-1142] should be [E:1139-1140].
- `docs/papers/tp2b.md` 9a-5: this is one slip, not two cancelling ones. The argument should be w₀+δw, and [T:219]
  follows from [T:213] as printed.
- `docs/papers/tp2b.md` 9a-5b: the note misses two further slips. (i) The first term at [T:415-416] carries a spurious
  ξ_tᵀξ̃: the w-gradient has no ξ factor, and the appendix [T:918] has none. (ii) The second term at [T:918] has the
  wrong sign. δh̃ = Wδz̃ − …, so it should be +E[φ′(Z^{h̃_t})Z^{Wδz̃}Z^v]. With [T:925-927], the printed chain gives the
  u-contribution with a + sign.
- `docs/papers/tp2b.md` 9a-7 (PR #415 text "VERIFIED"): TP2b never names a cross-width space. The failure is on TP1's
  product space, which TP2b does not adopt, and the footnote [T:337-341] already flags conditioning on f₀. Label it
  ambiguity / unstated coupling, not a paper error.
- `docs/papers/tp1.md` 9a-13: the master text's "A_m ∼ 𝒩(0,1/⌊log m⌋)" leaves A_m undefined. Both versions should say
  the failure is under the product coupling over the schedule index. TP1 defines that space only for equal dimensions
  [L:4104] and leaves the variable-dimension coupling unstated.
- `docs/papers/tp1.md` 9a-12: should add that TP2 [F:397] shows the intended violating example {𝟏, (1+1/n)𝟏}. That
  example in fact satisfies the assumption, which strengthens the claim.
- `docs/papers/tp1.md` 9a-4: "`\G` … defined neither in the preamble nor in mymacros.sty" is accurate, but a loaded
  package may define it, since arXiv compiled the file. It is not worth citing.
- `docs/formalization.md:1095` says "P70's refutation for the test 𝟏{x ≠ y} is not formalised". It is now checked by
  hand here (top-3 #1), but it is still not formalised.

#### Top 3 most mentionable

**1. tp1-9a-12 / tp2-9a-22: Master Theorems with parameters fail for discontinuous tests under rank stability.**
TP1 `thm:Netsor+MasterTheorem` [L:2464-2476] and `thm:selfParamNetsorplusMasterTheorem` [L:2650-2660] assume rank
stability [L:2457-2461] and allow any parameter-controlled test ψ. A parameter-free bounded measurable ψ qualifies, and
[L:2445] even gives a step function as an example. TP2's BP-like NETSOR⊤⁺ theorem [F:270-294] allows "any polynomially
bounded ψ".

The program is: an input G-var, h¹ = 𝟏 (a constant Nonlin), g¹ = Ah¹, the moment m = (1/n)Σ_α g¹_α, h² = (1+m)𝟏
(Nonlin⁺ with φ(·;θ) = 1+θ, Lipschitz), and g² = Ah². For TP2, add an unused zero-mean readout v, so the BP-like
conditions hold vacuously.
- m ∼ 𝒩(0,σ_A²/n), so m → 0 a.s., and g² = (1+m)g¹ exactly.
- Rank stability holds: every subfamily of {h¹,h²} has rank 1 (unless m = −1, a null event), as does the limit Gram
  [[1,1],[1,1]].
- The formula gives Σ(g¹,g¹) = Σ(g²,g²) = Σ(g¹,g²) = σ_A², so Z^{g¹} = Z^{g²} and E𝟏{Z^{g¹} ≠ Z^{g²}} = 0.
- Empirically m ≠ 0 and every g¹_α ≠ 0 a.s., so (1/n)Σ𝟏{g¹_α ≠ g²_α} = 1 for every n.
- A deterministic θ = 1/n gives the same failure.

TP2 [F:397] offers {1, 1+1/n} as the rank-stability violator and calls the two vectors "linearly independent for any
finite n". They are parallel, so the assumption as written does not exclude the intended example. The fix is to
restrict tests to pseudo-Lipschitz ψ (Lean `netsor_moment_master_*`) or to require continuity on the limit's support.
The engine does not depend on this. Mention it with care: the gap needs a test that is discontinuous exactly on a
degenerate limit.

**2. tp1-9a-7: the A-term moment bound in the NETSOR Master Theorem proof.** At [L:4790-4811], E[𝖠^{2k}|ℬ] is bounded
by D n^{2k-1}/n^{2k} · U with U an average, which is D U/n for every k. Lemma `momentBoundASConvergence` [L:3827-3829]
needs E X_n^{2p} ≤ c n^{-1-ρ}. With n^{-1}, the Markov–Borel–Cantelli step sums a harmonic series, and "for large enough
q" [L:4890] cannot help, because the n-exponent is free of k.

The surviving terms are index tuples (α₁..α_{2k}) in which each index appears at least twice [L:4798-4801]. They have at
most k distinct indices, so there are O(n^k) of them. AM-GM bounds each by averages of 2k-th moments, so the sum is at
most C n^{k-1}Σ_α E X_α^{2k} = C n^k U, and E𝖠^{2k} ≤ C U n^{-k}, which is summable for k ≥ 2. The theorem stands and
the proof is repaired by one line. This is a proof slip, not a false theorem, so the safety is medium.

**3. tp2-9a-8: AvgPool RNN NTK [E:619-688].** The setup is f = (1/T)Σ_t vᵀsᵗ/√n [E:638-639] with
s^{t+1} = φ(Wsᵗ + Uξ^{t+1} + b).
- The scaled gradient is dsᵗ = √n ∂f/∂sᵗ = v/T + Wᵀdg^{t+1}. By gradient independence, cross terms between v and Wᵀdg
  vanish, so D^{sᵗ,s̄ʳ} = σ_v²/(TT̄) + (the recursion through dg) for every (t,r).
- The paper instead sets boundary values D^{s^T,s̄^r} = D^{s^t,s̄^{T̄}} = σ_v² "∀ r,t" [E:672] and uses the source-free
  recursion [E:647] elsewhere. This has the wrong scale (σ_v² instead of σ_v²/(TT̄)), and interior entries miss the
  direct term.
- ∇_v f = (1/T)Σ_t sᵗ/√n, so the readout's NTK contribution is (1/(TT̄))Σ_{t,r}C^{sᵗ,s̄ʳ}. [E:685] prints
  C^{s^T,s̄^T}, the last-state term.

This is a direct-differentiation check, not run numerically. It is a self-contained worked-example error in an
appendix, so the safety is medium.


<!-- part: tp_b -->
### Paper-error audit, cluster `tp_b` (TP3, TP4, TP4b)

Sources fetched (gzip tar, TeX, read only): TP3 arXiv 2009.10685v3, TP4 2011.14522v3, TP4b 2308.01814v2, under
`references/arxiv/<id>vN/x/`. The cited version is the latest for all three (abs pages list v1-v3, v1-v3, v1-v2), so
"Fixed in latest?" is "no" throughout. No published erratum found. File codes: TP3 `N` NetsorT2, `A` advancedNetsorT,
`G` Generalized_GP4A_NTK4A, `FP` FIPProof, `F` FreeIndependence, `MP3` MarchenkoPastur, `J` NNjacobian, `P` proofs,
`S` semicircleLaw, `R` RMTBackground, `X` extraTheorems; TP4 `T4` TP4.tex, `MP` mainproofs.tex; TP4b `T4b` TP4b.tex.
Record locations: master `docs/papers/{tp3,tp4,tp4b}.md` §9a; PR branches `tp3b-cor-rmt` (#411), `tp3b-cls-exp` (#408),
`tp3b-cls-an` (#419), `tp3b-dich-pr` (#417), `tp3b-dich-exec` (#428), `tp3b-g10ng` (#413), `tp3b-mu` (#414).
`tests/references.py` has no TP3/TP4/TP4b entry; `docs/findings*.md` has one (NoRS, = tp3-9a-15); no master Lean
claim names one of these papers as wrong. #415 concerns TP1/TP2/TP2b only (out of cluster). #419 claims no TP4 error
(it withdrew its §9a-20 boundary "correction"); nothing to audit there.

Classes: GE genuine error, TY typo/notation slip, DA differing assumption/convention, AM ambiguity, MR our misreading.

#### Table

| ID | Paper (versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp3-9a-1 | TP3 (v3) | input-layer variance printed /d, /n, /m (tp3.md 9a-1) | N:60 `\Gaus(0, \|\xi\|^2/d)`; N:71 `\Gaus(0, \|\xi\|^2/n)`; N:63 `\xi_i^\trsp \xi_j / m` | TY | no | do not mention | Example 2 writes the first-layer variance as ‖ξ‖²/n and ‖ξ‖²/m where ‖ξ‖²/d is meant. |
| tp3-9a-2 | TP3 (v3) | `W(x+y)` for `W(y+z)` | N:218 `\partial Z^x/\partial \Zhat^{W(x+y)} = 0` | TY | no | do not mention | A remark writes W(x+y) for W(y+z). |
| tp3-9a-3 | TP3 (v3) | NETSOR⊤⁺ theorems say "Fix a NETSOR⊤ program"; φ^x for φ^c | A:145, A:367, A:384 `Fix a \netsort{} program`; A:142 `\varphi^{x}(...;\bigtheta^{c})` | TY | no | do not mention | Three NETSOR⊤⁺ theorem statements say NETSOR⊤. |
| tp3-9a-4 | TP3 (v3) | GIA example: "=1" vs "=2" | G:50 `\EV dx_{\alpha}^{1}=2\EV x_{\alpha}^{1}=1`; G:41 `x^{1}=W^{1}\xi+1`, ξ=0; G:56 mean 2 | TY | no | do not mention | With x¹ = 1 the stated expectation is 2, as the paper's own computation finds. |
| tp3-9a-5 | TP3 (v3) | `g^2=W^T g^2` | FP:230-231 `g^{2} =W^{\trsp}g^{2}`, `g^{3} =W^{\trsp}g^{3}` | TY | no | do not mention | Indices should be g²=Wᵀg¹, g³=Wᵀg². |
| tp3-9a-6 | TP3 (v3) | spurious middle term; "by something?"; missing 1/n | FP:277 `\EV Z^{v^{i}}R =\EV Z^{v^{i-1}}=\EV ...`; FP:267 `by something?`; FP:257 `v^{\trsp}v^{t}\asto` | TY | no | do not mention | Draft remnants in the FIP proof. |
| tp3-9a-7 (+PR411) | TP3 (v3) | MP moments divided by n, must be m | MP3:27 `\frac{1}{n}\tr\left(AA^{\trsp}\right)^{k}\to\EV_{\lambda\sim\mump}\lambda^{k}`; MP3:13 A∈R^{m×n}, N(0,1/n); MP3:62 first moment `=1` | TY | no | medium | The moment method for the m×m Wishart matrix AAᵀ needs (1/m)tr; with the printed (1/n) the first moment is m/n, not 1. |
| tp3-9a-8 | TP3 (v3) | α undefined, = ρ | MP3:153 `\alpha^{k}(1+\alpha)^{r-1-2k}` after MP3:149 `(1+\rho+\lambda\sqrt{\rho})^{r-1}` | TY | no | do not mention | Expanding MP3:149 gives α = ρ. |
| tp3-9a-9 (+PR411) | TP3 (v3) | Jacobian theorem drops a square | J:79 `\mu_{\phi'(Z^{h^{1}})}\boxtimes\cdots`; J:81 `the distribution of the random variable $\phi'(Z^{h^{l}})$`; J:52 `\Spec{(D^{1})^{2}}` | GE | no | high | Since JᵀJ contains each gate D^l twice, the limit spectrum involves the law of φ′(Z)², not φ′(Z); the two coincide for ReLU but not, e.g., for tanh or φ(z)=2z. |
| tp3-9a-10 | TP3 (v3) | undefined Y; duplicate label | P:245 `P^{+\trsp} P^\trsp YQ^+`; P:572, P:772 same `\label{lemma:projectionCorrelation}` | TY | no | do not mention | Y should be the conditioning value Z. |
| tp3-9a-11 | TP3 (v3) | small typos | S:144 `Z^{Z^t}`; R:36 `\int x^n`; R:22 `\tr A^{r}\to`; J:86 `h^L-1`; X:40 `\phi(...) \le C(...)` | TY | no | do not mention | Minor typos. |
| tp3-9a-12 | TP3 (v3) | NoRS case 2: rescales h⁰ not ĥ⁰ | P:3932 `h^{1}\defeq h^{0}/\frac{\|\hat{h}^{0}\|^{2}}{n}` and `g=...=A(\frac{\|\hat{h}^{0}\|^{2}}{n}h^{1}+\Pi h^{0}+\Delta h)` | TY | no | do not mention | The identity requires h¹ ∝ ĥ⁰; as printed it double-counts Πh⁰. |
| tp3-9a-13 | TP3 (v3) | norm should use √c | same line; IH `Orthogonal` needs ‖v‖=√n (P:3926) | TY (suspected, correct) | no | do not mention | Keeping the √n normalisation needs ĥ⁰/(‖ĥ⁰‖/√n). |
| tp3-9a-14 | TP3 (v3) | quantifier ambiguity | FP:66 `If $\EV Z^{v}Z^{x}=\EV Z^{v}\hat{Z}^{y}=0$ for every $x,y\in\pi_{1}$ with $y=Wx$ or ...` | AM | no | do not mention | Presentation only. |
| tp3-9a-12b | TP3 (v3) | VarDim ZMatMul /n vs setup /m | A:328 `W_{\alpha\beta}\sim\Gaus(0,\sigma_{W}^{2}/n)`; A:314 `\Gaus(0,\sigma_{W}^{2}/m)` | TY | no | do not mention | Variance normaliser inconsistent between setup and rule. |
| tp3-9a-15 = tp3-find-1 | TP3 (v3) | NoRS proof gap: lemma asserted, not proved (tp3.md 9a-15; findings_log 2026-10-31) | P:3949 `$A\Delta h$ has vanishing moments.`; proof P:3952-3959: coefficient `\sigma_{A}^{2}\EV\partial Z^{\Delta h}/\partial Z^{\bar{v}^{j}}<\infty` | AM (proof gap) | no | do not mention | The lemma has a four-line proof sketch whose conditioning on the vanishing set is not justified; the theorem is believed true. |
| tp3-9a-16 | TP3 (v3) | PC / PL NETSOR⊤⁺ Master Thm part (1) false with discontinuous bounded ψ | A:76-81 `any polynomially-bounded $\psi$ ... \asto\EV\psi(Z^{h^{1}},...)`; A:150-153 ψ parameter-controlled | GE | no | medium | With scalars, a G-var can differ from another by a vanishing factor (1+θ), so a bounded discontinuous test such as 1{x≠y} averages to 1 while its limit is 0; the theorem needs continuous (e.g. pseudo-Lipschitz) tests, as TP4 Thm 7.4 states. |
| tp3-PR411-17 | TP3 (v3) | independent diagonal groups are not asymptotically free | J:67-69 `for any mutually independent partition ... the random diagonal matrix collections ... are asymptotically free.` | GE | no | high | Diagonal matrices commute, so independent non-constant diagonal groups are classically independent (joint moments factor), never free; only the weights' freeness from the diagonals holds. |
| tp3-PR411-18 | TP3 (v3) | gate at a zero-variance atom | J:75-76 `$\phi'$ is a function that agrees with this derivative almost everywhere` | AM | no | do not mention | When a preactivation is exactly 0 (e.g. ξ=0) the theorem depends on the chosen representative φ′(0). |
| tp3-PR411-19 | TP3 (v3) | identity φ recovers MP only at L=2 | J:85 `When $\phi$ is identity, \cref{thm:JacSVMLP} just recovers the Marchenko-Pastur Law.` | AM (imprecision) | no | do not mention | For L≥3 the identity case gives MP^{⊠(L−1)}, a free-product law, not a single MP law. |
| tp4-9a-1 (+PR408) | TP4 (v3) | single-layer reading of `stmt:SGDsymmetry` false | T4:664 `$f_t(\xi)$ stays fixed ... if we set $a_{l}\gets a_{l}+\theta,\ b_{l}\gets b_{l}-\theta,\ c\gets c-2\theta$.` | AM | no | do not mention | With one global c, the shift is an identity only when applied to every layer at once, which is how the paper uses it (T4:500). |
| tp4-9a-2 | TP4 (v3) | output bias b=0 vs "b_W always 1/2" | T4:1927 `$a_{b^{L+1}} = b_{b^{L+1}} = 0$`; T4:1932 `$b_W$ is always $1/2$`; T4:1935 `output bias, then $a_W$ should be 0` | TY (internal inconsistency) | no | do not mention | The two descriptions of the output bias differ only in its initial scale (Θ(1) vs Θ(n^-1/2)). |
| tp4-9a-3 | TP4 (v3) | σ-gelu limits "converge to 0" false for three of five | MP:978-981 `\EV(\phi^{2})''(Z),\EV(\phi^{2})''(Z)\phi'(Z)^{2},...,\EV\phi''(Z)^{2}>0, and they converge to $0$ as $\sigma\to0$` | GE (lemma; theorem conclusion survives) | no | medium | As σ→0, E(φ²)″ and E(φ²)″φ′² tend to 1 and Eφ″² diverges like 1/σ (re-derived analytically and by quadrature); the signs used later are right. |
| tp4-9a-4 | TP4 (v3) | missing factor 3 | MP:1019 `\partial_{\eta}^{3}\mathring{f}_{1}(\xi_{0})=-\left(...\right)` | TY | no | do not mention | ∂³_η[ηg(η)] at 0 is 3g″(0); the sign argument is unaffected. |
| tp4-9a-5 | TP4 (v3) | sign typo in dx | T4:1196 `\widetilde{W}d\bar{h}_{1}-\Delta W_1^\trsp d\bar{h}_{1}`; T4:1133 `(\widetilde{W}+\Delta W_t^{\trsp})` | TY | no | do not mention | Intermediate minus should be plus; final expression correct. |
| tp4-9a-6 | TP4 (v3) | Word2Vec loss cases swapped vs update | T4:1760-1761 `\log(1-\sigma(...)) & \tau=i`; T4:2214 update `+\frac{\eta}{\|J\|}\Phi^{\hat{\tau}}(1-\sigma(...)) & \tau=i` | TY | no | do not mention | The printed update is ascent on log σ for the positive target, the standard Word2Vec objective. |
| tp4-9a-7 | TP4 (v3) | test set D vs D′ | T4:1659 `accuracy of $\theta'$ on the test set $\mathcal D$` | TY | no | do not mention | Typo. |
| tp4-9a-8 | TP4 (v3) | "<0" for "→0" | MP:723 `n^{-r}\cdot n\theta_{L+1}<0$ since $r>0$` | TY | no | do not mention | Typo. |
| tp4-9a-9 | TP4 (v3) | h for dh | MP:357 `\frac{1}{n}h_{t-1}^{l}x_{t-1}^{l-1\trsp}`; MP:361 | TY | no | do not mention | Typo. |
| tp4-9a-10 | TP4 (v3) | Z^{V_0} vs Z^{nV_0} | T4:1361, 1365 `Z^{V_0}`; T4:1089, 1261 `Z^{nV_0}` | TY | no | do not mention | Notation slip. |
| tp4-9a-11 | TP4 (v3) | undefined m | MP:661 `\phi'(Z^{h_{0}^{m+1}(\xi)})` in Σ^{0l} | TY | no | do not mention | m should be 0. |
| tp4-9a-12 | TP4 (v3) | `f̊_t → 0` contradicts δf̊_t≠0 | MP:781 `$\mathring f_t(\xi) \asto 0$ and $\del\mathring{f}_{t}(\xi)=-\eta\mathring{\chi}_{t-1}\Sigma^{LL}$` | TY | no | do not mention | Presumably f₀ → 0 is meant. |
| tp4-9a-13 | TP4 (v3) | γ^l for γ^{l−1} | MP:884-885 matrix entry `\partial_{\eta}\gamma^{l}(\eta)` | TY | no | do not mention | Typo. |
| tp4-9a-14 | TP4 (v3) | proofs under extra simplifying assumptions | MP:296 `For clarity of the proof, we will assume $a_{L+1}+b_{L+1}\le2a_{L+1}+c$ ... can be dealt with similarly`; MP:408 `assume $a_{L+1}+b_{L+1}>1/2$`; MP:305 `d=1` | AM (proof by "similarly") | no | do not mention | Stated proof simplifications; #419's Lean proof finds Thm 3.3 true as printed. |
| tp4-9a-15 | TP4 (v3) | SP c=0 in intro vs c=1 in Table | T4:296 `$c=0$. However, we shall see that $c$ is too small`; Table T4:642 `SP (w/ LR $\f 1 n$)` | DA | no | do not mention | The intro gives default SP; the table gives SP at its largest stable rate. Not an error. |
| tp4-9a-16 | TP4 (v3) | UP_r b_l range unstated | T4:2536 `a_{L+1}=1/2;\quad b_{l}=1/2-r;\quad c=0` | AM | no | do not mention | Clearly all l∈[L+1]; trivial. |
| tp4-PR408-17 | TP4 (v3) | "unique" omits "modulo symmetry" | T4:1012 `$\mu$P is the unique stable abc-parametrization with this property.`; cf. T4:2524, 2532 `unique (modulo \cref{stmt:SGDsymmetry})` | TY (omitted qualifier) | no | do not mention | The sibling theorems state the modulo explicitly; it is implied here. |
| tp4-PR408-18 | TP4 (v3) | SP Table at L=1: r=3/2, not 1/2 | T4:646 SP `$r$ & ... & $\nicefrac 1 2$`; T4:681 `\min_{l=1}^{L}\left[2a_{l}+\ind(l=1)\right]` | AM (table valid for L≥2) | no | do not mention | The table's SP r = 1/2 holds for L≥2; at L=1 def:rMain gives 3/2. |
| tp4-PR408-19 | TP4 (v3) | nontrivial set lies on L+1 facets, not two | T4:2510 `the nontrivial parametrizations reside in two facets of the stable polyhedron.` | AM (loose, "Rough Sketch" section) | no | do not mention | The tight set a+b+r=1 is a union of L facets (one per hidden layer attaining the min in r) plus the update facet; two only at L=1 or on the uniform slice. |
| tp4b-9a-1 (+PR414,PR417) | TP4b (v2) | Lemma 3.1.5 false | T4b:3281-3291 `If $F,G$ preserve positivity and are nonnegative, then $\EV F(X)G(Y)>0$ for any nonzero random variables $X,Y$ with $\EV XY\ge0$.`; proof T4b:3296 `Obviously, $\EV XY\ge0$ implies there is nonzero probability that both $X$ and $Y$ ... are positive` | GE | no | high | The lemma fails already for X = Y = −1 (or centred examples), since EXY ≥ 0 does not force joint positivity; it holds for centred jointly Gaussian pairs, but the proof of Thm 3.1.3 applies it to non-Gaussian pairs, leaving a gap. |
| tp4b-9a-2 | TP4b (v2) | gelu violates Assumption 2.8.2 | T4b:1403 `$\phi$ and $\phi'$ are nonnegative`; T4b:1419 `satisfied by typical smooth versions of relu like gelu and its powers` | GE | no | high | GELU takes negative values (and has negative slope below ≈ −0.75), so the dichotomy theorems' assumption excludes it; softplus-type smooth ReLUs satisfy it. |
| tp4b-9a-3 | TP4b (v2) | SP+Adam at c=1 not stable by the paper's Thm 2.8.12 | T4b:627 `SP's largest stable learning rate is $\Theta(1/n)$, so ... ($c_l = 1$ for every $l$), SP is actually in the feature learning regime`; T4b:1540 `a_{L+1} + b_{L+1} + r \ge 1` | GE (internal inconsistency) | no | medium | With SP's b_{L+1}=1/2 and c=1, r=0 and a+b+r=1/2<1, so the paper's own stability theorem rejects it (W₀^{L+1}Δx^L grows like √n); stability needs c ≥ 3/2, which gives r>0. |
| tp4b-9a-4 (+PR417) | TP4b (v2) | UP_s "r_{L+1}=1" should be 0 | T4b:1748 `$r_l = s$ for all $l =1,\ldots,L$ and $r_{L+1}=1$` | TY | no | do not mention | Under Defn 2.8.5 μP and NTP both have r_{L+1}=0. |
| tp4b-9a-5 | TP4b (v2) | typos in Thm 3.1.3 proof (h̃ from x; dh^l; W^l; e_l reused) | T4b:3201 `\ket{\tilde{h}_{1}^{l}}\defeq\lim\ket{x_{1}^{l}}/\eta^{e_{l}}`; T4b:3207 `\Qketdbra{dh_{0}^{l}}{}{x_{0}^{l}}`, `\ket{W_{0}^{l}\tilde{x}_{1}^{l}}` | TY | no | do not mention | Index and symbol slips in a proof. |
| tp4b-9a-6 | TP4b (v2) | n^{a_L+b_L} for n^{a_{L+1}+b_{L+1}} | T4b:646 `n^{a_{L}+b_{L}}\nabla_{\hh_{t}^{l}}\ff_{t}` | TY | no | do not mention | Typo. |
| tp4b-9a-7 / -18 | TP4b (v2) | undefined l in ψ arity | T4b:1034 `\psi: \R^{\|\xx\|(r+1)+l} \to \R` | TY | no | do not mention | l is \|c\|. (Items 7 and 18 duplicate.) |
| tp4b-9a-8 | TP4b (v2) | xxᵀ vs xᵀx | T4b:1631 `\xx_{t}^{l}\xx_{t}^{l\trsp}/n-\xx_{0}^{l\trsp}\xx_{0}^{l}/n` | TY | no | do not mention | Typo. |
| tp4b-9a-9 | TP4b (v2) | proofs omitted | e.g. Remark 2.8.6, Thms 2.9.19/2.9.25 | AM (gap, not error) | no | do not mention | Not an error. |
| tp4b-9a-10 | TP4b (v2) | unbalanced bra-ket | T4b:832 | TY | no | do not mention | Presentation. |
| tp4b-9a-12 | TP4b (v2) | L−1 for l−1 | T4b:3397 `\braket{d\hh^{L-1}}{\del\hh_{t}^{L-1}}` | TY | no | do not mention | Typo. |
| tp4b-9a-13 | TP4b (v2) | `min r_l` for `min r_m` | T4b:1437 `r_{\le l} \defeq \min_{m=1}^l r_l` | TY | no | do not mention | Typo. |
| tp4b-9a-14 | TP4b (v2) | n^{-b_l} for n^{1-b_l} | T4b:2565 `(in fact, $\nu / n^{-b_l} \to 1$)` | TY | no | do not mention | Typo. |
| tp4b-9a-15 | TP4b (v2) | `∈R` for `∈R^d` | T4b:986 `\xxi^{\trsp}}\in\R` vs T4b:964 `\in\R^d` | TY | no | do not mention | Typo. |
| tp4b-9a-16 | TP4b (v2) | y_α ψ₀ for d^x y_α ψ₀ | T4b:1962 `d^{x\|y} \xx_\alpha := y_\alpha \ppsi_0(\xx_\alpha; \cc)` vs T4b:1928 | TY | no | do not mention | Typo. |
| tp4b-9a-17 | TP4b (v2) | faithfulness over l∈[L] vs L+1 used | T4b:1500 `for every $l \in [L]$`; T4b:1525 `d_{L+1}=a_{L+1}` | TY | no | do not mention | Range slip. |
| tp4b-PR417-19 | TP4b (v2) | faithfulness quantifier over routines implicit | T4b:1499-1500 `the input to $Q_{_{t}}^{l}$ is $\Theta(1)$` | AM | no | do not mention | A zero-loss routine gives zero gradients; the definition needs "for some routine". |
| tp4b-PR417-20 | TP4b (v2) | f₀ = O(1) a.s. fails for NTP | T4b:1484 `\ff_{0}=O(1)`; T4b:417-420 Θ/O hold `almost surely ... for sufficiently large $n$` | AM (definition vs coupling) | no | do not mention | A nondegenerate Gaussian f₀ is tight but not a.s. eventually bounded under independent (and, by the LIL, nested) width couplings; tightness is the intended notion. |
| tp4b-PR417-21 (+PR428) | TP4b (v2) | operator cannot depend on f_t alone across routines | T4b:1593 `there exists a function $\calK: \R^{\NN} \to \R^\NN$ ... such that for all training routines` | AM | no | do not mention | Read literally, one logit-only K must serve all losses, which even NTP fails; K must also see the error signal. |
| tp4b-PR417-22 (+PR428) | TP4b (v2) | resonant slopes can agree | T4b:3259-3262 `one can calculate \braket{\widehat{W}_{0}^{L+1}}{\tilde{x}_{1}^{L}} \ne \partial_\eta \braket{...}\|_{\eta=0}` | GE (proof step; theorem not refuted) | no | do not mention | The asserted slope inequality can fail (shifted softplus); the dichotomy still holds in that example, but the resonant case is unproved. |
| tp4b-PR417-23 | TP4b (v2) | NT-with-decay formula omits decay of f₀ | T4b:2387 `\mathring{\ff}_{t+1} - \mathring{\ff}_{0}&= -\eta \sum_{s=0}^t ...` | GE | no | medium | Decoupled weight decay shrinks the initial function too, so the left side should be measured against the decayed initial function, not f̊₀. |
| tp4b-PR417-24 | TP4b (v2) | update clipping uses min, never clips | T4b:2414 `$\nu \gets \min(\nu, \theta^l)$`; T4b:2411 update `\nu^{-1} Q`; T4b:2536, 2541 `\XX / \min(\theta_0, \|\XX\|)` | GE | no | high | Dividing the update by min(‖Q‖, θ) normalises small updates to unit norm and amplifies large ones to ‖Q‖/θ; clipping needs division by max(1, ‖Q‖/θ). |
| tp4b-PR417-25 | TP4b (v2) | decay missing at input layer; Q_t for Q_s | T4b:2369-2372 `\xxi^{\trsp}\xxi$ when $l=1` vs `(1-\lambda)^{s+t}` at T4b:2373; T4b:2389 `interpret the bar as $Q_t^l$` | TY | no | do not mention | Inconsistent decay factors and summand index. |
| tp4b-PR428-26 | TP4b (v2) | large-rate power ignores δ at inactive layers | T4b:3195-3197 `Let $e_{l}=s_{\sigma},$ where $\sigma=\sum_{\ell=1}^{l}\ind(r_{\ell}=0)$`; T4b:3214 `\relu^{\delta}(...) & \text{otherwise}` | GE (proof step) | no | do not mention | The proof's own recursion multiplies the power by δ at every layer above the first active one, so the exponent is Σ_{r_l=0} δ^{L−l+1}; this matters only for δ≠1 and leaves the non-resonant conclusion intact. |
| tp4b-PR413-27 | TP4b (v2) | Lemma 4.9.3 scope ambiguity | T4b:5486 `and any scalar $c$ of the program,`; T4b:5490 `\EV \left\|\partial^\PP c \right\|^p = O(n^{-p})` | AM | no | do not mention | Whether partials are taken with initial scalars fixed is unstated. |
| tp4b-PR414-28 | TP4b (v2) | scalar μ-update omits error contraction | T4b:2232 `\mathring c_{t+1} &= \mathring c_t - \eta \overline{\db \mathring c_t}` vs T4b:2229 `\overline{\ket{\db v_{t}} \cdot \mathring{\cchi}_{t}}` | TY (omitted factor) | no | do not mention | The scalar update should contract d c with the errors χ̊_t, as the vector update does. |
| tp4b-PR414-29 | TP4b (v2) | √v+ε does satisfy the smoothness assumption | T4b:480-481 `\cref{eqn:Qexample} is differentiable at $v = 0$, satisfying our smoothness assumption ... while the alternative is not.`; T4b:678 `$Q^l_t$ ... are pseudo-Lipschitz` | GE (minor) | no | medium | Assumption 2.3.2 asks only pseudo-Lipschitzness, which m/(√v+ε) with ε>0 has, so PyTorch-style Adam is covered too. |

Notes on quotes: tp3-9a-16's counterexample (re-derived): h¹=1, g¹=A1, θ=avg(g¹)→0, h²=(1+θ)1, g²=Ah²=(1+θ)g¹.
Rank stability holds (rank 1 = rank 1), Z^{g²}=Z^{g¹}, but g²_α≠g¹_α for all α a.s. since θ≠0 a.s.

#### Corrections to our files

- `docs/papers/tp4.md:420` (master) and the #408/#419 version of 9a-1: "VERIFIED (ambiguous/false as written)" /
  "VERIFIED (single-layer reading is false)" overstates. The paper derives the shift for one layer (T4:660-662), then
  applies it with the single global c to all layers (T4:500), and uses the c-free single-layer shift explicitly as an
  LR change (T4:283 footnote, T4:2507-2508). Should read: "AMBIGUITY: free index l; with a global c the identity holds
  only for the all-layer shift, which is how the paper uses it. Lean refutes only the literal single-layer reading."
- `tp4.md` 9a-17 (#408): fine as a record, but it is an omitted qualifier (T4:2524, 2532 state the modulo), not an
  error; do not cite as one.
- `tp4.md` 9a-18 (#408): add "the SP column is correct for L ≥ 2; it fails only at L = 1".
- `tp4.md` 9a-19 (#408): add that §G is titled "A Rough Sketch of the Geometry" (T4:2500), so "two facets" is loose
  wording, correct at L = 1 and on the uniform slice.
- `docs/papers/tp3.md:249` 9a-15 ("`lemma:ADeltah` is asserted, not proved"): it has a proof sketch at P:3952-3959.
  Should say "its four-line proof does not justify the coefficient limits when conditioning on the vanishing set".
- `tp4b.md` 9a-1: the counterexample is right but more involved than needed; X = Y = −1 (constants) already refutes the
  lemma. The repair holds for centred jointly Gaussian pairs (P(X>0,Y>0) = 1/4 + arcsin ρ/(2π)).
- `tp4b.md` 9a-20 (#417): "under the product coupling" understates it. By the law of the iterated logarithm the nested
  coupling (adding neurons) also gives limsup |f₀| = ∞ a.s. for NTP. The paper's a.s.-eventual O(1) is incompatible
  with a nondegenerate GP limit under both natural couplings, so tightness is the right reading.
- Anchor drift in `tp4b.md`: item 14 is T4b:2565 (not 2569), item 15 is T4b:986/988 (not 989-990), item 16 is
  T4b:1961-1962 (not 1957-1960), item 1's lemma statement is T4b:3280-3291.
- `tp3.md` (#411 branch) lists 9a-16 under a "NOTE:" heading without "VERIFIED". That is wrong the other way: the
  counterexample is valid (re-derived), so it is a genuine error in the theorem's ψ class, not just a note.
- PR #411 body calls 9a-7 a "normalisation typo" (right). #408's body says "9a-18 ... `def:rMain` gives 3/2 and 2"
  without the L = 1 caveat in its headline. The PR table states it.

#### Top 3 most mentionable

**1. TP3, Jacobian singular values (`thm:JacSVMLP`, J:79-81).** The derivation (J:48-56) writes Spec(JᵀJ) =
Spec((D¹)² W²ᵀ⋯W²) and peels off lim Spec((D¹)²) by freeness. Each gate D^l = Diag(φ′(h^l)) therefore enters squared.
The theorem then states the limit as μ_{φ′(Z^{h^1})} ⊠ ⋯ ⊠ MP^{⊠(L−1)}, and J:81 defines μ_{φ′(Z)} as "the
distribution of the random variable φ′(Z^{h^l})". Check at L = 2 with φ(z) = 2z: J = W²D¹ = 2W², so JᵀJ = 4W²ᵀW², whose
ESD tends to MP(1) dilated by 4. The printed formula gives δ₂ ⊠ MP(1), which is MP(1) dilated by 2. The two agree when
φ′ ∈ {0,1} a.s. (ReLU, the paper's example) and fail for tanh. Fix: replace μ_{φ′(Z)} by the law of φ′(Z)².

**2. TP4b, update clipping (§2.10, T4b:2411-2417, 2445, 2536-2542).** The update is −ηn^{−c}·ν^{−1}Q, with ν = ‖Q‖
for normalisation and "ν ← min(ν, θ^l)" for clipping. If ‖Q‖ ≤ θ, then ν = ‖Q‖ and the update has norm 1. If ‖Q‖ > θ,
then ν = θ and the norm is ‖Q‖/θ > 1. So large updates are enlarged rather than clipped, and small ones are normalised.
The same min appears in the prose after eqn:gradclipscale (T4b:2445) and in both tilde rules of the limit theorems
(`\XX/\min(\theta_0,|\XX|)`, T4b:2536, 2541). Clipping to norm θ needs ν = max(1, ‖Q‖/θ), i.e. output norm
min(‖Q‖, θ). The paper's width scaling θ^l = θ₀n^{e_l} is unaffected.

**3. TP4b, Lemma 3.1.5 (`lem:preserve_positivity`, T4b:3280-3299).** Claim: if F, G ≥ 0 preserve positivity, then
E F(X)G(Y) > 0 for any nonzero X, Y with E XY ≥ 0. Proof: "E XY ≥ 0 implies there is nonzero probability that both X and
Y ... are positive." Counterexample: X = Y = −1 and F = G = ReLU, so E XY = 1 but F(X)G(Y) ≡ 0. A centred
counterexample is three equiprobable atoms (4,−1), (−3,−3), (−1,4): E XY = 1/3 while ReLU(X)ReLU(Y) ≡ 0. The lemma is
true for centred jointly Gaussian (X, Y) with ρ ≥ 0, since P(X>0, Y>0) = 1/4 + arcsin ρ/(2π) > 0. Its two uses in the
proof of Thm 3.1.3 (T4b:3242, 3251) pair a Gaussian X with a Y built from updated (non-Gaussian) kets, so the
feature-learning half of the dynamical dichotomy has a gap as written. Runner-up, equally clean: TP3's free
independence corollary (J:67-69) says independent diagonal groups are "asymptotically free". Commuting diagonal
matrices with independent non-constant centred entries give (1/n)tr(D₁D₂D₁D₂) → E d₁² E d₂² > 0, where freeness
needs 0.


<!-- part: tp_c -->
### Paper-error audit: cluster tp_c

Papers: tp5 (2203.03466), tp6 (2310.02244), spectral (2310.17813), depthwise (2309.16620), dmft (2205.09653),
multihead_limits (2405.15712), infinite_depth_dynamics (2512.21075), products_random_matrices (2003.05437).
For every paper the cited version (`docs/papers/sources.txt`) is the latest on arXiv (checked 2026-11-24: v2, v5, v2, v2,
v3, v2, v3, v1). So "cited = latest" for every row, and no item is fixed in a later version or erratum. TeX fetched to
`references/arxiv/<id>vN/x/` (all tar.gz sources, none PDF-only). Every line number below was re-read in that TeX, and
all our anchors matched except tp5-9a-11.

Sources covered: §9a of the eight `docs/papers/*.md`; `tests/references.py` (only `KNOWN_DISAGREEMENTS` entries naming
these papers: the three `DEPTH_COHERENCE_CLAIMS` multiplier entries); `docs/findings.md` / `findings_log.md` (no entry says
one of these papers is wrong; the multihead finding of 2026-10-12 is already §9a-9); Lean claims (no claim or Proofs
docstring names one of these papers as wrong). PRs #408 #411 #413 #414 #415 #417 #419 #428: every paper error they list
concerns TP1-TP4/TP4b. None concerns tp5 or tp6, so there are no PR rows.

File abbreviations: TP5 = `TP5.tex`; TP6 = `main.tex`; spectral `nd`=apps/nondimensionalization, `warm`=sections/
warmup_and_extensions, `prel`=sections/preliminaries, `impl`=sections/implementation, `comp`=sections/comparisons,
`aexp`=apps/experiment, `tp`=apps/tp_proofs, `conv`=table/conversion; depthwise `L`=arxiv_version.tex; dmft
`D`=neurips_2022.tex; multihead `N`=neurips_2024.tex; IDD = infinite_depth_dynamics (`train`=4_training, `proofs`=6_proofs,
`prelim`=2_preliminaries, `init`=3_initialization, `exp`=7_add_experiments); PRM = products_of_random_matrices.tex.

#### Table

| ID | Paper (versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| tp5-9a-1 | TP5 2203.03466 v2 | partial-reparam optimum should be α*−(c²+…+cᵏ)√n (tp5.md:264) | TP5:1284 "$(\alpha^1)^* = \alpha^* - (c^1 + \ldots + c^k) \sqrt n$" | typo (index slip; conclusion unchanged) | no | medium | In App. B.1's toy example the shift of the partially reparametrized optimum should run over c², …, cᵏ only; the blow-up conclusion is unaffected. |
| tp5-9a-2 | TP5 v2 | text says B=1/fan_in after θ=1/√fan_in; should be 1/√fan_in (tp5.md:265) | TP5:2487 "Taking $\theta = 1/\sqrt{\fanin}$ … $B = 1/\fanin$" | typo/slip (B/θ = 1/√fan_in; Table 9 itself right) | no | medium | Applying Lemma J.1 with θ = 1/√fan_in to the output weights gives init std 1/√fan_in (variance 1/fan_in, as Table 9 lists); the worked text prints 1/fan_in. |
| tp5-9a-3 | TP5 v2 | N₁=117 should be N₂ (tp5.md:266) | TP5:1623 "$t_2= 16$ Billion … $N_1 = 117$" | typo | no | do not mention | Trivial subscript slip; the 0.07 cost figure checks out (0.065). |
| tp5-9a-4 | TP5 v2 | MLP walkthrough reuses σ_q, η_q, σ_k, η_k (tp5.md:267) | TP5:1183-1184 "$W^1 \sim \Gaus(0, \sigma_q^2/d_{model})$ … $\eta_{q}$" | notation slip | no | do not mention | n/a |
| tp5-9a-5 | TP5 v2 | ε∝1/fan_in "for all parameters" mis-sizes ε for input weights and biases (tp5.md:268) | TP5:1256 "scaled, for all parameters, like $1/\fanin^2$ … or like $1/\fanin$"; TP5:2513 "the gradient of $W$ has $\Theta(1/n)$-coordinates" | genuine error (input weights/biases); output part overstated by us | no | medium | TP5's ε rule gives a width-independent ε for input weights and biases, whose gradients are Θ(1/n), so a non-negligible ε would dominate their Adam update at large width; ε should scale like 1/n there (TP5 itself scopes its derivations to negligible ε). |
| tp5-9a-6 | TP5 v2 | Frobenius-normalised LR: output-weight parenthetical unsupported (tp5.md:269) | TP5:1233 "(for \cref{tab:MUP}, the output weight learning rate should be likewise scaled)" | genuine error by the paper's own heuristic (aside; arguable) | no | do not mention | n/a |
| tp5-9a-7 | TP5 v2 | input weights: "Adam learning rate Θ(n)" should be Θ(1) (tp5.md:270) | TP5:2512 "initialization variance of $\Theta(1)$ … and Adam learning rate $\Theta(n)$"; TP5:453 Adam LR 1 | genuine error (text slip; Table 3 right) | no | medium | App. J's derivation for input weights states an Adam LR of Θ(n); Adam's Θ(1)-per-unit-LR update gives Θ(1), as Table 3 lists. |
| tp5-9a-8 | TP5 v2 | fan_in×fan_out (main) vs fan_out×fan_in (App. B) (tp5.md:271) | TP5:411 "$W^1\in\mathbb{R}^{d_{in}\times n}$"; TP5:1161 "shapes are $\R^{\fanout \times \fanin}$" | convention, not error | no | do not mention | n/a |
| tp5-9a-9 | TP5 v2 | WD "not μTransferable" vs ImageNet transfer of γ (tp5.md:272) | TP5:257 "regularization (dropout, weight decay, etc)"; TP5:2140 grid for γ | ambiguity (caption defers to caveats) | no | do not mention | n/a |
| tp5-9a-10 | TP5 v2 | "μP Adam" undefined (tp5.md:273) | TP5:1227 "(but is incompatible with $\mu$P Adam)" | ambiguity | no | do not mention | n/a |
| tp5-9a-11 | TP5 v2 | proxy width=124 typo (tp5.md:274) | TP5:2233 (not 2237) "a proxy model with e.g.\ $width = 124$" | our misreading (arbitrary example, nothing contradicts it) | n/a | do not mention | n/a |
| tp5-9a-12 | TP5 v2 | best η at grid edge (tp5.md:275) | TP5:2139 "$z\in \{-5, -4, -3, ..., 4\}$"; TP5:2158 "32.768" | observation, not an error | n/a | do not mention | n/a |
| tp6-9a-1 | TP6 2310.02244 v5 | Adam first-order term should be Θ(η²L), not Θ(η²L⁻¹) (tp6.md:222) | TP6:261 "$\E A_l^2 = … \Theta(L^2)$"; TP6:265 "$= \Theta(\eta^2 L^{-1})$" | typo/slip (contradicts next line's η=Θ(L^{-1/2})) | no | medium | In TP6's linear warm-up, E[(η/√L·A)²] with E A² = Θ(L²) is Θ(η²L), which is what yields the stated η = Θ(L^{-1/2}). |
| tp6-9a-2 | TP6 v5 | log expansion: third term −(1/2L)ΣW², not +(1/L)ΣW² (tp6.md:223) | TP6:279 "$+ \frac{\sum_{l=1}^L (W^l_0)^2}{L}$"; TP6:282 "converge … to … $1$" | genuine error (heuristic section; conclusion unchanged) | no | medium | In the one-neuron log-expansion of x^L_1, the second-order Taylor term is −(1/2L)Σ(W^l_0)² → −1/2 (consistent with the log-normal limit), not +1. |
| tp6-9a-3 | TP6 v5 | SP labelled three ways (tp6.md:224) | TP6:941 "for standard parametrization, we have $\alpha=0,\gamma=1$"; TP6:923 Middle = "$\gamma=0$"; TP6:1995 Middle = "Standard Parametrization with $\gamma = 1$" | inconsistency (figure labels) | no | do not mention | n/a |
| tp6-9a-4 | TP6 v5 | sum over s starts at 1, should be 0 (tp6.md:225) | TP6:376/1301 "$\sum_{s=1}^{t-1}$" vs TP6:333 "$\sum_{s=0}^{t-1}$" | typo | no | do not mention | n/a |
| tp6-9a-5 | TP6 v5 | several index typos (tp6.md:226) | TP6:1657 "$h^l=W^l x^l$"; :1700 "$\sum_{m=1}^l (b^l+c^l)$"; :1832 "$x^{1} =U\xi$"; :1340 vs :1370 | typo | no | do not mention | n/a |
| tp6-9a-6 | TP6 v5 | Def. 7.5 mixes "exist" and "any" (tp6.md:227) | TP6:643 "there exist a training routine, and $t\ge1$, and any $\lambda > 0$" | ambiguity | no | do not mention | n/a |
| tp6-9a-7 | TP6 v5 | Table 1 SGD LR vs footnote (tp6.md:228) | TP6:131 "$\eta$"; TP6:170 "$L^{\alpha-\gamma}$ for SGD" | our misreading (they agree at α=γ=½; no error) | n/a | do not mention | n/a |
| tp6-9a-8 | TP6 v5 | depth range k∈{3..10} vs caption {1..10} (tp6.md:229) | TP6:943 "$k\in \{3,4\dots,10\}$"; TP6:923 "$k\in \{1,2,\dots,10\}$" | inconsistency (minor) | no | do not mention | n/a |
| tp6-9a-9 | TP6 v5 | Claims not proved for nonlinear nets (tp6.md:230) | TP6:596 "we state the results as ``claims'' … ``heuristic'' proofs" | acknowledged by the paper; not an error | n/a | do not mention | n/a |
| tp6-9a-10 | TP6 v5 | "unique" relative to the (α,γ) space (tp6.md:231) | TP6:692 "$\alpha = \gamma = 1/2$ is the unique parametrization that …" | ambiguity/scope | n/a | do not mention | n/a |
| tp6-9a-11 | TP6 v5 | Claim 7.3 first bullet redundant (tp6.md:232) | TP6:663-667 "Consider a stable and nontrivial … faithful at initialization iff $\alpha \geq 1/2$" | ambiguity (redundant, not false) | n/a | do not mention | n/a |
| tp6-ref-DEPTH_MUP | TP6 v5 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","DEPTH_MUP","multiplier")]` (references.py:453-462) | TP6:692 (α=γ=½ by feature diversity); TP6:709 layerwise linearisation for α∈[½,1) | differing assumption (desideratum) | n/a | do not mention | n/a |
| spectral-9a-1 | 2310.17813 v2 | natural spectral norm factor inverted: should be √(n/m) (spectral.md:154) | nd:130 "$\nnorm{\mA}_{\tilde{*}} \defeq \frac{\sqrt{m}}{\sqrt{n}} \norm{\mA}_*$"; nd:113 "$\frac{1}{\sqrt{m}} \norm{\vv}_2$" | genuine error | no | high | For A ∈ ℝ^{m×n} between RMS-normed spaces the induced norm is √(n/m)‖A‖_*, the reciprocal of App. E's printed factor; only √(n/m) makes Condition 1′ equivalent to Condition 1. |
| spectral-9a-2 | v2 | wrong claim ref (claim:update for claim:init) (spectral.md:155) | warm:155 "passing forward features … of the correct size (\cref{claim:update})" | typo (cross-ref) | no | do not mention | n/a |
| spectral-9a-3 | v2 | ‖Av‖_*; "large d"; conv caption; column count (spectral.md:156) | prel:39 "$\norm{\mA \vv}_* \le$"; prel:13 "for all sufficiently large $d$"; conv:20 "$n\times \width$" | typo; conv:20 part is our misreading (`\width`=n, macros.sty:189) | no | do not mention | n/a |
| spectral-9a-4 | v2 | "blow up if exceeded" not proved in the cited appendix (spectral.md:157) | warm:273-274 "if any … exceeds … training will blow up … See \cref{sec:formal_theory} for a proof" | ambiguity (proof pointer overstates) | no | do not mention | n/a |
| spectral-9a-5 | v2 | Thm 1 omits "faithful" (spectral.md:158) | tp:76 "unique stable abc-parametrization"; tp:256 "unique stable and faithful abcd"; tp:269 SGD reconciliation | ambiguity | no | do not mention | n/a |
| spectral-9a-6 | v2 | Adam LR scaling not stated (spectral.md:159) | warm:266 "all the above discussion holds for $\Delta \mW_\ell$ calculated from these optimizers"; impl:6 "(SGD) learning rate" | ambiguity (scope) | no | do not mention | n/a |
| spectral-9a-7 | v2 | Claim 1 not covering layer L (spectral.md:160) | warm:78 "which we will assume is the case for all but the final layer" | acknowledged; not an error | n/a | do not mention | n/a |
| spectral-9a-8 | v2 | experiment's μP first layer violates Param. 1 for d<n₀ (spectral.md:161) | aexp:41-45 "To implement \muP{} … $\sigma_1 = \sqrt{\frac{2}{\width_0}}$" | our misreading (experiment is TP5-style μP, labelled μP, not Parametrization 1) | n/a | do not mention | n/a |
| spectral-9a-9 | v2 | NTP η=1 "for middle layers" only for square (spectral.md:162) | comp:59 "which prescribes a learning rate of $\eta_\ell = 1$"; comp:22 (μP subsection) sets equal hidden widths | ambiguity (equal hidden widths implicit in the NTP paragraph) | n/a | do not mention | n/a |
| spectral-9a-10 | v2 | "intialization"; `\width` in labels (spectral.md:163) | warm:90 "Gaussian intialization"; aexp:31 `fig:forwar\width_backwar\width_sranks` | typo (labels are never rendered) | no | do not mention | n/a |
| depthwise-9a-1 | 2309.16620 v2 | (1+e⁻¹) should be (1−e⁻¹) in H₁(τ); y² dropped (depthwise.md:165) | L:1622 ODE with "$[e^{-\tau} + 1 - e^{-1}]$"; L:1626 "$(1+e^{-1})( \tau^2 e^{\tau} - …)$"; L:707 same | genuine error (integration slip, given the printed G₀) | no | medium | Integrating App. D's printed ODE gives the coefficient (1−e⁻¹), not (1+e⁻¹); with the G₀ that solves its own ODE (next row) the one-step kernel is e^τH(0)+2η₀²γ₀²y²e^{1+τ}(τ³/3+τ²/2). |
| depthwise-9a-2 | v2 | G₀ printed does not solve ∂τG₀=−G₀ (depthwise.md:166) | L:1591 "$\partial_\tau G_0(\tau) = - G_0(\tau)$"; L:1593 "$G_0(\tau) = e^{-\tau} + 1 - e^{-1}$"; L:1541 lazy ODE | genuine error | no | medium | In the deep-linear one-step example the backward kernel solving ∂τG₀ = −G₀, G₀(1) = 1 is e^{1−τ}; the printed e^{−τ}+1−e^{−1} does not, and the closed-form H₁ (eq. at L:707) inherits it. |
| depthwise-9a-3 | v2 | ∫₀^τ should be ∫_τ^1 in final g equation; g=g; C_h for C_g (depthwise.md:167) | L:1410 "$\eta_0 \gamma_0 \int_0^\tau d\tau'$"; L:1408 "$g(1,\x,t) +  \int_\tau^1$"; L:1314; L:1252 | typo | no | do not mention | n/a |
| depthwise-9a-4 | v2 | caption epoch 5 vs 9 (depthwise.md:168) | L:877 "(epoch $3$ and $5$)"; L:876 "Epoch 9" | typo | no | do not mention | n/a |
| depthwise-9a-5 | v2 | truncated sentence (depthwise.md:169) | L:843 "For ViTs, we use a patch size" | typo | no | do not mention | n/a |
| depthwise-9a-6 | v2 | cosmetic (depthwise.md:170) | L:1085 "$d\hat{\chi}^\ell … d\hat{\chi}^\ell$" ×4 | typo | no | do not mention | n/a |
| depthwise-9a-7 | v2 | W^{ℓ,K} vs W^{ℓ,0} indexing (depthwise.md:171) | L:1811 "$\W^{\ell,0} \phi(\h^\ell)$"; L:1819 "$\frac{d}{dt} \W^{\ell,K}$" | notation slip | no | do not mention | n/a |
| depthwise-9a-8 | v2 | Fig. 1 constant β=3 unstated (depthwise.md:172) | L:254 "we use $\beta_\ell = 3/\sqrt{L}$ here"; L:122 `..._beta_3.pdf` | ambiguity | no | do not mention | n/a |
| depthwise-9a-9 | v2 | A normalisation switch (depthwise.md:173) | L:1228 "$A^\ell … \leftarrow \frac{\sqrt L}{\eta_0 \gamma_0} \  A^\ell$" | ambiguity (the rescaling is stated) | no | do not mention | n/a |
| depthwise-9a-10 | v2 | α for momentum and depth (depthwise.md:174) | L:1897 "momentum parameter $\alpha$"; L:1948 "$L^{-\alpha}$" | notation | no | do not mention | n/a |
| depthwise-ref-BORDELON | v2 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","BORDELON","multiplier")]` (references.py:453-462) | L:453 $1/\sqrt{L}$ branches | differing assumption (desideratum) | n/a | do not mention | n/a |
| dmft-9a-1 | 2205.09653 v3 | discrete-time A,B with u↔r swapped (dmft.md:190) | D:1708 "$\frac{\partial \phi(h^\ell_\mu(t))}{\partial u^\ell_{\alpha}(s)}$"; D:1085 "$\frac{\delta \phi(h^\ell_\mu(t))}{\delta r^\ell_\alpha(s)}$" | typo | no | do not mention | n/a |
| dmft-9a-2 | v3 | "c=2a_ℓ−1" should be c=1−2a_ℓ (dmft.md:191) | D:1738 "$N^{1-c - 2 a_\ell} = \mathcal{O}_N(1)$"; D:1742 "$c = 2a_\ell-1$"; D:1779 "$c + 2a_\ell = 1$" | typo (sign) | no | do not mention | n/a |
| dmft-9a-3 | v3 | NTK "∼ L H⁰" vs (L+1) (dmft.md:192) | D:1842 "$\K^{NTK} \sim L \H^0$"; D:448 "$(L+1) K_{\mu\nu}^x$" | not an error (asymptotic ∼) | n/a | do not mention | n/a |
| dmft-9a-4 | v3 | G^ℓ perturbation indices (dmft.md:193) | D:1857 "$K^x_{\mu\alpha} [\int … \Delta_\alpha(t')][\int … \Delta_\alpha(s')]$" | typo | no | do not mention | n/a |
| dmft-9a-5 | v3 | CNN code applies one fewer hidden conv (dmft.md:194) | D:737 "for l in range(L-1)"; D:748 "for i in range(1,L-1):" | genuine error in the code listing (off by one) | no | do not mention | n/a |
| dmft-9a-6 | v3 | cosmetic (dmft.md:195) | D:1696 "$\frac{\phi(h^L_{\mu}(t))}{\partial r^L_\alpha(s)}$"; D:1650 stray $dt''$ | typo; D:1161/1163 part not an error (explicit redefinition) | no | do not mention | n/a |
| idd-9a-1 | 2512.21075 v3 | main-text NFD boundary uses Σ₀=E[φφ]; should be ⟨x,x′⟩/d (infinite_depth_dynamics.md:137) | train:261-262 "$\mathring\chi^{(i)} \Sigma_0^{(i,k)} G_0^{(i)}$"; prelim:14-15 "$\vh_0 = \frac{1}{\sqrt{d}} \, \mU \vx$"; proofs:2732 "$\frac{\langle x^{(i)},x^{(k)}\rangle}{d}$" | genuine error (main text; appendix right) | no | high | Because h₀ = Ux/√d is not passed through φ, the input-layer kernel in the NFD boundary condition for H₀ is ⟨x⁽ⁱ⁾,x⁽ᵏ⁾⟩/d (as in the appendix), not E[φ(H₀⁽ⁱ⁾)φ(H₀⁽ᵏ⁾)] as in the main-text definition. |
| idd-9a-2 | v3 | c₂√L vs c₂√(TL) (…md:138) | prelim:45 "$c_2\sqrt{L}$"; proofs:71 "$c_2 \sqrt{TL}$" | typo | no | do not mention | n/a |
| idd-9a-3 | v3 | ‖g‖²/N, indices, "\ ell", arepsilon (…md:139) | proofs:151 "$\frac{\|g_{\ell}\|^2}{N}$"; abs:2 "$t_\ell = \ ell/L$"; proofs:3197 "$arepsilon>0$" | typo | no | do not mention | n/a |
| idd-9a-4 | v3 | GIA prop assumes φ′ Lipschitz, proof uses φ′,φ″ bounded (…md:140) | init:118 "Suppose $\phi'$ is Lipschitz continuous"; proofs:755 "Assume $\phi'$ and $\phi''$ are bounded" | gap (hypothesis mismatch; statement not shown false) | no | do not mention | n/a |
| idd-9a-5 | v3 | assumption excludes ReLU used in experiments (…md:141) | train:319 "$\phi'$ … Lipschitz continuous"; exp:25 "width-128 ReLU ResNets" | ambiguity; we overstate (ReLU only in the pre/post-act appendix experiment) | no | do not mention | n/a |
| idd-9a-6 | v3 | caption claims commutativity (…md:142) | init:23 "supporting the commutativity of the width and depth limits" | ambiguity (empirical wording) | no | do not mention | n/a |
| idd-9a-7 | v3 | coupling-rate corollary lacks standalone proof (…md:143) | train:385-390 "$\le C_K L^{-2}$" | gap | no | do not mention | n/a |
| idd-9a-8 | v3 | O(L⁻¹) is squared W₂ (…md:144) | train:374-377 "$W_2(…)^2 + … \le C L^{-1}$" | not an error (note) | n/a | do not mention | n/a |
| idd-9a-9 | v3 | χ̊ defined only in appendix (…md:145) | train:234 "$\mathring\chi^{(i)}$" | not an error (note) | n/a | do not mention | n/a |
| idd-ref-YAO_NFD | v3 | `KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS","YAO_NFD","multiplier")]` (references.py:453-462) | prelim:11 "$\frac{1}{\sqrt{L n}} \, \mW_{\ell}$" | differing assumption (desideratum) | n/a | do not mention | n/a |
| mhl-9a-1 | 2405.15712 v2 | two SGD first-layer factors disagree; labels swapped (multihead_limits.md:187) | N:247 "$L^{ \frac{1}{2} - \alpha_L}$"; N:1037 "$L^{- \frac{1}{2} - \alpha}$"; N:929 `(L/self.beta)**(-0.5 * (1.0-self.adam_scale))` | genuine error (appendix table; main table and code agree) | no | medium | The appendix SGD first-layer factor L^{−1/2−α} disagrees with the main-text L^{1/2−α_L}; the latter (L^{−1/2} at α_L = 1, as in the released code) is the one consistent with the bulk rate L^{2α_L−1}. |
| mhl-9a-2 | v2 | Adam δA should be Θ(L^{−1+α_L}) (…md:188) | N:1074 "$= \Theta(L^{-1+\alpha_L})$"; N:1094 "$\delta \mA^\ell_{\mh} = \Theta(L^{1-\alpha_L})$" | typo (sign of exponent) | no | do not mention | n/a |
| mhl-9a-3 | v2 | δq ∝ k not q (…md:189) | N:1068 "$\delta \bm q_{\mh}^\ell = … \bm q^{\ell}_{\mh} H^{\ell}$" | typo | no | do not mention | n/a |
| mhl-9a-4 | v2 | query prefactor lacks N^{1−α_A} (…md:190) | N:1703 "$\frac{\beta_0  \eta_0 \gamma_0}{L^{1-\alpha_L} }$" vs N:1699 | typo | no | do not mention | n/a |
| mhl-9a-5 | v2 | W_K,W_Q init retracted in appendix; code keeps stipulation (…md:191) | N:215 "have entries of size $\Theta(N^{1-\alpha_{\mA}})$"; N:1380 "as we originally stipulated" | acknowledged inconsistency (paper self-corrects; coincide at α_A=1) | no | do not mention | n/a |
| mhl-9a-6 | v2 | α_N undefined (…md:192) | N:1097 "$\alpha_{N} \in [\frac{1}{2},1]$" | typo | no | do not mention | n/a |
| mhl-9a-7 | v2 | cosmetic indexing (…md:193) | N:1728 "$g^{\ell}_{\ms}(\x,t) = g^{\ell}_{\ms}(\x,t) +$" | typo | no | do not mention | n/a |
| mhl-9a-8 | v2 | caption attributes to α_A=1, text to α_L=1 (…md:194) | N:405 "for $\alpha_{\mA} = 1$ due to suppression of Brownian motion"; N:381 "for $\alpha_L = 1$ this term disappears" | typo (caption) | no | do not mention | n/a |
| mhl-9a-9 | v2 | α_A=½ table vs gradient-stability (…md:196) | N:1113 "The choice $\alpha_{\mA}= \frac{1}{2}$ … enabling learning"; N:274 "any well defined $N \to \infty$ limit of SGD requires $\alpha_{\mA} = 1$" | acknowledged by the paper (heuristic table vs App. analysis); not an error | n/a | do not mention | n/a |
| prm-9a-1 | 2003.05437 v1 | ‖Z_i‖ should be ‖Z_{i−1}‖ (products_random_matrices.md:59) | PRM:1059 "$\triplenorm{ \mtx{Z}_i }_{p,q}$" | typo | no | do not mention | n/a |
| prm-9a-2 | v1 | σ_i² should be σ_k² in the sum (…md:61) | PRM:1155 "$\sum_{k=1}^{i-1} \cnst{C}_p  \sigma_i^2$" | typo | no | do not mention | n/a |
| prm-9a-3 | v1 | missing square on ‖Z_{i−1}‖ (…md:63) | PRM:1927 "$m_i^2 \triplenorm{ \mtx{Z}_{i-1} }_{p,q}$" | typo | no | do not mention | n/a |

Counts (73 rows):
- Genuine error, 10: tp5-9a-5, -6, -7; tp6-9a-2; spectral-9a-1; depthwise-9a-1, -2; dmft-9a-5; idd-9a-1; mhl-9a-1.
- Typo or notation slip, 33.
- Differing assumption or convention, 4: tp5-9a-8 and the three `DEPTH_COHERENCE_CLAIMS` refs.
- Ambiguity, gap or acknowledged by the paper, 19.
- Our misreading, 3: tp5-9a-11, tp6-9a-7, spectral-9a-8. The conv:20 clause of spectral-9a-3 is a fourth, partial one.
- Not an error (note), 4.

Safety:
- High, 2: spectral-9a-1, idd-9a-1.
- Medium, 9: tp5-9a-1, -2, -5, -7; tp6-9a-1, -2; depthwise-9a-1, -2; mhl-9a-1.
- Do not mention, 62.

No item is fixed in a later version, because every cited version is the latest.

#### Corrections to our files

- `docs/papers/tp5.md:268` (9a-5): drop "output weights … ε = 1/n (too small by n)" as a fault. An ε smaller than the
  gradient is the negligible-ε regime TP5 assumes, so it is harmless. The error is only input weights and biases (Θ(1) ε
  against Θ(1/n) gradients), in every table. Also add that TP5 scopes this paragraph ("All of our derivations here assume ε
  is negligible", TP5:1255).
- `docs/papers/tp5.md:274` (9a-11): the line is TP5:2233, not 2237, and "width = 124" is an arbitrary example with nothing
  contradicting it. Delete the item.
- `docs/papers/tp5.md:269` (9a-6): keep it as SUSPECTED but mark it an aside. The paper's parenthetical may intend Table 3's
  separate output LR; by its own heuristic no output scaling is needed in any of Tables 3, 8 or 9.
- `docs/papers/tp6.md:228` (9a-7): there is no inconsistency. Table 1 (SGD η, Adam η/√L) equals the footnote's L^{α−γ} /
  L^{−γ} at α = γ = ½. Delete it or mark it "checked, consistent".
- `docs/papers/tp6.md:230` (9a-9): say that the paper itself calls Claims 7.1-7.6 heuristic (TP6:596 "we state the results
  as ``claims'' … ``heuristic'' proofs"). It is an acknowledged scope, not a gap we found. Only the abstract's "identify a
  unique optimal parametrization" is unhedged.
- `docs/papers/spectral.md:156` (9a-3): "[conv:20] writes n×\width where it means n×n" is a misreading. `\width` is defined
  as `n` (macros.sty:189), so it renders as n × n. Remove that clause. The `\width` in labels (9a-10) is never rendered, so
  it is not a reader-visible typo.
- `docs/papers/spectral.md:161` (9a-8): the experiment is labelled μP, not "Parametrization 1". Its σ₁ = √(2/n₀) is TP5
  Table 3 μP with the input dimension treated as fixed. This is not a violation; at most the text could note that it
  differs from Parametrization 1 for d < n₀.
- `docs/papers/spectral.md:162` (9a-9): the μP comparison just above sets n₁ = … = n_{L−1} (comp:22). Under that setting
  η_ℓ = 1 for middle layers is right, so this is an implicit assumption, not an error. Downgrade it to an imprecision.
- `docs/papers/infinite_depth_dynamics.md:141` (9a-5): ReLU appears only in the appendix pre/post-activation experiment
  (exp:25) and in Prop. `prop:post-act`, which does not use `assmp:eigenvalue`. "the activation named for experiments"
  overstates it. Keep only "the activation in Figs. 1-3 is not stated".
- `docs/papers/multihead_limits.md:191,196` (9a-5, 9a-9): the paper flags both itself (N:1380 "as we originally
  stipulated"; N:274 and N:1380 "not visible from a simple heuristic analysis"). Reclassify both as acknowledged
  inconsistencies, not paper errors. 9a-5's "VERIFIED" should not read as "paper error".
- `docs/papers/dmft.md:195` (9a-6): D:1161 → D:1163 is an explicit, announced redefinition ("We redefine
  $\B^\ell \to …$"), not a slip. Drop that clause.
- `docs/papers/depthwise.md:165-166` (9a-1/2): state the fully corrected result. With the G₀ = e^{1−τ} that solves its own
  ODE, H₁(τ) = e^τH₁(0) + 2η₀²γ₀²y²e^{1+τ}(τ³/3 + τ²/2). The (1−e⁻¹) correction of item 1 is only conditional on the
  wrong G₀. Note that whether Fig. `fig:theory_verify` plots the printed formula cannot be checked from the TeX.

#### Top 3 most mentionable

**1. spectral-9a-1: natural spectral norm inverted** (high). App. E defines the dense natural ℓ²-norm as
‖v‖~₂ = ‖v‖₂/√m for v ∈ ℝ^m (nd:111-113), and the natural spectral norm as "the induced spectral norm" (nd:123-125). It then
prints, for A ∈ ℝ^{m×n} with dense input and output, ‖A‖~* = (√m/√n)‖A‖* (nd:128-130). The induced norm is
sup_v (‖Av‖₂/√m)/(‖v‖₂/√n) = √(n/m)·‖A‖*. Counterexample: m = 1, A = e₁ᵀ ∈ ℝ^{1×n}, v = e₁. Then ‖A‖* = 1, the induced
ratio is 1/(1/√n) = √n = √(n/m)‖A‖*, and the printed formula gives 1/√n. The paper's own simplification needs the corrected
factor. Condition 1′ (nd:150-159) asks ‖W_ℓ‖~* = Θ(1), which is meant to equal Condition 1, ‖W_ℓ‖* = Θ(√(n_ℓ/n_{ℓ−1}))
(intro:41). With m = n_ℓ and n = n_{ℓ−1}, √(n/m)·√(n_ℓ/n_{ℓ−1}) = 1, while the printed factor gives n_ℓ/n_{ℓ−1} ≠ Θ(1)
for rectangular layers. This is an isolated typo-level inversion in an appendix. The main-text Condition 1 and
Parametrization 1 are correct.

**2. idd-9a-1: wrong first-layer kernel in the main-text NFD boundary condition** (high). The model is
h₀ = Ux/√d, h_ℓ = h_{ℓ−1} + (Ln)^{−1/2}W_ℓφ(h_{ℓ−1}), f = vᵀh_L/n, with η = η_c n (prelim:8-15, 26). One SGD step on U gives
ΔU = −η χ ∂f/∂h₀ · xᵀ/√d. With ∂f/∂h₀ = g₀/n this is −η_c χ g₀xᵀ/√d, so Δh₀⁽ᵏ⁾ = ΔU x⁽ᵏ⁾/√d = −η_c χ g₀ ⟨x,x⁽ᵏ⁾⟩/d. The
coefficient is the input inner product, because h₀ involves no φ. The main-text Definition `def:nfd` boundary
(train:254-263) uses Σ₀^{(i,k)} := E[φ(H₀⁽ⁱ⁾)φ(H₀⁽ᵏ⁾)] (train:276-279). The appendix uses ⟨x⁽ⁱ⁾,x⁽ᵏ⁾⟩/d in the same place
(proofs:2442, 2501, 2732, 2910, 2963). So the appendix is right and the main-text definition, which a reader would
implement, is wrong. These are the same sizes of objects, so nothing fails to typecheck. The difference is material
whenever E[φ(H)φ(H′)] ≠ ⟨x,x′⟩/d, which holds for tanh as well as ReLU.

**3. tp5-9a-5: ε rule wrong for input weights and biases** (medium). TP5 (TP5:1255-1256): "All of our derivations here
assume ε is negligible … If it is set to a non-negligible number, then it needs to be scaled, for all parameters, like
1/fan_in² if it is added before the square root, or like 1/fan_in if it is added after." For input weights fan_in is
Θ(1) in width (TP5:2512, "since fan_in = Θ(1) here"), and so is it for biases (fan_in = 1, TP5:434). So the rule gives a
width-independent ε. The paper's own derivation gives these parameters gradients with Θ(1/n) coordinates (TP5:2513: "the
gradient of W has Θ(1/n)-coordinates"; biases "follow the same reasoning", TP5:2517). With ε ≫ |g|, Adam's update
g/(√v+ε) ≈ g/ε is Θ(1/n) per unit LR rather than Θ(1), so a non-negligible ε of fixed size makes the input layer stop
learning as n grows. A width-consistent ε must track the gradient size, Θ(1/n). The hidden-weight entry (ε ∝ 1/n) is
right. For output weights the rule gives 1/n against Θ(1) gradients under Table 3, which is harmless (negligible), and is
exactly right under Table 8's 1/fan_in multiplier. The mismatch for input weights and biases holds in Tables 3, 8 and 9
(in Table 9 the input gradient is n^{−1/2}). The rule is outside TP5's derivations by its own statement, and
Complete(d)P already reports a related embedding-ε correction. A footnote should present this as a refinement of an
explicitly heuristic rule. Runner-up: depthwise-9a-2 (G₀ = e^{−τ}+1−e^{−1} does not solve ∂τG₀ = −G₀, L:1591-1593).


<!-- part: opt_a -->
### Cluster opt_a: paper-error audit (LAMB, LARS, Adam-mini, Adafactor, AdEMAMix, MARS, Lion, Shampoo, SOAP)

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

#### Corrections to our files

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

#### Top 3 most mentionable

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


<!-- part: opt_b -->
### Cluster opt_b: paper-error source-quote audit

Papers and TeX checked (cited version = latest for all nine; arXiv abs pages list no later version):
adamuon 2507.11005v3, adamw_wd 2405.13698v3, normuon 2510.05491v1, muon_scalable 2502.16982v1, scion 2502.07529v2,
rotational_equilibrium 2305.17212v4, ngpt 2410.01131v2, modular_norm 2405.14813v1, anthology 2409.20325v2.
TeX extracted under `references/arxiv/<id>vN/x/` (all tar.gz sources). File names below are relative to that `x/`.
No Lean claim (`tensor_engine/claims`, `formal/TensorEngine/Proofs`) and no findings / findings_log entry says one of
these papers is wrong; the only non-§9a sources are the `tests/references.py` KNOWN_DISAGREEMENTS rows (all
differing assumptions). "dnm" = do not mention.

| ID | Paper (versions) | Our claim (where) | Source quote (file:line) | Class | Fixed in latest? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| adamuon-9a-1 | AdaMuon 2507.11005 v3 | App. B drops the sqrt in O/(V+eps) (adamuon.md:120) | sec/appendix.tex:38 `\mathbf{O}_t}\oslash({\mathbf{V}_t + \varepsilon\mathbf{1}})` vs sec/1.intro.tex:39 `\sqrt{\mathbf{V_t}}` | typo | no | dnm | Appendix B writes the normalisation without the square root used in Algorithm 1; the bias-cancellation argument holds either way. |
| adamuon-9a-2 | AdaMuon v3 | Linear-rate result claims O(eta^2) neighbourhood; bound is O(eta) (adamuon.md:121) | sec/appendix.tex:342 `\rho:=2\kappa\,\underline{\gamma}\,\mu\,\eta`; :344 `linear convergence} to an $\mathcal O(\eta^2)$ neighborhood`; :348 `+\ \frac{K}{\rho}\,\eta^2` | genuine error | no | high | In the optional linear-rate result, the residual K eta^2/rho with rho proportional to eta is O(eta), so the neighbourhood is O(eta), not the stated O(eta^2) (the PL-limsup result at :285 is O(eta^2)). |
| adamuon-9a-3 | AdaMuon v3 | Alignment assumption called "positive cosine" but unnormalised (adamuon.md:122) | sec/appendix.tex:108 `\langle G_t,\,\widehat O_t\rangle \ge \alpha\,\|G_t\|_F`; :112 `expresses a positive cosine` | typo/notation slip (terminology) | no | dnm | The alignment assumption is an unnormalised inner-product bound rather than a cosine bound. |
| adamuon-9a-4 | AdaMuon v3 | "more than 40%" vs "up to 40%" (adamuon.md:123) | sec/0.abstract.tex:6 `more than 40\%`; sec/6.conclusion.tex:5 `up to \textbf{40\%}`; sec/4.experiment.tex:71 `51.76\%` | ambiguity (headline wording) | no | dnm | The abstract and conclusion phrase the headline gain differently; the table's largest figures (lr 1e-3) exceed 40%. |
| adamuon-9a-5 | AdaMuon v3 | Bias "constant factor c" is step-dependent; exact only at eps=0 (adamuon.md:124) | sec/appendix.tex:46 `biased by a constant factor $c$` | ambiguity (approximation) | no | dnm | The bias argument treats 1-beta^t as a per-step uniform factor, exact for eps=0. |
| adamuon-9a-6 | AdaMuon v3 | 0<=V<=1 and \|O\|_F^2=r need exact full-rank polar factor (adamuon.md:125) | sec/appendix.tex:92 `\|O_t\|_2=1$ and $\|O_t\|_F^2=r`; :139 `O_t\odot O_t\in[0,1]` | ambiguity (idealisation) | no | dnm | The lemma assumes an exact polar factor; with rank < r the upper bound still holds. |
| adamuon-9a-7 | AdaMuon v3 | Constant-step bound scales as eta/eps, vacuous at eps=1e-8 (adamuon.md:126) | sec/appendix.tex:133 `c_{\mathrm{rms}}\sqrt{\frac{mn}{r}}\,\varepsilon`; :224 `\frac{K}{\alpha\,\underline{\gamma}}\,\eta` | ambiguity (weak bound, not an error) | no | dnm | The nonconvex rate's constant grows as 1/eps. |
| adamuon-9a-8 | AdaMuon v3 | Theorem f near-tautological; condition (4) redundant (adamuon.md:127) | sec/3.method.tex:58 `(Scale invariance) $f(cx)=f(x)$`; :61 `(Bounded range)` | ambiguity (taste) | no | dnm | Condition (1) alone fixes f up to sign-dependent constants. |
| adamuon-9a-9 | AdaMuon v3 | beta-sensitivity on one run, beta tied for both moments (adamuon.md:128) | sec/5.further.tex:88 `sensitivity to the first- and second-momentum coefficient $\beta$` | ambiguity (experimental design) | no | dnm | (none) |
| adamuon-9a-10 | AdaMuon v3 | W shape, Kimi gamma vs AdaMuon gamma, "line 8" (adamuon.md:129) | sec/1.intro.tex:30 `\mathbb{R}^{n\times m}`; sec/appendix.tex:25 `line 8` | notation slip | no | dnm | (none) |
| adamw_wd-9a-1 | Wang & Aitchison 2405.13698 v3 | Proof's AdamW has +eta*update, main text -eta (adamw_wd.md:113) | neurips_2024.tex:390 `- \eta_t \frac{\mh_t}`; :1227 `+ \eta_t \frac{\mh_t}` | typo (sign) | no | dnm | The appendix proof restates AdamW with the opposite sign; the scale argument is unaffected. |
| adamw_wd-9a-2 | v3 | v'_t line has c for c^2 and an extra c^2 (adamw_wd.md:114) | neurips_2024.tex:1268 `(1-\beta_2) c \g_t^2 = c^2\b{\beta_2 c^2 \v_{t-1}` | typo/algebra slip (conclusion right) | no | medium | In the scale-invariance proof the line for v'_t should read c^2(beta2 v_{t-1}+(1-beta2)g_t^2)=c^2 v_t; the stated conclusion is correct. |
| adamw_wd-9a-3 | v3 | beta1 for beta2 in v-hat' (adamw_wd.md:115) | neurips_2024.tex:1277 `\vh'_t &= \frac{1}{1-\beta_1^t} \v'_t`; :1226 `1-\beta_2^t` | typo | no | dnm | (none) |
| adamw_wd-9a-4 | v3 | eps dropped after cancelling c (adamw_wd.md:116) | neurips_2024.tex:1303 `{\sqrt{c^2 \vh_t} + c \epsilon}`; :1305 `\frac{\mh_t}{\sqrt{\vh_t}}` | typo | no | dnm | (none) |
| adamw_wd-9a-5 | v3 | Induction hypothesis at t should be t-1 (adamw_wd.md:117) | neurips_2024.tex:1249 `holds at timestep $t$`; :1246 `hold at timestep $t-1$` | typo | no | dnm | (none) |
| adamw_wd-9a-6 | v3 | Wrong equation reference for lambda ∝ s (adamw_wd.md:118) | neurips_2024.tex:893 `scale $\lambda \propto s$ (bottom row, Eq.~\ref{eq:tauiter_model_size})`; :870 `\lambda = s \; \lambdabase` (eq:improved_mup) | typo (cross-reference) | no | dnm | (none) |
| adamw_wd-9a-7 | v3 | Sweep ranges in text vs appendix differ (adamw_wd.md:119) | :688 `swept $\lambda$ from $10^{-3}$ to $10^3$` vs :1816 `(2.5 \times 10^{-6}) \times 2^i`, i<=15; :883 vs :1818; :896 vs :1821; :893 `$2^{-6}$ to $1$` vs :1828 | genuine inconsistency (experimental detail) | no | dnm | (none) |
| adamw_wd-9a-8 | v3 | "$o$" for 0 in caption (adamw_wd.md:120) | :1692 `from $10^{-3}$ to $o$` | typo | no | dnm | (none) |
| adamw_wd-9a-9 | v3 | 1/dataset-size rule needs fixed B and eta (adamw_wd.md:121) | :304 `scales with $1/\text{dataset size}$ under a fixed learning rate schedule`; :681 `\lambda &= 1/\b{\eta \tauiter} = 1/\b{\eta M \tauepoch}` | ambiguity (implicit fixed B) | no | dnm | (none) |
| adamw_wd-9a-10 | v3 | "Checked and correct" (adamw_wd.md:122) | n/a | no error claimed | n/a | dnm | (none) |
| normuon-9a-1 | NorMuon 2510.05491 v1 | "11.31% over Muon" is a percentage-point difference vs Adam's steps (normuon.md:107) | main.tex:117 `11.31\% improvement over Muon`; :430 `Muon & 10.43`; :432 `NorMuon & 21.74`; :423 `percentage reduction in training steps required to reach the same final loss achieved by Adam` | ambiguity (metric) | no | medium | The 11.31% figure is the difference of two step reductions measured against Adam (21.74 - 10.43 points); relative to Muon's own step count the reduction is about 12.6%. |
| normuon-9a-2 | v1 | eps, NS coefficients unstated; momentum form changes (normuon.md:108) | main.tex:275 `perturbation parameter $\varepsilon$`; :238 `\mu\, M_{t-1} + \nabla L`; :279 `\beta_1\mathbf{M}_{t-1} + (1-\beta_1)\mathbf{G}_t` | ambiguity (unspecified) | no | dnm | (none) |
| normuon-9a-3 | v1 | NorMuon reuses Muon's lr despite 0.2-RMS rescale (normuon.md:109) | main.tex:637 `adopt their optimized configurations except for $\beta_1$`; :639 `$3.6 \times 10^{-4}$`; :284 `0.2 \eta\sqrt{mn}` | ambiguity (tuning) | no | dnm | (none) |
| normuon-9a-4 | v1 | Depth-muP lr on width ∝ depth models (normuon.md:110; also references.py:550 NORMUON_LR) | main.tex:383 `inversely proportional to $\sqrt{d}$`; :379 `hidden dimension $\alpha d$` | differing assumption | no | dnm | (none) |
| normuon-9a-5 | v1 | sqrt(V)_t typesetting; index conventions (normuon.md:111) | main.tex:283 `\sqrt{\mathbf{V}}_t` | notation slip | no | dnm | (none) |
| normuon-9a-6 | v1 | m<=n remark is correct (normuon.md:112) | main.tex:314 | no error claimed | n/a | dnm | (none) |
| muon_scalable-9a-1 | Moonlight 2502.16982 v1 | "scale its learning rate" but only O_t scaled (muon_scalable.md:160) | 3-experiments.tex:17 `scale its learning rate by a factor of $0.2 \cdot \sqrt{\max(A, B)}$`; :19 `\eta_t (0.2\cdot\mathbf{O}_t\cdot\sqrt{\max(A,B)} + \lambda \mathbf{W}_{t-1})` | ambiguity (wording) | no | dnm | (none) |
| muon_scalable-9a-2 | v1 | "full-rank" must mean rank min(A,B) (muon_scalable.md:161) | 2-analysis.tex:56 `For a full-rank matrix parameter of shape $[A, B]$`; 6-appendix.tex:18 `full-rank, $r=m$` | our misreading (standard meaning; no error) | n/a | dnm | (none) |
| muon_scalable-9a-3 | v1 | Lemma is for exact UV^T, NS5 lands near 1 (muon_scalable.md:162) | 2-analysis.tex:21 `has a fixed point near 1`; :59 `typically close to the theoretical value` | ambiguity (idealisation, stated) | no | dnm | (none) |
| muon_scalable-9a-4 | v1 | Proof drops cross terms silently (muon_scalable.md:163) | 6-appendix.tex:12 `\sum_{k=1}^r U_{i,k}^2V_{k,j}^2` | proof gap (equality true after summing) | no | dnm | (none) |
| muon_scalable-9a-5 | v1 | N for NS steps and model size (muon_scalable.md:164) | 2-analysis.tex:86 `set $N = 5$`; 6-appendix.tex:47 `model size($N$)` | notation slip | no | dnm | (none) |
| muon_scalable-9a-6 | v1 | 2.72 vs three digits (muon_scalable.md:165) | 3-experiments.tex:38 `\textbf{2.72}` | typo (table) | no | dnm | (none) |
| scion-9a-1 | Scion 2502.07529 v2 | grad f(x)-grad f(x) in asm:Lip (scion.md:282) | Sections/Analysis.tex:4 `\|\nabla f(x) - \nabla f(x)\|_{\ast}` | typo | no | dnm | (none) |
| scion-9a-2 | v2 | RMS->inf <= (1/d_in)(1->inf) should be d_in (scion.md:283) | Sections/Method.tex:247 `\|A\|_{\RMS \rightarrow \infty} \leq \tfrac{1}{d_\mathrm{in}}\|A\|_{1 \rightarrow \infty}`; :210 `\|z\|_1 \leq \sqrt{d} \|z\|_2` | typo (text; tables correct) | no | medium | The text's bound between the RMS->inf and 1->inf operator norms should carry d_in rather than 1/d_in; the sign-update scaling in the paper's tables follows the corrected bound. |
| scion-9a-3 | v2 | inf->inf <= sqrt(d_in) RMS->inf is loose; table matches constant 1 (scion.md:284) | Sections/Method.tex:286 `\leq \sqrt{d_\mathrm{in}}\|\cdot\|_{\RMS \rightarrow \infty}`; SuppMethod.tex:92 `-\tfrac{\operatorname{row}_i(W_\ell)}{\sqrt{d_\mathrm{in}}\|\operatorname{row}_i(W_\ell)\|_2}` | ambiguity (valid loose bound, text/table mismatch) | no | dnm | (none) |
| scion-9a-4 | v2 | lmo missing minus sign in transfer section (scion.md:285) | SuppTransferSetup.tex:53 `\lmo\bigl(\nabla_{\mathbf{W}^{(1)}}\mathcal{L}\bigr) \;=\; \max\!\Bigl(1,` | typo | no | dnm | (none) |
| scion-9a-5 | v2 | h^(l-1) for h^(L-1) (scion.md:286) | SuppTransferSetup.tex:15 `\mathbf{W}^{(L)} \mathbf{h}^{(\ell-1)}` | typo | no | dnm | (none) |
| scion-9a-6 | v2 | \|z\|^2<inf for a random vector (scion.md:287) | SuppTransferSetup.tex:32 `$\|\mathbf{z}\|^2_2< \infty$` | notation slip | no | dnm | (none) |
| scion-9a-7 | v2 | W in R^{d_{l-1} x d_l} in transfer intro (scion.md:288) | Sections/Method.tex:293 `W_\ell \in \R^{d_{\ell-1} \times d_\ell}` | typo (shape label) | no | dnm | (none) |
| scion-9a-8 | v2 | L rho gamma/(2n) intermediate line (scion.md:289) | Sections/Analysis.tex:218 `\frac{L\rho\gamma}{2n}` vs :58, :235 `\frac{L\rho\gamma}{2}` | typo | no | dnm | (none) |
| scion-9a-9 | v2 | Transfer proof heuristic (scion.md:290) | SuppTransferProof.tex:16 `unless these terms perfect cancel` | limitation stated by paper | n/a | dnm | (none) |
| scion-9a-10 | v2 | 1-hot RowNorm entry consistent (scion.md:291) | SuppMethod.tex:91 | no error claimed | n/a | dnm | (none) |
| rotational_equilibrium-9a-1 | Kosson et al. 2305.17212 v4 | E[u] for E[\|u\|^2] (rotational_equilibrium.md 9a) | main.tex:301 `${\E[u]=\eta^2 C}$`; :293 `\E[\|\vu\|^2]=\et..` | typo | no | dnm | (none) |
| rotational_equilibrium-9a-2 | v4 | Momentum-sum indexing gives beta^2(1-beta)/(1+beta) (rotational_equilibrium.md 9a) | main.tex:317 `\sum_{k=0}^{t-1} \beta_1^{t-k} \vg_{t-k}`; :319 `\eta^2 \frac{1-\beta_1}{1+\beta_1} C` | typo (index; result right with beta^k) | no | dnm | (none) |
| rotational_equilibrium-9a-3 | v4 | Lion E\|u\|^2 has eta for eta^2 (rotational_equilibrium.md 9a) | main.tex:925 `\frac{2 \eta C}{\pi`; :932 `+ \frac{2 \eta C}{\pi}`; :937 `\sqrt{\frac{2 \eta C}{\pi \cdot (2\lambda - \eta \lambda^2)}}` | typo (final formula needs eta^2 and is right) | no | medium | In the Lion derivation the expected squared update should carry eta^2; the final equilibrium norm is the one obtained with eta^2. |
| rotational_equilibrium-9a-4 | v4 | SGDM line drops eta^2 on second term (rotational_equilibrium.md 9a) | main.tex:865 `\eta^2 \E[...\alpha \vm_{t-1}...] + \E[\|\vg_t\|^2]` | typo | no | dnm | (none) |
| rotational_equilibrium-9a-5 | v4 | C_err defined on unsquared norm (rotational_equilibrium.md 9a) | main.tex:1156 `\E[\|\vg_t / \sqrt{\vv_k}\|] = C \cdot C_{\textit{err}}`; :1154 `= \sqrt{C}` | typo | no | dnm | (none) |
| rotational_equilibrium-9a-6 | v4 | RV beta default 0.9 vs 0.99 (rotational_equilibrium.md 9a) | main.tex:1312 `default of $\beta=0.9$`; :1520 `$\beta = 0.99$, unless otherwise stated` | inconsistency (experimental detail) | no | dnm | (none) |
| rotational_equilibrium-9a-7 | v4 | AdamW baseline 94.71 vs 94.74 (rotational_equilibrium.md 9a) | main.tex:1442 `94.71$\pm$0.16`; :1619 `94.74 \pm 0.14` | typo (table nit) | no | dnm | (none) |
| rotational_equilibrium-9a-8 | v4 | "RMS update size" is a norm (rotational_equilibrium.md 9a) | main.tex:270 `\widehat{\eta_g}=\sqrt{E[\|\Delta_g \vomega\|^2]}` | notation slip (terminology) | no | dnm | (none) |
| rotational_equilibrium-9a-9 | v4 | Validity condition unmet in own settings (rotational_equilibrium.md 9a) | main.tex:308 `when $\beta_1, \beta_2$ are low compared to $a$` | ambiguity (approximation) | no | dnm | (none) |
| rotational_equilibrium-9a-10 | v4 | 30x rotation <-> 1000x lr (rotational_equilibrium.md 9a) | main.tex:590 | ambiguity | no | dnm | (none) |
| rotational_equilibrium-9a-11 | v4 | "learning lambda", i in [-64,32] (rotational_equilibrium.md 9a) | main.tex:1611 `sweep the learning $\lambda$`; :1634 `i \in [-64, 32]` | typo | no | dnm | (none) |
| rotational_equilibrium-9a-12 | v4 | 25k OWT row undocumented; beta in N/A column (rotational_equilibrium.md 9a) | main.tex:433 `OpenWebText (25k)`; :1543 `5000 iterations` | ambiguity (undocumented setup) | no | dnm | (none) |
| rotational_equilibrium-9a-13 | v4 | Caption option labels mismatch (rotational_equilibrium.md 9a) | main.tex:1509 `per neuron (n)` vs :1483 `neuron (channel, c)` | notation slip | no | dnm | (none) |
| ngpt-9a-1 | nGPT 2410.01131 v2 | alpha_init default 0.05 vs 1/sqrt(d) (ngpt.md:181) | iclr2025_conference.tex:294 `\bm{\alpha}_{\text{A},init}=0.05`; :575-576 `from their default value of $1/\sqrt{d_{model}}$ to 0.1` | genuine inconsistency | no | medium | The recipe sets alpha_init = 0.05 while Appendix A.7 calls 1/sqrt(d_model) its default. |
| ngpt-9a-2 | v2 | Effective-lr change direction/size (ngpt.md:182) | :576 `decreases the effective learning rate of Adam on these variables by a factor of $(1/\sqrt{d_{model}})/0.1\approx 3$`; :285 `multiplying $ s_{a,init}/s_{a,scale}$` | ambiguity (not derivable from stated mechanism) | no | dnm | (none) |
| ngpt-9a-3 | v2 | 2/pi should be sqrt(2/pi) (ngpt.md:183) | :434 `\frac{2}{\pi} \cdot \frac{1}{\sqrt{d_{model}}}\approx\frac{0.7979}{\sqrt{d_{model}}}` | typo (number right) | no | dnm | (none) |
| ngpt-9a-4 | v2 | v/nu, LERP w/alpha, alpha overloaded (ngpt.md:184) | :170 `\text{LERP}(\va, \vb; w) = (1 - \alpha)` | notation slip | no | dnm | (none) |
| ngpt-9a-5 | v2 | Baseline means differ across tables (ngpt.md:185) | ablation_init.tex:9 `1.51`; ablation_scalar.tex:9 `vector = 1.47 & vector = 1.12 \& 1.24` | typo (table nit) | no | dnm | (none) |
| ngpt-9a-6 | v2 | Ablation lr 1e-3 vs default 2e-3 (ngpt.md:186) | :676; analysis.tex:39 `learning rate $2.0 \times 10^{-3}$` | ambiguity | no | dnm | (none) |
| ngpt-9a-7 | v2 | "<=0.3%" contradicted by +0.62, +0.40 (ngpt.md:187) | :681 `most changes result in only negligible degradation ($\leq0.3\%$)`; ablation_scalar.tex:10-21: 10 of 12 rows <= +0.30% | our misreading | n/a | dnm | (none) |
| ngpt-9a-8 | v2 | W_O shape (ngpt.md:188) | :223 `\mathbb{R}^{n_{\text{heads}} \times d_k \times d_{\text{model}}}` | notation slip | no | dnm | (none) |
| ngpt-9a-9 | v2 | sqrt(2 n_layer) multiply or divide (ngpt.md:189) | :566 `scaled by a factor of $\sqrt{2 \times n_{\text{layer}}}$` | ambiguity | no | dnm | (none) |
| ngpt-9a-10 | v2 | Batch 512 unit (ngpt.md:190) | :522 `Global batch size is 512` | ambiguity | no | dnm | (none) |
| ngpt-9a-11 | v2 | q,k norm before/after RoPE (ngpt.md:191) | :238 `RoPE further distorts` | ambiguity | no | dnm | (none) |
| modular_norm-9a-1 | Modular norm 2405.14813 v1 | Square-error sigma is sqrt(2 l), not sqrt(l) (modular_norm.md 9a) | section/appC-sharp-smooth.tex:93 `\frac{1}{2d}\left(y_1^2 + \hdots + (y_t - \sqrt{d})^2`; :106 `\sigma = \sqrt{\ell(\vy, t)}` | genuine error (constant) | no | medium | For the paper's square error under the RMS norm the gradient constant is sigma = sqrt(2 l), not sqrt(l) (tau = 1 is right). |
| modular_norm-9a-2 | v1 | Missing square in CE sum (modular_norm.md 9a) | appC-sharp-smooth.tex:132 `\left(\sum_i (p_i - \delta_{it})\right)^{1/2}` | typo | no | dnm | (none) |
| modular_norm-9a-3 | v1 | \meansub for \RMSdivide (modular_norm.md 9a) | appB-design.tex:122 `\meansub\for : \vx \mapsto \frac{\vx}{\norm{\vx}_{\RMS}}` | typo | no | dnm | (none) |
| modular_norm-9a-4 | v1 | L/(L-1) for (L-1)/L in code example (modular_norm.md 9a) | appA-code.tex:39 `(L/(L-1) * Identity() + 1/L * M()) ** L`; 03-modules.tex:157 `\tfrac{L-1}{L} * \identity` | typo | no | dnm | (none) |
| modular_norm-9a-5 | v1 | 5-column spec, 4 headers (modular_norm.md 9a) | table/operations.tex:4-5 | typo (formatting) | no | dnm | (none) |
| modular_norm-9a-7 | v1 | Sigma_j\|A_ij\| for \|dA_ij\|; i=1..x_d (modular_norm.md 9a) | appE-proofs.tex:203; appB-design.tex:106 `i=1,\hdots, x_d` | typo | no | dnm | (none) |
| modular_norm-9a-6 | v1 | sqrt(3) rule stated for "any" N(mu, sigma^2) (modular_norm.md:167) | appC-sharp-smooth.tex:71 `sampled from any normal distribution $N(\mu, \sigma^2)$` | genuine error (minor; sqrt(3) remains an upper bound) | no | dnm | The sqrt(3) L4/L2 ratio holds for zero-mean Gaussians; for mu != 0 it lies in [1, sqrt(3)]. |
| anthology-9a-1 | Old optimizer 2409.20325 v2 | Inverse fourth roots need invertibility (anthology.md 9a) | section/03-shampoo.tex:14 `(\mG_t\mG_t^\top)^{-\sfrac{1}{4}} \,\mG_t\, (\mG_t^\top\mG_t)^{-\sfrac{1}{4}}` | differing convention (pseudo-inverse implied) | no | dnm | (none) |
| anthology-9a-2 | v2 | prop:steepest allows lambda=0 (anthology.md 9a) | 01-intro.tex:11 `any $\lambda \geq 0$`; :13 `\frac{\norm{\vg}^\dagger}{\lambda}` | typo (edge case) | no | dnm | (none) |
| anthology-9a-3 | v2 | p/(p-1) at p=1, inf (anthology.md 9a) | 09-discussion.tex:26 `\norm{\mathrm{row}_i(\mM)}_{\frac{p}{p-1}}` | differing convention | no | dnm | (none) |
| muon_scalable-ref-MOONLIGHT_MUON | Moonlight v1 | KNOWN_DISAGREEMENTS (tests/references.py:163) | 2-analysis.tex:80 `0.2\cdot\mathbf{O}_t\cdot\sqrt{\max(A,B)}` | differing assumption (RMS-matching, no width-transfer claim) | n/a | dnm | (none) |
| ngpt-ref-NGPT_SCALARS | nGPT v2 | alpha, s_qk, s_z lr ratio (tests/references.py:358-367) | :285 `same effective learning rate as other normalized parameters` | differing assumption (entrywise relative rate vs muP action) | n/a | dnm | (none) |
| adamuon-ref-ADAMUON_LR | AdaMuon v3 | shared lr for matrices and vectors (tests/references.py:542) | sec/4.experiment.tex:10 `the learning rates of both optimizers to be the same` | differing assumption | n/a | dnm | (none) |
| normuon-ref-NORMUON_LR | NorMuon v1 | Depth-muP lr (tests/references.py:550) | main.tex:383 | differing assumption | n/a | dnm | (none) |
| modular_norm-ref-MODULA_MLP | Modula code | dual_step split (tests/references.py:157) | n/a (code, not paper) | differing assumption (code) | n/a | dnm | (none) |

Counts (81 rows): genuine error 3 (adamuon-9a-2, modular_norm-9a-1, modular_norm-9a-6); genuine internal
inconsistency 3 (adamw_wd-9a-7, ngpt-9a-1, rotational_equilibrium-9a-6); typo/notation slip 39 plus 1 proof gap;
ambiguity 21; differing assumption/convention 8; our misreading 2 (muon_scalable-9a-2, ngpt-9a-7); no error claimed /
limitation stated 4. Safety: high 1, medium 6, dnm 74.

#### Corrections to our files (not edited)

- `docs/papers/adamuon.md:120`: the bias-cancellation conclusion holds with or without the square root (gamma rescales
  to a fixed RMS either way); only the displayed proportionalities 1/sqrt(c), sqrt(c) need it. Say "the displayed
  exponents", not "the conclusion".
- `docs/papers/adamuon.md:123`: contradicts itself ("where the AdamW baseline runs at the same lr" vs "the TeX does not
  state that baseline's lr per column"). Drop the first clause. Also note the conclusion's "up to 40%" understates the
  table (51.76%, 48.32%).
- `docs/papers/adamuon.md:125`: for rank-deficient Sign(M), \|O\|_F^2 = rank <= r, so the lemma's upper bound
  \|O-hat\|_F <= sqrt(r)/eps (the only use) still holds; only the equality at [A:92] fails.
- `docs/papers/muon_scalable.md:161`: not an error. "Full-rank" for an A x B matrix standardly means rank min(A,B), and
  the lemma is explicitly the "theoretical" (exact UV^T) RMS. Demote from VERIFIED to a remark.
- `docs/papers/scion.md:288`: the spectral norm is transpose-invariant, so Theta(sqrt(d_l/d_{l-1})) is consistent with
  either stated shape once d_l is fan-out; the slip is only the shape label. Drop "consistent only with the second
  convention".
- `docs/papers/ngpt.md:187`: misreading. The text says "most changes"; 10 of 12 rows in `ablation-scalar` are <= +0.30%,
  so text and table agree. Remove the item.
- `docs/papers/modular_norm.md:167`: add that sqrt(E x^4)/E x^2 <= sqrt(3) for every N(mu, sigma^2), so the sqrt(3)
  sharpness rule stays a valid (conservative) bound; only "approximately equal" fails for mu != 0.
- `docs/papers/scion.md:284`: fine as SUSPECTED, but it is not an error: the sqrt(d_in) bound is valid; only the
  text/table constants differ.

#### Top 3 mentionable

1. **AdaMuon, linear-rate neighbourhood (adamuon-9a-2, high).** Under the extra alignment condition
   <G_t, O-hat_t> >= kappa \|G_t\|_F^2 (sec/appendix.tex:322-326) and PL, the paper derives
   E[L_{t+1}-L*] <= (1-rho) E[L_t-L*] + K eta^2 with rho = 2 kappa gamma_low mu eta (:338-342). Unrolling gives
   (1-rho)^t (L_1-L*) + K eta^2 / rho (:346-348), and K eta^2 / rho = K eta / (2 kappa gamma_low mu) = O(eta); K
   (= L c_rms^2 mn / 2, :203) and gamma_low (:133) do not depend on eta. The text calls this an O(eta^2) neighbourhood
   (:344, again :355). The separate PL limsup result (:281-285) is O(eta^2), so the two statements in the appendix
   disagree; a minimal check is the scalar recursion x_{t+1} = (1-c eta) x_t + K eta^2, whose fixed point is K eta / c.

2. **Modular norm, square-error sigma (modular_norm-9a-1, medium).** With l(y,t) = (1/2d) \|y - sqrt(d) e_t\|^2
   (appC-sharp-smooth.tex:93) and the gradient g_i = (y_i - delta_it sqrt(d))/d (:97), the max over \|z\|_RMS = 1
   (i.e. \|z\|_2 = sqrt(d)) of sum_i g_i z_i is sqrt(d)\|g\|_2 = \|y - sqrt(d) e_t\|_2 / sqrt(d) = sqrt(2 d l)/sqrt(d) =
   sqrt(2 l). The paper states sigma = sqrt(l) (:106) and carries it into the batch bound sigma = sqrt(L) (:113). Example:
   d = 1, y = 0, t = 1: l = 1/2, gradient -1, sigma = 1 = sqrt(2 l), not sqrt(1/2). tau = 1 is correct.

3. **Scion, RMS->inf vs 1->inf bound (scion-9a-2, medium).** Method.tex:247 states \|A\|_{RMS->inf} <=
   (1/d_in)\|A\|_{1->inf}. With the paper's own Fact (Method.tex:205: \|z\|_alpha >= \|z\|_c / rho implies
   \|A\|_{alpha->beta} <= rho \|A\|_{c->beta}) and \|z\|_1 <= sqrt(d)\|z\|_2 = d \|z\|_RMS (:210), rho = d_in, so the bound
   is \|A\|_{RMS->inf} <= d_in \|A\|_{1->inf}. Counterexample to the printed version: A = all-ones d_out x d_in,
   \|A\|_{RMS->inf} = sqrt(d_in) * sqrt(d_in) = d_in (Table, Method.tex:96) while (1/d_in)\|A\|_{1->inf} = 1/d_in. The
   tables' last-layer lmo -(1/d_in) sign(W) is the lmo of the corrected bound, so the algorithm is unaffected.


<!-- part: batch_time -->
### Paper-error audit: cluster `batch_time`

Sources fetched to `references/arxiv/<id>vN/` (all gzipped tarballs, TeX present). For every paper the cited version
(`docs/papers/sources.txt`) is the latest on arXiv (checked 2026-11-24), so "Fixed in latest?" is "no (vN is latest)"
throughout unless noted. Versions: adaptive_sde 2205.10287v3, critical_batch 2410.21676v4, power_lines 2505.13738v2,
token_horizons 2409.19913v3, shallow_horizons 2609.35029v1, scg_batch 2603.21191v2, scg_trust_region 2503.12645v2,
super_consistency 2402.17457v2, mup_lr_empirical 2404.05728v6, mup_lr_proof 2511.01734v3, normalized_lr_transfer
2604.27077v2. File paths in quotes are relative to the version directory. Safety: H = high, M = medium, DNM = do not
mention.

#### Table

| ID | Paper | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| adaptive_sde-9a-1 | Malladi+ 2205.10287 v3 | "σ∼1/η²" contradicts own η∼1/σ (adaptive_sde.md 9a.1) | sde.tex:121 "SDE approximations may exist if $\sigma \sim 1/\eta^2$"; sde.tex:79 "$\eta \sim \frac{1}{\sigma}$"; sde.tex:160 "$\sigma$ scales as $1/\eta$" | typo/notation slip | no | M | The heuristic condition at sde.tex:121 should read σ∼1/η, as the paper derives at sde.tex:79 and 160. |
| adaptive_sde-9a-2 | same | SD of v_k is Θ(√(1−β))σ², not O((1−β)σ²) (9a.2) | sde.tex:57-58 "the standard deviation of each coordinate of $\vv_k$ is of scale $\gO((1-\beta)\sigma^2)$" | genuine error (heuristic; conclusion unaffected) | no | M | For i.i.d. Gaussian gradients the stationary s.d. of the EMA v_k is σ²√(2(1−β)/(1+β)) = Θ(√(1−β))σ²; it still concentrates as β→1. |
| adaptive_sde-9a-3 | same | batch-average covariance is Σ/B, not Σ (9a.3) | theoretical_prelims.tex:19-20 "their average ... has mean $\vzero$ and covariance $\mSigma(\vtheta)$" | typo/notation slip | no | M | The average of B i.i.d. noise vectors has covariance Σ/B; the paper's next step (σ = 1/√B) uses exactly that. |
| adaptive_sde-9a-4 | same | κB-run start index inconsistent (9a.4) | sqrt_scaling.tex:32 "$\vx_{\lceil \kappa t_0 / \eta^2 \rceil}^{(\kappa B)}$" vs :35 "$\vx_{\lfloor k/\kappa\rfloor}^{(\kappa B)}$" | typo/notation slip | no | DNM | In Thm `thm:scaling_rules`(2) the κB run's matching index is ⌈t₀/(κη²)⌉, not ⌈κt₀/η²⌉. |
| adaptive_sde-9a-5 | same | u_min uses base 2, needs base e (9a.5, "SUSPECTED") | rmsprop_sde.tex:65 "$u_{\min} = 2^{-c_2 T}\min_i u_{0,i}$"; :77 "$u_{t, i} \ge \exp(-c_2 t) u_{0,i} \ge u_{\min}$"; adam_sde.tex:55 "$2^{-(T-t_0)}$" | genuine error (minor, fix: e^{−c₂T}) | no | M | The auxiliary-SDE floor should be e^{−c₂T}·min u₀ (and e^{−c₂(T−t₀)} for Adam); 2^{−c₂T} exceeds e^{−c₂T}, so the stated chain of inequalities fails as written. |
| adaptive_sde-9a-6b | same | N(ḡ,σI) for σ²I; ℓ>0 vs ℓ≥1 (9a.6b) | theoretical_prelims.tex:38 "$\Normal(\bar{\vg}, \sigma \mI)$"; svag.tex:37 "$\ell \ge 1$" vs :80 "$\ell>0$"; :42 "$\sqrt{2\ell^2-1}$" | typo/notation slip | no | DNM | — |
| adaptive_sde-9a-6 | same | SVAG error "1/ℓ" vs theorem η²/ℓ² (9a.6) | appendix_svag_exps.tex:5 "the approximation error scales as $1/\ell$"; svag.tex:100 "$C\eta^2 / \ell^2$" | typo/notation slip | no | DNM | — |
| adaptive_sde-9a-7 | same | v_k instead of v_{k+1} (9a.7) | appendix_experiments.tex:81 "we slightly modify the standard implementation ... using $\vv_k$" | differing convention (acknowledged) | n/a | DNM | — |
| adaptive_sde-9a-8 | same | RMSprop captions cite def:adam_scaling; ε 1e-8 and 1e-30 (9a.8) | appendix_sqrtscaling_exps.tex:101 "(\Cref{def:adam_scaling}) ... $\epsilon=10^{-8}$ ... $\epsilon=10^{-30}\approx 0$ for all experiments" | typo/notation slip | no | DNM | — |
| adaptive_sde-9a-9 | same | ResNet-56 vs ResNet-50 (9a.9) | appendix_exp_configurations.tex:9 "ResNet-56"; sqrt_scaling.tex:112 "ResNet-50" | ambiguity | no | DNM | — |
| adaptive_sde-9a-10 | same | GPT caption "48 hours", "RoBERTa-large"; "main text says 24 hours" (9a.10) | appendix_sqrtscaling_exps.tex:212-213 "Wikitext corpus using Adam (for $48$ hours) ... on $\text{RoBERTa}$-large" | typo (RoBERTa-large); **our misreading** (no "24 hours" anywhere in v3) | no | DNM | — |
| critical_batch-9a-1 | Zhang+ 2410.21676 v4 | D of B*=22.91D^0.47 is in millions of tokens, not billions (critical_batch.md 9a.1) | sections/appendix.tex:183 "$B^* = 22.91 \times D^{0.47}$ where ... data size $D$ is in billions"; :207 "30B & 2833.31" | genuine error (units) | no | H | With D in billions the stated law gives B*≈113 at 30B tokens, but the paper's forecast table lists 2833; the table is reproduced (to ≈1%) only with D in millions of tokens. |
| critical_batch-9a-2 | same | forecasts use exponent 0.4683, not 0.47 (9a.2) | sections/3-methods.tex:30 "$B^* = 93.20 * N^{0.47}$" | ambiguity (rounding) | no | DNM | — |
| critical_batch-9a-3 | same | informal "0<c<1/2" contradicts formal c=1−a/min{b,2a+1} (9a.3) | sections/1-introduction.tex:50 "In the regime where the variance error tends to be dominant, we have $ 0 < c < 1/2$"; 5-theory.tex:75 "$B^*\eqsim D^{1-a/\min\{b, 2a+1\}}$"; :82 "When $b>a$, the variance error tends to dominate" | genuine error | no | H | In the variance-dominated regime b>a the formal corollary gives c = 1−a/min{b,2a+1}, which exceeds 1/2 whenever b>2a (e.g. a=2, b=10 gives c=0.6), so the informal range 0<c<1/2 holds only for a<b<2a; the general range is 0<c≤(a+1)/(2a+1)<2/3. |
| critical_batch-9a-4 | same | fitted-α table follows caption closed form, not the defining equation (9a.4) | plots/scaling_laws.tex:3 "$B^*=(\frac{b+5a\times1.2\times B_{\text{opt}}}{5a})^\frac{1}{\alpha}$"; 3-methods.tex:25 "$(a + b/B_{\text{opt}}^{\alpha}) *1.2B_{\text{opt}} = (a + b/B^{\alpha}) * B$" | genuine error (appendix table, not adopted) | no | DNM | For α≠1 the caption's closed form is not the root of the stated 20%-overhead equation (rechecked: roots log₂B* = 9.65, 10.20, 10.68, 11.16, 11.00 vs table 9.34-11.62). |
| critical_batch-9a-5 | same | "20% overhead when the batch size is doubled" (9a.5) | appendix.tex:224 "incurs a 20\% overhead when the batch size is doubled while \citep{mccandlish2018empirical}." | ambiguity | no | DNM | — |
| critical_batch-9a-6 | same | n:=T/B, T undefined (9a.6) | appendix.tex:323 "the number of steps with $n := T/B$" | typo/notation slip | no | DNM | — |
| critical_batch-9a-7 | same | t_Chin formula "for each ... batch size B" (9a.7) | 4-experiments.tex:16 "$t_{\textrm{Chin}}=C_{\textrm{Chin}}\times N/(\textrm{ctx\_len}\times B)$ for each model size $N$ and batch size $B$" | ambiguity | no | DNM | — |
| critical_batch-9a-8 | same | nits (excess over σ² vs min R; dangling sentence; "hyper-paragrams") | appendix.tex:4 "hyper-paragrams"; :224 (dangling) | typo/notation slip | no | DNM | — |
| critical_batch-9a-9 | same | scope caveat, single seed | — | not an error (scope) | n/a | DNM | — |
| power_lines-9a-1 | Bergsma+ 2505.13738 v2 | m_τ −0.520 vs −0.527 (power_lines.md 9a.1) | appendix.tex:185 "$\mtepoch = -0.520$, and therefore $\metad = -0.48$"; :204 "$\mtepoch=-0.527$" | typo/notation slip | no | DNM | — |
| power_lines-9a-2 | same | "0.01 at 1000 TPP" vs fit 0.028 (9a.2) | lambda_section.tex:256-257 "optimal $\tepoch$ around 1.0 at 1 TPP, decreasing to 0.01 at 1000 TPP" | ambiguity (likely read off plot) | no | DNM | — |
| power_lines-9a-3 | same | λ=0.4 row coefficient is 0.0005, not 0.0006 (9a.3) | tables/tab_wd_bopt.tex:11 "$\bopt = 0.0006 D^{0.607}$ & 0.706 & 587 & 2377 & 9615" | typo (rounding; all three projections give 0.000500) | no | DNM | — |
| power_lines-9a-4 | same | 0.47 vs 0.462 ordering; bootstrap (0.491,0.526) excludes 0.462 (9a.4) | cbs_section.tex:264-265 "Our fitted $\bcrit$ power law exponent is very close to that from~\citet{zhang2024how}: 0.47 vs.\ 0.462"; :258 "(0.491, 0.526) for $\mcbs$" | ambiguity | no | DNM | — |
| power_lines-9a-5 | same | α=0.313 vs β=0.282 called ≈ (9a.5) | — | differing assumption | n/a | DNM | — |
| power_lines-ref-timescale_tpp | same | engine holds τ fixed; PL fits τ_opt∝TPP^−0.527 (tests/references.py:345) | lambda_section.tex:130 "$\tepochopt(\tpp) = \ctepoch \cdot \tpp^{\mtepoch}$" | differing assumption (trajectory matching vs final-loss fit) | n/a | DNM | — |
| power_lines-ref-weight_decay_at_fixed_n_b_eta | same | λ∝D^−0.473 vs engine D^−1 (references.py:352) | lambda_section.tex:116 "$\tepoch = \frac{B}{\eta\lambda D}$" | differing assumption | n/a | DNM | — |
| token_horizons-9a-1 | Bjorck+ 2409.19913 v3 | β(N)=β "parallel lines" contradicts table (token_horizons.md 9a.1) | appendix.tex:286 "since the lines are parallel for any given $N$, the slope $\beta$ ... is independent of the model size"; appendix.tex:72-73 "125m & 0.9895 & 0.6531", "50m & 0.9977 & 0.7029"; experiments3.tex:33 "valid in the regime of large models ($\geq$ 760M" | ambiguity (appendix heuristic; main text scopes it) | no | DNM | — |
| token_horizons-9a-2 | same | Llama case: B=8.29e−4, β=0.3 gives 1.04e−4 not 1.15e−4 (9a.2) | experiments4.tex:6 "$B=\e{8.29}{-4}$ and $\beta=0.3$ ... comes out as \scinot{1.15}{-4}" | typo (rounded β≈0.28-0.29) | no | DNM | — |
| token_horizons-9a-3 | same | 7B validation at 4M batch vs 0.5M fit (9a.3) | appendix.tex:194 "7B LLama-1 model using batch size of $4M$"; experiments3.tex:28 "$C$ may depend on the batch size" | ambiguity | no | DNM | — |
| token_horizons-9a-4 | same | "R² 0.99-0.96" vs 0.998 (9a.4) | experiments1.tex:105 "The $R^2$ of these fits are in the range 0.99-0.96" | typo/notation slip | no | DNM | — |
| token_horizons-9a-5 | same | self-referencing caption etc. (9a.5) | appendix.tex:242 "The setup follows \Cref{table:simulated\_transfer\_second}" | typo/notation slip | no | DNM | — |
| token_horizons-9a-6 | same | B for prefactor and batch (9a.6) | experiments1.tex:98 "$LR^*(D) = B D^{-\beta}$" | notation overload | no | DNM | — |
| shallow_horizons-9a-1 | Sakai+ 2609.35029 v1 | no error found | — | n/a (no claim) | n/a | DNM | — |
| shallow_horizons-9a-2 | same | η_{∞,T} over η≥0 vs I (9a.2) | main.tex:162-165 "$\min\arg\min_{\eta\in\mathcal{I}}$ ... $\min\arg\min_{\eta\ge0}$" | ambiguity | no | DNM | — |
| scg_batch-9a-1 | Islamov+ 2603.21191 v2 | global A1+A3 admit only constant f (scg_batch.md 9a.1) | main_arxiv.tex:188 "(A1) ... for all $x,x'\in\cX$"; :208 "(A3) $\|\nabla f(x)\|_* \ge \mu(f(x)-f^{\star})$ for all $x \in \cX$" | genuine error (assumption set; fix: state A1/A3 on the ball holding the iterates) | no | M | Imposed on all of the space, smoothness (A1) and the linear KL bound (A3) together force f ≤ f*+2L/μ² everywhere and, with A2, exponential growth along an ascent flow, so only constant f satisfy both; the proof needs them only on the bounded region containing the iterates. |
| scg_batch-9a-2 | same | "α = Const" is the cap α=1 (no momentum) at BST (9a.2) | main_arxiv.tex:1462 "$\alpha = \min\left\{1, \frac{(\varepsilon\mu)^2}{(32\rho\sigma)^2e^{3c}}\right\}$"; :357-359 "$\alpha \sim ... =\text{Const}$"; :166 "$\alpha, \beta \in (0,1)$"; :976 "$\alpha=0.1$" | genuine (degenerate constant; scaling statement itself correct) | no | M | With the theorem's constants the uncapped momentum parameter equals ε₁ε²/ε₂³ (ε₁, ε₂ the first two error terms), which is exactly 1 at their crossover, so the theory's transferred α is the no-momentum endpoint rather than the tuned α≈0.09. |
| scg_batch-9a-3 | same | contraction needs K>ℓ, not K≥ℓ/2 (9a.3) | main_arxiv.tex:1466 "$\max\left[ 2c, \max\left\{\frac{1}{2}, ...\right\}\log(...)\right]$"; :1590 "$\frac{\mu\beta\eta}{2e^{3c/2}}K = \log(...)$" | genuine minor slip (conclusion survives) | no | DNM | — |
| scg_batch-9a-4 | same | "128Le^{3c}LBS" double L; statement drops log (9a.4) | main_arxiv.tex:1616 "$\frac{128Le^{3c}LBS}{\varepsilon\mu^2}$"; :1600-1605 (no log) vs :1621 | typo/notation slip | no | DNM | — |
| scg_batch-9a-5 | same | "= √T₀/√T₁" drops β₀ (9a.5) | main_arxiv.tex:1305 "$\beta_1 = \beta_0\frac{B_1S_1}{B_0S_0}\frac{T_0}{T_1} = \frac{\sqrt{T_0}}{\sqrt{T_1}}$" | typo/notation slip | no | DNM | — |
| scg_batch-9a-6 | same | μ exponent −0.2 vs ν=0.2 (9a.6) | main_arxiv.tex:773 "$5.2(\texttt{n\_layer}+1.7)^{-0.2}$"; :1285 "$\nu = 0.2$" | typo/notation slip | no | DNM | — |
| scg_batch-9a-7 | same | printed ρ law overshoots its own data by 18-45% (9a.7) | main_arxiv.tex:775 "$\rho(...) = 4.1(\texttt{n\_layer}-2.7)^{0.25}(\texttt{n\_embd}-250.8)^{0.3}(\texttt{batch\_size}-9.4)^{0.1}$"; :1197 "768 & 31.2 & 52.6 & 64.1 & 67.1 ..."; :793 "124M & 7.2 & 3.1 & 62.7" | genuine error (fit/table mismatch) | no | M | The printed ρ power law gives 86.9 at 12 layers/768 width/batch 512, where the measured table (its stated basis) has 67.1; every cell of the table is 0.69-0.85 of the law, while the L and μ laws reproduce their tables. |
| scg_batch-9a-8 | same | 124M predicted β 3.0/2.4/2.1 not from used B (9a.8) | main_arxiv.tex:972 "$B=416$ ... $B=672$ ... $B=896$"; :976 "$\beta=3.0\cdot10^{-4}$ ... $2.4$ ... $2.1$" | ambiguity | no | DNM | — |
| scg_batch-9a-9 | same | "weight decay (equivalent of our FW stepsize) ... square-root rule" (9a.9) | main_arxiv.tex:1307 "rescale the weight decay (equivalent of our Frank--Wolfe stepsize) following the square-root rule" | ambiguity/convention (β ↔ ηλ, not λ) | no | DNM | — |
| scg_batch-9a-10 | same | "model depth scales with token budget"; "lower bounds the achievable error" (9a.10) | main_arxiv.tex:353 "where the model depth scales proportionally with the token budget"; :300 "\Cref{cor:best_eps} lower bounds the achievable error" | typo/wording | no | DNM | — |
| scg_batch-9a-11 | same | nits (TPP 10.8/10.6, lemma hypotheses, refs) | main_arxiv.tex:956 "10.6 TPP" vs :967 "TPP 10.8" | typo/notation slip | no | DNM | — |
| scg_batch-9a-12 | same | log power ℓ^{1/3} on cube-root terms; drop of term 2 (9a.12) | main_arxiv.tex:1621-1627 "$\left(...\right)^{1/3}\right\}\log(...)$ ... $BS \ge T$" | genuine minor slip | no | DNM | — |
| scg_batch-ref-SCG_BATCH-one_minus_beta1 | same | engine B/D vs paper BT^−2/3 (references.py:632) | main_arxiv.tex:357 | differing assumption (cites 9a.2) | n/a | DNM | — |
| scg_batch-ref-READER_SCG_BATCH_FAMILY | same | reader's family, lr / 1−β₁; FIXED_MEMORY_ALPHA (references.py:646-666) | main_arxiv.tex:1454-1473 | differing assumption (reader's derivation, not the paper's) | n/a | DNM | — |
| scg_trust_region-9a-1 | Kovalev 2503.12645 v2 | Cor 4 last β, K terms need D⁴, not D³ (scg_trust_region.md 9a.1) | main.tex:390 "$\frac{\epsilon^3}{LD^3\rho^2\sigma^2}$"; :400 "$\frac{LD^3\rho^2\sigma^2}{\epsilon^3}$"; :687 Cor 8 "$\frac{LD^4\rho^2\sigma^2}{\epsilon^3}$"; :692 "matches" | typo (dimensionally wrong exponent) | no | M | Substituting η=βD and α=ε²/(Dρσ)² into Thm 4's 4Lη²/(αβ) term gives β ≲ ε³/(LD⁴ρ²σ²) and K ∼ LD⁴ρ²σ²/ε³, as in the paper's own Cor 8, not D³. |
| scg_trust_region-9a-2 | same | Cor 3 β ε/(LD) → ε/(LD²) (9a.2) | main.tex:376 "$\beta = \cO\left(\min\left\{1, \frac{\epsilon}{LD}\right\}\right)$" | typo/notation slip | no | DNM | — |
| scg_trust_region-9a-3 | same | Thm 8 loses 2Lη² (7/2 → 3/2) (9a.3) | proof_D.tex:47 "$\frac{7L\eta^2}{2}$" vs :54 "$\frac{3L\eta^2}{2}$" | typo/notation slip | no | DNM | — |
| scg_trust_region-9a-4 | same | wrong lemma cited (9a.4) | proof_hess_convex.tex:18 "Using \Cref{lem:momentum_hess}" (constant $\frac{H\eta^2}{2\alpha^2}$ vs `lem:momentum_hess_decay` $\frac{2H\eta^2}{\alpha^2}$) | typo/notation slip | no | DNM | — |
| scg_trust_region-9a-5 | same | x^k for x_k (9a.5) | alg_hess.tex:26 "$\ox_{k+1} = x^k + \gamma(x_{k+1} - x_k)$" | typo/notation slip | no | DNM | — |
| scg_trust_region-9a-6 | same | wrong refs (9a.6) | main.tex:452 "in \Cref{cor:tr_decay,cor:str_decay}"; :692 "iterations~\eqref{eq:D}" | typo/notation slip | no | DNM | — |
| scg_trust_region-9a-7 | same | "independent" noise (9a.7) | main.tex:624 | ambiguity (bound stands) | no | DNM | — |
| scg_trust_region-9a-8 | same | Õ in corollaries, omitted proofs (9a.8) | main.tex:371 "The proofs are omitted due to their simplicity." | ambiguity | no | DNM | — |
| scg_trust_region-9a-9 | same | "exactly matches Muon" scope (9a.9) | main.tex:324 | ambiguity | no | DNM | — |
| super_consistency-9a-1 | Noci+ 2402.17457 v2 | η₀² in remark (9a.1) | arxiv_main.tex:1236 "$\frac{2}{\eta_0}+\frac{\eta^2_0 \gamma^2}{ND}\|w_*\|^2$" vs :561/:1212 single power | typo/notation slip | no | DNM | — |
| super_consistency-9a-2 | same | λ_{D−k} off by one (9a.2) | arxiv_main.tex:1178 "$\lambda_k (I-\eta_0 \Theta^*) = 1-\eta_0\lambda_{D-k}(\Theta^*)$" | typo/notation slip | no | DNM | — |
| super_consistency-9a-3 | same | augmentation text vs figure (9a.3) | arxiv_main.tex:1376 "this time we turn on data augmentation ... Fig.~\ref{fig:batch-size-no-data-augm}"; :1392 "without data augmentation" | typo/notation slip | no | DNM | — |
| super_consistency-9a-4 | same | "4/η₀" line (9a.4) | arxiv_main.tex:1365 "sharpness of $4/\eta_0$" | ambiguity | no | DNM | — |
| super_consistency-9a-5 | same | η=η₀γ²=η₀N (9a.5) | — | differing convention | n/a | DNM | — |
| super_consistency-9a-6 | same | "1\sqrt L", "follows following" (9a.6) | arxiv_main.tex:1662 | typo/notation slip | no | DNM | — |
| super_consistency-9a-7 | same | 1/√L LR in Fig vs GPT-2 (9a.7) | — | differing convention | n/a | DNM | — |
| mup_lr_empirical-9a-1 | Lingle 2404.05728 v6 | "Table 2" is Table 1 (9a.1) | neurips_2024.tex:274 "each learning rate formula in Table 2"; :134-136 first table `rules-table` | typo/notation slip | no | DNM | — |
| mup_lr_empirical-9a-2 | same | "4000×" fine (9a.2) | neurips_2024.tex:336 "from a model $4000\times$ smaller" | not an error | n/a | DNM | — |
| mup_lr_empirical-9a-3 | same | "decoupled" terminology (9a.3) | — | differing convention | n/a | DNM | — |
| mup_lr_empirical-9a-5 | same | transfer marks are judgement (9a.5) | — | ambiguity | no | DNM | — |
| mup_lr_empirical-9a-6 | same | bias LR "Θ(1)" not in table (9a.6) | neurips_2024.tex:197 "the learning rate for the biases under $\mu$P is given as $\Theta(1)$" | ambiguity | no | DNM | — |
| mup_lr_proof-9a-1 | Hayou 2511.01734 v3 | d=1 vs d=100 (9a.1) | arxiv/theory_first_step.tex:117 "($d=1$)"; arxiv/exps.tex:17 "We fix input dimension $d=100$ in all experiments" | typo/notation slip | no | DNM | — |
| mup_lr_proof-9a-2 | same | convergence theorem cited as transfer theorem (9a.2) | arxiv/theory_second_step.tex:83 and arxiv/exps.tex:26 "\cref{thm:convergence_step_t}" | typo/notation slip | no | DNM | — |
| mup_lr_proof-9a-3 | same | (−m)^L should be (−1/m)^L (9a.3) | arxiv/theory_second_step.tex:28 "$\gamma_\ell = m^{-1} \sum_{i=1}^m ...$"; :37 "$(-m)^L$" | typo/notation slip (probable; limits not re-derived end to end) | no | DNM | — |
| mup_lr_proof-9a-4 | same | SP coefficients are Θ(n), not √n; Lemma hypothesis fails (9a.4) | arxiv/theory_first_step.tex:131 "all coefficients are amplified by a factor \(\sqrt{n}\) compared to $\mu$P"; arxiv/proofs.tex:256 "all coefficients $\phi_{\ell}$ are of order $\sqrt{n}$ in $L_2$"; theory_first_step.tex:48 "$\phi_1 = (-\chi) \sum_{\ell = 1}^L \|b_{\ell + 1}\|^2 \|a_{\ell-1}\|^2$"; :141 "closer to $n^{-1}$" | genuine error (proof gap; conclusion not refuted for the frozen-endpoint setting) | no | H | Under SP (V ∼ N(0,1/n)) the paper's own formula gives a first one-step coefficient of order n, not √n, matching its observed n⁻¹ decay of the optimal LR; the SP lemma's hypothesis (a₁/√n → nonzero constant) therefore fails and the no-transfer proof needs a different scaling. |
| mup_lr_proof-9a-5 | same | stated reason for φ→0 incomplete (9a.5) | arxiv/theory_first_step.tex:51 | ambiguity | no | DNM | — |
| mup_lr_proof-9a-6 | same | `thm:stability_argmin` false for R < x⋆ (9a.6) | arxiv/proofs_general.tex:116 "Then, for any constant $R>0$, and for any $x_n\in\operatorname{argmin}_{[0,R]}P_n$ we have $x_n \to x_\star$" | genuine error (auxiliary statement; fix R ≥ x⋆) | no | M | The appendix argmin-stability theorem needs the search interval to contain the limit minimiser (e.g. P=(x−1)², R=½ has argmin ½ ≠ 1); the main-text theorems do assume this. |
| mup_lr_proof-9a-7 | same | index/exponent typos (9a.7) | arxiv/theory_second_step.tex:24 "$\sum_{\ell=1}^L \phi_{\ell}(\eta) \eta^L$" | typo/notation slip | no | DNM | — |
| mup_lr_proof-9a-8 | same | I⊂[0,∞) vs I⊂(0,∞) (9a.8) | arxiv/theory_first_step.tex:108 "$I \subset [0,\infty)$"; arxiv/proofs.tex:202 "$I\subset(0,\infty)$" | typo/notation slip | no | DNM | — |
| mup_lr_proof-9a-9 | same | α_η vs c; title (9a.9) | arxiv/setup.tex:16-19 | typo/notation slip | no | DNM | — |
| mup_lr_proof-9a-10 | same | linear networks only (9a.10) | — | not an error (stated scope) | n/a | DNM | — |
| mup_lr_proof-find-1 / -lean-gaussian_sp_argmin_selection_contrast | same | SP "every argmin →P 0" fails with trainable endpoints at one common η (findings_log.md:3790; SPSelector.lean:140) | arxiv/setup.tex:8 footnote "Our results can be extended to the case where $W_0$ and $V$ are trainable. For $\mu$P, the learning rate for $W_0$ should be parametrized as $\eta \times n$." | ambiguity (counterexample to an unproved footnote extension under our reading of SP's endpoint LR; main theorem untouched) | no | DNM | — |
| normalized_lr_transfer-9a-1 | 2604.27077 v2 | depth proof uses α_hidden=1 citing an assumption about ω (9a.1) | ngpt_transfer_main.tex:1503 "(recall that $\alpha_{\text{hidden}} = 1$ by \cref{ass:alignment})"; :975 "Assume $\omega_{\text{hidden}} = 1 / 2$ (no alignment)"; :1516 "$\eta_{\text{hidden}} \asymp L^{\alpha - 1} N^{-1}$"; reparametrization.tex:51 "$\widthcor^{-3 / 4}$" | genuine inconsistency (mis-cited assumption; width exponent of the depth lemma is the full-alignment one) | no | M | The depth lemma's proof takes the update-alignment exponent α_hidden = 1, citing an assumption that fixes a different exponent (ω_hidden = ½), so its N⁻¹ width factor is the full-alignment case, while the recommended rule uses N^{−3/4}. |
| normalized_lr_transfer-9a-2 | same | depth lemma vs ν GPT implementation (9a.2) | reparametrization.tex:345-350 "roughly corresponds to $\depthalph = 1$ (at least at initialization)" | ambiguity (stated by paper) | no | DNM | — |
| normalized_lr_transfer-9a-3 | same | Depth-μP column applied to experiment? (9a.3) | — | ambiguity | no | DNM | — |
| normalized_lr_transfer-9a-4 | same | mid alignment chosen for transfer (9a.4) | — | differing assumption (methodology) | n/a | DNM | — |
| normalized_lr_transfer-9a-5 | same | commented TeX | — | n/a | n/a | DNM | — |
| P11_ONE_STEP_LR (references.py:622) | internal note p11 (`docs/research/fuzz_report.md:302`), not a paper | engine refuses fixed-A family | — | not a paper claim | n/a | DNM | — |

Counts (87 rows; one row joins the finding and the Lean claim):
- **Genuine error or inconsistency: 13.** adaptive_sde 9a-2 and 9a-5; critical_batch 9a-1, 9a-3 and 9a-4; scg_batch
  9a-1, 9a-2, 9a-3, 9a-7 and 9a-12; mup_lr_proof 9a-4 and 9a-6; normalized_lr_transfer 9a-1.
- **Typo or notation slip: 36.**
- **Differing assumption, convention or scope (not an error): 14.**
- **Ambiguity: 20.**
- **Our misreading: 1.** Partial: the "24 hours" in adaptive_sde 9a-10.
- **No claim or not a paper: 3.**

Safety: H 3, M 10, DNM 74.

#### Corrections to our files

- `docs/papers/adaptive_sde.md` 9a.10: "the main text says 24 hours [sqrt_scaling:112 comment, appendix_sqrtscaling_exps:30-31]" is unsupported; "hours" occurs only at appendix_sqrtscaling_exps.tex:178 and :212, both "48". Keep only the "RoBERTa-large" copy slip in the GPT caption.
- `docs/papers/adaptive_sde.md` 9a.5: upgrade "SUSPECTED" to verified: rmsprop_sde.tex:77 and adam_sde.tex:68 state `u ≥ exp(−c₂t)u₀ ≥ u_min` with u_min = 2^{−c₂T}u₀, which is false for c₂T > 0. 9a.8's line refs are stale: the RMSprop/ε captions are appendix_sqrtscaling_exps.tex:44, 68, 101 (not :90).
- `docs/papers/token_horizons.md` 9a.1: "VERIFIED, internal contradiction" overstates. The paper itself says small models have larger β and restricts the joint law to ≥ 760M (experiments3.tex:31-33). Only the appendix heuristic (appendix.tex:286) is unqualified. Reclassify as an appendix overstatement.
- `docs/papers/scg_batch.md` 9a.2: add that the theorem caps α itself, `α = min{1, …}` (main_arxiv.tex:1462), and give the clean identity: uncapped α = ε₁ε²/ε₂³, which is exactly 1 at ε₁ = ε₂. Also cite α ∈ (0,1) in Algorithm 1 (main_arxiv.tex:164).
- `docs/papers/mup_lr_proof.md` 9a.3: "VERIFIED" should be "probable". The m^{−L} prefactor follows from γ_ℓ's m^{−1} (theory_second_step.tex:28), but the limit itself was not re-derived. 9a.4 can add a second reason that hypothesis (2) fails: under SP, χ = f⁽⁰⁾ − y is a Θ(1) random variable, so a₁/√n (or a₁/n) cannot converge to a deterministic constant.
- `docs/findings_log.md:3796` ("the TeX itself was not re-read"): it has now been re-read, and the footnote is verbatim at arxiv/setup.tex:8. It gives no SP learning rate for W₀ and V, so the contradiction remains conditional on our reading.
- New observation, not in our files: Power Lines converts Zhang et al.'s law reading both D and B* "in tokens" (power_lines related.tex:142, 158-171: 22.91·5/2048 = 0.0559). That reading reproduces neither Zhang's stated units nor Zhang's forecast table (3758 vs 2833 sequences at 30B). Under the table-consistent reading (D in millions of tokens, B* in 512-token sequences), the converted coefficient is ≈ 0.043-0.044, about 8% below Power Lines' own 0.0471, not 19% above it. Worth one line in `docs/papers/power_lines.md` 9a after a referee check.

#### Top 3 most mentionable

1. **critical_batch-9a-3 (informal Corollary 1 range).** The introduction's informal corollary (sections/1-introduction.tex:50) says that "in the regime where the variance error tends to be dominant, we have 0 < c < 1/2" for B*(D) = Θ(D^c). The formal Corollary (5-theory.tex:69-75) gives, for b > a (which 5-theory.tex:82 calls the variance-dominated regime), B* ≍ D^{1 − a/min{b, 2a+1}}. With c = 1 − a/min{b, 2a+1}: if a < b ≤ 2a+1 then c = 1 − a/b, which is < 1/2 iff b < 2a. If b ≥ 2a+1 then c = (a+1)/(2a+1) > 1/2 for every a > 1 (the stated condition a, b > 1, 5-theory.tex:63). Counterexample: a = 2, b = 10 gives c = 0.6. The correct informal range is 0 < c ≤ (a+1)/(2a+1) < 2/3, with c < 1/2 exactly when a < b < 2a. The qualitative message (CBS grows with data) is unaffected.

2. **critical_batch-9a-1 (units of D).** The appendix forecast table (sections/appendix.tex:180-215) states "B* = 22.91 × D^{0.47} where ... data size D is in billions" and lists 30B tokens → B* = 2833.31 (log₂ 11.47). With D = 30 the law gives 22.91·30^{0.47} = 113. With D = 3×10⁴ (millions) it gives 2912 at exponent 0.47 and 2862 at 0.4683, within about 1% of the table; at 120B it gives 5478 vs the table's 5415.5. The model-size law 93.20·N^{0.47} with N in millions (3-methods.tex:30) is consistent with D = 20N in millions (22.91·20^{0.47} ≈ 93.7). So D is in millions of tokens. The referee check is one line of arithmetic from the quoted caption and row.

3. **mup_lr_proof-9a-4 (SP scaling in the no-transfer theorem).** The setup (arxiv/setup.tex:24-27) uses SP with W_ℓ ∼ N(0, 1/n), V ∼ N(0, 1/n) and μP with V ∼ N(0, 1/n²), both with c = 0. The paper's own one-step expansion (theory_first_step.tex:48) is φ₁ = −χ Σ_ℓ ‖b_{ℓ+1}‖²‖a_{ℓ−1}‖². Under SP, ‖V‖² → 1 and each Wᵀ preserves expected squared norm, so ‖b‖² = Θ(1). With ‖a‖² ≈ n‖x‖²/d, φ₁ = Θ(n). Under μP, ‖b‖² = Θ(1/n) and φ₁ = Θ(1), so the SP amplification is n, not the √n claimed at theory_first_step.tex:131 and proofs.tex:256. The paper's own simulation reports an SP optimal-LR decay "closer to n^{-1}" (theory_first_step.tex:141), which matches. Consequence: hypothesis (2) of `lemma:sp_convergence` (proofs_general.tex:254: a₁/√n → nonzero deterministic constant) fails. It also fails for a second reason: χ is random at SP init. So the proof of `thm:std-noHP` does not go through as written, although its conclusion is not refuted in the frozen-endpoint setting.

Runner-up: scg_batch-9a-1. The global A1 + A3 combination (main_arxiv.tex:188, 208) holds only for constant functions. The argument: f* ≤ f − ‖∇f‖*²/(2L) along an LMO step, so ‖∇f‖* ≤ √(2Lh). Then A3 gives h ≤ 2L/μ² everywhere. Along the unit-speed Euclidean ascent flow, ḣ = ‖∇f‖₂ ≥ ‖∇f‖*/ρ ≥ μh/ρ, so h grows exponentially: a contradiction unless h ≡ 0. This is rigorous but needs context: the paper itself notes the bounded-domain link (main_arxiv.tex:229), and the proof uses the assumptions only on the iterates' ball (main_arxiv.tex:1378-1381).


<!-- part: arch_misc -->
### Paper-error audit: cluster `arch_misc`

TeX fetched to `references/arxiv/<id>vN/` (all gzipped tarballs, none PDF-only). Latest = cited version for every paper
except hybrid_ssm_transfer (cited v1, latest v2; both checked, quotes from v1 unless noted, v2 differences stated).
Versions: weight_sharing 1902.04760 v3; hybrid_ssm_transfer 2610.01172 v1+v2; mup_moe 2508.09752 v2; moe_mss
2605.14200 v1; lora_plus 2402.12354 v2; dit_mup 2505.15270 v3; fslr 2502.17405 v2; precond_transfer 2512.05620 v2;
second_order_mup 2312.12226 v2; width_depth_commute 2302.00453 v2; commutative_width_depth 2310.01683 v1;
hyper_connections 2409.19606 v3; mhc 2512.24880 v2.

Other sources searched: `tests/references.py` KNOWN_DISAGREEMENTS (only the two MSSP router-eps entries and the
Moonlight entry citing Qiu et al. touch this cluster), `docs/findings*.md` (no entry says one of these papers is wrong),
Lean claims / `formal/` (no counterexample or claim cites these papers), PRs #408-#428 (all TP1-TP4b; none mention
1902.04760 or any other paper here).

Safety key: H = high, M = medium, X = do not mention. "Fixed?" = fixed in latest version.

#### Table

| ID | Paper (arXiv, versions) | Our claim (where) | Source quote (file:line) | Class | Fixed? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| weight_sharing-9a-1 | 1902.04760 v3 | NTK 2nd form drops $(\sigma_w^{L+1})^2$ (`weight_sharing.md` 9a.1) | toolkit_wide_DNN.tex:1142 `\Pi^{L}\defeq(\sigma_w^{L+1})^2`; :1170-1172 second form `\bigodot_{m=l}^{L}\Vt\phi'(\Sigma^m)` with no $\Pi$ | genuine error (missing constant factor; forms agree only at $\sigma_w^{L+1}=1$) | no | M | The NTK formula's expanded second form omits the readout-variance factor $(\sigma_w^{L+1})^2$ carried by $\Pi^L$ in the first form. |
| weight_sharing-9a-2 | 1902.04760 v3 | input var $(\sigma_w^1/n^0)^2$ should be $(\sigma_w^1)^2/n^0$ (9a.2) | :1194 `\Gaus(0, (\sigma_w^1/n^0)^2)` vs :1121 `(\sigma_w^1)^2\f 1 {n^0}\sum x_i x'_i` | typo | no | X | A proof states the input-weight variance as $(\sigma_w^1/n^0)^2$ where $(\sigma_w^1)^2/n^0$ is needed. |
| weight_sharing-9a-3 | 1902.04760 v3 | pooling corollary divides by $\sigma_w$ not $\sigma_w^2$ (9a.3) | :1377,1383 `\f{\Sigma^{L}_{ab}+...}{\sigma^L_w}` vs :1166 `{(\sigma_w^l)^2}` | typo | no | X | The mean-pooling NTK corollary divides by $\sigma_w^l$ where the MLP theorem divides by $(\sigma_w^l)^2$. |
| weight_sharing-9a-4 | 1902.04760 v3 | ResNet $\Sigma^{L+1}$ uses $\Sigma^L$ not $\tilde\Sigma^L$ (9a.4) | :1855-1858 `\Sigma^{L+1}\defeq(\sigma_w^{L+1})^2\Sigma^{L}`; :1835 `f=\f1{\sqrt{n^L}}w^\trsp x^L` | typo | no | X | The residual network's output kernel should be $(\sigma_w^{L+1})^2\tilde\Sigma^L$ (the $x^L$ kernel). |
| weight_sharing-9a-5 | 1902.04760 v3 | "C* full rank" remark false; "upper" should be "lower" semicontinuity (9a.5) | :468 `...then the $C^*$s are all full rank, implying rank convergence by the upper semicontinuity of rank` | genuine error (side remark; duplicate Nonlin lines give rank-deficient $C^*$) + terminology slip | no | X | A side remark that $C^*$ is always full rank fails for repeated nonlinear lines, and the rank property used is lower, not upper, semicontinuity. |
| weight_sharing-9a-6 | 1902.04760 v3 | tied backward eqs index slips; no theorem licenses tied forward (9a.6) | :2127-2131 LHS `\hgradt t_i\hgradt s_i`, RHS `W_{ji}\hgrad t_j W_{j'i}\hgrad t_{j'}`, `\hgrad t_k\hgrad t_k` | typo + rigor gap | no | X | The weight-tied backward recursion has $t$/$s$ and $i$/$k$ index slips. |
| weight_sharing-9a-7 | 1902.04760 v3 | "for each i, j" (9a.7) | :392 `\gvar^{\cdcin t}_i \sim ... for each $i, j$` | typo | no | X | Stray index $j$. |
| weight_sharing-9a-8 | 1902.04760 v3 | bias term outside the sum (9a.8, SUSPECTED) | :2241-2244 `\sum_{l<L}\la...\ra + \la \Pi^l_{\bullet a,\bullet b}, \Vt\phi'(\Sigma^l)...\ra` | typo (confirmed: $l$ is unbound outside the sum) | no | X | The CNN NTK corollary leaves an $l$-indexed term outside its sum. |
| weight_sharing-9a-9 | 1902.04760 v3 | minus sign in Gaussian conditional mean (9a.9) | :2482 `\mu_1 - K_{12} K_{22}^+ (x_2 - \mu_2)` | typo (standard: plus) | no | X | The Gaussian conditioning formula has a sign typo in the conditional mean. |
| weight_sharing-9a-10 | 1902.04760 v3 | gradient statement normalisation wrong (9a.10) | :1159-1162 `\f{n^L}{n^l}\sum_{i=1}^{n^l}\psi(\{\pdf f{x^l_i}\})\asto\EV\psi(\zeta)`; :1235 `\underline\gvar^l` represents `\pdf f{x^l}\sqrt{n^L}` | genuine error (true only for quadratic $\psi$; $\psi\equiv1$ gives $n^L\to\infty$) | no | M | The gradient-law statement should read $\frac1{n^l}\sum_i\psi(\sqrt{n^L}\,\partial f/\partial x^l_i)$; as printed it holds only for quadratic test functions. |
| weight_sharing-9a-11 | 1902.04760 v3 | pooling NTK is limit of $n^L\cdot$NTK (9a.11, SUSPECTED) | :1313 `f=\f1{n^L}\onev^\trsp x^L`; :1324 backward seed represents `n^{L}\pdf f{x^l}` | genuine error (normalisation omitted; re-derived: NTK $=O(1/n^L)$) | no | X | With a $1/n^L$ mean-pooling readout the NTK vanishes; the corollary's limit is that of $n^L$ times the NTK. |
| weight_sharing-9a-12 | 1902.04760 v3 | recursion range $\{L-2..2\}$ should be $\{L..2\}$ (9a.12) | :1768 `\forall l \in \{L-2, \ldots, 2\}` with base $\gamma_{L+1},\rho_{L+1}$ at :1741 | typo | no | X | The autoencoder recursion's stated index range omits $l=L,L-1$. |
| weight_sharing-9a-13 | 1902.04760 v3 | $\sigma_a^2$ vs $(\sigma_a^l)^2$ (9a.13) | :1853 `+ \sigma_a^2` vs :1840 `(\sigma_a^l)^2` | typo | no | X | Missing layer index. |
| hybrid_ssm_transfer-9a-1 | 2610.01172 v1,v2 | SP $\mathcal N(0,1/\sqrt d)$ vs μP $\mathcal N(0,1/d)$ mix std/variance (9a.1) | s2 02_background.tex:7 `W\sim\mathcal{N}(0, 1/\sqrt{d})`; :8 `\mathcal{N}(0, 1/d)` | notation slip | no | X | The second argument of $\mathcal N$ is a standard deviation for SP and a variance for μP. |
| hybrid_ssm_transfer-9a-2 | 2610.01172 v1,v2 | μP's Frobenius ratio is $\eta/\sqrt d$, not width-independent (9a.2) | 05_analysis.tex:18 `\rho(W)=\|\Delta W\|_F/\|W\|_F`; :20 `Under SP, $\rho=\Ocal(\eta\sqrt{d})$ ...; under naive μP, $\rho=\Ocal(\eta)$ ... width-independent` | genuine error (with Adam entries $\approx$ lr: SP $\eta d/\sqrt d$, μP $(\eta/d)\cdot d/\sqrt d=\eta/\sqrt d$) | no (v2 line unchanged) | M | Under Adam-style steps μP keeps the spectral update ratio $\Theta(1)$, while the Frobenius ratio $\|\Delta W\|_F/\|W\|_F$ the paper uses decays like $d^{-1/2}$. |
| hybrid_ssm_transfer-9a-3 | 2610.01172 v1,v2 | same configs, different losses in two tables (9a.3) | C:35 `$d$=16, $w$=256 & 4.411 & 4.219 & 4.241` vs C:204 `256 & 4.411 & ... & 5.523` | ambiguity (likely reruns; unstated) | no | X | Two appendix tables report different losses for nominally identical runs. |
| hybrid_ssm_transfer-9a-4 | 2610.01172 v1,v2 | "~0.03 nats at both widths" is 0.032 / 0.017 (9a.4) | E:376 `($\sim 0.03$ nats better at both widths)`; E:367-368 `4.209 & \textbf{4.177}`, `4.167 & \textbf{4.150}` | genuine nit | no | X | Table arithmetic nit. |
| hybrid_ssm_transfer-9a-5 | 2610.01172 v1,v2 | +7.7% should be +7.6% / +7.8% (9a.5) | A:211-212 `3.495 & 3.762 & $+7.7\%$`, `3.158 & 3.403 & $+7.7\%$` | our misreading (within rounding of 3-decimal losses: 3.7625/3.4945 = 1.0767) | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-6 | 2610.01172 v1,v2 | anchoring makes scheme LRs differ by a constant (9a.6) | A:142 `all three LRs equal $\eta_{\text{base}}$ ... at the reference width`; A:119 `\eta_{A_{\log}} = \eta_{\text{base}} / N_u` | ambiguity / confound (naive μP's $A_{\log}$ LR unstated) | no | X | The faithful and approximated variants differ at the anchor width by a factor $N_u^{\rm ref}$, not only in exponent. |
| hybrid_ssm_transfer-9a-7 | 2610.01172 v1,v2 | unexplained $\sqrt{N_x}$ in $\eta_B$ (9a.7) | A:120 `\eta_B = \eta_{\text{base}} \sqrt{N_x} / N_u`; A:124 `replaces $\eta_B$'s $\Theta(1/\sqrt{N_u})$ with $\Theta(1/N_u)$` | ambiguity | no | X | Unexplained constant factor. |
| hybrid_ssm_transfer-9a-8 | 2610.01172 v1,v2 | 1.05M attention = full MHA despite "GQA"; "0.9:1" for 0.947 (9a.8) | D:134-136 `1.05M & 2.16M & 3.21M & 3.39M & 0.9:1`; s3:11 `grouped-query attention` | ambiguity (GQA ratio unstated); "0.9:1" part is our misreading (0.947 rounds to 0.9) | no | X | The T-block attention parameter count matches full multi-head attention; the GQA ratio is not stated. |
| hybrid_ssm_transfer-9a-9 | 2610.01172 v1,v2 | four list/number nits (9a.9 a-d) | s4:16 `(\MM, \texttt{MT})` vs B:27 `(\texttt{TM}, \texttt{MT}, \texttt{MM})`; A:204 `3.192` vs D:23 `3.191` | inconsistency nits | (d) yes, v2 A:205 reads 3.191; a-c no | X | Minor list and number inconsistencies. |
| hybrid_ssm_transfer-9a-10 | 2610.01172 v1,v2 | non-monotone AdamW rows (9a.10) | E:197 `4.018 & 9.909 & 5.445`; E:202 `\textit{div} & 4.542` | not an error (uncommented data) | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-11 | 2610.01172 v1,v2 | abstract compresses 2k vs 20k results (9a.11) | s0:3 `near-zero LR transfer gap across widths $256$--$2048$`; C:111-112 gaps 0.70%, 0.97% | not an error | n/a | X | Not an error. |
| hybrid_ssm_transfer-9a-12 | 2610.01172 v1,v2 | "within 0.5% in every cell" false at ε=1e-4; mixed baselines (9a.12) | E:376 `varying $\epsilon$ over $\{10^{-10},10^{-8},10^{-6}\}$ ... $\eta{=}1.0$ stays within $0.5\%$ ... in every cell`; E:377 `$+0.10$ ... $+0.30$` | first half our misreading (sentence is scoped to three ε; all six cells ≤0.48%); second half nit | no | X | Not an error (first half); arithmetic nit (second). |
| hybrid_ssm_transfer-9a-13 | 2610.01172 v1,v2 | min SGD delta is +1.0% not +1.1% (9a.13) | E:211 `delta $+1.1\%$ to $+8.6\%$`; E:204-205 `5.122`, `5.174` | genuine nit (5.1745/5.1215 ≤ 1.0104 even with rounding) | no | X | Table arithmetic nit. |
| mup_moe-9a-1 | 2508.09752 v2 | expert-count figure credited to μP but run under simpleP (9a.1) | :450 `Given our $\mu$P for MoE, the optimal learning rate is preserved`; :634 `run under \textit{simple}P at base width $256$` | inconsistency (caption vs appendix; paper says it does not matter at fixed width) | no | X | A figure caption attributes the expert-count sweep to μP, while the appendix says it ran under simpleP. |
| mup_moe-9a-2 | 2508.09752 v2 | undefined $r^{(\ell)}$ (9a.2) | :548 `\bigl\|\nabla_{r^{(\ell)}}L\bigr\|_2` | typo | no | X | Undefined symbol. |
| mup_moe-9a-3 | 2508.09752 v2 | $L''$ scale claimed from a first-derivative hypothesis (9a.3) | :587 `by \eqref{eq:H_l}, \([L''(y^{(\ell)})]_j=\Theta(n^{-1})\)`; (H$_\ell$) :526-530 is about $\delta_j$ | proof gap (heuristic; Remark :599 sketches it) | no | X | A second-derivative scale is attributed to a hypothesis about first derivatives. |
| mup_moe-9a-4 | 2508.09752 v2 | Step 3 "(1+O(1/n))" contradicts Θ(1) feature change (9a.4) | :619 `change by at most a $(1+O(n^{-1}))$ factor`; :302 `$\Delta h(x)$ ... should be $\Theta(1)$` | genuine error (proof step; the order conclusion may still hold) | no | X | A proof step bounds the one-step change by $1+O(1/n)$, which is inconsistent with the Θ(1) feature updates required. |
| mup_moe-9a-5 | 2508.09752 v2 | Chebyshev variance asserted (9a.5) | :614 `Since \(\operatorname{Var}(\mathbf e_e^\top\delta)=O(n^{-1})\)` | not an error (unproved step) | n/a | X | Not an error. |
| mup_moe-9a-6 | 2508.09752 v2 | garbled sentence; duplicated lead-in (9a.6) | :429 `stability of the under $muP$`; :336-340 | typo | no | X | Typo. |
| mup_moe-9a-7 | 2508.09752 v2 | experiments do not separate router rules (9a.7) | :469 `simple\textit{P} also enables learning rate transfer` | not an error (observation; paper states it) | n/a | X | Not an error. |
| moe_mss-9a-1 | 2605.14200 v1 | table's unembedding std $N^{-1}$ vs derivations' $W_0^4=0$ (9a.1) | arxiv_v1.tex:775-776 `Unemb. Init. Std. & $N^{-1}$`; heur:937 `with the user-specified modification $W_0^4 = 0$`; heur:2105 `standing assumption $W_0^4=0$`; app:563 `we initialize the last layer to zero` | inconsistency (scope: MSSP derived/tested with zero readout init) | no | M | The MSSP tables list a $1/N$ readout init, while the MSSP derivations and experiments use a zero-initialised readout. |
| moe_mss-9a-2 | 2605.14200 v1 | caption $\mathcal N(0,N^{-b})$ should be $N^{-2b}$ (9a.2) | app:433 `share the same initialization $\mathcal{N}(0,N^{-b})$`, matrix-like $b=0.5$ (:440); main:599 `W_0 \sim \mathcal{N}(0,n^{-2b_W})` | notation slip | no | X | Variance vs std notation slip. |
| moe_mss-9a-3 | 2605.14200 v1 | intuitive mechanisms use $u=(W_0^4)^\top\neq0$ (9a.3) | intu:399 `u := (W_0^4)^\top`; :410 `\|u\|_2^2 = \Theta(1/N)` | inconsistency (same as 9a-1) | no | X | Same readout-init inconsistency. |
| moe_mss-9a-4 | 2605.14200 v1 | aggregation multiplier in three forms (9a.4) | main:588 `K^{-\alpha_{\mathrm{agg}}}\sum_{i\in\text{top-K}}`; :603 `n^{-\alpha_{\mathrm{agg}}}\sum_{i=1}^{M}`; :897 `\frac{1}{M}\sum`; :734 `$K^{-1}$` | notation inconsistency | no | X | Notation. |
| moe_mss-9a-5 | 2605.14200 v1 | Jiang et al. comparison caveat differs (9a.5) | main:536 `up to $\epsilon$ scaling and a larger router initialization`; app:465 `up to a larger router initialization` | minor inconsistency | no | X | Minor. |
| moe_mss-9a-6 | 2605.14200 v1 | Result 1 claims uniqueness for Adam, derived heuristically (9a.6) | main:828 `For Adam, the scalings are heuristically derived`; :832-834 `there exists a unique $bcd\alpha$-parameterization` | ambiguity (overclaim of scope) | no | X | Uniqueness for Adam rests on a heuristic derivation. |
| moe_mss-ref-MSSP_ROUTER_gate_adam_eps | 2605.14200 v1 | `references.py` KNOWN_DISAGREEMENTS (MSSP_ROUTER_REGIME_I/III, gate, adam_eps) | main:816 `The input to the update function $\Psi_t$ is $\Theta(1)$ at some $t>0$`; :821 `scales as the layerwise gradient RMS norm` | differing assumption (eps sized at trained vs smallest gradient) | n/a | X | Not a paper error. |
| lora_plus-9a-1 | 2402.12354 v2 | caption optimum has $\eta_A\gg\eta_B$, text says $\eta_B\gg\eta_A$ (9a, bullet 1) | toy_model.tex:71 `$(\eta_A^*, \eta_B^*) = (2.78, 1.29\mathrm{e}{-4})$`; :85 `achieved by a combination of learning rates where $\eta_b \gg \eta_a$` | inconsistency (most likely swapped pair in caption) | no | X | A toy-model caption lists the optimal pair in the opposite order to the text's conclusion. |
| lora_plus-9a-2 | 2402.12354 v2 | toy init has $BA\neq0$ (bullet 2) | additional_exps.tex:15 `A \sim \normal(0, 1/n), B \sim \normal(0, 1.)`; toy_model.tex:16 `the results should in-principle hold for other schemes` | differing assumption (paper hedges) | n/a | X | Not an error. |
| lora_plus-9a-3 | 2402.12354 v2 | $i\in\{1,2\}$ vs "all $i$"; missing symbols (bullet 3) | toy_model.tex:46 `$i \in \{1,2\}$`; app_proofs.tex:23 `for all $i$`; :54 `$\in \{1,2,3\}$`; general_theory.tex:71 `$i \{1,2\}$` | typo | no | X | Typos. |
| lora_plus-9a-4 | 2402.12354 v2 | test loss vs test accuracy (bullet 4) | experiments.tex:57 `selected using the test loss`; :68 `top $4$ runs in terms of test accuracy` | minor inconsistency | no | X | Minor. |
| lora_plus-9a-5 | 2402.12354 v2 | assumption fails at $t=0$ under Init[1] (bullet 5) | app_proofs.tex:85 `at training step $t$, we have $g_A^{t}\underbar{Z}=\Theta(n)$`; :158 `because $A_1 = A_0$` | ambiguity (holds from $t\ge1$) | no | X | Scope of an assumption. |
| lora_plus-9a-6 | 2402.12354 v2 | "~2x speedup" not quantified (bullet 6) | main.tex:153 `finetuning speed (up to $\sim2$X SpeedUp)` | ambiguity (not in TeX text; may be in figures) | no | X | Not checkable from TeX. |
| lora_plus-9a-7 | 2402.12354 v2 | typos (bullet 7) | toy_model.tex:31 `Sine the training`; app_proofs.tex:122 `satisifed` | typo | no | X | Typos. |
| dit_mup-9a-1 | 2505.15270 v3 | abstract omits transfer minimums (9a.1) | arxiv_seed.tex:307 `when some minimum width (e.g. 144), batch size (e.g., 256), and training steps (e.g., 150K) are satisfied` | not an error (stated in body) | n/a | X | Not an error. |
| dit_mup-9a-2 | 2505.15270 v3 | 2.9x vs reported, not reproduced, 7M baseline (9a.2) | :345 `2.9$\times$ faster convergence (2.4M steps) compared to the original DiT (7M steps)`; :1315 `9.62*` | not an error (comparison to published number, marked *) | n/a | X | Not an error. |
| dit_mup-9a-3 | 2505.15270 v3 | "rigorously prove" covers simplified programs (9a.3) | :124 `we rigorously prove that $\mu$P of mainstream diffusion Transformers`; :689 `dimension of attention head ... are 1`; :774 `\psi(...) = k_\alpha q_\alpha v_\alpha` | ambiguity (proof under simplifying Assumption; extension argued by citation) | no | X | The proof covers simplified programs with unit head dimension. |
| dit_mup-9a-4 | 2505.15270 v3 | MMDiT $n_{\rm base}$ ≠ proxy width (9a.4) | :271 `its learning rate is $\eta n_{\mathrm{base}} / n$` | not a paper error (our note) | n/a | X | Not an error. |
| dit_mup-9a-5 | 2505.15270 v3 | base HP $\sigma_W$ vs $\sigma_W^2$ (9a.5) | :212 `($\phi_W$, $\sigma_W$, $\eta_W$)`; :271 `base HPs $\phi_W,\sigma^2_W,\eta$` | notation | no | X | Notation. |
| fslr-9a-1 | 2502.17405 v2 | "monotonically" then "start increasing" (9a.1) | icml2025.tex:423 `fall monotonically for all parameters, except the input embedding layer`; :424 `the hidden layers and input layer eventually start increasing again` | inconsistency (wording) | no | X | Wording. |
| fslr-9a-2 | 2502.17405 v2 | $h_{ni}$ should be $h_{nj}$ (9a.2) | :826 `Z_{ij}^{(\mathbf W^L)} = \Delta W_{ij}^L \frac{1}{\sqrt{NK}} \sum_n \omega_{ni} h^{L-1}_{ni}` | typo | no | X | Index typo. |
| fslr-9a-3 | 2502.17405 v2 | "Module" for Modula (9a.3) | :642 `\textmu{}P ... and Module \citep{large2024...}` | typo | no | X | Typo. |
| fslr-9a-4 | 2502.17405 v2 | garbled "for $=2^4$" (9a.4) | :488 `for example for $=2^4$ and $r=2^5$` | typo | no | X | Typo. |
| fslr-9a-5 | 2502.17405 v2 | bias sums over $n$ vs $K$ (9a.5) | :843 `\sum_{i=1}^n \sigma^2_i = \sum_{i=1}^K` | typo | no | X | Typo. |
| fslr-9a-6 | 2502.17405 v2 | unbalanced parentheses (9a.6) | :540 `$x + f(\text{Norm}(x)$` | typo | no | X | Typo. |
| fslr-9a-7 | 2502.17405 v2 | EMA "decay rate" vs formula (9a.7) | :229 `(1{-}\beta)\mathtt{EMA\_Z2}[\ell] {+} \beta \sum Z^2`; :420 `EMA decay rate of $\beta=0.9$` | ambiguity | no | X | Convention ambiguity. |
| fslr-9a-8 | 2502.17405 v2 | EMAs mix different updates (9a.8) | Alg. 1 :228-231 | ambiguity (methodological) | n/a | X | Not an error. |
| fslr-9a-9 | 2502.17405 v2 | LR-1 update with decoupled WD / ε (9a.9) | :226 `\Delta \mathbf{W}^\ell \leftarrow \tfrac{1}{\eta^\ell}(\mathbf{W}^\ell - \mathbf{W}^\ell_\text{buffer})` | ambiguity | n/a | X | Not an error. |
| precond_transfer-9a-1 | 2512.05620 v2 | Muon embedding/readout $\alpha$ signs inverted (9a.1) | main.tex:434 & :1711 `\eta_\ell(D) = \eta_\mathrm{base} (D/D_\mathrm{base})^{-\alpha_\ell}` ... `when using Muon, $\alpha_\ell = 0$ for hidden layers, $1/2$ for embedding, and $-1/2$ for readout`; :305 Muon `\sqrt{\frac{\dout}{\din}}`; :357 `W\in\R^{\dout\times\din}` (vocab 96 fixed) | genuine error (prose sign slip; Table 1 is right) | no | M | With $\eta\propto D^{-\alpha}$ and Muon's $\sqrt{d_{\rm out}/d_{\rm in}}$ rule, the embedding has $\alpha=-1/2$ and the readout $+1/2$, the reverse of the values printed in the experiment description. |
| precond_transfer-9a-2 | 2512.05620 v2 | $n_{\rm blk}$ never defined (9a.2) | :297 caption `block size $(\bin,\bout)$ and number of blocks $n_\text{blk}$ if using blocking` | our misreading (defined in caption) | n/a | X | Not an error. |
| precond_transfer-9a-3 | 2512.05620 v2 | exponent outside $\Theta$ (9a.3) | :1050 `\eta = \Theta\qty(\tfrac{\dout}{\din})^{1-e_L-e_R}` | typo | no | X | Cosmetic. |
| precond_transfer-9a-4 | 2512.05620 v2 | App. A rules: one ε for Shampoo, no bias correction in SOAP (9a.4) | :712 `(\hat{L}_t + \epsilon I)^{-e_L} M_t (\hat{R}_t+\epsilon I)^{-e_R}`; :724 SOAP `V_t` uncorrected | inconsistency (presentation) | no | X | Presentation. |
| precond_transfer-ref-MOONLIGHT_MUON | 2512.05620 v2 | KNOWN_DISAGREEMENTS (MOONLIGHT_MUON) cites Qiu et al. | :1797-1799 `Muon-Kimi ... both led to poor transfer` | n/a (cites this paper as evidence; no claim it is wrong) | n/a | X | Not a claim about this paper. |
| second_order_mup-9a-1 | 2312.12226 v2 | input-layer derivation prints $d_{A_l}=-1$, $d_{B_L}$ (9a.1) | main.tex:1026-1027 `$(h_0^\top h_0+\rho_A I)^{-e_A} h_0^\top = \Theta(1)$. Therefore, we have $d_{A_{l}}=-1$, $d_{B_L}=2(a_L+b_L)-1$`; Prop :329 `0 & l=1` | typo (should be $d_{A_1}=0$, $d_{B_1}$) | no | X | The input-layer derivation misprints the damping exponents that Proposition 4.1 states correctly. |
| second_order_mup-9a-2 | 2312.12226 v2 | damping set equal to an exponent (9a.2) | :1107 `By setting $\rho_{R_{l-1}} = (a_L+b_L)-1$` | typo | no | X | Typo. |
| second_order_mup-9a-3 | 2312.12226 v2 | input-layer heuristic damping should be $M^{a+b}$, not $M^{(a+b)-1/2}$ (9a.3) | :425 `\rho_{A_{l-1}} := \sqrt{\frac{\mathrm{tr}(A_{l-1})}{M}\frac{M}{\mathrm{tr}(B_l)}\rho'}`; :1238 `\sqrt{\frac{M}{\mathrm{tr}(B_l)}\rho} = \Theta(M^{(a_L+b_L)-1/2})` | our misreading (value follows from :425 with $\mathrm{tr}(A_0)/M=\Theta(1/M)$; only the :1238 display drops that factor, a typo) | no | X | Not an error in the value; the appendix display omits the $\mathrm{tr}(A_0)/M$ factor. |
| second_order_mup-9a-4 | 2312.12226 v2 | index labelling (9a.4) | :240, :329; :1128 `$L_0$ for $l=0$` | notation | no | X | Notation. |
| second_order_mup-9a-5 | 2312.12226 v2 | `\label` for `\ref`; CIFAR10/100 caption; undefined τ (9a.5) | :1173 `Section \label{sec:A-2-1}`; :1730-1731 `ResNet18 on CIFAR10 ... trained ResNet18 on CIFAR100` | typo | no | X | Typos. |
| second_order_mup-9a-6 | 2312.12226 v2 | Shampoo $e$ convention (9a.6) | :251 `(\boldsymbol{L}_l + \rho I)^{-e/2}`; :339 `setting $e_A=e_B=e$ corresponds to Shampoo` | ambiguity (convention) | no | X | Convention. |
| width_depth_commute-9a-1 | 2302.00453 v2 | appendix restatement $\exp(t)$ vs $\exp(t/2)$ (9a.1) | main.tex:903 `v(t,a) = d^{-1}\|a\|^2\exp(t)`; :304, :940 `\exp(t/2)` | typo | no | X | The appendix restatement of Theorem 1 has $\exp(t)$ for $\exp(t/2)$. |
| width_depth_commute-9a-2 | 2302.00453 v2 | $\sup_{1\le t\le1}$ (9a.2) | :828, :921 `\sup_{ 1 \leq t \leq 1}` | typo | no | X | Typo. |
| width_depth_commute-9a-3 | 2302.00453 v2 | identical terms in Lipschitz check (9a.3) | :599 `\frac{1}{\sqrt{n}} \|\phi(x)\| - \frac{1}{\sqrt{n}} \|\phi(x)\|` | typo | no | X | Typo. |
| width_depth_commute-9a-4 | 2302.00453 v2 | asymptotic independence not proved (9a.4) | :311 `the neurons ... become independent in the limit` | proof gap | no | X | Independence is asserted but only marginal convergence is proved. |
| width_depth_commute-9a-5 | 2302.00453 v2 | "identity covariance" for α>1/2 (9a.5) | :292 footnote `yields trivial limiting covariance (identity covariance)` | ambiguity (plausibly "the identity map's covariance", i.e. the input kernel) | no | X | Wording. |
| width_depth_commute-9a-6 | 2302.00453 v2 | $\bar X^k_n$; $K$ vs $\bar K$ (9a.6) | :551 `\leq \bar{K} \|x - x'\|^2`; :564 `\mu^i(t_k, \bar{X}^k_{n})` | typo | no | X | Typo. |
| width_depth_commute-9a-7 | 2302.00453 v2 | $d$ for width $n$; $1\le i\le L$ (9a.7) | :670-674 `$\reals^d$-valued`, `\frac{1}{d} \sum_{i=1}^d`; :388 `$1 \leq i \leq L$` | typo | no | X | Typo. |
| width_depth_commute-9a-8 | 2302.00453 v2 | single-input theorem applied to a pair (9a.8) | :848 `prop:convergence_law_width_uniform_multiple` (two inputs, joint law of $B(a),B(b)$ unspecified); :604 `We omit the proof` | proof gap (milder than our note: a two-input proposition exists) | no | X | The two-input coupling's joint noise law is unspecified. |
| width_depth_commute-9a-9 | 2302.00453 v2 | joint limit only at init (9a.9) | n/a | not an error (note) | n/a | X | Not an error. |
| commutative_width_depth-9a-1 | 2310.01683 v1 | Thm 1's $\sup_{t\in(0,1]}$ against a $t$-free limit is false (9a.1) | main.tex:387-390 `for all $t\in[0,1]$ ... \sup_{t\in(0,1]}\|q_{\lfloor tL\rfloor,n}(a,b)-q^{\zeta}_\infty(a,b)\|_{L_{2}}\le C(n^{-1/2}+\sum\|\alpha^2-\zeta^2\|+\sum_{l\geq L}\zeta_{l}^{2})`; lemma :1162-1165 bounds only index $L$ | genuine error (false for every nonzero ζ; fix: $t=1$, or sup over $t\ge t_0$ with tail from $\lfloor t_0L\rfloor$) | no (single version) | H | Theorem 1 bounds the kernel gap uniformly over $t\in(0,1]$, but its proof, and its truth, cover only the final layer $t=1$ (or $t\ge t_0$ with a $t_0$-dependent tail). |
| commutative_width_depth-9a-2 | 2310.01683 v1 | examples state $n^{-1}$; correct $L_2$ rate is $n^{-1/2}$ (9a.2) | :409 `convergence rate is given by $\bigO(n^{-1}+\sum_{l\geq L}\zeta_l^2)$`; :411 `$\bigO(n^{-1}+L^{-(2\gamma-1)})$`; theorem :390 `n^{-1/2}`; :1028 `\E\|...\|^{2}\leq Cn^{-1}` | genuine error (example rates; $\langle W_{in}a,W_{in}b\rangle/n$ alone has $L_2$ error $\Theta(n^{-1/2})$) | no | M | The examples quote an $n^{-1}$ width rate; Theorem 1 and the proofs give $n^{-1/2}$ in $L_2$ (i.e. $n^{-1}$ for the squared error), and $n^{-1/2}$ is tight already at initialisation. |
| commutative_width_depth-9a-3 | 2310.01683 v1 | product index typos (9a.3) | :675 `\prod_{k=1}^{l}` (should be $l-1$); :611 `\sum_{i=1}^{l}\alpha_{l,L}^{2}`; :364 `\phi(Y_{l}^{i}(a))` | typo | no | X | Index typos. |
| commutative_width_depth-9a-4 | 2310.01683 v1 | Gronwall constant $1+2\alpha^2$ then $1+\alpha^2$ (9a.4) | :750 `(1+2\alpha_{l,L}^{2})`; :755 `\prod(1+\alpha_{k,L}^{2}) \leq 2C_{1}\|\alpha\|_{S}^{2}e^{\|\alpha\|_{S}^{2}}` | genuine (constant only) | no | X | Constant slip; conclusion unaffected. |
| commutative_width_depth-9a-5 | 2310.01683 v1 | Lipschitz constant $L$ missing (9a.5) | :1219 `There exists a constant $L > 0$ such that $\|F(t,z)-F(t,z')\| \leq \|z-z'\|$` | typo | no | X | Typo. |
| commutative_width_depth-9a-6 | 2310.01683 v1 | $q^\zeta$ vs $q$ in recursion (9a.6) | :395 `q_L^\zeta = q_{L-1}^\zeta + \frac12\zeta_L^2 \frac{f(c_{L-1})}{c_{L-1}}q_{L-1}` | typo | no | X | Typo. |
| commutative_width_depth-9a-7 | 2310.01683 v1 | "Commutativity" defined as "universality" (9a.7) | :191-192 `\begin{definition}[Commutativity] ... satisfies universality` | typo | no | X | Cosmetic. |
| commutative_width_depth-9a-8 | 2310.01683 v1 | optimal-scaling lemma has no proof; $\lambda$ free (9a.8) | :477-479 `\begin{lemma}\label{lem:optimal_depth_scaling} The normalized uniform scaling ... is a solution` | ambiguity (unproved) | no | X | Unproved lemma. |
| commutative_width_depth-9a-9 | 2310.01683 v1 | "any polynomially bounded activation" unsupported (9a.9) | :339 footnote `ReLU can be replaced with any polynomialy bounded activation function` | ambiguity | no | X | Not an error. |
| hyper_connections-9a-1 | 2409.19606 v3 | SHC "HC Params(B)" 10x too large (9a.1) | app.tex:25 `$P_{\texttt{extra}}=4\times (4+2) \times 2 \times 16=768$`; :52 `OLMo-1B-SHC$\times$4 & 0.0000077 & 1.17676518` | genuine (table decimal slip; totals and Δ% correct) | no | X | Table arithmetic nit. |
| hyper_connections-9a-2 | 2409.19606 v3 | ablation tables disagree on same models (9a.2) | iclr2025_conference.tex:419 `2.781 & 17.509`; :481 `2.781 & \textbf{17.835}` (bolded though above 17.493, :477) | inconsistency (table) | no | X | Table nit. |
| hyper_connections-9a-3 | 2409.19606 v3 | 0.029 vs 0.030 (9a.3) | :439 `V3 Eval Loss by \textbf{0.029}`; :411 `2.544`, :415 `2.514` | our misreading (within rounding) | n/a | X | Not an error. |
| hyper_connections-9a-4 | 2409.19606 v3 | √n output-std scaling unexplained (9a.4) | :431 `we scale the \texttt{std} of the weights of the output module ... by a factor of $\sqrt{n}$`; init :295-296 `\mathbf{1}_{1 \times n}`, `\mathbf{e}_{n\times n}` (identical rows) | ambiguity (unexplained heuristic) | no | X | Unexplained. |
| hyper_connections-9a-5 | 2409.19606 v3 | Post-Norm "non-trainable HC" is data-dependent (9a.5) | :306 `can be viewed as non-trainable hyper-connections`; :333 `For Post-Norm, the weights depend on the variances and covariance` | not an error (paper states the data dependence) | n/a | X | Not an error. |
| hyper_connections-9a-6 | 2409.19606 v3 | "<15%" vs measured +15.7% (9a.6) | app.tex:93 `For $n=2$, this contributes less than $15\%$`; :104 `+15.7\%` | not an error (formula estimate vs measured total) | n/a | X | Not an error. |
| hyper_connections-9a-7 | 2409.19606 v3 | $\mathbf e_{k \bmod n}$ base; init 0.01 only in code (9a.7) | :296 `\mathbf{e}_{k \bmod n}` | notation | no | X | Notation. |
| mhc-9a-1 | 2512.24880 v2 | finite Sinkhorn iterate called doubly stochastic (9a.1) | main.tex:363 `This process converges to a doubly stochastic matrix ... as $t_{\text{max}} \to \infty$. We choose $t_{\text{max}}=20$`; :542 concedes finite-iteration deviation | not an error (approximation acknowledged) | n/a | X | Not an error. |
| mhc-9a-2 | 2512.24880 v2 | projection operator never defined (9a.2) | :324 `\mathcal{P}_{\mathcal{M}^\mathrm{res}}(\hres{l}) \coloneq \{ \hres{l} \in \mathbb{R}^{n \times n} \mid ...\}` | notation slip (operator defined as a set) | no | X | Notation. |
| mhc-9a-3 | 2512.24880 v2 | "monotonically increase the mixing" unproved (9a.3) | :333 `the repeated application of such matrices tends to increase the mixing of information across streams monotonically` | our overstatement (true in the majorization order: $Px\prec x$ for doubly stochastic $P$) | n/a | X | Not an error. |
| mhc-9a-4 | 2512.24880 v2 | row/column and post-map notation (9a.4) | :173, :234, :188, :194 | notation | no | X | Notation. |
| mhc-9a-5 | 2512.24880 v2 | weight decay on gates unstated (9a.5) | :625 `Weight Decay & 0.1` | ambiguity | n/a | X | Not an error. |

#### Corrections to our files

- `docs/papers/hybrid_ssm_transfer.md` 9a.5: the +7.7% cells are consistent with 3-decimal rounding of the losses
  (3.7625/3.4945 = +7.67%); not a verified error.
- `docs/papers/hybrid_ssm_transfer.md` 9a.8: drop "'0.9:1' for 3.21/3.39 = 0.947" (0.947 rounds to 0.9).
- `docs/papers/hybrid_ssm_transfer.md` 9a.12: the "within 0.5% in every cell" sentence is scoped to ε ∈ {1e-10, 1e-8,
  1e-6} (E:376 opens "varying ε over {10^-10, 10^-8, 10^-6}"), where all six cells are ≤ 0.48%; only the "+0.10 / +0.30"
  baseline nit stands.
- `docs/papers/hybrid_ssm_transfer.md` 9a.9(d): fixed in v2 (A:205 reads 3.191); note sources.txt still cites v1.
- `docs/papers/precond_transfer.md` 9a.2: `n_blk` is defined in words in the `tab:mup` caption [L:297] ("number of
  blocks n_blk if using blocking"); say "defined only in the caption", not "never defined".
- `docs/papers/second_order_mup.md` 9a.3: the printed $M^{(a_L+b_L)-1/2}$ follows from the main-text heuristic [L:425]
  with $\mathrm{tr}(A_0)/M=\Theta(1/M)$ (constant input dimension, $M$ = width); only the [L:1238] display drops the
  $\mathrm{tr}(A_{l-1})/M$ factor. "$\rho_A,\rho_B$ both larger" [L:1242] is then consistent. Reclassify as a display
  typo, not an exponent error.
- `docs/papers/lora_plus.md` 9a bullet 6: the "~2X" claim is in the abstract only [M:153]; the conclusion [M:170] does
  not quantify it.
- `docs/papers/moe_mss.md` 9a.1: "a nonzero $W_0^4\sim N^{-1}$ would change the t=0 gradients" is true but the
  $(W_0^4)^\top$ term would be $\Theta(1/N)$, the same order as $(\Delta W^4)^\top$ at $t\ge1$ [heur:1364]; do not imply
  the table's init changes the scalings, only that it is not what was derived/tested.
- `docs/papers/mhc.md` 9a.1: the paper does not call the finite iterate exactly doubly stochastic; it says the iteration
  "converges ... as $t_{\max}\to\infty$" [363] and discusses the finite-iteration deviation [542]. Not an error.
- `docs/papers/mhc.md` 9a.3: monotone mixing holds in the majorization order (Hardy-Littlewood-Pólya: $Px\prec x$);
  "stated without proof" is fair, but it is a standard true fact.
- `docs/papers/hyper_connections.md` 9a.3: 0.029 vs 0.030 is within rounding of 3-decimal losses. 9a.6: the "<15%"
  follows from the quoted activation formula ($2n/34$); the measured +15.7% is a different quantity, not a contradiction.
- `docs/papers/width_depth_commute.md` 9a.8: a two-input result exists (`prop:convergence_law_width_uniform_multiple`
  [848], and the unproved general theorem [604-607]); the gap is the unspecified joint law of $B(a),B(b)$, not a
  single-input theorem applied to two inputs.
- `docs/papers/weight_sharing.md` 9a.8 and 9a.11 can be upgraded from SUSPECTED: $l$ is unbound outside the sum at
  [2244]; with $f=\frac1{n^L}\mathbf 1^\top x^L$ each layer's NTK term is $\frac{n^l}{(n^L)^2}\cdot\Theta(1)$, so the NTK is
  $O(1/n^L)$ and the printed limit is that of $n^L\cdot\mathrm{NTK}$.

#### Top 3 most mentionable

**1. commutative_width_depth-9a-1 (Hayou & Yang 2023, Theorem 1).** The theorem [main.tex:387-390] states
$\sup_{t\in(0,1]}\|q_{\lfloor tL\rfloor,n}(a,b)-q^\zeta_\infty(a,b)\|_{L_2}\le C(n^{-1/2}+\sum_{l\le L}|\alpha_{l,L}^2-\zeta_l^2|+\sum_{l\ge L}\zeta_l^2)$,
with $q^\zeta_\infty$ independent of $t$ (the paper stresses this, [:401]). Take $\alpha_{l,L}=\zeta_l$ (the paper's own
"decreasing" example [:409]) with $\zeta_1=\zeta_2=1$, $\zeta_l=0$ for $l\ge3$. For $L\ge3$ the right side is $Cn^{-1/2}\to0$.
By `lem:variance` [:651] $\mathbb E[(Y^1_l)^2]=\frac{\|a\|^2}d\prod_{k\le l}(1+\alpha_{k,L}^2/2)$, so at $t=1/L$ (index 1)
$\mathbb E\,q_{1,n}(a,a)=1.5\|a\|^2/d$, while the recursion [:393-397] with $f(1)=1$ gives $q^\zeta_\infty(a,a)=2.25\|a\|^2/d$.
Since $\|X-c\|_{L_2}\ge|\mathbb EX-c|$, the left side is $\ge0.75\|a\|^2/d$ for all $n$. Any $\zeta$ with $\zeta_1\ne0$
breaks it the same way. The proof's Lemma `lemma:infinite_depth_conv_series` [:1162-1165] bounds $|Q_L-Q_\infty|$ only
at index $L$, i.e. $t=1$. Corrected statement: $t=1$, or $\sup_{t\in[t_0,1]}$ with tail $\sum_{l\ge\lfloor t_0L\rfloor}\zeta_l^2$.

**2. precond_transfer-9a-1 (Qiu et al. 2025, Muon width exponents in the experiment description).** The paper sets
$\eta_\ell(D)=\eta_{\rm base}(D/D_{\rm base})^{-\alpha_\ell}$ and writes "when using Muon, $\alpha_\ell=0$ for hidden layers,
$1/2$ for embedding, and $-1/2$ for readout" [main.tex:434, repeated :1711]. Its Table 1 gives Muon
$\eta\propto\sqrt{d_{\rm out}/d_{\rm in}}$ [:305] with $W\in\mathbb R^{d_{\rm out}\times d_{\rm in}}$ [:357], vocabulary fixed at 96
[:434], and treats embedding vectors as $d_{\rm in}=1$, $d_{\rm out}=d_{\rm embd}$ [:1760]. Hence embedding
$\eta\propto D^{1/2}$ ($\alpha=-1/2$) and readout $\eta\propto D^{-1/2}$ ($\alpha=+1/2$). The prose has the signs swapped;
the table (the rule) is right. Whether the experiments followed the table or the prose cannot be told from the TeX, so
present it as a statement slip.

**3. hybrid_ssm_transfer-9a-2 (Seo et al. 2026, Condition 1).** The paper defines $\rho(W)=\|\Delta W\|_F/\|W\|_F$
[05_analysis.tex:18] and states SP gives $\rho=O(\eta\sqrt d)$ while naive μP gives $\rho=O(\eta)$ "width-independent"
[:20] (unchanged in v2). With Adam-like steps (entries of size about the LR, the model behind the SP figure) and hidden
init std $d^{-1/2}$ ($\|W\|_F\approx\sqrt d$): SP with LR $\eta$ gives $\|\Delta W\|_F\approx\eta d$, $\rho\approx\eta\sqrt d$
(matches); μP with LR $\eta/d$ gives $\|\Delta W\|_F\approx\eta$, $\rho\approx\eta/\sqrt d$, which decays with width. μP
keeps the spectral ratio Θ(1) (Yang et al.'s spectral condition), not the Frobenius one. Runner-up for slot 3:
commutative_width_depth-9a-2 (example rates $n^{-1}$ vs the proven, and tight, $n^{-1/2}$ in $L_2$).


<!-- part: lead -->
### Lead: papers outside the clusters (attnres, kimi_k2, kimi_k3)

kimi_k2 and kimi_k3 notes record no paper error (§9a: "No contradiction relevant..."); nothing to audit.

| ID | Paper | Our claim | Source quote | Class | Fixed in latest? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| attnres-9a-1 | AttnRes, arXiv 2603.15031 (v1 = latest, only version) | docs/papers/attnres.md §9a: Block AttnRes compute stated as "O(L^2) to O(N^2)"; each of L layers attends over ≤ N+1 sources, so O(LNd) ("SUSPECTED") | `3-attnres.tex:77` "memory reduces from $O(L)$ to $O(N)$ and computation from $O(L^2)$ to $O(N^2)$"; vs `7-related.tex:28` "a block structure reducing cost from $O(L^2)$ to $O(LN)$" | typo/notation slip (internally inconsistent; the related-work line gives the correct O(LN); O(N^2) holds only per block-boundary query set, not for all L layers) | no (single version) | do not mention | The Efficiency paragraph's O(N^2) depth-attention cost reads as per-token over all layers; counting one query per layer over at most N+1 block summaries gives O(LN), as the paper's related-work section states. |

Correction to our files: `docs/papers/attnres.md` §9a should cite `7-related.tex:28`, where the paper itself states O(LN), and downgrade "SUSPECTED source issue" to "internal inconsistency (the paper's §7 has the right count)". Its anchor "[ar:77-78]" is `3-attnres.tex:77` (one line in v1).

