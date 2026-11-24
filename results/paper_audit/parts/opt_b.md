# Cluster opt_b: paper-error source-quote audit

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

## Corrections to our files (not edited)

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

## Top 3 mentionable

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
