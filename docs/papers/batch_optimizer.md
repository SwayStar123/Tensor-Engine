# The Best Optimizer Depends on Batch Size
arXiv 2610.08975v2 · Xingyu Dang, Kaiyue Wen, Sadhika Malladi (preprint) · source: references/papers/batch_optimizer/arxiv.tex (the only TeX file of the paper's own; it `\input`s `arxiv.bbl`)

Anchor convention: `[tex:N]` = `arxiv.tex:N`. $B'=\kappa B$, $\kappa$ = batch multiplier, $B$ in tokens (examples on CIFAR); the budget $\tau$ is fixed, so steps are $\tau/B$ [tex:281, 896-898]. $\mu,\beta_1,\beta_2$ are retention coefficients; $\lambda$ is decoupled decay.

Fitted vs derived, at a glance:

| item | status |
|---|---|
| SDE rule $\eta'=\kappa\eta$, $\mu'=\mu^\kappa$, $\lambda'=\lambda$ | derived: exact invariance of a model SDE with $\omega$ fixed; its distance to the discrete recursion is an upper bound |
| bound rule $\eta'=\sqrt\kappa\eta$, $\mu'=\mu$, $\lambda'=\lambda$ | derived: minimiser of an upper bound on the Frank–Wolfe gap, exact polar oracle |
| NQM optimizer crossover (SGD vs Newton) | proved (two-dimensional construction, large $T$) |
| $\sqrt B\to B$ lr with curvature-to-noise ratio (CNR) | two limits of a frozen-state "movement ansatz"; exponents measured by tuning |
| local NQM for ideal Muon | exact for the frozen linearisation; error an upper bound under local assumptions |
| best common rules (LLM, CIFAR-5M), optimizer crossovers, branching | empirical |

## 1. Scope and setting

- Question: does one batch-size scaling rule work across settings, and do optimizer rankings survive retuning across batch sizes [tex:229-250]. Optimizer studied for rules: MuonW on hidden matrices, AdamW elsewhere [tex:392-409].
- Axis: batch size at fixed token budget. No width, depth or duration rule of its own (the nanochat study borrows a token-horizon transfer $\eta\propto\tau^{-0.32}$, $\lambda_{\rm M}\propto\tau^{-0.16}$ from two other papers, "not established" [tex:8083-8108]).

## 2. Notation and definitions

- MuonW–AdamW [tex:399-409]: $M_t=\mu M_{t-1}+(1-\mu)G_t$, $\widetilde M_t=\omega M_t+(1-\omega)G_t$ (Nesterov, implementation $\omega=\mu$), $W_{t+1}=(1-\eta_{\rm M}\lambda_{\rm M})W_t-\eta_{\rm M}\mathrm{Orth}(\widetilde M_t)$; AdamW: bias-corrected, $(1-\eta_{\rm A}\lambda_{\rm A})\theta_t-\eta_{\rm A}\widehat m_t/(\sqrt{\widehat v_t}+\epsilon)$ ($\epsilon$ outside the root). $\mathrm{Orth}$ is Newton–Schulz with shape rescaling (12 iterations in the LM runs [tex:2583]).
- "Sample time" $s=kB$ [tex:281]. Per-sample $\gamma_{\rm samp}=\eta/B$, $\rho=-\log\mu/B$ [tex:922-925]. $\gamma_{\rm FW}=\eta_{\rm M}\lambda_{\rm M}$ [tex:461].
- CNR$_i=h_i^2/c_i$ (curvature $h$, single-example noise variance $c$) [tex:629-634].

## 3. Assumptions

- SDE rule (`thm:sde_scaling`): gradient $g+B^{-1/2}z$ with $B$-independent conditional covariance [tex:907]; $\Psi$ twice differentiable (the ideal Muon map is not) [tex:926-928]; globally Lipschitz, linear-growth SDE coefficients; $\omega$ held fixed while $\mu$ changes [tex:937-942]. Approximation bound adds: Gaussian noise, $\|\Sigma^{1/2}\|_F\le S$, global bounds on $D\Psi,D^2\Psi$, bounded momentum lag [tex:993-1020].
- Bound rule (`thm:sfw_gap_bound`): direction map is an exact linear minimisation oracle over a compact convex set $\mathcal C$ (for Muon: spectral ball of radius $a_{\rm shape}/\lambda$) [tex:1137-1176]; $L_{\rm sm}$-smooth loss (convexity not used); unbiased gradient with variance $\le\sigma^2/B$; fixed $\mu,\omega,\lambda$; $0<\gamma_{\rm FW}\le1$ [tex:1188-1201].
- NQM: $L=\frac12\sum h_iw_i^2$, $\widehat g_i=h_iw_i+\sqrt{c_i/B}z_i$, iid Gaussian [tex:610-619].

## 4. Rules

### 4.1 The paper's two Muon candidates (batch, fixed tokens)

| candidate | $\eta_{\rm M}'$ | $\mu'$ | $\lambda_{\rm M}'$ | anchor |
|---|---|---|---|---|
| SDE (invariant) | $\kappa\eta$ | $\mu^\kappa$ | $\lambda$ | [tex:448-450] |
| bound | $\sqrt\kappa\,\eta$ (until $\gamma_{\rm FW}$ caps at 1) | $\mu$ | $\lambda$ | [tex:474-476, 1412-1413] |

Neither is selected: "the best rule depends on the precise training setting" [tex:417-418].

### 4.2 Table 1 (`tab:scaling-recipes`, `tab:five-recipes`): prior and own prescriptions

Cells are target values, as the survey table gives them [tex:1443-1464]; where the main table [tex:333-373] writes an affine moment rule as a power ($\beta^a\approx1-a(1-\beta)$ [tex:385]), the affine source form is shown. "–" = unspecified.

MuonW:

| source (kind) | $\eta'$ | $\mu'$ | $\lambda'$ | anchors |
|---|---|---|---|---|
| Islamov et al. 2603.21191, fixed-budget conversion (invariant) | $\kappa\eta$ | $1-\kappa(1-\mu)$ ($\approx\mu^\kappa$) | $\lambda$ | [tex:334, 1443] |
| Power Lines, Bergsma et al. (invariant; the paper's extension to Muon) | $\kappa^p\eta$ | $\mu$ | $\kappa^{1-p}\lambda$ | [tex:335, 1447] |
| this paper, diffusion (invariant) | $\kappa\eta$ | $\mu^\kappa$ | $\lambda$ | [tex:336, 1450] |
| Cesista & Wen blog, conversion (noise preservation; survey only) | $\kappa\eta$ | – | – | [tex:1449] |
| Shulgin et al. 2603.15958 (bound) | $\sqrt\kappa\,\eta$ | $\mu$ | – | [tex:339, 1453] |
| Bu et al. (bound, convex SGD) | $\sqrt\kappa\,\eta$ | – | – | [tex:340, 1454] |
| this paper, Frank–Wolfe (bound) | $\sqrt\kappa\,\eta$ | $\mu$ | $\lambda$ | [tex:341, 1456] |
| Islamov et al., experiments (empirical lr; $\mu,\lambda$ fixed by design [tex:1479]) | $\eta$ | $\mu$ | $\lambda$ | [tex:344, 1462] |
| this paper, LLM 216-rule selection (empirical, one seed) | $\eta$ | $\mu$ | $\kappa\lambda$ | [tex:345, 1463] |
| this paper, CIFAR-5M 648-rule selection (empirical, one seed) | $\sqrt\kappa\,\eta$ | $\mu$ | $\lambda$ | [tex:346, 1464] |

Adam / AdamW:

| source (kind) | $\eta'$ | $\beta_1'$ | $\beta_2'$ | $\lambda'$ | anchors |
|---|---|---|---|---|---|
| Malladi et al. (SDE; also $\epsilon'=\epsilon/\sqrt\kappa$) | $\sqrt\kappa\,\eta$ | $1-\kappa(1-\beta_1)$ | $1-\kappa(1-\beta_2)$ | – | [tex:358, 1444, 1470] |
| Completed transfer, Mlodozeniec et al. (SDE; same $\epsilon'$) | $\sqrt\kappa\,\eta$ | $1-\kappa(1-\beta_1)$ | $1-\kappa(1-\beta_2)$ | $\sqrt\kappa\,\lambda$ | [tex:359, 1445, 1470] |
| Marek et al. (second-moment memory) | – | $\beta_1$ (empirical choice) | $\beta_2^\kappa$ | – | [tex:360, 1446] |
| Power Lines (invariant; fixed $\beta_i$ empirical [tex:1473]) | $\kappa^p\eta$ (favours $p=0$) | $\beta_1$ | $\beta_2$ | $\kappa^{1-p}\lambda$ | [tex:361, 1447] |
| Compagnoni et al. (loss bound and relative speeds) | $\sqrt\kappa\,\eta$ | $1-\sqrt\kappa(1-\beta_1)$ | $1-\sqrt\kappa(1-\beta_2)$ | $\sqrt\kappa\,\lambda$ | [tex:362, 1448] |
| Cesista & Wen conversion (survey only) | $\kappa\eta$ | – | – | – | [tex:1449] |
| Bu et al. (bound) | $\sqrt\kappa\,\eta$ | – | – | – | [tex:365, 1454] |
| Schaipp et al. (bound) | $\sqrt\kappa\,\eta$ | – | – | – | [tex:366, 1455] |
| Granziol et al. (maximal stable lr, small damping, $B\ll N_{\rm data}$) | $\sqrt\kappa\,\eta$ | – | – | – | [tex:369, 1459, 1608-1610] |
| LLM selection (empirical, one seed) | $\eta$ | $\beta_1$ | $\beta_2^\kappa$ | $\lambda$ | [tex:372, 1463] |
| CIFAR-5M selection (empirical, one seed) | $\sqrt\kappa\,\eta$ | $\beta_1$ | $\beta_2$ | $\lambda$ | [tex:373, 1464] |

Conversion conditions: the Islamov invariant row holds a target suboptimality $\varepsilon$ fixed ($\gamma_{\rm FW}=cB/\tau$, $\alpha=1-\mu=\min\{1,C_\alpha B\varepsilon^2\}$, radius $\propto\log(2\Delta/\varepsilon)$; $0<\kappa(1-\mu)<1$) [tex:1565-1582]; Cesista's blog's own experiments support $\sqrt\kappa$ [tex:1509]; Power Lines preserves $\tau_{\rm PL}=B/(\eta\lambda\tau)$, so $\eta'\lambda'=\kappa\eta\lambda$ [tex:1516-1535].

## 5. Theorems

- **`thm:sde_scaling`** [tex:935-945], proved: $\eta'=\kappa\eta$, $\mu'=\mu^\kappa$, $\omega'=\omega$, $\lambda'=\lambda$ preserves the law of the SDE at matched sample time. **`prop:sde_approximation`** [tex:991-1027]: an $L^2$ bound between discrete and SDE states; its direction term $\mathcal R_B=K\omega(1-\mu)(Q+S/\sqrt B)+\sqrt3Hc^2S^2/(2B)$, $c=1-\omega\mu$, does not vanish with the step count. The implemented $\omega=\mu$ is outside the invariance [tex:454].
- **`thm:sfw_gap_bound`** [tex:1188-1213], upper bound in expectation: $\mathbb E\mathcal G_{\mathcal C}(w_a)\le\frac{B\Delta_1}{\tau\gamma}+L_{\rm sm}D^2\gamma(\frac12+\frac{\omega\mu}{1-\mu})+\frac{D\sigma}{\sqrt B}+\frac{DB\omega}{(1-\mu)\tau}((1-\mu)\frac\sigma{\sqrt B}+\mu\|g(w_1)\|)$. The $\sqrt\kappa$ comes from the first two terms only (steps $\tau/B$); the noise term does not involve $\gamma$ [tex:1399-1409].
- **`thm:nqm_crossover_main`** [tex:701-705; proof 1748-1928]: for every sufficiently large $T$ there exists a 2-D NQM on which optimally tuned SGD beats optimally tuned Newton at $B=1$ and loses at $B=T$, without momentum or with optimally tuned momentum. The proof takes $w_0\sim\mathcal N(0,I_2)$, $H=\mathrm{diag}(1/(T+1),1)$, noise $\mathrm{diag}(1/(4T),0)$ [tex:1752-1754].
- **`thm:local_muon_nqm`** [tex:7791-7806]: linearised at an anchor with full-rank blocks, frozen Gauss–Newton $G_0$ and $P_0=D\Psi(\bar q_0)$, ideal Muon is momentum SGD on $\mathrm{range}\,P_0$ with $\widetilde H=P_0^{1/2}G_0P_0^{1/2}$, noise $P_0^{1/2}\Sigma_0P_0^{1/2}/B$. **`thm:local_muon_error`** [tex:7879-7885]: finite-horizon error bound under local segment assumptions, with a product of transition norms (no contraction assumed or shown). The paper says this proves no branch penalty and does not transfer the SignSGD exponents to Muon [tex:7961].

## 6. Derivation logic / heuristics

- Muon on a $1\times1$ block is sign momentum; the NQM analysis uses SignSGD-M without weight decay [tex:623-624].
- Movement ansatz (heuristic: match mean displacement per sample at a frozen $w$): $\eta(B)/\eta(1)=BA(1)/A(B)$ [tex:2150-2158]. SignSGD-M: $A(B)=\mathrm{erf}\big(hw\sqrt{\frac{1+\mu}{1-\mu}\frac B{2c}}\big)$, so $\sqrt B$ when noise dominates and $B$ when it saturates; momentum moves the crossover, not the limits [tex:2167-2182].
- RMSProp, mean-denominator approximation: $\eta(B)/\eta(1)\approx B\sqrt{(\mathrm{CNR}+1/B)/(\mathrm{CNR}+1)}$, slope $1-[2(1+B\,\mathrm{CNR})]^{-1}$ [tex:2229-2234].
- So "a single scaling exponent" cannot match directions of different CNR [tex:254-256].

## 7. Empirical claims (setups; not targets)

- LM sweep: 12 layers, width 768, FineWeb, $\tau=1.7$B tokens, $B_0=128$K, targets 256K–2M, 216 rules, one seed [tex:2582-2592]; retention "preserved" means $q^{S(B_0)/S(B)}$ [tex:2469-2470]. Best common rule $\eta$ fixed, $\lambda_{\rm M}\propto\kappa$, $\mu,\beta_1$ fixed, $\beta_2$ transported (mean regret 0.00151) [tex:2649-2653]; per batch, $\sqrt\kappa$ lrs win at 256K/512K, fixed lrs with linear decay at 1M/2M [tex:520].
- CIFAR-5M sweep: 648 rules, $B_0=256$, targets 64–4096: best common $\sqrt\kappa$ lrs, fixed decays and moments (mean regret 0.00492), one seed [tex:2505, 2514-2518].
- Both settings keep $\beta_1,\mu$ fixed [tex:525]. The bound family ranks above the SDE family in both (52.1 vs 141.9 of 216; 59.9 vs 347.7 of 648) [tex:2764].
- Tuned NQM exponents, $B=1$–$256$: SignSGD-M ($\mu=0.9$) 0.588 / 0.794 / 0.904 and ansatz 0.591 / 0.911 / 1.000 at CNR 0.001 / 0.03 / 1 [tex:2184, 2211]; RMSProp 0.48 / 0.75 / 1.02 at CNR 0.01 / 1 / 100; SGD 0.96–0.99 [tex:2246-2248].
- Crossover (Modded-NanoGPT, 1.7B tokens, each optimizer retuned by coordinate descent): KL-SOAP-W best at 128K–1M, ShampooW at 2M; endpoints reverse the same way under HyperBall [tex:242, 4618-4622, 4720-4726].
- Branching: $128$K$\to2$M with $\sqrt{16}$ lr; holding the 768 sharpest of ≈85M directions at the small batch removes 35–59.5% of the loss penalty (anchors 1000–9000), a random 768 ≤3% [tex:759-762].
- nanochat: fixed lr, $\lambda_{\rm M}\propto\kappa$ applied to five optimizers [tex:8132-8148].

## 8. Reference code pointers

None for the paper's own experiments. The nanochat study uses `github.com/karpathy/nanochat` commit `ccf4b7f` [tex:7983].

## 9. Notes (ours, not the paper's)

### 9a. Errors / inconsistencies in the paper

1. **VERIFIED, missing daggers.** "the table's dagger marks our conversion" for Bu et al. and Schaipp et al. [tex:1547], but their rows carry none; the only dagger is on Cesista & Wen [tex:1449, 1454-1455].
2. **VERIFIED, the branching run is not the bound-minimization rule in decay.** The text reads the branching as the bound-minimization rule's penalty [tex:763]. That rule keeps $\lambda$ [tex:476], so one 2M step would decay by $\sqrt{16}\,\eta\lambda$; the branch applies decay every base step, keeping decay per token equal to the base run [tex:7688], i.e. $16\,\eta\lambda$ per 2M step. Only the lr follows the rule [tex:7686].
3. **SUSPECTED, noise in branching.** One repeated branch (at 512K, not the tabulated 2M) gave penalties 18.9 and 13.5 ($10^{-3}$ nats) [tex:7718]; several recoveries in `tab:lm_directional_numbers` are of that size (anchor 9000: 16.6 → 10.8) [tex:7738]. The random-subspace control agrees much more closely with the unheld branch [tex:7729-7740].
4. **SUSPECTED, scope of the headline.** "no principled scaling rule for Muon works consistently across training settings" [tex:194] rests on two settings, one seed and one reference configuration each (stated [tex:2767]).

Checked and correct: $\gamma'_{\rm samp}=\gamma_{\rm samp}$, $\rho'=\rho$ and both SDE diffusion variances to first order; the $\gamma$-terms and minimiser of `eq:sfw_gap_bound`; the preconditioned-NQM risk formula; in the crossover proof the Newton bound $1/(8T)$, SGD's $(1+7e^{-2})/(16T)$ and large-batch $1/(2T)$; the three ansatz exponents (recomputed numerically); the RMSProp slope; $\lambda_{\rm M}\propto\tau^{-0.16}$; the local-NQM coordinate change.

### 9b. Against our files

Agreements (checked):

- **SDE rule = our slow class.** Slow Muon takes the slow sign's $1-\beta_1\propto B/D$ and per-step decay $\propto B/D$ (`tests/test_optimizer_references.py:187-193, 208-211`), with lr $\propto B/D$ (`docs/research/adam_clock_rule.md:280`; asserted for slow sign at `tests/test_optimizer_references.py:191-192`), so $\lambda$ fixed: [tex:450], to first order in $1-\mu$.
- **$\sqrt\kappa$ lr and fixed $\mu$** = our fixed-memory rule where derived (Lion, sign, `Dual`, exact-polar Muon: lr $\propto(B/D)^{1/2}$; `docs/research/optimizer_calculus.md:100`, `docs/findings.md:95`, Muon's default is `memory_class=FIXED`, `tensor_engine/calculus.py:2318`; Lion and Muon asserted fixed, `tests/test_optimizer_references.py:202`).
- **CNR transition.** For fixed sign / polar only the $\sqrt B$ end is shipped; the $B$ end ($\eta\propto B/D$, $\lambda\propto1$; no scalar rule in the crossover) is a research note only (`docs/research/adam_clock_rule.md:275-282`, the drift-only rule at line 279), and the engine refuses fixed sign / polar on a mean-dominated scale (fixed-beta stationary response underived). The paper's $\sqrt B$ / $B$ lr limits and "no single exponent" [tex:254-256, 2180] match the note; its regime variable is the SNR $Bw^2\,\mathrm{CNR}$ [tex:2234]. The engine states its family premise in `ISO_HORIZON` (`tensor_engine/sde.py:173-182`).
- Completed transfer's AdamW row = `COMPLETE_D_P_SCHEDULE` along batch (`tests/references.py:312-319`), Malladi's = `docs/papers/adaptive_sde.md:60-61` (the source of our square-root rule, `tests/references.py:308-310`). Power Lines' $\lambda\propto B$ at fixed lr = `docs/papers/power_lines.md:89`.

Engine runs (compiled core): default `MUON` undetermined; slow `Orthogonal` lr $B/D$, wd $1$, $\eta\lambda$ $B/D$, $1-\beta_1$ $B/D$; fixed exact polar and fixed sign: lr $(B/D)^{1/2}$, wd $(B/D)^{1/2}$, $\eta\lambda$ $B/D$, $1-\beta_1$ $1$.

Mismatches:

- **Decay under the bound rule.** Engine (fixed memory, derived cases): $\lambda\propto\sqrt{B/D}$, so decay per step $\propto B/D$, total decay over the run fixed (`docs/research/adam_clock_rule.md:275`; Lion's decoupled decay per step checked against $1/K$, `tests/test_optimizer_references.py:196-198`). Paper's bound rule keeps $\lambda$ [tex:476], so decay over the run $\propto\kappa^{-1/2}$. Differing criterion: $\lambda$ is held by assumption ($\mathcal C$'s radius is $\propto1/\lambda$ [tex:1167]); only $\gamma_{\rm FW}$ is optimised. So $\gamma_{\rm FW}\propto\sqrt\kappa$ in the paper against the engine's $\eta\lambda\propto B/D$ (linear in $\kappa$); the paper holds $\lambda$ by choice [tex:462], and the bound cannot rank $\lambda$, since $\mathcal C$'s radius is $a/\lambda$.
- **SDE rule vs default Muon.** Default Muon is fixed memory (`tensor_engine/calculus.py:2317-2318`), so $\mu'=\mu$, not $\mu^\kappa$; $\mu^\kappa$ is our declared slow class.
- **LLM selection** (fixed lr, $\lambda_{\rm M}\propto\kappa$) has our decay per step but not our $\sqrt\kappa$ lr. In the paper's grid, $\sqrt\kappa$ for $\eta_{\rm M},\lambda_{\rm M},\eta_{\rm A}$ with $\mu,\beta_1$ fixed, $\beta_2$ transported ranks 9 of 216 (mean regret 0.01209) [tex:3525] and is the 512K winner (`tab:muonw_transfer_batch_best`) [tex:2627]; CIFAR keeps $\lambda$. Empirical: a reference, not a target.
- **Adam $\beta_1$.** Our default Adam is slow (`tensor_engine/calculus.py:1408`), so both betas move (`calculus.py:423-426`); the paper's selections keep $\beta_1$ and transport at most $\beta_2$ (our hybrid class, `CLAUDE.md` recipe item 7). Empirical; Marek's row matches hybrid.
- **The open quintic rule** (`docs/todo.md:837-840`, `tests/references.py:687-690`, A10): the paper does not derive it. Its bound rule assumes an exact linear oracle (our exact polar, not the quintic) [tex:1137-1145]; its SDE assumes a $C^2$ map with global bounds and needs no stationary response [tex:926-928, 993-1020]. Its scalar NQM is sign momentum, not the quintic; it suggests $\sqrt\kappa$ is only the noise-dominated end.
- **Related notes:** `docs/papers/scg_batch.md` records the source's parameter choices (§4.1) and the $\beta$ plateau behind the empirical row (`scg_batch.md:118`), not this paper's fixed-$\varepsilon$ batch conversion. `docs/papers/lamb.md:61` ($\sqrt\kappa$) and `lars.md:28` (linear) are not in Table 1; `muon_scalable.md`, `mccandlish.md`, `critical_batch.md` state no Muon batch rule to compare.

Resolution (independent derivation, 2026-12-24): (1) SDE rule (lr $\kappa$, $\mu^\kappa$, $\lambda$ fixed) agrees with slow `Orthogonal` at leading order (Nesterov tied-$\omega$ caveat [tex:454]). (2) Bound rule: lr $\sqrt\kappa$ and fixed $\mu$ agree; decay is a differing assumption (the engine holds $\eta/\lambda$, the noise-equilibrium norm; the paper's own branching run used the engine's decay per token [tex:7688]). (3) NQM: the noise end agrees; saturated end: slow / hybrid Adam agrees ($B/D$), fixed sign / polar is refused (a sound gap; drift-only $\eta\sim B/D$, $\lambda\sim1$ is derivable, unshipped). (4) Quintic Muon: the paper derives nothing; open: the $a,g$ exponents of $b_B,\Gamma_B$ ($2a-g=1$), the $D$ exponent and the mean-dominated end.

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and comment lines omitted); `% [prefix:N]` is the source line number, not TeX.

`arxiv.tex`:

```tex
\multicolumn{4}{@{}l}{\textit{Invariant preservation}} \\ % [tex:333]
\citetalias{islamov2026role} & $\kappa\eta$ & $\mu^\kappa$ & $\lambda$ \\ % [tex:334]
\citetalias{bergsma2025powerlines}\textsuperscript{*} & $\kappa^p\eta$ & $\mu$ & $\kappa^{1-p}\lambda$ \\ % [tex:335]
Ours & $\kappa\eta$ & $\mu^\kappa$ & $\lambda$ \\ % [tex:336]
\citetalias{shulgin2026deriving} & $\sqrt\kappa\,\eta$ & $\mu$ & -- \\ % [tex:339]
\citetalias{bu2026convexdominance} & $\sqrt\kappa\,\eta$ & -- & -- \\ % [tex:340]
Ours & $\sqrt\kappa\,\eta$ & $\mu$ & $\lambda$ \\ % [tex:341]
\citetalias{islamov2026role} & $\eta$ & $\mu$ & $\lambda$ \\ % [tex:344]
LLM & $\eta$ & $\mu$ & $\kappa\lambda$ \\ % [tex:345]
CIFAR & $\sqrt\kappa\,\eta$ & $\mu$ & $\lambda$ \\ % [tex:346]
\citetalias{malladi2022sdes} & $\sqrt\kappa\,\eta$ & $\beta_1^\kappa$ & $\beta_2^\kappa$ & -- \\ % [tex:358]
\citetalias{mlodozeniec2025completed} & $\sqrt\kappa\,\eta$ & $\beta_1^\kappa$ & $\beta_2^\kappa$ & $\sqrt\kappa\,\lambda$ \\ % [tex:359]
\citetalias{marek2025smallbatch} & -- & $\beta_1$ & $\beta_2^\kappa$ & -- \\ % [tex:360]
\citetalias{bergsma2025powerlines} & $\kappa^p\eta$ & $\beta_1$ & $\beta_2$ & $\kappa^{1-p}\lambda$ \\ % [tex:361]
\citetalias{compagnoni2025adaptive} & $\sqrt\kappa\,\eta$ & $\beta_1^{\sqrt\kappa}$ & $\beta_2^{\sqrt\kappa}$ & $\sqrt\kappa\,\lambda$ \\ % [tex:362]
\citetalias{bu2026convexdominance} & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:365]
\citetalias{schaipp2025surprising} & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:366]
\citetalias{granziol2022learningrates} & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:369]
LLM & $\eta$ & $\beta_1$ & $\beta_2^\kappa$ & $\lambda$ \\ % [tex:372]
CIFAR & $\sqrt\kappa\,\eta$ & $\beta_1$ & $\beta_2$ & $\lambda$ \\ % [tex:373]
\begin{aligned} M_t &= \mu M_{t-1}+(1-\mu)G_t, & \widetilde M_t &= \omega M_t+(1-\omega)G_t,\\ m_t &= \beta_{1,\rm A}m_{t-1}+(1-\beta_{1,\rm A})g_t, & v_t &= \beta_{2,\rm A}v_{t-1}+(1-\beta_{2,\rm A})g_t^{\odot2},\\ \widehat m_t &= m_t/(1-\beta_{1,\rm A}^{t}), & \widehat v_t &= v_t/(1-\beta_{2,\rm A}^{t}). \end{aligned} % [tex:403]
\begin{aligned} W_{t+1} &= (1-\eta_{\rm M}\lambda_{\rm M})W_t-\eta_{\rm M}\operatorname{Orth}(\widetilde M_t),\\ \theta_{t+1} &= (1-\eta_{\rm A}\lambda_{\rm A})\theta_t-\eta_{\rm A}\widehat m_t/(\sqrt{\widehat v_t}+\epsilon). \end{aligned} % [tex:406]
Neither theoretical prescription identifies a rule that is best in both settings. % [tex:418]
\eta_{\rm M}^{(\kappa)}=\kappa\eta_{\rm M},\qquad \mu^{(\kappa)}=\mu^\kappa,\qquad \lambda_{\rm M}^{(\kappa)}=\lambda_{\rm M}. % [tex:450]
\eta_{\rm M}^{(\kappa)}=\sqrt{\kappa}\,\eta_{\rm M},\qquad \mu^{(\kappa)}=\mu,\qquad \lambda_{\rm M}^{(\kappa)}=\lambda_{\rm M}. % [tex:476]
Within language modeling, the best scaling rule also changes across target batch sizes within each setting. The best rules use square-root scaling for both learning rates at $256\mathrm K$ and $512\mathrm K$ tokens, but fixed learning rates and linear matrix weight-decay scaling at $1\mathrm M$ and $2\mathrm M$ (\Cref{fig:muonw_transfer_comparison,app:scaling_experiments}). % [tex:520]
The best common rules in both settings keep Adam's first-moment coefficient $\beta_1$ and Muon's momentum coefficient $\mu$ fixed as batch size changes (\Cref{app:scaling_experiments}). % [tex:525]
Specifically, increasing the \emph{curvature-to-noise ratio} (CNR), defined below, shifts the best scaling rule for SignSGD with momentum from approximately square-root toward linear. % [tex:627]
\begin{equation} \lr'=\kappaBatch\lr, \qquad \mom'=\mom^{\kappaBatch}, \qquad \omega'=\omega, \qquad \wdc'=\wdc \label{eq:sde_scaling_rule} \end{equation} % [tex:941]
\frac{B\Delta_1}{\tau\gamma} % [tex:1204]
+L_{\mathrm{sm}}D^2\gamma % [tex:1205]
\left(\frac12+ % [tex:1206]
\frac{\omega\mom}{1-\mom}\right) % [tex:1207]
+\frac{D\sigma}{\sqrt B}\notag\\ % [tex:1208]
\gamma_\star(\kappa B_0)=\sqrt{\frac{c_1\kappa B_0}{\tau c_2}}=\sqrt{\kappa}\,\gamma_\star(B_0). % [tex:1408]
\citet{islamov2026role}\textsuperscript{$\ddagger$} & $\kappa\eta$ & $1-\kappa(1-\mu)$ & $\lambda$ & -- & -- & -- & -- \\ % [tex:1443]
Adam SDE~\citep{malladi2022sdes} & -- & -- & -- & $\sqrt\kappa\,\eta$ & $1-\kappa(1-\beta_1)$ & $1-\kappa(1-\beta_2)$ & -- \\ % [tex:1444]
Completed transfer~\citep{mlodozeniec2025completed} & -- & -- & -- & $\sqrt\kappa\,\eta$ & $1-\kappa(1-\beta_1)$ & $1-\kappa(1-\beta_2)$ & $\sqrt\kappa\,\lambda$ \\ % [tex:1445]
Second-moment memory~\citep{marek2025smallbatch} & -- & -- & -- & -- & $\beta_1$ & $\beta_2^\kappa$ & -- \\ % [tex:1446]
Power Lines~\citep{bergsma2025powerlines}\textsuperscript{*} & $\kappa^p\eta$ & $\mu$ & $\kappa^{1-p}\lambda$ & $\kappa^p\eta$ & $\beta_1$ & $\beta_2$ & $\kappa^{1-p}\lambda$ \\ % [tex:1447]
Loss and relative speeds~\citep{compagnoni2025adaptive} & -- & -- & -- & $\sqrt\kappa\,\eta$ & $1-\sqrt\kappa(1-\beta_1)$ & $1-\sqrt\kappa(1-\beta_2)$ & $\sqrt\kappa\,\lambda$ \\ % [tex:1448]
Heuristic noise preservation~\citep{cesista2025sdcbs}\textsuperscript{$\dagger$} & $\kappa\eta$ & -- & -- & $\kappa\eta$ & -- & -- & -- \\ % [tex:1449]
Our Muon diffusion (\Cref{thm:sde_scaling}) & $\kappa\eta$ & $\mu^\kappa$ & $\lambda$ & -- & -- & -- & -- \\ % [tex:1450]
\citet{shulgin2026deriving} & $\sqrt\kappa\,\eta$ & $\mu$ & -- & -- & -- & -- & -- \\ % [tex:1453]
\citet{bu2026convexdominance} & $\sqrt\kappa\,\eta$ & -- & -- & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:1454]
\citet{schaipp2025surprising} & -- & -- & -- & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:1455]
Our Frank--Wolfe bound (\Cref{sec:convex}) & $\sqrt\kappa\,\eta$ & $\mu$ & $\lambda$ & -- & -- & -- & -- \\ % [tex:1456]
\citet{granziol2022learningrates} & -- & -- & -- & $\sqrt\kappa\,\eta$ & -- & -- & -- \\ % [tex:1459]
\citet{islamov2026role}\textsuperscript{\S} & $\eta$ & $\mu$ & $\lambda$ & -- & -- & -- & -- \\ % [tex:1462]
LLM: $216$-rule selection & $\eta$ & $\mu$ & $\kappa\lambda$ & $\eta$ & $\beta_1$ & $\beta_2^\kappa$ & $\lambda$ \\ % [tex:1463]
CIFAR-5M: $648$-rule selection & $\sqrt\kappa\,\eta$ & $\mu$ & $\lambda$ & $\sqrt\kappa\,\eta$ & $\beta_1$ & $\beta_2$ & $\lambda$ \\ % [tex:1464]
\label{eq:powerline_scaling_family} % [tex:1534]
\eta'=\kappa\eta,\qquad % [tex:1576]
\mu'=1-\kappa(1-\mu),\qquad % [tex:1577]
\lambda'=\lambda. % [tex:1578]
\label{eq:islamov_fixed_budget_transfer} % [tex:1579]
\frac{\eta(B)}{\eta(1)}=\frac{B A(1)}{A(B)}. % [tex:2156]
Since $\mathrm{erf}(x)\approx 2x/\sqrt\pi$ for small $x$ and $\mathrm{erf}(x)\to1$ for large $x$, the response grows as $\sqrt B$ when noise dominates and saturates when signal dominates, so \eqref{eq:nqm_movement_ansatz} interpolates between $\eta\propto\sqrt B$ and $\eta\propto B$. % [tex:2180]
```
