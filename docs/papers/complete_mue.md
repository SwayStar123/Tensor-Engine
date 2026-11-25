# Complete-muE: Optimal Hyperparameter Transfer and Scaling for MoE Models
arXiv 2605.23893v2 · Hongwu Peng, Ohiremen Dibua, Yuanjun Xiong, Yifan Gong, Jin Huang, Lantao Yu, Mamshad nayeem Rizve, Kevin Duarte, Siddharth Iyer, Jianming Zhang, Yan Kang (Adobe Research) [L:121-126] · source: references/papers/complete_mue/neurips_2026.tex (single file; the only `toplevel` entry in 00README.json, no `\input`s; the title is written "Complete-muE" in the TeX [L:82], the note and the abstract also write "Complete muE")

Anchor convention: `[L:N]` = `[tex: neurips_2026.tex:N]`, relative to `references/papers/complete_mue/`. TeX lines starting with `%` are commented out and are not part of the paper; they are not transcribed (this includes an earlier, longer abstract [L:134], a commented-out sentence on Table 2's $F_{a,N}$ [L:365], and commented-out figure summaries). Paper labels are given as `label`; table numbers are by order of appearance in the TeX (tab:unified-moe-cases = Table 1, tab:mue-rules = Table 2, tab:optimizer-rules = Table 3), because the TeX has no explicit numbers. Figures are PDFs; their content is not available in the TeX, so figure claims below are the text's claims about them.

## 1. Scope and setting

- Architecture: transformer blocks whose FFN is either dense or a Mixture-of-Experts (MoE) layer with $N$ routed experts, per-expert hidden width $h$, $a$ activated experts (token-choice top-$a$ routing with normalized routing weights), optional always-active shared experts and group-balanced routing [L:143, L:183, L:230]. Experiments: language-model (LM) and diffusion-transformer (DF) proxies with SwiGLU MLPs, gated attention, AdamW with $\beta_1=\beta_2$ [L:542].
- Optimizer: AdamW only ("a compositional AdamW transfer rule" [L:900]); the derivations use an "AdamW gradient-magnitude-normalized regime" in which positive scalar rescalings of gradients do not change the update [L:232, L:988-992] and an RMSPropW/AdamW SDE proxy [L:1127-1137].
- Scaling axes: backbone width $d$, depth $L$, batch size $B$, duration (token budget $D$), activated experts $a$, total experts $N$ (capacity), granularity (fixed density $s=a/N$), shared experts, group-balanced routing, and dense FFN width $H$ [L:183, L:900].
- What it transfers: tuned initialization and AdamW hyperparameters from a dense FFN reference to any FFN/MoE layout ("tune dense once, transfer to all MoE settings") [L:143, L:147].
- Structure: two "bridges". Bridge I: dense FFN $\leftrightarrow$ Dense MoE by active-width $\mu$P plus a route scale. Bridge II: Dense MoE $\leftrightarrow$ sparse MoE by activated-expert scaling, via expert-side SDE bookkeeping. All other cases (capacity, granularity, shared experts, group-balanced routing, hybrids) are compositions of the two bridges [L:244].
- Proved vs empirical: Bridge I is a derivation of one-step forward-variance and update-size matching [L:972-1024]. Bridge II is an explicit hypothesis ("we hypothesize", "not a strict SDE invariance"), with mild hyperparameter drift expected [L:298, L:305, L:1178-1181]. Batch/duration/depth factors are inherited from CompleteP and Complete(d)P [L:1433]. No theorem environments.

## 2. Notation and definitions

Macros: `\E` = $\mathbb E$, `\Var` = $\mathrm{Var}$ [L:72-73]. `\mathrm{exp}` in subscripts is "expert" not exponential.

Notation table `tab:mue-notation` [L:923-970], transcribed:

| Symbol | Meaning |
|---|---|
| $\rho_d,\rho_H$ | residual/model-width ratio $d/d_\star$ and active-width ratio $H/d$ |
| $\rho_L,\rho_B,\rho_D$ | depth, global batch, and global token-budget ratios relative to the reference model |
| $\rho_{H_a},\rho_N$ | active-width ratio induced by activated experts, $\rho_{H_a}=ah/d$, and total-expert ratio $N/N_\star$ |
| $\rho_B^{\mathrm{exp}},\rho_D^{\mathrm{exp}}$ | expert-side effective batch and expert-token-budget ratios used in the SDE analysis |
| $s$ | routing density $a/N$ |
| $d$ | residual/model width |
| $H$ | effective active FFN width; for Dense MoE, $H=Nh$; for sparse MoE, $H=ah$ |
| $H_\text{tot}$ | total active width of a shared/group-balanced/hybrid block, $H_\text{tot}=\sum_{m\in\mathcal D}H_m+a\sum_{g\in\mathcal G}h_g$ |
| $h$ | per-expert hidden width |
| $\mathcal D,\mathcal G$ | index sets of always-active dense/shared submodules and routed groups in a hybrid block |
| $u(x)$ | FFN hidden activation vector after the up/gate projections |
| $W_\text{up},W_v,W_g$ | FFN/MoE up and gate projections; in MoE the per-expert copies |
| $v_\text{up},\sigma_\text{up},\eta_\text{up}$ | init variance, std and AdamW LR of an up/gate projection; "follow the ordinary backbone-width $\mu$P rule" |
| $q_u,\mu_u$ | second moment and mean absolute value of one hidden coordinate of $u(x)$ |
| $W_\text{down}$ | FFN output / down projection |
| $v_\text{down},\sigma_\text{down}$ | init variance and std of one entry of $W_\text{down}$ |
| $\eta_\text{down}$ | AdamW LR applied to $W_\text{down}$ |
| $N$ | total number of routed experts |
| $a$ | number of activated experts per token; Dense MoE is $a=N$ |
| $\mathcal A(x)$ | selected expert set for token $x$, $\lvert\mathcal A(x)\rvert=a$ |
| $\pi_e(x)$ | normalized routing weight on expert $e$, $\sum_e\pi_e(x)=1$ over the active experts |
| $A(H),A_a$ | output-branch multiplier for active width $H$, and its sparse-MoE specialization at $H_a=ah$ |
| $r_a$ | route scale multiplying the normalized routed sum |
| $F_{a,N}$ | finite-width routing factor $a\,\mathbb E[\sum_{e=1}^N\pi_e(x)^2]$ |
| $W_\text{gate}$ | router projection producing logits $\ell(x)=W_\text{gate}x+b$ |
| $v_\text{gate},\sigma_\text{gate},\eta_\text{gate}$ | init variance, std and LR of the router projection |
| $\eta,\lambda,\epsilon,\beta_1,\beta_2$ | global AdamW LR, weight decay, numerical stabilizer, momentum coefficients |
| $B$ | global token batch per optimizer step |
| $D$ | global training token budget |
| $T$ | number of optimizer steps |
| $B_\text{exp}(a)$ | mean routed-token batch seen by one expert when $a$ experts are activated |
| $D_\text{exp}(a)$ | mean expert-token budget across training, $D_\text{exp}(a)=T\,B_\text{exp}(a)$ |
| $\sigma_\text{exp}(a)$ | per-expert gradient-noise scale in the simplified SDE model; under balanced routing $\propto B_\text{exp}(a)^{-1/2}$ |
| $\sigma_0(a)$ | effective SDE signal-to-noise parameter, $\sigma_0(a)=\eta\,\sigma_\text{exp}(a)$ |
| $H_\text{SDE}$ | SDE integration horizon, $H_\text{SDE}=T\eta^2$ |
| $L$ | number of residual layers |

Further definitions:
- $\rho_d=d/d_\star$, $\rho_L=L/L_\star$, $\rho_B=B/B_\star$, $\rho_D=D/D_\star$ with $D=TB$ [L:183]. A star marks the reference (dense proxy). $\rho_H=H/d$, $\rho_{H_a}=ah/d$, $\rho_{H_\text{tot}}=H_\text{tot}/d$ are expansion ratios relative to the *current* $d$ [L:932-934, Table 2].
- **Unified formulation** (Eq. `eq:unified-moe`) [L:186-191]:
$$y(x)=A(H_\text{act})\sum_{i=1}^Mg_i(x)\,o_i(x),\qquad o_i(x)=W_\text{down}^{(i)}u_i(x),$$
$H_\text{act}$ the hidden width active on token $x$. In MoE blocks $\pi_i(x)\ge0$ and $\sum_{i\in\mathcal A(x)}\pi_i(x)=1$ [L:192].
- **Table 1** `tab:unified-moe-cases` [L:194-228] (how Eq. `eq:unified-moe` specializes):

| Case | Choice of $g_i(x)$ | Active width $H_\text{act}$ | Route scale |
|---|---|---|---|
| Dense FFN [L:211] | one always-active dense block ($M=1$), $g_1(x)=1$ | $H$ | $1$ |
| Dense MoE [L:216] | all experts active ($a=N$), $g_i(x)=r_N\pi_i(x)$, $\sum_{i=1}^N\pi_i(x)=1$ | $Nh$ | $r_N=N$ |
| Sparse MoE [L:221] | top-$a$ routed experts, $g_i(x)=r_a\pi_i(x)\mathbf 1\{i\in\mathcal A(x)\}$, $\lvert\mathcal A(x)\rvert=a$ | $ah$ | $r_a=a$ |

- Routed expert tokens under balanced routing: $B_\text{exp}(a)\approx B\,a/N$, $D_\text{exp}(a)\approx TB\,a/N$ [L:143, L:294-296, L:1097-1099].
- **SDE objects** (Eq. `eq:expert-sde-objects`, `eq:global-sde-objects`) [L:1140-1146, L:1474-1480]: $\sigma_0:=\eta\,\sigma_\text{exp}(a)$ (global: $\eta\,\sigma_\text{noise}$), $\widetilde\lambda:=\lambda/\eta$, $H_\text{SDE}:=T\eta^2$; continuous time step $\Delta\tau=\eta^2$ [L:1138].
- **Token-choice routing:** each token independently selects its $a$ highest-scoring experts; the active width $H_a=ah$ is deterministic [L:230].
- **Grouped routing:** "groups are used for balanced routing selection only", with global normalization $\sum_{g,e}\pi_{g,e}(x)=1$ and a global route scale $r=a$ [L:456, L:1341].

## 3. Assumptions

None are labelled as such. Conditions the derivations use:

- **Adam scale invariance** (Eq. `eq:adamw-normalized`) [L:986-993]: $\Delta W_\text{down}=-\eta_\text{down}\mathcal P(G_\text{down})$, $\mathcal P(cG)\approx\mathcal P(G)$ for $c>0$; so one-step functional updates depend only on explicit forward multipliers. Used for the route scale ($r_a\pi_e(x)$ scalar in the expert gradient is removed) [L:1054-1058] and the output multiplier.
- **Forward/update scale model** [L:993-997]: $\mathrm{Var}[y_i(x)]\asymp c_H^2Hv_\text{down}q_u$ and $\mathbb E|\Delta y_i(x)|\asymp c_H\eta_\text{down}H\mu_u$ (update adds coherently over $H$ hidden coordinates); independence and zero-mean initialization across experts for forward variance [L:1045, L:1386].
- **Matching target:** the "unit-expansion dense companion at the same backbone width $d$" [L:249, L:998].
- **Up/gate projections and router readout** follow ordinary backbone-width $\mu$P ("tensors whose fan-in is controlled by $d$") [L:232, L:1011-1024].
- **Approximate load balancing** for $B_\text{exp}(a)\approx Ba/N$ [L:291, L:1094]; imbalanced routing handled to first order only [L:1208-1255].
- **Token-choice routing** (not expert-choice) so active width is deterministic [L:230].
- **Hypothesis (Bridge II)** [L:298, L:1180-1181]: "Following the approximation philosophy of Complete(d)P, we hypothesize that after the layer-level matching of Eq. `eq:sparsity-transfer`, the combined expert-side correction $\eta'\approx\eta\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}$ captures the dominant LR/WD effect." The paper says activated-expert transfer is not an exact SDE invariance [L:1178].
- **Simplified SDE proxy:** per-expert gradient $g_t^{(e)}(a)=\bar g^{(e)}+\sigma_\text{exp}(a)\xi_t^{(e)}$, $\xi\sim\mathcal N(0,I)$ (Eq. `eq:expert-noise-model`) [L:1120-1126]; update $\vartheta_{t+1}=\vartheta_t-\eta(g_t/\sigma_\text{exp}+\lambda\vartheta_t)$ (RMSPropW/AdamW proxy, Eq. `eq:expert-rmsprop-iter`) [L:1127-1137]; global version $\sigma_\text{noise}\propto B^{-1/2}$ [L:1444-1451].
- $F_{a,N}\approx1$: "usually close to one at initialization" [L:1073]; "normally $F_{a,N}$ can be set to 1 for sigmoid routing" [L:267]; "can be set to 1 for most cases" [L:287]. For hybrids a single global $F\approx1$ [L:1391].
- Depth, batch and duration factors are taken from CompleteP / Complete(d)P and not re-derived [L:510, L:1433].

## 4. Rules / parameterization tables

### 4.1 Bridge I: dense active-width rule, Eq. `eq:equivalent-mup` [L:249-258]

At fixed backbone width $d$:
$$A(H)=\frac dH,\qquad\sigma_\text{down}(d,H)=\left(\frac Hd\right)^{1/2}\sigma_\text{down}^{(1)}(d),\qquad\eta_\text{down}(d,H)=\eta_\text{down}^{(1)}(d).$$
$\sigma_\text{down}^{(1)}(d)$ and $\eta_\text{down}^{(1)}(d)$ are the values for the unit-expansion ($H=d$) dense companion at width $d$. "Backbone-width changes compose with ordinary $\mu$P factors" [L:258]. ABC form (Eq. `eq:ffn-abc`) [L:998-1006]: $A_H=c_H=d/H$, $B_H^2=v_\text{down}(d,H)=\frac Hd v_\text{down}^{(1)}(d)$, $C_H=\eta_\text{down}(d,H)=\eta_\text{down}^{(1)}(d)$.

Up/gate projections (Eq. `eq:ffn-up-mup`) [L:1011-1017]: $\sigma_\text{up}(d)=\rho_d^{-1/2}\sigma_{\text{up},\star}$, $\eta_\text{up}(d)=\rho_d^{-1}\eta_{\text{up},\star}$; "the same rule applies componentwise to gated MLP projections". Router readout (Eq. `eq:router-standard-mup`) [L:1018-1024]: $\sigma_\text{gate}(d)=\rho_d^{-1/2}\sigma_{\text{gate},\star}$, $\eta_\text{gate}(d)=\rho_d^{-1}\eta_{\text{gate},\star}$.

### 4.2 Route scale, Eq. `eq:route-scale-main` [L:262-267]

$r_a=a$ ($r_N=N$ for Dense MoE); "Normalized routing, however, averages expert outputs and would shrink the update by $1/a$". Exact forward matching would use (Eq. `eq:route-scale-exact`) [L:1068-1072]
$$r_a^{\text{exact-fwd}}=\frac a{\sqrt{F_{a,N}}},\qquad F_{a,N}=a\,\mathbb E\Big[\sum_{e=1}^N\pi_e(x)^2\Big]$$
(also "one may additionally multiply either $r_a$ or $\sigma_\text{down}$ by $F_{a,N}^{-1/2}$" in a commented-out line [L:365], not part of the paper). The main rule keeps $r_a=a$ [L:1073].

### 4.3 Bridge II layer-level rule, Eq. `eq:sparsity-transfer` [L:276-287]

For total experts $N$ and per-expert width $h$ fixed:
$$A_a=\frac d{ah},\qquad r_a=a,\qquad\sigma_\text{down}(d,a)=\left(\frac{ah}d\right)^{1/2}\sigma_\text{down}^{(1)}(d),\qquad\eta_\text{down}(d,a)=\eta_\text{down}^{(1)}(d).$$
"Thus a sparse MoE is matched to the dense companion through its active width, not through its total expert count. If $d$ also changes, the same ordinary backbone-width factors are multiplied on top" [L:287].

### 4.4 Table 2 `tab:mue-rules` (layer-level rules) [L:366-448]

Caption: "Complete-muE layer-level rules." Columns: Case | What is transferred | Multiplier $A$ | Route $R$ | Init std | LR. A dash means no entry.

| Case [L] | What is transferred | $A$ | $R$ | Init std | LR |
|---|---|---|---|---|---|
| Backbone width [383] | Router readout $W_\text{gate}$, $\rho_d=d/d_\star$ | -- | -- | $\rho_d^{-1/2}$ | $\rho_d^{-1}$ |
| Backbone width [390] | FFN/MoE up & gate projections $W_\text{up},W_v,W_g$ (including per-expert copies in dense and sparse MoE), $\rho_d=d/d_\star$ | -- | -- | $\rho_d^{-1/2}$ | $\rho_d^{-1}$ |
| Dense FFN / gated MLP [397] | Output projection $W_\text{down}$, $\rho_H=H/d$ | $\rho_H^{-1}$ | $1$ | $\rho_d^{-1/2}\rho_H^{1/2}$ | $\rho_d^{-1}$ |
| Dense MoE [404] | All experts active, $a=N$, $\rho_H=Nh/d$ | $\rho_H^{-1}$ | $N$ | $\rho_d^{-1/2}\rho_H^{1/2}$ | $\rho_d^{-1}$ |
| Activated experts [411] | Fixed $(N,h)$, active width $\rho_{H_a}=ah/d$ | $\rho_{H_a}^{-1}$ | $a$ | $\rho_d^{-1/2}\rho_{H_a}^{1/2}$ | $\rho_d^{-1}$ |
| Capacity / total experts [418] | Fixed $(a,h)$; compose Dense-MoE companion transfer and sparsification back to $a$ | $\rho_{H_a}^{-1}$ | $a$ | $\rho_d^{-1/2}\rho_{H_a}^{1/2}$ | $\rho_d^{-1}$ |
| Granularity (fixed $s=a/N$) [425] | Same ratio as Dense-MoE companion transfer, but final sparse active width $\rho_{H_a}=ah/d$ | $\rho_{H_a}^{-1}$ | $a$ | $\rho_d^{-1/2}\rho_{H_a}^{1/2}$ | $\rho_d^{-1}$ |
| Shared / group-balanced / hybrid [432] | Dense/shared branch, $\rho_{H_\text{tot}}=H_\text{tot}/d$ | $\rho_{H_\text{tot}}^{-1}$ | $1$ | $\rho_d^{-1/2}\rho_{H_\text{tot}}^{1/2}$ | $\rho_d^{-1}$ |
| Shared / group-balanced / hybrid [439] | Routed experts (group-balanced selection), $\rho_{H_\text{tot}}=H_\text{tot}/d$ | $\rho_{H_\text{tot}}^{-1}$ | $a$ | $\rho_d^{-1/2}\rho_{H_\text{tot}}^{1/2}$ | $\rho_d^{-1}$ |

Reading instructions in the text [L:480]: identify the active width ($H$ dense, $ah$ sparse MoE, $H_\text{tot}$ hybrid); read $A$, $R$, $\sigma_\text{down}$ from the row; apply the route scale "only to normalized routed sums"; tensors controlled by $d$ (FFN up/gate, router readout) follow ordinary $\mu$P. The table has no weight-decay, $\epsilon$, bias or normalization columns.

### 4.5 Table 3 `tab:optimizer-rules` (global AdamW factors) [L:486-532]

Caption: "Remaining global AdamW transfer used together with Table 2." Applied after the layer-level rule [L:1433].

| Axis [L] | Ratio | Layer multiplier | $\eta,\lambda$ | AdamW $\epsilon$ | $1-\beta_{1,2}$ | Setting / comment |
|---|---|---|---|---|---|---|
| Depth [504] | $\rho_L$ | residual branch $\rho_L^{-1}$ | $1$ | $1$ | $1$ | use standard CompleteP depth-sensitive parameter groups (cites CompleteP) |
| Batch size [512] | $\rho_B$ | -- | $\rho_B^{1/2}$ | $\rho_B^{-1/2}$ | $\rho_B$ | fixed $D$; $T\mapsto T/\rho_B$ |
| Token budget / duration [520] | $\rho_D$ | -- | $\rho_D^{-1/2}$ | $\rho_D^{1/2}$ | $\rho_D^{-1}$ | fixed $B$; $T\mapsto\rho_DT$ |

Footnote row [L:528]: "Combined batch+duration rule: $\eta,\lambda\propto\sqrt{\rho_B/\rho_D}$, AdamW $\epsilon\propto\sqrt{\rho_D/\rho_B}$, $1-\beta_{1,2}\propto\rho_B/\rho_D$."

### 4.6 Composed rule for an FFN/MoE output branch, Eq. `eq:full-composition` [L:1550-1557]

With active-width ratio $\rho_H=H/d$ and backbone-width ratio $\rho_d$:
$$\sigma_\text{down}=\rho_d^{-1/2}\rho_H^{1/2}\sigma_{\text{down},\star},\qquad\eta_\text{down}=\rho_d^{-1}\sqrt{\frac{\rho_B}{\rho_D}}\,\eta_{\text{down},\star},$$
"with the analogous batch/duration factors applied to weight decay, AdamW $\epsilon$, and $1-\beta_{1,2}$ according to Table 3". For tensors controlled only by $d$ (router readout, up/gate) the $\rho_H$ factor is absent [L:1557].

### 4.7 Hybrid, shared, group-balanced block, Eq. `eq:hybrid-general` [L:456-472]

$$y(x)=\frac d{H_\text{tot}}\left[\sum_{m\in\mathcal D}o_m(x)+a\sum_{g\in\mathcal G}\sum_{e=1}^{N_g}\pi_{g,e}(x)\,o_g^{(e)}(x)\right],\qquad H_\text{tot}=\sum_{m\in\mathcal D}H_m+a\sum_{g\in\mathcal G}h_g.$$
Rule steps [L:456]: (1) always-active dense/shared branches contribute active width with no route scale; (2) routed groups use group-balanced selection sharing one global route scale $r=a$ and global normalization $\sum_{g,e}\pi_{g,e}(x)=1$; (3) one common FFN-output ABC parametrization on the total active width $H_\text{tot}$. One shared branch plus one routed group (Eq. `eq:shared-specialization`) [L:466-471]: $y(x)=\frac d{H_\text{tot}}[o_\text{sh}(x)+a\sum_{e=1}^N\pi_e(x)o^{(e)}(x)]$, $H_\text{tot}=H_\text{sh}+ah$. Common init and LR (Eq. `eq:hybrid-init`) [L:1378-1383]: $\sigma_\text{down}(d,H_\text{tot})=\sqrt{H_\text{tot}/d}\,\sigma_\text{down}^{(1)}(d)$, $\eta_\text{down}(d,H_\text{tot})=\eta_\text{down}^{(1)}(d)$; $A_\text{tot}=c_\text{tot}=d/H_\text{tot}$ [L:1357-1366]. Grouped MoE without shared experts: $y=c_\text{tot}\,a\sum_{g=1}^G\sum_{e=1}^{N_g}\pi_{g,e}o_g^{(e)}$, $H_\text{tot}=a\sum_{g=1}^Gh_g$ (Eq. `eq:grouped-moe`) [L:1419-1424]. Worked example [L:1411-1415]: $H_\text{sh}=0.5d$, three routed experts of width $h=0.5d$ active: $H_\text{tot}=2d$, $c_\text{tot}=1/2$, $\sigma_\text{down}=\rho_d^{-1/2}\sqrt2\,\sigma_{\text{down},\star}$ for both shared and routed output weights. The route scale is "one global route scale $r=a$ ... (not per-group)" [L:1428].

### 4.8 Per-parameter data exposure and SDE factors

- Per-expert exposure: $B_\text{exp}(a)\approx Ba/N$, $D_\text{exp}(a)\approx TBa/N$ (Eq. `eq:expert-activated-factors`) [L:292-297]; ratios for $a\to a'$ at fixed $B,T$: $\rho_B^\text{exp}=\rho_D^\text{exp}=a'/a$ [L:298, L:1172-1177].
- Expert-side LR/WD correction (Eq. `eq:expert-general-correction`) [L:1434-1439]: $\eta'\approx\eta\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}$, $\lambda'\approx\lambda\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}$. Exact version for fixed expert-token budget (Eq. `eq:expert-exact-rule`) [L:1161-1167]: $\eta'=\sqrt{\rho_B^\text{exp}}\,\eta$, $\lambda'=\sqrt{\rho_B^\text{exp}}\,\lambda$ (with $\rho_B^\text{exp}=\kappa_B$, $\rho_D^\text{exp}=1$).
- Cancellation for MoE architecture change at fixed global $B$ and $T$ (Eq. `eq:sde-cancel`) [L:299-304]: $\eta'\approx\eta\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}=\eta$, $\lambda'\approx\lambda$. What shifts: $\sigma_0(a')=\sigma_0(a)/\sqrt{\rho_B^\text{exp}}$ [L:305, Eq. `eq:expert-sigma0-drift` L:1202-1205]. The text says "no additional LR/WD multiplier" for activated experts, total experts and fixed-density granularity [L:485 (commented), L:1548].
- Global batch or duration change at fixed architecture ("Case A" in main text, "Case 1/Case 2" in appendix) [L:483, L:1496-1541]: every expert sees the same $\rho_B,\rho_D$, so $\rho_B^\text{exp}=\rho_B$, $\rho_D^\text{exp}=\rho_D$ and the factors of Table 3 apply uniformly to all parameters.
  - Case 1, fixed tokens ($\rho_D=1$, $T'=T/\kappa_B$): $\eta'=\sqrt{\kappa_B}\,\eta=\sqrt{\rho_B}\,\eta$, $\lambda'=\sqrt{\rho_B}\,\lambda$, exact: all three SDE objects preserved (Eq. `eq:global-exact-rule`) [L:1509-1517].
  - Case 2, fixed steps ($\rho_B=\rho_D=\kappa_B$): $\eta'\approx\eta$, $\lambda'=\lambda$, $\sigma_0'=\sigma_0/\sqrt{\kappa_B}$, $H_\text{SDE}'=H_\text{SDE}$ (Eq. `eq:global-approx-rule`) [L:1529-1538]; "approximate rather than exact; the error for $\sigma_0'$ term is of order $|\kappa_B-1|$ in $\sigma_0$".
- Capacity scaling: $B_\text{exp}(N)\approx Ba/N$, $D_\text{exp}(N)\approx TBa/N$, $\rho_B^\text{exp}=\rho_D^\text{exp}=N/N'$ (Eq. `eq:expert-count-batch-duration`) [L:1294-1300]; $\sigma_\text{exp}(N)\propto\sqrt{N/(Ba)}$, $\sigma_0(N)\propto\eta\sqrt{N/(Ba)}$ (Eq. `eq:expert-count-noise`) [L:1301-1306].
- Fixed-density granularity: $B_\text{exp}=Bs$, $D_\text{exp}=TBs$ unchanged when $s$ is fixed [L:451, L:1328-1334].
- Not given: expert-side ($\rho^\text{exp}$-dependent) factors for AdamW $\epsilon$ and $1-\beta_{1,2}$ (only $\eta,\lambda$ are stated for MoE architectural changes); weight decay or $\epsilon$ for any backbone-width ($\rho_d$) or active-width ($\rho_H$) change; any $\epsilon$ factor for the multiplier $A$ or route scale; parameters of the router other than the width rule; norm gains, biases, embeddings, attention (beyond "Table 3: use standard CompleteP groups").

## 5. Theorems, lemmas, propositions, corollaries

No theorem environments. The derivation results in labelled equations are in Section 4. Derivation sketches with the logic of each are in Section 6.

## 6. Derivation logic / heuristics

In the paper's order.

1. **Dense FFN active-width transfer** (App. `app:dense-derivation`) [L:972-1010]: dense branch $y=c_HW_\text{down}u(x)$, $W_{\text{down},ij}\sim\mathcal N(0,v_\text{down})$. Under Adam scale invariance, $\mathrm{Var}[y_i]\asymp c_H^2Hv_\text{down}q_u$ (Eq. `eq:base-forward-scale`) and $\mathbb E|\Delta y_i|\asymp c_H\eta_\text{down}H\mu_u$ (Eq. `eq:base-update-scale`) [L:994-997]. Matching both to the unit-expansion dense companion at the same $d$ gives $c_H=d/H$, $v_\text{down}=\frac Hdv_\text{down}^{(1)}$, $\eta_\text{down}=\eta_\text{down}^{(1)}$.
2. **Dense MoE factorization and route scale** (App. `app:router-derivation`) [L:1026-1089]: routed output $y^\text{MoE}_i=r_a\sum_{e=1}^N\pi_e(x)o_i^{(e)}(x)$ (Eq. `eq:moe-output`); one expert $\mathrm{Var}[o_i^{(e)}]\asymp hv_\text{down}q_u$; forward variance $\mathrm{Var}[y^\text{MoE}_i]\asymp Hv_\text{down}q_u\frac{r_a^2}{a^2}F_{a,N}$ (Eq. `eq:moe-forward`), $H=ah$. Expert gradient $G^{(e)}_{\text{down},i\ell}=r_a\pi_e(x)g_iu^{(e)}_\ell(x)$; Adam normalization removes $r_a\pi_e(x)$, so $\mathbb E|\Delta y^\text{MoE}_i|\asymp r_a\eta_\text{down}h\mu_u$ (Eq. `eq:moe-update`). Matching the dense update at $H=ah$ gives $r_a=a$. Expansion of $F_{a,N}$ around equal active logits $\ell_j=\bar\ell+\delta_j$, $\sum_j\delta_j=0$: softmax $\pi_j=\frac1a+\frac{\delta_j}a+O(\|\delta\|^2)$, $F_{a,N}=1+\frac1a\mathbb E[\sum_{j\in\mathcal A}\delta_j^2]+O(\mathbb E\|\delta\|^3)$ (Eq. `eq:f-softmax-expand`); normalized sigmoid with $\kappa(\bar\ell)=\sigma'(\bar\ell)/\sigma(\bar\ell)$: $\pi_j=\frac1a+\frac{\kappa}a\delta_j+O(\|\delta\|^2)$, $F_{a,N}=1+\kappa^2\frac1a\mathbb E[\sum_j\delta_j^2]+\dots$ (Eq. `eq:f-sigmoid-expand`) [L:1075-1089]. "$F_{a,N}$ remains an order-one constant near one unless the selected logits are already highly separated."
3. **Expert-side SDE** (App. `app:sde-derivation`) [L:1091-1258]: $\sigma_\text{exp}(a)\propto B_\text{exp}(a)^{-1/2}\propto\sqrt{N/(Ba)}$; $\sigma_\text{exp}(a')/\sigma_\text{exp}(a)=1/\sqrt{\rho_B^\text{exp}}$ with $\rho_B^\text{exp}=a'/a$ (Eq. `eq:expert-noise-ratio`) [L:1105-1119]. Euler-Maruyama discretization of $d\Theta^{(e)}_\tau=-\frac1{\sigma_0(a)}\bar g^{(e)}d\tau-\widetilde\lambda\Theta^{(e)}_\tau d\tau-dW^{(e)}_\tau$, $0\le\tau\le H_\text{SDE}$ (Eq. `eq:expert-rmsprop-sde`) [L:1147-1157]; the Brownian coefficient is normalized to 1, the SDE is governed by $\sigma_0(a)$, $\widetilde\lambda$, $H_\text{SDE}$ [L:1158].
   - Reference case (fixed expert-token budget): batch $\times\kappa_B$, steps $/\kappa_B$ gives $\rho_B^\text{exp}=\kappa_B$, $\rho_D^\text{exp}=1$ and the exact rule $\eta'=\sqrt{\rho_B^\text{exp}}\eta$, $\lambda'=\sqrt{\rho_B^\text{exp}}\lambda$ [L:1160-1168].
   - Activated-expert change at fixed $B,T$: both factors $a'/a$. Applying the exact rule would shift the horizon to $H_\text{SDE}'=(a'/a)H_\text{SDE}$ and perturb non-sparse parameters, so no exact invariance is claimed [L:1170-1178].
   - Hypothesis: combined correction $\eta'\approx\eta\cdot\sqrt{\rho_B^\text{exp}}\cdot(\rho_D^\text{exp})^{-1/2}$ (expert batch times iso-horizon duration) (Eq. `eq:expert-combined-rule`) [L:1180-1192] cancels to $\eta$ [L:1193-1200]; the shift left over is $\sigma_0(a')=\sigma_0(a)/\sqrt{\rho_B^\text{exp}}$; larger $a'$ lowers $\sigma_0$ and improves expert-side SNR at fixed horizon, "the direct analogue of the iso-horizon picture in Complete(d)P" [L:1201-1206].
   - Imbalanced routing [L:1208-1255]: realized normalized loads $\ell_t^{(e)}(a)$ with $\sum_e\ell_t^{(e)}=a$, $B^{(e)}_{\text{exp},t}=B\ell_t^{(e)}$, step-dependent $\sigma^{(e)}_{0,t}=\eta\sigma^{(e)}_{\text{exp},t}$; for each expert with nonzero average load under both settings the effective batch and duration factors are equal, $\bar m_{B,e}=\bar m_{D,e}=\bar\ell^{(e)}(a')/\bar\ell^{(e)}(a)$ (Eq. `eq:expert-imbalance-factors`), so the cancellation holds expertwise to first order; fluctuations in $\sigma_{0,t}^{(e)}$ contribute to drift.
4. **Compositions** (App. `app:composition-derivation`) [L:1260-1334]:
   - Capacity $(N,a,h)\to(N',a,h)$: Dense-MoE companions $(N,N,h)$, $(N',N',h)$; step 1 dense width $Nh\to N'h$ via Bridge I ($c^{(1)}=d/(N'h)$, $\sigma^{(1)}_\text{down}=\sqrt{N'h/d}\,\sigma^{(1)}_{\text{down},\star}$, $r_{N'}=N'$); step 2 reverse sparsity $N'\to a$ via Bridge II ($c^{(2)}=d/(ah)$, $\sigma^{(2)}_\text{down}=\sqrt{ah/d}\,\sigma^{(1)}_{\text{down},\star}$, $r_a=a$). Extra dense-width factor reversed by step 2; final rule $A_a=d/(ah)$, $\sigma_\text{down}=\sqrt{ah/d}\sigma^{(1)}_\text{down}$, $r_a=a$ up to $F_{a,N}$. SDE bookkeeping consistent; capacity-noise trade-off: more $N$ raises capacity but lowers per-expert token budget; "not that increasing $N$ must monotonically improve loss" [L:1307].
   - Fixed-density granularity $s=a/N=a'/N'$: $H_a=sNh$, $H_{a'}=sN'h'$ and $H_{a'}/H_a=N'h'/(Nh)$, the Dense-MoE companion width ratio, so it reduces to Dense-MoE width transfer with $r_a=a$, $r_{a'}=a'$; no SDE correction [L:1309-1334].
   - Shared experts [L:1375]: split a dense FFN of width $H_\text{tot}$ into dense blocks of widths $H_\text{sh}$ and $ah$ (both inherit the same output multiplier and init, shared block has no route scale); convert the width-$ah$ block to a Dense-MoE companion with $a$ experts of width $h$ (route factor $a$); apply total-expert transfer $(a,a,h)\to(N,a,h)$.
   - Hybrid forward and update scale [L:1386-1397]: $\mathrm{Var}[y_i]\asymp c_\text{tot}^2v_\text{down}(d,H_\text{tot})q_u(\sum_mH_m+a\sum_gh_gF_g)$ (Eq. `eq:hybrid-forward`) and $\mathbb E|\Delta y_i|\asymp c_\text{tot}\eta_\text{down}(d,H_\text{tot})H_\text{tot}\mu_u$ (Eq. `eq:hybrid-update`), using $r=a$ and $\sum_{g,e}\pi_{g,e}=1$. The $\mu$P justification [L:1377]: if active hidden coordinates were concatenated into one width-$H_\text{tot}$ vector, Eq. `eq:hybrid-general-appendix` is exactly the dense rule (Eq. `eq:ffn-abc`), so separate output projections are a block decomposition.
5. **Global AdamW composition** (App. `app:global-optimizer`) [L:1430-1559]: Table 3 factors are inherited from CompleteP / Complete(d)P and applied after Table 2. Global SDE framework: $g_t=\bar g+\sigma_\text{noise}\xi_t$, $\sigma_\text{noise}\propto B^{-1/2}$; update $\vartheta_{t+1}=\vartheta_t-\eta(g_t/\sigma_\text{noise}+\lambda\vartheta_t)$; $d\Theta_\tau=-\frac1{\sigma_0}\bar g d\tau-\widetilde\lambda\Theta_\tau d\tau-dW_\tau$ (Eqs. `eq:global-noise-model`..`eq:global-rmsprop-sde`) [L:1443-1493]. "Two configurations yield statistically identical optimization trajectories if and only if all three objects match" [L:1494]. Case 1 matching steps (i)-(iii) [L:1509]; Case 2 shows $\sigma_0'=\sigma_0$ and $H_\text{SDE}'=H_\text{SDE}$ cannot both hold at fixed $T$ [L:1529].
6. **Operational recipe** [L:477-483, L:1559]: choose the local FFN/MoE rule from Table 2 (active width, route scale, output init), then compose the global factors of Table 3 (depth groups from CompleteP, batch/duration factor, ε, momentum). "They cover global schedule changes (Case A) but not MoE architectural changes (Case B), which are handled entirely within Table 2."

## 7. Empirical claims

Setup [L:541-551]:
- LM proxy: GPT-NeoX-20B tokenizer, sequence length 2048, width $d=128$, 32 layers, batch size 128, 25k optimizer steps (12.5k and 6.25k runs for duration and batch-size studies). DF proxy: latent diffusion transformer at 512x512, 16x VAE compression, Qwen3-VL text conditioning, $d=128$, batch 256, 100k steps (25k/50k/200k runs for duration and batch studies), flow-matching linear interpolant, velocity prediction. Both: gated attention, SwiGLU MLPs, AdamW with $\beta_1=\beta_2$; DF also AdaLN timestep conditioning [L:542-543].
- Schedule: warmup-stable-decay, 1k warmup for most runs; decay is 20% of 25k/50k runs, 15% of 100k, 10% of 200k. Reported loss is the last-window average: 1k steps for 25k runs, 1.5k for 50k, 2k for 100k/200k. DF reports training loss (single-epoch), LM validation loss [L:545-548].
- MoE notation `XeYa` = X total experts, Y activated; `Zs` shared; `Gg` groups; e.g. `128e8a4g1s`. Unless stated, granularity, capacity, shared-expert and group-balanced studies match the dense unit-expansion active width. Activated-expert sweeps `64e2a`, `64e4a`, `64e8a`, `64e16a` correspond to active-width ratios $0.25,0.5,1,2$ [L:551]. "Each sweep applies Complete-muE first, then varies the base hyperparameter." Routing in the sweeps is normalized sigmoid [L:625]. The number of seeds is not stated in the TeX prose; the figure file names of the 100-step overlap panels contain "seed_avg" with 2 (LM) and 4 (DF) [L:339-341], not described in the text.
- Many minima are broad; the paper focuses on "alignment of the low-loss region rather than the exact best learning rate" [L:536].

Claims:
- **Fig. `fig:activated-experts-scaling`** (sub-figures: LR sweep, WD sweep, init-std sweep, initial training loss; LM and DF) [L:308-347, L:559]: LR, WD, init optima stay broad and aligned across activated-expert counts and between dense and MoE; representative ranges LR $4\times10^{-4}$-$4\times10^{-3}$; WD $0.01$-$0.2$ (LM) and $10^{-4}$-$3\times10^{-2}$ (DF); init std $4\times10^{-4}$-$4\times10^{-2}$ (LM) and $10^{-4}$-$3\times10^{-2}$ (DF). First 100 iterations nearly overlap; larger $a$ lowers attainable loss. "Minor drift, consistent with the non-strict SDE transfer" [L:305, L:559].
- **Fig. `fig:moe-architectural-transfer`** (capacity, granularity, shared-expert, group-balanced, depth, width LR sweeps; LM and DF) [L:561-618, L:625] and **Fig. `fig:ffn-moe-ffn-width-expansion-combined`** (FFN/MoE width LR sweep and initial loss) [L:626-647]: capacity, granularity, shared experts, group-balanced routing, depth, width and active FFN width expansion preserve similar LR optima; capacity/granularity scaling lowers loss; increasing shared experts "consistently leads to higher loss" [L:625]. Total-expert transfer: optimal region stable, "capacity--noise trade-off" [L:362].
- **Fig. `fig:batch-size-transfer-combined`** (fixed iterations; fixed total tokens) [L:649-672]: batch sizes $128$-$1024$; optima stay close at fixed steps ($6.25$k LM, $25$k DF) and fixed samples ($3.2$M LM, $25.6$M DF); at fixed samples the LR in the figure is aligned and scaled using $\rho_D=1$ and $\eta\propto\sqrt{\rho_B}$ (exact); at fixed steps approximate with minor drift.
- **Fig. `fig:fixed-hp-loss-scaling`** [L:676-735, L:674]: dense-tuned AdamW values fixed (LM: LR $=10^{-3}$, init std $=10^{-2}$, WD $=0.1$; DF: LR $=1.6\times10^{-3}$, init std $=2\times10^{-2}$, WD $=10^{-2}$), varying MoE along activated experts, capacity, granularity, depth: consistent loss reduction for LM and DF without retuning.
- **H100 latency benchmark** (Fig. `fig:benchmark-moe-speed`) [L:737-762]: bfloat16, sequence length 40k, input width 4096, "Sonic DCMoE" internal implementation. Capacity scaling fixes expert hidden size 2048 and $k=8$, $E=8$-$256$: 87.8-97.0 ms/step, $1.08\times$-$1.20\times$ the 81.0 ms dense SwiGLU baseline. Granularity scaling fixes active width $h_\text{dim}k=16{,}384$ and $E/k=8$ with $k=2$-$64$: 84.1 to 135.0 ms/step. Dense SwiGLU width scaling 81.0 to 667.6 ms/step before OOM. "Capacity scaling is the cheaper axis when token batch size per device is large enough."
- **Larger-scale runs** [L:764-838]: 100k iterations, WSD with 1,000 warmup and 15% decay. Diffusion: 256P images (batch 3072), 512P images (768), 240P key frames (96), 240P 5s videos (48), Knapformer workload balancing, per-layer AdaLN, 3D RoPE (channel splits $[48,48,24]$), AdamW LR $2.26\times10^{-3}$, $\beta_1=\beta_2=0.95$, WD $0.01$. LLM: 1D RoPE, batch 512 (2K sequence), AdamW LR $5\times10^{-4}$, $\beta_1=\beta_2=0.95$, WD $0.05$, C4 validation. Unless noted: 32 layers, width 1024, MoE `128e8a4g1s` with per-expert width 512 and total active FFN width 4608; dense and MoE about 0.62B active non-embedding parameters, MoE 6.29B total non-embedding. Target $d=1024$ is $8\times$ the proxy $d_\star=128$, $\rho_d=8$ [L:766-768]. Claims [L:838]: convergence speedup (dense steps / MoE steps to equal loss in the stable-LR phase) roughly $2.5\times$ on 256P images, roughly $4.5\times$ on 240P 5s videos, LLM MoE variants roughly $5.3\times$-$5.5\times$; group-balanced variant slightly behind non-grouped; all four diffusion regimes share one hyperparameter setting (LR $2.26\times10^{-3}$, WD $0.01$), the LM run another.
- **Table 4 `tab:large-scale-benchmark-comparison`** (5-shot, percent) [L:870-895], 13 benchmarks:

| Model | SVAMP | MMLU | ARC-E | ARC-C | COPA | PIQA | HellaSwag |
|---|---|---|---|---|---|---|---|
| Dense | 7.0 | 25.4 | 64.6 | 33.6 | 70.0 | 72.6 | 56.5 |
| MoE `128e8a4g1s` | 9.7 | 25.9 | 71.2 | 43.6 | 80.0 | 77.7 | 69.3 |
| MoE `128e8a1s` | 10.0 | 26.2 | 72.9 | 43.4 | 85.0 | 77.8 | 69.4 |

| Model | WinoGrande | LAMBADA | BoolQ | AGIEval-LSAT-RC | AGIEval-LSAT-LR | AGIEval-SAT-EN | Average |
|---|---|---|---|---|---|---|---|
| Dense | 59.0 | 50.5 | 62.6 | 20.9 | 27.3 | 26.2 | 44.3 |
| MoE `128e8a4g1s` | 65.2 | 61.9 | 63.4 | 22.8 | 27.1 | 20.9 | 49.1 |
| MoE `128e8a1s` | 66.5 | 63.4 | 63.9 | 27.2 | 24.3 | 27.2 | 50.6 |

  Text [L:898]: averages $44.3\to49.1$ (`128e8a4g1s`) and $44.3\to50.6$ (`128e8a1s`); non-grouped best on average, group-balanced strongest on ARC-Challenge. Benchmark protocol and the dataset table `tab:appendix-nlp-evaluation-datasets` [L:1567-1620] (13 datasets, 5-shot) are only evaluation details. A qualitative video comparison (Fig. `fig:video-generation-caption-1`) is described as consistent with loss trends [L:897].
- **Tuned base hyperparameters** reported: proxy dense-tuned values above; large-run values above. The paper does not state, in the TeX, how the large-run LR/WD relate to the proxy values beyond $\rho_d=8$.

## 8. Reference code pointers

None in the source (no repository or URL). Mentioned implementations: Knapformer workload balancing [L:766] and an internal MoE implementation "Sonic DCMoE ... following SonicMoE-style design" [L:760]; both are cited only.

## 9. Notes (ours, not the paper's)

### 9a. Errors, typos, inconsistencies in the paper

1. **DIFFERING ASSUMPTION: no $\epsilon$ rule for the new multipliers.** The layer-level derivation assumes Adam normalization with $\epsilon\to0$ ("gradient-magnitude-normalized regime") [L:232, L:988-992]. In that regime $\epsilon$ is irrelevant, but at finite $\epsilon$ the gradient of $W_\text{down}$ carries the output multiplier $A=d/H$ and the route factor $r_a\pi_e(x)$ [L:1056 shows the expert gradient contains $r_a\pi_e(x)$; the multiplier $c_H$ multiplies $y$ in Eq. `eq:base-ffn` L:978], neither of which Table 3 scales into $\epsilon$. Table 3 gives $\epsilon$ factors only for depth, batch, duration. Reason: the paper's own premise is that the optimizer is scale-invariant; a fixed $\epsilon$ breaks this exactly when the gradient shrinks (compare the $\epsilon$-tracks-gradient argument used in `docs/papers/completep.md` for hidden layers, $\epsilon\propto m_N^{-1}$).
2. **AMBIGUITY: hybrid/grouped active-width formula vs the stated large-run configuration.** $H_\text{tot}=\sum_{m\in\mathcal D}H_m+a\sum_{g\in\mathcal G}h_g$ [L:183, L:1344], grouped $H_\text{tot}=a\sum_{g=1}^Gh_g$ [L:1423]. The large-scale model is `128e8a4g1s` with "per-expert width 512 and total active FFN width 4608" [L:766, L:551]. With $a=8$ taken as the total activated experts (as the notation `8a` says [L:551]), 4608 $=512+8\cdot512$ matches $H_\text{sh}+a\,h$ with a single $h=512$; but with 4 groups the formula gives $a\sum_gh_g=8\cdot4\cdot512=16384$, so $H_\text{tot}=8\cdot4\cdot512+512=16896$ against the stated 4608 (the dense 0.62B active-parameter count [L:766] is consistent with $H=4608$). The formula agrees with 4608 only if $a$ is the per-group count ($2\times4\times512=4096$, plus $512=4608$), which contradicts both the notation `8a` and "number of activated experts per token" [L:950] and would make the route scale $r=a$ [L:456] equal to the per-group count rather than the total number of selected experts (the quantity the derivation needs: $r_a=a$ was derived from the number of experts whose outputs are averaged, [L:1063-1066]). The notation is ambiguous in the paper; this is not resolved by the text.
3. **DIFFERING ASSUMPTION: router readout treated with the hidden-layer rule.** Table 2 gives $W_\text{gate}$ init std $\rho_d^{-1/2}$ and LR $\rho_d^{-1}$ [L:383-388], the rule for a layer whose fan-in and fan-out both scale. $W_\text{gate}$ maps $d\to N$ (output dimension the number of experts); if $N$ is held fixed this is a readout-type layer. In `docs/papers/completep.md` the readout (unembedding) cell has init variance constant and a forward multiplier $m_N^{-1}$ with constant LR [completep.md:70-72]. The paper says only "ordinary backbone-width $\mu$P" [L:232, L:1018] without arguing which case applies; the two differ in the init scale of the logits (O(1) vs vanishing in width) while giving the same effective LR. (`docs/papers/mup_moe.md` records that Małaśnicki et al. classify the router as an output weight: init var $1.0$, multiplier $1/d_\text{input}$, LR $1.0$ [mup_moe tex L:204].)
4. **AMBIGUITY (unexplained, not shown wrong): large-run LRs vs proxy values.** LM: proxy $\text{LR}=10^{-3}$, WD $0.1$ [L:674]; large run LR $5\times10^{-4}$, WD $0.05$ [L:768]. Using the paper's own combined rule $\sqrt{\rho_B/\rho_D}$ with batch $128\to512$ ($\rho_B=4$) and steps $25$k$\to100$k ($\rho_D=\rho_B\cdot4=16$) gives $\sqrt{4/16}=0.5$, which reproduces both numbers ($10^{-3}\to5\times10^{-4}$, $0.1\to0.05$; the paper does not say this). DF: proxy LR $1.6\times10^{-3}$, WD $10^{-2}$ [L:674]; large runs LR $2.26\times10^{-3}$ (ratio $1.41$), WD $0.01$, with batch $48$-$3072$ and $100$k steps (so $\rho_B=\rho_D$ in every regime and the combined factor is 1 [by the paper's rule]); the $\sqrt2$ in LR is not explained in the text. It is also not stated whether the stated LRs are the $d_\star$ base values to which $\rho_d^{-1}$ is applied.
5. **Minor inconsistency on the sigmoid statement.** "normally $F_{a,N}$ can be set to 1 for sigmoid routing" [L:267] vs the appendix expansion for both softmax and sigmoid with the same qualitative conclusion [L:1075-1089] and "$F_{a,N}$ is usually close to one at initialization" [L:1073]. The experiments use normalized sigmoid [L:625].
6. **Minor:** Eq. `eq:hybrid-forward` writes $h_gF_g$ per group [L:1389] while $F$ is defined as a single global factor [L:1391]. The $\rho_N$ symbol is defined [L:934] but never used. "bridget" typo [L:900]; sentence "Therefore the dense-style batch/duration correction cancels" is preceded by a dangling "the correction is unity:" [L:1193-1194]. Table 3 depth row lists $\epsilon=1$ [L:508] while the cited CompleteP table has a residual-block $\epsilon$ factor $m_L^{-\alpha}$ (`docs/papers/completep.md:73`); the paper defers to "standard CompleteP depth-sensitive parameter groups" [L:510], so the "1" is the global factor only (see 9b).
7. **Statement scope:** the cancellation in Eq. `eq:sde-cancel` is a hypothesis resting on the Complete(d)P-style iso-horizon argument [L:298, L:1180]; the paper itself says the residual $\sigma_0$ shift is "not absorbed" and expects drift [L:305], and the verification is by alignment of broad low-loss regions rather than optimum location [L:536]. The abstract's "transfer near-optimally" [L:147] is an empirical summary of those figures.

### 9b. Discrepancies with our files

- `docs/research/lr_large_scale.md:33` and `:96` mention Malanicki-style MoE init and Complete-muE as a confounder for a large-scale LR disagreement. That disagreement contradicts no rule in this paper, which makes no statement about it.

Compared `docs/research/complete_mue.md` (the note) and `tests/references.py` (no Complete-muE entry: a grep for "mue", "moe" finds none).

- **Version and authors.** Note: "Hongwu Peng, Ohiremen Dibua, Yuanjun Xiong, Yifan Gong, Jianming Zhang, Yan Kang ... arXiv:2605.23893 (v1, 22 May 2026)" [docs/research/complete_mue.md:4-5]. The pinned source is v2 (`docs/papers/sources.txt`) with 11 authors including Jin Huang, Lantao Yu, Mamshad nayeem Rizve, Kevin Duarte, Siddharth Iyer [L:122]; the note cites an earlier version. Whether v1 and v2 differ in rules is not known from the files here.
- **Table naming.** The note calls the two rule tables "Table 2" and "Table 3" [docs/research/complete_mue.md:26, 48]; this matches the order of appearance (tab:mue-rules, tab:optimizer-rules) used above. Not a mismatch.
- **Layer table.** The note's table [docs/research/complete_mue.md:27-37] agrees cell by cell with Table 2 above (all nine rows). The note's closed forms "Eqs. 2, 4, 7" [docs/research/complete_mue.md:39] correspond to Eqs. `eq:equivalent-mup`, `eq:sparsity-transfer`, `eq:hybrid-general` [L:250, L:277, L:457]; consistent.
- **Global table.** The note's Table 3 [docs/research/complete_mue.md:49-54] matches [L:504-528]. Its parenthetical that the depth row "1" refers to the global factor and CompleteP's per-group factors are applied inside the groups [docs/research/complete_mue.md:55-56] is the note's interpretation; the paper only says "use standard CompleteP depth-sensitive parameter groups" [L:510] (9a-6).
- **Missing-$\epsilon$ point.** The note records that the paper does not discuss $\epsilon$ per layer [docs/research/complete_mue.md:121-122, 141-143]; this agrees with 9a-1 (nothing in the TeX scales $\epsilon$ by $A$, $r_a$, $\rho_d$ or $\rho_H$). The note's "per-expert ε should arguably scale with the expert's gradient scale" is the note's own reasoning.
- **Router.** The note says the router is "treated as ordinary backbone μP" [docs/research/complete_mue.md:144-145], agreeing with [L:232, L:1018]; it does not raise the readout-versus-hidden question (9a-3).
- **Figure-derived experiment details.** The note lists "64e{2,4,8,16,32,64}a vs ffn_1/ffn_8", capacity "4e4a ... 256e4a / up to 2048e4a DF", granularity "32e2a ... 512e32a", shared "64e{2..7}a{6..1}s", group-balanced "64e8a{2,4,8}g" [docs/research/complete_mue.md:127-130]. The TeX prose gives only `64e2a`, `64e4a`, `64e8a`, `64e16a` [L:551]; the other ranges are not in the TeX text (probably from figure content or file names such as `moe_16e4a`, `ffn_1_4_16_64` [L:632-641]); they cannot be verified from the source here.
- **Setup numbers.** Note [docs/research/complete_mue.md:124-126] LM "batch 128 x 2048 tokens, 25k steps" vs paper: sequence length 2048, batch size 128 [L:542] (batch counted in sequences; consistent). Note's WSD "1k warmup, 10-20% decay" vs paper: decay 20% (25k/50k), 15% (100k), 10% (200k) [L:545]; consistent.
- **"Expert-side SDE" note, Case A/B.** The note's summary [docs/research/complete_mue.md:93-95] and the paper [L:483, L:1540-1548] agree; the paper's appendix names them "Case 1/Case 2" for batch change at fixed tokens/steps and puts the A/B split in the main text [L:483, L:1559].

## Literal TeX excerpts

Verbatim lines of the TeX source (runs of spaces collapsed, blank and rule lines omitted); `% [prefix:N]` is the source line number, not TeX. Cells are `&`-separated. `tests/references.py` points every sourced value here.

`complete_mue/neurips_2026.tex`:

```tex
Case & What is transferred & Multiplier $A$ & Route $R$ & Init std & LR \\ % [L:381]
Backbone width % [L:383]
& Router readout $W_{\mathrm{gate}}$, $\rho_d=d/d_\star$ % [L:384]
& -- % [L:385]
& -- % [L:386]
& $\rho_d^{-1/2}$ % [L:387]
& $\rho_d^{-1}$ \\ % [L:388]
```
