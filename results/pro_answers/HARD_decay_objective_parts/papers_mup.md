# Weight-decay rules in the muP-family notes (`docs/papers/`)

Scope: every note in `docs/papers/` that grep finds stating a decay rule, minus the eleven assigned to the other
worker. Nothing was run. Every paper rule below is quoted from the note with the note's line number (`note:N`) and the
note's own source anchor. Classifications into T / P_par / P_fn / E / N are **my reading** unless the quote itself
states the objective. Notation is the brief's: step `W <- (1-d) W - eta u`, `d` = per-step shrink fraction.

Conventions: **coupled** = PyTorch AdamW, `d = lr*wd`; **independent** = `d = wd` (the paper's "fully decoupled" /
"AdamLH"); **L2** = decay through the gradient.

## 0. Reference: what each objective gives for a hidden matrix (mine, from the brief's definitions)

Adam, muP gauge, branch multiplier `L^-alpha`: `eta = n^-1 L^(alpha-1)`, `U = 1`, `s = n^-1/2`.

| objective | d (hidden matrix) | alpha=1 | alpha=1/2 |
|---|---|---|---|
| T | `n^0 L^0` | 1 | 1 |
| P_par (`eta U / s`) | `n^-1/2 L^(alpha-1)` | `n^-1/2` | `n^-1/2 L^-1/2` |
| P_fn (`eta * fan_in`, aligned update over unit-spectral W) | `n^0 L^(alpha-1)` | 1 | `L^-1/2` |
| E (`(eta U / s)^2`) | `n^-1 L^(2 alpha-2)` | `n^-1` | `n^-1 L^-1` |
| N | `eta |E u| / |W*|`: equals P_par if the box is held at the entry scale with a coherent update, P_fn if held at the spectral scale | | |

Engine: "update" reading = T row; "init" reading = E row. Along width alone, T and P_fn coincide; they separate only
on depth at `alpha < 1` (and on any group whose per-step relative output change is not Theta(1)).

## 1. Summary table

`d` exponents; "-" = paper states nothing on that axis. Engine column is the brief's "update" reading.

| paper (note) | convention | classes covered | d along n | d along L | d along B, D | objective | justification | vs engine |
|---|---|---|---|---|---|---|---|---|
| CompleteP (`completep.md`) | writes `-eta lambda W`, variant unnamed | hidden weights only | 0 | `alpha-1` | - (experiments hold `eta_b lambda_b n_steps`) | P_fn | heuristic derivation | agree alpha=1; **disagree alpha=1/2** |
| Complete(d)P (`complete_d_p.md`) | coupled (PyTorch) | hidden, unemb weights, "Rest" | 0 | hidden 0 + lr `alpha-1`; Rest: lr `alpha-1` for hidden biases/norms | `B/D` | width/depth inherited (none); B/D: T | B/D derived (SDE); n/L table only | agree n, B/D; **disagree L at alpha=1/2** (hidden, gains, biases) |
| Complete-muE (`complete_mue.md`) | coupled | expert weights (exposure), all groups for global B/D | - | - | `rho_B/rho_D` per exposure | T | SDE proxy, stated as hypothesis | agree |
| GQA-muP (`gqa_mup.md`) | coupled ("PyTorch"); independent: constant | emb, unemb, Q/O, K/V, FFN | 0 (and 0 in r) | - | - | P (norm unspecified) -> `d = Theta(1)` | heuristic balance + sensitivity argument | agree |
| MoE MSSP (`moe_mss.md`) | both stated | all | 0 | 0 | - | T | caption statement | agree (same rule) |
| TP4b (`tp4b.md`) | independent | all layers, one lambda | 0 | - | - | T | "It's obvious" | agree |
| TP5 (`tp5.md`) | "SGD and AdamW", form unnamed | all | 0 if independent | - | - | none stated; lists wd as not muTransferable | assertion | agree only under the independent reading |
| DiT-muP (`dit_mup.md`) | "decoupled (e.g., AdamW)" | all | 0 | - | - | none stated | assertion | agree under the independent reading |
| munit Scaling (`munit.md`) | independent (Lion) | all layers | 0 | - | - | T ("same semantics") | empirical + one-line argument | agree |
| u-muP (`u_mup.md`) | independent | all (no trainable norms, no biases) | 0 (fixed constant) | 0 (fixed constant) | 0 (fixed constant, not a rule) | none stated | prerequisite, empirical | agree n, L; no B/D rule |
| Lingle (`mup_lr_empirical.md`) | compares coupled / independent | - | no rule | - | - | none | empirical | n/a (evidence for d ~ n^0) |
| Precond. transfer (`precond_transfer.md`) | independent | all | 0 ("muP prescribes"); empirical `n^-1` with tokens ~ n | - | - | T (the paper's own gloss of the `1/D` fit) | empirical | agree once the fit is read as 1/K |
| HyperP (`hyperp.md`) | sphere: none; baselines: independent | hidden, unemb, emb/vector | sphere: no wd; muP/muP++ rows hidden `n^-1` | - | - | sphere: radius replaces wd | Cor. 1 (first order); baseline rows cited | agree on sphere; **disagree vectors (wd 0)**; baseline `1/w` is the empirical fit |
| nGPT (`ngpt.md`) | none | all | wd = 0 | - | - | radius replaces wd | one sentence | agree on normalised matrices; scalars UNVERIFIED |
| Scion (`scion.md`) | `x - gamma mu x` (coupled) | per-layer balls | `d = gamma mu`, radius `rho/mu` | - | - | N (norm bound in the layer's operator norm) | identity (uSCG + wd = SCG) | agree (d ~ lr, wd Theta(1)) |
| Kovalev TR (`scg_trust_region.md`) | centre shift `(1-beta) x` (independent) | generic | `beta = eta/D_*` | - | - | N | theorem hypothesis / corollary | n/a (no axes) |
| Bordelon depthwise (`depthwise.md`) | gradient flow `-eta_0 lambda W` | hidden | 0 | 0 (at `1/sqrt L` branches) | - | T | "clearly will admit" a limit | agree; opposite to CompleteP at alpha=1/2 |
| DMFT (`dmft.md`) | gradient flow `-lambda theta` | all | 0 | no rule; "effective regularization lambda kappa increases with depth" | - | none (N-type fixed point shown) | derivation of the fixed point | n/a |
| Moonlight (`muon_scalable.md`) | coupled, one eta | matrices (Muon) + AdamW rest, incl. RMSNorm gain | no rule (lambda = 0.1) | - | - | none; motive is bounding weight growth | empirical | n/a |
| NorMuon (`normuon.md`) | coupled with `eta`, not `eta_hat` | 2D hidden only (0.1), zero elsewhere | no rule | implied `L^-1/2` (lr ~ 1/sqrt depth, fixed lambda) | - | none | "training stability" | implied depth exponent = CompleteP alpha=1/2, not a stated rule |

No decay rule (the note says so): `tp6.md` (Yang's Depth-muP), `tp4.md`, `spectral.md`, `mup_moe.md`,
`modular_norm.md`, `unit_scaling.md`, `anthology.md` (no mention at all), `second_order_mup.md`, `scaling_exponents.md`,
`lora_plus.md`, `mup_lr_proof.md`, `normalized_lr_transfer.md`, `super_consistency.md`, `commutative_width_depth.md`,
`infinite_depth_dynamics.md`, `hybrid_ssm_transfer.md`, `adaptive_sde.md`, `ademamix.md`, `mars.md`, `adam_mini.md`,
`shampoo.md`, `soap.md`, `adamuon.md`, `mhc.md`, `hyper_connections.md`, `kimi_k2.md`, `deepseek_v4*.md`. Quotes in
section 3.

## 2. Per-paper quotes, normalisation, classification

### 2.1 CompleteP (`docs/papers/completep.md`)

Quotes:
- `completep.md:68`: "| Hidden WD (AdamW) [206] | $\lambda_\text{base}$ | $\lambda_\text{base}\cdot m_N$ | $\lambda_\text{base}\cdot m_N$ |" (columns SP, muP, alpha in {0.5, 1}; literal TeX at `:249` [main:206-208]).
- `completep.md:65`: "| Hidden LR (AdamW) [200] | ... | $\eta_\text{base}\cdot m_N^{-1}\cdot m_L^{\alpha-1}$ |".
- `completep.md:79`: "there is no weight-decay row for any non-hidden parameter; there is no depth factor in any WD cell".
- `completep.md:109`: "Weight decay [app:141-184]: heuristic SignGD-with-decay; result $\eta=\eta_\text{base}L^{\alpha-1}/N$ [app:181-183] and "$\lambda=\Theta_{N,L}(N)$". "The contribution of this section is to show no additional depth correction to the weight decay parameter $\lambda$ is required" [app:184]. The rule is "also used in" Wang & Aitchison 2024, Wortsman 2023, $\mu$nit scaling [app:184]."
- `completep.md:154` (the justification): "WD: choose $\lambda$ so the decay term $\eta\lambda\mathbf h^{\ell+1}$ is on the same scale as the gradient term; given $\eta=\eta_\text{base}L^{\alpha-1}/N$, "$\lambda=\Theta_{N,L}(N)$" [app:180-184]."
- `completep.md:43`: "Weight-decay derivation assumes $\Delta\phi(\mathbf h^\ell)$ is well behaved (induction hypothesis) and that the normalizer $\mathbf Z^\ell$ is $\Theta(1)$ ..." [app:160, app:169].
- `completep.md:124`: "Weight decay chosen to hold $\tau_\text{EMA}=(\eta_\text{base}\lambda_\text{base}n_\text{steps})^{-1}$ fixed; $\tau_\text{EMA}=0.1407$ [app:329-333]."
- `completep.md:216`: the paper "writes −ηλW but does not name a coupled/decoupled implementation" [app:143].
- `completep.md:12`: "no theorem environments. Everything is a heuristic derivation".

Normalised: decay term `-eta lambda W` (lr-multiplied; variant unnamed). Hidden weights only: `wd ~ n^1 L^0`,
`lr ~ n^-1 L^(alpha-1)`, so `d ~ n^0 L^(alpha-1)`: alpha=1 `d ~ 1`; alpha=1/2 `d ~ L^-1/2`. No rule for
embedding, unembedding, biases, gains. No batch / duration rule; the experiments fix `eta_base lambda_base n_steps`.

Classification: **P_fn**, heuristic derivation. The quoted criterion matches the decay's contribution to the branch
output (`eta lambda h`) to the gradient update's contribution, both inside the same `L^-alpha` branch, which is why
the depth factor cancels in lambda and survives in `d`. Not T on depth (the paper says so explicitly: "no additional
depth correction"). The `tau_EMA` practice is T along duration, but written with the *base* values, so at alpha=1/2
the realised `d*K` still falls as `L^-1/2`.

### 2.2 Complete(d)P (`docs/papers/complete_d_p.md`)

Quotes:
- `complete_d_p.md:9`: "Optimizer: AdamW (PyTorch convention, decay multiplied by the LR) [cdp:108-109]".
- `complete_d_p.md:81-87`: "**Weight decay** [tab:52-55]: base value $\lambda_\texttt{b}$ for the three rows (multirow); batch/token factor $\times\sqrt{m_B/m_D}$ ... | Hidden weights [53] | $\times m_N$ | $\times m_N$ | ... | Unemb. weights [54] | $\times m_N$ | $\times m_N$ | ... | Rest [55] | $\times1$ | $\times1$ |" (literal rows `:113-115`).
- `complete_d_p.md:91`: "Complete(d)P has no depth factor in any init-variance or weight-decay row"; "the cells for the QK-norm row of LR/init/WD do not exist".
- `complete_d_p.md:128-130`: multipliers "should verify $m_km_\eta^2=1$, $m_\eta m_\sigma=1$, and $m_\lambda=m_\eta$" ... "$\eta'=\sqrt\kappa\,\eta,\quad k'=\kappa k,\quad\lambda'=\sqrt\kappa\,\lambda$" [cdp:99-104] (`k'` is a verified typo, `:182`).
- `complete_d_p.md:131`: "AdamLH [cdp:109] ... multipliers "are the same as for AdamW, except that $m_\lambda=m_\eta^2$: doubling the batch-size means that the weight decay should now be doubled.""
- `complete_d_p.md:187`: "SUSPECTED, WD rule for unembedding unmarked ... The paper gives no derivation of the unembedding WD rule."
- `complete_d_p.md:189`: "SUSPECTED, WD rule inherited without re-derivation ... inherited from CompleteP without a derivation in this paper".
- `complete_d_p.md:162`: "**Weight decay** (Fig. `hp-transfer-weight-decay`, [cdp:127-133]): fails without adjustment; effective $\lambda/\sqrt\kappa$ transfers".

Normalised (coupled, multiplier-free unembedding):

| class | wd | lr (note `:66-72`) | d = lr*wd |
|---|---|---|---|
| hidden weights | `n * (B/D)^1/2` | `n^-1 L^(alpha-1) (B/D)^1/2` | `L^(alpha-1) * B/D` |
| unembedding weights | `n * (B/D)^1/2` | `n^-1 (B/D)^1/2` | `B/D` |
| input embedding ("Rest") | `(B/D)^1/2` | `(B/D)^1/2` | `B/D` |
| hidden biases / norm gains ("Rest") | `(B/D)^1/2` | `L^(alpha-1) (B/D)^1/2` | `L^(alpha-1) * B/D` |
| unembedding LN ("Rest") | `(B/D)^1/2` | `(B/D)^1/2` | `B/D` |
| QK-norm gains | no WD or LR cell | | |

Classification: batch/duration is **T** with a derivation (SDE iterate-distribution matching: `m_lambda = m_eta`,
`m_k m_eta^2 = 1` give `d*K` invariant; AdamLH `m_lambda = m_eta^2` is the same statement for independent decay).
Width/depth cells are table entries with no derivation (the note's 9a items 6 and 8); they carry CompleteP's
P_fn pattern on depth into gains and biases through the `x1` "Rest" row.

### 2.3 Complete-muE (`docs/papers/complete_mue.md`)

- `complete_mue.md:159`: "Expert-side LR/WD correction ... $\eta'\approx\eta\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}$, $\lambda'\approx\lambda\sqrt{\rho_B^\text{exp}/\rho_D^\text{exp}}$. Exact version for fixed expert-token budget ... $\eta'=\sqrt{\rho_B^\text{exp}}\,\eta$, $\lambda'=\sqrt{\rho_B^\text{exp}}\,\lambda$" [L:1434-1439, L:1161-1167].
- `complete_mue.md:160`: "Cancellation for MoE architecture change at fixed global $B$ and $T$ ... $\eta'\approx...=\eta$, $\lambda'\approx\lambda$ ... "no additional LR/WD multiplier"" [L:299-304, L:1548].
- `complete_mue.md:88`: "we hypothesize that ... the combined expert-side correction ... captures the dominant LR/WD effect." "The paper says activated-expert transfer is not an exact SDE invariance [L:1178]."
- `complete_mue.md:131`: "The table has no weight-decay, $\epsilon$, bias or normalization columns." `:166`: "Not given: ... weight decay or $\epsilon$ for any backbone-width ($\rho_d$) or active-width ($\rho_H$) change".

Normalised: coupled; per parameter exposure `d = lr*wd ~ rho_B^exp / rho_D^exp` (= `B_exp/D_exp`, i.e. 1/steps).
Classification: **T**, justified by a simplified SDE proxy stated as a hypothesis (exact only in the fixed-token case).

### 2.4 GQA-muP (`docs/papers/gqa_mup.md`)

- `gqa_mup.md:62`: "| Weight Decay [161-166] | $1$ | $1$ | $n$ | (blue) $2n/(1+\sqrt r)$ | $n$ |" (Embed., Unemb., Attn Q/O, Attn K/V, FFN); `:61` LR row "$1$ | $1$ | $1/n$ | $(1+\sqrt r)/(2n)$ | $1/n$"; `:60` Unemb. multiplier `1/n`.
- `gqa_mup.md:86`: "Balance condition [s2:184-186]: $\|\Delta\bm W_t\|=\Theta(\lambda\eta\|\bm W_t\|)=\Theta(\eta\|\bm r_t\|)=\Theta(1)$. With $\|\Delta\bm W_t\|\approx\|\bm W_t\|$ in the feature-learning limit, $\lambda\eta=\Theta(1)$ [s2:188]."
- `gqa_mup.md:88`: "Sensitivity argument [s2:190-198]: $\lambda^\ell=\lambda_0n^{1+\delta}$ makes weights decay toward 0 ignoring data; $\lambda=\lambda_0n^{1-\delta}$ makes decay negligible ... "Thus, the scaling $\lambda=\Theta(n)$ maintains the necessary equilibrium" [s2:198]."
- `gqa_mup.md:89`: "Decoupled weight decay [s2:176]: $\lambda=\lambda_0$, "the base weight decay term should not scale with model size"."
- `gqa_mup.md:179`: the paper's "coupled" is `-lambda eta W` (PyTorch), its "decoupled" is `-lambda W`.
- `gqa_mup.md:90`, `:176`: text says `lambda = Theta(n)` for "hidden and output layers"; Table 1's Unemb. cell is 1 with LR 1 and multiplier 1/n (a gauge difference, per the note).
- `gqa_mup.md:182`: Table 1 has "no depth row"; WD row "stated only for coupled AdamW".

Normalised: `d = lr*wd = n^0` for every class (embedding 1*1, unembedding 1*1, Q/O and FFN `n^-1 * n`, K/V
`(1+sqrt r)/(2n) * 2n/(1+sqrt r) = 1`, so also `r^0`). Depth, batch, duration: none.
Classification: per-step size match **P** in an unspecified norm, concluding `lambda eta = Theta(1)`; the
outcome equals T and P_fn along width, not P_par (which would give `n^-1/2`). Heuristic derivation; the premise
`||Delta W|| ~ ||W||` is asserted.

### 2.5 MoE MSSP (`docs/papers/moe_mss.md`)

- `moe_mss.md:62`: "in AdamW (Loshchilov-Hutter) weight decay stays fixed across scales; in the PyTorch implementation the weight-decay multiplier should always be the inverse of the LR multiplier so that $\eta\cdot{\rm wd}$ stays scale-independent" [main:616-618]; repeated at `:112` for the table with width and depth control terms [app:178-181].
- `moe_mss.md:195`: not given: "weight decay beyond "fixed" / "inverse of LR multiplier" [main:617]".

Normalised: `d` exponent 0 on every scale the tables cover (width, expert width, expert count, active experts, depth),
all parameter classes; `wd = 1/lr` in the coupled form. Classification: **T**; a caption statement, no derivation.
This is verbatim the engine's "update" reading.

### 2.6 TP4b and TP5

- `tp4b.md:249`: "Update with decoupled weight decay λ ... $w^l_t=(1-\lambda)w^l_{t-1}-\eta n^{-c_l}Q^l_t(\dots)$. Equivalent to traditional WD $\lambda/(\eta n^{-c_l})$. "It's obvious that λ should be invariant to the width $n$." Same λ for all layers (simplification). [tex: TP4b.tex:2336-2344]".
- `tp4b.md:293`: the mu-limit and NT-limit with `(1-\lambda)` factors exist (Thm 2.10.3).
- `tp5.md:137`: "Weight decay: "should be scaled independently of width in SGD and AdamW, for all of our tables. However, note it's not compatible with μP Adam.""
- `tp5.md:131`: "AdamW: "... weight decay is automatically scaled correctly in AdamW (but is incompatible with μP Adam)"".
- `tp5.md:76`: "There is **no $\epsilon$, weight-decay, momentum, or multiplier row** in Table 3."
- `tp5.md:167`: weight decay is among HPs "whose primary function is to regularize" that "tend not to transfer well".
- `tp5.md:273`: "SUSPECTED imprecision ... "μP Adam" here means Adam with $L_2$ regularization (coupled). Not defined in the paper."

Normalised: TP4b independent, `d ~ n^0`, one value for all layers; coupled equivalent `wd = d / lr` (exactly
`wd = 1/lr`). TP5: lambda width-independent; which AdamW form is not stated in the note. Read as independent it is
TP4b's rule; read on PyTorch AdamW with Table 3 lrs it would give hidden `d ~ n^-1` (Adam) and, for SGD, input
`d ~ n`, output `d ~ n^-1`. Classification: **T** (TP4b; justification is "It's obvious" plus the existence of the
limit); TP5 unstated, and it disclaims transfer of the value.

### 2.7 DiT-muP, munit Scaling, u-muP, Lingle

- `dit_mup.md:65`: "Weight decay: "For coupled weight decay (e.g., Adam), the weight decay value can not be transferred. For decoupled weight decay (e.g., AdamW), the weight decay value should be held constant with respect to width."" [L:662-671]; `:153`: "with no experiment on weight decay (the DiT runs use none [L:298])".
- `munit.md:54`: "| Weight decay ($\lambda$) scaling [181] | With fully decoupled weight decay, optimal $\lambda$ stays constant for all layers with increasing width. |"
- `munit.md:154`: "decoupled weight decay "amounts to multiplying weights by a constant $1-\lambda$, $0<=\lambda<1$ during each update", with "the same semantics across model widths", so no scaling. Also stated: "µP does not give a theoretical basis for $\lambda$ transfer over width" [tex:407]."
- `munit.md:37`: "its constancy in width is an empirical claim [tex:407-409, tex:581]". Optimizer: "Lion with fully decoupled weight decay" (`:9`).
- `u_mup.md:37`: "Training-setup prerequisites for effective µTransfer [sC:5-11, s3:28]: remove trainable parameters from normalization layers; use independent AdamW weight decay; train in the under-fitting regime"; `:176`: "| Weight decay | $2^{-13}$, independent |".
- `mup_lr_empirical.md:62`: "standard (library) AdamW applies $\eta\lambda s_t$; independent WD applies $\lambda s_t$ [tex:237]. No width scaling of $\lambda$ is prescribed"; `:76`: "the library form's effective decay $\eta\lambda$ changes with width because $\eta$ does"; `:310`: "Lingle gives no mechanism".

Normalised: all four are independent decay with `d ~ n^0` for all layers (munit, u-muP: stated; DiT: stated for
"decoupled"; Lingle: no rule, evidence only). u-muP keeps the same constant across depth, steps and batch in its
transfer experiments (`u_mup.md:226`: "all HPs are 1 except LR"), which is a setting, not a rule.
Classification: **T** for munit (its one-line argument is the EMA/shrink semantics); none stated for the others.
No derivation in any; munit says muP gives no theoretical basis.

### 2.8 Preconditioned-optimizer transfer (`docs/papers/precond_transfer.md`) and HyperP (`docs/papers/hyperp.md`)

- `precond_transfer.md:133`: "$\mu$P prescribes a $\Theta(1)$ independent weight decay $\lambda$ [L:549]. Finding: optimal independent weight decay $\lambda=\Theta(1/D)$ is near-optimal for Muon, Shampoo, SOAP (and AdamW) in compute-optimal training ... With the compute budget fixed and tokens-per-parameter varied, $\mu$P learning rate and a constant independent weight decay are optimal [L:644]." (`D` is width here.)
- `precond_transfer.md:181`: "at these sizes parameters and tokens scale close to linearly with $D$, making $\lambda=\Theta(1/D)$ similar to keeping AdamW's EMA timescale constant [L:550]."
- `precond_transfer.md:10`: "Weight decay is treated empirically only."; `:28`: "The text does not write the weight-decay update equation."
- `hyperp.md:52-54`: "| Hidden Weights | $\mu$P | ... | $\propto1/w$ | / | $\mu$P++ | ... | $\propto1/w$ | / | HyperP | ... | $0$ |" (WD column); `:46-51`: Embedding/Vector and Unembedding WD "$\propto1$" for muP and "$0$" for muP++ and HyperP.
- `hyperp.md:42`: muP and muP++ rows apply Muon "with adjustments of LR and WD following \cite{chen2025how}"; `:67`: "independent weight decay for Muon [tex:494]".
- `hyperp.md:78`: "**Corollary (`cor:wd_noop`, weight decay is a first-order no-op)** [tex:242]. If $\Delta=-\eta G-\eta\lambda W$ then $W^+-W=-\eta\Pi_T(G)+O(\eta^2)$."
- `hyperp.md:104`: "after Frobenius re-projection only the tangent component of an update survives to first order, so $\lambda W$ (radial) drops out; hence the $(\eta,\lambda)$ search reduces to $\eta$ [tex:212, tex:258]."
- `hyperp.md:60`: "Weight-decay is set to 0 for MuonH [tex:507, tex:384]."

Normalised: Qiu et al. theory statement: independent `d ~ n^0`; their fit `d ~ n^-1` is taken with tokens (hence
steps, at their fixed batch: UNVERIFIED that batch is fixed) growing about linearly in width, and the paper itself
reads it as a constant EMA timescale, i.e. `d ~ 1/K`. HyperP: fixed-radius Frobenius sphere, no wd (derived, first
order); its baseline muP rows copy the `1/w` fit; vectors, embedding and unembedding have wd 0 under AdamW /
AdamH with no justification in the note. Classification: **T** (empirical) for the `1/D` fit; "radius replaces
decay" for HyperP.

### 2.9 nGPT (`docs/papers/ngpt.md`)

- `ngpt.md:66`: "7. "Remove weight decay and learning rate warmup." [tex:298]"; `:79`: "| Weight decay | 0.1 | 0.0 |"; `:115`: "Weight decay: "The normalization renders weight decay unnecessary" [tex:65]."; `:9`: "plain Adam (AdamW with weight decay 0)".

Normalised: wd 0 on everything, including the unnormalised scalars (`alpha`, `s_qk`, `s_u`, `s_nu`, `s_z`). No
scaling axis. Classification: radius replaces decay; a one-sentence justification, nothing for the scalars.

### 2.10 Scion and the trust-region paper

- `scion.md:30`: "**Weight decay link** [Method:59-66]: $x^{k+1}=x^k+\gamma_k\operatorname{lmo}(d^k)-\gamma_k\mu x^k$ with $\mu\in[0,1]$ interpolates between uSCG ($\mu=0$) and SCG ($\mu=1$); for $\mu\in(0,1)$ it is an instance of SCG with radius $\rho'=\rho/\mu$ and stepsize $\gamma_k'=\gamma_k\mu$. Hence all methods of Table `tbl:lmo` with weight decay satisfy a norm bound $\rho/\mu$ [Method:65]."
- `scion.md:31`: "(i) SCG guarantees $\|x\|\le\rho$; (ii) uSCG guarantees $\|x\|\le\rho\sum_{k=1}^n\gamma_k$."
- `scion.md:132`: radii $\rho_1,\rho_\ell,\rho_L$ "tuned first on a small proxy model ... "similar to the input and output scaling factor in $\mu$P", then $\gamma$ is swept".
- `scg_trust_region.md:29`: "Weight decay $\beta\in(0,1)$ shifts the trust-region centre to $(1-\beta)x_k$ [alg_decay:23]. $\eta>0$ is the trust-region radius (= per-step displacement bound)"; `:67`: "$\eta\ge\beta\max\{\|x_0\|,\|x^*\|\}$ ... **Cor 3** ... $\eta=\beta D$"; `:80`: "iterates stay bounded ($\beta\|x_k\|\le\eta$, `lem:x`)".

Normalised: Scion `d = gamma*mu` (lr-multiplied), LMO step of norm `gamma*rho`, box radius `rho/mu` in the layer's
chosen operator norm; `mu = 1` is SCG with `d = gamma`. Kovalev: `d = beta = eta / D` with `D = ||x*||`.
No width / depth / batch exponents are stated for `mu` or `beta` in either note. Classification: **N**, exactly
(decay fixes the norm box; `d` = step norm over target norm), justified by an algebraic identity (Scion) and by
theorem hypotheses (Kovalev). Because the norm is the layer's operator norm, N here coincides with P_fn, and with
`wd = Theta(1)` in units of the norm-step lr.

### 2.11 Bordelon et al. depthwise transfer (`docs/papers/depthwise.md`) and DMFT (`docs/papers/dmft.md`)

- `depthwise.md:129`: "Weight decay $\lambda$: $\frac d{dt}\mathbf W^\ell=\ldots-\eta_0\lambda\mathbf W^\ell$, integrating factor gives $e^{-\eta_0\lambda t}\mathbf W^\ell(0)$, "clearly will admit an infinite width and depth limit"; the new factors $e^{-\eta_0\lambda t}$ "suppress the influence of the initial condition at late time" [L:1925-1941]."
- `depthwise.md:54`: "There are no separate rows for biases, normalisation layers, weight decay, momentum, batch size or $\epsilon$."; `:63`: transfer shown for weight decay, "no scaling rules for them beyond "transfer"".
- `dmft.md:67`: "Weight decay [D:399, D:1423, D:1433-1435]: $\frac d{dt}\bm\theta=-\gamma^2\nabla_\theta\mathcal L-\lambda\bm\theta$ ... Homogeneous networks ... $\frac d{dt}f=\sum_\alpha\Delta_\alpha K^{NTK}-\lambda\kappa f$ ... ReLU degree $\kappa=L+1$ ... fixed point $f(\mathbf x)=\mathbf k(\mathbf x)^\top[\mathbf K+\lambda\kappa\mathbf I]^{-1}\mathbf y$ ... "The effective regularization $\lambda\kappa$ increases with depth $L$" [D:399]."

Normalised: per unit time `d = eta_0 lambda`, `eta_0` and `lambda` both `n^0 L^0`, for the `1/sqrt L` branch
(alpha=1/2) SGD parameterisation. Classification: **T**; the only justification is that the limit exists. DMFT gives
no rule but shows the N-type fixed point and that, for a plain (non-residual) homogeneous net, function-space decay
is `lambda*(L+1)`.

### 2.12 Moonlight and NorMuon

- `muon_scalable.md:45`: "$\mathbf W_t=\mathbf W_{t-1}-\eta_t\bigl(0.2\cdot\mathbf O_t\cdot\sqrt{\max(A,B)}+\lambda\mathbf W_{t-1}\bigr)$" [2:79-81]; `:160`: the shape factor multiplies only `O_t`; "a true LR scaling would also scale the decay term".
- `muon_scalable.md:68`: weights and layer-output RMS "keep growing to a large scale, exceeding the high-precision range of bf16" [2:31]; remedy: decay; `:49`: "weight decay is applied to the RMSNorm $\gamma$; stated to be crucial for training stability [6:175]"; `:10`: weight decay "is empirical or a design choice".
- `normuon.md:41`: "$\mathbf W_{t+1}\leftarrow\mathbf W_t-\eta\lambda\mathbf W_t-\hat\eta\widehat{\mathbf O}_t$ [L:286]"; `:43`: "The weight-decay term uses $\eta$, not $\hat\eta$"; `:58`: "0.1 for 2D parameters in hidden layers, zero for others"; `:148`: "We employ Depth-$\mu$p ... to scale the learning rate inversely proportional to $\sqrt{d}$ based on model depth."

Normalised: coupled with the shared base lr; `d = eta*lambda` is the same for every matrix shape (the per-shape
update factor does not touch it). No width rule. NorMuon implies `d ~ L^-1/2` (lr `~ depth^-1/2`, lambda fixed);
not stated as a rule. Classification: none stated; the motive (bounded weights) is N-flavoured, empirical.

## 3. Notes that state no decay rule (exact quotes)

- `tp6.md:19`: "**Not covered:** Adam ε scaling with depth, weight decay, batch size/duration scaling"; `:111`: "None in the source".
- `tp4.md:17`: "Adam/momentum/weight decay are not treated"; `:397`: Word2Vec "weight decay $\gamma=0.001$ (not tuned per width)".
- `spectral.md:93`: "Not in the paper: batch-size, duration, weight-decay, $\epsilon$, depth rules (None in the source)."
- `mup_moe.md:62`: "The table has no rows for weight decay"; `:80`: "no $\epsilon$, weight decay, depth, batch or duration factor".
- `modular_norm.md:111`: "no weight decay" (experiments). `unit_scaling.md:360`: "weight decay and momentum variants are not addressed". `anthology.md`: no occurrence of "decay".
- `second_order_mup.md:10`: "No batch-size, duration, weight-decay or momentum rules."
- `scaling_exponents.md:10`: "weight decay are held fixed"; `:146`: no weight-decay rules; `:203`: decoupled WD `1e-4` improves loss "with similar LR scaling".
- `lora_plus.md:63`, `mup_lr_proof.md:63`, `normalized_lr_transfer.md:88`, `super_consistency.md:48`, `commutative_width_depth.md:61`, `infinite_depth_dynamics.md:63`: no weight-decay rule.
- `hybrid_ssm_transfer.md:81`: "ablated with $\lambda\in\{0.0,0.1\}$ [E:279]; no scaling rule"; `:40`: the 2k-step ablation "is shorter than the decay timescale $1/(\eta\lambda)$".
- `adaptive_sde.md:66`: "Weight decay: no rule."; `:166`: "The engine's coupled and decoupled decay factors are its own extension".
- `ademamix.md:67`, `mars.md:78`, `adam_mini.md:64`, `shampoo.md:9`: no scaling rule. `soap.md:66`: "decoupled, coefficient $10^{-4}$". `adamuon.md:51`: "0.1 for all three optimizers". `mhc.md:26`: one wd 0.1. `hyper_connections.md:38`: "none on the static component, applied to the dynamic component". `kimi_k2.md:12`: "does not provide width-scaling exponents".

## 4. Records in `tests/references.py` style (proposed; nothing edited)

Existing records, re-checked against the notes:

```python
# tests/references.py:69, :180-184 -- stands. Paper: completep.md:68 [main:206-208], :109 [app:184].
("COMPLETEP_ALPHA_HALF", "W_up", "weight_decay"): dict(      # same for W_q W_k W_v W_o W_down
    paper=n(1),                                              # lambda ~ n, no depth factor
    engine=Mono.of(depth="1/2", width=1),                    # brief table, "update" reading
    status="KNOWN_DISAGREEMENT",
    reason="Differing desideratum. Paper matches the decay's branch-output displacement to the update's (P_fn): "
           "d = lr*wd ~ L^-1/2. Engine holds d ~ L^0 (T). Heuristic derivation in the paper [app:180-184].")
("COMPLETEP_ALPHA_ONE", "W_up", "weight_decay"): dict(
    paper=n(1), engine=n(1), status="AGREE", reason="At alpha=1 the lr has no depth factor; T and P_fn coincide.")
# tests/references.py:289-292 -- stands. Paper: complete_d_p.md:81 [tab:52-55], :128-131 [cdp:99-109].
("COMPLETE_D_P_SCHEDULE", "weight_decay"): dict(
    paper=Mono.of(batch="1/2", tokens="-1/2"),               # coupled; AdamLH: batch=1, tokens=-1
    engine=Mono.of(batch="1/2", tokens="-1/2"),              # d = lr*wd ~ B/D
    status="AGREE", reason="Both hold d*K fixed (T); the paper derives it from SDE matching.")
```

Not recorded today (`_complete_d_p_transformer_sources`, `tests/references.py:820-834`, carries no `weight_decay`):

```python
("COMPLETE_D_P_TRANSFORMER", "W_q0", "weight_decay"): dict(  # also W_o0, W_down0; [tab:53], complete_d_p.md:85
    paper=n(1), engine=n(1) + L(1 - alpha),
    status="AGREE at alpha=1; DISAGREE at alpha=1/2 (same reason as COMPLETEP_ALPHA_HALF)")
("COMPLETE_D_P_TRANSFORMER", "unembed", "weight_decay"): dict(   # [tab:54], complete_d_p.md:86
    paper=n(1),                                              # with lr n^-1, init var n^-2: d ~ n^0
    engine=n(1), status="AGREE",
    reason="Multiplier-free gauge on both sides. The paper gives no derivation (note 9a.6).")
("COMPLETE_D_P_TRANSFORMER", "embed", "weight_decay"): dict(     # "Rest" [tab:55], complete_d_p.md:87
    paper=ONE, engine=ONE, status="AGREE")
("COMPLETE_D_P_TRANSFORMER", "ln_f", "weight_decay"): dict(      # "Rest" [tab:55]
    paper=ONE, engine=ONE, status="AGREE")
("COMPLETE_D_P_TRANSFORMER", "ln_attn0", "weight_decay"): dict(  # "Rest" [tab:55]; lr x m_L^(alpha-1) [tab:42]
    paper=ONE,                                               # d ~ L^(alpha-1)
    engine=L(1 - alpha),                                     # brief: gain alpha=1/2 wd L^1/2, alpha=1 wd 1
    status="AGREE at alpha=1; DISAGREE at alpha=1/2",
    reason="Same T-vs-P_fn split, now on a gain: the paper's x1 row leaves d ~ L^-1/2. Table entry only; "
           "'Rest' is not broken down in the paper.")
("COMPLETE_D_P_TRANSFORMER", "b_up0", "weight_decay"): dict(     # hidden bias, "Rest" [tab:55]
    paper=ONE, engine="UNVERIFIED (brief lists only a generic zero-init bias: lr 1, wd 1)",
    status="AGREE at alpha=1; alpha=1/2 UNVERIFIED")
("COMPLETE_D_P_TRANSFORMER", "q_norm0", "weight_decay"): dict(
    paper=None, engine=Mono.of(depth="1/4"), status="NO CLAIM",
    reason="No QK-norm WD or LR cell exists in the table (complete_d_p.md:91).")
```

```python
("GQA_MUP", role, "weight_decay"): dict(                     # gqa_mup.md:62 [s2:161-166], coupled
    paper={"embed": ONE, "unembed": ONE, "attn_qo": n(1), "attn_kv": n(1), "ffn": n(1)},   # kv: 2n/(1+sqrt r)
    engine="wd = 1/lr in each class (d ~ n^0)", status="AGREE",
    reason="lr*wd = Theta(1) in every column, including the r factor. Unembed cell is in the 1/n-multiplier gauge "
           "(lr 1, wd 1); folded, it is the engine's lr n^-1, wd n. Text/table gauge mismatch is the paper's (9a-5).")
("MSSP", "all", "lr_times_weight_decay"): dict(              # moe_mss.md:62 [main:616-618]
    paper=ONE, engine=ONE, status="AGREE",
    reason="Stated as the rule itself: wd multiplier = inverse of the lr multiplier, width and depth.")
("TP4B", "all", "independent_decay"): dict(                  # tp4b.md:249 [TP4b.tex:2336-2344]
    paper=ONE, engine=ONE, status="AGREE", reason="lambda width-invariant, coupled equivalent lambda/(eta n^-c).")
("TP5", "all", "weight_decay"): dict(                        # tp5.md:137
    paper=ONE, engine="1/lr (coupled)", status="AMBIGUOUS",
    reason="Agrees if 'AdamW' means independent decay (TP4b). Read on PyTorch AdamW/SGD with Table 3 lrs it gives "
           "hidden d ~ n^-1 (Adam), SGD input d ~ n, output d ~ n^-1, against the engine's n^0. The note does not "
           "say which form; TP5 also lists wd as not muTransferable (tp5.md:167).")
("DIT_MUP", "all", "independent_decay"): dict(               # dit_mup.md:65 [L:670]
    paper=ONE, engine=ONE, status="AGREE under the independent reading; same ambiguity as TP5")
("MUNIT", "all", "independent_decay"): dict(                 # munit.md:54 [tex:181], :154 [tex:581]; Lion
    paper=ONE, engine=ONE, status="AGREE", reason="Empirical claim; paper says muP gives no theoretical basis.")
("U_MUP", "all", "independent_decay"): dict(                 # u_mup.md:37 [sC:5-11], :176
    paper=ONE, engine=ONE, status="AGREE (width, depth)",
    reason="A fixed constant, a prerequisite not a derived rule. Held fixed across steps and batch too, where the "
           "engine gives d ~ B/D: not a paper claim, so not a disagreement.")
("PRECOND_TRANSFER", "all", "independent_decay"): dict(      # precond_transfer.md:133 [L:549], :181 [L:550]
    paper={"muP statement": ONE, "compute-optimal fit": n(-1)},
    engine={"width": ONE, "steps": Mono.of(batch=1, tokens=-1)},
    status="AGREE in the paper's own reading",
    reason="The fit is taken with tokens ~ width; the paper equates it to a constant EMA timescale, the engine's "
           "d ~ 1/K. As a pure width rule (d ~ n^-1) it would disagree. Empirical; fixed batch UNVERIFIED.")
("HYPERP", "hidden_sphere", "weight_decay"): dict(           # hyperp.md:54, :60, :78 [tex:242]
    paper="none (0)", engine="none (fixed-radius sphere)", status="AGREE",
    reason="Paper proves first order only; exactness is the engine team's own result (hyperp.md:153).")
("HYPERP", "vector_and_embedding", "weight_decay"): dict(    # hyperp.md:48, :51; AdamW, not on a sphere
    paper="0", engine=ONE, status="DISAGREE",
    reason="Table entry with no justification in the note; the engine decays unconstrained groups (d ~ 1).")
("HYPERP_MUP_BASELINE", "hidden", "independent_decay"): dict(    # hyperp.md:52-53, :67 [tex:494]
    paper=n(-1), engine=ONE, status="DISAGREE as a width rule",
    reason="Cited from the preconditioned-transfer fit (see PRECOND_TRANSFER); not derived.")
("NGPT", "normalised_matrices", "weight_decay"): dict(       # ngpt.md:66 [tex:298], :115 [tex:65]
    paper="0", engine="none (fixed-radius sphere)", status="AGREE")
("NGPT", "scalars", "weight_decay"): dict(                   # alpha, s_qk, s_u, s_nu, s_z
    paper="0", engine="UNVERIFIED", status="UNVERIFIED",
    reason="nGPT removes decay everywhere; its justification covers only the normalised weights.")
("SCION", "ball", "decay_fraction"): dict(                   # scion.md:30 [Method:59-66]
    paper="d = gamma*mu, norm bound rho/mu", engine="d ~ lr, wd ~ 1 in the norm-step lr's units",
    status="AGREE in form", reason="N objective by identity; no exponent for mu is stated.")
("DEPTHWISE_BORDELON", "hidden", "decay_fraction"): dict(    # depthwise.md:129 [L:1925-1941]; alpha=1/2, SGD
    paper=ONE,                                               # eta_0*lambda, both n^0 L^0
    engine=ONE, status="AGREE",
    reason="d ~ L^0 at 1/sqrt(L) branches: the engine's side of the CompleteP alpha=1/2 disagreement. "
           "Justified only by existence of the limit.")
("NORMUON", "hidden_2d", "decay_fraction"): dict(            # normuon.md:41 [L:286], :148 [L:383]
    paper="implied L^-1/2 (lr ~ depth^-1/2, lambda fixed, decay uses eta)", engine=ONE,
    status="NOT A CLAIM", reason="A training setting, no transfer rule stated.")
```

## 5. `docs/research/` notes versus `docs/papers/` (papers win)

| research note | says | docs/papers | verdict |
|---|---|---|---|
| `completep.md:129` | "coupled λ scales as 1/η_width-part to keep η·λ constant in width; no depth factor" | objective is "decay term ... on the same scale as the gradient term" (`completep.md:154`); variant unnamed (`:216`) | Conflict in wording: "to keep η·λ constant" is a consequence along width, not the paper's objective, and hides that `eta*lambda ~ L^(alpha-1)`. "coupled" is our label; the same note says at `:52` that the paper names no variant. |
| `completep.md:82-83` | `tau_EMA = 0.1407` "found near-optimal for all parameterizations" | caption says it "seems slightly off" for muP and alpha=1 (`completep.md:185` [app:349-350]) | Overstated. |
| `completep.md:80-81` | SignGD-with-decay form; lambda = Theta(N), no depth correction | `completep.md:109`, `:212` | Agrees. |
| `complete_d_p.md:19`, `:58`, `:100`, `:123` | PyTorch-coupled; AdamLH `m_lambda = m_eta^2` | `complete_d_p.md:9`, `:131` | Agrees. |
| `complete_d_p.md:173-178` | Qiu et al. find "independent WD (per-step shrink η·λ)" `~ 1/width` | `precond_transfer.md:245`: the parenthetical "is our gloss and is not in the source"; the paper never writes the update | Conflict on the gloss. The note's conclusion (agree when tokens ~ width) matches `precond_transfer.md:181`. |
| `complete_d_p.md:102` | "Same WD rule as Compagnoni et al. / Bergsma et al." | not in `complete_d_p.md` | UNVERIFIED here (other worker's papers). |
| `complete_d_p.md:89` | "no depth factor on WD" | `complete_d_p.md:91` | Agrees; neither notes that the `x1` "Rest" row leaves gains and biases at `d ~ L^(alpha-1)`. |
| `hyperp.md:14`, `:47-51`, `:234` | decay is "in fact exactly" an lr reparametrisation on a sphere | paper: first order only (`hyperp.md:78`, `:153`) | Not a conflict if labelled as ours; `:234` ("the paper undersells it") is our claim, not the paper's. |
| `u_mup.md:160`, `:254` | independent AdamW decay, `2^-13` | `u_mup.md:37`, `:176` | Agrees. |
| `ngpt.md:18`, `:89`, `:98` | no weight decay | `ngpt.md:66`, `:79` | Agrees. |

## 6. Findings for the dispute

1. No paper in this cluster realises E, and none states P_par. Stated or implied objectives are T (TP4b, MSSP,
   munit, Complete(d)P and Complete-muE on batch/duration, Bordelon, Qiu's reading of its own fit), P_fn (CompleteP,
   inherited by Complete(d)P; GQA-muP's balance has the same outcome on width), N (Scion, Kovalev) and "radius
   replaces decay" (HyperP, nGPT).
2. Width is uncontested: every rule gives `d ~ n^0` for every class (`wd = 1/lr` coupled). The engine's "init" (E)
   reading, `d ~ n^-1` for hidden matrices, has no support in this cluster.
3. Depth is the only axis with a real split, and only two sources speak: CompleteP / Complete(d)P give
   `d ~ L^(alpha-1)` (P_fn, heuristic, explicit "no additional depth correction"); MSSP's caption and Bordelon's
   gradient-flow extension give `d ~ L^0` (T, asserted). At alpha=1 they coincide. Nobody derives a decay rule for
   gains or biases: Complete(d)P's is the unexplained `x1` "Rest" row.
4. No paper covers the disputed post-norm in-stream gain (lr `L^-1`). Extrapolating each paper's principle (mine):
   T gives `d ~ 1` (shipped), CompleteP's function-space match gives `d` = per-step relative output change `~ L^-1`
   (`wd ~ 1`, the blind solver's value; P_par gives the same since the gain's radius is Theta(1)), E gives `L^-2`.
5. Batch / duration: Complete(d)P and Complete-muE give `d ~ B/D` per parameter exposure, the shipped rule, with an
   SDE derivation. A depth-dependent `d` at fixed K is compatible with it only as a per-group prefactor; CompleteP's
   own `tau_EMA` practice is written with base values and does not address this.
