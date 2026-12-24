# Learning Rate Transfer for Hybrid Transformer-SSM Architectures
arXiv 2610.01172v1 · Jimin Seo, Gyubok Lee, Yeonsik Jo, Kiwoong Yoo, Yeongoon Kim, Minhae Oh, Jin Woo Koo, Suhwan Kim, Nakyung Lee, Minsik Seol, Idris Nechnech, Jaehyeon Kim, Giho Lee, Jungwoo Lee · source: references/papers/hybrid_ssm_transfer/main.tex (the only `\documentclass` file; `00README.json` marks it `toplevel`; it `\input`s `sections/00_abstract` ... `06_conclusion` and the appendix files `A_parameterization` ... `E_analysis`; no `old_sections`)

Anchor convention: `[X:N]` = line N of a file under `references/papers/hybrid_ssm_transfer/`: `m` = `main.tex`; `s0`..`s6` = `sections/00_abstract.tex` ... `sections/06_conclusion.tex` (`s1` = 01_introduction, `s2` = 02_background, `s3` = 03_experimental_setup, `s4` = 04_results, `s5` = 05_analysis, `s6` = 06_conclusion); `A`..`E` = `sections/A_parameterization.tex`, `B_interface_depth.tex`, `C_width_transfer.tex`, `D_robustness.tex`, `E_analysis.tex`. Tables and figures are cited by `\label`.

## 1. Scope and setting

- Architectures: models built from a `layer_pattern` string of block letters [s3:10-14]. **T** = Transformer block (grouped-query attention, RoPE, SwiGLU FFN, LLaMA-style) [s3:11]; **M** = Mamba-1 block (selective SSM "S6" with causal conv1d; Mamba-2 checked in an appendix) [s3:12]; **H** = parallel fusion of a T and an M sub-block with additive merge [s3:13]. Patterns used: `MM`, `TT`, `MTMT`, `MHMH`, `HMHM`, `HHHH`, `HTHT`, plus `TMTM`, `THTH` in the depth sweep [s3:14]. Other: GLA-Transformer `GTGT` [C:271-291], Nemotron-H blocks N (Mamba-2), F (squared-ReLU FFN), A (attention) [C:293-324], Jamba-like serial ratios [D:165-238].
- Optimizer: AdamW, $\beta_1=0.9,\ \beta_2=0.95$, cosine with warmup, gradient clip 1.0, fixed seed [s3:32]. SGD, Adam without momentum, Sophia and Muon only in ablations [E:171-405].
- Scaling axes: width $w=d_\text{model}\in\{128,\dots,2048\}$ (main grid 256/512/1024), depth 4-32 (and 48-128), sequence length 128-2048, batch size 8-64, T:M ratio. No batch/duration parameterization is proposed [s3:36].
- What is claimed: **naive $\mu$P** (the original $\mu$P prescription applied with no SSM-specific rule) under AdamW gives a near-zero LR transfer gap across these hybrids [s0:3]. The paper also tests (a) Vankadara et al.'s SSM-specific "block-wise $\mu$P" and an approximated variant, (b) SP. The SSM rules of Vankadara et al. (their Table 1) are not stated in this source except by the scalings quoted in A:113-141.
- Proved vs empirical: **no theorem**. The two-condition decomposition (Section 2) is "extracted from existing theory" and used "as explanatory diagnostics" supported empirically [s5:129]. Open formal questions stated: whether the two conditions are jointly sufficient at infinite width, and a faithful test of $\mu$P-SSM under true-ZOH SSMs with growing $N_x$ [s6:11].
- Honest scope limits stated in the source [s6:9-11]: billion scale, full horizon and multiple seeds are validated individually, not jointly; MoE and Mamba-3 untested; Muon (under its own scaling) does not transfer.

## 2. Notation and definitions

- Macros (`main.tex:28-51`): `\mup`$=\mu$P; `\dmodel`$=d_\text{model}$, `\dinner`$=d_\text{inner}$, `\dstate`$=d_\text{state}$; `\MM,\TT,\MTMT,\MHMH,\HHHH,\HTHT,\HMHM,\TMTM,\THTH` are typewriter layer-pattern strings; `\naive`/`\Naive` = "naïve"; `\nConfigs`$=4{,}500+$, `\nGpuHrs`$\approx5{,}500$ GPU-hours [m:53-54].
- Depth is written $d$ (e.g. "$d{=}16$") and width $w$ (e.g. "$w{=}1024$", $=d_\text{model}$) [s1:7, C:7]; in Condition 1 and SP/$\mu$P formulas $d$ also stands for the fan-in width $d_\text{model}$ [s2:7-8, s5:18-20].
- SSM sizes [A:113-123, A:174]: $N_u$ = "SSM operating width" = $d_\text{inner}=d_\text{model}\cdot\texttt{ssm\_expand}$ (default $\texttt{ssm\_expand}=2$, so $N_u=2d_\text{model}$); $N_x=d_\text{state}$ = state dimension (fixed $=16$ in the experiments, "regardless of width"). Vankadara et al.'s experiments use $N_u=16N_x$ [A:132, A:174-175].
- SSM components of Vankadara's framework as mapped by the paper [E:120-123]: $A$ = `mamba_A_log` ($A_{\log}$); $B$ and $C$ are the rows of `x_proj` that produce the per-step $B$ and $C$ (with `ssm_split_projections`=True they are separate parameter groups); `mamba_in_proj` ($d_\text{model}\to2d_\text{inner}$ input gate) and `mamba_out_proj` ($d_\text{inner}\to d_\text{model}$) "are not $B$ or $C$".
- Discretization [A:224]: true ZOH $B_d=(\Delta t A)^{-1}(\exp(\Delta tA)-I)\Delta tB$ (underlies Vankadara's derivation) vs the simplified-ZOH $B_d\approx\Delta t\cdot B$ of the official Mamba library (field standard; used here).
- **LR transfer gap** (`eq:lr_transfer_gap`) [s3:41-47]:
$$\text{Transfer Gap}=\frac{\left|\mathcal L(\eta^*(c_\text{proxy});c_\text{target})-\mathcal L(\eta^*(c_\text{target});c_\text{target})\right|}{\left|\mathcal L(\eta^*(c_\text{target});c_\text{target})\right|},$$
  $\mathcal L(\eta;c)$ = end-of-training loss, $\eta^*(c)=\arg\min_\eta\mathcal L(\eta;c)$, $c$ = configuration (architecture, width, depth, ...). Measured on training loss (following Yang et al. 2022) [s3:41, footnote]; train and validation loss select the same $\eta^*$ in 209 of 218 cells [s3:41].
- **Condition 1: global update-to-weight ratio invariance** [s5:16-21]: $\rho(W)=\|\Delta W\|_F/\|W\|_F$; requires $\rho(W)=\mathcal O(1)$ as $d_\text{model}\to\infty$ for every parameter group. Paper's claims: under SP $\rho=\mathcal O(\eta\sqrt d)$ grows with width; under naive $\mu$P $\rho=\mathcal O(\eta)$ "depends on the learning rate but is width-independent".
- **Condition 2: local per-component update balance** [s5:23-30]: for parameter groups $W_X,W_Y$ at configuration $c$, $\beta_{X/Y}(\eta;c)=\|\Delta W_X\|_F/\|\Delta W_Y\|_F$; the deviation (`eq:cond2_gap`)
$$\Delta\beta_{X/Y}(c_\text{proxy}\to c_\text{target})=\frac{\left|\beta_{X/Y}(\eta^*;c_\text{target})-\beta_{X/Y}(\eta^*;c_\text{proxy})\right|}{\left|\beta_{X/Y}(\eta^*;c_\text{proxy})\right|};$$
  Condition 2 holds when $\beta_{X/Y}$ is preserved between proxy and target.
- SGD vs AdamW balance [s5:39-46]: under SGD $\beta_{M/T}\propto(\eta_M/\eta_T)\gamma_{M/T}$ with $\gamma_{M/T}=\mathrm{RMS}(\nabla_{W_M}\mathcal L)/\mathrm{RMS}(\nabla_{W_T}\mathcal L)$; under AdamW $\eta_\text{eff}(W)=\eta/\sqrt{v_W}$, "the update direction is dominated by gradient sign rather than magnitude", and $\beta_{M/T}$ decouples from $\gamma$.
- Effective-update exponent $\alpha(N_u)$ [E:128]: fit $\log u\sim\alpha\log N_u+\gamma\log d+\log C$ where $u$ is the step-1 effective update RMS (effective update $=\eta_\text{eff}(W,\text{scheme})\cdot\text{grad}(W)$ [E:126]); $\alpha=0$ means width-invariant update.
- Coordinate-check width-spread [E:35]: per hidden block, ratio of largest to smallest seed-averaged mean absolute activation at step 10 across the five widths; table reports the median over the 16 blocks; 1 = width-invariant.
- Scheme labels [s3:21]: "Block-wise $\mu$P" = faithful Vankadara prescription ("literal Vankadara prescription" [B:28]); "Block-wise $\mu$P (approximated)".

## 3. Assumptions

- Stated assumptions of the comparison target (Vankadara et al., as described here) [s2:22-24]: Assumption 3.1 takes all non-SSM components to already follow $\mu$P; claims hold as $N_u,N_x\to\infty$; true-ZOH discretization with growing $N_x$; derived for SGD (and a claim that SSMs fail the feature-learning condition under both SGD and Adam in the infinite-width limit) [s2:19].
- Regime gaps between that derivation and this paper's experiments [A:224]: (i) hybrid vs pure SSM; (ii) AdamW vs SGD; (iii) fixed $N_x=16$ vs growing $N_x$ (proportional scaling of $N_x$ is "impractical at scale because SSM state memory scales as $N_u\times N_x$"); (iv) simplified-ZOH vs true-ZOH. "Whether the same exponents are theoretically optimal under simplified ZOH is not established" [A:224].
- Tensor Programs representability: SSM operations "fall outside its Tensor Programs representability conditions" [s0:3, s2:18]. The paper does not prove anything for hybrids.
- $\mu$P (Yang et al.) theory expects LR transfer only when the coordinate check holds; the paper observes it does not hold on hybrids yet transfer does [s5:7-9].
- Weight decay and $\epsilon$: ablated, not assumed; weight-decay ablation (2k steps) is shorter than the decay timescale $1/(\eta\lambda)$, so it "does not cover the longer training horizons" [s2:32 footnote, E:280 footnote].
- Experimental assumption: all LR sweeps use one tokenizer per dataset; transfer is a statement at fixed data, "no cross-dataset LR-optimality claim" [s3:34-35].

## 4. Rules / parameterization tables

The paper has no single rule table. The parameterizations are given in prose and formulas. Everything in the source about per-parameter rules is below; nothing is filled in from other papers.

### 4.1 Scheme definitions [s3:18-28]

| Scheme | Embeddings | Hidden layers | Output head | LR |
|---|---|---|---|---|
| SP [s3:23] | not stated (all weight matrices: $W\sim\mathcal N(0,1/\sqrt{d_\text{model}})$ per element, as printed) | same | same | one shared $\eta$ for all parameters |
| Naive $\mu$P [s3:24] | $\mathcal N(0,1)$ | $\mathcal N(0,1/d_\text{model})$ | zeros | hidden-layer LR $=\eta_\text{base}/d_\text{model}$ |
| Block-wise $\mu$P (faithful) [s3:25] (the per-column split of "naive $\mu$P on Transformer components" is our structuring) | naive $\mu$P on Transformer components | naive $\mu$P on Transformer components | naive $\mu$P | SSM components per Vankadara et al. Table 1: init scales $\sigma_B,\sigma_C$ and LRs $\eta_A,\eta_B,\eta_C$ in $(N_u,N_x)$ |
| Block-wise $\mu$P (approximated) [s3:27, A:117-124] | same as faithful | same | same | keeps faithful init scales and $\eta_C$; $\eta_A,\eta_B$ use the naive-$\mu$P exponent |

Not specified anywhere in the source for naive $\mu$P: LR for embeddings, output head, norm gains, biases, $A_{\log}$, $B$, $C$, $\Delta$/dt projection, conv1d, $D$ skip, gates; initialization of those SSM parameters; any residual-branch/depth multiplier; any $\epsilon$ or weight-decay rule; SP's embedding/head init. In the Muon ablation the paper says the "embeddings, output head, norms, SSM parameters" use AdamW "with the naive-$\mu$P groups" [E:385], but the group LRs themselves are not listed. The Mamba/GLA statement: "Every GLA weight is a real-valued, fan-in-scaled projection, so naive $\mu$P applies to it as to the Transformer blocks" [C:275].

### 4.2 SSM per-component rules (faithful / Vankadara Table 1 as quoted) [A:113-117, A:136-144]

Asymptotic scalings quoted [A:113, A:117]:

| Component | Init scale | LR scaling |
|---|---|---|
| $A_{\log}$ | not stated | $\eta_A\in\Theta(N_u)$ |
| $B$ | $\sigma_B\in\Theta(\sqrt{N_x/N_u})$ | $\eta_B\in\Theta(1/\sqrt{N_u})$ |
| $C$ | $\sigma_C\in\Theta(1/\sqrt{N_xN_u})$ | $\eta_C\in\Theta(1/(N_x\sqrt{N_u}))$ |
| $\Delta$/dt, conv1d, $D$, in_proj, out_proj, gate | None in the source. | None in the source. |

Anchored implementation of the faithful rule at reference width $N_u^\text{ref}=512$ (proxy $w=256$) [A:136-144]:
$$\eta_A(N_u)=\eta_\text{base}\frac{N_u}{N_u^\text{ref}},\quad\eta_B(N_u)=\eta_\text{base}\sqrt{\frac{N_u^\text{ref}}{N_u}},\quad\eta_C(N_u)=\eta_\text{base}\frac1{N_x}\sqrt{\frac{N_u^\text{ref}}{N_u}}.$$
"By construction, all three LRs equal $\eta_\text{base}$ (modulo the $1/N_x$ factor for $\eta_C$) at the reference width." Worked example at $w=1024$ ($N_u=2048$), $\eta_\text{base}=1.0$: $\eta_A=4.0,\ \eta_B=0.5,\ \eta_C=0.031$ [A:144].

Approximated variant [A:117-123] (unanchored, "$N_u=d_\text{inner}$"):
$$\eta_{A_{\log}}=\eta_\text{base}/N_u,\qquad\eta_B=\eta_\text{base}\sqrt{N_x}/N_u,\qquad\eta_C=\eta_\text{base}/(N_x\sqrt{N_u}),$$
keeping $\sigma_B\in\Theta(\sqrt{N_x/N_u})$, $\sigma_C\in\Theta(1/\sqrt{N_xN_u})$. Paper's description [A:124]: "drops the $\Theta(N_u)$ amplification of $\eta_A$ ... and replaces $\eta_B$'s $\Theta(1/\sqrt{N_u})$ with $\Theta(1/N_u)$". Rationale: under AdamW the $g/\sqrt v$ normalization already supplies the $\Theta(N_u)$ amplification, so applying both "produces double normalization that destabilizes training as $N_u$ grows" [A:115].

A further ablation variant: approximated block-wise with $\eta_A=\eta_\text{base}N_u$ [s4:16, B:27, B:46]. The paper does not say that this variant keeps $\eta_B,\eta_C$ as above (it is described only as "approximated ... with $\eta_A$ instead set to $\eta_\text{base}N_u$").

### 4.3 Rules the paper states about other hyperparameters

- Weight decay: ablated with $\lambda\in\{0.0,0.1\}$ [E:279]; no scaling rule; default value used in main experiments not stated in the source.
- Adam $\epsilon$: swept $\{10^{-10},10^{-8},10^{-6},10^{-4}\}$; "the default $10^{-8}$" [E:353, E:376]; no width scaling.
- Batch size / sequence length / duration: no rule; the observed optimal LR shifts with batch size uniformly across widths [D:63, D:83].
- Warmup differs by experiment: 200 steps (hybrid faithful comparison) [A:196], 1000 (Nemotron-H GQA, 20k-step sweeps) [s4:111], 100 (MHA, T:M ratio) [C:333, D:148], 50 (unit interface) [B:23].

## 5. Theorems, lemmas, propositions, corollaries

None in the source. Defined objects with equations: LR transfer gap (`eq:lr_transfer_gap`) [s3:43]; $\rho(W)$ [s5:18]; $\beta_{X/Y}$ and $\Delta\beta_{X/Y}$ (`eq:cond2_gap`) [s5:24-30]. The "Two Conditions" are called a proposal ("We propose a two-condition decomposition", [s5:14]) and "explanatory diagnostics" [s5:129], not a theorem.

## 6. Derivation logic / heuristics

1. $\mu$P keeps $\rho=\|\Delta W\|_F/\|W\|_F=\mathcal O(1)$: SP init $\mathcal N(0,1/\sqrt d)$ and shared $\eta$ shift $\rho$ with $d$; $\mu$P init $\mathcal N(0,1/d)$ and LR $\eta_\text{base}/d$ stabilize it [s2:7-8, s5:18-20].
2. Hybrids add heterogeneous blocks whose gradient magnitudes differ widely [s2:31, E:79-89 (Fig. `fig:appendix_gradient_rms`)]; so a second, local, condition is needed: per-component update ratios $\beta_{X/Y}$ must be width-stable.
3. SGD: $\beta\propto(\eta_M/\eta_T)\gamma$, so $\gamma$'s width-dependence must be cancelled by per-component LR rules (Vankadara's role). AdamW: $\eta_\text{eff}=\eta/\sqrt{v_W}$ already removes gradient-magnitude dependence, so naive $\mu$P gets $\Delta\beta\to0$ "without any per-component LR scaling (interpretive across the SSM boundary)" [s5:36-45]. Cited mechanism: `tomihari2025gradient` (their Thm. 4.7-4.9) on pure Transformers [s5:44, s2:30].
4. Block-wise $\mu$P under AdamW over-corrects: explicit $\eta_A\propto N_u$ "stacks with the normalization AdamW already supplies" [s5:46, s5:120].
5. Why the faithful rule fails even under SGD [s5:90-96, E:130-134]: its predicted cancellation holds at step 1 for $B$ and $C$ (effective-update exponent near 0) but not for $A_{\log}$ ($\alpha=+1.00$); the paper attributes the $A_{\log}$ failure to the simplified-ZOH gap (no $1/N_u$ gradient decay is present in its gradients; under naive $\mu$P $A_{\log}$ already has $\alpha=+0.86$ at step 1).
6. Optimizer ablation (Section 7.10) isolates $g/\sqrt v$ as the load-bearing Adam component; momentum and weight decay are not [E:417-419].
7. Coordinate checks do not predict LR transfer on hybrids [s5:7-9].

## 7. Empirical claims

General setup [s3:30-37, A:80-107]: datasets WikiText-2 (2.39M tokens, GPT-2 BPE, vocab 50,257), WikiText-103 (~120M, tiktoken cl100k_base, 100,277), FineWeb-Edu 500M subset (cl100k_base); default sequence length 128, batch 64 (8,192 tokens/step), 2k or 20k steps (16M or 164M tokens), 60k steps (492M tokens) at 1.24B parameters; the 5.0B-token and 24.9B-token runs use sequence length 2048 and the transferred LR, no re-sweep. Total compute about 5,500 GPU-hours over 4,500+ configurations on A6000/A5000/A100 [A:46]. Per-config wall time (`tab:per_config_time`, HHHH $d=16$, A6000; $w$=256 / 512 / 1024: 71M / 181M / 518M parameters, 3.1 / 7.1 / 17.1 min at 2k steps, about 16 / 55 / 191 min at 20k) [A:52-66]. Tuning-cost saving at target $w=1024$ [A:68-77]: SP 7-LR sweep 7x17.1 min = 2.0 GPU-h (2k steps), 7x191 min = 22.3 GPU-h (20k); naive $\mu$P (3-LR proxy sweep at $w=256$ + 1 target run) 26.4 min = 0.44 GPU-h, and 239 min = 4.0 GPU-h; saving 78% (4.5x) and 82% (5.6x); about 84% (6.4x) extrapolated to $w=2048$. Dataset coverage (`tab:dataset_coverage`, 8,192 tokens/step) [A:85-101]: WikiText-2 2.39M tokens, 292 steps/epoch (2k steps = 6.9 epochs, 20k = 68); WikiText-103 about 120M, 14,648 steps/epoch (14% epoch at 2k, 1.37 epochs at 20k); FineWeb-Edu 500M, 61,035 steps/epoch (3.3% at 2k, 33% at 20k). Implication stated: the WikiText-2 2k-step width-transfer grid is about 7 passes, i.e. data replay [A:104]. Single seed unless stated. LR grid 7-point $\{0.003,0.01,0.03,0.1,0.3,1.0,3.0\}$ (WikiText-2 sweeps) [s1:26]; "div" = loss $>20$ [C:6].

### 7.1 Width transfer, WikiText-2, 2k steps (`tab:width_transfer`) [s4:40-65]

Optimal LR at each (scheme, architecture, width); widths 256 / 512 / 1024.

| Arch | Naive $\mu$P | Block-wise (approx.) | Block-wise (faithful) | SP |
|---|---|---|---|---|
| MM | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| TT | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.003 / 0.001 / 0.0003 |
| MTMT | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| MHMH | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.003 / 0.003 / 0.001 |
| HMHM | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.003 / 0.003 / 0.001 |
| HHHH | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.003 / 0.003 / 0.001 |
| HTHT | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 3.0 / 1.0 / 1.0 | 0.003 / 0.003 / 0.001 |
| Transfers? | Yes (0/7 shift) | Partially (4/7 shift) | Drifts (6/6 SSM-bearing shift) | No (7/7 shift) |

Caption: "uniform shading within each row means LR transfer ... The SP grid for MM and MTMT starts at 0.003." Claims: naive $\mu$P "is the unique scheme that transfers cleanly" [s4:28].

### 7.2 Unit interfaces: max stable LR (`tab:max_stable_lr`) [B:20-94]

1k steps (warmup 50) on WikiText-2; LR grid $\{0.001,0.003,0.01,0.03,0.1,0.3,1.0\}$; entry 1.0 = stable at grid max. Widths 128 / 256 / 512 / 1024 / 2048. For every interface, naive $\mu$P, block-wise (approx.) and block-wise (faithful) are 1.0 at all five widths. Remaining rows:

| Interface | SP | approx. with $\eta_A=\eta_\text{base}N_u$ |
|---|---|---|
| TT | 1.0 / 0.30 / 0.30 / 0.30 / 0.03 | (not run) |
| TM | 0.30 / 0.30 / 0.30 / 0.10 / 0.03 | 0.03 / 0.03 / 0.01 / $\le$0.003 / $\le$0.003 |
| TH | 0.30 / 0.30 / 0.30 / 0.10 / 0.03 | (not run) |
| MT | 1.0 / 0.30 / 0.30 / 0.30 / 0.10 | 0.03 / 0.01 / 0.01 / $\le$0.003 / 0.01 |
| MM | 1.0 / 0.30 / 0.30 / 0.30 / 0.10 | 0.03 / 0.01 / 0.01 / $\le$0.003 / $\le$0.003 |
| MH | 0.30 / 0.30 / 0.30 / 0.30 / 0.10 | (not run) |
| HT | 1.0 / 1.0 / 0.30 / 0.30 / 0.10 | (not run) |
| HM | 1.0 / 0.30 / 0.30 / 0.30 / 0.03 | (not run) |
| HH | 1.0 / 0.30 / 0.30 / 0.30 / 0.10 | (not run) |

Claims [s4:14-17]: naive $\mu$P stable to $\eta=1$ in every cell and, in extended sweeps, to $\eta=3$ on MHMH and HHHH and $\eta=10$ on MHMH (`tab:full_sgd_vs_adamw`); SP window shrinks from 0.30-1.0 at $w=128$ to 0.03-0.10 at $w=2048$; the $\eta_A=\eta_\text{base}N_u$ variant collapses to $\eta\le0.01$ at $w\ge256$ on serial SSM interfaces.

### 7.3 Depth [s4:19-20, B:98-113, C:9-53]

- Depth 4-32 on 8 architectures (MM, TT, MTMT, MHMH, HHHH, HTHT, TMTM, THTH) at $w=512$, 2k steps WikiText-2: naive $\mu$P keeps $\eta^*=1.0$ in all 32 cells; approximated block-wise in 23 (moves to 3.0 on MM at every depth and in five hybrid cells at $d\le8$); faithful drifts to 3.0 in 25 of the 28 SSM-bearing cells and destabilizes at $\eta\ge10$ in all 28 [s4:19]. The per-cell table is not in the TeX (figure `fig_depth_scheme_comparison.png`, `fig:phase2_depth_scaling`).
- Joint depth-width, `tab:full_depthwidth` (WikiText-103, 2k steps, naive $\mu$P; columns $\eta=0.3/1.0/3.0$ and gap at $\eta=1$) [C:24-53]:

| Arch | $d$, $w$ | 0.3 | 1.0 | 3.0 | Gap @1 |
|---|---|---|---|---|---|
| MHMH | 8, 256 | 4.508 | *4.304 | 4.318 | 0.00% |
| | 8, 512 | 4.488 | 4.253 | *4.230 | 0.55% |
| | 8, 1024 | 4.403 | *4.140 | 4.204 | 0.00% |
| | 16, 256 | 4.411 | *4.219 | 4.241 | 0.00% |
| | 16, 512 | 4.495 | *4.262 | 4.843 | 0.00% |
| | 16, 1024 | 4.453 | *4.164 | 4.246 | 0.00% |
| | 32, 256 | 4.329 | *4.144 | 4.819 | 0.00% |
| | 32, 512 | 4.437 | *4.205 | 4.305 | 0.00% |
| | 32, 1024 | 4.388 | *4.096 | 4.206 | 0.00% |
| HHHH | 8, 256 | 4.527 | *4.352 | 4.363 | 0.00% |
| | 8, 512 | 4.458 | *4.232 | 4.258 | 0.00% |
| | 8, 1024 | 4.413 | *4.135 | 4.156 | 0.00% |
| | 16, 256 | 4.562 | *4.392 | 4.465 | 0.00% |
| | 16, 512 | 4.504 | *4.252 | 4.359 | 0.00% |
| | 16, 1024 | 4.384 | *4.097 | 4.161 | 0.00% |
| | 32, 256 | 4.366 | *4.198 | 4.293 | 0.00% |
| | 32, 512 | 4.364 | *4.170 | 4.226 | 0.00% |
| | 32, 1024 | 4.476 | *4.201 | 4.288 | 0.00% |

(`*` = bold in the source.) Claims: transfer from proxy ($w=256,d=8$, about 58M parameters MHMH, 61M HHHH) to target ($w=1024,d=32$, about 624M MHMH, 830M HHHH), an 11x-14x parameter increase, with 0.0% gap [s4:67, C:12]; the 3-point grid does not sample the basin between $\eta=1$ and 3; cells where $\eta=3$ wins by less than 1% "should be read as basin-edge sampling artifacts" [C:26].
- Depth to 1.88B parameters, `tab:depth_1p88b` (MHMH, $w=1024$, WikiText-103, 2k steps, effective batch 64, one seed, validation loss; $\eta^*$ best of $\{0.3,0.5,0.7,1.0,1.5,2.0,3.0\}$) [C:171-185]:

| Depth | Parameters | $\eta^*$ | $\Delta$ (nats) | $\Delta$ (%) |
|---|---|---|---|---|
| 48 | 834M | 1.0 | 0.000 | 0.00 |
| 64 | 1.04B | 1.0 | 0.000 | 0.00 |
| 96 | 1.46B | 0.7 | 0.043 | 1.06 |
| 128 | 1.88B | 1.5 | 0.004 | 0.09 |

Paper: "this bounds the cost of reusing $\eta=1.0$ rather than establishing a 0% gap" [C:169].

### 7.4 Width 2048 and fine-grained LR [C:94-213]

- `tab:full_w2048_naive` (WikiText-103, 2k steps, naive $\mu$P, $w=2048$), $\eta=0.3/0.5/0.7/1.0/1.5/2.0/3.0$ [C:107-114]: MHMH 4.234 / 4.070 / 3.989 / 3.934 / *3.907 / 3.984 / 4.044, gap@1 0.70%; HHHH 4.480 / 4.296 / 4.209 / 4.161 / *4.121 / 4.173 / 4.270, gap@1 0.97%. `tab:full_w2048_sp` ($\eta=0.001/0.003/0.01$): MHMH *3.935 / 4.102 / 11.3; HHHH *4.211 / 4.341 / 10.8 [C:121-128]. Claims: 2k-step optimum $\eta=1.5$ at $w=2048$; at 20k steps it shifts back to 1.0 (MHMH); SP at $w=2048$ survives only at $\eta\le0.003$; naive $\mu$P beats SP by 0.7% (MHMH) and 2.1% (HHHH) [C:99-100]. Parameter counts: MHMH 1.24B, HHHH 1.66B.
- `tab:w2048_multiseed` (MHMH $w=2048$, WikiText-103, validation loss, seeds 42/123/456; means) [C:142-159]: per-seed values (42 / 123 / 456) then mean. 20k steps: $\eta=0.7$ 3.234 / 3.237 / 3.238, mean 3.236; **1.0** 3.223 / 3.231 / 3.229, mean 3.228; 1.5 3.636 / 3.415 / 3.500, mean 3.517; 2.0 3.661 / 3.563 / 3.481, mean 3.568. 60k steps: $\eta=0.5$ 3.290 / 3.284 / 3.275, mean 3.283; 0.7 3.260 / 3.257 / 3.256, mean 3.258; **1.0** 3.215 / 3.227 / 3.220, mean 3.220; 1.5 3.315 / 3.301 / 3.254, mean 3.290. (0.5 not run at 20k; 2.0 not run at 60k.) Claims: $\eta=1.0$ is the argmin at every seed at both horizons; 0/24 divergences; CV about 0.1%; at 60k "training loss favors $\eta\le0.7$ while the validation loss still selects $\eta=1.0$" [C:138-140].
- Chinchilla-horizon run [C:161-164]: same model at $\eta=1.0$ on FineWeb-Edu, 190k steps at sequence length 2048, effective batch 64 = 24.9B tokens (about 20 tokens/parameter), validation loss 2.577, zero-shot average 0.50; "one LR and one seed ... does not measure a transfer gap".
- Fine-grained LR sweep `tab:full_finegrained` (WikiText-103, 2k steps, naive $\mu$P) [C:196-213]:

| Arch | $w$ | 0.3 | 0.5 | 0.7 | 1.0 | 1.5 | 2.0 | 3.0 | Gap @1 |
|---|---|---|---|---|---|---|---|---|---|
| MHMH | 256 | 4.411 | 4.290 | 4.262 | 4.218 | *4.202 | 4.209 | 5.523 | 0.38% |
| | 512 | 4.495 | 4.354 | 4.301 | 4.265 | *4.240 | 4.249 | 4.255 | 0.59% |
| | 1024 | 4.453 | 4.285 | 4.221 | 4.170 | *4.145 | *4.145 | 4.264 | 0.60% |
| HHHH | 256 | 4.562 | 4.468 | 4.421 | 4.403 | *4.387 | 4.399 | 4.443 | 0.36% |
| | 512 | 4.504 | 4.368 | 4.294 | 4.268 | *4.255 | 4.286 | 4.349 | 0.31% |
| | 1024 | 4.386 | 4.217 | 4.142 | 4.107 | *4.083 | 4.126 | 4.174 | 0.59% |

Claims: curves superimpose across widths; 2k-step optimum $\eta=1.5$ at every width, $\eta=1.0$ costs at most 0.6%; transfer gap 0.0% at the grid optimum; at 20k steps (HHHH, intermediate points with 1000-step warmup) optimum $\eta=1.0$ at all three widths with basin $[0.5,1.5]$ (per-cell spread $\le0.7\%$), $\eta=2.0$ at $w=1024$ unstable (229 spikes, final loss 3.80) [C:190-194].

### 7.5 Convergence, seeds, FineWeb, scale [D:4-55, C:56-91]

- `tab:convergence` (20k steps, WikiText-103, naive $\mu$P, loss at $\eta=1.0$): HHHH 3.514 / 3.270 / 3.191 ($w$=256/512/1024); MHMH 3.741 / 3.317 / 3.171; MTMT 3.607 / 3.495 / 3.158; $\eta=1.0$ optimal at all 9 cells; SP divergence rate on the 3-LR x 3-width grid ($\eta\in\{0.3,1.0,3.0\}$): HHHH 67% @2k and 100% @20k, MHMH 67% / 100%, MTMT 78% / 100% [D:11-28]. At $w=256$, $\eta=0.3$ briefly leads at steps 3k-14k ("self-correcting") [D:8].
- Multi-seed (seeds 42, 123, 456; HHHH and MHMH; widths 256 and 1024; 36 configs; 2k steps WikiText-103): $\eta=1.0$ optimal in 12/12 per-seed conditions; gap 0.0% at every seed; cross-seed CV $\le1.7\%$ at the optimum (mean 1.2%); MHMH $\eta=3.0$ at $w=256$ has CV about 5.8% [D:40-55].
- FineWeb-Edu, `tab:fineweb` (20k steps, 164M training tokens from a 500M subset) [C:61-83]:

| Arch | Scheme | $w=256$ loss (opt. LR) | $w=1024$ opt. LR | Transferred | Retuned |
|---|---|---|---|---|---|
| HHHH | Naive $\mu$P | 4.467 ($\eta$=1.0) | 1.0 | 4.115 | --- |
| HHHH | SP | 4.452 ($\eta$=0.003) | 0.001 | 4.194 | 4.149 |
| MHMH | Naive $\mu$P | 4.313 ($\eta$=1.0) | 1.0 | 3.993 | --- |
| MHMH | SP | 4.315 ($\eta$=0.003) | 0.001 | 4.339 | 3.998 |
| MTMT | Naive $\mu$P | 4.451 ($\eta$=1.0) | 1.0 | 4.033 | --- |
| MTMT | SP | 4.460 ($\eta$=0.003) | 0.001 | 4.403 | 4.052 |

Claims: naive $\mu$P gap 0.0%; SP optimum shifts 3x ($0.003\to0.001$), penalty 1.1-8.7% [s4:69, C:65].
- Downstream, 5.0B tokens (38k steps, MHMH on FineWeb-Edu, $\eta=1.0$ transferred from $w=256$, $d=16$; about 0.6x Chinchilla-optimal) [s4:72-100]: `tab:downstream` zero-shot (HellaSwag acc_n / PIQA / WinoGrande / ARC-E / ARC-C acc_n / LAMBADA / Avg): published Mamba-370M 46.5 / 69.5 / 55.3 / 55.1 / 28.0 / 55.6 / 51.7; Pythia-410M 40.6 / 66.9 / 53.8 / 52.1 / 24.6 / 51.4 / 48.2 (both 300B tokens, The Pile). Retrained on FineWeb-Edu 5B: Mamba-370M 34.6 / 61.6 / 53.8 / 55.0 / 26.2 / 19.9 / 41.9; Pythia-410M 33.1 / 63.2 / 50.4 / 54.3 / 26.3 / 27.2 / 42.4; MHMH-312M (GPT-NeoX tokenizer, vocab 50304) 35.1 / 64.1 / 52.8 / 57.2 / 26.1 / 29.2 / 44.1; MHMH-415M (cl100k_base) 34.3 / 64.3 / 51.9 / 55.9 / 26.5 / 27.7 / 43.4. The paper's goal: "the transferred LR produces a competitive model without retuning", "not to claim architectural superiority" [s4:73]. Validation loss curve: 5.45 (step 500) to 2.96; proxy $w=256$, 65M parameters (`fig:fineweb`) [C:88-89].

### 7.6 Robustness [D:58-165, 241-247]

- Batch size, `tab:batchsize` (naive $\mu$P, 2k steps, WikiText-103; width gap = $w=256$ optimum applied to $w=1024$): MHMH gap 0.5% / 0.0% / 0.3% / 0.0% and optimal LR 0.7-1.0 / 1.0 / 1.5-2.0 / 1.5-2.0 at batch 8 / 16 / 32 / 64; HHHH gap 0.0% / 1.1% / 0.0% / 0.0% and optimal LR 0.5 / 0.7-1.0 / 1.0 / 1.5. Claim: smaller batches shift the optimum down (about 1.5 at $b=64$ to 0.5-0.7 at $b=8$) "but this shift is width-independent"; all gaps $\le1.1\%$ [D:63-83]. (No LR rescaling with batch is applied or prescribed.)
- Sequence length: 72 configs (HHHH/MHMH/TT x $w\in\{256,1024\}$ x 3 LRs x seq 128-1024, constant 8192 tokens/step), plus 18 runs at seq 2048; $\eta=1.0$ optimal in all 24/24 conditions at 128-1024 and all 6 cells at 2048; gap 0.0%; zero divergences in 90 runs [D:90-93]. `tab:seqlen` losses at $\eta=1.0$ (seq 128/256/512/1024): HHHH $w$=256 4.399 / 4.100 / *4.074 / 4.477, $w$=1024 4.102 / 4.262 / 4.215 / 4.509; MHMH $w$=256 4.213 / 4.388 / 4.580 / *4.084, $w$=1024 4.161 / 4.323 / 4.300 / 4.338; TT $w$=256 4.258 / 4.235 / 4.454 / 4.267, $w$=1024 4.255 / 4.459 / 4.207 / 4.547. Sensitivity $\eta=1.0$ vs 3.0: HHHH 0.01-0.10, MHMH 0.02-1.4 (one outlier), TT 0.41-0.70 [D:117].
- Parallel T:M ratio: `tab:tm_params` ($d_\text{model}=512$): `expand`=1: $d_\text{inner}$ 512, attention 1.05M, SwiGLU FFN 2.16M, T total 3.21M, M total 0.85M, T:M 3.8:1, H block 4.06M; `expand`=2: 1024, 1.05M, 2.16M, 3.21M, 1.69M, 1.9:1, 4.91M; `expand`=4: 2048, 1.05M, 2.16M, 3.21M, 3.39M, 0.9:1, 6.60M [D:126-139]. 252 configs (6 patterns = 3 uniform + `het_alt`, `het_taper`, `het_reverse`; 3 widths; naive $\mu$P and SP; 7 LRs; WikiText-2, 2k steps, warmup 100): naive $\mu$P 0.0% gap for all 6; SP 0.0% for 5/6 but 1144% for `expand`1; `het_taper` best loss 0.114 vs 0.130 for `expand`=2 [D:141-162].
- Serial T:M ratio, `tab:serial_ratio` (depth 16, WikiText-2, 2k steps; widths 256 / 512 / 1024) [D:173-196]:

| Pattern (%M) | Naive $\mu$P | Block-wise (approx.) | Block-wise (faithful) | SP |
|---|---|---|---|---|
| TT (0%) | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 0.003 / 0.003 / 0.003 |
| M1T3 (25%) | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 3.0 | 1.0 / 3.0 / 1.0 | 0.003 / 0.003 / 0.003 |
| MTMT (50%) | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| M3T1 (75%) | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 3.0 | 1.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| JAMBA 1:7 (87.5%) | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| MM (100%) | 1.0 / 1.0 / 1.0 | 1.0 / 3.0 / 3.0 | 3.0 / 3.0 / 1.0 | 0.010 / 0.003 / 0.003 |
| Transfers? | Yes (0/6 shift) | Partially (4/6 shift) | Drifts (5/6 shift) | No (4/6 shift) |

Patterns: M1T3 = `MTTTMTTTMTTTMTTT`, M3T1 = `MMMTMMMTMMMTMMMT`, Jamba = `MMMMMMMTMMMMMMMT` [D:170]. `tab:serial_ratio_loss` (approximated block-wise, $w=1024$; loss at $\eta=1.0$ / best loss (best $\eta$) / penalty): TT 1.048 / 1.048 (1.0) / 0.0%; M1T3 0.755 / 0.725 (3.0) / 4.2%; MTMT 0.734 / 0.734 (1.0) / 0.0%; M3T1 0.818 / 0.600 (3.0) / 36.4%; JAMBA 0.852 / 0.630 (3.0) / 35.2%; MM 1.144 / 0.916 (3.0) / 24.8% [D:214-225]. Jamba SP: proxy $\eta=0.01$ at $w=256$ gives catastrophic loss at $w=1024$ where $\eta^*=0.003$ [D:236].
- Gradient clipping: $\{\text{off},0.5,1.0,5.0\}$ on MHMH $w\in\{256,1024\}$, $\eta\in\{0.5,1.0,1.5\}$, 2k steps WikiText-103 (24 configs): at $\eta=1.0$ loss varies by $\le0.020$ nats; optimal LR unchanged; max grad norm below about 5 without clipping [D:244-247].
- Boundary conditions listed [D:250-276]: (i) SP optimum shifts 3-10x; (ii) approximated block-wise on SSM-heavy serial layouts, 4-36% penalty; (iii) faithful block-wise under AdamW +5.6 to +7.7% loss, optimum drifts at 2k steps; (iv) SGD does not exhibit the transfer behavior.

### 7.7 Block-wise $\mu$P vs naive [A:129-230]

- `tab:vankadara_faithful_sanity` (pure Mamba, plain SGD, 20k steps WikiText-103, no clipping; final training loss; naive $w$=128 / block-wise $w$=128 / naive $w$=1024 / block-wise $w$=1024) [A:150-167]: $\eta=0.3$: 10.39 / 8.23 / 8.83 / 8.34; 1.0: 9.52 / 7.01 / 7.92 / 7.43; 3.0: 7.88 / 6.64 / 7.38 / 6.79; 10: 6.58 / 6.30 / 6.88 / 6.34; 30: 5.96 / 6.05 / 6.39 / 5.95; 100: 5.55 / DIV (step 942) / 6.00 / 5.96. Claim: the rule gives lower loss at low-mid LR; diverges at $\eta=100$, $w=128$ (loss to 5706 at step 942); differs from Vankadara's Figure 3 stability window; proximate cause $N_u/N_x$: 16 at $w=128$ but 128 at $w=1024$ [A:169-177]. A follow-up sweep with $N_u=16N_x$ at all widths gives lower loss than naive at $\eta\in[0.3,30]$ at every width [A:177].
- `tab:vankadara_faithful_hybrid_adamw` (AdamW, 20k steps, WikiText-103, $\eta_\text{base}=1.0$, warmup 200; naive / block-wise / gap) [A:193-215]: HHHH 256: 3.514 / 3.712 / +5.6%; 512: 3.270 / 3.500 / +7.0%; 1024: 3.192 / 3.414 / +7.0%; MHMH 256: 3.741 / 3.957 / +5.8%; 512: 3.317 / 3.520 / +6.1%; 1024: 3.171 / 3.395 / +7.1%; MTMT 256: 3.607 / 3.835 / +6.3%; 512: 3.495 / 3.762 / +7.7%; 1024: 3.158 / 3.403 / +7.7%. Approximated variant: within 0.5% of naive at $w=1024$ (MHMH 20k steps: 0.44% train, 0.34% validation) [A:126, A:191].
- Faithful rule on the 2k-step width-transfer grid: drifts on all SSM-bearing architectures; $\eta=3.0$ at $w=1024$ diverges on all seven (MM, MTMT, MHMH, HMHM, HHHH, HTHT, JAMBA), optimum collapses to 1.0; $\eta^*=3.0$ preferred at smaller widths on 5 of 7; only TT preserves $\eta^*=1.0$ [A:185-187].

### 7.8 Nemotron-H, GLA, Mamba-2 [s4:102-128, C:216-348]

- `tab:nemotron` (Nemotron-H reproduction, WikiText-103, 20k steps, warmup 1000, GQA ratio 4, no RoPE; naive $\mu$P $\eta\in\{1,3,5\}$, SP $\{0.001,0.003,0.01\}$) [s4:108-125]: depth 16 naive $\mu$P best LR 1.0, losses $w$=256/512/1024 = 3.760 / 3.344 / 3.369, gap 0.0%; depth 16 SP best 0.001-0.003, 3.775 / 3.382 / 3.356, gap 1.9%; depth 32 naive 3.527 / 3.313 / 3.138, 0.0%; depth 32 SP 3.542 / 3.350 / 3.152, 1.9%. Claim: $\eta\in\{1,3,5\}$ within about 3% of optimum; SP optimum shifts 3x [s4:127-128]. Layout: depth 16 `NFNFNFNFAFNFNFNF` (7 N, 8 F, 1 A; 6.2% attention), depth 32 `NFNFNFNFNFNFNFNFAFNFNFNFNFNFNFNF` (15 N, 16 F, 1 A; 3.1%); $N_x=16$ (production Nemotron-H 8B uses $N_x=128$); dense attention [C:309-323].
- `tab:nemotron_mha_vs_gqa` [C:330-346]: MHA no RoPE (2k steps, warmup 100): depth 16 best LR 3.0, 4.219 / 4.120 / 4.151, gap 0.07%; depth 32 best LR 3.0, 4.453 / 4.113 / 4.067, gap 0.00%; GQA no RoPE (20k steps, warmup 1000): depth 16 best LR 1.0, 3.760 / 3.344 / 3.369, 0.00%; depth 32 best LR 1.0, 3.527 / 3.313 / 3.138, 0.00%.
- GLA: `tab:gla` (`GTGT`, depth 16, WikiText-103, 20k steps, one seed, validation loss; $\eta=0.3/1.0/3.0$) [C:278-291]: $w$=256 (60M) 3.732 / *3.708 / 3.785; $w$=512 (137M) 3.575 / *3.556 / 3.587; $w$=1024 (342M) 3.488 / *3.450 / 3.501; $\eta^*=1.0$ at every width.
- Mamba-2 in MHMH: `tab:full_mamba2_naive` ($\eta=0.5/0.7/1.0/1.5/2.0/3.0/5.0$) $w$=256: 4.190 / 4.142 / 4.113 / 4.117 / *4.093 / 4.096 / 4.318, gap@1 0.48%; $w$=1024: 4.360 / 4.299 / 4.253 / 4.235 / *4.232 / 4.332 / 4.480, gap@1 0.51%. `tab:full_mamba2_sp` ($\eta=0.0003/0.001/0.003/0.01/0.03$): $w$=256: 5.163 / 4.541 / 4.247 / *4.198 / 4.825; $w$=1024: 4.624 / *4.342 / 4.384 / 4.580 / 11.3. SP optimum shifts 10x ($0.01\to0.001$) [C:222-250].
- SP fair baseline `tab:full_sp_fair` (WikiText-103, 20k steps; $\eta=0.0003/0.001/0.003/0.01/0.03$) [C:254-267]: MHMH $w$=256: 4.181 / 3.826 / *3.774 / 3.858 / 4.505; MHMH $w$=1024: 3.267 / *3.210 / 3.635 / 3.853 / 11.5; MTMT $w$=256: 4.004 / 3.685 / *3.615 / 3.671 / 4.462; MTMT $w$=1024: 3.226 / *3.186 / 3.559 / 11.5 / 11.5.

### 7.9 Coordinate checks and gradients [E:4-168, s5:4-9]

- Setup: 10 steps at 5 widths (128, 256, 512, 1024, 2048), 5 seeds, mean absolute activation per block (WikiText-103 per `fig:overall_central_obs`) [E:7, s1:8].
- Median width-spread, `tab:coord_check_spread` (step 10, 16 blocks) [E:39-61]: TT: naive 1.52, SP 819; GTGT: naive 1.23, SP $7.3\times10^3$; HHHH: naive 2.78, approx 2.45, faithful 5.71, SP $6.0\times10^7$; MHMH: naive 4.23, approx 3.33, faithful 65.67, SP $1.4\times10^9$. Claim: all four schemes fail the coordinate check on hybrids; logit-level magnitudes are comparable across $\mu$P variants (2.0-5.4 at step 10, width-spread $\le2.5\times$) [E:18]; activations monotone in depth (block 0 < 8 < 15) [E:31].
- `tab:gradient_norm_init` (MT interface, no optimizer step; widths 128 / 256 / 512 / 1024 / 2048): SP 0.6 / 0.9 / 1.2 / 1.7 / 2.5; naive $\mu$P 0.1 / 0.2 / 0.3 / 0.4 / 0.5; block-wise $\mu$P 0.1 / 0.2 / 0.3 / 0.4 / 0.5 [E:95-111]. Text: SP $0.60\to2.48$ and $\mu$P $0.12\to0.50$ (both about 4x) [E:113].
- `tab:condition2_gap` ($\Delta\beta$ in %, proxy width 128, MHMH $d=16$, expand 2, $N_x=16$, $\eta_\text{base}=1.0$, steps 50-200, 3 seeds) [s5:48-68]:

| Optimizer | Scheme | $A_{\log}$/FFN 128->256 | 128->512 | in_proj/FFN 128->256 | 128->512 |
|---|---|---|---|---|---|
| AdamW | Naive $\mu$P | 20% | 21% | 4% | 5% |
| AdamW | Block-wise $\mu$P | 166% | 436% | 15% | 20% |
| SGD | Naive $\mu$P | 235% | 342% | 0% | 0% |
| SGD | Block-wise $\mu$P | 233% | 835% | 23% | 31% |

- `tab:vankadara_step1_split` (SGD, base LR 1; effective-update exponent $\alpha(N_u)$; fit over $d\in\{128,256,512\}$, $\texttt{ssm\_expand}\in\{1,2,4\}$, $\texttt{ssm\_d\_state}\in\{8,16,32,64\}$, 3 seeds, 200 steps, $n=108$ per row) [s5:98-116, E:117-128]:

| Component | Scheme | $\alpha$ step 1 | $\alpha$ stable (steps 100-199) | $\Delta\alpha$ |
|---|---|---|---|---|
| $A_{\log}$ | naive | +0.86 | +1.55 | +0.68 |
| $A_{\log}$ | faithful | **+1.00** | +3.42 | +2.42 |
| $B$ | naive | +0.99 | +1.33 | +0.34 |
| $B$ | faithful | **+0.006** | +1.35 | +1.34 |
| $C$ | naive | +1.00 | +1.34 | +0.33 |
| $C$ | faithful | **+0.029** | +0.71 | +0.68 |

Claims [E:130-156]: faithful delivers the predicted invariance at step 1 for $B$ and $C$ but not for $A_{\log}$; the invariance does not survive training; stable-window exponents are LR-specific operating points (coefficients inflate 4-18x between $\eta=1$ and $\eta=10$); under AdamW pooled log-residuals are heavy-tailed (excess kurtosis +5 to +19); outliers cluster in `expand`$\in\{2,4\}$ at extreme $d$; under AdamW the faithful $A_{\log}$ update has the cleanest log-log structure yet block-wise underperforms naive.

### 7.10 Optimizer ablations [s5:71-87, E:171-422]

- `tab:optimizer_ablation` (HHHH $d=16$, naive-$\mu$P groups, 2k steps WikiText-103, $\eta\in\{0.001,\dots,1.0\}$; best loss at $w$=256 / $w$=1024 / number of the 7 LRs at which $w=1024$ is lower): AdamW 4.392 / 4.099 / 7 of 7; Adam no-momentum ($\beta_1=0$) 4.470 / 4.465 / 7 of 7; SGD + momentum (0.9) 7.732 / 7.955 / 1 of 7; SGD no-momentum 9.398 / 10.803 / 2 of 7. Every best loss is at $\eta=1.0$, the top of the grid [s5:74-86].
- `tab:full_sgd_vs_adamw` (naive $\mu$P, 20k steps WikiText-103, warmup 1000; $\eta=0.3/1.0/3.0/10/30/100$) [E:189-208]: MHMH AdamW $w$=256: 3.566 / *3.518 / 3.616 / 4.018 / 9.909 / 5.445; AdamW $w$=1024: 3.226 / *3.129 / 3.567 / 3.667 / 3.838 / 10.5(div); SGD $w$=256: 6.927 / 6.503 / 6.176 / 5.668 / 5.238 / *5.121; SGD $w$=1024: 7.296 / 6.736 / 6.329 / 6.147 / 5.687 / *5.176. HHHH AdamW $w$=256: 3.505 / *3.487 / 3.581 / div / 4.542 / 10.9(div); AdamW $w$=1024: 3.160 / *3.082 / 3.476 / 3.691 / 3.829 / 10.9(div); SGD $w$=256: 6.870 / 6.374 / 5.986 / 5.506 / 5.233 / *5.122; SGD $w$=1024: 7.389 / 6.856 / 6.399 / 5.841 / 5.403 / *5.174. Claims: SGD needs at least 100x higher LR than Adam, is 46% worse at its best tested LR (MHMH $w$=256: 5.121 vs 3.518) and shows "reversed width scaling" ($w=1024$ worse than $w=256$ at every LR up to 100, by +1.1% to +8.6%) [E:210-212].
- `tab:sgd_extended` (HHHH SGD above $\eta=100$; 20k steps; $\eta=100/300/1000/3000/7000$) [E:221-233]: $w$=256: 5.122 / 5.077 / *5.067 / div / --; $w$=1024: 5.174 / 5.033 / 5.010 / *5.004 / div. Argmin 1000 at $w=256$ and 3000 at $w=1024$; both argmin and stability edge move with width.
- `tab:2x2_matrix` (MHMH; best LR @256, loss @256, best LR @1024, loss @1024) [E:240-254]: naive $\mu$P AdamW 1.0, 3.518, 1.0, 3.129; naive $\mu$P SGD 100, 5.121, 100, 5.176; approximated block-wise $\mu$P SGD (momentum 0.9) 100, 5.122, 100, 5.408 (width gap +5.6% vs +1.1% for naive) [E:257].
- Weight decay, `tab:full_adam_nowd` (naive $\mu$P, 2k steps WikiText-103, $\eta=0.3/1.0/3.0$) [E:283-305]: HHHH $w$=256 WD0: 4.573 / *4.411 / 4.517, WD0.1: 4.561 / *4.404 / 5.013; HHHH $w$=1024 WD0: 4.392 / *4.090 / 4.471, WD0.1: 4.381 / *4.102 / 4.161; MHMH $w$=256 WD0: 4.411 / *4.234 / 4.296, WD0.1: 4.411 / *4.217 / 4.234; MHMH $w$=1024 WD0: 4.455 / *4.165 / 4.300, WD0.1: 4.451 / *4.170 / 4.254; MM $w$=256 WD0: 4.557 / *4.355 / 4.479, WD0.1: 4.549 / *4.361 / 4.447; MM $w$=1024 WD0: 4.599 / *4.397 / 4.452, WD0.1: 4.593 / 4.402 / *4.397. Claim: WD shifts the loss by at most 0.4% and leaves the optimal LR unchanged (footnote: MM $w$=1024 with WD is 0.1% lower at $\eta=3.0$) [E:280].
- Momentum ablation, `tab:full_optim_ablation` (2k steps WikiText-103; $\eta=0.001/0.003/0.01/0.03/0.1/0.3/1.0$) [E:311-338]: MHMH AdamW $w$=256: 9.968 / 8.215 / 6.638 / 5.625 / 4.898 / 4.412 / *4.219; $w$=1024: 9.303 / 7.950 / 6.665 / 5.706 / 5.020 / 4.450 / *4.160; Adam($\beta_1$=0) $w$=256: 9.951 / 8.194 / 6.726 / 5.653 / 4.954 / *4.448 / 4.511; $w$=1024: 9.289 / 7.935 / 6.718 / 5.737 / 5.059 / 4.608 / *4.418; SGD $w$=256: 11.5 / 11.5 / 11.5 / 11.4 / 9.999 / 8.462 / *7.626; $w$=1024: 11.5 / 11.5 / 11.5 / 11.4 / 10.9 / 8.821 / *7.911; SGD no momentum $w$=256: 11.5 x5 / 11.3 / *9.820; $w$=1024: 11.5 x5 / 11.4 / 10.9. HHHH AdamW $w$=256: 9.974 / 8.249 / 6.729 / 5.742 / 5.051 / 4.561 / *4.392; $w$=1024: 9.277 / 7.923 / 6.719 / 5.694 / 4.961 / 4.386 / *4.099; Adam($\beta_1$=0) $w$=256: 9.957 / 8.230 / 6.778 / 5.767 / 5.104 / 4.615 / *4.470; $w$=1024: 9.263 / 7.909 / 6.719 / 5.720 / 5.020 / 4.492 / *4.465; SGD $w$=256: 11.5 / 11.5 / 11.5 / 11.3 / 9.298 / 8.415 / *7.732; $w$=1024: 11.5 / 11.5 / 11.5 / 11.4 / 10.9 / 8.753 / *7.955; SGD no momentum $w$=256: 11.5 x5 / 11.3 / *9.398; $w$=1024: 11.5 x5 / 11.4 / 10.8. Claims [E:340-342]: removing Adam momentum costs 2-9% (MHMH $w$=1024 4.160->4.418, +6.2%; HHHH 4.099->4.465, +8.9%), 3/4 cells keep $\eta^*=1.0$ (MHMH $w$=256 shifts to 0.3); removing SGD momentum is catastrophic (9.4-10.9; 22-38% worse); "only Adam's $g/\sqrt v$ rescaling" is the transfer mechanism.
- Adam $\epsilon$, `tab:adam_eps` (MHMH, 2k steps WikiText-103; $\epsilon=10^{-10}/10^{-8}/10^{-6}/10^{-4}$) [E:355-374]: $\eta=0.5$, $w$=256: 4.306 / 4.293 / *4.260 / 4.557; $w$=1024: 4.287 / 4.286 / *4.281 / 4.852; $\eta=1.0$, $w$=256: 4.236 / 4.209 / *4.177 / 4.316; $w$=1024: 4.176 / 4.167 / *4.150 / 4.447; $\eta=1.5$, $w$=256: 4.219 / 4.211 / *4.163 / 4.243; $w$=1024: 4.156 / *4.148 / 4.209 / 4.302. Claims [E:376-378]: at $\eta=1.0$ varying $\epsilon\in\{10^{-10},10^{-8},10^{-6}\}$ shifts loss by under 0.07 nats; $\eta=1.0$ within 0.5% of the best LR in every cell; $\epsilon=10^{-6}$ is "$\sim0.03$ nats better at both widths" than the default $10^{-8}$; at $10^{-4}$ loss degrades ($+0.10$ nats at $w=256$, $+0.30$ at $w=1024$).
- Sophia and Muon, `tab:sophia_muon` (HHHH and MHMH, naive $\mu$P, $w\in\{256,512,1024\}$, 20k steps, 3 seeds, validation loss; Sophia grid $\{0.03,0.1,0.3\}$, SophiaG $\beta=(0.965,0.99)$, $\rho=0.04$, Hessian every 10 steps; Muon grid $\{0.002,0.005,0.01,0.02,0.05,0.1\}$, momentum 0.95, hidden matrices only, "Muon's own update scaling at $\eta_\text{base}$, without the $\mu$P multiplier", rest AdamW) [E:383-405]: Sophia HHHH $\eta^*=0.1/0.1/0.1$, gap 0.00% (3/3 seeds); Sophia MHMH 0.1/0.1/0.1, 0.00% (3/3); Muon HHHH 0.01/0.01/0.005, gap 3.58% (per seed 2.29-5.74%); Muon MHMH 0.01/0.01/0.005, 7.83% (5.62-10.38%).
- Summary table [E:409-422]: adaptive LR load-bearing; momentum not (2-9% degradation, transfer preserved); weight decay not ($\le0.4\%$).

### 7.11 Numbers in the abstract and introduction

Near-zero gap across widths 256-2048 and depths 4-32 up to billion-parameter scale [s0:3]; optimal LR invariant to width up to 8x [s0:5]; transfers to Nemotron-H at 0.0% gap [s1:34]; $\mu$P-SSM yields 5-8% higher convergence loss on WikiText-103 and its $\eta^*$ drifts on every SSM-bearing architecture [s1:27]. Footnote: on the 7-point grid $\eta^*=1$ at every cell; a finer sweep adds $\{0.5,0.7,1.5,2.0\}$ and shows the basin between 0.5 and 1.5 [s1:26].

## 8. Reference code pointers

None in the source (no repository named; no pseudocode). The Mamba library and Mamba-2/GLA/Sophia/Muon implementations are cited, not linked. Experiment inventory with configuration counts: `tab:appendix:inventory` [A:7-37].

## 9. Notes (ours, not the paper's)

### 9a. Errors / typos / inconsistencies in the paper

1. **SUSPECTED, mixed init conventions for SP vs $\mu$P.** SP: "$W\sim\mathcal N(0,1/\sqrt d)$ per element" [s2:7, s3:23]; $\mu$P: "$\mathcal N(0,1/d)$" [s2:8, s3:24]. With $\mathcal N(\mu,\sigma^2)$ (variance) notation SP would have variance $d^{-1/2}$ (std $d^{-1/4}$), non-standard; with $\mathcal N(\mu,\sigma)$ (std) notation $\mu$P would have std $1/d$, also non-standard. The paper's own claim $\rho_\text{SP}=\mathcal O(\eta\sqrt d)$ [s5:20] is consistent only with SP std $d^{-1/2}$, i.e. variance $1/d$, which equals the $\mu$P hidden init variance (the paper then says the difference is the init [s2:7-8]; the difference between SP and $\mu$P in this setting would then be the LR rule only).
2. **VERIFIED under the per-entry-update model (audit hybrid_ssm_transfer-9a-2, arXiv 2610.01172 v1; v2 unchanged), Condition 1 claim for naive $\mu$P.** The paper says $\rho=\mathcal O(\eta)$ under naive $\mu$P and $\rho=\mathcal O(\eta\sqrt d)$ under SP [s5:20]. Taking an AdamW-like step with entries of size about the LR, a $d\times d$ hidden matrix with init std $d^{-1/2}$ has $\|W\|_F\approx\sqrt d$ and $\|\Delta W\|_F\approx\eta\,d$ for SP (LR $\eta$): $\rho=\eta\sqrt d$ (matches the paper). For $\mu$P with LR $\eta_\text{base}/d$: $\|\Delta W\|_F\approx\eta_\text{base}$, so $\rho\approx\eta_\text{base}/\sqrt d$, not width-independent ($\mu$P keeps the spectral ratio $\Theta(1)$, not the Frobenius one). So under the paper's own SP computation, the stated $\mu$P value does not follow. (Assumption: per-entry update size equals LR; the paper does not define the step size model.)
3. **AMBIGUITY (likely reruns; unstated), same cells, different numbers.** `tab:full_depthwidth` (MHMH/HHHH, $d=16$) and `tab:full_finegrained` are both "WikiText-103, 2k steps, naive $\mu$P" and depth 16 is the stated default [C:7, C:26, C:198]. The $\eta=0.3$ columns agree for MHMH (4.411, 4.495, 4.453) and HHHH $w$=256/512, but HHHH $w$=1024 is 4.384 [C:47] vs 4.386 [C:210]. The HHHH $\eta=3.0$ cells all differ: 4.465 / 4.359 / 4.161 [C:45-47] vs 4.443 / 4.349 / 4.174 [C:208-210]. Other cells: MHMH $w$=256 $\eta=3.0$ is 4.241 [C:35] vs 5.523 [C:204]; MHMH $w$=512 $\eta=3.0$ is 4.843 [C:36] vs 4.255 [C:205]; $\eta=1.0$ values differ by 0.001-0.016 (e.g. HHHH $w$=256: 4.392 [C:45] vs 4.403 [C:208]; $w$=1024: 4.097 vs 4.107). The source does not say these are different seeds or runs.
4. **VERIFIED, 0.03-nats claim (audit hybrid_ssm_transfer-9a-4, arXiv 2610.01172v1).** "$\epsilon=10^{-6}$ slightly outperforms the default $10^{-8}$ ($\sim0.03$ nats better at both widths)" [E:376]; table at $\eta=1.0$: $w$=256 4.209 vs 4.177 (0.032 nats), $w$=1024 4.167 vs 4.150 (0.017 nats) [E:367-368].
5. (Removed: our misreading, the +7.7% cells are within 3-decimal rounding of the losses; audit hybrid_ssm_transfer-9a-5.)
6. **AMBIGUITY, anchoring makes the "faithful" and "approximated" LRs different from naive by a constant, not just by an exponent.** Naive hidden LR is $\eta_\text{base}/d_\text{model}$ (absolute, [s3:24]; at $w=256$ with $\eta_\text{base}=1$: 0.0039). Faithful is anchored so "all three LRs equal $\eta_\text{base}$ ... at the reference width" [A:142], i.e. $\eta_A=\eta_B=1.0$ at $N_u=512$ and $\eta_A=4.0$ at $w=1024$ [A:144]; approximated has $\eta_A=\eta_\text{base}/N_u=1/512$ at $N_u=512$ [A:119]. The source does not state what naive $\mu$P uses for $A_{\log},B,C$, so the SSM-parameter LRs in the three schemes at the same $\eta_\text{base}$ may differ by a width-independent factor of order $10^2$-$10^3$ in addition to the exponent difference; the paper's attribution of the faithful scheme's worse loss to the $\eta_A\propto N_u$ exponent [A:187, s5:46] does not separate these.
7. **AMBIGUITY, $\eta_B$ in the approximated formula.** $\eta_B=\eta_\text{base}\sqrt{N_x}/N_u$ [A:120] contains a $\sqrt{N_x}$ factor that neither the quoted faithful $\eta_B\in\Theta(1/\sqrt{N_u})$ [A:113] nor the prose "replaces ... with $\Theta(1/N_u)$" [A:124] explains (at fixed $N_x=16$ it is a constant factor 4).
8. **AMBIGUITY, attention parameter count vs GQA.** Attention is 1.05M parameters at $d_\text{model}=512$ [D:134-136], which equals $4\cdot512^2=1{,}048{,}576$, i.e. full multi-head ($n_\text{kv}=n_\text{heads}$) while the T block is described as grouped-query attention [s3:11]; the GQA ratio of the T block is not stated (only Nemotron-H's A block: ratio 4 [C:321]).
9. **NIT, inconsistent lists (audit hybrid_ssm_transfer-9a-9, arXiv 2610.01172v1).** (a) Max-stable-LR collapse of the $\eta_A=\eta_\text{base}N_u$ variant is "serial SSM interfaces (MM, MT)" in [s4:16] but "(TM, MT, MM)" in [B:27]. (b) "block-wise ... drifts ... (7 of 7: MM, MTMT, MHMH, HMHM, HHHH, HTHT, plus JAMBA)" lists 7 names but `tab:width_transfer` has 6 SSM-bearing rows [A:185 vs s4:60]; the JAMBA row comes from a different table [D:189]. (c) Batch-size prose "$\eta\approx0.5$-$0.7$ at $b=8$" [D:63] vs MHMH row 0.7-1.0 [D:73]. (d) HHHH $w$=1024 naive 20k-step loss 3.191 [D:23] vs 3.192 [A:204] (fixed in v2: A:205 reads 3.191).
10. (Removed: not an error, uncommented data; audit hybrid_ssm_transfer-9a-10.)
12. **NIT, ε sweep baselines.** [E:377] mixes baselines: "+0.10 at $w=256$" is relative to $\epsilon=10^{-8}$ (4.316 vs 4.209) but "+0.30 at $w=1024$" is relative to $10^{-6}$ (4.447 vs 4.150); relative to $10^{-8}$ it is +0.28 (4.447 vs 4.167). The "within 0.5% in every cell" sentence [E:376] is scoped to $\epsilon\in\{10^{-10},10^{-8},10^{-6}\}$ and holds (all six cells $\le0.48\%$); it is not an error.
13. **VERIFIED, minimum SGD width delta (audit hybrid_ssm_transfer-9a-13, arXiv 2610.01172v1).** [E:211] "+1.1% to +8.6%": the minimum is +1.02% (HHHH $\eta=100$: 5.174/5.122) [E:205, E:204].
11. (Removed: not an error, the paper states both results; audit hybrid_ssm_transfer-9a-11.)

### 9b. Discrepancies between this paper and our files

Our files: no note in `docs/research/` or `docs/papers/` and nothing in `tests/references.py` discusses SSM/Mamba parameterization or this paper (grep for "Mamba", "SSM", "Vankadara", "2610.01172": only `docs/research/frontier_kimi_k3.md:62` mentions Mamba in an unrelated init note). Comparisons below are therefore against `tests/references.py` `TP5_TABLE3`, `docs/papers/tp5.md`, `docs/papers/completep.md`, `docs/papers/complete_d_p.md` and `CLAUDE.md`.

1. **No SSM rules on our side.** The paper's only per-parameter rules are for $A_{\log},B,C$ (Section 4.2) and these are stated in terms of $N_u,N_x$ for Vankadara et al.'s SGD/true-ZOH setting; our files have no counterpart. The paper explicitly leaves $\Delta$/dt, conv1d, $D$, gate rules unspecified (Section 4.1), so nothing can be compared.
2. **Naive $\mu$P hidden rule matches.** Hidden init $\mathcal N(0,1/d_\text{model})$ and Adam LR $\eta_\text{base}/d_\text{model}$ [s3:24] equal `tests/references.py` `TP5_TABLE3` hidden `init_std` exponent $-1/2$ and `adam_lr` exponent $-1$ (`tests/references.py:21, 24`), and `completep.md` hidden init variance $\times m_N^{-1}$, LR $\times m_N^{-1}$.
3. **Output head.** Paper: zeros [s3:24]. `tests/references.py:21` records output `init_std` exponent $-1$ (std $\propto1/n$), not zero; `docs/papers/tp5.md:147-151` records zero-init readout as a recommended option (App. D.2). Not a conflict; the paper picks the zero-init option.
4. **Embedding LR / norm-gain / bias LR unspecified.** Paper gives only embedding init $\mathcal N(0,1)$ [s3:24]. `tests/references.py:24` records embedding (input) Adam LR as width-independent and `tests/references.py:203, 205` norm gains width-independent; the paper's results cannot confirm or contradict these because their LRs are not stated.
5. **Depth.** The paper uses no residual-branch multiplier and no depth-dependent LR (naive $\mu$P only), yet finds $\eta^*=1.0$ across depths 4-32 (and 48-128 with $\le1.06\%$ penalty) [s4:19, C:171-185], on a 3-7 point LR grid with about 3x spacing and 2k-step horizons. `docs/papers/completep.md:174` records CompleteP's finding that SP, $\mu$P and $\alpha=0.5$ do not share the optimal $\eta_\text{base}$ across $L$ (2 to 128, 300M tokens) and only $\alpha=1$ does. The settings differ (block types, horizon, LR-grid resolution, hybrid blocks), so this is a measured disagreement to investigate, not a resolved one.
6. **Adam $\epsilon$.** Paper: fixed default $\epsilon=10^{-8}$, no width scaling, and finds the transfer insensitive over $10^{-10}$-$10^{-6}$ with sharp degradation at $10^{-4}$, larger at $w=1024$ than $w=256$ [E:376-377]. `tests/references.py:30-33` and `docs/papers/complete_d_p.md:32` record $\epsilon\propto1/m_N$ for hidden weights ("the scale of the AdamW $\epsilon$ should match the scale of the gradient"). The paper's $\epsilon$ sweep spans the regime where $\epsilon$ is far below the gradient scale and does not test a width-scaled $\epsilon$; the larger degradation at $w=1024$ for $\epsilon=10^{-4}$ is the only width dependence reported. It is qualitatively what a $1/n$ gradient scale with fixed $\epsilon$ predicts, though not a test of the rule.
7. **Weight decay.** Paper: ablation at 2k steps only, WD effect $\le0.4\%$, no WD scaling rule [E:280]. `completep.md` and `complete_d_p.md` record hidden-weight WD $\propto m_N$; the paper itself notes its 2k-step runs are shorter than the WD timescale [s2:32 footnote], so no comparison is possible.
8. **Batch size.** Paper: from batch 64 to 8 (8x smaller) the optimal LR falls by about 2-3x (1.5-2.0 to 0.5-1.0), width-independent [D:63, D:73-76]. `CLAUDE.md` derivation step 7 gives LR $\propto\sqrt{B/D}$ (a factor $\sqrt8\approx2.8$ for 8x); within the paper's grid resolution this is of the same size, but the paper does not test or state a rule.
9. **Optimizer calculus.** The paper's conclusion that only $g/\sqrt v$ (Adam's scale invariance) makes per-component LR scaling redundant [s5:43-46, E:417] matches in spirit `CLAUDE.md` step 5 (Adam/sign/Lion/Muon: update size scale-invariant in the gradient; SGD: linear). It adds one observation our rules do not predict: Muon with its own scaling and without the $\mu$P multiplier does not transfer (gap 3.6% HHHH, 7.8% MHMH; [E:401-402]), but the paper itself says the comparison is confounded by prescription [E:388-389].
10. **Vankadara et al. not transcribed.** No arXiv version found; the NeurIPS 2024 paper is at https://openreview.net/forum?id=aQv5AbN1wF, but without TeX it is not transcribed here, so its Table 1 is known only through this paper's quotes [A:113-141].
