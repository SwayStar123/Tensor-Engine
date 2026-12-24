# Paper references — source-anchored

One file per paper (exception: the universality papers share `nongaussian_tp.md`): every formula, parameterization
table, assumption, definition and theorem as the paper states it, transcribed from the arXiv TeX source (AutoP: its repository's docs at a pinned commit), each item
anchored to `file:line` in that source. The paper's own content (sections 1–8) and our notes on it (section 9) are
kept separate, so the original stays intact even where it is wrong:

- **9a**: errors and inconsistencies in the paper, each tagged VERIFIED (counterexample or a line-cited
  contradiction inside the paper) or SUSPECTED (with reasoning).
- **9b**: where our files (`docs/research/*.md`, `tests/references.py`, engine code and docs) disagree with the
  paper, with file:line on both sides.

**Before stating a rule from any of these papers, check it here.** `docs/research/*.md` are our interpretive
notes; these files are what they are checked against. Every file was written from the TeX by one agent and
checked against the TeX by a separate reviewer (every rule-table cell, a mechanical anchor check, and every 9a
claim recomputed).

The sources are gitignored. Each `sources.txt` line is `slug id`: an arXiv id, or `git+<url>@<commit>` for a source
that is a repository at a pinned commit (AutoP). Fetch them with:

```bash
cd references/papers && while read slug id; do mkdir -p $slug && case $id in
  git+*) src=${id#git+}; [ -d $slug/.git ] || git clone -q "${src%@*}" $slug; git -C $slug checkout -q "${src##*@}" ;;
  *) curl -sL "https://arxiv.org/e-print/$id" | tar xz -C $slug; sleep 3 ;;
esac; done < ../../docs/papers/sources.txt
```

Anchors are relative to `references/papers/<slug>/` at the pinned version in `sources.txt`. Each file's header
says which TeX file is the main one and how its anchors abbreviate the source files.

## Tensor Programs

| slug | arXiv | paper |
|---|---|---|
| weight_sharing | 1902.04760v3 | Scaling Limits of Wide Neural Networks with Weight Sharing (precursor of TP I; records only what differs) |
| tp1 | 1910.12478v3 | Tensor Programs I: Wide Feedforward or Recurrent Neural Networks of Any Architecture are Gaussian Processes |
| tp2 | 2006.14548v4 | Tensor Programs II: Neural Tangent Kernel for Any Architecture |
| tp2b | 2105.03703v1 | Tensor Programs IIb: Architectural Universality of Neural Tangent Kernel Training Dynamics |
| tp3 | 2009.10685v3 | Tensor Programs III: Neural Matrix Laws |
| tp4 | 2011.14522v3 | Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks (μP) |
| tp4b | 2308.01814v2 | Tensor Programs IVb: Adaptive Optimization in the Infinite-Width Limit |
| tp5 | 2203.03466v2 | Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (μTransfer) |
| tp6 | 2310.02244v5 | Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks (Depth-μP) |

## μP-family parameterizations and transfer

| slug | arXiv | paper |
|---|---|---|
| spectral | 2310.17813v2 | A Spectral Condition for Feature Learning |
| scaling_exponents | 2407.05872v2 | Scaling Exponents Across Parameterizations and Optimizers |
| unit_scaling | 2303.11257v2 | Unit Scaling: Out-of-the-Box Low-Precision Training |
| u_mup | 2407.17465v3 | u-μP: The Unit-Scaled Maximal Update Parametrization |
| munit | 2502.05967v3 | μnit Scaling: Simple and Scalable FP8 LLM Training |
| completep | 2505.01618v4 | Don't be lazy: CompleteP enables compute-efficient deep transformers |
| complete_d_p | 2512.22382v1 | Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration |
| gqa_mup | 2605.15290v1 | GQA-μP: The maximal parameterization update for grouped query attention |
| dit_mup | 2505.15270v3 | Scaling Diffusion Transformers Efficiently via μP |
| lora_plus | 2402.12354v2 | LoRA+: Efficient Low Rank Adaptation of Large Models |
| mup_lr_empirical | 2404.05728v6 | An Empirical Study of μP Learning Rate Transfer |
| mup_lr_proof | 2511.01734v3 | A Proof of Learning Rate Transfer under μP |
| hybrid_ssm_transfer | 2610.01172v1 | Learning Rate Transfer for Hybrid Transformer-SSM Architectures |
| autop | GitHub @ 20c99344 | Scaling General Architectures and Optimizers with Automatic Parameterization (AutoP; NeurIPS 2026; the repo's docs, no TeX) |
| gdn_feature | 2606.04048v1 | Unlocking Feature Learning in Gated Delta Networks at Scale |
| embedding_lr | 2506.15025v1 | Optimal Embedding Learning Rate in LLMs: The Effect of Vocabulary Size |

## Universality: non-Gaussian and Haar-orthogonal initialization

All in one note, `nongaussian_tp.md`. `nongauss_tp` and `chatterjee_lindeberg` have no arXiv TeX, so they are not
in `sources.txt`; the note says where their PDFs come from (`nongauss_tp/Paper-Conference.pdf`,
`nongauss_tp/Supplemental-Conference.zip`, `chatterjee_lindeberg/paper.pdf`).

| slug | arXiv | paper |
|---|---|---|
| nongauss_tp | NeurIPS 2022 (PDF) | Non-Gaussian Tensor Programs (Golikov, Yang) |
| chen_lam_amp | 2003.10431v2 | Universality of Approximate Message Passing Algorithms |
| han_entrywise | 2406.19061v2 | Entrywise dynamics and universality of general first order methods |
| wzf_amp | 2206.13037v5 | Universality of Approximate Message Passing algorithms and tensor networks |
| blm_amp | 1207.7321v2 | Universality in polytope phase transitions and message passing algorithms |
| hanin_gp | 2107.01562v1 | Random Neural Networks in the Infinite Width Limit as Gaussian Processes |
| giovagnini_universality | 2605.02771v1 | Universality in Deep Neural Networks: An approach via the Lindeberg exchange principle |
| celli_wide | 2601.21539v1 | Wide neural networks with general weights: convergence rate and explicit dependence on the hyper-parameters |
| agazzi_quant_tp | 2607.06290v1 | Quantitative Gaussian-Process limits of Tensor Programs |
| chatterjee_lindeberg | math/0508519v3 (PDF) | A generalization of the Lindeberg principle |
| fan_rotinv_amp | 2008.11892v5 | Approximate Message Passing algorithms for rotationally invariant matrices |
| orth_ntk | 2004.05867v4 | On the Neural Tangent Kernel of Deep Networks with Orthogonal Initialization |
| dls_semirandom | 2204.04281v2 | Universality of Approximate Message Passing with Semi-Random Matrices |
| gjkp_universality | 2604.11729v1 | Universality of first-order methods on random and deterministic matrices |

## Depth and infinite-limit theory

| slug | arXiv | paper |
|---|---|---|
| depthwise | 2309.16620v2 | Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit |
| dmft | 2205.09653v3 | Self-Consistent Dynamical Field Theory of Kernel Evolution in Wide Neural Networks |
| multihead_limits | 2405.15712v2 | Infinite Limits of Multi-head Transformer Dynamics (CompleteP's source for its depth rules) |
| super_consistency | 2402.17457v2 | Super Consistency of Neural Network Landscapes and Learning Rate Transfer |
| width_depth_commute | 2302.00453v2 | Width and Depth Limits Commute in Residual Networks |
| commutative_width_depth | 2310.01683v1 | Commutative Width and Depth Scaling in Deep Neural Networks |
| infinite_depth_dynamics | 2512.21075v3 | Feature Learning Dynamics in Infinite-Depth Neural Networks |
| products_random_matrices | 2003.05437v1 | Matrix Concentration for Products (product bound used by the normalised-stream init transport) |
| hidden_width | 2509.10167v2 | The Hidden Width of Deep ResNets: Tight Error Bounds and Phase Diagram |
| depth_lsmooth | 2610.14344v1 | On the Depth Transfer of Neural Optimizers via L-Smoothness |
| attn_mlp_interaction | 2612.26055v1 | Beyond Stability: Attention-to-MLP Interaction in Infinite-Depth Transformers |
| multipath_transfer | 2602.07494v2 | Hyperparameter Transfer Laws for Non-Recurrent Multi-Path Neural Networks |
| loop_mup | 2606.18524v3 | Loop-μP: Residual Scaling and Hyperparameter Transfer in Looped Transformers |
| deeploop | 2607.13491v2 | DeepLoop: Depth Scaling for Looped Transformers |

## Optimizer geometry and hypersphere training

| slug | arXiv | paper |
|---|---|---|
| anthology | 2409.20325v2 | Old Optimizer, New Norm: An Anthology |
| normuon | 2510.05491v1 | NorMuon: Making Muon more efficient and scalable |
| adamuon | 2507.11005v3 | AdaMuon: Adaptive Muon Optimizer |
| lamb | 1904.00962v5 | Large Batch Optimization for Deep Learning: Training BERT in 76 minutes (LAMB) |
| lars | 1708.03888v3 | Large Batch Training of Convolutional Networks (LARS) |
| ademamix | 2409.03137v2 | The AdEMAMix Optimizer: Better, Faster, Older |
| mars | 2411.10438v4 | MARS: Unleashing the Power of Variance Reduction for Training Large Models |
| adam_mini | 2406.16793v7 | Adam-mini: Use Fewer Learning Rates To Gain More |
| modular_norm | 2405.14813v1 | Scalable Optimization in the Modular Norm |
| scion | 2502.07529v2 | Training Deep Learning Models with Norm-Constrained LMOs |
| complete_scion | 2611.15291v1 | Learning Rate Transfer and Feature Learning Across Depth for Constrained Spectral Optimizers: Complete Scion |
| scg_trust_region | 2503.12645v2 | Understanding Gradient Orthogonalization for Deep Learning via Non-Euclidean Trust-Region Optimization |
| muon_scalable | 2502.16982v1 | Muon is Scalable for LLM Training |
| lion | 2302.06675v4 | Symbolic Discovery of Optimization Algorithms (Lion) |
| adafactor | 1804.04235v1 | Adafactor: Adaptive Learning Rates with Sublinear Memory Cost |
| shampoo | 1802.09568v2 | Shampoo: Preconditioned Stochastic Tensor Optimization |
| soap | 2409.11321v2 | SOAP: Improving and Stabilizing Shampoo using Adam |
| second_order_mup | 2312.12226v2 | On the Parameterization of Second-Order Optimization Effective Towards the Infinite Width |
| precond_transfer | 2512.05620v2 | Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales |
| fslr | 2502.17405v2 | Function-Space Learning Rates |
| ngpt | 2410.01131v2 | nGPT: Normalized Transformer with Representation Learning on the Hypersphere |
| normalized_lr_transfer | 2604.27077v2 | Learning Rate Transfer in Normalized Transformers |
| hyperp | 2603.28743v2 | Rethinking Language Model Scaling under Transferable Hypersphere Optimization |
| rotational_equilibrium | 2305.17212v4 | Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks |
| spectral_optimizers | 2602.20937v1 | Extending μP: Spectral Conditions for Feature Learning Across Optimizers |
| hyperball | 2606.16899v2 | Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization |

## Architecture reports and attention

| slug | arXiv | paper |
|---|---|---|
| streamingllm | 2309.17453v4 | Efficient Streaming Language Models with Attention Sinks |
| gpt_oss | 2508.10925v1 | gpt-oss-120b & gpt-oss-20b Model Card |
| hyper_connections | 2409.19606v3 | Hyper-Connections |
| mhc | 2512.24880v2 | mHC: Manifold-Constrained Hyper-Connections |

## Batch size, duration and weight decay

| slug | arXiv | paper |
|---|---|---|
| mccandlish | 1812.06162v1 | An Empirical Model of Large-Batch Training |
| adaptive_sde | 2205.10287v3 | On the SDEs and Scaling Rules for Adaptive Gradient Algorithms |
| adamw_wd | 2405.13698v3 | How to set AdamW's weight decay as you scale model and dataset size |
| power_lines | 2505.13738v2 | Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training |
| critical_batch | 2410.21676v4 | How Does Critical Batch Size Scale in Pre-training? |
| token_horizons | 2409.19913v3 | Scaling Optimal LR Across Token Horizons |
| shallow_horizons | 2609.35029v1 | Fast Learning Rate Transfer in Shallow Linear Networks at Growing Training Horizons |
| scg_batch | 2603.21191v2 | On the Role of Batch Size in Stochastic Conditional Gradient Methods |
| proper_wd | 2510.15262v1 | Robust Layerwise Scaling Rules by Proper Weight Decay Tuning |
| wd_vs_mup | 2510.19093v2 | Weight Decay may matter more than μP for Learning Rate Transfer in Practice |
| batch_optimizer | 2610.08975v2 | The Best Optimizer Depends on Batch Size |
| small_batch | 2507.07101v4 | Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful |
| optim_scaling_laws | 2603.15958v1 | Deriving Hyperparameter Scaling Laws via Modern Optimization Theory |
| logtime_schedules | 2602.05298v2 | Logarithmic-time Schedules for Scaling Language Models with Momentum |
| ema_scaling | 2307.13813v3 | How to Scale Your EMA |
| adaptive_sdes | 2411.15958v2 | Adaptive Methods through the Lens of SDEs: Theoretical Insights on the Role of Noise |

## Numerical precision

| slug | source | paper |
|---|---|---|
| higham_mary | MIMS EPrint 2018.33 (PDF) | A New Approach to Probabilistic Rounding Error Analysis |
| connolly_higham_mary | MIMS EPrint 2020.12 (PDF) | Stochastic Rounding and its Probabilistic Backward Error Analysis |

## Mixture of experts

| slug | arXiv | paper |
|---|---|---|
| mup_moe | 2508.09752v2 | μ-Parametrization for Mixture of Experts |
| complete_mue | 2605.23893v2 | Complete-μE: Optimal Hyperparameter Transfer and Scaling for MoE Models |
| moe_mss | 2605.14200v1 | How to Scale Mixture-of-Experts: From muP to the Maximally Scale-Stable Parameterization |
| moe_dmft | 2601.20205v3 | Hyperparameter Transfer with Mixture-of-Expert Layers |

## Frontier architectures

| slug | arXiv | paper |
|---|---|---|
| deepseek_v32 | 2512.02556v1 | DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models |
| deepseek_v4 | 2606.19348v1 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence |
| deepseek_v41_flash | 2609.19969v1 | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression |
| kimi_k2 | 2507.20534v1 | Kimi K2: Open Agentic Intelligence |
| kimi_k3 | 2607.24653v1 (note from the official PDF) | Kimi K3: Open Frontier Intelligence |
| qwen38_flash_next | none (official GitHub PDF, pinned by SHA-256) | On the Design of Qwen3.8-Next Architecture (Qwen3.8-Flash-Next) |
| attnres | 2603.15031v1 | Attention Residuals |

## Number formats

| slug | arXiv | paper |
|---|---|---|
| mx | 2310.10537v3 | Microscaling Data Formats for Deep Learning (with the OCP MX v1.0 specification) |
