# Paper references — source-anchored

One file per paper: every formula, parameterization table, assumption, definition and theorem as the paper
states it, transcribed from the arXiv TeX source, each item anchored to `file:line` in that source. The paper's
own content and our notes on it are kept in separate sections, so the original stays intact even where it is
wrong. `docs/research/*.md` are our interpretive notes; these files are what they are checked against.

The TeX sources are gitignored. Fetch them with:

```bash
cd references/papers && while read slug id; do mkdir -p $slug && curl -sL "https://arxiv.org/e-print/$id" | tar xz -C $slug; sleep 3; done < ../../docs/papers/sources.txt
```

Anchors `[tex: file:line]` are relative to `references/papers/<slug>/` at the pinned version below.

| slug | arXiv | paper |
|---|---|---|
| tp1 | 1910.12478v3 | Tensor Programs I: Wide Feedforward or Recurrent Neural Networks of Any Architecture are Gaussian Processes |
| tp2 | 2006.14548v4 | Tensor Programs II: Neural Tangent Kernel for Any Architecture |
| tp2b | 2105.03703v1 | Tensor Programs IIb: Architectural Universality of Neural Tangent Kernel Training Dynamics |
| tp3 | 2009.10685v3 | Tensor Programs III: Neural Matrix Laws |
| tp4 | 2011.14522v3 | Tensor Programs IV: Feature Learning in Infinite-Width Neural Networks (μP) |
| tp4b | 2308.01814v2 | Tensor Programs IVb: Adaptive Optimization in the Infinite-Width Limit |
| tp5 | 2203.03466v2 | Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer (μTransfer) |
| tp6 | 2310.02244v5 | Tensor Programs VI: Feature Learning in Infinite-Depth Neural Networks (Depth-μP) |
| spectral | 2310.17813v2 | A Spectral Condition for Feature Learning |
| depthwise | 2309.16620v2 | Depthwise Hyperparameter Transfer in Residual Networks: Dynamics and Scaling Limit |
| scaling_exponents | 2407.05872v2 | Scaling Exponents Across Parameterizations and Optimizers |
| u_mup | 2407.17465v3 | u-μP: The Unit-Scaled Maximal Update Parametrization |
| munit | 2502.05967v3 | μnit Scaling: Simple and Scalable FP8 LLM Training |
| scion | 2502.07529v2 | Training Deep Learning Models with Norm-Constrained LMOs |
| fslr | 2502.17405v2 | Function-Space Learning Rates |
| completep | 2505.01618v4 | Don't be lazy: CompleteP enables compute-efficient deep transformers |
| dit_mup | 2505.15270v3 | Scaling Diffusion Transformers Efficiently via μP |
| precond_transfer | 2512.05620v2 | Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales |
| complete_d_p | 2512.22382v1 | Completed Hyperparameter Transfer across Modules, Width, Depth, Batch and Duration |
| hyperp | 2603.28743v2 | Rethinking Language Model Scaling under Transferable Hypersphere Optimization |
| gqa_mup | 2605.15290v1 | GQA-μP: The maximal parameterization update for grouped query attention |
| complete_mue | 2605.23893v2 | Complete-μE: Optimal Hyperparameter Transfer and Scaling for MoE Models |
