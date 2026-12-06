# TorchLean evaluation (2026-12-06)

**Question.** Can TorchLean (lean-dojo/TorchLean, arXiv 2602.22631) shrink the gap between our Lean model of each
primitive (`formal/TensorEngine/Ops/`) and what torch executes?

**Evidence.**
- Reading the official repo at `main` f9dff85 (v1.5, Lean 4.36) and at 2d148d85 (2026-10-09, its last Lean 4.34
  commit).
- A spike built and run in a Boat sandbox (`docs/research/torchlean_spike.lean`).

**Recommendation: no.** TorchLean aims at verified NN pipelines on its own semantics, not at modelling torch's
kernels, so it gives no new evidence about what torch executes. Adopting it would add a fast-moving, heavy dependency
and remove neither a differential test nor a hand proof.

## 1. Coverage (against `tensor_engine/primitives/`)

| Our primitive | TorchLean (main; 4.34 where different) |
|---|---|
| linear / contract | yes, backward proved adjoint of `fderiv` (`NN/Op/Matmul.lean`) |
| attention: softmax, causal and boolean masks, multi-head | yes, backward proved (`NN/Op/Attention.lean`, `NN/Softmax/Correctness.lean`) |
| attention: additive score bias | fixed bias only (`biasedScaledDotProductDGraph`) |
| attention: sinks, GQA | missing |
| RMSNorm / LayerNorm with eps | forward yes; LayerNorm backward proved; no RMSNorm backward theorem (grep) |
| L2 norm | forward spec (`normalizeL2`; 4.34 `l2NormalizeSpec`), no backward theorem found |
| top-k, MoE routing | main only: softmax-top-k-renormalise router, forward theorems, no MoE VJP, no sigmoid router |
| scans | `cumsum` (main), diagonal `selectiveScan`; no delta rule / matrix-state recurrence |
| convolutions, short conv | yes, general `Op.conv` (groups; asymmetric padding gives causal) |
| embeddings, RoPE | yes; RoPE forward only |
| Sinkhorn, hyper-residual mixing | missing |
| GELU (erf, tanh), SiLU, sigmoid | yes, backward proved |

To add a missing op you write a forward spec, a backward and an `fderiv` proof. That is the work our `Ops/` +
`Proofs/` already contain for these ops, redone in another tensor API.

## 2. Semantics

**No statement about torch's kernels.** Its PyTorch README (`TorchLean/NN/PyTorch/README.md:8-9`): "its checks do not
establish that the capture matches the Python source or that PyTorch's kernels implement those semantics."
- Round trip: tested on a few models in float64. At 4.34 the tolerance is absolute 2e-5
  (`NN/Tests/Interop/PyTorch.lean:192`). Some norm tests agree bit for bit on chosen inputs.
- No PyTorch test reaches `rmsNorm` (`TorchLean/Tensor/Layers/Normalization.lean:85`).
- Float32 parity is checked against FloatLib's software binary32:
  - host `Float32` for add, mul, div and sqrt;
  - ATen ops and fma through `scripts/checks/cuda.sh parity`, on emitted cases.

  The contract over all inputs stays an assumption.
- With `-Kcuda=true` the numerics are ATen's own kernels.

**Its specs are not torch's formulas.**

| | RMSNorm formula | eps |
|---|---|---|
| torch (`torch_ops.norm`), our `Ops.rmsnorm` | `x * (1 / sqrt(mean(x^2) + eps)) * g` | explicit |
| TorchLean 4.34, `Spec.rmsNorm` | `x / sqrt(mean(x^2) + eps) * g` | the graph primitive has no eps argument (default 1/100000) |
| TorchLean v1.5, `Tensor.rmsNorm` | first divides by a detached `max(maxAbs x, sqrt\|eps\|)`, an overflow guard torch lacks | explicit |

- The spike measures the 4.34 difference (§5).
- Our `Ops` mirror `torch_ops.py` operation by operation. One residual: torch's `rsqrt` is modelled as `1 / sqrt`
  (`Ops.lean` header).

**What still needs differential testing: all of it.** Swapping our `Ops` for TorchLean's adds a model-vs-model gap
and leaves the model-vs-torch gap in place.

**IEEE-754.** FloatLib (a separate dependency) supplies:
- one-rounding theorems for + - * / sqrt;
- correctly rounded exp/log;
- summation error bounds over any reduction tree, `((1+u)^depth - 1) * sum|x|`.

TorchLean adds `roundoff` forward-error theorems per operator, for example `rms_norm_forward_error`
(`Verify/RuntimeApprox/Roundoff/Operators.lean:184`). These are for its own formulas in software binary formats, not
torch's kernels.

Our precision claims (`Generated/Precision.lean`) live on a grid model `OnGrid t emin`: round-to-nearest stalls and
stochastic-rounding variance. They need neither TorchLean nor a full IEEE model. FloatLib's rounding lemmas might
shorten some `Precision` proofs. That was not evaluated: it would be a separate, FloatLib-only question.

## 3. Autograd

- **What TorchLean's theorem says.** `backpropVec_eq_fderiv`: graph backprop equals the adjoint of `fderiv`, over ℝ,
  under `FDerivCorrectAt`. That hypothesis requires each node to carry a `HasFDerivAt` certificate for its
  hand-written JVP. So per-op backward maps are still hand-written and proved one by one; TorchLean derives only
  their composition.
- **What we already have.** Our backward models have the same per-op guarantee (e.g.
  `rms_norm_backward_adjoint_identity`: `Ops.rmsnormVjp` is the derivative's adjoint). Compositions are in
  `Proofs/Composition*`. TorchLean has no RMSNorm backward theorem to reuse.
- **Conclusion.** Its autograd would not make our gradient claims any more "derived" than they are.

## 4. Fit

**Versions.**
- `main` is on Lean / Mathlib v4.36.0; we are on v4.34.1.
- Only 2026-10-04..10-09 (v1.4 to 2d148d85) is on 4.34. That snapshot lacks top-k, MoE, cumsum and the unified
  `Op` table.
- 2d148d85 moved to our exact pins (Lean v4.34.1, Mathlib d13f23b; only the toolchain and Mathlib tag changed):
  `lake build NN` completes with no errors in 589 s, and the spike gives identical results there. Pinning that
  snapshot is cheap.
- It went from Lean 4.29 to 4.36 in seven months. Following it means bumping Mathlib on its schedule, which for us is
  a whole-tree proof repair (~3000 Lean files, ~616k lines).

**Build.** `lake build NN` at 2d148d85:
- 5671 jobs, 9m13s wall on 16 vCPU, 2.15 CPU-hours, peak RSS 2.8 GB;
- 2.3 GB of build output, plus 2.4 GB for FloatLib built from source (outside the Mathlib cache).

**Licence and maintenance.**
- MIT.
- 144 commits from May to 2026-11-22; one author wrote 128 of them.
- The API churns: `NN/` became `TorchLean/`, and the RMSNorm formula changed between 4.34 and 4.36.
- The trust base is clean: no `sorry`, `axiom` or `native_decide` in the library. Its externs are native buffers and
  kernels.

**Scalars.**
- Definitions are generic over `Context α`, with instances for ℝ (`LawfulContext`), `Float`, `Float32` and FloatLib
  formats. This is the same pattern as our `Ops.Scalar`.
- Tensors are shape-typed buffers with a coordinate view.
- Our real-analysis claims can be stated over them (§5). Each needs a coordinate bridge, small per op, so the cost of
  adoption is the version and build burden, not restating claims.

## 5. Spike (Boat, TorchLean 2d148d85, Lean 4.34.0, rerun on our 4.34.1 pins)

**Setup.** `torchlean_spike.lean` adds a `Scalar Float32` instance for our ops. It is checked with our `Ops.lean` and
`OpsReal.lean` prepended, inside the TorchLean package.

**Same inputs through `Spec.rmsNorm` (eps explicit) and `Ops.rmsnormGain`.**
- Grid: n ∈ {1, 2, 7, 64, 256, 1024}, input scale ∈ {1, 1e-4, 1e3}, eps ∈ {0, 1e-12, 1e-6, 1e-5}, 3 seeds. That is
  216 cases and 48,744 entries.
- Results:

  | Run | Bit-equal entries | Max difference |
  |---|---|---|
  | binary64 | 76.5% | 2 ulp |
  | binary32 | 74.9% | 2 ulp |
  | binary64, our formula changed to `x / r` | 100% | 0 |

- So in binary64 the only difference is `x / r` against `x * (1 / r)`. The summation order is the same (a left fold
  in index order).

**An existing claim over TorchLean's definition.**
- `tl_rms_norm_output_identity` restates `rms_norm_output_identity` for `x : Tensor ℝ [n]` and `Spec.rmsNorm` with
  constant gain: the output mean square is `g^2 ms/(ms+eps) <= g^2`.
- Proof: a bridge `tlRms_eq` (TorchLean's RMSNorm over ℝ = `Ops.rmsnormGain`, coordinatewise) plus our shipped proof,
  unchanged.
- Axioms: `propext`, `Classical.choice`, `Quot.sound`.
- The bridge holds for 4.34 only: v1.5's rescaled `Tensor.rmsNorm` would need a new one.

**Easy.**
- Our `Ops` compiled unchanged on Mathlib v4.34.0.
- TorchLean's simp set unfolds a literal-shape spec in one `simp`.
- The bridge took about 40 lines.

**Not easy.**
- TorchLean states nothing about what its `rmsNorm` equals mathematically, and it has no indexing lemmas for
  `broadcastAfterSum` / `reduceMean`.
- Float evaluation needs `--load-dynlib` of its native buffer library.

## Effect on differential tests and test budget

- **Adoption:**
  - keeps every `primcheck*` / `test_lean_differential*` / `rulecheck_differential*` test;
  - adds a bridge per primitive;
  - adds the build above to every cold Lean cache.
- **Without adoption, a cheap improvement:** our differential tests run only in float64, and torch trains in
  float32. A binary32 run of `primcheck` would catch formula-order differences like the one above. It must compare
  within a tolerance, not bit-exactly, because torch's vectorised float32 sums do not follow a left fold.
