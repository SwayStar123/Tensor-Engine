# Frontier primitives: open work

Done (`docs/done.md` "Frontier architectures", 2026-10-03; findings 2026-10-03 "Frontier architectures"): the
primitives, replicas, first validation and executable Lean checks for `delta_rule`, `hyper_residual` and `sinkhorn`.
Lean checklist: `docs/formalization.md` "L2 — frontier primitives". P0.8.1 still needs soundness proofs for the four
frontier primitives and six activations, routed-linear coverage, and executable Lean validation of growing-stream
contraction queries.

## MoE

- **Muon along granularity.** The experts' changes (gate, glu, W_down) and the routed output measure 0.3-1.0 below the
  engine's exponent 0 (same on master; not the rank regime).
- **Routed counts not derived (rejected).** Values reaching two routes over one group (a union of selections), nested
  routes over different groups, a batch-statistics norm between a member's weight and its route.
- **Adam's EMAs when P k/N < 1.** A member gets no gradient on most steps, and the zeros in v inflate m / sqrt(v) on
  the steps that select it; neither the per-step routed count nor the exposure clock models this.
- **Routed graph with a dense readout of the scores.** It fails multi-axis derivation (same on master):
  `CertificateValidationError ... sampled rule mu[router], mu[readout]: certified ray does not reproduce the full
  returned rule vector` (graph in `tests/test_routing.py::_router_with`, derived on all axes); single rays derive.
- **Frontend lowering of routing selection and state.** Frozen-table hash, Quantile Balancing and aux-free bias routing;
  configured eager routes reject until the graph represents them exactly.
- **Hash routing in the frontier replicas.** Selection by a frozen token table.
- **Selection-switching rule for `route`.** Positions whose k-th and (k+1)-th scores cross; sigmoid and softmax
  routers; findings 2026-10-30.
- **Not derived, findings 2026-10-30.** Muon's change of a softmax router's logits along experts
  (`route.ROUTER_RANK`), and the router's parameter gradient above its Gaussian-law slope.
- **`norm` over a routed group.** It is not local along it (an RMS norm mixes it only through `SCALE` when the group is
  its one feature dim, as `feature_softmax`; a centred one also through a common shift, which no invariance kind
  expresses).

## mHC

- **p21 open (findings 2026-11-06 "mHC depth exponents match p21 except the mixer's leverage").**
  - Mixing-only parameters' gradient is an upper bound: deriving it needs a lower and upper bound on the rows'
    Sinkhorn defect sensitivity (C ρ^(K−1), the open S5b-type target) and the ε-defect constant; with those, or a
    declared iteration growth, SGD's lr and the ε could read the disagreement's L^-γ (measured ~L^-0.86).
  - A near-identity mixer (p21 R2, M = I + L^-1 G in C¹) is out of reach of the executed map (fixed entry floor);
    Constructions A / B (identity interpolation, log L diagonal bias with ε ∝ L^-1) would need their own rule.
  - The b = 0 contraction r falls as d^-0.41 against the logits' d^-0.50 (L = 8, d ≤ 512): unexplained.
- **Grown-coherence measurement.** Run the finite-checked `experiments/mhc_grown_coherence.py` measurement over depth.
- **Mixing near the identity.** When the depth-audit routing of parameter changes (`decorrelates=True` for
  `HyperResidual`, branch of the depth-audit lead) lands: a mixing initialised near the identity (Sinkhorn of
  near-uniform logits plus a residual) does not decorrelate copies, so that read should come from the mixing's init
  law, not a constant.
- **Executed eps-final Sinkhorn.** It uses the iteration-uniform entry bound and inverse composed-depth eps described
  in `docs/research/mhc_executed_sinkhorn.md`. Open:
  - an iteration-uniform logit-Jacobian: the proved column-defect sensitivity
    (`sinkhorn_column_defect_sensitivity`) carries an iters-dependent constant 4^iters. Recommended route
    (`docs/research/spectral_view.md` §1): the log-response is projectively iteration-invariant (proved, every eps),
    the eps = 0 sup bound is iteration-uniform by a Dobrushin recursion conditional on kernel floors (F) for the
    row-normalised states, the weighted-L2 bound needs the marginal-oscillation summability (H_osc); Lean targets
    listed there, eps > 0 sup bound conjectured;
  - S5b (copied-stream column sums, eps > 0; distinct from the S3 sup-bound above): conjectured, with a proof outline
    in `spectral_view.md` §1.5 (steps 1 and 6 written, 2-4 stated, 5 and 7 sketched); no Lean;
  - the DeepSeek P3.2 damping case now derives, but its damping step hits `ScaleTooComplex` (33 > 32 monomials in
    `route.delta` via the `MUL_DELTA` present claim); `tests/test_damping_regime.py` pins it;
  - centered backward remains conservative for input-dependent or random Jacobians (`dropout`, `delta_rule`, `route`,
    `pool`, `depth_read`); each can tighten only with an additional law for its masks, selections, winners, state, or
    mixing weights. RoPE remains conservative when its rotary dimension is the copy axis because its
    coordinate-dependent rotations do not preserve copy-constant cotangents;
  - copy onset: the onset analysis (`copies.onset`, `Transform.copy_power`) was removed until a derived result
    consumes it; optimizer state beyond the first sign / Adam step stays undetermined (both replicas refute the
    init-scale closure); unify `onset._copies` with `copies.flows`;
  - `copies.flows` raises a bare `KeyError` on the per-copy weight (`W_down`) of a branch applied per stream on an
    expanded residual stream (task 36's hand-built graphs; same on master): report it or derive it;
  - the measured copy-aware gradients (read gates n^-1, Sinkhorn gate n^-3/2, step-1 deficits) rest on near-unit row
    sums and a small eps: execute an iteration schedule growing logarithmically in the axes, state or derive its
    `C rho^K` contraction law, and retain both constants before using the residual scale in copy backpropagation;
  - the eps=0 two-step TP fixture checks every reported copy deviation (only `xh` is n^-1/2 at step 1), but the
    residual gate's transient gradient is smaller than `onset.orders`: TP n^-3/2 at gradient step 0 against n^-1/2 at
    onset step 1 (finite width follows TP), TP n^-1 at step 1 against n^0 (findings 2026-10-23 "mHC first-step copy
    deviations and residual-gate transient orders"). Resolve the transient gate-gradient derivation, and the `xh`
    deviation (TP n^-1/2 at step 1, engine n^0; finite width n^-1/2 through step 2);
  - the combination logic of `copy_backward` (which overwrites gradients: `sinkhorn`'s fixed-size eps-scaled bound,
    `mix`'s rescaling shortcut, the centered overrides) is not in the Lean rule model;
  - report where the width-constant eps term that moves init gradient exponents (gates n^-1 -> n^-1/2: an SGD lr
    shift) sets an exponent: the crossover is symbolic until both competing coefficients are derived, and a report
    must arise only from an envelope actually selected during copy backpropagation.
- **Single-pass mHC.** A read with the previous sublayer's coefficients, across a block boundary.
- **`frontend.multiplier` along depth axes.**

## Delta rule

- **Diluted transpose-reuse coherence.** Mixers report it to downstream weights. A readout after a read along the head
  dim is measured n^-0.6 against Θ(1).
- **Effective memory.** Derive it from the decay's and erasure's scales.
- **Weights and values meeting at each position** (findings 2026-11-03 'An average over a growing count whose operands
  meet is a coherent sum'): missed over a growing d, or a fixed-size input behind a growing map, where Linear's lineage
  drops the input though the conditional cross moment is relatively n^-½ (Θ(1) at a fixed input rank): needs the
  meeting's size through growing maps (the shared source's rank) as a coherence rule, max(n^-½, T^-½) for a normalised
  average.
- **Backward through a coherent average.** At the init gradient scale the backward's sums through a coherent average
  are still read CLT (executed ~T^0).
- **`provenance.grows` keying.** It keys on the "width" axis, so lineage on the solver's projections (`Graph.along`,
  axis "t") reads every dim as fixed (the averages' check runs on the derivation's own graph only).
- **RuleCheck soundness links.** Only attend's coherent forward has one (`fwdHyp_attend_coherent_of_claim`): pool,
  route, depth_read and delta_rule forwards have none.
- **Heavy-tailed output gradient.** The delta rule's output gradient has a heavy tail: not an engine quantity (P0.5,
  SGD_PEAK bullet).

## Compression

- **Indexer auxiliary objective.** It is an O(1)-sensitivity loss input (stated). V4 does not publish its loss; V3.2
  used a KL.

## AttnRes (DepthMix)

- **Later-step depth-change calibration.** Calibrate selected per-step depth changes at steps 5/20/50 for Adam and Muon
  with the paired three-seed finite-depth null harness, including a known violation injected into the executed model
  as a power control at every operating point. The earlier 41/40/29 counts are uncalibrated and have no power control;
  only after this run may an optimizer-dependent conclusion be drawn or the trained-depth changes be derived. A
  CPU-scale three-seed attempt (2026-10-23) found the injected-violation power control does not fire at every
  operating point under seed variance (reduced shape), so the harness needs a derived power criterion or a larger
  operating point before it can be pre-registered.
- **Gradients' layer profile.** Derive it (~l^-1/2).
- **Per-source-group scales in a depth read.** With a 1/L branch multiplier the embedding entry dominates.
- **Independent conformance case.** A primitive-independent case for tensors read by every block remains open; the
  existing numerical AttnRes coverage is owned by `depth_push`, so it does not provide that independent regression.

## All new primitives

- **Tensor Programs limits.** Done (T12, every registered primitive has one; `tests/test_tp_primitives.py`).
- **Lean rule-model constructors.** Done for the new kinds (done.md "P0.8.1 (2026-10-10/11)"); open: their soundness
  proofs (above) and an executable `Ops` for route (`docs/formalization.md` "L2 — frontier primitives").
- **Isolated numerical cases.** For the kinds in `tests/test_conformance.py::WITHOUT_OWN_CASE`; each variant must
  contain one target op, vary every rule-read branch (including linear initialization/reuse, all norm kinds and
  reshape slices), retain target input gradients by graph edge, and beat an empirical null without expected-failure
  opt-outs; mutation controls must remain solvable and identify the failing variant and quantity.

## Validation

- **Done.** Coordinate checks along width / depth / experts (findings); lr transfer along width on the DeepSeek-V4
  replica (3 seeds): the engine's optimum stays put, one global lr drifts as ~n^-1 (findings).
- **Open transfer runs.** Depth and experts transfer, K3 and V4.1, and longer schedules with
  `experiments/frontier_transfer.py`.
- **Readout-like projections' small-width deltas.** (n^-0.35..-0.6 after 5 steps) still need rechecking with
  P_eff ∝ width. The shipped K3 graph/path now supports that joint ray and smaller base widths, but even the width 16,
  depth 1, P = 1 pilot did not reach its first finite run promptly on CPU; a container-sized frontier three-seed GPU
  run is prepared as `experiments/frontier_transfer.py --peff-width`.
