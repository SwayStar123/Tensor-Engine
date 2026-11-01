"""The formalization map (`docs/formalization_map.md`, todo P0.8.4): for every Lean area, what engine computation or stated
assumption it verifies, and through which bridge. Derived mechanically:

* **Who reads a claim** (Python side): every function or method of every `tensor_engine` module (outside the claims
  package) whose code names the claim, found by parsing it (`claim_readers.module_functions`), the same scan that
  prints the "Read by" lines, run over all modules instead of the registries only.
* **Which Lean proves what** (Lean side): `tools/lean_decl_deps.lean` walks, for every root, the project declarations
  its type and proof use, transitively (one search per bridge, from all its roots), and reports each declaration's
  source lines. The roots are every claim's
  `_holds` theorems, every area's `EXTRA_THEOREMS`, and the modules the differential tests execute (the rule model
  `Rules.Protocol`, run by `rulecheck`; the ops `Ops*`, run by the `primcheck*` executables).

A declaration's lines count for the best bridge among the roots that reach it, in this order:

1. ``rule``: a claim read by the engine's derivation code (`rules`, the primitives, the calculus transforms, `sde`,
   `solve`, `constants`, ...): claims -> rule, single-source.
2. ``executor``: a claim read by the training code path (`torch_optim`, `walk`, ...).
3. ``rule model``: the Lean rule model, tied to `rules.py` by the differential test
   (`tests/test_rulecheck_differential_*.py`). A declaration counts for it when it is reachable from the model's
   module (`Rules.Protocol`) or from a theorem root whose *statement* uses a function defined in the model's modules
   (the project modules in `Rules.Protocol`'s import closure, `MODEL_ENTRY`): the soundness theorems about the model
   are filed under any area, and the statement, not the area's name, says what a theorem is about.
4. ``ops``: the executable ops, tied to `torch_ops.py` by the differential tests (`tests/test_lean_differential*.py`).
5. ``certificate``: the generated per-name certificate modules (not the hand-written modules they import) of
   `CERTIFICATE_BRIDGES`, each name tied by a declared, existing test to the engine: Solver against a fresh solve and
   the derivation's rules; Coefficients as a measured lower bound / band against the executed first step.
6. ``TP``: a claim read only by the Tensor Programs limit calculator (`tensor_engine/tp/`), whose limits the TP
   comparison (`tp/compare.py`) checks against the engine's exponents: validation, not the engine.
7. ``cited``: a claim no code reads, but whose ``used_by`` names live engine code (the link is prose plus, at best, a
   numeric test).
8. ``extra``: an area's extra theorems (checked for axioms) that no claim uses and whose statements are not about the
   rule model.
9. ``research``: a claim nothing reads or cites.
10. ``unreached``: declarations no root uses.

Run: ``python -m tools.formalization_map --write`` (runs Lean, ~20 min; ``--deps FILE`` reuses a dump). Needs the
built formal/ tree. Generated Lean (the claims' statements and axiom checks, `Rules/Claims/`, and the generated
certificate proofs) is reported in its own column, never in the headline's hand-written volume.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
DOC = ROOT / "docs" / "formalization_map.md"
BEGIN, END = "<!-- BEGIN GENERATED (tools/formalization_map.py) -->", "<!-- END GENERATED -->"

ORDER = ("rule", "executor", "rule model", "ops", "certificate", "TP", "cited", "extra", "research", "unreached")
CERTIFICATE_BRIDGES = (     # (generator whose CERTIFIED names are bridged, tests parametrized by `name` that compare
    # each name's certificate data with what the engine computes; `uncovered_certificates` checks they exist)
    ("tools.solver_certificates",
     ("tests/test_claims_solver.py::test_certified_optima_are_the_engines",)),
    ("tools.coefficient_certificates",
     ("tests/test_coefficient_certificates.py::test_mlp_coefficients_match_the_executed_first_step",
      "tests/test_coefficient_certificates.py::test_transformer_coefficients_lower_bound_the_executed_model")))
MODEL_ENTRY = "TensorEngine.Rules.Protocol"      # the rule model's module; its import closure is the model
MODEL_BRIDGE = "rule model"
ENGINE = ("rule", "executor", "rule model", "ops", "certificate")  # verifies something the engine computes
EXECUTOR_MODULES = ("torch_optim", "torch_precond", "torch_model", "torch_ops", "torch_bridge", "walk", "adam_noise",
                    "newton_schulz", "gradient_spectrum")
VALIDATION_MODULES = ("tp", "validate")
DIFFERENTIAL_MODULES = {          # module roots -> bridge (what the differential tests execute)
    MODEL_ENTRY: MODEL_BRIDGE,
    "TensorEngine.Ops": "ops", "TensorEngine.Ops.Norm": "ops", "TensorEngine.Ops.Attention": "ops",
    "TensorEngine.Ops.Elementwise": "ops", "TensorEngine.Ops.Gelu": "ops", "TensorEngine.Ops.Updates": "ops",
}
BRIDGE_TEXT = {
    "rule": "claims -> rule (single-source; the rule computes from the claim)",
    "executor": "claims -> executor (the training code reads the claim)",
    "rule model": "Lean rule model (and theorems whose statements are about it) + differential test against `rules.py`",
    "ops": "executable ops + differential test against `torch_ops.py`",
    "certificate": "generated per-name certificate + test comparing it with the engine (Solver: exact; Coefficients: measured bound)",
    "TP": "TP comparison (`tp/compare.py`): validation tooling, not the engine",
    "cited": "cited in `used_by` only (no code reads it; at best a numeric test)",
    "extra": "axiom-checked lemmas no claim uses, whose statements are not about the rule model",
    "research": "none (research)",
    "unreached": "none (no root uses it)",
}

# These are review decisions, not suppressions: flags remain visible with why no engine bridge should be invented.
INTENTIONAL_RULE_GAPS = {
    "feature_reduce": "a fixed-count linear reduction; CLT/LLN count factor, coordinate independence stated",
    "spatial_pool": "a fixed-count reduction; its exponent rule is the identity",
    "spatial_transform": ("fixed padding, cropping, and nearest-neighbour replication; its exponent rule follows "
                          "directly from fixed-count coordinate selection and constants"),
    "unfold": "a fixed sliding-window gather; its exponent rule is the identity",
    "stop_gradient": "a structural gradient cut; its zero backward is definitional and needs no asymptotic claim",
    "stream": "a structural source annotation; it performs no exponent computation to justify",
    "zero": "an exact-zero tensor; every value, change and gradient is zero by definition, so there is no asymptotic claim",
    "Wrapper": "the forwarding base: it computes no exponent of its own",
    "Clipped": "forwards its inner's exponents; the clip is an O(1) rescale (stated, `UPDATE_CLIPPING`)",
    "Corrected": "forwards its inner's exponents; the prefilter's taps are O(1) (stated, `MARS_APPROXIMATE`)",
    "AdEMAMix": "Adam's exponents by degree-0 homogeneity; its per-step bound is a Lean candidate (todo P0.13)",
    "Relative": "the inner's exponents shifted by the weight scale over the update's (a ratio of two derived scales); "
                "its trust-ratio norm identity is a Lean candidate (todo P0.13)",
    "PostSecondMoment": "its degree-0 bound |u| <= sqrt(V / (1 - beta)) is a Lean candidate (todo P0.13)",
    "SignOrthogonal": "Orthogonal's exponents on a unit-entry Sign(M); its rank reading is stated (`SIGN_FULL_RANK`)",
}

# Audited dispositions keyed by assumption name; tests require complete coverage.
ASSUMPTION_DISPOSITIONS = {
    "ademamix slow clock": "conditional transfer regime — the slow EMA runs on the first-moment clock; the paper's mixed fast/slow memory is not a memory class",
    "ademamix slow-moment bound": "conditional modelling assumption, not proved: the step is O(1) by homogeneity; a bound uniform in the gradients needs beta3^2 < beta2 (counterexample tested)",
    "block_moments_comparable": "conditional modelling assumption, not proved: a row-normalised orthogonal step keeps comparable singular values (exact for an exact polar factor)",
    "entry_moments_spread": "conditional modelling assumption, not proved: an entrywise-normalised flat update stays flat; checked by width conformance",
    "entry_reweight_aligned": "conditional modelling assumption, not proved: an entrywise reweighting of an aligned step stays aligned on its own input",
    "factored second moment tracks g^2": "conditional modelling assumption — exact on a rank-one gradient (tested); the many-use reading is a heuristic",
    "mars approximate correction": "conditional modelling assumption — the approximate form's gain is the invariant; the exact form and global clip are not executed",
    "post_moment_shared_damping": "conditional modelling assumption: one group eps serves the inner damping and the normaliser (min envelope); executed homogeneity checked",
    "relative step weight scale": "conditional modelling assumption, not proved: the weight keeps its init scale; zero-init and outgrowing weights are undetermined",
    "second-moment blocks are dense": "conditional modelling assumption, not proved: a block's gradient entries are comparable; lookups use per-index blocks (tested)",
    "sign_correlation_map": "approximation, not proved: the Sign-then-Newton-Schulz correlation map by universality",
    "sign_full_rank": "conditional modelling assumption with a measured scope: flat below n ~ 1e3, rank-capped beyond (modes pinned by a test); open across the crossover",
    "sign_rank_one_step": "exact case: the first step of a one-use run (or zero momentum) is rank one and aligned",
    "sign_shared_input": "open limitation, not proved: a shared input component acts coherently on the spread Sign step (relu deviates at step 4)",
    "uncertified input capture": "conditional modelling assumption, not proved: a step no certified capture describes (a graft's norm part, a manifold's retraction) captures a Theta(1) input share",
    "unit_row_moment": "exact case under the stated saturated branch, decided only where fan_out's exponent is strictly below fan_in's and the rank cap's (equal exponents undecided, left on attainment): Newton-Schulz output of full row rank has band-fixed row norms, so a rows post-moment's V is deterministic",
    "update clipping changes no exponent": "conditional modelling assumption — the clip rescales by an O(1) factor; batch/duration responses are exact only where it does not bind",
    "aligned head change": "conditional modelling assumption — the trained head-specific score change depends on the O(1) learning-rate constants",
    "loss reads every output entry": "diagnostic convention, not proved: liveness's default roots (a loss ignoring an entry would make more entries dead); checked against autograd with random roots",
    "centred fixed-memory response law": "conditional transfer regime — the degree-q fixed-memory response and matching laws are stated, not proved",
    "centred response with nonzero susceptibility": "conditional transfer regime — the transform's stationary response must react linearly to a weak force",
    "coupled L2 force balance": "conditional modelling assumption, not proved: gradient-coupled L2 balances the mean force at the init parameter scale, assumed independent of batch and duration (slow and hybrid memory)",
    "declared transform response": "conditional transfer regime — the transform's linear susceptibility and covariance response are declared, not derived",
    "hybrid two-moment limit": "conditional transfer regime — hybrid memory requires a joint limit of the fixed first-moment filter and the B/D second-moment clock",
    "fixed-memory stationary response": "conditional transfer regime — fixed-memory factors require a stationary averaged response and integrated covariance",
    "feature-reduction coordinate independence": "conditional modelling assumption, not proved: init forward assumes independent coordinates (sqrt count), the update rule assumes trained changes add fully coherently (count); exercised by the width-scaling conformance case (tol 0.3, two documented slow-slope exceptions)",
    "position-reduction initialization independence and trained-change coherence":
        "conditional modelling assumption, not proved: initial positions use a square-root count and aligned trained changes use the full count",
    "value-change coherence": "conditional modelling assumption, not proved: a typical reading of an averaged value change; the Lean delta_attend_sound bounds the rule only by the declared alignment's gain (monotonicity), and a position-shared value change breaks the reading",
    "first-moment forgetting condition": "conditional regime-change assumption — enough post-transition relaxation is required to erase the old first moment",
    "LayerNorm iid coordinates": "conditional modelling assumption: LayerNorm's centring correction assumes iid zero-mean coordinates; moment propagation remains open (P0.10.1)",
    "Simple GIA Check": "conditional modelling assumption — gradient independence depends on the program's weight-reuse pattern",
    "adam_eps_above_noise": "conditional numerical regime — finite-width gradient noise can exceed Adam's damping",
    "attained step magnitude": "conditional modelling assumption — damping claims are upper bounds; step-1 attainment at init is proved for a norm gain (a batch: under an aggregated-cotangent condition), trained attainment is not derived (docs/research/gain_cotangent_nondegeneracy.md)",
    "exact cancellation": "conditional numerical regime, not proved: the Lean statements are over ℝ; executed in floats a cancelled gradient is a rounding residue (tests/test_exact_arithmetic.py)",
    "exact zero products": "conditional numerical regime, not proved: the Lean statements are over ℝ; an exact zero product stays 0 in floats only while values are finite and no eps vanishes in the state dtype (tests/test_exact_arithmetic.py)",
    "bitwise copies": "conditional numerical regime, not proved: the Lean statements are over ℝ; copies stay bitwise identical only under copy-alike arithmetic (tests/test_exact_arithmetic.py)",
    "uniform rounding position": "conditional numerical model, not proved: seed laws of `seeded` (reordered sums, stochastic rounding); checked against executed rounding in tests/test_seeded.py",
    "pair saddle": "conditional modelling assumption — the pair's structure is checked from the graph (`seeded.pair_path`); the mode Hessian's constants are task statistics",
    "path curvature": "conditional modelling assumption, not proved: a curved path op's Jacobian moves by at most its input's relative change (`seeded.blocks`); checked against an executed tanh pair in tests/test_seeded.py",
    "Gaussian gradient entries": "conditional statistical model, not proved: `compounding.ratchet_drift` / `flushed_fraction`; checked against torch on Gaussian gradients in tests/test_compounding_bias.py",
    "mean-field ratchet": "approximation, no error bound: `compounding.ratchet_path`; matched executed bf16 Adam within 2% in tests/test_compounding_bias.py",
    "Gaussian weight entries at init scale": "conditional statistical model, not proved: `compounding.update_bias` and the update condition of `compounding.exponents`; checked against torch Adam's first bf16 step in tests/test_compounding_bias.py",
    "structured step": "conditional regime assumption: a steady step rounds the same way every step (`compounding.update_bias`, `constant_level` with decay = gain = 1); noisy steps go through `rounded_mean`",
    "mean-field sum": "approximation, no error bound: `compounding.accumulation_path`; matched bf16 .grad accumulation within 1% in tests/test_compounding_bias.py",
    "aligned members": "conditional modelling assumption — routed members' update directions depend on training data and state",
    "balanced exposure": "conditional modelling assumption — token-to-expert traffic need not be balanced for an arbitrary router",
    "balanced_flat_spectrum": "conditional modelling assumption — a preconditioned update's singular values depend on its observed gradient",
    "built gradients are first order": "generic-operating-point assumption; structurally vanishing primitive paths are undetermined",
    "momentum numerator noncancellation": "conditional modelling assumption — filtered gradients can cancel across steps",
    "bounded radial share": "conditional modelling assumption — the radial component depends on the current input and update",
    "input-proportional consumer update": "conditional modelling assumption — holds for SGD / Muon consumers; a column-normalised (Adam, sign, Lion) consumer violates it (tests/test_rule_findings.py section 7)",
    "bounded sinkhorn logits": "conditional modelling assumption — bounded logits are a numerical regime, not a consequence of the graph",
    "clip_as_multiplier": "conditional modelling assumption — clipping is linear only while its data-dependent factor is treated as fixed",
    "copy deviation": "conditional modelling assumption — the deviation from copies is read to first order, with copy axes matched by name",
    "coefficient-gradient independence": "conditional modelling assumption — learned mixing coefficients can correlate with their gradients",
    "conditionally Gaussian update coherence": "conditional modelling assumption — covariance predicts a normalised update response only under the stated conditional input law",
    "damping_above_roundoff": "conditional modelling assumption — floating-point roundoff and damping are executor choices",
    "depth coherence policy": "conditional modelling assumption — a depth-uniform init-map prefix bound is not derived",
    "effective memory": "conditional modelling assumption — the scan's memory length depends on its gates and input sequence",
    "fixed-size Sinkhorn defect sensitivity": "conditional modelling assumption — the matrix size must be constant along every declared scaling axis for the finite-difference bound to absorb size factors",
    "independent contraction rows": "conditional modelling assumption — a contraction's gradient rows without softmax row moments are treated as independent across positions; not derived",
    "independent score rows": "conditional modelling assumption — the score-row law (i.i.d. Gaussian scores per row, independent rows, a random readout at the first step) is stated, not proved; checked against executed signals at T = 4 only",
    "first-order change": "conditional modelling assumption — neglecting higher-order update products requires a small-step regime",
    "flat_gradient_spectrum": "conditional modelling assumption — gradient singular values depend on data and training state",
    "fresh masks": "conditional modelling assumption — mask resampling is an executor/data-stream choice",
    "gaussian_rotated_gradient": "conditional modelling assumption — Gaussianity after rotation is a distributional approximation",
    "gradient independence": "conditional modelling assumption — activation and backward-gradient independence is data- and state-dependent",
    "grown-map near identity": "conditional modelling assumption — the grown map's full operator-norm deviation from the identity is not derived from the propagated direction",
    "grown-map attainment": "conditional modelling assumption — attainment of the coherent grown-map depth sum is not derived",
    "independent confinement ratios": "conditional modelling assumption — the anytime detector's pure-noise null treats sphere matrices as independent; shared minibatches correlate them",
    "joint capture independence": "conditional modelling assumption — data-dependent weights, selections and product factors can correlate with the values they act on",
    "integrable normalised read": "conditional modelling assumption — inverse normalisers can have non-integrable tails under some input laws",
    "iso-horizon training dynamics": "conditional modelling assumption — changing TPP can change the finite-horizon loss trajectory rather than preserve SDE-time dynamics",
    "mask-independent gradient": "conditional modelling assumption — the output gradient depends on the current mask through downstream computation",
    "mixing independent of the writes": "conditional modelling assumption — learned mixing can correlate with the values it combines",
    "non-lazy tensors": "solver obligation checked post-solve at tensor_engine/solve.py:189 via Derivation.lazy",
    "nondegenerate reads": "solver obligation checked post-solve at tensor_engine/desiderata.py:80 via Derivation.regimes",
    "normalised-stream transport": ("conditional pathwise hypothesis — the engine's clause is stated, not proved; "
                                    "the init ReLU MLP bound is proved on paper at fixed width (stream eps 0; small "
                                    "eps > 0 with high probability) and is width-uniform up to n^o(1) for "
                                    "n >= n_0(eps_b), at stream eps 0 and, in the same small-eps range (eps <= eps_0, "
                                    "conditional on r_0 >= 1 - sqrt(eps)), at eps > 0; numerically useless (w = n - 1 "
                                    "at every width evaluated); order-one eps is open; the Lean StreamTransport "
                                    "theorems are research steps (Doob over intervals, moving frame on an abstract "
                                    "equivariant block model, a nontrivial Householder instance), not tied to the "
                                    "shipped block; trained and attention bounds unproved"),
    "norm eps dominance": "conditional modelling assumption — the input mean square need not dominate the executor epsilon",
    "orthogonal input-covariance capture": "conditional modelling assumption — the update need not capture a Θ(1) share of the evaluated input covariance",
    "own-frame gap": "conditional modelling assumption — the conditioning of the update's own inputs depends on the batch and the weights",
    "damped normalisation floor": "conditional modelling assumption — the filtered gradient staying above Muon's damping is a trained-weight property, the damping part of attained step magnitude (docs/research/gain_cotangent_nondegeneracy.md)",
    "dictionary frame gap": "conditional modelling assumption — the dictionary's Gram gap at the parameter's input depends on the data and the weights",
    "cotangent mean share": "conditional modelling assumption — the cotangent position mean can vanish or decay with width",
    "centred-gradient remainder dominance": "conditional modelling assumption — the centred gradient can dominate its rank-one mean term",
    "key-contrast witness": "conditional modelling assumption — per-position factors need not vary the shared mean's projection",
    "diffuse input law": "conditional modelling assumption — the population input covariance off its structural frames need not be spread",
    "row-space share": "conditional modelling assumption — a fixed-fraction row space can miss a concentrated input law",
    "momentum frame ledger": "conditional modelling assumption — the input drift per step against the gradient is a constant-level condition",
    "depth residual-support share": "conditional modelling assumption — the residual-tangent projection and its depth-uniform positive share are not derived",
    "depth cone geometry": "conditional modelling assumption — conditioning, comparable size, transport and momentum preservation are not derived",
    "orthogonal saturated Newton-Schulz branch": "conditional modelling assumption — a fixed-step quintic is linear on singular directions below its crossover",
    "orthogonal mixed terms": "conditional modelling assumption — cross-term cancellation depends on the joint input law",
    "orthogonal_flat_spectrum": "conditional modelling assumption — an orthogonalised update need not have a flat nonzero spectrum",
    "positive sinkhorn epsilon transfer": "conditional modelling assumption — the epsilon * (composed depth) transfer is the numeric-scale record's choice, not derived beyond the mean-retention reading",
    "post-filter normalisation memory class": "conditional transfer regime — a post-filter normaliser's centred stationary response and integrated covariance are not derived",
    "query update as a readout": "conditional modelling assumption — query updates behave as readouts only under the stated dependence structure",
    "routed sign coherence": "conditional modelling approximation — the sign update's coherence over a member's selecting positions is taken from the dense sign rule; Lean proves only the count's law",
    "scan gradient independence": "conditional modelling assumption — scan states and their backward signals can correlate after training",
    "selection fixed over a step": "conditional modelling assumption — routing boundaries can change during a finite update",
    "slow-memory OU limit": "conditional transfer regime — slow momentum is an augmented OU state whose relaxation must scale with the horizon",
    "sgd sized by its largest gradient": "conditional modelling assumption — the selected run-wide peak is an optimizer scaling convention",
    "step falling with the gradient": "conditional modelling assumption — a step falling with the gradient is sized at the training scale; its damping caps the peak at the constant `calculus.falling_step_cap` (closed form for Shampoo-like damping, checked on executed steps at degrees -1 and -2 and numerically at other powers, not proved); another damping shape is capped without a number; an undamped one is refused",
    "per-token positions": "conditional modelling assumption — the ray coupling of the graph's positions axis to the tokens per step is not visible in the IR (an axis named batch or tokens is refused); tests/test_rule_findings.py section 5",
    "spread attention": "conditional modelling assumption — sharp heads and attention sinks violate effective-key growth",
    "spread pooling": "conditional modelling assumption — pooled inputs may remain correlated instead of averaging down",
    "spread routing weights": "conditional modelling assumption — routers may concentrate mass on a bounded number of experts",
    "steady-state transient propagation": "conditional modelling approximation — transient paths use their steady-state propagation shares",
    "tested-use noncancellation": "conditional modelling assumption — tested inputs can cancel a sign-like update's predicted action",
    "stream-gradient independence": "conditional modelling assumption — a trained stream can correlate with its backward signal",
    "tap independence": "conditional modelling assumption — convolution taps can be correlated by the input process",
    "uncorrelated depth sources": "conditional modelling assumption — depth readouts may share trained directions",
    "uncorrelated scores": "conditional modelling assumption — recurrent scan scores can correlate across time",
    "uncorrelated selected members": "conditional modelling assumption — router selection can choose correlated experts",
    "vanishing Z-dot": "conditional modelling assumption — the relevant Tensor Programs derivative coefficient need not vanish",
}

RESEARCH_AREA_REASONS = {
    "Solver": "certificate metatheory; the generated per-name modules are credited via CERTIFICATE_BRIDGES",
    "Steps": "worked training-step theory, not a shipped rule",
    "Gaussian": "probability infrastructure, not a shipped rule",
    "Limits": "limit-theorem infrastructure, not a shipped rule",
    "Programs": "Tensor Programs research semantics, not a shipped rule",
    "RuleCheck": "model metatheory counts only when its statement calls a model function",
    "Positivity": "nondegeneracy research, not an exponent computation",
    "ActLower": "activation lower-bound research, not an exponent computation",
    "AttnBall": "attention backward small-ball research for the coefficient certificates; not yet consumed by them",
    "PositionPairing": "first-step pairing research for gradients summed over positions; not yet consumed by the certificates (P0.3)",
    "ShiftExp": "coefficient-certificate expectation lemmas; certificate-to-runtime attribution is tracked in P0.8.4(c)",
    "Pairing": "update-pairing research, not a shipped rule",
    "Coefficients": "certificate metatheory; the generated per-name modules are credited via CERTIFICATE_BRIDGES",
    "Stability": "program-stability research, not a shipped rule",
    "AdamLimit": "optimizer limit research, not a shipped rule",
    "NetLaw": "initial-weight-law transport research, not a shipped rule",
    "NormAdam": "optimizer limit research, not a shipped rule",
    "LoraOnset": "fixed-rank onset research, not a shipped rule",
    "AttentionAdam": "optimizer limit research, not a shipped rule",
    "MuonLimit": "optimizer limit research, not a shipped rule",
    "NonSmooth": "nonsmooth limit research, not a shipped rule",
    "Rates": "finite-width rate research, not a shipped rule",
    "BatchLimit": "batch-limit research, not a shipped rule",
    "AdamBatch": "Adam batch-limit research, not a shipped rule",
    "AdamRelu": "Adam/ReLU limit research, not a shipped rule",
    "NormLimit": "normalization limit research, not a shipped rule",
    "ResidualLimit": "residual-network limit research, not a shipped rule",
    "AttentionLimit": "attention limit research, not a shipped rule",
    "StableDegree": "degree-control metatheory, not a shipped rule",
    "TrainingNoAtom": "training regularity research, not a shipped rule",
    "RatesPair": "finite-width pairing-rate research, not a shipped rule",
    "ErfBridge": "verified numerical-function infrastructure, not a shipped exponent rule",
    "UpdateActions": "action bounds justify model hypotheses but do not compute an engine rule",
    "RuleBundles": "bundled analytic hypotheses, not a shipped rule",
    "TrainedDeep": "trained-depth theory, not a shipped rule",
    "TrainedAttention": "trained-attention theory, not a shipped rule",
    "PreNormLimit": "pre-norm limit research, not a shipped rule",
    "AttentionHeads": "growing-head limit research, not a shipped rule",
    "TrainedStack": "trained-stack theory, not a shipped rule",
    "AdamPositions": "effective-position research, not a shipped rule",
    "Blocks": "block Tensor Programs research, not a shipped rule",
    "PostFilter": "post-filter clock research, not yet consumed by the engine (todo P0.11)",
    "StreamTransport": ("generic normalised-stream transport lemmas behind the stated hypothesis "
                        "NORMALIZED_STREAM_TRANSPORT, not a shipped rule"),
}


# ------------------------------------------------------------------------------------------------ Python side

def claim_readers() -> dict[str, set[str]]:
    """Claim (Lean name) -> labels of the engine functions that read it, over every tensor_engine module."""
    import tensor_engine
    from tensor_engine import claims
    from tensor_engine.claim_readers import claim_names, function_names, module_functions, readers
    names = claim_names()
    found: dict[str, set[str]] = defaultdict(set)
    for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if info.name.startswith(("tensor_engine.claims", "tensor_engine.claim_readers")):
            continue
        module = importlib.import_module(info.name)
        for label, fn in module_functions(module):
            try:
                used = function_names(fn) & names
            except (OSError, TypeError, SyntaxError):
                continue
            for name in used:
                found[getattr(claims, name).name].add(label)
    for claim, labels in readers().items():         # rule sets name their claims as data (`rulelang`)
        found[claim].update(label for label in labels if ".rule_set." in label)
    return found


def _top(label: str) -> str:
    return label.split(".")[0]


def claim_category(claim, area: str, readers: set[str]) -> str:
    tops = {_top(r) for r in readers}
    executor = tops & set(EXECUTOR_MODULES)
    validation = tops & set(VALIDATION_MODULES)
    if tops - executor - validation:
        return "rule"
    if executor:
        return "executor"
    if validation:
        return "TP"
    if _cites_live_code(claim.used_by):
        return "cited"
    return "research"


def claim_bridge(claim, area: str, readers: set[str], model_roots: set[str]) -> str:
    """The claim's bridge: `claim_category`, upgraded to the rule model when a `_holds` theorem's statement is about
    the model (Lean's `model-root` evidence) and the category is below it."""
    category = claim_category(claim, area, readers)
    if ORDER.index(category) > ORDER.index(MODEL_BRIDGE) and any(f"TensorEngine.{t}" in model_roots
                                                                 for t in claim.theorems()):
        return MODEL_BRIDGE
    return category


def _cites_live_code(used_by: str) -> bool:
    """Whether ``used_by`` starts by naming an attribute of a tensor_engine module that exists (e.g. ``rules.backward``,
    ``torch_optim.momentum_walk``)."""
    match = re.match(r"\s*([a-z_]+(?:\.[A-Za-z_][A-Za-z0-9_]*)+)", used_by)
    if not match:
        return False
    parts = match.group(1).split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module("tensor_engine." + ".".join(parts[:cut]))
        except ImportError:
            continue
        for attr in parts[cut:]:
            if not hasattr(obj, attr):
                return False
            obj = getattr(obj, attr)
        return True
    return False


# ------------------------------------------------------------------------------------------------ Lean side

def _certified_names(generator: str) -> tuple[str, ...]:
    return tuple(importlib.import_module(generator).CERTIFIED)


_COLLECT = """
import json, sys, pytest
class Names:
    found = {}
    def pytest_collection_modifyitems(self, items):
        for item in items:
            params = getattr(item, "callspec", None) and item.callspec.params
            if params and "name" in params:
                self.found.setdefault(item.nodeid.split("[")[0], []).append(params["name"])
plugin = Names()
pytest.main(["--collect-only", "-q", "-p", "no:xdist", *sys.argv[1:]], plugins=[plugin])
print(json.dumps(plugin.found))
"""


def collect_declared(bridges=None) -> dict[str, set[str]]:
    """Node id -> the `name` parameters of the tests pytest collects for the declared node ids (one subprocess; a
    missing node id makes pytest collect nothing)."""
    node_ids = [node for _, nodes in (CERTIFICATE_BRIDGES if bridges is None else bridges) for node in nodes]
    run = subprocess.run([sys.executable, "-c", _COLLECT, *node_ids], cwd=ROOT, capture_output=True, text=True)
    return {node: set(names) for node, names in json.loads(run.stdout.splitlines()[-1]).items()}


def uncovered_certificates(bridges=None, collected=None) -> list[str]:
    """Problems with the declared certificate bridges: a certified name no collected test is parametrized by, or a
    missing generated module. Empty: every certified name is tied to the engine by a declared, existing test."""
    bridges = CERTIFICATE_BRIDGES if bridges is None else bridges
    collected = collect_declared(bridges) if collected is None else collected
    problems = []
    for generator, node_ids in bridges:
        module = importlib.import_module(generator)
        covered = set().union(*(collected.get(node, set()) for node in node_ids))
        for name in _certified_names(generator):
            if name not in covered:
                problems.append(f"{generator}: {name} has no declared test among {node_ids}")
            if not (module.CERT_DIR / f"{name}.lean").exists():
                problems.append(f"{generator}: {name} has no generated module")
    return problems


def certificate_modules() -> set[str]:
    """The Lean modules of every certified name of a declared bridge."""
    return {(importlib.import_module(generator).CERT_DIR / f"{name}.lean").relative_to(FORMAL).with_suffix("")
            .as_posix().replace("/", ".")
            for generator, _ in CERTIFICATE_BRIDGES for name in _certified_names(generator)}

def roots() -> list[tuple[str, str, str]]:
    """(Lean root, category, area) for every root: claim theorems, extra theorems, differential-test modules."""
    from tensor_engine.claims import AREAS
    readers = claim_readers()
    out = []
    for area, module in AREAS.items():
        categories = set()
        for claim in module.CLAIMS:
            category = claim_category(claim, area, readers.get(claim.name, set()))
            categories.add(category)
            out += [(f"TensorEngine.{t}", category, area) for t in claim.theorems()]
        out += [(f"TensorEngine.{t}", "extra", area) for t in module.EXTRA_THEOREMS]
    out += [(f"module:{m}", category, "-") for m, category in DIFFERENTIAL_MODULES.items()]
    out += [(f"module:{m}", "certificate", "-") for m in sorted(certificate_modules())]
    return out


def run_lean(root_list: list[tuple[str, str, str]], out: Path) -> None:
    lake = shutil.which("lake")
    if lake is None:
        raise SystemExit("lake not found: the map needs the built formal/ tree")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="\n") as f:
        f.write("\n".join(f"{category.replace(' ', '_')} {r}" for r, category, _ in root_list) + "\n")
    env = dict(os.environ, TE_ROOTS=f.name, TE_OUT=str(out), TE_MODEL_ENTRY=MODEL_ENTRY,
               TE_MODEL_GROUP=MODEL_BRIDGE.replace(" ", "_"))
    proc = subprocess.run([lake, "env", "lean", str(ROOT / "tools" / "lean_decl_deps.lean")], cwd=FORMAL, env=env,
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0 or not out.exists() or "missing root" in proc.stderr + proc.stdout:
        raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])


def read_deps(path: Path) -> list[tuple[str, int, int, list[str]]]:
    """(module, first line, last line, the bridges whose roots use the declaration)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            rows.append((parts[0], int(parts[1]), int(parts[2]), [p.replace("_", " ") for p in parts[3:]]))
    return rows


def read_model_roots(path: Path) -> set[str]:
    """The theorem roots whose statement is about the rule model (the dump's `model-root <name>` lines)."""
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("model-root ")}


def read_requested_roots(path: Path) -> set[str]:
    """The explicitly requested declaration roots confirmed present by the dumper."""
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("requested-root ")}


# ------------------------------------------------------------------------------------------------ attribution

def module_path(module: str) -> Path:
    return FORMAL.joinpath(*module.split(".")).with_suffix(".lean")


def is_generated(module: str) -> bool:
    if module.startswith(("TensorEngine.Generated.", "TensorEngine.Axioms.")) or module == "TensorEngine":
        return True
    path = module_path(module)
    return path.exists() and "GENERATED" in "".join(path.read_text(encoding="utf-8").splitlines()[:3])


def file_areas() -> dict[str, str]:
    """Lean module -> the area it belongs to: Proofs/<A>.lean and Proofs/<A>/**, else the areas whose proof root
    imports it (transitively; "shared" if several), Rules/** -> "RuleModel", Ops / OpsReal -> "Ops"."""
    from tensor_engine.claims import AREAS
    imports: dict[str, list[str]] = {}
    for path in (FORMAL / "TensorEngine").rglob("*.lean"):
        module = path.relative_to(FORMAL).with_suffix("").as_posix().replace("/", ".")
        imports[module] = re.findall(r"^import\s+(\S+)", path.read_text(encoding="utf-8"), re.M)
    owner: dict[str, set[str]] = defaultdict(set)
    for area in AREAS:
        todo, seen = [f"TensorEngine.Proofs.{area}"], set()
        while todo:
            m = todo.pop()
            if m in seen or m not in imports:
                continue
            seen.add(m)
            owner[m].add(area)
            todo += [i for i in imports[m] if i.startswith(("TensorEngine.Proofs.", "TensorEngine.Generated."))]
    out = {}
    for module in imports:
        parts = module.split(".")
        if parts[1] in ("Generated", "Axioms") and len(parts) > 2:
            out[module] = parts[2]
        elif parts[1] in ("Ops", "OpsReal"):
            out[module] = "Ops"
        elif parts[1] == "Rules":
            out[module] = "RuleModel"
        elif parts[1] == "Proofs" and len(parts) > 2 and parts[2] in AREAS:
            out[module] = parts[2]
        elif parts[1] == "Proofs" and parts[2:] == ["Common"]:
            out[module] = "Common"
        elif len(owner[module]) == 1:
            out[module] = next(iter(owner[module]))
        elif owner[module]:
            out[module] = "shared: " + ", ".join(sorted(owner[module]))
        else:
            out[module] = "-"
    out["TensorEngine.Ops"] = "Ops"
    return out


def line_categories(deps, generated=None) -> dict[str, dict[int, str]]:
    """Module -> line -> the best category of the declarations covering it. Only generated modules (by default
    `is_generated`) take the certificate category: the hand-written modules a certificate imports are not credited."""
    generated = is_generated if generated is None else generated
    rank = {c: i for i, c in enumerate(ORDER)}
    lines: dict[str, dict[int, str]] = defaultdict(dict)
    for module, start, end, categories in deps:
        categories = [c for c in categories if c != "certificate" or generated(module)]
        best = min(categories, key=rank.__getitem__, default="unreached")
        for line in range(start, end + 1):
            old = lines[module].get(line)
            if old is None or rank[best] < rank[old]:
                lines[module][line] = best
    return lines


# ------------------------------------------------------------------------------------------------ report

def report(deps_file: Path | None = None) -> str:
    from tensor_engine.claims import AREAS
    root_list = roots()
    if deps_file is None:
        deps_file = Path(tempfile.gettempdir()) / "te_lean_decl_deps.txt"
        run_lean(root_list, deps_file)
    deps = read_deps(deps_file)
    model_roots = read_model_roots(deps_file)
    lines = line_categories(deps)
    areas = file_areas()
    readers = claim_readers()

    table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    generated: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for module, by_line in lines.items():
        area = areas.get(module, "-")
        if is_generated(module):
            for category in by_line.values():
                generated[area][category] += 1
            continue
        for category in by_line.values():
            table[area][category] += 1

    total = sum(sum(v.values()) for v in table.values())
    single_source = sum(v[c] for v in table.values() for c in ("rule", "executor"))
    rule_model = sum(v["rule model"] for v in table.values())
    engine = sum(v[c] for v in table.values() for c in ENGINE)
    with_tp = engine + sum(v["TP"] for v in table.values())
    generated_total = sum(sum(v.values()) for v in generated.values())
    generated_certificates = sum(v["certificate"] for v in generated.values())
    claims = [c for module in AREAS.values() for c in module.CLAIMS]
    def bridge(area, c):
        return claim_bridge(c, area, readers.get(c.name, set()), model_roots)

    read_claims = [c for area, module in AREAS.items() for c in module.CLAIMS
                   if bridge(area, c) in ("rule", "executor")]
    out = ["**Headlines (hand-written declaration lines reachable from the corresponding roots):**",
           f"- **single-source (claims the engine reads): {100 * single_source / total:.0f}%** "
           f"({single_source} of {total} lines); **claim-count share: {100 * len(read_claims) / len(claims):.0f}%** "
           f"({len(read_claims)} of {len(claims)} claims).",
           f"- **rule model (the Lean model and the theorems whose statements are about it), tied to `rules.py` by a "
           f"differential test (sampled, not proved): "
           f"{100 * rule_model / total:.0f}%** ({rule_model} of {total} lines).",
           f"The line volume is dominated by a few large files. All bridge figures describe code reachable from "
           f"roots, not a fraction of engine behavior proved. The five engine-related bridges total "
           f"{100 * engine / total:.0f}%; {100 * with_tp / total:.0f}% including TP. Generated Lean is not counted "
           f"in those hand-written shares: {generated_total} lines, of which {generated_certificates} are "
           f"verified by a certificate bridge.", ""]

    out += ["### Volume by bridge", "", "| bridge | lines | share | what ties it to the engine |", "|---|---:|---:|---|"]
    for c in ORDER:
        n = sum(v[c] for v in table.values())
        out.append(f"| {c} | {n} | {100 * n / total:.1f}% | {BRIDGE_TEXT[c]} |")
    out.append("")

    out += ["### Per area", "",
            "Lines are the lines hand-written declarations span (their doc comments included; file headers, section comments and imports excluded); a line counts for the best "
            "bridge of the roots that use it. Claims: read by the engine (rule or executor) / total. Readers: the "
            "engine modules whose code names one of the area's claims.", "",
            "| area | lines | verifies engine | main bridge | claims read | readers | generated lines (bridged) |",
            "|---|---:|---:|---|---:|---|---:|"]
    for area in sorted(table, key=lambda a: -sum(table[a].values())):
        counts = table[area]
        n = sum(counts.values())
        eng = sum(counts[c] for c in ENGINE)
        main = max(ORDER, key=lambda c: (counts[c], -ORDER.index(c)))
        module = AREAS.get(area)
        if module is not None:
            read = [c for c in module.CLAIMS if bridge(area, c) in ("rule", "executor")]
            claims_read = f"{len(read)} / {len(module.CLAIMS)}"
            tops = sorted({_top(r) for c in module.CLAIMS for r in readers.get(c.name, set())})
            reader_text = ", ".join(tops) if tops else "-"
        else:
            claims_read, reader_text = "-", "-"
        out.append(f"| {area} | {n} | {100 * eng / n:.0f}% | {main} | {claims_read} | {reader_text} | "
                   f"{sum(generated[area].values())} ({generated[area]['certificate']}) |")
    out.append("")

    out += ["### Claims by bridge", "",
            "Every claim's category (the bridge its `_holds` theorems count for). `cited` and `research` claims are "
            "proved but nothing in the engine executes them.", ""]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for area, module in AREAS.items():
        for c in module.CLAIMS:
            by_cat[bridge(area, c)].append(f"{area}.{c.name}")
    for c in ORDER:
        if by_cat.get(c):
            out.append(f"- **{c}** ({len(by_cat[c])}): " + ", ".join(f"`{n}`" for n in by_cat[c]))
    out.append("")
    out += model_statement_section(root_list, model_roots)
    out += flags(readers, lambda area, c: bridge(area, c))
    return "\n".join(out) + "\n"


def model_statement_section(root_list, model_roots: set[str]) -> list[str]:
    """Which theorem roots the statement test (`lean_decl_deps.lean`) found to be about the rule model, by area."""
    from tensor_engine.claims import AREAS
    kind: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])      # (area, kind) -> [about the model, all]
    for root, category, area in root_list:
        if area == "-":
            continue
        key = (area, "extra theorems" if category == "extra" else "claim theorems")
        kind[key][1] += 1
        kind[key][0] += root in model_roots
    out = ["### Theorems whose statement is about the rule model", "",
           "Found by Lean, not by area name: a theorem root counts when its statement (through the definitions it "
           "mentions) calls a function defined in the rule model's modules (the import closure of `Rules.Protocol`). "
           "What such a root uses counts as rule model too. Areas with at least one such root:", "",
           "| area | claim theorems about the model | extra theorems about the model |", "|---|---:|---:|"]
    for area in AREAS:
        cells = []
        for k in ("claim theorems", "extra theorems"):
            hit, total = kind[(area, k)]
            cells.append(f"{hit} / {total}")
        if any(kind[(area, k)][0] for k in ("claim theorems", "extra theorems")):
            out.append(f"| {area} | {cells[0]} | {cells[1]} |")
    hit = sum(1 for r, _, a in root_list if a != "-" and r in model_roots)
    total = sum(1 for _, _, a in root_list if a != "-")
    out += ["", f"{hit} of {total} theorem roots.", ""]
    return out


def flags(readers, bridge=None) -> list[str]:
    """Things the engine relies on that nothing proves: stated assumptions, primitives / transforms whose rule code
    reads no claim. And proved areas nothing relies on."""
    import tensor_engine
    from tensor_engine import calculus
    from tensor_engine.assumptions import Stated
    from tensor_engine.claim_readers import claim_names, function_names, functions
    from tensor_engine.claims import AREAS
    from tensor_engine.primitives import PRIMITIVES
    out = ["### Flags: the engine relies on it, nothing proves it", ""]

    holders: dict[int, list[str]] = {}         # id of a Stated -> where it is held (module constants, class assumes)
    by_id: dict[int, Stated] = {}
    for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if info.name.startswith("tensor_engine.claims"):
            continue
        module = importlib.import_module(info.name)
        label = info.name.removeprefix("tensor_engine.")
        for name, value in vars(module).items():
            if isinstance(value, Stated):
                by_id[id(value)] = value
                holders.setdefault(id(value), []).append(f"{label}.{name}")
            if isinstance(value, type) and value.__module__ == info.name:
                declared = vars(value).get("assumes", ())
                for item in declared if isinstance(declared, (tuple, list)) else ():
                    if isinstance(item, Stated):
                        by_id[id(item)] = item
                        holders.setdefault(id(item), []).append(f"{label}.{name}.assumes")
    out.append("**Stated assumptions** (`assumptions.Stated`), with their audited disposition and locations:")
    out.append("")
    by_name: dict[str, list[str]] = {}
    for key, s in by_id.items():
        by_name.setdefault(s.name, []).extend(holders[key])
    for name in sorted(by_name):
        out.append(f"- {name} — {ASSUMPTION_DISPOSITIONS[name]}: " +
                   ", ".join(f"`{h}`" for h in dict.fromkeys(by_name[name])))
    out.append("")

    names = claim_names()
    no_claim = []
    for kind, primitive in sorted(PRIMITIVES.items()):
        cls = type(primitive)
        module = importlib.import_module(cls.__module__)
        used = set()
        for _, fn in functions(cls) + functions(module):
            try:
                used |= function_names(fn) & names
            except (OSError, TypeError, SyntaxError):
                pass
        if not used and not getattr(cls, "claims", ()):
            no_claim.append(f"primitive `{kind}` ({cls.__module__.removeprefix('tensor_engine.')})")
    for cls in calculus._TRANSFORMS:
        used = set()
        for _, fn in functions(cls):
            try:
                used |= function_names(fn) & names
            except (OSError, TypeError, SyntaxError):
                pass
        if not used:
            no_claim.append(f"transform `{cls.__name__}` ({cls.__module__.removeprefix('tensor_engine.')})")
    out.append("**Rule code intentionally requiring no claim:**")
    out.append("")
    out += [f"- {x} — {INTENTIONAL_RULE_GAPS[x.split('`')[1]]}" for x in no_claim] or ["- none"]
    out.append("")

    out += ["### Flags: proved, nothing relies on it", "",
            "Areas none of whose claims verifies an engine computation (rule, executor or rule model), with where "
            "their claims are used instead:", ""]
    for area, module in AREAS.items():
        cats = [bridge(area, c) if bridge else claim_category(c, area, readers.get(c.name, set()))
                for c in module.CLAIMS]
        if not any(c in ENGINE for c in cats):
            summary = ", ".join(f"{c} {cats.count(c)}" for c in ORDER if c in cats)
            out.append(f"- **{area}** ({len(cats)} claims: {summary}) — {RESEARCH_AREA_REASONS[area]}")
    out.append("")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help=f"update the generated block of {DOC.name}")
    parser.add_argument("--deps", type=Path, help="reuse a tools/lean_decl_deps.lean dump instead of running Lean")
    args = parser.parse_args()
    text = report(args.deps)
    if not args.write:
        print(text)
        return
    doc = DOC.read_text(encoding="utf-8")
    head, rest = doc.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    DOC.write_text(head + BEGIN + "\n\n" + text + "\n" + END + tail, encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
