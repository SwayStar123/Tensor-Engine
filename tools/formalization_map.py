"""The formalization map: for every Lean area, what engine computation or stated
assumption it verifies, and through which bridge. Derived mechanically:

* **Who reads a claim** (Python side): `claim_readers.readers`, the scan that prints the "Read by" lines.
* **Which Lean proves what** (Lean side): `tools/lean_decl_deps.lean` walks, for every root, the project declarations
  its type and proof use, transitively (one search per bridge, from all its roots), and reports each declaration's
  source lines. The roots are every claim's
  `_holds` theorems, every area's `EXTRA_THEOREMS`, and the modules the differential tests execute (the rule model
  `Rules.Protocol`, run by `rulecheck`; the ops `Ops*`, run by the `primcheck*` executables).

A declaration's lines count for the best bridge among the roots that reach it, in this order:

1. ``rule``: a claim read by the engine's derivation code (`rules`, the primitives, the calculus transforms, `sde`,
   `solve`, `constants`, ...): claims -> rule, single-source. Read means computed from (`claim_readers`): an exponent,
   coefficient, constant or evaluation of the claim, or a decision on its facts; naming it is not reading it.
2. ``executor``: a claim read by the training code path (`torch_optim`, `newton_schulz`, ...).
3. ``rule model``: the Lean rule model, tied to `rules.py` by the differential test
   (`tests/test_rulecheck_differential_*.py`). A declaration counts for it when it is reachable from the model's
   module (`Rules.Protocol`) or from a theorem root whose *statement* mentions a function of the evaluator: of the
   import closure of `MODEL_EVALUATOR` (`rules.py` and `solve.evaluate`'s sweep, without the example graphs
   `Rules.Protocol` also imports), outside the exponent algebra (`MODEL_ALGEBRA`). Literal tables, data and exponent
   arithmetic do not count. The soundness theorems about the model are filed under any area, and the statement, not
   the area's name, says what a theorem is about.
4. ``ops``: the executable ops, tied to `torch_ops.py` by the differential tests (`tests/test_lean_differential*.py`).
5. ``certificate``: the generated per-name certificate modules (not the hand-written modules they import) of
   `CERTIFICATE_BRIDGES`, each name tied by a declared, existing test to the engine: the TP4 fixture's Solver certificate against a
   fresh solve; Coefficients as a measured lower bound / band against the executed first step.
6. ``one-sided``: would take a bridge above, but its conclusion is only an upper or lower bound (`Claim.bounds`, or
   Lean's verdict on a root's statement) while its reading is exact; one whose ``terms_kind`` declares that side
   ("bound", "lower": the rules read it as that bound) keeps its bridge.
7. ``conditional``: would take a bridge above, but rests on hypotheses no use discharges (declared, or an
   undischarged `Stated` in its ``rests`` or serving as its regime: `conditions`) or a degenerate
   witness.
8. ``undeclared``: would take an engine bridge, but declares no ``bounds`` and its Lean statements do not show it
   total (below).
9. ``TP``: a claim read only by the Tensor Programs limit calculator (`tensor_engine/tp/`), whose limits the TP
   comparison (`tp/compare.py`) checks against the engine's exponents: validation, not the engine.
10. ``serves demoted``: a claim whose proof, via use, serves only demoted (one-sided, conditional, undeclared) roots.
11. ``unresolved``: a claim engine code reads into a store the static reader loses (`claim_readers.unresolved`):
    neither credited nor a mention.
12. ``named``: a claim engine code names (lists, prints, or guards with a raise) but computes nothing from.
13. ``cited``: a claim no code names, but whose ``used_by`` names live engine code (prose, at best a numeric test).
14. ``extra``: an area's extra theorems that no claim uses and whose statements are not about the rule model.
15. ``research``: a claim nothing reads or cites.
16. ``unreached``: declarations no root uses.

A claim without declared ``bounds`` is ``undeclared``, outside the engine bridges, unless Lean finds it *total*
(`not_total`, from the dump's `hypothesis` / `conclusion` lines): no theorem of the claim assumes anything of its
inputs, and each concludes only equations, equivalences or derivatives (`EXACT_HEADS`). Total means no input is
restricted, not that the conclusion pins the engine's reading (Lean's junk values, `x / 0`, make some equations hold
by default). A hypothesis is a `Prop` binder, a binder bundling a
proof (`Subtype`, a project structure with a `Prop` field, a library type outside the proof-free `domainTypes`, a class
on a term), or an index binder (`i : Fin n`, `i : ι`) the conclusions never use (it only assumes an index exists). An equation of predicates or sets, or an equivalence
with a side that is not itself total, is no exact conclusion. The one allowed hypothesis is, in the scaling theorem, a
closed lower bound (`0 < N`) on the scale (the first binder of its first telescope) when the conclusions use it only
as the base of real powers: the engine never supplies it and every large width satisfies it. A total claim is read as
exact. An exact claim, declared or total, qualifies only when every attainment premise linked through
``rests`` or its own conditions (`lean_credit.own_conditions`) is discharged.

A claim's bridge is its own category (who reads it, upgraded to ``rule model`` by its statement), or, credited *via
use*, a better engine bridge when its proof lies inside that bridge's roots' proofs: each of its theorems is used by
such a root, or decomposes, through the theorems of its own area it applies (seen through its area's definitions,
such as a hypothesis bundle built from lemmas), into theorems that are (`use_category`). A claim taking an engine
bridge any of these ways is ``undeclared``, ``conditional`` or ``one-sided`` instead when it is so (`_demoted`); Lean
files such roots, and every model root whose conclusion is one-sided, under those groups, never the rule model's. Demotion is per root:
a demoted claim's proof lines that an engine root also uses still count for that root's bridge.

Run: ``python -m tools.formalization_map --write MAP`` (runs Lean twice: the statement lines, which decide the total
claims, then the dump, ~20 min; ``--deps FILE`` reuses a dump). Builds its Lean imports first. The map is a whole-repo
aggregate, so only an integration train writes it, on its clean verified head, stamped with that commit; task PRs
never touch it. ``--check MAP`` fails when the published block differs from a fresh report (release verification).
Generated Lean (the claims' statements and axiom checks, `Rules/Claims/`, and the generated
certificate proofs) is reported in its own column, never in the headline's hand-written volume.
"""
from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import importlib
import inspect
import json
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from functools import cache
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import claim_readers
from tensor_engine.claims import AREAS, CLAIMS, DEFAULT_LIBRARY, axiom_modules, libraries, proof_module, proof_stem
from tensor_engine.claims import credit, positivity, rests
from tensor_engine.claims.core import TERMS_BOUNDS
from tensor_engine.claims.lean_credit import own_conditions, rows as credit_rows, side as credit_side
from tensor_engine.verification import CREDITED

ROOT = Path(__file__).resolve().parents[1]
FORMAL = ROOT / "formal"
CREDIT = ROOT / "tensor_engine" / "claims" / "credit.py"
BEGIN, END = "<!-- BEGIN GENERATED (tools/formalization_map.py) -->", "<!-- END GENERATED -->"
STAMP = "Generated by an integration train at commit"      # master may have moved since; the commit says what it is

ORDER = ("rule", "executor", "rule model", "ops", "certificate", "one-sided", "conditional", "undeclared", "TP",
         "serves demoted", "unresolved", "named", "cited", "extra", "research", "unreached")
CERTIFICATE_BRIDGES = (     # (generator whose CERTIFIED names are bridged, tests parametrized by `name` that compare
    # each name's certificate data with what the engine computes; `uncovered_certificates` checks they exist)
    ("tensor_engine.claims.tp4_fixture",
     ("tests/test_claims_solver.py::test_tp4_fixture_is_the_engines",)),
    ("tools.coefficient_certificates",
     ("tests/test_coefficient_certificates.py::test_mlp_coefficients_match_the_executed_first_step",
      "tests/test_coefficient_certificates.py::test_transformer_coefficients_lower_bound_the_executed_model")))
MODEL_ENTRY = "TensorEngine.Rules.Protocol"      # the rule model's module, run by `rulecheck`
MODEL_EVALUATOR = ("TensorEngine.Rules.Sweep", "TensorEngine.Rules.Backward",    # rules.py + solve.evaluate's sweep
                   "TensorEngine.Rules.ParamActivation")
MODEL_ALGEBRA = "TensorEngine.Rules.Exp"         # the exponent algebra: its functions are not the evaluation
MODEL_BRIDGE = "rule model"
CONDITIONAL, ONE_SIDED, UNDECLARED, SERVES_DEMOTED = "conditional", "one-sided", "undeclared", "serves demoted"
UNRESOLVED = "unresolved"
UPPER_PREDICATES = ("TensorEngine.Rules.Upper", "TensorEngine.Rules.ChangeR", "TensorEngine.Rules.UpperSum",
                    "TensorEngine.Rules.Actions.OpBound", "TensorEngine.Rules.Trained.OpBound",
                    "TensorEngine.Rules.Bundles.ProdBound", "TensorEngine.Rules.TrainedDeep.FeatG",
                    "TensorEngine.Rules.TrainedDeep.SubBound")      # one-sided scale predicates (Lean's verdict)
LOWER_PREDICATES = ("TensorEngine.Rules.Lower",)
SIDE_MARKERS = ("TensorEngine.Serves.upper", "TensorEngine.Serves.lower")     # identity on `Prop`: the wrapped side only
ENGINE = ("rule", "executor", "rule model", "ops", "certificate")  # verifies something the engine computes
DEMOTED = (ONE_SIDED, CONDITIONAL, UNDECLARED)   # would verify the engine, but is demoted (`_demoted`)
EXECUTOR_MODULES = ("torch_optim", "torch_model", "torch_ops", "torch_bridge",
                    "newton_schulz", "gradient_spectrum")
VALIDATION_MODULES = ("tp", "validate")
DIFFERENTIAL_MODULES = {          # module roots -> bridge (what the differential tests execute)
    MODEL_ENTRY: MODEL_BRIDGE,
    "TensorEngine.Ops": "ops", "TensorEngine.Ops.Norm": "ops", "TensorEngine.Ops.Attention": "ops",
    "TensorEngine.Ops.Elementwise": "ops", "TensorEngine.Ops.Gelu": "ops", "TensorEngine.Ops.GeluTanh": "ops",
    "TensorEngine.Ops.Updates": "ops", "TensorEngine.Ops.Gates": "ops", "TensorEngine.Ops.ConvexRead": "ops",
    "TensorEngine.Ops.ShortConv": "ops",
}
BRIDGE_TEXT = {
    "rule": "claims -> rule (single-source; the rule computes from the claim)",
    "executor": "claims -> executor (the training code reads the claim)",
    "rule model": "Lean rule model (and theorems whose statements are about it) + differential test against `rules.py`",
    "ops": "executable ops + differential test against `torch_ops.py`",
    "certificate": "generated per-name certificate + test comparing it with the engine (Solver: exact; Coefficients: measured bound)",
    "one-sided": "would verify the engine, but concludes only an upper or lower bound",
    "conditional": "would verify the engine, but rests on hypotheses training breaks or a degenerate witness",
    "undeclared": "would verify the engine, but has no declared bounds",
    "TP": "TP comparison (`tp/compare.py`): validation tooling, not the engine",
    "serves demoted": "its proof serves only demoted engine roots (one-sided, conditional or undeclared)",
    "unresolved": "engine code reads it into a store the static reader loses: no credit, not a mention",
    "named": "engine code names it, computes nothing from it",
    "cited": "cited in `used_by` only (at best a numeric test)",
    "extra": "axiom-checked lemmas no claim uses, whose statements are not about the rule model",
    "research": "none (research)",
    "unreached": "none (no root uses it)",
}

# These are review decisions, not suppressions: flags remain visible with why no engine bridge should be invented.
INTENTIONAL_RULE_GAPS = {
    "depth_stack": ("a depth stack's start: its rules are the identity on its input (the state's start); what the stack "
                    "is read as and written into is `depth_read`'s and `depth_push`'s, which read the claims"),
    "scan": ("a prefix sum or product over a fixed count (a fixed linear map, singular values in [1/2, K]; factors "
             "bounded by O(1)): every exponent passes; growing counts are refused"),
    "spatial_pool": "a fixed-count reduction; its exponent rule is the identity",
    "spatial_transform": ("fixed padding, cropping, and nearest-neighbour replication; its exponent rule follows "
                          "directly from fixed-count coordinate selection and constants"),
    "unfold": "a fixed sliding-window gather; its exponent rule is the identity",
    "stop_gradient": "a structural gradient cut; its zero backward is definitional and needs no asymptotic claim",
    "stream": "a structural source annotation; it performs no exponent computation to justify",
    "step": ("a step leaf's value and change bounds are its range from the verified core (`core.step_leaf`, "
             "value_sound and change_sound in Proofs/Core/Step.lean), not a claim; their attainment is stated "
             "(`STEP_ATTAINMENT`)"),
    "zero": "an exact-zero tensor; every value, change and gradient is zero by definition, so there is no asymptotic claim",
    "Wrapper": "the forwarding base: it computes no exponent of its own",
    "Clipped": "forwards its inner's exponents; the clip is an O(1) rescale (stated, `UPDATE_CLIPPING`)",
    "AdEMAMix": ("forwards its inner Adam step's exponents; the slow EMA's share is one "
                 "combined numerator for `step_bound`; its SDE response claims are named for the duration rule, which computes "
                 "nothing from them"),
    "Corrected": "forwards its inner's exponents; the prefilter's taps are O(1) (stated, `MARS_APPROXIMATE`)",
    "Relative": "the inner's exponents shifted by the weight scale over the update's (a ratio of two derived scales); "
                "its trust-ratio norm identity is not yet proved in Lean",
    "PostSecondMoment": "its degree-0 bound |u| <= sqrt(V / (1 - beta)) is not yet proved in Lean",
    "SignOrthogonal": "Orthogonal's exponents on a unit-entry Sign(M); its rank is the gradient's reading, its term-count premise stated (`SIGN_TERM_COUNT`)",
}

PREFIX_MARK = "…"            # ends a Stated name read from an f-string's literal prefix (`_literal_names`)


# functions building a `Stated` named `<family> at <op>`: site -> the family's argument; a call is read as that `Stated`
# at its caller, the factory's own computed name as its callers'
STATED_FACTORIES = {"assumptions.per_op": 0}

# Audited dispositions keyed by assumption name; tests require complete coverage.
ASSUMPTION_DISPOSITIONS = {
    "init sum separation": "conditional lower bound — negative correlation can approach minus one at init",
    "signed sum separation": "conditional lower bound — negative correlation can approach minus one",
    "independent drawn action": "conditional init law — a shared draw can correlate with its operand",
    "monomial domain": "conditional domain restriction — positive RMS and no zeros in denominators",
    "monomial moments": "conditional upper bound — normalised powers can have unbounded moments",
    "monomial integrability": "conditional finiteness — nonzero denominators alone do not ensure a finite RMS",
    "monomial small ball": "conditional attainment — positive marginal mass need not overlap",
    "monomial scales": "conditional input scales — fixed powers require two-sided input bounds",
    "row quotient moments": "conditional row law — the normalised row energy has bounded second moment",
    "independent product factors": "conditional init law — stated unless the core separates the random sources",
    "conditional projection moments": "conditional init law — row concentration and Gaussian limits require the "
                                      "stated independence, symmetry and moment bounds, not growth alone",
    "orthogonal addends": "conditional init law — stated unless the core shows a vanishing cross moment",
    "exp change moments": "conditional moment bounds — neither the changed input's tails nor kurtosis follows from init",
    "nonzero norm rows": "conditional domain restriction — without a floor the row statistic must be positive",
    "balanced row energy": "conditional attainment — a thresholded row has zero RMS, not unit RMS",
    "route flip jump bounds": "conditional jump scale on flips — the margin law controls frequency, not jump size",
    "a shared input's Gram across positions": "conditional modelling assumption — averages meeting across positions through one input are read coherent while that input's Gram is Theta(1) in mean square; the rank bound it rests on is proved (claims.DELTA_RULE_SHARED_PROJECTION), its size is a data-law statistic",
    "position Gram at its mean": "conditional modelling assumption, not proved: a cross-position kernel reads the expected Gram; at joint Gaussian entries its relative variance is (1 + rho^2)/n, shared latent scales and lookup collisions need not obey it",
    "row energy at its mean": "conditional modelling assumption, not proved: a nonlinear read without a finite radial integral takes the row energy at its mean; relative variance (kurtosis - 1)/n for independent entries",
    "ademamix slow clock": "conditional transfer regime — the slow EMA runs on the first-moment clock; the paper's mixed fast/slow memory is not a memory class",
    "block_moments_comparable": "conditional modelling assumption, not proved: a row-normalised orthogonal step keeps comparable singular values (exact for an exact polar factor)",
    "entry_moments_spread": "conditional modelling assumption, not proved: an entrywise-normalised flat update stays flat; checked by width conformance",
    "entry_reweight_aligned": "conditional modelling assumption, not proved: an entrywise reweighting of an aligned step stays aligned on its own input",
    "erasure within its contraction": "conditional modelling assumption — an erasing delta rule's beta ||k||^2 = O(1) is read within claims.DELTA_RULE_CONTRACTION's [0, 2]; derived for a unit-L2 key and a write strength within [0, 2] (or none), stated elsewhere",
    "factored second moment tracks g^2": "conditional modelling assumption — exact on a rank-one gradient (tested); the many-use reading is a heuristic",
    "first return is the loss": "modelling statement about the user's module, not derivable from the graph: of several returned tensors only the first is differentiated",
    "gradient-cut parameter": "exact-arithmetic fact — every gradient path from the loss is cut or passes a use or tensor the loss is invariant to (`onset.gradient_free`), so the gradient is zero up to a float residue no step reads (the parameter is not stepped); one cut by the graph's structure alone (`onset.gradient_cut`) states nothing",
    "mars approximate correction":"conditional modelling assumption — the approximate form's gain is the invariant; the exact form and global clip are not executed",
    "filter reading": "filter orders and signs certified at the rendered group's base betas",
    "moving-beta step bound": "conditional modelling assumption: a step sized by a running second moment stays O(1) as b2 "
                              "moves; decided at the use (adam_clock_bound) for Adam's step on one clock from base "
                              "betas 0 <= b1 < b2 < 1 and eps > 0 given to schedule(betas=, eps=); past it "
                              "unbounded in the worst case at b1^2 >= b2",
    "input-independent cotangents": "conditional modelling assumption, not proved — a read's output cotangents are "
                                    "independent of its inputs at the first step, as the Gaussian sign response "
                                    "(`effective_positions.SIGN_LAW`) reads them",
    "uncorrelated inputs": "conditional modelling assumption, not proved — a read's uses' inputs are uncorrelated with "
                           "equal variance (input Gram the identity), so P_eff counts its uses; repeated ids, a shared "
                           "mean or mixing across positions break it",
    "normalised mixture read": "conditional modelling assumption, not proved — a softmax mixture's query read by one "
                               "normaliser above its eps, in the conditional Gaussian sign model (`effective_positions"
                               ".mixture`), brackets its P_eff in [1, U (S - 1)]; tied queries, several readers or its "
                               "own row have no law",
    "isotropic action cotangents": "conditional modelling assumption, not proved — the cotangent projected on a "
                                   "mixture's action range is angularly isotropic given the action, giving the "
                                   "bracket's P_eff <= U (S - 1) end; a cotangent concentrated on weakly acting uses "
                                   "exceeds it",
    "P_eff undeclared":"input-law premise, stated — no P_eff is declared for a sign read (`finite_width.declare`), "
                        "so its step-one sign-coherence crossover is unlocated and the rows resting on its update "
                        "are undetermined",
    "representable second moment": "numerical premise, stated, neither checked nor derived — the executed (1 - b2) g^2 "
                                    "does not underflow at the rendered betas, eps and state dtype (Lean's reals do "
                                    "not underflow)",
    "bounded input range at " + PREFIX_MARK: ("structural at init, derived from the graph "
                                              "(`primitives.base.entry_tail`): "
                                              "an on-range activation's input lies a.s. in an O(1) range; its "
                                              "persistence through training is stated (caps aside), M not derived "
                                              "by the derivation (the Lipschitz certificate reports it, "
                                              "`lipschitz.certify`; its claims and AbsInt's act_range are proved "
                                              "under it)"),
    "positive input floor at " + PREFIX_MARK: ("structural, derived from the graph (`primitives.base.entry_floor`): a "
                                               "floored activation's input is a.s. at least a positive constant m, m "
                                               "not derived (its claims are proved on [m, inf))"),
    "nonpositive input at " + PREFIX_MARK: ("structural at every step, derived from the graph "
                                            "(`primitives.base.entry_ceiling`, in Python, not Lean): an on-range "
                                            "activation's input is a.s. <= 0; its claims are proved on (-inf, 0] "
                                            "(change and gradient as upper bounds only)"),
    "sub-Gaussian input at " + PREFIX_MARK: ("conditional modelling assumption, its consequences proved given it: "
                                             "per-entry MGF bounds at fixed lambda, change kurtosis and gradient "
                                             "independence; the sub-Gaussian law is derived in Python, not Lean; "
                                             "typical values reach the expectation only past width ~e^(2v)"),
    "bounded data entries at " + PREFIX_MARK: ("data assumption, not derivable from the graph: a dense input's "
                                                    "entries are bounded, |x| <= O(1); stated only where an "
                                                    "on-range activation's input premise rests on it"),
    "prefix-product rows at the first factor's scale": ("approximation, not proved: a fixed-count prefix product's "
                                                         "later rows read at row 0's scale (exact for Theta(1) "
                                                         "factors, an upper bound for shrinking ones)"),
    "product change moments": "conditional modelling assumption, not proved: a product's change terms have ms "
                              "within constant factors of the factors' (no magnitude conspiracy)",
    "degenerate eigenbasis": "conditional modelling assumption — eigh's basis choice within a degenerate eigenspace re-mixes a per-coordinate normalisation by O(1); the mechanism is tested on an exact basis rotation",
    "dropout read in eval mode": ("conditional modelling assumption, not proved — a read through a dropout map reads "
                                  "the eval-mode network; a training step's fresh mask zeroes the dropped entries' "
                                  "gradients"),
    "Gaussian init draws": ("conditional modelling assumption, not proved — the init program and the tall backward "
                            "band require i.i.d. Gaussian draws; uniform and orthogonal init are unproved extensions"),
    "matrix fan leading sizes": ("conditional shape assumption — each matrix extent has the declared leading size "
                                 "on each growth ray; a rounded reference need not be that leading constant"),
    "grown regroup cells divide": ("conditional modelling assumption, not proved — a growing dim a feature regroup "
                                   "merges or splits has, at every shape, an extent the traced builds' cells divide"),
    "reader touches a shown slot": ("conditional modelling assumption, not proved — a read certain through a masked "
                                    "score rests on its reader touching, in each row, a slot the mask shows"),
    "input extents at least one": ("conditional modelling assumption, not proved — an input whose position count is "
                                   "not derived has at least one position (from `index_maps.certified_from` on)"),
    "shared damping tracks the smallest quantity": "conditional modelling assumption — one group eps serves quantities of different scales (a post-moment's and its inner's, a graft's parts') and tracks the smallest (min envelope, on the width and the batch/duration sides); executed homogeneity checked",
    "relative step weight scale": "conditional modelling assumption, not proved: the weight keeps its init scale; zero-init and outgrowing weights are undetermined",
    "second-moment blocks are dense": "conditional modelling assumption, not proved: a block's gradient entries are comparable; lookups use per-index blocks (tested)",
    "sign_term_count": ("conditional modelling assumption with proved parts: the kernel lower bound and its k = 2 "
                        "spectrum (paper proofs, not formalised), Newton-Schulz's mode count numerical; the flat "
                        "window's width j* under geometric weights is undetermined"),
    "sign_rank_one_step": "exact case: the first step of a one-use run (or zero momentum) is rank one and aligned",
    "sign_shared_input": "open limitation, not proved: a shared input component acts coherently on the spread Sign step (relu deviates at step 4)",
    "uncertified input capture": "conditional modelling assumption, not proved: a step no certified capture describes (a graft's norm part, a manifold's retraction) captures a Theta(1) input share",
    "displacement read at the parameter's data": "conditional modelling assumption — a statistical displacement (set by the data a parameter sees) is read at its exposure; a geometric one fixed by the loss is not",
    "declared momentum filter": "conditional modelling assumption — a non-executed variant's first-moment filter is declared as its executed sibling's EMA(beta1), not checked against an execution",
    "update clipping changes no exponent": "conditional modelling assumption — the clip rescales by an O(1) factor; batch/duration responses are exact only where it does not bind",
    "positions confined to a span": "conditional modelling assumption (stated) — the rank and the gradient's rewriting over the producing matrix's columns are exact; reading those columns as the sign step's independent Gaussian positions is the declared P_eff's hypothesis",
    "common part along a position axis": "conditional modelling assumption, an upper bound on the gain (stated) — exact for identical copies; for a bounded copy sum the prefix's per-copy parts can make the sign step less coherent than read",
    "use-sum noncancellation": "checked at init on declared data and loss at the base build (`validate.use_sum_noncancellation`) — a parameter's gradient contributions within an example need not be positively aligned beyond independent sign-symmetric ones",
    "use-sum noncancellation beyond the sample": "conditional modelling assumption — a parameter's gradients can cancel across its uses as their count grows and in training",
    "joint context count": "conditional modelling assumption — along seq a use's declared P_eff is the joint Gram statistic of its inputs and cotangents; its cotangent mixes no positions (`context_count`)",
    "context count of a fresh tested use": "conditional modelling assumption — the declared count is a fresh tested use's; the in-batch signal self cross term 2 phi / B is not included",
    "context clocks not derived": "stated limit — the betas' clocks and weight decay along the context are not derived",
    "use effective positions": "conditional modelling assumption — a use's effective positions are the graph's declared P_eff where its position count is not derived (a pool's, a traced conv's)",
    "use positions": "conditional modelling assumption — a parameter's uses and the loss may sit at different position counts the lineage does not derive",
    "use trace rounding": ("conditional modelling approximation — a use trace within 2^-48 of its absolute trace "
                           "is read as a structural zero: the float-computed use structures' rounding is not told "
                           "from a variance that small"),
    "tangent step: undamped, unit norm, the transform's step size": "conditional modelling assumption — the tangent step is undamped by choice; its unit-norm entry scale needs the gradient's tangent part above the projection's rounding floor (modelled, not derived: a worst case on a sphere, eigh's unproven backward error on a Stiefel matrix) and its own dtype rounding",
    "input feature map": "conditional modelling assumption — a feature map of integer, per-sample scalar inputs and "
                         "fixed tables is read as O(1) entries when one draw's RMS ratio across builds reads as "
                         "exponent 0; its entry law is not derived",
    "per-layer buffers differ": "optimistic reading, stated — only where a user's `Assumptions.depth_tied` leaves "
                                "out writes differing only through a per-layer fixed buffer: read as a CLT sum "
                                "(sqrt L); by default they are read coherently (L), the bound, reported NotMaximal",
    "per-layer buffers coincide": ("optimistic reading, stated — writes differing only through per-layer buffers "
                                   "are read coherently (L), an upper bound; where a divisor or a nondegenerate / "
                                   "non-lazy row reads it as attained, it holds only if the buffers coincide"),
    "writes mean zero over depth": "optimistic reading, stated — a stream write's part not shown identical in every "
                                   "block or mean zero is read as a CLT sum (sqrt L); a mean kept across blocks adds "
                                   "coherently (L)",
    "shifted zero weights": "conservative reading — a shift added to attention weights that are zero at hidden keys "
                            "counts every key as visible: exact for a nonzero shift, an upper bound while a bias sits "
                            "at its zero init",
    "canonical built part": "conditional modelling assumption — the part of a change built through W^T is k W^T v and the rest is independent of W and mean zero, so the propagation split's two terms add exactly (`claims.steps.TRANSPOSE_REUSE_MIXED`); for any other built part it is an upper bound",
    "crossover probe": ("diagnostic convention, not proved — a crossover's direction and coefficient on a row are read "
                        "off the sweep probed by 1/1024 of the gap, taking the response monotone and linear between "
                        "the probes; it decides how gate 1a.1 compares a slope, not the exponent"),
    "crossover cycle rate": ("diagnostic convention, not proved — a raised probe on a gain-1 cycle records a row's "
                             "growth per hop as its coefficient; gate 1a.1 reads the row as a path mix, not by it"),
    "crossover path mix": ("gate modelling assumption, not proved — a tied or cyclic row's RMS^2 is read as a series in "
                           "the dropped-term ratio within its radius, to the order the widths identify; the path Gram "
                           "matrix is not derived"),
    "unit crossover constant": ("modelling premise, not proved — a floored divisor's crossover with undetermined "
                                "term constants is located with them at 1, and that location decides at which sizes "
                                "the coefficients its rows feed are emitted"),
    "diagnostic crossover constant": ("diagnostic convention, not proved — a crossover's terms with no fixed "
                                      "constants are read equal where their exponent readings are (counts at base, "
                                      "other arguments at 1); it locates where an exponent is measurable, not the "
                                      "exponent"),
    "diluted reads do not saturate": ("conditional modelling assumption, not proved — a sum read CLT only because an "
                                      "operand reads the shared source through a fixed number of growing sums takes "
                                      "the functions between those sums and the product as neither saturating nor "
                                      "cancelling (relative derivative O(1))"),
    "aligned head change":"conditional modelling assumption — the trained head-specific score change depends on the O(1) learning-rate constants",
    "loaded table entries": "conditional modelling assumption — a table loaded per scale from a module buffer is read "
                            "as Theta(1) when its RMS drifts by at most the builds' sampling noise (a slow drift of "
                            "a small table passes) and a running variance under an inverse square root as "
                            "nonnegative, held fixed between training steps (a moving buffer is never read as "
                            "fixed); three builds do not determine its entry law",
    "traced power laws along …": "conditional modelling assumption, checked not proved — every traced extent, scalar "
                                 "and RMS is one power law over three builds per width axis; a bend outside them is "
                                 "not seen",
    "structural depth …": "conditional modelling assumption — depth is read from one block repeated with identical "
                          "operations; a dependence on depth past the traced blocks is not seen",
    "first-step betas": "user input, stated — the betas the first steps were rendered at",
    "unit base ratios": "transfer policy, stated — executing the unit gauge as unit scaling fixes the k - 1 per-group "
                        "base ratios (lr proportional to the base gain a, eps to 1 / a): a choice of O(1) constants, "
                        "not derived",
    "head-averaged scores": "conditional modelling assumption: head scores, score changes and shares read as averages "
    "over a growing head count (shown on paper for canonical-rate SGD, not formalised); their maxima over heads grow "
    "polylogarithmically",
    "decay equilibrium": "conditional modelling assumption — the update's decay-weighted coherence K_a = Theta(1); "
    "proved for a one-pole linear step on an exactly scale-invariant weight (`claims.DECAY_TANGENT_MOMENTUM`, the "
    "linked special case), refuted for unbiased noise, sign and Adam updates (`claims.DECAY_COHERENCE_CERTIFICATE`, "
    "`claims.DECAY_ADAM_TANGENT_ORBIT`)",
    "decay equilibrium on a scale-invariant weight": "decided, never stated (`Rule.decided`) — derived where the graph "
    "decides it: an exact one-parameter gauge "
    "and a one-pole linear step at fixed beta (`claims.DECAY_TANGENT_MOMENTUM`)",
    "decay box": "proved bound, stated reading — the box itself is `claims.DECAY_BOX`; stated is what it caps (a "
    "step share below 1 under the horizon reading) and that past the remnant the radius carries lr's exponent only for "
    "a stationary gradient above eps",
    "decay edge at unit sizes": "modelling premise, not proved — ||W_0|| and U read equal in base units place the "
    "edge between the horizon and fixed-point readings, which picks the decay exponent",
    "decay fixed point": "user-declared premise (`DecayRun.coherent`), not proved — the learned part is a coherent "
    "mean step over the decay's memory, so the fixed-point reading holds its box",
    "decay horizon": "default reading, not proved — a group whose step share is below 1 keeps one horizon c = lr wd at "
    "every size when no run is declared; it holds no radius (the decay box)",
    "decay step stationarity": "conditional modelling assumption, not proved — a decayed weight's update size stays at "
    "its derived scale through training, and 0 < lr wd < 1",
    "first-step coherence ratios": "conditional modelling assumption, not proved: ratio-of-expectations closures and "
    "the matrix Daleckii-Krein step of the first-step diagnostics",
    "summed loss cotangents": "conditional modelling approximation, not proved — two loss inputs' cotangents "
    "meeting at a tensor add in mean square: targets independent across the losses, the overlap of their population "
    "parts negligible (exact only as the logits vanish; positive at O(1) logits)",
    "write/erasure path noncancellation": "conditional modelling assumption — the two gradient paths are bounded "
    "separately (dk^2 <= 2 (write^2 + erase^2)); their noncancellation is not derived",
    "loss reads every output entry": "diagnostic convention, not proved, documented in the liveness module docstring (`liveness.LOSS_READS_ALL`, not reported per result): the default roots (a loss ignoring an entry would make more entries dead); checked against autograd with random roots",
    "centred fixed-memory response law": ("conditional transfer regime — the readout's response and matching laws "
                                          "(grades p_a, p_b, its filter's gain and squared-weight ratio) are "
                                          "stated, not proved, and conditional on nonzero response and covariance "
                                          "asymptotics homogeneity does not give; "
                                          "`claims.SDE_FIXED_MEAN_RESPONSE`, "
                                          "`claims.SDE_FIXED_INTEGRATED_COVARIANCE` and `claims.SDE_FIXED_MATCHING` "
                                          "prove only their exponent arithmetic"),
    "centred response with nonzero susceptibility": ("conditional transfer regime — the transform's stationary response "
                                                     "must react linearly, with positive susceptibility, to a weak force; "
                                                     "centring does not give it"),
    "fast-state diffusion limit": ("conditional transfer regime — a readout of a filter faster than the run converges "
                                   "jointly with the parameters to a diffusion with a corrector drift; proved on paper "
                                   "in subclasses only (a < 1/4; an unverified derivation covers every a < 1); "
                                   "refused where a run-clock tail carries the filter's DC gain"),
    "nondegenerate Gaussian innovations": ("conditional modelling assumption — iid Gaussian innovations with "
                                           "lambda_min(Sigma) > 0 and a Lipschitz mean gradient, read by the "
                                           "fixed-memory readout certificate"),
    "sign susceptibility closed form": ("partly proved: `claims.SIGN_RESPONSE` proves only d/df [2 Phi(f/s) - 1] = "
                                        "sqrt(2/pi)/s at 0; E sign(mu + R) = 2 Phi(mu/s) - 1 and the diagonal "
                                        "Jacobian are stated, not formalised"),
    "norm-gradient susceptibility": ("derived on paper, unreviewed; for the "
                                     "exact polar factor a further unverified paper derivation; not formalised"),
    "Mehler covariance sandwich": ("derived on paper, unreviewed, the sign's arcsine covariance included; not "
                                   "formalised"),
    "nonzero long-run covariance": ("conditional transfer regime — a fixed readout filter with a negative tap at the "
                                    "executed betas (MARS-Lion's), or taps unchecked for want of them, loses Mehler's "
                                    "lower bound, so its long-run covariance is stated nonzero"),
    "sign monotone": ("proved on paper (an l1-norm subgradient), not formalised; read as data by the fixed-memory "
                      "certificate"),
    "unit lines monotone": ("proved on paper (the gradient of a convex smoothing of the line norms), not formalised; "
                            "read as data by the fixed-memory certificate"),
    "coupled L2 force balance": "conditional modelling assumption, not proved: gradient-coupled L2 balances the mean force at the init parameter scale, assumed independent of batch and duration (slow and hybrid memory)",
    "beta clock kept": ("transfer convention — each 1 - beta moves by its declared clock factor, -log beta within "
                        "1/beta of it (claim sde_beta_clock); neither it nor beta^f is proved optimal"),
    "co-scaled eps": ("transfer convention — eps scales as the damped quantities it is added to, at their gradient "
                      "degree (the smallest scale where it serves several); a gradient rescaling keeps the step "
                      "exactly where the transform is covariant (the step's grade records; Adam: claim "
                      "adam_sde_scale_invariance); along batch and duration it rests on the schedule's stated "
                      "response premises; noise-dominated on a fixed problem it keeps eps relative to them along "
                      "duration under the stated assumption that their path averages over the run carry no D power "
                      "beyond their filter clocks'; not proved a final-loss optimum"),
    "dominant eps": ("conditional transfer regime — declared by the user, not checked: eps dominates its damped "
                     "quantities over the whole range (binding where they are largest); a derived lr fixes only lr "
                     "times eps to the power it enters the step at (read off the records)"),
    "declared transform response": "conditional transfer regime — the transform's linear susceptibility and covariance response are declared, not derived",
    "hybrid two-moment limit": "conditional transfer regime — hybrid memory requires a joint limit of the fixed first-moment filter and the B/D second-moment clock",
    "fixed-memory stationary response": "conditional transfer regime — fixed-memory factors require a stationary averaged response and integrated covariance",
    "feature-reduction trained-change coherence": (
        "conditional modelling assumption, not proved: trained changes add fully coherently (count); "
        "init coherence is not derived: a sum whose entries share a source or may share a mean reads coherent, "
        "an upper bound stated as the feature-reduction init mean"),
    "feature-reduction init mean": (
        "conditional modelling assumption, not derived: the coherent init reading is a Cauchy-Schwarz upper bound; "
        "attainment requires the coordinate mean's RMS comparable to an entry's RMS; neither a shared source nor "
        "absence of odd sign parity establishes it (EQUICORRELATED_SUM proves only the consequence given the "
        "covariance reading)"),
    "undecided init sums": (
        "conditional modelling assumption, not proved — a growing sum no record and no parameter law decides "
        "(`provenance.undecided_sums`, a Python decision not yet in the verified core) is read coherent, the "
        "Cauchy-Schwarz upper bound on its size; a supplied CLT reading of it is refused (`solve._check_undecided`). "
        "Attained only while its terms share a mean of their own size, which nothing checks"),
    "position-reduction initialization independence and trained-change coherence":
        "conditional modelling assumption, not proved, a model gap: `claims.EQUICORRELATED_SUM` holds for every c and the premise picks it (zero-mean initial positions c = 0, aligned trained changes c = v); zero-mean initial positions use a square-root count (the rest are read coherent, `provenance.position_mean`: exact for a mean of sign-symmetric data, an upper bound otherwise; that branch has no Lean soundness obligation) and aligned trained changes use the full count",
    "value-change coherence": "conditional modelling assumption, not proved: a typical reading of an averaged value change; the Lean delta_attend_sound checks the rule given the reading as a hypothesis (the value term at a value-change gain), and a position-shared value change breaks the reading",
    "first-moment forgetting condition": "conditional regime-change assumption — enough post-transition relaxation is required to erase the old first moment",
    "activation change in range": (
        "conditional modelling assumption — the in-range share `claims.ACT_SATURATING_CHANGE` reads is not derived"
    ),
    "relu change unmasked": (
        "conditional modelling assumption — the symmetry or active mass `claims.ACT_RELU_CHANGE` reads is not derived"
    ),
    "rare threshold straddles": (
        "conditional numerical regime — `claims.ACT_SOFTPLUS_LIPSCHITZ` bounds ms(Delta) by 2 c^2 ms(d) plus "
        "2 tau^2 times the straddling fraction, and the Lean delta link reads it with that fraction O(E ms(d)) in "
        "expectation; for an unbounded (Gaussian) input entries straddle with positive probability at every N, so it "
        "fails for delta < 0, dropping a ~tau^2 p_X(20) E|d| floor"
    ),
    "LayerNorm uncorrelated coordinates": "conditional modelling assumption: LayerNorm's centring correction assumes a zero off-diagonal sum sum_{i != j} E[x_i x_j]; moment propagation remains open (P0.10.1); the backward's centring term for an uncorrelated cotangent is layer_norm_backward_lower_init",
    "random backward independence": ("conditional modelling assumption at init — the CLT size of W0^T g needs the "
        "backward signal's dependence on W0 neither to cancel it nor to exceed it by more than a constant. Lean "
        "bounds each vector of a program whose forward uses of W0 precede its transposed ones (never across steps, nor "
        "with a tied embedding or checkpointing), with probability >= 1 - delta, only at d_w >= 64 ln 9 (1 + rho) cap / "
        "eps^2 or more (`TransposeBounds`), no realistic width, which does not discharge it"),
    "summed backward noncancellation": ("conditional modelling assumption, not proved — the Z-dot parts of the W0^T g "
        "vectors a stored gradient sums (batch, positions, shared and depth-tied uses) neither cancel the summed CLT "
        "parts nor add coherently past a constant; stated with every random backward reading it sums (the sum "
        "lemma is open)"),
    "trained random backward independence": ("conditional modelling assumption, refuted in general — past the query "
        "budget at fan_out / fan_in >= 1 gradient descent can drive W0^T g to s_min^2 ~ d^-2 or into W0^T's kernel "
        "(shown on paper, not in Lean); natural training stayed within [0.58, 3.6]; stated where `backward_scale` "
        "does not certify the use"),
    "product scale coefficient": ("conditional modelling assumption, refuted as stated — the Gaussian band "
        "(`claims.TALL_BACKWARD_SCALE`, in Lean) and query-budget result (on paper) certify the product scale, not its "
        "coefficient 1 (natural training measures 0.58 to 3.6)"),
    "gaussian backward law": "conditional modelling assumption, not proved — a formed gradient read as a Gaussian law in a step constant (`step_constants.gaussian_read`); the claims give its second moment only",
    "target mean independence": ("conditional modelling assumption, refuted at random logits — the loss gradient's "
                                 "target mean follows each use's input, read independent where its coherent part is "
                                 "not derived; a coupled gradient refuses above its Cauchy-Schwarz bound "
                                 "(`step_constants.coupled_population`)"),
    "target mean coherence": ("conditional modelling assumption, measured — Stein's lemma and Wick moments over "
                              "Gaussian maps, the softmax Jacobian's mean at its init average "
                              "(`step_constants.Population`)"),
    "backward CLT constant": ("conditional modelling assumption, refuted in general — a step constant reads W0^T g's "
                              "mean square as exactly k^2 sigma^2 fan-out ms(g) (`Linear.first_step`); measured, "
                              "not proved: the ordered tanh head exceeds it and the identity head's width limit is "
                              "1 + rho"),
    "representative selection": ("conditional modelling assumption — a selection's kept entries read at the whole "
                                 "input's scale [x]; Lean proves only m ms(out) = sum_j c_j x_j^2 (claims.SELECT_FORWARD)"),
    "repeated selection": ("conditional modelling assumption — a selection that may take an entry twice accumulates "
                           "its copies' gradients: the injective scatter's exponent is an upper bound (Cauchy-Schwarz "
                           "over the table's fixed multiplicity), read as attained (the copies do not cancel)"),
    "injective selection": ("decided from the op's fixed table (`defn.structure.repeats_positions`) — the "
                            "injectivity hypothesis of reshape_backward_scatter and select_backward_scatter's exact "
                            "case; a repeating table is read under repeated selection"),
    "propagation split's draw law": ("conditional modelling assumption — propagation_split proves its "
                                     "operator-norm tail and CLT term for i.i.d. Gaussian init entries; a uniform or "
                                     "orthogonal init is an unproved extension (restated by `init_law`)"),
    "activation gradient independence": ("conditional modelling assumption, not proved — the G, X independence "
                                         "hypothesis of the activation backward lower bounds; a real backward pass "
                                         "computes G through the forward"),
    "uncorrelated copy gradients": ("conditional modelling assumption — a copy sum read CLT needs pairwise "
                                    "uncorrelated copies; read where a random weight or data separates them and "
                                    "a readout reads them (`provenance.copy_sums`); identical copies are derived "
                                    "coherent"),
    "update-input alignment": ("conditional modelling assumption — the muP LLN reading (recipe step 3): an aligned "
                               "update acts on its tested input with gain fan_in; Lean proves the exact rank-one "
                               "action and, under a tight nonzero alignment law, the readout exponent 1/2"),
    "activation alignment": ("conditional modelling assumption, not proved — a growing sum of activation changes is "
                             "read at the declared `Assumptions.activation_alignment`; aligned (LLN, the default) is "
                             "an upper bound, independent (CLT) a typical reading that understates aligned changes"),
    "backward alignment": "conditional modelling assumption — a grown part's output side need not be aligned with the current backward signal; Lean proves only the exact rank-one identity",
    "attainment step undetermined": ("conditional modelling assumption — onset reads the training-scale alignment "
                                     "as built by the first update; the step it is built by is not derived and "
                                     "can grow with the width (fuzz 25 / 34, experiments/onset_attainment.py)"),
    "attainment unknown: recurrence refused": ("conditional modelling assumption — onset's recurrence refuses a "
                                               "state, so no order's attainment step is derived"),
    "attained step magnitude": ("conditional modelling assumption — damping claims are upper bounds; step-1 "
                                "attainment at init is proved for a norm gain (a batch: under an "
                                "aggregated-cotangent condition), trained attainment is not derived"),
    "exact cancellation": "conditional numerical regime, not proved: the Lean statements are over ℝ; executed in floats a cancelled gradient is a rounding residue (tests/test_exact_arithmetic.py)",
    "Gaussian gate seeds": "distributional hypothesis of gate 1a.1's level (RMS^power is not Gaussian): the claims prove the rejection's form from that law, given its computed bounds (exact annihilator, interval T², polar_support's branch and bound, certified quantiles: Python only)",
    "Gaussian drift seeds": "distributional hypothesis of gate 2.1's level (losses are not Gaussian): the claims prove the bounds' form from that law, given the t / sign interval cuts and certified quantiles (Python only)",
    "loss-invariant parameter": "conditional numerical regime, not proved: the loss's invariance (`onset.invariant_params`) is exact over ℝ, a normaliser's up to its eps; executed, the gradient is a rounding residue (checked against autograd in tests/test_liveness.py, tests/test_nondegeneracy.py)",
    "exact zero products": "conditional numerical regime, not proved: the Lean statements are over ℝ; an exact zero product stays 0 in floats only while values are finite and no eps vanishes in the state dtype (tests/test_exact_arithmetic.py)",
    "bitwise copies": "conditional numerical regime, not proved: the Lean statements are over ℝ; copies stay bitwise identical only under copy-alike arithmetic (tests/test_exact_arithmetic.py)",
    "uniform rounding position": "conditional numerical model, not proved: seed laws `seeded.reordered_sum_seed`, `seeded.stochastic_rounding_seed`; checked against executed rounding in tests/test_seeded.py",
    "pair saddle": "conditional modelling assumption — the pair's structure is checked from the graph (`seeded.pair_path`); the mode Hessian's constants are task statistics",
    "path curvature": "conditional modelling assumption, not proved: a curved path op's Jacobian moves by at most its input's relative change (`seeded.blocks`); checked against an executed tanh pair in tests/test_seeded.py",
    "Gaussian gradient entries": "conditional statistical model, not proved: `compounding.ratchet_drift` / `compounding.flushed_fraction`; checked against torch on Gaussian gradients in tests/test_compounding_bias.py",
    "mean-field ratchet": "approximation, no error bound: `compounding.ratchet_path`; matched executed bf16 Adam within 2% in tests/test_compounding_bias.py",
    "Gaussian weight entries at init scale": "conditional statistical model, not proved: `compounding.update_bias` and the update condition of `compounding.exponents`; checked against torch Adam's first bf16 step in tests/test_compounding_bias.py",
    "structured step": "conditional regime assumption: a steady step rounds the same way every step (`compounding.update_bias`, `compounding.constant_level` with decay = gain = 1); noisy steps go through `compounding.rounded_mean`",
    "mean-field sum": "approximation, no error bound: `compounding.accumulation_path`; matched bf16 .grad accumulation within 1% in tests/test_compounding_bias.py",
    "aligned routed product": ("conditional modelling approximation — the weights' and values' changes' product over "
                               "the members is summed aligned, an upper bound; their cross-correlation is not "
                               "derived (its c is fitted, pending derivation)"),
    "aligned members": "conditional modelling assumption — the members' or routed blocks' update directions depend on training data and state; `claims.SPARSE_ALIGNED_SUM`'s regime, carried by the parameters upstream (`provenance.backward_regimes`)",
    "per-block grown action": (
        "conditional modelling assumption — a grown part's top singular directions need not spread over its row "
        "blocks; read by `defn.matrix.routed_grown`, carried by the parameters upstream "
        "(`provenance.backward_regimes`)"),
    "balanced exposure": "conditional modelling assumption — token-to-expert traffic need not be balanced for an arbitrary router",
    "limiting member tail": ("conditional modelling assumption — the Chernoff and union bound on the least member's "
                             "count over the run's steps is standard over balanced exposure; delta and eta are "
                             "stated, not derived (`route.SelectionTail`)"),
    "exposed gradient in the rule's units": ("conditional modelling assumption — a routed parameter's selected terms "
                                              "sum independently in its static gradient, so a schedule read at its own "
                                              "data converts by sqrt(E); a sum coherent along E is refused"),
    "routed member selected every step": "conditional modelling assumption — balanced exposure gives the selection probability 1 - (1 - k / N)^P; the crossover reads that law's slope",
    "dense rank-one factor": "conditional modelling assumption — a sparse factor along the last-normalised side or a masked row of the other dilutes the balanced rank-one step by sqrt(n_b / n) or sqrt(kept / m)",
    "balanced_position_sum": "conditional modelling assumption — the balanced step's action on a past input is read with the sign step's exponents (its self term exact, its incoherent part's size a model); measured on a readout and a hidden matrix",
    "built shares bounded": (
        "conditional modelling assumption — a built share read at an upper bound (a stream's pre-fixed point, a "
        "ratio past the scale cap, the change itself, the whole change built where its evaluation does not settle or "
        "outgrows the scale cap, or unsettled shares read jointly at an iterate implying at most itself): stable "
        "since every size is monotone in a share, its maximality not checked"),
    "built gradients are first order": "generic-operating-point assumption; structurally vanishing primitive paths are undetermined",
    "momentum numerator noncancellation": "conditional modelling assumption — filtered gradients can cancel across steps",
    "bounded radial share": "checked at init on the sampled statistics of the base build (`validate.bounded_radial_share`) — what follows a norm may read only its output's magnitude",
    "bounded radial share beyond the sample": ("conditional modelling assumption — the radial component depends on "
                                               "the current input and update, along the scaling axes and in "
                                               "training; at init, ordered consumers, an unverified bound caps it in "
                                               "the width limit by 1 - prod_w (1 + rho_w)^-1, and it can be Theta(1) "
                                               "(measured); Lean has only the algebraic core"),
    "bounded centred share": "conditional modelling assumption — a centred norm's backward annihilates the constant direction and shrinks the output's to its eps scale (layer_norm_backward); the cotangent's share there depends on the consumers and the current input, at init it is ~2/n for a pairwise uncorrelated cotangent (layer_norm_backward_lower_init)",
    "crossed-fan inits held": "decided, never stated (`Derivation.decided`) — bounded: a held crossed-fan init is an `assumptions.NotMaximal` below its joint stable bound (`solve._crossed_init_held`), failed where not below it",
    "tied update read whole": "decided, never stated (`Derivation.decided`) — bounded: an exact copy tie (`copies.ties`, decided in the verified core) has an update identical across copies (proved under the core's trusted hypotheses); the copy pass reads that zero difference at the whole update, an `assumptions.NotMaximal` upper bound (`solve._tied_updates`); its pairing with an operand's copy deviation is not formalised",
    "activation zeros in range": "conditional modelling assumption — the core certifies an activation program's zero set on inputs in [-8, 8] (`vanish.zero_set`; vanish_none / vanish_simple proved over the program's real semantics, the program the executed function by test, tests/test_gauss_quad.py); a zero or a decay toward 0 beyond 8 is not checked, its small-ball mass assumed negligible",
    "grown update operator": "decided, never stated (`Derivation.decided`) — derived where a grown map's tested gain reaches the Frobenius ceiling (claims.NORMALIZED_UPDATE_OPERATOR) or its transform's history-wide operator bound is within it, failed where its gain is below the floor; otherwise stated per structure (the grown update operator: sign, independent, fractional coherence readings)",
    "expert contrast": "decided, never stated (`Derivation.decided`) — derived: the flip term's lower side, which `claims.route_flips.ROUTE_FLIP` (`Claim.unattained`) never reads",
    "gradient-linear step onset": "decided, never stated (`Derivation.decided`) — each step's shortfall below a peak-sized step's update, exact at step 1 and bounded by the smaller bracket of onset's recurrence after (`solve._peak_onset`): derived where none, bounded otherwise (a refused or cut recurrence leaves the derivation unsettled)",
    "route margin exponent": "decided, never stated (`Derivation.decided`) — proved: beta = 1 at a fresh Gaussian read of the ranking (RouteFlips.Gaussian, Exposure.neg_fresh), decided by `defn.selection.fresh_decided`",
    "selection exposure at init": "decided, never stated (`Derivation.decided`) — proved: each member's chance k / N at a fresh Gaussian read (RouteFlips.Exposure.linear_rate); its concentration stays `balanced exposure`",
    "route crossing": "decided, never stated (`Derivation.decided`) — derived: the flip term's lower side, which `claims.route_flips.ROUTE_FLIP` (`Claim.unattained`) never reads",
    "contracted concat axis": "conditional modelling assumption — stated at any gradient scale, on the parameters upstream of a feature concat a reader does not contract along its joined axis (`contractions.contracts_joined_axis`, from `Primitive.axis_links`): its parts' slices then follow the downstream rows' gradients (tests/test_rule_findings.py section 7)",
    "input-proportional consumer update": "conditional modelling assumption — holds for SGD / Muon consumers, a column-normalised (Adam, sign, Lion) one violates it; decided where `solve._concat_built` derives the slices the readers build (a reading above them reported `assumptions.NotMaximal`); stated otherwise (tests/test_rule_findings.py section 7)",
    "bounded sinkhorn logits": "conditional modelling assumption — bounded logits are a numerical regime, not a consequence of the graph",
    "clip_as_multiplier": "conditional modelling assumption — clipping is linear only while its data-dependent factor is treated as fixed; held by `score_clip.ScoreClip.assumes`, reported with every graph using it",
    "copy deviation": "conditional modelling assumption — the deviation from copies is read to first order, with copy axes matched by name",
    "centered changes built through the transpose": (
        "conservative reading — a copy deviation's centered change read at the whole change built (the "
        "operator-norm bound): sound since every size is monotone in a share, over-stated where the centered change is "
        "independent of the weight"),
    "coefficient-gradient independence": "conditional modelling assumption — learned mixing coefficients can correlate with their gradients; the regime of `claims.COEFFICIENT_GRADIENT` and of attend's probabilities', the route's score and a depth read's weight gradients, carried by the parameters upstream (`provenance.backward_regimes`)",
    "conditionally Gaussian update coherence": "conditional modelling assumption — covariance predicts a normalised update response only under the stated conditional input law",
    "coupled rules sampled": (
        "conditional modelling assumption — a coupled rule is read off sampled rays by finite differences where no "
        "certified atlas covers its axes, or summed from its axis groups' rules, and checked at sampled rays' "
        "certificates only, not on the whole cone"),
    "damping_above_roundoff": "conditional modelling assumption — floating-point roundoff and damping are executor choices; its width crossover is reported undetermined",
    "eigenbasis_diagonal_gradient": "conditional modelling assumption, a model gap — the executed statistics are beta2-EMAs refreshed every k steps while the Lean claims use the current gradient's Grams; whether the gradient is diagonal in their eigenbases to within eps depends on data and batch (the stale-basis step-two algebra is exact, tested)",
    "stable_eigenbases": "conditional modelling assumption with a known counterexample — `claims.ROTATED_DAMPING` bounds SOAP's step before its first refresh and, at beta1 = 0, across refreshes (proved); with beta1 > 0 an eigenvalue crossing at a refresh leaves it unbounded (executed witness, tests/test_claims_calculus.py)",
    "depth coherence policy": ("conditional modelling assumption — the init-map prefix bound (HDEPTH) is proved "
                               "for any Adam history only for the gain-free pre-norm ReLU MLP at alpha = 1/2 with "
                               "jointly iid Gaussian init independent of the input, HORTH derived too "
                               "(`claims.PRENORM_ADAM_TRAINED_ALPHA_HALF_GAUSS`, constant not quantitative), and "
                               "otherwise only under a last-matrix sign symmetry that gradient histories break; "
                               "`claims.PRENORM_TRANSFORMER_ALPHA_HALF_REDUCTION` bounds the stream by it only with "
                               "bounded own-channel sums and an O(1/L) remainder, which fails under the engine's "
                               "alpha = 1/2 weight decay"),
    "trained depth coherence": "property of the trained run — the horizon writes' Gram ratio bounded below in L; "
                               "init, graph and optimizer do not determine it",
    "asserted depth coherence": "user assertion — the blocks' changes add over depth as the user's stated beta reads "
                                "them, outside the coherent sum's proven bound",
    "built read coherence": "conditional modelling assumption — a zero-gated read's built part adds over depth as "
                            "the trained reads do, at init too (backward alignment, not proved)",
    "random reader before a zero gate": "not derived, stated where it applies — a read past a random parameter "
                                        "keeps the CLT sqrt L at init; eps sized there may read up to L^-1/2 low",
    "earliest-layer reading": "conditional modelling assumption — a stream block's layers between its earliest and "
                              "representative read between those two readings (each monotone in the blocks so far, "
                              "a coherent sum over the layers within a log)",
    "random depth query": "not derived, stated where it applies — a random depth query's read is taken at the state over "
                          "n by the operator-norm bound, which needs near-orthogonal entries, n of the order of the "
                          "width at most",
    "effective memory": "conditional modelling assumption — the scan's memory length depends on its gates and input sequence",
    "independent contraction rows": "conditional modelling assumption — a contraction's gradient rows without softmax row moments are treated as independent across positions; not derived",
    "independent data coordinates": "data assumption — distinct graph inputs, and distinct coordinates of one, are read as independent operands, and dense data as sign-symmetric (an odd map of it keeps mean zero); a property of the data law",
    "correlated operands do not cancel": "conditional modelling assumption — ops reading operands that share a source as independent keep the exponents of a non-cancelling sum or product; their constants reject (an init moment of a scalar function of one tensor is computed under the activations' Gaussian law) and averages over a growing count are read coherent",
    "uncancelled entrywise paths": "conditional modelling assumption — entrywise paths of one tensor that meet again and that no primitive's exact expansion resolves are read at their max, an upper bound where they cancel",
    "sum term moments": "conditional modelling assumption — the per-term part of every counted premise, stated at every count: product moments within constants of the factors' (and, attained, no cancellation); independence gives it with constant 1",
    "coherent averages": "conditional modelling assumption — an average over a growing count whose operands meet at init is read as its Cauchy-Schwarz (coherent) bound, attained while their cross moment is Theta(1); the cross moment's size is not derived and its constants refuse",
    "pretrained weights as sources": "conditional modelling assumption — a pretrained weight's grown part is read as adding no correlation with the operands it is combined with; the engine's pretrained model fixes only its size and alignment",
    "own-row readout": "approximation, leading order in the width limit — the input's coefficient on the own rows is read as deterministic and the rest as independent of the row (a norm's spread and LayerNorm's centring are O(1/n)); given that, the mean square is `claims.LINEAR_INIT_COHERENT`'s exact identity",
    "Gaussian scalar-map sources": "conditional modelling assumption — a scalar map's source is read as Gaussian per entry with one variance at every position (its width limit) and jointly Gaussian across positions, which a lookup's rows are not",
    "operands read given their shared input": "conditional modelling assumption — a contraction's or an attention's operands are read given the fixed-size input both read through its norm; the marginal moments' spread through that norm is not derived",
    "operand coordinates uncorrelated": "conditional modelling assumption — an operand's coordinates along a fixed contracted dim are read as uncorrelated where lineage repeats a source (a rotation keeps them so, a copy does not)",
    "finite init product moments": ("conditional modelling assumption — a sign-flip certificate's zero raw cross "
                                    "moment presumes finite second moments of the certified coordinates' products "
                                    "at init (`claims.sign_flip` conditional_on); stated where the certificate "
                                    "discharges operand coordinates uncorrelated"),
    "constant-key rows unconfirmed": "validation record — execution does not confirm a constant key's score class at four queries over four keys (the key slot, the key projection's RMS, the key and value projections' step coherence); stated where the rows have a constant key",
    "masked-row effects unconfirmed": "validation record — execution does not confirm a fixed mask's moves of a first-step statistic below the score-row law's error; stated on masked rows",
    "query cross-row correlation unconfirmed": "validation record — execution does not confirm the query gradient's cross-row correlation at i.i.d. targets (below the score-row law's error); stated on every fully visible row set, a blanket flag",
    "independent tokens and targets": "approximation of the data in the first-step constants — tokens i.i.d. over positions, targets independent of the inputs (`assumptions.DataLaw`); text's next token depends on its context",
    "independent score rows": "conditional modelling assumption — independent Gaussian score rows and independent cotangents; no derived bound on the score response, finite-head and readout errors or the omitted Gram pairing at random scores",
    "inits held on joint rays": (
        "conditional modelling assumption — a non-crossed init keeps the product of its per-axis rules where axes "
        "grow together: stable, its joint maximality is not derived"),
    "per-axis product kept": (
        "conditional modelling assumption — the joint rule is not derived (its pieces, its evaluation or its shares do "
        "not settle): the per-axis product is returned, its joint maximality not checked"),
    "streams not read at their start's change": (
        "conditional modelling assumption — under a step sized by the run's largest gradient the zero-init writes keep "
        "the init bound: the init-time gradient with the writes at zero is not read, so a trained reading is not "
        "derived; non-maximal after the first step"),
    "stream map transport": (
        "conditional modelling assumption — along a mapped stream the products of the maps' and branches' Jacobians "
        "stay bounded in depth; proved without writes (a normaliser's Jacobian telescopes to the last radius over the "
        "first), assumed with them"),
    "streams read at their start's change": (
        "conditional modelling assumption — the start's change overtakes the stream's init only above a crossover "
        "width set by the base lr; the zero-init writes' depth bound reads the larger"),
    "fixed norm group entries": (
        "conditional modelling assumption — a norm over a fixed group of undeclared extent has at least two entries "
        "(three centred); the graph does not fix its count (tests/test_centred_norm_backward.py)"),
    "first-order change": "conditional modelling assumption — neglecting higher-order update products requires a small-step regime",
    "flat_gradient_spectrum": "conditional modelling assumption — gradient singular values depend on data and training state",
    "spectrum_sized_eps": "conditional modelling assumption — gradient singular values depend on data and training state; the U V^T step it sizes the eps of reads no spectrum (tested)",
    "capped_rank_gradient": "conditional modelling assumption — whether a capped step's gradient reaches its counted rank at the trained sizes is not fixed by the graph's use count",
    "full_rank_gradient": "conditional modelling assumption — whether per-step batch x positions exceed the fans, and the inputs and backward signals span them, at the trained sizes is not fixed by the graph's use count",
    "fresh masks": "conditional modelling assumption — mask resampling is an executor/data-stream choice",
    "gaussian_rotated_gradient": "conditional modelling assumption — Gaussianity after rotation is a distributional approximation",
    "gradient independence": "conditional modelling assumption — activation and backward-gradient independence is data- and state-dependent; the linked identities hold for a fixed score gradient dS, so they give the rule's reading conditionally on dS, which this independence licenses",
    "grown-map near identity": "conditional modelling assumption — the block's full Jacobian change (init factors, update operators, sandwiched gate term) within K / L at every depth on one event; a 1/L update-gain budget does not give it (counterexample tested); the certificates are proved (claims.GROWN_DEPTH_CERTIFICATE, claims.GROWN_STEP_CERTIFICATE), their hypotheses are not derived",
    "grown update operator: decay": "conditional modelling assumption — decoupled decay moves W by lr wd W, whose operator depends on the trained weight's spectrum, not fixed by the graph",
    "first step row space": "conditional measurement premise, not proved: a first step running another rank than its rules read acts on its own inputs with the update's gain at that rank (`validate._first_gain`)",
    "first-step alignment": "conditional measurement premise, checked on the executed first steps, not proved: the rows' overlaps nu move an aligned or sign first update's action within the allowance (`validate.aligned_rows`; `validate.first_step_alignment` at the base build)",
    "small polar retraction": "conditional measurement premise, not proved: a Stiefel first step's polar retraction moves the weight no farther than the step to within the conformance allowance (the sphere's radial excess is derived, `validate._update_checks`)",
    "grown update operator: retraction": "conditional modelling assumption — a constraint's retraction term depends on the trained weight; raw spheres lack a certified invariant radius, raw Stiefel iterates can lose equal singular values under post-step coordinate scaling, and non-raw steps change the transform's direction",
    "grown update operator: sign": "conditional modelling assumption — a sign update's operator needs best-direction coherence P_* and t = O(fan_out); tested positions do not certify it (rank-one counterexample tested)",
    "grown update operator: independent": "conditional modelling assumption — random-matrix asymptotics (Bai-Yin) for iid Rademacher / normalised Gaussian updates, not formalised; refuted for draw-then-normalise heavy tails",
    "grown update operator: fractional coherence": "conditional modelling assumption — only the deterministic bounds max(sqrt(n), n / sqrt(m)) <= ||U||_R <= n are proved",
    "build below certified reads": ("conditional modelling assumption — a traced build shorter than the length the "
                                    "loss's certain position reads are proven from reads as the longer builds do"),
    "grown response unchecked": ("conditional modelling assumption — a stream update with no near-identity check "
                                 "(a depth stack's push) sums its blocks' grown-map changes linearly; a uniform "
                                 "mixture compounds a per-entry action a as L^(a - 1), bounded only for a <= 1, an "
                                 "O(1) constant the exponents do not see"),
    "shift-invariant loss": ("conditional modelling assumption — the loss is the executed cross-entropy (over the "
                             "classes, or a pairwise objective's keys); under another loss a parameter frozen through "
                             "its shift invariance would train"),
    "unit loss gradient per entry": ("conditional modelling assumption — a loss over a scaled dim need not have a "
                                     "Theta(1) derivative per entry (cross-entropy with them as classes: RMS "
                                     "classes^-1/2)"),
    "grown-map attainment": ("conditional modelling assumption — nothing proves it: `claims.FORCED_RESPONSE_EXACT` "
                             "shows only that some forcing attains a fixed recurrence's Gram bound, not that the "
                             "engine's grown-map depth sum is attained"),
    "joint capture independence": "conditional modelling assumption — data-dependent weights, selections and product factors can correlate with the values they act on",
    "pooled gate energy": ("conditional modelling approximation — a delta-rule gate whose per-channel law is not "
                           "derived (`defn.scan.gate_laws`) is read at its pooled moments; persistent unequal channel laws "
                           "(a fixed-rank producer) move the init energy either way"),
    "erasure channel coupling": ("conditional modelling approximation — an erasing scan's cross-channel coupling of a "
                                 "per-channel decay is read at its channel law's mean"),
    "independent scan inputs": ("conditional modelling assumption — the delta rule's init moments read its inputs "
                                "independent per position and its keys isotropic; a fixed-size shared source breaks "
                                "both"),
    "norm statistic limit": ("conditional modelling approximation — a norm on a gate's chain is read at its LLN "
                             "width limit; its O(n0 / n) fluctuation, centring and eps are dropped"),
    "isotropic gate source": ("conditional modelling assumption — a gate chain's dense source is read isotropic and "
                              "Gaussian; the dense encoding fixes only its RMS"),
    "integrable normalised read": "conditional modelling assumption — inverse normalisers can have non-integrable tails under some input laws",
    "asserted duration exponent": ("conditional transfer regime — asserted by the user, not checked: the tuned lr "
                                   "scales as D^gamma_D over the transfer range; gamma_D is not graph-determined "
                                   "and measured local exponents drift"),
    "at least one full step": "conditional modelling assumption — the schedule reads B <= D at every size it is applied at (the training scale holds size ratios only), the range where the executed ceil(D/B) is within [D/B, 2D/B]",
    "independent per-sample noise": "conditional modelling assumption — per-sample gradient noise is independent, mean zero and of bounded variance; correlated samples (repeated data, shared augmentation) break the 1/B variance",
    "sign arguments nonzero": ("conditional modelling assumption — a constant fraction of a sign step's argument "
                               "entries is nonzero at every step (claims.SIGN_STEP reads +-1 entries)"),
    "typical masked counts": ("conditional modelling assumption — a window's or block mask's counts are read at a "
                              "typical query and key, which a constant fraction attains"),
    "iso-horizon training dynamics": "conditional modelling assumption — changing TPP can change the finite-horizon loss trajectory rather than preserve SDE-time dynamics",
    "uniform terminal-risk transfer": ("conditional modelling assumption — a trajectory or edge match does not move a "
                                       "swept optimum by itself; the transfer theorem (derived on paper) is "
                                       "unverified and its error bound eps_K is not derived"),
    "mask-independent gradient": "conditional modelling assumption — the output gradient depends on the current mask through downstream computation",
    "values-gradient independence": "conditional modelling assumption — the output gradients can correlate with the weights (a mix's, attention's probabilities) at init and need not be completely aligned with them in training; carried by the parameters upstream of the values (`provenance.backward_regimes`)",
    "independent summed coordinates": ("limit-calculator approximation, not a derivation rule — without "
                                      "fluctuations, an init fluctuation recorded for a zero-limit sum, or carried "
                                      "through a reduction, is an RMS estimate reading the summed coordinates as "
                                      "independent and centred (sqrt(n)), not derived from their covariance"),
    "joint buffer law": ("limit-calculator assumption, not a derivation rule — the TP limit's particles sample a fixed "
                         "buffer (RoPE / ALiBi tables) under its declared width family's joint law"),
    "normaliser input tail": ("limit-calculator assumption, not a derivation rule — where eps vanishes in the limit "
                              "the TP limit refuses a normaliser over a fixed statistic whose input vanishes with order "
                              "at most 4; a bounded input density near 0, and the lower orders' tails, are stated"),
    "fixed-eps particles": ("limit-calculator assumption, not a derivation rule — where the limit keeps eps (order 0) "
                            "a normaliser over a fixed statistic of a low-order input has finite but uncertified "
                            "particle moments, their error unbounded"),
    "clamp branch particles": ("limit-calculator assumption, not a derivation rule — a clamp's branch on untracked "
                               "particle noise, read continuous across its threshold"),
    "delta-rule output rows": ("limit-calculator assumption, not a derivation rule — the TP limit's delta-rule output "
                               "vanishes with order min(t + 1, dk, dv) at position t, and v, beta and a per-head decay "
                               "move it by O(|o|) there (`DeltaRule.radial_inputs`); the densities, injectivity and "
                               "inverse moments are stated"),
    "unsettled built shares": ("comparison note, not a derivation rule — `onset.orders` under another reading re-derives "
                               "the built shares; where they do not settle it reads the whole change as built and "
                               "says so on the reference's row (`tp.compare._nondegeneracy`)"),
    "mixing independent of the writes": "conditional modelling assumption — learned mixing can correlate with the values it combines",
    "non-lazy tensor at " + PREFIX_MARK: "solver obligation checked by `solve.Derivation.lazy`; "
                                         "open members are stated separately",
    "nondegenerate read at " + PREFIX_MARK: "solver obligation checked by `desiderata.DesiderataReport.regimes`; "
                                            "open members are stated separately",
    "normalised-stream transport": ("conditional pathwise hypothesis — the engine's clause is stated, not proved. "
                                    "For the additive pre-norm stream the MLP and attention sublayer bounds and the "
                                    "stream recursion are proved (`claims.MLP_SUBLAYER_BOUNDS`, "
                                    "`claims.ATTENTION_SUBLAYER_BOUNDS`, `claims.SUBSTACK_STREAM_BOUND`). For the "
                                    "normalised stream the init ReLU MLP bound is proved on paper at fixed width "
                                    "(stream eps 0; small eps > 0 with high probability) and is width-uniform up to "
                                    "n^o(1) for n >= n_0(eps_b), at stream eps 0 and, in the same small-eps range "
                                    "(eps <= eps_0, conditional on r_0 >= 1 - sqrt(eps)), at eps > 0; numerically "
                                    "useless (w = n - 1 at every width evaluated); order-one eps is open; the Lean "
                                    "StreamTransport theorems are research steps (Doob over intervals, moving frame on "
                                    "an abstract equivariant block model, a nontrivial Householder instance), not tied "
                                    "to the shipped block; at alpha = 1 the trained transport bound on the executed "
                                    "block is proved given the K_l Lambda_l average clause (the linked special case), "
                                    "which is open; its retraction, attention bounds, the branch-RMS lower bound and "
                                    "depth-uniform envelopes are open"),
    "floored divisor eps-free branch at " + PREFIX_MARK: "checked at init on the sampled rows of the base build (`validate.floor_branch`) — the side of its epsilon a floored divisor's moment is read on rests on base constants read at 1",
    "floored divisor floor-bound branch at " + PREFIX_MARK: "checked at init on the sampled rows of the base build (`validate.floor_branch`) — the side of its epsilon a floored divisor's moment is read on rests on base constants read at 1",
    "sinkhorn logits within the retention bound": "checked on the executed logits of the base build (`validate.sinkhorn_logit_range`) — it places a downstream crossover location only, never an exponent",
    "pool output at its premised base value": "checked on the executed pooled output of the base build (`validate.pool_output_floor`) — it places a downstream crossover location only, never an exponent",
    "upstream floored rows above eps": "checked on the executed rows of the floored norms it names (`validate.upstream_floor_rows`) — it places a downstream crossover location only, never an exponent",
    "divisor rows above eps at the build": "checked at init on the divisor's own rows at the build it confirms (`validate.divisor_rows`) — it places only that build on the eps-free branch where no crossover location is derived, never an exponent",
    "floored divisor attenuation attained at init": "conditional modelling assumption — the eps-aware rule's output scale is an upper bound under every row law; attained only where a share of rows keeps its moment of its mean's order",
    "floored divisor attenuation attained in training": "conditional modelling assumption — the same row-law premise on every training step's rows",
    "floored divisor gradient at its mean moment at init": "conditional modelling assumption — the backward through a floored divisor is read at the mean moment; the rows' joint law of cotangent and moment is not derived",
    "floored divisor gradient at its mean moment in training": "conditional modelling assumption — the same joint row-law premise on every training step's rows",
    "norm eps negligible": "conditional modelling assumption — a floored normaliser passes the radial share eps / (m + eps) of an input rescaling, never 0; reading it as a scale symmetry needs m far above the executor epsilon on every row",
    "init stream/branch orthogonality": "width-limit reading, not proved at finite width — the stream/branch cross moment of a normalised residual is O(n^-1/2) per layer; width is taken before depth",
    "orthogonal input-covariance capture": "conditional modelling assumption — the update need not capture a Θ(1) share of the evaluated input covariance",
    "own-frame gap": "conditional modelling assumption — the conditioning of the update's own inputs depends on the batch and the weights",
    "damped normalisation floor": ("conditional modelling assumption — the filtered gradient staying above Muon's "
                                   "damping is a trained-weight property, the damping part of attained step magnitude"),
    "dictionary frame gap": "conditional modelling assumption — the dictionary's Gram gap at the parameter's input depends on the data and the weights",
    "cotangent mean share": "conditional modelling assumption — the cotangent position mean can vanish or decay with width",
    "centred-gradient remainder dominance": ("conditional modelling assumption — the centred gradient can dominate its "
                                             "rank-one mean term; `claims.LINEAR_MEAN_DECOMPOSITION` proves the split "
                                             "G = N k b mu^T + R it bounds, not the bound"),
    "key-contrast witness": "conditional modelling assumption — per-position factors need not vary the shared mean's projection",
    "diffuse input law": "conditional modelling assumption — the population input covariance off its structural frames need not be spread",
    "row-space share": "conditional modelling assumption — a fixed-fraction row space can miss a concentrated input law",
    "momentum frame ledger": "conditional modelling assumption — the input drift per step against the gradient is a constant-level condition; `claims.LEDGER_BOUND` proves the leakage bound (mu^2 / (1 - mu)) max q max d inside it, not the inequality",
    "depth residual-support share": ("conditional modelling assumption — the residual-tangent projection and its "
                                     "depth-uniform positive share are not derived; `claims.CAPTURE_DESCENT` proves "
                                     "only the per-block descent it is combined with"),
    "depth cone geometry": ("conditional modelling assumption — conditioning, comparable size, transport and momentum "
                            "preservation are not derived; the linked consequence uses the conditioning part only"),
    "orthogonal saturated Newton-Schulz branch": "conditional modelling assumption — a fixed-step quintic is linear on singular directions below its crossover",
    "nominal shape RMS": ("conditional modelling assumption — rho is read off the full-rank entry where the shape fixes "
                          "no RMS; the transform does not execute, so nothing checks the reading"),
    "orthogonal linear Newton-Schulz branch": ("conditional modelling assumption — a flat spectrum reaches the "
                                               "quintic's linear branch only at counted ranks far above a^(2K)"),
    "exact polar unit spectrum": ("exact by linear algebra for the SVD polar factor (unit singular values on the "
                                  "input's rank above the float rank cut), not formalised; no Lean op executes it"),
    "exact polar factor monotone": ("proved on paper (a nuclear-norm subgradient; the executed rank cut's slack "
                                    "bounded), not formalised; read as data by the fixed-memory certificate"),
    "newton-schulz quintic not monotone": ("a refutation, not an assumption: an exact-rational witness and an "
                                           "executed pair (tests/test_orthogonaliser.py); it says why no "
                                           "monotone-map certificate covers the quintic"),
    "offset mean not cancelled": "conditional modelling assumption, decided where the graph derives the input's mean or sign (`measurable.offset_mean`) — the attained side of `claims.OFFSET_LOWER` needs c E[x] >= 0; a cancelled mean reads unattained, an underived one is stated",
    "uncorrelated summed coordinates": "conditional modelling assumption, decided where a certified flip slices every summed axis (`measurable.uncorrelated_over`) — the init reading of `claims.COEFFICIENT_GRADIENT` and `claims.ATTEND_BACKWARD_PROBS` needs the values' noise pairwise uncorrelated across the summed coordinates",
    "orthogonal mixed terms": "conditional modelling assumption — cross-term cancellation depends on the joint input law",
    "orthogonal_flat_spectrum": "conditional modelling assumption — an orthogonalised update need not have a flat nonzero spectrum",
    "positive sinkhorn epsilon transfer": "conditional modelling assumption — the epsilon * (composed depth) transfer is the numeric-scale record's choice, not derived beyond the mean-retention reading",
    "post-filter normalisation memory class": "conditional transfer regime — a post-filter normaliser's centred stationary response and integrated covariance are not derived",
    "nested built share": (
        "conditional modelling assumption, not derived — a built share below 1 bounds the sizes reached from no "
        "change only where a built part passing its use again has at most that share; the same-share reading is not "
        "monotone in the change (shown on paper), its monotone majorant min(h, d) is not implemented"),
    "built shares' start": ("conditional modelling assumption, not derived — where the built shares' iteration is not "
                            "a plain ascent and its runs from nothing built and from the whole change built settle "
                            "apart, the rules read the first; no derivation selects between them (where both agree it is "
                            "recorded derived, `solve.start_independent`)"),
    "readout coherence": ("conditional modelling assumption — a readout's coherent init gain is attained only while "
                          "its coherence coefficient stays away from zero; for one sample, one use per matrix and "
                          "sign-keeping ops and updates (`primitives.base.Primitive.coherence_sign`, "
                          "`calculus.Transform.keeps_sign`) at every base constant, checked numerically on a grid; "
                          "batches, reused matrices and later steps are not covered"),
    "module init kept": "conditional modelling assumption — a traced fixed fan-in parameter whose base init is not read as an i.i.d. zero-mean draw keeps the module's own tensor; the engine's init claims assume zero-mean i.i.d. entries",
    "module init redrawn": "conditional statistical model, not proved — the two-seed zero-mean test is calibrated under an i.i.d. zero-mean Gaussian null; dependence between the module's entries is not kept",
    "rank_one_gradient": "conditional modelling assumption — a fixed number of examples and positions per step as the fans grow is a property of the training setup; the graph's fixed use count does not say how it compares with the fans",
    "rank reading": ("conditional modelling assumption — min(R, b_in, b_out) only bounds the gradient's rank; "
                     "attaining it needs generic per-step inputs and gradients, its regime holds within the recorded "
                     "crossovers; past step one the use count carries its lag lift (`calculus.LAG_LIFT`)"),
    "input set drift": ("conditional modelling assumption — a distinct-input cap whose inputs depend on trained parameters "
                        "is exact at step one and unknown past it (drift lifts it: measured x1.4-3 with lr; "
                        "`INPUT_SET_DRIFT`); fixed inputs stay exact"),
    "lag lift": ("conditional modelling assumption — L = sum a_k^2 / a_0^2 holds for fresh orthonormal lags (L R "
                 "below the fan it meets); shared directions lift less; checked against execution "
                 "(tests/test_lag_count.py)"),
    "lag lift undamped": ("conditional modelling assumption — the lift reads the transform's damping eps as "
                          "negligible beside what it damps; their ratio is a base constant the rules leave open "
                          "(where eps dominates L is the filter's power ratio)"),
    "readout coherence, generic constants": ("conditional modelling assumption — no sign argument covers every base "
                                             "constant: the coherence coefficient is assumed nonzero for generic base "
                                             "constants only; where it vanishes a larger init is stable"),
    "query update as a readout": "conditional modelling assumption — query updates behave as readouts only under the stated dependence structure",
    "routed sign coherence": "conditional modelling approximation — the sign update's coherence over a member's selecting positions is taken from the dense sign rule; Lean proves only the count's law",
    "scan gradient independence": "conditional modelling assumption — scan states and their backward signals can correlate at init and need not be completely aligned in training; carried by the parameters upstream of the scan (`provenance.backward_regimes`)",
    "selected-mean centering": ("conditional modelling approximation — the members' deviations from their selected "
                                "mean carry (k - 1) / k of a member's square, read as 1 (bounds this factor's "
                                "contribution to the rise at a small base, not the total rise); the part along the "
                                "output gradient is proved only for an update linear in the gradient"),
    "route margin": ("conditional modelling assumption — the flip fraction's power modulus (beta: "
                     "`Assumptions.route_margin_exponent`, default 1) at the ranking tensor; Lean proves the flip "
                     "probability's power bracket and its exponent reading (claims.ROUTE_FLIP), not the margin's law "
                     "(paper lemmas, unverified)"),
    "router's own maximality": ("convention — the router's lr is sized by its scores' own Theta(1) step; the routed "
                                "output's maximality does not force it (a paper theorem, unverified)"),
    "boundary avoidance": ("conditional modelling assumption, not proved — trained scores keep a positive selection "
                           "margin (unverified paper theorem, at init only, and counterexamples); neither established "
                           "nor refuted in general: a run measured the tie on the engine's own router, "
                           "on the vanishing ray with N - k >= 2; graphs were found keeping "
                           "the cutoff after one step (sigmoid with fixed values, shared softmax denominator, "
                           "bias after raw scores with an auxiliary loss on them, raw scores with that loss)"),
    "two-scale selection": ("conditional modelling assumption, not proved — an unverified paper theorem and its "
                            "hypotheses where never-selected rows stay at init; stated beside boundary avoidance"),
    "ordered score range": ("stated premise on values, not checked — the ranked entries stay where every map on "
                            "the ranking chain keeps order in execution (torch's softplus threshold)"),
    "resonant base constants": ("stated exclusion, not checked — the base constants avoid the codimension-one "
                                "resonances (lr * lambda = 1, a resonant zero contrast, the stream collapse)"),
    "router's own descent": ("conditional modelling assumption — the weights' change takes its exponents from the "
                             "router's per-position descent step; claims.ROUTE_WEIGHTS_SPLIT proves its consequence "
                             "for i.i.d. Gaussian values only"),
    "unsplit router update": ("open, decided failed (`Derivation.decided`) — an independent, fractional or whole-step "
                              "rescaled sign or aligned router update over a growing k or N lacks a derived bound "
                              "on the weights' change"),
    "rescaled routed update": ("open, decided failed, never stated (`Derivation.decided`) — a routed member's sign or "
                               "aligned step rescaled by a size of the whole step over a selection that is not fixed "
                               "is shown bounded by neither the split nor the aligned sum: its coefficients are "
                               "refused"),
    "fixed-count router update": ("conditional modelling approximation — an independent, fractional or whole-step "
                                  "rescaled sign or aligned router update over fixed k and N reads the coherent "
                                  "bound over k"),
    "summed router update": ("conditional modelling approximation — a sign, aligned or flat router update keeps the "
                             "descent exponents, with the along part bounded and the rest summed uncorrelated"),
    "polar router rows": ("upper-bound reading — `claims.SELECTED_RMS` proves the selected-row gain is at most the "
                          "flat gain times sqrt(N / k). Attainment and the high-position law are unformalised"),
    "selection fixed over a step": ("conditional attainment assumption — re-selection can cancel the held change. "
                                    "The upper side is decided separately"),
    "re-selection bounded by the held change": ("decided — checks a convex-combination path with a finite slot, fixed "
                                                "key counts, and a held change reaching the values' scale. "
                                                "The convex_combination_diameter claim bounds the re-selection"),
    "re-selection values at tensor scale": ("conditional modelling assumption — exchangeable rows and keys put the "
                                           "row RMS at the values tensor's scale. Stated when the selector and values "
                                           "share upstream sources"),
    "normaliser eps": ("conditional regime — the exponents read S + eps = Theta(S) while the selected scores' sum S "
                       "does not vanish (a vanishing one is refused); the eps-free weights' exact identities are not "
                       "read"),
    "selection bias": ("conditional modelling approximation — a biased selection's margin is read at the scores' "
                       "scale; a bias updated between steps re-selects outside the graph"),
    "slow-memory OU limit": "conditional transfer regime — slow momentum is an augmented OU state whose relaxation must scale with the horizon",
    "sgd sized by its largest gradient": "conditional modelling assumption — stated where the run's peak (`onset.peak_gradients`) exceeds the training-scale gradient: the trained step is then below the update the derivation reads as attained (the gap itself is an `assumptions.NotMaximal` issue); and where the readings rest on a premise",
    "eps below the trained gradient": "conditional numerical regime — an eps sized below the trained gradient (`solve.size_eps`) falls relative to it along width: a premise reading eps against the gradient (roundoff, cancellation) holds only up to a width ratio",
    "rank-stable limit": ("conditional limit hypothesis — (RS_lim) on a two-sided hidden matrix where the program "
                          "reads a kernel that is not pseudo-Lipschitz (`kernel_regularity`): beyond Tier 1 the "
                          "moment bound is refuted there and the limit is proved on paper under (RS_lim), which the "
                          "engine does not check; Tier 1 and all-PL programs need nothing"),
    "sign-type step through a norm and a kink": ("conditional limit in law — a sign-type step on a parameter feeding "
                                                 "a normalisation and then a kink with dead entries "
                                                 "(`kernel_regularity`): the dead rows' step-1 update has a global "
                                                 "random sign, so the first-step readings hold per branch, not "
                                                 "deterministically"),
    "eps-damped onset": "conditional modelling assumption — an allowlist: stated wherever a step's eps is not certified sized at its run's exact smallest gradient (`solve.size_eps`: a reading not attained, `solve.EpsReading.upper`, decided per reading by `solve.reading_attained`; refused, unsettled or exactly zero; a falling step's below its sizing gradient; a concat's column blocks unread; one lowered by a step still damped): the derived update is reached only where the gradient grows back, which is not derived",
    "boxed rule peaks at a corner": ("conditional modelling assumption — the interval recurrence reads a boxed rule "
                                     "at its box's corners, the box's largest value for a max-plus rule (proved on "
                                     "paper) but not shown for a min envelope or damping min; one centre probe "
                                     "(`solve._boxed`) checks it"),
    "init kinks at bounded density": ("conditional modelling assumption — a kink's step-1 response is read as at a "
                                      "bounded input density; derived for an affine map of one Gaussian tensor "
                                      "(`scalar_maps.scalar_map_of`), stated elsewhere, where a singular density "
                                      "moves it by a log or an exponent"),
    "normaliser input attained": ("conditional modelling assumption — a rule falling in an input nothing bounds "
                                  "below (zero at init, an earliest layer, a dropped box) is read at the input's "
                                  "upper order, an upper bound only if that order is attained "
                                  "(`onset.Orders.interval_inputs`)"),
    "normaliser input init order attained": ("conditional modelling assumption — the interval read's lower bound at "
                                             "an input's init order, stated where the init attainment rows "
                                             "(`Derivation.attained_forward`) do not show that order attained"),
    "normaliser input init order attained by its rows": ("derived from the init attainment rows "
                                                         "(`Derivation.attained_forward`) with training's change "
                                                         "strictly below (proved on paper); stated because it rests "
                                                         "on those rows' own premises, which an exactly cancelling "
                                                         "sum breaks"),
    "normaliser input not cancelled, generic constants": ("conditional modelling assumption — where training's "
                                                          "change is not shown strictly below the init order, it "
                                                          "cancels the init part only at isolated constants: the "
                                                          "interval read's lower bound holds for generic constants"),
    "falling step's memory constant under hybrid memory": "conditional modelling assumption — under hybrid memory `calculus.FALLING_STEP`'s C_m grows to C_inf ~ H^(1/2), attained by a spike after a quiet stretch: the horizon exponents hold up to that factor (onset referee B, O10 (c))",
    "onset eps under the batch law": "conditional modelling assumption — an eps sized at an onset reading takes the training noise's batch / duration factor; a mean-dominated first gradient's batch law differs, not derived",
    "step sized at the init gradient": "conditional regime assumption — stated under `GradientScale.INIT` on each gradient-linear step whose training-scale gradient exceeds its init-scale one on some ray (or does not settle): the lr sized at the init gradient over-steps once training grows it (tests/test_gradient_peak.py)",
    "step falling with the gradient": "conditional modelling assumption — a step falling with the gradient is sized at the training scale; its damping caps the peak at the constant `calculus.falling_step_cap` (closed form for Shampoo-like damping, checked on executed steps at degrees -1 and -2 and numerically at other powers, not proved); another damping shape is capped without a number; an undamped one is refused",
    "per-token positions": "conditional modelling assumption — the ray coupling of the graph's positions axis to the tokens per step is not visible in the IR (an axis named batch or tokens is refused); tests/test_rule_findings.py section 5",
    "score remainder": "conditional regime — the exact attention output within a constant of its linearised bound, "
                       "proved under bounded scores and remainder domination; the Gaussian case is cited only "
                       "under its stated head bound",
    "Gaussian score moment regime": "conditional regime — lambda <= s_0 and head_dim > 32 s_0 eventually; "
                                    "not checked from exponents or base constants, and not proved by the "
                                    "bounded-score Lean theorem",
    "at least two visible keys": "conditional read premise — used for epsilon sizing when a softmax row's nonzero logit read is not proved by its declared key extent",
    "visible token variation": "data premise — visible IDs or blocks differ where a masked read needs competition",
    "spread attention": "checked at init on the base build (`validate.spread_attention`) — the scores' within-row variance need not stay at the derived score mean square",
    "spread attention beyond the sample": "conditional modelling assumption — sharp heads and attention sinks violate effective-key growth; `claims.SOFTMAX_DERIVATIVE`'s two-sided bound needs every weight Theta(1/keys), more than K_eff = Theta(keys), at every size and through training, and a noncancelling output gradient (`claims.SOFTMAX_DERIVATIVE_NONCANCELLATION`)",
    "key-count score rate": ("conditional modelling assumption — the logit lr along a growing count depends on the "
                             "input Gram and the loss"),
    "spread feature softmax": "conditional modelling assumption — O(1) logits put a factor e^{sigma sqrt(2 ln N)} on "
                              "the largest weights; sharp logits violate the 1/N weights",
    "spread feature softmax derivative": "conditional modelling assumption — a signal concentrated on its mean over "
                                         "the members has J v ~ 0; not derived from the graph",
    "excluded rule directions": (
        "domain restriction — the derivation and rule application are refused where a feature softmax's member count "
        "and a sum computing its logits both grow; the per-axis rules do not extend to those directions"),
    "spread pooling": "conditional modelling assumption — pooled inputs may remain correlated instead of averaging down",
    "spread pooling derivative": "conditional modelling assumption — a signal concentrated on its mean over the live "
                                 "slots has J v ~ 0; not derived from the graph",
    "spread routing weights": "conditional modelling assumption — routers may concentrate mass on a bounded number of experts",
    "steady-state transient propagation": "conditional modelling approximation — transient paths use their steady-state propagation shares",
    "tested-use noncancellation": "conditional modelling assumption — tested inputs can cancel a sign-like update's predicted action",
    "stream-gradient independence": "conditional modelling assumption — the stream gradient can correlate with the write it is summed against; carried by the parameters upstream of the branch (`provenance.backward_regimes`)",
    "tap independence": "conditional modelling assumption — convolution taps can be correlated by the input process",
    "depth read direction": "conditional modelling assumption — exact at init for uncorrelated entries and a gradient isotropic in the read's complement; an upper reading in training (attained only with a non-cancelling part orthogonal to the read), read at the representative and the earliest layer",
    "near-orthogonal depth keys": "conditional modelling assumption — the keys' two terms (claims.PROPAGATION_SPLIT) are exact for independent isotropic keys; the mean term is a bound where one source dominates, and the crossover's constant is read at 1",
    "underived depth sum": "not derived — a read of a renormalised history stream is read at its state",
    "uncorrelated depth sources": "conditional modelling assumption — depth readouts may share trained directions",
    "trained memory alignment": ("conditional modelling assumption — the Cauchy-Schwarz bound on a growing trained "
                                 "memory sum always holds; its attainment (the sum read aligned) is certified only "
                                 "under the hypotheses of a paper classification of memory sums"),
    "uncorrelated scores": "conditional modelling assumption — recurrent scan scores can correlate across time",
    "uncorrelated selected members": "conditional modelling assumption — router selection can choose correlated experts",
    "uncorrelated members' own changes": ("conditional modelling assumption — members' own changes can correlate "
                                          "through what they share"),
    "unsplit routed update": ("conditional modelling approximation — an update without a derived coherent / own split "
                              "is summed aligned across the members, an upper bound with no derived approach rate"),
    "random forward independence": "conditional modelling assumption — parity does not prove weight-input independence or factorisation of joint second products",
    "unbuilt change independence": ("conditional modelling assumption — a change nothing built through W^T can "
                                    "still depend on W through the forward pass in training"),
    "multiplier scale bounds": ("conditional modelling assumption — positive lower and finite upper bounds on "
                                 "squared multipliers at their declared scale, uniform over entries and sizes; "
                                 "a multiplier's RMS alone gives no attained product scale"),
    "contraction forward product law": ("conditional modelling assumption — contraction rows have independent "
                                        "sources given their common input; derived where the operands' own weights "
                                        "are random draws independent of their inputs and of the other operand"),
    "contraction forward moments": ("conditional modelling assumption — conditional isotropy, trace, integrability "
                                    "and uniform positive two-sided moment bounds are unproved from marginal RMS"),
    "vanishing Z-dot": "conditional modelling assumption — the relevant Tensor Programs derivative coefficient need not vanish",
    "Z-dot own term": ("approximation, an upper bound — outside one fed vector reading no W under a Gaussian init, "
                       "Yang's Z-dot is exact only in the width limit and each fed vector is paired with the rows' "
                       "largest scale"),
    "smooth Z-dot input": ("conditional modelling assumption — Stein's lemma needs x continuous in h with polynomially "
                           "bounded partials off a countable set; the Theta reading's concentration is proved for x "
                           "coordinatewise in h only, premised through other layers"),
    "undrawn init read as a draw": ("conditional modelling approximation — a constant or kept init is read with the "
                                    "random-matrix readings of an i.i.d. zero-mean draw, which it does not satisfy"),
    "attained divisors at " + PREFIX_MARK: ("conditional modelling assumption — a divisor's upper bound is read as "
                                             "attained (`solve._unattained_divisors`)"),
    "attained change not cancelled": ("conditional modelling assumption — a read met through the attained part of a "
                                      "change reads it as a lower bound of the whole, whose unattained part is not "
                                      "shown strictly below it, assuming it does not cancel it "
                                      "(`solve._uncancelled_reads`)"),
    "change terms not anticorrelated": ("conditional modelling assumption — the terms a sum's or product's change rule "
                                        "adds are pairwise nonnegatively correlated, so a tie between them is "
                                        "attained (`positivity.TIES_CONDITIONAL`)"),
    "summed terms not anticorrelated": ("conditional modelling assumption — a sum's terms' off-diagonal products sum "
                                        "to at least zero, so its CLT term is attained "
                                        "(`positivity.sum_term_readings`)"),
    "consumer-sum noncancellation": ("conditional modelling assumption — a gradient summed over several consumers "
                                     "is read at the largest contribution where no witness (one consumer, strict "
                                     "dominance, fresh weights at init) shows the sum attained "
                                     "(`solve._state_consumer_sums`)"),
    "attained score scale": ("conditional modelling assumption — attention's overlap read (attend_mean_plus_noise, "
                             "attention_score_scale_moment) attains its upper bound: the softmax remainder stays "
                             "below a fixed fraction of the linearised output's proved lower bound"),
    "attained memory sum": ("conditional modelling assumption — the delta rule's readout and state bounds and its "
                            "query and value gradients (delta_rule_readout_moment, delta_rule_state_bound, "
                            "delta_rule_backward_query, delta_rule_backward_value) are attained up to a constant"),
    "attained scan gradient": ("conditional modelling assumption — the delta rule's key, beta and decay gradient bounds "
                               "(delta_rule_backward_*) and their write- and erasure-path sums, backward and in the "
                               "forward change, are attained up to a constant"),
    "attained step action": ("conditional modelling assumption — one step's update acts on its layer's input at its "
                             "structure's reading, uniformly in N and at every step read; the Pairing area proves "
                             "only the first step's pairing"),
    "attained accumulated update": ("conditional modelling assumption — a grown part's steps do not cancel one "
                                    "another, so it acts as one update of its structure at the size grown reads"),
    "attained grown action on a new vector": ("conditional modelling assumption — the input's change or the gradient "
                                              "keeps a constant share in the grown part's row (column) space"),
    "attained alignment": ("conditional modelling assumption — where activation_alignment is aligned the changed sums "
                           "reach the coherent gain up to a constant"),
    "attained training-scale gradient sum": ("conditional modelling assumption — at gradient_scale training the "
                                             "backward sums add coherently up to a constant"),
    "attained gate change": ("conditional modelling assumption — a bounded decay gate's change attains its Lipschitz "
                             "bound (act_lipschitz on bounded_decay)"),
    "attained gate gradient": ("conditional modelling assumption — a bounded decay gate's backward (act_bounded_decay_"
                               "backward_lower) is attained: its input's second moment is at most 1 and its incoming "
                               "gradient is independent of the input"),
    "one-sided gradient coefficients": ("conditional modelling assumption — the coefficients read from a gradient "
                                        "no attained backward path reaches (an unattained claim or a zero-init "
                                        "weight, `solve.unattained_gradients`) are one-sided"),
    "previous-solve fixed point": ("solver approximation, not proved — the final solve's `solve.Frozen` rows read "
                                   "saturation divisors and trained scales at the previous solve's value; the fixed "
                                   "point is self-consistent, not shown maximal; dropped where `frozen_reads.greatest` "
                                   "certifies the returned point the greatest fixed point "
                                   "(maximality in general is open)"),
    "exchange midpoint": ("solver choice, exact — a tie class only the operand walk ranks, whose orders differ by an "
                          "exact rescaling of the loss (`rescaling.Rescalings.exact`), is taken at the mean of their "
                          "solutions "
                          "(`solve._order_choices`): the gauge point no spelling picks"),
    "premises read broadly": ("attribution convention, not proved — an op premise no row's rule logs "
                              "(`claims.core.regimes_read`) is placed on every row of its op "
                              "(`solve._premises_by_rule`): it over-states, and misses none only while every read is "
                              "logged"),
    "blocks fit their positions": ("conditional modelling assumption, not proved — a block map's T // r output has a "
                                   "position only while r <= T: true at operating shapes, not in the limit along a "
                                   "growing compression; assumed where the core certifies none "
                                   "(`index_maps.fitted_blocks`, `index_maps.rests_on_fitted`)"),
    "step leaf attainment": ("conditional modelling assumption, not proved — the value and change bounds are proved "
                             "upper bounds (value_sound, change_sound in Proofs/Core/Step.lean, read by "
                             "`core.step_leaf`); read as attained they need Theta(1) input mass on more than one piece "
                             "and a change moving a Theta(1) fraction across a breakpoint (small ball, no density law)"),
    "scalar chart law": ("conditional modelling assumption, not proved — the input's squared-multiplier weighted law "
                         "(bounded moment, fixed supported-annulus mass, unit-scale convergence, signed secants "
                         "tracking slopes, rounding keeping comparisons); `claims.CHART_TRANSFER` proves the RMS "
                         "transfer given it"),
    "scalar support at " + PREFIX_MARK: ("conditional modelling assumption, not proved — the scalar region's input "
                                         "variation and pullbacks survive its copies, joins and nonlinearities at "
                                         "each onset sweep; the core's chart witness (`core.chart`) is only the "
                                         "support it is stated over"),
    "mean-state noise response": ("conditional transfer regime, not proved — mean-dominated, the readout's "
                                  "first-order noise response has a nonzero DC gain at the mean state (Adam's "
                                  "chi = eps / (A + eps)^2 on paper); the verified core proves only where it is "
                                  "attached (Proofs/Core/TimeProgramEvidence.lean), not its content"),
    "mean-state covariance bound": ("conditional transfer regime, not proved — a grade-0 entrywise readout has no "
                                    "first-order noise response at the mean state (Euler's slope is zero at grade 0, "
                                    "proved in TimeProgramMean.susceptible_sound), so the lr matches the drift alone "
                                    "and diffusion^2 / drift^2 <= c (sigma / (A sqrt(D)))^2 with c undetermined: a "
                                    "bounded error, not a limit; the covariance law itself stays stated "
                                    "(`assumptions.CENTRED_RESPONSE_LAW`)"),
    "run-max second moment tracks V": ("conditional modelling assumption, not proved — AMSGrad's step is at most "
                                       "Adam's (`calculus.RUN_MAX_SECOND_MOMENT`); read as attained it needs the "
                                       "run max of V to share V's exponent (the gradient's peak scale its training "
                                       "scale)"),
    "lowered clamp ties": ("conditional modelling assumption, not proved — a lowered clamp's Scalar bound is read as "
                           "max/min (`aten_lowering.TIES`), whose gradient at a tie (1/2) differs from torch's (none): "
                           "ties are taken to carry no gradient mass"),
    "verified core unavailable": ("environment, not an assumption — the verified core's library is not built in "
                                  "this process (`tensor_engine.core`): its conservative fallbacks answered, so an "
                                  "order between scales reads as unknown and the derivation proves no more than with "
                                  "the core"),
    "exchange execution arithmetic": ("conditional numerical assumption — `exchange.certify` proves real update "
                                      "identities; finite-precision trajectory equality additionally requires "
                                      "representable intermediates and states without lost underflow contributions, "
                                      "and rounding that commutes with the rescaling; neither is checked"),
    "order selection": ("solver choice, stated, not derived — an order within a depth (operand walk or read counts) "
                        "picks between points no rescaling of the loss relates and no automorphism of the graph "
                        "exchanges (`solve._order_choices`); stated on each rule it decides"),
    "symmetric point": ("solver choice, structural — tied parameters an automorphism of the graph exchanges "
                        "(`graph.Graph.automorphism`) but no rescaling relates take equal rules: the lexicographic "
                        "maximum over "
                        "the points the automorphism fixes (`solve._order_choices`)"),
    "order choice unchecked": ("solver limit, not checked — whether an order within a depth decides the rules is not "
                               "known (a probe's case split out of budget, or more orders than `solve.MAX_ORDERS`)"),
    "broadcast gradient mean at " + PREFIX_MARK: ("loss/data statistic — a broadcast parameter's summed-gradient mean "
                                                  "the graph does not force (`provenance.broadcast_parameter_means`)"),
    "centred stationary response": "user declaration — the fixed-memory stationary response is centred (`sde.StationaryResponse.CENTRED`)",
    "common part of copy sum at " + PREFIX_MARK: ("conditional modelling assumption — a structural, necessary but "
                                                  "not sufficient criterion (`provenance.copy_common`) reads a sum "
                                                  "over copies as coherent; the common part's size is not derived"),
    "common part of depth copies": ("conditional modelling assumption, an upper bound — a depth-tied "
                                                      "parameter's L gradient contributions read coherent once a draw "
                                                      "their mean zero rests on trains (`provenance.depth_copy_sums`); "
                                                      "the common part's size is not derived"),
    "identical depth copies": ("conditional modelling assumption — a depth-tied parameter's L "
                                                 "gradient contributions are identical (`roles.tied_gradient_means`) "
                                                 "given the stream's cotangent shares the identity path's part at "
                                                 "every write; not proved"),
    "depth-tied source of degree at most 0 at " + PREFIX_MARK: ("conditional modelling assumption — a depth-tied "
                                                                "parameter a depth sum's copies are computed from "
                                                                "steps at gradient degree <= 0 (`solve."
                                                                "_tied_sources_stated`); a higher degree is refused"),
    "independent depth copies": ("width-limit approximation — mean-zero depth copies "
                                                   "(`roles.tied_gradient_means`) read as uncorrelated, a CLT sum; "
                                                   "finite width leaves correlations through the shared stream"),
    "coherent copies": ("upper bound or user declaration — a sum over copies not derived identical "
                                          "read coherent: where neither identical nor mean-zero copies are "
                                          "derived, or given (`Assumptions.init_coherent`; "
                                          "`provenance.coherent_copies_stated`)"),
    "data law": "data input of the first-step constants — the token and target laws (`assumptions.DataLaw`) are not derivable from the graph",
    "squared-error targets": "data input of the first-step constants — a squared error's target law (`DataLaw.gaussian_target_rms`) is not derivable from the graph",
    "declared Sinkhorn iteration growth": ("declared modelling choice — the iteration count's growth "
                                           "(`assumptions.Assumptions.sinkhorn_defect_decay`) is not checked against "
                                           "the traced count; C and rho < 1 are proved under bounded logits, C n-free "
                                           "in l1 over the logits (`claims.SINKHORN_COLUMN_SENSITIVITY`), so per "
                                           "entry C may carry the matrix-size factor the declaration allows"),
    "declared P_eff": ("declared modelling input — a sign-like update's effective position count (`rules.update_gains`) "
                       "is the declared positions, not derived from the data; reported with the derivation, nothing "
                       "proves it"),
    "first-step sign action law": ("conditional modelling assumption, not proved here — a sign read's finite-width "
                                   "action at its declared input law's P_eff (or bracket) and declared damping is the "
                                   "conditionally Gaussian law's at init, a step-one prediction "
                                   "advisory past step one, without an error bound for non-Gaussian inputs; it "
                                   "locates where the derived lr exponent is measurable, not the exponent"),
    "Gaussian sign response": ("conditional modelling assumption, not proved here — a sign or first-step Adam step's "
                               "P_eff is the conditionally Gaussian count: conditionally Gaussian input coordinates "
                               "independent "
                               "across coordinates, cotangents independent of the inputs, a uniform tested use"),
    "declared positions law": ("user declaration — a P_eff given with the law it was derived under "
                               "(`effective_positions.declared`), not checked"),
    "init kernels": ("declared modelling input — P_eff read from declared init kernels "
                     "(`effective_positions.from_kernels`); a sample Gram's 1/n self term is removed in expectation, "
                     "the ratio's bias from the sample trace is not, and one draw's error is not estimated"),
    "Gaussian uses": ("input law of a computed P_eff — Gaussian inputs of a declared covariance across uses and "
                      "Gaussian cotangents, by quadrature (`effective_positions.gaussian`) with an error "
                      "estimate, not a bound"),
    "token law": ("data input — the token ids' unigram law and the batch shape (`effective_positions.collisions`) "
                  "are not derivable from the graph"),
    "token-collision read": ("conditional modelling assumption — applied only where its scope holds by structure "
                             "(`effective_positions._lookup`, `effective_positions.IdScope`, Gaussian input by "
                             "`Primitive.law`); the cotangents' law (white, a shared target mean, a successor "
                             "closure, or any law independent of the table for the ceiling) is stated; other reads "
                             "undetermined"),
    "declared damping": ("user declaration — the first-step damping u = eps / sqrt(Var G) a sign read's law is read "
                         "at"),
    "undetermined finite-width reads": ("record, not an assumption — the reads a declared input's law does not cover "
                                        "(`finite_width.declare`), each with why; their step-one crossover is "
                                        "undetermined"),
    "collision P_eff method": ("numerical method, stated — the collision P_eff's Laplace quadrature with an error "
                               "estimate, or past `effective_positions.EXACT_BUDGET` the midpoint of a bracket proved "
                               "in the docstring (trace-ratio upper, Jensen lower), or an uncertified estimate "
                               "(Poissonized counts, the successor closure) deciding nothing; not in Lean"),
    "collision P_eff ceiling": ("numerical bound, stated — a lookup read's cotangent-free bracket [1/T, E c_max / T] "
                                "at init (`effective_positions.ceiling`), E c_max by a union bound on exact binomial "
                                "tails, proved in the docstring, not in Lean"),
    "declared fixed-memory response exponents": "user declaration — the stationary mean response and integrated covariance exponents are inputs",
    "dense input law": "input law of the first-step constants — independent zero-mean Gaussian coordinates with the stated moments, not derived",
    "independent input coordinates": ("modelling premise of the first-step action, not proved — the action ratio's "
                                      "closed forms read the input's coordinates as independent "
                                      "(`action.action_ratio`)"),
    "lookup column action": ("approximation, no error bound — a lookup's selected column read at the average column "
                             "energy where its action has no closed form (`action.action_ratio`)"),
    "undrawn action": ("approximation, no error bound — an action neither closed nor drawn read as isotropic, R = 1 "
                       "(`step_constants.drawn_action`)"),
    "drawn first step": ("approximation, no error bound — the executed step on one fixed-seed draw of the gradient's "
                         "law (`step_constants.drawn_step`); random matrix theory, not proved; its Gaussian rows and "
                         "columns are too uniform (Adafactor's gain 20% high at K = 8 on a gelu MLP)"),
    "depth-tied blocks": ("conditional modelling assumption — tied layers' inputs are read as near-identical, so their "
                          "sums over depth are coherent (`claims.RESIDUAL_DEPTH_SUMS`' worst case); how near-identical "
                          "is not derived"),
    "finite Sinkhorn mixing": ("reading under bounded sinkhorn logits — entries and defect sensitivity from "
                               "`claims.SINKHORN_EXECUTED`, exact column sums annihilating copies from "
                               "`claims.FIXED_SUM_ANNIHILATION`; the constant depends on the fixed iteration count"),
    "finite Sinkhorn mixing with eps": ("reading under bounded sinkhorn logits — the eps-tightened column-defect "
                                        "variation from `claims.SINKHORN_EXECUTED`; the constant depends on the fixed "
                                        "iteration count"),
    "Sinkhorn leakage over depth": ("conditional transfer regime — per-block consensus retention; the K >= 2 cap "
                                    "n/(n+eps) is `claims.SINKHORN_LEAKAGE` and the write-free collapse "
                                    "(the only-if) is `claims.SINKHORN_STACK_SUP`, both on the executed op; exact "
                                    "for a copy-constant stream, leading order with disagreement"),
    "stream consensus": ("conditional modelling assumption — the bounded gap's geometric memory is "
                         "`claims.HYPER_STREAM_DEVIATION`; the leading-order reach of the mixer through the sums' "
                         "defects is a paper theorem, unproved"),
    "Gaussian response not derived": ("conditional transfer regime — a fixed-memory transform's response claims "
                                      "under iid Gaussian innovations are not used (`sde.schedule`); its schedule rests "
                                      "on the stated response law it names"),
    "iid Gaussian innovations, frozen parameter": ("conditional transfer regime — the response claims are proved in Lean "
                                                   "for the executed step under iid Gaussian innovations and a frozen "
                                                   "parameter (`sde._gaussian_response_assumption`); other innovation "
                                                   "laws and a moving parameter are assumed"),
    "independent sign-symmetric innovations": ("conditional transfer regime — with `sde.TrainingScale.innovations` "
                                               "declared, the fixed-memory offset is exactly zero (the centring claims, "
                                               "proved in Lean) for innovations independent across steps and pooled "
                                               "entries, sign-symmetric, E|xi| finite; skewed or step-correlated "
                                               "gradient noise is not covered"),
    "fixed-memory offset condition": ("conditional transfer regime — the centred limit needs b_B = o(sqrt(h)); a "
                                      "sufficient scalar condition is checked over stated ranges when its inputs are "
                                      "given, else left unchecked"),
    "input law override": "user input — overridden input moments for the first-step constants",
    "norm ball clips at most O(1)": ("derived from the exponents (the column norm is Theta(1) along some axis), so the "
                                     "exponents are unchanged; whether it clips at the base sizes is not determined"),
    "norm ball inactive": ("derived from the exponents (the column norm shrinks along every axis); whether it clips "
                           "at the base sizes is not determined"),
    "norm ball inactive on a zero table": "derived from the exponents (the table is identically zero: nothing clips)",
    "general hybrid limit": "conditional joint limit outside the positive-eps linear theorem",
    "declared response convergence": "conditional convergence on the stated response law",
    "own batch domain": "domain of the filter bounds — effective batch at least one as steps grow",
    "joint limit on nonstandard clocks": "conditional modelling assumption — limit for the declared memory clocks",
    "optimizer memory class": "transform declaration — the memory class (slow, hybrid or fixed) that selects the clock rules is declared, not derived",
    "orthogonal init law": ("conditional modelling assumption — the Gaussian init's limits are proved for orthogonal "
                            "init only on square layered forward passes (`init_law.stated`); Jacobians' anisotropy "
                            "follows Haar moments (`step_constants.haar_inv_width`; tested, not proved), outputs read "
                            "as Gaussian; no derived exponent depends on the law"),
    "uniform init law": ("conditional modelling assumption — the Gaussian init's limits are proved for an iid "
                         "non-Gaussian law only for square hidden matrices in NETSOR⊤-form programs (`init_law.stated`); "
                         "vector-like parameters, rectangular matrices, softmax / norm ops and Adam / Muon training are "
                         "not covered; no derived exponent depends on the law"),
    "regular map of a constant parameter": ("frontend representation — an elementwise map of a constant-initialised "
                                            "parameter (f, f' finite and nonzero there) is read as that parameter"),
    "regular map in training": ("conditional modelling assumption — a value map of a parameter with spread initial "
                                "entries keeps f and f' finite and bounded away from zero at every value training "
                                "reaches, uniformly in the size; checked only at the traced initial entries"),
    "regular map of a bounded parameter": ("frontend representation, approximation for per-entry constants — an "
                                           "elementwise map of a parameter with O(1) non-constant initial entries (f, "
                                           "f' finite and nonzero at each) is read as that parameter; the init law's "
                                           "O(1) scale at every size is stated, held by the init plan"),
    "transform response degree": ("conditional transfer regime — the executed step's grade (`grades.Expression`) read "
                                  "as its centred response degree, which homogeneity does not fix; it feeds "
                                  "the stated centred fixed-memory response law"),
    "two-moment dominance": ("conditional transfer regime — the first moment's dominance over the noise is compared "
                             "at the corners of stated axis ranges (`sde.TrainingScale.moments`), not between them"),
    "validation-only spectra": "validation input — measured spectra change diagnostic gains only; group constants use unprobed theory",
    "Kahan stall bound": "conditional numerical regime — derived sure-stall bound of a compensated update, checked by torch emulation (tests/test_precision_stagnation.py), not proved in Lean",
    "batch-noise entry scale": "conditional modelling assumption — the step's batch-noise part has the step's width and depth entry exponents",
    "bounded partial sums": "conditional modelling assumption — partial sums no larger than the result (true for nonnegative uncentred products), first order in u K",
    "swamping read at RMS values": ("conditional modelling assumption — round-to-nearest swamping reads the partial "
                                    "sums at the result's size and every term at its RMS; terms with mass near zero "
                                    "are absorbed earlier"),
    "dominant weight part": "conditional modelling assumption — the stored weight RMS is the larger of its init and grown parts",
    "filtered step RMS": "conditional modelling assumption — a step's RMS is its declared first-moment filter's (bias-corrected or partial-sum gain); the filter law is Lean-proved (`claims.SDE_FILTERED_NOISE`), its use for the executed step is stated",
    "dense gradient support": "checked at init on the base build (`validate.dense_gradient_support`) — a coordinate the graph zeroes structurally gets no gradient signal",
    "dense gradient support beyond the sample": "conditional structural assumption, not derived — every coordinate of a parameter whose primitives declare full (or a lookup's column) gradient support gets gradient signal on the user's data and at every size (no structural zero in what its applications pair it with, or in its downstream reads); read by the batch law, the range rows and compounding's flush and eps onsets",
    "gaussian entries": "conditional modelling assumption — stored entries i.i.d. Gaussian (exact at a Gaussian init); sets event fractions and stall fractions, not exponents",
    "instantaneous second moment": "conditional modelling approximation — Adam's v read as one step's squared gradient; its EMA's narrower spread is not credited",
    "linear step-diffusion response": "conditional modelling assumption, a model gap — `claims.SDE_STEP_DIFFUSION` proves only the filters' total weights; that a step's lifetime displacement is lr times the update's response times that weight is not modelled, and a non-linear update is undetermined",
    "mean loss": "conditional modelling assumption — the loss is the mean over the step's B tokens",
    "mean-independent rounding": "conditional numerical regime — Connolly-Higham-Mary's Model 4.7 for round to nearest (deterministic, so a model); stochastic rounding needs none",
    "normal-range storage": "conditional numerical regime — stepped values are normal numbers, so the grid spacing is relative (`claims.STOCHASTIC_ROUNDING_VARIANCE` proves the bound under it)",
    "SR bound at RMS values": "conditional modelling approximation — the pointwise SR bound read at RMS values with the stored weight RMS for |w + Δ|; low when the step is not small against the weight",
    "readout entries": "conditional modelling approximation, known to fail — the Gaussian entry law applied to readout tensors (softmax minus one-hot); stated so fractions there are flagged",
    "rounding position": "conditional modelling approximation — the stochastic-rounding position is uniform in the many-ulp limit of a continuous step law",
    "batch-coupled statistics": "conditional modelling assumption — a statistic over the batch couples the examples; neither the backward's shared parts nor the per-example reading of the batch rules (cross-example covariances O(1/B)) is proved",
    "in-batch scores": ("conditional modelling assumption — a contraction across the batch read as one sequence of the "
                        "batch's examples at the traced batch size; width and depth rules only, batch and duration "
                        "rules refused (`sde.parameter_schedules`)"),
    "slice maximality unchecked": "conditional modelling assumption — a sliced parameter that cannot be split is read as maximal for every row slice; only its binding slice is certified",
    "gradient-free slice": "structural, not proved: a fused slice no gradient reaches takes no step and is left out of the row-block comparison (`parts.row_block_steps`, tests/test_fused_slices.py)",
    "row-block spectra comparable": "conditional modelling assumption, not proved: a row-coupled step over slices of one gradient scale shares itself evenly; unequal slices are bracketed or derived (`parts.row_block_steps`, measured in tests/test_fused_slices.py)",
    "row-block Newton-Schulz saturation": "conditional transfer regime — all row slices stay in the singular-value band over a bounded range of gradient gaps",
    "row-block step unchecked": "conditional modelling assumption — an unsplit sliced parameter's slice gradients are unknown, so its step is read at the rule for every slice; split ones are checked",
    "shared batch mean": "conditional modelling assumption — a batch-statistics norm's entries share a per-feature mean, so the sum is aligned (an upper bound for centred entries)",
    "stationary step RMS": "conditional modelling assumption — the base step RMS is the stationary one at peak lr",
    "step independent of the weight": "conditional modelling assumption — step entries symmetric, independent of the weight entry, with no atoms on grid half-spacings",
    "trained gain reading": "conditional modelling assumption — a sum's gain read at trained scales (an upper bound at init): swamping onsets are early",
    "weight binade phase at base": "conditional numerical regime — the stalled-fraction crossing holds the weight's binade position at the base RMS",
    "unreached parameter": "structural fact, not a modelling assumption — `graph.Graph.reaching` finds no loss or returned tensor computed from the parameter, so its gradient is exactly zero",
    "activation gradient independence": "conditional modelling assumption — the act backward lower bounds (`claims.act_lower.ACT_BACKWARD_LOWER`, ...) need the incoming gradient independent of the pre-activation (and a centred Gaussian one for most); true at init only approximately (GIA), not discharged",
    "Gaussian activation input": "conditional modelling assumption — tanh's and sin's forward lower bounds (`claims.act_lower.ACT_TANH_LOWER`, `claims.act_lower.ACT_SIN_LOWER`) are proved for a centred Gaussian pre-activation; exact given the input at a Gaussian init, not for other init laws or in training",
    "symmetric activation input": "conditional modelling assumption — the act lower claims (`claims.act_lower.ACT_SILU_LOWER`, ...) and hardsigmoid's forward lower bound (`claims.elementwise.ACT_HARDSIGMOID_FORWARD`) are proved for a symmetric input law; a biased or skewed pre-activation is outside them",
    "window ids": ("conditional modelling assumption — ids computed from token ids (maps, shifts, n-gram hashes) are "
                   "read independently of the other lookups' ids, an enumerated map's rows exact at the traced builds"),
    "spread ids": ("conditional modelling assumption — computed ids not enumerated spread over "
                   "Theta(table) rows; refused where a map of the tokens alone shows a cap below the table"),
    "fixed id law": ("checked on the declared token laws of the sweep's sizes (`validate.fixed_id_law`) — one id law "
                     "at every size: exponents hold for any fixed law, its per-row constants transfer"),
    "row memory": ("checked from the declared token law (`validate.row_memory`) — every read row hit many times "
                   "within the statistic's memory and the run, so a lookup's batch and duration factors and "
                   "statistics follow the dense law"),
    "row step hits": ("checked from the declared token law (`validate.row_step_hits`) — every read row hit many times "
                      "per step, so a lookup's stored gradient follows the dense batch law"),
    "distinct positions": ("conditional modelling assumption — a growing position table is read at distinct positions "
                           "within an example, so a row's share falls as 1 / uses"),
    "uniform id growth": ("conditional modelling assumption — a growing vocabulary keeps uniform ids, so a row's "
                          "share falls as 1 / vocabulary"),
    "normalised-stream writes uncorrelated": "conditional modelling assumption — the normalised stream's writes are uncorrelated with it, so it forgets at rate c^2 (memory 1/c^2, measured by fp16 emulation); aligned writes forget over 1/c, which the declared length bounds",
    "concat parts as one law": "approximation, not proved — feature parts' mean absolute values, kurtoses and use correlations are averaged over the features (exact for second moments), their correlations' random parts one draw",
    "value independence": "conditional modelling assumption, the identity proved (claim attend_mean_plus_noise) — attention's values over the keys are a common part plus pairwise-uncorrelated mean-zero noise of equal second moments, independent of the weights; the decomposition, its independence of the weights and the common part's relative size (the value-independence dial) are not inferred or checked",
    "feature softmax logit law": "conditional modelling assumption, the gradient's second moment proved (claims sink_softmax_backward_second_moment, softmax_backward_second_moment) — i.i.d. Gaussian logits at their predicted RMS and a Gaussian weight gradient; moments by fixed-seed quadrature, its error not bounded",
    "clamped L2 norm read unclamped": "certified approximation, not formalised — the clamp's effect on each first-step expectation is bounded within MOMENT_TOLERANCE by closed-form chi^2 tail bounds (`norm.clamp_error`, Python only) over Gaussian rows; rows of another law are refused",
    "normalisation statistic at its mean": "approximation, not proved — m's Jensen gap derived, the backward factors' covariance with the entries' squares not (see the statement)",
    "normalisation's profile floor": "approximation, not proved — a profiled gradient's backward floor p_i (1 - a) + b is exact to O(1/n^2) and its product-of-Gaussians entries are read with the gradient's own shape law",
    "small gaussian sinkhorn logits": ("conditional modelling assumption, the moments certified (on paper, refereed; "
        "`sinkhorn_moments` arb enclosures) for n = 4, iters >= 20, eps <= 1e-6, sigma <= 0.05 — i.i.d. Gaussian "
        "logits at their predicted RMS with use correlation c, the output's gradient independent of them (Gaussian of "
        "zero mean where its law is read); the read uses the enclosure's midpoint"),
    "sub-damping Sinkhorn column defect": ("bound, not Lean-proved — the copied-stream defect gradient's moment is an "
        "arb enclosure (`sinkhorn_defect`, n = 4, iters >= 20) under exact arithmetic, read as a zero step for "
        "sub-damping degree >= 1; rounding residue not modelled"),
    "pooled first-step law": "conditional modelling assumption, not proved — a pool's output a softmax row with values independent of logits, kurtoses at values independent across slots; unequal-variance slots at their mean law (a sign step's gain high by the Jensen gap)",
    "pooled values and logits of one input": ("conditional modelling assumption, the moments certified (on paper; "
        "`gram_softmax`) — see the statement"),
    "auxiliary selector objective": ("conditional modelling assumption — the unit seed is checked under the "
        "cross-entropy reading. Singleton and growing counts fail that check, as do unknown counts or layouts"),
    "uniform query realised Gram": ("conditional modelling assumption — Isserlis at uniform weights with independent "
        "Gaussian key and value maps of one input and an independent output cotangent with zero between-sequence covariance"),
    "sink rows": "conditional modelling assumption, the backward second moment proved (claim sink_softmax_backward_second_moment) — the sink logit's gradient read Gaussian at the row law; its population part's linearised softmax and isotropic Jacobian are derived, not proved",
    "stream second moments": "approximation, not proved — a weighted sum over correlated values read from second moments (separable along fixed axes, a Gaussian sum, a gradient orthogonal to the read); exact for copies and independent entries",
}

# Group (d) of the stated assumptions: not an assumption a derivation rule rests on (review decisions).
OUTSIDE_THE_DERIVATION = frozenset({
    "loss reads every output entry",
    "validation-only spectra", "non-lazy tensor at " + PREFIX_MARK, "nondegenerate read at " + PREFIX_MARK,
    "independent summed coordinates",
    "joint buffer law", "normaliser input tail", "fixed-eps particles", "clamp branch particles",
    "delta-rule output rows",
    "unsettled built shares", "constant-key rows unconfirmed", "masked-row effects unconfirmed",
    "query cross-row correlation unconfirmed"})

# Statements whose proof is a deliberate `sorry`: open, never credited (module -> (theorem, what it states)).
OPEN_STATEMENTS = {
    "TensorEngine.EndToEnd": ("end_to_end", "the end-to-end statement every engine lemma composes into"),
}

# Includes proof-only areas whose claims, if any, are registered elsewhere.
RESEARCH_AREA_REASONS = {
    "Monomial": "dependent products use the exponent claim outside static rule replay; row bounds are proof-only",
    "AttnBall": "the attention averaging's claims are handed to `Averaging`, which only checks their facts (`named`)",
    "SinkhornSensitivity": "the copy rule only checks the claim's fact; the claim is an upper bound (one-sided)",
    "ResidualLimit": "residual-stack limit research; the theorems that used its lemmas conclude upper bounds",
    "RatesGeneral": "`min_width` only names the window claim (it writes the formula out); the rest is research",
    "AdamSde": "the duration rule names the response claims (`response_claims`) but computes nothing from them",
    "AdamSdeLimit": "the duration rule names the limit claims but computes nothing from them",
    "AdamSdeVariants": "the duration rule names AdEMAMix's response claims but computes nothing from them",
    "FilterKernels": ("finite-level facts for sde.BETA_CLOCK_KEPT / FILTERED_RMS; cited by assumptions, not read by "
                      "a rule"),
    "FilterStates": "finite-step facts for sde.FIXED_MEMORY_RESPONSE / SLOW_MEMORY_RESPONSE; cited, not read by a rule",
    "FilterWitnesses": "counterexamples to universal response readings; cited by assumptions, not read by a rule",
    "GateLevel": "the release gates' levels, cited by experiments/release/coord.py and experiments/verdicts.py (which reads drift_level's split); the map scans no experiments: validation, not a rule; the bounds the levels assume are computed in Python only",
    "Solver": "certificate metatheory; per-derivation certificates are checked by the verified core's `solver` request (Core/Solver.lean, tests/test_claims_solver.py::test_core_accepts_the_certified_derivations), not generated modules",
    "DepthRay": "joint width-depth research verifying the derived depth exponents (tested against derive_for); no rule reads it",
    "DyckRegion": "combinatorics of the Dyck region on refocusing trees; no rule reads it",
    "DyckTower": "VarDim moving-centre obstructions and pivot floors for the TP calculator, not a shipped rule",
    "Steps": "worked training-step theory, not a shipped rule",
    "Gaussian": "probability infrastructure, not a shipped rule",
    "StepShare": ("special cases of the step-one attainment, damping-floor and rank-window assumptions; no rule "
                  "reads them"),
    "SignStein": "special cases of the sign-update coherence and noncancellation assumptions; no rule reads them",
    "Programs": "Tensor Programs research semantics, not a shipped rule",
    "BPLikePlus": "TP2's BP-like NETSOR⊤⁺ master theorem, not a shipped rule",
    "ProgramsAS": "almost-sure forms of the Tensor Programs limits, not a shipped rule",
    "ProgramsMeasurable": ("The master theorem for Borel polynomially bounded / controlled "
                           "nonlinearities; no rule reads it (all five claims research), not a shipped rule"),
    "ProgramsModes": "TP3's mean, conditional-mean and distributional modes of the NETSOR⊤ limit, not a shipped rule",
    "AdamNet": "Tensor Programs limits of Adam-trained networks (generic IR), not a shipped rule",
    "TransformerAdam": "the pre-norm transformer's limit and feature learning at the engine's exponents, not a shipped rule",
    "Positivity": ("nondegeneracy lower bounds cited by `positivity.ATTAINS` behind a \"lower\" status; the solver reads "
                   "the status only (`claims.attainment.attained`), never the claim's constants: a table citation"),
    "PositionPairing": "first-step pairing research for gradients summed over positions; not yet consumed by the certificates (P0.3)",
    "ShiftExp": "coefficient-certificate expectation lemmas; certificate-to-runtime attribution is tracked in P0.8.4(c)",
    "Pairing": "update-pairing research, not a shipped rule",
    "Coefficients": "certificate metatheory; the generated per-name modules are credited via CERTIFICATE_BRIDGES",
    "Stability": "program-stability research, not a shipped rule",
    "TP4bDich": "TP4b abcd stability, dichotomy, NT, clipping and weight-decay limits, not a shipped rule",
    "TP4bMu": "TP4b μ-limits for entrywise optimizers and their corrections, not a shipped rule",
    "TPCor": "TP / TP2b GP, NTK and training-limit corollaries, not a shipped rule",
    "TPRMT": "TP3's matrix laws (semicircle, Marchenko–Pastur, freeness, Jacobian spectra), not a shipped rule",
    "Outer": "TP4b NE⊗OR⊤ master theorem, research toward the Adam / outer-product limits, not a shipped rule",
    "NoRank": "NETSOR⊤+ master-theorem research without rank stability, not a shipped rule",
    "AdamLimit": "optimizer limit research, not a shipped rule",
    "NetLaw": "initial-weight-law transport research, not a shipped rule",
    "NormAdam": "optimizer limit research, not a shipped rule",
    "LoraOnset": "fixed-rank onset research, not a shipped rule",
    "Soundness": "engine-soundness theorem for depth-k MLPs, not a shipped rule",
    "AttentionAdam": "optimizer limit research, not a shipped rule",
    "MuonLimit": "optimizer limit research, not a shipped rule",
    "NonSmooth": "nonsmooth limit research, not a shipped rule",
    "ParamControlled": "parameter-controlled Tensor Programs proofs and witnesses for NonSmooth, not a shipped rule",
    "BorelFeedback": "Borel Tensor Programs with moment feedback, claims in ProgramsMeasurable, not a shipped rule",
    "ZeroPivotExec": "the execution-level iff at zero pivots for Borel feedback programs, not a shipped rule",
    "ZeroPivotNoGo": "zero-pivot Borel feedback: no program-level success criterion, and exactness on a support, not a shipped rule",
    "RankFree": "rank-free square feedback research, claims in NoRank, not a shipped rule",
    "BatchLimit": "batch-limit research, not a shipped rule",
    "VardimPoincare": "Gaussian Poincare and Lipschitz moment research for the pseudo-Lipschitz VarDim theorem, not a shipped rule",
    "VardimUniform": "research infrastructure for the pseudo-Lipschitz VarDim uniform-moment theorem, not a shipped rule",
    "VardimPL": "research infrastructure for the pseudo-Lipschitz VarDim master theorem (round D), not a shipped rule",
    "HyperDepth": "executed Sinkhorn leakage, the sup-norm stack bound and consensus bounds on the executed stack; the per-op Sinkhorn leakage assumption (`defn.alternating._leakage`) lists the first two as special cases, nothing reads the consensus claim, not a rule",
    "Readouts": ("aligned-update exponent at a readout, a consequence of the stated update-input alignment that "
                 "`rules.tested_use_stated` records where `rules.update_gains` reads an aligned update (no rule "
                 "computes from it), and supporting lemmas toward in-law coupled composition nothing cites"),
    "Decay": ("the weight-decay equilibrium's coherence: the tangent-momentum theorem `parameterize` cites as "
              "`DECAY_EQUILIBRIUM_TANGENT`'s decision, and the certificates and witnesses refuting K_a = Theta(1) in "
              "general; no rule computes from them"),
    "Vardim": "variable-dimension limit research validating the TP calculator, not a shipped rule",
    "VardimZdot": "TP3's ZVarDim identification for local feedback and initial vectors, not a shipped rule",
    "VardimModes": "TP3's VarDim modes beyond proportional schedules and the coupling equivalence, not a shipped rule",
    "VardimStretched": ("Sharp stretched-exponential VarDim concentration and the exact a.s. schedule condition, not "
                        "a shipped rule"),
    "WidthRegion": "the exact width region of the two-use transposed slice, not a shipped rule",
    "HyperFeedback": "research context for the 2026-11-06 gain-1-cycle finding, not a rule",
    "AdamBatch": "Adam batch-limit research, not a shipped rule",
    "AdamRelu": "Adam/ReLU limit research, not a shipped rule",
    "NormLimit": "normalization limit research, not a shipped rule",
    "AttentionLimit": "attention limit research, not a shipped rule",
    "StableDegree": "degree-control metatheory, not a shipped rule",
    "TrainingNoAtom": "training regularity research, not a shipped rule",
    "RatesPair": "finite-width pairing-rate research, not a shipped rule",
    "ErfBridge": "verified numerical-function infrastructure, not a shipped exponent rule",
    "PreNormLimit": "pre-norm limit research, not a shipped rule",
    "AttentionHeads": "growing-head limit research, not a shipped rule",
    "SignLaws": "the Gaussian sign step’s arcsine law, a reference rather than a rule reading",
    "RoutedCount": ("the routed product's count bounds and reflection zero behind `ALIGNED_ROUTED_PRODUCT`'s upper bound; "
                    "cited, no rule computes from them"),
    "HeadScores": ("deterministic cores (softmax extremes, head shares) behind the stated "
                   "`head-averaged scores` and the `HeadSup` hypothesis; no rule computes from them"),
    "SpreadAttention": ("deterministic cores on the executed softmax: repeated-key spread supports "
                        "only the aggregate/key-count reading; derivative noncancellation is a consequence of "
                        "`spread attention beyond the sample`; score comparison and concentration transfer "
                        "limit bounds, no rule computes from them"),
    "Blocks": "block Tensor Programs research, not a shipped rule",
    "Universality": "init-law universality research (non-Gaussian and Haar init limits); `init_law.stated` cites it, no rule computes from it",
    "BlockDepthTwo": "two-step depth-scale research for blocks of two matrices (alpha=1/2 vs 1); verifies the stated depth exponents, no rule reads it",
    "LrTransfer": "learning-rate-transfer theory for one executed network; the engine's rules are tied to it only by tests/test_learning_rate_transfer_instance.py, not by a rule computing from the claim",
    "PostFilter": "post-filter clock research, not yet consumed by the engine",
    "UniformInTime": "one-network long-training theorems cited for derive's horizon reading and non-laziness",
    "StreamTransport": ("generic normalised-stream transport lemmas behind the stated hypothesis "
                        "NORMALIZED_STREAM_TRANSPORT, not a shipped rule"),
    "CLT": "Gaussian limits of network statistics (central limit theorems), not a shipped rule",
    "TransposeBounds": ("Hilbert-space cores of the ordered transposed-use and radial-share bounds, the ordered "
                        "sandwich for VardimReal's limit row map (which reaches no engine graph) and the "
                        "ordered-transposed-vector bound on "
                        "GenX programs (per-vector bounds with probability >= 1 - delta at d_w >= 64 ln 9 (1 + rho) cap "
                        "/ eps^2 or more, no realistic width; research toward the open sum lemma), behind the stated "
                        "random backward independence and bounded radial share beyond the sample; the unordered bounds "
                        "are the triangle inequality, evidence for neither. The checker reads the uniform tall Gaussian "
                        "band for a backward product's exponent, not its coefficient."),
    "ActLower": ("activation moment bounds on the executed ops (`Ops.silu`, `Ops.gelu`, ...) that ATTAINS names; the "
                 "rule model's AbsInt witnesses use the identity theorems, but no engine root uses the exponent-reading "
                 "scaling theorems, so no claim is wholly read"),
    "DyckConverse": "VarDim transpose reuse: tracking limits under Gaussian init; research, not a shipped rule",
    "DyckTracking": "Borel variable-width tracking on the Dyck region, not a shipped rule",
}


# ------------------------------------------------------------------------------------------------ Python side

def _top(label: str) -> str:
    return label.split(".")[0]


def claim_category(claim, area: str, readers: tuple[str, ...], mentions: tuple[str, ...] = (), *,
                   total: frozenset[str]) -> str:
    """Who computes from the claim (``readers``) or only names it (``mentions``); an engine bridge of a conditional
    claim is `CONDITIONAL`, and undeclared bounds earn engine credit only for a claim Lean finds ``total``
    (`total_claims`)."""
    tops = {_top(r) for r in readers}
    executor = tops & set(EXECUTOR_MODULES)
    validation = tops & set(VALIDATION_MODULES)
    if tops - executor - validation:
        return _demoted(claim, "rule", total)
    if executor:
        return _demoted(claim, "executor", total)
    if validation:
        return "TP"
    if claim_readers.unresolved().get(claim.name):
        return UNRESOLVED
    if mentions:
        return "named"
    if _cites_live_code(claim.used_by):
        return "cited"
    return "research"


def _demoted(claim, bridge: str, total: frozenset[str]) -> str:
    if bridge not in ENGINE:
        return bridge
    if claim.bounds is None and claim.name not in total:
        return UNDECLARED
    if conditions(claim):
        return CONDITIONAL
    if claim.one_sided and TERMS_BOUNDS.get(claim.terms_kind) is not claim.bounds:
        return ONE_SIDED            # read as exact (its terms_kind declares no side), proved on one side only
    return bridge


def claim_bridge(claim, area: str, readers: tuple[str, ...], model_roots: set[str], uses: Uses | None = None,
                 mentions: tuple[str, ...] = (), *, total: frozenset[str]) -> tuple[str, bool]:
    """(bridge, credited via use). Directly: `claim_category`, upgraded to the rule model when a `_holds` theorem's
    statement is about the model (Lean's `model-root` evidence). Via use (`use_category` over the dump's ``uses``): a
    better engine bridge whose roots' proofs use the claim's proof, so it verifies part of their engine computation.
    An undeclared, conditional or one-sided claim never takes an engine bridge (`_demoted`)."""
    category = claim_category(claim, area, readers, mentions, total=total)
    if ORDER.index(category) > ORDER.index(MODEL_BRIDGE) and any(f"TensorEngine.{t}" in model_roots
                                                                 for t in claim.theorems()):
        category = _demoted(claim, MODEL_BRIDGE, total)
    used = None if uses is None else use_category(claim, area, category, uses)
    if used is None or _demoted(claim, used, total) == category:
        return category, False
    return _demoted(claim, used, total), True


def _cites_live_code(used_by: str) -> bool:
    """Whether ``used_by`` starts by naming engine code that exists (e.g. ``rules.backward``, ``Norm.predict``)."""
    refs = claim_readers.used_by_references(used_by)
    return bool(refs) and used_by.lstrip("`( ").startswith(refs[0]) and claim_readers.resolves(refs[0])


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


def roots(total: frozenset[str]) -> list[tuple[str, str, str]]:
    """(Lean root, category, area) for every root: claim theorems, extra theorems, differential-test modules.
    ``total``: the claims Lean finds total (`total_claims`)."""
    readers, mentions = claim_reads(), claim_readers.mentions()
    out = []
    for area, module in AREAS.items():
        for claim in module.CLAIMS:
            category = claim_category(claim, area, readers.get(claim.name, ()), mentions.get(claim.name, ()),
                                      total=total)
            out += [(f"TensorEngine.{t}", category, area) for t in claim.theorems()]
        out += [(f"TensorEngine.{t}", "extra", area) for t in module.EXTRA_THEOREMS]
    out += [(f"module:{m}", category, "-") for m, category in DIFFERENTIAL_MODULES.items()]
    out += [(f"module:{m}", "certificate", "-") for m in sorted(certificate_modules())]
    return out


def demoted_roots(total: frozenset[str]) -> dict[str, str]:
    """Theorem -> its disposition outside the engine bridges, including undeclared bounds."""
    return {f"TensorEngine.{t}": _demoted(c, MODEL_BRIDGE, total) for c in CLAIMS.values()
            if _demoted(c, MODEL_BRIDGE, total) != MODEL_BRIDGE for t in c.theorems()}


def sidedness_mismatches(one_sided_roots: set[str]) -> list[str]:
    """The claims some theorem of which Lean finds one-sided (`one-sided-root`) but that do not declare it."""
    return [c.name for c in CLAIMS.values() if not c.one_sided
            and any(f"TensorEngine.{t}" in one_sided_roots for t in c.theorems())]


DEPS_SCRIPT = ROOT / "tools" / "lean_decl_deps.lean"


def dump_inputs() -> tuple[str, list[str]]:
    """The dump source (including non-default libraries' axiom checks) and its local imports and claim libraries."""
    from tools.lean_import_closure import imports

    source = DEPS_SCRIPT.read_text(encoding="utf-8")
    modules = {m for m in imports(source) if module_path(m).is_file()}
    libs = {c.library for c in CLAIMS.values()}
    extra = (m for lib in sorted(libs - {DEFAULT_LIBRARY}) for m in axiom_modules(lib))
    return "".join(f"import {m}\n" for m in extra) + source, sorted(modules | libs)


def build_dump() -> str:
    """Build the dump's local imports and all claim libraries; return the source for both passes."""
    source, targets = dump_inputs()
    subprocess.run([sys.executable, "tools/lean_cache.py", "build", *targets], cwd=ROOT, stdout=2, check=True)
    return source


def run_lean(root_list: list[tuple[str, str, str]], out: Path, total: frozenset[str] | None, *,
             source: str | None = None) -> None:
    """The dump of `lean_decl_deps.lean`. ``total`` None: only its statement lines, which decide ``total``."""
    lake = shutil.which("lake")
    if lake is None:
        raise SystemExit("lake not found: the map needs Lean")
    texts = {"roots": "\n".join(f"{category.replace(' ', '_')} {r} {area}" for r, category, area in root_list) + "\n",
             "areas": "\n".join(f"{module} {area}" for module, area in file_areas().items()) + "\n",
             "demote": "" if total is None else "".join(f"{root} {group}\n"
                                                         for root, group in demoted_roots(total).items()),
             "deps": build_dump() if source is None else source}
    paths = {}
    try:
        for key, text in texts.items():
            with tempfile.NamedTemporaryFile("w", suffix=".lean" if key == "deps" else ".txt", delete=False,
                                             encoding="utf-8", newline="\n") as f:
                f.write(text)
            paths[key] = f.name
        env = dict(os.environ, TE_ROOTS=paths["roots"], TE_OUT=str(out), TE_AREAS=paths["areas"],
                   TE_MODEL_ENTRY=" ".join(MODEL_EVALUATOR), TE_MODEL_ALGEBRA=MODEL_ALGEBRA,
                   TE_MODEL_GROUP=MODEL_BRIDGE.replace(" ", "_"), TE_DEMOTE=paths["demote"],
                   TE_UPPER=" ".join(UPPER_PREDICATES), TE_LOWER=" ".join(LOWER_PREDICATES),
                   TE_ONE_SIDED_GROUP=ONE_SIDED, TE_EXACT=" ".join(EXACT_HEADS), TE_SIDES=" ".join(SIDE_MARKERS),
                   **({"TE_STATEMENTS_ONLY": "1"} if total is None else {}))
        proc = subprocess.run([lake, "env", "lean", paths["deps"]], cwd=FORMAL, env=env,
                              capture_output=True, text=True, encoding="utf-8")
    finally:
        for path in paths.values():
            os.unlink(path)
    if proc.returncode != 0 or not out.exists() or "missing root" in proc.stderr + proc.stdout:
        raise SystemExit(proc.stdout[-4000:] + proc.stderr[-4000:])


ROOT_LINES = ("model-root ", "one-sided-root ", "requested-root ", "theorem ", "apply ", "hypothesis ", "conclusion ")
EXACT_HEADS = ("Eq", "Iff", "HasDerivAt")       # conclusions that pin their subject (a derivative is unique)
HYPOTHESIS_TEXT = {"input": "a hypothesis on an input",
                   "bundle": "a binder carrying or assuming a proof (a restricting type, a class on a term, an unused index)",
                   "base": "a lower bound on a variable outside the scaling reading"}


def read_deps(path: Path) -> list[tuple[str, int, int, list[str]]]:
    """(module, first line, last line, the bridges whose roots use the declaration)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 3 and not line.startswith(ROOT_LINES):
            rows.append((parts[0], int(parts[1]), int(parts[2]), [p.replace("_", " ") for p in parts[3:]]))
    return rows


def read_model_roots(path: Path) -> set[str]:
    """The theorem roots whose statement is about the rule model (the dump's `model-root <name>` lines)."""
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("model-root ")}


def read_one_sided_roots(path: Path) -> set[str]:
    """The theorem roots whose conclusion Lean finds one-sided (the dump's `one-sided-root <name>` lines)."""
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("one-sided-root ")}


def read_requested_roots(path: Path) -> set[str]:
    """The explicitly requested declaration roots confirmed present by the dumper."""
    return {line.split()[1] for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("requested-root ")}


class Hypothesis(NamedTuple):
    kind: str
    binder: str                  # its Lean binder name, - when anonymous
    leaves: tuple[int, ...]      # the conclusions in its scope
    text: str


class Conclusion(NamedTuple):
    leaf: int
    head: str
    side: str                    # exact, upper, lower or -


def read_statements(path: Path) -> dict[str, tuple[list[Hypothesis], list[Conclusion]]]:
    """Requested root -> (its hypotheses, its conclusions): the dump's `hypothesis` and `conclusion` lines."""
    out = {root: ([], []) for root in read_requested_roots(path)}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("hypothesis "):
            _, root, kind, binder, leaves, text = line.split(" ", 5)
            out[root][0].append(Hypothesis(kind, binder, () if leaves == "-" else tuple(map(int, leaves.split(","))),
                                           text))
        elif line.startswith("conclusion "):
            _, root, leaf, head, side = line.split()
            out[root][1].append(Conclusion(int(leaf), head, side))
    return out


def not_total(claim, statements) -> tuple[str, str] | None:
    """Why Lean's statements do not show the claim exact on every input, as (reason, the hypothesis or conclusion
    head), or None when they do: the first of its theorems that assumes something of an input (every hypothesis, but
    a `base` one of the scaling reading, which is stated of the scale) or concludes something other than
    `EXACT_HEADS`. A theorem the dump lacks, or lists without a conclusion, is a stale dump."""
    for theorem in claim.theorems():
        if (shape := statements.get(f"TensorEngine.{theorem}")) is None:
            raise ValueError(f"{theorem}: not in the dump (a stale dump)")
        hypotheses, conclusions = shape
        if not conclusions:
            raise ValueError(f"{theorem}: the dump has no conclusion line (a stale dump)")
        for kind, _, _, text in hypotheses:
            kind = "bundle" if kind == "inhabited" else kind.partition("@")[0]      # the new kinds map back to `bundle`
            if kind != "base" or theorem != claim.scaling_theorem:
                return HYPOTHESIS_TEXT[kind], text
        for _, head, _ in conclusions:
            if head not in EXACT_HEADS:
                return "a conclusion that is no equation, equivalence or derivative", head
    return None


def total_claims(statements) -> frozenset[str]:
    """The claims without declared ``bounds`` that Lean's statements show exact on every input (`not_total`)."""
    return frozenset(c.name for c in CLAIMS.values() if c.bounds is None and not_total(c, statements) is None)


# A claim hypothesis maps by its binder's prefix: `hp_<key>` a premise the claim declares (`tag_key`), else a tag below.
DEFINITION_TAGS = {         # `hd_<key>`: key -> why it is part of the setting, not a premise
    "absolute_moment_order": "the absolute power or moment in the conclusion is indexed by a positive order",
    "adam_direction": "U denotes the bias-corrected Adam direction or its first-step formula",
    "admissible_usage": "the statement concerns admissible usages (simple prefixes respecting their declared reads)",
    "aggregate_loss": "the representative loss derivative is defined by the signed batch mean over each fiber of the index map",
    "approximation_gap": "the sharpness statement approximates the supremum to any positive tolerance",
    "aspect_gap": "ρ names the aspect bound, below one, of the tall matrices the statement covers",
    "attention_row": "P denotes the causal softmax row at the given query and scores",
    "average_order": "the empirical moment or absolute error is tested at a positive integer order",
    "ball_radius": "a norm ball has nonnegative radius, here a product of powers of its positive dimensions",
    "ball_rescaling": "s names the divisor that rescales the step into all the use balls",
    "base_map": "A denotes the reconstruction map B at the reference parameter θ",
    "basis_coordinates": "D denotes the coordinates of G in the two orthogonal bases",
    "batch_gradient": "the stochastic gradient is the batch mean of the per-example gradients",
    "batch_index": "b indexes a member of the batch in the conclusion",
    "batch_map": "σ assigns each expanded example to an index of the original batch",
    "bernoulli_mask": "a keep mask is an indicator with success probability q",
    "block_index": "the term in the finite product is indexed by a block before the horizon",
    "block_padding": "D is the common padding bound for all class block sizes",
    "bound_constant": "the auxiliary constants in the depth bounds are nonnegative magnitudes of gains, errors or budgets",
    "bracket_argument": "the enclosure is stated for each point of the bracket's closed interval",
    "candidate_index": "quantifies over the finite set of candidate breakpoints",
    "causal_position": "the weight is indexed by a position no later than the current scan step",
    "certificate_box": "the certificate encloses coefficients at each assignment inside its box",
    "certificate_member": "the bound is for a coefficient listed in the certificate",
    "certificate_run": "final names the list returned by the init or step certificate run",
    "change_exponent": "names the input perturbation's RMS as a power of the scale",
    "change_scale": "the second moment or mean square defines the change exponent at base N",
    "channel_bound": "squared-norm envelopes and gains in the sublayer bound are nonnegative by definition",
    "channel_index": "the embedded channel being compared lies within the sampled row",
    "class_test": "a single-class row test reads only coordinates of that output class",
    "class_mask": "two rows agree on the coordinates visible to the specified class",
    "clip_branch": "distinguishes the active and inactive branches of the minimum",
    "clip_maximum": "M bounds the absolute scores and equality identifies a maximizing entry",
    "clipping_power": "the adaptive clipping level is parameterized by the reciprocal of a positive power 2a",
    "column_inclusion": "the columns of a submatrix are indexed without repetition",
    "column_mass": "names the upper bound on a nonnegative kernel's column sums",
    "compatible_shift": "the source direction and each labelled shift respect the causal support projection",
    "concat_max": "s denotes a common upper bound on the weighted part mean squares",
    "conditioning_event": "conditioning is on a measurable event, of positive mass for a conditional probability",
    "controlled_input": "preservation of polynomial control ranges over input families controlled by the same scale",
    "coupling_marginals": "a coupling of arbitrary measures has those measures as its marginals by definition",
    "curve_derivative": "names the derivative along which the chain rule is stated",
    "cutoff_gap": "G denotes a lower bound on the selected versus unselected score gaps",
    "cutoff_neighborhood": "the cutoff estimate is local to the stated radius around the reference point",
    "cutoff_radius": "the moment minorant is indexed by a positive cutoff radius R",
    "damping_gap": "gamma names the relative loss in the damped oracle pairing",
    "decay_recursion": "the weight sequence is the trajectory of the stated decoupled decay update",
    "depth_envelope": "names an upper bound on a depth-rescaled gain or sum of channel bounds",
    "depth_multiplier": "a names the residual multiplier c times depth to the power −α",
    "derivative_expression": "e is the piecewise expression representing the configured activation derivative",
    "diameter": "D bounds the diameter of the finite value set in the conclusion",
    "dichotomy_branch": "distinguishes the inactive and active gates of the dichotomy in the conclusion",
    "dimension_classes": "the class index type is nonempty so there is a minimum class width",
    "distinct_indices": "the off-diagonal conclusion concerns distinct indices",
    "divided_difference_domain": "excludes the zeros of the displayed divided-difference denominator",
    "divisor_floor": "a free positive level whose event (below the floor) appears in the conclusion's bound; never a floor some hypothesis places under a quantity",
    "dual_bound": "each d is an upper bound on the support function of its use ball",
    "dyck_profile": "the positive integer width profile lies in the specified finite Dyck region",
    "dyck_radius": "constant profiles have unit refocusing monomials, so their inclusion is stated for R ≥ 1",
    "ema_recursion": "the two EMA buffers start at zero and follow the first and second moment recursions",
    "entry_envelope": "names a finite tensor's entrywise envelope, with no prescribed scale",
    "entry_rms": "the entry mean square defines the magnitude of rho",
    "equilibrium_solution": "wd names the small-root solution of the target-radius equation",
    "event_fraction": "the tail bound tests a fraction of the mean below one, positive for the positive-threshold event",
    "event_moment": "names the first or second moment used in the tail bound",
    "example_index": "b indexes a training or evaluation example in the combined batch",
    "exceptional_set": "the pointwise oscillation bound is stated outside the specified exceptional set",
    "expanded_batch": "the expanded batch includes at least as many slots as the batch it expands",
    "feasible_cone": "the step belongs to the feasible cone (all matrices or a tangent space)",
    "fitted_scale": "the lower scale cutoff in the stopped resampling event is positive",
    "fitted_bound": "the bound for fitted coefficients and scales in the stopped event is positive",
    "finite_measure": "the event probabilities are taken under a finite measure",
    "flip_event": "a flip means that the selected sets differ",
    "flip_support": "the flip part is zero by definition where the selection stays fixed",
    "floored_domain": "the scalar solver's domain is the nonnegative half-line",
    "forced_response": "u is the response to forcing d under the given block maps",
    "gate_dichotomy": "the statement concerns usages whose every gate is inactive or active on the region (Dich)",
    "generator_range": "the flip sum ranges over a finite set of indices covering all generators of the program",
    "gradient_coordinates": "the displayed coordinates represent the supplied loss differential",
    "gram_eigendecomposition": "V and d give an orthonormal eigendecomposition of the (oriented) Gram matrix",
    "gram_matrix": "C names the Gram matrix of the vectors",
    "gram_system": "a denotes any solution of the normal equations for the Z-dot coefficients",
    "grid_point": "w denotes a stored value on the floating-point grid",
    "group_index": "the threshold is for one group of the given system",
    "group_partition": "identifies the two subfamilies covering the scalar system",
    "grown_block_map": "A names the identity plus the scaled change of the branch Jacobian",
    "grown_history": "a history has an earlier update contributing to the grown part starting at step two",
    "grown_sum": "the grown part of this additive trajectory is the sum of its earlier steps",
    "hat_agreement": "the two samples represent the same Gaussian coordinates in the factorization statement",
    "hat_whitener": "a nonsingular linear change of coordinates specifies the lifted Gaussian density",
    "hidden_index": "the entry being masked lies outside the visible set",
    "history_step": "the witness is indexed by completed updates starting at step one",
    "holder_pair": "p and q are the conjugate exponents of the two norms in Hölder's inequality",
    "instruction_index": "k indexes a program instruction and t an earlier one",
    "interpolation": "the quadratic minorants are indexed by an interpolation parameter in [0, 1]",
    "inverse_order": "the negative moment has order −p with p a positive integer",
    "key_index": "the key or complete key block being counted is inside the sequence",
    "larger_width": "the monotonicity comparison is with a width at least as large as the reference width",
    "last_matrix": "the branch and its propagated change are the final matrix applied to the input and its change",
    "layer_index": "l indexes a layer or stream boundary in the stated residual stack",
    "layer_step": "the recurrence defines each successive layer output",
    "layer_zero": "the initial state or first preactivation starts the layer recurrence",
    "leading_vector": "the own rank-one eigenbasis is written with the normalised factor first",
    "linear_oracle": "L denotes the specified linear oracle step, including its damping where present",
    "local_jets": "the statement concerns gates and moments with local polynomial theta-jets near the centres",
    "lookup_multiplicity": "c counts the positions selecting each row",
    "lookup_share": "a row's share of the uses is a nonnegative proportion",
    "lp_exponent": "the envelope convergence statement ranges over Lᵠ orders q at least one",
    "markov_threshold": "t is the positive multiple in the tail bound with term 1/t",
    "matrix_count_bound": "J names an upper bound on the matrix count and one",
    "matrix_instruction": "the matrix and row expression name the operands of the specified instruction",
    "mean_square_scale": "the input exponent names the specified mean square as the square of a power of N",
    "measurable_event": "G is an event in the probability space",
    "moment_free_reuse": ("the program class has no scalar feedback and uses polynomially bounded Borel gates "
                          "respecting the declared reads"),
    "moment_index": "the program has moments indexed from 0 through its length",
    "moment_order": "the even moment and its root are indexed by a positive order 2r",
    "moment_update": "the optimizer state is defined by its moment or momentum recurrence",
    "multiplicity": "mult counts the nonzero copies of each example",
    "muon_history": "the step is the scaled Muon direction and the grown part is the sum of earlier such steps",
    "net_radius": "the covering radius a parametrizes the operator-norm level with positive denominators a and 1 − 2a",
    "network_execution": "each non-input tensor is defined by executing its node on its inputs at the specified step",
    "no_evaluation_inputs": "the representative batch for this expansion contains only training examples",
    "noise_scale_curve": "names the step-count curve and its asymptotes in the noise-scale model",
    "nonempty_classes": "the minimum width or ratio is taken over a nonempty class index type",
    "nonempty_group": "each group represents a minimum of one or more affine forms",
    "nonempty_index": "the empirical mean or minimum dimension is taken over a nonempty index type",
    "nonempty_selection": "the selected or common set over which the gate is normalised is nonempty",
    "nonnegative_constant": "C names the nonnegative constant bounding the coherent averages' second moments",
    "nonnegative_rescaling": "positive homogeneity includes the zero dilation for these activations",
    "nonnegative_singular_values": "s holds the singular values of G, so nonnegative",
    "nonnegative_weights": "the weights are a convex combination's (a softmax's), so nonnegative",
    "norm_ball": "the matrix lies in the specified operator, line, entry or joint use ball",
    "norm_cutoff": "the norm bound is indexed by a fractional loss δ in (0, 1), with cutoff proportional to (1 − δ)/δ",
    "norm_envelope": "names a finite collection's norm or mean-square bound, with no prescribed scale",
    "norm_scale": "a scaled norm has positive scale, the reciprocal of the use radius",
    "normal_pairing": "a normal direction is orthogonal to each tangent competitor",
    "normal_shift": "X denotes the gradient shifted by the normal direction",
    "normalized_spectrum": "a singular value divided by the damped Frobenius norm is in the unit interval",
    "ode_initial": "the initial value specifies the comparison trajectory at depth zero",
    "ode_solution": "the differential equation defines the comparison trajectory on the unit depth interval",
    "off_diagonal_average": "c is defined as the average off-diagonal product of the terms",
    "one_step": "the one-step case fixes the training horizon to one update",
    "opposite_use": "the coefficient is indexed by an opposite use of the same matrix",
    "optimizer_trajectory": "the next state and weight are defined by the executor and the decoupled decay step",
    "orthogonal_basis": "the rotation is expressed in orthonormal bases",
    "orthogonal_projection": "symmetry and idempotence define the orthogonal projections in the conditioning formula",
    "other_site": "the unchanged columns are those other than the rewritten site",
    "other_step": "strict optimality compares against steps other than the optimizer",
    "outer_product": "G names the outer product of the two supplied vectors",
    "output_channel": "the covariance is stated for channels within the output dimension of each instruction",
    "partial_isometry": "orthonormal rows or columns define the partial isometry in the action formula",
    "perturbation_radius": "names the radius of the comparison in the stated metric",
    "pl_gates": ("this population bound concerns gates with polynomial growth and polynomially bounded "
                 "difference quotients"),
    "plane_rotation": "c and s define a plane rotation by the unit-circle equation",
    "position_constant": "the tested direction has constant projection across positions by definition",
    "position_scale": "P names the power of N for the position exponent along the ray",
    "polynomial_test": "the row observable being tested has polynomial growth",
    "positive_argument": "strict positivity of ReLU on the positive half-line quantifies over positive arguments",
    "positive_increment": "a right increment is indexed by a positive displacement",
    "positive_moment_order": "the norm moment is indexed by a positive real order",
    "positive_profile": "each dimension class in a width profile has a positive integer width",
    "positive_rescaling": "a change of scale multiplies by a positive factor (a power of a positive base)",
    "positive_scale_base": "the scale whose arbitrary real powers cancel is positive",
    "positive_tolerance": "the conclusion holds at every positive tolerance (a convergence or exponent-estimate statement)",
    "positive_width": "each class of a constant width profile has the same positive size",
    "prefix_length": "a prefix ends at or before the end of the program",
    "prefixed_comparison": "leastness compares the candidate against an arbitrary pre-fixed or fixed point",
    "probability_range": "a selection or keep probability belongs to the unit interval",
    "probability_space": "the terms are random variables on a probability space",
    "program_index": "an instruction index is below the program length",
    "program_prefix": "a prefix ends at or before the specified program horizon",
    "propagation_result": "pg names the result of evaluating the propagation gain",
    "quadratic_coefficients": "names the squared gradient, directional curvature and Hessian-covariance trace",
    "query_index": "the displayed query position must lie inside the sequence",
    "quintic_iteration": "defines the quintic and the paired divided-difference recursions",
    "rate_ideal": "I indexes the mode of convergence, ranging over rate ideals of the indicated order",
    "ratio_box_bound": "a nonempty box of widths normalized by their minimum has upper endpoint at least one",
    "read_row": "a read row occurs at least once",
    "relative_velocity": "w names the relative derivative of the positive input curve",
    "relu_activation": "the ReLU network uses ReLU as its activation",
    "relu_derivative": "the ReLU network uses the unit step, zero at the origin, for its backward pass",
    "reshape": "a reshape reindexes the same entries bijectively",
    "response_index": "the response is evaluated within the depth horizon",
    "response_space": "the sharp response is attained on a nontrivial finite-dimensional inner product space",
    "rewrite_site": "the rescaled column is the one at the rewritten site",
    "rms_operator_ball": "the dual step's feasible set: the matrices of RMS to RMS operator norm at most 1, by definition",
    "row_maximum": "names a maximizing index of the softmax row",
    "row_projection": "the linear map reconstructs row slots from ambient hat coordinates",
    "row_sample": "the empirical gate identity ranges over every array of rows at the profile's padded width",
    "same_initial_draws": "the compared inputs represent the same initial vector and the same remaining Gaussian coordinates",
    "scalar_map_slot": "selects a scalar map instruction and names the function evaluated in that slot",
    "scale_base": "N is the positive base of the scaling powers, starting at one for the width family",
    "scale_ray": "the scaling statement ranges over sizes at or above the base size",
    "scaled_draws": "the initial weights are the named draws times their scale, separate from the law of the draws",
    "scan_state": "the scan state starts at zero and follows its one-step recursion",
    "scan_transition": "the transition propagator starts at the identity and composes one scan step at a time",
    "score_tie": "z is the common score at the tie being evaluated",
    "second_moment_average": "v is defined as the average second moment of the terms",
    "selection_size": "k names the number selected, including the swapped member",
    "share_case": "selects the present or absent case of the optional built share",
    "significand_bits": "the significand bit count includes the implicit leading bit",
    "singular_value_decomposition": "G = U diag(s) V^T with orthonormal columns in U and V is the matrix the step is taken at",
    "sinkhorn_mass": "names bounds on the row, column or total mass of a positive matrix",
    "sinkhorn_positive": "Sinkhorn acts on exponentiated scores and their positive row and column rescalings",
    "softplus_linear_piece": "identifies the linear branch of the thresholded softplus",
    "source_domain": "the composition bound compares two points of its source set",
    "sparse_support": "T is the support set outside which the entries vanish",
    "spectral_max": "smax denotes an upper bound on the singular values",
    "sphere_example": "W and G name the two explicit diagonal matrices of the sphere counterexample",
    "squared_alignment": "c names the squared cosine between the input and cotangent",
    "squared_frobenius": "lambda names the squared Frobenius norm of the gradient",
    "step_count": "the current update is numbered from one, after t - 1 earlier steps",
    "step_envelope": "the auxiliary bounds name the range of a finite step over members",
    "step_index": "the step lies within the stated training horizon",
    "stream_trajectory": "the two streams compared start together and follow the stated hyperUpdate recursions",
    "submatrix_dimensions": "the certified top-left block fits inside the ambient square matrix",
    "subprobability_row": "a Sinkhorn step normalizes by at least the sum of its positive inputs",
    "substochastic": "kernel entries are nonnegative and column masses at most one by definition of substochastic transport",
    "swap": "the exchanged members lie outside the common set",
    "sylvester_solution": "the projection multiplier solves the stated Sylvester equation or is given by its spectral formula",
    "symmetric_multiplier": "the Stiefel normal is parametrised by a symmetric matrix",
    "tail_threshold": "R is the magnitude threshold for the tail integral",
    "tall": "the statement covers tall matrices, a ≤ ρ b",
    "tangent_gradient": "PG denotes the orthogonal projection of G onto the sphere tangent space",
    "tangent_space": "the constraint differential vanishes on a tangent vector",
    "test_function": "the conditional-mean characterization tests against bounded measurable functions",
    "top_k": "the post-step selection is a top-k set of the updated scores",
    "transposed_use": "k denotes a transpose instruction in the sandwich statement",
    "truncation_event": "the pointwise bound or agreement is asserted on the specified truncation event",
    "unit_direction": "the projection is onto the line specified by a unit vector",
    "unit_rms_update": "the normalized update matrix has unit entry RMS by definition",
    "update_gains": "gs names the gain list returned by the specified update structure",
    "update_step": "the current step of this additive trajectory is minus the learning rate times the direction",
    "usage": "a usage graph declares causal reads between matching dimension classes",
    "use_norm": "use norms are nonnegative and positively homogeneous by definition",
    "value_index": "the index into the evaluated list of tensor values is in bounds",
    "value_projection": "V denotes the linear value projection of the given tokens",
    "visible_agreement": "two score vectors represent the same restriction when they agree on the visible set",
    "visible_index": "the entry being bounded belongs to the unmasked part of the row",
    "weight_gradient": "the linear weight gradient is the sum of input and output-gradient outer products",
    "weights_sum_to_one": "the weights are a convex combination's (a softmax's), so they sum to one",
    "width_profile": "a width profile assigns a positive integer width to each class",
    "witness_size": "a positive amplitude specifies the nontrivial sharpness witness",
    "zero_padding": "extension of a column part by zero vanishes outside that part",
    "zero_state": "the optimizer moment or momentum buffer starts at zero",
}
REGULARITY_TAGS = {         # `hr_<key>`: key -> why every executed op meets it
    "at_least_one_term": "every traced count is at least 1",
    "block_width": "each traced block has at least one channel",
    "class_batch_nonempty": "the representative batch has its own traced count of at least one example",
    "group_count": "a traced group count is at least one",
    "input_width": "a traced input has at least one channel",
    "integrable": "finite float tensors have finite range, so their entries, products, powers and real exponentials are integrable",
    "measurable": "executed tensor operations, selections and draws are measurable functions of the inputs and randomness",
    "memlp_four": "executed tensors are finite floats, so every term has a finite fourth moment",
    "memlp_two": "executed tensors are finite floats, so every term has a finite second moment",
    "sqrt_width": "s is the square root of the traced hidden width, which is at least one",
}
FACT_TAGS = {               # `hf_<key>`: key -> the function deciding it (`module.function`)
    "activation_lipschitz": "primitives.act.Act.netsor",
    "arctan_bracket": "claims.coefficient_certificates.atom_ok_arctan",
    "candidate_search": "fixpoint._least_candidate",
    "cdf_bracket": "claims.act_lower.cdf_ok",
    "chart_witness": "core.chart",
    "coefficient_certificate": "claims.coefficient_certificates.verify",
    "correlation_at_most_second_moment": "rules._effective_count",     # refuses K_eff < 1, i.e. c > v
    "decay_log_floor": "activations._bounded_decay_core",
    "exchangeable_norm_input": "measurable._sliced",
    "exp_exponent_sign": "claims.lipschitz._growth",
    "fixed_weight_sum": "rulelang.vocabulary.fixes_sums",
    "gaussian_bracket": "claims.act_lower.bracket_ok",
    "governing_use": "max_norm.governing",
    "graft_direction": "calculus.Grafted.execute",
    "group_threshold": "fixpoint._least",
    "growing_stack": "lipschitz_growth.blocks_product",
    "homogeneous_activation": "min_width._analyse",
    "leaky_slope": "activations.member",
    "margin_exponent": "assumptions.Assumptions.__post_init__",
    "mix_weight": "filter_transforms.AdEMAMix.__post_init__",
    "monotone_ranking": "selected_updates.row_keeping_use",
    "monotone_system": "fixpoint.check_monotone",
    "mse_window": "min_width._Chain._width",
    "nonnegative_eps": "torch_optim.EngineOptimizer._validate",
    "nonpositive_input": "primitives.act.input_regime",
    "nonpositive_share": "core.witness",  # Propagation refuses any ray with a positive built share
    "norm_epsilon": "primitives.norm.Norm.norm",
    "optimizer_betas": "calculus.check_betas",
    "positive_clip_threshold": "score_clip.ScoreClip.__init__",
    "positive_drop_keep": ("primitives.dropout.Dropout.dropout", "defn.mask.probability"),
    "positive_input_floor": "primitives.act.range_premises",
    "positive_total_exponent": "claims.lipschitz._residual_product",
    "power_direction": "calculus.Kronecker.also_reads",     # reads the power bound only at positive total power
    "rendered_beta": "torch_bridge.param_groups",
    "residual_epsilon": "primitives.residual.Residual.defn",
    "residual_input_lipschitz": "min_width._used_once",
    "rms_window": "min_width._UsedOnce.width",
    "rotation_input_moments": "measurable._uncorrelated",
    "route_capacity": "primitives.route.Route.route",
    "sinkhorn_epsilon": "primitives.sinkhorn.Sinkhorn.sinkhorn",
    "slice_flip_law": "measurable._sliced",
    "slow_beta_floor": ("filter_transforms.AdEMAMix.slow_beta", "filter_transforms.AdEMAMix.__post_init__",
                        "calculus.check_betas"),
    "sqrt_bracket": "claims.coefficient_certificates.atom_ok_sqrt",
    "step_refusal": "core.step_bound",     # growing or unsupported: nonnegative weights and divergence or a support gap
    "tangent_nondegenerate": "tangent.normal",
    "token_tail_parameter": "backward_scale._per_token",
    "unit_sinkhorn_columns": "primitives.sinkhorn.Sinkhorn.fixed_sums",
    "use_norm_bound": "max_norm.plan",
}
DATA_TYPES = {              # a bundle's type head -> why it restricts nothing about the engine's inputs
    "MeasureTheory.Measure": "universally bound: every measure is admissible; restrictions come as separate tagged hypotheses",
    "MeasurableSpace": "universally bound: every sigma-algebra is admissible; restrictions come as separate tagged hypotheses",
}
TAG = re.compile(r"(hp|hd|hr|hf)_(.+)")
LEDGER = ROOT / "tools" / "hypothesis_ledger.txt"


def tag_key(name: str) -> str:
    """A premise's name as a binder-name key: lowercased, every run of non-alphanumerics one `_`."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower())


COVERS = {"exact": ("upper", "lower"), "upper": ("upper",), "lower": ("lower",), None: ("upper", "lower")}


def side_premises(claim) -> dict[str, set[str]]:
    """The premise keys (`tag_key`) stated at some read of each side of a claim: its own on both, each credit row's
    conditions on the sides it covers, and the attained rows' readings on the lower side only."""
    out = {side: set(claim.premises) for side in ("upper", "lower")}
    for kind, conditions, _ in credit_rows(claim):
        for side in COVERS[kind]:
            out[side] |= set(conditions)
    out["lower"] |= {p.name for key, row in positivity.READINGS.items() if key[2] == claim.name for p in row}
    return {side: {tag_key(name) for name in names} for side, names in out.items()}


def served_sides(claim, theorem: str) -> set[str]:
    """The sides the credit rows listing a theorem cover (the claim's declared side when none does)."""
    rows = [kind for kind, _, theorems in credit_rows(claim) if f"TensorEngine.{theorem}" in (t for t, _ in theorems)]
    return {side for kind in rows or [credit_side(claim)] for side in COVERS[kind]}


def leaf_sides(claim, theorem: str, conclusion: Conclusion) -> set[str]:
    """The sides a conclusion serves: its marked or head side, else lower for the claim's `lower` theorem, else the
    claim's declared side (exact or undeclared: both)."""
    if conclusion.side in ("upper", "lower"):
        return {conclusion.side}
    if theorem == f"{claim.name}_lower_holds":
        return {"lower"}
    return {credit_side(claim)} if credit_side(claim) in ("upper", "lower") else {"upper", "lower"}


def read_ledger(path: Path = LEDGER) -> dict[str, int]:
    """Theorem -> its count of untagged hypotheses the ledger allows."""
    return {theorem: int(count) for line in path.read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#") for theorem, count in [line.split()]}


def check_hypotheses(statements, ledger: dict[str, int]) -> list[str]:
    """Each claim-theorem hypothesis (a `base` one of a scaling theorem aside) that maps to nothing: an unknown tag key,
    and a theorem whose untagged count differs from its ledger count; and each listed tag no hypothesis uses. An `hp_`
    tag must name a premise stated at some read of every side its hypothesis guards (`side_premises`, `leaf_sides`);
    a marked side must lie in the claim's declared one; a bundle of an `inhabited` index or a `DATA_TYPES` head needs
    no tag."""
    out, seen, used, data = [], set(), set(), set()
    for claim in CLAIMS.values():
        stated = side_premises(claim)
        tags = {"hp": stated["upper"] | stated["lower"], "hd": DEFINITION_TAGS.keys(),
                "hr": REGULARITY_TAGS.keys(), "hf": FACT_TAGS.keys()}
        for theorem in claim.theorems():
            seen.add(theorem)
            if (shape := statements.get(f"TensorEngine.{theorem}")) is None:
                out.append(f"{theorem}: not in the dump (a stale dump)")
                continue
            untagged = []
            allowed = served_sides(claim, theorem)
            out += [f"{theorem}: conclusion {c.leaf} is marked {c.side}, outside the sides {sorted(allowed)} its credit "
                    f"rows cover" for c in shape[1] if c.side in ("upper", "lower") and c.side not in allowed]
            for kind, binder, leaves, text in shape[0]:
                head = kind.removeprefix("bundle@") if kind.startswith("bundle@") else None
                if kind == "inhabited" or kind == "base" and theorem == claim.scaling_theorem:
                    continue
                if head in DATA_TYPES:
                    data.add(head)
                elif (tag := TAG.fullmatch(binder)) is None:
                    untagged.append(text)
                elif tag[2] not in tags[tag[1]]:
                    where = "declared by the claim" if tag[1] == "hp" else "listed"
                    out.append(f"{theorem}: `{binder}`: {tag[1]}_ key not {where}: {text}")
                else:
                    used.add((tag[1], tag[2]))
                    if tag[1] == "hp":      # a hypothesis in no conclusion's scope guards every leaf
                        guarded = set().union(*(leaf_sides(claim, theorem, c) for c in shape[1]
                                                if c.leaf in leaves or not leaves))
                        out += [f"{theorem}: `{binder}`: premise at no read of the {side} side it guards: {text}"
                                for side in sorted(guarded) if tag[2] not in stated[side]]
            allowed = ledger.get(theorem, 0)
            if len(untagged) > allowed:
                out.append(f"{theorem}: {len(untagged)} untagged hypotheses, the ledger allows {allowed}: "
                           f"{untagged[:3]}")
            elif len(untagged) < allowed:
                out.append(f"{theorem}: stale ledger entry {allowed}, {len(untagged)} untagged hypotheses left")
    out += [f"{theorem}: ledger entry of no claim theorem" for theorem in sorted(ledger.keys() - seen)]
    out += [f"{prefix}_{key}: listed, used by no hypothesis" for prefix, listed in
            (("hd", DEFINITION_TAGS), ("hr", REGULARITY_TAGS), ("hf", FACT_TAGS)) for key in listed
            if (prefix, key) not in used]
    out += [f"{head}: listed data type, used by no bundle" for head in DATA_TYPES if head not in data]
    return out


class Uses(NamedTuple):
    """The dump's `theorem` / `apply` lines: theorem -> (module, first line, the bridges of the roots other than
    itself that use it), theorem -> the theorems of its claim's area its proof applies; and every module's area."""
    theorems: dict[str, tuple[str, int, list[str]]]
    applies: dict[str, set[str]]
    areas: dict[str, str]


def read_uses(path: Path, areas: dict[str, str]) -> Uses:
    theorems, applies = {}, defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("theorem "):
            _, name, module, start, *groups = line.split()
            theorems[name] = (module, int(start), [g.replace("_", " ") for g in groups])
        elif line.startswith("apply "):
            _, name, applied = line.split()
            applies[name].add(applied)
    return Uses(theorems, dict(applies), areas)


def use_category(claim, area: str, category: str, uses: Uses, generated=None) -> str | None:
    """The engine bridge better than ``category`` that credits the claim via use, or None: the worst credit of its
    theorems. A theorem used by roots of better engine bridges (other than itself, so a claim is never credited for
    what it uses) counts for the best of them. Any other counts for the worst credit of the theorems of the claim's
    area its proof applies, looked through at any depth (a `_holds` theorem may wrap its area's lemmas in several
    layers, or in a definition: the dump sees through the area's definitions to the theorems their values apply);
    one applying none counts for nothing, so every piece of the proof must be used. Only when both give nothing does
    a theorem used by demoted roots count for `SERVES_DEMOTED`. Shared infrastructure (exponent algebra, op bridges)
    lies outside the area and carries no credit. Only generated modules take the certificate bridge
    (`line_categories`)."""
    generated = is_generated if generated is None else generated
    rank = ORDER.index
    memo: dict[str, str | None] = {}

    def credit(name: str) -> str | None:
        if name not in memo:
            module, _, groups = uses.theorems[name]
            bridged = _bridged(groups, module, generated)
            better = [g for g in bridged if g in ENGINE and rank(g) < rank(category)]
            applied = [] if better else [credit(t) for t in uses.applies.get(name, ())
                                         if uses.areas.get(uses.theorems[t][0]) == area]
            if better:
                memo[name] = min(better, key=rank)
            elif applied and None not in applied:
                memo[name] = max(applied, key=rank)
            elif any(g in DEMOTED for g in bridged) and rank(SERVES_DEMOTED) < rank(category):
                memo[name] = SERVES_DEMOTED
            else:
                memo[name] = None
        return memo[name]

    theorems = [f"TensorEngine.{t}" for t in claim.theorems()]
    for t in theorems:
        if t not in uses.theorems:
            raise SystemExit(f"the dump locates no declaration for the claim theorem {t}")
    credits = [credit(t) for t in theorems]
    return None if None in credits else max(credits, key=rank)


# ------------------------------------------------------------------------------------------------ attribution

def module_path(module: str) -> Path:
    return FORMAL.joinpath(*module.split(".")).with_suffix(".lean")


def is_generated(module: str) -> bool:
    if module.startswith(("TensorEngine.Generated.", "TensorEngine.Axioms.")) or module == "TensorEngine":
        return True
    path = module_path(module)
    return path.exists() and "GENERATED" in "".join(path.read_text(encoding="utf-8").splitlines()[:3])


def file_areas() -> dict[str, str]:
    """Lean module -> its named claim or research area under Proofs/, else the areas whose proof roots
    (Proofs/<A>.lean, and Proofs/<A><L>.lean per non-default library L) import it (transitively; "shared" if several),
    Rules/** -> "RuleModel", Ops / OpsReal -> "Ops", Core, Proofs/Core and what only Proofs/Core imports -> "Core"."""
    imports: dict[str, list[str]] = {}
    for path in (FORMAL / "TensorEngine").rglob("*.lean"):
        module = path.relative_to(FORMAL).with_suffix("").as_posix().replace("/", ".")
        imports[module] = re.findall(r"^import\s+(\S+)", path.read_text(encoding="utf-8"), re.M)
    owner: dict[str, set[str]] = defaultdict(set)
    stems = {proof_stem(area, library): area for area in AREAS for library in libraries(area)}
    for area in RESEARCH_AREA_REASONS:
        stems.setdefault(area, area)

    def reached(todo: list[str]) -> set[str]:
        seen = set()
        while todo:
            m = todo.pop()
            if m in seen or m not in imports:
                continue
            seen.add(m)
            todo += [i for i in imports[m] if i.startswith(("TensorEngine.Proofs.", "TensorEngine.Generated."))]
        return seen

    for area in AREAS:
        for library in libraries(area):
            for m in reached([f"TensorEngine.Proofs.{proof_module(area, library)}"]):
                owner[m].add(area)
    core = reached([module for module in imports if module.startswith("TensorEngine.Proofs.Core.")])
    out = {}
    for module in imports:
        parts = module.split(".")
        if parts[1] in ("Generated", "Axioms") and len(parts) > 2:
            out[module] = stems.get(parts[2], parts[2])
        elif parts[1] in ("Ops", "OpsReal"):
            out[module] = "Ops"
        elif parts[1] == "Rules":
            out[module] = "RuleModel"
        elif parts[1] == "Core" or parts[1:3] == ["Proofs", "Core"]:
            out[module] = "Core"        # the verified core (`tensor_engine.core`) and its soundness proofs
        elif parts[1] == "Proofs" and len(parts) > 2 and parts[2] in stems:
            out[module] = stems[parts[2]]
        elif module in OPEN_STATEMENTS:
            out[module] = "open statement"
        elif parts[1] == "Serves" or parts[1] == "Proofs" and parts[2:] == ["Common"]:
            out[module] = "Common"          # `Serves` holds the side markers every claim statement may use
        elif len(owner[module]) == 1:
            out[module] = next(iter(owner[module]))
        elif owner[module]:
            out[module] = "shared: " + ", ".join(sorted(owner[module]))
        elif module in core:
            out[module] = "Core"        # a lemma only the core's soundness proofs import
        else:
            out[module] = "-"
    out["TensorEngine.Ops"] = "Ops"
    return out


def _bridged(categories, module: str, generated) -> list[str]:
    """The categories a declaration of ``module`` takes: certificate only in a generated module."""
    return [c for c in categories if c != "certificate" or generated(module)]


def line_categories(deps, generated=None) -> dict[str, dict[int, str]]:
    """Module -> line -> the best category of the declarations covering it. Only generated modules (by default
    `is_generated`) take the certificate category: the hand-written modules a certificate imports are not credited."""
    generated = is_generated if generated is None else generated
    rank = {c: i for i, c in enumerate(ORDER)}
    lines: dict[str, dict[int, str]] = defaultdict(dict)
    for module, start, end, categories in deps:
        best = min(_bridged(categories, module, generated), key=rank.__getitem__, default="unreached")
        for line in range(start, end + 1):
            old = lines[module].get(line)
            if old is None or rank[best] < rank[old]:
                lines[module][line] = best
    return lines


# ------------------------------------------------------------------------------------------------ credit

def statement_key(claim) -> str:
    """A hash of the claim's Lean statements: what Lean's totality verdict (`total_claims`) is about."""
    texts = (claim.lean_identity, claim.lean_scaling or "", *claim.facts.values())
    return hashlib.sha256("\n".join(claim._fill(t) for t in texts).encode()).hexdigest()[:16]


def credit_text(total: dict[str, str]) -> str:
    """`CREDIT`'s source: by claim the engine computes from, its bridge (`claim_category`); ``total``: Lean's totality
    verdicts, by claim, with the `statement_key` each was found for. A verdict whose statements changed since is
    dropped, so its claim is undeclared until a train's Lean run (``--write``) finds it total again."""
    current = {name: key for name, key in sorted(total.items())
               if name in CLAIMS and statement_key(CLAIMS[name]) == key}
    readers, mentions = claim_reads(), claim_readers.mentions()
    bridges = {c.name: claim_category(c, area, readers[c.name], mentions.get(c.name, ()), total=frozenset(current))
               for area, module in AREAS.items() for c in module.CLAIMS
               if {_top(r) for r in readers.get(c.name, ())} - set(VALIDATION_MODULES)}
    return "\n".join([
        '"""Generated by `python -m tools.formalization_map --credit` (`tests/test_claim_credit.py` fails when stale): '
        'by claim',
        f'the engine computes from, its bridge (`tools/formalization_map.py`); {" and ".join(CREDITED)} are '
        'Lean-credited."""',
        "BRIDGES = {", *(f"    {name!r}: {bridge!r}," for name, bridge in sorted(bridges.items())), "}",
        "# the claims a train's Lean run found total (`formalization_map.total_claims`), with their statements' key",
        "TOTAL = {", *(f"    {name!r}: {key!r}," for name, key in current.items()), "}", ""])


# ------------------------------------------------------------------------------------------------ report

def report(deps_file: Path | None = None) -> tuple[str, frozenset[str]]:
    if deps_file is None:
        deps_file = Path(tempfile.gettempdir()) / "te_lean_decl_deps.txt"
        source = build_dump()
        run_lean(roots(frozenset()), deps_file, None, source=source)
        found = total_claims(read_statements(deps_file))
        run_lean(roots(found), deps_file, found, source=source)
    statements = read_statements(deps_file)
    by_statement = total_claims(statements)
    root_list = roots(by_statement)
    deps = read_deps(deps_file)
    model_roots = read_model_roots(deps_file)
    if mismatched := sidedness_mismatches(read_one_sided_roots(deps_file)):
        raise SystemExit(f"Lean finds these claims' conclusions one-sided; declare `bounds`: {mismatched}")
    lines = line_categories(deps)
    areas = file_areas()
    readers, mentions = claim_reads(), claim_readers.mentions()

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
    demoted = {c: sum(v[c] for v in table.values()) for c in (ONE_SIDED, CONDITIONAL, UNDECLARED)}
    with_tp = engine + sum(v["TP"] for v in table.values())
    generated_total = sum(sum(v.values()) for v in generated.values())
    generated_certificates = sum(v["certificate"] for v in generated.values())
    claims = [c for module in AREAS.values() for c in module.CLAIMS]
    uses = read_uses(deps_file, areas)
    credits = {c.name: claim_bridge(c, area, readers.get(c.name, ()), model_roots, uses, mentions.get(c.name, ()),
                                    total=by_statement)
               for area, module in AREAS.items() for c in module.CLAIMS}

    def bridge(area, c):
        return credits[c.name][0]

    if dead := {a for a in RESEARCH_AREA_REASONS if a in AREAS
                and any(bridge(a, c) in ENGINE for c in AREAS[a].CLAIMS)}:
        raise SystemExit(f"research reasons for areas with an engine bridge (remove them): {sorted(dead)}")
    if wrong := [c.name for c in claims if (b := credits[c.name][0]) in ENGINE and _demoted(c, b, by_statement) != b]:
        raise SystemExit(f"engine bridges on claims that are demoted: {wrong}")

    def read(area, c):          # computed from by the engine itself (conditional or not), not credited via a use
        return bool({_top(r) for r in readers.get(c.name, ())} - set(VALIDATION_MODULES))

    read_claims = [c for area, module in AREAS.items() for c in module.CLAIMS if read(area, c)]
    credited = [c for c in read_claims if credits[c.name][0] in ("rule", "executor")]
    out = ["**Headlines (hand-written declaration lines reachable from the corresponding roots):**",
           f"- **single-source (claims the engine computes from, credited): {100 * single_source / total:.0f}%** "
           f"({single_source} of {total} lines); **claims: {len(credited)} credited of the {len(read_claims)} the "
           f"engine computes from** ({len(claims)} in all).",
           f"- **rule model (the Lean model and the theorems whose statements are about it), tied to `rules.py` by a "
           f"differential test (sampled, not proved): "
           f"{100 * rule_model / total:.0f}%** ({rule_model} of {total} lines).",
           f"The line volume is dominated by a few large files. All bridge figures describe code reachable from "
           f"roots, not a fraction of engine behavior proved. The five engine-related bridges total "
           f"{100 * engine / total:.0f}%; {100 * with_tp / total:.0f}% including TP. Generated Lean is not counted "
           f"in those hand-written shares: {generated_total} lines, of which {generated_certificates} are "
           f"verified by a certificate bridge.",
           *(f"- **{c} (demoted from the engine bridges): {100 * n / total:.0f}%** ({n} of {total} lines; "
             f"{sum(credits[x.name][0] == c for x in claims)} claims)." for c, n in demoted.items()), ""]

    out += ["### Volume by bridge", "", "| bridge | lines | share | what ties it to the engine |", "|---|---:|---:|---|"]
    for c in ORDER:
        n = sum(v[c] for v in table.values())
        out.append(f"| {c} | {n} | {100 * n / total:.1f}% | {BRIDGE_TEXT[c]} |")
    out.append("")

    out += ["### Per area", "",
            "Lines are the lines hand-written declarations span (their doc comments included; file headers, section comments and imports excluded); a line counts for the best "
            "bridge of the roots that use it. One-sided, conditional, undeclared: the lines only such roots reach. Claims: "
            "computed from by the engine (demoted included) / total. Readers: the engine modules whose code computes "
            "from one of the area's claims.", "",
            "| area | lines | verifies engine | one-sided | conditional | undeclared | main bridge | claims read | readers | "
            "generated lines (bridged) |",
            "|---|---:|---:|---:|---:|---:|---|---:|---|---:|"]
    for area in sorted(table, key=lambda a: -sum(table[a].values())):
        counts = table[area]
        n = sum(counts.values())
        eng = sum(counts[c] for c in ENGINE)
        main = max(ORDER, key=lambda c: (counts[c], -ORDER.index(c)))
        module = AREAS.get(area)
        if module is not None:
            claims_read = f"{sum(read(area, c) for c in module.CLAIMS)} / {len(module.CLAIMS)}"
            tops = sorted({_top(r) for c in module.CLAIMS for r in readers.get(c.name, ())})
            reader_text = ", ".join(tops) if tops else "-"
        else:
            claims_read, reader_text = "-", "-"
        out.append(f"| {area} | {n} | {100 * eng / n:.0f}% | {100 * counts[ONE_SIDED] / n:.0f}% | "
                   f"{100 * counts[CONDITIONAL] / n:.0f}% | {100 * counts[UNDECLARED] / n:.0f}% | {main} | "
                   f"{claims_read} | {reader_text} | "
                   f"{sum(generated[area].values())} ({generated[area]['certificate']}) |")
    out.append("")

    out += ["### Claims by bridge", "",
            "Every claim's category (the bridge its `_holds` theorems count for). *(via use)*: the claim's own "
            "category (who reads it, or its statement) is worse, but every theorem of the claim is used by roots of "
            "that bridge (other than itself), or decomposes, through the theorems of its area its proof applies "
            "(through its area's definitions too), into theorems that are; so it verifies part of those roots' engine "
            "computation. Nothing in the engine computes from `named`, `cited` and `research` claims; `one-sided`, "
            "`conditional` and `undeclared` ones are demoted from an engine bridge.", ""]
    by_cat: dict[str, list[str]] = defaultdict(list)
    for area, module in AREAS.items():
        for c in module.CLAIMS:
            category, via_use = credits[c.name]
            by_cat[category].append(f"`{area}.{c.name}`" + (" *(via use)*" if via_use else ""))
    for c in ORDER:
        if by_cat.get(c):
            via = sum(n.endswith("*(via use)*") for n in by_cat[c])
            out.append(f"- **{c}** ({len(by_cat[c])}{f', {via} via use' if via else ''}): " + ", ".join(by_cat[c]))
    out.append("")
    out += totality_section(statements, by_statement, credits)
    out += model_statement_section(root_list, model_roots)
    out += flags(bridge)
    return "\n".join(out) + "\n", by_statement


def totality_section(statements, total: frozenset[str], credits) -> list[str]:
    """The claims without declared ``bounds``: those Lean finds total, and why each `undeclared` one is not."""
    area_of = {c.name: area for area, module in AREAS.items() for c in module.CLAIMS}
    out = ["### Claims without declared bounds", "",
           "Such a claim is read as exact, so it can take an engine bridge, only when Lean finds it total: no theorem "
           "of the claim restricts an input (a `Prop` or proof-bundling binder, a restricting library type, a class "
           "on a term, an unused index binder) and each concludes only " + ", ".join(f"`{h}`" for h in EXACT_HEADS)
           + ", not an equation of predicates or an equivalence with a non-total side. Total means no restricted "
           "input, not that the conclusion pins the engine's reading (junk values such as `x / 0` make some equations "
           "hold by default). In the scaling theorem a closed lower bound "
           "(`0 < N`) on the scale, its first binder, is allowed when the conclusions use it only as the base of real "
           "powers. Read from the statement, through `∧` and the project definitions at its head; what that does not "
           "decide (an `∃`, a `let`, an opaque predicate) leaves the claim `undeclared`.", "",
           f"- **total** ({len(total)}): " + ", ".join(f"`{area_of[n]}.{n}`" for n in area_of if n in total)]
    reasons: dict[str, list[str]] = defaultdict(list)
    for name, area in area_of.items():
        if credits[name][0] == UNDECLARED:
            reason, detail = not_total(CLAIMS[name], statements)
            reasons[reason].append(f"`{area}.{name}` (`{detail if len(detail) <= 60 else detail[:59] + '…'}`)")
    out += [f"- **`undeclared` for {reason}** ({len(found)}): " + ", ".join(found) for reason, found in reasons.items()]
    return out + [""]


def model_statement_section(root_list, model_roots: set[str]) -> list[str]:
    """Which theorem roots the statement test (`lean_decl_deps.lean`) found to be about the rule model, by area."""
    kind: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])      # (area, kind) -> [about the model, all]
    for root, category, area in root_list:
        if area == "-":
            continue
        key = (area, "extra theorems" if category == "extra" else "claim theorems")
        kind[key][1] += 1
        kind[key][0] += root in model_roots
    out = ["### Theorems whose statement is about the rule model", "",
           "Found by Lean, not by area name: a theorem root counts when its statement (through the definitions it "
           "mentions) mentions a function of the evaluator: a definition taking arguments in the import closure of "
           "`" + "`, `".join(m.removeprefix("TensorEngine.") for m in MODEL_EVALUATOR) + "` (rules.py and "
           "solve.evaluate's sweep, not the example graphs), outside the exponent algebra `"
           + MODEL_ALGEBRA.removeprefix("TensorEngine.") + "`; structure fields and instances excluded. Literal "
           "tables (an example's expected values), data and exponent arithmetic do not count. What such a root uses "
           "counts as rule model too. Areas with at least one such root:", "",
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


def held_stateds() -> dict[str, list[str]]:
    """Stated name -> the module constants and class ``assumes`` that hold it, found by importing every module."""
    import tensor_engine
    from tensor_engine.assumptions import Stated
    found: dict[str, list[str]] = defaultdict(list)
    for info in pkgutil.walk_packages(tensor_engine.__path__, "tensor_engine."):
        if info.name.startswith("tensor_engine.claims"):
            continue
        module = importlib.import_module(info.name)
        label = info.name.removeprefix("tensor_engine.")
        for name, value in vars(module).items():
            if isinstance(value, Stated):
                found[value.name].append(f"{label}.{name}")
            if isinstance(value, type) and value.__module__ == info.name:
                declared = vars(value).get("assumes", ())
                for item in declared if isinstance(declared, (tuple, list)) else ():
                    if isinstance(item, Stated):
                        found[item.name].append(f"{label}.{name}.assumes")
    return found


def _literal_names(node, constants: dict[str, str]) -> list[str]:
    """The names a `Stated` name argument can take, read statically: a literal, both branches of a conditional, or an
    f-string's literal prefix (module-level string constants count as literal) marked by `PREFIX_MARK`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.Name) and node.id in constants:
        return [constants[node.id]]
    if isinstance(node, ast.IfExp):
        return _literal_names(node.body, constants) + _literal_names(node.orelse, constants)
    if isinstance(node, ast.JoinedStr):
        prefix = ""
        for part in node.values:
            if isinstance(part, ast.Constant):
                prefix += part.value
            elif isinstance(part.value, ast.Name) and part.value.id in constants:
                prefix += constants[part.value.id]
            else:
                return [prefix + PREFIX_MARK] if prefix else []
        return [prefix]
    return []


class _StatedCalls(ast.NodeVisitor):
    """Every ``Stated(...)`` call of a module: (names, site label, special cases, entailment claims), and
    the labels of the calls whose name is computed. A site is labelled by its enclosing definitions, or by the module or
    class constant it is assigned to."""

    def __init__(self, label: str, constants: dict[str, str]):
        self.scope, self.constants, self.in_function = [label], constants, False
        self.calls: list[tuple[list[str], str, tuple[str, ...], tuple[str, ...]]] = []
        self.computed: list[str] = []

    def _enter(self, node, name: str, function: bool) -> None:
        outer = self.in_function
        self.scope.append(name)
        self.in_function = outer or function
        self.generic_visit(node)
        self.scope.pop()
        self.in_function = outer

    def visit_FunctionDef(self, node):
        self._enter(node, node.name, True)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self._enter(node, node.name, False)

    def visit_Assign(self, node):
        targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
        if not self.in_function and len(targets) == 1 and isinstance(targets[0], ast.Name):
            self._enter(node, targets[0].id, False)
        else:
            self.generic_visit(node)

    visit_AnnAssign = visit_Assign

    def _special_cases(self, node) -> tuple[str, ...]:
        """The claims of a literal ``special_cases``; ValueError on any other form."""
        try:
            return tuple(ast.literal_eval(node))
        except ValueError:
            raise ValueError(f"{'.'.join(self.scope)}: a Stated's special_cases is a literal tuple of claim names")

    def _entailment_claims(self, node) -> tuple[str, ...]:
        """The claims of a literal ``entails=((child, "claim"), ...)``; ValueError on any other form."""
        if node is None:
            return ()
        pairs = getattr(node, "elts", None)
        literal = pairs is not None and all(isinstance(p, ast.Tuple) and len(p.elts) == 2
                                            and isinstance(p.elts[1], ast.Constant)
                                            and isinstance(p.elts[1].value, str) for p in pairs)
        if not literal:
            raise ValueError(f"{'.'.join(self.scope)}: a Stated's entails is a literal tuple of (child, claim name)")
        return tuple(p.elts[1].value for p in pairs)

    def visit_Call(self, node):
        called = getattr(node.func, "id", getattr(node.func, "attr", None))
        factory = next((args for site, args in STATED_FACTORIES.items() if site.rpartition(".")[2] == called), None)
        if factory is not None:
            names = [n + " at " + PREFIX_MARK for n in _literal_names(node.args[factory], self.constants)]
            if not names:
                raise ValueError(f"{'.'.join(self.scope)}: a {called} call's family is not literal")
            self.calls.append((names, ".".join(self.scope), (), ()))
        elif called == "Stated" and ".".join(self.scope) not in STATED_FACTORIES:
            keywords = {k.arg: k.value for k in node.keywords}
            name = node.args[0] if node.args else keywords["name"]
            names = _literal_names(name, self.constants)
            if names:
                special = self._special_cases(keywords["special_cases"]) if "special_cases" in keywords else ()
                entails = self._entailment_claims(keywords.get("entails"))
                self.calls.append((names, ".".join(self.scope), special, entails))
            else:
                self.computed.append(".".join(self.scope))
        self.generic_visit(node)


def stated_sites() -> tuple[dict[str, dict], list[str]]:
    """Every stated assumption of the engine -> {"sites", "rests", "special_cases", "entails"}: the static scan of
    every ``Stated(...)`` call in tensor_engine whose name is literal (`_literal_names`), joined with the constants and
    class ``assumes`` holding one (`held_stateds`), and with the claims resting on it (`_resting`). And the sites of
    the calls whose name is computed."""
    calls, computed = _source_scan(ROOT / "tensor_engine")
    computed = list(computed)
    sites = _sites(calls)
    for name, holders in held_stateds().items():
        sites.setdefault(name, {"sites": [], "rests": [], "special_cases": [], "entails": []})["sites"] += holders
    for name, resting in _resting(CLAIMS.values()).items():
        sites[name]["rests"] += resting
    for info in sites.values():
        info["sites"] = list(dict.fromkeys(info["sites"]))
        info["rests"] = list(dict.fromkeys(info["rests"]))
    return sites, computed


@functools.cache
def _source_scan(package: Path) -> tuple[tuple, tuple]:
    """The ``Stated(...)`` calls of ``package``'s sources and the sites of those whose name is computed, scanned once
    a process (`stated_sites` runs per claim)."""
    computed, calls = [], []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        constants = {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                     for t in node.targets if isinstance(t, ast.Name)}
        visitor = _StatedCalls(".".join(path.relative_to(package).with_suffix("").parts), constants)
        visitor.visit(tree)
        computed += visitor.computed
        calls += visitor.calls
    return tuple(calls), tuple(computed)


def _sites(calls) -> dict[str, dict]:
    """Stated name -> its sites, special cases and entailment claims (``rests``: filled by `stated_sites`)."""
    sites: dict[str, dict] = defaultdict(lambda: {"sites": [], "rests": [], "special_cases": [], "entails": []})
    for names, site, special, entails in calls:
        for name in names:
            sites[name]["sites"].append(site)
            sites[name]["special_cases"] += special
            sites[name]["entails"] += entails
    for info in sites.values():
        for key in ("special_cases", "entails"):
            info[key] = list(dict.fromkeys(info[key]))
    return dict(sites)


def _resting(claims) -> dict[str, list[str]]:
    """Premise name -> the claims whose `Claim.rests` name it, and a per-op family's (`claims.rests.by_family`) under
    its `<family> at …` name."""
    out: dict[str, list[str]] = defaultdict(list)
    for claim in claims:
        for entry in claim.rests:
            out[entry.name].append(claim.name)
    for claim, family in rests.by_family():
        out[f"{family} at {PREFIX_MARK}"].append(claim)
    return dict(out)


def claim_reads() -> dict[str, tuple[str, ...]]:
    """`claim_readers.readers`, plus `Stated.deduplicates` for each claim a ``Stated(entails=...)`` names
    (`stated_sites`): its proof decides which stated assumptions a derivation drops."""
    found = dict(claim_readers.readers())
    for claim in {claim for info in stated_sites()[0].values() for claim in info["entails"]}:
        found[claim] = (*found.get(claim, ()), "assumptions.Stated.deduplicates")
    return found


def _stated_conditions(sites: dict[str, dict], claims) -> dict[str, tuple[str, ...]]:
    """Claim -> the `Stated`s its `Claim.rests` name. None is discharged: a `Stated`'s evidence (`Stated.rung`)
    is at best claims it references, whose setting is not checked to cover the use; a check is empirical and an
    irreducible input a user's fact.
    Per claim, not per read: a premise some use states makes the claim conditional, even where other uses decide it
    (`Decided` DERIVED, recorded on the derivation, e.g. vanishing Z-dot on a weight independent of its input)."""
    out: dict[str, list[str]] = {claim.name: [] for claim in claims}
    for name, info in sites.items():
        for claim in info["rests"]:
            out[claim].append(name)
    return {name: tuple(dict.fromkeys(found)) for name, found in out.items()}


@cache
def stated_conditions() -> dict[str, tuple[str, ...]]:
    """`_stated_conditions` of the engine's Stateds (`stated_sites`) and claims."""
    return _stated_conditions(stated_sites()[0], CLAIMS.values())


def conditions(claim) -> tuple[str, ...]:
    """What a claim's engine reading rests on that no use discharges: its own conditions, as the credit table lists
    them (`lean_credit.own_conditions`), and `stated_conditions`."""
    return tuple(dict.fromkeys(own_conditions(claim) + stated_conditions().get(claim.name, ())))


def claim_conditions() -> dict[str, tuple[str, ...]]:
    return {name: conditions(claim) for name, claim in CLAIMS.items()}


DECIDERS = ("Decided", "decide")     # the calls that record a decided obligation


def _calls_decider(node) -> bool:
    return any(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) in DECIDERS
               for n in ast.walk(node))


def _references(tree, idents: set[str]) -> tuple[set[str], set[str]]:
    """The identifiers of ``idents`` this module (stated, decided): uses inside a `Decided` / `decide` call (or a
    comprehension building them from it) name a decided obligation; any other use, such as placing one in a stated
    list, states it."""
    stated: set[str] = set()
    decided: set[str] = set()

    def names_decision(node, ancestors) -> bool:
        for a in ancestors:
            if isinstance(a, ast.Call) and _calls_decider(a) and any(node in ast.walk(x) for x in
                                                                     (*a.args, *(k.value for k in a.keywords))):
                return True
            if isinstance(a, (ast.ListComp, ast.SetComp, ast.GeneratorExp)) and _calls_decider(a.elt) \
                    and any(node in ast.walk(g.iter) for g in a.generators):
                return True
        return False

    def visit(node, ancestors):
        ident = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else None
        if ident in idents and not isinstance(getattr(node, "ctx", None), ast.Store):
            (decided if names_decision(node, ancestors) else stated).add(ident)
        for child in ast.iter_child_nodes(node):
            visit(child, (*ancestors, node))
    visit(tree, ())
    return stated, decided


def decided_only_in(trees: list, sites: dict[str, dict]) -> frozenset[str]:
    """The stated names of ``sites`` that nothing in ``trees`` states: each is held by module constants only, and
    every use of those constants names a decided obligation (`_references`), at least one. They are `Decided`
    records, not assumptions."""
    held: dict[str, list[str]] = {}
    for tree in trees:
        constants = {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
                     for t in node.targets if isinstance(t, ast.Name)}
        for node in tree.body:
            value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
            if isinstance(value, ast.Call) and getattr(value.func, "id", getattr(value.func, "attr", None)) == "Stated":
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                keywords = {k.arg: k.value for k in value.keywords}
                held[target.id] = _literal_names(value.args[0] if value.args else keywords["name"], constants)
    found = [_references(tree, set(held)) for tree in trees]
    stated = set().union(*(f[0] for f in found))
    decided = set().union(*(f[1] for f in found)) - stated
    out = set()
    for name, info in sites.items():
        owners = [ident for ident, names in held.items() if name in names]
        if owners and {x.rpartition(".")[2] for x in info["sites"]} == set(owners) and set(owners) <= decided:
            out.add(name)
    return frozenset(out)


@cache
def decided_only() -> frozenset[str]:
    """`decided_only_in` over the engine's package."""
    package = ROOT / "tensor_engine"
    return decided_only_in([ast.parse(path.read_text(encoding="utf-8")) for path in sorted(package.rglob("*.py"))],
                           stated_sites()[0])


def rule_gaps() -> dict[str, str]:
    """Primitive kind or transform name -> its label, for every primitive / transform none of whose functions or rule
    language computes from a claim (a claim it only lists in ``claims`` does not count)."""
    from tensor_engine import calculus
    from tensor_engine.primitives import PRIMITIVES
    labels = {label for found in claim_readers.readers().values() for label in found}

    def reads(prefix: str, cls: type, module_level: bool) -> bool:
        """A label inside ``cls``, or (``module_level``) a function of its module (not another class of it)."""
        module = sys.modules[cls.__module__]
        return any(label.startswith(f"{prefix}.{cls.__name__}.") or module_level and label.rpartition(".")[0] == prefix
                   and inspect.isfunction(getattr(module, label.rpartition(".")[2], None)) for label in labels)

    out = {}
    for kind, primitive in sorted(PRIMITIVES.items()):
        cls = type(primitive)
        prefix = cls.__module__.removeprefix("tensor_engine.")
        if not reads(prefix, cls, True):
            out[kind] = f"primitive `{kind}` ({prefix})"
    for cls in calculus._TRANSFORMS:
        if not cls.__module__.startswith("tensor_engine."):
            continue        # a test's own transform subclass, registered when its module is imported
        prefix = cls.__module__.removeprefix("tensor_engine.")
        if not reads(prefix, cls, False):
            out[cls.__name__] = f"transform `{cls.__name__}` ({prefix})"
    return out


def uncredited_area_reason(area: str, categories: list[str]) -> str:
    """An audited research disposition, or the explicit fail-closed reason for demoted engine bridges."""
    if area in RESEARCH_AREA_REASONS:
        return RESEARCH_AREA_REASONS[area]
    demoted = [c for c in (*DEMOTED, SERVES_DEMOTED, UNRESOLVED) if c in categories]
    if not demoted:
        raise ValueError(f"{area}: no audited reason for an area with no engine bridge")
    return "engine bridges demoted: " + "; ".join(f"{c}: {BRIDGE_TEXT[c]}" for c in demoted) + \
        "; remaining claims have no engine bridge"


def flags(bridge) -> list[str]:
    """Things the engine relies on that nothing proves: stated assumptions (grouped by what is proved about them),
    primitives / transforms whose rule code reads no claim. And proved areas nothing relies on. ``bridge(area,
    claim)``: the claim's published bridge."""
    out = ["### Flags: the engine relies on it, nothing proves it", ""]
    area_of = {c.name: (area, c) for area, module in AREAS.items() for c in module.CLAIMS}

    def linked(names):
        return ", ".join(f"`{area_of[n][0]}.{n}` ({bridge(*area_of[n])})" for n in names)

    sites, computed = stated_sites()
    only_decided = decided_only()
    groups: dict[str, list[str]] = defaultdict(list)
    for name in sorted(sites):
        info = sites[name]
        links = "".join(f"; {label}: {linked(info[key])}" for key, label in
                        (("rests", "consequence proved"), ("special_cases", "special case proved"),
                         ("entails", "entailment proved")) if info[key])
        line = (f"- {name} — {ASSUMPTION_DISPOSITIONS[name]}{links}. At "
                + ", ".join(f"`{s}`" for s in info["sites"]))
        group = ("e" if name in only_decided else "d" if name in OUTSIDE_THE_DERIVATION else "a" if info["rests"] else
                 "b" if info["special_cases"] else "c")
        groups[group].append(line)
    out += ["**Stated assumptions** (`assumptions.Stated`: every `Stated(...)` built with a literal name in "
            "`tensor_engine`, a name ending in " + PREFIX_MARK + " is an f-string's literal prefix; and the constants "
            "and class `assumes` holding one), with their audited disposition, the claims linked to them "
            "(`Claim.rests` / `Stated.special_cases`, with each claim's bridge; neither discharges the assumption) and "
            "where they are built or held.", ""]
    for key, title in (("a", "Explicit assumption, its consequence proved given it (a special case too where listed)"),
                       ("b", "Explicit assumption, only a special case proved"),
                       ("c", "Explicit assumption, nothing proved"),
                       ("d", "Not a derivation rule's assumption: diagnostic, executor or validation statements and "
                             "solver obligations checked on the derived point"),
                       ("e", "Not an assumption: only a decided obligation (`Derivation.decided`) names it, nothing "
                             "states it")):
        out += [f"*({key}) {title}* ({len(groups[key])}):", "", *groups[key], ""]
    out += ["`Stated(...)` calls whose name is computed (they rebuild serialised assumptions): "
            + ", ".join(f"`{s}`" for s in dict.fromkeys(computed)), ""]

    out += ["**Rule code intentionally requiring no claim:**", ""]
    out += [f"- {label} — {INTENTIONAL_RULE_GAPS[key]}" for key, label in rule_gaps().items()] or ["- none"]
    out.append("")

    out += ["### Flags: proved, nothing relies on it", "",
            "Areas none of whose claims verifies an engine computation (rule, executor or rule model), with where "
            "their claims are used instead:", ""]
    for area, module in AREAS.items():
        cats = [bridge(area, c) for c in module.CLAIMS]
        if not any(c in ENGINE for c in cats):
            summary = ", ".join(f"{c} {cats.count(c)}" for c in ORDER if c in cats)
            out.append(f"- **{area}** ({len(cats)} claims: {summary}) — {uncredited_area_reason(area, cats)}")
    out.extend(f"- **{area}** (proofs only) — {reason}" for area, reason in RESEARCH_AREA_REASONS.items()
               if area not in AREAS)
    out += ["", "### Open statements: stated, proof `sorry`, not credited", ""]
    out += [f"- `{module}.{theorem}` — {what}" for module, (theorem, what) in OPEN_STATEMENTS.items()]
    out.append("")
    return out


# ------------------------------------------------------------------------------------------------ credit order

ORDER_BEGIN = "<!-- BEGIN CREDIT ORDER (python -m tools.formalization_map --credit-order --update FILE) -->"
ORDER_END = "<!-- END CREDIT ORDER -->"
RELEASE_WEIGHT = 3      # the release models' mean share counts three times the derivation grid's
ORDER_LENGTH = 30


def grid_shares() -> dict[str, dict[str, float]]:
    """By derivation-grid graph, each uncredited claim's share of the coefficients that read it, averaged over the
    graph's cases (the golden's ``verified`` and ``uncredited`` lines, `tools/behaviour_dump.py`)."""
    from tools.behaviour_dump import DERIVATION
    from tests.derivation_grid import GRAPHS
    out = {}
    for graph in GRAPHS:
        cases, total = [], None
        for line in (DERIVATION / f"{graph}.txt").read_text(encoding="utf-8").splitlines():
            if line.startswith("=== "):
                total = None
            elif line.startswith("verified: ") and total is None:      # the case's first rules, the counted ones
                total = sum(int(part.split()[0]) for part in line.removeprefix("verified: ").split(", "))
            elif line.startswith("uncredited: "):
                found = (part.rsplit(" ", 1) for part in line.removeprefix("uncredited: ").split(", ") if part)
                cases.append({claim: int(n) / total for claim, n in found})
        if not cases:
            raise SystemExit(f"{graph}'s golden has no uncredited lines: python tools/behaviour_dump.py derivation "
                             "--update")
        out[graph] = {claim: sum(case.get(claim, 0) for case in cases) / len(cases)
                      for claim in set().union(*cases)}
    return out


def release_rules() -> dict[str, dict]:
    """The release models' rules under Adam (`tests.known_misses.RELEASE_MODELS`), rendered as the engine arm renders
    them (`arms.engine_training`), their listed misses applied (`verification.failed`): the demos' dense Llama at the
    proxy (as its predictions trace it), and each release replica (`tests.coverage_replica.MODELS`, at its reduced form)
    along its trace axes. Expensive (minutes, gigabytes)."""
    import torch
    from experiments.demos.predictions import TRACE_SEQ, proxy_config
    from experiments.demos.plan import VARIANTS
    from experiments.models.frontier import REDUCED
    from experiments.release import arms
    from tensor_engine import ADAM, MultiplierFree, derive_for, parameterize, trace
    from tensor_engine.objectives import CROSS_ENTROPY
    from tensor_engine.verification import failed
    from tests.coverage_replica import MODELS
    from tests.known_misses import RELEASE_MODELS, model_misses
    out = {}
    for variant in VARIANTS:
        out[f"llama {variant}"] = arms.derived(proxy_config(variant, seq=TRACE_SEQ))[2]
        arms._cached_engine.cache_clear()        # a proxy trace holds gigabytes: one at a time
    for model in MODELS:
        rep = REDUCED[model]
        torch.manual_seed(0)
        traced = trace(rep.build, lambda m: (torch.randint(0, 256, (2, rep.seq)),), None, {"idx": "BT"},
                       axes=rep.trace_axes, objective=CROSS_ENTROPY)     # its logits' loss, as `arms.derived` declares
        d = derive_for(traced.graph, ADAM)
        out[model] = parameterize(d, ADAM, MultiplierFree(), training=arms.engine_training(d))   # as the demos
    if set(out) != set(RELEASE_MODELS):
        raise SystemExit(f"release models {sorted(out)} are not the known-miss list's {RELEASE_MODELS}")
    return {model: failed(rules, model_misses(model)) for model, rules in out.items()}


def credit_order(grid: dict[str, dict[str, float]], release: dict[str, dict]) -> tuple[list[str], list[str]]:
    """(the ranked table of the uncredited claims, the release models' verification summaries): a claim's score is
    its mean share of the coefficients that read it, the release models' weighted `RELEASE_WEIGHT` to the grid's 1."""
    from tensor_engine.verification import counts, uncredited_counts
    release_shares = {}
    for model, rules in release.items():
        coefficients = sum(len(rule.verification) for rule in rules.values())
        release_shares[model] = {claim: n / coefficients for claim, n in uncredited_counts(rules).items()}
    mean = lambda shares, claim: sum(s.get(claim, 0) for s in shares.values()) / len(shares)  # noqa: E731
    claims = set().union(*grid.values(), *release_shares.values())
    score = {c: (RELEASE_WEIGHT * mean(release_shares, c) + mean(grid, c)) / (RELEASE_WEIGHT + 1) for c in claims}
    ranked = sorted(claims, key=lambda c: (-score[c], c))[:ORDER_LENGTH]
    table = ["| # | claim | bridge | release share | grid share |", "|---:|---|---|---:|---:|",
             *(f"| {i} | `{c}` | {credit.BRIDGES.get(c, 'reads no claim' if c.endswith(' rules') else 'no record')} | "
               f"{mean(release_shares, c):.2f} | "
               f"{mean(grid, c):.2f} |" for i, c in enumerate(ranked, 1))]
    return table, [f"**{model}**: {counts(rules)}" for model, rules in release.items()]


def published(doc: Path) -> str:
    """The published generated block, without its stamp (a block with none was not written by ``--write``)."""
    block = doc.read_text(encoding="utf-8").split(BEGIN, 1)[1].split(END, 1)[0]
    if not block.lstrip().startswith(STAMP):
        raise SystemExit(f"{doc.name}'s generated block has no stamp: an integration train writes it with --write")
    return block.lstrip().split("\n", 1)[1]


def require_clean() -> None:
    """``--write`` stamps the commit it describes (a ``--deps`` dump belongs outside the tree)."""
    if dirty := subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout:
        raise SystemExit(f"--write stamps the commit it describes; commit or stash first:\n{dirty}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", type=Path, metavar="MAP", help="update MAP's generated block (train step)")
    mode.add_argument("--check", type=Path, metavar="MAP", help="fail if MAP's generated block is stale")
    mode.add_argument("--credit", action="store_true",
                      help=f"rewrite {CREDIT.name} from the claims and its recorded totality verdicts (no Lean)")
    mode.add_argument("--credit-order", action="store_true",
                      help="rank the uncredited claims by the coefficients reading them (derives the release models: "
                           "minutes, gigabytes)")
    parser.add_argument("--deps", type=Path, help="reuse a tools/lean_decl_deps.lean dump instead of running Lean")
    parser.add_argument("--update", type=Path, metavar="FILE", help="with --credit-order: write it into FILE's block")
    args = parser.parse_args()
    if args.credit:
        CREDIT.write_text(credit_text(credit.TOTAL), encoding="utf-8", newline="\n")
        print(f"wrote {CREDIT}")
        return
    if args.credit_order:
        table, summaries = credit_order(grid_shares(), release_rules())
        block = "\n".join(["", *table, "", "Release models, coefficients per level (Adam; conformance-failed "
                           "from the listed misses only):", "",
                           *(f"- {line}" for line in summaries), ""])
        if args.update:
            head, rest = args.update.read_text(encoding="utf-8").split(ORDER_BEGIN, 1)
            args.update.write_text(f"{head}{ORDER_BEGIN}\n{block}\n{ORDER_END}{rest.split(ORDER_END, 1)[1]}",
                                 encoding="utf-8", newline="\n")
        print(block)
        return
    if args.write:
        require_clean()
    text, total = report(args.deps)
    fresh = credit_text({name: statement_key(CLAIMS[name]) for name in total})
    if args.check:
        if published(args.check).strip() != text.strip():
            raise SystemExit(f"{args.check.name} is stale: an integration train regenerates it with --write")
        if CREDIT.read_text(encoding="utf-8") != fresh:
            raise SystemExit(f"{CREDIT.name} differs from Lean's totality verdicts: an integration train rewrites it "
                             "with --write")
        print(f"{args.check.name} and {CREDIT.name} are current")
    elif not args.write:
        print(text)
    else:
        require_clean()     # the Lean run takes ~20 min: the tree must still be the stamped commit
        commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        head, rest = args.write.read_text(encoding="utf-8").split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        args.write.write_text(f"{head}{BEGIN}\n\n{STAMP} `{commit}`.\n\n{text}\n{END}{tail}", encoding="utf-8",
                       newline="\n")
        CREDIT.write_text(fresh, encoding="utf-8", newline="\n")
        print(f"wrote {args.write} and {CREDIT}")


if __name__ == "__main__":
    main()
