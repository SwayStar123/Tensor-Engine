"""The engine's primitive claims, in one place: used by the rules and exported to Lean.

Every scaling rule is built from a few exact finite-size identities. Each `Claim` (`core.py`) holds:
  * the identity in words (``statement``);
  * its exponent reading: the output's scale exponent as a max of linear forms in named input
    exponents (``terms``), and any exact constants (``constants``). The rules compute from these,
    never from literals of their own;
  * Lean 4 (Mathlib) statement templates, filled in with the coefficients and constants.

The claims live in one module per area (`sums`, `linear`, `norm`, `attention`, `elementwise`, `updates`,
`calculus`, `schedules`, `solver`, `composition`, `steps`, `gaussian`, `limits`, `rulecheck`), so several people (or agents) can work on different
areas without touching the same files. For area <A> (its Lean name, e.g. ``Norm``):
  * ``formal/TensorEngine/Generated/<A>.lean``: the statements (GENERATED from the area module);
  * ``formal/TensorEngine/Proofs/<A>.lean``: their proofs, one ``<claim>_identity_holds`` (and
    ``<claim>_scaling_holds`` if the claim has an exponent reading, ``<claim>_<fact>_holds`` per fact) per claim;
  * ``formal/TensorEngine/Axioms/<A>.lean``: ``#print axioms`` of every proof (GENERATED);
  * ``Proofs/<A><L>.lean`` and ``Axioms/<A><L>.lean`` instead, for the claims built by a non-default Lake library L
    (`Claim.library`, a heavy certificate): roots of L, never imported by the default build;
  * ``formal/TensorEngine/Ops/<A>.lean`` and ``formal/TensorEngine/OpsReal/<A>.lean``: the area's
    executable op definitions (Lean core only; run on Float by the area's ``primcheck`` exe, which a
    differential test compares with `tensor_engine/torch_ops.py`) and their bridge lemmas to ℝ.
Shared: ``formal/TensorEngine/{Ops,OpsReal}.lean`` (the first ops), ``formal/TensorEngine/Proofs/Common.lean``
(lemmas used by several areas) and the root ``formal/TensorEngine.lean`` (GENERATED).

So the implementation and the formal statement cannot silently diverge:
  * change a coefficient here and the engine's rules and the generated Lean statement change together;
  * the claims are about the computation torch executes (up to floating-point rounding, which the
    differential tests bound), not about a separate mathematical restatement of it;
  * `tests/test_claims.py` fails if a generated file is stale, a claim has no proof, or a proof uses
    `sorry`.

Regenerate after editing a claim:  python -m tensor_engine.claims --write
"""
from __future__ import annotations

from pathlib import Path

from . import rests
from . import (act_lower, adam_limit, attention, calculus, coefficients, composition, elementwise, gaussian, limits,
               linear, monomial, muon_limit, nonsmooth, norm, pairing, positivity, programs, rates, rulecheck, schedules,
               solver, stability, steps, sums, updates)
from . import dropout
from . import gate_level
from . import recurrence
from . import depthmix
# round 4
from . import (adam_batch, adam_relu, attention_adam, attention_limit, batch_limit, erf_bridge, muon_batch, norm_adam, norm_limit,
               rates_pair, residual_limit, stable_degree, training_noatom)
from . import rule_bundles, trained_rules, update_actions
# round 5
from . import attention_heads, prenorm_limit, trained_attention, trained_deep
# T1
from . import trained_stack
# T3
from . import adam_positions
# T10
from . import blocks
# T11
from . import step_constants
from . import position_pairing
# frontier architectures
from . import compression, routing, streammix, update_norms
from . import decay
# input capture
from . import capture
from . import post_filter
from . import attention_ball
from . import shift_exp
from . import net_law
from . import lora_onset
from . import lipschitz
from . import no_rank
from . import outer
from . import programs_as
from . import bplike_plus
from . import programs_measurable
from . import programs_modes
from . import vardim_modes
from . import universality
from . import adam_net, transformer_adam
from . import depth_ray
from . import rates_general
from . import soundness
from . import adam_sde
from . import adam_sde_limit
from . import adam_sde_variants
from . import uniform_in_time
from . import stream_transport
from . import transpose_bounds
from . import clt
from . import block_depth_two
from . import vardim
from . import lr_transfer
from . import precision
from . import vardim_poincare
from . import vardim_uniform
from . import vardim_pl
from . import absint
from . import hyper_feedback
from . import hyper_depth
from . import sinkhorn_sensitivity
from . import readouts
from . import route_flips
from . import filter_kernels
from . import filter_witnesses
from . import filter_states
from . import grown_map
from . import spread_attention
from . import head_scores
from . import sign_stein
from . import step_share
from . import attention_scale
from . import sign_laws
from . import routed_count
from . import sign_flip
from . import fixpoint_rules
from . import tp4_class
from . import tp4_class_cert
from . import tp_rmt
from . import tp4b_mu
from . import tp_cor
from . import tp4b_dich
from . import vardim_zdot
from . import vardim_stretched
from . import char_support
from . import dyck_region
from . import width_region
from . import zero_pivot_exec
from . import zero_pivot_nogo
from . import dyck_converse
from . import dyck_tower
from . import dyck_tracking
from . import chart
from .chart import CHART_TRANSFER as CHART_TRANSFER
from .act_lower import *         # noqa: F401,F403
from .adam_limit import *        # noqa: F401,F403
from .attention import *          # noqa: F401,F403  (the claims by name, e.g. ATTEND_MEAN_PLUS_NOISE)
from .calculus import *           # noqa: F401,F403
from .coefficients import *      # noqa: F401,F403
from .composition import *        # noqa: F401,F403
from .elementwise import *        # noqa: F401,F403
from .gaussian import *           # noqa: F401,F403
from .limits import *             # noqa: F401,F403
from .linear import *             # noqa: F401,F403
from .monomial import *           # noqa: F401,F403
from .muon_limit import *        # noqa: F401,F403
from .nonsmooth import *         # noqa: F401,F403
from .norm import *               # noqa: F401,F403
from .pairing import *           # noqa: F401,F403
from .positivity import *        # noqa: F401,F403
from .programs import *          # noqa: F401,F403
from .rates import *             # noqa: F401,F403
from .rulecheck import *          # noqa: F401,F403
from .schedules import *          # noqa: F401,F403
from .solver import *             # noqa: F401,F403
from .stability import *          # noqa: F401,F403
from .steps import *              # noqa: F401,F403
from .sums import *               # noqa: F401,F403
from .updates import *            # noqa: F401,F403
from .dropout import *  # noqa: F401,F403
from .recurrence import *  # noqa: F401,F403
from .depthmix import *  # noqa: F401,F403
from .adam_batch import *  # noqa: F401,F403
from .adam_relu import *  # noqa: F401,F403
from .attention_adam import *  # noqa: F401,F403
from .attention_limit import *  # noqa: F401,F403
from .batch_limit import *  # noqa: F401,F403
from .erf_bridge import *  # noqa: F401,F403
from .muon_batch import *  # noqa: F401,F403
from .norm_limit import *  # noqa: F401,F403
from .norm_adam import *  # noqa: F401,F403
from .rates_pair import *  # noqa: F401,F403
from .residual_limit import *  # noqa: F401,F403
from .stable_degree import *  # noqa: F401,F403
from .training_noatom import *  # noqa: F401,F403
from .rule_bundles import *  # noqa: F401,F403
from .trained_rules import *  # noqa: F401,F403
from .update_actions import *  # noqa: F401,F403
from .attention_heads import *  # noqa: F401,F403
from .prenorm_limit import *  # noqa: F401,F403
from .trained_attention import *  # noqa: F401,F403
from .trained_deep import *  # noqa: F401,F403
from .trained_stack import *  # noqa: F401,F403
from .adam_positions import *  # noqa: F401,F403
from .step_constants import *  # noqa: F401,F403
from .position_pairing import *  # noqa: F401,F403
from .streammix import *  # noqa: F401,F403
from .routing import *  # noqa: F401,F403
from .update_norms import *  # noqa: F401,F403
from .compression import *  # noqa: F401,F403
from .blocks import *  # noqa: F401,F403
from .capture import *  # noqa: F401,F403
from .post_filter import *  # noqa: F401,F403
from .attention_ball import *  # noqa: F401,F403
from .shift_exp import *  # noqa: F401,F403
from .net_law import *  # noqa: F401,F403
from .lora_onset import *  # noqa: F401,F403
from .lipschitz import *  # noqa: F401,F403
from .no_rank import *  # noqa: F401,F403
from .outer import *  # noqa: F401,F403
from .programs_as import *  # noqa: F401,F403
from .bplike_plus import *  # noqa: F401,F403
from .programs_measurable import *  # noqa: F401,F403
from .programs_modes import *  # noqa: F401,F403
from .universality import *  # noqa: F401,F403
from .adam_net import *  # noqa: F401,F403
from .transformer_adam import *  # noqa: F401,F403
from .depth_ray import *  # noqa: F401,F403
from .rates_general import *  # noqa: F401,F403
from .soundness import *  # noqa: F401,F403
from .adam_sde import *  # noqa: F401,F403
from .adam_sde_limit import *  # noqa: F401,F403
from .adam_sde_variants import *  # noqa: F401,F403
from .uniform_in_time import *  # noqa: F401,F403
from .stream_transport import *  # noqa: F401,F403
from .transpose_bounds import *  # noqa: F401,F403
from .clt import *  # noqa: F401,F403
from .block_depth_two import *  # noqa: F401,F403
from .vardim import *  # noqa: F401,F403
from .lr_transfer import *  # noqa: F401,F403
from .precision import *  # noqa: F401,F403
from .vardim_poincare import *  # noqa: F401,F403
from .vardim_uniform import *  # noqa: F401,F403
from .vardim_pl import *  # noqa: F401,F403
from .absint import *  # noqa: F401,F403
from .hyper_feedback import *  # noqa: F401,F403
from .hyper_depth import *  # noqa: F401,F403
from .sinkhorn_sensitivity import *  # noqa: F401,F403
from .readouts import *  # noqa: F401,F403
from .route_flips import *  # noqa: F401,F403
from .gate_level import *  # noqa: F401,F403
from .decay import *  # noqa: F401,F403
from .filter_kernels import *  # noqa: F401,F403
from .filter_witnesses import *  # noqa: F401,F403
from .filter_states import *  # noqa: F401,F403
from .grown_map import *  # noqa: F401,F403
from .spread_attention import *  # noqa: F401,F403
from .head_scores import *  # noqa: F401,F403
from .sign_stein import *  # noqa: F401,F403
from .step_share import *  # noqa: F401,F403
from .attention_scale import *  # noqa: F401,F403
from .sign_laws import *  # noqa: F401,F403
from .routed_count import *  # noqa: F401,F403
from .sign_flip import (NORM_SIGN_EQUIVARIANT as NORM_SIGN_EQUIVARIANT,
                        ROPE_PAIR_ZERO_CROSS_MOMENT as ROPE_PAIR_ZERO_CROSS_MOMENT,
                        SLICE_FLIP_ZERO_CROSS_MOMENT as SLICE_FLIP_ZERO_CROSS_MOMENT)
from .fixpoint_rules import *  # noqa: F401,F403
from .tp4_class import *  # noqa: F401,F403
from .tp4_class_cert import *  # noqa: F401,F403
from .tp_rmt import *  # noqa: F401,F403
from .tp4b_mu import *  # noqa: F401,F403
from .tp_cor import *  # noqa: F401,F403
from .tp4b_dich import *  # noqa: F401,F403
from .vardim_zdot import (CLASS_ZDOT_IDENTIFICATION as CLASS_ZDOT_IDENTIFICATION,
                          LOCAL_FEEDBACK_ZDOT_IDENTIFICATION as LOCAL_FEEDBACK_ZDOT_IDENTIFICATION)
from .vardim_modes import (EVERY_COUPLING_EQUIVALENCE as EVERY_COUPLING_EQUIVALENCE,
                           VARDIM_BOX_MODES as VARDIM_BOX_MODES, VARDIM_RATIO_MODES as VARDIM_RATIO_MODES,
                           VARDIM_RATIO_MODES_AS as VARDIM_RATIO_MODES_AS,
                           VARDIM_SHARED_ADVERSARIAL_FIELDS as VARDIM_SHARED_ADVERSARIAL_FIELDS)
from .vardim_stretched import (
    GAUSSIAN_LIPSCHITZ_CONCENTRATION as GAUSSIAN_LIPSCHITZ_CONCENTRATION,
    VARDIM_FORWARD_STRETCHED_IFF as VARDIM_FORWARD_STRETCHED_IFF,
    VARDIM_FORWARD_STRETCHED_RATE as VARDIM_FORWARD_STRETCHED_RATE,
    VARDIM_LIPSCHITZ_BALANCED_RATE as VARDIM_LIPSCHITZ_BALANCED_RATE,
    VARDIM_LIPSCHITZ_STRETCHED_IFF as VARDIM_LIPSCHITZ_STRETCHED_IFF)
from .char_support import C2_CHARACTER_SUPPORT as C2_CHARACTER_SUPPORT
from .dyck_region import (DYCK_PRIMITIVE_BLOCK as DYCK_PRIMITIVE_BLOCK,
                          DYCK_REFOCUSING_PATH_SUM as DYCK_REFOCUSING_PATH_SUM,
                          DYCK_STRUCTURAL_PIVOT as DYCK_STRUCTURAL_PIVOT)
from .width_region import TWO_USE_WIDTH_REGION as TWO_USE_WIDTH_REGION
from .zero_pivot_exec import BOREL_FEEDBACK_EXEC_IFF as BOREL_FEEDBACK_EXEC_IFF
from .zero_pivot_nogo import (BOREL_FEEDBACK_SUPPORT as BOREL_FEEDBACK_SUPPORT,
                              ZERO_PIVOT_NO_PROGRAM_IFF as ZERO_PIVOT_NO_PROGRAM_IFF)
from .dyck_converse import (
    VARDIM_STEIN_DOWNSTREAM_CONVERSE as VARDIM_STEIN_DOWNSTREAM_CONVERSE,
    VARDIM_STEIN_INNER_CONVERSE as VARDIM_STEIN_INNER_CONVERSE,
    VARDIM_STEIN_INNER_VARIANCE as VARDIM_STEIN_INNER_VARIANCE,
    VARDIM_STEIN_MOVING_CENTRE_CONVERSE as VARDIM_STEIN_MOVING_CENTRE_CONVERSE)
from .dyck_tower import (
    VARDIM_BOREL_PIVOT_FLOOR as VARDIM_BOREL_PIVOT_FLOOR, VARDIM_BOREL_SLICE as VARDIM_BOREL_SLICE,
    VARDIM_BOREL_TOWER as VARDIM_BOREL_TOWER, VARDIM_POLYNOMIAL_PIVOT_FLOOR as VARDIM_POLYNOMIAL_PIVOT_FLOOR,
    VARDIM_SHIFTED_VARIANCE as VARDIM_SHIFTED_VARIANCE, VARDIM_TOWER_WINDOW as VARDIM_TOWER_WINDOW)
from .dyck_tracking import (DYCK_POPULATION as DYCK_POPULATION,
                            DYCK_FEEDBACK_RATE as DYCK_FEEDBACK_RATE,
                            DYCK_PROJECTED_CUBE as DYCK_PROJECTED_CUBE,
                            DYCK_PROJECTED_EXPONENTIAL as DYCK_PROJECTED_EXPONENTIAL,
                            DYCK_PROJECTED_FLOOR as DYCK_PROJECTED_FLOOR,
                            DYCK_PROJECTED_VARIANCE as DYCK_PROJECTED_VARIANCE,
                            DYCK_REGION_UNBOUNDED_WITNESS as DYCK_REGION_UNBOUNDED_WITNESS,
                            DYCK_SCHEDULE_AS as DYCK_SCHEDULE_AS,
                            DYCK_SOURCE_OBSTRUCTION as DYCK_SOURCE_OBSTRUCTION,
                            VARDIM_DYCK_MOMENT_FREE_RATE as VARDIM_DYCK_MOMENT_FREE_RATE)
from .core import DEFAULT_LIBRARY, Claim  # noqa: F401  (after the star imports, which also bind these names)

AREAS = {m.AREA: m for m in (sums, linear, norm, attention, elementwise, monomial, updates, calculus, schedules, solver,
                             composition, steps, gaussian, limits, programs, rulecheck, positivity, act_lower, pairing,
                             coefficients, stability, adam_limit, muon_limit, nonsmooth, rates, dropout,
                             batch_limit, adam_batch, muon_batch, adam_relu, attention_adam, norm_limit, norm_adam, residual_limit,
                             attention_limit, stable_degree, training_noatom, rates_pair, erf_bridge,
                             update_actions, trained_rules, rule_bundles,
                             trained_deep, trained_attention, prenorm_limit, attention_heads, trained_stack,
                             adam_positions, recurrence, streammix, routing, update_norms, compression, depthmix,
                             blocks, step_constants, position_pairing, capture, post_filter, attention_ball, shift_exp,
                             net_law, lora_onset, lipschitz, no_rank, outer, programs_as, bplike_plus,
                             programs_measurable, programs_modes, universality, adam_net,
                             transformer_adam, depth_ray, rates_general, soundness, adam_sde, adam_sde_limit,
                             adam_sde_variants, stream_transport, uniform_in_time, clt, block_depth_two, vardim,
                             lr_transfer, precision, vardim_poincare, vardim_uniform, vardim_pl, absint,
                             sinkhorn_sensitivity, hyper_feedback, hyper_depth, readouts, decay,
                             route_flips, filter_kernels, filter_witnesses, filter_states, spread_attention, head_scores,
                             step_share, sign_stein, transpose_bounds,
                             grown_map, gate_level, attention_scale, sign_laws, routed_count, sign_flip, fixpoint_rules,
                             tp4_class, tp4_class_cert, tp_rmt, tp4b_mu, tp_cor, tp4b_dich, vardim_zdot,
                             vardim_modes, vardim_stretched, char_support, dyck_region, width_region, zero_pivot_exec,
                             zero_pivot_nogo, dyck_converse, dyck_tower, dyck_tracking, chart)}
CLAIMS = {c.name: c for m in AREAS.values() for c in m.CLAIMS}
# an area may classify the terms its primitives' rules return (`positivity.ATTAINS`, the attainment bookkeeping)
for _m in AREAS.values():
    positivity.ATTAINS.update(getattr(_m, "ATTAINS_ENTRIES", {}))
    positivity.add_readings(positivity.tie_readings(getattr(_m, "ATTAINS_ENTRIES", {})))
    if _m is not positivity:     # its own READINGS is the table `add_readings` extends
        positivity.add_readings(getattr(_m, "READINGS", {}))
    positivity.STRUCTURAL.update(getattr(_m, "STRUCTURAL", {}))
positivity.add_readings(positivity.gradient_readings())
positivity.add_readings(positivity.gaussian_readings())
positivity.add_readings(positivity.sum_term_readings())
if len(CLAIMS) != sum(len(m.CLAIMS) for m in AREAS.values()):
    raise RuntimeError("two claims share a name")
for _key, (_premise, _reason) in positivity.type_upper_only(positivity.ATTAINS, CLAIMS).items():
    positivity.add_readings({_key: _premise})
    positivity.TYPED[_key] = _premise, _reason

FORMAL = Path(__file__).resolve().parents[2] / "formal"
LEAN_DIR = FORMAL / "TensorEngine"
GENERATED_DIR = LEAN_DIR / "Generated"
AXIOMS_DIR = LEAN_DIR / "Axioms"
ROOT = FORMAL / "TensorEngine.lean"


def libraries(area: str) -> list[str]:
    """The Lake libraries that build the area's proofs: the default one, then those its claims name (`Claim.library`)."""
    return [DEFAULT_LIBRARY] + sorted({c.library for c in AREAS[area].CLAIMS} - {DEFAULT_LIBRARY})


def proof_stem(area: str, library: str = DEFAULT_LIBRARY) -> str:
    """The stem of the area's Proofs/ and Axioms/ files built by ``library``."""
    return area if library == DEFAULT_LIBRARY else area + library


def axiom_modules(library: str) -> list[str]:
    """The axiom-check modules ``library`` builds (for a non-default one: roots of it in formal/lakefile.toml)."""
    return [f"TensorEngine.Axioms.{proof_stem(area, library)}" for area in AREAS if library in libraries(area)]


def theorems(area: str, library: str = DEFAULT_LIBRARY) -> list[str]:
    """Lean theorems (in namespace TensorEngine) whose axioms are checked for this area in ``library``'s build."""
    m = AREAS[area]
    extra = list(m.EXTRA_THEOREMS) if library == DEFAULT_LIBRARY else []
    return [t for c in m.CLAIMS if c.library == library for t in c.theorems()] + extra


def _module_file(area: str) -> str:
    return f"tensor_engine/claims/{AREAS[area].__name__.rsplit('.', 1)[-1]}.py"


def proof_module(area: str, library: str = DEFAULT_LIBRARY) -> str:
    """The proof module relative to TensorEngine.Proofs."""
    if library == DEFAULT_LIBRARY:
        return getattr(AREAS[area], "LEAN_PROOF", area)
    return proof_stem(area, library)


def generated_lean(area: str) -> str:
    proof_path = proof_module(area).replace(".", "/")
    header = (f"/- GENERATED by `python -m tensor_engine.claims --write` from {_module_file(area)}.\n"
              f"   Do not edit: change the claim in Python and regenerate. Proofs live in Proofs/{proof_path}.lean. -/\n"
              + "".join(f"import {m}\n" for m in getattr(AREAS[area], "LEAN_IMPORTS", ()))
              + "".join(f"open {namespace}\n" for namespace in getattr(AREAS[area], "LEAN_OPENS", ()))
              + "\n"
              "namespace TensorEngine\n\n"
              + "".join(f"universe {u}\n\n" for u in getattr(AREAS[area], "LEAN_UNIVERSES", ())))
    return header + "\n".join(c.lean() for c in AREAS[area].CLAIMS) + "\nend TensorEngine\n"


def sides_lean(area: str) -> str | None:
    """The area's marked statements (`Claim.lean_sides`), None when it marks none."""
    body = "".join(c.lean_sides() for c in AREAS[area].CLAIMS if c.library == DEFAULT_LIBRARY)
    if not body:
        return None
    return (f"/- GENERATED by `python -m tensor_engine.claims --write` from {_module_file(area)}: the statements whose\n"
            "   reading marks its quantity (`claims/sides.py`); `#check_credits` derives each credited side from them. -/\n"
            f"import TensorEngine.Generated.{area}\nimport TensorEngine.Pinned\n"
            + "".join(f"open {namespace}\n" for namespace in getattr(AREAS[area], "LEAN_OPENS", ()))
            + "\nnamespace TensorEngine\n\n"
            + "".join(f"universe {u}\n\n" for u in getattr(AREAS[area], "LEAN_UNIVERSES", ()))
            + body + "\nend TensorEngine\n")


def axioms_lean(area: str, library: str = DEFAULT_LIBRARY) -> str:
    lines = [f"/- GENERATED by `python -m tensor_engine.claims --write`: the axioms each proof of area {area}",
             "   depends on. A proof is accepted iff every theorem uses only the three standard axioms (`propext`,",
             "   `Classical.choice`, `Quot.sound`): no `sorryAx`, no `Lean.ofReduceBool` (`native_decide`) and no",
             "   declared axiom; `tests/test_claims.py` checks this."
             + ("" if library == DEFAULT_LIBRARY else f" Built by the Lake library {library} (`Claim.library`).")
             + " -/",
             f"import TensorEngine.Proofs.{proof_module(area, library)}"]
    if library == DEFAULT_LIBRARY:
        lines += [f"import {module}" for module in getattr(AREAS[area], "AXIOM_IMPORTS", ())]
    lines += ["", "namespace TensorEngine", ""]
    lines += [f"#print axioms {t}" for t in theorems(area, library)]
    return "\n".join(lines + ["", "end TensorEngine", ""])


def root_lean() -> str:
    lines = ["/- GENERATED by `python -m tensor_engine.claims --write`: every area's statements, proofs and axiom",
             "   checks (`lake build` builds all of them), and the check of the core's credit table against them. -/",
             "import TensorEngine.Ops", "import TensorEngine.OpsReal",
             "import TensorEngine.Proofs.Common", "import TensorEngine.Proofs.Core.Axioms",
             "import TensorEngine.Proofs.Core.CertAxioms"]
    lines += [f"import TensorEngine.Axioms.{area}" for area in AREAS]
    lines += [f"import TensorEngine.Generated.Sides.{area}" for area in AREAS if sides_lean(area) is not None]
    return "\n".join(lines + ["import TensorEngine.Proofs.Core.CreditCheck", "", "#check_credits"]) + "\n"


def generated_files(areas: list[str] | None = None) -> dict[Path, str]:
    """Every generated file and its expected content."""
    files = {ROOT: root_lean()} if areas is None else {}
    for area in AREAS if areas is None else areas:
        files[GENERATED_DIR / f"{area}.lean"] = generated_lean(area)
        if (text := sides_lean(area)) is not None:
            files[GENERATED_DIR / "Sides" / f"{area}.lean"] = text
        for library in libraries(area):
            files[AXIOMS_DIR / f"{proof_stem(area, library)}.lean"] = axioms_lean(area, library)
        files.update(getattr(AREAS[area], "extra_generated_files", lambda: {})())
    if areas is not None:
        return files
    files[GENERATED_DIR / "CoefficientReadoutBrackets.lean"] = coefficients.readout_bracket_instances_lean()
    files[GENERATED_DIR / "Rests.lean"] = rests.lean()
    from .attainment import readings_lean       # (it reads the primitives, which import the claims)
    files[GENERATED_DIR / "Readings.lean"] = readings_lean()
    from ..rulelang.lean import desiderata_lean
    files[GENERATED_DIR / "Desiderata.lean"] = desiderata_lean()
    from .lean_credit import credit_lean
    files[GENERATED_DIR / "Credit.lean"] = credit_lean()
    return files


def stale_files() -> list[Path]:
    """Files in the generated directories that the generator no longer produces."""
    expected = set(generated_files())
    return sorted(p for d in (GENERATED_DIR, GENERATED_DIR / "Sides", AXIOMS_DIR) if d.exists() for p in d.glob("*.lean")
                  if p not in expected)


def write(areas: list[str] | None = None) -> list[Path]:
    """Write the generated files whose content changed (only those: an unchanged file is not touched, so
    Lake does not rebuild it), and remove stale ones. ``areas``: only these areas' files."""
    changed = []
    for path, text in generated_files(areas).items():
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            changed.append(path)
    if areas is None:
        for path in stale_files():
            path.unlink()
            changed.append(path)
    return changed
