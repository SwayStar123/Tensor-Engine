"""The per-kind soundness obligations of the abstract interpreter stated in Lean (task 70): for each primitive kind
and precondition, the transfer of the kind's generated rule is locally sound (`AbsInt.KindSound`, init;
`StepKindSound`, t steps). Every one is stated in Lean (its precondition `pre` in `AbsInt/Pre/<module>.lean`) and
proved (`proved_by`, a claim of area AbsInt, `absint.py`); the open ones are prose in `tools/absint_queue.py`.

`python -m tensor_engine.claims.obligations --write` writes `formal/TensorEngine/AbsInt/Obligations.lean` (one
`obl_<id>` per init obligation), `ObligationsStep.lean` (the step ones), `Stated.lean` (each kind's stated
assumptions, `Node.stated`) and `Draws.lean` (each kind's own draw at init, `FOp.src`). Every obligation's statement
reads `CONVENTIONS`."""
from __future__ import annotations

import argparse
import json
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


ABSINT = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "AbsInt"

CONVENTIONS = ("Ray N ≥ 1. An init certificate (e; lo, hi, N0) is `AbsInt.Holds`: lo N^(2e) ≤ q(N) ≤ hi N^(2e) for "
               "N ≥ N0, q(N) = E ms(X_N), ms(v) = Σ_j v_j² / dim; upper only: lo = none. Input x has (ξ; lo_x, hi_x, "
               "N0_x). A size of exponent f lies in [c_f, C_f] N^f, a scalar s of exponent σ has s² in [a, b] "
               "N^(2σ). The exponent is the generated rule's (`Rules/Gen.lean`) in the branch named; N0 is the "
               "inputs' max unless stated. Step t: weights W0 + U, the update U declaring each parameter's k-th "
               "moments E Σ_j |U_j|^k / size ≤ C N^(k e) and the cross terms of two tensors' changes "
               "|E Σ_j Δa_j Δb_j / dim| ≤ C N^(2e) (`UpdateDecl`). A tensor's change Δ = X^t − X^0 has an exponent "
               "e_c (or none) per engine channel c ∈ {shared, local, prop, prop_grown}; its step certificate, at the "
               "node's order k, bounds E dmom_k(Δ), dmom_k(Δ) = Σ_j |Δ_j|^k / dim: lo Σ_c N^(k e_c) ≤ E dmom_k(Δ) ≤ "
               "hi Σ_c N^(k e_c) beyond N0 (lo only when two-sided). An input's change certificate is (e_c; hi_Δ, "
               "lo_Δ, N0_Δ) at order k. Every certificate bounds an expectation only (the expected mean square or "
               "moment): a lower bound does not imply non-collapse in probability. An init certificate also carries a "
               "law (`LawHolds`, beyond N0, each part optional): m4 M, the entry fourth moment: dmom_4(x) integrable "
               "and E dmom_4(x) ≤ M N^(4ξ) (so E ms(x)² ≤ M N^(4ξ)); gmix T, entry i has law ∫ N(0, v) dρ_i(v) (a "
               "centred Gaussian scale mixture) with E_ρi v² ≤ T N^(2ξ) E_ρi v. The effective m4 is m4, or 3 T⁺ hi "
               "from gmix (E x_i⁴ = 3 E_ρi v², T⁺ = max(T, 0)). And its deps (`DepsHold`): the named random draws it "
               "is a measurable function of; under `Sources` the joins of disjoint sets of draws are independent, so "
               "tensors with disjoint deps are independent. A node's own draws (`src`: its parameter's random init, "
               "e.g. its weight p) are fresh when absent from every input's deps; its deps are its own draws and its "
               "inputs'; a non-parameter draw (a dropout mask) is refused: deps none there and downstream. A change "
               "certificate carries neither. \"Given G\": conditionally on a "
               "sub-σ-algebra G, the quantities named with it (A, B) G-measurable. Every precondition also "
               "has: the law a probability measure, the node's parameter with no pretrained grown part, the "
               "output nonempty beyond N0, entries measurable, and the rule's lookups (structure, rank, gains) "
               "defined; these fix the rule's branch.")


# the facts an obligation may rest on that no certificate carries (`needs`)
FACTS = {
    "per_entry": "a moment of single entries, positions or sources of one tensor (equal per-entry moments, a "
                 "certificate per position): a certificate bounds the mean over all entries",
    "cross_entry": "orthogonality, independence or a common component across entries or positions of one tensor: the "
                   "lineage does not track positions (`tensor_engine/lineage.py`)",
    "correlated": "a joint law or cross moment of operands whose deps overlap (orthogonality, a joint moment witness, "
                  "conditional independence given a shared input), or of a weight already in its input's deps",
    "as_bound": "an almost-sure bound on an input (a conditional variance, a range, a norm window, column sums): "
                "certificates bound expectations, gmix a moment ratio",
    "small_ball": "a lower-tail bound P(ms(x) < θ E ms x) ≤ δ(θ) with δ small (m4 gives only Paley–Zygmund's "
                  "δ = 1 − (1 − θ)² lo_x²/M)",
    "read_share": "the transfer certifies the share a later uniform depth read sees, not the executed tensor: an "
                  "obligation on the stack and its read together",
    "blocks": "certificates uniform over the L blocks a residual stream repeats (the engine certifies one block's "
              "tensors)",
    "change_law": "a law, dependence or cross moment of a change beyond its order-k moments (a change certificate "
                  "carries no law or deps)",
    "own_draw": "a random draw of the node that is not a parameter's init (a dropout mask): `FOp.src` refuses it "
                "(`drawOf`: untracked sources)",
    "update_law": "the update's law or dependence on the tensor it acts on (independence, its structure, an operator "
                  "norm) beyond its declared moments (`UpdateDecl`)",
}

# how a hypothesis states each fact (case-insensitive); a local hypothesis matches none
FACT_PHRASES = {
    "per_entry": r"\bper[- ](?:entry|position|source)\b",
    "cross_entry": r"pairwise (?:orthogonal|uncorrelated)|across (?:entries|positions)|mean-plus-noise|common part|"
                   r"nonnegatively correlated",
    "correlated": r"deps overlap|overlapping deps|already in its input's deps|joint (?:moment )?witness|"
                  r"\bgiven (?:G\b|\()|conditionally (?:orthogonal|independent)",
    "as_bound": r"\ba\.s\.|(?<!no )almost[- ]sure",
    "small_ball": r"lower-tail|small-ball|P\(ms\(x\) <",
    "read_share": r"read through uniform mixtures|share of the uniform mixture",
    "blocks": r"uniform (?:over the L blocks|in l)\b",
    "change_law": r"cross-Gram|E⟨Δ|non-cancellation|coherent change|independent of the change|"
                  r"change's (?:law|dependence)|non-radial|built by the same steps|‖Δ\w*‖_∞",
    "own_draw": r"Bernoulli|non-parameter draw|dropout mask",
    "update_law": r"independent of x0|\bU independent|‖U‖_op|operator norm|\bU = η|update's (?:law|structure|dependence)",
}

# the certificate components (and node-own data) a local hypothesis reads, as hypotheses phrase them
CERT_COMPONENTS = {
    "exponent": ("exponent ξ", "regime ξ ≤ 0"),
    "constants": ("hi_x", "lo_x", "N0_x", "E ms(x) ≤ hi_x", "an init certificate (ξ; lo_v, hi_v)"),
    "m4": ("the input's effective m4 M (its m4, or 3 T⁺ hi_x from its gmix)", "E dmom_4(x) ≤ M N^(4ξ)"),
    "gmix": ("the input's gmix T (entry i ~ ∫ N(0, v) dρ_i(v))", "symmetric entries", "centred entries"),
    "deps": ("disjoint deps", "fresh (absent from x's deps)", "any joint law"),
    "change_certificate": ("channel exponents e_c", "the node's order k", "(hi_Δ, lo_Δ, N0_Δ)",
               "the input's change certificate at the node's order 4"),
    "update_moments": ("its declared update moment", "E dmom_4(U) ≤ C4 N^(4μ)"),
    "node_own": ("the node's own draw", "deterministic gain", "K fixed", "eps ≤ lo_x N^(2ξ)/2",
             "the rule's depth requirement holds"),
}


@dataclass(frozen=True)
class Obligation:
    """``pre``: the precondition's Lean name, applied to the binders ``params``; ``module``: its file `Pre/<module>`;
    ``hyp`` / ``concl``: the precondition and the transfer bound with explicit constants (``{hyp:<id>}`` /
    ``{concl:<id>}`` inline another obligation's); ``proved_by``: the theorem proving ``obl_<id>``; ``related``:
    proved claims related to its mathematics, not a proof; ``named``: its kinds, or the function deriving them from
    the stage (read once the primitives are imported); ``needs``: a `FACTS` key, or empty when local."""
    id: str
    named: tuple[str, ...] | Callable[[str], tuple[str, ...]]
    stage: str
    pre: str
    module: str
    hyp: str
    concl: str
    proved_by: str
    related: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    needs: str = ""

    @property
    def kinds(self) -> tuple[str, ...]:
        return self.named(self.stage) if callable(self.named) else self.named

    @property
    def hypotheses(self) -> str:
        return _expand(self.hyp)

    @property
    def conclusion(self) -> str:
        return _expand(self.concl)

    @property
    def math(self) -> str:
        local = f"Needs: {self.needs}: {FACTS[self.needs]}." if self.needs else "Local."
        return f"Hypotheses: {self.hypotheses} Conclusion: {self.conclusion} {local}"

    def args(self) -> list[str]:
        """The names of the explicit binders, applied to ``pre``."""
        return [name for binder in self.params if binder.startswith("(")
                for name in binder[1:].split(":")[0].split()]

    def lean(self) -> str:
        sound = "KindSound" if self.stage == "init" else "StepKindSound"
        pre = " ".join([self.pre, *self.args()])
        pre = f"({pre})" if self.args() else pre
        body = " ∧\n    ".join(f'{sound} (Ω := Ω) "{kind}" {pre}' for kind in self.kinds)
        binders = " ".join(["(Ω : Type) [MeasurableSpace Ω]", *self.params])
        doc = textwrap.fill(f"`{self.id}`: {self.math}", 114, initial_indent="/-- ", subsequent_indent="    ")
        return f"{doc} -/\ndef obl_{self.id} : Prop :=\n  ∀ {binders},\n    {body}\n"


def identity_kinds(stage: str) -> tuple[str, ...]:
    """The kinds whose generated rule is the input's (forward `input 0` at init; change `change 0` at step) and that
    have an op returning its input's values (`Primitive.value_preserving_inputs`, probed on an op of the kind without
    attributes: the rule filter runs first, and an identity kind's declaration must not depend on attributes); at step
    not a stream op (`stream_role`: the engine gives it the stream's change, not its rule's)."""
    from ..graph import Graph, Op
    from ..primitives import PRIMITIVES
    from ..rulelang import Change, Input
    from ..rulelang.lean import dispatch
    direction, leaf = ("forward", Input) if stage == "init" else ("delta", Change)
    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1))
    return tuple(kind for kind, rs in dispatch()[direction].items()
                 if isinstance(rule := getattr(rs, direction), leaf) and rule.index == 0
                 and PRIMITIVES[kind].value_preserving_inputs(Op(kind, (x,), x)) == (0,)
                 and (stage == "init" or PRIMITIVES[kind].stream_role is None))


def _o(stage: str, id: str, kinds: str | Callable[[str], tuple[str, ...]], module: str, hyp: str, concl: str,
       related: str = "", *, pre: str, proved_by: str, params: tuple[str, ...] = (), needs: str = "") -> Obligation:
    return Obligation(id, tuple(kinds.split()) if isinstance(kinds, str) else kinds, stage, pre, module, hyp, concl,
                      proved_by, tuple(related.split()), params, needs)


def _init(*args, **kwargs) -> Obligation:
    return _o("init", *args, **kwargs)


def _step(*args, **kwargs) -> Obligation:
    return _o("step", *args, **kwargs)


_LINEAR = ("(C : Pre.LinearConsts)", "(gauss : Bool)")
_SCALE = ("(kf : ℝ → ℝ)", "(cHi cLo N0 : ℝ)")
STEP_INPUT = ("One input with a step certificate (init certificate; change of order k with channel exponents e_c "
              "and constants (hi_Δ, lo_Δ, N0_Δ)), the node's order k")

INIT: tuple[Obligation, ...] = (
    _init("act_exec", "act", "Act",
          "fn with a Gaussian moment witness w (E φ(Z)² ≤ hi_w v for Z ~ N(0, v); φ(z)² ≤ lip z²; with a lower "
          "moment m, m(T) E_ρ v ≤ E_ρ E φ(Z_v)² on every mixing law ρ of finite mean, for the bounded activations "
          "those with E_ρ v² ≤ T E_ρ v: relu, silu, gelu, identity any ρ; tanh m = 1/(1 + 3T)); the witness's "
          "executed op entrywise, the input's size. The input's law (and entry measurability) is read from its "
          "certificate.",
          "Exponent ξ. Input gmix T (T⁺ = max(T, 0)): (ξ; m(T⁺) lo_x, hi_w hi_x, N0_x); otherwise upper only, "
          "hi = lip hi_x (any law). Law: m4 = lip² M (φ⁴ ≤ lip² z⁴), M the input's effective m4 (its m4, or "
          "3 T⁺ hi_x from its gmix: E x_i⁴ = 3 E_ρ v²); no gmix. Deps the input's.",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds",
          pre="Pre.actExec", params=("{fn : String}", "(w : Pre.ActMoments fn)"),
          proved_by="AbsInt.act_kindSound"),
    _init("add_dominant", "add", "Add",
          "Ops.biasAdd of two inputs of the output's size, any joint law.",
          "Exponent max(α, β) (ADD_FORWARD): hi = 2(hi_a + hi_b); when b's exponent ≤ a's componentwise: if "
          "hi_b < lo_a, lo = (√lo_a − √hi_b)² (L² Minkowski); else if b's exponent is strictly below a's along the "
          "ray (gap g), lo = lo_a/4 beyond N0 = (4 hi_b/lo_a)^(1/(2g)); else lo = none. Law: m4 = "
          "(M_a^(1/4) + M_b^(1/4))⁴ when both inputs have an effective one (Minkowski in L⁴ over draw × entry; "
          "≤ 8(M_a + M_b), tight at a = b); deps the union.",
          "add_bound_identity_holds",
          pre="Pre.addDominant", proved_by="AbsInt.add_kindSound"),
    _init("identity_exec", identity_kinds, "Shape",
          "One input, no pretrained part, executed as the identity, the input's size.",
          "Exponent ξ, the input's certificate (law and deps included).", pre="Pre.identityExec",
          proved_by="AbsInt.identity_kindSound"),
    _init("position_reduce_orthogonal", "position_reduce", "Reduce",
          "Given the kind's stated assumptions (`Node.stated`: the primitive's), the K reduced positions of each "
          "output entry pairwise orthogonal in L² at init (E x_(p,i) x_(p',i) = 0, p ≠ p'); "
          "executed as kf Σ_(p < K) x_(p,i) (Ops.sumFin, Ops.scaleBy) over a bijection of (position, output entry) "
          "onto the input's entries; no pretrained part; beyond N0, K ∈ [c_K, C_K] N^size, kf² ∈ [k_lo, k_hi] "
          "N^(2κ).",
          "Exponent ξ + size/2 + κ, exact: E ms(y) = kf² K E ms(x), (ξ + size/2 + κ; k_lo c_K lo_x, k_hi C_K hi_x, "
          "max(N0_x, N0)), conditional on the stated assumption. No law; deps the input's.",
          "sum_of_mean_plus_noise_identity_holds", pre="Pre.positionReduceOrthogonal",
          params=("(C : Pre.ReduceConsts)",), proved_by="AbsInt.positionReduce_kindSound", needs="cross_entry"),
    _init("scale_constant", "scale", "Shape",
          "Ops.scaleBy by kf N with kf² ∈ [cLo, cHi] N^(2κ) beyond N0 (cLo > 0), the input's size.",
          "Exponent κ + ξ: (κ + ξ; cLo lo_x, cHi hi_x, max(N0_x, N0)). Law: m4 = cHi² M_x (x's effective m4), "
          "gmix = cHi T_x; deps the input's.",
          "gain_forward_identity_holds",
          pre="Pre.scale", params=_SCALE, proved_by="AbsInt.scale_kindSound"),
    _init("linear_fresh_gaussian", "linear", "Linear",
          "Ops.linear by kf with weights whose rows are functions of the node's own draw p (its parameter), "
          "L²-orthogonal of second moment s² (gauss: s G, G's rows standard Gaussian), the sources independent "
          "(`Sources`), p fresh (absent from the input's deps); σ present, no coherent init component; beyond "
          "N0_C: fan-in in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ).",
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, N0_C)). "
          "Law (gauss only), with c = b sHi kHi and the input's effective m4 M: m4 = 3 c² M (E y_i⁴ = 3 kf⁴ s⁴ "
          "E‖x‖⁴ ≤ 3 kf⁴ s⁴ d² E (1/d) Σ x_j⁴); gmix = c M / lo_x (given x, y_i ~ N(0, kf² s² ‖x‖²)). "
          "Deps p and the input's.",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.linear_init_kindSound"),
    _init("grouped_fresh_gaussian", "grouped", "Linear",
          "A broadcast grouped op (every member reads the whole input x; one dense Ops.linear by the members' "
          "stacked G·out × in matrix): {hyp:linear_fresh_gaussian}",
          "{concl:linear_fresh_gaussian}",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.grouped_init_kindSound"),
    _init("reshape_bijection", "reshape", "Shape",
          "One input, no pretrained part, Ops.reindex by a bijection of the entries.",
          "Exponent ξ, the input's certificate (law and deps included).", "reshape_forward_identity_holds",
          pre="Pre.reshapeExec",
          proved_by="AbsInt.reshape_kindSound"),
)

STEP: tuple[Obligation, ...] = (
    _step("identity_step", identity_kinds, "StepShape",
          f"{STEP_INPUT}; executed as the identity at init and at step t, the input's size; no pretrained part.",
          "Change exponents per channel the input's (rule: change 0): (hi_Δ, lo_Δ when two-sided, N0_Δ); init "
          "the input's certificate.",
          pre="Pre.identityStep", proved_by="AbsInt.identity_stepKindSound"),
    _step("reshape_step", "reshape", "StepShape",
          f"{STEP_INPUT}; executed as Ops.reindex by a bijection of the entries at init and at step t.",
          "Change exponents per channel the input's (RESHAPE_FORWARD of the change): (hi_Δ, lo_Δ when two-sided, "
          "N0_Δ); init the input's certificate.", pre="Pre.reshapeStep", proved_by="AbsInt.reshape_stepKindSound"),
    _step("scale_step", "scale", "StepShape",
          f"{STEP_INPUT}; executed as Ops.scaleBy by a deterministic kf N at init and at step t, kf² ∈ [cLo, cHi] "
          "N^(2κ) beyond N0 (cLo > 0).",
          "Channels shifted by κ (GAIN_FORWARD of the change, sigma = κ); E dmom_k exactly |kf|^k times the input's: "
          "(cHi^(k/2) hi_Δ, cLo^(k/2) lo_Δ when two-sided, max(N0_Δ, N0)).",
          pre="Pre.scaleStep", params=_SCALE, proved_by="AbsInt.scale_stepKindSound"),
    _step("linear_step_outer", "linear", "StepAligned",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); the node's order 2 "
          "and needs 4; live parameter p of update exponent μ; Ops.linear by kf with init weights W0 fresh against "
          "x0 (the node's own draw, as in linear_fresh_gaussian, constants C) at init and W0 + U at step t; U of size "
          "od·n_in with a.e.-measurable entries, any law and any dependence on x0 and W0, its fourth moment "
          "declared (E dmom_4(U) ≤ C4 N^(4μ)); the rule's update gain g (from the declared structure) one term "
          "with f ≤ g; beyond CΔ.N0: od > 0, n_in ≤ b N^f, kf² ≤ kHi N^(2κ). The input's entry fourth moment M "
          "(its certificate's effective m4; without one the transfer is UNKNOWN: needs 4). For two-sided: g = f "
          "(the aligned gain) and the update's structure the outer product U_il = δ_i x0_l for a random δ of any "
          "law and any dependence on x0 (SGD's update shape, or t steps on the same input), "
          "ms(δ) integrable with E ms(δ) · E ms(x0) ≤ D N^(2μ), E ms(U) ≥ sLo N^(2μ), n_in ≥ a N^f, "
          "kf² ≥ kLo N^(2κ), the input's change certificate unchanged; no almost-sure condition on x0.",
          "Upper, any U (row Cauchy–Schwarz: ms(Δy) ≤ kf² n_in² ms(x0) ms(U); then E[ms(x0) ms(U)] ≤ "
          "√(E ms(x0)²) √(E ms(U)²), E ms(x0)² ≤ M N^(4ξ), E ms(U)² ≤ E dmom_4(U)): the rule's shared channel "
          "μ + g + κ + ξ with hi = kHi b² √(M C4) beyond max(N0_x, CΔ.N0), loose by N^(2(g − f)) when g > f. "
          "Two-sided for "
          "the outer product (ms(U) = ms(δ) ms(x0) and Cauchy–Schwarz give E[ms(x0) ms(U)] ≥ (E ms U)² / "
          "E ms(δ)): lo = kLo a² (sLo²/D) lo_x.",
          "aligned_update_action_identity_holds", pre="Pre.linearStepOuter",
          params=("(C : Pre.LinearConsts)", "(CΔ : Pre.OuterConsts)", "(two : Bool)"),
          proved_by="AbsInt.linear_step_aligned_kindSound", needs="update_law"),
    _step("linear_step_unchanged_input", "linear", "StepLinear",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); the node's order "
          "and needs 2; Ops.linear by kf with init weights W0 fresh against x0 (the node's own draw, as in "
          "linear_fresh_gaussian, constants C) at init and W0 + U at step t. Independence model: U's rows "
          "L²-orthogonal of second moment u², independent of x0 (a gradient update correlates with x0; this "
          "models only an update "
          "independent of the input it acts on). Precondition, not derived from the update declaration (whose "
          "moment bound is not used): beyond CΔ.N0, fan-in in [a, b] N^f, u² ∈ [sLo, sHi] N^(2μ) with μ the "
          "node's update exponent, kf² ∈ [kLo, kHi] N^(2κ); the rule's update gain g (from the declared "
          "structure) has f ≤ 2g.",
          "The change kf U x0 has E ms = kf² u² n_in E ms(x0) exactly (exponent μ + f/2 + κ + ξ); the rule's "
          "shared channel μ + g + κ + ξ bounds it from above: hi = b sHi kHi hi_x beyond max(N0_x, CΔ.N0), loose "
          "by N^(g − f/2) in scale when 2g > f. Two-sided (lo = a sLo kLo lo_x) only for the independent "
          "structure (2g = f).", "independent_update_action_identity_holds",
          pre="Pre.linearStepUpdate", params=("(C CΔ : Pre.LinearConsts)", "(two : Bool)"),
          proved_by="AbsInt.linear_step_kindSound", needs="update_law"),
)

OBLIGATIONS: tuple[Obligation, ...] = INIT + STEP
_BY_ID = {o.id: o for o in OBLIGATIONS}
_REF = re.compile(r"\{(hyp|concl):(\w+)\}")


def _expand(text: str) -> str:
    """``text`` with each ``{hyp:<id>}`` / ``{concl:<id>}`` replaced by that obligation's (expanded) field."""
    return _REF.sub(lambda m: _expand(getattr(_BY_ID[m.group(2)], m.group(1))), text)


def _pre_imports(module: str) -> set[str]:
    """The precondition modules `module` imports, transitively (a generated file imports only the minimal set)."""
    path = ABSINT.parent.parent / (module.replace(".", "/") + ".lean")
    direct = set(re.findall(r"^import (TensorEngine\.AbsInt\.Pre\.\S+)", path.read_text(encoding="utf-8"), re.M))
    return direct | {d for m in direct for d in _pre_imports(m)}


def _header(source: str) -> str:
    return textwrap.fill(f"GENERATED by `python -m tensor_engine.claims.obligations --write` from {source}. Do not "
                         "edit: change the source and regenerate (`tests/test_absint_obligations.py` checks "
                         "freshness).", 116, initial_indent="/- ", subsequent_indent="   ") + " -/"


def _lean(stage: str) -> str:
    obligations = [o for o in OBLIGATIONS if o.stage == stage]
    modules = {f"TensorEngine.AbsInt.Pre.{o.module}" for o in obligations}
    sound = "TensorEngine.AbsInt.Obligation" if stage == "init" else "TensorEngine.AbsInt.Step"
    imports = sorted({sound} | modules - {d for m in modules for d in _pre_imports(m)})
    header = _header(f"tensor_engine/claims/obligations.py ({stage} stage; the statements' notation is its "
                     "`CONVENTIONS`)")
    return "\n".join([header, *(f"import {m}" for m in imports), "", "namespace TensorEngine.AbsInt", "",
                      *(o.lean() for o in obligations), "end TensorEngine.AbsInt", ""])


def _stated_lean() -> str:
    """Each kind's declared stated assumptions (`Primitive.assumes`), by name: what `AbsInt.Node.stated` reads."""
    from ..primitives import PRIMITIVES
    rows = [f"({json.dumps(kind)}, [{', '.join(json.dumps(a.name) for a in p.assumes)}])"
            for kind, p in sorted(PRIMITIVES.items()) if p.assumes]
    return "\n".join([_header("the primitives' declared assumptions (`Primitive.assumes`, by `Stated.name`)"),
                      "namespace TensorEngine.AbsInt", "",
                      "/-- The stated assumptions each kind's primitive declares (a kind not listed declares none). -/",
                      "def statedTable : List (String × List String) :=",
                      *(("  [" if i == 0 else "   ") + row + ("]" if i == len(rows) - 1 else ",")
                        for i, row in enumerate(rows)), "",
                      "/-- The stated assumptions kind `kind`'s rules rest on. -/",
                      "def statedOf (kind : String) : List String := (statedTable.lookup kind).getD []", "",
                      "end TensorEngine.AbsInt", ""])


def draws() -> dict[str, str]:
    """Each kind's own draw at init: "noise" for a draw that is no parameter (a primitive with a
    `Primitive.noise_channel` of its own: a dropout mask), "param" for a parameter whose init is random unless zero
    (`PARAM_KINDS` without `constant_param`: a matrix applied or a random bias); kinds not listed
    draw nothing."""
    from ..primitives import PARAM_KINDS, PRIMITIVES, Primitive
    noisy = {kind for kind, p in PRIMITIVES.items() if type(p).noise_channel is not Primitive.noise_channel}
    return {kind: "noise" if kind in noisy else "param" for kind, p in sorted(PRIMITIVES.items())
            if kind in noisy or (kind in PARAM_KINDS and not p.constant_param)}


def _draws_lean() -> str:
    """`draws()` as `drawTable`: what `AbsInt.FOp.src` reads."""
    rows = [f"({json.dumps(kind)}, .{draw})" for kind, draw in draws().items()]
    return "\n".join([_header("the primitives (`claims.obligations.draws`: `Primitive.noise_channel`, `PARAM_KINDS`, "
                              "`constant_param`)"), "namespace TensorEngine.AbsInt", "",
                      "/-- An op's own draw at init: its parameter's random init part (`param`) or a draw that is no "
                      "parameter\n    (`noise`: a dropout mask). -/",
                      "inductive Draw", "  | param", "  | noise", "",
                      "/-- Each kind's own draw (a kind not listed draws nothing: no parameter, or one starting at "
                      "equal entries). -/",
                      "def drawTable : List (String × Draw) :=",
                      *(("  [" if i == 0 else "   ") + row + ("]" if i == len(rows) - 1 else ",")
                        for i, row in enumerate(rows)), "",
                      "/-- Kind `kind`'s own draw. -/",
                      "def drawOf (kind : String) : Option Draw := drawTable.lookup kind", "",
                      "end TensorEngine.AbsInt", ""])


def generated_files() -> dict[Path, str]:
    """Obligations.lean, ObligationsStep.lean, Stated.lean and Draws.lean."""
    return {ABSINT / "Obligations.lean": _lean("init"), ABSINT / "ObligationsStep.lean": _lean("step"),
            ABSINT / "Stated.lean": _stated_lean(), ABSINT / "Draws.lean": _draws_lean()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="write the generated files that changed")
    args = ap.parse_args()
    for path, text in generated_files().items():
        if not args.write:
            print(f"-- {path}\n{text}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
