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

from ..assumptions import INDEPENDENT_POSITIONS, Stated

ABSINT = Path(__file__).resolve().parents[2] / "formal" / "TensorEngine" / "AbsInt"

CONVENTIONS = ("Ray N ≥ 1. An init certificate (e; lo, hi, N0) is `AbsInt.Holds`: lo N^(2e) ≤ q(N) ≤ hi N^(2e) for "
               "N ≥ N0, q(N) = E ms(X_N), ms(v) = Σ_j v_j² / dim; upper only: lo = none. Input x has (ξ; lo_x, hi_x, "
               "N0_x). Nothing is stated below a certificate's threshold: the mean square is integrable for N ≥ N0 "
               "(`Conc`); a precondition's facts about its inputs' laws hold beyond its own N0 or the input's. Stated "
               "at every N ≥ 1: structural facts (sizes, index maps, an executed op's weights for every draw), the "
               "node's own draws (its parameter's rows, a bias draw) and the update's declaration (its moments and "
               "cross terms, `UpdateDecl`; an update's rows independent of the input, `IndepRows`). A size of "
               "exponent f lies in [c_f, C_f] N^f, a scalar s of exponent σ has s² in [a, b] N^(2σ). The exponent is "
               "the generated rule's (`Rules/Gen.lean`) in the branch named; N0 is the inputs' max unless stated. "
               "Step t: weights W0 + U, the update U declaring each parameter's k-th moments E Σ_j |U_j|^k / size "
               "≤ C N^(k e) and the cross terms of two tensors' changes "
               "|E Σ_j Δa_j Δb_j / dim| ≤ C N^(2e) (`UpdateDecl`). A tensor's change Δ = X^t − X^0 has an exponent "
               "e_c (or none) per engine channel c ∈ {shared, local, prop, prop_grown}; its step certificate, at the "
               "node's order k, bounds E dmom_k(Δ), dmom_k(Δ) = Σ_j |Δ_j|^k / dim: lo Σ_c N^(k e_c) ≤ E dmom_k(Δ) ≤ "
               "hi Σ_c N^(k e_c) beyond N0 (lo only when two-sided). An input's change certificate is (e_c; hi_Δ, "
               "lo_Δ, N0_Δ) at order k. Every certificate bounds an expectation only (the expected mean square or "
               "moment): a lower bound does not imply non-collapse in probability. An init certificate also carries a "
               "law (`LawHolds`, beyond N0, each part optional): m4 M, the entry fourth moment: dmom_4(x) integrable "
               "and E dmom_4(x) ≤ M N^(4ξ) (so E ms(x)² ≤ M N^(4ξ)); gmix T, entry i has law ∫ N(0, v) dρ_i(v) (a "
               "centred Gaussian scale mixture) with E_ρi v² ≤ T N^(2ξ) E_ρi v; rows L, the entries in L's rows (R rows of K "
               "entries at declared indices) nonnegative and each row summing to 1, for every draw (a softmax's "
               "output). The effective m4 is m4, or 3 T⁺ hi "
               "from gmix (E x_i⁴ = 3 E_ρi v², T⁺ = max(T, 0)). And its deps (`DepsHold`): the named random draws it "
               "is a measurable function of; under `Sources` the joins of disjoint sets of draws are independent, so "
               "tensors with disjoint deps are independent. A node's own draws (`src`: its parameter's random init, "
               "e.g. its weight p) are fresh when absent from every input's deps; its deps are its own draws and its "
               "inputs'; a non-parameter draw (a dropout mask) is refused: deps none there and downstream. A change "
               "certificate carries neither. A certificate rests on its node's kind's stated assumptions (`Node.stated`, the "
               "primitive's `assumes`) but those the node's precondition discharges (`Node.discharged`, named in its "
               "hypotheses), and on its inputs'. \"Given G\": conditionally on a "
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
    "stack_state": "a depth stack's certificate bounds its state (its start plus its entries, which a depth read reads "
                   "over n), not the executed tensor (the entries side by side): an obligation on the stack and its "
                   "reads together",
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
    "stack_state": r"the stack's state",
    "blocks": r"uniform (?:over the L blocks|in l)\b",
    "change_law": r"cross-Gram|E⟨Δ|non-cancellation|coherent change|independent of the change|"
                  r"change's (?:law|dependence)|non-radial|built by the same steps|‖Δ\w*‖_∞",
    "own_draw": r"Bernoulli|non-parameter draw|dropout mask",
    "update_law": r"independent of x0|\bU independent|‖U‖_op|operator norm|\bU = η|update's (?:law|structure|dependence)",
}



@dataclass(frozen=True)
class Obligation:
    """``pre``: the precondition's Lean name, applied to the binders ``params``; ``module``: its file `Pre/<module>`;
    ``hyp`` / ``concl``: the precondition and the transfer bound with explicit constants (``{hyp:<id>}`` /
    ``{concl:<id>}`` inline another obligation's); ``proved_by``: the theorem proving ``obl_<id>``; ``witness``: the
    theorem showing ``pre`` satisfiable and the certificate computed on it (axiom-checked); ``related``:
    proved claims related to its mathematics, not a proof; ``named``: its kinds, or the function deriving them from
    the stage (read once the primitives are imported); ``needs``: a `FACTS` key, or empty when local; ``part``: the
    part of the conclusion that needs it, when the rest is local; ``conditional_on``: its `Claim.conditional_on`;
    ``rests``: its `Claim.rests`."""
    id: str
    named: tuple[str, ...] | Callable[[str], tuple[str, ...]]
    stage: str
    pre: str
    module: str
    hyp: str
    concl: str
    proved_by: str
    witness: str
    related: tuple[str, ...] = ()
    params: tuple[str, ...] = ()
    needs: str = ""
    part: str = ""
    conditional_on: tuple[str, ...] = ()
    rests: tuple[Stated, ...] = ()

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
        local = (f"Needs{f' ({self.part} only)' if self.part else ''}: {self.needs}: {FACTS[self.needs]}."
                 if self.needs else "Local.")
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
    execution attributes, binding only the stream count); at step
    not a stream op (`stream_role`: the engine gives it the stream's change, not its rule's)."""
    from ..exponents import ONE
    from ..graph import Graph, Op
    from ..primitives import PRIMITIVES
    from ..rulelang import Change, Input
    from ..rulelang.lean import dispatch
    direction, leaf = ("forward", Input) if stage == "init" else ("delta", Change)

    class Probe(dict):
        def __missing__(self, key):
            raise KeyError(self, key)

    def identity(kind):
        primitive = PRIMITIVES[kind]
        attrs = Probe(depth=ONE) if primitive.stream_role == "start" else Probe()
        try:
            return primitive.value_preserving_inputs(Op(kind, (x,), x, attrs=attrs)) == (0,)
        except KeyError as error:
            if not error.args or error.args[0] is not attrs:
                raise
            return False  # an instruction requiring extra execution attributes is not an unconditional identity

    graph = Graph()
    x = graph.input("x", graph.dim("d", width=1))
    return tuple(kind for kind, rs in dispatch()[direction].items()
                 if isinstance(rule := getattr(rs, direction), leaf) and rule.index == 0
                 and identity(kind)
                 and (stage == "init" or PRIMITIVES[kind].stream_role is None))


def _o(stage: str, id: str, kinds: str | Callable[[str], tuple[str, ...]], module: str, hyp: str, concl: str,
       related: str = "", *, pre: str, proved_by: str, witness: str, params: tuple[str, ...] = (),
       needs: str = "", part: str = "", conditional_on: tuple[str, ...] = (), rests: tuple[Stated, ...] = ()
       ) -> Obligation:
    return Obligation(id, tuple(kinds.split()) if isinstance(kinds, str) else kinds, stage, pre, module, hyp, concl,
                      proved_by, witness, tuple(related.split()), params, needs, part, conditional_on, rests)


def _init(*args, **kwargs) -> Obligation:
    return _o("init", *args, **kwargs)


def _step(*args, **kwargs) -> Obligation:
    return _o("step", *args, **kwargs)


_LINEAR = ("(C : Pre.LinearConsts)", "(gauss : Bool)")
_SCALE = ("(kf : ℝ → ℝ)", "(cHi cLo N0 : ℝ)")
_DRAW = ("(C : DrawConsts)",)
_CONVEX_NOT_MAX = ("Not max_k hi_k: X, Y iid uniform on {0, √2} (E X² = 1), weights the indicator of the larger, give "
                   "E max(X², Y²) = 3/2 > 1.")
STEP_INPUT = ("One input with a step certificate (init certificate; change of order k with channel exponents e_c "
              "and constants (hi_Δ, lo_Δ, N0_Δ)), the node's order k")
_PRODUCT = ("The node's order 2 and needs 4 (a changed input's change certificate of order 4); the parameter p of "
            "scales (σ, μ, μ) (`solve._scales`: grown = μ); beyond N0 the update U of msz a.e.-measurable entries; "
            "its fourth moment declared (E dmom_4(U) ≤ C4 N^(4μ)); the inputs' step entries a.e.-measurable; a "
            "probability law. M: an input's init entry fourth moment (its certificate's effective m4; without one, "
            "or without C4, no change constants and no certificate)")
_PRODUCT_CONCL = ("Upper only, order 2, at the rule's channels ({rule} routed by actingRoutes), by Cauchy–Schwarz over "
                  "the terms, the entries and the draw: E dmom_2 ≤ T Σ_terms √(E ms4 a) √(E ms4 b) over the change's "
                  "T terms a·b, whose scales ({scales}) each lie in a channel. n (n_a, n_b): the number of channels in "
                  "which the input's change certificate is nonzero (≤ 4)")

INIT: tuple[Obligation, ...] = (
    _init("act_exec", "act", "Act",
          "fn with a Gaussian moment witness w (E φ(Z)² ≤ hi_w v for Z ~ N(0, v); φ(z)² ≤ lip z²; with a lower "
          "moment m, m(T) E_ρ v ≤ E_ρ E φ(Z_v)² on every mixing law ρ of finite mean, for the bounded activations "
          "those with E_ρ v² ≤ T E_ρ v: relu, silu, gelu, identity any ρ; gelu_tanh, hardswish (hi_w = 1/2) m = 1/4 "
          "any ρ; tanh m = 1/(1 + 3T); relu6 (hi_w = 1/2) m = max(1/2 − T/48, (1/8)/(1/2 + T/48)²); sin (hi_w = 1) "
          "m = max(1 − T, 1/(1 + T)²)); the witness's executed op (`actOp`) entrywise, the input's size. The "
          "input's law (and entry measurability) is read from its certificate.",
          "Exponent ξ. Input gmix T (T⁺ = max(T, 0)): (ξ; m(T⁺) lo_x, hi_w hi_x, N0_x); otherwise upper only, "
          "hi = lip hi_x (any law). Law: m4 = lip² M (φ⁴ ≤ lip² z⁴), M the input's effective m4 (its m4, or "
          "3 T⁺ hi_x from its gmix: E x_i⁴ = 3 E_ρ v²); no gmix. Deps the input's.",
          "act_silu_lower_identity_holds act_gelu_lower_identity_holds act_tanh_lower_identity_holds",
          pre="Pre.actExec", params=("{fn : String}", "(w : Pre.ActMoments fn)"),
          proved_by="AbsInt.act_kindSound",
          witness="AbsInt.actExec_witness"),
    _init("add_dominant", "add", "Add",
          "Ops.biasAdd of two inputs of the output's size, any joint law.",
          "Exponent max(α, β) (ADD_FORWARD): hi = 2(hi_a + hi_b); when b's exponent ≤ a's componentwise: if "
          "hi_b < lo_a, lo = (√lo_a − √hi_b)² (L² Minkowski); else if b's exponent is strictly below a's along the "
          "ray (gap g), lo = lo_a/4 beyond N0 = (4 hi_b/lo_a)^(1/(2g)); else lo = none. Law: m4 = "
          "(M_a^(1/4) + M_b^(1/4))⁴ when both inputs have an effective one (Minkowski in L⁴ over draw × entry; "
          "≤ 8(M_a + M_b), tight at a = b); deps the union.",
          "add_bound_identity_holds",
          pre="Pre.addDominant", proved_by="AbsInt.add_kindSound",
          witness="AbsInt.add_witness"),
    _init("identity_exec", identity_kinds, "Shape",
          "One input, no pretrained part, executed as the identity, the input's size.",
          "Exponent ξ, the input's certificate (moment facts and deps; the row layout dropped).", pre="Pre.identityExec",
          proved_by="AbsInt.identity_kindSound",
          witness="AbsInt.identity_pre_witness"),
    _init("position_reduce_orthogonal", "position_reduce", "Reduce",
          "Given the kind's stated assumptions (`Node.stated`: the primitive's), the K reduced positions of each "
          "output entry pairwise orthogonal in L² at init beyond N0 (E x_(p,i) x_(p',i) = 0, p ≠ p'); "
          "executed as kf Σ_(p < K) x_(p,i) (Ops.sumFin, Ops.scaleBy) over a bijection of (position, output entry) "
          "onto the input's entries; no pretrained part; not read coherent at init (`initCoherent` unset); beyond "
          "N0, K ∈ [c_K, C_K] N^size, kf² ∈ [k_lo, k_hi] N^(2κ).",
          "Exponent ξ + size/2 + κ, exact: E ms(y) = kf² K E ms(x), (ξ + size/2 + κ; k_lo c_K lo_x, k_hi C_K hi_x, "
          "max(N0_x, N0)), conditional on the stated assumption. No law; deps the input's.",
          "sum_of_mean_plus_noise_identity_holds", pre="Pre.positionReduceOrthogonal",
          params=("(C : Pre.ReduceConsts)",), proved_by="AbsInt.positionReduce_kindSound",
          witness="AbsInt.absint_reduce_witness", needs="cross_entry", rests=(INDEPENDENT_POSITIONS,)),
    _init("scale_constant", "scale", "Shape",
          "Ops.scaleBy by kf N with kf² ∈ [cLo, cHi] N^(2κ) beyond N0 (cLo > 0), the input's size.",
          "Exponent κ + ξ: (κ + ξ; cLo lo_x, cHi hi_x, max(N0_x, N0)). Law: m4 = cHi² M_x (x's effective m4), "
          "gmix = cHi T_x; deps the input's.",
          "gain_forward_identity_holds",
          pre="Pre.scale", params=_SCALE, proved_by="AbsInt.scale_kindSound",
          witness="AbsInt.scale_pre_witness"),
    _init("linear_fresh_gaussian", "linear", "Linear",
          "Ops.linear by kf with weights whose rows are functions of the node's own draw p (its parameter), "
          "L²-orthogonal of second moment s² (gauss: s G, G's rows standard Gaussian), the sources independent "
          "(`Sources`), p fresh (absent from the input's deps); σ present, no coherent init component; beyond "
          "N0_C: fan-in in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ). A lookup (selects: a "
          "one-hot input) reads f = 0 (LINEAR_LOOKUP), so its vocabulary lies in [a, b]: a fixed one-hot size.",
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, N0_C)). "
          "Law (gauss only), with c = b sHi kHi and the input's effective m4 M: m4 = 3 c² M (E y_i⁴ = 3 kf⁴ s⁴ "
          "E‖x‖⁴ ≤ 3 kf⁴ s⁴ d² E (1/d) Σ x_j⁴); gmix = c M / lo_x (given x, y_i ~ N(0, kf² s² ‖x‖²)). "
          "Deps p and the input's.",
          "linear_init_forward_identity_holds linear_lookup_identity_holds", pre="Pre.freshGaussianLinear",
          params=_LINEAR, proved_by="AbsInt.linear_init_kindSound",
          witness="AbsInt.linear_fresh_witness"),
    _init("grouped_fresh_gaussian", "grouped", "Linear",
          "A broadcast grouped op (every member reads the whole input x; one dense Ops.linear by the members' "
          "stacked G·out × in matrix): {hyp:linear_fresh_gaussian}",
          "{concl:linear_fresh_gaussian}",
          "linear_init_forward_identity_holds", pre="Pre.freshGaussianLinear", params=_LINEAR,
          proved_by="AbsInt.grouped_init_kindSound",
          witness="AbsInt.grouped_fresh_witness"),
    _init("reshape_bijection", "reshape", "Shape",
          "One input, no pretrained part, Ops.reindex by a bijection of the entries.",
          "Exponent ξ, the input's certificate (moment facts and deps; the row layout dropped).", "reshape_forward_identity_holds",
          pre="Pre.reshapeExec",
          proved_by="AbsInt.reshape_kindSound",
          witness="AbsInt.reshape_pre_witness"),
    _init("act_offset", "act", "ActMore",
          "fn with a witness w: its executed op φ (`actOp`; sigmoid: Ops.sigmoid; hardsigmoid: Ops.hardSigmoid; "
          "softplus: Ops.softplus, torch's threshold 20; sqrt_softplus: Ops.sqrtSoftplus; bounded_decay: "
          "Ops.boundedDecay = min(exp(−5 σ(z)), 1 − 2^(−24))), φ(z)² ≤ a + b|z| + c z² (a, b, c ≥ 0), "
          "2 lo ≤ φ(z)² + φ(−z)² with lo > 0 (so φ(0) ≠ 0); φ entrywise, the input's size, "
          "nonempty at every N ≥ 1; a probability law. The input's law is read from its certificate.",
          "Exponent 0; the rule requires ξ ≤ 0, which is what keeps the output O(1) (softplus and sqrt_softplus grow "
          "with their input): hi = a + b √hi_x + c hi_x; lo = lo_w when the input has a gmix "
          "(symmetric entries), else none; N0 = N0_x. Witnesses: sigmoid, hardsigmoid [1/4, 1]; softplus "
          "[(log 2)², 2 (log 2)² + 2 hi_x]; sqrt_softplus [log 2, log 2 + √hi_x]; bounded_decay "
          "[min(e^(−5), 1 − 2^(−24))², 1]. No law fact; deps the input's.",
          "act_sigmoid_forward_identity_holds act_softplus_forward_identity_holds "
          "act_hardsigmoid_forward_identity_holds bounded_decay_forward_identity_holds",
          pre="Pre.actOffsetExec", params=("{fn : String}", "(w : Pre.ActOffsetMoments fn)"),
          proved_by="AbsInt.actOffset_kindSound",
          witness="AbsInt.actOffsetExec_witness"),
    _init("act_range", "act", "ActMore",
          "fn with a witness w: its executed op φ (`actOp`; exp: Real.exp) with lo ≤ φ(z)² ≤ hi for |z| ≤ M "
          "(M ≥ 0, lo > 0); the input's entries a.s. in the range |x_i| ≤ M at every N ≥ 1 "
          "(`assumptions.bounded_input_range`); φ entrywise, the input's size, nonempty at every N ≥ 1; a "
          "probability law.",
          "Exponent 0 (the rule requires ξ ≤ 0): exact within [lo, hi] at every N ≥ 1, whatever the input's law; "
          "N0 = N0_x. Witness: exp (any M ≥ 0: [e^(−2M), e^(2M)]) at M = 1 on tanh of a unit Gaussian row (random, "
          "|x_i| < 1), [e^(−2), e²]. No law fact; deps the input's.",
          "act_exp_forward_identity_holds",
          pre="Pre.actRangeExec", params=("{fn : String}", "(w : Pre.ActRangeMoments fn)"),
          proved_by="AbsInt.actRange_kindSound",
          witness="AbsInt.actRangeExec_witness", needs="as_bound"),
    _init("add_orthogonal", "add", "AddMore",
          "Ops.biasAdd of two inputs of the output's size, any joint law; the sources independent (`Sources`). The "
          "inputs are orthogonal (`Cert.orth`) when their certificates' deps are tracked and disjoint and one has a "
          "gmix: independent, one centred, so E a_j b_j = 0.",
          "Exponent max(α, β) (ADD_FORWARD). Orthogonal inputs: exact, E ms = E ms(a) + E ms(b); hi = hi_a + hi_b, "
          "lo the sum of the lo of the terms componentwise ≥ both (`termsLo`), N0 = max(N0_a, N0_b). Otherwise "
          "add_dominant's constants. Law: add_dominant's m4; deps the union.",
          "add_forward_identity_holds", pre="Pre.addOrthogonal", proved_by="AbsInt.add_orth_kindSound",
          witness="AbsInt.add_orth_witness"),
    _init("offset_centered", "offset", "AddMore",
          "Ops.offsetBy a fixed deterministic table c with ms(c) ∈ [cLo, cHi] beyond N0 (cLo > 0), the "
          "input's size.",
          "Exponent max(ξ, 0) (ADD_FORWARD). Input with a gmix (centred): exact, E ms = E ms(x) + ms(c); hi = hi_x "
          "+ cHi, lo = lo_x if ξ ≥ 0 componentwise, cLo if ξ ≤ 0, lo_x + cLo at ξ = 0 (`termsLo`), N0 = max(N0_x, "
          "N0). Otherwise add_dominant's constants for x and the table (0; cLo, cHi). No law; deps the input's.",
          "add_forward_identity_holds", pre="Pre.offsetCentered", params=("(c : ℝ → ℕ → ℝ)", "(cLo cHi N0 : ℝ)"),
          proved_by="AbsInt.offset_kindSound",
          witness="AbsInt.offset_witness"),
    _init("bias_random_init", "bias score_bias", "AddMore",
          "B the node's own draw (`MeanZeroDraw`: a function of its parameter p's source, entries in L² of mean "
          "zero), fresh (p absent from x's deps), the sources independent; E ms(B) ∈ [sLo, sHi] N^(2σ) beyond N0_C "
          "(sLo > 0), σ the parameter's random part; Ops.biasAdd of x and B (score_bias: the table's entry at each "
          "index, as executed).",
          "Exponent max(ξ, σ) (ADD_FORWARD). Exact: E ms = E ms(x) + E ms(B); hi = hi_x + sHi, lo = lo_x if ξ ≥ σ "
          "componentwise, sLo if σ ≥ ξ, lo_x + sLo if ξ = σ (`termsLo`), N0 = max(N0_x, N0_C). No law; deps p and "
          "the input's.",
          "add_forward_identity_holds", pre="Pre.biasRandom", params=_DRAW, proved_by="AbsInt.biasAdd_kindSound",
          witness="AbsInt.bias_witness"),
    _init("lerp_orthogonal", "lerp", "Lerp",
          "A random init weight only (a deterministic one: lerp_deterministic): w the node's own draw "
          "(`MeanZeroDraw` of its parameter p), fresh (p absent from a's and b's deps), the sources independent; "
          "every entry's E w_j² ∈ [sLo, sHi] N^(2σ) beyond N0_C (sLo > 0, the output nonempty); Ops.lerpMix "
          "(a + w (b − a)) of two inputs of the output's size. a, b orthogonal (`Cert.orth`) when their deps are "
          "tracked and disjoint and one has a gmix.",
          "Exponent max(a, σ + b, σ + a) (sum of gain paths). Orthogonal inputs: exact, E ms = E ms(a) + avg_j E w_j² "
          "(E a_j² + E b_j²); hi = (1 + sHi) hi_a + sHi hi_b, lo the sum of the terms' lo (lo_a; sLo lo_b; "
          "sLo lo_a) over those componentwise ≥ all three (`termsLo`). Otherwise upper only, three times that hi "
          "(lerp² ≤ 3 (a² + w² b² + w² a²)). N0 = max(N0_a, N0_b, N0_C). No law; deps p and the inputs'.",
          "lerp_forward_identity_holds", pre="Pre.lerpOrthogonal", params=_DRAW, proved_by="AbsInt.lerp_kindSound",
          witness="AbsInt.lerp_witness"),
    _init("lerp_deterministic", "lerp", "Lerp",
          "A deterministic weight w (a function of N alone), every w_j² ≤ sHi N^(2σ) beyond N0 (sHi ≥ 0), σ the "
          "parameter's declared scale; Ops.lerpMix (a + w (b − a)) of two inputs of the output's size, any law.",
          "Exponent max(a, σ + b, σ + a) (sum of gain paths). Upper only (lerp² ≤ 3 (a² + w² b² + w² a²) pathwise): hi "
          "= 3 (hi_a + sHi hi_b + sHi hi_a), no lo, N0 = max(N0_a, N0_b, N0). No law; deps p and the inputs'.",
          "lerp_forward_identity_holds", pre="Pre.lerpDeterministic", params=("(w : ℝ → ℕ → ℝ)", "(sHi N0 : ℝ)"),
          proved_by="AbsInt.lerpDet_kindSound",
          witness="AbsInt.lerpDet_witness"),
    _init("concat_parts", "concat", "Concat",
          "Any law; parts ps (the engine's input sizes s_i, the dominant one tot) of sizes d_i ∈ [c_i, C_i] N^(s_i) "
          "(c_i > 0), the output's d ∈ [ct, Ct] N^tot (ct > 0) and nonempty beyond N0; Ops.concat2 nested over the "
          "parts, laid out by a bijection of the entries.",
          "Exponent max_i (a_i + s_i/2 − tot/2) (CONCAT_FORWARD). Exact: E ms = Σ_i d_i E ms(x_i) / d; hi = "
          "Σ_i C_i hi_i / ct, lo the sum of c_i lo_i / Ct over the parts whose term is componentwise ≥ every part's "
          "(`termsLo`), N0 = the max of the inputs' and N0. Law (`concatLaw`, every part having the fact): entry "
          "fourth moment Σ_i C_i M_i / ct (M_i part i's, m4 or 3 max(T_i, 0) hi_i; exactly E ms4 = Σ_i d_i E ms4(x_i) / d) "
          "where each 4 a_i + s_i − tot ≤ 4 a_j + 2 s_j − 2 tot for some j (≤ 4 times the output's exponent); "
          "Gaussian-mixture ratio max_i max(T_i, 0) where each a_i ≤ some part's term (each entry is some part's). "
          "Deps the union.",
          "concat_forward_identity_holds", pre="Pre.concatParts",
          params=("(ps : List CatPart)", "(tot : Rules.Exp)", "(ct Ct N0 : ℝ)"), proved_by="AbsInt.concat_kindSound",
          witness="AbsInt.concat_witness"),
    _init("depth_push_append", "depth_push", "Concat",
          "Any law; the stack (input 0) and the pushed entry (input 1) concatenated (Ops.concat2) by a bijection of "
          "the entries, beyond N0 the stack at least L > 0 times the entry's size and the output nonempty; the op's "
          "depth of value ≥ 0 along the ray (the rule requires the entry plus it ≤ the stack componentwise).",
          "Exponent the stack's (the rule's: RESIDUAL_FORWARD's stream term). Exact: E ms = (d_s E ms(stack) + "
          "d_e E ms(entry)) / (d_s + d_e); hi = max(hi_stack, hi_entry), lo = L/(L+1) lo_stack, N0 = max(N0_stack, "
          "N0_entry, N0). No law; deps the union.",
          "concat_forward_identity_holds", pre="Pre.depthPushAppend", params=("(L N0 : ℝ)",),
          proved_by="AbsInt.depthPush_kindSound",
          witness="AbsInt.depthPush_witness"),
    _init("gain_bounded", "gain", "Gain",
          "Ops.gainMul by a deterministic gain w with every w_j² ∈ [cLo, cHi] N^(2σ) beyond N0 (cLo > 0, the output "
          "nonempty), σ the parameter's declared scale; the input's size.",
          "Exponent σ + ξ (GAIN_FORWARD): (σ + ξ; cLo lo_x, cHi hi_x, max(N0_x, N0)). Law: m4 = cHi² M_x (x's "
          "effective m4), gmix = cHi T_x; deps the input's.",
          "gain_forward_identity_holds", pre="Pre.gainBounded", params=("(w : ℝ → ℕ → ℝ)", "(cHi cLo N0 : ℝ)"),
          proved_by="AbsInt.gain_kindSound",
          witness="AbsInt.gain_witness"),
    _init("grouped_batched", "grouped", "LinearMore",
          "A batched grouped op: the stacked G·O × fi member weights, row i applied (Ops.linear by kf) to the slice "
          "of fi entries of its own member (a bijective layout of the input and of the output); rows functions of "
          "the node's own draw p, L²-orthogonal of second moment s², the sources independent (`Sources`), p fresh "
          "(absent from the input's deps); σ present, no coherent init component; beyond N0_C: output nonempty, "
          "the per-member fan-in fi in [a, b] N^f, s² ∈ [sLo, sHi] N^(2σ), kf² ∈ [kLo, kHi] N^(2κ).",
          "Exponent σ + f/2 + ξ + κ (LINEAR_INIT_FORWARD), exact: E ms(y) = kf² s² fi E ms(x) (each row against "
          "its member's slice), so (a sLo kLo lo_x, b sHi kHi hi_x, max(N0_x, N0_C)). No law fact; deps p and the "
          "input's.",
          "linear_init_forward_identity_holds", pre="Pre.groupedBatched", params=("(C : Pre.LinearConsts)",),
          proved_by="AbsInt.grouped_batched_kindSound",
          witness="AbsInt.grouped_batched_witness"),
    _init("shortconv_random_taps", "shortconv", "LinearMore",
          "One input of sequences × positions × channels (a bijective layout), the output in its layout, executed "
          "as Ops.shortConv on each sequence (primitives.shortconv.short_conv: the zero-padded short causal "
          "convolution y_(b,t,c) = Σ_(j<K) w_(c,j) x_(b,t−j,c)); σ present: channel c's K taps functions of the node's own "
          "draw p, L²-orthogonal of second moment s², the sources independent (`Sources`), p fresh (absent from "
          "the input's deps); no pretrained part; the kernel size's exponent 0 on the ray (K fixed); beyond N0_C: "
          "1 ≤ K ≤ C_K, s² ∈ [a, b] N^(2σ).",
          "Exponent σ + kernel/2 + ξ = σ + ξ (SHORTCONV_WINDOW's random-taps term): E y_(b,t,c)² = s² Σ_(j ≤ t) "
          "E x_(b,t−j,c)², each input entry in at least one window (its own tap) and at most K, so "
          "s² E ms(x) ≤ E ms(y) ≤ s² K E ms(x): (a lo_x, b C_K hi_x, max(N0_x, N0_C)). No law fact; deps p and "
          "the input's. σ absent without a pretrained part: the rule fails (no certificate).",
          "shortconv_window_identity_holds", pre="Pre.shortconvRandomTaps", params=("(C : Pre.ShortconvConsts)",),
          proved_by="AbsInt.shortconv_kindSound",
          witness="AbsInt.shortconv_witness"),
    _init("norm_eps_dominated", "norm", "Norm",
          "RMS (l2 = false) or unit-L2 norm: Ops.rmsnormGain / Ops.l2normGain (eps ≥ 0) of each of P positions of "
          "D normalised entries (a bijective layout, the output in it), a deterministic gain with g_j² ∈ "
          "[gLo, gHi] N^(2γ) (gLo > 0), γ the rule's gain exponent (the gain parameter's σ, or 0 without one); no "
          "pretrained part; output nonempty and, l2, D ∈ [cD, CD] N^size (cD > 0) beyond N0_C. The input's lower "
          "constant lo_x and effective m4 M (its m4, or 3 T⁺ hi_x from its gmix). No hypothesis on eps beyond "
          "eps ≥ 0: the constant map checks eps against the input's certificate (the eps-free branch of the rule).",
          "Exponent γ (RMS_NORM_OUTPUT), γ − size/2 for l2 (L2_NORM_OUTPUT). Upper, deterministic "
          "(Σ_j out_j² = Σ_j g_j² x_j²/(T + eps), T the statistic): gHi, l2 gHi/cD. Lower only when the input has "
          "lo_x and M and eps ≤ k N^τ beyond a threshold N_e, k = lo_x (rms) or cD lo_x (l2), τ = 2ξ (rms) or "
          "2ξ + size (l2), which bounds eps ≤ c E ms(x) (c = D for l2, else 1): N_e = (eps/k)^(1/τ) for τ > 0, "
          "0 for τ ≤ 0 if eps = 0 or (τ = 0 and eps ≤ k), else no lower constant. Then t/(t + eps) ≥ "
          "t/(2A) − t²/(4A²) for eps ≤ A and (Σ_j x_j²)² ≤ D Σ_j x_j⁴ within each position give "
          "ms(out) ≥ gLo N^(2γ) (ms(x)/(2A) − c ms4(x)/(4A²)); at A = c M N^(4ξ)/E ms(x), "
          "E ms(out) ≥ gLo N^(2γ) (E ms x)²/(4 c M N^(4ξ)): lo = gLo lo_x²/(4M) = gLo/(4 K_x) (K_x = M/lo_x²), "
          "l2 over CD; threshold max(N0_x, N0_C, N_e). No law fact; deps the input's.",
          "rms_norm_output_identity_holds rms_norm_output_lower_identity_holds l2_norm_output_identity_holds "
          "l2_norm_output_lower_identity_holds", pre="Pre.normEpsDominated",
          params=("(C : Pre.NormConsts)", "(l2 : Bool)"), proved_by="AbsInt.norm_kindSound",
          witness="AbsInt.norm_witness"),
    _init("attend_coherent", "attend", "Mix",
          "No pretrained part; executed as Ops.attendMap (primitives.attend.attend) through layout bijections: "
          "output entry (l, q, c) = Σ_k p_lqk v_lkc over K ≤ CK keys (the rule's keys of value 0 along the ray), the "
          "probabilities (input 0) at pix (l, q, k), the values (input 1) at vix (l, k, c), any joint law; each "
          "output entry's keys reading, in order, one row of the rows input 0's certificate carries (its law's rows "
          "L, set only by a softmax and dropped by every pass-through kind: K entries per row; else the fact is "
          "missing and the transfer UNKNOWN), so p ≥ 0 summing to 1 over each entry's keys for every draw beyond "
          "N0_p; a probability law, the own draws' sources measurable, the output nonempty. Discharges spread "
          "attention (any row-stochastic weights).",
          "Exponent the rule's in either branch (ATTEND_MEAN_PLUS_NOISE: its noise term keys/2 + weight + noise "
          "dominates ξ_v, keys being 0 and the probabilities' exponent ≥ 0 since E ms(p) ≥ 1/CK², each probability "
          "read once per value channel). Upper only: hi = CK hi_v ((Σ_k p_k v_k)² ≤ Σ_k v_k², Jensen; each value "
          f"read once per query), N0 the inputs' max. {_CONVEX_NOT_MAX} No law; deps the inputs'.",
          "attend_coherent_bound_identity_holds attend_sq_le_sum_sq",
          pre="Pre.attendFixed", params=("(CK : ℝ)",), proved_by="AbsInt.attend_kindSound",
          witness="AbsInt.attend_witness"),
    _init("depth_read_convex", "depth_read", "Mix",
          "No pretrained part; executed as Ops.depthRead (primitives.depth_read.depth_read: softmax over the sources "
          "of the query's dot with their RMS-normalised keys, any eps) through layout bijections: output entry "
          "(l, f) reads position l's stack entries (input 0) then partial sums (input 1), the query a function of "
          "the node's own draws measurable for their sources; at most two inputs (the op's input sizes), input a of "
          "size ≤ load_a od (load ≥ 0; each entry read once); the rule's stack depth of value 0 along the ray; any "
          "joint law of query and inputs.",
          "Exponent the rule's at a zero or random pseudo-query (the stack and the partial over n, "
          "DEPTHMIX_UNIFORM_WEIGHTS: each input's for a depth of value 0). Upper only: hi = Σ_a load_a hi_a, N0 the "
          f"inputs' max. {_CONVEX_NOT_MAX} No law; deps the node's own draws and the inputs'.",
          "attend_sq_le_sum_sq",
          pre="Pre.depthReadFixed", params=("(load : ℕ → ℝ)",), proved_by="AbsInt.depthRead_kindSound",
          witness="AbsInt.depthRead_witness"),
    _init("pool_fixed_any", "pool", "Mix",
          "No pretrained part; executed as Ops.pool or, with overlap, Ops.poolOverlap (primitives.pool.pool: per "
          "channel the block softmax of the biased logits times the values, block 0's previous half masked) through "
          "layout bijections, the bias a function of the node's own draws measurable for their sources; two inputs, "
          "the values (input 0) and the logits, of one size d ≤ load_0 od (each value read once), load ≥ 0 and zero "
          "off the values; the rule's block size of value 0 along the ray; any joint law of logits and values.",
          "Exponent the rule's (CONVEX_MEAN_PLUS_NOISE: its noise term x − size/2 = ξ for a block of value 0, in "
          f"either branch). Upper only: hi = load_0 hi_x, N0 the inputs' max. {_CONVEX_NOT_MAX} No law; deps the "
          "node's own draws and the inputs'.",
          "attend_sq_le_sum_sq",
          pre="Pre.poolFixed", params=("(load : ℕ → ℝ)",), proved_by="AbsInt.pool_kindSound",
          witness="AbsInt.pool_witness"),
    _init("softmax_fixed_keys", "softmax", "Softmax",
          "One input, the scores, of the output's size: the executed softmax (primitives.softmax.softmax: "
          "Ops.softmaxRow unmasked, Ops.causalSoftmaxRow causal) on each of R ≥ 1 rows of K ∈ [cK, CK] keys laid "
          "out by a bijection ix of the entries (cK > 0), the rule's keys of value 0 along the ray; any scores; a "
          "probability law. Discharges spread attention (bounded keys, any scores).",
          "Exponent −keys = 0 (SOFTMAX_UNIFORM_INIT). Every row is a probability vector for every draw, so its "
          "squares sum to within [1/K, 1] (Cauchy–Schwarz, p ≤ 1) and ms(P) ∈ [1/K², 1/K]: two-sided hi = 1/cK, "
          "lo = 1/CK², N0 the input's. Law: m4 = 1/cK (p⁴ ≤ p²) and rows ix. Deps the scores'.",
          "softmax_uniform_init_identity_holds",
          pre="Pre.softmaxFixed", params=("(cK CK : ℝ)",), proved_by="AbsInt.softmax_kindSound",
          witness="AbsInt.softmax_witness"),
    _init("sinkhorn_fixed_size", "sinkhorn", "Sinkhorn",
          "One input, the logits, of the output's size: Ops.sinkhorn (any iters, eps ≥ 0) on each of a nonempty "
          "batch of n × n matrices (any batch size), n ≥ 1 and the rule's rows of value 0 along the ray (n of scale "
          "N^0); a probability law.",
          "Exponent −rows = 0 (SINKHORN_EXECUTED). hi = 1 (entries in (0, 1]). When 2 eps (n + eps) ≤ 1 (at the "
          "shipped eps = 1e-6: n < 5·10^5), lo = 1/(4 n²) for every draw and any logits: the last step normalises "
          "columns to sums S/(S + eps) ≥ 1/2, since every column sum before it is ≥ eps (the start's entries are ≥ "
          "eps; a row step of a matrix with column sums in [1/2, 1] has column sums ≥ 1/(2(n + eps))), and "
          "Σ_i P_ij² ≥ (Σ_i P_ij)²/n (within a factor 4 of the 1/n² that column sums of 1 give); otherwise upper "
          "only. N0 = N0_x. Law: m4 = 1; deps the logits'.",
          "sinkhorn_executed_identity_holds",
          pre="Pre.sinkhornFixed", params=("(n iters : ℕ)", "(eps : ℝ)"), proved_by="AbsInt.sinkhorn_kindSound",
          witness="AbsInt.sinkhorn_witness"),
    _init("expand_copies", "expand", "ShapeInit",
          "One input, no pretrained part; executed as Ops.expandCopies, K N ≥ 1 copies of every entry, laid out by a "
          "bijection of the output onto feature × copy (any layout: repeat_interleave or a broadcast); any law.",
          "Exponent ξ (EXPAND_FORWARD), exact: the input's certificate (ms and entry fourth moment kept pointwise, "
          "the entries input entries: moment facts and deps kept, the row layout dropped).",
          "expand_forward_identity_holds", pre="Pre.expandRepeat", proved_by="AbsInt.expand_kindSound",
          witness="AbsInt.expand_witness"),
    _init("rope_rotation", "rope", "ShapeInit",
          "One input of the output's size, no pretrained part; its entries the P N rows of h N + h N features (a "
          "bijection onto row × feature), row p rotated by Ops.ropeFreq (freq N) (scale N) (inverse N) at its position "
          "t N p (rotate-half, any frequencies, position scale and direction); any law.",
          "Exponent ξ (ROPE_ROTATION), exact per row: rotating each feature pair keeps every row's Σ x², so "
          "ms(y) = ms(x) pointwise: (lo_x, hi_x, N0_x). Law: m4 = 2 M, M the input's effective m4 (u⁴ + w⁴ ≤ "
          "(a² + b²)² ≤ 2(a⁴ + b⁴)); no gmix. Deps the input's.",
          "rope_rotation_identity_holds", pre="Pre.ropeRows", proved_by="AbsInt.rope_kindSound",
          witness="AbsInt.rope_witness"),
    _init("keymask_visible", "keymask", "ShapeInit",
          "No keymask op on reals: the torch keymask fills the masked scores with −inf, which no real tensor holds, "
          "and the softmax after it reads only the visible ones, so the node's tensor is its visible scores: "
          "Ops.reindex of the input by an injection σ N of the od N visible entries into the d N scores, a fixed set "
          "(window and block modes; top-k, chosen by a selector draw, is not covered). One input, no pretrained "
          "part, the rule's restriction branch (no hidden self-contraction diagonal); beyond N ≥ 1, od > 0 and "
          "d ≤ a od; any law.",
          "Exponent ξ (KEYMASK_RESTRICTION), upper only: every even power's average over the visible entries is at "
          "most d/od ≤ a times the input's, pointwise: (a hi_x, N0_x). Law: m4 = a M (M the input's m4), the "
          "input's gmix (its entries are input entries); deps the input's.",
          "keymask_restriction_identity_holds", pre="Pre.keymaskVisible", params=("(a : ℝ)",),
          proved_by="AbsInt.keymask_kindSound",
          witness="AbsInt.keymask_witness"),
    _init("zero_exact", "zero", "ShapeInit",
          "One input; executed as the zero tensor.",
          "Exponent the rule's (input 0); q ≡ 0: upper only, hi = 0 at every N ≥ 1 (N0 = 0). Law: m4 = 0; deps the "
          "input's.",
          pre="Pre.zeroTensor", proved_by="AbsInt.zero_kindSound",
          witness="AbsInt.zero_pre_witness"),
    _init("linear_zero_init", "linear", "ShapeInit",
          "σ absent (the rule's zero-init branch); executed as Ops.linear by kf with weights W ≡ 0.",
          "q ≡ 0 whatever the rule's exponent (LINEAR_ZERO_INIT_GROWN, read from the grown part): upper only, "
          "hi = 0 at every N ≥ 1 (N0 = 0). Law: m4 = 0; deps the input's.",
          "linear_zero_init_grown_identity_holds", pre="Pre.linearZero", proved_by="AbsInt.linearZero_kindSound",
          witness="AbsInt.linearZero_pre_witness"),
    _init("bias_zero_init", "bias score_bias", "ShapeInit",
          "One input of the output's size; σ absent, the grown part of exponent g (the rule reads it); executed as "
          "Ops.biasAdd of bias entries ≡ 0 (broadcast or indexed).",
          "Exponent max(ξ, g) (ADD_FORWARD) ≥ ξ, the output the input: (hi_x, N0_x), lo = lo_x when g ≤ ξ "
          "componentwise, else upper only. Law the input's (held at the larger exponent); deps the input's.",
          "add_forward_identity_holds", pre="Pre.biasZero", proved_by="AbsInt.biasZero_kindSound",
          witness="AbsInt.biasZero_witness"),
    _init("spatial_transform_fixed", "spatial_transform", "ShapeInit",
          "Constant padding and integer-factor nearest upsampling, no cropping: one input, no pretrained part; executed as "
          "Ops.reindex by σ N of the input with the pad constant c appended (Ops.concat2), every input entry read "
          "K N times; beyond N ≥ 1 the output nonempty and the copies a fraction q = K d / od ∈ [1 − πhi, 1 − πlo] "
          "of it (0 ≤ πlo ≤ πhi < 1); the rule's insertsConstant flag set only when c ≠ 0 and πlo > 0, unset only "
          "when c = 0 or πhi = 0; the law a probability measure; any input law.",
          "E avg_k = q E avg_k(x) + (1 − q) c^k exactly. Exponent ξ, max(ξ, 0) when a constant is inserted: "
          "hi = hi_x + πhi c²; lo = (1 − πhi) lo_x when no constant is inserted or ξ ≥ 0 componentwise, πlo c² when "
          "one is and ξ ≤ 0 componentwise, else none; N0_x. Law: m4 = M + πhi c⁴, M the input's effective m4; deps "
          "the input's.",
          pre="Pre.spatialPad", params=("(πlo πhi c : ℝ)",), proved_by="AbsInt.spatial_kindSound",
          witness="AbsInt.spatial_witness"),
    _init("mul_fourth_moment", "mul", "Product",
          "Ops.mulElem of two inputs of the output's size, any joint law, no pretrained part. UNKNOWN "
          "(`Node.missingFact`) unless both inputs "
          "have an effective m4 M_a, M_b (each its m4, or 3 T⁺ hi from its gmix): a = b = X, X a scaled "
          "Student-t(3) entry (E X² = 1, E X⁴ = ∞), holds (0; hi 1) but X² has no integrable mean square.",
          "Exponent α + β (MUL_FORWARD). Upper only: hi = √(M_a M_b), N0 = max(N0_a, N0_b) (a_i² b_i² ≤ "
          "(t a_i⁴ + b_i⁴/t)/2 for every t > 0, so E ms ≤ √(E ms4(a) E ms4(b))). No law; deps the union.",
          "mul_forward_identity_holds", pre="Pre.mulFourth", proved_by="AbsInt.mul_kindSound",
          witness="AbsInt.mul_witness"),
    _init("contract_self_diagonal", "contract", "Product",
          "Ops.contract per block (`contractExec`: score (g, q, k) = kf Σ_c a_(g,q,c) b_(g,k,c) over layouts of "
          "the inputs and scores) of two inputs, any joint law (e.g. contract(x, x)), on the rule's coherent branch "
          "(same inputs, or init-coherent along every contracted dim), no pretrained part; beyond N0_C the "
          "contracted size d ≤ Cd N^(over) and kf² ≤ kHi N^(2 factor). UNKNOWN unless both inputs have an "
          "effective m4 M_a, M_b (mul_fourth_moment's counterexample: a certificate implies none).",
          "Exponent α + β + over + factor (CONTRACT_SELF_DIAGONAL; CONTRACT_COHERENT_SCORE for distinct inputs). "
          "Upper only: hi = kHi Cd² √(M_a M_b), "
          "N0 = max(N0_a, N0_b, N0_C) (S² ≤ kf² ‖a_q‖² ‖b_k‖², ‖a_q‖⁴ ≤ d Σ_c a_qc⁴, so ms(S) ≤ kf² d² (t ms4(a) "
          "+ ms4(b)/t)/2 for every t > 0). The diagonal's lower bound (E S_qq² ≥ (kf d s²)², contract_self_lower) "
          "is one score's, not the mean square over all scores: no lower constant. No law; deps the union.",
          "contract_self_diagonal_identity_holds contract_self_lower_identity_holds", pre="Pre.contractCoherent",
          params=("(C : Pre.ContractConsts)",), proved_by="AbsInt.contract_kindSound",
          witness="AbsInt.contract_witness"),
)

STEP: tuple[Obligation, ...] = (
    _step("identity_step", identity_kinds, "StepShape",
          f"{STEP_INPUT}; executed as the identity at init and at step t, the input's size; no pretrained part.",
          "Change exponents per channel the input's (rule: change 0): (hi_Δ, lo_Δ when two-sided, N0_Δ); init "
          "the input's certificate.",
          pre="Pre.identityStep", proved_by="AbsInt.identity_stepKindSound",
          witness="AbsInt.identity_step_witness"),
    _step("reshape_step", "reshape", "StepShape",
          f"{STEP_INPUT}; executed as Ops.reindex by a bijection of the entries at init and at step t.",
          "Change exponents per channel the input's (RESHAPE_FORWARD of the change): (hi_Δ, lo_Δ when two-sided, "
          "N0_Δ); init the input's certificate.", pre="Pre.reshapeStep", proved_by="AbsInt.reshape_stepKindSound",
          witness="AbsInt.reshape_step_witness"),
    _step("scale_step", "scale", "StepShape",
          f"{STEP_INPUT}; executed as Ops.scaleBy by a deterministic kf N at init and at step t, kf² ∈ [cLo, cHi] "
          "N^(2κ) beyond N0 (cLo > 0).",
          "Channels shifted by κ (GAIN_FORWARD of the change, sigma = κ); E dmom_k exactly |kf|^k times the input's: "
          "(cHi^(k/2) hi_Δ, cLo^(k/2) lo_Δ when two-sided, max(N0_Δ, N0)).",
          pre="Pre.scaleStep", params=_SCALE, proved_by="AbsInt.scale_stepKindSound",
          witness="AbsInt.scale_step_witness"),
    _step("linear_step_outer", "linear", "StepAligned",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); a use not under a "
          "route (support_over absent; a routed use's shared / local split is open); the node's order 2 "
          "and needs 4; live parameter p of update exponent μ; Ops.linear by kf with init weights W0 fresh against "
          "x0 (the node's own draw, as in linear_fresh_gaussian, constants C) at init and W0 + U at step t; U of size "
          "od·n_in with a.e.-measurable entries, any law and any dependence on x0 and W0, its fourth moment "
          "declared (E dmom_4(U) ≤ C4 N^(4μ)); the rule's update gain g (from the declared structure) one term "
          "with f ≤ g; beyond CΔ.N0: od > 0, n_in ≤ b N^f, kf² ≤ kHi N^(2κ). The input's entry fourth moment M "
          "(its certificate's effective m4; without one its change constants are UNKNOWN). For two-sided: g = f "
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
          proved_by="AbsInt.linear_step_aligned_kindSound",
          witness="AbsInt.absint_step_witness_hidden", needs="update_law", part="the two-sided part"),
    _step("linear_step_unchanged_input", "linear", "StepLinear",
          "One input, unchanged (x^t = x^0), within its init certificate (ξ; lo_x, hi_x, N0_x); a use not under a "
          "route (support_over absent; a routed use's shared / local split is open); the node's order "
          "and needs 2; Ops.linear by kf with init weights W0 fresh against x0 (the node's own draw, as in "
          "linear_fresh_gaussian, constants C) at init and W0 + U at step t. Independence model: U's rows "
          "L²-orthogonal of second moment u², independent of x0 at every N ≥ 1 (a gradient update correlates "
          "with x0; this models only an update "
          "independent of the input it acts on). Precondition, not derived from the update declaration (whose "
          "moment bound is not used): beyond CΔ.N0, fan-in in [a, b] N^f, u² ∈ [sLo, sHi] N^(2μ) with μ the "
          "node's update exponent, kf² ∈ [kLo, kHi] N^(2κ); the rule's update gain g (from the declared "
          "structure) has f ≤ 2g.",
          "The change kf U x0 has E ms = kf² u² n_in E ms(x0) exactly (exponent μ + f/2 + κ + ξ); the rule's "
          "shared channel μ + g + κ + ξ bounds it from above: hi = b sHi kHi hi_x beyond max(N0_x, CΔ.N0), loose "
          "by N^(g − f/2) in scale when 2g > f. Two-sided (lo = a sLo kLo lo_x) only for the independent "
          "structure (2g = f).", "independent_update_action_identity_holds",
          pre="Pre.linearStepUpdate", params=("(C CΔ : Pre.LinearConsts)", "(two : Bool)"),
          proved_by="AbsInt.linear_step_kindSound",
          witness="AbsInt.absint_step_witness", needs="update_law",
          conditional_on=("an update independent of the input it acts on (an independence model nothing checks)",)),
    _step("expand_step", "expand", "StepShapeMore",
          f"{STEP_INPUT}. At init: {{hyp:expand_copies}} The same copies at step t.",
          "Channels the input's (EXPAND_FORWARD of the change); E dmom_k exactly the input's (the copies): (hi_Δ, "
          "lo_Δ when two-sided, N0_Δ). Init: {concl:expand_copies}",
          "expand_forward_identity_holds", pre="Pre.expandStep", proved_by="AbsInt.expand_stepKindSound",
          witness="AbsInt.expand_step_witness"),
    _step("keymask_step", "keymask", "StepShapeMore",
          f"{STEP_INPUT}. At init: {{hyp:keymask_visible}} The same visible set at step t; the change's entries "
          "measurable.",
          "Upper only: E dmom_k(Δout) ≤ (d/od) E dmom_k(Δ) ≤ a E dmom_k(Δ) (the visible entries' sum is at most "
          "the whole's): (a hi_Δ, N0_Δ) at the input's channels (KEYMASK_RESTRICTION of the change). No lower "
          "constant: a change on the masked entries leaves the visible ones unchanged (scores (0, 1), visible {0}: "
          "Δout = 0). Init: {concl:keymask_visible}",
          "keymask_restriction_identity_holds", pre="Pre.keymaskStep", params=("(a : ℝ)",),
          proved_by="AbsInt.keymask_stepKindSound",
          witness="AbsInt.keymask_step_witness"),
    _step("rope_step", "rope", "StepShapeMore",
          f"{STEP_INPUT}, k ≥ 2. At init: {{hyp:rope_rotation}} The same positions at step t; the change's entries "
          "measurable.",
          "Δout = rope(Δ) rowwise (linear); each pair keeps its squared norm and |a'|^k + |b'|^k ≤ (a² + b²)^(k/2) "
          "≤ 2^(k/2−1)(|a|^k + |b|^k), both ways, so E dmom_k(Δout) ∈ [2^(1−k/2), 2^(k/2−1)] E dmom_k(Δ): "
          "(2^(k/2−1) hi_Δ, 2^(1−k/2) lo_Δ when two-sided, N0_Δ) at the input's channels (ROPE_ROTATION of the "
          "change); exact at k = 2. Init: {concl:rope_rotation}",
          "rope_rotation_identity_holds", pre="Pre.ropeStep", proved_by="AbsInt.rope_stepKindSound",
          witness="AbsInt.rope_step_witness"),
    _step("spatial_transform_step", "spatial_transform", "StepShapeMore",
          f"{STEP_INPUT}. At init: {{hyp:spatial_transform_fixed}} The same pad constant at step t.",
          "The pad entries do not change: exactly E dmom_k(Δout) = q E dmom_k(Δ), q = K d / od ∈ [1 − πhi, 1]: "
          "(hi_Δ, (1 − πhi) lo_Δ when two-sided, N0_Δ) at the input's channels (change 0). Init: "
          "{concl:spatial_transform_fixed}",
          pre="Pre.spatialStep", params=("(πlo πhi c : ℝ)",), proved_by="AbsInt.spatial_stepKindSound",
          witness="AbsInt.spatial_step_witness"),
    _step("zero_step", "zero", "StepShapeMore",
          f"{STEP_INPUT}. At init: {{hyp:zero_exact}} The zero tensor at step t.",
          "The rule gives no channel; Δout ≡ 0, so E dmom_k(Δout) = 0: constants (0, none, 0). Init: "
          "{concl:zero_exact}",
          pre="Pre.zeroStep", proved_by="AbsInt.zero_stepKindSound",
          witness="AbsInt.zero_step_witness"),
    _step("concat_step", "concat", "StepShapeMore",
          "Parts with step certificates (a changed one of the node's order k), any number. At init, with the parts: "
          "{hyp:concat_parts} The same concatenation at step t. UNKNOWN (StepNode.orderGap = concatGap) at k ≠ 2 "
          "unless every input size is the dominant one: k = 4, a size-1 part changed by 1 beside an unchanged "
          "size-N part gives E dmom_4 = 1/(N + 1) against the rule's N^(−2) (concat_step_gap).",
          "Exactly E dmom_k(Δout) = Σ_i (d_i/d) E dmom_k(Δ_i); part i's share is within [c_i/Ct, C_i/ct] "
          "N^(s_i − tot), and the rule (CONCAT_FORWARD of the changes) scales its channels by N^(k(s_i − tot)/2), "
          "the same at k = 2 or s_i = tot. Upper Σ_i C_i max(hi_i, 0)/ct (each channel's max dominates every "
          "part's term); when two-sided, lower c_i lo_i/Ct if part i is the only changed one (the output's channels "
          "are its), none when two change; beyond the max of the inputs' thresholds and N0. Init: "
          "{concl:concat_parts}",
          "concat_forward_identity_holds", pre="Pre.concatStep",
          params=("(ps : List CatPart)", "(tot : Rules.Exp)", "(ct Ct N0 : ℝ)"),
          proved_by="AbsInt.concat_stepKindSound",
          witness="AbsInt.concat_step_witness"),
    _step("gain_step", "gain", "StepProduct",
          f"One input x with a step certificate (init ξ, N0_x; change channels e_c, hi_Δ, N0_Δ). At init: "
          f"{{hyp:gain_bounded}} At step t Ops.gainMul by w + U, the update's msz entries broadcast over the input's "
          f"P copies (entry i reads U at i mod msz). {_PRODUCT}.",
          _PRODUCT_CONCL.format(rule="GAIN_DELTA", scales="σ + e_c, μ + ξ shared, μ + e_c under grown + e_c")
          + ". The change Δx w + x0 U + Δx U, T = 3, ms4(w) ≤ cHi² N^(4σ). hi = 3 (n √(cHi² hi_Δ) + √(C4 M) + "
          "n √(C4 hi_Δ)) beyond max(N0_x, N0_Δ, N0). Init: {concl:gain_bounded}",
          "gain_delta_identity_holds", pre="Pre.gainStep", params=("(w : ℝ → ℕ → ℝ)", "(cHi cLo N0 : ℝ)"),
          proved_by="AbsInt.gain_step_kindSound",
          witness="AbsInt.gain_step_witness"),
    _step("lerp_step", "lerp", "StepProduct",
          f"Two inputs a, b with step certificates. At init: {{hyp:lerp_orthogonal}} Executed as Ops.lerpMix by the "
          f"init weights W0 (of the output's size; beyond N0 a.e.-measurable, E ms4(W0) ≤ Cw N^(4σ)) at init and "
          f"by W0 + U at step t, U broadcast as in gain_step. {_PRODUCT}.",
          _PRODUCT_CONCL.format(rule="composed gain changes", scales="e_c of a; σ + e_c; μ + a, μ + b shared; μ + e_c under "
                                "grown + e_c")
          + ". The change Δa + W0 Δb − W0 Δa + U b − U a + U Δb − U Δa (lerpMix = a + w (b − a)), T = 7. hi = 7 "
          "(n_a √hi_Δa + n_b √(Cw hi_Δb) + n_a √(Cw hi_Δa) + √(C4 M_a) + √(C4 M_b) + n_b √(C4 hi_Δb) + n_a √(C4 "
          "hi_Δa)) beyond the max of the inputs' thresholds (init and change) and N0. Init: {concl:lerp_orthogonal}",
          "lerp_delta_identity_holds", pre="Pre.lerpStep", params=("(C : DrawConsts)", "(Cw N0 : ℝ)"),
          proved_by="AbsInt.lerp_step_kindSound",
          witness="AbsInt.lerp_step_witness"),
    _step("lerp_det_step", "lerp", "StepProduct",
          f"Two inputs a, b with step certificates. At init: {{hyp:lerp_deterministic}} At step t Ops.lerpMix by "
          f"w + U, U broadcast as in gain_step. {_PRODUCT}.",
          "lerp_step's conclusion with Cw = sHi² (ms4(w) ≤ sHi² N^(4σ)), N0 the init's. Init: "
          "{concl:lerp_deterministic}",
          "lerp_delta_identity_holds", pre="Pre.lerpDetStep", params=("(w : ℝ → ℕ → ℝ)", "(sHi N0 : ℝ)"),
          proved_by="AbsInt.lerpDet_step_kindSound",
          witness="AbsInt.lerpDet_step_witness"),
    _step("shortconv_step", "shortconv", "StepProduct",
          f"One input x with a step certificate (init ξ, N0_x; change channels e_c, hi_Δ, N0_Δ). At init: "
          f"{{hyp:shortconv_random_taps}} Executed with the (Ch, K) taps read row-major from the flat init weights "
          f"W0 (msz = Ch K entries; beyond N0 a.e.-measurable, E ms4(W0) ≤ Cw N^(4σ)) at init and from W0 + U at "
          f"step t; K ≤ C_K. {_PRODUCT}.",
          _PRODUCT_CONCL.format(rule="SHORTCONV_WINDOW", scales="σ + e_c, μ + ξ shared, μ + e_c under grown + e_c")
          + ". The change Σ_j (W0_j Δu_j + U_j u0_j + U_j Δu_j) (u_j tap j's zero-padded window, its ms4 at most "
          "the input's), T = 3K, and Σ_j √(E ms4 W0_j) ≤ K √(E ms4 W0) over the taps. hi = 3 C_K² (n √(Cw hi_Δ) "
          "+ √(C4 M) + n √(C4 hi_Δ)) beyond max(N0_x, N0_Δ, N0). Init: {concl:shortconv_random_taps}",
          "shortconv_window_identity_holds", pre="Pre.shortconvStep",
          params=("(C : Pre.ShortconvConsts)", "(Cw N0 : ℝ)"), proved_by="AbsInt.shortconv_step_kindSound",
          witness="AbsInt.shortconv_step_witness"),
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
    declared `Primitive.draw_law`: a dropout mask), "param" for a parameter whose init is random unless zero
    (`PARAM_KINDS` starting at `Start.DRAW`: a matrix applied or a random bias); kinds not listed
    draw nothing."""
    from ..defn.term import Start
    from ..primitives import PARAM_KINDS, PRIMITIVES
    noisy = {kind for kind, p in PRIMITIVES.items() if hasattr(p, "draw_law")}
    return {kind: "noise" if kind in noisy else "param" for kind, p in sorted(PRIMITIVES.items())
            if kind in noisy or (kind in PARAM_KINDS and getattr(p, "initial", Start.DRAW) is Start.DRAW)}


def _draws_lean() -> str:
    """`draws()` as `drawTable`: what `AbsInt.FOp.src` reads."""
    rows = [f"({json.dumps(kind)}, .{draw})" for kind, draw in draws().items()]
    return "\n".join([_header("the primitives (`claims.obligations.draws`: `Primitive.noise_channel`, `PARAM_KINDS`, "
                              "`Primitive.initial`)"), "namespace TensorEngine.AbsInt", "",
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
