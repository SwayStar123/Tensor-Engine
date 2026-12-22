"""The abstract interpreter (task 70): the composition theorem over a graph, the per-kind obligations stated in Lean
(`obligations.py`, each proved), and nondegenerate instances of it.

Lean: statements in `formal/TensorEngine/Generated/AbsInt.lean` (each proved obligation reads `AbsInt.obl_<id>`,
generated into `AbsInt/Obligations.lean`); proofs in `formal/TensorEngine/Proofs/AbsInt.lean` from
`formal/TensorEngine/AbsInt/`. No rule computes from these claims."""
from __future__ import annotations

from .core import Claim, claim_exports
from .obligations import OBLIGATIONS, generated_files

AREA = "AbsInt"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.AbsInt.Obligations", "TensorEngine.AbsInt.ObligationsStep",
                                  "TensorEngine.AbsInt.ReduceWitness", "TensorEngine.AbsInt.WitnessNorm",
                                  "TensorEngine.AbsInt.WitnessParallel", "TensorEngine.AbsInt.StepWitnessHidden")
LEAN_OPENS: tuple[str, ...] = ("TensorEngine.AbsInt", "TensorEngine.Rules", "MeasureTheory")
# each obligation's own witness (its precondition satisfiable, nondegenerate), axiom-checked
EXTRA_THEOREMS: tuple[str, ...] = tuple(dict.fromkeys(o.witness for o in OBLIGATIONS))

_USED_BY = ("verification of the engine's composed init derivation (`propagate` over `Rules/Gen.lean`'s rules, as "
            "`solve.evaluate` runs them): every tensor's executed expected mean square within its certificate where "
            "every node meets the precondition of a proved obligation of its kind")

ABSINT_OF_KINDS = Claim(
    name="absint_of_kinds",
    used_by=_USED_BY,
    statement=("Init soundness from per-kind obligations. Along a ray (A, r), r ≥ 0: for a graph whose certificate "
               "run (`certRun`, each node's generated rule and its constants) succeeds, executed by a net whose "
               "inputs hold their certificates and whose nodes compute their executed ops, with every node's kind "
               "locally sound under some precondition holding there (`KindSound`), every tensor's mean square is "
               "integrable beyond its certificate's threshold and its expectation lies within the certificate, with "
               "its law facts (entry fourth moment, Gaussian scale mixture, row-stochastic rows) and sources "
               "(`Facts`), given the certificate's stated assumptions (or it is UNKNOWN: an input is, the node names a "
               "missing input fact (`missingFact`), or its rule fails), and when none is UNKNOWN the exponents are "
               "the engine's (`propagate`). Proof: induction over the graph (`absint_init_sound`)."),
    terms=(),
    lean_identity=("∀ {Ω : Type} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop} "
                   "{S : String → ℝ → MeasurableSpace Ω}, "
                   "(∀ a, 0 ≤ r a) → ∀ (μ : Measure Ω) (X : Net Ω) (nodes : List (Node Ω)) (env : List Cert) "
                   "(final : List (Except String Cert)), "
                   "∀ (hd_certificate_run : certRun env nodes = some final), "
                   "(∀ i (hi : i < env.length), ConcF A r asm S μ (X.dim i) (X.val i) env[i]) → "
                   "∀ (hd_network_execution : ∀ k (hk : k < nodes.length), "
                   "X.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec), "
                   "(∀ k (hk : k < nodes.length), ∃ pre, KindSound nodes[k].op.op.kind pre ∧ "
                   "pre A r asm S nodes[k] μ (X.inputs nodes[k].op.inputs) (X.dim (env.length + k))) → "
                   "(∀ i (hd_value_index : i < final.length), ConcE A r asm S μ (X.dim i) (X.val i) final[i]) ∧ "
                   "((∀ v ∈ final, ∃ c, v = .ok c) → ∃ es, propagate (env.map (·.exp)) (nodes.map Node.rule) = "
                   "some es ∧ List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) final es)"),
)

_STEP_USED_BY = ("verification of the engine's change propagation over t steps (`changeNode`; `solve._propagate`'s "
                 "sweep for graphs without stream ops): every tensor's init expected mean square and its change's "
                 "expected moment within its step certificate where every node meets the precondition of a proved "
                 "obligation of its kind")

ABSINT_STEP_OF_KINDS = Claim(
    name="absint_step_of_kinds",
    used_by=_STEP_USED_BY,
    statement=("Step-t soundness from per-kind obligations. Along a ray, r ≥ 0: for an update U having its declared "
               "moments and the tensors their declared cross terms, a graph whose step run (`stepRun`: each node's "
               "change rule, its moment-order needs and constants) succeeds, executed at init by X0 and at step t "
               "by X (weights W0 + U), the inputs within their step values and every node's kind locally sound "
               "under a precondition holding there (`StepKindSound`): given the stated assumptions, beyond their "
               "thresholds every tensor's init mean square and its change's moment of the node's order are integrable "
               "and their expectations lie within its step value (or it is UNKNOWN: an input is, the node names a "
               "missing fact or moment, or its change rule does not hold at its order (`missing`), or its rule or "
               "change constants fail). Proof: induction over the graph (`absint_step_sound`)."),
    terms=(),
    lean_identity=("∀ {Ω : Type} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop} "
                   "{S : String → ℝ → MeasurableSpace Ω}, "
                   "(∀ a, 0 ≤ r a) → ∀ (d : UpdateDecl) (μ : Measure Ω) (U : Update Ω), d.MomentSat A r μ U → "
                   "∀ (X0 X : Net Ω), (∀ a b e C, d.cross a b = some (e, C) → "
                   "CrossBound A r μ (.of X0 X a) (.of X0 X b) e C) → "
                   "∀ (nodes : List (StepNode Ω)) (env : List StepCert) (final : List (Except String StepCert)), "
                   "∀ (hd_certificate_run : stepRun d env nodes = some final), "
                   "(∀ i (hi : i < env.length), StepConc A r asm S μ (.of X0 X i) (.ok env[i])) → "
                   "∀ (hd_network_execution : ∀ k (hk : k < nodes.length), "
                   "X0.Computes (env.length + k) nodes[k].op.inputs nodes[k].exec), "
                   "∀ (hd_network_execution : ∀ k (hk : k < nodes.length), "
                   "X.Computes (env.length + k) nodes[k].op.inputs (nodes[k].execT U)), "
                   "(∀ k (hk : k < nodes.length), ∃ pre, StepKindSound nodes[k].op.op.kind pre ∧ "
                   "pre A r asm S d nodes[k] μ U (nodes[k].op.inputs.map fun j => (j, .of X0 X j)) "
                   "(X0.dim (env.length + k))) → "
                   "∀ i (hd_value_index : i < final.length), StepConc A r asm S μ (.of X0 X i) final[i]"),
)

ABSINT_STEP_SWEEP = Claim(
    name="absint_step_sweep",
    used_by=_STEP_USED_BY,
    statement=("The step exponents are the sweep's: when no tensor of a successful step run is UNKNOWN, its "
               "exponents are the sweep (`sweep`) of the nodes with every op's stream field erased, for any streams. "
               "So they are the engine's `solve._propagate` sweep only for graphs where no op has a stream role (no "
               "residual streams): a stream op's change there is its stream's accumulated change, not its rule's."),
    terms=(),
    lean_identity=("∀ {Ω : Type} (d : UpdateDecl) (nodes : List (StepNode Ω)) (env : List StepCert) "
                   "(final : List (Except String StepCert)), "
                   "∀ (hd_certificate_run : stepRun d env nodes = some final), "
                   "(∀ v ∈ final, ∃ c, v = .ok c) → ∀ (S : Streams), ∃ vals, "
                   "sweep true (nodes.map fun n => ⟨n.op.op, n.op.inputs, n.op.p, n.op.ctx, none⟩) "
                   "(env.map StepCert.val) S = some (vals, S) ∧ "
                   "List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.val = e) final vals"),
)

ABSINT_WITNESS = Claim(
    name="absint_witness",
    used_by=_USED_BY,
    statement=("The init theorem is not vacuous: on the width ray, an all-ones input of size ⌈N⌉ through the engine's "
               "Mlp2 ops (a Gaussian linear map, a relu, a quarter-scaled copy of the linear output, the residual add "
               "of the two, a scale by N^(-1/2), a second Gaussian linear map on the random sum, a tanh) runs with "
               "every tensor known and two-sided, and every executed tensor lies within its certificate (expected "
               "mean square, law facts, sources), the exponents the engine's (nonzero from the scale on). Every node "
               "meets its kind's local precondition: the tanh's lower constant comes from the second linear map's "
               "propagated Gaussian-mixture ratio (`linearLaw` of the entry fourth moment carried from the input)."),
    terms=(),
    lean_identity=("∀ asm : String → Prop, certRun witnessEnv witnessNodes = some witnessFinal ∧ "
                   "(∀ i (hd_value_index : i < witnessFinal.length), ConcE AbsInt.wA (fun _ => 1) asm "
                   "witnessSrc gaussianEntries (witnessNet.dim i) (witnessNet.val i) witnessFinal[i]) ∧ "
                   "∃ es, propagate (witnessEnv.map (·.exp)) (witnessNodes.map Node.rule) = some es ∧ "
                   "List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) witnessFinal es"),
)

def _graph_witness(name: str, stem: str, ops: str, statement: str) -> Claim:
    """A composed init witness over an engine example graph (`Rules/Examples*.lean`): nodes `<stem>Nodes` running the
    graph's ops `ops`, executed by `<stem>Net`, certificates `<stem>Final`, sources `pairSrc <stem>Src`."""
    nodes, final, net = f"{stem}Nodes", f"{stem}Final", f"{stem}Net"
    return Claim(
        name=name,
        used_by=_USED_BY,
        statement=statement,
        terms=(),
        lean_identity=(f"∀ asm : String → Prop, {nodes}.map (·.op) = {ops}.map GOp.toFOp ∧ "
                       f"certRun [constCert 1 1] {nodes} = some {final} ∧ "
                       f"(∀ i (hd_value_index : i < {final}.length), ConcE AbsInt.wA (fun _ => 1) asm "
                       f"(pairSrc {stem}Src) gaussianEntries ({net}.dim i) ({net}.val i) {final}[i]) ∧ "
                       f"∃ es, propagate ([constCert 1 1].map (·.exp)) ({nodes}.map Node.rule) = some es ∧ "
                       f"List.Forall₂ (fun v e => ∃ c, v = .ok c ∧ c.exp = e) {final} es"))


_GRAPH_RUN = ("executed with iid standard Gaussian weights scaled to each parameter's declared init scale, each "
              "parameter drawing its own block of one Gaussian field, on an all-ones input of one entry along the "
              "width ray (sizes as stated): the nodes run exactly the graph's ops, every tensor is known, every node "
              "meets its kind's local precondition, every executed tensor lies within its certificate (expected mean "
              "square, law facts, sources) and the exponents are the engine's (`propagate`)")

ABSINT_WITNESS_MLP2 = _graph_witness("absint_witness_mlp2", "mlp", "Mlp2.ops", (
    f"The init theorem applies to the engine's whole Mlp2 graph (`Mlp2.ops`: W_in, zero-init bias b_in, relu, "
    f"W_h1, zero-init b_h1, relu, W_out, zero-init b_out; hidden width ⌈N⌉, one output entry) {_GRAPH_RUN}. "
    "Two-sided up to W_out's output (exponent -1/2); b_out's certificate is upper only, at the rule's exponent 0 "
    "(its grown part's) above its input's."))

ABSINT_WITNESS_CATNORM = _graph_witness("absint_witness_catnorm", "cat", "CatNorm.ops", (
    f"The init theorem applies to the engine's whole CatNorm graph (`CatNorm.ops`: two linear embeddings W_1, W_2 "
    f"of the input, their concat as torch.cat, an RMS norm without a gain over all concatenated features with "
    f"torch's eps 1e-12, the readout W_out; embeddings of ⌈N⌉ entries, concat and norm of 2⌈N⌉, one output "
    f"entry) {_GRAPH_RUN}. Every tensor is two-sided: the concat carries the "
    "entry fourth moment Σ_i (C_i/ct) M_i = 12 + 12 = 24 (`concatLaw`), so the norm's lower constant "
    "is 1 · (1/2)² / (4 · 24) = 1/384, and the readout's; the norm's eps ≤ E ms(cat) = 1."))

ABSINT_WITNESS_ATTN_PREFIX = _graph_witness("absint_witness_attn_prefix", "attn", "(Attn.ops.take 5)", (
    f"The init theorem applies to the engine's Attn graph up to its projections (`Attn.ops.take 5`: the embedding, "
    f"the RMS norm ln with its unit gain over ⌈N⌉ features and torch's eps 1e-12, W_q, W_k, W_v; every tensor "
    f"but the input of ⌈N⌉ entries) {_GRAPH_RUN}. "
    "Every tensor is two-sided, the norm's lower constant 1/48 from the embedding's entry fourth moment. The next "
    "node, contract(q, k), meets no proved precondition: q and k are distinct parameters' outputs without init "
    "coherence and carry no entry fourth moment."))

ABSINT_WITNESS_PARALLEL = _graph_witness("absint_witness_parallel", "par", "(Parallel.ops.take 14)", (
    "The init theorem applies to the engine's parallel block up to its scores (`Parallel.ops.take 14`: the "
    "embedding; W_q and RoPE; W_k, RoPE and expand of the one kv head to the query heads; W_v and expand; W_gate, "
    f"SiLU, W_up, their product, W_down and a LayerScale gain of 1; every row rotated at position 1; heads "
    f"max(⌈N/2⌉, 1) of head_dim 2, d_model = 2·heads, one kv head (k, v of 2 entries, expanded to 2·heads), d_ff "
    f"⌈N⌉) {_GRAPH_RUN}. "
    "Two-sided up to the SiLU; the product is upper only (√(M_a M_b) from both inputs' entry fourth moments), and so "
    "are W_down and the gain. The next node, contract(q_rope, k_rep), meets no proved precondition (distinct "
    "parameters' outputs without init coherence); past it, the window keymask's ragged visible rows meet no softmax "
    "precondition either (fixed K per row, and torch keeps the masked zeros)."))

OBLIGATION_CLAIMS: tuple[Claim, ...] = tuple(
    Claim(name=f"obl_{o.id}",
          used_by=f"{_USED_BY if o.stage == 'init' else _STEP_USED_BY}; the local transfer of its kinds under "
                  f"`{o.pre}`",
          statement=o.math, terms=(), lean_identity=f"AbsInt.obl_{o.id}", conditional_on=o.conditional_on,
          rests=o.rests)
    for o in OBLIGATIONS)

ABSINT_STEP_WITNESS = Claim(
    name="absint_step_witness",
    used_by=_STEP_USED_BY,
    statement=("The step theorem is not vacuous: on the width ray, an unchanged all-ones input, the engine's Mlp2 "
               "hidden linear op declared with an independent update structure, Gaussian init weights and an "
               "independent Gaussian update of the node's declared update exponent, and a stop_gradient on it run "
               "with every step value known and the linear output changed, two-sided and tight (Θ(N^(-1/2)) RMS "
               "change), and every tensor's init and change lie within its step value in expected moment."),
    terms=(),
    lean_identity=("∀ asm : String → Prop, stepRun stepDecl [stepIn] stepNodes = some stepFinal ∧ "
                   "stepOut.2.changed ∧ stepOut.2.lo.isSome ∧ ∀ i (hd_value_index : i < stepFinal.length), "
                   "StepConc AbsInt.wA (fun _ => 1) asm witnessSrc gaussianEntries (.of stepNet0 stepNet i) "
                   "stepFinal[i]"),
)

ABSINT_REDUCE_WITNESS = Claim(
    name="absint_reduce_witness",
    used_by=f"{_USED_BY}; the stated assumptions a certificate rests on (`AbsInt.Node.stated`: the primitives' "
            "`assumes` but those a precondition discharges)",
    statement=("A precondition resting on a stated assumption is not vacuous: on the width ray, the engine's mean over "
               "⌈N⌉ iid standard Gaussian positions (position_reduce, size width, factor width^(-1)) runs with the "
               "output known, two-sided of exponent −1/2, its certificate's stated assumptions the kind's "
               "(`statedOf`, generated from `Primitive.assumes`: INDEPENDENT_POSITIONS), nonempty, and every tensor "
               "within its certificate given them; the positions' orthogonality, which the precondition reads only "
               "under that assumption, holds."),
    terms=(),
    lean_identity=("∀ (asm : String → Prop) (S : String → ℝ → MeasurableSpace WΩ), "
                   "certRun [reduceIn] [reduceNode] = some [.ok reduceIn, .ok reduceOut] ∧ "
                   "reduceOut.stated = statedOf \"position_reduce\" ∧ reduceOut.stated ≠ [] ∧ "
                   "∀ i (hd_value_index : i < 2), ConcE AbsInt.wA (fun _ => 1) asm S gaussianEntries (reduceNet.dim i) "
                   "(reduceNet.val i) [.ok reduceIn, .ok reduceOut][i]"),
)

ABSINT_STEP_WITNESS_ALIGNED = Claim(
    name="absint_step_witness_aligned",
    used_by=_STEP_USED_BY,
    statement=("The step theorem covers the aligned rule on an update of SGD's shape: on the width ray, the engine's "
               "Mlp2 hidden linear op declared aligned, Gaussian init weights and a rank-one update δ x0ᵀ (δ an "
               "independent Gaussian vector, not a computed gradient) on the deterministic all-ones input it acts "
               "on, of the declared update exponent, runs with the output changed, Θ(1) and two-sided, and every "
               "tensor's init and change within its step value in expected moment."),
    terms=(),
    lean_identity=("∀ asm : String → Prop, stepRun stepDecl [stepIn] [alignedNode] = some alignedFinal ∧ "
                   "alignedOut.2.changed ∧ alignedOut.2.lo.isSome ∧ ∀ i (hd_value_index : i < alignedFinal.length), "
                   "StepConc AbsInt.wA (fun _ => 1) asm witnessSrc gaussianEntries (.of stepNet0 alignedNet i) "
                   "alignedFinal[i]"),
)

ABSINT_STEP_WITNESS_HIDDEN = Claim(
    name="absint_step_witness_hidden",
    used_by=_STEP_USED_BY,
    statement=("The aligned step bound is two-sided on a random hidden input: the engine's Mlp2 hidden linear op "
               "declared aligned, on the unchanged input x0 = relu(g) with g iid standard Gaussian (its env "
               "certificate: "
               "entry fourth moment m4 = E relu(g)⁴ = 3/2, a named source disjoint from the weights'), "
               "Gaussian init weights independent of x0 and an update of SGD's shape δ x0ᵀ (δ an independent "
               "Gaussian vector), runs with the output changed and two-sided, every tensor within its step value "
               "in expected moment."),
    terms=(),
    lean_identity=("∀ asm : String → Prop, stepRun hidDecl [hidIn] [hidNode] = some hidFinal ∧ hidOut.2.changed ∧ "
                   "hidOut.2.lo.isSome ∧ ∀ i (hd_value_index : i < hidFinal.length), "
                   "StepConc AbsInt.wA (fun _ => 1) asm witnessSrc gaussianEntries (.of hidNet0 hidNet i) hidFinal[i]"),
)

ABSINT_STEP_WITNESS_CHAIN = Claim(
    name="absint_step_witness_chain",
    used_by=_STEP_USED_BY,
    statement=("A change propagates through a non-identity kind: the aligned linear witness's changed output, "
               "scaled by N^(-1/2) (a scale node), runs with every step value known and the scaled output changed "
               "and two-sided, every tensor within its step value in expected moment."),
    terms=(),
    lean_identity=("∀ asm : String → Prop, stepRun stepDecl [stepIn] [alignedNode, chainScale] = some chainFinal ∧ "
                   "chainOut.2.changed ∧ chainOut.2.lo.isSome ∧ ∀ i (hd_value_index : i < chainFinal.length), StepConc "
                   "AbsInt.wA (fun _ => 1) asm witnessSrc gaussianEntries (.of chainNet0 chainNet i) "
                   "chainFinal[i]"),
)

ABSINT_DEPS_RUN = Claim(
    name="absint_deps_run",
    used_by=f"{_USED_BY}; the sources component the differential test `tests/test_absint_deps.py` checks against the "
            "engine's lineage (`provenance.init_provenance`): it evaluates `depsRun`, which this ties to `certRun`",
    statement=("The certificates' sources are a function of the ops alone: wherever the certificate run succeeds, every "
               "known tensor's sources are those of `depsRun` on the nodes' ops from the inputs' sources (own draws "
               "from the generated `drawOf` table)."),
    terms=(),
    lean_identity=("∀ {Ω : Type} {env : List Cert} {nodes : List (Node Ω)} {final : List (Except String Cert)}, "
                   "∀ (hd_certificate_run : certRun env nodes = some final), "
                   "∃ ds, depsRun (env.map (·.deps)) (nodes.map (·.op)) = some ds ∧ "
                   "List.Forall₂ (fun v d => ∀ c, v = .ok c → c.deps = d) final ds"),
)

GENERIC: tuple[Claim, ...] = (ABSINT_OF_KINDS, ABSINT_DEPS_RUN, ABSINT_WITNESS, ABSINT_STEP_OF_KINDS,
                              ABSINT_STEP_SWEEP, ABSINT_STEP_WITNESS, ABSINT_STEP_WITNESS_ALIGNED, ABSINT_STEP_WITNESS_HIDDEN,
                              ABSINT_STEP_WITNESS_CHAIN, ABSINT_REDUCE_WITNESS, ABSINT_WITNESS_MLP2,
                              ABSINT_WITNESS_CATNORM, ABSINT_WITNESS_ATTN_PREFIX, ABSINT_WITNESS_PARALLEL)
CLAIMS: tuple[Claim, ...] = (*GENERIC, *OBLIGATION_CLAIMS)

extra_generated_files = generated_files


__all__ = claim_exports(globals())
