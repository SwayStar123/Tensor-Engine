"""TP4 claim registration and the SGD certificate's Python–Lean bridge."""

import re
from fractions import Fraction

from tensor_engine import SGD, Mono, derive_for
from tensor_engine.assumptions import BroadcastMean
from tensor_engine.claims import (
    AREAS, AXIOMS_DIR, GENERATED_DIR, axioms_lean, generated_lean, tp4_class, tp4_class_cert,
)
from tensor_engine.model_zoo.models import mlp
from tensor_engine.parameterization import MultiplierFree, UnitInit, parameterize
from tensor_engine.provenance import broadcast_parameter_means
from tensor_engine.solve import resolve_assumptions


def test_registered_claims_and_generated_statements_are_current():
    for area, module in (("TP4Class", tp4_class), ("TP4ClassCert", tp4_class_cert)):
        assert AREAS[area] is module
        assert (GENERATED_DIR / f"{area}.lean").read_text(encoding="utf-8") == generated_lean(area)
        assert (AXIOMS_DIR / f"{area}.lean").read_text(encoding="utf-8") == axioms_lean(area)


def _lean_records(source, field, record_pattern):
    body = re.search(rf"\b{field}\s*:=\s*\[([^\]]*)\]", source).group(1).strip()
    assert body.startswith("(") and body.endswith(")"), (field, body)
    records = []
    for record in re.split(r"\)\s*,\s*\(", body[1:-1]):
        match = re.fullmatch(record_pattern, record)
        assert match, (field, record)
        records.append(match.groups())
    return records


def _lean_exp(token):
    if token == "Exp.one":
        return Mono()
    return Mono.of(width=Fraction(re.fullmatch(r"\(width \(?([^()]+)\)?\)", token).group(1)))


def _lean_mlp2_ops(examples, op_source):
    """`Rules.Mlp2.ops` as op tuples (see `_engine_ops`), read through its helper defs."""
    body = examples.split("namespace Mlp2", 1)[1].split("end Mlp2", 1)[0]
    default_fan_in = re.search(r"paramFanIn : Exp := (\S+)", op_source)
    helpers = {}
    pattern = r"def (\w+) (\(name : String\).*?) : GOp :=\s*\{ op := \{(.*?)\}.*?ctx := \{(.*?)\}"
    for name, binders, op, ctx in re.findall(pattern, body, re.S):
        params = re.findall(r"\w+", " ".join(re.findall(r"\(([^:]+):", binders)))
        text = " ".join(op.split()) + ", " + " ".join(ctx.split())
        fields = dict(re.findall(r"(\w+) := (\"[^\"]*\"|\[[^\]]*\]|[^,]+?)(?:,|$)", text))
        helpers[name] = params, fields
    ops = re.search(r"def ops : List GOp :=\s*\[(.*?)\]\s*$", body, re.S).group(1)
    result = []
    for call in ops.split(",\n"):
        helper, *args = re.findall(r'^\w+|"[^"]*"|\(width (?:\([^)]*\)|[^)]*)\)|Exp\.one|\d+', call.strip())
        params, fields = helpers[helper]
        assert len(params) == len(args), call
        env = dict(zip(params, args))
        value = {field: env.get(arg, arg).strip('"') for field, arg in fields.items()}
        fans = ((_lean_exp(value.get("paramFanIn", default_fan_in.group(1))), _lean_exp(value["paramFanOut"]))
                if "paramName" in value else (None, None))
        tokens = re.findall(r"[^\[\],\s]+(?: [^\[\],\s]+)*", value["inputSizes"])
        sizes = [_lean_exp(env.get(token, token)) for token in tokens]
        optional = {field: None if value.get(field, "none") == "none" else _lean_exp(value[field].removeprefix("some "))
                    for field in ("positions", "factor")}
        result.append((value["kind"], value["fn"], value["outputName"], int(env["i"]), *fans,
                       _lean_exp(value["outputSize"]), sizes, optional["positions"], optional["factor"]))
    return result


def _engine_ops(graph):
    tensors = [graph.ops[0].inputs[0].name] + [op.output.name for op in graph.ops]
    return [(op.kind, op.attrs.get("fn", "-"), op.output.name, tensors.index(op.inputs[0].name),
             op.param and op.param.fan_in, op.param and op.param.fan_out, op.output.size,
             [t.size for t in op.inputs], op.attrs.get("positions"), op.factor if op.has_factor else None)
            for op in graph.ops]


def _lean_read_abc(source):
    """`MlpSgd.readAbc` as a function (grad, mu, sigma, c) -> (a, b, c), evaluated from its Lean text."""
    match = re.search(r"def readAbc .*?:=\s*let a := fun j => (.*?)\n\s*⟨a, fun j => (.*?), c⟩", source, re.S)
    assert match
    names = (("grad x j", "g"), ("mu x j", "m"), ("sigma x j", "s"), ("a j", "a"))

    def translate(expr):
        for lean, py in names:
            expr = expr.replace(lean, py)
        return expr

    a_expr, b_expr = translate(match.group(1)), translate(match.group(2))

    def decode(g, m, s, c):
        env = {"__builtins__": {}, "g": g, "m": m, "s": s, "c": c}
        env["a"] = eval(a_expr, env)
        return env["a"], eval(b_expr, env), c
    return decode


def test_mlp_sgd_certificate_matches_engine():
    graph = mlp()
    rules_dir = GENERATED_DIR.parent / "Rules"
    examples = (rules_dir / "Examples.lean").read_text(encoding="utf-8")
    op_source = (rules_dir / "Op.lean").read_text(encoding="utf-8")
    assert _lean_mlp2_ops(examples, op_source) == _engine_ops(graph)
    derivation = derive_for(graph, SGD)
    resolved = resolve_assumptions(graph, derivation.assumptions)
    lean_file = GENERATED_DIR.parent / "Proofs/TP4Class/MlpSgdCertificate.lean"
    source = lean_file.read_text(encoding="utf-8")
    assumptions = source.split("let assumptions : Rules.Assumptions :=", 1)[1].split("let mut g", 1)[0]
    structures = _lean_records(assumptions, "structures", r'"([^"]+)",\s*"([^"]+)"')
    assert sorted(structures) == sorted(resolved.structures)
    for field, entries in (("initCoherent", resolved.init_coherent), ("copyCommon", resolved.copy_common)):
        assert re.search(rf"\b{field}\s*:=\s*some\s*\[\s*\]", assumptions)
        assert entries == (), field

    means = _lean_records(assumptions, "broadcastMeans", r'"([^"]+)",\s*(some Rules\.Exp\.one|none),\s*(true|false)')
    lean_means = sorted((name, BroadcastMean(Mono() if exp != "none" else None, training_only=flag == "true"))
                        for name, exp, flag in means)
    assert lean_means == sorted(resolved.broadcast_means) == sorted(broadcast_parameter_means(graph))

    check = source.split("private def matrixGradientEntriesOk", 1)[1].split("\n\n", 1)[0]
    conjunction = check.split("| .ok (gs, _) => decide (", 1)[1]
    assert conjunction.endswith(")")
    lean_gradients = []
    for entry in conjunction[:-1].split("∧"):
        match = re.fullmatch(r'gs\.lookup "([^"]+)"\s*=\s*some\s+(\(-?\d+\)|\d+)', entry.strip())
        assert match, entry
        name, value = match.groups()
        lean_gradients.append((name, int(value.strip("()"))))
    matrices = {name: result for name, result in derivation.params.items() if result.param.is_matrix}
    assert sorted(lean_gradients) == sorted((name, result.grad.get("width")) for name, result in matrices.items())

    # readAbc decodes a = -α, b = -init, c = -lr from (grad, mu, sigma): the engine's rules must satisfy it.
    decode = _lean_read_abc((GENERATED_DIR.parent / "Proofs/TP4Class/MlpSgd.lean").read_text(encoding="utf-8"))
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(derivation, SGD, gauge)
        for name, exponent in lean_gradients:
            result, rule = matrices[name], rules[name]
            a, b, c = decode(Fraction(exponent), result.mu.get("width"), result.sigma.get("width"),
                             -rule.lr.get("width"))
            assert (a, b) == (-rule.multiplier.get("width"), -rule.init_std.get("width")), (gauge, name)


def test_lean_graph_comparison_detects_each_field():
    rules_dir = GENERATED_DIR.parent / "Rules"
    examples = (rules_dir / "Examples.lean").read_text(encoding="utf-8")
    op_source = (rules_dir / "Op.lean").read_text(encoding="utf-8")
    expected = _engine_ops(mlp())
    for old, new in (("inputSizes := [fi]", "inputSizes := [fo]"), ("positions := some Exp.one", "positions := none"),
                     ("factor := some Exp.one", "factor := none")):
        assert old in examples
        assert _lean_mlp2_ops(examples.replace(old, new, 1), op_source) != expected, old
