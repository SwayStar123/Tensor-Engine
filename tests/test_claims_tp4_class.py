"""TP4 claim registration and the SGD certificate's Python–Lean bridge."""

import re
from fractions import Fraction

from tensor_engine import SGD, Mono, derive_for
from tensor_engine.assumptions import BroadcastMean
from tensor_engine.claims import AREAS, AXIOMS_DIR, GENERATED_DIR, axioms_lean, generated_lean, tp4_class, tp4_class_cert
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


def _lean_mlp2_ops(rules_dir):
    """`Rules.Mlp2.ops` as (kind, fn, name, input, fan_in, fan_out, output size), read through its helper defs."""
    source = (rules_dir / "Examples.lean").read_text(encoding="utf-8")
    body = source.split("namespace Mlp2", 1)[1].split("end Mlp2", 1)[0]
    default_fan_in = re.search(r"paramFanIn : Exp := (\S+)", (rules_dir / "Op.lean").read_text(encoding="utf-8"))
    helpers = {}
    for name, binders, op in re.findall(r"def (\w+) (\(name : String\).*?) : GOp :=\s*\{ op := \{(.*?)\}", body, re.S):
        params = re.findall(r"\w+", " ".join(re.findall(r"\(([^:]+):", binders)))
        fields = dict(re.findall(r"(\w+) := (\"[^\"]*\"|[^,]+?)(?:,|$)", " ".join(op.split())))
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
        result.append((value["kind"], value["fn"], value["outputName"], int(env["i"]), *fans,
                       _lean_exp(value["outputSize"])))
    return result


def test_mlp_sgd_certificate_matches_engine():
    graph = mlp()
    tensors = [graph.ops[0].inputs[0].name] + [op.output.name for op in graph.ops]
    assert _lean_mlp2_ops(GENERATED_DIR.parent / "Rules") == [
        (op.kind, op.attrs.get("fn", "-"), op.output.name, tensors.index(op.inputs[0].name),
         op.param and op.param.fan_in, op.param and op.param.fan_out, op.output.size)
        for op in graph.ops]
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

    # readAbc decodes a = -α, b = -init, c = -lr through this renderer (zero and nonzero width multipliers).
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(derivation, SGD, gauge)
        for name, exponent in lean_gradients:
            result, rule = matrices[name], rules[name]
            alpha = gauge.multiplier(result)
            assert (rule.multiplier, rule.init_std, rule.lr) == (
                alpha, result.sigma - alpha, result.mu - Mono.of(width=exponent) - 2 * alpha
            )
