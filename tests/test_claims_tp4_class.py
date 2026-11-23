"""TP4 claim registration and the SGD certificate's Python–Lean bridge."""

import re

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


def test_mlp_sgd_certificate_matches_engine():
    graph = mlp()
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

    # Check storedRule against the shipped renderer with both zero and nonzero width multipliers.
    for gauge in (MultiplierFree(), UnitInit()):
        rules = parameterize(derivation, SGD, gauge)
        for name, exponent in lean_gradients:
            result, rule = matrices[name], rules[name]
            alpha = gauge.multiplier(result)
            assert (rule.multiplier, rule.init_std, rule.lr) == (
                alpha, result.sigma - alpha, result.mu - Mono.of(width=exponent) - 2 * alpha
            )
