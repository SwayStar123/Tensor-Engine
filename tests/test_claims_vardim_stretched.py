"""Check the VarDim stretched-rate claims and their axiom audit are current."""
from tensor_engine.claims import AXIOMS_DIR, GENERATED_DIR, generated_files, vardim_stretched


def test_stretched_claim_artifacts_are_current():
    generated = generated_files()
    filename = f"{vardim_stretched.AREA}.lean"
    for directory in (GENERATED_DIR, AXIOMS_DIR):
        path = directory / filename
        assert path.read_text(encoding="utf-8") == generated[path]
