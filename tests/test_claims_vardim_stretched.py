"""Generated statement and axiom-audit checks for the VarDim stretched claim area."""

from tensor_engine.claims import AXIOMS_DIR, GENERATED_DIR, axioms_lean, generated_lean, vardim_stretched


def test_stretched_claim_artifacts_are_current():
    assert (GENERATED_DIR / "VardimStretched.lean").read_text() == generated_lean("VardimStretched")
    assert (AXIOMS_DIR / "VardimStretched.lean").read_text() == axioms_lean("VardimStretched")


def test_borel_schedule_claim_distinguishes_product_and_all_couplings():
    identity = vardim_stretched.VARDIM_BOREL_DEPTH_SCHEDULE_IFF.lean_identity
    assert "BorelTails.ScheduleIffs (BorelTails.DepthClass f D q b) n r" in identity
    assert "RatioSchedule n w r" in identity
    assert "BorelTails.CostSum (fun x => x ^ BorelTails.orientedExponent" in identity
