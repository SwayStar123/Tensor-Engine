import pytest

from experiments.lora_coord_check import analyse_concentration


@pytest.mark.parametrize(
    ("ratios", "rms_slope", "concentration_slope", "supports"),
    [
        ([1.0, 2.0, 4.0], 1.0, 1.0, True),
        ([1.0, 2.0 ** 0.5, 2.0], 1.0, 0.5, False),
        ([1.0, 1.0, 1.0], 1.0, 0.0, False),
        ([4.0, 2.0, 1.0], 1.0, -1.0, False),
    ],
)
def test_outlier_concentration_must_explain_rms_error(ratios, rms_slope, concentration_slope, supports):
    widths = [1, 2, 4]
    values = {0: dict(zip(widths, ratios))}
    rms = {"slopes": [rms_slope]}

    report = analyse_concentration(values, widths, [0], rms, expected=0.0)

    assert report["slopes"] == pytest.approx([concentration_slope])
    assert report["supports_rms_error"] is supports
