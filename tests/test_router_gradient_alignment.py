from experiments.router_gradient_alignment import null_contrast_interval, run, slope


def test_trained_router_score_sum_matches_its_shuffled_alignment_null():
    """Adam and Muon remain inside the calibrated joint-ray null while a fully aligned control separates."""
    results = run(widths=(6, 8, 12, 16), seeds=(0, 1, 2), steps=3, batch=2)
    for measured in results.values():
        interval = null_contrast_interval(measured)
        assert interval[0] < slope(measured, "excess") < interval[1]
        assert slope(measured, "control_excess") > interval[1]
        assert min(m.router_change for m in measured) > 0
