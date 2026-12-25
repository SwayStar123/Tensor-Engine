# F200-V33 | NEGATIVE | O30's -0.49 is dp's slope, not F's: no whole-step gap, no p-dependent cotangent

Shipped path (`softmax_change_audit.measured`'s GraphModel / groups / mean_loss, verified core built), Adam, N = 32.
Data: `results.json` (3 seeds, widths 64..2048, arms CE/value x whole/own/prop), `analysis.txt`, `sharp_window.txt`.

**Sharp window (widths 32, 64, 128; 12 seeds; slope ± SE):**

| arm | slope of F = N rms(dp)/rms(ds) |
| --- | --- |
| CE whole | -0.347 ± 0.019 |
| CE own | -0.321 ± 0.018 |
| value whole | -0.378 ± 0.022 |
| value own | -0.359 ± 0.022 |

CE whole: dp -0.490 ± 0.023 = F -0.347 + ds -0.144. CE own: dp -0.490 ± 0.021 = F -0.321 + ds -0.168.

**Widths 64..256 (prereg primary, 3 seeds):** F slopes CE whole -0.317 ± 0.029, value whole -0.305 ± 0.028,
CE own -0.297, value own -0.285, embed+ln step alone -0.28 / -0.25. Local slopes fall to about -0.04 at 1024..2048.

**Verdict.** Against the prereg's rule, H (CE about -1/2, value about -1/3) is refuted: CE and value agree in every window,
within 1 SE. E (-1/3) fits every arm. The value control passes. The full conditional-model curve at widths 64..2048 did
not finish in time (quadrature over 400 draws; killed). The E check uses the model's published (1,2,4) value, -0.333.

**Mechanism.** There is no whole-step gap. O30 compared dp's slope (-0.49, the 2026-11-28 miss) with F's own-step slope
(-0.33). With N fixed, slope(dp) = slope(F) + slope(ds). The logits' change ds itself falls by -0.14 to -0.17 at this
base, and that happens under the own step too: dp is -0.49 there as well. The cotangent's dependence on p does not
change F. The open item is ds's own -0.15 drift at the base, which the 2026-11-28 small-init run also showed (ds -0.17).

`replica.py` is a hand-written probe, not the shipped path. It also gives CE equal to value.
