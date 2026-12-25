F200-S20 | DONE | 1 V (first_step_alignment refutes perfectly coherent rows on rounding sign) + 3 W in validate.py's assumption checks

# F200-S20: second half of `tensor_engine/validate.py` and `tests/plants/`

Master bbf02df, verified core built. Scope read: the stated-assumption checks (`validate.py:4690-6520`) and their
plants (`tests/plants/{validate,floors,first_step}.py`). Not read: `module_conformance`, `_eps_checks`,
`_update_checks`, the first-step measurement (`6520+`). Run with `PYTHONPATH=. python fleet/S20/<probe>.py`.

How plants read a `CheckReading` (`tests/test_plants.py:349-386`): a fault fires on `refuted`, a clean case must be
`confirmed`. So no clean case passes by being unmeasured; that part is sound.

## F1 (V) `first_step_alignment` refutes a clean model on the sign of rounding noise

`validate.py:6512`: `1.0 if nu >= 1 else 1 / nu if nu else math.inf`. `_row_overlap` (`6320-6339`) computes nu as a
difference, `(sum gram^2 - own - pairs * mean^2) / own`, exactly 0 for rows that share everything. In floats it is
+-1e-15, and a negative one gives margin -1e14, which `CheckReading.refuted` reads as a refutation.

```python
nu = _row_overlap([row.expand(8, 64).clone()], 1, 64)   # 8 identical rows
# 200 seeds: negative 140, zero 42, positive 18 -> refuted 70%, confirmed (margin 3e14) 9%
```

Measured (`probe_overlap.py`): seed 1 gives nu=-3.4e-15, `refuted=('W',)`; rows sharing a mean plus 1e-9 noise are
negative at 151 of 200 seeds. Function-level only: I did not build a shipped model whose first-layer rows coincide.
The plant (`plants/first_step.py:102`) covers only nu >= 1 (fire = `partial`) and never reaches the `1 / nu` branch.
Fix: nu is a sum of squares; compute it as one (`((gram_offdiag - mean) ** 2).sum() / own`) so it cannot be negative,
and plant a nu-near-zero case.

## F2 (W) `spread_attention` confirms what it fails to reject; at 2 seeds it has no power

`validate.py:6170-6186`: margin >= 1 "where E[ratio] <= 1 is not rejected", so a wide seed spread yields `confirmed`,
unlike `use_sum_noncancellation` (`6305-6307`), which reads "not shown" as `partial`. `seeds >= 2` is accepted
(`6134`). Measured (`probe_spread.py`, `Replayed` on the shipped transformer, 10 first seeds each):

| scores vs predicted RMS | seed spread | 2 seeds | 3 seeds | 5 seeds |
|---|---|---|---|---|
| 3x (variance 9x) | 0.3 | confirmed 5/10 | 2/10 | 0/10 |
| 10x (variance 100x) | 0.3 | confirmed 5/10 | 0/10 | 0/10 |
| 3x, 10x | 0.0 | 0/10 | 0/10 | 0/10 |

The plant (`plants/validate.py:463`) fires at factor 3, spread 0, 5 seeds: the easiest corner. The docstring's power
figures stop at 3 seeds. Fix: confirm only when an upper bound on E[ratio] is below 1 plus a stated departure, else
`partial`; or refuse seed counts whose power against that departure is below `POWER`.

## F3 (W) `row_memory` / `row_step_hits` confirm at one expected hit; the premise says `>> 1`

`validate.py:6047-6051` fires below 1 expected hit. `ROW_MEMORY` (`assumptions.py:2766-2768`) states "hit many
times ... >> 1". Measured (`probe_rows.py`): 1.001 expected hits (P[no hit] = 0.37) gives `confirmed=True` for both
checks; 0.999 refutes. The plants sit far from the edge (hits ~0.02 vs ~100). Fix: derive the threshold from the
premise (the hits at which the Poisson miss probability, or the statistic's relative noise, is below `ERROR_RATE`),
or restate the premise as the boundary the check tests.

## F4 (W) `dense_gradient_support`: the calibrated statistic moves no verdict (by reading; probe unfinished)

`validate.py:5867-5875`: zeros at every seed with no liveness proof get `margins = (1.0,)` and `partial` whether
`_chance_tail >= level` or not; only the message differs. `_zero_rate`, `_chance_tail`, `_decides`, `_deciding` and
the `_decides` plants (`plants/validate.py:306`) therefore protect wording, not a verdict. Only liveness refutes, and
the fault plant (`:419`, fused attention) exercises that proof, not the seeds. `probe_support.py` (mock `_chance_tail`
to 0 and 1, compare verdict fields) did not finish in 10 minutes and was stopped: this finding is unmeasured.
Fix: either let beyond-chance zeros refute (margin = share witnessed) or delete the chance machinery and its plants.

## Checked, no finding

`norm_eps_dominance`, `floor_branch`, `upstream_floor_rows`, `divisor_rows`, `sinkhorn_logit_range`,
`pool_output_floor`, `transferable`, `merged`, `bounded_radial_share`, `fixed_id_law`, `use_sum_noncancellation`,
`_alignment_verdict`, `aligned_rows`, `_contradicted`: read only (not run); plants reach the statistic, NaN refutes,
unread sites end unmeasured, polarity matches `tensor_engine.checks`.
