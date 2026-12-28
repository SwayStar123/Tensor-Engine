# Review N7a

| file | cut | verdict | reason |
|---|---|---|---|
| test_tp_lora.py | 9 subleading / CLT-origin tests deleted | MUST-FIX (restore) | The named survivors (refusals_5 subleading plants) use hand-built Series and only check raise / no raise. Planted: rms_truncation returning zero values and no retained orders; all subleading plants still behaved. The plant covers ratio 0.0 only, not -1 / nan / inf. Origin propagation through smooth / bilinear / tape / optimizer / program is not exercised by them; test_the_adapters_move_in_the_limit never reads origin or subleading. tensor_engine.tp.subleading is a shipped module (listed in tp/__init__). HEAD tests take about 8 s in total (6.9 s is the lora-program one). |
| test_tp_lora.py | lln-only 3 steps -> 1 | OK | the frozen state repeats |
| test_tp_lora.py | lora stack 4 steps -> 3 | OK | same exception set and onset asserts; onset step 2 and one step after it kept |
| test_claims_positivity.py | two norm lower tests, mul lower test deleted | OK | lower.terms == upper term (ATTAINED); test_claims_norm / test_claims_elementwise assert upper == rule |
| test_claims_positivity.py | duplicated `X, G, SIGMA = ...` line | MUST-FIX | edit artifact |
| test_claims_positivity.py | shortconv width sweep -> 4096 | OK | structural refusal and the analytic bound at 4096 kept |
| test_claims_positivity.py | autograd illustration removed | OK | no engine code |
| test_spread_attention_check.py | one_seed_cannot_be_read | OK | tests/plants/validate.py spread_attention seeds 1/2, ValueError |
| test_tp_limit.py | tp_paths experiment audit removed | OK | experiments/ audit; signature asserts kept |
| test_tp_limit.py | muon core 2000 -> 200 rows | OK | same tolerance; passes |
| test_tp_limit.py | movement_rms validation deleted | OK | refusals_8 plant (start==end, missing key). end >= len no longer checked (would be IndexError instead of ValueError); optional: add (("x", 0), 0, 2) to that plant |
| test_tp_limit.py | 9 -> 3 variant/optimizer cases | OK | every variant and optimizer once; passes |
| test_tp_parity.py | null_calibration deleted | OK | threshold pinned by the threshold test; Resolution's mask by the split_null test; closed-form null |
| test_tp_parity.py | zdot MC SEM deleted | OK | no shipped caller sets independent_coordinate_samples |
| test_tp_parity.py | smooth-map rename refusal deleted | OK | test_a_drop_that_is_no_sum (same _keeps_axes path); unregistered key in refusals_5 plant; passes |
| test_tp_parity.py | pickle one child; seeds 3 -> 1 (two tests); virtual 64 only | OK | pass; registration order still reversed |
| test_tp_parity.py | vocabulary 50257 -> 4096/16384 | OK | measured per row 15819 / 16019 B: fails above about 0.35 B per row pair (before about 0.13), still below a byte |
| test_tp_replicas.py | 4 -> 2 sphere modes | OK | each per and step value once |

pyflakes clean on all six files. Temporary test files removed.
