# Review N6b (cl-necessity-b working tree vs HEAD)

| file | cut | verdict | reason |
|---|---|---|---|
| test_probes.py | delete test_muon_rank_agrees_with_soap_participation_in_the_singular_basis | MUST-FIX (revert) | Only test running `soap_rotated_spread` in a non-identity basis. Planted "bases ignored": removed test fails (1.915 vs 3.648); test_soap_rotated_decay_known_power_law, ..._ignores_exact_zeros and test_nonfinite_readings' rotated refusal all pass. The named survivors use identity bases only. |
| test_behaviour_dump.py | derivation/freeze failure propagates, frozen_rules_round_trip, certified_exchange premise, model_builds_from_frozen, table/graph dump (WN6b patch) | OK (coverage), see note | golden byte compare + ERROR regex; golden deep_normalized_alpha_half states the premise (5 lines); test_exchange premise test; rest is tool plumbing / Windows execution golden. All golden files and shards unchanged. |
| test_claims_compression.py | 10 tests (pure-math identities, names list, logit-rms illustration) | OK | *_identity_holds / *_scaling_holds present in Proofs/Compression.lean; rules-read-claims tests and shipped-derivative test kept |
| test_claims_position_pairing.py | jensen, row_abs_sum, adam_gain, gaussian_position_bound | OK | theorems in Proofs/PositionPairing.lean; executed Adam step still run by the kept test |
| test_claims_trained_deep_sym.py | registry, sign_symmetry, oblivious_kappa[3], stream_change, stream_init_part | OK | Proofs/TrainedDeep.lean, TrainedStack; MC of proved claims; no dead helper left (loglog_slope and tied still used elsewhere) |
| test_compression.py | pool_is_a_convex_combination | OK | exact reference test |
| test_first_step_alignment.py | MC overlap null -> exact row_overlap[2] | OK | both Gram branches, shared mean; validate reads no closed-form null |
| test_held_init_certificates.py | the_gap_executes | OK | exact-LP gap test keeps sigma vs floated on each ray |
| test_hyper_depth_tied.py | MUON, SGD params | OK | forward-only bound, ADAM with both eps |
| test_muon_susceptibility.py | quintic_range | OK | experiments/ audit only |
| test_preconditioner_rank.py | shampoo row, auto_refuses[3], llama check=False | OK | shampoo still at fixed uses, Llama, golden rank_auto; test_rank_reading::test_auto_refuses_unknown_base_counts same refusal |
| test_sharing.py | tied_embeddings_get_mup_head_multiplier | OK | golden deep_modern_tied_pos (embed eps n^-1, unembed n^-1, forward 1, issues=[]); test_tied_head_is_derived_coherent |
| test_soap_spread.py | population_participation[4], local_exponent, many_samples | OK | spread_exponent exact test (the only function the engine imports); sample_overlaps reached only from experiments/ |
| test_unread_positions.py | cached _traced | OK | same asserts, readers do not mutate the graph |

pyflakes on the 14 files: clean.

Note for lead (not a coverage defect): the behaviour_dump patch leaves 11 stale rows in file_times.json / file_memory.json
(PER_TEST file). test_the_rows_are_the_units_the_suite_collects already fails on this tree for missing rows; refresh with
--record-times at land, or revert the patch if that test must not gain stale rows.
