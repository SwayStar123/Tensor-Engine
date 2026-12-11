# findings_hypotheses (worker F's hand-back, saved by the lead; all UNEXECUTED)

coef = a coefficient rests on an unlinked hypothesis; cert = certified verdict only; report = text/naming.

## Four claim->premise channels
1. Stated.consequence -> Rests.lean keyed by claim (claims/rests.py:1-6); Cert.lean:468-474 restsOn uses op only for restsAt.
2. Claim.regime/identity_under -> Claim.premises -> replay regimes flag (Cert.lean:458,788); not in Rests (linear_backward_random,
   linear_backward_aligned, sparse_aligned_sum, propagation_split: 4 of 10 regime claims have no Rests row).
3. positivity.READINGS/ATTAINS -> Readings.lean, attainedAt (Cert.lean:383-389), UPPER claims only.
4. Claim.conditional_on: free strings (claims/core.py:333-335), read only by tools/formalization_map.py:2068-2072.

## Findings
- F3 [UNDER, coef] propagation_split: Lean needs Gaussian iid W, IndepFun Z e; identity_under=CANONICAL_BUILT_PART (claims/trained_rules.py ~178)
  does not cover W's law; uniform/orthogonal inits supported (init_law.py:25-30), their Stateds (init_law.py:88) have no consequence.
- F15 [UNDER, coef] act_backward_lower: IndepFun G X unlinked; READINGS maps only "symmetric activation input" (positivity.py:1469-1474).
- F17 [UNDER, cert] independent_update_action: iIndepFun D, IndepFun D X; obligations.py:647 conditional_on prose only.
- F18 [UNDER] GRADIENT_INDEPENDENCE a conditional_on string (mlp_init_backward, transpose_reuse_action, sgd_step_correlation, ...).
- F14 [UNDER, coef] readout_coherence: StdNoise + iIndepFun; "first-step coherence ratios" (assumptions.py:1895) is another premise.
- F1 [UNDER, cert] linear_init_forward: row orthogonality / equal second moment of W unlinked (Rests.lean:61-63).
- F2 [OVER, cert] linear_init_forward: Lean needs only IndepFun W x; Rests per claim, no channel: all three demanded.
- F5 [OVER+TEXT, cert] reshape_backward_scatter: Lean is the injective identity (claims/elementwise.py:1292-1303); "repeated selection"
  (assumptions.py:779) is its negation plus an unproved Cauchy-Schwarz bound; Rests.lean:80 demands it for every call.
- F4 [TEXT/UNDER, cert] gain_param_gradient / convex_mean_plus_noise: x / w deterministic in Lean; "uncorrelated copy gradients"
  (assumptions.py:801) silent on it; pool forward should rest on "operand coordinates uncorrelated" (provenance.py:924).
- F7 [MODEL-GAP] route_normalizer Lean is eps-free; "normaliser eps" bridges.
- F8 [TEXT, coef] weight_decay_equilibrium: Lean exact orthogonality; "decay equilibrium" (assumptions.py:1445) allows O(sqrt(1-a)).
- F9 [TEXT, report] "conditionally Gaussian update coherence": sign_response_sum has no Gaussian hypothesis.
- F11 [OVER, report] "depth cone geometry" adds hypotheses depth_cone does not use.
- F12 [TEXT, coef] capture_frame: Lean row-wise gap; "own-frame gap" (capture.py:127) never puts gradient rows in S.
- F13 [TYPING] hypotheses and attainment premises share one type.
- F20 [process] no converse check (tests/test_derivation_certificate.py:127-129,148-149 check Stated->table only).

## Same-name Stateds
- floor_attained (assumptions.py:1977-1996) per floored op (primitives/base.py:1981); statement embeds the op; equality includes
  statement (assumptions.py:222-247): distinct objects, one name (9x at tests/golden/derivation/transformer_heads_qk_glu.txt:196).
- certificate.py:198,217 emits names only; Cert.lean:468-491 unstated = name membership over the whole derivation: op A's statement
  satisfies op B (per_op families exact). Live candidate: COHERENT_AVERAGE (Rests.lean:127), stated only for coherent_average_names ops (CONJECTURE).
