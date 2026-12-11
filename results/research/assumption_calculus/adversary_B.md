# Adversary on design_B (hand-back saved by the lead, condensed; nothing run)
F1 near-fatal: §2.7 example false: Generated/Sums.lean:28,39-41 lower bound needs 0<=c (anticorrelated sums cancel); the hypothesis bundle of equicorrelated_sum_identity is one conjunction for both sides and both terms, so per-side witness/swap machinery bites only after claim statements split hypotheses per bound.
F2: Lean size 1.5-2.5k implausible; Rules/Lang fragment proved by Proofs/Core/Replay.lean (826 lines) excludes maxOf, prune, effectiveCount, saturate, updateGains, sumGains, propagationGain (Core/Linear.lean:240-244); likely x3-5.
M1: "+ is free" false for RMS semantics without independence: bare sums of random-quantity exponents need an atom or bottom; products through claims (mul.py:93-95) are fine.
M2: side swap non-vacuous only where the argument has bound semantics; K_eff is a definition (Sums.lean:28, rules.py:253): the `how` table is hand.
M3: 23 primitives override sum_rule (hand Python, e.g. base.py:2074-2095); op-line analyses (reads, budget, unit, mapped, split, xf) are trusted Python (Cert.lean:5-8): bottom-default either uncertifies most coefficients or needs a declared trusted layer.
M4: frozen_reads is a cross-solve argmax; already uncertified (certificate.py:171).
m1: pc-taint partly exists (Cert.lean:451 condClaims; symbolic branches refused).
Survives: fail-closed bottom default; log-vs-dataflow lemma; theta homomorphism discharge; conservative per-claim degradation.
_prune drops a needed premise: REFUTED (rules.py:301-319 prunes after claim-level log).
G1 CONFIRMED: Core/Linear.lean:102,110-111 Expr.claims omits gain-helper claims; Replayed.claims (Cert.lean:451) feeds unstated (:840,854); helperClaims only feeds attained (:452-457): Rests rows of equicorrelated_sum (Rests.lean:53-55), aligned_update_action (:15), sign_update_coherence (:101) are not demanded through a gain helper. Masked by G2.
G2 CONFIRMED: solve.py:8527-8532 `_stated` seeds graph.stated, per-op measurable.stated, assumes, whether or not read.
G3 REFUTED on certified route (measurable.py:295-304 moves to decided; Cert.lean:484-486 rejects decided).
G4 CONFIRMED asymmetry: hyper_residual.py:111,276-283 FIXED_MIXING unconditional vs sum_rule :286; linear.py:282 vs semantics.py:453-455 (tied -> COPY_TIE_PAIRING, rules.py:407).
G5 CONFIRMED structurally: certificate.py:198 flattens param_stated; Cert.lean:75,485 name membership.
G6 CONFIRMED: no Rests rows for linear_backward_random, linear_backward_aligned, sparse_aligned_sum, propagation_split; Cert regimes flag (Cert.lean:458,788-794) is only for nondegenerate coverage: regimes are Python-only.
