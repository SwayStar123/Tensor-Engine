# Cold referee of RESULT_draft1.md (hand-back saved by the lead, condensed; read only RESULT and the code)
Verdict: accept with fixes. 21 citations checked; OK: Cert.lean:5-8,75-76,244,383,451,458,474-491,788-794,840,854,952,957,1019;
Linear.lean:99-130,110-111,149,240-244; Rests.lean:10,13,15,49-50,53-55,66-68,80,101; Elementwise.lean:88-92; Dropout.lean:15-23;
assumptions.py:743,779-786,816,966,1977-1996,299-318; certificate.py:198,240; solve.py:8527-8532,1515; rulelang semantics.py:453-455;
rules.py:377-389,407,411; calculus.py:1477-1481; capture.py:127; provenance.py:863; objectives.py:49 on origin/cl-p448-interval-upper.
Slips: solve.py:4101-4140 for by_param (field at 2336); positivity.py path (claims/); bare primitives paths; linear.py:296-297 is
`certificates`; HANDOFF:1880 quote not found by its grep (lead re-checked: the quote is on line 1880).
MUST-FIX: (1) PROVED used for paper arguments; define or rename. (2) §5 needs types/signatures (Prem, Reg, Atom, Scope, table row) and
a worked row. (3) attach-site counts inconsistent (88 vs 97; 63 used twice). (4) Lean totals ≈4.5-8k incl. edits, Python ≈-2.3 to -2.8k.
(5) gate core ⊆ Python is vacuous under E4; add the reverse (over-statement candidates). (6) path/line slips.
SHOULD-FIX: adequacy caveat into the verdict sentence; Reading.direction, V.premise, op-line atoms are hand tables moved, not deleted;
say where the disposition function lives; flag E9/E11 unchecked; ≈50% is CONJECTURE; σ_up label contradictory.
MISSING: estimate what stage 0 + computed dispositions alone remove of the 28 incidents vs what the Lean fold buys.
COMPLIANCE: no Python twin, no special cases; the Prop-binder lint is a statement check, not a test generator.
