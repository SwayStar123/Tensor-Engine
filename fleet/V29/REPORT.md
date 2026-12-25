# F200-V29 report: Adam's sqrt(v) against batch and duration on a small transformer

F200-V29 | NEGATIVE | the disagreement is not a regime definition: Complete(d)P's D^+1/2 tracks sqrt(v) in no measured regime

Protocol: `PREREG.md` (committed before any grid run; one off-grid timing smoke run preceded it). Scripts:
`measure.py`, `analyze.py`. Raw: `results/seed{0,1,2}.jsonl`, `results/analysis.txt`. 96 runs, none excluded, none
non-finite. Width-32, 2-block transformer LM on one fixed Markov loss, `torch.optim.Adam`, eps 1e-12, the two rules'
shared lr / beta / step schedule.

## Measured slopes of the per-entry median log sqrt(v_hat), end of run (mean over 22 tensors, SE over 3 seeds)

| cell | measured mean share S | label by PREREG | d/dlogB | d/dlogD |
|---|---|---|---|---|
| NOISE (B 1..8, D 2^11..2^14) | 0.019 | noise-dominated | -0.473 +- 0.004 | -0.061 +- 0.005 |
| MEAN (B 256..2048, D 2^16..2^19) | 0.421 (0.12..0.82 across runs) | **mixed** | -0.141 +- 0.006 | -0.205 +- 0.005 |

Per-tensor ranges: NOISE B -0.499..-0.413, D -0.279..+0.078; MEAN B -0.303..+0.010, D -0.384..-0.009. Run fractions
1/4 and 1/2 give the same picture (`results/analysis.txt`).

## Against the frozen predictions (track: within 0.15; off: beyond 0.25)

| side | NOISE B | NOISE D | MEAN B | MEAN D |
|---|---|---|---|---|
| engine, noise-dominated (-1/2, 0) | tracks (0.03) | tracks (0.06) | off (0.36) | unresolved (0.21) |
| engine, mean-dominated (0, A's own) | off | n/a | tracks (0.14) | no frozen number |
| Complete(d)P (-1/2, +1/2) | tracks (0.03) | **off (0.56)** | off (0.36) | **off (0.71)** |

## Verdict
- Noise-dominated: sqrt(v) ~ B^-0.47 D^-0.06. The engine's B^-1/2 D^0 tracks it on both axes; the paper's eps agrees
  along B and rises against the normaliser by ~D^+0.56 along D.
- Large-batch cell: by the preregistered diagnostic it is mixed, not mean-dominated (S rises with B, falls with D;
  only B=2048, D=2^16 exceeds 0.8). No regime verdict is claimed for it. Descriptively it sits between the engine's
  two corners along B (-0.14, nearer the mean-dominated 0) and sqrt(v) falls with D (-0.21); the paper's D^+1/2 is
  further off there (0.71) than in the noise cell.
- The paper's +1/2 along D is off in both cells, and the D slope is negative in both, so no regime in this grid
  turns the paper's cell into a normaliser-tracking rule. The preregistered "differing regime definition" hypothesis
  is rejected. This is consistent with the record in `tests/references.py` / `docs/papers/complete_d_p.md` 9a item 5:
  a differing assumption about what is held fixed along D (the paper claims no kept eps/sqrt(v)), not a different
  regime.

## Limits
- A clean mean-dominated regime was not reached: the mean-dominated verdict is open. A re-run needs larger B or
  shorter D (S > 0.8), on a new preregistration.
- The engine side was frozen from the Monos asserted in `tests/test_rule_findings.py`, not read live: the verified
  core is not built on this VM and `sde.schedule` returned Undetermined.
- S is read at the end state; v_hat averages the last ~quarter of the path, whose share is higher early in the run.
- NOISE D slope -0.061 is resolved from 0 (12 SE): H4's "no D power" holds only to ~0.06 here (the mean gradient's
  small share and the falling loss), inside the band; three tensors reach -0.28.
- One task, one width, eps non-binding (trajectory is rule-independent by construction): says which eps keeps
  eps/sqrt(v), not which eps gives the lower loss.
- Not a finding yet: three seeds, one model; no engine, test or doc file was touched.
