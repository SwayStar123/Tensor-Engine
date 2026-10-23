# State when these tasks were written (2026-10-23)

This is a snapshot, so always check it against `git log origin/<branch>`.

## Master
At `ef7c6ed0` or later. The last full suite on master predates the 2026-10-22/23 merges; train 1's full run doubles
as that check.

## Merge train 1 (`origin/train-1`): task 1
- **Merged:** master plus libprune, gramtab, bracket, bradam, stein, mapcert, tpoffset, gramleft2, initlaw2, attnball,
  attnpair, nullspread, bcast. A local lead may have merged more before stopping; check the log.
- **Hand-resolved conflicts:**
  - test_desiderata imports;
  - Coefficients.lean imports (master's exact imports plus bracket's `Generated.CoefficientReadoutBrackets`);
  - the claims `__init__` registry;
  - tools/formalization_map area reasons;
  - bcast vs libprune: assumptions fields and the solve import (the tests use `resolve_assumptions` and the named
    `_build` result).
- **Not yet run on train-1:** goldens, Lean, the full suite. `docs/formalization_map.md` is master's copy and must be
  regenerated.

## Train 2 (Lean rule model): task 6
- **PR #16:** branch `claude/brave-tesla-r7mtkz`, head f8e424f1.
- **w-hdzero:** bb4fb032 is WIP. A local agent may have pushed further.
- **w-hdlean:** 9f37675c, still on the old 4-channel model.
- **w-moeroute:** 10ad2cdf.

## P0.10 library branches: task 5
| Branch | Head | State |
|---|---|---|
| w-libbpl2 | fcc1d5a1 | review-clean; needs the full suite + rulecheck |
| w-libmaxnorm | c025ef94 | review-clean; needs the full suite |
| w-libinfeas | b2bb2b8d | review-clean; needs the full suite; expect a trivial done.md conflict with w-kngauge |
| w-libxattn2 | e2c82613 | review-clean (2 nits open); needs the full suite; carries the W_q covariance finding |
| w-libskew | e26f907a | Lean proofs to complete |
| w-libsolve | d49a401d | parked, needs review |

The first four merge master 52f59706 and pass the execution golden locally; reviews were done by local Sonnet workers.


## Lint: task 2
`w-lintlive` may exist from a local lead (liveness work, unreviewed). Build on it if it's sound.

## Pending user decisions (don't act on them)
- **"Beat Modula" release-protocol additions, not approved:** a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **License,** before any PyPI release.
- **JUPITER Stage 1a/1b:** submitted by the user from `experiments/release/`.
