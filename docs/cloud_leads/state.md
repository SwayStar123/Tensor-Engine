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
| w-libbpl2 | 75abd7b7 | ready, pending confirm review |
| w-libmaxnorm | a489fb4b | needs confirm review |
| w-libinfeas | abc6b6e5 | 2 SHOULD-FIX open |
| w-libxattn2 | efad1acb | needs re-review; skewed-law covariance finding |
| w-libskew | e26f907a | Lean proofs to complete |
| w-libsolve | d49a401d | parked, needs review |

A local lead may have advanced these before stopping.

## Lint: task 2
`w-lintlive` may exist from a local lead (liveness work, unreviewed). Build on it if it's sound.

## Pending user decisions (don't act on them)
- **"Beat Modula" release-protocol additions, not approved:** a Modula arm, a one-tune every-axis grid, AdamW at zero
  overhead, the MoE exposure test, an HF drop-in demo, fine-tuning/LoRA, and a public verification table.
- **License,** before any PyPI release.
- **JUPITER Stage 1a/1b:** submitted by the user from `experiments/release/`.
