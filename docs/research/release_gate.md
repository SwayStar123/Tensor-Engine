# Release gate 1a.1 and the run harness: open work (todo 27)

Open items of todo 27 (todo's "Now" tier; cited as "todo 27" from findings_log 2026-11-06). What gate
1a.1 is and every decision already made live in `experiments/release/PROTOCOL.md` (the 1a.1 row and its change log
2026-11-03 crossovers, 2026-11-04 law / power rule / SP's unsound rows / crossover direction, 2026-11-05 coefficient /
probe cost / module conformance, 2026-11-06 gain-1 cycle) and in findings_log 2026-11-03 "Adam's finite-width terms
explain gate 1a.1's logit-change slope" and 2026-11-06 "A gain-1 cycle leaves a row's law undetermined"; not restated
here. Harness status in done.md ("JUPITER harness submit-ready (2026-11-03, task 23)", "Gate 1a.1's logit-change miss
explained").

## Harness status
Goal: run the real GPU validation ladder. A CPU dry run (`experiments.release.dryrun`) covers every stage's entry
points offline, and DDP / FSDP2 resume is bit-exact on 2 CPU processes; hardware (NCCL, bf16 FSDP), multi-node
mechanics and training outcomes remain unverified. Open: the engine trace's memory and lint at release vocab / seq are
measured first by the 1b environment job.

## Gate 1a.1: seed counts
The rule (findings 2026-11-03, 2026-11-04): a row is one-sided in the direction its crossovers move it
(`Derivation.crossover_reach`, probed) and gated beyond by their joint fitted law (fits, a > 0); a coefficient not
derived leaves it undetermined; SP's rows resting on violated requirements are reported (PROTOCOL change log
2026-11-04, 2026-11-05). Seed counts come from the power rule on a GPU pilot at the registered widths
(`slurm/coord_chain.sh`); the CPU check gives Llama 3; DeepSeek none (its stream rows are undetermined).
- Open (user, 2026-11-04: recorded, nothing changed): (i) the 3-seed pilot's spread reads low, so the true power is
  below 0.95 in about half of pilots; fix: a larger pilot or an upper confidence bound; (ii) power is per row, not
  joint (about 0.95^k over k independent edge rows, floor 1 − 0.05k).

## DeepSeek is not release-ready
(i) its enc / dec stream changes (Engine, μP) are undetermined: the hc mixers' crossovers sit on a gain-1 cycle, and
the row mixes powers of the claim with weights not derived (findings 2026-11-06), so the pilot supports no count; (ii)
module conformance, 273 checks (P0.10.2; task 38, `docs/cloud_leads/38.md`).

## Decided: fit the weighted mix of path terms
Decided (user, 2026-11-06): fit the weighted mix of path terms directly (the derived law with several terms, as the low
side already fits the derived law), for every tied row, not only cycles: a finite tie of a claim-free part with a
claim-reading one is the same mix, so `Reach.law`'s single power is exact only for a row that is a pure power of the
claim. A dedicated follow-up task, general across rows; the extra widths (to 2048) registered in PROTOCOL before any
stage. It needs each path's coefficient kμ: the hops (`solve._hop_rates`) give μ, at ≈ 9 s of a DeepSeek arm's 61 s
probe (8 crossovers × 32 hops, measured 2026-11-06).

## Probe cost
(PROTOCOL change log 2026-11-05.) DeepSeek's derivations and probes take ≈ 55 min per coord run on 4 CPUs, ≈ 51 of
them SP's unsettled derivation; open: reuse a probe's unaffected upstream values (≈ 34%), cut a diverging raised sweep
early, and stop an unsettled derivation sooner.

## Module conformance in 1a.1
Moves to the calibrated gate (`validate.off`, allowance 0.4) with its seed count from the registered power rule at the
0.05 rate, as the low side's (decided by the user 2026-11-06; a follow-up task after train 11). Until then it keeps
|error| ≤ 0.4 at 3 seeds on the mean per-seed slope.

## Also open
The joint law omits the cross terms of crossovers acting multiplicatively (stated, `coord.low_side`); gradient rules'
claim readings are not recorded as crossovers; `BaseCount` matches a claim argument by name and exponent.
