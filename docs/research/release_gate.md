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
(`slurm/coord_chain.sh`); the current counts from CPU pilots are PROTOCOL change log 2026-11-09, exact gate null
and 2026-11-10, pilot size (registered pilots minimise pilot + count: Llama 46 + 66, DeepSeek 55920 + 6758).
- Open (user, 2026-11-04: recorded, nothing changed): (i) the count is an upper 95 % confidence bound over the
  pilot's sampling error (PROTOCOL change log 2026-11-07, count bound; the plug-in undercounts in about half of
  pilots); measured on #148's gate, it was undetermined in 93 % of simulated 6-seed Llama pilots, finite in 94 % at
  48 seeds (median ×8.1 the truth); under the exact null Llama's bound is 260 / 84 / 52 / 40 at 7 / 14 / 28 / 56
  pilot seeds (the registered 46 is planned for a correct engine at resolution probability 0.95); (ii) power is per row,
  not joint (about 0.95^k over k independent edge rows, floor 1 − 0.05k).

## DeepSeek is not release-ready
Module conformance, 273 checks (P0.10.2; task 38, `docs/cloud_leads/38.md`). Its stream rows read as path mixes and
pass on CPU (Engine, μP), but its decoder stream's change cannot be shown free of a slow decay ("Mix law").

## Mix law (task 78, done)
Tied and gain-1-cycle rows are fitted as RMS² in u to the highest order the widths identify (third at 128–2048), the
lack of fit tested by P37's two-cone statistic against the exact cone of `crossover.PATH_MIX`'s family
(`coord.mix_atoms`; the normaliser does not enter the null; rejections certified; level α at any covariance within the
family), and the seed count powers it against n^−0.3 (PROTOCOL change log 2026-11-06, mix law, decay; 2026-11-09,
exact gate null; findings 2026-11-09). Open:
- the pilot size behind the count (user's choice; see above); P37's Gram restriction (implied by PATH_MIX) would
  shrink K further (an SDP per β), not built;
- DeepSeek's dec.stream change cannot be shown free of a slow decay at any count (its decayed mean lies inside K): it
  keeps its other low-side tests, unpowered against slow decay;
- a path mix of several gaps is undetermined (the remainder bound is derived for one gap): the routing tests' moe /
  res / routed changes, whose aligned-member mutant the gate therefore cannot tell apart; needs a several-gap cone
  (p ≥ 2, refused now);
- outside the stated family (cancelling paths with correlation below about −0.5, β above the crossover's reading) the
  test can false-fail; nothing measured detects it;
- λ = Σ‖B_ℓ‖/a_ℓ (P18 Theorem 11) as a labelled CPU gate statistic: needs the hc mixers' secant operators A_ℓ, B_ℓ
  measured from two forward passes per seed (not built).

## Probe cost
(PROTOCOL change log 2026-11-05.) DeepSeek's derivations and probes take ≈ 55 min per coord run on 4 CPUs, ≈ 51 of
them SP's unsettled derivation; open: reuse a probe's unaffected upstream values (≈ 34%), cut a diverging raised sweep
early, and stop an unsettled derivation sooner.

## Module conformance in 1a.1 (task 78, done)
`validate.gate` at 0.4, a χ²-powered count from the pilot, one 0.05 family with the low side (PROTOCOL change log
2026-11-06, conformance). Llama: 15 seeds on CPU (204 checks). Open: DeepSeek's count, which needs a pilot with
module conformance in more than 15 GB (a GPU node); power is per check, not joint.

## Coupled widths and common random numbers (task 94, measured)
Results: findings_log 2026-11-07 "Coupled widths". Task 96 shipped the distance-to-K Hotelling lack of fit
(1a.1) and exact bounds on the spline argmins' drift (2.1; PROTOCOL "Gate 2.1, size and power"). Open: P28 Thm 21's
ratio-free test needs verified evaluation of its pencil.

## Also open
An unmixed row's joint law omits the cross terms of crossovers acting multiplicatively (stated, unsigned bias);
gradient rules' claim readings are not recorded as crossovers; `BaseCount` matches a claim argument by name and
exponent.
