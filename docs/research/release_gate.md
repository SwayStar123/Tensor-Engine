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
(`slurm/coord_chain.sh`); CPU pilots at 128–2048: Llama passes its check at 214 seeds; the counts under the
remainder null are in "Mix law".
- Open (user, 2026-11-04: recorded, nothing changed): (i) the 3-seed pilot's spread, noise and law are plugged in, so
  the true power is below 0.95 in about half of pilots (a count's 90% range is ×0.3–3.6 on a tie, ×0.27–8.7 on a steep
  tie; 51–55% of pilots undercount); fix: a larger pilot or an upper confidence bound; (ii) power is per row, not joint
  (about 0.95^k over k independent edge rows, floor 1 − 0.05k).

## DeepSeek is not release-ready
Module conformance, 273 checks (P0.10.2; task 38, `docs/cloud_leads/38.md`). Its stream rows read as path mixes and
pass on CPU (Engine, μP), but its decoder stream's change cannot be shown free of a slow decay ("Mix law").

## Mix law (task 78, done)
Tied and gain-1-cycle rows are fitted as RMS² in u to the highest order the widths identify (third at 128–2048), the
lack-of-fit F tested against its stated remainder bound (calibrated at any seed count within `crossover.PATH_MIX`'s
family), and the seed count powers that F against n^−0.3 (PROTOCOL change log 2026-11-06, mix law, remainder, decay;
findings 2026-11-06). Open:
- the seed count, pending the user's choice (PROTOCOL change log 2026-11-06, seed-count options): Llama 59 with (a),
  37 / 41 with (a) + (b), 18 / 32 with (a) + (c); without (a) none is feasible. (a) needs DeepSeek measured at 4096,
  (c) a derived means of cutting the noise;
- DeepSeek's dec.stream change cannot be shown free of a slow decay at any count (its stated remainder bound exceeds
  the n^−0.3 residual): it keeps its other low-side tests, unpowered against slow decay;
- a path mix of several gaps is undetermined (the remainder bound is derived for one gap): the routing tests' moe /
  res / routed changes, whose aligned-member mutant the gate therefore cannot tell apart; needs a several-gap bound;
- outside the stated family (cancelling paths with correlation below about −0.5, β above the crossover's reading) the
  F can false-fail; nothing measured detects it;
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
CPU, Llama, 32 seeds; findings_log 2026-11-07 "Coupled widths". Designs: independent, registered (seed s at every
width and lr: data already shared), coupled (registered + `Traced.init_(nested=seed)`). Gate 1a.1 power-rule counts,
all seeds, shipped F / Hotelling (counts from 20–32 seeds move by up to ×2.2):

| design | engine Δstream | engine Δlogits | μP Δlogits | gate |
|---|---|---|---|---|
| independent | 362 / 338 | 1208 / 1362 | decay unpowered | not a full gate |
| registered | 236 / 47 | 664 / 63 | 1953 / 805 | 1953 / 805 |
| coupled | 421 / 42 | 804 / 62 | 3932 / 700 | 3932 / 700 |

Gate 2.1 (toy widths 32–128): the drift statistic's variance falls 11.8× from independent to registered; nesting
raises it 2.3×.
- Open (P28's answer decides; not shipped): a Hotelling lack-of-fit test for 1a.1 (on the law 0.044–0.053 at 0.05,
  where the shipped F rejects ≈ 0) with a mixed-row remainder bound tighter than the plug-in n B / λ_min(S_z), which
  sets μP's logit-change count; the per-seed drift TOST for 2.1 (the shipped residual-SE test over-passes on nested
  covariance, 0.060–0.065 at 0.05). Nested init: no gate-level gain shown on either gate.
- Open: the toy's engine optimum drifts −0.47 octave per doubling at 200 steps, widths 32–128 (4τ); not explained.

## Also open
An unmixed row's joint law omits the cross terms of crossovers acting multiplicatively (stated, unsigned bias);
gradient rules' claim readings are not recorded as crossovers; `BaseCount` matches a claim argument by name and
exponent.
