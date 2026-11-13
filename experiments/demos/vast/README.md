# Running the demos on vast.ai

One 8 × H100 80 GB instance runs every phase of `../PROTOCOL.md`. Each phase is one command, resumable: rerun it
after any interruption and it skips finished runs and resumes started ones from their checkpoints.

## Before the first run (CPU, more than 16 GB of RAM)

The engine's trace records every activation at 8 × 1024 tokens of a 50304-token vocabulary; a 16 GB box runs out.

1. `python -m experiments.demos.predictions --check` passes on the commit you will run (the registered
   predictions are current). Note its SHA: every run records it.
2. `python -m experiments.demos.plan cost --usd-per-gpu-hour <price>` prints the planned GPU-hours and their cost.

## Image (once)

```bash
docker build -t <your-registry>/te-demos:25.06 -f experiments/demos/vast/Dockerfile experiments/release/slurm
docker push <your-registry>/te-demos:25.06
```

## Instance

Create it from `<your-registry>/te-demos:25.06` with ≥ 200 GB disk. Set `R2_ENDPOINT`, `R2_BUCKET`,
`R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY` in vast's environment settings for the instance: results upload to
`demos/runs/<name>/` in that bucket, and a new instance restores them. The image sets `RELEASE_ROOT=/workspace/demos`.

```bash
git clone <the Tensor-Engine repository> /opt/tensor-engine && cd /opt/tensor-engine && git checkout <registered SHA>
python -m pip install --no-deps --no-build-isolation -e .
python -m experiments.release.preprocess download --out $RELEASE_ROOT/source --train-tokens 300000000
python -m experiments.release.preprocess tokenize --src $RELEASE_ROOT/source --out $RELEASE_ROOT/data \
    --tokenizer gpt2 --workers $(nproc)
python -m experiments.release.preprocess verify --data $RELEASE_ROOT/data
```

## Phases

In order; each needs the previous one finished (the job list is written from the finished runs and names any that are
missing):

```bash
torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run smoke
python -m experiments.demos.plan mfu --root $RELEASE_ROOT       # measured MFU and peak memory; rerun cost with it
for phase in P Px W1 Wx W2 X; do
    torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run $phase         && [ -z "$(ls -A $RELEASE_ROOT/failed 2>/dev/null)" ] || break
done
python -m experiments.demos.analyze --root $RELEASE_ROOT
```

Arm (d) (phase D, `../PROTOCOL.md` "Arm (d)") runs only the pairs its frozen export lets fire, one sequential scan step
per launch: rerun `vast.run D` until its job list holds no runs.

Every rank trains one run at a time on its own GPU. A run whose trainer failed is listed in `$RELEASE_ROOT/failed/`
(its log: `$RELEASE_ROOT/runs/<name>/log.jsonl`); rerunning the phase retries it. If the smoke phase runs out of
memory, lower `micro_seqs` for that variant in `plan.config` and commit before continuing.

## Cost

`python -m experiments.demos.plan cost --usd-per-gpu-hour <price>` prints the estimate: `sweep.config_gpu_hours`'s
FLOP model at the release's assumed MFU (0.25 / 0.35 / 0.40 at widths ≤ 512 / ≤ 1024 / above), before extensions and
divergences, with 15% contingency. W2 (gate 2.1's 16 compared seeds, three arms) dominates it. The assumed MFU is
unmeasured: the smoke phase measures it, and the delta mixers' chunked scan may run far below it.

At the head-FLOP fix (task 131; before it, 2235 GPU-h with contingency):

| variant | smoke | P | W1 | W2 | X | total |
|---|---|---|---|---|---|---|
| qk | 0.0 | 2.5 | 11.2 | 189.9 | 0.0 | 203.5 |
| noqk | 0.0 | 2.5 | 11.2 | 189.9 | 28.6 | 232.1 |
| gdn | 0.0 | 2.4 | 12.3 | 207.5 | 0.0 | 222.3 |
| kda | 0.0 | 2.5 | 12.3 | 208.3 | 31.4 | 254.5 |
| moe1 | 0.0 | 2.5 | 11.2 | 190.0 | 0.0 | 203.6 |
| moe4 | 0.0 | 2.5 | 11.2 | 190.1 | 28.7 | 232.4 |

Total 1348 GPU-h; with 15% contingency 1551 GPU-h: $3,101 at $2 and $2,326 at $1.5 per GPU-hour.
