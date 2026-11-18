# Running the demos on vast.ai

One 8 × H100 80 GB instance runs every phase of `../PROTOCOL.md`. Each phase is one command, resumable: rerun it
after any interruption and it skips finished runs and resumes started ones from their checkpoints.

## Before the first run (CPU)

1. `python -m experiments.demos.predictions --check` passes on the commit you will run (the registered predictions are
   current; it traces at a reduced sequence and fits in 16 GB). Note its SHA: every run records it. Rank 0 of every
   launch re-derives them at the training sequence (more than 16 GB of RAM; minutes per variant, once per commit) and
   refuses to start any training unless they are committed and identical.
2. `python -m experiments.demos.plan cost --seeds 40 16` prints the planned GPU-hours and their cost at $2 and $1.5
   per GPU-hour, at the seed cap and at an earlier stop (each cell's seeds run in group-sequential looks, `../PROTOCOL.md` "Seeds").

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
for phase in P Px; do
    torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run $phase && [ -z "$(ls -A $RELEASE_ROOT/failed 2>/dev/null)" ] || break
done
[ -z "$(ls -A $RELEASE_ROOT/failed 2>/dev/null)" ] && python -m experiments.demos.plan checkpoint --root $RELEASE_ROOT &&    # stage 1's go / no-go; exit 1 unless every pair goes
for phase in W1 Wx W2 X D; do
    torchrun --standalone --nproc_per_node=gpu -m experiments.demos.vast.run $phase && [ -z "$(ls -A $RELEASE_ROOT/failed 2>/dev/null)" ] || break
done
python -m experiments.demos.analyze --root $RELEASE_ROOT
```

The width loop runs only if no P / Px run failed and every pair goes. On a no-go, an undetermined proxy optimum or a pending run, it stops: that pair's zero-shot headline is expected to fail (`../PROTOCOL.md`,
"Stage-1 checkpoint"), and whether to spend the width stages is your decision (run the `for phase in W1 ...` loop by
hand). They also answer the width-transfer question, which does not depend on it.

Every rank trains one run at a time on its own GPU. Px and Wx relist themselves until every edge optimum is bracketed
(at most 3 extensions); D (arm (d), `../PROTOCOL.md`) until its sequential per-group scans and B's runs are in, on the
pairs its frozen export lets fire (none today). W2 relists itself look by look (8 / 16 / 24 / 40 compared seeds) until every
cell stops (`plan.look`). A refused architecture (predictions.json) has no runs. A run whose trainer failed is
listed in `$RELEASE_ROOT/failed/` (its log: `$RELEASE_ROOT/runs/<name>/log.jsonl`); rerunning the phase retries it. If the smoke phase runs out of
memory, lower `micro_seqs` for that architecture in `plan.config` and commit before continuing.

## Cost

`python -m experiments.demos.plan cost --seeds N ...` prints the estimate at N compared seeds per gated cell:
`sweep.config_gpu_hours`'s FLOP model at the release's assumed MFU (0.25 / 0.35 / 0.40 at widths ≤ 512 / ≤ 1024 /
above), before divergences, with 15% contingency. W2 (gate 2.1's compared seeds) dominates it; the worst case is the
cap of 40. The assumed MFU is unmeasured: the smoke phase measures it, and the delta mixers'
chunked scan may run far below it.
