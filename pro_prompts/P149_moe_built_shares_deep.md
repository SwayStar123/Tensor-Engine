# P149 — MoE expert init: second-block experts and the joint-ray majorant

You are a senior engineer and research mathematician with read access to the Tensor Engine repository (current directory). Read CLAUDE.md first; it is binding.

- Do not run tests, builds, Lean, derivations or training: this PC is memory-limited. Read the code, git history, `tests/file_times.json`, `tests/file_memory.json`, the goldens and the docs.
- Write the complete answer in your reply.
- Label claims **proved**, **measured from repo data** or **heuristic**.
- The answer must be directly actionable: give file:line-level changes, the exact tests that would show they are correct, and an estimate of the effect in hours or GB saved, or coefficients changed.
- Never propose loosening a test, a tolerance or a check: cut cost only by principled means (CLAUDE.md "Attack the bottleneck").

## Context
- Draft PR #355 (branch `cl-v41-moe-experts`, on #338 / `cl-built-shares-deep`) fixed one of four expert-init cases: the latent stack's first-block W_gate, g^-½ n^-½ → n^-½, matching Complete-μE (`docs/papers/complete_mue.md`).
- Still wrong:
  - **Second-block experts:** their built share is whole on the joint ray n ∝ g, because P65's majorant min(h, d) lets block 0's experts act coherently on block 1's part, and the held-init pin then reads it whole on every ray.
  - **Kimi K3 (AttnRes):** every built part reads whole, because `depth_read` reads a changed source's key change at its unit bound whatever its size.
  - **The hybrid:** the share iteration oscillates between envelopes.
- Read #355's body and diff, `docs/todo.md` "Built shares in deep MoE streams", `tensor_engine/provenance.py`, `primitives/route.py`, `depth_read.py`, and the P65 answer and referee report in `results/pro_answers`.

## Targets
1. The exact built share of a second-block expert's input along granularity, replacing the min(h, d) majorant: when do block 0's experts act coherently on block 1's part? Derive it from graph structure.
2. The correct key-change reading in `depth_read` for a changed source, scaled by its actual size.
3. Why the hybrid's share iteration oscillates, and an exact fix (monotone iteration, a fixed point).
4. Engine rules (file:line), the expected coefficient changes against Complete-μE, and the executed checks (`built_share_members`).
