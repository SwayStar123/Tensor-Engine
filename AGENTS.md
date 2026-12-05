# Agents

The project's rules are in `CLAUDE.md`; read it first. They bind every agent, Codex and agy included.

## Cloud sandboxes (Boat)

Builds, tests, Lean, derivations, benchmarks and long jobs run in a Boat sandbox, never on this computer. The agents
(Claude Code, Codex, agy) run here as thin clients: each edits its own worktree on D:, commits and pushes from here, and
sends every heavy command to the sandbox. Git, model and API credentials stay on this PC: push the code to the sandbox
instead. The Boat environment holds the R2 cache keys and this PC's `.env` the Boat API key. Docs: https://docs.boat.dev/llms.txt. Prices and limits: run `boat limits`; never quote prices
from memory.

- **One sandbox per lead, shared with its workers.** The lead creates it and puts its id in every worker's prompt;
  subagents, Codex and agy workers run their tests and builds in it. The lead decides how many heavy jobs run at once
  on the box.
- Create: `id=$(boat new --json | jq -r 'select(.event=="ready") | .id')`
- Sync before each run: `boat push "$id" .` (git-tracked files, to `/home/user/<dir>`).
- Run: `boat exec "$id" --cwd <dir> "<cmd>"` (30 s timeout; `--timeout 0` = no limit). Long jobs:
  `boat exec "$id" --detach "<cmd>"`, then `boat exec "$id" --status <pid>`.
- One-shot: `boat run --push . -- <cmd>` (new sandbox, run, cost, delete; exits with the command's exit code).
- Lean: install elan with the toolchain in `formal/lean-toolchain` once per sandbox, build through
  `python tools/lean_cache.py build` (it fetches the shared module cache with the environment's R2 keys), and keep the
  sandbox stopped, not deleted, to reuse it.
- Always pass the sandbox id: `current` does not work in a non-interactive shell.
- When done: `boat stop "$id"` (keeps the disk for at least 14 days) or `boat delete "$id" --yes` (erases it).
