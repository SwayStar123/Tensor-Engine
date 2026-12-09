# Agents

The project's rules are in `CLAUDE.md`; read it first. They bind every agent, Codex and agy included.

## Cloud sandboxes (Boat)

Builds, tests, Lean, derivations, benchmarks and long jobs run in a Boat sandbox, never on this computer.

- **Who runs where.** ccpool starts the Claude leads (local mode, on this PC) and balances the Claude accounts. Each
  lead drives one Boat sandbox and runs its Codex workers inside it. agy stays on this PC (its subscription cannot sign
  in on Boat): read-only reviews and scoped edits, with any heavy command sent to the lead's sandbox.
- **Credentials.** The Boat environment (`tensor_engine`) gives every sandbox the repo with GitHub write access, the
  Codex sign-in and the R2 cache keys; the credentials proxy is off (the owner's choice). This PC's `.env` holds the
  Boat API key. Never print any of them.
- **One sandbox per lead, shared with its workers.** The lead creates it, puts its id in every worker's prompt, and
  decides how many heavy jobs run at once on it.
- Docs: https://docs.boat.dev/llms.txt. Prices and limits: run `boat limits`; never quote prices from memory. The CLI is
  `C:\Users\ASUS\.ascii\bin\boat.exe`.
- Create: `id=$(boat new --type xlarge --json | jq -r 'select(.event=="ready") | .id')` (16 vCPU, 32 GB). It clones
  the repo at master; set the lifetime with `boat extend "$id" --hours N`.
- Codex worker: `boat prompt "$id" --provider codex --model gpt-6.2-sol --reasoning-effort high --new "<prompt>"`
  (streams until the turn ends; `--json` for events). Each `--new` is its own conversation, and several run in parallel
  on one box. `boat conversations "$id"` lists them, `boat events "$id"` follows one, `--resume <id>` continues one.
  Hard maths: `--model gpt-6.2-astra --reasoning-effort xhigh`. Always pass `--model`: Boat's default is an older
  model. Workers work in their own clone or git worktree on the box and push their branch; the lead reviews and merges.
- Sync local edits: `boat push "$id" .` (git-tracked files, to `/home/user/<dir>`), or push a branch and fetch it there.
- Run: `boat exec "$id" --cwd <dir> "<cmd>"` (30 s timeout; `--timeout 0` = no limit). Long jobs:
  `boat exec "$id" --detach "<cmd>"`, then `boat exec "$id" --status <pid>`.
- Setup once per sandbox: a venv with `pip install -e '.[torch,dev]'`, elan with the toolchain in
  `formal/lean-toolchain`, `python tools/build_core.py` (the verified core; the suite fails without it), then
  `python tools/lean_cache.py build <targets>` (fetches the shared module cache).
  Keep the sandbox stopped, not deleted, to reuse it (`boat resume "$id"` takes seconds).
- Always pass the sandbox id: `current` does not work in a non-interactive shell.
- When done: `boat stop "$id"` (keeps the disk for at least 14 days) or `boat delete "$id" --yes` (erases it).
