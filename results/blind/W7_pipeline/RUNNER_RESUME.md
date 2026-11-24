# W7 case runner: resume note (second lead session)

The first lead's cloud sessions (ids `session_01XPxw...` in older `sessions.json` files) ran on another account and
are unreachable. Artefacts already in a case directory are kept and trusted; any step whose answer file is missing
is run again with a NEW session, and its id replaces the old one in `sessions.json`.

Additions to `CASE_RUNNER.md`:

- Models: solver `opus`, auditor `opus`, referee `claude-fable-5-2` (pass exactly these as `model`).
- Right after `create_session`, write the id to `sessions.json`. If `create_session` or a session fails on a usage /
  rate limit, wait 10 minutes and retry (at most 3 times), then report it and go on.
- Write each answer file the moment its session finishes (before waiting for the other one).
- A blind session's final `result` text is the answer; if it is short and points at files it wrote, send ONE
  `send_message`: "Please paste your complete final answer (derivation, checks and the JSON block) as your reply."
- Do not stop while a session you created is still working, except after 3 hours of waiting on it (then report it
  as unfinished, with its id).
