# P420 — blind-differential wave 6: pipeline

Engine frozen at `origin/cl-train-v43` (`engine/commit.txt` in each case). Per case `P420_<case>/`:

1. **Author** (in-repo agent, not blind; `AUTHOR.md`): plain-PyTorch `model.py`, `case.md` (optimizer, axes, knobs,
   parameters), `engine_case.py`. The lead's serial runner (`runner.sh` -> `freeze.py`) freezes the engine's answer
   into `engine/` before any blind agent starts.
2. **Blind solver** (a fresh cloud session with no repository attached): gets `blind_prompt.md` =
   `BLIND_PREAMBLE.md` + `case.md` + `model.py` (`make_prompt.py`), nothing else. Answer: `blind_answer.md`.
3. **Normaliser** (in-repo agent, judges nothing; `NORMALISER.md`): `normalised.json`, the anonymised
   `referee_cells.md` (A/B by coin flip, key in `ab_key.json`).
4. **Blind referee** (another fresh repo-less cloud session): gets `referee_prompt.md` = `REFEREE_PREAMBLE.md` +
   the question + case + source + disputed cells; derives and measures; verdict per cell: `referee_answer.md`.
5. **Lead**: `verdict.md` per case (cells un-blinded, classified), `P420_summary.md` grouped by engine bug class.
