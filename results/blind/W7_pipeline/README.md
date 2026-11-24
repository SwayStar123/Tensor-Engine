# W7 — blind-differential wave 7 (non-LLM architectures, more optimizers): pipeline

Engine frozen at `origin/master` (36fae2e31; `engine/commit.txt` in each case). Per case `W7_<case>/`:

1. **Author** (in-repo agent, not blind; `AUTHOR.md`): plain-PyTorch `model.py`, `case.md` (optimizer, axes, knobs,
   parameters, training regime), `engine_case.py`. The lead's runner (`runner.sh` -> `freeze.py`) freezes the
   engine's answer into `engine/` before any blind agent starts; crashes and refusals get a minimal repro script.
2. **Blind solver** (a fresh cloud session with no repository): gets `blind_prompt.md` = `BLIND_PREAMBLE.md` +
   `case.md` + `model.py` (`make_prompt.py`), nothing else. Answer: `blind_answer.md`.
3. **Normaliser** (in-repo agent, judges nothing; `NORMALISER.md`): `normalised.json`, the anonymised
   `referee_cells.md` (A/B by coin flip, key in `ab_key.json`).
4. **Blind referee** (another fresh repo-less session): gets `referee_prompt.md` = `REFEREE_PREAMBLE.md` + the
   question + case + source + disputed cells; derives and measures; verdict per cell: `referee_answer.md`.
5. **Audit** (another fresh repo-less session; every case): the agreed cells as "claimed exponents" plus planted
   wrong controls, to be falsified by measurement: `audit_answer.md`, `audit.json`.
6. **Lead**: `verdict.md` per case (cells un-blinded, classified), `W7_summary.md` by engine bug class,
   `W7_findings/` (one finding with a minimal repro per engine-loss class and per frontend crash).

Changes from wave 6 (its stated limits): the question asks for `eps_init` and `eps_trained` separately (wave 6's
largest class, B2, was the two readings of one cell; the engine sizes eps at the run's smallest gradient and states
the departure, `assumptions.EPS_BELOW_TRAINED_GRADIENT`); solvers must check their table numerically; referees take
the undisputed coefficients from the agreed rows; every case is audited, with planted controls; batch / duration
axes carry a stated training regime and the beta coefficients.
