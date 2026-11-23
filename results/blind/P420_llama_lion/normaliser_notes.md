# P420_llama_lion normaliser notes

Counts: AGREE 72, NA_BOTH 24 (all eps cells), DIFF 0, ONE_SIDED 0, AGREE_IN_FAMILY 0. No referee run
(`referee_cells.md` empty, `referee_unblinded.json` has no cells, `sessions.json` referee null).

- Reading: the engine's "init std" of 1 for the ones-initialised RMSNorm gains (attn_norm, mlp_norm, final_norm) is
  recorded as "const", the prompt schema's word for a constant init kept unchanged; blind answered "const" per
  coefficient (not per axis), copied to both axes.
- Engine `blocks.0.*` rows mapped to blind `blocks.*.*` keys. No parameter omitted by either side; blind `knobs` is
  `{}` and the case lists none.
- Blind open families (not scored, context): q/k split a+b=1/2 (picked 1/4 each, the engine's "exchange midpoint");
  lm_head init exponent <= -1/2 (picked -1); stream scale tok_emb vs o/down; v<->o, up<->down rescaling; o/down init
  depth exponent <= -1; wd on gains.
- Blind assumptions not named in `engine/stated.txt`: none beyond wording; its "fixed 64-token batch makes the sign
  pattern low-rank/aligned" corresponds to the engine's stated `declared P_eff`. The engine's undetermined
  attn_norm/v Tradeoff has no blind counterpart (blind pinned v by Theta(1) hidden coordinates).
- The prompt was sent with the file's single trailing newline dropped; otherwise byte-identical (diffed).
- Audit (session_017usgYomFfS9AY4idybE6zY): interrupted by a usage limit (429) mid-run, then resumed in the same session with one message from the lead ("The usage limit has reset. Please continue from where you stopped and finish with your per-cell reasoning and the JSON block in the requested format.").
- Audit answer: two final results recorded in audit_answer.md (the resumed turn finished the report at 12:13 UTC on its own; the reply to the resume message at 12:14 restates it). Result 2 is stored verbatim except its JSON block, which is identical to Result 1's and is noted rather than repeated. 24 cells audited, all HOLDS; audited ids all exist in normalised.json with matching claimed values.
