# Normaliser notes: llama_soap_default

- Counts: AGREE 94, DIFF 2, ONE_SIDED 0, NA_BOTH 0 (12 params x 4 coefficients x 2 axes; no knobs on either side).
- DIFF: `blocks.*.attn.q.weight|eps|width`, `blocks.*.attn.k.weight|eps|width` (engine -1/4, blind 1/4). The blind
  side declared this exponent open over [-1/4, 1/4] and chose 1/4; per the brief it is DIFF.
- Coin: `secrets.randbelow(2)` = 0, read as "A is not the engine": A = blind, B = engine.
- Readings: the engine table's init std `1` for the RMSNorm gains (ones init) is recorded as `const`, matching the
  blind `"const"`. Engine `blocks.0.*` rows are mapped to `blocks.*`. Blind `"knobs": {}` matches case.md (none).
- author_notes.md has a second "worth a look" section saying q / k lr n^-5/4, wd n^5/4; table.txt says lr n^(-1/4),
  wd n^(1/4). Engine values were taken from table.txt.
- No parameter omitted by either side.
- Blind assumptions with no counterpart (by name) in engine/stated.txt: "step-1 init-regime eps vs trained eps for
  q/k" (blind chose the trained regime; engine states "eps below the trained gradient"), "rank r treated as Theta(1) with the base-width r = 32 vs 64 as a constant
  factor", "block branches Theta(1/L) at init with init stream dominated by the embedding". Others map onto engine
  names (orthogonal_flat_spectrum, spectrum_sized_eps, eigenbasis_diagonal_gradient, rank reading, exchange
  midpoint, backward/activation alignment, aligned head change).
