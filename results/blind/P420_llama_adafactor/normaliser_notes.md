# P420_llama_adafactor normaliser notes

Counts (96 cells = 12 params x 4 coefficients x 2 axes): AGREE 94, AGREE_IN_FAMILY 2, DIFF 0, ONE_SIDED 0, NA_BOTH 0.
No referee (step 5 skipped). Coin flip 0 -> A = blind (recorded in ab_key.json; unused).

AGREE_IN_FAMILY: `blocks.*.attn.q.weight|eps|width`, `blocks.*.attn.k.weight|eps|width`: engine -5/2, blind picked -3/2
(trained/aligned gradient scale) and declared the open family {-3/2, -5/2}, whose -5/2 member is "matched to the init
gradient".

Readings:
- Norm gains' init_std: engine table column "1" (ones-init, unscaled) recorded as "const", matching blind "const".
- Engine axis exponents absent from table.txt are 0 (e.g. tok_emb eps n^-2 = width -2, depth 0).
- Blind keys use `blocks.*`; engine names use `blocks.0` (names.json identity mapping).
- No parameter omitted by either side; no knobs on either side (blind `"knobs": {}`).

Blind assumptions that differ from engine/stated.txt (names only): eps set from the trained aligned gradient (vs engine
`eps below the trained gradient`); queries aligned with keys after training (engine `spread attention`); q/k split
taken as the symmetric member (engine `exchange midpoint`, same pick); lm_head init chosen at n^-1 within a stated
stable family; wd on norm gains read formally as decay toward 0.
