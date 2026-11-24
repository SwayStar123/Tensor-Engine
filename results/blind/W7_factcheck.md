# W7 summary fact-check

Checked against the primary artefacts (`normalised.json`, `ab_key.json`, `referee_answer.md`, `referee_unblinded.json`,
`audit*.json`, `engine/table.txt`, `blind_answer.md`, `REFUSED.md`, `author_notes.md`, `W7_findings/*` and their logs),
and against `tensor_engine/` at 36fae2e31 (`git show`, read only). Nothing was run that imports `tensor_engine`.

## MUST-FIX (wrong number / wrong claim)

1. Summary: "all 44 engine losses are eps cells (23 at init in three new classes, 21 trained = B2)". The artefacts give
   **42** engine losses. The table's own "engine loses" column sums to 42 (9+3+5+4+9+12), and
   `W7_cells.json` has N1 12 + N2 2 + N3 7 = **21** in the new classes, plus B2 21. The new classes are also not
   all "at init": N2 includes `vit_ls_soap blocks.*.attn.qkv.weight:eps_trained:width`. So the split is 20
   eps_init + 22 eps_trained. The 154 total is still correct: 42 + 1 CV + 51 EQ + 60 W. Files: `W7_cells.json`,
   `W7_*/referee_unblinded.json`.
2. Summary: "Engine wins (60): the fused q/k/v and output projection of DiT (14, high)". Only 8 of the 14 DiT cells
   are high. All six eps cells (`in_proj_weight`, `in_proj_bias` and `out_proj.weight` × `eps_init` and
   `eps_trained`) are **medium**, and the referee writes "the eps cells follow from that verdict". File:
   `W7_dit/referee_answer.md` (JSON), `W7_cells.json`.
3. Summary (N3): "The slope returns to the agreed trained 0 within ~10 steps." The measurements show something
   else. `W7_vit_ls/referee_answer.md` has step 8 at -0.159 ± 0.024 (weight) and -0.159 ± 0.037 (bias).
   `W7_vit_ls_shampoo/referee_answer.md` has step 20 at -0.19 ± 0.03 (Gram) and -0.12 ± 0.04 (bias). The
   shampoo audit has `patch_embed.weight:eps_trained:depth` at -0.29 ± 0.13 at step 40 (INCONCLUSIVE), and the
   vit_ls round-2 audit has t31 at -0.16 ± 0.03 (INCONCLUSIVE). The referees say "drifts towards", not "returns to 0".
4. Summary: "measured -0.74 .. -0.81 at steps 31-101" (vit_ls round 2, `ls1.gamma` / `norm.weight` eps_trained
   width). `W7_vit_ls/audit.json` gives `ls1.gamma` -0.74 ± 0.03 at t31 and **-0.69 ± 0.06** at t101, and
   `norm.weight` -0.81 / -0.77. The range is -0.69 .. -0.81.
5. Summary: "154 disputed, all refereed with a measurement". Two cells have measured "none":
   `unet up.0.blocks.*.attn.k.bias|eps_trained|width` and `|depth`. The referee "judged [them] by derivation"
   (`W7_unet/referee_answer.md`, `W7_cells.json`).

## SHOULD-FIX (overstated, missing caveat)

1. The hidden Theta(1) caveat is reported only for mamba2. It applies to 40 more engine wins.
   `BLIND_PREAMBLE.md` criterion 1 says "hidden coordinates stay Theta(1) ... at init", and the engine's qkv init
   puts q/k/v at n^-1/4 (DiT: h^-1/4). Each referee flagged this:
   - DiT: "One reading could favour B ... I do not think it holds".
   - vit_ls (Muon): "a strict reading ... would count against it ... this caveat is why confidence on the init
     cells is not higher".
   - vit_ls_shampoo: "If criterion 1's 'hidden coordinates Θ(1)' is applied literally to q/k/v, A's init is the
     only admissible one and the group becomes CONVENTION".
   So the DiT 14 and ViT 26 wins rest on the same conditional reading as mamba2's. Files: the three
   `referee_answer.md`.
2. Some engine "wins" follow only from another cell's verdict:
   - **mamba2, 9 eps_init cells.** The referee: "Each side's numbers match the measurement for its own init
     member ... Since −1 is the right init, A's values are the right ones". Under the blind init the measured
     values are the blind's own (-0.49 .. -0.69, dt path -1.03 .. -1.07). The referee also notes that the init
     reading only describes "the very first step or two".
   - **DiT, 6 eps cells.** "The eps cells follow from that verdict."
   - **vit_ls / vit_ls_shampoo, eps cells.** Measured in the B (engine) state only.

   The class rule `W` ("engine right, blind solver wrong") overstates these cells (`W7_mamba2/referee_answer.md`,
   `W7_dit/referee_answer.md`).
3. The class looks wrong for two cells, both classed `W` (engine win):
   - `vit_ls blocks.*.attn.qkv.bias|eps_init|width` (medium). The referee: "the cell is really a family [−5/4,
     −3/4]".
   - `vit_ls_shampoo blocks.*.attn.qkv.bias:eps_init:width` (**low**). The referee: "correct: open in [-5/4,
     -3/4] ... -3/4 is equally defensible".

   The SOAP referee ruled the same physical cell CONVENTION (`CV`). By the summary's own standard these are
   convention cells, so "Convention (1)" should be 3 and "Engine wins (60)" should be 58.
4. Convention line: the summary omits that the SOAP referee favoured the blind value. It says "The text supports
   -3/4 better: it matches the rms scale, the trained value and the weight cell", and -3/4 is the blind value
   (`W7_vit_ls_soap/referee_answer.md`).
5. The U-Net q/k eps_init wins (9, medium) are missing the referee's caveat. The agreed `v.weight` control is also
   steep (-1.15 .. -1.26), so q/k relative to the control is "only about 0 to −0.16. That is short of B's −0.25".
   Steps 3-5 also read shallower: -1.00 .. -1.08 for the weights and -0.80 .. -0.94 for the biases
   (`W7_unet/referee_answer.md`).
6. Possible leak of an engine-derived premise. The vit_ls_shampoo `blind_prompt.md` (and `referee_prompt.md`) gives
   as a "fact of this task": "Row slices: the q, k and v row slices of a fused `qkv.weight` gradient have
   comparable spectra". This is the engine's stated `row-block spectra comparable`; `author_notes.md` says
   "Premises translated from `engine/stated.txt`", and the SOAP case omits it.
   - The Shampoo referee used it against the blind side: "That contradicts the given 'row slices comparable'
     premise; under B they are comparable", and in the `qkv.weight:eps_trained` reasoning.
   - Under the blind scheme the premise is false. So the premise favours the engine's scheme, and the summary
     should say so for the 13 Shampoo wins.
7. N1, "stated.txt does not flag these cells". `W7_vae/engine/stated.txt` line 13 states "correlated operands do not
   cancel: pow_2, sub_2, ..." ("a sum's ... exponent is read as not cancelling at leading order"), which is the
   assumption the KL `logvar - exp(logvar)` violates. The finding itself calls it "the only trace of this in
   `stated.txt`". What is missing is a per-cell eps flag, not a statement of the assumption. Calling it "the
   engine's own rule ... is broken" reads as a failed stated assumption, not an unstated bug.
8. N1 numbers drop the outliers. The summary gives "-1.48 .. -1.50 +- 0.02" and "-0.48 +- 0.02", but
   `encoder.norm.weight` is -1.58 ± 0.02 (the finding quotes it) and `encoder.logvar.bias` is -0.52 ± 0.04
   (`W7_vae/referee_unblinded.json`).
9. "Agreed cells an auditor did not uphold on its own evidence: vit_ls round 2 ..." names 2 cells (plus gnn's
   fallout). The final audits hold 26 non-control agreed cells that are not HOLDS: 3 FALSIFIED, 10 CONVENTION and
   13 INCONCLUSIVE. Examples:
   - `unet_adafactor down.0.blocks.*.conv1.weight:eps_trained:width`: agreed -2, measured -4.06 ± 0.87,
     "unresolved".
   - `unet_adafactor up.0...k.weight:eps_init:width`: CONVENTION, -7/2 under a planted q init. This is the same
     fallout as gnn's, but it is not mentioned.
   - The `resnet_bn` wd and `one_minus_beta1` conventions.

   Files: `W7_*/audit.json`.
10. "all 42 controls were caught" is true, but not all at high confidence:
    - `unet_adafactor out_norm.weight:eps_init:depth`: FALSIFIED at **low** confidence (measured -0.24 ± 0.04,
      "non-monotonic").
    - `gnn layers.*.message_in.edge.weight:init_std:width` and `unet_adafactor up.0...q.weight:init_std:width`:
      medium.
11. Limits: "Blind agents measured SOAP / Shampoo with their own per-step refresh" is too broad.
    - The per-step refresh was used by the SOAP solver, the Shampoo referee and auditor, and the gnn_shampoo
      auditor.
    - The SOAP referee used "SOAP implemented as specified". The SOAP auditor kept the 10-step refresh and sized
      eps at 0.3 × the base gradient scale (`W7_vit_ls_soap/referee_answer.md`, `audit_answer.md`).
    - The Shampoo referee also fixed eps at "1e-6 fraction of each statistic's top eigenvalue ... so the disputed
      eps exponents never enter the training runs".
12. "Full agreement: ... gnn, gnn_shampoo, unet_adafactor apart from the dead bias" overstates the agreement. These
    cases carry 2, 2 and 9 `EPS_TRAINED_KNOWN` (B2) cells (`normalised.json`), and their audits returned
    conventions and inconclusive cells (see 9).
13. Equivalent, resnet: "trajectories equal to 1e-11" holds only "with the stem BN eps removed (set to 1e-12)". With
    the real eps (1e-5), the referee says the BN eps ratio grows like n under the blind member
    (`W7_resnet_bn/referee_answer.md`).
14. The frontend paragraph cites `frontend.md` ("every entry checked against its repro log"), but `frontend.md`
    covers neither vit_ls_shampoo ("not covered") nor gnn_shampoo (absent from its case table).
    - `frontend.md` says U1 hits "6 of 11 frozen cases"; the summary says "7 of 13".
    - "11 of 13 needed concessions" is likewise not in `frontend.md`.

    Both numbers are right per `W7_vit_ls_shampoo/engine/undetermined.error.txt` and the two `author_notes.md`, but
    their source is not the cited checked file.
15. N3 hypothesis: "the incoherent depth sum exists only for non-stream tensors (`solve._repeated_reads`)". The
    docstring at solve.py:8311 also covers "the stream itself when its start keeps every block's writes ... (a depth
    stack)". It leaves out only other stream tensors, "a stream op's output stands for the stream at one typical
    layer".
16. Each `verdict.md` (generated by `verdicts.py`) prints "Measurement audit of agreed cells: FALSIFIED 3 ..." with the
    three planted controls counted as agreed cells (e.g. convnext's 3 FALSIFIED are exactly its 3 controls).
17. No artefact records two of the summary's claims: "(checked: an empty home directory)" and "referees were fast
    (3-20 minutes)". `runner.log` is empty, and `sessions.json` holds only session ids. The models, though, match
    `RUNNER_RESUME.md` (solver / auditor `opus`, referee `claude-fable-5-2`).

## Checked and correct

- Per-case cell counts and status counts (all 13 `normalised.json`), total 6476; every table row sums to its cell count.
- Agree column, including NA_BOTH: convnext 172 eps cells, dit 15 and dit_ademamix 28 all `pos_embed`.
- B2-known 19: every `EPS_TRAINED_KNOWN` cell has blind `eps_init` equal to the engine eps (gnn 2, gnn_shampoo 2,
  unet_adafactor 9, vae 2, vit_ls 2, vit_ls_shampoo 2).
- Equivalent 51 (unet 24, unet_adafactor 24, resnet 3), engine wins 60, convention 1, disputed 154, all in `W7_cells.json`.
- Every refereed cell's winner follows from verdict + `ab_key.json` (154/154). Every refereed id, engine value and
  blind value matches `normalised.json`.
- Engine values against `engine/table.txt`, for every disputed cell plus 8 random agreed cells per case (13 cases). The
  single eps column maps to both eps cells. `-` maps to zero-gradient / n/a, and `1` maps to const.
- Blind values against the `blind_answer.md` JSON, for every disputed cell (9 cases with disputes).
- `verdicts.py` RULES: the N1 / N2 / N3 / B2 / EQ / CV assignments match the referee's stated mechanism. N2's
  eps_trained cell is in N2, not B2, which is correct since the engine's eps is wrong at both readings. No eps_trained
  cell is in an init class except that N2 cell.
- Confidence counts: N1 12 high; N3 2 high (soap) + 5 medium; N2 2 high; mamba2's 11 wins medium; unet q/k eps_init
  9 medium.
- Measured values:
  - N2: +0.242 ± 0.027 at init, +0.24 .. +0.31 trained.
  - N3: -0.46 .. -0.51, Shampoo Gram -1.017.
  - B2: unet -0.68 .. -0.75 at steps 400-600; mamba2 B/C ~0, dt path -0.78 .. -0.90.
  - Lazy value path: -0.31 .. -0.49 (DiT -0.35 / -0.45, vit_ls -0.313, shampoo -0.46 / -0.485).
- Audits: 14 audits × 3 controls = 42, all FALSIFIED except vit_ls round 1's head init (CONVENTION, supported -1 =
  true -1).
  - Round 1's five falsified agreed eps_init cells re-measure at their claims with head init -1.
  - Round 2's controls include no init cell.
  - gnn's single non-control FALSIFIED cell is `edge_encoder.weight:eps_init` under the planted edge init (-0.94 with
    it undone).
  - The vit_ls round-2 confound ("loss that changes with size") is quoted correctly.
- dit_ademamix solver did not test batch / duration numerically (`blind_answer.md` line 1).
- Engine commit 36fae2e31 in all 13 `engine/commit.txt`. Three `rules.json.error` files (dit_ademamix, resnet_bn,
  vae); `freeze.py` calls `export_rules` without `training=`.
- Refusals: mixer and moe_ec `REFUSED.md` match R20 / R21.
- Five blind sessions reported the refresh blow-up: soap solver, soap auditor, shampoo referee, shampoo auditor,
  gnn_shampoo auditor.
- `stale_eigenbasis.md` against its log: B sized SOAP qkv +0.43, Shampoo +0.03; patch_embed / fc1 / head ≤ +0.07;
  exit=1 from the qkv excess.
- N1 log and code:
  - Repro numbers match `repro_eps_init_behind_small_heads.log` (trunk -1.50 ± 0.03 MISS; `exp(u)` and `u ** 2`
    ok), and the exit=1 matches the `.done` file.
  - `probe_eps_variants2.log` shows step-1 grad 1 at `sub` / `exp`, which supports the mechanism (log).
  - solve.py:8237 `g = mono_max(contributions[...])` in `_backward_sweep`, and solve.py:3063 `eps_readings` takes
    `mono_min` (code read).
  - **Root cause: supported by log and code.** The fix location is labelled a hypothesis.
- N2 log and code:
  - `Rotated` (calculus.py:2605) has no `row_blocks` override, so the `Transform` default is None (calculus.py:588).
  - Orthogonal row_blocks is at calculus.py:2175 and Kronecker SPANNED at calculus.py:2478 (for e_l + e_r ≤ 1/2,
    unblocked).
  - solve.py:3088 reads `per_entry` as row_blocks outside `WHOLE_MATRIX_EPS` (solve.py:2987).
  - The counterfactual table in `probe_qkv_explore.log` changes only qkv.weight eps (n^-1/4 → n^1/4).
  - Repro: +0.292 ± 0.030, query rows -0.233, exit=1.
  - **Root cause: supported by log and code.**
- N3 log and code:
  - Probe log: the stream and concat are n^-1 at both scales, and the read is independent (cls vs mean).
  - Repro: cls -0.493 / -0.526, mean -0.011, exit=1.
  - The cited reshape.py:245 (`RESHAPE_BACKWARD_SCATTER`), concat.py:89 (backward `SLICE`) and solve.py:8311
    `_repeated_reads` say what the finding says (code read, apart from SHOULD-FIX 15).
  - **"Does not depend on the read": supported by log. The mechanism is a hypothesis, labelled as one; consistent
    with the code read.**
- `stale_eigenbasis.md` citations: calculus.py:2596 `EIGENBASIS_DIAGONAL_GRADIENT` text quoted correctly;
  calculus.py:2063 `DAMPING_ABOVE_ROUNDOFF`; calculus.py:2626 Rotated docstring on v kept across a refresh
  (supported by code).
- Frontend paragraph:
  - 4 crash, 21 refusal and 2 report classes.
  - Verbatim last lines of the C1, C2, C3, C4, U1 (unet) and U2 repro logs.
  - mamba2 9 / unet 6 concessions; vit_ls froze with no concession.
  - R2's repro has no conv (broadcast modulation alone triggers it).
  - Oddities match `frontend.md`.
- Prompts:
  - `BLIND_PREAMBLE.md`, `REFEREE_PREAMBLE.md`, `W7_vit_ls_shampoo/blind_prompt.md` and
    `W7_vae/referee_prompt.md` were read. The preamble is byte-identical in the blind prompt.
  - No engine table, engine name or eps-sizing vocabulary was found, except the premise in SHOULD-FIX 6.
  - The vae referee prompt shows A/B only, with agreed context rows.
