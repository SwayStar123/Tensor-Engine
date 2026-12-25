F200-X07 | DONE | No value misquotes in 30 audited records; 4 agreements rest on unrecorded assumptions, 2 disagreements are unrecorded

Audit of `tests/references.py` at master bbf02df against `docs/papers/` notes. No engine, test or doc edits.

## Method

- Dumped every `PAPER_CLAIM_EVIDENCE` excerpt beside its recorded value and re-ran `_check_source` over all 49 records
  (331 fields): 0 failures. So every recorded exponent parses from its anchored TeX line.
- The mechanical check cannot see a wrong bind, a wrong column or a premise the paper states elsewhere. Those were
  read by hand in the notes and in the tests that compare each record with the engine.
- Not run: the pytest suite (no `psutil`, no verified core here). The one engine run below used the conservative
  path (core unavailable) and is marked as such.

Audited (30): TP5_TABLE3, COMPLETE_D_P_EPS, COMPLETEP_ALPHA_HALF, COMPLETEP_ALPHA_ONE, COMPLETEP_BRANCH_SCALE,
COMPLETEP_BRANCH_BIAS, U_MUP, MUON_SPECTRAL, COMPLETE_D_P_TRANSFORMER, COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF / _ONE,
COMPLETE_D_P_REST_WD_ALPHA_HALF / _ONE, COMPLETE_D_P_SCHEDULE, MUP_MOE_ROUTER_FIXED, COMPLETE_MUE_ROUTER,
MSSP_ROUTER_REGIME_I / _III, DEPTH_COHERENCE_CLAIMS, MOONLIGHT_MUON, JORDAN_MUON, SPECTRAL_PZN, MODULA_LINEAR,
NGPT_SCALARS, NORMUON_LR, QIU_DEPTH, QIU_SGD, QIU_ADAM, QIU_MUON, QIU_SHAMPOO_QUARTER. Also read, because they share
excerpts: the other six QIU records, ATTENTION_LOGIT_SCALE, ATTENTION_LOGIT_SCALE_HEADS.

## 1. Recorded claim vs note

No recorded value contradicts its note. Four records read more into the source than it prints:

| Record / cell | Problem | Note |
|---|---|---|
| `ATTENTION_LOGIT_SCALE["U_MUP"]` = n^-1 | Binds `d_head` to width. u-muP's runs fix head dimension 64 and grow heads 4 to 64. By the file's own rule for Unit Scaling and muS ("state no growing head_dim, so they claim nothing here") this cell does not belong in the head_dim-grows table. | `u_mup.md:169-170`, formula at `[sB:25]` |
| `ATTENTION_LOGIT_SCALE_HEADS["TP5"]` = 1 | Evidence is `[tex:520]` with `d` bound to a constant, which parses to 1 for any formula. The sentence that makes the claim (heads grow, rule "already works") is `[tex:2523]`, cited only in a comment. | `tp5.md:129`, `tp5.md:315` |
| `MSSP_ROUTER_REGIME_I["init_std"]` = n^-1 | The cell is `N^-1 \| 0`: n^-1 is the muP half, MSSP's own prescription is zero init. The comment says "muP columns", the record name says MSSP. The engine agrees with muP here, not with MSSP. | `moe_mss.md:314`, `moe_mss.md:108` |
| `COMPLETEP_ALPHA_*[("b_ln_attn" / "b_ln_mlp" / "b_ln_f", "init_std")]` = 1 | The "Pre-LN / Final-LN Init. Var." rows are applied to LN biases. The table has no LN-bias init row. | `completep.md:79` |

## 2. Agreement resting on an assumption the record does not state

| Record | Unrecorded premise | Where it shows |
|---|---|---|
| `COMPLETE_MUE_ROUTER` | The engine agrees only when experts grow with width (top-2, normalised). The paper says only "ordinary backbone-width muP" and never says N grows. | `tests/test_routing.py:214-221`; `complete_mue.md:233` (9a-3) |
| `QIU_DEPTH` | The paper assumes a 1/L multiplier on every residual block (alpha = 1) and L = 1 outside blocks. The comment says only "L the block count". The engine agrees because its own desideratum picks L^-1. | `precond_transfer.md:20,60` [L:297]; `tests/test_calculus.py:165-173` |
| `QIU_SHAMPOO_*`, `QIU_SOAP_*` | The engine side is run at `rank="one"`. The paper's premise is batch Theta(1), gradient rank Theta(1), which it says fails late in training. Only `GRAFTING_LR` records it. | `precond_transfer.md:51-54` [L:1437, L:1733]; `tests/test_calculus.py:140-150` |
| `ATTENTION_LOGIT_SCALE["U_MUP"]` | As in section 1: agreement needs head_dim to grow, which the paper's setup does not do. | `u_mup.md:169-170` |

Minor: `COMPLETE_D_P_SCHEDULE` agrees at the matched horizon on the noise-dominated family; that is in the test
docstring (`tests/test_batch_duration.py:351-353`), not in the record comment.

## 3. Disagreements not yet recorded or explained

1. **Complete-muE router at fixed experts.** `init_std` disagrees (asserted inline, `tests/test_routing.py:216`) with
   no `KNOWN_DISAGREEMENTS` entry and no statement of which side is believed. muP-for-MoE classifies the same router
   as an output weight (`mup_moe.md:152`), so two papers disagree here too.
2. **Qiu et al.'s AdaMuon column has no record** (`[L:764]` lr 1/d_in, `[L:770]` eps sqrt(1/(d_in d_out))), though the
   engine ships AdaMuon. Conservative-path run on `mlp(biases=False)`: lr (1, n^-1, n^-1) matches the cell; eps is
   n^-1/2 on all three layers against the cell's (n^-1/2, n^-1, n^-1/2), so hidden eps differs. This also sits
   oddly with `ADAMUON_LR`'s text ("its hidden lr is n^-1/2"). Not authoritative: the verified core was unavailable,
   so it needs a re-run with the core before it is called a finding.

Gaps, not disagreements: u-muP's depth column (residual multiplier and lr 1/sqrt(depth), `[s4:52, 56]`) and MSSP
Regime II have no record.

## Proposed record corrections (none applied)

1. Move `U_MUP` from `ATTENTION_LOGIT_SCALE` to `ATTENTION_LOGIT_SCALE_HEADS` as `ONE` (`d_head` bound `None`), or
   drop it with the Unit Scaling / muS sentence extended to cover it.
2. Re-anchor `ATTENTION_LOGIT_SCALE_HEADS["TP5"]` to `[tex:2523]`.
3. `MSSP_ROUTER_REGIME_I`: say in the comment that MSSP's own router init is 0 and the recorded n^-1 is its muP
   baseline, or rename the record.
4. Drop the three `b_ln_*` `init_std` cells from `_completep`, or mark them as a reading of the LN rows.
5. `COMPLETE_MUE_ROUTER`: state the growing-experts premise in the comment and add
   `KNOWN_DISAGREEMENTS[("COMPLETE_MUE_ROUTER", "init_std", "fixed_experts")]` with the believed side.
6. `QIU_DEPTH`: add "1/L multiplier on every block (alpha = 1), L = 1 outside blocks [L:297]" to the comment.
7. `QIU_WIDTH`: add the rank-Theta(1) premise [L:1437] and its stated limit [L:1733] to the comment.
8. Add a `QIU_ADAMUON` width record from column 4 of `tab:mup-eps`, after the re-run in section 3 item 2.
