# Audit of `tests/references.py` (2026-12-24, engine at master 7217055; no engine change)

## Method and counts
Each record field is one cell. Source: the anchored excerpt in `docs/papers/`, read by hand and by
`tests/test_paper_references.py`. Engine: the reference tests (CPU, torch 2.14.1, verified core built) plus direct
derivations for disagreements and for cells no test compares.

| class (cells of the 51 `PAPER_CLAIM_RECORDS`) | count |
|---|---|
| agree | 272 |
| disagree, explained | 63 |
| disagree, unexplained | 0 |
| reference wrong | 0 |
| no engine coefficient (`NOT_ENGINE_COEFFICIENTS`) | 8 |

## Records
Exponents: n width, L depth, B batch, D tokens. KD = the cell's `KNOWN_DISAGREEMENTS` entry, F = `docs/findings.md`.

| record | source (`docs/papers/`) | agree / differ / none | differing cells, paper → engine | why |
|---|---|---|---|---|
| TP5_TABLE3 | tp5 tex:434-454 | 12/0/0 | | |
| TP5_ADAM_EPS (new) | tp5 tex:1256 | 1/3/0 | input 1→n^-1; output n^-1→1; bias 1→n^-1 (L^-1 n^-1 in a block) | KD |
| TP5_WEIGHT_DECAY (new) | tp5 tex:1262 | 3/5/0 | 1→ output n (SGD, AdamW), hidden n (AdamW), input and bias n^-1 (SGD) | KD |
| COMPLETE_D_P_EPS | complete_d_p tab:47-50 | 4/0/0 | | |
| COMPLETEP_ALPHA_HALF | completep main:183-239 | 33/16/0 | unembed init, mult, lr, eps (gauge; equal once folded); hidden wd n→L^½n (W_q, W_k: max(L^½, n)); W_q, W_k eps L^-½n^-1→L^-½n^-2, lr L^-½n^-1→min(L^-½, n^-1); b_q lr L^-½→min(L^-½n, 1); b_k lr L^-½→none | KD; F "CompleteP attention" (literal 1/N score) |
| COMPLETEP_ALPHA_ONE | same | 42/7/0 | unembed (4, gauge); W_q, W_k eps L^-1n^-1→L^-1n^-2; b_k lr 1→none | same |
| COMPLETEP_BRANCH_SCALE, _BIAS | completep main:210-215, app:110-114 | 5/0/0 | | BIAS has no test; checked by hand (traced model: init 1, lr 1, branch L^-1) |
| U_MUP | u_mup s4:52-57 | 5/1/0 | input lr n^-½→1 | KD (paper: empirical); F "Paper conflicts (2026-10-07)", open |
| MUON_SPECTRAL | scion Method:121-127 | 3/0/0 | | |
| COMPLETE_D_P_TRANSFORMER | complete_d_p tab:33-55 | 18/2/0 | q_norm0 eps 1→n^-½; ln_f eps 1→n^-1 | KD; F final-norm ε |
| COMPLETE_D_P_VECTOR_EPS (α=½, 1) | tab:47-50 | 16/6/0 | q_norm, k_norm eps L^-α→L^-αn^-½; ln_f 1→n^-1 | KD |
| COMPLETE_D_P_REST_WD (α=½, 1) | tab:55 | 1/1/0 | α=½: 1→L^½ | KD |
| COMPLETE_D_P_SCHEDULE | tab:40-61 | 5/1/0 | eps B^-½D^½→B^-½ | KD; F log 2026-11-23 |
| SCG_BATCH | scg_batch main:351-365, 1301 | 1/1/2 | 1−β1 BD^-⅔→BD^-1 | KD; F log 2026-11-05 |
| POWER_LINES_ADAMW | power_lines lam:130-145 | 0/2/0 | timescale (D/N)^-0.527→1; wd D^-0.473→BD^-1 | KD; F log 2026-10-06 |
| MUP_MOE_ROUTER_FIXED | mup_moe L:204 | 3/0/0 | | equal in the unit gauge |
| COMPLETE_MUE_ROUTER | complete_mue L:383-388 | 2/1/0 | fixed expert count: init n^-½→n^-1 (growing count: agrees) | complete_mue 9a-3 and `test_routing`; **no KD entry** |
| MSSP_ROUTER_REGIME_I, III | moe_mss main:692-702, app:403 | 8/2/0 | adam eps: I 1→n^-½; III n^-1→n^-3/2 | KD |
| DEPTH_COHERENCE_CLAIMS | completep, tp6, depthwise, infinite_depth_dynamics, modular_norm | 8/3/0 | Depth-μP, Bordelon, Yao multiplier L^-½→L^-1 | KD |
| ATTENTION_LOGIT_SCALE, _HEADS | tp5, u_mup, multihead_limits, modular_norm, dit_mup | 6/0/0 | | |
| MOONLIGHT_MUON | muon_scalable 2:80 | 0/1/0 | n^½→1 | KD; F (Moonlight), log 2026-10-25 |
| JORDAN_MUON, SPECTRAL_PZN, MODULA_LINEAR | muon_scalable 2:68, spectral impl:13-25, modular_norm atomics:7 | 11/0/0 | | |
| NGPT_SCALARS | ngpt tex:294-297 | 3/3/0 | alpha, s_qk, s_z lr over matrix lr: n^½→n (records' `scale`) | KD; F (nGPT), log 2026-10-25 |
| ADAM_MINI_OVER_ADAMW, LAMB_BATCH, LARS_BATCH, GRAFTING_LR | adam_mini M:1013, lamb exp:6, lars L:296, precond_transfer L:303 | 8/0/0 | | |
| ADAMUON_LR | adamuon 4:10 | 0/1/0 | hidden/vector lr: same→n^-½ | KD |
| NORMUON_LR | normuon L:383 | 0/1/0 | depth L^-½→1 (L^-½ when the branches are imposed) | KD |
| ADEMAMIX_CLOCKS | ademamix L:312, 365 | 0/1/1 | 1−β3 1→BD^-1 | KD |
| MARS_FIXED_STEPS | mars L:2106 | 4/0/1 | | |
| ADAFACTOR_HP | adafactor main:484-487 | 3/3/3 | eps1 1→n^-2 (input), L^-2n^-2 (hidden); hidden relative step 1→n^-½ | KD; log 2026-10-25 |
| ADAFACTOR_BOX | adafactor main:223, 486-488 | 0/2/1 | 1−β1 1→BD^-1; 1−β2 (B/D)^⅘→BD^-1 | KD; F "Adafactor's β₂ clock" |
| QIU_* (10), QIU_DEPTH | precond_transfer L:760-771, 830 | 67/0/0 | | |

## References outside `PAPER_CLAIM_RECORDS`
| entry | result |
|---|---|
| GQA_MUP (KD only) | paper cells match gqa_mup Table 1. Fixed r agrees; r ∝ n: n^-½ → n^-1, explained |
| KIMI_K2_MLA_QK_CLIP | agrees (kimi_k2 pre:53-59; `test_conformance`) |
| KIMI_K3_PER_HEAD_MUON | dimensions match kimi_k3; sqrt(12/7) check passes (no paper scaling claim) |
| MODULA_GPT / _MLP | GPT agrees; MLP L^-1→1, explained. Measured from code absent here: not re-checked (only the 1/L block is in the TeX) |
| P9 (unverified) | agrees: lr BD^-1 = K^-1 (no test compares it) |
| P11 (unverified) | B (SGD), B^½ (Adam, Lion, Muon) → Undetermined, no iso-horizon family; explained (KD, fuzz_report A3) |
| P16 (unverified) | 10 cells agree |
| READER_SCG (unverified) | wd agrees; lr and 1−β1 differ, explained (KD) |
| SCG_BATCH under Lion / quintic Muon | 1−β1 → 1, Muon's step Undetermined; explained (KD) |

## TP5 claims added by this audit
- **ε** (tex:1256, an aside under "ε negligible"): the engine follows the per-entry gradient (embedding, hidden, bias
  n^-1; head 1), as do Complete(d)P tab:47-50 and CompleteP eqn:adam_eps (head after folding its multiplier).
- **Weight decay** (tex:1262): the engine keeps lr·wd constant, as do CompleteP main:206 and Complete(d)P tab:53-54 for
  hidden AdamW. SGD hidden agrees with TP5.

## Gaps noticed, not changed
- COMPLETE_MUE_ROUTER's disagreement lives in a test, not in `KNOWN_DISAGREEMENTS`.
- The GQA_MUP entry cites `tests/test_propagation_measured.py`, which does not exist.
- COMPLETEP_BRANCH_BIAS and P9 are compared by no test.
- CompleteP's Table 1 and appendix disagree on final-LN lr (completep 9a-2); the record and the engine follow the table.
- Test run before this audit's edits: 1066 passed, 9 failed, 1 xfailed (`test_frontend` not run whole). The failures
  compare no reference: `test_routing` (7), `test_calculus::test_transforms_state_their_assumptions_and_derive_for_reports_them`,
  `test_dual::test_dual_conformance_on_the_vector_and_stacked_parameter_cases[pool]` (W_out engine -0.50, measured -0.08).
- With the new tests: `test_paper_references`, `test_mlp_width`, `test_decay_reading` pass. Run beside them,
  `test_private_docs::test_the_formalization_checklist_states_the_single_source_count` and two `test_lint` order tests
  fail, also on an untouched checkout of master.
