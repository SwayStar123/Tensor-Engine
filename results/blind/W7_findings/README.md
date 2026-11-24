# W7 findings (engine 36fae2e31; nothing fixed here)

One file per class for fix leads; each repro runs from this directory (`python repro_<name>.py`, exits 1 while the
finding stands; logs in `engine/`). The lead re-ran `repro_soap_fused_qkv_eps.py` (same numbers, exit 1).

| class | finding | repro | cells |
|---|---|---|---|
| N1 | `eps_init_behind_small_heads.md`: eps not sized at the init gradient where two backward paths cancel | `repro_eps_init_behind_small_heads.py` | vae 12 |
| N2 | `soap_fused_qkv_eps.md`: SOAP sizes a fused matrix's eps on its smallest row block | `repro_soap_fused_qkv_eps.py` | vit_ls_soap 2 |
| N3 | `prestack_depth_eps.md`: eps_init along depth of a pre-stack parameter with a class-token read | `repro_prestack_depth_eps.py` | vit_ls 2, vit_ls_soap 2, vit_ls_shampoo 3 |
| - | `stale_eigenbasis.md`: SOAP / Shampoo between refreshes, not a finding at a sized eps | `repro_stale_eigenbasis.py` | |
| C / R / U | `frontend.md`: 4 crash, 21 refusal, 2 report-crash classes, each with its repro in the case directory | | |

B2 (eps_trained) is the engine's stated departure (`eps below the trained gradient`): no new finding; measured
trained exponents are in `../W7_summary.md`.
