# P114 referee scripts

numpy / scipy / torch (CPU, float64). Each script prints PASS/FAIL lines and ends with its FAIL count. Logs are in `logs/`.

| Script | What it checks |
|---|---|
| `analytic.py` | §1 counterexamples (executed + quadrature), §2 normalisation lemmas and surface terms, §3.4, §8 |
| `minimal_sign.py`, `minimal_sign_ext.py`, `minimal_sign_fit.py` | §9 general-K sign expansion (MC, m = 8…256, K = 2, 3, 5, 8) |
| `jetcheck.py` | §3.1/§3.3 jet and reverse rules against autograd; `net.py` jets against finite differences |
| `net.py` | the executed μP networks (MLP, SwiGLU, attention, GDN) with exact logit jets |
| `fmaps.py` | §3.2 forward maps (3.7)–(3.10) against executed blocks, n = 64…1024 |
| `resmlp.py` | P83's network, copied unchanged from `cl-referee-p83` |
| `p83decomp.py`, `decomp_summary.py`, `p83real.py` | §4.1 exact readout integration on P83's network; the (7.9) split of the measured 12·b∞ |
| `m4.py` | §5 (5.1)–(5.4) on P83's network |
| `xarch.py`, `xarch2.py` | §10.1 κ of the readout and W_o from each model's own kernel |
| `sweep_net.py`, `summarize_net.py` | premise rates and a, b rates for every group, SGD / sign / damped Adam, n = 64…512 |

Raw sweep arrays (`logs/raw/`, `logs/decomp_*.json`, `logs/real_*.json`) are not committed.
