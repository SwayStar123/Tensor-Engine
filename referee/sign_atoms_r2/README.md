Referee checks for P95 / P96 / P113 (sign-descent first-step atoms, round 2). numpy + scipy; torch for the
autograd case `pooled`. Each script exits 1 on a failed check. Report: `report.md`; raw logs: `logs/`.

- `python referee/sign_atoms_r2/hidden_mc.py [--quick] [--only=pooled|tanh2|deep|attn|embed|attn_deep]`:
  exact finite-width Monte Carlo of hidden-group sign steps against limits (P96 Thm 5 pooled partial atom,
  P96 Thm 9 second-order tie and its w(F) control, a depth-2 exact tie, P113 Thm 7.1 attention ties with and
  without residual and on W_O, a natural embedding partial atom, and a depth-2 limit-only tie).
- `python referee/sign_atoms_r2/theory_checks.py [--only=replication|kernels|counting|scores|boundary|smallball|particle]`:
  value numbering vs numerical equality, ridge ranks, the atom-probability generating function and the NP
  reductions, score covariance, the boundary term on the P90 partial tie, small-ball and particle claims.
- Prior rounds' scripts (`referee/p80`, `referee/p87_p88`, `referee/p89`, `referee/p90`) are rerun unchanged as the
  regression for every given listed in P113; their logs are `logs/prior_*.log`.
